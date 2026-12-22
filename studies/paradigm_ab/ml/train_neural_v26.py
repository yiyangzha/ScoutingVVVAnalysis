"""Stage 2 (ml_jax): Unified Neural Trainer for Paradigm A (PLR, EventParT) & Paradigm B (1ch/2ch, RawSym/ScoreFilt, DisCo/StratDisCo/MoDe, Binary/cls6/cls8).

Strictly 4/5 out-of-fold isolated (3/5 train, 1/5 validation best-checkpoint, 1/5 test_fold).
Uses AdamW + cosine decay + grad clipping, saves Equinox checkpoints & OOF scores, and
evaluates on both m_SD and m_reg_w2p via metrics_and_sr_v26.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from event_part_v26 import EventParTV26, disco_sq, mode_penalty, stratified_disco_sq
from features_v26 import CHANNELS_UNI, apply_score_filter_masks, build_target_labels
from locations import DATA_DIR
from metrics_and_sr_v26 import eval_channel_or_union, roc_auc_and_tail



class PLRNet(eqx.Module):
    """Periodic-Linear-ReLU Tabular ResNet for Paradigm A."""

    freqs: jax.Array
    proj: eqx.nn.Linear
    blocks: list
    lns: list
    head: eqx.nn.Linear
    n_classes: int = eqx.field(static=True)

    def __init__(self, in_dim: int, n_classes: int = 1, n_freq: int = 8, width: int = 192, n_blocks: int = 3, key=None):
        ks = jax.random.split(key, 4 + 2 * n_blocks)
        self.n_classes = n_classes
        self.freqs = jax.random.normal(ks[0], (in_dim, n_freq)) * 0.5
        self.proj = eqx.nn.Linear(in_dim * (2 * n_freq + 1), width, key=ks[1])
        self.blocks = [
            (eqx.nn.Linear(width, width, key=ks[3 + 2 * i]), eqx.nn.Linear(width, width, key=ks[4 + 2 * i]))
            for i in range(n_blocks)
        ]
        self.lns = [eqx.nn.LayerNorm(width) for _ in range(n_blocks)]
        self.head = eqx.nn.Linear(width, n_classes, key=ks[2])

    def __call__(self, x: jax.Array) -> jax.Array:
        ang = 2.0 * jnp.pi * x[:, None] * self.freqs
        emb = jnp.concatenate([x, jnp.sin(ang).reshape(-1), jnp.cos(ang).reshape(-1)], axis=0)
        h = jax.nn.silu(self.proj(emb))
        for (l1, l2), ln in zip(self.blocks, self.lns):
            r = jax.nn.silu(l1(ln(h)))
            r = l2(r)
            h = h + r
        out = self.head(h)
        return out[0] if self.n_classes == 1 else out


def _standardize_tab(X_tr: np.ndarray, X_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    X_tr_imp = np.where(np.isfinite(X_tr), X_tr, med[None, :])
    mean = np.mean(X_tr_imp, axis=0).astype(np.float32)
    std = np.maximum(np.std(X_tr_imp, axis=0), 1e-3).astype(np.float32)
    X_all_imp = np.where(np.isfinite(X_all), X_all, med[None, :])
    X_norm = np.clip((X_all_imp - mean[None, :]) / std[None, :], -8.0, 8.0).astype(np.float32)
    return X_norm, mean, std


def _score_from_logits(logits: np.ndarray, target_mode: str) -> np.ndarray:
    if target_mode == "binary":
        return (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).astype(np.float32)
    ex = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    pr = ex / np.sum(ex, axis=1, keepdims=True)
    if target_mode == "cls6":
        ps = pr[:, 0] + pr[:, 1]
        pb = np.sum(pr[:, 2:], axis=1)
    elif target_mode == "cls8":
        ps = pr[:, 0] + pr[:, 1] + pr[:, 2]
        pb = np.sum(pr[:, 3:], axis=1)
    else:
        raise ValueError(target_mode)
    return (1.0 / (1.0 + np.exp(-(np.log(np.maximum(ps, 1e-6)) - np.log(np.maximum(pb, 1e-6)))))).astype(np.float32)


def _train_subset(
    arch: str,
    subset_mask: np.ndarray,
    d: dict,
    *,
    target_mode: str,
    decor_mode: str,
    lambda_decor: float,
    mass_axis: str,
    filter_mode: str,
    steps: int,
    batch_size: int,
    lr: float,
    ckpt_prefix: Path,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Train 5-fold strictly OOF model on subset_mask; return (oof_score_1d, oof_probs_or_logits, fold_conv)."""
    tok8, m8_raw, is_fit8 = d["tok8"], d["m8"], d["is_fit8"]
    tok4, m4_raw, ctx, met_phi = d["tok4"], d["m4"], d["ctx"], d["met_phi"]
    X_tab = d["X_tab"]
    fit_m = d["fit_msd"] if mass_axis == "msd" else d["fit_mreg"]
    fit_vsc = d["fit_vsc"]
    ch_id = d["ch_id"]
    fold = d["fold"]
    w = d["w"]
    is_mc = d["is_mc"]
    is_sig = d["is_sig"]
    is_qcd = d["is_qcd"]
    proc_id = d["proc_id"]
    gen_mult = d["gen_mult_bucket"]

    if filter_mode == "score_filt":
        m8, m4 = apply_score_filter_masks(tok8, m8_raw, tok4, m4_raw)
    else:
        m8, m4 = m8_raw, m4_raw

    y_tgt, n_cls = build_target_labels(proc_id, is_sig, gen_mult, mode=target_mode)
    n_ev = len(w)
    oof_1d = np.zeros(n_ev, dtype=np.float32)
    oof_probs = np.zeros((n_ev, max(n_cls, 1)), dtype=np.float32)

    # Topology stratum id for stratified DisCo: 0..4 (ch_id)
    strata = ch_id.astype(np.int32)
    rng = np.random.default_rng(seed)
    fold_conv: list[dict] = []

    for k in range(5):
        va_f = (k + 1) % 5
        mc_sub = subset_mask & (is_mc == 1) & (np.abs(w) > 0)
        tr_idx = np.flatnonzero(mc_sub & (fold != k) & (fold != va_f))
        va_idx = np.flatnonzero(mc_sub & (fold == va_f))
        te_idx = np.flatnonzero(subset_mask & (fold == k))

        # Fold-local standardization
        if arch == "plr":
            X_norm, x_mean, x_std = _standardize_tab(X_tab[tr_idx], X_tab)
        else:
            ctx_mean = np.mean(ctx[tr_idx], axis=0).astype(np.float32)
            ctx_std = np.maximum(np.std(ctx[tr_idx], axis=0), 1e-3).astype(np.float32)
            ctx_n = np.clip((ctx - ctx_mean[None, :]) / ctx_std[None, :], -8.0, 8.0).astype(np.float32)

        # Pure MC classification & MC QCD Pass+Fail_near decorrelation (no [50, 150] Data gap)
        tr_sig = tr_idx[is_sig[tr_idx] == 1]
        tr_bkg = tr_idx[is_sig[tr_idx] == 0]
        p_sig = np.maximum(np.abs(w[tr_sig]), 1e-12)
        if target_mode == "cls8":
            # Boost rare signal sub-classes gently in sampling (capped)
            for sc_id in (0, 1, 2, 3):
                sm = y_tgt[tr_sig] == sc_id
                if np.any(sm):
                    p_sig[sm] *= min(5.0, float(len(tr_sig)) / max(float(np.sum(sm)) * 4.0, 1.0))
        p_sig /= p_sig.sum()

        p_bkg = np.maximum(np.abs(w[tr_bkg]), 1e-12)
        p_bkg /= p_bkg.sum()

        if arch == "plr":
            model = PLRNet(X_tab.shape[1], n_classes=n_cls, key=jax.random.PRNGKey(seed + k))
        else:
            model = EventParTV26(n_classes=n_cls, key=jax.random.PRNGKey(seed + k))

        sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=steps, alpha=0.05)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=sched, weight_decay=1e-4))
        opt_state = opt.init(eqx.filter(model, eqx.is_array))

        def _decor_term(p_sig_prob, bm, bq, bstr):
            if decor_mode == "none" or lambda_decor <= 0.0:
                return jnp.asarray(0.0, dtype=jnp.float32)
            mq = (bq > 0.5) & jnp.isfinite(bm) & (bm >= 40.0) & (bm <= 250.0)
            wq = jnp.where(mq, 1.0, 0.0)
            m_norm = (jnp.clip(bm, 40.0, 250.0) - 40.0) / 210.0
            if decor_mode == "disco":
                return jnp.where(jnp.sum(wq) > 16.0, disco_sq(p_sig_prob, m_norm, wq), 0.0)
            if decor_mode == "strat_disco":
                return jnp.where(jnp.sum(wq) > 16.0, stratified_disco_sq(p_sig_prob, m_norm, wq, bstr, n_strata=5), 0.0)
            if decor_mode == "mode":
                return jnp.where(jnp.sum(wq) > 16.0, mode_penalty(p_sig_prob, m_norm, wq, max_deg=3), 0.0)
            raise ValueError(f"Unknown decor_mode: {decor_mode}")

        def _eval_batch_loss(m, *inputs_and_meta):
            if arch == "plr":
                bx, by, bq, bm, bstr = inputs_and_meta
                logits = jax.vmap(m)(bx)
            else:
                b8, bm8, bf8, b4, bm4, bc, bmp, by, bq, bm, bstr = inputs_and_meta
                logits = jax.vmap(m)(b8, bm8, bf8, b4, bm4, bc, bmp)

            if target_mode == "binary":
                bce = optax.sigmoid_binary_cross_entropy(logits, by.astype(jnp.float32))
                p = jax.nn.sigmoid(logits)
                tail_mult = jnp.where(by < 0.5, 1.0 + 4.0 * (p ** 2), 1.0)
                l_cls = jnp.mean(bce * tail_mult)
                p_sig_prob = p
            else:
                ce = optax.softmax_cross_entropy_with_integer_labels(logits, by)
                pr = jax.nn.softmax(logits, axis=-1)
                p_sig_prob = pr[:, 0] + pr[:, 1] if target_mode == "cls6" else (pr[:, 0] + pr[:, 1] + pr[:, 2])
                is_b = (by >= 2) if target_mode == "cls6" else (by >= 3)
                tail_mult = jnp.where(is_b, 1.0 + 3.0 * (p_sig_prob ** 2), 1.0)
                l_cls = jnp.mean(ce * tail_mult)

            l_dec = _decor_term(p_sig_prob, bm, bq, bstr)
            return l_cls + lambda_decor * l_dec, (l_cls, l_dec)

        @eqx.filter_jit
        def _train_step(m, os, *args_in):
            (loss, aux), grads = eqx.filter_value_and_grad(_eval_batch_loss, has_aux=True)(m, *args_in)
            upd, os = opt.update(grads, os, m)
            m = eqx.apply_updates(m, upd)
            return m, os, loss, aux

        @eqx.filter_jit
        def _val_loss(m, *args_in):
            loss, (l_cls, l_dec) = _eval_batch_loss(m, *args_in)
            return loss, l_cls, l_dec

        # Fixed balanced validation batch for consistent early-stopping selection
        n_va_b = min(4096, len(va_idx))
        va_s_idx = va_idx[is_sig[va_idx] == 1]
        va_b_idx = va_idx[is_sig[va_idx] == 0]
        p_vs = np.maximum(np.abs(w[va_s_idx]), 1e-12); p_vs /= p_vs.sum()
        p_vb = np.maximum(np.abs(w[va_b_idx]), 1e-12); p_vb /= p_vb.sum()
        va_bi = np.concatenate([
            rng.choice(va_s_idx, size=n_va_b // 2, replace=True, p=p_vs),
            rng.choice(va_b_idx, size=n_va_b // 2, replace=True, p=p_vb),
        ])

        best_model = model
        best_val = float("inf")
        best_step = 0
        val_hist: list[dict] = []
        half_b = batch_size // 2

        for st in range(1, steps + 1):
            sel_s = rng.choice(tr_sig, size=half_b, replace=True, p=p_sig)
            sel_b = rng.choice(tr_bkg, size=half_b, replace=True, p=p_bkg)
            bi = np.concatenate([sel_s, sel_b])

            is_q_dec = ((is_qcd[bi] == 1) & (fit_vsc[bi] >= 0.01)).astype(np.float32)
            if arch == "plr":
                model, opt_state, _, _ = _train_step(
                    model, opt_state, X_norm[bi], y_tgt[bi], is_q_dec, fit_m[bi], strata[bi]
                )
            else:
                model, opt_state, _, _ = _train_step(
                    model, opt_state, tok8[bi], m8[bi], is_fit8[bi], tok4[bi], m4[bi], ctx_n[bi], met_phi[bi],
                    y_tgt[bi], is_q_dec, fit_m[bi], strata[bi],
                )

            if st % 150 == 0 or st == steps:
                vq = ((is_qcd[va_bi] == 1) & (fit_vsc[va_bi] >= 0.01)).astype(np.float32)
                if arch == "plr":
                    vl, vc, vd = _val_loss(model, X_norm[va_bi], y_tgt[va_bi], vq, fit_m[va_bi], strata[va_bi])
                else:
                    vl, vc, vd = _val_loss(
                        model, tok8[va_bi], m8[va_bi], is_fit8[va_bi], tok4[va_bi], m4[va_bi], ctx_n[va_bi], met_phi[va_bi],
                        y_tgt[va_bi], vq, fit_m[va_bi], strata[va_bi],
                    )
                vl_f, vc_f, vd_f = float(vl), float(vc), float(vd)
                val_hist.append({"step": st, "val_loss": round(vl_f, 5), "val_cls": round(vc_f, 5), "val_dec": round(vd_f, 5)})
                if np.isfinite(vl_f) and vl_f < best_val:
                    best_val = vl_f
                    best_step = st
                    best_model = model

        # Save fold checkpoint + normalization stats
        ckpt_path = ckpt_prefix.parent / f"{ckpt_prefix.name}_f{k}.eqx"
        eqx.tree_serialise_leaves(ckpt_path, best_model)
        if arch == "plr":
            np.savez(ckpt_prefix.parent / f"{ckpt_prefix.name}_f{k}_norm.npz", mean=x_mean, std=x_std)
        else:
            np.savez(ckpt_prefix.parent / f"{ckpt_prefix.name}_f{k}_norm.npz", mean=ctx_mean, std=ctx_std)

        # Strictly OOF inference on test_fold k
        @eqx.filter_jit
        def _infer(m, *args_in):
            return jax.vmap(m)(*args_in)

        logits_te = []
        for s0 in range(0, len(te_idx), 4096):
            sl = te_idx[s0 : s0 + 4096]
            if arch == "plr":
                lg = np.asarray(_infer(best_model, X_norm[sl]), dtype=np.float32)
            else:
                lg = np.asarray(
                    _infer(best_model, tok8[sl], m8[sl], is_fit8[sl], tok4[sl], m4[sl], ctx_n[sl], met_phi[sl]),
                    dtype=np.float32,
                )
            logits_te.append(lg)
        lg_all = np.concatenate(logits_te, axis=0) if logits_te else np.zeros((0,) if n_cls == 1 else (0, n_cls), dtype=np.float32)
        oof_1d[te_idx] = _score_from_logits(lg_all, target_mode)
        if n_cls == 1:
            oof_probs[te_idx, 0] = oof_1d[te_idx]
        else:
            ex = np.exp(lg_all - np.max(lg_all, axis=1, keepdims=True))
            oof_probs[te_idx] = (ex / np.sum(ex, axis=1, keepdims=True)).astype(np.float32)
        print(f"    fold={k} best_step={best_step} best_val={best_val:.4f} te={len(te_idx):,}", flush=True)
        fold_conv.append({"fold": k, "best_step": best_step, "best_val": round(best_val, 5), "history": val_hist})

    return oof_1d, oof_probs, fold_conv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "arrays" / "ml_dataset_v26.npz")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "stage2_neural")
    ap.add_argument(
        "--arm",
        required=True,
        choices=(
            "plr_a",
            "epart_a",
            "b1_raw_nodecor",
            "b1_raw_disco",
            "b1_raw_stratdisco",
            "b1_raw_mode",
            "b1_filt_stratdisco",
            "b2_raw_stratdisco",
            "b1_raw_cls6",
            "b1_raw_cls8",
            "b1_raw_mreg",
        ),
    )
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.monotonic()
    arm_dir = args.out_dir / args.arm
    ckpt_dir = arm_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    d = dict(np.load(args.npz, allow_pickle=False))
    is_mc, is_sig, is_qcd, w = d["is_mc"], d["is_sig"], d["is_qcd"], d["w"]
    ch_id, fit_msd, fit_mreg, fit_vsc, gen_mult = d["ch_id"], d["fit_msd"], d["fit_mreg"], d["fit_vsc"], d["gen_mult_bucket"]

    # Strict Data blinding assertion
    da_hits = int(
        np.sum(
            (is_mc == 0)
            & (fit_vsc >= 0.10)
            & (((fit_msd >= 50.0) & (fit_msd <= 150.0)) | ((fit_mreg >= 50.0) & (fit_mreg <= 150.0)))
        )
    )
    assert da_hits == 0, f"BLINDING VIOLATION: {da_hits}"

    n_ev = len(w)
    oof_1d = np.zeros(n_ev, dtype=np.float32)
    fold_convergence: dict = {}

    if args.arm in ("plr_a", "epart_a"):
        arch = "plr" if args.arm == "plr_a" else "epart"
        oof_probs = np.zeros((n_ev, 1), dtype=np.float32)
        for cid, cname in CHANNELS_UNI.items():
            print(f"[{args.arm}] training channel {cid} ({cname})", flush=True)
            m_ch = ch_id == cid
            s_ch, p_ch, fc = _train_subset(
                arch, m_ch, d,
                target_mode="binary", decor_mode="disco", lambda_decor=0.5,
                mass_axis="msd", filter_mode="raw_sym",
                steps=args.steps, batch_size=args.batch_size, lr=2e-3,
                ckpt_prefix=ckpt_dir / f"{args.arm}_{cname}", seed=1000 + cid * 37,
            )
            oof_1d[m_ch] = s_ch[m_ch]
            oof_probs[m_ch] = p_ch[m_ch]
            fold_convergence[cname] = fc
    elif args.arm == "b2_raw_stratdisco":
        oof_probs = np.zeros((n_ev, 1), dtype=np.float32)
        for gname, gmask in [("all_had_union", ch_id != 1), ("had_met", ch_id == 1)]:
            print(f"[{args.arm}] training group {gname}", flush=True)
            s_g, p_g, fc = _train_subset(
                "epart", gmask, d,
                target_mode="binary", decor_mode="strat_disco", lambda_decor=0.8,
                mass_axis="msd", filter_mode="raw_sym",
                steps=args.steps, batch_size=args.batch_size, lr=2e-3,
                ckpt_prefix=ckpt_dir / f"{args.arm}_{gname}", seed=2000 + (0 if gname == "all_had_union" else 99),
            )
            oof_1d[gmask] = s_g[gmask]
            oof_probs[gmask] = p_g[gmask]
            fold_convergence[gname] = fc
    else:
        cfg_map = {
            "b1_raw_nodecor": ("binary", "none", 0.0, "msd", "raw_sym"),
            "b1_raw_disco": ("binary", "disco", 0.6, "msd", "raw_sym"),
            "b1_raw_stratdisco": ("binary", "strat_disco", 0.8, "msd", "raw_sym"),
            "b1_raw_mode": ("binary", "mode", 0.6, "msd", "raw_sym"),
            "b1_filt_stratdisco": ("binary", "strat_disco", 0.8, "msd", "score_filt"),
            "b1_raw_cls6": ("cls6", "strat_disco", 0.8, "msd", "raw_sym"),
            "b1_raw_cls8": ("cls8", "strat_disco", 0.8, "msd", "raw_sym"),
            "b1_raw_mreg": ("binary", "strat_disco", 0.8, "mreg", "raw_sym"),
        }
        tmode, dmode, ldec, maxis, fmode = cfg_map[args.arm]
        print(f"[{args.arm}] config: target={tmode} decor={dmode}({ldec}) mass={maxis} filter={fmode}", flush=True)
        oof_1d, oof_probs, fc = _train_subset(
            "epart", np.ones(n_ev, dtype=bool), d,
            target_mode=tmode, decor_mode=dmode, lambda_decor=ldec,
            mass_axis=maxis, filter_mode=fmode,
            steps=args.steps, batch_size=args.batch_size, lr=2e-3,
            ckpt_prefix=ckpt_dir / args.arm, seed=3000,
        )
        fold_convergence["union"] = fc

    np.savez(arm_dir / "oof.npz", oof_1d=oof_1d, oof_probs=oof_probs)

    # Evaluate both per-channel breakdown AND unified union SR carving (K=6, 9, 12, 15)
    mc_all = is_mc == 1
    auc_union = roc_auc_and_tail(is_sig[mc_all], oof_1d[mc_all], w[mc_all])
    union_msd = {
        f"K_{k_sr}": eval_channel_or_union(oof_1d, fit_msd, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=k_sr)
        for k_sr in (6, 9, 12, 15)
    }
    union_mreg = {
        f"K_{k_sr}": eval_channel_or_union(oof_1d, fit_mreg, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=k_sr)
        for k_sr in (6, 9, 12, 15)
    }

    cats_msd, cats_mreg = {}, {}
    for cid, cname in CHANNELS_UNI.items():
        sel = ch_id == cid
        sel_mc = sel & mc_all
        aucc = roc_auc_and_tail(is_sig[sel_mc], oof_1d[sel_mc], w[sel_mc])
        cats_msd[cname] = {**aucc, **eval_channel_or_union(oof_1d[sel], fit_msd[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3)}
        cats_mreg[cname] = {**aucc, **eval_channel_or_union(oof_1d[sel], fit_mreg[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3)}

    z5_msd = float(np.sqrt(sum(cats_msd[c]["Z_syst20_tot"] ** 2 for c in CHANNELS_UNI.values())))
    z4_msd = float(np.sqrt(sum(cats_msd[CHANNELS_UNI[c]]["Z_syst20_tot"] ** 2 for c in (0, 2, 3, 4))))
    z5_mreg = float(np.sqrt(sum(cats_mreg[c]["Z_syst20_tot"] ** 2 for c in CHANNELS_UNI.values())))

    # Also compute 2-ch evaluation (all_had union K=9 + had_met K=3)
    m_ah = ch_id != 1
    m_hm = ch_id == 1
    z_ah_msd = eval_channel_or_union(oof_1d[m_ah], fit_msd[m_ah], fit_vsc[m_ah], w[m_ah], is_mc[m_ah], is_sig[m_ah], is_qcd[m_ah], gen_mult[m_ah], n_srs=9)["Z_syst20_tot"]
    z_hm_msd = eval_channel_or_union(oof_1d[m_hm], fit_msd[m_hm], fit_vsc[m_hm], w[m_hm], is_mc[m_hm], is_sig[m_hm], is_qcd[m_hm], gen_mult[m_hm], n_srs=3)["Z_syst20_tot"]
    z_2ch_msd = float(np.hypot(z_ah_msd, z_hm_msd))

    rep = {
        "arm": args.arm,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "union_auc": auc_union,
        "union_msd": union_msd,
        "union_mreg": union_mreg,
        "Z_5ch_msd": z5_msd,
        "Z_4ch_msd": z4_msd,
        "Z_5ch_mreg": z5_mreg,
        "Z_2ch_msd": z_2ch_msd,
        "cats_msd": cats_msd,
        "cats_mreg": cats_mreg,
        "fold_convergence": fold_convergence,
    }
    (arm_dir / "report.json").write_text(json.dumps(rep, indent=2))
    print(
        f"=== DONE {args.arm} ({rep['elapsed_s']}s): union_AUC={auc_union['auc']:.4f} eff1e4={auc_union['eff_1e4']:.4f} "
        f"Z_1ch_K12(mSD)={union_msd['K_12']['Z_syst20_tot']:.4f} Z_2ch={z_2ch_msd:.4f} Z_5ch={z5_msd:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
