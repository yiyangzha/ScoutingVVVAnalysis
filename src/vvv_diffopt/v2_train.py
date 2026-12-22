"""Standard pure-MC training & joint differentiable optimization pipeline for vvv_diffopt."""

import dataclasses
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from vvv_diffopt import cvm, joint_stats, sr_init, train as vtrain
from vvv_diffopt.model import (
    BlendedClassifier,
    IntervalBoxNetwork,
    Network,
    PLRGatedClassifier,
    Preprocessor,
    ScoreCalibrator,
    ScoreWarp,
    StackedClassifier,
    TabularResMLP,
    _scores_7d_from_logits,
)

CLASSES_6 = ("VVV", "VH", "Top", "VV", "VJets", "QCD")


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def weighted_roc_rejection(scores, w_phys, proc_idx, signal_procs=(0,), targets=(0.005, 0.01, 0.02, 0.05)):
    """Compute per-background rejection factors (1 / bkg_eff) at tight weighted signal efficiencies."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(w_phys, dtype=np.float64)
    sig_mask = np.isin(proc_idx, signal_procs)
    s_sig, w_sig = s[sig_mask], np.maximum(w[sig_mask], 0.0)
    order = np.argsort(s_sig)
    s_sig, w_sig = s_sig[order], w_sig[order]
    cw_sig = np.cumsum(w_sig) / max(float(w_sig.sum()), 1e-12)

    out = {}
    bkg_names = {1: "Top", 2: "VV", 3: "VJets", 4: "QCD"}
    all_bkg_mask = proc_idx > 0
    for eps in targets:
        thresh = float(np.interp(1.0 - float(eps), cw_sig, s_sig))
        row = {"threshold": thresh}
        for pid, pname in bkg_names.items():
            bm = proc_idx == pid
            bw = float(np.maximum(w[bm], 0.0).sum())
            pass_bw = float(np.maximum(w[bm & (s >= thresh)], 0.0).sum())
            eff = pass_bw / max(bw, 1e-12)
            row[f"{pname}_eff"] = eff
            row[f"{pname}_rej"] = float(1.0 / eff) if eff > 0 else float("inf")
        tot_b = float(np.maximum(w[all_bkg_mask], 0.0).sum())
        tot_pass_b = float(np.maximum(w[all_bkg_mask & (s >= thresh)], 0.0).sum())
        tot_eff = tot_pass_b / max(tot_b, 1e-12)
        row["TotalBkg_eff"] = tot_eff
        row["TotalBkg_rej"] = float(1.0 / tot_eff) if tot_eff > 0 else float("inf")
        out[f"eff_{eps}"] = row
    return out


def _forward_logits(clf, X, *, key=None, inference=True):
    if isinstance(clf, (TabularResMLP, PLRGatedClassifier, StackedClassifier)):
        return clf.class_logits(X, key=key, inference=inference)
    if isinstance(clf, BlendedClassifier) and not clf.freeze_nn:
        l_nn = (
            clf.nn.class_logits(X, key=key, inference=inference)
            if isinstance(clf.nn, (TabularResMLP, PLRGatedClassifier))
            else clf.nn.class_logits(X)
        )
        l_xgb = jax.lax.stop_gradient(clf.xgb.class_logits(X))
        l_nn = l_nn - jnp.mean(l_nn, axis=1, keepdims=True)
        l_xgb = l_xgb - jnp.mean(l_xgb, axis=1, keepdims=True)
        alpha = jax.nn.sigmoid(clf.blend_logit)
        return alpha * l_nn + (1.0 - alpha) * l_xgb
    return clf.class_logits(X)


def compute_scores_batched(classifier, X, signal_classes=(0, 1), batch_size=65536):
    """Evaluate 7D raw scores [Sig, VVV, VH, Top, VV, VJets, QCD] and 6-class logits."""
    sig = tuple(signal_classes)

    @eqx.filter_jit
    def fwd(clf, xb):
        logits = _forward_logits(clf, xb, inference=True)
        return logits, _scores_7d_from_logits(logits, sig)

    logits_list = []
    scores_list = []
    n = len(X)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        xb = X[start:stop]
        if stop - start < batch_size and n > batch_size:
            pad = np.zeros((batch_size - (stop - start), X.shape[1]), dtype=X.dtype)
            lg, sc = fwd(classifier, np.concatenate([xb, pad], axis=0))
            lg, sc = lg[: stop - start], sc[: stop - start]
        else:
            lg, sc = fwd(classifier, xb)
        logits_list.append(np.asarray(lg, dtype=np.float32))
        scores_list.append(np.asarray(sc, dtype=np.float32))
    return np.concatenate(logits_list, axis=0), np.concatenate(scores_list, axis=0)


def _cap_preserve_total(weights, cap):
    """Bisection cap matching vvv.ml.train._cap: cap * mean while preserving sum."""
    total = float(weights.sum())
    limit = float(cap) * float(weights.mean())
    if total <= 0.0 or float(weights.max()) <= limit:
        return weights
    lo, hi = 1.0, limit / max(float(weights.min()), 1e-30)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(np.minimum(mid * weights, limit).sum()) < total:
            lo = mid
        else:
            hi = mid
    capped = np.minimum(hi * weights, limit)
    return capped * (total / float(capped.sum()))


def safe_balanced_weights(arr, n_classes=6, weight_cap=20.0):
    """Class-balanced supervised weights matching vvv.ml.train (_balance + bisection _cap)."""
    phys = np.asarray(arr["w"], dtype=np.float64)
    sample = arr["sample"]
    labels = arr["cls"]
    n_samp = int(sample.max()) + 1 if len(sample) else 1
    mag = np.abs(phys)
    signed = np.maximum(np.bincount(sample, weights=phys, minlength=n_samp), 0.0)
    abssum = np.bincount(sample, weights=mag, minlength=n_samp)
    s_factor = np.divide(signed, abssum, out=np.ones_like(abssum), where=(abssum > 0) & (signed > 0))
    w_pos = mag * s_factor[sample]

    out = np.zeros_like(w_pos)
    n_rep = 0
    for c in range(int(n_classes)):
        mc = (labels == c) & (w_pos > 0.0)
        if not np.any(mc):
            continue
        wc = w_pos[mc]
        n_rep += 1
        if float(weight_cap) > 0.0:
            wc = _cap_preserve_total(wc, weight_cap)
        out[mc] = wc / max(float(wc.sum()), 1e-12)
    if n_rep > 0:
        out *= float(len(out)) / float(n_rep)
    return out.astype(np.float32)


def pretrain_classifier_cvm(
    cfg,
    category,
    test_fold,
    train_arr,
    val_arr,
    out_dir,
    *,
    arch="tabular_res_mlp",
    hidden=(256, 256, 128),
    width=256,
    depth=3,
    dropout_rate=0.15,
    epochs=40,
    warmup_ce_epochs=3,
    batch_size=8192,
    qcd_batch_size=16384,
    learning_rate=1.5e-3,
    weight_decay=1e-4,
    decor_weight=0.5,
    lambda_cvm=None,
    tau_score=0.20,
    patience=8,
    seed=20261127,
):
    """Supervised MC warmup/pretraining supporting Network MLP or TabularResMLP + calibrated Smooth-CvM."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if arch not in ("mlp", "tabular_res_mlp"):
        raise ValueError(f"Unsupported classifier arch: {arch}")

    tcfg = cfg.training["categories"][category]
    features = tcfg["features"]
    class_names = list(cfg.training["class_groups"])
    signal_classes = [class_names.index(c) for c in cfg["signal_classes"]]
    n_sr = int(cfg["categories"][category]["n_sr"])
    qcd_cls = class_names.index("QCD")

    w_tr = safe_balanced_weights(train_arr, len(class_names))
    w_va = safe_balanced_weights(val_arr, len(class_names))

    pre = Preprocessor.fit_balanced(
        train_arr["X"],
        train_arr["cls"],
        w_tr,
        features,
        tcfg["clip_ranges"],
        tcfg["log_transform"],
        len(class_names),
        missing_values=None,
        auto_sentinels=(-99.0,),
        z_clip=15.0,
    )
    key = jax.random.PRNGKey(seed + test_fold)
    if arch == "tabular_res_mlp":
        net = TabularResMLP(
            pre, width, depth, len(class_names), signal_classes, key, dropout_rate=dropout_rate, dtype=jnp.float32
        )
    else:
        net = Network(
            pre, list(hidden), len(class_names), n_sr + 1, signal_classes, key, dtype=jnp.float32
        )

    qcd_tr_idx = np.flatnonzero(train_arr["cls"] == qcd_cls)
    qcd_va_idx = np.flatnonzero(val_arr["cls"] == qcd_cls)
    if len(qcd_tr_idx) == 0 or len(qcd_va_idx) == 0:
        raise RuntimeError(f"{category} fold {test_fold}: no QCD events for CvM decorrelation")

    w_qcd_tr = np.maximum(w_tr[qcd_tr_idx], 0.0).astype(np.float32)
    w_qcd_va = np.maximum(w_va[qcd_va_idx], 0.0).astype(np.float32)
    cvm_state = cvm.prepare_cvm_targets(
        train_arr["extra"][qcd_tr_idx], w_qcd_tr, n_bins=12
    )
    rho_j = jnp.asarray(cvm_state["rho"])
    soft_qcd_tr = cvm.soft_bin_memberships_np(
        train_arr["extra"][qcd_tr_idx],
        log_mask=cvm_state["log_mask"],
        edges=cvm_state["edges"],
        tau_edges=cvm_state["tau_edges"],
    )
    soft_qcd_va = cvm.soft_bin_memberships_np(
        val_arr["extra"][qcd_va_idx],
        log_mask=cvm_state["log_mask"],
        edges=cvm_state["edges"],
        tau_edges=cvm_state["tau_edges"],
    )

    @eqx.filter_jit
    def eval_ce_batch(model, xb, yb, wb):
        logits = _forward_logits(model, xb, inference=True)
        return jnp.sum(wb * -jax.nn.log_softmax(logits, axis=1)[jnp.arange(len(yb)), yb]), jnp.sum(wb)

    @eqx.filter_jit
    def eval_cvm_batch(model, xq, bq, wq):
        lq = _forward_logits(model, xq, inference=True)
        return cvm.cvm_decorrelation_loss(
            lq, bq, wq, rho_j, signal_classes=tuple(signal_classes), tau_score=tau_score
        )

    def evaluate_ce_and_cvm(model):
        ce_sum = w_sum = 0.0
        vbs = batch_size * 4
        for s in range(0, len(val_arr["w"]), vbs):
            e = min(s + vbs, len(val_arr["w"]))
            a, b = eval_ce_batch(model, val_arr["X"][s:e], val_arr["cls"][s:e].astype(np.int32), w_va[s:e])
            ce_sum += float(a)
            w_sum += float(b)
        val_ce = ce_sum / max(w_sum, 1e-12)
        pick_q = np.linspace(0, len(qcd_va_idx) - 1, min(len(qcd_va_idx), 32768), dtype=np.int64)
        val_cvm = float(eval_cvm_batch(model, val_arr["X"][qcd_va_idx[pick_q]], soft_qcd_va[pick_q], w_qcd_va[pick_q]))
        return val_ce, val_cvm

    if lambda_cvm is not None:
        eff_warmup = 0
        cvm_scale = 1.0
        eff_lambda_cvm = float(lambda_cvm)
    elif float(decor_weight) > 0.0:
        eff_warmup = min(int(warmup_ce_epochs), max(0, int(epochs) - 1))
        if eff_warmup == 0:
            ce0, cvm0 = evaluate_ce_and_cvm(net)
            cvm_scale = min(cvm.calibrate_cvm_scale(ce0, max(cvm0, 1e-3)), 50.0)
            eff_lambda_cvm = float(decor_weight) * cvm_scale
        else:
            cvm_scale = 0.0
            eff_lambda_cvm = 0.0
    else:
        eff_warmup = 0
        cvm_scale = 0.0
        eff_lambda_cvm = 0.0

    n_steps_per_epoch = max(1, len(train_arr["w"]) // batch_size)
    schedule = optax.cosine_decay_schedule(
        init_value=learning_rate, decay_steps=max(epochs * n_steps_per_epoch, 10), alpha=0.05
    )
    opt = optax.adamw(learning_rate=schedule, weight_decay=weight_decay)

    def trainable_params(model):
        params = eqx.filter(model, eqx.is_inexact_array)
        return eqx.tree_at(lambda m: m.pre, params, replace_fn=lambda _: None)

    opt_state = opt.init(trainable_params(net))

    def loss_ce_only(model, xb, yb, wb, step_key):
        logits = _forward_logits(model, xb, key=step_key, inference=False)
        ce = jnp.sum(wb * -jax.nn.log_softmax(logits, axis=1)[jnp.arange(len(yb)), yb]) / jnp.maximum(jnp.sum(wb), 1e-12)
        return ce, ce

    def loss_ce_cvm(model, xb, yb, wb, xq, bq, wq, lam_cvm_arr, step_key):
        k1, k2 = jax.random.split(step_key)
        logits = _forward_logits(model, xb, key=k1, inference=False)
        ce = jnp.sum(wb * -jax.nn.log_softmax(logits, axis=1)[jnp.arange(len(yb)), yb]) / jnp.maximum(jnp.sum(wb), 1e-12)
        lq = _forward_logits(model, xq, key=k2, inference=False)
        cvm_l = cvm.cvm_decorrelation_loss(
            lq, bq, wq, rho_j, signal_classes=tuple(signal_classes), tau_score=tau_score
        )
        tot = ce + lam_cvm_arr * cvm_l
        return tot, (ce, cvm_l)

    @eqx.filter_jit
    def train_step_ce(model, state, xb, yb, wb, step_key):
        (loss, ce), grads = eqx.filter_value_and_grad(loss_ce_only, has_aux=True)(model, xb, yb, wb, step_key)
        updates, state = opt.update(trainable_params(grads), state, trainable_params(model))
        model = eqx.apply_updates(model, updates)
        return model, state, loss, ce

    @eqx.filter_jit
    def train_step_cvm(model, state, xb, yb, wb, xq, bq, wq, lam_cvm_arr, step_key):
        (loss, (ce, cvml)), grads = eqx.filter_value_and_grad(loss_ce_cvm, has_aux=True)(
            model, xb, yb, wb, xq, bq, wq, lam_cvm_arr, step_key
        )
        updates, state = opt.update(trainable_params(grads), state, trainable_params(model))
        model = eqx.apply_updates(model, updates)
        return model, state, loss, ce, cvml

    rng = np.random.default_rng(seed + 100 + test_fold)
    best_val = np.inf
    best_net = net
    best_epoch = -1
    bad = 0
    history = []

    log(
        f"[{category} fold{test_fold}] Warmup {arch} (decor_w={decor_weight:.3f}, warmup_ce_ep={eff_warmup}) "
        f"on {len(train_arr['w']):,} train / {len(val_arr['w']):,} val, indicators={len(pre.indicator_columns)}"
    )

    val_ce_last, val_cvm_last = None, None
    for epoch in range(epochs):
        if lambda_cvm is None and float(decor_weight) > 0.0 and eff_warmup > 0 and epoch == eff_warmup:
            if val_ce_last is None:
                val_ce_last, val_cvm_last = evaluate_ce_and_cvm(net)
            cvm_scale = min(cvm.calibrate_cvm_scale(val_ce_last, max(val_cvm_last, 1e-3)), 50.0)
            eff_lambda_cvm = float(decor_weight) * cvm_scale
            best_val = val_ce_last + eff_lambda_cvm * val_cvm_last
            best_net = net
            best_epoch = epoch - 1
            bad = 0
            log(
                f"  [CvM calibrated @ ep {epoch:02d}] ref val CE={val_ce_last:.4f}, val CvM={val_cvm_last:.4f} "
                f"-> cvm_scale={cvm_scale:.3f}, eff_lam_cvm={eff_lambda_cvm:.4f}, baseline_tot={best_val:.4f}"
            )

        use_cvm = (epoch >= eff_warmup) and (eff_lambda_cvm > 0.0)
        lam_arr = jnp.asarray(eff_lambda_cvm, dtype=jnp.float32)
        order = rng.permutation(len(train_arr["w"]))
        q_order = rng.permutation(len(qcd_tr_idx))
        q_ptr = 0
        tr_ce_list, tr_cvm_list = [], []
        for b in range(n_steps_per_epoch):
            idx = order[b * batch_size : (b + 1) * batch_size]
            step_key = jax.random.PRNGKey(seed * 10000 + epoch * n_steps_per_epoch + b)
            if use_cvm:
                if q_ptr + qcd_batch_size > len(q_order):
                    q_order = rng.permutation(len(qcd_tr_idx))
                    q_ptr = 0
                qi = q_order[q_ptr : q_ptr + qcd_batch_size]
                q_ptr += qcd_batch_size
                q_ev = qcd_tr_idx[qi]
                net, opt_state, _, ce_b, cvm_b = train_step_cvm(
                    net,
                    opt_state,
                    train_arr["X"][idx],
                    train_arr["cls"][idx].astype(np.int32),
                    w_tr[idx],
                    train_arr["X"][q_ev],
                    soft_qcd_tr[qi],
                    w_qcd_tr[qi],
                    lam_arr,
                    step_key,
                )
                tr_cvm_list.append(float(cvm_b))
            else:
                net, opt_state, _, ce_b = train_step_ce(
                    net,
                    opt_state,
                    train_arr["X"][idx],
                    train_arr["cls"][idx].astype(np.int32),
                    w_tr[idx],
                    step_key,
                )
                tr_cvm_list.append(0.0)
            tr_ce_list.append(float(ce_b))

        val_ce, val_cvm = evaluate_ce_and_cvm(net)
        val_ce_last, val_cvm_last = val_ce, val_cvm
        val_tot = val_ce + (float(eff_lambda_cvm) * val_cvm if use_cvm else 0.0)
        tr_ce = float(np.mean(tr_ce_list))
        tr_cvm = float(np.mean(tr_cvm_list))
        history.append(
            {
                "epoch": epoch,
                "use_cvm": bool(use_cvm),
                "train_ce": tr_ce,
                "train_cvm": tr_cvm,
                "val_tot": val_tot,
                "val_ce": val_ce,
                "val_cvm": val_cvm,
            }
        )
        if epoch < eff_warmup or epoch % 2 == 0 or val_tot < best_val:
            log(
                f"  ep {epoch:02d}{'[CE]' if not use_cvm and float(decor_weight) > 0 else ''}: "
                f"train CE={tr_ce:.4f} CvM={tr_cvm:.4f} | val CE={val_ce:.4f} CvM={val_cvm:.4f} tot={val_tot:.4f}"
            )
        if val_tot < best_val - 1e-4:
            best_val = val_tot
            best_net = net
            best_epoch = epoch
            bad = 0
        elif epoch >= eff_warmup:
            bad += 1
            if bad >= patience:
                log(f"  early stop at epoch {epoch} (best epoch {best_epoch}, val tot={best_val:.4f})")
                break

    layout = {
        "arch": str(arch),
        "category": category,
        "fold": int(test_fold),
        "features": features,
        "class_names": class_names,
        "signal_classes": cfg["signal_classes"],
        "n_regions": n_sr + 1,
        "hidden": list(hidden),
        "width": int(width),
        "depth": int(depth),
        "dropout_rate": float(dropout_rate),
        "indicator_columns": list(pre.indicator_columns),
        "logit_columns": list(pre.logit_columns),
        "preprocessing": "frozen_class_balanced",
        "preprocessing_frozen": True,
        "z_clip": float(pre.z_clip),
        "log_zero_floor": pre.log_zero_floor,
        "preprocessing_missing_values": [list(pair) for pair in pre.missing_values],
        "compute_dtype": "float32",
    }
    eqx.tree_serialise_leaves(out_dir / "pretrained.eqx", best_net)
    (out_dir / "model.json").write_text(json.dumps(layout, indent=2))
    info = {
        "arch": str(arch),
        "best_epoch": best_epoch,
        "best_val_tot": best_val,
        "decor_weight": float(decor_weight),
        "cvm_scale": float(cvm_scale),
        "eff_lambda_cvm": float(eff_lambda_cvm),
        "history": history,
    }
    (out_dir / "pretrain_info.json").write_text(json.dumps(info, indent=2))
    return best_net, layout, info


def full_qcd_cvm_value_and_grad(
    model,
    X_qcd,
    soft_bins_qcd,
    w_qcd,
    rho,
    *,
    signal_classes=(0, 1),
    quantiles=cvm.DEFAULT_QUANTILES,
    tau_score=0.20,
    eff_norm_floor=1e-4,
    chunk_size=32768,
    compute_grad=True,
):
    """Exact two-pass full-dataset Smooth-CvM penalty and VJP parameter gradient over all QCD events."""
    n = len(X_qcd)
    w_pos = np.maximum(np.asarray(w_qcd, dtype=np.float64), 0.0)
    total_w = max(float(w_pos.sum()), 1e-12)
    sig_tuple = tuple(signal_classes)
    q_arr = np.asarray(quantiles, dtype=np.float32)

    @eqx.filter_jit
    def _eval_margins(m, xb):
        lg = _forward_logits(m, xb, inference=True)
        return cvm.one_vs_rest_and_signal_margins(lg, signal_classes=sig_tuple)

    # Pass 1a: collect full-dataset margins [N, M] for exact weighted quantiles (detached)
    margins_all = np.empty((n, 7), dtype=np.float32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xb = X_qcd[s:e]
        if e - s < chunk_size and n > chunk_size:
            pad = np.zeros((chunk_size - (e - s), X_qcd.shape[1]), dtype=X_qcd.dtype)
            m_b = np.asarray(_eval_margins(model, np.concatenate([xb, pad], axis=0)))[: e - s]
        else:
            m_b = np.asarray(_eval_margins(model, xb))
        margins_all[s:e] = m_b

    m_dim = margins_all.shape[1]
    t_dim = len(q_arr)
    thresh_np = np.zeros((m_dim, t_dim), dtype=np.float32)
    for col in range(m_dim):
        order = np.argsort(margins_all[:, col], kind="mergesort")
        s_s = margins_all[order, col]
        w_s = w_pos[order]
        cw = np.cumsum(w_s) / total_w
        thresh_np[col] = np.interp(q_arr, cw, s_s).astype(np.float32)
    thresh_j = jnp.asarray(thresh_np, dtype=jnp.float32)

    def _chunk_moments(m, xb, sb_b, w_b):
        lg = _forward_logits(m, xb, inference=True)
        margins = cvm.one_vs_rest_and_signal_margins(lg, signal_classes=sig_tuple)
        pass_w = jax.nn.sigmoid((margins[:, :, None] - thresh_j[None, :, :]) / float(tau_score)).astype(jnp.float64)
        w64 = jnp.maximum(w_b.astype(jnp.float64), 0.0)
        wsig = w64[:, None, None] * pass_w
        g_num = jnp.sum(wsig, axis=0)
        acc = jnp.einsum("nvb,nmt->vbmt", sb_b.astype(jnp.float64), wsig)
        return acc, g_num

    @eqx.filter_jit
    def _jit_moments(m, xb, sb_b, w_b):
        return _chunk_moments(m, xb, sb_b, w_b)

    # Pass 1b: accumulate exact global moments (acc, g_num) in float64
    v_dim, b_dim = rho.shape
    acc_tot = jnp.zeros((v_dim, b_dim, m_dim, t_dim), dtype=jnp.float64)
    g_num_tot = jnp.zeros((m_dim, t_dim), dtype=jnp.float64)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xb = X_qcd[s:e]
        sb_b = soft_bins_qcd[s:e]
        w_b = w_pos[s:e]
        if e - s < chunk_size and n > chunk_size:
            p = chunk_size - (e - s)
            xb = np.concatenate([xb, np.zeros((p, X_qcd.shape[1]), dtype=X_qcd.dtype)], axis=0)
            sb_b = np.concatenate([sb_b, np.zeros((p, v_dim, b_dim), dtype=soft_bins_qcd.dtype)], axis=0)
            w_b = np.concatenate([w_b, np.zeros((p,), dtype=w_pos.dtype)], axis=0)
        ac, gn = _jit_moments(model, xb, sb_b, w_b)
        acc_tot = acc_tot + ac
        g_num_tot = g_num_tot + gn

    rho64 = jnp.asarray(rho, dtype=jnp.float64)
    inv_n = 1.0 / (float(t_dim) * float(v_dim))
    safe_bin_w = jnp.maximum(rho64[:, :, None, None] * float(total_w), 1e-12)
    g_ref = g_num_tot / float(total_w)
    inv_var = jax.lax.stop_gradient(1.0 / jnp.maximum(g_ref * (1.0 - g_ref), float(eff_norm_floor)))

    def _loss_from_moments(acc, g_num):
        g = g_num / float(total_w)
        eps_bin = acc / safe_bin_w
        delta = eps_bin - g[None, None, :, :]
        return jnp.sum(rho64[:, :, None, None] * (delta * delta) * inv_var[None, None, :, :]) * inv_n

    val, (g_acc, g_gnum) = jax.value_and_grad(_loss_from_moments, argnums=(0, 1))(acc_tot, g_num_tot)
    cvm_val = float(val)
    if not compute_grad:
        return cvm_val, None

    @eqx.filter_jit
    def _jit_vjp(m, xb, sb_b, w_b, ca, cg):
        return eqx.filter_grad(
            lambda mod: (
                lambda ac, gn: (jnp.sum(ca * ac) + jnp.sum(cg * gn)).astype(jnp.float32)
            )(*_chunk_moments(mod, xb, sb_b, w_b))
        )(m)

    # Pass 2: exact parameter VJP accumulated across all chunks
    grads = None
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        xb = X_qcd[s:e]
        sb_b = soft_bins_qcd[s:e]
        w_b = w_pos[s:e]
        if e - s < chunk_size and n > chunk_size:
            p = chunk_size - (e - s)
            xb = np.concatenate([xb, np.zeros((p, X_qcd.shape[1]), dtype=X_qcd.dtype)], axis=0)
            sb_b = np.concatenate([sb_b, np.zeros((p, v_dim, b_dim), dtype=soft_bins_qcd.dtype)], axis=0)
            w_b = np.concatenate([w_b, np.zeros((p,), dtype=w_pos.dtype)], axis=0)
        gr = _jit_vjp(model, xb, sb_b, w_b, g_acc, g_gnum)
        grads = gr if grads is None else jax.tree_util.tree_map(
            lambda a, b: a + b if a is not None else None, grads, gr, is_leaf=lambda x: x is None
        )
    return cvm_val, grads


def pretrain_classifier_two_stage(
    cfg,
    category,
    test_fold,
    train_arr,
    val_arr,
    out_dir,
    *,
    arch="tabular_res_mlp",
    hidden=(256, 256, 128),
    width=256,
    depth=3,
    dropout_rate=0.15,
    epochs_stage1=40,
    epochs_stage2=25,
    batch_size=8192,
    qcd_chunk_size=32768,
    lr_stage1=1.5e-3,
    lr_stage2=3.0e-4,
    lr_min=6.0e-5,
    weight_decay=1e-4,
    decor_weight=0.35,
    tau_score=0.20,
    patience_s1=6,
    patience_s2=5,
    seed=20261127,
    focal_gamma=0.0,
    tail_fp_weight=0.0,
    expand_bounded_logits=False,
    n_freq=12,
    token_dim=4,
):
    """Standard 2-stage MC classifier training: Stage 1 CE/Tail-Focal -> Stage 2 exact full-QCD Smooth-CvM."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if arch not in ("mlp", "tabular_res_mlp", "plr_gated_mlp"):
        raise ValueError(f"Unsupported classifier arch: {arch}")

    tcfg = cfg.training["categories"][category]
    features = tcfg["features"]
    class_names = list(cfg.training["class_groups"])
    signal_classes = [class_names.index(c) for c in cfg["signal_classes"]]
    n_sr = int(cfg["categories"][category]["n_sr"])
    qcd_cls = class_names.index("QCD")
    wcap = float(cfg.get("pretrain", {}).get("weight_cap", 20.0))

    w_tr = safe_balanced_weights(train_arr, len(class_names), weight_cap=wcap)
    w_va = safe_balanced_weights(val_arr, len(class_names), weight_cap=wcap)

    pre = Preprocessor.fit_balanced(
        train_arr["X"],
        train_arr["cls"],
        w_tr,
        features,
        tcfg["clip_ranges"],
        tcfg["log_transform"],
        len(class_names),
        missing_values=None,
        auto_sentinels=(-99.0,),
        z_clip=15.0,
        log_zero_floor=0.01,
        expand_bounded_logits=bool(expand_bounded_logits),
    )
    key = jax.random.PRNGKey(seed + test_fold)
    if arch == "tabular_res_mlp":
        net = TabularResMLP(
            pre, width, depth, len(class_names), signal_classes, key, dropout_rate=dropout_rate, dtype=jnp.float32
        )
    elif arch == "plr_gated_mlp":
        net = PLRGatedClassifier(
            pre,
            width,
            depth,
            len(class_names),
            signal_classes,
            key,
            n_freq=int(n_freq),
            token_dim=int(token_dim),
            dropout_rate=dropout_rate,
            dtype=jnp.float32,
        )
    else:
        net = Network(pre, list(hidden), len(class_names), n_sr + 1, signal_classes, key, dtype=jnp.float32)

    qcd_tr_idx = np.flatnonzero(train_arr["cls"] == qcd_cls)
    qcd_va_idx = np.flatnonzero(val_arr["cls"] == qcd_cls)
    if len(qcd_tr_idx) == 0 or len(qcd_va_idx) == 0:
        raise RuntimeError(f"{category} fold {test_fold}: no QCD events for CvM decorrelation")

    w_qcd_tr = np.maximum(w_tr[qcd_tr_idx], 0.0).astype(np.float32)
    w_qcd_va = np.maximum(w_va[qcd_va_idx], 0.0).astype(np.float32)
    cvm_state = cvm.prepare_cvm_targets(train_arr["extra"][qcd_tr_idx], w_qcd_tr, n_bins=12)
    rho_j = jnp.asarray(cvm_state["rho"])
    soft_qcd_tr = cvm.soft_bin_memberships_np(
        train_arr["extra"][qcd_tr_idx], log_mask=cvm_state["log_mask"], edges=cvm_state["edges"], tau_edges=cvm_state["tau_edges"]
    )
    soft_qcd_va = cvm.soft_bin_memberships_np(
        val_arr["extra"][qcd_va_idx], log_mask=cvm_state["log_mask"], edges=cvm_state["edges"], tau_edges=cvm_state["tau_edges"]
    )

    sig_cls_j = jnp.asarray(signal_classes, dtype=jnp.int32)
    use_focal = (float(focal_gamma) > 0.0) or (float(tail_fp_weight) > 0.0)

    def _per_event_ce(logits, yb, wb):
        logp = jax.nn.log_softmax(logits, axis=1)
        logp_y = logp[jnp.arange(len(yb)), yb]
        if not use_focal:
            return wb * (-logp_y)
        p = jnp.exp(logp)
        p_y = jnp.clip(p[jnp.arange(len(yb)), yb], 0.0, 1.0)
        p_sig = jnp.sum(p[:, sig_cls_j], axis=1)
        is_bkg = (~jnp.isin(yb, sig_cls_j)).astype(jnp.float32)
        mod = ((1.0 - p_y) ** float(focal_gamma)) * (1.0 + float(tail_fp_weight) * is_bkg * (p_sig ** 2))
        return wb * mod * (-logp_y)

    @eqx.filter_jit
    def eval_ce_batch(model, xb, yb, wb):
        logits = _forward_logits(model, xb, inference=True)
        return jnp.sum(_per_event_ce(logits, yb, wb)), jnp.sum(wb)

    @eqx.filter_jit
    def ce_grad_batch(model, xb, yb, wb, step_key):
        def _loss(m):
            lg = _forward_logits(m, xb, key=step_key, inference=False)
            return jnp.sum(_per_event_ce(lg, yb, wb)) / jnp.maximum(jnp.sum(wb), 1e-12)
        return eqx.filter_value_and_grad(_loss)(model)

    def _eval_val_ce(model):
        ce_sum = w_sum = 0.0
        vbs = batch_size * 4
        for s in range(0, len(val_arr["w"]), vbs):
            e = min(s + vbs, len(val_arr["w"]))
            a, b = eval_ce_batch(model, val_arr["X"][s:e], val_arr["cls"][s:e].astype(np.int32), w_va[s:e])
            ce_sum += float(a)
            w_sum += float(b)
        return ce_sum / max(w_sum, 1e-12)

    def trainable_params(model):
        params = eqx.filter(model, eqx.is_inexact_array)
        return eqx.tree_at(lambda m: m.pre, params, replace_fn=lambda _: None)

    opt_s1 = optax.inject_hyperparams(optax.adamw)(
        learning_rate=jnp.asarray(lr_stage1, dtype=jnp.float32), weight_decay=float(weight_decay)
    )
    state_s1 = opt_s1.init(trainable_params(net))

    @eqx.filter_jit
    def _apply_step(model, opt, st, grads):
        g_cast = jax.tree_util.tree_map(
            lambda g, p: g.astype(p.dtype) if (g is not None and eqx.is_inexact_array(p)) else g,
            trainable_params(grads),
            trainable_params(model),
            is_leaf=lambda x: x is None,
        )
        upd, st_new = opt.update(g_cast, st, trainable_params(model))
        upd = jax.tree_util.tree_map(
            lambda u, p: u.astype(p.dtype) if (u is not None and eqx.is_inexact_array(p)) else u,
            upd,
            model,
            is_leaf=lambda x: x is None,
        )
        return eqx.apply_updates(model, upd), st_new

    rng = np.random.default_rng(seed + 100 + test_fold)
    n_steps = max(1, len(train_arr["w"]) // batch_size)
    best_s1_ce = np.inf
    best_s1_net = net
    best_s1_ep = -1
    lr_cur = float(lr_stage1)
    bad = 0
    s1_misses = 0
    history = []

    layout = {
        "arch": str(arch),
        "category": category,
        "fold": int(test_fold),
        "features": features,
        "class_names": class_names,
        "signal_classes": cfg["signal_classes"],
        "n_regions": n_sr + 1,
        "hidden": list(hidden),
        "width": int(width),
        "depth": int(depth),
        "dropout_rate": float(dropout_rate),
        "indicator_columns": list(pre.indicator_columns),
        "logit_columns": list(pre.logit_columns),
        "n_freq": int(n_freq),
        "token_dim": int(token_dim),
        "focal_gamma": float(focal_gamma),
        "tail_fp_weight": float(tail_fp_weight),
        "preprocessing": "frozen_class_balanced",
        "preprocessing_frozen": True,
        "z_clip": float(pre.z_clip),
        "log_zero_floor": pre.log_zero_floor,
        "preprocessing_missing_values": [list(pair) for pair in pre.missing_values],
        "compute_dtype": "float32",
    }
    (out_dir / "model.json").write_text(json.dumps(layout, indent=2))

    log(f"[{category} fold{test_fold}] Stage-1 TwoStage {arch}: {len(train_arr['w']):,} tr / {len(val_arr['w']):,} va, cap={wcap}x")
    for epoch in range(int(epochs_stage1)):
        order = rng.permutation(len(train_arr["w"]))
        tr_ce_list = []
        for b in range(n_steps):
            idx = order[b * batch_size : (b + 1) * batch_size]
            skey = jax.random.PRNGKey(seed * 10000 + epoch * n_steps + b)
            ce_b, gr_b = ce_grad_batch(net, train_arr["X"][idx], train_arr["cls"][idx].astype(np.int32), w_tr[idx], skey)
            net, state_s1 = _apply_step(net, opt_s1, state_s1, gr_b)
            tr_ce_list.append(float(ce_b))
        val_ce = _eval_val_ce(net)
        tr_ce = float(np.mean(tr_ce_list))
        history.append({"stage": 1, "epoch": epoch, "lr": lr_cur, "train_ce": tr_ce, "val_ce": val_ce})
        if val_ce < best_s1_ce - 1e-4:
            best_s1_ce = val_ce
            best_s1_net = net
            best_s1_ep = epoch
            bad = 0
            s1_misses = 0
            eqx.tree_serialise_leaves(out_dir / "pretrained.eqx", best_s1_net)
        else:
            bad += 1
            if bad >= 2 and lr_cur > float(lr_min) * 1.05:
                lr_cur = max(lr_cur * 0.5, float(lr_min))
                state_s1.hyperparams["learning_rate"] = jnp.asarray(lr_cur, dtype=jnp.float32)
                bad = 0
            elif lr_cur <= float(lr_min) * 1.05:
                s1_misses += 1
        if epoch % 3 == 0 or val_ce == best_s1_ce:
            log(f"  [Stage1 ep {epoch:02d}] lr={lr_cur:.2e} train_ce={tr_ce:.4f} val_ce={val_ce:.4f} (best={best_s1_ce:.4f} @ {best_s1_ep})")
        if lr_cur <= float(lr_min) * 1.05 and s1_misses >= int(patience_s1):
            log(f"  [Stage1] early stop at ep {epoch} (best_val_ce={best_s1_ce:.4f} @ ep {best_s1_ep})")
            break

    val_cvm_s1, _ = full_qcd_cvm_value_and_grad(
        best_s1_net,
        val_arr["X"][qcd_va_idx],
        soft_qcd_va,
        w_qcd_va,
        rho_j,
        signal_classes=tuple(signal_classes),
        tau_score=tau_score,
        chunk_size=qcd_chunk_size,
        compute_grad=False,
    )
    cvm_scale = min(cvm.calibrate_cvm_scale(best_s1_ce, max(val_cvm_s1, 1e-3)), 50.0)
    eff_lam = float(decor_weight) * cvm_scale
    log(
        f"  [Stage2 calibration] s1 val_ce={best_s1_ce:.4f}, val_cvm={val_cvm_s1:.4f} -> "
        f"cvm_scale={cvm_scale:.3f}, eff_lam_cvm={eff_lam:.4f}"
    )

    eqx.tree_serialise_leaves(out_dir / "pretrained.eqx", best_s1_net)

    best_net = best_s1_net
    best_val_tot = best_s1_ce + eff_lam * val_cvm_s1
    best_ep = -1
    if float(decor_weight) > 0.0 and int(epochs_stage2) > 0:
        cur_net = best_s1_net
        lr2_cur = float(lr_stage2)
        opt_s2 = optax.inject_hyperparams(optax.adamw)(
            learning_rate=jnp.asarray(lr2_cur, dtype=jnp.float32), weight_decay=float(weight_decay)
        )
        state_s2 = opt_s2.init(trainable_params(cur_net))
        s2_bad = 0
        s2_misses = 0
        # Stage 2 refreshes exact full-QCD CvM gradients 4x per epoch alongside CE mini-batches
        cvm_every = max(1, n_steps // 4)
        for ep2 in range(int(epochs_stage2)):
            order = rng.permutation(len(train_arr["w"]))
            tr_ce_list = []
            tr_cvm_list = []
            cvm_scaled_grad = None
            for b in range(n_steps):
                if b % cvm_every == 0:
                    tr_cvm_ep, cvm_grad = full_qcd_cvm_value_and_grad(
                        cur_net,
                        train_arr["X"][qcd_tr_idx],
                        soft_qcd_tr,
                        w_qcd_tr,
                        rho_j,
                        signal_classes=tuple(signal_classes),
                        tau_score=tau_score,
                        chunk_size=qcd_chunk_size,
                        compute_grad=True,
                    )
                    tr_cvm_list.append(tr_cvm_ep)
                    cvm_scaled_grad = jax.tree_util.tree_map(
                        lambda g: (float(eff_lam) / float(n_steps)) * g if g is not None else None,
                        cvm_grad,
                        is_leaf=lambda x: x is None,
                    )
                idx = order[b * batch_size : (b + 1) * batch_size]
                skey = jax.random.PRNGKey(seed * 20000 + ep2 * n_steps + b)
                ce_b, gr_ce = ce_grad_batch(cur_net, train_arr["X"][idx], train_arr["cls"][idx].astype(np.int32), w_tr[idx], skey)
                gr_comb = jax.tree_util.tree_map(
                    lambda a, c: (a + c if (a is not None and c is not None) else a),
                    gr_ce,
                    cvm_scaled_grad,
                    is_leaf=lambda x: x is None,
                )
                cur_net, state_s2 = _apply_step(cur_net, opt_s2, state_s2, gr_comb)
                tr_ce_list.append(float(ce_b))
            val_ce = _eval_val_ce(cur_net)
            val_cvm, _ = full_qcd_cvm_value_and_grad(
                cur_net,
                val_arr["X"][qcd_va_idx],
                soft_qcd_va,
                w_qcd_va,
                rho_j,
                signal_classes=tuple(signal_classes),
                tau_score=tau_score,
                chunk_size=qcd_chunk_size,
                compute_grad=False,
            )
            val_tot = val_ce + eff_lam * val_cvm
            tr_ce = float(np.mean(tr_ce_list))
            tr_cvm_ep = float(np.mean(tr_cvm_list))
            history.append({
                "stage": 2,
                "epoch": ep2,
                "lr": lr2_cur,
                "train_ce": tr_ce,
                "train_cvm": tr_cvm_ep,
                "val_ce": val_ce,
                "val_cvm": val_cvm,
                "val_tot": val_tot,
            })
            log(f"  [Stage2 ep {ep2:02d}] lr={lr2_cur:.2e} trCE={tr_ce:.4f} trCvM={tr_cvm_ep:.4f} | valCE={val_ce:.4f} valCvM={val_cvm:.4f} tot={val_tot:.4f}")
            # Guard against catastrophic classification degradation during Stage-2 decorrelation
            if val_tot < best_val_tot - 1e-4 and val_ce <= best_s1_ce + 0.08:
                best_val_tot = val_tot
                best_net = cur_net
                best_ep = ep2
                s2_bad = 0
                s2_misses = 0
                eqx.tree_serialise_leaves(out_dir / "pretrained.eqx", best_net)
            else:
                s2_bad += 1
                if s2_bad >= 2 and lr2_cur > float(lr_min) * 1.05:
                    lr2_cur = max(lr2_cur * 0.5, float(lr_min))
                    state_s2.hyperparams["learning_rate"] = jnp.asarray(lr2_cur, dtype=jnp.float32)
                    s2_bad = 0
                elif lr2_cur <= float(lr_min) * 1.05:
                    s2_misses += 1
            if lr2_cur <= float(lr_min) * 1.05 and s2_misses >= int(patience_s2):
                log(f"  [Stage2] early stop at ep {ep2} (best val_tot={best_val_tot:.4f} @ ep {best_ep})")
                break

    eqx.tree_serialise_leaves(out_dir / "pretrained.eqx", best_net)
    (out_dir / "model.json").write_text(json.dumps(layout, indent=2))
    info = {
        "arch": str(arch),
        "two_stage": True,
        "best_stage1_ep": best_s1_ep,
        "best_stage1_val_ce": best_s1_ce,
        "s1_val_cvm": val_cvm_s1,
        "best_stage2_ep": best_ep,
        "best_val_tot": best_val_tot,
        "decor_weight": float(decor_weight),
        "cvm_scale": float(cvm_scale),
        "eff_lambda_cvm": float(eff_lam),
        "history": history,
    }
    (out_dir / "pretrain_info.json").write_text(json.dumps(info, indent=2))
    return best_net, layout, info


def pretrain_resmlp_cvm(cfg, category, test_fold, train_arr, val_arr, out_dir, **kwargs):
    """Backward-compatible wrapper defaulting arch='tabular_res_mlp'."""
    kwargs.setdefault("arch", "tabular_res_mlp")
    return pretrain_classifier_cvm(cfg, category, test_fold, train_arr, val_arr, out_dir, **kwargs)


def save_interval_model(out_dir, box_net, classifier_layout, *, n_sr, fold, temperature_scale, min_temp_ratio,
                        extra_meta=None):
    """Serialize IntervalBoxNetwork and complete sidecar metadata compatible with evaluate.py."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = dict(classifier_layout)
    clf_n_regions = (
        int(box_net.classifier.region_w.weight.shape[0])
        if hasattr(box_net.classifier, "region_w")
        else int(classifier_layout.get("n_regions", int(n_sr) + 1))
    )
    layout.update({
        "fold": int(fold),
        "n_regions": int(n_sr) + 1,
        "classifier_n_regions": clf_n_regions,
        "region_head": "interval_boxes",
        "score_dim": int(box_net.lower.shape[1]),
        "use_lower": [list(row) for row in box_net.use_lower],
        "use_upper": [list(row) for row in box_net.use_upper],
        "priority": [int(i) + 1 for i in box_net.priority],
        "temperature_scale": float(temperature_scale),
        "min_temp_ratio": float(min_temp_ratio),
        "min_span": float(box_net.min_span),
        "freeze_classifier": bool(box_net.freeze_classifier),
        "gate_mode": str(box_net.gate_mode),
        "has_calibrator": box_net.calibrator is not None,
        "has_score_warp": box_net.score_warp is not None,
    })
    if box_net.score_warp is not None:
        layout["score_warp_hidden"] = int(box_net.score_warp.hidden_dim)
        if box_net.score_warp.max_delta_06 is not None:
            layout["score_warp_max_delta_06"] = float(box_net.score_warp.max_delta_06)
    if box_net.calibrator is not None:
        layout["calibrator_knots"] = int(box_net.calibrator.x_knots.shape[1])
    if hasattr(box_net.classifier, "pre") and getattr(box_net.classifier.pre, "logit_columns", ()):
        layout["logit_columns"] = list(box_net.classifier.pre.logit_columns)
    if extra_meta:
        layout.update(extra_meta)
    eqx.tree_serialise_leaves(out_dir / "finetuned.eqx", box_net)
    (out_dir / "finetuned_model.json").write_text(json.dumps(layout, indent=2))
    return out_dir / "finetuned.eqx"


def joint_optimize_from_cached_scores(
    categories,
    arrays_tr_by_cat,
    jets_tr_by_cat,
    arrays_va_by_cat,
    jets_va_by_cat,
    lays_by_cat,
    setups_by_cat,
    scores_tr_nom,
    scores_tr_jets,
    scores_va_nom,
    scores_va_jets,
    init_boxes,
    *,
    base_stats_tr_by_cat=None,
    base_stats_va_by_cat=None,
    data_tr_by_cat=None,
    data_va_by_cat=None,
    steps=120,
    lr=0.05,
    tau_start=0.35,
    tau_end=0.03,
    eval_every=15,
    max_spur_z=None,
    polish=False,
    chunk_size=16384,
    project_cuts_fn=None,
):
    """Differentiable joint profile-likelihood optimization of box thresholds on cached 7D scores."""
    del max_spur_z
    params_init = {cat: init_boxes[cat].cuts for cat in categories}
    if project_cuts_fn is not None:
        params_init = project_cuts_fn(params_init)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(lr, max(steps, 1), alpha=0.1)),
    )
    opt_state = opt.init(params_init)

    tr_runners = {
        cat: sr_init.CachedScoreStatsRunner(
            lays_by_cat[cat],
            arrays_tr_by_cat[cat],
            jets_tr_by_cat[cat],
            scores_tr_nom[cat],
            scores_tr_jets[cat],
            init_boxes[cat],
            chunk_size=chunk_size,
            weight_dtype=np.float64,
            base_stats=None if base_stats_tr_by_cat is None else base_stats_tr_by_cat.get(cat),
            **(data_tr_by_cat.get(cat, {}) if data_tr_by_cat is not None else {}),
        )
        for cat in categories
    }
    va_runners = {
        cat: sr_init.CachedScoreStatsRunner(
            lays_by_cat[cat],
            arrays_va_by_cat[cat],
            jets_va_by_cat[cat],
            scores_va_nom[cat],
            scores_va_jets[cat],
            init_boxes[cat],
            chunk_size=chunk_size,
            weight_dtype=np.float64,
            base_stats=None if base_stats_va_by_cat is None else base_stats_va_by_cat.get(cat),
            **(data_va_by_cat.get(cat, {}) if data_va_by_cat is not None else {}),
        )
        for cat in categories
    }

    @jax.jit
    def obj_and_grad(st_dict):
        return jax.value_and_grad(
            lambda s: joint_stats.category_template_objective(
                categories, s, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=False
            ),
            has_aux=True,
        )(st_dict)

    @jax.jit
    def val_obj(st_dict):
        return joint_stats.category_template_objective(
            categories, st_dict, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=True
        )

    cur = params_init
    prev_cur = params_init
    last_upd = None
    best_score = np.inf
    best_params = params_init
    best_aux = None
    best_any_z = -np.inf
    best_any_params = params_init
    best_any_aux = None
    history = []

    for it in range(steps + 1):
        frac = min(it / max(steps, 1), 1.0)
        tau = float(tau_start * (tau_end / tau_start) ** frac)
        if it % eval_every == 0 or it == steps:
            st_va = {cat: va_runners[cat].statistics(cur[cat], 1.0, True) for cat in categories}
            vl, vaux = val_obj(st_va)
            ok = bool(vaux["fit_ok"]) and np.isfinite(float(vl))
            spurs = {c: float(vaux[f"{c}_Z_spur"]) for c in categories}
            cur_z = float(vaux["joint_Z"])
            if np.isfinite(cur_z) and cur_z > best_any_z:
                best_any_z = cur_z
                best_any_params = jax.tree_util.tree_map(lambda a: jnp.array(a), cur)
                best_any_aux = vaux
            if ok and float(vl) < best_score:
                best_score = float(vl)
                best_params = jax.tree_util.tree_map(lambda a: jnp.array(a), cur)
                best_aux = vaux
            row = {
                "step": it,
                "tau": tau,
                "val_hard_Z": cur_z,
                "val_loss": float(vl),
                "fit_ok": ok,
                "spurious": spurs,
                "js_pass_fail": {c: float(vaux[f"{c}_js_pass_fail"]) for c in categories},
            }
            history.append(row)
            log(
                f"  diffopt step {it:03d} tau={tau:.3f}: val hard joint_Z={row['val_hard_Z']:.4f} "
                f"loss={row['val_loss']:.4f} spur={[round(spurs[c], 3) for c in categories]} ok={ok}"
            )
        if it == steps:
            break
        st_tr = {cat: tr_runners[cat].statistics(cur[cat], tau, False) for cat in categories}
        (loss, aux), g_st = obj_and_grad(st_tr)
        tr_ok = bool(np.asarray(aux["fit_ok"]).item()) and bool(np.isfinite(float(loss)))
        if not tr_ok and last_upd is not None:
            scale_bt = 0.5
            for bt in range(4):
                trial_cur = jax.tree_util.tree_map(lambda p, u: p + scale_bt * u, prev_cur, last_upd)
                if project_cuts_fn is not None:
                    trial_cur = project_cuts_fn(trial_cur)
                st_tr = {cat: tr_runners[cat].statistics(trial_cur[cat], tau, False) for cat in categories}
                (loss, aux), g_st = obj_and_grad(st_tr)
                tr_ok = bool(np.asarray(aux["fit_ok"]).item()) and bool(np.isfinite(float(loss)))
                if tr_ok:
                    cur = trial_cur
                    log(f"  diffopt step {it:03d}: restored feasible region after {bt + 1} step-halving(s)")
                    break
                scale_bt *= 0.5
        if not tr_ok:
            log(f"  diffopt stopping early at step {it}: non-converged training fit")
            break
        prev_cur = cur
        grads = {cat: tr_runners[cat].backprop(cur[cat], tau, g_st[cat]) for cat in categories}
        upd, opt_state = opt.update(grads, opt_state, cur)
        upd = jax.tree_util.tree_map(lambda u: jnp.clip(u, -0.015, 0.015), upd)
        last_upd = upd
        cur = optax.apply_updates(cur, upd)
        if project_cuts_fn is not None:
            cur = project_cuts_fn(cur)

    if best_aux is None and best_any_aux is not None:
        best_params, best_aux = best_any_params, best_any_aux

    best_boxes = {
        cat: eqx.tree_at(lambda m: (m.lower, m.log_span), init_boxes[cat], best_params[cat])
        for cat in categories
    }
    if polish:
        polished_boxes, _ = sr_init.polish_hard_cuts(
            categories,
            best_boxes,
            arrays_tr_by_cat,
            jets_tr_by_cat,
            lays_by_cat,
            setups_by_cat,
            scores_tr_nom,
            scores_tr_jets,
            base_stats_by_cat=base_stats_tr_by_cat,
            step_sizes=(0.15, 0.05, 0.015),
            log=log,
        )
        st_va_pol = {cat: va_runners[cat].statistics(polished_boxes[cat].cuts, 1.0, True) for cat in categories}
        vl_pol, vaux_pol = val_obj(st_va_pol)
        ok_pol = bool(vaux_pol["fit_ok"]) and np.isfinite(float(vl_pol))
        if ok_pol and (best_score == np.inf or float(vl_pol) < best_score - 1e-4):
            best_boxes, best_aux = polished_boxes, vaux_pol
    return best_boxes, best_aux, history


def joint_optimize_curved_scores(
    categories,
    arrays_tr_by_cat,
    jets_tr_by_cat,
    arrays_va_by_cat,
    jets_va_by_cat,
    lays_by_cat,
    setups_by_cat,
    scores_tr_nom,
    scores_tr_jets,
    scores_va_nom,
    scores_va_jets,
    rect_boxes,
    *,
    base_stats_tr_by_cat=None,
    base_stats_va_by_cat=None,
    data_tr_by_cat=None,
    data_va_by_cat=None,
    hidden_dim=24,
    steps=90,
    lr_cuts=4e-3,
    lr_warp=2e-3,
    l2_warp=1e-3,
    tau_start=0.12,
    tau_end=0.025,
    eval_every=10,
    chunk_size=65536,
    project_cuts_fn=None,
    thr_env_by_cat=None,
    max_delta_06: float | None = None,
):
    """Jointly optimize 2-sided cuts and smooth residual ScoreWarp over cached 7D scores."""
    def _proj_cuts3(p_dict):
        if project_cuts_fn is None:
            return p_dict
        c2 = project_cuts_fn({c: (p_dict[c][0], p_dict[c][1]) for c in categories})
        return {c: (c2[c][0], c2[c][1], p_dict[c][2]) for c in categories}

    warped_init = {}
    for ci, cat in enumerate(categories):
        bx = rect_boxes[cat]
        warp = ScoreWarp(
            d_dim=int(bx.lower.shape[1]),
            hidden_dim=int(hidden_dim),
            key=jax.random.PRNGKey(700 + ci),
            max_delta_06=max_delta_06,
        )
        warped_init[cat] = eqx.tree_at(lambda m: m.score_warp, bx, warp, is_leaf=lambda x: x is None)

    params_init = _proj_cuts3({cat: (warped_init[cat].lower, warped_init[cat].log_span, warped_init[cat].score_warp) for cat in categories})
    sched = optax.cosine_decay_schedule(float(lr_cuts), max(int(steps), 1), alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    opt_state = opt.init(params_init)
    warp_ratio = float(lr_warp) / max(float(lr_cuts), 1e-12)

    tr_runners = {
        cat: sr_init.CachedScoreStatsRunner(
            lays_by_cat[cat],
            arrays_tr_by_cat[cat],
            jets_tr_by_cat[cat],
            scores_tr_nom[cat],
            scores_tr_jets[cat],
            warped_init[cat],
            chunk_size=chunk_size,
            weight_dtype=np.float64,
            base_stats=None if base_stats_tr_by_cat is None else base_stats_tr_by_cat.get(cat),
            optimize_score_warp=True,
            **(data_tr_by_cat.get(cat, {}) if data_tr_by_cat is not None else {}),
        )
        for cat in categories
    }
    va_runners = {
        cat: sr_init.CachedScoreStatsRunner(
            lays_by_cat[cat],
            arrays_va_by_cat[cat],
            jets_va_by_cat[cat],
            scores_va_nom[cat],
            scores_va_jets[cat],
            warped_init[cat],
            chunk_size=chunk_size,
            weight_dtype=np.float64,
            base_stats=None if base_stats_va_by_cat is None else base_stats_va_by_cat.get(cat),
            optimize_score_warp=True,
            **(data_va_by_cat.get(cat, {}) if data_va_by_cat is not None else {}),
        )
        for cat in categories
    }

    @jax.jit
    def obj_and_grad(st_dict):
        return jax.value_and_grad(
            lambda s: joint_stats.category_template_objective(
                categories, s, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=False
            ),
            has_aux=True,
        )(st_dict)

    @jax.jit
    def val_obj(st_dict):
        return joint_stats.category_template_objective(
            categories, st_dict, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=True
        )

    cur = params_init
    prev_cur = params_init
    last_upd = None
    best_score = np.inf
    best_params = params_init
    best_aux = None
    history = []

    for it in range(int(steps) + 1):
        frac = min(it / max(int(steps), 1), 1.0)
        tau = float(tau_start * (tau_end / tau_start) ** frac)
        if it % eval_every == 0 or it == steps:
            st_va = {cat: va_runners[cat].statistics(cur[cat], 1.0, True) for cat in categories}
            vl, vaux = val_obj(st_va)
            ok = bool(vaux["fit_ok"]) and np.isfinite(float(vl))
            spurs = {c: float(vaux[f"{c}_Z_spur"]) for c in categories}
            cur_z = float(vaux["joint_Z"])
            if ok and float(vl) < best_score:
                best_score = float(vl)
                best_params = jax.tree_util.tree_map(lambda a: jnp.array(a) if eqx.is_array(a) else a, cur)
                best_aux = vaux
            row = {
                "step": it,
                "stage": "score_warp",
                "tau": tau,
                "val_hard_Z": cur_z,
                "val_loss": float(vl),
                "fit_ok": ok,
                "spurious": spurs,
                "js_pass_fail": {c: float(vaux[f"{c}_js_pass_fail"]) for c in categories},
            }
            history.append(row)
            log(
                f"  warp step {it:03d} tau={tau:.3f}: val hard joint_Z={cur_z:.4f} "
                f"loss={float(vl):.4f} spur={[round(spurs[c], 3) for c in categories]} ok={ok}"
            )
        if it == steps:
            break
        st_tr = {cat: tr_runners[cat].statistics(cur[cat], tau, False) for cat in categories}
        (loss, aux), g_st = obj_and_grad(st_tr)
        tr_ok = bool(np.asarray(aux["fit_ok"]).item()) and bool(np.isfinite(float(loss)))
        if not tr_ok and last_upd is not None:
            scale_bt = 0.5
            for bt in range(4):
                trial_cur = _proj_cuts3({
                    c: (
                        prev_cur[c][0] + scale_bt * last_upd[c][0],
                        prev_cur[c][1] + scale_bt * last_upd[c][1],
                        eqx.apply_updates(
                            prev_cur[c][2],
                            jax.tree_util.tree_map(lambda a: scale_bt * a if eqx.is_array(a) else a, last_upd[c][2]),
                        ),
                    )
                    for c in categories
                })
                st_tr = {cat: tr_runners[cat].statistics(trial_cur[cat], tau, False) for cat in categories}
                (loss, aux), g_st = obj_and_grad(st_tr)
                tr_ok = bool(np.asarray(aux["fit_ok"]).item()) and bool(np.isfinite(float(loss)))
                if tr_ok:
                    cur = trial_cur
                    log(f"  warp step {it:03d}: restored feasible region after {bt + 1} step-halving(s)")
                    break
                scale_bt *= 0.5
        if not tr_ok:
            log(f"  warp stopping early at step {it}: non-converged training fit")
            break
        prev_cur = cur
        grads = {cat: tr_runners[cat].backprop(cur[cat], tau, g_st[cat]) for cat in categories}
        upd, opt_state = opt.update(grads, opt_state, cur)
        scaled_upd = {}
        for cat in categories:
            u_lo, u_sp, u_w = upd[cat]
            _, _, w_cur = cur[cat]
            u_lo = jnp.clip(u_lo, -0.012, 0.012)
            u_sp = jnp.clip(u_sp, -0.012, 0.012)
            u_w_scaled = jax.tree_util.tree_map(
                lambda u, p: (u * warp_ratio - float(l2_warp) * float(lr_warp) * p) if eqx.is_array(p) else u,
                u_w,
                w_cur,
            )
            scaled_upd[cat] = (u_lo, u_sp, u_w_scaled)
        last_upd = scaled_upd
        cur = _proj_cuts3({
            c: (
                cur[c][0] + scaled_upd[c][0],
                cur[c][1] + scaled_upd[c][1],
                eqx.apply_updates(cur[c][2], scaled_upd[c][2]),
            )
            for c in categories
        })

    curved_boxes = {
        cat: eqx.tree_at(lambda m: (m.lower, m.log_span, m.score_warp), warped_init[cat], best_params[cat], is_leaf=lambda x: x is None)
        for cat in categories
    }
    if thr_env_by_cat is not None:
        bs_w = 65536
        for cat in categories:
            thr_c = thr_env_by_cat.get(cat)
            bx = curved_boxes[cat]
            if thr_c is None or bx.score_warp is None:
                continue
            if bx.score_warp.max_delta_06 is not None:
                margin = float(bx.score_warp.max_delta_06)
            else:
                wfn = eqx.filter_jit(bx.score_warp)
                sc_va = scores_va_nom[cat]
                diffs = []
                for s in range(0, len(sc_va), bs_w):
                    e = min(s + bs_w, len(sc_va))
                    sw_b = np.asarray(wfn(jnp.asarray(sc_va[s:e], dtype=jnp.float32)), dtype=np.float32)
                    diffs.append(np.abs(sw_b[:, (0, 6)] - sc_va[s:e][:, (0, 6)]))
                dw = float(np.percentile(np.concatenate(diffs, axis=0), 99.95)) if diffs else 0.0
                margin = max(0.12, dw + 0.05)
            curved_boxes[cat] = sr_init.project_box_to_envelope(bx, thr_c, warp_margin=margin)
    return curved_boxes, best_aux, history


def _classifier_trainable_mask(clf, mode):
    spec = jax.tree_util.tree_map(lambda _: False, clf)
    if isinstance(clf, (TabularResMLP, PLRGatedClassifier)):
        if mode == "all":
            spec = jax.tree_util.tree_map(eqx.is_inexact_array, clf)
            return eqx.tree_at(lambda m: m.pre, spec, replace_fn=lambda m: jax.tree_util.tree_map(lambda _: False, m))
        return eqx.tree_at(
            lambda m: (m.out_norm, m.class_head, m.blocks[-1]),
            spec,
            (
                jax.tree_util.tree_map(eqx.is_inexact_array, clf.out_norm),
                jax.tree_util.tree_map(eqx.is_inexact_array, clf.class_head),
                jax.tree_util.tree_map(eqx.is_inexact_array, clf.blocks[-1]),
            ),
        )
    if isinstance(clf, Network):
        if mode == "all":
            return eqx.tree_at(
                lambda m: (m.body, m.class_head),
                spec,
                (
                    jax.tree_util.tree_map(eqx.is_inexact_array, clf.body),
                    jax.tree_util.tree_map(eqx.is_inexact_array, clf.class_head),
                ),
            )
        return eqx.tree_at(
            lambda m: m.class_head,
            spec,
            jax.tree_util.tree_map(eqx.is_inexact_array, clf.class_head),
        )
    if isinstance(clf, BlendedClassifier):
        if clf.freeze_nn:
            return eqx.tree_at(lambda m: m.blend_logit, spec, True)
        nn_mask = _classifier_trainable_mask(clf.nn, mode)
        return eqx.tree_at(lambda m: (m.nn, m.blend_logit), spec, (nn_mask, True))
    if isinstance(clf, StackedClassifier):
        if clf.freeze_nns:
            return eqx.tree_at(lambda m: m.stack_weights, spec, True)
        nns_mask = tuple(_classifier_trainable_mask(n, mode) for n in clf.nns)
        return eqx.tree_at(lambda m: (m.nns, m.stack_weights), spec, (nns_mask, True))
    return spec


def finetune_joint_end_to_end(
    categories,
    boxes_by_cat,
    arrays_tr_by_cat,
    jets_tr_by_cat,
    arrays_va_by_cat,
    jets_va_by_cat,
    lays_by_cat,
    setups_by_cat,
    *,
    base_stats_tr_by_cat=None,
    base_stats_va_by_cat=None,
    unfreeze_mode="all",
    steps=40,
    lr_nn=1e-4,
    lr_cuts=2e-2,
    lr_warp=1e-3,
    tau_start=0.25,
    tau_end=0.04,
    eval_every=10,
    chunk_size=16384,
    beta_sup=0.0,
    decor_weight=0.5,
    sup_batch_size=8192,
    qcd_batch_size=4096,
    tau_cvm=0.20,
    weight_decay=1e-4,
    seed=20261127,
    thr_env_by_cat=None,
    warp_margin=0.25,
):
    """End-to-end joint differentiable training of NN classifier weights + 2-sided SR boxes on MC.

    Minimizes the standard 3-channel profile-likelihood objective (-Z_joint + sum lambda_spur * Z_spur^2)
    with optional auxiliary supervised CE + float64 Smooth-CvM regularization when beta_sup > 0.
    """
    if unfreeze_mode not in ("all", "top"):
        raise ValueError(f"Unsupported unfreeze_mode: {unfreeze_mode}")

    def _proj_e2e_box(cat, bx, init_faces=False):
        thr_c = None if thr_env_by_cat is None else thr_env_by_cat.get(cat)
        if thr_c is None:
            return bx
        if init_faces:
            return sr_init.project_box_to_envelope(bx, thr_c, warp_margin=warp_margin)
        lo_n, lsp_n = sr_init.project_cuts_to_envelope(bx.lower, bx.log_span, min_span=bx.min_span, thr_env=thr_c, warp_margin=warp_margin)
        return eqx.tree_at(lambda m: (m.lower, m.log_span), bx, (lo_n, lsp_n))

    live_boxes = {
        cat: _proj_e2e_box(cat, dataclasses.replace(boxes_by_cat[cat], freeze_classifier=False), init_faces=True)
        for cat in categories
    }

    def trainable_mask(model):
        spec = jax.tree_util.tree_map(lambda _: False, model)
        spec = eqx.tree_at(lambda m: (m.lower, m.log_span), spec, (True, True))
        if model.score_warp is not None:
            spec = eqx.tree_at(
                lambda m: m.score_warp,
                spec,
                jax.tree_util.tree_map(eqx.is_inexact_array, model.score_warp),
            )
        clf_spec = _classifier_trainable_mask(model.classifier, unfreeze_mode)
        return eqx.tree_at(lambda m: m.classifier, spec, clf_spec)

    tr_runners = {
        cat: vtrain.StatsRunner(
            lays_by_cat[cat],
            arrays_tr_by_cat[cat],
            jets_tr_by_cat[cat],
            chunk_size,
            weight_dtype=np.float64,
            base_stats=None if base_stats_tr_by_cat is None else base_stats_tr_by_cat.get(cat),
        )
        for cat in categories
    }
    va_runners = {
        cat: vtrain.StatsRunner(
            lays_by_cat[cat],
            arrays_va_by_cat[cat],
            jets_va_by_cat[cat],
            chunk_size,
            weight_dtype=np.float64,
            base_stats=None if base_stats_va_by_cat is None else base_stats_va_by_cat.get(cat),
        )
        for cat in categories
    }

    # Optional auxiliary supervised CE + CvM state on MC
    sup_ctx = {}
    if float(beta_sup) > 0.0:
        for cat in categories:
            tr_a = arrays_tr_by_cat[cat]
            n_cls = len(tr_a.get("class_names", CLASSES_6)) if "class_names" in tr_a else 6
            w_sup = safe_balanced_weights(tr_a, n_classes=n_cls)
            qcd_cls = n_cls - 1
            qcd_idx = np.flatnonzero(tr_a["cls"] == qcd_cls)
            rho_j = soft_qcd = w_qcd = None
            eff_lam_cvm = 0.0
            if float(decor_weight) > 0.0 and "extra" in tr_a and len(qcd_idx) > 0:
                w_qcd = np.maximum(w_sup[qcd_idx], 0.0).astype(np.float32)
                cvm_st = cvm.prepare_cvm_targets(tr_a["extra"][qcd_idx], w_qcd.astype(np.float64), n_bins=12)
                rho_j = jnp.asarray(cvm_st["rho"])
                soft_qcd = cvm.soft_bin_memberships_np(
                    tr_a["extra"][qcd_idx],
                    log_mask=cvm_st["log_mask"],
                    edges=cvm_st["edges"],
                    tau_edges=cvm_st["tau_edges"],
                )
                pick_ce = np.arange(min(len(w_sup), sup_batch_size))
                pick_q = np.arange(min(len(qcd_idx), max(qcd_batch_size, 16384)))
                lg0 = np.asarray(_forward_logits(live_boxes[cat].classifier, tr_a["X"][pick_ce], inference=True))
                ce0 = float(
                    np.sum(w_sup[pick_ce] * (-lg0[np.arange(len(pick_ce)), tr_a["cls"][pick_ce]] +
                                             np.log(np.exp(lg0 - lg0.max(1, keepdims=True)).sum(1)) + lg0.max(1)))
                    / max(float(w_sup[pick_ce].sum()), 1e-12)
                )
                lq0 = _forward_logits(live_boxes[cat].classifier, tr_a["X"][qcd_idx[pick_q]], inference=True)
                cvm0 = float(
                    cvm.cvm_decorrelation_loss(
                        lq0, jnp.asarray(soft_qcd[pick_q]), jnp.asarray(w_qcd[pick_q]), rho_j,
                        signal_classes=live_boxes[cat].signal_classes, tau_score=tau_cvm,
                    )
                )
                eff_lam_cvm = float(decor_weight) * min(cvm.calibrate_cvm_scale(ce0, max(cvm0, 1e-2)), 30.0)

            sig_cls = tuple(live_boxes[cat].signal_classes)

            def _make_sup_grad(eff_lam, rho_ref):
                def sup_loss(box_net, xb, yb, wb, xq, bq, wq, s_key):
                    k1, k2 = jax.random.split(s_key)
                    logits = _forward_logits(box_net.classifier, xb, key=k1, inference=False)
                    ce = jnp.sum(wb * -jax.nn.log_softmax(logits, axis=1)[jnp.arange(len(yb)), yb]) / jnp.maximum(jnp.sum(wb), 1e-12)
                    if eff_lam > 0.0 and rho_ref is not None:
                        lq = _forward_logits(box_net.classifier, xq, key=k2, inference=False)
                        cvm_l = cvm.cvm_decorrelation_loss(
                            lq, bq, wq, rho_ref, signal_classes=sig_cls, tau_score=tau_cvm
                        )
                        return ce + float(eff_lam) * cvm_l
                    return ce

                return eqx.filter_jit(eqx.filter_grad(sup_loss))

            sup_ctx[cat] = {
                "w_sup": w_sup,
                "qcd_idx": qcd_idx,
                "soft_qcd": soft_qcd,
                "w_qcd": w_qcd,
                "rho": rho_j,
                "eff_lam_cvm": eff_lam_cvm,
                "grad_fn": _make_sup_grad(eff_lam_cvm, rho_j),
            }

    opts = {}
    opt_states = {}
    sched = optax.cosine_decay_schedule(float(lr_nn), max(steps, 1), alpha=0.1)
    warp_ratio = float(lr_warp) / max(float(lr_nn), 1e-12)
    for cat in categories:
        mask = trainable_mask(live_boxes[cat])
        params = eqx.filter(live_boxes[cat], mask)
        cut_ratio = float(lr_cuts) / max(float(lr_nn), 1e-12)
        opt = optax.adamw(learning_rate=sched, weight_decay=float(weight_decay))
        opts[cat] = (opt, mask, cut_ratio)
        opt_states[cat] = opt.init(params)

    @jax.jit
    def obj_and_grad(st_dict):
        return jax.value_and_grad(
            lambda s: joint_stats.category_template_objective(
                categories, s, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=False
            ),
            has_aux=True,
        )(st_dict)

    @jax.jit
    def val_obj(st_dict):
        return joint_stats.category_template_objective(
            categories, st_dict, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=True
        )

    rng = np.random.default_rng(seed)
    cur_boxes = live_boxes
    prev_boxes = live_boxes
    last_deltas = None
    best_score = np.inf
    best_boxes = live_boxes
    best_aux = None
    history = []

    for it in range(steps + 1):
        frac = min(it / max(steps, 1), 1.0)
        tau = float(tau_start * (tau_end / tau_start) ** frac)
        if it % eval_every == 0 or it == steps:
            st_va = {cat: va_runners[cat].statistics(cur_boxes[cat], 1.0, True) for cat in categories}
            vl, vaux = val_obj(st_va)
            ok = bool(np.asarray(vaux["fit_ok"]).item()) and bool(np.isfinite(float(vl)))
            spurs = {c: float(vaux[f"{c}_Z_spur"]) for c in categories}
            if ok and float(vl) < best_score:
                best_score = float(vl)
                best_boxes = cur_boxes
                best_aux = vaux
            row = {
                "step": int(it),
                "tau": float(tau),
                "val_hard_Z": float(vaux["joint_Z"]),
                "val_loss": float(vl),
                "fit_ok": bool(ok),
                "spurious": spurs,
                "js_pass_fail": {c: float(vaux[f"{c}_js_pass_fail"]) for c in categories},
            }
            history.append(row)
            log(
                f"  e2e step {it:03d} tau={tau:.3f}: val hard joint_Z={row['val_hard_Z']:.4f} "
                f"loss={row['val_loss']:.4f} spur={[round(spurs[c], 3) for c in categories]} ok={ok}"
            )
        if it == steps:
            break
        st_tr = {cat: tr_runners[cat].statistics(cur_boxes[cat], tau, False) for cat in categories}
        (loss, aux), g_st = obj_and_grad(st_tr)
        tr_ok = bool(np.asarray(aux["fit_ok"]).item()) and bool(np.isfinite(float(loss)))
        if not tr_ok and last_deltas is not None:
            scale_bt = 0.5
            for bt in range(4):
                trial_boxes = {
                    cat: _proj_e2e_box(
                        cat,
                        eqx.apply_updates(
                            prev_boxes[cat],
                            jax.tree_util.tree_map(lambda d: d * scale_bt if d is not None else None, last_deltas[cat], is_leaf=lambda x: x is None),
                        ),
                    )
                    for cat in categories
                }
                st_tr = {cat: tr_runners[cat].statistics(trial_boxes[cat], tau, False) for cat in categories}
                (loss, aux), g_st = obj_and_grad(st_tr)
                tr_ok = bool(np.asarray(aux["fit_ok"]).item()) and bool(np.isfinite(float(loss)))
                if tr_ok:
                    cur_boxes = trial_boxes
                    log(f"  e2e step {it:03d}: restored feasible region after {bt + 1} step-halving(s)")
                    break
                scale_bt *= 0.5
        if not tr_ok:
            log(f"  e2e stopping at step {it}: non-converged training fit")
            break
        prev_boxes = cur_boxes
        next_boxes = {}
        cur_deltas = {}
        for ci, cat in enumerate(categories):
            opt, mask, cut_ratio = opts[cat]
            grads = tr_runners[cat].backprop(cur_boxes[cat], tau, g_st[cat])
            fgrads = eqx.filter(grads, mask)
            if float(beta_sup) > 0.0:
                tr_a = arrays_tr_by_cat[cat]
                ctx = sup_ctx[cat]
                bs = min(int(sup_batch_size), len(tr_a["w"]))
                idx = rng.integers(0, len(tr_a["w"]), size=bs)
                if len(ctx["qcd_idx"]) > 0 and ctx["soft_qcd"] is not None:
                    qbs = min(int(qcd_batch_size), len(ctx["qcd_idx"]))
                    qi = rng.integers(0, len(ctx["qcd_idx"]), size=qbs)
                    qev = ctx["qcd_idx"][qi]
                    xq, bq, wq = tr_a["X"][qev], ctx["soft_qcd"][qi], ctx["w_qcd"][qi]
                else:
                    xq = tr_a["X"][:1]
                    bq = jnp.zeros((1, 3, 12), dtype=jnp.float32)
                    wq = jnp.zeros((1,), dtype=jnp.float32)
                skey = jax.random.PRNGKey(seed + it * 17 + ci)
                sgrads = ctx["grad_fn"](
                    cur_boxes[cat],
                    tr_a["X"][idx],
                    tr_a["cls"][idx].astype(np.int32),
                    ctx["w_sup"][idx],
                    xq,
                    bq,
                    wq,
                    skey,
                )
                fsgrads = eqx.filter(sgrads, mask)
                fgrads = jax.tree_util.tree_map(
                    lambda a, b: a + float(beta_sup) * b if (a is not None and b is not None) else (a if a is not None else b),
                    fgrads,
                    fsgrads,
                    is_leaf=lambda x: x is None,
                )
            fparams = eqx.filter(cur_boxes[cat], mask)
            upd, opt_states[cat] = opt.update(fgrads, opt_states[cat], fparams)
            upd = eqx.tree_at(lambda m: (m.lower, m.log_span), upd, (upd.lower * cut_ratio, upd.log_span * cut_ratio))
            if cur_boxes[cat].score_warp is not None and upd.score_warp is not None:
                upd = eqx.tree_at(
                    lambda m: m.score_warp,
                    upd,
                    jax.tree_util.tree_map(lambda a: a * warp_ratio if eqx.is_array(a) else a, upd.score_warp),
                )
            cur_deltas[cat] = upd
            next_boxes[cat] = _proj_e2e_box(cat, eqx.apply_updates(cur_boxes[cat], upd))
        last_deltas = cur_deltas
        cur_boxes = next_boxes

    return best_boxes, best_aux, history


def finetune_resmlp_and_boxes(
    categories,
    boxes_by_cat,
    arrays_tr_by_cat,
    jets_tr_by_cat,
    arrays_va_by_cat,
    jets_va_by_cat,
    lays_by_cat,
    setups_by_cat,
    *,
    steps=30,
    lr_head=2e-5,
    lr_cuts=5e-3,
    tau=0.05,
    eval_every=10,
    chunk_size=16384,
    max_spur_z=None,
):
    """Compatibility wrapper forwarding to finetune_joint_end_to_end with top-layer unfreezing."""
    del max_spur_z
    return finetune_joint_end_to_end(
        categories,
        boxes_by_cat,
        arrays_tr_by_cat,
        jets_tr_by_cat,
        arrays_va_by_cat,
        jets_va_by_cat,
        lays_by_cat,
        setups_by_cat,
        unfreeze_mode="top",
        steps=steps,
        lr_nn=lr_head,
        lr_cuts=lr_cuts,
        tau_start=tau,
        tau_end=tau,
        eval_every=eval_every,
        chunk_size=chunk_size,
        beta_sup=0.0,
    )
