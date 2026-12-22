"""Stage-2 (ml_jax) Neural training backend (PLRNet & EventParTV26) with fold-internal HPO and GPU support."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from event_part_v26 import (
    EventParTV26,
    _apply_dropout,
    disco_sq,
    mode_penalty,
    stratified_disco_sq_with_activity,
)
from features_v26 import apply_score_filter_masks, build_target_labels
from metrics_and_sr_v26 import compute_qcd_decorrelation_metrics, roc_auc_and_tail
from stage2_common import (
    TARGET_CLASS_MAP,
    allocate_fold_output_dir,
    apply_tabular_preprocessor,
    assert_arrays_blinded,
    compute_prior_log_offsets,
    fit_tabular_preprocessor,
    get_fold_masks,
    get_peak_rss_mb,
    get_subset_specs,
    logits_to_signal_logit_and_score,
    normalize_training_weights,
    resolve_latest_complete_fold_dir,
    validate_neural_hpo_config,
)

PASS_WIN_VSC_MIN = 0.10
PASS_WIN_MASS_MIN_GEV = 50.0
PASS_WIN_MASS_MAX_GEV = 150.0
DECOR_QCD_VSC_MIN = 0.01
FAIL_NEAR_VSC_MIN = 0.01
FAIL_NEAR_VSC_MAX = 0.10
FAIL_NEAR_MASS_MIN_GEV = 20.0
FAIL_NEAR_MASS_MAX_GEV = 250.0
MIN_DISCO_ACTIVE_FRAC = 0.99


class PLRNet(eqx.Module):
    """Periodic-Linear-SiLU Tabular ResNet for Paradigm A."""

    freqs: jax.Array
    proj: eqx.nn.Linear
    blocks: list
    lns: list
    head: eqx.nn.Linear
    n_classes: int = eqx.field(static=True)
    dropout: float = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        n_classes: int = 1,
        n_freq: int = 8,
        width: int = 192,
        n_blocks: int = 3,
        *,
        freq_scale: float = 0.03,
        dropout: float = 0.0,
        key=None,
    ):
        if isinstance(dropout, bool) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        if float(freq_scale) <= 0.0:
            raise ValueError(f"freq_scale must be > 0, got {freq_scale!r}")
        ks = jax.random.split(key, 4 + 2 * n_blocks)
        self.n_classes = int(n_classes)
        self.dropout = float(dropout)
        self.freqs = jax.random.normal(ks[0], (in_dim, n_freq)) * float(freq_scale)
        self.proj = eqx.nn.Linear(in_dim * (2 * n_freq + 1), width, key=ks[1])
        self.blocks = [
            (
                eqx.nn.Linear(width, width, key=ks[3 + 2 * i]),
                eqx.nn.Linear(width, width, key=ks[4 + 2 * i]),
            )
            for i in range(n_blocks)
        ]
        self.lns = [eqx.nn.LayerNorm(width) for _ in range(n_blocks)]
        self.head = eqx.nn.Linear(width, self.n_classes, key=ks[2])

    def __call__(self, x: jax.Array, *, key=None, inference: bool = True) -> jax.Array:
        if (not inference) and self.dropout > 0.0:
            if key is None:
                raise ValueError("PLRNet requires explicit PRNG key when inference=False and dropout > 0")
            ks = jax.random.split(key, 2 * len(self.blocks) + 1)
        else:
            ks = [None] * (2 * len(self.blocks) + 1)
        ang = 2.0 * jnp.pi * x[:, None] * self.freqs
        emb = jnp.concatenate([x, jnp.sin(ang).reshape(-1), jnp.cos(ang).reshape(-1)], axis=0)
        h = _apply_dropout(jax.nn.silu(self.proj(emb)), self.dropout, key=ks[-1], inference=inference)
        for i, ((l1, l2), ln) in enumerate(zip(self.blocks, self.lns)):
            r = _apply_dropout(jax.nn.silu(l1(ln(h))), self.dropout, key=ks[2 * i], inference=inference)
            r = _apply_dropout(l2(r), self.dropout, key=ks[2 * i + 1], inference=inference)
            h = h + r
        out = self.head(h)
        return out[0] if self.n_classes == 1 else out


def _compute_decorrelation_with_activity(
    p_sig_prob: jax.Array,
    bm: jax.Array,
    wq: jax.Array,
    bstr: jax.Array,
    *,
    decor_mode: str,
    mass_min_gev: float = 20.0,
    mass_max_gev: float = 250.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute background-only mass decorrelation penalty and per-stratum activity flags."""
    if decor_mode == "none":
        return jnp.asarray(0.0, dtype=jnp.float32), jnp.zeros(5, dtype=jnp.float32)
    span = max(float(mass_max_gev - mass_min_gev), 1.0)
    m_norm = (jnp.clip(bm, mass_min_gev, mass_max_gev) - mass_min_gev) / span
    w_pos = jnp.maximum(wq, 0.0)
    sw = jnp.sum(w_pos)
    sw2 = jnp.sum(w_pos * w_pos)
    n_eff = jnp.where(sw2 > 0.0, (sw * sw) / jnp.maximum(sw2, 1e-18), 0.0)
    active_global = (sw > 1e-12) & (n_eff >= 16.0)

    if decor_mode == "disco":
        val = jnp.where(active_global, disco_sq(p_sig_prob, m_norm, w_pos), 0.0)
        return val, jnp.zeros(5, dtype=jnp.float32)
    if decor_mode == "strat_disco":
        val, act_vec = stratified_disco_sq_with_activity(
            p_sig_prob, m_norm, w_pos, bstr, n_strata=5, min_eff_n=16.0
        )
        return val, act_vec
    if decor_mode == "mode":
        val = jnp.where(active_global, mode_penalty(p_sig_prob, m_norm, w_pos, order=1), 0.0)
        return val, jnp.zeros(5, dtype=jnp.float32)
    raise ValueError(f"Unknown decor_mode: {decor_mode}")


def compute_decorrelation_term(
    p_sig_prob: jax.Array,
    bm: jax.Array,
    wq: jax.Array,
    bstr: jax.Array,
    *,
    decor_mode: str,
    mass_min_gev: float = 20.0,
    mass_max_gev: float = 250.0,
) -> jax.Array:
    """Compute background-only mass decorrelation penalty over [mass_min_gev, mass_max_gev]."""
    val, _ = _compute_decorrelation_with_activity(
        p_sig_prob,
        bm,
        wq,
        bstr,
        decor_mode=decor_mode,
        mass_min_gev=mass_min_gev,
        mass_max_gev=mass_max_gev,
    )
    return val


def _classification_per_event_loss(
    logits: jax.Array,
    by: jax.Array,
    *,
    target_mode: str,
    tail_alpha: float,
) -> tuple[jax.Array, jax.Array]:
    """Return (per_event_loss, p_sig_prob) with frozen tail_mult (stop_gradient) for XGB/LGB parity."""
    if target_mode == "binary":
        bce = optax.sigmoid_binary_cross_entropy(logits, by.astype(jnp.float32))
        p = jax.nn.sigmoid(logits)
        tail_mult = jax.lax.stop_gradient(jnp.where(by < 0.5, 1.0 + tail_alpha * (p * p), 1.0))
        return bce * tail_mult, p

    ce = optax.softmax_cross_entropy_with_integer_labels(logits, by)
    pr = jax.nn.softmax(logits, axis=-1)
    sig_cols = TARGET_CLASS_MAP[target_mode]["sig_cols"]
    p_sig_prob = jnp.sum(pr[:, jnp.array(sig_cols)], axis=-1)
    is_bkg = by >= len(sig_cols)
    tail_mult = jax.lax.stop_gradient(
        jnp.where(is_bkg, 1.0 + tail_alpha * (p_sig_prob * p_sig_prob), 1.0)
    )
    return ce * tail_mult, p_sig_prob


def _build_sampler_pools(
    tr_idx: np.ndarray,
    y_tgt: np.ndarray,
    wn_tr: np.ndarray,
    target_mode: str,
) -> dict[str, Any]:
    """Precompute per-class sampling pools & probabilities inside tr_idx (positive weights only)."""
    pos_m = wn_tr > 0.0
    pos_idx = tr_idx[pos_m]
    pos_y = y_tgt[pos_idx]
    pos_w = wn_tr[pos_m]

    sig_cols = TARGET_CLASS_MAP[target_mode]["sig_cols"]
    bkg_cols = TARGET_CLASS_MAP[target_mode]["bkg_cols"]
    n_cls = TARGET_CLASS_MAP[target_mode]["n_classes"]

    sig_pools: list[tuple[int, np.ndarray, np.ndarray]] = []
    for c in sig_cols:
        mc = pos_y == c
        if np.any(mc):
            p = pos_w[mc] / np.sum(pos_w[mc])
            cdf = np.cumsum(p, dtype=np.float64)
            cdf[-1] = 1.0
            sig_pools.append((c, pos_idx[mc], cdf))

    bkg_pools: list[tuple[int, np.ndarray, np.ndarray]] = []
    for c in bkg_cols:
        mc = pos_y == c
        if np.any(mc):
            p = pos_w[mc] / np.sum(pos_w[mc])
            cdf = np.cumsum(p, dtype=np.float64)
            cdf[-1] = 1.0
            bkg_pools.append((c, pos_idx[mc], cdf))

    if not sig_pools or not bkg_pools:
        raise ValueError("Empty signal or background sampling pool")

    return {
        "target_mode": target_mode,
        "qcd_cls": (0 if target_mode == "binary" else n_cls - 1),
        "sig_pools": sig_pools,
        "bkg_pools": bkg_pools,
    }


def _build_qcd_strat_pools(
    tr_idx: np.ndarray,
    is_qcd: np.ndarray,
    fit_vsc: np.ndarray,
    fit_m: np.ndarray,
    ch_id: np.ndarray,
    w: np.ndarray,
    mass_min_gev: float,
    mass_max_gev: float,
) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
    """Build per-channel Pass+Fail_near QCD (fit_vsc >= 0.01) pools for dedicated stratified DisCo minibatches."""
    m_dec = (
        (w[tr_idx] > 0.0)
        & (is_qcd[tr_idx] == 1)
        & (fit_vsc[tr_idx] >= DECOR_QCD_VSC_MIN)
        & np.isfinite(fit_m[tr_idx])
        & (fit_m[tr_idx] >= mass_min_gev)
        & (fit_m[tr_idx] <= mass_max_gev)
    )
    dec_idx = tr_idx[m_dec]
    if len(dec_idx) == 0:
        return []
    dec_w = np.maximum(w[dec_idx], 0.0)
    dec_ch = ch_id[dec_idx]
    tot_w = float(np.sum(dec_w))
    if tot_w <= 0.0:
        return []
    pools: list[tuple[int, np.ndarray, np.ndarray, float]] = []
    for c in range(5):
        mc = dec_ch == c
        if not np.any(mc):
            continue
        wc = dec_w[mc]
        swc = float(np.sum(wc))
        if swc <= 0.0:
            continue
        p_c = wc / swc
        cdf_c = np.cumsum(p_c, dtype=np.float64)
        cdf_c[-1] = 1.0
        pools.append((c, dec_idx[mc], cdf_c, swc / tot_w))
    return pools


def _build_qcd_decor_pool(
    tr_idx: np.ndarray,
    is_qcd: np.ndarray,
    fit_vsc: np.ndarray,
    fit_m: np.ndarray,
    w: np.ndarray,
    mass_min_gev: float,
    mass_max_gev: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build importance-sampling Pass+Fail_near QCD (fit_vsc >= 0.01) pool over [mass_min_gev, mass_max_gev] for disco/mode."""
    m_dec = (
        (w[tr_idx] > 0.0)
        & (is_qcd[tr_idx] == 1)
        & (fit_vsc[tr_idx] >= DECOR_QCD_VSC_MIN)
        & np.isfinite(fit_m[tr_idx])
        & (fit_m[tr_idx] >= mass_min_gev)
        & (fit_m[tr_idx] <= mass_max_gev)
    )
    dec_idx = tr_idx[m_dec]
    if len(dec_idx) == 0:
        return None
    dec_w = np.maximum(w[dec_idx], 0.0).astype(np.float64)
    tot_w = float(np.sum(dec_w))
    if tot_w <= 0.0:
        return None
    cdf = np.cumsum(dec_w / tot_w, dtype=np.float64)
    cdf[-1] = 1.0
    return dec_idx, cdf


def _sample_qcd_decor_batch(
    rng: np.random.Generator,
    pool_idx: np.ndarray,
    cdf: np.ndarray,
    n_dec: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw importance-sampled Pass+Fail_near QCD minibatch with uniform weights (Kish n_eff == n_dec)."""
    chosen = _draw_from_cdf(rng, pool_idx, cdf, int(n_dec))
    return chosen, np.ones(int(n_dec), dtype=np.float32)


def _draw_from_cdf(rng: np.random.Generator, pool_idx: np.ndarray, cdf: np.ndarray, cnt: int) -> np.ndarray:
    pick = np.clip(np.searchsorted(cdf, rng.random(cnt), side="right"), 0, len(pool_idx) - 1)
    return pool_idx[pick]


def _sample_stratified_batch(
    rng: np.random.Generator,
    pools: dict[str, Any],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a balanced stratified minibatch (indices, importance_weights) via precomputed CDFs."""
    sig_b = batch_size // 2
    bkg_b = batch_size - sig_b

    idx_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []

    sig_pools = pools["sig_pools"]
    n_sig_cls = len(sig_pools)
    q_s, r_s = divmod(sig_b, n_sig_cls)
    for i, (_, pool_idx, cdf) in enumerate(sig_pools):
        cnt = q_s + (1 if i < r_s else 0)
        if cnt <= 0:
            continue
        chosen = _draw_from_cdf(rng, pool_idx, cdf, cnt)
        idx_parts.append(chosen)
        w_cls = (0.5 * float(batch_size) / float(n_sig_cls)) / float(cnt)
        w_parts.append(np.full(cnt, w_cls, dtype=np.float32))

    bkg_pools = pools["bkg_pools"]
    n_bkg_cls = len(bkg_pools)
    qcd_cls = pools["qcd_cls"]
    qcd_entry = [e for e in bkg_pools if e[0] == qcd_cls]
    nonq_entries = [e for e in bkg_pools if e[0] != qcd_cls]

    if pools["target_mode"] != "binary" and qcd_entry and nonq_entries:
        qcd_cnt = bkg_b // 2
        rem_b = bkg_b - qcd_cnt
        counts_map = {qcd_cls: qcd_cnt}
        q_b, r_b = divmod(rem_b, len(nonq_entries))
        for i, (cid, _, _) in enumerate(nonq_entries):
            counts_map[cid] = q_b + (1 if i < r_b else 0)
    else:
        counts_map = {}
        q_b, r_b = divmod(bkg_b, n_bkg_cls)
        for i, (cid, _, _) in enumerate(bkg_pools):
            counts_map[cid] = q_b + (1 if i < r_b else 0)

    for cid, pool_idx, cdf in bkg_pools:
        cnt = counts_map[cid]
        if cnt <= 0:
            continue
        chosen = _draw_from_cdf(rng, pool_idx, cdf, cnt)
        idx_parts.append(chosen)
        w_cls = (0.5 * float(batch_size) / float(n_bkg_cls)) / float(cnt)
        w_parts.append(np.full(cnt, w_cls, dtype=np.float32))

    return np.concatenate(idx_parts), np.concatenate(w_parts)


def _sample_qcd_strat_batch(
    rng: np.random.Generator,
    strat_pools: list[tuple[int, np.ndarray, np.ndarray, float]],
    n_per_ch: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a dedicated channel-stratified QCD minibatch guaranteeing Kish n_eff == n_per_ch >= 16 per stratum."""
    idx_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    n_present = len(strat_pools)
    for _, pool_idx, cdf, share in strat_pools:
        chosen = _draw_from_cdf(rng, pool_idx, cdf, n_per_ch)
        idx_parts.append(chosen)
        w_parts.append(np.full(n_per_ch, float(share * n_present), dtype=np.float32))
    return np.concatenate(idx_parts), np.concatenate(w_parts)


def _stratified_hpo_subsample(
    tr_idx: np.ndarray,
    y_tgt: np.ndarray,
    ch_id: np.ndarray,
    w: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Deterministic stratified subsample of tr_idx by (class, channel) for fixed-fraction HPO."""
    if fraction >= 0.9999:
        return tr_idx
    rng = np.random.default_rng(seed)
    chosen_parts: list[np.ndarray] = []
    pos_m = w[tr_idx] > 0.0
    pos_idx = tr_idx[pos_m]
    y_pos = y_tgt[pos_idx]
    ch_pos = ch_id[pos_idx]
    for cl in np.unique(y_pos):
        mc = y_pos == cl
        for ch in np.unique(ch_pos[mc]):
            cell = pos_idx[mc & (ch_pos == ch)]
            n_keep = max(min(len(cell), 20), int(round(len(cell) * float(fraction))))
            if n_keep >= len(cell):
                chosen_parts.append(cell)
            else:
                pick = rng.choice(len(cell), size=n_keep, replace=False)
                chosen_parts.append(np.sort(cell[pick]))
    out = np.sort(np.concatenate(chosen_parts))
    return out


def _build_val_decor_sample(
    va_idx: np.ndarray,
    wn_va: np.ndarray,
    w: np.ndarray,
    is_qcd: np.ndarray,
    fit_vsc: np.ndarray,
    fit_m: np.ndarray,
    ch_id: np.ndarray,
    *,
    decor_mode: str,
    mass_min_gev: float,
    mass_max_gev: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct unbiased weighted validation QCD decorrelation sample (fit_vsc >= 0.01; replace=True when subsampled)."""
    va_q_local = np.flatnonzero(
        (wn_va > 0.0)
        & (is_qcd[va_idx] == 1)
        & (fit_vsc[va_idx] >= DECOR_QCD_VSC_MIN)
        & np.isfinite(fit_m[va_idx])
        & (fit_m[va_idx] >= mass_min_gev)
        & (fit_m[va_idx] <= mass_max_gev)
    )
    if len(va_q_local) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    w_q = np.maximum(w[va_idx[va_q_local]], 0.0)
    sw = float(np.sum(w_q))
    if sw <= 0.0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    rng_vq = np.random.default_rng(seed + 7919)
    if decor_mode == "strat_disco":
        ch_q = ch_id[va_idx[va_q_local]]
        present_chs = [c for c in range(5) if np.any(ch_q == c)]
        per_ch_cap = max(16, 4095 // max(len(present_chs), 1))
        idx_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        for c in present_chs:
            mc = ch_q == c
            sub_loc = va_q_local[mc]
            wc = w_q[mc]
            swc = float(np.sum(wc))
            if swc <= 0.0:
                continue
            share_c = swc / sw
            if len(sub_loc) > per_ch_cap:
                pick = rng_vq.choice(sub_loc, size=per_ch_cap, replace=True, p=wc / swc)
                idx_parts.append(pick)
                w_parts.append(np.full(per_ch_cap, share_c * float(4095.0 / per_ch_cap), dtype=np.float32))
            else:
                idx_parts.append(sub_loc)
                w_parts.append(((wc / sw) * 4095.0).astype(np.float32))
        if not idx_parts:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        return np.concatenate(idx_parts), np.concatenate(w_parts)

    if len(va_q_local) > 4096:
        pw = w_q / sw
        chosen = rng_vq.choice(va_q_local, size=4096, replace=True, p=pw)
        return chosen, np.ones(4096, dtype=np.float32)
    return va_q_local, (w_q / np.mean(w_q)).astype(np.float32)


def _build_val_decor_boot_context(
    va_idx: np.ndarray,
    wn_va: np.ndarray,
    w_all: np.ndarray,
    is_qcd: np.ndarray,
    fit_vsc: np.ndarray,
    fit_m: np.ndarray,
    ch_id: np.ndarray,
    *,
    decor_mode: str,
    mass_min_gev: float,
    mass_max_gev: float,
) -> dict[str, Any] | None:
    """Precompute the full validation QCD pool needed for boot_tot DisCo variance estimation."""
    q_loc = np.flatnonzero(
        (wn_va > 0.0)
        & (is_qcd[va_idx] == 1)
        & (fit_vsc[va_idx] >= DECOR_QCD_VSC_MIN)
        & np.isfinite(fit_m[va_idx])
        & (fit_m[va_idx] >= mass_min_gev)
        & (fit_m[va_idx] <= mass_max_gev)
    )
    if len(q_loc) <= 16:
        return None
    wq_pool = np.maximum(w_all[va_idx[q_loc]], 0.0).astype(np.float64)
    if float(np.sum(wq_pool)) <= 0.0:
        return None
    mq_pool = fit_m[va_idx[q_loc]].astype(np.float32)
    sq_pool = ch_id[va_idx[q_loc]].astype(np.int32)
    ch_groups: list[tuple[int, np.ndarray]] = []
    per_ch_cap = 0
    if decor_mode == "strat_disco":
        present_chs = [c for c in range(5) if np.any(sq_pool == c)]
        per_ch_cap = max(16, 4095 // max(len(present_chs), 1))
        for c in present_chs:
            g_idx = np.flatnonzero(sq_pool == c)
            if float(np.sum(wq_pool[g_idx])) > 0.0:
                ch_groups.append((c, g_idx))
        if not ch_groups:
            return None
        eval_q_len = min(4096, sum(min(len(g_idx), per_ch_cap) for _, g_idx in ch_groups))
    else:
        eval_q_len = 4096 if len(q_loc) > 4096 else len(q_loc)
    return {
        "decor_mode": decor_mode,
        "q_loc": q_loc,
        "wq_pool": wq_pool,
        "mq_pool": mq_pool,
        "sq_pool": sq_pool,
        "ch_groups": ch_groups,
        "per_ch_cap": per_ch_cap,
        "eval_q_len": int(eval_q_len),
    }


def _bootstrap_val_decor_sd(
    boot_ctx: dict[str, Any],
    p_sig_va: np.ndarray,
    eval_decor_fn,
    *,
    boot_n: int,
    seed: int,
    mass_min_gev: float,
) -> float:
    """Estimate total validation DisCo bootstrap SD (row resample + MC subsample)."""
    decor_mode = str(boot_ctx["decor_mode"])
    q_loc = boot_ctx["q_loc"]
    wq_pool = boot_ctx["wq_pool"]
    mq_pool = boot_ctx["mq_pool"]
    sq_pool = boot_ctx["sq_pool"]
    eval_q_len = int(boot_ctx["eval_q_len"])
    pq_pool = np.asarray(p_sig_va, dtype=np.float32)[q_loc]
    n_q = len(q_loc)
    rng = np.random.default_rng(int(seed))
    b_vals = np.empty(int(boot_n), dtype=np.float64)
    ones_eval = jnp.ones(eval_q_len, dtype=jnp.float32)

    if decor_mode == "strat_disco":
        ch_groups = boot_ctx["ch_groups"]
        per_ch_cap = int(boot_ctx["per_ch_cap"])
        for bi in range(int(boot_n)):
            rep_groups: list[tuple[np.ndarray, np.ndarray, float]] = []
            sw_tot = 0.0
            for _, g_idx in ch_groups:
                n_c = len(g_idx)
                pick_c = rng.integers(0, n_c, size=n_c)
                mult_c = np.bincount(pick_c, minlength=n_c).astype(np.float64)
                w_rep_c = wq_pool[g_idx] * mult_c
                swc = float(np.sum(w_rep_c))
                if swc > 0.0:
                    rep_groups.append((g_idx, w_rep_c, swc))
                    sw_tot += swc
            if sw_tot <= 0.0:
                b_vals[bi] = 0.0
                continue
            idx_parts: list[np.ndarray] = []
            w_parts: list[np.ndarray] = []
            for g_idx, w_rep_c, swc in rep_groups:
                share_c = swc / sw_tot
                if len(g_idx) > per_ch_cap:
                    cdf = np.cumsum(w_rep_c)
                    pk = np.minimum(
                        np.searchsorted(cdf, rng.uniform(0.0, float(cdf[-1]), size=per_ch_cap), side="right"),
                        len(g_idx) - 1,
                    )
                    idx_parts.append(g_idx[pk])
                    w_parts.append(np.full(per_ch_cap, share_c * float(4095.0 / per_ch_cap), dtype=np.float32))
                else:
                    idx_parts.append(g_idx)
                    w_parts.append(((w_rep_c / sw_tot) * 4095.0).astype(np.float32))
            idx_cat = np.concatenate(idx_parts)
            p_sub = pq_pool[idx_cat]
            m_sub = mq_pool[idx_cat]
            s_sub = sq_pool[idx_cat]
            w_sub = np.concatenate(w_parts)
            pad_q = eval_q_len - len(idx_cat)
            if pad_q > 0:
                p_sub = np.concatenate([p_sub, np.zeros(pad_q, dtype=np.float32)])
                m_sub = np.concatenate([m_sub, np.full(pad_q, mass_min_gev, dtype=np.float32)])
                s_sub = np.concatenate([s_sub, np.zeros(pad_q, dtype=np.int32)])
                w_sub = np.concatenate([w_sub, np.zeros(pad_q, dtype=np.float32)])
            b_vals[bi] = float(
                eval_decor_fn(
                    jnp.asarray(p_sub[:eval_q_len]),
                    jnp.asarray(m_sub[:eval_q_len]),
                    jnp.asarray(w_sub[:eval_q_len]),
                    jnp.asarray(s_sub[:eval_q_len]),
                )
            )
    elif n_q > 4096:
        for bi in range(int(boot_n)):
            pick_q = rng.integers(0, n_q, size=n_q)
            mult_q = np.bincount(pick_q, minlength=n_q).astype(np.float64)
            w_rep = wq_pool * mult_q
            sw_rep = float(np.sum(w_rep))
            if sw_rep <= 0.0:
                b_vals[bi] = 0.0
                continue
            cdf = np.cumsum(w_rep)
            pk = np.minimum(
                np.searchsorted(cdf, rng.uniform(0.0, sw_rep, size=eval_q_len), side="right"),
                n_q - 1,
            )
            b_vals[bi] = float(
                eval_decor_fn(
                    jnp.asarray(pq_pool[pk]),
                    jnp.asarray(mq_pool[pk]),
                    ones_eval,
                    jnp.asarray(sq_pool[pk]),
                )
            )
    else:
        pad_q = eval_q_len - n_q
        pq_pad_j = jnp.asarray(np.concatenate([pq_pool, np.zeros(pad_q, dtype=np.float32)]) if pad_q > 0 else pq_pool)
        mq_pad_j = jnp.asarray(
            np.concatenate([mq_pool, np.full(pad_q, mass_min_gev, dtype=np.float32)]) if pad_q > 0 else mq_pool
        )
        sq_pad_j = jnp.asarray(np.concatenate([sq_pool, np.zeros(pad_q, dtype=np.int32)]) if pad_q > 0 else sq_pool)
        for bi in range(int(boot_n)):
            pick_q = rng.integers(0, n_q, size=n_q)
            mult_q = np.bincount(pick_q, minlength=n_q).astype(np.float64)
            w_rep = wq_pool * mult_q
            w_mean = float(np.mean(w_rep))
            if w_mean <= 0.0:
                b_vals[bi] = 0.0
                continue
            w_norm = (w_rep / w_mean).astype(np.float32)
            w_pad = np.concatenate([w_norm, np.zeros(pad_q, dtype=np.float32)]) if pad_q > 0 else w_norm
            b_vals[bi] = float(eval_decor_fn(pq_pad_j, mq_pad_j, jnp.asarray(w_pad), sq_pad_j))

    return float(np.std(b_vals, ddof=1)) if int(boot_n) > 1 else 0.0


class WarmupCosineLRSchedule:
    """Step-wise linear warmup followed by step-wise cosine decay to lr_floor and constant floor tail."""

    def __init__(
        self,
        *,
        peak_lr: float,
        warmup_epochs: int,
        cosine_epochs: int,
        steps_per_epoch: int,
        lr_floor_ratio: float,
        warmup_start_ratio: float = 0.05,
    ) -> None:
        if isinstance(warmup_epochs, bool) or int(warmup_epochs) < 1:
            raise ValueError(f"warmup_epochs must be int >= 1, got {warmup_epochs!r}")
        if isinstance(cosine_epochs, bool) or int(cosine_epochs) < 1:
            raise ValueError(f"cosine_epochs must be int >= 1, got {cosine_epochs!r}")
        if not (0.0 < float(lr_floor_ratio) < 1.0):
            raise ValueError(f"lr_floor_ratio must be in (0, 1), got {lr_floor_ratio!r}")
        self.peak_lr = float(peak_lr)
        self.warmup_epochs = int(warmup_epochs)
        self.cosine_epochs = int(cosine_epochs)
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.lr_floor_ratio = float(lr_floor_ratio)
        self.warmup_start_ratio = float(warmup_start_ratio)
        self.lr_floor = self.peak_lr * self.lr_floor_ratio

    def lr_for_step(self, epoch_1based: int, step_in_epoch_0based: int) -> float:
        """Return optimizer learning rate for 1-based epoch and 0-based step within epoch."""
        ep = int(epoch_1based)
        st_i = int(step_in_epoch_0based)
        if ep <= self.warmup_epochs:
            total_wu = max(1, self.warmup_epochs * self.steps_per_epoch)
            frac = min(1.0, max(0.0, float((ep - 1) * self.steps_per_epoch + st_i + 1) / float(total_wu)))
            return float(self.peak_lr * (self.warmup_start_ratio + (1.0 - self.warmup_start_ratio) * frac))
        decay_step = (ep - self.warmup_epochs - 1) * self.steps_per_epoch + st_i
        total_decay_steps = max(1, self.cosine_epochs * self.steps_per_epoch)
        if decay_step <= 0:
            return float(self.peak_lr)
        if decay_step >= total_decay_steps:
            return float(self.lr_floor)
        prog = float(decay_step) / float(total_decay_steps)
        return float(self.lr_floor + 0.5 * (self.peak_lr - self.lr_floor) * (1.0 + math.cos(math.pi * prog)))


def evaluate_neural_convergence(
    history: list[dict[str, Any]],
    *,
    early_stopped: bool,
    non_finite: bool,
    best_epoch: int,
    min_ckpt_epoch: int,
    min_early_stop_epoch: int,
    lr_floor_tail_epochs: int,
    lr_floor: float,
) -> tuple[bool, str, int]:
    """Evaluate Option-C convergence from stopping state and trailing LR-floor epochs."""
    floor_tol = float(lr_floor) * (1.0 + 1e-6)
    lr_floor_epochs = 0
    for rec in reversed(history):
        if float(rec["lr_end"]) <= floor_tol:
            lr_floor_epochs += 1
        else:
            break

    if non_finite:
        return False, "non_finite", lr_floor_epochs
    if int(best_epoch) <= 0:
        return False, "no_valid_checkpoint", lr_floor_epochs
    if int(best_epoch) < int(min_ckpt_epoch):
        return False, "best_epoch_before_min_ckpt", lr_floor_epochs
    if len(history) < int(min_early_stop_epoch):
        return False, "too_few_epochs", lr_floor_epochs
    if early_stopped:
        return True, "early_stopped", lr_floor_epochs
    if lr_floor_epochs >= int(lr_floor_tail_epochs):
        return True, "lr_floor_reached", lr_floor_epochs
    if lr_floor_epochs > 0:
        return False, "insufficient_lr_floor_epochs", lr_floor_epochs
    return False, "lr_above_floor_at_max_epochs", lr_floor_epochs


def _pass_win_and_fail_near_masks(
    wn: np.ndarray,
    fit_vsc: np.ndarray,
    fit_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for Pass_win (classification stopping/selection) and Fail_near (diagnostic)."""
    pos_m = (wn > 0.0) & np.isfinite(fit_vsc) & np.isfinite(fit_m)
    pw_m = (
        pos_m
        & (fit_vsc >= PASS_WIN_VSC_MIN)
        & (fit_m >= PASS_WIN_MASS_MIN_GEV)
        & (fit_m <= PASS_WIN_MASS_MAX_GEV)
    )
    fn_m = (
        pos_m
        & (fit_vsc >= FAIL_NEAR_VSC_MIN)
        & (fit_vsc < FAIL_NEAR_VSC_MAX)
        & (fit_m >= FAIL_NEAR_MASS_MIN_GEV)
        & (fit_m <= FAIL_NEAR_MASS_MAX_GEV)
    )
    return pw_m, fn_m


def _fit_single_neural_trial(
    arch: str,
    hp: dict[str, Any],
    *,
    target_mode: str,
    decor_mode: str,
    lambda_decor: float,
    tail_alpha_ref: float,
    mass_min_gev: float,
    mass_max_gev: float,
    n_cls: int,
    tr_idx_fit: np.ndarray,
    tr_idx_slice: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray | None,
    y_tgt: np.ndarray,
    wn_tr_fit: np.ndarray,
    wn_va: np.ndarray,
    w_all: np.ndarray,
    is_sig: np.ndarray,
    is_qcd: np.ndarray,
    fit_m: np.ndarray,
    fit_vsc: np.ndarray,
    ch_id: np.ndarray,
    prior_log_offsets: np.ndarray,
    raw_arrays: dict[str, np.ndarray],
    x_tr_norm: np.ndarray | None,
    x_va_norm: np.ndarray | None,
    x_te_norm: np.ndarray | None,
    ctx_tr_norm: np.ndarray | None,
    ctx_va_norm: np.ndarray | None,
    ctx_te_norm: np.ndarray | None,
    max_epochs: int,
    patience: int,
    batch_size: int,
    steps_per_epoch: int,
    early_stop_rel_delta: float,
    warmup_epochs: int,
    cosine_epochs: int,
    lr_floor_ratio: float,
    lr_floor_tail_epochs: int,
    dropout: float,
    ema_alpha: float,
    min_ckpt_epoch: int,
    min_early_stop_epoch: int,
    decor_guard_factor: float,
    decor_guard_nsigma: float,
    decor_ref_epochs: int,
    decor_guard_boot_n: int,
    freq_scale: float = 0.03,
    mask_fit_cone_pairs: bool | None = None,
    save_epoch_val_logits_path: Path | None = None,
    seed: int,
    log_tag: str = "",
) -> dict[str, Any]:
    """Train one neural trial using weighted_replace (raw weights), warmup_cosine LR, noise-adaptive DisCo guard, and EMA05 stopping."""
    tail_alpha = float(hp["tail_alpha"])
    lr = float(hp["lr"])
    wd = float(hp["weight_decay"])
    drop_rate = float(hp.get("dropout", dropout))
    fs_use = float(hp.get("freq_scale", freq_scale))

    if arch == "plr":
        if mask_fit_cone_pairs is False:
            raise ValueError("mask_fit_cone_pairs=False is allowed only for family='epart', got 'plr'")
        assert x_tr_norm is not None
        in_dim = int(x_tr_norm.shape[1])
        model: eqx.Module = PLRNet(
            in_dim=in_dim,
            n_classes=n_cls,
            n_freq=int(hp["n_freq"]),
            width=int(hp["width"]),
            n_blocks=int(hp["n_blocks"]),
            freq_scale=fs_use,
            dropout=drop_rate,
            key=jax.random.PRNGKey(seed),
        )
    elif arch == "epart":
        if not isinstance(mask_fit_cone_pairs, bool):
            raise ValueError(
                f"EventParTV26 requires explicit bool mask_fit_cone_pairs, got {mask_fit_cone_pairs!r}"
            )
        assert ctx_tr_norm is not None
        d_model = int(hp["d_model"])
        n_heads = int(hp["n_heads"])
        if d_model % n_heads != 0:
            raise ValueError(f"EventParTV26 requires d_model % n_heads == 0, got {d_model} % {n_heads}")
        model = EventParTV26(
            f8_in_dim=int(raw_arrays["tok8"].shape[2]),
            f4_in_dim=int(raw_arrays["tok4"].shape[2] - 1),
            ctx_dim=int(ctx_tr_norm.shape[1]),
            n_classes=n_cls,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=int(hp["n_layers"]),
            mask_fit_cone_pairs=mask_fit_cone_pairs,
            dropout=drop_rate,
            key=jax.random.PRNGKey(seed),
        )
    else:
        raise ValueError(f"Unsupported neural arch: {arch}")

    lr_sched = WarmupCosineLRSchedule(
        peak_lr=lr,
        warmup_epochs=warmup_epochs,
        cosine_epochs=cosine_epochs,
        steps_per_epoch=steps_per_epoch,
        lr_floor_ratio=lr_floor_ratio,
    )
    opt = optax.inject_hyperparams(
        lambda learning_rate, weight_decay: optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay),
        )
    )(learning_rate=jnp.asarray(lr_sched.lr_for_step(1, 0), dtype=jnp.float32), weight_decay=float(wd))
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

    # Map global index -> local slice position in x_tr_norm / ctx_tr_norm (which are aligned to tr_idx_slice)
    n_ev = len(y_tgt)
    tr_pos_of = np.full(n_ev, -1, dtype=np.int64)
    tr_pos_of[tr_idx_slice] = np.arange(len(tr_idx_slice), dtype=np.int64)

    def _loss_fn(m, step_key, *inputs):
        if arch == "plr":
            bx, by, bw_cls, bq, bm, bstr = inputs
            ev_keys = jax.random.split(step_key, bx.shape[0])
            logits = jax.vmap(lambda x_i, k_i: m(x_i, key=k_i, inference=False))(bx, ev_keys)
        else:
            b8, bm8, bf8, b4, bm4, bc, bmp, bmet, by, bw_cls, bq, bm, bstr = inputs
            ev_keys = jax.random.split(step_key, b8.shape[0])
            logits = jax.vmap(
                lambda x8, xm8, xf8, x4, xm4, xc, xmp, xmet, k_i: m(
                    x8, xm8, xf8, x4, xm4, xc, xmp, xmet, key=k_i, inference=False
                )
            )(b8, bm8, bf8, b4, bm4, bc, bmp, bmet, ev_keys)

        per_ev, p_sig_prob = _classification_per_event_loss(
            logits, by, target_mode=target_mode, tail_alpha=tail_alpha
        )
        l_cls = jnp.sum(per_ev * bw_cls) / jnp.maximum(jnp.sum(bw_cls), 1e-8)

        w_q_pos = jnp.maximum(bq, 0.0)
        sw_q = jnp.sum(w_q_pos)
        sw2_q = jnp.sum(w_q_pos * w_q_pos)
        neff_q = jnp.where(sw2_q > 0.0, (sw_q * sw_q) / jnp.maximum(sw2_q, 1e-18), 0.0)
        disco_act = ((sw_q > 1e-12) & (neff_q >= 16.0)).astype(jnp.float32)

        if decor_mode == "none" or lambda_decor <= 0.0:
            l_dec = jnp.asarray(0.0, dtype=jnp.float32)
            act_vec = jnp.zeros(5, dtype=jnp.float32)
        else:
            l_dec, act_vec = _compute_decorrelation_with_activity(
                p_sig_prob,
                bm,
                bq,
                bstr,
                decor_mode=decor_mode,
                mass_min_gev=mass_min_gev,
                mass_max_gev=mass_max_gev,
            )
        return l_cls + float(lambda_decor) * l_dec, (l_cls, l_dec, act_vec, disco_act)

    @eqx.filter_jit
    def train_step_fn(m, os, step_key, *args_in):
        (loss, aux), grads = eqx.filter_value_and_grad(_loss_fn, has_aux=True)(m, step_key, *args_in)
        upd, os = opt.update(grads, os, m)
        m = eqx.apply_updates(m, upd)
        return m, os, loss, aux

    @eqx.filter_jit
    def _infer_logits(m, *args_in):
        return jax.vmap(lambda *a: m(*a, inference=True))(*args_in)

    @eqx.filter_jit
    def _eval_decor(p_sig, bm, bq, bstr):
        return compute_decorrelation_term(
            p_sig,
            bm,
            bq,
            bstr,
            decor_mode=decor_mode,
            mass_min_gev=mass_min_gev,
            mass_max_gev=mass_max_gev,
        )

    def _predict_split(m, global_idx: np.ndarray, local_x: np.ndarray | None, local_ctx: np.ndarray | None) -> np.ndarray:
        eval_bs = 4096
        nv = len(global_idx)
        out_chunks: list[np.ndarray] = []
        for s0 in range(0, nv, eval_bs):
            e0 = min(s0 + eval_bs, nv)
            cnt = e0 - s0
            sl_g = global_idx[s0:e0]
            pad_n = eval_bs - cnt
            if arch == "plr":
                assert local_x is not None
                xb = local_x[s0:e0]
                if pad_n > 0:
                    xb = np.concatenate([xb, np.zeros((pad_n, xb.shape[1]), dtype=np.float32)], axis=0)
                lg = np.asarray(_infer_logits(m, jnp.asarray(xb)), dtype=np.float32)[:cnt]
            else:
                assert local_ctx is not None
                b8 = raw_arrays["tok8"][sl_g]
                bm8 = raw_arrays["m8"][sl_g]
                bf8 = raw_arrays["is_fit8"][sl_g]
                b4 = raw_arrays["tok4"][sl_g]
                bm4 = raw_arrays["m4"][sl_g]
                bc = local_ctx[s0:e0]
                bmp = raw_arrays["met_phi"][sl_g]
                bmet = raw_arrays["met_pt"][sl_g]
                if pad_n > 0:
                    b8 = np.concatenate([b8, np.zeros((pad_n, *b8.shape[1:]), dtype=np.float32)], axis=0)
                    bm8 = np.concatenate([bm8, np.zeros((pad_n, bm8.shape[1]), dtype=np.float32)], axis=0)
                    bf8 = np.concatenate([bf8, np.zeros((pad_n, bf8.shape[1]), dtype=np.float32)], axis=0)
                    b4 = np.concatenate([b4, np.zeros((pad_n, *b4.shape[1:]), dtype=np.float32)], axis=0)
                    bm4 = np.concatenate([bm4, np.zeros((pad_n, bm4.shape[1]), dtype=np.float32)], axis=0)
                    bc = np.concatenate([bc, np.zeros((pad_n, bc.shape[1]), dtype=np.float32)], axis=0)
                    bmp = np.concatenate([bmp, np.zeros(pad_n, dtype=np.float32)], axis=0)
                    bmet = np.concatenate([bmet, np.zeros(pad_n, dtype=np.float32)], axis=0)
                lg = np.asarray(
                    _infer_logits(
                        m,
                        jnp.asarray(b8),
                        jnp.asarray(bm8),
                        jnp.asarray(bf8),
                        jnp.asarray(b4),
                        jnp.asarray(bm4),
                        jnp.asarray(bc),
                        jnp.asarray(bmp),
                        jnp.asarray(bmet),
                    ),
                    dtype=np.float32,
                )[:cnt]
            out_chunks.append(lg)
        return np.concatenate(out_chunks, axis=0) if out_chunks else np.zeros((0,) if n_cls == 1 else (0, n_cls), dtype=np.float32)

    va_q_local, va_q_weights = _build_val_decor_sample(
        va_idx,
        wn_va,
        w_all,
        is_qcd,
        fit_vsc,
        fit_m,
        ch_id,
        decor_mode=decor_mode,
        mass_min_gev=mass_min_gev,
        mass_max_gev=mass_max_gev,
        seed=seed,
    )

    pools = _build_sampler_pools(tr_idx_fit, y_tgt, wn_tr_fit, target_mode)
    strat_pools = (
        _build_qcd_strat_pools(
            tr_idx_fit, is_qcd, fit_vsc, fit_m, ch_id, w_all, mass_min_gev, mass_max_gev
        )
        if (decor_mode == "strat_disco" and lambda_decor > 0.0)
        else []
    )
    decor_pool = (
        _build_qcd_decor_pool(
            tr_idx_fit, is_qcd, fit_vsc, fit_m, w_all, mass_min_gev, mass_max_gev
        )
        if (decor_mode in ("disco", "mode") and lambda_decor > 0.0)
        else None
    )
    if decor_mode == "strat_disco" and lambda_decor > 0.0 and not strat_pools:
        raise ValueError("decor_mode='strat_disco' enabled but QCD (fit_vsc >= 0.01) pool is empty")
    if decor_mode in ("disco", "mode") and lambda_decor > 0.0 and decor_pool is None:
        raise ValueError(f"decor_mode={decor_mode!r} enabled but QCD (fit_vsc >= 0.01) pool is empty")

    n_per_ch_strat = 64
    n_dec_batch = 256
    rng = np.random.default_rng(seed)
    step_prng = jax.random.PRNGKey(seed + 4242)

    is_decor_active = (decor_mode != "none") and (float(lambda_decor) > 0.0)
    boot_ctx = (
        _build_val_decor_boot_context(
            va_idx,
            wn_va,
            w_all,
            is_qcd,
            fit_vsc,
            fit_m,
            ch_id,
            decor_mode=decor_mode,
            mass_min_gev=mass_min_gev,
            mass_max_gev=mass_max_gev,
        )
        if is_decor_active
        else None
    )
    if is_decor_active and boot_ctx is None:
        raise RuntimeError(
            "Decorrelation guard bootstrap context unavailable "
            f"(insufficient validation QCD events in fit_vsc >= {DECOR_QCD_VSC_MIN}) "
            f"for decor_mode={decor_mode!r}, lambda_decor={lambda_decor}"
        )
    best_model = model
    best_epoch = 0
    best_pw_e3 = -1.0
    best_pw_e4 = -1.0
    best_pw_auc = -1.0
    best_ema05_pw_eff_1e3: float | None = None
    best_val = float("inf")
    best_val_cls_ref = float("inf")
    best_val_dec = 0.0
    best_ema05_pw = float("inf")
    best_decor_guard_limit: float | None = None
    best_va_logits: np.ndarray | None = None
    last_va_logits: np.ndarray | None = None
    epoch_val_logits_list: list[np.ndarray] = []
    history: list[dict[str, Any]] = []
    warnings: list[str] = []
    ref_ep_start = int(warmup_epochs) + 1
    ref_ep_end = int(warmup_epochs) + int(decor_ref_epochs)
    decor_boot_seed_base = int(seed) + 500001
    ref_val_dec_list: list[float] = []
    ref_boot_sd_list: list[float] = []
    decor_ref: float | None = None
    decor_sigma_ref: float | None = None
    decor_guard_limit_frozen: float | None = None
    min_post_warmup_disco_act = float("inf")
    no_improve = 0
    early_stopped = False
    non_finite = False
    tot_steps_run = 0
    strat_active_sum = np.zeros(5, dtype=np.float64)
    present_strata = [int(c) for c, _, _, _ in strat_pools]
    ep_train_times_s: list[float] = []
    ema05_val_pw: float | None = None
    ema05_pw_eff_1e3: float | None = None

    y_va_j = jnp.asarray(y_tgt[va_idx].astype(np.int32))
    wn_va_j = jnp.asarray(wn_va.astype(np.float32))
    wn_va_sum = jnp.maximum(jnp.sum(wn_va_j), 1e-8)

    pw_va_mask, fn_va_mask = _pass_win_and_fail_near_masks(wn_va, fit_vsc[va_idx], fit_m[va_idx])
    if not np.any(pw_va_mask):
        raise ValueError("Validation Pass_win region (fit_vsc >= 0.10, 50 <= fit_m <= 150 GeV) is empty")
    wn_va_pw_sub, _ = normalize_training_weights(
        y_tgt[va_idx[pw_va_mask]], wn_va[pw_va_mask], target_mode=target_mode
    )
    wn_va_pw = np.zeros_like(wn_va, dtype=np.float64)
    wn_va_pw[pw_va_mask] = wn_va_pw_sub
    wn_va_pw_j = jnp.asarray(wn_va_pw.astype(np.float32))
    wn_va_pw_sum = jnp.maximum(jnp.sum(wn_va_pw_j), 1e-8)
    y_va_sig = is_sig[va_idx]
    w_va_phys = w_all[va_idx]

    for ep in range(1, max_epochs + 1):
        t_ep0 = time.monotonic()
        tr_losses: list[float] = []
        tr_cls_l: list[float] = []
        tr_dec_l: list[float] = []
        disco_act_l: list[float] = []

        for st_i in range(steps_per_epoch):
            lr_st = lr_sched.lr_for_step(ep, st_i)
            opt_state = eqx.tree_at(
                lambda s: s.hyperparams["learning_rate"],
                opt_state,
                jnp.asarray(lr_st, dtype=jnp.float32),
            )

            bi_cls, bw_cls = _sample_stratified_batch(rng, pools, batch_size)
            if decor_mode == "strat_disco" and strat_pools:
                bi_dec, bq_dec = _sample_qcd_strat_batch(rng, strat_pools, n_per_ch=n_per_ch_strat)
                bi = np.concatenate([bi_cls, bi_dec])
                bw_use = np.concatenate([bw_cls, np.zeros(len(bi_dec), dtype=np.float32)])
                is_q_dec = np.concatenate([np.zeros(len(bi_cls), dtype=np.float32), bq_dec])
            elif decor_mode in ("disco", "mode") and lambda_decor > 0.0 and decor_pool is not None:
                bi_dec, bq_dec = _sample_qcd_decor_batch(
                    rng, decor_pool[0], decor_pool[1], n_dec=n_dec_batch
                )
                bi = np.concatenate([bi_cls, bi_dec])
                bw_use = np.concatenate([bw_cls, np.zeros(len(bi_dec), dtype=np.float32)])
                is_q_dec = np.concatenate([np.zeros(len(bi_cls), dtype=np.float32), bq_dec])
            else:
                bi = bi_cls
                bw_use = bw_cls
                is_q_dec = np.zeros(len(bi_cls), dtype=np.float32)

            bm_b = np.where(is_q_dec > 0.0, fit_m[bi], mass_min_gev).astype(np.float32)
            bstr_b = ch_id[bi].astype(np.int32)
            by_b = y_tgt[bi].astype(np.int32)
            loc = tr_pos_of[bi]
            step_prng, step_key = jax.random.split(step_prng)
            if arch == "plr":
                assert x_tr_norm is not None
                model, opt_state, lv, (lc, ld, act_v, d_act) = train_step_fn(
                    model,
                    opt_state,
                    step_key,
                    jnp.asarray(x_tr_norm[loc]),
                    jnp.asarray(by_b),
                    jnp.asarray(bw_use),
                    jnp.asarray(is_q_dec),
                    jnp.asarray(bm_b),
                    jnp.asarray(bstr_b),
                )
            else:
                assert ctx_tr_norm is not None
                model, opt_state, lv, (lc, ld, act_v, d_act) = train_step_fn(
                    model,
                    opt_state,
                    step_key,
                    jnp.asarray(raw_arrays["tok8"][bi]),
                    jnp.asarray(raw_arrays["m8"][bi]),
                    jnp.asarray(raw_arrays["is_fit8"][bi]),
                    jnp.asarray(raw_arrays["tok4"][bi]),
                    jnp.asarray(raw_arrays["m4"][bi]),
                    jnp.asarray(ctx_tr_norm[loc]),
                    jnp.asarray(raw_arrays["met_phi"][bi]),
                    jnp.asarray(raw_arrays["met_pt"][bi]),
                    jnp.asarray(by_b),
                    jnp.asarray(bw_use),
                    jnp.asarray(is_q_dec),
                    jnp.asarray(bm_b),
                    jnp.asarray(bstr_b),
                )
            tr_losses.append(float(lv))
            tr_cls_l.append(float(lc))
            tr_dec_l.append(float(ld))
            disco_act_l.append(float(d_act))
            tot_steps_run += 1
            if decor_mode == "strat_disco":
                strat_active_sum += np.asarray(act_v, dtype=np.float64)

        ep_train_s = time.monotonic() - t_ep0
        ep_train_times_s.append(ep_train_s)

        ep_disco_act = float(np.mean(disco_act_l)) if disco_act_l else 0.0
        in_post_warmup = ep > warmup_epochs
        if in_post_warmup and is_decor_active:
            min_post_warmup_disco_act = min(min_post_warmup_disco_act, ep_disco_act)
            if ep_disco_act < MIN_DISCO_ACTIVE_FRAC:
                raise RuntimeError(
                    f"Decorrelation active fraction {ep_disco_act:.4f} < {MIN_DISCO_ACTIVE_FRAC:.2f} "
                    f"at epoch {ep} (decor_mode={decor_mode})"
                )

        va_logits = _predict_split(model, va_idx, x_va_norm, ctx_va_norm)
        last_va_logits = va_logits
        if save_epoch_val_logits_path is not None:
            epoch_val_logits_list.append(va_logits.astype(np.float32))
        va_lg_j = jnp.asarray(va_logits)
        per_ev_va, p_sig_va = _classification_per_event_loss(
            va_lg_j, y_va_j, target_mode=target_mode, tail_alpha=tail_alpha
        )
        val_cls = float(jnp.sum(per_ev_va * wn_va_j) / wn_va_sum)
        val_cls_pw = float(jnp.sum(per_ev_va * wn_va_pw_j) / wn_va_pw_sum)

        if abs(tail_alpha - tail_alpha_ref) < 1e-12:
            val_cls_ref = val_cls
            val_cls_ref_pw = val_cls_pw
        else:
            per_ev_ref, _ = _classification_per_event_loss(
                va_lg_j, y_va_j, target_mode=target_mode, tail_alpha=tail_alpha_ref
            )
            val_cls_ref = float(jnp.sum(per_ev_ref * wn_va_j) / wn_va_sum)
            val_cls_ref_pw = float(jnp.sum(per_ev_ref * wn_va_pw_j) / wn_va_pw_sum)

        per_ev_bce, _ = _classification_per_event_loss(
            va_lg_j, y_va_j, target_mode=target_mode, tail_alpha=0.0
        )
        val_bce = float(jnp.sum(per_ev_bce * wn_va_j) / wn_va_sum)
        val_bce_pw = float(jnp.sum(per_ev_bce * wn_va_pw_j) / wn_va_pw_sum)

        if is_decor_active and len(va_q_local) > 16:
            eval_q_len = int(boot_ctx["eval_q_len"]) if boot_ctx is not None else len(va_q_local)
            p_sub = np.asarray(p_sig_va)[va_q_local]
            m_sub = fit_m[va_idx[va_q_local]].astype(np.float32)
            s_sub = ch_id[va_idx[va_q_local]].astype(np.int32)
            wq_sub = va_q_weights.astype(np.float32)
            pad_q = eval_q_len - len(va_q_local)
            if pad_q > 0:
                p_sub = np.concatenate([p_sub, np.zeros(pad_q, dtype=np.float32)])
                m_sub = np.concatenate([m_sub, np.full(pad_q, mass_min_gev, dtype=np.float32)])
                s_sub = np.concatenate([s_sub, np.zeros(pad_q, dtype=np.int32)])
                wq_sub = np.concatenate([wq_sub, np.zeros(pad_q, dtype=np.float32)])
            val_dec = float(
                _eval_decor(jnp.asarray(p_sub), jnp.asarray(m_sub), jnp.asarray(wq_sub), jnp.asarray(s_sub))
            )
        else:
            val_dec = 0.0

        val_loss = val_cls + float(lambda_decor) * val_dec
        val_loss_pw = val_cls_pw + float(lambda_decor) * val_dec
        ema05_val_pw = val_loss_pw if ema05_val_pw is None else (
            float(ema_alpha) * val_loss_pw + (1.0 - float(ema_alpha)) * ema05_val_pw
        )
        tr_mean = float(np.mean(tr_losses))

        va_lg_cal, _, _ = logits_to_signal_logit_and_score(
            va_logits, target_mode, prior_log_offsets=prior_log_offsets
        )
        roc_ep = roc_auc_and_tail(y_va_sig, va_lg_cal, w_va_phys)
        roc_pw = roc_auc_and_tail(y_va_sig[pw_va_mask], va_lg_cal[pw_va_mask], w_va_phys[pw_va_mask])
        if in_post_warmup and roc_pw.get("evaluable"):
            raw_e3 = float(roc_pw["eff_1e3"])
            ema05_pw_eff_1e3 = (
                raw_e3
                if ema05_pw_eff_1e3 is None
                else (float(ema_alpha) * raw_e3 + (1.0 - float(ema_alpha)) * ema05_pw_eff_1e3)
            )
        roc_fn = (
            roc_auc_and_tail(y_va_sig[fn_va_mask], va_lg_cal[fn_va_mask], w_va_phys[fn_va_mask])
            if np.any(fn_va_mask)
            else {"evaluable": False}
        )

        lr_end = lr_sched.lr_for_step(ep, steps_per_epoch - 1)
        lr_next = lr_sched.lr_for_step(ep + 1, 0)

        ep_boot_sd: float | None = None
        if is_decor_active and (ref_ep_start <= ep <= ref_ep_end):
            if boot_ctx is None:
                raise RuntimeError(
                    "Decorrelation guard bootstrap context is None during reference window "
                    f"(epoch {ep}, decor_mode={decor_mode!r})"
                )
            ep_boot_sd = _bootstrap_val_decor_sd(
                boot_ctx,
                np.asarray(p_sig_va, dtype=np.float32),
                _eval_decor,
                boot_n=decor_guard_boot_n,
                seed=decor_boot_seed_base + ep,
                mass_min_gev=mass_min_gev,
            )
            ref_val_dec_list.append(val_dec)
            ref_boot_sd_list.append(ep_boot_sd)
            if ep == ref_ep_end:
                decor_ref = float(np.median(ref_val_dec_list))
                decor_sigma_ref = float(np.median(ref_boot_sd_list))
                decor_guard_limit_frozen = max(
                    float(decor_guard_factor) * decor_ref,
                    decor_ref + float(decor_guard_nsigma) * decor_sigma_ref,
                )

        ckpt_eligible_ep = ep >= int(min_ckpt_epoch)
        decor_guard_limit: float | None = decor_guard_limit_frozen if is_decor_active else None
        decor_guard_ok = True
        if ckpt_eligible_ep and is_decor_active:
            assert decor_guard_limit is not None
            decor_guard_ok = bool(val_dec <= decor_guard_limit)

        ep_rec: dict[str, Any] = {
            "epoch": ep,
            "in_post_warmup": bool(in_post_warmup),
            "train_loss": round(tr_mean, 6),
            "train_cls": round(float(np.mean(tr_cls_l)), 6),
            "train_dec": round(float(np.mean(tr_dec_l)), 6),
            "val_loss_pw": round(val_loss_pw, 6),
            "val_cls_pw": round(val_cls_pw, 6),
            "val_cls_ref_pw": round(val_cls_ref_pw, 6),
            "val_bce_pw": round(val_bce_pw, 6),
            "ema05_val_obj_pw": round(float(ema05_val_pw), 6),
            "val_dec": round(val_dec, 6),
            "val_dec_boot_sd": round(float(ep_boot_sd), 6) if ep_boot_sd is not None else None,
            "decor_ref": round(float(decor_ref), 6) if decor_ref is not None else None,
            "decor_sigma_ref": round(float(decor_sigma_ref), 6) if decor_sigma_ref is not None else None,
            "decor_guard_limit": round(float(decor_guard_limit), 6) if decor_guard_limit is not None else None,
            "decor_guard_ok": bool(decor_guard_ok) if ckpt_eligible_ep else None,
            "pw_auc": round(float(roc_pw["auc"]), 6) if roc_pw.get("evaluable") else None,
            "pw_eff_1e3": round(float(roc_pw["eff_1e3"]), 6) if roc_pw.get("evaluable") else None,
            "ema05_pw_eff_1e3": round(float(ema05_pw_eff_1e3), 6) if ema05_pw_eff_1e3 is not None else None,
            "pw_eff_1e4": round(float(roc_pw["eff_1e4"]), 6) if roc_pw.get("evaluable") else None,
            "disco_active_frac": round(ep_disco_act, 4),
            "lr_end": round(lr_end, 8),
            "lr_next": round(lr_next, 8),
            "val_loss": round(val_loss, 6),
            "val_cls": round(val_cls, 6),
            "val_cls_ref": round(val_cls_ref, 6),
            "val_bce": round(val_bce, 6),
            "auc": round(float(roc_ep["auc"]), 6) if roc_ep.get("evaluable") else None,
            "eff_1e3": round(float(roc_ep["eff_1e3"]), 6) if roc_ep.get("evaluable") else None,
            "eff_1e4": round(float(roc_ep["eff_1e4"]), 6) if roc_ep.get("evaluable") else None,
            "fn_auc": round(float(roc_fn["auc"]), 6) if roc_fn.get("evaluable") else None,
            "fn_eff_1e3": round(float(roc_fn["eff_1e3"]), 6) if roc_fn.get("evaluable") else None,
            "fn_eff_1e4": round(float(roc_fn["eff_1e4"]), 6) if roc_fn.get("evaluable") else None,
            "epoch_s": round(time.monotonic() - t_ep0, 3),
        }
        history.append(ep_rec)

        if log_tag:
            ep_dt = ep_train_times_s[-1]
            ema_s = f" ema05_e3={ep_rec['ema05_pw_eff_1e3']:.4f}" if ep_rec["ema05_pw_eff_1e3"] is not None else ""
            pw_s = (
                f" pw_auc={ep_rec['pw_auc']:.4f} pw_e3={ep_rec['pw_eff_1e3']:.4f}{ema_s} pw_e4={ep_rec['pw_eff_1e4']:.4f}"
                if ep_rec["pw_auc"] is not None
                else ""
            )
            g_s = ""
            if is_decor_active:
                if ep_boot_sd is not None:
                    g_s += f" sig={ep_boot_sd:.5f}"
                if decor_guard_limit is not None and ckpt_eligible_ep:
                    g_s += f" guard={decor_guard_ok}(lim={decor_guard_limit:.4f})"
            print(
                f"[NN] {log_tag} ep={ep}/{max_epochs} steps={steps_per_epoch} "
                f"train_s={ep_dt:.1f} ({1000.0 * ep_dt / max(steps_per_epoch, 1):.2f}ms/st) "
                f"tr={tr_mean:.5f} val_pw={val_loss_pw:.5f} ema_pw={ema05_val_pw:.5f} "
                f"dec={val_dec:.5f}{g_s} act={ep_disco_act:.3f} lr={lr_end:.2e}->{lr_next:.2e}{pw_s}",
                flush=True,
            )

        if not (math.isfinite(tr_mean) and math.isfinite(val_loss_pw) and math.isfinite(val_dec)):
            warnings.append(f"non_finite_loss_at_epoch_{ep}")
            non_finite = True
            break

        if ckpt_eligible_ep:
            eligible = bool(decor_guard_ok and roc_pw.get("evaluable") and (ema05_pw_eff_1e3 is not None))
            if eligible:
                assert ema05_pw_eff_1e3 is not None
                cand_score = float(ema05_pw_eff_1e3)
                cand_auc = float(roc_pw["auc"])
                prev_best_score = float(best_ema05_pw_eff_1e3) if best_ema05_pw_eff_1e3 is not None else -1.0
                if best_epoch == 0:
                    improved = True
                elif cand_score > 0.0 or prev_best_score > 0.0:
                    min_improv = float(early_stop_rel_delta) * max(abs(prev_best_score), 1e-6)
                    improved = (cand_score - prev_best_score) >= min_improv
                else:
                    min_improv = float(early_stop_rel_delta) * max(abs(best_pw_auc), 1e-6)
                    improved = (cand_auc - best_pw_auc) >= min_improv
            else:
                improved = False

            if improved:
                assert ema05_pw_eff_1e3 is not None
                best_epoch = ep
                best_model = model
                best_va_logits = va_logits
                best_ema05_pw_eff_1e3 = float(ema05_pw_eff_1e3)
                best_pw_e3 = float(roc_pw["eff_1e3"])
                best_pw_e4 = float(roc_pw["eff_1e4"])
                best_pw_auc = float(roc_pw["auc"])
                best_val = val_loss_pw
                best_val_cls_ref = val_cls_ref_pw
                best_val_dec = val_dec
                best_ema05_pw = float(ema05_val_pw)
                best_decor_guard_limit = decor_guard_limit
                no_improve = 0
            else:
                no_improve += 1
                if (ep >= int(min_early_stop_epoch)) and (no_improve >= patience):
                    early_stopped = True
                    break

    if save_epoch_val_logits_path is not None and epoch_val_logits_list:
        save_p = Path(save_epoch_val_logits_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_p,
            logits=np.stack(epoch_val_logits_list, axis=0),
            va_idx=va_idx.astype(np.int64),
            prior_log_offsets=np.asarray(prior_log_offsets, dtype=np.float64),
        )

    if best_epoch == 0 or best_va_logits is None:
        warnings.append("no_valid_checkpoint")
        if best_va_logits is None:
            best_va_logits = last_va_logits if last_va_logits is not None else _predict_split(model, va_idx, x_va_norm, ctx_va_norm)
            best_model = model
            if history:
                last_h = history[-1]
                best_val = float(last_h["val_loss_pw"])
                best_val_cls_ref = float(last_h["val_cls_ref_pw"])
                best_val_dec = float(last_h["val_dec"])
                best_ema05_pw = float(last_h["ema05_val_obj_pw"])
                best_pw_e3 = float(last_h["pw_eff_1e3"] or 0.0)
                best_pw_e4 = float(last_h["pw_eff_1e4"] or 0.0)
                best_pw_auc = float(last_h["pw_auc"] or 0.0)

    converged, convergence_reason, lr_floor_epochs = evaluate_neural_convergence(
        history,
        early_stopped=early_stopped,
        non_finite=non_finite,
        best_epoch=best_epoch,
        min_ckpt_epoch=min_ckpt_epoch,
        min_early_stop_epoch=min_early_stop_epoch,
        lr_floor_tail_epochs=lr_floor_tail_epochs,
        lr_floor=lr_sched.lr_floor,
    )

    if len(history) < int(min_early_stop_epoch):
        warnings.append(f"too_few_epochs_for_convergence({len(history)}<{int(min_early_stop_epoch)})")
    if (not early_stopped) and (not non_finite) and (not converged):
        warnings.append("early_stopping_not_triggered_before_max_epochs")

    te_logits = (
        _predict_split(best_model, te_idx, x_te_norm, ctx_te_norm)
        if te_idx is not None
        else None
    )
    jax.clear_caches()

    hpo_val_obj_pw = float(best_val_cls_ref + float(lambda_decor) * best_val_dec)
    strat_activity: dict[int, float] | None = None
    if decor_mode == "strat_disco" and tot_steps_run > 0:
        strat_activity = {
            c: round(float(strat_active_sum[c] / float(tot_steps_run)), 4)
            for c in present_strata
        }
    steady_times = ep_train_times_s[1:] if len(ep_train_times_s) >= 2 else ep_train_times_s
    ms_per_step_e2e = (
        round(1000.0 * float(np.mean(steady_times)) / float(max(steps_per_epoch, 1)), 3)
        if steady_times
        else None
    )

    return {
        "best_model": best_model,
        "best_epoch": int(best_epoch),
        "max_epochs": int(max_epochs),
        "early_stop_rel_delta": float(early_stop_rel_delta),
        "early_stopped": bool(early_stopped),
        "best_pw_metrics": {
            "pw_auc": round(float(best_pw_auc), 6) if best_pw_auc >= 0.0 else None,
            "pw_eff_1e3": round(float(best_pw_e3), 6) if best_pw_e3 >= 0.0 else None,
            "ema05_pw_eff_1e3": round(float(best_ema05_pw_eff_1e3), 6) if best_ema05_pw_eff_1e3 is not None else None,
            "pw_eff_1e4": round(float(best_pw_e4), 6) if best_pw_e4 >= 0.0 else None,
        },
        "best_ema05_pw_eff_1e3": (
            round(float(best_ema05_pw_eff_1e3), 6) if best_ema05_pw_eff_1e3 is not None else None
        ),
        "best_val": float(best_val),
        "best_ema05_pw": float(best_ema05_pw),
        "best_val_cls_ref": float(best_val_cls_ref),
        "best_val_dec": float(best_val_dec),
        "decor_ref": round(float(decor_ref), 6) if decor_ref is not None else None,
        "decor_sigma_ref": round(float(decor_sigma_ref), 6) if decor_sigma_ref is not None else None,
        "decor_guard_limit": round(float(decor_guard_limit_frozen), 6) if decor_guard_limit_frozen is not None else None,
        "decor_guard_boot_n": int(decor_guard_boot_n) if is_decor_active else 0,
        "decor_guard_boot_seed_base": int(decor_boot_seed_base) if is_decor_active else None,
        "best_decor_guard_limit": round(float(best_decor_guard_limit), 6) if best_decor_guard_limit is not None else None,
        "hpo_val_obj_pw": hpo_val_obj_pw,
        "ms_per_step_e2e": ms_per_step_e2e,
        "decor_stratum_activity": strat_activity,
        "min_post_warmup_disco_active_frac": (
            round(float(min_post_warmup_disco_act), 4)
            if math.isfinite(min_post_warmup_disco_act)
            else None
        ),
        "history": history,
        "warnings": warnings,
        "converged": converged,
        "convergence_reason": convergence_reason,
        "lr_floor_epochs": int(lr_floor_epochs),
        "va_logits": best_va_logits,
        "te_logits": te_logits,
    }


def _select_trials_for_split(arm_spec: dict[str, Any]) -> list[dict[str, Any]]:
    hpo_cfg = arm_spec["hpo"]
    split_mode = arm_spec["split"]
    by_split = hpo_cfg.get("trials_by_split")
    if isinstance(by_split, dict) and split_mode in by_split:
        return list(by_split[split_mode])
    return list(hpo_cfg["trials"])


def _hp_values_match(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def load_fold0_selected_hyperparams(
    fold0_arm_dir: Path,
    expected_subsets: list[str],
    *,
    arm_spec: dict[str, Any],
) -> dict[str, Any]:
    """Load and strictly validate fold-0 winning HPO trial per subset for #247 folds 1-4 reuse."""
    f0_dir = resolve_latest_complete_fold_dir(fold0_arm_dir, 0, require_converged=True)
    if f0_dir is None:
        raise FileNotFoundError(
            f"Missing complete converged fold-0 directory under {fold0_arm_dir} for reuse_fold0_hpo"
        )
    sum_p = f0_dir / "summary.json"
    summary = json.loads(sum_p.read_text())
    if not isinstance(summary, dict) or summary.get("converged") is not True:
        raise RuntimeError(f"{sum_p}: fold-0 summary is not converged")

    checks = (
        ("arm", arm_spec["arm"]),
        ("family", arm_spec["family"]),
        ("split", arm_spec["split"]),
        ("target_mode", arm_spec["target_mode"]),
        ("decor_mode", arm_spec.get("decor_mode", "none")),
        ("mass_axis", arm_spec.get("mass_axis", "msd")),
        ("mask_fit_cone_pairs", arm_spec["mask_fit_cone_pairs"]),
    )
    for k, exp_v in checks:
        got_v = summary.get(k)
        if got_v != exp_v:
            raise ValueError(f"{sum_p}: fold-0 {k}={got_v!r} does not match arm_spec {exp_v!r}")

    subs = summary.get("subsets")
    if not isinstance(subs, dict):
        raise ValueError(f"{sum_p}: missing subsets mapping")

    trials = _select_trials_for_split(arm_spec)
    selected: dict[str, dict[str, Any]] = {}
    for sub_name in expected_subsets:
        if sub_name not in subs:
            raise KeyError(f"{sum_p}: missing fold-0 subset '{sub_name}'")
        sv = subs[sub_name]
        if not isinstance(sv, dict) or sv.get("converged") is not True:
            raise RuntimeError(f"{sum_p}: fold-0 subset '{sub_name}' is not converged")
        tr_idx = sv.get("chosen_trial")
        if isinstance(tr_idx, bool) or not isinstance(tr_idx, int) or not (0 <= tr_idx < len(trials)):
            raise ValueError(
                f"{sum_p}: fold-0 subset '{sub_name}' invalid chosen_trial={tr_idx!r} (expected 0..{len(trials) - 1})"
            )
        hp = sv.get("chosen_hyperparams")
        exp_hp = trials[tr_idx]
        if not isinstance(hp, dict) or set(hp.keys()) != set(exp_hp.keys()):
            raise ValueError(
                f"{sum_p}: fold-0 subset '{sub_name}' chosen_hyperparams keys mismatch trial {tr_idx}"
            )
        for hk, hv in exp_hp.items():
            if not _hp_values_match(hp[hk], hv):
                raise ValueError(
                    f"{sum_p}: fold-0 subset '{sub_name}' hyperparam '{hk}'={hp[hk]!r} != trial[{tr_idx}] {hv!r}"
                )
        selected[sub_name] = {
            "chosen_trial": int(tr_idx),
            "chosen_hyperparams": deepcopy(exp_hp),
        }

    return {"fold0_dir": str(f0_dir), "subsets": selected}


def run_neural_fold(
    arm_spec: dict[str, Any],
    *,
    npz_path: Path,
    out_root: Path,
    test_fold: int,
    hpo_trials: int | None = None,
    max_epochs_override: int | None = None,
    steps_per_epoch_override: int | None = None,
    batch_size_override: int | None = None,
    allow_cap_hit: bool = False,
    hpo_train_fraction_override: float | None = None,
    reuse_fold0_hpo: bool = False,
    fold0_root: Path | None = None,
    require_gpu: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train one neural arm (PLRNet or EventParTV26) on one held-out test fold with fold-internal or fold-0-reused HPO."""
    t0 = time.monotonic()
    if reuse_fold0_hpo and int(test_fold) == 0:
        raise ValueError("reuse_fold0_hpo=True is only valid for test_fold in 1..4 (cannot reuse fold 0 on fold 0)")
    if reuse_fold0_hpo and hpo_trials is not None:
        raise ValueError("reuse_fold0_hpo=True cannot be combined with hpo_trials")
    devs = [str(d) for d in jax.devices()]
    backend = str(jax.default_backend())
    if require_gpu and backend != "gpu":
        raise RuntimeError(f"--require-gpu requested, but JAX default backend is '{backend}' (devices={devs})")

    arch = arm_spec["family"]
    if "mask_fit_cone_pairs" not in arm_spec:
        raise KeyError(f"{arm_spec['arm']}: missing mask_fit_cone_pairs in arm_spec")
    mask_fit_cone_pairs = arm_spec["mask_fit_cone_pairs"]
    if not isinstance(mask_fit_cone_pairs, bool):
        raise ValueError(f"{arm_spec['arm']}: mask_fit_cone_pairs must be bool, got {mask_fit_cone_pairs!r}")
    if (not mask_fit_cone_pairs) and arch != "epart":
        raise ValueError(
            f"{arm_spec['arm']}: mask_fit_cone_pairs=False is allowed only for family='epart', got {arch!r}"
        )

    raw_arrays: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as d:
        fit_msd = d["fit_msd"]
        fit_mreg = d["fit_mreg"]
        fit_vsc = d["fit_vsc"]
        ch_id = d["ch_id"]
        fold = d["fold"]
        w = d["w"]
        is_mc = d["is_mc"]
        is_sig = d["is_sig"]
        is_qcd = d["is_qcd"]
        proc_id = d["proc_id"]
        gen_mult = d["gen_mult_bucket"]
        if arch == "plr":
            X_tab = d["X_tab"]
            feature_names = d["feature_names"]
        else:
            raw_arrays = {
                "tok8": d["tok8"],
                "m8": d["m8"],
                "is_fit8": d["is_fit8"],
                "tok4": d["tok4"],
                "m4": d["m4"],
                "ctx": d["ctx"],
                "met_pt": d["met_pt"],
                "met_phi": d["met_phi"],
            }

    assert_arrays_blinded(is_mc, fit_vsc, fit_msd, fit_mreg, context=f"neural:{arm_spec['arm']}:fold{test_fold}")
    if arch == "epart":
        for k, arr in raw_arrays.items():
            if np.any(~np.isfinite(arr)):
                raise ValueError(f"Non-finite values in neural tensor '{k}'")
        if arm_spec.get("filter_mode", "raw_sym") == "score_filt":
            m8_f, m4_f = apply_score_filter_masks(
                raw_arrays["tok8"], raw_arrays["m8"], raw_arrays["tok4"], raw_arrays["m4"]
            )
            if np.any(raw_arrays["is_fit8"] > m8_f):
                raise AssertionError("Q3 violation: is_fit8 > m8_filt")
            raw_arrays["m8"] = m8_f
            raw_arrays["m4"] = m4_f

    target_mode = arm_spec["target_mode"]
    loss_mode = arm_spec.get("loss_mode", "tail_fp")
    decor_mode = arm_spec.get("decor_mode", "none")
    lambda_decor = float(arm_spec.get("lambda_decor", 0.0))
    mass_axis = arm_spec.get("mass_axis", "msd")
    fit_m = fit_msd if mass_axis == "msd" else fit_mreg
    mass_min_gev = float(arm_spec.get("decor_mass_min_gev", 20.0))
    mass_max_gev = float(arm_spec.get("decor_mass_max_gev", 250.0))
    y_tgt, n_cls = build_target_labels(proc_id, is_sig, gen_mult, mode=target_mode)

    hpo_cfg = arm_spec["hpo"]
    recipe = validate_neural_hpo_config(hpo_cfg, arm_name=arm_spec["arm"])
    trials = _select_trials_for_split(arm_spec)
    if hpo_trials is not None:
        trials = trials[: max(1, int(hpo_trials))]
    max_epochs = int(max_epochs_override if max_epochs_override is not None else recipe["max_epochs"])
    warmup_epochs = int(recipe["warmup_epochs"])
    lr_floor_tail_epochs = int(recipe["lr_floor_tail_epochs"])
    cosine_epochs = (
        int(recipe["cosine_epochs"])
        if max_epochs_override is None
        else max(1, max_epochs - warmup_epochs - lr_floor_tail_epochs)
    )
    patience = int(recipe["patience"])
    early_stop_rel_delta = float(recipe["early_stop_rel_delta"])
    batch_size = int(batch_size_override if batch_size_override is not None else recipe["batch_size"])
    hpo_train_fraction = float(
        hpo_train_fraction_override
        if hpo_train_fraction_override is not None
        else arm_spec.get("hpo_train_fraction", recipe["hpo_train_fraction"])
    )
    tail_alpha_ref = 0.0 if loss_mode == "bce" else float(recipe["tail_alpha_ref"])
    freq_scale = float(recipe.get("freq_scale", 0.03))
    min_ckpt_epoch = int(recipe["min_ckpt_epoch"])
    min_early_stop_epoch = int(recipe["min_early_stop_epoch"])
    neg_mode = str(arm_spec["neg_weight_mode"])
    gen0_dw = float(arm_spec["gen0lep_downweight"])
    base_seed = int(arm_spec["base_seed"])

    subsets = get_subset_specs(arm_spec["split"], ch_id)
    f0_hpo_selection: dict[str, Any] | None = None
    if reuse_fold0_hpo:
        f0_root_eff = Path(fold0_root) if fold0_root is not None else Path(out_root)
        f0_hpo_selection = load_fold0_selected_hyperparams(
            f0_root_eff / arm_spec["arm"],
            [sn for sn, _ in subsets],
            arm_spec=arm_spec,
        )

    out_dir = allocate_fold_output_dir(out_root, arm_spec["arm"], test_fold)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    te_idx_parts, te_logit_parts, te_score_parts, te_probs_parts = [], [], [], []
    va_idx_parts, va_logit_parts, va_score_parts = [], [], []
    subset_summaries: dict[str, Any] = {}
    all_converged = True
    failed_nonconv_subsets: list[str] = []

    for sub_i, (sub_name, sub_mask) in enumerate(subsets):
        fm = get_fold_masks(sub_mask, fold, is_mc, test_fold, n_folds=int(arm_spec["n_folds"]))
        tr_idx = np.flatnonzero(fm["tr_mask"])
        va_idx = np.flatnonzero(fm["va_mask"])
        te_idx = np.flatnonzero(fm["te_mask"])

        wn_tr, tr_w_stats = normalize_training_weights(
            y_tgt[tr_idx],
            w[tr_idx],
            target_mode=target_mode,
            gen_mult=gen_mult[tr_idx],
            gen0lep_downweight=gen0_dw,
            neg_weight_mode=neg_mode,
        )
        wn_va, va_w_stats = normalize_training_weights(
            y_tgt[va_idx],
            w[va_idx],
            target_mode=target_mode,
            gen_mult=gen_mult[va_idx],
            gen0lep_downweight=gen0_dw,
            neg_weight_mode=neg_mode,
        )
        prior_info = compute_prior_log_offsets(
            y_tgt[tr_idx], w[tr_idx], wn_tr, target_mode=target_mode, loss_mode=loss_mode
        )

        if arch == "plr":
            prep_state = fit_tabular_preprocessor(X_tab[tr_idx], feature_names)
            x_tr_norm = apply_tabular_preprocessor(X_tab[tr_idx], prep_state)
            x_va_norm = apply_tabular_preprocessor(X_tab[va_idx], prep_state)
            x_te_norm = apply_tabular_preprocessor(X_tab[te_idx], prep_state)
            ctx_tr_norm = ctx_va_norm = ctx_te_norm = None
        else:
            ctx_all = raw_arrays["ctx"]
            ctx_mean = np.mean(ctx_all[tr_idx], axis=0).astype(np.float32)
            ctx_std = np.maximum(np.std(ctx_all[tr_idx], axis=0), 1e-3).astype(np.float32)
            ctx_tr_norm = np.clip((ctx_all[tr_idx] - ctx_mean[None, :]) / ctx_std[None, :], -8.0, 8.0).astype(np.float32)
            ctx_va_norm = np.clip((ctx_all[va_idx] - ctx_mean[None, :]) / ctx_std[None, :], -8.0, 8.0).astype(np.float32)
            ctx_te_norm = np.clip((ctx_all[te_idx] - ctx_mean[None, :]) / ctx_std[None, :], -8.0, 8.0).astype(np.float32)
            x_tr_norm = x_va_norm = x_te_norm = None
            prep_state = {"ctx_mean": ctx_mean, "ctx_std": ctx_std}

        # Budget parity: 1 true pass per epoch over positive-weight training rows (no epoch-truncating cap)
        n_eff_full = int(tr_w_stats["n_eff"])
        steps_full = (
            int(steps_per_epoch_override)
            if steps_per_epoch_override is not None
            else max(1, int(math.ceil(float(n_eff_full) / float(batch_size))))
        )

        if reuse_fold0_hpo:
            assert f0_hpo_selection is not None
            f0_sub = f0_hpo_selection["subsets"][sub_name]
            win_rec = {
                "trial": int(f0_sub["chosen_trial"]),
                "hyperparams": f0_sub["chosen_hyperparams"],
            }
            trial_records = []
            hpo_converged = True
            use_frac_hpo = False
            rt_seed = base_seed + int(test_fold) * 1009 + sub_i * 97 + 777
            win_res = _fit_single_neural_trial(
                arch,
                win_rec["hyperparams"],
                target_mode=target_mode,
                decor_mode=decor_mode,
                lambda_decor=lambda_decor,
                tail_alpha_ref=tail_alpha_ref,
                mass_min_gev=mass_min_gev,
                mass_max_gev=mass_max_gev,
                n_cls=n_cls,
                tr_idx_fit=tr_idx,
                tr_idx_slice=tr_idx,
                va_idx=va_idx,
                te_idx=te_idx,
                y_tgt=y_tgt,
                wn_tr_fit=wn_tr,
                wn_va=wn_va,
                w_all=w,
                is_sig=is_sig,
                is_qcd=is_qcd,
                fit_m=fit_m,
                fit_vsc=fit_vsc,
                ch_id=ch_id,
                prior_log_offsets=prior_info["offsets"],
                raw_arrays=raw_arrays,
                x_tr_norm=x_tr_norm,
                x_va_norm=x_va_norm,
                x_te_norm=x_te_norm,
                ctx_tr_norm=ctx_tr_norm,
                ctx_va_norm=ctx_va_norm,
                ctx_te_norm=ctx_te_norm,
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
                steps_per_epoch=steps_full,
                early_stop_rel_delta=early_stop_rel_delta,
                warmup_epochs=warmup_epochs,
                cosine_epochs=cosine_epochs,
                lr_floor_ratio=recipe["lr_floor_ratio"],
                lr_floor_tail_epochs=lr_floor_tail_epochs,
                dropout=recipe["dropout"],
                ema_alpha=recipe["ema_alpha"],
                min_ckpt_epoch=min_ckpt_epoch,
                min_early_stop_epoch=min_early_stop_epoch,
                decor_guard_factor=recipe["decor_guard_factor"],
                decor_guard_nsigma=recipe["decor_guard_nsigma"],
                decor_ref_epochs=recipe["decor_ref_epochs"],
                decor_guard_boot_n=recipe["decor_guard_boot_n"],
                freq_scale=freq_scale,
                mask_fit_cone_pairs=mask_fit_cone_pairs,
                seed=rt_seed,
                log_tag=f"{arm_spec['arm']} f{test_fold} {sub_name} f0hp_tr{win_rec['trial']}",
            )
            va_logit, va_score, _ = logits_to_signal_logit_and_score(
                win_res["va_logits"], target_mode, prior_log_offsets=prior_info["offsets"]
            )
            rt_roc = roc_auc_and_tail(is_sig[va_idx], va_logit, w[va_idx])
            pw_va_m, fn_va_m = _pass_win_and_fail_near_masks(wn_va, fit_vsc[va_idx], fit_m[va_idx])
            rt_roc_pw = roc_auc_and_tail(is_sig[va_idx[pw_va_m]], va_logit[pw_va_m], w[va_idx[pw_va_m]])
            rt_roc_fn = (
                roc_auc_and_tail(is_sig[va_idx[fn_va_m]], va_logit[fn_va_m], w[va_idx[fn_va_m]])
                if np.any(fn_va_m)
                else {"evaluable": False}
            )
            rt_decor_diag = compute_qcd_decorrelation_metrics(
                va_logit, fit_m[va_idx], fit_vsc[va_idx], w[va_idx], is_mc[va_idx], is_qcd[va_idx]
            )
            retrain_rec = {
                "steps_per_epoch": steps_full,
                "best_epoch": win_res["best_epoch"],
                "max_epochs": win_res["max_epochs"],
                "early_stopped": win_res["early_stopped"],
                "early_stop_rel_delta": early_stop_rel_delta,
                "best_pw_metrics": win_res["best_pw_metrics"],
                "best_ema05_pw_eff_1e3": win_res["best_ema05_pw_eff_1e3"],
                "best_val_loss": round(win_res["best_val"], 6) if math.isfinite(win_res["best_val"]) else None,
                "best_ema05_pw": round(win_res["best_ema05_pw"], 6) if math.isfinite(win_res["best_ema05_pw"]) else None,
                "best_val_cls_ref": round(win_res["best_val_cls_ref"], 6) if math.isfinite(win_res["best_val_cls_ref"]) else None,
                "best_val_dec": round(win_res["best_val_dec"], 6),
                "decor_ref": win_res["decor_ref"],
                "decor_sigma_ref": win_res["decor_sigma_ref"],
                "decor_guard_limit": win_res["decor_guard_limit"],
                "decor_guard_boot_n": win_res["decor_guard_boot_n"],
                "decor_guard_boot_seed_base": win_res["decor_guard_boot_seed_base"],
                "best_decor_guard_limit": win_res["best_decor_guard_limit"],
                "hpo_val_obj_pw": round(win_res["hpo_val_obj_pw"], 6) if math.isfinite(win_res["hpo_val_obj_pw"]) else None,
                "ms_per_step_e2e": win_res["ms_per_step_e2e"],
                "decor_stratum_activity": win_res["decor_stratum_activity"],
                "min_post_warmup_disco_active_frac": win_res["min_post_warmup_disco_active_frac"],
                "converged": win_res["converged"],
                "convergence_reason": win_res["convergence_reason"],
                "lr_floor_epochs": win_res["lr_floor_epochs"],
                "warnings": win_res["warnings"],
                "val_roc": rt_roc,
                "val_roc_pass_win": rt_roc_pw,
                "val_roc_fail_near": rt_roc_fn,
                "val_qcd_decorrelation": rt_decor_diag,
                "history": win_res["history"],
            }
            sub_converged = bool(win_res["converged"])
        else:
            use_frac_hpo = hpo_train_fraction < 0.9999 and len(trials) > 1
            if use_frac_hpo:
                tr_idx_hpo = _stratified_hpo_subsample(
                    tr_idx, y_tgt, ch_id, w, hpo_train_fraction, base_seed + int(test_fold) * 1009 + sub_i * 97
                )
                wn_tr_hpo, hpo_w_stats = normalize_training_weights(
                    y_tgt[tr_idx_hpo],
                    w[tr_idx_hpo],
                    target_mode=target_mode,
                    gen_mult=gen_mult[tr_idx_hpo],
                    gen0lep_downweight=gen0_dw,
                    neg_weight_mode=neg_mode,
                )
                steps_hpo = (
                    int(steps_per_epoch_override)
                    if steps_per_epoch_override is not None
                    else max(1, int(math.ceil(float(hpo_w_stats["n_eff"]) / float(batch_size))))
                )
            else:
                tr_idx_hpo = tr_idx
                wn_tr_hpo = wn_tr
                steps_hpo = steps_full

            trial_records = []
            best_conv_key: tuple[float, float, float, float, float, float] | None = None
            best_conv_bundle: dict[str, Any] | None = None
            best_any_key: tuple[float, float, float, float, float, float] | None = None
            best_any_bundle: dict[str, Any] | None = None

            for t_i, hp in enumerate(trials):
                t_seed = base_seed + int(test_fold) * 1009 + sub_i * 97 + t_i * 13
                res = _fit_single_neural_trial(
                    arch,
                    hp,
                    target_mode=target_mode,
                    decor_mode=decor_mode,
                    lambda_decor=lambda_decor,
                    tail_alpha_ref=tail_alpha_ref,
                    mass_min_gev=mass_min_gev,
                    mass_max_gev=mass_max_gev,
                    n_cls=n_cls,
                    tr_idx_fit=tr_idx_hpo,
                    tr_idx_slice=tr_idx,
                    va_idx=va_idx,
                    te_idx=None if use_frac_hpo else te_idx,
                    y_tgt=y_tgt,
                    wn_tr_fit=wn_tr_hpo,
                    wn_va=wn_va,
                    w_all=w,
                    is_sig=is_sig,
                    is_qcd=is_qcd,
                    fit_m=fit_m,
                    fit_vsc=fit_vsc,
                    ch_id=ch_id,
                    prior_log_offsets=prior_info["offsets"],
                    raw_arrays=raw_arrays,
                    x_tr_norm=x_tr_norm,
                    x_va_norm=x_va_norm,
                    x_te_norm=None if use_frac_hpo else x_te_norm,
                    ctx_tr_norm=ctx_tr_norm,
                    ctx_va_norm=ctx_va_norm,
                    ctx_te_norm=None if use_frac_hpo else ctx_te_norm,
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                    steps_per_epoch=steps_hpo,
                    early_stop_rel_delta=early_stop_rel_delta,
                    warmup_epochs=warmup_epochs,
                    cosine_epochs=cosine_epochs,
                    lr_floor_ratio=recipe["lr_floor_ratio"],
                    lr_floor_tail_epochs=lr_floor_tail_epochs,
                    dropout=recipe["dropout"],
                    ema_alpha=recipe["ema_alpha"],
                    min_ckpt_epoch=min_ckpt_epoch,
                    min_early_stop_epoch=min_early_stop_epoch,
                    decor_guard_factor=recipe["decor_guard_factor"],
                    decor_guard_nsigma=recipe["decor_guard_nsigma"],
                    decor_ref_epochs=recipe["decor_ref_epochs"],
                    decor_guard_boot_n=recipe["decor_guard_boot_n"],
                    freq_scale=freq_scale,
                    mask_fit_cone_pairs=mask_fit_cone_pairs,
                    seed=t_seed,
                    log_tag=f"{arm_spec['arm']} f{test_fold} {sub_name} tr{t_i + 1}/{len(trials)}",
                )
                va_logit, va_score, _ = logits_to_signal_logit_and_score(
                    res["va_logits"], target_mode, prior_log_offsets=prior_info["offsets"]
                )
                roc_meta = roc_auc_and_tail(is_sig[va_idx], va_logit, w[va_idx])
                pw_va_m, fn_va_m = _pass_win_and_fail_near_masks(wn_va, fit_vsc[va_idx], fit_m[va_idx])
                roc_pw = roc_auc_and_tail(is_sig[va_idx[pw_va_m]], va_logit[pw_va_m], w[va_idx[pw_va_m]])
                roc_fn = (
                    roc_auc_and_tail(is_sig[va_idx[fn_va_m]], va_logit[fn_va_m], w[va_idx[fn_va_m]])
                    if np.any(fn_va_m)
                    else {"evaluable": False}
                )
                val_decor_diag = compute_qcd_decorrelation_metrics(
                    va_logit, fit_m[va_idx], fit_vsc[va_idx], w[va_idx], is_mc[va_idx], is_qcd[va_idx]
                )
                # Option-C HPO ranking: converged first, then guard-eligible ema05_pw_eff_1e3, then pw_eff_1e3 -> pw_eff_1e4 -> pw_auc -> -hpo_val_obj_pw
                ema05_k = float(res["best_ema05_pw_eff_1e3"]) if res["best_ema05_pw_eff_1e3"] is not None else -1.0
                pw_e3_k = float(roc_pw["eff_1e3"]) if roc_pw.get("evaluable") else -1.0
                pw_e4_k = float(roc_pw["eff_1e4"]) if roc_pw.get("evaluable") else -1.0
                pw_auc_k = float(roc_pw["auc"]) if roc_pw.get("evaluable") else -1.0
                key = (1.0 if res["converged"] else 0.0, ema05_k, pw_e3_k, pw_e4_k, pw_auc_k, -float(res["hpo_val_obj_pw"]))

                rec = {
                    "trial": t_i,
                    "hyperparams": hp,
                    "hpo_mode": "reuse_fold0_hpo" if reuse_fold0_hpo else "nested_fold_hpo",
        "hpo_source_fold0_dir": f0_hpo_selection["fold0_dir"] if f0_hpo_selection is not None else None,
        "hpo_train_fraction": 1.0 if reuse_fold0_hpo else (hpo_train_fraction if use_frac_hpo else 1.0),
                    "steps_per_epoch": steps_hpo,
                    "best_epoch": res["best_epoch"],
                    "max_epochs": res["max_epochs"],
                    "early_stopped": res["early_stopped"],
                    "best_pw_metrics": res["best_pw_metrics"],
                    "best_ema05_pw_eff_1e3": res["best_ema05_pw_eff_1e3"],
                    "best_val_loss": round(res["best_val"], 6) if math.isfinite(res["best_val"]) else None,
                    "best_ema05_pw": round(res["best_ema05_pw"], 6) if math.isfinite(res["best_ema05_pw"]) else None,
                    "best_val_cls_ref": round(res["best_val_cls_ref"], 6) if math.isfinite(res["best_val_cls_ref"]) else None,
                    "best_val_dec": round(res["best_val_dec"], 6),
                    "decor_ref": res["decor_ref"],
                    "decor_sigma_ref": res["decor_sigma_ref"],
                    "decor_guard_limit": res["decor_guard_limit"],
                    "decor_guard_boot_n": res["decor_guard_boot_n"],
                    "decor_guard_boot_seed_base": res["decor_guard_boot_seed_base"],
                    "best_decor_guard_limit": res["best_decor_guard_limit"],
                    "hpo_val_obj_pw": round(res["hpo_val_obj_pw"], 6) if math.isfinite(res["hpo_val_obj_pw"]) else None,
                    "ms_per_step_e2e": res["ms_per_step_e2e"],
                    "decor_stratum_activity": res["decor_stratum_activity"],
                    "min_post_warmup_disco_active_frac": res["min_post_warmup_disco_active_frac"],
                    "converged": res["converged"],
                    "convergence_reason": res["convergence_reason"],
                    "lr_floor_epochs": res["lr_floor_epochs"],
                    "warnings": res["warnings"],
                    "history": res["history"],
                    "val_roc": roc_meta,
                    "val_roc_pass_win": roc_pw,
                    "val_roc_fail_near": roc_fn,
                    "val_qcd_decorrelation": val_decor_diag,
                    "key": list(key),
                }
                trial_records.append(rec)

                if res["converged"] and (best_conv_key is None or key > best_conv_key):
                    best_conv_key = key
                    best_conv_bundle = {"res": res, "rec": rec, "va_logit": va_logit, "va_score": va_score}
                if best_any_key is None or key > best_any_key:
                    best_any_key = key
                    best_any_bundle = {"res": res, "rec": rec, "va_logit": va_logit, "va_score": va_score}

            if best_conv_bundle is not None:
                best_bundle = best_conv_bundle
                hpo_converged = True
            else:
                hpo_converged = False
                best_bundle = best_any_bundle

            assert best_bundle is not None
            win_rec = best_bundle["rec"]

            # If HPO used a fixed fraction < 1.0 and at least one trial converged (or allow_cap_hit), retrain winning HP on 100% of tr_idx
            retrain_rec = None
            if use_frac_hpo and (hpo_converged or allow_cap_hit):
                best_conv_bundle = None
                best_any_bundle = None
                rt_seed = base_seed + int(test_fold) * 1009 + sub_i * 97 + 777
                win_res = _fit_single_neural_trial(
                    arch,
                    win_rec["hyperparams"],
                    target_mode=target_mode,
                    decor_mode=decor_mode,
                    lambda_decor=lambda_decor,
                    tail_alpha_ref=tail_alpha_ref,
                    mass_min_gev=mass_min_gev,
                    mass_max_gev=mass_max_gev,
                    n_cls=n_cls,
                    tr_idx_fit=tr_idx,
                    tr_idx_slice=tr_idx,
                    va_idx=va_idx,
                    te_idx=te_idx,
                    y_tgt=y_tgt,
                    wn_tr_fit=wn_tr,
                    wn_va=wn_va,
                    w_all=w,
                    is_sig=is_sig,
                    is_qcd=is_qcd,
                    fit_m=fit_m,
                    fit_vsc=fit_vsc,
                    ch_id=ch_id,
                    prior_log_offsets=prior_info["offsets"],
                    raw_arrays=raw_arrays,
                    x_tr_norm=x_tr_norm,
                    x_va_norm=x_va_norm,
                    x_te_norm=x_te_norm,
                    ctx_tr_norm=ctx_tr_norm,
                    ctx_va_norm=ctx_va_norm,
                    ctx_te_norm=ctx_te_norm,
                    max_epochs=max_epochs,
                    patience=patience,
                    batch_size=batch_size,
                    steps_per_epoch=steps_full,
                    early_stop_rel_delta=early_stop_rel_delta,
                    warmup_epochs=warmup_epochs,
                    cosine_epochs=cosine_epochs,
                    lr_floor_ratio=recipe["lr_floor_ratio"],
                    lr_floor_tail_epochs=lr_floor_tail_epochs,
                    dropout=recipe["dropout"],
                    ema_alpha=recipe["ema_alpha"],
                    min_ckpt_epoch=min_ckpt_epoch,
                    min_early_stop_epoch=min_early_stop_epoch,
                    decor_guard_factor=recipe["decor_guard_factor"],
                    decor_guard_nsigma=recipe["decor_guard_nsigma"],
                    decor_ref_epochs=recipe["decor_ref_epochs"],
                    decor_guard_boot_n=recipe["decor_guard_boot_n"],
                    freq_scale=freq_scale,
                    mask_fit_cone_pairs=mask_fit_cone_pairs,
                    seed=rt_seed,
                    log_tag=f"{arm_spec['arm']} f{test_fold} {sub_name} retrain",
                )
                va_logit, va_score, _ = logits_to_signal_logit_and_score(
                    win_res["va_logits"], target_mode, prior_log_offsets=prior_info["offsets"]
                )
                rt_roc = roc_auc_and_tail(is_sig[va_idx], va_logit, w[va_idx])
                pw_va_m, fn_va_m = _pass_win_and_fail_near_masks(wn_va, fit_vsc[va_idx], fit_m[va_idx])
                rt_roc_pw = roc_auc_and_tail(is_sig[va_idx[pw_va_m]], va_logit[pw_va_m], w[va_idx[pw_va_m]])
                rt_roc_fn = (
                    roc_auc_and_tail(is_sig[va_idx[fn_va_m]], va_logit[fn_va_m], w[va_idx[fn_va_m]])
                    if np.any(fn_va_m)
                    else {"evaluable": False}
                )
                rt_decor_diag = compute_qcd_decorrelation_metrics(
                    va_logit, fit_m[va_idx], fit_vsc[va_idx], w[va_idx], is_mc[va_idx], is_qcd[va_idx]
                )
                retrain_rec = {
                    "steps_per_epoch": steps_full,
                    "best_epoch": win_res["best_epoch"],
                    "max_epochs": win_res["max_epochs"],
                    "early_stopped": win_res["early_stopped"],
                    "early_stop_rel_delta": early_stop_rel_delta,
                    "best_pw_metrics": win_res["best_pw_metrics"],
                    "best_ema05_pw_eff_1e3": win_res["best_ema05_pw_eff_1e3"],
                    "best_val_loss": round(win_res["best_val"], 6) if math.isfinite(win_res["best_val"]) else None,
                    "best_ema05_pw": round(win_res["best_ema05_pw"], 6) if math.isfinite(win_res["best_ema05_pw"]) else None,
                    "best_val_cls_ref": round(win_res["best_val_cls_ref"], 6) if math.isfinite(win_res["best_val_cls_ref"]) else None,
                    "best_val_dec": round(win_res["best_val_dec"], 6),
                    "decor_ref": win_res["decor_ref"],
                    "decor_sigma_ref": win_res["decor_sigma_ref"],
                    "decor_guard_limit": win_res["decor_guard_limit"],
                    "decor_guard_boot_n": win_res["decor_guard_boot_n"],
                    "decor_guard_boot_seed_base": win_res["decor_guard_boot_seed_base"],
                    "best_decor_guard_limit": win_res["best_decor_guard_limit"],
                    "hpo_val_obj_pw": round(win_res["hpo_val_obj_pw"], 6) if math.isfinite(win_res["hpo_val_obj_pw"]) else None,
                    "ms_per_step_e2e": win_res["ms_per_step_e2e"],
                    "decor_stratum_activity": win_res["decor_stratum_activity"],
                    "min_post_warmup_disco_active_frac": win_res["min_post_warmup_disco_active_frac"],
                    "converged": win_res["converged"],
                    "convergence_reason": win_res["convergence_reason"],
                    "lr_floor_epochs": win_res["lr_floor_epochs"],
                    "warnings": win_res["warnings"],
                    "val_roc": rt_roc,
                    "val_roc_pass_win": rt_roc_pw,
                    "val_roc_fail_near": rt_roc_fn,
                    "val_qcd_decorrelation": rt_decor_diag,
                    "history": win_res["history"],
                }
                sub_converged = bool(hpo_converged and win_res["converged"])
            else:
                win_res = best_bundle["res"]
                va_logit = best_bundle["va_logit"]
                va_score = best_bundle["va_score"]
                sub_converged = bool(hpo_converged)

        if not sub_converged:
            all_converged = False
            failed_nonconv_subsets.append(sub_name)
            if not allow_cap_hit:
                subset_summaries[sub_name] = {
                    "n_tr": int(len(tr_idx)),
                    "n_va": int(len(va_idx)),
                    "n_te": int(len(te_idx)),
                    "steps_per_epoch": steps_full,
                    "batch_size": batch_size,
                    "hpo_mode": "reuse_fold0_hpo" if reuse_fold0_hpo else "nested_fold_hpo",
        "hpo_source_fold0_dir": f0_hpo_selection["fold0_dir"] if f0_hpo_selection is not None else None,
        "hpo_train_fraction": 1.0 if reuse_fold0_hpo else (hpo_train_fraction if use_frac_hpo else 1.0),
                    "tr_weight_stats": tr_w_stats,
                    "va_weight_stats": va_w_stats,
                    "prior_correction": prior_info["summary"],
                    "chosen_trial": win_rec["trial"] if hpo_converged else None,
                    "converged": False,
                    "convergence_reason": (
                        win_res["convergence_reason"]
                        if hpo_converged
                        else f"hpo_not_converged:{win_res['convergence_reason']}"
                    ),
                    "lr_floor_epochs": int(win_res["lr_floor_epochs"]),
                    "warnings": win_res["warnings"],
                    "retrain": retrain_rec,
                    "hpo_trials": trial_records,
                }
                continue

        assert win_res["te_logits"] is not None
        te_logit, te_score, te_probs = logits_to_signal_logit_and_score(
            win_res["te_logits"], target_mode, prior_log_offsets=prior_info["offsets"]
        )
        ckpt_path = ckpt_dir / f"{sub_name}.eqx"
        eqx.tree_serialise_leaves(ckpt_path, win_res["best_model"])
        norm_path = ckpt_dir / f"{sub_name}_norm.npz"
        np.savez(norm_path, **prep_state)

        te_idx_parts.append(te_idx)
        te_logit_parts.append(te_logit)
        te_score_parts.append(te_score)
        te_probs_parts.append(te_probs)
        va_idx_parts.append(va_idx)
        va_logit_parts.append(va_logit)
        va_score_parts.append(va_score)

        final_src = retrain_rec if retrain_rec is not None else win_rec
        subset_summaries[sub_name] = {
            "n_tr": int(len(tr_idx)),
            "n_va": int(len(va_idx)),
            "n_te": int(len(te_idx)),
            "steps_per_epoch": steps_full,
            "batch_size": batch_size,
            "hpo_mode": "reuse_fold0_hpo" if reuse_fold0_hpo else "nested_fold_hpo",
        "hpo_source_fold0_dir": f0_hpo_selection["fold0_dir"] if f0_hpo_selection is not None else None,
        "hpo_train_fraction": 1.0 if reuse_fold0_hpo else (hpo_train_fraction if use_frac_hpo else 1.0),
            "tr_weight_stats": tr_w_stats,
            "va_weight_stats": va_w_stats,
            "prior_correction": prior_info["summary"],
            "chosen_trial": win_rec["trial"],
            "chosen_hyperparams": win_rec["hyperparams"],
            "best_epoch": final_src["best_epoch"],
            "max_epochs": final_src["max_epochs"],
            "early_stopped": final_src["early_stopped"],
            "best_pw_metrics": final_src["best_pw_metrics"],
            "best_ema05_pw_eff_1e3": final_src["best_ema05_pw_eff_1e3"],
            "best_val_dec": final_src["best_val_dec"],
            "decor_ref": final_src["decor_ref"],
            "decor_sigma_ref": final_src["decor_sigma_ref"],
            "decor_guard_limit": final_src["decor_guard_limit"],
            "decor_guard_boot_n": final_src["decor_guard_boot_n"],
            "decor_guard_boot_seed_base": final_src["decor_guard_boot_seed_base"],
            "best_decor_guard_limit": final_src["best_decor_guard_limit"],
            "decor_stratum_activity": final_src["decor_stratum_activity"],
            "min_post_warmup_disco_active_frac": final_src["min_post_warmup_disco_active_frac"],
            "converged": sub_converged,
            "convergence_reason": final_src["convergence_reason"],
            "lr_floor_epochs": int(final_src["lr_floor_epochs"]),
            "warnings": final_src["warnings"],
            "val_selection": final_src["val_roc"],
            "val_selection_pass_win": final_src["val_roc_pass_win"],
            "val_selection_fail_near": final_src["val_roc_fail_near"],
            "val_qcd_decorrelation": final_src["val_qcd_decorrelation"],
            "hpo_val_obj_pw": final_src["hpo_val_obj_pw"],
            "ckpt_path": str(ckpt_path),
            "norm_path": str(norm_path),
            "retrain": retrain_rec,
            "hpo_trials": trial_records,
        }

    recipe_recorded = dict(recipe)
    recipe_recorded["max_epochs_effective"] = max_epochs
    recipe_recorded["batch_size_effective"] = batch_size
    recipe_recorded["hpo_train_fraction_effective"] = 1.0 if reuse_fold0_hpo else hpo_train_fraction
    recipe_recorded["tail_alpha_ref_effective"] = tail_alpha_ref

    summary = {
        "arm": arm_spec["arm"],
        "family": arch,
        "split": arm_spec["split"],
        "filter_mode": arm_spec.get("filter_mode", "raw_sym"),
        "mask_fit_cone_pairs": mask_fit_cone_pairs,
        "target_mode": target_mode,
        "loss_mode": loss_mode,
        "decor_mode": decor_mode,
        "lambda_decor": lambda_decor,
        "mass_axis": mass_axis,
        "hpo_mode": "reuse_fold0_hpo" if reuse_fold0_hpo else "nested_fold_hpo",
        "hpo_source_fold0_dir": f0_hpo_selection["fold0_dir"] if f0_hpo_selection is not None else None,
        "hpo_train_fraction": 1.0 if reuse_fold0_hpo else hpo_train_fraction,
        "training_recipe": recipe_recorded,
        "region_definitions": {
            "pass_win": (
                f"fit_vsc >= {PASS_WIN_VSC_MIN:.2f} and "
                f"{PASS_WIN_MASS_MIN_GEV:.1f} <= fit_m <= {PASS_WIN_MASS_MAX_GEV:.1f} GeV "
                f"(strictly contains Stage-2 peak window [65.0, 115.0] GeV)"
            ),
            "decorrelation_qcd": (
                f"is_qcd == 1 and fit_vsc >= {DECOR_QCD_VSC_MIN:.2f} and "
                f"{mass_min_gev:.1f} <= fit_m <= {mass_max_gev:.1f} GeV (Pass + Fail_near)"
            ),
            "fail_near_diagnostic": (
                f"{FAIL_NEAR_VSC_MIN:.2f} <= fit_vsc < {FAIL_NEAR_VSC_MAX:.2f} and "
                f"{FAIL_NEAR_MASS_MIN_GEV:.1f} <= fit_m <= {FAIL_NEAR_MASS_MAX_GEV:.1f} GeV"
            ),
        },
        "jax_backend": backend,
        "jax_devices": devs,
        "test_fold": int(test_fold),
        "va_fold": (int(test_fold) + 1) % int(arm_spec["n_folds"]),
        "attempt_dir": out_dir.name,
        "smoke": bool(smoke),
        "converged": bool(all_converged),
        "convergence_reasons": {
            sn: sv.get("convergence_reason") for sn, sv in subset_summaries.items()
        },
        "failed_nonconverged_subsets": failed_nonconv_subsets,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": get_peak_rss_mb(),
        "subsets": subset_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if failed_nonconv_subsets and not allow_cap_hit:
        raise RuntimeError(
            f"Neural fold failed convergence for {arm_spec['arm']} fold={test_fold} "
            f"subsets={failed_nonconv_subsets} (see {out_dir / 'summary.json'})"
        )

    te_idx_all = np.concatenate(te_idx_parts)
    order_te = np.argsort(te_idx_all)
    va_idx_all = np.concatenate(va_idx_parts)
    order_va = np.argsort(va_idx_all)

    np.savez(
        out_dir / "preds.npz",
        te_idx=te_idx_all[order_te],
        te_logit=np.concatenate(te_logit_parts)[order_te],
        te_score=np.concatenate(te_score_parts)[order_te],
        te_probs=np.concatenate(te_probs_parts, axis=0)[order_te],
        va_idx=va_idx_all[order_va],
        va_logit=np.concatenate(va_logit_parts)[order_va],
        va_score=np.concatenate(va_score_parts)[order_va],
    )
    return summary
