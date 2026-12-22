"""Equinox Event-ParT with 15x15 AK8<->AK4<->MET pairwise attention & mass-decorrelation losses.

Supports:
  - Paradigm A (per-channel Event-ParT) and Paradigm B (B-1ch / B-2ch, B-RawSym / B-ScoreFilt)
  - Binary (n_classes=1), 6-Class (VVV, VH, Top, VV, VJets, QCD), and 8-Class Decay/Topology targets
  - Explicit 15th MET token (4 AK8 + 10 AK4 + 1 MET) with analytically phi-invariant mT & dPhi

Invariances verified in unit test (< 1e-5):
  - Exact permutation invariance over the 4 AK8 tokens (carried with m8 & is_fit8)
  - Exact permutation invariance over the 10 AK4_all tokens (carried with m4)
  - Exact azimuthal (phi) rotation invariance (phi excluded from node embeddings, used only via dPhi)
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def disco_sq(x: jax.Array, y: jax.Array, w: jax.Array) -> jax.Array:
    """Weighted distance correlation squared R^2(x, y) in [0, 1]."""
    w_pos = jnp.maximum(w, 0.0)
    sw = jnp.sum(w_pos)
    w_n = jnp.where(sw > 0.0, w_pos / jnp.maximum(sw, 1e-12), 0.0)
    a = jnp.abs(x[:, None] - x[None, :])
    b = jnp.abs(y[:, None] - y[None, :])
    a_r = jnp.sum(a * w_n[None, :], axis=1, keepdims=True)
    a_m = jnp.sum(a_r * w_n[:, None])
    A = a - a_r - a_r.T + a_m
    b_r = jnp.sum(b * w_n[None, :], axis=1, keepdims=True)
    b_m = jnp.sum(b_r * w_n[:, None])
    B = b - b_r - b_r.T + b_m
    ww = w_n[:, None] * w_n[None, :]
    vcov_xy = jnp.sum(ww * A * B)
    vcov_xx = jnp.sum(ww * A * A)
    vcov_yy = jnp.sum(ww * B * B)
    denom = jnp.sqrt(jnp.maximum(vcov_xx * vcov_yy, 1e-12))
    return jnp.where(sw > 0.0, vcov_xy / denom, 0.0)


def stratified_disco_sq_with_activity(
    x: jax.Array,
    y: jax.Array,
    w: jax.Array,
    strata: jax.Array,
    n_strata: int = 5,
    min_eff_n: float = 16.0,
) -> tuple[jax.Array, jax.Array]:
    """Topology-stratified DisCo with per-stratum Kish n_eff >= min_eff_n activity flags."""
    w_pos = jnp.maximum(w, 0.0)
    acc = jnp.asarray(0.0, dtype=x.dtype)
    act_w = jnp.asarray(0.0, dtype=x.dtype)
    active_flags = []
    for k in range(n_strata):
        wk = jnp.where(strata == k, w_pos, 0.0)
        sw = jnp.sum(wk)
        sw2 = jnp.sum(wk * wk)
        n_eff = jnp.where(sw2 > 0.0, (sw * sw) / jnp.maximum(sw2, 1e-18), 0.0)
        active = (sw > 1e-12) & (n_eff >= min_eff_n)
        dk = jnp.where(active, disco_sq(x, y, wk), 0.0)
        acc = acc + jnp.where(active, sw * dk, 0.0)
        act_w = act_w + jnp.where(active, sw, 0.0)
        active_flags.append(active.astype(jnp.float32))
    loss = jnp.where(act_w > 0.0, acc / jnp.maximum(act_w, 1e-9), 0.0)
    return loss, jnp.stack(active_flags, axis=0)


def stratified_disco_sq(
    x: jax.Array,
    y: jax.Array,
    w: jax.Array,
    strata: jax.Array,
    n_strata: int = 5,
    min_eff_n: float = 16.0,
) -> jax.Array:
    """Topology-stratified DisCo: decorrelates score from mass WITHIN each active topology stratum."""
    loss, _ = stratified_disco_sq_with_activity(
        x, y, w, strata, n_strata=n_strata, min_eff_n=min_eff_n
    )
    return loss


def mode_penalty(
    p: jax.Array,
    m_norm: jax.Array,
    w: jax.Array,
    order: int = 1,
    n_mass_bins: int = 10,
    n_thresholds: int = 25,
    tau: float = 0.04,
) -> jax.Array:
    """Conditional-CDF Moment Decomposition (MoDe) penalty of order l (Kitouni et al., arXiv:2010.09745).

    Implements Section 2.2-2.4 of Kitouni, Nachman, Weisser & Williams (JHEP 04 (2021) 070):
      L_MoDe^l = sum_b omega_b * int |F_b(s) - F_b^l(s)|^2 ds,
    using n_mass_bins equal-width mass bins over m_norm in [0, 1] and n_thresholds soft sigmoid
    thresholds placed at the weighted background score quantiles of the batch (thresholds and
    bandwidth without gradient), u = 2 * m_norm - 1 in [-1, 1], and F_b^l(s) = sum_{k=0}^l c_k(s) q_k(u_b)
    as the order-l orthonormal polynomial projection across mass bins. With order=1, linear dependence
    of the background efficiency on mass is permitted while orders >= 2 (bumps, tail sculpting) are penalized.
    """
    if order < 0 or order > 3:
        raise ValueError(f"MoDe order must be in 0..3, got {order}")
    m_clamped = jnp.clip(m_norm, 0.0, 1.0 - 1e-6)
    u = jnp.clip(2.0 * m_norm - 1.0, -1.0, 1.0)
    b_idx = jnp.clip(jnp.floor(m_clamped * float(n_mass_bins)).astype(jnp.int32), 0, n_mass_bins - 1)
    B = jax.nn.one_hot(b_idx, n_mass_bins, dtype=p.dtype)

    w_pos = jnp.maximum(w, 0.0)
    W_b = jnp.sum(B * w_pos[:, None], axis=0)
    sw = jnp.sum(W_b)
    omega_b = jnp.where(sw > 1e-12, W_b / jnp.maximum(sw, 1e-12), 0.0)
    u_b = jnp.where(
        W_b > 1e-12,
        jnp.sum(B * (w_pos * u)[:, None], axis=0) / jnp.maximum(W_b, 1e-12),
        0.0,
    )

    p_sg = jax.lax.stop_gradient(p)
    w_sg = jax.lax.stop_gradient(w_pos)
    p_bg_key = jnp.where(w_sg > 0.0, p_sg, jnp.inf)
    order_idx = jnp.argsort(p_bg_key)
    p_sorted = p_sg[order_idx]
    w_sorted = w_sg[order_idx]
    cw = jnp.cumsum(w_sorted)
    tot_w = jnp.maximum(cw[-1], 1e-12)
    q_grid = jnp.linspace(0.02, 0.98, n_thresholds, dtype=p.dtype)
    q_idx = jnp.clip(jnp.searchsorted(cw, q_grid * tot_w, side="left"), 0, p.shape[0] - 1)
    thresh = jax.lax.stop_gradient(p_sorted[q_idx])
    span = jax.lax.stop_gradient(jnp.maximum(thresh[-1] - thresh[0], 1e-4))
    tau_eff = jnp.asarray(float(tau), dtype=p.dtype) * span
    soft_cdf = jax.nn.sigmoid((thresh[None, :] - p[:, None]) / tau_eff)
    F_b = jnp.where(
        W_b[:, None] > 1e-12,
        (B.T @ (w_pos[:, None] * soft_cdf)) / jnp.maximum(W_b[:, None], 1e-12),
        0.0,
    )

    # Weighted orthonormal basis {q_0, ..., q_order} on {u_b} via Gram-Schmidt
    q_basis: list[jax.Array] = [jnp.ones(n_mass_bins, dtype=p.dtype)]
    for deg in range(1, order + 1):
        v = u_b ** deg
        for qk in q_basis:
            proj = jnp.sum(omega_b * v * qk)
            v = v - proj * qk
        norm_sq = jnp.sum(omega_b * v * v)
        qk_new = jnp.where(norm_sq > 1e-8, v / jnp.sqrt(jnp.maximum(norm_sq, 1e-8)), 0.0)
        q_basis.append(qk_new)

    F_proj = jnp.zeros_like(F_b)
    for qk in q_basis:
        ck = jnp.sum(omega_b[:, None] * qk[:, None] * F_b, axis=0)
        F_proj = F_proj + qk[:, None] * ck[None, :]

    resid = F_b - F_proj
    loss = jnp.mean(jnp.sum(omega_b[:, None] * (resid * resid), axis=0))
    return jnp.where(sw > 1e-12, loss, 0.0)


def _apply_dropout(x: jax.Array, rate: float, *, key=None, inference: bool = True) -> jax.Array:
    """Apply inverted Bernoulli dropout when inference=False and rate > 0."""
    if inference or rate <= 0.0:
        return x
    if key is None:
        raise ValueError("Dropout requires an explicit PRNG key when inference=False and dropout > 0")
    keep = 1.0 - float(rate)
    mask = jax.random.bernoulli(key, p=keep, shape=x.shape)
    return jnp.where(mask, x / keep, 0.0).astype(x.dtype)


class AttnBlock(eqx.Module):
    wq: eqx.nn.Linear
    wk: eqx.nn.Linear
    wv: eqx.nn.Linear
    wo: eqx.nn.Linear
    ln1: eqx.nn.LayerNorm
    ln2: eqx.nn.LayerNorm
    ff1: eqx.nn.Linear
    ff2: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)
    d_head: int = eqx.field(static=True)
    dropout: float = eqx.field(static=True)

    def __init__(self, d_model: int, n_heads: int, key, dropout: float = 0.0):
        if isinstance(dropout, bool) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        k = jax.random.split(key, 6)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.dropout = float(dropout)
        self.wq = eqx.nn.Linear(d_model, d_model, use_bias=False, key=k[0])
        self.wk = eqx.nn.Linear(d_model, d_model, use_bias=False, key=k[1])
        self.wv = eqx.nn.Linear(d_model, d_model, use_bias=False, key=k[2])
        self.wo = eqx.nn.Linear(d_model, d_model, key=k[3])
        self.ln1 = eqx.nn.LayerNorm(d_model)
        self.ln2 = eqx.nn.LayerNorm(d_model)
        self.ff1 = eqx.nn.Linear(d_model, d_model * 2, key=k[4])
        self.ff2 = eqx.nn.Linear(d_model * 2, d_model, key=k[5])

    def __call__(
        self,
        x: jax.Array,
        mask_b: jax.Array,
        pair_bias: jax.Array,
        *,
        key=None,
        inference: bool = True,
    ) -> jax.Array:
        if (not inference) and self.dropout > 0.0:
            if key is None:
                raise ValueError("AttnBlock requires explicit PRNG key when inference=False and dropout > 0")
            k_attn, k_res1, k_ff1, k_res2 = jax.random.split(key, 4)
        else:
            k_attn = k_res1 = k_ff1 = k_res2 = None
        h = jax.vmap(self.ln1)(x)
        q = jax.vmap(self.wq)(h).reshape(-1, self.n_heads, self.d_head).transpose(1, 0, 2)
        k = jax.vmap(self.wk)(h).reshape(-1, self.n_heads, self.d_head).transpose(1, 0, 2)
        v = jax.vmap(self.wv)(h).reshape(-1, self.n_heads, self.d_head).transpose(1, 0, 2)
        logits = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / jnp.sqrt(float(self.d_head)) + pair_bias
        logits = jnp.where(mask_b[None, None, :], logits, -1e9)
        attn = _apply_dropout(jax.nn.softmax(logits, axis=-1), self.dropout, key=k_attn, inference=inference)
        out = jnp.matmul(attn, v).transpose(1, 0, 2).reshape(x.shape[0], -1)
        x = x + _apply_dropout(jax.vmap(self.wo)(out), self.dropout, key=k_res1, inference=inference)
        h2 = jax.vmap(self.ln2)(x)
        ff_h = _apply_dropout(
            jax.vmap(lambda u: jax.nn.gelu(self.ff1(u)))(h2), self.dropout, key=k_ff1, inference=inference
        )
        ff = _apply_dropout(jax.vmap(self.ff2)(ff_h), self.dropout, key=k_res2, inference=inference)
        return x + ff


class EventParTV26(eqx.Module):
    emb8: eqx.nn.Linear
    emb4: eqx.nn.Linear
    emb_met: eqx.nn.Linear
    pair_mlp1: eqx.nn.Linear
    pair_mlp2: eqx.nn.Linear
    blocks: list
    cls_token: jax.Array
    cls_wq: eqx.nn.Linear
    cls_wk: eqx.nn.Linear
    cls_wv: eqx.nn.Linear
    cls_wo: eqx.nn.Linear
    cls_ln: eqx.nn.LayerNorm
    head1: eqx.nn.Linear
    head2: eqx.nn.Linear
    head_out: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    n_classes: int = eqx.field(static=True)
    mask_fit_cone_pairs: bool = eqx.field(static=True)
    dropout: float = eqx.field(static=True)

    def __init__(
        self,
        f8_in_dim: int = 29,
        f4_in_dim: int = 8,
        ctx_dim: int = 12,
        n_classes: int = 1,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        *,
        mask_fit_cone_pairs: bool,
        dropout: float = 0.0,
        key=None,
    ):
        if not isinstance(mask_fit_cone_pairs, bool):
            raise TypeError(f"mask_fit_cone_pairs must be bool, got {type(mask_fit_cone_pairs).__name__}")
        if isinstance(dropout, bool) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        ks = jax.random.split(key, 17 + n_layers)
        self.n_heads = n_heads
        self.d_model = d_model
        self.n_classes = n_classes
        self.mask_fit_cone_pairs = mask_fit_cone_pairs
        self.dropout = float(dropout)
        self.emb8 = eqx.nn.Linear(f8_in_dim, d_model, key=ks[0])
        self.emb4 = eqx.nn.Linear(f4_in_dim, d_model, key=ks[1])
        self.emb_met = eqx.nn.Linear(2, d_model, key=ks[12])  # [log1p(met_pt), had_met_guarded]
        self.pair_mlp1 = eqx.nn.Linear(12, 32, key=ks[2])
        self.pair_mlp2 = eqx.nn.Linear(32, n_heads, key=ks[3])
        self.blocks = [AttnBlock(d_model, n_heads, ks[14 + i], dropout=self.dropout) for i in range(n_layers)]
        self.cls_token = jax.random.normal(ks[4], (d_model,)) * 0.02
        self.cls_wq = eqx.nn.Linear(d_model, d_model, use_bias=False, key=ks[5])
        self.cls_wk = eqx.nn.Linear(d_model, d_model, use_bias=False, key=ks[6])
        self.cls_wv = eqx.nn.Linear(d_model, d_model, use_bias=False, key=ks[7])
        self.cls_wo = eqx.nn.Linear(d_model, d_model, key=ks[8])
        self.cls_ln = eqx.nn.LayerNorm(d_model)
        self.head1 = eqx.nn.Linear(d_model + ctx_dim, 96, key=ks[9])
        self.head2 = eqx.nn.Linear(96, 48, key=ks[10])
        self.head_out = eqx.nn.Linear(48, n_classes, key=ks[11])

    def _pair_bias_15(
        self,
        ak8: jax.Array,
        m8: jax.Array,
        is_fit8: jax.Array,
        ak4: jax.Array,
        m4: jax.Array,
        met_pt: jax.Array,
        met_phi: jax.Array,
    ) -> jax.Array:
        # 15 tokens = 4 AK8 + 10 AK4 + 1 MET; purely massless / transverse (phi-rotation invariant!)
        pt8 = jnp.expm1(jnp.clip(ak8[:, 0], 0.0, 9.0))
        pt4 = jnp.expm1(jnp.clip(ak4[:, 0], 0.0, 9.0))
        pt = jnp.concatenate([pt8, pt4, jnp.asarray([met_pt])], axis=0)
        eta = jnp.concatenate([ak8[:, 1], ak4[:, 1], jnp.asarray([0.0])], axis=0)
        phi = jnp.concatenate([ak8[:, 2], ak4[:, 2], jnp.asarray([met_phi])], axis=0)
        mask_b = jnp.concatenate([m8, m4, jnp.asarray([1.0])], axis=0) > 0.5

        de = eta[:, None] - eta[None, :]
        df = jnp.mod(phi[:, None] - phi[None, :] + jnp.pi, 2.0 * jnp.pi) - jnp.pi
        abs_df = jnp.abs(df)
        dr = jnp.sqrt(jnp.maximum(de * de + df * df, 1e-6))
        pt_min = jnp.minimum(pt[:, None], pt[None, :])
        pt_sum = jnp.maximum(pt[:, None] + pt[None, :], 1e-3)
        kt = jnp.maximum(pt_min * dr, 1e-3)
        z = jnp.maximum(pt_min / pt_sum, 1e-4)
        # Analytically phi-rotation invariant massless invariant mass & transverse mass
        m2_ij = jnp.maximum(2.0 * pt[:, None] * pt[None, :] * (jnp.cosh(jnp.clip(de, -6.0, 6.0)) - jnp.cos(df)), 1e-3)
        m_ij = jnp.sqrt(m2_ij)
        dm_w = jnp.log1p(jnp.abs(m_ij - 84.0))
        mt_ij = jnp.sqrt(jnp.maximum(2.0 * pt[:, None] * pt[None, :] * (1.0 - jnp.cos(df)), 1e-3))

        is8 = jnp.concatenate([jnp.ones(4), jnp.zeros(11)], axis=0)
        is4 = jnp.concatenate([jnp.zeros(4), jnp.ones(10), jnp.zeros(1)], axis=0)
        is_m = jnp.concatenate([jnp.zeros(14), jnp.ones(1)], axis=0)

        t88 = is8[:, None] * is8[None, :]
        t84 = is8[:, None] * is4[None, :] + is4[:, None] * is8[None, :]
        t44 = is4[:, None] * is4[None, :]
        tjm = jnp.abs(is_m[:, None] - is_m[None, :])  # jet <-> MET pair indicator
        is_jj = 1.0 - tjm - (is_m[:, None] * is_m[None, :])

        olap = ((dr < 0.8) & (is_jj > 0.5)).astype(jnp.float32)

        pf_kin = jnp.stack(
            [
                jnp.where(is_jj > 0.5, jnp.log(dr), 0.0),
                jnp.where(is_jj > 0.5, jnp.log(kt), 0.0),
                jnp.log(z),
                jnp.where(is_jj > 0.5, jnp.log(m2_ij), 0.0),
                jnp.where(is_jj > 0.5, dm_w, 0.0),
                jnp.log1p(mt_ij),
                abs_df / jnp.pi,
                olap,
            ],
            axis=-1,
        )
        pf_typ = jnp.stack([t88, t84, t44, tjm], axis=-1)
        valid_pair = mask_b[:, None] & mask_b[None, :]
        if self.mask_fit_cone_pairs:
            # Fit-jet cone mask: AK4-AK4 pairs with both AK4 inside Delta R < 0.8 of is_fit8==1
            # get the same pair features as invalid pairs (0.0) except type indicators.
            fit_mask = (is_fit8 > 0.5) & (m8 > 0.5)
            has_fit = jnp.any(fit_mask)
            fit_w = fit_mask.astype(jnp.float32)
            fit_w_sum = jnp.maximum(jnp.sum(fit_w), 1.0)
            eta_fit = jnp.sum(ak8[:, 1] * fit_w) / fit_w_sum
            phi_fit = jnp.sum(ak8[:, 2] * fit_w) / fit_w_sum
            de_4f = ak4[:, 1] - eta_fit
            df_4f = jnp.mod(ak4[:, 2] - phi_fit + jnp.pi, 2.0 * jnp.pi) - jnp.pi
            dr_4f = jnp.sqrt(jnp.maximum(de_4f * de_4f + df_4f * df_4f, 1e-6))
            in_fit_cone_4 = has_fit & (m4 > 0.5) & (dr_4f < 0.8)
            in_fit_cone_15 = jnp.concatenate([jnp.zeros(4, dtype=bool), in_fit_cone_4, jnp.zeros(1, dtype=bool)], axis=0)
            both_in_fit_cone_44 = in_fit_cone_15[:, None] & in_fit_cone_15[None, :]
            keep_kin = valid_pair & (~both_in_fit_cone_44)
        else:
            keep_kin = valid_pair
        pf_kin = jnp.where(keep_kin[:, :, None], pf_kin, 0.0)
        pf_typ = jnp.where(valid_pair[:, :, None], pf_typ, 0.0)
        pf = jnp.concatenate([pf_kin, pf_typ], axis=-1)
        u = jax.vmap(jax.vmap(lambda v: self.pair_mlp2(jax.nn.gelu(self.pair_mlp1(v)))))(pf)
        return jnp.where(valid_pair[:, :, None], u, 0.0).transpose(2, 0, 1)

    def __call__(
        self,
        ak8: jax.Array,
        m8: jax.Array,
        is_fit8: jax.Array,
        ak4: jax.Array,
        m4: jax.Array,
        ctx: jax.Array,
        met_phi: jax.Array = jnp.asarray(0.0, dtype=jnp.float32),
        met_pt: jax.Array | None = None,
        *,
        key=None,
        inference: bool = True,
    ) -> jax.Array:
        if (not inference) and self.dropout > 0.0:
            if key is None:
                raise ValueError("EventParTV26 requires explicit PRNG key when inference=False and dropout > 0")
            ks = jax.random.split(key, len(self.blocks) + 3)
        else:
            ks = [None] * (len(self.blocks) + 3)

        # Exclude phi (col 2) from node features; append binary is_fit8 -> exact invariance
        ak8_un = jnp.concatenate([ak8[:, :2], ak8[:, 3:], is_fit8[:, None]], axis=-1)  # 29 dims
        ak4_un = jnp.concatenate([ak4[:, :2], ak4[:, 3:]], axis=-1)  # 8 dims
        h8 = jax.vmap(lambda v: jax.nn.gelu(self.emb8(v)))(ak8_un) * m8[:, None]
        h4 = jax.vmap(lambda v: jax.nn.gelu(self.emb4(v)))(ak4_un) * m4[:, None]
        # ctx[4] = log1p(met_pt) when unstandardized; callers passing standardized ctx should pass explicit met_pt
        met_pt_val = jnp.expm1(jnp.clip(ctx[4], 0.0, 9.0)) if met_pt is None else jnp.maximum(met_pt, 0.0)
        h_met = jax.nn.gelu(self.emb_met(jnp.stack([ctx[4], ctx[11]])))[None, :]

        x = jnp.concatenate([h8, h4, h_met], axis=0)  # (15, d_model)
        mask_b = jnp.concatenate([m8, m4, jnp.asarray([1.0])], axis=0) > 0.5
        pb = self._pair_bias_15(ak8, m8, is_fit8, ak4, m4, met_pt_val, met_phi)
        for i, blk in enumerate(self.blocks):
            x = blk(x, mask_b, pb, key=ks[i], inference=inference)
            x = jnp.where(mask_b[:, None], x, 0.0)

        xn = jax.vmap(self.cls_ln)(x)
        dh = self.d_model // self.n_heads
        q = self.cls_wq(self.cls_token).reshape(1, self.n_heads, dh).transpose(1, 0, 2)
        k = jax.vmap(self.cls_wk)(xn).reshape(-1, self.n_heads, dh).transpose(1, 0, 2)
        v = jax.vmap(self.cls_wv)(xn).reshape(-1, self.n_heads, dh).transpose(1, 0, 2)
        logits = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) / jnp.sqrt(float(dh))
        logits = jnp.where(mask_b[None, None, :], logits, -1e9)
        attn = _apply_dropout(jax.nn.softmax(logits, axis=-1), self.dropout, key=ks[-3], inference=inference)
        pooled = self.cls_wo(jnp.matmul(attn, v).transpose(1, 0, 2).reshape(self.d_model))

        z = jnp.concatenate([pooled, ctx], axis=0)
        z = _apply_dropout(jax.nn.gelu(self.head1(z)), self.dropout, key=ks[-2], inference=inference)
        z = _apply_dropout(jax.nn.gelu(self.head2(z)), self.dropout, key=ks[-1], inference=inference)
        out = self.head_out(z)
        return out[0] if self.n_classes == 1 else out


def verify_symmetries() -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(123)
    b = 16
    tok8 = rng.normal(0.0, 0.5, (b, 4, 29)).astype(np.float32)
    tok8[:, :, 0] = rng.uniform(5.2, 6.5, (b, 4)).astype(np.float32)
    m8 = np.array([[1, 1, 1, 0]] * b, dtype=np.float32)
    is_fit8 = np.array([[0, 1, 0, 0]] * b, dtype=np.float32)
    tok4 = rng.normal(0.0, 0.5, (b, 10, 9)).astype(np.float32)
    tok4[:, :, 0] = rng.uniform(3.4, 5.0, (b, 10)).astype(np.float32)
    m4 = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0]] * b, dtype=np.float32)
    ctx = rng.normal(0.0, 1.0, (b, 12)).astype(np.float32)
    ctx[:, 4] = rng.uniform(3.0, 6.0, b).astype(np.float32)
    met_phi = rng.uniform(-np.pi, np.pi, b).astype(np.float32)
    met_pt = np.expm1(ctx[:, 4]).astype(np.float32)

    perm8 = jnp.array([2, 0, 3, 1])
    perm4 = jnp.array([7, 3, 0, 9, 1, 5, 2, 8, 4, 6])

    report = {}
    for mask_flag in (True, False):
        for nc in (1, 6, 8):
            model = EventParTV26(n_classes=nc, mask_fit_cone_pairs=mask_flag, key=jax.random.PRNGKey(nc))
            fwd = jax.jit(jax.vmap(model))
            p0 = fwd(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, met_pt)
            p_perm = fwd(tok8[:, perm8], m8[:, perm8], is_fit8[:, perm8], tok4[:, perm4], m4[:, perm4], ctx, met_phi, met_pt)
            p_rot = fwd(
                jnp.asarray(tok8).at[:, :, 2].add(1.789),
                m8,
                is_fit8,
                jnp.asarray(tok4).at[:, :, 2].add(1.789),
                m4,
                ctx,
                jnp.asarray(met_phi) + 1.789,
                met_pt,
            )
            d_perm = float(jnp.max(jnp.abs(p0 - p_perm)))
            d_rot = float(jnp.max(jnp.abs(p0 - p_rot)))
            assert d_perm < 1e-5, f"mask={mask_flag} n_classes={nc} permutation invariance failed: {d_perm}"
            assert d_rot < 1e-5, f"mask={mask_flag} n_classes={nc} azimuthal invariance failed: {d_rot}"
            # Standardized ctx (negative ctx[:, 4]) with explicit met_pt must keep MET pairwise features active
            ctx_std = ctx.copy()
            ctx_std[:, 4] = -1.5
            p_m50 = fwd(tok8, m8, is_fit8, tok4, m4, ctx_std, met_phi, np.full(b, 50.0, dtype=np.float32))
            p_m400 = fwd(tok8, m8, is_fit8, tok4, m4, ctx_std, met_phi, np.full(b, 400.0, dtype=np.float32))
            d_met = float(jnp.max(jnp.abs(p_m50 - p_m400)))
            assert d_met > 1e-5, f"mask={mask_flag} n_classes={nc} explicit met_pt had no effect when ctx[4]<0: {d_met}"
            report[f"mask_{mask_flag}_n_classes_{nc}"] = {"max_perm_diff": d_perm, "max_phi_rot_diff": d_rot, "max_met_pt_diff": d_met}
    return report


if __name__ == "__main__":
    res = verify_symmetries()
    print("EventParTV26 (15x15 + multi-class) symmetry unit test PASSED:", res)
