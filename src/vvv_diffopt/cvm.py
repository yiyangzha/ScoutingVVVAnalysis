"""Differentiable multi-variable smooth Cramer-von Mises (CvM) mass decorrelation on QCD."""

import jax
import jax.numpy as jnp
import numpy as np

SENTINEL = -990.0
DEFAULT_MASS_COLUMNS = (
    "ScoutingFatPFJetRecluster_msoftdrop_1",
    "ScoutingFatPFJetRecluster_sphere_mass",
    "ScoutingFatPFJetRecluster_mass_fraction_1",
)
DEFAULT_LOG_MASK = (False, True, False)
DEFAULT_QUANTILES = (
    0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.30,
    0.50,
    0.70, 0.85, 0.92, 0.96, 0.98, 0.99, 0.995,
)


def _transform_mass_columns(masses, log_mask, missing_values=(-99.0,)):
    """Extract float64 valid masks and transformed values for decorrelation mass axes."""
    arr = np.asarray(masses, dtype=np.float64)
    valid = np.isfinite(arr) & ~(arr < SENTINEL)
    for sentinel in missing_values:
        valid &= arr != float(sentinel)
    out = arr.copy()
    for col, use_log in enumerate(log_mask):
        if use_log:
            pos = valid[:, col] & (arr[:, col] > 0.0)
            valid[:, col] = pos
            out[pos, col] = np.log(arr[pos, col])
            out[~pos, col] = 0.0
        else:
            out[~valid[:, col], col] = 0.0
    return out, valid


def _weighted_quantile_edges(values, weights, n_bins):
    """Weighted quantile edges covering the QCD support without empty interior bins."""
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    tot = float(w.sum())
    if tot <= 0.0:
        return np.linspace(float(v.min()), float(v.max()) + 1e-6, n_bins + 1)
    cw = np.cumsum(w) / tot
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.interp(qs, cw, v)
    edges[0] = float(v[0])
    edges[-1] = float(v[-1])
    # Ensure strictly increasing interior edges even on point masses.
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1] + 1e-6:
            edges[i] = edges[i - 1] + 1e-6
    return edges


def prepare_cvm_targets(
    masses_qcd,
    w_qcd,
    *,
    n_bins=12,
    log_mask=DEFAULT_LOG_MASK,
    bin_tau_scale=0.25,
    missing_values=(-99.0,),
):
    """Build weighted quantile bin edges and inclusive QCD density rho[n_vars, n_bins]."""
    z, valid = _transform_mass_columns(masses_qcd, log_mask, missing_values)
    w = np.maximum(np.asarray(w_qcd, dtype=np.float64), 0.0)
    n_vars = z.shape[1]
    edges = np.zeros((n_vars, n_bins + 1), dtype=np.float32)
    tau_edges = np.zeros((n_vars, n_bins), dtype=np.float32)
    rho = np.zeros((n_vars, n_bins), dtype=np.float32)

    for j in range(n_vars):
        vj = valid[:, j] & (w > 0.0)
        if not vj.any():
            e = np.linspace(0.0, float(n_bins), n_bins + 1)
        else:
            e = _weighted_quantile_edges(z[vj, j], w[vj], n_bins)
        widths = np.maximum(np.diff(e), 1e-5)
        tau = np.maximum(float(bin_tau_scale) * widths, 1e-5)
        edges[j] = e.astype(np.float32)
        tau_edges[j] = tau.astype(np.float32)

    soft_bins = soft_bin_memberships_np(
        masses_qcd, log_mask=log_mask, edges=edges, tau_edges=tau_edges, missing_values=missing_values
    )
    for j in range(n_vars):
        vj = valid[:, j] & (w > 0.0)
        tot = float(w[vj].sum())
        if tot > 0.0:
            bin_tot = np.einsum("n,nb->b", w[vj], soft_bins[vj, j])
            rho[j] = (bin_tot / max(float(bin_tot.sum()), 1e-12)).astype(np.float32)
        else:
            rho[j] = np.full(n_bins, 1.0 / n_bins, dtype=np.float32)

    return {
        "edges": edges,
        "tau_edges": tau_edges,
        "rho": rho,
        "log_mask": tuple(bool(x) for x in log_mask),
        "n_bins": int(n_bins),
    }


def soft_bin_memberships_np(
    masses,
    *,
    log_mask=DEFAULT_LOG_MASK,
    edges,
    tau_edges,
    missing_values=(-99.0,),
):
    """NumPy version of soft mass-bin memberships [N, n_vars, n_bins] for precomputation."""
    z, valid = _transform_mass_columns(masses, log_mask, missing_values)
    n, n_vars = z.shape
    n_bins = edges.shape[1] - 1
    out = np.zeros((n, n_vars, n_bins), dtype=np.float32)
    for j in range(n_vars):
        ej = edges[j].astype(np.float64)
        tj = tau_edges[j].astype(np.float64)[None, :]
        zv = z[:, j:j + 1]
        left = 1.0 / (1.0 + np.exp(-np.clip((zv - ej[:-1][None, :]) / tj, -40.0, 40.0)))
        right = 1.0 / (1.0 + np.exp(-np.clip((ej[1:][None, :] - zv) / tj, -40.0, 40.0)))
        left[:, 0] = 1.0
        right[:, -1] = 1.0
        m = left * right
        row = m.sum(axis=1, keepdims=True)
        m = np.where((row > 1e-12) & valid[:, j:j + 1], m / np.maximum(row, 1e-12), 0.0)
        out[:, j] = m.astype(np.float32)
    return out


def soft_bin_memberships_jax(masses, edges, tau_edges, log_mask=DEFAULT_LOG_MASK):
    """Vectorized JAX soft mass-bin memberships [N, n_vars, n_bins]."""
    valid = jnp.isfinite(masses) & ~(masses < SENTINEL) & (masses != -99.0)
    log_arr = jnp.asarray(log_mask, dtype=bool)[None, :]
    pos = log_arr & valid & (masses > 0.0)
    valid = jnp.where(log_arr, pos, valid)
    z = jnp.where(pos, jnp.log(jnp.maximum(masses, 1e-30)), jnp.where(valid, masses, 0.0))

    lo_edges = edges[:, :-1]  # [V, B]
    hi_edges = edges[:, 1:]   # [V, B]
    zv = z[:, :, None]        # [N, V, 1]
    tj = tau_edges[None, :, :]  # [1, V, B]
    left = jax.nn.sigmoid((zv - lo_edges[None, :, :]) / tj).at[:, :, 0].set(1.0)
    right = jax.nn.sigmoid((hi_edges[None, :, :] - zv) / tj).at[:, :, -1].set(1.0)
    m = left * right
    row = m.sum(axis=2, keepdims=True)
    return jnp.where((row > 1e-12) & valid[:, :, None], m / jnp.maximum(row, 1e-12), 0.0)


def one_vs_rest_and_signal_margins(logits, signal_classes=(0, 1)):
    """Return [N, C + 1] one-vs-rest log-odds margins for each class plus combined signal."""
    n_classes = logits.shape[1]
    cols = []
    for k in range(n_classes):
        other = [c for c in range(n_classes) if c != k]
        cols.append(logits[:, k] - jax.nn.logsumexp(logits[:, other], axis=1))
    sig = list(signal_classes)
    bkg = [c for c in range(n_classes) if c not in sig]
    if bkg and sig:
        cols.append(
            jax.nn.logsumexp(logits[:, sig], axis=1) - jax.nn.logsumexp(logits[:, bkg], axis=1)
        )
    return jnp.stack(cols, axis=1)


def _weighted_quantiles_jax(scores_1d, w_1d, quantiles):
    """Weighted quantiles of a 1D score vector (detached thresholds)."""
    scores = jax.lax.stop_gradient(scores_1d.astype(jnp.float32))
    weights = jax.lax.stop_gradient(jnp.maximum(w_1d.astype(jnp.float32), 0.0))
    order = jnp.argsort(scores)
    s_sorted = scores[order]
    w_sorted = weights[order]
    tot = jnp.maximum(jnp.sum(w_sorted), 1e-12)
    cw = jnp.cumsum(w_sorted) / tot
    return jnp.interp(jnp.asarray(quantiles, dtype=jnp.float32), cw, s_sorted)


def calibrate_cvm_scale(ce_loss, cvm_loss, floor=1e-8):
    """Initial loss-ratio calibration matching vvv.ml.train decor_scale."""
    return float(ce_loss) / max(float(cvm_loss), float(floor))


def cvm_decorrelation_loss(
    logits_qcd,
    soft_bins_qcd,
    w_qcd,
    rho,
    *,
    signal_classes=(0, 1),
    quantiles=DEFAULT_QUANTILES,
    tau_score=0.20,
    eff_norm_floor=1e-4,
):
    """Variance-normalized multi-variable efficiency flatness penalty across QCD mass bins.

    Accumulates event weights and bin projections in float64 following vvv.ml.train.DecorState
    over every class margin and the combined signal margin across all three mass variables.
    """
    margins = one_vs_rest_and_signal_margins(logits_qcd, signal_classes=signal_classes)  # [N, M]
    w_f32 = jnp.maximum(w_qcd.astype(jnp.float32), 0.0)
    thresh = jax.vmap(lambda col: _weighted_quantiles_jax(col, w_f32, quantiles), in_axes=1, out_axes=0)(margins)
    pass_w = jax.nn.sigmoid((margins[:, :, None] - thresh[None, :, :]) / float(tau_score)).astype(jnp.float64)

    w64 = jnp.maximum(w_qcd.astype(jnp.float64), 0.0)
    sb64 = soft_bins_qcd.astype(jnp.float64)
    rho64 = rho.astype(jnp.float64)
    total_w = jnp.maximum(jnp.sum(w64), 1e-12)

    wsig = w64[:, None, None] * pass_w  # [N, M, T]
    g = jnp.sum(wsig, axis=0) / total_w
    var = jax.lax.stop_gradient(g * (1.0 - g))
    inv_var = 1.0 / jnp.maximum(var, float(eff_norm_floor))

    acc = jnp.einsum("nvb,nmt->vbmt", sb64, wsig)
    safe_bin_w = jnp.maximum(rho64[:, :, None, None] * total_w, 1e-12)
    eps_bin = acc / safe_bin_w
    delta = eps_bin - g[None, None, :, :]
    weighted_sq = rho64[:, :, None, None] * (delta * delta) * inv_var[None, None, :, :]

    n_t = float(len(quantiles))
    n_v = float(rho.shape[0])
    return (jnp.sum(weighted_sq) / (n_t * n_v)).astype(logits_qcd.dtype)
