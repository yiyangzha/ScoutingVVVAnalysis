"""Stage 3: 4/5 Data-isolated 1D ordered-threshold DiffOpt for v26.

Uses OOF-MC baseline shape `R_base(m)` times Data-sideband residual polynomial as the
sole production transfer factor (`#250` Q3) and enforces both-sides Data-sideband
support (`>= 1` populated bin in `[20, 50)` GeV and `>= 1` in `[150, 250)` GeV) as
a hard constraint (`#250` Q4). Reuses `vvv_diffopt.stats` (`ModelSpec`, `fit_tfmc`,
`prepare_inputs`, `split`, `sqrt_variance`, `spurious_signal`) and `vvv_diffopt.joint_stats`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_SRC), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vvv_diffopt import joint_stats, stats  # noqa: E402
from stage34 import templates_v26 as tpl  # noqa: E402
from stage34.score_cache_builder import ensure_empty_output_dir  # noqa: E402

SCALE_MEMBERS = (0, 1, 3, 4, 5, 7, 8)
PDF0, N_PDF, N_AS, N_SCALE, N_PS = 2, 101, 2, 9, 4

OQ10_CHECKPOINT_RULE_TEXT = (
    "Minimal validation loss among checkpoints satisfying hard sideband-support constraints "
    "(support_constraint_ok=True: N_raw,QCD,pk>=3, N_raw,Data,SB>=3, supported SB bins >= order+2, "
    "and both-sides Data-SB support >=1 bin in [20,50) GeV and >=1 in [150,250) GeV per #250 Q4), "
    "va_fit_ok=True under OOF-MC R_base * Data-SB residual TF (#250 Q3), no spurious mu_hat at bound, "
    "and finite va max|Z_spur| < max_z_spur_threshold (1.0); gate fails if no checkpoint passes."
)
OQ10_DECIDED_BY = "user #238"
VARIANCE_MODE_DECIDED_BY = "user #241"
VARIANCE_MODE_RULE = tpl.VARIANCE_MODE_RULE


def checkpoint_max_abs_z_spur(va_z_spur: dict[str, Any] | None) -> float:
    """Return max|Z_spur| across categories, or NaN if empty or any value is non-finite."""
    if not va_z_spur:
        return float("nan")
    vals = [float(v) for v in va_z_spur.values()]
    if any(not np.isfinite(v) for v in vals):
        return float("nan")
    return float(max(abs(v) for v in vals))


def _record_has_mu_at_bound(rec: dict[str, Any]) -> bool:
    if bool(rec.get("any_mu_at_bound", False)):
        return True
    sdiag = rec.get("spur_diagnostics") or {}
    return any(bool(v.get("mu_at_bound", False)) for v in sdiag.values())


def select_diffopt_checkpoint(
    history: Sequence[dict[str, Any]],
    *,
    max_z_spur_threshold: float = 1.0,
) -> dict[str, Any]:
    """Select the OQ-10 validation checkpoint: minimal va_loss among hard-support & closure-passing points."""
    thr = float(max_z_spur_threshold)
    eligible: list[tuple[float, int, int, dict[str, Any]]] = []
    for idx, rec in enumerate(history):
        va_fit_ok = bool(rec.get("va_fit_ok", False))
        support_ok = bool(rec["support_constraint_ok"]) if "support_constraint_ok" in rec else True
        va_loss = float(rec.get("va_loss", float("nan")))
        mz = checkpoint_max_abs_z_spur(rec.get("va_Z_spur"))
        at_bnd = _record_has_mu_at_bound(rec)
        passes = (
            va_fit_ok
            and support_ok
            and (not at_bnd)
            and bool(np.isfinite(va_loss))
            and bool(np.isfinite(mz))
            and (mz < thr)
        )
        if passes:
            eligible.append((va_loss, int(rec.get("step", idx)), idx, rec))

    base = {
        "n_checkpoints_evaluated": len(history),
        "n_checkpoints_passing_closure": len(eligible),
        "max_z_spur_threshold": thr,
        "rule": OQ10_CHECKPOINT_RULE_TEXT,
        "decided_by": OQ10_DECIDED_BY,
    }
    if not eligible:
        return {
            **base,
            "passed": False,
            "selected_index": None,
            "selected_step": None,
            "selected_checkpoint": None,
            "reason": "no_checkpoint_passes_closure",
        }

    eligible.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, best_idx, best_rec = eligible[0]
    return {
        **base,
        "passed": True,
        "selected_index": int(best_idx),
        "selected_step": int(best_rec["step"]),
        "selected_checkpoint": dict(best_rec),
        "reason": None,
    }


def estimate_sigma_mu0(inp_fixed: dict[str, Any], truth_fixed: jax.Array, truth_sigma: jax.Array) -> jax.Array:
    """Estimate initial signal-strength uncertainty `sigma_mu` from Fisher information on Pass cells."""
    sig_sr = inp_fixed["T"][stats.SIGNAL, 1:, :]
    bkg_var = inp_fixed["mc_variance"][1 : stats.QCD, 1:, :].sum(axis=0)
    tot_var = jnp.maximum(truth_fixed[1:, :] + bkg_var + truth_sigma[1:, :] ** 2, 1.0)
    mask = jnp.broadcast_to(inp_fixed["used"][None, :], sig_sr.shape)
    fisher_mu = jnp.sum(jnp.where(mask, (sig_sr ** 2) / tot_var, 0.0))
    return jnp.asarray(1.0, dtype=jnp.float64) / jnp.sqrt(jnp.maximum(fisher_mu, 1e-12))


def _scale_signal_inp(inp: dict[str, Any], alpha: jax.Array) -> dict[str, Any]:
    """Rescale `T[SIGNAL]` by `alpha` and `mc_variance[SIGNAL]` by `alpha^2` (exact scale invariance)."""
    out = dict(inp)
    out["T"] = inp["T"].at[stats.SIGNAL].multiply(alpha)
    out["mc_variance"] = inp["mc_variance"].at[stats.SIGNAL].multiply(alpha ** 2)
    return out


def evaluate_spurious_signal_wide(
    spec: stats.ModelSpec,
    inp_live: dict[str, Any],
    inp_fixed: dict[str, Any],
    truth_live: jax.Array,
    truth_fixed: jax.Array,
    truth_sigma: jax.Array,
    *,
    paired: bool,
    max_widen: int = 5,
    alpha_override: float | None = None,
    return_structural_diagnostics: bool = False,
) -> tuple[Any, ...]:
    """Evaluate box-independent spurious signal via exact signal-template scaling + adaptive widening (`#241`).

    Calls `vvv_diffopt.stats.spurious_signal` directly without modifying `ScoutingVVVAnalysis_diffopt`.
    Returns `(Z_spur, mu_hat, closure_ok, mu_at_bound, null_fit_ok, free_fit_ok, order_ok, paired_search_ok, alpha_used, sigma_mu0)`
    or, when `return_structural_diagnostics=True`, appends `(mu_structural_lower_bound, mu_at_structural_bound, n_fixed_unidentifiable)`.
    """
    sigma_mu0 = jax.lax.stop_gradient(estimate_sigma_mu0(inp_fixed, truth_fixed, truth_sigma))
    if alpha_override is None:
        alpha0 = jnp.clip(2.0 * sigma_mu0, 1.0, 1e5)
    else:
        alpha0 = jnp.asarray(float(alpha_override), dtype=jnp.float64)
    alpha0 = jax.lax.stop_gradient(alpha0)

    def _run_fixed(alpha_v: jax.Array):
        f_sc = jax.lax.stop_gradient(_scale_signal_inp(inp_fixed, alpha_v))
        zs, mu_sc, fit_ok, _, st = stats.spurious_signal(
            spec,
            f_sc,
            f_sc,
            truth_fixed,
            truth_fixed,
            truth_sigma,
            return_deviance=True,
            return_fit_status=True,
            paired=paired,
        )
        at_bnd = jnp.asarray(st["spurious_mu_at_bound"], dtype=bool)
        null_ok = jnp.asarray(st["spurious_null_fit_ok"], dtype=bool)
        free_ok = jnp.asarray(st["spurious_free_fit_ok"], dtype=bool)
        ord_ok = jnp.asarray(st["spurious_order_ok"], dtype=bool)
        pair_ok = jnp.asarray(st.get("spurious_paired_search_ok", jnp.asarray(True)), dtype=bool)
        struct_mu_lb = jnp.asarray(st.get("mu_structural_lower_bound", jnp.asarray(-jnp.inf)), dtype=jnp.float64)
        at_struct_bnd = jnp.asarray(st.get("spurious_mu_at_structural_bound", jnp.asarray(False)), dtype=bool)
        n_fixed_unid = jnp.sum(jnp.asarray(st.get("fixed_unidentifiable", jnp.zeros((1,), dtype=bool)), dtype=jnp.int32))
        return alpha_v, zs, mu_sc, fit_ok, at_bnd, null_ok, free_ok, ord_ok, pair_ok, struct_mu_lb, at_struct_bnd, n_fixed_unid

    init_res = _run_fixed(alpha0)
    if int(max_widen) > 0:
        def _cond(state):
            at_bnd, n_w = state[4], state[-1]
            return at_bnd & (n_w < int(max_widen))

        def _body(state):
            a_cur, *_, n_w = state
            res_next = _run_fixed(a_cur * 4.0)
            return (*res_next, n_w + 1)

        *loop_res, _ = jax.lax.while_loop(_cond, _body, (*init_res, jnp.asarray(0, dtype=jnp.int32)))
    else:
        loop_res = list(init_res)

    alpha_fin, zs_fx, mu_sc_fx, fit_ok_fx, at_bnd_fx, null_ok_fx, free_ok_fx, ord_ok_fx, pair_ok_fx, struct_lb_fx, at_struct_fx, n_unid_fx = loop_res
    alpha_fin = jax.lax.stop_gradient(alpha_fin)

    if paired:
        zs = zs_fx
        mu_phys = alpha_fin * mu_sc_fx
        fit_ok = fit_ok_fx
        at_bnd = at_bnd_fx
        null_ok = null_ok_fx
        free_ok = free_ok_fx
        ord_ok = ord_ok_fx
        pair_ok = pair_ok_fx
        struct_mu_lb = struct_lb_fx
        at_struct_bnd = at_struct_fx
        n_fixed_unid = n_unid_fx
    else:
        live_sc = _scale_signal_inp(inp_live, alpha_fin)
        fixed_sc = jax.lax.stop_gradient(_scale_signal_inp(inp_fixed, alpha_fin))
        zs, mu_sc, fit_ok, _, st = stats.spurious_signal(
            spec,
            live_sc,
            fixed_sc,
            truth_live,
            truth_fixed,
            truth_sigma,
            return_deviance=True,
            return_fit_status=True,
            paired=False,
        )
        mu_phys = alpha_fin * mu_sc
        at_bnd = jnp.asarray(st["spurious_mu_at_bound"], dtype=bool)
        null_ok = jnp.asarray(st["spurious_null_fit_ok"], dtype=bool)
        free_ok = jnp.asarray(st["spurious_free_fit_ok"], dtype=bool)
        ord_ok = jnp.asarray(st["spurious_order_ok"], dtype=bool)
        pair_ok = jnp.asarray(st.get("spurious_paired_search_ok", jnp.asarray(True)), dtype=bool)
        struct_mu_lb = jnp.asarray(st.get("mu_structural_lower_bound", jnp.asarray(-jnp.inf)), dtype=jnp.float64)
        at_struct_bnd = jnp.asarray(st.get("spurious_mu_at_structural_bound", jnp.asarray(False)), dtype=bool)
        n_fixed_unid = jnp.sum(jnp.asarray(st.get("fixed_unidentifiable", jnp.zeros((1,), dtype=bool)), dtype=jnp.int32))

    closure_ok = fit_ok & (~at_bnd)
    if return_structural_diagnostics:
        return (
            zs, mu_phys, closure_ok, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_fin, sigma_mu0,
            alpha_fin * struct_mu_lb, at_struct_bnd, n_fixed_unid,
        )
    return zs, mu_phys, closure_ok, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_fin, sigma_mu0


def _format_spur_diagnostics(
    cats: Sequence[str],
    zs_arr: Any,
    mus_arr: Any,
    closure_oks_arr: Any,
    at_bnds_arr: Any,
    null_oks_arr: Any,
    free_oks_arr: Any,
    ord_oks_arr: Any,
    pair_oks_arr: Any,
    alphas_arr: Any,
    sigma_mu0_arr: Any = None,
    struct_mu_lbs_arr: Any = None,
    at_struct_bnds_arr: Any = None,
    n_fixed_unid_arr: Any = None,
) -> dict[str, dict[str, Any]]:
    zs_np = np.asarray(zs_arr, dtype=np.float64)
    mus_np = np.asarray(mus_arr, dtype=np.float64)
    cl_np = np.asarray(closure_oks_arr, dtype=bool)
    ab_np = np.asarray(at_bnds_arr, dtype=bool)
    n0_np = np.asarray(null_oks_arr, dtype=bool)
    f1_np = np.asarray(free_oks_arr, dtype=bool)
    or_np = np.asarray(ord_oks_arr, dtype=bool)
    pr_np = np.asarray(pair_oks_arr, dtype=bool)
    al_np = np.asarray(alphas_arr, dtype=np.float64)
    s0_np = np.asarray(sigma_mu0_arr, dtype=np.float64) if sigma_mu0_arr is not None else np.full(len(cats), float("nan"))
    slb_np = np.asarray(struct_mu_lbs_arr, dtype=np.float64) if struct_mu_lbs_arr is not None else None
    asb_np = np.asarray(at_struct_bnds_arr, dtype=bool) if at_struct_bnds_arr is not None else None
    nfu_np = np.asarray(n_fixed_unid_arr, dtype=np.int64) if n_fixed_unid_arr is not None else None

    out: dict[str, dict[str, Any]] = {}
    for i, cat in enumerate(cats):
        zf = float(zs_np[i])
        mf = float(mus_np[i])
        af = float(al_np[i])
        s0f = float(s0_np[i])
        if np.isfinite(zf) and abs(zf) > 1e-6 and np.isfinite(mf):
            sig_mu = abs(mf / zf)
            sig_mu_src = "profile_mu_over_Z"
        elif np.isfinite(s0f) and s0f > 0.0:
            sig_mu = s0f
            sig_mu_src = "fisher_sigma_mu0"
        else:
            sig_mu = float("nan")
            sig_mu_src = "unavailable"
        entry: dict[str, Any] = {
            "Z_spur": zf,
            "mu_hat": mf,
            "sigma_mu": float(sig_mu),
            "sigma_mu_source": sig_mu_src,
            "sigma_mu0": s0f,
            "mu_at_bound": bool(ab_np[i]),
            "null_fit_ok": bool(n0_np[i]),
            "free_fit_ok": bool(f1_np[i]),
            "order_ok": bool(or_np[i]),
            "paired_search_ok": bool(pr_np[i]),
            "closure_ok": bool(cl_np[i]),
            "alpha_used": af,
            "mu_box_eff": [-5.0 * af, 10.0 * af],
        }
        if slb_np is not None:
            slb_val = float(slb_np[i])
            entry["mu_structural_lower_bound"] = 0.0 if slb_val == 0.0 else (slb_val if np.isfinite(slb_val) else None)
        if asb_np is not None:
            entry["mu_at_structural_bound"] = bool(asb_np[i])
        if nfu_np is not None:
            entry["n_fixed_unidentifiable"] = int(nfu_np[i])
        out[str(cat)] = entry
    return out


def predict_with_qcd_lnn(spec: stats.ModelSpec, inp: dict[str, Any], p: jax.Array, extra_sigma: jax.Array | None = None):
    """Mirror `vvv_diffopt.stats.predict` while applying `qcd_nc` lnN rows on Pass `bkg_qcd` (`stats.QCD`)."""
    q = stats.split(spec, p)
    theta = q["theta"]
    log_f = stats.smooth_log_kappa(theta[:, None, None, None], inp["log_up"], inp["log_down"]).sum(axis=0)
    log_f = log_f.at[:, 0].set(0.0)
    scale = jnp.exp(log_f[: stats.QCD]).at[stats.SIGNAL].multiply(q["mu"][0])
    mc = inp["T"][: stats.QCD] * scale
    variance = (inp["mc_variance"] * (scale ** 2)).sum(axis=0)
    if extra_sigma is not None:
        variance = variance + extra_sigma ** 2
    if spec.qcd_bounds:
        qcdF, rates = q["u"], q["v"]
        poly = inp["tf_modes"] @ q["c"]
    else:
        qcdF, rates = jnp.exp(q["u"]), jnp.exp(q["v"])
        poly = sum(q["c"][k] * inp["x"] ** (k + 1) for k in range(spec.tfmc_order)) if spec.tfmc_order else 0.0
    qcd_fail = qcdF * inp["F"]
    qcd_scale = jnp.exp(log_f[stats.QCD, 1:])
    qcd_pass = (qcdF * inp["F"] * inp["shape"] * jnp.exp(poly))[None, :] * (rates * inp["n0"])[:, None] * qcd_scale
    qcd = jnp.concatenate([qcd_fail[None, :], qcd_pass], axis=0)
    beta = q["beta"].reshape(spec.n_regions, spec.n_bins)
    nu = mc.sum(axis=0) + qcd + beta * stats.sqrt_variance(variance)
    return nu, mc, qcd


def _poisson_and_local_constraint_qcd(sp: stats.ModelSpec, inp: dict[str, Any], p_cat: jax.Array, data: jax.Array, extra_sigma=None):
    q = stats.split(sp, p_cat)
    nu, _, _ = predict_with_qcd_lnn(sp, inp, p_cat, extra_sigma)
    mask = inp["used"][None, :]
    valid = ((nu > 0) | ((nu == 0) & (data == 0))) & jnp.isfinite(nu) & (data >= 0) & jnp.isfinite(data)
    d = jnp.where(mask & valid, data, 0.0)
    mean = jnp.where(mask & valid, nu, 1.0)
    pos_mean = jnp.where(mask & valid & (d > 0), nu, 1.0)
    observed = jnp.where(d > 0, d, 1.0)
    diff = pos_mean - observed
    close = jnp.abs(diff) <= 0.5 * observed
    delta = jnp.where(close, diff, 0.0) / observed
    series = delta ** 2 * (0.5 + delta * (-1 / 3 + delta * (1 / 4 + delta * (-1 / 5 + delta / 6))))
    local = observed * jnp.where(jnp.abs(delta) < 1e-3, series, delta - jnp.log1p(delta))
    distant = diff - observed * (jnp.log(pos_mean) - jnp.log(observed))
    term = jnp.where(d > 0, jnp.where(close, local, distant), mean)
    unused_u = jnp.where(inp["used"], 0.0, q["u"] - float(sp.qcd_bounds))
    local_constraint = 0.5 * (jnp.sum(q["beta"] ** 2) + jnp.sum(unused_u ** 2))
    value = jnp.where(mask, term, 0.0).sum() + local_constraint
    return jnp.where(jnp.all(~mask | valid), value, jnp.inf)


def joint_nll_with_qcd_lnn(jspec: joint_stats.JointModelSpec, inps, p: jax.Array, datas, extra_sigmas=None):
    layout, _ = joint_stats.joint_param_layout(jspec)
    theta = p[slice(*layout["theta"])]
    total = 0.5 * jnp.sum(theta ** 2)
    for i, sp in enumerate(jspec.specs):
        p_cat = joint_stats._cat_param_vector(jspec, layout, p, i)
        es = None if extra_sigmas is None else extra_sigmas[i]
        total = total + _poisson_and_local_constraint_qcd(sp, inps[i], p_cat, datas[i], es)
    return total


def joint_minimise_with_qcd_lnn(
    jspec,
    inps,
    datas,
    p0,
    fixed_mu=None,
    extra_sigmas=None,
    max_iter=80,
    tol=1e-9,
    mu_bounds=None,
    unfixed_mask=None,
):
    """Exact mirror of `vvv_diffopt.joint_stats.joint_minimise` using `joint_nll_with_qcd_lnn` and optional `unfixed_mask`."""
    layout, n = joint_stats.joint_param_layout(jspec)
    i_mu = layout["mu"][0]
    unfixed = jnp.ones(n, dtype=bool)
    if unfixed_mask is not None:
        unfixed = unfixed & jnp.asarray(unfixed_mask, dtype=bool)
    if fixed_mu is not None:
        unfixed = unfixed.at[i_mu].set(False)
        p0 = p0.at[i_mu].set(fixed_mu)
    bounded = jspec.qcd_bounds or (fixed_mu is None and mu_bounds is not None)
    if bounded:
        low, high = jnp.full(n, -jnp.inf), jnp.full(n, jnp.inf)
        if fixed_mu is None and mu_bounds is not None:
            low, high = low.at[i_mu].set(mu_bounds[0]), high.at[i_mu].set(mu_bounds[1])
        if jspec.qcd_bounds:
            for c_idx in range(jspec.n_categories):
                for name, minimum, maximum in (("u", 0.0, 10.0), ("v", 0.0, 100.0), ("c", -20.0, 20.0)):
                    index = slice(*layout[f"{name}_{c_idx}"])
                    low, high = low.at[index].set(minimum), high.at[index].set(maximum)
        p0 = jnp.clip(p0, low, high)

    f = lambda p: joint_nll_with_qcd_lnn(jspec, inps, p, datas, extra_sigmas)  # noqa: E731
    grad, hess = jax.grad(f), jax.hessian(f)
    n_eff = jnp.maximum(jnp.sum(unfixed).astype(jnp.float64), 1.0)

    def body(state):
        p, val, lam, it, _ = state
        gradient = grad(p)
        free = unfixed
        boundary_ok = True
        if bounded:
            active = ((p == low) & (gradient > 0)) | ((p == high) & (gradient < 0))
            free = unfixed & ~active
            boundary_ok = jnp.all((~unfixed) | (((p > low) | (gradient >= 0)) & ((p < high) | (gradient <= 0))))
        g = jnp.where(free, gradient, 0.0)
        H = hess(p)
        H = jnp.where(free[:, None] & free[None, :], H, jnp.eye(n))
        diagonal = jnp.abs(jnp.diag(H))
        scale = jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.0))
        grad_scaled = g / scale
        curvature = H / scale[:, None] / scale[None, :]

        def inspect_curvature(_):
            eigenvalues, vectors = jnp.linalg.eigh(curvature)
            components = vectors.T @ grad_scaled
            edm = 0.5 * jnp.sum(components ** 2 / jnp.where(eigenvalues > 0, eigenvalues, 1.0))
            minimum = (eigenvalues[0] > 0) & (edm <= tol)
            return minimum, eigenvalues[0] < 0, vectors[:, 0]

        near = jnp.vdot(grad_scaled, grad_scaled) <= 2.0 * n_eff * tol
        done, saddle, downhill = jax.lax.cond(
            near, inspect_curvature, lambda _: (False, False, jnp.zeros_like(g)), None
        )
        done = jnp.isfinite(val) & done & boundary_ok

        def feasible(parameters):
            return jnp.clip(parameters, low, high) if bounded else parameters

        def escape_saddle(_):
            delta = jnp.where(free, downhill / (scale * jnp.sqrt(1.0 + lam)), 0.0)
            plus, minus = feasible(p + delta), feasible(p - delta)
            up, down = f(plus), f(minus)
            use_plus = jnp.isfinite(up) & ((up <= down) | ~jnp.isfinite(down))
            trial, tv = jnp.where(use_plus, plus, minus), jnp.where(use_plus, up, down)
            return trial, tv, jnp.isfinite(tv) & (tv < val)

        def newton(_):
            step = -jnp.linalg.solve(curvature + lam * jnp.eye(n), grad_scaled)
            trial = feasible(p + step / scale)
            tv = f(trial)
            return trial, tv, ~done & jnp.isfinite(tv) & (tv <= val) & (jnp.vdot(trial - p, g) < 0)

        trial, tv, better = jax.lax.cond(saddle, escape_saddle, newton, None)
        p_new = jnp.where(better, trial, p)
        v_new = jnp.where(better, tv, val)
        lam_new = jnp.where(better, lam * 0.3, lam * 10.0)
        return p_new, v_new, jnp.clip(lam_new, 1e-10, 1e10), it + 1, done

    def cond(state):
        return jnp.isfinite(state[1]) & (state[3] < max_iter) & ~state[4]

    state = (p0, f(p0), jnp.asarray(1e-3), 0, False)
    p, val, _, _, done = jax.lax.while_loop(cond, body, state)
    return p, val, done


def joint_significance_with_qcd_lnn(jspec, inps_live, inps_fixed, *, max_iter=80, unfixed_mask=None):
    """Simultaneous Asimov discovery significance matching `joint_stats.joint_significance` with `qcd_nc`."""
    datas_fixed = joint_stats.joint_asimov_data(jspec, inps_fixed, mu=1.0)
    p_hat, _, ok = joint_minimise_with_qcd_lnn(
        jspec,
        inps_fixed,
        datas_fixed,
        joint_stats.joint_nominal_params(jspec, 0.0),
        fixed_mu=0.0,
        max_iter=max_iter,
        unfixed_mask=unfixed_mask,
    )
    p_hat = jax.lax.stop_gradient(p_hat)
    datas_live = joint_stats.joint_asimov_data(jspec, inps_live, mu=1.0)
    nll0 = joint_nll_with_qcd_lnn(jspec, inps_live, p_hat, datas_live)
    nll1 = joint_nll_with_qcd_lnn(jspec, inps_live, joint_stats.joint_nominal_params(jspec, 1.0), datas_live)
    q0 = 2.0 * (nll0 - nll1)
    all_ok = ok
    for inp_f in inps_fixed:
        all_ok = all_ok & inp_f["tfmc_ok"] & inp_f["qcd_regions_ok"]
    return jnp.sqrt(jnp.maximum(q0, 1e-12)), all_ok


_MAX_TFMC_ORDER_PAD = int(tpl.MAX_TF_ORDER)
_JOINT_SIG_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})
_JOINT_SIG_PADDED_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})
_DIFFOPT_INIT_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})
_DIFFOPT_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})


def _pad_category_lnn_layout(cat: str, n_sr: int, lnn_names: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    base_names = tuple(str(nm) for nm in lnn_names if not str(nm).startswith("qcd_nc_"))
    std_qnc = tuple(f"qcd_nc_{cat}_sr{r}" for r in range(1, int(n_sr) + 1))
    std_set = set(std_qnc)
    extra_qnc = tuple(str(nm) for nm in lnn_names if str(nm).startswith("qcd_nc_") and str(nm) not in std_set)
    return base_names, base_names + std_qnc + extra_qnc


def _get_compiled_joint_sig_padded_fn(
    cats: tuple[str, ...],
    n_regions_t: tuple[int, ...],
    n_bins: int,
    padded_lnn_names_by_cat: tuple[tuple[str, ...], ...],
    qcd_bounds: bool,
    max_iter: int,
):
    cache_key = (
        tuple(cats),
        tuple(int(nr) for nr in n_regions_t),
        int(n_bins),
        tuple(tuple(ln) for ln in padded_lnn_names_by_cat),
        bool(qcd_bounds),
        int(max_iter),
    )
    entry = _JOINT_SIG_PADDED_JIT_CACHE.get(cache_key)
    if entry is not None:
        return entry

    specs_pad = tuple(
        stats.ModelSpec(
            n_regions=int(nr),
            n_bins=int(n_bins),
            tfmc_order=_MAX_TFMC_ORDER_PAD,
            lnn_names=tuple(ln),
            qcd_bounds=bool(qcd_bounds),
        )
        for nr, ln in zip(n_regions_t, padded_lnn_names_by_cat)
    )
    jspec_pad = joint_stats.build_joint_spec(tuple(cats), specs_pad)
    max_it_i = int(max_iter)

    @jax.jit
    def _run_padded(inps_arg, unfixed_mask):
        inps_t = tuple(inps_arg)
        inps_fixed = tuple(jax.tree_util.tree_map(jax.lax.stop_gradient, inp) for inp in inps_t)
        return joint_significance_with_qcd_lnn(
            jspec_pad, inps_t, inps_fixed, max_iter=max_it_i, unfixed_mask=unfixed_mask
        )

    entry = (_run_padded, jspec_pad)
    _JOINT_SIG_PADDED_JIT_CACHE[cache_key] = entry
    return entry


def _build_joint_sig_unfixed_mask(
    jspec_pad: joint_stats.JointModelSpec,
    actual_orders: Sequence[int],
    active_lnn_names_by_cat: Sequence[Sequence[str]],
    *,
    freeze_qcd_nc: bool = False,
) -> np.ndarray:
    layout_pad, n_pad = joint_stats.joint_param_layout(jspec_pad)
    umask = np.ones(n_pad, dtype=bool)
    active_shared: set[str] = set()
    for i, (cat, ord_i, active_lnns) in enumerate(zip(jspec_pad.categories, actual_orders, active_lnn_names_by_cat)):
        c0, c1 = layout_pad[f"c_{i}"]
        if int(ord_i) < _MAX_TFMC_ORDER_PAD:
            umask[c0 + int(ord_i) : c1] = False
        for nm in active_lnns:
            if freeze_qcd_nc and str(nm).startswith("qcd_nc_"):
                continue
            active_shared.add(joint_stats._canonical_nuisance_name(cat, nm))
    theta0 = layout_pad["theta"][0]
    for k, cname in enumerate(jspec_pad.shared_lnn_names):
        if cname not in active_shared:
            umask[theta0 + k] = False
    return umask


def _pad_inps_and_build_mask(jspec: joint_stats.JointModelSpec, inps: Sequence[dict[str, Any]]):
    cats = tuple(jspec.categories)
    n_bins = int(jspec.specs[0].n_bins)
    n_regions_t = tuple(int(sp.n_regions) for sp in jspec.specs)
    qcd_bounds = bool(jspec.qcd_bounds)
    padded_lnn_names_by_cat = tuple(
        _pad_category_lnn_layout(cat, sp.n_sr, sp.lnn_names)[1] for cat, sp in zip(cats, jspec.specs)
    )
    inps_pad: list[dict[str, Any]] = []
    for sp, inp, pad_lnn in zip(jspec.specs, inps, padded_lnn_names_by_cat):
        ord_i = int(sp.tfmc_order)
        inp_p = dict(inp)
        tfm = np.asarray(inp["tf_modes"], dtype=np.float64)
        if ord_i < _MAX_TFMC_ORDER_PAD:
            tfm = np.pad(tfm, ((0, 0), (0, _MAX_TFMC_ORDER_PAD - ord_i)), mode="constant")
        inp_p["tf_modes"] = tfm
        if tuple(sp.lnn_names) != tuple(pad_lnn):
            lu_pad = np.zeros((len(pad_lnn), 5, int(sp.n_regions), n_bins), dtype=np.float64)
            ld_pad = np.zeros((len(pad_lnn), 5, int(sp.n_regions), n_bins), dtype=np.float64)
            idx_map = {nm: idx for idx, nm in enumerate(pad_lnn)}
            if len(sp.lnn_names) > 0:
                lu_src = np.asarray(inp["log_up"], dtype=np.float64)
                ld_src = np.asarray(inp["log_down"], dtype=np.float64)
                for src_idx, nm in enumerate(sp.lnn_names):
                    dst_idx = idx_map[str(nm)]
                    lu_pad[dst_idx] = lu_src[src_idx]
                    ld_pad[dst_idx] = ld_src[src_idx]
            inp_p["log_up"] = lu_pad
            inp_p["log_down"] = ld_pad
        inps_pad.append(inp_p)
    return cats, n_regions_t, n_bins, padded_lnn_names_by_cat, qcd_bounds, tuple(inps_pad)


def eval_joint_significance_jitted(
    jspec: joint_stats.JointModelSpec,
    inps: Sequence[dict[str, Any]],
    *,
    max_iter: int = 120,
) -> tuple[float, bool]:
    """Compiled & O(1)-cached wrapper around `joint_significance_with_qcd_lnn` via order/qcd_nc padding."""
    if jspec.qcd_bounds and all(0 <= int(sp.tfmc_order) <= _MAX_TFMC_ORDER_PAD for sp in jspec.specs):
        cats, n_regions_t, n_bins, padded_lnns, qcd_bounds, inps_pad = _pad_inps_and_build_mask(jspec, inps)
        run_padded, jspec_pad = _get_compiled_joint_sig_padded_fn(
            cats, n_regions_t, n_bins, padded_lnns, qcd_bounds, int(max_iter)
        )
        umask = _build_joint_sig_unfixed_mask(
            jspec_pad,
            [int(sp.tfmc_order) for sp in jspec.specs],
            [sp.lnn_names for sp in jspec.specs],
        )
        z_j, ok_j = run_padded(inps_pad, umask)
        return float(z_j), bool(ok_j)

    cache_key = (
        tuple(jspec.categories),
        tuple(
            (int(sp.n_regions), int(sp.n_bins), int(sp.tfmc_order), tuple(sp.lnn_names), bool(sp.qcd_bounds))
            for sp in jspec.specs
        ),
        int(max_iter),
    )
    fn = _JOINT_SIG_JIT_CACHE.get(cache_key)
    if fn is None:
        max_it_i = int(max_iter)

        @jax.jit
        def _run(inps_arg):
            inps_t = tuple(inps_arg)
            inps_fixed = tuple(jax.tree_util.tree_map(jax.lax.stop_gradient, inp) for inp in inps_t)
            return joint_significance_with_qcd_lnn(jspec, inps_t, inps_fixed, max_iter=max_it_i)

        _JOINT_SIG_JIT_CACHE[cache_key] = _run
        fn = _run
    z_j, ok_j = fn(tuple(inps))
    return float(z_j), bool(ok_j)


def build_jax_inputs_from_bundle(
    bundle: dict[str, Any],
    *,
    no_mc_stats: bool = False,
    freeze_nuisances: Sequence[str] = (),
    qcd_bounds: bool = True,
) -> tuple[joint_stats.JointModelSpec, list[dict[str, Any]]]:
    """Convert a `templates_v26` discrete bundle into OOF-MC residual `(JointModelSpec, inps)` (`#250` Q3)."""
    cats = list(bundle["categories"].keys())
    edges = jnp.asarray(bundle["edges"], dtype=np.float64)
    freeze_set = set(freeze_nuisances)
    specs: list[stats.ModelSpec] = []
    inps: list[dict[str, Any]] = []

    for cat in cats:
        c = bundle["categories"][cat]
        n_sr = int(c["n_sr"])
        n_reg = n_sr + 1
        T = jnp.asarray(c["T"], dtype=jnp.float64)
        S2 = jnp.asarray(c["S2"], dtype=jnp.float64)
        if no_mc_stats:
            S2 = S2.at[: stats.QCD].set(0.0)
        data_T = jnp.asarray(c["data_T"], dtype=jnp.float64)
        data_S2 = jnp.asarray(c["data_S2"], dtype=jnp.float64)
        used = jnp.asarray(c["qcd_abcd"]["used"], dtype=bool)
        sb_mask = jnp.asarray(tpl.SIDEBAND_MASK, dtype=bool)

        r_raw = c.get("R_base", (c.get("qcd_abcd") or {}).get("R_base"))
        if r_raw is None:
            raise ValueError(f"build_jax_inputs_from_bundle: missing required OOF-MC R_base for category {cat!r}")
        R_np = np.asarray(r_raw, dtype=np.float64)
        used_np = np.asarray(c["qcd_abcd"]["used"], dtype=bool)
        if R_np.shape != (tpl.N_MASS_BINS,) or np.any(used_np & ((~np.isfinite(R_np)) | (R_np <= 0.0))):
            raise ValueError(f"build_jax_inputs_from_bundle: invalid R_base for category {cat!r}")
        R_pos = jnp.asarray(np.where(used_np, R_np, 1.0), dtype=jnp.float64)

        keep_idx = [i for i, nm in enumerate(c["lnn_names"]) if nm not in freeze_set]
        names_kept = tuple(c["lnn_names"][i] for i in keep_idx)
        if keep_idx:
            kup = jnp.asarray(c["kappa_up"][keep_idx], dtype=jnp.float64)
            kdn = jnp.asarray(c["kappa_down"][keep_idx], dtype=jnp.float64)
        else:
            kup = jnp.ones((0, 5, n_reg, tpl.N_MASS_BINS), dtype=jnp.float64)
            kdn = jnp.ones((0, 5, n_reg, tpl.N_MASS_BINS), dtype=jnp.float64)

        cat_ord = int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER)))
        sp = stats.ModelSpec(
            n_regions=n_reg,
            n_bins=tpl.N_MASS_BINS,
            tfmc_order=cat_ord,
            lnn_names=names_kept,
            qcd_bounds=qcd_bounds,
        )
        inp = dict(
            stats.prepare_inputs(
                sp,
                T,
                S2,
                kup,
                kdn,
                edges,
                used=used,
                data_qcd_T=data_T,
                data_qcd_S2=data_S2,
                sideband_mask=sb_mask,
            )
        )
        ewk_T = jnp.maximum(T[1 : stats.QCD], 0.0).sum(axis=0)
        ewk_S2 = jnp.maximum(S2[1 : stats.QCD], 0.0).sum(axis=0)
        F_d = inp["F"]
        F2_d = jnp.maximum(data_S2[0], 0.0) + ewk_S2[0]
        sb = used & sb_mask
        A_sr_d = jnp.where(sb[None, :], jnp.maximum(data_T[1:] - ewk_T[1:], 0.0), 0.0)
        A_d = A_sr_d.sum(axis=0)
        A2_d = jnp.where(sb[None, :], jnp.maximum(data_S2[1:], 0.0) + ewk_S2[1:], 0.0).sum(axis=0)
        shape_res_d, beta_d, modes_d = stats.fit_tfmc(
            A_d,
            A2_d,
            F_d * R_pos,
            F2_d * (R_pos ** 2),
            inp["x"],
            used,
            int(cat_ord),
            return_modes=True,
            fit_mask=sb,
        )
        shape_d = R_pos * shape_res_d
        norm_d = jnp.where(sb, F_d * shape_d, 0.0).sum()
        n0_d = A_sr_d.sum(axis=1) / jnp.where(norm_d > 0.0, norm_d, 1.0)
        inp["shape"] = shape_d
        inp["n0"] = n0_d
        inp["tf_modes"] = modes_d
        inp["tfmc_ok"] = (
            jnp.all(jnp.isfinite(beta_d))
            & jnp.all(jnp.isfinite(shape_d) & (shape_d > 0.0))
            & jnp.isfinite(norm_d)
            & (norm_d > 0.0)
            & jnp.all(jnp.isfinite(modes_d))
        )
        specs.append(sp)
        inps.append(inp)

    jspec = joint_stats.build_joint_spec(cats, tuple(specs))
    return jspec, inps


# --------------------------------------------------------------------------- Ordered 1D Threshold Layer & DP Warmstart


def thresholds_from_params(base_k: jax.Array, deltas_raw: jax.Array) -> jax.Array:
    """Decode `t_K = base_K`, `t_{k-1} = t_k + softplus(delta_{k-1}) + 1e-3` into descending `[t_1, ..., t_K]`."""
    k = len(deltas_raw) + 1
    if k == 1:
        return base_k[None]
    gaps = jax.nn.softplus(deltas_raw) + 1e-3
    rev = [base_k]
    cur = base_k
    for g in gaps[::-1]:
        cur = cur + g
        rev.append(cur)
    return jnp.stack(rev[::-1])


def _thresholds_from_params_np(base_k: Any, deltas_raw: Any) -> list[float]:
    """Pure-NumPy counterpart of `thresholds_from_params` (avoids per-step eager JAX ops)."""
    bk = float(np.asarray(base_k, dtype=np.float64))
    dr = np.asarray(deltas_raw, dtype=np.float64)
    if dr.size == 0:
        return [bk]
    gaps = np.logaddexp(0.0, dr) + 1e-3
    rev = [bk]
    cur = bk
    for g in gaps[::-1]:
        cur = cur + float(g)
        rev.append(cur)
    return [float(x) for x in rev[::-1]]


def params_from_thresholds(thresholds: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Invert `thresholds_from_params` for initialization from strictly decreasing `[t_1, ..., t_K]`."""
    t = np.asarray(thresholds, dtype=np.float64)
    base_k = np.array(t[-1], dtype=np.float64)
    if len(t) == 1:
        return base_k, np.zeros(0, dtype=np.float64)
    diffs = np.maximum(t[:-1] - t[1:] - 1e-3, 1e-4)
    # Inverse softplus: log(exp(y) - 1)
    deltas_raw = np.where(diffs > 20.0, diffs, np.log(np.expm1(diffs)))
    return base_k, deltas_raw


def _cowan_asimov_scalar(s: np.ndarray, b: np.ndarray, v: np.ndarray) -> np.ndarray:
    s = np.maximum(s, 0.0)
    b = np.maximum(b, 0.0)
    v = np.maximum(v, 0.0)
    ok = (s > 0.0) & (b > 0.0)
    out = np.zeros_like(s, dtype=np.float64)
    if np.any(ok):
        so, bo, vo = s[ok], b[ok], v[ok]
        exact = vo <= 1e-12 * bo * bo
        vs = np.where(exact, 1.0, vo)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            q_ex = (so + bo) * np.log1p(so / bo) - so
            t1 = (so + bo) * np.log1p((so * bo) / (bo * bo + (so + bo) * vs))
            t2 = (bo * bo / vs) * np.log1p((vs * so) / (bo * (bo + vs)))
            q_unc = t1 - t2
        q = np.where(exact, q_ex, q_unc)
        out[ok] = np.sqrt(2.0 * np.maximum(np.nan_to_num(q, nan=0.0), 0.0))
    return out


def dp_warmstart_thresholds_1d(
    grid_cat: dict[str, Any],
    n_sr: int,
    *,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    tfmc_order: int = 0,
    min_sb_bins_extra: int = 0,
    min_data_sb_low_bins: int = tpl.BOTH_SIDES_MIN_LOW_BINS,
    min_data_sb_high_bins: int = tpl.BOTH_SIDES_MIN_HIGH_BINS,
    return_info: bool = False,
) -> list[float] | tuple[list[float], dict[str, Any]]:
    """1D DP warmstart on `tr_folds` (MC) + `non_test_folds` (Data SB) enforcing floors & both-sides SB support."""
    g_cnt = int(grid_cat["n_bins_score"])
    edges = np.asarray(grid_cat["score_edges"], dtype=np.float64)
    win = np.asarray(tpl.WINDOW_BINS, dtype=np.int64)
    sb = np.asarray(tpl.SIDEBAND_MASK, dtype=bool)

    T_tr = grid_cat["T"][0]  # [G, 5, J]
    S2_tr = grid_cat["S2"][0]
    dT_sb = grid_cat["data_T_sb"][0]  # [G, J]
    n_qpk_g = grid_cat["n_raw_qcd_pk_grid"][0]  # [G]
    n_dsb_g = grid_cat["n_raw_data_sb_grid"][0]  # [G]

    s_g = np.maximum(T_tr[:, tpl.STAT_SIGNAL, :][:, win].sum(axis=1), 0.0)
    ewk_w_g = np.maximum(T_tr[:, tpl.STAT_TOP : tpl.STAT_QCD, :][:, :, win].sum(axis=(1, 2)), 0.0)
    ewk2_w_g = np.maximum(S2_tr[:, tpl.STAT_TOP : tpl.STAT_QCD, :][:, :, win].sum(axis=(1, 2)), 0.0)
    q_w_g = np.maximum(T_tr[:, tpl.STAT_QCD, :][:, win].sum(axis=1), 0.0)
    q2_w_g = np.maximum(S2_tr[:, tpl.STAT_QCD, :][:, win].sum(axis=1), 0.0)

    ewk_sb_g = np.maximum(T_tr[:, tpl.STAT_TOP : tpl.STAT_QCD, :][:, :, sb].sum(axis=(1, 2)), 0.0)
    d_sb_g = np.maximum(dT_sb[:, sb].sum(axis=1), 0.0)
    a_sb_g = d_sb_g - ewk_sb_g

    def _pref(arr: np.ndarray) -> np.ndarray:
        return np.r_[0.0, np.cumsum(arr)]

    p_s = _pref(s_g)
    p_ew = _pref(ewk_w_g)
    p_ew2 = _pref(ewk2_w_g)
    p_qw = _pref(q_w_g)
    p_qw2 = _pref(q2_w_g)
    p_asb = _pref(a_sb_g)
    p_nq = _pref(n_qpk_g)
    p_nd = _pref(n_dsb_g)

    # Evaluate score matrix M[a, b] for 0 <= a < b <= G
    S = p_s[None, :] - p_s[:, None]
    BE = p_ew[None, :] - p_ew[:, None]
    BE2 = p_ew2[None, :] - p_ew2[:, None]
    BQ = p_qw[None, :] - p_qw[:, None]
    BQ2 = p_qw2[None, :] - p_qw2[:, None]
    ASB = p_asb[None, :] - p_asb[:, None]
    NQ = p_nq[None, :] - p_nq[:, None]
    ND = p_nd[None, :] - p_nd[:, None]

    B = BE + BQ
    V = BE2 + (0.15 * BE) ** 2 + BQ2 + (0.20 * BQ) ** 2
    Z2 = _cowan_asimov_scalar(S, B, V) ** 2

    # Require strict floor on NQ, ND, supported SB mass bins (>= order + 2), and both-sides SB bins (#250 Q4)
    req_sb_bins = min(int(tfmc_order) + 2 + int(min_sb_bins_extra), len(tpl.SIDEBAND_BINS))
    tri = np.arange(g_cnt + 1)[None, :] > np.arange(g_cnt + 1)[:, None]
    valid = tri & (NQ >= float(min_raw_qcd_pk)) & (ND >= float(min_raw_data_sb)) & (ASB > 0.0) & (S > 0.0) & (B > 0.0)
    if "data_sb_cnt_mbin" in grid_cat:
        sb_cnt_all = np.asarray(grid_cat["data_sb_cnt_mbin"], dtype=np.float64)
        sb_cnt_g = sb_cnt_all[:, list(tpl.SIDEBAND_BINS)]
        p_sb_m = np.vstack([np.zeros((1, len(tpl.SIDEBAND_BINS)), dtype=np.float64), np.cumsum(sb_cnt_g, axis=0)])
        n_sb_bins_mat = np.sum((p_sb_m[None, :, :] - p_sb_m[:, None, :]) >= 1.0, axis=2)

        low_cnt_g = sb_cnt_all[:, list(tpl.LOW_SIDEBAND_BINS)]
        p_low_m = np.vstack([np.zeros((1, len(tpl.LOW_SIDEBAND_BINS)), dtype=np.float64), np.cumsum(low_cnt_g, axis=0)])
        n_low_bins_mat = np.sum((p_low_m[None, :, :] - p_low_m[:, None, :]) >= 1.0, axis=2)

        high_cnt_g = sb_cnt_all[:, list(tpl.HIGH_SIDEBAND_BINS)]
        p_high_m = np.vstack([np.zeros((1, len(tpl.HIGH_SIDEBAND_BINS)), dtype=np.float64), np.cumsum(high_cnt_g, axis=0)])
        n_high_bins_mat = np.sum((p_high_m[None, :, :] - p_high_m[:, None, :]) >= 1.0, axis=2)

        valid = (
            valid
            & (n_sb_bins_mat >= int(req_sb_bins))
            & (n_low_bins_mat >= int(min_data_sb_low_bins))
            & (n_high_bins_mat >= int(min_data_sb_high_bins))
        )
    score_mat = np.where(valid, Z2, -1e18)

    dp = np.full((n_sr + 1, g_cnt + 1), -1e18, dtype=np.float64)
    nxt = np.full((n_sr + 1, g_cnt + 1), -1, dtype=np.int32)
    dp[1, :g_cnt] = score_mat[:g_cnt, g_cnt]
    nxt[1, :g_cnt] = g_cnt

    for k in range(2, n_sr + 1):
        for a in range(0, g_cnt - k + 1):
            cand = score_mat[a, a + 1 : g_cnt] + dp[k - 1, a + 1 : g_cnt]
            b_best_rel = int(np.argmax(cand))
            if cand[b_best_rel] > -1e17:
                dp[k, a] = cand[b_best_rel]
                nxt[k, a] = a + 1 + b_best_rel

    best_a = int(np.argmax(dp[n_sr, :g_cnt]))
    if dp[n_sr, best_a] <= -1e17:
        raise RuntimeError(
            f"1D DP warmstart found no feasible {n_sr}-SR split satisfying "
            f"N_raw_QCD_pk>={min_raw_qcd_pk}, N_raw_Data_SB>={min_raw_data_sb}, "
            f"low_sb_bins>={min_data_sb_low_bins}, high_sb_bins>={min_data_sb_high_bins}"
        )

    cuts_idx = [best_a]
    cur = best_a
    for k in range(n_sr, 1, -1):
        cur = int(nxt[k, cur])
        cuts_idx.append(cur)
    # cuts_idx = [i_K, i_{K-1}, ..., i_1] ascending in score -> reverse to descending [t_1, ..., t_K]
    t_init = [float(edges[i]) for i in reversed(cuts_idx)]
    # Project strictly to exact unbinned non_test_folds hard support constraints
    if "data_sb_scores_by_mbin" in grid_cat:
        return project_ordered_thresholds_to_hard_support(
            t_init,
            grid_cat["qcd_pk_scores"],
            grid_cat["data_sb_scores"],
            grid_cat["data_sb_scores_by_mbin"],
            tfmc_order=int(tfmc_order),
            min_raw_qcd_pk=min_raw_qcd_pk,
            min_raw_data_sb=min_raw_data_sb,
            min_sb_bins_extra=min_sb_bins_extra,
            min_data_sb_low_bins=min_data_sb_low_bins,
            min_data_sb_high_bins=min_data_sb_high_bins,
            return_info=return_info,
        )
    t_proj = project_ordered_thresholds_to_floors(
        t_init,
        grid_cat["qcd_pk_scores"],
        grid_cat["data_sb_scores"],
        min_raw_qcd_pk=min_raw_qcd_pk,
        min_raw_data_sb=min_raw_data_sb,
    )
    if return_info:
        return t_proj, {"changed_by_both_sides": False, "both_sides_changed_srs": []}
    return t_proj


def evaluate_hard_support_constraint(
    thresholds: Sequence[float],
    qcd_pk_scores_sorted: np.ndarray,
    data_sb_scores_sorted: np.ndarray,
    data_sb_scores_by_mbin: Sequence[np.ndarray],
    *,
    tfmc_order: int,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_sb_bins_extra: int = 0,
    min_data_sb_low_bins: int = tpl.BOTH_SIDES_MIN_LOW_BINS,
    min_data_sb_high_bins: int = tpl.BOTH_SIDES_MIN_HIGH_BINS,
    min_gap: float = 1e-3,
) -> dict[str, Any]:
    """Evaluate exact unbinned sideband-support constraints including both-sides SB (`#250` Q4)."""
    t = [float(x) for x in thresholds]
    k_sr = len(t)
    q_s = np.asarray(qcd_pk_scores_sorted, dtype=np.float64)
    d_s = np.asarray(data_sb_scores_sorted, dtype=np.float64)
    req_sb_bins = min(int(tfmc_order) + 2 + int(min_sb_bins_extra), len(tpl.SIDEBAND_BINS))
    req_low = int(min_data_sb_low_bins)
    req_high = int(min_data_sb_high_bins)
    if len(data_sb_scores_by_mbin) < tpl.N_MASS_BINS:
        raise ValueError(f"Expected {tpl.N_MASS_BINS} mass-bin score arrays, got {len(data_sb_scores_by_mbin)}")

    ordering_ok = all((math.isfinite(x) for x in t)) and all((t[r] <= t[r - 1] - 0.5 * min_gap) for r in range(1, k_sr))
    nq_list: list[int] = []
    nd_list: list[int] = []
    nsb_bins_list: list[int] = []
    nlow_bins_list: list[int] = []
    nhigh_bins_list: list[int] = []
    failing_srs: list[dict[str, Any]] = []

    def _count_bins_in_range(mbin_indices: Sequence[int], lo: float, hi: float) -> int:
        cnt = 0
        for jb in mbin_indices:
            sj = data_sb_scores_by_mbin[jb]
            if len(sj) == 0:
                continue
            j_hi = len(sj) if np.isinf(hi) else int(np.searchsorted(sj, hi, side="left"))
            j_lo = int(np.searchsorted(sj, lo, side="left"))
            if j_hi - j_lo >= 1:
                cnt += 1
        return int(cnt)

    for r in range(k_sr):
        hi = float("inf") if r == 0 else t[r - 1]
        lo = t[r]
        if (not math.isfinite(lo)) or (r > 0 and lo >= hi):
            nq, nd, n_sb, n_lo, n_hi = 0, 0, 0, 0, 0
        else:
            idx_q_hi = len(q_s) if np.isinf(hi) else int(np.searchsorted(q_s, hi, side="left"))
            idx_d_hi = len(d_s) if np.isinf(hi) else int(np.searchsorted(d_s, hi, side="left"))
            nq = max(0, idx_q_hi - int(np.searchsorted(q_s, lo, side="left")))
            nd = max(0, idx_d_hi - int(np.searchsorted(d_s, lo, side="left")))
            n_lo = _count_bins_in_range(tpl.LOW_SIDEBAND_BINS, lo, hi)
            n_hi = _count_bins_in_range(tpl.HIGH_SIDEBAND_BINS, lo, hi)
            n_sb = n_lo + n_hi
        nq_list.append(int(nq))
        nd_list.append(int(nd))
        nsb_bins_list.append(int(n_sb))
        nlow_bins_list.append(int(n_lo))
        nhigh_bins_list.append(int(n_hi))
        low_ok = int(n_lo) >= req_low
        high_ok = int(n_hi) >= req_high
        both_ok = bool(low_ok and high_ok)
        if (
            nq < int(min_raw_qcd_pk)
            or nd < int(min_raw_data_sb)
            or n_sb < int(req_sb_bins)
            or (not both_ok)
            or (r > 0 and lo > hi - 0.5 * min_gap)
        ):
            if both_ok:
                missing_side = None
            elif (not low_ok) and (not high_ok):
                missing_side = "both"
            elif not low_ok:
                missing_side = "low"
            else:
                missing_side = "high"
            failing_srs.append(
                {
                    "sr": int(r + 1),
                    "n_raw_qcd_pk": int(nq),
                    "n_raw_data_sb": int(nd),
                    "n_raw_data_sb_bins": int(n_sb),
                    "n_raw_data_sb_low_bins": int(n_lo),
                    "n_raw_data_sb_high_bins": int(n_hi),
                    "both_sides_ok": both_ok,
                    "missing_side": missing_side,
                }
            )

    both_sides_ok_all = all(
        (n_lo >= req_low) and (n_hi >= req_high) for n_lo, n_hi in zip(nlow_bins_list, nhigh_bins_list)
    )
    ok = bool(ordering_ok and len(failing_srs) == 0)
    return {
        "ok": ok,
        "ordering_ok": bool(ordering_ok),
        "both_sides_ok_all": bool(both_sides_ok_all),
        "tfmc_order": int(tfmc_order),
        "min_raw_qcd_pk_required": int(min_raw_qcd_pk),
        "min_raw_data_sb_required": int(min_raw_data_sb),
        "required_sb_bins": int(req_sb_bins),
        "required_low_sb_bins": req_low,
        "required_high_sb_bins": req_high,
        "n_raw_qcd_pk": nq_list,
        "n_raw_data_sb": nd_list,
        "n_raw_data_sb_bins": nsb_bins_list,
        "n_raw_data_sb_low_bins": nlow_bins_list,
        "n_raw_data_sb_high_bins": nhigh_bins_list,
        "min_raw_qcd_pk": int(min(nq_list)) if nq_list else 0,
        "min_raw_data_sb": int(min(nd_list)) if nd_list else 0,
        "min_raw_data_sb_bins": int(min(nsb_bins_list)) if nsb_bins_list else 0,
        "min_raw_data_sb_low_bins": int(min(nlow_bins_list)) if nlow_bins_list else 0,
        "min_raw_data_sb_high_bins": int(min(nhigh_bins_list)) if nhigh_bins_list else 0,
        "failing_srs": failing_srs,
        "missing_side_srs": [
            {"sr": int(item["sr"]), "missing_side": item["missing_side"]}
            for item in failing_srs
            if item.get("missing_side") is not None
        ],
    }


def _project_ordered_thresholds_pass(
    thresholds: Sequence[float],
    q_s: np.ndarray,
    d_s: np.ndarray,
    data_sb_scores_by_mbin: Sequence[np.ndarray],
    *,
    req_sb_bins: int,
    min_raw_qcd_pk: int,
    min_raw_data_sb: int,
    min_data_sb_low_bins: int,
    min_data_sb_high_bins: int,
    min_gap: float,
    include_both_sides: bool,
) -> list[float]:
    t = [float(x) for x in thresholds]
    k_sr = len(t)

    def _collect_max_below(mbin_indices: Sequence[int], cur_t: float, hi: float) -> tuple[int, list[float]]:
        max_below: list[float] = []
        n_active = 0
        for jb in mbin_indices:
            sj = data_sb_scores_by_mbin[jb]
            if len(sj) == 0:
                continue
            j_hi = len(sj) if np.isinf(hi) else int(np.searchsorted(sj, hi, side="left"))
            if j_hi > 0:
                max_below.append(float(sj[j_hi - 1]))
                j_lo = int(np.searchsorted(sj, cur_t, side="left"))
                if j_hi - j_lo >= 1:
                    n_active += 1
        return n_active, max_below

    for r in range(k_sr):
        hi = float("inf") if r == 0 else t[r - 1]
        if r > 0 and t[r] >= hi - min_gap:
            t[r] = hi - min_gap

        idx_q_hi = len(q_s) if np.isinf(hi) else int(np.searchsorted(q_s, hi, side="left"))
        idx_d_hi = len(d_s) if np.isinf(hi) else int(np.searchsorted(d_s, hi, side="left"))
        if idx_q_hi < min_raw_qcd_pk or idx_d_hi < min_raw_data_sb:
            raise RuntimeError(
                f"SR {r + 1}: insufficient total events below upper bound {hi:.4f} "
                f"(qcd_pk={idx_q_hi}, data_sb={idx_d_hi})"
            )

        idx_q_lo = int(np.searchsorted(q_s, t[r], side="left"))
        idx_d_lo = int(np.searchsorted(d_s, t[r], side="left"))
        if (idx_q_hi - idx_q_lo) < min_raw_qcd_pk or (idx_d_hi - idx_d_lo) < min_raw_data_sb:
            req_q_t = float(q_s[idx_q_hi - min_raw_qcd_pk]) - 1e-6
            req_d_t = float(d_s[idx_d_hi - min_raw_data_sb]) - 1e-6
            t[r] = min(t[r], req_q_t, req_d_t, hi - min_gap)

        # Ensure >= req_sb_bins populated sideband mass bins in [t[r], hi)
        n_sb_cur, max_below_hi = _collect_max_below(tpl.SIDEBAND_BINS, t[r], hi)
        if n_sb_cur < req_sb_bins:
            if len(max_below_hi) < req_sb_bins:
                raise RuntimeError(
                    f"SR {r + 1}: only {len(max_below_hi)} populated SB mass bins below {hi:.4f}, need {req_sb_bins}"
                )
            max_below_hi.sort(reverse=True)
            req_bin_t = float(max_below_hi[req_sb_bins - 1]) - 1e-6
            t[r] = min(t[r], req_bin_t, hi - min_gap)

        if include_both_sides:
            if min_data_sb_low_bins > 0:
                n_lo_cur, low_below_hi = _collect_max_below(tpl.LOW_SIDEBAND_BINS, t[r], hi)
                if n_lo_cur < min_data_sb_low_bins:
                    if len(low_below_hi) < min_data_sb_low_bins:
                        raise RuntimeError(
                            f"SR {r + 1}: INFEASIBLE both-sides SB support — only {len(low_below_hi)} populated "
                            f"low-sideband ([20,50) GeV) bins below {hi:.4f}, need {min_data_sb_low_bins}"
                        )
                    low_below_hi.sort(reverse=True)
                    req_lo_t = float(low_below_hi[min_data_sb_low_bins - 1]) - 1e-6
                    t[r] = min(t[r], req_lo_t, hi - min_gap)

            if min_data_sb_high_bins > 0:
                n_hi_cur, high_below_hi = _collect_max_below(tpl.HIGH_SIDEBAND_BINS, t[r], hi)
                if n_hi_cur < min_data_sb_high_bins:
                    if len(high_below_hi) < min_data_sb_high_bins:
                        raise RuntimeError(
                            f"SR {r + 1}: INFEASIBLE both-sides SB support — only {len(high_below_hi)} populated "
                            f"high-sideband ([150,250) GeV) bins below {hi:.4f}, need {min_data_sb_high_bins}"
                        )
                    high_below_hi.sort(reverse=True)
                    req_hi_t = float(high_below_hi[min_data_sb_high_bins - 1]) - 1e-6
                    t[r] = min(t[r], req_hi_t, hi - min_gap)
    return t


def project_ordered_thresholds_to_hard_support(
    thresholds: Sequence[float],
    qcd_pk_scores_sorted: np.ndarray,
    data_sb_scores_sorted: np.ndarray,
    data_sb_scores_by_mbin: Sequence[np.ndarray],
    *,
    tfmc_order: int = tpl.TFMC_ORDER,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_sb_bins_extra: int = 0,
    min_data_sb_low_bins: int = tpl.BOTH_SIDES_MIN_LOW_BINS,
    min_data_sb_high_bins: int = tpl.BOTH_SIDES_MIN_HIGH_BINS,
    min_gap: float = 1e-3,
    return_info: bool = False,
) -> list[float] | tuple[list[float], dict[str, Any]]:
    """Minimal-shift exact projection onto unbinned hard sideband-support & both-sides feasible set (`#250` Q4)."""
    q_s = np.asarray(qcd_pk_scores_sorted, dtype=np.float64)
    d_s = np.asarray(data_sb_scores_sorted, dtype=np.float64)
    req_sb_bins = min(int(tfmc_order) + 2 + int(min_sb_bins_extra), len(tpl.SIDEBAND_BINS))
    t = _project_ordered_thresholds_pass(
        thresholds,
        q_s,
        d_s,
        data_sb_scores_by_mbin,
        req_sb_bins=req_sb_bins,
        min_raw_qcd_pk=int(min_raw_qcd_pk),
        min_raw_data_sb=int(min_raw_data_sb),
        min_data_sb_low_bins=int(min_data_sb_low_bins),
        min_data_sb_high_bins=int(min_data_sb_high_bins),
        min_gap=float(min_gap),
        include_both_sides=True,
    )
    check = evaluate_hard_support_constraint(
        t,
        q_s,
        d_s,
        data_sb_scores_by_mbin,
        tfmc_order=int(tfmc_order),
        min_raw_qcd_pk=min_raw_qcd_pk,
        min_raw_data_sb=min_raw_data_sb,
        min_sb_bins_extra=min_sb_bins_extra,
        min_data_sb_low_bins=min_data_sb_low_bins,
        min_data_sb_high_bins=min_data_sb_high_bins,
        min_gap=min_gap,
    )
    if not check["ok"]:
        raise RuntimeError(f"Post-projection hard support check failed: {check}")
    if not return_info:
        return t

    t_without_both_sides = _project_ordered_thresholds_pass(
        thresholds,
        q_s,
        d_s,
        data_sb_scores_by_mbin,
        req_sb_bins=req_sb_bins,
        min_raw_qcd_pk=int(min_raw_qcd_pk),
        min_raw_data_sb=int(min_raw_data_sb),
        min_data_sb_low_bins=int(min_data_sb_low_bins),
        min_data_sb_high_bins=int(min_data_sb_high_bins),
        min_gap=float(min_gap),
        include_both_sides=False,
    )
    changed_srs = [r + 1 for r, (a, b) in enumerate(zip(t, t_without_both_sides)) if abs(a - b) > 1e-12]
    info = {
        "changed_by_both_sides": bool(len(changed_srs) > 0),
        "both_sides_changed_srs": changed_srs,
        "thresholds_without_both_sides": [float(x) for x in t_without_both_sides],
        "thresholds_with_both_sides": [float(x) for x in t],
    }
    return t, info


def project_ordered_thresholds_to_floors(
    thresholds: Sequence[float],
    qcd_pk_scores_sorted: np.ndarray,
    data_sb_scores_sorted: np.ndarray,
    *,
    data_sb_scores_by_mbin: Sequence[np.ndarray] | None = None,
    tfmc_order: int = tpl.TFMC_ORDER,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_sb_bins_extra: int = 0,
    min_gap: float = 1e-3,
) -> list[float]:
    """Exact discrete floor projection on unbinned `non_test_folds` events (with SB-bin check when passed)."""
    if data_sb_scores_by_mbin is not None:
        return project_ordered_thresholds_to_hard_support(
            thresholds,
            qcd_pk_scores_sorted,
            data_sb_scores_sorted,
            data_sb_scores_by_mbin,
            tfmc_order=tfmc_order,
            min_raw_qcd_pk=min_raw_qcd_pk,
            min_raw_data_sb=min_raw_data_sb,
            min_sb_bins_extra=min_sb_bins_extra,
            min_gap=min_gap,
        )
    t = [float(x) for x in thresholds]
    k_sr = len(t)
    q_s = np.asarray(qcd_pk_scores_sorted, dtype=np.float64)
    d_s = np.asarray(data_sb_scores_sorted, dtype=np.float64)

    for r in range(k_sr):
        hi = float("inf") if r == 0 else t[r - 1]
        if r > 0 and t[r] >= hi - min_gap:
            t[r] = hi - min_gap

        idx_q_hi = len(q_s) if np.isinf(hi) else int(np.searchsorted(q_s, hi, side="left"))
        idx_d_hi = len(d_s) if np.isinf(hi) else int(np.searchsorted(d_s, hi, side="left"))
        idx_q_lo = int(np.searchsorted(q_s, t[r], side="left"))
        idx_d_lo = int(np.searchsorted(d_s, t[r], side="left"))

        nq = idx_q_hi - idx_q_lo
        nd = idx_d_hi - idx_d_lo
        if nq < min_raw_qcd_pk or nd < min_raw_data_sb:
            if idx_q_hi < min_raw_qcd_pk or idx_d_hi < min_raw_data_sb:
                raise RuntimeError(
                    f"SR {r + 1}: insufficient total events below upper bound {hi:.4f} "
                    f"(qcd_pk={idx_q_hi}, data_sb={idx_d_hi})"
                )
            req_q_t = float(q_s[idx_q_hi - min_raw_qcd_pk]) - 1e-6
            req_d_t = float(d_s[idx_d_hi - min_raw_data_sb]) - 1e-6
            t[r] = min(t[r], req_q_t, req_d_t, hi - min_gap)

    # Verify strictly decreasing and exact counts
    for r in range(k_sr):
        if r > 0 and not (t[r] < t[r - 1]):
            raise RuntimeError(f"Projection failed strict ordering at SR {r + 1}: {t}")
        hi = float("inf") if r == 0 else t[r - 1]
        nq = int(np.sum((q_s >= t[r]) & (q_s < hi)))
        nd = int(np.sum((d_s >= t[r]) & (d_s < hi)))
        if nq < min_raw_qcd_pk or nd < min_raw_data_sb:
            raise RuntimeError(f"Post-projection floor check failed at SR {r + 1}: qcd_pk={nq}, data_sb={nd}")
    return t


# --------------------------------------------------------------------------- Differentiable Mass-Binned Grid Objective


def _enough_j(
    s: jax.Array,
    w2: jax.Array,
    min_events: int = tpl.MIN_REGION_EVENTS,
) -> jax.Array:
    s_d, w2_d = jax.lax.stop_gradient(s), jax.lax.stop_gradient(w2)
    return (s_d > 0.0) & (w2_d > 0.0) & (s_d * s_d >= float(min_events) * w2_d)


def _permute_bundle_srs(bundle: dict[str, Any], order_by_cat: dict[str, list[int]]) -> dict[str, Any]:
    """Permute SR indices `[1..K]` in-place on a shallow copy of `bundle` matching purity alignment."""
    cats_out: dict[str, Any] = {}
    for cname, c in bundle["categories"].items():
        order = [int(i) for i in order_by_cat[cname]]
        if order == list(range(len(order))):
            cats_out[cname] = c
            continue
        cn = dict(c)
        reg_idx = [0] + [1 + i for i in order]
        cn["intervals"] = [c["intervals"][i] for i in order]
        cn["T"] = np.asarray(c["T"], dtype=np.float64)[:, reg_idx, :]
        cn["S2"] = np.asarray(c["S2"], dtype=np.float64)[:, reg_idx, :]
        cn["data_T"] = np.asarray(c["data_T"], dtype=np.float64)[reg_idx, :]
        cn["data_S2"] = np.asarray(c["data_S2"], dtype=np.float64)[reg_idx, :]
        if c.get("data_counts") is not None:
            cn["data_counts"] = np.asarray(c["data_counts"], dtype=np.int64)[reg_idx, :]
        cn["kappa_up"] = np.asarray(c["kappa_up"], dtype=np.float64)[:, :, reg_idx, :]
        cn["kappa_down"] = np.asarray(c["kappa_down"], dtype=np.float64)[:, :, reg_idx, :]
        if c.get("qcd_abcd") is not None:
            q_copy = dict(c["qcd_abcd"])
            for k_arr in ("B_nom", "B_err2", "B_sr_frac"):
                if k_arr in q_copy and q_copy[k_arr] is not None:
                    arr = np.asarray(q_copy[k_arr], dtype=np.float64)
                    if arr.ndim >= 1 and arr.shape[0] == len(order):
                        q_copy[k_arr] = arr[order]
            cn["qcd_abcd"] = q_copy
        if c.get("floors") is not None:
            fl_copy = dict(c["floors"])
            for k_fl in ("n_raw_qcd_pk", "n_raw_data_sb", "n_raw_data_sb_bins", "n_raw_data_sb_low_bins", "n_raw_data_sb_high_bins"):
                if k_fl in fl_copy and fl_copy[k_fl] is not None:
                    fl_copy[k_fl] = [fl_copy[k_fl][i] for i in order]
            cn["floors"] = fl_copy
        if c.get("qcd_nonclosure") is not None:
            qnc_copy = dict(c["qcd_nonclosure"])
            if qnc_copy.get("per_sr") is not None and len(qnc_copy["per_sr"]) == len(order):
                reordered = []
                for new_sr, old_i in enumerate(order, start=1):
                    ent = dict(qnc_copy["per_sr"][old_i])
                    ent["sr"] = int(new_sr)
                    reordered.append(ent)
                qnc_copy["per_sr"] = reordered
                qnc_copy["r_nc"] = [float(x["r_nc"]) for x in reordered]
                qnc_copy["sigma_stat_win"] = [float(x["sigma_stat_win"]) for x in reordered]
                qnc_copy["delta_nc"] = [float(x["delta_nc"]) for x in reordered]
                qnc_copy["delta_abs_r_nc_diag"] = [float(x["abs_r_nc_diag"]) for x in reordered]
            cn["qcd_nonclosure"] = qnc_copy
        cats_out[cname] = cn
    out = dict(bundle)
    out["categories"] = cats_out
    return out


def _compute_init_ftest_arrays(
    T_45: np.ndarray,
    S2_45: np.ndarray,
    dT_45: np.ndarray,
    dS2_45: np.ndarray,
    R_base_tr_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute init F-test Pass/Fail arrays using the production per-SR EWK-subtraction clamp (`G3-05`)."""
    ewk_T_45 = np.asarray(T_45[tpl.STAT_TOP : tpl.STAT_QCD], dtype=np.float64).sum(axis=0)
    ewk_S2_45 = np.asarray(S2_45[tpl.STAT_TOP : tpl.STAT_QCD], dtype=np.float64).sum(axis=0)
    dT_np = np.asarray(dT_45, dtype=np.float64)
    dS2_np = np.asarray(dS2_45, dtype=np.float64)
    F_45 = np.maximum(dT_np[0] - ewk_T_45[0], 0.0)
    F2_45 = np.maximum(dS2_np[0], 0.0) + np.maximum(ewk_S2_45[0], 0.0)
    mc_qcd_f45 = np.asarray(T_45[tpl.STAT_QCD, 0], dtype=np.float64)
    used_45 = (F_45 > 0.0) & (mc_qcd_f45 > 0.0) if np.any(mc_qcd_f45 > 0.0) else (F_45 > 0.0)
    r_np = np.asarray(R_base_tr_np, dtype=np.float64)
    R_pos_init = np.where(used_45 & (r_np > 0.0), r_np, 1.0)
    A_45 = np.maximum(dT_np[1:] - ewk_T_45[1:], 0.0).sum(axis=0)
    A2_45 = np.maximum(dS2_np[1:], 0.0).sum(axis=0) + np.maximum(ewk_S2_45[1:], 0.0).sum(axis=0)
    return F_45, F2_45, A_45, A2_45, used_45, R_pos_init


def _scale_projected_bundle_exposure(bundle: dict[str, Any], target_exposure: float) -> dict[str, Any]:
    """Scale a `projected_run3` discrete bundle to `target_exposure` for exact closure/parity evaluation."""
    cur_expo = float(bundle["exposure"])
    if abs(cur_expo - float(target_exposure)) <= 1e-12:
        return bundle
    ratio = float(target_exposure) / cur_expo
    fn_edge = float(bundle.get("fail_near_min_vsc", tpl.FAIL_NEAR_VSC_MIN))
    allow_zero = len(bundle.get("folds", [])) < 5
    cats_new: dict[str, Any] = {}
    for cat_name, c in bundle["categories"].items():
        cn = dict(c)
        T = np.asarray(c["T"], dtype=np.float64) * ratio
        S2 = np.asarray(c["S2"], dtype=np.float64) * (ratio ** 2)
        data_T = np.asarray(c["data_T"], dtype=np.float64) * ratio
        data_S2 = np.asarray(c["data_S2"], dtype=np.float64) * (ratio ** 2)
        d_ff_T = np.asarray(c["data_fail_far_T"], dtype=np.float64) * ratio
        d_ff_S2 = np.asarray(c["data_fail_far_S2"], dtype=np.float64) * (ratio ** 2)
        e_ff_T = np.asarray(c["ewk_fail_far_T"], dtype=np.float64) * ratio
        e_ff_S2 = np.asarray(c["ewk_fail_far_S2"], dtype=np.float64) * (ratio ** 2)
        mc_F_near = T[tpl.STAT_QCD, 0]
        mc_F_far = np.asarray(c["mc_F_far"], dtype=np.float64) * ratio
        ewk_T_near = np.vstack([T[tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], T[tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)])
        ewk_S2_near = np.vstack([S2[tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], S2[tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)])
        cat_ord = int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER)))
        R_base = np.asarray(c.get("R_base", (c.get("qcd_abcd") or {}).get("R_base")), dtype=np.float64)
        qcd_abcd = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
            data_T,
            data_S2,
            d_ff_T,
            d_ff_S2,
            ewk_T_near,
            ewk_S2_near,
            e_ff_T,
            e_ff_S2,
            R_base=R_base,
            mc_F_near=mc_F_near,
            mc_F_far=mc_F_far,
            fail_near_min_vsc=fn_edge,
            tfmc_order=cat_ord,
            allow_zero_sr_qcd=allow_zero,
        )
        cn["T"] = T
        cn["S2"] = S2
        cn["data_T"] = data_T
        cn["data_S2"] = data_S2
        cn["data_fail_far_T"] = d_ff_T
        cn["data_fail_far_S2"] = d_ff_S2
        cn["ewk_fail_far_T"] = e_ff_T
        cn["ewk_fail_far_S2"] = e_ff_S2
        cn["mc_F_far"] = mc_F_far
        cn["qcd_abcd"] = qcd_abcd
        cn["tfmc_order"] = cat_ord
        cn["tf_ftest"] = c.get("tf_ftest")
        cn["tf_uncertainty"] = qcd_abcd["tf_uncertainty"]
        cn["fail_far_crosscheck"] = qcd_abcd["crosscheck"]
        if c.get("qcd_nonclosure") is not None:
            qnc = dict(c["qcd_nonclosure"])
            if qnc.get("per_sr") is not None:
                scaled_psr = []
                for entry in qnc["per_sr"]:
                    en = dict(entry)
                    en["B_truth_win"] = float(en["B_truth_win"]) * ratio
                    en["B_pred_win"] = float(en["B_pred_win"]) * ratio
                    scaled_psr.append(en)
                qnc["per_sr"] = scaled_psr
            cn["qcd_nonclosure"] = qnc
        cats_new[cat_name] = cn
    out = dict(bundle)
    out["exposure"] = float(target_exposure)
    if "data_exposure" in out:
        out["data_exposure"] = float(out["data_exposure"]) * ratio
    out["categories"] = cats_new
    return out


def qcd_nc_excess_exact_and_smooth(
    r_nc: jax.Array,
    sigma_mc: jax.Array,
    *,
    beta: float = tpl.QCD_NC_SMOOTH_BETA,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact excess `sqrt(max(0, r_nc^2 - sigma_MC^2))` and C-infinity smooth surrogate (`#245`/`#246`)."""
    r_arr = jnp.asarray(r_nc, dtype=jnp.float64)
    s_arr = jnp.asarray(sigma_mc, dtype=jnp.float64)
    diff2 = r_arr * r_arr - s_arr * s_arr
    beta_f = float(beta)
    pos_d = diff2 > 0.0
    d_exact = jnp.where(pos_d, jnp.sqrt(jnp.where(pos_d, diff2, 1.0)), 0.0)
    d_smooth = jnp.sqrt(beta_f * jax.nn.softplus(diff2 / beta_f) + 1e-18)
    return d_exact, d_smooth


def _extract_diffopt_dyn_grid_cat(
    grid_cat: dict[str, Any],
    sp_val: int,
    *,
    enabled_nuisances: Sequence[str],
    req_jet_vars: Sequence[str],
    need_pu: bool,
    need_theory: bool,
) -> dict[str, jax.Array]:
    """Slice one split (`0=tr`, `1=va`) of a category grid into a traced JAX pytree."""
    enabled = set(enabled_nuisances)
    out: dict[str, jax.Array] = {
        "s_center": jnp.asarray(grid_cat["s_center"], dtype=jnp.float64),
        "T": jnp.asarray(grid_cat["T"][sp_val], dtype=jnp.float64),
        "S2": jnp.asarray(grid_cat["S2"][sp_val], dtype=jnp.float64),
        "T_qcd_tr_folds": jnp.asarray(grid_cat["T_qcd_tr_folds"], dtype=jnp.float64),
        "F_qcd_tr_folds": jnp.asarray(grid_cat["F_qcd_tr_folds"], dtype=jnp.float64),
        "T_fail": jnp.asarray(grid_cat[f"T_fail_{sp_val}"], dtype=jnp.float64),
        "S2_fail": jnp.asarray(grid_cat[f"S2_fail_{sp_val}"], dtype=jnp.float64),
        "data_T_sb": jnp.asarray(grid_cat["data_T_sb"][sp_val], dtype=jnp.float64),
        "data_S2_sb": jnp.asarray(grid_cat["data_S2_sb"][sp_val], dtype=jnp.float64),
        "data_fail_near_T": jnp.asarray(grid_cat.get(f"data_fail_near_T_{sp_val}", grid_cat["data_fail_near_T"]), dtype=jnp.float64),
        "data_fail_near_S2": jnp.asarray(grid_cat.get(f"data_fail_near_S2_{sp_val}", grid_cat["data_fail_near_S2"]), dtype=jnp.float64),
        "VV_T": jnp.asarray(grid_cat["VV_T"][sp_val], dtype=jnp.float64),
        "VV_S2": jnp.asarray(grid_cat["VV_S2"][sp_val], dtype=jnp.float64),
        "n_raw_qcd_pk_grid": jnp.asarray(grid_cat["n_raw_qcd_pk_grid"][sp_val], dtype=jnp.float64),
        "n_raw_data_sb_grid": jnp.asarray(grid_cat["n_raw_data_sb_grid"][sp_val], dtype=jnp.float64),
    }
    if "data_sb_cnt_mbin" in grid_cat:
        out["data_sb_cnt_mbin"] = jnp.asarray(grid_cat["data_sb_cnt_mbin"], dtype=jnp.float64)
    if "xsec" in enabled:
        out["Ts"] = jnp.asarray(grid_cat["Ts"][sp_val], dtype=jnp.float64)
    if need_pu or need_theory:
        out["Y_ratios"] = jnp.asarray(grid_cat["Y_ratios"][sp_val], dtype=jnp.float64)
        out["Y2_ratios"] = jnp.asarray(grid_cat["Y2_ratios"][sp_val], dtype=jnp.float64)
    if req_jet_vars:
        out["Yjet"] = jnp.asarray(grid_cat["Yjet"][sp_val], dtype=jnp.float64)
        out["Y2jet"] = jnp.asarray(grid_cat["Y2jet"][sp_val], dtype=jnp.float64)
    return out


def _jax_log_linear_ratio(
    F_src: jax.Array,
    A_src: jax.Array,
    used_mask: jax.Array,
    centres: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Log-linear interpolated `A_src / F_src` ratio with flat edge clamping in static-shape JAX."""
    pos = jax.lax.stop_gradient(used_mask & (F_src > 0.0) & (A_src > 0.0))
    has_pos = jnp.any(pos)
    F_safe = jnp.where(pos, jnp.maximum(F_src, 1e-30), 1.0)
    A_safe = jnp.where(pos, jnp.maximum(A_src, 1e-30), 1.0)
    log_y = jnp.where(pos, jnp.log(A_safe) - jnp.log(F_safe), 0.0)

    j_bins = centres.shape[0]
    idx = jnp.arange(j_bins, dtype=jnp.int32)
    left_idx = jax.lax.associative_scan(jnp.maximum, jnp.where(pos, idx, -1))
    right_idx = jax.lax.associative_scan(jnp.minimum, jnp.where(pos, idx, j_bins)[::-1])[::-1]

    li = jnp.where(left_idx >= 0, left_idx, right_idx)
    ri = jnp.where(right_idx < j_bins, right_idx, left_idx)
    li_s = jnp.clip(li, 0, j_bins - 1)
    ri_s = jnp.clip(ri, 0, j_bins - 1)

    x0 = centres[li_s]
    x1 = centres[ri_s]
    y0 = log_y[li_s]
    y1 = log_y[ri_s]
    dx = x1 - x0
    same = (ri_s == li_s) | (jnp.abs(dx) <= 1e-12)
    t = (centres - x0) / jnp.where(same, 1.0, dx)
    log_r = jnp.where(pos, log_y, jnp.where(same, y0, y0 + t * (y1 - y0)))
    r_unnorm = jnp.where(has_pos, jnp.exp(jnp.clip(log_r, -30.0, 30.0)), 1.0)
    return r_unnorm, has_pos


def _jax_masked_median(vals: jax.Array, mask: jax.Array) -> jax.Array:
    """Exact static-shape median over `mask` with finite sentinel (safe for `jax.grad`)."""
    n_u = jnp.sum(mask.astype(jnp.int32))
    finite_max = jax.lax.stop_gradient(jnp.max(jnp.where(mask, vals, 0.0))) + 1000.0
    padded = jnp.where(mask, vals, finite_max)
    s_vals = jnp.sort(padded)
    j_bins = vals.shape[0]
    i_lo = jnp.clip((n_u - 1) // 2, 0, j_bins - 1)
    i_hi = jnp.clip(n_u // 2, 0, j_bins - 1)
    med = 0.5 * (s_vals[i_lo] + s_vals[i_hi])
    return jnp.where((n_u > 0) & jnp.isfinite(med) & (med > 0.0), med, 1.0)


def _jax_oof_r_base_from_tr_folds(
    F_tr_folds: jax.Array,
    A_tr_folds: jax.Array,
    used_mask: jax.Array,
    centres: jax.Array,
    *,
    leave_one_out: bool,
) -> tuple[jax.Array, jax.Array]:
    """Compute strictly OOF median-normalized `R_base(m)` in static-shape JAX (`#250` Q3)."""
    F_pos = jnp.maximum(F_tr_folds, 0.0)
    A_pos = jnp.maximum(A_tr_folds, 0.0)
    F_tot = F_pos.sum(axis=0)
    A_tot = A_pos.sum(axis=0)
    if not leave_one_out:
        r_raw, has_pos = _jax_log_linear_ratio(F_tot, A_tot, used_mask, centres)
        med = _jax_masked_median(r_raw, used_mask)
        return jnp.where(used_mask, r_raw / med, 1.0), has_pos

    n_f = F_pos.shape[0]
    r_num = jnp.zeros_like(centres)
    all_pos = jnp.asarray(True, dtype=bool)
    for f_i in range(n_f):
        F_oof = jnp.maximum(F_tot - F_pos[f_i], 0.0)
        A_oof = jnp.maximum(A_tot - A_pos[f_i], 0.0)
        r_f, ok_f = _jax_log_linear_ratio(F_oof, A_oof, used_mask, centres)
        med_f = _jax_masked_median(r_f, used_mask)
        r_fn = jnp.where(used_mask, r_f / med_f, 1.0)
        r_num = r_num + F_pos[f_i] * r_fn
        all_pos = all_pos & ok_f
    R_raw = jnp.where(used_mask & (F_tot > 0.0), r_num / jnp.where(F_tot > 0.0, F_tot, 1.0), 1.0)
    med_all = _jax_masked_median(R_raw, used_mask)
    return jnp.where(used_mask, R_raw / med_all, 1.0), all_pos


def _cat_inputs_from_thresholds(
    grid_cat: dict[str, Any],
    sp_val: int | None,
    t_arr: jax.Array,
    tau: float | jax.Array,
    hard: bool,
    *,
    sample_proc_stat: np.ndarray | tuple[int, ...],
    sample_xsec: np.ndarray | jax.Array,
    enabled_nuisances: Sequence[str],
    req_jet_vars: Sequence[str],
    need_pu: bool,
    need_theory: bool,
    no_mc_stats: bool = False,
    tfmc_order: int = tpl.TFMC_ORDER,
    cat_name: str = "cat",
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    qcd_nc_override: jax.Array | None = None,
    oof_leave_one_out: bool = True,
) -> tuple[stats.ModelSpec, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Evaluate differentiable (or hard) `(ModelSpec, inp_data, inp_mc, aux_cat)` from 1D score grid."""
    qcd_nc_mode = tpl.validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    s_center = jnp.asarray(grid_cat["s_center"], dtype=jnp.float64)  # [G]
    k_sr = int(t_arr.shape[0])
    n_reg = k_sr + 1
    j_bins = tpl.N_MASS_BINS
    enabled = set(enabled_nuisances)
    tau_j = jnp.asarray(tau, dtype=jnp.float64)
    tau_sharp = jnp.minimum(tau_j, 0.02)
    proc_stat_np = np.asarray(sample_proc_stat, dtype=np.int8)

    def _split_arr(name: str) -> jax.Array:
        arr = grid_cat[name] if sp_val is None else grid_cat[name][sp_val]
        return jnp.asarray(arr, dtype=jnp.float64)

    def _fail_arr(base: str) -> jax.Array:
        key = base if (sp_val is None or f"{base}_{sp_val}" not in grid_cat) else f"{base}_{sp_val}"
        return jnp.asarray(grid_cat[key], dtype=jnp.float64)

    hi_bounds = jnp.concatenate([jnp.asarray([jnp.inf], dtype=jnp.float64), t_arr[:-1]])
    in_sr_hard = (s_center[:, None] >= t_arr[None, :]) & (s_center[:, None] < hi_bounds[None, :])
    a_sr_hard = in_sr_hard.astype(jnp.float64)
    a_0_hard = jnp.maximum(1.0 - jnp.sum(a_sr_hard, axis=1), 0.0)
    a_pass_hard = jnp.concatenate([a_0_hard[:, None], a_sr_hard], axis=1)

    c_ge_sharp = jax.nn.sigmoid((s_center[:, None] - t_arr[None, :]) / tau_sharp)
    if k_sr == 1:
        a_sr_sharp = c_ge_sharp
    else:
        a_sr_sharp = jnp.concatenate(
            [c_ge_sharp[:, :1], jnp.maximum(c_ge_sharp[:, 1:] - c_ge_sharp[:, :-1], 0.0)], axis=1
        )
    a_0_sharp = jnp.maximum(1.0 - jnp.sum(a_sr_sharp, axis=1), 0.0)
    a_pass_sharp = jnp.concatenate([a_0_sharp[:, None], a_sr_sharp], axis=1)

    if hard:
        # Exact indicator on grid bin centers (for validation / parity check)
        a_sr = a_sr_hard
        a_0 = a_0_hard
    else:
        c_ge = jax.nn.sigmoid((s_center[:, None] - t_arr[None, :]) / tau_j)
        if k_sr == 1:
            a_sr = c_ge
        else:
            a_sr = jnp.concatenate([c_ge[:, :1], jnp.maximum(c_ge[:, 1:] - c_ge[:, :-1], 0.0)], axis=1)
        a_0 = jnp.maximum(1.0 - jnp.sum(a_sr, axis=1), 0.0)

    a_pass = jnp.concatenate([a_0[:, None], a_sr], axis=1)  # [G, K+1]

    T_grid = _split_arr("T")
    S2_grid = _split_arr("S2")
    T_pass = jnp.einsum("gr,gpj->rpj", a_pass, T_grid).transpose(1, 0, 2)  # [5, K+1, J]
    S2_pass = jnp.einsum("gr,gpj->rpj", a_pass ** 2, S2_grid).transpose(1, 0, 2)

    T_fail = _fail_arr("T_fail")
    S2_fail = _fail_arr("S2_fail")
    T = jnp.concatenate([T_fail[:, None, :], T_pass[:, 1:, :]], axis=1)
    S2 = jnp.concatenate([S2_fail[:, None, :], S2_pass[:, 1:, :]], axis=1)
    T = jnp.maximum(T, 0.0)
    S2 = jnp.maximum(S2, 0.0)

    # Data Pass_sb + Fail_near
    dT_sb_g = _split_arr("data_T_sb")
    dS2_sb_g = _split_arr("data_S2_sb")
    sb_mask_j = jnp.asarray(tpl.SIDEBAND_MASK, dtype=bool)
    dT_pass = jnp.einsum("gk,gj->kj", a_sr, dT_sb_g) * sb_mask_j[None, :]
    dS2_pass = jnp.einsum("gk,gj->kj", a_sr ** 2, dS2_sb_g) * sb_mask_j[None, :]
    dT_fn = _fail_arr("data_fail_near_T")
    dS2_fn = _fail_arr("data_fail_near_S2")
    data_T = jnp.concatenate([dT_fn[None, :], dT_pass], axis=0)
    data_S2 = jnp.concatenate([dS2_fn[None, :], dS2_pass], axis=0)

    ewk_fail = T[tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)
    f_near_data = jax.lax.stop_gradient(jnp.maximum(data_T[0] - ewk_fail, 0.0))
    used_mc = jax.lax.stop_gradient(T[tpl.STAT_QCD, 0]) > 0.0
    used = jnp.where(jnp.any(used_mc), (f_near_data > 0.0) & used_mc, f_near_data > 0.0)

    # VV smoothing (factor 2)
    VV_T_g = _split_arr("VV_T")
    VV_S2_g = _split_arr("VV_S2")
    d_l = float(np.log(tpl.SMOOTH_VV_FACTOR))
    t_lo_l = t_arr - d_l
    if hard:
        hi_l = jnp.concatenate([jnp.asarray([jnp.inf], dtype=jnp.float64), t_arr[:-1] + d_l])
        box_l = ((s_center[:, None] >= t_lo_l[None, :]) & (s_center[:, None] < hi_l[None, :])).astype(jnp.float64)
    else:
        g_lo = jax.nn.sigmoid((s_center[:, None] - t_lo_l[None, :]) / tau_j)
        if k_sr == 1:
            box_l = g_lo
        else:
            g_hi = 1.0 - jax.nn.sigmoid((s_center[:, None] - (t_arr[:-1] + d_l)[None, :]) / tau_j)
            box_l = g_lo * jnp.concatenate([jnp.ones((len(s_center), 1), dtype=jnp.float64), g_hi], axis=1)
    loose_w = box_l * (a_0[:, None] + a_sr)
    TL = jnp.einsum("gk,gj->kj", loose_w, VV_T_g)
    S2L = jnp.einsum("gk,gj->kj", loose_w ** 2, VV_S2_g)

    tot_vv = jnp.where(used[None, :], T[tpl.STAT_VV, 1:], 0.0).sum(axis=1)
    tot_vv_w2 = jnp.where(used[None, :], S2[tpl.STAT_VV, 1:], 0.0).sum(axis=1)
    TL_pos = jnp.maximum(TL, 0.0)
    ltot_vv = jnp.where(used[None, :], TL_pos, 0.0).sum(axis=1)
    smooth_ok = (tot_vv > 0.0) & (ltot_vv > 0.0)
    scale_vv = (tot_vv / jnp.where(smooth_ok, ltot_vv, 1.0))[:, None]
    filled_vv = used[None, :] & (TL_pos > 0.0)
    val_vv = jnp.where(filled_vv, scale_vv * TL_pos, 0.0)
    var_vv = jnp.where(filled_vv, (scale_vv ** 2) * jnp.maximum(S2L, 0.0), 0.0)
    T = T.at[tpl.STAT_VV, 1:].set(jnp.where(smooth_ok[:, None], val_vv, T[tpl.STAT_VV, 1:]))
    S2 = S2.at[tpl.STAT_VV, 1:].set(jnp.where(smooth_ok[:, None], var_vv, S2[tpl.STAT_VV, 1:]))

    if no_mc_stats:
        S2 = S2.at[: tpl.STAT_QCD].set(0.0)

    # Mass-binned kappas
    lnn_names: list[str] = []
    kup_list: list[jax.Array] = []
    kdn_list: list[jax.Array] = []
    one = jnp.ones((5, n_reg, j_bins), dtype=jnp.float64)
    active = (T > 0.0) & used[None, None, :]
    active = active.at[:, 0, :].set(False)
    active = active.at[tpl.STAT_QCD, :, :].set(False)

    if "lumi" in enabled:
        ku = jnp.where(active, 1.0 + tpl.LUMI_UNC, 1.0)
        lnn_names.append("lumi")
        kup_list.append(ku)
        kdn_list.append(1.0 / ku)

    if "trigger" in enabled:
        ku = jnp.where(active, 1.0 + tpl.TRIGGER_UNC, 1.0)
        lnn_names.append("trigger")
        kup_list.append(ku)
        kdn_list.append(1.0 / ku)

    if "xsec" in enabled:
        Ts_grid = _split_arr("Ts")
        Ts_sr = jnp.maximum(jnp.einsum("gk,gsj->skj", a_sr, Ts_grid), 0.0)  # [S, K, J]
        xsec_arr = jnp.asarray(sample_xsec, dtype=jnp.float64)
        proc_names_xsec = {tpl.STAT_TOP: "bkg_top", tpl.STAT_VV: "bkg_vv", tpl.STAT_VJETS: "bkg_vjets"}
        for p in (tpl.STAT_TOP, tpl.STAT_VV, tpl.STAT_VJETS):
            pmask = jnp.asarray(proc_stat_np == p, dtype=bool)
            ys = jnp.where(pmask[:, None, None], Ts_sr, 0.0)
            if p == tpl.STAT_VV:
                ys = jnp.where(used[None, None, :], ys, 0.0).sum(axis=2, keepdims=True) * jnp.ones((1, 1, j_bins))
            tot_p = ys.sum(axis=0)
            frac = (ys * xsec_arr[:, None, None]).sum(axis=0) / jnp.where(tot_p > 0.0, tot_p, 1.0)
            frac = jnp.where(tot_p > 0.0, frac, 0.0)
            ku = one.at[p, 1:].set(jnp.where(active[p, 1:], 1.0 + frac, 1.0))
            lnn_names.append(f"xsec_{proc_names_xsec[p]}")
            kup_list.append(ku)
            kdn_list.append(1.0 / ku)

    if "mcnorm" in enabled:
        err_vv = jnp.where(smooth_ok, stats.sqrt_variance(tot_vv_w2) / jnp.where(smooth_ok, tot_vv, 1.0), 0.0)
        for k_i in range(k_sr):
            ku = one.at[tpl.STAT_VV, k_i + 1].set(jnp.where(active[tpl.STAT_VV, k_i + 1], 1.0 + err_vv[k_i], 1.0))
            lnn_names.append(f"mcnorm_sr{k_i + 1}_bkg_vv")
            kup_list.append(ku)
            kdn_list.append(1.0 / ku)

    # Mass-binned ratio helper (mass_bin -> mass_range -> inclusive over Pass window)
    win_idx = jnp.asarray(tpl.WINDOW_BINS, dtype=jnp.int32)
    nom_bin = T_pass[:4, 1:, :]  # [4, K, J]
    nom2_bin = S2_pass[:4, 1:, :]
    nom_mr = nom_bin.sum(axis=2, keepdims=True)  # [4, K, 1]
    nom2_mr = nom2_bin.sum(axis=2, keepdims=True)
    nom_inc = T_pass[:4][:, :, win_idx].sum(axis=(1, 2))[:, None, None]  # [4, 1, 1]
    nom2_inc = S2_pass[:4][:, :, win_idx].sum(axis=(1, 2))[:, None, None]

    def _mass_binned_ratios(var_pass: jax.Array, var2_pass: jax.Array) -> jax.Array:
        """Reduce `[4, K+1, M, J]` varied sums into `[4, K, J, M]` ratios with 3-level fallback."""
        vb = var_pass[:, 1:, :, :].transpose(0, 1, 3, 2)  # [4, K, J, M]
        vb2 = var2_pass[:, 1:, :, :].transpose(0, 1, 3, 2)
        vmr = vb.sum(axis=2, keepdims=True)  # [4, K, 1, M]
        vmr2 = vb2.sum(axis=2, keepdims=True)
        vinc = var_pass[:, :, :, win_idx].sum(axis=(1, 3))[:, None, None, :]  # [4, 1, 1, M]
        vinc2 = var2_pass[:, :, :, win_idx].sum(axis=(1, 3))[:, None, None, :]

        ok_b = _enough_j(nom_bin, nom2_bin) & jnp.all(_enough_j(vb, vb2), axis=3)
        ok_m = _enough_j(nom_mr, nom2_mr) & jnp.all(_enough_j(vmr, vmr2), axis=3)

        r_b = vb / jnp.where(nom_bin > 0.0, nom_bin, 1.0)[..., None]
        r_m = vmr / jnp.where(nom_mr > 0.0, nom_mr, 1.0)[..., None]
        r_i = vinc / jnp.where(nom_inc > 0.0, nom_inc, 1.0)[..., None]

        r_sel = jnp.where(ok_b[..., None], r_b, jnp.where(ok_m[..., None], r_m, r_i))
        return jnp.where(active[:4, 1:, :, None], r_sel, 1.0)

    def _add_mc_ratio_nuisance(name: str, r_up: jax.Array, r_dn: jax.Array) -> None:
        ku = one.at[:4, 1:].set(r_up)
        kd = one.at[:4, 1:].set(r_dn)
        lnn_names.append(name)
        kup_list.append(ku)
        kdn_list.append(kd)

    if need_pu or need_theory:
        Yr = _split_arr("Y_ratios")  # [G, 5, J, M]
        Y2r = _split_arr("Y2_ratios")
        Yr_reg = jnp.einsum("gr,gpjm->prmj", a_pass, Yr)[:4]  # [4, K+1, M, J]
        Y2r_reg = jnp.einsum("gr,gpjm->prmj", a_pass ** 2, Y2r)[:4]

        if "pileup" in enabled:
            rp = _mass_binned_ratios(Yr_reg[:, :, 0:2, :], Y2r_reg[:, :, 0:2, :])
            _add_mc_ratio_nuisance("pileup", rp[..., 0], rp[..., 1])

        if "theory_pdf" in enabled:
            rp = _mass_binned_ratios(Yr_reg[:, :, PDF0 : PDF0 + N_PDF + N_AS, :], Y2r_reg[:, :, PDF0 : PDF0 + N_PDF + N_AS, :])
            center = rp[..., 0]
            pdf_var = jnp.sum((rp[..., 1:N_PDF] - center[..., None]) ** 2, axis=3)
            as_shift = 0.5 * (rp[..., N_PDF + 1] - rp[..., N_PDF])
            tot_s = stats.sqrt_variance(pdf_var + as_shift ** 2)
            _add_mc_ratio_nuisance("theory_pdf", center + tot_s, center - tot_s)

        s0 = PDF0 + N_PDF + N_AS
        if "theory_scale" in enabled:
            idx_sc = jnp.asarray([s0 + i for i in SCALE_MEMBERS], dtype=jnp.int32)
            rp = _mass_binned_ratios(Yr_reg[:, :, idx_sc, :], Y2r_reg[:, :, idx_sc, :])
            sc_up = rp.max(axis=3)
            sc_dn = rp.min(axis=3)
            proc_tags = {tpl.STAT_SIGNAL: "signal", tpl.STAT_TOP: "bkg_top", tpl.STAT_VV: "bkg_vv", tpl.STAT_VJETS: "bkg_vjets"}
            for p in range(4):
                ku = one.at[p, 1:].set(sc_up[p])
                kd = one.at[p, 1:].set(sc_dn[p])
                lnn_names.append(f"theory_scale_{proc_tags[p]}")
                kup_list.append(ku)
                kdn_list.append(kd)

        ps0 = s0 + N_SCALE
        if "theory_ps_isr" in enabled:
            idx_isr = jnp.asarray([ps0 + 2, ps0 + 0], dtype=jnp.int32)
            rp = _mass_binned_ratios(Yr_reg[:, :, idx_isr, :], Y2r_reg[:, :, idx_isr, :])
            _add_mc_ratio_nuisance("theory_ps_isr", rp[..., 0], rp[..., 1])

        if "theory_ps_fsr" in enabled:
            idx_fsr = jnp.asarray([ps0 + 3, ps0 + 1], dtype=jnp.int32)
            rp = _mass_binned_ratios(Yr_reg[:, :, idx_fsr, :], Y2r_reg[:, :, idx_fsr, :])
            _add_mc_ratio_nuisance("theory_ps_fsr", rp[..., 0], rp[..., 1])

    if req_jet_vars:
        Yj_g = _split_arr("Yjet")  # [V, G, 5, J]
        Y2j_g = _split_arr("Y2jet")
        Yj_reg = jnp.einsum("gr,vgpj->vprj", a_pass, Yj_g)[:, :4]  # [V, 4, K+1, J]
        Y2j_reg = jnp.einsum("gr,vgpj->vprj", a_pass ** 2, Y2j_g)[:, :4]
        for i in range(0, len(req_jet_vars), 2):
            jname = req_jet_vars[i].rsplit("_", 1)[0]
            if jname not in enabled:
                continue
            rp = _mass_binned_ratios(
                jnp.stack([Yj_reg[i], Yj_reg[i + 1]], axis=2),
                jnp.stack([Y2j_reg[i], Y2j_reg[i + 1]], axis=2),
            )
            _add_mc_ratio_nuisance(jname, rp[..., 0], rp[..., 1])

    # Build likelihood specs & OOF-MC baseline * Data-SB residual TF (`#250` Q3)
    edges_j = jnp.asarray(tpl.MASS_EDGES, dtype=jnp.float64)
    centres_j = 0.5 * (edges_j[:-1] + edges_j[1:])
    T_qcd_tr_f = jnp.asarray(grid_cat["T_qcd_tr_folds"], dtype=jnp.float64)  # [K_tr, G, J]
    F_qcd_tr_f = jnp.asarray(grid_cat["F_qcd_tr_folds"], dtype=jnp.float64)  # [K_tr, J]
    A_tr_f = jnp.maximum(jnp.einsum("g,fgj->fj", a_sr.sum(axis=1), T_qcd_tr_f), 0.0)
    R_base_j, r_base_ok = _jax_oof_r_base_from_tr_folds(
        F_qcd_tr_f, A_tr_f, used, centres_j, leave_one_out=oof_leave_one_out
    )
    R_pos = jnp.where(used & (R_base_j > 0.0), R_base_j, 1.0)

    lnn_names_mc = list(lnn_names)
    kup_mc_base = jnp.stack(kup_list, axis=0) if kup_list else jnp.ones((0, 5, n_reg, j_bins), dtype=jnp.float64)
    kdn_mc_base = jnp.stack(kdn_list, axis=0) if kdn_list else jnp.ones((0, 5, n_reg, j_bins), dtype=jnp.float64)

    qcd_nc_ok = jnp.asarray(True, dtype=bool)
    qcd_nc_delta = jnp.zeros(k_sr, dtype=jnp.float64)
    win_mask_j = jnp.asarray(tpl.IN_WINDOW_MASK, dtype=bool)
    if "qcd_nc" in enabled:
        F_nc = jnp.maximum(T_fail[tpl.STAT_QCD], 0.0)
        F2_nc = jnp.maximum(S2_fail[tpl.STAT_QCD], 0.0)
        used_nc = used & (jax.lax.stop_gradient(F_nc) > 0.0)
        fit_mask_nc = used_nc if qcd_nc_mode == "all_bins_mc" else (used_nc & sb_mask_j)
        win_act_nc = used_nc & win_mask_j
        x_norm = (centres_j - 0.5 * (edges_j[0] + edges_j[-1])) / (0.5 * (edges_j[-1] - edges_j[0]))

        def _qcd_nc_from_pass_assign(a_sr_x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            A_sr_x = jnp.maximum(jnp.einsum("gk,gj->kj", a_sr_x, T_grid[:, tpl.STAT_QCD, :]), 0.0)
            A2_sr_x = jnp.maximum(jnp.einsum("gk,gj->kj", a_sr_x ** 2, S2_grid[:, tpl.STAT_QCD, :]), 0.0)
            A_x = A_sr_x.sum(axis=0)
            A2_x = A2_sr_x.sum(axis=0)
            A_nc_f = jnp.maximum(jnp.einsum("g,fgj->fj", a_sr_x.sum(axis=1), T_qcd_tr_f), 0.0)
            R_nc_x, r_nc_ok = _jax_oof_r_base_from_tr_folds(
                F_qcd_tr_f, A_nc_f, used_nc, centres_j, leave_one_out=True
            )
            R_nc_pos = jnp.where(used_nc & (R_nc_x > 0.0), R_nc_x, 1.0)
            F_eff = F_nc * R_nc_pos
            F2_eff = F2_nc * (R_nc_pos ** 2)
            # Probe under stop_gradient so diverged GN or NaN beta from fit_tfmc never runs reverse-mode AD.
            sh_probe, beta_probe = stats.fit_tfmc(
                jax.lax.stop_gradient(A_x),
                jax.lax.stop_gradient(A2_x),
                jax.lax.stop_gradient(F_eff),
                jax.lax.stop_gradient(F2_eff),
                x_norm,
                used_nc,
                int(tfmc_order),
                fit_mask=fit_mask_nc,
            )
            sh_ok = jax.lax.stop_gradient(
                r_nc_ok
                & jnp.all(jnp.isfinite(beta_probe))
                & jnp.all(
                    jnp.where(
                        fit_mask_nc | win_act_nc,
                        jnp.isfinite(sh_probe) & (sh_probe > 0.0),
                        True,
                    )
                )
            )
            sh_res_x = jax.lax.cond(
                sh_ok,
                lambda args: stats.fit_tfmc(
                    args[0], args[1], args[2], args[3], x_norm, used_nc, int(tfmc_order), fit_mask=fit_mask_nc
                )[0],
                lambda args: jnp.ones_like(args[2]),
                (A_x, A2_x, F_eff, F2_eff),
            )
            sh_x = R_nc_pos * sh_res_x
            den_x = jnp.where(fit_mask_nc, F_nc * sh_x, 0.0).sum()
            n0_x = jnp.where(fit_mask_nc[None, :], A_sr_x, 0.0).sum(axis=1) / jnp.where(den_x > 0.0, den_x, 1.0)
            f_sh_win_x = jnp.where(win_act_nc, F_nc * sh_x, 0.0).sum()
            b_pred_x = n0_x * f_sh_win_x
            b_truth_x = jnp.where(win_act_nc[None, :], A_sr_x, 0.0).sum(axis=1)
            s2_truth_x = jnp.where(win_act_nc[None, :], A2_sr_x, 0.0).sum(axis=1)
            b_pred_safe = jnp.where(b_pred_x > 0.0, b_pred_x, 1.0)
            r_nc_x = (b_truth_x - b_pred_x) / b_pred_safe
            s2_pos = s2_truth_x > 0.0
            sqrt_s2 = jnp.where(s2_pos, jnp.sqrt(jnp.where(s2_pos, s2_truth_x, 1.0)), 0.0)
            sigma_mc_x = sqrt_s2 / b_pred_safe
            d_exact_x, d_smooth_x = qcd_nc_excess_exact_and_smooth(r_nc_x, sigma_mc_x)
            ok_x = (
                sh_ok
                & r_nc_ok
                & jnp.isfinite(den_x)
                & (den_x > 0.0)
                & jnp.all(
                    jnp.isfinite(b_pred_x)
                    & (b_pred_x > 0.0)
                    & jnp.isfinite(d_exact_x)
                    & jnp.isfinite(d_smooth_x)
                )
            )
            return jnp.where(ok_x, d_exact_x, 0.0), jnp.where(ok_x, d_smooth_x, 0.0), ok_x

        if qcd_nc_override is not None:
            qcd_nc_delta = jnp.asarray(qcd_nc_override, dtype=jnp.float64)
            qcd_nc_ok = jnp.all(jnp.isfinite(qcd_nc_delta) & (qcd_nc_delta >= 0.0))
        elif hard:
            d_h, _, ok_h = _qcd_nc_from_pass_assign(jax.lax.stop_gradient(a_sr_hard))
            qcd_nc_delta = jax.lax.stop_gradient(d_h)
            qcd_nc_ok = jax.lax.stop_gradient(ok_h)
        else:
            _, d_s, ok_s = _qcd_nc_from_pass_assign(a_sr_sharp)
            d_h, _, ok_h = _qcd_nc_from_pass_assign(jax.lax.stop_gradient(a_sr_hard))
            qcd_nc_delta = d_s + jax.lax.stop_gradient(d_h - d_s)
            qcd_nc_ok = ok_s & ok_h

        for k_i in range(k_sr):
            ku_q = one.at[tpl.STAT_QCD, k_i + 1].set(jnp.where(used & win_mask_j, 1.0 + qcd_nc_delta[k_i], 1.0))
            kd_q = one.at[tpl.STAT_QCD, k_i + 1].set(jnp.where(used & win_mask_j, 1.0 / (1.0 + qcd_nc_delta[k_i]), 1.0))
            lnn_names.append(f"qcd_nc_{cat_name}_sr{k_i + 1}")
            kup_list.append(ku_q)
            kdn_list.append(kd_q)

    sp_data = stats.ModelSpec(n_regions=n_reg, n_bins=j_bins, tfmc_order=int(tfmc_order), lnn_names=tuple(lnn_names), qcd_bounds=True)
    sp_mc = stats.ModelSpec(n_regions=n_reg, n_bins=j_bins, tfmc_order=int(tfmc_order), lnn_names=tuple(lnn_names_mc), qcd_bounds=True)
    kup = jnp.stack(kup_list, axis=0) if kup_list else jnp.ones((0, 5, n_reg, j_bins), dtype=jnp.float64)
    kdn = jnp.stack(kdn_list, axis=0) if kdn_list else jnp.ones((0, 5, n_reg, j_bins), dtype=jnp.float64)

    nuisance_ok = jnp.all(jnp.isfinite(kup) & (kup > 0.0) & jnp.isfinite(kdn) & (kdn > 0.0)) & qcd_nc_ok
    nuis_bad_mask = jnp.any(~jnp.isfinite(kup) | (kup <= 0.0) | ~jnp.isfinite(kdn) | (kdn <= 0.0), axis=(1, 2, 3))
    kup_c, kdn_c = jnp.clip(kup, 0.05, 20.0), jnp.clip(kdn, 0.05, 20.0)
    kup_mc_c, kdn_mc_c = jnp.clip(kup_mc_base, 0.05, 20.0), jnp.clip(kdn_mc_base, 0.05, 20.0)

    inp_data = dict(
        stats.prepare_inputs(
            sp_data,
            T,
            S2,
            kup_c,
            kdn_c,
            edges_j,
            used=used,
            data_qcd_T=data_T,
            data_qcd_S2=data_S2,
            sideband_mask=sb_mask_j,
        )
    )
    inp_mc = dict(stats.prepare_inputs(sp_mc, T, S2, kup_mc_c, kdn_mc_c, edges_j, used=used))

    # Overwrite TF shape/modes/n0 with OOF-MC R_base(m) * residual polynomial (`#250` Q3)
    x_mc = inp_mc["x"]
    F_mc_fit = T[tpl.STAT_QCD, 0]
    F2_mc_fit = S2[tpl.STAT_QCD, 0]
    A_mc_fit = T[tpl.STAT_QCD, 1:].sum(axis=0)
    A2_mc_fit = S2[tpl.STAT_QCD, 1:].sum(axis=0)
    shape_res_mc, beta_mc, modes_mc = stats.fit_tfmc(
        A_mc_fit,
        A2_mc_fit,
        F_mc_fit * R_pos,
        F2_mc_fit * (R_pos ** 2),
        x_mc,
        used,
        int(tfmc_order),
        return_modes=True,
        fit_mask=used,
    )
    shape_mc_full = R_pos * shape_res_mc
    norm_mc_full = jnp.where(used, F_mc_fit * shape_mc_full, 0.0).sum()
    n0_mc_full = jnp.where(used[None, :], T[tpl.STAT_QCD, 1:], 0.0).sum(axis=1) / jnp.where(norm_mc_full > 0.0, norm_mc_full, 1.0)
    inp_mc["shape"] = shape_mc_full
    inp_mc["n0"] = n0_mc_full
    inp_mc["tf_modes"] = modes_mc
    inp_mc["tfmc_ok"] = (
        r_base_ok
        & jnp.all(jnp.isfinite(beta_mc))
        & jnp.all(jnp.isfinite(shape_mc_full) & (shape_mc_full > 0.0))
        & jnp.isfinite(norm_mc_full)
        & (norm_mc_full > 0.0)
        & jnp.all(jnp.isfinite(modes_mc))
    )

    ewk_T_d = T[1 : tpl.STAT_QCD].sum(axis=0)
    ewk_S2_d = S2[1 : tpl.STAT_QCD].sum(axis=0)
    F_d_fit = inp_data["F"]
    F2_d_fit = jnp.maximum(data_S2[0], 0.0) + ewk_S2_d[0]
    sb_act = used & sb_mask_j
    A_sr_d = jnp.where(sb_act[None, :], jnp.maximum(data_T[1:] - ewk_T_d[1:], 0.0), 0.0)
    A_d_fit = A_sr_d.sum(axis=0)
    A2_d_fit = jnp.where(sb_act[None, :], jnp.maximum(data_S2[1:], 0.0) + ewk_S2_d[1:], 0.0).sum(axis=0)
    shape_res_d, beta_d, modes_d = stats.fit_tfmc(
        A_d_fit,
        A2_d_fit,
        F_d_fit * R_pos,
        F2_d_fit * (R_pos ** 2),
        x_mc,
        used,
        int(tfmc_order),
        return_modes=True,
        fit_mask=sb_act,
    )
    shape_d_full = R_pos * shape_res_d
    norm_d_full = jnp.where(sb_act, F_d_fit * shape_d_full, 0.0).sum()
    n0_d_full = A_sr_d.sum(axis=1) / jnp.where(norm_d_full > 0.0, norm_d_full, 1.0)
    inp_data["shape"] = shape_d_full
    inp_data["n0"] = n0_d_full
    inp_data["tf_modes"] = modes_d
    inp_data["tfmc_ok"] = (
        r_base_ok
        & jnp.all(jnp.isfinite(beta_d))
        & jnp.all(jnp.isfinite(shape_d_full) & (shape_d_full > 0.0))
        & jnp.isfinite(norm_d_full)
        & (norm_d_full > 0.0)
        & jnp.all(jnp.isfinite(modes_d))
    )

    inp_data["nuisance_inputs_ok"] = nuisance_ok
    inp_data["nuis_bad_mask"] = nuis_bad_mask
    inp_mc["nuisance_inputs_ok"] = jnp.all(
        jnp.isfinite(kup_mc_base) & (kup_mc_base > 0.0) & jnp.isfinite(kdn_mc_base) & (kdn_mc_base > 0.0)
    )

    # Sharp-kernel floor & both-sides sideband-bin occupancy for hard-support barrier (`#250` Q4)
    qpk_g = _split_arr("n_raw_qcd_pk_grid")
    dsb_g = _split_arr("n_raw_data_sb_grid")
    soft_qcd_pk = (a_sr_hard.T @ qpk_g) if hard else (a_sr_sharp.T @ qpk_g)
    soft_data_sb = (a_sr_hard.T @ dsb_g) if hard else (a_sr_sharp.T @ dsb_g)
    if "data_sb_cnt_mbin" in grid_cat:
        dsb_cnt_all = jnp.asarray(grid_cat["data_sb_cnt_mbin"], dtype=jnp.float64)
        sb_idx = jnp.asarray(tpl.SIDEBAND_BINS, dtype=jnp.int32)
        low_idx = jnp.asarray(tpl.LOW_SIDEBAND_BINS, dtype=jnp.int32)
        high_idx = jnp.asarray(tpl.HIGH_SIDEBAND_BINS, dtype=jnp.int32)
        w_assign = a_sr_hard.T if hard else a_sr_sharp.T
        sr_mbin_cnt = w_assign @ dsb_cnt_all[:, sb_idx]
        sr_low_cnt = w_assign @ dsb_cnt_all[:, low_idx]
        sr_high_cnt = w_assign @ dsb_cnt_all[:, high_idx]
        soft_sb_bins = jnp.sum(1.0 - jnp.exp(-2.0 * sr_mbin_cnt), axis=1)
        soft_sb_low_bins = jnp.sum(1.0 - jnp.exp(-2.0 * sr_low_cnt), axis=1)
        soft_sb_high_bins = jnp.sum(1.0 - jnp.exp(-2.0 * sr_high_cnt), axis=1)
    else:
        soft_sb_bins = jnp.full((k_sr,), float(len(tpl.SIDEBAND_BINS)), dtype=jnp.float64)
        soft_sb_low_bins = jnp.full((k_sr,), float(len(tpl.LOW_SIDEBAND_BINS)), dtype=jnp.float64)
        soft_sb_high_bins = jnp.full((k_sr,), float(len(tpl.HIGH_SIDEBAND_BINS)), dtype=jnp.float64)

    win_mask_aux = jnp.asarray(tpl.IN_WINDOW_MASK, dtype=bool)
    sig_win_c = jnp.where(win_mask_aux[None, :], T[tpl.STAT_SIGNAL, 1:, :], 0.0).sum(axis=1)
    ewk_win_c = jnp.where(win_mask_aux[None, None, :], T[tpl.STAT_TOP : tpl.STAT_QCD, 1:, :], 0.0).sum(axis=(0, 2))
    qcd_win_c = inp_data["n0"] * jnp.where(win_mask_aux, inp_data["F"] * inp_data["shape"], 0.0).sum()
    purity = sig_win_c / jnp.sqrt(jnp.maximum(qcd_win_c + ewk_win_c, 1e-6))

    aux = {
        "T": T,
        "S2": S2,
        "data_T": data_T,
        "data_S2": data_S2,
        "used": used,
        "R_base": R_pos,
        "sp_mc": sp_mc,
        "purity": purity,
        "soft_qcd_pk": soft_qcd_pk,
        "soft_data_sb": soft_data_sb,
        "soft_sb_bins": soft_sb_bins,
        "soft_sb_low_bins": soft_sb_low_bins,
        "soft_sb_high_bins": soft_sb_high_bins,
        "qcd_nc_delta": qcd_nc_delta,
        "qcd_nc_ok": qcd_nc_ok,
    }
    return sp_data, inp_data, inp_mc, aux


def _get_compiled_init_arrays_fn(
    *,
    k_sr: int,
    sample_proc_stat_t: tuple[int, ...],
    enabled_nuisances_t: tuple[str, ...],
    req_jet_vars_t: tuple[str, ...],
    need_pu: bool,
    need_theory: bool,
    qcd_nc_mode: str,
):
    """Compile and cache hard-threshold template + OOF R_base extraction used for init TF F-test."""
    key = (
        int(k_sr),
        sample_proc_stat_t,
        enabled_nuisances_t,
        req_jet_vars_t,
        bool(need_pu),
        bool(need_theory),
        str(qcd_nc_mode),
    )
    fn = _DIFFOPT_INIT_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    @jax.jit
    def _run(dyn_grid_cat, sample_xsec_j, t0_j):
        _, _, _, aux_f = _cat_inputs_from_thresholds(
            dyn_grid_cat,
            None,
            t0_j,
            0.03,
            True,
            sample_proc_stat=sample_proc_stat_t,
            sample_xsec=sample_xsec_j,
            enabled_nuisances=enabled_nuisances_t,
            req_jet_vars=req_jet_vars_t,
            need_pu=bool(need_pu),
            need_theory=bool(need_theory),
            tfmc_order=tpl.TFMC_ORDER,
            cat_name="init",
            qcd_nc_tf_fit_mode=qcd_nc_mode,
            oof_leave_one_out=False,
        )
        return aux_f["T"], aux_f["S2"], aux_f["data_T"], aux_f["data_S2"], aux_f["used"], aux_f["R_base"]

    _DIFFOPT_INIT_JIT_CACHE[key] = _run
    return _run


def _get_compiled_diffopt_fns(static_key: tuple[Any, ...]):
    """Module-level cached compiler for DiffOpt step, tr_qcd_nc, and va evaluation."""
    cached = _DIFFOPT_JIT_CACHE.get(static_key)
    if cached is not None:
        return cached

    (
        cats_t,
        k_t,
        sample_proc_stat_t,
        enabled_t,
        req_jet_t,
        need_pu,
        need_theory,
        tfmc_orders_t,
        qcd_nc_mode,
        has_sb_cnt_t,
    ) = static_key
    del k_t, has_sb_cnt_t
    n_cats = len(cats_t)
    lnames_by_cat: dict[str, tuple[str, ...]] = {}

    def _evaluate_joint_dyn(
        params_dict: dict[str, tuple[jax.Array, jax.Array]],
        dyn_grid_split: dict[str, dict[str, jax.Array]],
        sample_xsec_j: jax.Array,
        tau_a: float | jax.Array,
        hard: bool,
        paired: bool,
        oof_leave_one_out: bool,
        qcd_nc_overrides: dict[str, jax.Array] | None,
        hparams_dyn: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ):
        lambda_spur_j, lambda_floor_j, min_qpk_j, min_dsb_j, req_sb_bins_arr, t1_max_arr = hparams_dyn
        specs_d, inps_d, auxs_c = [], [], {}
        qcd_nc_deltas = {}
        purity_by_cat = {}
        for idx_c, cat in enumerate(cats_t):
            bk, dr = params_dict[cat]
            t_arr = thresholds_from_params(bk, dr)
            q_ovr = None if qcd_nc_overrides is None else qcd_nc_overrides[cat]
            sp_d, inp_d, inp_mc, aux_c = _cat_inputs_from_thresholds(
                dyn_grid_split[cat],
                None,
                t_arr,
                tau_a,
                hard,
                sample_proc_stat=sample_proc_stat_t,
                sample_xsec=sample_xsec_j,
                enabled_nuisances=enabled_t,
                req_jet_vars=req_jet_t,
                need_pu=bool(need_pu),
                need_theory=bool(need_theory),
                tfmc_order=int(tfmc_orders_t[idx_c]),
                cat_name=cat,
                qcd_nc_tf_fit_mode=qcd_nc_mode,
                qcd_nc_override=q_ovr,
                oof_leave_one_out=oof_leave_one_out,
            )
            lnames_by_cat[cat] = tuple(sp_d.lnn_names)
            specs_d.append(sp_d)
            inps_d.append(inp_d)
            auxs_c[cat] = (aux_c, inp_mc, t_arr)
            qcd_nc_deltas[cat] = aux_c["qcd_nc_delta"]
            purity_by_cat[cat] = aux_c["purity"]

        jspec = joint_stats.build_joint_spec(cats_t, tuple(specs_d))
        inps_fixed = tuple(jax.tree_util.tree_map(jax.lax.stop_gradient, inp) for inp in inps_d)
        z_joint, z_ok = joint_significance_with_qcd_lnn(jspec, tuple(inps_d), inps_fixed)

        loss = -z_joint
        all_ok = z_ok
        spur_by_cat = {}
        spur_mu_by_cat = {}
        spur_ok_by_cat = {}
        spur_at_bound_by_cat = {}
        spur_null_ok_by_cat = {}
        spur_free_ok_by_cat = {}
        spur_order_ok_by_cat = {}
        spur_paired_ok_by_cat = {}
        spur_alpha_by_cat = {}
        spur_sigma_mu0_by_cat = {}
        spur_struct_lb_by_cat = {}
        spur_at_struct_bnd_by_cat = {}
        spur_n_fixed_unid_by_cat = {}
        nuis_ok_by_cat = {}
        nuis_bad_by_cat = {}
        mc_tfmc_ok_by_cat = {}
        mc_qcd_ok_by_cat = {}
        data_tfmc_ok_by_cat = {}
        for idx_c, (cat, inp_d) in enumerate(zip(cats_t, inps_d)):
            all_ok = all_ok & inp_d["nuisance_inputs_ok"]
            nuis_ok_by_cat[cat] = inp_d["nuisance_inputs_ok"]
            nuis_bad_by_cat[cat] = inp_d["nuis_bad_mask"]
            data_tfmc_ok_by_cat[cat] = inp_d["tfmc_ok"]
            aux_c, inp_mc, t_arr = auxs_c[cat]
            sp_mc = aux_c["sp_mc"]
            fixed_mc = jax.tree_util.tree_map(jax.lax.stop_gradient, inp_mc)
            T_c = aux_c["T"]
            S2_c = aux_c["S2"]
            truth = T_c[1 : stats.QCD].sum(axis=0) + T_c[stats.QCD]
            sig_truth = stats.sqrt_variance(S2_c[stats.QCD]).at[0].set(0.0)
            (
                zs, mu_s, ok_s, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_used, sigma_mu0,
                struct_mu_lb, at_struct_bnd, n_fixed_unid,
            ) = evaluate_spurious_signal_wide(
                sp_mc,
                inp_mc,
                fixed_mc,
                truth,
                jax.lax.stop_gradient(truth),
                jax.lax.stop_gradient(sig_truth),
                paired=paired,
                return_structural_diagnostics=True,
            )
            loss = loss + lambda_spur_j * (zs ** 2)
            all_ok = all_ok & ok_s
            spur_by_cat[cat] = zs
            spur_mu_by_cat[cat] = mu_s
            spur_ok_by_cat[cat] = ok_s
            spur_at_bound_by_cat[cat] = at_bnd
            spur_null_ok_by_cat[cat] = null_ok
            spur_free_ok_by_cat[cat] = free_ok
            spur_order_ok_by_cat[cat] = ord_ok
            spur_paired_ok_by_cat[cat] = pair_ok
            spur_alpha_by_cat[cat] = alpha_used
            spur_sigma_mu0_by_cat[cat] = sigma_mu0
            spur_struct_lb_by_cat[cat] = struct_mu_lb
            spur_at_struct_bnd_by_cat[cat] = at_struct_bnd
            spur_n_fixed_unid_by_cat[cat] = n_fixed_unid
            mc_tfmc_ok_by_cat[cat] = inp_mc["tfmc_ok"]
            mc_qcd_ok_by_cat[cat] = inp_mc["qcd_regions_ok"]

            # Sharp-kernel floor + both-sides SB-bin support + exact-quantile barrier (`#250` Q4)
            q_short = jax.nn.softplus(min_qpk_j + 0.5 - aux_c["soft_qcd_pk"])
            d_short = jax.nn.softplus(min_dsb_j + 0.5 - aux_c["soft_data_sb"])
            sb_short = jax.nn.softplus(0.85 * req_sb_bins_arr[idx_c] - aux_c["soft_sb_bins"])
            low_short = jax.nn.softplus(0.85 * float(tpl.BOTH_SIDES_MIN_LOW_BINS) - aux_c["soft_sb_low_bins"])
            high_short = jax.nn.softplus(0.85 * float(tpl.BOTH_SIDES_MIN_HIGH_BINS) - aux_c["soft_sb_high_bins"])
            loss = loss + lambda_floor_j * (
                jnp.mean(q_short ** 2)
                + jnp.mean(d_short ** 2)
                + jnp.mean(sb_short ** 2)
                + jnp.mean(low_short ** 2)
                + jnp.mean(high_short ** 2)
            )
            t1_m = t1_max_arr[idx_c]
            has_t1 = jnp.isfinite(t1_m)
            t0_viol = jax.nn.softplus(20.0 * (t_arr[0] - jnp.where(has_t1, t1_m, 0.0))) / 20.0
            loss = loss + lambda_floor_j * 10.0 * jnp.where(has_t1, t0_viol ** 2, 0.0)

        return loss, {
            "joint_Z": z_joint,
            "fit_ok": all_ok,
            "z_ok": z_ok,
            "qcd_nc_deltas": qcd_nc_deltas,
            "purity_by_cat": purity_by_cat,
            "spur_by_cat": spur_by_cat,
            "spur_mu_by_cat": spur_mu_by_cat,
            "spur_ok_by_cat": spur_ok_by_cat,
            "spur_at_bound_by_cat": spur_at_bound_by_cat,
            "spur_null_ok_by_cat": spur_null_ok_by_cat,
            "spur_free_ok_by_cat": spur_free_ok_by_cat,
            "spur_order_ok_by_cat": spur_order_ok_by_cat,
            "spur_paired_ok_by_cat": spur_paired_ok_by_cat,
            "spur_alpha_by_cat": spur_alpha_by_cat,
            "spur_sigma_mu0_by_cat": spur_sigma_mu0_by_cat,
            "spur_struct_lb_by_cat": spur_struct_lb_by_cat,
            "spur_at_struct_bnd_by_cat": spur_at_struct_bnd_by_cat,
            "spur_n_fixed_unid_by_cat": spur_n_fixed_unid_by_cat,
            "nuis_ok_by_cat": nuis_ok_by_cat,
            "nuis_bad_by_cat": nuis_bad_by_cat,
            "mc_tfmc_ok_by_cat": mc_tfmc_ok_by_cat,
            "mc_qcd_ok_by_cat": mc_qcd_ok_by_cat,
            "data_tfmc_ok_by_cat": data_tfmc_ok_by_cat,
        }

    loss_and_grad_tr = jax.jit(
        lambda p, dyn_tr, xsec_j, tau_a, hp: jax.value_and_grad(
            lambda pp: _evaluate_joint_dyn(pp, dyn_tr, xsec_j, tau_a, False, False, True, None, hp),
            has_aux=True,
        )(p)
    )
    eval_tr_qcd_nc_hard = jax.jit(
        lambda p, dyn_tr, xsec_j: {
            cat: _cat_inputs_from_thresholds(
                dyn_tr[cat],
                None,
                thresholds_from_params(*p[cat]),
                0.03,
                True,
                sample_proc_stat=sample_proc_stat_t,
                sample_xsec=xsec_j,
                enabled_nuisances=enabled_t,
                req_jet_vars=req_jet_t,
                need_pu=bool(need_pu),
                need_theory=bool(need_theory),
                tfmc_order=int(tfmc_orders_t[idx_c]),
                cat_name=cat,
                qcd_nc_tf_fit_mode=qcd_nc_mode,
                oof_leave_one_out=True,
            )[3]["qcd_nc_delta"]
            for idx_c, cat in enumerate(cats_t)
        }
    )
    eval_va_hard = jax.jit(
        lambda p, dyn_va, xsec_j, q_ovr, hp: _evaluate_joint_dyn(p, dyn_va, xsec_j, 0.03, True, True, False, q_ovr, hp)
    )
    del n_cats
    bundle_fns = (loss_and_grad_tr, eval_tr_qcd_nc_hard, eval_va_hard, lnames_by_cat)
    _DIFFOPT_JIT_CACHE[static_key] = bundle_fns
    return bundle_fns


def optimize_1d_diffopt(
    grid: dict[str, Any],
    k_by_cat: dict[str, int],
    *,
    steps: int = 60,
    lr: float = 0.04,
    tau_start: float = 0.35,
    tau_end: float = 0.03,
    eval_every: int = 10,
    lambda_spur: float = 1.0,
    lambda_floor: float = 10.0,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_sb_bins_extra: int = 0,
    enforce_hard_support: bool = True,
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    max_z_spur_threshold: float = 1.0,
) -> dict[str, Any]:
    """Run 4/5 Data-isolated 1D DiffOpt with OOF-MC residual TF (`#250` Q3) & both-sides SB (`#250` Q4)."""
    if not enforce_hard_support:
        raise ValueError("Disabling hard sideband-support is forbidden (`#250` Q4)")
    qcd_nc_mode = tpl.validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    cats = list(grid["categories"].keys())
    sample_proc_stat = np.asarray(grid["sample_proc_stat"], dtype=np.int8)
    sample_xsec = np.array([grid["xsec_by_sample"][s] for s in grid["sample_names"]], dtype=np.float64)
    sample_proc_stat_t = tuple(int(x) for x in sample_proc_stat)
    sample_xsec_j = jnp.asarray(sample_xsec, dtype=jnp.float64)
    enabled_t = tuple(str(x) for x in grid["enabled_nuisances"])
    req_jet_t = tuple(str(x) for x in grid["req_jet_vars"])

    dyn_va_grid = {
        cat: _extract_diffopt_dyn_grid_cat(
            grid["categories"][cat],
            1,
            enabled_nuisances=enabled_t,
            req_jet_vars=req_jet_t,
            need_pu=bool(grid["need_pu"]),
            need_theory=bool(grid["need_theory"]),
        )
        for cat in cats
    }
    dyn_tr_grid = {
        cat: _extract_diffopt_dyn_grid_cat(
            grid["categories"][cat],
            0,
            enabled_nuisances=enabled_t,
            req_jet_vars=req_jet_t,
            need_pu=bool(grid["need_pu"]),
            need_theory=bool(grid["need_theory"]),
        )
        for cat in cats
    }

    init_thresholds: dict[str, list[float]] = {}
    params_init: dict[str, tuple[jax.Array, jax.Array]] = {}
    init_dp_both_sides_by_cat: dict[str, Any] = {}
    for cat in cats:
        t0, dp_info = dp_warmstart_thresholds_1d(
            grid["categories"][cat],
            k_by_cat[cat],
            min_raw_qcd_pk=min_raw_qcd_pk,
            min_raw_data_sb=min_raw_data_sb,
            min_sb_bins_extra=min_sb_bins_extra,
            return_info=True,
        )
        init_thresholds[cat] = t0
        init_dp_both_sides_by_cat[cat] = dp_info
        bk, dr = params_from_thresholds(t0)
        params_init[cat] = (jnp.asarray(bk, dtype=jnp.float64), jnp.asarray(dr, dtype=jnp.float64))

    tfmc_order_diffopt_init: dict[str, int] = {}
    tf_ftest_diffopt_init: dict[str, dict[str, Any]] = {}
    init_post_ftest_both_sides_by_cat: dict[str, Any] = {}
    n_non_test = max(len(grid["non_test_folds"]), 1)
    w_tr_45 = float(len(grid["tr_folds"])) / float(n_non_test)
    w_va_45 = 1.0 / float(n_non_test)
    for cat in cats:
        t0_j = jnp.asarray(init_thresholds[cat], dtype=jnp.float64)
        init_fn = _get_compiled_init_arrays_fn(
            k_sr=k_by_cat[cat],
            sample_proc_stat_t=sample_proc_stat_t,
            enabled_nuisances_t=enabled_t,
            req_jet_vars_t=req_jet_t,
            need_pu=bool(grid["need_pu"]),
            need_theory=bool(grid["need_theory"]),
            qcd_nc_mode=qcd_nc_mode,
        )
        T_tr_j, S2_tr_j, dT_tr_j, dS2_tr_j, _, R_base_tr_j = init_fn(dyn_tr_grid[cat], sample_xsec_j, t0_j)
        T_va_j, S2_va_j, dT_va_j, dS2_va_j, _, _ = init_fn(dyn_va_grid[cat], sample_xsec_j, t0_j)
        T_45 = w_tr_45 * np.asarray(T_tr_j, dtype=np.float64) + w_va_45 * np.asarray(T_va_j, dtype=np.float64)
        S2_45 = (w_tr_45 ** 2) * np.asarray(S2_tr_j, dtype=np.float64) + (w_va_45 ** 2) * np.asarray(S2_va_j, dtype=np.float64)
        dT_45 = w_tr_45 * np.asarray(dT_tr_j, dtype=np.float64) + w_va_45 * np.asarray(dT_va_j, dtype=np.float64)
        dS2_45 = (w_tr_45 ** 2) * np.asarray(dS2_tr_j, dtype=np.float64) + (w_va_45 ** 2) * np.asarray(dS2_va_j, dtype=np.float64)
        F_45, F2_45, A_45, A2_45, used_45, R_pos_init = _compute_init_ftest_arrays(
            T_45,
            S2_45,
            dT_45,
            dS2_45,
            np.asarray(R_base_tr_j, dtype=np.float64),
        )
        ft_res = tpl.select_tf_order_ftest(
            A_45,
            A2_45,
            F_45 * R_pos_init,
            F2_45 * (R_pos_init ** 2),
            edges=tpl.MASS_EDGES,
            fit_mask=tpl.SIDEBAND_MASK,
            used=used_45,
        )
        ord_c = int(ft_res["chosen_order"])
        tfmc_order_diffopt_init[cat] = ord_c
        tf_ftest_diffopt_init[cat] = {k: v for k, v in ft_res.items() if k != "chosen_fit"}
        if "data_sb_scores_by_mbin" in grid["categories"][cat]:
            t0_proj, pinfo = project_ordered_thresholds_to_hard_support(
                init_thresholds[cat],
                grid["categories"][cat]["qcd_pk_scores"],
                grid["categories"][cat]["data_sb_scores"],
                grid["categories"][cat]["data_sb_scores_by_mbin"],
                tfmc_order=ord_c,
                min_raw_qcd_pk=min_raw_qcd_pk,
                min_raw_data_sb=min_raw_data_sb,
                min_sb_bins_extra=min_sb_bins_extra,
                return_info=True,
            )
            init_thresholds[cat] = t0_proj
            init_post_ftest_both_sides_by_cat[cat] = pinfo
            bk_p, dr_p = params_from_thresholds(t0_proj)
            params_init[cat] = (jnp.asarray(bk_p, dtype=jnp.float64), jnp.asarray(dr_p, dtype=jnp.float64))

    req_sb_bins_by_cat: dict[str, int] = {
        c: min(tfmc_order_diffopt_init[c] + 2 + int(min_sb_bins_extra), len(tpl.SIDEBAND_BINS))
        for c in cats
    }
    t1_max_exact: dict[str, float] = {}
    for cat in cats:
        gd_c = grid["categories"][cat]
        q_s = np.asarray(gd_c["qcd_pk_scores"], dtype=np.float64)
        d_s = np.asarray(gd_c["data_sb_scores"], dtype=np.float64)
        bounds = []
        if len(q_s) >= int(min_raw_qcd_pk):
            bounds.append(float(q_s[-int(min_raw_qcd_pk)]) - 1e-6)
        if len(d_s) >= int(min_raw_data_sb):
            bounds.append(float(d_s[-int(min_raw_data_sb)]) - 1e-6)
        if "data_sb_max_by_mbin" in gd_c:
            max_m = np.asarray(gd_c["data_sb_max_by_mbin"], dtype=np.float64)
            sb_vals = sorted((float(max_m[j]) for j in tpl.SIDEBAND_BINS if np.isfinite(max_m[j])), reverse=True)
            req_b = req_sb_bins_by_cat[cat]
            if len(sb_vals) >= req_b:
                bounds.append(float(sb_vals[req_b - 1]) - 1e-6)
            low_vals = sorted((float(max_m[j]) for j in tpl.LOW_SIDEBAND_BINS if np.isfinite(max_m[j])), reverse=True)
            if len(low_vals) >= int(tpl.BOTH_SIDES_MIN_LOW_BINS):
                bounds.append(float(low_vals[int(tpl.BOTH_SIDES_MIN_LOW_BINS) - 1]) - 1e-6)
            high_vals = sorted((float(max_m[j]) for j in tpl.HIGH_SIDEBAND_BINS if np.isfinite(max_m[j])), reverse=True)
            if len(high_vals) >= int(tpl.BOTH_SIDES_MIN_HIGH_BINS):
                bounds.append(float(high_vals[int(tpl.BOTH_SIDES_MIN_HIGH_BINS) - 1]) - 1e-6)
        t1_max_exact[cat] = min(bounds) if bounds else float("inf")

    def _check_params_hard_support(p_dict: dict[str, tuple[jax.Array, jax.Array]]) -> tuple[bool, dict[str, Any]]:
        all_ok = True
        by_cat: dict[str, Any] = {}
        for cat in cats:
            bk, dr = p_dict[cat]
            t_list = _thresholds_from_params_np(bk, dr)
            gd_c = grid["categories"][cat]
            if "data_sb_scores_by_mbin" in gd_c:
                res = evaluate_hard_support_constraint(
                    t_list,
                    gd_c["qcd_pk_scores"],
                    gd_c["data_sb_scores"],
                    gd_c["data_sb_scores_by_mbin"],
                    tfmc_order=tfmc_order_diffopt_init[cat],
                    min_raw_qcd_pk=min_raw_qcd_pk,
                    min_raw_data_sb=min_raw_data_sb,
                    min_sb_bins_extra=min_sb_bins_extra,
                )
            else:
                q_s = np.asarray(gd_c["qcd_pk_scores"], dtype=np.float64)
                d_s = np.asarray(gd_c["data_sb_scores"], dtype=np.float64)
                nq_l, nd_l, fail_l = [], [], []
                for r in range(len(t_list)):
                    hi = float("inf") if r == 0 else t_list[r - 1]
                    nq = int(np.sum((q_s >= t_list[r]) & (q_s < hi)))
                    nd = int(np.sum((d_s >= t_list[r]) & (d_s < hi)))
                    nq_l.append(nq)
                    nd_l.append(nd)
                    if nq < min_raw_qcd_pk or nd < min_raw_data_sb:
                        fail_l.append({"sr": r + 1, "n_raw_qcd_pk": nq, "n_raw_data_sb": nd})
                res = {
                    "ok": len(fail_l) == 0,
                    "both_sides_ok_all": len(fail_l) == 0,
                    "n_raw_qcd_pk": nq_l,
                    "n_raw_data_sb": nd_l,
                    "failing_srs": fail_l,
                }
            all_ok = all_ok and bool(res["ok"])
            by_cat[cat] = res
        return all_ok, by_cat

    static_key = (
        tuple(cats),
        tuple(int(k_by_cat[c]) for c in cats),
        sample_proc_stat_t,
        enabled_t,
        req_jet_t,
        bool(grid["need_pu"]),
        bool(grid["need_theory"]),
        tuple(int(tfmc_order_diffopt_init[c]) for c in cats),
        str(qcd_nc_mode),
        tuple("data_sb_cnt_mbin" in grid["categories"][c] for c in cats),
    )
    loss_and_grad_tr, eval_tr_qcd_nc_hard, eval_va_hard, lnames_by_cat = _get_compiled_diffopt_fns(static_key)
    hparams_dyn = (
        jnp.asarray(float(lambda_spur), dtype=jnp.float64),
        jnp.asarray(float(lambda_floor), dtype=jnp.float64),
        jnp.asarray(float(min_raw_qcd_pk), dtype=jnp.float64),
        jnp.asarray(float(min_raw_data_sb), dtype=jnp.float64),
        jnp.asarray([float(req_sb_bins_by_cat[c]) for c in cats], dtype=jnp.float64),
        jnp.asarray([float(t1_max_exact[c]) for c in cats], dtype=jnp.float64),
    )
    zero_qnc_ovr = {cat: jnp.zeros(k_by_cat[cat], dtype=jnp.float64) for cat in cats}

    opt = optax.adam(float(lr))
    opt_state = opt.init(params_init)
    params = params_init

    history: list[dict[str, Any]] = []
    params_history: list[dict[str, tuple[jax.Array, jax.Array]]] = []
    n_step_projections_total = 0
    n_step_projections_changed_by_both_sides = 0
    step_proj_changed_by_cat = {cat: 0 for cat in cats}

    for it in range(int(steps) + 1):
        frac = min(float(it) / float(max(steps, 1)), 1.0)
        tau_val = float(tau_start * (tau_end / tau_start) ** frac)
        if it % max(int(eval_every), 1) == 0 or it == steps:
            tr_qnc_ovr = eval_tr_qcd_nc_hard(params, dyn_tr_grid, sample_xsec_j)
            vl, vaux = eval_va_hard(params, dyn_va_grid, sample_xsec_j, tr_qnc_ovr, hparams_dyn)
            _, vaux_no_nc = eval_va_hard(params, dyn_va_grid, sample_xsec_j, zero_qnc_ovr, hparams_dyn)
            vl_f = float(vl)
            sup_ok, sup_by_cat = _check_params_hard_support(params)
            spur_diag = _format_spur_diagnostics(
                cats,
                [vaux["spur_by_cat"][c] for c in cats],
                [vaux["spur_mu_by_cat"][c] for c in cats],
                [vaux["spur_ok_by_cat"][c] for c in cats],
                [vaux["spur_at_bound_by_cat"][c] for c in cats],
                [vaux["spur_null_ok_by_cat"][c] for c in cats],
                [vaux["spur_free_ok_by_cat"][c] for c in cats],
                [vaux["spur_order_ok_by_cat"][c] for c in cats],
                [vaux["spur_paired_ok_by_cat"][c] for c in cats],
                [vaux["spur_alpha_by_cat"][c] for c in cats],
                [vaux["spur_sigma_mu0_by_cat"][c] for c in cats],
                [vaux["spur_struct_lb_by_cat"][c] for c in cats],
                [vaux["spur_at_struct_bnd_by_cat"][c] for c in cats],
                [vaux["spur_n_fixed_unid_by_cat"][c] for c in cats],
            )
            any_mu_at_bound = any(bool(d["mu_at_bound"]) for d in spur_diag.values())
            vok = bool(vaux["fit_ok"]) and bool(np.isfinite(vl_f)) and (not any_mu_at_bound)
            spurs = {c: float(spur_diag[c]["Z_spur"]) for c in cats}
            mu_spurs = {c: float(spur_diag[c]["mu_hat"]) for c in cats}
            sigma_mu_spurs = {c: float(spur_diag[c]["sigma_mu"]) for c in cats}
            max_abs_spur = checkpoint_max_abs_z_spur(spurs)
            passes_closure = (
                vok
                and bool(sup_ok)
                and (not any_mu_at_bound)
                and bool(np.isfinite(vl_f))
                and bool(np.isfinite(max_abs_spur))
                and (max_abs_spur < float(max_z_spur_threshold))
            )
            rec = {
                "step": int(it),
                "tau": tau_val,
                "tf_mode": tpl.TF_FORM,
                "va_loss": vl_f,
                "va_Z": float(vaux["joint_Z"]),
                "va_Z_no_qcd_nc": float(vaux_no_nc["joint_Z"]),
                "va_fit_ok": vok,
                "support_constraint_ok": bool(sup_ok),
                "support_constraint": sup_by_cat,
                "tr_qcd_nc_delta": {c: [float(x) for x in np.asarray(tr_qnc_ovr[c])] for c in cats},
                "va_Z_spur": spurs,
                "va_mu_spur": mu_spurs,
                "va_sigma_mu_spur": sigma_mu_spurs,
                "any_mu_at_bound": bool(any_mu_at_bound),
                "spur_diagnostics": spur_diag,
                "max_abs_z_spur": max_abs_spur,
                "passes_closure": bool(passes_closure),
            }
            history.append(rec)
            params_history.append(params)
            print(
                f"  [step {it:03d} tau={tau_val:.3f}] va_Z={rec['va_Z']:.4f} (no_nc={rec['va_Z_no_qcd_nc']:.4f}) "
                f"va_loss={vl_f:.4f} ok={vok} sup={sup_ok} max|Z_spur|={max_abs_spur:.3f} at_bnd={any_mu_at_bound} closure={passes_closure}",
                flush=True,
            )
            if not vok:
                bad_nuis = {
                    c: [lnames_by_cat[c][i] for i, flag in enumerate(np.asarray(vaux["nuis_bad_by_cat"][c])) if bool(flag)]
                    for c in cats
                    if c in lnames_by_cat
                }
                bad_nuis = {c: v for c, v in bad_nuis.items() if v}
                print(
                    f"    diag z_ok={bool(vaux['z_ok'])} "
                    f"data_tf={ {c: bool(vaux['data_tfmc_ok_by_cat'][c]) for c in cats} } "
                    f"nuis={ {c: bool(vaux['nuis_ok_by_cat'][c]) for c in cats} } "
                    f"bad_nuis={bad_nuis} "
                    f"spur_ok={ {c: bool(vaux['spur_ok_by_cat'][c]) for c in cats} } "
                    f"mc_tf={ {c: bool(vaux['mc_tfmc_ok_by_cat'][c]) for c in cats} } "
                    f"mc_qcd={ {c: bool(vaux['mc_qcd_ok_by_cat'][c]) for c in cats} }",
                    flush=True,
                )
        if it == steps:
            break
        (tr_loss, _), grads = loss_and_grad_tr(
            params, dyn_tr_grid, sample_xsec_j, jnp.asarray(tau_val, dtype=jnp.float64), hparams_dyn
        )
        g_fin = all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(grads))
        if not g_fin or not np.isfinite(float(tr_loss)):
            print(f"  [step {it:03d}] stopping early on non-finite gradient/loss", flush=True)
            break
        updates, opt_state = opt.update(grads, opt_state, params)
        cand = optax.apply_updates(params, updates)
        delta_p = jax.tree_util.tree_map(lambda a, b: a - b, cand, params)
        accepted = None
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = cand if alpha == 1.0 else jax.tree_util.tree_map(lambda p0, d: p0 + alpha * d, params, delta_p)
            t_ok, _ = _check_params_hard_support(trial)
            if t_ok:
                accepted = trial
                break
        if accepted is None:
            proj_p: dict[str, tuple[jax.Array, jax.Array]] = {}
            any_step_cat_changed_by_both = False
            n_step_projections_total += 1
            for cat in cats:
                t_c = _thresholds_from_params_np(*cand[cat])
                gd_c = grid["categories"][cat]
                if "data_sb_scores_by_mbin" in gd_c:
                    t_pr, pinfo = project_ordered_thresholds_to_hard_support(
                        t_c,
                        gd_c["qcd_pk_scores"],
                        gd_c["data_sb_scores"],
                        gd_c["data_sb_scores_by_mbin"],
                        tfmc_order=tfmc_order_diffopt_init[cat],
                        min_raw_qcd_pk=min_raw_qcd_pk,
                        min_raw_data_sb=min_raw_data_sb,
                        min_sb_bins_extra=min_sb_bins_extra,
                        return_info=True,
                    )
                    if bool(pinfo["changed_by_both_sides"]):
                        any_step_cat_changed_by_both = True
                        step_proj_changed_by_cat[cat] += 1
                else:
                    t_pr = project_ordered_thresholds_to_floors(
                        t_c,
                        gd_c["qcd_pk_scores"],
                        gd_c["data_sb_scores"],
                        min_raw_qcd_pk=min_raw_qcd_pk,
                        min_raw_data_sb=min_raw_data_sb,
                    )
                bk_pr, dr_pr = params_from_thresholds(t_pr)
                proj_p[cat] = (jnp.asarray(bk_pr, dtype=jnp.float64), jnp.asarray(dr_pr, dtype=jnp.float64))
            if any_step_cat_changed_by_both:
                n_step_projections_changed_by_both_sides += 1
            accepted = proj_p
        params = accepted

    checkpoint_thresholds = [
        {cat: _thresholds_from_params_np(*p_h[cat]) for cat in cats}
        for p_h in params_history
    ]
    ckpt_sel = select_diffopt_checkpoint(history, max_z_spur_threshold=max_z_spur_threshold)
    base_both_sides_stats = {
        "decided_by": tpl.BOTH_SIDES_DECIDED_BY,
        "init_dp_changed_by_both_sides_by_cat": {c: bool(init_dp_both_sides_by_cat[c]["changed_by_both_sides"]) for c in cats},
        "init_dp_n_cats_changed_by_both_sides": int(sum(1 for c in cats if init_dp_both_sides_by_cat[c]["changed_by_both_sides"])),
        "init_post_ftest_changed_by_both_sides_by_cat": {c: bool(v["changed_by_both_sides"]) for c, v in init_post_ftest_both_sides_by_cat.items()},
        "init_post_ftest_n_cats_changed_by_both_sides": int(sum(1 for v in init_post_ftest_both_sides_by_cat.values() if v["changed_by_both_sides"])),
        "n_step_projections_total": int(n_step_projections_total),
        "n_step_projections_changed_by_both_sides": int(n_step_projections_changed_by_both_sides),
        "step_projection_changed_by_both_sides_by_cat": step_proj_changed_by_cat,
    }
    if not ckpt_sel["passed"]:
        print(
            f"  [OQ-10 | {OQ10_DECIDED_BY}] NO checkpoint passed va closure "
            f"(va_fit_ok=True, mu_at_bound=False, and max|Z_spur| < {max_z_spur_threshold}); gate FAILS with no fallback.",
            flush=True,
        )
        return {
            "tf_mode": tpl.TF_FORM,
            "init_thresholds": init_thresholds,
            "projected_thresholds": None,
            "aligned_intervals": None,
            "purity_orders": None,
            "purities_va": None,
            "best_va_checkpoint": None,
            "checkpoint_selection": ckpt_sel,
            "used_nonconverged_spur_fallback": False,
            "post_projection_va": None,
            "both_sides_projection_stats": {
                **base_both_sides_stats,
                "final_projection_changed_by_both_sides_by_cat": {},
                "final_projection_changed_by_both_sides": False,
            },
            "checkpoint_thresholds": checkpoint_thresholds,
            "tfmc_order_diffopt_init": tfmc_order_diffopt_init,
            "tf_ftest_diffopt_init": tf_ftest_diffopt_init,
            "runtime_provenance": tpl.collect_runtime_provenance(),
            "history": history,
        }

    best_params = params_history[int(ckpt_sel["selected_index"])]
    best_va_aux = dict(ckpt_sel["selected_checkpoint"])
    print(
        f"  [OQ-10 | {OQ10_DECIDED_BY}] selected step={best_va_aux['step']} "
        f"va_loss={best_va_aux['va_loss']:.4f} va_Z={best_va_aux['va_Z']:.4f} "
        f"max|Z_spur|={best_va_aux['max_abs_z_spur']:.4f} "
        f"({ckpt_sel['n_checkpoints_passing_closure']}/{ckpt_sel['n_checkpoints_evaluated']} passing)",
        flush=True,
    )

    # Exact discrete floor + both-sides SB-bin support projection on unbinned non_test_folds
    projected_thresholds: dict[str, list[float]] = {}
    final_proj_info_by_cat: dict[str, Any] = {}
    for cat in cats:
        t_opt = _thresholds_from_params_np(*best_params[cat])
        gd_c = grid["categories"][cat]
        if "data_sb_scores_by_mbin" in gd_c:
            t_f, pinfo_f = project_ordered_thresholds_to_hard_support(
                t_opt,
                gd_c["qcd_pk_scores"],
                gd_c["data_sb_scores"],
                gd_c["data_sb_scores_by_mbin"],
                tfmc_order=tfmc_order_diffopt_init[cat],
                min_raw_qcd_pk=min_raw_qcd_pk,
                min_raw_data_sb=min_raw_data_sb,
                min_sb_bins_extra=min_sb_bins_extra,
                return_info=True,
            )
            projected_thresholds[cat] = t_f
            final_proj_info_by_cat[cat] = pinfo_f
        else:
            projected_thresholds[cat] = project_ordered_thresholds_to_floors(
                t_opt,
                gd_c["qcd_pk_scores"],
                gd_c["data_sb_scores"],
                min_raw_qcd_pk=min_raw_qcd_pk,
                min_raw_data_sb=min_raw_data_sb,
            )
            final_proj_info_by_cat[cat] = {"changed_by_both_sides": False, "both_sides_changed_srs": []}

    # Evaluate projected thresholds via cached JIT (computes va closure + purity for alignment)
    proj_params = {
        cat: tuple(jnp.asarray(x, dtype=jnp.float64) for x in params_from_thresholds(projected_thresholds[cat]))
        for cat in cats
    }
    proj_tr_qnc = eval_tr_qcd_nc_hard(proj_params, dyn_tr_grid, sample_xsec_j)
    _, va_proj_aux = eval_va_hard(proj_params, dyn_va_grid, sample_xsec_j, proj_tr_qnc, hparams_dyn)
    _, va_proj_aux_no_nc = eval_va_hard(proj_params, dyn_va_grid, sample_xsec_j, zero_qnc_ovr, hparams_dyn)

    aligned_intervals: dict[str, list[tuple[float, float]]] = {}
    purity_orders: dict[str, list[int]] = {}
    purities_by_cat: dict[str, list[float]] = {}
    for cat in cats:
        intervals = tpl.thresholds_to_intervals(projected_thresholds[cat])
        if len(intervals) <= 1:
            aligned_intervals[cat] = intervals
            purity_orders[cat] = [0]
            purities_by_cat[cat] = [0.0]
            continue
        purity = np.asarray(va_proj_aux["purity_by_cat"][cat], dtype=np.float64)
        order = np.argsort(-purity).tolist()
        aligned_intervals[cat] = [intervals[i] for i in order]
        purity_orders[cat] = order
        purities_by_cat[cat] = [float(purity[i]) for i in order]
    proj_spur_diag = _format_spur_diagnostics(
        cats,
        [va_proj_aux["spur_by_cat"][c] for c in cats],
        [va_proj_aux["spur_mu_by_cat"][c] for c in cats],
        [va_proj_aux["spur_ok_by_cat"][c] for c in cats],
        [va_proj_aux["spur_at_bound_by_cat"][c] for c in cats],
        [va_proj_aux["spur_null_ok_by_cat"][c] for c in cats],
        [va_proj_aux["spur_free_ok_by_cat"][c] for c in cats],
        [va_proj_aux["spur_order_ok_by_cat"][c] for c in cats],
        [va_proj_aux["spur_paired_ok_by_cat"][c] for c in cats],
        [va_proj_aux["spur_alpha_by_cat"][c] for c in cats],
        [va_proj_aux["spur_sigma_mu0_by_cat"][c] for c in cats],
        [va_proj_aux["spur_struct_lb_by_cat"][c] for c in cats],
        [va_proj_aux["spur_at_struct_bnd_by_cat"][c] for c in cats],
        [va_proj_aux["spur_n_fixed_unid_by_cat"][c] for c in cats],
    )
    proj_at_bnd = any(bool(d["mu_at_bound"]) for d in proj_spur_diag.values())

    return {
        "tf_mode": tpl.TF_FORM,
        "init_thresholds": init_thresholds,
        "projected_thresholds": projected_thresholds,
        "aligned_intervals": aligned_intervals,
        "purity_orders": purity_orders,
        "purities_va": purities_by_cat,
        "best_va_checkpoint": best_va_aux,
        "checkpoint_selection": ckpt_sel,
        "used_nonconverged_spur_fallback": False,
        "post_projection_va": {
            "tf_mode": tpl.TF_FORM,
            "va_Z": float(va_proj_aux["joint_Z"]),
            "va_Z_no_qcd_nc": float(va_proj_aux_no_nc["joint_Z"]),
            "va_fit_ok": bool(va_proj_aux["fit_ok"]) and (not proj_at_bnd),
            "va_Z_spur": {c: float(proj_spur_diag[c]["Z_spur"]) for c in cats},
            "va_mu_spur": {c: float(proj_spur_diag[c]["mu_hat"]) for c in cats},
            "va_sigma_mu_spur": {c: float(proj_spur_diag[c]["sigma_mu"]) for c in cats},
            "any_mu_at_bound": bool(proj_at_bnd),
            "spur_diagnostics": proj_spur_diag,
        },
        "both_sides_projection_stats": {
            **base_both_sides_stats,
            "final_projection_changed_by_both_sides_by_cat": {
                c: bool(v["changed_by_both_sides"]) for c, v in final_proj_info_by_cat.items()
            },
            "final_projection_changed_by_both_sides": bool(
                any(v["changed_by_both_sides"] for v in final_proj_info_by_cat.values())
            ),
            "final_projection_changed_srs_by_cat": {
                c: v["both_sides_changed_srs"] for c, v in final_proj_info_by_cat.items()
            },
        },
        "checkpoint_thresholds": checkpoint_thresholds,
        "tfmc_order_diffopt_init": tfmc_order_diffopt_init,
        "tf_ftest_diffopt_init": tf_ftest_diffopt_init,
        "runtime_provenance": tpl.collect_runtime_provenance(),
        "history": history,
    }


def _classify_spur_cat_reason(
    sd: dict[str, Any],
    coupled_wall_cells: Sequence[dict[str, int]],
    *,
    mc_ok: bool = True,
    max_z_spur_threshold: float = 1.0,
) -> str:
    """Classify per-category closure status, distinguishing coupled non-structural walls from converged failures."""
    zf = float(sd.get("Z_spur", float("nan")))
    if bool(sd.get("mu_at_bound", False)):
        return "closure_mu_at_bound"
    if bool(sd.get("closure_ok", False)) and bool(mc_ok) and bool(np.isfinite(zf)):
        return "passed" if abs(zf) < float(max_z_spur_threshold) else "closure_failed"
    if (
        bool(mc_ok)
        and bool(sd.get("null_fit_ok", False))
        and (not bool(sd.get("free_fit_ok", False)) or not bool(sd.get("order_ok", False)) or not bool(sd.get("paired_search_ok", False)))
        and len(coupled_wall_cells) > 0
    ):
        return "closure_not_measurable_coupled_wall"
    return "closure_fit_failed"


def _classify_checkpoint_closure_reason(
    spur_diag: dict[str, dict[str, Any]],
    *,
    va_fit_ok: bool,
    support_ok: bool | None,
    z_ok: bool,
    max_z_spur_threshold: float = 1.0,
) -> tuple[str, dict[str, list[dict[str, int]]]]:
    """Aggregate checkpoint closure reason code (`passed`, `closure_failed`, `closure_not_measurable_coupled_wall`, etc.)."""
    cw_by_cat: dict[str, list[dict[str, int]]] = {
        c: list(d.get("coupled_wall_cells") or [])
        for c, d in spur_diag.items()
        if d.get("coupled_wall_cells")
    }
    if support_ok is False:
        return "support_constraint_violated", cw_by_cat
    cat_reasons = [str(d.get("closure_reason") or "closure_fit_failed") for d in spur_diag.values()]
    failing = [r for r in cat_reasons if r != "passed"]
    if bool(va_fit_ok) and (not failing):
        max_abs_z = checkpoint_max_abs_z_spur({c: float(d.get("Z_spur", float("nan"))) for c, d in spur_diag.items()})
        if np.isfinite(max_abs_z) and max_abs_z < float(max_z_spur_threshold):
            return "passed", cw_by_cat
        return "closure_failed", cw_by_cat
    if "closure_failed" in failing:
        return "closure_failed", cw_by_cat
    if bool(z_ok) and failing and all(r == "closure_not_measurable_coupled_wall" for r in failing):
        return "closure_not_measurable_coupled_wall", cw_by_cat
    if failing and all(r == "closure_mu_at_bound" for r in failing):
        return "closure_mu_at_bound", cw_by_cat
    return "closure_fit_failed", cw_by_cat


def evaluate_stage3_gate(
    best_va_checkpoint: dict[str, Any] | None,
    used_nonconverged_spur_fallback: bool = False,
    *,
    max_z_spur_threshold: float = 1.0,
    history: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate the Stage-3 validation gate: passing OQ-10 checkpoint with `va_fit_ok`, no bound-hit `mu`, and `max|Z_spur| < 1.0`."""
    if best_va_checkpoint is None:
        cw_hist: dict[str, list[dict[str, int]]] = {}
        hist_reasons: list[str] = []
        for rec in history or ():
            r_code = rec.get("closure_reason")
            if r_code is None and isinstance(rec.get("spur_diagnostics"), dict):
                r_code, _ = _classify_checkpoint_closure_reason(
                    rec["spur_diagnostics"],
                    va_fit_ok=bool(rec.get("va_fit_ok", False)),
                    support_ok=rec.get("support_constraint_ok"),
                    z_ok=True,
                    max_z_spur_threshold=max_z_spur_threshold,
                )
            if r_code:
                hist_reasons.append(str(r_code))
            for cat_k, cells_k in (rec.get("coupled_wall_cells") or {}).items():
                if cells_k:
                    cw_hist.setdefault(str(cat_k), list(cells_k))
        sup_reasons = [r for r in hist_reasons if r != "support_constraint_violated"]
        if not hist_reasons:
            fold_reason = "no_checkpoint_passes_closure"
        elif not sup_reasons:
            fold_reason = "support_constraint_violated"
        elif "closure_failed" in sup_reasons:
            fold_reason = "closure_failed"
        elif all(r == "closure_not_measurable_coupled_wall" for r in sup_reasons):
            fold_reason = "closure_not_measurable_coupled_wall"
        elif all(r == "closure_mu_at_bound" for r in sup_reasons):
            fold_reason = "closure_mu_at_bound"
        else:
            fold_reason = "closure_fit_failed"
        return {
            "stage3_gate_passed": False,
            "stage3_gate_reasons": ["no_checkpoint_passes_closure"],
            "closure_reason": fold_reason,
            "coupled_wall_cells": cw_hist,
            "va_fit_ok": False,
            "used_nonconverged_spur_fallback": bool(used_nonconverged_spur_fallback),
            "any_mu_at_bound": False,
            "max_abs_z_spur": float("nan"),
            "max_z_spur_threshold": float(max_z_spur_threshold),
        }
    va_fit_ok = bool(best_va_checkpoint.get("va_fit_ok", False))
    spur_map = best_va_checkpoint.get("va_Z_spur", {}) or {}
    max_abs_z_spur = checkpoint_max_abs_z_spur(spur_map)
    any_mu_at_bound = _record_has_mu_at_bound(best_va_checkpoint)

    reasons: list[str] = []
    if not va_fit_ok:
        reasons.append("va_fit_ok_false")
    if "support_constraint_ok" in best_va_checkpoint and not bool(best_va_checkpoint["support_constraint_ok"]):
        reasons.append("support_constraint_violated")
    if bool(used_nonconverged_spur_fallback):
        reasons.append("used_nonconverged_spur_fallback")
    if any_mu_at_bound:
        reasons.append("spur_mu_at_bound")
    if (not bool(np.isfinite(max_abs_z_spur))) or (max_abs_z_spur >= float(max_z_spur_threshold)):
        reasons.append("max_abs_z_spur_ge_1")
    closure_reason = best_va_checkpoint.get("closure_reason")
    cw_cells_out = dict(best_va_checkpoint.get("coupled_wall_cells") or {})
    if closure_reason is None and isinstance(best_va_checkpoint.get("spur_diagnostics"), dict):
        closure_reason, cw_cells_det = _classify_checkpoint_closure_reason(
            best_va_checkpoint["spur_diagnostics"],
            va_fit_ok=va_fit_ok,
            support_ok=best_va_checkpoint.get("support_constraint_ok"),
            z_ok=True,
            max_z_spur_threshold=max_z_spur_threshold,
        )
        if not cw_cells_out:
            cw_cells_out = cw_cells_det
    if closure_reason is None:
        closure_reason = "passed" if not reasons else "closure_fit_failed"
    out = {
        "stage3_gate_passed": bool(len(reasons) == 0),
        "stage3_gate_reasons": reasons,
        "closure_reason": str(closure_reason),
        "coupled_wall_cells": cw_cells_out,
        "va_fit_ok": va_fit_ok,
        "support_constraint_ok": (
            bool(best_va_checkpoint["support_constraint_ok"]) if "support_constraint_ok" in best_va_checkpoint else None
        ),
        "used_nonconverged_spur_fallback": bool(used_nonconverged_spur_fallback),
        "any_mu_at_bound": bool(any_mu_at_bound),
        "max_abs_z_spur": max_abs_z_spur,
        "max_z_spur_threshold": float(max_z_spur_threshold),
    }
    if best_va_checkpoint.get("spur_diagnostics") is not None:
        out["spur_diagnostics"] = best_va_checkpoint["spur_diagnostics"]
    return out


_SINGLE_CAT_PREP_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})
_SINGLE_CAT_OOF_PREP_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})
_SINGLE_CAT_SPUR_JIT_CACHE: dict[tuple[Any, ...], Any] = tpl.register_local_jax_cache({})


def _get_compiled_single_cat_prep_fn(
    n_regions: int,
    n_bins: int,
    tfmc_order: int,
    n_lnn_pad: int,
    n_lnn_mc: int,
    qcd_bounds: bool = True,
):
    """Compile once per `(n_regions, n_bins, tfmc_order, n_lnn_pad, n_lnn_mc)` using OOF-MC residual TF (`#250` Q3)."""
    cache_key = (int(n_regions), int(n_bins), int(tfmc_order), int(n_lnn_pad), int(n_lnn_mc), bool(qcd_bounds))
    fn = _SINGLE_CAT_PREP_JIT_CACHE.get(cache_key)
    if fn is not None:
        return fn

    sp_d = stats.ModelSpec(
        n_regions=int(n_regions),
        n_bins=int(n_bins),
        tfmc_order=int(tfmc_order),
        lnn_names=tuple(f"_d_{i}" for i in range(int(n_lnn_pad))),
        qcd_bounds=bool(qcd_bounds),
    )
    sp_mc = stats.ModelSpec(
        n_regions=int(n_regions),
        n_bins=int(n_bins),
        tfmc_order=int(tfmc_order),
        lnn_names=tuple(f"_mc_{i}" for i in range(int(n_lnn_mc))),
        qcd_bounds=bool(qcd_bounds),
    )
    pad_cols = max(0, _MAX_TFMC_ORDER_PAD - int(tfmc_order))

    @jax.jit
    def _prep_1cat(edges_j, sb_mask, T, S2, data_T, data_S2, used, kup_pad, kdn_pad, kup_mc, kdn_mc, R_base_j):
        R_pos = jnp.where(used & (R_base_j > 0.0), R_base_j, 1.0)
        inp_d = dict(
            stats.prepare_inputs(
                sp_d,
                T,
                S2,
                kup_pad,
                kdn_pad,
                edges_j,
                used=used,
                data_qcd_T=data_T,
                data_qcd_S2=data_S2,
                sideband_mask=sb_mask,
            )
        )
        inp_mc = dict(stats.prepare_inputs(sp_mc, T, S2, kup_mc, kdn_mc, edges_j, used=used))
        x = inp_mc["x"]
        T_pos = jnp.maximum(T, 0.0)
        S2_pos = jnp.maximum(S2, 0.0)

        # MC residual TF across all `used` bins
        F_mc = T_pos[stats.QCD, 0]
        F2_mc = S2_pos[stats.QCD, 0]
        A_mc = T_pos[stats.QCD, 1:].sum(axis=0)
        A2_mc = S2_pos[stats.QCD, 1:].sum(axis=0)
        shape_res_mc, beta_mc, modes_mc = stats.fit_tfmc(
            A_mc,
            A2_mc,
            F_mc * R_pos,
            F2_mc * (R_pos ** 2),
            x,
            used,
            int(tfmc_order),
            return_modes=True,
            fit_mask=used,
        )
        shape_mc = R_pos * shape_res_mc
        norm_mc = jnp.where(used, F_mc * shape_mc, 0.0).sum()
        qcd_sr_mc = jnp.where(used[None, :], T_pos[stats.QCD, 1:], 0.0).sum(axis=1)
        n0_mc = qcd_sr_mc / jnp.where(norm_mc > 0.0, norm_mc, 1.0)
        inp_mc["shape"] = shape_mc
        inp_mc["n0"] = n0_mc
        inp_mc["tf_modes"] = modes_mc
        inp_mc["tfmc_ok"] = (
            jnp.all(jnp.isfinite(beta_mc))
            & jnp.all(jnp.isfinite(shape_mc) & (shape_mc > 0.0))
            & jnp.isfinite(norm_mc)
            & (norm_mc > 0.0)
            & jnp.all(jnp.isfinite(modes_mc))
        )

        # Data-SB residual TF keeping F_data = inp_d["F"] unmodified
        ewk_T = T_pos[1 : stats.QCD].sum(axis=0)
        ewk_S2 = S2_pos[1 : stats.QCD].sum(axis=0)
        F_d = inp_d["F"]
        F2_d = jnp.maximum(data_S2[0], 0.0) + ewk_S2[0]
        sb = used & sb_mask
        A_sr_d = jnp.where(sb[None, :], jnp.maximum(data_T[1:] - ewk_T[1:], 0.0), 0.0)
        A_d = A_sr_d.sum(axis=0)
        A2_d = jnp.where(sb[None, :], jnp.maximum(data_S2[1:], 0.0) + ewk_S2[1:], 0.0).sum(axis=0)
        shape_res_d, beta_d, modes_d = stats.fit_tfmc(
            A_d,
            A2_d,
            F_d * R_pos,
            F2_d * (R_pos ** 2),
            x,
            used,
            int(tfmc_order),
            return_modes=True,
            fit_mask=sb,
        )
        shape_d = R_pos * shape_res_d
        norm_d = jnp.where(sb, F_d * shape_d, 0.0).sum()
        qcd_sr_d = A_sr_d.sum(axis=1)
        n0_d = qcd_sr_d / jnp.where(norm_d > 0.0, norm_d, 1.0)
        inp_d["shape"] = shape_d
        inp_d["n0"] = n0_d
        inp_d["tf_modes"] = modes_d
        inp_d["tfmc_ok"] = (
            jnp.all(jnp.isfinite(beta_d))
            & jnp.all(jnp.isfinite(shape_d) & (shape_d > 0.0))
            & jnp.isfinite(norm_d)
            & (norm_d > 0.0)
            & jnp.all(jnp.isfinite(modes_d))
        )
        if pad_cols > 0:
            zeros_pad = jnp.zeros((int(n_bins), pad_cols), dtype=modes_d.dtype)
            inp_d["tf_modes"] = jnp.concatenate([modes_d, zeros_pad], axis=1)
        truth = inp_mc["T"][1 : stats.QCD].sum(axis=0) + inp_mc["T"][stats.QCD]
        sig_truth = stats.sqrt_variance(S2_pos[stats.QCD]).at[0].set(0.0)
        return inp_d, inp_mc, truth, sig_truth

    _SINGLE_CAT_PREP_JIT_CACHE[cache_key] = _prep_1cat
    return _prep_1cat


def _get_compiled_single_cat_spur_fn(
    n_regions: int,
    n_bins: int,
    tfmc_order: int,
    n_lnn_mc: int,
    qcd_bounds: bool = True,
):
    """Compile at most 5 1-category spurious-signal JITs (`order 0..4`), shared across categories and checkpoints."""
    cache_key = (int(n_regions), int(n_bins), int(tfmc_order), int(n_lnn_mc), bool(qcd_bounds))
    fn = _SINGLE_CAT_SPUR_JIT_CACHE.get(cache_key)
    if fn is not None:
        return fn

    sp_mc = stats.ModelSpec(
        n_regions=int(n_regions),
        n_bins=int(n_bins),
        tfmc_order=int(tfmc_order),
        lnn_names=tuple(f"_mc_{i}" for i in range(int(n_lnn_mc))),
        qcd_bounds=bool(qcd_bounds),
    )

    @jax.jit
    def _spur_1cat(inp_mc, truth, sig_truth):
        fixed_mc = jax.tree_util.tree_map(jax.lax.stop_gradient, inp_mc)
        (
            zs, mu_s, ok_s, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_used, sigma_mu0,
            struct_mu_lb, at_struct_bnd, n_fixed_unid,
        ) = evaluate_spurious_signal_wide(
            sp_mc,
            inp_mc,
            fixed_mc,
            truth,
            jax.lax.stop_gradient(truth),
            jax.lax.stop_gradient(sig_truth),
            paired=True,
            return_structural_diagnostics=True,
        )
        mc_ok = inp_mc["tfmc_ok"] & inp_mc["qcd_regions_ok"]
        return (
            zs, mu_s, ok_s, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_used, sigma_mu0, mc_ok,
            struct_mu_lb, at_struct_bnd, n_fixed_unid,
        )

    _SINGLE_CAT_SPUR_JIT_CACHE[cache_key] = _spur_1cat
    return _spur_1cat


def evaluate_bundle_va_closure(
    va_bundle: dict[str, Any],
    *,
    max_z_spur_threshold: float = 1.0,
    support_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate exact discrete validation-fold joint Z, wide-box spurious signal, and Stage-3 gate on `va_bundle`."""
    cats = tuple(va_bundle["categories"].keys())
    edges_np = np.asarray(va_bundle["edges"], dtype=np.float64)
    sb_mask_np = np.asarray(tpl.SIDEBAND_MASK, dtype=bool)
    n_bins = int(tpl.N_MASS_BINS)

    nuis_ok_by_cat: dict[str, bool] = {}
    tfmc_order_by_cat: dict[str, int] = {}
    n_regions_list: list[int] = []
    padded_lnn_names_list: list[tuple[str, ...]] = []
    active_lnn_names_list: list[tuple[str, ...]] = []
    actual_orders: list[int] = []

    inps_d_pad: list[dict[str, Any]] = []
    zs_list: list[Any] = []
    mus_list: list[Any] = []
    cl_oks_list: list[Any] = []
    at_bnds_list: list[Any] = []
    null_oks_list: list[Any] = []
    free_oks_list: list[Any] = []
    ord_oks_list: list[Any] = []
    pair_oks_list: list[Any] = []
    alphas_list: list[Any] = []
    sigma_mu0_list: list[Any] = []
    struct_lbs_list: list[Any] = []
    at_struct_bnds_list: list[Any] = []
    n_fixed_unids_list: list[Any] = []
    mc_oks_by_cat: dict[str, bool] = {}
    cw_cells_by_cat: dict[str, list[dict[str, int]]] = {}
    mc_all_ok = True
    any_qcd_nc = False

    for cat in cats:
        c = va_bundle["categories"][cat]
        n_sr = int(c["n_sr"])
        n_reg = n_sr + 1
        n_regions_list.append(n_reg)
        T_np = np.asarray(c["T"], dtype=np.float64)
        S2_np = np.asarray(c["S2"], dtype=np.float64)
        data_T_np = np.asarray(c["data_T"], dtype=np.float64)
        data_S2_np = np.asarray(c["data_S2"], dtype=np.float64)
        used_np = np.asarray(c["qcd_abcd"]["used"], dtype=bool)
        r_raw = c.get("R_base", (c.get("qcd_abcd") or {}).get("R_base"))
        if r_raw is None:
            raise ValueError(f"evaluate_bundle_va_closure: missing required OOF-MC R_base for category {cat!r}")
        R_np = np.asarray(r_raw, dtype=np.float64)
        if R_np.shape != (n_bins,) or np.any(used_np & ((~np.isfinite(R_np)) | (R_np <= 0.0))):
            raise ValueError(f"evaluate_bundle_va_closure: invalid R_base for category {cat!r}")
        R_np = np.where(used_np, R_np, 1.0)

        names_kept = tuple(str(nm) for nm in c["lnn_names"])
        active_lnn_names_list.append(names_kept)
        base_names, pad_lnn = _pad_category_lnn_layout(cat, n_sr, names_kept)
        padded_lnn_names_list.append(pad_lnn)
        if any(nm.startswith("qcd_nc_") for nm in names_kept):
            any_qcd_nc = True

        if names_kept:
            kup_raw = np.asarray(c["kappa_up"], dtype=np.float64)
            kdn_raw = np.asarray(c["kappa_down"], dtype=np.float64)
            nuis_ok = bool(np.all(np.isfinite(kup_raw) & (kup_raw > 0.0) & np.isfinite(kdn_raw) & (kdn_raw > 0.0)))
            kup_raw = np.clip(kup_raw, 0.05, 20.0)
            kdn_raw = np.clip(kdn_raw, 0.05, 20.0)
        else:
            nuis_ok = True
            kup_raw = np.ones((0, 5, n_reg, n_bins), dtype=np.float64)
            kdn_raw = np.ones((0, 5, n_reg, n_bins), dtype=np.float64)
        nuis_ok_by_cat[cat] = nuis_ok

        kup_pad = np.ones((len(pad_lnn), 5, n_reg, n_bins), dtype=np.float64)
        kdn_pad = np.ones((len(pad_lnn), 5, n_reg, n_bins), dtype=np.float64)
        pad_idx = {nm: idx for idx, nm in enumerate(pad_lnn)}
        for src_i, nm in enumerate(names_kept):
            dst_i = pad_idx[nm]
            kup_pad[dst_i] = kup_raw[src_i]
            kdn_pad[dst_i] = kdn_raw[src_i]

        mc_idx = [src_i for src_i, nm in enumerate(names_kept) if not nm.startswith("qcd_nc_")]
        if mc_idx:
            kup_mc = kup_raw[mc_idx]
            kdn_mc = kdn_raw[mc_idx]
        else:
            kup_mc = np.ones((0, 5, n_reg, n_bins), dtype=np.float64)
            kdn_mc = np.ones((0, 5, n_reg, n_bins), dtype=np.float64)

        cat_ord = int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER)))
        tfmc_order_by_cat[cat] = cat_ord
        actual_orders.append(cat_ord)

        prep_fn = _get_compiled_single_cat_prep_fn(n_reg, n_bins, cat_ord, len(pad_lnn), len(base_names), True)
        inp_d, inp_mc, truth, sig_truth = prep_fn(
            edges_np, sb_mask_np, T_np, S2_np, data_T_np, data_S2_np, used_np, kup_pad, kdn_pad, kup_mc, kdn_mc, R_np
        )
        spur_fn = _get_compiled_single_cat_spur_fn(n_reg, n_bins, cat_ord, len(base_names), True)
        (
            zs, mu_s, ok_s, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_used, sigma_mu0, mc_ok,
            struct_mu_lb, at_struct_bnd, n_fixed_unid,
        ) = spur_fn(inp_mc, truth, sig_truth)

        inps_d_pad.append(inp_d)
        zs_list.append(float(zs))
        mus_list.append(float(mu_s))
        cl_oks_list.append(bool(ok_s))
        at_bnds_list.append(bool(at_bnd))
        null_oks_list.append(bool(null_ok))
        free_oks_list.append(bool(free_ok))
        ord_oks_list.append(bool(ord_ok))
        pair_oks_list.append(bool(pair_ok))
        alphas_list.append(float(alpha_used))
        sigma_mu0_list.append(float(sigma_mu0))
        struct_lbs_list.append(float(struct_mu_lb))
        at_struct_bnds_list.append(bool(at_struct_bnd))
        n_fixed_unids_list.append(int(n_fixed_unid))
        mc_oks_by_cat[cat] = bool(mc_ok)
        used_c = np.asarray(inp_mc["used"], dtype=bool)
        ewk_sr_c = np.asarray(inp_mc["T"][1:stats.QCD, 1:], dtype=np.float64).sum(axis=0)
        var_sr_c = (
            np.asarray(inp_mc["mc_variance"][:, 1:], dtype=np.float64).sum(axis=0)
            + np.asarray(sig_truth[1:], dtype=np.float64) ** 2
        )
        t_sig_sr_c = np.asarray(inp_mc["T"][stats.SIGNAL, 1:], dtype=np.float64)
        n0_c = np.asarray(inp_mc["n0"], dtype=np.float64)
        cw_coords = np.argwhere(
            used_c[None, :] & (ewk_sr_c == 0.0) & (var_sr_c == 0.0) & (t_sig_sr_c > 0.0) & (n0_c[:, None] > 0.0)
        )
        cw_cells_by_cat[cat] = [{"sr": int(r + 1), "bin": int(b)} for r, b in cw_coords]
        mc_all_ok = mc_all_ok and bool(ok_s) and bool(mc_ok)

    sig_fn, jspec_pad = _get_compiled_joint_sig_padded_fn(
        cats,
        tuple(n_regions_list),
        n_bins,
        tuple(padded_lnn_names_list),
        True,
        80,
    )
    umask_d = _build_joint_sig_unfixed_mask(jspec_pad, actual_orders, active_lnn_names_list, freeze_qcd_nc=False)
    z_joint, z_ok = sig_fn(tuple(inps_d_pad), umask_d)
    if any_qcd_nc:
        umask_no_nc = _build_joint_sig_unfixed_mask(jspec_pad, actual_orders, active_lnn_names_list, freeze_qcd_nc=True)
        z_joint_no_nc, z_no_nc_ok = sig_fn(tuple(inps_d_pad), umask_no_nc)
        z_ok = z_ok & z_no_nc_ok
    else:
        z_joint_no_nc = z_joint

    jit_all_ok = bool(z_ok) and mc_all_ok

    spur_diag = _format_spur_diagnostics(
        cats,
        zs_list,
        mus_list,
        cl_oks_list,
        at_bnds_list,
        null_oks_list,
        free_oks_list,
        ord_oks_list,
        pair_oks_list,
        alphas_list,
        sigma_mu0_list,
        struct_lbs_list,
        at_struct_bnds_list,
        n_fixed_unids_list,
    )
    for cat in cats:
        spur_diag[cat]["mc_ok"] = bool(mc_oks_by_cat[cat])
        spur_diag[cat]["coupled_wall_cells"] = cw_cells_by_cat[cat]
        spur_diag[cat]["closure_reason"] = _classify_spur_cat_reason(
            spur_diag[cat],
            cw_cells_by_cat[cat],
            mc_ok=mc_oks_by_cat[cat],
            max_z_spur_threshold=max_z_spur_threshold,
        )
    spurs = {cat: float(spur_diag[cat]["Z_spur"]) for cat in cats}
    mu_spur = {cat: float(spur_diag[cat]["mu_hat"]) for cat in cats}
    sigma_mu_spur = {cat: float(spur_diag[cat]["sigma_mu"]) for cat in cats}
    spur_ok_by_cat = {cat: bool(spur_diag[cat]["closure_ok"]) for cat in cats}
    any_mu_at_bound = any(bool(d["mu_at_bound"]) for d in spur_diag.values())

    all_ok = bool(jit_all_ok) and all(nuis_ok_by_cat.values()) and (not any_mu_at_bound)
    va_z_f = float(z_joint)
    va_z_no_nc_f = float(z_joint_no_nc)
    va_fit_ok = bool(all_ok and np.isfinite(va_z_f) and np.isfinite(va_z_no_nc_f) and all(np.isfinite(v) for v in spurs.values()))
    sup_target = va_bundle if support_bundle is None else support_bundle
    sup_val = tpl.validate_template_support(sup_target, raise_on_fail=False) if all("floors" in c for c in sup_target["categories"].values()) else None
    sup_ok_val = None if sup_val is None else bool(sup_val["ok"])
    closure_reason, coupled_wall_cells = _classify_checkpoint_closure_reason(
        spur_diag,
        va_fit_ok=va_fit_ok,
        support_ok=sup_ok_val,
        z_ok=bool(z_ok),
        max_z_spur_threshold=max_z_spur_threshold,
    )
    gate_in: dict[str, Any] = {
        "va_fit_ok": va_fit_ok,
        "va_Z_spur": spurs,
        "any_mu_at_bound": any_mu_at_bound,
        "spur_diagnostics": spur_diag,
        "closure_reason": closure_reason,
        "coupled_wall_cells": coupled_wall_cells,
    }
    if sup_ok_val is not None:
        gate_in["support_constraint_ok"] = sup_ok_val
    gate = evaluate_stage3_gate(
        gate_in,
        False,
        max_z_spur_threshold=max_z_spur_threshold,
    )
    return {
        "tf_mode": tpl.TF_FORM,
        "va_Z": va_z_f,
        "va_Z_no_qcd_nc": va_z_no_nc_f,
        "z_ok": bool(z_ok),
        "va_fit_ok": va_fit_ok,
        "closure_reason": closure_reason,
        "coupled_wall_cells": coupled_wall_cells,
        "va_Z_spur": spurs,
        "va_mu_spur": mu_spur,
        "va_sigma_mu_spur": sigma_mu_spur,
        "spur_ok_by_cat": spur_ok_by_cat,
        "spur_diagnostics": spur_diag,
        "any_mu_at_bound": bool(any_mu_at_bound),
        "nuis_ok_by_cat": nuis_ok_by_cat,
        "tfmc_order_by_cat": tfmc_order_by_cat,
        "qcd_nonclosure_by_cat": {c: va_bundle["categories"][c].get("qcd_nonclosure") for c in cats},
        "support_validation": sup_val,
        "stage3_gate": gate,
    }


def build_oof_qcd_context_from_pass_states(
    pass_states: Sequence[dict[str, Any]],
    folds: Sequence[int],
    *,
    fail_near_min_vsc: float,
) -> list[tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]]:
    """Build fold-matched `(qcd_ts2_by_cat, oof_mc_qcd_by_cat, r_base_by_cat)` from accumulated pass states."""
    if not pass_states:
        return []
    folds_list = [int(f) for f in folds]
    ref_ps = pass_states[0]
    fail_h = tpl._read_fail_hists_for_folds(
        Path(ref_ps["mc_mf"]["fail_hists_by_var"]["nominal"]),
        folds_list,
        ref_ps["active_var"],
        ref_ps["sample_proc_stat"],
        float(ref_ps["expo"]),
        fail_near_min_vsc=float(fail_near_min_vsc),
    )
    d_fail_h = tpl._read_data_fail_hists_for_folds(
        Path(ref_ps["pre_mf"]["fail_hists_npz"]),
        folds_list,
        fail_near_min_vsc=float(fail_near_min_vsc),
    )
    s_proc = ref_ps["sample_proc_stat"]
    q_mask = s_proc == tpl.STAT_QCD
    ewk_mask = (s_proc >= tpl.STAT_TOP) & (s_proc < tpl.STAT_QCD)

    contexts: list[tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]] = []
    for ps in pass_states:
        qmap: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        oof_qmap: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        r_map: dict[str, np.ndarray] = {}
        for cname, ch_ids in ps["cat_map"]:
            ch_arr = np.asarray(ch_ids, dtype=np.int64)
            cd = ps["cat_data"][cname]
            n_reg = int(cd["n_sr"]) + 1
            tq = np.zeros((n_reg, tpl.N_MASS_BINS), dtype=np.float64)
            sq = np.zeros((n_reg, tpl.N_MASS_BINS), dtype=np.float64)
            tq[0] = np.maximum(fail_h["fn_y_samp"][:, ch_arr, :].sum(axis=1)[q_mask].sum(axis=0), 0.0)
            sq[0] = np.maximum(fail_h["fn_v_samp"][:, ch_arr, :].sum(axis=1)[q_mask].sum(axis=0), 0.0)
            tq[1:] = np.maximum(cd["pass_sample_y"][q_mask, 1:].sum(axis=0), 0.0)
            sq[1:] = np.maximum(cd["pass_sample_v"][q_mask, 1:].sum(axis=0), 0.0)
            qmap[cname] = (tq, sq)
            oof_qmap[cname] = (tq[0], tq[1:])
            ewk_fn = np.maximum(fail_h["fn_y_samp"][:, ch_arr, :].sum(axis=1)[ewk_mask].sum(axis=0), 0.0)
            d_fn = d_fail_h["d_fn_raw_ch"][ch_arr].sum(axis=0).astype(np.float64) * (
                float(ps["data_scale_255"]) * float(ps["d_expo"])
            )
            f_near = np.maximum(d_fn - ewk_fn, 0.0)
            used_mask = (f_near > 0.0) & (tq[0] > 0.0) if np.any(tq[0] > 0.0) else (f_near > 0.0)
            fold_f_list = [
                np.maximum(fail_h["fn_y_qcd_by_fold"][fk, ch_arr, :].sum(axis=0), 0.0)
                for fk in range(len(folds_list))
            ]
            fold_a_list = [np.maximum(cd["pass_qcd_by_fold"][fk], 0.0) for fk in range(len(folds_list))]
            r_map[cname] = tpl.build_oof_mc_baseline_shape(
                fold_f_list,
                fold_a_list,
                used_mask,
                edges=tpl.MASS_EDGES,
            )["R_base"]
        contexts.append((qmap, oof_qmap, r_map))
    return contexts


def build_oof_qcd_context_from_pass_state(
    pass_state: dict[str, Any],
    folds: Sequence[int],
    *,
    fail_near_min_vsc: float,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """Single-state wrapper around `build_oof_qcd_context_from_pass_states`."""
    return build_oof_qcd_context_from_pass_states(
        [pass_state],
        folds,
        fail_near_min_vsc=fail_near_min_vsc,
    )[0]


def accumulate_va_tr_nt_pass_states(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    fit_var: str,
    split_mode: str,
    test_fold: int,
    intervals_by_cat: dict[str, list[tuple[float, float]]],
    variance_mode: str,
    enabled_nuisances: Sequence[str],
    allow_dev_pilot: bool,
    xsec_unc_json: str | Path,
    data_tasks_json: str | Path,
    jms_jmr_json: str | Path = tpl.DEFAULT_JMS_JMR_JSON,
    include_non_test_and_test: bool = True,
) -> dict[str, Any]:
    """Accumulate fold-matched `va` (`va_fold`), `tr` (`tr_folds`), and optionally `non_test` / `test` pass states."""
    tf = int(test_fold)
    va_fold = (tf + 1) % 5
    tr_folds = [g for g in range(5) if g not in (tf, va_fold)]
    non_test_folds = [g for g in range(5) if g != tf]
    enabled_list = list(enabled_nuisances)

    va_pass_state = tpl._accumulate_pass_for_thresholds(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_cat=intervals_by_cat,
        folds=[va_fold],
        exposure=5.0,
        data_folds=[va_fold],
        data_exposure=5.0,
        exclude_folds=[tf],
        need_complementary_oof=("qcd_nc" not in enabled_list),
        variance_mode=variance_mode,
        enabled_nuisances=enabled_list,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
        jms_jmr_json=jms_jmr_json,
    )
    tr_pass_state = (
        tpl._accumulate_pass_for_thresholds(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            fit_var=fit_var,
            split_mode=split_mode,
            intervals_by_cat=intervals_by_cat,
            folds=tr_folds,
            exposure=5.0 / float(len(tr_folds)),
            data_folds=tr_folds,
            data_exposure=5.0 / float(len(tr_folds)),
            exclude_folds=[tf],
            need_complementary_oof=False,
            variance_mode=variance_mode,
            enabled_nuisances=(),
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
            jms_jmr_json=jms_jmr_json,
        )
        if "qcd_nc" in enabled_list
        else None
    )
    non_test_ps = None
    test_pass_state = None
    if include_non_test_and_test:
        non_test_ps = tpl._accumulate_pass_for_thresholds(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            fit_var=fit_var,
            split_mode=split_mode,
            intervals_by_cat=intervals_by_cat,
            folds=non_test_folds,
            exposure=5.0 / float(len(non_test_folds)),
            data_folds=non_test_folds,
            data_exposure=5.0 / float(len(non_test_folds)),
            exclude_folds=[tf],
            need_complementary_oof=False,
            variance_mode=variance_mode,
            enabled_nuisances=(),
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
            jms_jmr_json=jms_jmr_json,
        )
        test_pass_state = tpl._accumulate_pass_for_thresholds(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            fit_var=fit_var,
            split_mode=split_mode,
            intervals_by_cat=intervals_by_cat,
            folds=[tf],
            exposure=1.0,
            data_folds=[tf],
            data_exposure=1.0,
            need_complementary_oof=(non_test_ps is None),
            variance_mode=variance_mode,
            enabled_nuisances=enabled_list,
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
            jms_jmr_json=jms_jmr_json,
        )
    return {
        "test_fold": tf,
        "va_fold": va_fold,
        "tr_folds": tr_folds,
        "non_test_folds": non_test_folds,
        "va_pass_state": va_pass_state,
        "tr_pass_state": tr_pass_state,
        "non_test_pass_state": non_test_ps,
        "test_pass_state": test_pass_state,
    }


def _compute_bundle_window_qcd_totals(bundle: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Compute [50, 150) GeV window QCD sums from bundle `T[STAT_QCD]` and `qcd_nonclosure` source."""
    win = np.asarray(tpl.WINDOW_BINS, dtype=np.int64)
    win_bundle: dict[str, float] = {}
    win_qnc_src: dict[str, float] = {}
    for cat, c in bundle["categories"].items():
        T_q = np.asarray(c["T"][tpl.STAT_QCD], dtype=np.float64)
        win_bundle[cat] = float(T_q[1:, win].sum())
        qnc = c.get("qcd_nonclosure") or {}
        per_sr = qnc.get("per_sr") or []
        win_qnc_src[cat] = float(sum(float(x.get("B_truth_win", 0.0)) for x in per_sr))
    win_bundle["__total__"] = float(sum(win_bundle.values()))
    win_qnc_src["__total__"] = float(sum(win_qnc_src.values()))
    return win_bundle, win_qnc_src


def evaluate_fixed_thresholds_closure(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    fit_var: str,
    split_mode: str,
    intervals_by_cat: dict[str, list[tuple[float, float]]],
    folds: Sequence[int],
    exposure: float,
    enabled_nuisances: Sequence[str],
    prod_out: str | Path = tpl.DEFAULT_PROD_OUT,
    data_folds: Sequence[int] | None = None,
    data_exposure: float | None = None,
    variance_mode: str = "projected_run3",
    fail_near_min_vsc: float = tpl.FAIL_NEAR_VSC_MIN,
    tfmc_order_by_cat: dict[str, int] | None = None,
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    non_test_qcd_ts2_by_cat: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    allow_zero_sr_qcd: bool | None = None,
    allow_dev_pilot: bool = False,
    max_z_spur_threshold: float = 1.0,
    xsec_unc_json: str | Path = tpl.DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = tpl.DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = tpl.DEFAULT_JMS_JMR_JSON,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Single canonical Stage-3/4 fixed-threshold closure evaluation path (no silent nuisance subset defaults)."""
    enabled_list = tpl._validate_enabled_nuisances(enabled_nuisances)
    pass_state = tpl._accumulate_pass_for_thresholds(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_cat=intervals_by_cat,
        folds=folds,
        exposure=float(exposure),
        data_folds=data_folds,
        data_exposure=data_exposure,
        variance_mode=variance_mode,
        enabled_nuisances=enabled_list,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
        jms_jmr_json=jms_jmr_json,
    )
    bundle = tpl._assemble_bundle_from_pass_and_fail(
        pass_state,
        fail_near_min_vsc=fail_near_min_vsc,
        allow_zero_sr_qcd=allow_zero_sr_qcd,
        tfmc_order_by_cat=tfmc_order_by_cat,
        qcd_nc_tf_fit_mode=qcd_nc_tf_fit_mode,
        non_test_qcd_ts2_by_cat=non_test_qcd_ts2_by_cat,
    )
    closure = evaluate_bundle_va_closure(bundle, max_z_spur_threshold=max_z_spur_threshold)
    win_bundle, win_qnc_src = _compute_bundle_window_qcd_totals(bundle)
    closure["window_qcd_bundle_by_cat"] = win_bundle
    closure["window_qcd_qcd_nc_source_by_cat"] = win_qnc_src
    closure["enabled_nuisances"] = list(enabled_list)
    closure["folds"] = [int(f) for f in folds]
    closure["data_folds"] = [int(f) for f in bundle["data_folds"]]
    closure["exposure"] = float(exposure)
    closure["data_exposure"] = float(bundle["data_exposure"])
    return bundle, closure


build_oof_mc_baseline_shape = tpl.build_oof_mc_baseline_shape


def _get_compiled_single_cat_oof_prep_fn(
    n_regions: int,
    n_bins: int,
    residual_order: int,
    n_lnn_mc: int,
    qcd_bounds: bool = True,
):
    """Compile once per `(n_regions, n_bins, residual_order, n_lnn_mc)` for OOF-MC baseline * residual TF."""
    cache_key = (int(n_regions), int(n_bins), int(residual_order), int(n_lnn_mc), bool(qcd_bounds))
    fn = _SINGLE_CAT_OOF_PREP_JIT_CACHE.get(cache_key)
    if fn is not None:
        return fn

    sp_c = stats.ModelSpec(
        n_regions=int(n_regions),
        n_bins=int(n_bins),
        tfmc_order=int(residual_order),
        lnn_names=tuple(f"_mc_{i}" for i in range(int(n_lnn_mc))),
        qcd_bounds=bool(qcd_bounds),
    )
    pad_cols = max(0, _MAX_TFMC_ORDER_PAD - int(residual_order))

    @jax.jit
    def _prep_oof_1cat(edges_j, sb_mask, T, S2, data_T, data_S2, used, kup_mc, kdn_mc, R_base_j):
        # Keep inp["F"] (Fail yield) strictly UNMODIFIED so Fail NLL matches truth[0] and Data[0];
        # factor fixed baseline R_base(m) cleanly into shape(m) = R_base(m) * residual_shape(m).
        R_pos = jnp.where(used & (R_base_j > 0.0), R_base_j, 1.0)
        inp_mc = dict(stats.prepare_inputs(sp_c, T, S2, kup_mc, kdn_mc, edges_j, used=used))
        inp_d = dict(
            stats.prepare_inputs(
                sp_c,
                T,
                S2,
                kup_mc,
                kdn_mc,
                edges_j,
                used=used,
                data_qcd_T=data_T,
                data_qcd_S2=data_S2,
                sideband_mask=sb_mask,
            )
        )

        # Common normalized mass coordinate x on `used` bins
        x = inp_mc["x"]
        T_pos = jnp.maximum(T, 0.0)
        S2_pos = jnp.maximum(S2, 0.0)

        # MC residual TF across all `used` bins: fit (A_mc / F_mc) / R_base with exact invariance
        F_mc = T_pos[stats.QCD, 0]
        F2_mc = S2_pos[stats.QCD, 0]
        A_mc = T_pos[stats.QCD, 1:].sum(axis=0)
        A2_mc = S2_pos[stats.QCD, 1:].sum(axis=0)
        shape_res_mc, beta_mc, modes_mc = stats.fit_tfmc(
            A_mc,
            A2_mc,
            F_mc * R_pos,
            F2_mc * (R_pos ** 2),
            x,
            used,
            int(residual_order),
            return_modes=True,
            fit_mask=used,
        )
        shape_mc = R_pos * shape_res_mc
        norm_mc = jnp.where(used, F_mc * shape_mc, 0.0).sum()
        qcd_sr_mc = jnp.where(used[None, :], T_pos[stats.QCD, 1:], 0.0).sum(axis=1)
        n0_mc = qcd_sr_mc / jnp.where(norm_mc > 0.0, norm_mc, 1.0)
        tfmc_ok_mc = (
            jnp.all(jnp.isfinite(beta_mc))
            & jnp.all(jnp.isfinite(shape_mc) & (shape_mc > 0.0))
            & jnp.isfinite(norm_mc)
            & (norm_mc > 0.0)
            & jnp.all(jnp.isfinite(modes_mc))
        )
        inp_mc["shape"] = shape_mc
        inp_mc["n0"] = n0_mc
        inp_mc["tf_modes"] = modes_mc
        inp_mc["tfmc_ok"] = tfmc_ok_mc

        # Data-sideband residual TF: fit (A_data_SB / F_data) / R_base keeping F_data = inp_d["F"] unmodified
        ewk_T = T_pos[1 : stats.QCD].sum(axis=0)
        ewk_S2 = S2_pos[1 : stats.QCD].sum(axis=0)
        F_d = inp_d["F"]
        F2_d = jnp.maximum(data_S2[0], 0.0) + ewk_S2[0]
        sb = used & sb_mask
        A_sr_d = jnp.where(sb[None, :], jnp.maximum(data_T[1:] - ewk_T[1:], 0.0), 0.0)
        A_d = A_sr_d.sum(axis=0)
        A2_d = jnp.where(sb[None, :], jnp.maximum(data_S2[1:], 0.0) + ewk_S2[1:], 0.0).sum(axis=0)
        shape_res_d, beta_d, modes_d = stats.fit_tfmc(
            A_d,
            A2_d,
            F_d * R_pos,
            F2_d * (R_pos ** 2),
            x,
            used,
            int(residual_order),
            return_modes=True,
            fit_mask=sb,
        )
        shape_d = R_pos * shape_res_d
        norm_d = jnp.where(sb, F_d * shape_d, 0.0).sum()
        qcd_sr_d = A_sr_d.sum(axis=1)
        n0_d = qcd_sr_d / jnp.where(norm_d > 0.0, norm_d, 1.0)
        tfmc_ok_d = (
            jnp.all(jnp.isfinite(beta_d))
            & jnp.all(jnp.isfinite(shape_d) & (shape_d > 0.0))
            & jnp.isfinite(norm_d)
            & (norm_d > 0.0)
            & jnp.all(jnp.isfinite(modes_d))
        )
        inp_d["shape"] = shape_d
        inp_d["n0"] = n0_d
        inp_d["tf_modes"] = modes_d
        inp_d["tfmc_ok"] = tfmc_ok_d

        inp_d_pad = dict(inp_d)
        if pad_cols > 0:
            zeros_pad = jnp.zeros((int(n_bins), pad_cols), dtype=modes_d.dtype)
            inp_d_pad["tf_modes"] = jnp.concatenate([modes_d, zeros_pad], axis=1)

        truth = inp_mc["T"][1 : stats.QCD].sum(axis=0) + inp_mc["T"][stats.QCD]
        sig_truth = stats.sqrt_variance(S2_pos[stats.QCD]).at[0].set(0.0)
        return inp_mc, inp_d_pad, truth, sig_truth, beta_mc, beta_d

    _SINGLE_CAT_OOF_PREP_JIT_CACHE[cache_key] = _prep_oof_1cat
    return _prep_oof_1cat


def evaluate_oof_baseline_residual_category(
    cat_dict: dict[str, Any],
    R_base: np.ndarray,
    *,
    residual_orders: Sequence[int] = (0, 1, 2),
    edges: Sequence[float] = tpl.MASS_EDGES,
    max_z_spur_threshold: float = 1.0,
) -> dict[str, Any]:
    """Evaluate fixed-baseline TF `R_base(m) * exp(residual_poly(m))` on one category with full MC nuisances."""
    R_np = np.asarray(R_base, dtype=np.float64)
    edges_np = np.asarray(edges, dtype=np.float64)
    sb_mask_np = np.asarray(tpl.SIDEBAND_MASK, dtype=bool)
    n_bins = int(len(edges_np) - 1)
    n_sr = int(cat_dict["n_sr"])
    n_reg = n_sr + 1
    T_np = np.asarray(cat_dict["T"], dtype=np.float64)
    S2_np = np.asarray(cat_dict["S2"], dtype=np.float64)
    dT_np = np.asarray(cat_dict["data_T"], dtype=np.float64)
    dS2_np = np.asarray(cat_dict["data_S2"], dtype=np.float64)
    used_np = np.asarray(cat_dict["qcd_abcd"]["used"], dtype=bool)

    if R_np.shape != (n_bins,):
        raise ValueError(f"Expected R_base shape ({n_bins},), got {R_np.shape}")
    if np.any(used_np & ((~np.isfinite(R_np)) | (R_np <= 0.0))):
        raise ValueError("R_base must be strictly finite and positive on all used bins")
    R_np = np.where(used_np, R_np, 1.0)

    # All-orders F-test on Data-SB residual after dividing out R_base(m)
    ewk_T = T_np[tpl.STAT_TOP : tpl.STAT_QCD].sum(axis=0)
    ewk_S2 = np.maximum(S2_np[tpl.STAT_TOP : tpl.STAT_QCD], 0.0).sum(axis=0)
    F_d = np.maximum(dT_np[0] - ewk_T[0], 0.0)
    F2_d = np.maximum(dS2_np[0], 0.0) + ewk_S2[0]
    A_d = np.maximum(dT_np[1:] - ewk_T[1:], 0.0).sum(axis=0)
    A2_d = (np.maximum(dS2_np[1:], 0.0) + ewk_S2[1:]).sum(axis=0)
    ftest_res = tpl.select_tf_order_ftest(
        A_d,
        A2_d,
        F_d * R_np,
        F2_d * (R_np ** 2),
        edges=edges_np,
        fit_mask=sb_mask_np,
        used=used_np,
        max_order=int(max(residual_orders)),
    )

    all_lnn = tuple(str(nm) for nm in cat_dict.get("lnn_names", ()))
    mc_idx = [i for i, nm in enumerate(all_lnn) if not nm.startswith("qcd_nc_")]
    lnn_mc = tuple(all_lnn[i] for i in mc_idx)
    if mc_idx:
        kup_mc = np.clip(np.asarray(cat_dict["kappa_up"], dtype=np.float64)[mc_idx], 0.05, 20.0)
        kdn_mc = np.clip(np.asarray(cat_dict["kappa_down"], dtype=np.float64)[mc_idx], 0.05, 20.0)
    else:
        kup_mc = np.ones((0, 5, n_reg, n_bins), dtype=np.float64)
        kdn_mc = np.ones((0, 5, n_reg, n_bins), dtype=np.float64)

    res_by_ord: dict[str, Any] = {
        "ftest_chosen_residual_order": int(ftest_res["chosen_order"]),
        "n_lnn_mc": int(len(lnn_mc)),
    }
    sig_fn, jspec_pad = _get_compiled_joint_sig_padded_fn(
        ("sr",),
        (n_reg,),
        n_bins,
        (lnn_mc,),
        True,
        80,
    )
    for r_ord in residual_orders:
        r_i = int(r_ord)
        prep_fn = _get_compiled_single_cat_oof_prep_fn(n_reg, n_bins, r_i, len(lnn_mc), True)
        inp_mc, inp_d_pad, truth, sig_truth, beta_mc, beta_d = prep_fn(
            edges_np, sb_mask_np, T_np, S2_np, dT_np, dS2_np, used_np, kup_mc, kdn_mc, R_np
        )
        spur_fn = _get_compiled_single_cat_spur_fn(n_reg, n_bins, r_i, len(lnn_mc), True)
        zs, mu_s, ok_s, at_bnd, null_ok, free_ok, ord_ok, pair_ok, alpha_u, sigma_mu0, mc_ok = spur_fn(
            inp_mc, truth, sig_truth
        )
        umask = _build_joint_sig_unfixed_mask(jspec_pad, [r_i], [lnn_mc], freeze_qcd_nc=False)
        zj, zok = sig_fn((inp_d_pad,), umask)
        tfmc_ok_mc = bool(inp_mc["tfmc_ok"])
        tfmc_ok_data = bool(inp_d_pad["tfmc_ok"])
        z_f = float(zs)
        mu_f = float(mu_s)
        s0_f = float(sigma_mu0)
        sig_mu_f = abs(mu_f / z_f) if (np.isfinite(z_f) and abs(z_f) > 1e-6 and np.isfinite(mu_f)) else s0_f
        cl_ok = bool(ok_s and (not bool(at_bnd)) and mc_ok and tfmc_ok_mc and np.isfinite(z_f))
        res_by_ord[f"residual_ord_{r_i}"] = {
            "Z_spur": z_f,
            "mu_hat": mu_f,
            "sigma_mu": float(sig_mu_f),
            "sigma_mu0": s0_f,
            "closure_ok": cl_ok,
            "passes_gate": bool(cl_ok and abs(z_f) < float(max_z_spur_threshold)),
            "mu_at_bound": bool(at_bnd),
            "null_fit_ok": bool(null_ok),
            "free_fit_ok": bool(free_ok),
            "order_ok": bool(ord_ok),
            "paired_search_ok": bool(pair_ok),
            "alpha_used": float(alpha_u),
            "Z_no_qcd_nc": float(zj),
            "fit_ok": bool(zok and tfmc_ok_data and bool(np.isfinite(float(zj)))),
            "tfmc_ok_mc": tfmc_ok_mc,
            "tfmc_ok_data": tfmc_ok_data,
            "beta_mc": [float(x) for x in np.asarray(beta_mc, dtype=np.float64)],
            "beta_data": [float(x) for x in np.asarray(beta_d, dtype=np.float64)],
        }
    return res_by_ord


def run_diffopt_fold(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    out_dir: str | Path,
    fit_var: str,
    split_mode: str,
    test_fold: int,
    k_by_cat: dict[str, int],
    variance_mode: str = "projected_run3",
    enabled_nuisances: Sequence[str] = tpl.ALL_15_NUISANCES,
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    enforce_hard_support: bool = True,
    min_sb_bins_extra: int = 0,
    fail_near_min_vsc: float = tpl.FAIL_NEAR_VSC_MIN,
    steps: int = 60,
    lr: float = 0.04,
    tau_start: float = 0.35,
    tau_end: float = 0.03,
    eval_every: int = 10,
    lambda_spur: float = 1.0,
    lambda_floor: float = 10.0,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    n_score_bins: int = 384,
    allow_dev_pilot: bool = False,
    max_z_spur_threshold: float = 1.0,
    xsec_unc_json: str | Path = tpl.DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = tpl.DEFAULT_DATA_TASKS_JSON,
) -> dict[str, Any]:
    """Full Stage-3 fold pipeline: 4/5 grid build -> 1D DiffOpt -> exact OQ-10 selection -> alignment -> test_fold export."""
    if not bool(enforce_hard_support):
        raise ValueError("enforce_hard_support=False is disabled by #250 Q4 (both-sides Data-SB support is mandatory).")
    if str(variance_mode) != "projected_run3":
        raise ValueError(
            f"Standalone DiffOpt under variance_mode={variance_mode!r} is disabled by {VARIANCE_MODE_DECIDED_BY}: "
            f"{VARIANCE_MODE_RULE}"
        )
    enabled_list = tpl._validate_enabled_nuisances(enabled_nuisances)
    qcd_nc_mode = tpl.validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    t0 = time.monotonic()
    out_p = ensure_empty_output_dir(out_dir)
    prov = tpl.collect_runtime_provenance()
    mmap_trace: list[dict[str, Any]] = [
        tpl.release_jax_caches_and_check_maps("run_diffopt_fold:start", clear_caches=False),
    ]

    grid = tpl.build_1d_score_grid_for_diffopt(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        test_fold=test_fold,
        variance_mode=variance_mode,
        enabled_nuisances=enabled_list,
        fail_near_min_vsc=fail_near_min_vsc,
        n_score_bins=n_score_bins,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
    )
    t_grid = time.monotonic() - t0
    mmap_trace.append(tpl.release_jax_caches_and_check_maps("run_diffopt_fold:after_grid_build", clear_caches=False))

    t_opt0 = time.monotonic()
    opt_res = optimize_1d_diffopt(
        grid,
        k_by_cat,
        steps=steps,
        lr=lr,
        tau_start=tau_start,
        tau_end=tau_end,
        eval_every=eval_every,
        lambda_spur=lambda_spur,
        lambda_floor=lambda_floor,
        min_raw_qcd_pk=min_raw_qcd_pk,
        min_raw_data_sb=min_raw_data_sb,
        min_sb_bins_extra=min_sb_bins_extra,
        enforce_hard_support=enforce_hard_support,
        qcd_nc_tf_fit_mode=qcd_nc_mode,
        max_z_spur_threshold=max_z_spur_threshold,
    )
    t_opt = time.monotonic() - t_opt0
    mmap_trace.append(tpl.release_jax_caches_and_check_maps("run_diffopt_fold:after_diffopt", clear_caches=True))

    # OQ-10 exact discrete checkpoint evaluation in ONE Pass streaming call + independent tr_folds qcd_nc
    t_ckpt0 = time.monotonic()
    non_test_folds = [g for g in range(5) if g != int(test_fold)]
    tr_folds = list(grid["tr_folds"])
    va_fold = int(grid["va_fold"])
    cats = list(grid["categories"].keys())
    grid_history = opt_res["history"]
    ckpt_thresholds = opt_res["checkpoint_thresholds"]
    intervals_by_ckpt = [
        {c: tpl.thresholds_to_intervals(t_map[c]) for c in cats}
        for t_map in ckpt_thresholds
    ]
    pass_states = tpl._accumulate_pass_for_multi_checkpoints(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_ckpt=intervals_by_ckpt,
        folds=[va_fold],
        exposure=5.0,
        data_folds=[va_fold],
        data_exposure=5.0,
        exclude_folds=[int(test_fold)],
        need_complementary_oof=("qcd_nc" not in enabled_list),
        variance_mode=variance_mode,
        enabled_nuisances=enabled_list,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
    )

    tr_qcd_ts2_by_ckpt: list[dict[str, tuple[np.ndarray, np.ndarray]] | None] = [None] * len(intervals_by_ckpt)
    tr_oof_mc_qcd_by_ckpt: list[dict[str, tuple[np.ndarray, np.ndarray]] | None] = [None] * len(intervals_by_ckpt)
    tr_r_base_nc_by_ckpt: list[dict[str, np.ndarray] | None] = [None] * len(intervals_by_ckpt)
    if "qcd_nc" in enabled_list:
        tr_pass_states = tpl._accumulate_pass_for_multi_checkpoints(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            fit_var=fit_var,
            split_mode=split_mode,
            intervals_by_ckpt=intervals_by_ckpt,
            folds=tr_folds,
            exposure=5.0 / float(len(tr_folds)),
            data_folds=tr_folds,
            data_exposure=5.0 / float(len(tr_folds)),
            exclude_folds=[int(test_fold)],
            need_complementary_oof=False,
            variance_mode=variance_mode,
            enabled_nuisances=(),
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
        )
        for idx, (qmap, oof_qmap, r_nc_map) in enumerate(
            build_oof_qcd_context_from_pass_states(
                tr_pass_states,
                tr_folds,
                fail_near_min_vsc=float(grid["fail_near_min_vsc"]),
            )
        ):
            tr_qcd_ts2_by_ckpt[idx] = qmap
            tr_oof_mc_qcd_by_ckpt[idx] = oof_qmap
            tr_r_base_nc_by_ckpt[idx] = r_nc_map

    def _eval_ckpt_support(t_map: dict[str, list[float]], ord_map: dict[str, int]) -> tuple[bool, dict[str, Any]]:
        all_ok = True
        by_cat: dict[str, Any] = {}
        for cname in cats:
            gd_c = grid["categories"][cname]
            res = evaluate_hard_support_constraint(
                t_map[cname],
                gd_c["qcd_pk_scores"],
                gd_c["data_sb_scores"],
                gd_c["data_sb_scores_by_mbin"],
                tfmc_order=int(ord_map[cname]),
                min_raw_qcd_pk=min_raw_qcd_pk,
                min_raw_data_sb=min_raw_data_sb,
                min_sb_bins_extra=min_sb_bins_extra,
            )
            all_ok = all_ok and bool(res["ok"])
            by_cat[cname] = res
        return all_ok, by_cat

    exact_history: list[dict[str, Any]] = []
    va_bundles_by_idx: list[dict[str, Any] | None] = []
    for idx, (g_rec, p_state) in enumerate(zip(grid_history, pass_states)):
        try:
            va_b = tpl._assemble_bundle_from_pass_and_fail(
                p_state,
                fail_near_min_vsc=fail_near_min_vsc,
                allow_zero_sr_qcd=True,
                tfmc_order_by_cat=None,
                qcd_nc_tf_fit_mode=qcd_nc_mode,
                non_test_qcd_ts2_by_cat=tr_qcd_ts2_by_ckpt[idx],
                non_test_r_base_by_cat=tr_r_base_nc_by_ckpt[idx],
                oof_mc_qcd_by_cat=tr_oof_mc_qcd_by_ckpt[idx],
            )
            va_cl = evaluate_bundle_va_closure(va_b, max_z_spur_threshold=max_z_spur_threshold)
            sup_ok, sup_by_cat = _eval_ckpt_support(ckpt_thresholds[idx], va_cl["tfmc_order_by_cat"])
            exact_loss = float(-va_cl["va_Z"] + float(lambda_spur) * sum(float(v) ** 2 for v in va_cl["va_Z_spur"].values()))
            gate_rec = evaluate_stage3_gate(
                {
                    "va_fit_ok": bool(va_cl["va_fit_ok"]),
                    "support_constraint_ok": bool(sup_ok),
                    "va_Z_spur": va_cl["va_Z_spur"],
                    "any_mu_at_bound": bool(va_cl["any_mu_at_bound"]),
                    "spur_diagnostics": va_cl["spur_diagnostics"],
                    "closure_reason": va_cl["closure_reason"],
                    "coupled_wall_cells": va_cl["coupled_wall_cells"],
                },
                False,
                max_z_spur_threshold=max_z_spur_threshold,
            )
            exact_rec = {
                "step": int(g_rec["step"]),
                "tau": float(g_rec["tau"]),
                "thresholds": ckpt_thresholds[idx],
                "va_loss": exact_loss,
                "va_Z": float(va_cl["va_Z"]),
                "va_Z_no_qcd_nc": float(va_cl["va_Z_no_qcd_nc"]),
                "va_fit_ok": bool(va_cl["va_fit_ok"]),
                "closure_reason": str(va_cl["closure_reason"]),
                "coupled_wall_cells": dict(va_cl["coupled_wall_cells"]),
                "support_constraint_ok": bool(sup_ok),
                "support_constraint": sup_by_cat,
                "qcd_nonclosure": {c: va_b["categories"][c]["qcd_nonclosure"] for c in cats},
                "va_Z_spur": va_cl["va_Z_spur"],
                "va_mu_spur": va_cl["va_mu_spur"],
                "va_sigma_mu_spur": va_cl["va_sigma_mu_spur"],
                "any_mu_at_bound": bool(va_cl["any_mu_at_bound"]),
                "spur_diagnostics": va_cl["spur_diagnostics"],
                "max_abs_z_spur": checkpoint_max_abs_z_spur(va_cl["va_Z_spur"]),
                "tf_mode": tpl.TF_FORM,
                "tfmc_order_by_cat": va_cl["tfmc_order_by_cat"],
                "tf_ftest_by_cat": {c: va_b["categories"][c]["tf_ftest"] for c in cats},
                "passes_closure": bool(gate_rec["stage3_gate_passed"]) and bool(np.isfinite(exact_loss)),
                "grid_va_loss": float(g_rec["va_loss"]),
                "grid_va_Z": float(g_rec["va_Z"]),
                "grid_va_Z_spur": g_rec["va_Z_spur"],
                "selection_basis": "exact_discrete_va_bundle",
            }
            va_bundles_by_idx.append(va_b)
        except tpl.TfAbcdFitError as exc:
            sup_ok, sup_by_cat = _eval_ckpt_support(ckpt_thresholds[idx], opt_res["tfmc_order_diffopt_init"])
            exact_rec = {
                "step": int(g_rec["step"]),
                "tau": float(g_rec["tau"]),
                "thresholds": ckpt_thresholds[idx],
                "va_loss": float("nan"),
                "va_Z": float("nan"),
                "va_Z_no_qcd_nc": float("nan"),
                "va_fit_ok": False,
                "support_constraint_ok": bool(sup_ok),
                "support_constraint": sup_by_cat,
                "qcd_nonclosure": {},
                "va_Z_spur": {},
                "va_mu_spur": {},
                "va_sigma_mu_spur": {},
                "any_mu_at_bound": False,
                "spur_diagnostics": {},
                "max_abs_z_spur": float("nan"),
                "tf_mode": tpl.TF_FORM,
                "tfmc_order_by_cat": {},
                "tf_ftest_by_cat": {},
                "passes_closure": False,
                "closure_reason": "tf_fit_error",
                "coupled_wall_cells": {},
                "tf_fit_error": str(exc),
                "grid_va_loss": float(g_rec["va_loss"]),
                "grid_va_Z": float(g_rec["va_Z"]),
                "grid_va_Z_spur": g_rec["va_Z_spur"],
                "selection_basis": "exact_discrete_va_bundle",
            }
            va_bundles_by_idx.append(None)
        exact_history.append(exact_rec)

    t_ckpt = time.monotonic() - t_ckpt0
    mmap_trace.append(tpl.release_jax_caches_and_check_maps("run_diffopt_fold:after_exact_ckpt_eval", clear_caches=True))
    ckpt_sel = select_diffopt_checkpoint(exact_history, max_z_spur_threshold=max_z_spur_threshold)
    ckpt_sel["selection_basis"] = "exact_discrete_va_bundle"
    ckpt_sel["grid_checkpoint_selection"] = opt_res["checkpoint_selection"]
    best_va_rec = ckpt_sel["selected_checkpoint"]
    stage3_gate = evaluate_stage3_gate(
        best_va_rec,
        False,
        max_z_spur_threshold=max_z_spur_threshold,
        history=exact_history,
    )

    if not ckpt_sel["passed"]:
        labels = list(grid["labels"])
        proxy_meta = dict(grid["mreg_jms_jmr_proxy"])
        frozen_payload = {
            "arm": grid["arm"],
            "fit_var": grid["fit_var"],
            "split_mode": split_mode,
            "test_fold": int(test_fold),
            "va_fold": grid["va_fold"],
            "tr_folds": grid["tr_folds"],
            "non_test_folds": non_test_folds,
            "variance_mode": variance_mode,
            "variance_mode_rule": VARIANCE_MODE_RULE,
            "variance_mode_decided_by": VARIANCE_MODE_DECIDED_BY,
            "fail_near_min_vsc": float(grid["fail_near_min_vsc"]),
            "fail_subband_edges": grid["fail_subband_edges"],
            "k_by_cat": k_by_cat,
            "labels": labels,
            "mreg_jms_jmr_proxy": proxy_meta,
            "data_scale_info": grid["data_scale_info"],
            "init_thresholds": opt_res["init_thresholds"],
            "projected_thresholds": None,
            "aligned_intervals": None,
            "purity_orders": None,
            "purities_va": None,
            "selected_step": None,
            "checkpoint_selection": ckpt_sel,
            "tfmc_order_diffopt_init": opt_res["tfmc_order_diffopt_init"],
            "tf_ftest_diffopt_init": opt_res["tf_ftest_diffopt_init"],
            "tf_order_rule": tpl.get_tf_order_rule_metadata(),
            "tf_mode": tpl.TF_FORM,
            "qcd_nc_tf_fit_mode": qcd_nc_mode,
            "enforce_hard_support": True,
            "both_sides_support_passed": False,
            "both_sides_projection_stats": opt_res.get("both_sides_projection_stats"),
            "enabled_nuisances": enabled_list,
            "tfmc_order_by_cat": None,
            "support_constraint_ok": False,
            "support_constraint": None,
            "qcd_nonclosure": None,
            "stage3_gate": stage3_gate,
            "runtime_provenance": prov,
        }
        (out_p / "frozen_thresholds.json").write_text(json.dumps(frozen_payload, indent=2))
        summary = {
            **frozen_payload,
            "best_va_checkpoint": None,
            "post_projection_va": None,
            "non_test_floors": None,
            "test_fold_floors": None,
            "test_fold_closure": None,
            "fail_far_crosscheck": None,
            "test_fold_templates_dir": None,
            "timing_s": {
                "grid_build_s": round(t_grid, 3),
                "diffopt_s": round(t_opt, 3),
                "exact_ckpt_eval_s": round(t_ckpt, 3),
                "total_s": round(time.monotonic() - t0, 3),
            },
            "mmap_trace": mmap_trace + [tpl.release_jax_caches_and_check_maps("run_diffopt_fold:end", clear_caches=True)],
            "history": exact_history,
            "grid_history": grid_history,
        }
        (out_p / "opt_summary.json").write_text(json.dumps(summary, indent=2))
        print(
            f"[DiffOpt done] arm={grid['arm']} var={fit_var} fold={test_fold} mode={variance_mode} "
            f"GATE_FAILED (no exact checkpoint passes closure) total_s={summary['timing_s']['total_s']:.1f}s",
            flush=True,
        )
        return summary

    best_idx = int(ckpt_sel["selected_index"])
    raw_best_t = ckpt_thresholds[best_idx]
    projected_thresholds: dict[str, list[float]] = {}
    fold_proj_info_by_cat: dict[str, Any] = {}
    for cat in cats:
        gd_c = grid["categories"][cat]
        ord_best = int((best_va_rec.get("tfmc_order_by_cat") or {}).get(cat, opt_res["tfmc_order_diffopt_init"][cat]))
        t_fold_proj, pinfo_fold = project_ordered_thresholds_to_hard_support(
            raw_best_t[cat],
            gd_c["qcd_pk_scores"],
            gd_c["data_sb_scores"],
            gd_c["data_sb_scores_by_mbin"],
            tfmc_order=ord_best,
            min_raw_qcd_pk=min_raw_qcd_pk,
            min_raw_data_sb=min_raw_data_sb,
            min_sb_bins_extra=min_sb_bins_extra,
            return_info=True,
        )
        projected_thresholds[cat] = t_fold_proj
        fold_proj_info_by_cat[cat] = pinfo_fold

    proj_intervals = {c: tpl.thresholds_to_intervals(projected_thresholds[c]) for c in cats}
    best_va_bundle = va_bundles_by_idx[best_idx]
    assert best_va_bundle is not None
    if proj_intervals == intervals_by_ckpt[best_idx]:
        proj_va_bundle = best_va_bundle
    else:
        proj_states = accumulate_va_tr_nt_pass_states(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            fit_var=fit_var,
            split_mode=split_mode,
            test_fold=int(test_fold),
            intervals_by_cat=proj_intervals,
            variance_mode=variance_mode,
            enabled_nuisances=enabled_list,
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
            include_non_test_and_test=False,
        )
        tr_proj_qcd, tr_proj_oof_mc, tr_proj_r_base_nc = (
            build_oof_qcd_context_from_pass_state(
                proj_states["tr_pass_state"],
                tr_folds,
                fail_near_min_vsc=float(grid["fail_near_min_vsc"]),
            )
            if proj_states["tr_pass_state"] is not None
            else (None, None, None)
        )
        proj_va_bundle = tpl._assemble_bundle_from_pass_and_fail(
            proj_states["va_pass_state"],
            fail_near_min_vsc=fail_near_min_vsc,
            allow_zero_sr_qcd=True,
            tfmc_order_by_cat=None,
            qcd_nc_tf_fit_mode=qcd_nc_mode,
            non_test_qcd_ts2_by_cat=tr_proj_qcd,
            non_test_r_base_by_cat=tr_proj_r_base_nc,
            oof_mc_qcd_by_cat=tr_proj_oof_mc,
        )

    # Purity alignment on exact discrete va_bundle (S / sqrt(qcd_win + ewk_win) descending)
    aligned_intervals: dict[str, list[tuple[float, float]]] = {}
    purity_orders: dict[str, list[int]] = {}
    purities_by_cat: dict[str, list[float]] = {}
    win_idx = np.asarray(tpl.WINDOW_BINS, dtype=np.int64)
    for cat in cats:
        ivs = proj_intervals[cat]
        if len(ivs) <= 1:
            aligned_intervals[cat] = ivs
            purity_orders[cat] = [0]
            purities_by_cat[cat] = [0.0]
            continue
        c_b = proj_va_bundle["categories"][cat]
        T_np = np.asarray(c_b["T"], dtype=np.float64)
        sig_win = T_np[tpl.STAT_SIGNAL, 1:, :][:, win_idx].sum(axis=1)
        ewk_win = T_np[tpl.STAT_TOP : tpl.STAT_QCD, 1:, :][:, :, win_idx].sum(axis=(0, 2))
        qcd_win = np.asarray(c_b["qcd_abcd"]["B_nom"], dtype=np.float64)[:, win_idx].sum(axis=1)
        purity = sig_win / np.sqrt(np.maximum(qcd_win + ewk_win, 1e-6))
        order = np.argsort(-purity).tolist()
        aligned_intervals[cat] = [ivs[i] for i in order]
        purity_orders[cat] = order
        purities_by_cat[cat] = [float(purity[i]) for i in order]

    if aligned_intervals == proj_intervals:
        aligned_va_bundle = proj_va_bundle
    else:
        aligned_va_bundle = _permute_bundle_srs(proj_va_bundle, purity_orders)

    post_proj_va = evaluate_bundle_va_closure(aligned_va_bundle, max_z_spur_threshold=max_z_spur_threshold)
    selected_tfmc_order_by_cat = dict(post_proj_va["tfmc_order_by_cat"])
    selected_tf_ftest = {c: aligned_va_bundle["categories"][c]["tf_ftest"] for c in cats}
    proj_sup_ok, proj_sup_by_cat = _eval_ckpt_support(projected_thresholds, selected_tfmc_order_by_cat)
    stage3_gate = evaluate_stage3_gate(
        {
            "va_fit_ok": bool(post_proj_va["va_fit_ok"]),
            "support_constraint_ok": bool(proj_sup_ok),
            "va_Z_spur": post_proj_va["va_Z_spur"],
            "any_mu_at_bound": bool(post_proj_va["any_mu_at_bound"]),
            "spur_diagnostics": post_proj_va["spur_diagnostics"],
        },
        False,
        max_z_spur_threshold=max_z_spur_threshold,
    )

    # Verify non_test_folds exact discrete floor & both-sides SB support compliance via templates_v26
    non_test_bundle = tpl.build_templates_for_thresholds(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_cat=aligned_intervals,
        folds=non_test_folds,
        exposure=5.0 / float(len(non_test_folds)),
        variance_mode=variance_mode,
        enabled_nuisances=(),
        fail_near_min_vsc=fail_near_min_vsc,
        tfmc_order_by_cat=selected_tfmc_order_by_cat,
        qcd_nc_tf_fit_mode=qcd_nc_mode,
        exclude_folds=[int(test_fold)],
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
    )
    non_test_sup = tpl.validate_template_support(
        non_test_bundle,
        min_raw_qcd_pk=min_raw_qcd_pk,
        min_raw_data_sb=min_raw_data_sb,
        raise_on_fail=True,
    )
    if not proj_sup_ok:
        raise AssertionError(f"Post-projection hard support check failed: {proj_sup_by_cat}")

    non_test_qcd_map = {
        c: (
            non_test_bundle["categories"][c]["T"][tpl.STAT_QCD],
            non_test_bundle["categories"][c]["S2"][tpl.STAT_QCD],
        )
        for c in cats
    }
    non_test_r_base_map = {
        c: np.asarray(non_test_bundle["categories"][c]["R_base"], dtype=np.float64)
        for c in cats
    }
    non_test_oof_qcd_map = {
        c: (
            non_test_bundle["categories"][c]["T"][tpl.STAT_QCD, 0],
            non_test_bundle["categories"][c]["T"][tpl.STAT_QCD, 1:],
        )
        for c in cats
    }

    # Export held-out test_fold discrete templates at exposure=1.0 reusing primary F-test residual order
    # and building R_base & qcd_nc strictly on non_test_folds (zero test_fold leakage)
    test_bundle = tpl.build_templates_for_thresholds(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_cat=aligned_intervals,
        folds=[int(test_fold)],
        exposure=1.0,
        variance_mode=variance_mode,
        enabled_nuisances=enabled_list,
        fail_near_min_vsc=fail_near_min_vsc,
        tfmc_order_by_cat=selected_tfmc_order_by_cat,
        qcd_nc_tf_fit_mode=qcd_nc_mode,
        non_test_qcd_ts2_by_cat=non_test_qcd_map,
        non_test_r_base_by_cat=non_test_r_base_map,
        oof_mc_qcd_by_cat=non_test_oof_qcd_map,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
    )
    test_bundle["stage3_gate"] = stage3_gate
    tpl_dir = tpl.save_fold_templates(test_bundle, out_p / "test_fold_templates")
    test_bundle_5x = _scale_projected_bundle_exposure(test_bundle, 5.0)
    test_fold_closure = evaluate_bundle_va_closure(test_bundle_5x, max_z_spur_threshold=max_z_spur_threshold)
    mmap_trace.append(tpl.release_jax_caches_and_check_maps("run_diffopt_fold:end", clear_caches=True))

    both_sides_stats = {
        **(opt_res.get("both_sides_projection_stats") or {}),
        "fold_exact_projection_changed_by_both_sides_by_cat": {
            c: bool(v["changed_by_both_sides"]) for c, v in fold_proj_info_by_cat.items()
        },
        "fold_exact_projection_changed_by_both_sides": bool(
            any(v["changed_by_both_sides"] for v in fold_proj_info_by_cat.values())
        ),
        "fold_exact_projection_changed_srs_by_cat": {
            c: v["both_sides_changed_srs"] for c, v in fold_proj_info_by_cat.items()
        },
    }

    frozen_payload = {
        "arm": grid["arm"],
        "fit_var": grid["fit_var"],
        "split_mode": split_mode,
        "test_fold": int(test_fold),
        "va_fold": grid["va_fold"],
        "tr_folds": grid["tr_folds"],
        "non_test_folds": non_test_folds,
        "variance_mode": variance_mode,
        "variance_mode_rule": VARIANCE_MODE_RULE,
        "variance_mode_decided_by": VARIANCE_MODE_DECIDED_BY,
        "fail_near_min_vsc": float(test_bundle["fail_near_min_vsc"]),
        "fail_subband_edges": test_bundle["fail_subband_edges"],
        "k_by_cat": k_by_cat,
        "enabled_nuisances": enabled_list,
        "tf_mode": tpl.TF_FORM,
        "tf_order_rule": tpl.get_tf_order_rule_metadata(),
        "qcd_nc_tf_fit_mode": qcd_nc_mode,
        "enforce_hard_support": True,
        "both_sides_support_passed": bool(non_test_sup["both_sides_ok"]) and bool(proj_sup_ok),
        "both_sides_projection_stats": both_sides_stats,
        "support_constraint_ok": bool(proj_sup_ok),
        "support_constraint": proj_sup_by_cat,
        "non_test_support_validation": non_test_sup,
        "qcd_nonclosure": {c: test_bundle["categories"][c]["qcd_nonclosure"] for c in cats},
        "labels": test_bundle["labels"],
        "mreg_jms_jmr_proxy": test_bundle["mreg_jms_jmr_proxy"],
        "data_scale_info": test_bundle["data_scale_info"],
        "init_thresholds": opt_res["init_thresholds"],
        "projected_thresholds": projected_thresholds,
        "aligned_intervals": {k: [[float(a), float(b)] for a, b in v] for k, v in aligned_intervals.items()},
        "purity_orders": purity_orders,
        "purities_va": purities_by_cat,
        "selected_step": ckpt_sel["selected_step"],
        "checkpoint_selection": ckpt_sel,
        "tfmc_order_diffopt_init": opt_res["tfmc_order_diffopt_init"],
        "tf_ftest_diffopt_init": opt_res["tf_ftest_diffopt_init"],
        "tfmc_order_by_cat": selected_tfmc_order_by_cat,
        "tf_ftest_by_cat": selected_tf_ftest,
        "stage3_gate": stage3_gate,
        "runtime_provenance": prov,
    }
    (out_p / "frozen_thresholds.json").write_text(json.dumps(frozen_payload, indent=2))

    summary = {
        **frozen_payload,
        "best_va_checkpoint": best_va_rec,
        "post_projection_va": post_proj_va,
        "non_test_floors": {c: non_test_bundle["categories"][c]["floors"] for c in non_test_bundle["categories"]},
        "test_fold_floors": {c: test_bundle["categories"][c]["floors"] for c in test_bundle["categories"]},
        "test_fold_closure": test_fold_closure,
        "fail_far_crosscheck": {c: test_bundle["categories"][c]["fail_far_crosscheck"] for c in test_bundle["categories"]},
        "test_fold_templates_dir": str(tpl_dir),
        "timing_s": {
            "grid_build_s": round(t_grid, 3),
            "diffopt_s": round(t_opt, 3),
            "exact_ckpt_eval_s": round(t_ckpt, 3),
            "total_s": round(time.monotonic() - t0, 3),
        },
        "mmap_trace": mmap_trace,
        "history": exact_history,
        "grid_history": grid_history,
    }
    (out_p / "opt_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DiffOpt done] arm={grid['arm']} var={fit_var} fold={test_fold} mode={variance_mode} "
        f"va_Z={summary['post_projection_va']['va_Z']:.4f} total_s={summary['timing_s']['total_s']:.1f}s",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mc-cache-dir", type=Path, required=True)
    ap.add_argument("--data-prepass-dir", type=Path, required=True)
    ap.add_argument("--data-scored-dir", type=Path, required=True)
    ap.add_argument("--prod-out", type=Path, default=tpl.DEFAULT_PROD_OUT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fit-var", type=str, required=True, choices=("m_sd", "m_reg_w2p"))
    ap.add_argument("--split-mode", type=str, required=True, choices=("per_ch", "1ch", "2ch"))
    ap.add_argument("--test-fold", type=int, required=True)
    ap.add_argument("--k-list", type=str, required=True, help="Explicit comma-separated SR counts per category (OD-4).")
    ap.add_argument("--variance-mode", type=str, default="projected_run3", choices=("projected_run3", "scaled_current"))
    ap.add_argument(
        "--enabled-nuisances",
        type=str,
        default=",".join(tpl.ALL_15_NUISANCES),
        help="Comma-separated enabled nuisances (15 default including qcd_nc).",
    )
    ap.add_argument(
        "--qcd-nc-tf-fit-mode",
        type=str,
        default=tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
        choices=tpl.VALID_QCD_NC_TF_FIT_MODES,
    )
    ap.add_argument("--min-sb-bins-extra", type=int, default=0)
    ap.add_argument("--fail-near-min-vsc", type=float, default=tpl.FAIL_NEAR_VSC_MIN, help="Lower VvsQCD edge for Fail_near control band (0.01, 0.02, 0.03, 0.05).")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--tau-start", type=float, default=0.35)
    ap.add_argument("--tau-end", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--lambda-spur", type=float, default=1.0)
    ap.add_argument("--lambda-floor", type=float, default=10.0)
    ap.add_argument("--n-score-bins", type=int, default=384)
    ap.add_argument("--allow-dev-pilot", action="store_true")
    ap.add_argument("--xsec-unc-json", type=Path, default=tpl.DEFAULT_XSEC_UNC_JSON)
    ap.add_argument("--data-tasks-json", type=Path, default=tpl.DEFAULT_DATA_TASKS_JSON)
    args = ap.parse_args()

    k_by_cat = tpl.parse_k_list(args.k_list, args.split_mode)
    enabled_nuisances = tpl._validate_enabled_nuisances([s.strip() for s in args.enabled_nuisances.split(",") if s.strip()])
    run_diffopt_fold(
        mc_cache_dir=args.mc_cache_dir,
        data_prepass_dir=args.data_prepass_dir,
        data_scored_dir=args.data_scored_dir,
        prod_out=args.prod_out,
        out_dir=args.out_dir,
        fit_var=args.fit_var,
        split_mode=args.split_mode,
        test_fold=args.test_fold,
        k_by_cat=k_by_cat,
        variance_mode=args.variance_mode,
        enabled_nuisances=enabled_nuisances,
        qcd_nc_tf_fit_mode=args.qcd_nc_tf_fit_mode,
        enforce_hard_support=True,
        min_sb_bins_extra=int(args.min_sb_bins_extra),
        fail_near_min_vsc=args.fail_near_min_vsc,
        steps=args.steps,
        lr=args.lr,
        tau_start=args.tau_start,
        tau_end=args.tau_end,
        eval_every=args.eval_every,
        lambda_spur=args.lambda_spur,
        lambda_floor=args.lambda_floor,
        n_score_bins=args.n_score_bins,
        allow_dev_pilot=args.allow_dev_pilot,
        xsec_unc_json=args.xsec_unc_json,
        data_tasks_json=args.data_tasks_json,
    )


if __name__ == "__main__":
    main()
