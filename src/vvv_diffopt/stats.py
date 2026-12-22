"""Binned likelihood of the hadronic pass/fail mass fit, in JAX.

This is the statistical model of the baseline cards (vvv.stats.datacards, port of combine.C
writeMassfitCard, QCD fitted, residual Bernstein order 0), written so that its expected
significance can be differentiated with respect to the region assignment of every event:

- bins: msoftdrop_1 bins j of the fit range in the fail region (r = 0) and the K signal regions
  (r = 1..K), restricted to the mass bins with QCD MC in the fail region;
- processes: signal (VVV + VH, scaled by mu), top, vv, vjets from MC, QCD fitted;
- QCD: fail bin j = qcdF_j F_j; pass bin (r, j) = qcdF_j n_r n0_r F_j shape_j exp(sum_k c_k x_j^k),
  with shape = exp(c1 x + ... ) the TF_MC fit of the QCD MC pass/fail ratio and n0_r the nominal
  normalisation (vvv.background.qcd_massfit.fit_tfmc / estimate); qcdF_j = exp(u_j) and n_r = exp(v_r)
  are free, the TF_MC polynomial coefficients c_k free (the free eigen-shifts of the cards span the
  same functions);
- lnN nuisances on the MC processes in the pass bins (Combine's asymmetric log-normal with the smooth
  interpolation of ProcessNormalization for |theta| < 0.5), Gaussian constraints;
- MC statistics: one Gaussian Barlow-Beeston-lite parameter in bins with nominal background MC
  variance. Each process error scales with its current normalisation, including the signal strength.

The Asimov significance uses the model prediction at the nominal parameters as data (as Combine's
-t -1). Fits are damped Newton iterations with the exact Hessian in float64; gradients of the profiled
NLL values with respect to the templates follow from the envelope theorem (the profiled parameters
are held fixed with stop_gradient, their derivative terms vanish at the minimum).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

PROCESSES = ("signal", "top", "vv", "vjets", "qcd")
MC_PROCESSES = ("signal", "top", "vv", "vjets")
SIGNAL, QCD = 0, 4
SPURIOUS_MU_RANGE = (-5.0, 10.0)  # the Combine significance card's rMin and rMax


def sqrt_variance(variance):
    """Standard deviation with zero tangent for a structurally empty variance."""
    variance = jnp.maximum(variance, 0.0)
    empty = variance == 0
    return jnp.where(empty, 0.0, jnp.sqrt(jnp.where(empty, 1.0, variance)))


# --------------------------------------------------------------------------- lnN interpolation


def smooth_log_kappa(theta, log_up, log_down):
    """Combine ProcessNormalization::logKappaForX: the log of the asymmetric lnN factor is
    theta * logKappaForX(theta); kappa_up at theta = +1, kappa_down at theta = -1."""
    log_hi, log_lo = log_up, -log_down
    avg, halfdiff = 0.5 * (log_hi + log_lo), 0.5 * (log_hi - log_lo)
    twox = 2.0 * theta
    twox2 = twox * twox
    alpha = 0.125 * twox * (twox2 * (3.0 * twox2 - 10.0) + 15.0)
    inner = avg + alpha * halfdiff
    outer = jnp.where(theta >= 0.0, log_hi, log_lo)
    return theta * jnp.where(jnp.abs(theta) >= 0.5, outer, inner)


# --------------------------------------------------------------------------- QCD transfer factor


def fit_tfmc(A, A2, F, F2, x, used, order, gn_steps=30, *, return_modes=False, fit_mask=None):
    """TF_MC = exp(c0 + c1 x + ... + ck x^k) fitted to R = A / F (weighted least squares of ln R,
    then Gauss-Newton on the chi2 of R), as vvv.background.qcd_massfit.fit_tfmc. Differentiable in
    A, F; bins outside `used` (or outside `fit_mask`, e.g. sideband-only data) get zero weight."""
    Fs = jnp.where(used, F, 1.0)
    r = A / Fs
    var = A2 / Fs ** 2 + r ** 2 * F2 / Fs ** 2
    mask = used if fit_mask is None else (used & fit_mask)
    ok = mask & (A > 0) & (var > 0)
    X = jnp.stack([jnp.where(ok, x, 0.0) ** k for k in range(order + 1)], axis=1)
    rs = jnp.where(ok, r, 1.0)
    vs = jnp.where(ok, var, 1.0)
    sw = jnp.where(ok, 1.0 / jnp.sqrt(vs), 0.0)
    wlog = rs * sw
    Xw = X * wlog[:, None]

    def step(_, b):
        model = jnp.exp(jnp.where(ok, X @ b, 0.0))
        J = (model * sw)[:, None] * X
        res = (rs - model) * sw
        return b + jnp.linalg.solve(J.T @ J, J.T @ res)

    def fit(_):
        initial = jnp.linalg.solve(Xw.T @ Xw, Xw.T @ (jnp.log(rs) * wlog))
        return jax.lax.fori_loop(0, gn_steps, step, initial)

    supported = (jnp.sum(used) >= 2) & (jnp.sum(ok) > order + 1)
    beta = jax.lax.cond(supported, fit, lambda _: jnp.full((order + 1,), jnp.nan, dtype=Xw.dtype), None)
    if order > 0:
        # Predict in every fitted mass bin, including bins with zero pass events. Outside the
        # fit range the shape is unused and extrapolating the exponential can overflow.
        powers = jnp.stack([jnp.where(used, x, 0.0) ** k for k in range(1, order + 1)], axis=1)
        shape = jnp.exp(powers @ beta[1:])
    else:
        shape = jnp.ones_like(F)
    if return_modes:
        modes = jnp.zeros((len(F), 0), dtype=F.dtype)
        if order:
            jacobian = (jnp.exp(jnp.where(ok, X @ beta, 0.0)) * sw)[:, None] * X
            covariance = jnp.linalg.inv(jacobian.T @ jacobian)[1:, 1:]
            values, directions = jnp.linalg.eigh(covariance)
            modes = powers @ (directions * jnp.sqrt(values)[None, :])
        return shape, beta, modes
    return shape, beta


# --------------------------------------------------------------------------- the model


@dataclass(frozen=True)
class ModelSpec:
    """Static layout of one category's likelihood."""

    n_regions: int  # K + 1 (fail + K SRs)
    n_bins: int  # mass bins of the fit range
    tfmc_order: int
    lnn_names: tuple  # names of the lnN nuisances (order of the kappa arrays)
    qcd_bounds: bool = False

    @property
    def n_sr(self):
        return self.n_regions - 1


def param_layout(spec):
    """Offsets of the parameter vector: mu, lnN thetas, u (log qcdF, per bin), v (log n, per SR),
    c (TF_MC coefficient shifts), beta (BB-lite, per region and bin)."""
    sizes = [("mu", 1), ("theta", len(spec.lnn_names)), ("u", spec.n_bins), ("v", spec.n_sr),
             ("c", spec.tfmc_order), ("beta", spec.n_regions * spec.n_bins)]
    out, o = {}, 0
    for name, n in sizes:
        out[name] = (o, o + n)
        o += n
    return out, o


def param_names(spec):
    """Parameter names in the flat parameter vector order."""
    names = ["mu"]
    names.extend(f"theta[{k}]" for k in spec.lnn_names)
    names.extend(f"u[{j}]" for j in range(spec.n_bins))
    names.extend(f"v[{r}]" for r in range(spec.n_sr))
    names.extend(f"c[{k}]" for k in range(spec.tfmc_order))
    names.extend(f"beta[{r},{j}]" for r in range(spec.n_regions) for j in range(spec.n_bins))
    return tuple(names)


def nominal_params(spec, mu=1.0):
    layout, n = param_layout(spec)
    p = jnp.zeros(n)
    if spec.qcd_bounds:
        p = p.at[slice(*layout["u"])].set(1.0).at[slice(*layout["v"])].set(1.0)
    return p.at[layout["mu"][0]].set(mu)


def split(spec, p):
    layout, _ = param_layout(spec)
    return {k: p[a:b] for k, (a, b) in layout.items()}


def prepare_inputs(spec, T, S2, kappa_up, kappa_down, edges, used=None,
                   *, data_qcd_T=None, data_qcd_S2=None, sideband_mask=None):
    """Static inputs of the prediction from the (soft or hard) templates.

    T, S2: [process, region, bin] sums of w and w^2 (process order PROCESSES; T[QCD] is the QCD MC);
    kappa_up / kappa_down: [lnN, process, region, bin] lnN kappas (1 where a nuisance does not act;
    region 0 is ignored: the lnN rows act on the pass bins only);
    used: bins with QCD fail-region support (default F > 0).
    When data_qcd_T/data_qcd_S2/sideband_mask are supplied, fail + sideband-only Data (after EWK MC
    subtraction) replaces QCD MC for F, TF shape, and SR normalizations while keeping signal-window
    Pass Data strictly blinded (identically masked to zero in forward and gradient passes)."""
    T = jnp.maximum(T, 0.0)
    data_mode = data_qcd_T is not None
    if data_mode:
        if data_qcd_S2 is None or sideband_mask is None:
            raise ValueError("data_qcd_T requires both data_qcd_S2 and sideband_mask")
        ewk_T = T[1:QCD].sum(axis=0)
        ewk_S2 = jnp.maximum(S2[1:QCD], 0.0).sum(axis=0)
        F = jnp.maximum(data_qcd_T[0] - ewk_T[0], 0.0)
        F2 = jnp.maximum(data_qcd_S2[0], 0.0) + ewk_S2[0]
        if used is None:
            used = jax.lax.stop_gradient(F) > 0
        sb = used & jnp.asarray(sideband_mask, dtype=bool)
        pass_data_T = jnp.where(sb[None, :], data_qcd_T[1:], 0.0)
        pass_data_S2 = jnp.where(sb[None, :], jnp.maximum(data_qcd_S2[1:], 0.0), 0.0)
        pass_ewk_T = jnp.where(sb[None, :], ewk_T[1:], 0.0)
        pass_ewk_S2 = jnp.where(sb[None, :], ewk_S2[1:], 0.0)
        A_sr = jnp.maximum(pass_data_T - pass_ewk_T, 0.0)
        A = A_sr.sum(axis=0)
        A2 = pass_data_S2.sum(axis=0) + pass_ewk_S2.sum(axis=0)
        fit_mask = sb
    else:
        F, F2 = T[QCD, 0], S2[QCD, 0]
        A, A2 = T[QCD, 1:].sum(axis=0), S2[QCD, 1:].sum(axis=0)
        if used is None:
            used = jax.lax.stop_gradient(F) > 0
        fit_mask = used
    centres = 0.5 * (edges[:-1] + edges[1:])
    lo = jnp.min(jnp.where(used, centres, jnp.inf))
    hi = jnp.max(jnp.where(used, centres, -jnp.inf))
    span = jnp.where(hi > lo, hi - lo, 1.0)
    x = jnp.where(used, 2.0 * (centres - lo) / span - 1.0, 0.0)
    transfer = fit_tfmc(A, A2, F, F2, x, used, spec.tfmc_order, return_modes=spec.qcd_bounds, fit_mask=fit_mask)
    shape, beta = transfer[:2]
    if data_mode:
        qcd_sr = A_sr.sum(axis=1)
        normalization = jnp.where(sb, F * shape, 0.0).sum()
    else:
        qcd_sr = jnp.where(used[None, :], T[QCD, 1:], 0.0).sum(axis=1)
        normalization = jnp.where(used, F * shape, 0.0).sum()
    tfmc_ok = (jnp.all(jnp.isfinite(beta)) & jnp.all(jnp.isfinite(shape) & (shape > 0)) &
               jnp.isfinite(normalization) & (normalization > 0))
    n0 = qcd_sr / jnp.where(normalization > 0, normalization, 1.0)
    # Only positive nominal cells enter the card. With the default autoMCStats include-signal
    # flag, background errors determine whether a bin gets a parameter at all.
    cell_variance = jnp.where(T[:QCD] > 0, S2[:QCD], 0.0)
    has_background_error = jnp.any(cell_variance[1:] > 0, axis=0)
    mc_variance = jnp.where(has_background_error[None, :, :], cell_variance, 0.0)
    sigma_mc = sqrt_variance(mc_variance.sum(axis=0))  # at mu=1 and nominal lnN parameters
    result = {"T": T, "F": F, "shape": shape, "n0": n0, "x": x, "used": used, "sigma_mc": sigma_mc,
              "mc_variance": mc_variance,
              "tfmc_ok": tfmc_ok, "qcd_regions_ok": jnp.all(jnp.isfinite(qcd_sr) & (qcd_sr > 0)),
              "log_up": jnp.log(kappa_up), "log_down": jnp.log(kappa_down)}
    if spec.qcd_bounds:
        result["tf_modes"] = transfer[2]
        result["tfmc_ok"] &= jnp.all(jnp.isfinite(result["tf_modes"]))
    return result


def predict(spec, inp, p, extra_sigma=None):
    """Expected bin yields, MC components and fitted QCD, optionally including truth-template errors."""
    q = split(spec, p)
    theta = q["theta"]
    # lnN factors per (process, region, bin): pass regions only
    log_f = smooth_log_kappa(theta[:, None, None, None], inp["log_up"], inp["log_down"]).sum(axis=0)
    log_f = log_f.at[:, 0].set(0.0)
    scale = jnp.exp(log_f[:QCD]).at[SIGNAL].multiply(q["mu"][0])
    mc = inp["T"][:QCD] * scale
    variance = (inp["mc_variance"] * scale ** 2).sum(axis=0)
    if extra_sigma is not None:
        variance = variance + extra_sigma ** 2
    if spec.qcd_bounds:
        qcdF, rates = q["u"], q["v"]
        poly = inp["tf_modes"] @ q["c"]
    else:
        qcdF, rates = jnp.exp(q["u"]), jnp.exp(q["v"])
        poly = sum(q["c"][k] * inp["x"] ** (k + 1) for k in range(spec.tfmc_order)) if spec.tfmc_order else 0.0
    qcd_fail = qcdF * inp["F"]
    qcd_pass = (qcdF * inp["F"] * inp["shape"] * jnp.exp(poly))[None, :] * (rates * inp["n0"])[:, None]
    qcd = jnp.concatenate([qcd_fail[None, :], qcd_pass], axis=0)
    beta = q["beta"].reshape(spec.n_regions, spec.n_bins)
    nu = mc.sum(axis=0) + qcd + beta * sqrt_variance(variance)
    return nu, mc, qcd


def nll(spec, inp, p, data, extra_sigma=None):
    """Poisson NLL relative to the saturated model + Gaussian constraints of the lnN and
    BB-lite parameters. extra_sigma [region, bin] adds an uncertainty of the data template itself
    (the MC statistics of the QCD truth in the spurious-signal test), on the same BB-lite parameter."""
    q = split(spec, p)
    nu, _, _ = predict(spec, inp, p, extra_sigma)
    mask = inp["used"][None, :]
    valid = ((nu > 0) | ((nu == 0) & (data == 0))) & jnp.isfinite(nu) & (data >= 0) & jnp.isfinite(data)
    d = jnp.where(mask & valid, data, 0.0)
    mean = jnp.where(mask & valid, nu, 1.0)
    pos_mean = jnp.where(mask & valid & (d > 0), nu, 1.0)
    observed = jnp.where(d > 0, d, 1.0)
    diff = pos_mean - observed
    close = jnp.abs(diff) <= 0.5 * observed
    delta = jnp.where(close, diff, 0.0) / observed
    # Near equality, delta - log1p(delta) loses even the leading quadratic term.
    # The first omitted term of the series is delta**7 / 7.
    series = delta ** 2 * (0.5 + delta * (-1/3 + delta * (1/4 + delta * (-1/5 + delta/6))))
    local = observed * jnp.where(jnp.abs(delta) < 1e-3, series, delta - jnp.log1p(delta))
    distant = diff - observed * (jnp.log(pos_mean) - jnp.log(observed))
    term = jnp.where(d > 0, jnp.where(close, local, distant), mean)
    # Gaussian constraints; the BB-lite and qcdF parameters of unused bins enter nothing else and
    # are held at 0 by their constraint (they do not change the profiled NLL).
    unused_u = jnp.where(inp["used"], 0.0, q["u"] - float(spec.qcd_bounds))
    constraint = 0.5 * (jnp.sum(q["theta"] ** 2) + jnp.sum(q["beta"] ** 2) + jnp.sum(unused_u ** 2))
    value = jnp.where(mask, term, 0.0).sum() + constraint
    return jnp.where(jnp.all(~mask | valid), value, jnp.inf)


# --------------------------------------------------------------------------- fits


def _structural_unidentifiable_mask(spec, inp, fixed_mu=None):
    """Boolean mask of parameters whose input template or support is structurally zero in `nll`."""
    layout, n = param_layout(spec)
    used = inp["used"]
    mask = jnp.zeros(n, dtype=bool)
    if fixed_mu is None:
        sig_zero = (jnp.all(jnp.where(used[None, :], inp["T"][SIGNAL], 0.0) == 0.0) &
                    jnp.all(jnp.where(used[None, :], inp["mc_variance"][SIGNAL], 0.0) == 0.0))
        mask = mask.at[layout["mu"][0]].set(sig_zero)
    dead_u = used & (inp["F"] == 0.0)
    mask = mask.at[slice(*layout["u"])].set(dead_u)
    qcd_pass_bins = used & (inp["F"] > 0.0) & (inp["shape"] > 0.0)
    any_pass_bin = jnp.any(qcd_pass_bins)
    dead_v = (inp["n0"] == 0.0) | ~any_pass_bin
    mask = mask.at[slice(*layout["v"])].set(dead_v)
    if spec.tfmc_order > 0:
        any_sr_qcd = jnp.any(inp["n0"] > 0.0) & any_pass_bin
        basis = (inp["tf_modes"] if spec.qcd_bounds
                 else jnp.stack([inp["x"] ** (k + 1) for k in range(spec.tfmc_order)], axis=1))
        col_active = jnp.any(jnp.where(qcd_pass_bins[:, None], basis != 0.0, False), axis=0)
        dead_c = ~any_sr_qcd | ~col_active
        mask = mask.at[slice(*layout["c"])].set(dead_c)
    return mask


def _structural_mu_lower_bound(spec, inp, extra_sigma=None):
    """Return `(has_bound, bound)` where `bound = 0.0` if any used bin has `nu == mu * T_sig` with `T_sig > 0`."""
    used = inp["used"]
    bkg_mc_zero = jnp.all(inp["T"][1:QCD] == 0.0, axis=0)
    qcd_fail_zero = inp["F"] == 0.0
    qcd_pass_zero = (inp["F"][None, :] == 0.0) | (inp["shape"][None, :] == 0.0) | (inp["n0"][:, None] == 0.0)
    qcd_zero = jnp.concatenate([qcd_fail_zero[None, :], qcd_pass_zero], axis=0)
    var_zero = jnp.all(inp["mc_variance"] == 0.0, axis=0)
    if extra_sigma is not None:
        var_zero = var_zero & (extra_sigma == 0.0)
    sig_pos = inp["T"][SIGNAL] > 0.0
    has_bound = jnp.any(used[None, :] & bkg_mc_zero & qcd_zero & var_zero & sig_pos)
    return has_bound, jnp.where(has_bound, 0.0, -jnp.inf)


def minimise(spec, inp, data, p0, fixed_mu=None, extra_sigma=None, max_iter=60, tol=1e-9, mu_bounds=None,
             *, return_info=False):
    """Damped Newton fit in curvature-scaled coordinates. Convergence requires positive definite
    free curvature and half the squared Newton decrement below tol."""
    layout, n = param_layout(spec)
    i_mu = layout["mu"][0]
    unfixed = jnp.ones(n, dtype=bool)
    nominal = nominal_params(spec, 0.0 if fixed_mu is None else fixed_mu)
    unidentifiable = _structural_unidentifiable_mask(spec, inp, fixed_mu=fixed_mu)
    unfixed = unfixed & ~unidentifiable
    p0 = jnp.where(unidentifiable, nominal, p0)
    if fixed_mu is not None:
        unfixed = unfixed.at[i_mu].set(False)
        p0 = p0.at[i_mu].set(fixed_mu)
        has_struct_mu_lb = jnp.asarray(False)
        struct_mu_lb = jnp.asarray(-jnp.inf, dtype=p0.dtype)
    else:
        has_struct_mu_lb, struct_mu_lb = _structural_mu_lower_bound(spec, inp, extra_sigma)
    bounded = spec.qcd_bounds or (fixed_mu is None)
    if bounded:
        low, high = jnp.full(n, -jnp.inf), jnp.full(n, jnp.inf)
        if fixed_mu is None:
            mu_lo = struct_mu_lb if mu_bounds is None else jnp.maximum(mu_bounds[0], struct_mu_lb)
            mu_hi = jnp.inf if mu_bounds is None else mu_bounds[1]
            low, high = low.at[i_mu].set(mu_lo), high.at[i_mu].set(mu_hi)
        if spec.qcd_bounds:
            # Match the rateParam and extArg supports in the fitted-QCD datacard.
            for name, minimum, maximum in (("u", 0.0, 10.0), ("v", 0.0, 100.0), ("c", -20.0, 20.0)):
                index = slice(*layout[name])
                low, high = low.at[index].set(minimum), high.at[index].set(maximum)
        p0 = jnp.clip(p0, low, high)
    f = lambda p: nll(spec, inp, p, data, extra_sigma)  # noqa: E731
    grad, hess = jax.grad(f), jax.hessian(f)

    def body(state):
        p, val, lam, it, _ = state
        gradient = grad(p)
        free = unfixed
        boundary_ok = True
        if bounded:
            # A bound is active while the full score points uphill into the allowed interval.
            active = ((p == low) & (gradient > 0)) | ((p == high) & (gradient < 0))
            free = unfixed & ~active
            boundary_ok = jnp.all(~unfixed | (((p > low) | (gradient >= 0)) & ((p < high) | (gradient <= 0))))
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

        # For positive definite, unit-diagonal curvature, its largest eigenvalue is at most n.
        # Thus this inexpensive check only skips points whose decrement already exceeds tol.
        near = jnp.vdot(grad_scaled, grad_scaled) <= 2.0 * n * tol
        done, saddle, downhill = jax.lax.cond(
            near, inspect_curvature, lambda _: (False, False, jnp.zeros_like(g)), None)
        done = jnp.isfinite(val) & done & boundary_ok

        def feasible(parameters):
            return jnp.clip(parameters, low, high) if bounded else parameters

        def escape_saddle(_):
            # At a stationary saddle the Newton direction vanishes. Probe both signs
            # of negative curvature and accept a feasible, strictly lower NLL only.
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
    p, val, _, it, done = jax.lax.while_loop(cond, body, state)
    if return_info:
        return p, val, done, {
            "fixed_unidentifiable": unidentifiable,
            "mu_structural_lower_bound": struct_mu_lb,
            "has_mu_structural_lower_bound": has_struct_mu_lb,
        }
    return p, val, done


def asimov_data(spec, inp, mu=1.0):
    nu, _, _ = predict(spec, inp, nominal_params(spec, mu))
    return nu


def significance(spec, inp_live, inp_fixed):
    """Asimov discovery significance Z_A = sqrt(2 (NLL(mu=0, profiled) - NLL(nominal))) on the
    model Asimov data. inp_live carries the gradients, inp_fixed = stop_gradient(inp_live) is used
    for the fit (envelope theorem)."""
    data_fixed = asimov_data(spec, inp_fixed)
    p_hat, _, ok = minimise(spec, inp_fixed, data_fixed, nominal_params(spec, 0.0), fixed_mu=0.0)
    p_hat = jax.lax.stop_gradient(p_hat)
    data = asimov_data(spec, inp_live)
    q0 = 2.0 * (nll(spec, inp_live, p_hat, data) - nll(spec, inp_live, nominal_params(spec, 1.0), data))
    return jnp.sqrt(jnp.maximum(q0, 1e-12)), ok & inp_fixed["tfmc_ok"] & inp_fixed["qcd_regions_ok"]


def _nested_nll(null_value, free_value):
    """The free minimum must be at least as good as its feasible null, up to float64 roundoff."""
    scale = jnp.maximum(1.0, jnp.maximum(jnp.abs(null_value), jnp.abs(free_value)))
    roundoff = 32 * jnp.finfo(jnp.float64).eps * scale
    return jnp.isfinite(null_value) & jnp.isfinite(free_value) & (free_value - null_value <= roundoff)


def _local_spurious_profiles(constrained, released, nominal, i_mu):
    """Original soft-training search with recovery of inverted accepted likelihood pairs."""
    def better(candidate, incumbent):
        return candidate[2] & jnp.isfinite(candidate[1]) & (~incumbent[2] | (candidate[1] < incumbent[1]))

    null = constrained(nominal, 0.0)
    signal = released(null[0])
    first_release = signal
    initial_mu = signal[0][i_mu]
    check_edge = (initial_mu == SPURIOUS_MU_RANGE[0]) | (initial_mu == SPURIOUS_MU_RANGE[1])

    def check_boundary(_):
        # The same boundary can have several nuisance minima. Independently profile that
        # fixed mu from nominal nuisances, then release it to verify the full bounded KKT fit.
        edge = constrained(nominal, initial_mu)
        promising = jnp.isfinite(edge[1]) & (~signal[2] | (edge[1] < signal[1]))
        alternate = jax.lax.cond(promising, lambda _: released(edge[0]), lambda _: signal, None)
        improved = promising & better(alternate, signal)

        def reprofile(_):
            reverse_null = constrained(alternate[0], 0.0)
            improved_null = better(reverse_null, null)

            def confirm(_):
                final_signal = released(reverse_null[0])
                best = jax.lax.cond(better(final_signal, alternate), lambda _: final_signal, lambda _: alternate, None)
                return reverse_null, best

            best_null, best_signal = jax.lax.cond(improved_null, confirm, lambda _: (null, alternate), None)
            return best_null, best_signal, improved_null

        best_null, best_signal, improved_null = jax.lax.cond(improved, reprofile, lambda _: (null, signal, False), None)
        return best_null, best_signal, improved, improved_null

    null, signal, improved_edge, improved_null = jax.lax.cond(
        check_edge, check_boundary, lambda _: (null, signal, False, False), None)
    inverted = null[2] & signal[2] & ~_nested_nll(null[1], signal[1])

    def repair_order(_):
        # A boundary solution can pass KKT while lying above the already feasible null.
        # Continue the original release, which may have reached a lower basin before its iteration limit.
        continued = released(first_release[0])
        best_signal = jax.lax.cond(better(continued, signal), lambda _: continued, lambda _: signal, None)
        # Even an uncertified iterate can seed a fit. Only certified solutions enter either minimum.
        seed = jnp.where(jnp.isfinite(continued[1]) & (continued[1] < signal[1]), continued[0], best_signal[0])
        reverse_null = constrained(seed, 0.0)
        best_null = jax.lax.cond(better(reverse_null, null), lambda _: reverse_null, lambda _: null, None)
        confirmed = released(best_null[0])
        best_signal = jax.lax.cond(better(confirmed, best_signal), lambda _: confirmed, lambda _: best_signal, None)
        return best_null, best_signal

    null, signal = jax.lax.cond(inverted, repair_order, lambda _: (null, signal), None)
    return null, signal, {"spurious_boundary_checked": check_edge, "spurious_boundary_improved": improved_edge,
                          "spurious_reverse_null_improved": improved_null, "spurious_order_repair_attempted": inverted}


def _paired_spurious_profiles(constrained, released, nominal, i_mu, mu_low=None):
    """Search both hypotheses on a fixed hard template and exchange their fitted nuisance values."""
    low = SPURIOUS_MU_RANGE[0] if mu_low is None else mu_low
    high = SPURIOUS_MU_RANGE[1]
    missing = (nominal, jnp.asarray(jnp.inf, nominal.dtype), jnp.asarray(False))

    def retain(best, candidate):
        use = candidate[2] & jnp.isfinite(candidate[1]) & (~best[2] | (candidate[1] < best[1]))
        return jax.tree.map(lambda a, b: jnp.where(use, b, a), best, candidate)

    def lowest_point(best, candidate):
        use = jnp.isfinite(candidate[1]) & (candidate[1] < best[1])
        return jnp.where(use, candidate[0], best[0]), jnp.where(use, candidate[1], best[1])

    first_null = constrained(nominal, 0.0)

    def search(i, state):
        best_null, best_signal, null_point, signal_point = state
        # Use the fitted null, the nominal nuisance values at mu=0 and both endpoints,
        # and the independently profiled endpoints. Every start uses the same templates.
        mu = jnp.where((i == 2) | (i == 4), low, jnp.where((i == 3) | (i == 5), high, 0.0))
        start = jnp.where(i == 0, first_null[0], nominal.at[i_mu].set(mu))
        start = jax.lax.cond(i >= 4, lambda p: constrained(p, mu)[0], lambda p: p, start)
        candidate = released(start)
        signal_point = lowest_point(signal_point, candidate)
        candidate = jax.lax.cond(~candidate[2] & jnp.isfinite(candidate[1]),
                                 lambda p: released(p), lambda _: candidate, candidate[0])
        best_signal = retain(best_signal, candidate)
        signal_point = lowest_point(signal_point, candidate)

        # A finite iterate can seed either fit. Acceptance always requires the actual
        # hypothesis's EDM, positive curvature, feasibility and (for free mu) KKT checks.
        reverse = constrained(candidate[0], 0.0)
        best_null = retain(best_null, reverse)
        null_point = lowest_point(null_point, reverse)
        confirmed = released(reverse[0])
        return best_null, retain(best_signal, confirmed), null_point, lowest_point(signal_point, confirmed)

    null, signal, null_point, signal_point = jax.lax.fori_loop(
        0, 6, search, (retain(missing, first_null), missing, lowest_point(missing[:2], first_null), missing[:2]))

    # A stopped iterate below the best certified NLL is evidence that the search is
    # incomplete. Resume it, then reverse from the best free basin and release once more.
    def unresolved(best, point):
        tolerance = 1e-9 + 32 * jnp.finfo(nominal.dtype).eps * jnp.maximum(1., jnp.abs(point[1]))
        return jnp.isfinite(point[1]) & (~best[2] | (point[1] < best[1] - tolerance))

    def resume(best, point, fit):
        def retry(_):
            candidate = fit(point[0])
            return retain(best, candidate), lowest_point(point, candidate)
        return jax.lax.cond(unresolved(best, point), retry, lambda _: (best, point), None)

    null, null_point = resume(null, null_point, lambda p: constrained(p, 0.0))
    signal, signal_point = resume(signal, signal_point, released)

    def exchange(state):
        count, _, best_null, best_signal, null_point, signal_point = state
        reverse = constrained(best_signal[0], 0.0)
        best_null = retain(best_null, reverse)
        confirmation = released(best_null[0])
        next_signal = retain(best_signal, confirmation)
        # If the final release enters a lower free basin, reverse from that solution too.
        stable = ~unresolved(best_signal, next_signal[:2])
        return (count + 1, stable, best_null, next_signal, lowest_point(null_point, reverse),
                lowest_point(signal_point, confirmation))

    count, stable, null, signal, null_point, signal_point = jax.lax.while_loop(
        lambda state: (state[0] < 6) & ~state[1], exchange, (0, False, null, signal, null_point, signal_point))
    covered = stable & ~unresolved(null, null_point) & ~unresolved(signal, signal_point)
    return null, signal, {"spurious_paired_search_ok": covered, "spurious_pair_exchanges": count}


def spurious_signal(spec, inp_live, inp_fixed, truth_live, truth_fixed, truth_sigma, *, return_deviance=False,
                    return_fit_status=False, paired=False):
    """Fit the S+B model to background-only truth with its QCD MC uncertainty. The hard-template
    paired search uses independent bounded starts and refits both hypotheses across basins.
    Return signed Z, mu_hat and convergence, with optional saturated deviance and fit diagnostics."""
    layout, _ = param_layout(spec)
    i_mu = layout["mu"][0]
    nominal = nominal_params(spec, 0.0)

    has_struct_mu_lb, struct_mu_lb = _structural_mu_lower_bound(spec, inp_fixed, truth_sigma)
    mu_low_eff = jnp.maximum(SPURIOUS_MU_RANGE[0], struct_mu_lb)
    unidentifiable = (_structural_unidentifiable_mask(spec, inp_fixed, fixed_mu=0.0) |
                      _structural_unidentifiable_mask(spec, inp_fixed, fixed_mu=None))

    def constrained(start, mu):
        return minimise(spec, inp_fixed, truth_fixed, start, fixed_mu=mu, extra_sigma=truth_sigma, max_iter=240)

    def released(start):
        return minimise(spec, inp_fixed, truth_fixed, start, mu_bounds=(mu_low_eff, SPURIOUS_MU_RANGE[1]),
                        extra_sigma=truth_sigma, max_iter=240)

    if paired:
        null, signal, checks = _paired_spurious_profiles(constrained, released, nominal, i_mu, mu_low=mu_low_eff)
    else:
        null, signal, checks = _local_spurious_profiles(constrained, released, nominal, i_mu)
    p0, _, ok0 = null
    p1, _, ok1 = signal
    p1, p0 = jax.lax.stop_gradient(p1), jax.lax.stop_gradient(p0)
    background_nll = nll(spec, inp_live, p0, truth_live, truth_sigma)
    signal_nll = nll(spec, inp_live, p1, truth_live, truth_sigma)
    q = 2.0 * (background_nll - signal_nll)
    order_ok = _nested_nll(background_nll, signal_nll)
    mu_hat = p1[i_mu]
    fit_ok = ok0 & ok1 & order_ok & inp_fixed["tfmc_ok"] & inp_fixed["qcd_regions_ok"] & checks.get(
        "spurious_paired_search_ok", True)
    signed_z = jnp.where(order_ok, jnp.sign(mu_hat) * jnp.sqrt(jnp.maximum(q, 1e-12)), jnp.nan)
    result = signed_z, mu_hat, fit_ok
    if return_deviance:
        result = (*result, jax.lax.stop_gradient(2.0 * jnp.maximum(background_nll, 0.0)))
    if return_fit_status:
        at_bound = (mu_hat == SPURIOUS_MU_RANGE[0]) | (mu_hat == SPURIOUS_MU_RANGE[1])
        at_struct_bound = has_struct_mu_lb & (mu_hat == struct_mu_lb)
        result = (*result, {"spurious_null_fit_ok": ok0, "spurious_free_fit_ok": ok1,
                            "spurious_order_ok": order_ok, "spurious_raw_q": jax.lax.stop_gradient(q),
                            "spurious_mu_at_bound": at_bound,
                            "mu_structural_lower_bound": struct_mu_lb,
                            "spurious_mu_at_structural_bound": at_struct_bound,
                            "fixed_unidentifiable": unidentifiable, **checks})
    return result


def numpy_tree(tree):
    return jax.tree_util.tree_map(lambda a: np.asarray(a), tree)
