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
- MC statistics: one Barlow-Beeston-lite parameter per bin on the summed MC yield (autoMCStats with
  every bin above the threshold), Gaussian constrained.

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
TINY = 1e-12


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


def fit_tfmc(A, A2, F, F2, x, used, order, gn_steps=30):
    """TF_MC = exp(c0 + c1 x + ... + ck x^k) fitted to R = A / F (weighted least squares of ln R,
    then Gauss-Newton on the chi2 of R), as vvv.background.qcd_massfit.fit_tfmc. Differentiable in
    A, F; bins outside `used` (no fail QCD MC) or without pass QCD MC get zero weight."""
    Fs = jnp.where(used, F, 1.0)
    r = A / Fs
    var = A2 / Fs ** 2 + r ** 2 * F2 / Fs ** 2
    ok = used & (A > 0) & (var > 0)
    X = jnp.stack([x ** k for k in range(order + 1)], axis=1)
    rs = jnp.where(ok, r, 1.0)
    vs = jnp.where(ok, var, 1.0)
    wl = jnp.where(ok, rs ** 2 / vs, 0.0)
    Xw = X * jnp.sqrt(wl)[:, None]
    beta = jnp.linalg.solve(Xw.T @ Xw, Xw.T @ (jnp.log(rs) * jnp.sqrt(wl)))

    def step(_, b):
        model = jnp.exp(X @ b)
        sw = jnp.where(ok, 1.0 / jnp.sqrt(vs), 0.0)
        J = (model * sw)[:, None] * X
        res = (rs - model) * sw
        return b + jnp.linalg.solve(J.T @ J, J.T @ res)

    beta = jax.lax.fori_loop(0, gn_steps, step, beta)
    shape = jnp.exp(X[:, 1:] @ beta[1:]) if order > 0 else jnp.ones_like(F)
    return shape, beta


# --------------------------------------------------------------------------- the model


@dataclass(frozen=True)
class ModelSpec:
    """Static layout of one category's likelihood."""

    n_regions: int  # K + 1 (fail + K SRs)
    n_bins: int  # mass bins of the fit range
    tfmc_order: int
    lnn_names: tuple  # names of the lnN nuisances (order of the kappa arrays)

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


def nominal_params(spec, mu=1.0):
    layout, n = param_layout(spec)
    p = jnp.zeros(n)
    return p.at[layout["mu"][0]].set(mu)


def split(spec, p):
    layout, _ = param_layout(spec)
    return {k: p[a:b] for k, (a, b) in layout.items()}


def prepare_inputs(spec, T, S2, kappa_up, kappa_down, edges, used=None):
    """Static inputs of the prediction from the (soft or hard) templates.

    T, S2: [process, region, bin] sums of w and w^2 (process order PROCESSES; T[QCD] is the QCD MC);
    kappa_up / kappa_down: [lnN, process, region, bin] lnN kappas (1 where a nuisance does not act;
    region 0 is ignored: the lnN rows act on the pass bins only);
    used: bins with QCD MC in the fail region (default F > 0)."""
    T = jnp.maximum(T, 0.0)
    F, F2 = T[QCD, 0], S2[QCD, 0]
    A, A2 = T[QCD, 1:].sum(axis=0), S2[QCD, 1:].sum(axis=0)
    if used is None:
        used = jax.lax.stop_gradient(F) > 0
    centres = 0.5 * (edges[:-1] + edges[1:])
    lo = jnp.min(jnp.where(used, centres, jnp.inf))
    hi = jnp.max(jnp.where(used, centres, -jnp.inf))
    x = 2.0 * (centres - lo) / (hi - lo) - 1.0
    shape, _ = fit_tfmc(A, A2, F, F2, x, used, spec.tfmc_order)
    qcd_sr = jnp.where(used[None, :], T[QCD, 1:], 0.0).sum(axis=1)
    n0 = qcd_sr / jnp.where(used, F * shape, 0.0).sum()
    # MC statistical uncertainty per bin: the MC processes everywhere (the fitted QCD has none)
    sigma_mc = jnp.sqrt(jnp.maximum(S2[:QCD].sum(axis=0), 0.0))
    return {"T": T, "F": F, "shape": shape, "n0": n0, "x": x, "used": used, "sigma_mc": sigma_mc,
            "log_up": jnp.log(kappa_up), "log_down": jnp.log(kappa_down)}


def predict(spec, inp, p):
    """Expected yields [region, bin] and the per-process MC part [process, region, bin]."""
    q = split(spec, p)
    theta = q["theta"]
    # lnN factors per (process, region, bin): pass regions only
    log_f = smooth_log_kappa(theta[:, None, None, None], inp["log_up"], inp["log_down"]).sum(axis=0)
    log_f = log_f.at[:, 0].set(0.0)
    mc = inp["T"][:QCD] * jnp.exp(log_f[:QCD])
    mc = mc.at[SIGNAL].multiply(q["mu"][0])
    qcdF = jnp.exp(q["u"])
    poly = sum(q["c"][k] * inp["x"] ** (k + 1) for k in range(spec.tfmc_order)) if spec.tfmc_order else 0.0
    qcd_fail = qcdF * inp["F"]
    qcd_pass = (qcdF * inp["F"] * inp["shape"] * jnp.exp(poly))[None, :] * (jnp.exp(q["v"]) * inp["n0"])[:, None]
    qcd = jnp.concatenate([qcd_fail[None, :], qcd_pass], axis=0)
    beta = q["beta"].reshape(spec.n_regions, spec.n_bins)
    nu = mc.sum(axis=0) + qcd + beta * inp["sigma_mc"]
    return nu, mc, qcd


def nll(spec, inp, p, data, extra_sigma=None):
    """Poisson NLL over the used bins (constants dropped) + Gaussian constraints of the lnN and
    BB-lite parameters. extra_sigma [region, bin] adds an uncertainty of the data template itself
    (the MC statistics of the QCD truth in the spurious-signal test), on the same BB-lite parameter."""
    q = split(spec, p)
    nu, _, _ = predict(spec, inp, p)
    if extra_sigma is not None:
        beta = q["beta"].reshape(spec.n_regions, spec.n_bins)
        nu = nu + beta * (jnp.sqrt(inp["sigma_mc"] ** 2 + extra_sigma ** 2) - inp["sigma_mc"])
    mask = jnp.broadcast_to(inp["used"][None, :], nu.shape)
    nu_safe = jnp.where(mask, jnp.maximum(nu, TINY), 1.0)
    d = jnp.where(mask, data, 0.0)
    term = jnp.where(mask, nu_safe - d * jnp.log(nu_safe), 0.0)
    # Gaussian constraints; the BB-lite and qcdF parameters of unused bins enter nothing else and
    # are held at 0 by their constraint (they do not change the profiled NLL).
    unused_u = jnp.where(inp["used"], 0.0, q["u"])
    constraint = 0.5 * (jnp.sum(q["theta"] ** 2) + jnp.sum(q["beta"] ** 2) + jnp.sum(unused_u ** 2))
    return term.sum() + constraint


# --------------------------------------------------------------------------- fits


def minimise(spec, inp, data, p0, fixed_mu=None, extra_sigma=None, max_iter=60, tol=1e-9):
    """Damped Newton minimisation of the NLL in all parameters (mu fixed to fixed_mu if given).
    Returns (p_hat, nll_hat, converged)."""
    layout, n = param_layout(spec)
    i_mu = layout["mu"][0]
    free = jnp.ones(n, dtype=bool)
    if fixed_mu is not None:
        free = free.at[i_mu].set(False)
        p0 = p0.at[i_mu].set(fixed_mu)
    f = lambda p: nll(spec, inp, p, data, extra_sigma)  # noqa: E731
    grad, hess = jax.grad(f), jax.hessian(f)

    def body(state):
        p, val, lam, it, _ = state
        g = jnp.where(free, grad(p), 0.0)
        H = hess(p)
        H = jnp.where(free[:, None] & free[None, :], H, jnp.eye(n))
        step = -jnp.linalg.solve(H + lam * jnp.eye(n), g)
        trial = p + step
        tv = f(trial)
        better = jnp.isfinite(tv) & (tv <= val)
        p_new = jnp.where(better, trial, p)
        v_new = jnp.where(better, tv, val)
        lam_new = jnp.where(better, lam * 0.3, lam * 10.0)
        done = better & (val - tv < tol) & (jnp.max(jnp.abs(g)) < 1e-4)
        return p_new, v_new, jnp.clip(lam_new, 1e-10, 1e10), it + 1, done

    def cond(state):
        return (state[3] < max_iter) & ~state[4]

    state = (p0, f(p0), jnp.asarray(1e-3), 0, False)
    p, val, _, it, done = jax.lax.while_loop(cond, body, state)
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
    return jnp.sqrt(jnp.maximum(q0, 1e-12)), ok


def spurious_signal(spec, inp_live, inp_fixed, truth_live, truth_fixed, truth_sigma):
    """Spurious-signal significance: the S+B model fitted to the background-only truth (MC
    backgrounds with the actual QCD MC in the pass regions; truth_* [region, bin]), with the truth's
    QCD MC statistics as extra per-bin uncertainty. Returns (signed Z, mu_hat, converged)."""
    layout, _ = param_layout(spec)
    p1, _, ok1 = minimise(spec, inp_fixed, truth_fixed, nominal_params(spec, 0.0), extra_sigma=truth_sigma)
    p0, _, ok0 = minimise(spec, inp_fixed, truth_fixed, nominal_params(spec, 0.0), fixed_mu=0.0,
                          extra_sigma=truth_sigma)
    p1, p0 = jax.lax.stop_gradient(p1), jax.lax.stop_gradient(p0)
    q = 2.0 * (nll(spec, inp_live, p0, truth_live, truth_sigma) - nll(spec, inp_live, p1, truth_live, truth_sigma))
    mu_hat = p1[layout["mu"][0]]
    return jnp.sign(mu_hat) * jnp.sqrt(jnp.maximum(q, 1e-12)), mu_hat, ok0 & ok1


def numpy_tree(tree):
    return jax.tree_util.tree_map(lambda a: np.asarray(a), tree)
