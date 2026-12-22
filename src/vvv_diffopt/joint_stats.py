"""Multi-channel correlated profile-likelihood fitter and window QCD closure diagnostics.

Builds the unified Combine-equivalent likelihood across multiple hadronic categories sharing
the configured global nuisance parameters (lumi, trigger, background xsec, pileup, theory,
jet variations) while retaining category-specific fail-QCD bin parameters, SR transfer factors,
TF_MC polynomial shifts, per-category VV mcnorm nuisances, and Barlow-Beeston-lite parameters.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import objective as vobj
from vvv_diffopt import stats

jax.config.update("jax_enable_x64", True)


def _canonical_nuisance_name(category, raw_name):
    """Map category-local mcnorm_<sr>_vv rows to unique names while keeping global nuisances shared."""
    if raw_name.startswith("mcnorm_"):
        return f"mcnorm_{category}_{raw_name[len('mcnorm_'):]}"
    return raw_name


@dataclass(frozen=True)
class JointModelSpec:
    """Static layout for a simultaneous fit of multiple categories."""

    categories: tuple[str, ...]
    specs: tuple[stats.ModelSpec, ...]
    shared_lnn_names: tuple[str, ...]
    cat_theta_indices: tuple[tuple[int, ...], ...]
    qcd_bounds: bool

    @property
    def n_categories(self):
        return len(self.categories)


def build_joint_spec(categories, specs):
    """Unify nuisance indexing across categories so global nuisances share one theta coordinate."""
    if len(categories) != len(specs) or not categories:
        raise ValueError("Provide non-empty matching sequences of category names and ModelSpecs")
    qcd_bounds = bool(specs[0].qcd_bounds)
    if any(bool(sp.qcd_bounds) != qcd_bounds for sp in specs):
        raise ValueError("All categories in a joint fit must share the same qcd_bounds setting")

    shared_names = []
    seen = {}
    cat_theta = []
    for cat, sp in zip(categories, specs):
        idx = []
        for raw_name in sp.lnn_names:
            cname = _canonical_nuisance_name(cat, raw_name)
            if cname not in seen:
                seen[cname] = len(shared_names)
                shared_names.append(cname)
            idx.append(seen[cname])
        cat_theta.append(tuple(idx))

    return JointModelSpec(
        categories=tuple(categories),
        specs=tuple(specs),
        shared_lnn_names=tuple(shared_names),
        cat_theta_indices=tuple(cat_theta),
        qcd_bounds=qcd_bounds,
    )


def joint_param_layout(jspec):
    """Parameter vector offsets for mu, shared theta, and per-category (u, v, c, beta)."""
    sizes = [("mu", 1), ("theta", len(jspec.shared_lnn_names))]
    for i, sp in enumerate(jspec.specs):
        sizes.extend([
            (f"u_{i}", sp.n_bins),
            (f"v_{i}", sp.n_sr),
            (f"c_{i}", sp.tfmc_order),
            (f"beta_{i}", sp.n_regions * sp.n_bins),
        ])
    out, offset = {}, 0
    for name, n in sizes:
        out[name] = (offset, offset + n)
        offset += n
    return out, offset


def joint_nominal_params(jspec, mu=1.0):
    """Nominal starting parameter vector for the joint likelihood."""
    layout, n = joint_param_layout(jspec)
    p = jnp.zeros(n, dtype=jnp.float64)
    if jspec.qcd_bounds:
        for i in range(jspec.n_categories):
            p = p.at[slice(*layout[f"u_{i}"])].set(1.0).at[slice(*layout[f"v_{i}"])].set(1.0)
    return p.at[layout["mu"][0]].set(mu)


def _cat_param_vector(jspec, layout, p, cat_idx):
    """Assemble the single-category parameter vector expected by stats.predict."""
    mu = p[layout["mu"][0]:layout["mu"][0] + 1]
    theta_all = p[layout["theta"][0]:layout["theta"][1]]
    theta_cat = theta_all[jnp.asarray(jspec.cat_theta_indices[cat_idx], dtype=jnp.int32)] if jspec.cat_theta_indices[cat_idx] else jnp.zeros(0, dtype=p.dtype)
    return jnp.concatenate([
        mu,
        theta_cat,
        p[slice(*layout[f"u_{cat_idx}"])],
        p[slice(*layout[f"v_{cat_idx}"])],
        p[slice(*layout[f"c_{cat_idx}"])],
        p[slice(*layout[f"beta_{cat_idx}"])],
    ])


def _poisson_and_local_constraint(sp, inp, p_cat, data, extra_sigma=None):
    """Poisson deviance + per-category beta/unused-u constraints (excluding shared theta)."""
    q = stats.split(sp, p_cat)
    nu, _, _ = stats.predict(sp, inp, p_cat, extra_sigma)
    mask = inp["used"][None, :]
    valid = (nu > 0) & jnp.isfinite(nu) & (data >= 0) & jnp.isfinite(data)
    mean = jnp.where(mask & valid, nu, 1.0)
    d = jnp.where(mask & valid, data, 0.0)
    observed = jnp.where(d > 0, d, 1.0)
    diff = mean - observed
    close = jnp.abs(diff) <= 0.5 * observed
    delta = jnp.where(close, diff, 0.0) / observed
    series = delta ** 2 * (0.5 + delta * (-1 / 3 + delta * (1 / 4 + delta * (-1 / 5 + delta / 6))))
    local = observed * jnp.where(jnp.abs(delta) < 1e-3, series, delta - jnp.log1p(delta))
    distant = diff - observed * (jnp.log(mean) - jnp.log(observed))
    term = jnp.where(d > 0, jnp.where(close, local, distant), mean)
    unused_u = jnp.where(inp["used"], 0.0, q["u"] - float(sp.qcd_bounds))
    local_constraint = 0.5 * (jnp.sum(q["beta"] ** 2) + jnp.sum(unused_u ** 2))
    value = jnp.where(mask, term, 0.0).sum() + local_constraint
    return jnp.where(jnp.all(~mask | valid), value, jnp.inf)


def joint_nll(jspec, inps, p, datas, extra_sigmas=None):
    """Total Poisson NLL summed over categories plus one shared Gaussian penalty on shared theta."""
    layout, _ = joint_param_layout(jspec)
    theta = p[slice(*layout["theta"])]
    total = 0.5 * jnp.sum(theta ** 2)
    for i, sp in enumerate(jspec.specs):
        p_cat = _cat_param_vector(jspec, layout, p, i)
        es = None if extra_sigmas is None else extra_sigmas[i]
        total = total + _poisson_and_local_constraint(sp, inps[i], p_cat, datas[i], es)
    return total


def joint_minimise(jspec, inps, datas, p0, fixed_mu=None, extra_sigmas=None, max_iter=80, tol=1e-9, mu_bounds=None):
    """Damped Newton fit with curvature scaling and bounded KKT active-set handling."""
    layout, n = joint_param_layout(jspec)
    i_mu = layout["mu"][0]
    unfixed = jnp.ones(n, dtype=bool)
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

    f = lambda p: joint_nll(jspec, inps, p, datas, extra_sigmas)  # noqa: E731
    grad, hess = jax.grad(f), jax.hessian(f)

    def body(state):
        p, val, lam, it, _ = state
        gradient = grad(p)
        free = unfixed
        boundary_ok = True
        if bounded:
            active = ((p == low) & (gradient > 0)) | ((p == high) & (gradient < 0))
            free = unfixed & ~active
            boundary_ok = jnp.all(((p > low) | (gradient >= 0)) & ((p < high) | (gradient <= 0)))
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

        near = jnp.vdot(grad_scaled, grad_scaled) <= 2.0 * n * tol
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


def joint_asimov_data(jspec, inps, mu=1.0):
    """Per-category Asimov pseudodata vectors at nominal parameters and signal strength mu."""
    return tuple(stats.asimov_data(sp, inp, mu) for sp, inp in zip(jspec.specs, inps))


def joint_significance(jspec, inps_live, inps_fixed, *, max_iter=80):
    """Simultaneous 3-channel Asimov discovery significance with envelope-theorem gradients."""
    datas_fixed = joint_asimov_data(jspec, inps_fixed, mu=1.0)
    p_hat, _, ok = joint_minimise(
        jspec, inps_fixed, datas_fixed, joint_nominal_params(jspec, 0.0), fixed_mu=0.0, max_iter=max_iter
    )
    p_hat = jax.lax.stop_gradient(p_hat)
    datas_live = joint_asimov_data(jspec, inps_live, mu=1.0)
    nll0 = joint_nll(jspec, inps_live, p_hat, datas_live)
    nll1 = joint_nll(jspec, inps_live, joint_nominal_params(jspec, 1.0), datas_live)
    q0 = 2.0 * (nll0 - nll1)
    all_ok = ok
    for inp_f in inps_fixed:
        all_ok = all_ok & inp_f["tfmc_ok"] & inp_f["qcd_regions_ok"]
    return jnp.sqrt(jnp.maximum(q0, 1e-12)), all_ok


def window_qcd_closure_penalty(inp, T, S2, window_bins):
    """Normalized squared QCD mass-transfer discrepancy inside the SR mass window."""
    win = jnp.zeros(T.shape[2], dtype=bool).at[jnp.asarray(window_bins)].set(True) & inp["used"]
    obs = jnp.where(win[None, :], T[stats.QCD, 1:], 0.0).sum(axis=1)
    var = jnp.where(win[None, :], jnp.maximum(S2[stats.QCD, 1:], 0.0), 0.0).sum(axis=1)
    tf_win = jnp.where(win, inp["F"] * inp["shape"], 0.0).sum()
    pred = inp["n0"] * tf_win
    # Floor variance at max(1.0, pred) so empty bins never blow up while real sculpting is penalized.
    denom = jax.lax.stop_gradient(jnp.maximum(var + jnp.maximum(pred, 0.0), 1.0))
    return jnp.mean(((obs - pred) ** 2) / denom)


def category_template_objective(categories, stats_by_cat, lays_by_cat, setups_by_cat, *,
                                include_spurious=True, include_window_closure=False,
                                paired=False, regularize=True):
    """Standard joint multi-category profile-likelihood objective from event statistics."""
    specs = []
    inps_live = []
    inps_mc = []
    Ts = []
    S2s = []
    nuisance_ok = jnp.asarray(True)
    for cat in categories:
        sp, inp, inp_mc, T, S2 = vobj.build_pair(stats_by_cat[cat], lays_by_cat[cat], setups_by_cat[cat])
        specs.append(sp)
        inps_live.append(inp)
        inps_mc.append(inp_mc)
        Ts.append(T)
        S2s.append(S2)
        nuisance_ok = nuisance_ok & inp["nuisance_inputs_ok"]

    jspec = build_joint_spec(categories, tuple(specs))
    inps_fixed = tuple(jax.tree_util.tree_map(jax.lax.stop_gradient, inp) for inp in inps_live)
    z_joint, z_ok = joint_significance(jspec, tuple(inps_live), inps_fixed)

    loss = -z_joint
    aux = {"joint_Z": z_joint, "joint_asimov_ok": z_ok, "nuisance_inputs_ok": nuisance_ok}
    all_ok = z_ok & nuisance_ok

    for cat, sp, inp, inp_mc, T, S2 in zip(categories, specs, inps_live, inps_mc, Ts, S2s):
        lay = lays_by_cat[cat]
        setup = setups_by_cat[cat]
        st_cat = stats_by_cat[cat]
        if include_spurious:
            fixed_mc = jax.tree_util.tree_map(jax.lax.stop_gradient, inp_mc)
            truth = T[1:stats.QCD].sum(axis=0) + T[stats.QCD]
            sig_truth = stats.sqrt_variance(S2[stats.QCD]).at[0].set(0.0)
            zs, mu_s, ok_s, _ = stats.spurious_signal(
                sp, inp_mc, fixed_mc, truth, jax.lax.stop_gradient(truth), jax.lax.stop_gradient(sig_truth),
                return_deviance=True, return_fit_status=False, paired=paired,
            )
            lam_spur = float(setup.get("lambda_spur", 1.0))
            loss = loss + lam_spur * (zs ** 2)
            all_ok = all_ok & ok_s
            aux[f"{cat}_Z_spur"] = zs
            aux[f"{cat}_mu_spur"] = mu_s
        if regularize and st_cat.get("data_T") is not None and float(setup.get("data_sb_support_weight", 0.0)) > 0.0:
            win_m = jnp.zeros(T.shape[2], dtype=bool).at[jnp.asarray(lay.window_bins)].set(True)
            sb_m = inp["used"] & (~win_m)
            ewk_sb = jnp.where(sb_m[None, :], T[1:stats.QCD, 1:].sum(axis=0), 0.0)
            data_sb_sr = jnp.maximum(jnp.where(sb_m[None, :], st_cat["data_T"][1:], 0.0) - ewk_sb, 0.0).sum(axis=1)
            min_sb_y = max(float(setup.get("data_sb_min_yield", 0.0)), 1e-6)
            sb_shortfall = jnp.maximum(1.0 - data_sb_sr / min_sb_y, 0.0)
            sb_pen = jnp.mean(sb_shortfall ** 2)
            loss = loss + float(setup["data_sb_support_weight"]) * sb_pen
            aux[f"{cat}_data_sb_support_pen"] = sb_pen
            aux[f"{cat}_min_data_sb_yield"] = jnp.min(data_sb_sr)
        if regularize and lay.qcd_shape_closure and "Cq" in st_cat:
            yields, cov = vobj.qcd_shape_moments(T, st_cat["Cq"], lay, inp["used"])
            shape, shape_ok = vobj.shared_qcd_shape(yields, cov)
            loss = loss + float(setup.get("qcd_shape_weight", 0.0)) * shape
            aux[f"{cat}_qcd_shape_chi2"] = shape
            all_ok = all_ok & shape_ok
        wc = jax.lax.stop_gradient(window_qcd_closure_penalty(inp, T, S2, lay.window_bins))
        aux[f"{cat}_window_closure"] = wc
        if include_window_closure:
            lam_wc = float(setup.get("lambda_window_closure", 0.0))
            loss = loss + lam_wc * wc
        qcd = jax.lax.stop_gradient(jnp.where(inp["used"][None, :], T[stats.QCD], 0.0))
        aux[f"{cat}_js_pass_fail"] = vobj.jensen_shannon(qcd[1:].sum(axis=0), qcd[0])
        aux[f"{cat}_pass_signal"] = T[stats.SIGNAL, 1:].sum()
        aux[f"{cat}_pass_background"] = T[1:, 1:].sum()

    aux["fit_ok"] = all_ok
    return loss, aux
