"""From events and region weights to the likelihood inputs, and the training objective.

Every quantity the likelihood needs is a sum over events of (weight x region weight x ...), so it is
accumulated chunk by chunk (`chunk_stats`); the loss is a function of the summed statistics
(`objective`), and the parameter gradient follows from a second pass of vector-Jacobian products with
the gradient of the loss with respect to the statistics (exact, since the statistics are additive).

Statistics per category (P processes, R = K + 1 regions, J mass bins, S samples, M weight ratios,
V jet variations):
  T, S2 [P, R, J]          sum w a_r, sum w2 a_r^2 per mass bin
  Ts [S, R, J]             per-sample sum w a_r (cross-section kappas per bin)
  Ywin, Y2win [P, R, M]    window sums of w a_r ratio_m and w2 (a_r ratio_m)^2 (pileup, theory)
  Yjet, Y2jet [V, P, R]    window sums of w a_r and w2 a_r^2 of the varied events
  TL, S2L [R, J]           VV in the loosened regions (smoothed VV pass templates)
  Cq [J, K, K]             optional observed QCD covariance of the soft SR weights

w and w2 carry the original event weight and its square, each multiplied once by the sampling and
fold exposure factors.

The nuisances, kappas and smoothing follow vvv.stats.datacards (massfit cards, "all" nuisances):
lumi and trigger on all MC processes, xsec per background process (box-yield-weighted sample
uncertainties per bin; none for the signal), theory_pdf (Hessian + alpha_s), theory_scale_<process>
(7-point envelope), theory_ps_isr/fsr, pileup, the jet variations; SR-window kappas applied to every
mass bin of the SR, with the n_eff < min_region_events fallback to the inclusive window; mcnorm of the
smoothed VV templates.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import stats
from vvv_diffopt.model import BoxNetwork, IntervalBoxNetwork

P = len(stats.PROCESSES)
PDF0, N_PDF, N_AS, N_SCALE, N_PS = 2, 101, 2, 9, 4  # ratio columns: pileup up/down, then the theory sets
SCALE_MEMBERS = (0, 1, 3, 4, 5, 7, 8)


@dataclass(frozen=True)
class Layout:
    n_regions: int
    n_bins: int
    n_samples: int
    n_ratios: int
    jet_variations: tuple  # ("jes_up", "jes_down", ...) in up/down pairs
    window_bins: tuple  # mass bins of the SR window
    theory: bool
    smooth_vv: float  # loosening factor of the VV templates (0: no smoothing)
    qcd_shape_closure: bool = False
    qcd_support: bool = False


def region_partition(net, X, tau, hard, smooth=0.0):
    """Return the selection and optional VV shape weights for any supported region head."""
    if isinstance(net, (BoxNetwork, IntervalBoxNetwork)):
        return net.partition(X, tau, hard, smooth)
    logits = net.region_logits(X)
    if hard:
        weights = jax.nn.one_hot(jnp.argmax(logits, axis=1), logits.shape[1], dtype=logits.dtype)
    else:
        weights = jax.nn.softmax(logits / tau, axis=1)
    loosened = loose_weights_from_logits(logits, tau, hard, smooth) if smooth else None
    return weights, loosened


def region_weights(net, X, tau, hard):
    return region_partition(net, X, tau, hard)[0]


def loose_weights(net, X, tau, hard, factor):
    return region_partition(net, X, tau, hard, factor)[1]


def loose_weights_from_logits(logits, tau, hard, factor):
    """VV loosened regions: region r's logit raised by log(factor) (the analogue of an SR box loosened by
    factor), restricted to events outside the other SRs (fail or region r), for r = 1..K."""
    R = logits.shape[1]
    bonus = jnp.log(jnp.asarray(factor, dtype=logits.dtype)) * jnp.eye(R, dtype=logits.dtype)[1:]
    boosted = logits[:, None, :] + bonus[None, :, :]  # [N, K, R]
    if hard:
        own = jnp.argmax(logits, axis=1)
        sel = (jnp.argmax(boosted, axis=2) == jnp.arange(1, R)[None, :])
        allowed = (own[:, None] == 0) | (own[:, None] == jnp.arange(1, R)[None, :])
        return (sel & allowed).astype(jnp.float32)
    a = jax.nn.softmax(logits / tau, axis=1)
    pr = jax.nn.softmax(boosted / tau, axis=2)[:, jnp.arange(R - 1), jnp.arange(1, R)]  # [N, K]
    others = a[:, 1:].sum(axis=1, keepdims=True) - a[:, 1:]
    return pr * (1.0 - others)


def nominal_chunk_stats(net, chunk, tau, hard, lay):
    """Additive statistics of a chunk of nominal events."""
    a, loose = region_partition(net, chunk["X"], tau, hard, lay.smooth_vv)
    w = chunk["w"]
    wa = w[:, None] * a  # [N, R]
    w2a = chunk["w2"][:, None] * a ** 2
    J = lay.n_bins
    idx_p = chunk["proc"].astype(jnp.int32) * J + chunk["mbin"].astype(jnp.int32)
    T = jax.ops.segment_sum(wa, idx_p, num_segments=P * J).reshape(P, J, -1).transpose(0, 2, 1)
    S2 = jax.ops.segment_sum(w2a, idx_p, num_segments=P * J).reshape(P, J, -1).transpose(0, 2, 1)
    idx_s = chunk["sample"].astype(jnp.int32) * J + chunk["mbin"].astype(jnp.int32)
    Ts = jax.ops.segment_sum(wa, idx_s, num_segments=lay.n_samples * J).reshape(lay.n_samples, J, -1)
    Ts = Ts.transpose(0, 2, 1)
    inwin = jnp.isin(chunk["mbin"], jnp.asarray(lay.window_bins))
    waw = wa * inwin[:, None]
    ratios = chunk["ratios"][:, None, :]
    contrib = waw[:, :, None] * ratios  # [N, R, M]
    contrib2 = (w2a * inwin[:, None])[:, :, None] * ratios ** 2
    N = contrib.shape[0]
    Ywin = jax.ops.segment_sum(contrib.reshape(N, -1), chunk["proc"].astype(jnp.int32), num_segments=P)
    Y2win = jax.ops.segment_sum(contrib2.reshape(N, -1), chunk["proc"].astype(jnp.int32), num_segments=P)
    out = {"T": T, "S2": S2, "Ts": Ts, "Ywin": Ywin.reshape(P, lay.n_regions, -1),
           "Y2win": Y2win.reshape(P, lay.n_regions, -1)}
    if lay.qcd_shape_closure or lay.qcd_support:
        qcd_w = jnp.where(chunk["proc"][:, None] == stats.QCD, wa[:, 1:], 0.0)
        products = qcd_w[:, :, None] * qcd_w[:, None, :]
        out["Cq"] = jax.ops.segment_sum(products, chunk["mbin"].astype(jnp.int32), num_segments=J)
    if lay.smooth_vv:
        is_vv = (chunk["proc"] == 2).astype(wa.dtype)
        wb = (w * is_vv)[:, None] * loose
        mb = chunk["mbin"].astype(jnp.int32)
        TL = jax.ops.segment_sum(wb, mb, num_segments=J).T  # [K, J]
        w2b = (chunk["w2"] * is_vv)[:, None] * loose ** 2
        S2L = jax.ops.segment_sum(w2b, mb, num_segments=J).T
        out["TL"], out["S2L"] = TL, S2L
    return out


def add_fail_base_stats(st, base_stats):
    """Add constant out-of-envelope fail-region (region 0) moments in float64."""
    if base_stats is None:
        return st
    out = dict(st)
    for key in ("T", "S2", "Ts", "Ywin", "Y2win"):
        if key in base_stats and key in out:
            out[key] = out[key].at[:, 0, :].add(jnp.asarray(base_stats[key], dtype=jnp.float64))
    for key in ("Yjet", "Y2jet"):
        if key in base_stats and key in out:
            out[key] = out[key].at[:, :, 0].add(jnp.asarray(base_stats[key], dtype=jnp.float64))
    return out


def jet_chunk_stats(net, chunk, tau, hard, lay, v):
    """Window sums of a chunk of events of jet variation v."""
    a = region_weights(net, chunk["X"], tau, hard)
    inwin = jnp.isin(chunk["mbin"], jnp.asarray(lay.window_bins))
    wa = (chunk["w"] * inwin)[:, None] * a
    w2a = (chunk["w2"] * inwin)[:, None] * a ** 2
    Y = jax.ops.segment_sum(wa, chunk["proc"].astype(jnp.int32), num_segments=P)  # [P, R]
    Y2 = jax.ops.segment_sum(w2a, chunk["proc"].astype(jnp.int32), num_segments=P)
    V = len(lay.jet_variations)
    return {"Yjet": jnp.zeros((V, P, lay.n_regions)).at[v].set(Y), "Y2jet": jnp.zeros((V, P, lay.n_regions)).at[v].set(Y2)}


# --------------------------------------------------------------------------- kappas


def _enough(s, w2, min_events):
    """n_eff = s^2 / sum w^2 >= min_events, decided on the detached sums (piecewise constant)."""
    s, w2 = jax.lax.stop_gradient(s), jax.lax.stop_gradient(w2)
    return (s > 0) & (w2 > 0) & (s * s >= min_events * w2)


def kappas(st, lay, process_info, xsec_unc, min_events, lumi_unc, trigger_unc, nuisances, active=None):
    """lnN names and kappa arrays [n, P, R, J] (up, down). Ratio kappas are SR-window ratios of merged
    process sums applied to every mass bin of the region; a region whose nominal or any used varied
    sum has n_eff < min_events takes the ratio of the inclusive window (all regions)."""
    R, J = lay.n_regions, lay.n_bins
    names, ups, downs = [], [], []
    one = jnp.ones((P, R, J))
    if active is None:
        active = jnp.ones((P, R), dtype=bool)
    is_mc = jnp.asarray([1.0, 1.0, 1.0, 1.0, 0.0])  # the fitted QCD carries no lnN rows

    def add(name, up, down):
        names.append(name)
        ups.append(up)
        downs.append(down)

    def per_region(values, procs):
        """[P, R] values for the processes procs (1 elsewhere) -> [P, R, J]."""
        sel = jnp.zeros(P, dtype=bool).at[jnp.asarray(procs)].set(True)[:, None] & active
        return jnp.broadcast_to(jnp.where(sel, values, 1.0)[:, :, None], (P, R, J))

    if "lumi" in nuisances:
        k = 1.0 + lumi_unc * is_mc[:, None, None] * one
        add("lumi", k, 1.0 / k)
    if "trigger" in nuisances:
        k = 1.0 + trigger_unc * is_mc[:, None, None] * one
        add("trigger", k, 1.0 / k)
    if "xsec" in nuisances:
        Ts = jnp.maximum(st["Ts"], 0.0)  # [S, R, J]
        for p in (1, 2, 3):  # backgrounds only: no cross-section row for the signal (scaled by r)
            idx = jnp.asarray(process_info["sample_index_of"][p])
            u = jnp.asarray([xsec_unc[s] for s in process_info["samples_of"][p]])
            ys = Ts[idx]
            if lay.smooth_vv and p == 2:  # smoothed template: weighted by the samples' box yields
                ys = ys.sum(axis=2, keepdims=True) * jnp.ones((1, 1, J))
            tot = ys.sum(axis=0)
            frac = (ys * u[:, None, None]).sum(axis=0) / jnp.where(tot > 0, tot, 1.0)
            frac = jnp.where(tot > 0, frac, 0.0)
            k = one.at[p].set(1.0 + frac)
            add(f"xsec_{stats.PROCESSES[p]}", k, 1.0 / k)

    nom, nom2 = st["Ywin_nom"], st["Y2win_nom"]  # [P, R]
    nom_inc = nom.sum(axis=1, keepdims=True)

    def ratios(varied, varied2):
        """[P, R, m] ratios varied / nominal with the inclusive fallback."""
        ok = _enough(nom, nom2, min_events)
        for m in range(varied.shape[2]):
            ok = ok & _enough(varied[:, :, m], varied2[:, :, m], min_events)
        s = jnp.where(ok[:, :, None], varied, varied.sum(axis=1, keepdims=True))
        d = jnp.where(ok, nom, nom_inc)
        valid = jnp.isfinite(d) & (d > 0)
        ratio = s / jnp.where(valid, d, 1.0)[:, :, None]
        # An undefined inclusive ratio in an active card cell must fail the pre-clipping check.
        return jnp.where(active[:, :, None], jnp.where(valid[:, :, None], ratio, 0.0), 1.0)

    Yw, Y2w = st["Ywin"], st["Y2win"]  # [P, R, M]

    def from_columns(members):
        idx = jnp.asarray(members)
        return ratios(Yw[:, :, idx], Y2w[:, :, idx])

    mc_procs = (0, 1, 2, 3)
    if "pileup" in nuisances:
        r = from_columns([0, 1])
        add("pileup", per_region(r[:, :, 0], mc_procs), per_region(r[:, :, 1], mc_procs))
    th = process_info["theory_processes"]
    if lay.theory and th:
        if "theory_pdf" in nuisances:
            r = from_columns(list(range(PDF0, PDF0 + N_PDF + N_AS)))
            center = r[:, :, 0]
            pdf_variance = jnp.sum((r[:, :, 1:N_PDF] - center[:, :, None]) ** 2, axis=2)
            alpha_shift = 0.5 * (r[:, :, N_PDF + 1] - r[:, :, N_PDF])
            tot = stats.sqrt_variance(pdf_variance + alpha_shift ** 2)
            add("theory_pdf", per_region(center + tot, th), per_region(center - tot, th))
        s0 = PDF0 + N_PDF + N_AS
        if "theory_scale" in nuisances:
            r = from_columns([s0 + i for i in SCALE_MEMBERS])
            for p in th:  # one nuisance per process
                add(f"theory_scale_{stats.PROCESSES[p]}", per_region(r.max(axis=2), (p,)),
                    per_region(r.min(axis=2), (p,)))
        ps0 = s0 + N_SCALE
        if "theory_ps_isr" in nuisances:  # PSWeight [2] isr x0.5 (up), [0] isr x2 (down)
            r = from_columns([ps0 + 2, ps0 + 0])
            add("theory_ps_isr", per_region(r[:, :, 0], th), per_region(r[:, :, 1], th))
        if "theory_ps_fsr" in nuisances:  # PSWeight [3] fsr x0.5 (up), [1] fsr x2 (down)
            r = from_columns([ps0 + 3, ps0 + 1])
            add("theory_ps_fsr", per_region(r[:, :, 0], th), per_region(r[:, :, 1], th))
    for i in range(0, len(lay.jet_variations), 2):
        name = lay.jet_variations[i].rsplit("_", 1)[0]
        if name not in nuisances:
            continue
        Yj = jnp.stack([st["Yjet"][i], st["Yjet"][i + 1]], axis=2)
        Y2j = jnp.stack([st["Y2jet"][i], st["Y2jet"][i + 1]], axis=2)
        r = ratios(Yj, Y2j)
        add(name, per_region(r[:, :, 0], mc_procs), per_region(r[:, :, 1], mc_procs))
    return names, ups, downs


# --------------------------------------------------------------------------- the objective


def build_pair(st, lay, setup):
    """Build likelihood inputs, returning both primary (data-driven when data_T present) and MC closure inputs."""
    R, J = lay.n_regions, lay.n_bins
    T, S2 = jnp.maximum(st["T"], 0.0), st["S2"]
    if setup.get("no_mc_stats"):
        S2 = S2.at[:stats.QCD].set(0.0)
    # window nominal sums per (process, region): the denominators of the ratio kappas
    win = jnp.zeros(J).at[jnp.asarray(lay.window_bins)].set(1.0)
    st = dict(st)
    st["Ywin_nom"] = (st["T"] * win).sum(axis=2)
    st["Y2win_nom"] = (st["S2"] * win).sum(axis=2)
    data_mode = st.get("data_T") is not None
    if data_mode:
        ewk_fail = T[1:stats.QCD, 0].sum(axis=0)
        f_data = jax.lax.stop_gradient(jnp.maximum(st["data_T"][0] - ewk_fail, 0.0))
        used_data = f_data > 0
        used_mc = jax.lax.stop_gradient(T[stats.QCD, 0]) > 0
        used = jnp.where(jnp.any(used_mc), used_data & used_mc, used_data)
        # Combine/datacards use the active mass bins where F > 0; kappas must reflect MC + active fail support.
        active = jnp.any((T > 0) & used[None, None, :], axis=2).at[:, 0].set(False)
    else:
        used = jax.lax.stop_gradient(T[stats.QCD, 0]) > 0
        active = jnp.any((T > 0) & used[None, None, :], axis=2).at[:, 0].set(False)
    names, ups, downs = kappas(st, lay, setup["process_info"], setup["xsec_unc"], setup["min_region_events"],
                               setup["lumi_unc"], setup["trigger_unc"], setup["nuisances"], active=active)
    if lay.smooth_vv:
        # smoothed VV pass templates: SR total over the card bins x the loosened shape
        tot = jnp.where(used[None, :], T[2, 1:], 0.0).sum(axis=1)  # [K]
        tot_w2 = jnp.where(used[None, :], S2[2, 1:], 0.0).sum(axis=1)
        TL = jnp.maximum(st["TL"], 0.0)
        ltot = jnp.where(used[None, :], TL, 0.0).sum(axis=1)
        smooth = (tot > 0) & (ltot > 0)
        scale = (tot / jnp.where(smooth, ltot, 1.0))[:, None]
        filled = used[None, :] & (TL > 0)
        val = jnp.where(filled, scale * TL, 0.0)
        var = jnp.where(filled, scale ** 2 * jnp.maximum(st["S2L"], 0.0), 0.0)
        T = T.at[2, 1:].set(jnp.where(smooth[:, None], val, T[2, 1:]))
        S2 = S2.at[2, 1:].set(jnp.where(smooth[:, None], var, S2[2, 1:]))
        if "mcnorm" in setup["nuisances"]:
            err = jnp.where(smooth, stats.sqrt_variance(tot_w2) / jnp.where(smooth, tot, 1.0), 0.0)
            for k in range(R - 1):
                up = jnp.ones((P, R, J)).at[2, k + 1].set(1.0 + err[k])
                names.append(f"mcnorm_sr{k + 1}_vv")
                ups.append(up)
                downs.append(1.0 / up)
    if setup.get("no_mc_stats"):
        S2 = S2.at[:stats.QCD].set(0.0)
    spec = stats.ModelSpec(n_regions=R, n_bins=J, tfmc_order=setup["tfmc_order"], lnn_names=tuple(names),
                           qcd_bounds=setup.get("qcd_bounds", False))
    kup = jnp.stack(ups) if ups else jnp.ones((0, P, R, J))
    kdown = jnp.stack(downs) if downs else jnp.ones((0, P, R, J))
    nuisance_inputs_ok = jnp.all(jnp.isfinite(kup) & (kup > 0) & jnp.isfinite(kdown) & (kdown > 0))
    if setup.get("clip_kappas"):
        kup, kdown = jnp.clip(kup, 0.05, 20.0), jnp.clip(kdown, 0.05, 20.0)
    edges = jnp.asarray(setup["edges"])
    if data_mode:
        sb_mask = ~(jnp.zeros(J, dtype=bool).at[jnp.asarray(lay.window_bins)].set(True))
        inp = stats.prepare_inputs(
            spec, T, S2, kup, kdown, edges, used=used,
            data_qcd_T=st["data_T"], data_qcd_S2=st["data_S2"], sideband_mask=sb_mask,
        )
        inp_mc = stats.prepare_inputs(spec, T, S2, kup, kdown, edges, used=used)
        inp_mc["nuisance_inputs_ok"] = nuisance_inputs_ok
    else:
        inp = stats.prepare_inputs(spec, T, S2, kup, kdown, edges, used=used)
        inp_mc = inp
    inp["nuisance_inputs_ok"] = nuisance_inputs_ok
    return spec, inp, inp_mc, T, S2


def build(st, lay, setup):
    """Likelihood inputs (templates with the smoothed VV, kappas incl. mcnorm) from the statistics."""
    spec, inp, _, T, S2 = build_pair(st, lay, setup)
    return spec, inp, T, S2


def jensen_shannon(first, second):
    """Base-two shape divergence. Empty spectra have no defined divergence."""
    first_sum, second_sum = first.sum(), second.sum()
    p = first / jnp.where(first_sum > 0, first_sum, 1.0)
    q = second / jnp.where(second_sum > 0, second_sum, 1.0)
    midpoint = (p + q) * 0.5
    safe_midpoint = jnp.where(midpoint > 0, midpoint, 1.0)

    def term(distribution):
        ratio = jnp.where(distribution > 0, distribution / safe_midpoint, 1.0)
        return jnp.sum(distribution * jnp.log2(ratio))

    return jnp.where((first_sum > 0) & (second_sum > 0), 0.5 * (term(p) + term(q)), jnp.nan)


def shared_qcd_shape(yields, covariance):
    """Weighted shape residual across SRs and mass bands, with pooled-shape correlations."""
    n_regions, n_bands = yields.shape
    totals = yields.sum(axis=1)
    bands = yields.sum(axis=0)
    pool = bands.sum()
    valid = jnp.all(totals > 0) & jnp.all(bands > 0)
    safe_pool = jnp.where(valid, pool, 1.0)
    profile = bands / safe_pool
    residual = (yields - totals[:, None] * profile[None, :])[:-1, :-1].ravel()

    # H[(r,b),(s,k)] = d residual[r,b] / d yields[s,k]. Remove one redundant
    # region and band, then propagate each band's soft event covariance.
    left = (jnp.eye(n_regions) - (totals / safe_pool)[:, None])[:-1]
    right = (jnp.eye(n_bands) - profile[:, None])[:-1]
    shape_cov = jnp.einsum("rs,bi,isv,uv,ji->rbuj", left, right, covariance, left, right)
    shape_cov = jax.lax.stop_gradient(shape_cov.reshape(residual.size, residual.size))
    diagonal = jnp.diag(shape_cov)
    valid &= jnp.all(diagonal > 0) & jnp.all(jnp.isfinite(shape_cov))
    scale = jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.0))
    unit_cov = shape_cov / (scale[:, None] * scale[None, :])
    unit_cov = jnp.where(valid, unit_cov, jnp.eye(residual.size))
    normalised = residual / scale
    # The correlation matrix keeps a fixed numerical ridge across yield scales.
    solved = jnp.linalg.solve(unit_cov + 1e-10 * jnp.eye(residual.size), normalised)
    value = jnp.vdot(normalised, solved) / residual.size
    valid &= jnp.isfinite(value) & (value >= 0)
    return jnp.where(valid, value, jnp.nan), valid


def qcd_shape_moments(T, Cq, lay, used):
    """Project the QCD pass yields and covariance onto the two sidebands and signal window."""
    mass_bin = jnp.arange(lay.n_bins)
    band = (mass_bin >= lay.window_bins[0]).astype(jnp.int32) + (mass_bin > lay.window_bins[-1])
    membership = jax.nn.one_hot(band, 3, dtype=T.dtype) * used[:, None]
    return T[stats.QCD, 1:] @ membership, jnp.einsum("jb,jrs->brs", membership, Cq)


def qcd_support_penalty(yields, covariance, target):
    """Mean squared fractional shortfall of observed effective counts in the three mass bands."""
    variance = jnp.diagonal(covariance, axis1=1, axis2=2).T
    positive = (variance > 0) & (yields > 0)
    neff = jnp.where(positive, yields ** 2 / jnp.where(positive, variance, 1.), 0.)
    shortfall = jnp.maximum(1.0 - neff / target, 0.0)
    return jnp.mean(shortfall ** 2), neff


def objective(st, lay, setup, *, paired=False, regularize=False):
    """Profiled Asimov and spurious loss, with optional training-only shape closure."""
    spec, inp, inp_mc, T, S2 = build_pair(st, lay, setup)
    fixed = jax.tree_util.tree_map(jax.lax.stop_gradient, inp)
    z, ok = stats.significance(spec, inp, fixed)
    fixed_mc = jax.tree_util.tree_map(jax.lax.stop_gradient, inp_mc)
    truth = T[1:stats.QCD].sum(axis=0) + T[stats.QCD]
    sig_truth = stats.sqrt_variance(S2[stats.QCD]).at[0].set(0.0)
    zs, mu_s, ok_s, deviance, profile_checks = stats.spurious_signal(
        spec, inp_mc, fixed_mc, truth, jax.lax.stop_gradient(truth), jax.lax.stop_gradient(sig_truth),
        return_deviance=True, return_fit_status=True, paired=paired)
    loss = -z + setup["lambda_spur"] * zs ** 2
    pass_sig = T[stats.SIGNAL, 1:].sum()
    pass_bkg = T[1:, 1:].sum()
    qcd = jax.lax.stop_gradient(jnp.where(inp["used"][None, :], T[stats.QCD], 0.0))
    qcd_fail, qcd_pass = qcd[0], qcd[1:].sum(axis=0)
    aux = {"Z": z, "Z_spur": zs, "mu_spur": mu_s, "fit_ok": ok & ok_s & inp["nuisance_inputs_ok"],
           "tfmc_ok": inp["tfmc_ok"], "qcd_regions_ok": inp["qcd_regions_ok"],
           "nuisance_inputs_ok": inp["nuisance_inputs_ok"], "pass_signal": pass_sig,
           "background_saturated_deviance": deviance,
           "qcd_js_pass_fail": jensen_shannon(qcd_pass, qcd_fail),
           "qcd_js_pass_inclusive": jensen_shannon(qcd_pass, qcd_pass + qcd_fail),
           "asimov_fit_ok": ok, **profile_checks,
           "pass_background": pass_bkg, "signal_per_sr": T[stats.SIGNAL, 1:].sum(axis=1),
           "qcd_per_sr": T[stats.QCD, 1:].sum(axis=1)}
    if spec.qcd_bounds:
        aux["qcd_uses_card_parameter_ranges"] = jnp.asarray(True)
    if regularize and (lay.qcd_shape_closure or lay.qcd_support):
        yields, covariance = qcd_shape_moments(T, st["Cq"], lay, inp["used"])
        if lay.qcd_shape_closure:
            shape, shape_ok = shared_qcd_shape(yields, covariance)
            loss += setup["qcd_shape_weight"] * shape
            aux["qcd_shape_chi2_per_contrast"] = shape
            aux["qcd_shape_ok"] = shape_ok
            aux["fit_ok"] = aux["fit_ok"] & shape_ok
        if lay.qcd_support:
            support, neff = qcd_support_penalty(yields, covariance, setup["min_region_events"])
            loss += setup["qcd_support_weight"] * support
            aux["qcd_support_shortfall"] = support
            aux["qcd_observed_neff_by_band"] = neff
            aux["fit_ok"] = aux["fit_ok"] & jnp.isfinite(support) & jnp.all(jnp.isfinite(neff))
    return loss, aux
