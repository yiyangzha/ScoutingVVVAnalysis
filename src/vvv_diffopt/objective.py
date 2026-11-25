"""From events and region weights to the likelihood inputs, and the training objective.

Every quantity the likelihood needs is a sum over events of (weight x region weight x ...), so it is
accumulated chunk by chunk (`chunk_stats`); the loss is a function of the summed statistics
(`objective`), and the parameter gradient follows from a second pass of vector-Jacobian products with
the gradient of the loss with respect to the statistics (exact, since the statistics are additive).

Statistics per category (P processes, R = K + 1 regions, J mass bins, S samples, M weight ratios,
V jet variations):
  T, S2 [P, R, J]          sum w a_r, sum (w a_r)^2 per mass bin
  Ts [S, R, J]             per-sample sum w a_r (cross-section kappas per bin)
  Ywin, Y2win [P, R, M]    window sums of w a_r ratio_m and (w a_r ratio_m)^2 (pileup, theory)
  Yjet, Y2jet [V, P, R]    window sums of w a_r of the varied events
  TL, S2L [R, J]           VV in the loosened regions (smoothed VV pass templates)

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


def region_weights(net, X, tau, hard):
    logits = net.region_logits(X)
    if hard:
        return jax.nn.one_hot(jnp.argmax(logits, axis=1), logits.shape[1])
    return jax.nn.softmax(logits / tau, axis=1)


def loose_weights(net, X, tau, hard, factor):
    return loose_weights_from_logits(net.region_logits(X), tau, hard, factor)


def loose_weights_from_logits(logits, tau, hard, factor):
    """VV loosened regions: region r's logit raised by log(factor) (the analogue of an SR box loosened by
    factor), restricted to events outside the other SRs (fail or region r), for r = 1..K."""
    R = logits.shape[1]
    bonus = jnp.log(factor) * jnp.eye(R)[1:]  # [K, R]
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
    a = region_weights(net, chunk["X"], tau, hard)
    w = chunk["w"]
    wa = w[:, None] * a  # [N, R]
    J = lay.n_bins
    idx_p = chunk["proc"].astype(jnp.int32) * J + chunk["mbin"].astype(jnp.int32)
    T = jax.ops.segment_sum(wa, idx_p, num_segments=P * J).reshape(P, J, -1).transpose(0, 2, 1)
    S2 = jax.ops.segment_sum(wa ** 2, idx_p, num_segments=P * J).reshape(P, J, -1).transpose(0, 2, 1)
    idx_s = chunk["sample"].astype(jnp.int32) * J + chunk["mbin"].astype(jnp.int32)
    Ts = jax.ops.segment_sum(wa, idx_s, num_segments=lay.n_samples * J).reshape(lay.n_samples, J, -1)
    Ts = Ts.transpose(0, 2, 1)
    inwin = jnp.isin(chunk["mbin"], jnp.asarray(lay.window_bins))
    waw = wa * inwin[:, None]
    contrib = waw[:, :, None] * chunk["ratios"][:, None, :]  # [N, R, M]
    N = contrib.shape[0]
    Ywin = jax.ops.segment_sum(contrib.reshape(N, -1), chunk["proc"].astype(jnp.int32), num_segments=P)
    Y2win = jax.ops.segment_sum((contrib ** 2).reshape(N, -1), chunk["proc"].astype(jnp.int32), num_segments=P)
    out = {"T": T, "S2": S2, "Ts": Ts, "Ywin": Ywin.reshape(P, lay.n_regions, -1),
           "Y2win": Y2win.reshape(P, lay.n_regions, -1)}
    if lay.smooth_vv:
        b = loose_weights(net, chunk["X"], tau, hard, lay.smooth_vv)  # [N, K]
        is_vv = (chunk["proc"] == 2).astype(wa.dtype)
        wb = (w * is_vv)[:, None] * b
        mb = chunk["mbin"].astype(jnp.int32)
        TL = jax.ops.segment_sum(wb, mb, num_segments=J).T  # [K, J]
        S2L = jax.ops.segment_sum(wb ** 2, mb, num_segments=J).T
        out["TL"], out["S2L"] = TL, S2L
    return out


def jet_chunk_stats(net, chunk, tau, hard, lay, v):
    """Window sums of a chunk of events of jet variation v."""
    a = region_weights(net, chunk["X"], tau, hard)
    inwin = jnp.isin(chunk["mbin"], jnp.asarray(lay.window_bins))
    wa = (chunk["w"] * inwin)[:, None] * a
    Y = jax.ops.segment_sum(wa, chunk["proc"].astype(jnp.int32), num_segments=P)  # [P, R]
    Y2 = jax.ops.segment_sum(wa ** 2, chunk["proc"].astype(jnp.int32), num_segments=P)
    V = len(lay.jet_variations)
    return {"Yjet": jnp.zeros((V, P, lay.n_regions)).at[v].set(Y), "Y2jet": jnp.zeros((V, P, lay.n_regions)).at[v].set(Y2)}


# --------------------------------------------------------------------------- kappas


def _enough(s, w2, min_events):
    """n_eff = s^2 / sum w^2 >= min_events, decided on the detached sums (piecewise constant)."""
    s, w2 = jax.lax.stop_gradient(s), jax.lax.stop_gradient(w2)
    return (s > 0) & (w2 > 0) & (s * s >= min_events * w2)


def kappas(st, lay, process_info, xsec_unc, min_events, lumi_unc, trigger_unc, nuisances):
    """lnN names and kappa arrays [n, P, R, J] (up, down). Ratio kappas are SR-window ratios of merged
    process sums applied to every mass bin of the region; a region whose nominal or any used varied
    sum has n_eff < min_events takes the ratio of the inclusive window (all regions)."""
    R, J = lay.n_regions, lay.n_bins
    names, ups, downs = [], [], []
    one = jnp.ones((P, R, J))
    is_mc = jnp.asarray([1.0, 1.0, 1.0, 1.0, 0.0])  # the fitted QCD carries no lnN rows

    def add(name, up, down):
        names.append(name)
        ups.append(up)
        downs.append(down)

    def per_region(values, procs):
        """[P, R] values for the processes procs (1 elsewhere) -> [P, R, J]."""
        sel = jnp.zeros(P).at[jnp.asarray(procs)].set(1.0)[:, None]
        return (1.0 + sel * (values - 1.0))[:, :, None] * jnp.ones((1, 1, J))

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
            frac = jnp.where(tot > 0, (ys * u[:, None, None]).sum(axis=0) / jnp.maximum(tot, 1e-300), 0.0)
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
        return s / jnp.maximum(d, 1e-300)[:, :, None]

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
            sig = jnp.sqrt(jnp.sum((r[:, :, 1:N_PDF] - center[:, :, None]) ** 2, axis=2))
            sig_as = 0.5 * jnp.abs(r[:, :, N_PDF + 1] - r[:, :, N_PDF])
            tot = jnp.sqrt(sig ** 2 + sig_as ** 2)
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


def build(st, lay, setup):
    """Likelihood inputs (templates with the smoothed VV, kappas incl. mcnorm) from the statistics."""
    R, J = lay.n_regions, lay.n_bins
    T, S2 = jnp.maximum(st["T"], 0.0), st["S2"]
    # window nominal sums per (process, region): the denominators of the ratio kappas
    win = jnp.zeros(J).at[jnp.asarray(lay.window_bins)].set(1.0)
    st = dict(st)
    st["Ywin_nom"] = (st["T"] * win).sum(axis=2)
    st["Y2win_nom"] = (st["S2"] * win).sum(axis=2)
    names, ups, downs = kappas(st, lay, setup["process_info"], setup["xsec_unc"], setup["min_region_events"],
                               setup["lumi_unc"], setup["trigger_unc"], setup["nuisances"])
    used = jax.lax.stop_gradient(T[stats.QCD, 0]) > 0
    if lay.smooth_vv and "mcnorm" in setup["nuisances"]:
        # smoothed VV pass templates: SR total over the card bins x the loosened shape
        tot = jnp.where(used[None, :], T[2, 1:], 0.0).sum(axis=1)  # [K]
        tot_w2 = jnp.where(used[None, :], S2[2, 1:], 0.0).sum(axis=1)
        TL = jnp.maximum(st["TL"], 0.0)
        ltot = jnp.where(used[None, :], TL, 0.0).sum(axis=1)
        shape = jnp.where(used[None, :], TL, 0.0) / jnp.maximum(ltot, 1e-300)[:, None]
        val = tot[:, None] * shape
        rel2 = jnp.where(TL > 0, jnp.maximum(st["S2L"], 0.0) / jnp.maximum(TL, 1e-300) ** 2, 0.0)
        T = T.at[2, 1:].set(val)
        S2 = S2.at[2, 1:].set(val ** 2 * rel2)
        for k in range(R - 1):
            err = jnp.sqrt(jnp.maximum(tot_w2[k], 0.0)) / jnp.maximum(tot[k], 1e-300)
            up = jnp.ones((P, R, J)).at[2, k + 1].set(1.0 + err)
            names.append(f"mcnorm_sr{k + 1}_vv")
            ups.append(up)
            downs.append(1.0 / up)
    spec = stats.ModelSpec(n_regions=R, n_bins=J, tfmc_order=setup["tfmc_order"], lnn_names=tuple(names))
    kup = jnp.stack(ups) if ups else jnp.ones((0, P, R, J))
    kdown = jnp.stack(downs) if downs else jnp.ones((0, P, R, J))
    if setup.get("clip_kappas"):
        kup, kdown = jnp.clip(kup, 0.05, 20.0), jnp.clip(kdown, 0.05, 20.0)
    inp = stats.prepare_inputs(spec, T, S2, kup, kdown, jnp.asarray(setup["edges"]), used=used)
    return spec, inp, T, S2


def objective(st, lay, setup):
    """Loss = -Z_A + lambda Z_spur^2 and its monitors."""
    spec, inp, T, S2 = build(st, lay, setup)
    fixed = jax.tree_util.tree_map(jax.lax.stop_gradient, inp)
    z, ok = stats.significance(spec, inp, fixed)
    truth = T[1:stats.QCD].sum(axis=0) + T[stats.QCD]
    sig_truth = jnp.sqrt(jnp.maximum(S2[stats.QCD], 0.0)).at[0].set(0.0)
    zs, mu_s, ok_s = stats.spurious_signal(spec, inp, fixed, truth, jax.lax.stop_gradient(truth),
                                            jax.lax.stop_gradient(sig_truth))
    loss = -z + setup["lambda_spur"] * zs ** 2
    pass_sig = T[stats.SIGNAL, 1:].sum()
    pass_bkg = T[1:, 1:].sum()
    aux = {"Z": z, "Z_spur": zs, "mu_spur": mu_s, "fit_ok": ok & ok_s, "pass_signal": pass_sig,
           "pass_background": pass_bkg, "signal_per_sr": T[stats.SIGNAL, 1:].sum(axis=1),
           "qcd_per_sr": T[stats.QCD, 1:].sum(axis=1)}
    return loss, aux
