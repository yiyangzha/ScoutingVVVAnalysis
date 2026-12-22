"""Physics-informed multi-start 6D two-sided SR search and hard-cut coordinate polish.

The score vector has D=7 calibrated normal-quantile dimensions:
  idx 0: combined signal (VVV+VH) log-odds
  idx 1: VVV   (signal sub-channel 0)
  idx 2: VH    (signal sub-channel 1)
  idx 3: Top   (ttbar / tW)
  idx 4: VV    (diboson)
  idx 5: VJets (W/Z+jets)
  idx 6: QCD   (multijet)
"""

import dataclasses
import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import joint_stats, objective as vobj, stats
from vvv_diffopt.model import IntervalBoxNetwork

IDX_SIG, IDX_VVV, IDX_VH, IDX_TOP, IDX_VV, IDX_VJETS, IDX_QCD = range(7)


def _nominal_chunk_stats_from_scores(box_net, chunk_scores, chunk, tau, hard, lay):
    a_nom, loose = box_net.partition_from_scores(chunk_scores, tau, hard, lay.smooth_vv)
    w = chunk["w"]
    w2 = chunk["w2"]
    wa = w[:, None] * a_nom
    w2a = w2[:, None] * (a_nom ** 2)
    j_bins = lay.n_bins
    p_cnt = vobj.P
    mbin = chunk["mbin"].astype(jnp.int32)
    proc = chunk["proc"].astype(jnp.int32)
    sample = chunk["sample"].astype(jnp.int32)

    idx_p = proc * j_bins + mbin
    T = jax.ops.segment_sum(wa, idx_p, num_segments=p_cnt * j_bins).reshape(p_cnt, j_bins, -1).transpose(0, 2, 1)
    S2 = jax.ops.segment_sum(w2a, idx_p, num_segments=p_cnt * j_bins).reshape(p_cnt, j_bins, -1).transpose(0, 2, 1)
    idx_s = sample * j_bins + mbin
    Ts = jax.ops.segment_sum(wa, idx_s, num_segments=lay.n_samples * j_bins).reshape(lay.n_samples, j_bins, -1).transpose(0, 2, 1)

    inwin = jnp.isin(mbin, jnp.asarray(lay.window_bins))
    waw = wa * inwin[:, None]
    ratios = chunk["ratios"]
    contrib = waw[:, :, None] * ratios[:, None, :]
    contrib2 = (w2a * inwin[:, None])[:, :, None] * (ratios[:, None, :] ** 2)
    n_ev = contrib.shape[0]
    Ywin = jax.ops.segment_sum(contrib.reshape(n_ev, -1), proc, num_segments=p_cnt).reshape(p_cnt, lay.n_regions, -1)
    Y2win = jax.ops.segment_sum(contrib2.reshape(n_ev, -1), proc, num_segments=p_cnt).reshape(p_cnt, lay.n_regions, -1)

    out = {"T": T, "S2": S2, "Ts": Ts, "Ywin": Ywin, "Y2win": Y2win}
    if lay.smooth_vv:
        is_vv = (proc == 2).astype(wa.dtype)
        wb = (w * is_vv)[:, None] * loose
        w2b = (w2 * is_vv)[:, None] * (loose ** 2)
        out["TL"] = jax.ops.segment_sum(wb, mbin, num_segments=j_bins).T
        out["S2L"] = jax.ops.segment_sum(w2b, mbin, num_segments=j_bins).T
    return out


def _jet_chunk_stats_from_scores(box_net, chunk_scores, chunk, tau, hard, lay, v_idx):
    aj, _ = box_net.partition_from_scores(chunk_scores, tau, hard, 0.0)
    inwin = jnp.isin(chunk["mbin"].astype(jnp.int32), jnp.asarray(lay.window_bins))
    jw = chunk["w"] * inwin
    jw2 = chunk["w2"] * inwin
    jproc = chunk["proc"].astype(jnp.int32)
    yj = jax.ops.segment_sum(jw[:, None] * aj, jproc, num_segments=vobj.P)
    y2j = jax.ops.segment_sum(jw2[:, None] * (aj ** 2), jproc, num_segments=vobj.P)
    v_cnt = len(lay.jet_variations)
    return {
        "Yjet": jnp.zeros((v_cnt, vobj.P, lay.n_regions), dtype=yj.dtype).at[v_idx].set(yj),
        "Y2jet": jnp.zeros((v_cnt, vobj.P, lay.n_regions), dtype=y2j.dtype).at[v_idx].set(y2j),
    }


def _data_sb_chunk_stats_from_scores(box_net, chunk_scores, chunk, tau, hard, lay):
    """Sideband-only Data yields/variances per region and mass bin; Pass window bins strictly zeroed."""
    a_nom, _ = box_net.partition_from_scores(chunk_scores, tau, hard, 0.0)
    w = chunk["w"]
    w2 = chunk["w2"]
    mbin = chunk["mbin"].astype(jnp.int32)
    j_bins = lay.n_bins
    win_mask = jnp.isin(jnp.arange(j_bins, dtype=jnp.int32), jnp.asarray(lay.window_bins, dtype=jnp.int32))
    not_win = (~win_mask)[None, :]
    mask_reg = jnp.concatenate(
        [jnp.ones((1, j_bins), dtype=bool), jnp.broadcast_to(not_win, (lay.n_regions - 1, j_bins))],
        axis=0,
    )
    data_T = jax.ops.segment_sum(w[:, None] * a_nom, mbin, num_segments=j_bins).T
    data_S2 = jax.ops.segment_sum(w2[:, None] * (a_nom ** 2), mbin, num_segments=j_bins).T
    return {
        "data_T": jnp.where(mask_reg, data_T, 0.0),
        "data_S2": jnp.where(mask_reg, data_S2, 0.0),
    }


class CachedScoreStatsRunner:
    """Two-pass exact chunked statistics and VJP backpropagation over cached 7D scores."""

    def __init__(self, lay, arrays, jets, scores_nom, scores_jets, template_box, chunk_size=16384,
                 weight_dtype=np.float64, base_stats=None, optimize_score_warp=False,
                 data_sb_arrays=None, data_sb_scores=None, data_fail_base=None):
        self.lay = lay
        self.template_box = template_box
        self.chunk_size = int(chunk_size)
        self.base_stats = base_stats
        self.optimize_score_warp = bool(optimize_score_warp)
        self.data_fail_base = data_fail_base

        def make_chunks(arr, sc, fields):
            n = len(arr["w"])
            out = []
            for start in range(0, max(n, 1), self.chunk_size):
                stop = min(start + self.chunk_size, n)
                c = {}
                for k in fields:
                    val = np.square(arr["w"][start:stop], dtype=np.float64) if (k == "w2" and k not in arr) else arr[k][start:stop]
                    if stop - start < self.chunk_size:
                        pad = np.zeros((self.chunk_size - (stop - start),) + val.shape[1:], dtype=val.dtype)
                        val = np.concatenate([val, pad])
                    c[k] = val.astype(weight_dtype, copy=False) if k in ("w", "w2") else val
                sv = sc[start:stop]
                if stop - start < self.chunk_size:
                    sv = np.concatenate([sv, np.zeros((self.chunk_size - (stop - start), sv.shape[1]), dtype=sv.dtype)])
                out.append((c, sv.astype(np.float32, copy=False)))
            return out

        self.nominal = make_chunks(arrays, scores_nom, ("mbin", "w", "w2", "proc", "sample", "ratios"))
        self.jets = [make_chunks(ja, js, ("mbin", "w", "w2", "proc")) for ja, js in zip(jets, scores_jets)]
        if data_sb_arrays is not None:
            if data_sb_scores is None:
                raise ValueError("data_sb_scores required with data_sb_arrays")
            if np.any(np.isin(np.asarray(data_sb_arrays["mbin"], dtype=np.int32), np.asarray(lay.window_bins, dtype=np.int32))):
                raise ValueError("Blinding violation: window-bin events inside data_sb_arrays")
            self.data_sb = make_chunks(data_sb_arrays, data_sb_scores, ("mbin", "w", "w2"))
        else:
            self.data_sb = None

        # Strip classifier weights from the JAX closure because cached score runners only read 7D scores.
        template_box_light = (
            eqx.tree_at(lambda m: m.classifier, template_box, None, is_leaf=lambda x: x is template_box.classifier)
            if getattr(template_box, "classifier", None) is not None
            else template_box
        )

        def _with_params(bn, params):
            if optimize_score_warp:
                return eqx.tree_at(lambda m: (m.lower, m.log_span, m.score_warp), bn, params)
            return eqx.tree_at(lambda m: (m.lower, m.log_span), bn, params)

        @functools.partial(jax.jit, static_argnames=("hard",))
        def nom_fwd(cuts, cs, chunk, tau, hard):
            bn = _with_params(template_box_light, cuts)
            return _nominal_chunk_stats_from_scores(bn, cs, chunk, tau, hard, lay)

        @functools.partial(jax.jit, static_argnames=("hard",))
        def jet_fwd(cuts, cs, chunk, tau, hard, v):
            bn = _with_params(template_box_light, cuts)
            return _jet_chunk_stats_from_scores(bn, cs, chunk, tau, hard, lay, v)

        @functools.partial(jax.jit, static_argnames=("hard",))
        def data_fwd(cuts, cs, chunk, tau, hard):
            bn = _with_params(template_box_light, cuts)
            return _data_sb_chunk_stats_from_scores(bn, cs, chunk, tau, hard, lay)

        @jax.jit
        def nom_vjp(cuts, cs, chunk, tau, g):
            vals, rev = jax.vjp(lambda c_: _nominal_chunk_stats_from_scores(
                _with_params(template_box_light, c_), cs, chunk, tau, False, lay
            ), cuts)
            cot = jax.tree_util.tree_map(lambda gr, val: gr.astype(val.dtype), g, vals)
            return rev(cot)[0]

        @jax.jit
        def jet_vjp(cuts, cs, chunk, tau, v, g):
            vals, rev = jax.vjp(lambda c_: _jet_chunk_stats_from_scores(
                _with_params(template_box_light, c_), cs, chunk, tau, False, lay, v
            ), cuts)
            cot = jax.tree_util.tree_map(lambda gr, val: gr.astype(val.dtype), g, vals)
            return rev(cot)[0]

        @jax.jit
        def data_vjp(cuts, cs, chunk, tau, g):
            vals, rev = jax.vjp(lambda c_: _data_sb_chunk_stats_from_scores(
                _with_params(template_box_light, c_), cs, chunk, tau, False, lay
            ), cuts)
            cot = jax.tree_util.tree_map(lambda gr, val: gr.astype(val.dtype), g, vals)
            return rev(cot)[0]

        self._nom_fwd, self._jet_fwd, self._data_fwd = nom_fwd, jet_fwd, data_fwd
        self._nom_vjp, self._jet_vjp, self._data_vjp = nom_vjp, jet_vjp, data_vjp

    def _attach_data_stats(self, st, cuts, tau_arr, hard):
        if self.data_sb is None and self.data_fail_base is None:
            return st
        out = dict(st)
        d_acc = None
        if self.data_sb is not None:
            for chunk, cs in self.data_sb:
                sd = jax.tree_util.tree_map(lambda v: v.astype(jnp.float64), self._data_fwd(cuts, cs, chunk, tau_arr, hard))
                d_acc = sd if d_acc is None else jax.tree_util.tree_map(jnp.add, d_acc, sd)
        else:
            z = jnp.zeros((self.lay.n_regions, self.lay.n_bins), dtype=jnp.float64)
            d_acc = {"data_T": z, "data_S2": z}
        if self.data_fail_base is not None:
            dfb = self.data_fail_base
            dT = d_acc["data_T"].at[0, :].add(jnp.asarray(dfb["F_base"], dtype=jnp.float64))
            dS2 = d_acc["data_S2"].at[0, :].add(jnp.asarray(dfb["F2_base"], dtype=jnp.float64))
            base_qcd = jnp.asarray(self.base_stats["T"][stats.QCD], dtype=jnp.float64) if (self.base_stats is not None and "T" in self.base_stats) else 0.0
            mc_fail_tail = jnp.maximum(out["T"][stats.QCD, 0] - base_qcd, 0.0)
            win_m = jnp.asarray(dfb["win_mask"], dtype=bool)
            ratio_sb = float(dfb.get("mc_win_ratio", 1.0))
            data_scale = float(dfb.get("data_scale", 1.0))
            tail_add = jnp.where(win_m, ratio_sb * mc_fail_tail, 0.0)
            dT = dT.at[0, :].add(tail_add)
            dS2 = dS2.at[0, :].add(data_scale * tail_add)
            d_acc = {"data_T": dT, "data_S2": dS2}
        out.update(d_acc)
        return out

    def statistics(self, cuts, tau, hard):
        tau_arr = jnp.asarray(tau, dtype=jnp.float32)
        st = None
        for chunk, cs in self.nominal:
            s = jax.tree_util.tree_map(lambda v: v.astype(jnp.float64), self._nom_fwd(cuts, cs, chunk, tau_arr, hard))
            st = s if st is None else jax.tree_util.tree_map(jnp.add, st, s)
        v_cnt = len(self.lay.jet_variations)
        yjet = jnp.zeros((v_cnt, vobj.P, self.lay.n_regions), dtype=jnp.float64)
        y2jet = jnp.zeros_like(yjet)
        for v, clist in enumerate(self.jets):
            for chunk, cs in clist:
                s = self._jet_fwd(cuts, cs, chunk, tau_arr, hard, v)
                yjet = yjet + s["Yjet"].astype(jnp.float64)
                y2jet = y2jet + s["Y2jet"].astype(jnp.float64)
        st["Yjet"] = yjet
        st["Y2jet"] = y2jet
        st = vobj.add_fail_base_stats(st, self.base_stats)
        return self._attach_data_stats(st, cuts, tau_arr, hard)

    def nominal_statistics(self, cuts, tau, hard, yjet_ref, y2jet_ref):
        """Fast nominal-only pass reusing reference jet variation templates for candidate screening."""
        tau_arr = jnp.asarray(tau, dtype=jnp.float32)
        st = None
        for chunk, cs in self.nominal:
            s = jax.tree_util.tree_map(lambda v: v.astype(jnp.float64), self._nom_fwd(cuts, cs, chunk, tau_arr, hard))
            st = s if st is None else jax.tree_util.tree_map(jnp.add, st, s)
        st["Yjet"] = yjet_ref
        st["Y2jet"] = y2jet_ref
        st = vobj.add_fail_base_stats(st, self.base_stats)
        return self._attach_data_stats(st, cuts, tau_arr, hard)

    def backprop(self, cuts, tau, g):
        tau_arr = jnp.asarray(tau, dtype=jnp.float32)
        g_jet = {"Yjet": g["Yjet"], "Y2jet": g["Y2jet"]}
        g_data = {k: g[k] for k in ("data_T", "data_S2") if k in g}
        g_nom = {k: v for k, v in g.items() if k not in g_jet and k not in g_data}
        if self.data_fail_base is not None and len(g_data) == 2 and "T" in g_nom:
            dfb = self.data_fail_base
            win_m = jnp.asarray(dfb["win_mask"], dtype=bool)
            ratio_sb = float(dfb.get("mc_win_ratio", 1.0))
            data_scale = float(dfb.get("data_scale", 1.0))
            extra_g = jnp.where(
                win_m,
                ratio_sb * g_data["data_T"][0] + (data_scale * ratio_sb) * g_data["data_S2"][0],
                0.0,
            )
            g_nom["T"] = g_nom["T"].at[stats.QCD, 0, :].add(extra_g)
        grads = None
        for chunk, cs in self.nominal:
            gr = self._nom_vjp(cuts, cs, chunk, tau_arr, g_nom)
            grads = gr if grads is None else jax.tree_util.tree_map(jnp.add, grads, gr)
        for v, clist in enumerate(self.jets):
            for chunk, cs in clist:
                gr = self._jet_vjp(cuts, cs, chunk, tau_arr, v, g_jet)
                grads = jax.tree_util.tree_map(jnp.add, grads, gr)
        if self.data_sb is not None and len(g_data) == 2:
            for chunk, cs in self.data_sb:
                gr = self._data_vjp(cuts, cs, chunk, tau_arr, g_data)
                grads = jax.tree_util.tree_map(jnp.add, grads, gr)
        return grads


def stats_from_cached_scores(arrays, jets, lay, scores_nom, scores_jets, box_net, tau, hard):
    """Convenience hard/soft stats builder using chunked CachedScoreStatsRunner."""
    runner = CachedScoreStatsRunner(lay, arrays, jets, scores_nom, scores_jets, box_net, weight_dtype=np.float64)
    return runner.statistics(box_net.cuts, tau, hard)


def sr_structure_template(n_sr, d_dim=7):
    """Enable full two-sided [lo, hi) freedom on all 7 calibrated axes across every SR."""
    use_lo = np.ones((n_sr, d_dim), dtype=bool)
    use_hi = np.ones((n_sr, d_dim), dtype=bool)
    return use_lo, use_hi


def _wquantile(values, weights, qs):
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    tot = max(float(w.sum()), 1e-12)
    cw = np.cumsum(w) / tot
    return np.interp(qs, cw, v)


def _initial_candidate_bounds(n_sr, rng, scores=None, w=None, proc=None):
    """Sample data-driven calibrated two-sided [lo, hi) interval boxes [K, 7]."""
    d_dim = 7
    lo = np.full((n_sr, d_dim), -5.5, dtype=np.float32)
    hi = np.full((n_sr, d_dim), 5.5, dtype=np.float32)

    if scores is not None and w is not None and proc is not None:
        sig_m = proc == stats.SIGNAL
        s_sig = scores[sig_m]
        w_sig = w[sig_m]
        sig_q = _wquantile(s_sig[:, IDX_SIG], w_sig, np.linspace(0.65, 0.992, n_sr + 2))[::-1]
        vvv_q = _wquantile(s_sig[:, IDX_VVV], w_sig, [0.85, 0.94])
        vh_q = _wquantile(s_sig[:, IDX_VH], w_sig, [0.85, 0.94])
        qcd_sig_med = float(_wquantile(s_sig[:, IDX_QCD], w_sig, [0.25, 0.50, 0.75])[1])
        top_sig_q = _wquantile(s_sig[:, IDX_TOP], w_sig, [0.30, 0.65, 0.90])
        vj_sig_q = _wquantile(s_sig[:, IDX_VJETS], w_sig, [0.30, 0.65, 0.90])
    else:
        sig_q = np.linspace(2.6, 0.8, n_sr + 2)
        vvv_q = [1.4, 2.2]
        vh_q = [1.2, 2.0]
        qcd_sig_med = -0.3
        top_sig_q = [-0.5, 0.2, 1.0]
        vj_sig_q = [-0.5, 0.2, 1.0]

    for r in range(n_sr):
        j_lo = rng.normal(0.0, 0.25, size=d_dim)
        j_hi = rng.normal(0.0, 0.25, size=d_dim)
        # Tiered signal-purity lower cuts
        base_sig = float(sig_q[min(r, len(sig_q) - 1)])
        lo[r, IDX_SIG] = float(base_sig + j_lo[IDX_SIG])
        hi[r, IDX_QCD] = float(qcd_sig_med + 0.35 + 0.12 * r + j_hi[IDX_QCD])
        if r == 0:
            lo[r, IDX_VVV] = float(rng.uniform(vvv_q[0], vvv_q[1]) - 0.3 + j_lo[IDX_VVV])
            hi[r, IDX_TOP] = float(top_sig_q[1] + 0.4 + j_hi[IDX_TOP])
            hi[r, IDX_VJETS] = float(vj_sig_q[1] + 0.4 + j_hi[IDX_VJETS])
        elif r == 1:
            lo[r, IDX_VH] = float(rng.uniform(vh_q[0], vh_q[1]) - 0.3 + j_lo[IDX_VH])
            hi[r, IDX_TOP] = float(top_sig_q[1] + 0.5 + j_hi[IDX_TOP])
            hi[r, IDX_VJETS] = float(vj_sig_q[1] + 0.5 + j_hi[IDX_VJETS])
        elif r == 2:
            # Dedicated VJets-moderated [lo, hi) band SR
            lo[r, IDX_VJETS] = float(vj_sig_q[0] - 0.4 + j_lo[IDX_VJETS])
            hi[r, IDX_VJETS] = float(max(lo[r, IDX_VJETS] + 0.8, vj_sig_q[2] + j_hi[IDX_VJETS]))
            hi[r, IDX_TOP] = float(top_sig_q[1] + 0.6 + j_hi[IDX_TOP])
        elif r == 3:
            # Dedicated Top-moderated [lo, hi) band SR
            lo[r, IDX_TOP] = float(top_sig_q[0] - 0.4 + j_lo[IDX_TOP])
            hi[r, IDX_TOP] = float(max(lo[r, IDX_TOP] + 0.8, top_sig_q[2] + j_hi[IDX_TOP]))
            hi[r, IDX_VJETS] = float(vj_sig_q[1] + 0.6 + j_hi[IDX_VJETS])
        else:
            hi[r, IDX_TOP] = float(top_sig_q[2] + 0.3 + j_hi[IDX_TOP])
            hi[r, IDX_VJETS] = float(vj_sig_q[2] + 0.3 + j_hi[IDX_VJETS])
            hi[r, IDX_VV] = float(1.5 + j_hi[IDX_VV])
        # Keep strictly non-degenerate span (>= 0.25) everywhere
        hi[r] = np.maximum(hi[r], lo[r] + 0.25)
    return lo, hi


def known_b_asimov_fast(T, window_bins):
    """Fast proxy figure of merit sum 2((S+B)ln(1+S/B)-S) across pass SR mass-window bins."""
    w = np.asarray(window_bins, dtype=np.int32)
    sig = np.maximum(np.take(T[stats.SIGNAL, 1:], w, axis=-1), 0.0)
    bkg = np.maximum(np.take(T[1:, 1:], w, axis=-1).sum(axis=0), 1e-6)
    s_tot = sig
    ratio = s_tot / bkg
    q = 2.0 * np.sum((s_tot + bkg) * np.log1p(ratio) - s_tot)
    return float(np.sqrt(max(q, 0.0)))


def _cowan_asimov_np(S, B, V):
    """Vectorized stable Cowan discovery Asimov Z for numpy arrays/scalars."""
    s = np.maximum(np.asarray(S, dtype=np.float64), 0.0)
    b = np.maximum(np.asarray(B, dtype=np.float64), 0.0)
    v = np.maximum(np.asarray(V, dtype=np.float64), 0.0)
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


def _prepare_beam_grid_data(scores, w, w2, proc, mbin, window_bins, *, max_events=180000, seed=20261127):
    """Precompute discretized 7D bin indices and event weights once per category for beam search."""
    n = len(w)
    if n > max_events:
        rng = np.random.default_rng(seed)
        sig_rare = np.flatnonzero(np.isin(proc, (0, 1, 2)))
        bg_common = np.flatnonzero(np.isin(proc, (3, 4)))
        budget_bg = max(20000, max_events - len(sig_rare))
        if len(bg_common) > budget_bg:
            pick_bg = np.sort(rng.choice(bg_common, size=budget_bg, replace=False))
            ps = float(len(bg_common)) / float(budget_bg)
        else:
            pick_bg = bg_common
            ps = 1.0
        keep = np.sort(np.concatenate([sig_rare, pick_bg]))
        is_bg_sub = np.isin(proc[keep], (3, 4))
        w = w[keep].astype(np.float64).copy()
        w2 = w2[keep].astype(np.float64).copy()
        w[is_bg_sub] *= ps
        w2[is_bg_sub] *= ps
        scores = scores[keep]
        proc = proc[keep]
        mbin = mbin[keep]

    edges = np.r_[-12.0, np.linspace(-4.5, 4.5, 61), 12.0].astype(np.float64)
    n_bins = len(edges) - 1
    d_dim = scores.shape[1]
    bin_idx = np.empty((len(w), d_dim), dtype=np.int16)
    for d in range(d_dim):
        bin_idx[:, d] = np.clip(np.searchsorted(edges, scores[:, d], side="right") - 1, 0, n_bins - 1)

    in_win = np.isin(mbin, np.asarray(window_bins, dtype=np.int32))
    is_sig = proc == stats.SIGNAL
    is_mc_bkg = (proc > 0) & (proc < stats.QCD)
    is_qcd = proc == stats.QCD

    s_win = np.where(in_win & is_sig, w, 0.0)
    b_mc_win = np.where(in_win & is_mc_bkg, w, 0.0)
    b2_mc_win = np.where(in_win & is_mc_bkg, w2, 0.0)
    q_win = np.where(in_win & is_qcd, w, 0.0)
    q2_win = np.where(in_win & is_qcd, w2, 0.0)
    w_side = np.where(~in_win, w, 0.0)
    cvar_side = np.where(~in_win, w + np.where(is_mc_bkg, w2, 0.0), 0.0)
    q_side_tot = float(np.sum(np.where(~in_win & is_qcd, w, 0.0)))
    tf_inc = float(np.sum(q_win)) / max(q_side_tot, 1e-6)
    if tf_inc <= 0.0 or not np.isfinite(tf_inc):
        tf_inc = 1.0

    return {
        "edges": edges,
        "n_bins": n_bins,
        "d_dim": d_dim,
        "bin_idx": bin_idx,
        "s_win": s_win,
        "b_mc_win": b_mc_win,
        "b2_mc_win": b2_mc_win,
        "q_win": q_win,
        "q2_win": q2_win,
        "w_side": w_side,
        "cvar_side": cvar_side,
        "tf_inc": tf_inc,
    }


def _beam_chain_candidate_from_grid(
    gdata,
    n_sr,
    *,
    syst_mc=0.12,
    syst_qcd=0.15,
    min_bkg=4.0,
    min_side=20.0,
    beam_width=12,
    n_rounds=4,
    top_per_axis=6,
):
    """Run ordered greedy+beam coordinate descent over discretized 7D calibrated scores."""
    edges = gdata["edges"]
    n_bins = gdata["n_bins"]
    d_dim = gdata["d_dim"]
    bidx = gdata["bin_idx"]
    tf = gdata["tf_inc"]
    span_grid = (edges[None, :] - edges[:, None])  # [K, K], K = n_bins + 1

    avail = np.ones(len(gdata["s_win"]), dtype=bool)
    lo_out = np.full((n_sr, d_dim), -12.0, dtype=np.float32)
    hi_out = np.full((n_sr, d_dim), 12.0, dtype=np.float32)
    k_pts = n_bins + 1
    a_grid = np.arange(k_pts)[:, None]
    b_grid = np.arange(k_pts)[None, :]
    tri = b_grid > a_grid

    def eval_box_arrays(s_val, bmc_val, b2mc_val, qw_val, q2w_val, ws_val, cvs_val, mb_req, ms_req):
        s_a = np.asarray(s_val, dtype=np.float64)
        bmc_a = np.asarray(bmc_val, dtype=np.float64)
        b2mc_a = np.asarray(b2mc_val, dtype=np.float64)
        qw_a = np.asarray(qw_val, dtype=np.float64)
        q2w_a = np.asarray(q2w_val, dtype=np.float64)
        ws_a = np.asarray(ws_val, dtype=np.float64)
        cvs_a = np.asarray(cvs_val, dtype=np.float64)
        b_tot = bmc_a + np.maximum(qw_a, 0.0)
        var_qcd = np.maximum(np.maximum((tf ** 2) * cvs_a, tf * np.maximum(qw_a, 0.0)), q2w_a)
        v_tot = (
            b2mc_a
            + (syst_mc * np.maximum(bmc_a, 0.0)) ** 2
            + var_qcd
            + (syst_qcd * np.maximum(qw_a, 0.0)) ** 2
        )
        q_neff = np.divide(qw_a ** 2, q2w_a, out=np.zeros_like(q2w_a, dtype=np.float64), where=q2w_a > 0.0)
        valid = (
            (b_tot >= mb_req)
            & (s_a > 0.2)
            & (ws_a >= ms_req)
            & (qw_a > 1.0)
            & (q_neff >= 4.0)
        )
        z = np.where(valid, _cowan_asimov_np(s_a, b_tot, v_tot), -1.0)
        return z, valid

    def mask_box(ab, bb, skip=-1):
        m = avail.copy()
        for dd in range(d_dim):
            if dd == skip or (ab[dd] == 0 and bb[dd] == n_bins):
                continue
            col = bidx[:, dd]
            m &= (col >= ab[dd]) & (col < bb[dd])
        return m

    for r in range(n_sr):
        # Seed candidates: full box + single-axis signal quantiles on remaining events
        sig_rows = avail & (gdata["s_win"] > 0.0)
        seeds = [([0] * d_dim, [n_bins] * d_dim)]
        if np.any(sig_rows):
            for d in range(d_dim):
                q_vals = np.quantile(bidx[sig_rows, d], [0.5, 0.7, 0.85, 0.93])
                for qv in np.unique(np.clip(np.rint(q_vals).astype(int), 1, n_bins - 1)):
                    a_s, b_s = [0] * d_dim, [n_bins] * d_dim
                    a_s[d] = int(qv)
                    seeds.append((a_s, b_s))
                    a_u, b_u = [0] * d_dim, [n_bins] * d_dim
                    b_u[d] = int(qv)
                    seeds.append((a_u, b_u))

        beam = {}
        for mb_req, ms_req in ((min_bkg, min_side), (max(1.0, 0.25 * min_bkg), max(5.0, 0.25 * min_side))):
            for a_s, b_s in seeds:
                m = mask_box(a_s, b_s)
                if not np.any(m):
                    continue
                z, ok = eval_box_arrays(
                    float(gdata["s_win"][m].sum()),
                    float(gdata["b_mc_win"][m].sum()),
                    float(gdata["b2_mc_win"][m].sum()),
                    float(gdata["q_win"][m].sum()),
                    float(gdata["q2_win"][m].sum()),
                    float(gdata["w_side"][m].sum()),
                    float(gdata["cvar_side"][m].sum()),
                    mb_req,
                    ms_req,
                )
                if ok:
                    span_sum = sum(float(edges[b_s[d]] - edges[a_s[d]]) for d in range(d_dim))
                    key = (tuple(a_s), tuple(b_s))
                    beam[key] = float(z) + 1e-8 * span_sum
            if beam:
                break
        if not beam:
            # Ultimate unconstrained seed fallback so every box stays valid
            a_s, b_s = [0] * d_dim, [n_bins] * d_dim
            beam[(tuple(a_s), tuple(b_s))] = 0.0

        cur_beam = sorted(beam.items(), key=lambda kv: kv[1], reverse=True)[:beam_width]
        mb_use, ms_use = min_bkg, min_side
        if cur_beam[0][1] <= 0.0:
            mb_use, ms_use = max(1.0, 0.25 * min_bkg), max(5.0, 0.25 * min_side)

        for _ in range(n_rounds):
            nxt = dict(cur_beam)
            for (a_t, b_t), _ in cur_beam:
                a_cur, b_cur = list(a_t), list(b_t)
                base_span = sum(float(edges[b_cur[dd]] - edges[a_cur[dd]]) for dd in range(d_dim))
                for d in range(d_dim):
                    m = mask_box(a_cur, b_cur, skip=d)
                    if not np.any(m):
                        continue
                    bins_m = bidx[m, d]
                    other_span = base_span - float(edges[b_cur[d]] - edges[a_cur[d]])

                    def _pref(arr):
                        h = np.bincount(bins_m, weights=arr[m], minlength=n_bins)
                        p = np.r_[0.0, np.cumsum(h)]
                        return p[b_grid] - p[a_grid]

                    z_mat, ok_mat = eval_box_arrays(
                        _pref(gdata["s_win"]),
                        _pref(gdata["b_mc_win"]),
                        _pref(gdata["b2_mc_win"]),
                        _pref(gdata["q_win"]),
                        _pref(gdata["q2_win"]),
                        _pref(gdata["w_side"]),
                        _pref(gdata["cvar_side"]),
                        mb_use,
                        ms_use,
                    )
                    valid_ij = tri & ok_mat
                    if not np.any(valid_ij):
                        continue
                    score_mat = np.where(valid_ij, np.round(z_mat, 6) + 1e-8 * (other_span + span_grid), -np.inf)
                    flat = score_mat.ravel()
                    take = min(top_per_axis, int(np.count_nonzero(valid_ij)))
                    idx_top = np.argpartition(flat, -take)[-take:]
                    for fl in idx_top:
                        aa, bb = int(fl // k_pts), int(fl % k_pts)
                        if not valid_ij[aa, bb]:
                            continue
                        na, nb = list(a_cur), list(b_cur)
                        na[d], nb[d] = aa, bb
                        nxt[(tuple(na), tuple(nb))] = float(flat[fl])
            new_beam = sorted(nxt.items(), key=lambda kv: kv[1], reverse=True)[:beam_width]
            if [k for k, _ in new_beam] == [k for k, _ in cur_beam]:
                break
            cur_beam = new_beam

        best_a, best_b = cur_beam[0][0]
        for d in range(d_dim):
            lo_out[r, d] = np.float32(edges[best_a[d]])
            hi_out[r, d] = np.float32(max(edges[best_b[d]], edges[best_a[d]] + 0.25))
        # Remove accepted events sequentially for ordered priority SRs
        avail &= ~mask_box(best_a, best_b)
    return lo_out, hi_out


def _beam_chain_candidate(
    scores,
    w,
    w2,
    proc,
    mbin,
    window_bins,
    n_sr,
    *,
    syst_mc=0.12,
    syst_qcd=0.15,
    min_bkg=4.0,
    min_side=20.0,
):
    """Build one ordered two-sided 7D beam-search SR chain on cached calibrated scores."""
    gdata = _prepare_beam_grid_data(scores, w, w2, proc, mbin, window_bins)
    return _beam_chain_candidate_from_grid(
        gdata, n_sr, syst_mc=syst_mc, syst_qcd=syst_qcd, min_bkg=min_bkg, min_side=min_side
    )


def warmup_joint_interval_boxes(
    categories,
    arrays_by_cat,
    jets_by_cat,
    lays_by_cat,
    setups_by_cat,
    scores_nom_by_cat,
    scores_jets_by_cat,
    classifiers_by_cat,
    calibrators_by_cat,
    *,
    n_sr_by_cat,
    n_random=96,
    n_top_profile=16,
    max_spur_z=None,
    gate_mode="product",
    seed=20261127,
    log=print,
):
    """Multi-start search (fast proxy filter -> exact JAX joint profile likelihood)."""
    del max_spur_z  # Kept optional for caller compatibility; selection ranks strictly by profile-likelihood loss.
    rng = np.random.default_rng(seed)
    masks = {cat: sr_structure_template(n_sr_by_cat[cat]) for cat in categories}

    def make_box(cat, lo, hi):
        use_lo, use_hi = masks[cat]
        n_sr = n_sr_by_cat[cat]
        return IntervalBoxNetwork.from_classifier(
            classifiers_by_cat[cat],
            lo,
            hi,
            use_lo,
            use_hi,
            list(range(1, n_sr + 1)),
            calibrator=calibrators_by_cat.get(cat),
            temperature_scale=0.25,
            min_temp_ratio=0.5,
            freeze_classifier=True,
            gate_mode=gate_mode,
        )

    # Stage A: Data-driven proxy screen per category -> Stage B exact single-category profile rank
    pool = {}
    for cat in categories:
        bnet0 = make_box(cat, *_initial_candidate_bounds(n_sr_by_cat[cat], rng))
        runner = CachedScoreStatsRunner(
            lays_by_cat[cat],
            arrays_by_cat[cat],
            jets_by_cat[cat],
            scores_nom_by_cat[cat],
            scores_jets_by_cat[cat],
            bnet0,
            chunk_size=16384,
            weight_dtype=np.float64,
        )
        lay_cat = lays_by_cat[cat]
        setup_cat = setups_by_cat[cat]

        @jax.jit
        def eval_single_cat(cat_st, _lay=lay_cat, _setup=setup_cat):
            return vobj.objective(cat_st, _lay, _setup, paired=True, regularize=False)

        cands = []
        n_sr = n_sr_by_cat[cat]
        win = lay_cat.window_bins
        sc_cat = scores_nom_by_cat[cat]
        w_cat = arrays_by_cat[cat]["w"]
        w2_cat = arrays_by_cat[cat].get("w2", np.square(w_cat, dtype=np.float64))
        p_cat = arrays_by_cat[cat]["proc"]
        m_cat = arrays_by_cat[cat]["mbin"]

        # Deterministic physics-informed ABCD+syst beam-search chains spanning uncertainty regimes
        gdata = _prepare_beam_grid_data(sc_cat, w_cat, w2_cat, p_cat, m_cat, win)
        beam_candidates = []
        for syst_mc in (0.06, 0.12, 0.20, 0.30):
            for min_bkg in (2.5, 6.0, 15.0):
                lo_b, hi_b = _beam_chain_candidate_from_grid(
                    gdata, n_sr, syst_mc=syst_mc, syst_qcd=max(0.10, syst_mc), min_bkg=min_bkg, min_side=max(15.0, 2.0 * min_bkg)
                )
                beam_candidates.append((lo_b, hi_b))

        rand_candidates = [
            _initial_candidate_bounds(n_sr, rng, scores=sc_cat, w=w_cat, proc=p_cat)
            for _ in range(n_random)
        ]

        strict_cands = []
        fallback_cands = []
        for lo, hi in beam_candidates + rand_candidates:
            bnet = make_box(cat, lo, hi)
            st = runner.statistics(bnet.cuts, 1.0, True)
            T = np.asarray(st["T"])
            S2 = np.asarray(st["S2"])
            qcd_sr = T[stats.QCD, 1:].sum(axis=1)
            qcd_win = np.take(T[stats.QCD, 1:], np.asarray(win, dtype=np.int32), axis=-1).sum(axis=1)
            qcd_side = np.maximum(qcd_sr - qcd_win, 0.0)
            qcd_w2 = S2[stats.QCD, 1:].sum(axis=1)
            sig_sr = T[stats.SIGNAL, 1:].sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                neff = np.where(qcd_w2 > 0, (qcd_sr ** 2) / qcd_w2, 0.0)
            if np.all(qcd_sr > 3.0) and np.all(qcd_side > 1.5) and np.all(sig_sr > 0.15) and np.all(neff >= 5.0):
                z_proxy = known_b_asimov_fast(T, win)
                strict_cands.append((z_proxy, lo, hi, st))
            elif np.all(qcd_sr > 0.5) and np.all(qcd_side > 0.25) and np.all(sig_sr > 0.05) and np.all(neff >= 2.0):
                z_proxy = known_b_asimov_fast(T, win)
                fallback_cands.append((z_proxy, lo, hi, st))
        cands = strict_cands if strict_cands else fallback_cands
        if not strict_cands and fallback_cands:
            log(f"  {cat}: using {len(fallback_cands)} fallback positive-support SR candidates (0 passed strict tier)")
        cands.sort(key=lambda row: row[0], reverse=True)
        if not cands:
            raise RuntimeError(f"{cat}: warm-start found zero well-supported SRs in {len(beam_candidates) + n_random} candidates")
        # Rank beam candidates plus top random candidates under full systematic likelihood!
        shortlist = []
        seen_keys = set()
        min_sr_req, min_side_req, min_sig_req = (3.0, 1.5, 0.1) if strict_cands else (0.5, 0.25, 0.05)
        for lo_b, hi_b in beam_candidates:
            k_b = (tuple(np.round(lo_b.ravel(), 3)), tuple(np.round(hi_b.ravel(), 3)))
            if k_b in seen_keys:
                continue
            bnet = make_box(cat, lo_b, hi_b)
            st_b = runner.statistics(bnet.cuts, 1.0, True)
            T_b = np.asarray(st_b["T"])
            qcd_sr_b = T_b[stats.QCD, 1:].sum(axis=1)
            qcd_side_b = np.maximum(qcd_sr_b - np.take(T_b[stats.QCD, 1:], np.asarray(win, dtype=np.int32), axis=-1).sum(axis=1), 0.0)
            if np.all(qcd_sr_b > min_sr_req) and np.all(qcd_side_b > min_side_req) and np.all(T_b[stats.SIGNAL, 1:].sum(axis=1) > min_sig_req):
                seen_keys.add(k_b)
                shortlist.append((known_b_asimov_fast(T_b, win), lo_b, hi_b, st_b))
        for item in cands[: max(n_top_profile * 2, 16)]:
            k_c = (tuple(np.round(item[1].ravel(), 3)), tuple(np.round(item[2].ravel(), 3)))
            if k_c not in seen_keys:
                seen_keys.add(k_c)
                shortlist.append(item)
        del cands, runner, gdata

        scored = []
        for _, lo, hi, st in shortlist:
            sloss, saux = eval_single_cat(st)
            ok = bool(np.asarray(saux["fit_ok"]).item()) and bool(np.isfinite(float(sloss)))
            if not ok:
                continue
            scored.append((float(sloss), float(saux["Z"]), float(saux["Z_spur"]), lo, hi, st))
        if not scored:
            pool[cat] = shortlist[:n_top_profile]
            log(f"  warm-start proxy {cat}: {len(shortlist)} shortlisted, top known-B proxy Z={shortlist[0][0]:.4f}")
        else:
            scored.sort(key=lambda row: row[0])
            pool[cat] = [(row[1], row[3], row[4], row[5]) for row in scored[:n_top_profile]]
            log(
                f"  warm-start single {cat}: top single-cat Z={scored[0][1]:.4f} "
                f"Z_spur={scored[0][2]:+.3f} ({len(scored)} converged)"
            )
        del shortlist, scored

    # Exact JAX joint likelihood evaluation across top independent per-category finalists
    @jax.jit
    def eval_joint(st_dict):
        return joint_stats.category_template_objective(
            categories, st_dict, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=True
        )

    best_score = np.inf
    best_boxes = None
    best_aux = None
    n_eval = min(n_top_profile, min(len(pool[c]) for c in categories))
    for idx in range(n_eval):
        st_dict = {cat: pool[cat][idx][3] for cat in categories}
        loss, aux = eval_joint(st_dict)
        ok = bool(aux["fit_ok"]) and np.isfinite(float(loss))
        if not ok:
            continue
        if float(loss) < best_score:
            best_score = float(loss)
            best_aux = aux
            best_boxes = {cat: make_box(cat, pool[cat][idx][1], pool[cat][idx][2]) for cat in categories}

    if best_boxes is None:
        raise RuntimeError("Joint warm-start found no valid converging initial box configuration")
    log(
        f"  warm-start joint selected: hard Z={float(best_aux['joint_Z']):.4f} "
        f"(spurious={[round(float(best_aux[f'{c}_Z_spur']), 3) for c in categories]})"
    )
    return best_boxes, best_aux


def boxes_from_probability_scan(
    classifier,
    prob_boxes,
    class_names,
    *,
    raw_scores_7d=None,
    enable_sig_lo=True,
    unlock_all_axes=False,
    temperature_scale=0.5,
    min_temp_ratio=0.5,
    freeze_classifier=True,
    gate_mode="product",
):
    """Map disjoint 6-class probability boxes [(bin_idx, {cls: (lo_p, hi_p)})] onto canonical 7D log-odds IntervalBoxNetwork."""
    n_sr = len(prob_boxes)
    if n_sr < 1:
        raise ValueError("Expected at least one probability box")
    d_dim = len(class_names) + 1
    lo = np.full((n_sr, d_dim), -20.0, dtype=np.float32)
    hi = np.full((n_sr, d_dim), 20.0, dtype=np.float32)
    use_lo = np.zeros((n_sr, d_dim), dtype=bool)
    use_hi = np.zeros((n_sr, d_dim), dtype=bool)

    def _logit_prob(p):
        pc = float(np.clip(p, 1e-7, 1.0 - 1e-7))
        return float(np.log(pc / (1.0 - pc)))

    for r, (_, bounds) in enumerate(prob_boxes):
        for axis_name, (low_p, high_p) in bounds.items():
            c_idx = class_names.index(axis_name)
            d = c_idx + 1
            if low_p > 1e-12:
                use_lo[r, d] = True
                lo[r, d] = np.float32(_logit_prob(low_p))
            if high_p < 1.0 - 1e-12:
                use_hi[r, d] = True
                hi[r, d] = np.float32(max(_logit_prob(high_p) - 1e-6, lo[r, d] + 0.055))

    if (enable_sig_lo or unlock_all_axes) and raw_scores_7d is not None and len(raw_scores_7d) > 0:
        b_tmp = IntervalBoxNetwork.from_classifier(
            classifier,
            lo,
            hi,
            use_lo,
            use_hi,
            list(range(1, n_sr + 1)),
            calibrator=None,
            temperature_scale=temperature_scale,
            min_temp_ratio=min_temp_ratio,
            freeze_classifier=freeze_classifier,
            gate_mode=gate_mode,
        )
        part, _ = b_tmp.partition_from_scores(jnp.asarray(raw_scores_7d, dtype=jnp.float32), 1.0, True, 0.0)
        part_np = np.asarray(part)
        for r in range(n_sr):
            in_r = part_np[:, r + 1] > 0.5
            if not np.any(in_r):
                if unlock_all_axes:
                    use_lo[r, :] = True
                    use_hi[r, :] = True
                continue
            if enable_sig_lo and not use_lo[r, 0]:
                min_s = float(np.min(raw_scores_7d[in_r, 0]))
                lo[r, 0] = np.float32(min_s - 1.5)
                hi[r, 0] = np.float32(max(20.0, float(np.max(raw_scores_7d[in_r, 0])) + 2.0))
                use_lo[r, 0] = True
            if unlock_all_axes:
                for d in range(d_dim):
                    if not use_lo[r, d]:
                        lo[r, d] = np.float32(float(np.min(raw_scores_7d[in_r, d])) - 0.6)
                        use_lo[r, d] = True
                    if not use_hi[r, d]:
                        cand_hi = float(np.max(raw_scores_7d[in_r, d])) + 0.6
                        hi[r, d] = np.float32(max(cand_hi, float(lo[r, d]) + 0.1))
                        use_hi[r, d] = True
    elif unlock_all_axes:
        use_lo[:, :] = True
        use_hi[:, :] = True

    return IntervalBoxNetwork.from_classifier(
        classifier,
        lo,
        hi,
        use_lo,
        use_hi,
        list(range(1, n_sr + 1)),
        calibrator=None,
        temperature_scale=temperature_scale,
        min_temp_ratio=min_temp_ratio,
        freeze_classifier=freeze_classifier,
        gate_mode=gate_mode,
    )


def ensure_positive_qcd_boxes(
    box_net,
    scores_tr,
    proc_tr,
    w_tr,
    scores_va=None,
    proc_va=None,
    w_va=None,
    *,
    min_qcd_yield=2.0,
    min_qcd_entries=3,
):
    """Ensure every SR has positive QCD MC support on training and validation splits for fitted-QCD cards."""
    lo_np = np.asarray(box_net.lower, dtype=np.float32).copy()
    hi_np = np.asarray(box_net.upper(), dtype=np.float32).copy()
    use_lo = np.asarray(box_net.use_lower, dtype=bool).copy()
    use_hi = np.asarray(box_net.use_upper, dtype=bool).copy()
    n_sr = lo_np.shape[0]
    splits = [(jnp.asarray(scores_tr, dtype=jnp.float32), proc_tr == stats.QCD, np.maximum(w_tr, 0.0))]
    if scores_va is not None and proc_va is not None and w_va is not None:
        splits.append((jnp.asarray(scores_va, dtype=jnp.float32), proc_va == stats.QCD, np.maximum(w_va, 0.0)))

    def _build(lo, hi, ulo, uhi):
        return IntervalBoxNetwork.from_classifier(
            box_net.classifier,
            lo,
            hi,
            ulo,
            uhi,
            [int(i) + 1 for i in box_net.priority],
            calibrator=box_net.calibrator,
            temperature_scale=box_net.temperature_scale,
            min_temp_ratio=box_net.min_temp_ratio,
            min_span=box_net.min_span,
            freeze_classifier=box_net.freeze_classifier,
            gate_mode=box_net.gate_mode,
        )

    def _qcd_support(bnet):
        min_cnt = np.full(n_sr, np.inf)
        min_yld = np.full(n_sr, np.inf)
        for sc_s, is_q, w_s in splits:
            part, _ = bnet.partition_from_scores(sc_s, 1.0, True, 0.0)
            p_np = np.asarray(part)
            for r in range(n_sr):
                m = is_q & (p_np[:, r + 1] > 0.5)
                min_cnt[r] = min(min_cnt[r], int(m.sum()))
                min_yld[r] = min(min_yld[r], float(w_s[m].sum()))
        return min_cnt, min_yld

    cur = box_net
    for step in range(16):
        cnts, ylds = _qcd_support(cur)
        bad = (cnts < int(min_qcd_entries)) | (ylds < float(min_qcd_yield))
        if not np.any(bad):
            return cur
        for r in np.flatnonzero(bad):
            if step < 8:
                if use_hi[r, IDX_QCD]:
                    hi_np[r, IDX_QCD] += 0.35
                if use_lo[r, IDX_SIG]:
                    lo_np[r, IDX_SIG] -= 0.25
            else:
                for d in range(lo_np.shape[1]):
                    if use_lo[r, d]:
                        lo_np[r, d] -= 0.45
                    if use_hi[r, d]:
                        hi_np[r, d] += 0.45
            hi_np[r] = np.maximum(hi_np[r], lo_np[r] + float(box_net.min_span) + 0.05)
        cur = _build(lo_np, hi_np, use_lo, use_hi)
    return cur


def project_cuts_to_envelope(lower, log_span, min_span=0.05, thr_env=None, sig_min=-2.20, warp_margin=0.05):
    """Project (lower, log_span) onto the active tail-union envelope log(sig(lo0-m)/sig(hi6+m)) >= thr_env."""
    if thr_env is None:
        return lower, log_span
    m_sp = float(min_span)
    dw = float(warp_margin)
    thr = float(thr_env)
    if isinstance(lower, jax.Array) or isinstance(log_span, jax.Array):
        lo = jnp.asarray(lower, dtype=jnp.float32)
        lsp = jnp.asarray(log_span, dtype=jnp.float32)
        lo0 = jnp.maximum(lo[:, 0], jnp.asarray(float(sig_min), dtype=jnp.float32))
        y = jnp.asarray(thr, dtype=jnp.float32) + jax.nn.softplus(-(lo0 - jnp.asarray(dw, dtype=jnp.float32)))
        u6_max = -(y + jnp.log1p(-jnp.exp(-jnp.maximum(y, 1e-6)))) - jnp.asarray(dw, dtype=jnp.float32)
        lo6 = jnp.minimum(lo[:, 6], u6_max - (m_sp + 0.05))
        cur_hi6 = lo[:, 6] + jax.nn.softplus(lsp[:, 6]) + m_sp
        target_hi6 = jnp.minimum(jnp.maximum(cur_hi6, lo6 + m_sp + 1e-4), u6_max)
        span6 = jnp.maximum(target_hi6 - lo6 - m_sp, 1e-4)
        lsp6 = jnp.where(span6 > 20.0, span6, jnp.log(jnp.expm1(span6)))
        return lo.at[:, 0].set(lo0).at[:, 6].set(lo6), lsp.at[:, 6].set(lsp6)

    lo = np.asarray(lower, dtype=np.float32).copy()
    lsp = np.asarray(log_span, dtype=np.float32).copy()
    lo0 = np.maximum(lo[:, 0], np.float32(sig_min))
    d0 = -(lo0 - np.float32(dw))
    sp0 = np.where(d0 > 20.0, d0, np.log1p(np.exp(np.clip(d0, -80.0, 20.0))))
    y = np.float32(thr) + sp0
    u6_max = -(y + np.log1p(-np.exp(-np.maximum(y, 1e-6)))) - np.float32(dw)
    lo6 = np.minimum(lo[:, 6], u6_max - np.float32(m_sp + 0.05))
    s_cur = lsp[:, 6]
    sp_cur = np.where(s_cur > 20.0, s_cur, np.log1p(np.exp(np.clip(s_cur, -80.0, 20.0))))
    cur_hi6 = lo[:, 6] + sp_cur + np.float32(m_sp)
    target_hi6 = np.minimum(np.maximum(cur_hi6, lo6 + np.float32(m_sp + 1e-4)), u6_max)
    span6 = np.maximum(target_hi6 - lo6 - np.float32(m_sp), np.float32(1e-4))
    lsp6 = np.where(span6 > 20.0, span6, np.log(np.expm1(span6)))
    lo[:, 0] = lo0
    lo[:, 6] = lo6
    lsp[:, 6] = lsp6
    return lo, lsp


def project_box_to_envelope(box_net, thr_env=None, sig_min=-2.20, warp_margin=0.05):
    """Project IntervalBoxNetwork boundaries onto the active tail-union envelope and enable bounding faces."""
    if thr_env is None:
        return box_net
    lo_n, lsp_n = project_cuts_to_envelope(
        box_net.lower, box_net.log_span, min_span=box_net.min_span, thr_env=thr_env, sig_min=sig_min, warp_margin=warp_margin
    )
    use_lo = [list(r) for r in box_net.use_lower]
    use_hi = [list(r) for r in box_net.use_upper]
    for r in range(len(use_lo)):
        use_lo[r][0] = True
        use_hi[r][6] = True
    return dataclasses.replace(
        box_net,
        lower=jnp.asarray(lo_n, dtype=jnp.float32),
        log_span=jnp.asarray(lsp_n, dtype=jnp.float32),
        use_lower=tuple(tuple(v) for v in use_lo),
        use_upper=tuple(tuple(v) for v in use_hi),
    )


def ensure_valid_category_boxes(
    cat,
    box_net,
    lay,
    setup,
    nom_tr,
    jets_tr,
    sc_tr_nom,
    sc_tr_jets,
    base_tr,
    nom_va,
    jets_va,
    sc_va_nom,
    sc_va_jets,
    base_va,
    *,
    min_qcd_yield=1.5,
    min_qcd_entries=4,
    max_steps=18,
    chunk_size=131072,
    thr_env=None,
    sig_min=-2.20,
    warp_margin=0.05,
    log=print,
):
    """Ensure single-category Step-0 hard likelihood, tfmc fit, and spurious fit converge on both train and val splits."""
    rn_tr = CachedScoreStatsRunner(
        lay, nom_tr, jets_tr, sc_tr_nom, sc_tr_jets, box_net, chunk_size=chunk_size, weight_dtype=np.float64, base_stats=base_tr
    )
    rn_va = CachedScoreStatsRunner(
        lay, nom_va, jets_va, sc_va_nom, sc_va_jets, box_net, chunk_size=chunk_size, weight_dtype=np.float64, base_stats=base_va
    )

    @jax.jit
    def _obj_cat(st):
        return joint_stats.category_template_objective(
            (cat,), {cat: st}, {cat: lay}, {cat: setup}, include_spurious=True, include_window_closure=False, paired=True
        )

    def _eval_single(bnet, rn):
        st = rn.statistics(bnet.cuts, 1.0, True)
        loss, aux = _obj_cat(st)
        ok = bool(aux["fit_ok"]) and np.isfinite(float(loss))
        return ok, aux, st

    try:
        ok_tr, _, st_tr0 = _eval_single(box_net, rn_tr)
        ok_va, aux_va, st_va0 = _eval_single(box_net, rn_va)
        if ok_tr and ok_va:
            return box_net

        used_tr = np.asarray(st_tr0["T"][stats.QCD, 0]) > 0
        used_va = np.asarray(st_va0["T"][stats.QCD, 0]) > 0
        lo_np = np.asarray(box_net.lower, dtype=np.float32).copy()
        hi_np = np.asarray(box_net.upper(), dtype=np.float32).copy()
        use_lo = np.asarray(box_net.use_lower, dtype=bool).copy()
        use_hi = np.asarray(box_net.use_upper, dtype=bool).copy()
        n_sr = lo_np.shape[0]
        min_pass_bins = min(int(min(used_tr.sum(), used_va.sum())), int(setup.get("tfmc_order", 2)) + 3)

        splits = [
            (jnp.asarray(sc_tr_nom, dtype=jnp.float32), nom_tr["proc"] == stats.QCD, nom_tr["mbin"], np.maximum(nom_tr["w"], 0.0), used_tr),
            (jnp.asarray(sc_va_nom, dtype=jnp.float32), nom_va["proc"] == stats.QCD, nom_va["mbin"], np.maximum(nom_va["w"], 0.0), used_va),
        ]

        def _build(lo, hi):
            return IntervalBoxNetwork.from_classifier(
                box_net.classifier,
                lo,
                hi,
                use_lo,
                use_hi,
                [int(i) + 1 for i in box_net.priority],
                calibrator=box_net.calibrator,
                temperature_scale=box_net.temperature_scale,
                min_temp_ratio=box_net.min_temp_ratio,
                min_span=box_net.min_span,
                freeze_classifier=box_net.freeze_classifier,
                gate_mode=box_net.gate_mode,
            )

        def _qcd_checks(bnet):
            min_cnt = np.full(n_sr, np.inf)
            min_yld = np.full(n_sr, np.inf)
            min_bins = np.inf
            for sc_s, is_q, mb_s, w_s, used_s in splits:
                part, _ = bnet.partition_from_scores(sc_s, 1.0, True, 0.0)
                p_np = np.asarray(part)
                in_used_q = is_q & used_s[mb_s]
                pass_bins = np.unique(mb_s[in_used_q & (np.sum(p_np[:, 1:], axis=1) > 0.5)])
                min_bins = min(min_bins, len(pass_bins))
                for r in range(n_sr):
                    m = in_used_q & (p_np[:, r + 1] > 0.5)
                    min_cnt[r] = min(min_cnt[r], int(m.sum()))
                    min_yld[r] = min(min_yld[r], float(w_s[m].sum()))
            return min_cnt, min_yld, int(min_bins)

        cur = project_box_to_envelope(box_net, thr_env, sig_min=sig_min, warp_margin=warp_margin)
        lo_np = np.asarray(cur.lower, dtype=np.float32).copy()
        hi_np = np.asarray(cur.upper(), dtype=np.float32).copy()
        use_lo = np.asarray(cur.use_lower, dtype=bool).copy()
        use_hi = np.asarray(cur.use_upper, dtype=bool).copy()
        m_sp = float(cur.min_span)
        for step in range(int(max_steps)):
            cnts, ylds, n_pass_bins = _qcd_checks(cur)
            bad = np.flatnonzero((cnts < int(min_qcd_entries)) | (ylds < float(min_qcd_yield)))
            targets = bad if len(bad) > 0 else np.asarray([n_sr - 1 - (step % n_sr)], dtype=np.int64)
            for r in targets:
                if thr_env is not None:
                    # Stay strictly inside the active envelope while gently widening internal axes and QCD ceiling.
                    if use_hi[r, IDX_QCD]:
                        hi_np[r, IDX_QCD] += 0.25
                    for d in range(1, IDX_QCD):
                        if use_lo[r, d]:
                            lo_np[r, d] -= 0.20
                        if use_hi[r, d]:
                            hi_np[r, d] += 0.20
                    if use_lo[r, IDX_QCD]:
                        lo_np[r, IDX_QCD] -= 0.20
                    if step >= 8 and use_lo[r, IDX_SIG]:
                        lo_np[r, IDX_SIG] = max(float(sig_min), float(lo_np[r, IDX_SIG]) - 0.15)
                elif step < 8:
                    if use_hi[r, IDX_QCD]:
                        hi_np[r, IDX_QCD] += 0.30
                    if use_lo[r, IDX_SIG]:
                        lo_np[r, IDX_SIG] -= 0.20
                else:
                    for d in range(lo_np.shape[1]):
                        if use_lo[r, d]:
                            lo_np[r, d] -= 0.25
                        if use_hi[r, d]:
                            hi_np[r, d] += 0.25
                hi_np[r] = np.maximum(hi_np[r], lo_np[r] + m_sp + 0.05)
            if thr_env is not None:
                span_tmp = np.maximum(hi_np - lo_np - m_sp, 1e-4)
                lsp_tmp = np.where(span_tmp > 20.0, span_tmp, np.log(np.expm1(span_tmp)))
                lo_np, lsp_proj = project_cuts_to_envelope(
                    lo_np, lsp_tmp, min_span=m_sp, thr_env=thr_env, sig_min=sig_min, warp_margin=warp_margin
                )
                sp_p = np.where(lsp_proj > 20.0, lsp_proj, np.log1p(np.exp(np.clip(lsp_proj, -80.0, 20.0))))
                hi_np = lo_np + sp_p + m_sp
            cur = _build(lo_np, hi_np)
            cnts_n, ylds_n, n_pass_bins_n = _qcd_checks(cur)
            if np.any((cnts_n < int(min_qcd_entries)) | (ylds_n < float(min_qcd_yield))) or n_pass_bins_n < min_pass_bins:
                continue
            ok_tr, _, _ = _eval_single(cur, rn_tr)
            ok_va, aux_va, _ = _eval_single(cur, rn_va)
            if ok_tr and ok_va:
                log(
                    f"  [ensure_valid_category_boxes {cat}] repaired in {step + 1} step(s): "
                    f"va_Z={float(aux_va['joint_Z']):.4f} spur={float(aux_va[f'{cat}_Z_spur']):.3f}"
                )
                return cur
        log(
            f"  [ensure_valid_category_boxes {cat}] finished max_steps={max_steps}: "
            f"tr_ok={ok_tr} va_ok={ok_va} va_Z={float(aux_va['joint_Z']):.4f}"
        )
        return cur
    finally:
        del rn_tr, rn_va


def polish_hard_cuts(
    categories,
    boxes_by_cat,
    arrays_by_cat,
    jets_by_cat,
    lays_by_cat,
    setups_by_cat,
    scores_nom_by_cat,
    scores_jets_by_cat,
    *,
    base_stats_by_cat=None,
    step_sizes=(0.15, 0.05, 0.015),
    max_spur_z=None,
    log=print,
):
    """Verify optimality and apply fast nominal-screened coordinate polish on exact hard-cut templates."""
    del max_spur_z
    runners = {
        cat: CachedScoreStatsRunner(
            lays_by_cat[cat],
            arrays_by_cat[cat],
            jets_by_cat[cat],
            scores_nom_by_cat[cat],
            scores_jets_by_cat[cat],
            boxes_by_cat[cat],
            chunk_size=65536,
            weight_dtype=np.float64,
            base_stats=None if base_stats_by_cat is None else base_stats_by_cat.get(cat),
        )
        for cat in categories
    }

    @jax.jit
    def eval_joint(st_dict):
        return joint_stats.category_template_objective(
            categories, st_dict, lays_by_cat, setups_by_cat, include_spurious=True, include_window_closure=False, paired=True
        )

    cur_boxes = dict(boxes_by_cat)
    cur_stats = {cat: runners[cat].statistics(cur_boxes[cat].cuts, 1.0, True) for cat in categories}
    cur_loss, cur_aux = eval_joint(cur_stats)
    cur_obj = float(cur_loss)
    cur_ok = bool(cur_aux["fit_ok"]) and np.isfinite(cur_obj)
    log(f"  hard-cut polish start: ok={cur_ok} Z={float(cur_aux['joint_Z']):.4f} loss={cur_obj:.4f}")

    for delta in step_sizes:
        improved = 0
        for cat in categories:
            bnet = cur_boxes[cat]
            lo_np = np.asarray(bnet.lower).copy()
            lsp_np = np.asarray(bnet.log_span).copy()
            k_sr, d_dim = lo_np.shape
            for r in range(k_sr):
                for d in range(d_dim):
                    params_to_try = []
                    if bnet.use_lower[r][d]:
                        params_to_try.append(("lower", +delta))
                        params_to_try.append(("lower", -delta))
                    if bnet.use_upper[r][d]:
                        params_to_try.append(("log_span", +delta))
                        params_to_try.append(("log_span", -delta))
                    lower_scale = 0.1 if bnet.calibrator is not None else 1.0
                    for param_name, step in params_to_try:
                        cand_lo = lo_np.copy()
                        cand_lsp = lsp_np.copy()
                        if param_name == "lower":
                            cand_lo[r, d] += step * lower_scale
                        else:
                            cand_lsp[r, d] += step
                        cand_box = eqx.tree_at(
                            lambda m: (m.lower, m.log_span),
                            bnet,
                            (jnp.asarray(cand_lo), jnp.asarray(cand_lsp)),
                        )
                        screen_stats = dict(cur_stats)
                        screen_stats[cat] = runners[cat].nominal_statistics(
                            cand_box.cuts, 1.0, True, cur_stats[cat]["Yjet"], cur_stats[cat]["Y2jet"]
                        )
                        s_loss, s_aux = eval_joint(screen_stats)
                        s_ok = bool(s_aux["fit_ok"]) and np.isfinite(float(s_loss))
                        if not s_ok or (cur_ok and not (float(s_loss) < cur_obj - 5e-5)):
                            continue
                        cand_stats = dict(cur_stats)
                        cand_stats[cat] = runners[cat].statistics(cand_box.cuts, 1.0, True)
                        loss, aux = eval_joint(cand_stats)
                        ok = bool(aux["fit_ok"]) and np.isfinite(float(loss))
                        if not ok:
                            continue
                        if (not cur_ok) or float(loss) < cur_obj - 1e-4:
                            cur_ok = True
                            cur_obj = float(loss)
                            cur_aux = aux
                            cur_boxes[cat] = cand_box
                            cur_stats = cand_stats
                            lo_np, lsp_np = cand_lo, cand_lsp
                            bnet = cand_box
                            improved += 1
        log(f"  hard-cut polish step={delta:.3f}: accepted={improved}, ok={cur_ok} Z={float(cur_aux['joint_Z']):.4f} loss={cur_obj:.4f}")
    return cur_boxes, cur_aux
