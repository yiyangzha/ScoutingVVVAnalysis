"""Shared Stage 2 evaluation metrics, MC-safe SR carving, QCD decorrelation, Data SB diagnostics, & GEN purity.

Used identically across Paradigm A and Paradigm B on the exact same hadronic pool:
  - Always enforces strict Data blinding (asserts 0 Data events in Pass [50, 150] GeV).
  - Evaluates Pass = (fit_vsc >= 0.10), Fail_near = (0.01 <= fit_vsc < 0.10), Fail_far = (fit_vsc < 0.01).
  - Enforces finite-MC & Data sideband floors on estimated raw counts sum(inv_keep_prob) of kept rows,
    reporting kept-row counts beside them.
  - Reports ROC AUC, eff@FPR=1e-3 / 1e-4, MC-safe K-SR Z_syst20_tot, Z_syst20_qcd, Z_stat,
    weighted QCD DisCo & Jensen-Shannon divergence (Pass_win & Fail_near), MC QCD linear-TF nonclosure,
    per-SR GEN 0-lep purity, and diagnostic-only blinded Data SB closure (with union-masked MC SB).
"""

from __future__ import annotations

import numpy as np

_TRAPZ = getattr(np, "trapezoid", None) or np.trapz
_SR_QUANTILE_GRID = np.linspace(0.45, 0.996, 80)


def _empty_floor_binding() -> dict:
    return {
        "any_floor_bound": False,
        "qcd_floor_bound": False,
        "data_floor_bound": False,
        "per_sr": [],
        "Z_syst_no_floors": None,
        "delta_Z_from_floors": None,
    }


def _non_evaluable_sr(reason: str, *, bkg_syst_frac: float = 0.20) -> dict:
    return {
        "evaluable": False,
        "reason": reason,
        "bkg_syst_frac": float(bkg_syst_frac),
        "Z_syst20_tot": None,
        "Z_syst20_qcd": None,
        "Z_syst_tot": None,
        "Z_syst_qcd": None,
        "Z_syst05_tot": None,
        "Z_syst05_qcd": None,
        "Z_stat": None,
        "n_srs": 0,
        "floor_binding": _empty_floor_binding(),
        "gen_0lep_purity_mean": None,
        "gen_0lep_purity_min": None,
        "max_slope_mc": None,
        "max_data_tf_ratio": None,
        "max_abs_nonclosure_near": None,
        "max_abs_nonclosure_far": None,
        "decorrelation": {},
        "diagnostics": {"diagnostic_only": True, "max_data_tf_ratio": None},
        "sr_cuts": [],
        "srs": [],
    }


def _weighted_midrank_cdf_np(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute weighted empirical mid-rank CDF in (0, 1) (invariant to any strictly monotone transform)."""
    xv = np.asarray(x, dtype=np.float64)
    wv = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    tot = float(np.sum(wv))
    if len(xv) == 0 or tot <= 0.0:
        raise ValueError("Empty or non-positive weights in _weighted_midrank_cdf_np")
    order = np.argsort(xv, kind="mergesort")
    xs = xv[order]
    cw = np.cumsum(wv[order])
    idx_lo = np.searchsorted(xs, xv, side="left")
    idx_hi = np.searchsorted(xs, xv, side="right")
    w_lt = np.where(idx_lo > 0, cw[np.maximum(idx_lo - 1, 0)], 0.0)
    w_le = np.where(idx_hi > 0, cw[np.maximum(idx_hi - 1, 0)], 0.0)
    return (0.5 * (w_lt + w_le) / tot).astype(np.float64)


def _weighted_quantile_np(x: np.ndarray, w: np.ndarray, q: float) -> float:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = w[order]
    cw = np.cumsum(ws)
    idx = int(np.searchsorted(cw, q * cw[-1], side="left"))
    idx = min(max(idx, 0), len(xs) - 1)
    return float(xs[idx])


def _weighted_disco_sq_np(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w_pos = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    sw = float(np.sum(w_pos))
    if sw <= 0.0 or len(x) < 16:
        return 0.0
    wn = w_pos / sw
    w_sqrt = np.sqrt(wn)
    A = np.abs(x[:, None] - x[None, :])
    a_r = A @ wn
    a_m = float(wn @ a_r)
    A -= a_r[:, None]
    A -= a_r[None, :]
    A += a_m
    A *= w_sqrt[:, None]
    A *= w_sqrt[None, :]
    B = np.abs(y[:, None] - y[None, :])
    b_r = B @ wn
    b_m = float(wn @ b_r)
    B -= b_r[:, None]
    B -= b_r[None, :]
    B += b_m
    B *= w_sqrt[:, None]
    B *= w_sqrt[None, :]
    vc_xy = float(np.vdot(A, B))
    vc_xx = float(np.vdot(A, A))
    vc_yy = float(np.vdot(B, B))
    denom = float(np.sqrt(max(vc_xx * vc_yy, 1e-18)))
    return float(vc_xy / denom)


def _weighted_jsd_base2(m_vals: np.ndarray, w_vals: np.ndarray, pass_mask: np.ndarray, bins: np.ndarray) -> float | None:
    if not np.any(pass_mask) or np.all(pass_mask):
        return None
    hp, _ = np.histogram(m_vals[pass_mask], bins=bins, weights=w_vals[pass_mask])
    hf, _ = np.histogram(m_vals[~pass_mask], bins=bins, weights=w_vals[~pass_mask])
    sp = float(np.sum(hp))
    sf = float(np.sum(hf))
    if sp <= 0.0 or sf <= 0.0:
        return None
    p = hp.astype(np.float64) / sp
    q = hf.astype(np.float64) / sf
    m = 0.5 * (p + q)
    jsd = 0.0
    nz_p = p > 0.0
    nz_q = q > 0.0
    if np.any(nz_p):
        jsd += 0.5 * float(np.sum(p[nz_p] * np.log2(p[nz_p] / m[nz_p])))
    if np.any(nz_q):
        jsd += 0.5 * float(np.sum(q[nz_q] * np.log2(q[nz_q] / m[nz_q])))
    return float(max(0.0, jsd))


def compute_qcd_decorrelation_metrics(
    score: np.ndarray,
    fit_m: np.ndarray,
    fit_vsc: np.ndarray,
    w: np.ndarray,
    is_mc: np.ndarray,
    is_qcd: np.ndarray,
    *,
    seed: int = 20261213,
) -> dict[str, float | None]:
    """Compute weighted QCD DisCo and JSD (at 5% & 1% QCD eff) in Pass_win [50,150] and Fail_near [20,250].

    Both DisCo and JSD operate on the QCD-weighted rank-CDF of the score in the evaluated subset,
    making them shift-invariant across prior calibrations and directly comparable across arms.
    """
    sc = np.asarray(score, dtype=np.float64)
    fm = np.asarray(fit_m, dtype=np.float64)
    vsc = np.asarray(fit_vsc, dtype=np.float64)
    wt = np.asarray(w, dtype=np.float64)
    qcd_pos = (is_mc == 1) & (is_qcd == 1) & (wt > 0.0) & np.isfinite(sc) & np.isfinite(fm)

    out: dict[str, float | None] = {}
    regions = (
        ("pass_win", qcd_pos & (vsc >= 0.10) & (fm >= 50.0) & (fm <= 150.0), 50.0, 150.0, np.linspace(50.0, 150.0, 11)),
        ("fail_near", qcd_pos & (vsc >= 0.01) & (vsc < 0.10) & (fm >= 20.0) & (fm <= 250.0), 20.0, 250.0, np.linspace(20.0, 250.0, 24)),
    )
    for rname, rmask, m_lo, m_hi, bins in regions:
        n_r = int(np.sum(rmask))
        if n_r < 32:
            out[f"qcd_disco_{rname}"] = None
            out[f"qcd_jsd_5pct_{rname}"] = None
            out[f"qcd_jsd_1pct_{rname}"] = None
            continue
        s_r = sc[rmask]
        m_r = fm[rmask]
        w_r = wt[rmask]
        r_r = _weighted_midrank_cdf_np(s_r, w_r)
        mn_r = (m_r - m_lo) / max(m_hi - m_lo, 1.0)

        if n_r > 4096:
            pw = w_r / float(np.sum(w_r))
            vals = []
            for rep_i in range(3):
                rng = np.random.default_rng(seed + (101 if rname == "pass_win" else 202) + rep_i)
                pick = rng.choice(n_r, size=4096, replace=True, p=pw)
                vals.append(_weighted_disco_sq_np(r_r[pick], mn_r[pick], np.ones(4096, dtype=np.float64)))
            disco_val = float(np.mean(vals))
        else:
            disco_val = _weighted_disco_sq_np(r_r, mn_r, w_r)

        thr_5 = _weighted_quantile_np(r_r, w_r, 0.95)
        thr_1 = _weighted_quantile_np(r_r, w_r, 0.99)
        jsd_5 = _weighted_jsd_base2(m_r, w_r, r_r >= thr_5, bins)
        jsd_1 = _weighted_jsd_base2(m_r, w_r, r_r >= thr_1, bins)

        out[f"qcd_disco_{rname}"] = round(disco_val, 6)
        out[f"qcd_jsd_5pct_{rname}"] = round(jsd_5, 6) if jsd_5 is not None else None
        out[f"qcd_jsd_1pct_{rname}"] = round(jsd_1, 6) if jsd_1 is not None else None
    return out


def roc_auc_and_tail(y: np.ndarray, s: np.ndarray, w: np.ndarray, *, min_per_class: int = 10) -> dict:
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if np.any(~np.isfinite(s)) or np.any(~np.isfinite(w)):
        raise ValueError("Non-finite score or weight passed to roc_auc_and_tail")
    pos_w = w > 0.0
    n_nonpos_w = int(np.sum(~pos_w))
    y, s, w = y[pos_w], s[pos_w], w[pos_w]

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    sw_pos = float(np.sum(w[y == 1]))
    sw_neg = float(np.sum(w[y == 0]))
    if n_pos < min_per_class or n_neg < min_per_class or sw_pos <= 0.0 or sw_neg <= 0.0:
        return {
            "evaluable": False,
            "reason": f"insufficient_events(n_pos={n_pos},n_neg={n_neg})",
            "auc": None,
            "eff_1e3": None,
            "eff_1e4": None,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_nonpos_w": n_nonpos_w,
        }

    # Tie-safe ROC curve: group identical score values before integrating
    order = np.argsort(s, kind="mergesort")[::-1]
    s_o, y_o, w_o = s[order], y[order], w[order]
    cw_pos = np.cumsum(w_o * (y_o == 1))
    cw_neg = np.cumsum(w_o * (y_o == 0))
    distinct_end = np.r_[np.flatnonzero(np.diff(s_o) != 0.0), len(s_o) - 1]
    tpr = np.r_[0.0, cw_pos[distinct_end] / sw_pos]
    fpr = np.r_[0.0, cw_neg[distinct_end] / sw_neg]
    auc = float(_TRAPZ(tpr, fpr))
    eff_1e3 = float(np.interp(1e-3, fpr, tpr))
    eff_1e4 = float(np.interp(1e-4, fpr, tpr))
    return {
        "evaluable": True,
        "auc": auc,
        "eff_1e3": eff_1e3,
        "eff_1e4": eff_1e4,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_nonpos_w": n_nonpos_w,
    }


def _mc_qcd_linear_tf_nonclosure(
    pass_mask: np.ndarray,
    fail_mask: np.ndarray,
    fit_m: np.ndarray,
    w: np.ndarray,
    in_sb_lo: np.ndarray,
    in_sb_hi: np.ndarray,
    in_win: np.ndarray,
) -> tuple[float | None, float | None]:
    """Linear sideband TF prediction in [50, 150] GeV and relative nonclosure vs true Pass-window MC QCD."""
    b_true_win = float(np.sum(w[pass_mask & in_win]))
    if b_true_win <= 0.0:
        return None, None
    p_lo = float(np.sum(w[pass_mask & in_sb_lo]))
    p_hi = float(np.sum(w[pass_mask & in_sb_hi]))
    m_f_lo = fail_mask & in_sb_lo
    m_f_hi = fail_mask & in_sb_hi
    f_lo = float(np.sum(w[m_f_lo]))
    f_hi = float(np.sum(w[m_f_hi]))
    if f_lo <= 0.0 or f_hi <= 0.0:
        return None, None
    x_lo = float(np.sum(w[m_f_lo] * fit_m[m_f_lo]) / f_lo)
    x_hi = float(np.sum(w[m_f_hi] * fit_m[m_f_hi]) / f_hi)
    if x_hi <= x_lo:
        return None, None
    tf_lo = p_lo / f_lo
    tf_hi = p_hi / f_hi
    m_f_win = fail_mask & in_win
    tf_win = np.maximum(tf_lo + (tf_hi - tf_lo) * (fit_m[m_f_win] - x_lo) / (x_hi - x_lo), 0.0)
    b_pred = float(np.sum(w[m_f_win] * tf_win))
    nonclos = (b_pred - b_true_win) / b_true_win
    return b_pred, nonclos


def eval_channel_or_union(
    score: np.ndarray,
    fit_m: np.ndarray,
    fit_vsc: np.ndarray,
    w: np.ndarray,
    is_mc: np.ndarray,
    is_sig: np.ndarray,
    is_qcd: np.ndarray,
    gen_mult: np.ndarray,
    *,
    n_srs: int = 3,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_fail_sb: float = 50.0,
    bkg_syst_frac: float = 0.20,
    w_base: np.ndarray | None = None,
    inv_keep_prob: np.ndarray | None = None,
    other_fit_m: np.ndarray | None = None,
    precomputed_decor: dict[str, float | None] | None = None,
) -> dict:
    """Carve up to n_srs nested Pass SRs (fit_vsc >= 0.10) on MC & compute decorrelation, purity, and Data diagnostics."""
    if isinstance(bkg_syst_frac, bool) or not isinstance(bkg_syst_frac, (int, float)) or not np.isfinite(float(bkg_syst_frac)) or float(bkg_syst_frac) < 0.0:
        raise ValueError(f"bkg_syst_frac must be a finite non-negative float, got {bkg_syst_frac!r}")
    syst_f = float(bkg_syst_frac)
    score = np.asarray(score, dtype=np.float64)
    fit_m = np.asarray(fit_m, dtype=np.float64)
    fit_vsc = np.asarray(fit_vsc, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    w_b = w if w_base is None else np.asarray(w_base, dtype=np.float64)
    ikp = np.ones_like(w, dtype=np.float64) if inv_keep_prob is None else np.asarray(inv_keep_prob, dtype=np.float64)
    other_m = None if other_fit_m is None else np.asarray(other_fit_m, dtype=np.float64)

    # Strict Data blinding assertion on ALL Data rows (including non-finite fit_vsc or Pass mass)
    da_all = is_mc == 0
    if np.any(da_all):
        vsc_d = fit_vsc[da_all]
        m_d = fit_m[da_all]
        bad_d = (~np.isfinite(vsc_d)) | (
            np.isfinite(vsc_d)
            & (vsc_d >= 0.10)
            & ((~np.isfinite(m_d)) | ((m_d >= 50.0) & (m_d <= 150.0)))
        )
        n_bad_d = int(np.sum(bad_d))
        assert n_bad_d == 0, f"BLINDING VIOLATION in eval_channel_or_union: {n_bad_d} hits!"

    in_pk = (fit_m >= 65.0) & (fit_m <= 115.0)
    in_win = (fit_m >= 50.0) & (fit_m <= 150.0)
    in_sb_lo = (fit_m >= 20.0) & (fit_m < 50.0)
    in_sb_hi = (fit_m > 150.0) & (fit_m <= 250.0)
    in_sb = in_sb_lo | in_sb_hi
    valid_m = (fit_m >= 20.0) & (fit_m <= 250.0)

    mc_m = (is_mc == 1) & valid_m
    da_m = (is_mc == 0) & valid_m
    active_m = mc_m | da_m
    if (
        np.any(~np.isfinite(score[active_m]))
        or np.any(~np.isfinite(w[active_m]))
        or np.any(~np.isfinite(w_b[active_m]))
        or np.any(~np.isfinite(ikp[active_m]))
        or np.any(ikp[active_m] <= 0.0)
    ):
        raise ValueError("Non-finite score/weight/inv_keep_prob in eval_channel_or_union active events")

    mc_pass = mc_m & (fit_vsc >= 0.10)
    da_pass_sb = da_m & (fit_vsc >= 0.10) & in_sb

    # Identical union-blinding mask for MC sidebands when comparing against union-blinded Data
    if other_m is not None:
        mc_union_unblinded = ~((other_m >= 50.0) & (other_m <= 150.0))
    else:
        mc_union_unblinded = np.ones_like(mc_m, dtype=bool)

    fail_sb_q = float(np.sum(w[mc_m & (is_qcd == 1) & (fit_vsc >= 0.01) & (fit_vsc < 0.10) & in_sb]))
    if fail_sb_q < min_fail_sb:
        return _non_evaluable_sr(
            f"insufficient_fail_near_qcd_sb({fail_sb_q:.2f}<{min_fail_sb})", bkg_syst_frac=syst_f
        )

    sig_scores = score[mc_pass & (is_sig == 1)]
    if len(sig_scores) < 50:
        return _non_evaluable_sr(
            f"insufficient_mc_pass_signal({len(sig_scores)}<50)", bkg_syst_frac=syst_f
        )

    s_pk = np.where(mc_pass & (is_sig == 1) & in_pk, w, 0.0)
    q_pk = np.where(mc_pass & (is_qcd == 1) & in_pk, w, 0.0)
    b_pk = np.where(mc_pass & (is_sig == 0) & in_pk, w, 0.0)
    q_est_raw_pk = np.where(mc_pass & (is_qcd == 1) & in_pk, ikp, 0.0)
    q_kept_pk = np.where(mc_pass & (is_qcd == 1) & in_pk, 1, 0)
    da_est_raw_sb = np.where(da_pass_sb, ikp, 0.0)

    sc_p = score[mc_pass]
    ord_p = np.argsort(sc_p, kind="mergesort")
    sc_p = sc_p[ord_p]
    cs_s_pk = np.r_[0.0, np.cumsum(s_pk[mc_pass][ord_p])]
    cs_b_pk = np.r_[0.0, np.cumsum(b_pk[mc_pass][ord_p])]
    cs_q_er = np.r_[0.0, np.cumsum(q_est_raw_pk[mc_pass][ord_p])]
    w2_b_all = np.where(mc_pass & (is_sig == 0) & in_pk, w * w_b, 0.0)
    cs_w2_b = np.r_[0.0, np.cumsum(w2_b_all[mc_pass][ord_p])]

    sc_d = score[da_pass_sb]
    ord_d = np.argsort(sc_d, kind="mergesort")
    sc_d = sc_d[ord_d]
    cs_da_er = np.r_[0.0, np.cumsum(da_est_raw_sb[da_pass_sb][ord_d])]

    cands = np.sort(np.unique(np.quantile(sig_scores, _SR_QUANTILE_GRID)))[::-1]

    def _carve(qcd_floor: float, data_floor: float) -> tuple[list[tuple[float, float]], list[dict], float]:
        chosen_out: list[tuple[float, float]] = []
        per_sr_flags: list[dict] = []
        z2_acc = 0.0
        upper_c = np.inf
        for sr_step in range(n_srs):
            best_z2_c, best_lo_c = -1.0, None
            max_z2_qcd_blk = -1.0
            max_z2_da_blk = -1.0
            p_hi = len(sc_p) if np.isinf(upper_c) else int(np.searchsorted(sc_p, upper_c, side="left"))
            d_hi = len(sc_d) if np.isinf(upper_c) else int(np.searchsorted(sc_d, upper_c, side="left"))
            for lo in cands:
                if lo >= upper_c:
                    continue
                p_lo = int(np.searchsorted(sc_p, lo, side="left"))
                d_lo = int(np.searchsorted(sc_d, lo, side="left"))
                s_val = float(cs_s_pk[p_hi] - cs_s_pk[p_lo])
                b_val = float(cs_b_pk[p_hi] - cs_b_pk[p_lo])
                if s_val <= 0.0 or b_val <= 0.0:
                    continue
                w2_b = float(cs_w2_b[p_hi] - cs_w2_b[p_lo])
                z2 = (s_val * s_val) / max(b_val + w2_b + (syst_f * b_val) ** 2, 1e-12)
                q_ok = (cs_q_er[p_hi] - cs_q_er[p_lo]) >= qcd_floor
                da_ok = (cs_da_er[d_hi] - cs_da_er[d_lo]) >= data_floor
                if not q_ok:
                    max_z2_qcd_blk = max(max_z2_qcd_blk, z2)
                if not da_ok:
                    max_z2_da_blk = max(max_z2_da_blk, z2)
                if q_ok and da_ok and z2 > best_z2_c:
                    best_z2_c, best_lo_c = z2, float(lo)
            q_bound = max_z2_qcd_blk > best_z2_c
            d_bound = max_z2_da_blk > best_z2_c
            per_sr_flags.append(
                {
                    "sr": sr_step,
                    "qcd_floor_bound": bool(q_bound),
                    "data_floor_bound": bool(d_bound),
                    "cut_found": best_lo_c is not None,
                }
            )
            if best_lo_c is None:
                break
            chosen_out.append((best_lo_c, upper_c))
            z2_acc += best_z2_c
            upper_c = best_lo_c
        return chosen_out, per_sr_flags, z2_acc

    chosen, per_sr_floor_flags, _ = _carve(float(min_raw_qcd_pk), float(min_raw_data_sb))

    if not chosen:
        res_empty = _non_evaluable_sr("no_valid_sr_above_floors", bkg_syst_frac=syst_f)
        res_empty["floor_binding"] = {
            "any_floor_bound": any(s["qcd_floor_bound"] or s["data_floor_bound"] for s in per_sr_floor_flags),
            "qcd_floor_bound": any(s["qcd_floor_bound"] for s in per_sr_floor_flags),
            "data_floor_bound": any(s["data_floor_bound"] for s in per_sr_floor_flags),
            "per_sr": per_sr_floor_flags,
            "Z_syst_no_floors": None,
            "delta_Z_from_floors": None,
        }
        if min_raw_qcd_pk > 0 or min_raw_data_sb > 0:
            c_nf, _, z2_nf = _carve(0.0, 0.0)
            if c_nf:
                res_empty["floor_binding"]["Z_syst_no_floors"] = float(np.sqrt(z2_nf))
                res_empty["floor_binding"]["any_floor_bound"] = True
        return res_empty

    decor_metrics = (
        dict(precomputed_decor)
        if precomputed_decor is not None
        else compute_qcd_decorrelation_metrics(score, fit_m, fit_vsc, w, is_mc, is_qcd)
    )

    z2_tot, z2_qcd, z2_stat = 0.0, 0.0, 0.0
    z2_tot_syst, z2_qcd_syst = 0.0, 0.0
    max_slope_mc: float | None = None
    max_tf_ratio_data: float | None = None
    max_abs_nc_near: float | None = None
    max_abs_nc_far: float | None = None
    s_sum_purity = 0.0
    s0lep_sum_purity = 0.0
    pur_min: float | None = None
    sr_details = []

    mc_fn = mc_m & (is_qcd == 1) & (fit_vsc >= 0.01) & (fit_vsc < 0.10)
    mc_ff = mc_m & (is_qcd == 1) & (fit_vsc < 0.01)
    da_fn_lo = float(np.sum(w[da_m & (fit_vsc >= 0.01) & (fit_vsc < 0.10) & in_sb_lo]))
    da_fn_hi = float(np.sum(w[da_m & (fit_vsc >= 0.01) & (fit_vsc < 0.10) & in_sb_hi]))
    # Fail_near is unblinded in Data, so MC Fail_near uses no union-blinding mask either (R-07)
    mc_fn_lo = float(np.sum(w[mc_fn & in_sb_lo]))
    mc_fn_hi = float(np.sum(w[mc_fn & in_sb_hi]))

    for sr_i, (lo, hi) in enumerate(chosen):
        m = mc_pass & (score >= lo) & (score < hi)
        s_val = float(np.sum(s_pk[m]))
        q_val = float(np.sum(q_pk[m]))
        b_val = float(np.sum(b_pk[m]))
        bm = m & (is_sig == 0) & in_pk
        w2_b = float(np.sum(w[bm] * w_b[bm]))
        z2_tot += (s_val * s_val) / max(b_val + w2_b + (0.20 * b_val) ** 2, 1e-12)
        z2_qcd += (s_val * s_val) / max(b_val + w2_b + (0.20 * q_val) ** 2, 1e-12)
        z2_tot_syst += (s_val * s_val) / max(b_val + w2_b + (syst_f * b_val) ** 2, 1e-12)
        z2_qcd_syst += (s_val * s_val) / max(b_val + w2_b + (syst_f * q_val) ** 2, 1e-12)
        z2_stat += (s_val * s_val) / max(b_val + w2_b, 1e-12)

        # GEN 0-lep (all-had=0 or had+Zinv=1) purity in SR
        m_sig_pk = m & (is_sig == 1) & in_pk
        s_0lep = float(np.sum(w[m_sig_pk & ((gen_mult == 0) | (gen_mult == 1))]))
        pur_0lep = s_0lep / s_val if s_val > 0.0 else None
        if pur_0lep is not None:
            s_sum_purity += s_val
            s0lep_sum_purity += s_0lep
            pur_min = pur_0lep if pur_min is None else min(pur_min, pur_0lep)

        # Diagnostic only: blinded Data SB TF slope vs union-masked MC Pass SB
        m_da_sr = da_pass_sb & (score >= lo) & (score < hi)
        dp_lo = float(np.sum(w[m_da_sr & in_sb_lo]))
        dp_hi = float(np.sum(w[m_da_sr & in_sb_hi]))
        if dp_lo > 0.0 and dp_hi > 0.0 and da_fn_lo > 0.0 and da_fn_hi > 0.0:
            tf_da_lo = dp_lo / da_fn_lo
            tf_da_hi = dp_hi / da_fn_hi
            tf_hi_over_lo = tf_da_hi / tf_da_lo
            tf_ratio = max(tf_hi_over_lo, tf_da_lo / tf_da_hi)
            max_tf_ratio_data = tf_ratio if max_tf_ratio_data is None else max(max_tf_ratio_data, tf_ratio)
        else:
            tf_hi_over_lo = None

        mp_bkg_u = mc_pass & (score >= lo) & (score < hi) & (is_sig == 0) & in_sb & mc_union_unblinded
        mc_p_lo_u = float(np.sum(w[mp_bkg_u & in_sb_lo]))
        mc_p_hi_u = float(np.sum(w[mp_bkg_u & in_sb_hi]))
        if mc_p_lo_u > 0.0 and mc_p_hi_u > 0.0 and mc_fn_lo > 0.0 and mc_fn_hi > 0.0:
            mc_tf_hi_over_lo = (mc_p_hi_u / mc_fn_hi) / (mc_p_lo_u / mc_fn_lo)
        else:
            mc_tf_hi_over_lo = None
        mc_sb_tot = mc_p_lo_u + mc_p_hi_u
        da_sb_tot = dp_lo + dp_hi
        mc_over_da_sb = (mc_sb_tot / da_sb_tot) if da_sb_tot > 0.0 else None

        # MC QCD SB slope & Fail_near / Fail_far linear-TF nonclosure
        mp_qcd = mc_pass & (score >= lo) & (score < hi) & (is_qcd == 1)
        mp_sb = mp_qcd & in_sb
        mf_sb = mc_fn & in_sb
        if np.sum(mp_sb) >= 15 and np.sum(mf_sb) >= 50:
            bins = np.array([20.0, 50.0, 150.0, 200.0, 250.0])
            hp, _ = np.histogram(fit_m[mp_sb], bins=bins, weights=w[mp_sb])
            hf, _ = np.histogram(fit_m[mf_sb], bins=bins, weights=w[mf_sb])
            if np.sum(hp) > 0 and np.sum(hf) > 0:
                rp = (hp / np.sum(hp)) / np.maximum(hf / np.sum(hf), 1e-8)
                xm = 0.5 * (bins[:-1] + bins[1:])
                ok_b = (hf > 0) & np.isfinite(rp)
                if np.sum(ok_b) >= 3:
                    sl_val = float(abs(np.polyfit((xm[ok_b] - 100.0) / 100.0, rp[ok_b], 1)[0]))
                    max_slope_mc = sl_val if max_slope_mc is None else max(max_slope_mc, sl_val)

        b_near, nc_near = _mc_qcd_linear_tf_nonclosure(mp_qcd, mc_fn, fit_m, w, in_sb_lo, in_sb_hi, in_win)
        b_far, nc_far = _mc_qcd_linear_tf_nonclosure(mp_qcd, mc_ff, fit_m, w, in_sb_lo, in_sb_hi, in_win)
        if nc_near is not None:
            max_abs_nc_near = abs(nc_near) if max_abs_nc_near is None else max(max_abs_nc_near, abs(nc_near))
        if nc_far is not None:
            max_abs_nc_far = abs(nc_far) if max_abs_nc_far is None else max(max_abs_nc_far, abs(nc_far))
        rel_nf = (
            abs(b_near - b_far) / b_near
            if (b_near is not None and b_far is not None and b_near > 0.0)
            else None
        )

        sr_details.append(
            {
                "sr": sr_i,
                "lo": lo,
                "hi": float(hi) if np.isfinite(hi) else None,
                "S": round(s_val, 3),
                "B": round(b_val, 3),
                "B_qcd": round(q_val, 3),
                "est_raw_qcd_pk": round(float(np.sum(q_est_raw_pk[m])), 2),
                "n_kept_qcd_pk": int(np.sum(q_kept_pk[m])),
                "est_raw_data_sb": round(float(np.sum(da_est_raw_sb[m_da_sr])), 2),
                "n_kept_data_sb": int(np.sum(m_da_sr)),
                "gen_0lep_purity": round(pur_0lep, 4) if pur_0lep is not None else None,
                "nonclosure_lin_near": round(nc_near, 4) if nc_near is not None else None,
                "nonclosure_lin_far": round(nc_far, 4) if nc_far is not None else None,
                "rel_diff_near_vs_far": round(rel_nf, 4) if rel_nf is not None else None,
                "diagnostics": {
                    "diagnostic_only": True,
                    "data_tf_hi_over_lo": round(tf_hi_over_lo, 3) if tf_hi_over_lo is not None else None,
                    "mc_sb_union_masked_tf_hi_over_lo": round(mc_tf_hi_over_lo, 3) if mc_tf_hi_over_lo is not None else None,
                    "mc_over_data_sb_yield_ratio": round(mc_over_da_sb, 3) if mc_over_da_sb is not None else None,
                },
            }
        )

    pur_mean = (s0lep_sum_purity / s_sum_purity) if s_sum_purity > 0.0 else None
    z_syst_tot_val = float(np.sqrt(z2_tot_syst))
    z_syst_qcd_val = float(np.sqrt(z2_qcd_syst))

    qcd_fb = any(s["qcd_floor_bound"] for s in per_sr_floor_flags)
    data_fb = any(s["data_floor_bound"] for s in per_sr_floor_flags)
    if min_raw_qcd_pk > 0 or min_raw_data_sb > 0:
        c_nf, _, z2_nf = _carve(0.0, 0.0)
        z_nf = float(np.sqrt(z2_nf)) if c_nf else None
    else:
        z_nf = z_syst_tot_val
    delta_z_floors = (z_syst_tot_val - z_nf) if z_nf is not None else None
    any_fb = bool(qcd_fb or data_fb or (z_nf is not None and z_nf > z_syst_tot_val + 1e-12))

    out = {
        "evaluable": True,
        "bkg_syst_frac": syst_f,
        "Z_syst20_tot": float(np.sqrt(z2_tot)),
        "Z_syst20_qcd": float(np.sqrt(z2_qcd)),
        "Z_syst_tot": z_syst_tot_val,
        "Z_syst_qcd": z_syst_qcd_val,
        "Z_syst05_tot": z_syst_tot_val if abs(syst_f - 0.05) < 1e-12 else None,
        "Z_syst05_qcd": z_syst_qcd_val if abs(syst_f - 0.05) < 1e-12 else None,
        "Z_stat": float(np.sqrt(z2_stat)),
        "n_srs": len(chosen),
        "floor_binding": {
            "any_floor_bound": any_fb,
            "qcd_floor_bound": bool(qcd_fb),
            "data_floor_bound": bool(data_fb),
            "per_sr": per_sr_floor_flags,
            "Z_syst_no_floors": z_nf,
            "delta_Z_from_floors": delta_z_floors,
        },
        "gen_0lep_purity_mean": round(pur_mean, 4) if pur_mean is not None else None,
        "gen_0lep_purity_min": round(pur_min, 4) if pur_min is not None else None,
        "max_slope_mc": max_slope_mc,
        "max_data_tf_ratio": max_tf_ratio_data,
        "max_abs_nonclosure_near": max_abs_nc_near,
        "max_abs_nonclosure_far": max_abs_nc_far,
        "decorrelation": decor_metrics,
        "diagnostics": {
            "diagnostic_only": True,
            "max_data_tf_ratio": max_tf_ratio_data,
            "mc_sb_union_masked": other_m is not None,
        },
        "sr_cuts": [(lo, float(hi) if np.isfinite(hi) else None) for lo, hi in chosen],
        "srs": sr_details,
    }
    return out


def prepare_sr_bootstrap_context(
    score: np.ndarray,
    fit_m: np.ndarray,
    fit_vsc: np.ndarray,
    w: np.ndarray,
    is_mc: np.ndarray,
    is_sig: np.ndarray,
    is_qcd: np.ndarray,
    *,
    w_base: np.ndarray | None = None,
    inv_keep_prob: np.ndarray | None = None,
) -> dict:
    """Pre-sort subset arrays so Poisson(1) paired-bootstrap replicas match eval_channel_or_union exactly."""
    score = np.asarray(score, dtype=np.float64)
    fit_m = np.asarray(fit_m, dtype=np.float64)
    fit_vsc = np.asarray(fit_vsc, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    w_b = w if w_base is None else np.asarray(w_base, dtype=np.float64)
    ikp = np.ones_like(w, dtype=np.float64) if inv_keep_prob is None else np.asarray(inv_keep_prob, dtype=np.float64)

    da_all = is_mc == 0
    if np.any(da_all):
        vsc_d = fit_vsc[da_all]
        m_d = fit_m[da_all]
        bad_d = (~np.isfinite(vsc_d)) | (
            np.isfinite(vsc_d)
            & (vsc_d >= 0.10)
            & ((~np.isfinite(m_d)) | ((m_d >= 50.0) & (m_d <= 150.0)))
        )
        n_bad_d = int(np.sum(bad_d))
        assert n_bad_d == 0, f"BLINDING VIOLATION in prepare_sr_bootstrap_context: {n_bad_d} hits!"

    in_pk = (fit_m >= 65.0) & (fit_m <= 115.0)
    in_sb = ((fit_m >= 20.0) & (fit_m < 50.0)) | ((fit_m > 150.0) & (fit_m <= 250.0))
    valid_m = (fit_m >= 20.0) & (fit_m <= 250.0)
    mc_m = (is_mc == 1) & valid_m
    da_m = (is_mc == 0) & valid_m
    active_m = mc_m | da_m
    if (
        np.any(~np.isfinite(score[active_m]))
        or np.any(~np.isfinite(w[active_m]))
        or np.any(~np.isfinite(w_b[active_m]))
        or np.any(~np.isfinite(ikp[active_m]))
        or np.any(ikp[active_m] <= 0.0)
    ):
        raise ValueError("Non-finite score/weight/inv_keep_prob in prepare_sr_bootstrap_context active events")

    mc_pass = mc_m & (fit_vsc >= 0.10)
    da_pass_sb = da_m & (fit_vsc >= 0.10) & in_sb

    fail_qcd_idx = np.flatnonzero(mc_m & (is_qcd == 1) & (fit_vsc >= 0.01) & (fit_vsc < 0.10) & in_sb)
    fail_qcd_w = w[fail_qcd_idx]

    sig_raw_idx = np.flatnonzero(mc_pass & (is_sig == 1))
    sig_ord = np.argsort(score[sig_raw_idx], kind="mergesort")
    sig_pass_idx = sig_raw_idx[sig_ord]
    sig_pass_scores_sorted = score[sig_pass_idx]

    pk_raw_idx = np.flatnonzero(mc_pass & in_pk)
    pk_ord = np.argsort(score[pk_raw_idx], kind="mergesort")
    pk_idx = pk_raw_idx[pk_ord]
    pk_scores_sorted = score[pk_idx]
    pk_is_sig = is_sig[pk_idx] == 1
    pk_is_bkg = is_sig[pk_idx] == 0
    pk_is_qcd = is_qcd[pk_idx] == 1
    pk_s = np.where(pk_is_sig, w[pk_idx], 0.0)
    pk_b = np.where(pk_is_bkg, w[pk_idx], 0.0)
    pk_q_er = np.where(pk_is_qcd, ikp[pk_idx], 0.0)
    pk_w2_b = np.where(pk_is_bkg, w[pk_idx] * w_b[pk_idx], 0.0)

    da_raw_idx = np.flatnonzero(da_pass_sb)
    da_ord = np.argsort(score[da_raw_idx], kind="mergesort")
    da_idx = da_raw_idx[da_ord]
    da_scores_sorted = score[da_idx]
    da_er = ikp[da_idx]

    return {
        "n_events": int(len(score)),
        "fail_qcd_idx": fail_qcd_idx,
        "fail_qcd_w": fail_qcd_w,
        "sig_pass_idx": sig_pass_idx,
        "sig_pass_scores_sorted": sig_pass_scores_sorted,
        "pk_idx": pk_idx,
        "pk_scores_sorted": pk_scores_sorted,
        "pk_s": pk_s,
        "pk_b": pk_b,
        "pk_q_er": pk_q_er,
        "pk_w2_b": pk_w2_b,
        "da_idx": da_idx,
        "da_scores_sorted": da_scores_sorted,
        "da_er": da_er,
    }


def eval_sr_bootstrap_replica(
    ctx: dict,
    p_sub: np.ndarray,
    *,
    n_srs: int = 3,
    bkg_syst_fracs: tuple[float, ...] = (0.20, 0.05),
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_fail_sb: float = 50.0,
) -> dict[float, float | None]:
    """Evaluate greedy nested-SR carving for one Poisson(1) replica across one or more bkg_syst_fracs."""
    systs = tuple(float(sf) for sf in bkg_syst_fracs)
    none_out = {sf: None for sf in systs}

    fail_qcd_idx = ctx["fail_qcd_idx"]
    if len(fail_qcd_idx) == 0:
        return none_out
    fail_sb_q = float(np.dot(p_sub[fail_qcd_idx], ctx["fail_qcd_w"]))
    if fail_sb_q < float(min_fail_sb):
        return none_out

    sig_pass_idx = ctx["sig_pass_idx"]
    if len(sig_pass_idx) == 0:
        return none_out
    p_sig = p_sub[sig_pass_idx]
    cw_sig = np.cumsum(p_sig, dtype=np.int64)
    n_sig = int(cw_sig[-1])
    if n_sig < 50:
        return none_out

    sig_s = ctx["sig_pass_scores_sorted"]
    pos = _SR_QUANTILE_GRID * float(n_sig - 1)
    i_lo = np.floor(pos).astype(np.int64)
    i_hi = np.ceil(pos).astype(np.int64)
    frac = pos - i_lo
    idx_lo = np.searchsorted(cw_sig, i_lo, side="right")
    idx_hi = np.searchsorted(cw_sig, i_hi, side="right")
    q_vals = sig_s[idx_lo] + (sig_s[idx_hi] - sig_s[idx_lo]) * frac
    cands = np.unique(q_vals)[::-1]

    pk_idx = ctx["pk_idx"]
    if len(pk_idx) == 0:
        return none_out
    p_pk = p_sub[pk_idx].astype(np.float64)
    # Accumulate suffix sums from highest score downward so top-score SRs never subtract
    # the ~1e9 low-score background bulk (avoids float64 catastrophic cancellation).
    sf_s = np.empty(len(pk_idx) + 1, dtype=np.float64)
    sf_b = np.empty(len(pk_idx) + 1, dtype=np.float64)
    sf_q_er = np.empty(len(pk_idx) + 1, dtype=np.float64)
    sf_w2_b = np.empty(len(pk_idx) + 1, dtype=np.float64)
    sf_s[-1] = sf_b[-1] = sf_q_er[-1] = sf_w2_b[-1] = 0.0
    sf_s[:-1] = np.cumsum((ctx["pk_s"] * p_pk)[::-1])[::-1]
    sf_b[:-1] = np.cumsum((ctx["pk_b"] * p_pk)[::-1])[::-1]
    sf_q_er[:-1] = np.cumsum((ctx["pk_q_er"] * p_pk)[::-1])[::-1]
    sf_w2_b[:-1] = np.cumsum((ctx["pk_w2_b"] * p_pk)[::-1])[::-1]

    da_idx = ctx["da_idx"]
    sf_da_er = np.empty(len(da_idx) + 1, dtype=np.float64)
    sf_da_er[-1] = 0.0
    if len(da_idx) > 0:
        sf_da_er[:-1] = np.cumsum((ctx["da_er"] * p_sub[da_idx].astype(np.float64))[::-1])[::-1]

    p_lo_all = np.searchsorted(ctx["pk_scores_sorted"], cands, side="left")
    d_lo_all = np.searchsorted(ctx["da_scores_sorted"], cands, side="left")
    q_floor = float(min_raw_qcd_pk)
    d_floor = float(min_raw_data_sb)

    out: dict[float, float | None] = {}
    for sf in systs:
        z2_acc = 0.0
        chosen_any = False
        p_hi = len(pk_idx)
        d_hi = len(da_idx)
        c_start = 0
        for _ in range(n_srs):
            if c_start >= len(cands):
                break
            p_lo_sub = p_lo_all[c_start:]
            d_lo_sub = d_lo_all[c_start:]
            q_er = sf_q_er[p_lo_sub] - sf_q_er[p_hi]
            da_er = sf_da_er[d_lo_sub] - sf_da_er[d_hi]
            s_val = sf_s[p_lo_sub] - sf_s[p_hi]
            b_val = sf_b[p_lo_sub] - sf_b[p_hi]
            valid = (q_er >= q_floor) & (da_er >= d_floor) & (s_val > 0.0) & (b_val > 0.0)
            if not np.any(valid):
                break
            w2_b = sf_w2_b[p_lo_sub] - sf_w2_b[p_hi]
            denom = np.maximum(b_val + w2_b + (sf * b_val) ** 2, 1e-12)
            z2 = np.where(valid, (s_val * s_val) / denom, -1.0)
            rel_best = int(np.argmax(z2))
            best_z2 = float(z2[rel_best])
            if best_z2 <= -1.0:
                break
            z2_acc += best_z2
            chosen_any = True
            best_idx = c_start + rel_best
            p_hi = int(p_lo_all[best_idx])
            d_hi = int(d_lo_all[best_idx])
            c_start = best_idx + 1
        out[sf] = float(np.sqrt(z2_acc)) if chosen_any else None
    return out
