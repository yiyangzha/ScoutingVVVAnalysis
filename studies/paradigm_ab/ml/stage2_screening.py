"""Stage-2 fold-0 screening of all Phase-1 arms with paired-bootstrap uncertainties.

Implements:
  - Identical held-out fold-0 evaluation for all GBDT and neural arms (+ supplementary control)
    via metrics_and_sr_v26 and stage2_aggregate functions.
  - Full-sample-equivalence normalisation (fold0_x5g: weights x 5, raw-count floors on 5 x raw)
    alongside unscaled fold0_x1 parity values and explicit floor-binding flags.
  - Both 20% (primary) and 5% (secondary, #245) flat background systematic evaluations.
  - Pass_win (fit_vsc >= 0.10, 50 <= fit_m <= 150 GeV) ROC/tail alongside full-pool ROC/tail.
  - Shared Poisson(1) paired bootstrap across all arms including SR threshold re-optimisation.
  - Mechanical per-OFAT-dimension + decorrelation-class + paradigm top-5 P>=0.16 advance rule.
  - 5-fold GBDT cross-check (via resolve_latest_complete_fold_dir) and superseded reference columns.
  - Output JSONs: screening.json and advancing_neural_arms.json (with #247 GPU-h budget).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from features_v26 import CHANNELS_UNI
from locations import DATA_DIR
from metrics_and_sr_v26 import (
    compute_qcd_decorrelation_metrics,
    eval_channel_or_union,
    eval_sr_bootstrap_replica,
    prepare_sr_bootstrap_context,
    roc_auc_and_tail,
)
from stage2_aggregate import (
    _combine_z,
    _extract_native_decor_and_purity,
    _mean_metric,
    _mean_nested,
    _primary_metric_for_arm,
    _verify_prior_correction,
    _weighted_sr_purity,
    merge_fold_oof,
)
from stage2_common import (
    assert_arrays_blinded,
    get_n_srs_per_category,
    get_peak_rss_mb,
    load_stage2_config,
    resolve_latest_complete_fold_dir,
)
from submit_stage2_prod import _resolve_hpo_cfg, compute_walltime, walltime_key_for_arm

DEFAULT_CFG = Path(__file__).resolve().parent / "stage2_arms.yaml"
DEFAULT_NPZ = DATA_DIR / "arrays_v2" / "ml_dataset_v26.npz"
DEFAULT_STAGE2_ROOT = DATA_DIR / "stage2_prod"
DEFAULT_OUT_DIR = DEFAULT_STAGE2_ROOT / "screening_fold0"

PASS_WIN_VSC_MIN = 0.10
PASS_WIN_MASS_MIN_GEV = 50.0
PASS_WIN_MASS_MAX_GEV = 150.0


def _non_overwriting_dir(path: Path) -> Path:
    p = Path(path)
    if not p.exists():
        p.mkdir(parents=True, exist_ok=False)
        return p
    if p.is_dir() and not any(p.iterdir()):
        return p
    idx = 2
    while True:
        cand = p.with_name(f"{p.name}_attempt{idx}")
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        idx += 1


def _non_overwriting_file(path: Path) -> Path:
    p = Path(path)
    if not p.exists():
        return p
    idx = 2
    while True:
        cand = p.with_name(f"{p.stem}_attempt{idx}{p.suffix}")
        if not cand.exists():
            return cand
        idx += 1


def _eval_pass_win_roc(
    logit: np.ndarray,
    fit_m: np.ndarray,
    fit_vsc: np.ndarray,
    w: np.ndarray,
    is_mc: np.ndarray,
    is_sig: np.ndarray,
) -> dict[str, Any]:
    pw = (
        (is_mc == 1)
        & np.isfinite(fit_vsc)
        & np.isfinite(fit_m)
        & (fit_vsc >= PASS_WIN_VSC_MIN)
        & (fit_m >= PASS_WIN_MASS_MIN_GEV)
        & (fit_m <= PASS_WIN_MASS_MAX_GEV)
    )
    if not np.any(pw):
        return {
            "evaluable": False,
            "reason": "empty_pass_win",
            "auc": None,
            "eff_1e3": None,
            "eff_1e4": None,
            "n_pos": 0,
            "n_neg": 0,
            "n_nonpos_w": 0,
        }
    return roc_auc_and_tail(is_sig[pw], logit[pw], w[pw])


def _load_fold0_preds(
    arm_name: str,
    fold_dir: Path,
    *,
    n_events: int,
    ch_id: np.ndarray,
    fold: np.ndarray,
    arm_cfg: dict[str, Any] | None,
    require_converged: bool = True,
) -> dict[str, Any]:
    """Load fold-0 predictions from an explicit fold directory and verify coverage and prior correction."""
    preds_p = fold_dir / "preds.npz"
    sum_p = fold_dir / "summary.json"
    if not preds_p.is_file() or not sum_p.is_file():
        raise FileNotFoundError(f"{arm_name}: incomplete fold directory {fold_dir}")
    summary = json.loads(sum_p.read_text())
    if not isinstance(summary, dict):
        raise ValueError(f"{arm_name}: invalid summary.json in {fold_dir}")
    if require_converged:
        if not bool(summary.get("converged", False)):
            raise RuntimeError(f"{arm_name}: fold0 summary is not converged in {fold_dir}")
        subs = summary.get("subsets", {})
        if isinstance(subs, dict):
            for sn, sv in subs.items():
                if isinstance(sv, dict) and "converged" in sv and not bool(sv.get("converged", False)):
                    raise RuntimeError(f"{arm_name}: fold0 subset {sn} is not converged in {fold_dir}")

    _verify_prior_correction(arm_name, {"fold0": summary}, arm_cfg)

    with np.load(preds_p, allow_pickle=False) as zp:
        te_idx = zp["te_idx"]
        te_logit = zp["te_logit"].astype(np.float64)
        te_score = zp["te_score"].astype(np.float32)

    if len(te_idx) == 0:
        raise ValueError(f"{arm_name}: empty fold0 test predictions in {preds_p}")
    if not np.all(fold[te_idx] == 0):
        raise AssertionError(f"{arm_name}: te_idx contains rows from other folds in {preds_p}")
    if np.any(~np.isfinite(te_logit)) or np.any(~np.isfinite(te_score)):
        raise ValueError(f"{arm_name}: non-finite fold0 test predictions in {preds_p}")

    in_pool = (ch_id >= 0) & (ch_id <= 4)
    cov0_mask = in_pool & (fold == 0)
    write_count = np.zeros(n_events, dtype=np.int32)
    full_logit = np.full(n_events, np.nan, dtype=np.float64)
    write_count[te_idx] += 1
    full_logit[te_idx] = te_logit
    if int(np.max(write_count)) > 1:
        raise AssertionError(f"{arm_name}: duplicate fold0 predictions in {preds_p}")
    if not np.all(write_count[cov0_mask] == 1):
        n_miss = int(np.sum(write_count[cov0_mask] != 1))
        raise AssertionError(f"{arm_name}: fold0 coverage mismatch on {n_miss} rows")
    if np.any(write_count[~cov0_mask] != 0):
        raise AssertionError(f"{arm_name}: unexpected writes outside fold0 pool")

    return {
        "fold_dir": str(fold_dir),
        "attempt_dir": fold_dir.name,
        "summary": summary,
        "logit_cov0": full_logit[cov0_mask],
    }


def _evaluate_masked_predictions(
    sc_cov: np.ndarray,
    arrays_cov: dict[str, np.ndarray],
    arm_cfg: dict[str, Any],
    *,
    k_sr: int,
    w_scale: float = 1.0,
    ikp_scale: float = 1.0,
    bkg_syst_fracs: tuple[float, ...] = (0.20, 0.05),
    include_roc_and_decor: bool = True,
) -> dict[str, Any]:
    """Evaluate one prediction array on an event slice under given weight/floor scales and syst fracs."""
    msd = arrays_cov["fit_msd"]
    mreg = arrays_cov["fit_mreg"]
    vsc = arrays_cov["fit_vsc"]
    ch = arrays_cov["ch_id"]
    w = arrays_cov["w"] * float(w_scale)
    wb = arrays_cov["w_base"]
    ikp_raw = arrays_cov.get("inv_keep_prob")
    ikp = None if ikp_raw is None else (ikp_raw * float(ikp_scale))
    mc = arrays_cov["is_mc"]
    sig = arrays_cov["is_sig"]
    qcd = arrays_cov["is_qcd"]
    gm = arrays_cov["gen_mult_bucket"]

    mc_all = mc == 1
    sel_5ch = {cid: (ch == cid) for cid in (0, 1, 2, 3, 4)}
    m_ah = ch != 1

    if include_roc_and_decor:
        union_auc = roc_auc_and_tail(sig[mc_all], sc_cov[mc_all], w[mc_all])
        union_auc_pw_msd = _eval_pass_win_roc(sc_cov, msd, vsc, w, mc, sig)
        union_auc_pw_mreg = _eval_pass_win_roc(sc_cov, mreg, vsc, w, mc, sig)
        cats_auc = {
            CHANNELS_UNI[c]: roc_auc_and_tail(sig[sel_5ch[c] & mc_all], sc_cov[sel_5ch[c] & mc_all], w[sel_5ch[c] & mc_all])
            for c in (0, 1, 2, 3, 4)
        }
        cats_auc_pw_msd = {
            CHANNELS_UNI[c]: _eval_pass_win_roc(
                sc_cov[sel_5ch[c]], msd[sel_5ch[c]], vsc[sel_5ch[c]], w[sel_5ch[c]], mc[sel_5ch[c]], sig[sel_5ch[c]]
            )
            for c in (0, 1, 2, 3, 4)
        }
        cats_auc_pw_mreg = {
            CHANNELS_UNI[c]: _eval_pass_win_roc(
                sc_cov[sel_5ch[c]], mreg[sel_5ch[c]], vsc[sel_5ch[c]], w[sel_5ch[c]], mc[sel_5ch[c]], sig[sel_5ch[c]]
            )
            for c in (0, 1, 2, 3, 4)
        }
        union_decor_msd = compute_qcd_decorrelation_metrics(sc_cov, msd, vsc, w, mc, qcd)
        union_decor_mreg = compute_qcd_decorrelation_metrics(sc_cov, mreg, vsc, w, mc, qcd)
        cats_decor_msd = {
            CHANNELS_UNI[c]: compute_qcd_decorrelation_metrics(
                sc_cov[sel_5ch[c]], msd[sel_5ch[c]], vsc[sel_5ch[c]], w[sel_5ch[c]], mc[sel_5ch[c]], qcd[sel_5ch[c]]
            )
            for c in (0, 1, 2, 3, 4)
        }
        cats_decor_mreg = {
            CHANNELS_UNI[c]: compute_qcd_decorrelation_metrics(
                sc_cov[sel_5ch[c]], mreg[sel_5ch[c]], vsc[sel_5ch[c]], w[sel_5ch[c]], mc[sel_5ch[c]], qcd[sel_5ch[c]]
            )
            for c in (0, 1, 2, 3, 4)
        }
        ah_decor_msd = compute_qcd_decorrelation_metrics(sc_cov[m_ah], msd[m_ah], vsc[m_ah], w[m_ah], mc[m_ah], qcd[m_ah])
        ah_decor_mreg = compute_qcd_decorrelation_metrics(sc_cov[m_ah], mreg[m_ah], vsc[m_ah], w[m_ah], mc[m_ah], qcd[m_ah])
    else:
        union_auc = union_auc_pw_msd = union_auc_pw_mreg = {}
        cats_auc = cats_auc_pw_msd = cats_auc_pw_mreg = {}
        union_decor_msd = union_decor_mreg = {}
        cats_decor_msd = {CHANNELS_UNI[c]: None for c in (0, 1, 2, 3, 4)}
        cats_decor_mreg = {CHANNELS_UNI[c]: None for c in (0, 1, 2, 3, 4)}
        ah_decor_msd = ah_decor_mreg = None

    by_syst: dict[str, Any] = {}
    for sf in bkg_syst_fracs:
        sf_f = float(sf)
        skey = f"syst{int(round(sf_f * 100)):02d}"
        union_msd = eval_channel_or_union(
            sc_cov, msd, vsc, w, mc, sig, qcd, gm,
            n_srs=k_sr, bkg_syst_frac=sf_f, w_base=wb, inv_keep_prob=ikp, other_fit_m=mreg,
            precomputed_decor=union_decor_msd,
        )
        union_mreg = eval_channel_or_union(
            sc_cov, mreg, vsc, w, mc, sig, qcd, gm,
            n_srs=k_sr, bkg_syst_frac=sf_f, w_base=wb, inv_keep_prob=ikp, other_fit_m=msd,
            precomputed_decor=union_decor_mreg,
        )
        cats_msd: dict[str, Any] = {}
        cats_mreg: dict[str, Any] = {}
        for cid, cname in CHANNELS_UNI.items():
            sel = sel_5ch[cid]
            ikp_s = ikp[sel] if ikp is not None else None
            cats_msd[cname] = eval_channel_or_union(
                sc_cov[sel], msd[sel], vsc[sel], w[sel], mc[sel], sig[sel], qcd[sel], gm[sel],
                n_srs=k_sr, bkg_syst_frac=sf_f, w_base=wb[sel], inv_keep_prob=ikp_s, other_fit_m=mreg[sel],
                precomputed_decor=cats_decor_msd[cname],
            )
            cats_mreg[cname] = eval_channel_or_union(
                sc_cov[sel], mreg[sel], vsc[sel], w[sel], mc[sel], sig[sel], qcd[sel], gm[sel],
                n_srs=k_sr, bkg_syst_frac=sf_f, w_base=wb[sel], inv_keep_prob=ikp_s, other_fit_m=msd[sel],
                precomputed_decor=cats_decor_mreg[cname],
            )
        ikp_ah = ikp[m_ah] if ikp is not None else None
        ah_msd = eval_channel_or_union(
            sc_cov[m_ah], msd[m_ah], vsc[m_ah], w[m_ah], mc[m_ah], sig[m_ah], qcd[m_ah], gm[m_ah],
            n_srs=k_sr, bkg_syst_frac=sf_f, w_base=wb[m_ah], inv_keep_prob=ikp_ah, other_fit_m=mreg[m_ah],
            precomputed_decor=ah_decor_msd,
        )
        ah_mreg = eval_channel_or_union(
            sc_cov[m_ah], mreg[m_ah], vsc[m_ah], w[m_ah], mc[m_ah], sig[m_ah], qcd[m_ah], gm[m_ah],
            n_srs=k_sr, bkg_syst_frac=sf_f, w_base=wb[m_ah], inv_keep_prob=ikp_ah, other_fit_m=msd[m_ah],
            precomputed_decor=ah_decor_mreg,
        )
        ev_2ch_msd = [("all_had_union", ah_msd), ("had_met_guarded", cats_msd["had_met_guarded"])]
        ev_2ch_mreg = [("all_had_union", ah_mreg), ("had_met_guarded", cats_mreg["had_met_guarded"])]
        all5_msd = [(CHANNELS_UNI[c], cats_msd[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
        all4_msd = [(CHANNELS_UNI[c], cats_msd[CHANNELS_UNI[c]]) for c in (0, 2, 3, 4)]
        all5_mreg = [(CHANNELS_UNI[c], cats_mreg[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
        all4_mreg = [(CHANNELS_UNI[c], cats_mreg[CHANNELS_UNI[c]]) for c in (0, 2, 3, 4)]

        z5_msd = _combine_z(all5_msd, key="Z_syst_tot")
        z4_msd = _combine_z(all4_msd, key="Z_syst_tot")
        z5_mreg = _combine_z(all5_mreg, key="Z_syst_tot")
        z4_mreg = _combine_z(all4_mreg, key="Z_syst_tot")
        z2_msd = _combine_z(ev_2ch_msd, key="Z_syst_tot")
        z2_mreg = _combine_z(ev_2ch_mreg, key="Z_syst_tot")
        z5_stat = _combine_z(all5_msd, key="Z_stat")
        z2_stat = _combine_z(ev_2ch_msd, key="Z_stat")

        rep_like = {
            f"Z_5ch_K{k_sr}x5_msd": z5_msd["Z"],
            f"Z_5ch_K{k_sr}x5_mreg": z5_mreg["Z"],
            f"Z_2ch_K{k_sr}x2_msd": z2_msd["Z"],
            f"Z_2ch_K{k_sr}x2_mreg": z2_mreg["Z"],
            f"Z_1ch_K{k_sr}_msd": union_msd.get("Z_syst_tot"),
            f"Z_1ch_K{k_sr}_mreg": union_mreg.get("Z_syst_tot"),
            "cats_msd": cats_msd,
            "cats_mreg": cats_mreg,
            "two_ch_msd": dict(ev_2ch_msd),
            "two_ch_mreg": dict(ev_2ch_mreg),
            "union_msd": union_msd,
            "union_mreg": union_mreg,
            "per_ch_decor_msd": {
                "mean_qcd_disco_pass_win": _mean_nested(all5_msd, "decorrelation", "qcd_disco_pass_win"),
                "mean_qcd_disco_fail_near": _mean_nested(all5_msd, "decorrelation", "qcd_disco_fail_near"),
                "mean_qcd_jsd_5pct_pass_win": _mean_nested(all5_msd, "decorrelation", "qcd_jsd_5pct_pass_win"),
                "mean_qcd_jsd_1pct_pass_win": _mean_nested(all5_msd, "decorrelation", "qcd_jsd_1pct_pass_win"),
                "mean_qcd_jsd_5pct_fail_near": _mean_nested(all5_msd, "decorrelation", "qcd_jsd_5pct_fail_near"),
                "mean_qcd_jsd_1pct_fail_near": _mean_nested(all5_msd, "decorrelation", "qcd_jsd_1pct_fail_near"),
            },
            "per_ch_decor_mreg": {
                "mean_qcd_disco_pass_win": _mean_nested(all5_mreg, "decorrelation", "qcd_disco_pass_win"),
                "mean_qcd_disco_fail_near": _mean_nested(all5_mreg, "decorrelation", "qcd_disco_fail_near"),
                "mean_qcd_jsd_5pct_pass_win": _mean_nested(all5_mreg, "decorrelation", "qcd_jsd_5pct_pass_win"),
                "mean_qcd_jsd_1pct_pass_win": _mean_nested(all5_mreg, "decorrelation", "qcd_jsd_1pct_pass_win"),
                "mean_qcd_jsd_5pct_fail_near": _mean_nested(all5_mreg, "decorrelation", "qcd_jsd_5pct_fail_near"),
                "mean_qcd_jsd_1pct_fail_near": _mean_nested(all5_mreg, "decorrelation", "qcd_jsd_1pct_fail_near"),
            },
        }
        p_name, p_msd_val, p_mreg_name, p_mreg_val = _primary_metric_for_arm(
            rep_like, arm_cfg, n_srs_per_category=k_sr
        )
        _, _, pur_msd, pur_mreg = _extract_native_decor_and_purity(rep_like, arm_cfg)

        split_m = str(arm_cfg.get("split", "1ch"))
        if split_m == "per_ch":
            native_msd_entries = all5_msd
            native_mreg_entries = all5_mreg
            native_stat_z = z5_stat["Z"]
        elif split_m == "2ch":
            native_msd_entries = ev_2ch_msd
            native_mreg_entries = ev_2ch_mreg
            native_stat_z = z2_stat["Z"]
        else:
            native_msd_entries = [("union", union_msd)]
            native_mreg_entries = [("union", union_mreg)]
            native_stat_z = union_msd.get("Z_stat")

        def _fb_rollup(entries: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
            per_ch_fb = {cname: d.get("floor_binding", {}) for cname, d in entries}
            any_fb = any(bool(fb.get("any_floor_bound")) for fb in per_ch_fb.values())
            qcd_fb = any(bool(fb.get("qcd_floor_bound")) for fb in per_ch_fb.values())
            da_fb = any(bool(fb.get("data_floor_bound")) for fb in per_ch_fb.values())
            nf_vals = [fb.get("Z_syst_no_floors") for fb in per_ch_fb.values()]
            z_nf = (
                float(np.sqrt(sum(float(v) ** 2 for v in nf_vals)))
                if all(v is not None for v in nf_vals) and nf_vals
                else None
            )
            return {
                "any_floor_bound": any_fb,
                "qcd_floor_bound": qcd_fb,
                "data_floor_bound": da_fb,
                "Z_no_floors_combined": z_nf,
                "by_channel": per_ch_fb,
            }

        by_syst[skey] = {
            "bkg_syst_frac": sf_f,
            "primary_metric_name": p_name,
            "primary_msd": float(p_msd_val) if p_msd_val is not None else None,
            "primary_mreg_name": p_mreg_name,
            "primary_mreg": float(p_mreg_val) if p_mreg_val is not None else None,
            "primary_stat_msd": float(native_stat_z) if native_stat_z is not None else None,
            f"Z_5ch_K{k_sr}x5_msd": z5_msd["Z"],
            f"Z_4ch_K{k_sr}x4_msd": z4_msd["Z"],
            f"Z_5ch_K{k_sr}x5_mreg": z5_mreg["Z"],
            f"Z_4ch_K{k_sr}x4_mreg": z4_mreg["Z"],
            f"Z_2ch_K{k_sr}x2_msd": z2_msd["Z"],
            f"Z_2ch_K{k_sr}x2_mreg": z2_mreg["Z"],
            f"Z_1ch_K{k_sr}_msd": union_msd.get("Z_syst_tot"),
            f"Z_1ch_K{k_sr}_mreg": union_mreg.get("Z_syst_tot"),
            "Z_5ch_msd_detail": z5_msd,
            "Z_2ch_msd_detail": z2_msd,
            "per_channel_msd": {cname: d.get("Z_syst_tot") for cname, d in all5_msd},
            "per_channel_mreg": {cname: d.get("Z_syst_tot") for cname, d in all5_mreg},
            "per_channel_stat_msd": {cname: d.get("Z_stat") for cname, d in all5_msd},
            "two_ch_per_subset_msd": {cname: d.get("Z_syst_tot") for cname, d in ev_2ch_msd},
            "two_ch_per_subset_mreg": {cname: d.get("Z_syst_tot") for cname, d in ev_2ch_mreg},
            "floor_binding_native_msd": _fb_rollup(native_msd_entries),
            "floor_binding_native_mreg": _fb_rollup(native_mreg_entries),
            "floor_binding_5ch_msd": _fb_rollup(all5_msd),
            "gen_0lep_purity_mean_msd": pur_msd,
            "gen_0lep_purity_mean_mreg": pur_mreg,
            "gen_0lep_purity_1ch_msd": union_msd.get("gen_0lep_purity_mean"),
            "union_msd": union_msd,
            "union_mreg": union_mreg,
            "cats_msd": cats_msd,
            "cats_mreg": cats_mreg,
            "two_ch_msd": dict(ev_2ch_msd),
            "two_ch_mreg": dict(ev_2ch_mreg),
            "decor_native_msd": rep_like["per_ch_decor_msd"]
            if split_m == "per_ch"
            else (
                {
                    "mean_qcd_disco_pass_win": _mean_nested(ev_2ch_msd, "decorrelation", "qcd_disco_pass_win"),
                    "mean_qcd_disco_fail_near": _mean_nested(ev_2ch_msd, "decorrelation", "qcd_disco_fail_near"),
                    "mean_qcd_jsd_5pct_pass_win": _mean_nested(ev_2ch_msd, "decorrelation", "qcd_jsd_5pct_pass_win"),
                    "mean_qcd_jsd_5pct_fail_near": _mean_nested(ev_2ch_msd, "decorrelation", "qcd_jsd_5pct_fail_near"),
                }
                if split_m == "2ch"
                else union_decor_msd
            ),
            "decor_native_mreg": rep_like["per_ch_decor_mreg"]
            if split_m == "per_ch"
            else (
                {
                    "mean_qcd_disco_pass_win": _mean_nested(ev_2ch_mreg, "decorrelation", "qcd_disco_pass_win"),
                    "mean_qcd_disco_fail_near": _mean_nested(ev_2ch_mreg, "decorrelation", "qcd_disco_fail_near"),
                    "mean_qcd_jsd_5pct_pass_win": _mean_nested(ev_2ch_mreg, "decorrelation", "qcd_jsd_5pct_pass_win"),
                    "mean_qcd_jsd_5pct_fail_near": _mean_nested(ev_2ch_mreg, "decorrelation", "qcd_jsd_5pct_fail_near"),
                }
                if split_m == "2ch"
                else union_decor_mreg
            ),
        }

    roc_block: dict[str, Any] = {}
    if include_roc_and_decor:
        all5_auc = [(CHANNELS_UNI[c], cats_auc[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
        all5_pw_msd = [(CHANNELS_UNI[c], cats_auc_pw_msd[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
        all5_pw_mreg = [(CHANNELS_UNI[c], cats_auc_pw_mreg[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
        roc_block = {
            "union_auc": union_auc.get("auc"),
            "union_eff_1e3": union_auc.get("eff_1e3"),
            "union_eff_1e4": union_auc.get("eff_1e4"),
            "union_auc_pw_msd": union_auc_pw_msd.get("auc"),
            "union_eff_1e3_pw_msd": union_auc_pw_msd.get("eff_1e3"),
            "union_eff_1e4_pw_msd": union_auc_pw_msd.get("eff_1e4"),
            "union_auc_pw_mreg": union_auc_pw_mreg.get("auc"),
            "union_eff_1e3_pw_mreg": union_auc_pw_mreg.get("eff_1e3"),
            "union_eff_1e4_pw_mreg": union_auc_pw_mreg.get("eff_1e4"),
            "mean_5ch_auc": _mean_metric(all5_auc, "auc")["mean"],
            "mean_5ch_eff_1e3": _mean_metric(all5_auc, "eff_1e3")["mean"],
            "mean_5ch_eff_1e4": _mean_metric(all5_auc, "eff_1e4")["mean"],
            "mean_5ch_auc_pw_msd": _mean_metric(all5_pw_msd, "auc")["mean"],
            "mean_5ch_eff_1e3_pw_msd": _mean_metric(all5_pw_msd, "eff_1e3")["mean"],
            "mean_5ch_eff_1e4_pw_msd": _mean_metric(all5_pw_msd, "eff_1e4")["mean"],
            "mean_5ch_auc_pw_mreg": _mean_metric(all5_pw_mreg, "auc")["mean"],
            "mean_5ch_eff_1e3_pw_mreg": _mean_metric(all5_pw_mreg, "eff_1e3")["mean"],
            "mean_5ch_eff_1e4_pw_mreg": _mean_metric(all5_pw_mreg, "eff_1e4")["mean"],
            "cats_auc": cats_auc,
            "cats_auc_pw_msd": cats_auc_pw_msd,
            "cats_auc_pw_mreg": cats_auc_pw_mreg,
            "union_decor_msd": union_decor_msd,
            "union_decor_mreg": union_decor_mreg,
        }

    return {
        "w_scale": float(w_scale),
        "ikp_scale": float(ikp_scale),
        "roc_and_decor": roc_block,
        **by_syst,
    }


def evaluate_arm_fold0(
    sc_f0: np.ndarray,
    arrays_f0: dict[str, np.ndarray],
    arm_cfg: dict[str, Any],
    *,
    k_sr: int = 3,
    bkg_syst_fracs: tuple[float, ...] = (0.20, 0.05),
) -> dict[str, Any]:
    """Evaluate one arm on fold-0 test events under fold0_x5g (primary) and fold0_x1 (unscaled reference)."""
    x5g = _evaluate_masked_predictions(
        sc_f0,
        arrays_f0,
        arm_cfg,
        k_sr=k_sr,
        w_scale=5.0,
        ikp_scale=5.0,
        bkg_syst_fracs=bkg_syst_fracs,
        include_roc_and_decor=True,
    )
    x1 = _evaluate_masked_predictions(
        sc_f0,
        arrays_f0,
        arm_cfg,
        k_sr=k_sr,
        w_scale=1.0,
        ikp_scale=1.0,
        bkg_syst_fracs=bkg_syst_fracs,
        include_roc_and_decor=False,
    )
    return {
        "fold0_x5g": x5g,
        "fold0_x1": x1,
    }


def generate_shared_poisson_replicas(n_events: int, *, n_replicas: int, seed: int) -> np.ndarray:
    """Generate a shared (B, N) matrix of Poisson(1) replica multiplicities from a single recorded seed."""
    rng = np.random.default_rng(int(seed))
    p_raw = rng.poisson(1.0, size=(int(n_replicas), int(n_events)))
    max_p = int(np.max(p_raw)) if p_raw.size else 0
    dtype = np.uint8 if max_p <= 255 else np.int16
    return p_raw.astype(dtype, copy=False)


def run_paired_bootstrap(
    arm_preds: dict[str, dict[str, Any]],
    arrays_f0: dict[str, np.ndarray],
    *,
    k_sr: int = 3,
    n_replicas: int = 500,
    seed: int = 20261216,
    w_scale: float = 5.0,
    ikp_scale: float = 5.0,
    bkg_syst_fracs: tuple[float, ...] = (0.20, 0.05),
    replica_matrix: np.ndarray | None = None,
    nominal_evals: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run paired Poisson(1) bootstrap over all arms using identical replica weights."""
    t0 = time.monotonic()
    n_f0 = len(arrays_f0["w"])
    if replica_matrix is None:
        P = generate_shared_poisson_replicas(n_f0, n_replicas=n_replicas, seed=seed)
    else:
        P = replica_matrix
        if P.shape[1] != n_f0:
            raise ValueError(f"replica_matrix has N={P.shape[1]} != n_f0={n_f0}")
    B = int(P.shape[0])

    msd = arrays_f0["fit_msd"]
    mreg = arrays_f0["fit_mreg"]
    vsc = arrays_f0["fit_vsc"]
    ch = arrays_f0["ch_id"]
    w = arrays_f0["w"] * float(w_scale)
    wb = arrays_f0["w_base"]
    ikp_raw = arrays_f0.get("inv_keep_prob")
    ikp = None if ikp_raw is None else (ikp_raw * float(ikp_scale))
    mc = arrays_f0["is_mc"]
    sig = arrays_f0["is_sig"]
    qcd = arrays_f0["is_qcd"]

    subset_masks: dict[str, np.ndarray] = {
        "union": np.ones(n_f0, dtype=bool),
        "all_had_union": ch != 1,
        **{CHANNELS_UNI[c]: (ch == c) for c in (0, 1, 2, 3, 4)},
    }

    replicas_out: dict[str, dict[str, Any]] = {}
    parity_max_diff = 0.0
    p_ones_cache: dict[str, np.ndarray] = {}

    for arm_name, pinfo in arm_preds.items():
        arm_cfg = pinfo["arm_cfg"]
        sc = pinfo["logit_cov0"]
        split_m = str(arm_cfg.get("split", "1ch"))
        if split_m == "per_ch":
            native_subs = [CHANNELS_UNI[c] for c in (0, 1, 2, 3, 4)]
        elif split_m == "2ch":
            native_subs = ["all_had_union", "had_met_guarded"]
        else:
            native_subs = ["union"]

        ctx_msd: dict[str, dict] = {}
        ctx_mreg: dict[str, dict] = {}
        for sn in native_subs:
            sm = subset_masks[sn]
            ikp_s = ikp[sm] if ikp is not None else None
            ctx_msd[sn] = prepare_sr_bootstrap_context(
                sc[sm], msd[sm], vsc[sm], w[sm], mc[sm], sig[sm], qcd[sm], w_base=wb[sm], inv_keep_prob=ikp_s
            )
            ctx_mreg[sn] = prepare_sr_bootstrap_context(
                sc[sm], mreg[sm], vsc[sm], w[sm], mc[sm], sig[sm], qcd[sm], w_base=wb[sm], inv_keep_prob=ikp_s
            )

        # Runtime nominal parity check against eval_channel_or_union when nominal_evals provided
        if nominal_evals is not None and arm_name in nominal_evals:
            nom_block = nominal_evals[arm_name].get("fold0_x5g", {})
            for sf in bkg_syst_fracs:
                skey = f"syst{int(round(float(sf) * 100)):02d}"
                if skey not in nom_block:
                    continue
                for mass_lbl, ctx_map, nom_key in (("msd", ctx_msd, "primary_msd"), ("mreg", ctx_mreg, "primary_mreg")):
                    z2_nom = 0.0
                    all_ok = True
                    for sn in native_subs:
                        sm = subset_masks[sn]
                        if sn not in p_ones_cache:
                            p_ones_cache[sn] = np.ones(int(np.sum(sm)), dtype=np.uint8)
                        r_one = eval_sr_bootstrap_replica(
                            ctx_map[sn], p_ones_cache[sn], n_srs=k_sr, bkg_syst_fracs=(float(sf),)
                        )
                        zv = r_one[float(sf)]
                        if zv is None:
                            all_ok = False
                            break
                        z2_nom += zv * zv
                    z_boot_nom = float(math.sqrt(z2_nom)) if all_ok else None
                    z_ref_nom = nom_block[skey].get(nom_key)
                    if (z_boot_nom is None) != (z_ref_nom is None):
                        raise AssertionError(
                            f"Bootstrap nominal parity mismatch for {arm_name} {skey} {mass_lbl}: "
                            f"boot={z_boot_nom} vs ref={z_ref_nom}"
                        )
                    if z_boot_nom is not None and z_ref_nom is not None:
                        diff = abs(z_boot_nom - float(z_ref_nom))
                        parity_max_diff = max(parity_max_diff, diff)
                        # Derived from float64 summation rounding over ~1e5 weighted events
                        # (descending suffix-sum vs unsorted np.sum; well within 1e-9 relative).
                        tol = 1e-9 * max(1.0, abs(float(z_ref_nom)))
                        if diff > tol:
                            raise AssertionError(
                                f"Bootstrap nominal parity diff {diff} > tol {tol} for {arm_name} {skey} {mass_lbl}"
                            )

        msd_reps = {float(sf): np.full(B, np.nan, dtype=np.float64) for sf in bkg_syst_fracs}
        mreg_reps = {float(sf): np.full(B, np.nan, dtype=np.float64) for sf in bkg_syst_fracs}
        per_ch_msd_reps = {
            sn: {float(sf): np.full(B, np.nan, dtype=np.float64) for sf in bkg_syst_fracs}
            for sn in native_subs
        }

        sfs = tuple(float(sf) for sf in bkg_syst_fracs)
        for bi in range(B):
            p_row = P[bi]
            z2_msd_acc = {sf: 0.0 for sf in sfs}
            ok_msd = {sf: True for sf in sfs}
            z2_mreg_acc = {sf: 0.0 for sf in sfs}
            ok_mreg = {sf: True for sf in sfs}
            for sn in native_subs:
                p_sub = p_row[subset_masks[sn]]
                r_msd = eval_sr_bootstrap_replica(ctx_msd[sn], p_sub, n_srs=k_sr, bkg_syst_fracs=sfs)
                r_mreg = eval_sr_bootstrap_replica(ctx_mreg[sn], p_sub, n_srs=k_sr, bkg_syst_fracs=sfs)
                for sf in sfs:
                    v_msd = r_msd[sf]
                    if v_msd is None:
                        ok_msd[sf] = False
                    else:
                        per_ch_msd_reps[sn][sf][bi] = v_msd
                        z2_msd_acc[sf] += v_msd * v_msd
                    v_mreg = r_mreg[sf]
                    if v_mreg is None:
                        ok_mreg[sf] = False
                    else:
                        z2_mreg_acc[sf] += v_mreg * v_mreg
            for sf in sfs:
                if ok_msd[sf]:
                    msd_reps[sf][bi] = math.sqrt(z2_msd_acc[sf])
                if ok_mreg[sf]:
                    mreg_reps[sf][bi] = math.sqrt(z2_mreg_acc[sf])

        arm_entry: dict[str, Any] = {}
        for sf in sfs:
            skey = f"syst{int(round(sf * 100)):02d}"
            arm_entry[f"msd_{skey}"] = msd_reps[sf]
            arm_entry[f"mreg_{skey}"] = mreg_reps[sf]
            arm_entry[f"per_sub_msd_{skey}"] = {sn: per_ch_msd_reps[sn][sf] for sn in native_subs}
        replicas_out[arm_name] = arm_entry

    return {
        "seed": int(seed),
        "n_replicas": B,
        "n_fold0_events": n_f0,
        "w_scale": float(w_scale),
        "ikp_scale": float(ikp_scale),
        "mean_replica_event_sum": round(float(np.mean(np.sum(P, axis=1))), 2),
        "nominal_parity_max_diff": parity_max_diff,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "replicas": replicas_out,
    }


def _finite_sd(arr: np.ndarray) -> tuple[float | None, float | None, int]:
    fin = np.isfinite(arr)
    n_fin = int(np.sum(fin))
    if n_fin == 0:
        return None, None, 0
    vals = arr[fin]
    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=1)) if n_fin >= 2 else 0.0
    return sd_v, mean_v, n_fin


def _paired_diff_stats(
    z_a_nom: float | None,
    rep_a: np.ndarray,
    z_b_nom: float | None,
    rep_b: np.ndarray,
) -> dict[str, Any]:
    """Compute paired difference stats for (A - B) using shared bootstrap replicas."""
    if z_a_nom is None or z_b_nom is None:
        return {
            "Z_a": z_a_nom,
            "Z_b": z_b_nom,
            "delta_nom": None,
            "sigma_diff": None,
            "delta_over_sigma": None,
            "p_b_ge_a": None,
            "p_a_gt_b": None,
            "n_paired_replicas": 0,
            "within_1sigma": False,
        }
    delta_nom = float(z_a_nom) - float(z_b_nom)
    mask = np.isfinite(rep_a) & np.isfinite(rep_b)
    n_p = int(np.sum(mask))
    if n_p < 2:
        return {
            "Z_a": float(z_a_nom),
            "Z_b": float(z_b_nom),
            "delta_nom": delta_nom,
            "sigma_diff": None,
            "delta_over_sigma": None,
            "p_b_ge_a": None,
            "p_a_gt_b": None,
            "n_paired_replicas": n_p,
            "within_1sigma": bool(delta_nom <= 0.0),
        }
    diffs = rep_a[mask] - rep_b[mask]
    sd = float(np.std(diffs, ddof=1))
    if sd == 0.0:
        d_over_s = 0.0 if abs(delta_nom) < 1e-15 else (float("inf") if delta_nom > 0.0 else float("-inf"))
        within = bool(delta_nom <= 0.0)
    else:
        d_over_s = delta_nom / sd
        within = bool(delta_nom < sd)
    return {
        "Z_a": float(z_a_nom),
        "Z_b": float(z_b_nom),
        "delta_nom": round(delta_nom, 6),
        "sigma_diff": round(sd, 6),
        "delta_over_sigma": round(d_over_s, 4) if math.isfinite(d_over_s) else None,
        "p_b_ge_a": round(float(np.mean(diffs <= 0.0)), 4),
        "p_a_gt_b": round(float(np.mean(diffs > 0.0)), 4),
        "n_paired_replicas": n_p,
        "within_1sigma": within,
    }


def _dimension_candidate_lists(
    par: str,
    present_reg_arms: list[str],
    arms_cfg: dict[str, Any],
) -> dict[str, list[str]]:
    """Build OFAT dimension candidate lists matching stage2_aggregate._select_winners_and_phase2."""
    par_arms = [a for a in present_reg_arms if arms_cfg.get(a, {}).get("paradigm") == par]
    par_set = set(par_arms)
    ref_arm = next((a for a in par_arms if arms_cfg.get(a, {}).get("ablation_dim") == "reference"), None)
    dims = sorted({str(arms_cfg.get(a, {}).get("ablation_dim", "")) for a in par_arms} - {"", "reference", "blend"})

    out: dict[str, list[str]] = {}
    for dim in dims:
        cands = [a for a in par_arms if arms_cfg.get(a, {}).get("ablation_dim") == dim]
        if ref_arm and dim in ("model", "loss", "target", "target_0lep_weight", "split", "tokens", "pooling_vs_arch"):
            if ref_arm not in cands:
                cands.append(ref_arm)
        if par == "B" and dim == "decorrelation" and ref_arm and ref_arm not in cands:
            cands.append(ref_arm)
        if par == "A" and dim == "decorrelation":
            for na in ("a_plr_tailfp_nodecor", "a_epart_tailfp_nodecor", "a_plr_tailfp_disco", "a_epart_tailfp_disco"):
                if na in par_set and na not in cands:
                    cands.append(na)
        if par == "B" and dim == "pooling_target":
            if "b_unified_xgb_tailfp" in par_set and "b_unified_xgb_tailfp" not in cands:
                cands.append("b_unified_xgb_tailfp")
        if dim == "fit_mass":
            twins = ("a_plr_tailfp_disco", "a_epart_tailfp_disco") if par == "A" else ("b_ref_1ch_raw_disco",)
            for tw in twins:
                if tw in par_set and tw not in cands:
                    cands.append(tw)
        out[dim] = cands
    return out


def apply_screening_rule(
    arm_evals: dict[str, dict[str, Any]],
    boot_replicas: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    *,
    norm_key: str = "fold0_x5g",
    syst_keys: tuple[str, ...] = ("syst20", "syst05"),
) -> dict[str, Any]:
    """Apply the mechanical Stage-2 fold-0 screening and advance rules across syst20 and syst05."""
    arms_cfg = cfg.get("arms", {})
    supp_cfg = cfg.get("supplementary_arms") or {}
    supp_names = set(supp_cfg.keys())

    present_reg = [
        a for a in arm_evals
        if a not in supp_names and arms_cfg.get(a, {}).get("ablation_dim") != "supplementary_control"
        and arms_cfg.get(a, {}).get("family") != "blend"
    ]
    present_supp = [a for a in arm_evals if a in supp_names]

    def _nom_val(arm: str, skey: str, field: str) -> float | None:
        v = arm_evals[arm][norm_key][skey].get(field)
        return float(v) if v is not None else None

    def _nom_auc(arm: str) -> float:
        v = arm_evals[arm][norm_key].get("roc_and_decor", {}).get("union_auc")
        return float(v) if v is not None else -1.0

    def _pick_winner(cands: list[str], skey: str, field: str) -> str | None:
        valid = [a for a in cands if _nom_val(a, skey, field) is not None]
        if not valid:
            return None
        return max(valid, key=lambda a: (_nom_val(a, skey, field), _nom_auc(a), a))

    per_syst_results: dict[str, Any] = {}
    arm_reasons: dict[str, dict[str, list[str]]] = {
        a: {sk: [] for sk in syst_keys} for a in arm_evals
    }
    unconditional_reasons: dict[str, list[str]] = {a: [] for a in arm_evals}

    for a in present_reg:
        if arms_cfg.get(a, {}).get("ablation_dim") == "reference":
            unconditional_reasons[a].append("reference_arm")

    for skey in syst_keys:
        dim_details: dict[str, Any] = {"A": {}, "B": {}}
        decor_class_best: dict[str, Any] = {"A": {}, "B": {}}
        paradigm_rankings: dict[str, Any] = {"A": {}, "B": {}}

        for par in ("A", "B"):
            par_arms = [a for a in present_reg if arms_cfg.get(a, {}).get("paradigm") == par]
            dim_cands = _dimension_candidate_lists(par, present_reg, arms_cfg)

            for dim, cands in dim_cands.items():
                if dim == "fit_mass":
                    # Sub-view (a): m_SD metric across fit_mass candidates + m_SD twins
                    win_msd = _pick_winner(cands, skey, "primary_msd")
                    rows_msd = {}
                    for a in cands:
                        st = _paired_diff_stats(
                            _nom_val(win_msd, skey, "primary_msd") if win_msd else None,
                            boot_replicas[win_msd][f"msd_{skey}"] if win_msd else np.empty(0),
                            _nom_val(a, skey, "primary_msd"),
                            boot_replicas[a][f"msd_{skey}"],
                        )
                        rows_msd[a] = st
                        if win_msd is not None and st["within_1sigma"]:
                            tag = f"dim_winner:{dim}:msd" if a == win_msd else f"within_1sigma:{dim}:msd"
                            arm_reasons[a][skey].append(tag)

                    # Sub-view (b): m_reg metric across fit_mass candidates + m_SD twins
                    win_mreg = _pick_winner(cands, skey, "primary_mreg")
                    rows_mreg = {}
                    for a in cands:
                        st = _paired_diff_stats(
                            _nom_val(win_mreg, skey, "primary_mreg") if win_mreg else None,
                            boot_replicas[win_mreg][f"mreg_{skey}"] if win_mreg else np.empty(0),
                            _nom_val(a, skey, "primary_mreg"),
                            boot_replicas[a][f"mreg_{skey}"],
                        )
                        rows_mreg[a] = st
                        if win_mreg is not None and st["within_1sigma"]:
                            tag = f"dim_winner:{dim}:mreg" if a == win_mreg else f"within_1sigma:{dim}:mreg"
                            arm_reasons[a][skey].append(tag)

                    # Sub-view (c): native-axis twin comparison Z(mreg_arm on m_reg) vs Z(msd_twin on m_SD)
                    twin_pairs = (
                        [("plr", "a_plr_tailfp_disco_mreg", "a_plr_tailfp_disco"), ("epart", "a_epart_tailfp_disco_mreg", "a_epart_tailfp_disco")]
                        if par == "A"
                        else [("epart_1ch", "b_1ch_raw_disco_mreg", "b_ref_1ch_raw_disco")]
                    )
                    twin_comp: dict[str, Any] = {}
                    for tname, mreg_a, msd_a in twin_pairs:
                        if mreg_a in arm_evals and msd_a in arm_evals:
                            st = _paired_diff_stats(
                                _nom_val(msd_a, skey, "primary_msd"),
                                boot_replicas[msd_a][f"msd_{skey}"],
                                _nom_val(mreg_a, skey, "primary_mreg"),
                                boot_replicas[mreg_a][f"mreg_{skey}"],
                            )
                            twin_comp[tname] = {
                                "mreg_arm": mreg_a,
                                "msd_twin_arm": msd_a,
                                **st,
                            }
                            if st["within_1sigma"]:
                                arm_reasons[mreg_a][skey].append(f"within_1sigma:fit_mass_native_twin:{tname}")

                    dim_details[par][dim] = {
                        "candidates": cands,
                        "winner_msd": win_msd,
                        "winner_mreg": win_mreg,
                        "msd_comparisons": rows_msd,
                        "mreg_comparisons": rows_mreg,
                        "native_twin_comparisons": twin_comp,
                    }
                else:
                    win = _pick_winner(cands, skey, "primary_msd")
                    comp_rows = {}
                    for a in cands:
                        st = _paired_diff_stats(
                            _nom_val(win, skey, "primary_msd") if win else None,
                            boot_replicas[win][f"msd_{skey}"] if win else np.empty(0),
                            _nom_val(a, skey, "primary_msd"),
                            boot_replicas[a][f"msd_{skey}"],
                        )
                        comp_rows[a] = st
                        if win is not None and st["within_1sigma"]:
                            tag = f"dim_winner:{dim}" if a == win else f"within_1sigma:{dim}"
                            arm_reasons[a][skey].append(tag)
                    dim_details[par][dim] = {
                        "candidates": cands,
                        "winner_msd": win,
                        "comparisons": comp_rows,
                    }

            # Best arm of each decorrelation class (both decor_dim and paradigm_wide m_SD-trained)
            classes = ("none", "disco") if par == "A" else ("none", "disco", "strat_disco", "mode")
            dec_cands = dim_cands.get("decorrelation", [])
            par_msd_trained = [a for a in par_arms if arms_cfg.get(a, {}).get("mass_axis", "msd") == "msd"]
            by_cls_dim: dict[str, str | None] = {}
            by_cls_wide: dict[str, str | None] = {}
            for dcls in classes:
                c_dim = [a for a in dec_cands if arms_cfg.get(a, {}).get("decor_mode", "none") == dcls]
                b_dim = _pick_winner(c_dim, skey, "primary_msd")
                by_cls_dim[dcls] = b_dim
                if b_dim is not None:
                    arm_reasons[b_dim][skey].append(f"best_decor_class_dim:{dcls}")

                c_wide = [a for a in par_msd_trained if arms_cfg.get(a, {}).get("decor_mode", "none") == dcls]
                b_wide = _pick_winner(c_wide, skey, "primary_msd")
                by_cls_wide[dcls] = b_wide
                if b_wide is not None:
                    arm_reasons[b_wide][skey].append(f"best_decor_class_wide:{dcls}")

            decor_class_best[par] = {
                "classes": list(classes),
                "best_by_decor_class_dim": by_cls_dim,
                "best_by_decor_class_paradigm_wide": by_cls_wide,
                "differs_between_dim_and_wide": [
                    dcls for dcls in classes if by_cls_dim.get(dcls) != by_cls_wide.get(dcls)
                ],
            }

            # Overall paradigm ranking & P(top 5) >= 0.16 on primary m_SD metric
            B_reps = len(next(iter(boot_replicas.values()))[f"msd_{skey}"]) if par_arms else 0
            p_top5_all: dict[str, float] = {}
            p_top5_msd_only: dict[str, float] = {}

            if par_arms and B_reps > 0:
                mat_all = np.stack([boot_replicas[a][f"msd_{skey}"] for a in par_arms], axis=0)  # (N_arms, B)
                fin_all = np.isfinite(mat_all)
                for idx_a, a in enumerate(par_arms):
                    z_a = mat_all[idx_a]
                    ok_a = fin_all[idx_a]
                    # Strict count of evaluable arms beating arm a in each replica
                    better = np.sum(fin_all & (mat_all > z_a[None, :]), axis=0)
                    in_t5 = ok_a & (better < 5)
                    p5 = float(np.mean(in_t5))
                    p_top5_all[a] = round(p5, 4)
                    if p5 >= 0.16:
                        arm_reasons[a][skey].append("p_top5_ge_0.16")

                msd_only_idx = [i for i, a in enumerate(par_arms) if arms_cfg.get(a, {}).get("mass_axis", "msd") == "msd"]
                if msd_only_idx:
                    mat_mo = mat_all[msd_only_idx]
                    fin_mo = np.isfinite(mat_mo)
                    for pos_i, idx_a in enumerate(msd_only_idx):
                        a = par_arms[idx_a]
                        z_a = mat_mo[pos_i]
                        better_mo = np.sum(fin_mo & (mat_mo > z_a[None, :]), axis=0)
                        p_top5_msd_only[a] = round(float(np.mean(fin_mo[pos_i] & (better_mo < 5))), 4)

            ordered_par = sorted(
                par_arms,
                key=lambda a: (
                    -(_nom_val(a, skey, "primary_msd") if _nom_val(a, skey, "primary_msd") is not None else -1e9),
                    -_nom_auc(a),
                    a,
                ),
            )
            rank_rows = []
            for r_i, a in enumerate(ordered_par, start=1):
                sd_msd, mean_msd, n_ev_msd = _finite_sd(boot_replicas[a][f"msd_{skey}"])
                sd_mreg, mean_mreg, n_ev_mreg = _finite_sd(boot_replicas[a][f"mreg_{skey}"])
                rank_rows.append(
                    {
                        "rank": r_i,
                        "arm": a,
                        "family": arms_cfg.get(a, {}).get("family"),
                        "ablation_dim": arms_cfg.get(a, {}).get("ablation_dim"),
                        "mass_axis": arms_cfg.get(a, {}).get("mass_axis", "msd"),
                        "decor_mode": arms_cfg.get(a, {}).get("decor_mode", "none"),
                        "primary_msd": _nom_val(a, skey, "primary_msd"),
                        "boot_sd_msd": round(sd_msd, 6) if sd_msd is not None else None,
                        "boot_mean_msd": round(mean_msd, 6) if mean_msd is not None else None,
                        "n_eval_replicas_msd": n_ev_msd,
                        "primary_mreg": _nom_val(a, skey, "primary_mreg"),
                        "boot_sd_mreg": round(sd_mreg, 6) if sd_mreg is not None else None,
                        "boot_mean_mreg": round(mean_mreg, 6) if mean_mreg is not None else None,
                        "n_eval_replicas_mreg": n_ev_mreg,
                        "p_top5": p_top5_all.get(a),
                        "p_top5_msd_trained_only": p_top5_msd_only.get(a),
                        "advances_under_this_syst": bool(arm_reasons[a][skey] or unconditional_reasons[a]),
                        "reasons_under_this_syst": sorted(set(arm_reasons[a][skey] + unconditional_reasons[a])),
                    }
                )
            paradigm_rankings[par] = rank_rows

        per_syst_results[skey] = {
            "dimensions": dim_details,
            "decorrelation_classes": decor_class_best,
            "paradigm_rankings": paradigm_rankings,
        }

    # Supplementary controls: advance together with control_of reference, never selected
    supp_comparisons: dict[str, Any] = {}
    for s_arm in present_supp:
        scfg = supp_cfg[s_arm]
        ref_arm = scfg.get("control_of")
        ref_adv = bool(ref_arm and (any(arm_reasons.get(ref_arm, {}).get(sk) for sk in syst_keys) or unconditional_reasons.get(ref_arm)))
        if ref_adv:
            unconditional_reasons[s_arm].append(f"supplementary_control_with:{ref_arm}")
        comp_by_syst: dict[str, Any] = {}
        for skey in syst_keys:
            comp_by_syst[skey] = {
                "msd": _paired_diff_stats(
                    _nom_val(s_arm, skey, "primary_msd"),
                    boot_replicas[s_arm][f"msd_{skey}"],
                    _nom_val(ref_arm, skey, "primary_msd") if ref_arm in arm_evals else None,
                    boot_replicas[ref_arm][f"msd_{skey}"] if ref_arm in boot_replicas else np.empty(0),
                ),
                "mreg": _paired_diff_stats(
                    _nom_val(s_arm, skey, "primary_mreg"),
                    boot_replicas[s_arm][f"mreg_{skey}"],
                    _nom_val(ref_arm, skey, "primary_mreg") if ref_arm in arm_evals else None,
                    boot_replicas[ref_arm][f"mreg_{skey}"] if ref_arm in boot_replicas else np.empty(0),
                ),
            }
        supp_comparisons[s_arm] = {
            "control_of": ref_arm,
            "selected": False,
            "advances_folds1to4": ref_adv,
            "comparisons_control_minus_reference": comp_by_syst,
        }

    # Combine per-arm outcome across syst20 and syst05
    arm_outcomes: dict[str, Any] = {}
    for a in arm_evals:
        is_supp = a in supp_names
        acfg = supp_cfg[a] if is_supp else arms_cfg.get(a, {})
        r20 = sorted(set(arm_reasons[a].get("syst20", [])))
        r05 = sorted(set(arm_reasons[a].get("syst05", [])))
        r_unc = sorted(set(unconditional_reasons[a]))
        adv = bool(r20 or r05 or r_unc)
        all_reasons = sorted(set(r20 + r05 + r_unc))

        by_sk_summary = {}
        for skey in syst_keys:
            par = str(acfg.get("paradigm", ""))
            r_list = per_syst_results[skey]["paradigm_rankings"].get(par, []) if not is_supp else []
            r_entry = next((x for x in r_list if x["arm"] == a), None)
            sd_msd, _, n_msd = _finite_sd(boot_replicas[a][f"msd_{skey}"])
            sd_mreg, _, n_mreg = _finite_sd(boot_replicas[a][f"mreg_{skey}"])
            by_sk_summary[skey] = {
                "primary_msd": _nom_val(a, skey, "primary_msd"),
                "boot_sd_msd": round(sd_msd, 6) if sd_msd is not None else None,
                "n_eval_replicas_msd": n_msd,
                "primary_mreg": _nom_val(a, skey, "primary_mreg"),
                "boot_sd_mreg": round(sd_mreg, 6) if sd_mreg is not None else None,
                "n_eval_replicas_mreg": n_mreg,
                "paradigm_rank": r_entry["rank"] if r_entry else None,
                "p_top5": r_entry["p_top5"] if r_entry else None,
                "p_top5_msd_trained_only": r_entry["p_top5_msd_trained_only"] if r_entry else None,
                "reasons": sorted(set(arm_reasons[a].get(skey, []))),
            }

        arm_outcomes[a] = {
            "arm": a,
            "paradigm": acfg.get("paradigm"),
            "family": acfg.get("family"),
            "split": acfg.get("split"),
            "ablation_dim": acfg.get("ablation_dim"),
            "decor_mode": acfg.get("decor_mode", "none"),
            "mass_axis": acfg.get("mass_axis", "msd"),
            "target_mode": acfg.get("target_mode", "binary"),
            "is_supplementary": is_supp,
            "selected": False if is_supp else adv,
            "advances": adv,
            "advanced_by_syst20": bool(r20),
            "advanced_by_syst05": bool(r05),
            "advanced_unconditional": bool(r_unc),
            "advance_reasons": all_reasons,
            "by_syst": by_sk_summary,
        }

    advancing_neural = [
        a for a, info in arm_outcomes.items()
        if info["family"] in ("plr", "epart") and info["advances"]
    ]
    dropped_neural = [
        a for a, info in arm_outcomes.items()
        if info["family"] in ("plr", "epart") and not info["advances"]
    ]

    return {
        "per_syst": per_syst_results,
        "supplementary_controls": supp_comparisons,
        "arm_outcomes": arm_outcomes,
        "advancing_neural_arms": advancing_neural,
        "dropped_neural_arms": dropped_neural,
    }


def _evaluate_gbdt_5fold_crosscheck(
    gbdt_arms: list[str],
    stage2_root: Path,
    arrays_all: dict[str, np.ndarray],
    cfg: dict[str, Any],
    boot_replicas: dict[str, dict[str, Any]],
    arm_evals: dict[str, dict[str, Any]],
    *,
    k_sr: int,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Cross-check fold0_x5g against 5-fold OOF (via resolve_latest_complete_fold_dir) for GBDT arms."""
    in_pool = (arrays_all["ch_id"] >= 0) & (arrays_all["ch_id"] <= 4)
    arr_pool = {k: v[in_pool] for k, v in arrays_all.items()}
    out: dict[str, Any] = {}

    for arm in gbdt_arms:
        arm_dir = stage2_root / arm
        arm_cfg = cfg["arms"][arm]
        found = [
            f for f in range(n_folds)
            if resolve_latest_complete_fold_dir(arm_dir, f, require_converged=True) is not None
        ]
        if len(found) != n_folds:
            out[arm] = {
                "status": "pending",
                "folds_present": found,
                "missing_folds": [f for f in range(n_folds) if f not in found],
            }
            continue

        merged = merge_fold_oof(
            arm_dir,
            n_events=len(arrays_all["w"]),
            ch_id=arrays_all["ch_id"],
            fold=arrays_all["fold"],
            n_folds=n_folds,
            allow_partial_folds=False,
            require_converged=True,
        )
        cov = merged["covered_mask"]
        if not np.array_equal(cov, in_pool):
            raise AssertionError(f"5-fold OOF coverage mismatch for {arm}")

        ev_5f = _evaluate_masked_predictions(
            merged["oof_logit"][cov],
            arr_pool,
            arm_cfg,
            k_sr=k_sr,
            w_scale=1.0,
            ikp_scale=1.0,
            bkg_syst_fracs=(0.20, 0.05),
            include_roc_and_decor=True,
        )
        comp_syst: dict[str, Any] = {}
        for skey in ("syst20", "syst05"):
            z_f0 = arm_evals[arm]["fold0_x5g"][skey]["primary_msd"]
            z_5f = ev_5f[skey]["primary_msd"]
            sd_f0, _, _ = _finite_sd(boot_replicas[arm][f"msd_{skey}"])
            pull_prim = (
                round((float(z_f0) - float(z_5f)) / float(sd_f0), 3)
                if (z_f0 is not None and z_5f is not None and sd_f0 is not None and sd_f0 > 0.0)
                else None
            )

            per_sub_cmp: dict[str, Any] = {}
            sub_reps = boot_replicas[arm][f"per_sub_msd_{skey}"]
            for sn, r_vec in sub_reps.items():
                sd_s, _, _ = _finite_sd(r_vec)
                if sn in CHANNELS_UNI.values():
                    zf0_s = arm_evals[arm]["fold0_x5g"][skey]["per_channel_msd"].get(sn)
                    z5f_s = ev_5f[skey]["per_channel_msd"].get(sn)
                else:
                    zf0_s = arm_evals[arm]["fold0_x5g"][skey]["union_msd"].get("Z_syst_tot")
                    z5f_s = ev_5f[skey]["union_msd"].get("Z_syst_tot")
                pull_s = (
                    round((float(zf0_s) - float(z5f_s)) / float(sd_s), 3)
                    if (zf0_s is not None and z5f_s is not None and sd_s is not None and sd_s > 0.0)
                    else None
                )
                per_sub_cmp[sn] = {
                    "fold0_x5g": zf0_s,
                    "fold0_boot_sd": round(sd_s, 6) if sd_s is not None else None,
                    "oof_5fold": z5f_s,
                    "pull_f0_minus_5f_over_sd": pull_s,
                }
            comp_syst[skey] = {
                "primary_fold0_x5g": z_f0,
                "primary_fold0_boot_sd": round(sd_f0, 6) if sd_f0 is not None else None,
                "primary_oof_5fold": z_5f,
                "primary_pull": pull_prim,
                "per_subset": per_sub_cmp,
            }
        out[arm] = {
            "status": "complete",
            "folds_present": merged["folds_present"],
            "fold_attempts_used": merged["fold_attempts_used"],
            "roc_5fold": ev_5f["roc_and_decor"],
            "comparison": comp_syst,
        }
    return out


def _evaluate_superseded_references(
    arm_names: list[str],
    stage2_root: Path,
    arrays_f0: dict[str, np.ndarray],
    cfg: dict[str, Any],
    *,
    n_events: int,
    ch_id: np.ndarray,
    fold: np.ndarray,
    k_sr: int,
) -> dict[str, Any]:
    """Evaluate superseded fold-0 directories as reference-only columns (never ranked or selected)."""
    all_cfg = {**cfg.get("arms", {}), **(cfg.get("supplementary_arms") or {})}
    out: dict[str, Any] = {}
    for arm in arm_names:
        arm_cfg = all_cfg[arm]
        arm_out: dict[str, Any] = {}
        for tag in ("superseded_stop1", "superseded_recipe1", "superseded_recipe2"):
            sdir = stage2_root / arm / tag / "fold0"
            if not (sdir / "preds.npz").is_file() or not (sdir / "summary.json").is_file():
                continue
            try:
                loaded = _load_fold0_preds(
                    f"{arm}/{tag}",
                    sdir,
                    n_events=n_events,
                    ch_id=ch_id,
                    fold=fold,
                    arm_cfg=arm_cfg,
                    require_converged=False,
                )
            except Exception as exc:
                arm_out[tag] = {"status": "unusable", "error": str(exc)}
                continue
            ev = _evaluate_masked_predictions(
                loaded["logit_cov0"],
                arrays_f0,
                arm_cfg,
                k_sr=k_sr,
                w_scale=5.0,
                ikp_scale=5.0,
                bkg_syst_fracs=(0.20, 0.05),
                include_roc_and_decor=True,
            )
            arm_out[tag] = {
                "status": "ok",
                "converged": bool(loaded["summary"].get("converged", False)),
                "syst20_primary_msd": ev["syst20"]["primary_msd"],
                "syst20_primary_mreg": ev["syst20"]["primary_mreg"],
                "syst05_primary_msd": ev["syst05"]["primary_msd"],
                "syst05_primary_mreg": ev["syst05"]["primary_mreg"],
                "union_auc_pw_msd": ev["roc_and_decor"].get("union_auc_pw_msd"),
                "union_eff_1e3_pw_msd": ev["roc_and_decor"].get("union_eff_1e3_pw_msd"),
            }
        if arm_out:
            out[arm] = arm_out
    return out


def compute_f1to4_gpu_budget(
    advancing_neural_arms: list[str],
    stage2_root: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute #247 reuse-fold0-HPO vs full-HPO GPU-h budgets and verify fold-0 trial selections."""
    all_cfg = {**cfg.get("arms", {}), **(cfg.get("supplementary_arms") or {})}
    hpo_spaces = cfg.get("hpo_spaces", {})
    per_arm: dict[str, Any] = {}
    tot_reuse_exp = 0.0
    tot_reuse_max = 0.0
    tot_reuse_cap = 0.0
    tot_full_exp = 0.0
    tot_full_max = 0.0
    tot_full_cap = 0.0

    for arm in advancing_neural_arms:
        acfg = all_cfg[arm]
        wkey = walltime_key_for_arm(acfg)
        hpo_cfg = _resolve_hpo_cfg(acfg, hpo_spaces)
        wt_reuse = compute_walltime(wkey, hpo_cfg=hpo_cfg, arm_cfg=acfg, n_arms=1, n_folds=1, reuse_fold0_hpo=True)
        wt_full = compute_walltime(wkey, hpo_cfg=hpo_cfg, arm_cfg=acfg, n_arms=1, n_folds=1, reuse_fold0_hpo=False)

        f0_dir = resolve_latest_complete_fold_dir(stage2_root / arm, 0, require_converged=True)
        f0_trials: dict[str, Any] = {}
        if f0_dir is not None:
            f0_sum = json.loads((f0_dir / "summary.json").read_text())
            for sn, sv in f0_sum.get("subsets", {}).items():
                f0_trials[sn] = {
                    "chosen_trial": sv.get("chosen_trial"),
                    "chosen_hyperparams": sv.get("chosen_hyperparams"),
                    "best_epoch": sv.get("best_epoch"),
                    "convergence_reason": sv.get("convergence_reason"),
                }

        tot_reuse_exp += 4.0 * wt_reuse["expected_hours"]
        tot_reuse_max += 4.0 * wt_reuse["max_work_hours"]
        tot_reuse_cap += 4.0 * wt_reuse["wall_hours"]
        tot_full_exp += 4.0 * wt_full["expected_hours"]
        tot_full_max += 4.0 * wt_full["max_work_hours"]
        tot_full_cap += 4.0 * wt_full["wall_hours"]

        per_arm[arm] = {
            "family": acfg["family"],
            "split": acfg["split"],
            "target_mode": acfg.get("target_mode", "binary"),
            "decor_mode": acfg.get("decor_mode", "none"),
            "mass_axis": acfg.get("mass_axis", "msd"),
            "fold0_selected_trials": f0_trials,
            "reuse_fold0_hpo_per_fold": {
                "expected_hours": wt_reuse["expected_hours"],
                "max_work_hours": wt_reuse["max_work_hours"],
                "walltime": wt_reuse["time"],
                "wall_hours": wt_reuse["wall_hours"],
            },
            "full_hpo_per_fold": {
                "expected_hours": wt_full["expected_hours"],
                "max_work_hours": wt_full["max_work_hours"],
                "walltime": wt_full["time"],
                "wall_hours": wt_full["wall_hours"],
            },
        }

    return {
        "n_advancing_neural_arms": len(advancing_neural_arms),
        "n_jobs_folds1to4": 4 * len(advancing_neural_arms),
        "reuse_fold0_hpo_totals": {
            "expected_gpu_h": round(tot_reuse_exp, 2),
            "max_work_gpu_h": round(tot_reuse_max, 2),
            "requested_cap_gpu_h": round(tot_reuse_cap, 2),
        },
        "full_4trial_hpo_totals": {
            "expected_gpu_h": round(tot_full_exp, 2),
            "max_work_gpu_h": round(tot_full_max, 2),
            "requested_cap_gpu_h": round(tot_full_cap, 2),
        },
        "per_arm": per_arm,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--stage2-root", type=Path, default=DEFAULT_STAGE2_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--arms", type=str, default=None, help="Optional comma-separated subset of arms (for pilot/test)")
    ap.add_argument("--bootstrap-B", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--allow-missing-arms", action="store_true", help="Allow partial arm subset (smoke/pilot only)")
    ap.add_argument("--skip-crosschecks", action="store_true", help="Skip 5-fold GBDT cross-check & superseded refs")
    args = ap.parse_args()

    if args.bootstrap_B < 2:
        raise ValueError(f"--bootstrap-B must be >= 2, got {args.bootstrap_B}")

    t0 = time.monotonic()
    cfg = load_stage2_config(args.config)
    k_sr = get_n_srs_per_category(cfg)
    arms_cfg = cfg["arms"]
    supp_cfg = cfg.get("supplementary_arms") or {}

    if args.arms:
        target_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        target_arms = [a for a, c in arms_cfg.items() if c["family"] != "blend"] + list(supp_cfg.keys())

    with np.load(args.npz, allow_pickle=False) as d:
        keys = ["fit_msd", "fit_mreg", "fit_vsc", "ch_id", "fold", "w", "w_base", "is_mc", "is_sig", "is_qcd", "gen_mult_bucket"]
        arrays_all = {k: d[k] for k in keys}
        if "inv_keep_prob" in d.files:
            arrays_all["inv_keep_prob"] = d["inv_keep_prob"]

    assert_arrays_blinded(
        arrays_all["is_mc"], arrays_all["fit_vsc"], arrays_all["fit_msd"], arrays_all["fit_mreg"], context="stage2_screening"
    )
    n_events = len(arrays_all["w"])
    ch_id = arrays_all["ch_id"]
    fold = arrays_all["fold"]
    in_pool = (ch_id >= 0) & (ch_id <= 4)
    cov0 = in_pool & (fold == 0)
    arrays_f0 = {k: v[cov0] for k, v in arrays_all.items()}

    all_cfg = {**arms_cfg, **supp_cfg}
    arm_preds: dict[str, dict[str, Any]] = {}
    arm_evals: dict[str, dict[str, Any]] = {}
    failed_or_missing: dict[str, str] = {}

    for arm_name in target_arms:
        acfg = all_cfg[arm_name]
        arm_dir = args.stage2_root / arm_name
        fdir_conv = resolve_latest_complete_fold_dir(arm_dir, 0, require_converged=True)
        if fdir_conv is None:
            fdir_any = resolve_latest_complete_fold_dir(arm_dir, 0, require_converged=False)
            failed_or_missing[arm_name] = "unconverged" if fdir_any is not None else "missing"
            continue
        loaded = _load_fold0_preds(
            arm_name,
            fdir_conv,
            n_events=n_events,
            ch_id=ch_id,
            fold=fold,
            arm_cfg=acfg,
            require_converged=True,
        )
        arm_preds[arm_name] = {**loaded, "arm_cfg": acfg}
        arm_evals[arm_name] = evaluate_arm_fold0(
            loaded["logit_cov0"], arrays_f0, acfg, k_sr=k_sr, bkg_syst_fracs=(0.20, 0.05)
        )

    if failed_or_missing and not args.allow_missing_arms:
        raise RuntimeError(f"Missing or unconverged fold-0 outputs for arms: {failed_or_missing}")
    if not arm_evals:
        raise RuntimeError("No valid fold-0 arms loaded")

    boot_res = run_paired_bootstrap(
        arm_preds,
        arrays_f0,
        k_sr=k_sr,
        n_replicas=args.bootstrap_B,
        seed=args.seed,
        w_scale=5.0,
        ikp_scale=5.0,
        bkg_syst_fracs=(0.20, 0.05),
        nominal_evals=arm_evals,
    )

    screening_res = apply_screening_rule(
        arm_evals,
        boot_res["replicas"],
        cfg,
        norm_key="fold0_x5g",
        syst_keys=("syst20", "syst05"),
    )

    gbdt_arms = [a for a in arm_evals if all_cfg[a]["family"] in ("xgb", "lgb", "catboost")]
    gbdt_5fold = (
        {}
        if args.skip_crosschecks
        else _evaluate_gbdt_5fold_crosscheck(
            gbdt_arms, args.stage2_root, arrays_all, cfg, boot_res["replicas"], arm_evals, k_sr=k_sr
        )
    )
    superseded_refs = (
        {}
        if args.skip_crosschecks
        else _evaluate_superseded_references(
            list(arm_evals.keys()),
            args.stage2_root,
            arrays_f0,
            cfg,
            n_events=n_events,
            ch_id=ch_id,
            fold=fold,
            k_sr=k_sr,
        )
    )
    gpu_budget = compute_f1to4_gpu_budget(
        screening_res["advancing_neural_arms"], args.stage2_root, cfg
    )

    out_dir = _non_overwriting_dir(args.out_dir)
    created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    arm_blocks: dict[str, Any] = {}
    for arm_name, ev in arm_evals.items():
        arm_blocks[arm_name] = {
            **screening_res["arm_outcomes"][arm_name],
            "fold0_dir": arm_preds[arm_name]["fold_dir"],
            "fold0_attempt_dir": arm_preds[arm_name]["attempt_dir"],
            "fold0_x5g": ev["fold0_x5g"],
            "fold0_x1": ev["fold0_x1"],
        }

    screening_payload = {
        "created_at": created_at,
        "npz": str(args.npz),
        "stage2_root": str(args.stage2_root),
        "config": str(args.config),
        "n_srs_per_category": k_sr,
        "n_fold0_events": int(len(arrays_f0["w"])),
        "normalisation_primary": "fold0_x5g (weights x 5.0, raw-count floors on 5.0 x fold-0 raw counts)",
        "normalisation_unscaled": "fold0_x1 (unscaled fold-0 weights and raw-count floors)",
        "bootstrap": {
            "method": "paired_poisson_1_with_sr_reoptimisation",
            "seed": boot_res["seed"],
            "n_replicas": boot_res["n_replicas"],
            "mean_replica_event_sum": boot_res["mean_replica_event_sum"],
            "nominal_parity_max_diff": boot_res["nominal_parity_max_diff"],
            "elapsed_s": boot_res["elapsed_s"],
        },
        "failed_or_missing_arms": failed_or_missing,
        "arms": arm_blocks,
        "per_syst": screening_res["per_syst"],
        "supplementary_controls": screening_res["supplementary_controls"],
        "advancing_neural_arms": screening_res["advancing_neural_arms"],
        "dropped_neural_arms": screening_res["dropped_neural_arms"],
        "gbdt_5fold_crosscheck": gbdt_5fold,
        "reference_superseded": superseded_refs,
        "folds1to4_gpu_budget": gpu_budget,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": get_peak_rss_mb(),
    }

    scr_p = _non_overwriting_file(out_dir / "screening.json")
    scr_p.write_text(json.dumps(screening_payload, indent=2))

    adv_payload = {
        "created_at": created_at,
        "screening_json": str(scr_p),
        "hpo_mode_folds1to4": "reuse_fold0_hpo (#247)",
        "advancing_neural_arms": screening_res["advancing_neural_arms"],
        "dropped_neural_arms": screening_res["dropped_neural_arms"],
        "supplementary_arms_included": [
            a for a in screening_res["advancing_neural_arms"] if a in supp_cfg
        ],
        "outcomes_by_arm": {
            a: screening_res["arm_outcomes"][a]
            for a in list(screening_res["advancing_neural_arms"]) + list(screening_res["dropped_neural_arms"])
        },
        "folds1to4_gpu_budget": gpu_budget,
    }
    adv_p = _non_overwriting_file(out_dir / "advancing_neural_arms.json")
    adv_p.write_text(json.dumps(adv_payload, indent=2))

    print(
        f"=== DONE stage2_screening ({len(arm_evals)} arms, B={args.bootstrap_B}, "
        f"adv_nn={len(screening_res['advancing_neural_arms'])}, drop_nn={len(screening_res['dropped_neural_arms'])}, "
        f"{screening_payload['elapsed_s']}s) -> {scr_p} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
