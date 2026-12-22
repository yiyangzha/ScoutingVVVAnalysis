"""Stage-2 (vvv_py) OOF merger, shared evaluator, OFAT winner selector, and Phase-2 config generator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import yaml

from features_v26 import CHANNELS_UNI
from locations import DATA_DIR
from metrics_and_sr_v26 import compute_qcd_decorrelation_metrics, eval_channel_or_union, roc_auc_and_tail
from stage2_common import (
    assert_arrays_blinded,
    get_n_srs_per_category,
    get_peak_rss_mb,
    load_stage2_config,
    resolve_latest_complete_fold_dir,
)

DEFAULT_CFG = Path(__file__).resolve().parent / "stage2_arms.yaml"


def _non_overwriting_path(path: Path) -> Path:
    """Return `path` if it does not exist, else `<stem>_attempt<k><suffix>` without overwriting."""
    p = Path(path)
    if not p.exists():
        return p
    attempt = 2
    while True:
        cand = p.with_name(f"{p.stem}_attempt{attempt}{p.suffix}")
        if not cand.exists():
            return cand
        attempt += 1


def _weighted_sr_purity(entries: list[tuple[str, dict[str, Any]]]) -> float | None:
    """Compute signal-yield-weighted GEN 0-lep purity across all SRs of evaluable entries."""
    s_tot = 0.0
    s0_tot = 0.0
    for _, d in entries:
        if not bool(d.get("evaluable")):
            continue
        for sr in d.get("srs", []):
            s_val = sr.get("S")
            pur = sr.get("gen_0lep_purity")
            if s_val is not None and pur is not None and float(s_val) > 0.0:
                sv = float(s_val)
                s_tot += sv
                s0_tot += sv * float(pur)
    return round(s0_tot / s_tot, 4) if s_tot > 0.0 else None


def _combine_z(entries: list[tuple[str, dict[str, Any]]], key: str = "Z_syst20_tot") -> dict[str, Any]:
    eval_chs: list[str] = []
    non_eval_chs: list[dict[str, str]] = []
    z2_vals: list[float] = []
    for cname, d in entries:
        is_ev = bool(d.get("evaluable")) and d.get(key) is not None
        if is_ev:
            eval_chs.append(cname)
            z2_vals.append(float(d[key]) ** 2)
        else:
            non_eval_chs.append({"channel": cname, "reason": str(d.get("reason", "unknown"))})
    all_ok = len(non_eval_chs) == 0 and len(eval_chs) == len(entries)
    z_sub = float(np.sqrt(sum(z2_vals))) if z2_vals else None
    return {
        "evaluable_all": all_ok,
        "Z": z_sub if all_ok else None,
        "Z_evaluable_subset_only": z_sub,
        "evaluable_channels": eval_chs,
        "non_evaluable_channels": non_eval_chs,
    }


def _mean_metric(entries: list[tuple[str, dict[str, Any]]], key: str) -> dict[str, Any]:
    vals = [float(d[key]) for _, d in entries if bool(d.get("evaluable")) and d.get(key) is not None]
    all_ok = len(vals) == len(entries) and len(entries) > 0
    return {
        "evaluable_all": all_ok,
        "mean": float(np.mean(vals)) if all_ok else None,
        "mean_evaluable_subset_only": float(np.mean(vals)) if vals else None,
    }


def _mean_nested(entries: list[tuple[str, dict[str, Any]]], parent_key: str, child_key: str) -> float | None:
    vals = [
        float(d[parent_key][child_key])
        for _, d in entries
        if bool(d.get("evaluable"))
        and isinstance(d.get(parent_key), dict)
        and d[parent_key].get(child_key) is not None
    ]
    return round(float(np.mean(vals)), 6) if vals else None


def _max_nested(entries: list[tuple[str, dict[str, Any]]], parent_key: str, child_key: str) -> float | None:
    vals = [
        float(d[parent_key][child_key])
        for _, d in entries
        if bool(d.get("evaluable"))
        and isinstance(d.get(parent_key), dict)
        and d[parent_key].get(child_key) is not None
    ]
    return round(float(np.max(vals)), 6) if vals else None


def merge_fold_oof(
    arm_dir: Path,
    *,
    n_events: int,
    ch_id: np.ndarray,
    fold: np.ndarray,
    n_folds: int = 5,
    allow_partial_folds: bool = False,
    require_converged: bool = True,
) -> dict[str, Any]:
    """Load latest complete per-fold preds.npz files, assert non-overlapping OOF coverage, and merge."""
    folds_present: list[int] = []
    fold_attempts_used: dict[str, str] = {}
    oof_logit = np.full(n_events, np.nan, dtype=np.float64)
    oof_score = np.full(n_events, np.nan, dtype=np.float32)
    oof_probs: np.ndarray | None = None
    write_count = np.zeros(n_events, dtype=np.int32)
    fold_summaries: dict[str, Any] = {}

    for f in range(n_folds):
        fdir = resolve_latest_complete_fold_dir(arm_dir, f, require_converged=require_converged)
        if fdir is None:
            continue
        preds_p = fdir / "preds.npz"
        sum_p = fdir / "summary.json"
        folds_present.append(f)
        fold_attempts_used[f"fold{f}"] = fdir.name
        if sum_p.is_file():
            fold_summaries[f"fold{f}"] = json.loads(sum_p.read_text())
        with np.load(preds_p, allow_pickle=False) as zp:
            te_idx = zp["te_idx"]
            te_logit = zp["te_logit"].astype(np.float64)
            te_score = zp["te_score"].astype(np.float32)
            te_probs = zp["te_probs"].astype(np.float32) if "te_probs" in zp.files else None

        if len(te_idx) > 0:
            if not np.all(fold[te_idx] == f):
                raise AssertionError(f"{arm_dir.name} fold{f}: te_idx contains rows from other folds")
            if np.any(~np.isfinite(te_logit)) or np.any(~np.isfinite(te_score)):
                raise ValueError(f"{arm_dir.name} fold{f}: non-finite test predictions")
            write_count[te_idx] += 1
            oof_logit[te_idx] = te_logit
            oof_score[te_idx] = te_score
            if te_probs is not None:
                if oof_probs is None:
                    oof_probs = np.full((n_events, te_probs.shape[1]), np.nan, dtype=np.float32)
                oof_probs[te_idx] = te_probs

    if not folds_present:
        raise FileNotFoundError(f"No fold predictions found under {arm_dir}")
    if not allow_partial_folds and len(folds_present) != n_folds:
        missing = [f for f in range(n_folds) if f not in folds_present]
        raise RuntimeError(f"{arm_dir.name}: missing folds {missing} (pass --allow-partial-folds to override)")

    if int(np.max(write_count)) > 1:
        raise AssertionError(f"{arm_dir.name}: duplicate OOF writes detected (max write_count={int(np.max(write_count))})")

    in_pool = (ch_id >= 0) & (ch_id <= 4)
    covered_mask = in_pool & np.isin(fold, folds_present)
    if not np.all(write_count[covered_mask] == 1):
        n_miss = int(np.sum(write_count[covered_mask] != 1))
        raise AssertionError(f"{arm_dir.name}: OOF coverage mismatch on {n_miss} rows in folds {folds_present}")
    if np.any(write_count[~covered_mask] != 0):
        raise AssertionError(f"{arm_dir.name}: unexpected OOF writes outside covered folds/pool")
    if np.any(~np.isfinite(oof_logit[covered_mask])):
        raise AssertionError(f"{arm_dir.name}: non-finite OOF logits in covered_mask")

    return {
        "folds_present": folds_present,
        "fold_attempts_used": fold_attempts_used,
        "is_complete_5fold": len(folds_present) == n_folds,
        "covered_mask": covered_mask,
        "oof_logit": oof_logit,
        "oof_score": oof_score,
        "oof_probs": oof_probs,
        "fold_summaries": fold_summaries,
    }


def _verify_prior_correction(arm_name: str, fold_summaries: dict[str, Any], arm_cfg: dict[str, Any] | None) -> bool:
    """Verify per_ch (and all) folds applied prior correction before pooling logits."""
    if not fold_summaries:
        # Synthetic unit test without summary.json: only allow when arm_cfg is None
        return arm_cfg is None
    for fk, fs in fold_summaries.items():
        if fs.get("family") == "blend":
            if not fs.get("prior_calibrated", False):
                raise RuntimeError(f"{arm_name} {fk}: blend missing prior_calibrated=True before pooling")
        else:
            subs = fs.get("subsets", {})
            if not subs:
                raise RuntimeError(f"{arm_name} {fk}: missing subsets in summary.json")
            for sn, sv in subs.items():
                if "prior_correction" not in sv:
                    raise RuntimeError(f"{arm_name} {fk} subset={sn}: missing prior_correction before pooling")
    return True


def evaluate_arm(
    arm_name: str,
    arm_dir: Path,
    arrays: dict[str, np.ndarray],
    *,
    n_srs_per_category: int,
    arm_cfg: dict[str, Any] | None = None,
    n_folds: int = 5,
    allow_partial_folds: bool = False,
    allow_nonconverged: bool = False,
    output_tag: str = "",
) -> dict[str, Any]:
    """Merge OOF predictions for one arm and evaluate identically via metrics_and_sr_v26."""
    if isinstance(n_srs_per_category, bool) or not isinstance(n_srs_per_category, int) or n_srs_per_category < 1:
        raise ValueError(f"n_srs_per_category must be an integer >= 1, got {n_srs_per_category!r}")
    k_sr = int(n_srs_per_category)

    fit_msd = arrays["fit_msd"]
    fit_mreg = arrays["fit_mreg"]
    fit_vsc = arrays["fit_vsc"]
    ch_id = arrays["ch_id"]
    fold = arrays["fold"]
    w = arrays["w"]
    w_base = arrays["w_base"]
    inv_keep_prob = arrays.get("inv_keep_prob")
    is_mc = arrays["is_mc"]
    is_sig = arrays["is_sig"]
    is_qcd = arrays["is_qcd"]
    gen_mult = arrays["gen_mult_bucket"]

    merged = merge_fold_oof(
        arm_dir,
        n_events=len(w),
        ch_id=ch_id,
        fold=fold,
        n_folds=n_folds,
        allow_partial_folds=allow_partial_folds,
        require_converged=not bool(allow_nonconverged),
    )
    prior_ok = _verify_prior_correction(arm_name, merged["fold_summaries"], arm_cfg)

    cov = merged["covered_mask"]
    sc_cov = merged["oof_logit"][cov]
    msd_cov = fit_msd[cov]
    mreg_cov = fit_mreg[cov]
    vsc_cov = fit_vsc[cov]
    ch_cov = ch_id[cov]
    w_cov = w[cov]
    wb_cov = w_base[cov]
    ikp_cov = inv_keep_prob[cov] if inv_keep_prob is not None else None
    mc_cov = is_mc[cov]
    sig_cov = is_sig[cov]
    qcd_cov = is_qcd[cov]
    gm_cov = gen_mult[cov]

    tag_clean = re.sub(r"[^A-Za-z0-9_-]", "", str(output_tag).strip())
    suffix = f"_{tag_clean}" if tag_clean and tag_clean != "final" else ""
    base_npz_name = ("oof_merged" if merged["is_complete_5fold"] else "oof_partial") + f"{suffix}.npz"
    out_npz = _non_overwriting_path(arm_dir / base_npz_name)
    save_kw: dict[str, Any] = {
        "oof_logit": merged["oof_logit"],
        "oof_score": merged["oof_score"],
        "covered_mask": cov,
        "folds_present": np.array(merged["folds_present"], dtype=np.int8),
    }
    if merged["oof_probs"] is not None:
        save_kw["oof_probs"] = merged["oof_probs"]
    np.savez(out_npz, **save_kw)

    mc_all = mc_cov == 1
    union_auc = roc_auc_and_tail(sig_cov[mc_all], sc_cov[mc_all], w_cov[mc_all])
    union_decor_msd = compute_qcd_decorrelation_metrics(sc_cov, msd_cov, vsc_cov, w_cov, mc_cov, qcd_cov)
    union_decor_mreg = compute_qcd_decorrelation_metrics(sc_cov, mreg_cov, vsc_cov, w_cov, mc_cov, qcd_cov)
    union_msd = eval_channel_or_union(
        sc_cov, msd_cov, vsc_cov, w_cov, mc_cov, sig_cov, qcd_cov, gm_cov,
        n_srs=k_sr, w_base=wb_cov, inv_keep_prob=ikp_cov, other_fit_m=mreg_cov,
        precomputed_decor=union_decor_msd,
    )
    union_mreg = eval_channel_or_union(
        sc_cov, mreg_cov, vsc_cov, w_cov, mc_cov, sig_cov, qcd_cov, gm_cov,
        n_srs=k_sr, w_base=wb_cov, inv_keep_prob=ikp_cov, other_fit_m=msd_cov,
        precomputed_decor=union_decor_mreg,
    )

    cats_msd: dict[str, Any] = {}
    cats_mreg: dict[str, Any] = {}
    cats_auc: dict[str, Any] = {}
    for cid, cname in CHANNELS_UNI.items():
        sel = ch_cov == cid
        ikp_s = ikp_cov[sel] if ikp_cov is not None else None
        aucc = roc_auc_and_tail(sig_cov[sel & mc_all], sc_cov[sel & mc_all], w_cov[sel & mc_all])
        cats_auc[cname] = aucc
        cats_msd[cname] = eval_channel_or_union(
            sc_cov[sel], msd_cov[sel], vsc_cov[sel], w_cov[sel], mc_cov[sel], sig_cov[sel], qcd_cov[sel], gm_cov[sel],
            n_srs=k_sr, w_base=wb_cov[sel], inv_keep_prob=ikp_s, other_fit_m=mreg_cov[sel],
        )
        cats_mreg[cname] = eval_channel_or_union(
            sc_cov[sel], mreg_cov[sel], vsc_cov[sel], w_cov[sel], mc_cov[sel], sig_cov[sel], qcd_cov[sel], gm_cov[sel],
            n_srs=k_sr, w_base=wb_cov[sel], inv_keep_prob=ikp_s, other_fit_m=msd_cov[sel],
        )

    all5_entries_msd = [(CHANNELS_UNI[c], cats_msd[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
    all4_entries_msd = [(CHANNELS_UNI[c], cats_msd[CHANNELS_UNI[c]]) for c in (0, 2, 3, 4)]
    all5_entries_mreg = [(CHANNELS_UNI[c], cats_mreg[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]
    all4_entries_mreg = [(CHANNELS_UNI[c], cats_mreg[CHANNELS_UNI[c]]) for c in (0, 2, 3, 4)]
    all5_auc_entries = [(CHANNELS_UNI[c], cats_auc[CHANNELS_UNI[c]]) for c in (0, 1, 2, 3, 4)]

    m_ah = ch_cov != 1
    ikp_ah = ikp_cov[m_ah] if ikp_cov is not None else None
    ah_decor_msd = compute_qcd_decorrelation_metrics(
        sc_cov[m_ah], msd_cov[m_ah], vsc_cov[m_ah], w_cov[m_ah], mc_cov[m_ah], qcd_cov[m_ah]
    )
    ah_decor_mreg = compute_qcd_decorrelation_metrics(
        sc_cov[m_ah], mreg_cov[m_ah], vsc_cov[m_ah], w_cov[m_ah], mc_cov[m_ah], qcd_cov[m_ah]
    )
    ev_2ch_msd = [
        (
            "all_had_union",
            eval_channel_or_union(
                sc_cov[m_ah], msd_cov[m_ah], vsc_cov[m_ah], w_cov[m_ah], mc_cov[m_ah], sig_cov[m_ah], qcd_cov[m_ah], gm_cov[m_ah],
                n_srs=k_sr, w_base=wb_cov[m_ah], inv_keep_prob=ikp_ah, other_fit_m=mreg_cov[m_ah],
                precomputed_decor=ah_decor_msd,
            ),
        ),
        ("had_met_guarded", cats_msd["had_met_guarded"]),
    ]
    ev_2ch_mreg = [
        (
            "all_had_union",
            eval_channel_or_union(
                sc_cov[m_ah], mreg_cov[m_ah], vsc_cov[m_ah], w_cov[m_ah], mc_cov[m_ah], sig_cov[m_ah], qcd_cov[m_ah], gm_cov[m_ah],
                n_srs=k_sr, w_base=wb_cov[m_ah], inv_keep_prob=ikp_ah, other_fit_m=msd_cov[m_ah],
                precomputed_decor=ah_decor_mreg,
            ),
        ),
        ("had_met_guarded", cats_mreg["had_met_guarded"]),
    ]

    z5_msd = _combine_z(all5_entries_msd)
    z4_msd = _combine_z(all4_entries_msd)
    z5_mreg = _combine_z(all5_entries_mreg)
    z4_mreg = _combine_z(all4_entries_mreg)
    z2_msd = _combine_z(ev_2ch_msd)
    z2_mreg = _combine_z(ev_2ch_mreg)
    m_auc = _mean_metric(all5_auc_entries, "auc")
    m_e4 = _mean_metric(all5_auc_entries, "eff_1e4")

    # Fold convergence & HPO rollup
    fold_conv: dict[str, Any] = {}
    all_folds_converged = True
    total_wall_s = 0.0
    max_rss_mb = 0.0
    for fk, fs in merged["fold_summaries"].items():
        conv = bool(fs.get("converged", False))
        if not conv:
            all_folds_converged = False
        total_wall_s += float(fs.get("elapsed_s", 0.0))
        max_rss_mb = max(max_rss_mb, float(fs.get("peak_rss_mb", 0.0)))
        fold_conv[fk] = {
            "attempt_dir": fs.get("attempt_dir", merged["fold_attempts_used"].get(fk)),
            "converged": conv,
            "elapsed_s": fs.get("elapsed_s"),
            "peak_rss_mb": fs.get("peak_rss_mb"),
            "subsets": {
                sn: {
                    k: sv.get(k)
                    for k in (
                        "chosen_trial", "chosen_hyperparams", "best_iter", "max_rounds",
                        "best_epoch", "max_epochs", "extended", "early_stopped",
                        "decor_stratum_activity", "chosen_mode", "chosen_alpha",
                        "prior_correction", "converged", "warnings",
                    )
                    if k in sv
                }
                for sn, sv in fs.get("subsets", {}).items()
            },
        }

    rep_path = _non_overwriting_path(arm_dir / f"aggregate_report{suffix}.json")
    report = {
        "arm": arm_name,
        "config": arm_cfg or {},
        "n_srs_per_category": k_sr,
        "folds_present": merged["folds_present"],
        "fold_attempts_used": merged["fold_attempts_used"],
        "is_complete_5fold": merged["is_complete_5fold"],
        "prior_correction_verified": prior_ok,
        "n_covered_events": int(np.sum(cov)),
        "all_folds_converged": all_folds_converged,
        "sum_fold_elapsed_s": round(total_wall_s, 3),
        "max_fold_peak_rss_mb": round(max_rss_mb, 2),
        "oof_path": str(out_npz),
        "report_path": str(rep_path),
        f"Z_5ch_K{k_sr}x5_msd": z5_msd["Z"],
        f"Z_5ch_K{k_sr}x5_msd_detail": z5_msd,
        f"Z_4ch_K{k_sr}x4_msd": z4_msd["Z"],
        f"Z_4ch_K{k_sr}x4_msd_detail": z4_msd,
        f"Z_5ch_K{k_sr}x5_mreg": z5_mreg["Z"],
        f"Z_5ch_K{k_sr}x5_mreg_detail": z5_mreg,
        f"Z_4ch_K{k_sr}x4_mreg": z4_mreg["Z"],
        f"Z_4ch_K{k_sr}x4_mreg_detail": z4_mreg,
        f"Z_2ch_K{k_sr}x2_msd": z2_msd["Z"],
        f"Z_2ch_K{k_sr}x2_msd_detail": z2_msd,
        f"Z_2ch_K{k_sr}x2_mreg": z2_mreg["Z"],
        f"Z_2ch_K{k_sr}x2_mreg_detail": z2_mreg,
        f"Z_1ch_K{k_sr}_msd": union_msd.get("Z_syst20_tot"),
        f"Z_1ch_K{k_sr}_mreg": union_mreg.get("Z_syst20_tot"),
        "mean_5ch_auc": m_auc["mean"],
        "mean_5ch_auc_detail": m_auc,
        "mean_5ch_eff_1e4": m_e4["mean"],
        "mean_5ch_eff_1e4_detail": m_e4,
        "union_auc": union_auc,
        "union_msd": union_msd,
        "union_mreg": union_mreg,
        "cats_auc": cats_auc,
        "cats_msd": cats_msd,
        "cats_mreg": cats_mreg,
        "two_ch_msd": dict(ev_2ch_msd),
        "two_ch_mreg": dict(ev_2ch_mreg),
        "per_ch_decor_msd": {
            "mean_qcd_disco_pass_win": _mean_nested(all5_entries_msd, "decorrelation", "qcd_disco_pass_win"),
            "mean_qcd_disco_fail_near": _mean_nested(all5_entries_msd, "decorrelation", "qcd_disco_fail_near"),
            "mean_qcd_jsd_5pct_pass_win": _mean_nested(all5_entries_msd, "decorrelation", "qcd_jsd_5pct_pass_win"),
            "mean_qcd_jsd_5pct_fail_near": _mean_nested(all5_entries_msd, "decorrelation", "qcd_jsd_5pct_fail_near"),
        },
        "per_ch_decor_mreg": {
            "mean_qcd_disco_pass_win": _mean_nested(all5_entries_mreg, "decorrelation", "qcd_disco_pass_win"),
            "mean_qcd_disco_fail_near": _mean_nested(all5_entries_mreg, "decorrelation", "qcd_disco_fail_near"),
            "mean_qcd_jsd_5pct_pass_win": _mean_nested(all5_entries_mreg, "decorrelation", "qcd_jsd_5pct_pass_win"),
            "mean_qcd_jsd_5pct_fail_near": _mean_nested(all5_entries_mreg, "decorrelation", "qcd_jsd_5pct_fail_near"),
        },
        "fold_convergence": fold_conv,
    }
    rep_path.write_text(json.dumps(report, indent=2))
    return report


def _primary_metric_for_arm(
    rep: dict[str, Any],
    arm_cfg: dict[str, Any],
    *,
    n_srs_per_category: int,
) -> tuple[str, float | None, str, float | None]:
    k_sr = int(n_srs_per_category)
    paradigm = str(arm_cfg.get("paradigm", ""))
    split = str(arm_cfg.get("split", ""))
    if paradigm == "A" or split == "per_ch":
        k_msd = f"Z_5ch_K{k_sr}x5_msd"
        k_mreg = f"Z_5ch_K{k_sr}x5_mreg"
        return k_msd, rep.get(k_msd), k_mreg, rep.get(k_mreg)
    if split == "2ch":
        k_msd = f"Z_2ch_K{k_sr}x2_msd"
        k_mreg = f"Z_2ch_K{k_sr}x2_mreg"
        return k_msd, rep.get(k_msd), k_mreg, rep.get(k_mreg)
    k_msd = f"Z_1ch_K{k_sr}_msd"
    k_mreg = f"Z_1ch_K{k_sr}_mreg"
    return k_msd, rep.get(k_msd), k_mreg, rep.get(k_mreg)


def _best_row(rows: list[dict[str, Any]], *, metric_key: str = "primary_metric") -> dict[str, Any] | None:
    cand = [r for r in rows if r.get(metric_key) is not None]
    if not cand:
        return None
    return max(cand, key=lambda r: (float(r[metric_key]), float(r.get("union_auc") or -1.0)))


def validate_phase2_arm(arm_name: str, arm_cfg: dict[str, Any]) -> None:
    """Enforce family/target/decorrelation/filter compatibility on a generated Phase-2 arm."""
    fam = str(arm_cfg.get("family", ""))
    if fam not in ("xgb", "lgb", "catboost", "plr", "epart", "blend"):
        raise ValueError(f"{arm_name}: unsupported family {fam!r}")
    if fam == "blend":
        if not arm_cfg.get("gbdt_arm") or not arm_cfg.get("nn_arm"):
            raise ValueError(f"{arm_name}: blend arm requires gbdt_arm and nn_arm")
        split = str(arm_cfg.get("split", ""))
        if split != "1ch" and "rank" in list(arm_cfg.get("blend_modes", [])):
            raise ValueError(f"{arm_name}: multi-subset blend split={split!r} cannot use 'rank' mode")
        return
    tmode = str(arm_cfg.get("target_mode", "binary"))
    dmode = str(arm_cfg.get("decor_mode", "none"))
    fmode = str(arm_cfg.get("filter_mode", "raw_sym"))
    lam = float(arm_cfg.get("lambda_decor", 0.0))
    if fam in ("lgb", "catboost") and tmode != "binary":
        raise ValueError(f"{arm_name}: {fam} supports binary target_mode only, got {tmode!r}")
    if fam in ("xgb", "lgb", "catboost"):
        if dmode != "none" or lam != 0.0:
            raise ValueError(f"{arm_name}: GBDT family {fam} cannot enable decorrelation ({dmode}, {lam})")
        if fmode != "raw_sym":
            raise ValueError(f"{arm_name}: GBDT family {fam} requires filter_mode='raw_sym', got {fmode!r}")
    if fam == "plr":
        if fmode != "raw_sym":
            raise ValueError(f"{arm_name}: PLR requires filter_mode='raw_sym', got {fmode!r}")
        if dmode not in ("none", "disco"):
            raise ValueError(f"{arm_name}: PLR supports decor_mode in ('none', 'disco'), got {dmode!r}")
    if fam == "epart" and dmode not in ("none", "disco", "strat_disco", "mode"):
        raise ValueError(f"{arm_name}: unsupported EventParT decor_mode {dmode!r}")
    if arm_cfg.get("mask_fit_cone_pairs") is False and fam != "epart":
        raise ValueError(f"{arm_name}: mask_fit_cone_pairs=False is allowed only for family='epart', got {fam!r}")
    if dmode != "none" and (fam not in ("plr", "epart") or lam <= 0.0):
        raise ValueError(f"{arm_name}: decor_mode={dmode!r} requires neural family and lambda_decor > 0 (got {fam}, {lam})")


def _decor_side_by_side_row(r: dict[str, Any], arm_cfg: dict[str, Any]) -> dict[str, Any]:
    dec = r.get("decor_native_msd") or {}
    if isinstance(dec, dict) and "mean_qcd_disco_pass_win" in dec:
        dp = dec.get("mean_qcd_disco_pass_win")
        df = dec.get("mean_qcd_disco_fail_near")
        jp = dec.get("mean_qcd_jsd_5pct_pass_win")
        jf = dec.get("mean_qcd_jsd_5pct_fail_near")
    else:
        dp = dec.get("qcd_disco_pass_win")
        df = dec.get("qcd_disco_fail_near")
        jp = dec.get("qcd_jsd_5pct_pass_win")
        jf = dec.get("qcd_jsd_5pct_fail_near")
    return {
        "arm": r["arm"],
        "family": arm_cfg.get("family"),
        "decor_mode": arm_cfg.get("decor_mode", "none"),
        "lambda_decor": arm_cfg.get("lambda_decor", 0.0),
        "primary_metric": r.get("primary_metric"),
        "union_auc": r.get("union_auc"),
        "qcd_disco_pass_win": dp,
        "qcd_disco_fail_near": df,
        "qcd_jsd_5pct_pass_win": jp,
        "qcd_jsd_5pct_fail_near": jf,
    }


def _select_winners_and_phase2(
    ranking_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any]]:
    supp_names = set((cfg.get("supplementary_arms") or {}).keys())
    ranking_rows = [
        r for r in ranking_rows
        if r.get("arm") not in supp_names and r.get("ablation_dim") != "supplementary_control"
    ]
    by_arm = {r["arm"]: r for r in ranking_rows}
    arms_cfg = cfg["arms"]

    # Per-dimension OFAT winners
    dim_winners: dict[str, Any] = {}
    for par in ("A", "B"):
        par_rows = [r for r in ranking_rows if r.get("paradigm") == par]
        ref_arm = next((r["arm"] for r in par_rows if (arms_cfg.get(r["arm"], {}).get("ablation_dim") == "reference")), None)
        dims = sorted({str(arms_cfg.get(r["arm"], {}).get("ablation_dim", "")) for r in par_rows} - {"", "reference"})
        dim_map: dict[str, Any] = {}
        for dim in dims:
            cands = [r for r in par_rows if arms_cfg.get(r["arm"], {}).get("ablation_dim") == dim]
            # Include reference/baseline arms in single-factor dimensions (NOT A decorrelation, which compares neural twins)
            if ref_arm and ref_arm in by_arm and dim in ("model", "loss", "target", "target_0lep_weight", "split", "tokens", "pooling_vs_arch"):
                if by_arm[ref_arm] not in cands:
                    cands.append(by_arm[ref_arm])
            if par == "B" and dim == "decorrelation":
                if ref_arm and ref_arm in by_arm and by_arm[ref_arm] not in cands:
                    cands.append(by_arm[ref_arm])
            if par == "A" and dim == "decorrelation":
                for neural_arm in ("a_plr_tailfp_nodecor", "a_epart_tailfp_nodecor", "a_plr_tailfp_disco", "a_epart_tailfp_disco"):
                    if neural_arm in by_arm and by_arm[neural_arm] not in cands:
                        cands.append(by_arm[neural_arm])
            if par == "B" and dim == "pooling_target":
                if "b_unified_xgb_tailfp" in by_arm and by_arm["b_unified_xgb_tailfp"] not in cands:
                    cands.append(by_arm["b_unified_xgb_tailfp"])
            if dim == "fit_mass":
                # Compare m_reg arms against their matching m_SD twins
                msd_twins = ("a_plr_tailfp_disco", "a_epart_tailfp_disco") if par == "A" else ("b_ref_1ch_raw_disco",)
                for twin in msd_twins:
                    if twin in by_arm and by_arm[twin] not in cands:
                        cands.append(by_arm[twin])
                best_r = _best_row(cands, metric_key="primary_metric_mreg")
                best_msd = _best_row(cands, metric_key="primary_metric")
                twin_pairs = (
                    [("plr", "a_plr_tailfp_disco_mreg", "a_plr_tailfp_disco"), ("epart", "a_epart_tailfp_disco_mreg", "a_epart_tailfp_disco")]
                    if par == "A"
                    else [("epart_1ch", "b_1ch_raw_disco_mreg", "b_ref_1ch_raw_disco")]
                )
                twin_comparisons: dict[str, Any] = {}
                for tname, mreg_a, msd_a in twin_pairs:
                    if mreg_a in by_arm and msd_a in by_arm:
                        zmreg = by_arm[mreg_a].get("primary_metric_mreg")
                        zmsd = by_arm[msd_a].get("primary_metric")
                        twin_comparisons[tname] = {
                            "mreg_arm": mreg_a,
                            "msd_twin_arm": msd_a,
                            "Z_mreg": zmreg,
                            "Z_msd_twin": zmsd,
                            "delta_Z_mreg_vs_msd_twin": (round(float(zmreg) - float(zmsd), 6) if (zmreg is not None and zmsd is not None) else None),
                        }
                dim_map[dim] = {
                    "winner_arm_mreg": best_r["arm"] if best_r else None,
                    "winner_Z_mreg": best_r["primary_metric_mreg"] if best_r else None,
                    "winner_arm_msd": best_msd["arm"] if best_msd else None,
                    "winner_Z_msd": best_msd["primary_metric"] if best_msd else None,
                    "twin_comparisons": twin_comparisons,
                    "candidates": [r["arm"] for r in cands],
                }
            elif dim == "decorrelation":
                # Decorrelation is NOT selected by MC significance (which always favours nodecor);
                # keep the best config per decorrelation class and defer choice to Stage-3 Data closure.
                by_class: dict[str, Any] = {}
                classes = ("none", "disco") if par == "A" else ("none", "disco", "strat_disco", "mode")
                for dcls in classes:
                    cls_rows = [r for r in cands if arms_cfg.get(r["arm"], {}).get("decor_mode", "none") == dcls]
                    best_c = _best_row(cls_rows, metric_key="primary_metric")
                    if best_c:
                        by_class[dcls] = best_c["arm"]
                sbs = [_decor_side_by_side_row(r, arms_cfg.get(r["arm"], {})) for r in cands]
                sbs.sort(key=lambda x: -(float(x["primary_metric"]) if x["primary_metric"] is not None else -1e9))
                dim_map[dim] = {
                    "winner_arm": None,
                    "selection_rule": "deferred_to_stage3_data_closure",
                    "best_by_decor_class": by_class,
                    "side_by_side_table": sbs,
                    "candidates": [r["arm"] for r in cands],
                }
            else:
                win = _best_row(cands, metric_key="primary_metric")
                dim_map[dim] = {
                    "winner_arm": win["arm"] if win else None,
                    "winner_primary_metric": win["primary_metric"] if win else None,
                    "candidates": [r["arm"] for r in cands],
                }
        dim_winners[par] = dim_map

    # #222 A2 categories and #230 A2 blend-parent selection (strictly m_SD-trained parents)
    a_rows = [r for r in ranking_rows if r.get("paradigm") == "A"]
    b_rows = [r for r in ranking_rows if r.get("paradigm") == "B"]
    a_msd_rows = [r for r in a_rows if arms_cfg.get(r["arm"], {}).get("mass_axis", "msd") == "msd"]
    b_msd_rows = [r for r in b_rows if arms_cfg.get(r["arm"], {}).get("mass_axis", "msd") == "msd"]

    a_gbdt = _best_row([r for r in a_msd_rows if arms_cfg.get(r["arm"], {}).get("family") in ("xgb", "lgb", "catboost")])
    a_nn_disco = _best_row([
        r for r in a_msd_rows
        if arms_cfg.get(r["arm"], {}).get("family") in ("plr", "epart")
        and arms_cfg.get(r["arm"], {}).get("decor_mode", "none") != "none"
    ])
    a_nn_nodecor = _best_row([
        r for r in a_msd_rows
        if arms_cfg.get(r["arm"], {}).get("family") in ("plr", "epart")
        and arms_cfg.get(r["arm"], {}).get("decor_mode", "none") == "none"
    ])
    a_nn = _best_row([r for r in a_msd_rows if arms_cfg.get(r["arm"], {}).get("family") in ("plr", "epart")])
    a_blend = _best_row([r for r in a_msd_rows if arms_cfg.get(r["arm"], {}).get("family") == "blend"])

    b_disco = _best_row([r for r in b_msd_rows if arms_cfg.get(r["arm"], {}).get("decor_mode") in ("disco", "strat_disco")])
    b_mode = _best_row([r for r in b_msd_rows if arms_cfg.get(r["arm"], {}).get("decor_mode") == "mode"])
    b_ugbdt = _best_row([r for r in b_msd_rows if arms_cfg.get(r["arm"], {}).get("family") == "xgb"])
    b_nn_msd = _best_row([
        r for r in b_msd_rows
        if arms_cfg.get(r["arm"], {}).get("family") in ("plr", "epart")
        and arms_cfg.get(r["arm"], {}).get("split") in ("1ch", "2ch")
    ])
    b_best_overall = _best_row([r for r in b_msd_rows if arms_cfg.get(r["arm"], {}).get("family") != "blend"])
    b_best_fam = arms_cfg.get(b_best_overall["arm"], {}).get("family", "epart") if b_best_overall else "epart"

    a_top3_cats = list(dict.fromkeys(
        x["arm"] for x in (a_gbdt, (a_nn_disco or a_nn), a_blend) if x is not None
    ))
    b_top3_cats = list(dict.fromkeys(
        x["arm"] for x in (b_disco, b_mode, b_ugbdt) if x is not None
    ))

    rec_blend: dict[str, Any] = {}
    if a_gbdt and a_nn:
        rec_blend["A"] = {"gbdt_arm": a_gbdt["arm"], "nn_arm": a_nn["arm"]}
    if b_ugbdt and b_nn_msd:
        rec_blend["B"] = {"gbdt_arm": b_ugbdt["arm"], "nn_arm": b_nn_msd["arm"]}

    # Build Phase-2 combined config (#222 A2 categories + #230 A2 Z-chosen other dims)
    p2_arms: dict[str, Any] = {}
    a_p2_names: list[str] = []
    if a_rows:
        da = dim_winners["A"]
        t_win = da.get("target", {}).get("winner_arm") or "a_ref_xgb_tailfp"
        l_win = da.get("loss", {}).get("winner_arm") or "a_ref_xgb_tailfp"
        g_win = da.get("target_0lep_weight", {}).get("winner_arm") or "a_ref_xgb_tailfp"
        t_cfg = arms_cfg.get(t_win, {})
        l_cfg = arms_cfg.get(l_win, {})
        g_cfg = arms_cfg.get(g_win, {})

        gbdt_src = a_gbdt["arm"] if a_gbdt else "a_ref_xgb_tailfp"
        gbdt_fam = arms_cfg.get(gbdt_src, {}).get("family", "xgb")
        gbdt_tgt = t_cfg.get("target_mode", "binary") if gbdt_fam == "xgb" else "binary"
        p2_arms["a_phase2_gbdt"] = {
            "paradigm": "A",
            "ablation_dim": "phase2_combined",
            "family": gbdt_fam,
            "split": "per_ch",
            "filter_mode": "raw_sym",
            "target_mode": gbdt_tgt,
            "loss_mode": l_cfg.get("loss_mode", "tail_fp"),
            "decor_mode": "none",
            "lambda_decor": 0.0,
            "mass_axis": "msd",
            "gen0lep_downweight": g_cfg.get("gen0lep_downweight", 1.0),
        }

        nn_d_src = (a_nn_disco or a_nn)["arm"] if (a_nn_disco or a_nn) else "a_epart_tailfp_disco"
        nn_d_cfg = arms_cfg.get(nn_d_src, {})
        p2_arms["a_phase2_nn_disco"] = {
            "paradigm": "A",
            "ablation_dim": "phase2_combined",
            "family": nn_d_cfg.get("family", "epart"),
            "split": "per_ch",
            "filter_mode": "raw_sym",
            "target_mode": t_cfg.get("target_mode", "binary"),
            "loss_mode": l_cfg.get("loss_mode", "tail_fp"),
            "decor_mode": "disco",
            "lambda_decor": float(nn_d_cfg.get("lambda_decor", 0.5)) or 0.5,
            "mass_axis": "msd",
            "gen0lep_downweight": g_cfg.get("gen0lep_downweight", 1.0),
        }

        nn_nd_src = (a_nn_nodecor or a_nn)["arm"] if (a_nn_nodecor or a_nn) else "a_epart_tailfp_nodecor"
        nn_nd_cfg = arms_cfg.get(nn_nd_src, {})
        p2_arms["a_phase2_nn_nodecor"] = {
            "paradigm": "A",
            "ablation_dim": "phase2_combined",
            "family": nn_nd_cfg.get("family", "epart"),
            "split": "per_ch",
            "filter_mode": "raw_sym",
            "target_mode": t_cfg.get("target_mode", "binary"),
            "loss_mode": l_cfg.get("loss_mode", "tail_fp"),
            "decor_mode": "none",
            "lambda_decor": 0.0,
            "mass_axis": "msd",
            "gen0lep_downweight": g_cfg.get("gen0lep_downweight", 1.0),
        }

        p2_arms["a_phase2_blend"] = {
            "paradigm": "A",
            "ablation_dim": "phase2_combined",
            "family": "blend",
            "split": "per_ch",
            "gbdt_arm": "a_phase2_gbdt",
            "nn_arm": "a_phase2_nn_disco",
            "blend_modes": ["logit"],
        }
        a_p2_names = ["a_phase2_gbdt", "a_phase2_nn_disco", "a_phase2_nn_nodecor", "a_phase2_blend"]

    b_p2_names: list[str] = []
    if b_rows:
        db = dim_winners["B"]
        s_win = db.get("split", {}).get("winner_arm") or "b_ref_1ch_raw_disco"
        tok_win = db.get("tokens", {}).get("winner_arm") or "b_ref_1ch_raw_disco"
        tgt_win = db.get("target", {}).get("winner_arm") or "b_ref_1ch_raw_disco"
        ptgt_win = db.get("pooling_target", {}).get("winner_arm") or "b_unified_xgb_tailfp"
        s_cfg = arms_cfg.get(s_win, {})
        tok_cfg = arms_cfg.get(tok_win, {})
        tgt_cfg = arms_cfg.get(tgt_win, {})
        ptgt_cfg = arms_cfg.get(ptgt_win, {})

        b_disco_src = b_disco["arm"] if b_disco else "b_ref_1ch_raw_disco"
        b_disco_cfg = arms_cfg.get(b_disco_src, {})
        b_split = s_cfg.get("split", "1ch")
        p2_arms["b_phase2_disco"] = {
            "paradigm": "B",
            "ablation_dim": "phase2_combined",
            "family": "epart",
            "split": b_split,
            "filter_mode": tok_cfg.get("filter_mode", "raw_sym"),
            "target_mode": tgt_cfg.get("target_mode", "binary"),
            "loss_mode": "tail_fp",
            "decor_mode": b_disco_cfg.get("decor_mode", "disco"),
            "lambda_decor": float(b_disco_cfg.get("lambda_decor", 0.5)) or 0.5,
            "mass_axis": "msd",
        }
        p2_arms["b_phase2_mode"] = {
            "paradigm": "B",
            "ablation_dim": "phase2_combined",
            "family": "epart",
            "split": b_split,
            "filter_mode": tok_cfg.get("filter_mode", "raw_sym"),
            "target_mode": tgt_cfg.get("target_mode", "binary"),
            "loss_mode": "tail_fp",
            "decor_mode": "mode",
            "lambda_decor": float(arms_cfg.get("b_1ch_raw_mode", {}).get("lambda_decor", 1.0)),
            "mass_axis": "msd",
        }
        p2_arms["b_phase2_unified_gbdt"] = {
            "paradigm": "B",
            "ablation_dim": "phase2_combined",
            "family": "xgb",
            "split": "1ch",
            "filter_mode": "raw_sym",
            "target_mode": ptgt_cfg.get("target_mode", "binary"),
            "loss_mode": "tail_fp",
            "decor_mode": "none",
            "lambda_decor": 0.0,
            "mass_axis": "msd",
        }
        p2_arms["b_phase2_blend"] = {
            "paradigm": "B",
            "ablation_dim": "phase2_combined",
            "family": "blend",
            "split": b_split,
            "gbdt_arm": "b_phase2_unified_gbdt",
            "nn_arm": "b_phase2_disco",
            "blend_modes": ["logit", "rank"] if b_split == "1ch" else ["logit"],
        }
        b_p2_names = ["b_phase2_disco", "b_phase2_mode", "b_phase2_unified_gbdt", "b_phase2_blend"]

    for aname, acfg in p2_arms.items():
        validate_phase2_arm(aname, acfg)

    categories_222 = {
        "A": {
            "best_gbdt": a_gbdt["arm"] if a_gbdt else None,
            "best_per_ch_neural_disco": a_nn_disco["arm"] if a_nn_disco else None,
            "best_per_ch_neural_nodecor": a_nn_nodecor["arm"] if a_nn_nodecor else None,
            "best_per_ch_neural": a_nn["arm"] if a_nn else None,
            "blend": a_blend["arm"] if a_blend else None,
            "a_decor_side_by_side": dim_winners.get("A", {}).get("decorrelation", {}).get("side_by_side_table", []),
            "top3": a_top3_cats,
            "top3_by_Z": [r["arm"] for r in a_msd_rows[:3]],
            "phase2_arms": a_p2_names,
        },
        "B": {
            "best_disco_type": b_disco["arm"] if b_disco else None,
            "best_mode": b_mode["arm"] if b_mode else None,
            "best_unified_gbdt": b_ugbdt["arm"] if b_ugbdt else None,
            "best_overall_arm": b_best_overall["arm"] if b_best_overall else None,
            "best_overall_family": b_best_fam,
            "b_primary_phase2_arm": ("b_phase2_unified_gbdt" if b_best_fam == "xgb" else "b_phase2_disco") if b_rows else None,
            "top3": b_top3_cats,
            "top3_by_Z": [r["arm"] for r in b_msd_rows[:3]],
            "phase2_arms": b_p2_names,
        },
    }

    phase2_cfg = {
        "defaults": cfg.get("defaults", {}),
        "hpo_spaces": cfg.get("hpo_spaces", {}),
        "arms": p2_arms,
    }
    return dim_winners, categories_222, rec_blend, phase2_cfg


def _extract_native_decor_and_purity(
    rep: dict[str, Any],
    arm_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], float | None, float | None]:
    """Extract native-split decorrelation dicts and SR-weighted GEN 0-lep purities for an arm report."""
    split_m = str(arm_cfg.get("split", "1ch"))
    if split_m == "per_ch":
        dec_msd = rep["per_ch_decor_msd"]
        dec_mreg = rep["per_ch_decor_mreg"]
        pur_msd = _weighted_sr_purity(list(rep["cats_msd"].items()))
        pur_mreg = _weighted_sr_purity(list(rep["cats_mreg"].items()))
    elif split_m == "2ch":
        dec_msd = {
            "mean_qcd_disco_pass_win": _mean_nested(list(rep["two_ch_msd"].items()), "decorrelation", "qcd_disco_pass_win"),
            "mean_qcd_disco_fail_near": _mean_nested(list(rep["two_ch_msd"].items()), "decorrelation", "qcd_disco_fail_near"),
            "mean_qcd_jsd_5pct_pass_win": _mean_nested(list(rep["two_ch_msd"].items()), "decorrelation", "qcd_jsd_5pct_pass_win"),
            "mean_qcd_jsd_1pct_pass_win": _mean_nested(list(rep["two_ch_msd"].items()), "decorrelation", "qcd_jsd_1pct_pass_win"),
            "mean_qcd_jsd_5pct_fail_near": _mean_nested(list(rep["two_ch_msd"].items()), "decorrelation", "qcd_jsd_5pct_fail_near"),
            "mean_qcd_jsd_1pct_fail_near": _mean_nested(list(rep["two_ch_msd"].items()), "decorrelation", "qcd_jsd_1pct_fail_near"),
        }
        dec_mreg = {
            "mean_qcd_disco_pass_win": _mean_nested(list(rep["two_ch_mreg"].items()), "decorrelation", "qcd_disco_pass_win"),
            "mean_qcd_disco_fail_near": _mean_nested(list(rep["two_ch_mreg"].items()), "decorrelation", "qcd_disco_fail_near"),
            "mean_qcd_jsd_5pct_pass_win": _mean_nested(list(rep["two_ch_mreg"].items()), "decorrelation", "qcd_jsd_5pct_pass_win"),
            "mean_qcd_jsd_1pct_pass_win": _mean_nested(list(rep["two_ch_mreg"].items()), "decorrelation", "qcd_jsd_1pct_pass_win"),
            "mean_qcd_jsd_5pct_fail_near": _mean_nested(list(rep["two_ch_mreg"].items()), "decorrelation", "qcd_jsd_5pct_fail_near"),
            "mean_qcd_jsd_1pct_fail_near": _mean_nested(list(rep["two_ch_mreg"].items()), "decorrelation", "qcd_jsd_1pct_fail_near"),
        }
        pur_msd = _weighted_sr_purity(list(rep["two_ch_msd"].items()))
        pur_mreg = _weighted_sr_purity(list(rep["two_ch_mreg"].items()))
    else:
        u_msd = rep["union_msd"]
        u_mreg = rep["union_mreg"]
        dec_msd = u_msd.get("decorrelation", {})
        dec_mreg = u_mreg.get("decorrelation", {})
        pur_msd = u_msd.get("gen_0lep_purity_mean")
        pur_mreg = u_mreg.get("gen_0lep_purity_mean")
    return dec_msd, dec_mreg, pur_msd, pur_mreg


def _extract_control_summary(
    arm_name: str,
    rep: dict[str, Any],
    arm_cfg: dict[str, Any],
    *,
    n_srs_per_category: int,
) -> dict[str, Any]:
    """Summarize significance, ROC, decorrelation, and GEN purity for a supplementary control or its reference."""
    p_name, p_val, p_mreg_name, p_mreg_val = _primary_metric_for_arm(
        rep, arm_cfg, n_srs_per_category=n_srs_per_category
    )
    dec_msd, dec_mreg, pur_msd, pur_mreg = _extract_native_decor_and_purity(rep, arm_cfg)
    decor_keys = (
        "qcd_disco_pass_win",
        "qcd_disco_fail_near",
        "qcd_jsd_5pct_pass_win",
        "qcd_jsd_1pct_pass_win",
        "qcd_jsd_5pct_fail_near",
        "qcd_jsd_1pct_fail_near",
    )

    def _norm_dec(d: dict[str, Any]) -> dict[str, float | None]:
        out_d: dict[str, float | None] = {}
        for dk in decor_keys:
            val = d.get(dk, d.get(f"mean_{dk}"))
            out_d[dk] = float(val) if val is not None else None
        return out_d

    u_auc = rep.get("union_auc", {})
    return {
        "arm": arm_name,
        "folds_present": rep.get("folds_present", []),
        "is_complete_5fold": bool(rep.get("is_complete_5fold", False)),
        "all_folds_converged": bool(rep.get("all_folds_converged", False)),
        "mask_fit_cone_pairs": arm_cfg.get("mask_fit_cone_pairs", True),
        "primary_metric_name": p_name,
        "primary_metric_msd": float(p_val) if p_val is not None else None,
        "primary_metric_mreg_name": p_mreg_name,
        "primary_metric_mreg": float(p_mreg_val) if p_mreg_val is not None else None,
        "union_auc": float(u_auc["auc"]) if u_auc.get("auc") is not None else None,
        "union_eff_1e3": float(u_auc["eff_1e3"]) if u_auc.get("eff_1e3") is not None else None,
        "union_eff_1e4": float(u_auc["eff_1e4"]) if u_auc.get("eff_1e4") is not None else None,
        "decorrelation_msd": _norm_dec(dec_msd),
        "decorrelation_mreg": _norm_dec(dec_mreg),
        "gen_0lep_purity_msd": float(pur_msd) if pur_msd is not None else None,
        "gen_0lep_purity_mreg": float(pur_mreg) if pur_mreg is not None else None,
    }


def _diff_optional(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 6)


def build_supplementary_controls(
    supp_cfg: dict[str, Any],
    supp_reports: dict[str, Any],
    supp_status: dict[str, dict[str, Any]],
    reg_reports: dict[str, Any],
    reg_cfg: dict[str, Any],
    *,
    n_srs_per_category: int,
) -> dict[str, Any]:
    """Build the isolated `supplementary_controls` comparison block (control vs `control_of` reference)."""
    out: dict[str, Any] = {}
    for ctrl_name, ccfg in supp_cfg.items():
        ref_name = ccfg.get("control_of")
        st = supp_status.get(ctrl_name, {"status": "missing", "folds_present": []})
        ctrl_rep = supp_reports.get(ctrl_name)
        ref_rep = reg_reports.get(ref_name) if ref_name else None
        ctrl_sum = (
            _extract_control_summary(ctrl_name, ctrl_rep, ccfg, n_srs_per_category=n_srs_per_category)
            if ctrl_rep is not None
            else None
        )
        ref_sum = (
            _extract_control_summary(
                str(ref_name), ref_rep, reg_cfg.get(str(ref_name), {}), n_srs_per_category=n_srs_per_category
            )
            if ref_rep is not None and ref_name
            else None
        )
        diff_block: dict[str, Any] | None = None
        if ctrl_sum is not None and ref_sum is not None:
            diff_block = {
                "primary_metric_msd": _diff_optional(ctrl_sum["primary_metric_msd"], ref_sum["primary_metric_msd"]),
                "primary_metric_mreg": _diff_optional(ctrl_sum["primary_metric_mreg"], ref_sum["primary_metric_mreg"]),
                "union_auc": _diff_optional(ctrl_sum["union_auc"], ref_sum["union_auc"]),
                "union_eff_1e3": _diff_optional(ctrl_sum["union_eff_1e3"], ref_sum["union_eff_1e3"]),
                "union_eff_1e4": _diff_optional(ctrl_sum["union_eff_1e4"], ref_sum["union_eff_1e4"]),
                "decorrelation_msd": {
                    k: _diff_optional(ctrl_sum["decorrelation_msd"].get(k), ref_sum["decorrelation_msd"].get(k))
                    for k in ctrl_sum["decorrelation_msd"]
                },
                "decorrelation_mreg": {
                    k: _diff_optional(ctrl_sum["decorrelation_mreg"].get(k), ref_sum["decorrelation_mreg"].get(k))
                    for k in ctrl_sum["decorrelation_mreg"]
                },
                "gen_0lep_purity_msd": _diff_optional(ctrl_sum["gen_0lep_purity_msd"], ref_sum["gen_0lep_purity_msd"]),
                "gen_0lep_purity_mreg": _diff_optional(ctrl_sum["gen_0lep_purity_mreg"], ref_sum["gen_0lep_purity_mreg"]),
            }
        out[ctrl_name] = {
            "control_of": ref_name,
            "ablation_dim": ccfg.get("ablation_dim"),
            "status": st["status"],
            "folds_present": st["folds_present"],
            "control": ctrl_sum,
            "reference": ref_sum,
            "diff_control_minus_reference": diff_block,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "arrays_v2" / "ml_dataset_v26.npz")
    ap.add_argument("--stage2-root", type=Path, default=DATA_DIR / "stage2")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--arms", type=str, default=None, help="Comma-separated arms (default: explicit list from stage2_arms.yaml)")
    ap.add_argument("--allow-partial-folds", action="store_true")
    ap.add_argument("--allow-nonconverged", action="store_true", help="Allow aggregating non-converged folds (smoke)")
    ap.add_argument("--tag", type=str, default="", help="Output namespace tag (e.g., 'phase1' or 'final') to avoid overwrites")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--phase2-config-out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = load_stage2_config(args.config)
    n_folds = int(cfg.get("defaults", {}).get("n_folds", 5))
    k_sr = get_n_srs_per_category(cfg)
    supp_cfg = cfg.get("supplementary_arms") or {}
    supp_names = set(supp_cfg.keys())

    eff_tag = args.tag.strip()
    if not eff_tag:
        if args.out_json is not None and args.out_json.name.startswith("phase1"):
            eff_tag = "phase1"
        else:
            eff_tag = "final"
    tag_clean = re.sub(r"[^A-Za-z0-9_-]", "", eff_tag)
    p2_suffix = f"_{tag_clean}" if tag_clean and tag_clean != "final" else ""

    if args.arms:
        raw_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        expected_arms = [a for a in raw_arms if a not in supp_names]
    else:
        expected_arms = list(cfg["arms"].keys())
    if not expected_arms:
        raise RuntimeError("Empty expected arm list")

    req_conv = not bool(args.allow_nonconverged)
    present_arms: list[str] = []
    missing_arms: list[str] = []
    incomplete_arms: list[dict[str, Any]] = []
    for arm_name in expected_arms:
        adir = args.stage2_root / arm_name
        found_folds = [
            f for f in range(n_folds)
            if resolve_latest_complete_fold_dir(adir, f, require_converged=req_conv) is not None
        ]
        if not found_folds:
            missing_arms.append(arm_name)
        else:
            present_arms.append(arm_name)
            if len(found_folds) < n_folds:
                incomplete_arms.append({"arm": arm_name, "folds_present": found_folds})

    if not args.allow_partial_folds and (missing_arms or incomplete_arms):
        raise RuntimeError(
            f"Stage-2 aggregation incomplete: missing_arms={missing_arms}, incomplete_arms={incomplete_arms} "
            "(pass --allow-partial-folds to aggregate partial results)"
        )
    if not present_arms:
        raise RuntimeError(f"No arms with fold predictions found under {args.stage2_root}")

    supp_to_eval: list[str] = []
    incomplete_supp: list[dict[str, Any]] = []
    supp_status: dict[str, dict[str, Any]] = {}
    for arm_name in supp_cfg:
        adir = args.stage2_root / arm_name
        found_folds = [
            f for f in range(n_folds)
            if resolve_latest_complete_fold_dir(adir, f, require_converged=req_conv) is not None
        ]
        is_full = len(found_folds) == n_folds
        can_eval = is_full or (bool(args.allow_partial_folds) and len(found_folds) > 0)
        if not found_folds:
            st = "missing"
        elif is_full:
            st = "complete"
        else:
            st = "partial_evaluated" if can_eval else "incomplete"
        supp_status[arm_name] = {"status": st, "folds_present": found_folds}
        if can_eval:
            supp_to_eval.append(arm_name)
        if not is_full:
            incomplete_supp.append({"arm": arm_name, "folds_present": found_folds, "status": st})

    with np.load(args.npz, allow_pickle=False) as d:
        keys = [
            "fit_msd", "fit_mreg", "fit_vsc", "ch_id", "fold",
            "w", "w_base", "is_mc", "is_sig", "is_qcd", "gen_mult_bucket",
        ]
        arrays = {k: d[k] for k in keys}
        if "inv_keep_prob" in d.files:
            arrays["inv_keep_prob"] = d["inv_keep_prob"]

    assert_arrays_blinded(
        arrays["is_mc"], arrays["fit_vsc"], arrays["fit_msd"], arrays["fit_mreg"], context="stage2_aggregate"
    )

    arm_reports: dict[str, Any] = {}
    ranking_rows: list[dict[str, Any]] = []
    for arm_name in present_arms:
        arm_cfg = cfg["arms"].get(arm_name, {})
        rep = evaluate_arm(
            arm_name,
            args.stage2_root / arm_name,
            arrays,
            n_srs_per_category=k_sr,
            arm_cfg=arm_cfg,
            n_folds=n_folds,
            allow_partial_folds=args.allow_partial_folds,
            allow_nonconverged=args.allow_nonconverged,
            output_tag=eff_tag,
        )
        arm_reports[arm_name] = rep
        u_msd = rep["union_msd"]
        u_mreg = rep["union_mreg"]
        p_name, p_val, p_mreg_name, p_mreg_val = _primary_metric_for_arm(
            rep, arm_cfg, n_srs_per_category=k_sr
        )
        split_m = str(arm_cfg.get("split", "1ch"))
        dec_msd, dec_mreg, pur_mean, _ = _extract_native_decor_and_purity(rep, arm_cfg)

        ranking_rows.append(
            {
                "arm": arm_name,
                "paradigm": arm_cfg.get("paradigm"),
                "ablation_dim": arm_cfg.get("ablation_dim"),
                "split": split_m,
                "primary_metric_name": p_name,
                "primary_metric": p_val,
                "primary_metric_mreg_name": p_mreg_name,
                "primary_metric_mreg": p_mreg_val,
                "folds_present": rep["folds_present"],
                "fold_attempts_used": rep["fold_attempts_used"],
                "all_folds_converged": rep["all_folds_converged"],
                "union_auc": rep["union_auc"].get("auc"),
                "union_eff_1e4": rep["union_auc"].get("eff_1e4"),
                "union_eff_1e3": rep["union_auc"].get("eff_1e3"),
                "mean_5ch_auc": rep["mean_5ch_auc"],
                "mean_5ch_eff_1e4": rep["mean_5ch_eff_1e4"],
                f"Z_5ch_K{k_sr}x5_msd": rep[f"Z_5ch_K{k_sr}x5_msd"],
                f"Z_5ch_K{k_sr}x5_mreg": rep[f"Z_5ch_K{k_sr}x5_mreg"],
                f"Z_2ch_K{k_sr}x2_msd": rep[f"Z_2ch_K{k_sr}x2_msd"],
                f"Z_2ch_K{k_sr}x2_mreg": rep[f"Z_2ch_K{k_sr}x2_mreg"],
                f"Z_1ch_K{k_sr}_msd": u_msd.get("Z_syst20_tot"),
                f"Z_1ch_K{k_sr}_mreg": u_mreg.get("Z_syst20_tot"),
                "gen_0lep_purity_mean": pur_mean,
                f"gen_0lep_purity_1ch_K{k_sr}": u_msd.get("gen_0lep_purity_mean"),
                "decor_native_msd": dec_msd,
                "decor_native_mreg": dec_mreg,
                "decor_union_msd": u_msd.get("decorrelation"),
                "decor_union_mreg": u_mreg.get("decorrelation"),
                "Z_5ch_non_evaluable": [x["channel"] for x in rep[f"Z_5ch_K{k_sr}x5_msd_detail"]["non_evaluable_channels"]],
                "data_tf_diagnostic": {
                    "diagnostic_only": True,
                    f"union_K{k_sr}_msd_max_data_tf_ratio": u_msd.get("diagnostics", {}).get("max_data_tf_ratio"),
                    f"union_K{k_sr}_mreg_max_data_tf_ratio": u_mreg.get("diagnostics", {}).get("max_data_tf_ratio"),
                },
                "sum_fold_elapsed_s": rep["sum_fold_elapsed_s"],
                "max_fold_peak_rss_mb": rep["max_fold_peak_rss_mb"],
            }
        )

    supp_reports: dict[str, Any] = {}
    for arm_name in supp_to_eval:
        scfg = supp_cfg[arm_name]
        supp_reports[arm_name] = evaluate_arm(
            arm_name,
            args.stage2_root / arm_name,
            arrays,
            n_srs_per_category=k_sr,
            arm_cfg=scfg,
            n_folds=n_folds,
            allow_partial_folds=args.allow_partial_folds,
            allow_nonconverged=args.allow_nonconverged,
            output_tag=eff_tag,
        )

    supp_controls = build_supplementary_controls(
        supp_cfg,
        supp_reports,
        supp_status,
        arm_reports,
        cfg["arms"],
        n_srs_per_category=k_sr,
    )

    # Sort descending by primary_metric within each paradigm (A first, then B)
    ranking_rows.sort(
        key=lambda r: (
            0 if r.get("paradigm") == "A" else (1 if r.get("paradigm") == "B" else 2),
            -(float(r["primary_metric"]) if r.get("primary_metric") is not None else -1e9),
            -(float(r["union_auc"]) if r.get("union_auc") is not None else -1e9),
            str(r["arm"]),
        )
    )

    dim_winners, categories_222, rec_blend, phase2_cfg = _select_winners_and_phase2(ranking_rows, cfg)
    p2_base = (
        args.phase2_config_out
        if args.phase2_config_out is not None
        else (args.stage2_root / f"stage2_phase2_winners{p2_suffix}.yaml")
    )
    p2_path = _non_overwriting_path(p2_base)
    p2_path.write_text(yaml.safe_dump(phase2_cfg, sort_keys=False))

    out_json_base = (
        args.out_json
        if args.out_json is not None
        else (args.stage2_root / ("phase1_summary.json" if eff_tag == "phase1" else "stage2_summary.json"))
    )
    out_json = _non_overwriting_path(out_json_base)
    summary = {
        "npz": str(args.npz),
        "stage2_root": str(args.stage2_root),
        "tag": eff_tag,
        "n_srs_per_category": k_sr,
        "allow_partial_folds": bool(args.allow_partial_folds),
        "allow_nonconverged": bool(args.allow_nonconverged),
        "expected_arms": expected_arms,
        "missing_arms": missing_arms,
        "incomplete_arms": incomplete_arms,
        "incomplete_supplementary_arms": incomplete_supp,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": get_peak_rss_mb(),
        "ranking": ranking_rows,
        "per_dimension_winners": dim_winners,
        "categories_222_a2": categories_222,
        "recommended_blend_parents": rec_blend,
        "phase2_config_path": str(p2_path),
        "supplementary_controls": supp_controls,
        "arms": arm_reports,
        "supplementary_arms": supp_reports,
    }
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"=== DONE stage2_aggregate ({len(present_arms)}/{len(expected_arms)} arms, k_sr={k_sr}, tag={eff_tag}, {summary['elapsed_s']}s) -> {out_json} ===", flush=True)
    for row in ranking_rows:
        z1_key = f"Z_1ch_K{k_sr}_msd"
        print(
            f"  [{row['paradigm']}] {row['arm']:26s} {row['primary_metric_name']}={row['primary_metric']} "
            f"mreg={row['primary_metric_mreg']} AUC={row['union_auc']} Z_1ch_K{k_sr}={row[z1_key]} "
            f"conv={row['all_folds_converged']} folds={row['folds_present']}",
            flush=True,
        )
    for cname, cinfo in supp_controls.items():
        ctrl_s = cinfo.get("control") or {}
        diff_s = cinfo.get("diff_control_minus_reference") or {}
        print(
            f"  [SUPP-CTRL] {cname} vs {cinfo.get('control_of')} status={cinfo.get('status')} "
            f"folds={cinfo.get('folds_present')} primary_msd={ctrl_s.get('primary_metric_msd')} "
            f"diff_msd={diff_s.get('primary_metric_msd')} diff_auc={diff_s.get('union_auc')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
