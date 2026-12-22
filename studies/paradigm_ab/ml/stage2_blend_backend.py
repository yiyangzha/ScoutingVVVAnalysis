"""Stage-2 (vvv_py) strictly fold-isolated GBDT+NN blend backend."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from metrics_and_sr_v26 import roc_auc_and_tail
from stage2_common import (
    _summary_is_converged,
    allocate_fold_output_dir,
    assert_arrays_blinded,
    get_peak_rss_mb,
    get_subset_specs,
    resolve_latest_complete_fold_dir,
)


def _weighted_rank_cdf_apply(
    ref: np.ndarray,
    ref_w: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Map target values monotonically into (0, 1) using weighted empirical mid-rank CDF of ref.

    Uses exact mid-rank (w_lt + 0.5 * w_eq) / W without fixed 1e-6 tail clipping, so high-purity
    tail events up to the most signal-like reference rank stay strictly ordered.
    """
    if len(ref) == 0:
        raise ValueError("Empty reference array in _weighted_rank_cdf_apply")
    rw = np.maximum(np.asarray(ref_w, dtype=np.float64), 0.0)
    tot_w = float(np.sum(rw))
    if tot_w <= 0.0:
        raise ValueError("Non-positive reference weight sum in _weighted_rank_cdf_apply")

    order = np.argsort(ref, kind="mergesort")
    s_ref = np.asarray(ref, dtype=np.float64)[order]
    s_w = rw[order]
    cw = np.cumsum(s_w)

    idx_lo = np.searchsorted(s_ref, target, side="left")
    idx_hi = np.searchsorted(s_ref, target, side="right")
    w_lt = np.where(idx_lo > 0, cw[np.maximum(idx_lo - 1, 0)], 0.0)
    w_le = np.where(idx_hi > 0, cw[np.maximum(idx_hi - 1, 0)], 0.0)
    mid = 0.5 * (w_lt + w_le) / tot_w

    eps_lo = max(0.25 * float(s_w[0]) / tot_w, 1e-15)
    eps_hi = max(0.25 * float(s_w[-1]) / tot_w, 1e-15)
    return np.clip(mid, eps_lo, 1.0 - eps_hi).astype(np.float64)


def _check_parent_prior_calibration(fold_dir: Path) -> dict[str, Any]:
    """Verify parent fold summary records valid prior calibration offsets and convergence."""
    sum_p = fold_dir / "summary.json"
    if not sum_p.is_file():
        return {"calibrated": False, "converged": False, "family": None, "split": None, "reason": "missing_summary"}
    js = json.loads(sum_p.read_text())
    fam = js.get("family")
    split = js.get("split")
    conv = _summary_is_converged(js)
    if fam == "blend":
        cal = bool(js.get("prior_calibrated", False))
        return {
            "calibrated": cal,
            "converged": conv,
            "family": fam,
            "split": split,
            "reason": "ok" if cal else "parent_blend_prior_uncalibrated",
        }
    subs = js.get("subsets")
    if not isinstance(subs, dict) or not subs:
        return {"calibrated": False, "converged": conv, "family": fam, "split": split, "reason": "missing_subsets"}
    tmode = js.get("target_mode", "binary")
    for sn, sv in subs.items():
        if not isinstance(sv, dict) or not isinstance(sv.get("prior_correction"), dict):
            return {"calibrated": False, "converged": conv, "family": fam, "split": split, "reason": f"missing_prior_correction:{sn}"}
        offs = sv["prior_correction"].get("offsets_list")
        if not isinstance(offs, list) or not offs:
            return {"calibrated": False, "converged": conv, "family": fam, "split": split, "reason": f"empty_offsets:{sn}"}
        if tmode == "binary" and (len(offs) != 1 or offs[0] is None or not math.isfinite(float(offs[0]))):
            return {"calibrated": False, "converged": conv, "family": fam, "split": split, "reason": f"invalid_binary_offset:{sn}"}
        if not any(v is not None and math.isfinite(float(v)) for v in offs):
            return {"calibrated": False, "converged": conv, "family": fam, "split": split, "reason": f"no_finite_offsets:{sn}"}
    return {"calibrated": True, "converged": conv, "family": fam, "split": split, "reason": "ok"}


def _resolve_blend_modes(arm_spec: dict[str, Any], is_single_subset: bool) -> tuple[list[str], str | None]:
    req_modes = list(arm_spec.get("blend_modes", ["logit", "rank"]))
    if not is_single_subset and "rank" in req_modes:
        return ([m for m in req_modes if m != "rank"] or ["logit"], "multi_subset_split_requires_calibrated_logit_scale")
    return req_modes, None


def _score_blend_values(
    mode: str,
    alpha: float,
    gv_z: np.ndarray,
    nv_z: np.ndarray,
    mu_g: float,
    sd_g: float,
    mu_n: float,
    sd_n: float,
    rg: np.ndarray,
    rn: np.ndarray,
    *,
    is_single_subset: bool,
) -> np.ndarray:
    """Evaluate blend logit outputs for either prior-calibrated logit or rank mode."""
    if mode == "logit":
        mu_mix = alpha * mu_g + (1.0 - alpha) * mu_n
        sd_mix = max(alpha * sd_g + (1.0 - alpha) * sd_n, 1e-6)
        return mu_mix + sd_mix * (alpha * gv_z + (1.0 - alpha) * nv_z)
    if mode == "rank":
        if not is_single_subset:
            raise RuntimeError("rank blend mode is forbidden on multi-subset splits")
        p_mix = np.clip(alpha * rg + (1.0 - alpha) * rn, 1e-15, 1.0 - 1e-15)
        return np.log(p_mix / (1.0 - p_mix))
    raise ValueError(f"Unknown blend mode: {mode}")


def _eval_mode_alphas_on_va(
    mode: str,
    alphas: list[float],
    gv_z: np.ndarray,
    nv_z: np.ndarray,
    mu_g: float,
    sd_g: float,
    mu_n: float,
    sd_n: float,
    rg_va: np.ndarray,
    rn_va: np.ndarray,
    yv: np.ndarray,
    wv: np.ndarray,
    *,
    is_single_subset: bool,
) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    """Select the best alpha for one blend mode on a single validation subset."""
    mode_best_key: tuple[float, float, float, float] | None = None
    mode_best_rec: dict[str, Any] | None = None
    mode_best_sc: np.ndarray | None = None
    mode_cands: list[dict[str, Any]] = []
    for alpha in alphas:
        va_sc = _score_blend_values(
            mode, alpha, gv_z, nv_z, mu_g, sd_g, mu_n, sd_n, rg_va, rn_va, is_single_subset=is_single_subset
        )
        met = roc_auc_and_tail(yv, va_sc, wv)
        if met["evaluable"]:
            key = (1.0, float(met["eff_1e4"]), float(met["eff_1e3"]), float(met["auc"]))
        else:
            key = (0.0, -abs(alpha - 0.5), 0.0, 0.0)
        rec = {"mode": mode, "alpha": alpha, "val_metrics": met, "key": list(key)}
        mode_cands.append(rec)
        if mode_best_key is None or key > mode_best_key:
            mode_best_key = key
            mode_best_rec = rec
            mode_best_sc = va_sc
    assert mode_best_rec is not None and mode_best_sc is not None
    return mode_best_rec, mode_best_sc, mode_cands


def select_arm_blend_modes(
    arm_spec: dict[str, Any],
    *,
    npz_path: Path,
    out_root: Path,
    allow_nonconverged: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Select one blend mode per subset for the whole arm by pooling validation folds."""
    with np.load(npz_path, allow_pickle=False) as d:
        ch_id = d["ch_id"]
        fold = d["fold"]
        w = d["w"]
        is_mc = d["is_mc"]
        is_sig = d["is_sig"]
        fit_msd = d["fit_msd"]
        fit_mreg = d["fit_mreg"]
        fit_vsc = d["fit_vsc"]

    assert_arrays_blinded(is_mc, fit_vsc, fit_msd, fit_mreg, context=f"blend_mode_select:{arm_spec['arm']}")

    subsets = get_subset_specs(arm_spec["split"], ch_id)
    is_single_subset = len(subsets) == 1
    blend_modes, rank_disabled_reason = _resolve_blend_modes(arm_spec, is_single_subset)
    if len(blend_modes) == 1:
        only_mode = blend_modes[0]
        return (
            {sub_name: only_mode for sub_name, _ in subsets},
            {
                "scope": "single_allowed_mode",
                "blend_modes": blend_modes,
                "rank_disabled_reason": rank_disabled_reason,
                "folds_used": [],
                "subsets": {sub_name: {"chosen_mode": only_mode} for sub_name, _ in subsets},
            },
        )

    n_folds = int(arm_spec["n_folds"])
    gbdt_arm = arm_spec["gbdt_arm"]
    nn_arm = arm_spec["nn_arm"]
    req_conv = not bool(allow_nonconverged)
    alphas = [float(a) for a in arm_spec.get("blend_alphas", [0.0, 0.25, 0.5, 0.75, 1.0])]
    n_ev = len(w)

    avail_folds: list[int] = []
    # Collect per-subset, per-mode validation score arrays across all complete folds
    pool_buf: dict[str, dict[str, dict[str, list[Any]]]] = {
        sub_name: {
            m: {"sc": [], "y": [], "w": [], "folds": [], "alphas": []}
            for m in blend_modes
        }
        for sub_name, _ in subsets
    }

    for tf in range(n_folds):
        gbdt_fold_dir = resolve_latest_complete_fold_dir(out_root / gbdt_arm, tf, require_converged=req_conv)
        nn_fold_dir = resolve_latest_complete_fold_dir(out_root / nn_arm, tf, require_converged=req_conv)
        if gbdt_fold_dir is None or nn_fold_dir is None:
            continue
        avail_folds.append(tf)
        va_fold = (tf + 1) % n_folds
        with np.load(gbdt_fold_dir / "preds.npz", allow_pickle=False) as gp, np.load(
            nn_fold_dir / "preds.npz", allow_pickle=False
        ) as npz_n:
            g_va_idx = gp["va_idx"]
            g_va_logit = gp["va_logit"].astype(np.float64)
            n_va_idx = npz_n["va_idx"]
            n_va_logit = npz_n["va_logit"].astype(np.float64)

        if not np.array_equal(g_va_idx, n_va_idx):
            raise ValueError(f"va_idx mismatch between {gbdt_arm} and {nn_arm} on fold {tf}")
        if not np.all(fold[g_va_idx] == va_fold) or not np.all(is_mc[g_va_idx] == 1):
            raise AssertionError(f"Validation blend indices must belong exclusively to MC va_fold on fold {tf}")

        g_va_map = np.full(n_ev, np.nan, dtype=np.float64)
        n_va_map = np.full(n_ev, np.nan, dtype=np.float64)
        g_va_map[g_va_idx] = g_va_logit
        n_va_map[n_va_idx] = n_va_logit

        for sub_name, sub_mask in subsets:
            va_sub = np.flatnonzero(sub_mask & (fold == va_fold) & (is_mc == 1) & (w > 0.0))
            if len(va_sub) == 0:
                raise RuntimeError(f"Empty validation subset {sub_name} for blend mode selection fold {tf}")
            gv, nv = g_va_map[va_sub], n_va_map[va_sub]
            if np.any(~np.isfinite(gv)) or np.any(~np.isfinite(nv)):
                raise RuntimeError(f"Missing validation predictions in subset {sub_name} fold {tf}")
            yv, wv = is_sig[va_sub], w[va_sub]

            wv_n = wv / float(np.sum(wv))
            mu_g = float(np.sum(wv_n * gv))
            sd_g = max(math.sqrt(float(np.sum(wv_n * (gv - mu_g) ** 2))), 1e-6)
            mu_n = float(np.sum(wv_n * nv))
            sd_n = max(math.sqrt(float(np.sum(wv_n * (nv - mu_n) ** 2))), 1e-6)
            gv_z = (gv - mu_g) / sd_g
            nv_z = (nv - mu_n) / sd_n
            if is_single_subset and "rank" in blend_modes:
                rg_va = _weighted_rank_cdf_apply(gv, wv, gv)
                rn_va = _weighted_rank_cdf_apply(nv, wv, nv)
            else:
                rg_va = rn_va = np.empty(0, dtype=np.float64)

            for mode in blend_modes:
                best_rec, best_va_sc, _ = _eval_mode_alphas_on_va(
                    mode,
                    alphas,
                    gv_z,
                    nv_z,
                    mu_g,
                    sd_g,
                    mu_n,
                    sd_n,
                    rg_va,
                    rn_va,
                    yv,
                    wv,
                    is_single_subset=is_single_subset,
                )
                ent = pool_buf[sub_name][mode]
                ent["sc"].append(best_va_sc)
                ent["y"].append(yv)
                ent["w"].append(wv)
                ent["folds"].append(tf)
                ent["alphas"].append(float(best_rec["alpha"]))

    if not avail_folds:
        raise FileNotFoundError(
            f"Missing parent fold predictions for pooled mode selection: {gbdt_arm} / {nn_arm} under {out_root}"
        )

    chosen_modes: dict[str, str] = {}
    sub_report: dict[str, Any] = {}
    for sub_name, _ in subsets:
        best_mode_key: tuple[float, float, float, float] | None = None
        best_mode_name: str | None = None
        pooled_by_mode: dict[str, Any] = {}
        for mode in blend_modes:
            ent = pool_buf[sub_name][mode]
            sc_pool = np.concatenate(ent["sc"])
            y_pool = np.concatenate(ent["y"])
            w_pool = np.concatenate(ent["w"])
            p_met = roc_auc_and_tail(y_pool, sc_pool, w_pool)
            if p_met["evaluable"]:
                m_key = (1.0, float(p_met["eff_1e4"]), float(p_met["eff_1e3"]), float(p_met["auc"]))
            else:
                m_key = (0.0, 0.0, 0.0, 0.0)
            pooled_by_mode[mode] = {
                "pooled_val_metrics": p_met,
                "key": list(m_key),
                "per_fold_alphas": {f"fold{tf}": a for tf, a in zip(ent["folds"], ent["alphas"])},
            }
            if best_mode_key is None or m_key > best_mode_key:
                best_mode_key = m_key
                best_mode_name = mode
        assert best_mode_name is not None
        chosen_modes[sub_name] = best_mode_name
        sub_report[sub_name] = {
            "chosen_mode": best_mode_name,
            "pooled_by_mode": pooled_by_mode,
        }

    return chosen_modes, {
        "scope": f"pooled_{len(avail_folds)}_val_folds",
        "blend_modes": blend_modes,
        "rank_disabled_reason": rank_disabled_reason,
        "folds_used": avail_folds,
        "subsets": sub_report,
    }


def run_blend_fold(
    arm_spec: dict[str, Any],
    *,
    npz_path: Path,
    out_root: Path,
    test_fold: int,
    allow_nonconverged: bool = False,
    forced_mode_by_subset: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Fit blend alpha strictly on va_fold=(test_fold+1)%5 within the arm-wide pooled blend mode and score test_fold."""
    t0 = time.monotonic()
    out_dir = allocate_fold_output_dir(out_root, arm_spec["arm"], test_fold)

    gbdt_arm = arm_spec["gbdt_arm"]
    nn_arm = arm_spec["nn_arm"]
    req_conv = not bool(allow_nonconverged)
    gbdt_fold_dir = resolve_latest_complete_fold_dir(out_root / gbdt_arm, test_fold, require_converged=req_conv)
    nn_fold_dir = resolve_latest_complete_fold_dir(out_root / nn_arm, test_fold, require_converged=req_conv)
    if gbdt_fold_dir is None:
        raise FileNotFoundError(
            f"Missing {'complete ' if req_conv else ''}GBDT fold predictions for blend: "
            f"{out_root / gbdt_arm / f'fold{test_fold}'} (require_converged={req_conv})"
        )
    if nn_fold_dir is None:
        raise FileNotFoundError(
            f"Missing {'complete ' if req_conv else ''}NN fold predictions for blend: "
            f"{out_root / nn_arm / f'fold{test_fold}'} (require_converged={req_conv})"
        )
    gbdt_cal = _check_parent_prior_calibration(gbdt_fold_dir)
    nn_cal = _check_parent_prior_calibration(nn_fold_dir)
    gbdt_preds_p = gbdt_fold_dir / "preds.npz"
    nn_preds_p = nn_fold_dir / "preds.npz"

    with np.load(gbdt_preds_p, allow_pickle=False) as gp, np.load(nn_preds_p, allow_pickle=False) as npz_n:
        g_va_idx = gp["va_idx"]
        g_va_logit = gp["va_logit"].astype(np.float64)
        g_te_idx = gp["te_idx"]
        g_te_logit = gp["te_logit"].astype(np.float64)
        n_va_idx = npz_n["va_idx"]
        n_va_logit = npz_n["va_logit"].astype(np.float64)
        n_te_idx = npz_n["te_idx"]
        n_te_logit = npz_n["te_logit"].astype(np.float64)

    with np.load(npz_path, allow_pickle=False) as d:
        ch_id = d["ch_id"]
        fold = d["fold"]
        w = d["w"]
        is_mc = d["is_mc"]
        is_sig = d["is_sig"]
        fit_msd = d["fit_msd"]
        fit_mreg = d["fit_mreg"]
        fit_vsc = d["fit_vsc"]

    assert_arrays_blinded(is_mc, fit_vsc, fit_msd, fit_mreg, context=f"blend:{arm_spec['arm']}:fold{test_fold}")

    n_ev = len(w)
    va_fold = (int(test_fold) + 1) % int(arm_spec["n_folds"])
    if not np.array_equal(g_va_idx, n_va_idx):
        raise ValueError(f"va_idx mismatch between {gbdt_arm} and {nn_arm} on fold {test_fold}")
    if not np.array_equal(g_te_idx, n_te_idx):
        raise ValueError(f"te_idx mismatch between {gbdt_arm} and {nn_arm} on fold {test_fold}")
    if not np.all(fold[g_va_idx] == va_fold) or not np.all(is_mc[g_va_idx] == 1):
        raise AssertionError("Validation blend indices must belong exclusively to MC va_fold")
    if not np.all(fold[g_te_idx] == test_fold):
        raise AssertionError("Test blend indices must belong exclusively to test_fold")

    g_va_map = np.full(n_ev, np.nan, dtype=np.float64)
    n_va_map = np.full(n_ev, np.nan, dtype=np.float64)
    g_va_map[g_va_idx] = g_va_logit
    n_va_map[n_va_idx] = n_va_logit

    g_te_map = np.full(n_ev, np.nan, dtype=np.float64)
    n_te_map = np.full(n_ev, np.nan, dtype=np.float64)
    g_te_map[g_te_idx] = g_te_logit
    n_te_map[n_te_idx] = n_te_logit

    alphas = [float(a) for a in arm_spec.get("blend_alphas", [0.0, 0.25, 0.5, 0.75, 1.0])]
    subsets = get_subset_specs(arm_spec["split"], ch_id)
    is_single_subset = len(subsets) == 1
    blend_modes, rank_disabled_reason = _resolve_blend_modes(arm_spec, is_single_subset)

    pooled_mode_info: dict[str, Any] | None = None
    if forced_mode_by_subset is not None:
        chosen_mode_by_subset = {
            sub_name: forced_mode_by_subset[sub_name] for sub_name, _ in subsets
        }
        for m in chosen_mode_by_subset.values():
            if m not in blend_modes:
                raise ValueError(f"Forced blend mode {m!r} not in allowed modes {blend_modes}")
        mode_selection_scope = "forced_by_caller"
    elif len(blend_modes) == 1:
        chosen_mode_by_subset = {sub_name: blend_modes[0] for sub_name, _ in subsets}
        mode_selection_scope = "single_allowed_mode"
    else:
        chosen_mode_by_subset, pooled_mode_info = select_arm_blend_modes(
            arm_spec,
            npz_path=npz_path,
            out_root=out_root,
            allow_nonconverged=allow_nonconverged,
        )
        mode_selection_scope = pooled_mode_info["scope"]

    va_out_logit = np.full(len(g_va_idx), np.nan, dtype=np.float64)
    te_out_logit = np.full(len(g_te_idx), np.nan, dtype=np.float64)
    va_pos_of = np.full(n_ev, -1, dtype=np.int64)
    va_pos_of[g_va_idx] = np.arange(len(g_va_idx), dtype=np.int64)
    te_pos_of = np.full(n_ev, -1, dtype=np.int64)
    te_pos_of[g_te_idx] = np.arange(len(g_te_idx), dtype=np.int64)

    subset_summaries: dict[str, Any] = {}
    for sub_name, sub_mask in subsets:
        va_sub = np.flatnonzero(sub_mask & (fold == va_fold) & (is_mc == 1) & (w > 0.0))
        te_sub = np.flatnonzero(sub_mask & (fold == test_fold))
        if len(va_sub) == 0:
            raise RuntimeError(f"Empty validation subset {sub_name} for blend fold {test_fold}")
        if np.any(~np.isfinite(g_va_map[va_sub])) or np.any(~np.isfinite(n_va_map[va_sub])):
            raise RuntimeError(f"Missing validation predictions in subset {sub_name}")
        if np.any(~np.isfinite(g_te_map[te_sub])) or np.any(~np.isfinite(n_te_map[te_sub])):
            raise RuntimeError(f"Missing test predictions in subset {sub_name}")

        gv, nv = g_va_map[va_sub], n_va_map[va_sub]
        gt, nt = g_te_map[te_sub], n_te_map[te_sub]
        yv, wv = is_sig[va_sub], w[va_sub]

        # Physical-weight-weighted standardization strictly on va_sub
        wv_n = wv / float(np.sum(wv))
        mu_g = float(np.sum(wv_n * gv))
        sd_g = max(math.sqrt(float(np.sum(wv_n * (gv - mu_g) ** 2))), 1e-6)
        mu_n = float(np.sum(wv_n * nv))
        sd_n = max(math.sqrt(float(np.sum(wv_n * (nv - mu_n) ** 2))), 1e-6)
        gv_z = (gv - mu_g) / sd_g
        nv_z = (nv - mu_n) / sd_n
        gt_z = (gt - mu_g) / sd_g
        nt_z = (nt - mu_n) / sd_n

        if is_single_subset and "rank" in blend_modes:
            rg_va = _weighted_rank_cdf_apply(gv, wv, gv)
            rn_va = _weighted_rank_cdf_apply(nv, wv, nv)
            rg_te = _weighted_rank_cdf_apply(gv, wv, gt)
            rn_te = _weighted_rank_cdf_apply(nv, wv, nt)
        else:
            rg_va = rn_va = rg_te = rn_te = np.empty(0, dtype=np.float64)

        candidates: list[dict[str, Any]] = []
        best_by_mode: dict[str, dict[str, Any]] = {}
        for mode in blend_modes:
            mode_best_rec, _, mode_cands = _eval_mode_alphas_on_va(
                mode,
                alphas,
                gv_z,
                nv_z,
                mu_g,
                sd_g,
                mu_n,
                sd_n,
                rg_va,
                rn_va,
                yv,
                wv,
                is_single_subset=is_single_subset,
            )
            candidates.extend(mode_cands)
            best_by_mode[mode] = mode_best_rec

        # Use arm-wide pooled blend mode for cross-fold score scale consistency; alpha stays per fold
        win_mode = chosen_mode_by_subset[sub_name]
        best_choice = best_by_mode[win_mode]
        win_alpha = float(best_choice["alpha"])
        if win_mode == "logit":
            va_win = _score_blend_values(
                "logit", win_alpha, gv_z, nv_z, mu_g, sd_g, mu_n, sd_n, rg_va, rn_va, is_single_subset=is_single_subset
            )
            te_win = _score_blend_values(
                "logit", win_alpha, gt_z, nt_z, mu_g, sd_g, mu_n, sd_n, rg_te, rn_te, is_single_subset=is_single_subset
            )
        else:
            va_win = _score_blend_values(
                "rank", win_alpha, gv_z, nv_z, mu_g, sd_g, mu_n, sd_n, rg_va, rn_va, is_single_subset=is_single_subset
            )
            te_win = _score_blend_values(
                "rank", win_alpha, gt_z, nt_z, mu_g, sd_g, mu_n, sd_n, rg_te, rn_te, is_single_subset=is_single_subset
            )

        va_out_logit[va_pos_of[va_sub]] = va_win
        te_out_logit[te_pos_of[te_sub]] = te_win

        subset_summaries[sub_name] = {
            "n_va": int(len(va_sub)),
            "n_te": int(len(te_sub)),
            "chosen_mode": win_mode,
            "chosen_alpha": win_alpha,
            "chosen_val_metrics": best_choice["val_metrics"],
            "best_by_mode": best_by_mode,
            "logit_stats_va": {"mu_g": mu_g, "sd_g": sd_g, "mu_n": mu_n, "sd_n": sd_n, "prior_shift_va": 0.0},
            "candidates": candidates,
        }

    if np.any(~np.isfinite(te_out_logit)):
        raise RuntimeError("Missing test predictions after blend subset loop")
    va_finite_mask = np.isfinite(va_out_logit)
    if not np.all(va_finite_mask):
        for sub_name, sub_mask in subsets:
            rem = np.flatnonzero(sub_mask & (fold == va_fold) & (is_mc == 1) & (w <= 0.0))
            if len(rem) == 0:
                continue
            ss = subset_summaries[sub_name]
            win_mode = ss["chosen_mode"]
            win_alpha = float(ss["chosen_alpha"])
            st = ss["logit_stats_va"]
            if win_mode == "logit":
                mu_mix = win_alpha * st["mu_g"] + (1.0 - win_alpha) * st["mu_n"]
                sd_mix = max(win_alpha * st["sd_g"] + (1.0 - win_alpha) * st["sd_n"], 1e-6)
                va_rem = mu_mix + sd_mix * (
                    win_alpha * ((g_va_map[rem] - st["mu_g"]) / st["sd_g"])
                    + (1.0 - win_alpha) * ((n_va_map[rem] - st["mu_n"]) / st["sd_n"])
                )
            else:
                va_sub = np.flatnonzero(sub_mask & (fold == va_fold) & (is_mc == 1) & (w > 0.0))
                wv_sub = w[va_sub]
                rg_r = _weighted_rank_cdf_apply(g_va_map[va_sub], wv_sub, g_va_map[rem])
                rn_r = _weighted_rank_cdf_apply(n_va_map[va_sub], wv_sub, n_va_map[rem])
                pm = np.clip(win_alpha * rg_r + (1.0 - win_alpha) * rn_r, 1e-15, 1.0 - 1e-15)
                va_rem = np.log(pm / (1.0 - pm))
            va_out_logit[va_pos_of[rem]] = va_rem

    cross_channel_cal_ok = is_single_subset or all(
        ss["chosen_mode"] == "logit" for ss in subset_summaries.values()
    )
    prior_calibrated = bool(gbdt_cal["calibrated"] and nn_cal["calibrated"] and cross_channel_cal_ok)

    va_score = (1.0 / (1.0 + np.exp(-np.clip(va_out_logit, -35.0, 35.0)))).astype(np.float32)
    te_score = (1.0 / (1.0 + np.exp(-np.clip(te_out_logit, -35.0, 35.0)))).astype(np.float32)

    np.savez(
        out_dir / "preds.npz",
        te_idx=g_te_idx,
        te_logit=te_out_logit.astype(np.float64),
        te_score=te_score,
        te_probs=te_score[:, None],
        va_idx=g_va_idx,
        va_logit=va_out_logit.astype(np.float64),
        va_score=va_score,
    )
    summary = {
        "arm": arm_spec["arm"],
        "family": "blend",
        "split": arm_spec["split"],
        "test_fold": int(test_fold),
        "va_fold": int(va_fold),
        "attempt_dir": out_dir.name,
        "gbdt_arm": gbdt_arm,
        "nn_arm": nn_arm,
        "gbdt_attempt_dir": gbdt_fold_dir.name,
        "nn_attempt_dir": nn_fold_dir.name,
        "prior_calibrated": prior_calibrated,
        "cross_channel_calibration_ok": cross_channel_cal_ok,
        "rank_disabled_reason": rank_disabled_reason,
        "mode_selection_scope": mode_selection_scope,
        "chosen_mode_by_subset": chosen_mode_by_subset,
        "pooled_mode_selection": pooled_mode_info,
        "parent_prior_checks": {"gbdt": gbdt_cal, "nn": nn_cal},
        "elapsed_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": get_peak_rss_mb(),
        "converged": bool(gbdt_cal["converged"] and nn_cal["converged"]),
        "subsets": subset_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
