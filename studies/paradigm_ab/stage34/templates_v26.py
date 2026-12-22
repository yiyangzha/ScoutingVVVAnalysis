"""Stage 3-4 template, systematic, and 1D score-grid builder for v26 DiffOpt and Combine.

Reuses reference systematic and datacard primitives (`vvv.stats.systematics`,
`vvv.stats.datacards`, `vvv_diffopt.combine_inputs`) while implementing v26-specific:
  - Per-variable Data blinding lock (`m_sd` vs `m_reg_w2p`) and zero active-window checks;
  - Production vs development-pilot guards (`dev_single_model_all_folds`, 270 Data tasks);
  - Exact `(task_id, row_idx, event)` join to `prod_out/parquet_theory/` (116 columns,
    supporting samples with and without `weight_alphas_*`);
  - Out-of-fold QCD MC baseline shape `R_base(m)` times Data-sideband residual TF
    as the sole production transfer factor (`#250` Q3), with all-orders F-test (`#242`);
  - Both-sides Data-sideband support hard constraint (`n_raw_data_sb_low_bins >= 1`
    in `[20, 50)` GeV and `n_raw_data_sb_high_bins >= 1` in `[150, 250)` GeV, `#250` Q4);
  - Orthogonal `Fail_near` (`[fail_near_min_vsc, 0.10)`) ABCD with EWK subtraction and
    a non-model `Fail_far` (`[0, fail_near_min_vsc)`) cross-check comparison;
  - Fast exact-moment 1D score grid builder for 4/5-isolated DiffOpt.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats as scipy_stats

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_SRC), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vvv.stats import datacards as ref_datacards  # noqa: E402
from vvv.stats import systematics as ref_systs  # noqa: E402

from stage34.score_cache_builder import (  # noqa: E402
    ALL_MC_VARIATIONS,
    BLIND_MASS_MAX_GEV,
    BLIND_MASS_MIN_GEV,
    DEFAULT_EXPECTED_DATA_TASKS,
    DEFAULT_JMS_JMR_JSON,
    DEFAULT_PROD_OUT,
    FAIL_NEAR_VSC_MIN,
    FAIL_SUBBAND_EDGES,
    JET_VARIATIONS,
    MASS_BIN_WIDTH_GEV,
    MC_GROUPS,
    MREG_PROXY_JMS_JMR_LABEL,
    MREG_PROXY_JMS_JMR_VARIATIONS,
    MREG_PROXY_PREBUFFERED_CAVEAT_LABEL,
    N_MASS_BINS,
    POOL_MASS_MAX_GEV,
    POOL_MASS_MIN_GEV,
    TARGET_LUMI_FB,
    apply_mreg_proxy_jms_jmr,
    ensure_empty_output_dir,
    load_jms_jmr_proxy_params,
    mass_to_bin,
    read_arrow_blinded_variable,
    sample_names_to_u64_table,
    validate_data_fit_var,
    validate_fail_near_min_vsc,
)
from locations import DATA_DIR, LEGACY_DIR  # noqa: E402

# Reference likelihood/datacard constants (from work/20261201_data_v6_skim/config_v24_data_qcd.json)
LUMI_UNC = 0.016
TRIGGER_UNC = 0.02
MIN_REGION_EVENTS = 10
MC_STAT_THRESHOLD = 10
TFMC_ORDER = 2
MAX_TF_ORDER = 4
"""Maximum TF polynomial order allowed by Fisher F-test (`#241`).

The 23-bin mass range `[20, 250)` GeV has 13 sideband bins outside `[50, 150)`
(3 lower `[20, 50)` + 10 upper `[150, 250)`). Capping at order 4 preserves at least
`ndf = 13 - (4 + 1) = 8` degrees of freedom when all sideband bins are populated
(and `effective_max_order = max(0, min(MAX_TF_ORDER, n_ok - 3))` guarantees `ndf >= 2`
in sparse categories), while preventing Runge oscillation across the 100 GeV blinded gap.
"""
TF_FORM = "oof_mc_baseline_x_data_sb_residual"
TF_FORM_DECIDED_BY = "user #250 Q3"
TF_FORM_RULE = (
    "Every arm and every category uses strictly out-of-fold MC QCD Pass/Fail baseline R_base(m) "
    "times a Data-sideband residual polynomial transfer factor; free-polynomial TF is removed from production."
)
BOTH_SIDES_MIN_LOW_BINS = 1
BOTH_SIDES_MIN_HIGH_BINS = 1
BOTH_SIDES_DECIDED_BY = "user #250 Q4"
TF_FTEST_ALPHA = 0.05
TF_FTEST_METHOD = "all_orders_ftest"
TF_FTEST_DECIDED_BY = "user #242"
TF_FTEST_RULE = (
    "All-orders Fisher F-test over residual orders 0..4 in primary projected_run3 (non-test Data sidebands "
    "after dividing out OOF-MC R_base(m)): choose the lowest order k such that no higher order m in (k, 4] "
    "is significant against k at alpha=0.05 (nested delta_dof = m - k); keep goodness-of-fit uncertainty inflation "
    "when chi2/ndf > 1; reuse the exact same order in scaled_current."
)
QCD_NC_DECIDED_BY = "user #245/#246"
QCD_NC_SMOOTH_BETA = 4.0e-4
QCD_NC_SIZE_RULE = (
    "per_sr_excess_over_mc_stat_sqrt_max_0_r_nc2_minus_sigma_mc2_in_50_150_gev: "
    "uncorrelated lnN per category and SR on window bkg_qcd, using the same Bug-1-fixed S2 "
    "as the statistical model; DiffOpt uses smooth softplus(beta=4e-4) in gradient and "
    "exact hard excess in forward value via STE; full |r_nc| recorded as diagnostic."
)
VALID_QCD_NC_TF_FIT_MODES = ("all_bins_mc", "sideband_mc")
DEFAULT_QCD_NC_TF_FIT_MODE = "all_bins_mc"


class JaxMmapLimitError(RuntimeError):
    """Raised when process memory mappings approach `/proc/sys/vm/max_map_count`."""


_LOCAL_JAX_CACHES: list[dict[Any, Any]] = []


def register_local_jax_cache(cache: dict[Any, Any]) -> dict[Any, Any]:
    """Register a module-level JAX JIT cache so boundary releases clear all caches uniformly."""
    if not any(existing is cache for existing in _LOCAL_JAX_CACHES):
        _LOCAL_JAX_CACHES.append(cache)
    return cache


def get_process_mmap_info() -> dict[str, Any]:
    """Return current Linux `/proc/self/maps` line count against `/proc/sys/vm/max_map_count`."""
    maps_path = Path("/proc/self/maps")
    limit_path = Path("/proc/sys/vm/max_map_count")
    maps_count = 0
    max_map_count = 0
    if maps_path.is_file():
        with maps_path.open("rb") as fh:
            maps_count = sum(1 for _ in fh)
    if limit_path.is_file():
        try:
            max_map_count = int(limit_path.read_text().strip())
        except Exception:
            max_map_count = 0
    fraction = float(maps_count) / float(max_map_count) if max_map_count > 0 else 0.0
    return {
        "maps": int(maps_count),
        "max_map_count": int(max_map_count),
        "fraction": float(fraction),
    }


def release_jax_caches_and_check_maps(
    label: str,
    *,
    clear_caches: bool = True,
    max_fraction: float = 0.75,
    log: bool = True,
) -> dict[str, Any]:
    """Single boundary helper: release JAX JIT executables, GC, and enforce `vm.max_map_count` headroom."""
    before = get_process_mmap_info()
    if clear_caches:
        for cache in _LOCAL_JAX_CACHES:
            cache.clear()
        jax_mod = sys.modules.get("jax")
        if jax_mod is not None and hasattr(jax_mod, "clear_caches"):
            jax_mod.clear_caches()
        gc.collect()
    after = get_process_mmap_info()
    rec = {
        "label": str(label),
        "clear_caches": bool(clear_caches),
        "maps_before": int(before["maps"]),
        "maps_after": int(after["maps"]),
        "max_map_count": int(after["max_map_count"]),
        "fraction_after": float(after["fraction"]),
    }
    if log:
        print(
            f"[mmap_guard] {rec['label']}: maps {rec['maps_before']}->{rec['maps_after']}/"
            f"{rec['max_map_count']} ({rec['fraction_after']:.1%}, clear={rec['clear_caches']})",
            flush=True,
        )
    if rec["max_map_count"] > 0 and rec["fraction_after"] >= float(max_fraction):
        raise JaxMmapLimitError(
            f"Process memory-mapping count near vm.max_map_count at {rec['label']!r}: "
            f"{rec['maps_after']}/{rec['max_map_count']} ({rec['fraction_after']:.1%} >= {float(max_fraction):.1%})"
        )
    return rec


def get_tf_order_rule_metadata() -> dict[str, Any]:
    """Return explicit TF form and residual-order selection rule metadata for output JSON provenance."""
    return {
        "tf_mode": TF_FORM,
        "tf_form_decided_by": TF_FORM_DECIDED_BY,
        "tf_form_rule": TF_FORM_RULE,
        "method": TF_FTEST_METHOD,
        "alpha": float(TF_FTEST_ALPHA),
        "max_order": int(MAX_TF_ORDER),
        "decided_by": TF_FTEST_DECIDED_BY,
        "rule": TF_FTEST_RULE,
    }


def validate_qcd_nc_tf_fit_mode(mode: str) -> str:
    """Validate QCD nonclosure MC TF fit mode (no silent fallback)."""
    if not isinstance(mode, str) or mode not in VALID_QCD_NC_TF_FIT_MODES:
        raise ValueError(
            f"Invalid qcd_nc_tf_fit_mode={mode!r}; expected one of {VALID_QCD_NC_TF_FIT_MODES}"
        )
    return mode
VARIANCE_MODE_DECIDED_BY = "user #241"
VARIANCE_MODE_RULE = (
    "scaled_current does NOT run its own DiffOpt or edge scan; it reuses the SR thresholds, "
    "checkpoint, Fail_near lower edge, and per-category TF polynomial order chosen in primary "
    "projected_run3, re-evaluating only Data variance and significance (JAX + Combine S1). "
    "Its pure-MC closure is identical to projected_run3 by construction."
)
FLOOR_DECIDED_BY = "user #241 / #250 Q4"
FLOOR_RULE = (
    "SR raw-count floors (N_raw,QCD,pk >= 3, N_raw,Data,SB >= 3) and both-sides Data-sideband support "
    "(>=1 populated Data-SB bin in [20, 50) GeV and >=1 in [150, 250) GeV) are binding on the 5-fold "
    "summed held-out templates entering Combine; single-fold counts are reported only."
)
SMOOTH_VV_FACTOR = 2.0
QCD_PEAK_MIN_GEV = 65.0
QCD_PEAK_MAX_GEV = 115.0

FULL_2024G_LUMI_FB = 27.5176
FULL_2024G_N_FILES_TOTAL = 66228
DEFAULT_XSEC_UNC_JSON = LEGACY_DIR / "combine" / "xsec_unc.json"
DEFAULT_DATA_TASKS_JSON = DATA_DIR / "skim" / "tasks_v26_data_full.json"

MASS_EDGES = np.linspace(POOL_MASS_MIN_GEV, POOL_MASS_MAX_GEV, N_MASS_BINS + 1, dtype=np.float64)
MASS_CENTRES = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
WINDOW_BINS = tuple(int(j) for j in np.flatnonzero((MASS_CENTRES > BLIND_MASS_MIN_GEV) & (MASS_CENTRES < BLIND_MASS_MAX_GEV)))
IN_WINDOW_MASK = (MASS_CENTRES > BLIND_MASS_MIN_GEV) & (MASS_CENTRES < BLIND_MASS_MAX_GEV)
SIDEBAND_MASK = ~IN_WINDOW_MASK
SIDEBAND_BINS = tuple(int(j) for j in np.flatnonzero(SIDEBAND_MASK))
LOW_SIDEBAND_MASK = SIDEBAND_MASK & (MASS_CENTRES < BLIND_MASS_MIN_GEV)
HIGH_SIDEBAND_MASK = SIDEBAND_MASK & (MASS_CENTRES > BLIND_MASS_MAX_GEV)
LOW_SIDEBAND_BINS = tuple(int(j) for j in np.flatnonzero(LOW_SIDEBAND_MASK))
HIGH_SIDEBAND_BINS = tuple(int(j) for j in np.flatnonzero(HIGH_SIDEBAND_MASK))

STAT_PROCESSES = ("signal", "top", "vv", "vjets", "qcd")
STAT_SIGNAL, STAT_TOP, STAT_VV, STAT_VJETS, STAT_QCD = range(5)
# Map score_cache_builder.MC_GROUPS ("VVV", "VH", "Top", "VV", "VJets", "QCD") -> STAT_PROCESSES
MC_GROUP_TO_STAT_PROC = np.array([STAT_SIGNAL, STAT_SIGNAL, STAT_TOP, STAT_VV, STAT_VJETS, STAT_QCD], dtype=np.int8)

ALL_14_NUISANCES = (
    "lumi",
    "trigger",
    "xsec",
    "autoMCStats",
    "mcnorm",
    "pileup",
    "jes",
    "jer",
    "jms",
    "jmr",
    "theory_pdf",
    "theory_scale",
    "theory_ps_isr",
    "theory_ps_fsr",
)
ALL_15_NUISANCES = ALL_14_NUISANCES + ("qcd_nc",)

OD5_LABEL = "pre-calibration (m_reg,W2p JMS/JMR uncalibrated)"


def _build_labels_and_proxy_meta(
    active_var: str,
    enabled_list: Sequence[str],
    mc_mf: dict[str, Any],
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> tuple[list[str], dict[str, Any]]:
    """Build OD-5 / proxy JMS/JMR labels and provenance dict for m_SD vs m_reg,W2p."""
    if active_var != "m_reg_w2p":
        return [], {"enabled": False, "fit_var": active_var}

    enabled_set = set(enabled_list)
    use_proxy = ("jms" in enabled_set) or ("jmr" in enabled_set)
    is_buffered = bool(mc_mf.get("mreg_proxy_pool_buffered", False))
    labels = [OD5_LABEL]
    if use_proxy:
        labels.append(MREG_PROXY_JMS_JMR_LABEL)
        if not is_buffered:
            labels.append(MREG_PROXY_PREBUFFERED_CAVEAT_LABEL)

    meta: dict[str, Any] = {
        "enabled": bool(use_proxy),
        "fit_var": "m_reg_w2p",
        "applied_to": "MC_only_jms_up_jms_down_jmr_up" if use_proxy else None,
        "mreg_proxy_pool_buffered": is_buffered,
        "prebuffered_caveat_applied": bool(use_proxy and not is_buffered),
    }
    if use_proxy:
        meta.update(load_jms_jmr_proxy_params(jms_jmr_json))
    return labels, meta


def _validate_enabled_nuisances(enabled_nuisances: Sequence[str]) -> list[str]:
    """Validate enabled nuisances and reject removed Round-3 `qcd_fail_near_vs_far` nuisance."""
    out = [str(n) for n in enabled_nuisances]
    if "qcd_fail_near_vs_far" in out:
        raise ValueError(
            "Nuisance 'qcd_fail_near_vs_far' has been removed from the statistical model (Round 3 decision); "
            "use the non-model fail_far_crosscheck output instead."
        )
    unknown = [n for n in out if n not in ALL_15_NUISANCES]
    if unknown:
        raise ValueError(f"Unsupported nuisance(s): {unknown}; expected subset of {ALL_15_NUISANCES}")
    return out


def get_category_channel_map(split_mode: str) -> list[tuple[str, tuple[int, ...]]]:
    """Return ordered `(category_name, tuple_of_ch_ids)` for Paradigm A (`per_ch`), B-1ch (`1ch`), or B-2ch (`2ch`)."""
    if split_mode == "per_ch":
        return [
            ("3_ak8", (0,)),
            ("had_met_guarded", (1,)),
            ("2_ak8_res", (2,)),
            ("2_ak8_unr", (3,)),
            ("1_ak8_ge2j", (4,)),
        ]
    if split_mode == "1ch":
        return [("union", (0, 1, 2, 3, 4))]
    if split_mode == "2ch":
        return [
            ("all_had_union", (0, 2, 3, 4)),
            ("had_met_guarded", (1,)),
        ]
    raise ValueError(f"Unsupported split_mode {split_mode!r}; expected 'per_ch', '1ch', or '2ch'")


def parse_k_list(k_arg: str | Sequence[int], split_mode: str) -> dict[str, int]:
    """Parse explicit per-category SR counts `K` (no default choice per OD-4)."""
    cats = [c for c, _ in get_category_channel_map(split_mode)]
    if isinstance(k_arg, str):
        ks = [int(x.strip()) for x in k_arg.split(",") if x.strip()]
    else:
        ks = [int(x) for x in k_arg]
    if len(ks) != len(cats):
        raise ValueError(f"Expected {len(cats)} SR counts for split={split_mode} ({cats}), got {ks}")
    if any(k <= 0 for k in ks):
        raise ValueError(f"All SR counts must be positive integers, got {ks}")
    return dict(zip(cats, ks))


def thresholds_to_intervals(thresholds: Sequence[float]) -> list[tuple[float, float]]:
    """Convert strictly decreasing cutoffs `[t_1, ..., t_K]` into disjoint `[lo, hi)` intervals."""
    t = [float(x) for x in thresholds]
    if not t:
        raise ValueError("Thresholds list must be non-empty")
    for i in range(len(t) - 1):
        if not (t[i] > t[i + 1]):
            raise ValueError(f"Thresholds must be strictly decreasing (t_1 > ... > t_K), got {t}")
    intervals: list[tuple[float, float]] = [(t[0], float("inf"))]
    for i in range(1, len(t)):
        intervals.append((t[i], t[i - 1]))
    return intervals


def assign_intervals(sig_logit: np.ndarray, intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    """Assign Pass events to region `1..K` for matching `[lo, hi)` interval, or `0` (unused Pass below t_K)."""
    s = np.asarray(sig_logit, dtype=np.float64)
    reg = np.zeros(len(s), dtype=np.int32)
    for idx, (lo, hi) in enumerate(intervals, start=1):
        if np.isinf(hi) and hi > 0:
            m = s >= float(lo)
        else:
            m = (s >= float(lo)) & (s < float(hi))
        reg[m] = idx
    return reg


def loosen_intervals(intervals: Sequence[tuple[float, float]], factor: float = SMOOTH_VV_FACTOR) -> list[tuple[float, float]]:
    """Loosen `[lo, hi)` bounds by `+- log(factor)` in logit space (open upper bound stays `+inf`)."""
    d = float(np.log(float(factor)))
    out: list[tuple[float, float]] = []
    for lo, hi in intervals:
        hi_l = hi if (np.isinf(hi) and hi > 0) else float(hi) + d
        out.append((float(lo) - d, hi_l))
    return out


# --------------------------------------------------------------------------- Manifest & Blinding Guards


def load_and_validate_mc_manifest(mc_cache_dir: str | Path, *, allow_dev_pilot: bool = False) -> dict[str, Any]:
    """Load `mc_cache_manifest.json` and refuse dev/unconverged caches unless `allow_dev_pilot=True`."""
    mp = Path(mc_cache_dir) / "mc_cache_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing MC cache manifest: {mp}")
    mf = json.loads(mp.read_text())
    if not allow_dev_pilot:
        if bool(mf.get("dev_single_model_all_folds", False)):
            raise ValueError(
                f"PRODUCTION GUARD REFUSAL: MC cache {mc_cache_dir} has dev_single_model_all_folds=True"
            )
        if bool(mf.get("any_require_converged_overridden", False)) or not bool(mf.get("require_converged", False)):
            raise ValueError(
                f"PRODUCTION GUARD REFUSAL: MC cache {mc_cache_dir} used unconverged checkpoints"
            )
    if "parquet_paths_by_var" not in mf:
        mf["parquet_paths_by_var"] = {
            v: [mf["variation_reports"][v]["parquet_path"]] for v in mf["variations"]
        }
    if "fail_hists_by_var" not in mf:
        mf["fail_hists_by_var"] = {
            v: mf["variation_reports"][v]["fail_hists_npz"] for v in mf["variations"]
        }
    return mf


def _compute_pilot_data_scale(
    prepass_manifest: dict[str, Any],
    *,
    data_tasks_json: str | Path = DEFAULT_DATA_TASKS_JSON,
) -> tuple[float, dict[str, Any]]:
    """Compute approximate 255.8 fb^-1 Data scale for partial 2024G mechanics pilots."""
    data_dir = Path(prepass_manifest["data_dir"])
    n_files_used = 0
    for trec in prepass_manifest["tasks"]:
        meta_p = data_dir / "meta" / f"{trec['tag']}.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Missing Data task-05 meta for pilot file count: {meta_p}")
        tjs = json.loads(meta_p.read_text())
        n_files_used += int(tjs["n_files_ok"])
    if n_files_used <= 0:
        raise ValueError(f"Invalid n_files_used={n_files_used} computed from {data_dir}")

    tjson_p = Path(data_tasks_json)
    if tjson_p.is_file():
        n_files_total = int(json.loads(tjson_p.read_text())["n_files_total"])
    else:
        n_files_total = FULL_2024G_N_FILES_TOTAL

    scale = (TARGET_LUMI_FB / FULL_2024G_LUMI_FB) * (float(n_files_total) / float(n_files_used))
    info = {
        "n_files_used": int(n_files_used),
        "n_files_total": int(n_files_total),
        "full_2024g_lumi_fb_ref": FULL_2024G_LUMI_FB,
        "target_lumi_fb": TARGET_LUMI_FB,
        "data_scale_255": float(scale),
        "data_scale_note": "approximate, mechanics pilot only",
    }
    return float(scale), info


def load_and_validate_data_manifests(
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    fit_var: str,
    *,
    allow_dev_pilot: bool = False,
    data_tasks_json: str | Path = DEFAULT_DATA_TASKS_JSON,
) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any]]:
    """Enforce per-variable blinding lock, Arrow metadata, and 270-task production completeness."""
    active_var = validate_data_fit_var(fit_var)
    pre_p = Path(data_prepass_dir) / "data_prepass_manifest.json"
    sco_p = Path(data_scored_dir) / "data_scored_manifest.json"
    if not pre_p.is_file():
        raise FileNotFoundError(f"Missing data_prepass_manifest.json: {pre_p}")
    if not sco_p.is_file():
        raise FileNotFoundError(f"Missing data_scored_manifest.json: {sco_p}")
    pre_mf = json.loads(pre_p.read_text())
    sco_mf = json.loads(sco_p.read_text())

    if pre_mf.get("blinded_variable") != active_var:
        raise ValueError(
            f"DATA BLINDING LOCK MISMATCH in {pre_p}: {pre_mf.get('blinded_variable')!r} != {active_var!r}"
        )
    if sco_mf.get("blinded_variable") != active_var:
        raise ValueError(
            f"DATA BLINDING LOCK MISMATCH in {sco_p}: {sco_mf.get('blinded_variable')!r} != {active_var!r}"
        )

    scored_pq = Path(sco_mf["output_parquet"])
    if not scored_pq.is_file():
        raise FileNotFoundError(f"Missing scored Pass_sb parquet: {scored_pq}")
    if read_arrow_blinded_variable(scored_pq) != active_var:
        raise ValueError(f"DATA BLINDING LOCK MISMATCH in Arrow metadata of {scored_pq}")

    fail_npz = Path(pre_mf["fail_hists_npz"])
    if not fail_npz.is_file():
        raise FileNotFoundError(f"Missing fail_hists_npz: {fail_npz}")

    n_tasks = len(pre_mf.get("processed_task_ids", []))
    is_complete = bool(pre_mf.get("is_complete_all_tasks", False)) and n_tasks == DEFAULT_EXPECTED_DATA_TASKS
    lumi_sc = pre_mf.get("lumi_scaling")

    if not allow_dev_pilot:
        if not is_complete:
            raise RuntimeError(
                f"PRODUCTION GUARD REFUSAL: Data pre-pass has {n_tasks}/{DEFAULT_EXPECTED_DATA_TASKS} tasks "
                f"(is_complete_all_tasks={pre_mf.get('is_complete_all_tasks')}); production requires all 270 tasks."
            )
        if not lumi_sc or float(lumi_sc.get("data_scale_255", 0.0)) <= 0.0:
            raise RuntimeError(
                f"PRODUCTION GUARD REFUSAL: Data pre-pass {pre_p} lacks exact lumi_scaling."
            )
        if bool(sco_mf.get("dev_single_model_all_folds", False)):
            raise ValueError(
                f"PRODUCTION GUARD REFUSAL: Scored Data {sco_p} has dev_single_model_all_folds=True."
            )
        if bool(sco_mf.get("any_require_converged_overridden", False)) or not bool(sco_mf.get("require_converged", False)):
            raise ValueError(
                f"PRODUCTION GUARD REFUSAL: Scored Data {sco_p} used unconverged checkpoints."
            )
        scale = float(lumi_sc["data_scale_255"])
        scale_info = {
            "n_files_used": FULL_2024G_N_FILES_TOTAL,
            "n_files_total": FULL_2024G_N_FILES_TOTAL,
            "data_lumi_fb": float(lumi_sc["data_lumi_fb"]),
            "target_lumi_fb": TARGET_LUMI_FB,
            "data_scale_255": scale,
            "data_scale_note": "exact_full_2024G",
        }
        return pre_mf, sco_mf, scale, scale_info

    if is_complete and lumi_sc and float(lumi_sc.get("data_scale_255", 0.0)) > 0.0:
        scale = float(lumi_sc["data_scale_255"])
        scale_info = {
            "n_files_used": FULL_2024G_N_FILES_TOTAL,
            "n_files_total": FULL_2024G_N_FILES_TOTAL,
            "data_lumi_fb": float(lumi_sc["data_lumi_fb"]),
            "target_lumi_fb": TARGET_LUMI_FB,
            "data_scale_255": scale,
            "data_scale_note": "exact_full_2024G",
        }
    else:
        scale, scale_info = _compute_pilot_data_scale(pre_mf, data_tasks_json=data_tasks_json)
    return pre_mf, sco_mf, scale, scale_info


# --------------------------------------------------------------------------- Theory & Xsec Helpers


def load_xsec_unc_map(
    sample_names: Sequence[str],
    xsec_unc_json: str | Path = DEFAULT_XSEC_UNC_JSON,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """Load `xsec_unc.json` via `datacards.load_json` and resolve per-sample uncertainty fractions."""
    xp = Path(xsec_unc_json)
    if not xp.is_file():
        raise FileNotFoundError(f"Missing xsec_unc.json: {xp}")
    raw = ref_datacards.load_json(str(xp))["uncertainties"]
    patterns = [(str(pat), float(val)) for pat, val in raw.items()]

    @dataclass
    class _XsecCfg:
        xsec_unc: list[tuple[str, float]]

    dummy = _XsecCfg(patterns)
    out = {s: float(ref_datacards.sample_xsec_unc(dummy, s)) for s in sample_names}
    return patterns, out


def load_prod_meta_index(prod_out: str | Path) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load MC task metadata indexed by `task_id` and `sample_norm.json`."""
    prod_p = Path(prod_out)
    sn_p = prod_p / "sample_norm.json"
    if not sn_p.is_file():
        raise FileNotFoundError(f"Missing sample_norm.json: {sn_p}")
    sample_norm = json.loads(sn_p.read_text())

    by_tid: dict[int, dict[str, Any]] = {}
    meta_dir = prod_p / "meta"
    for mp in sorted(meta_dir.glob("task_*.json")):
        if mp.name.startswith("."):
            continue
        js = json.loads(mp.read_text())
        if js.get("kind") == "mc":
            by_tid[int(js["task_id"])] = js
    if not by_tid:
        raise RuntimeError(f"No MC task metadata found under {meta_dir}")
    return by_tid, sample_norm


def load_theory_for_task_rows(
    task_meta: dict[str, Any],
    weight_255_scale: float,
    row_idx: np.ndarray,
    cache_event: np.ndarray,
    cache_w_255: np.ndarray,
    *,
    table_cache: dict[int, tuple[pa.Table, bool]] | None = None,
) -> dict[str, Any]:
    """Join `prod_out/parquet_theory/` by exact `(task_id, row_idx, event)` and verify weights."""
    tid_key = int(task_meta["task_id"])
    th_str = task_meta.get("paths_by_key", {}).get("theory")
    if not th_str:
        raise FileNotFoundError(f"Task {task_meta.get('task_id')} ({task_meta.get('sample')}) has no theory parquet path")
    th_p = Path(th_str)
    if not th_p.is_file():
        raise FileNotFoundError(f"Missing theory parquet file: {th_p}")

    pdf_cols = [f"weight_pdf_{i}" for i in range(101)]
    scale_cols = [f"weight_scale_{i}" for i in range(9)]
    ps_cols = [f"weight_ps_{i}" for i in range(4)]
    alphas_cols = ["weight_alphas_0", "weight_alphas_1"]

    if table_cache is not None and tid_key in table_cache:
        full_tbl, has_alphas = table_cache[tid_key]
    else:
        schema_names = set(pq.read_schema(th_p).names)
        has_alphas = all(c in schema_names for c in alphas_cols)
        if any(c in schema_names for c in alphas_cols) and not has_alphas:
            raise ValueError(f"{th_p}: partial alpha_s columns present")

        req_cols = ["event", "gen_weight_pu"] + pdf_cols + scale_cols + ps_cols + (alphas_cols if has_alphas else [])
        missing = [c for c in req_cols if c not in schema_names]
        if missing:
            raise ValueError(f"Missing required theory columns in {th_p}: {missing[:10]}")

        full_tbl = pq.read_table(th_p, columns=req_cols)
        if table_cache is not None:
            # Strict size-1 cache avoids re-reading a 100-950 MB theory parquet across batches/categories
            table_cache.clear()
            table_cache[tid_key] = (full_tbl, has_alphas)

    tbl = full_tbl.take(pa.array(row_idx, type=pa.int32()))
    th_ev = tbl["event"].to_numpy(zero_copy_only=False).astype(np.int64)
    if not np.array_equal(th_ev, cache_event):
        raise AssertionError(
            f"Theory join event mismatch in {th_p} (task {task_meta.get('task_id')}): "
            f"first diff at {int(np.flatnonzero(th_ev != cache_event)[0])}"
        )
    th_w255 = tbl["gen_weight_pu"].to_numpy(zero_copy_only=False).astype(np.float64) * float(weight_255_scale)
    if not np.allclose(th_w255, cache_w_255, rtol=1e-9, atol=1e-12):
        max_rel = float(np.max(np.abs(th_w255 - cache_w_255) / np.maximum(np.abs(cache_w_255), 1e-12)))
        raise AssertionError(f"Theory join weight mismatch in {th_p}: max_rel={max_rel:.3e}")

    pdf = np.column_stack([tbl[c].to_numpy(zero_copy_only=False).astype(np.float64) for c in pdf_cols])
    scale = np.column_stack([tbl[c].to_numpy(zero_copy_only=False).astype(np.float64) for c in scale_cols])
    ps = np.column_stack([tbl[c].to_numpy(zero_copy_only=False).astype(np.float64) for c in ps_cols])
    if has_alphas:
        alphas = np.column_stack([tbl[c].to_numpy(zero_copy_only=False).astype(np.float64) for c in alphas_cols])
    else:
        alphas = None

    for arr_name, arr in (("pdf", pdf), ("scale", scale), ("ps", ps), ("alphas", alphas)):
        if arr is not None and np.any(~np.isfinite(arr)):
            raise ValueError(f"Non-finite values in theory {arr_name} weights in {th_p}")

    return {"pdf": pdf, "alphas": alphas, "scale": scale, "ps": ps, "has_alphas": has_alphas}


# --------------------------------------------------------------------------- Runtime Provenance (Item 7)


def collect_runtime_provenance() -> dict[str, Any]:
    """Record host, CPU identity/ISA, thread-count env vars, and XLA flags for determinism audits."""
    cpu_info: dict[str, Any] = {}
    cpuinfo_p = Path("/proc/cpuinfo")
    if cpuinfo_p.is_file():
        for raw_line in cpuinfo_p.read_text().splitlines():
            if ":" not in raw_line:
                continue
            k_raw, v_raw = raw_line.split(":", 1)
            k = k_raw.strip()
            v = v_raw.strip()
            if k in ("model name", "cpu family", "model", "stepping", "vendor_id", "flags") and k not in cpu_info:
                cpu_info[k] = v
    return {
        "hostname": socket.gethostname(),
        "cpu_model": cpu_info.get("model name", ""),
        "cpu_family": cpu_info.get("cpu family", ""),
        "cpu_model_id": cpu_info.get("model", ""),
        "cpu_stepping": cpu_info.get("stepping", ""),
        "cpu_isa_has_avx2": "avx2" in cpu_info.get("flags", "").split(),
        "cpu_isa_has_fma": "fma" in cpu_info.get("flags", "").split(),
        "cpu_isa_has_avx512f": "avx512f" in cpu_info.get("flags", "").split(),
        "env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS"),
            "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
            "SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
            "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "SLURM_JOB_NODELIST": os.environ.get("SLURM_JOB_NODELIST"),
        },
    }


# --------------------------------------------------------------------------- QCD Fail_near ABCD & Fail_far Cross-Check


class TfAbcdFitError(RuntimeError):
    """Dedicated exception for TF / ABCD fit support or conditioning failures."""


def _fit_tf_masked_np(
    A: np.ndarray,
    A2: np.ndarray,
    F: np.ndarray,
    F2: np.ndarray,
    edges: np.ndarray,
    order: int,
    fit_mask: np.ndarray,
    used: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit `exp(c0 + c1 x + ... + ck x^k)` to `R = A / F` on `used & fit_mask` (matches `combine_inputs._fit_tf_masked`)."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    used_b = (F > 0) if used is None else np.asarray(used, dtype=bool)
    fit_b = np.asarray(fit_mask, dtype=bool)
    if int(used_b.sum()) < 2:
        raise TfAbcdFitError("data_qcd massfit: fewer than two bins with fail-region support")
    lo, hi = float(centres[used_b].min()), float(centres[used_b].max())
    span = hi - lo if hi > lo else 1.0
    x = 2.0 * (centres - lo) / span - 1.0
    Fs = np.where(used_b, F, 1.0)
    r = A / Fs
    var = A2 / (Fs ** 2) + (r ** 2) * F2 / (Fs ** 2)
    ok = used_b & fit_b & (A > 0) & (var > 0)
    if int(ok.sum()) <= int(order) + 1:
        raise TfAbcdFitError(
            f"data_qcd massfit: TF order {order} needs > {order + 1} sideband bins, found {int(ok.sum())}"
        )
    if (
        importlib.util.find_spec("xgboost") is not None
        and importlib.util.find_spec("vvv_diffopt.combine_inputs") is not None
    ):
        from vvv_diffopt import combine_inputs as _ci

        try:
            fit = _ci._fit_tf_masked(A, A2, F, F2, edges, int(order), fit_b, used=used_b)
        except np.linalg.LinAlgError as exc:
            raise TfAbcdFitError(f"data_qcd massfit: singular matrix at TF order {order}: {exc}") from exc
    else:
        X = np.vander(x[ok], int(order) + 1, increasing=True)
        rv, vv = r[ok], var[ok]
        wl = (rv ** 2) / vv
        beta = np.linalg.lstsq(X * np.sqrt(wl)[:, None], np.log(rv) * np.sqrt(wl), rcond=None)[0]
        for _ in range(50):
            model = np.exp(X @ beta)
            J = (model / np.sqrt(vv))[:, None] * X
            step = np.linalg.lstsq(J, (rv - model) / np.sqrt(vv), rcond=None)[0]
            beta = beta + step
            if np.max(np.abs(step)) < 1e-10:
                break
        model = np.exp(X @ beta)
        J = (model / np.sqrt(vv))[:, None] * X
        chi2 = float(np.sum(((rv - model) ** 2) / vv))
        try:
            cov = np.linalg.inv(J.T @ J)
        except np.linalg.LinAlgError as exc:
            raise TfAbcdFitError(f"data_qcd massfit: singular matrix at TF order {order}: {exc}") from exc
        X_all = np.vander(x, int(order) + 1, increasing=True)[:, 1:]
        shape = np.exp(X_all @ beta[1:]) if order > 0 else np.ones_like(F)
        eig: list[np.ndarray] = []
        if order > 0:
            lam, vec = np.linalg.eigh(cov[1:, 1:])
            eig = [X_all @ (np.sqrt(lam[e]) * vec[:, e]) for e in range(len(lam)) if lam[e] > 0]
        fit = {
            "x": x,
            "shape": shape,
            "eig": eig,
            "coefficients": beta,
            "covariance": cov,
            "chi2": chi2,
            "ndf": int(ok.sum() - int(order) - 1),
        }
    if (
        (not np.all(np.isfinite(fit["coefficients"])))
        or (not np.all(np.isfinite(fit["shape"])))
        or (not np.all(np.isfinite(fit["covariance"])))
        or (not math.isfinite(float(fit["chi2"])))
    ):
        raise TfAbcdFitError(f"data_qcd massfit: non-finite TF fit output at order {order}")
    return fit


def select_tf_order_ftest(
    A: np.ndarray,
    A2: np.ndarray,
    F: np.ndarray,
    F2: np.ndarray,
    edges: np.ndarray = MASS_EDGES,
    fit_mask: np.ndarray = SIDEBAND_MASK,
    used: np.ndarray | None = None,
    *,
    alpha: float = TF_FTEST_ALPHA,
    max_order: int = MAX_TF_ORDER,
) -> dict[str, Any]:
    """Select TF polynomial order per `#242` via all-orders Fisher F-test over orders 0..4.

    Fits every order in `[0, eff_max]` where `eff_max = max(0, min(max_order, n_ok - 3))`
    and selects the lowest order `k` such that NO higher order `m in (k, eff_max]` is
    significant against `k` at `alpha = 0.05` (nested `delta_dof = m - k`, `ndf_m`).
    """
    used_b = (F > 0) if used is None else np.asarray(used, dtype=bool)
    fit_b = np.asarray(fit_mask, dtype=bool)
    if int(used_b.sum()) < 2:
        raise TfAbcdFitError("data_qcd massfit: fewer than two bins with fail-region support")
    Fs = np.where(used_b, F, 1.0)
    r = A / Fs
    var = A2 / (Fs ** 2) + (r ** 2) * F2 / (Fs ** 2)
    ok = used_b & fit_b & (A > 0) & (var > 0)
    n_ok = int(ok.sum())
    if n_ok < 2:
        raise TfAbcdFitError(f"data_qcd massfit: TF order 0 needs >= 2 supported sideband bins, found {n_ok}")

    eff_max = max(0, min(int(max_order), n_ok - 3))
    fits: dict[int, dict[str, Any]] = {}
    per_order_fits: list[dict[str, Any]] = []
    fit0 = _fit_tf_masked_np(A, A2, F, F2, edges, 0, fit_b, used=used_b)
    fits[0] = fit0
    per_order_fits.append({"order": 0, "chi2": float(fit0["chi2"]), "ndf": int(fit0["ndf"]), "fit_error": None})

    for m in range(1, eff_max + 1):
        try:
            fm = _fit_tf_masked_np(A, A2, F, F2, edges, m, fit_b, used=used_b)
        except TfAbcdFitError as exc:
            per_order_fits.append({"order": m, "chi2": None, "ndf": None, "fit_error": str(exc)})
            continue
        if int(fm["ndf"]) <= 0:
            per_order_fits.append({"order": m, "chi2": float(fm["chi2"]), "ndf": int(fm["ndf"]), "fit_error": "ndf <= 0"})
            continue
        fits[m] = fm
        per_order_fits.append({"order": m, "chi2": float(fm["chi2"]), "ndf": int(fm["ndf"]), "fit_error": None})

    valid_orders = sorted(fits.keys())
    comparisons: list[dict[str, Any]] = []
    chosen_order = valid_orders[-1]
    chosen_fit = fits[chosen_order]

    for k in valid_orders:
        chi2_k = float(fits[k]["chi2"])
        ndf_k = int(fits[k]["ndf"])
        if chi2_k <= 1e-12:
            chosen_order = k
            chosen_fit = fits[k]
            break
        any_sig = False
        for m in valid_orders:
            if m <= k:
                continue
            chi2_m = float(fits[m]["chi2"])
            ndf_m = int(fits[m]["ndf"])
            delta_dof = m - k
            dchi2 = chi2_k - chi2_m
            if dchi2 <= 0.0:
                f_stat = 0.0
                p_val = 1.0
            elif chi2_m <= 0.0:
                f_stat = float("inf")
                p_val = 0.0
            else:
                f_stat = float((dchi2 / float(delta_dof)) / (chi2_m / float(ndf_m)))
                p_val = float(scipy_stats.f.sf(f_stat, delta_dof, ndf_m))
            sig = bool(math.isfinite(p_val) and (p_val < float(alpha)))
            comparisons.append(
                {
                    "from_order": int(k),
                    "to_order": int(m),
                    "delta_dof": int(delta_dof),
                    "chi2_from": chi2_k,
                    "ndf_from": ndf_k,
                    "chi2_to": chi2_m,
                    "ndf_to": ndf_m,
                    "delta_chi2": float(dchi2),
                    "f_stat": float(f_stat),
                    "p_value": float(p_val),
                    "significant": sig,
                }
            )
            if sig:
                any_sig = True
        if not any_sig:
            chosen_order = k
            chosen_fit = fits[k]
            break

    return {
        "method": TF_FTEST_METHOD,
        "chosen_order": int(chosen_order),
        "chosen_fit": chosen_fit,
        "max_order_cap": int(max_order),
        "effective_max_order": int(eff_max),
        "n_ok_bins": int(n_ok),
        "alpha": float(alpha),
        "per_order_fits": per_order_fits,
        "comparisons": comparisons,
        "decided_by": TF_FTEST_DECIDED_BY,
        "rule": TF_FTEST_RULE,
    }


class TemplateSupportError(ValueError):
    """Raised when template SRs violate raw-count floors or both-sides Data-SB support (`#250` Q4)."""


def validate_template_support(
    bundle_or_cat: dict[str, Any],
    *,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    min_data_sb_low_bins: int = BOTH_SIDES_MIN_LOW_BINS,
    min_data_sb_high_bins: int = BOTH_SIDES_MIN_HIGH_BINS,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Validate raw-count floors and both-sides Data-sideband support (`[20,50)` and `[150,250)` GeV)."""
    cats = bundle_or_cat["categories"] if "categories" in bundle_or_cat else {"category": bundle_or_cat}
    failing_srs: list[dict[str, Any]] = []
    by_cat: dict[str, Any] = {}
    for cname, cdict in cats.items():
        n_sr = int(cdict["n_sr"])
        fl = cdict.get("floors") or {}
        d_cnt = np.asarray(cdict["data_counts"], dtype=np.int64) if "data_counts" in cdict else None
        nq_arr = [int(x) for x in fl.get("n_raw_qcd_pk", [0] * n_sr)]
        nd_arr = [int(x) for x in fl.get("n_raw_data_sb", [0] * n_sr)]
        low_arr: list[int] = []
        high_arr: list[int] = []
        both_ok_arr: list[bool] = []
        for sr_i in range(n_sr):
            if d_cnt is not None and d_cnt.shape[0] > 1 + sr_i:
                n_lo = int(np.sum(d_cnt[1 + sr_i, LOW_SIDEBAND_BINS] >= 1))
                n_hi = int(np.sum(d_cnt[1 + sr_i, HIGH_SIDEBAND_BINS] >= 1))
            elif "n_raw_data_sb_low_bins" in fl and "n_raw_data_sb_high_bins" in fl:
                n_lo = int(fl["n_raw_data_sb_low_bins"][sr_i])
                n_hi = int(fl["n_raw_data_sb_high_bins"][sr_i])
            else:
                raise TemplateSupportError(f"Missing both-sides Data-SB counts/floors in category {cname!r}")
            low_arr.append(n_lo)
            high_arr.append(n_hi)
            low_ok = n_lo >= int(min_data_sb_low_bins)
            high_ok = n_hi >= int(min_data_sb_high_bins)
            both_ok = bool(low_ok and high_ok)
            both_ok_arr.append(both_ok)
            nq = int(nq_arr[sr_i]) if sr_i < len(nq_arr) else 0
            nd = int(nd_arr[sr_i]) if sr_i < len(nd_arr) else 0
            if (nq < int(min_raw_qcd_pk)) or (nd < int(min_raw_data_sb)) or (not both_ok):
                if low_ok and high_ok:
                    missing_side = None
                elif (not low_ok) and (not high_ok):
                    missing_side = "both"
                elif not low_ok:
                    missing_side = "low"
                else:
                    missing_side = "high"
                failing_srs.append(
                    {
                        "category": str(cname),
                        "sr": int(sr_i + 1),
                        "n_raw_qcd_pk": nq,
                        "n_raw_data_sb": nd,
                        "n_raw_data_sb_low_bins": n_lo,
                        "n_raw_data_sb_high_bins": n_hi,
                        "missing_side": missing_side,
                    }
                )
        by_cat[str(cname)] = {
            "n_raw_qcd_pk": nq_arr,
            "n_raw_data_sb": nd_arr,
            "n_raw_data_sb_low_bins": low_arr,
            "n_raw_data_sb_high_bins": high_arr,
            "both_sides_ok_per_sr": both_ok_arr,
            "both_sides_support_passed": bool(all(both_ok_arr)),
            "all_passed": bool(
                all(x >= int(min_raw_qcd_pk) for x in nq_arr)
                and all(x >= int(min_raw_data_sb) for x in nd_arr)
                and all(both_ok_arr)
            ),
        }
    out = {
        "ok": bool(len(failing_srs) == 0),
        "both_sides_ok": bool(all(v["both_sides_support_passed"] for v in by_cat.values())),
        "failing_srs": failing_srs,
        "by_cat": by_cat,
        "decided_by": BOTH_SIDES_DECIDED_BY,
    }
    if raise_on_fail and not out["ok"]:
        raise TemplateSupportError(f"Template support check failed (`#250` Q4): {failing_srs}")
    return out


def build_mc_baseline_shape_from_single_pool(
    F_src: np.ndarray,
    A_src: np.ndarray,
    used_mask: np.ndarray,
    *,
    edges: np.ndarray = MASS_EDGES,
) -> np.ndarray:
    """Compute median-normalized OOF MC Pass/Fail shape `R_base(m) > 0` from one complementary pool."""
    used_b = np.asarray(used_mask, dtype=bool)
    if not np.any(used_b):
        raise TfAbcdFitError("R_base baseline: used_mask has no active bins")
    ed = np.asarray(edges, dtype=np.float64)
    centres = 0.5 * (ed[:-1] + ed[1:])
    F_arr = np.maximum(np.asarray(F_src, dtype=np.float64), 0.0)
    A_arr = np.asarray(A_src, dtype=np.float64)
    if A_arr.ndim == 2:
        A_arr = A_arr.sum(axis=0)
    A_arr = np.maximum(A_arr, 0.0)
    pos = used_b & (F_arr > 0.0) & (A_arr > 0.0)
    if not np.any(pos):
        raise TfAbcdFitError("R_base baseline: complementary OOF-MC pool has zero bins with F > 0 and A > 0")
    log_r_pos = np.log(A_arr[pos] / F_arr[pos])
    log_r = np.interp(centres, centres[pos], log_r_pos)
    r_raw = np.exp(log_r)
    med = float(np.median(r_raw[used_b]))
    if not (math.isfinite(med) and med > 0.0):
        raise TfAbcdFitError(f"R_base baseline: non-positive median ({med})")
    return np.where(used_b, r_raw / med, 1.0)


def build_oof_mc_baseline_shape(
    fold_F_list: Sequence[np.ndarray],
    fold_A_list: Sequence[np.ndarray],
    used_mask: np.ndarray,
    *,
    edges: Sequence[float] = MASS_EDGES,
) -> dict[str, Any]:
    """Build strictly out-of-fold normalized QCD MC Pass/Fail baseline shape `R_base(m) > 0`."""
    if len(fold_F_list) < 2 or len(fold_F_list) != len(fold_A_list):
        raise ValueError(f"Expected >= 2 matched fold arrays, got {len(fold_F_list)} and {len(fold_A_list)}")
    used_b = np.asarray(used_mask, dtype=bool)
    if not np.any(used_b):
        raise TfAbcdFitError("build_oof_mc_baseline_shape: used_mask has no active bins")
    ed = np.asarray(edges, dtype=np.float64)
    centres = 0.5 * (ed[:-1] + ed[1:])
    n_bins = len(centres)

    F_folds = [np.maximum(np.asarray(x, dtype=np.float64), 0.0) for x in fold_F_list]
    A_folds = [
        np.maximum((np.asarray(x, dtype=np.float64).sum(axis=0) if np.asarray(x).ndim == 2 else np.asarray(x, dtype=np.float64)), 0.0)
        for x in fold_A_list
    ]
    F_tot = np.sum(F_folds, axis=0)
    A_tot = np.sum(A_folds, axis=0)

    n_interp_by_fold: list[int] = []
    r_weighted_num = np.zeros(n_bins, dtype=np.float64)
    for F_f, A_f in zip(F_folds, A_folds):
        F_oof = np.maximum(F_tot - F_f, 0.0)
        A_oof = np.maximum(A_tot - A_f, 0.0)
        pos = used_b & (F_oof > 0.0) & (A_oof > 0.0)
        n_interp = int(np.sum(used_b & ~pos))
        n_interp_by_fold.append(n_interp)
        if not np.any(pos):
            raise TfAbcdFitError("build_oof_mc_baseline_shape: leave-one-fold-out MC pool has zero positive Pass/Fail support")
        log_r_pos = np.log(A_oof[pos] / F_oof[pos])
        if n_interp > 0:
            log_r = np.interp(centres, centres[pos], log_r_pos)
        else:
            log_r = np.zeros(n_bins, dtype=np.float64)
            log_r[pos] = log_r_pos
        r_f = np.exp(log_r)
        med_f = float(np.median(r_f[used_b]))
        r_f = np.where(used_b, r_f / max(med_f, 1e-30), 1.0)
        r_weighted_num += F_f * r_f

    R_base = np.where(used_b & (F_tot > 0.0), r_weighted_num / np.where(F_tot > 0.0, F_tot, 1.0), 1.0)
    med_all = float(np.median(R_base[used_b]))
    if not (math.isfinite(med_all) and med_all > 0.0):
        raise TfAbcdFitError(f"build_oof_mc_baseline_shape: non-positive median ({med_all})")
    R_base = np.where(used_b, R_base / med_all, 1.0)
    return {
        "R_base": R_base,
        "n_interpolated_bins_by_fold": n_interp_by_fold,
        "min_R_used": float(np.min(R_base[used_b])),
        "max_R_used": float(np.max(R_base[used_b])),
    }


def _validate_r_base_array(R_base: np.ndarray, used_b: np.ndarray, n_bins: int, *, context: str) -> np.ndarray:
    R_arr = np.asarray(R_base, dtype=np.float64)
    if R_arr.shape != (int(n_bins),):
        raise TfAbcdFitError(f"{context}: expected R_base shape ({n_bins},), got {R_arr.shape}")
    if np.any(used_b & ((~np.isfinite(R_arr)) | (R_arr <= 0.0))):
        raise TfAbcdFitError(f"{context}: R_base must be finite and strictly positive on all used bins")
    return np.where(used_b, R_arr, 1.0)


def compute_qcd_nonclosure_per_sr(
    mc_qcd_T: np.ndarray,
    mc_qcd_S2: np.ndarray,
    used: np.ndarray,
    tfmc_order: int,
    *,
    R_base: np.ndarray,
    edges: np.ndarray = MASS_EDGES,
    window_mask: np.ndarray = IN_WINDOW_MASK,
    sb_mask: np.ndarray = SIDEBAND_MASK,
    tf_fit_mode: str = DEFAULT_QCD_NC_TF_FIT_MODE,
    source_folds: Sequence[int] | None = None,
    allow_zero_sr_qcd: bool = False,
) -> dict[str, Any]:
    """Compute per-SR QCD window nonclosure excess `sqrt(max(0, r_nc^2 - sigma_MC^2))` under OOF-MC `R_base` * residual TF (`#245`, `#250` Q3)."""
    mode = validate_qcd_nc_tf_fit_mode(tf_fit_mode)
    T_arr = np.asarray(mc_qcd_T, dtype=np.float64)
    S2_arr = np.asarray(mc_qcd_S2, dtype=np.float64)
    if T_arr.ndim == 3:
        T_qcd = T_arr[STAT_QCD]
        S2_qcd = S2_arr[STAT_QCD]
    elif T_arr.ndim == 2:
        T_qcd = T_arr
        S2_qcd = S2_arr
    else:
        raise ValueError(f"Expected 2D or 3D mc_qcd_T array, got shape {T_arr.shape}")
    n_sr = int(T_qcd.shape[0]) - 1
    F = np.maximum(T_qcd[0], 0.0)
    F2 = np.maximum(S2_qcd[0], 0.0)
    A_sr = np.maximum(T_qcd[1:], 0.0)
    A2_sr = np.maximum(S2_qcd[1:], 0.0)
    A = A_sr.sum(axis=0)
    A2 = A2_sr.sum(axis=0)

    used_b = np.asarray(used, dtype=bool) & (F > 0.0)
    R_pos = _validate_r_base_array(R_base, used_b, F.shape[0], context=f"QCD nonclosure ({mode})")
    win_b = np.asarray(window_mask, dtype=bool)
    sb_b = np.asarray(sb_mask, dtype=bool)
    fit_mask = used_b if mode == "all_bins_mc" else (used_b & sb_b)

    F_eff = F * R_pos
    F2_eff = F2 * (R_pos ** 2)
    fit = _fit_tf_masked_np(A, A2, F_eff, F2_eff, edges, int(tfmc_order), fit_mask, used=used_b)
    shape_res = np.asarray(fit["shape"], dtype=np.float64)
    shape = np.where(used_b, R_pos * shape_res, 0.0)
    denom = float((F * shape)[fit_mask].sum())
    if not denom > 0.0:
        raise TfAbcdFitError(f"QCD nonclosure ({mode}): zero F * shape denominator")

    win_act = used_b & win_b
    f_shape_win_sum = float((F * shape)[win_act].sum())
    per_sr: list[dict[str, Any]] = []
    for r in range(n_sr):
        n0_r = float(A_sr[r, fit_mask].sum()) / denom
        b_pred_win = float(n0_r * f_shape_win_sum)
        b_truth_win = float(A_sr[r, win_act].sum())
        s2_truth_win = float(A2_sr[r, win_act].sum())
        if not b_pred_win > 0.0:
            if not allow_zero_sr_qcd:
                raise TfAbcdFitError(f"QCD nonclosure ({mode}): SR {r + 1} has non-positive TF prediction ({b_pred_win})")
            per_sr.append(
                {
                    "sr": int(r + 1),
                    "valid": False,
                    "B_truth_win": b_truth_win,
                    "B_pred_win": b_pred_win,
                    "r_nc": float("nan"),
                    "sigma_stat_win": float("nan"),
                    "delta_nc": 0.0,
                    "abs_r_nc_diag": float("nan"),
                }
            )
            continue
        r_nc = (b_truth_win - b_pred_win) / b_pred_win
        sigma_stat = math.sqrt(max(s2_truth_win, 0.0)) / b_pred_win
        delta_nc = math.sqrt(max(0.0, r_nc * r_nc - sigma_stat * sigma_stat))
        abs_r_nc_diag = abs(r_nc)
        per_sr.append(
            {
                "sr": int(r + 1),
                "valid": True,
                "B_truth_win": float(b_truth_win),
                "B_pred_win": float(b_pred_win),
                "r_nc": float(r_nc),
                "sigma_stat_win": float(sigma_stat),
                "delta_nc": float(delta_nc),
                "abs_r_nc_diag": float(abs_r_nc_diag),
            }
        )

    sb_diag: dict[str, Any] | None = None
    if mode == "all_bins_mc":
        try:
            fit_sb = _fit_tf_masked_np(A, A2, F_eff, F2_eff, edges, int(tfmc_order), used_b & sb_b, used=used_b)
            sh_sb = np.where(used_b, R_pos * np.asarray(fit_sb["shape"], dtype=np.float64), 0.0)
            den_sb = float((F * sh_sb)[used_b & sb_b].sum())
            f_sh_w_sb = float((F * sh_sb)[win_act].sum())
            sb_r_list = []
            for r in range(n_sr):
                n0_sb = float(A_sr[r, used_b & sb_b].sum()) / den_sb if den_sb > 0.0 else 0.0
                bp_sb = float(n0_sb * f_sh_w_sb)
                bt_w = float(A_sr[r, win_act].sum())
                sb_r_list.append(float((bt_w - bp_sb) / bp_sb) if bp_sb > 0.0 else None)
            sb_diag = {"ok": True, "r_nc_per_sr": sb_r_list}
        except TfAbcdFitError as exc:
            sb_diag = {"ok": False, "error": str(exc), "r_nc_per_sr": None}

    return {
        "tf_mode": TF_FORM,
        "residual_order": int(tfmc_order),
        "tfmc_order": int(tfmc_order),
        "tf_fit_mode": mode,
        "R_base": R_pos.tolist(),
        "source_folds": [int(f) for f in source_folds] if source_folds is not None else None,
        "per_sr": per_sr,
        "r_nc": [float(x["r_nc"]) for x in per_sr],
        "sigma_stat_win": [float(x["sigma_stat_win"]) for x in per_sr],
        "delta_nc": [float(x["delta_nc"]) for x in per_sr],
        "delta_abs_r_nc_diag": [float(x["abs_r_nc_diag"]) for x in per_sr],
        "max_delta_nc": float(max((float(x["delta_nc"]) for x in per_sr), default=0.0)),
        "max_abs_r_nc_diag": float(max((float(x["abs_r_nc_diag"]) for x in per_sr if math.isfinite(float(x["abs_r_nc_diag"]))), default=0.0)),
        "sideband_mc_diagnostic": sb_diag,
        "smooth_beta": float(QCD_NC_SMOOTH_BETA),
        "decided_by": QCD_NC_DECIDED_BY,
        "rule": QCD_NC_SIZE_RULE,
    }


def compute_qcd_abcd_and_fail_far_crosscheck(
    data_T_near: np.ndarray,
    data_S2_near: np.ndarray,
    data_fail_far_T: np.ndarray,
    data_fail_far_S2: np.ndarray,
    ewk_T_near: np.ndarray,
    ewk_S2_near: np.ndarray,
    ewk_fail_far_T: np.ndarray,
    ewk_fail_far_S2: np.ndarray,
    *,
    R_base: np.ndarray,
    R_base_far: np.ndarray | None = None,
    mc_F_near: np.ndarray | None = None,
    mc_F_far: np.ndarray | None = None,
    fail_near_min_vsc: float = FAIL_NEAR_VSC_MIN,
    tfmc_order: int | None = None,
    edges: np.ndarray = MASS_EDGES,
    sb_mask: np.ndarray = SIDEBAND_MASK,
    window_mask: np.ndarray = IN_WINDOW_MASK,
    allow_zero_sr_qcd: bool = False,
) -> dict[str, Any]:
    """Fit nominal (`Fail_near`) OOF-MC `R_base` * Data-SB residual ABCD prediction and Fail_far cross-check (`#250` Q3).

    Round-3 decision: `Fail_far` is NOT part of the statistical model; it is returned strictly
    as a per-SR and per-mass-bin cross-check against nominal `B_nom`.
    User `#250` Q3: every arm and category uses OOF-MC `R_base(m)` times Data-SB residual polynomial,
    with residual order chosen via `select_tf_order_ftest` (`#242`) when `tfmc_order is None`.
    """
    edge, _ = validate_fail_near_min_vsc(fail_near_min_vsc)
    n_sr = data_T_near.shape[0] - 1

    F_near = np.maximum(np.asarray(data_T_near[0], dtype=np.float64) - np.asarray(ewk_T_near[0], dtype=np.float64), 0.0)
    F2_near = np.maximum(np.asarray(data_S2_near[0], dtype=np.float64), 0.0) + np.maximum(np.asarray(ewk_S2_near[0], dtype=np.float64), 0.0)
    if mc_F_near is not None and np.any(np.asarray(mc_F_near) > 0.0):
        used_near = (F_near > 0.0) & (np.asarray(mc_F_near, dtype=np.float64) > 0.0)
    else:
        used_near = F_near > 0.0

    R_pos = _validate_r_base_array(R_base, used_near, F_near.shape[0], context="Fail_near OOF residual TF")
    F_eff_near = F_near * R_pos
    F2_eff_near = F2_near * (R_pos ** 2)

    pass_data_T = np.where(sb_mask[None, :], np.asarray(data_T_near[1:], dtype=np.float64), 0.0)
    pass_data_S2 = np.where(sb_mask[None, :], np.maximum(np.asarray(data_S2_near[1:], dtype=np.float64), 0.0), 0.0)
    pass_ewk_T = np.where(sb_mask[None, :], np.asarray(ewk_T_near[1:], dtype=np.float64), 0.0)
    pass_ewk_S2 = np.where(sb_mask[None, :], np.maximum(np.asarray(ewk_S2_near[1:], dtype=np.float64), 0.0), 0.0)

    A_sr = np.maximum(pass_data_T - pass_ewk_T, 0.0)
    A = A_sr.sum(axis=0)
    A2 = pass_data_S2.sum(axis=0) + pass_ewk_S2.sum(axis=0)

    if tfmc_order is None:
        ftest = select_tf_order_ftest(A, A2, F_eff_near, F2_eff_near, edges, sb_mask, used=used_near)
        chosen_order = int(ftest["chosen_order"])
        tf_near_res = ftest["chosen_fit"]
        tf_ftest_info = {k: v for k, v in ftest.items() if k != "chosen_fit"}
        order_source = "ftest"
    else:
        chosen_order = int(tfmc_order)
        tf_near_res = _fit_tf_masked_np(A, A2, F_eff_near, F2_eff_near, edges, chosen_order, sb_mask, used=used_near)
        tf_ftest_info = None
        order_source = "explicit"

    shape_res_near = np.asarray(tf_near_res["shape"], dtype=np.float64)
    shape_full_near = np.where(used_near, R_pos * shape_res_near, 0.0)
    tf_near = {
        **tf_near_res,
        "shape_residual": shape_res_near,
        "shape": shape_full_near,
        "R_base": R_pos,
        "tf_mode": TF_FORM,
        "residual_order": int(chosen_order),
    }

    fit_mask_near = used_near & sb_mask
    denom_near = float((F_near * shape_full_near)[fit_mask_near].sum())
    if not denom_near > 0.0:
        raise TfAbcdFitError("Fail_near TF fit: zero F * shape denominator in sideband")
    n0_near = np.zeros(n_sr, dtype=np.float64)
    empty_sr_near: list[int] = []
    for r in range(n_sr):
        q_sb = float(A_sr[r, fit_mask_near].sum())
        if q_sb <= 0.0:
            if not allow_zero_sr_qcd:
                raise TfAbcdFitError(f"Fail_near ABCD: SR {r + 1} has non-positive sideband QCD yield ({q_sb})")
            empty_sr_near.append(r + 1)
            n0_near[r] = 0.0
        else:
            n0_near[r] = q_sb / denom_near
    B_nom = n0_near[:, None] * (F_near * shape_full_near)[None, :]

    # Fail_far residual TF fit on the exact same Pass_sideband Data (cross-check only)
    F_far = np.maximum(np.asarray(data_fail_far_T, dtype=np.float64) - np.asarray(ewk_fail_far_T, dtype=np.float64), 0.0)
    F2_far = np.maximum(np.asarray(data_fail_far_S2, dtype=np.float64), 0.0) + np.maximum(np.asarray(ewk_fail_far_S2, dtype=np.float64), 0.0)
    if mc_F_far is not None and np.any(np.asarray(mc_F_far) > 0.0):
        used_far = (F_far > 0.0) & (np.asarray(mc_F_far, dtype=np.float64) > 0.0)
    else:
        used_far = F_far > 0.0

    R_far_src = R_pos if R_base_far is None else R_base_far
    R_far_pos = _validate_r_base_array(R_far_src, used_far, F_far.shape[0], context="Fail_far OOF residual TF")
    tf_far_res = _fit_tf_masked_np(
        A, A2, F_far * R_far_pos, F2_far * (R_far_pos ** 2), edges, chosen_order, sb_mask, used=used_far
    )
    shape_res_far = np.asarray(tf_far_res["shape"], dtype=np.float64)
    shape_full_far = np.where(used_far, R_far_pos * shape_res_far, 0.0)
    tf_far = {
        **tf_far_res,
        "shape_residual": shape_res_far,
        "shape": shape_full_far,
        "R_base": R_far_pos,
        "tf_mode": TF_FORM,
        "residual_order": int(chosen_order),
    }
    fit_mask_far = used_far & sb_mask
    denom_far = float((F_far * shape_full_far)[fit_mask_far].sum())
    if not denom_far > 0.0:
        raise TfAbcdFitError("Fail_far cross-check TF fit: zero F_far * shape denominator in sideband")
    n0_far = np.zeros(n_sr, dtype=np.float64)
    empty_sr_far: list[int] = []
    for r in range(n_sr):
        q_sb = float(A_sr[r, fit_mask_far].sum())
        if q_sb <= 0.0:
            if not allow_zero_sr_qcd:
                raise TfAbcdFitError(f"Fail_far cross-check: SR {r + 1} has non-positive sideband QCD yield ({q_sb})")
            empty_sr_far.append(r + 1)
            n0_far[r] = 0.0
        else:
            n0_far[r] = q_sb / denom_far
    B_far = n0_far[:, None] * (F_far * shape_full_far)[None, :]

    diff = B_far - B_nom
    active = used_near[None, :] & (B_nom > 0.0)
    rel_diff = np.where(active, diff / np.where(B_nom > 0.0, B_nom, 1.0), 0.0)

    per_sr_window: list[dict[str, Any]] = []
    for r in range(n_sr):
        b_nw = float(B_nom[r, window_mask].sum())
        b_fw = float(B_far[r, window_mask].sum())
        dw = b_fw - b_nw
        rw = dw / b_nw if b_nw > 0.0 else 0.0
        act_w = active[r] & window_mask
        act_a = active[r]
        max_w = float(np.max(np.abs(rel_diff[r, act_w]))) if np.any(act_w) else 0.0
        max_a = float(np.max(np.abs(rel_diff[r, act_a]))) if np.any(act_a) else 0.0
        per_sr_window.append(
            {
                "sr": r + 1,
                "B_nom_win": b_nw,
                "B_far_win": b_fw,
                "diff_win": dw,
                "rel_diff_win": rw,
                "max_abs_rel_diff_win_bin": max_w,
                "max_abs_rel_diff_all_bin": max_a,
            }
        )

    crosscheck = {
        "crosscheck_note": "Fail_far cross-check only; NOT in statistical model",
        "tf_mode": TF_FORM,
        "fail_near_min_vsc": float(edge),
        "fail_near_band": [float(edge), 0.10],
        "fail_far_band": [0.0, float(edge)],
        "empty_sr_near": empty_sr_near,
        "empty_sr_far": empty_sr_far,
        "qcd_regions_ok": bool(not empty_sr_near),
        "residual_order": int(chosen_order),
        "tfmc_order": int(chosen_order),
        "tf_near_chi2_ndf": f"{tf_near['chi2']:.3f}/{tf_near['ndf']}",
        "tf_far_chi2_ndf": f"{tf_far['chi2']:.3f}/{tf_far['ndf']}",
        "B_nom": B_nom.tolist(),
        "B_far": B_far.tolist(),
        "diff": diff.tolist(),
        "rel_diff": rel_diff.tolist(),
        "per_sr_window": per_sr_window,
    }

    beta_near = np.asarray(tf_near["coefficients"], dtype=np.float64)
    cov_near = np.asarray(tf_near["covariance"], dtype=np.float64)
    param_err_raw = np.sqrt(np.maximum(np.diag(cov_near), 0.0))
    chi2_val = float(tf_near["chi2"])
    ndf_val = int(tf_near["ndf"])
    chi2_per_ndf = (chi2_val / float(ndf_val)) if ndf_val > 0 else float("nan")
    gof_scale = float(math.sqrt(max(1.0, chi2_per_ndf))) if (ndf_val > 0 and math.isfinite(chi2_per_ndf)) else 1.0
    gof_inflated = bool(ndf_val > 0 and chi2_val > float(ndf_val))
    param_err_infl = param_err_raw * gof_scale

    shape_near = np.asarray(tf_near["shape"], dtype=np.float64)
    win_act = used_near & window_mask
    qcd_f_win_sum = float((F_near * shape_near)[win_act].sum())
    eig_vecs = [np.asarray(e, dtype=np.float64) for e in tf_near.get("eig", [])]
    if qcd_f_win_sum > 0.0 and eig_vecs and np.any(win_act):
        rel_sigma_tf_shape_win_raw = float(
            np.sqrt(sum(float((F_near * shape_near * e)[win_act].sum()) ** 2 for e in eig_vecs)) / qcd_f_win_sum
        )
        max_sigma_ln_shape_win_raw = float(np.max(np.sqrt(sum(e[win_act] ** 2 for e in eig_vecs))))
    else:
        rel_sigma_tf_shape_win_raw = 0.0
        max_sigma_ln_shape_win_raw = 0.0
    rel_sigma_tf_shape_win = rel_sigma_tf_shape_win_raw * gof_scale
    max_sigma_ln_shape_win = max_sigma_ln_shape_win_raw * gof_scale

    rel_sigma_fail_stat_win = (
        float(np.sqrt(float(((shape_near ** 2) * F2_near)[win_act].sum())) / qcd_f_win_sum)
        if (qcd_f_win_sum > 0.0 and np.any(win_act))
        else 0.0
    )
    tf_uncertainty = {
        "tf_mode": TF_FORM,
        "residual_order": int(chosen_order),
        "tfmc_order": int(chosen_order),
        "tfmc_order_source": order_source,
        "chi2": chi2_val,
        "ndf": ndf_val,
        "chi2_per_ndf": chi2_per_ndf,
        "chi2_ndf": f"{chi2_val:.3f}/{ndf_val}",
        "gof_scale": gof_scale,
        "gof_inflated": gof_inflated,
        "likelihood_tfmc_free": True,
        "coefficients": beta_near.tolist(),
        "param_errors_raw": param_err_raw.tolist(),
        "param_errors": param_err_infl.tolist(),
        "rel_sigma_tf_shape_win_raw": rel_sigma_tf_shape_win_raw,
        "max_sigma_ln_shape_win_raw": max_sigma_ln_shape_win_raw,
        "rel_sigma_tf_shape_win": rel_sigma_tf_shape_win,
        "max_sigma_ln_shape_win": max_sigma_ln_shape_win,
        "rel_sigma_fail_stat_win": rel_sigma_fail_stat_win,
        "rel_sigma_tf_total_win_raw": float(np.hypot(rel_sigma_tf_shape_win_raw, rel_sigma_fail_stat_win)),
        "rel_sigma_tf_total_win": float(np.hypot(rel_sigma_tf_shape_win, rel_sigma_fail_stat_win)),
        "tf_ftest": tf_ftest_info,
    }

    return {
        "tf_mode": TF_FORM,
        "R_base": R_pos,
        "used": used_near,
        "used_far": used_far,
        "F_near": F_near,
        "F2_near": F2_near,
        "F_far": F_far,
        "F2_far": F2_far,
        "tf_near": tf_near,
        "tf_far": tf_far,
        "residual_order": int(chosen_order),
        "tfmc_order": int(chosen_order),
        "tf_ftest": tf_ftest_info,
        "n0_near": n0_near,
        "n0_far": n0_far,
        "B_nom": B_nom,
        "B_far": B_far,
        "empty_sr_near": empty_sr_near,
        "empty_sr_far": empty_sr_far,
        "qcd_regions_ok": bool(not empty_sr_near),
        "crosscheck": crosscheck,
        "tf_uncertainty": tf_uncertainty,
    }


# --------------------------------------------------------------------------- Reference Syst Entry Builders


def _build_updown_sample_entry(
    syst: str,
    pass_nom: tuple[np.ndarray, np.ndarray],
    pass_up: tuple[np.ndarray, np.ndarray],
    pass_down: tuple[np.ndarray, np.ndarray],
    sr_ids: Sequence[int],
    *,
    min_region_events: int = MIN_REGION_EVENTS,
    edges: np.ndarray = MASS_EDGES,
    window_bins: tuple[int, ...] = WINDOW_BINS,
) -> dict[str, Any] | None:
    """Build per-sample `*_syst_yields` entry using `vvv.stats.systematics.updown_entry`.

    `pass_nom`, `pass_up`, `pass_down` are `(yield_arr, sumw2_arr)` of shape `[K+1, J]`, where
    row `0` holds unassigned Pass (`fit_vsc >= 0.10` outside SRs) and rows `1..K` hold SR `1..K`.
    """
    y_nom, v_nom = pass_nom
    y_up, v_up = pass_up
    y_dn, v_dn = pass_down
    win = np.asarray(window_bins, dtype=np.int64)
    all_j = np.arange(len(edges) - 1, dtype=np.int64)
    sr_nonzero = bool(np.any(y_nom[1:, all_j] != 0.0))
    incl_sum = float(y_nom[:, all_j].sum())
    if not (incl_sum > 0.0 or sr_nonzero):
        return None
    incl_bins = win if float(y_nom[:, win].sum()) > 0.0 else all_j
    incl_nom = (float(y_nom[:, incl_bins].sum()), float(v_nom[:, incl_bins].sum()))
    incl_up = (float(y_up[:, incl_bins].sum()), float(v_up[:, incl_bins].sum()))
    incl_dn = (float(y_dn[:, incl_bins].sum()), float(v_dn[:, incl_bins].sum()))
    up_key, down_key = ("pu_up", "pu_down") if syst == "pileup" else (f"{syst}_up", f"{syst}_down")

    if incl_nom[0] > 0.0:
        incl = ref_systs.updown_entry(syst, incl_nom, incl_up, incl_dn, 1.0, up_key, down_key, min_events=min_region_events)
    else:
        w_i, w2_i = incl_nom
        ne_i = ref_systs.n_eff(w_i, w2_i)
        incl = {
            "nom_sum": w_i,
            "n_events": int(round(ne_i)),
            up_key: float("nan"),
            down_key: float("nan"),
            "nonpositive_nominal": True,
            "n_eff": ne_i,
            "yield": w_i,
            "sumw2": w2_i,
            f"yield_{up_key}": float(incl_up[0]),
            f"yield_{down_key}": float(incl_dn[0]),
            f"sumw2_{up_key}": float(incl_up[1]),
            f"sumw2_{down_key}": float(incl_dn[1]),
        }

    def _tag_nonpos_updown(d: dict[str, Any]) -> dict[str, Any]:
        if incl_nom[0] <= 0.0 and not float(d.get("nom_sum", 0.0)) > 0.0:
            d[up_key] = float("nan")
            d[down_key] = float("nan")
            d["nonpositive_nominal"] = True
        return d

    entry = dict(incl)
    regions: dict[str, Any] = {}
    for k, sr_id in enumerate(sr_ids):
        r = k + 1
        win_entry = _tag_nonpos_updown(
            ref_systs.updown_entry(
                syst,
                (float(y_nom[r, win].sum()), float(v_nom[r, win].sum())),
                (float(y_up[r, win].sum()), float(v_up[r, win].sum())),
                (float(y_dn[r, win].sum()), float(v_dn[r, win].sum())),
                1.0,
                up_key,
                down_key,
                fallback=incl,
                flag="fallback_to_inclusive",
                min_events=min_region_events,
            )
        )
        mr_entry = _tag_nonpos_updown(
            ref_systs.updown_entry(
                syst,
                (float(y_nom[r, all_j].sum()), float(v_nom[r, all_j].sum())),
                (float(y_up[r, all_j].sum()), float(v_up[r, all_j].sum())),
                (float(y_dn[r, all_j].sum()), float(v_dn[r, all_j].sum())),
                1.0,
                up_key,
                down_key,
                fallback=incl,
                flag="fallback_to_inclusive",
                min_events=min_region_events,
            )
        )
        bins_list = [
            _tag_nonpos_updown(
                ref_systs.updown_entry(
                    syst,
                    (float(y_nom[r, j]), float(v_nom[r, j])),
                    (float(y_up[r, j]), float(v_up[r, j])),
                    (float(y_dn[r, j]), float(v_dn[r, j])),
                    1.0,
                    up_key,
                    down_key,
                    fallback=mr_entry,
                    flag="fallback_to_mass_range",
                    min_events=min_region_events,
                )
            )
            for j in range(len(edges) - 1)
        ]
        win_entry["mass_range"] = mr_entry
        win_entry["mass_bins"] = bins_list
        regions[str(sr_id)] = win_entry

    entry["regions"] = regions
    entry["mass_fit"] = {"edges": [float(e) for e in edges]}
    entry["min_region_events"] = int(min_region_events)
    return entry


def _build_theory_sample_entry(
    pass_nom: tuple[np.ndarray, np.ndarray],
    th_members: dict[str, tuple[np.ndarray, np.ndarray] | None],
    sr_ids: Sequence[int],
    *,
    min_region_events: int = MIN_REGION_EVENTS,
    pdf_method: str = "hessian_symmetric",
    edges: np.ndarray = MASS_EDGES,
    window_bins: tuple[int, ...] = WINDOW_BINS,
) -> dict[str, Any] | None:
    """Build per-sample `theory_syst_yields` entry using `vvv.stats.systematics.theory_entry`."""
    y_nom, v_nom = pass_nom
    win = np.asarray(window_bins, dtype=np.int64)
    all_j = np.arange(len(edges) - 1, dtype=np.int64)
    sr_nonzero = bool(np.any(y_nom[1:, all_j] != 0.0))
    incl_sum = float(y_nom[:, all_j].sum())
    if not (incl_sum > 0.0 or sr_nonzero):
        return None
    incl_bins = win if float(y_nom[:, win].sum()) > 0.0 else all_j
    incl_nom = (float(y_nom[:, incl_bins].sum()), float(v_nom[:, incl_bins].sum()))

    def _slice_members(reg_sel: Any, bin_sel: Any) -> dict[str, tuple[np.ndarray, np.ndarray] | None]:
        out: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        for k in ("pdf", "scale", "ps", "alphas"):
            val = th_members.get(k)
            if val is None:
                out[k] = None
            else:
                ys, vs = val  # [K+1, M, J]
                sub_y = ys[reg_sel][..., bin_sel]
                sub_v = vs[reg_sel][..., bin_sel]
                if sub_y.ndim == 3:
                    out[k] = (sub_y.sum(axis=(0, 2)), sub_v.sum(axis=(0, 2)))
                elif sub_y.ndim == 2:
                    out[k] = (sub_y.sum(axis=1), sub_v.sum(axis=1))
                else:
                    out[k] = (sub_y, sub_v)
        return out

    all_reg = np.arange(y_nom.shape[0], dtype=np.int64)
    incl_members = _slice_members(all_reg, incl_bins)

    if incl_nom[0] > 0.0:
        incl = ref_systs.theory_entry(
            incl_nom,
            incl_members,
            1.0,
            pdf_method,
            min_events=min_region_events,
        )
    else:
        w_i, w2_i = incl_nom
        ne_i = ref_systs.n_eff(w_i, w2_i)
        incl = {
            "n_events": int(round(ne_i)),
            "nom_sum": w_i,
            "generator_normalised": True,
            "pdf_method": pdf_method,
            "pdf_alphas_unc": float("nan"),
            "alphas_available": incl_members.get("alphas") is not None,
            "pdf_up": float("nan"),
            "pdf_down": float("nan"),
            "pdf_central": float("nan"),
            "scale_up": float("nan"),
            "scale_down": float("nan"),
            "ps_isr_up": float("nan"),
            "ps_isr_down": float("nan"),
            "ps_fsr_up": float("nan"),
            "ps_fsr_down": float("nan"),
            "nonpositive_nominal": True,
            "n_eff": ne_i,
            "yield": w_i,
            "sumw2": w2_i,
        }
        for key in ("pdf", "scale", "ps", "alphas"):
            if incl_members.get(key) is None:
                continue
            incl[f"yield_{key}"] = np.asarray(incl_members[key][0], dtype=np.float64).tolist()
            incl[f"sumw2_{key}"] = np.asarray(incl_members[key][1], dtype=np.float64).tolist()

    def _tag_nonpos_theory(d: dict[str, Any]) -> dict[str, Any]:
        if incl_nom[0] <= 0.0 and not float(d.get("nom_sum", 0.0)) > 0.0:
            for rf in (
                "pdf_alphas_unc",
                "pdf_up",
                "pdf_down",
                "pdf_central",
                "scale_up",
                "scale_down",
                "ps_isr_up",
                "ps_isr_down",
                "ps_fsr_up",
                "ps_fsr_down",
            ):
                d[rf] = float("nan")
            d["nonpositive_nominal"] = True
        return d

    entry = dict(incl)
    regions: dict[str, Any] = {}
    for k, sr_id in enumerate(sr_ids):
        r = k + 1
        win_entry = _tag_nonpos_theory(
            ref_systs.theory_entry(
                (float(y_nom[r, win].sum()), float(v_nom[r, win].sum())),
                _slice_members(r, win),
                1.0,
                pdf_method,
                fallback=incl,
                flag="fallback_to_inclusive",
                min_events=min_region_events,
            )
        )
        mr_entry = _tag_nonpos_theory(
            ref_systs.theory_entry(
                (float(y_nom[r, all_j].sum()), float(v_nom[r, all_j].sum())),
                _slice_members(r, all_j),
                1.0,
                pdf_method,
                fallback=incl,
                flag="fallback_to_inclusive",
                min_events=min_region_events,
            )
        )
        bins_list = [
            _tag_nonpos_theory(
                ref_systs.theory_entry(
                    (float(y_nom[r, j]), float(v_nom[r, j])),
                    _slice_members(r, j),
                    1.0,
                    pdf_method,
                    fallback=mr_entry,
                    flag="fallback_to_mass_range",
                    min_events=min_region_events,
                )
            )
            for j in range(len(edges) - 1)
        ]
        win_entry["mass_range"] = mr_entry
        win_entry["mass_bins"] = bins_list
        regions[str(sr_id)] = win_entry

    entry["regions"] = regions
    entry["mass_fit"] = {"edges": [float(e) for e in edges]}
    entry["min_region_events"] = int(min_region_events)
    return entry


def compute_merged_lnn_kappas_for_category(
    cat_name: str,
    n_sr: int,
    sample_names: Sequence[str],
    sample_proc_stat: np.ndarray,
    pass_sample_y: np.ndarray,
    syst_entries_by_sample: dict[str, dict[str, Any]],
    vv_smoothed_pass: tuple[np.ndarray, np.ndarray] | None,
    vv_norm_error: np.ndarray | None,
    xsec_unc_by_sample: dict[str, float],
    used_mask: np.ndarray,
    enabled_nuisances: Sequence[str],
    *,
    qcd_nc_delta: Sequence[float] | None = None,
    lumi_unc: float = LUMI_UNC,
    trigger_unc: float = TRIGGER_UNC,
    min_region_events: int = MIN_REGION_EVENTS,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute Combine-exact per-(lnN, proc, region, m_bin) kappa arrays for one category.

    Also builds the `vvv.stats.datacards.SampleSums` map so `v26_combine_eval.py` writes
    identical kappas into `*_syst_yields.json` and `datacard.txt`.
    """
    enabled = set(_validate_enabled_nuisances(enabled_nuisances))
    n_reg = n_sr + 1
    j_bins = N_MASS_BINS
    sr_ids = list(range(1, n_sr + 1))

    # Build SampleInfo & member sample lists matching datacards.py (excluding QCD from MC Pass)
    sample_info: dict[str, ref_datacards.SampleInfo] = {}
    members_of: dict[int, list[str]] = {p: [] for p in range(STAT_QCD)}
    for s_idx, sname in enumerate(sample_names):
        sp = int(sample_proc_stat[s_idx])
        if sp == STAT_QCD:
            continue
        is_sig = sp == STAT_SIGNAL
        sample_info[sname] = ref_datacards.SampleInfo(sname, True, is_sig, True)
        members_of[sp].append(sname)

    # Effective Pass yields in SR 1..K (with VV smoothed if enabled)
    T_eff = np.zeros((5, n_reg, j_bins), dtype=np.float64)
    for s_idx, sname in enumerate(sample_names):
        sp = int(sample_proc_stat[s_idx])
        if sp < STAT_QCD:
            T_eff[sp, 1:] += np.maximum(pass_sample_y[s_idx, 1:], 0.0)
    if vv_smoothed_pass is not None:
        T_eff[STAT_VV, 1:] = np.maximum(vv_smoothed_pass[0], 0.0)

    lnn_names: list[str] = []
    kup_list: list[np.ndarray] = []
    kdn_list: list[np.ndarray] = []
    fallback_stats: dict[str, Any] = {}
    kappa_summary: dict[str, Any] = {}

    def _append_nuisance(name: str, ku: np.ndarray, kd: np.ndarray) -> None:
        lnn_names.append(name)
        kup_list.append(ku)
        kdn_list.append(kd)
        mask_active = (ku != 1.0) | (kd != 1.0)
        if np.any(mask_active):
            kappa_summary[name] = {
                "min_up": float(np.min(ku[mask_active])),
                "max_up": float(np.max(ku[mask_active])),
                "min_down": float(np.min(kd[mask_active])),
                "max_down": float(np.max(kd[mask_active])),
                "n_active_cells": int(np.sum(mask_active)),
            }
        else:
            kappa_summary[name] = {"min_up": 1.0, "max_up": 1.0, "min_down": 1.0, "max_down": 1.0, "n_active_cells": 0}

    mc_active = np.zeros((5, n_reg, j_bins), dtype=bool)
    for p in range(STAT_QCD):
        for r in range(1, n_reg):
            for j in range(j_bins):
                if used_mask[j] and T_eff[p, r, j] > 0.0:
                    mc_active[p, r, j] = True

    if "lumi" in enabled:
        ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
        kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
        ku[mc_active] = 1.0 + float(lumi_unc)
        kd[mc_active] = 1.0 / (1.0 + float(lumi_unc))
        _append_nuisance("lumi", ku, kd)

    if "trigger" in enabled:
        ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
        kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
        ku[mc_active] = 1.0 + float(trigger_unc)
        kd[mc_active] = 1.0 / (1.0 + float(trigger_unc))
        _append_nuisance("trigger", ku, kd)

    if "xsec" in enabled:
        proc_names_xsec = {STAT_TOP: "bkg_top", STAT_VV: "bkg_vv", STAT_VJETS: "bkg_vjets"}
        for p in (STAT_TOP, STAT_VV, STAT_VJETS):
            ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
            kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
            is_smoothed_vv = (p == STAT_VV) and (vv_smoothed_pass is not None)
            for r in range(1, n_reg):
                for j in range(j_bins):
                    if not mc_active[p, r, j]:
                        continue
                    tot = 0.0
                    weighted = 0.0
                    for sname in members_of[p]:
                        s_idx = sample_names.index(sname)
                        if is_smoothed_vv:
                            y_s = float(np.sum(np.where(used_mask, pass_sample_y[s_idx, r], 0.0)))
                        else:
                            y_s = float(pass_sample_y[s_idx, r, j])
                        if not y_s > 0.0:
                            continue
                        tot += y_s
                        weighted += y_s * float(xsec_unc_by_sample[sname])
                    if tot > 0.0 and weighted > 0.0:
                        k_val = 1.0 + weighted / tot
                        ku[p, r, j] = k_val
                        kd[p, r, j] = 1.0 / k_val
            _append_nuisance(f"xsec_{proc_names_xsec[p]}", ku, kd)

    if "mcnorm" in enabled and vv_norm_error is not None:
        for k in range(n_sr):
            err = float(vv_norm_error[k])
            if not err > 0.0:
                continue
            ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
            kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
            r = k + 1
            for j in range(j_bins):
                if mc_active[STAT_VV, r, j]:
                    ku[STAT_VV, r, j] = 1.0 + err
                    kd[STAT_VV, r, j] = 1.0 / (1.0 + err)
            _append_nuisance(f"mcnorm_sr{sr_ids[k]}_bkg_vv", ku, kd)

    if "qcd_nc" in enabled:
        if qcd_nc_delta is None or len(qcd_nc_delta) != n_sr:
            raise ValueError(
                f"Nuisance 'qcd_nc' is enabled for {cat_name} (n_sr={n_sr}), "
                f"but qcd_nc_delta={qcd_nc_delta!r} is missing or mismatched"
            )
        for k in range(n_sr):
            d_nc = float(qcd_nc_delta[k])
            if not math.isfinite(d_nc) or d_nc < 0.0:
                raise ValueError(f"Invalid qcd_nc_delta[{k}]={d_nc!r} for {cat_name}")
            if not d_nc > 0.0:
                continue
            ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
            kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
            r = k + 1
            for j in WINDOW_BINS:
                if used_mask[j]:
                    ku[STAT_QCD, r, j] = 1.0 + d_nc
                    kd[STAT_QCD, r, j] = 1.0 / (1.0 + d_nc)
            _append_nuisance(f"qcd_nc_{cat_name}_sr{sr_ids[k]}", ku, kd)

    # Ratio nuisances via exact datacards.load_syst_sums + datacards.process_kappa
    ratio_cfg_map = {
        "theory_pdf": ("theory", ref_datacards.RATIO_SPECS[0]),
        "theory_scale": ("theory", ref_datacards.RATIO_SPECS[1]),
        "theory_ps_isr": ("theory", ref_datacards.RATIO_SPECS[2]),
        "theory_ps_fsr": ("theory", ref_datacards.RATIO_SPECS[3]),
        "pileup": ("pileup", ref_datacards.RATIO_SPECS[4]),
        "jes": ("jes", ref_datacards.RATIO_SPECS[5]),
        "jer": ("jer", ref_datacards.RATIO_SPECS[6]),
        "jms": ("jms", ref_datacards.RATIO_SPECS[7]),
        "jmr": ("jmr", ref_datacards.RATIO_SPECS[8]),
    }

    parsed_sums_cache: dict[str, dict[str, dict[str, ref_datacards.SampleSums]]] = {}
    sample_idx_lookup = {s: i for i, s in enumerate(sample_names)}

    for nuis_name, (syst_key, spec) in ratio_cfg_map.items():
        if nuis_name not in enabled:
            continue
        if syst_key not in syst_entries_by_sample:
            raise RuntimeError(f"Nuisance '{nuis_name}' is enabled but '{syst_key}' inputs are missing")
        if nuis_name not in parsed_sums_cache:
            payload = {sname: {cat_name: entry} for sname, entry in syst_entries_by_sample[syst_key].items()}
            parsed_sums_cache[nuis_name] = ref_datacards.load_syst_sums(payload, spec, f"<inmem:{syst_key}>")
        sums = parsed_sums_cache[nuis_name]
        count = ref_datacards.FallbackCount()

        if nuis_name == "theory_scale":
            proc_tags = {STAT_SIGNAL: "signal", STAT_TOP: "bkg_top", STAT_VV: "bkg_vv", STAT_VJETS: "bkg_vjets"}
            for p in range(STAT_QCD):
                ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
                kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
                for r in range(1, n_reg):
                    for j in range(j_bins):
                        if not mc_active[p, r, j]:
                            continue
                        k_obj = ref_datacards.process_kappa(
                            spec,
                            sums,
                            cat_name,
                            proc_tags[p],
                            members_of[p],
                            sample_info,
                            lambda s, r_=r, j_=j: float(pass_sample_y[sample_idx_lookup[s], r_, j_]) if s in sample_idx_lookup else 0.0,
                            float(T_eff[p, r, j]),
                            "mass_bin",
                            sr_ids[r - 1],
                            j,
                            count,
                        )
                        if k_obj.active:
                            ku[p, r, j] = float(k_obj.up)
                            kd[p, r, j] = float(k_obj.down)
                _append_nuisance(f"theory_scale_{proc_tags[p]}", ku, kd)
        else:
            proc_tags = {STAT_SIGNAL: "signal", STAT_TOP: "bkg_top", STAT_VV: "bkg_vv", STAT_VJETS: "bkg_vjets"}
            ku = np.ones((5, n_reg, j_bins), dtype=np.float64)
            kd = np.ones((5, n_reg, j_bins), dtype=np.float64)
            for p in range(STAT_QCD):
                for r in range(1, n_reg):
                    for j in range(j_bins):
                        if not mc_active[p, r, j]:
                            continue
                        k_obj = ref_datacards.process_kappa(
                            spec,
                            sums,
                            cat_name,
                            proc_tags[p],
                            members_of[p],
                            sample_info,
                            lambda s, r_=r, j_=j: float(pass_sample_y[sample_idx_lookup[s], r_, j_]) if s in sample_idx_lookup else 0.0,
                            float(T_eff[p, r, j]),
                            "mass_bin",
                            sr_ids[r - 1],
                            j,
                            count,
                        )
                        if k_obj.active:
                            ku[p, r, j] = float(k_obj.up)
                            kd[p, r, j] = float(k_obj.down)
            _append_nuisance(nuis_name, ku, kd)

        fallback_stats[nuis_name] = {
            "cells": int(count.cells),
            "fit_range": int(count.fit_range),
            "inclusive": int(count.inclusive),
        }

    if lnn_names:
        kappa_up = np.stack(kup_list, axis=0)
        kappa_down = np.stack(kdn_list, axis=0)
    else:
        kappa_up = np.ones((0, 5, n_reg, j_bins), dtype=np.float64)
        kappa_down = np.ones((0, 5, n_reg, j_bins), dtype=np.float64)

    return lnn_names, kappa_up, kappa_down, {
        "fallback_counts": fallback_stats,
        "kappa_summary": kappa_summary,
    }


# --------------------------------------------------------------------------- Discrete Template Builder


def _assert_subband_edges_in_npz(zp: Any, npz_path: Path) -> None:
    if "fail_subband_edges" not in zp.files:
        raise ValueError(
            f"{npz_path} is missing 'fail_subband_edges' and 'fail_subbands_*'; rebuild with Round-3 sub-bands."
        )
    edges = np.asarray(zp["fail_subband_edges"], dtype=np.float64)
    if edges.shape != (len(FAIL_SUBBAND_EDGES),) or not np.allclose(edges, FAIL_SUBBAND_EDGES, atol=1e-12):
        raise ValueError(f"Unexpected fail_subband_edges={edges.tolist()} in {npz_path}")


def _read_fail_hists_for_folds(
    fail_npz_path: Path,
    folds: Sequence[int],
    fit_var: str,
    sample_proc_stat: np.ndarray,
    exposure: float,
    *,
    fail_near_min_vsc: float = FAIL_NEAR_VSC_MIN,
    use_mreg_proxy: bool = False,
) -> dict[str, Any]:
    """Read MC `Fail_near` (`[edge, 0.10)`) and `Fail_far` (`[0, edge)`) histograms from sub-bands."""
    _, split_idx = validate_fail_near_min_vsc(fail_near_min_vsc)
    f_arr = np.asarray(folds, dtype=np.int64)
    expo = float(exposure)
    with np.load(fail_npz_path, allow_pickle=False) as zp:
        _assert_subband_edges_in_npz(zp, fail_npz_path)
        if fit_var == "m_reg_w2p" and use_mreg_proxy and "fail_subbands_mreg_proxy_yield_w" in zp.files:
            vkey = "mreg_proxy"
            used_proxy_fail_hists = True
        else:
            vkey = "msd" if fit_var == "m_sd" else "mreg"
            used_proxy_fail_hists = False
        sub_cnt = zp[f"fail_subbands_{vkey}_counts"][:, :, :, f_arr, :].sum(axis=3)  # [S, 5_sb, 5_ch, J]
        sub_y_folds = zp[f"fail_subbands_{vkey}_yield_w"][:, :, :, f_arr, :] * expo  # [S, 5_sb, 5_ch, K_f, J]
        sub_y = sub_y_folds.sum(axis=3)
        sub_v = zp[f"fail_subbands_{vkey}_var_w2"][:, :, :, f_arr, :].sum(axis=3) * (expo ** 2)
        qcd_mask_l = sample_proc_stat == STAT_QCD
        fn_y_qcd_by_fold = (
            sub_y_folds[qcd_mask_l][:, split_idx:, :, :, :].sum(axis=(0, 1)).transpose(1, 0, 2)
        )  # [K_f, 5_ch, J]
        pu_up_k = f"fail_subbands_{vkey}_yield_pu_up"
        pu_dn_k = f"fail_subbands_{vkey}_yield_pu_down"
        pu_up = (zp[pu_up_k][:, split_idx:, :, f_arr, :].sum(axis=(1, 3)) * expo) if pu_up_k in zp.files else None
        pu_dn = (zp[pu_dn_k][:, split_idx:, :, f_arr, :].sum(axis=(1, 3)) * expo) if pu_dn_k in zp.files else None
    return {
        "folds": [int(f) for f in folds],
        "fn_cnt_samp": sub_cnt[:, split_idx:, :, :].sum(axis=1),
        "ff_cnt_samp": sub_cnt[:, :split_idx, :, :].sum(axis=1),
        "fn_y_samp": sub_y[:, split_idx:, :, :].sum(axis=1),
        "fn_v_samp": sub_v[:, split_idx:, :, :].sum(axis=1),
        "fn_y_qcd_by_fold": fn_y_qcd_by_fold,
        "ff_y_samp": sub_y[:, :split_idx, :, :].sum(axis=1),
        "ff_v_samp": sub_v[:, :split_idx, :, :].sum(axis=1),
        "pu_up": pu_up,
        "pu_dn": pu_dn,
        "used_proxy_fail_hists": used_proxy_fail_hists,
    }


def _read_data_fail_hists_for_folds(
    fail_npz_path: Path,
    folds: Sequence[int],
    *,
    fail_near_min_vsc: float = FAIL_NEAR_VSC_MIN,
) -> dict[str, np.ndarray]:
    """Read Data `Fail_near` (`[edge, 0.10)`) and `Fail_far` (`[0, edge)`) histograms from sub-bands."""
    _, split_idx = validate_fail_near_min_vsc(fail_near_min_vsc)
    f_arr = np.asarray(folds, dtype=np.int64)
    with np.load(fail_npz_path, allow_pickle=False) as zd:
        _assert_subband_edges_in_npz(zd, fail_npz_path)
        sub_cnt = zd["fail_subbands_counts"][:, :, f_arr, :].sum(axis=2)  # [5_sb, 5_ch, J]
        sub_y = zd["fail_subbands_yield_raw"][:, :, f_arr, :].sum(axis=2)
    return {
        "d_fn_cnt_ch": sub_cnt[split_idx:].sum(axis=0),
        "d_ff_cnt_ch": sub_cnt[:split_idx].sum(axis=0),
        "d_fn_raw_ch": sub_y[split_idx:].sum(axis=0),
        "d_ff_raw_ch": sub_y[:split_idx].sum(axis=0),
    }


def _accumulate_pass_for_multi_checkpoints(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    fit_var: str,
    split_mode: str,
    intervals_by_ckpt: Sequence[dict[str, list[tuple[float, float]]]],
    folds: Sequence[int],
    exposure: float,
    data_folds: Sequence[int] | None = None,
    data_exposure: float | None = None,
    exclude_folds: Sequence[int] = (),
    need_complementary_oof: bool | None = None,
    variance_mode: str = "projected_run3",
    enabled_nuisances: Sequence[str] = ALL_15_NUISANCES,
    allow_dev_pilot: bool = False,
    xsec_unc_json: str | Path = DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> list[dict[str, Any]]:
    """Stream MC nominal/theory/jet variations and Data Pass_sb ONCE for one or more interval sets.

    Identical per-category intervals across checkpoints share one accumulator dictionary,
    so single-checkpoint callers incur zero extra memory or CPU work.
    """
    if not intervals_by_ckpt:
        raise ValueError("intervals_by_ckpt must be non-empty")
    if variance_mode not in ("projected_run3", "scaled_current"):
        raise ValueError(f"Unsupported variance_mode {variance_mode!r}")
    active_var = validate_data_fit_var(fit_var)
    enabled_list = _validate_enabled_nuisances(enabled_nuisances)
    fold_list = sorted({int(f) for f in folds})
    if not fold_list or any(f < 0 or f > 4 for f in fold_list):
        raise ValueError(f"Invalid folds {folds}")
    d_fold_list = fold_list if data_folds is None else sorted({int(f) for f in data_folds})
    if not d_fold_list or any(f < 0 or f > 4 for f in d_fold_list):
        raise ValueError(f"Invalid data_folds {data_folds}")
    excl_set = {int(f) for f in exclude_folds}
    if excl_set & set(fold_list):
        raise ValueError(f"exclude_folds={sorted(excl_set)} overlaps MC folds={fold_list}")
    if excl_set & set(d_fold_list):
        raise ValueError(f"exclude_folds={sorted(excl_set)} overlaps data_folds={d_fold_list}")
    fold_to_pos = {int(f): idx for idx, f in enumerate(fold_list)}
    want_comp = (len(fold_list) == 1) if need_complementary_oof is None else bool(need_complementary_oof)
    comp_folds = [g for g in range(5) if (g not in fold_to_pos) and (g not in excl_set)] if want_comp else []
    comp_expo = (5.0 / float(len(comp_folds))) if comp_folds else 0.0

    mc_mf = load_and_validate_mc_manifest(mc_cache_dir, allow_dev_pilot=allow_dev_pilot)
    pre_mf, sco_mf, data_scale_255, scale_info = load_and_validate_data_manifests(
        data_prepass_dir,
        data_scored_dir,
        active_var,
        allow_dev_pilot=allow_dev_pilot,
        data_tasks_json=data_tasks_json,
    )

    cat_map = get_category_channel_map(split_mode)
    ch_to_cat = {}
    for cat_idx, (cat_name, ch_ids) in enumerate(cat_map):
        for k_idx, iv_map in enumerate(intervals_by_ckpt):
            if cat_name not in iv_map:
                raise KeyError(f"Missing intervals for category {cat_name!r} at checkpoint {k_idx}")
        for cid in ch_ids:
            ch_to_cat[int(cid)] = cat_idx

    sample_names = list(mc_mf["sample_names"])
    n_samples = len(sample_names)
    proc_ids_by_sample = np.asarray(mc_mf["proc_ids_by_sample"], dtype=np.int8)
    sample_proc_stat = MC_GROUP_TO_STAT_PROC[proc_ids_by_sample]
    xsec_patterns, xsec_by_sample = load_xsec_unc_map(sample_names, xsec_unc_json=xsec_unc_json)

    enabled = set(enabled_list)
    need_theory = any(n in enabled for n in ("theory_pdf", "theory_scale", "theory_ps_isr", "theory_ps_fsr"))
    need_pu = "pileup" in enabled
    req_jet_vars = [v for v in JET_VARIATIONS if v.rsplit("_", 1)[0] in enabled]
    for jv in req_jet_vars:
        if jv not in mc_mf["parquet_paths_by_var"]:
            raise RuntimeError(f"Jet variation '{jv}' is enabled but missing from MC cache {mc_cache_dir}")

    labels, proxy_meta = _build_labels_and_proxy_meta(active_var, enabled_list, mc_mf, jms_jmr_json)
    is_buffered = bool(mc_mf.get("mreg_proxy_pool_buffered", False))
    need_any_mreg_proxy = (active_var == "m_reg_w2p") and any(jv in MREG_PROXY_JMS_JMR_VARIATIONS for jv in req_jet_vars)
    proxy_params = load_jms_jmr_proxy_params(jms_jmr_json) if need_any_mreg_proxy else None
    sample_hash_lut = sample_names_to_u64_table(sample_names) if need_any_mreg_proxy else None

    task_meta_by_tid, sample_norm = load_prod_meta_index(prod_out)
    weight_255_by_sample = {s: float(sample_norm[s]["weight_255_scale"]) for s in sample_names}

    # Deduplicate per-category intervals across checkpoints for exact shared accumulation
    unique_cd_by_cat: dict[str, list[dict[str, Any]]] = {c: [] for c, _ in cat_map}
    sig_to_uidx: dict[str, dict[tuple[tuple[float, float], ...], int]] = {c: {} for c, _ in cat_map}
    ckpt_cat_uidx: list[dict[str, int]] = []
    for iv_map in intervals_by_ckpt:
        c_map_i: dict[str, int] = {}
        for cat_name, _ in cat_map:
            ivs = iv_map[cat_name]
            sig = tuple((float(a), float(b)) for a, b in ivs)
            if sig not in sig_to_uidx[cat_name]:
                n_sr = len(ivs)
                n_reg = n_sr + 1
                sig_to_uidx[cat_name][sig] = len(unique_cd_by_cat[cat_name])
                unique_cd_by_cat[cat_name].append(
                    {
                        "n_sr": n_sr,
                        "intervals": list(ivs),
                        "loose_intervals": loosen_intervals(ivs, SMOOTH_VV_FACTOR),
                        "pass_sample_y": np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64),
                        "pass_sample_v": np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64),
                        "pass_qcd_by_fold": np.zeros((len(fold_list), n_sr, N_MASS_BINS), dtype=np.float64),
                        "comp_qcd_pass_y": np.zeros((n_sr, N_MASS_BINS), dtype=np.float64),
                        "comp_qcd_pass_v": np.zeros((n_sr, N_MASS_BINS), dtype=np.float64),
                        "pass_pu_up_y": np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64),
                        "pass_pu_up_v": np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64),
                        "pass_pu_dn_y": np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64),
                        "pass_pu_dn_v": np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64),
                        "pass_jet_y": {jv: np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64) for jv in req_jet_vars},
                        "pass_jet_v": {jv: np.zeros((n_samples, n_reg, N_MASS_BINS), dtype=np.float64) for jv in req_jet_vars},
                        "th_pdf_y": np.zeros((n_samples, n_reg, 101, N_MASS_BINS), dtype=np.float64),
                        "th_pdf_v": np.zeros((n_samples, n_reg, 101, N_MASS_BINS), dtype=np.float64),
                        "th_scale_y": np.zeros((n_samples, n_reg, 9, N_MASS_BINS), dtype=np.float64),
                        "th_scale_v": np.zeros((n_samples, n_reg, 9, N_MASS_BINS), dtype=np.float64),
                        "th_ps_y": np.zeros((n_samples, n_reg, 4, N_MASS_BINS), dtype=np.float64),
                        "th_ps_v": np.zeros((n_samples, n_reg, 4, N_MASS_BINS), dtype=np.float64),
                        "th_alphas_y": np.zeros((n_samples, n_reg, 2, N_MASS_BINS), dtype=np.float64),
                        "th_alphas_v": np.zeros((n_samples, n_reg, 2, N_MASS_BINS), dtype=np.float64),
                        "sample_has_alphas": np.ones(n_samples, dtype=bool),
                        "vv_loose_y": np.zeros((n_sr, N_MASS_BINS), dtype=np.float64),
                        "vv_loose_v": np.zeros((n_sr, N_MASS_BINS), dtype=np.float64),
                        "n_raw_qcd_pk": np.zeros(n_sr, dtype=np.int64),
                        "data_pass_sb_T": np.zeros((n_sr, N_MASS_BINS), dtype=np.float64),
                        "data_pass_sb_S2": np.zeros((n_sr, N_MASS_BINS), dtype=np.float64),
                        "data_pass_sb_cnt": np.zeros((n_sr, N_MASS_BINS), dtype=np.int64),
                        "n_raw_data_sb": np.zeros(n_sr, dtype=np.int64),
                    }
                )
            c_map_i[cat_name] = sig_to_uidx[cat_name][sig]
        ckpt_cat_uidx.append(c_map_i)

    m_col = "m_sd" if active_var == "m_sd" else "m_reg"
    mbin_col = "m_sd_bin" if active_var == "m_sd" else "m_reg_bin"
    expo = float(exposure)
    d_expo = expo if data_exposure is None else float(data_exposure)

    # 1. Stream nominal MC cache
    t_tpl0 = time.monotonic()
    nom_cols = ["sig_logit", m_col, mbin_col, "w_255", "w_base_sq", "fold", "ch_id", "proc_id", "sample_id", "task_id", "row_idx", "event"]
    if need_pu:
        nom_cols.extend(["pu_ratio_up", "pu_ratio_down"])

    ch_to_cat_arr = np.full(5, -1, dtype=np.int64)
    for c_idx, (_, ch_ids) in enumerate(cat_map):
        for cid in ch_ids:
            ch_to_cat_arr[int(cid)] = c_idx

    th_cache_tpl: dict[int, tuple[pa.Table, bool]] = {}
    fold_pos_lut = np.full(8, -1, dtype=np.int64)
    for fi, fp in fold_to_pos.items():
        fold_pos_lut[fi] = fp
    in_comp_lut = np.zeros(8, dtype=bool)
    for cf in comp_folds:
        in_comp_lut[int(cf)] = True

    for pq_str in mc_mf["parquet_paths_by_var"]["nominal"]:
        pf = pq.ParquetFile(pq_str)
        for batch in pf.iter_batches(batch_size=200_000, columns=nom_cols):
            tbl = pa.Table.from_batches([batch])
            fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
            if excl_set and np.any(np.isin(fold_b, list(excl_set))):
                pass  # excluded folds are never selected or read below

            if comp_folds:
                proc_all_b = tbl["proc_id"].to_numpy(zero_copy_only=False).astype(np.int64)
                sel_comp = (proc_all_b == 5) & in_comp_lut[np.clip(fold_b, 0, 7)]
                if np.any(sel_comp):
                    idx_co = np.flatnonzero(sel_comp)
                    assert not np.any(np.isin(fold_b[idx_co], list(excl_set)))
                    sc_co = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_co].astype(np.float64)
                    mb_co = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_co].astype(np.int64)
                    w_co = tbl["w_255"].to_numpy(zero_copy_only=False)[idx_co].astype(np.float64) * comp_expo
                    w2_co = tbl["w_base_sq"].to_numpy(zero_copy_only=False)[idx_co].astype(np.float64) * (comp_expo ** 2)
                    ch_co = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_co].astype(np.int64)
                    cat_co = ch_to_cat_arr[ch_co]
                    for cat_idx, (cat_name, _) in enumerate(cat_map):
                        cm_co = cat_co == cat_idx
                        if not np.any(cm_co):
                            continue
                        s_cc = sc_co[cm_co]
                        mb_cc = mb_co[cm_co]
                        w_cc = w_co[cm_co]
                        w2_cc = w2_co[cm_co]
                        for cd in unique_cd_by_cat[cat_name]:
                            n_sr = cd["n_sr"]
                            reg_cc = assign_intervals(s_cc, cd["intervals"])
                            p_m = reg_cc > 0
                            if np.any(p_m):
                                flat_cp = (reg_cc[p_m] - 1) * N_MASS_BINS + mb_cc[p_m]
                                cd["comp_qcd_pass_y"] += np.bincount(flat_cp, weights=w_cc[p_m], minlength=n_sr * N_MASS_BINS).reshape(n_sr, N_MASS_BINS)
                                cd["comp_qcd_pass_v"] += np.bincount(flat_cp, weights=w2_cc[p_m], minlength=n_sr * N_MASS_BINS).reshape(n_sr, N_MASS_BINS)

            sel = np.isin(fold_b, fold_list)
            if not np.any(sel):
                continue
            idx_s = np.flatnonzero(sel)
            fpos_arr = fold_pos_lut[fold_b[idx_s]]
            sig_lg = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
            m_val = tbl[m_col].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
            m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
            w_arr = tbl["w_255"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64) * expo
            w2_arr = tbl["w_base_sq"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64) * (expo ** 2)
            ch_arr = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
            proc_arr = tbl["proc_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
            samp_arr = tbl["sample_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
            tid_arr = tbl["task_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
            ridx_arr = tbl["row_idx"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int32)
            ev_arr = tbl["event"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)

            if need_pu:
                pu_up = tbl["pu_ratio_up"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                pu_dn = tbl["pu_ratio_down"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                if np.any(~np.isfinite(pu_up)) or np.any(~np.isfinite(pu_dn)):
                    raise ValueError(f"Non-finite pu_ratio_up/down in {pq_str}")

            cat_of_row = ch_to_cat_arr[ch_arr]
            reg_all_u: dict[str, list[np.ndarray]] = {
                cat_name: [np.zeros(len(sig_lg), dtype=np.int32) for _ in unique_cd_by_cat[cat_name]]
                for cat_name, _ in cat_map
            }
            for cat_idx, (cat_name, _) in enumerate(cat_map):
                cmask = cat_of_row == cat_idx
                if not np.any(cmask):
                    continue
                s_c = sig_lg[cmask]
                m_c = m_val[cmask]
                mb_c = m_bin[cmask]
                w_c = w_arr[cmask]
                w2_c = w2_arr[cmask]
                pr_c = proc_arr[cmask]
                sa_c = samp_arr[cmask]
                fp_c = fpos_arr[cmask]
                pu_u_c = pu_up[cmask] if need_pu else None
                pu_d_c = pu_dn[cmask] if need_pu else None

                for u_i, cd in enumerate(unique_cd_by_cat[cat_name]):
                    n_sr = cd["n_sr"]
                    n_reg = n_sr + 1
                    reg_c = assign_intervals(s_c, cd["intervals"])
                    reg_all_u[cat_name][u_i][cmask] = reg_c

                    flat_sr = sa_c * (n_reg * N_MASS_BINS) + reg_c * N_MASS_BINS + mb_c
                    n_tot = n_samples * n_reg * N_MASS_BINS
                    cd["pass_sample_y"] += np.bincount(flat_sr, weights=w_c, minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)
                    cd["pass_sample_v"] += np.bincount(flat_sr, weights=w2_c, minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)

                    q_p_m = (pr_c == 5) & (reg_c > 0)
                    if np.any(q_p_m):
                        flat_fq = fp_c[q_p_m] * (n_sr * N_MASS_BINS) + (reg_c[q_p_m] - 1) * N_MASS_BINS + mb_c[q_p_m]
                        n_fq = len(fold_list) * n_sr * N_MASS_BINS
                        cd["pass_qcd_by_fold"] += np.bincount(flat_fq, weights=w_c[q_p_m], minlength=n_fq).reshape(len(fold_list), n_sr, N_MASS_BINS)

                    if need_pu:
                        assert pu_u_c is not None and pu_d_c is not None
                        w2_syst_c = w2_c
                        cd["pass_pu_up_y"] += np.bincount(flat_sr, weights=w_c * pu_u_c, minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)
                        cd["pass_pu_up_v"] += np.bincount(flat_sr, weights=w2_syst_c * (pu_u_c ** 2), minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)
                        cd["pass_pu_dn_y"] += np.bincount(flat_sr, weights=w_c * pu_d_c, minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)
                        cd["pass_pu_dn_v"] += np.bincount(flat_sr, weights=w2_syst_c * (pu_d_c ** 2), minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)

                    q_pk = (pr_c == 5) & (reg_c > 0) & (m_c >= QCD_PEAK_MIN_GEV) & (m_c <= QCD_PEAK_MAX_GEV)
                    if np.any(q_pk):
                        cd["n_raw_qcd_pk"] += np.bincount(reg_c[q_pk] - 1, minlength=n_sr)

                    vv_m = pr_c == 3
                    if np.any(vv_m):
                        s_vv = s_c[vv_m]
                        reg_vv = reg_c[vv_m]
                        mb_vv = mb_c[vv_m]
                        w_vv = w_c[vv_m]
                        w2_vv = w2_c[vv_m]
                        for k_i, (lo_l, hi_l) in enumerate(cd["loose_intervals"]):
                            in_box = (s_vv >= lo_l) & ((s_vv < hi_l) if np.isfinite(hi_l) else True)
                            sel_l = in_box & ((reg_vv == 0) | (reg_vv == k_i + 1))
                            if np.any(sel_l):
                                cd["vv_loose_y"][k_i] += np.bincount(mb_vv[sel_l], weights=w_vv[sel_l], minlength=N_MASS_BINS)
                                cd["vv_loose_v"][k_i] += np.bincount(mb_vv[sel_l], weights=w2_vv[sel_l], minlength=N_MASS_BINS)

            if need_theory:
                non_qcd_idx = np.flatnonzero((proc_arr != 5) & (cat_of_row >= 0))
                if len(non_qcd_idx) > 0:
                    tids_nq = tid_arr[non_qcd_idx]
                    ridx_nq = ridx_arr[non_qcd_idx]
                    ev_nq = ev_arr[non_qcd_idx]
                    w_raw_nq = w_arr[non_qcd_idx] / expo
                    w_nq = w_arr[non_qcd_idx]
                    w2_nq = w2_arr[non_qcd_idx]
                    sa_nq = samp_arr[non_qcd_idx]
                    mb_nq = m_bin[non_qcd_idx]
                    cat_nq = cat_of_row[non_qcd_idx]

                    for tid_u in np.unique(tids_nq):
                        tm = tids_nq == tid_u
                        tmeta = task_meta_by_tid[int(tid_u)]
                        w_scale = weight_255_by_sample[tmeta["sample"]]
                        th = load_theory_for_task_rows(
                            tmeta,
                            w_scale,
                            ridx_nq[tm],
                            ev_nq[tm],
                            w_raw_nq[tm],
                            table_cache=th_cache_tpl,
                        )
                        sa_t = sa_nq[tm]
                        mb_t = mb_nq[tm]
                        w_t = w_nq[tm]
                        w2_t = w2_nq[tm]
                        cat_t = cat_nq[tm]
                        nq_idx_t = non_qcd_idx[tm]
                        s_id0 = int(sa_t[0])
                        for ci, (cat_name, _) in enumerate(cat_map):
                            cm_c = cat_t == ci
                            if not np.any(cm_c):
                                continue
                            wc = w_t[cm_c]
                            w2c = w2_t[cm_c]
                            mb_c = mb_t[cm_c]
                            nq_sub = nq_idx_t[cm_c]
                            pdf_sub = th["pdf"][cm_c]
                            sc_sub = th["scale"][cm_c]
                            ps_sub = th["ps"][cm_c]
                            as_sub = th["alphas"][cm_c] if th["alphas"] is not None else None
                            for u_i, cd in enumerate(unique_cd_by_cat[cat_name]):
                                n_reg = cd["n_sr"] + 1
                                if not th["has_alphas"]:
                                    cd["sample_has_alphas"][s_id0] = False
                                reg_sub = reg_all_u[cat_name][u_i][nq_sub]
                                flat_rj = reg_sub * N_MASS_BINS + mb_c
                                n_rj = n_reg * N_MASS_BINS
                                for col_i in range(101):
                                    r_c = pdf_sub[:, col_i]
                                    cd["th_pdf_y"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=wc * r_c, minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                    cd["th_pdf_v"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=w2c * (r_c ** 2), minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                for col_i in range(9):
                                    r_c = sc_sub[:, col_i]
                                    cd["th_scale_y"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=wc * r_c, minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                    cd["th_scale_v"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=w2c * (r_c ** 2), minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                for col_i in range(4):
                                    r_c = ps_sub[:, col_i]
                                    cd["th_ps_y"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=wc * r_c, minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                    cd["th_ps_v"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=w2c * (r_c ** 2), minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                if as_sub is not None:
                                    for col_i in range(2):
                                        r_c = as_sub[:, col_i]
                                        cd["th_alphas_y"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=wc * r_c, minlength=n_rj).reshape(n_reg, N_MASS_BINS)
                                        cd["th_alphas_v"][s_id0, :, col_i, :] += np.bincount(flat_rj, weights=w2c * (r_c ** 2), minlength=n_rj).reshape(n_reg, N_MASS_BINS)

    th_cache_tpl.clear()
    n_ck = len(intervals_by_ckpt)
    print(f"  [templates {mc_mf['arm']} {active_var} folds={fold_list} ckpts={n_ck}] nominal+theory done in {time.monotonic() - t_tpl0:.1f}s", flush=True)

    # 2. Stream required jet variations (applying m_reg,W2p proxy JMS/JMR and raw m_SD pool guard)
    for jv in req_jet_vars:
        need_proxy_here = (active_var == "m_reg_w2p") and (jv in MREG_PROXY_JMS_JMR_VARIATIONS)
        need_msd_raw_guard = (active_var == "m_sd") and (jv in MREG_PROXY_JMS_JMR_VARIATIONS) and is_buffered
        if need_proxy_here:
            jet_cols = [
                "sig_logit", "m_sd", "m_reg", "w_255", "w_base_sq",
                "fold", "ch_id", "sample_id", "task_id", "row_idx", "event",
            ]
        elif need_msd_raw_guard:
            jet_cols = ["sig_logit", "m_sd", "m_reg", mbin_col, "w_255", "w_base_sq", "fold", "ch_id", "sample_id"]
        else:
            jet_cols = ["sig_logit", mbin_col, "w_255", "w_base_sq", "fold", "ch_id", "sample_id"]

        for pq_str in mc_mf["parquet_paths_by_var"][jv]:
            pf = pq.ParquetFile(pq_str)
            for batch in pf.iter_batches(batch_size=200_000, columns=jet_cols):
                tbl = pa.Table.from_batches([batch])
                fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
                sel = np.isin(fold_b, fold_list)
                if not np.any(sel):
                    continue
                idx_s = np.flatnonzero(sel)
                if need_proxy_here:
                    msd_s = tbl["m_sd"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                    mreg_s = tbl["m_reg"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                    samp_s = tbl["sample_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
                    tid_s = tbl["task_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
                    ridx_s = tbl["row_idx"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
                    ev_s = tbl["event"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
                    _, in_mreg_px, mbin_px = apply_mreg_proxy_jms_jmr(
                        mreg_s,
                        jv,
                        sample_id=samp_s,
                        task_id=tid_s,
                        row_idx=ridx_s,
                        event=ev_s,
                        proxy_params=proxy_params,
                        sample_hash_lut=sample_hash_lut,
                    )
                    in_msd = np.isfinite(msd_s) & (msd_s >= POOL_MASS_MIN_GEV) & (msd_s <= POOL_MASS_MAX_GEV)
                    keep_sub = in_msd & in_mreg_px
                    if not np.any(keep_sub):
                        continue
                    idx_s = idx_s[keep_sub]
                    m_bin = mbin_px[keep_sub].astype(np.int64)
                elif need_msd_raw_guard:
                    msd_s = tbl["m_sd"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                    mreg_s = tbl["m_reg"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                    keep_sub = (
                        np.isfinite(msd_s) & (msd_s >= POOL_MASS_MIN_GEV) & (msd_s <= POOL_MASS_MAX_GEV)
                        & np.isfinite(mreg_s) & (mreg_s >= POOL_MASS_MIN_GEV) & (mreg_s <= POOL_MASS_MAX_GEV)
                    )
                    if not np.any(keep_sub):
                        continue
                    idx_s = idx_s[keep_sub]
                    m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
                else:
                    m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)

                sig_lg = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
                w_arr = tbl["w_255"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64) * expo
                w2_arr = tbl["w_base_sq"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64) * (expo ** 2)
                ch_arr = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
                samp_arr = tbl["sample_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)

                for cat_name, ch_ids in cat_map:
                    cmask = np.isin(ch_arr, ch_ids)
                    if not np.any(cmask):
                        continue
                    sc = sig_lg[cmask]
                    sac = samp_arr[cmask]
                    mbc = m_bin[cmask]
                    wc = w_arr[cmask]
                    w2c = w2_arr[cmask]
                    for cd in unique_cd_by_cat[cat_name]:
                        n_reg = cd["n_sr"] + 1
                        reg_c = assign_intervals(sc, cd["intervals"])
                        flat_sr = sac * (n_reg * N_MASS_BINS) + reg_c * N_MASS_BINS + mbc
                        n_tot = n_samples * n_reg * N_MASS_BINS
                        cd["pass_jet_y"][jv] += np.bincount(flat_sr, weights=wc, minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)
                        cd["pass_jet_v"][jv] += np.bincount(flat_sr, weights=w2c, minlength=n_tot).reshape(n_samples, n_reg, N_MASS_BINS)

    # 3. Scored Data Pass_sb (strict blinding checks; uses `d_fold_list` and `d_expo`)
    d_pq_path = Path(sco_mf["output_parquet"])
    if read_arrow_blinded_variable(d_pq_path) != active_var:
        raise ValueError(f"Arrow blinding mismatch in {d_pq_path}")
    d_pf = pq.ParquetFile(d_pq_path)
    d_cols = ["sig_logit", m_col, mbin_col, "fit_vsc", "fold", "ch_id"]
    for batch in d_pf.iter_batches(batch_size=200_000, columns=d_cols):
        tbl = pa.Table.from_batches([batch])
        fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
        sel = np.isin(fold_b, d_fold_list)
        if not np.any(sel):
            continue
        idx_s = np.flatnonzero(sel)
        sig_lg = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
        m_val = tbl[m_col].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
        m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)
        vsc_val = tbl["fit_vsc"].to_numpy(zero_copy_only=False)[idx_s].astype(np.float64)
        ch_arr = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_s].astype(np.int64)

        if np.any(~np.isfinite(vsc_val)) or np.any(~np.isfinite(m_val)):
            raise AssertionError(f"Non-finite fit_vsc or {m_col} in Data Pass_sb {d_pq_path}")
        if np.any((vsc_val >= 0.10) & (m_val >= BLIND_MASS_MIN_GEV) & (m_val <= BLIND_MASS_MAX_GEV)):
            raise AssertionError(f"BLINDING VIOLATION: Data Pass event inside [{BLIND_MASS_MIN_GEV}, {BLIND_MASS_MAX_GEV}] in {d_pq_path}")

        w_d = data_scale_255 * d_expo
        w2_d = (
            (data_scale_255 * (d_expo ** 2))
            if variance_mode == "projected_run3"
            else ((data_scale_255 ** 2) * (d_expo ** 2))
        )

        for cat_name, ch_ids in cat_map:
            cmask = np.isin(ch_arr, ch_ids)
            if not np.any(cmask):
                continue
            sc = sig_lg[cmask]
            mbc = m_bin[cmask]
            for cd in unique_cd_by_cat[cat_name]:
                n_sr = cd["n_sr"]
                reg_c = assign_intervals(sc, cd["intervals"])
                pass_sr = reg_c > 0
                if not np.any(pass_sr):
                    continue
                r_idx = reg_c[pass_sr] - 1
                mb_s = mbc[pass_sr]
                flat = r_idx * N_MASS_BINS + mb_s
                cnt_add = np.bincount(flat, minlength=n_sr * N_MASS_BINS).reshape(n_sr, N_MASS_BINS)
                cd["data_pass_sb_cnt"] += cnt_add
                cd["data_pass_sb_T"] += cnt_add.astype(np.float64) * w_d
                cd["data_pass_sb_S2"] += cnt_add.astype(np.float64) * w2_d
                cd["n_raw_data_sb"] += np.bincount(r_idx, minlength=n_sr)

    base_meta = {
        "active_var": active_var,
        "split_mode": split_mode,
        "fold_list": fold_list,
        "comp_folds": comp_folds,
        "comp_expo": comp_expo,
        "exclude_folds": sorted(excl_set),
        "expo": expo,
        "d_fold_list": d_fold_list,
        "d_expo": d_expo,
        "variance_mode": variance_mode,
        "enabled_list": enabled_list,
        "need_pu": need_pu,
        "need_theory": need_theory,
        "req_jet_vars": req_jet_vars,
        "allow_dev_pilot": bool(allow_dev_pilot),
        "mc_mf": mc_mf,
        "pre_mf": pre_mf,
        "data_scale_255": float(data_scale_255),
        "scale_info": scale_info,
        "cat_map": cat_map,
        "sample_names": sample_names,
        "n_samples": n_samples,
        "sample_proc_stat": sample_proc_stat,
        "xsec_patterns": xsec_patterns,
        "xsec_by_sample": xsec_by_sample,
        "labels": labels,
        "proxy_meta": proxy_meta,
    }
    out_states: list[dict[str, Any]] = []
    for c_map_i in ckpt_cat_uidx:
        out_states.append(
            {
                **base_meta,
                "cat_data": {cat_name: unique_cd_by_cat[cat_name][u_i] for cat_name, u_i in c_map_i.items()},
            }
        )
    return out_states


def _accumulate_pass_for_thresholds(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    fit_var: str,
    split_mode: str,
    intervals_by_cat: dict[str, list[tuple[float, float]]],
    folds: Sequence[int],
    exposure: float,
    data_folds: Sequence[int] | None = None,
    data_exposure: float | None = None,
    exclude_folds: Sequence[int] = (),
    need_complementary_oof: bool | None = None,
    variance_mode: str = "projected_run3",
    enabled_nuisances: Sequence[str] = ALL_15_NUISANCES,
    allow_dev_pilot: bool = False,
    xsec_unc_json: str | Path = DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Stream MC nominal/theory/jet variations and Data Pass_sb once for frozen intervals."""
    return _accumulate_pass_for_multi_checkpoints(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_ckpt=[intervals_by_cat],
        folds=folds,
        exposure=exposure,
        data_folds=data_folds,
        data_exposure=data_exposure,
        exclude_folds=exclude_folds,
        need_complementary_oof=need_complementary_oof,
        variance_mode=variance_mode,
        enabled_nuisances=enabled_nuisances,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
        jms_jmr_json=jms_jmr_json,
    )[0]


def _smooth_vv_pass_templates(
    T: np.ndarray,
    S2: np.ndarray,
    vv_loose_y: np.ndarray,
    vv_loose_v: np.ndarray,
    used_mask: np.ndarray,
    n_sr: int,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, np.ndarray | None]:
    """Apply exact datacards.smooth_pass_templates formula to Pass VV in-place."""
    if not np.any(T[STAT_VV, 1:] > 0.0):
        return None, None
    sm_y = T[STAT_VV, 1:].copy()
    sm_v = S2[STAT_VV, 1:].copy()
    vv_norm_error = np.zeros(n_sr, dtype=np.float64)
    for k_i in range(n_sr):
        tot = float(np.where(used_mask, sm_y[k_i], 0.0).sum())
        tot_v = float(np.where(used_mask, sm_v[k_i], 0.0).sum())
        ly = np.maximum(vv_loose_y[k_i], 0.0)
        lv = np.maximum(vv_loose_v[k_i], 0.0)
        ltot = float(np.where(used_mask, ly, 0.0).sum())
        if tot > 0.0 and ltot > 0.0:
            for j in range(N_MASS_BINS):
                if used_mask[j] and ly[j] > 0.0:
                    val = tot * ly[j] / ltot
                    sm_y[k_i, j] = val
                    sm_v[k_i, j] = (val * val) * lv[j] / (ly[j] * ly[j])
                else:
                    sm_y[k_i, j] = 0.0
                    sm_v[k_i, j] = 0.0
            vv_norm_error[k_i] = float(np.sqrt(max(tot_v, 0.0)) / tot)
    T[STAT_VV, 1:] = sm_y
    S2[STAT_VV, 1:] = sm_v
    return (sm_y, sm_v), vv_norm_error


def _assemble_bundle_from_pass_and_fail(
    pass_state: dict[str, Any],
    *,
    fail_near_min_vsc: float = FAIL_NEAR_VSC_MIN,
    allow_zero_sr_qcd: bool | None = None,
    tfmc_order_by_cat: dict[str, int] | None = None,
    qcd_nc_tf_fit_mode: str = DEFAULT_QCD_NC_TF_FIT_MODE,
    non_test_qcd_ts2_by_cat: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    non_test_r_base_by_cat: dict[str, np.ndarray] | None = None,
    oof_mc_qcd_by_cat: dict[str, tuple[Any, Any]] | None = None,
    validate_support: bool = False,
) -> dict[str, Any]:
    """Assemble full discrete templates for one `fail_near_min_vsc` edge reusing Pass accumulators."""
    qcd_nc_mode = validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    fn_edge, _ = validate_fail_near_min_vsc(fail_near_min_vsc)
    active_var = pass_state["active_var"]
    split_mode = pass_state["split_mode"]
    fold_list = pass_state["fold_list"]
    comp_folds = list(pass_state.get("comp_folds") or [])
    comp_expo = float(pass_state.get("comp_expo") or 0.0)
    expo = float(pass_state["expo"])
    d_fold_list = pass_state["d_fold_list"]
    d_expo = float(pass_state["d_expo"])
    variance_mode = pass_state["variance_mode"]
    enabled_list = pass_state["enabled_list"]
    need_pu = pass_state["need_pu"]
    need_theory = pass_state["need_theory"]
    req_jet_vars = pass_state["req_jet_vars"]
    allow_dev_pilot = pass_state["allow_dev_pilot"]
    mc_mf = pass_state["mc_mf"]
    pre_mf = pass_state["pre_mf"]
    data_scale_255 = float(pass_state["data_scale_255"])
    scale_info = pass_state["scale_info"]
    cat_map = pass_state["cat_map"]
    sample_names = pass_state["sample_names"]
    sample_proc_stat = pass_state["sample_proc_stat"]
    xsec_patterns = pass_state["xsec_patterns"]
    xsec_by_sample = pass_state["xsec_by_sample"]
    labels = list(pass_state["labels"])
    proxy_meta = dict(pass_state["proxy_meta"])
    cat_data = pass_state["cat_data"]
    zero_sr_ok = (len(fold_list) < 5) if allow_zero_sr_qcd is None else bool(allow_zero_sr_qcd)

    # Read Fail_near & Fail_far MC histograms from sub-bands
    fail_mc_nom = _read_fail_hists_for_folds(
        Path(mc_mf["fail_hists_by_var"]["nominal"]),
        fold_list,
        active_var,
        sample_proc_stat,
        expo,
        fail_near_min_vsc=fn_edge,
        use_mreg_proxy=False,
    )
    fail_mc_comp = (
        _read_fail_hists_for_folds(
            Path(mc_mf["fail_hists_by_var"]["nominal"]),
            comp_folds,
            active_var,
            sample_proc_stat,
            comp_expo,
            fail_near_min_vsc=fn_edge,
            use_mreg_proxy=False,
        )
        if (len(fold_list) == 1 and bool(comp_folds))
        else None
    )
    fail_mc_vars: dict[str, dict[str, Any]] = {}
    for jv in req_jet_vars:
        fail_mc_vars[jv] = _read_fail_hists_for_folds(
            Path(mc_mf["fail_hists_by_var"][jv]),
            fold_list,
            active_var,
            sample_proc_stat,
            expo,
            fail_near_min_vsc=fn_edge,
            use_mreg_proxy=(active_var == "m_reg_w2p" and jv in MREG_PROXY_JMS_JMR_VARIATIONS),
        )

    # Read Data Fail histograms from sub-bands
    d_fail = _read_data_fail_hists_for_folds(Path(pre_mf["fail_hists_npz"]), d_fold_list, fail_near_min_vsc=fn_edge)
    d_fn_cnt_ch = d_fail["d_fn_cnt_ch"]
    d_ff_cnt_ch = d_fail["d_ff_cnt_ch"]
    d_fn_raw_ch = d_fail["d_fn_raw_ch"]
    d_ff_raw_ch = d_fail["d_ff_raw_ch"]

    # Assemble per-category likelihood tensors, systematics, and Data blinding checks
    categories_out: dict[str, Any] = {}
    for cat_name, ch_ids in cat_map:
        cd = cat_data[cat_name]
        n_sr = cd["n_sr"]
        n_reg = n_sr + 1
        sr_ids = list(range(1, n_sr + 1))
        ch_arr_idx = np.asarray(ch_ids, dtype=np.int64)

        T = np.zeros((5, n_reg, N_MASS_BINS), dtype=np.float64)
        S2 = np.zeros((5, n_reg, N_MASS_BINS), dtype=np.float64)

        # Fail_near MC (region 0)
        fn_cnt_cat = fail_mc_nom["fn_cnt_samp"][:, ch_arr_idx, :].sum(axis=1)  # [S, J]
        fn_y_cat = fail_mc_nom["fn_y_samp"][:, ch_arr_idx, :].sum(axis=1)  # [S, J]
        fn_v_cat = fail_mc_nom["fn_v_samp"][:, ch_arr_idx, :].sum(axis=1)
        ff_y_cat = fail_mc_nom["ff_y_samp"][:, ch_arr_idx, :].sum(axis=1)
        ff_v_cat = fail_mc_nom["ff_v_samp"][:, ch_arr_idx, :].sum(axis=1)
        for p_stat in range(5):
            sm = sample_proc_stat == p_stat
            if np.any(sm):
                T[p_stat, 0] = np.maximum(fn_y_cat[sm].sum(axis=0), 0.0)
                S2[p_stat, 0] = np.maximum(fn_v_cat[sm].sum(axis=0), 0.0)

        ewk_mask = (sample_proc_stat >= STAT_TOP) & (sample_proc_stat < STAT_QCD)
        qcd_mask = sample_proc_stat == STAT_QCD
        mc_fn_cnt_qcd = fn_cnt_cat[qcd_mask].sum(axis=0).astype(np.int64)
        mc_fn_cnt_ewk = fn_cnt_cat[ewk_mask].sum(axis=0).astype(np.int64)
        mc_fn_cnt_tot = fn_cnt_cat.sum(axis=0).astype(np.int64)

        # Pass MC (regions 1..K)
        for p_stat in range(5):
            sm = sample_proc_stat == p_stat
            if np.any(sm):
                T[p_stat, 1:] = np.maximum(cd["pass_sample_y"][sm, 1:].sum(axis=0), 0.0)
                S2[p_stat, 1:] = np.maximum(cd["pass_sample_v"][sm, 1:].sum(axis=0), 0.0)

        # Data Fail_near, Fail_far, and Pass_sb (variance scales as exposure**2)
        d_fn_y = d_fn_raw_ch[ch_arr_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * d_expo)
        d_ff_y = d_ff_raw_ch[ch_arr_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * d_expo)
        d_expo_sq = d_expo * d_expo
        if variance_mode == "projected_run3":
            d_fn_v = d_fn_raw_ch[ch_arr_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * d_expo_sq)
            d_ff_v = d_ff_raw_ch[ch_arr_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * d_expo_sq)
        else:
            d_fn_v = d_fn_raw_ch[ch_arr_idx].sum(axis=0).astype(np.float64) * ((data_scale_255 ** 2) * d_expo_sq)
            d_ff_v = d_ff_raw_ch[ch_arr_idx].sum(axis=0).astype(np.float64) * ((data_scale_255 ** 2) * d_expo_sq)

        data_T = np.zeros((n_reg, N_MASS_BINS), dtype=np.float64)
        data_S2 = np.zeros((n_reg, N_MASS_BINS), dtype=np.float64)
        data_counts = np.zeros((n_reg, N_MASS_BINS), dtype=np.int64)
        data_T[0] = d_fn_y
        data_S2[0] = d_fn_v
        data_counts[0] = d_fn_cnt_ch[ch_arr_idx].sum(axis=0)
        data_T[1:] = cd["data_pass_sb_T"]
        data_S2[1:] = cd["data_pass_sb_S2"]
        data_counts[1:] = cd["data_pass_sb_cnt"]

        # Template-level blinding assertion (exact design 1.3 item 4)
        assert np.all(data_T[1:, IN_WINDOW_MASK] == 0.0), f"Blinding violation in {cat_name} data_T!"
        assert np.all(data_S2[1:, IN_WINDOW_MASK] == 0.0), f"Blinding violation in {cat_name} data_S2!"
        assert np.all(data_counts[1:, IN_WINDOW_MASK] == 0), f"Blinding violation in {cat_name} data_counts!"

        # EWK Fail_near & Fail_far subtraction + nominal/varied check
        # Build used_mask BEFORE VV smoothing, then smooth VV Pass BEFORE constructing ewk_T_near[1:]/ewk_S2_near[1:] (Bug 2 fix).
        ewk_T_fail_near = T[STAT_TOP:STAT_QCD, 0].sum(axis=0)
        ewk_ff_T = np.maximum(ff_y_cat[ewk_mask].sum(axis=0), 0.0)
        ewk_ff_S2 = np.maximum(ff_v_cat[ewk_mask].sum(axis=0), 0.0)

        F_near_nom = np.maximum(data_T[0] - ewk_T_fail_near, 0.0)
        fail_near_ewk_shifts: dict[str, float] = {}
        fail_near_ewk_proxy_status: dict[str, str] = {}
        if need_pu and fail_mc_nom["pu_up"] is not None:
            for d_lbl, p_arr in (("pileup_up", fail_mc_nom["pu_up"]), ("pileup_down", fail_mc_nom["pu_dn"])):
                ewk_v = np.maximum(p_arr[:, ch_arr_idx, :].sum(axis=1)[ewk_mask].sum(axis=0), 0.0)
                f_v = np.maximum(data_T[0] - ewk_v, 0.0)
                rel = float(np.max(np.abs(f_v - F_near_nom) / np.maximum(F_near_nom, 1e-12)))
                fail_near_ewk_shifts[d_lbl] = rel
        for jv in req_jet_vars:
            ewk_v = np.maximum(fail_mc_vars[jv]["fn_y_samp"][:, ch_arr_idx, :].sum(axis=1)[ewk_mask].sum(axis=0), 0.0)
            f_v = np.maximum(data_T[0] - ewk_v, 0.0)
            rel = float(np.max(np.abs(f_v - F_near_nom) / np.maximum(F_near_nom, 1e-12)))
            fail_near_ewk_shifts[jv] = rel
            if active_var == "m_reg_w2p" and jv in MREG_PROXY_JMS_JMR_VARIATIONS:
                fail_near_ewk_proxy_status[jv] = (
                    "proxy_fail_hists" if fail_mc_vars[jv]["used_proxy_fail_hists"] else "pre_proxy_fail_hists_diagnostic_only"
                )

        mc_F_near = T[STAT_QCD, 0]
        mc_F_far = np.maximum(ff_y_cat[qcd_mask].sum(axis=0), 0.0)
        used_mask = (F_near_nom > 0.0) & (mc_F_near > 0.0) if np.any(mc_F_near > 0.0) else (F_near_nom > 0.0)

        # VV smoothing (exact datacards.smooth_pass_templates formula) BEFORE ewk_T_near/ewk_S2_near
        vv_smoothed_pass, vv_norm_error = _smooth_vv_pass_templates(
            T,
            S2,
            cd["vv_loose_y"],
            cd["vv_loose_v"],
            used_mask,
            n_sr,
        )

        ewk_T_near = np.zeros((n_reg, N_MASS_BINS), dtype=np.float64)
        ewk_S2_near = np.zeros((n_reg, N_MASS_BINS), dtype=np.float64)
        ewk_T_near[0] = T[STAT_TOP:STAT_QCD, 0].sum(axis=0)
        ewk_S2_near[0] = S2[STAT_TOP:STAT_QCD, 0].sum(axis=0)
        ewk_T_near[1:] = T[STAT_TOP:STAT_QCD, 1:].sum(axis=0)
        ewk_S2_near[1:] = S2[STAT_TOP:STAT_QCD, 1:].sum(axis=0)

        # Compute strictly out-of-fold QCD MC Pass/Fail baseline R_base(m) (`#250` Q3)
        oof_qcd_T_to_save: np.ndarray | None = None
        if oof_mc_qcd_by_cat is not None and cat_name in oof_mc_qcd_by_cat:
            oof_f, oof_a = oof_mc_qcd_by_cat[cat_name]
            if isinstance(oof_f, (list, tuple)) or (np.asarray(oof_f).ndim == 2):
                R_base = build_oof_mc_baseline_shape(oof_f, oof_a, used_mask, edges=MASS_EDGES)["R_base"]
            else:
                f_sp = np.maximum(np.asarray(oof_f, dtype=np.float64), 0.0)
                a_sp = np.maximum(np.asarray(oof_a, dtype=np.float64), 0.0)
                R_base = build_mc_baseline_shape_from_single_pool(f_sp, a_sp, used_mask, edges=MASS_EDGES)
                if a_sp.ndim == 2:
                    oof_qcd_T_to_save = np.vstack([f_sp[None, :], a_sp])
                else:
                    oof_qcd_T_to_save = np.vstack([f_sp[None, :], a_sp[None, :]])
        elif len(fold_list) >= 2:
            fold_F_l = [fail_mc_nom["fn_y_qcd_by_fold"][fk, ch_arr_idx, :].sum(axis=0) for fk in range(len(fold_list))]
            fold_A_l = [cd["pass_qcd_by_fold"][fk].sum(axis=0) for fk in range(len(fold_list))]
            R_base = build_oof_mc_baseline_shape(fold_F_l, fold_A_l, used_mask, edges=MASS_EDGES)["R_base"]
        elif fail_mc_comp is not None:
            f_cp = np.maximum(fail_mc_comp["fn_y_samp"][:, ch_arr_idx, :].sum(axis=1)[qcd_mask].sum(axis=0), 0.0)
            a_cp = np.maximum(cd["comp_qcd_pass_y"], 0.0)
            R_base = build_mc_baseline_shape_from_single_pool(f_cp, a_cp, used_mask, edges=MASS_EDGES)
            oof_qcd_T_to_save = np.vstack([f_cp[None, :], a_cp])
        else:
            raise TfAbcdFitError(
                f"Cannot construct strictly OOF R_base for {cat_name!r} with folds={fold_list} and comp_folds={comp_folds}"
            )

        # Fail_near ABCD nominal (OOF-MC R_base * Data-SB residual TF) + Fail_far cross-check comparison
        cat_ord = None if tfmc_order_by_cat is None else int(tfmc_order_by_cat[cat_name])
        qcd_abcd = compute_qcd_abcd_and_fail_far_crosscheck(
            data_T,
            data_S2,
            d_ff_y,
            d_ff_v,
            ewk_T_near,
            ewk_S2_near,
            ewk_ff_T,
            ewk_ff_S2,
            R_base=R_base,
            mc_F_near=mc_F_near,
            mc_F_far=mc_F_far,
            fail_near_min_vsc=fn_edge,
            tfmc_order=cat_ord,
            allow_zero_sr_qcd=zero_sr_ok,
        )

        # Per-SR QCD nonclosure normalisation systematic (`qcd_nc`) in [50, 150) GeV window
        nt_qcd = None if non_test_qcd_ts2_by_cat is None else non_test_qcd_ts2_by_cat.get(cat_name)
        if nt_qcd is not None:
            nc_qcd_T, nc_qcd_S2 = nt_qcd
            nc_source = "non_test_folds"
            if non_test_r_base_by_cat is not None and cat_name in non_test_r_base_by_cat:
                R_base_nc = np.asarray(non_test_r_base_by_cat[cat_name], dtype=np.float64)
            else:
                R_base_nc = R_base
        else:
            nc_qcd_T, nc_qcd_S2 = T[STAT_QCD], S2[STAT_QCD]
            nc_source = "bundle_folds"
            R_base_nc = R_base
        qcd_nonclosure = compute_qcd_nonclosure_per_sr(
            nc_qcd_T,
            nc_qcd_S2,
            used_mask,
            int(qcd_abcd["tfmc_order"]),
            R_base=R_base_nc,
            tf_fit_mode=qcd_nc_mode,
            source_folds=None if nt_qcd is not None else fold_list,
            allow_zero_sr_qcd=zero_sr_ok,
        )
        qcd_nonclosure["mc_source"] = nc_source

        # Per-sample *_syst_yields entries (Pass regions 0..K; pass_sample_v already carries expo**2)
        syst_entries: dict[str, dict[str, Any]] = {}
        if need_pu:
            pu_entries: dict[str, Any] = {}
            for s_idx, sname in enumerate(sample_names):
                if sample_proc_stat[s_idx] == STAT_QCD:
                    continue
                ent = _build_updown_sample_entry(
                    "pileup",
                    (cd["pass_sample_y"][s_idx], cd["pass_sample_v"][s_idx]),
                    (cd["pass_pu_up_y"][s_idx], cd["pass_pu_up_v"][s_idx]),
                    (cd["pass_pu_dn_y"][s_idx], cd["pass_pu_dn_v"][s_idx]),
                    sr_ids,
                )
                if ent is not None:
                    pu_entries[sname] = ent
            syst_entries["pileup"] = pu_entries

        for jbase in sorted({jv.rsplit("_", 1)[0] for jv in req_jet_vars}):
            j_entries: dict[str, Any] = {}
            for s_idx, sname in enumerate(sample_names):
                if sample_proc_stat[s_idx] == STAT_QCD:
                    continue
                ent = _build_updown_sample_entry(
                    jbase,
                    (cd["pass_sample_y"][s_idx], cd["pass_sample_v"][s_idx]),
                    (cd["pass_jet_y"][f"{jbase}_up"][s_idx], cd["pass_jet_v"][f"{jbase}_up"][s_idx]),
                    (cd["pass_jet_y"][f"{jbase}_down"][s_idx], cd["pass_jet_v"][f"{jbase}_down"][s_idx]),
                    sr_ids,
                )
                if ent is not None:
                    j_entries[sname] = ent
            syst_entries[jbase] = j_entries

        if need_theory:
            th_entries: dict[str, Any] = {}
            for s_idx, sname in enumerate(sample_names):
                if sample_proc_stat[s_idx] == STAT_QCD:
                    continue
                has_as = bool(cd["sample_has_alphas"][s_idx])
                members = {
                    "pdf": (cd["th_pdf_y"][s_idx], cd["th_pdf_v"][s_idx]),
                    "scale": (cd["th_scale_y"][s_idx], cd["th_scale_v"][s_idx]),
                    "ps": (cd["th_ps_y"][s_idx], cd["th_ps_v"][s_idx]),
                    "alphas": (cd["th_alphas_y"][s_idx], cd["th_alphas_v"][s_idx]) if has_as else None,
                }
                ent = _build_theory_sample_entry(
                    (cd["pass_sample_y"][s_idx], cd["pass_sample_v"][s_idx]),
                    members,
                    sr_ids,
                )
                if ent is not None:
                    th_entries[sname] = ent
            syst_entries["theory"] = th_entries

        lnn_names, kappa_up, kappa_down, syst_diag = compute_merged_lnn_kappas_for_category(
            cat_name,
            n_sr,
            sample_names,
            sample_proc_stat,
            cd["pass_sample_y"],
            syst_entries,
            vv_smoothed_pass,
            vv_norm_error,
            xsec_by_sample,
            used_mask,
            enabled_list,
            qcd_nc_delta=qcd_nonclosure["delta_nc"] if "qcd_nc" in enabled_list else None,
        )

        # Direct cache Pass sum parity check (excluding smoothed VV & Fail)
        pass_sum_direct = np.zeros((5, n_sr, N_MASS_BINS), dtype=np.float64)
        for p_stat in range(5):
            sm = sample_proc_stat == p_stat
            if np.any(sm):
                pass_sum_direct[p_stat] = np.maximum(cd["pass_sample_y"][sm, 1:].sum(axis=0), 0.0)

        raw_fail_near_counts = {
            "data_total": int(data_counts[0].sum()),
            "data_window": int(data_counts[0, IN_WINDOW_MASK].sum()),
            "data_min_bin": int(np.min(data_counts[0])),
            "mc_qcd_total": int(mc_fn_cnt_qcd.sum()),
            "mc_qcd_window": int(mc_fn_cnt_qcd[IN_WINDOW_MASK].sum()),
            "mc_ewk_total": int(mc_fn_cnt_ewk.sum()),
            "mc_ewk_window": int(mc_fn_cnt_ewk[IN_WINDOW_MASK].sum()),
            "mc_total": int(mc_fn_cnt_tot.sum()),
            "mc_window": int(mc_fn_cnt_tot[IN_WINDOW_MASK].sum()),
        }

        d_sb_low_bins = [int(np.sum(data_counts[1 + r, LOW_SIDEBAND_BINS] >= 1)) for r in range(n_sr)]
        d_sb_high_bins = [int(np.sum(data_counts[1 + r, HIGH_SIDEBAND_BINS] >= 1)) for r in range(n_sr)]
        d_sb_bins = [int(np.sum(data_counts[1 + r, SIDEBAND_BINS] >= 1)) for r in range(n_sr)]
        both_sides_ok = bool(
            all(x >= BOTH_SIDES_MIN_LOW_BINS for x in d_sb_low_bins)
            and all(x >= BOTH_SIDES_MIN_HIGH_BINS for x in d_sb_high_bins)
        )

        categories_out[cat_name] = {
            "n_sr": n_sr,
            "intervals": cd["intervals"],
            "loose_intervals": cd["loose_intervals"],
            "T": T,
            "S2": S2,
            "pass_sample_y": cd["pass_sample_y"],
            "pass_sample_v": cd["pass_sample_v"],
            "pass_sum_direct_unsmoothed": pass_sum_direct,
            "vv_loose_y": cd["vv_loose_y"],
            "vv_loose_v": cd["vv_loose_v"],
            "vv_norm_error": vv_norm_error,
            "data_T": data_T,
            "data_S2": data_S2,
            "data_counts": data_counts,
            "data_fail_far_T": d_ff_y,
            "data_fail_far_S2": d_ff_v,
            "ewk_fail_far_T": ewk_ff_T,
            "ewk_fail_far_S2": ewk_ff_S2,
            "mc_F_far": mc_F_far,
            "fail_near_mc_counts": {
                "qcd": mc_fn_cnt_qcd,
                "ewk": mc_fn_cnt_ewk,
                "total": mc_fn_cnt_tot,
            },
            "raw_fail_near_counts": raw_fail_near_counts,
            "lnn_names": lnn_names,
            "kappa_up": kappa_up,
            "kappa_down": kappa_down,
            "syst_entries": syst_entries,
            "tf_mode": TF_FORM,
            "R_base": np.asarray(R_base, dtype=np.float64),
            "non_test_r_base": np.asarray(R_base_nc, dtype=np.float64),
            "qcd_abcd": qcd_abcd,
            "qcd_nonclosure": qcd_nonclosure,
            "residual_order": int(qcd_abcd["tfmc_order"]),
            "tfmc_order": int(qcd_abcd["tfmc_order"]),
            "tf_ftest": qcd_abcd["tf_ftest"],
            "tf_uncertainty": qcd_abcd["tf_uncertainty"],
            "fail_far_crosscheck": qcd_abcd["crosscheck"],
            "fail_near_ewk_rel_shifts": fail_near_ewk_shifts,
            "fail_near_ewk_proxy_status": fail_near_ewk_proxy_status,
            "floors": {
                "n_raw_qcd_pk": cd["n_raw_qcd_pk"].tolist(),
                "n_raw_data_sb": cd["n_raw_data_sb"].tolist(),
                "n_raw_data_sb_bins": d_sb_bins,
                "n_raw_data_sb_low_bins": d_sb_low_bins,
                "n_raw_data_sb_high_bins": d_sb_high_bins,
                "min_raw_qcd_pk": int(np.min(cd["n_raw_qcd_pk"])),
                "min_raw_data_sb": int(np.min(cd["n_raw_data_sb"])),
                "min_raw_data_sb_low_bins": int(min(d_sb_low_bins)) if d_sb_low_bins else 0,
                "min_raw_data_sb_high_bins": int(min(d_sb_high_bins)) if d_sb_high_bins else 0,
                "both_sides_support_passed": both_sides_ok,
                "passes_floor_ge3": bool(
                    np.all(cd["n_raw_qcd_pk"] >= 3) and np.all(cd["n_raw_data_sb"] >= 3) and both_sides_ok
                ),
            },
            "syst_diagnostics": syst_diag,
        }
        if nt_qcd is not None:
            categories_out[cat_name]["non_test_qcd_T"] = np.asarray(nt_qcd[0], dtype=np.float64)
            categories_out[cat_name]["non_test_qcd_S2"] = np.asarray(nt_qcd[1], dtype=np.float64)
        elif oof_qcd_T_to_save is not None:
            categories_out[cat_name]["oof_mc_qcd_T"] = oof_qcd_T_to_save

    bundle_out = {
        "fit_var": active_var,
        "split_mode": split_mode,
        "folds": fold_list,
        "data_folds": d_fold_list,
        "exposure": expo,
        "data_exposure": d_expo,
        "variance_mode": variance_mode,
        "fail_near_min_vsc": float(fn_edge),
        "fail_subband_edges": list(FAIL_SUBBAND_EDGES),
        "enabled_nuisances": enabled_list,
        "tf_mode": TF_FORM,
        "tf_order_rule": get_tf_order_rule_metadata(),
        "both_sides_rule": {
            "decided_by": BOTH_SIDES_DECIDED_BY,
            "min_low_bins": BOTH_SIDES_MIN_LOW_BINS,
            "min_high_bins": BOTH_SIDES_MIN_HIGH_BINS,
        },
        "qcd_nc_tf_fit_mode": qcd_nc_mode,
        "allow_dev_pilot": bool(allow_dev_pilot),
        "dev_single_model_all_folds": bool(mc_mf.get("dev_single_model_all_folds", False)),
        "data_scale_info": scale_info,
        "labels": labels,
        "mreg_jms_jmr_proxy": proxy_meta,
        "arm": mc_mf["arm"],
        "sample_names": sample_names,
        "sample_proc_stat": sample_proc_stat,
        "xsec_patterns": xsec_patterns,
        "xsec_by_sample": xsec_by_sample,
        "edges": MASS_EDGES,
        "window_bins": WINDOW_BINS,
        "tfmc_order_by_cat": {c: int(v["tfmc_order"]) for c, v in categories_out.items()},
        "categories": categories_out,
    }
    if validate_support:
        bundle_out["support_validation"] = validate_template_support(bundle_out, raise_on_fail=True)
    return bundle_out


def build_templates_for_thresholds(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    fit_var: str,
    split_mode: str,
    intervals_by_cat: dict[str, list[tuple[float, float]]],
    folds: Sequence[int],
    exposure: float,
    variance_mode: str = "projected_run3",
    enabled_nuisances: Sequence[str] = ALL_15_NUISANCES,
    fail_near_min_vsc: float = FAIL_NEAR_VSC_MIN,
    tfmc_order_by_cat: dict[str, int] | None = None,
    qcd_nc_tf_fit_mode: str = DEFAULT_QCD_NC_TF_FIT_MODE,
    non_test_qcd_ts2_by_cat: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    non_test_r_base_by_cat: dict[str, np.ndarray] | None = None,
    oof_mc_qcd_by_cat: dict[str, tuple[Any, Any]] | None = None,
    exclude_folds: Sequence[int] = (),
    validate_support: bool = False,
    allow_dev_pilot: bool = False,
    xsec_unc_json: str | Path = DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Build complete discrete templates, OOF-MC residual TF, 15 nuisances, floors, and Fail_far cross-check."""
    pass_state = _accumulate_pass_for_thresholds(
        mc_cache_dir=mc_cache_dir,
        data_prepass_dir=data_prepass_dir,
        data_scored_dir=data_scored_dir,
        prod_out=prod_out,
        fit_var=fit_var,
        split_mode=split_mode,
        intervals_by_cat=intervals_by_cat,
        folds=folds,
        exposure=exposure,
        exclude_folds=exclude_folds,
        need_complementary_oof=(len(folds) == 1) and (oof_mc_qcd_by_cat is None),
        variance_mode=variance_mode,
        enabled_nuisances=enabled_nuisances,
        allow_dev_pilot=allow_dev_pilot,
        xsec_unc_json=xsec_unc_json,
        data_tasks_json=data_tasks_json,
        jms_jmr_json=jms_jmr_json,
    )
    return _assemble_bundle_from_pass_and_fail(
        pass_state,
        fail_near_min_vsc=fail_near_min_vsc,
        tfmc_order_by_cat=tfmc_order_by_cat,
        qcd_nc_tf_fit_mode=qcd_nc_tf_fit_mode,
        non_test_qcd_ts2_by_cat=non_test_qcd_ts2_by_cat,
        non_test_r_base_by_cat=non_test_r_base_by_cat,
        oof_mc_qcd_by_cat=oof_mc_qcd_by_cat,
        validate_support=validate_support,
    )


def convert_bundle_to_scaled_current(
    bundle_proj: dict[str, Any],
    *,
    allow_zero_sr_qcd: bool | None = None,
) -> dict[str, Any]:
    """Re-evaluate Data variance, TF weights, and qcd_nc under `scaled_current` reusing primary `projected_run3` SRs & TF order (`#241`)."""
    if bundle_proj.get("variance_mode") != "projected_run3":
        raise ValueError(
            f"convert_bundle_to_scaled_current requires primary variance_mode='projected_run3', "
            f"got {bundle_proj.get('variance_mode')!r}"
        )
    data_scale_255 = float(bundle_proj["data_scale_info"]["data_scale_255"])
    fn_edge = float(bundle_proj.get("fail_near_min_vsc", FAIL_NEAR_VSC_MIN))
    folds = list(bundle_proj["folds"])
    zero_sr_ok = (len(folds) < 5) if allow_zero_sr_qcd is None else bool(allow_zero_sr_qcd)
    qcd_nc_mode = validate_qcd_nc_tf_fit_mode(bundle_proj.get("qcd_nc_tf_fit_mode", DEFAULT_QCD_NC_TF_FIT_MODE))
    enabled_list = _validate_enabled_nuisances(list(bundle_proj.get("enabled_nuisances", ALL_15_NUISANCES)))
    sample_names = list(bundle_proj["sample_names"])
    sample_proc_stat = np.asarray(bundle_proj["sample_proc_stat"], dtype=np.int8)
    xsec_by_sample = {str(k): float(v) for k, v in bundle_proj["xsec_by_sample"].items()}

    cats_new: dict[str, Any] = {}
    orders_reused: dict[str, int] = {}
    for cat_name, c in bundle_proj["categories"].items():
        cn = dict(c)
        data_T = np.asarray(c["data_T"], dtype=np.float64)
        data_S2 = np.asarray(c["data_S2"], dtype=np.float64) * data_scale_255
        d_ff_T = np.asarray(c["data_fail_far_T"], dtype=np.float64)
        d_ff_S2 = np.asarray(c["data_fail_far_S2"], dtype=np.float64) * data_scale_255
        cn["data_S2"] = data_S2
        cn["data_fail_far_S2"] = d_ff_S2

        T = np.asarray(c["T"], dtype=np.float64)
        S2 = np.asarray(c["S2"], dtype=np.float64)
        mc_F_near = T[STAT_QCD, 0]
        ewk_T_near = np.vstack([T[STAT_TOP:STAT_QCD, 0].sum(axis=0)[None, :], T[STAT_TOP:STAT_QCD, 1:].sum(axis=0)])
        ewk_S2_near = np.vstack([S2[STAT_TOP:STAT_QCD, 0].sum(axis=0)[None, :], S2[STAT_TOP:STAT_QCD, 1:].sum(axis=0)])
        F_near_nom = np.maximum(data_T[0] - ewk_T_near[0], 0.0)
        used_mask = (F_near_nom > 0.0) & (mc_F_near > 0.0) if np.any(mc_F_near > 0.0) else (F_near_nom > 0.0)

        prim_ord = int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", TFMC_ORDER)))
        orders_reused[cat_name] = prim_ord
        R_base = np.asarray(c.get("R_base", c["qcd_abcd"]["R_base"]), dtype=np.float64)
        qcd_abcd = compute_qcd_abcd_and_fail_far_crosscheck(
            data_T,
            data_S2,
            d_ff_T,
            d_ff_S2,
            ewk_T_near,
            ewk_S2_near,
            np.asarray(c["ewk_fail_far_T"], dtype=np.float64),
            np.asarray(c["ewk_fail_far_S2"], dtype=np.float64),
            R_base=R_base,
            mc_F_near=mc_F_near,
            mc_F_far=np.asarray(c["mc_F_far"], dtype=np.float64),
            fail_near_min_vsc=fn_edge,
            tfmc_order=prim_ord,
            allow_zero_sr_qcd=zero_sr_ok,
        )
        if "non_test_qcd_T" in c and "non_test_qcd_S2" in c:
            nc_qcd_T = np.asarray(c["non_test_qcd_T"], dtype=np.float64)
            nc_qcd_S2 = np.asarray(c["non_test_qcd_S2"], dtype=np.float64)
            nc_src = "non_test_folds"
            R_base_nc = np.asarray(c.get("non_test_r_base", R_base), dtype=np.float64)
        else:
            nc_qcd_T = T[STAT_QCD]
            nc_qcd_S2 = S2[STAT_QCD]
            nc_src = "bundle_folds"
            R_base_nc = R_base
        qcd_nonclosure = compute_qcd_nonclosure_per_sr(
            nc_qcd_T,
            nc_qcd_S2,
            used_mask,
            prim_ord,
            R_base=R_base_nc,
            tf_fit_mode=qcd_nc_mode,
            source_folds=None if nc_src == "non_test_folds" else folds,
            allow_zero_sr_qcd=zero_sr_ok,
        )
        qcd_nc = qcd_nonclosure
        qcd_nc["mc_source"] = nc_src
        n_sr = int(c["n_sr"])
        vv_sm = (T[STAT_VV, 1:], S2[STAT_VV, 1:]) if np.any(T[STAT_VV, 1:] > 0.0) else None
        lnn_names, kappa_up, kappa_down, syst_diag = compute_merged_lnn_kappas_for_category(
            cat_name,
            n_sr,
            sample_names,
            sample_proc_stat,
            np.asarray(c["pass_sample_y"], dtype=np.float64),
            c["syst_entries"],
            vv_sm,
            c.get("vv_norm_error"),
            xsec_by_sample,
            used_mask,
            enabled_list,
            qcd_nc_delta=qcd_nc["delta_nc"] if "qcd_nc" in enabled_list else None,
        )
        cn["qcd_abcd"] = qcd_abcd
        cn["qcd_nonclosure"] = qcd_nc
        cn["tfmc_order"] = prim_ord
        cn["tf_ftest"] = c.get("tf_ftest")
        cn["tf_uncertainty"] = qcd_abcd["tf_uncertainty"]
        cn["fail_far_crosscheck"] = qcd_abcd["crosscheck"]
        cn["lnn_names"] = lnn_names
        cn["kappa_up"] = kappa_up
        cn["kappa_down"] = kappa_down
        cn["syst_diagnostics"] = syst_diag
        cats_new[cat_name] = cn

    out = dict(bundle_proj)
    out["variance_mode"] = "scaled_current"
    out["variance_mode_rule"] = VARIANCE_MODE_RULE
    out["variance_mode_decided_by"] = VARIANCE_MODE_DECIDED_BY
    out["tf_order_rule"] = get_tf_order_rule_metadata()
    out["qcd_nc_tf_fit_mode"] = qcd_nc_mode
    out["reused_primary_tfmc_orders"] = orders_reused
    out["tfmc_order_by_cat"] = orders_reused
    out["categories"] = cats_new
    return out


def save_fold_templates(bundle: dict[str, Any], out_dir: str | Path) -> Path:
    """Persist one fold's discrete templates and metadata for 5-fold Combine evaluation."""
    out_p = ensure_empty_output_dir(out_dir)
    arrays: dict[str, np.ndarray] = {
        "edges": np.asarray(bundle["edges"], dtype=np.float64),
        "sample_proc_stat": np.asarray(bundle["sample_proc_stat"], dtype=np.int8),
    }
    cats_meta: dict[str, Any] = {}
    for cat_name, c in bundle["categories"].items():
        prefix = f"cat_{cat_name}__"
        arrays[prefix + "T"] = c["T"]
        arrays[prefix + "S2"] = c["S2"]
        arrays[prefix + "pass_sample_y"] = c["pass_sample_y"]
        arrays[prefix + "pass_sample_v"] = c["pass_sample_v"]
        arrays[prefix + "vv_loose_y"] = c["vv_loose_y"]
        arrays[prefix + "vv_loose_v"] = c["vv_loose_v"]
        arrays[prefix + "data_T"] = c["data_T"]
        arrays[prefix + "data_S2"] = c["data_S2"]
        arrays[prefix + "data_counts"] = c["data_counts"]
        arrays[prefix + "data_fail_far_T"] = c["data_fail_far_T"]
        arrays[prefix + "data_fail_far_S2"] = c["data_fail_far_S2"]
        arrays[prefix + "ewk_fail_far_T"] = c["ewk_fail_far_T"]
        arrays[prefix + "ewk_fail_far_S2"] = c["ewk_fail_far_S2"]
        arrays[prefix + "mc_F_far"] = c["mc_F_far"]
        arrays[prefix + "n_raw_qcd_pk"] = np.asarray(c["floors"]["n_raw_qcd_pk"], dtype=np.int64)
        arrays[prefix + "n_raw_data_sb"] = np.asarray(c["floors"]["n_raw_data_sb"], dtype=np.int64)
        fn_mc_cnt = c.get("fail_near_mc_counts") or {}
        arrays[prefix + "fail_near_mc_counts_qcd"] = np.asarray(
            fn_mc_cnt.get("qcd", np.zeros(N_MASS_BINS, dtype=np.int64)), dtype=np.int64
        )
        arrays[prefix + "fail_near_mc_counts_ewk"] = np.asarray(
            fn_mc_cnt.get("ewk", np.zeros(N_MASS_BINS, dtype=np.int64)), dtype=np.int64
        )
        arrays[prefix + "fail_near_mc_counts_total"] = np.asarray(
            fn_mc_cnt.get("total", np.zeros(N_MASS_BINS, dtype=np.int64)), dtype=np.int64
        )
        if "non_test_qcd_T" in c and "non_test_qcd_S2" in c:
            arrays[prefix + "non_test_qcd_T"] = np.asarray(c["non_test_qcd_T"], dtype=np.float64)
            arrays[prefix + "non_test_qcd_S2"] = np.asarray(c["non_test_qcd_S2"], dtype=np.float64)
        if "oof_mc_qcd_T" in c:
            arrays[prefix + "oof_mc_qcd_T"] = np.asarray(c["oof_mc_qcd_T"], dtype=np.float64)
        r_base_c = c.get("R_base", (c.get("qcd_abcd") or {}).get("R_base"))
        if r_base_c is None:
            raise TfAbcdFitError(f"save_fold_templates: missing R_base in category {cat_name!r}")
        arrays[prefix + "R_base"] = np.asarray(r_base_c, dtype=np.float64)
        if "non_test_r_base" in c:
            arrays[prefix + "non_test_r_base"] = np.asarray(c["non_test_r_base"], dtype=np.float64)
        if "n_raw_data_sb_low_bins" in c["floors"]:
            arrays[prefix + "n_raw_data_sb_low_bins"] = np.asarray(c["floors"]["n_raw_data_sb_low_bins"], dtype=np.int64)
        if "n_raw_data_sb_high_bins" in c["floors"]:
            arrays[prefix + "n_raw_data_sb_high_bins"] = np.asarray(c["floors"]["n_raw_data_sb_high_bins"], dtype=np.int64)
        cats_meta[cat_name] = {
            "n_sr": int(c["n_sr"]),
            "intervals": c["intervals"],
            "loose_intervals": c["loose_intervals"],
            "floors": c["floors"],
            "raw_fail_near_counts": c.get("raw_fail_near_counts"),
            "tf_mode": str(c.get("tf_mode", TF_FORM)),
            "residual_order": int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", TFMC_ORDER))),
            "tfmc_order": int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", TFMC_ORDER))),
            "tf_ftest": c.get("tf_ftest"),
            "tf_uncertainty": c.get("tf_uncertainty"),
            "qcd_nonclosure": c.get("qcd_nonclosure"),
            "fail_near_ewk_rel_shifts": c["fail_near_ewk_rel_shifts"],
            "fail_near_ewk_proxy_status": c.get("fail_near_ewk_proxy_status", {}),
            "syst_entries": c["syst_entries"],
            "fail_far_crosscheck": c["fail_far_crosscheck"],
            "syst_diagnostics": c["syst_diagnostics"],
        }
    np.savez(out_p / "fold_templates.npz", **arrays)
    meta = {
        "fit_var": bundle["fit_var"],
        "split_mode": bundle["split_mode"],
        "folds": bundle["folds"],
        "exposure": bundle["exposure"],
        "data_exposure": bundle.get("data_exposure", bundle["exposure"]),
        "variance_mode": bundle["variance_mode"],
        "fail_near_min_vsc": float(bundle.get("fail_near_min_vsc", FAIL_NEAR_VSC_MIN)),
        "fail_subband_edges": bundle.get("fail_subband_edges", list(FAIL_SUBBAND_EDGES)),
        "enabled_nuisances": bundle["enabled_nuisances"],
        "tf_mode": TF_FORM,
        "tf_order_rule": bundle.get("tf_order_rule", get_tf_order_rule_metadata()),
        "both_sides_rule": bundle.get(
            "both_sides_rule",
            {
                "decided_by": BOTH_SIDES_DECIDED_BY,
                "min_low_bins": BOTH_SIDES_MIN_LOW_BINS,
                "min_high_bins": BOTH_SIDES_MIN_HIGH_BINS,
            },
        ),
        "qcd_nc_tf_fit_mode": bundle.get("qcd_nc_tf_fit_mode", DEFAULT_QCD_NC_TF_FIT_MODE),
        "allow_dev_pilot": bundle["allow_dev_pilot"],
        "dev_single_model_all_folds": bundle["dev_single_model_all_folds"],
        "data_scale_info": bundle["data_scale_info"],
        "labels": bundle["labels"],
        "mreg_jms_jmr_proxy": bundle.get("mreg_jms_jmr_proxy"),
        "arm": bundle["arm"],
        "sample_names": bundle["sample_names"],
        "xsec_patterns": bundle["xsec_patterns"],
        "xsec_by_sample": bundle["xsec_by_sample"],
        "window_bins": list(bundle["window_bins"]),
        "stage3_gate": bundle.get("stage3_gate"),
        "tfmc_order_by_cat": bundle.get("tfmc_order_by_cat", {k: int(v["tfmc_order"]) for k, v in cats_meta.items()}),
        "categories": cats_meta,
    }
    (out_p / "fold_templates.json").write_text(json.dumps(meta, indent=2))
    return out_p


def _sum_syst_entries(entries_list: list[dict[str, dict[str, Any]]], syst_key: str) -> dict[str, Any]:
    """Sum additive per-sample `*_syst_yields` entries across held-out folds."""
    all_samples = sorted({s for e in entries_list for s in e.get(syst_key, {})})
    out: dict[str, Any] = {}
    for sname in all_samples:
        sample_nodes = [e[syst_key][sname] for e in entries_list if sname in e.get(syst_key, {})]
        if not sample_nodes:
            continue

        def _sum_node(nodes: list[dict[str, Any]]) -> dict[str, Any]:
            base = dict(nodes[0])
            y_sum = sum(float(n["yield"]) for n in nodes)
            v_sum = sum(float(n["sumw2"]) for n in nodes)
            base["yield"] = y_sum
            base["sumw2"] = v_sum
            base["nom_sum"] = y_sum
            base["n_eff"] = ref_systs.n_eff(y_sum, v_sum)
            base["n_events"] = int(round(base["n_eff"]))
            for k in list(base.keys()):
                if k.startswith("yield_") and k != "yield":
                    val0 = nodes[0][k]
                    if isinstance(val0, list):
                        arr = np.sum([np.asarray(n[k], dtype=np.float64) for n in nodes if k in n], axis=0)
                        base[k] = arr.tolist()
                    else:
                        base[k] = sum(float(n[k]) for n in nodes)
                elif k.startswith("sumw2_") and k != "sumw2":
                    val0 = nodes[0][k]
                    if isinstance(val0, list):
                        arr = np.sum([np.asarray(n[k], dtype=np.float64) for n in nodes if k in n], axis=0)
                        base[k] = arr.tolist()
                    else:
                        base[k] = sum(float(n[k]) for n in nodes)
            return base

        merged = _sum_node(sample_nodes)
        sr_keys = sorted(sample_nodes[0]["regions"].keys(), key=int)
        merged_regs: dict[str, Any] = {}
        for rk in sr_keys:
            r_nodes = [n["regions"][rk] for n in sample_nodes]
            r_merged = _sum_node(r_nodes)
            mr_merged = _sum_node([rn["mass_range"] for rn in r_nodes])
            n_mb = len(r_nodes[0]["mass_bins"])
            mb_merged = [_sum_node([rn["mass_bins"][j] for rn in r_nodes]) for j in range(n_mb)]
            r_merged["mass_range"] = mr_merged
            r_merged["mass_bins"] = mb_merged
            merged_regs[rk] = r_merged
        merged["regions"] = merged_regs
        out[sname] = merged
    return out


def load_and_sum_fold_templates(
    fold_dirs: Sequence[str | Path],
    *,
    allow_dev_pilot: bool = False,
    allow_single_fold_pilot: bool = False,
    tfmc_order_by_cat: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Load and sum additive held-out fold template bundles, recomputing kappas/OD-2/VV-smoothing."""
    if not fold_dirs:
        raise ValueError("fold_dirs must be non-empty")
    metas: list[dict[str, Any]] = []
    npzs: list[dict[str, np.ndarray]] = []
    for fd in fold_dirs:
        fp = Path(fd)
        mj = json.loads((fp / "fold_templates.json").read_text())
        if not allow_dev_pilot:
            if bool(mj.get("dev_single_model_all_folds", False)) or bool(mj.get("allow_dev_pilot", False)):
                raise ValueError(f"PRODUCTION GUARD REFUSAL: {fp} was generated in dev pilot mode")
            if mj.get("data_scale_info", {}).get("data_scale_note") != "exact_full_2024G":
                raise ValueError(f"PRODUCTION GUARD REFUSAL: {fp} does not use exact full-2024G Data lumi")
        metas.append(mj)
        with np.load(fp / "fold_templates.npz", allow_pickle=False) as zp:
            npzs.append({k: zp[k] for k in zp.files})

    ref = metas[0]
    fn_edge, _ = validate_fail_near_min_vsc(ref.get("fail_near_min_vsc", FAIL_NEAR_VSC_MIN))
    for m in metas[1:]:
        for k in ("fit_var", "split_mode", "variance_mode", "enabled_nuisances", "arm", "sample_names"):
            if m[k] != ref[k]:
                raise ValueError(f"Fold template mismatch on '{k}': {m[k]!r} != {ref[k]!r}")
        m_edge, _ = validate_fail_near_min_vsc(m.get("fail_near_min_vsc", FAIL_NEAR_VSC_MIN))
        if m_edge != fn_edge:
            raise ValueError(f"Fold template mismatch on 'fail_near_min_vsc': {m_edge!r} != {fn_edge!r}")

    all_folds = sorted(f for m in metas for f in m["folds"])
    if len(all_folds) != len(set(all_folds)):
        raise ValueError(f"Duplicate folds across fold_dirs: {all_folds}")
    if not allow_single_fold_pilot and all_folds != [0, 1, 2, 3, 4]:
        raise RuntimeError(f"Expected all 5 held-out folds [0,1,2,3,4], got {all_folds}")

    # Scale per-fold additive arrays by 1/exposure if single-fold pilot had exposure=1, OR require exposure matching
    sample_names = list(ref["sample_names"])
    sample_proc_stat = npzs[0]["sample_proc_stat"]
    xsec_by_sample = {str(k): float(v) for k, v in ref["xsec_by_sample"].items()}
    enabled_nuisances = _validate_enabled_nuisances(list(ref["enabled_nuisances"]))
    enabled = set(enabled_nuisances)

    categories_out: dict[str, Any] = {}
    for cat_name, cmeta in ref["categories"].items():
        prefix = f"cat_{cat_name}__"
        n_sr = int(cmeta["n_sr"])
        T = sum(z[prefix + "T"] for z in npzs)
        S2 = sum(z[prefix + "S2"] for z in npzs)
        pass_sample_y = sum(z[prefix + "pass_sample_y"] for z in npzs)
        pass_sample_v = sum(z[prefix + "pass_sample_v"] for z in npzs)
        vv_loose_y = sum(z[prefix + "vv_loose_y"] for z in npzs)
        vv_loose_v = sum(z[prefix + "vv_loose_v"] for z in npzs)
        data_T = sum(z[prefix + "data_T"] for z in npzs)
        data_S2 = sum(z[prefix + "data_S2"] for z in npzs)
        data_counts = sum(z[prefix + "data_counts"] for z in npzs)
        data_fail_far_T = sum(z[prefix + "data_fail_far_T"] for z in npzs)
        data_fail_far_S2 = sum(z[prefix + "data_fail_far_S2"] for z in npzs)
        ewk_fail_far_T = sum(z[prefix + "ewk_fail_far_T"] for z in npzs)
        ewk_fail_far_S2 = sum(z[prefix + "ewk_fail_far_S2"] for z in npzs)
        mc_F_far = sum(z[prefix + "mc_F_far"] for z in npzs)
        n_raw_qcd_pk = sum(z[prefix + "n_raw_qcd_pk"] for z in npzs)
        n_raw_data_sb = sum(z[prefix + "n_raw_data_sb"] for z in npzs)
        mc_fn_cnt_qcd = sum(
            z.get(prefix + "fail_near_mc_counts_qcd", np.zeros(N_MASS_BINS, dtype=np.int64)) for z in npzs
        )
        mc_fn_cnt_ewk = sum(
            z.get(prefix + "fail_near_mc_counts_ewk", np.zeros(N_MASS_BINS, dtype=np.int64)) for z in npzs
        )
        mc_fn_cnt_tot = sum(
            z.get(prefix + "fail_near_mc_counts_total", np.zeros(N_MASS_BINS, dtype=np.int64)) for z in npzs
        )

        assert np.all(data_T[1:, IN_WINDOW_MASK] == 0.0)
        assert np.all(data_S2[1:, IN_WINDOW_MASK] == 0.0)
        assert np.all(data_counts[1:, IN_WINDOW_MASK] == 0)

        # Re-apply VV smoothing on summed unsmoothed VV (or use summed smoothed VV? Note pass_sample_y is unsmoothed!)
        for p_stat in range(5):
            sm = sample_proc_stat == p_stat
            if np.any(sm):
                T[p_stat, 1:] = np.maximum(pass_sample_y[sm, 1:].sum(axis=0), 0.0)
                S2[p_stat, 1:] = np.maximum(pass_sample_v[sm, 1:].sum(axis=0), 0.0)

        mc_F_near = T[STAT_QCD, 0]
        ewk_T_fail_near = T[STAT_TOP:STAT_QCD, 0].sum(axis=0)
        F_near_nom = np.maximum(data_T[0] - ewk_T_fail_near, 0.0)
        used_mask = (F_near_nom > 0.0) & (mc_F_near > 0.0) if np.any(mc_F_near > 0.0) else (F_near_nom > 0.0)

        # Bug 2 fix: smooth VV Pass templates BEFORE constructing ewk_T_near/ewk_S2_near
        vv_smoothed_pass, vv_norm_error = _smooth_vv_pass_templates(
            T,
            S2,
            vv_loose_y,
            vv_loose_v,
            used_mask,
            n_sr,
        )

        ewk_T_near = np.vstack([T[STAT_TOP:STAT_QCD, 0].sum(axis=0)[None, :], T[STAT_TOP:STAT_QCD, 1:].sum(axis=0)])
        ewk_S2_near = np.vstack([S2[STAT_TOP:STAT_QCD, 0].sum(axis=0)[None, :], S2[STAT_TOP:STAT_QCD, 1:].sum(axis=0)])

        if tfmc_order_by_cat is not None:
            ord_cat: int | None = int(tfmc_order_by_cat[cat_name])
        elif len(all_folds) < 5 or ref["variance_mode"] == "scaled_current":
            ord_cat = int(cmeta.get("tfmc_order", (cmeta.get("tf_uncertainty") or {}).get("tfmc_order", TFMC_ORDER)))
        else:
            ord_cat = None

        # Construct strictly OOF QCD MC Pass/Fail baseline shape `R_base(m)` for summed folds (`#250` Q3)
        has_all_nt_oof = all(((prefix + "non_test_qcd_T") in z) or ((prefix + "oof_mc_qcd_T") in z) for z in npzs)
        if len(npzs) >= 2 and has_all_nt_oof:
            F_w_sum = np.zeros(N_MASS_BINS, dtype=np.float64)
            r_w_num = np.zeros(N_MASS_BINS, dtype=np.float64)
            for z in npzs:
                nt_k = z[prefix + "non_test_qcd_T"] if (prefix + "non_test_qcd_T") in z else z[prefix + "oof_mc_qcd_T"]
                r_k = build_mc_baseline_shape_from_single_pool(nt_k[0], nt_k[1:].sum(axis=0), used_mask, edges=MASS_EDGES)
                f_k = np.maximum(np.asarray(z[prefix + "T"][STAT_QCD, 0], dtype=np.float64), 0.0)
                F_w_sum += f_k
                r_w_num += f_k * r_k
            R_raw = np.where(used_mask & (F_w_sum > 0.0), r_w_num / np.where(F_w_sum > 0.0, F_w_sum, 1.0), 1.0)
            med_s = float(np.median(R_raw[used_mask]))
            R_base_sum = np.where(used_mask, R_raw / max(med_s, 1e-30), 1.0)
        elif len(npzs) >= 2:
            fold_F_s = [np.asarray(z[prefix + "T"][STAT_QCD, 0], dtype=np.float64) for z in npzs]
            fold_A_s = [np.asarray(z[prefix + "T"][STAT_QCD, 1:].sum(axis=0), dtype=np.float64) for z in npzs]
            R_base_sum = build_oof_mc_baseline_shape(fold_F_s, fold_A_s, used_mask, edges=MASS_EDGES)["R_base"]
        elif (prefix + "R_base") in npzs[0]:
            R_base_sum = np.asarray(npzs[0][prefix + "R_base"], dtype=np.float64)
        else:
            raise TfAbcdFitError(f"load_and_sum_fold_templates: cannot determine OOF R_base for {cat_name!r}")

        qcd_abcd = compute_qcd_abcd_and_fail_far_crosscheck(
            data_T,
            data_S2,
            data_fail_far_T,
            data_fail_far_S2,
            ewk_T_near,
            ewk_S2_near,
            ewk_fail_far_T,
            ewk_fail_far_S2,
            R_base=R_base_sum,
            mc_F_near=mc_F_near,
            mc_F_far=mc_F_far,
            fail_near_min_vsc=fn_edge,
            tfmc_order=ord_cat,
            allow_zero_sr_qcd=bool(allow_single_fold_pilot and len(all_folds) < 5),
        )

        qcd_nc_mode = validate_qcd_nc_tf_fit_mode(ref.get("qcd_nc_tf_fit_mode", DEFAULT_QCD_NC_TF_FIT_MODE))
        if len(all_folds) < 5 and len(npzs) == 1 and (prefix + "non_test_qcd_T") in npzs[0]:
            nc_qcd_T = npzs[0][prefix + "non_test_qcd_T"]
            nc_qcd_S2 = npzs[0][prefix + "non_test_qcd_S2"]
            nc_source = "non_test_folds"
            R_base_nc = np.asarray(npzs[0].get(prefix + "non_test_r_base", R_base_sum), dtype=np.float64)
        else:
            nc_qcd_T = T[STAT_QCD]
            nc_qcd_S2 = S2[STAT_QCD]
            nc_source = "bundle_folds"
            if len(npzs) >= 2:
                fold_F_nc = [np.asarray(z[prefix + "T"][STAT_QCD, 0], dtype=np.float64) for z in npzs]
                fold_A_nc = [np.asarray(z[prefix + "T"][STAT_QCD, 1:].sum(axis=0), dtype=np.float64) for z in npzs]
                R_base_nc = build_oof_mc_baseline_shape(fold_F_nc, fold_A_nc, used_mask, edges=MASS_EDGES)["R_base"]
            else:
                R_base_nc = R_base_sum
        qcd_nonclosure = compute_qcd_nonclosure_per_sr(
            nc_qcd_T,
            nc_qcd_S2,
            used_mask,
            int(qcd_abcd["tfmc_order"]),
            R_base=R_base_nc,
            tf_fit_mode=qcd_nc_mode,
            source_folds=None if nc_source == "non_test_folds" else all_folds,
            allow_zero_sr_qcd=bool(allow_single_fold_pilot and len(all_folds) < 5),
        )
        qcd_nonclosure["mc_source"] = nc_source

        # Sum syst_entries across folds
        cat_entries_list = [m["categories"][cat_name]["syst_entries"] for m in metas]
        all_syst_keys = sorted({k for e in cat_entries_list for k in e.keys()})
        syst_entries = {sk: _sum_syst_entries(cat_entries_list, sk) for sk in all_syst_keys}

        lnn_names, kappa_up, kappa_down, syst_diag = compute_merged_lnn_kappas_for_category(
            cat_name,
            n_sr,
            sample_names,
            sample_proc_stat,
            pass_sample_y,
            syst_entries,
            vv_smoothed_pass,
            vv_norm_error,
            xsec_by_sample,
            used_mask,
            enabled_nuisances,
            qcd_nc_delta=qcd_nonclosure["delta_nc"] if "qcd_nc" in enabled else None,
        )

        raw_fail_near_counts = {
            "data_total": int(data_counts[0].sum()),
            "data_window": int(data_counts[0, IN_WINDOW_MASK].sum()),
            "data_min_bin": int(np.min(data_counts[0])),
            "mc_qcd_total": int(mc_fn_cnt_qcd.sum()),
            "mc_qcd_window": int(mc_fn_cnt_qcd[IN_WINDOW_MASK].sum()),
            "mc_ewk_total": int(mc_fn_cnt_ewk.sum()),
            "mc_ewk_window": int(mc_fn_cnt_ewk[IN_WINDOW_MASK].sum()),
            "mc_total": int(mc_fn_cnt_tot.sum()),
            "mc_window": int(mc_fn_cnt_tot[IN_WINDOW_MASK].sum()),
        }

        d_sb_low_bins_sum = [int(np.sum(data_counts[1 + r, LOW_SIDEBAND_BINS] >= 1)) for r in range(n_sr)]
        d_sb_high_bins_sum = [int(np.sum(data_counts[1 + r, HIGH_SIDEBAND_BINS] >= 1)) for r in range(n_sr)]
        d_sb_bins_sum = [int(np.sum(data_counts[1 + r, SIDEBAND_BINS] >= 1)) for r in range(n_sr)]
        both_sides_ok_sum = bool(
            all(x >= BOTH_SIDES_MIN_LOW_BINS for x in d_sb_low_bins_sum)
            and all(x >= BOTH_SIDES_MIN_HIGH_BINS for x in d_sb_high_bins_sum)
        )

        categories_out[cat_name] = {
            "n_sr": n_sr,
            "intervals": cmeta["intervals"],
            "T": T,
            "S2": S2,
            "pass_sample_y": pass_sample_y,
            "pass_sample_v": pass_sample_v,
            "vv_loose_y": vv_loose_y,
            "vv_loose_v": vv_loose_v,
            "vv_norm_error": vv_norm_error,
            "data_T": data_T,
            "data_S2": data_S2,
            "data_counts": data_counts,
            "data_fail_far_T": data_fail_far_T,
            "data_fail_far_S2": data_fail_far_S2,
            "ewk_fail_far_T": ewk_fail_far_T,
            "ewk_fail_far_S2": ewk_fail_far_S2,
            "mc_F_far": mc_F_far,
            "fail_near_mc_counts": {
                "qcd": mc_fn_cnt_qcd,
                "ewk": mc_fn_cnt_ewk,
                "total": mc_fn_cnt_tot,
            },
            "raw_fail_near_counts": raw_fail_near_counts,
            "lnn_names": lnn_names,
            "kappa_up": kappa_up,
            "kappa_down": kappa_down,
            "syst_entries": syst_entries,
            "tf_mode": TF_FORM,
            "R_base": R_base_sum,
            "non_test_r_base": R_base_nc,
            "qcd_abcd": qcd_abcd,
            "qcd_nonclosure": qcd_nonclosure,
            "residual_order": int(qcd_abcd["tfmc_order"]),
            "tfmc_order": int(qcd_abcd["tfmc_order"]),
            "tf_ftest": qcd_abcd["tf_ftest"],
            "tf_uncertainty": qcd_abcd["tf_uncertainty"],
            "fail_far_crosscheck": qcd_abcd["crosscheck"],
            "floors": {
                "n_raw_qcd_pk": n_raw_qcd_pk.tolist(),
                "n_raw_data_sb": n_raw_data_sb.tolist(),
                "n_raw_data_sb_bins": d_sb_bins_sum,
                "n_raw_data_sb_low_bins": d_sb_low_bins_sum,
                "n_raw_data_sb_high_bins": d_sb_high_bins_sum,
                "min_raw_qcd_pk": int(np.min(n_raw_qcd_pk)),
                "min_raw_data_sb": int(np.min(n_raw_data_sb)),
                "min_raw_data_sb_low_bins": int(min(d_sb_low_bins_sum)) if d_sb_low_bins_sum else 0,
                "min_raw_data_sb_high_bins": int(min(d_sb_high_bins_sum)) if d_sb_high_bins_sum else 0,
                "both_sides_support_passed": both_sides_ok_sum,
                "passes_floor_ge3": bool(
                    np.all(n_raw_qcd_pk >= 3) and np.all(n_raw_data_sb >= 3) and both_sides_ok_sum
                ),
            },
            "syst_diagnostics": syst_diag,
        }
        if nc_source == "non_test_folds":
            categories_out[cat_name]["non_test_qcd_T"] = np.asarray(nc_qcd_T, dtype=np.float64)
            categories_out[cat_name]["non_test_qcd_S2"] = np.asarray(nc_qcd_S2, dtype=np.float64)

    stage3_gates_by_fold: dict[int, Any] = {}
    for fd, m in zip(fold_dirs, metas):
        g_info = m.get("stage3_gate")
        if g_info is None:
            sib_opt = Path(fd).parent / "opt_summary.json"
            if sib_opt.is_file():
                g_info = json.loads(sib_opt.read_text()).get("stage3_gate")
        for fl in m["folds"]:
            stage3_gates_by_fold[int(fl)] = g_info

    failing_srs: list[dict[str, Any]] = []
    for cname, cdict in categories_out.items():
        fl = cdict["floors"]
        low_b = fl["n_raw_data_sb_low_bins"]
        high_b = fl["n_raw_data_sb_high_bins"]
        for sr_i, (nq, nd, nlo, nhi) in enumerate(zip(fl["n_raw_qcd_pk"], fl["n_raw_data_sb"], low_b, high_b), start=1):
            low_ok = int(nlo) >= BOTH_SIDES_MIN_LOW_BINS
            high_ok = int(nhi) >= BOTH_SIDES_MIN_HIGH_BINS
            if int(nq) < 3 or int(nd) < 3 or (not low_ok) or (not high_ok):
                failing_srs.append(
                    {
                        "category": cname,
                        "sr": int(sr_i),
                        "n_raw_qcd_pk": int(nq),
                        "n_raw_data_sb": int(nd),
                        "n_raw_data_sb_low_bins": int(nlo),
                        "n_raw_data_sb_high_bins": int(nhi),
                        "both_sides_ok": bool(low_ok and high_ok),
                    }
                )
    both_sides_all_ok = all(bool(c["floors"]["both_sides_support_passed"]) for c in categories_out.values())
    summed_floors_summary = {
        "binding": bool(len(all_folds) == 5),
        "folds": list(all_folds),
        "min_raw_qcd_pk_required": 3,
        "min_raw_data_sb_required": 3,
        "min_data_sb_low_bins_required": BOTH_SIDES_MIN_LOW_BINS,
        "min_data_sb_high_bins_required": BOTH_SIDES_MIN_HIGH_BINS,
        "both_sides_support_passed": bool(both_sides_all_ok),
        "all_categories_pass": bool(len(failing_srs) == 0),
        "failing_srs": failing_srs,
        "decided_by": FLOOR_DECIDED_BY,
        "rule": FLOOR_RULE,
        "note": (
            "Binding 5-fold summed floor and both-sides SB check."
            if len(all_folds) == 5
            else "Single-fold pilot: binding floor check requires all 5 folds; both-sides SB and single-fold counts checked."
        ),
    }

    return {
        "fit_var": ref["fit_var"],
        "split_mode": ref["split_mode"],
        "folds": all_folds,
        "exposure": 1.0 if len(all_folds) == 5 else ref["exposure"],
        "variance_mode": ref["variance_mode"],
        "fail_near_min_vsc": float(fn_edge),
        "fail_subband_edges": ref.get("fail_subband_edges", list(FAIL_SUBBAND_EDGES)),
        "enabled_nuisances": enabled_nuisances,
        "tf_mode": TF_FORM,
        "tf_order_rule": get_tf_order_rule_metadata(),
        "both_sides_rule": {
            "decided_by": BOTH_SIDES_DECIDED_BY,
            "min_low_bins": BOTH_SIDES_MIN_LOW_BINS,
            "min_high_bins": BOTH_SIDES_MIN_HIGH_BINS,
        },
        "qcd_nc_tf_fit_mode": validate_qcd_nc_tf_fit_mode(ref.get("qcd_nc_tf_fit_mode", DEFAULT_QCD_NC_TF_FIT_MODE)),
        "allow_dev_pilot": bool(allow_dev_pilot),
        "dev_single_model_all_folds": bool(ref["dev_single_model_all_folds"]),
        "data_scale_info": ref["data_scale_info"],
        "labels": ref["labels"],
        "mreg_jms_jmr_proxy": ref.get("mreg_jms_jmr_proxy"),
        "arm": ref["arm"],
        "sample_names": sample_names,
        "sample_proc_stat": sample_proc_stat,
        "xsec_patterns": ref["xsec_patterns"],
        "xsec_by_sample": xsec_by_sample,
        "edges": npzs[0]["edges"],
        "window_bins": tuple(ref["window_bins"]),
        "stage3_gates_by_fold": stage3_gates_by_fold,
        "tfmc_order_by_cat": {c: int(v["tfmc_order"]) for c, v in categories_out.items()},
        "summed_floors_summary": summed_floors_summary,
        "categories": categories_out,
    }


# --------------------------------------------------------------------------- Fast 1D Score Grid for 4/5 DiffOpt


def build_1d_score_grid_for_diffopt(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    fit_var: str,
    split_mode: str,
    test_fold: int,
    variance_mode: str = "projected_run3",
    enabled_nuisances: Sequence[str] = ALL_15_NUISANCES,
    fail_near_min_vsc: float = FAIL_NEAR_VSC_MIN,
    n_score_bins: int = 384,
    allow_dev_pilot: bool = False,
    xsec_unc_json: str | Path = DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Build exact-moment 1D score grids and unbinned floor arrays strictly from `fold != test_fold`.

    Never reads `fold == test_fold` events anywhere (asserted per batch).
    """
    if variance_mode not in ("projected_run3", "scaled_current"):
        raise ValueError(f"Unsupported variance_mode {variance_mode!r}")
    active_var = validate_data_fit_var(fit_var)
    fn_edge, _ = validate_fail_near_min_vsc(fail_near_min_vsc)
    enabled_list = _validate_enabled_nuisances(enabled_nuisances)
    tf = int(test_fold)
    if not (0 <= tf <= 4):
        raise ValueError(f"test_fold must be in 0..4, got {test_fold}")
    va_fold = (tf + 1) % 5
    tr_folds = [g for g in range(5) if g not in (tf, va_fold)]
    non_test_folds = [g for g in range(5) if g != tf]
    assert tf not in non_test_folds

    mc_mf = load_and_validate_mc_manifest(mc_cache_dir, allow_dev_pilot=allow_dev_pilot)
    pre_mf, sco_mf, data_scale_255, scale_info = load_and_validate_data_manifests(
        data_prepass_dir,
        data_scored_dir,
        active_var,
        allow_dev_pilot=allow_dev_pilot,
        data_tasks_json=data_tasks_json,
    )

    cat_map = get_category_channel_map(split_mode)
    sample_names = list(mc_mf["sample_names"])
    n_samples = len(sample_names)
    proc_ids_by_sample = np.asarray(mc_mf["proc_ids_by_sample"], dtype=np.int8)
    sample_proc_stat = MC_GROUP_TO_STAT_PROC[proc_ids_by_sample]
    _, xsec_by_sample = load_xsec_unc_map(sample_names, xsec_unc_json=xsec_unc_json)

    enabled = set(enabled_list)
    need_theory = any(n in enabled for n in ("theory_pdf", "theory_scale", "theory_ps_isr", "theory_ps_fsr"))
    need_pu = "pileup" in enabled
    req_jet_vars = [v for v in JET_VARIATIONS if v.rsplit("_", 1)[0] in enabled]
    labels, proxy_meta = _build_labels_and_proxy_meta(active_var, enabled_list, mc_mf, jms_jmr_json)
    is_buffered = bool(mc_mf.get("mreg_proxy_pool_buffered", False))
    need_any_mreg_proxy = (active_var == "m_reg_w2p") and any(jv in MREG_PROXY_JMS_JMR_VARIATIONS for jv in req_jet_vars)
    proxy_params = load_jms_jmr_proxy_params(jms_jmr_json) if need_any_mreg_proxy else None
    sample_hash_lut = sample_names_to_u64_table(sample_names) if need_any_mreg_proxy else None
    task_meta_by_tid, sample_norm = load_prod_meta_index(prod_out)
    weight_255_by_sample = {s: float(sample_norm[s]["weight_255_scale"]) for s in sample_names}

    m_col = "m_sd" if active_var == "m_sd" else "m_reg"
    mbin_col = "m_sd_bin" if active_var == "m_sd" else "m_reg_bin"

    # Pass 1: Read compact score/weight/ch/fold arrays for quantile grid edges & exact discrete floor projection
    # Note: we only keep 1D float arrays needed for edges + exact floor projection (`qcd_pk` and `data_sb` scores).
    t_grid0 = time.monotonic()
    sig_scores_by_cat: dict[str, list[np.ndarray]] = {c: [] for c, _ in cat_map}
    sig_w_by_cat: dict[str, list[np.ndarray]] = {c: [] for c, _ in cat_map}
    all_scores_by_cat: dict[str, list[np.ndarray]] = {c: [] for c, _ in cat_map}
    qcd_pk_scores_by_cat: dict[str, list[np.ndarray]] = {c: [] for c, _ in cat_map}
    data_sb_scores_by_cat: dict[str, list[np.ndarray]] = {c: [] for c, _ in cat_map}
    data_sb_scores_mbin_parts: dict[str, list[list[np.ndarray]]] = {
        c: [[] for _ in range(N_MASS_BINS)] for c, _ in cat_map
    }

    for pq_str in mc_mf["parquet_paths_by_var"]["nominal"]:
        pf = pq.ParquetFile(pq_str)
        for batch in pf.iter_batches(batch_size=300_000, columns=["sig_logit", m_col, "w_255", "fold", "ch_id", "proc_id"]):
            tbl = pa.Table.from_batches([batch])
            fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
            keep = fold_b != tf
            if not np.any(keep):
                continue
            idx_k = np.flatnonzero(keep)
            assert not np.any(fold_b[idx_k] == tf)
            s_k = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            m_k = tbl[m_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            w_k = tbl["w_255"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            ch_k = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int8)
            pr_k = tbl["proc_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int8)

            for cat_name, ch_ids in cat_map:
                cm = np.isin(ch_k, ch_ids)
                if not np.any(cm):
                    continue
                all_scores_by_cat[cat_name].append(s_k[cm])
                sm_sig = cm & (pr_k <= 1) & (w_k > 0.0)
                if np.any(sm_sig):
                    sig_scores_by_cat[cat_name].append(s_k[sm_sig])
                    sig_w_by_cat[cat_name].append(w_k[sm_sig])
                sm_qpk = cm & (pr_k == 5) & (m_k >= QCD_PEAK_MIN_GEV) & (m_k <= QCD_PEAK_MAX_GEV)
                if np.any(sm_qpk):
                    qcd_pk_scores_by_cat[cat_name].append(s_k[sm_qpk])

    d_pq_path = Path(sco_mf["output_parquet"])
    if read_arrow_blinded_variable(d_pq_path) != active_var:
        raise ValueError(f"Arrow blinding mismatch in {d_pq_path}")
    d_pf = pq.ParquetFile(d_pq_path)
    for batch in d_pf.iter_batches(batch_size=300_000, columns=["sig_logit", m_col, mbin_col, "fit_vsc", "fold", "ch_id"]):
        tbl = pa.Table.from_batches([batch])
        fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
        keep = fold_b != tf
        if not np.any(keep):
            continue
        idx_k = np.flatnonzero(keep)
        assert not np.any(fold_b[idx_k] == tf)
        s_k = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
        m_k = tbl[m_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
        mb_k = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
        vsc_k = tbl["fit_vsc"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
        ch_k = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int8)
        if np.any((vsc_k >= 0.10) & (m_k >= BLIND_MASS_MIN_GEV) & (m_k <= BLIND_MASS_MAX_GEV)):
            raise AssertionError("BLINDING VIOLATION in Data Pass_sb")
        for cat_name, ch_ids in cat_map:
            cm = np.isin(ch_k, ch_ids)
            if np.any(cm):
                s_c = s_k[cm]
                mb_c = mb_k[cm]
                data_sb_scores_by_cat[cat_name].append(s_c)
                for jb in SIDEBAND_BINS:
                    jm = mb_c == jb
                    if np.any(jm):
                        data_sb_scores_mbin_parts[cat_name][jb].append(s_c[jm])

    # Build quantile score edges per category (half signal-weighted + half all-MC/data range)
    grid_by_cat: dict[str, dict[str, Any]] = {}
    G = int(n_score_bins)
    n_ratios = 2 + (116 if need_theory else 0)  # [pu_up, pu_dn, pdf(101), alphas(2), scale(9), ps(4)]
    n_jet = len(req_jet_vars)

    for cat_name, _ in cat_map:
        s_sig = np.concatenate(sig_scores_by_cat[cat_name]) if sig_scores_by_cat[cat_name] else np.zeros(0)
        w_sig = np.concatenate(sig_w_by_cat[cat_name]) if sig_w_by_cat[cat_name] else np.zeros(0)
        s_all = np.concatenate(all_scores_by_cat[cat_name]) if all_scores_by_cat[cat_name] else np.array([0.0])
        s_dsb = np.concatenate(data_sb_scores_by_cat[cat_name]) if data_sb_scores_by_cat[cat_name] else np.zeros(0)
        s_qpk = np.concatenate(qcd_pk_scores_by_cat[cat_name]) if qcd_pk_scores_by_cat[cat_name] else np.zeros(0)

        lo_g = float(min(np.min(s_all), np.min(s_dsb) if len(s_dsb) else np.min(s_all))) - 1e-4
        hi_g = float(max(np.max(s_all), np.max(s_dsb) if len(s_dsb) else np.max(s_all))) + 1e-4

        if len(s_sig) > 10 and float(np.sum(w_sig)) > 0.0:
            ord_s = np.argsort(s_sig)
            cw = np.cumsum(w_sig[ord_s]) / float(np.sum(w_sig))
            q_sig = np.interp(np.linspace(0.02, 0.998, max(G // 2, 16)), cw, s_sig[ord_s])
        else:
            q_sig = np.linspace(lo_g, hi_g, max(G // 2, 16))
        q_unif = np.linspace(lo_g, hi_g, G + 1 - len(q_sig))
        raw_edges = np.unique(np.concatenate([[lo_g], q_sig, q_unif, [hi_g]]))
        while len(raw_edges) < 16:
            raw_edges = np.linspace(lo_g, hi_g, 64)
        # Re-interpolate to exact G bins if needed, or keep len(raw_edges)-1
        score_edges = np.unique(np.interp(np.linspace(0.0, 1.0, G + 1), np.linspace(0.0, 1.0, len(raw_edges)), raw_edges))
        g_cnt = len(score_edges) - 1

        data_sb_scores_by_mbin: list[np.ndarray] = []
        data_sb_max_by_mbin = np.full(N_MASS_BINS, -np.inf, dtype=np.float64)
        for jb in range(N_MASS_BINS):
            parts_j = data_sb_scores_mbin_parts[cat_name][jb]
            if parts_j:
                arr_j = np.sort(np.concatenate(parts_j))
                data_sb_scores_by_mbin.append(arr_j)
                data_sb_max_by_mbin[jb] = float(arr_j[-1])
            else:
                data_sb_scores_by_mbin.append(np.zeros(0, dtype=np.float64))

        # 2 splits: 0 = tr_folds (expo 5/3), 1 = va_fold (expo 5/1)
        grid_by_cat[cat_name] = {
            "score_edges": score_edges,
            "n_bins_score": g_cnt,
            "s_wsum": np.zeros((2, g_cnt), dtype=np.float64),
            "s_sw": np.zeros((2, g_cnt), dtype=np.float64),
            "T": np.zeros((2, g_cnt, 5, N_MASS_BINS), dtype=np.float64),
            "S2": np.zeros((2, g_cnt, 5, N_MASS_BINS), dtype=np.float64),
            "T_qcd_tr_folds": np.zeros((len(tr_folds), g_cnt, N_MASS_BINS), dtype=np.float64),
            "F_qcd_tr_folds": np.zeros((len(tr_folds), N_MASS_BINS), dtype=np.float64),
            "Ts": np.zeros((2, g_cnt, n_samples, N_MASS_BINS), dtype=np.float64),
            "Y_ratios": np.zeros((2, g_cnt, 5, N_MASS_BINS, n_ratios), dtype=np.float64),
            "Y2_ratios": np.zeros((2, g_cnt, 5, N_MASS_BINS, n_ratios), dtype=np.float64),
            "Yjet": np.zeros((2, n_jet, g_cnt, 5, N_MASS_BINS), dtype=np.float64),
            "Y2jet": np.zeros((2, n_jet, g_cnt, 5, N_MASS_BINS), dtype=np.float64),
            "VV_T": np.zeros((2, g_cnt, N_MASS_BINS), dtype=np.float64),
            "VV_S2": np.zeros((2, g_cnt, N_MASS_BINS), dtype=np.float64),
            "n_raw_qcd_pk_grid": np.zeros((2, g_cnt), dtype=np.float64),
            "data_T_sb": np.zeros((2, g_cnt, N_MASS_BINS), dtype=np.float64),
            "data_S2_sb": np.zeros((2, g_cnt, N_MASS_BINS), dtype=np.float64),
            "n_raw_data_sb_grid": np.zeros((2, g_cnt), dtype=np.float64),
            "data_sb_cnt_mbin": np.zeros((g_cnt, N_MASS_BINS), dtype=np.float64),
            "qcd_pk_scores": np.sort(s_qpk),
            "data_sb_scores": np.sort(s_dsb),
            "data_sb_scores_by_mbin": data_sb_scores_by_mbin,
            "data_sb_max_by_mbin": data_sb_max_by_mbin,
        }

    del sig_scores_by_cat, sig_w_by_cat, all_scores_by_cat, qcd_pk_scores_by_cat, data_sb_scores_by_cat, data_sb_scores_mbin_parts
    print(f"  [grid {mc_mf['arm']} {active_var} split={split_mode} fold={tf}] Pass 1 edges+floors: {time.monotonic() - t_grid0:.1f}s", flush=True)

    def _score_to_gbin(s: np.ndarray, edges: np.ndarray) -> np.ndarray:
        g = np.searchsorted(edges, s, side="right") - 1
        return np.clip(g, 0, len(edges) - 2).astype(np.int64)

    # Pass 2: Accumulate exact nominal + PU + theory moments on tr_folds (split 0) and va_fold (split 1)
    t_p2 = time.monotonic()
    nom_cols = ["sig_logit", m_col, mbin_col, "w_255", "w_base_sq", "fold", "ch_id", "proc_id", "sample_id", "task_id", "row_idx", "event"]
    if need_pu:
        nom_cols.extend(["pu_ratio_up", "pu_ratio_down"])

    ch_to_cat_arr = np.full(5, -1, dtype=np.int64)
    for c_idx, (_, ch_ids) in enumerate(cat_map):
        for cid in ch_ids:
            ch_to_cat_arr[int(cid)] = c_idx

    expo_by_split = {0: 5.0 / float(len(tr_folds)), 1: 5.0}
    tr_fold_pos_lut = np.full(8, -1, dtype=np.int64)
    for fp_i, f_id in enumerate(tr_folds):
        tr_fold_pos_lut[int(f_id)] = fp_i
    th_cache_grid: dict[int, tuple[pa.Table, bool]] = {}

    for pq_str in mc_mf["parquet_paths_by_var"]["nominal"]:
        pf = pq.ParquetFile(pq_str)
        for batch in pf.iter_batches(batch_size=200_000, columns=nom_cols):
            tbl = pa.Table.from_batches([batch])
            fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
            keep = fold_b != tf
            if not np.any(keep):
                continue
            idx_k = np.flatnonzero(keep)
            fl = fold_b[idx_k]
            assert not np.any(fl == tf)
            sp_idx_all = np.where(fl == va_fold, 1, 0).astype(np.int8)
            tr_pos_all = tr_fold_pos_lut[np.clip(fl, 0, 7)]
            sig_lg = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            m_val = tbl[m_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
            w_raw = tbl["w_255"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            w2_raw = tbl["w_base_sq"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
            ch_arr = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
            pr_raw = tbl["proc_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
            sa_arr = tbl["sample_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
            tid_arr = tbl["task_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
            ridx_arr = tbl["row_idx"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int32)
            ev_arr = tbl["event"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
            pu_u = tbl["pu_ratio_up"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64) if need_pu else None
            pu_d = tbl["pu_ratio_down"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64) if need_pu else None

            cat_of_row = ch_to_cat_arr[ch_arr]
            gb_all = np.zeros(len(sig_lg), dtype=np.int64)
            for ci, (cat_name, _) in enumerate(cat_map):
                cm = cat_of_row == ci
                if not np.any(cm):
                    continue
                gd = grid_by_cat[cat_name]
                g_cnt = gd["n_bins_score"]
                gb_c = _score_to_gbin(sig_lg[cm], gd["score_edges"])
                gb_all[cm] = gb_c
                sp_c = sp_idx_all[cm]
                tr_pos_c = tr_pos_all[cm]
                mb_c = m_bin[cm]
                m_c = m_val[cm]
                s_c = sig_lg[cm]
                pr_c = MC_GROUP_TO_STAT_PROC[pr_raw[cm]].astype(np.int64)
                sa_c = sa_arr[cm]
                wr_c = w_raw[cm]
                w2r_c = w2_raw[cm]

                # Exposure per split (second moment scales as exposure**2)
                exp_c = np.where(sp_c == 1, expo_by_split[1], expo_by_split[0])
                w_c = wr_c * exp_c
                w2_c = w2r_c * (exp_c * exp_c)

                for sp_val in (0, 1):
                    sm = sp_c == sp_val
                    if not np.any(sm):
                        continue
                    gb_s = gb_c[sm]
                    mb_s = mb_c[sm]
                    pr_s = pr_c[sm]
                    sa_s = sa_c[sm]
                    w_s = w_c[sm]
                    w2_s = w2_c[sm]
                    s_s = s_c[sm]

                    abs_w = np.abs(w_s)
                    gd["s_wsum"][sp_val] += np.bincount(gb_s, weights=abs_w * s_s, minlength=g_cnt)
                    gd["s_sw"][sp_val] += np.bincount(gb_s, weights=abs_w, minlength=g_cnt)

                    flat_p = gb_s * (5 * N_MASS_BINS) + pr_s * N_MASS_BINS + mb_s
                    gd["T"][sp_val] += np.bincount(flat_p, weights=w_s, minlength=g_cnt * 5 * N_MASS_BINS).reshape(g_cnt, 5, N_MASS_BINS)
                    gd["S2"][sp_val] += np.bincount(flat_p, weights=w2_s, minlength=g_cnt * 5 * N_MASS_BINS).reshape(g_cnt, 5, N_MASS_BINS)
                    if sp_val == 0:
                        q_m = (pr_s == STAT_QCD) & (tr_pos_c[sm] >= 0)
                        if np.any(q_m):
                            flat_fq = tr_pos_c[sm][q_m] * (g_cnt * N_MASS_BINS) + gb_s[q_m] * N_MASS_BINS + mb_s[q_m]
                            gd["T_qcd_tr_folds"] += np.bincount(
                                flat_fq, weights=w_s[q_m], minlength=len(tr_folds) * g_cnt * N_MASS_BINS
                            ).reshape(len(tr_folds), g_cnt, N_MASS_BINS)

                    flat_sa = gb_s * (n_samples * N_MASS_BINS) + sa_s * N_MASS_BINS + mb_s
                    gd["Ts"][sp_val] += np.bincount(flat_sa, weights=w_s, minlength=g_cnt * n_samples * N_MASS_BINS).reshape(g_cnt, n_samples, N_MASS_BINS)

                    vv_m = pr_s == STAT_VV
                    if np.any(vv_m):
                        flat_vv = gb_s[vv_m] * N_MASS_BINS + mb_s[vv_m]
                        gd["VV_T"][sp_val] += np.bincount(flat_vv, weights=w_s[vv_m], minlength=g_cnt * N_MASS_BINS).reshape(g_cnt, N_MASS_BINS)
                        gd["VV_S2"][sp_val] += np.bincount(flat_vv, weights=w2_s[vv_m], minlength=g_cnt * N_MASS_BINS).reshape(g_cnt, N_MASS_BINS)

                    qpk_m = (pr_s == STAT_QCD) & (m_c[sm] >= QCD_PEAK_MIN_GEV) & (m_c[sm] <= QCD_PEAK_MAX_GEV)
                    if np.any(qpk_m):
                        gd["n_raw_qcd_pk_grid"][sp_val] += np.bincount(gb_s[qpk_m], minlength=g_cnt).astype(np.float64)

                # Mass-binned PU ratios
                if need_pu:
                    assert pu_u is not None and pu_d is not None
                    pu_uc = pu_u[cm]
                    pu_dc = pu_d[cm]
                    for sp_val in (0, 1):
                        sm_w = sp_c == sp_val
                        if not np.any(sm_w):
                            continue
                        flat_rm = gb_c[sm_w] * (5 * N_MASS_BINS) + pr_c[sm_w] * N_MASS_BINS + mb_c[sm_w]
                        n_rm = g_cnt * 5 * N_MASS_BINS
                        ww = w_c[sm_w]
                        w2w = w2_c[sm_w]
                        gd["Y_ratios"][sp_val, :, :, :, 0] += np.bincount(flat_rm, weights=ww * pu_uc[sm_w], minlength=n_rm).reshape(g_cnt, 5, N_MASS_BINS)
                        gd["Y2_ratios"][sp_val, :, :, :, 0] += np.bincount(flat_rm, weights=w2w * (pu_uc[sm_w] ** 2), minlength=n_rm).reshape(g_cnt, 5, N_MASS_BINS)
                        gd["Y_ratios"][sp_val, :, :, :, 1] += np.bincount(flat_rm, weights=ww * pu_dc[sm_w], minlength=n_rm).reshape(g_cnt, 5, N_MASS_BINS)
                        gd["Y2_ratios"][sp_val, :, :, :, 1] += np.bincount(flat_rm, weights=w2w * (pu_dc[sm_w] ** 2), minlength=n_rm).reshape(g_cnt, 5, N_MASS_BINS)

            # Hoist theory join outside cat_map so each theory file is read once across all categories
            if need_theory:
                pr_stat_all = MC_GROUP_TO_STAT_PROC[pr_raw].astype(np.int64)
                nq_idx = np.flatnonzero((pr_stat_all != STAT_QCD) & (cat_of_row >= 0))
                if len(nq_idx) > 0:
                    tids_w = tid_arr[nq_idx]
                    ridx_w = ridx_arr[nq_idx]
                    ev_w = ev_arr[nq_idx]
                    wraw_w = w_raw[nq_idx]
                    exp_w = np.where(sp_idx_all[nq_idx] == 1, expo_by_split[1], expo_by_split[0])
                    ww_w = wraw_w * exp_w
                    w2w_w = w2_raw[nq_idx] * (exp_w * exp_w)
                    sp_w = sp_idx_all[nq_idx]
                    gb_w = gb_all[nq_idx]
                    pr_w = pr_stat_all[nq_idx]
                    mb_w = m_bin[nq_idx]
                    cat_w = cat_of_row[nq_idx]

                    for tid_u in np.unique(tids_w):
                        tm = tids_w == tid_u
                        tmeta = task_meta_by_tid[int(tid_u)]
                        w_scale = weight_255_by_sample[tmeta["sample"]]
                        th = load_theory_for_task_rows(
                            tmeta,
                            w_scale,
                            ridx_w[tm],
                            ev_w[tm],
                            wraw_w[tm],
                            table_cache=th_cache_grid,
                        )
                        n_t = int(np.sum(tm))
                        r_mat = np.ones((n_t, 116), dtype=np.float64)
                        r_mat[:, 0:101] = th["pdf"]
                        if th["alphas"] is not None:
                            r_mat[:, 101:103] = th["alphas"]
                        r_mat[:, 103:112] = th["scale"]
                        r_mat[:, 112:116] = th["ps"]

                        sp_t = sp_w[tm]
                        gb_t = gb_w[tm]
                        pr_t = pr_w[tm]
                        mb_t = mb_w[tm]
                        ww_t = ww_w[tm]
                        w2w_t = w2w_w[tm]
                        cat_t = cat_w[tm]

                        for ci, (cat_name, _) in enumerate(cat_map):
                            cm_c = cat_t == ci
                            if not np.any(cm_c):
                                continue
                            gd = grid_by_cat[cat_name]
                            for sp_val in (0, 1):
                                sm_t = cm_c & (sp_t == sp_val)
                                if not np.any(sm_t):
                                    continue
                                flat_gm = gb_t[sm_t] * (5 * N_MASS_BINS) + pr_t[sm_t] * N_MASS_BINS + mb_t[sm_t]
                                u_keys, inv = np.unique(flat_gm, return_inverse=True)
                                n_u = len(u_keys)
                                w_sub = ww_t[sm_t]
                                w2_sub = w2w_t[sm_t]
                                rm_sub = r_mat[sm_t]
                                g_u = u_keys // (5 * N_MASS_BINS)
                                rem_u = u_keys % (5 * N_MASS_BINS)
                                p_u = rem_u // N_MASS_BINS
                                m_u = rem_u % N_MASS_BINS
                                y_add = np.empty((n_u, 116), dtype=np.float64)
                                y2_add = np.empty((n_u, 116), dtype=np.float64)
                                for col_i in range(116):
                                    rc_s = rm_sub[:, col_i]
                                    y_add[:, col_i] = np.bincount(inv, weights=w_sub * rc_s, minlength=n_u)
                                    y2_add[:, col_i] = np.bincount(inv, weights=w2_sub * (rc_s ** 2), minlength=n_u)
                                gd["Y_ratios"][sp_val, g_u, p_u, m_u, 2:] += y_add
                                gd["Y2_ratios"][sp_val, g_u, p_u, m_u, 2:] += y2_add

    th_cache_grid.clear()
    print(f"  [grid {mc_mf['arm']} {active_var} split={split_mode} fold={tf}] Pass 2 nom+PU+theory: {time.monotonic() - t_p2:.1f}s", flush=True)

    # Pass 3: Jet variations (mass-binned across [20, 250] GeV; m_reg,W2p proxy JMS/JMR & raw m_SD pool guard)
    t_p3 = time.monotonic()
    for j_idx, jv in enumerate(req_jet_vars):
        need_proxy_here = (active_var == "m_reg_w2p") and (jv in MREG_PROXY_JMS_JMR_VARIATIONS)
        need_msd_raw_guard = (active_var == "m_sd") and (jv in MREG_PROXY_JMS_JMR_VARIATIONS) and is_buffered
        if need_proxy_here:
            jet_cols = [
                "sig_logit", "m_sd", "m_reg", "w_255", "w_base_sq",
                "fold", "ch_id", "proc_id", "sample_id", "task_id", "row_idx", "event",
            ]
        elif need_msd_raw_guard:
            jet_cols = ["sig_logit", "m_sd", "m_reg", mbin_col, "w_255", "w_base_sq", "fold", "ch_id", "proc_id"]
        else:
            jet_cols = ["sig_logit", mbin_col, "w_255", "w_base_sq", "fold", "ch_id", "proc_id"]

        for pq_str in mc_mf["parquet_paths_by_var"][jv]:
            pf = pq.ParquetFile(pq_str)
            for batch in pf.iter_batches(batch_size=300_000, columns=jet_cols):
                tbl = pa.Table.from_batches([batch])
                fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
                keep = fold_b != tf
                if not np.any(keep):
                    continue
                idx_k = np.flatnonzero(keep)
                assert not np.any(fold_b[idx_k] == tf)
                if need_proxy_here:
                    msd_k = tbl["m_sd"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                    mreg_k = tbl["m_reg"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                    samp_k = tbl["sample_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
                    tid_k = tbl["task_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
                    ridx_k = tbl["row_idx"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
                    ev_k = tbl["event"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
                    _, in_mreg_px, mbin_px = apply_mreg_proxy_jms_jmr(
                        mreg_k,
                        jv,
                        sample_id=samp_k,
                        task_id=tid_k,
                        row_idx=ridx_k,
                        event=ev_k,
                        proxy_params=proxy_params,
                        sample_hash_lut=sample_hash_lut,
                    )
                    in_msd = np.isfinite(msd_k) & (msd_k >= POOL_MASS_MIN_GEV) & (msd_k <= POOL_MASS_MAX_GEV)
                    keep_sub = in_msd & in_mreg_px
                    if not np.any(keep_sub):
                        continue
                    idx_k = idx_k[keep_sub]
                    m_bin = mbin_px[keep_sub].astype(np.int64)
                elif need_msd_raw_guard:
                    msd_k = tbl["m_sd"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                    mreg_k = tbl["m_reg"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                    keep_sub = (
                        np.isfinite(msd_k) & (msd_k >= POOL_MASS_MIN_GEV) & (msd_k <= POOL_MASS_MAX_GEV)
                        & np.isfinite(mreg_k) & (mreg_k >= POOL_MASS_MIN_GEV) & (mreg_k <= POOL_MASS_MAX_GEV)
                    )
                    if not np.any(keep_sub):
                        continue
                    idx_k = idx_k[keep_sub]
                    m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
                else:
                    m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)

                fl = fold_b[idx_k]
                assert not np.any(fl == tf)
                sp_idx_all = np.where(fl == va_fold, 1, 0).astype(np.int8)
                sig_lg = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                w_raw = tbl["w_255"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                w2_raw = tbl["w_base_sq"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
                ch_arr = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
                pr_arr = MC_GROUP_TO_STAT_PROC[tbl["proc_id"].to_numpy(zero_copy_only=False)[idx_k]].astype(np.int64)

                for cat_name, ch_ids in cat_map:
                    cm = np.isin(ch_arr, ch_ids)
                    if not np.any(cm):
                        continue
                    gd = grid_by_cat[cat_name]
                    g_cnt = gd["n_bins_score"]
                    gb_c = _score_to_gbin(sig_lg[cm], gd["score_edges"])
                    mb_c = m_bin[cm]
                    sp_c = sp_idx_all[cm]
                    pr_c = pr_arr[cm]
                    exp_c = np.where(sp_c == 1, expo_by_split[1], expo_by_split[0])
                    w_c = w_raw[cm] * exp_c
                    w2_c = w2_raw[cm] * (exp_c * exp_c)

                    for sp_val in (0, 1):
                        sm = sp_c == sp_val
                        if not np.any(sm):
                            continue
                        flat = gb_c[sm] * (5 * N_MASS_BINS) + pr_c[sm] * N_MASS_BINS + mb_c[sm]
                        n_tot = g_cnt * 5 * N_MASS_BINS
                        gd["Yjet"][sp_val, j_idx] += np.bincount(flat, weights=w_c[sm], minlength=n_tot).reshape(g_cnt, 5, N_MASS_BINS)
                        gd["Y2jet"][sp_val, j_idx] += np.bincount(flat, weights=w2_c[sm], minlength=n_tot).reshape(g_cnt, 5, N_MASS_BINS)

    # Pass 4: Data Pass_sb into score grid (using ALL 4 non_test_folds with exposure 5/4)
    print(f"  [grid {mc_mf['arm']} {active_var} split={split_mode} fold={tf}] Pass 3 jet vars: {time.monotonic() - t_p3:.1f}s", flush=True)
    # Pass 4: Data Pass_sb (fold-matched per split sp_val=0:tr_folds, 1:va_fold) + non_test_folds unbinned floors
    t_p4 = time.monotonic()
    expo_data_45 = 5.0 / float(len(non_test_folds))
    expo_data_tr = float(expo_by_split[0])
    expo_data_va = float(expo_by_split[1])
    w_d_tr = data_scale_255 * expo_data_tr
    w_d_va = data_scale_255 * expo_data_va
    if variance_mode == "projected_run3":
        w2_d_tr = data_scale_255 * (expo_data_tr ** 2)
        w2_d_va = data_scale_255 * (expo_data_va ** 2)
    else:
        w2_d_tr = (data_scale_255 ** 2) * (expo_data_tr ** 2)
        w2_d_va = (data_scale_255 ** 2) * (expo_data_va ** 2)
    expo_data_45_sq = expo_data_45 * expo_data_45

    for batch in d_pf.iter_batches(batch_size=300_000, columns=["sig_logit", m_col, mbin_col, "fit_vsc", "fold", "ch_id"]):
        tbl = pa.Table.from_batches([batch])
        fold_b = tbl["fold"].to_numpy(zero_copy_only=False).astype(np.int8)
        keep = fold_b != tf
        if not np.any(keep):
            continue
        idx_k = np.flatnonzero(keep)
        fl_d = fold_b[idx_k]
        assert not np.any(fl_d == tf)
        sig_lg = tbl["sig_logit"].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
        m_val = tbl[m_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.float64)
        m_bin = tbl[mbin_col].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)
        ch_arr = tbl["ch_id"].to_numpy(zero_copy_only=False)[idx_k].astype(np.int64)

        for cat_name, ch_ids in cat_map:
            cm = np.isin(ch_arr, ch_ids)
            if not np.any(cm):
                continue
            gd = grid_by_cat[cat_name]
            g_cnt = gd["n_bins_score"]
            gb_c = _score_to_gbin(sig_lg[cm], gd["score_edges"])
            mb_c = m_bin[cm]
            flat = gb_c * N_MASS_BINS + mb_c
            cnt_add = np.bincount(flat, minlength=g_cnt * N_MASS_BINS).reshape(g_cnt, N_MASS_BINS).astype(np.float64)
            cnt_g = np.bincount(gb_c, minlength=g_cnt).astype(np.float64)
            # Keep 4/5 non_test_folds unbinned/grid raw counts for #241 / #250 Q4 floors & support barriers
            gd["data_sb_cnt_mbin"] += cnt_add
            gd["n_raw_data_sb_grid"][0] += cnt_g
            gd["n_raw_data_sb_grid"][1] += cnt_g
            # Fold-match Data Pass_sb yield/variance moments to sp_val=0 (tr_folds) and sp_val=1 (va_fold)
            fl_c = fl_d[cm]
            is_va = fl_c == va_fold
            for sp_val, sp_mask, w_d, w2_d in (
                (0, ~is_va, w_d_tr, w2_d_tr),
                (1, is_va, w_d_va, w2_d_va),
            ):
                if not np.any(sp_mask):
                    continue
                flat_s = gb_c[sp_mask] * N_MASS_BINS + mb_c[sp_mask]
                cnt_s = np.bincount(flat_s, minlength=g_cnt * N_MASS_BINS).reshape(g_cnt, N_MASS_BINS).astype(np.float64)
                gd["data_T_sb"][sp_val] += cnt_s * w_d
                gd["data_S2_sb"][sp_val] += cnt_s * w2_d

    # Finalize bin centres + Fail_near base histograms per split (0: tr_folds, 1: va_fold; plus non_test_folds reference)
    fail_nom_tr = _read_fail_hists_for_folds(
        Path(mc_mf["fail_hists_by_var"]["nominal"]),
        tr_folds,
        active_var,
        sample_proc_stat,
        expo_by_split[0],
        fail_near_min_vsc=fn_edge,
    )
    fail_nom_va = _read_fail_hists_for_folds(
        Path(mc_mf["fail_hists_by_var"]["nominal"]),
        [va_fold],
        active_var,
        sample_proc_stat,
        expo_by_split[1],
        fail_near_min_vsc=fn_edge,
    )

    d_fail_45 = _read_data_fail_hists_for_folds(
        Path(pre_mf["fail_hists_npz"]),
        non_test_folds,
        fail_near_min_vsc=fn_edge,
    )
    d_fail_tr = _read_data_fail_hists_for_folds(
        Path(pre_mf["fail_hists_npz"]),
        tr_folds,
        fail_near_min_vsc=fn_edge,
    )
    d_fail_va = _read_data_fail_hists_for_folds(
        Path(pre_mf["fail_hists_npz"]),
        [va_fold],
        fail_near_min_vsc=fn_edge,
    )
    d_fn_raw_45 = d_fail_45["d_fn_raw_ch"]
    d_ff_raw_45 = d_fail_45["d_ff_raw_ch"]

    for cat_name, ch_ids in cat_map:
        gd = grid_by_cat[cat_name]
        ch_idx = np.asarray(ch_ids, dtype=np.int64)
        edges = gd["score_edges"]
        mid = 0.5 * (edges[:-1] + edges[1:])
        sw_tot = gd["s_sw"].sum(axis=0)
        wsum_tot = gd["s_wsum"].sum(axis=0)
        gd["s_center"] = np.where(sw_tot > 0.0, wsum_tot / np.where(sw_tot > 0.0, sw_tot, 1.0), mid)

        d_fn_y = d_fn_raw_45[ch_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * expo_data_45)
        d_ff_y = d_ff_raw_45[ch_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * expo_data_45)
        if variance_mode == "projected_run3":
            d_fn_v = d_fn_raw_45[ch_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * expo_data_45_sq)
            d_ff_v = d_ff_raw_45[ch_idx].sum(axis=0).astype(np.float64) * (data_scale_255 * expo_data_45_sq)
        else:
            d_fn_v = d_fn_raw_45[ch_idx].sum(axis=0).astype(np.float64) * ((data_scale_255 ** 2) * expo_data_45_sq)
            d_ff_v = d_ff_raw_45[ch_idx].sum(axis=0).astype(np.float64) * ((data_scale_255 ** 2) * expo_data_45_sq)

        gd["data_fail_near_T"] = d_fn_y
        gd["data_fail_near_S2"] = d_fn_v
        gd["data_fail_far_T"] = d_ff_y
        gd["data_fail_far_S2"] = d_ff_v

        for sp_val, d_fail_sp, expo_sp in (
            (0, d_fail_tr, expo_data_tr),
            (1, d_fail_va, expo_data_va),
        ):
            d_fn_sp_raw = d_fail_sp["d_fn_raw_ch"][ch_idx].sum(axis=0).astype(np.float64)
            gd[f"data_fail_near_T_{sp_val}"] = d_fn_sp_raw * (data_scale_255 * expo_sp)
            if variance_mode == "projected_run3":
                gd[f"data_fail_near_S2_{sp_val}"] = d_fn_sp_raw * (data_scale_255 * (expo_sp ** 2))
            else:
                gd[f"data_fail_near_S2_{sp_val}"] = d_fn_sp_raw * ((data_scale_255 ** 2) * (expo_sp ** 2))

        for sp_val, fn_src in ((0, fail_nom_tr), (1, fail_nom_va)):
            fn_y_cat = fn_src["fn_y_samp"][:, ch_idx, :].sum(axis=1)
            fn_v_cat = fn_src["fn_v_samp"][:, ch_idx, :].sum(axis=1)
            ff_y_cat = fn_src["ff_y_samp"][:, ch_idx, :].sum(axis=1)
            T_fail = np.zeros((5, N_MASS_BINS), dtype=np.float64)
            S2_fail = np.zeros((5, N_MASS_BINS), dtype=np.float64)
            T_fail_far_ewk = np.zeros(N_MASS_BINS, dtype=np.float64)
            for p_stat in range(5):
                sm = sample_proc_stat == p_stat
                if np.any(sm):
                    T_fail[p_stat] = np.maximum(fn_y_cat[sm].sum(axis=0), 0.0)
                    S2_fail[p_stat] = np.maximum(fn_v_cat[sm].sum(axis=0), 0.0)
                    if STAT_TOP <= p_stat < STAT_QCD:
                        T_fail_far_ewk += np.maximum(ff_y_cat[sm].sum(axis=0), 0.0)
            gd[f"T_fail_{sp_val}"] = T_fail
            gd[f"S2_fail_{sp_val}"] = S2_fail
            gd[f"T_fail_far_ewk_{sp_val}"] = T_fail_far_ewk
        gd["F_qcd_tr_folds"] = np.maximum(fail_nom_tr["fn_y_qcd_by_fold"][:, ch_idx, :].sum(axis=1), 0.0)

    print(f"  [grid {mc_mf['arm']} {active_var} split={split_mode} fold={tf}] Pass 4 data+finalize: {time.monotonic() - t_p4:.1f}s (total {time.monotonic() - t_grid0:.1f}s)", flush=True)

    return {
        "fit_var": active_var,
        "split_mode": split_mode,
        "test_fold": tf,
        "va_fold": va_fold,
        "tr_folds": tr_folds,
        "non_test_folds": non_test_folds,
        "expo_by_split": [float(expo_by_split[0]), float(expo_by_split[1])],
        "variance_mode": variance_mode,
        "fail_near_min_vsc": float(fn_edge),
        "fail_subband_edges": list(FAIL_SUBBAND_EDGES),
        "enabled_nuisances": enabled_list,
        "req_jet_vars": req_jet_vars,
        "need_pu": need_pu,
        "need_theory": need_theory,
        "allow_dev_pilot": bool(allow_dev_pilot),
        "dev_single_model_all_folds": bool(mc_mf.get("dev_single_model_all_folds", False)),
        "data_scale_info": scale_info,
        "labels": labels,
        "mreg_jms_jmr_proxy": proxy_meta,
        "arm": mc_mf["arm"],
        "sample_names": sample_names,
        "sample_proc_stat": sample_proc_stat,
        "xsec_by_sample": xsec_by_sample,
        "edges": MASS_EDGES,
        "window_bins": WINDOW_BINS,
        "categories": grid_by_cat,
    }
