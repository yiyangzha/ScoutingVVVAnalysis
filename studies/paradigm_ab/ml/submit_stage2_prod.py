#!/usr/bin/env python3
"""Production Slurm submission planner & launcher for Stage-2 (27 arms x 5 folds, NOT auto-submitted).

Enforces:
  - Default input arrays_v2/ml_dataset_v26.npz
  - Single unified rate-table-driven walltime function compute_walltime():
      measured_rate x configured_max_work x 1.5, rounded up to the hour, capped at Slurm association MaxWall (14 days = 336h)
  - Strict CPU/GPU node separation:
      GPU jobs on hammer-f (--gres=gpu:1, excluding stalled/down/drained GPU nodes)
      CPU jobs split deterministically 3:4 by expected hours between hammer-f CPU-only (f013..f015)
      and hammer-g CPU-only (g000,g002,g004,g005), never on GPU nodes
  - GPU jobs submitted before CPU jobs, with fold-0 family/split representatives leading
  - Strict refusal if any target output directory already exists and is non-empty
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from locations import DATA_DIR, ML_DIR, ML_JAX_PY, SRC, VVV_PY
from stage2_common import load_stage2_config, resolve_latest_complete_fold_dir

DEFAULT_CFG = Path(__file__).resolve().parent / "stage2_arms.yaml"
DEFAULT_NPZ = DATA_DIR / "arrays_v2" / "ml_dataset_v26.npz"
DEFAULT_OUT = DATA_DIR / "stage2_prod"

PROJECT_SEARCH_ROOTS = (ML_DIR, SRC)

MAX_WALLTIME_HOURS = 14 * 24  # 336h = 14-00:00:00 Slurm association MaxWall (sacctmgr show assoc user=$USER on cms/cms-f/cms-g/cms-express, overriding 30-00:00:00 partition MaxTime)
PROD_NICE = 10000  # Lower production priority so later dev/verification jobs are not starved

GPU_PARTITION = "hammer-f"
GPU_EXCLUDE = "hammer-f000,hammer-f002,hammer-f005,hammer-f007,hammer-f009"

CPU_PARTITIONS: dict[str, dict[str, Any]] = {
    "hammer-f": {
        "usable_nodes": 3,  # hammer-f013..hammer-f015
        "exclude": "hammer-f[000-012]",
    },
    "hammer-g": {
        "usable_nodes": 4,  # hammer-g000, hammer-g002, hammer-g004, hammer-g005
        "exclude": "hammer-g001,hammer-g003",
    },
}

_STEPS_BS1024 = {
    "per_ch": 4033,
    "2ch": 4031,
    "1ch": 4030,
}

_TRIAL_MULTS = {
    ("plr", "per_ch"): (1.000, 1.001, 1.150, 0.953),
    ("epart", "per_ch"): (1.000, 1.205, 1.288, 1.144),
    ("epart", "2ch"): (1.000, 1.107, 2.036, 1.422),
    ("epart", "1ch"): (1.000, 1.431, 1.853, 1.588),
}

# Measured cls8 / binary step-time ratio on Tesla T4 from audits/task11_t4_bench.json (lines 195 vs 265)
_MC_HEAD_FACTOR = 66.542 / 64.800


def _neural_rate(
    family: str,
    split: str,
    ms_per_step_tr0: float,
    val_s_per_epoch_tr0: float,
    fixed_s: float,
    source: str,
) -> dict[str, Any]:
    return {
        "kind": "neural",
        "ms_per_step_tr0": float(ms_per_step_tr0),
        "val_s_per_epoch_tr0": float(val_s_per_epoch_tr0),
        "fixed_s": float(fixed_s),
        "steps_per_epoch_bs1024": _STEPS_BS1024[split],
        "trial_mults": _TRIAL_MULTS[(family, split)],
        "typical_epochs": 36,
        "source": source,
    }


def _gbdt_rate(
    sec_per_round: float,
    source: str,
    *,
    typical_rounds_per_trial: int = 2000,
    cpus: int = 4,
) -> dict[str, Any]:
    return {
        "kind": "gbdt",
        "sec_per_round": float(sec_per_round),
        "fixed_s": 0.0,
        "typical_rounds_per_trial": int(typical_rounds_per_trial),
        "cpus": int(cpus),
        "source": source,
    }


def _arm_fold_rate(sec_per_arm_fold: float, source: str) -> dict[str, Any]:
    return {
        "kind": "arm_fold",
        "sec_per_arm_fold": float(sec_per_arm_fold),
        "source": source,
    }


# Measured-rate table keyed by (family, split, target_mode, decor_mode).
# No if/elif precedence on single attributes: every combination is an explicit entry.
MEASURED_RATE_TABLE: dict[tuple[str, str, str, str], dict[str, Any]] = {
    # --- GBDT rates (Task 23 Pass_win eval_period=20, no dtr eval, on arrays_v2) ---
    ("xgb", "per_ch", "binary", "none"): _gbdt_rate(
        1.4280,
        "t23 Part-A (3_ak8+...): max across a_ref_xgb_tailfp (1.377), a_xgb_bce (1.309), a_xgb_tailfp_gen0lep (1.428), 4c, Pass_win eval_period=20",
        cpus=4,
    ),
    ("xgb", "per_ch", "cls6", "none"): _gbdt_rate(
        3.9454,
        "t23 Step-2 thread bench job 34602567 (a_xgb_tailfp_cls6, 16c, Pass_win eval_period=20, no dtr eval)",
        cpus=16,
    ),
    ("xgb", "per_ch", "cls8", "none"): _gbdt_rate(
        5.3910,
        "t23 Step-2 thread bench job 34602567 (a_xgb_tailfp_cls8, 16c, Pass_win eval_period=20, no dtr eval)",
        cpus=16,
    ),
    ("lgb", "per_ch", "binary", "none"): _gbdt_rate(
        1.0180,
        "t23 Part-A job 34601627 (a_lgb_tailfp, 4c, Pass_win eval_period=20, no dtr eval)",
        cpus=4,
    ),
    ("catboost", "per_ch", "binary", "none"): _gbdt_rate(
        2.7310,
        "t23 Part-A job 34601628 (a_catboost_tailfp 2.262 s/r x 53.008/43.914 chunk20 init_model factor, 4c)",
        cpus=4,
    ),
    ("xgb", "1ch", "binary", "none"): _gbdt_rate(
        2.7886,
        "t23 Step-2 thread bench job 34602566 (b_unified_xgb_tailfp, 4c, conservative > Part-A 1.674, Pass_win eval_period=20)",
        cpus=4,
    ),
    ("xgb", "1ch", "cls6", "none"): _gbdt_rate(
        4.1650,
        "t23 Step-2 thread bench job 34602567 (b_unified_xgb_tailfp_cls6, 16c, Pass_win eval_period=20, no dtr eval)",
        cpus=16,
    ),
    ("xgb", "1ch", "cls8", "none"): _gbdt_rate(
        5.2988,
        "t23 Step-2 thread bench job 34602567 (b_unified_xgb_tailfp_cls8, 16c, Pass_win eval_period=20, no dtr eval)",
        cpus=16,
    ),
    # --- Neural binary rates (calibrated to Stage-6 s6_repl_raw weighted_replace + raw + DisCo fix on Tesla T4) ---
    ("plr", "per_ch", "binary", "none"): _neural_rate(
        "plr", "per_ch", 9.92, 3.5, 75.0,
        "Stage-6 job 34599944 (a_plr/3_ak8 s6_repl_raw: 9.92 ms/step, 2_ak8_unr: 10.14, had_met: 10.04)",
    ),
    ("plr", "per_ch", "binary", "disco"): _neural_rate(
        "plr", "per_ch", 9.92 * 1.25, 3.5, 75.0,
        "Stage-6 job 34599944 (a_plr 9.92 ms/step) x 1.25 dedicated +256 DisCo batch factor",
    ),
    ("epart", "per_ch", "binary", "none"): _neural_rate(
        "epart", "per_ch", 29.93, 12.0, 90.0,
        "Stage-6 job 34599945 (a_epart/3_ak8 tr1 36.06 / 1.205 = 29.93 ms/step; had_met: 29.14)",
    ),
    ("epart", "per_ch", "binary", "disco"): _neural_rate(
        "epart", "per_ch", 29.93 * 1.20, 12.0, 90.0,
        "Stage-6 job 34599945 (29.93 ms/step) x 1.20 conservative dedicated +256 DisCo batch factor",
    ),
    ("epart", "2ch", "binary", "disco"): _neural_rate(
        "epart", "2ch", 42.92, 22.0, 90.0,
        "Stage-6 job 34600096 (b_2ch_raw_disco s6_repl_raw step-weighted tr0: 42.92 ms/step)",
    ),
    ("epart", "2ch", "binary", "none"): _neural_rate(
        "epart", "2ch", 42.92, 22.0, 90.0,
        "Stage-6 job 34600096 (b_2ch_raw_disco 42.92 ms/step conservative upper bound for 2ch none)",
    ),
    ("epart", "2ch", "binary", "mode"): _neural_rate(
        "epart", "2ch", 42.92 * (48.215 / 47.514), 22.0, 90.0,
        "Stage-6 job 34600096 (2ch disco 42.92) x measured mode/disco ratio (48.215 / 47.514)",
    ),
    ("epart", "2ch", "binary", "strat_disco"): _neural_rate(
        "epart", "2ch", 42.92 * (69.853 / 47.514), 23.0, 100.0,
        "Stage-6 job 34600096 (2ch disco 42.92) x measured strat_disco/disco ratio (69.853 / 47.514)",
    ),
    ("epart", "1ch", "binary", "none"): _neural_rate(
        "epart", "1ch", 51.760 * (29.93 / 26.357), 27.2, 110.0,
        "Baseline fix2 34597620 (51.760) x Stage-6/old EPart per_ch ratio (29.93 / 26.357 = 58.77 ms/step)",
    ),
    ("epart", "1ch", "binary", "disco"): _neural_rate(
        "epart", "1ch", 59.67, 27.2, 110.0,
        "Stage-6 job 34600092 (b_ref_1ch_raw_disco s6_repl_raw tr0: 59.67 ms/step)",
    ),
    ("epart", "1ch", "binary", "mode"): _neural_rate(
        "epart", "1ch", 59.67 * (48.215 / 47.514), 27.9, 110.0,
        "Stage-6 job 34600092 (1ch disco 59.67) x measured mode/disco ratio (48.215 / 47.514)",
    ),
    ("epart", "1ch", "binary", "strat_disco"): _neural_rate(
        "epart", "1ch", 69.853 * (29.93 / 26.357), 28.1, 120.0,
        "Baseline rr1 34597367 (69.853) x Stage-6/old EPart per_ch ratio (29.93 / 26.357 = 79.32 ms/step)",
    ),
    # --- Neural multiclass rates (calibrated Stage-6 1ch base x task11_t4_bench cls8/bin factor) ---
    ("epart", "1ch", "cls6", "disco"): _neural_rate(
        "epart", "1ch", 59.67 * _MC_HEAD_FACTOR, 27.9, 110.0,
        f"Stage-6 job 34600092 (1ch disco 59.67) x task11_t4_bench.json cls8/bin factor ({_MC_HEAD_FACTOR:.4f})",
    ),
    ("epart", "1ch", "cls8", "disco"): _neural_rate(
        "epart", "1ch", 59.67 * _MC_HEAD_FACTOR, 27.9, 110.0,
        f"Stage-6 job 34600092 (1ch disco 59.67) x task11_t4_bench.json cls8/bin factor ({_MC_HEAD_FACTOR:.4f})",
    ),
    # --- Blend & Aggregation rates ---
    ("blend", "per_ch", "none", "none"): _arm_fold_rate(
        5.7,
        "stage2_smoke_g2a_rereview2 job 34597891 (a_blend_gbdt_nn: 5.7s / (1 arm x 1 fold))",
    ),
    ("blend", "1ch", "none", "none"): _arm_fold_rate(
        15.5,
        "stage2_smoke_g2a_rereview2 job 34597892 (b_blend_gbdt_nn: 15.5s / (1 arm x 1 fold))",
    ),
    ("blend", "2ch", "none", "none"): _arm_fold_rate(
        5.5,
        "stage2_smoke_g2a_rereview2 job 34598063 (b_phase2_blend: 5.5s / (1 arm x 1 fold))",
    ),
    ("aggregate", "phase1", "none", "none"): _arm_fold_rate(
        475.214 / 12.0,
        "stage2_smoke_g2a_rereview2 job 34597842 (rr2_p1_agg: 475.214s / (12 arms x 1 fold))",
    ),
    ("aggregate", "final", "none", "none"): _arm_fold_rate(
        602.477 / 14.0,
        "stage2_smoke_g2a_rereview2 job 34597896 (rr2_fin_agg: 602.477s / (14 arms x 1 fold))",
    ),
}

# Populate explicit Phase-2 multiclass neural combinations from measured binary bases x task11_t4_bench cls8/bin factor
for _base_key in (
    ("plr", "per_ch", "binary", "none"),
    ("plr", "per_ch", "binary", "disco"),
    ("epart", "per_ch", "binary", "none"),
    ("epart", "per_ch", "binary", "disco"),
    ("epart", "2ch", "binary", "none"),
    ("epart", "2ch", "binary", "disco"),
    ("epart", "2ch", "binary", "mode"),
    ("epart", "2ch", "binary", "strat_disco"),
    ("epart", "1ch", "binary", "none"),
    ("epart", "1ch", "binary", "mode"),
    ("epart", "1ch", "binary", "strat_disco"),
):
    _fam, _sp, _, _dm = _base_key
    _b = MEASURED_RATE_TABLE[_base_key]
    for _tm in ("cls6", "cls8"):
        MEASURED_RATE_TABLE[(_fam, _sp, _tm, _dm)] = _neural_rate(
            _fam,
            _sp,
            _b["ms_per_step_tr0"] * _MC_HEAD_FACTOR,
            _b["val_s_per_epoch_tr0"],
            _b["fixed_s"],
            f"{_b['source']} x task11_t4_bench.json cls8/bin factor ({_MC_HEAD_FACTOR:.4f})",
        )


def walltime_key_for_arm(arm_cfg: dict[str, Any]) -> tuple[str, str, str, str]:
    """Build the 4-tuple rate-table lookup key (family, split, target_mode, decor_mode) for an arm."""
    fam = str(arm_cfg["family"])
    split = str(arm_cfg.get("split", "per_ch"))
    if fam == "blend":
        return ("blend", split, "none", "none")
    tmode = str(arm_cfg.get("target_mode", "binary"))
    dmode = str(arm_cfg.get("decor_mode", "none"))
    return (fam, split, tmode, dmode)


def compute_walltime(
    key: tuple[str, str, str, str],
    *,
    hpo_cfg: dict[str, Any] | None = None,
    arm_cfg: dict[str, Any] | None = None,
    n_arms: int = 1,
    n_folds: int = 1,
    safety_factor: float = 1.5,
    max_hours: int = MAX_WALLTIME_HOURS,
    reuse_fold0_hpo: bool = False,
) -> dict[str, Any]:
    """Compute Slurm walltime in one place from MEASURED_RATE_TABLE x configured max work x 1.5."""
    if key not in MEASURED_RATE_TABLE:
        raise KeyError(f"No measured rate for walltime key {key!r}")
    rate = MEASURED_RATE_TABLE[key]
    kind = rate["kind"]

    if kind == "gbdt":
        if not hpo_cfg:
            raise ValueError(f"hpo_cfg is required for GBDT walltime key {key!r}")
        n_trials = len(hpo_cfg["trials"])
        max_rounds = int(hpo_cfg["max_rounds"])
        # Base run up to max_rounds + 2x cap auto-raise rerun when cap is hit
        max_rounds_per_trial = max_rounds + 2 * max_rounds
        fixed_s = float(rate["fixed_s"])
        sec_per_round = float(rate["sec_per_round"])
        max_work_s = fixed_s + float(n_trials) * float(max_rounds_per_trial) * sec_per_round
        expected_s = fixed_s + float(n_trials) * float(rate["typical_rounds_per_trial"]) * sec_per_round
    elif kind == "neural":
        if not hpo_cfg:
            raise ValueError(f"hpo_cfg is required for neural walltime key {key!r}")
        _, split, _, _ = key
        by_split = hpo_cfg.get("trials_by_split")
        trials = list(by_split[split]) if isinstance(by_split, dict) and split in by_split else list(hpo_cfg["trials"])
        n_trials = len(trials)
        max_epochs = int(hpo_cfg["max_epochs"])
        max_ep_total = max_epochs
        batch_size = int(hpo_cfg.get("batch_size", 1024))
        steps_full = float(rate["steps_per_epoch_bs1024"]) * (1024.0 / float(batch_size))
        t_tr0 = steps_full * float(rate["ms_per_step_tr0"]) / 1000.0
        val_s0 = float(rate["val_s_per_epoch_tr0"])
        fixed_s = float(rate["fixed_s"])
        hpo_frac = float((arm_cfg or {}).get("hpo_train_fraction", hpo_cfg.get("hpo_train_fraction", 1.0)))
        base_mults = list(rate["trial_mults"])
        max_m = max(base_mults)
        used_mults = [base_mults[i] if i < len(base_mults) else max_m for i in range(n_trials)]
        use_frac_hpo = (not reuse_fold0_hpo) and (hpo_frac < 0.9999) and (n_trials > 1)
        typ_ep = float(rate["typical_epochs"])
        if reuse_fold0_hpo:
            ret_mult = max(used_mults)
            avg_m = sum(used_mults) / float(len(used_mults))
            max_work_s = fixed_s + float(max_ep_total) * (t_tr0 * ret_mult + val_s0 * ret_mult)
            expected_s = fixed_s + typ_ep * (t_tr0 * avg_m + val_s0 * avg_m)
        elif use_frac_hpo:
            hpo_s = sum(float(max_ep_total) * (hpo_frac * t_tr0 * m + val_s0 * m) for m in used_mults)
            ret_mult = max(used_mults)
            ret_s = float(max_ep_total) * (t_tr0 * ret_mult + val_s0 * ret_mult)
            max_work_s = fixed_s + hpo_s + ret_s
            avg_m = sum(used_mults) / float(len(used_mults))
            expected_s = (
                fixed_s
                + sum(typ_ep * (hpo_frac * t_tr0 * m + val_s0 * m) for m in used_mults)
                + typ_ep * (t_tr0 * avg_m + val_s0 * avg_m)
            )
        else:
            max_work_s = fixed_s + sum(float(max_ep_total) * (t_tr0 * m + val_s0 * m) for m in used_mults)
            expected_s = fixed_s + sum(typ_ep * (t_tr0 * m + val_s0 * m) for m in used_mults)
    elif kind == "arm_fold":
        max_work_s = float(rate["sec_per_arm_fold"]) * float(n_arms) * float(n_folds)
        expected_s = max_work_s
    else:
        raise ValueError(f"Unsupported rate kind {kind!r} for key {key!r}")

    max_work_hours = max_work_s / 3600.0
    expected_hours = expected_s / 3600.0
    scaled_hours = max_work_hours * float(safety_factor)
    raw_ceil_hours = max(1, int(math.ceil(scaled_hours)))
    capped = raw_ceil_hours > int(max_hours)
    wall_hours = min(int(max_hours), raw_ceil_hours)
    cap_ratio = round(float(wall_hours) / max_work_hours, 4) if (capped and max_work_hours > 0.0) else None
    return {
        "key": key,
        "max_work_hours": round(max_work_hours, 4),
        "expected_hours": round(expected_hours, 4),
        "scaled_hours": round(scaled_hours, 4),
        "wall_hours": wall_hours,
        "time": f"{wall_hours:02d}:00:00",
        "capped_at_max": capped,
        "cap_over_max_work_ratio": cap_ratio,
        "source": rate["source"],
    }


def _resolve_hpo_cfg(arm_cfg: dict[str, Any], hpo_spaces: dict[str, Any] | None) -> dict[str, Any] | None:
    fam = str(arm_cfg["family"])
    if fam in ("blend", "aggregate"):
        return None
    if isinstance(arm_cfg.get("hpo"), dict):
        return arm_cfg["hpo"]
    if hpo_spaces is not None:
        return hpo_spaces[fam]
    return load_stage2_config(DEFAULT_CFG)["hpo_spaces"][fam]


def resource_spec_for_arm(
    arm_name: str,
    arm_cfg: dict[str, Any],
    hpo_spaces: dict[str, Any] | None = None,
    *,
    cpu_partition: str = "hammer-f",
    reuse_fold0_hpo: bool = False,
) -> dict[str, Any]:
    """Return Slurm resource allocation (partition, exclude, cpus, mem, gres, walltime) per arm."""
    fam = str(arm_cfg["family"])
    split = str(arm_cfg.get("split", "per_ch"))
    tmode = str(arm_cfg.get("target_mode", "binary"))
    wkey = walltime_key_for_arm(arm_cfg)
    hpo_cfg = _resolve_hpo_cfg(arm_cfg, hpo_spaces)
    wt_info = compute_walltime(
        wkey, hpo_cfg=hpo_cfg, arm_cfg=arm_cfg, n_arms=1, n_folds=1, reuse_fold0_hpo=reuse_fold0_hpo
    )

    if fam in ("plr", "epart"):
        return {
            "partition": GPU_PARTITION,
            "exclude": GPU_EXCLUDE,
            "cpus": 4,
            "mem": "14G",
            "mem_gb": 14,
            "gres": "gpu:1",
            "time": wt_info["time"],
            "walltime_info": wt_info,
            "env": "ml_jax",
        }

    if cpu_partition not in CPU_PARTITIONS:
        raise ValueError(f"Unsupported CPU partition {cpu_partition!r} for arm {arm_name}")
    cpu_excl = CPU_PARTITIONS[cpu_partition]["exclude"]

    if fam == "blend":
        return {
            "partition": cpu_partition,
            "exclude": cpu_excl,
            "cpus": 2,
            "mem": "8G",
            "mem_gb": 8,
            "gres": None,
            "time": wt_info["time"],
            "walltime_info": wt_info,
            "env": "vvv_py",
        }

    if fam in ("xgb", "lgb", "catboost"):
        if fam == "xgb" and split == "1ch":
            mem_gb = 28 if tmode in ("cls6", "cls8") else 20
        else:
            mem_gb = 14
        gbdt_cpus = int(MEASURED_RATE_TABLE[wkey].get("cpus", 4))
        return {
            "partition": cpu_partition,
            "exclude": cpu_excl,
            "cpus": gbdt_cpus,
            "mem": f"{mem_gb}G",
            "mem_gb": mem_gb,
            "gres": None,
            "time": wt_info["time"],
            "walltime_info": wt_info,
            "env": "vvv_py",
        }

    raise ValueError(f"Unsupported family {fam} for arm {arm_name}")


def assign_cpu_partitions(cpu_jobs: list[dict[str, Any]]) -> None:
    """Deterministically split CPU jobs between hammer-f (3 nodes) and hammer-g (4 nodes) by expected core-hours."""
    load = {p: 0.0 for p in CPU_PARTITIONS}
    ordered = sorted(
        cpu_jobs,
        key=lambda j: (
            -(float(j["res"]["walltime_info"]["expected_hours"]) * float(j["res"]["cpus"])),
            -float(j["res"]["walltime_info"]["expected_hours"]),
            -int(j["res"]["mem_gb"]),
            str(j["arm"]),
            int(j["fold"]),
        ),
    )
    for j in ordered:
        part = min(
            CPU_PARTITIONS.keys(),
            key=lambda p: (load[p] / float(CPU_PARTITIONS[p]["usable_nodes"]), 0 if p == "hammer-g" else 1),
        )
        j["res"]["partition"] = part
        j["res"]["exclude"] = CPU_PARTITIONS[part]["exclude"]
        load[part] += float(j["res"]["walltime_info"]["expected_hours"]) * float(j["res"]["cpus"])


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_stage2_snapshot_files(config_path: Path) -> list[tuple[Path, str]]:
    """Traverse the AST import graph of Stage-2 entrypoints and collect every project module & config."""
    roots = [r.resolve() for r in PROJECT_SEARCH_ROOTS]
    ml_root = roots[0]
    entrypoints = [
        (ml_root / "stage2_run_arm.py").resolve(),
        (ml_root / "stage2_aggregate.py").resolve(),
    ]
    for ep in entrypoints:
        if not ep.is_file():
            raise FileNotFoundError(f"Missing Stage-2 entrypoint for snapshot discovery: {ep}")

    visited: set[Path] = set()
    queue: list[Path] = list(entrypoints)
    discovered: dict[str, Path] = {}

    def _register(src_p: Path, rel_p: str) -> None:
        if rel_p in discovered and discovered[rel_p] != src_p:
            raise ValueError(f"Snapshot relative path collision for {rel_p}: {discovered[rel_p]} vs {src_p}")
        discovered[rel_p] = src_p

    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        rel_cur: str | None = None
        for root in roots:
            try:
                rel_cur = cur.relative_to(root).as_posix()
                break
            except ValueError:
                continue
        if rel_cur is None:
            rel_cur = cur.name
        _register(cur, rel_cur)

        tree = ast.parse(cur.read_text(), filename=str(cur))
        mod_names: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mod_names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod_names.append(node.module)
        for mod in mod_names:
            top = mod.split(".")[0]
            rel_py = mod.replace(".", "/") + ".py"
            rel_pkg = mod.replace(".", "/") + "/__init__.py"
            for root in roots:
                hit: Path | None = None
                for cand in (root / rel_py, root / rel_pkg, root / f"{top}.py"):
                    if cand.is_file():
                        hit = cand.resolve()
                        break
                if hit is not None:
                    if hit not in visited:
                        queue.append(hit)
                    break

    cfg_resolved = Path(config_path).resolve()
    if not cfg_resolved.is_file():
        raise FileNotFoundError(f"Config file not found for snapshot: {cfg_resolved}")
    _register(cfg_resolved, cfg_resolved.name)
    default_cfg_res = DEFAULT_CFG.resolve()
    if cfg_resolved != default_cfg_res and default_cfg_res.is_file() and default_cfg_res.name not in discovered:
        _register(default_cfg_res, default_cfg_res.name)

    return sorted(((src, rel) for rel, src in discovered.items()), key=lambda kv: kv[1])


def create_code_snapshot(snapshot_dir: Path, config_path: Path) -> dict[str, Any]:
    """Copy every Stage-2 project module & config into an immutable read-only snapshot with MANIFEST.sha256."""
    snap = Path(snapshot_dir)
    if snap.exists():
        raise FileExistsError(f"Refusing to overwrite existing code snapshot directory: {snap}")
    files = discover_stage2_snapshot_files(config_path)
    snap.mkdir(parents=True, exist_ok=False)

    records: list[dict[str, str]] = []
    manifest_lines: list[str] = []
    for src_p, rel_p in files:
        dst_p = snap / rel_p
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        src_hash = _sha256_file(src_p)
        dst_hash = _sha256_file(dst_p)
        if src_hash != dst_hash:
            raise RuntimeError(f"Snapshot copy hash mismatch for {rel_p}: {dst_hash} != {src_hash}")
        os.chmod(dst_p, 0o444)
        manifest_lines.append(f"{src_hash}  {rel_p}  {src_p}\n")
        records.append({"sha256": src_hash, "rel_path": rel_p, "source_path": str(src_p)})

    manifest_p = snap / "MANIFEST.sha256"
    manifest_p.write_text("".join(manifest_lines))
    manifest_sha256 = _sha256_file(manifest_p)
    os.chmod(manifest_p, 0o444)
    return {
        "snapshot_dir": snap,
        "manifest_path": manifest_p,
        "manifest_sha256": manifest_sha256,
        "files": records,
    }


def verify_code_snapshot(snapshot_dir: Path, *, check_source: bool = True) -> dict[str, Any]:
    """Verify every file in MANIFEST.sha256 matches both snapshot and (optionally) source path."""
    snap = Path(snapshot_dir)
    manifest_p = snap / "MANIFEST.sha256"
    if not manifest_p.is_file():
        raise RuntimeError(f"Missing MANIFEST.sha256 in snapshot: {manifest_p}")
    lines = [ln for ln in manifest_p.read_text().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Empty MANIFEST.sha256 in snapshot: {manifest_p}")

    verified: list[dict[str, str]] = []
    for ln in lines:
        parts = ln.split("  ", 2)
        if len(parts) != 3:
            raise RuntimeError(f"Malformed MANIFEST.sha256 line: {ln!r}")
        exp_hash, rel_p, src_str = parts
        dst_p = snap / rel_p
        if not dst_p.is_file():
            raise RuntimeError(f"Missing snapshot file {dst_p}")
        dst_hash = _sha256_file(dst_p)
        if dst_hash != exp_hash:
            raise RuntimeError(f"Snapshot hash mismatch for {dst_p}: {dst_hash} != {exp_hash}")
        if check_source:
            src_p = Path(src_str)
            if not src_p.is_file():
                raise RuntimeError(f"Missing source file {src_p}")
            src_hash = _sha256_file(src_p)
            if src_hash != exp_hash:
                raise RuntimeError(f"Source hash drifted for {src_p}: {src_hash} != {exp_hash}")
        verified.append({"sha256": exp_hash, "rel_path": rel_p, "source_path": src_str})
    return {
        "snapshot_dir": snap,
        "manifest_path": manifest_p,
        "manifest_sha256": _sha256_file(manifest_p),
        "n_files": len(verified),
        "files": verified,
    }


def _build_sbatch_script(
    *,
    job_name: str,
    res: dict[str, Any],
    cmd_args: list[str],
    log_dir: Path,
    snapshot_dir: Path,
) -> str:
    py = ML_JAX_PY if res["env"] == "ml_jax" else VVV_PY
    gres_line = f"#SBATCH --gres={res['gres']}\n" if res["gres"] else ""
    gpu_echo = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true\n" if res["gres"] else ""
    cmd_str = " ".join(cmd_args)
    proxy = os.environ.get("X509_USER_PROXY")
    proxy_line = f"export X509_USER_PROXY={proxy}\n" if proxy else ""
    return (
        "#!/bin/bash\n"
        f"#SBATCH --job-name={job_name}\n"
        "#SBATCH --account=cms\n"
        f"#SBATCH --partition={res['partition']}\n"
        f"#SBATCH --exclude={res['exclude']}\n"
        f"{gres_line}"
        f"#SBATCH --cpus-per-task={res['cpus']}\n"
        f"#SBATCH --mem={res['mem']}\n"
        f"#SBATCH --time={res['time']}\n"
        f"#SBATCH --nice={PROD_NICE}\n"
        f"#SBATCH --output={log_dir}/{job_name}_%j.out\n"
        f"#SBATCH --error={log_dir}/{job_name}_%j.out\n\n"
        "set -euo pipefail\n"
        "unset X509_USER_CERT X509_USER_KEY\n"
        f"{proxy_line}"
        'export TMPDIR="/tmp/$USER/s2_${SLURM_JOB_ID:-$$}"\n'
        'mkdir -p "$TMPDIR"\n'
        f"export OMP_NUM_THREADS={res['cpus']}\n"
        "export OPENBLAS_NUM_THREADS=1\n"
        f"export PYTHONPATH={snapshot_dir}\n\n"
        f"echo \"=== JOB ${{SLURM_JOB_ID:-local}} ({job_name}) host=$(hostname) part=${{SLURM_JOB_PARTITION:-unknown}} snapshot={snapshot_dir} start=$(date --iso-8601=seconds) ===\"\n"
        f"{gpu_echo}"
        f"{py} -Bu {cmd_str}\n"
        f"echo \"=== DONE ${{SLURM_JOB_ID:-local}} ({job_name}) end=$(date --iso-8601=seconds) ===\"\n"
    )


def parse_folds_arg(folds_str: str | None, n_folds: int) -> list[int]:
    """Parse optional comma-separated fold list into validated unique fold indices."""
    if folds_str is None or not str(folds_str).strip():
        return list(range(int(n_folds)))
    out: list[int] = []
    for tok in str(folds_str).split(","):
        s = tok.strip()
        if not s:
            continue
        f = int(s)
        if not (0 <= f < int(n_folds)):
            raise ValueError(f"Fold index {f} out of range 0..{int(n_folds) - 1}")
        if f not in out:
            out.append(f)
    if not out:
        raise ValueError(f"No valid fold indices parsed from {folds_str!r}")
    return out


def parse_arms_arg(arms_str: str | None, valid_arms: list[str]) -> list[str] | None:
    """Parse optional comma-separated arm list and validate against valid phase arms."""
    if arms_str is None or not str(arms_str).strip():
        return None
    valid_set = set(valid_arms)
    out: list[str] = []
    for tok in str(arms_str).split(","):
        a = tok.strip()
        if not a:
            continue
        if a not in valid_set:
            raise ValueError(f"Arm {a!r} is not valid for this phase (valid: {valid_arms})")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError(f"No valid arm names parsed from {arms_str!r}")
    return out


def plan_phase_jobs(
    cfg: dict[str, Any],
    phase: str,
    *,
    config_path: Path = DEFAULT_CFG,
    npz_path: Path = DEFAULT_NPZ,
    out_root: Path = DEFAULT_OUT,
    log_dir: Path = DATA_DIR / "logs" / "prod_sbatch",
    folds: list[int] | None = None,
    arms_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Construct the ordered list of planned Slurm jobs (resources, placement, snapshot script) for one phase."""
    n_folds = int(cfg.get("defaults", {}).get("n_folds", 5))
    selected_folds = list(range(n_folds)) if folds is None else list(folds)
    for f in selected_folds:
        if not (0 <= int(f) < n_folds):
            raise ValueError(f"Fold index {f} out of range 0..{n_folds - 1}")
    arms = cfg["arms"]
    supp_arms = cfg.get("supplementary_arms") or {}
    hpo_spaces = cfg.get("hpo_spaces", {})
    phase1_arms = [a for a, c in arms.items() if c["family"] != "blend"]
    gbdt_arms = [a for a, c in arms.items() if c["family"] in ("xgb", "lgb", "catboost")]
    blend_arms = [a for a, c in arms.items() if c["family"] == "blend"]
    neural_arms = [a for a, c in arms.items() if c["family"] in ("plr", "epart")] + list(supp_arms.keys())
    snapshot_dir = out_root / f"code_{phase}"
    snap_cfg = snapshot_dir / Path(config_path).name

    if phase in ("phase1_agg", "aggregate"):
        is_p1 = phase == "phase1_agg"
        agg_arms = phase1_arms if is_p1 else list(arms.keys())
        wkey = ("aggregate", "phase1" if is_p1 else "final", "none", "none")
        wt_info = compute_walltime(wkey, n_arms=len(agg_arms), n_folds=n_folds)
        res = {
            "partition": "hammer-f",
            "exclude": CPU_PARTITIONS["hammer-f"]["exclude"],
            "cpus": 4,
            "mem": "14G",
            "mem_gb": 14,
            "gres": None,
            "time": wt_info["time"],
            "walltime_info": wt_info,
            "env": "vvv_py",
        }
        out_json = out_root / ("phase1_summary.json" if is_p1 else "stage2_summary.json")
        cmd = [
            str(snapshot_dir / "stage2_aggregate.py"),
            "--npz", str(npz_path),
            "--stage2-root", str(out_root),
            "--config", str(snap_cfg),
            "--tag", ("phase1" if is_p1 else "final"),
            "--out-json", str(out_json),
        ]
        if is_p1:
            cmd.extend(["--arms", ",".join(phase1_arms)])
        job_name = f"s2_{phase}"
        return [
            {
                "arm": phase,
                "fold": -1,
                "job_name": job_name,
                "snapshot_dir": snapshot_dir,
                "res": res,
                "cmd": cmd,
                "script": _build_sbatch_script(
                    job_name=job_name, res=res, cmd_args=cmd, log_dir=log_dir, snapshot_dir=snapshot_dir
                ),
            }
        ]

    if phase == "supplementary":
        if not supp_arms:
            raise RuntimeError("No supplementary_arms defined in Stage-2 config")
        arm_source = supp_arms
        target_arms = list(supp_arms.keys())
    elif phase in ("phase1nn", "phase1nn2", "phase1nn2_f1to4"):
        if not neural_arms:
            raise RuntimeError("No neural arms defined in Stage-2 config")
        if phase == "phase1nn2_f1to4" and 0 in selected_folds:
            raise ValueError("phase1nn2_f1to4 is for folds 1-4 only; fold 0 cannot use --reuse-fold0-hpo")
        arm_source = {**arms, **supp_arms}
        target_arms = neural_arms
    elif phase == "phase1gbdt":
        if not gbdt_arms:
            raise RuntimeError("No GBDT arms defined in Stage-2 config")
        arm_source = arms
        target_arms = gbdt_arms
    elif phase in ("phase1", "phase2"):
        arm_source = arms
        target_arms = phase1_arms
    else:
        arm_source = arms
        target_arms = blend_arms

    reuse_f0_hpo = phase == "phase1nn2_f1to4"
    allowed_arms = set(parse_arms_arg(",".join(arms_filter), target_arms)) if arms_filter else None
    plan_folds = list(range(n_folds)) if (allowed_arms is not None or phase == "phase1gbdt") else selected_folds

    gpu_jobs: list[dict[str, Any]] = []
    cpu_jobs: list[dict[str, Any]] = []

    for f in plan_folds:
        for arm_name in target_arms:
            arm_cfg = arm_source[arm_name]
            res = resource_spec_for_arm(arm_name, arm_cfg, hpo_spaces, reuse_fold0_hpo=reuse_f0_hpo)
            cmd = [
                str(snapshot_dir / "stage2_run_arm.py"),
                "--arm", arm_name,
                "--test-fold", str(f),
                "--config", str(snap_cfg),
                "--npz", str(npz_path),
                "--out-root", str(out_root),
                "--threads", str(res["cpus"]),
            ]
            if res["gres"]:
                cmd.append("--require-gpu")
            if reuse_f0_hpo:
                cmd.append("--reuse-fold0-hpo")
            if arm_cfg["family"] == "blend" and phase == "blend":
                cmd.extend(["--from-summary", str(out_root / "phase1_summary.json")])
            job = {
                "arm": arm_name,
                "fold": f,
                "job_name": f"s2_{arm_name}_f{f}",
                "family": arm_cfg["family"],
                "split": arm_cfg.get("split", "per_ch"),
                "target_mode": arm_cfg.get("target_mode", "binary"),
                "snapshot_dir": snapshot_dir,
                "res": res,
                "cmd": cmd,
            }
            if res["gres"]:
                gpu_jobs.append(job)
            else:
                cpu_jobs.append(job)

    assign_cpu_partitions(cpu_jobs)

    if allowed_arms is not None or plan_folds != selected_folds:
        fold_set = set(selected_folds)
        gpu_jobs = [j for j in gpu_jobs if j["fold"] in fold_set and (allowed_arms is None or j["arm"] in allowed_arms)]
        cpu_jobs = [j for j in cpu_jobs if j["fold"] in fold_set and (allowed_arms is None or j["arm"] in allowed_arms)]

    if phase == "phase1gbdt":
        # Fold 0 of every GBDT arm first (multi-class leading), then remaining folds
        arm_pos = {a: idx for idx, a in enumerate(target_arms)}
        cpu_jobs.sort(
            key=lambda j: (
                0 if int(j["fold"]) == 0 else 1,
                int(j["fold"]),
                0 if str(j["target_mode"]) in ("cls6", "cls8") else 1,
                arm_pos.get(str(j["arm"]), 999),
            )
        )

    # Order GPU jobs so one fold-0 representative per distinct (family, split) comes first
    rep_gpu: list[dict[str, Any]] = []
    rest_gpu: list[dict[str, Any]] = []
    seen_fs: set[tuple[str, str]] = set()
    for j in gpu_jobs:
        fs = (str(j["family"]), str(j["split"]))
        if j["fold"] == 0 and fs not in seen_fs:
            seen_fs.add(fs)
            rep_gpu.append(j)
        else:
            rest_gpu.append(j)

    ordered_jobs = rep_gpu + rest_gpu + cpu_jobs
    for j in ordered_jobs:
        j["script"] = _build_sbatch_script(
            job_name=j["job_name"],
            res=j["res"],
            cmd_args=j["cmd"],
            log_dir=log_dir,
            snapshot_dir=snapshot_dir,
        )
    return ordered_jobs


def _check_non_empty_outputs(out_root: Path, arms: list[str], folds: int | list[int] | tuple[int, ...]) -> list[Path]:
    fold_list = list(range(folds)) if isinstance(folds, int) else [int(f) for f in folds]
    existing: list[Path] = []
    for arm in arms:
        adir = out_root / arm
        if not adir.is_dir():
            continue
        for f in fold_list:
            for p in adir.glob(f"fold{f}*"):
                if p.is_dir() and any(p.iterdir()):
                    existing.append(p)
    return existing


def print_job_table(cfg: dict[str, Any]) -> None:
    n_folds = int(cfg.get("defaults", {}).get("n_folds", 5))
    p1_jobs = plan_phase_jobs(cfg, "phase1")
    bl_jobs = plan_phase_jobs(cfg, "blend")
    p1_agg_job = plan_phase_jobs(cfg, "phase1_agg")[0]
    fin_agg_job = plan_phase_jobs(cfg, "aggregate")[0]

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for j in p1_jobs + bl_jobs:
        by_arm.setdefault(j["arm"], []).append(j)

    print(
        f"{'#':>2}  {'Arm':28s}  {'Par':3s}  {'Fam':8s}  {'Split':6s}  {'Part':10s}  "
        f"{'CPU':3s}  {'Mem':4s}  {'GPU':5s}  {'ExpH':6s}  {'Wall':9s}  {'Cap':12s}  {'Jobs':4s}"
    )
    tot_jobs = 0
    capped_notes: list[str] = []
    for idx, (arm_name, arm_cfg) in enumerate(cfg["arms"].items(), start=1):
        js = by_arm[arm_name]
        res0 = js[0]["res"]
        wt0 = res0["walltime_info"]
        exp_h = float(wt0["expected_hours"])
        if wt0.get("capped_at_max"):
            cap_r = float(wt0["cap_over_max_work_ratio"])
            cap_str = f"CAP({cap_r:.3f}x)"
            capped_notes.append(f"{arm_name} ({res0['time']}, max_work={wt0['max_work_hours']:.2f}h, cap/max_work={cap_r:.4f}x)")
        else:
            cap_str = "-"
        if res0["gres"]:
            part_str = res0["partition"]
        else:
            nf = sum(1 for x in js if x["res"]["partition"] == "hammer-f")
            ng = sum(1 for x in js if x["res"]["partition"] == "hammer-g")
            part_str = f"f:{nf}/g:{ng}"
        tot_jobs += len(js)
        print(
            f"{idx:2d}  {arm_name:28s}  {arm_cfg['paradigm']:3s}  {arm_cfg['family']:8s}  "
            f"{arm_cfg['split']:6s}  {part_str:10s}  {res0['cpus']:3d}  {res0['mem']:4s}  "
            f"{(res0['gres'] or '-'):5s}  {exp_h:6.2f}  {res0['time']:9s}  {cap_str:12s}  {len(js):4d}"
        )
    if capped_notes:
        print(f"Capped at MAX_WALLTIME_HOURS={MAX_WALLTIME_HOURS}h (Assoc MaxWall=14-00:00:00): " + "; ".join(capped_notes))

    gpu_p1 = [j for j in p1_jobs if j["res"]["gres"]]
    cpu_p1 = [j for j in p1_jobs if not j["res"]["gres"]]
    gpu_exp = sum(float(j["res"]["walltime_info"]["expected_hours"]) for j in gpu_p1)
    cpu_tot_exp = sum(float(j["res"]["walltime_info"]["expected_hours"]) for j in cpu_p1)
    cpu_tot_core_h = sum(float(j["res"]["walltime_info"]["expected_hours"]) * float(j["res"]["cpus"]) for j in cpu_p1)
    print(
        f"Total arm-fold jobs: {tot_jobs} "
        f"(+1 phase1_agg [hammer-f CPU-only, 4c, 14G, {p1_agg_job['res']['time']}] "
        f"+1 final_aggregate [hammer-f CPU-only, 4c, 14G, {fin_agg_job['res']['time']}] = {tot_jobs + 2})"
    )
    print(f"Phase-1 GPU ({GPU_PARTITION}, exclude={GPU_EXCLUDE}): {len(gpu_p1)} jobs, {gpu_exp:.2f} expected GPU-h")
    for part, pinfo in CPU_PARTITIONS.items():
        sub = [j for j in cpu_p1 if j["res"]["partition"] == part]
        ex = sum(float(j["res"]["walltime_info"]["expected_hours"]) for j in sub)
        ex_ch = sum(float(j["res"]["walltime_info"]["expected_hours"]) * float(j["res"]["cpus"]) for j in sub)
        share = (100.0 * ex / cpu_tot_exp) if cpu_tot_exp > 0 else 0.0
        share_ch = (100.0 * ex_ch / cpu_tot_core_h) if cpu_tot_core_h > 0 else 0.0
        target = 100.0 * pinfo["usable_nodes"] / sum(v["usable_nodes"] for v in CPU_PARTITIONS.values())
        print(
            f"Phase-1 CPU ({part}, {pinfo['usable_nodes']} nodes, exclude={pinfo['exclude']}): "
            f"{len(sub)} jobs, {ex:.2f} wall-h ({share:.2f}%), {ex_ch:.2f} core-h ({share_ch:.2f}% vs {target:.2f}% target), "
            f"{ex_ch / pinfo['usable_nodes']:.2f} core-h/node"
        )
    if cfg.get("supplementary_arms"):
        supp_jobs = plan_phase_jobs(cfg, "supplementary")
        print("\nSupplementary control arms (separate from Phase-1/2 selection):")
        for sname, scfg in cfg["supplementary_arms"].items():
            sjs = [j for j in supp_jobs if j["arm"] == sname]
            sr0 = sjs[0]["res"]
            swt = sr0["walltime_info"]
            print(
                f"  {sname} (control_of={scfg.get('control_of')}): {len(sjs)} GPU jobs on {sr0['partition']}, "
                f"{sr0['cpus']}c, {sr0['mem']}, {sr0['gres']}, exp={swt['expected_hours']:.2f}h, wall={sr0['time']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--phase",
        required=True,
        choices=(
            "phase1",
            "phase1nn",
            "phase1nn2",
            "phase1nn2_f1to4",
            "phase1gbdt",
            "phase1_agg",
            "blend",
            "aggregate",
            "phase2",
            "phase2_blend",
            "supplementary",
            "table",
        ),
    )
    ap.add_argument("--folds", type=str, default=None, help="Optional comma-separated fold indices (e.g. 0)")
    ap.add_argument("--arms", type=str, default=None, help="Optional comma-separated arm names within the phase")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--log-dir", type=Path, default=DATA_DIR / "logs" / "prod_sbatch")
    ap.add_argument("--dependency-afterok", type=str, default=None, help="Colon-separated Slurm job IDs")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional JSON path to record submitted job specs")
    ap.add_argument(
        "--reuse-snapshot",
        action="store_true",
        help="Verify and reuse existing code_<phase> snapshot instead of creating a new one",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_stage2_config(args.config)
    n_folds = int(cfg.get("defaults", {}).get("n_folds", 5))
    arms = cfg["arms"]

    if args.phase == "table":
        if args.folds is not None or args.arms is not None:
            raise ValueError("--folds and --arms are not valid for --phase table")
        print_job_table(cfg)
        return

    if args.phase in ("phase1_agg", "aggregate") and (args.folds is not None or args.arms is not None):
        raise ValueError(f"--folds and --arms are not valid for --phase {args.phase}")

    selected_folds = parse_folds_arg(args.folds, n_folds)

    if not args.dry_run and not args.npz.is_file():
        raise FileNotFoundError(f"Input arrays not found: {args.npz}")

    phase1_arms = [a for a, c in arms.items() if c["family"] != "blend"]
    gbdt_arms = [a for a, c in arms.items() if c["family"] in ("xgb", "lgb", "catboost")]
    blend_arms = [a for a, c in arms.items() if c["family"] == "blend"]
    supp_arms = list((cfg.get("supplementary_arms") or {}).keys())
    neural_arms = [a for a, c in arms.items() if c["family"] in ("plr", "epart")] + supp_arms
    arms_filter: list[str] | None = None

    if args.phase in ("phase1", "phase1nn", "phase1nn2", "phase1nn2_f1to4", "phase1gbdt", "blend", "phase2", "phase2_blend", "supplementary"):
        if args.phase == "supplementary":
            target_arms = supp_arms
        elif args.phase in ("phase1nn", "phase1nn2", "phase1nn2_f1to4"):
            target_arms = neural_arms
        elif args.phase == "phase1gbdt":
            target_arms = gbdt_arms
        elif args.phase in ("phase1", "phase2"):
            target_arms = phase1_arms
        else:
            target_arms = blend_arms
        arms_filter = parse_arms_arg(args.arms, target_arms)
        check_arms = arms_filter if arms_filter is not None else target_arms
        if args.phase == "phase1nn2_f1to4":
            if 0 in selected_folds:
                raise ValueError("phase1nn2_f1to4 is for folds 1-4 only; fold 0 cannot use --reuse-fold0-hpo")
            missing_f0 = [
                a for a in check_arms
                if resolve_latest_complete_fold_dir(args.out_root / a, 0, require_converged=True) is None
            ]
            if missing_f0:
                if args.dry_run:
                    print(f"[DRY-RUN NOTE] Missing/unconverged fold-0 selection for --reuse-fold0-hpo: {missing_f0}")
                elif args.dependency_afterok:
                    print(
                        f"[DEPENDENCY NOTE] Deferring fold-0 selection validation for {missing_f0} "
                        f"to runtime under --dependency=afterok:{args.dependency_afterok}"
                    )
                else:
                    raise FileNotFoundError(
                        f"Refusing phase1nn2_f1to4 submission: missing converged fold-0 directory for {missing_f0}"
                    )
        collisions = _check_non_empty_outputs(args.out_root, check_arms, selected_folds)
        if collisions:
            if args.dry_run:
                print(
                    f"[DRY-RUN NOTE] Existing non-empty outputs must be archived before real submission "
                    f"({len(collisions)} found): {[str(c) for c in collisions]}"
                )
            else:
                raise FileExistsError(
                    f"Refusing to submit into existing non-empty output directories ({len(collisions)} found), "
                    f"first={collisions[0]}"
                )
    elif args.phase == "phase1_agg":
        p1_sum = args.out_root / "phase1_summary.json"
        if p1_sum.exists():
            raise FileExistsError(f"Refusing to overwrite existing {p1_sum}")
    elif args.phase == "aggregate":
        fin_sum = args.out_root / "stage2_summary.json"
        if fin_sum.exists():
            raise FileExistsError(f"Refusing to overwrite existing {fin_sum}")

    if not args.dry_run and args.manifest is not None and args.manifest.exists():
        raise FileExistsError(f"Refusing to overwrite existing submission manifest: {args.manifest}")

    snapshot_dir = args.out_root / f"code_{args.phase}"
    if args.reuse_snapshot:
        if args.dry_run:
            if snapshot_dir.exists():
                ver = verify_code_snapshot(snapshot_dir, check_source=True)
                print(f"[DRY-RUN NOTE] Verified reusable snapshot ({ver['n_files']} files): {snapshot_dir}")
            else:
                print(f"[DRY-RUN NOTE] --reuse-snapshot passed but snapshot does not yet exist: {snapshot_dir}")
        else:
            if not snapshot_dir.exists():
                raise FileNotFoundError(f"--reuse-snapshot requested, but snapshot does not exist: {snapshot_dir}")
    elif snapshot_dir.exists():
        if args.dry_run:
            print(f"[DRY-RUN NOTE] Snapshot directory already exists (must not exist at real submission): {snapshot_dir}")
        else:
            raise FileExistsError(f"Refusing to overwrite existing code snapshot directory: {snapshot_dir}")

    jobs = plan_phase_jobs(
        cfg,
        args.phase,
        config_path=args.config,
        npz_path=args.npz,
        out_root=args.out_root,
        log_dir=args.log_dir,
        folds=selected_folds,
        arms_filter=arms_filter,
    )

    snap_verify: dict[str, Any] | None = None
    if not args.dry_run:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        args.out_root.mkdir(parents=True, exist_ok=True)
        if args.reuse_snapshot:
            snap_verify = verify_code_snapshot(snapshot_dir, check_source=True)
            print(
                f"Verified reusable code snapshot ({snap_verify['n_files']} files, "
                f"manifest_sha256={snap_verify['manifest_sha256']}) -> {snapshot_dir}",
                flush=True,
            )
        else:
            create_code_snapshot(snapshot_dir, args.config)
            snap_verify = verify_code_snapshot(snapshot_dir, check_source=True)
            print(
                f"Created & verified immutable code snapshot ({snap_verify['n_files']} files, "
                f"manifest_sha256={snap_verify['manifest_sha256']}) -> {snapshot_dir}",
                flush=True,
            )

    manifest_rows: list[dict[str, Any]] = []
    sample_scripts: dict[str, str] = {}

    for j in jobs:
        res = j["res"]
        sbatch_cmd = ["sbatch", "--parsable"]
        if args.dependency_afterok:
            sbatch_cmd.extend(["--dependency", f"afterok:{args.dependency_afterok}"])
        if args.dry_run:
            print(
                f"[DRY-RUN] {' '.join(sbatch_cmd)} :: {j['arm']} fold={j['fold']} "
                f"part={res['partition']} excl={res['exclude']} "
                f"(cpus={res['cpus']}, {res['mem']}, {res['time']}, gpu={res['gres']})"
            )
            if res["gres"] and "gpu" not in sample_scripts:
                sample_scripts["gpu"] = j["script"]
            elif (not res["gres"]) and res["partition"] == "hammer-f" and "cpu_hammer_f" not in sample_scripts:
                sample_scripts["cpu_hammer_f"] = j["script"]
            elif (not res["gres"]) and res["partition"] == "hammer-g" and "cpu_hammer_g" not in sample_scripts:
                sample_scripts["cpu_hammer_g"] = j["script"]
        else:
            out = subprocess.check_output(sbatch_cmd, input=j["script"], text=True).strip()
            job_id = out.split(";")[0]
            print(
                f"Submitted {j['arm']} fold={j['fold']} ({res['partition']}, cpus={res['cpus']}, {res['mem']}, {res['time']}) -> {job_id}",
                flush=True,
            )
            wt = res["walltime_info"]
            manifest_rows.append(
                {
                    "job_id": job_id,
                    "job_name": j["job_name"],
                    "arm": j["arm"],
                    "fold": j["fold"],
                    "partition": res["partition"],
                    "exclude": res["exclude"],
                    "cpus": res["cpus"],
                    "mem": res["mem"],
                    "gres": res["gres"],
                    "time": res["time"],
                    "nice": PROD_NICE,
                    "expected_hours": wt["expected_hours"],
                    "max_work_hours": wt["max_work_hours"],
                    "capped_at_max": bool(wt["capped_at_max"]),
                    "cap_over_max_work_ratio": wt["cap_over_max_work_ratio"],
                    "rate_key": list(wt["key"]),
                    "rate_source": wt["source"],
                }
            )

    if args.dry_run:
        print(f"[DRY-RUN] Total planned jobs for {args.phase}: {len(jobs)}")
        for label, key_s in (
            ("GPU job (hammer-f)", "gpu"),
            ("CPU job (hammer-f CPU-only)", "cpu_hammer_f"),
            ("CPU job (hammer-g CPU-only)", "cpu_hammer_g"),
        ):
            if key_s in sample_scripts:
                print(f"\n--- Sample #SBATCH script: {label} ---")
                print(sample_scripts[key_s].rstrip())
    elif args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        assert snap_verify is not None
        payload = {
            "phase": args.phase,
            "reuse_fold0_hpo": bool(args.phase == "phase1nn2_f1to4"),
            "folds": selected_folds,
            "arms": arms_filter,
            "submitted_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "config": str(args.config),
            "npz": str(args.npz),
            "out_root": str(args.out_root),
            "log_dir": str(args.log_dir),
            "snapshot_dir": str(snap_verify["snapshot_dir"]),
            "manifest_path": str(snap_verify["manifest_path"]),
            "manifest_sha256": snap_verify["manifest_sha256"],
            "n_snapshot_files": snap_verify["n_files"],
            "nice": PROD_NICE,
            "n_jobs": len(manifest_rows),
            "jobs": manifest_rows,
        }
        args.manifest.write_text(json.dumps(payload, indent=2))
        print(f"Wrote submission manifest ({len(manifest_rows)} jobs) -> {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
