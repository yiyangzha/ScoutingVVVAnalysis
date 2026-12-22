"""Stage 3-4 score-cache builder for full MC (nominal + 8 jet variations) and per-variable Data.

Subcommands:
  - build-mc           : Score MC Pass rows per event fold (`event % 5`) and bin MC Fail regions.
  - build-data-prepass : Stream complete Data tasks (vvv_py), enforce per-variable blinding +
                         `~fit_outside_top4` pool, histogram Fail_near/Fail_far, and write slim Pass_sb.
  - merge-data-prepass : Merge disjoint Data pre-pass shards and verify exact task coverage.
  - score-data-pass-sb : Score slim Data Pass_sb parquet(s) per fold with strict Arrow metadata lock.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_ML_DIR = _WORK_DIR / "ml"
_SKIM_DIR = _WORK_DIR / "skim"
for _p in (str(_ML_DIR), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from features_v26 import (  # noqa: E402
    assert_pass_skim_matches_derived,
    derive_fit_jet,
)
from locations import DATA_DIR  # noqa: E402
from stage2_common import TARGET_CLASS_MAP  # noqa: E402
from stage34.model_loader import (  # noqa: E402
    ArmFoldPredictor,
    ensure_feature_frame,
    load_arm_fold_predictor,
    required_input_columns,
    score_batch,
)

DEFAULT_PROD_OUT = DATA_DIR / "prod_out"
DEFAULT_STAGE2_CONFIG = _ML_DIR / "stage2_arms.yaml"
DEFAULT_JMS_JMR_JSON = _REPO_ROOT / "data" / "corrections" / "jms_jmr_results.json"
DEFAULT_EXPECTED_DATA_TASKS = 270
TARGET_LUMI_FB = 255.8

MREG_JMR_PROXY_SEED = np.uint64(0x56565632364D5247)  # "VVV26MRG"
MREG_PROXY_JMS_JMR_VARIATIONS = ("jms_up", "jms_down", "jmr_up", "jmr_down")
MREG_PROXY_HASH_KEY_FIELDS = ("sample_name", "task_id", "row_idx", "event")
MREG_PROXY_JMS_JMR_LABEL = "proxy JMS/JMR from the m_SD calibration (m_reg,W2p uncalibrated)"
MREG_PROXY_PREBUFFERED_CAVEAT_LABEL = (
    "m_reg proxy on pre-buffered dev cache (boundary-entry rows outside raw [20, 250] GeV absent)"
)

POOL_MASS_MIN_GEV = 20.0
POOL_MASS_MAX_GEV = 250.0
MASS_BIN_WIDTH_GEV = 10.0
N_MASS_BINS = 23

PASS_VSC_MIN = 0.10
FAIL_NEAR_VSC_MIN = 0.01
FAIL_SUBBAND_EDGES: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.05, PASS_VSC_MIN)
N_FAIL_SUBBANDS = len(FAIL_SUBBAND_EDGES) - 1
VALID_FAIL_NEAR_MIN_VSC: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05)
BLIND_MASS_MIN_GEV = 50.0
BLIND_MASS_MAX_GEV = 150.0

VALID_DATA_FIT_VARS = ("m_sd", "m_reg_w2p")
JET_VARIATIONS = (
    "jes_up",
    "jes_down",
    "jer_up",
    "jer_down",
    "jms_up",
    "jms_down",
    "jmr_up",
    "jmr_down",
)
ALL_MC_VARIATIONS = ("nominal", *JET_VARIATIONS)
MC_GROUPS = ("VVV", "VH", "Top", "VV", "VJets", "QCD")
MC_GROUP_TO_ID = {g: i for i, g in enumerate(MC_GROUPS)}

_PROTECTED_TOP_DIRS = frozenset(
    {
        "prod_out",
        "prod_out_data_full_msd",
        "prod_out_data_full_mreg",
        "arrays",
        "arrays_v2",
        "ml",
        "skim",
        "refs",
    }
)


def _peak_rss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


def validate_data_fit_var(fit_var: str) -> str:
    """Validate that `fit_var` is strictly `'m_sd'` or `'m_reg_w2p'` (never union)."""
    if fit_var not in VALID_DATA_FIT_VARS:
        raise ValueError(f"Unsupported Data fit_var {fit_var!r}; expected one of {VALID_DATA_FIT_VARS}")
    return fit_var


def ensure_empty_output_dir(out_dir: str | Path) -> Path:
    """Create `out_dir` if absent and refuse non-empty or protected directories."""
    out_p = Path(out_dir)
    resolved = out_p.resolve()
    work_res = DATA_DIR.resolve()
    for part in resolved.relative_to(work_res).parts[:1] if resolved.is_relative_to(work_res) else ():
        if part in _PROTECTED_TOP_DIRS or part.startswith("stage2"):
            raise ValueError(f"Refusing to write inside protected directory: {out_p}")
    if out_p.exists():
        if not out_p.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_p}")
        if any(out_p.iterdir()):
            raise FileExistsError(f"Refusing non-empty output directory: {out_p}")
    else:
        out_p.mkdir(parents=True, exist_ok=False)
    return out_p


def read_arrow_blinded_variable(parquet_path: str | Path) -> str:
    """Read and validate `blinded_variable` from Arrow schema metadata without pandas."""
    p = Path(parquet_path)
    meta = pq.read_schema(p).metadata
    if not meta or b"blinded_variable" not in meta:
        raise ValueError(f"Parquet file {p} is missing required Arrow metadata key 'blinded_variable'")
    val = meta[b"blinded_variable"].decode("utf-8")
    return validate_data_fit_var(val)


def read_arrow_data_row_filter(parquet_path: str | Path) -> str | None:
    """Read `data_row_filter` from Arrow schema metadata without pandas."""
    meta = pq.read_schema(Path(parquet_path)).metadata
    if not meta or b"data_row_filter" not in meta:
        return None
    return meta[b"data_row_filter"].decode("utf-8")


def _blind_mask_for_var(
    vsc: np.ndarray,
    m_sd: np.ndarray,
    m_reg: np.ndarray,
    fit_var: str,
) -> np.ndarray:
    validate_data_fit_var(fit_var)
    bad_vsc = ~np.isfinite(vsc)
    in_pass = np.isfinite(vsc) & (vsc >= PASS_VSC_MIN)
    m_active = m_sd if fit_var == "m_sd" else m_reg
    in_win = (~np.isfinite(m_active)) | ((m_active >= BLIND_MASS_MIN_GEV) & (m_active <= BLIND_MASS_MAX_GEV))
    return bad_vsc | (in_pass & in_win)


def assert_arrow_data_blinded(
    frame_or_table: Any,
    fit_var: str,
    *,
    context: str = "",
) -> None:
    """Pure-Arrow/NumPy blinding verification identical to `data_products_v2.assert_data_product_blinded`."""
    validate_data_fit_var(fit_var)
    frame = ensure_feature_frame(frame_or_table)
    if len(frame) == 0:
        return
    is_mc = frame["is_mc"].to_numpy()
    if np.any(is_mc != 0):
        raise ValueError(f"Data product ({context}) contains {int(np.sum(is_mc != 0))} non-Data rows (is_mc != 0)")

    stored_vsc = frame["fit_vsc"].to_numpy(dtype=np.float32)
    stored_msd = frame["fit_m_sd"].to_numpy(dtype=np.float32)
    stored_mreg = frame["fit_m_reg_w2p"].to_numpy(dtype=np.float32)
    stored_hits = _blind_mask_for_var(stored_vsc, stored_msd, stored_mreg, fit_var)
    if np.any(stored_hits):
        raise AssertionError(
            f"BLINDING VIOLATION ({context}, mode={fit_var}): {int(np.sum(stored_hits))} stored rows fail blinding"
        )

    der = derive_fit_jet(frame)
    outside_pass = der["fit_outside_top4"] & ((~np.isfinite(stored_vsc)) | (stored_vsc >= PASS_VSC_MIN))
    if np.any(outside_pass):
        raise AssertionError(
            f"BLINDING VIOLATION ({context}, mode={fit_var}): {int(np.sum(outside_pass))} fit_outside_top4 rows in Pass"
        )
    in_top4 = ~der["fit_outside_top4"]
    if np.any(in_top4):
        der_hits = _blind_mask_for_var(
            der["fit_vsc"][in_top4],
            der["fit_m_sd"][in_top4],
            der["fit_m_reg_w2p"][in_top4],
            fit_var,
        )
        if np.any(der_hits):
            raise AssertionError(
                f"BLINDING VIOLATION ({context}, mode={fit_var}): {int(np.sum(der_hits))} derived rows fail blinding"
            )


def mass_to_bin(mass_gev: np.ndarray) -> np.ndarray:
    """Map pool masses in [20, 250] GeV to 10-GeV bin indices 0..22."""
    m = np.asarray(mass_gev, dtype=np.float64)
    return np.clip(np.floor((m - POOL_MASS_MIN_GEV) / MASS_BIN_WIDTH_GEV).astype(np.int8), 0, N_MASS_BINS - 1)


def load_jms_jmr_proxy_params(jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON) -> dict[str, Any]:
    """Load m_SD JMS/JMR calibration parameters and compute the m_reg,W2p proxy bracket constants."""
    jp = Path(jms_jmr_json)
    if not jp.is_file():
        raise FileNotFoundError(f"Missing JMS/JMR calibration JSON: {jp}")
    js = json.loads(jp.read_text())
    jms = float(js["JMS"])
    jms_err = float(js["JMS_err"])
    jmr = float(js["JMR"])
    jmr_err = float(js["JMR_err"])
    sigma = float(js["pass"]["mc"]["sigma"])
    mu = float(js["pass"]["mc"]["mu"])
    if not (jms > 0.0 and jms_err >= 0.0 and mu > 0.0 and sigma > 0.0):
        raise ValueError(f"Invalid JMS/JMR parameters in {jp}: JMS={jms}, mu={mu}, sigma={sigma}")

    rel_res = sigma / mu
    jms_up_factor = (jms + jms_err) / jms
    jms_down_factor = (jms - jms_err) / jms
    if not (jms_up_factor > 0.0 and jms_down_factor > 0.0):
        raise ValueError(f"Invalid JMS proxy factors: up={jms_up_factor}, down={jms_down_factor}")

    jmr_nom_width = float(np.sqrt(max(jmr * jmr - 1.0, 0.0)) * rel_res)
    jmr_up_width = float(np.sqrt(max((jmr + jmr_err) ** 2 - 1.0, 0.0)) * rel_res)
    jmr_down_width = float(np.sqrt(max((jmr - jmr_err) ** 2 - 1.0, 0.0)) * rel_res)

    return {
        "source_json": str(jp),
        "JMS": jms,
        "JMS_err": jms_err,
        "jms_up_factor": float(jms_up_factor),
        "jms_down_factor": float(jms_down_factor),
        "JMR": jmr,
        "JMR_err": jmr_err,
        "m_sd_pass_mc_mu": mu,
        "m_sd_pass_mc_sigma": sigma,
        "m_sd_rel_resolution": float(rel_res),
        "jmr_nom_width": jmr_nom_width,
        "jmr_up_width": jmr_up_width,
        "jmr_down_width": jmr_down_width,
        "seed": f"0x{int(MREG_JMR_PROXY_SEED):016x}",
        "seed_uint64": int(MREG_JMR_PROXY_SEED),
        "hash_key_fields": list(MREG_PROXY_HASH_KEY_FIELDS),
    }


def _splitmix64(value: np.ndarray | np.uint64) -> np.ndarray:
    with np.errstate(over="ignore"):
        val = value + np.uint64(0x9E3779B97F4A7C15)
        val = (val ^ (val >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        val = (val ^ (val >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return val ^ (val >> np.uint64(31))


def _sample_name_u64(sample_name: str) -> np.uint64:
    digest = hashlib.sha256(str(sample_name).encode("utf-8")).digest()
    return np.frombuffer(digest[:8], dtype="<u8")[0]


def sample_names_to_u64_table(sample_names: Sequence[str]) -> np.ndarray:
    """Map ordered sample names to deterministic 64-bit SHA-256 tags."""
    return np.array([_sample_name_u64(s) for s in sample_names], dtype=np.uint64)


def deterministic_mreg_jmr_gaussian(
    sample_hash: np.ndarray | np.uint64,
    task_id: np.ndarray | int,
    row_idx: np.ndarray | int,
    event: np.ndarray | int,
    *,
    seed: np.uint64 = MREG_JMR_PROXY_SEED,
) -> np.ndarray:
    """Deterministic N(0, 1) draw per unique physical MC row `(sample_name, task_id, row_idx, event)`."""
    sh = np.asarray(sample_hash, dtype=np.uint64)
    tid = np.asarray(task_id, dtype=np.int64).astype(np.uint64)
    ridx = np.asarray(row_idx, dtype=np.int64).astype(np.uint64)
    ev = np.asarray(event, dtype=np.int64).astype(np.uint64)

    h = _splitmix64(np.uint64(seed) ^ sh)
    h = _splitmix64(h ^ tid)
    h = _splitmix64(h ^ ridx)
    h = _splitmix64(h ^ ev)
    h2 = _splitmix64(h)
    inv = 1.0 / 9007199254740992.0  # 2**53
    u1 = ((h >> np.uint64(11)).astype(np.float64) + 0.5) * inv
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) * inv
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def apply_mreg_proxy_jms_jmr(
    m_reg: np.ndarray,
    var_name: str,
    *,
    sample_names: Sequence[str] | None = None,
    sample_id: np.ndarray | None = None,
    sample_name: str | None = None,
    task_id: np.ndarray | int | None = None,
    row_idx: np.ndarray | int | None = None,
    event: np.ndarray | None = None,
    proxy_params: dict[str, Any] | None = None,
    sample_hash_lut: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single source of truth for the m_reg,W2p proxy JMS/JMR bracket (MC only, jms/jmr vars only).

    Returns `(m_reg_shifted_f64, in_mreg_pool_bool, m_reg_bin_int8)`.
    """
    m_out = np.asarray(m_reg, dtype=np.float64).copy()
    if var_name in MREG_PROXY_JMS_JMR_VARIATIONS:
        params = load_jms_jmr_proxy_params() if proxy_params is None else proxy_params
        if var_name == "jms_up":
            m_out = m_out * float(params["jms_up_factor"])
        elif var_name == "jms_down":
            m_out = m_out * float(params["jms_down_factor"])
        else:
            width = float(params["jmr_up_width"] if var_name == "jmr_up" else params["jmr_down_width"])
            if width > 0.0:
                if sample_name is not None:
                    sh: np.ndarray | np.uint64 = _sample_name_u64(sample_name)
                else:
                    if sample_id is None:
                        raise ValueError("apply_mreg_proxy_jms_jmr requires sample_name or sample_id for jmr_up")
                    if sample_hash_lut is None:
                        if sample_names is None:
                            raise ValueError("apply_mreg_proxy_jms_jmr requires sample_hash_lut or sample_names")
                        lut = sample_names_to_u64_table(sample_names)
                    else:
                        lut = sample_hash_lut
                    sh = lut[np.asarray(sample_id, dtype=np.int64)]
                if task_id is None or row_idx is None or event is None:
                    raise ValueError("apply_mreg_proxy_jms_jmr requires task_id, row_idx, event for jmr_up")
                seed_u64 = np.uint64(params.get("seed_uint64", MREG_JMR_PROXY_SEED))
                g = deterministic_mreg_jmr_gaussian(sh, task_id, row_idx, event, seed=seed_u64)
                m_out = m_out * (1.0 + g * width)

    in_pool = np.isfinite(m_out) & (m_out >= POOL_MASS_MIN_GEV) & (m_out <= POOL_MASS_MAX_GEV)
    m_bin = mass_to_bin(np.where(in_pool, m_out, POOL_MASS_MIN_GEV))
    return m_out, in_pool, m_bin


def compute_pool_and_regions(frame: Any) -> dict[str, Any]:
    """Derive fit jet, check `fold == event % 5`, and partition into Stage 3-4 pool & ABCD regions."""
    f = ensure_feature_frame(frame)
    der = derive_fit_jet(f)
    ch = f["channel_id_uni"].to_numpy(dtype=np.int16)
    ev = f["event"].to_numpy(dtype=np.uint64)
    fold = f["fold"].to_numpy(dtype=np.int8)

    msd = der["fit_m_sd"]
    mreg = der["fit_m_reg_w2p"]
    vsc = der["fit_vsc"]
    outside = der["fit_outside_top4"]

    pool = (
        (~outside)
        & (ch >= 0)
        & (ch <= 4)
        & np.isfinite(vsc)
        & np.isfinite(msd)
        & (msd >= POOL_MASS_MIN_GEV)
        & (msd <= POOL_MASS_MAX_GEV)
        & np.isfinite(mreg)
        & (mreg >= POOL_MASS_MIN_GEV)
        & (mreg <= POOL_MASS_MAX_GEV)
    )
    if np.any(pool):
        expected_fold = (ev[pool] % np.uint64(5)).astype(np.int8)
        if not np.array_equal(fold[pool], expected_fold):
            raise AssertionError("Fold mismatch: stored `fold` differs from `uint64(event) % 5`")

    is_pass = pool & (vsc >= PASS_VSC_MIN)
    is_fail_near = pool & (vsc >= FAIL_NEAR_VSC_MIN) & (vsc < PASS_VSC_MIN)
    is_fail_far = pool & (vsc < FAIL_NEAR_VSC_MIN)
    return {
        "fit_outside_top4": outside,
        "pool": pool,
        "is_pass": is_pass,
        "is_fail_near": is_fail_near,
        "is_fail_far": is_fail_far,
        "ch_id": ch.astype(np.int8),
        "fold": fold,
        "event": f["event"].to_numpy(dtype=np.int64),
        "fit_vsc": vsc,
        "fit_m_sd": msd,
        "fit_m_reg_w2p": mreg,
        "derived": der,
    }


def _accum_hist_3d(
    counts: np.ndarray,
    yield_w: np.ndarray,
    var_w2: np.ndarray,
    ch: np.ndarray,
    fold: np.ndarray,
    m_bin: np.ndarray,
    w: np.ndarray | None = None,
) -> None:
    if len(ch) == 0:
        return
    flat = ch.astype(np.int64) * (5 * N_MASS_BINS) + fold.astype(np.int64) * N_MASS_BINS + m_bin.astype(np.int64)
    n_tot = 5 * 5 * N_MASS_BINS
    counts += np.bincount(flat, minlength=n_tot).reshape(5, 5, N_MASS_BINS)
    if w is None:
        w_f = np.ones(len(ch), dtype=np.float64)
    else:
        w_f = np.asarray(w, dtype=np.float64)
    yield_w += np.bincount(flat, weights=w_f, minlength=n_tot).reshape(5, 5, N_MASS_BINS)
    var_w2 += np.bincount(flat, weights=w_f * w_f, minlength=n_tot).reshape(5, 5, N_MASS_BINS)


def _accum_hist_yield_only(
    yield_arr: np.ndarray,
    ch: np.ndarray,
    fold: np.ndarray,
    m_bin: np.ndarray,
    w: np.ndarray,
) -> None:
    if len(ch) == 0:
        return
    flat = ch.astype(np.int64) * (5 * N_MASS_BINS) + fold.astype(np.int64) * N_MASS_BINS + m_bin.astype(np.int64)
    yield_arr += np.bincount(flat, weights=np.asarray(w, dtype=np.float64), minlength=5 * 5 * N_MASS_BINS).reshape(
        5, 5, N_MASS_BINS
    )


def validate_fail_near_min_vsc(edge: float) -> tuple[float, int]:
    """Validate `fail_near_min_vsc` scan value in `(0.01, 0.02, 0.03, 0.05)` and return `(edge, subband_split_idx)`."""
    val = float(edge)
    if not np.isfinite(val):
        raise ValueError(f"fail_near_min_vsc must be finite, got {edge!r}")
    for split_idx, cand in enumerate(VALID_FAIL_NEAR_MIN_VSC, start=1):
        if abs(val - cand) <= 1e-12:
            return cand, split_idx
    raise ValueError(
        f"Unsupported fail_near_min_vsc={edge!r}; expected one of {VALID_FAIL_NEAR_MIN_VSC}"
    )


def fail_vsc_to_subband(vsc: np.ndarray) -> np.ndarray:
    """Map Fail `fit_vsc` (`< 0.10`) into 5 sub-band indices 0..4 for edges `(0, 0.01, 0.02, 0.03, 0.05, 0.10)`."""
    arr = np.asarray(vsc)
    dt = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    splits = np.asarray(VALID_FAIL_NEAR_MIN_VSC, dtype=dt)
    return np.clip(
        np.searchsorted(splits, arr, side="right"),
        0,
        N_FAIL_SUBBANDS - 1,
    ).astype(np.int8)


def _accum_hist_4d(
    counts: np.ndarray,
    yield_w: np.ndarray,
    var_w2: np.ndarray,
    sb: np.ndarray,
    ch: np.ndarray,
    fold: np.ndarray,
    m_bin: np.ndarray,
    w: np.ndarray | None = None,
) -> None:
    if len(ch) == 0:
        return
    stride = 5 * 5 * N_MASS_BINS
    flat = (
        sb.astype(np.int64) * stride
        + ch.astype(np.int64) * (5 * N_MASS_BINS)
        + fold.astype(np.int64) * N_MASS_BINS
        + m_bin.astype(np.int64)
    )
    n_tot = N_FAIL_SUBBANDS * stride
    shape = (N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS)
    counts += np.bincount(flat, minlength=n_tot).reshape(shape)
    w_f = np.ones(len(ch), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    yield_w += np.bincount(flat, weights=w_f, minlength=n_tot).reshape(shape)
    var_w2 += np.bincount(flat, weights=w_f * w_f, minlength=n_tot).reshape(shape)


def _accum_hist_4d_yield_only(
    yield_arr: np.ndarray,
    sb: np.ndarray,
    ch: np.ndarray,
    fold: np.ndarray,
    m_bin: np.ndarray,
    w: np.ndarray,
) -> None:
    if len(ch) == 0:
        return
    stride = 5 * 5 * N_MASS_BINS
    flat = (
        sb.astype(np.int64) * stride
        + ch.astype(np.int64) * (5 * N_MASS_BINS)
        + fold.astype(np.int64) * N_MASS_BINS
        + m_bin.astype(np.int64)
    )
    n_tot = N_FAIL_SUBBANDS * stride
    yield_arr += np.bincount(flat, weights=np.asarray(w, dtype=np.float64), minlength=n_tot).reshape(
        N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS
    )


def _parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str | None, valid: tuple[str, ...]) -> list[str]:
    if raw is None or not raw.strip():
        return list(valid)
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    for v in vals:
        if v not in valid:
            raise ValueError(f"Unsupported item {v!r}; expected subset of {valid}")
    if len(set(vals)) != len(vals):
        raise ValueError(f"Duplicate entries in list: {vals}")
    return vals


def _load_mc_tasks(prod_out: Path, task_ids: Sequence[int] | None) -> list[dict[str, Any]]:
    meta_dir = prod_out / "meta"
    metas = []
    for mp in sorted(meta_dir.glob("task_*.json")):
        if mp.name.startswith("."):
            continue
        js = json.loads(mp.read_text())
        if js.get("kind") != "mc":
            continue
        if int(js.get("n_files_failed", -1)) != 0 or int(js.get("n_files_ok", -1)) != int(
            js.get("n_files_requested", -2)
        ):
            raise RuntimeError(f"Incomplete MC task metadata: {mp}")
        metas.append(js)
    metas.sort(key=lambda m: int(m["task_id"]))
    if task_ids is not None:
        want = set(int(t) for t in task_ids)
        metas = [m for m in metas if int(m["task_id"]) in want]
        found = {int(m["task_id"]) for m in metas}
        missing = sorted(want - found)
        if missing:
            raise FileNotFoundError(f"Requested MC task_ids not found under {meta_dir}: {missing}")
    if not metas:
        raise RuntimeError(f"No MC tasks selected under {meta_dir}")
    return metas


def _build_mc_pass_schema(n_classes: int, target_mode: str, is_nominal: bool) -> pa.Schema:
    fields: list[pa.Field] = [
        pa.field("sig_logit", pa.float64()),
        pa.field("sig_score", pa.float32()),
    ]
    if target_mode in ("cls6", "cls8"):
        for c in range(n_classes):
            fields.append(pa.field(f"class_logit_{c}", pa.float32()))
    fields.extend(
        [
            pa.field("m_sd", pa.float32()),
            pa.field("m_reg", pa.float32()),
            pa.field("m_sd_bin", pa.int8()),
            pa.field("m_reg_bin", pa.int8()),
            pa.field("fit_vsc", pa.float32()),
            pa.field("w_255", pa.float64()),
            pa.field("w_base_sq", pa.float64()),
            pa.field("fold", pa.int8()),
            pa.field("ch_id", pa.int8()),
            pa.field("proc_id", pa.int8()),
            pa.field("sample_id", pa.int16()),
            pa.field("task_id", pa.int16()),
            pa.field("row_idx", pa.int32()),
            pa.field("event", pa.int64()),
        ]
    )
    if is_nominal:
        fields.extend(
            [
                pa.field("pu_ratio_up", pa.float32()),
                pa.field("pu_ratio_down", pa.float32()),
                pa.field("gen_mult_bucket", pa.int8()),
            ]
        )
    return pa.schema(fields)


def _format_proc_channel_summary(
    counts: np.ndarray,
    yield_w: np.ndarray,
    var_w2: np.ndarray,
) -> dict[str, Any]:
    """Summarize `[n_samples, 5, 5, 23]` or `[6, 5]` arrays by `(process_class, channel)`."""
    out: dict[str, Any] = {}
    for gid, gname in enumerate(MC_GROUPS):
        per_ch: dict[str, Any] = {}
        for cid in range(5):
            per_ch[str(cid)] = {
                "counts": int(counts[gid, cid]),
                "yield_w255": float(yield_w[gid, cid]),
                "var_w2": float(var_w2[gid, cid]),
            }
        out[gname] = {
            "total_counts": int(np.sum(counts[gid])),
            "total_yield_w255": float(np.sum(yield_w[gid])),
            "total_var_w2": float(np.sum(var_w2[gid])),
            "by_channel": per_ch,
        }
    return out


def build_mc_cache(
    arm_dir: str | Path,
    out_dir: str | Path,
    *,
    prod_out: str | Path = DEFAULT_PROD_OUT,
    variations: Sequence[str] = ALL_MC_VARIATIONS,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    task_ids: Sequence[int] | None = None,
    require_converged: bool = True,
    allow_cpu_neural: bool = False,
    batch_size: int = 100_000,
    stage2_config: str | Path | None = DEFAULT_STAGE2_CONFIG,
    arrays_npz: str | Path | None = None,
    threads: int = 4,
    eval_bs: int = 4096,
    dev_single_model_fold: int | None = None,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Stream `prod_out/` nominal + jet-variation MC, score Pass rows per fold, and bin Fail rows."""
    t_start = time.monotonic()
    out_p = ensure_empty_output_dir(out_dir)
    prod_p = Path(prod_out)
    var_list = _parse_str_list(",".join(variations), ALL_MC_VARIATIONS)
    fold_list = sorted({int(f) for f in folds})
    if not fold_list or any(f < 0 or f > 4 for f in fold_list):
        raise ValueError(f"folds must be a non-empty subset of 0..4, got {folds}")
    if dev_single_model_fold is not None and not (0 <= int(dev_single_model_fold) <= 4):
        raise ValueError(f"dev_single_model_fold must be in 0..4, got {dev_single_model_fold}")

    sample_norm_p = prod_p / "sample_norm.json"
    if not sample_norm_p.is_file():
        raise FileNotFoundError(f"Missing MC sample_norm.json: {sample_norm_p}")
    sample_norm = json.loads(sample_norm_p.read_text())
    sample_names = sorted(sample_norm.keys())
    sample_to_id = {s: i for i, s in enumerate(sample_names)}
    proc_ids_by_sample = np.array(
        [MC_GROUP_TO_ID[sample_norm[s]["process_class"]] for s in sample_names],
        dtype=np.int8,
    )

    mc_metas = _load_mc_tasks(prod_p, task_ids)

    predictors: dict[int, ArmFoldPredictor] = {}
    pred_single: ArmFoldPredictor | None = None
    try:
        if dev_single_model_fold is not None:
            dfold = int(dev_single_model_fold)
            pred_single = load_arm_fold_predictor(
                arm_dir,
                dfold,
                require_converged=require_converged,
                allow_cpu_neural=allow_cpu_neural,
                stage2_config=stage2_config,
                arrays_npz=arrays_npz,
                threads=threads,
                eval_bs=eval_bs,
            )
            predictors[dfold] = pred_single
            p0 = pred_single
        else:
            for f in fold_list:
                predictors[f] = load_arm_fold_predictor(
                    arm_dir,
                    f,
                    require_converged=require_converged,
                    allow_cpu_neural=allow_cpu_neural,
                    stage2_config=stage2_config,
                    arrays_npz=arrays_npz,
                    threads=threads,
                    eval_bs=eval_bs,
                )
            p0 = predictors[fold_list[0]]
        score_cols = required_input_columns(p0.family)
        meta_cols_base = ["event", "fold", "channel_id_uni", "gen_weight_pu"]
        nom_extra_cols = [
            "pu_ratio_up",
            "pu_ratio_down",
            "gen_mult_bucket",
            "fit_ak8_slot",
            "fit_pt",
            "fit_vsc",
            "fit_m_sd",
            "fit_m_reg_w2p",
            "fit_m_reg_gen",
        ]

        n_samples = len(sample_names)
        proxy_params = load_jms_jmr_proxy_params(jms_jmr_json)
        variation_reports: dict[str, Any] = {}
        total_pass_scored = 0
        total_score_time_s = 0.0
        total_pool_rows_seen = 0

        for var_name in var_list:
            t_var0 = time.monotonic()
            is_nominal = var_name == "nominal"
            is_proxy_var = var_name in MREG_PROXY_JMS_JMR_VARIATIONS
            read_cols = list(dict.fromkeys(score_cols + meta_cols_base + (nom_extra_cols if is_nominal else [])))
            out_schema = _build_mc_pass_schema(p0.n_classes, p0.target_mode, is_nominal=is_nominal)
            pq_out = out_p / f"mc_{var_name}.parquet"

            sb_msd_cnt = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
            sb_msd_y = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_msd_v = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_mreg_cnt = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
            sb_mreg_y = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_mreg_v = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)

            if is_proxy_var:
                sb_mreg_px_cnt = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
                sb_mreg_px_y = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
                sb_mreg_px_v = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)

            if is_nominal:
                sb_msd_pu_up = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
                sb_msd_pu_dn = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
                sb_mreg_pu_up = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
                sb_mreg_pu_dn = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)

            pass_cnt_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.int64)
            pass_y_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            pass_v_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            pass_cnt_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.int64)
            pass_y_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            pass_v_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)

            var_pass_scored = 0
            var_pass_mreg_proxy_extra = 0
            var_score_time_s = 0.0
            var_tasks_used: list[int] = []

            with pq.ParquetWriter(pq_out, out_schema, compression="zstd") as writer:
                for m in mc_metas:
                    pq_in = m["paths_by_key"].get(var_name)
                    if not pq_in:
                        if not is_nominal and not bool(m.get("run_jet_variations", False)):
                            continue
                        raise FileNotFoundError(f"Missing {var_name} parquet path in meta for {m['tag']}")
                    pq_in_p = Path(pq_in)
                    if not pq_in_p.is_file():
                        raise FileNotFoundError(f"Missing MC parquet file: {pq_in_p}")

                    var_tasks_used.append(int(m["task_id"]))
                    sample_name = str(m["sample"])
                    samp_id = int(sample_to_id[sample_name])
                    proc_id = int(MC_GROUP_TO_ID[m["process_class"]])
                    scale_255 = float(sample_norm[sample_name]["weight_255_scale"])
                    task_id_i = int(m["task_id"])

                    pf = pq.ParquetFile(pq_in_p)
                    row_offset = 0
                    for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                        n_b = batch.num_rows
                        tbl = pa.Table.from_batches([batch])
                        frame = ensure_feature_frame(tbl)
                        reg = compute_pool_and_regions(frame)
                        if is_nominal:
                            assert_pass_skim_matches_derived(
                                frame,
                                reg["derived"],
                                context=f"mc:{var_name}:{m['tag']}",
                            )

                        pool = reg["pool"]
                        ch_all = reg["ch_id"]
                        fold_all = reg["fold"]
                        msd_all = reg["fit_m_sd"]
                        mreg_all = reg["fit_m_reg_w2p"]

                        if is_proxy_var:
                            base_no_mreg = (
                                (~reg["fit_outside_top4"])
                                & (ch_all >= 0)
                                & (ch_all <= 4)
                                & np.isfinite(reg["fit_vsc"])
                                & np.isfinite(msd_all)
                                & (msd_all >= POOL_MASS_MIN_GEV)
                                & (msd_all <= POOL_MASS_MAX_GEV)
                                & np.isfinite(mreg_all)
                            )
                            pool_mreg_proxy = np.zeros(n_b, dtype=bool)
                            mreg_px_bin_all = np.zeros(n_b, dtype=np.int8)
                            if np.any(base_no_mreg):
                                b_idx = np.flatnonzero(base_no_mreg)
                                _, in_px, px_bin = apply_mreg_proxy_jms_jmr(
                                    mreg_all[b_idx],
                                    var_name,
                                    sample_name=sample_name,
                                    task_id=task_id_i,
                                    row_idx=row_offset + b_idx,
                                    event=reg["event"][b_idx],
                                    proxy_params=proxy_params,
                                )
                                pool_mreg_proxy[b_idx] = in_px
                                mreg_px_bin_all[b_idx] = px_bin
                            extra_px = pool_mreg_proxy & (~pool)
                            if np.any(extra_px):
                                ev_ex = reg["event"][extra_px].astype(np.uint64)
                                if not np.array_equal(fold_all[extra_px], (ev_ex % np.uint64(5)).astype(np.int8)):
                                    raise AssertionError("Fold mismatch on proxy-buffered rows")
                            pool_write = pool | pool_mreg_proxy
                        else:
                            pool_mreg_proxy = pool
                            pool_write = pool
                            mreg_px_bin_all = None

                        total_pool_rows_seen += int(np.sum(pool))
                        if not np.any(pool_write):
                            row_offset += n_b
                            continue

                        w_255 = frame["gen_weight_pu"].to_numpy(dtype=np.float64) * scale_255
                        if np.any(~np.isfinite(w_255[pool_write])):
                            raise ValueError(f"Non-finite gen_weight_pu in {pq_in_p}")

                        msd_bin_all = mass_to_bin(np.where(pool_write, msd_all, POOL_MASS_MIN_GEV))
                        mreg_bin_all = mass_to_bin(np.where(pool, mreg_all, POOL_MASS_MIN_GEV))

                        if is_nominal:
                            pu_up = frame["pu_ratio_up"].to_numpy(dtype=np.float32)
                            pu_dn = frame["pu_ratio_down"].to_numpy(dtype=np.float32)
                            gm_all = frame["gen_mult_bucket"].to_numpy(dtype=np.int8)
                            if np.any(~np.isfinite(pu_up[pool])) or np.any(~np.isfinite(pu_dn[pool])):
                                raise ValueError(f"Non-finite pu_ratio_up/down in {pq_in_p}")
                        else:
                            pu_up = pu_dn = gm_all = None

                        # 1. Fail sub-bands (0..4 for edges 0, 0.01, 0.02, 0.03, 0.05, 0.10) without running Pass classifier
                        m_fail = reg["is_fail_near"] | reg["is_fail_far"]
                        if np.any(m_fail):
                            sb_fail = fail_vsc_to_subband(reg["fit_vsc"][m_fail])
                            _accum_hist_4d(
                                sb_msd_cnt[samp_id], sb_msd_y[samp_id], sb_msd_v[samp_id],
                                sb_fail, ch_all[m_fail], fold_all[m_fail], msd_bin_all[m_fail], w_255[m_fail],
                            )
                            _accum_hist_4d(
                                sb_mreg_cnt[samp_id], sb_mreg_y[samp_id], sb_mreg_v[samp_id],
                                sb_fail, ch_all[m_fail], fold_all[m_fail], mreg_bin_all[m_fail], w_255[m_fail],
                            )
                            if is_nominal:
                                assert pu_up is not None and pu_dn is not None
                                _accum_hist_4d_yield_only(
                                    sb_msd_pu_up[samp_id], sb_fail, ch_all[m_fail], fold_all[m_fail], msd_bin_all[m_fail],
                                    w_255[m_fail] * pu_up[m_fail],
                                )
                                _accum_hist_4d_yield_only(
                                    sb_msd_pu_dn[samp_id], sb_fail, ch_all[m_fail], fold_all[m_fail], msd_bin_all[m_fail],
                                    w_255[m_fail] * pu_dn[m_fail],
                                )
                                _accum_hist_4d_yield_only(
                                    sb_mreg_pu_up[samp_id], sb_fail, ch_all[m_fail], fold_all[m_fail], mreg_bin_all[m_fail],
                                    w_255[m_fail] * pu_up[m_fail],
                                )
                                _accum_hist_4d_yield_only(
                                    sb_mreg_pu_dn[samp_id], sb_fail, ch_all[m_fail], fold_all[m_fail], mreg_bin_all[m_fail],
                                    w_255[m_fail] * pu_dn[m_fail],
                                )

                        if is_proxy_var:
                            assert mreg_px_bin_all is not None
                            m_fail_px = pool_mreg_proxy & (reg["fit_vsc"] < PASS_VSC_MIN)
                            if np.any(m_fail_px):
                                sb_fail_px = fail_vsc_to_subband(reg["fit_vsc"][m_fail_px])
                                _accum_hist_4d(
                                    sb_mreg_px_cnt[samp_id], sb_mreg_px_y[samp_id], sb_mreg_px_v[samp_id],
                                    sb_fail_px, ch_all[m_fail_px], fold_all[m_fail_px], mreg_px_bin_all[m_fail_px], w_255[m_fail_px],
                                )

                        # 2. Pass region: record all-5-fold stats (raw pool) and score rows in `fold_list` (including proxy-buffered boundary rows)
                        m_pass_raw = reg["is_pass"]
                        m_pass_write = pool_write & (reg["fit_vsc"] >= PASS_VSC_MIN)
                        if np.any(m_pass_raw):
                            ch_p5 = ch_all[m_pass_raw].astype(np.int64)
                            w_p5 = w_255[m_pass_raw]
                            pass_cnt_all5[proc_id] += np.bincount(ch_p5, minlength=5)
                            pass_y_all5[proc_id] += np.bincount(ch_p5, weights=w_p5, minlength=5)
                            pass_v_all5[proc_id] += np.bincount(ch_p5, weights=w_p5 * w_p5, minlength=5)

                        if np.any(m_pass_write):
                            if pred_single is not None:
                                fold_sel = np.isin(fold_all, fold_list) if len(fold_list) < 5 else np.ones(len(fold_all), dtype=bool)
                                iter_items = [(pred_single, np.flatnonzero(m_pass_write & fold_sel))]
                            else:
                                iter_items = [(predictors[f], np.flatnonzero(m_pass_write & (fold_all == f))) for f in fold_list]

                            for pred_obj, sel_f in iter_items:
                                if len(sel_f) == 0:
                                    continue
                                tbl_f = tbl.take(pa.array(sel_f, type=pa.int32()))
                                t_sc0 = time.monotonic()
                                scored = score_batch(pred_obj, tbl_f, return_class_logits=True)
                                dt_sc = time.monotonic() - t_sc0
                                var_score_time_s += dt_sc
                                total_score_time_s += dt_sc
                                n_f = len(sel_f)
                                var_pass_scored += n_f
                                total_pass_scored += n_f
                                raw_mask_f = m_pass_raw[sel_f]
                                var_pass_mreg_proxy_extra += int(np.sum(~raw_mask_f))

                                if np.any(raw_mask_f):
                                    w_raw_f = w_255[sel_f][raw_mask_f]
                                    ch_raw_f = ch_all[sel_f][raw_mask_f]
                                    pass_cnt_sel[proc_id] += np.bincount(ch_raw_f.astype(np.int64), minlength=5)
                                    pass_y_sel[proc_id] += np.bincount(ch_raw_f.astype(np.int64), weights=w_raw_f, minlength=5)
                                    pass_v_sel[proc_id] += np.bincount(ch_raw_f.astype(np.int64), weights=w_raw_f * w_raw_f, minlength=5)

                                w_f = w_255[sel_f]
                                w2_f = w_f * w_f
                                ch_f = ch_all[sel_f]

                                cols_out: dict[str, Any] = {
                                    "sig_logit": pa.array(scored["sig_logit"], type=pa.float64()),
                                    "sig_score": pa.array(scored["sig_score"], type=pa.float32()),
                                }
                                if p0.target_mode in ("cls6", "cls8"):
                                    cls_lg = scored["class_logits"]
                                    assert cls_lg is not None
                                    for c in range(p0.n_classes):
                                        cols_out[f"class_logit_{c}"] = pa.array(
                                            cls_lg[:, c].astype(np.float32), type=pa.float32()
                                        )
                                cols_out.update(
                                    {
                                        "m_sd": pa.array(msd_all[sel_f], type=pa.float32()),
                                        "m_reg": pa.array(mreg_all[sel_f], type=pa.float32()),
                                        "m_sd_bin": pa.array(msd_bin_all[sel_f], type=pa.int8()),
                                        "m_reg_bin": pa.array(mreg_bin_all[sel_f], type=pa.int8()),
                                        "fit_vsc": pa.array(reg["fit_vsc"][sel_f], type=pa.float32()),
                                        "w_255": pa.array(w_f, type=pa.float64()),
                                        "w_base_sq": pa.array(w2_f, type=pa.float64()),
                                        "fold": pa.array(fold_all[sel_f], type=pa.int8()),
                                        "ch_id": pa.array(ch_f, type=pa.int8()),
                                        "proc_id": pa.array(np.full(n_f, proc_id, dtype=np.int8), type=pa.int8()),
                                        "sample_id": pa.array(np.full(n_f, samp_id, dtype=np.int16), type=pa.int16()),
                                        "task_id": pa.array(np.full(n_f, task_id_i, dtype=np.int16), type=pa.int16()),
                                        "row_idx": pa.array((row_offset + sel_f).astype(np.int32), type=pa.int32()),
                                        "event": pa.array(reg["event"][sel_f], type=pa.int64()),
                                    }
                                )
                                if is_nominal:
                                    assert pu_up is not None and pu_dn is not None and gm_all is not None
                                    cols_out["pu_ratio_up"] = pa.array(pu_up[sel_f], type=pa.float32())
                                    cols_out["pu_ratio_down"] = pa.array(pu_dn[sel_f], type=pa.float32())
                                    cols_out["gen_mult_bucket"] = pa.array(gm_all[sel_f], type=pa.int8())
                                writer.write_table(pa.table(cols_out, schema=out_schema))

                        row_offset += n_b

            fn_msd_cnt = sb_msd_cnt[:, 1:].sum(axis=1)
            fn_msd_y = sb_msd_y[:, 1:].sum(axis=1)
            fn_msd_v = sb_msd_v[:, 1:].sum(axis=1)
            fn_mreg_cnt = sb_mreg_cnt[:, 1:].sum(axis=1)
            fn_mreg_y = sb_mreg_y[:, 1:].sum(axis=1)
            fn_mreg_v = sb_mreg_v[:, 1:].sum(axis=1)

            ff_msd_cnt = sb_msd_cnt[:, 0]
            ff_msd_y = sb_msd_y[:, 0]
            ff_msd_v = sb_msd_v[:, 0]
            ff_mreg_cnt = sb_mreg_cnt[:, 0]
            ff_mreg_y = sb_mreg_y[:, 0]
            ff_mreg_v = sb_mreg_v[:, 0]

            npz_out = out_p / f"mc_fail_hists_{var_name}.npz"
            npz_kw: dict[str, Any] = {
                "sample_names": np.array(sample_names),
                "proc_ids_by_sample": proc_ids_by_sample,
                "fail_subband_edges": np.array(FAIL_SUBBAND_EDGES, dtype=np.float64),
                "fail_subbands_msd_counts": sb_msd_cnt,
                "fail_subbands_msd_yield_w": sb_msd_y,
                "fail_subbands_msd_var_w2": sb_msd_v,
                "fail_subbands_mreg_counts": sb_mreg_cnt,
                "fail_subbands_mreg_yield_w": sb_mreg_y,
                "fail_subbands_mreg_var_w2": sb_mreg_v,
                "fail_near_msd_counts": fn_msd_cnt,
                "fail_near_msd_yield_w": fn_msd_y,
                "fail_near_msd_var_w2": fn_msd_v,
                "fail_near_mreg_counts": fn_mreg_cnt,
                "fail_near_mreg_yield_w": fn_mreg_y,
                "fail_near_mreg_var_w2": fn_mreg_v,
                "fail_far_msd_counts": ff_msd_cnt,
                "fail_far_msd_yield_w": ff_msd_y,
                "fail_far_msd_var_w2": ff_msd_v,
                "fail_far_mreg_counts": ff_mreg_cnt,
                "fail_far_mreg_yield_w": ff_mreg_y,
                "fail_far_mreg_var_w2": ff_mreg_v,
            }
            if is_nominal:
                npz_kw.update(
                    {
                        "fail_subbands_msd_yield_pu_up": sb_msd_pu_up,
                        "fail_subbands_msd_yield_pu_down": sb_msd_pu_dn,
                        "fail_subbands_mreg_yield_pu_up": sb_mreg_pu_up,
                        "fail_subbands_mreg_yield_pu_down": sb_mreg_pu_dn,
                        "fail_near_msd_yield_pu_up": sb_msd_pu_up[:, 1:].sum(axis=1),
                        "fail_near_msd_yield_pu_down": sb_msd_pu_dn[:, 1:].sum(axis=1),
                        "fail_far_msd_yield_pu_up": sb_msd_pu_up[:, 0],
                        "fail_far_msd_yield_pu_down": sb_msd_pu_dn[:, 0],
                        "fail_near_mreg_yield_pu_up": sb_mreg_pu_up[:, 1:].sum(axis=1),
                        "fail_near_mreg_yield_pu_down": sb_mreg_pu_dn[:, 1:].sum(axis=1),
                        "fail_far_mreg_yield_pu_up": sb_mreg_pu_up[:, 0],
                        "fail_far_mreg_yield_pu_down": sb_mreg_pu_dn[:, 0],
                    }
                )
            if is_proxy_var:
                npz_kw.update(
                    {
                        "fail_subbands_mreg_proxy_counts": sb_mreg_px_cnt,
                        "fail_subbands_mreg_proxy_yield_w": sb_mreg_px_y,
                        "fail_subbands_mreg_proxy_var_w2": sb_mreg_px_v,
                        "fail_near_mreg_proxy_counts": sb_mreg_px_cnt[:, 1:].sum(axis=1),
                        "fail_near_mreg_proxy_yield_w": sb_mreg_px_y[:, 1:].sum(axis=1),
                        "fail_near_mreg_proxy_var_w2": sb_mreg_px_v[:, 1:].sum(axis=1),
                        "fail_far_mreg_proxy_counts": sb_mreg_px_cnt[:, 0],
                        "fail_far_mreg_proxy_yield_w": sb_mreg_px_y[:, 0],
                        "fail_far_mreg_proxy_var_w2": sb_mreg_px_v[:, 0],
                    }
                )
            np.savez(npz_out, **npz_kw)

            # Aggregate Fail yields over selected folds AND all 5 folds per (proc_id, ch_id)
            fn_cnt_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.int64)
            fn_y_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            fn_v_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            ff_cnt_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.int64)
            ff_y_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            ff_v_sel = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            fn_cnt_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.int64)
            fn_y_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            fn_v_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            ff_cnt_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.int64)
            ff_y_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            ff_v_all5 = np.zeros((len(MC_GROUPS), 5), dtype=np.float64)
            for gid in range(len(MC_GROUPS)):
                sm = proc_ids_by_sample == gid
                if not np.any(sm):
                    continue
                fn_cnt_sel[gid] = fn_msd_cnt[sm][:, :, fold_list, :].sum(axis=(0, 2, 3))
                fn_y_sel[gid] = fn_msd_y[sm][:, :, fold_list, :].sum(axis=(0, 2, 3))
                fn_v_sel[gid] = fn_msd_v[sm][:, :, fold_list, :].sum(axis=(0, 2, 3))
                ff_cnt_sel[gid] = ff_msd_cnt[sm][:, :, fold_list, :].sum(axis=(0, 2, 3))
                ff_y_sel[gid] = ff_msd_y[sm][:, :, fold_list, :].sum(axis=(0, 2, 3))
                ff_v_sel[gid] = ff_msd_v[sm][:, :, fold_list, :].sum(axis=(0, 2, 3))

                fn_cnt_all5[gid] = fn_msd_cnt[sm].sum(axis=(0, 2, 3))
                fn_y_all5[gid] = fn_msd_y[sm].sum(axis=(0, 2, 3))
                fn_v_all5[gid] = fn_msd_v[sm].sum(axis=(0, 2, 3))
                ff_cnt_all5[gid] = ff_msd_cnt[sm].sum(axis=(0, 2, 3))
                ff_y_all5[gid] = ff_msd_y[sm].sum(axis=(0, 2, 3))
                ff_v_all5[gid] = ff_msd_v[sm].sum(axis=(0, 2, 3))

            var_elapsed_s = time.monotonic() - t_var0
            variation_reports[var_name] = {
                "parquet_path": str(pq_out),
                "parquet_bytes": int(pq_out.stat().st_size),
                "fail_hists_npz": str(npz_out),
                "fail_hists_bytes": int(npz_out.stat().st_size),
                "n_tasks_used": len(var_tasks_used),
                "task_ids_used": var_tasks_used,
                "n_pass_rows_scored": int(var_pass_scored),
                "n_pass_mreg_proxy_extra": int(var_pass_mreg_proxy_extra),
                "score_elapsed_s": round(var_score_time_s, 4),
                "total_elapsed_s": round(var_elapsed_s, 4),
                "score_rows_per_s": round(var_pass_scored / max(var_score_time_s, 1e-6), 2),
                "e2e_rows_per_s": round(var_pass_scored / max(var_elapsed_s, 1e-6), 2),
                "selected_folds_yields": {
                    "Pass": _format_proc_channel_summary(pass_cnt_sel, pass_y_sel, pass_v_sel),
                    "Fail_near": _format_proc_channel_summary(fn_cnt_sel, fn_y_sel, fn_v_sel),
                    "Fail_far": _format_proc_channel_summary(ff_cnt_sel, ff_y_sel, ff_v_sel),
                },
                "all5_folds_yields": {
                    "Pass": _format_proc_channel_summary(pass_cnt_all5, pass_y_all5, pass_v_all5),
                    "Fail_near": _format_proc_channel_summary(fn_cnt_all5, fn_y_all5, fn_v_all5),
                    "Fail_far": _format_proc_channel_summary(ff_cnt_all5, ff_y_all5, ff_v_all5),
                },
            }
            print(
                f"[MC {p0.arm_name} | {var_name}] pass_scored={var_pass_scored:,} "
                f"score_s={var_score_time_s:.2f}s ({variation_reports[var_name]['score_rows_per_s']:.0f} rows/s), "
                f"total_s={var_elapsed_s:.2f}s",
                flush=True,
            )

        total_elapsed_s = time.monotonic() - t_start
        loaded_preds = [pred_single] if pred_single is not None else [predictors[f] for f in fold_list]
        manifest = {
            "cache_type": "mc_score_cache",
            "arm": p0.arm_name,
            "arm_dir": str(Path(arm_dir)),
            "family": p0.family,
            "split": p0.split,
            "target_mode": p0.target_mode,
            "n_classes": p0.n_classes,
            "filter_mode": p0.filter_mode,
            "selected_folds": fold_list,
            "require_converged": bool(require_converged),
            "dev_single_model_all_folds": bool(pred_single is not None),
            "dev_single_model_fold": None if dev_single_model_fold is None else int(dev_single_model_fold),
            "dev_single_model_provenance": None if pred_single is None else pred_single.metadata,
            "any_require_converged_overridden": any(p.require_converged_overridden for p in loaded_preds),
            "any_cpu_neural_override": any(p.cpu_neural_override for p in loaded_preds),
            "predictors_by_fold": {str(k): v.metadata for k, v in predictors.items()},
            "prod_out": str(prod_p),
            "processed_task_ids": [int(m["task_id"]) for m in mc_metas],
            "variations": var_list,
            "parquet_paths_by_var": {v: [variation_reports[v]["parquet_path"]] for v in var_list},
            "fail_hists_by_var": {v: variation_reports[v]["fail_hists_npz"] for v in var_list},
            "sample_names": sample_names,
            "proc_ids_by_sample": proc_ids_by_sample.tolist(),
            "fail_subband_edges": list(FAIL_SUBBAND_EDGES),
            "default_fail_near_min_vsc": FAIL_NEAR_VSC_MIN,
            "mreg_proxy_pool_buffered": True,
            "mreg_jms_jmr_proxy_params": proxy_params,
            "throughput": {
                "n_pass_rows_scored": int(total_pass_scored),
                "n_pool_rows_seen": int(total_pool_rows_seen),
                "score_elapsed_s": round(total_score_time_s, 4),
                "total_elapsed_s": round(total_elapsed_s, 4),
                "score_rows_per_s": round(total_pass_scored / max(total_score_time_s, 1e-6), 2),
                "e2e_rows_per_s": round(total_pass_scored / max(total_elapsed_s, 1e-6), 2),
                "peak_rss_mb": _peak_rss_mb(),
            },
            "variation_reports": variation_reports,
        }
        (out_p / "mc_cache_manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest
    finally:
        for pred in predictors.values():
            pred.close()


def merge_mc_cache_shards(
    shard_dirs: Sequence[str | Path],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Merge disjoint MC score-cache shards by summing Fail histograms and indexing shard Parquets."""
    if not shard_dirs:
        raise ValueError("shard_dirs must be non-empty")
    out_p = ensure_empty_output_dir(out_dir)

    manifests: list[dict[str, Any]] = []
    for sd in shard_dirs:
        mp = Path(sd) / "mc_cache_manifest.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing mc_cache_manifest.json in shard {sd}")
        manifests.append(json.loads(mp.read_text()))

    ref = manifests[0]
    match_keys = (
        "arm",
        "family",
        "split",
        "target_mode",
        "n_classes",
        "filter_mode",
        "selected_folds",
        "variations",
        "require_converged",
        "dev_single_model_all_folds",
        "dev_single_model_fold",
        "sample_names",
        "proc_ids_by_sample",
        "fail_subband_edges",
    )
    for idx, mf in enumerate(manifests[1:], start=1):
        for k in match_keys:
            if mf.get(k) != ref.get(k):
                raise ValueError(f"MC shard {shard_dirs[idx]} mismatch on '{k}': {mf.get(k)!r} != {ref.get(k)!r}")

    seen_tasks: set[int] = set()
    all_task_ids: list[int] = []
    for sd, mf in zip(shard_dirs, manifests):
        tids = [int(t) for t in mf["processed_task_ids"]]
        overlap = seen_tasks & set(tids)
        if overlap:
            raise ValueError(f"Duplicate task_ids {sorted(overlap)} across MC shards ({sd})")
        seen_tasks.update(tids)
        all_task_ids.extend(tids)
    all_task_ids.sort()

    var_list = list(ref["variations"])
    parquet_paths_by_var: dict[str, list[str]] = {}
    fail_hists_by_var: dict[str, str] = {}
    merged_var_reports: dict[str, Any] = {}

    def _merge_yield_block(blocks: list[dict[str, Any]]) -> dict[str, Any]:
        out_blk: dict[str, Any] = {}
        for gname in MC_GROUPS:
            per_ch: dict[str, Any] = {}
            tot_cnt = 0
            tot_y = 0.0
            tot_v = 0.0
            for cid in range(5):
                c_sum = sum(int(b[gname]["by_channel"][str(cid)]["counts"]) for b in blocks)
                y_sum = sum(float(b[gname]["by_channel"][str(cid)]["yield_w255"]) for b in blocks)
                v_sum = sum(float(b[gname]["by_channel"][str(cid)]["var_w2"]) for b in blocks)
                per_ch[str(cid)] = {"counts": c_sum, "yield_w255": y_sum, "var_w2": v_sum}
                tot_cnt += c_sum
                tot_y += y_sum
                tot_v += v_sum
            out_blk[gname] = {
                "total_counts": tot_cnt,
                "total_yield_w255": tot_y,
                "total_var_w2": tot_v,
                "by_channel": per_ch,
            }
        return out_blk

    for var_name in var_list:
        pq_paths: list[str] = []
        npz_sum: dict[str, np.ndarray] = {}
        ref_static: dict[str, np.ndarray] = {}
        reports_v = [mf["variation_reports"][var_name] for mf in manifests]

        for rpt in reports_v:
            pq_p = Path(rpt["parquet_path"])
            if not pq_p.is_file():
                raise FileNotFoundError(f"Missing shard MC parquet: {pq_p}")
            pq_paths.append(str(pq_p))
            with np.load(rpt["fail_hists_npz"], allow_pickle=False) as zp:
                for k in zp.files:
                    if k in ("sample_names", "proc_ids_by_sample", "fail_subband_edges"):
                        if k not in ref_static:
                            ref_static[k] = zp[k]
                    elif k not in npz_sum:
                        npz_sum[k] = zp[k].copy()
                    else:
                        npz_sum[k] += zp[k]

        merged_npz = out_p / f"mc_fail_hists_{var_name}.npz"
        np.savez(merged_npz, **ref_static, **npz_sum)
        parquet_paths_by_var[var_name] = pq_paths
        fail_hists_by_var[var_name] = str(merged_npz)
        merged_var_reports[var_name] = {
            "parquet_paths": pq_paths,
            "parquet_bytes": sum(int(r["parquet_bytes"]) for r in reports_v),
            "fail_hists_npz": str(merged_npz),
            "fail_hists_bytes": int(merged_npz.stat().st_size),
            "n_tasks_used": sum(int(r["n_tasks_used"]) for r in reports_v),
            "task_ids_used": sorted(int(t) for r in reports_v for t in r["task_ids_used"]),
            "n_pass_rows_scored": sum(int(r["n_pass_rows_scored"]) for r in reports_v),
            "n_pass_mreg_proxy_extra": sum(int(r.get("n_pass_mreg_proxy_extra", 0)) for r in reports_v),
            "selected_folds_yields": {
                reg_k: _merge_yield_block([r["selected_folds_yields"][reg_k] for r in reports_v])
                for reg_k in ("Pass", "Fail_near", "Fail_far")
            },
            "all5_folds_yields": {
                reg_k: _merge_yield_block([r["all5_folds_yields"][reg_k] for r in reports_v])
                for reg_k in ("Pass", "Fail_near", "Fail_far")
            },
        }

    manifest = {
        "cache_type": "mc_score_cache_merged",
        "arm": ref["arm"],
        "arm_dir": ref["arm_dir"],
        "family": ref["family"],
        "split": ref["split"],
        "target_mode": ref["target_mode"],
        "n_classes": ref["n_classes"],
        "filter_mode": ref["filter_mode"],
        "selected_folds": ref["selected_folds"],
        "require_converged": bool(ref["require_converged"]),
        "dev_single_model_all_folds": bool(ref.get("dev_single_model_all_folds", False)),
        "dev_single_model_fold": ref.get("dev_single_model_fold"),
        "dev_single_model_provenance": ref.get("dev_single_model_provenance"),
        "any_require_converged_overridden": any(bool(m.get("any_require_converged_overridden", False)) for m in manifests),
        "any_cpu_neural_override": any(bool(m.get("any_cpu_neural_override", False)) for m in manifests),
        "predictors_by_fold": ref["predictors_by_fold"],
        "prod_out": ref["prod_out"],
        "shard_dirs": [str(Path(sd)) for sd in shard_dirs],
        "processed_task_ids": all_task_ids,
        "variations": var_list,
        "parquet_paths_by_var": parquet_paths_by_var,
        "fail_hists_by_var": fail_hists_by_var,
        "sample_names": ref["sample_names"],
        "proc_ids_by_sample": ref["proc_ids_by_sample"],
        "fail_subband_edges": ref.get("fail_subband_edges", list(FAIL_SUBBAND_EDGES)),
        "default_fail_near_min_vsc": ref.get("default_fail_near_min_vsc", FAIL_NEAR_VSC_MIN),
        "mreg_proxy_pool_buffered": all(bool(m.get("mreg_proxy_pool_buffered", False)) for m in manifests),
        "mreg_jms_jmr_proxy_params": ref.get("mreg_jms_jmr_proxy_params"),
        "throughput": {
            "n_pass_rows_scored": sum(int(m["throughput"]["n_pass_rows_scored"]) for m in manifests),
            "n_pool_rows_seen": sum(int(m["throughput"]["n_pool_rows_seen"]) for m in manifests),
            "total_elapsed_s_sum": round(sum(float(m["throughput"]["total_elapsed_s"]) for m in manifests), 4),
            "max_peak_rss_mb": max(float(m["throughput"]["peak_rss_mb"]) for m in manifests),
        },
        "variation_reports": merged_var_reports,
    }
    (out_p / "mc_cache_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _mc_fail_only_columns(is_nominal: bool) -> list[str]:
    cols = ["event", "fold", "channel_id_uni", "gen_weight_pu", "n_ak8", "n_ak8_cand"]
    for k in range(4):
        for suf in ("pt", "switched", "vsc", "m_sd", "m_reg_w2p", "m_reg_gen"):
            cols.append(f"ak8_{k}_{suf}")
    if is_nominal:
        cols.extend(["pu_ratio_up", "pu_ratio_down"])
    return cols


def build_mc_fail_subbands(
    out_dir: str | Path,
    *,
    prod_out: str | Path = DEFAULT_PROD_OUT,
    variations: Sequence[str] = ALL_MC_VARIATIONS,
    task_ids: Sequence[int] | None = None,
    batch_size: int = 200_000,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Stream ONLY fit-jet/weight columns from `prod_out/` to bin 5-subband MC Fail histograms."""
    t_start = time.monotonic()
    out_p = ensure_empty_output_dir(out_dir)
    prod_p = Path(prod_out)
    var_list = _parse_str_list(",".join(variations), ALL_MC_VARIATIONS)
    proxy_params = load_jms_jmr_proxy_params(jms_jmr_json)

    sample_norm_p = prod_p / "sample_norm.json"
    if not sample_norm_p.is_file():
        raise FileNotFoundError(f"Missing MC sample_norm.json: {sample_norm_p}")
    sample_norm = json.loads(sample_norm_p.read_text())
    sample_names = sorted(sample_norm.keys())
    sample_to_id = {s: i for i, s in enumerate(sample_names)}
    proc_ids_by_sample = np.array(
        [MC_GROUP_TO_ID[sample_norm[s]["process_class"]] for s in sample_names],
        dtype=np.int8,
    )
    mc_metas = _load_mc_tasks(prod_p, task_ids)
    n_samples = len(sample_names)
    variation_reports: dict[str, Any] = {}

    for var_name in var_list:
        t_v0 = time.monotonic()
        is_nominal = var_name == "nominal"
        is_proxy_var = var_name in MREG_PROXY_JMS_JMR_VARIATIONS
        read_cols = _mc_fail_only_columns(is_nominal)

        sb_msd_cnt = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
        sb_msd_y = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
        sb_msd_v = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
        sb_mreg_cnt = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
        sb_mreg_y = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
        sb_mreg_v = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
        if is_proxy_var:
            sb_mreg_px_cnt = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
            sb_mreg_px_y = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_mreg_px_v = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
        if is_nominal:
            sb_msd_pu_up = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_msd_pu_dn = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_mreg_pu_up = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
            sb_mreg_pu_dn = np.zeros((n_samples, N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)

        var_tasks_used: list[int] = []
        for m in mc_metas:
            pq_in = m["paths_by_key"].get(var_name)
            if not pq_in:
                if not is_nominal and not bool(m.get("run_jet_variations", False)):
                    continue
                raise FileNotFoundError(f"Missing {var_name} parquet path in meta for {m['tag']}")
            pq_in_p = Path(pq_in)
            if not pq_in_p.is_file():
                raise FileNotFoundError(f"Missing MC parquet file: {pq_in_p}")

            var_tasks_used.append(int(m["task_id"]))
            sample_name = str(m["sample"])
            samp_id = int(sample_to_id[sample_name])
            task_id_i = int(m["task_id"])
            scale_255 = float(sample_norm[sample_name]["weight_255_scale"])

            pf = pq.ParquetFile(pq_in_p)
            row_offset = 0
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                n_b = batch.num_rows
                tbl = pa.Table.from_batches([batch])
                frame = ensure_feature_frame(tbl)
                reg = compute_pool_and_regions(frame)
                pool = reg["pool"]
                ch_all = reg["ch_id"]
                msd_all = reg["fit_m_sd"]
                mreg_all = reg["fit_m_reg_w2p"]

                if is_proxy_var:
                    base_no_mreg = (
                        (~reg["fit_outside_top4"])
                        & (ch_all >= 0)
                        & (ch_all <= 4)
                        & np.isfinite(reg["fit_vsc"])
                        & np.isfinite(msd_all)
                        & (msd_all >= POOL_MASS_MIN_GEV)
                        & (msd_all <= POOL_MASS_MAX_GEV)
                        & np.isfinite(mreg_all)
                    )
                    pool_mreg_proxy = np.zeros(n_b, dtype=bool)
                    mreg_px_bin_all = np.zeros(n_b, dtype=np.int8)
                    if np.any(base_no_mreg):
                        b_idx = np.flatnonzero(base_no_mreg)
                        _, in_px, px_bin = apply_mreg_proxy_jms_jmr(
                            mreg_all[b_idx],
                            var_name,
                            sample_name=sample_name,
                            task_id=task_id_i,
                            row_idx=row_offset + b_idx,
                            event=reg["event"][b_idx],
                            proxy_params=proxy_params,
                        )
                        pool_mreg_proxy[b_idx] = in_px
                        mreg_px_bin_all[b_idx] = px_bin
                    pool_need = pool | pool_mreg_proxy
                else:
                    pool_mreg_proxy = pool
                    pool_need = pool
                    mreg_px_bin_all = None

                if not np.any(pool_need):
                    row_offset += n_b
                    continue
                w_255 = frame["gen_weight_pu"].to_numpy(dtype=np.float64) * scale_255
                if np.any(~np.isfinite(w_255[pool_need])):
                    raise ValueError(f"Non-finite gen_weight_pu in {pq_in_p}")

                m_fail = reg["is_fail_near"] | reg["is_fail_far"]
                if np.any(m_fail):
                    sb_fail = fail_vsc_to_subband(reg["fit_vsc"][m_fail])
                    ch_f = ch_all[m_fail]
                    fl_f = reg["fold"][m_fail]
                    msd_bin_f = mass_to_bin(msd_all[m_fail])
                    mreg_bin_f = mass_to_bin(mreg_all[m_fail])
                    w_f = w_255[m_fail]

                    _accum_hist_4d(sb_msd_cnt[samp_id], sb_msd_y[samp_id], sb_msd_v[samp_id], sb_fail, ch_f, fl_f, msd_bin_f, w_f)
                    _accum_hist_4d(sb_mreg_cnt[samp_id], sb_mreg_y[samp_id], sb_mreg_v[samp_id], sb_fail, ch_f, fl_f, mreg_bin_f, w_f)
                    if is_nominal:
                        pu_up = frame["pu_ratio_up"].to_numpy(dtype=np.float32)[m_fail]
                        pu_dn = frame["pu_ratio_down"].to_numpy(dtype=np.float32)[m_fail]
                        if np.any(~np.isfinite(pu_up)) or np.any(~np.isfinite(pu_dn)):
                            raise ValueError(f"Non-finite pu_ratio_up/down in {pq_in_p}")
                        _accum_hist_4d_yield_only(sb_msd_pu_up[samp_id], sb_fail, ch_f, fl_f, msd_bin_f, w_f * pu_up)
                        _accum_hist_4d_yield_only(sb_msd_pu_dn[samp_id], sb_fail, ch_f, fl_f, msd_bin_f, w_f * pu_dn)
                        _accum_hist_4d_yield_only(sb_mreg_pu_up[samp_id], sb_fail, ch_f, fl_f, mreg_bin_f, w_f * pu_up)
                        _accum_hist_4d_yield_only(sb_mreg_pu_dn[samp_id], sb_fail, ch_f, fl_f, mreg_bin_f, w_f * pu_dn)

                if is_proxy_var:
                    assert mreg_px_bin_all is not None
                    m_fail_px = pool_mreg_proxy & (reg["fit_vsc"] < PASS_VSC_MIN)
                    if np.any(m_fail_px):
                        sb_fail_px = fail_vsc_to_subband(reg["fit_vsc"][m_fail_px])
                        _accum_hist_4d(
                            sb_mreg_px_cnt[samp_id], sb_mreg_px_y[samp_id], sb_mreg_px_v[samp_id],
                            sb_fail_px, ch_all[m_fail_px], reg["fold"][m_fail_px], mreg_px_bin_all[m_fail_px], w_255[m_fail_px],
                        )
                row_offset += n_b

        npz_out = out_p / f"mc_fail_subbands_{var_name}.npz"
        npz_kw: dict[str, Any] = {
            "sample_names": np.array(sample_names),
            "proc_ids_by_sample": proc_ids_by_sample,
            "fail_subband_edges": np.array(FAIL_SUBBAND_EDGES, dtype=np.float64),
            "fail_subbands_msd_counts": sb_msd_cnt,
            "fail_subbands_msd_yield_w": sb_msd_y,
            "fail_subbands_msd_var_w2": sb_msd_v,
            "fail_subbands_mreg_counts": sb_mreg_cnt,
            "fail_subbands_mreg_yield_w": sb_mreg_y,
            "fail_subbands_mreg_var_w2": sb_mreg_v,
        }
        if is_proxy_var:
            npz_kw.update(
                {
                    "fail_subbands_mreg_proxy_counts": sb_mreg_px_cnt,
                    "fail_subbands_mreg_proxy_yield_w": sb_mreg_px_y,
                    "fail_subbands_mreg_proxy_var_w2": sb_mreg_px_v,
                }
            )
        if is_nominal:
            npz_kw.update(
                {
                    "fail_subbands_msd_yield_pu_up": sb_msd_pu_up,
                    "fail_subbands_msd_yield_pu_down": sb_msd_pu_dn,
                    "fail_subbands_mreg_yield_pu_up": sb_mreg_pu_up,
                    "fail_subbands_mreg_yield_pu_down": sb_mreg_pu_dn,
                }
            )
        np.savez(npz_out, **npz_kw)
        dt_v = time.monotonic() - t_v0
        variation_reports[var_name] = {
            "fail_hists_npz": str(npz_out),
            "fail_hists_bytes": int(npz_out.stat().st_size),
            "n_tasks_used": len(var_tasks_used),
            "task_ids_used": var_tasks_used,
            "elapsed_s": round(dt_v, 3),
        }
        print(f"[MC Fail subbands | {var_name}] tasks={len(var_tasks_used)} elapsed={dt_v:.2f}s", flush=True)

    manifest = {
        "cache_type": "mc_fail_subbands",
        "prod_out": str(prod_p),
        "processed_task_ids": [int(m["task_id"]) for m in mc_metas],
        "variations": var_list,
        "fail_subband_edges": list(FAIL_SUBBAND_EDGES),
        "mreg_proxy_fail_subbands_buffered": True,
        "mreg_jms_jmr_proxy_params": proxy_params,
        "sample_names": sample_names,
        "proc_ids_by_sample": proc_ids_by_sample.tolist(),
        "total_elapsed_s": round(time.monotonic() - t_start, 3),
        "variation_reports": variation_reports,
    }
    (out_p / "mc_fail_subbands_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def attach_mc_fail_subbands(
    base_mc_cache_dir: str | Path,
    fail_subband_shard_dirs: Sequence[str | Path],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Attach 5-subband Fail histograms onto an existing MC Pass score cache without re-scoring Pass."""
    base_p = Path(base_mc_cache_dir)
    base_mf_p = base_p / "mc_cache_manifest.json"
    if not base_mf_p.is_file():
        raise FileNotFoundError(f"Missing base mc_cache_manifest.json: {base_mf_p}")
    base_mf = json.loads(base_mf_p.read_text())
    if not fail_subband_shard_dirs:
        raise ValueError("fail_subband_shard_dirs must be non-empty")

    sh_mfs: list[dict[str, Any]] = []
    for sd in fail_subband_shard_dirs:
        mp = Path(sd) / "mc_fail_subbands_manifest.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing mc_fail_subbands_manifest.json in {sd}")
        sh_mfs.append(json.loads(mp.read_text()))

    for sd, sm in zip(fail_subband_shard_dirs, sh_mfs):
        if Path(sm["prod_out"]).resolve() != Path(base_mf["prod_out"]).resolve():
            raise ValueError(f"prod_out mismatch in {sd}: {sm['prod_out']!r} != {base_mf['prod_out']!r}")
        for k in ("variations", "sample_names", "proc_ids_by_sample"):
            if sm.get(k) != base_mf.get(k):
                raise ValueError(f"Metadata mismatch '{k}' in {sd}")
        if sm.get("fail_subband_edges") != list(FAIL_SUBBAND_EDGES):
            raise ValueError(f"fail_subband_edges mismatch in {sd}: {sm.get('fail_subband_edges')!r}")

    seen: set[int] = set()
    for sd, sm in zip(fail_subband_shard_dirs, sh_mfs):
        tids = set(int(t) for t in sm["processed_task_ids"])
        overlap = seen & tids
        if overlap:
            raise ValueError(f"Duplicate task_ids {sorted(overlap)} across fail subband shards ({sd})")
        seen.update(tids)
    base_tasks = sorted(int(t) for t in base_mf["processed_task_ids"])
    if sorted(seen) != base_tasks:
        raise RuntimeError(
            f"Fail subband task coverage != base cache: len={len(seen)} vs {len(base_tasks)}"
        )

    out_p = ensure_empty_output_dir(out_dir)
    out_mf = json.loads(json.dumps(base_mf))
    out_mf["fail_subband_edges"] = list(FAIL_SUBBAND_EDGES)
    out_mf["default_fail_near_min_vsc"] = FAIL_NEAR_VSC_MIN
    out_mf["attached_fail_subbands_from"] = str(base_p)
    out_mf["fail_subband_shards"] = [str(Path(sd)) for sd in fail_subband_shard_dirs]
    out_mf["mreg_proxy_fail_subbands_buffered"] = all(
        bool(sm.get("mreg_proxy_fail_subbands_buffered", False)) for sm in sh_mfs
    )
    if "mreg_jms_jmr_proxy_params" not in out_mf and sh_mfs[0].get("mreg_jms_jmr_proxy_params") is not None:
        out_mf["mreg_jms_jmr_proxy_params"] = sh_mfs[0]["mreg_jms_jmr_proxy_params"]

    for var_name in base_mf["variations"]:
        npz_sum: dict[str, np.ndarray] = {}
        ref_static: dict[str, np.ndarray] = {}
        for sm in sh_mfs:
            sh_npz = Path(sm["variation_reports"][var_name]["fail_hists_npz"])
            with np.load(sh_npz, allow_pickle=False) as zp:
                for k in zp.files:
                    if k in ("sample_names", "proc_ids_by_sample", "fail_subband_edges"):
                        if k not in ref_static:
                            ref_static[k] = zp[k]
                    elif k not in npz_sum:
                        npz_sum[k] = zp[k].copy()
                    else:
                        npz_sum[k] += zp[k]

        sb_msd_c = npz_sum["fail_subbands_msd_counts"]
        sb_msd_y = npz_sum["fail_subbands_msd_yield_w"]
        sb_msd_v = npz_sum["fail_subbands_msd_var_w2"]
        sb_mreg_c = npz_sum["fail_subbands_mreg_counts"]
        sb_mreg_y = npz_sum["fail_subbands_mreg_yield_w"]
        sb_mreg_v = npz_sum["fail_subbands_mreg_var_w2"]

        derived: dict[str, np.ndarray] = {
            "fail_near_msd_counts": sb_msd_c[:, 1:].sum(axis=1),
            "fail_near_msd_yield_w": sb_msd_y[:, 1:].sum(axis=1),
            "fail_near_msd_var_w2": sb_msd_v[:, 1:].sum(axis=1),
            "fail_near_mreg_counts": sb_mreg_c[:, 1:].sum(axis=1),
            "fail_near_mreg_yield_w": sb_mreg_y[:, 1:].sum(axis=1),
            "fail_near_mreg_var_w2": sb_mreg_v[:, 1:].sum(axis=1),
            "fail_far_msd_counts": sb_msd_c[:, 0],
            "fail_far_msd_yield_w": sb_msd_y[:, 0],
            "fail_far_msd_var_w2": sb_msd_v[:, 0],
            "fail_far_mreg_counts": sb_mreg_c[:, 0],
            "fail_far_mreg_yield_w": sb_mreg_y[:, 0],
            "fail_far_mreg_var_w2": sb_mreg_v[:, 0],
        }
        if var_name == "nominal":
            for mkey in ("msd", "mreg"):
                for pkey in ("yield_pu_up", "yield_pu_down"):
                    arr = npz_sum[f"fail_subbands_{mkey}_{pkey}"]
                    derived[f"fail_near_{mkey}_{pkey}"] = arr[:, 1:].sum(axis=1)
                    derived[f"fail_far_{mkey}_{pkey}"] = arr[:, 0]

        derived_proxy: dict[str, np.ndarray] = {}
        if "fail_subbands_mreg_proxy_counts" in npz_sum:
            sb_px_c = npz_sum["fail_subbands_mreg_proxy_counts"]
            sb_px_y = npz_sum["fail_subbands_mreg_proxy_yield_w"]
            sb_px_v = npz_sum["fail_subbands_mreg_proxy_var_w2"]
            derived_proxy = {
                "fail_near_mreg_proxy_counts": sb_px_c[:, 1:].sum(axis=1),
                "fail_near_mreg_proxy_yield_w": sb_px_y[:, 1:].sum(axis=1),
                "fail_near_mreg_proxy_var_w2": sb_px_v[:, 1:].sum(axis=1),
                "fail_far_mreg_proxy_counts": sb_px_c[:, 0],
                "fail_far_mreg_proxy_yield_w": sb_px_y[:, 0],
                "fail_far_mreg_proxy_var_w2": sb_px_v[:, 0],
            }

        # Assert exact agreement with base_mc_cache_dir fail histograms
        base_npz = Path(base_mf["fail_hists_by_var"][var_name])
        with np.load(base_npz, allow_pickle=False) as zb:
            for k, arr in derived.items():
                if k not in zb.files:
                    raise KeyError(f"Missing {k} in base fail hists {base_npz}")
                if arr.dtype == np.int64:
                    if not np.array_equal(arr, zb[k]):
                        raise AssertionError(
                            f"Subband count mismatch vs base {base_npz} on {var_name}/{k}: "
                            f"{int(arr.sum())} vs {int(zb[k].sum())}"
                        )
                else:
                    if not np.allclose(arr, zb[k], rtol=1e-12, atol=1e-12):
                        raise AssertionError(f"Subband yield/var mismatch vs base {base_npz} on {var_name}/{k}")

        out_npz = out_p / f"mc_fail_hists_{var_name}.npz"
        np.savez(out_npz, **ref_static, **npz_sum, **derived, **derived_proxy)
        out_mf["fail_hists_by_var"][var_name] = str(out_npz)
        out_mf["variation_reports"][var_name]["fail_hists_npz"] = str(out_npz)
        out_mf["variation_reports"][var_name]["fail_hists_bytes"] = int(out_npz.stat().st_size)

    (out_p / "mc_cache_manifest.json").write_text(json.dumps(out_mf, indent=2))
    print(f"[Attach MC fail subbands] verified & wrote {len(base_mf['variations'])} vars -> {out_p}", flush=True)
    return out_mf


@dataclass
class CompleteDataTask:
    task_id: int
    tag: str
    meta_path: Path
    parquet_path: Path
    meta: dict[str, Any]


@dataclass
class DataTasksManifest:
    path: Path
    manifest_sha256: str
    sorted_lfns_sha256: str
    n_tasks: int
    expected_by_id: dict[int, dict[str, Any]]
    expected_ids: list[int]


def _load_data_tasks_manifest(tasks_json: str | Path) -> DataTasksManifest:
    """Load and self-verify a skim Data task manifest JSON (required, no default path)."""
    if tasks_json is None or str(tasks_json).strip() == "":
        raise ValueError("tasks_json is required and cannot be empty")
    tp = Path(tasks_json)
    if not tp.is_file():
        raise FileNotFoundError(f"Data tasks manifest JSON not found: {tp}")
    raw_bytes = tp.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to parse Data tasks manifest JSON {tp}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("tasks"), list) or not payload["tasks"]:
        raise ValueError(f"Data tasks manifest {tp} must be a JSON object with a non-empty 'tasks' list")

    raw_tasks = payload["tasks"]
    data_tasks = [t for t in raw_tasks if isinstance(t, dict) and t.get("kind") == "data"]
    if not data_tasks:
        raise ValueError(f"Data tasks manifest {tp} contains no tasks with kind == 'data'")

    expected_by_id: dict[int, dict[str, Any]] = {}
    all_lfns: list[str] = []
    for idx, entry in enumerate(data_tasks):
        raw_tid = entry.get("task_id")
        if isinstance(raw_tid, bool) or not isinstance(raw_tid, int):
            raise ValueError(f"Manifest {tp} data entry #{idx} has invalid task_id={raw_tid!r}")
        tid = int(raw_tid)
        if tid in expected_by_id:
            raise ValueError(f"Manifest {tp} has duplicate data task_id={tid}")
        sample = entry.get("sample")
        if not isinstance(sample, str) or not sample:
            raise ValueError(f"Manifest {tp} task_id={tid} missing valid 'sample'")
        n_files_task = entry.get("n_files_task")
        if isinstance(n_files_task, bool) or not isinstance(n_files_task, int) or n_files_task <= 0:
            raise ValueError(f"Manifest {tp} task_id={tid} has invalid n_files_task={n_files_task!r}")
        files = entry.get("files")
        if not isinstance(files, list) or len(files) != int(n_files_task) or not all(isinstance(f, str) and f for f in files):
            raise ValueError(
                f"Manifest {tp} task_id={tid} 'files' length/entries disagree with n_files_task={n_files_task}"
            )
        expected_by_id[tid] = entry
        all_lfns.extend(files)

    expected_sorted_sha = payload.get("sorted_lfns_sha256")
    if not isinstance(expected_sorted_sha, str) or not expected_sorted_sha:
        raise ValueError(f"Manifest {tp} missing required 'sorted_lfns_sha256'")
    actual_sorted_sha = hashlib.sha256("\n".join(sorted(all_lfns)).encode("utf-8")).hexdigest()
    if actual_sorted_sha != expected_sorted_sha:
        raise ValueError(
            f"Manifest {tp} self-check failed: computed sorted_lfns_sha256={actual_sorted_sha} "
            f"!= recorded {expected_sorted_sha}"
        )
    if "n_tasks" in payload and len(data_tasks) == len(raw_tasks):
        if int(payload["n_tasks"]) != len(data_tasks):
            raise ValueError(
                f"Manifest {tp} n_tasks={payload['n_tasks']} != len(data_tasks)={len(data_tasks)}"
            )

    return DataTasksManifest(
        path=tp.resolve(),
        manifest_sha256=manifest_sha256,
        sorted_lfns_sha256=expected_sorted_sha,
        n_tasks=len(data_tasks),
        expected_by_id=expected_by_id,
        expected_ids=sorted(expected_by_id),
    )


def discover_complete_data_tasks(
    data_dir: str | Path,
    active_fit_var: str,
    tasks_json: str | Path,
) -> list[CompleteDataTask]:
    """Strictly validate every expected Data task against `tasks_json` and enforce blinding locks."""
    validate_data_fit_var(active_fit_var)
    manifest = _load_data_tasks_manifest(tasks_json)
    d_p = Path(data_dir)
    meta_dir = d_p / "meta"
    if not meta_dir.is_dir():
        raise FileNotFoundError(f"Data meta directory not found: {meta_dir}")

    errors: list[str] = []
    lock_errors: list[str] = []
    meta_by_tid: dict[int, list[tuple[Path, dict[str, Any]]]] = {}

    for mp in sorted(meta_dir.glob("task_*.json")):
        if not mp.name.startswith("."):
            try:
                js = json.loads(mp.read_text())
            except Exception as exc:
                errors.append(f"{mp.name}: Failed to read/parse Data task meta JSON {mp}: {exc}")
                js = None
            if js is not None:
                if not isinstance(js, dict):
                    errors.append(f"{mp.name}: Expected JSON object in {mp}, got {type(js).__name__}")
                else:
                    raw_tid = js.get("task_id")
                    if isinstance(raw_tid, bool) or not isinstance(raw_tid, int):
                        errors.append(f"{mp.name}: Missing or invalid integer task_id={raw_tid!r} in {mp}")
                    else:
                        meta_by_tid.setdefault(int(raw_tid), []).append((mp, js))

    for tid, entries in sorted(meta_by_tid.items()):
        if len(entries) > 1:
            names = [str(p.name) for p, _ in entries]
            errors.append(f"task {tid}: duplicate meta JSON files on disk: {names}")
        if tid not in manifest.expected_by_id:
            names = [str(p.name) for p, _ in entries]
            errors.append(
                f"task {tid} ({names[0]}): unexpected extra task on disk (absent from manifest {manifest.path.name})"
            )

    tasks: list[CompleteDataTask] = []
    all_product_lfns: list[str] = []
    expected_pq_paths: set[Path] = set()

    for tid in manifest.expected_ids:
        exp = manifest.expected_by_id[tid]
        if tid not in meta_by_tid:
            errors.append(f"task {tid} (sample={exp['sample']}): missing meta JSON in {meta_dir}")
        else:
            mp, js = meta_by_tid[tid][0]
            tag = str(js.get("tag") or mp.stem)
            task_ok = len(meta_by_tid[tid]) == 1
            task_lock_ok = True

            # Ownership checks against manifest entry
            meta_sample = js.get("sample")
            if meta_sample != exp["sample"]:
                errors.append(
                    f"task {tid} ({tag}): sample={meta_sample!r} != manifest sample={exp['sample']!r}"
                )
                task_ok = False

            raw_n_req = js.get("n_files_requested")
            if isinstance(raw_n_req, bool) or not isinstance(raw_n_req, int):
                errors.append(
                    f"task {tid} ({tag}): invalid n_files_requested={raw_n_req!r} "
                    f"(expected {exp['n_files_task']})"
                )
                n_req = -1
                task_ok = False
            else:
                n_req = int(raw_n_req)
                if n_req != int(exp["n_files_task"]):
                    errors.append(
                        f"task {tid} ({tag}): n_files_requested={n_req} != manifest n_files_task={exp['n_files_task']}"
                    )
                    task_ok = False

            files_prov = js.get("files_provenance")
            if not isinstance(files_prov, list):
                errors.append(f"task {tid} ({tag}): missing or invalid 'files_provenance' list in {mp}")
                task_ok = False
            else:
                prov_lfns = [
                    str(item["lfn"])
                    for item in files_prov
                    if isinstance(item, dict) and isinstance(item.get("lfn"), str)
                ]
                if len(prov_lfns) != len(files_prov):
                    errors.append(
                        f"task {tid} ({tag}): malformed files_provenance entries lacking string 'lfn' in {mp}"
                    )
                    task_ok = False
                elif prov_lfns != list(exp["files"]):
                    errors.append(
                        f"task {tid} ({tag}): files_provenance LFNs do not match manifest "
                        f"(got {len(prov_lfns)}, expected {len(exp['files'])})"
                    )
                    task_ok = False
                all_product_lfns.extend(prov_lfns)

            # Completeness checks (strict; zero silent skipping)
            n_failed = int(js.get("n_files_failed", -1))
            if n_failed != 0:
                errors.append(f"task {tid} ({tag}): n_files_failed={n_failed} != 0")
                task_ok = False

            n_ok = int(js.get("n_files_ok", -1))
            if n_ok <= 0 or n_req <= 0 or n_ok != n_req:
                errors.append(
                    f"task {tid} ({tag}): n_files_ok={n_ok} != n_files_requested={raw_n_req!r} (must be > 0)"
                )
                task_ok = False

            # Blinding lock on meta JSON
            meta_bvar = js.get("blinded_variable")
            if meta_bvar != active_fit_var:
                lock_errors.append(
                    f"task {tid} ({tag}): DATA BLINDING LOCK MISMATCH in {mp}: "
                    f"meta blinded_variable={meta_bvar!r} != active fit_var={active_fit_var!r}"
                )
                task_lock_ok = False

            # Nominal Parquet existence, row count, and Arrow locks (metadata only)
            paths_by_key = js.get("paths_by_key")
            nom_str = paths_by_key.get("nominal") if isinstance(paths_by_key, dict) else None
            pq_p: Path | None = None
            if not nom_str or not isinstance(nom_str, str):
                errors.append(f"task {tid} ({tag}): missing paths_by_key.nominal in {mp}")
                task_ok = False
            else:
                pq_p = Path(nom_str)
                if not pq_p.is_file() or pq_p.name.startswith("."):
                    errors.append(f"task {tid} ({tag}): nominal parquet missing or not a file: {pq_p}")
                    task_ok = False
                else:
                    expected_pq_paths.add(pq_p.resolve())
                    rows_by_key = js.get("rows_by_key")
                    expected_rows = (
                        int(rows_by_key.get("nominal", -1)) if isinstance(rows_by_key, dict) else -1
                    )
                    try:
                        pq_rows = int(pq.ParquetFile(pq_p).metadata.num_rows)
                    except Exception as exc:
                        errors.append(f"task {tid} ({tag}): failed to read parquet metadata {pq_p}: {exc}")
                        pq_rows = -1
                        task_ok = False
                    if expected_rows < 0 or (pq_rows >= 0 and pq_rows != expected_rows):
                        errors.append(
                            f"task {tid} ({tag}): nominal parquet row count {pq_rows} != "
                            f"rows_by_key.nominal={expected_rows} ({pq_p})"
                        )
                        task_ok = False

                    try:
                        pq_bvar = read_arrow_blinded_variable(pq_p)
                        if pq_bvar != active_fit_var:
                            lock_errors.append(
                                f"task {tid} ({tag}): DATA BLINDING LOCK MISMATCH in {pq_p}: "
                                f"Arrow blinded_variable={pq_bvar!r} != active fit_var={active_fit_var!r}"
                            )
                            task_lock_ok = False
                    except ValueError as exc:
                        lock_errors.append(f"task {tid} ({tag}): {exc}")
                        task_lock_ok = False

                    try:
                        rfilt = read_arrow_data_row_filter(pq_p)
                        if rfilt != "stage34_pool":
                            lock_errors.append(
                                f"task {tid} ({tag}): unexpected data_row_filter={rfilt!r} in {pq_p}; "
                                "expected 'stage34_pool'"
                            )
                            task_lock_ok = False
                    except ValueError as exc:
                        lock_errors.append(f"task {tid} ({tag}): {exc}")
                        task_lock_ok = False

            if task_ok and task_lock_ok and pq_p is not None:
                tasks.append(
                    CompleteDataTask(
                        task_id=tid,
                        tag=tag,
                        meta_path=mp,
                        parquet_path=pq_p,
                        meta=js,
                    )
                )

    prod_sha256 = hashlib.sha256("\n".join(sorted(all_product_lfns)).encode("utf-8")).hexdigest()
    if prod_sha256 != manifest.sorted_lfns_sha256:
        errors.append(
            f"product sorted_lfns_sha256={prod_sha256} != manifest sorted_lfns_sha256={manifest.sorted_lfns_sha256}"
        )

    pq_dir = d_p / "parquet"
    if pq_dir.is_dir():
        for p in sorted(pq_dir.glob("*.parquet")):
            if not p.name.startswith(".") and p.resolve() not in expected_pq_paths:
                errors.append(
                    f"unexpected extra parquet on disk (not referenced by expected manifest tasks): {p.name}"
                )

    all_errs = lock_errors + errors
    if all_errs:
        summary_msg = (
            f"Data product validation failed for {d_p} against {manifest.path} "
            f"({len(all_errs)} error(s)):\n  - " + "\n  - ".join(all_errs)
        )
        if lock_errors and not errors:
            raise ValueError(summary_msg)
        raise RuntimeError(summary_msg)

    tasks.sort(key=lambda t: t.task_id)
    return tasks


def _data_pass_sb_columns() -> list[str]:
    base_cols = required_input_columns("blend")
    extra = [
        "is_mc",
        "event",
        "run",
        "luminosityBlock",
        "fold",
        "fit_ak8_slot",
        "fit_pt",
        "fit_vsc",
        "fit_m_sd",
        "fit_m_reg_w2p",
        "fit_m_reg_gen",
    ]
    return list(dict.fromkeys(base_cols + extra))


def build_data_prepass(
    data_dir: str | Path,
    fit_var: str,
    out_dir: str | Path,
    tasks_json: str | Path,
    *,
    task_ids: Sequence[int] | None = None,
    lumi_json: str | Path | None = None,
    batch_size: int = 200_000,
) -> dict[str, Any]:
    """Stream validated Data tasks (vvv_py), enforce blinding, bin Fail, write slim Pass_sb."""
    t_start = time.monotonic()
    active_var = validate_data_fit_var(fit_var)

    if str(_SKIM_DIR) not in sys.path:
        sys.path.insert(0, str(_SKIM_DIR))
    from data_products_v2 import assert_data_product_blinded  # noqa: E402

    tasks_manifest = _load_data_tasks_manifest(tasks_json)
    tasks = discover_complete_data_tasks(data_dir, active_var, tasks_json)
    if task_ids is not None:
        want_list = [int(t) for t in task_ids]
        if not want_list:
            raise ValueError("task_ids cannot be empty when specified")
        want = set(want_list)
        unknown = sorted(want - set(tasks_manifest.expected_ids))
        if unknown:
            raise ValueError(f"Requested task_ids not in manifest {tasks_manifest.path}: {unknown}")
        tasks = [t for t in tasks if t.task_id in want]
    out_p = ensure_empty_output_dir(out_dir)

    read_cols = _data_pass_sb_columns()
    sample_schema = pq.read_schema(tasks[0].parquet_path)
    out_fields = [sample_schema.field(c) for c in read_cols] + [
        pa.field("m_active_bin", pa.int8()),
        pa.field("task_id", pa.int16()),
    ]
    out_meta = {
        b"blinded_variable": active_var.encode("utf-8"),
        b"data_row_filter": b"stage34_pool",
        b"stage34_cache_type": b"data_pass_sb_features",
    }
    out_schema = pa.schema(out_fields, metadata=out_meta)
    pass_sb_pq = out_p / f"data_pass_sb_{active_var}.parquet"

    sb_cnt = np.zeros((N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
    sb_y = np.zeros((N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
    sb_v = np.zeros((N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
    psb_cnt = np.zeros((5, 5, N_MASS_BINS), dtype=np.int64)

    task_records: list[dict[str, Any]] = []
    tot_written = 0
    tot_out_top4 = 0
    tot_out_pool_in4 = 0
    tot_pass_sb = 0
    tot_fail_near = 0
    tot_fail_far = 0

    with pq.ParquetWriter(pass_sb_pq, out_schema, compression="zstd") as writer:
        for tk in tasks:
            t_pass_sb = 0
            t_fail_near = 0
            t_fail_far = 0
            t_out_top4 = 0
            t_out_pool_in4 = 0
            t_rows = 0

            pf = pq.ParquetFile(tk.parquet_path)
            for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                bdf = batch.to_pandas()
                n_b = len(bdf)
                t_rows += n_b
                assert_data_product_blinded(bdf, active_var, context=tk.tag, check_derived=True)

                reg = compute_pool_and_regions(bdf)
                outside = reg["fit_outside_top4"]
                pool = reg["pool"]
                m_pass = reg["is_pass"]
                m_fn = reg["is_fail_near"]
                m_ff = reg["is_fail_far"]

                # Active-variable Pass window must have 0 events
                m_act = reg["fit_m_sd"] if active_var == "m_sd" else reg["fit_m_reg_w2p"]
                in_win = (m_act >= BLIND_MASS_MIN_GEV) & (m_act <= BLIND_MASS_MAX_GEV)
                if np.any(m_pass & in_win):
                    raise AssertionError(
                        f"BLINDING VIOLATION in {tk.tag}: {int(np.sum(m_pass & in_win))} Pass events in active window"
                    )

                ch_all = reg["ch_id"]
                fold_all = reg["fold"]
                m_act_bin = mass_to_bin(np.where(pool, m_act, POOL_MASS_MIN_GEV))

                t_out_top4 += int(np.sum(outside))
                t_out_pool_in4 += int(np.sum((~outside) & (~pool)))

                if np.any(m_fn):
                    t_fail_near += int(np.sum(m_fn))
                if np.any(m_ff):
                    t_fail_far += int(np.sum(m_ff))
                m_fail = m_fn | m_ff
                if np.any(m_fail):
                    sb_fail = fail_vsc_to_subband(reg["fit_vsc"][m_fail])
                    _accum_hist_4d(sb_cnt, sb_y, sb_v, sb_fail, ch_all[m_fail], fold_all[m_fail], m_act_bin[m_fail], None)
                if np.any(m_pass):
                    n_psb = int(np.sum(m_pass))
                    _accum_hist_3d(
                        psb_cnt,
                        np.zeros((5, 5, N_MASS_BINS), dtype=np.float64),
                        np.zeros((5, 5, N_MASS_BINS), dtype=np.float64),
                        ch_all[m_pass],
                        fold_all[m_pass],
                        m_act_bin[m_pass],
                        None,
                    )
                    t_pass_sb += n_psb

                    # Filter slim Pass_sb batch using derived fit_* values
                    idx_p = np.flatnonzero(m_pass)
                    tbl_p = pa.Table.from_batches([batch]).take(pa.array(idx_p, type=pa.int32()))
                    col_map = {name: tbl_p[name] for name in read_cols}
                    col_map["fit_vsc"] = pa.array(reg["fit_vsc"][idx_p], type=pa.float32())
                    col_map["fit_m_sd"] = pa.array(reg["fit_m_sd"][idx_p], type=pa.float32())
                    col_map["fit_m_reg_w2p"] = pa.array(reg["fit_m_reg_w2p"][idx_p], type=pa.float32())
                    col_map["m_active_bin"] = pa.array(m_act_bin[idx_p], type=pa.int8())
                    col_map["task_id"] = pa.array(np.full(n_psb, tk.task_id, dtype=np.int16), type=pa.int16())
                    writer.write_table(pa.table(col_map, schema=out_schema))

            expected_written = int(tk.meta["n_events_written_nom"])
            accounted = t_out_top4 + t_out_pool_in4 + t_pass_sb + t_fail_near + t_fail_far
            if t_rows != expected_written or accounted != expected_written:
                raise AssertionError(
                    f"Row accounting mismatch in {tk.tag}: meta_written={expected_written}, "
                    f"streamed={t_rows}, accounted={accounted}"
                )

            tot_written += t_rows
            tot_out_top4 += t_out_top4
            tot_out_pool_in4 += t_out_pool_in4
            tot_pass_sb += t_pass_sb
            tot_fail_near += t_fail_near
            tot_fail_far += t_fail_far
            task_records.append(
                {
                    "task_id": tk.task_id,
                    "tag": tk.tag,
                    "n_events_written_nom": expected_written,
                    "n_fit_outside_top4": t_out_top4,
                    "n_outside_pool_in_top4": t_out_pool_in4,
                    "n_pass_sb": t_pass_sb,
                    "n_pass_win": 0,
                    "n_fail_near": t_fail_near,
                    "n_fail_far": t_fail_far,
                }
            )

    if np.any(psb_cnt[:, :, 3:13] != 0):
        raise AssertionError("Pass_sb histogram has non-zero entries in blinded mass window bins 3..12!")

    fn_cnt = sb_cnt[1:].sum(axis=0)
    fn_y = sb_y[1:].sum(axis=0)
    fn_v = sb_v[1:].sum(axis=0)
    ff_cnt = sb_cnt[0]
    ff_y = sb_y[0]
    ff_v = sb_v[0]

    npz_kw: dict[str, Any] = {
        "fail_subband_edges": np.array(FAIL_SUBBAND_EDGES, dtype=np.float64),
        "fail_subbands_counts": sb_cnt,
        "fail_subbands_yield_raw": sb_y,
        "fail_subbands_var_raw": sb_v,
        "fail_near_counts": fn_cnt,
        "fail_far_counts": ff_cnt,
        "pass_sb_counts": psb_cnt,
        "fail_near_yield_raw": fn_y,
        "fail_near_var_raw": fn_v,
        "fail_far_yield_raw": ff_y,
        "fail_far_var_raw": ff_v,
    }
    lumi_meta: dict[str, Any] | None = None
    if lumi_json is not None:
        lp = Path(lumi_json)
        ljs = json.loads(lp.read_text())
        lumi_fb = float(ljs["hlt_jetht_recorded_fb"])
        if lumi_fb <= 0.0:
            raise ValueError(f"Invalid hlt_jetht_recorded_fb={lumi_fb} in {lp}")
        scale_255 = TARGET_LUMI_FB / lumi_fb
        npz_kw.update(
            {
                "data_lumi_fb": np.array(lumi_fb, dtype=np.float64),
                "data_scale_255": np.array(scale_255, dtype=np.float64),
                "fail_subbands_yield_255": sb_y * scale_255,
                "fail_subbands_var_projected_run3": sb_y * scale_255,
                "fail_subbands_var_scaled_current": sb_y * (scale_255 ** 2),
                "fail_near_yield_255": fn_y * scale_255,
                "fail_near_var_projected_run3": fn_y * scale_255,
                "fail_near_var_scaled_current": fn_y * (scale_255 ** 2),
                "fail_far_yield_255": ff_y * scale_255,
                "fail_far_var_projected_run3": ff_y * scale_255,
                "fail_far_var_scaled_current": ff_y * (scale_255 ** 2),
            }
        )
        lumi_meta = {"lumi_json": str(lp), "data_lumi_fb": lumi_fb, "data_scale_255": scale_255}

    hists_npz = out_p / f"data_fail_hists_{active_var}.npz"
    np.savez(hists_npz, **npz_kw)

    elapsed_s = time.monotonic() - t_start
    resolved_data_dir = str(Path(data_dir).resolve())
    processed_ids = [t.task_id for t in tasks]
    manifest = {
        "cache_type": "data_prepass",
        "blinded_variable": active_var,
        "data_dir": resolved_data_dir,
        "tasks_manifest": {
            "path": str(tasks_manifest.path),
            "sha256": tasks_manifest.manifest_sha256,
            "sorted_lfns_sha256": tasks_manifest.sorted_lfns_sha256,
            "n_tasks": tasks_manifest.n_tasks,
            "product_dir": resolved_data_dir,
        },
        "expected_total_tasks": tasks_manifest.n_tasks,
        "n_tasks_processed": len(tasks),
        "processed_task_ids": processed_ids,
        "is_complete_all_tasks": processed_ids == tasks_manifest.expected_ids,
        "fail_subband_edges": list(FAIL_SUBBAND_EDGES),
        "default_fail_near_min_vsc": FAIL_NEAR_VSC_MIN,
        "pass_sb_parquets": [str(pass_sb_pq)],
        "pass_sb_bytes": int(pass_sb_pq.stat().st_size),
        "fail_hists_npz": str(hists_npz),
        "fail_hists_bytes": int(hists_npz.stat().st_size),
        "lumi_scaling": lumi_meta,
        "totals": {
            "n_events_written_nom": tot_written,
            "n_fit_outside_top4": tot_out_top4,
            "n_outside_pool_in_top4": tot_out_pool_in4,
            "n_pass_sb": tot_pass_sb,
            "n_pass_win": 0,
            "n_fail_near": tot_fail_near,
            "n_fail_far": tot_fail_far,
        },
        "throughput": {
            "elapsed_s": round(elapsed_s, 4),
            "written_rows_per_s": round(tot_written / max(elapsed_s, 1e-6), 2),
            "peak_rss_mb": _peak_rss_mb(),
        },
        "tasks": task_records,
    }
    (out_p / "data_prepass_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"[Data prepass {active_var}] tasks={len(tasks)}, written={tot_written:,}, "
        f"Pass_sb={tot_pass_sb:,}, Fail_near={tot_fail_near:,}, Fail_far={tot_fail_far:,}, "
        f"elapsed={elapsed_s:.2f}s ({manifest['throughput']['written_rows_per_s']:.0f} rows/s)",
        flush=True,
    )
    return manifest


def merge_data_prepass_shards(
    shard_dirs: Sequence[str | Path],
    fit_var: str,
    out_dir: str | Path,
    tasks_json: str | Path,
    *,
    lumi_json: str | Path | None = None,
) -> dict[str, Any]:
    """Merge disjoint Data pre-pass shard outputs and require exact full manifest coverage."""
    active_var = validate_data_fit_var(fit_var)
    tasks_manifest = _load_data_tasks_manifest(tasks_json)
    out_p = ensure_empty_output_dir(out_dir)
    if not shard_dirs:
        raise ValueError("shard_dirs must be non-empty")

    seen_tasks: set[int] = set()
    all_task_records: list[dict[str, Any]] = []
    pass_sb_files: list[str] = []
    data_dirs_seen: set[str] = set()

    sb_cnt = np.zeros((N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.int64)
    psb_cnt = np.zeros((5, 5, N_MASS_BINS), dtype=np.int64)
    sb_y = np.zeros((N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
    sb_v = np.zeros((N_FAIL_SUBBANDS, 5, 5, N_MASS_BINS), dtype=np.float64)
    fn_cnt = np.zeros((5, 5, N_MASS_BINS), dtype=np.int64)
    ff_cnt = np.zeros((5, 5, N_MASS_BINS), dtype=np.int64)
    fn_y = np.zeros((5, 5, N_MASS_BINS), dtype=np.float64)
    fn_v = np.zeros((5, 5, N_MASS_BINS), dtype=np.float64)
    ff_y = np.zeros((5, 5, N_MASS_BINS), dtype=np.float64)
    ff_v = np.zeros((5, 5, N_MASS_BINS), dtype=np.float64)
    n_shards_with_subbands = 0

    for sd in shard_dirs:
        sp = Path(sd)
        mf = sp / "data_prepass_manifest.json"
        if not mf.is_file():
            raise FileNotFoundError(f"Missing data_prepass_manifest.json in shard {sp}")
        sm = json.loads(mf.read_text())
        if sm.get("blinded_variable") != active_var:
            raise ValueError(
                f"Shard blinding lock mismatch in {sp}: {sm.get('blinded_variable')!r} != {active_var!r}"
            )
        if sm.get("data_dir"):
            data_dirs_seen.add(str(Path(sm["data_dir"]).resolve()))
        sm_tm = sm.get("tasks_manifest")
        if not isinstance(sm_tm, dict):
            raise ValueError(f"Shard {sp} is missing required 'tasks_manifest' provenance")
        if (
            sm_tm.get("sha256") != tasks_manifest.manifest_sha256
            or sm_tm.get("sorted_lfns_sha256") != tasks_manifest.sorted_lfns_sha256
            or int(sm_tm.get("n_tasks", -1)) != tasks_manifest.n_tasks
        ):
            raise ValueError(
                f"Shard {sp} tasks_manifest provenance mismatch against {tasks_manifest.path}: {sm_tm}"
            )
        tids = [int(t) for t in sm["processed_task_ids"]]
        overlap = seen_tasks & set(tids)
        if overlap:
            raise ValueError(f"Duplicate task_ids {sorted(overlap)} across Data pre-pass shards ({sp})")
        seen_tasks.update(tids)
        all_task_records.extend(sm["tasks"])

        for pq_str in sm["pass_sb_parquets"]:
            pq_p = Path(pq_str)
            if read_arrow_blinded_variable(pq_p) != active_var:
                raise ValueError(f"Arrow blinded_variable mismatch in shard parquet {pq_p}")
            pass_sb_files.append(str(pq_p))

        with np.load(sm["fail_hists_npz"], allow_pickle=False) as zp:
            if "fail_subbands_counts" in zp.files:
                if "fail_subband_edges" in zp.files and not np.allclose(zp["fail_subband_edges"], FAIL_SUBBAND_EDGES, atol=1e-12):
                    raise ValueError(f"fail_subband_edges mismatch in shard {sp}: {zp['fail_subband_edges'].tolist()}")
                n_shards_with_subbands += 1
                sb_cnt += zp["fail_subbands_counts"]
                sb_y += zp["fail_subbands_yield_raw"]
                sb_v += zp["fail_subbands_var_raw"]
            psb_cnt += zp["pass_sb_counts"]
            fn_cnt += zp["fail_near_counts"]
            ff_cnt += zp["fail_far_counts"]
            fn_y += zp["fail_near_yield_raw"]
            fn_v += zp["fail_near_var_raw"]
            ff_y += zp["fail_far_yield_raw"]
            ff_v += zp["fail_far_var_raw"]

    if n_shards_with_subbands not in (0, len(shard_dirs)):
        raise ValueError("Cannot mix Data prepass shards with and without fail_subbands_*")
    if len(data_dirs_seen) > 1:
        raise ValueError(f"Data pre-pass shards point to multiple data_dir paths: {sorted(data_dirs_seen)}")
    has_subbands = n_shards_with_subbands == len(shard_dirs)
    if has_subbands:
        if not np.array_equal(sb_cnt[1:].sum(axis=0), fn_cnt) or not np.array_equal(sb_cnt[0], ff_cnt):
            raise AssertionError("Merged Data fail_subbands counts disagree with fail_near/fail_far counts")

    sorted_ids = sorted(seen_tasks)
    if sorted_ids != tasks_manifest.expected_ids:
        missing = sorted(set(tasks_manifest.expected_ids) - seen_tasks)
        unexpected = sorted(seen_tasks - set(tasks_manifest.expected_ids))
        raise RuntimeError(
            f"Merged Data tasks incomplete/mismatched against {tasks_manifest.path}: "
            f"expected {tasks_manifest.n_tasks} tasks, got {len(sorted_ids)} "
            f"(missing={missing[:10]}, unexpected={unexpected[:10]})"
        )

    all_task_records.sort(key=lambda r: int(r["task_id"]))
    npz_kw: dict[str, Any] = {
        "fail_near_counts": fn_cnt,
        "fail_far_counts": ff_cnt,
        "pass_sb_counts": psb_cnt,
        "fail_near_yield_raw": fn_y,
        "fail_near_var_raw": fn_v,
        "fail_far_yield_raw": ff_y,
        "fail_far_var_raw": ff_v,
    }
    if has_subbands:
        npz_kw.update(
            {
                "fail_subband_edges": np.array(FAIL_SUBBAND_EDGES, dtype=np.float64),
                "fail_subbands_counts": sb_cnt,
                "fail_subbands_yield_raw": sb_y,
                "fail_subbands_var_raw": sb_v,
            }
        )
    lumi_meta: dict[str, Any] | None = None
    if lumi_json is not None:
        lp = Path(lumi_json)
        ljs = json.loads(lp.read_text())
        lumi_fb = float(ljs["hlt_jetht_recorded_fb"])
        scale_255 = TARGET_LUMI_FB / lumi_fb
        npz_kw.update(
            {
                "data_lumi_fb": np.array(lumi_fb, dtype=np.float64),
                "data_scale_255": np.array(scale_255, dtype=np.float64),
                "fail_near_yield_255": fn_y * scale_255,
                "fail_near_var_projected_run3": fn_y * scale_255,
                "fail_near_var_scaled_current": fn_y * (scale_255 ** 2),
                "fail_far_yield_255": ff_y * scale_255,
                "fail_far_var_projected_run3": ff_y * scale_255,
                "fail_far_var_scaled_current": ff_y * (scale_255 ** 2),
            }
        )
        if has_subbands:
            npz_kw.update(
                {
                    "fail_subbands_yield_255": sb_y * scale_255,
                    "fail_subbands_var_projected_run3": sb_y * scale_255,
                    "fail_subbands_var_scaled_current": sb_y * (scale_255 ** 2),
                }
            )
        lumi_meta = {"lumi_json": str(lp), "data_lumi_fb": lumi_fb, "data_scale_255": scale_255}

    hists_npz = out_p / f"data_fail_hists_{active_var}.npz"
    np.savez(hists_npz, **npz_kw)

    totals = {
        k: int(sum(int(r[k]) for r in all_task_records))
        for k in (
            "n_events_written_nom",
            "n_fit_outside_top4",
            "n_outside_pool_in_top4",
            "n_pass_sb",
            "n_pass_win",
            "n_fail_near",
            "n_fail_far",
        )
    }
    merged_data_dir = str(Path(next(iter(data_dirs_seen))).resolve()) if data_dirs_seen else None
    manifest = {
        "cache_type": "data_prepass_merged",
        "blinded_variable": active_var,
        "data_dir": merged_data_dir,
        "tasks_manifest": {
            "path": str(tasks_manifest.path),
            "sha256": tasks_manifest.manifest_sha256,
            "sorted_lfns_sha256": tasks_manifest.sorted_lfns_sha256,
            "n_tasks": tasks_manifest.n_tasks,
            "product_dir": merged_data_dir,
        },
        "expected_total_tasks": tasks_manifest.n_tasks,
        "n_tasks_processed": len(sorted_ids),
        "processed_task_ids": sorted_ids,
        "is_complete_all_tasks": True,
        "fail_subband_edges": list(FAIL_SUBBAND_EDGES) if has_subbands else None,
        "default_fail_near_min_vsc": FAIL_NEAR_VSC_MIN,
        "shard_dirs": [str(Path(sd)) for sd in shard_dirs],
        "pass_sb_parquets": pass_sb_files,
        "fail_hists_npz": str(hists_npz),
        "lumi_scaling": lumi_meta,
        "totals": totals,
        "tasks": all_task_records,
    }
    (out_p / "data_prepass_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _resolve_pass_sb_parquets(pass_sb_source: str | Path, active_var: str) -> list[Path]:
    p = Path(pass_sb_source)
    if p.is_file():
        files = [p]
    elif (p / "data_prepass_manifest.json").is_file():
        mf = json.loads((p / "data_prepass_manifest.json").read_text())
        if mf.get("blinded_variable") != active_var:
            raise ValueError(
                f"DATA BLINDING LOCK MISMATCH in {p / 'data_prepass_manifest.json'}: "
                f"{mf.get('blinded_variable')!r} != {active_var!r}"
            )
        files = [Path(x) for x in mf["pass_sb_parquets"]]
    elif p.is_dir():
        pq_dir = p / "parquet" if (p / "parquet").is_dir() else p
        files = sorted(fp for fp in pq_dir.glob("*.parquet") if not fp.name.startswith("."))
    else:
        raise FileNotFoundError(f"Pass_sb source does not exist: {p}")

    if not files:
        raise FileNotFoundError(f"No Parquet files resolved from {p}")
    for fp in files:
        bvar = read_arrow_blinded_variable(fp)
        if bvar != active_var:
            raise ValueError(f"DATA BLINDING LOCK MISMATCH in {fp}: blinded_variable={bvar!r} != {active_var!r}")
    return files


def score_data_pass_sb(
    arm_dir: str | Path,
    pass_sb_source: str | Path,
    fit_var: str,
    out_dir: str | Path,
    *,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    require_converged: bool = True,
    allow_cpu_neural: bool = False,
    batch_size: int = 100_000,
    stage2_config: str | Path | None = DEFAULT_STAGE2_CONFIG,
    arrays_npz: str | Path | None = None,
    threads: int = 4,
    eval_bs: int = 4096,
    dev_single_model_fold: int | None = None,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Score slim Data Pass_sb Parquet(s) per fold with strict Arrow metadata & window blinding checks."""
    t_start = time.monotonic()
    active_var = validate_data_fit_var(fit_var)
    fold_list = sorted({int(f) for f in folds})
    if not fold_list or any(f < 0 or f > 4 for f in fold_list):
        raise ValueError(f"folds must be a non-empty subset of 0..4, got {folds}")
    if dev_single_model_fold is not None and not (0 <= int(dev_single_model_fold) <= 4):
        raise ValueError(f"dev_single_model_fold must be in 0..4, got {dev_single_model_fold}")

    in_files = _resolve_pass_sb_parquets(pass_sb_source, active_var)
    out_p = ensure_empty_output_dir(out_dir)

    predictors: dict[int, ArmFoldPredictor] = {}
    pred_single: ArmFoldPredictor | None = None
    try:
        if dev_single_model_fold is not None:
            dfold = int(dev_single_model_fold)
            pred_single = load_arm_fold_predictor(
                arm_dir,
                dfold,
                require_converged=require_converged,
                allow_cpu_neural=allow_cpu_neural,
                stage2_config=stage2_config,
                arrays_npz=arrays_npz,
                threads=threads,
                eval_bs=eval_bs,
            )
            predictors[dfold] = pred_single
            p0 = pred_single
        else:
            for f in fold_list:
                predictors[f] = load_arm_fold_predictor(
                    arm_dir,
                    f,
                    require_converged=require_converged,
                    allow_cpu_neural=allow_cpu_neural,
                    stage2_config=stage2_config,
                    arrays_npz=arrays_npz,
                    threads=threads,
                    eval_bs=eval_bs,
                )
            p0 = predictors[fold_list[0]]
        score_cols = required_input_columns(p0.family)
        read_cols = list(
            dict.fromkeys(
                score_cols
                + ["is_mc", "event", "fold", "channel_id_uni", "fit_vsc", "fit_m_sd", "fit_m_reg_w2p"]
            )
        )
        has_task_id = "task_id" in pq.read_schema(in_files[0]).names
        if has_task_id:
            read_cols.append("task_id")

        fields: list[pa.Field] = [
            pa.field("sig_logit", pa.float64()),
            pa.field("sig_score", pa.float32()),
        ]
        if p0.target_mode in ("cls6", "cls8"):
            for c in range(p0.n_classes):
                fields.append(pa.field(f"class_logit_{c}", pa.float32()))
        fields.extend(
            [
                pa.field("m_sd", pa.float32()),
                pa.field("m_reg", pa.float32()),
                pa.field("m_sd_bin", pa.int8()),
                pa.field("m_reg_bin", pa.int8()),
                pa.field("fit_vsc", pa.float32()),
                pa.field("fold", pa.int8()),
                pa.field("ch_id", pa.int8()),
                pa.field("task_id", pa.int16()),
                pa.field("event", pa.int64()),
            ]
        )
        out_schema = pa.schema(
            fields,
            metadata={
                b"blinded_variable": active_var.encode("utf-8"),
                b"stage34_cache_type": b"data_pass_sb_scored",
            },
        )
        out_pq = out_p / f"data_pass_sb_scored_{active_var}.parquet"

        n_rows_scored = 0
        score_time_s = 0.0
        counts_by_ch_fold = np.zeros((5, 5), dtype=np.int64)

        with pq.ParquetWriter(out_pq, out_schema, compression="zstd") as writer:
            for fp in in_files:
                if read_arrow_blinded_variable(fp) != active_var:
                    raise ValueError(f"DATA BLINDING LOCK MISMATCH in {fp}")
                pf = pq.ParquetFile(fp)
                for batch in pf.iter_batches(batch_size=batch_size, columns=read_cols):
                    tbl = pa.Table.from_batches([batch])
                    assert_arrow_data_blinded(tbl, active_var, context=str(fp))
                    reg = compute_pool_and_regions(tbl)
                    m_pass = reg["is_pass"]
                    if not np.any(m_pass):
                        continue
                    m_act = reg["fit_m_sd"] if active_var == "m_sd" else reg["fit_m_reg_w2p"]
                    in_win = (m_act >= BLIND_MASS_MIN_GEV) & (m_act <= BLIND_MASS_MAX_GEV)
                    if np.any(m_pass & in_win):
                        raise AssertionError(f"BLINDING VIOLATION in {fp}: active window event in Pass_sb")

                    fold_all = reg["fold"]
                    ch_all = reg["ch_id"]
                    msd_bin_all = mass_to_bin(np.where(reg["pool"], reg["fit_m_sd"], POOL_MASS_MIN_GEV))
                    mreg_bin_all = mass_to_bin(np.where(reg["pool"], reg["fit_m_reg_w2p"], POOL_MASS_MIN_GEV))
                    tids = tbl["task_id"].to_numpy(zero_copy_only=False).astype(np.int16) if has_task_id else np.full(len(tbl), -1, dtype=np.int16)

                    if pred_single is not None:
                        fold_sel = np.isin(fold_all, fold_list) if len(fold_list) < 5 else np.ones(len(fold_all), dtype=bool)
                        iter_items = [(pred_single, np.flatnonzero(m_pass & fold_sel))]
                    else:
                        iter_items = [(predictors[f], np.flatnonzero(m_pass & (fold_all == f))) for f in fold_list]

                    for pred_obj, sel_f in iter_items:
                        if len(sel_f) == 0:
                            continue
                        tbl_f = tbl.take(pa.array(sel_f, type=pa.int32()))
                        t_sc0 = time.monotonic()
                        scored = score_batch(pred_obj, tbl_f, return_class_logits=True)
                        score_time_s += time.monotonic() - t_sc0
                        n_rows_scored += len(sel_f)

                        ch_f = ch_all[sel_f]
                        fold_f = fold_all[sel_f]
                        for fl_i in np.unique(fold_f):
                            m_fl = fold_f == fl_i
                            counts_by_ch_fold[:, int(fl_i)] += np.bincount(ch_f[m_fl].astype(np.int64), minlength=5)

                        cols_out: dict[str, Any] = {
                            "sig_logit": pa.array(scored["sig_logit"], type=pa.float64()),
                            "sig_score": pa.array(scored["sig_score"], type=pa.float32()),
                        }
                        if p0.target_mode in ("cls6", "cls8"):
                            cls_lg = scored["class_logits"]
                            assert cls_lg is not None
                            for c in range(p0.n_classes):
                                cols_out[f"class_logit_{c}"] = pa.array(
                                    cls_lg[:, c].astype(np.float32), type=pa.float32()
                                )
                        cols_out.update(
                            {
                                "m_sd": pa.array(reg["fit_m_sd"][sel_f], type=pa.float32()),
                                "m_reg": pa.array(reg["fit_m_reg_w2p"][sel_f], type=pa.float32()),
                                "m_sd_bin": pa.array(msd_bin_all[sel_f], type=pa.int8()),
                                "m_reg_bin": pa.array(mreg_bin_all[sel_f], type=pa.int8()),
                                "fit_vsc": pa.array(reg["fit_vsc"][sel_f], type=pa.float32()),
                                "fold": pa.array(fold_all[sel_f], type=pa.int8()),
                                "ch_id": pa.array(ch_f, type=pa.int8()),
                                "task_id": pa.array(tids[sel_f], type=pa.int16()),
                                "event": pa.array(reg["event"][sel_f], type=pa.int64()),
                            }
                        )
                        writer.write_table(pa.table(cols_out, schema=out_schema))

        total_elapsed_s = time.monotonic() - t_start
        loaded_preds = [pred_single] if pred_single is not None else [predictors[f] for f in fold_list]
        manifest = {
            "cache_type": "data_pass_sb_scored",
            "blinded_variable": active_var,
            "arm": p0.arm_name,
            "arm_dir": str(Path(arm_dir)),
            "family": p0.family,
            "split": p0.split,
            "target_mode": p0.target_mode,
            "selected_folds": fold_list,
            "require_converged": bool(require_converged),
            "dev_single_model_all_folds": bool(pred_single is not None),
            "dev_single_model_fold": None if dev_single_model_fold is None else int(dev_single_model_fold),
            "dev_single_model_provenance": None if pred_single is None else pred_single.metadata,
            "any_require_converged_overridden": any(p.require_converged_overridden for p in loaded_preds),
            "any_cpu_neural_override": any(p.cpu_neural_override for p in loaded_preds),
            "predictors_by_fold": {str(k): v.metadata for k, v in predictors.items()},
            "input_files": [str(fp) for fp in in_files],
            "output_parquet": str(out_pq),
            "output_bytes": int(out_pq.stat().st_size),
            "n_rows_scored": int(n_rows_scored),
            "counts_by_ch_fold": counts_by_ch_fold.tolist(),
            "throughput": {
                "score_elapsed_s": round(score_time_s, 4),
                "total_elapsed_s": round(total_elapsed_s, 4),
                "score_rows_per_s": round(n_rows_scored / max(score_time_s, 1e-6), 2),
                "e2e_rows_per_s": round(n_rows_scored / max(total_elapsed_s, 1e-6), 2),
                "peak_rss_mb": _peak_rss_mb(),
            },
        }
        (out_p / "data_scored_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(
            f"[Data score {p0.arm_name} | {active_var}] rows={n_rows_scored:,} "
            f"score_s={score_time_s:.2f}s ({manifest['throughput']['score_rows_per_s']:.0f} rows/s)",
            flush=True,
        )
        return manifest
    finally:
        for pred in predictors.values():
            pred.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mc = sub.add_parser("build-mc", help="Score MC Pass rows per fold and bin Fail regions.")
    p_mc.add_argument("--arm-dir", type=Path, required=True)
    p_mc.add_argument("--out-dir", type=Path, required=True)
    p_mc.add_argument("--prod-out", type=Path, default=DEFAULT_PROD_OUT)
    p_mc.add_argument("--variations", type=str, default=",".join(ALL_MC_VARIATIONS))
    p_mc.add_argument("--folds", type=str, default="0,1,2,3,4")
    p_mc.add_argument("--task-ids", type=str, default=None)
    p_mc.add_argument("--allow-unconverged", action="store_true")
    p_mc.add_argument("--allow-cpu-neural", action="store_true")
    p_mc.add_argument("--batch-size", type=int, default=100_000)
    p_mc.add_argument("--stage2-config", type=Path, default=DEFAULT_STAGE2_CONFIG)
    p_mc.add_argument("--arrays-npz", type=Path, default=None)
    p_mc.add_argument("--threads", type=int, default=4)
    p_mc.add_argument("--eval-bs", type=int, default=4096)
    p_mc.add_argument("--dev-single-model-fold", type=int, default=None)

    p_mc_mg = sub.add_parser("merge-mc-shards", help="Merge disjoint MC score-cache shard outputs.")
    p_mc_mg.add_argument("--shard-dirs", type=Path, nargs="+", required=True)
    p_mc_mg.add_argument("--out-dir", type=Path, required=True)

    p_mc_fs = sub.add_parser("build-mc-fail-subbands", help="Build 5-subband MC Fail histograms from prod_out.")
    p_mc_fs.add_argument("--out-dir", type=Path, required=True)
    p_mc_fs.add_argument("--prod-out", type=Path, default=DEFAULT_PROD_OUT)
    p_mc_fs.add_argument("--variations", type=str, default=",".join(ALL_MC_VARIATIONS))
    p_mc_fs.add_argument("--task-ids", type=str, default=None)
    p_mc_fs.add_argument("--batch-size", type=int, default=200_000)

    p_mc_at = sub.add_parser("attach-mc-fail-subbands", help="Attach verified 5-subband Fail hists onto existing MC cache.")
    p_mc_at.add_argument("--base-mc-cache-dir", type=Path, required=True)
    p_mc_at.add_argument("--fail-subband-shards", type=Path, nargs="+", required=True)
    p_mc_at.add_argument("--out-dir", type=Path, required=True)

    p_dp = sub.add_parser("build-data-prepass", help="Pre-pass validated Data tasks into Fail hists + slim Pass_sb.")
    p_dp.add_argument("--data-dir", type=Path, required=True)
    p_dp.add_argument("--fit-var", type=str, required=True, choices=VALID_DATA_FIT_VARS)
    p_dp.add_argument("--out-dir", type=Path, required=True)
    p_dp.add_argument("--tasks-json", type=Path, required=True)
    p_dp.add_argument("--task-ids", type=str, default=None)
    p_dp.add_argument("--lumi-json", type=Path, default=None)
    p_dp.add_argument("--batch-size", type=int, default=200_000)

    p_mg = sub.add_parser("merge-data-prepass", help="Merge disjoint Data pre-pass shard outputs.")
    p_mg.add_argument("--shard-dirs", type=Path, nargs="+", required=True)
    p_mg.add_argument("--fit-var", type=str, required=True, choices=VALID_DATA_FIT_VARS)
    p_mg.add_argument("--out-dir", type=Path, required=True)
    p_mg.add_argument("--tasks-json", type=Path, required=True)
    p_mg.add_argument("--lumi-json", type=Path, default=None)

    p_sd = sub.add_parser("score-data-pass-sb", help="Score slim Data Pass_sb rows per fold.")
    p_sd.add_argument("--arm-dir", type=Path, required=True)
    p_sd.add_argument("--pass-sb-dir", type=Path, required=True)
    p_sd.add_argument("--fit-var", type=str, required=True, choices=VALID_DATA_FIT_VARS)
    p_sd.add_argument("--out-dir", type=Path, required=True)
    p_sd.add_argument("--folds", type=str, default="0,1,2,3,4")
    p_sd.add_argument("--allow-unconverged", action="store_true")
    p_sd.add_argument("--allow-cpu-neural", action="store_true")
    p_sd.add_argument("--batch-size", type=int, default=100_000)
    p_sd.add_argument("--stage2-config", type=Path, default=DEFAULT_STAGE2_CONFIG)
    p_sd.add_argument("--arrays-npz", type=Path, default=None)
    p_sd.add_argument("--threads", type=int, default=4)
    p_sd.add_argument("--eval-bs", type=int, default=4096)
    p_sd.add_argument("--dev-single-model-fold", type=int, default=None)

    args = ap.parse_args()
    if args.cmd == "build-mc":
        build_mc_cache(
            args.arm_dir,
            args.out_dir,
            prod_out=args.prod_out,
            variations=_parse_str_list(args.variations, ALL_MC_VARIATIONS),
            folds=_parse_int_list(args.folds) or (0, 1, 2, 3, 4),
            task_ids=_parse_int_list(args.task_ids),
            require_converged=not args.allow_unconverged,
            allow_cpu_neural=args.allow_cpu_neural,
            batch_size=args.batch_size,
            stage2_config=args.stage2_config,
            arrays_npz=args.arrays_npz,
            threads=args.threads,
            eval_bs=args.eval_bs,
            dev_single_model_fold=args.dev_single_model_fold,
        )
    elif args.cmd == "merge-mc-shards":
        merge_mc_cache_shards(args.shard_dirs, args.out_dir)
    elif args.cmd == "build-mc-fail-subbands":
        build_mc_fail_subbands(
            args.out_dir,
            prod_out=args.prod_out,
            variations=_parse_str_list(args.variations, ALL_MC_VARIATIONS),
            task_ids=_parse_int_list(args.task_ids),
            batch_size=args.batch_size,
        )
    elif args.cmd == "attach-mc-fail-subbands":
        attach_mc_fail_subbands(args.base_mc_cache_dir, args.fail_subband_shards, args.out_dir)
    elif args.cmd == "build-data-prepass":
        build_data_prepass(
            args.data_dir,
            args.fit_var,
            args.out_dir,
            args.tasks_json,
            task_ids=_parse_int_list(args.task_ids),
            lumi_json=args.lumi_json,
            batch_size=args.batch_size,
        )
    elif args.cmd == "merge-data-prepass":
        merge_data_prepass_shards(
            args.shard_dirs,
            args.fit_var,
            args.out_dir,
            args.tasks_json,
            lumi_json=args.lumi_json,
        )
    elif args.cmd == "score-data-pass-sb":
        score_data_pass_sb(
            args.arm_dir,
            args.pass_sb_dir,
            args.fit_var,
            args.out_dir,
            folds=_parse_int_list(args.folds) or (0, 1, 2, 3, 4),
            require_converged=not args.allow_unconverged,
            allow_cpu_neural=args.allow_cpu_neural,
            batch_size=args.batch_size,
            stage2_config=args.stage2_config,
            arrays_npz=args.arrays_npz,
            threads=args.threads,
            eval_bs=args.eval_bs,
            dev_single_model_fold=args.dev_single_model_fold,
        )


if __name__ == "__main__":
    main()
