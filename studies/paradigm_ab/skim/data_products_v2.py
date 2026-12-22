"""Helpers for v2 per-variable Data products and strict blinding enforcement."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

VALID_DATA_BLIND_MODES = ("m_sd", "m_reg_w2p", "union")
VALID_DATA_ROW_FILTERS = ("none", "stage34_pool")
PASS_VSC_MIN = 0.10
BLIND_MASS_MIN_GEV = 50.0
BLIND_MASS_MAX_GEV = 150.0
POOL_MASS_MIN_GEV = 20.0
POOL_MASS_MAX_GEV = 250.0

DATA_ROW_FILTER_DEFINITIONS = {
    "none": "No downstream pool filter applied; all superset_keep Data rows passing blinding are written.",
    "stage34_pool": (
        "Stages 3-4 pool superset: (channel_id_uni in 0..4) & "
        "(20.0 <= fit_m_sd <= 250.0) & (20.0 <= fit_m_reg_w2p <= 250.0) "
        "evaluated on the v2 corrected fit jet; fit_ak8_slot >= 4 rows are kept."
    ),
}

_BLIND_STORED_COLS = ("is_mc", "fit_vsc", "fit_m_sd", "fit_m_reg_w2p")
_DERIVE_FIT_COLS = (
    "n_ak8",
    "n_ak8_cand",
    "channel_id_uni",
    *(f"ak8_{k}_{field}" for k in range(4) for field in ("pt", "switched", "vsc", "m_sd", "m_reg_w2p", "m_reg_gen")),
)

_ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))


def validate_blind_mode(mode: str) -> str:
    """Validate a single Data blinding mode."""
    if mode not in VALID_DATA_BLIND_MODES:
        raise ValueError(f"Unsupported Data blinding mode {mode!r}; expected one of {VALID_DATA_BLIND_MODES}")
    return mode


def validate_data_row_filter(row_filter: str) -> str:
    """Validate a Data row-filter mode."""
    if row_filter not in VALID_DATA_ROW_FILTERS:
        raise ValueError(f"Unsupported Data row filter {row_filter!r}; expected one of {VALID_DATA_ROW_FILTERS}")
    return row_filter


def data_row_filter_mask(df: pd.DataFrame, row_filter: str) -> np.ndarray:
    """Return boolean mask of rows kept by `row_filter` (using v2 corrected fit jet; keeps fit_ak8_slot >= 4)."""
    validate_data_row_filter(row_filter)
    n = len(df)
    if row_filter == "none":
        return np.ones(n, dtype=bool)
    ch = df["channel_id_uni"].to_numpy(dtype=np.int16)
    msd = df["fit_m_sd"].to_numpy(dtype=np.float32)
    mreg = df["fit_m_reg_w2p"].to_numpy(dtype=np.float32)
    return (
        (ch >= 0)
        & (ch <= 4)
        & np.isfinite(msd)
        & (msd >= POOL_MASS_MIN_GEV)
        & (msd <= POOL_MASS_MAX_GEV)
        & np.isfinite(mreg)
        & (mreg >= POOL_MASS_MIN_GEV)
        & (mreg <= POOL_MASS_MAX_GEV)
    )


def read_data_row_filter(parquet_path: str | Path) -> str | None:
    """Read `data_row_filter` from a Parquet file's Arrow schema metadata if present."""
    meta = pq.read_schema(Path(parquet_path)).metadata
    if not meta or b"data_row_filter" not in meta:
        return None
    val = meta[b"data_row_filter"].decode("utf-8")
    return validate_data_row_filter(val)


def blind_mask_for_mode(
    vsc: np.ndarray,
    m_sd: np.ndarray,
    m_reg_w2p: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Return boolean mask of rows that MUST be dropped (blinded) under `mode`.

    Fail-closed: non-finite fit_vsc is always blinded, and in Pass (fit_vsc >= 0.10)
    any non-finite mass on the blinded variable(s) is also blinded.
    """
    validate_blind_mode(mode)
    vsc_arr = np.asarray(vsc)
    msd_arr = np.asarray(m_sd)
    mreg_arr = np.asarray(m_reg_w2p)

    bad_vsc = ~np.isfinite(vsc_arr)
    in_pass = np.isfinite(vsc_arr) & (vsc_arr >= PASS_VSC_MIN)
    in_msd = (~np.isfinite(msd_arr)) | ((msd_arr >= BLIND_MASS_MIN_GEV) & (msd_arr <= BLIND_MASS_MAX_GEV))
    in_mreg = (~np.isfinite(mreg_arr)) | ((mreg_arr >= BLIND_MASS_MIN_GEV) & (mreg_arr <= BLIND_MASS_MAX_GEV))

    if mode == "m_sd":
        return bad_vsc | (in_pass & in_msd)
    if mode == "m_reg_w2p":
        return bad_vsc | (in_pass & in_mreg)
    return bad_vsc | (in_pass & (in_msd | in_mreg))


def assert_data_product_blinded(
    df: pd.DataFrame,
    blinded_variable: str,
    *,
    context: str = "",
    check_derived: bool = True,
) -> None:
    """Assert that every row in Data product `df` is Data and passes blinding for `blinded_variable`."""
    validate_blind_mode(blinded_variable)
    missing = [c for c in _BLIND_STORED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"assert_data_product_blinded ({context}) missing required columns: {missing}")

    if len(df) == 0:
        return

    is_mc = df["is_mc"].to_numpy()
    if np.any(is_mc != 0):
        n_mc = int(np.sum(is_mc != 0))
        raise ValueError(f"Data product ({context}) contains {n_mc} non-Data rows (is_mc != 0)")

    stored_hits = blind_mask_for_mode(
        df["fit_vsc"].to_numpy(),
        df["fit_m_sd"].to_numpy(),
        df["fit_m_reg_w2p"].to_numpy(),
        blinded_variable,
    )
    if np.any(stored_hits):
        n_hits = int(np.sum(stored_hits))
        raise AssertionError(
            f"BLINDING VIOLATION ({context}, mode={blinded_variable}): "
            f"{n_hits} stored rows fail blinding check"
        )

    if check_derived:
        from features_v26 import derive_fit_jet  # noqa: E402

        missing_der = [c for c in _DERIVE_FIT_COLS if c not in df.columns]
        if missing_der:
            raise KeyError(
                f"assert_data_product_blinded ({context}) missing columns for derive_fit_jet: {missing_der}"
            )
        der = derive_fit_jet(df)
        stored_vsc = df["fit_vsc"].to_numpy()
        outside_pass = der["fit_outside_top4"] & ((~np.isfinite(stored_vsc)) | (stored_vsc >= PASS_VSC_MIN))
        if np.any(outside_pass):
            raise AssertionError(
                f"BLINDING VIOLATION ({context}, mode={blinded_variable}): "
                f"{int(np.sum(outside_pass))} fit_outside_top4 rows in Pass"
            )
        in_top4 = ~der["fit_outside_top4"]
        if np.any(in_top4):
            der_hits = blind_mask_for_mode(
                der["fit_vsc"][in_top4],
                der["fit_m_sd"][in_top4],
                der["fit_m_reg_w2p"][in_top4],
                blinded_variable,
            )
            if np.any(der_hits):
                raise AssertionError(
                    f"BLINDING VIOLATION ({context}, mode={blinded_variable}): "
                    f"{int(np.sum(der_hits))} derived fit-jet rows fail blinding check"
                )


def read_blinded_variable(parquet_path: str | Path) -> str:
    """Read and validate `blinded_variable` from a Parquet file's Arrow schema metadata."""
    p = Path(parquet_path)
    meta = pq.read_schema(p).metadata
    if not meta or b"blinded_variable" not in meta:
        raise ValueError(f"Parquet file {p} is missing required schema metadata key 'blinded_variable'")
    val = meta[b"blinded_variable"].decode("utf-8")
    return validate_blind_mode(val)


def _resolve_parquet_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Data product path does not exist: {path}")
    parquet_dir = path / "parquet"
    search_dir = parquet_dir if parquet_dir.is_dir() else path
    files = sorted(p for p in search_dir.glob("*.parquet") if not p.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"No parquet files found under {search_dir}")
    return files


def load_data_product(
    path: str | Path,
    fit_variable: str,
    expected_row_filter: str,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a Data product directory or parquet file into memory for pilot/sample-size inputs.

    Loads whole products into RAM (`pd.concat`) and is meant ONLY for pilot and
    sample-size inputs; Stage 3-4 production reads full Data products in streaming
    mode through `stage34/score_cache_builder.py`.

    Enforces:
      - `fit_variable` matches the blinding mode recorded in both Arrow schema
        metadata and the required sibling meta JSON (`union` products are read
        only when the caller explicitly asks for `"union"`).
      - `expected_row_filter` (required, no default) matches `data_row_filter`
        in both Arrow schema metadata and the required sibling meta JSON.
      - Sibling meta JSON (`<product>/meta/<stem>.json`) exists (missing raises
        `FileNotFoundError`).
      - `assert_data_product_blinded(..., check_derived=True)` passes with 0
        Pass-window events on `fit_variable` under both stored and `derive_fit_jet`
        fit-jet definitions.
    """
    validate_blind_mode(fit_variable)
    validate_data_row_filter(expected_row_filter)
    files = _resolve_parquet_files(Path(path))

    read_cols: list[str] | None = None
    if columns is not None:
        req = list(dict.fromkeys([*columns, *_BLIND_STORED_COLS, *_DERIVE_FIT_COLS]))
        read_cols = req

    frames: list[pd.DataFrame] = []
    for fp in files:
        pq_var = read_blinded_variable(fp)
        if pq_var != fit_variable:
            raise ValueError(
                f"Data product mismatch for {fp}: parquet blinded_variable={pq_var!r} != requested {fit_variable!r}"
            )

        pq_rf = read_data_row_filter(fp)
        if pq_rf != expected_row_filter:
            raise ValueError(
                f"Data product mismatch for {fp}: parquet data_row_filter={pq_rf!r} != expected {expected_row_filter!r}"
            )

        meta_candidate = fp.parent.parent / "meta" / f"{fp.stem}.json"
        if not meta_candidate.is_file():
            raise FileNotFoundError(
                f"Missing required sibling meta JSON for {fp}: expected {meta_candidate}"
            )

        meta_json = json.loads(meta_candidate.read_text())
        meta_var = meta_json.get("blinded_variable")
        if meta_var != fit_variable:
            raise ValueError(
                f"Data product mismatch in {meta_candidate}: blinded_variable={meta_var!r} != {fit_variable!r}"
            )
        meta_rf = meta_json.get("data_row_filter")
        if meta_rf != expected_row_filter:
            raise ValueError(
                f"Data product mismatch in {meta_candidate}: data_row_filter={meta_rf!r} != {expected_row_filter!r}"
            )

        df = pd.read_parquet(fp, columns=read_cols)
        assert_data_product_blinded(df, fit_variable, context=str(fp), check_derived=True)
        if columns is not None:
            df = df[list(columns)]
        frames.append(df)

    if len(frames) == 1:
        return frames[0].reset_index(drop=True)
    return pd.concat(frames, axis=0, ignore_index=True)
