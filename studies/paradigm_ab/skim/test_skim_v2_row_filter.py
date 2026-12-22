"""Test --data-row-filter stage34_pool and prove exact downstream pool equivalence (Requirement 4'b)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SKIM_DIR = Path(__file__).resolve().parent
ML_DIR = SKIM_DIR.parent / "ml"

for _p in (SKIM_DIR.parent, SKIM_DIR, ML_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import data_products_v2 as dpv2  # noqa: E402
from locations import DATA_DIR as WORK  # noqa: E402
import run_v26_skim_v2 as skim_v2  # noqa: E402
from stage34.score_cache_builder import compute_pool_and_regions  # noqa: E402


def _apply_downstream_pool(df: pd.DataFrame) -> tuple[pd.DataFrame, int, dict[str, int]]:
    """Apply canonical downstream pool and region selection imported from stage34/score_cache_builder.py."""
    res = compute_pool_and_regions(df)
    pool = res["pool"]
    n_outside = int(np.sum(res["fit_outside_top4"]))
    reg_counts = {k: int(np.sum(res[k])) for k in ("is_pass", "is_fail_near", "is_fail_far")}
    sub = df.loc[pool].sort_values(["run", "luminosityBlock", "event"], kind="mergesort").reset_index(drop=True)
    return sub, n_outside, reg_counts


def _load_legacy_unfiltered_product(unfilt_dir: Path, mode: str) -> pd.DataFrame:
    """Load pre-Round-1 pilot_out_v2/ after proving strict load_data_product rejects its missing data_row_filter."""
    try:
        dpv2.load_data_product(unfilt_dir, mode, expected_row_filter="none")
        raise AssertionError(f"Expected ValueError for legacy unfiltered product {unfilt_dir} missing data_row_filter")
    except ValueError:
        pass

    pq_files = sorted((unfilt_dir / "parquet").glob("*.parquet"))
    assert len(pq_files) == 1, f"Expected 1 pilot parquet in {unfilt_dir}, got {len(pq_files)}"
    pq_path = pq_files[0]
    assert dpv2.read_blinded_variable(pq_path) == mode
    meta_path = unfilt_dir / "meta" / f"{pq_path.stem}.json"
    assert meta_path.is_file(), f"Missing meta JSON: {meta_path}"
    meta_json = json.loads(meta_path.read_text())
    assert meta_json.get("blinded_variable") == mode
    df = pd.read_parquet(pq_path)
    dpv2.assert_data_product_blinded(df, mode, context=str(pq_path), check_derived=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--filtered-dir", type=Path, default=WORK / "pilot_out_v2_filtered")
    ap.add_argument("--unfiltered-dir", type=Path, default=WORK / "pilot_out_v2")
    ap.add_argument("--out-json", type=Path, default=WORK / "audits" / "05_row_filter_test.json")
    ap.add_argument("--reuse-existing", action="store_true")
    ap.add_argument("--allow-legacy-unfiltered", action="store_true")
    args = ap.parse_args()

    if args.out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing {args.out_json}")

    pilot_tasks = json.loads((WORK / "skim" / "tasks_v26_pilot.json").read_text())["tasks"]
    t_mc = pilot_tasks[0]
    t_dat = pilot_tasks[2]

    # 1. Negative validation tests for --data-row-filter
    with tempfile.TemporaryDirectory(prefix="v2_rf_neg_") as td:
        td_p = Path(td)
        for bad_kwargs, label in (
            ({"data_blind": "m_sd", "data_row_filter": None}, "missing_data_row_filter"),
            ({"data_blind": "m_sd", "data_row_filter": "invalid_filter"}, "invalid_data_row_filter"),
        ):
            try:
                skim_v2.process_task(t_dat, td_p / "out", td_p / "tmp", workers=1, **bad_kwargs)
                raise AssertionError(f"Expected ValueError for {label}")
            except ValueError:
                pass
        try:
            skim_v2.process_task(t_mc, td_p / "mc_out", td_p / "tmp_mc", workers=1, data_row_filter="stage34_pool")
            raise AssertionError("Expected ValueError for MC with data_row_filter")
        except ValueError:
            pass

    # 2. Produce filtered pilot Data unless --reuse-existing is requested
    filtered_root = args.filtered_dir
    if not args.reuse_existing:
        if filtered_root.exists():
            raise FileExistsError(f"Refusing to overwrite existing {filtered_root}")
        out_dirs = [filtered_root / "data_union", filtered_root / "data_msd", filtered_root / "data_mreg"]
        with tempfile.TemporaryDirectory(prefix="v2_rf_pilot_") as td:
            skim_v2.process_task(
                t_dat,
                out_dirs,
                Path(td),
                workers=4,
                data_blind="union,m_sd,m_reg_w2p",
                data_row_filter="stage34_pool",
            )
    else:
        assert filtered_root.is_dir(), f"Missing --filtered-dir {filtered_root}"

    # 3. Compare filtered vs unfiltered pilot_out_v2 after downstream pool selection
    unfiltered_root = args.unfiltered_dir
    dat_tag = f"task_{t_dat['task_id']:03d}_{t_dat['sample']}_c{t_dat['chunk_idx']:02d}"
    mode_map = [("union", "data_union"), ("m_sd", "data_msd"), ("m_reg_w2p", "data_mreg")]
    report: dict = {"modes": {}, "pool_source": "stage34.score_cache_builder.compute_pool_and_regions"}

    for mode, subname in mode_map:
        filt_dir = filtered_root / subname
        unfilt_dir = unfiltered_root / subname

        pq_path = filt_dir / "parquet" / f"{dat_tag}.parquet"
        meta_path = filt_dir / "meta" / f"{dat_tag}.json"
        assert dpv2.read_data_row_filter(pq_path) == "stage34_pool"
        arrow_meta = pq.read_schema(pq_path).metadata
        assert arrow_meta[b"data_row_filter_definition"].decode("utf-8") == dpv2.DATA_ROW_FILTER_DEFINITIONS["stage34_pool"]

        meta_json = json.loads(meta_path.read_text())
        assert meta_json["data_row_filter"] == "stage34_pool"
        assert meta_json["data_row_filter_definition"] == dpv2.DATA_ROW_FILTER_DEFINITIONS["stage34_pool"]

        df_filt = dpv2.load_data_product(filt_dir, mode, expected_row_filter="stage34_pool")
        try:
            dpv2.load_data_product(filt_dir, mode, expected_row_filter="none")
            raise AssertionError(f"Expected ValueError loading {filt_dir} with expected_row_filter='none'")
        except ValueError:
            pass
        wrong_mode = "m_reg_w2p" if mode != "m_reg_w2p" else "m_sd"
        try:
            dpv2.load_data_product(filt_dir, wrong_mode, expected_row_filter="stage34_pool")
            raise AssertionError(f"Expected ValueError loading {filt_dir} as {wrong_mode}")
        except ValueError:
            pass

        if args.allow_legacy_unfiltered:
            df_unfilt = _load_legacy_unfiltered_product(unfilt_dir, mode)
        else:
            df_unfilt = dpv2.load_data_product(unfilt_dir, mode, expected_row_filter="none")
        assert list(df_filt.columns) == list(df_unfilt.columns) and len(df_filt.columns) == 296

        n_slot_ge4_kept = int(np.sum(df_filt["fit_ak8_slot"].to_numpy() >= 4))

        pool_filt, n_out_filt, reg_filt = _apply_downstream_pool(df_filt)
        pool_unfilt, n_out_unfilt, reg_unfilt = _apply_downstream_pool(df_unfilt)
        assert n_out_filt == n_slot_ge4_kept
        assert reg_filt == reg_unfilt, f"{mode}: region count mismatch {reg_filt} != {reg_unfilt}"

        assert len(pool_filt) == len(pool_unfilt), (
            f"{mode}: pool rows filtered={len(pool_filt)} != unfiltered={len(pool_unfilt)}"
        )
        for col in pool_filt.columns:
            a = pool_filt[col].to_numpy()
            b = pool_unfilt[col].to_numpy()
            assert np.array_equal(a, b, equal_nan=np.issubdtype(a.dtype, np.floating)), (
                f"{mode}: column {col} differs between filtered and unfiltered pool!"
            )

        report["modes"][mode] = {
            "unfiltered_rows": int(len(df_unfilt)),
            "filtered_rows": int(len(df_filt)),
            "reduction_ratio": round(len(df_filt) / max(len(df_unfilt), 1), 6),
            "fit_ak8_slot_ge4_kept_in_filtered": n_slot_ge4_kept,
            "downstream_pool_rows_filtered": int(len(pool_filt)),
            "downstream_pool_rows_unfiltered": int(len(pool_unfilt)),
            "fit_outside_top4_unfiltered": n_out_unfilt,
            "downstream_region_counts": reg_filt,
            "exact_row_and_column_match": True,
            "parquet_bytes_unfiltered": (unfilt_dir / "parquet" / f"{dat_tag}.parquet").stat().st_size,
            "parquet_bytes_filtered": pq_path.stat().st_size,
        }

    out_json = args.out_json
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[PASS] Row-filter equivalence test passed! Report -> {out_json}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
