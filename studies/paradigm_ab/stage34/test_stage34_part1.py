"""Unit tests for Stage 3-4 Part 1 (`stage34/model_loader.py` and `stage34/score_cache_builder.py`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xgboost as xgb

_WORK_DIR = Path(__file__).resolve().parents[1]
_ML_DIR = _WORK_DIR / "ml"
for _p in (str(_ML_DIR), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from features_v26 import (  # noqa: E402
    PAR_T_PROBS,
    SUBSTRUCT,
    UPART_AK4_PROBS,
    build_event_part_tensors,
    build_tabular_features,
)
from locations import DATA_DIR  # noqa: E402
from stage2_common import logits_to_signal_logit_and_score, resolve_latest_complete_fold_dir  # noqa: E402
from stage34.model_loader import (  # noqa: E402
    ArmFoldPredictor,
    combine_blend_logits,
    ensure_feature_frame,
    load_arm_fold_predictor,
    required_input_columns,
    score_batch,
)
from stage34.score_cache_builder import (  # noqa: E402
    N_MASS_BINS,
    build_data_prepass,
    build_mc_cache,
    discover_complete_data_tasks,
    ensure_empty_output_dir,
    mass_to_bin,
    merge_data_prepass_shards,
    score_data_pass_sb,
)

SMOKE_ROOT = DATA_DIR / "stage2_smoke_g2a_fix"
DATA_MSD_DIR = DATA_DIR / "prod_out_data_full_msd"
DATA_MREG_DIR = DATA_DIR / "prod_out_data_full_mreg"
DATA_TASKS_JSON = DATA_DIR / "skim" / "tasks_v26_data_full.json"


def _make_synthetic_df(n: int = 8, seed: int = 42, is_mc: int = 1) -> pd.DataFrame:
    """Create a synthetic skim-schema DataFrame with valid AK8/AK4 kinematics."""
    rng = np.random.default_rng(seed)
    ev = np.arange(100, 100 + n, dtype=np.int64)
    cols: dict[str, Any] = {
        "event": ev,
        "fold": (ev.astype(np.uint64) % np.uint64(5)).astype(np.int8),
        "run": np.full(n, 385478, dtype=np.int32),
        "luminosityBlock": np.full(n, 10, dtype=np.int32),
        "is_mc": np.full(n, is_mc, dtype=np.int8),
        "gen_weight_pu": rng.uniform(0.5, 2.0, n).astype(np.float64),
        "pu_ratio_up": rng.uniform(0.95, 1.05, n).astype(np.float32),
        "pu_ratio_down": rng.uniform(0.95, 1.05, n).astype(np.float32),
        "gen_mult_bucket": np.zeros(n, dtype=np.int8),
        "n_ak8": np.full(n, 3, dtype=np.int16),
        "n_ak4_all": np.full(n, 4, dtype=np.int16),
        "n_ak4_clean": np.full(n, 4, dtype=np.int16),
        "n_ak8_cand": np.full(n, 2, dtype=np.int16),
        "n_ak4_avail": np.full(n, 3, dtype=np.int16),
        "n_ak8_pass": np.full(n, 2, dtype=np.int16),
        "n_ak4_avail_pass": np.full(n, 2, dtype=np.int16),
        "met_pt": rng.uniform(20.0, 200.0, n).astype(np.float32),
        "met_phi": rng.uniform(-np.pi, np.pi, n).astype(np.float32),
        "min_dphi_met_ak8": rng.uniform(0.2, 3.0, n).astype(np.float32),
        "min_dphi_met_ak4": rng.uniform(0.2, 3.0, n).astype(np.float32),
        "max_ak8_tau_prob": rng.uniform(0.0, 0.1, n).astype(np.float32),
        "ht_ak8": rng.uniform(400.0, 1200.0, n).astype(np.float32),
        "ht_ak4": rng.uniform(200.0, 800.0, n).astype(np.float32),
        "ht_total": rng.uniform(600.0, 1800.0, n).astype(np.float32),
        "m_jj_avail_near84": rng.uniform(60.0, 120.0, n).astype(np.float32),
        "had_met_guarded": np.zeros(n, dtype=np.int8),
        "channel_id_uni": (np.arange(n) % 5).astype(np.int16),
    }
    for k in range(4):
        valid = k < 3
        cols[f"ak8_{k}_pt"] = rng.uniform(220.0, 500.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_eta"] = rng.uniform(-2.0, 2.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_phi"] = rng.uniform(-np.pi, np.pi, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_m_sd"] = rng.uniform(25.0, 240.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_m_reg_w2p"] = rng.uniform(25.0, 240.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_m_reg_gen"] = rng.uniform(25.0, 240.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_vsc"] = np.full(n, 0.50 if k == 0 else (0.30 if k == 1 else 0.02), dtype=np.float32) if valid else np.full(n, -1.0, dtype=np.float32)
        cols[f"ak8_{k}_switched"] = np.full(n, 1 if k == 2 else 0, dtype=np.int8)
        cols[f"ak8_{k}_n_near_ak4_pass"] = np.ones(n, dtype=np.int16) if valid else np.zeros(n, dtype=np.int16)
        cols[f"ak8_{k}_near_ak4_mjj"] = rng.uniform(50.0, 120.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak8_{k}_min_dr_ak4_avail"] = rng.uniform(0.2, 2.0, n).astype(np.float32) if valid else np.full(n, np.nan, dtype=np.float32)
        for p in PAR_T_PROBS:
            cols[f"ak8_{k}_prob_{p}"] = rng.uniform(0.0, 0.1, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        for s in SUBSTRUCT:
            cols[f"ak8_{k}_{s}"] = rng.uniform(0.05, 0.8, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
    for j in range(10):
        valid = j < 4
        cols[f"ak4_{j}_pt"] = rng.uniform(35.0, 150.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak4_{j}_eta"] = rng.uniform(-2.4, 2.4, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak4_{j}_phi"] = rng.uniform(-np.pi, np.pi, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak4_{j}_mass"] = rng.uniform(5.0, 25.0, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)
        cols[f"ak4_{j}_is_avail"] = np.ones(n, dtype=np.int8) if valid else np.zeros(n, dtype=np.int8)
        for p in UPART_AK4_PROBS:
            cols[f"ak4_{j}_{p}"] = rng.uniform(0.05, 0.3, n).astype(np.float32) if valid else np.zeros(n, dtype=np.float32)

    # Set skim fit_* consistent with slot 1 (2nd candidate)
    cols["fit_ak8_slot"] = np.ones(n, dtype=np.int8)
    cols["fit_pt"] = cols["ak8_1_pt"].copy()
    cols["fit_vsc"] = cols["ak8_1_vsc"].copy()
    cols["fit_m_sd"] = cols["ak8_1_m_sd"].copy()
    cols["fit_m_reg_w2p"] = cols["ak8_1_m_reg_w2p"].copy()
    cols["fit_m_reg_gen"] = cols["ak8_1_m_reg_gen"].copy()
    return pd.DataFrame(cols)


def _train_tiny_xgb(path: Path, n_classes: int = 1) -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(32, 160)).astype(np.float32)
    if n_classes == 1:
        y = (np.arange(32) % 2).astype(np.float32)
        dm = xgb.DMatrix(X, label=y)
        bst = xgb.train({"max_depth": 2, "eta": 0.3, "objective": "binary:logistic"}, dm, num_boost_round=3)
    else:
        y = (np.arange(32) % n_classes).astype(np.float32)
        dm = xgb.DMatrix(X, label=y)
        bst = xgb.train(
            {"max_depth": 2, "eta": 0.3, "objective": "multi:softprob", "num_class": n_classes},
            dm,
            num_boost_round=3,
        )
    bst.save_model(str(path))


def test_attempt_resolution_and_convergence_refusal(tmp_path: Path) -> None:
    arm_dir = tmp_path / "arm_x"
    f0 = arm_dir / "fold0"
    f0_a2 = arm_dir / "fold0_attempt2"
    f0_a3_incomplete = arm_dir / "fold0_attempt3"
    for d in (f0, f0_a2, f0_a3_incomplete):
        d.mkdir(parents=True)

    # attempt3 has summary.json only (no preds.npz) -> ignored by resolve_latest_complete_fold_dir
    (f0_a3_incomplete / "summary.json").write_text(json.dumps({"converged": True}))
    np.savez(f0 / "preds.npz", te_idx=np.array([0]))
    (f0 / "summary.json").write_text(json.dumps({"converged": True}))

    mdl_p = f0_a2 / "union.json"
    _train_tiny_xgb(mdl_p, n_classes=1)
    np.savez(f0_a2 / "preds.npz", te_idx=np.array([0]))
    sum_a2 = {
        "arm": "arm_x",
        "family": "xgb",
        "split": "1ch",
        "target_mode": "binary",
        "n_tabular_features": 160,
        "test_fold": 0,
        "va_fold": 1,
        "converged": False,
        "subsets": {
            "union": {
                "model_path": str(mdl_p),
                "best_iter": 1,
                "converged": False,
                "prior_correction": {"offsets_list": [-1.25]},
            }
        },
    }
    (f0_a2 / "summary.json").write_text(json.dumps(sum_a2))

    resolved = resolve_latest_complete_fold_dir(arm_dir, 0)
    assert resolved == f0_a2

    with pytest.raises(RuntimeError, match="non-converged"):
        load_arm_fold_predictor(arm_dir, 0, require_converged=True)

    with load_arm_fold_predictor(arm_dir, 0, require_converged=False) as pred:
        assert pred.attempt_dir == "fold0_attempt2"
        assert pred.converged is False
        assert pred.require_converged_overridden is True

    # Real smoke models: unconverged smoke fold and blend with unconverged parents must both be refused
    if (SMOKE_ROOT / "a_ref_xgb_tailfp").is_dir():
        with pytest.raises(RuntimeError, match="non-converged"):
            load_arm_fold_predictor(SMOKE_ROOT / "a_ref_xgb_tailfp", 0, require_converged=True)
        with pytest.raises(RuntimeError, match="non-converged"):
            load_arm_fold_predictor(SMOKE_ROOT / "a_blend_gbdt_nn", 0, require_converged=True, allow_cpu_neural=True)


def test_gpu_only_neural_guard_and_smoke_gbdt_load(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (SMOKE_ROOT / "a_plr_tailfp_nodecor").is_dir():
        pytest.skip("Smoke models unavailable")
    # Force JAX onto CPU so the CPU-neural guard is tested deterministically even on GPU nodes
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    with pytest.raises(RuntimeError, match="Refusing neural model"):
        load_arm_fold_predictor(
            SMOKE_ROOT / "a_plr_tailfp_nodecor",
            0,
            require_converged=False,
            allow_cpu_neural=False,
        )
    with load_arm_fold_predictor(
        SMOKE_ROOT / "a_plr_tailfp_nodecor",
        0,
        require_converged=False,
        allow_cpu_neural=True,
    ) as pred_cpu:
        assert pred_cpu.jax_backend == "cpu"
        assert pred_cpu.cpu_neural_override is True


def test_multiclass_class_logits_and_prior_consistency(tmp_path: Path) -> None:
    arm_dir = tmp_path / "arm_cls8"
    f0 = arm_dir / "fold0"
    f0.mkdir(parents=True)
    mdl_p = f0 / "union.json"
    _train_tiny_xgb(mdl_p, n_classes=8)
    np.savez(f0 / "preds.npz", te_idx=np.array([0]))
    offsets = [-10.1, -11.2, -12.0, -9.5, -3.1, -5.0, -2.0, 1.9]
    summary = {
        "arm": "arm_cls8",
        "family": "xgb",
        "split": "1ch",
        "target_mode": "cls8",
        "n_tabular_features": 160,
        "test_fold": 0,
        "va_fold": 1,
        "converged": True,
        "subsets": {
            "union": {
                "model_path": str(mdl_p),
                "best_iter": 2,
                "converged": True,
                "prior_correction": {"offsets_list": offsets},
            }
        },
    }
    (f0 / "summary.json").write_text(json.dumps(summary))

    df = _make_synthetic_df(10, seed=11)
    with load_arm_fold_predictor(arm_dir, 0, require_converged=True) as pred:
        res = score_batch(pred, df, return_class_logits=True)
        cls_lg = res["class_logits"]
        assert cls_lg is not None and cls_lg.shape == (10, 8) and cls_lg.dtype == np.float64
        lg_rec, sc_rec, pr_rec = logits_to_signal_logit_and_score(cls_lg, "cls8", prior_log_offsets=None)
        np.testing.assert_allclose(res["sig_logit"], lg_rec, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(res["sig_score"], sc_rec, atol=1e-7, rtol=0.0)
        np.testing.assert_allclose(res["probs"], pr_rec, atol=1e-7, rtol=0.0)

    # Verify absent-class offset None produces -inf in class_logits without breaking sig_logit
    summary["subsets"]["union"]["prior_correction"]["offsets_list"] = [-10.1, -11.2, None, -9.5, -3.1, -5.0, -2.0, 1.9]
    (f0 / "summary.json").write_text(json.dumps(summary))
    with load_arm_fold_predictor(arm_dir, 0, require_converged=True) as pred_abs:
        res_abs = score_batch(pred_abs, df, return_class_logits=True)
        cls_abs = res_abs["class_logits"]
        assert cls_abs is not None and np.all(np.isneginf(cls_abs[:, 2]))
        assert np.all(np.isfinite(res_abs["sig_logit"]))


def test_blend_logit_and_rank_modes_and_arrays_mismatch(tmp_path: Path) -> None:
    arm_dir = tmp_path / "blend_arm"
    f0 = arm_dir / "fold0"
    f0.mkdir(parents=True)

    # Synthetic validation arrays
    n_ev = 20
    ch_arr = np.zeros(n_ev, dtype=np.int8)
    ch_arr[10:] = 1
    fold_arr = np.ones(n_ev, dtype=np.int8)
    fold_arr[:4] = 0
    is_mc_arr = np.ones(n_ev, dtype=np.int8)
    w_arr = np.linspace(0.5, 2.0, n_ev, dtype=np.float64)
    arrays_p = tmp_path / "arrays_syn.npz"
    np.savez(arrays_p, ch_id=ch_arr, fold=fold_arr, is_mc=is_mc_arr, w=w_arr)

    rng = np.random.default_rng(123)
    va_idx = np.flatnonzero(fold_arr == 1)
    gv_full = rng.normal(0.0, 1.5, len(va_idx))
    nv_full = rng.normal(0.2, 1.0, len(va_idx))

    # Build dummy parent dirs with matching preds.npz & summary.json
    for pname, vals in (("g_par", gv_full), ("n_par", nv_full)):
        pd_dir = tmp_path / pname / "fold0"
        pd_dir.mkdir(parents=True)
        np.savez(pd_dir / "preds.npz", va_idx=va_idx, va_logit=vals, te_idx=np.array([0]), te_logit=np.array([0.0]))

    def _stats(mask_global):
        pos = np.searchsorted(va_idx, np.flatnonzero(mask_global))
        gv = gv_full[pos]
        nv = nv_full[pos]
        wv = w_arr[mask_global]
        wn = wv / np.sum(wv)
        mg = float(np.sum(wn * gv))
        mn = float(np.sum(wn * nv))
        sg = float(np.sqrt(np.sum(wn * (gv - mg) ** 2)))
        sn = float(np.sqrt(np.sum(wn * (nv - mn) ** 2)))
        return {"mu_g": mg, "sd_g": sg, "mu_n": mn, "sd_n": sn, "prior_shift_va": -0.5}, len(wv)

    st_hm, n_hm = _stats((ch_arr == 1) & (fold_arr == 1))
    st_ah, n_ah = _stats((ch_arr != 1) & (fold_arr == 1))

    # Build predictor directly to test combine_blend_logits for both logit and rank modes
    summary = {
        "arm": "blend_arm",
        "family": "blend",
        "split": "2ch",
        "test_fold": 0,
        "va_fold": 1,
        "converged": True,
        "prior_calibrated": True,
        "subsets": {
            "all_had_union": {"chosen_mode": "logit", "chosen_alpha": 0.6, "n_va": n_ah, "logit_stats_va": st_ah},
            "had_met": {"chosen_mode": "rank", "chosen_alpha": 0.7, "n_va": n_hm, "logit_stats_va": st_hm},
        },
    }
    # Load blend subsets via internal loader with mismatched arrays -> must raise
    bad_arrays = tmp_path / "arrays_bad.npz"
    np.savez(bad_arrays, ch_id=ch_arr, fold=fold_arr, is_mc=is_mc_arr, w=w_arr * 2.0 + 1.0)
    from stage34.model_loader import _load_blend_subsets

    with pytest.raises(ValueError, match="validation stats mismatch"):
        _load_blend_subsets(
            arm_dir=arm_dir,
            fold_dir=f0,
            summary=summary,
            split="2ch",
            test_fold=0,
            va_fold=1,
            gbdt_fold_dir=tmp_path / "g_par" / "fold0",
            nn_fold_dir=tmp_path / "n_par" / "fold0",
            arrays_npz=bad_arrays,
        )

    subsets_ok, _ = _load_blend_subsets(
        arm_dir=arm_dir,
        fold_dir=f0,
        summary=summary,
        split="2ch",
        test_fold=0,
        va_fold=1,
        gbdt_fold_dir=tmp_path / "g_par" / "fold0",
        nn_fold_dir=tmp_path / "n_par" / "fold0",
        arrays_npz=arrays_p,
    )
    pred = ArmFoldPredictor(
        arm_name="blend_arm",
        arm_dir=arm_dir,
        fold_dir=f0,
        attempt_dir="fold0",
        test_fold=0,
        va_fold=1,
        family="blend",
        split="2ch",
        target_mode="binary",
        n_classes=1,
        filter_mode="raw_sym",
        converged=True,
        require_converged_overridden=False,
        jax_backend=None,
        cpu_neural_override=False,
        threads=1,
        eval_bs=4096,
        subsets=subsets_ok,
    )
    out = combine_blend_logits(
        pred,
        np.array([0, 1, 2], dtype=np.int8),
        np.array([1.0, 0.5, -0.5]),
        np.array([-0.2, 0.4, 0.8]),
    )
    assert out["class_logits"] is None
    assert out["sig_logit"].shape == (3,)
    assert np.all(np.isfinite(out["sig_logit"]))
    # Note: 2ch subsets are all_had_union (ch != 1) and had_met (ch == 1); verify ch=1 uses had_met
    # Re-verify subset key routing for ch=0 vs ch=1
    out2 = combine_blend_logits(pred, np.array([1, 2], dtype=np.int8), np.array([0.5, -0.5]), np.array([0.4, 0.8]))
    assert np.isclose(out2["sig_logit"][0], out["sig_logit"][1], atol=1e-12)
    assert np.isclose(out2["sig_logit"][1], out["sig_logit"][2], atol=1e-12)


def test_arrow_frame_vs_pandas_bitwise_parity() -> None:
    df = _make_synthetic_df(16, seed=99)
    tbl = pa.Table.from_pandas(df, preserve_index=False)
    af = ensure_feature_frame(tbl)

    X_pd, fn_pd = build_tabular_features(df)
    X_ar, fn_ar = build_tabular_features(af)
    assert fn_pd == fn_ar
    assert np.array_equal(X_pd, X_ar, equal_nan=True)

    t_pd = build_event_part_tensors(df)
    t_ar = build_event_part_tensors(af)
    for k in ("tok8", "m8", "is_fit8", "tok4", "m4", "ctx"):
        assert np.array_equal(t_pd[k], t_ar[k], equal_nan=True), f"Mismatch on {k}"

    assert not any(c.endswith("_tau2") for c in required_input_columns("blend"))


def test_ensure_empty_output_dir_refusal(tmp_path: Path) -> None:
    d = tmp_path / "out"
    d.mkdir()
    (d / "existing.txt").write_text("hi")
    with pytest.raises(FileExistsError, match="non-empty"):
        ensure_empty_output_dir(d)


def _write_synthetic_data_task(
    root: Path,
    task_id: int,
    df: pd.DataFrame,
    blinded_var: str,
    *,
    n_files_failed: int = 0,
    omit_arrow_meta: bool = False,
    lfns: list[str] | None = None,
    sample: str = "2024G_UParT_v6",
    rows_nominal_override: int | None = None,
) -> Path:
    (root / "parquet").mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    tag = f"task_{task_id:03d}_{sample}_c{task_id:02d}"
    pq_p = root / "parquet" / f"{tag}.parquet"
    tbl = pa.Table.from_pandas(df, preserve_index=False)
    if not omit_arrow_meta:
        meta = dict(tbl.schema.metadata or {})
        meta[b"blinded_variable"] = blinded_var.encode("utf-8")
        meta[b"data_row_filter"] = b"stage34_pool"
        tbl = tbl.replace_schema_metadata(meta)
    pq.write_table(tbl, pq_p, compression="zstd")
    use_lfns = list(lfns) if lfns is not None else [f"/store/data/synth/t{task_id:03d}_f{i:02d}.root" for i in range(10)]
    prov = [
        {
            "f_idx": idx,
            "lfn": lfn,
            "attempts": 1,
            "redirector": "root://synth.test/",
            "n_raw": len(df),
            "n_presel_nom": len(df),
            "n_written_nom": {blinded_var: len(df)},
        }
        for idx, lfn in enumerate(use_lfns)
    ]
    n_req = len(use_lfns)
    meta_js = {
        "skim_version": "v2",
        "blinded_variable": blinded_var,
        "data_row_filter": "stage34_pool",
        "task_id": task_id,
        "tag": tag,
        "kind": "data",
        "sample": sample,
        "process_class": "Data",
        "n_files_requested": n_req,
        "n_files_ok": n_req - n_files_failed,
        "n_files_failed": n_files_failed,
        "n_events_written_nom": len(df),
        "rows_by_key": {"nominal": len(df) if rows_nominal_override is None else int(rows_nominal_override)},
        "paths_by_key": {"nominal": str(pq_p)},
        "files_provenance": prov,
    }
    (root / "meta" / f"{tag}.json").write_text(json.dumps(meta_js, indent=2))
    return pq_p


def _write_synthetic_tasks_json(
    path: Path,
    task_specs: list[tuple[int, str, list[str]]],
) -> Path:
    all_lfns = [lfn for _, _, lfns in task_specs for lfn in lfns]
    sorted_sha = hashlib.sha256("\n".join(sorted(all_lfns)).encode("utf-8")).hexdigest()
    tasks = [
        {
            "task_id": int(tid),
            "kind": "data",
            "sample": sample,
            "process_class": "Data",
            "chunk_idx": int(tid),
            "n_chunks_sample": len(task_specs),
            "n_files_task": len(lfns),
            "files": list(lfns),
        }
        for tid, sample, lfns in task_specs
    ]
    payload = {
        "version": "synthetic_v26_data",
        "n_tasks": len(tasks),
        "n_files_total": len(all_lfns),
        "sorted_lfns_sha256": sorted_sha,
        "tasks": tasks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def test_data_blinding_lock_cross_window_outside_top4_and_merge(tmp_path: Path) -> None:
    # Build synthetic Data tasks 0 and 1 (blinded for m_sd, containing a row in OTHER variable's [50, 150] Pass window!)
    df0 = _make_synthetic_df(6, seed=1, is_mc=0)
    # Row 0: Pass_sb in m_sd (m_sd=35), inside m_reg_w2p window (m_reg=95) -> VALID for m_sd product!
    df0.loc[0, ["ak8_1_vsc", "fit_vsc"]] = 0.50
    df0.loc[0, ["ak8_1_m_sd", "fit_m_sd"]] = 35.0
    df0.loc[0, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 95.0
    # Row 1: Fail_near (0.05) inside window (m_sd=90) -> VALID
    df0.loc[1, ["ak8_1_vsc", "fit_vsc"]] = 0.05
    df0.loc[1, ["ak8_1_m_sd", "fit_m_sd"]] = 90.0
    df0.loc[1, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 180.0
    # Row 2: Fail_far (0.005)
    df0.loc[2, ["ak8_1_vsc", "fit_vsc"]] = 0.005
    df0.loc[2, ["ak8_1_m_sd", "fit_m_sd"]] = 200.0
    df0.loc[2, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 200.0
    # Row 3: fit_outside_top4 (n_ak8=5, n_ak8_cand=2, only 1 cand in top-4; stored fit_vsc=0.05 so not outside_pass)
    df0.loc[3, ["n_ak8", "n_ak8_cand"]] = [5, 2]
    df0.loc[3, "ak8_3_pt"] = 250.0
    df0.loc[3, "ak8_3_switched"] = 0
    df0.loc[3, "ak8_0_switched"] = 0
    df0.loc[3, ["ak8_1_switched", "ak8_2_switched", "ak8_3_switched"]] = 1
    df0.loc[3, "fit_vsc"] = 0.05
    # Rows 4-5: Fail_near
    df0.loc[4:5, ["ak8_1_vsc", "fit_vsc"]] = 0.04
    df0.loc[4:5, ["ak8_1_m_sd", "fit_m_sd"]] = 165.0
    df0.loc[4:5, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 165.0

    lfns0 = [f"/store/data/synth/t000_f{i:02d}.root" for i in range(4)]
    lfns1 = [f"/store/data/synth/t001_f{i:02d}.root" for i in range(4)]
    tasks_json = _write_synthetic_tasks_json(
        tmp_path / "tasks_synth.json",
        [(0, "2024G_UParT_v6", lfns0), (1, "2024G_UParT_v6", lfns1)],
    )

    msd_dir = tmp_path / "data_msd"
    _write_synthetic_data_task(msd_dir, 0, df0, "m_sd", lfns=lfns0)

    df1 = df0.iloc[:3].copy().reset_index(drop=True)
    _write_synthetic_data_task(msd_dir, 1, df1, "m_sd", lfns=lfns1)

    tasks = discover_complete_data_tasks(msd_dir, "m_sd", tasks_json)
    assert [t.task_id for t in tasks] == [0, 1]

    # Mismatched product check: reading m_sd dir as m_reg_w2p MUST raise ValueError
    with pytest.raises(ValueError, match="BLINDING LOCK MISMATCH"):
        build_data_prepass(msd_dir, "m_reg_w2p", tmp_path / "bad_out", tasks_json)

    # Missing Arrow metadata check
    no_meta_tasks_json = _write_synthetic_tasks_json(
        tmp_path / "tasks_nometa.json",
        [(0, "2024G_UParT_v6", lfns0)],
    )
    no_meta_dir = tmp_path / "data_nometa"
    _write_synthetic_data_task(no_meta_dir, 0, df1, "m_sd", omit_arrow_meta=True, lfns=lfns0)
    with pytest.raises(ValueError, match="missing required Arrow metadata"):
        discover_complete_data_tasks(no_meta_dir, "m_sd", no_meta_tasks_json)

    # Combined pre-pass vs split shards + merge
    comb = build_data_prepass(msd_dir, "m_sd", tmp_path / "pre_comb", tasks_json)
    assert comb["totals"]["n_pass_sb"] == 2
    assert comb["totals"]["n_pass_win"] == 0
    assert comb["totals"]["n_fit_outside_top4"] == 1
    assert comb["totals"]["n_fail_near"] == 4
    assert comb["totals"]["n_fail_far"] == 2
    assert comb["tasks_manifest"]["path"] == str(tasks_json.resolve())
    assert comb["tasks_manifest"]["n_tasks"] == 2
    assert comb["tasks_manifest"]["product_dir"] == str(msd_dir.resolve())
    assert len(comb["tasks_manifest"]["sha256"]) == 64

    sh0_man = build_data_prepass(msd_dir, "m_sd", tmp_path / "sh0", tasks_json, task_ids=[0])
    sh1_man = build_data_prepass(msd_dir, "m_sd", tmp_path / "sh1", tasks_json, task_ids=[1])
    assert sh0_man["processed_task_ids"] == [0]
    assert sh1_man["processed_task_ids"] == [1]

    # Incomplete shard merge MUST fail loudly
    with pytest.raises(RuntimeError, match="incomplete/mismatched"):
        merge_data_prepass_shards([tmp_path / "sh0"], "m_sd", tmp_path / "inc_out", tasks_json)

    merged = merge_data_prepass_shards([tmp_path / "sh0", tmp_path / "sh1"], "m_sd", tmp_path / "merged", tasks_json)
    assert merged["totals"] == comb["totals"]
    assert merged["processed_task_ids"] == [0, 1]
    assert merged["tasks_manifest"]["sha256"] == comb["tasks_manifest"]["sha256"]
    with np.load(comb["fail_hists_npz"]) as zc, np.load(merged["fail_hists_npz"]) as zm:
        assert np.array_equal(zc["fail_near_counts"], zm["fail_near_counts"])
        assert np.array_equal(zc["fail_far_counts"], zm["fail_far_counts"])

    # Duplicate task_id merge refusal
    with pytest.raises(ValueError, match="Duplicate task_ids"):
        merge_data_prepass_shards([tmp_path / "sh0", tmp_path / "sh0"], "m_sd", tmp_path / "dup_out", tasks_json)

    # Scoring Pass_sb with wrong fit_var must refuse
    arm_dir = tmp_path / "xgb_arm"
    (arm_dir / "fold0").mkdir(parents=True)
    mdl_p = arm_dir / "fold0" / "union.json"
    _train_tiny_xgb(mdl_p, n_classes=1)
    np.savez(arm_dir / "fold0" / "preds.npz", te_idx=np.array([0]))
    (arm_dir / "fold0" / "summary.json").write_text(
        json.dumps(
            {
                "arm": "xgb_arm",
                "family": "xgb",
                "split": "1ch",
                "target_mode": "binary",
                "n_tabular_features": 160,
                "test_fold": 0,
                "va_fold": 1,
                "converged": True,
                "subsets": {
                    "union": {
                        "model_path": str(mdl_p),
                        "best_iter": 1,
                        "converged": True,
                        "prior_correction": {"offsets_list": [0.0]},
                    }
                },
            }
        )
    )
    with pytest.raises(ValueError, match="BLINDING LOCK MISMATCH"):
        score_data_pass_sb(arm_dir, tmp_path / "pre_comb", "m_reg_w2p", tmp_path / "sc_bad", folds=[0, 1, 2, 3, 4])

    # Active-window violation must fail loudly
    bad_win_tasks_json = _write_synthetic_tasks_json(
        tmp_path / "tasks_bad_win.json",
        [(0, "2024G_UParT_v6", lfns0)],
    )
    bad_win_dir = tmp_path / "bad_win"
    df_bad = df1.copy()
    df_bad.loc[0, ["ak8_1_vsc", "fit_vsc"]] = 0.50
    df_bad.loc[0, ["ak8_1_m_sd", "fit_m_sd"]] = 85.0
    _write_synthetic_data_task(bad_win_dir, 0, df_bad, "m_sd", lfns=lfns0)
    with pytest.raises(AssertionError, match="BLINDING VIOLATION"):
        build_data_prepass(bad_win_dir, "m_sd", tmp_path / "bad_win_out", bad_win_tasks_json)


def test_strict_data_task_discovery_g1b03(tmp_path: Path) -> None:
    """G1b-03: strict Data discovery passes when complete and fails loudly on every violation."""
    df_ok = _make_synthetic_df(4, seed=7, is_mc=0)
    df_ok.loc[:, ["ak8_1_vsc", "fit_vsc"]] = 0.04
    df_ok.loc[:, ["ak8_1_m_sd", "fit_m_sd"]] = 170.0
    df_ok.loc[:, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 170.0

    specs = [
        (0, "2024G_UParT_v6", [f"/store/data/g1b03/t000_f{i:02d}.root" for i in range(3)]),
        (1, "2024G_UParT_v6", [f"/store/data/g1b03/t001_f{i:02d}.root" for i in range(3)]),
        (2, "2024G_UParT_v6", [f"/store/data/g1b03/t002_f{i:02d}.root" for i in range(3)]),
    ]
    tasks_json = _write_synthetic_tasks_json(tmp_path / "tasks_g1b03.json", specs)

    # (a) All tasks complete -> passes
    dir_a = tmp_path / "case_a_complete"
    for tid, sample, lfns in specs:
        _write_synthetic_data_task(dir_a, tid, df_ok, "m_sd", lfns=lfns, sample=sample)
    got_a = discover_complete_data_tasks(dir_a, "m_sd", tasks_json)
    assert [t.task_id for t in got_a] == [0, 1, 2]

    # (b) One task missing -> raises naming task 1
    dir_b = tmp_path / "case_b_missing"
    for tid, sample, lfns in specs:
        if tid != 1:
            _write_synthetic_data_task(dir_b, tid, df_ok, "m_sd", lfns=lfns, sample=sample)
    with pytest.raises(RuntimeError, match="task 1"):
        discover_complete_data_tasks(dir_b, "m_sd", tasks_json)

    # (c) One task with a failed file -> raises naming task 2
    dir_c = tmp_path / "case_c_failed_file"
    for tid, sample, lfns in specs:
        _write_synthetic_data_task(
            dir_c, tid, df_ok, "m_sd", n_files_failed=(1 if tid == 2 else 0), lfns=lfns, sample=sample
        )
    with pytest.raises(RuntimeError, match="task 2"):
        discover_complete_data_tasks(dir_c, "m_sd", tasks_json)

    # (d) One task with a row-count mismatch -> raises naming task 1
    dir_d = tmp_path / "case_d_row_mismatch"
    for tid, sample, lfns in specs:
        _write_synthetic_data_task(
            dir_d,
            tid,
            df_ok,
            "m_sd",
            lfns=lfns,
            sample=sample,
            rows_nominal_override=(len(df_ok) + 5 if tid == 1 else None),
        )
    with pytest.raises(RuntimeError, match="task 1"):
        discover_complete_data_tasks(dir_d, "m_sd", tasks_json)

    # (e) Unexpected extra task on disk -> raises naming task 99
    dir_e = tmp_path / "case_e_extra_task"
    for tid, sample, lfns in specs:
        _write_synthetic_data_task(dir_e, tid, df_ok, "m_sd", lfns=lfns, sample=sample)
    _write_synthetic_data_task(
        dir_e, 99, df_ok, "m_sd", lfns=[f"/store/data/g1b03/t099_f{i:02d}.root" for i in range(3)]
    )
    with pytest.raises(RuntimeError, match="task 99"):
        discover_complete_data_tasks(dir_e, "m_sd", tasks_json)

    # (f) Ownership mismatch (wrong sample + wrong LFN on task 0) -> raises naming task 0 and sorted_lfns_sha256
    dir_f = tmp_path / "case_f_ownership"
    for tid, sample, lfns in specs:
        if tid == 0:
            _write_synthetic_data_task(
                dir_f,
                tid,
                df_ok,
                "m_sd",
                lfns=[f"/store/data/wrong/t000_f{i:02d}.root" for i in range(3)],
                sample="2024F_wrong",
            )
        else:
            _write_synthetic_data_task(dir_f, tid, df_ok, "m_sd", lfns=lfns, sample=sample)
    with pytest.raises(RuntimeError, match=r"(?s)task 0.*sorted_lfns_sha256"):
        discover_complete_data_tasks(dir_f, "m_sd", tasks_json)

    # (g) Multiple errors aggregated into one exception (task 1 missing + task 2 failed file)
    dir_g = tmp_path / "case_g_multi"
    _write_synthetic_data_task(dir_g, 0, df_ok, "m_sd", lfns=specs[0][2], sample=specs[0][1])
    _write_synthetic_data_task(dir_g, 2, df_ok, "m_sd", n_files_failed=1, lfns=specs[2][2], sample=specs[2][1])
    with pytest.raises(RuntimeError, match=r"(?s)task 1.*task 2"):
        discover_complete_data_tasks(dir_g, "m_sd", tasks_json)


def test_real_data_products_strict_discovery_270() -> None:
    """Verify strict metadata-only discovery returns all 270/270 tasks on both real Data products."""
    if not (DATA_MSD_DIR.is_dir() and DATA_MREG_DIR.is_dir() and DATA_TASKS_JSON.is_file()):
        pytest.skip("Real full-2024G Data products or manifest not available")
    msd_tasks = discover_complete_data_tasks(DATA_MSD_DIR, "m_sd", DATA_TASKS_JSON)
    mreg_tasks = discover_complete_data_tasks(DATA_MREG_DIR, "m_reg_w2p", DATA_TASKS_JSON)
    assert len(msd_tasks) == 270
    assert len(mreg_tasks) == 270
    assert [t.task_id for t in msd_tasks] == list(range(270))
    assert [t.task_id for t in mreg_tasks] == list(range(270))


def test_mc_cache_binning_and_weights(tmp_path: Path) -> None:
    edges = np.array([20.0, 49.99, 50.0, 150.0, 150.01, 250.0])
    assert list(mass_to_bin(edges)) == [0, 2, 3, 13, 13, 22]

    # Build tiny synthetic prod_out + xgb arm
    prod_out = tmp_path / "prod_out"
    (prod_out / "meta").mkdir(parents=True)
    (prod_out / "parquet").mkdir(parents=True)
    (prod_out / "parquet_vars" / "jes_up").mkdir(parents=True)

    df_mc = _make_synthetic_df(10, seed=5, is_mc=1)
    # Mix Pass (vsc>=0.10), Fail_near (0.05), Fail_far (0.005), and out-of-mass row (15.0)
    df_mc.loc[0:3, ["ak8_1_vsc", "fit_vsc"]] = 0.50
    df_mc.loc[4:6, ["ak8_1_vsc", "fit_vsc"]] = 0.05
    df_mc.loc[7:8, ["ak8_1_vsc", "fit_vsc"]] = 0.005
    df_mc.loc[9, ["ak8_1_m_sd", "fit_m_sd"]] = 15.0  # excluded from pool

    nom_pq = prod_out / "parquet" / "task_000_www_c00.parquet"
    pq.write_table(pa.Table.from_pandas(df_mc, preserve_index=False), nom_pq)
    df_jes = df_mc.drop(columns=["pu_ratio_up", "pu_ratio_down", "gen_mult_bucket", "is_mc", "luminosityBlock", "run"])
    jes_pq = prod_out / "parquet_vars" / "jes_up" / "task_000_www_c00.parquet"
    pq.write_table(pa.Table.from_pandas(df_jes, preserve_index=False), jes_pq)

    scale = 255.8 * 232.8 / 100.0
    (prod_out / "sample_norm.json").write_text(
        json.dumps({"www": {"sample": "www", "process_class": "VVV", "xsec_fb": 232.8, "sum_genw_processed": 100.0, "weight_255_scale": scale}})
    )
    (prod_out / "meta" / "task_000_www_c00.json").write_text(
        json.dumps(
            {
                "task_id": 0,
                "tag": "task_000_www_c00",
                "kind": "mc",
                "sample": "www",
                "process_class": "VVV",
                "run_jet_variations": True,
                "n_files_requested": 1,
                "n_files_ok": 1,
                "n_files_failed": 0,
                "paths_by_key": {"nominal": str(nom_pq), "jes_up": str(jes_pq)},
            }
        )
    )

    arm_dir = tmp_path / "xgb_arm"
    (arm_dir / "fold0").mkdir(parents=True)
    mdl_p = arm_dir / "fold0" / "union.json"
    _train_tiny_xgb(mdl_p, n_classes=1)
    np.savez(arm_dir / "fold0" / "preds.npz", te_idx=np.array([0]))
    (arm_dir / "fold0" / "summary.json").write_text(
        json.dumps(
            {
                "arm": "xgb_arm",
                "family": "xgb",
                "split": "1ch",
                "target_mode": "binary",
                "n_tabular_features": 160,
                "test_fold": 0,
                "va_fold": 1,
                "converged": True,
                "subsets": {
                    "union": {
                        "model_path": str(mdl_p),
                        "best_iter": 1,
                        "converged": True,
                        "prior_correction": {"offsets_list": [0.0]},
                    }
                },
            }
        )
    )

    out_mc = tmp_path / "mc_cache"
    man = build_mc_cache(
        arm_dir,
        out_mc,
        prod_out=prod_out,
        variations=("nominal", "jes_up"),
        folds=(0,),
    )
    tbl_nom = pq.read_table(out_mc / "mc_nominal.parquet")
    assert "pu_ratio_up" in tbl_nom.column_names
    tbl_jes = pq.read_table(out_mc / "mc_jes_up.parquet")
    assert "pu_ratio_up" not in tbl_jes.column_names
    assert tbl_nom.num_rows == int(np.sum(df_mc.loc[0:3, "fold"] == 0))
    w_exp = df_mc.loc[0:3, "gen_weight_pu"].to_numpy()[df_mc.loc[0:3, "fold"].to_numpy() == 0] * scale
    np.testing.assert_allclose(tbl_nom["w_255"].to_numpy(), w_exp, rtol=1e-12)
    np.testing.assert_allclose(tbl_nom["w_base_sq"].to_numpy(), w_exp ** 2, rtol=1e-12)
    with np.load(out_mc / "mc_fail_hists_nominal.npz") as zf:
        assert zf["fail_near_msd_counts"].shape == (1, 5, 5, N_MASS_BINS)
        assert int(zf["fail_near_msd_counts"].sum()) == 3
        assert int(zf["fail_far_msd_counts"].sum()) == 2
    assert man["variation_reports"]["nominal"]["all5_folds_yields"]["Pass"]["VVV"]["total_counts"] == 4
