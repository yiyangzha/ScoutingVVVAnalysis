"""Unit tests for Stage 3-4 Part 2a (`templates_v26.py`, `v26_diffopt_fit.py`, `v26_combine_eval.py`,
and `score_cache_builder.py` dev-single-model / shard-merge extensions).

Runnable both via `ml_jax` directly (`JAX_PLATFORMS=cpu python -Bu stage34/test_stage34_part2a.py`)
and via `pytest` in `vvv_py` (non-JAX tests run directly; JAX tests skip gracefully if JAX is absent).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
from contextlib import contextmanager
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import pytest
    _SkipTest: type[BaseException] = pytest.skip.Exception
except ImportError:
    class _SkipTest(Exception):
        pass

    class _PytestShim:
        @staticmethod
        def skip(msg: str = "") -> None:
            raise _SkipTest(msg)

        @staticmethod
        @contextmanager
        def raises(exc_type: type[BaseException] | tuple[type[BaseException], ...], match: str | None = None):
            try:
                yield
            except exc_type as exc:
                if match is not None and not re.search(match, str(exc)):
                    raise AssertionError(f"Regex {match!r} did not match {str(exc)!r}") from exc
                return
            except BaseException as exc:
                raise AssertionError(f"Expected {exc_type}, got {type(exc).__name__}: {exc}") from exc
            raise AssertionError(f"Expected exception {exc_type} was not raised")

    pytest = _PytestShim()  # type: ignore[assignment]

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_SRC), str(_WORK_DIR), str(_WORK_DIR / "ml")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from locations import DATA_DIR  # noqa: E402
from vvv.stats import datacards as ref_datacards  # noqa: E402
from vvv.stats import systematics as ref_systs  # noqa: E402
from stage34 import score_cache_builder as scb  # noqa: E402
from stage34 import templates_v26 as tpl  # noqa: E402
from stage34 import v26_combine_eval as ceval  # noqa: E402

try:
    import jax  # noqa: F401
    from stage34 import v26_diffopt_fit as dopt  # noqa: E402
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


# --------------------------------------------------------------------------- Synthetic Builders


_SAMPLE_DEFS = [
    ("www", "VVV", 232.8, False),
    ("wzz", "VVV", 55.6, True),
    ("ttbar_had", "Top", 380000.0, True),
    ("WWto4Q", "VV", 54820.0, True),
    ("wjets_ht400to600", "VJets", 95000.0, True),
    ("qcd_ht600to800", "QCD", 1800000.0, False),
]


def _write_synthetic_stage34_universe(
    root: Path,
    *,
    fit_var: str = "m_sd",
    seed: int = 2026,
    n_pass_per_sample: int = 12000,
    n_data_pass_sb: int = 12000,
    dev_single_model: bool = True,
    n_data_tasks: int = 2,
    omit_theory_for_first: bool = False,
) -> dict[str, Path]:
    """Create a complete self-consistent synthetic MC + theory + Data cache under `root`."""
    rng = np.random.default_rng(seed)
    prod_out = root / "prod_out"
    (prod_out / "meta").mkdir(parents=True, exist_ok=True)
    (prod_out / "parquet_theory").mkdir(parents=True, exist_ok=True)

    mc_cache = root / "mc_cache"
    mc_cache.mkdir(parents=True, exist_ok=True)

    sample_names = sorted(s for s, _, _, _ in _SAMPLE_DEFS)
    samp_info = {s: (pc, xs, ha) for s, pc, xs, ha in _SAMPLE_DEFS}
    sample_norm = {
        s: {
            "sample": s,
            "process_class": samp_info[s][0],
            "xsec_fb": samp_info[s][1],
            "sum_genw_processed": 1000.0,
            "weight_255_scale": 255.8 * samp_info[s][1] / 1000.0,
        }
        for s in sample_names
    }
    (prod_out / "sample_norm.json").write_text(json.dumps(sample_norm, indent=2))
    proc_ids_by_sample = [scb.MC_GROUP_TO_ID[sample_norm[s]["process_class"]] for s in sample_names]

    # Build nominal + 8 jet variations MC Parquets and Fail histograms
    n_samples = len(sample_names)
    task_ids = list(range(n_samples))

    for var_name in scb.ALL_MC_VARIATIONS:
        is_nom = var_name == "nominal"
        rows_dict: dict[str, list[np.ndarray]] = {
            "sig_logit": [],
            "sig_score": [],
            "m_sd": [],
            "m_reg": [],
            "m_sd_bin": [],
            "m_reg_bin": [],
            "fit_vsc": [],
            "w_255": [],
            "w_base_sq": [],
            "fold": [],
            "ch_id": [],
            "proc_id": [],
            "sample_id": [],
            "task_id": [],
            "row_idx": [],
            "event": [],
        }
        if is_nom:
            rows_dict["pu_ratio_up"] = []
            rows_dict["pu_ratio_down"] = []
            rows_dict["gen_mult_bucket"] = []

        sb_y = np.zeros((n_samples, scb.N_FAIL_SUBBANDS, 5, 5, tpl.N_MASS_BINS), dtype=np.float64)
        sb_v = np.zeros((n_samples, scb.N_FAIL_SUBBANDS, 5, 5, tpl.N_MASS_BINS), dtype=np.float64)
        sb_cnt = np.zeros((n_samples, scb.N_FAIL_SUBBANDS, 5, 5, tpl.N_MASS_BINS), dtype=np.int64)
        pu_up_sb = np.zeros((n_samples, scb.N_FAIL_SUBBANDS, 5, 5, tpl.N_MASS_BINS), dtype=np.float64)
        pu_dn_sb = np.zeros((n_samples, scb.N_FAIL_SUBBANDS, 5, 5, tpl.N_MASS_BINS), dtype=np.float64)
        sb_cnt_vals = [40, 8, 6, 6, 5]
        sb_y_fracs = [1.50, 0.35, 0.25, 0.22, 0.18]  # sum(1..4) == 1.00; band 0 == 1.50

        for tid, sname in enumerate(sample_names):
            pc, _, has_alphas = samp_info[sname]
            pid = scb.MC_GROUP_TO_ID[pc]
            n = n_pass_per_sample
            ev = np.arange(tid * 100_000, tid * 100_000 + n, dtype=np.int64)
            fold = (ev % 5).astype(np.int8)
            # Channel 0,2,3,4 -> all_had_union; Channel 1 -> had_met_guarded
            ch = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.18, 0.34, 0.16, 0.16, 0.16]).astype(np.int8)

            if pc in ("VVV", "VH"):
                sig_lg = rng.normal(0.8, 1.2, size=n)
                m_val = np.clip(rng.normal(85.0, 14.0, size=n), 21.0, 249.0)
                w_base = rng.uniform(0.02, 0.08, size=n)
            elif pc == "QCD":
                sig_lg = rng.normal(-0.4, 1.2, size=n)
                m_val = rng.uniform(21.0, 249.0, size=n)
                w_base = rng.uniform(0.4, 1.2, size=n)
            else:
                sig_lg = rng.normal(-0.2, 1.2, size=n)
                m_val = rng.uniform(21.0, 249.0, size=n)
                w_base = rng.uniform(0.08, 0.3, size=n)

            # Jet var perturbation
            if var_name == "jes_up":
                w_base = w_base * 1.04
                sig_lg = sig_lg + 0.05
            elif var_name == "jes_down":
                w_base = w_base * 0.96
                sig_lg = sig_lg - 0.05
            elif var_name == "jer_up":
                w_base = w_base * 1.02
            elif var_name == "jer_down":
                w_base = w_base * 0.98
            elif var_name == "jms_up":
                m_val = np.clip(m_val * 1.02, 21.0, 249.0)
            elif var_name == "jms_down":
                m_val = np.clip(m_val * 0.98, 21.0, 249.0)
            elif var_name == "jmr_up":
                w_base = w_base * 1.01

            gwp = w_base / sample_norm[sname]["weight_255_scale"]
            m_bin = scb.mass_to_bin(m_val)
            rows_dict["sig_logit"].append(sig_lg.astype(np.float64))
            rows_dict["sig_score"].append((1.0 / (1.0 + np.exp(-sig_lg))).astype(np.float32))
            rows_dict["m_sd"].append(m_val.astype(np.float32))
            rows_dict["m_reg"].append(m_val.astype(np.float32))
            rows_dict["m_sd_bin"].append(m_bin.astype(np.int8))
            rows_dict["m_reg_bin"].append(m_bin.astype(np.int8))
            rows_dict["fit_vsc"].append(rng.uniform(0.11, 0.95, size=n).astype(np.float32))
            rows_dict["w_255"].append(w_base.astype(np.float64))
            rows_dict["w_base_sq"].append((w_base ** 2).astype(np.float64))
            rows_dict["fold"].append(fold)
            rows_dict["ch_id"].append(ch)
            rows_dict["proc_id"].append(np.full(n, pid, dtype=np.int8))
            rows_dict["sample_id"].append(np.full(n, tid, dtype=np.int16))
            rows_dict["task_id"].append(np.full(n, tid, dtype=np.int16))
            rows_dict["row_idx"].append(np.arange(n, dtype=np.int32))
            rows_dict["event"].append(ev)

            if is_nom:
                pu_u = rng.uniform(0.97, 1.03, size=n).astype(np.float32)
                pu_d = rng.uniform(0.97, 1.03, size=n).astype(np.float32)
                rows_dict["pu_ratio_up"].append(pu_u)
                rows_dict["pu_ratio_down"].append(pu_d)
                rows_dict["gen_mult_bucket"].append(np.zeros(n, dtype=np.int8))

                # Write theory parquet and meta JSON
                th_path = prod_out / "parquet_theory" / f"task_{tid:03d}_{sname}_c00.parquet"
                th_cols: dict[str, Any] = {
                    "event": ev,
                    "gen_weight_pu": gwp.astype(np.float64),
                }
                for m_i in range(9):
                    th_cols[f"weight_scale_{m_i}"] = (1.0 + 0.01 * (m_i - 4)).__float__() * np.ones(n, dtype=np.float32)
                for m_i in range(4):
                    th_cols[f"weight_ps_{m_i}"] = rng.uniform(0.98, 1.02, size=n).astype(np.float32)
                th_cols["weight_pdf_0"] = np.ones(n, dtype=np.float32)
                for m_i in range(1, 101):
                    th_cols[f"weight_pdf_{m_i}"] = (1.0 + rng.normal(0.0, 0.002, size=n)).astype(np.float32)
                if has_alphas:
                    th_cols["weight_alphas_0"] = np.full(n, 0.99, dtype=np.float32)
                    th_cols["weight_alphas_1"] = np.full(n, 1.01, dtype=np.float32)

                if not (omit_theory_for_first and tid == 0):
                    pq.write_table(pa.table(th_cols), th_path)

                (prod_out / "meta" / f"task_{tid:03d}_{sname}_c00.json").write_text(
                    json.dumps(
                        {
                            "task_id": tid,
                            "tag": f"task_{tid:03d}_{sname}_c00",
                            "kind": "mc",
                            "sample": sname,
                            "process_class": pc,
                            "n_files_requested": 1,
                            "n_files_ok": 1,
                            "n_files_failed": 0,
                            "paths_by_key": {} if (omit_theory_for_first and tid == 0) else {"theory": str(th_path)},
                        }
                    )
                )

            # Populate 5-subband Fail histograms smoothly across all 23 mass bins & 5 folds
            base_fail = 30.0 if pc == "QCD" else (2.0 if pc in ("Top", "VJets") else 0.3)
            for c_i in range(5):
                for f_i in range(5):
                    for j_i in range(tpl.N_MASS_BINS):
                        y_ij = base_fail * (1.0 + 0.01 * (j_i - 10))
                        for sb_i in range(scb.N_FAIL_SUBBANDS):
                            ysb = y_ij * sb_y_fracs[sb_i]
                            sb_cnt[tid, sb_i, c_i, f_i, j_i] = sb_cnt_vals[sb_i]
                            sb_y[tid, sb_i, c_i, f_i, j_i] = ysb
                            sb_v[tid, sb_i, c_i, f_i, j_i] = ysb * 0.2
                            if is_nom:
                                pu_up_sb[tid, sb_i, c_i, f_i, j_i] = ysb * 1.01
                                pu_dn_sb[tid, sb_i, c_i, f_i, j_i] = ysb * 0.99

        fn_cnt = sb_cnt[:, 1:].sum(axis=1)
        fn_y = sb_y[:, 1:].sum(axis=1)
        fn_v = sb_v[:, 1:].sum(axis=1)
        ff_cnt = sb_cnt[:, 0]
        ff_y = sb_y[:, 0]
        ff_v = sb_v[:, 0]
        tbl_mc = pa.table({k: np.concatenate(v) for k, v in rows_dict.items()})
        pq.write_table(tbl_mc, mc_cache / f"mc_{var_name}.parquet")
        npz_kw = {
            "sample_names": np.array(sample_names),
            "proc_ids_by_sample": np.array(proc_ids_by_sample, dtype=np.int8),
            "fail_subband_edges": np.array(scb.FAIL_SUBBAND_EDGES, dtype=np.float64),
            "fail_subbands_msd_counts": sb_cnt,
            "fail_subbands_msd_yield_w": sb_y,
            "fail_subbands_msd_var_w2": sb_v,
            "fail_subbands_mreg_counts": sb_cnt,
            "fail_subbands_mreg_yield_w": sb_y,
            "fail_subbands_mreg_var_w2": sb_v,
            "fail_near_msd_counts": fn_cnt,
            "fail_near_msd_yield_w": fn_y,
            "fail_near_msd_var_w2": fn_v,
            "fail_near_mreg_counts": fn_cnt,
            "fail_near_mreg_yield_w": fn_y,
            "fail_near_mreg_var_w2": fn_v,
            "fail_far_msd_counts": ff_cnt,
            "fail_far_msd_yield_w": ff_y,
            "fail_far_msd_var_w2": ff_v,
            "fail_far_mreg_counts": ff_cnt,
            "fail_far_mreg_yield_w": ff_y,
            "fail_far_mreg_var_w2": ff_v,
        }
        if is_nom:
            npz_kw.update(
                {
                    "fail_subbands_msd_yield_pu_up": pu_up_sb,
                    "fail_subbands_msd_yield_pu_down": pu_dn_sb,
                    "fail_subbands_mreg_yield_pu_up": pu_up_sb,
                    "fail_subbands_mreg_yield_pu_down": pu_dn_sb,
                    "fail_near_msd_yield_pu_up": pu_up_sb[:, 1:].sum(axis=1),
                    "fail_near_msd_yield_pu_down": pu_dn_sb[:, 1:].sum(axis=1),
                    "fail_far_msd_yield_pu_up": pu_up_sb[:, 0],
                    "fail_far_msd_yield_pu_down": pu_dn_sb[:, 0],
                    "fail_near_mreg_yield_pu_up": pu_up_sb[:, 1:].sum(axis=1),
                    "fail_near_mreg_yield_pu_down": pu_dn_sb[:, 1:].sum(axis=1),
                    "fail_far_mreg_yield_pu_up": pu_up_sb[:, 0],
                    "fail_far_mreg_yield_pu_down": pu_dn_sb[:, 0],
                }
            )
        np.savez(mc_cache / f"mc_fail_hists_{var_name}.npz", **npz_kw)

    mc_mf = {
        "cache_type": "mc_score_cache",
        "arm": "syn_arm",
        "family": "epart",
        "split": "2ch",
        "target_mode": "binary",
        "n_classes": 1,
        "filter_mode": "raw_sym",
        "selected_folds": [0, 1, 2, 3, 4],
        "require_converged": not dev_single_model,
        "dev_single_model_all_folds": dev_single_model,
        "dev_single_model_fold": 0 if dev_single_model else None,
        "any_require_converged_overridden": dev_single_model,
        "prod_out": str(prod_out),
        "processed_task_ids": task_ids,
        "variations": list(scb.ALL_MC_VARIATIONS),
        "parquet_paths_by_var": {v: [str(mc_cache / f"mc_{v}.parquet")] for v in scb.ALL_MC_VARIATIONS},
        "fail_hists_by_var": {v: str(mc_cache / f"mc_fail_hists_{v}.npz") for v in scb.ALL_MC_VARIATIONS},
        "sample_names": sample_names,
        "proc_ids_by_sample": proc_ids_by_sample,
        "fail_subband_edges": list(scb.FAIL_SUBBAND_EDGES),
    }
    (mc_cache / "mc_cache_manifest.json").write_text(json.dumps(mc_mf, indent=2))

    # Build Data prepass & scored caches
    data_raw_dir = root / f"prod_out_data_{fit_var}"
    (data_raw_dir / "meta").mkdir(parents=True, exist_ok=True)
    for dtid in range(n_data_tasks):
        (data_raw_dir / "meta" / f"task_{dtid:03d}_2024G_UParT_v6_c{dtid:02d}.json").write_text(
            json.dumps({"task_id": dtid, "n_files_ok": 200, "n_files_requested": 200, "n_files_failed": 0})
        )

    data_pre = root / f"data_prepass_{fit_var}"
    data_pre.mkdir(parents=True, exist_ok=True)
    # Sideband-only masses: [22, 48] U [152, 248]
    n_sb = n_data_pass_sb
    half = n_sb // 2
    m_sb = np.concatenate([rng.uniform(21.0, 49.0, size=half), rng.uniform(151.0, 249.0, size=n_sb - half)])
    rng.shuffle(m_sb)
    s_d = rng.normal(-0.4, 1.2, size=n_sb)
    ev_d = np.arange(1, n_sb + 1, dtype=np.int64)
    fl_d = (ev_d % 5).astype(np.int8)
    ch_d = rng.choice([0, 1, 2, 3, 4], size=n_sb).astype(np.int8)
    mb_d = scb.mass_to_bin(m_sb).astype(np.int8)
    data_tbl = pa.table(
        {
            "sig_logit": s_d.astype(np.float64),
            "sig_score": (1.0 / (1.0 + np.exp(-s_d))).astype(np.float32),
            "m_sd": m_sb.astype(np.float32),
            "m_reg": m_sb.astype(np.float32),
            "m_sd_bin": mb_d,
            "m_reg_bin": mb_d,
            "fit_vsc": rng.uniform(0.11, 0.8, size=n_sb).astype(np.float32),
            "fold": fl_d,
            "ch_id": ch_d,
            "task_id": np.zeros(n_sb, dtype=np.int16),
            "event": ev_d,
        },
        schema=pa.schema(
            [
                pa.field("sig_logit", pa.float64()),
                pa.field("sig_score", pa.float32()),
                pa.field("m_sd", pa.float32()),
                pa.field("m_reg", pa.float32()),
                pa.field("m_sd_bin", pa.int8()),
                pa.field("m_reg_bin", pa.int8()),
                pa.field("fit_vsc", pa.float32()),
                pa.field("fold", pa.int8()),
                pa.field("ch_id", pa.int8()),
                pa.field("task_id", pa.int16()),
                pa.field("event", pa.int64()),
            ],
            metadata={b"blinded_variable": fit_var.encode("utf-8"), b"stage34_cache_type": b"data_pass_sb_scored"},
        ),
    )
    data_sco = root / f"data_scored_{fit_var}"
    data_sco.mkdir(parents=True, exist_ok=True)
    d_pq = data_sco / f"data_pass_sb_scored_{fit_var}.parquet"
    pq.write_table(data_tbl, d_pq)

    d_sb_cnt = np.zeros((scb.N_FAIL_SUBBANDS, 5, 5, tpl.N_MASS_BINS), dtype=np.int64)
    for sb_i, val in enumerate((80, 12, 10, 9, 9)):
        d_sb_cnt[sb_i] = val
    d_sb_y = d_sb_cnt.astype(np.float64)
    d_fn_cnt = d_sb_cnt[1:].sum(axis=0)
    d_ff_cnt = d_sb_cnt[0]
    d_fn_y = d_sb_y[1:].sum(axis=0)
    d_ff_y = d_sb_y[0]
    np.savez(
        data_pre / f"data_fail_hists_{fit_var}.npz",
        fail_subband_edges=np.array(scb.FAIL_SUBBAND_EDGES, dtype=np.float64),
        fail_subbands_counts=d_sb_cnt,
        fail_subbands_yield_raw=d_sb_y,
        fail_subbands_var_raw=d_sb_y,
        fail_near_counts=d_fn_cnt,
        fail_far_counts=d_ff_cnt,
        pass_sb_counts=np.zeros((5, 5, tpl.N_MASS_BINS), dtype=np.int64),
        fail_near_yield_raw=d_fn_y,
        fail_near_var_raw=d_fn_y,
        fail_far_yield_raw=d_ff_y,
        fail_far_var_raw=d_ff_y,
    )
    pre_mf = {
        "cache_type": "data_prepass",
        "blinded_variable": fit_var,
        "data_dir": str(data_raw_dir),
        "expected_total_tasks": 270,
        "processed_task_ids": list(range(n_data_tasks)),
        "is_complete_all_tasks": n_data_tasks == 270,
        "fail_subband_edges": list(scb.FAIL_SUBBAND_EDGES),
        "fail_hists_npz": str(data_pre / f"data_fail_hists_{fit_var}.npz"),
        "lumi_scaling": None if n_data_tasks != 270 else {"data_lumi_fb": 27.5176, "data_scale_255": 255.8 / 27.5176},
        "tasks": [{"task_id": dtid, "tag": f"task_{dtid:03d}_2024G_UParT_v6_c{dtid:02d}"} for dtid in range(n_data_tasks)],
    }
    (data_pre / "data_prepass_manifest.json").write_text(json.dumps(pre_mf, indent=2))
    sco_mf = {
        "cache_type": "data_pass_sb_scored",
        "blinded_variable": fit_var,
        "arm": "syn_arm",
        "require_converged": not dev_single_model,
        "dev_single_model_all_folds": dev_single_model,
        "dev_single_model_fold": 0 if dev_single_model else None,
        "any_require_converged_overridden": dev_single_model,
        "output_parquet": str(d_pq),
    }
    (data_sco / "data_scored_manifest.json").write_text(json.dumps(sco_mf, indent=2))

    return {
        "prod_out": prod_out,
        "mc_cache": mc_cache,
        "data_prepass": data_pre,
        "data_scored": data_sco,
    }


# --------------------------------------------------------------------------- Unit Tests


def test_dev_single_model_flag_and_production_refusal(tmp_path: Path) -> None:
    try:
        import pandas  # noqa: F401
        import xgboost  # noqa: F401
    except ImportError:
        pytest.skip("xgboost/pandas not available in this environment")
    smoke_xgb = DATA_DIR / "stage2_smoke_g2a_fix" / "a_ref_xgb_tailfp"
    if not smoke_xgb.is_dir():
        pytest.skip("Smoke XGB model unavailable")

    # Build tiny synthetic 2-task prod_out for score_cache_builder.build_mc_cache
    from stage34.test_stage34_part1 import _make_synthetic_df

    prod = tmp_path / "prod_out"
    (prod / "meta").mkdir(parents=True)
    (prod / "parquet").mkdir(parents=True)
    df0 = _make_synthetic_df(12, seed=3, is_mc=1)
    df0.loc[:9, ["ak8_1_vsc", "fit_vsc"]] = 0.50
    df0.loc[10:, ["ak8_1_vsc", "fit_vsc"]] = 0.04
    p0 = prod / "parquet" / "task_000_www_c00.parquet"
    pq.write_table(pa.Table.from_pandas(df0, preserve_index=False) if "pandas" in sys.modules else pa.Table.from_pydict({c: df0[c].to_numpy() for c in df0.columns}), p0)
    df1 = _make_synthetic_df(12, seed=4, is_mc=1)
    df1.loc[:9, ["ak8_1_vsc", "fit_vsc"]] = 0.50
    df1.loc[10:, ["ak8_1_vsc", "fit_vsc"]] = 0.04
    p1 = prod / "parquet" / "task_001_qcd_ht600to800_c00.parquet"
    pq.write_table(pa.Table.from_pydict({c: df1[c].to_numpy() for c in df1.columns}), p1)

    (prod / "sample_norm.json").write_text(
        json.dumps(
            {
                "www": {"sample": "www", "process_class": "VVV", "xsec_fb": 232.8, "sum_genw_processed": 100.0, "weight_255_scale": 1.5},
                "qcd_ht600to800": {"sample": "qcd_ht600to800", "process_class": "QCD", "xsec_fb": 1000.0, "sum_genw_processed": 100.0, "weight_255_scale": 2.0},
            }
        )
    )
    for tid, sname, pc, pth in ((0, "www", "VVV", p0), (1, "qcd_ht600to800", "QCD", p1)):
        (prod / "meta" / f"task_{tid:03d}_{sname}_c00.json").write_text(
            json.dumps(
                {
                    "task_id": tid,
                    "tag": f"task_{tid:03d}_{sname}_c00",
                    "kind": "mc",
                    "sample": sname,
                    "process_class": pc,
                    "run_jet_variations": False,
                    "n_files_requested": 1,
                    "n_files_ok": 1,
                    "n_files_failed": 0,
                    "paths_by_key": {"nominal": str(pth)},
                }
            )
        )

    sh0 = tmp_path / "sh0"
    sh1 = tmp_path / "sh1"
    m0 = scb.build_mc_cache(smoke_xgb, sh0, prod_out=prod, variations=("nominal",), folds=(0, 1, 2, 3, 4), task_ids=[0], require_converged=False, dev_single_model_fold=0)
    m1 = scb.build_mc_cache(smoke_xgb, sh1, prod_out=prod, variations=("nominal",), folds=(0, 1, 2, 3, 4), task_ids=[1], require_converged=False, dev_single_model_fold=0)
    assert m0["dev_single_model_all_folds"] is True
    assert m0["dev_single_model_fold"] == 0
    assert m0["dev_single_model_provenance"]["arm"] == "a_ref_xgb_tailfp"

    merged_dir = tmp_path / "merged"
    mm = scb.merge_mc_cache_shards([sh0, sh1], merged_dir)
    assert mm["cache_type"] == "mc_score_cache_merged"
    assert mm["processed_task_ids"] == [0, 1]
    assert mm["dev_single_model_all_folds"] is True

    with np.load(sh0 / "mc_fail_hists_nominal.npz") as z0, np.load(sh1 / "mc_fail_hists_nominal.npz") as z1, np.load(merged_dir / "mc_fail_hists_nominal.npz") as zm:
        np.testing.assert_array_equal(zm["fail_near_msd_counts"], z0["fail_near_msd_counts"] + z1["fail_near_msd_counts"])

    with pytest.raises(ValueError, match="PRODUCTION GUARD REFUSAL"):
        tpl.load_and_validate_mc_manifest(merged_dir, allow_dev_pilot=False)
    ok_mf = tpl.load_and_validate_mc_manifest(merged_dir, allow_dev_pilot=True)
    assert len(ok_mf["parquet_paths_by_var"]["nominal"]) == 2
    assert ok_mf["fail_subband_edges"] == list(scb.FAIL_SUBBAND_EDGES)

    # Verify build_mc_fail_subbands + attach_mc_fail_subbands on the same 2-task prod_out
    fs0 = tmp_path / "fs0"
    fs1 = tmp_path / "fs1"
    scb.build_mc_fail_subbands(fs0, prod_out=prod, variations=("nominal",), task_ids=[0])
    scb.build_mc_fail_subbands(fs1, prod_out=prod, variations=("nominal",), task_ids=[1])
    attached = tmp_path / "attached_mc"
    att_mf = scb.attach_mc_fail_subbands(merged_dir, [fs0, fs1], attached)
    assert att_mf["fail_subband_edges"] == list(scb.FAIL_SUBBAND_EDGES)
    with np.load(attached / "mc_fail_hists_nominal.npz") as za, np.load(merged_dir / "mc_fail_hists_nominal.npz") as zm:
        np.testing.assert_array_equal(za["fail_subbands_msd_counts"][:, 1:].sum(axis=1), zm["fail_near_msd_counts"])
        np.testing.assert_array_equal(za["fail_subbands_msd_counts"][:, 0], zm["fail_far_msd_counts"])

    with pytest.raises(ValueError, match="Duplicate task_ids"):
        scb.merge_mc_cache_shards([sh0, sh0], tmp_path / "dup_mc")


def test_template_yield_parity_and_missing_nuisance_error(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path, fit_var="m_sd", n_pass_per_sample=400)
    intervals = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    bundle = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=5.0 / 4.0,
        variance_mode="projected_run3",
        allow_dev_pilot=True,
    )

    # Independent direct scan of mc_nominal.parquet
    tbl = pq.read_table(paths["mc_cache"] / "mc_nominal.parquet")
    fl = tbl["fold"].to_numpy()
    sel = np.isin(fl, [1, 2, 3, 4])
    sg = tbl["sig_logit"].to_numpy()[sel]
    mb = tbl["m_sd_bin"].to_numpy()[sel]
    ch = tbl["ch_id"].to_numpy()[sel]
    pr = tpl.MC_GROUP_TO_STAT_PROC[tbl["proc_id"].to_numpy()[sel]]
    w = tbl["w_255"].to_numpy()[sel] * (5.0 / 4.0)

    for cname, ch_ids in tpl.get_category_channel_map("2ch"):
        cm = np.isin(ch, ch_ids)
        reg = tpl.assign_intervals(sg[cm], intervals[cname])
        n_sr = len(intervals[cname])
        expected = np.zeros((5, n_sr, tpl.N_MASS_BINS), dtype=np.float64)
        for p in range(5):
            for r in range(1, n_sr + 1):
                m = (pr[cm] == p) & (reg == r)
                if np.any(m):
                    expected[p, r - 1] = np.bincount(mb[cm][m], weights=w[cm][m], minlength=tpl.N_MASS_BINS)
        got = bundle["categories"][cname]["pass_sum_direct_unsmoothed"]
        rel = np.max(np.abs(got - expected) / np.maximum(np.abs(expected), 1e-12))
        assert rel <= 1e-12, f"Yield parity mismatch in {cname}: rel={rel}"

    # Missing theory parquet must raise FileNotFoundError
    paths_bad = _write_synthetic_stage34_universe(tmp_path / "bad_th", omit_theory_for_first=True)
    with pytest.raises(FileNotFoundError):
        tpl.build_templates_for_thresholds(
            mc_cache_dir=paths_bad["mc_cache"],
            data_prepass_dir=paths_bad["data_prepass"],
            data_scored_dir=paths_bad["data_scored"],
            prod_out=paths_bad["prod_out"],
            fit_var="m_sd",
            split_mode="2ch",
            intervals_by_cat=intervals,
            folds=[1, 2, 3, 4],
            exposure=1.25,
            allow_dev_pilot=True,
        )


def test_theory_and_pileup_parity_vs_reference(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path, fit_var="m_sd", n_pass_per_sample=350)
    intervals = {"all_had_union": [(1.5, float("inf")), (-0.5, 1.5)], "had_met_guarded": [(0.5, float("inf"))]}
    bundle = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=1.25,
        allow_dev_pilot=True,
    )

    # Compare templates_v26 merged kappas against direct reference systematics + datacards on the same per-sample yields
    cat_name = "all_had_union"
    c = bundle["categories"][cat_name]
    sr_ids = [1, 2]
    sample_names = bundle["sample_names"]
    sample_proc_stat = bundle["sample_proc_stat"]
    used = c["qcd_abcd"]["used"]

    # Build reference SampleInfo and run reference datacards.process_kappa directly
    sample_info = {
        s: ref_datacards.SampleInfo(s, True, int(sample_proc_stat[i]) == tpl.STAT_SIGNAL, True)
        for i, s in enumerate(sample_names)
        if int(sample_proc_stat[i]) != tpl.STAT_QCD
    }
    members_sig = [s for i, s in enumerate(sample_names) if int(sample_proc_stat[i]) == tpl.STAT_SIGNAL]
    s_idx_map = {s: i for i, s in enumerate(sample_names)}

    th_payload = {sname: {cat_name: ent} for sname, ent in c["syst_entries"]["theory"].items()}
    pu_payload = {sname: {cat_name: ent} for sname, ent in c["syst_entries"]["pileup"].items()}

    th_sums = ref_datacards.load_syst_sums(th_payload, ref_datacards.RATIO_SPECS[0], "<ref_th>")
    pu_sums = ref_datacards.load_syst_sums(pu_payload, ref_datacards.RATIO_SPECS[4], "<ref_pu>")

    idx_pdf = c["lnn_names"].index("theory_pdf")
    idx_pu = c["lnn_names"].index("pileup")

    for r_i, sr_id in enumerate(sr_ids):
        for j in range(tpl.N_MASS_BINS):
            if not used[j] or c["T"][tpl.STAT_SIGNAL, r_i + 1, j] <= 0.0:
                continue
            k_pdf_ref = ref_datacards.process_kappa(
                ref_datacards.RATIO_SPECS[0],
                th_sums,
                cat_name,
                "signal",
                members_sig,
                sample_info,
                lambda s, r_=r_i + 1, j_=j: float(c["pass_sample_y"][s_idx_map[s], r_, j_]),
                float(c["T"][tpl.STAT_SIGNAL, r_i + 1, j]),
                "mass_bin",
                sr_id,
                j,
                ref_datacards.FallbackCount(),
            )
            k_pu_ref = ref_datacards.process_kappa(
                ref_datacards.RATIO_SPECS[4],
                pu_sums,
                cat_name,
                "signal",
                members_sig,
                sample_info,
                lambda s, r_=r_i + 1, j_=j: float(c["pass_sample_y"][s_idx_map[s], r_, j_]),
                float(c["T"][tpl.STAT_SIGNAL, r_i + 1, j]),
                "mass_bin",
                sr_id,
                j,
                ref_datacards.FallbackCount(),
            )
            assert abs(float(c["kappa_up"][idx_pdf, tpl.STAT_SIGNAL, r_i + 1, j]) - k_pdf_ref.up) < 1e-12
            assert abs(float(c["kappa_down"][idx_pdf, tpl.STAT_SIGNAL, r_i + 1, j]) - k_pdf_ref.down) < 1e-12
            assert abs(float(c["kappa_up"][idx_pu, tpl.STAT_SIGNAL, r_i + 1, j]) - k_pu_ref.up) < 1e-12
            assert abs(float(c["kappa_down"][idx_pu, tpl.STAT_SIGNAL, r_i + 1, j]) - k_pu_ref.down) < 1e-12
    assert c["syst_diagnostics"]["fallback_counts"]["theory_pdf"]["fit_range"] > 0

    # Verify _scale_bundle_exposure preserves n_eff in syst_entries and leaves vv_norm_error scale-invariant (Bug 1 fix)
    scaled = ceval._scale_bundle_exposure(bundle, 5.0)
    sc_cat = scaled["categories"][cat_name]
    if c.get("vv_norm_error") is not None:
        np.testing.assert_allclose(sc_cat["vv_norm_error"], c["vv_norm_error"], rtol=1e-12, atol=1e-12)
    idx_mcn = sc_cat["lnn_names"].index("mcnorm_sr1_bkg_vv")
    exp_err = float(c["vv_norm_error"][0])
    vv_act = np.flatnonzero((sc_cat["T"][tpl.STAT_VV, 1] > 0.0) & used)
    assert len(vv_act) > 0
    for j_vv in vv_act:
        assert abs(float(sc_cat["kappa_up"][idx_mcn, tpl.STAT_VV, 1, int(j_vv)]) - (1.0 + exp_err)) < 1e-12
    for sname, ent_raw in c["syst_entries"]["theory"].items():
        ent_sc = sc_cat["syst_entries"]["theory"][sname]
        assert abs(float(ent_sc["n_eff"]) - float(ent_raw["n_eff"])) <= 1e-10 * max(float(ent_raw["n_eff"]), 1.0)
        for mb_raw, mb_sc in zip(ent_raw["regions"]["1"]["mass_bins"], ent_sc["regions"]["1"]["mass_bins"]):
            assert abs(float(mb_sc["n_eff"]) - float(mb_raw["n_eff"])) <= 1e-10 * max(float(mb_raw["n_eff"]), 1.0)


def test_fail_far_crosscheck_and_no_qcd_nuisance_in_model() -> None:
    assert "qcd_fail_near_vs_far" not in tpl.ALL_14_NUISANCES
    assert "qcd_fail_near_vs_far" not in tpl.ALL_15_NUISANCES
    assert len(tpl.ALL_14_NUISANCES) == 14
    assert len(tpl.ALL_15_NUISANCES) == 15
    assert "qcd_nc" in tpl.ALL_15_NUISANCES
    with pytest.raises(ValueError, match="removed"):
        tpl._validate_enabled_nuisances(["lumi", "qcd_fail_near_vs_far"])
    if HAS_JAX:
        assert not hasattr(dopt, "predict_v26")
        assert not hasattr(dopt, "joint_significance_v26")

    j_bins = tpl.N_MASS_BINS
    data_T = np.zeros((3, j_bins), dtype=np.float64)
    data_S2 = np.zeros((3, j_bins), dtype=np.float64)
    ewk_T = np.zeros((3, j_bins), dtype=np.float64)
    ewk_S2 = np.zeros((3, j_bins), dtype=np.float64)

    data_T[0] = np.full(j_bins, 100.0)
    data_S2[0] = data_T[0]
    ewk_T[0] = np.full(j_bins, 5.0)
    ewk_S2[0] = ewk_T[0]

    sb = tpl.SIDEBAND_MASK
    data_T[1, sb] = 20.0
    data_T[2, sb] = 30.0
    data_S2[1:, sb] = data_T[1:, sb]

    d_ff_T = np.full(j_bins, 120.0)
    d_ff_T[tpl.IN_WINDOW_MASK] = 240.0
    d_ff_S2 = d_ff_T.copy()
    ewk_ff_T = np.full(j_bins, 3.0)
    ewk_ff_S2 = ewk_ff_T.copy()

    r_unit = np.ones(j_bins, dtype=np.float64)
    res = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
        data_T,
        data_S2,
        d_ff_T,
        d_ff_S2,
        ewk_T,
        ewk_S2,
        ewk_ff_T,
        ewk_ff_S2,
        R_base=r_unit,
        fail_near_min_vsc=0.02,
    )
    xc = res["crosscheck"]
    assert xc["fail_near_min_vsc"] == 0.02
    assert xc["fail_near_band"] == [0.02, 0.10]
    assert xc["fail_far_band"] == [0.0, 0.02]
    assert res["qcd_regions_ok"] is True
    assert len(xc["per_sr_window"]) == 2
    np.testing.assert_allclose(np.asarray(xc["diff"]), res["B_far"] - res["B_nom"], atol=1e-12)
    # Zero sideband QCD yield in an SR must raise unless allow_zero_sr_qcd=True
    data_T_zero = data_T.copy()
    data_T_zero[2, sb] = 0.0
    data_S2_zero = data_S2.copy()
    data_S2_zero[2, sb] = 0.0
    with pytest.raises(RuntimeError, match="Fail_near ABCD"):
        tpl.compute_qcd_abcd_and_fail_far_crosscheck(
            data_T_zero, data_S2_zero, d_ff_T, d_ff_S2, ewk_T, ewk_S2, ewk_ff_T, ewk_ff_S2, R_base=r_unit, allow_zero_sr_qcd=False
        )
    res_z = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
        data_T_zero, data_S2_zero, d_ff_T, d_ff_S2, ewk_T, ewk_S2, ewk_ff_T, ewk_ff_S2, R_base=r_unit, allow_zero_sr_qcd=True
    )
    assert res_z["qcd_regions_ok"] is False
    assert res_z["empty_sr_near"] == [2]
    assert float(res_z["n0_near"][1]) == 0.0


def test_fail_subband_lower_edge_exact_sums(tmp_path: Path) -> None:
    # NEP-50 float32/float64 boundary parity: subband >= split_i must match vsc >= edge exactly
    for dt in (np.float32, np.float64):
        pts: list[float] = []
        for e in scb.VALID_FAIL_NEAR_MIN_VSC:
            fe = dt(e)
            pts.extend([float(np.nextafter(fe, dt(0.0))), float(fe), float(np.nextafter(fe, dt(1.0)))])
        v = np.array(pts, dtype=dt)
        sb = scb.fail_vsc_to_subband(v)
        for split_i, e in enumerate(scb.VALID_FAIL_NEAR_MIN_VSC, start=1):
            assert np.array_equal(sb >= split_i, v >= e), f"NEP-50 boundary mismatch for {dt} edge={e}"

    paths = _write_synthetic_stage34_universe(tmp_path / "syn", fit_var="m_sd", n_pass_per_sample=400, n_data_pass_sb=600)
    intervals = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    folds = [1, 2, 3, 4]
    expo = 1.25

    # Invalid lower edge must be rejected
    with pytest.raises(ValueError, match="Unsupported fail_near_min_vsc"):
        tpl.build_templates_for_thresholds(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            fit_var="m_sd",
            split_mode="2ch",
            intervals_by_cat=intervals,
            folds=folds,
            exposure=expo,
            fail_near_min_vsc=0.04,
            allow_dev_pilot=True,
        )

    # Load ground-truth subband arrays
    with np.load(paths["mc_cache"] / "mc_fail_hists_nominal.npz") as zmc:
        mc_sb_y = zmc["fail_subbands_msd_yield_w"][:, :, :, folds, :].sum(axis=3) * expo  # [S, 5_sb, 5_ch, 23]
        qcd_mask = zmc["proc_ids_by_sample"] == scb.MC_GROUP_TO_ID["QCD"]
    with np.load(paths["data_prepass"] / "data_fail_hists_m_sd.npz") as zda:
        d_sb_raw = zda["fail_subbands_yield_raw"][:, :, folds, :].sum(axis=2)  # [5_sb, 5_ch, 23]
    _, _, data_scale, _ = tpl.load_and_validate_data_manifests(
        paths["data_prepass"], paths["data_scored"], "m_sd", allow_dev_pilot=True
    )

    tot_mc_qcd_all_sb = mc_sb_y[qcd_mask].sum(axis=(0, 1))[[0, 2, 3, 4]].sum(axis=0)
    tot_data_all_sb = d_sb_raw.sum(axis=0)[[0, 2, 3, 4]].sum(axis=0) * (data_scale * expo)

    for split_idx, edge in ((1, 0.01), (2, 0.02), (3, 0.03), (4, 0.05)):
        bundle = tpl.build_templates_for_thresholds(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            fit_var="m_sd",
            split_mode="2ch",
            intervals_by_cat=intervals,
            folds=folds,
            exposure=expo,
            fail_near_min_vsc=edge,
            allow_dev_pilot=True,
        )
        assert abs(float(bundle["fail_near_min_vsc"]) - edge) <= 1e-12
        cat = bundle["categories"]["all_had_union"]
        assert "qcd_fail_near_vs_far" not in cat["lnn_names"]

        exp_data_fn = d_sb_raw[split_idx:].sum(axis=0)[[0, 2, 3, 4]].sum(axis=0) * (data_scale * expo)
        exp_data_ff = d_sb_raw[:split_idx].sum(axis=0)[[0, 2, 3, 4]].sum(axis=0) * (data_scale * expo)
        np.testing.assert_allclose(cat["data_T"][0], exp_data_fn, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cat["data_fail_far_T"], exp_data_ff, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cat["data_T"][0] + cat["data_fail_far_T"], tot_data_all_sb, rtol=1e-12, atol=1e-12)

        exp_mc_fn = mc_sb_y[qcd_mask][:, split_idx:].sum(axis=(0, 1))[[0, 2, 3, 4]].sum(axis=0)
        exp_mc_ff = mc_sb_y[qcd_mask][:, :split_idx].sum(axis=(0, 1))[[0, 2, 3, 4]].sum(axis=0)
        np.testing.assert_allclose(cat["T"][tpl.STAT_QCD, 0], exp_mc_fn, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cat["mc_F_far"], exp_mc_ff, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cat["T"][tpl.STAT_QCD, 0] + cat["mc_F_far"], tot_mc_qcd_all_sb, rtol=1e-12, atol=1e-12)

        if abs(edge - 0.03) <= 1e-12:
            saved_dir = tpl.save_fold_templates(bundle, tmp_path / "saved_edge003")
            reloaded = tpl.load_and_sum_fold_templates([saved_dir], allow_dev_pilot=True, allow_single_fold_pilot=True)
            assert abs(float(reloaded["fail_near_min_vsc"]) - 0.03) <= 1e-12
            assert abs(float(reloaded["categories"]["all_had_union"]["fail_far_crosscheck"]["fail_near_min_vsc"]) - 0.03) <= 1e-12


def test_four_fifths_fold_isolation_sentinel(tmp_path: Path) -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    paths = _write_synthetic_stage34_universe(tmp_path / "clean", fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=12000)
    g_clean = dopt.tpl.build_1d_score_grid_for_diffopt(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        test_fold=0,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    r_clean = dopt.optimize_1d_diffopt(g_clean, {"all_had_union": 2, "had_met_guarded": 1}, steps=6, eval_every=3)
    assert r_clean["best_va_checkpoint"]["va_fit_ok"] is True
    assert r_clean["post_projection_va"]["va_fit_ok"] is True

    # Plant NaN and 1e30 sentinels into ALL fold == 0 rows of MC cache, Data scored, and Data Fail hists
    paths_s = _write_synthetic_stage34_universe(tmp_path / "sentinel", fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=12000)
    for var_name in scb.ALL_MC_VARIATIONS:
        pq_p = paths_s["mc_cache"] / f"mc_{var_name}.parquet"
        t = pq.read_table(pq_p)
        fl = t["fold"].to_numpy()
        m0 = fl == 0
        cols = {k: t[k].to_numpy(zero_copy_only=False).copy() for k in t.column_names}
        cols["sig_logit"][m0] = np.nan
        cols["w_255"][m0] = 1e30
        pq.write_table(pa.table(cols, schema=t.schema), pq_p)

        fn_p = paths_s["mc_cache"] / f"mc_fail_hists_{var_name}.npz"
        with np.load(fn_p, allow_pickle=False) as zp:
            kw = {k: zp[k].copy() for k in zp.files}
        for k in kw:
            if "yield" in k or "var" in k:
                kw[k][..., 0, :] = 1e30
        np.savez(fn_p, **kw)

    dpq = paths_s["data_scored"] / "data_pass_sb_scored_m_sd.parquet"
    dt = pq.read_table(dpq)
    dfl = dt["fold"].to_numpy() == 0
    dcols = {k: dt[k].to_numpy(zero_copy_only=False).copy() for k in dt.column_names}
    dcols["sig_logit"][dfl] = np.nan
    pq.write_table(pa.table(dcols, schema=dt.schema), dpq)

    dfh = paths_s["data_prepass"] / "data_fail_hists_m_sd.npz"
    with np.load(dfh, allow_pickle=False) as zd:
        dkw = {k: zd[k].copy() for k in zd.files}
    for k in dkw:
        if "yield" in k or "var" in k:
            dkw[k][..., 0, :] = 1e30
    np.savez(dfh, **dkw)

    g_sent = dopt.tpl.build_1d_score_grid_for_diffopt(
        mc_cache_dir=paths_s["mc_cache"],
        data_prepass_dir=paths_s["data_prepass"],
        data_scored_dir=paths_s["data_scored"],
        prod_out=paths_s["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        test_fold=0,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    r_sent = dopt.optimize_1d_diffopt(g_sent, {"all_had_union": 2, "had_met_guarded": 1}, steps=6, eval_every=3)
    assert r_clean["projected_thresholds"] == r_sent["projected_thresholds"]
    assert abs(r_clean["post_projection_va"]["va_Z"] - r_sent["post_projection_va"]["va_Z"]) < 1e-12


def test_ordered_thresholds_annealing_floors_and_purity_alignment() -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    t_in = [2.4, 1.1, -0.3]
    bk, dr = dopt.params_from_thresholds(t_in)
    t_rec = np.asarray(dopt.thresholds_from_params(dopt.jnp.asarray(bk), dopt.jnp.asarray(dr)))
    np.testing.assert_allclose(t_rec, t_in, atol=1e-10)

    # Projection test: SR 1 has only 1 qcd_pk above t=2.0 -> must lower t_1 until >= 3 qcd_pk & >= 3 data_sb
    qpk = np.array([-2.0, -1.5, -1.0, -0.5, 0.2, 0.8, 1.2, 1.6, 2.2])
    dsb = np.array([-2.0, -1.6, -1.1, -0.4, 0.1, 0.9, 1.3, 1.8, 2.5])
    proj = dopt.project_ordered_thresholds_to_floors([2.0, 0.5, -1.2], qpk, dsb, min_raw_qcd_pk=3, min_raw_data_sb=3)
    assert proj[0] < 1.2 and proj[0] > proj[1] > proj[2]
    ints = tpl.thresholds_to_intervals(proj)
    for lo, hi in ints:
        assert int(np.sum((qpk >= lo) & (qpk < hi))) >= 3
        assert int(np.sum((dsb >= lo) & (dsb < hi))) >= 3


def test_per_variable_data_lock_end_to_end(tmp_path: Path) -> None:
    paths_msd = _write_synthetic_stage34_universe(tmp_path / "msd", fit_var="m_sd", n_data_tasks=2)
    paths_mreg = _write_synthetic_stage34_universe(tmp_path / "mreg", fit_var="m_reg_w2p", n_data_tasks=2)

    # Cross-variable locks must fail loudly
    with pytest.raises(ValueError, match="DATA BLINDING LOCK MISMATCH"):
        tpl.load_and_validate_data_manifests(paths_msd["data_prepass"], paths_msd["data_scored"], "m_reg_w2p", allow_dev_pilot=True)
    with pytest.raises(ValueError, match="DATA BLINDING LOCK MISMATCH"):
        tpl.load_and_validate_data_manifests(paths_mreg["data_prepass"], paths_mreg["data_scored"], "m_sd", allow_dev_pilot=True)

    # Partial Data (<270 tasks) must fail in production mode
    with pytest.raises(RuntimeError, match="PRODUCTION GUARD REFUSAL"):
        tpl.load_and_validate_data_manifests(paths_msd["data_prepass"], paths_msd["data_scored"], "m_sd", allow_dev_pilot=False)

    # Active-window Pass event must raise BLINDING VIOLATION
    pq_p = paths_msd["data_scored"] / "data_pass_sb_scored_m_sd.parquet"
    t = pq.read_table(pq_p)
    cols = {k: t[k].to_numpy(zero_copy_only=False).copy() for k in t.column_names}
    cols["m_sd"][0] = 85.0
    cols["m_sd_bin"][0] = 6
    pq.write_table(pa.table(cols, schema=t.schema), pq_p)
    with pytest.raises(AssertionError, match="BLINDING VIOLATION"):
        tpl.build_templates_for_thresholds(
            mc_cache_dir=paths_msd["mc_cache"],
            data_prepass_dir=paths_msd["data_prepass"],
            data_scored_dir=paths_msd["data_scored"],
            prod_out=paths_msd["prod_out"],
            fit_var="m_sd",
            split_mode="2ch",
            intervals_by_cat={"all_had_union": [(0.0, float("inf"))], "had_met_guarded": [(0.0, float("inf"))]},
            folds=[1, 2, 3, 4],
            exposure=1.25,
            allow_dev_pilot=True,
        )


def test_jax_vs_combine_s1_parity_synthetic(tmp_path: Path) -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    paths = _write_synthetic_stage34_universe(tmp_path, fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=12000)
    diff_dir = tmp_path / "diffopt_projected_run3"
    dopt.run_diffopt_fold(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=diff_dir,
        fit_var="m_sd",
        split_mode="2ch",
        test_fold=0,
        k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        variance_mode="projected_run3",
        steps=10,
        eval_every=5,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    for vmode, ov_mode in (("projected_run3", None), ("scaled_current", "scaled_current")):
        comb_dir = tmp_path / f"combine_{vmode}"
        res = ceval.evaluate_combine(
            [diff_dir / "test_fold_templates"],
            comb_dir,
            allow_dev_pilot=True,
            allow_single_fold_pilot=True,
            parity_tol=5e-3,
            override_variance_mode=ov_mode,
        )
        assert res["variance_mode"] == vmode
        assert res["parity"]["full_nominal"]["parity_pass"] is True, f"Parity failed ({vmode}): {res['parity']['full_nominal']}"
        assert res["all_breakdown_fit_ok"] is True, f"Breakdown failure ({vmode}): {res['breakdown']}"
        assert len(res["breakdown"]) in (9, 10)
        has_active_qcd_nc = any(
            any(float(d) > 0.0 for d in ((cat.get("qcd_nonclosure") or {}).get("delta_nc") or []))
            for cat in res.get("categories", {}).values()
        )
        if has_active_qcd_nc:
            assert "freeze_qcd_nc" in res["breakdown"]
            if "freeze_qcd_nc" in res.get("parity", {}):
                assert float(res["parity"]["freeze_qcd_nc"]["abs_diff"]) < 5e-3
        else:
            assert len(res["breakdown"]) == 9
        assert "qcd_nonclosure" in res
        assert res["tf_order_rule"]["method"] == tpl.TF_FTEST_METHOD
        assert "freeze_qcd_fail_near_vs_far" not in res["breakdown"]
        assert abs(float(res["fail_near_min_vsc"]) - 0.01) <= 1e-12
        assert "qcd_fail_near_vs_far" not in Path(res["workspace"]["datacard_txt"]).read_text()


def test_stage3_gate_failure_propagation(tmp_path: Path) -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    # 1. Unit tests of evaluate_stage3_gate conditions
    g_pass = dopt.evaluate_stage3_gate({"va_fit_ok": True, "va_Z_spur": {"cat0": -0.45, "cat1": 0.99}}, False)
    assert g_pass["stage3_gate_passed"] is True
    assert g_pass["stage3_gate_reasons"] == []

    g_bad_fit = dopt.evaluate_stage3_gate({"va_fit_ok": False, "va_Z_spur": {"cat0": 0.1}}, False)
    assert g_bad_fit["stage3_gate_passed"] is False
    assert "va_fit_ok_false" in g_bad_fit["stage3_gate_reasons"]

    g_fb = dopt.evaluate_stage3_gate({"va_fit_ok": True, "va_Z_spur": {"cat0": 0.1}}, True)
    assert g_fb["stage3_gate_passed"] is False
    assert "used_nonconverged_spur_fallback" in g_fb["stage3_gate_reasons"]

    g_spur_hi = dopt.evaluate_stage3_gate({"va_fit_ok": True, "va_Z_spur": {"cat0": -1.05}}, False)
    assert g_spur_hi["stage3_gate_passed"] is False
    assert "max_abs_z_spur_ge_1" in g_spur_hi["stage3_gate_reasons"]

    g_spur_eq = dopt.evaluate_stage3_gate({"va_fit_ok": True, "va_Z_spur": {"cat0": 1.0}}, False)
    assert g_spur_eq["stage3_gate_passed"] is False
    assert "max_abs_z_spur_ge_1" in g_spur_eq["stage3_gate_reasons"]

    g_spur_nan = dopt.evaluate_stage3_gate({"va_fit_ok": True, "va_Z_spur": {"cat0": float("nan")}}, False)
    assert g_spur_nan["stage3_gate_passed"] is False
    assert "max_abs_z_spur_ge_1" in g_spur_nan["stage3_gate_reasons"]

    # 2. End-to-end propagation through save_fold_templates -> load_and_sum_fold_templates -> evaluate_combine
    paths = _write_synthetic_stage34_universe(tmp_path / "syn", fit_var="m_sd", n_pass_per_sample=4000, n_data_pass_sb=5000)
    bundle = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat={"all_had_union": [(0.6, float("inf")), (-0.4, 0.6)], "had_met_guarded": [(0.0, float("inf"))]},
        folds=[0],
        exposure=1.0,
        allow_dev_pilot=True,
    )
    bundle["stage3_gate"] = g_spur_hi
    fold_dir = tpl.save_fold_templates(bundle, tmp_path / "fold0_tpl")

    summed = tpl.load_and_sum_fold_templates([fold_dir], allow_dev_pilot=True, allow_single_fold_pilot=True)
    assert summed["stage3_gates_by_fold"][0]["stage3_gate_passed"] is False

    res = ceval.evaluate_combine(
        [fold_dir],
        tmp_path / "combine_gate_fail",
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
        parity_tol=5e-3,
    )
    assert res["stage3_gate_all_folds_passed"] is False
    assert res["overall_gate_passed"] is False
    assert len(res["stage3_gate_failed_folds"]) == 1
    assert res["stage3_gate_failed_folds"][0]["fold"] == 0
    assert "max_abs_z_spur_ge_1" in res["stage3_gate_failed_folds"][0]["reasons"]
    assert res["stage3_gates_by_fold"]["0"]["stage3_gate_passed"] is False

    # 3. Verify Combine-safe channel mapping helper (full build_combine_workspace tested in vvv_py)
    assert ceval._combine_channel_name("3_ak8") == "ch_3_ak8"
    assert ceval._combine_channel_name("had_met_guarded") == "had_met_guarded"


def test_digit_prefixed_category_combine_mapping(tmp_path: Path) -> None:
    try:
        import xgboost  # noqa: F401
    except ImportError:
        pytest.skip("xgboost not available in this environment")
    assert ceval._combine_channel_name("3_ak8") == "ch_3_ak8"
    assert ceval._combine_channel_name("had_met_guarded") == "had_met_guarded"
    paths = _write_synthetic_stage34_universe(tmp_path / "syn", fit_var="m_sd", n_pass_per_sample=4000, n_data_pass_sb=5000)
    bundle = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat={"all_had_union": [(0.6, float("inf")), (-0.4, 0.6)], "had_met_guarded": [(0.0, float("inf"))]},
        folds=[0],
        exposure=1.0,
        allow_dev_pilot=True,
    )
    bundle["stage3_gate"] = {
        "stage3_gate_passed": True,
        "stage3_gate_reasons": [],
        "va_fit_ok": True,
        "used_nonconverged_spur_fallback": False,
        "max_abs_z_spur": 0.1,
        "max_z_spur_threshold": 1.0,
    }
    fold_dir = tpl.save_fold_templates(bundle, tmp_path / "fold0_tpl")
    summed = tpl.load_and_sum_fold_templates([fold_dir], allow_dev_pilot=True, allow_single_fold_pilot=True)
    bundle_digit = {k: v for k, v in summed.items() if k != "categories"}
    bundle_digit["categories"] = {"3_ak8": summed["categories"]["all_had_union"]}
    ws_digit = ceval.build_combine_workspace(bundle_digit, tmp_path / "ws_digit_cat")
    assert ws_digit["combine_channel_names"] == {"3_ak8": "ch_3_ak8"}
    assert "ch_3_ak8_fail_" in Path(ws_digit["datacard_txt"]).read_text()


def _run_all_standalone() -> None:
    tests = [
        test_dev_single_model_flag_and_production_refusal,
        test_template_yield_parity_and_missing_nuisance_error,
        test_theory_and_pileup_parity_vs_reference,
        test_fail_far_crosscheck_and_no_qcd_nuisance_in_model,
        test_fail_subband_lower_edge_exact_sums,
        test_stage3_gate_failure_propagation,
        test_digit_prefixed_category_combine_mapping,
        test_four_fifths_fold_isolation_sentinel,
        test_ordered_thresholds_annealing_floors_and_purity_alignment,
        test_per_variable_data_lock_end_to_end,
        test_jax_vs_combine_s1_parity_synthetic,
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        n_passed = 0
        n_skipped = 0
        for fn in tests:
            sub = root / fn.__name__
            sub.mkdir(parents=True, exist_ok=True)
            print(f"=== Running {fn.__name__} ===", flush=True)
            try:
                if fn.__code__.co_argcount == 1:
                    fn(sub)
                else:
                    fn()
                n_passed += 1
                print(f"PASSED {fn.__name__}", flush=True)
            except _SkipTest as exc:
                n_skipped += 1
                print(f"SKIPPED {fn.__name__}: {exc}", flush=True)
    assert n_passed >= 9, f"Expected >=9 standalone tests to run, got passed={n_passed}, skipped={n_skipped}"
    print(f"ALL PART-2A STANDALONE TESTS DONE: passed={n_passed}, skipped={n_skipped}", flush=True)


if __name__ == "__main__":
    _run_all_standalone()
