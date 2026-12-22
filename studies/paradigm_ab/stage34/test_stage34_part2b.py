"""Unit and integration tests for Stage 3 Part 2b (m_reg,W2p proxy JMS/JMR and Fail_near edge scan).

Runnable both via `ml_jax` (`JAX_PLATFORMS=cpu python -Bu stage34/test_stage34_part2b.py`)
and via `pytest` in `vvv_py`.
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
from stage34 import score_cache_builder as scb  # noqa: E402
from stage34 import templates_v26 as tpl  # noqa: E402
from stage34 import v26_combine_eval as ceval  # noqa: E402
from stage34.test_stage34_part2a import _write_synthetic_stage34_universe  # noqa: E402

try:
    import jax  # noqa: F401
    from stage34 import v26_diffopt_fit as dopt  # noqa: E402
    from stage34 import v26_edge_scan as escan  # noqa: E402
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


def test_mreg_proxy_factors_and_invariances() -> None:
    raw = json.loads(scb.DEFAULT_JMS_JMR_JSON.read_text())
    p = scb.load_jms_jmr_proxy_params()

    exp_up = (float(raw["JMS"]) + float(raw["JMS_err"])) / float(raw["JMS"])
    exp_dn = (float(raw["JMS"]) - float(raw["JMS_err"])) / float(raw["JMS"])
    exp_rel_res = float(raw["pass"]["mc"]["sigma"]) / float(raw["pass"]["mc"]["mu"])
    exp_w_up = float(np.sqrt(max((float(raw["JMR"]) + float(raw["JMR_err"])) ** 2 - 1.0, 0.0)) * exp_rel_res)

    assert abs(p["jms_up_factor"] - exp_up) < 1e-12
    assert abs(p["jms_down_factor"] - exp_dn) < 1e-12
    assert abs(p["jms_up_factor"] - 1.02690) < 1e-5
    assert abs(p["jms_down_factor"] - 0.97310) < 1e-5
    assert abs(p["m_sd_rel_resolution"] - exp_rel_res) < 1e-12
    assert abs(p["jmr_up_width"] - exp_w_up) < 1e-12
    assert p["jmr_down_width"] == 0.0
    assert p["jmr_nom_width"] == 0.0

    m = np.array([50.0, 80.4, 125.0, 210.0], dtype=np.float64)
    m_up, in_up, _ = scb.apply_mreg_proxy_jms_jmr(m, "jms_up", proxy_params=p)
    m_dn, in_dn, _ = scb.apply_mreg_proxy_jms_jmr(m, "jms_down", proxy_params=p)
    np.testing.assert_allclose(m_up, m * exp_up, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_dn, m * exp_dn, rtol=1e-12, atol=1e-12)
    assert np.all(in_up) and np.all(in_dn)

    for vname in ("nominal", "jes_up", "jes_down", "jer_up", "jer_down", "jmr_down"):
        m_v, in_v, _ = scb.apply_mreg_proxy_jms_jmr(
            m,
            vname,
            sample_name="www",
            task_id=np.zeros(4, dtype=np.int64),
            row_idx=np.arange(4, dtype=np.int64),
            event=np.arange(10, 14, dtype=np.int64),
            proxy_params=p,
        )
        np.testing.assert_array_equal(m_v, m)
        assert np.all(in_v)

    m_jr, _, _ = scb.apply_mreg_proxy_jms_jmr(
        m,
        "jmr_up",
        sample_name="www",
        task_id=np.zeros(4, dtype=np.int64),
        row_idx=np.arange(4, dtype=np.int64),
        event=np.arange(10, 14, dtype=np.int64),
        proxy_params=p,
    )
    assert not np.allclose(m_jr, m)


def test_mreg_proxy_gaussian_determinism_and_distribution() -> None:
    n = 100_000
    sh = scb.sample_names_to_u64_table(["www", "ttbar_had"])
    sids = np.arange(n, dtype=np.int64) % 2
    tids = (np.arange(n, dtype=np.int64) // 1000) + 5
    ridx = np.arange(n, dtype=np.int64)
    ev = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)

    g1 = scb.deterministic_mreg_jmr_gaussian(sh[sids], tids, ridx, ev)
    g2 = scb.deterministic_mreg_jmr_gaussian(sh[sids], tids, ridx, ev)
    np.testing.assert_array_equal(g1, g2)
    assert np.all(np.isfinite(g1))
    assert abs(float(np.mean(g1))) < 0.02
    assert abs(float(np.std(g1)) - 1.0) < 0.02

    # Permutation invariance and batch-split invariance
    perm = np.random.default_rng(7).permutation(n)
    g_perm = scb.deterministic_mreg_jmr_gaussian(sh[sids[perm]], tids[perm], ridx[perm], ev[perm])
    np.testing.assert_array_equal(g_perm, g1[perm])
    g_split = np.concatenate(
        [
            scb.deterministic_mreg_jmr_gaussian(sh[sids[:33333]], tids[:33333], ridx[:33333], ev[:33333]),
            scb.deterministic_mreg_jmr_gaussian(sh[sids[33333:]], tids[33333:], ridx[33333:], ev[33333:]),
        ]
    )
    np.testing.assert_array_equal(g_split, g1)

    # Different samples or (task_id, row_idx) with identical event IDs draw independent g
    g_s0 = scb.deterministic_mreg_jmr_gaussian(sh[0], np.zeros(100, dtype=np.int64), np.arange(100), np.arange(100))
    g_s1 = scb.deterministic_mreg_jmr_gaussian(sh[1], np.zeros(100, dtype=np.int64), np.arange(100), np.arange(100))
    assert not np.any(g_s0 == g_s1)

    g_r0 = scb.deterministic_mreg_jmr_gaussian(sh[0], 1, np.arange(100), np.arange(100))
    g_r1 = scb.deterministic_mreg_jmr_gaussian(sh[0], 1, np.arange(100) + 1000, np.arange(100))
    assert not np.any(g_r0 == g_r1)


def _inject_boundary_rows_into_mc_cache(mc_cache_dir: Path, *, buffered: bool) -> None:
    """Inject controlled near-boundary m_reg rows into jms_up/jms_down/jmr_up for testing pool membership."""
    mf_p = mc_cache_dir / "mc_cache_manifest.json"
    mf = json.loads(mf_p.read_text())
    mf["mreg_proxy_pool_buffered"] = bool(buffered)
    mf_p.write_text(json.dumps(mf, indent=2))

    snames = list(mf["sample_names"])
    www_sid = int(snames.index("www"))
    www_pid = int(mf["proc_ids_by_sample"][www_sid])

    # Extra boundary rows: (raw m_reg, var_list)
    # 19.65 -> enters [20, 250] under jms_up (*1.0269 = 20.18)
    # 253.50 -> enters [20, 250] under jms_down (*0.9731 = 246.68)
    # 20.25 -> exits [20, 250] under jms_down (*0.9731 = 19.71)
    # 247.00 -> exits [20, 250] under jms_up (*1.0269 = 253.65)
    # 79.50 -> crosses bin 5 -> bin 6 under jms_up (*1.0269 = 81.64)
    in_bounds_extra_m = np.array([20.25, 247.00, 79.50], dtype=np.float32)
    out_bounds_extra_m = np.array([19.65, 253.50], dtype=np.float32)

    for vname in ("jms_up", "jms_down", "jmr_up"):
        pq_p = mc_cache_dir / f"mc_{vname}.parquet"
        t = pq.read_table(pq_p)
        cols = {k: t[k].to_numpy(zero_copy_only=False) for k in t.column_names}
        add_m = np.concatenate([in_bounds_extra_m, out_bounds_extra_m]) if buffered else in_bounds_extra_m
        n_add = len(add_m)
        # Clone first n_add rows from sample "www" in channel 0 fold 1
        new_cols: dict[str, np.ndarray] = {}
        for k, arr in cols.items():
            ext = arr[:n_add].copy()
            if k == "m_sd":
                ext[:] = 85.0
            elif k == "m_sd_bin":
                ext[:] = scb.mass_to_bin(np.full(n_add, 85.0))
            elif k == "m_reg":
                ext[:] = add_m
            elif k == "m_reg_bin":
                ext[:] = scb.mass_to_bin(np.clip(add_m, 20.0, 250.0))
            elif k == "ch_id":
                ext[:] = 0
            elif k == "fold":
                ext[:] = 1
            elif k == "proc_id":
                ext[:] = www_pid
            elif k == "sample_id":
                ext[:] = www_sid
            elif k == "task_id":
                ext[:] = 0
            elif k == "row_idx":
                ext[:] = np.arange(900_000, 900_000 + n_add, dtype=np.int32)
            elif k == "event":
                ext[:] = np.arange(9_000_001, 9_000_001 + n_add, dtype=np.int64)
            elif k == "sig_logit":
                ext[:] = 1.5
            elif k == "w_255":
                ext[:] = 1.25
            elif k == "w_base_sq":
                ext[:] = 1.25 ** 2
            new_cols[k] = np.concatenate([arr, ext])
        pq.write_table(pa.table(new_cols, schema=t.schema), pq_p)


def test_mreg_proxy_pool_membership_bin_migration_and_msd_invariance(tmp_path: Path) -> None:
    p_unbuf = _write_synthetic_stage34_universe(tmp_path / "unbuf", fit_var="m_sd", n_pass_per_sample=400, n_data_pass_sb=600)
    p_buf = _write_synthetic_stage34_universe(tmp_path / "buf", fit_var="m_sd", n_pass_per_sample=400, n_data_pass_sb=600)
    _inject_boundary_rows_into_mc_cache(p_unbuf["mc_cache"], buffered=False)
    _inject_boundary_rows_into_mc_cache(p_buf["mc_cache"], buffered=True)

    intervals = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    b_msd_unbuf = tpl.build_templates_for_thresholds(
        mc_cache_dir=p_unbuf["mc_cache"],
        data_prepass_dir=p_unbuf["data_prepass"],
        data_scored_dir=p_unbuf["data_scored"],
        prod_out=p_unbuf["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=1.25,
        allow_dev_pilot=True,
    )
    b_msd_buf = tpl.build_templates_for_thresholds(
        mc_cache_dir=p_buf["mc_cache"],
        data_prepass_dir=p_buf["data_prepass"],
        data_scored_dir=p_buf["data_scored"],
        prod_out=p_buf["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=1.25,
        allow_dev_pilot=True,
    )
    assert b_msd_unbuf["labels"] == []
    assert b_msd_buf["labels"] == []
    for cname in ("all_had_union", "had_met_guarded"):
        c0 = b_msd_unbuf["categories"][cname]
        c1 = b_msd_buf["categories"][cname]
        np.testing.assert_array_equal(c0["T"], c1["T"])
        np.testing.assert_array_equal(c0["kappa_up"], c1["kappa_up"])
        np.testing.assert_array_equal(c0["kappa_down"], c1["kappa_down"])
        for jv in scb.JET_VARIATIONS:
            np.testing.assert_array_equal(c0["syst_entries"][jv.rsplit("_", 1)[0]]["www"]["regions"]["1"]["mass_bins"][6][f"yield_{jv}"],
                                          c1["syst_entries"][jv.rsplit("_", 1)[0]]["www"]["regions"]["1"]["mass_bins"][6][f"yield_{jv}"])

    # Now test m_reg_w2p on buffered vs unbuffered + exact independent proxy check
    p_mreg = _write_synthetic_stage34_universe(tmp_path / "mreg_buf", fit_var="m_reg_w2p", n_pass_per_sample=400, n_data_pass_sb=600)
    _inject_boundary_rows_into_mc_cache(p_mreg["mc_cache"], buffered=True)
    b_mreg = tpl.build_templates_for_thresholds(
        mc_cache_dir=p_mreg["mc_cache"],
        data_prepass_dir=p_mreg["data_prepass"],
        data_scored_dir=p_mreg["data_scored"],
        prod_out=p_mreg["prod_out"],
        fit_var="m_reg_w2p",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=1.25,
        allow_dev_pilot=True,
    )
    assert tpl.OD5_LABEL in b_mreg["labels"]
    assert scb.MREG_PROXY_JMS_JMR_LABEL in b_mreg["labels"]
    assert scb.MREG_PROXY_PREBUFFERED_CAVEAT_LABEL not in b_mreg["labels"]

    # Data templates must be untouched regardless of jms/jmr nuisances
    b_mreg_no_jms = tpl.build_templates_for_thresholds(
        mc_cache_dir=p_mreg["mc_cache"],
        data_prepass_dir=p_mreg["data_prepass"],
        data_scored_dir=p_mreg["data_scored"],
        prod_out=p_mreg["prod_out"],
        fit_var="m_reg_w2p",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=1.25,
        enabled_nuisances=[n for n in tpl.ALL_14_NUISANCES if n not in ("jms", "jmr")],
        allow_dev_pilot=True,
    )
    for cname in ("all_had_union", "had_met_guarded"):
        np.testing.assert_array_equal(b_mreg["categories"][cname]["data_T"], b_mreg_no_jms["categories"][cname]["data_T"])
        np.testing.assert_array_equal(b_mreg["categories"][cname]["data_counts"], b_mreg_no_jms["categories"][cname]["data_counts"])

    # Independent recomputation of jms_up and jmr_up yields in all_had_union SR 1
    mf_m = json.loads((p_mreg["mc_cache"] / "mc_cache_manifest.json").read_text())
    snames = mf_m["sample_names"]
    www_sid = int(snames.index("www"))
    lut = scb.sample_names_to_u64_table(snames)
    for jv in ("jms_up", "jms_down", "jmr_up", "jmr_down"):
        t_v = pq.read_table(p_mreg["mc_cache"] / f"mc_{jv}.parquet")
        fl = t_v["fold"].to_numpy()
        m_f = np.isin(fl, [1, 2, 3, 4])
        m_reg_sh, in_px, mb_px = scb.apply_mreg_proxy_jms_jmr(
            t_v["m_reg"].to_numpy()[m_f],
            jv,
            sample_id=t_v["sample_id"].to_numpy()[m_f],
            task_id=t_v["task_id"].to_numpy()[m_f],
            row_idx=t_v["row_idx"].to_numpy()[m_f],
            event=t_v["event"].to_numpy()[m_f],
            sample_hash_lut=lut,
        )
        msd = t_v["m_sd"].to_numpy()[m_f]
        in_msd = (msd >= 20.0) & (msd <= 250.0)
        keep = in_px & in_msd
        ch = t_v["ch_id"].to_numpy()[m_f][keep]
        sg = t_v["sig_logit"].to_numpy()[m_f][keep]
        sa = t_v["sample_id"].to_numpy()[m_f][keep]
        w = t_v["w_255"].to_numpy()[m_f][keep] * 1.25
        mb = mb_px[keep]
        cm = np.isin(ch, [0, 2, 3, 4]) & (sa == www_sid)
        reg = tpl.assign_intervals(sg[cm], intervals["all_had_union"])
        sr1 = reg == 1
        exp_bins = np.bincount(mb[cm][sr1], weights=w[cm][sr1], minlength=tpl.N_MASS_BINS)
        got_bins = np.array(
            [
                b_mreg["categories"]["all_had_union"]["syst_entries"][jv.rsplit("_", 1)[0]]["www"]["regions"]["1"]["mass_bins"][j][
                    f"yield_{jv}"
                ]
                for j in range(tpl.N_MASS_BINS)
            ]
        )
        np.testing.assert_allclose(got_bins, exp_bins, rtol=1e-12, atol=1e-12)

    if HAS_JAX:
        g_mreg = tpl.build_1d_score_grid_for_diffopt(
            mc_cache_dir=p_mreg["mc_cache"],
            data_prepass_dir=p_mreg["data_prepass"],
            data_scored_dir=p_mreg["data_scored"],
            prod_out=p_mreg["prod_out"],
            fit_var="m_reg_w2p",
            split_mode="2ch",
            test_fold=0,
            n_score_bins=64,
            allow_dev_pilot=True,
        )
        assert scb.MREG_PROXY_JMS_JMR_LABEL in g_mreg["labels"]
        # Grid Yjet sum over all score bins (va split, expo=5.0) must match build_templates_for_thresholds on va_fold=[1]
        b_va = tpl.build_templates_for_thresholds(
            mc_cache_dir=p_mreg["mc_cache"],
            data_prepass_dir=p_mreg["data_prepass"],
            data_scored_dir=p_mreg["data_scored"],
            prod_out=p_mreg["prod_out"],
            fit_var="m_reg_w2p",
            split_mode="2ch",
            intervals_by_cat={"all_had_union": [(-100.0, float("inf"))], "had_met_guarded": [(-100.0, float("inf"))]},
            folds=[1],
            exposure=5.0,
            allow_dev_pilot=True,
        )
        for j_idx, jv in enumerate(g_mreg["req_jet_vars"]):
            y_grid_tot = g_mreg["categories"]["all_had_union"]["Yjet"][1, j_idx, :, :4, :].sum(axis=0)
            y_tpl_tot = np.zeros((4, tpl.N_MASS_BINS), dtype=np.float64)
            s_y_key = f"yield_{jv}"
            jbase = jv.rsplit("_", 1)[0]
            for sname, ent in b_va["categories"]["all_had_union"]["syst_entries"][jbase].items():
                sp = int(b_va["sample_proc_stat"][b_va["sample_names"].index(sname)])
                if sp < 4:
                    y_tpl_tot[sp] += np.array([mb[s_y_key] for mb in ent["regions"]["1"]["mass_bins"]])
            np.testing.assert_allclose(y_grid_tot, y_tpl_tot, rtol=1e-11, atol=1e-11)

    # Test build_mc_cache + build_mc_fail_subbands buffering in vvv_py (where xgboost is installed)
    try:
        import pandas  # noqa: F401
        import xgboost  # noqa: F401
    except ImportError:
        return
    smoke_xgb = DATA_DIR / "stage2_smoke_g2a_fix" / "a_ref_xgb_tailfp"
    if not smoke_xgb.is_dir():
        return
    from stage34.test_stage34_part1 import _make_synthetic_df

    prod_b = tmp_path / "prod_buf_e2e"
    (prod_b / "meta").mkdir(parents=True)
    (prod_b / "parquet").mkdir(parents=True)
    (prod_b / "parquet_vars" / "jms_up").mkdir(parents=True)
    df_nom = _make_synthetic_df(16, seed=11, is_mc=1)
    df_nom.loc[:, "ak8_0_vsc"] = 0.80
    df_nom.loc[:7, ["ak8_1_vsc", "fit_vsc"]] = 0.40
    df_nom.loc[8:, ["ak8_1_vsc", "fit_vsc"]] = 0.04
    df_nom.loc[:, "fit_m_sd"] = df_nom["ak8_1_m_sd"]
    df_nom.loc[:, "fit_m_reg_w2p"] = df_nom["ak8_1_m_reg_w2p"]
    df_jms = df_nom.copy()
    # Set row 0 (Pass) and row 8 (Fail_near) to m_reg=19.70 (outside raw [20, 250], enters under jms_up *1.0269 = 20.23)
    df_jms.loc[0, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 19.70
    df_jms.loc[8, ["ak8_1_m_reg_w2p", "fit_m_reg_w2p"]] = 19.70
    p_n = prod_b / "parquet" / "task_000_www_c00.parquet"
    p_j = prod_b / "parquet_vars" / "jms_up" / "task_000_www_c00.parquet"
    pq.write_table(pa.Table.from_pydict({c: df_nom[c].to_numpy() for c in df_nom.columns}), p_n)
    pq.write_table(pa.Table.from_pydict({c: df_jms[c].to_numpy() for c in df_jms.columns}), p_j)
    (prod_b / "sample_norm.json").write_text(
        json.dumps({"www": {"sample": "www", "process_class": "VVV", "xsec_fb": 232.8, "sum_genw_processed": 100.0, "weight_255_scale": 1.5}})
    )
    (prod_b / "meta" / "task_000_www_c00.json").write_text(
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
                "paths_by_key": {"nominal": str(p_n), "jms_up": str(p_j)},
            }
        )
    )
    mc_b_out = tmp_path / "mc_buf_built"
    mf_b = scb.build_mc_cache(
        smoke_xgb,
        mc_b_out,
        prod_out=prod_b,
        variations=("nominal", "jms_up"),
        folds=(0, 1, 2, 3, 4),
        require_converged=False,
        dev_single_model_fold=0,
    )
    assert mf_b["mreg_proxy_pool_buffered"] is True
    assert mf_b["variation_reports"]["jms_up"]["n_pass_mreg_proxy_extra"] == 1
    with np.load(mc_b_out / "mc_fail_hists_jms_up.npz", allow_pickle=False) as zj:
        assert "fail_subbands_mreg_proxy_counts" in zj.files
        assert int(zj["fail_subbands_mreg_proxy_counts"].sum()) == int(zj["fail_subbands_mreg_counts"].sum()) + 1
        assert int(zj["fail_subbands_msd_counts"].sum()) == int(zj["fail_subbands_mreg_counts"].sum())

    fs_b = tmp_path / "fs_buf"
    fs_mf = scb.build_mc_fail_subbands(fs_b, prod_out=prod_b, variations=("nominal", "jms_up"))
    assert fs_mf["mreg_proxy_fail_subbands_buffered"] is True
    att_b = tmp_path / "att_buf"
    scb.attach_mc_fail_subbands(mc_b_out, [fs_b], att_b)
    with np.load(att_b / "mc_fail_hists_jms_up.npz", allow_pickle=False) as za, np.load(mc_b_out / "mc_fail_hists_jms_up.npz", allow_pickle=False) as zb:
        np.testing.assert_array_equal(za["fail_near_mreg_proxy_counts"], zb["fail_near_mreg_proxy_counts"])


def test_mreg_proxy_labels_and_provenance(tmp_path: Path) -> None:
    p_unbuf = _write_synthetic_stage34_universe(tmp_path / "unbuf", fit_var="m_reg_w2p", n_pass_per_sample=400, n_data_pass_sb=600)
    intervals = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    b_unbuf = tpl.build_templates_for_thresholds(
        mc_cache_dir=p_unbuf["mc_cache"],
        data_prepass_dir=p_unbuf["data_prepass"],
        data_scored_dir=p_unbuf["data_scored"],
        prod_out=p_unbuf["prod_out"],
        fit_var="m_reg_w2p",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[0],
        exposure=1.0,
        allow_dev_pilot=True,
    )
    assert tpl.OD5_LABEL in b_unbuf["labels"]
    assert scb.MREG_PROXY_JMS_JMR_LABEL in b_unbuf["labels"]
    assert scb.MREG_PROXY_PREBUFFERED_CAVEAT_LABEL in b_unbuf["labels"]
    assert b_unbuf["mreg_jms_jmr_proxy"]["enabled"] is True
    assert b_unbuf["mreg_jms_jmr_proxy"]["hash_key_fields"] == ["sample_name", "task_id", "row_idx", "event"]
    assert b_unbuf["mreg_jms_jmr_proxy"]["seed"] == f"0x{int(scb.MREG_JMR_PROXY_SEED):016x}"

    # Sideband-only sample (zero yield in [50, 150] GeV window, nonzero yield in bin 21) must not return None
    y_sb = np.zeros((2, tpl.N_MASS_BINS), dtype=np.float64)
    v_sb = np.zeros((2, tpl.N_MASS_BINS), dtype=np.float64)
    y_sb[1, 21] = 3.0
    v_sb[1, 21] = 1.5
    sb_ent = tpl._build_updown_sample_entry("pileup", (y_sb, v_sb), (y_sb * 1.05, v_sb * 1.1), (y_sb * 0.95, v_sb * 0.9), [1])
    assert sb_ent is not None
    assert abs(float(sb_ent["regions"]["1"]["mass_bins"][21]["yield"]) - 3.0) < 1e-12

    b_unbuf["stage3_gate"] = {"stage3_gate_passed": True, "stage3_gate_reasons": [], "va_fit_ok": True, "used_nonconverged_spur_fallback": False, "max_abs_z_spur": 0.2, "max_z_spur_threshold": 1.0}
    tpl_dir = tpl.save_fold_templates(b_unbuf, tmp_path / "fold0_tpl")
    tpl_js = json.loads((tpl_dir / "fold_templates.json").read_text())
    assert tpl_js["labels"] == b_unbuf["labels"]
    assert tpl_js["mreg_jms_jmr_proxy"]["enabled"] is True

    if HAS_JAX:
        comb = ceval.evaluate_combine([tpl_dir], tmp_path / "comb", allow_dev_pilot=True, allow_single_fold_pilot=True)
        assert comb["labels"] == b_unbuf["labels"]
        assert comb["mreg_jms_jmr_proxy"]["seed"] == f"0x{int(scb.MREG_JMR_PROXY_SEED):016x}"


def test_shared_pass_multi_edge_parity_and_tf_uncertainty(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path, fit_var="m_reg_w2p", n_pass_per_sample=400, n_data_pass_sb=600)
    intervals = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    pass_state = tpl._accumulate_pass_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_reg_w2p",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1, 2, 3, 4],
        exposure=1.25,
        allow_dev_pilot=True,
    )
    for edge in scb.VALID_FAIL_NEAR_MIN_VSC:
        b_shared = tpl._assemble_bundle_from_pass_and_fail(pass_state, fail_near_min_vsc=edge)
        b_direct = tpl.build_templates_for_thresholds(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            fit_var="m_reg_w2p",
            split_mode="2ch",
            intervals_by_cat=intervals,
            folds=[1, 2, 3, 4],
            exposure=1.25,
            fail_near_min_vsc=edge,
            allow_dev_pilot=True,
        )
        for cname in ("all_had_union", "had_met_guarded"):
            cs = b_shared["categories"][cname]
            cd = b_direct["categories"][cname]
            np.testing.assert_array_equal(cs["T"], cd["T"])
            np.testing.assert_array_equal(cs["S2"], cd["S2"])
            np.testing.assert_array_equal(cs["kappa_up"], cd["kappa_up"])
            np.testing.assert_array_equal(cs["kappa_down"], cd["kappa_down"])
            assert cs["raw_fail_near_counts"] == cd["raw_fail_near_counts"]
            assert cs["raw_fail_near_counts"]["data_total"] > 0
            assert cs["raw_fail_near_counts"]["mc_total"] > 0
            assert cs["tf_uncertainty"]["rel_sigma_tf_total_win"] > 0.0


def test_oq9_decision_selection_and_no_passing_edge() -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    entries_pass = [
        {"edge": 0.01, "stage3_gate_all_folds_passed": False, "combine_full_nominal_fit_ok": True, "Z_combine_s1": 0.90},
        {"edge": 0.02, "stage3_gate_all_folds_passed": True, "combine_full_nominal_fit_ok": True, "Z_combine_s1": 0.42},
        {"edge": 0.03, "stage3_gate_all_folds_passed": True, "combine_full_nominal_fit_ok": True, "Z_combine_s1": 0.55},
        {"edge": 0.05, "stage3_gate_all_folds_passed": True, "combine_full_nominal_fit_ok": False, "Z_combine_s1": 0.80},
    ]
    d1 = escan.select_fail_near_edge(entries_pass)
    assert d1["status"] == "selected"
    assert d1["selected_edge"] == 0.03
    assert d1["passing_edges"] == [0.02, 0.03]
    assert d1["decided_by"] == "user #238"
    assert d1["stop_recommended"] is False
    assert "largest" in d1["rule"].lower()

    entries_fail = [
        {"edge": e, "stage3_gate_all_folds_passed": False, "combine_full_nominal_fit_ok": True, "Z_combine_s1": 0.5}
        for e in (0.01, 0.02, 0.03, 0.05)
    ]
    d2 = escan.select_fail_near_edge(entries_fail)
    assert d2["status"] == "no edge passes"
    assert d2["selected_edge"] is None
    assert d2["selected_Z_combine_s1"] is None
    assert d2["decided_by"] == "user #238"
    assert d2["stop_recommended"] is True


def test_oq10_checkpoint_selection_and_no_passing_gate_fail(tmp_path: Path) -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")

    # 1. Unit tests of OQ-10 checkpoint selection (min va_loss among va_fit_ok & max|Z_spur| < 1.0)
    # Step 0 has lowest va_loss (-0.90) but fails closure (|Z_spur|=1.25 >= 1.0);
    # Step 10 has even lower loss (-2.00) but va_fit_ok=False;
    # Step 20 passes closure (|Z_spur|=0.65 < 1.0, va_loss=-0.40);
    # Step 30 passes closure with higher loss (-0.30). Must select Step 20.
    hist_mixed = [
        {"step": 0, "tau": 0.35, "va_loss": -0.90, "va_Z": 0.90, "va_fit_ok": True, "va_Z_spur": {"cat0": 1.25}},
        {"step": 10, "tau": 0.20, "va_loss": -2.00, "va_Z": 2.00, "va_fit_ok": False, "va_Z_spur": {"cat0": 0.10}},
        {"step": 20, "tau": 0.10, "va_loss": -0.40, "va_Z": 0.40, "va_fit_ok": True, "va_Z_spur": {"cat0": -0.65}},
        {"step": 30, "tau": 0.03, "va_loss": -0.30, "va_Z": 0.30, "va_fit_ok": True, "va_Z_spur": {"cat0": 0.20}},
    ]
    sel1 = dopt.select_diffopt_checkpoint(hist_mixed)
    assert sel1["passed"] is True
    assert sel1["selected_step"] == 20
    assert sel1["selected_index"] == 2
    assert sel1["n_checkpoints_passing_closure"] == 2
    assert sel1["decided_by"] == "user #238"

    # None passing (including exact boundary max|Z_spur| == 1.0): gate must fail with NO fallback
    hist_none = [
        {"step": 0, "tau": 0.35, "va_loss": -0.90, "va_Z": 0.90, "va_fit_ok": True, "va_Z_spur": {"cat0": 1.00}},
        {"step": 10, "tau": 0.10, "va_loss": -0.50, "va_Z": 0.50, "va_fit_ok": False, "va_Z_spur": {"cat0": 0.20}},
    ]
    sel_none = dopt.select_diffopt_checkpoint(hist_none)
    assert sel_none["passed"] is False
    assert sel_none["selected_step"] is None
    assert sel_none["selected_index"] is None
    assert sel_none["selected_checkpoint"] is None
    assert sel_none["reason"] == "no_checkpoint_passes_closure"
    gate_none = dopt.evaluate_stage3_gate(sel_none["selected_checkpoint"])
    assert gate_none["stage3_gate_passed"] is False
    assert "no_checkpoint_passes_closure" in gate_none["stage3_gate_reasons"]

    # 2. Real JAX DiffOpt tests:
    # (a) Every evaluated checkpoint records va_loss, va_fit_ok, max_abs_z_spur, passes_closure
    paths = _write_synthetic_stage34_universe(tmp_path / "oq10", fit_var="m_reg_w2p", n_pass_per_sample=12000, n_data_pass_sb=12000)
    grid = tpl.build_1d_score_grid_for_diffopt(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_reg_w2p",
        split_mode="2ch",
        test_fold=0,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    res_real = dopt.optimize_1d_diffopt(
        grid,
        {"all_had_union": 2, "had_met_guarded": 1},
        steps=10,
        eval_every=5,
        lr=0.04,
        lambda_spur=1.0,
        max_z_spur_threshold=1.0,
    )
    h = res_real["history"]
    assert len(h) == 3
    for rec in h:
        for req_k in ("step", "va_loss", "va_fit_ok", "max_abs_z_spur", "passes_closure"):
            assert req_k in rec
    sel_r = res_real["checkpoint_selection"]
    assert sel_r["decided_by"] == "user #238"
    assert sel_r["passed"] is True
    assert res_real["best_va_checkpoint"]["step"] == sel_r["selected_step"]
    assert float(res_real["best_va_checkpoint"]["max_abs_z_spur"]) < 1.0
    assert res_real["best_va_checkpoint"]["va_fit_ok"] is True

    # (b) No checkpoint passes closure -> run_diffopt_fold fails gate with no fallback and edge scan stops cleanly
    fc_fail = dopt.run_diffopt_fold(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=tmp_path / "diffopt_no_pass",
        fit_var="m_reg_w2p",
        split_mode="2ch",
        test_fold=0,
        k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        steps=4,
        eval_every=2,
        n_score_bins=64,
        allow_dev_pilot=True,
        max_z_spur_threshold=1e-6,
    )
    assert fc_fail["stage3_gate"]["stage3_gate_passed"] is False
    assert fc_fail["selected_step"] is None
    assert fc_fail["best_va_checkpoint"] is None
    assert fc_fail["projected_thresholds"] is None
    assert fc_fail["test_fold_templates_dir"] is None
    assert len(fc_fail["history"]) == 3


def test_edge_scan_and_full_chain_synthetic_e2e(tmp_path: Path) -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    paths = _write_synthetic_stage34_universe(tmp_path / "syn", fit_var="m_reg_w2p", n_pass_per_sample=12000, n_data_pass_sb=12000)
    scan_dir = tmp_path / "scan_out"
    res = escan.run_edge_scan(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=scan_dir,
        fit_var="m_reg_w2p",
        split_mode="2ch",
        k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        folds=[0],
        variance_mode="projected_run3",
        edges=(0.01, 0.02, 0.03, 0.05),
        steps=10,
        eval_every=5,
        n_score_bins=64,
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
    )
    assert [e["edge"] for e in res["edges_summary"]] == [0.01, 0.02, 0.03, 0.05]
    assert "0" in res["edge001_va_crosscheck"]
    assert res["oq9_decision"]["decided_by"] == "user #238"
    assert res["selected_edge"] == res["oq9_decision"]["selected_edge"]
    assert (scan_dir / "edge_scan_summary.json").is_file()
    assert (scan_dir / "edge_decision.json").is_file()
    assert (scan_dir / "edge_scan_table.md").is_file()
    ed_dec = json.loads((scan_dir / "edge_decision.json").read_text())
    assert ed_dec["decided_by"] == "user #238"
    assert ed_dec["selected_edge"] == res["selected_edge"]
    for ent in res["edges_summary"]:
        assert ent["parity_pass"] is True
        assert ent["raw_fail_near_counts_total"]["data_total"] > 0
        assert ent["raw_fail_near_counts_total"]["mc_total"] > 0

    # Reference DiffOpt OQ-10 failure propagates cleanly to edge_scan "no edge passes"
    fail_ref_dir = tmp_path / "fail_ref_fold0"
    fc_fail_ref = dopt.run_diffopt_fold(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=fail_ref_dir,
        fit_var="m_reg_w2p",
        split_mode="2ch",
        test_fold=0,
        k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        steps=2,
        eval_every=2,
        n_score_bins=64,
        allow_dev_pilot=True,
        max_z_spur_threshold=1e-6,
    )
    assert fc_fail_ref["stage3_gate"]["stage3_gate_passed"] is False
    no_pass_dir = tmp_path / "scan_no_pass"
    no_pass_scan = escan.run_edge_scan(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=no_pass_dir,
        fit_var="m_reg_w2p",
        split_mode="2ch",
        k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        folds=[0],
        ref_diffopt_dirs=[fail_ref_dir],
        edges=(0.01, 0.02),
        n_score_bins=64,
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
    )
    assert no_pass_scan["selected_edge"] is None
    assert no_pass_scan["oq9_decision"]["status"] == "no edge passes"
    assert no_pass_scan["oq9_decision"]["stop_recommended"] is True
    assert json.loads((no_pass_dir / "edge_decision.json").read_text())["stop_recommended"] is True

    # Check `#241` embedded scaled_current_reference & refusal of standalone scaled_current DiffOpt/scan
    assert res["scaled_current_reference"] is not None
    assert res["scaled_current_reference"]["variance_mode"] == "scaled_current"
    assert res["scaled_current_reference"]["decided_by"] == "user #241"
    assert res["scaled_current_reference"]["parity"]["full_nominal"]["parity_pass"] is True
    assert res["scaled_current_reference"]["test_fold_closure"]["va_Z_spur"] == res["edges_summary"][0]["test_fold_closure"]["va_Z_spur"] or any(
        abs(float(e["edge"]) - float(res["selected_edge"])) < 1e-12
        and e["test_fold_closure"]["va_Z_spur"] == res["scaled_current_reference"]["test_fold_closure"]["va_Z_spur"]
        for e in res["edges_summary"]
    )
    assert "runtime_provenance" in res

    with pytest.raises(ValueError, match="user #241"):
        dopt.run_diffopt_fold(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            out_dir=tmp_path / "refuse_dopt",
            fit_var="m_reg_w2p",
            split_mode="2ch",
            test_fold=0,
            k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
            variance_mode="scaled_current",
        )
    with pytest.raises(ValueError, match="user #241"):
        escan.run_edge_scan(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            out_dir=tmp_path / "refuse_scan",
            fit_var="m_reg_w2p",
            split_mode="2ch",
            k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
            folds=[0],
            variance_mode="scaled_current",
            allow_dev_pilot=True,
            allow_single_fold_pilot=True,
        )

    # Full-chain run at a non-0.01 edge
    fc_dir = tmp_path / "full_chain_003"
    fc = escan.run_full_chain_at_edge(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=fc_dir,
        fit_var="m_reg_w2p",
        split_mode="2ch",
        k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        fail_near_min_vsc=0.03,
        folds=[0],
        steps=10,
        eval_every=5,
        n_score_bins=64,
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
    )
    assert abs(float(fc["combine"]["fail_near_min_vsc"]) - 0.03) <= 1e-12
    assert fc["combine"]["parity"]["full_nominal"]["parity_pass"] is True
    assert fc["scaled_current_reference"]["parity"]["full_nominal"]["parity_pass"] is True
    assert scb.MREG_PROXY_JMS_JMR_LABEL in fc["combine"]["labels"]


def test_wide_spurious_signal_invariance_and_bound_gate() -> None:
    if not HAS_JAX:
        pytest.skip("JAX not available in this environment")
    import jax.numpy as jnp
    from vvv_diffopt import stats

    rng = np.random.default_rng(20261215)
    edges = jnp.asarray(tpl.MASS_EDGES, dtype=jnp.float64)
    j_bins = tpl.N_MASS_BINS
    sp = stats.ModelSpec(n_regions=2, n_bins=j_bins, tfmc_order=1, lnn_names=(), qcd_bounds=True)

    # Plant large true |mu_hat| > 15 by making signal template small relative to linear bias in QCD peak
    T = np.zeros((5, 2, j_bins), dtype=np.float64)
    S2 = np.zeros((5, 2, j_bins), dtype=np.float64)
    # Fail_near QCD + SR1 QCD
    T[stats.QCD, 0, :] = 120.0
    S2[stats.QCD, 0, :] = 60.0
    T[stats.QCD, 1, :] = 40.0 * (1.0 + 0.05 * (np.arange(j_bins) - 10) / 10.0)
    S2[stats.QCD, 1, :] = 20.0
    # EWK small
    T[tpl.STAT_VV, :, :] = 2.0
    S2[tpl.STAT_VV, :, :] = 0.5
    # Signal peak at [80, 110] GeV very tiny so mu_hat ~ -30..-50 (hits -5 in unscaled box)
    sig_shape = np.exp(-0.5 * ((tpl.MASS_CENTRES - 90.0) / 12.0) ** 2)
    T[stats.SIGNAL, 1, :] = 0.15 * sig_shape
    S2[stats.SIGNAL, 1, :] = 0.01 * sig_shape
    T[stats.SIGNAL, 0, :] = 0.002 * sig_shape
    S2[stats.SIGNAL, 0, :] = 1e-4 * sig_shape
    used = np.ones(j_bins, dtype=bool)
    kup = jnp.ones((0, 5, 2, j_bins), dtype=jnp.float64)
    kdn = jnp.ones((0, 5, 2, j_bins), dtype=jnp.float64)

    inp = stats.prepare_inputs(
        sp,
        jnp.asarray(T),
        jnp.asarray(S2),
        kup,
        kdn,
        edges,
        used=jnp.asarray(used),
    )
    truth = inp["T"][1 : stats.QCD].sum(axis=0) + inp["T"][stats.QCD]
    sig_truth = stats.sqrt_variance(inp["mc_variance"][stats.QCD]).at[0].set(0.0)

    # Inject bias exceeding nominal -5 box: perturb SR1 QCD by negative signal-like bump of -20 units
    T_bias = T.copy()
    T_bias[stats.QCD, 1, :] = np.maximum(T_bias[stats.QCD, 1, :] - 4.0 * sig_shape, 1.0)
    inp_b = stats.prepare_inputs(sp, jnp.asarray(T_bias), jnp.asarray(S2), kup, kdn, edges, used=jnp.asarray(used))
    truth_b = inp_b["T"][1 : stats.QCD].sum(axis=0) + inp_b["T"][stats.QCD]
    sig_b = stats.sqrt_variance(inp_b["mc_variance"][stats.QCD]).at[0].set(0.0)

    # Confirm unscaled stats.spurious_signal hits -5.0 bound while evaluate_spurious_signal_wide escapes bound
    _, mu_raw, _, _, st_raw = stats.spurious_signal(
        sp, inp_b, inp_b, truth_b, truth_b, sig_b, return_deviance=True, return_fit_status=True, paired=True
    )
    assert bool(st_raw["spurious_mu_at_bound"]) is True
    assert abs(float(mu_raw) - (-5.0)) < 1e-4

    zs1, mu1, ok1, ab1, *_ = dopt.evaluate_spurious_signal_wide(
        sp, inp_b, inp_b, truth_b, truth_b, sig_b, paired=True
    )
    assert bool(ab1) is False
    assert bool(ok1) is True
    assert float(mu1) < -10.0

    # Exact scale invariance when scaling T[SIGNAL] by 0.25 and S2[SIGNAL] by 0.25^2
    T_sc = T_bias.copy()
    S2_sc = S2.copy()
    T_sc[stats.SIGNAL] *= 0.25
    S2_sc[stats.SIGNAL] *= 0.0625
    inp_sc = stats.prepare_inputs(sp, jnp.asarray(T_sc), jnp.asarray(S2_sc), kup, kdn, edges, used=jnp.asarray(used))
    zs2, mu2, ok2, ab2, *_ = dopt.evaluate_spurious_signal_wide(
        sp, inp_sc, inp_sc, truth_b, truth_b, sig_b, paired=True
    )
    assert bool(ab2) is False
    assert bool(ok2) is True
    assert abs(float(zs1) - float(zs2)) < 1e-8
    assert abs(float(mu2) - 4.0 * float(mu1)) < 1e-4

    # Gate & checkpoint selection must fail when mu_at_bound=True even if |Z_spur| < 1.0
    gate_bnd = dopt.evaluate_stage3_gate(
        {"va_fit_ok": True, "va_Z_spur": {"cat0": 0.4}, "any_mu_at_bound": True},
        False,
    )
    assert gate_bnd["stage3_gate_passed"] is False
    assert "spur_mu_at_bound" in gate_bnd["stage3_gate_reasons"]
    sel_bnd = dopt.select_diffopt_checkpoint(
        [{"step": 0, "tau": 0.1, "va_loss": -1.0, "va_Z": 1.0, "va_fit_ok": True, "va_Z_spur": {"cat0": 0.2}, "any_mu_at_bound": True}]
    )
    assert sel_bnd["passed"] is False
    _ = rng  # keep ruff clean if present


def test_multi_checkpoint_pass_accumulation_parity(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path, fit_var="m_reg_w2p", n_pass_per_sample=400, n_data_pass_sb=600)
    iv0 = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    iv1 = {"all_had_union": [(1.5, float("inf")), (0.0, 1.5)], "had_met_guarded": [(0.2, float("inf"))]}
    states = tpl._accumulate_pass_for_multi_checkpoints(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_reg_w2p",
        split_mode="2ch",
        intervals_by_ckpt=[iv0, iv1, iv0],
        folds=[1],
        exposure=5.0,
        data_folds=[1, 2, 3, 4],
        data_exposure=1.25,
        allow_dev_pilot=True,
    )
    assert len(states) == 3
    for iv, st_m in ((iv0, states[0]), (iv1, states[1]), (iv0, states[2])):
        b_m = tpl._assemble_bundle_from_pass_and_fail(st_m, fail_near_min_vsc=0.01, allow_zero_sr_qcd=True)
        b_s = tpl._assemble_bundle_from_pass_and_fail(
            tpl._accumulate_pass_for_thresholds(
                mc_cache_dir=paths["mc_cache"],
                data_prepass_dir=paths["data_prepass"],
                data_scored_dir=paths["data_scored"],
                prod_out=paths["prod_out"],
                fit_var="m_reg_w2p",
                split_mode="2ch",
                intervals_by_cat=iv,
                folds=[1],
                exposure=5.0,
                data_folds=[1, 2, 3, 4],
                data_exposure=1.25,
                allow_dev_pilot=True,
            ),
            fail_near_min_vsc=0.01,
            allow_zero_sr_qcd=True,
        )
        for cname in ("all_had_union", "had_met_guarded"):
            np.testing.assert_array_equal(b_m["categories"][cname]["T"], b_s["categories"][cname]["T"])
            np.testing.assert_array_equal(b_m["categories"][cname]["S2"], b_s["categories"][cname]["S2"])
            np.testing.assert_array_equal(b_m["categories"][cname]["data_T"], b_s["categories"][cname]["data_T"])


def test_tf_ftest_order_selection_and_gof_inflation(tmp_path: Path) -> None:
    edges = tpl.MASS_EDGES
    sb_mask = tpl.SIDEBAND_MASK
    used = np.ones(tpl.N_MASS_BINS, dtype=bool)
    centres = tpl.MASS_CENTRES
    x = (centres - centres[0]) / max(centres[-1] - centres[0], 1e-6) - 0.5

    rng = np.random.default_rng(12345)
    # Planted log-TF polynomials of degree 0, 1, 2, 3 (noiseless + noisy chi2~ndf) -> F-test recovers exact degree
    F = np.full(tpl.N_MASS_BINS, 50000.0, dtype=np.float64)
    F2 = np.full(tpl.N_MASS_BINS, 100.0, dtype=np.float64)
    true_coefs = {
        0: np.array([-2.0]),
        1: np.array([-2.0, 0.4]),
        2: np.array([-2.0, 0.3, -0.8]),
        3: np.array([-2.0, 0.2, -1.5, 1.5]),
        4: np.array([-2.0, 0.15, -1.2, 0.9, -2.5]),
    }
    for ord_true, coefs in true_coefs.items():
        log_tf = sum(float(c) * (x ** k) for k, c in enumerate(coefs))
        A_exact = F * np.exp(log_tf)
        A2 = 0.01 * A_exact
        ft_ex = tpl.select_tf_order_ftest(A_exact, A2, F, F2, edges=edges, fit_mask=sb_mask, used=used)
        assert ft_ex["method"] == "all_orders_ftest"
        assert ft_ex["decided_by"] == "user #242"
        assert ft_ex["chosen_order"] == ord_true, f"Noiseless order {ord_true} got {ft_ex['chosen_order']}: {ft_ex['comparisons']}"

        # Also test with seeded statistical jitter where chi2/ndf ~ O(1)
        sigma_r = np.sqrt(A2 / (F ** 2) + ((A_exact / F) ** 2) * F2 / (F ** 2))
        r_noisy = (A_exact / F) + 0.05 * sigma_r * rng.normal(size=tpl.N_MASS_BINS)
        A_noisy = F * np.maximum(r_noisy, 1e-6)
        ft_ns = tpl.select_tf_order_ftest(A_noisy, A2, F, F2, edges=edges, fit_mask=sb_mask, used=used)
        assert ft_ns["chosen_order"] == ord_true, f"Noisy order {ord_true} got {ft_ns['chosen_order']}: {ft_ns['comparisons']}"

    # GoF error inflation when chi2/ndf > 1.0
    data_T = np.zeros((2, tpl.N_MASS_BINS), dtype=np.float64)
    data_S2 = np.zeros((2, tpl.N_MASS_BINS), dtype=np.float64)
    ewk_T = np.full((2, tpl.N_MASS_BINS), 5.0, dtype=np.float64)
    ewk_S2 = np.full((2, tpl.N_MASS_BINS), 0.5, dtype=np.float64)
    wiggle = np.where((np.arange(tpl.N_MASS_BINS) % 2) == 0, 1.05, 0.95)
    data_T[0] = 2000.0
    data_S2[0] = 50.0
    data_T[1] = 200.0 * wiggle
    data_S2[1] = 20.0
    qcd_res = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
        data_T,
        data_S2,
        data_T[0] * 0.5,
        data_S2[0] * 0.25,
        ewk_T,
        ewk_S2,
        ewk_T[0] * 0.5,
        ewk_S2[0] * 0.25,
        R_base=np.ones(tpl.N_MASS_BINS, dtype=np.float64),
        tfmc_order=1,
    )
    tfu = qcd_res["tf_uncertainty"]
    assert float(tfu["chi2_per_ndf"]) > 1.0
    assert float(tfu["gof_scale"]) > 1.0
    assert bool(tfu["gof_inflated"]) is True
    assert all(e > er for e, er in zip(tfu["param_errors"], tfu["param_errors_raw"]))
    assert float(tfu["rel_sigma_tf_shape_win"]) > float(tfu["rel_sigma_tf_shape_win_raw"]) > 0.0

    # Combine / JAX parity across forced TF orders 0..3 when HAS_JAX is True
    if HAS_JAX:
        paths = _write_synthetic_stage34_universe(tmp_path / "ord_par", fit_var="m_sd", n_pass_per_sample=1000, n_data_pass_sb=2000)
        iv = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
        for ord_t in (0, 1, 2, 3):
            b = tpl.build_templates_for_thresholds(
                mc_cache_dir=paths["mc_cache"],
                data_prepass_dir=paths["data_prepass"],
                data_scored_dir=paths["data_scored"],
                prod_out=paths["prod_out"],
                fit_var="m_sd",
                split_mode="2ch",
                intervals_by_cat=iv,
                folds=[0],
                exposure=1.0,
                tfmc_order_by_cat={"all_had_union": ord_t, "had_met_guarded": ord_t},
                allow_dev_pilot=True,
            )
            b["stage3_gate"] = {
                "stage3_gate_passed": True,
                "stage3_gate_reasons": [],
                "va_fit_ok": True,
                "used_nonconverged_spur_fallback": False,
                "any_mu_at_bound": False,
                "max_abs_z_spur": 0.1,
                "max_z_spur_threshold": 1.0,
            }
            td = tpl.save_fold_templates(b, tmp_path / f"tpl_ord_{ord_t}")
            cres = ceval.evaluate_combine([td], tmp_path / f"comb_ord_{ord_t}", allow_dev_pilot=True, allow_single_fold_pilot=True)
            assert cres["tfmc_order_by_cat"] == {"all_had_union": ord_t, "had_met_guarded": ord_t}
            assert cres["parity"]["full_nominal"]["parity_pass"] is True


def test_binding_5fold_floors_and_escalation(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path, fit_var="m_reg_w2p", n_pass_per_sample=500, n_data_pass_sb=800)
    iv = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    fold_dirs = []
    for f in range(5):
        b = tpl.build_templates_for_thresholds(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            fit_var="m_reg_w2p",
            split_mode="2ch",
            intervals_by_cat=iv,
            folds=[f],
            exposure=1.0,
            allow_dev_pilot=True,
        )
        # Force 5-fold summed N_raw_QCD_pk in all_had_union SR 1 to 2 (<3): 0 on folds 0,1,2 and 1 on folds 3,4
        b["categories"]["all_had_union"]["floors"]["n_raw_qcd_pk"][0] = 1 if f >= 3 else 0
        b["categories"]["all_had_union"]["floors"]["min_raw_qcd_pk"] = min(b["categories"]["all_had_union"]["floors"]["n_raw_qcd_pk"])
        b["categories"]["all_had_union"]["floors"]["passes_floor_ge3"] = False
        b["stage3_gate"] = {
            "stage3_gate_passed": True,
            "stage3_gate_reasons": [],
            "va_fit_ok": True,
            "used_nonconverged_spur_fallback": False,
            "any_mu_at_bound": False,
            "max_abs_z_spur": 0.1,
            "max_z_spur_threshold": 1.0,
        }
        fold_dirs.append(tpl.save_fold_templates(b, tmp_path / f"f_{f}"))

    summed = tpl.load_and_sum_fold_templates(fold_dirs, allow_dev_pilot=True)
    sf = summed["summed_floors_summary"]
    assert sf["binding"] is True
    assert sf["all_categories_pass"] is False
    assert sf["decided_by"] == "user #241 / #250 Q4"
    assert any(r["category"] == "all_had_union" and r["sr"] == 1 and r["n_raw_qcd_pk"] == 2 for r in sf["failing_srs"])

    if HAS_JAX:
        comb_fail = ceval.evaluate_combine(fold_dirs, tmp_path / "comb_floor_fail", allow_dev_pilot=True)
        assert comb_fail["summed_floors_binding"] is True
        assert comb_fail["summed_floors_passed"] is False
        assert comb_fail["floor_gate_status"] == "FAILED_BINDING_5FOLD_FLOORS"
        assert comb_fail["overall_gate_passed"] is False

        # select_fail_near_edge must skip floor-failing 5-fold edges
        d_fl = escan.select_fail_near_edge(
            [
                {
                    "edge": 0.01,
                    "stage3_gate_all_folds_passed": True,
                    "combine_full_nominal_fit_ok": True,
                    "summed_floors_binding": True,
                    "summed_floors_passed": False,
                    "Z_combine_s1": 5.0,
                }
            ]
        )
        assert d_fl["selected_edge"] is None
        assert d_fl["status"] == "no edge passes"

        # `+1` escalation loop check
        orig_run_scan = escan.run_edge_scan
        try:
            def _fake_scan(**kw: Any) -> dict[str, Any]:
                nq = int(kw["min_raw_qcd_pk"])
                ok = nq >= 4
                return {
                    "selected_edge": 0.01 if ok else None,
                    "oq9_decision": {"status": "selected" if ok else "no edge passes"},
                    "edges_summary": [
                        {
                            "edge": 0.01,
                            "stage3_gate_all_folds_passed": True,
                            "combine_full_nominal_fit_ok": True,
                            "summed_floors_binding": True,
                            "summed_floors_passed": ok,
                            "Z_combine_s1": 2.0,
                        }
                    ],
                }

            escan.run_edge_scan = _fake_scan  # type: ignore[assignment]
            esc = escan.run_5fold_with_floor_escalation(
                mc_cache_dir=paths["mc_cache"],
                data_prepass_dir=paths["data_prepass"],
                data_scored_dir=paths["data_scored"],
                prod_out=paths["prod_out"],
                out_dir=tmp_path / "esc_out",
                fit_var="m_reg_w2p",
                split_mode="2ch",
                k_by_cat={"all_had_union": 2, "had_met_guarded": 1},
                allow_dev_pilot=True,
            )
            assert esc["status"] == "PASSED_5FOLD_FLOORS"
            assert esc["n_attempts"] == 2
            assert esc["floor_escalation_history"][0]["min_raw_qcd_pk"] == 3
            assert esc["floor_escalation_history"][1]["min_raw_qcd_pk"] == 4
            assert esc["selected_edge"] == 0.01
        finally:
            escan.run_edge_scan = orig_run_scan  # type: ignore[assignment]


def test_strict_exceptions_and_runtime_provenance(tmp_path: Path) -> None:
    # 1. score_cache_builder.discover_complete_data_tasks must fail on corrupt Data task metadata JSON
    bad_data = tmp_path / "bad_data"
    (bad_data / "meta").mkdir(parents=True)
    (bad_data / "meta" / "task_0.json").write_text("{not valid json")
    import hashlib as _hashlib

    bad_lfns = ["/store/data/bad/f0.root"]
    bad_tasks_json = tmp_path / "bad_tasks.json"
    bad_tasks_json.write_text(
        json.dumps(
            {
                "version": "synthetic",
                "n_tasks": 1,
                "sorted_lfns_sha256": _hashlib.sha256("\n".join(sorted(bad_lfns)).encode("utf-8")).hexdigest(),
                "tasks": [
                    {
                        "task_id": 0,
                        "kind": "data",
                        "sample": "2024G_UParT_v6",
                        "n_files_task": 1,
                        "files": bad_lfns,
                    }
                ],
            }
        )
    )
    with pytest.raises(RuntimeError, match="Failed to read/parse Data task meta JSON"):
        scb.discover_complete_data_tasks(bad_data, "m_sd", bad_tasks_json)

    # 2. Bad TF ABCD support must raise TfAbcdFitError
    z_zeros = np.zeros((2, tpl.N_MASS_BINS), dtype=np.float64)
    with pytest.raises(tpl.TfAbcdFitError):
        tpl.compute_qcd_abcd_and_fail_far_crosscheck(
            z_zeros, z_zeros, z_zeros[0], z_zeros[0], z_zeros, z_zeros, z_zeros[0], z_zeros[0],
            R_base=np.ones(tpl.N_MASS_BINS, dtype=np.float64),
        )

    # 3. Runtime provenance keys
    prov = tpl.collect_runtime_provenance()
    for req_k in ("hostname", "cpu_model", "env"):
        assert req_k in prov
    for env_k in ("OMP_NUM_THREADS", "XLA_FLAGS", "JAX_PLATFORMS"):
        assert env_k in prov["env"]


def _run_all_standalone() -> None:
    tests = [
        test_mreg_proxy_factors_and_invariances,
        test_mreg_proxy_gaussian_determinism_and_distribution,
        test_mreg_proxy_pool_membership_bin_migration_and_msd_invariance,
        test_mreg_proxy_labels_and_provenance,
        test_shared_pass_multi_edge_parity_and_tf_uncertainty,
        test_oq9_decision_selection_and_no_passing_edge,
        test_wide_spurious_signal_invariance_and_bound_gate,
        test_multi_checkpoint_pass_accumulation_parity,
        test_tf_ftest_order_selection_and_gof_inflation,
        test_binding_5fold_floors_and_escalation,
        test_strict_exceptions_and_runtime_provenance,
        test_oq10_checkpoint_selection_and_no_passing_gate_fail,
        test_edge_scan_and_full_chain_synthetic_e2e,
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
    assert n_passed >= len(tests), f"Expected all {len(tests)} standalone tests in ml_jax, got passed={n_passed}, skipped={n_skipped}"
    print(f"ALL PART-2B STANDALONE TESTS DONE: passed={n_passed}, skipped={n_skipped}", flush=True)


if __name__ == "__main__":
    _run_all_standalone()
