"""Task 25 unit & parity tests (`#242`):

Covers:
1. Bug 1: Variance/second-moment `exposure**2` scaling across templates, grid, DiffOpt, Combine (`va_1x == va_25x`).
2. Bug 2: VV smoothing precedes `ewk_T_near` / `ewk_S2_near` construction in both `_assemble` and `load_and_sum`.
3. All-orders Fisher F-test (orders 0-4, lowest k with no significant m > k, GoF inflation preserved).
4. Hard sideband-support constraint (`N_raw_QCD_pk >= 3`, `N_raw_Data_SB >= 3`, `SB_bins >= order + 2`) and OQ-10 invalidation.
5. Per-SR `qcd_nc` systematic (`|r_nc|` in `[50, 150)` GeV, STE in DiffOpt, Combine card `lnN` injection, JAX parity).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_SRC), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _SkipTest(Exception):
    pass


try:
    import pytest
except ImportError:
    class _PytestShim:
        @staticmethod
        def skip(msg: str) -> None:
            raise _SkipTest(msg)

        @staticmethod
        def raises(exc_type, match=None):
            import contextlib
            import re

            @contextlib.contextmanager
            def _cm():
                try:
                    yield
                except exc_type as exc:
                    if match is not None and not re.search(match, str(exc)):
                        raise AssertionError(f"Regex {match!r} did not match {str(exc)!r}") from exc
                    return
                raise AssertionError(f"Expected {exc_type} to be raised")

            return _cm()

    pytest = _PytestShim()  # type: ignore[assignment]

HAS_JAX = importlib.util.find_spec("jax") is not None

from stage34 import templates_v26 as tpl  # noqa: E402
from stage34 import v26_combine_eval as ceval  # noqa: E402
from locations import DATA_DIR  # noqa: E402
from stage34.test_stage34_part2a import _write_synthetic_stage34_universe  # noqa: E402

if HAS_JAX:
    import jax
    import jax.numpy as jnp
    from stage34 import v26_diffopt_fit as dopt  # noqa: E402
    from stage34 import v26_edge_scan as escan  # noqa: E402


def test_bug1_variance_exposure_invariance(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path / "b1", fit_var="m_sd", n_pass_per_sample=4000, n_data_pass_sb=6000)
    intervals = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    b1 = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1],
        exposure=1.0,
        variance_mode="projected_run3",
        tfmc_order_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        allow_dev_pilot=True,
    )
    b5 = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1],
        exposure=5.0,
        variance_mode="projected_run3",
        tfmc_order_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        allow_dev_pilot=True,
    )
    b25_build = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=intervals,
        folds=[1],
        exposure=25.0,
        variance_mode="projected_run3",
        tfmc_order_by_cat={"all_had_union": 2, "had_met_guarded": 1},
        allow_dev_pilot=True,
    )
    b25 = ceval._scale_bundle_exposure(b1, 25.0, allow_zero_sr_qcd=True)
    b5_from_1 = ceval._scale_bundle_exposure(b1, 5.0, allow_zero_sr_qcd=True)

    for cname in ("all_had_union", "had_met_guarded"):
        c1 = b1["categories"][cname]
        c5 = b5["categories"][cname]
        c5s = b5_from_1["categories"][cname]
        c25b = b25_build["categories"][cname]
        c25 = b25["categories"][cname]
        np.testing.assert_allclose(c5["T"], 5.0 * c1["T"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["S2"], 25.0 * c1["S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["data_T"], 5.0 * c1["data_T"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["data_S2"], 25.0 * c1["data_S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["data_fail_far_S2"], 25.0 * c1["data_fail_far_S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["ewk_fail_far_S2"], 25.0 * c1["ewk_fail_far_S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["T"], c5s["T"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["S2"], c5s["S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["vv_norm_error"], c1["vv_norm_error"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25["vv_norm_error"], c1["vv_norm_error"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25["S2"], 625.0 * c1["S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25b["T"], c25["T"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25b["S2"], c25["S2"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25b["data_S2"], c25["data_S2"], rtol=1e-11, atol=1e-11)
        # Ensure syst_entries n_eff, kappas, and qcd_nonclosure are completely exposure-invariant
        for sk in c1["syst_entries"]:
            for sname, e1 in c1["syst_entries"][sk].items():
                e5 = c5["syst_entries"][sk][sname]
                e25 = c25["syst_entries"][sk][sname]
                e25b = c25b["syst_entries"][sk][sname]
                assert abs(float(e5["n_eff"]) - float(e1["n_eff"])) <= 1e-9 * max(float(e1["n_eff"]), 1.0)
                assert abs(float(e25["n_eff"]) - float(e1["n_eff"])) <= 1e-9 * max(float(e1["n_eff"]), 1.0)
                assert abs(float(e25b["n_eff"]) - float(e1["n_eff"])) <= 1e-9 * max(float(e1["n_eff"]), 1.0)
        np.testing.assert_allclose(c5["kappa_up"], c1["kappa_up"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25["kappa_up"], c1["kappa_up"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25b["kappa_up"], c1["kappa_up"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["qcd_nonclosure"]["delta_nc"], c1["qcd_nonclosure"]["delta_nc"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25["qcd_nonclosure"]["delta_nc"], c1["qcd_nonclosure"]["delta_nc"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25b["qcd_nonclosure"]["delta_nc"], c1["qcd_nonclosure"]["delta_nc"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["qcd_nonclosure"]["delta_abs_r_nc_diag"], c1["qcd_nonclosure"]["delta_abs_r_nc_diag"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25["qcd_nonclosure"]["delta_abs_r_nc_diag"], c1["qcd_nonclosure"]["delta_abs_r_nc_diag"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c5["qcd_nonclosure"]["sigma_stat_win"], c1["qcd_nonclosure"]["sigma_stat_win"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c25["qcd_nonclosure"]["sigma_stat_win"], c1["qcd_nonclosure"]["sigma_stat_win"], rtol=1e-11, atol=1e-11)

    if HAS_JAX:
        b5_proj = dopt._scale_projected_bundle_exposure(b1, 5.0)
        b25_proj = dopt._scale_projected_bundle_exposure(b1, 25.0)
        c5_eval = dopt.evaluate_bundle_va_closure(b5)
        c5s_eval = dopt.evaluate_bundle_va_closure(b5_from_1)
        c5p_eval = dopt.evaluate_bundle_va_closure(b5_proj)
        c25b_eval = dopt.evaluate_bundle_va_closure(b25_build)
        c25_eval = dopt.evaluate_bundle_va_closure(b25)
        c25p_eval = dopt.evaluate_bundle_va_closure(b25_proj)
        assert abs(float(c5_eval["va_Z"]) - float(c5s_eval["va_Z"])) < 1e-8
        assert abs(float(c5_eval["va_Z"]) - float(c5p_eval["va_Z"])) < 1e-8
        assert abs(float(c25b_eval["va_Z"]) - float(c25_eval["va_Z"])) < 1e-8
        assert abs(float(c25b_eval["va_Z"]) - float(c25p_eval["va_Z"])) < 1e-8
        for cname in ("all_had_union", "had_met_guarded"):
            z5 = float(c5_eval["va_Z_spur"][cname])
            z5s = float(c5s_eval["va_Z_spur"][cname])
            z5p = float(c5p_eval["va_Z_spur"][cname])
            z25b = float(c25b_eval["va_Z_spur"][cname])
            z25 = float(c25_eval["va_Z_spur"][cname])
            z25p = float(c25p_eval["va_Z_spur"][cname])
            assert abs(z5 - z5s) < 1e-8, f"{cname}: b5 ({z5}) != scaled_5 ({z5s})"
            assert abs(z5 - z5p) < 1e-8, f"{cname}: b5 ({z5}) != proj_5 ({z5p})"
            assert abs(z25b - z25) < 1e-8, f"{cname}: b25_build ({z25b}) != scaled_25 ({z25})"
            assert abs(z25b - z25p) < 1e-8, f"{cname}: b25_build ({z25b}) != proj_25 ({z25p})"

        # In MC-stat-dominated limit (S2 >> T), Poisson O(T/S2) vanishes so va_1x == va_25x across exposures
        def _amplify_mc_var(bnd: dict[str, object], factor: float) -> dict[str, object]:
            out = dict(bnd)
            cats_out = {}
            for k, v in bnd["categories"].items():
                cv = dict(v)
                cv["S2"] = factor * np.asarray(v["S2"], dtype=np.float64)
                cats_out[k] = cv
            out["categories"] = cats_out
            return out

        e1_mc = dopt.evaluate_bundle_va_closure(_amplify_mc_var(b1, 1e4))
        e25_mc = dopt.evaluate_bundle_va_closure(_amplify_mc_var(b25_build, 1e4))
        for cname in ("all_had_union", "had_met_guarded"):
            z1m = float(e1_mc["va_Z_spur"][cname])
            z25m = float(e25_mc["va_Z_spur"][cname])
            assert abs(z1m - z25m) < 1e-3, f"{cname}: MC-stat limit va_1x ({z1m}) != va_25x ({z25m})"


def test_bug2_vv_smoothing_before_ftest(tmp_path: Path) -> None:
    paths = _write_synthetic_stage34_universe(tmp_path / "b2", fit_var="m_sd", n_pass_per_sample=4000, n_data_pass_sb=6000)
    iv = {"all_had_union": [(1.0, float("inf")), (-0.5, 1.0)], "had_met_guarded": [(0.0, float("inf"))]}
    ps = tpl._accumulate_pass_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=iv,
        folds=[1, 2],
        exposure=2.5,
        allow_dev_pilot=True,
    )
    # Perturb VV loose vs Pass VV strongly in sidebands so smoothing alters T[STAT_VV, 1:] noticeably
    for cname in ("all_had_union", "had_met_guarded"):
        cd = ps["cat_data"][cname]
        cd["vv_loose_y"][0, :] = np.where(tpl.SIDEBAND_MASK, 100.0, 10.0)
        cd["vv_loose_v"][0, :] = cd["vv_loose_y"][0, :] * 0.5
        s_vv = np.flatnonzero(ps["sample_proc_stat"] == tpl.STAT_VV)[0]
        cd["pass_sample_y"][s_vv, 1, :] = np.where(tpl.SIDEBAND_MASK, 2.0, 40.0)
        cd["pass_sample_v"][s_vv, 1, :] = 1.0

    b_asm = tpl._assemble_bundle_from_pass_and_fail(ps, fail_near_min_vsc=0.01, allow_zero_sr_qcd=True)
    for cname in ("all_had_union", "had_met_guarded"):
        cat = b_asm["categories"][cname]
        ewk_smoothed_pass_T = cat["T"][tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)
        ewk_smoothed_pass_S2 = cat["S2"][tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)
        ewk_T_ref = np.vstack([cat["T"][tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], ewk_smoothed_pass_T])
        ewk_S2_ref = np.vstack([cat["S2"][tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], ewk_smoothed_pass_S2])
        ref_abcd = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
            cat["data_T"],
            cat["data_S2"],
            cat["data_fail_far_T"],
            cat["data_fail_far_S2"],
            ewk_T_ref,
            ewk_S2_ref,
            cat["ewk_fail_far_T"],
            cat["ewk_fail_far_S2"],
            R_base=cat["R_base"],
            mc_F_near=cat["T"][tpl.STAT_QCD, 0],
            mc_F_far=cat["mc_F_far"],
            fail_near_min_vsc=0.01,
            allow_zero_sr_qcd=True,
        )
        assert cat["tfmc_order"] == ref_abcd["tfmc_order"]
        np.testing.assert_allclose(cat["qcd_abcd"]["B_nom"], ref_abcd["B_nom"], rtol=1e-12, atol=1e-12)
        for f_b, f_ref in zip(cat["tf_ftest"]["per_order_fits"], ref_abcd["tf_ftest"]["per_order_fits"]):
            assert abs(float(f_b["chi2"]) - float(f_ref["chi2"])) < 1e-10
        # Confirm smoothed VV genuinely differs from unsmoothed VV
        ewk_unsmoothed_mask = (ps["sample_proc_stat"] >= tpl.STAT_TOP) & (ps["sample_proc_stat"] < tpl.STAT_QCD)
        unsm_pass_sum = cat["pass_sample_y"][ewk_unsmoothed_mask, 1:].sum(axis=0)
        assert np.max(np.abs(unsm_pass_sum - ewk_smoothed_pass_T)) > 1.0

    # Also test load_and_sum_fold_templates across all 5 folds (second bug location)
    ps2 = tpl._accumulate_pass_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        intervals_by_cat=iv,
        folds=[0, 3, 4],
        exposure=5.0 / 3.0,
        allow_dev_pilot=True,
    )
    b_asm2 = tpl._assemble_bundle_from_pass_and_fail(ps2, fail_near_min_vsc=0.01, allow_zero_sr_qcd=True)
    # Give both bundles unit-like contribution so load_and_sum sums [1,2] + [0,3,4] cleanly
    d0 = tpl.save_fold_templates(b_asm, tmp_path / "f12")
    d1 = tpl.save_fold_templates(b_asm2, tmp_path / "f034")
    b_sum = tpl.load_and_sum_fold_templates([d0, d1], allow_dev_pilot=True)
    for cname in ("all_had_union", "had_met_guarded"):
        cat = b_sum["categories"][cname]
        assert cat["tf_ftest"] is not None
        ewk_T_ref = np.vstack(
            [cat["T"][tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], cat["T"][tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)]
        )
        ewk_S2_ref = np.vstack(
            [cat["S2"][tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], cat["S2"][tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)]
        )
        ref_abcd = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
            cat["data_T"],
            cat["data_S2"],
            cat["data_fail_far_T"],
            cat["data_fail_far_S2"],
            ewk_T_ref,
            ewk_S2_ref,
            cat["ewk_fail_far_T"],
            cat["ewk_fail_far_S2"],
            R_base=cat["R_base"],
            mc_F_near=cat["T"][tpl.STAT_QCD, 0],
            mc_F_far=cat["mc_F_far"],
            fail_near_min_vsc=0.01,
            allow_zero_sr_qcd=True,
        )
        assert cat["tfmc_order"] == ref_abcd["tfmc_order"]
        np.testing.assert_allclose(cat["qcd_abcd"]["B_nom"], ref_abcd["B_nom"], rtol=1e-12, atol=1e-12)
        for f_b, f_ref in zip(cat["tf_ftest"]["per_order_fits"], ref_abcd["tf_ftest"]["per_order_fits"]):
            assert abs(float(f_b["chi2"]) - float(f_ref["chi2"])) < 1e-10


def test_all_orders_ftest_catches_odd_even_jumps() -> None:
    edges = tpl.MASS_EDGES
    sb_mask = tpl.SIDEBAND_MASK
    used = np.ones(tpl.N_MASS_BINS, dtype=bool)
    centres = tpl.MASS_CENTRES
    x = (centres - centres[0]) / max(centres[-1] - centres[0], 1e-6) - 0.5

    # Pure cubic jump: c1 = 0, c2 = 0, c3 != 0 (old sequential 0->1 test stalled at 0!)
    F = np.full(tpl.N_MASS_BINS, 50000.0, dtype=np.float64)
    F2 = np.full(tpl.N_MASS_BINS, 100.0, dtype=np.float64)
    log_tf = -2.0 + 3.0 * (x ** 3)
    A = F * np.exp(log_tf)
    A2 = 0.01 * A
    res = tpl.select_tf_order_ftest(A, A2, F, F2, edges=edges, fit_mask=sb_mask, used=used)
    assert res["method"] == "all_orders_ftest"
    assert res["decided_by"] == "user #242"
    assert res["chosen_order"] == 3, f"Expected order 3 for pure cubic jump, got {res}"
    # Verify (k=0 -> m=3) comparison explicitly triggered significance
    comp_03 = [c for c in res["comparisons"] if c["from_order"] == 0 and c["to_order"] == 3][0]
    assert comp_03["delta_dof"] == 3 and comp_03["significant"] is True


def test_hard_support_constraint_and_checkpoint_rejection() -> None:
    q_s = np.linspace(-5.0, 5.0, 40)
    d_s = np.concatenate([np.full(10, -4.0), np.linspace(-3.0, 4.5, 30)])
    # Populate only 3 SB mass bins cleanly above s=3.5, and 6+ SB bins below s=1.0
    by_mbin = [np.zeros(0, dtype=np.float64) for _ in range(tpl.N_MASS_BINS)]
    for i_idx, jb in enumerate(tpl.SIDEBAND_BINS):
        if i_idx < 3:
            by_mbin[jb] = np.array([3.6, 4.0, 4.2], dtype=np.float64)
        else:
            by_mbin[jb] = np.array([-3.0, 0.5, 0.8], dtype=np.float64)

    # Tight cut t=[3.5] has >=3 qcd_pk & >=3 data_sb events, yet only 3 SB bins -> FAILS for order=3 (needs 5)
    t_tight = [3.5]
    q_tight = np.array([3.6, 3.8, 4.0, 4.2, 4.4], dtype=np.float64)
    d_tight = np.concatenate([np.array([-2.0, -1.0, 0.0, 0.5, 0.8]), np.array([3.6, 3.7, 3.9, 4.1, 4.3])])
    res_bad = dopt.evaluate_hard_support_constraint(
        t_tight, q_tight, d_tight, by_mbin, tfmc_order=3, min_raw_qcd_pk=3, min_raw_data_sb=3
    ) if HAS_JAX else None
    if HAS_JAX:
        assert res_bad["ok"] is False
        assert res_bad["n_raw_data_sb_bins"] == [3]
        assert res_bad["required_sb_bins"] == 5

        proj = dopt.project_ordered_thresholds_to_hard_support(
            t_tight, q_tight, d_tight, by_mbin, tfmc_order=3, min_raw_qcd_pk=3, min_raw_data_sb=3
        )
        assert proj[0] < 0.8
        res_ok = dopt.evaluate_hard_support_constraint(
            proj, q_tight, d_tight, by_mbin, tfmc_order=3, min_raw_qcd_pk=3, min_raw_data_sb=3
        )
        assert res_ok["ok"] is True and res_ok["min_raw_data_sb_bins"] >= 5

        # select_diffopt_checkpoint and evaluate_stage3_gate must reject support_constraint_ok=False
        hist = [
            {"step": 0, "va_loss": -1.5, "va_fit_ok": True, "support_constraint_ok": True, "va_Z_spur": {"cat": 0.2}, "any_mu_at_bound": False},
            {"step": 10, "va_loss": -5.0, "va_fit_ok": True, "support_constraint_ok": False, "va_Z_spur": {"cat": 0.1}, "any_mu_at_bound": False},
        ]
        sel = dopt.select_diffopt_checkpoint(hist)
        assert sel["passed"] is True and sel["selected_step"] == 0
        sel_none = dopt.select_diffopt_checkpoint([hist[1]])
        assert sel_none["passed"] is False
        gate_bad = dopt.evaluate_stage3_gate(hist[1])
        assert gate_bad["stage3_gate_passed"] is False
        assert "support_constraint_violated" in gate_bad["stage3_gate_reasons"]


def test_qcd_nc_excess_sizing_and_smooth_gradient() -> None:
    """Required `#246` unit test: excess over sigma_MC (0 below, exact above, finite smooth grad everywhere)."""
    n_reg = 3
    j_bins = tpl.N_MASS_BINS
    T_q = np.zeros((n_reg, j_bins), dtype=np.float64)
    S2_q = np.zeros((n_reg, j_bins), dtype=np.float64)
    used = np.ones(j_bins, dtype=bool)
    F = np.full(j_bins, 1000.0, dtype=np.float64)
    T_q[0], S2_q[0] = F, 100.0
    sb = tpl.SIDEBAND_MASK
    win = tpl.IN_WINDOW_MASK
    # SR1: r_nc = +0.10, sum_win(S2) = (0.15 * 2000)^2 -> sigma_MC = 0.15 >= |r_nc| -> excess = 0.0
    # SR2: r_nc = -0.20, sum_win(S2) = (0.05 * 1000)^2 -> sigma_MC = 0.05 <  |r_nc| -> excess = sqrt(0.20^2 - 0.05^2)
    T_q[1, sb] = 200.0
    T_q[1, win] = 220.0
    S2_q[1, win] = ((0.15 * 200.0 * float(np.sum(win))) ** 2) / float(np.sum(win))
    T_q[2, sb] = 100.0
    T_q[2, win] = 80.0
    S2_q[2, win] = ((0.05 * 100.0 * float(np.sum(win))) ** 2) / float(np.sum(win))

    r_unit = np.ones(j_bins, dtype=np.float64)
    qnc = tpl.compute_qcd_nonclosure_per_sr(T_q, S2_q, used, 0, R_base=r_unit, tf_fit_mode="sideband_mc")
    assert qnc["decided_by"] == "user #245/#246"
    assert abs(qnc["r_nc"][0] - 0.10) < 1e-10
    assert abs(qnc["r_nc"][1] - (-0.20)) < 1e-10
    assert abs(qnc["sigma_stat_win"][0] - 0.15) < 1e-10
    assert abs(qnc["sigma_stat_win"][1] - 0.05) < 1e-10
    assert abs(qnc["delta_abs_r_nc_diag"][0] - 0.10) < 1e-10
    assert abs(qnc["delta_abs_r_nc_diag"][1] - 0.20) < 1e-10
    # (i) exact 0 when |r_nc| <= sigma_MC (including equal boundary)
    assert qnc["delta_nc"][0] == 0.0
    # (ii) exact sqrt(r_nc^2 - sigma_MC^2) above sigma_MC
    exp_sr2 = math.sqrt(0.20 * 0.20 - 0.05 * 0.05)
    assert abs(qnc["delta_nc"][1] - exp_sr2) < 1e-10

    # Check exact equality at boundary |r_nc| == sigma_MC
    T_eq = T_q.copy()
    S2_eq = S2_q.copy()
    S2_eq[1, win] = ((0.10 * 200.0 * float(np.sum(win))) ** 2) / float(np.sum(win))
    qnc_eq = tpl.compute_qcd_nonclosure_per_sr(T_eq, S2_eq, used, 0, R_base=r_unit, tf_fit_mode="sideband_mc")
    assert qnc_eq["delta_nc"][0] == 0.0

    with pytest.raises(ValueError, match="Invalid qcd_nc_tf_fit_mode"):
        tpl.compute_qcd_nonclosure_per_sr(T_q, S2_q, used, 0, R_base=r_unit, tf_fit_mode="invalid_mode")

    if not HAS_JAX:
        pytest.skip("JAX unavailable for smooth excess gradient check")

    # (iii) Smooth form has finite gradient everywhere, including r=0, |r|=0.5*sigma, |r|=sigma (kink), |r|>sigma
    sigma_t = 0.08
    for r_val in (0.0, 0.5 * sigma_t, -sigma_t, sigma_t, 1.001 * sigma_t, -5.0 * sigma_t, 5.0 * sigma_t):
        d_ex, d_sm = dopt.qcd_nc_excess_exact_and_smooth(
            jnp.asarray(r_val, dtype=jnp.float64),
            jnp.asarray(sigma_t, dtype=jnp.float64),
        )
        grad_r = float(
            jax.grad(
                lambda rv: dopt.qcd_nc_excess_exact_and_smooth(rv, jnp.asarray(sigma_t, dtype=jnp.float64))[1]
            )(jnp.asarray(r_val, dtype=jnp.float64))
        )
        grad_s = float(
            jax.grad(
                lambda sv: dopt.qcd_nc_excess_exact_and_smooth(jnp.asarray(r_val, dtype=jnp.float64), sv)[1]
            )(jnp.asarray(sigma_t, dtype=jnp.float64))
        )
        assert math.isfinite(float(d_ex)) and math.isfinite(float(d_sm))
        assert math.isfinite(grad_r) and math.isfinite(grad_s), f"Non-finite grad at r={r_val}"
        if abs(r_val) <= sigma_t:
            assert float(d_ex) == 0.0
        if abs(r_val) >= 5.0 * sigma_t:
            assert abs(float(d_sm) - float(d_ex)) < 1e-4


def test_mmap_guard_and_cache_reuse(tmp_path: Path) -> None:
    """Verify single mmap-guard boundary helper raises near limit and DiffOpt JIT caches are reused & releasable."""
    info = tpl.get_process_mmap_info()
    assert info["maps"] >= 0
    rec = tpl.release_jax_caches_and_check_maps("test_ok", clear_caches=True, max_fraction=0.98, log=False)
    assert rec["label"] == "test_ok"
    if rec["max_map_count"] > 0:
        with pytest.raises(tpl.JaxMmapLimitError):
            tpl.release_jax_caches_and_check_maps("test_limit", clear_caches=False, max_fraction=0.0, log=False)

    if not HAS_JAX:
        return
    # Verify calling _get_compiled_diffopt_fns twice with identical static key returns exact same functions
    sk = (("c0",), (2,), (0, 1, 2, 3, 4, 5), tpl.ALL_15_NUISANCES, (), False, False, (2,), "all_bins_mc", (True,))
    f1 = dopt._get_compiled_diffopt_fns(sk)
    f2 = dopt._get_compiled_diffopt_fns(sk)
    assert f1[0] is f2[0] and f1[1] is f2[1] and f1[2] is f2[2]
    tpl.release_jax_caches_and_check_maps("test_cache_clear", clear_caches=True, max_fraction=0.98, log=False)
    assert len(dopt._DIFFOPT_JIT_CACHE) == 0


def test_qcd_nc_diffopt_ste_and_combine_parity(tmp_path: Path) -> None:
    if not HAS_JAX:
        pytest.skip("JAX unavailable for DiffOpt+Combine qcd_nc parity test")

    # DiffOpt predict_with_qcd_lnn & STE gradient check & Combine card + parity check
    paths = _write_synthetic_stage34_universe(tmp_path / "qnc", fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=12000)
    diff_dir = tmp_path / "diffopt_qcd_nc"
    opt_s = dopt.run_diffopt_fold(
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
        enabled_nuisances=tpl.ALL_15_NUISANCES,
        steps=10,
        eval_every=5,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    assert opt_s["tf_order_rule"]["method"] == "all_orders_ftest"
    assert opt_s["qcd_nc_tf_fit_mode"] == tpl.DEFAULT_QCD_NC_TF_FIT_MODE
    assert opt_s["support_constraint_ok"] is True
    assert len(opt_s.get("mmap_trace") or []) >= 4
    assert opt_s["post_projection_va"]["va_Z"] <= opt_s["post_projection_va"]["va_Z_no_qcd_nc"] + 1e-9

    # Verify STE non-zero gradient on grid qcd_nc_delta (smooth excess derivative)
    grid = tpl.build_1d_score_grid_for_diffopt(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="2ch",
        test_fold=0,
        enabled_nuisances=tpl.ALL_15_NUISANCES,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    sp_proc = np.asarray(grid["sample_proc_stat"], dtype=np.int8)
    s_xs = np.array([grid["xsec_by_sample"][s] for s in grid["sample_names"]], dtype=np.float64)
    gd_c = grid["categories"]["all_had_union"]

    def _sum_delta(t_vec: jax.Array) -> jax.Array:
        _, _, _, aux = dopt._cat_inputs_from_thresholds(
            gd_c,
            0,
            t_vec,
            0.05,
            False,
            sample_proc_stat=sp_proc,
            sample_xsec=s_xs,
            enabled_nuisances=tpl.ALL_15_NUISANCES,
            req_jet_vars=grid["req_jet_vars"],
            need_pu=grid["need_pu"],
            need_theory=grid["need_theory"],
            tfmc_order=1,
            cat_name="all_had_union",
        )
        return jnp.sum(aux["qcd_nc_delta"])

    g_delta = jax.grad(_sum_delta)(jnp.array([0.8, -0.4], dtype=jnp.float64))
    assert np.all(np.isfinite(np.asarray(g_delta))) and np.any(np.abs(np.asarray(g_delta)) > 0.0)

    # Ensure at least one SR has non-zero excess so Combine lnN injection vs JAX parity is non-trivially exercised
    comb_dir = tmp_path / "combine_qcd_nc"
    res = ceval.evaluate_combine(
        [diff_dir / "test_fold_templates"],
        comb_dir,
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
        parity_tol=5e-3,
    )
    assert res["parity"]["full_nominal"]["parity_pass"] is True
    has_any_nonzero_excess = any(
        any(float(x) > 0.0 for x in opt_s["qcd_nonclosure"][c]["delta_nc"])
        for c in opt_s["qcd_nonclosure"]
    )
    if has_any_nonzero_excess:
        card_txt = Path(res["workspace"]["datacard_txt"]).read_text()
        assert "qcd_nc_" in card_txt
        assert "freeze_qcd_nc" in res["breakdown"]
        assert float(res["parity"]["freeze_qcd_nc"]["abs_diff"]) < 5e-3
        assert float(res["breakdown"]["full_nominal"]["Z"]) <= float(res["breakdown"]["freeze_qcd_nc"]["Z"]) + 1e-6

    # Explicit non-trivial excess check: inject asymmetric win nonclosure (+35% SR1, <=sigma_MC SR2) -> exact Combine/JAX parity
    src_tpl_dir = diff_dir / "test_fold_templates"
    mod_dir = tmp_path / "tpl_mod_qnc"
    mod_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_tpl_dir / "fold_templates.json").read_text())
    with np.load(src_tpl_dir / "fold_templates.npz") as npz_in:
        arrs = {k: npz_in[k].copy() for k in npz_in.files}
    c0_name = sorted(meta["categories"].keys())[0]
    prefix = f"cat_{c0_name}__"
    n_sr = int(meta["categories"][c0_name]["n_sr"])
    for key_t, key_s2 in (("T", "S2"), ("non_test_qcd_T", "non_test_qcd_S2")):
        if prefix + key_t not in arrs:
            continue
        t_arr = arrs[prefix + key_t]
        s2_arr = arrs[prefix + key_s2]
        idx_qcd = 0 if key_t == "non_test_qcd_T" else tpl.STAT_QCD
        if key_t == "non_test_qcd_T":
            t_arr[1, tpl.IN_WINDOW_MASK] *= 1.35
            s2_arr[1:] *= 1e-4
            if n_sr >= 2:
                s2_arr[2, tpl.IN_WINDOW_MASK] = (t_arr[2, tpl.IN_WINDOW_MASK] * 2.0) ** 2 + 100.0
        else:
            t_arr[idx_qcd, 1, tpl.IN_WINDOW_MASK] *= 1.35
            s2_arr[idx_qcd, 1:] *= 1e-4
            if n_sr >= 2:
                s2_arr[idx_qcd, 2, tpl.IN_WINDOW_MASK] = (t_arr[idx_qcd, 2, tpl.IN_WINDOW_MASK] * 2.0) ** 2 + 100.0
    np.savez(mod_dir / "fold_templates.npz", **arrs)
    shutil.copy2(src_tpl_dir / "fold_templates.json", mod_dir / "fold_templates.json")

    tf_mod = tpl.load_and_sum_fold_templates([mod_dir], allow_dev_pilot=True, allow_single_fold_pilot=True)
    qnc_mod = tf_mod["categories"][c0_name]["qcd_nonclosure"]
    assert float(qnc_mod["delta_nc"][0]) > 0.0
    if n_sr >= 2:
        assert float(qnc_mod["delta_nc"][1]) == 0.0

    res_mod = ceval.evaluate_combine(
        [mod_dir],
        tmp_path / "combine_mod_qnc",
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
        parity_tol=5e-3,
    )
    card_mod = Path(res_mod["workspace"]["datacard_txt"]).read_text()
    assert f"qcd_nc_{c0_name}_sr1" in card_mod
    if n_sr >= 2:
        assert f"qcd_nc_{c0_name}_sr2" not in card_mod
    assert res_mod["parity"]["full_nominal"]["parity_pass"] is True
    assert float(res_mod["parity"]["freeze_qcd_nc"]["abs_diff"]) < 5e-3
    assert float(res_mod["breakdown"]["full_nominal"]["Z"]) <= float(res_mod["breakdown"]["freeze_qcd_nc"]["Z"]) + 1e-6


def test_va_closure_o1_mmap_scaling_and_exact_parity(tmp_path: Path) -> None:
    """Verify decoupled/padded VA closure matches direct unpadded fits to <1e-9 and stays O(1) in maps over 25 ckpts."""
    if not HAS_JAX:
        pytest.skip("JAX not available")

    from vvv_diffopt import joint_stats, stats

    paths = _write_synthetic_stage34_universe(
        tmp_path / "o1_5cat", fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=16000
    )
    iv = [(0.5, float("inf")), (-0.3, 0.5), (-1.1, -0.3)]
    cats_5 = ("3_ak8", "had_met_guarded", "2_ak8_res", "2_ak8_unr", "1_ak8_ge2j")
    intervals = {c: list(iv) for c in cats_5}
    orders_mix = {"3_ak8": 0, "had_met_guarded": 1, "2_ak8_res": 2, "2_ak8_unr": 3, "1_ak8_ge2j": 4}
    b_mix = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="per_ch",
        intervals_by_cat=intervals,
        folds=[1],
        exposure=5.0,
        variance_mode="projected_run3",
        tfmc_order_by_cat=orders_mix,
        allow_dev_pilot=True,
    )

    def _inject_qnc(bundle: dict[str, Any], delta_map: dict[str, list[float]]) -> dict[str, Any]:
        out = dict(bundle)
        cats_new = {}
        for cn, cd in bundle["categories"].items():
            cn_d = dict(cd)
            deltas = np.asarray(delta_map.get(cn, [0.0, 0.0, 0.0]), dtype=np.float64)
            qnc = dict(cd["qcd_nonclosure"])
            qnc["delta_nc"] = deltas.tolist()
            cn_d["qcd_nonclosure"] = qnc
            lnn, kup, kdn, diag = tpl.compute_merged_lnn_kappas_for_category(
                cn,
                int(cd["n_sr"]),
                bundle["sample_names"],
                bundle["sample_proc_stat"],
                cd["pass_sample_y"],
                cd["syst_entries"],
                (cd["T"][tpl.STAT_VV, 1:], cd["S2"][tpl.STAT_VV, 1:]),
                cd["vv_norm_error"],
                bundle["xsec_by_sample"],
                cd["qcd_abcd"]["used"],
                bundle["enabled_nuisances"],
                qcd_nc_delta=deltas,
            )
            cn_d["lnn_names"] = lnn
            cn_d["kappa_up"] = kup
            cn_d["kappa_down"] = kdn
            cn_d["syst_diagnostics"] = diag
            cats_new[cn] = cn_d
        out["categories"] = cats_new
        return out

    b_mix = _inject_qnc(
        b_mix,
        {
            "3_ak8": [0.12, 0.0, 0.05],
            "had_met_guarded": [0.0, 0.08, 0.0],
            "2_ak8_res": [0.0, 0.0, 0.0],
            "2_ak8_unr": [0.15, 0.10, 0.0],
            "1_ak8_ge2j": [0.0, 0.0, 0.09],
        },
    )

    # 1. Exact bit-parity check against unpadded joint_significance_with_qcd_lnn + joint_stats + spurious_signal
    tpl.release_jax_caches_and_check_maps("o1_parity:start", clear_caches=True)
    res_pad = dopt.evaluate_bundle_va_closure(b_mix)
    assert res_pad["va_fit_ok"] is True, res_pad

    edges_j = jnp.asarray(b_mix["edges"], dtype=jnp.float64)
    sb_j = jnp.asarray(tpl.SIDEBAND_MASK, dtype=bool)
    specs_d, specs_mc, inps_d, inps_d_no_nc = [], [], [], []
    zs_direct = {}
    for cn in cats_5:
        cd = b_mix["categories"][cn]
        n_reg = int(cd["n_sr"]) + 1
        ord_c = int(cd["tfmc_order"])
        names = tuple(cd["lnn_names"])
        mc_idx = [i for i, nm in enumerate(names) if not str(nm).startswith("qcd_nc_")]
        mc_names = tuple(names[i] for i in mc_idx)
        sp_d = stats.ModelSpec(n_reg, tpl.N_MASS_BINS, ord_c, names, qcd_bounds=True)
        sp_mc = stats.ModelSpec(n_reg, tpl.N_MASS_BINS, ord_c, mc_names, qcd_bounds=True)
        T_j = jnp.asarray(cd["T"], dtype=jnp.float64)
        S2_j = jnp.asarray(cd["S2"], dtype=jnp.float64)
        dT_j = jnp.asarray(cd["data_T"], dtype=jnp.float64)
        dS2_j = jnp.asarray(cd["data_S2"], dtype=jnp.float64)
        u_j = jnp.asarray(cd["qcd_abcd"]["used"], dtype=bool)
        kup = jnp.clip(jnp.asarray(cd["kappa_up"], dtype=np.float64), 0.05, 20.0)
        kdn = jnp.clip(jnp.asarray(cd["kappa_down"], dtype=np.float64), 0.05, 20.0)
        kup_mc = kup[jnp.asarray(mc_idx, dtype=jnp.int32)]
        kdn_mc = kdn[jnp.asarray(mc_idx, dtype=jnp.int32)]
        R_pos = jnp.where(u_j, jnp.maximum(jnp.asarray(cd["R_base"], dtype=jnp.float64), 1e-12), 1.0)
        inp_d = dict(stats.prepare_inputs(sp_d, T_j, S2_j, kup, kdn, edges_j, used=u_j, data_qcd_T=dT_j, data_qcd_S2=dS2_j, sideband_mask=sb_j))
        inp_d_no_nc = dict(stats.prepare_inputs(sp_mc, T_j, S2_j, kup_mc, kdn_mc, edges_j, used=u_j, data_qcd_T=dT_j, data_qcd_S2=dS2_j, sideband_mask=sb_j))
        inp_mc = dict(stats.prepare_inputs(sp_mc, T_j, S2_j, kup_mc, kdn_mc, edges_j, used=u_j))

        ewk_T_c = jnp.maximum(T_j[1 : stats.QCD], 0.0).sum(axis=0)
        ewk_S2_c = jnp.maximum(S2_j[1 : stats.QCD], 0.0).sum(axis=0)
        sb_c = u_j & sb_j
        x_c = inp_mc["x"]

        A_sr_mc = jnp.maximum(T_j[stats.QCD, 1:], 0.0)
        shape_res_mc, _, modes_mc = stats.fit_tfmc(
            A_sr_mc.sum(axis=0),
            jnp.maximum(S2_j[stats.QCD, 1:], 0.0).sum(axis=0),
            jnp.maximum(T_j[stats.QCD, 0], 0.0) * R_pos,
            jnp.maximum(S2_j[stats.QCD, 0], 0.0) * (R_pos ** 2),
            x_c,
            u_j,
            ord_c,
            return_modes=True,
            fit_mask=u_j,
        )
        shape_mc = R_pos * shape_res_mc
        n0_mc = jnp.where(u_j[None, :], A_sr_mc, 0.0).sum(axis=1) / jnp.where(
            jnp.where(u_j, jnp.maximum(T_j[stats.QCD, 0], 0.0) * shape_mc, 0.0).sum() > 0.0,
            jnp.where(u_j, jnp.maximum(T_j[stats.QCD, 0], 0.0) * shape_mc, 0.0).sum(),
            1.0,
        )
        inp_mc["shape"] = shape_mc
        inp_mc["n0"] = n0_mc
        inp_mc["tf_modes"] = modes_mc

        A_sr_d = jnp.where(sb_c[None, :], jnp.maximum(dT_j[1:] - ewk_T_c[1:], 0.0), 0.0)
        A2_d = jnp.where(sb_c[None, :], jnp.maximum(dS2_j[1:], 0.0) + ewk_S2_c[1:], 0.0).sum(axis=0)
        F2_d = jnp.maximum(dS2_j[0], 0.0) + ewk_S2_c[0]
        shape_res_d, _, modes_d = stats.fit_tfmc(
            A_sr_d.sum(axis=0),
            A2_d,
            inp_d["F"] * R_pos,
            F2_d * (R_pos ** 2),
            x_c,
            u_j,
            ord_c,
            return_modes=True,
            fit_mask=sb_c,
        )
        shape_d = R_pos * shape_res_d
        norm_d = jnp.where(sb_c, inp_d["F"] * shape_d, 0.0).sum()
        n0_d = A_sr_d.sum(axis=1) / jnp.where(norm_d > 0.0, norm_d, 1.0)
        for tgt in (inp_d, inp_d_no_nc):
            tgt["shape"] = shape_d
            tgt["n0"] = n0_d
            tgt["tf_modes"] = modes_d
        inps_d.append(inp_d)
        inps_d_no_nc.append(inp_d_no_nc)
        specs_d.append(sp_d)
        specs_mc.append(sp_mc)
        truth = inp_mc["T"][1 : stats.QCD].sum(axis=0) + inp_mc["T"][stats.QCD]
        sig_truth = stats.sqrt_variance(S2_j[stats.QCD]).at[0].set(0.0)
        zs_u, *_ = dopt.evaluate_spurious_signal_wide(sp_mc, inp_mc, jax.tree_util.tree_map(jax.lax.stop_gradient, inp_mc), truth, jax.lax.stop_gradient(truth), jax.lax.stop_gradient(sig_truth), paired=True)
        zs_direct[cn] = float(zs_u)

    jspec_d = joint_stats.build_joint_spec(cats_5, tuple(specs_d))
    jspec_mc = joint_stats.build_joint_spec(cats_5, tuple(specs_mc))
    _jit_dir_d = jax.jit(lambda x: dopt.joint_significance_with_qcd_lnn(
        jspec_d, x, tuple(jax.tree_util.tree_map(jax.lax.stop_gradient, e) for e in x)
    ))
    _jit_dir_mc = jax.jit(lambda x: joint_stats.joint_significance(
        jspec_mc, x, tuple(jax.tree_util.tree_map(jax.lax.stop_gradient, e) for e in x)
    ))
    z_dir, ok_dir = _jit_dir_d(tuple(inps_d))
    z_dir_no_nc, ok_dir_nc = _jit_dir_mc(tuple(inps_d_no_nc))
    z_jit_pad, ok_jit_pad = dopt.eval_joint_significance_jitted(jspec_d, tuple(inps_d), max_iter=80)
    assert bool(ok_dir) and bool(ok_dir_nc) and bool(ok_jit_pad)
    assert abs(res_pad["va_Z"] - float(z_dir)) < 1e-9, (res_pad["va_Z"], float(z_dir))
    assert abs(z_jit_pad - float(z_dir)) < 1e-9, (z_jit_pad, float(z_dir))
    assert abs(res_pad["va_Z_no_qcd_nc"] - float(z_dir_no_nc)) < 1e-9, (res_pad["va_Z_no_qcd_nc"], float(z_dir_no_nc))
    for cn in cats_5:
        assert abs(res_pad["va_Z_spur"][cn] - zs_direct[cn]) < 1e-9, (cn, res_pad["va_Z_spur"][cn], zs_direct[cn])

    # 2. 25-checkpoint O(1) mmap scaling across 25 distinct (ord_0..ord_4) tuples & active qcd_nc masks
    tpl.release_jax_caches_and_check_maps("o1_25ckpt:start", clear_caches=True)
    maps_0 = tpl.get_process_mmap_info()["maps"]
    maps_series: list[int] = []
    for k in range(25):
        ords_k = {cn: int((k + 2 * i + (k // 5 if i % 2 else 0)) % 5) for i, cn in enumerate(cats_5)}
        dmap_k = {
            cn: [0.10 if ((k + i + s) % 3 == 0) else 0.0 for s in range(3)]
            for i, cn in enumerate(cats_5)
        }
        bk = _inject_qnc(b_mix, dmap_k)
        for cn in cats_5:
            bk["categories"][cn]["tfmc_order"] = int(ords_k[cn])
        rk = dopt.evaluate_bundle_va_closure(bk)
        assert rk["z_ok"] is True and math.isfinite(rk["va_Z"]) and all(
            math.isfinite(v) for v in rk["va_Z_spur"].values()
        ), {"k": k, "orders": ords_k, "z_ok": rk["z_ok"], "va_Z": rk["va_Z"], "va_Z_spur": rk["va_Z_spur"]}
        m_now = tpl.get_process_mmap_info()["maps"]
        maps_series.append(m_now)
        if k in (0, 1, 3, 6, 11, 17, 24):
            print(f"  [O1 5-cat scaling] ckpt={k + 1:2d}/25 orders={list(ords_k.values())} maps={m_now}/65530 ({100.0 * m_now / 65530.0:.1f}%)", flush=True)

    peak_maps = max(maps_series)
    tail_growth = maps_series[24] - maps_series[6]
    print(f"  [O1 5-cat scaling summary] start={maps_0} peak={peak_maps}/65530 ({100.0 * peak_maps / 65530.0:.1f}%) ckpt7={maps_series[6]} ckpt25={maps_series[24]} delta(7->25)={tail_growth}", flush=True)
    assert peak_maps < 22000, f"In-unit peak {peak_maps} too high!"
    assert tail_growth < 1500, f"Mmap count grew linearly after warm-up: {tail_growth}"
    tpl.release_jax_caches_and_check_maps("o1_25ckpt:end", clear_caches=True)


def test_fixed_threshold_closure_single_path_parity(tmp_path: Path) -> None:
    """Defect 2 parity: `evaluate_fixed_thresholds_closure` matches canonical `build + evaluate_bundle_va_closure` identically."""
    if not HAS_JAX:
        pytest.skip("JAX not available")
    paths = _write_synthetic_stage34_universe(tmp_path / "d2_par", fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=16000)
    iv = [(0.5, float("inf")), (-0.3, 0.5), (-1.1, -0.3)]
    cats_5 = ("3_ak8", "had_met_guarded", "2_ak8_res", "2_ak8_unr", "1_ak8_ge2j")
    intervals = {c: list(iv) for c in cats_5}

    b_ref = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="per_ch",
        intervals_by_cat=intervals,
        folds=[0, 1, 2, 3, 4],
        exposure=1.0,
        variance_mode="projected_run3",
        enabled_nuisances=tpl.ALL_15_NUISANCES,
        allow_dev_pilot=True,
    )
    cl_ref = dopt.evaluate_bundle_va_closure(b_ref)
    b_single, cl_single = dopt.evaluate_fixed_thresholds_closure(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="per_ch",
        intervals_by_cat=intervals,
        folds=[0, 1, 2, 3, 4],
        exposure=1.0,
        enabled_nuisances=tpl.ALL_15_NUISANCES,
        variance_mode="projected_run3",
        allow_dev_pilot=True,
    )
    assert abs(cl_single["va_Z"] - cl_ref["va_Z"]) < 1e-12
    assert abs(cl_single["va_Z_no_qcd_nc"] - cl_ref["va_Z_no_qcd_nc"]) < 1e-12
    assert cl_single["tfmc_order_by_cat"] == cl_ref["tfmc_order_by_cat"]
    for c in cats_5:
        assert abs(cl_single["va_Z_spur"][c] - cl_ref["va_Z_spur"][c]) < 1e-12
        q_sum = float(np.asarray(b_single["categories"][c]["T"][tpl.STAT_QCD], dtype=np.float64)[1:, tpl.WINDOW_BINS].sum())
        assert abs(cl_single["window_qcd_bundle_by_cat"][c] - q_sum) < 1e-12
    tpl.release_jax_caches_and_check_maps("defect2_parity:end", clear_caches=True)


def test_oof_mc_baseline_residual_tf_truth_shape_closure() -> None:
    """Defect 3: OOF-MC baseline * Data-SB residual closes (`Z_spur ~ 0`, `mu` off bounds) when baseline tracks S-shaped truth."""
    if not HAS_JAX:
        pytest.skip("JAX not available")
    edges = np.asarray(tpl.MASS_EDGES, dtype=np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    x = 2.0 * (centres - centres[0]) / (centres[-1] - centres[0]) - 1.0
    n_bins = tpl.N_MASS_BINS
    n_sr = 3
    n_reg = n_sr + 1
    used = np.ones(n_bins, dtype=bool)
    sb_mask = np.asarray(tpl.SIDEBAND_MASK, dtype=bool)

    F_mc = 4000.0 * np.exp(-0.4 * x)
    F2_mc = 4.0 * F_mc
    R_true = np.exp(1.6 * np.sin(3.0 * x) + 0.5 * (x ** 3))
    sr_fracs = np.array([0.05, 0.03, 0.02], dtype=np.float64)

    def _build_cat(R_qcd: np.ndarray) -> dict[str, Any]:
        T = np.zeros((5, n_reg, n_bins), dtype=np.float64)
        S2 = np.zeros((5, n_reg, n_bins), dtype=np.float64)
        # Signal localized in mass window; EWK smooth small background
        win_profile = np.exp(-0.5 * ((centres - 95.0) / 15.0) ** 2)
        T[tpl.STAT_SIGNAL, 1:] = sr_fracs[:, None] * 60.0 * win_profile[None, :]
        S2[tpl.STAT_SIGNAL, 1:] = 0.5 * T[tpl.STAT_SIGNAL, 1:]
        T[tpl.STAT_TOP, 0] = 60.0
        T[tpl.STAT_VV, 0] = 40.0
        T[tpl.STAT_VJETS, 0] = 50.0
        T[tpl.STAT_TOP : tpl.STAT_QCD, 1:] = sr_fracs[:, None] * 25.0 * np.ones((1, n_bins))
        S2[tpl.STAT_TOP : tpl.STAT_QCD, :] = 0.25 * T[tpl.STAT_TOP : tpl.STAT_QCD, :]
        T[tpl.STAT_QCD, 0] = F_mc
        S2[tpl.STAT_QCD, 0] = F2_mc
        for r in range(n_sr):
            T[tpl.STAT_QCD, 1 + r] = sr_fracs[r] * F_mc * R_qcd
            S2[tpl.STAT_QCD, 1 + r] = (sr_fracs[r] * R_qcd) * 4.0 * F_mc

        ewk_T = T[tpl.STAT_TOP : tpl.STAT_QCD].sum(axis=0)
        dT = np.zeros((n_reg, n_bins), dtype=np.float64)
        dS2 = np.zeros((n_reg, n_bins), dtype=np.float64)
        dT[0] = F_mc + ewk_T[0]
        dS2[0] = dT[0]
        dT[1:] = np.where(sb_mask[None, :], T[tpl.STAT_QCD, 1:] + ewk_T[1:], 0.0)
        dS2[1:] = dT[1:]
        lnn_names = ("lumi", "trigger")
        kup = np.ones((2, 5, n_reg, n_bins), dtype=np.float64)
        kdn = np.ones((2, 5, n_reg, n_bins), dtype=np.float64)
        kup[:, :4, 1:, :] = 1.02
        kdn[:, :4, 1:, :] = 1.0 / 1.02
        return {
            "n_sr": n_sr,
            "T": T,
            "S2": S2,
            "data_T": dT,
            "data_S2": dS2,
            "qcd_abcd": {"used": used},
            "lnn_names": lnn_names,
            "kappa_up": kup,
            "kappa_down": kdn,
        }

    # Case A: build R_base from 5 identical OOF folds -> exact match to S-shaped truth
    cat_A = _build_cat(R_true)
    oof_res = dopt.build_oof_mc_baseline_shape(
        [0.2 * F_mc for _ in range(5)],
        [0.2 * cat_A["T"][tpl.STAT_QCD, 1:].sum(axis=0) for _ in range(5)],
        used,
        edges=edges,
    )
    R_base = oof_res["R_base"]
    res_A = dopt.evaluate_oof_baseline_residual_category(cat_A, R_base, residual_orders=(0, 1, 2))
    assert res_A["n_lnn_mc"] == 2
    for r_ord in (0, 1, 2):
        rec = res_A[f"residual_ord_{r_ord}"]
        assert rec["tfmc_ok_mc"] is True and rec["tfmc_ok_data"] is True, rec
        assert rec["mu_at_bound"] is False, rec
        assert rec["closure_ok"] is True and rec["fit_ok"] is True, rec
        assert abs(rec["Z_spur"]) < 1e-4, f"Expected Z_spur ~ 0 at residual_ord_{r_ord}, got {rec}"
        assert abs(rec["mu_hat"]) < 1e-4, rec
        assert math.isfinite(float(rec["sigma_mu"])) and float(rec["sigma_mu"]) > 0.0, rec

    # Case B: inject smooth exponential residual tilt on top of S-shaped R_base -> ord 0 fails, ord 1 & 2 close
    R_tilted = R_base * np.exp(0.6 * x)
    cat_B = _build_cat(R_tilted)
    res_B = dopt.evaluate_oof_baseline_residual_category(cat_B, R_base, residual_orders=(0, 1, 2))
    assert abs(res_B["residual_ord_0"]["Z_spur"]) > 1.0, res_B["residual_ord_0"]
    assert res_B["ftest_chosen_residual_order"] >= 1, res_B
    for r_ord in (1, 2):
        rec = res_B[f"residual_ord_{r_ord}"]
        assert rec["closure_ok"] is True and rec["mu_at_bound"] is False and rec["fit_ok"] is True, rec
        assert abs(rec["Z_spur"]) < 1e-4, f"Expected Z_spur ~ 0 at residual_ord_{r_ord}, got {rec}"
        assert math.isfinite(float(rec["sigma_mu"])) and float(rec["sigma_mu"]) > 0.0, rec
    tpl.release_jax_caches_and_check_maps("defect3_oof:end", clear_caches=True)


def test_oof_residual_tf_production_diffopt_and_combine_parity(tmp_path: Path) -> None:
    """Required `#250` Q3 unit test: production OOF R_base * residual TF through DiffOpt + Combine parity."""
    if not HAS_JAX:
        pytest.skip("JAX not available")
    paths = _write_synthetic_stage34_universe(
        tmp_path / "q3_e2e", fit_var="m_sd", n_pass_per_sample=12000, n_data_pass_sb=12000
    )
    with pytest.raises(ValueError, match="enforce_hard_support=False is disabled"):
        dopt.run_diffopt_fold(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            out_dir=tmp_path / "bad_sup",
            fit_var="m_sd",
            split_mode="1ch",
            test_fold=0,
            k_by_cat={"union": 2},
            enforce_hard_support=False,
            allow_dev_pilot=True,
        )

    opt = dopt.run_diffopt_fold(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=tmp_path / "diffopt_f0",
        fit_var="m_sd",
        split_mode="1ch",
        test_fold=0,
        k_by_cat={"union": 2},
        steps=10,
        eval_every=5,
        n_score_bins=64,
        allow_dev_pilot=True,
    )
    assert opt["tf_mode"] == tpl.TF_FORM
    assert opt["both_sides_support_passed"] is True
    assert opt["stage3_gate"]["stage3_gate_passed"] is True, opt["stage3_gate"]
    post_va = opt["post_projection_va"]
    assert math.isfinite(float(post_va["va_sigma_mu_spur"]["union"])) and float(post_va["va_sigma_mu_spur"]["union"]) > 0.0

    tpl_dir = Path(opt["test_fold_templates_dir"])
    with np.load(tpl_dir / "fold_templates.npz", allow_pickle=False) as zp:
        assert "cat_union__R_base" in zp.files
        assert "cat_union__non_test_r_base" in zp.files
        assert np.all(np.asarray(zp["cat_union__R_base"], dtype=np.float64) >= 0.0)

    cres = ceval.evaluate_combine(
        [tpl_dir],
        tmp_path / "comb_f0",
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
        parity_tol=5e-3,
    )
    assert cres["tf_mode"] == tpl.TF_FORM
    assert cres["both_sides_support_passed"] is True
    assert cres["parity"]["full_nominal"]["parity_pass"] is True
    assert float(cres["parity"]["full_nominal"]["abs_diff"]) < 5e-3
    tf_cl = cres["test_fold_closure"]
    assert math.isfinite(float(tf_cl["va_sigma_mu_spur"]["union"])) and float(tf_cl["va_sigma_mu_spur"]["union"]) > 0.0
    tpl.release_jax_caches_and_check_maps("q3_e2e:end", clear_caches=True)


def test_both_sides_sb_one_sided_sr_rejected_and_projected(tmp_path: Path) -> None:
    """Required `#250` Q4 unit test: one-sided Data-SB SR is rejected, projected down, and fails template/Combine gates."""
    if not HAS_JAX:
        pytest.skip("JAX not available")

    # 1. Low-only SB SR (`missing_side="high"`) and High-only SB SR (`missing_side="low"`)
    for mode_missing in ("high", "low"):
        by_mbin = [np.zeros(0, dtype=np.float64) for _ in range(tpl.N_MASS_BINS)]
        keep_bins = tpl.LOW_SIDEBAND_BINS if mode_missing == "high" else tpl.HIGH_SIDEBAND_BINS
        miss_bins = tpl.HIGH_SIDEBAND_BINS if mode_missing == "high" else tpl.LOW_SIDEBAND_BINS
        for jb in keep_bins:
            by_mbin[jb] = np.array([3.6, 4.0, 4.2], dtype=np.float64)
        for jb in miss_bins:
            by_mbin[jb] = np.array([-2.0, -1.5, 0.2], dtype=np.float64)

        t_one_sided = [3.5]
        q_scores = np.array([3.6, 3.8, 4.0, 4.2, 4.4], dtype=np.float64)
        d_scores = np.sort(np.concatenate([by_mbin[jb] for jb in tpl.SIDEBAND_BINS]))
        res = dopt.evaluate_hard_support_constraint(
            t_one_sided,
            q_scores,
            d_scores,
            by_mbin,
            tfmc_order=0,
            min_raw_qcd_pk=3,
            min_raw_data_sb=3,
        )
        assert res["ok"] is False
        assert res["both_sides_ok_all"] is False
        assert res["missing_side_srs"] == [{"sr": 1, "missing_side": mode_missing}], res

        proj_t, info = dopt.project_ordered_thresholds_to_hard_support(
            t_one_sided,
            q_scores,
            d_scores,
            by_mbin,
            tfmc_order=0,
            min_raw_qcd_pk=3,
            min_raw_data_sb=3,
            return_info=True,
        )
        assert info["changed_by_both_sides"] is True, info
        assert 1 in info["both_sides_changed_srs"], info
        assert proj_t[0] < 0.2, proj_t
        res_proj = dopt.evaluate_hard_support_constraint(
            proj_t,
            q_scores,
            d_scores,
            by_mbin,
            tfmc_order=0,
            min_raw_qcd_pk=3,
            min_raw_data_sb=3,
        )
        assert res_proj["ok"] is True and res_proj["both_sides_ok_all"] is True, res_proj

    # Checkpoint selector & Stage-3 gate reject support_constraint_ok=False even with perfect Z_spur
    ckpt_hist = [
        {"step": 0, "va_loss": -1.0, "va_fit_ok": True, "support_constraint_ok": True, "va_Z_spur": {"union": 0.1}, "any_mu_at_bound": False},
        {"step": 10, "va_loss": -9.0, "va_fit_ok": True, "support_constraint_ok": False, "va_Z_spur": {"union": 0.0}, "any_mu_at_bound": False},
    ]
    sel = dopt.select_diffopt_checkpoint(ckpt_hist)
    assert sel["passed"] is True and sel["selected_step"] == 0
    assert dopt.select_diffopt_checkpoint([ckpt_hist[1]])["passed"] is False
    g_bad = dopt.evaluate_stage3_gate(ckpt_hist[1])
    assert g_bad["stage3_gate_passed"] is False and "support_constraint_violated" in g_bad["stage3_gate_reasons"]

    # Template validation raises TemplateSupportError and Combine gate fails on one-sided Data-SB
    paths = _write_synthetic_stage34_universe(
        tmp_path / "q4_tpl", fit_var="m_sd", n_pass_per_sample=2500, n_data_pass_sb=4000
    )
    iv = {"union": [(0.2, float("inf"))]}
    b = tpl.build_templates_for_thresholds(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="1ch",
        intervals_by_cat=iv,
        folds=[0],
        exposure=1.0,
        allow_dev_pilot=True,
    )
    b["stage3_gate"] = {
        "stage3_gate_passed": True,
        "stage3_gate_reasons": [],
        "va_fit_ok": True,
        "support_constraint_ok": True,
        "used_nonconverged_spur_fallback": False,
        "any_mu_at_bound": False,
        "max_abs_z_spur": 0.1,
        "max_z_spur_threshold": 1.0,
    }
    b["categories"]["union"]["data_counts"][1, tpl.HIGH_SIDEBAND_BINS] = 0
    with pytest.raises(tpl.TemplateSupportError, match="missing_side.*high"):
        tpl.validate_template_support(b, min_raw_qcd_pk=1, min_raw_data_sb=1, raise_on_fail=True)

    td = tpl.save_fold_templates(b, tmp_path / "tpl_one_sided")
    summed = tpl.load_and_sum_fold_templates([td], allow_dev_pilot=True, allow_single_fold_pilot=True)
    assert summed["summed_floors_summary"]["both_sides_support_passed"] is False
    assert summed["summed_floors_summary"]["all_categories_pass"] is False

    c_fail = ceval.evaluate_combine([td], tmp_path / "comb_one_sided", allow_dev_pilot=True, allow_single_fold_pilot=True)
    assert c_fail["both_sides_support_passed"] is False
    assert c_fail["overall_gate_passed"] is False


def test_both_sides_sb_two_sided_sr_passes_unchanged() -> None:
    """Required `#250` Q4 unit test: two-sided Data-SB SR passes unchanged without shifting threshold."""
    if not HAS_JAX:
        pytest.skip("JAX not available")
    by_mbin = [np.zeros(0, dtype=np.float64) for _ in range(tpl.N_MASS_BINS)]
    by_mbin[tpl.LOW_SIDEBAND_BINS[0]] = np.array([2.2, 2.5], dtype=np.float64)
    by_mbin[tpl.HIGH_SIDEBAND_BINS[0]] = np.array([2.3, 2.7], dtype=np.float64)
    t_orig = [2.0]
    q_scores = np.array([2.1, 2.2, 2.4, 2.8], dtype=np.float64)
    d_scores = np.array([2.2, 2.3, 2.5, 2.7], dtype=np.float64)

    res = dopt.evaluate_hard_support_constraint(
        t_orig,
        q_scores,
        d_scores,
        by_mbin,
        tfmc_order=0,
        min_raw_qcd_pk=3,
        min_raw_data_sb=3,
    )
    assert res["ok"] is True
    assert res["both_sides_ok_all"] is True
    assert res["missing_side_srs"] == []

    proj_t, info = dopt.project_ordered_thresholds_to_hard_support(
        t_orig,
        q_scores,
        d_scores,
        by_mbin,
        tfmc_order=0,
        min_raw_qcd_pk=3,
        min_raw_data_sb=3,
        return_info=True,
    )
    assert proj_t == t_orig
    assert info["changed_by_both_sides"] is False
    assert info["both_sides_changed_srs"] == []

    d_cnt = np.zeros((2, tpl.N_MASS_BINS), dtype=np.int64)
    d_cnt[1, tpl.LOW_SIDEBAND_BINS[0]] = 2
    d_cnt[1, tpl.HIGH_SIDEBAND_BINS[0]] = 2
    cat_ok = {
        "n_sr": 1,
        "data_counts": d_cnt,
        "floors": {"n_raw_qcd_pk": [4], "n_raw_data_sb": [4]},
    }
    sup = tpl.validate_template_support(cat_ok, min_raw_qcd_pk=3, min_raw_data_sb=3, raise_on_fail=True)
    assert sup["ok"] is True and sup["both_sides_ok"] is True


def test_fold_matched_data_mc_splits_under_fold_logit_shift(tmp_path: Path) -> None:
    """Fold-matched sp_val=0(tr)/1(va) Data+MC moments survive strong per-fold logit shift."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = _write_synthetic_stage34_universe(
        tmp_path / "fshift", fit_var="m_sd", n_pass_per_sample=4000, n_data_pass_sb=6000
    )

    def _shift_fold1_parquet(pq_path: Path) -> None:
        tbl = pq.read_table(pq_path)
        cols = {nm: tbl[nm].to_numpy(zero_copy_only=False) for nm in tbl.column_names}
        f_arr = cols["fold"]
        sig = cols["sig_logit"].astype(np.float64, copy=True)
        # Apply +3.0 logit shift strictly on fold=1 across both MC and Data Pass_sb
        m_f1 = f_arr == 1
        sig[m_f1] = sig[m_f1] + 3.0
        cols["sig_logit"] = sig.astype(tbl["sig_logit"].type.to_pandas_dtype(), copy=False)
        if "sig_score" in cols:
            cols["sig_score"] = (1.0 / (1.0 + np.exp(-np.clip(sig, -30.0, 30.0)))).astype(
                tbl["sig_score"].type.to_pandas_dtype(), copy=False
            )
        new_tbl = pa.table(
            {nm: pa.array(cols[nm], type=tbl.schema.field(nm).type) for nm in tbl.column_names},
            schema=tbl.schema,
        )
        pq.write_table(new_tbl, pq_path)

    mc_mf = json.loads((paths["mc_cache"] / "mc_cache_manifest.json").read_text())
    for p_str in mc_mf["parquet_paths_by_var"]["nominal"]:
        _shift_fold1_parquet(Path(p_str))
    d_mf = json.loads((paths["data_scored"] / "data_scored_manifest.json").read_text())
    _shift_fold1_parquet(Path(d_mf["output_parquet"]))

    grid = tpl.build_1d_score_grid_for_diffopt(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="1ch",
        test_fold=0,
        enabled_nuisances=["lumi"],
        allow_dev_pilot=True,
    )
    gc = grid["categories"]["union"]
    # n_raw_data_sb_grid stays identical across both splits (full 4/5 non_test_folds),
    # while data_T_sb[1] (fold 1 shifted +3.0) concentrates in high-score bins relative to data_T_sb[0].
    np.testing.assert_array_equal(gc["n_raw_data_sb_grid"][0], gc["n_raw_data_sb_grid"][1])
    hi_half = slice(int(gc["n_bins_score"]) // 2, None)
    assert float(gc["data_T_sb"][1, hi_half].sum()) > 1.5 * float(gc["data_T_sb"][0, hi_half].sum())
    assert "data_fail_near_T_0" in gc and "data_fail_near_T_1" in gc
    if HAS_JAX:
        opt = dopt.optimize_1d_diffopt(
            grid,
            {"union": 2},
            steps=4,
            eval_every=2,
            min_raw_qcd_pk=3,
            min_raw_data_sb=3,
        )
        assert len(opt["checkpoint_thresholds"]) >= 1
        assert opt["tfmc_order_diffopt_init"]["union"] >= 0


def _g3_mutate_fold_parquet(
    pq_path: Path,
    *,
    target_fold: int,
    logit_shift: float = 0.0,
    qcd_win_scale: float = 1.0,
    ewk_scale: float = 1.0,
    m_col: str = "m_sd",
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tbl = pq.read_table(pq_path)
    cols = {nm: tbl[nm].to_numpy(zero_copy_only=False) for nm in tbl.column_names}
    m_f = cols["fold"] == int(target_fold)
    if logit_shift != 0.0:
        sig = cols["sig_logit"].astype(np.float64, copy=True)
        sig[m_f] = sig[m_f] + float(logit_shift)
        cols["sig_logit"] = sig.astype(tbl["sig_logit"].type.to_pandas_dtype(), copy=False)
        if "sig_score" in cols:
            cols["sig_score"] = (1.0 / (1.0 + np.exp(-np.clip(sig, -30.0, 30.0)))).astype(
                tbl["sig_score"].type.to_pandas_dtype(), copy=False
            )
    if "proc_id" in cols and "w_255" in cols:
        pr = cols["proc_id"]
        mv = cols[m_col].astype(np.float64, copy=False)
        w = cols["w_255"].astype(np.float64, copy=True)
        w2 = cols["w_base_sq"].astype(np.float64, copy=True) if "w_base_sq" in cols else None
        if qcd_win_scale != 1.0:
            mq = m_f & (pr == 5) & (mv > tpl.BLIND_MASS_MIN_GEV) & (mv < tpl.BLIND_MASS_MAX_GEV)
            w[mq] *= float(qcd_win_scale)
            if w2 is not None:
                w2[mq] *= float(qcd_win_scale) ** 2
        if ewk_scale != 1.0:
            me = m_f & (pr >= 2) & (pr <= 4)
            w[me] *= float(ewk_scale)
        cols["w_255"] = w.astype(tbl["w_255"].type.to_pandas_dtype(), copy=False)
        if w2 is not None:
            cols["w_base_sq"] = w2.astype(tbl["w_base_sq"].type.to_pandas_dtype(), copy=False)
    new_tbl = pa.table(
        {nm: pa.array(cols[nm], type=tbl.schema.field(nm).type) for nm in tbl.column_names},
        schema=tbl.schema,
    )
    pq.write_table(new_tbl, pq_path)


def test_g3_01_edge_scan_fold_matched_to_diffopt(tmp_path: Path) -> None:
    """G3-01 regression: edge scan matches va_fold MC with va_fold Data identically to run_diffopt_fold."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    paths = _write_synthetic_stage34_universe(
        tmp_path / "g3_01", fit_var="m_sd", seed=3701, n_pass_per_sample=5000, n_data_pass_sb=6000
    )
    mc_mf = json.loads((paths["mc_cache"] / "mc_cache_manifest.json").read_text())
    for p_str in mc_mf["parquet_paths_by_var"]["nominal"]:
        _g3_mutate_fold_parquet(Path(p_str), target_fold=1, logit_shift=2.8, ewk_scale=6.0)
    d_mf = json.loads((paths["data_scored"] / "data_scored_manifest.json").read_text())
    _g3_mutate_fold_parquet(Path(d_mf["output_parquet"]), target_fold=1, logit_shift=2.8)

    opt_dir = tmp_path / "g3_01_opt"
    opt_s = dopt.run_diffopt_fold(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=opt_dir,
        fit_var="m_sd",
        split_mode="1ch",
        test_fold=0,
        k_by_cat={"union": 2},
        enabled_nuisances=["lumi"],
        steps=4,
        eval_every=2,
        allow_dev_pilot=True,
    )
    assert opt_s["stage3_gate"]["stage3_gate_passed"] is True, opt_s["stage3_gate"]

    scan_dir = tmp_path / "g3_01_scan"
    scan_s = escan.run_edge_scan(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=scan_dir,
        fit_var="m_sd",
        split_mode="1ch",
        k_by_cat={"union": 2},
        folds=[0],
        edges=[0.01],
        ref_edge=0.01,
        ref_diffopt_dirs=[opt_dir],
        enabled_nuisances=["lumi"],
        allow_dev_pilot=True,
        allow_single_fold_pilot=True,
    )
    xc = scan_s["edge001_va_crosscheck"]["0"]
    g0 = scan_s["edges_summary"][0]["per_fold_gates"]["0"]
    assert "error" not in g0
    assert xc["discrete_va_fit_ok"] is True
    assert abs(float(xc["abs_diff_va_Z"])) < 1e-6, xc
    assert abs(float(xc["abs_diff_max_abs_z_spur"])) < 1e-6, xc


def test_g3_02_edge_scan_va_rbase_no_infold_leakage(tmp_path: Path) -> None:
    """G3-02 regression: shared edge-scan / diffopt helper builds va R_base strictly on tr_folds (zero va_fold leakage)."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    u_base = _write_synthetic_stage34_universe(
        tmp_path / "g3_02_base", fit_var="m_sd", seed=3702, n_pass_per_sample=5000, n_data_pass_sb=6000
    )
    u_pert_root = tmp_path / "g3_02_pert"
    shutil.copytree(tmp_path / "g3_02_base", u_pert_root)
    u_pert = {k: u_pert_root / v.name for k, v in u_base.items()}
    mc_mf_p = json.loads((u_pert["mc_cache"] / "mc_cache_manifest.json").read_text())
    for var_name, plist in mc_mf_p["parquet_paths_by_var"].items():
        mc_mf_p["parquet_paths_by_var"][var_name] = [str(u_pert["mc_cache"] / Path(p).name) for p in plist]
    for var_name, pstr in mc_mf_p["fail_hists_by_var"].items():
        mc_mf_p["fail_hists_by_var"][var_name] = str(u_pert["mc_cache"] / Path(pstr).name)
    (u_pert["mc_cache"] / "mc_cache_manifest.json").write_text(json.dumps(mc_mf_p, indent=2))
    pre_mf_p = json.loads((u_pert["data_prepass"] / "data_prepass_manifest.json").read_text())
    pre_mf_p["fail_hists_npz"] = str(u_pert["data_prepass"] / Path(pre_mf_p["fail_hists_npz"]).name)
    (u_pert["data_prepass"] / "data_prepass_manifest.json").write_text(json.dumps(pre_mf_p, indent=2))
    sco_mf_p = json.loads((u_pert["data_scored"] / "data_scored_manifest.json").read_text())
    sco_mf_p["output_parquet"] = str(u_pert["data_scored"] / Path(sco_mf_p["output_parquet"]).name)
    (u_pert["data_scored"] / "data_scored_manifest.json").write_text(json.dumps(sco_mf_p, indent=2))

    # Perturb ONLY va_fold=1 window QCD MC weights by 5x
    for p_str in mc_mf_p["parquet_paths_by_var"]["nominal"]:
        _g3_mutate_fold_parquet(Path(p_str), target_fold=1, qcd_win_scale=5.0)

    iv = {"union": [(0.4, float("inf")), (-0.6, 0.4)]}

    def _shared_va_rbase(paths: dict[str, Path]) -> np.ndarray:
        st = dopt.accumulate_va_tr_nt_pass_states(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            fit_var="m_sd",
            split_mode="1ch",
            test_fold=0,
            intervals_by_cat=iv,
            variance_mode="projected_run3",
            enabled_nuisances=("lumi", "qcd_nc"),
            allow_dev_pilot=True,
            xsec_unc_json=tpl.DEFAULT_XSEC_UNC_JSON,
            data_tasks_json=tpl.DEFAULT_DATA_TASKS_JSON,
            include_non_test_and_test=False,
        )
        tr_qcd, tr_oof, tr_rb = dopt.build_oof_qcd_context_from_pass_state(
            st["tr_pass_state"], st["tr_folds"], fail_near_min_vsc=0.01
        )
        b_va = tpl._assemble_bundle_from_pass_and_fail(
            st["va_pass_state"],
            fail_near_min_vsc=0.01,
            allow_zero_sr_qcd=True,
            non_test_qcd_ts2_by_cat=tr_qcd,
            non_test_r_base_by_cat=tr_rb,
            oof_mc_qcd_by_cat=tr_oof,
        )
        return np.asarray(b_va["categories"]["union"]["R_base"], dtype=np.float64)

    rb_base = _shared_va_rbase(u_base)
    rb_pert = _shared_va_rbase(u_pert)
    np.testing.assert_array_equal(rb_base, rb_pert)


def test_g3_03_edge_scan_support_consistency_and_mismatch_raise(tmp_path: Path) -> None:
    """G3-03 regression: 4/5 support_bundle yields consistent gate and mismatch vs ref raises RuntimeError."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    paths = _write_synthetic_stage34_universe(
        tmp_path / "g3_03", fit_var="m_sd", seed=3703, n_pass_per_sample=12000, n_data_pass_sb=12000
    )
    iv = {"union": [(0.4, float("inf")), (-0.6, 0.4)]}
    st = dopt.accumulate_va_tr_nt_pass_states(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        fit_var="m_sd",
        split_mode="1ch",
        test_fold=0,
        intervals_by_cat=iv,
        variance_mode="projected_run3",
        enabled_nuisances=("lumi",),
        allow_dev_pilot=True,
        xsec_unc_json=tpl.DEFAULT_XSEC_UNC_JSON,
        data_tasks_json=tpl.DEFAULT_DATA_TASKS_JSON,
        include_non_test_and_test=True,
    )
    va_b = tpl._assemble_bundle_from_pass_and_fail(st["va_pass_state"], fail_near_min_vsc=0.01, allow_zero_sr_qcd=True)
    nt_b = tpl._assemble_bundle_from_pass_and_fail(st["non_test_pass_state"], fail_near_min_vsc=0.01, allow_zero_sr_qcd=True)
    # Simulate sparse 1-fold va_bundle (<3 counts) while 4/5 non_test_bundle passes
    va_b["categories"]["union"]["floors"]["n_raw_qcd_pk"] = [2, 10]
    va_b["categories"]["union"]["floors"]["min_raw_qcd_pk"] = 2
    va_b["categories"]["union"]["floors"]["passes_floor_ge3"] = False
    va_cl = dopt.evaluate_bundle_va_closure(va_b, support_bundle=nt_b)
    assert va_cl["stage3_gate"]["support_constraint_ok"] is True
    assert "support_constraint_violated" not in va_cl["stage3_gate"]["stage3_gate_reasons"]

    # End-to-end mismatch raise check in run_edge_scan
    opt_dir = tmp_path / "g3_03_opt"
    opt_s = dopt.run_diffopt_fold(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=opt_dir,
        fit_var="m_sd",
        split_mode="1ch",
        test_fold=0,
        k_by_cat={"union": 2},
        enabled_nuisances=["lumi"],
        steps=4,
        eval_every=2,
        allow_dev_pilot=True,
    )
    assert opt_s["stage3_gate"]["support_constraint_ok"] is True
    # Flip support_constraint_ok in both frozen_thresholds.json and opt_summary.json to force mismatch against edge scan's nt_support_bundle
    for jname in ("frozen_thresholds.json", "opt_summary.json"):
        jp = opt_dir / jname
        if jp.is_file():
            jd = json.loads(jp.read_text())
            jd["stage3_gate"]["support_constraint_ok"] = False
            jp.write_text(json.dumps(jd, indent=2))
    with pytest.raises(RuntimeError, match="Edge-scan va support mismatch"):
        escan.run_edge_scan(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            out_dir=tmp_path / "g3_03_scan",
            fit_var="m_sd",
            split_mode="1ch",
            k_by_cat={"union": 2},
            folds=[0],
            edges=[0.01],
            ref_edge=0.01,
            ref_diffopt_dirs=[opt_dir],
            enabled_nuisances=["lumi"],
            allow_dev_pilot=True,
            allow_single_fold_pilot=True,
        )


def test_g3_04_direct_cat_inputs_sp_val_uses_split_fail() -> None:
    """G3-04 regression: direct _cat_inputs_from_thresholds(..., sp_val=0/1) reads data_fail_near_{T,S2}_{0,1}."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    g_cnt = 4
    j = tpl.N_MASS_BINS
    gc = {
        "s_center": np.linspace(-1.0, 1.0, g_cnt),
        "T": np.ones((2, g_cnt, 5, j), dtype=np.float64),
        "S2": np.ones((2, g_cnt, 5, j), dtype=np.float64) * 0.1,
        "T_qcd_tr_folds": np.ones((3, g_cnt, j), dtype=np.float64),
        "F_qcd_tr_folds": np.ones((3, j), dtype=np.float64) * 10.0,
        "T_fail_0": np.ones((5, j), dtype=np.float64) * 10.0,
        "S2_fail_0": np.ones((5, j), dtype=np.float64),
        "T_fail_1": np.ones((5, j), dtype=np.float64) * 10.0,
        "S2_fail_1": np.ones((5, j), dtype=np.float64),
        "data_T_sb": np.ones((2, g_cnt, j), dtype=np.float64) * 20.0,
        "data_S2_sb": np.ones((2, g_cnt, j), dtype=np.float64) * 4.0,
        "data_fail_near_T": np.ones(j, dtype=np.float64) * 100.0,
        "data_fail_near_S2": np.ones(j, dtype=np.float64) * 10.0,
        "data_fail_near_T_0": np.ones(j, dtype=np.float64) * 75.0,
        "data_fail_near_S2_0": np.ones(j, dtype=np.float64) * 7.5,
        "data_fail_near_T_1": np.ones(j, dtype=np.float64) * 250.0,
        "data_fail_near_S2_1": np.ones(j, dtype=np.float64) * 25.0,
        "VV_T": np.ones((2, g_cnt, j), dtype=np.float64),
        "VV_S2": np.ones((2, g_cnt, j), dtype=np.float64) * 0.1,
        "n_raw_qcd_pk_grid": np.ones((2, g_cnt), dtype=np.float64) * 5.0,
        "n_raw_data_sb_grid": np.ones((2, g_cnt), dtype=np.float64) * 5.0,
    }
    t_arr = jnp.asarray([0.0], dtype=jnp.float64)
    xsec_j = jnp.asarray([1.0], dtype=jnp.float64)
    _, _, _, aux0 = dopt._cat_inputs_from_thresholds(
        gc, 0, t_arr, 0.03, True,
        sample_proc_stat=(0,), sample_xsec=xsec_j, enabled_nuisances=("lumi",),
        req_jet_vars=(), need_pu=False, need_theory=False,
    )
    _, _, _, aux1 = dopt._cat_inputs_from_thresholds(
        gc, 1, t_arr, 0.03, True,
        sample_proc_stat=(0,), sample_xsec=xsec_j, enabled_nuisances=("lumi",),
        req_jet_vars=(), need_pu=False, need_theory=False,
    )
    assert abs(float(aux0["data_T"][0, 0]) - 75.0) < 1e-12
    assert abs(float(aux1["data_T"][0, 0]) - 250.0) < 1e-12


def test_g3_05_init_ftest_clamps_negative_per_sr_ewk_residual() -> None:
    """G3-05 regression: init F-test clamps negative per-SR EWK-subtracted residuals to zero like production."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    n_proc = len(tpl.STAT_PROCESSES)
    j = tpl.N_MASS_BINS
    T_45 = np.zeros((n_proc, 3, j), dtype=np.float64)
    S2_45 = np.zeros((n_proc, 3, j), dtype=np.float64)
    dT_45 = np.zeros((3, j), dtype=np.float64)
    dS2_45 = np.zeros((3, j), dtype=np.float64)

    T_45[tpl.STAT_QCD, 0, :] = 100.0
    dT_45[0, :] = 120.0
    T_45[tpl.STAT_TOP, 0, :] = 20.0
    dS2_45[0, :] = 120.0
    S2_45[tpl.STAT_TOP, 0, :] = 4.0

    # SR1 has negative EWK-subtracted yield (-5.0) while SR2 has +12.0 in bin 0; F-fail bin 1 is negative (-3.0)
    dT_45[1, 0] = 5.0
    T_45[tpl.STAT_TOP, 1, 0] = 10.0
    dT_45[2, 0] = 15.0
    T_45[tpl.STAT_TOP, 2, 0] = 3.0
    dT_45[0, 1] = 2.0
    T_45[tpl.STAT_TOP, 0, 1] = 5.0
    dT_45[1:, 1:] = 20.0
    T_45[tpl.STAT_TOP, 1:, 1:] = 2.0
    dS2_45[1:, :] = 25.0
    S2_45[tpl.STAT_TOP, 1:, :] = 2.0

    r_base = np.full(j, 0.25, dtype=np.float64)
    F_45, F2_45, A_45, A2_45, used_45, _ = dopt._compute_init_ftest_arrays(T_45, S2_45, dT_45, dS2_45, r_base)

    assert abs(float(A_45[0]) - 12.0) < 1e-12, A_45[0]
    assert float(F_45[1]) == 0.0 and not bool(used_45[1])
    assert abs(float(A2_45[0]) - 54.0) < 1e-12

    ewk_T = T_45[tpl.STAT_TOP : tpl.STAT_QCD].sum(axis=0)
    ewk_S2 = S2_45[tpl.STAT_TOP : tpl.STAT_QCD].sum(axis=0)
    zeros_1d = np.zeros(j, dtype=np.float64)
    far_ones = np.full(j, 100.0, dtype=np.float64)
    prod = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
        dT_45,
        dS2_45,
        far_ones,
        far_ones,
        ewk_T,
        ewk_S2,
        zeros_1d,
        zeros_1d,
        R_base=r_base,
        mc_F_near=T_45[tpl.STAT_QCD, 0],
    )
    ft_init = tpl.select_tf_order_ftest(
        A_45,
        A2_45,
        F_45 * np.where(used_45, r_base, 1.0),
        F2_45 * (np.where(used_45, r_base, 1.0) ** 2),
        edges=tpl.MASS_EDGES,
        fit_mask=tpl.SIDEBAND_MASK,
        used=used_45,
    )
    assert int(ft_init["chosen_order"]) == int(prod["tf_ftest"]["chosen_order"])


def test_g3_06_permute_bundle_srs_permutes_data_counts() -> None:
    """G3-06 regression: _permute_bundle_srs permutes data_counts alongside data_T and floors."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    n_proc = len(tpl.STAT_PROCESSES)
    j = tpl.N_MASS_BINS
    data_T = np.ones((3, j), dtype=np.float64) * 5.0
    data_T[2, tpl.HIGH_SIDEBAND_BINS] = 0.0
    data_counts = np.full((3, j), 5, dtype=np.int64)
    data_counts[2, tpl.HIGH_SIDEBAND_BINS] = 0

    bundle = {
        "categories": {
            "union": {
                "n_sr": 2,
                "intervals": [(0.0, 0.5), (0.5, float("inf"))],
                "T": np.ones((n_proc, 3, j), dtype=np.float64),
                "S2": np.ones((n_proc, 3, j), dtype=np.float64),
                "data_T": data_T,
                "data_S2": data_T.copy(),
                "data_counts": data_counts,
                "kappa_up": np.ones((1, n_proc, 3, j), dtype=np.float64),
                "kappa_down": np.ones((1, n_proc, 3, j), dtype=np.float64),
                "floors": {
                    "n_raw_qcd_pk": [10, 10],
                    "n_raw_data_sb": [10, 5],
                    "n_raw_data_sb_bins": [13, 3],
                    "n_raw_data_sb_low_bins": [3, 3],
                    "n_raw_data_sb_high_bins": [10, 0],
                },
            }
        }
    }
    perm = dopt._permute_bundle_srs(bundle, {"union": [1, 0]})
    cn = perm["categories"]["union"]
    assert cn["data_counts"].shape == (3, j)
    np.testing.assert_array_equal(cn["data_counts"][1], data_counts[2])
    np.testing.assert_array_equal(cn["data_counts"][2], data_counts[1])
    val = tpl.validate_template_support(perm, raise_on_fail=False)
    assert val["both_sides_ok"] is False
    assert val["by_cat"]["union"]["n_raw_data_sb_high_bins"] == [0, 10]
    assert len(val["failing_srs"]) == 1
    assert val["failing_srs"][0]["sr"] == 1 and val["failing_srs"][0]["missing_side"] == "high"


def test_nonpositive_inclusive_sample_emits_raw_sums_and_exact_merged_kappa() -> None:
    """NLO negative-weight regression (`01:16:44` fix): sample with <=0 inclusive Pass sum & nonzero SR bin emits raw sums."""
    import stage34.templates_v26 as tpl

    j_bins = tpl.N_MASS_BINS
    n_reg = 2  # row 0 unassigned + SR 1
    sr_ids = [1]
    sr_bin = 5  # inside [50, 150) GeV window

    # Positive member WWto4Q
    y_ww = np.zeros((n_reg, j_bins), dtype=np.float64)
    v_ww = np.zeros((n_reg, j_bins), dtype=np.float64)
    y_ww[1, sr_bin] = 10.0
    v_ww[1, sr_bin] = 1.0  # n_eff = 100 >= 10
    pu_up_ww_y = np.zeros_like(y_ww)
    pu_dn_ww_y = np.zeros_like(y_ww)
    pu_up_ww_y[1, sr_bin] = 12.0
    pu_dn_ww_y[1, sr_bin] = 8.0
    pu_v_ww = v_ww.copy()

    # Member ZZto4Q with negative weight in bin 6 (total incl sum = -8.0 <= 0) but +4.0 in bin 5
    y_zz = np.zeros((n_reg, j_bins), dtype=np.float64)
    v_zz = np.zeros((n_reg, j_bins), dtype=np.float64)
    y_zz[1, sr_bin] = 4.0
    v_zz[1, sr_bin] = 0.04
    y_zz[1, sr_bin + 1] = -12.0
    v_zz[1, sr_bin + 1] = 1.44
    pu_up_zz_y = y_zz.copy()
    pu_dn_zz_y = y_zz.copy()
    pu_up_zz_y[1, sr_bin] = 4.8
    pu_dn_zz_y[1, sr_bin] = 3.2
    pu_v_zz = v_zz.copy()

    def _make_th(y_arr: np.ndarray, v_arr: np.ndarray, pdf_sig: float, scale_hi: float, isr_up: float):
        pdf_y = np.repeat(y_arr[:, None, :], 101, axis=1)
        pdf_v = np.repeat(v_arr[:, None, :], 101, axis=1)
        pdf_y[1, 1, sr_bin] = y_arr[1, sr_bin] * (1.0 + pdf_sig)
        scale_y = np.repeat(y_arr[:, None, :], 9, axis=1)
        scale_v = np.repeat(v_arr[:, None, :], 9, axis=1)
        scale_y[1, 0, sr_bin] = y_arr[1, sr_bin] * scale_hi
        scale_y[1, 8, sr_bin] = y_arr[1, sr_bin] * (2.0 - scale_hi)
        ps_y = np.repeat(y_arr[:, None, :], 4, axis=1)
        ps_v = np.repeat(v_arr[:, None, :], 4, axis=1)
        ps_y[1, 2, sr_bin] = y_arr[1, sr_bin] * isr_up
        ps_y[1, 0, sr_bin] = y_arr[1, sr_bin] * (2.0 - isr_up)
        return {"pdf": (pdf_y, pdf_v), "scale": (scale_y, scale_v), "ps": (ps_y, ps_v), "alphas": None}

    ent_th_ww = tpl._build_theory_sample_entry((y_ww, v_ww), _make_th(y_ww, v_ww, 0.10, 1.20, 1.05), sr_ids)
    ent_th_zz = tpl._build_theory_sample_entry((y_zz, v_zz), _make_th(y_zz, v_zz, 0.25, 1.40, 1.15), sr_ids)
    assert ent_th_ww is not None and "nonpositive_nominal" not in ent_th_ww
    assert ent_th_zz is not None and ent_th_zz.get("nonpositive_nominal") is True
    for rf in ("pdf_up", "pdf_down", "pdf_central", "scale_up", "scale_down", "ps_isr_up", "ps_isr_down", "ps_fsr_up", "ps_fsr_down"):
        assert math.isnan(ent_th_zz[rf]), (rf, ent_th_zz[rf])
        assert math.isnan(ent_th_zz["regions"]["1"][rf])
        assert math.isnan(ent_th_zz["regions"]["1"]["mass_range"][rf])
    assert ent_th_zz["regions"]["1"]["mass_bins"][sr_bin + 1]["nonpositive_nominal"] is True
    assert math.isnan(ent_th_zz["regions"]["1"]["mass_bins"][sr_bin + 1]["pdf_up"])

    ent_pu_ww = tpl._build_updown_sample_entry("pileup", (y_ww, v_ww), (pu_up_ww_y, pu_v_ww), (pu_dn_ww_y, pu_v_ww), sr_ids)
    ent_pu_zz = tpl._build_updown_sample_entry("pileup", (y_zz, v_zz), (pu_up_zz_y, pu_v_zz), (pu_dn_zz_y, pu_v_zz), sr_ids)
    assert ent_pu_ww is not None and "nonpositive_nominal" not in ent_pu_ww
    assert ent_pu_zz is not None and ent_pu_zz.get("nonpositive_nominal") is True
    assert math.isnan(ent_pu_zz["pu_up"]) and math.isnan(ent_pu_zz["pu_down"])
    assert math.isnan(ent_pu_zz["regions"]["1"]["pu_up"])
    assert math.isnan(ent_pu_zz["regions"]["1"]["mass_bins"][sr_bin + 1]["pu_up"])

    sample_names = ["WWto4Q", "ZZto4Q"]
    sample_proc_stat = np.asarray([tpl.STAT_VV, tpl.STAT_VV], dtype=np.int8)
    pass_sample_y = np.stack([y_ww, y_zz], axis=0)
    used_mask = np.zeros(j_bins, dtype=bool)
    used_mask[sr_bin] = True
    lnn_names, kup, kdn, _ = tpl.compute_merged_lnn_kappas_for_category(
        "union",
        1,
        sample_names,
        sample_proc_stat,
        pass_sample_y,
        {
            "pileup": {"WWto4Q": ent_pu_ww, "ZZto4Q": ent_pu_zz},
            "theory": {"WWto4Q": ent_th_ww, "ZZto4Q": ent_th_zz},
        },
        None,
        None,
        {"WWto4Q": 0.1, "ZZto4Q": 0.1},
        used_mask,
        ("pileup", "theory_pdf", "theory_scale", "theory_ps_isr"),
    )
    assert np.all(np.isfinite(kup)) and np.all(np.isfinite(kdn))
    idx_pu = lnn_names.index("pileup")
    idx_pdf = lnn_names.index("theory_pdf")
    idx_sc = lnn_names.index("theory_scale_bkg_vv")
    idx_isr = lnn_names.index("theory_ps_isr")
    # Hand-computed merged nominal = 10 + 4 = 14
    exp_pu_up = (12.0 + 4.8) / 14.0
    exp_pu_dn = (8.0 + 3.2) / 14.0
    exp_pdf_up = 1.0 + (10.0 * 0.10 + 4.0 * 0.25) / 14.0
    exp_sc_up = (10.0 * 1.20 + 4.0 * 1.40) / 14.0
    exp_isr_up = (10.0 * 1.05 + 4.0 * 1.15) / 14.0
    assert abs(float(kup[idx_pu, tpl.STAT_VV, 1, sr_bin]) - exp_pu_up) < 1e-12
    assert abs(float(kdn[idx_pu, tpl.STAT_VV, 1, sr_bin]) - exp_pu_dn) < 1e-12
    assert abs(float(kup[idx_pdf, tpl.STAT_VV, 1, sr_bin]) - exp_pdf_up) < 1e-12
    assert abs(float(kup[idx_sc, tpl.STAT_VV, 1, sr_bin]) - exp_sc_up) < 1e-12
    assert abs(float(kup[idx_isr, tpl.STAT_VV, 1, sr_bin]) - exp_isr_up) < 1e-12

    # Reference positive-only case: zero change and finite everywhere
    y_pos = np.zeros_like(y_ww)
    y_pos[1, sr_bin] = 4.0
    v_pos = np.zeros_like(v_ww)
    v_pos[1, sr_bin] = 0.04
    ent_th_pos = tpl._build_theory_sample_entry((y_pos, v_pos), _make_th(y_pos, v_pos, 0.25, 1.40, 1.15), sr_ids)
    assert ent_th_pos is not None and "nonpositive_nominal" not in ent_th_pos
    assert math.isfinite(float(ent_th_pos["pdf_up"]))
    _, kup_ref, kdn_ref, _ = tpl.compute_merged_lnn_kappas_for_category(
        "union", 1, sample_names, sample_proc_stat, np.stack([y_ww, y_pos], axis=0),
        {"pileup": {"WWto4Q": ent_pu_ww, "ZZto4Q": tpl._build_updown_sample_entry("pileup", (y_pos, v_pos), (pu_up_zz_y * np.where(y_pos > 0, 1.0, 0.0), v_pos), (pu_dn_zz_y * np.where(y_pos > 0, 1.0, 0.0), v_pos), sr_ids)},
         "theory": {"WWto4Q": ent_th_ww, "ZZto4Q": ent_th_pos}},
        None, None, {"WWto4Q": 0.1, "ZZto4Q": 0.1}, used_mask, ("pileup", "theory_pdf", "theory_scale", "theory_ps_isr"),
    )
    assert abs(float(kup_ref[idx_pdf, tpl.STAT_VV, 1, sr_bin]) - exp_pdf_up) < 1e-12
    assert abs(float(kup_ref[idx_sc, tpl.STAT_VV, 1, sr_bin]) - exp_sc_up) < 1e-12
    assert abs(float(kup_ref[idx_isr, tpl.STAT_VV, 1, sr_bin]) - exp_isr_up) < 1e-12


def test_spurious_signal_null_fit_converges_at_zero_qcd_zero_data_boundary() -> None:
    """Zero-expected, zero-data bins must allow `nu == 0, d == 0` so `mu = 0` null fits converge cleanly when `v -> 0`."""
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from vvv_diffopt import stats
    except ImportError as exc:
        pytest.skip(f"ml-jax not available: {exc}")

    edges = np.asarray(tpl.MASS_EDGES, dtype=np.float64)
    n_bins = int(tpl.N_MASS_BINS)
    n_reg = 4
    spec = stats.ModelSpec(n_regions=n_reg, n_bins=n_bins, tfmc_order=1, lnn_names=(), qcd_bounds=True)

    # Synthetic yields: SR 1 has tiny QCD pushing v[0]->0 and two zero-EWK/zero-QCD/zero-truth bins with T_sig > 0
    T = np.zeros((5, n_reg, n_bins), dtype=np.float64)
    S2 = np.zeros_like(T)
    T[stats.QCD, 0, :] = 1e5
    S2[stats.QCD, 0, :] = 1e7
    # Background EWK present everywhere except SR 1 bins 16 and 21
    T[tpl.STAT_VV, 1:, :] = 2.0
    S2[tpl.STAT_VV, 1:, :] = 0.04
    T[tpl.STAT_VV, 1, 16] = 0.0
    S2[tpl.STAT_VV, 1, 16] = 0.0
    T[tpl.STAT_VV, 1, 21] = 0.0
    S2[tpl.STAT_VV, 1, 21] = 0.0
    # QCD SR yields: small in SR 1 except zero in bins 16 & 21; smooth elsewhere
    T[stats.QCD, 1, :] = 0.05
    T[stats.QCD, 1, 16] = 0.0
    T[stats.QCD, 1, 21] = 0.0
    T[stats.QCD, 2, :] = 1.5
    T[stats.QCD, 3, :] = 3.0
    S2[stats.QCD, 1:, :] = 0.01 * np.maximum(T[stats.QCD, 1:, :], 0.0)
    # Signal present including SR 1 bins 16 and 21
    T[stats.SIGNAL, 1:, :] = 0.5
    S2[stats.SIGNAL, 1:, :] = 0.0025

    kup = jnp.ones((0, 5, n_reg, n_bins), dtype=jnp.float64)
    kdn = jnp.ones((0, 5, n_reg, n_bins), dtype=jnp.float64)
    inp = stats.prepare_inputs(
        spec, jnp.asarray(T), jnp.asarray(S2), kup, kdn, jnp.asarray(edges), used=jnp.ones(n_bins, dtype=bool)
    )
    # Background truth: matches EWK + zero in SR1 bins 16, 21 and slightly below predicted QCD in SR 1 to drive v[0]->0
    truth = T[1 : stats.QCD].sum(axis=0) + T[stats.QCD]
    truth[1, :] = T[tpl.STAT_VV, 1, :]  # zero QCD data in SR 1 so v[0] -> 0.0
    truth_j = jnp.asarray(truth, dtype=jnp.float64)
    sig_truth_j = jnp.asarray(np.where(T[stats.QCD] > 0, np.sqrt(np.maximum(S2[stats.QCD], 0.0)), 0.0), dtype=jnp.float64).at[0].set(0.0)

    layout, _ = stats.param_layout(spec)
    p_zero = stats.nominal_params(spec, 0.0).at[layout["v"][0]].set(0.0)
    val_zero = float(stats.nll(spec, inp, p_zero, truth_j, sig_truth_j))
    grad_zero = np.asarray(jax.grad(lambda p: stats.nll(spec, inp, p, truth_j, sig_truth_j))(p_zero))
    hess_zero = np.asarray(jax.hessian(lambda p: stats.nll(spec, inp, p, truth_j, sig_truth_j))(p_zero))
    assert math.isfinite(val_zero)
    assert np.all(np.isfinite(grad_zero)) and np.all(np.isfinite(hess_zero))

    # Reject unphysical nu < 0 or (nu == 0 with data > 0)
    truth_pos_in_empty = truth_j.at[1, 16].set(1.0)
    assert math.isinf(float(stats.nll(spec, inp, p_zero, truth_pos_in_empty, sig_truth_j)))
    p_neg_beta = p_zero.at[layout["beta"][0] + 1 * n_bins + 0].set(-1000.0)
    assert math.isinf(float(stats.nll(spec, inp, p_neg_beta, truth_j, sig_truth_j)))

    # Null fit converges (Fix 1) while released fit at the coupled non-structural wall fails cleanly (never a pass)
    zs, mu_hat, ok, st = stats.spurious_signal(
        spec, inp, inp, truth_j, truth_j, sig_truth_j, return_fit_status=True, paired=True
    )
    assert bool(st["spurious_null_fit_ok"]) is True
    assert bool(st["spurious_free_fit_ok"]) is False
    assert bool(st["spurious_order_ok"]) is False
    assert bool(ok) is False

    # Strictly positive (nu > 0) Asimov case remains zero (< 1e-12)
    T_pos = T.copy()
    T_pos[tpl.STAT_VV, 1, :] = 10.0
    S2_pos = S2.copy()
    S2_pos[tpl.STAT_VV, 1, :] = 0.04
    inp_pos = stats.prepare_inputs(
        spec, jnp.asarray(T_pos), jnp.asarray(S2_pos), kup, kdn, jnp.asarray(edges), used=jnp.ones(n_bins, dtype=bool)
    )
    truth_pos = stats.asimov_data(spec, inp_pos, 0.0)
    v_pos = float(stats.nll(spec, inp_pos, stats.nominal_params(spec, 0.0), truth_pos, sig_truth_j))
    assert math.isfinite(v_pos) and abs(v_pos) < 1e-12


def test_structurally_unidentifiable_v_fixed_at_nominal_and_converges() -> None:
    """Zero-QCD SR (`n0[r] == 0`) must hold `v[r]` at nominal, flag `fixed_unidentifiable`, and converge cleanly."""
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from vvv_diffopt import stats
    except ImportError as exc:
        pytest.skip(f"ml-jax not available: {exc}")

    edges = np.asarray(tpl.MASS_EDGES, dtype=np.float64)
    n_bins = int(tpl.N_MASS_BINS)
    n_reg = 3  # fail + 2 SRs (SR 2 has zero QCD)
    spec = stats.ModelSpec(n_regions=n_reg, n_bins=n_bins, tfmc_order=1, lnn_names=(), qcd_bounds=True)

    T = np.zeros((5, n_reg, n_bins), dtype=np.float64)
    S2 = np.zeros_like(T)
    T[stats.QCD, 0, :] = 1e5
    S2[stats.QCD, 0, :] = 1e7
    T[tpl.STAT_VV, 1:, :] = 2.0
    S2[tpl.STAT_VV, 1:, :] = 0.04
    T[stats.QCD, 1, :] = 5.0
    S2[stats.QCD, 1, :] = 0.05
    # SR 2 has T[QCD, 2] == 0 everywhere -> n0[1] == 0
    T[stats.SIGNAL, 1:, :] = 0.5
    S2[stats.SIGNAL, 1:, :] = 0.0025

    kup = jnp.ones((0, 5, n_reg, n_bins), dtype=jnp.float64)
    kdn = jnp.ones((0, 5, n_reg, n_bins), dtype=jnp.float64)
    inp = stats.prepare_inputs(
        spec, jnp.asarray(T), jnp.asarray(S2), kup, kdn, jnp.asarray(edges), used=jnp.ones(n_bins, dtype=bool)
    )
    truth = T[1 : stats.QCD].sum(axis=0) + T[stats.QCD]
    truth_j = jnp.asarray(truth, dtype=jnp.float64)
    sig_truth_j = jnp.asarray(np.where(T[stats.QCD] > 0, np.sqrt(np.maximum(S2[stats.QCD], 0.0)), 0.0), dtype=jnp.float64).at[0].set(0.0)

    layout, _ = stats.param_layout(spec)
    nom = stats.nominal_params(spec, 0.0)
    # Seed non-nominal v[1] to verify minimise resets structurally dead v[1] back to nominal (1.0).
    p_seed = nom.at[layout["v"][0] + 1].set(0.0)
    p_hat, _, ok, info = stats.minimise(spec, inp, truth_j, p_seed, fixed_mu=0.0, max_iter=240, return_info=True)
    assert bool(ok) is True
    unid = np.asarray(info["fixed_unidentifiable"], dtype=bool)
    assert bool(unid[layout["v"][0] + 1]) is True
    assert bool(unid[layout["v"][0]]) is False
    assert float(p_hat[layout["v"][0] + 1]) == 1.0

    # Inject qcd_regions_ok=True to test stats.spurious_signal convergence when n0[1] == 0
    inp_qcd_ok = {**inp, "qcd_regions_ok": jnp.asarray(True)}
    zs, _, sp_ok, st = stats.spurious_signal(
        spec, inp_qcd_ok, inp_qcd_ok, truth_j, truth_j, sig_truth_j, return_fit_status=True, paired=True
    )
    assert bool(st["spurious_null_fit_ok"]) is True
    assert bool(st["spurious_free_fit_ok"]) is True
    assert bool(st["fixed_unidentifiable"][layout["v"][0] + 1]) is True
    assert bool(sp_ok) is True
    assert math.isfinite(float(zs))

    # Unaffected fit (both SRs positive QCD) reports zero fixed_unidentifiable params
    T_ok = T.copy()
    T_ok[stats.QCD, 2, :] = 3.0
    S2_ok = S2.copy()
    S2_ok[stats.QCD, 2, :] = 0.03
    inp_all = stats.prepare_inputs(
        spec, jnp.asarray(T_ok), jnp.asarray(S2_ok), kup, kdn, jnp.asarray(edges), used=jnp.ones(n_bins, dtype=bool)
    )
    truth_all = jnp.asarray(T_ok[1 : stats.QCD].sum(axis=0) + T_ok[stats.QCD], dtype=jnp.float64)
    _, _, ok_all, info_all = stats.minimise(spec, inp_all, truth_all, nom, fixed_mu=0.0, max_iter=240, return_info=True)
    assert bool(ok_all) is True
    assert not bool(np.any(np.asarray(info_all["fixed_unidentifiable"], dtype=bool)))


def test_structural_mu_lower_bound_zero_bkg_bin() -> None:
    """When any used bin has zero bkg MC + zero QCD + zero variance + T_sig > 0, enforce structural mu >= 0 cleanly."""
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from vvv_diffopt import stats
    except ImportError as exc:
        pytest.skip(f"ml-jax not available: {exc}")

    edges = np.asarray(tpl.MASS_EDGES, dtype=np.float64)
    n_bins = int(tpl.N_MASS_BINS)
    n_reg = 3  # SR 1 has QCD > 0, SR 2 has n0[1] == 0 and empty bin 16 with T_sig > 0
    spec = stats.ModelSpec(n_regions=n_reg, n_bins=n_bins, tfmc_order=1, lnn_names=(), qcd_bounds=True)

    T = np.zeros((5, n_reg, n_bins), dtype=np.float64)
    S2 = np.zeros_like(T)
    T[stats.QCD, 0, :] = 1e5
    S2[stats.QCD, 0, :] = 1e7
    T[tpl.STAT_VV, 1:, :] = 2.0
    S2[tpl.STAT_VV, 1:, :] = 0.04
    T[stats.QCD, 1, :] = 4.0
    S2[stats.QCD, 1, :] = 0.04
    # SR 2: n0[1] == 0 and bin 16 has zero EWK & zero variance, while T_sig > 0 -> nu[2, 16] == mu * T_sig[2, 16]
    T[tpl.STAT_VV, 2, 16] = 0.0
    S2[tpl.STAT_VV, 2, 16] = 0.0
    T[stats.SIGNAL, 1:, :] = 0.2
    T[stats.SIGNAL, 2, 16] = 0.5
    S2[stats.SIGNAL, 1:, :] = 0.001

    kup = jnp.ones((0, 5, n_reg, n_bins), dtype=jnp.float64)
    kdn = jnp.ones((0, 5, n_reg, n_bins), dtype=jnp.float64)
    inp = stats.prepare_inputs(
        spec, jnp.asarray(T), jnp.asarray(S2), kup, kdn, jnp.asarray(edges), used=jnp.ones(n_bins, dtype=bool)
    )
    inp = {**inp, "qcd_regions_ok": jnp.asarray(True)}
    truth = T[1 : stats.QCD].sum(axis=0) + T[stats.QCD]
    # Drive unconstrained mu < 0 by setting observed SR 2 slightly below EWK (while bin 16 stays 0.0)
    truth[2, :] = np.where(np.arange(n_bins) == 16, 0.0, 1.85)
    truth_j = jnp.asarray(truth, dtype=jnp.float64)
    sig_truth_j = jnp.asarray(np.where(T[stats.QCD] > 0, np.sqrt(np.maximum(S2[stats.QCD], 0.0)), 0.0), dtype=jnp.float64).at[0].set(0.0)

    zs, mu_hat, ok, st = stats.spurious_signal(
        spec, inp, inp, truth_j, truth_j, sig_truth_j, return_fit_status=True, paired=True
    )
    assert float(st["mu_structural_lower_bound"]) == 0.0
    assert float(mu_hat) == 0.0
    assert bool(st["spurious_mu_at_structural_bound"]) is True
    assert bool(st["spurious_mu_at_bound"]) is False
    assert bool(st["spurious_null_fit_ok"]) is True
    assert bool(st["spurious_free_fit_ok"]) is True
    assert bool(st["spurious_order_ok"]) is True
    assert bool(st["spurious_paired_search_ok"]) is True
    assert bool(ok) is True
    assert float(zs) == 0.0

    # Positive-background case has no structural mu bound (-inf) and spurious_mu_at_structural_bound=False
    T_bg = T.copy()
    T_bg[tpl.STAT_VV, 2, 16] = 2.0
    T_bg[stats.QCD, 2, :] = 3.0
    S2_bg = S2.copy()
    S2_bg[tpl.STAT_VV, 2, 16] = 0.04
    S2_bg[stats.QCD, 2, :] = 0.03
    inp_bg = stats.prepare_inputs(
        spec, jnp.asarray(T_bg), jnp.asarray(S2_bg), kup, kdn, jnp.asarray(edges), used=jnp.ones(n_bins, dtype=bool)
    )
    truth_bg = jnp.asarray(T_bg[1 : stats.QCD].sum(axis=0) + T_bg[stats.QCD], dtype=jnp.float64)
    _, _, ok_bg, st_bg = stats.spurious_signal(
        spec, inp_bg, inp_bg, truth_bg, truth_bg, sig_truth_j, return_fit_status=True, paired=True
    )
    assert bool(ok_bg) is True
    assert math.isinf(float(st_bg["mu_structural_lower_bound"])) and float(st_bg["mu_structural_lower_bound"]) < 0
    assert bool(st_bg["spurious_mu_at_structural_bound"]) is False


def test_edge_scan_single_fold_zero_sr_qcd_allowed_while_sum_raises(tmp_path: Path) -> None:
    """Single test fold with zero SR sideband QCD writes fold_templates in run_edge_scan; 5-fold sum with zero SR still raises."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = _write_synthetic_stage34_universe(
        tmp_path / "u", fit_var="m_sd", seed=3707, n_pass_per_sample=5000, n_data_pass_sb=6000
    )
    opt_dirs: list[Path] = []
    for tf in range(5):
        od = tmp_path / f"opt_f{tf}"
        opt_s = dopt.run_diffopt_fold(
            mc_cache_dir=paths["mc_cache"],
            data_prepass_dir=paths["data_prepass"],
            data_scored_dir=paths["data_scored"],
            prod_out=paths["prod_out"],
            out_dir=od,
            fit_var="m_sd",
            split_mode="1ch",
            test_fold=tf,
            k_by_cat={"union": 2},
            enabled_nuisances=["lumi"],
            steps=4,
            eval_every=2,
            allow_dev_pilot=True,
        )
        assert opt_s["stage3_gate"]["stage3_gate_passed"] is True, (tf, opt_s["stage3_gate"])
        opt_dirs.append(od)

    thr_f3 = json.loads((opt_dirs[3] / "opt_summary.json").read_text())["projected_thresholds"]["union"]
    t_hi = float(thr_f3[0])

    # Empty ONLY fold=3 Data events in SR0 (>= t_hi) so single test_fold=3 has n_raw_data_sb[0]==0 while folds 0,1,2,4 keep SR0 > 0.
    d_mf = json.loads((paths["data_scored"] / "data_scored_manifest.json").read_text())
    pq_path = Path(d_mf["output_parquet"])
    tbl = pq.read_table(pq_path)
    cols = {nm: tbl[nm].to_numpy(zero_copy_only=False) for nm in tbl.column_names}
    sig = cols["sig_logit"].astype(np.float64, copy=True)
    m_sr0_f3 = (cols["fold"] == 3) & (sig >= t_hi)
    assert int(np.sum(m_sr0_f3)) > 0
    sig[m_sr0_f3] = -20.0
    cols["sig_logit"] = sig.astype(tbl["sig_logit"].type.to_pandas_dtype(), copy=False)
    if "sig_score" in cols:
        cols["sig_score"] = (1.0 / (1.0 + np.exp(-np.clip(sig, -30.0, 30.0)))).astype(
            tbl["sig_score"].type.to_pandas_dtype(), copy=False
        )
    pq.write_table(
        pa.table({nm: pa.array(cols[nm], type=tbl.schema.field(nm).type) for nm in tbl.column_names}, schema=tbl.schema),
        pq_path,
    )

    scan_dir = tmp_path / "scan"
    scan_s = escan.run_edge_scan(
        mc_cache_dir=paths["mc_cache"],
        data_prepass_dir=paths["data_prepass"],
        data_scored_dir=paths["data_scored"],
        prod_out=paths["prod_out"],
        out_dir=scan_dir,
        fit_var="m_sd",
        split_mode="1ch",
        k_by_cat={"union": 2},
        folds=[0, 1, 2, 3, 4],
        edges=[0.01],
        ref_edge=0.01,
        ref_diffopt_dirs=opt_dirs,
        enabled_nuisances=["lumi"],
        allow_dev_pilot=True,
    )
    f3_tpl = scan_dir / "edge_0p01" / "fold_3" / "test_fold_templates"
    assert (f3_tpl / "fold_templates.json").is_file()
    f3_meta = json.loads((f3_tpl / "fold_templates.json").read_text())
    assert int(f3_meta["categories"]["union"]["floors"]["n_raw_data_sb"][0]) == 0
    assert int(f3_meta["categories"]["union"]["floors"]["n_raw_data_sb"][1]) > 0
    assert len(scan_s.get("edges_summary") or []) == 1
    assert float(scan_s["edges_summary"][0]["Z_combine_s1"]) > 0.0

    # Replicating the zero-SR0 fold across all 5 folds makes the five-fold summed SR 1 zero, which must still raise TfAbcdFitError.
    zero_sum_dirs: list[Path] = []
    for tf in range(5):
        zd = tmp_path / f"zero_sum_f{tf}"
        shutil.copytree(f3_tpl, zd)
        zm = json.loads((zd / "fold_templates.json").read_text())
        zm["folds"] = [tf]
        (zd / "fold_templates.json").write_text(json.dumps(zm, indent=2))
        zero_sum_dirs.append(zd)
    with pytest.raises(tpl.TfAbcdFitError, match=r"SR 1 has non-positive sideband QCD yield"):
        tpl.load_and_sum_fold_templates(zero_sum_dirs, allow_dev_pilot=True)


def test_qcd_nc_ok_false_finite_grad_and_ok_true_parity() -> None:
    """G3R-01 regression: finite grad when qcd_nc ok_x=False or diff2<=0 / s2=0, exact parity when ok_x=True."""
    if not HAS_JAX:
        pytest.skip("requires ml_jax environment")

    import importlib.util

    snap_path = DATA_DIR.parent / "stage34_snapshot_20261218-0437" / "stage34" / "v26_diffopt_fit.py"
    if not snap_path.is_file():
        raise _SkipTest(f"snapshot reference missing: {snap_path}")
    spec = importlib.util.spec_from_file_location("snap0437_v26_diffopt_fit", snap_path)
    assert spec is not None and spec.loader is not None
    snap_dopt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snap_dopt)

    j_bins = tpl.N_MASS_BINS
    sb_idx = np.flatnonzero(tpl.SIDEBAND_MASK)
    win_idx = np.flatnonzero(tpl.IN_WINDOW_MASK)
    s_center = np.array([-0.85, -0.80, -0.25, 0.10, 0.25, 0.65, 0.75, 0.85, 0.95, 1.05, 1.20, 1.40], dtype=np.float64)
    g_cnt = len(s_center)

    def _make_gc(T_qcd: np.ndarray, S2_qcd: np.ndarray, T_fail_qcd: np.ndarray, S2_fail_qcd: np.ndarray) -> dict[str, np.ndarray]:
        T = np.zeros((2, g_cnt, 5, j_bins), dtype=np.float64)
        S2 = np.zeros((2, g_cnt, 5, j_bins), dtype=np.float64)
        T[:, :, tpl.STAT_SIGNAL, win_idx[0]] = 0.05
        S2[:, :, tpl.STAT_SIGNAL, win_idx[0]] = 1e-4
        T[:, :, tpl.STAT_VV, :] = 1.0
        S2[:, :, tpl.STAT_VV, :] = 0.05
        T[:, :, tpl.STAT_QCD, :] = T_qcd[None, :, :]
        S2[:, :, tpl.STAT_QCD, :] = S2_qcd[None, :, :]
        T_fail = np.zeros((2, 5, j_bins), dtype=np.float64)
        S2_fail = np.zeros((2, 5, j_bins), dtype=np.float64)
        T_fail[:, tpl.STAT_VV, :] = 2.0
        S2_fail[:, tpl.STAT_VV, :] = 0.1
        T_fail[:, tpl.STAT_QCD, :] = T_fail_qcd[None, :]
        S2_fail[:, tpl.STAT_QCD, :] = S2_fail_qcd[None, :]
        T_tr_f = np.repeat(np.maximum(T_qcd, 0.5)[None, :, :], 4, axis=0)
        F_tr_f = np.repeat(np.maximum(T_fail_qcd, 10.0)[None, :], 4, axis=0)
        return {
            "s_center": s_center,
            "T": T,
            "S2": S2,
            "T_qcd_tr_folds": T_tr_f,
            "F_qcd_tr_folds": F_tr_f,
            "T_fail_0": T_fail[0],
            "S2_fail_0": S2_fail[0],
            "T_fail_1": T_fail[1],
            "S2_fail_1": S2_fail[1],
            "data_fail_near_T_0": np.maximum(T_fail_qcd, 10.0) * 1.1,
            "data_fail_near_S2_0": np.maximum(S2_fail_qcd, 10.0) * 1.1,
            "data_fail_near_T_1": np.maximum(T_fail_qcd, 10.0) * 1.1,
            "data_fail_near_S2_1": np.maximum(S2_fail_qcd, 10.0) * 1.1,
            "data_T_sb": np.ones((2, g_cnt, j_bins), dtype=np.float64) * 20.0,
            "data_S2_sb": np.ones((2, g_cnt, j_bins), dtype=np.float64) * 4.0,
            "VV_T": np.ones((2, g_cnt, j_bins), dtype=np.float64),
            "VV_S2": np.ones((2, g_cnt, j_bins), dtype=np.float64) * 0.1,
            "n_raw_qcd_pk_grid": np.ones((2, g_cnt), dtype=np.float64) * 5.0,
            "n_raw_data_sb_grid": np.ones((2, g_cnt), dtype=np.float64) * 5.0,
        }

    xsec_j = jnp.ones(5, dtype=jnp.float64)
    pstat = (0, 1, 2, 3, 4)

    def _eval_mod(mod: object, gc: dict[str, np.ndarray], t_vec: jax.Array, tfmc_order: int = 1):
        def _obj(tv: jax.Array):
            _, inp_data, inp_mc, aux = mod._cat_inputs_from_thresholds(
                gc, 0, tv, 0.35, False,
                sample_proc_stat=pstat, sample_xsec=xsec_j,
                enabled_nuisances=("qcd_nc",), req_jet_vars=(),
                need_pu=False, need_theory=False, tfmc_order=tfmc_order,
                cat_name="union", qcd_nc_tf_fit_mode=tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
            )
            val = jnp.sum(aux["qcd_nc_delta"]) + jnp.sum(inp_mc["n0"])
            return val, (aux["qcd_nc_delta"], aux["qcd_nc_ok"], inp_data["nuisance_inputs_ok"])
        (val, extra), grad = jax.value_and_grad(_obj, has_aux=True)(t_vec)
        return val, extra, grad

    t_init = jnp.array([0.5, 0.0], dtype=jnp.float64)

    # (i-a) Tail-induced GN divergence: hard pass bin sb_idx[-1] is zero while g=0 puts ~1e-18 sigmoid tail there.
    T_div = np.zeros((g_cnt, j_bins), dtype=np.float64)
    T_div[5:, sb_idx[:-1]] = 4.0
    T_div[5:, win_idx] = 4.0
    T_div[0, sb_idx[-1]] = 1.0
    S2_div = np.where(T_div > 0.0, T_div ** 2, 0.0)
    Tf_div = np.full(j_bins, 1e8, dtype=np.float64)
    Sf2_div = np.full(j_bins, 1e12, dtype=np.float64)
    gc_div = _make_gc(T_div, S2_div, Tf_div, Sf2_div)
    v_l, (d_l, ok_l, _), g_l = _eval_mod(dopt, gc_div, t_init, tfmc_order=1)
    _, (d_s, ok_s, _), g_s = _eval_mod(snap_dopt, gc_div, t_init, tfmc_order=1)
    assert bool(ok_l) is False and bool(ok_s) is False
    assert np.all(np.isfinite(np.asarray(g_l))), f"live grad non-finite on diverged fit_tfmc: {g_l}"
    assert np.any(np.isnan(np.asarray(g_s))), "expected unmodified snapshot grad to be NaN on diverged fit_tfmc"
    assert np.max(np.abs(np.asarray(d_l) - np.asarray(d_s))) < 1e-12

    # (i-b) Insufficient support in fit_tfmc (<= order + 1 populated sideband bins).
    T_ins = np.zeros((g_cnt, j_bins), dtype=np.float64)
    T_ins[5:, sb_idx[:2]] = 5.0
    T_ins[5:, win_idx] = 5.0
    S2_ins = T_ins * 0.5
    gc_ins = _make_gc(T_ins, S2_ins, np.full(j_bins, 50.0), np.full(j_bins, 25.0))
    _, (d_l2, ok_l2, _), g_l2 = _eval_mod(dopt, gc_ins, t_init, tfmc_order=1)
    _, (d_s2, ok_s2, _), _ = _eval_mod(snap_dopt, gc_ins, t_init, tfmc_order=1)
    assert bool(ok_l2) is False and bool(ok_s2) is False
    assert np.all(np.isfinite(np.asarray(g_l2))), f"live grad non-finite on supported=False: {g_l2}"
    assert np.max(np.abs(np.asarray(d_l2) - np.asarray(d_s2))) < 1e-12

    # (i-c) diff2 <= 0 boundary derivative in qcd_nc_excess_exact_and_smooth (both diff2 == 0 and diff2 < 0).
    def _excess_sum(r_vec: jax.Array, s_vec: jax.Array) -> jax.Array:
        de, ds = dopt.qcd_nc_excess_exact_and_smooth(r_vec, s_vec)
        return jnp.sum(de) + jnp.sum(ds)

    ge_r, ge_s = jax.grad(_excess_sum, argnums=(0, 1))(
        jnp.array([0.2, 0.1], dtype=jnp.float64),
        jnp.array([0.2, 0.3], dtype=jnp.float64),
    )
    assert np.all(np.isfinite(np.asarray(ge_r))) and np.all(np.isfinite(np.asarray(ge_s)))

    # (ii) Well-populated ok_x=True: exact primal and gradient parity against unmodified snapshot.
    T_ok = np.zeros((g_cnt, j_bins), dtype=np.float64)
    T_ok[:, sb_idx] = 4.0 + 0.3 * np.arange(len(sb_idx))[None, :]
    T_ok[5:, sb_idx] *= 2.0
    T_ok[:, win_idx] = 6.0
    T_ok[7:, win_idx] *= 1.8
    S2_ok = T_ok * 0.4
    gc_ok = _make_gc(T_ok, S2_ok, np.full(j_bins, 80.0), np.full(j_bins, 30.0))
    vo_l, (do_l, oko_l, noko_l), go_l = _eval_mod(dopt, gc_ok, t_init, tfmc_order=1)
    vo_s, (do_s, oko_s, noko_s), go_s = _eval_mod(snap_dopt, gc_ok, t_init, tfmc_order=1)
    assert bool(oko_l) is True and bool(oko_s) is True and bool(noko_l) is True and bool(noko_s) is True
    assert abs(float(vo_l) - float(vo_s)) < 1e-12
    assert np.max(np.abs(np.asarray(do_l) - np.asarray(do_s))) < 1e-12
    assert np.max(np.abs(np.asarray(go_l) - np.asarray(go_s))) < 1e-12


def _run_all_standalone() -> None:
    tests = [
        test_bug1_variance_exposure_invariance,
        test_bug2_vv_smoothing_before_ftest,
        test_all_orders_ftest_catches_odd_even_jumps,
        test_hard_support_constraint_and_checkpoint_rejection,
        test_qcd_nc_excess_sizing_and_smooth_gradient,
        test_mmap_guard_and_cache_reuse,
        test_va_closure_o1_mmap_scaling_and_exact_parity,
        test_qcd_nc_diffopt_ste_and_combine_parity,
        test_fixed_threshold_closure_single_path_parity,
        test_oof_mc_baseline_residual_tf_truth_shape_closure,
        test_oof_residual_tf_production_diffopt_and_combine_parity,
        test_both_sides_sb_one_sided_sr_rejected_and_projected,
        test_both_sides_sb_two_sided_sr_passes_unchanged,
        test_fold_matched_data_mc_splits_under_fold_logit_shift,
        test_g3_01_edge_scan_fold_matched_to_diffopt,
        test_g3_02_edge_scan_va_rbase_no_infold_leakage,
        test_g3_03_edge_scan_support_consistency_and_mismatch_raise,
        test_g3_04_direct_cat_inputs_sp_val_uses_split_fail,
        test_g3_05_init_ftest_clamps_negative_per_sr_ewk_residual,
        test_g3_06_permute_bundle_srs_permutes_data_counts,
        test_nonpositive_inclusive_sample_emits_raw_sums_and_exact_merged_kappa,
        test_spurious_signal_null_fit_converges_at_zero_qcd_zero_data_boundary,
        test_structurally_unidentifiable_v_fixed_at_nominal_and_converges,
        test_structural_mu_lower_bound_zero_bkg_bin,
        test_edge_scan_single_fold_zero_sr_qcd_allowed_while_sum_raises,
        test_qcd_nc_ok_false_finite_grad_and_ok_true_parity,
    ]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for fn in tests:
            sub = root / fn.__name__
            sub.mkdir(parents=True, exist_ok=True)
            print(f"=== Running {fn.__name__} ===", flush=True)
            try:
                if fn.__code__.co_argcount == 1:
                    fn(sub)
                else:
                    fn()
                print(f"PASSED {fn.__name__}", flush=True)
            except _SkipTest as exc:
                print(f"SKIPPED {fn.__name__}: {exc}", flush=True)
    print("ALL PART-2C STANDALONE TESTS DONE", flush=True)


if __name__ == "__main__":
    _run_all_standalone()
