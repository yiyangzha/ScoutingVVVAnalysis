"""Unit tests for the fixed Stage-2 OFAT training framework (vvv_py & ml_jax)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from locations import DATA_DIR


def _make_synthetic_dataset(
    npz_path: Path,
    *,
    n_events: int = 1200,
    n_tab: int = 160,
    tok8_dim: int = 29,
    seed: int = 2026,
    include_all_classes: bool = True,
    with_inv_keep_prob: bool = True,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    fold = np.arange(n_events, dtype=np.int8) % 5
    ch_id = np.array([i % 5 for i in range(n_events)], dtype=np.int8)
    is_mc = np.where((np.arange(n_events) % 6) == 5, 0, 1).astype(np.int8)

    if include_all_classes:
        proc_id = np.zeros(n_events, dtype=np.int8)
        mc_idx = np.flatnonzero(is_mc == 1)
        cls_cycle = np.array([0, 0, 1, 1, 2, 3, 4, 5, 5, 5], dtype=np.int8)
        proc_id[mc_idx] = cls_cycle[np.arange(len(mc_idx)) % len(cls_cycle)]
        proc_id[is_mc == 0] = 6
    else:
        proc_id = np.where(is_mc == 0, 6, np.where((np.arange(n_events) % 3) == 0, 0, 5)).astype(np.int8)

    is_sig = ((is_mc == 1) & np.isin(proc_id, [0, 1])).astype(np.int8)
    is_qcd = ((is_mc == 1) & (proc_id == 5)).astype(np.int8)
    gen_mult = np.full(n_events, -1, dtype=np.int8)
    sig_pos = np.flatnonzero(is_sig == 1)
    gen_mult[sig_pos] = np.array([0, 0, 1, 2, 3], dtype=np.int8)[np.arange(len(sig_pos)) % 5]

    fit_vsc = rng.uniform(0.02, 0.80, n_events).astype(np.float32)
    fit_msd = rng.uniform(25.0, 240.0, n_events).astype(np.float32)
    fit_mreg = rng.uniform(25.0, 240.0, n_events).astype(np.float32)
    da_m = is_mc == 0
    fit_vsc[da_m] = rng.uniform(0.005, 0.09, int(np.sum(da_m))).astype(np.float32)

    sig_shift = np.where(is_sig == 1, 1.3, -0.5).astype(np.float32)
    X_tab = rng.normal(0.0, 1.0, (n_events, n_tab)).astype(np.float32)
    X_tab[:, 0] = np.abs(X_tab[:, 0]) * 50.0 + 300.0 + 80.0 * sig_shift
    X_tab[:, 1] += sig_shift
    X_tab[:, 2] += 0.8 * sig_shift
    X_tab[0::7, 10] = np.nan

    fnames = [f"feat_{i}" for i in range(n_tab)]
    fnames[0] = "ak8_0_pt"
    fnames[7] = "met_pt"
    feature_names = np.array(fnames)

    tok8 = rng.normal(0.0, 0.4, (n_events, 4, tok8_dim)).astype(np.float32)
    tok8[:, :, 0] = rng.uniform(5.2, 6.2, (n_events, 4)).astype(np.float32)
    tok8[:, :, 6] = 0.0  # switched = 0 so is_fit8 <= m8_filt holds
    tok8[:, 0, 5] += 0.6 * sig_shift
    m8 = np.array([[1, 1, 1, 0]] * n_events, dtype=np.float32)
    is_fit8 = np.array([[0, 1, 0, 0]] * n_events, dtype=np.float32)
    tok4 = rng.normal(0.0, 0.4, (n_events, 10, 9)).astype(np.float32)
    tok4[:, :, 0] = rng.uniform(3.5, 4.8, (n_events, 10)).astype(np.float32)
    tok4[:, :, 4] = 1.0
    tok4[:, :, 5] = 0.8
    tok4[:, :, 6] = 0.1
    m4 = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]] * n_events, dtype=np.float32)
    ctx = rng.normal(0.0, 0.8, (n_events, 12)).astype(np.float32)
    ctx[:, 4] = rng.uniform(3.0, 5.5, n_events).astype(np.float32)
    ctx[:, 0] += 0.4 * sig_shift
    met_pt = np.expm1(ctx[:, 4]).astype(np.float32)
    met_phi = rng.uniform(-np.pi, np.pi, n_events).astype(np.float32)

    w_base = rng.uniform(0.5, 1.5, n_events).astype(np.float64)
    w_base[is_mc == 0] = 1.0
    mc_neg = np.flatnonzero(is_mc == 1)[::45]
    w_base[mc_neg] *= -1.0
    inv_keep_prob = np.where(is_qcd == 1, 2.0, 1.2).astype(np.float64)
    w = w_base * inv_keep_prob

    d = {
        "X_tab": X_tab,
        "feature_names": feature_names,
        "tok8": tok8,
        "m8": m8,
        "is_fit8": is_fit8,
        "tok4": tok4,
        "m4": m4,
        "ctx": ctx,
        "met_pt": met_pt,
        "met_phi": met_phi,
        "fit_msd": fit_msd,
        "fit_mreg": fit_mreg,
        "fit_vsc": fit_vsc,
        "ch_id": ch_id,
        "fold": fold,
        "w": w,
        "w_base": w_base,
        "is_mc": is_mc,
        "is_sig": is_sig,
        "is_qcd": is_qcd,
        "proc_id": proc_id,
        "gen_mult_bucket": gen_mult,
    }
    if with_inv_keep_prob:
        d["inv_keep_prob"] = inv_keep_prob
    np.savez(npz_path, **d)
    return d


def test_weight_normalization() -> None:
    from stage2_common import normalize_training_weights

    y_bin = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    w = np.array([2.0, 1.0, -0.5, 10.0, 20.0, -5.0], dtype=np.float64)
    gm = np.array([0, 2, 0, -1, -1, -1], dtype=np.int8)

    wn_drop, st_drop = normalize_training_weights(
        y_bin, w, target_mode="binary", gen_mult=gm, gen0lep_downweight=0.25, neg_weight_mode="drop"
    )
    assert st_drop["n_neg"] == 2 and st_drop["n_eff"] == 4
    assert wn_drop[2] == 0.0 and wn_drop[5] == 0.0
    assert np.isclose(wn_drop[1] / wn_drop[0], 0.125, rtol=1e-12)
    assert np.isclose(np.sum(wn_drop[y_bin == 1]), 2.0, rtol=1e-12)
    assert np.isclose(np.sum(wn_drop[y_bin == 0]), 2.0, rtol=1e-12)
    assert np.isclose(np.mean(wn_drop[wn_drop > 0]), 1.0, rtol=1e-12)

    wn_abs, st_abs = normalize_training_weights(y_bin, w, target_mode="binary", neg_weight_mode="abs")
    assert st_abs["n_eff"] == 6
    assert wn_abs[2] > 0.0 and wn_abs[5] > 0.0
    assert np.isclose(np.sum(wn_abs[y_bin == 1]), 3.0, rtol=1e-12)
    assert np.isclose(np.sum(wn_abs[y_bin == 0]), 3.0, rtol=1e-12)

    # Multi-class cls8: sig_cols=(0,1,2,3), bkg_cols=(4,5,6,7)
    y8 = np.array([0, 0, 3, 7, 7, 7], dtype=np.int64)
    w8 = np.array([1.0, 2.0, 3.0, 100.0, 200.0, 300.0], dtype=np.float64)
    wn8, st8 = normalize_training_weights(y8, w8, target_mode="cls8", neg_weight_mode="drop")
    assert st8["present_sig_classes"] == [0, 3]
    assert st8["present_bkg_classes"] == [7]
    assert np.isclose(np.sum(wn8[y8 == 0]), 1.5, rtol=1e-12)
    assert np.isclose(np.sum(wn8[y8 == 3]), 1.5, rtol=1e-12)
    assert np.isclose(np.sum(wn8[y8 == 7]), 3.0, rtol=1e-12)
    print("[PASS] test_weight_normalization")


def test_multiclass_score_mapping_and_prior_correction() -> None:
    from stage2_common import compute_prior_log_offsets, logits_to_signal_logit_and_score

    # cls8: classes (0,1,2,3) signal (3 = Sig_lep_leak), (4,5,6,7) background
    lg8 = np.array(
        [
            [5.0, 0.0, 0.0, 0.0, -5.0, -5.0, -5.0, -5.0],   # pure hadronic signal
            [-5.0, -5.0, -5.0, 5.0, -5.0, -5.0, -5.0, -5.0],  # pure Sig_lep_leak -> SIGNAL-like!
            [-5.0, -5.0, -5.0, -5.0, 5.0, -5.0, -5.0, -5.0],  # pure Top -> background-like
            [20.0, 0.0, 0.0, 0.0, -10.0, -10.0, -10.0, -10.0],
            [25.0, 0.0, 0.0, 0.0, -10.0, -10.0, -10.0, -10.0],
        ],
        dtype=np.float64,
    )
    sl8, sc8, pr8 = logits_to_signal_logit_and_score(lg8, "cls8")
    assert sl8[0] > 5.0 and sc8[0] > 0.99
    assert sl8[1] > 5.0 and sc8[1] > 0.99  # Sig_lep_leak increases signal score!
    assert sl8[2] < -5.0 and sc8[2] < 0.01
    assert sl8[4] > sl8[3] + 4.9  # zero 1e-6 plateau
    assert np.allclose(np.sum(pr8, axis=1), 1.0, atol=1e-5)

    # Prior correction: binary & multiclass Bayes posterior recovery
    y_bin = np.array([1, 0, 0, 0], dtype=np.int64)
    wp_bin = np.array([2.0, 100.0, 100.0, 200.0], dtype=np.float64)
    wt_bin = np.array([2.0, 0.5, 0.5, 1.0], dtype=np.float64)
    pi_b = compute_prior_log_offsets(y_bin, wp_bin, wt_bin, target_mode="binary", loss_mode="bce")
    expected_b = math.log(2.0 / 400.0) - math.log(2.0 / 2.0)
    assert np.isclose(pi_b["offsets"][0], expected_b, atol=1e-12)
    assert pi_b["summary"]["exact_for_loss"] is True
    sl_b, _, _ = logits_to_signal_logit_and_score(np.array([0.0, 1.5]), "binary", prior_log_offsets=pi_b["offsets"])
    assert np.allclose(sl_b, np.array([expected_b, 1.5 + expected_b]), atol=1e-12)

    # Multiclass cls6 prior correction with equal training weights recovers true posterior log-odds
    y6 = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    wp6 = np.array([1.0, 3.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    wt6 = np.ones(6, dtype=np.float64)  # equal training priors
    pi6 = compute_prior_log_offsets(y6, wp6, wt6, target_mode="cls6", loss_mode="tail_fp")
    assert pi6["summary"]["exact_for_loss"] is False
    sl6_cal, _, pr6_cal = logits_to_signal_logit_and_score(np.zeros((1, 6)), "cls6", prior_log_offsets=pi6["offsets"])
    assert np.isclose(sl6_cal[0], math.log((1.0 + 3.0) / (10.0 + 20.0 + 30.0 + 40.0)), atol=1e-12)
    assert np.allclose(pr6_cal[0], wp6 / np.sum(wp6), atol=1e-6)
    print("[PASS] test_multiclass_score_mapping_and_prior_correction")


def test_gbdt_and_blend_fold_leakage_and_xgb_bce_trees() -> None:
    import xgboost as xgb
    from stage2_blend_backend import _weighted_rank_cdf_apply, run_blend_fold
    from stage2_common import get_arm_spec, load_stage2_config
    from stage2_gbdt_backend import run_gbdt_fold

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_base = tmp / "base.npz"
        npz_pert = tmp / "pert.npz"
        n_events = 4500
        d = _make_synthetic_dataset(npz_base, n_events=n_events, seed=77)

        dp = {k: v.copy() for k, v in d.items()}
        f0_m = dp["fold"] == 0
        f0_mc = f0_m & (dp["is_mc"] == 1)
        was_sig = dp["is_sig"][f0_mc] == 1
        dp["proc_id"][f0_mc] = np.where(was_sig, 5, 0).astype(np.int8)
        dp["is_sig"][f0_mc] = np.where(was_sig, 0, 1).astype(np.int8)
        dp["is_qcd"][f0_mc] = np.where(was_sig, 1, 0).astype(np.int8)
        dp["gen_mult_bucket"][f0_mc] = np.where(was_sig, -1, 2).astype(np.int8)
        dp["w"][f0_m] *= 3.7
        np.savez(npz_pert, **dp)

        for arm_name in ("b_unified_xgb_tailfp", "b_unified_xgb_tailfp_cls6", "b_unified_xgb_tailfp_cls8", "a_lgb_tailfp", "a_catboost_tailfp", "a_xgb_bce"):
            spec = get_arm_spec(cfg, arm_name)
            spec["hpo"]["eval_period"] = 10
            spec["hpo"]["warmup_rounds"] = 10
            spec["hpo"]["patience_rounds"] = 20
            s_base = run_gbdt_fold(
                spec, npz_path=npz_base, out_root=tmp / "run_base", test_fold=0,
                threads=2, hpo_trials=2, max_rounds_override=80, allow_cap_hit=True, smoke=True,
            )
            s_pert = run_gbdt_fold(
                spec, npz_path=npz_pert, out_root=tmp / "run_pert", test_fold=0,
                threads=2, hpo_trials=2, max_rounds_override=80, allow_cap_hit=True, smoke=True,
            )
            for sub_name in s_base["subsets"]:
                assert "prior_correction" in s_base["subsets"][sub_name]
                assert s_base["subsets"][sub_name]["chosen_trial"] == s_pert["subsets"][sub_name]["chosen_trial"]
                assert s_base["subsets"][sub_name]["best_iter"] == s_pert["subsets"][sub_name]["best_iter"]
                if arm_name == "a_xgb_bce":
                    bst = xgb.Booster()
                    bst.load_model(s_base["subsets"][sub_name]["model_path"])
                    assert bst.num_boosted_rounds() == s_base["subsets"][sub_name]["best_iter"] + 1, (
                        f"a_xgb_bce saved {bst.num_boosted_rounds()} trees vs best_iter+1={s_base['subsets'][sub_name]['best_iter'] + 1}"
                    )
            with np.load(tmp / "run_base" / arm_name / "fold0" / "preds.npz") as pb, np.load(
                tmp / "run_pert" / arm_name / "fold0" / "preds.npz"
            ) as pp:
                assert np.array_equal(pb["va_logit"], pp["va_logit"]), f"{arm_name} va_logit changed!"
                assert np.array_equal(pb["te_logit"], pp["te_logit"]), f"{arm_name} te_logit changed!"

        # No-overwrite attempt directory test: re-running same arm+fold must go to fold0_attempt2
        spec_retry = get_arm_spec(cfg, "a_xgb_bce")
        spec_retry["hpo"]["eval_period"] = 10
        spec_retry["hpo"]["warmup_rounds"] = 10
        spec_retry["hpo"]["patience_rounds"] = 20
        s_retry = run_gbdt_fold(
            spec_retry, npz_path=npz_base, out_root=tmp / "run_base", test_fold=0,
            threads=2, hpo_trials=1, max_rounds_override=80, allow_cap_hit=True, smoke=True,
        )
        assert s_retry["attempt_dir"] == "fold0_attempt2"
        assert (tmp / "run_base" / "a_xgb_bce" / "fold0" / "preds.npz").is_file()
        assert (tmp / "run_base" / "a_xgb_bce" / "fold0_attempt2" / "preds.npz").is_file()

        # Blend fold isolation & weighted rank CDF without 1e-6 tie clipping
        spec_ax = get_arm_spec(cfg, "a_ref_xgb_tailfp")
        spec_ax["hpo"]["eval_period"] = 10
        spec_ax["hpo"]["warmup_rounds"] = 10
        spec_ax["hpo"]["patience_rounds"] = 20
        run_gbdt_fold(spec_ax, npz_path=npz_base, out_root=tmp / "run_base", test_fold=0, threads=2, hpo_trials=2, max_rounds_override=80, allow_cap_hit=True, smoke=True)
        run_gbdt_fold(spec_ax, npz_path=npz_pert, out_root=tmp / "run_pert", test_fold=0, threads=2, hpo_trials=2, max_rounds_override=80, allow_cap_hit=True, smoke=True)
        blend_spec = {
            "arm": "test_blend",
            "family": "blend",
            "split": "per_ch",
            "n_folds": 5,
            "gbdt_arm": "a_ref_xgb_tailfp",
            "nn_arm": "a_lgb_tailfp",
            "blend_modes": ["logit", "rank"],
            "blend_alphas": [0.0, 0.25, 0.5, 0.75, 1.0],
        }
        sb_base = run_blend_fold(blend_spec, npz_path=npz_base, out_root=tmp / "run_base", test_fold=0, allow_nonconverged=True)
        sb_pert = run_blend_fold(blend_spec, npz_path=npz_pert, out_root=tmp / "run_pert", test_fold=0, allow_nonconverged=True)
        assert sb_base["prior_calibrated"] is True
        assert sb_base["cross_channel_calibration_ok"] is True
        assert sb_base["rank_disabled_reason"] == "multi_subset_split_requires_calibrated_logit_scale"
        for cname in sb_base["subsets"]:
            assert sb_base["subsets"][cname]["chosen_mode"] == "logit"
            assert sb_base["subsets"][cname]["logit_stats_va"]["prior_shift_va"] == 0.0
            assert sb_base["subsets"][cname]["chosen_mode"] == sb_pert["subsets"][cname]["chosen_mode"]
            assert sb_base["subsets"][cname]["chosen_alpha"] == sb_pert["subsets"][cname]["chosen_alpha"]
        with np.load(tmp / "run_base" / "test_blend" / "fold0" / "preds.npz") as pbb, np.load(
            tmp / "run_pert" / "test_blend" / "fold0" / "preds.npz"
        ) as pbp:
            assert np.array_equal(pbb["va_logit"], pbp["va_logit"])
            assert np.array_equal(pbb["te_logit"], pbp["te_logit"])

        # Weighted mid-rank CDF check: 2M rows -> top 2 tail values (> 1 - 1e-6) remain strictly separated (no 1e-6 tie!)
        ref_big = np.linspace(0.0, 1.0, 2_000_000, dtype=np.float64)
        rw_big = np.ones(2_000_000, dtype=np.float64)
        cdf_top = _weighted_rank_cdf_apply(ref_big, rw_big, ref_big[-3:])
        assert cdf_top[2] > cdf_top[1] > cdf_top[0]
        assert cdf_top[2] > cdf_top[1] > 1.0 - 1e-6
    print("[PASS] test_gbdt_and_blend_fold_leakage_and_xgb_bce_trees")


def test_iteration_cap_guard_and_trial_exclusion() -> None:
    from stage2_common import get_arm_spec, load_stage2_config
    from stage2_gbdt_backend import run_gbdt_fold

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")
    spec = get_arm_spec(cfg, "b_unified_xgb_tailfp")
    spec["hpo"]["eval_period"] = 2
    spec["hpo"]["warmup_rounds"] = 10
    spec["hpo"]["patience_rounds"] = 6

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "cap.npz"
        _make_synthetic_dataset(npz_p, n_events=600, seed=19)

        # Case 1: ALL trials hit cap (max_rounds <= warmup_rounds) -> fails loudly and does NOT write preds.npz
        raised = False
        try:
            run_gbdt_fold(
                spec, npz_path=npz_p, out_root=tmp / "out_fail", test_fold=0,
                threads=2, hpo_trials=1, max_rounds_override=8, auto_raise_cap=False, allow_cap_hit=False,
            )
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError when all trials hit cap with allow_cap_hit=False"
        assert (tmp / "out_fail" / "b_unified_xgb_tailfp" / "fold0" / "summary.json").is_file()
        assert not (tmp / "out_fail" / "b_unified_xgb_tailfp" / "fold0" / "preds.npz").is_file()

        # Case 2: Smoke allow_cap_hit=True records converged=False
        s_ok = run_gbdt_fold(
            spec, npz_path=npz_p, out_root=tmp / "out_allow", test_fold=0,
            threads=2, hpo_trials=1, max_rounds_override=8, auto_raise_cap=False, allow_cap_hit=True, smoke=True,
        )
        assert s_ok["converged"] is False

        # Case 3: Trial 0 hits cap (stump lr=0.10 crosses X0->X1 after tree 20) while Trial 1 converges (depth=6, lr=0.80)
        npz_mix = tmp / "cap_mix.npz"
        d_mix = _make_synthetic_dataset(npz_mix, n_events=3000, seed=29)
        d_mix["X_tab"] = np.zeros_like(d_mix["X_tab"], dtype=np.float32)
        is_sig_m = d_mix["is_sig"] == 1
        bkg_idx_m = np.flatnonzero((d_mix["is_mc"] == 1) & (~is_sig_m))
        hard_bkg = np.zeros(len(d_mix["w"]), dtype=bool)
        hard_bkg[bkg_idx_m[::20]] = True
        d_mix["X_tab"][:, 0] = np.where(is_sig_m | hard_bkg, 1.0, 0.0).astype(np.float32)
        d_mix["X_tab"][:, 1] = np.where(hard_bkg, -1.0, 0.0).astype(np.float32)
        d_mix["w"][d_mix["is_mc"] == 1] = 1.0
        np.savez(npz_mix, **d_mix)
        spec_mix = get_arm_spec(cfg, "b_unified_xgb_tailfp")
        spec_mix["hpo"]["eval_period"] = 5
        spec_mix["hpo"]["warmup_rounds"] = 10
        spec_mix["hpo"]["patience_rounds"] = 20
        spec_mix["hpo"]["trials"] = [
            {"max_depth": 1, "learning_rate": 0.045, "min_child_weight": 1.0, "reg_lambda": 1.0, "colsample_bytree": 1.0, "subsample": 1.0, "tail_alpha": 6.0},
            {"max_depth": 6, "learning_rate": 0.80, "min_child_weight": 1.0, "reg_lambda": 0.5, "colsample_bytree": 1.0, "subsample": 1.0, "tail_alpha": 6.0},
        ]
        s_mix = run_gbdt_fold(
            spec_mix, npz_path=npz_mix, out_root=tmp / "out_mix", test_fold=0,
            threads=2, max_rounds_override=35, auto_raise_cap=False, allow_cap_hit=False,
        )
        assert s_mix["converged"] is True
        sub_m = s_mix["subsets"]["union"]
        assert sub_m["hpo_trials"][0]["converged"] is False
        assert sub_m["hpo_trials"][1]["converged"] is True
        assert sub_m["chosen_trial"] == 1
    print("[PASS] test_iteration_cap_guard_and_trial_exclusion")


def test_aggregation_coverage_floors_attempts_and_phase2() -> None:
    from metrics_and_sr_v26 import eval_channel_or_union
    from stage2_aggregate import evaluate_arm, main as agg_main, merge_fold_oof

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "agg.npz"
        d = _make_synthetic_dataset(npz_p, n_events=500, seed=31, include_all_classes=False)
        arm_dir = tmp / "arm_test"
        ch_id = d["ch_id"]
        fold = d["fold"]
        in_pool = (ch_id >= 0) & (ch_id <= 4)

        for f in range(5):
            fdir = arm_dir / f"fold{f}"
            fdir.mkdir(parents=True)
            te_idx = np.flatnonzero(in_pool & (fold == f))
            lg = np.linspace(-2.0, 2.0, len(te_idx), dtype=np.float64)
            sc = (1.0 / (1.0 + np.exp(-lg))).astype(np.float32)
            np.savez(fdir / "preds.npz", te_idx=te_idx, te_logit=lg, te_score=sc)
            (fdir / "summary.json").write_text(json.dumps({"arm": "arm_test", "test_fold": f, "converged": True, "subsets": {"union": {"converged": True, "prior_correction": {"offsets_list": [0.0]}}}}))

        # Latest attempt resolution: write fold0_attempt2 and ensure merge_fold_oof picks it
        f0_a2 = arm_dir / "fold0_attempt2"
        f0_a2.mkdir(parents=True)
        te0 = np.flatnonzero(in_pool & (fold == 0))
        lg0_a2 = np.linspace(-2.5, 2.5, len(te0), dtype=np.float64)
        np.savez(f0_a2 / "preds.npz", te_idx=te0, te_logit=lg0_a2, te_score=(1.0 / (1.0 + np.exp(-lg0_a2))).astype(np.float32))
        (f0_a2 / "summary.json").write_text(json.dumps({"arm": "arm_test", "test_fold": 0, "converged": True, "subsets": {"union": {"converged": True, "prior_correction": {"offsets_list": [0.0]}}}}))

        rep = evaluate_arm("arm_test", arm_dir, d, n_srs_per_category=3, n_folds=5, allow_partial_folds=False)
        assert rep["fold_attempts_used"]["fold0"] == "fold0_attempt2"
        assert rep["is_complete_5fold"] is True
        assert rep["n_covered_events"] == int(np.sum(in_pool))
        assert rep["Z_5ch_K3x5_msd"] is None
        assert len(rep["Z_5ch_K3x5_msd_detail"]["non_evaluable_channels"]) > 0

        # Estimated raw count floor check: 2 kept rows with inv_keep_prob=2.0 -> est_raw=4.0 >= 3
        n_syn = 400
        rng = np.random.default_rng(9)
        sc_s = rng.uniform(-2, 2, n_syn)
        fm_s = np.concatenate([np.full(150, 85.0), rng.uniform(25.0, 45.0, 125), rng.uniform(160.0, 230.0, 125)])
        vsc_s = np.full(n_syn, 0.5)
        vsc_s[100:130] = 0.05  # Fail_near (peak)
        vsc_s[150:180] = 0.05  # Fail_near (SB_lo, QCD MC so fail_sb_q >= min_fail_sb)
        vsc_s[275:295] = 0.05  # Fail_near (SB_hi, QCD MC)
        mc_s = np.ones(n_syn, dtype=np.int8)
        mc_s[300:] = 0  # Data in SB (outside [50, 150])
        sig_s = np.zeros(n_syn, dtype=np.int8)
        sig_s[:60] = 1
        qcd_s = np.zeros(n_syn, dtype=np.int8)
        qcd_s[60:300] = 1
        w_s = np.ones(n_syn, dtype=np.float64) * 10.0
        ikp_s = np.full(n_syn, 5.0)
        gm_s = np.zeros(n_syn, dtype=np.int8)
        ev_res = eval_channel_or_union(
            sc_s, fm_s, vsc_s, w_s, mc_s, sig_s, qcd_s, gm_s,
            n_srs=1, min_raw_qcd_pk=3, min_raw_data_sb=3, inv_keep_prob=ikp_s, other_fit_m=fm_s,
        )
        assert ev_res["evaluable"] is True
        assert "est_raw_qcd_pk" in ev_res["srs"][0] and "n_kept_qcd_pk" in ev_res["srs"][0]
        assert ev_res["diagnostics"]["diagnostic_only"] is True
        assert ev_res["diagnostics"]["mc_sb_union_masked"] is True

        # Duplicate write test on latest attempt (fold0_attempt2)
        f1_p = arm_dir / "fold1" / "preds.npz"
        with np.load(f1_p) as z1:
            te1, lg1, sc1 = z1["te_idx"], z1["te_logit"], z1["te_score"]
        te0_first = np.flatnonzero(in_pool & (fold == 0))[:1]
        np.savez(f1_p, te_idx=np.concatenate([te1, te0_first]), te_logit=np.concatenate([lg1, [0.0]]), te_score=np.concatenate([sc1, [0.5]]))
        dup_raised = False
        try:
            merge_fold_oof(arm_dir, n_events=len(fold), ch_id=ch_id, fold=fold, n_folds=5, allow_partial_folds=False)
        except AssertionError:
            dup_raised = True
        assert dup_raised, "Expected AssertionError on duplicate/wrong-fold OOF writes"

        # Missing arm must fail loudly unless --allow-partial-folds
        import sys
        old_argv = sys.argv
        try:
            sys.argv = ["stage2_aggregate.py", "--npz", str(npz_p), "--stage2-root", str(tmp)]
            miss_raised = False
            try:
                agg_main()
            except RuntimeError:
                miss_raised = True
            assert miss_raised, "Expected RuntimeError when YAML arms are missing without --allow-partial-folds"
        finally:
            sys.argv = old_argv
    print("[PASS] test_aggregation_coverage_floors_attempts_and_phase2")


def test_epart_permutation_padding_met_and_incone_mask() -> None:
    import jax
    import jax.numpy as jnp
    from event_part_v26 import EventParTV26

    rng = np.random.default_rng(101)
    b = 8
    tok8 = rng.normal(0.0, 0.5, (b, 4, 29)).astype(np.float32)
    tok8[:, :, 0] = rng.uniform(5.2, 6.4, (b, 4)).astype(np.float32)
    tok8[:, 1, 1] = 0.25  # fit jet eta
    tok8[:, 1, 2] = 0.50  # fit jet phi
    m8 = np.array([[1, 1, 1, 0]] * b, dtype=np.float32)
    is_fit8 = np.array([[0, 1, 0, 0]] * b, dtype=np.float32)
    tok4 = rng.normal(0.0, 0.5, (b, 10, 9)).astype(np.float32)
    tok4[:, :, 0] = rng.uniform(3.4, 5.0, (b, 10)).astype(np.float32)
    # AK4 slots 0, 1 are INSIDE fit-jet cone (dR < 0.8); slots 2, 3 are OUTSIDE (dR > 1.5)
    tok4[:, 0, 1] = 0.35
    tok4[:, 0, 2] = 0.60
    tok4[:, 1, 1] = 0.15
    tok4[:, 1, 2] = 0.40
    tok4[:, 2, 1] = -1.20
    tok4[:, 2, 2] = -1.50
    tok4[:, 3, 1] = 1.60
    tok4[:, 3, 2] = -2.00
    m4 = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]] * b, dtype=np.float32)

    ctx = rng.normal(0.0, 1.0, (b, 12)).astype(np.float32)
    ctx[:, 4] = -1.75
    met_phi = rng.uniform(-np.pi, np.pi, b).astype(np.float32)
    met_pt = rng.uniform(30.0, 350.0, b).astype(np.float32)

    perm8 = jnp.array([3, 1, 0, 2])
    perm4 = jnp.array([8, 2, 9, 0, 5, 1, 7, 4, 6, 3])

    for nc in (1, 6, 8):
        model = EventParTV26(
            f8_in_dim=29,
            f4_in_dim=8,
            ctx_dim=12,
            n_classes=nc,
            mask_fit_cone_pairs=True,
            key=jax.random.PRNGKey(nc + 50),
        )
        fwd = jax.jit(jax.vmap(model))
        p0 = fwd(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, met_pt)
        p_perm = fwd(
            tok8[:, perm8], m8[:, perm8], is_fit8[:, perm8],
            tok4[:, perm4], m4[:, perm4], ctx, met_phi, met_pt,
        )
        p_rot = fwd(
            jnp.asarray(tok8).at[:, :, 2].add(2.345), m8, is_fit8,
            jnp.asarray(tok4).at[:, :, 2].add(2.345), m4, ctx, jnp.asarray(met_phi) + 2.345, met_pt,
        )
        assert float(jnp.max(jnp.abs(p0 - p_perm))) < 1e-5
        assert float(jnp.max(jnp.abs(p0 - p_rot))) < 1e-5

        p_low = fwd(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, np.full(b, 20.0, dtype=np.float32))
        p_high = fwd(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, np.full(b, 450.0, dtype=np.float32))
        assert float(jnp.max(jnp.abs(p_low - p_high))) > 1e-5

        # F-05 in-cone pair masking verification on _pair_bias_15:
        # Pair (4, 5) corresponds to AK4 slots 0 & 1 (both in fit cone) -> must equal pure type-indicator bias (t44=1)
        # Pair (6, 7) corresponds to AK4 slots 2 & 3 (both out of cone) -> must include kinematic features (distinct from t44-only)
        pb = model._pair_bias_15(
            jnp.asarray(tok8[0]), jnp.asarray(m8[0]), jnp.asarray(is_fit8[0]),
            jnp.asarray(tok4[0]), jnp.asarray(m4[0]), jnp.asarray(met_pt[0]), jnp.asarray(met_phi[0]),
        )
        t44_only = model.pair_mlp2(jax.nn.gelu(model.pair_mlp1(jnp.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=jnp.float32))))
        assert float(jnp.max(jnp.abs(pb[:, 4, 5] - t44_only))) < 1e-5, "In-cone AK4-AK4 pair retained kinematic features!"
        assert float(jnp.max(jnp.abs(pb[:, 6, 7] - t44_only))) > 1e-3, "Out-of-cone AK4-AK4 pair lost kinematic features!"
    print("[PASS] test_epart_permutation_padding_met_and_incone_mask")


def test_decorrelation_mode_stratdisco_and_tailfp_stopgrad() -> None:
    import jax
    import jax.numpy as jnp
    from event_part_v26 import disco_sq, mode_penalty, stratified_disco_sq_with_activity
    from stage2_neural_backend import _classification_per_event_loss, compute_decorrelation_term

    rng = np.random.default_rng(222)
    # 1. Background-only isolation across disco, strat_disco, mode
    n = 160
    p_sig = jnp.asarray(rng.uniform(0.05, 0.95, n).astype(np.float32))
    bm = rng.uniform(50.0, 200.0, n).astype(np.float32)
    bm[80:96] = rng.uniform(20.0, 39.0, 16).astype(np.float32)
    is_qcd = np.zeros(n, dtype=np.int8)
    is_qcd[64:] = 1
    fit_vsc = np.full(n, 0.5, dtype=np.float32)
    fit_vsc[64:80] = 0.005
    bstr = np.zeros(n, dtype=np.int32)  # put active QCD in stratum 0 so n_eff=80 >= 16
    wq = jnp.asarray(((is_qcd == 1) & (fit_vsc >= 0.01) & (bm >= 20.0) & (bm <= 250.0)).astype(np.float32))
    bm_pert_nonqcd = bm.copy()
    bm_pert_nonqcd[:80] += 35.0
    wq_pert = jnp.asarray(((is_qcd == 1) & (fit_vsc >= 0.01) & (bm_pert_nonqcd >= 20.0) & (bm_pert_nonqcd <= 250.0)).astype(np.float32))
    bm_pert_lo = bm.copy()
    bm_pert_lo[80:96] += 10.0

    for dmode in ("disco", "strat_disco", "mode"):
        def loss_fn(p, m_arr, w_arr):
            return compute_decorrelation_term(
                p, m_arr, w_arr, jnp.asarray(bstr), decor_mode=dmode, mass_min_gev=20.0, mass_max_gev=250.0
            )
        v0, g0 = jax.value_and_grad(loss_fn)(p_sig, jnp.asarray(bm), wq)
        v_nonqcd, _ = jax.value_and_grad(loss_fn)(p_sig, jnp.asarray(bm_pert_nonqcd), wq_pert)
        v_lo, _ = jax.value_and_grad(loss_fn)(p_sig, jnp.asarray(bm_pert_lo), wq)
        assert float(jnp.abs(v0 - v_nonqcd)) == 0.0
        assert float(jnp.max(jnp.abs(g0[:80]))) == 0.0
        assert float(jnp.abs(v0 - v_lo)) > 1e-6
        assert float(jnp.max(jnp.abs(g0[80:]))) > 1e-6

    # 2. F-06d scale invariance: scaling wq by 1e-3 keeps strat_disco identical and triggers n_eff >= 16
    l_s1, act1 = stratified_disco_sq_with_activity(p_sig[80:], jnp.asarray((bm[80:] - 20.0) / 230.0), wq[80:], jnp.asarray(bstr[80:]))
    l_s2, act2 = stratified_disco_sq_with_activity(p_sig[80:], jnp.asarray((bm[80:] - 20.0) / 230.0), wq[80:] * 1e-3, jnp.asarray(bstr[80:]))
    assert np.isclose(float(l_s1), float(l_s2), rtol=1e-5)
    assert float(act1[0]) == 1.0 and float(act2[0]) == 1.0

    # 3. F-07 / R-09 Kitouni et al. MoDe-1 with weighted background quantile thresholds
    n_m = 4096
    m_u = rng.uniform(20.0, 250.0, n_m).astype(np.float32)
    mn = jnp.asarray(((m_u - 20.0) / 230.0).astype(np.float32))
    w_one = jnp.ones(n_m, dtype=jnp.float32)
    in_pk = (m_u >= 65.0) & (m_u <= 115.0)
    z_sym = rng.normal(0.0, 1.0, n_m)
    p_tail = jnp.asarray(np.where(in_pk, np.where(z_sym > 0, 0.92, 0.08), np.where(z_sym > 0, 0.55, 0.45)).astype(np.float32))
    p_indep = jnp.asarray(rng.uniform(0.05, 0.95, n_m).astype(np.float32))
    mode_tail = float(mode_penalty(p_tail, mn, w_one, order=1))
    mode_indep = float(mode_penalty(p_indep, mn, w_one, order=1))
    assert mode_tail > 0.005, f"MoDe-1 failed to penalize tail-sculpted score: {mode_tail}"
    assert mode_indep < 5e-4, f"MoDe-1 over-penalized mass-independent score: {mode_indep}"

    # R-09: Linear conditional CDF has near-zero order-1 penalty, and TailFP-compressed [0.005, 0.14] stays strong (no 35x attenuation)
    u_lin = 2.0 * ((m_u - 20.0) / 230.0) - 1.0
    a_l = 0.4 * u_lin
    b_l = 1.0 - a_l
    uni_l = rng.uniform(0.0, 1.0, n_m)
    s_lin_cdf = np.where(np.abs(a_l) > 1e-8, (-b_l + np.sqrt(np.maximum(b_l * b_l + 4.0 * a_l * uni_l, 0.0))) / np.where(np.abs(a_l) > 1e-8, 2.0 * a_l, 1.0), uni_l)
    m_lin_1 = float(mode_penalty(jnp.asarray(np.clip(s_lin_cdf, 0.0, 1.0).astype(np.float32)), mn, w_one, order=1))
    m_lin_0 = float(mode_penalty(jnp.asarray(np.clip(s_lin_cdf, 0.0, 1.0).astype(np.float32)), mn, w_one, order=0))
    assert m_lin_1 < 5e-4 and m_lin_1 < 0.25 * m_lin_0, f"Linear CDF MoDe-1={m_lin_1} vs MoDe-0={m_lin_0}"

    p_tail_comp = jnp.asarray(np.where(in_pk, np.where(z_sym > 0, 0.14, 0.005), np.where(z_sym > 0, 0.06, 0.03)).astype(np.float32))
    m_comp = float(mode_penalty(p_tail_comp, mn, w_one, order=1))
    assert m_comp > 0.005, f"MoDe-1 attenuated on compressed TailFP scores: {m_comp}"
    s_bump_comp = jnp.asarray((0.01 + 0.12 * np.exp(-0.5 * ((m_u - 85.0) / 10.0) ** 2) + rng.normal(0.0, 0.005, n_m)).clip(0.002, 0.20).astype(np.float32))
    m_bump_comp = float(mode_penalty(s_bump_comp, mn, w_one, order=1))
    assert m_bump_comp > 0.02, f"MoDe-1 weak on compressed bump: {m_bump_comp}"

    # R-09: Exact affine invariance & zero-weight (signal) gradient/value isolation
    m_aff = float(mode_penalty(0.1 * p_tail + 0.02, mn, w_one, order=1))
    assert np.isclose(m_aff, mode_tail, rtol=1e-4), f"MoDe-1 not affine invariant: {m_aff} vs {mode_tail}"
    w_half = jnp.where(jnp.arange(n_m) < (n_m // 2), 1.0, 0.0)
    p_pert_z = p_tail.at[n_m // 2 :].set(0.999)
    v_z0, g_z0 = jax.value_and_grad(lambda pp: mode_penalty(pp, mn, w_half, order=1))(p_tail)
    v_z1, _ = jax.value_and_grad(lambda pp: mode_penalty(pp, mn, w_half, order=1))(p_pert_z)
    assert float(jnp.abs(v_z0 - v_z1)) == 0.0 and float(jnp.max(jnp.abs(g_z0[n_m // 2 :]))) == 0.0

    # 4. F-08 TailFP stop_gradient: JAX grad matches frozen-multiplier XGB/LGB gradient identically
    for p_val in (0.1, 0.5, 0.9):
        z_val = float(np.log(p_val / (1.0 - p_val)))
        g_jax = float(
            jax.grad(lambda z: _classification_per_event_loss(jnp.array([z]), jnp.array([0]), target_mode="binary", tail_alpha=6.0)[0][0])(
                jnp.float32(z_val)
            )
        )
        g_xgb = float((1.0 + 6.0 * p_val * p_val) * p_val)
        assert np.isclose(g_jax, g_xgb, rtol=1e-4), f"TailFP grad mismatch at p={p_val}: {g_jax} vs {g_xgb}"
    print("[PASS] test_decorrelation_mode_stratdisco_and_tailfp_stopgrad")


def test_neural_convergence_budget_strat_activity_and_isolation() -> None:
    from stage2_common import get_arm_spec, load_stage2_config
    from stage2_neural_backend import run_neural_fold

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_base = tmp / "n_base.npz"
        npz_pert = tmp / "n_pert.npz"
        d = _make_synthetic_dataset(npz_base, n_events=800, n_tab=24, seed=55)
        dp = {k: v.copy() for k, v in d.items()}
        f0_m = dp["fold"] == 0
        f0_mc = f0_m & (dp["is_mc"] == 1)
        was_sig = dp["is_sig"][f0_mc] == 1
        dp["proc_id"][f0_mc] = np.where(was_sig, 5, 0).astype(np.int8)
        dp["is_sig"][f0_mc] = np.where(was_sig, 0, 1).astype(np.int8)
        dp["is_qcd"][f0_mc] = np.where(was_sig, 1, 0).astype(np.int8)
        dp["gen_mult_bucket"][f0_mc] = np.where(was_sig, -1, 2).astype(np.int8)
        dp["w"][f0_m] *= 2.5
        np.savez(npz_pert, **dp)

        # 1. Short run (< min_early_stop_epoch) can NEVER be converged, and fails loudly when allow_cap_hit=False
        spec_short = get_arm_spec(cfg, "b_ref_1ch_raw_disco")
        raised = False
        try:
            run_neural_fold(
                spec_short, npz_path=npz_base, out_root=tmp / "short_fail", test_fold=0,
                hpo_trials=1, max_epochs_override=2, steps_per_epoch_override=3, batch_size_override=32,
                allow_cap_hit=False,
            )
        except RuntimeError:
            raised = True
        assert raised, "Short neural run should fail loudly when allow_cap_hit=False"
        assert not (tmp / "short_fail" / "b_ref_1ch_raw_disco" / "fold0" / "preds.npz").is_file()

        s_short_ok = run_neural_fold(
            spec_short, npz_path=npz_base, out_root=tmp / "short_allow", test_fold=0,
            hpo_trials=1, max_epochs_override=2, steps_per_epoch_override=3, batch_size_override=32,
            allow_cap_hit=True, smoke=True,
        )
        assert s_short_ok["converged"] is False

        # 2. Budget parity & genuine convergence on separable synthetic data with Option-C warmup_cosine + ema05 stopping
        spec_conv = get_arm_spec(cfg, "a_plr_tailfp_nodecor")
        spec_conv["split"] = "1ch"
        spec_conv["hpo"]["patience"] = 2
        spec_conv["hpo"]["min_early_stop_epoch"] = 8
        spec_conv["hpo"]["lr_floor_tail_epochs"] = 3
        spec_conv["hpo"]["cosine_epochs"] = 8
        spec_conv["hpo"]["max_epochs"] = 12
        s_conv = run_neural_fold(
            spec_conv, npz_path=npz_base, out_root=tmp / "conv_ok", test_fold=0,
            hpo_trials=2, batch_size_override=128, allow_cap_hit=False,
        )
        assert s_conv["converged"] is True
        sub_c = s_conv["subsets"]["union"]
        expected_steps = math.ceil(sub_c["tr_weight_stats"]["n_eff"] / 128.0)
        assert sub_c["steps_per_epoch"] == expected_steps
        assert sub_c["best_epoch"] >= 4
        assert sub_c["best_ema05_pw_eff_1e3"] is not None
        assert sub_c["convergence_reason"] in ("early_stopped", "lr_floor_reached")
        assert len(sub_c["hpo_trials"][sub_c["chosen_trial"]]["history"]) >= 8

        # 3. Stratified DisCo activity >= 0.95 on all 5 channels
        spec_sd = get_arm_spec(cfg, "b_1ch_raw_stratdisco")
        s_sd = run_neural_fold(
            spec_sd, npz_path=npz_base, out_root=tmp / "sd_run", test_fold=0,
            hpo_trials=1, max_epochs_override=5, steps_per_epoch_override=5, batch_size_override=32,
            allow_cap_hit=True, smoke=True,
        )
        act_map = s_sd["subsets"]["union"]["decor_stratum_activity"]
        assert len(act_map) == 5 and all(v >= 0.95 for v in act_map.values()), f"Stratified DisCo skipped strata: {act_map}"
        assert s_sd["subsets"]["union"]["decor_guard_limit"] is not None

        # 4. Fold isolation across PLR, cls6, cls8, score_filt, strat_disco, mode, 2ch
        # Use n_events=2400 here so b_2ch_raw_disco/had_met has > 16 validation QCD rows (no boot_ctx=None fallback).
        npz_iso_base = tmp / "n_iso_base.npz"
        npz_iso_pert = tmp / "n_iso_pert.npz"
        d_iso = _make_synthetic_dataset(npz_iso_base, n_events=2400, n_tab=24, seed=55)
        dp_iso = {k: v.copy() for k, v in d_iso.items()}
        f0_m_iso = dp_iso["fold"] == 0
        f0_mc_iso = f0_m_iso & (dp_iso["is_mc"] == 1)
        was_sig_iso = dp_iso["is_sig"][f0_mc_iso] == 1
        dp_iso["proc_id"][f0_mc_iso] = np.where(was_sig_iso, 5, 0).astype(np.int8)
        dp_iso["is_sig"][f0_mc_iso] = np.where(was_sig_iso, 0, 1).astype(np.int8)
        dp_iso["is_qcd"][f0_mc_iso] = np.where(was_sig_iso, 1, 0).astype(np.int8)
        dp_iso["gen_mult_bucket"][f0_mc_iso] = np.where(was_sig_iso, -1, 2).astype(np.int8)
        dp_iso["w"][f0_m_iso] *= 2.5
        np.savez(npz_iso_pert, **dp_iso)

        for arm_name in (
            "a_plr_tailfp_disco",
            "b_1ch_raw_disco_cls6",
            "b_1ch_raw_disco_cls8",
            "b_1ch_filt_disco",
            "b_1ch_raw_stratdisco",
            "b_1ch_raw_mode",
            "b_2ch_raw_disco",
        ):
            spec = get_arm_spec(cfg, arm_name)
            if arm_name == "a_plr_tailfp_disco":
                spec["split"] = "1ch"
            spec["hpo"]["decor_guard_boot_n"] = 20
            s_base = run_neural_fold(
                spec, npz_path=npz_iso_base, out_root=tmp / "nb", test_fold=0,
                hpo_trials=2, max_epochs_override=2, steps_per_epoch_override=3, batch_size_override=32,
                allow_cap_hit=True, smoke=True,
            )
            s_pert = run_neural_fold(
                spec, npz_path=npz_iso_pert, out_root=tmp / "np", test_fold=0,
                hpo_trials=2, max_epochs_override=2, steps_per_epoch_override=3, batch_size_override=32,
                allow_cap_hit=True, smoke=True,
            )
            for sub_name in s_base["subsets"]:
                assert "prior_correction" in s_base["subsets"][sub_name]
                assert s_base["subsets"][sub_name]["chosen_trial"] == s_pert["subsets"][sub_name]["chosen_trial"]
                assert s_base["subsets"][sub_name]["best_epoch"] == s_pert["subsets"][sub_name]["best_epoch"]
            with np.load(tmp / "nb" / arm_name / "fold0" / "preds.npz") as pb, np.load(
                tmp / "np" / arm_name / "fold0" / "preds.npz"
            ) as pp:
                assert float(np.max(np.abs(pb["va_logit"] - pp["va_logit"]))) < 1e-5
                assert float(np.max(np.abs(pb["te_logit"] - pp["te_logit"]))) < 1e-5
        # 5. HPO train fraction (0.30) + full-fold retrain
        spec_frac = get_arm_spec(cfg, "a_plr_tailfp_nodecor")
        spec_frac["split"] = "1ch"
        spec_frac["hpo"]["hpo_train_fraction"] = 0.30
        s_frac = run_neural_fold(
            spec_frac, npz_path=npz_base, out_root=tmp / "frac_ok", test_fold=0,
            hpo_trials=2, max_epochs_override=12, batch_size_override=64, allow_cap_hit=True, smoke=True,
        )
        sub_f = s_frac["subsets"]["union"]
        assert abs(float(sub_f["hpo_train_fraction"]) - 0.30) < 1e-6
        assert len(sub_f["hpo_trials"]) == 2
        assert sub_f["hpo_trials"][0]["steps_per_epoch"] < sub_f["steps_per_epoch"]
        assert sub_f["retrain"] is not None and sub_f["retrain"]["steps_per_epoch"] == sub_f["steps_per_epoch"]
        assert len(sub_f["retrain"]["history"]) >= 1

        # 6. WarmupCosine 7-epoch trial reaches exact 3 floor epochs and converges via lr_floor_reached
        import stage2_neural_backend as nb
        from stage2_common import compute_prior_log_offsets, normalize_training_weights
        from features_v26 import build_target_labels
        y_t, _ = build_target_labels(d["proc_id"], d["is_sig"], d["gen_mult_bucket"], mode="binary")
        tr_i = np.flatnonzero((d["is_mc"] == 1) & (d["fold"] >= 2))
        va_i = np.flatnonzero((d["is_mc"] == 1) & (d["fold"] == 1))
        wn_t, _ = normalize_training_weights(y_t[tr_i], d["w"][tr_i], target_mode="binary")
        wn_v, _ = normalize_training_weights(y_t[va_i], d["w"][va_i], target_mode="binary")
        pi_ext = compute_prior_log_offsets(y_t[tr_i], d["w"][tr_i], wn_t, target_mode="binary", loss_mode="tail_fp")
        x_tr_r = d["X_tab"][tr_i]
        x_va_r = d["X_tab"][va_i]
        res_cos = nb._fit_single_neural_trial(
            "plr",
            {"width": 16, "n_blocks": 1, "n_freq": 4, "lr": 1e-4, "weight_decay": 0.01, "tail_alpha": 6.0},
            target_mode="binary", decor_mode="none", lambda_decor=0.0, tail_alpha_ref=6.0,
            mass_min_gev=20.0, mass_max_gev=250.0, n_cls=1,
            tr_idx_fit=tr_i, tr_idx_slice=tr_i, va_idx=va_i, te_idx=None,
            y_tgt=y_t, wn_tr_fit=wn_t, wn_va=wn_v, w_all=d["w"],
            is_sig=d["is_sig"], is_qcd=d["is_qcd"], fit_m=d["fit_msd"], fit_vsc=d["fit_vsc"], ch_id=d["ch_id"],
            prior_log_offsets=pi_ext["offsets"],
            raw_arrays={}, x_tr_norm=np.nan_to_num(x_tr_r, nan=0.0), x_va_norm=np.nan_to_num(x_va_r, nan=0.0), x_te_norm=None,
            ctx_tr_norm=None, ctx_va_norm=None, ctx_te_norm=None,
            max_epochs=7, patience=10, batch_size=64, steps_per_epoch=2,
            early_stop_rel_delta=1e-4,
            warmup_epochs=1, cosine_epochs=3, lr_floor_ratio=0.01, lr_floor_tail_epochs=3,
            dropout=0.35, ema_alpha=0.5, min_ckpt_epoch=4, min_early_stop_epoch=5,
            decor_guard_factor=2.0, decor_guard_nsigma=3.0, decor_ref_epochs=3, decor_guard_boot_n=20,
            freq_scale=0.03, seed=77,
        )
        assert res_cos["early_stopped"] is False
        assert res_cos["converged"] is True
        assert res_cos["convergence_reason"] == "lr_floor_reached"
        assert res_cos["lr_floor_epochs"] == 3
        assert abs(res_cos["history"][-1]["lr_end"] - 0.01 * 1e-4) < 1e-10

        # Superseded recipe mechanisms removed cleanly from production module
        assert not hasattr(nb, "PlateauLRController")
        assert not hasattr(nb, "_make_lr_schedule")
        assert not hasattr(nb, "transform_training_weights")
    print("[PASS] test_neural_convergence_budget_strat_activity_and_isolation")


def test_r01_r05_r06_r07_r08_r10_r12_round2_behaviors() -> None:
    """Behavioral tests for Gate G2a re-review findings R-01, R-05, R-06, R-07, R-08, R-10, R-12."""
    import sys
    from catboost import CatBoostClassifier
    from metrics_and_sr_v26 import compute_qcd_decorrelation_metrics, eval_channel_or_union
    from stage2_aggregate import _select_winners_and_phase2, main as agg_main, validate_phase2_arm
    from stage2_blend_backend import run_blend_fold
    from stage2_common import load_stage2_config, resolve_latest_complete_fold_dir
    from stage2_gbdt_backend import _make_catboost_tailfp_obj_and_metric

    cfg_path = Path(__file__).resolve().parent / "stage2_arms.yaml"
    cfg = load_stage2_config(cfg_path)

    # R-01: per_ch blend preserves cross-channel prior offset without yv shift; prior_calibrated checks parent offsets; 1ch allows rank
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "r01.npz"
        d = _make_synthetic_dataset(npz_p, n_events=1200, seed=105, include_all_classes=False)
        ch = d["ch_id"]
        fold = d["fold"]
        in_pool = (ch >= 0) & (ch <= 4)
        va_idx = np.flatnonzero(in_pool & (fold == 1) & (d["is_mc"] == 1))
        te_idx = np.flatnonzero(in_pool & (fold == 0))
        ch_offsets = np.array([-11.0, -7.0, -10.0, -12.0, -13.0], dtype=np.float64)
        rng = np.random.default_rng(106)
        va_g = ch_offsets[ch[va_idx]] + np.where(d["is_sig"][va_idx] == 1, 2.0, -0.5) + rng.normal(0, 0.3, len(va_idx))
        va_n = ch_offsets[ch[va_idx]] + np.where(d["is_sig"][va_idx] == 1, 1.8, -0.4) + rng.normal(0, 0.3, len(va_idx))
        te_g = ch_offsets[ch[te_idx]] + np.where(d["is_sig"][te_idx] == 1, 2.0, -0.5) + rng.normal(0, 0.3, len(te_idx))
        te_n = ch_offsets[ch[te_idx]] + np.where(d["is_sig"][te_idx] == 1, 1.8, -0.4) + rng.normal(0, 0.3, len(te_idx))

        for pname, vl, tl, fam in (("g_par", va_g, te_g, "xgb"), ("n_par", va_n, te_n, "plr")):
            fdir = tmp / pname / "fold0"
            fdir.mkdir(parents=True)
            np.savez(fdir / "preds.npz", va_idx=va_idx, va_logit=vl, te_idx=te_idx, te_logit=tl)
            (fdir / "summary.json").write_text(
                json.dumps(
                    {
                        "arm": pname,
                        "family": fam,
                        "split": "per_ch",
                        "target_mode": "binary",
                        "converged": True,
                        "subsets": {
                            f"ch{c}": {"converged": True, "prior_correction": {"offsets_list": [float(ch_offsets[c])]}}
                            for c in range(5)
                        },
                    }
                )
            )

        sb_per = run_blend_fold(
            {
                "arm": "b_per",
                "family": "blend",
                "split": "per_ch",
                "n_folds": 5,
                "gbdt_arm": "g_par",
                "nn_arm": "n_par",
                "blend_modes": ["logit", "rank"],
                "blend_alphas": [0.0, 0.5, 1.0],
            },
            npz_path=npz_p,
            out_root=tmp,
            test_fold=0,
        )
        assert sb_per["prior_calibrated"] is True
        assert sb_per["cross_channel_calibration_ok"] is True
        assert sb_per["rank_disabled_reason"] is not None
        with np.load(tmp / "b_per" / "fold0" / "preds.npz") as bp:
            bl_te = bp["te_logit"]
        # Cross-channel ordering of medians must match physical channel offsets (ch1=-7 >> ch4=-13)
        med_c1 = float(np.median(bl_te[ch[te_idx] == 1]))
        med_c4 = float(np.median(bl_te[ch[te_idx] == 4]))
        assert med_c1 > med_c4 + 4.0, f"per_ch blend lost cross-channel calibration: ch1={med_c1}, ch4={med_c4}"

        # Missing prior_correction on parent must set prior_calibrated=False
        (tmp / "n_par" / "fold0" / "summary.json").write_text(
            json.dumps({"arm": "n_par", "family": "plr", "split": "per_ch", "target_mode": "binary", "converged": True, "subsets": {"ch0": {"converged": True}}})
        )
        sb_uncal = run_blend_fold(
            {"arm": "b_uncal", "family": "blend", "split": "1ch", "n_folds": 5, "gbdt_arm": "g_par", "nn_arm": "n_par", "blend_modes": ["logit", "rank"], "blend_alphas": [0.0, 0.5, 1.0]},
            npz_path=npz_p,
            out_root=tmp,
            test_fold=0,
        )
        assert sb_uncal["prior_calibrated"] is False
        assert sb_uncal["subsets"]["union"]["logit_stats_va"]["prior_shift_va"] == 0.0

    # R-05: DisCo & JSD rank-CDF invariance under -12 prior shift and nonlinear strictly monotone warp
    rng5 = np.random.default_rng(505)
    n5 = 600
    sc5 = rng5.normal(0.0, 1.5, n5)
    fm5 = np.where(np.arange(n5) % 2 == 0, rng5.uniform(50.0, 150.0, n5), rng5.uniform(20.0, 250.0, n5))
    sc5 = sc5 + 0.05 * (fm5 - 100.0)
    vsc5 = np.where(np.arange(n5) % 2 == 0, 0.50, 0.05)
    w5 = rng5.uniform(0.5, 5.0, n5)
    mc5 = np.ones(n5, dtype=np.int8)
    qcd5 = np.ones(n5, dtype=np.int8)
    d_base = compute_qcd_decorrelation_metrics(sc5, fm5, vsc5, w5, mc5, qcd5)
    d_shift = compute_qcd_decorrelation_metrics(sc5 - 12.0, fm5, vsc5, w5, mc5, qcd5)
    d_warp = compute_qcd_decorrelation_metrics(np.sinh(sc5 / 3.0) - 9.0, fm5, vsc5, w5, mc5, qcd5)
    assert d_base == d_shift == d_warp, f"R-05 rank-CDF decorrelation not invariant: {d_base} vs {d_shift} vs {d_warp}"
    assert d_base["qcd_disco_pass_win"] > 0.05

    # R-06: Phase-2 compatibility, B family propagation, decorrelation deferred, blend parents filtered
    def _mk_rows(ov: dict[str, float]) -> list[dict[str, object]]:
        out_r = []
        for aname, ac in cfg["arms"].items():
            pm = ov.get(aname, 0.10)
            out_r.append({
                "arm": aname,
                "paradigm": ac["paradigm"],
                "ablation_dim": ac["ablation_dim"],
                "split": ac["split"],
                "primary_metric": pm,
                "primary_metric_mreg": pm,
                "union_auc": 0.90,
                "decor_native_msd": {"qcd_disco_pass_win": 0.02},
            })
        return out_r

    # Case 1a: xgb_cls8 (0.35) > lgb (0.30) -> a_phase2_gbdt uses xgb + cls8
    dw1, cat1, _, p2_1 = _select_winners_and_phase2(_mk_rows({"a_lgb_tailfp": 0.30, "a_xgb_tailfp_cls8": 0.35}), cfg)
    assert p2_1["arms"]["a_phase2_gbdt"]["family"] == "xgb"
    assert p2_1["arms"]["a_phase2_gbdt"]["target_mode"] == "cls8"
    assert dw1["A"]["decorrelation"]["selection_rule"] == "deferred_to_stage3_data_closure"
    assert "a_ref_xgb_tailfp" not in dw1["A"]["decorrelation"]["candidates"]
    assert "a_plr_tailfp_disco" in dw1["A"]["fit_mass"]["candidates"]

    # Case 1b: lgb (0.40) beats xgb_cls8 (0.35) -> a_phase2_gbdt stays binary (never emitting crashing lgb+cls8)
    _, _, _, p2_1b = _select_winners_and_phase2(_mk_rows({"a_lgb_tailfp": 0.40, "a_xgb_tailfp_cls8": 0.35}), cfg)
    assert p2_1b["arms"]["a_phase2_gbdt"]["family"] == "lgb"
    assert p2_1b["arms"]["a_phase2_gbdt"]["target_mode"] == "binary"
    validate_phase2_arm("a_phase2_gbdt", p2_1b["arms"]["a_phase2_gbdt"])

    # Case 2: xgb wins model & plr_disco wins disco -> a_phase2_gbdt gets decor_mode="none", a_phase2_nn_disco gets "disco"
    _, _, _, p2_2 = _select_winners_and_phase2(_mk_rows({"a_ref_xgb_tailfp": 0.30, "a_plr_tailfp_disco": 0.25}), cfg)
    assert p2_2["arms"]["a_phase2_gbdt"]["decor_mode"] == "none"
    assert p2_2["arms"]["a_phase2_nn_disco"]["decor_mode"] == "disco"

    # Case 3: b_unified_xgb_tailfp wins B; b_2ch_raw_disco beats 1ch NN; _mreg has higher Z -> _mreg excluded from blend parents
    _, cat3, rec3, p2_3 = _select_winners_and_phase2(
        _mk_rows({"b_unified_xgb_tailfp": 0.50, "b_2ch_raw_disco": 0.35, "b_1ch_raw_disco_mreg": 0.99}),
        cfg,
    )
    assert cat3["B"]["best_overall_family"] == "xgb"
    assert cat3["B"]["b_primary_phase2_arm"] == "b_phase2_unified_gbdt"
    assert rec3["B"]["nn_arm"] == "b_2ch_raw_disco"
    assert p2_3["arms"]["b_phase2_blend"]["blend_modes"] == ["logit"]
    for an, ac in p2_3["arms"].items():
        validate_phase2_arm(an, ac)

    # R-07: MC Fail_near does NOT apply union-blinding mask when other_fit_m is inside [50, 150]
    n7 = 300
    rng7 = np.random.default_rng(707)
    sc7 = rng7.uniform(-2, 2, n7)
    fm7 = np.concatenate([np.full(100, 85.0), np.full(100, 35.0), np.full(100, 190.0)])
    vsc7 = np.full(n7, 0.5)
    vsc7[100:140] = 0.05  # Fail_near SB_lo
    vsc7[200:240] = 0.05  # Fail_near SB_hi
    other_m7 = np.full(n7, 30.0)
    other_m7[100:120] = 90.0  # inside [50, 150] on half of Fail_near SB_lo!
    mc7 = np.ones(n7, dtype=np.int8)
    mc7[180:200] = 0
    mc7[280:300] = 0
    sig7 = np.zeros(n7, dtype=np.int8)
    sig7[:60] = 1
    qcd7 = np.zeros(n7, dtype=np.int8)
    qcd7[60:180] = 1
    qcd7[200:280] = 1
    w7 = np.ones(n7, dtype=np.float64) * 10.0
    ev_nomask = eval_channel_or_union(sc7, fm7, vsc7, w7, mc7, sig7, qcd7, np.zeros(n7, dtype=np.int8), n_srs=1, min_raw_qcd_pk=3, min_raw_data_sb=3, other_fit_m=np.full(n7, 30.0))
    ev_otherm = eval_channel_or_union(sc7, fm7, vsc7, w7, mc7, sig7, qcd7, np.zeros(n7, dtype=np.int8), n_srs=1, min_raw_qcd_pk=3, min_raw_data_sb=3, other_fit_m=other_m7)
    assert ev_nomask["srs"][0]["diagnostics"]["mc_sb_union_masked_tf_hi_over_lo"] == ev_otherm["srs"][0]["diagnostics"]["mc_sb_union_masked_tf_hi_over_lo"]

    # R-08 & R-12(b): exact min_raw_qcd_pk boundary (sum(inv_keep_prob)==3.0 passes vs 2.97 fails)
    sc_b = np.linspace(-1.0, 0.4, 200)
    fm_b = np.concatenate([np.full(100, 85.0), np.full(50, 35.0), np.full(50, 190.0)])
    vsc_b = np.full(200, 0.5)
    vsc_b[100:130] = 0.05
    vsc_b[150:180] = 0.05
    mc_b = np.ones(200, dtype=np.int8)
    mc_b[130:150] = 0
    mc_b[180:200] = 0
    sig_b = np.zeros(200, dtype=np.int8)
    sig_b[:60] = 1
    qcd_b = np.zeros(200, dtype=np.int8)
    qcd_b[60:130] = 1
    qcd_b[150:180] = 1
    sc_b[:60] = np.linspace(0.4, 1.0, 60)
    sc_b[60:100] = np.linspace(-1.5, 0.3, 40)
    sc_b[60:63] = [0.95, 0.96, 0.97]  # exact 3 highest-score QCD peak rows above 0.90
    sc_b[130:134] = 0.98  # 4 Data SB rows above 0.90 so Data SB floor is satisfied
    ev_b_ok = eval_channel_or_union(sc_b, fm_b, vsc_b, np.ones(200) * 10.0, mc_b, sig_b, qcd_b, np.zeros(200, dtype=np.int8), n_srs=1, min_raw_qcd_pk=3, min_raw_data_sb=3, inv_keep_prob=np.ones(200))
    ev_b_low = eval_channel_or_union(sc_b, fm_b, vsc_b, np.ones(200) * 10.0, mc_b, sig_b, qcd_b, np.zeros(200, dtype=np.int8), n_srs=1, min_raw_qcd_pk=3, min_raw_data_sb=3, inv_keep_prob=np.full(200, 0.99))
    assert ev_b_ok["evaluable"] is True and ev_b_ok["srs"][0]["est_raw_qcd_pk"] == 3.0
    assert ev_b_ok["srs"][0]["lo"] > 0.35
    if ev_b_low["evaluable"]:
        assert ev_b_low["srs"][0]["lo"] <= 0.30, f"2.97 raw QCD should fail cut >0.35, got {ev_b_low['srs'][0]}"

    # R-10: strict summary.json + converged checks + non-overwriting phase1 vs final agg + arrays_v2 defaults
    import inspect
    import stage2_run_arm
    import stage2_aggregate
    assert "arrays_v2" in inspect.getsource(stage2_run_arm.main)
    assert "arrays_v2" in inspect.getsource(stage2_aggregate.main)
    with tempfile.TemporaryDirectory() as td10:
        t10 = Path(td10)
        npz10 = t10 / "a10.npz"
        d10 = _make_synthetic_dataset(npz10, n_events=16000, n_tab=12, seed=710, include_all_classes=False)
        n10 = len(d10["w"])
        rng10 = np.random.default_rng(711)
        # Populate blinded Data Pass_sb + Fail_near and syst20-regime MC peak/sideband rows so 2ch K3x2 (3+3) & 1ch K3 evaluate numerically
        d10["ch_id"] = ((np.arange(n10) // 5) % 5).astype(np.int8)
        d10["is_mc"] = (rng10.random(n10) >= 0.25).astype(np.int8)
        mc10 = d10["is_mc"] == 1
        da10 = ~mc10
        is_sig_draw = rng10.random(n10) < 0.35
        d10["proc_id"] = np.where(da10, 6, np.where(is_sig_draw, 0, 5)).astype(np.int8)
        d10["is_sig"] = (mc10 & (d10["proc_id"] == 0)).astype(np.int8)
        d10["is_qcd"] = (mc10 & (d10["proc_id"] == 5)).astype(np.int8)
        d10["gen_mult_bucket"] = np.full(n10, -1, dtype=np.int8)
        sig_idx10 = np.flatnonzero(d10["is_sig"] == 1)
        d10["gen_mult_bucket"][sig_idx10] = np.array([0, 0, 1, 2, 3], dtype=np.int8)[np.arange(len(sig_idx10)) % 5]
        d10["fit_vsc"] = np.where(rng10.random(n10) < 0.20, 0.05, 0.50).astype(np.float32)
        m_u10 = rng10.random(n10)
        mc_m_vals = np.where(m_u10 < 0.55, 85.0, np.where(m_u10 < 0.775, 35.0, 190.0))
        da_m_vals = np.where(rng10.random(n10) < 0.50, 35.0, 190.0)
        d10["fit_msd"] = np.where(mc10, mc_m_vals, da_m_vals).astype(np.float32)
        d10["fit_mreg"] = np.where(mc10, mc_m_vals, da_m_vals).astype(np.float32)
        d10["inv_keep_prob"] = np.ones(n10, dtype=np.float64)
        d10["w"] = np.where(d10["is_sig"] == 1, 1.0, np.where(mc10, 500.0, 1.0)).astype(np.float64)
        d10["w_base"] = np.where(mc10, 0.01, 1.0).astype(np.float64)
        np.savez(npz10, **d10)

        lg_sig = rng10.normal(3.0, 1.0, n10)
        lg_qcd = rng10.normal(1.2, 1.3, n10)
        lg_da = rng10.uniform(1.0, 5.5, n10)
        lg_all = np.where(d10["is_sig"] == 1, lg_sig, np.where(mc10, lg_qcd, lg_da)).astype(np.float64)

        arm_p = t10 / "b_2ch_raw_disco"
        in_p = (d10["ch_id"] >= 0) & (d10["ch_id"] <= 4)
        for f in range(5):
            fd = arm_p / f"fold{f}"
            fd.mkdir(parents=True)
            ti = np.flatnonzero(in_p & (d10["fold"] == f))
            lg = lg_all[ti]
            np.savez(fd / "preds.npz", te_idx=ti, te_logit=lg, te_score=(1.0 / (1.0 + np.exp(-lg))).astype(np.float32))
            if f < 4:
                (fd / "summary.json").write_text(json.dumps({"arm": "b_2ch_raw_disco", "family": "epart", "split": "2ch", "test_fold": f, "converged": True, "subsets": {"all_had_union": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}}, "had_met": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}}}}))
        # Fold 4 lacks summary.json -> rejected!
        assert resolve_latest_complete_fold_dir(arm_p, 4, require_converged=False) is None
        # Add converged=False summary.json to fold 4 -> rejected when require_converged=True, accepted when False
        (arm_p / "fold4" / "summary.json").write_text(json.dumps({"arm": "b_2ch_raw_disco", "family": "epart", "split": "2ch", "test_fold": 4, "converged": False, "subsets": {"all_had_union": {"converged": False, "prior_correction": {"offsets_list": [-1.0]}}, "had_met": {"converged": False, "prior_correction": {"offsets_list": [-1.0]}}}}))
        assert resolve_latest_complete_fold_dir(arm_p, 4, require_converged=True) is None
        assert resolve_latest_complete_fold_dir(arm_p, 4, require_converged=False) == arm_p / "fold4"
        # Fix fold 4 to converged=True and run phase1_agg then final agg -> separate outputs, zero overwrites, K=3 numeric!
        (arm_p / "fold4" / "summary.json").write_text(json.dumps({"arm": "b_2ch_raw_disco", "family": "epart", "split": "2ch", "test_fold": 4, "converged": True, "subsets": {"all_had_union": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}}, "had_met": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}}}}))
        old_argv = sys.argv
        try:
            sys.argv = ["stage2_aggregate.py", "--npz", str(npz10), "--stage2-root", str(t10), "--arms", "b_2ch_raw_disco", "--tag", "phase1", "--allow-partial-folds"]
            agg_main()
            p1_bytes = (t10 / "phase1_summary.json").read_bytes()
            sys.argv = ["stage2_aggregate.py", "--npz", str(npz10), "--stage2-root", str(t10), "--arms", "b_2ch_raw_disco", "--tag", "final", "--allow-partial-folds"]
            agg_main()
            assert (t10 / "phase1_summary.json").read_bytes() == p1_bytes
            assert (arm_p / "oof_merged_phase1.npz").is_file() and (arm_p / "oof_merged.npz").is_file()
            assert (arm_p / "aggregate_report_phase1.json").is_file() and (arm_p / "aggregate_report.json").is_file()
            fin_js = json.loads((t10 / "stage2_summary.json").read_text())
            assert fin_js["n_srs_per_category"] == 3
            row_2ch = fin_js["ranking"][0]
            assert row_2ch["primary_metric_name"] == "Z_2ch_K3x2_msd"
            assert row_2ch["Z_2ch_K3x2_msd"] is not None and math.isfinite(row_2ch["Z_2ch_K3x2_msd"]) and row_2ch["Z_2ch_K3x2_msd"] > 0.0
            assert row_2ch["Z_1ch_K3_msd"] is not None and math.isfinite(row_2ch["Z_1ch_K3_msd"]) and row_2ch["Z_1ch_K3_msd"] > 0.0
            assert row_2ch["gen_0lep_purity_mean"] is not None and 0.0 < float(row_2ch["gen_0lep_purity_mean"]) < 1.0
            assert row_2ch["gen_0lep_purity_1ch_K3"] is not None and 0.0 < float(row_2ch["gen_0lep_purity_1ch_K3"]) < 1.0
            for old_k in ("Z_2ch_K12_msd", "Z_2ch_K15_msd", "Z_union_K12_msd", "Z_union_K15_msd", "gen_0lep_purity_2ch_K15"):
                assert old_k not in row_2ch, f"Unexpected old K key in ranking row: {old_k}"
            rep_2ch = fin_js["arms"]["b_2ch_raw_disco"]
            assert "two_ch_K15_msd" not in rep_2ch and "two_ch_K15_mreg" not in rep_2ch
            assert 1 <= len(rep_2ch["two_ch_msd"]["all_had_union"]["srs"]) <= 3
            assert 1 <= len(rep_2ch["two_ch_msd"]["had_met_guarded"]["srs"]) <= 3
            assert 1 <= len(rep_2ch["union_msd"]["srs"]) <= 3
        finally:
            sys.argv = old_argv

    # R-12(c): CatBoost TailFPObjective(alpha=0.0) matches built-in Logloss
    rng_cb = np.random.default_rng(1212)
    X_cb = rng_cb.normal(size=(200, 12)).astype(np.float32)
    y_cb = (X_cb[:, 0] + 0.5 * X_cb[:, 1] > 0.0).astype(np.int64)
    w_cb = rng_cb.uniform(0.5, 2.0, 200)
    m_log = CatBoostClassifier(iterations=25, depth=3, learning_rate=0.1, random_seed=42, verbose=0)
    m_log.fit(X_cb, y_cb, sample_weight=w_cb)
    obj0, met0 = _make_catboost_tailfp_obj_and_metric(0.0)
    m_cus = CatBoostClassifier(iterations=25, depth=3, learning_rate=0.1, loss_function=obj0, eval_metric=met0, random_seed=42, verbose=0)
    m_cus.fit(X_cb, y_cb, sample_weight=w_cb)
    p_log = m_log.predict(X_cb, prediction_type="RawFormulaVal")
    p_cus = m_cus.predict(X_cb, prediction_type="RawFormulaVal")
    assert float(np.max(np.abs(p_log - p_cus))) < 1e-5, f"CatBoost alpha=0 mismatch: {np.max(np.abs(p_log - p_cus))}"
    print("[PASS] test_r01_r05_r06_r07_r08_r10_r12_round2_behaviors")


def test_walltime_placement_and_s06_cleanup() -> None:
    """Tests for S-01..S-03 walltime formula, S-05 CPU/GPU placement, and S-06 cleanup."""
    from stage2_blend_backend import _check_parent_prior_calibration
    from stage2_common import load_stage2_config
    from submit_stage2_prod import (
        CPU_PARTITIONS,
        GPU_EXCLUDE,
        GPU_PARTITION,
        MAX_WALLTIME_HOURS,
        MEASURED_RATE_TABLE,
        PROD_NICE,
        compute_walltime,
        create_code_snapshot,
        discover_stage2_snapshot_files,
        plan_phase_jobs,
        verify_code_snapshot,
    )

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")

    # 1. GBDT maximum-work formula: trials x (max_rounds + 2 * max_rounds) * sec_per_round * 1.5, capped at 336h assoc MaxWall
    assert MAX_WALLTIME_HOURS == 14 * 24
    xgb_hpo = dict(cfg["hpo_spaces"]["xgb"])
    wt_gbdt = compute_walltime(("xgb", "per_ch", "binary", "none"), hpo_cfg=xgb_hpo)
    rate_xgb = MEASURED_RATE_TABLE[("xgb", "per_ch", "binary", "none")]["sec_per_round"]
    expected_gbdt_h = len(xgb_hpo["trials"]) * (2500 + 2 * 2500) * rate_xgb / 3600.0
    assert abs(wt_gbdt["max_work_hours"] - expected_gbdt_h) < 1e-3
    assert wt_gbdt["wall_hours"] == min(MAX_WALLTIME_HOURS, math.ceil(expected_gbdt_h * 1.5))
    assert wt_gbdt["capped_at_max"] is False and wt_gbdt["cap_over_max_work_ratio"] is None

    wt_cls8 = compute_walltime(("xgb", "1ch", "cls8", "none"), hpo_cfg=xgb_hpo)
    assert wt_cls8["wall_hours"] == 100 and wt_cls8["time"] == "100:00:00"
    assert wt_cls8["capped_at_max"] is False
    assert wt_cls8["cap_over_max_work_ratio"] is None

    xgb_big = dict(xgb_hpo, max_rounds=10000)
    wt_big = compute_walltime(("xgb", "1ch", "cls8", "none"), hpo_cfg=xgb_big)
    assert wt_big["wall_hours"] == MAX_WALLTIME_HOURS and wt_big["capped_at_max"] is True
    assert wt_big["cap_over_max_work_ratio"] is not None
    assert abs(wt_big["cap_over_max_work_ratio"] - (336.0 / wt_big["max_work_hours"])) < 1e-3

    # 2. Neural max-work formula & S-01 (2ch + strat_disco evaluated explicitly, not shadowed by split == "2ch")
    ep_hpo = cfg["hpo_spaces"]["epart"]
    wt_2ch_d = compute_walltime(("epart", "2ch", "binary", "disco"), hpo_cfg=ep_hpo)
    wt_2ch_sd = compute_walltime(("epart", "2ch", "binary", "strat_disco"), hpo_cfg=ep_hpo)
    wt_1ch_sd = compute_walltime(("epart", "1ch", "binary", "strat_disco"), hpo_cfg=ep_hpo)
    assert wt_2ch_d["time"] == "14:00:00"
    assert wt_2ch_sd["time"] == "19:00:00"
    assert wt_1ch_sd["time"] == "23:00:00"
    assert wt_2ch_d["wall_hours"] < wt_2ch_sd["wall_hours"] < wt_1ch_sd["wall_hours"]

    # Verify full-retrain branch when hpo_train_fraction=1.0 vs 0.30
    wt_full = compute_walltime(
        ("epart", "2ch", "binary", "disco"),
        hpo_cfg=ep_hpo,
        arm_cfg={"hpo_train_fraction": 1.0},
    )
    assert wt_full["max_work_hours"] > wt_2ch_d["max_work_hours"]

    # 3. Aggregation & blend from the same compute_walltime function
    wt_p1_agg = compute_walltime(("aggregate", "phase1", "none", "none"), n_arms=25, n_folds=5)
    wt_fin_agg = compute_walltime(("aggregate", "final", "none", "none"), n_arms=27, n_folds=5)
    wt_blend = compute_walltime(("blend", "per_ch", "none", "none"), n_arms=1, n_folds=1)
    assert wt_p1_agg["time"] == "03:00:00" and wt_fin_agg["time"] == "03:00:00"
    assert wt_blend["time"] == "01:00:00"

    # 4. Missing rate key must raise KeyError
    for bad_key in (("epart", "3ch", "binary", "disco"), ("lgb", "1ch", "cls8", "none")):
        raised_k = False
        try:
            compute_walltime(bad_key, hpo_cfg=ep_hpo)
        except KeyError:
            raised_k = True
        assert raised_k, f"Expected KeyError for missing rate key {bad_key}"

    # 5. S-05 placement: 125 Phase-1 jobs, 75 GPU before 50 CPU, no CPU on GPU nodes, 3:4 expected-hours split
    jobs = plan_phase_jobs(cfg, "phase1")
    assert len(jobs) == 125
    gpu_jobs = [j for j in jobs if j["res"]["gres"] is not None]
    cpu_jobs = [j for j in jobs if j["res"]["gres"] is None]
    assert len(gpu_jobs) == 75 and len(cpu_jobs) == 50
    assert jobs[:75] == gpu_jobs and jobs[75:] == cpu_jobs
    # Fold-0 family/split representatives lead GPU list
    assert [(j["arm"], j["fold"]) for j in gpu_jobs[:4]] == [
        ("a_plr_tailfp_nodecor", 0),
        ("a_epart_tailfp_nodecor", 0),
        ("b_ref_1ch_raw_disco", 0),
        ("b_2ch_raw_disco", 0),
    ]
    for gj in gpu_jobs:
        assert gj["res"]["partition"] == GPU_PARTITION
        assert gj["res"]["exclude"] == GPU_EXCLUDE
        assert gj["res"]["mem"] == "14G"
        assert gj["res"]["gres"] == "gpu:1"
    tot_cpu_h = sum(j["res"]["walltime_info"]["expected_hours"] for j in cpu_jobs)
    f_cpu_h = sum(j["res"]["walltime_info"]["expected_hours"] for j in cpu_jobs if j["res"]["partition"] == "hammer-f")
    g_cpu_h = sum(j["res"]["walltime_info"]["expected_hours"] for j in cpu_jobs if j["res"]["partition"] == "hammer-g")
    assert abs((f_cpu_h / tot_cpu_h) - (3.0 / 7.0)) < 0.03
    assert abs((g_cpu_h / tot_cpu_h) - (4.0 / 7.0)) < 0.03
    tot_core_h = sum(j["res"]["walltime_info"]["expected_hours"] * j["res"]["cpus"] for j in cpu_jobs)
    f_core_h = sum(j["res"]["walltime_info"]["expected_hours"] * j["res"]["cpus"] for j in cpu_jobs if j["res"]["partition"] == "hammer-f")
    g_core_h = sum(j["res"]["walltime_info"]["expected_hours"] * j["res"]["cpus"] for j in cpu_jobs if j["res"]["partition"] == "hammer-g")
    assert abs((f_core_h / tot_core_h) - (3.0 / 7.0)) < 0.03
    assert abs((g_core_h / tot_core_h) - (4.0 / 7.0)) < 0.03
    for cj in cpu_jobs:
        part = cj["res"]["partition"]
        assert part in ("hammer-f", "hammer-g")
        assert cj["res"]["exclude"] == CPU_PARTITIONS[part]["exclude"]
        if part == "hammer-f":
            assert "hammer-f[000-012]" in cj["res"]["exclude"]
        if cj["arm"].endswith(("cls6", "cls8")):
            assert cj["res"]["cpus"] == 16
        else:
            assert cj["res"]["cpus"] == 4
        if cj["arm"].startswith("b_unified_xgb_tailfp_cls"):
            assert cj["res"]["mem"] == "28G"
        elif cj["arm"] == "b_unified_xgb_tailfp":
            assert cj["res"]["mem"] == "20G"
        else:
            assert cj["res"]["mem"] == "14G"

    # 6. S-06: _check_parent_prior_calibration uses _summary_is_converged (checks subset converged flags)
    with tempfile.TemporaryDirectory() as td_s6:
        fd_s6 = Path(td_s6) / "fold0"
        fd_s6.mkdir(parents=True)
        (fd_s6 / "summary.json").write_text(
            json.dumps(
                {
                    "arm": "g_test",
                    "family": "xgb",
                    "split": "2ch",
                    "target_mode": "binary",
                    "converged": True,
                    "subsets": {
                        "all_had_union": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}},
                        "had_met": {"converged": False, "prior_correction": {"offsets_list": [-1.0]}},
                    },
                }
            )
        )
        chk = _check_parent_prior_calibration(fd_s6)
        assert chk["calibrated"] is True
        assert chk["converged"] is False

    # 7. Feedback Round 1 & 2: immutable code snapshot + PROD_NICE == 10000 + zero /ml/ in generated scripts
    assert PROD_NICE == 10000
    cfg_p = Path(__file__).resolve().parent / "stage2_arms.yaml"
    snap_files = discover_stage2_snapshot_files(cfg_p)
    rel_set = {rel for _, rel in snap_files}
    expected_rels = {
        "event_part_v26.py",
        "features_v26.py",
        "locations.py",
        "metrics_and_sr_v26.py",
        "stage2_aggregate.py",
        "stage2_arms.yaml",
        "stage2_blend_backend.py",
        "stage2_common.py",
        "stage2_gbdt_backend.py",
        "stage2_neural_backend.py",
        "stage2_run_arm.py",
        "vvv/paths.py",
    }
    assert rel_set == expected_rels, f"Unexpected snapshot file set: {rel_set}"

    with tempfile.TemporaryDirectory() as td_sn:
        snap_dir = Path(td_sn) / "code_phase1"
        snap_info = create_code_snapshot(snap_dir, cfg_p)
        ver_info = verify_code_snapshot(snap_dir, check_source=True)
        assert ver_info["n_files"] == len(expected_rels)
        assert snap_info["manifest_sha256"] == ver_info["manifest_sha256"]
        manifest_lines = [ln for ln in (snap_dir / "MANIFEST.sha256").read_text().splitlines() if ln.strip()]
        assert len(manifest_lines) == len(expected_rels)
        for ln in manifest_lines:
            assert len(ln.split("  ")) == 3
        dup_raised = False
        try:
            create_code_snapshot(snap_dir, cfg_p)
        except FileExistsError:
            dup_raised = True
        assert dup_raised, "Expected FileExistsError on existing snapshot directory"

    for ph in ("phase1", "phase1nn", "phase1nn2", "phase1gbdt", "phase1_agg", "blend", "aggregate", "phase2", "phase2_blend", "supplementary"):
        ph_jobs = plan_phase_jobs(cfg, ph)
        assert len(ph_jobs) >= 1
        for pj in ph_jobs:
            sc = pj["script"]
            assert f"code_{ph}/" in sc, f"Missing snapshot path code_{ph}/ in {pj['job_name']}"
            assert f"#SBATCH --nice={PROD_NICE}" in sc, f"Missing --nice={PROD_NICE} in {pj['job_name']}"
            assert "/ml/" not in sc, f"Stray /ml/ reference in snapshot script {pj['job_name']}: {sc}"
    print("[PASS] test_walltime_placement_and_s06_cleanup")


def test_k3_rule_and_supplementary_controls() -> None:
    """Task 19 tests (a) K=3 single-source rule, (b) config validation, (c) supplementary exclusion, (d) --phase supplementary."""
    from copy import deepcopy
    import subprocess
    import sys
    import yaml

    from stage2_aggregate import (
        _primary_metric_for_arm,
        _select_winners_and_phase2,
        evaluate_arm,
        main as agg_main,
    )
    from stage2_common import get_arm_spec, get_n_srs_per_category, load_stage2_config
    from submit_stage2_prod import GPU_EXCLUDE, GPU_PARTITION, PROD_NICE, plan_phase_jobs

    cfg_path = Path(__file__).resolve().parent / "stage2_arms.yaml"
    cfg = load_stage2_config(cfg_path)
    assert get_n_srs_per_category(cfg) == 3

    # (a) Missing n_srs_per_category must fail loudly
    cfg_missing = deepcopy(cfg)
    cfg_missing["defaults"].pop("n_srs_per_category")
    raised_k = False
    try:
        get_n_srs_per_category(cfg_missing)
    except KeyError:
        raised_k = True
    assert raised_k, "Expected KeyError when defaults.n_srs_per_category is missing"

    # (b) Config validation for mask_fit_cone_pairs and supplementary_arms
    ref_spec = get_arm_spec(cfg, "b_ref_1ch_raw_disco")
    ctrl_spec = get_arm_spec(cfg, "b_1ch_raw_disco_conepairs_unmasked")
    assert ref_spec["mask_fit_cone_pairs"] is True and ref_spec["is_supplementary"] is False
    assert ctrl_spec["mask_fit_cone_pairs"] is False and ctrl_spec["is_supplementary"] is True
    assert ctrl_spec["control_of"] == "b_ref_1ch_raw_disco"
    assert ctrl_spec["ablation_dim"] == "supplementary_control"
    for bad_arm, fam_override in (("a_plr_tailfp_disco", None), ("a_ref_xgb_tailfp", None)):
        bad_cfg = deepcopy(cfg)
        bad_cfg["arms"][bad_arm]["mask_fit_cone_pairs"] = False
        raised_m = False
        try:
            get_arm_spec(bad_cfg, bad_arm)
        except ValueError:
            raised_m = True
        assert raised_m, f"Expected ValueError for mask_fit_cone_pairs=False on {bad_arm}"

    col_cfg = deepcopy(cfg)
    col_cfg["supplementary_arms"]["b_ref_1ch_raw_disco"] = deepcopy(cfg["supplementary_arms"]["b_1ch_raw_disco_conepairs_unmasked"])
    raised_c = False
    try:
        get_arm_spec(col_cfg, "b_ref_1ch_raw_disco")
    except ValueError:
        raised_c = True
    assert raised_c, "Expected ValueError on arm name collision between arms and supplementary_arms"

    # (c1) Direct _select_winners_and_phase2 exclusion even when control has highest primary_metric
    base_rows = []
    for aname, ac in cfg["arms"].items():
        base_rows.append({
            "arm": aname,
            "paradigm": ac["paradigm"],
            "ablation_dim": ac["ablation_dim"],
            "split": ac["split"],
            "primary_metric": 0.25 if aname == "b_ref_1ch_raw_disco" else 0.15,
            "primary_metric_mreg": 0.20,
            "union_auc": 0.90,
            "decor_native_msd": {"qcd_disco_pass_win": 0.02},
        })
    res_no_ctrl = _select_winners_and_phase2(base_rows, cfg)
    with_ctrl_rows = list(base_rows) + [{
        "arm": "b_1ch_raw_disco_conepairs_unmasked",
        "paradigm": "B",
        "ablation_dim": "supplementary_control",
        "split": "1ch",
        "primary_metric": 99.0,
        "primary_metric_mreg": 99.0,
        "union_auc": 0.9999,
        "decor_native_msd": {"qcd_disco_pass_win": 0.001},
    }]
    res_with_ctrl = _select_winners_and_phase2(with_ctrl_rows, cfg)
    assert res_no_ctrl == res_with_ctrl, "Supplementary arm leaked into _select_winners_and_phase2!"

    # (a) + (c2) End-to-end synthetic stage2_aggregate with configurable K and supplementary control
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "syn_k3.npz"
        d = _make_synthetic_dataset(npz_p, n_events=16000, n_tab=12, seed=202619, include_all_classes=False)
        n_ev = len(d["w"])
        rng = np.random.default_rng(202619)
        d["ch_id"] = ((np.arange(n_ev) // 5) % 5).astype(np.int8)
        d["is_mc"] = (rng.random(n_ev) >= 0.25).astype(np.int8)
        mc_m = d["is_mc"] == 1
        da_m = ~mc_m
        sig_draw = rng.random(n_ev) < 0.35
        d["proc_id"] = np.where(da_m, 6, np.where(sig_draw, 0, 5)).astype(np.int8)
        d["is_sig"] = (mc_m & (d["proc_id"] == 0)).astype(np.int8)
        d["is_qcd"] = (mc_m & (d["proc_id"] == 5)).astype(np.int8)
        d["gen_mult_bucket"] = np.full(n_ev, -1, dtype=np.int8)
        sig_idx = np.flatnonzero(d["is_sig"] == 1)
        d["gen_mult_bucket"][sig_idx] = np.array([0, 0, 1, 2, 3], dtype=np.int8)[np.arange(len(sig_idx)) % 5]
        d["fit_vsc"] = np.where(rng.random(n_ev) < 0.20, 0.05, 0.50).astype(np.float32)
        m_u = rng.random(n_ev)
        mc_m_vals = np.where(m_u < 0.55, 85.0, np.where(m_u < 0.775, 35.0, 190.0))
        da_m_vals = np.where(rng.random(n_ev) < 0.50, 35.0, 190.0)
        d["fit_msd"] = np.where(mc_m, mc_m_vals, da_m_vals).astype(np.float32)
        d["fit_mreg"] = np.where(mc_m, mc_m_vals, da_m_vals).astype(np.float32)
        d["inv_keep_prob"] = np.ones(n_ev, dtype=np.float64)
        d["w"] = np.where(d["is_sig"] == 1, 1.0, np.where(mc_m, 500.0, 1.0)).astype(np.float64)
        d["w_base"] = np.where(mc_m, 0.01, 1.0).astype(np.float64)
        np.savez(npz_p, **d)

        in_pool = (d["ch_id"] >= 0) & (d["ch_id"] <= 4)

        def _write_arm_preds(arm_name: str, logits: np.ndarray, split_m: str, *, folds_to_write: tuple[int, ...] = (0, 1, 2, 3, 4)) -> None:
            for f in folds_to_write:
                fd = tmp / arm_name / f"fold{f}"
                fd.mkdir(parents=True, exist_ok=True)
                ti = np.flatnonzero(in_pool & (d["fold"] == f))
                lg = logits[ti]
                np.savez(fd / "preds.npz", te_idx=ti, te_logit=lg, te_score=(1.0 / (1.0 + np.exp(-lg))).astype(np.float32))
                if split_m == "per_ch":
                    subs = {f"ch{c}": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}} for c in range(5)}
                elif split_m == "2ch":
                    subs = {
                        "all_had_union": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}},
                        "had_met": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}},
                    }
                else:
                    subs = {"union": {"converged": True, "prior_correction": {"offsets_list": [-1.0]}}}
                (fd / "summary.json").write_text(
                    json.dumps(
                        {
                            "arm": arm_name,
                            "family": "epart",
                            "split": split_m,
                            "test_fold": f,
                            "converged": True,
                            "subsets": subs,
                        }
                    )
                )

        lg_ref = np.where(d["is_sig"] == 1, rng.normal(2.2, 0.9, n_ev), np.where(mc_m, rng.normal(1.2, 1.2, n_ev), rng.uniform(1.0, 4.5, n_ev))).astype(np.float64)
        lg_2ch = np.where(d["is_sig"] == 1, rng.normal(2.5, 0.9, n_ev), np.where(mc_m, rng.normal(1.2, 1.2, n_ev), rng.uniform(1.0, 4.5, n_ev))).astype(np.float64)
        lg_ctrl = np.where(d["is_sig"] == 1, rng.normal(4.2, 0.8, n_ev), np.where(mc_m, rng.normal(0.8, 1.1, n_ev), rng.uniform(1.0, 4.5, n_ev))).astype(np.float64)

        _write_arm_preds("b_ref_1ch_raw_disco", lg_ref, "1ch")
        _write_arm_preds("b_2ch_raw_disco", lg_2ch, "2ch")
        _write_arm_preds("b_1ch_raw_disco_conepairs_unmasked", lg_ctrl, "1ch", folds_to_write=(0,))

        # Verify K=2 dynamic naming & SR count from config
        rep_k2 = evaluate_arm("b_2ch_raw_disco", tmp / "b_2ch_raw_disco", d, n_srs_per_category=2, arm_cfg=cfg["arms"]["b_2ch_raw_disco"], n_folds=5, output_tag="k2chk")
        pm_k2 = _primary_metric_for_arm(rep_k2, cfg["arms"]["b_2ch_raw_disco"], n_srs_per_category=2)
        assert pm_k2[0] == "Z_2ch_K2x2_msd" and pm_k2[1] is not None and pm_k2[1] > 0.0
        assert len(rep_k2["two_ch_msd"]["all_had_union"]["srs"]) <= 2
        assert len(rep_k2["two_ch_msd"]["had_met_guarded"]["srs"]) <= 2
        assert len(rep_k2["union_msd"]["srs"]) <= 2

        # Missing n_srs_per_category in YAML fails agg_main loudly
        bad_yaml = tmp / "bad_arms.yaml"
        bad_yaml.write_text(yaml.safe_dump(cfg_missing, sort_keys=False))
        old_argv = sys.argv
        try:
            sys.argv = ["stage2_aggregate.py", "--npz", str(npz_p), "--stage2-root", str(tmp), "--config", str(bad_yaml), "--arms", "b_ref_1ch_raw_disco"]
            raised_yaml = False
            try:
                agg_main()
            except KeyError:
                raised_yaml = True
            assert raised_yaml, "stage2_aggregate.main() must fail loudly on missing n_srs_per_category"

            # Incomplete supplementary arm (fold 0 only) must NOT block complete regular arms (5 folds, no --allow-partial-folds)
            sys.argv = [
                "stage2_aggregate.py",
                "--npz", str(npz_p),
                "--stage2-root", str(tmp),
                "--config", str(cfg_path),
                "--arms", "b_ref_1ch_raw_disco,b_2ch_raw_disco",
                "--out-json", str(tmp / "agg_inc_supp.json"),
                "--phase2-config-out", str(tmp / "p2_inc.yaml"),
            ]
            agg_main()
            inc_js = json.loads((tmp / "agg_inc_supp.json").read_text())
            assert inc_js["incomplete_supplementary_arms"] == [
                {"arm": "b_1ch_raw_disco_conepairs_unmasked", "folds_present": [0], "status": "incomplete"}
            ]
            assert inc_js["supplementary_controls"]["b_1ch_raw_disco_conepairs_unmasked"]["status"] == "incomplete"
            assert inc_js["supplementary_controls"]["b_1ch_raw_disco_conepairs_unmasked"]["control"] is None
            assert inc_js["supplementary_controls"]["b_1ch_raw_disco_conepairs_unmasked"]["reference"] is not None

            # Complete 5-fold supplementary arm (strongest metric) -> still excluded from ranking/winners/phase2, populates supplementary_controls
            _write_arm_preds("b_1ch_raw_disco_conepairs_unmasked", lg_ctrl, "1ch", folds_to_write=(1, 2, 3, 4))
            reg_arms_only = ["b_ref_1ch_raw_disco", "b_2ch_raw_disco"]
            sys.argv = [
                "stage2_aggregate.py",
                "--npz", str(npz_p),
                "--stage2-root", str(tmp),
                "--config", str(cfg_path),
                "--arms", ",".join(reg_arms_only),
                "--out-json", str(tmp / "agg_full_supp.json"),
                "--phase2-config-out", str(tmp / "p2_full.yaml"),
            ]
            agg_main()
            full_js = json.loads((tmp / "agg_full_supp.json").read_text())
            assert full_js["incomplete_supplementary_arms"] == []
            assert {r["arm"] for r in full_js["ranking"]} == set(reg_arms_only)
            assert "b_1ch_raw_disco_conepairs_unmasked" not in full_js["arms"]
            assert "b_1ch_raw_disco_conepairs_unmasked" not in json.dumps(full_js["per_dimension_winners"])
            assert "b_1ch_raw_disco_conepairs_unmasked" not in json.dumps(full_js["categories_222_a2"])
            assert "b_1ch_raw_disco_conepairs_unmasked" not in json.dumps(full_js["recommended_blend_parents"])
            p2_txt = (tmp / "p2_full.yaml").read_text()
            assert "b_1ch_raw_disco_conepairs_unmasked" not in p2_txt and "supplementary_arms" not in p2_txt
            sc_entry = full_js["supplementary_controls"]["b_1ch_raw_disco_conepairs_unmasked"]
            assert sc_entry["status"] == "complete"
            assert sc_entry["control"]["primary_metric_name"] == "Z_1ch_K3_msd"
            assert sc_entry["control"]["primary_metric_msd"] > sc_entry["reference"]["primary_metric_msd"]
            diff_d = sc_entry["diff_control_minus_reference"]
            assert abs(diff_d["primary_metric_msd"] - (sc_entry["control"]["primary_metric_msd"] - sc_entry["reference"]["primary_metric_msd"])) < 1e-5
            assert abs(diff_d["union_auc"] - (sc_entry["control"]["union_auc"] - sc_entry["reference"]["union_auc"])) < 1e-5
            assert "qcd_disco_pass_win" in diff_d["decorrelation_msd"] and "qcd_jsd_5pct_fail_near" in diff_d["decorrelation_msd"]
            assert diff_d["gen_0lep_purity_msd"] is not None
        finally:
            sys.argv = old_argv

    # (d) --phase supplementary walltime, job count, snapshot isolation & dry-run
    assert len(plan_phase_jobs(cfg, "phase1")) == 125
    supp_jobs = plan_phase_jobs(cfg, "supplementary")
    assert len(supp_jobs) == 5
    for f_i, sj in enumerate(supp_jobs):
        assert sj["arm"] == "b_1ch_raw_disco_conepairs_unmasked"
        assert sj["fold"] == f_i
        assert sj["res"]["partition"] == GPU_PARTITION
        assert sj["res"]["exclude"] == GPU_EXCLUDE
        assert sj["res"]["gres"] == "gpu:1"
        assert sj["res"]["mem"] == "14G"
        assert sj["res"]["time"] == "19:00:00"
        assert sj["res"]["walltime_info"]["key"] == ("epart", "1ch", "binary", "disco")
        assert "code_supplementary/" in sj["script"]
        assert f"#SBATCH --nice={PROD_NICE}" in sj["script"]
        assert "/ml/" not in sj["script"]

    dry = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "submit_stage2_prod.py"), "--phase", "supplementary", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY-RUN] Total planned jobs for supplementary: 5" in dry.stdout
    assert "code_supplementary/" in dry.stdout
    print("[PASS] test_k3_rule_and_supplementary_controls")


def test_epart_mask_flag_parity_unmasked_and_loader() -> None:
    """Task 19 tests for EventParTV26 mask_fit_cone_pairs flag, bitwise parity vs backup, and stage34 loader."""
    import importlib.machinery
    import importlib.util
    import sys
    import jax
    import jax.numpy as jnp

    from event_part_v26 import EventParTV26
    from stage2_common import get_arm_spec, load_stage2_config
    from stage2_neural_backend import run_neural_fold

    ml_dir = Path(__file__).resolve().parent
    work_dir = ml_dir.parent
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))
    from stage34.model_loader import load_arm_fold_predictor

    # 1. Missing mask_fit_cone_pairs must raise TypeError (no silent default)
    raised_req = False
    try:
        EventParTV26(key=jax.random.PRNGKey(0))
    except TypeError:
        raised_req = True
    assert raised_req, "EventParTV26 must require mask_fit_cone_pairs without a silent default"

    # 2. Load pre-Task-19 backup and verify exact bit-for-bit parity (max abs diff == 0.0) when mask_fit_cone_pairs=True
    bak_cands = sorted(
        (DATA_DIR / "ml").glob("event_part_v26.py.bak_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    pre_bak = None
    for bp in bak_cands:
        txt = bp.read_text()
        if "both_in_fit_cone_44" in txt and "mask_fit_cone_pairs" not in txt:
            pre_bak = bp
            break
    assert pre_bak is not None, "Could not find pre-Task-19 event_part_v26.py backup with hard-coded F-G2a-05 mask"
    loader = importlib.machinery.SourceFileLoader("event_part_v26_pre_t19", str(pre_bak))
    spec_mod = importlib.util.spec_from_loader("event_part_v26_pre_t19", loader)
    assert spec_mod is not None and spec_mod.loader is not None
    pre_mod = importlib.util.module_from_spec(spec_mod)
    sys.modules["event_part_v26_pre_t19"] = pre_mod
    try:
        spec_mod.loader.exec_module(pre_mod)

        rng = np.random.default_rng(1901)
        b = 8
        tok8 = rng.normal(0.0, 0.5, (b, 4, 29)).astype(np.float32)
        tok8[:, :, 0] = rng.uniform(5.2, 6.4, (b, 4)).astype(np.float32)
        tok8[:, 1, 1] = 0.25
        tok8[:, 1, 2] = 0.50
        m8 = np.array([[1, 1, 1, 0]] * b, dtype=np.float32)
        is_fit8 = np.array([[0, 1, 0, 0]] * b, dtype=np.float32)
        tok4 = rng.normal(0.0, 0.5, (b, 10, 9)).astype(np.float32)
        tok4[:, :, 0] = rng.uniform(3.4, 5.0, (b, 10)).astype(np.float32)
        tok4[:, 0, 1], tok4[:, 0, 2] = 0.35, 0.60  # inside fit cone (dR < 0.8)
        tok4[:, 1, 1], tok4[:, 1, 2] = 0.15, 0.40  # inside fit cone (dR < 0.8)
        tok4[:, 2, 1], tok4[:, 2, 2] = -1.20, -1.50  # outside fit cone
        tok4[:, 3, 1], tok4[:, 3, 2] = 1.60, -2.00  # outside fit cone
        m4 = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]] * b, dtype=np.float32)
        ctx = rng.normal(0.0, 1.0, (b, 12)).astype(np.float32)
        ctx[:, 4] = -1.75
        met_phi = rng.uniform(-np.pi, np.pi, b).astype(np.float32)
        met_pt = rng.uniform(30.0, 350.0, b).astype(np.float32)

        for nc in (1, 6, 8):
            key = jax.random.PRNGKey(nc + 90)
            m_old = pre_mod.EventParTV26(f8_in_dim=29, f4_in_dim=8, ctx_dim=12, n_classes=nc, key=key)
            m_masked = EventParTV26(f8_in_dim=29, f4_in_dim=8, ctx_dim=12, n_classes=nc, mask_fit_cone_pairs=True, key=key)
            m_unmasked = EventParTV26(f8_in_dim=29, f4_in_dim=8, ctx_dim=12, n_classes=nc, mask_fit_cone_pairs=False, key=key)

            out_old = jax.vmap(m_old)(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, met_pt)
            out_masked = jax.vmap(m_masked)(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, met_pt)
            out_unmasked = jax.vmap(m_unmasked)(tok8, m8, is_fit8, tok4, m4, ctx, met_phi, met_pt)
            assert float(jnp.max(jnp.abs(out_old - out_masked))) == 0.0, f"Bitwise parity failed for n_classes={nc}"
            assert float(jnp.max(jnp.abs(out_masked - out_unmasked))) > 1e-5, f"Unmasked output did not differ for n_classes={nc}"

            pb_m = m_masked._pair_bias_15(
                jnp.asarray(tok8[0]), jnp.asarray(m8[0]), jnp.asarray(is_fit8[0]),
                jnp.asarray(tok4[0]), jnp.asarray(m4[0]), jnp.asarray(met_pt[0]), jnp.asarray(met_phi[0]),
            )
            pb_u = m_unmasked._pair_bias_15(
                jnp.asarray(tok8[0]), jnp.asarray(m8[0]), jnp.asarray(is_fit8[0]),
                jnp.asarray(tok4[0]), jnp.asarray(m4[0]), jnp.asarray(met_pt[0]), jnp.asarray(met_phi[0]),
            )
            t44_only = m_unmasked.pair_mlp2(jax.nn.gelu(m_unmasked.pair_mlp1(jnp.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.float32))))
            assert float(jnp.max(jnp.abs(pb_m[:, 4, 5] - t44_only))) < 1e-5
            assert float(jnp.max(jnp.abs(pb_u[:, 4, 5] - t44_only))) > 1e-3, "Unmasked in-cone pair (4,5) lacked kinematic features!"
            assert float(jnp.max(jnp.abs(pb_m[:, 6, 7] - pb_u[:, 6, 7]))) == 0.0, "Out-of-cone pair (6,7) changed unexpectedly!"
    finally:
        sys.modules.pop("event_part_v26_pre_t19", None)

    # 3. Config -> run_neural_fold -> summary.json -> stage34/model_loader round-trip (including absent-key fallback == True)
    cfg = load_stage2_config(ml_dir / "stage2_arms.yaml")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "mask_rt.npz"
        d = _make_synthetic_dataset(npz_p, n_events=600, n_tab=24, seed=1902, include_all_classes=False)
        # Put AK4 slots 0 & 1 inside fit cone (AK8 slot 1) so masked vs unmasked predictions differ
        d["tok8"][:, 1, 1], d["tok8"][:, 1, 2] = 0.25, 0.50
        d["tok4"][:, 0, 1], d["tok4"][:, 0, 2] = 0.35, 0.60
        d["tok4"][:, 1, 1], d["tok4"][:, 1, 2] = 0.15, 0.40
        np.savez(npz_p, **d)

        spec_ref = get_arm_spec(cfg, "b_ref_1ch_raw_disco")
        spec_ctrl = get_arm_spec(cfg, "b_1ch_raw_disco_conepairs_unmasked")
        s_ref = run_neural_fold(
            spec_ref, npz_path=npz_p, out_root=tmp, test_fold=0,
            hpo_trials=1, max_epochs_override=2, steps_per_epoch_override=3, batch_size_override=32,
            allow_cap_hit=True, smoke=True,
        )
        s_ctrl = run_neural_fold(
            spec_ctrl, npz_path=npz_p, out_root=tmp, test_fold=0,
            hpo_trials=1, max_epochs_override=2, steps_per_epoch_override=3, batch_size_override=32,
            allow_cap_hit=True, smoke=True,
        )
        assert s_ref["mask_fit_cone_pairs"] is True
        assert s_ctrl["mask_fit_cone_pairs"] is False

        # PLR with mask_fit_cone_pairs=False must raise ValueError inside run_neural_fold
        spec_plr_bad = get_arm_spec(cfg, "a_plr_tailfp_disco")
        spec_plr_bad["mask_fit_cone_pairs"] = False
        raised_pb = False
        try:
            run_neural_fold(
                spec_plr_bad, npz_path=npz_p, out_root=tmp, test_fold=0,
                hpo_trials=1, max_epochs_override=1, steps_per_epoch_override=1, batch_size_override=32,
                allow_cap_hit=True, smoke=True,
            )
        except ValueError:
            raised_pb = True
        assert raised_pb, "Expected ValueError when mask_fit_cone_pairs=False on PLR"

        with np.load(tmp / "b_ref_1ch_raw_disco" / "fold0" / "preds.npz") as pr, np.load(
            tmp / "b_1ch_raw_disco_conepairs_unmasked" / "fold0" / "preds.npz"
        ) as pc:
            assert float(np.max(np.abs(pr["te_logit"] - pc["te_logit"]))) > 1e-6

        with load_arm_fold_predictor(tmp / "b_ref_1ch_raw_disco", 0, require_converged=False, allow_cpu_neural=True) as p_ref:
            assert p_ref.subsets["union"]["model"].mask_fit_cone_pairs is True
        with load_arm_fold_predictor(tmp / "b_1ch_raw_disco_conepairs_unmasked", 0, require_converged=False, allow_cpu_neural=True) as p_ctrl:
            assert p_ctrl.subsets["union"]["model"].mask_fit_cone_pairs is False

        # Legacy summary.json without mask_fit_cone_pairs must load as True
        leg_dir = tmp / "legacy_masked" / "fold0"
        (leg_dir / "ckpts").mkdir(parents=True)
        for fn in ("preds.npz",):
            (leg_dir / fn).write_bytes((tmp / "b_ref_1ch_raw_disco" / "fold0" / fn).read_bytes())
        for fn in ("union.eqx", "union_norm.npz"):
            (leg_dir / "ckpts" / fn).write_bytes((tmp / "b_ref_1ch_raw_disco" / "fold0" / "ckpts" / fn).read_bytes())
        leg_sum = json.loads((tmp / "b_ref_1ch_raw_disco" / "fold0" / "summary.json").read_text())
        leg_sum.pop("mask_fit_cone_pairs", None)
        leg_sum["subsets"]["union"]["ckpt_path"] = str(leg_dir / "ckpts" / "union.eqx")
        leg_sum["subsets"]["union"]["norm_path"] = str(leg_dir / "ckpts" / "union_norm.npz")
        (leg_dir / "summary.json").write_text(json.dumps(leg_sum))
        with load_arm_fold_predictor(tmp / "legacy_masked", 0, require_converged=False, allow_cpu_neural=True) as p_leg:
            assert p_leg.subsets["union"]["model"].mask_fit_cone_pairs is True
    print("[PASS] test_epart_mask_flag_parity_unmasked_and_loader")


def test_t21_config_validation_and_phase1nn_folds() -> None:
    """Task 21 & 26 tests for strict Option-C neural recipe validation and --phase phase1nn2 --folds 0."""
    from copy import deepcopy
    import subprocess
    import sys

    from stage2_common import get_arm_spec, load_stage2_config
    from submit_stage2_prod import GPU_EXCLUDE, GPU_PARTITION, PROD_NICE, parse_folds_arg, plan_phase_jobs

    cfg_p = Path(__file__).resolve().parent / "stage2_arms.yaml"
    cfg = load_stage2_config(cfg_p)

    req_keys = (
        "max_epochs",
        "patience",
        "early_stop_rel_delta",
        "batch_size",
        "hpo_train_fraction",
        "tail_alpha_ref",
        "lr_schedule",
        "warmup_epochs",
        "cosine_epochs",
        "lr_floor_ratio",
        "lr_floor_tail_epochs",
        "dropout",
        "sampler",
        "weight_transform",
        "stop_metric",
        "ema_alpha",
        "min_ckpt_epoch",
        "min_early_stop_epoch",
        "decor_guard_factor",
        "decor_guard_nsigma",
        "decor_ref_epochs",
        "decor_guard_boot_n",
    )
    for fam, arm_name in (("plr", "a_plr_tailfp_nodecor"), ("epart", "b_ref_1ch_raw_disco")):
        sp = get_arm_spec(cfg, arm_name)
        assert sp["hpo"]["max_epochs"] == 40
        assert sp["hpo"]["patience"] == 10
        assert sp["hpo"]["lr_schedule"] == "warmup_cosine"
        assert sp["hpo"]["cosine_epochs"] == 36
        assert sp["hpo"]["lr_floor_tail_epochs"] == 3
        assert sp["hpo"]["sampler"] == "weighted_replace"
        assert sp["hpo"]["weight_transform"] == "raw"
        assert sp["hpo"]["stop_metric"] == "ema05_pw_eff_1e3_guarded"
        assert float(sp["hpo"]["ema_alpha"]) == 0.5
        assert int(sp["hpo"]["min_ckpt_epoch"]) == 4
        assert int(sp["hpo"]["min_early_stop_epoch"]) == 20
        assert float(sp["hpo"]["decor_guard_factor"]) == 2.0
        assert float(sp["hpo"]["decor_guard_nsigma"]) == 3.0
        assert int(sp["hpo"]["decor_ref_epochs"]) == 3
        assert int(sp["hpo"]["decor_guard_boot_n"]) == 200
        if fam == "plr":
            assert float(sp["hpo"]["dropout"]) == 0.35
            assert float(sp["hpo"]["freq_scale"]) == 0.03
        else:
            assert float(sp["hpo"]["dropout"]) == 0.2

        for rk in req_keys + (("freq_scale",) if fam == "plr" else ()):
            bad = deepcopy(cfg)
            bad["hpo_spaces"][fam].pop(rk)
            raised = False
            try:
                get_arm_spec(bad, arm_name)
            except KeyError:
                raised = True
            assert raised, f"Missing {fam}.{rk} must raise KeyError"

        for leg_k in ("lr_plateau_factor", "lr_plateau_patience", "decor_guard_floor", "auto_extend_epochs"):
            bad_l = deepcopy(cfg)
            bad_l["hpo_spaces"][fam][leg_k] = 0.5
            raised_l = False
            try:
                get_arm_spec(bad_l, arm_name)
            except ValueError:
                raised_l = True
            assert raised_l, f"Legacy key {fam}.{leg_k} must raise ValueError"

        for bkey, bval in (
            ("lr_schedule", "plateau"),
            ("sampler", "epoch_pass_weighted"),
            ("weight_transform", "cap_pw"),
            ("stop_metric", "pw_eff_1e3_guarded"),
            ("cosine_epochs", 10),
            ("decor_guard_factor", 0.9),
            ("decor_guard_nsigma", -0.1),
            ("decor_guard_boot_n", 5),
            ("dropout", 1.0),
        ):
            bad_v = deepcopy(cfg)
            bad_v["hpo_spaces"][fam][bkey] = bval
            raised_v = False
            try:
                get_arm_spec(bad_v, arm_name)
            except ValueError:
                raised_v = True
            assert raised_v, f"Invalid {fam}.{bkey}={bval!r} must raise ValueError"

        bad_tr = deepcopy(cfg)
        bad_tr["hpo_spaces"][fam]["trials"][0].pop("weight_decay")
        raised_t = False
        try:
            get_arm_spec(bad_tr, arm_name)
        except KeyError:
            raised_t = True
        assert raised_t, f"Missing trial weight_decay in {fam} must raise KeyError"

    assert parse_folds_arg(None, 5) == [0, 1, 2, 3, 4]
    assert parse_folds_arg("0", 5) == [0]
    assert parse_folds_arg("0,2", 5) == [0, 2]
    for bad_f in ("5", "-1", ","):
        raised_f = False
        try:
            parse_folds_arg(bad_f, 5)
        except ValueError:
            raised_f = True
        assert raised_f, f"Invalid folds={bad_f!r} must raise ValueError"

    p1nn2 = plan_phase_jobs(cfg, "phase1nn2", folds=[0])
    assert len(p1nn2) == 16
    assert {j["arm"] for j in p1nn2} >= {"a_plr_tailfp_nodecor", "b_ref_1ch_raw_disco", "b_1ch_raw_disco_conepairs_unmasked"}
    for j in p1nn2:
        assert j["fold"] == 0
        assert j["res"]["partition"] == GPU_PARTITION
        assert j["res"]["exclude"] == GPU_EXCLUDE
        assert j["res"]["gres"] == "gpu:1"
        assert "code_phase1nn2/" in j["script"]
        assert f"#SBATCH --nice={PROD_NICE}" in j["script"]
        assert "/ml/" not in j["script"]

    dry_1nn2 = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent / "submit_stage2_prod.py"), "--phase", "phase1nn2", "--folds", "0", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY-RUN] Total planned jobs for phase1nn2: 16" in dry_1nn2.stdout
    assert "b_1ch_raw_disco_conepairs_unmasked" in dry_1nn2.stdout
    assert "code_phase1nn2/" in dry_1nn2.stdout
    print("[PASS] test_t21_config_validation_and_phase1nn_folds")


def test_t21_neural_recipe_schedule_dropout_sampler_decor_and_stopping() -> None:
    """Task 21 & 26 tests: warmup_cosine LR, PLRNet freq_scale/proj-dropout & stage34 loader parity, noise-adaptive DisCo guard & EMA05 stopping."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    from event_part_v26 import EventParTV26
    from features_v26 import build_target_labels
    from stage2_common import compute_prior_log_offsets, get_arm_spec, load_stage2_config, normalize_training_weights
    import stage2_neural_backend as nb

    # 1. WarmupCosineLRSchedule values (linear warmup 0.05->1.0, step-wise cosine decay, exact 3-epoch floor tail)
    sched = nb.WarmupCosineLRSchedule(
        peak_lr=1.5e-4, warmup_epochs=1, cosine_epochs=36, steps_per_epoch=4, lr_floor_ratio=0.01,
    )
    assert abs(sched.lr_for_step(1, 0) - 1.5e-4 * (0.05 + 0.95 * 0.25)) < 1e-12
    assert abs(sched.lr_for_step(1, 3) - 1.5e-4) < 1e-12
    assert abs(sched.lr_for_step(2, 0) - 1.5e-4) < 1e-12
    assert abs(sched.lr_for_step(20, 0) - 0.5 * (1.5e-4 + 1.5e-6)) < 1e-12
    for ep in (38, 39, 40):
        assert abs(sched.lr_for_step(ep, 0) - 1.5e-6) < 1e-12
        assert abs(sched.lr_for_step(ep, 3) - 1.5e-6) < 1e-12

    # 2. PLRNet freq_scale + proj & block dropout active in training, off & zero-edit model_loader compatible at inference
    k_init = jax.random.PRNGKey(2101)
    k_a, k_b = jax.random.PRNGKey(11), jax.random.PRNGKey(22)
    x_tab = jnp.ones((12,), dtype=jnp.float32) * 0.7
    p0 = nb.PLRNet(in_dim=12, n_classes=1, n_freq=4, width=32, n_blocks=2, freq_scale=0.03, dropout=0.0, key=k_init)
    p2 = nb.PLRNet(in_dim=12, n_classes=1, n_freq=4, width=32, n_blocks=2, freq_scale=0.03, dropout=0.35, key=k_init)
    p_hi = nb.PLRNet(in_dim=12, n_classes=1, n_freq=4, width=32, n_blocks=2, freq_scale=0.5, dropout=0.35, key=k_init)
    assert float(jnp.std(p2.freqs)) < 0.1 * float(jnp.std(p_hi.freqs))
    p_noblock = nb.PLRNet(in_dim=12, n_classes=1, n_freq=4, width=32, n_blocks=0, freq_scale=0.03, dropout=0.35, key=k_init)
    assert float(jnp.abs(p_noblock(x_tab, key=k_a, inference=False) - p_noblock(x_tab, key=k_b, inference=False))) > 1e-5
    assert float(jnp.abs(p2(x_tab, key=k_a, inference=False) - p2(x_tab, key=k_b, inference=False))) > 1e-5
    assert float(jnp.abs(p2(x_tab, inference=True) - p2(x_tab, inference=True))) == 0.0
    assert float(jnp.abs(p2(x_tab, inference=True) - p0(x_tab, inference=True))) == 0.0
    with tempfile.TemporaryDirectory() as td_rt:
        eqx.tree_serialise_leaves(Path(td_rt) / "m.eqx", p2)
        skel_loader = nb.PLRNet(in_dim=12, n_classes=1, n_freq=4, width=32, n_blocks=2, key=jax.random.PRNGKey(0))
        loaded_m = eqx.tree_deserialise_leaves(Path(td_rt) / "m.eqx", skel_loader)
        assert float(jnp.abs(loaded_m(x_tab, inference=True) - p2(x_tab, inference=True))) == 0.0
    assert float(jnp.abs(p2(x_tab, key=k_a, inference=False) - p2(x_tab, key=k_b, inference=False))) > 1e-5
    assert float(jnp.abs(p2(x_tab, inference=True) - p2(x_tab, inference=True))) == 0.0
    assert float(jnp.abs(p2(x_tab, inference=True) - p0(x_tab, inference=True))) == 0.0
    raised_pk = False
    try:
        p2(x_tab, inference=False)
    except ValueError:
        raised_pk = True
    assert raised_pk, "PLRNet(dropout>0, inference=False) without key must raise ValueError"

    rng = np.random.default_rng(2102)
    t8 = jnp.asarray(rng.normal(0.0, 0.5, (4, 29)).astype(np.float32))
    tm8 = jnp.array([1, 1, 1, 0], dtype=jnp.float32)
    tf8 = jnp.array([0, 1, 0, 0], dtype=jnp.float32)
    t4 = jnp.asarray(rng.normal(0.0, 0.5, (10, 9)).astype(np.float32))
    tm4 = jnp.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=jnp.float32)
    ctx_v = jnp.asarray(rng.normal(0.0, 0.5, (12,)).astype(np.float32))
    ep0 = EventParTV26(
        f8_in_dim=29, f4_in_dim=8, ctx_dim=12, n_classes=1, d_model=32, n_heads=4, n_layers=2,
        mask_fit_cone_pairs=True, dropout=0.0, key=k_init,
    )
    ep2 = EventParTV26(
        f8_in_dim=29, f4_in_dim=8, ctx_dim=12, n_classes=1, d_model=32, n_heads=4, n_layers=2,
        mask_fit_cone_pairs=True, dropout=0.2, key=k_init,
    )
    o_ta = ep2(t8, tm8, tf8, t4, tm4, ctx_v, jnp.float32(0.1), jnp.float32(100.0), key=k_a, inference=False)
    o_tb = ep2(t8, tm8, tf8, t4, tm4, ctx_v, jnp.float32(0.1), jnp.float32(100.0), key=k_b, inference=False)
    assert float(jnp.abs(o_ta - o_tb)) > 1e-5
    o_i1 = ep2(t8, tm8, tf8, t4, tm4, ctx_v, jnp.float32(0.1), jnp.float32(100.0), inference=True)
    o_i2 = ep2(t8, tm8, tf8, t4, tm4, ctx_v, jnp.float32(0.1), jnp.float32(100.0), inference=True)
    o_z0 = ep0(t8, tm8, tf8, t4, tm4, ctx_v, jnp.float32(0.1), jnp.float32(100.0), inference=True)
    assert float(jnp.abs(o_i1 - o_i2)) == 0.0 and float(jnp.abs(o_i1 - o_z0)) == 0.0

    # 3. weighted_replace sampler expectation equals exact class-balanced weighted mean (<= 1e-6)
    y_toy = np.array([1, 1, 1, 0, 0, 0], dtype=np.int64)
    w_toy = np.array([1.0, 2.0, 7.0, 1.0, 3.0, 16.0], dtype=np.float64)
    wn_toy, _ = normalize_training_weights(y_toy, w_toy, target_mode="binary")
    losses_toy = np.array([0.2, 0.5, 1.1, 0.3, 0.8, 2.4], dtype=np.float64)
    exact_mean = float(np.sum(wn_toy * losses_toy) / np.sum(wn_toy))
    tr_idx_toy = np.arange(6, dtype=np.int64)
    pools_toy = nb._build_sampler_pools(tr_idx_toy, y_toy, wn_toy, "binary")
    sig_p = pools_toy["sig_pools"][0][1]
    sig_prob = np.diff(np.concatenate([[0.0], pools_toy["sig_pools"][0][2]]))
    bkg_p = pools_toy["bkg_pools"][0][1]
    bkg_prob = np.diff(np.concatenate([[0.0], pools_toy["bkg_pools"][0][2]]))
    ana_expect = 0.5 * float(np.sum(sig_prob * losses_toy[sig_p])) + 0.5 * float(np.sum(bkg_prob * losses_toy[bkg_p]))
    assert abs(ana_expect - exact_mean) < 1e-12
    rng_s = np.random.default_rng(2103)
    mc_vals = []
    for _ in range(4000):
        bi, bw = nb._sample_stratified_batch(rng_s, pools_toy, 64)
        mc_vals.append(float(np.sum(losses_toy[bi] * bw) / np.sum(bw)))
    assert abs(float(np.mean(mc_vals)) - exact_mean) < 0.01

    # 4. Decorrelation region mask stays fit_vsc >= 0.01 (Pass + Fail_near, excluding Fail_far) for train and val
    m_idx = np.arange(6, dtype=np.int64)
    is_q_m = np.ones(6, dtype=np.int8)
    vsc_m = np.array([0.50, 0.05, 0.005, 0.50, 0.05, 0.05], dtype=np.float32)
    msd_m = np.array([85.0, 180.0, 90.0, 260.0, 15.0, 100.0], dtype=np.float32)
    ch_m = np.array([0, 2, 0, 0, 0, 1], dtype=np.int8)
    w_m = np.array([10.0, 20.0, 500.0, 30.0, 40.0, 15.0], dtype=np.float64)
    d_pool = nb._build_qcd_decor_pool(m_idx, is_q_m, vsc_m, msd_m, w_m, 20.0, 250.0)
    assert d_pool is not None and list(d_pool[0]) == [0, 1, 5]
    s_pools = nb._build_qcd_strat_pools(m_idx, is_q_m, vsc_m, msd_m, ch_m, w_m, 20.0, 250.0)
    assert sorted(int(idx[0]) for _, idx, _, _ in s_pools) == [0, 1, 5]
    v_loc, _ = nb._build_val_decor_sample(
        m_idx, np.ones(6), w_m, is_q_m, vsc_m, msd_m, ch_m,
        decor_mode="disco", mass_min_gev=20.0, mass_max_gev=250.0, seed=1,
    )
    assert list(v_loc) == [0, 1, 5]

    # 5. Dedicated DisCo minibatch activity (==1.0 on extreme skew), <0.99 RuntimeError, summary.json & guard invariant
    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "t21_full.npz"
        d = _make_synthetic_dataset(npz_p, n_events=900, n_tab=24, seed=2105, include_all_classes=False)
        q_rows = np.flatnonzero((d["is_mc"] == 1) & (d["is_qcd"] == 1) & (d["fit_vsc"] >= 0.01))
        d["w"][q_rows[:5]] = 1e5
        np.savez(npz_p, **d)

        spec = get_arm_spec(cfg, "b_ref_1ch_raw_disco")
        s_dec = nb.run_neural_fold(
            spec, npz_path=npz_p, out_root=tmp / "dec_ok", test_fold=0,
            hpo_trials=1, max_epochs_override=6, steps_per_epoch_override=4, batch_size_override=32,
            allow_cap_hit=True, smoke=True,
        )
        assert s_dec["training_recipe"]["sampler"] == "weighted_replace"
        assert s_dec["training_recipe"]["stop_metric"] == "ema05_pw_eff_1e3_guarded"
        assert float(s_dec["training_recipe"]["decor_guard_factor"]) == 2.0
        assert float(s_dec["training_recipe"]["decor_guard_nsigma"]) == 3.0
        assert int(s_dec["training_recipe"]["decor_guard_boot_n"]) == 200
        assert "fit_vsc >= 0.10" in s_dec["region_definitions"]["pass_win"]
        assert "fit_vsc >= 0.01" in s_dec["region_definitions"]["decorrelation_qcd"]
        sub_u = s_dec["subsets"]["union"]
        assert sub_u["min_post_warmup_disco_active_frac"] == 1.0
        assert sub_u["decor_ref"] is not None and sub_u["decor_sigma_ref"] is not None
        exp_lim = max(2.0 * sub_u["decor_ref"], sub_u["decor_ref"] + 3.0 * sub_u["decor_sigma_ref"])
        assert abs(sub_u["decor_guard_limit"] - exp_lim) <= 5e-6
        assert sub_u["best_val_dec"] <= sub_u["best_decor_guard_limit"]
        assert sub_u["best_epoch"] >= 4
        assert sub_u["best_ema05_pw_eff_1e3"] is not None
        assert "convergence_reasons" in s_dec and "union" in s_dec["convergence_reasons"]
        assert "convergence_reason" in sub_u and "lr_floor_epochs" in sub_u
        assert "best_pw_metrics" in sub_u and "val_selection_pass_win" in sub_u
        assert "val_selection_fail_near" in sub_u and "val_qcd_decorrelation" in sub_u
        hist_u = sub_u["hpo_trials"][0]["history"]
        assert len(hist_u) == 6 and all(r["disco_active_frac"] >= 0.99 for r in hist_u)
        assert all(("pw_eff_1e3" in r and "fn_eff_1e3" in r and "eff_1e3" in r) for r in hist_u)
        assert all(hist_u[idx]["val_dec_boot_sd"] is not None for idx in (1, 2, 3))
        assert hist_u[0]["val_dec_boot_sd"] is None and hist_u[4]["val_dec_boot_sd"] is None
        assert hist_u[3]["decor_guard_ok"] is not None and hist_u[3]["decor_guard_limit"] is not None
        assert hist_u[4]["decor_guard_limit"] == hist_u[3]["decor_guard_limit"]
        assert hist_u[1]["ema05_pw_eff_1e3"] is not None and hist_u[3]["ema05_pw_eff_1e3"] is not None

        # Post-warmup disco_active_frac < 0.99 must raise RuntimeError
        y_t, _ = build_target_labels(d["proc_id"], d["is_sig"], d["gen_mult_bucket"], mode="binary")
        tr_i = np.flatnonzero((d["is_mc"] == 1) & (d["fold"] >= 2))
        va_i = np.flatnonzero((d["is_mc"] == 1) & (d["fold"] == 1))
        wn_t, _ = normalize_training_weights(y_t[tr_i], d["w"][tr_i], target_mode="binary")
        wn_v, _ = normalize_training_weights(y_t[va_i], d["w"][va_i], target_mode="binary")
        pi = compute_prior_log_offsets(y_t[tr_i], d["w"][tr_i], wn_t, target_mode="binary", loss_mode="tail_fp")
        ctx_m = np.mean(d["ctx"][tr_i], axis=0)
        ctx_s = np.maximum(np.std(d["ctx"][tr_i], axis=0), 1e-3)
        raw_t = {k: d[k] for k in ("tok8", "m8", "is_fit8", "tok4", "m4", "met_pt", "met_phi")}
        orig_sample_dec = nb._sample_qcd_decor_batch
        raised_act = False
        try:
            nb._sample_qcd_decor_batch = lambda rng_, p_, c_, n_dec=256: (p_[:4], np.zeros(4, dtype=np.float32))
            nb._fit_single_neural_trial(
                "epart", spec["hpo"]["trials_by_split"]["1ch"][0],
                target_mode="binary", decor_mode="disco", lambda_decor=0.5, tail_alpha_ref=6.0,
                mass_min_gev=20.0, mass_max_gev=250.0, n_cls=1,
                tr_idx_fit=tr_i, tr_idx_slice=tr_i, va_idx=va_i, te_idx=None,
                y_tgt=y_t, wn_tr_fit=wn_t, wn_va=wn_v, w_all=d["w"],
                is_sig=d["is_sig"], is_qcd=d["is_qcd"], fit_m=d["fit_msd"], fit_vsc=d["fit_vsc"], ch_id=d["ch_id"],
                prior_log_offsets=pi["offsets"], raw_arrays=raw_t,
                x_tr_norm=None, x_va_norm=None, x_te_norm=None,
                ctx_tr_norm=((d["ctx"][tr_i] - ctx_m) / ctx_s).astype(np.float32),
                ctx_va_norm=((d["ctx"][va_i] - ctx_m) / ctx_s).astype(np.float32),
                ctx_te_norm=None,
                max_epochs=6, patience=10, batch_size=32, steps_per_epoch=2,
                early_stop_rel_delta=1e-4,
                warmup_epochs=1, cosine_epochs=2, lr_floor_ratio=0.01, lr_floor_tail_epochs=3,
                dropout=0.2, ema_alpha=0.5, min_ckpt_epoch=4, min_early_stop_epoch=5,
                decor_guard_factor=2.0, decor_guard_nsigma=3.0, decor_ref_epochs=3, decor_guard_boot_n=20,
                mask_fit_cone_pairs=True, seed=2106,
            )
        except RuntimeError as exc:
            assert "Decorrelation active fraction" in str(exc)
            raised_act = True
        finally:
            nb._sample_qcd_decor_batch = orig_sample_dec
        assert raised_act, "Post-warmup disco_active_frac < 0.99 must raise RuntimeError"

    # 6. evaluate_neural_convergence: lr_floor_reached vs insufficient/above-floor/failing conditions
    hist_floor3 = [
        {"epoch": ep, "lr_end": (3e-6 if ep >= 18 else 3e-4 if ep <= 8 else 3e-5)}
        for ep in range(1, 21)
    ]
    c_ok, r_ok, n_ok = nb.evaluate_neural_convergence(
        hist_floor3,
        early_stopped=False,
        non_finite=False,
        best_epoch=12,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_ok, r_ok, n_ok) == (True, "lr_floor_reached", 3), (c_ok, r_ok, n_ok)

    hist_floor2 = [
        {"epoch": ep, "lr_end": (3e-6 if ep >= 19 else 1.5e-5)}
        for ep in range(1, 21)
    ]
    c_ins, r_ins, n_ins = nb.evaluate_neural_convergence(
        hist_floor2,
        early_stopped=False,
        non_finite=False,
        best_epoch=12,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_ins, r_ins, n_ins) == (False, "insufficient_lr_floor_epochs", 2), (c_ins, r_ins, n_ins)

    hist_above = [{"epoch": ep, "lr_end": 1.5e-5} for ep in range(1, 21)]
    c_abv, r_abv, n_abv = nb.evaluate_neural_convergence(
        hist_above,
        early_stopped=False,
        non_finite=False,
        best_epoch=12,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_abv, r_abv, n_abv) == (False, "lr_above_floor_at_max_epochs", 0), (c_abv, r_abv, n_abv)

    c_es, r_es, _ = nb.evaluate_neural_convergence(
        hist_above,
        early_stopped=True,
        non_finite=False,
        best_epoch=12,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_es, r_es) == (True, "early_stopped")

    c_nf, r_nf, _ = nb.evaluate_neural_convergence(
        hist_floor3,
        early_stopped=True,
        non_finite=True,
        best_epoch=12,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_nf, r_nf) == (False, "non_finite")

    c_wu, r_wu, _ = nb.evaluate_neural_convergence(
        hist_floor3,
        early_stopped=True,
        non_finite=False,
        best_epoch=3,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_wu, r_wu) == (False, "best_epoch_before_min_ckpt")

    c_tf, r_tf, _ = nb.evaluate_neural_convergence(
        hist_floor3[:10],
        early_stopped=True,
        non_finite=False,
        best_epoch=8,
        min_ckpt_epoch=4,
        min_early_stop_epoch=20,
        lr_floor_tail_epochs=3,
        lr_floor=3e-6,
    )
    assert (c_tf, r_tf) == (False, "too_few_epochs")
    print("[PASS] test_t21_neural_recipe_schedule_dropout_sampler_decor_and_stopping")


def test_t23_gbdt_pass_win_stopping_and_selection() -> None:
    """Task 23 tests for GBDT Pass_win stopping, strict lexicographic ranking, Fail_far invariance, and phase1gbdt."""
    from copy import deepcopy
    from features_v26 import N_TABULAR_FEATURES
    from stage2_common import get_arm_spec, load_stage2_config, logits_to_signal_logit_and_score, validate_gbdt_hpo_config
    from stage2_gbdt_backend import (
        PASS_WIN_MASS_MAX_GEV,
        PASS_WIN_MASS_MIN_GEV,
        PASS_WIN_VSC_MIN,
        PassWinEarlyStopper,
        _predict_split_margins,
        gbdt_trial_selection_key,
        run_gbdt_fold,
    )
    from stage34.model_loader import _load_gbdt_subsets
    from submit_stage2_prod import PROD_NICE, plan_phase_jobs

    # (a) PassWinEarlyStopper unit tests: warmup ignored, rel_delta, zero-eff AUC fallback, patience, cap_hit
    st = PassWinEarlyStopper(eval_period=20, warmup_rounds=40, patience_rounds=40, rel_delta=1e-4, max_rounds=200)
    m_dummy = np.zeros(4, dtype=np.float64)
    # Warmup spike must NOT become best_n_trees
    imp, stop = st.record(20, m_dummy, {"evaluable": True, "eff_1e3": 0.90, "eff_1e4": 0.50, "auc": 0.99}, 0.1)
    assert (imp, stop) == (False, False) and st.best_n_trees == 0
    imp, stop = st.record(40, m_dummy, {"evaluable": True, "eff_1e3": 0.85, "eff_1e4": 0.45, "auc": 0.98}, 0.12)
    assert (imp, stop) == (False, False) and st.best_n_trees == 0
    # Zero-eff fallback uses AUC when both candidate and best eff_1e3 are 0.0
    st0 = PassWinEarlyStopper(eval_period=20, warmup_rounds=20, patience_rounds=40, rel_delta=1e-3, max_rounds=200)
    assert st0.record(40, m_dummy, {"evaluable": True, "eff_1e3": 0.0, "eff_1e4": 0.0, "auc": 0.70}, 0.5)[0] is True
    assert st0.best_n_trees == 40
    assert st0.record(60, m_dummy, {"evaluable": True, "eff_1e3": 0.0, "eff_1e4": 0.0, "auc": 0.75}, 0.4)[0] is True
    assert st0.best_n_trees == 60
    assert st0.record(80, m_dummy, {"evaluable": True, "eff_1e3": 0.0, "eff_1e4": 0.0, "auc": 0.7501}, 0.4)[0] is False  # < 1e-3 * 0.75
    assert st0.best_n_trees == 60
    assert st0.record(100, m_dummy, {"evaluable": True, "eff_1e3": 0.0, "eff_1e4": 0.0, "auc": 0.74}, 0.41) == (False, True)
    fin0 = st0.finalize(100)
    assert fin0["best_n_trees"] == 60 and fin0["converged"] is True and fin0["cap_hit"] is False

    # Normal eff_1e3 curve + cap_hit when best_n_trees > max_rounds - patience_rounds without early stop
    st_cap = PassWinEarlyStopper(eval_period=20, warmup_rounds=20, patience_rounds=40, rel_delta=1e-4, max_rounds=100)
    assert st_cap.record(40, m_dummy, {"evaluable": True, "eff_1e3": 0.10, "eff_1e4": 0.02, "auc": 0.80}, 0.5) == (True, False)
    assert st_cap.record(60, m_dummy, {"evaluable": True, "eff_1e3": 0.12, "eff_1e4": 0.03, "auc": 0.82}, 0.48) == (True, False)
    assert st_cap.record(80, m_dummy, {"evaluable": True, "eff_1e3": 0.120001, "eff_1e4": 0.03, "auc": 0.83}, 0.47) == (False, False)  # below rel_delta
    assert st_cap.record(100, m_dummy, {"evaluable": True, "eff_1e3": 0.1205, "eff_1e4": 0.031, "auc": 0.84}, 0.46) == (True, False)
    fin_cap = st_cap.finalize(100)
    assert fin_cap["best_n_trees"] == 100 and fin_cap["cap_hit"] is True and fin_cap["converged"] is False

    # (b) Strict lexicographic key (no tie band): Trial A beats Trial B even within 1 bootstrap SD
    k_a = gbdt_trial_selection_key(
        converged=True,
        roc_pw={"evaluable": True, "eff_1e3": 0.0809, "eff_1e4": 0.0229, "auc": 0.9000},
        pw_val_obj=0.50,
    )
    k_b = gbdt_trial_selection_key(
        converged=True,
        roc_pw={"evaluable": True, "eff_1e3": 0.0788, "eff_1e4": 0.0255, "auc": 0.9200},
        pw_val_obj=0.40,
    )
    k_nc = gbdt_trial_selection_key(
        converged=False,
        roc_pw={"evaluable": True, "eff_1e3": 0.5000, "eff_1e4": 0.2000, "auc": 0.9900},
        pw_val_obj=0.10,
    )
    assert k_a > k_b > k_nc
    assert gbdt_trial_selection_key(converged=True, roc_pw={"evaluable": False}, pw_val_obj=0.2) == (1.0, -1.0, -1.0, -1.0, -0.2)

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")

    # (e) Strict validation checks: decor_mode/lambda_decor rejected, missing keys fail, legacy keys forbidden
    for bad_hpo_key in ("eval_period", "warmup_rounds", "patience_rounds", "early_stop_rel_delta", "stop_metric", "bootstrap_reps", "bootstrap_seed_base"):
        bad_h = deepcopy(cfg["hpo_spaces"]["xgb"])
        bad_h.pop(bad_hpo_key)
        raised_k = False
        try:
            validate_gbdt_hpo_config(bad_h, family="xgb", arm_name="test")
        except KeyError:
            raised_k = True
        assert raised_k, f"Expected KeyError when missing {bad_hpo_key}"

    for leg_key in ("early_stopping_rounds", "tie_band_sd"):
        bad_l = deepcopy(cfg["hpo_spaces"]["xgb"])
        bad_l[leg_key] = 10
        raised_v = False
        try:
            validate_gbdt_hpo_config(bad_l, family="xgb", arm_name="test")
        except ValueError:
            raised_v = True
        assert raised_v, f"Expected ValueError when forbidden key {leg_key} is present"

    cfg_dec = deepcopy(cfg)
    cfg_dec["arms"]["a_ref_xgb_tailfp"]["decor_mode"] = "disco"
    raised_d = False
    try:
        get_arm_spec(cfg_dec, "a_ref_xgb_tailfp")
    except ValueError:
        raised_d = True
    assert raised_d, "Expected ValueError when GBDT arm has decor_mode != 'none'"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_base = tmp / "t23_base.npz"
        npz_ff = tmp / "t23_failfar.npz"
        d = _make_synthetic_dataset(npz_base, n_events=4000, n_tab=N_TABULAR_FEATURES, seed=2301)

        # Ensure enough va Fail_far rows exist so perturbing them drastically alters full-pool val metrics & loss
        dp = {k: v.copy() for k, v in d.items()}
        va_m = (dp["fold"] == 1) & (dp["is_mc"] == 1)
        va_idx_mc = np.flatnonzero(va_m)
        ff_sel = va_idx_mc[:30]
        # Force those 30 MC va rows strictly outside Pass_win & Fail_near -> Fail_far (fit_vsc=0.005)
        for arr in (d, dp):
            arr["fit_vsc"][ff_sel] = 0.005
            arr["fit_msd"][ff_sel] = 200.0
            arr["w"][ff_sel] = 1.0
        dp["w"][ff_sel] = 1e6
        was_sig_ff = dp["is_sig"][ff_sel] == 1
        dp["proc_id"][ff_sel] = np.where(was_sig_ff, 5, 0).astype(np.int8)
        dp["is_sig"][ff_sel] = np.where(was_sig_ff, 0, 1).astype(np.int8)
        dp["is_qcd"][ff_sel] = np.where(was_sig_ff, 1, 0).astype(np.int8)
        np.savez(npz_base, **d)
        np.savez(npz_ff, **dp)

        # Direct run_gbdt_fold guard check for decor_mode != 'none'
        bad_spec = get_arm_spec(cfg, "b_unified_xgb_tailfp")
        bad_spec["decor_mode"] = "disco"
        raised_r = False
        try:
            run_gbdt_fold(bad_spec, npz_path=npz_base, out_root=tmp / "bad_dec", test_fold=0, threads=2, hpo_trials=1)
        except ValueError:
            raised_r = True
        assert raised_r, "Expected ValueError in run_gbdt_fold for decor_mode != 'none'"

        # (c) End-to-end auto_raise_cap=True test: warmup+patience=28 > 24 hits cap and reruns at 48
        spec_cap = get_arm_spec(cfg, "b_unified_xgb_tailfp")
        spec_cap["hpo"]["eval_period"] = 4
        spec_cap["hpo"]["warmup_rounds"] = 12
        spec_cap["hpo"]["patience_rounds"] = 16
        spec_cap["hpo"]["bootstrap_reps"] = 20
        spec_cap["hpo"]["trials"] = [
            {"max_depth": 2, "learning_rate": 0.005, "min_child_weight": 5.0, "reg_lambda": 2.0, "colsample_bytree": 0.8, "subsample": 0.8, "tail_alpha": 6.0},
        ]
        s_auto = run_gbdt_fold(
            spec_cap, npz_path=npz_base, out_root=tmp / "auto_cap", test_fold=0,
            threads=2, max_rounds_override=24, auto_raise_cap=True, allow_cap_hit=True, smoke=True,
        )
        assert s_auto["stopping_rule"]["max_rounds"] == 24
        assert s_auto["subsets"]["union"]["hpo_trials"][0]["max_rounds"] == 48
        assert s_auto["converged"] is True

        # (d) & (f) Fail_far perturbation invariance + summary.json schema + model_loader reload parity across all 3 families
        for arm_name, split_sub in (
            ("b_unified_xgb_tailfp", "union"),
            ("b_unified_xgb_tailfp_cls6", "union"),
            ("a_lgb_tailfp", "3_ak8"),
            ("a_catboost_tailfp", "3_ak8"),
        ):
            sp = get_arm_spec(cfg, arm_name)
            sp["hpo"]["eval_period"] = 10
            sp["hpo"]["warmup_rounds"] = 10
            sp["hpo"]["patience_rounds"] = 20
            s_b = run_gbdt_fold(
                sp, npz_path=npz_base, out_root=tmp / "ff_base", test_fold=0,
                threads=2, hpo_trials=2, max_rounds_override=80, allow_cap_hit=True, smoke=True,
            )
            s_p = run_gbdt_fold(
                sp, npz_path=npz_ff, out_root=tmp / "ff_pert", test_fold=0,
                threads=2, hpo_trials=2, max_rounds_override=80, allow_cap_hit=True, smoke=True,
            )

            assert s_b["region_definitions"]["pass_win"]["fit_vsc_min"] == PASS_WIN_VSC_MIN
            assert s_b["region_definitions"]["pass_win"]["fit_mass_min_gev"] == PASS_WIN_MASS_MIN_GEV
            assert s_b["region_definitions"]["pass_win"]["fit_mass_max_gev"] == PASS_WIN_MASS_MAX_GEV
            assert s_b["stopping_rule"]["trial_ranking"] == "strict_lexicographic_no_tie_band"
            assert s_b["stopping_rule"]["stop_metric"] == "pw_eff_1e3"
            assert s_b["stopping_rule"]["bootstrap_reps"] == 200

            for sn in s_b["subsets"]:
                sb_s = s_b["subsets"][sn]
                sp_s = s_p["subsets"][sn]
                assert sb_s["chosen_trial"] == sp_s["chosen_trial"], f"{arm_name}/{sn} chosen_trial changed under Fail_far!"
                assert sb_s["best_iter"] == sp_s["best_iter"], f"{arm_name}/{sn} best_iter changed under Fail_far!"
                assert sb_s["best_n_trees"] == sp_s["best_n_trees"]
                assert sb_s["selected_trial_pw_curve"] == sp_s["selected_trial_pw_curve"]
                assert sb_s["val_selection"] == sb_s["val_selection_pass_win"]
                assert "val_selection_fail_near" in sb_s and "val_selection_full_diag" in sb_s
                assert sb_s["pw_boot_sd"]["role"] == "diagnostic_effect_size_only"
                assert sb_s["pw_boot_sd"]["n_rep"] == 200
                assert len(sb_s["selected_trial_pw_curve"]) >= 1

            with np.load(tmp / "ff_base" / arm_name / "fold0" / "preds.npz") as pb, np.load(
                tmp / "ff_pert" / arm_name / "fold0" / "preds.npz"
            ) as pp:
                assert np.array_equal(pb["va_logit"], pp["va_logit"]), f"{arm_name} va_logit changed under Fail_far!"
                assert np.array_equal(pb["te_logit"], pp["te_logit"]), f"{arm_name} te_logit changed under Fail_far!"
                te_idx_ref = pb["te_idx"]
                te_logit_ref = pb["te_logit"]

            # Stage 3-4 model_loader reload parity on full X_tab test slice
            loaded = _load_gbdt_subsets(
                family=sp["family"],
                target_mode=sp["target_mode"],
                summary=s_b,
                fold_dir=tmp / "ff_base" / arm_name / "fold0",
            )
            te_mask_all = np.zeros(len(d["w"]), dtype=bool)
            te_mask_all[te_idx_ref] = True
            from stage2_common import get_subset_specs
            sub_specs = dict(get_subset_specs(sp["split"], d["ch_id"]))
            reloaded_logit = np.full(len(te_idx_ref), np.nan, dtype=np.float64)
            for sn, st_loaded in loaded.items():
                in_sub_te = sub_specs[sn][te_idx_ref]
                if not np.any(in_sub_te):
                    continue
                mg = _predict_split_margins(
                    sp["family"],
                    st_loaded["model_obj"],
                    int(st_loaded["best_iter"]),
                    d["X_tab"][te_idx_ref[in_sub_te]],
                    threads=2,
                )
                lg_sub, _, _ = logits_to_signal_logit_and_score(
                    mg,
                    sp["target_mode"],
                    prior_log_offsets=st_loaded["offsets"],
                )
                reloaded_logit[in_sub_te] = lg_sub
            max_diff = float(np.max(np.abs(reloaded_logit - te_logit_ref)))
            # offsets_list in summary.json is rounded to 1e-8 (round(..., 8)) and XGB/LGB serialize float32/decimal leaf weights
            assert max_diff <= 1e-6, f"{arm_name} stage34 model_loader reload diff={max_diff} > 1e-6"

    # (g) submit_stage2_prod --phase phase1gbdt planning verification
    p_gbdt = plan_phase_jobs(cfg, "phase1gbdt")
    assert len(p_gbdt) == 50
    assert all(int(j["fold"]) == 0 for j in p_gbdt[:10]), "Fold 0 of all 10 GBDT arms must be submitted first"
    assert len({j["arm"] for j in p_gbdt[:10]}) == 10
    for j in p_gbdt:
        assert j["res"]["gres"] is None
        assert j["res"]["partition"] in ("hammer-f", "hammer-g")
        assert "code_phase1gbdt/" in j["script"]
        assert f"#SBATCH --nice={PROD_NICE}" in j["script"]
        assert f"export OMP_NUM_THREADS={j['res']['cpus']}" in j["script"]
        assert "/ml/" not in j["script"]
    # Partial-wave placement matches full 50-job plan
    part_map_full = {(j["arm"], int(j["fold"])): j["res"]["partition"] for j in p_gbdt}
    p_gbdt_f1 = plan_phase_jobs(cfg, "phase1gbdt", folds=[1])
    assert len(p_gbdt_f1) == 10
    for j in p_gbdt_f1:
        assert j["res"]["partition"] == part_map_full[(j["arm"], 1)]
    print("[PASS] test_t23_gbdt_pass_win_stopping_and_selection")


def test_t22_fold0_screening_and_f1to4_submission() -> None:
    """Task 22 tests: fold-0 screening parity with evaluate_arm, bkg_syst_frac=0.05 & floor binding,
    bootstrap kernel parity, self-bootstrap zero diff, toy advance rule, and phase1nn2_f1to4 submission."""
    import subprocess
    import sys

    from metrics_and_sr_v26 import (
        eval_channel_or_union,
        eval_sr_bootstrap_replica,
        prepare_sr_bootstrap_context,
    )
    from stage2_aggregate import evaluate_arm
    from stage2_common import get_arm_spec, get_n_srs_per_category, load_stage2_config
    from stage2_screening import (
        apply_screening_rule,
        evaluate_arm_fold0,
        run_paired_bootstrap,
    )
    from submit_stage2_prod import PROD_NICE, plan_phase_jobs

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")
    k_sr = get_n_srs_per_category(cfg)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "syn_t22.npz"
        d = _make_synthetic_dataset(npz_p, n_events=12000, n_tab=24, seed=2201)
        # Scale MC weights so Fail_near QCD SB >= 50 per channel even under unscaled fold0_x1,
        # and populate blinded Data Pass sideband (both fit_msd and fit_mreg strictly < 45 GeV).
        rng = np.random.default_rng(2202)
        d["w_base"] = d["w_base"] * 10.0
        d["w"] = d["w_base"] * d["inv_keep_prob"]
        da_idx = np.flatnonzero(d["is_mc"] == 0)
        d["fit_vsc"][da_idx] = 0.50
        d["fit_msd"][da_idx] = rng.uniform(22.0, 44.0, len(da_idx)).astype(np.float32)
        d["fit_mreg"][da_idx] = rng.uniform(22.0, 44.0, len(da_idx)).astype(np.float32)
        mc_q_fn = (d["is_mc"] == 1) & (d["is_qcd"] == 1) & (d["fit_vsc"] >= 0.01) & (d["fit_vsc"] < 0.10)
        if np.any(mc_q_fn):
            d["fit_msd"][mc_q_fn] = rng.uniform(22.0, 44.0, int(np.sum(mc_q_fn))).astype(np.float32)
            d["fit_mreg"][mc_q_fn] = rng.uniform(22.0, 44.0, int(np.sum(mc_q_fn))).astype(np.float32)
        np.savez(npz_p, **d)
        # Boost signal scores on positive-score region for clean SR carving
        n_ev = len(d["w"])
        cov0 = ((d["ch_id"] >= 0) & (d["ch_id"] <= 4)) & (d["fold"] == 0)
        te0_idx = np.flatnonzero(cov0)
        sc_base = np.where(d["is_sig"][te0_idx] == 1, 0.7, -0.3) + rng.normal(0.0, 1.0, len(te0_idx))
        sc_alt = np.where(d["is_sig"][te0_idx] == 1, 0.4, -0.2) + rng.normal(0.0, 1.0, len(te0_idx))

        # 1. Exact parity with stage2_aggregate.evaluate_arm restricted to fold 0 (fold0_x1)
        prod_root = tmp / "prod"
        for aname, sc_vec in (("a_ref_xgb_tailfp", sc_base), ("b_ref_1ch_raw_disco", sc_alt)):
            f0d = prod_root / aname / "fold0"
            f0d.mkdir(parents=True, exist_ok=True)
            np.savez(
                f0d / "preds.npz",
                te_idx=te0_idx,
                te_logit=sc_vec.astype(np.float64),
                te_score=(1.0 / (1.0 + np.exp(-np.clip(sc_vec, -35.0, 35.0)))).astype(np.float32),
            )
            acfg = get_arm_spec(cfg, aname)
            subs_map = (
                {c: {"prior_correction": {"ok": True}, "converged": True} for c in ("3_ak8", "had_met_guarded", "2_ak8_res", "2_ak8_unr", "1_ak8_ge2j")}
                if acfg["split"] == "per_ch"
                else {"union": {"prior_correction": {"ok": True}, "converged": True}}
            )
            (f0d / "summary.json").write_text(
                json.dumps(
                    {
                        "arm": aname,
                        "family": acfg["family"],
                        "split": acfg["split"],
                        "target_mode": acfg["target_mode"],
                        "decor_mode": acfg["decor_mode"],
                        "mass_axis": acfg["mass_axis"],
                        "mask_fit_cone_pairs": acfg.get("mask_fit_cone_pairs", True),
                        "converged": True,
                        "subsets": subs_map,
                    }
                )
            )

        arrays_f0 = {k: v[cov0] for k, v in d.items() if k in (
            "fit_msd", "fit_mreg", "fit_vsc", "ch_id", "fold", "w", "w_base", "inv_keep_prob",
            "is_mc", "is_sig", "is_qcd", "gen_mult_bucket",
        )}
        for aname, sc_vec in (("a_ref_xgb_tailfp", sc_base), ("b_ref_1ch_raw_disco", sc_alt)):
            acfg = cfg["arms"][aname]
            rep_agg = evaluate_arm(
                aname,
                prod_root / aname,
                d,
                n_srs_per_category=k_sr,
                arm_cfg=acfg,
                allow_partial_folds=True,
                output_tag="t22_par",
            )
            ev_scr = evaluate_arm_fold0(sc_vec, arrays_f0, acfg, k_sr=k_sr, bkg_syst_fracs=(0.20, 0.05))
            x1 = ev_scr["fold0_x1"]
            assert rep_agg["Z_5ch_K3x5_msd"] is not None and rep_agg["Z_2ch_K3x2_msd"] is not None and rep_agg["Z_1ch_K3_msd"] is not None
            # Relative tolerance derived from float64 summation precision over ~1e3-1e5 event weights.
            def _rel_tol(ref: float) -> float:
                return 1e-9 * max(1.0, abs(float(ref)))

            assert abs(x1["syst20"]["Z_5ch_K3x5_msd"] - rep_agg["Z_5ch_K3x5_msd"]) <= _rel_tol(rep_agg["Z_5ch_K3x5_msd"])
            assert abs(x1["syst20"]["Z_2ch_K3x2_msd"] - rep_agg["Z_2ch_K3x2_msd"]) <= _rel_tol(rep_agg["Z_2ch_K3x2_msd"])
            assert abs(x1["syst20"]["Z_1ch_K3_msd"] - rep_agg["Z_1ch_K3_msd"]) <= _rel_tol(rep_agg["Z_1ch_K3_msd"])
            assert abs(x1["syst20"]["Z_5ch_K3x5_mreg"] - rep_agg["Z_5ch_K3x5_mreg"]) <= _rel_tol(rep_agg["Z_5ch_K3x5_mreg"])
            assert abs(ev_scr["fold0_x5g"]["roc_and_decor"]["union_auc"] - rep_agg["union_auc"]["auc"]) <= _rel_tol(rep_agg["union_auc"]["auc"])
            assert x1["syst20"]["gen_0lep_purity_1ch_msd"] == rep_agg["union_msd"]["gen_0lep_purity_mean"]
            # Check bkg_syst_frac=0.05 >= 0.20
            assert x1["syst05"]["primary_msd"] >= x1["syst20"]["primary_msd"] - _rel_tol(x1["syst20"]["primary_msd"])

        # 2. Floor binding diagnostic triggers when floors bind
        ev_nf = eval_channel_or_union(
            sc_base, arrays_f0["fit_msd"], arrays_f0["fit_vsc"], arrays_f0["w"] * 5.0,
            arrays_f0["is_mc"], arrays_f0["is_sig"], arrays_f0["is_qcd"], arrays_f0["gen_mult_bucket"],
            n_srs=3, min_raw_qcd_pk=0, min_raw_data_sb=0, bkg_syst_frac=0.20,
            w_base=arrays_f0["w_base"], inv_keep_prob=arrays_f0["inv_keep_prob"] * 5.0,
        )
        assert ev_nf["evaluable"] and ev_nf["srs"]
        bind_floor = int(math.ceil(float(ev_nf["srs"][0]["est_raw_qcd_pk"]))) + 20
        ev_hi_floor = eval_channel_or_union(
            sc_base, arrays_f0["fit_msd"], arrays_f0["fit_vsc"], arrays_f0["w"] * 5.0,
            arrays_f0["is_mc"], arrays_f0["is_sig"], arrays_f0["is_qcd"], arrays_f0["gen_mult_bucket"],
            n_srs=3, min_raw_qcd_pk=bind_floor, min_raw_data_sb=3, bkg_syst_frac=0.20,
            w_base=arrays_f0["w_base"], inv_keep_prob=arrays_f0["inv_keep_prob"] * 5.0,
        )
        assert ev_hi_floor["evaluable"] and ev_hi_floor["floor_binding"]["any_floor_bound"] is True
        assert ev_hi_floor["floor_binding"]["qcd_floor_bound"] is True
        assert abs(ev_hi_floor["floor_binding"]["Z_syst_no_floors"] - ev_nf["Z_syst20_tot"]) <= _rel_tol(ev_nf["Z_syst20_tot"])
        assert ev_hi_floor["floor_binding"]["Z_syst_no_floors"] > ev_hi_floor["Z_syst20_tot"]

        # 3. Fast bootstrap kernel exact parity with explicit np.repeat + eval_channel_or_union
        ctx_test = prepare_sr_bootstrap_context(
            sc_base, arrays_f0["fit_msd"], arrays_f0["fit_vsc"], arrays_f0["w"] * 5.0,
            arrays_f0["is_mc"], arrays_f0["is_sig"], arrays_f0["is_qcd"],
            w_base=arrays_f0["w_base"], inv_keep_prob=arrays_f0["inv_keep_prob"] * 5.0,
        )
        rng_b = np.random.default_rng(999)
        for _ in range(5):
            p_rep = rng_b.poisson(1.0, size=len(sc_base)).astype(np.int64)
            fast = eval_sr_bootstrap_replica(ctx_test, p_rep, n_srs=3, bkg_syst_fracs=(0.20, 0.05))
            rep_idx = np.repeat(np.arange(len(sc_base)), p_rep)
            for sf in (0.20, 0.05):
                slow = eval_channel_or_union(
                    sc_base[rep_idx], arrays_f0["fit_msd"][rep_idx], arrays_f0["fit_vsc"][rep_idx],
                    (arrays_f0["w"] * 5.0)[rep_idx], arrays_f0["is_mc"][rep_idx],
                    arrays_f0["is_sig"][rep_idx], arrays_f0["is_qcd"][rep_idx], arrays_f0["gen_mult_bucket"][rep_idx],
                    n_srs=3, bkg_syst_frac=sf, w_base=arrays_f0["w_base"][rep_idx],
                    inv_keep_prob=(arrays_f0["inv_keep_prob"] * 5.0)[rep_idx],
                )
                assert abs(fast[sf] - slow["Z_syst_tot"]) <= 1e-9 * max(1.0, abs(slow["Z_syst_tot"])), (
                    f"Bootstrap parity mismatch sf={sf}"
                )

        # 4. Paired bootstrap of an arm against itself gives difference 0 in every replica
        self_preds = {
            "arm_a": {"arm_cfg": cfg["arms"]["b_ref_1ch_raw_disco"], "logit_cov0": sc_alt},
            "arm_a_clone": {"arm_cfg": cfg["arms"]["b_ref_1ch_raw_disco"], "logit_cov0": sc_alt.copy()},
        }
        self_nom = {
            k: evaluate_arm_fold0(v["logit_cov0"], arrays_f0, v["arm_cfg"], k_sr=k_sr)
            for k, v in self_preds.items()
        }
        pb_self = run_paired_bootstrap(
            self_preds, arrays_f0, k_sr=k_sr, n_replicas=20, seed=12345, nominal_evals=self_nom
        )
        for key_r in ("msd_syst20", "msd_syst05", "mreg_syst20", "mreg_syst05"):
            diff_vec = pb_self["replicas"]["arm_a"][key_r] - pb_self["replicas"]["arm_a_clone"][key_r]
            assert float(np.max(np.abs(diff_vec))) == 0.0

        # 5. Mechanical advance rule on a toy table covering every clause
        toy_arms = [a for a, c in cfg["arms"].items() if c["family"] != "blend"] + list((cfg.get("supplementary_arms") or {}).keys())
        B_toy = 100
        toy_evals: dict[str, dict] = {}
        toy_reps: dict[str, dict] = {}
        # Baseline Zs: winner in model = a_epart_tailfp_nodecor (0.50); a_plr_tailfp_nodecor within 1 sigma (0.48, SD=0.04);
        # a_lgb_tailfp dropped (0.20, SD=0.02); a_xgb_tailfp_cls6 advances only via syst05 (within 1 sigma on syst05, >1 sigma on syst20);
        # a_xgb_tailfp_cls8 advances only via P(top 5) >= 0.16; b_1ch_raw_mode advances via best_decor_class(mode);
        # b_1ch_raw_disco_conepairs_unmasked advances with b_ref_1ch_raw_disco and has selected=False.
        base_20 = {a: 0.20 for a in toy_arms}
        base_20.update({
            "a_ref_xgb_tailfp": 0.42,
            "a_epart_tailfp_nodecor": 0.50,
            "a_plr_tailfp_nodecor": 0.48,
            "a_epart_tailfp_disco": 0.45,
            "a_plr_tailfp_disco": 0.30,
            "a_xgb_tailfp_cls6": 0.25,
            "a_xgb_tailfp_cls8": 0.35,
            "a_xgb_bce": 0.41,
            "a_xgb_tailfp_gen0lep": 0.41,
            "b_ref_1ch_raw_disco": 0.45,
            "b_1ch_raw_nodecor": 0.49,
            "b_1ch_raw_stratdisco": 0.44,
            "b_1ch_raw_mode": 0.22,
            "b_2ch_raw_disco": 0.44,
            "b_1ch_filt_disco": 0.20,
            "b_1ch_raw_disco_conepairs_unmasked": 0.46,
        })
        base_05 = {a: v + 0.30 for a, v in base_20.items()}
        base_05["a_xgb_tailfp_cls6"] = base_05["a_ref_xgb_tailfp"] - 0.01  # within 1 sigma under syst05

        noise_rng = np.random.default_rng(777)
        common_shock = noise_rng.normal(0.0, 0.02, B_toy)
        for a in toy_arms:
            v20 = base_20[a]
            v05 = base_05[a]
            toy_evals[a] = {
                "fold0_x5g": {
                    "roc_and_decor": {"union_auc": 0.90},
                    "syst20": {"primary_msd": v20, "primary_mreg": v20 - 0.01},
                    "syst05": {"primary_msd": v05, "primary_mreg": v05 - 0.01},
                }
            }
            ind_shock = noise_rng.normal(0.0, 0.025, B_toy)
            if a == "a_xgb_tailfp_cls8":
                # Give 25/100 replicas a high jump so P(top 5) = 0.25 >= 0.16
                ind_shock[:25] += 0.30
            if a == "a_lgb_tailfp":
                # Tightly correlated & far below winner
                ind_shock = np.zeros(B_toy)
            if a == "b_1ch_filt_disco":
                ind_shock = np.zeros(B_toy)
            toy_reps[a] = {
                "msd_syst20": v20 + common_shock + ind_shock,
                "msd_syst05": v05 + common_shock + ind_shock,
                "mreg_syst20": (v20 - 0.01) + common_shock + ind_shock,
                "mreg_syst05": (v05 - 0.01) + common_shock + ind_shock,
            }

        toy_res = apply_screening_rule(toy_evals, toy_reps, cfg)
        out_t = toy_res["arm_outcomes"]
        assert out_t["a_ref_xgb_tailfp"]["advances"] is True
        assert out_t["a_epart_tailfp_nodecor"]["advances"] is True
        assert out_t["a_plr_tailfp_nodecor"]["advances"] is True
        assert out_t["a_lgb_tailfp"]["advances"] is False
        assert out_t["b_1ch_filt_disco"]["advances"] is False
        assert out_t["a_xgb_tailfp_cls6"]["advanced_by_syst05"] is True and out_t["a_xgb_tailfp_cls6"]["advances"] is True
        assert out_t["a_xgb_tailfp_cls8"]["advances"] is True and "p_top5_ge_0.16" in out_t["a_xgb_tailfp_cls8"]["advance_reasons"]
        assert out_t["b_1ch_raw_mode"]["advances"] is True
        supp_arm = "b_1ch_raw_disco_conepairs_unmasked"
        assert out_t[supp_arm]["advances"] is True and out_t[supp_arm]["selected"] is False
        # Supplementary must NOT appear in Paradigm B ranking
        ranked_b = [r["arm"] for r in toy_res["per_syst"]["syst20"]["paradigm_rankings"]["B"]]
        assert supp_arm not in ranked_b

        # 6. submit_stage2_prod --phase phase1nn2_f1to4 checks
        adv_sub = ["a_plr_tailfp_nodecor", "b_ref_1ch_raw_disco", supp_arm]
        jobs_f14 = plan_phase_jobs(cfg, "phase1nn2_f1to4", folds=[1, 2, 3, 4], arms_filter=adv_sub)
        assert len(jobs_f14) == 12
        for j in jobs_f14:
            assert j["fold"] in (1, 2, 3, 4)
            assert "code_phase1nn2_f1to4/" in j["script"]
            assert "--reuse-fold0-hpo" in j["script"]
            assert f"#SBATCH --nice={PROD_NICE}" in j["script"]
            if j["arm"] == "a_plr_tailfp_nodecor":
                assert j["res"]["walltime_info"]["expected_hours"] < 0.6
        raised_f0 = False
        try:
            plan_phase_jobs(cfg, "phase1nn2_f1to4", folds=[0, 1])
        except ValueError:
            raised_f0 = True
        assert raised_f0, "phase1nn2_f1to4 must refuse fold 0"

        # Dry-run with missing fold-0 directory reports missing note; real submission fails loudly
        sub_script = str(Path(__file__).resolve().parent / "submit_stage2_prod.py")
        dry_res = subprocess.run(
            [
                sys.executable, sub_script,
                "--phase", "phase1nn2_f1to4",
                "--folds", "1,2,3,4",
                "--arms", "a_plr_tailfp_nodecor,b_ref_1ch_raw_disco",
                "--out-root", str(prod_root),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "[DRY-RUN] Total planned jobs for phase1nn2_f1to4: 8" in dry_res.stdout
        assert "--reuse-fold0-hpo" in dry_res.stdout
        real_fail = subprocess.run(
            [
                sys.executable, sub_script,
                "--phase", "phase1nn2_f1to4",
                "--folds", "1,2,3,4",
                "--arms", "a_plr_tailfp_nodecor,a_epart_tailfp_disco",
                "--npz", str(npz_p),
                "--out-root", str(prod_root),
            ],
            capture_output=True,
            text=True,
        )
        assert real_fail.returncode != 0, "Real phase1nn2_f1to4 submission must fail when fold0 is missing"

    print("[PASS] test_t22_fold0_screening_and_f1to4_submission")


def test_t22_neural_reuse_fold0_hpo_and_boot_ctx_error() -> None:
    """Task 22 JAX tests: boot_ctx=None raises RuntimeError (no 0.0 fallback) and #247 reuse_fold0_hpo mode."""
    import shutil
    from stage2_common import get_arm_spec, load_stage2_config
    from stage2_neural_backend import run_neural_fold

    cfg = load_stage2_config(Path(__file__).resolve().parent / "stage2_arms.yaml")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        npz_p = tmp / "syn_nn_t22.npz"
        d = _make_synthetic_dataset(npz_p, n_events=800, n_tab=160, seed=2209)

        # 1. Task-26 nit: boot_ctx is None under active decorrelation must raise RuntimeError (no fabricated 0.0)
        npz_no_qcd = tmp / "syn_no_qcd_va.npz"
        d_nq = {k: v.copy() for k, v in d.items()}
        va_f0_m = d_nq["fold"] == 1  # va_fold for test_fold=0
        va_qcd_m = va_f0_m & (d_nq["is_qcd"] == 1)
        # Move validation QCD out of decorrelation region fit_vsc >= 0.01
        d_nq["fit_vsc"][va_qcd_m] = 0.005
        np.savez(npz_no_qcd, **d_nq)

        sp_dec = get_arm_spec(cfg, "b_ref_1ch_raw_disco")
        sp_dec["hpo"]["decor_guard_boot_n"] = 20
        raised_bc = False
        try:
            run_neural_fold(
                sp_dec,
                npz_path=npz_no_qcd,
                out_root=tmp / "bc_fail",
                test_fold=0,
                hpo_trials=1,
                max_epochs_override=4,
                steps_per_epoch_override=3,
                batch_size_override=32,
                allow_cap_hit=True,
                smoke=True,
            )
        except RuntimeError as exc:
            if "Decorrelation guard bootstrap context unavailable" in str(exc):
                raised_bc = True
        assert raised_bc, "boot_ctx=None under active decorrelation must raise RuntimeError, not fabricate 0.0"

        # 2. #247 reuse_fold0_hpo end-to-end on PLR & EventParT
        for arm_name in ("a_plr_tailfp_nodecor", "b_ref_1ch_raw_disco"):
            sp = get_arm_spec(cfg, arm_name)
            if arm_name == "a_plr_tailfp_nodecor":
                sp["split"] = "1ch"
            sp["hpo"]["patience"] = 2
            sp["hpo"]["min_early_stop_epoch"] = 6
            sp["hpo"]["lr_floor_tail_epochs"] = 3
            sp["hpo"]["cosine_epochs"] = 6
            sp["hpo"]["max_epochs"] = 10
            sp["hpo"]["decor_guard_boot_n"] = 20

            out_root = tmp / f"reuse_{arm_name}"
            s0 = run_neural_fold(
                sp,
                npz_path=npz_p,
                out_root=out_root,
                test_fold=0,
                hpo_trials=2,
                batch_size_override=128,
                allow_cap_hit=False,
            )
            assert s0["converged"] is True
            assert s0["hpo_mode"] == "nested_fold_hpo"

            s1 = run_neural_fold(
                sp,
                npz_path=npz_p,
                out_root=out_root,
                test_fold=1,
                batch_size_override=128,
                reuse_fold0_hpo=True,
                allow_cap_hit=False,
            )
            assert s1["converged"] is True
            assert s1["hpo_mode"] == "reuse_fold0_hpo"
            assert s1["hpo_source_fold0_dir"] is not None
            for sn in s0["subsets"]:
                assert s1["subsets"][sn]["chosen_trial"] == s0["subsets"][sn]["chosen_trial"]
                assert s1["subsets"][sn]["chosen_hyperparams"] == s0["subsets"][sn]["chosen_hyperparams"]
                assert s1["subsets"][sn]["hpo_trials"] == []
                assert s1["subsets"][sn]["retrain"] is not None
                assert Path(s1["subsets"][sn]["ckpt_path"]).is_file()

            # Stage 3-4 model_loader can load the fold-1 reused checkpoint cleanly
            from stage34.model_loader import _load_neural_subsets
            from stage2_common import TARGET_CLASS_MAP

            n_cls = TARGET_CLASS_MAP[sp["target_mode"]]["n_classes"]
            loaded_f1, _ = _load_neural_subsets(
                family=sp["family"],
                target_mode=sp["target_mode"],
                n_classes=n_cls,
                summary=s1,
                fold_dir=out_root / arm_name / "fold1",
                allow_cpu_neural=True,
            )
            assert set(loaded_f1.keys()) == set(s1["subsets"].keys())

            # Fail loudly on test_fold=0, missing fold0, or unconverged fold0
            for bad_case in ("fold0", "missing", "unconverged"):
                raised_bad = False
                try:
                    if bad_case == "fold0":
                        run_neural_fold(
                            sp, npz_path=npz_p, out_root=out_root, test_fold=0,
                            batch_size_override=128, reuse_fold0_hpo=True,
                        )
                    elif bad_case == "missing":
                        run_neural_fold(
                            sp, npz_path=npz_p, out_root=tmp / "missing_f0", test_fold=1,
                            batch_size_override=128, reuse_fold0_hpo=True,
                        )
                    else:
                        bad_root = tmp / f"unconv_{arm_name}"
                        shutil.copytree(out_root, bad_root)
                        sp_json = bad_root / arm_name / "fold0" / "summary.json"
                        js_u = json.loads(sp_json.read_text())
                        js_u["converged"] = False
                        sp_json.write_text(json.dumps(js_u))
                        run_neural_fold(
                            sp, npz_path=npz_p, out_root=bad_root, test_fold=1,
                            batch_size_override=128, reuse_fold0_hpo=True,
                        )
                except (ValueError, FileNotFoundError, RuntimeError):
                    raised_bad = True
                assert raised_bad, f"reuse_fold0_hpo must fail loudly on {bad_case}"

    print("[PASS] test_t22_neural_reuse_fold0_hpo_and_boot_ctx_error")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("vvv", "jax"))
    args = ap.parse_args()
    if args.mode == "vvv":
        test_weight_normalization()
        test_multiclass_score_mapping_and_prior_correction()
        test_gbdt_and_blend_fold_leakage_and_xgb_bce_trees()
        test_iteration_cap_guard_and_trial_exclusion()
        test_aggregation_coverage_floors_attempts_and_phase2()
        test_r01_r05_r06_r07_r08_r10_r12_round2_behaviors()
        test_walltime_placement_and_s06_cleanup()
        test_k3_rule_and_supplementary_controls()
        test_t21_config_validation_and_phase1nn_folds()
        test_t23_gbdt_pass_win_stopping_and_selection()
        test_t22_fold0_screening_and_f1to4_submission()
    else:
        import gc
        import jax

        for fn in (
            test_epart_permutation_padding_met_and_incone_mask,
            test_decorrelation_mode_stratdisco_and_tailfp_stopgrad,
            test_neural_convergence_budget_strat_activity_and_isolation,
            test_epart_mask_flag_parity_unmasked_and_loader,
            test_t21_neural_recipe_schedule_dropout_sampler_decor_and_stopping,
            test_t22_neural_reuse_fold0_hpo_and_boot_ctx_error,
        ):
            fn()
            jax.clear_caches()
            gc.collect()
    print(f"=== ALL test_v26_training ({args.mode}) PASSED ===")


if __name__ == "__main__":
    main()
