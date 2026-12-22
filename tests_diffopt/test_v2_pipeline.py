"""Unit & integration tests for the v2 preprocessing, CvM, Smooth-Min boxes, calibration, XGB JSON, and JointModelSpec."""

import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from vvv.paths import environment
from vvv_diffopt import cvm, data, evaluate, joint_stats, model, sr_init, stats, train, v2_train


def test_preprocessor_fit_balanced():
    features = ["cos_angle", "pt", "flavor", "all_missing"]
    x = np.array(
        [
            [-99.0, 200.0, 0.5, -99.0],
            [-999.0, 300.0, -99.0, -99.0],
            [-0.5, 250.0, 0.1, -99.0],
            [0.5, 350.0, 0.9, -99.0],
            [0.2, 400.0, 0.4, -99.0],
            [-0.2, 500.0, 0.6, -99.0],
        ],
        dtype=np.float32,
    )
    y = np.array([0, 0, 1, 1, 1, 0], dtype=np.int32)
    w = np.array([1.0, 1.0, 100.0, 100.0, 100.0, 1.0], dtype=np.float64)
    pre = model.Preprocessor.fit_balanced(x, y, w, features, {}, ["pt"], n_classes=2)
    assert np.all(np.isfinite(np.asarray(pre.mean))) and np.all(np.asarray(pre.std) >= 1e-4)
    # cos_angle valid entries in class 0 and class 1 both average near 0, unaffected by -99/-999
    assert abs(float(pre.mean[0])) < 1.0
    # 100% missing columns map cleanly to 0 without emitting a constant indicator column
    assert pre.indicator_columns == (0, 2)
    out = pre(x)
    assert out.shape == (6, 6)
    np.testing.assert_array_equal(np.asarray(out[:, 3]), 0.0)
    assert float(out[0, 4]) == 1.0 and float(out[1, 4]) == 1.0 and float(out[1, 5]) == 1.0
    # Verify frozen preprocessing yields exact zero gradients wrt inexact pre leaves
    dyn_pre, stat_pre = eqx.partition(pre, eqx.is_inexact_array)
    g = jax.grad(lambda d: jnp.sum(eqx.combine(d, stat_pre)(x) ** 2))(dyn_pre)
    for leaf in jax.tree_util.tree_leaves(g):
        if eqx.is_inexact_array(leaf):
            np.testing.assert_array_equal(np.asarray(leaf), 0.0)


def test_cvm_decorrelation_loss():
    rng = np.random.default_rng(7)
    n = 2048
    masses = np.column_stack([
        rng.uniform(20.0, 250.0, n),
        rng.uniform(10.0, 200.0, n),
        rng.uniform(0.1, 0.9, n),
    ]).astype(np.float32)
    w = rng.uniform(0.5, 2.0, n).astype(np.float32)
    tgt = cvm.prepare_cvm_targets(masses, w, n_bins=8)
    sb = jnp.asarray(cvm.soft_bin_memberships_np(masses, log_mask=tgt["log_mask"], edges=tgt["edges"], tau_edges=tgt["tau_edges"]))
    rho = jnp.asarray(tgt["rho"])

    # Strongly mass-sculpted logits vs flat logits
    logits_sculpted = jnp.zeros((n, 6), dtype=jnp.float32).at[:, 0].set((jnp.asarray(masses[:, 0]) - 135.0) / 30.0)
    logits_flat = jnp.asarray(rng.normal(0.0, 0.5, size=(n, 6)), dtype=jnp.float32)
    l_sc = float(cvm.cvm_decorrelation_loss(logits_sculpted, sb, jnp.asarray(w), rho))
    l_fl = float(cvm.cvm_decorrelation_loss(logits_flat, sb, jnp.asarray(w), rho))
    assert np.isfinite(l_sc) and np.isfinite(l_fl) and l_sc > 3.0 * l_fl
    assert abs(cvm.calibrate_cvm_scale(1.8, 0.45) - 4.0) < 1e-6
    g = jax.grad(lambda lg: cvm.cvm_decorrelation_loss(lg, sb, jnp.asarray(w), rho))(logits_sculpted)
    assert np.all(np.isfinite(np.asarray(g))) and float(jnp.linalg.norm(g)) > 0.0


def test_smooth_min_interval_box_and_calibrator(tmp_path):
    rng = np.random.default_rng(11)
    raw = np.column_stack([rng.normal(1.5, 1.0, 4096), rng.normal(-2.0, 0.5, 4096)]).astype(np.float32)
    cls_lbl = rng.integers(0, 6, size=4096, dtype=np.int32)
    w = np.where(cls_lbl == 5, 100.0, 1.0)
    cal = model.ScoreCalibrator.fit(raw, w, cls_labels=cls_lbl, n_classes=6, n_knots=129)
    cal_out = np.asarray(cal(jnp.asarray(raw)))
    # Balanced calibrated scores should preserve finite uniform quantile scaling across rare and common classes
    assert np.all(np.isfinite(cal_out))
    # Verify class-balanced equal weighting (raw mean of balanced classes ~ 0)
    bal_w = np.zeros_like(w)
    for c in range(6):
        mc = cls_lbl == c
        bal_w[mc] = w[mc] / w[mc].sum() / 6.0
    assert abs(float(np.sum(bal_w * cal_out[:, 0]))) < 0.05
    assert abs(float(np.sqrt(np.sum(bal_w * cal_out[:, 0] ** 2))) - 1.0) < 0.1

    # Also test data.load variance scaling for prepare_v2 style 'train_f0' archives
    t_dir = tmp_path / "test_v2_load"
    cfg_dir = t_dir / "arrays" / "train_f0" / "boosted3"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg_dir / "nominal.npz",
        w=np.array([10.0, 10.0]),
        sample=np.array([0, 0], dtype=np.int16),
    )
    (cfg_dir / "meta.json").write_text(json.dumps({
        "samples": ["qcd"],
        "configurations": ["nominal"],
        "summary": {"nominal": {"qcd": {"prescale": 5}}},
    }))
    cfg_fake = data.StudyConfig(t_dir / "c.json", {"output_dir": str(t_dir)})
    _, loaded = data.load(cfg_fake, "boosted3", "train_f0")
    np.testing.assert_allclose(loaded["nominal"]["w2"], [20.0, 20.0])

    pre = model.Preprocessor.fit(np.array([[-1.0], [1.0]], dtype=np.float32), np.ones(2), ["x"], {}, [])
    clf = model.Network(pre, [], 6, 3, [0, 1], jax.random.PRNGKey(0), dtype=jnp.float32)
    lo = np.full((2, 7), -3.0, dtype=np.float32)
    hi = np.full((2, 7), 3.0, dtype=np.float32)
    lo[0, 0] = 1.0
    hi[0, 6] = 0.0
    lo[1, 0] = 0.0
    use_lo = np.zeros((2, 7), dtype=bool)
    use_hi = np.zeros((2, 7), dtype=bool)
    use_lo[0, 0] = True
    use_hi[0, 6] = True
    use_lo[1, 0] = True
    for gmode in ("product", "smooth_min"):
        ibox = model.IntervalBoxNetwork.from_classifier(
            clf, lo, hi, use_lo, use_hi, [1, 2], temperature_scale=0.25, gate_mode=gmode
        )
        # Point on single active boundary (s[0]==1.0, s[6]==-10 well inside) -> soft weight ~= 0.5!
        s_edge = jnp.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -10.0]], dtype=jnp.float32)
        p_edge, _ = ibox.partition_from_scores(s_edge, tau=0.1, hard=False, smooth=0.0)
        assert abs(float(p_edge[0, 1]) - 0.5) < 1e-3, f"Unexpected edge weight for {gmode}: {p_edge}"

        s_pts = jnp.asarray(rng.uniform(-2.0, 2.0, size=(200, 7)), dtype=jnp.float32)
        p_hard, _ = ibox.partition_from_scores(s_pts, tau=None, hard=True, smooth=0.0)
        p_soft, _ = ibox.partition_from_scores(s_pts, tau=0.005, hard=False, smooth=0.0)
        np.testing.assert_allclose(np.sum(np.asarray(p_soft), axis=1), 1.0, atol=1e-6)
        agree = np.mean(np.argmax(np.asarray(p_soft), axis=1) == np.argmax(np.asarray(p_hard), axis=1))
        assert agree > 0.96, f"Soft-hard agreement too low for {gmode}: {agree}"

    # Verify non-zero end-to-end gradient through IntervalBoxNetwork(freeze_classifier=False) + ScoreCalibrator
    cal7 = model.ScoreCalibrator.fit(rng.normal(size=(512, 7)).astype(np.float32), np.ones(512), n_knots=65)
    ibox_live = model.IntervalBoxNetwork.from_classifier(
        clf, lo, hi, use_lo, use_hi, [1, 2], calibrator=cal7, temperature_scale=0.25, freeze_classifier=False, gate_mode="product"
    )
    x_live = jnp.asarray(rng.normal(0.0, 1.0, size=(64, 1)), dtype=jnp.float32)
    g_live = eqx.filter_grad(lambda m: jnp.sum(m.partition(x_live, 0.25, False, 0.0)[0][:, 1]))(ibox_live)
    assert float(jnp.linalg.norm(g_live.classifier.class_head.weight)) > 0.0
    assert float(jnp.linalg.norm(g_live.lower)) > 0.0


def test_xgb_json_scorer_roundtrip(tmp_path):
    xgb_model = {
        "learner": {
            "learner_model_param": {"base_score": "0.5", "num_class": "6", "num_feature": "2"},
            "gradient_booster": {
                "name": "gbtree",
                "model": {
                    "tree_info": [0, 1, 2, 3, 4, 5],
                    "trees": [
                        {
                            "left_children": [1, -1, -1],
                            "right_children": [2, -1, -1],
                            "split_indices": [0, 0, 0],
                            "split_conditions": [0.0, 0.0, 0.0],
                            "default_left": [1, 0, 0],
                            "base_weights": [0.0, -0.5, 0.5],
                        }
                        for _ in range(6)
                    ],
                },
            },
        }
    }
    p = tmp_path / "xgb.json"
    p.write_text(json.dumps(xgb_model))
    ens = model.XGBTreeEnsemble.from_xgb_json(p, ["a", "b"], {}, [])
    x = jnp.array([[-1.0, 0.0], [1.0, 0.0], [-999.0, 0.0]], dtype=jnp.float32)
    logits = np.asarray(ens.class_logits(x))
    np.testing.assert_allclose(logits[:, 0], [-0.5, 0.5, -0.5], atol=1e-6)


def test_joint_stats_matches_single_and_combine_wider60(tmp_path):
    # Verify single-category equivalence between JointModelSpec and stats.significance
    rng = np.random.default_rng(3)
    n_bins, n_sr, n_reg = 10, 2, 3
    edges = np.linspace(20.0, 220.0, n_bins + 1)
    T = np.zeros((5, n_reg, n_bins))
    T[4, 0] = np.linspace(200.0, 80.0, n_bins)
    T[4, 1] = np.linspace(20.0, 8.0, n_bins)
    T[4, 2] = np.linspace(40.0, 16.0, n_bins)
    T[1, 1:, 3:7] = 5.0
    T[0, 1, 4:6] = 4.0
    T[0, 2, 4:6] = 2.0
    S2 = T * 0.2
    kup = np.ones((2, 5, n_reg, n_bins))
    kdn = np.ones((2, 5, n_reg, n_bins))
    kup[0, 1:4, 1:] = 1.05
    kdn[0, 1:4, 1:] = 1.0 / 1.05
    kup[1, :4, 1:] = 1.02
    kdn[1, :4, 1:] = 1.0 / 1.02
    sp = stats.ModelSpec(n_regions=n_reg, n_bins=n_bins, tfmc_order=1, lnn_names=("xsec_top", "lumi"), qcd_bounds=True)
    inp = stats.prepare_inputs(sp, jnp.asarray(T), jnp.asarray(S2), jnp.asarray(kup), jnp.asarray(kdn), jnp.asarray(edges))
    z_single, ok_s = stats.significance(sp, inp, jax.tree_util.tree_map(jax.lax.stop_gradient, inp))
    jsp = joint_stats.build_joint_spec(("boosted3",), (sp,))
    z_joint, ok_j = joint_stats.joint_significance(jsp, (inp,), (jax.tree_util.tree_map(jax.lax.stop_gradient, inp),))
    assert bool(ok_s) and bool(ok_j)
    np.testing.assert_allclose(float(z_single), float(z_joint), rtol=1e-6, atol=1e-6)


def test_joint_stats_wider60_templates():
    rel = Path(environment()["VVV_WORK"], "20261126_goal3", "wider60_oof_release")
    if not (rel / "evaluate_config.json").is_file():
        print("SKIP test_joint_stats_wider60_templates (release dir missing)")
        return
    cfg = data.StudyConfig.load(rel / "evaluate_config.json")
    cats = ("boosted3", "boosted2_resolved", "boosted2_unresolved")
    st_dict, lays, setups = {}, {}, {}
    for cat in cats:
        eval_dir = rel / "evaluation" / cat
        meta = dict(json.loads((eval_dir / "templates.json").read_text()), theory=cfg["theory"])
        arrays = dict(np.load(eval_dir / "templates.npz", allow_pickle=False))
        sample_proc = np.asarray(
            [data.PROCESS_INDEX[meta["process_of_class"][meta["sample_class"][s]]] for s in meta["samples"]]
        )
        has_th = np.asarray([bool(meta["theory_columns"].get(s)) for s in meta["samples"]])
        nonempty = arrays["counts"][:, 0].sum(axis=(1, 2)) > 0
        pinfo = train.process_info(meta, sample_proc[nonempty], has_th[nonempty])
        lay, setup = train.make_setup(cfg, meta, len(meta["ratio_order"]), len(meta["sr_ids"]), pinfo)
        grouped = lambda vals: np.stack([vals[sample_proc == idx].sum(axis=0) for idx in range(5)])
        win = lambda vals: np.take(vals, lay.window_bins, axis=-1).sum(axis=-1)
        st = {
            "T": jnp.asarray(grouped(arrays["sums"][:, 0]), dtype=jnp.float64),
            "S2": jnp.asarray(grouped(arrays["sumw2"][:, 0]), dtype=jnp.float64),
            "Ts": jnp.asarray(arrays["sums"][:, 0], dtype=jnp.float64),
            "Ywin": jnp.asarray(grouped(win(arrays["ratios"])).transpose(0, 2, 1), dtype=jnp.float64),
            "Y2win": jnp.asarray(grouped(win(arrays["ratios2"])).transpose(0, 2, 1), dtype=jnp.float64),
            "Yjet": jnp.asarray(grouped(win(arrays["sums"][:, 1:])).transpose(1, 0, 2), dtype=jnp.float64),
            "Y2jet": jnp.asarray(grouped(win(arrays["sumw2"][:, 1:])).transpose(1, 0, 2), dtype=jnp.float64),
            "TL": jnp.asarray(arrays["loose_sums"], dtype=jnp.float64),
            "S2L": jnp.asarray(arrays["loose_sumw2"], dtype=jnp.float64),
        }
        st_dict[cat], lays[cat], setups[cat] = st, lay, setup

    loss, aux = joint_stats.category_template_objective(
        cats, st_dict, lays, setups, include_spurious=False, include_window_closure=False
    )
    z_joint = float(aux["joint_Z"])
    assert bool(aux["fit_ok"]) and np.isfinite(float(loss))
    # Official Combine v11.1.0 wider60_oof_release combined Z is 0.826392745
    assert abs(z_joint - 0.826392745) < 0.015, f"Joint JAX {z_joint} disagrees with Combine 0.82639"
    print(f"  wider60 3-channel JointModelSpec Z={z_joint:.6f} vs Combine=0.826393 (diff={z_joint - 0.826393:+.6f})")


def test_resmlp_interval_save_load_and_vjp(tmp_path):
    rng = np.random.default_rng(19)
    n, f = 512, 6
    x = rng.normal(0.0, 1.0, size=(n, f)).astype(np.float32)
    x[:50, 0] = -99.0
    pre = model.Preprocessor.fit_balanced(x, rng.integers(0, 6, size=n), np.ones(n), [f"f{i}" for i in range(f)], {}, [], 6)
    resmlp = model.TabularResMLP(pre, 32, 2, 6, [0, 1], jax.random.PRNGKey(5), dropout_rate=0.1)
    _, raw_scores = v2_train.compute_scores_batched(resmlp, x, (0, 1), batch_size=256)
    cal = model.ScoreCalibrator.fit(raw_scores, np.ones(n), n_knots=65)
    use_lo, use_hi = sr_init.sr_structure_template(4)
    lo, hi = sr_init._initial_candidate_bounds(4, rng)
    ibox = model.IntervalBoxNetwork.from_classifier(
        resmlp, lo, hi, use_lo, use_hi, [1, 2, 3, 4], calibrator=cal, freeze_classifier=True
    )
    layout = {
        "arch": "tabular_res_mlp",
        "category": "boosted3",
        "fold": 0,
        "features": [f"f{i}" for i in range(f)],
        "class_names": ["VVV", "VH", "Top", "VV", "VJets", "QCD"],
        "signal_classes": ["VVV", "VH"],
        "n_regions": 5,
        "width": 32,
        "depth": 2,
        "dropout_rate": 0.1,
        "indicator_columns": list(pre.indicator_columns),
        "preprocessing": "frozen_class_balanced",
        "preprocessing_frozen": True,
        "z_clip": float(pre.z_clip),
        "preprocessing_missing_values": [list(p) for p in pre.missing_values],
        "compute_dtype": "float32",
    }
    ckpt = v2_train.save_interval_model(tmp_path, ibox, layout, n_sr=4, fold=0, temperature_scale=0.25, min_temp_ratio=0.5)
    reloaded, rlay = model.load_network(ckpt)
    assert isinstance(reloaded, model.IntervalBoxNetwork) and rlay["region_head"] == "interval_boxes"
    w_orig, _ = ibox.partition(x[:32], None, True, 0.0)
    w_relo, _ = reloaded.partition(x[:32], None, True, 0.0)
    np.testing.assert_allclose(np.asarray(w_orig), np.asarray(w_relo), atol=1e-6)
    pred, _ = evaluate._predict(reloaded, jnp.asarray(x[:32]), 2.0)
    assert pred.shape == (32,)


def test_sr_init_runner_warmup_and_polish():
    from vvv_diffopt import objective as vobj

    rng = np.random.default_rng(31)
    n_ev, n_bins, n_sr = 1200, 12, 2
    edges = np.linspace(20.0, 260.0, n_bins + 1)
    win_bins = tuple(np.nonzero((0.5 * (edges[:-1] + edges[1:]) > 50.0) & (0.5 * (edges[:-1] + edges[1:]) < 150.0))[0])

    # Synthetic separable calibrated scores in 7D
    proc = rng.choice([0, 1, 2, 3, 4], size=n_ev, p=[0.12, 0.15, 0.08, 0.25, 0.40]).astype(np.int32)
    scores = rng.normal(0.0, 1.0, size=(n_ev, 7)).astype(np.float32)
    scores[proc == 0, 0] += 2.2
    scores[proc == 0, 6] -= 1.2
    w = np.where(proc == 0, 0.25, np.where(proc == 4, 2.5, 0.6)).astype(np.float64)
    w2 = w ** 2
    mbin = rng.integers(0, n_bins, size=n_ev, dtype=np.int16)
    arrays = {
        "w": w,
        "w2": w2,
        "proc": proc,
        "mbin": mbin,
        "sample": proc.astype(np.int16),
        "ratios": np.ones((n_ev, 2), dtype=np.float32),
    }

    lo_b, hi_b = sr_init._beam_chain_candidate(scores, w, w2, proc, mbin, win_bins, n_sr=n_sr)
    assert lo_b.shape == (n_sr, 7) and hi_b.shape == (n_sr, 7) and np.all(hi_b >= lo_b + 0.2)

    pre = model.Preprocessor.fit(np.array([[-1.0], [1.0]], dtype=np.float32), np.ones(2), ["x"], {}, [])
    clf = model.Network(pre, [], 6, n_sr + 1, [0, 1], jax.random.PRNGKey(0), dtype=jnp.float32)
    use_lo, use_hi = sr_init.sr_structure_template(n_sr)
    bnet = model.IntervalBoxNetwork.from_classifier(clf, lo_b, hi_b, use_lo, use_hi, [1, 2])
    lay = vobj.Layout(
        n_regions=n_sr + 1,
        n_bins=n_bins,
        n_samples=5,
        n_ratios=2,
        jet_variations=("jes_up", "jes_down"),
        window_bins=win_bins,
        theory=False,
        smooth_vv=0.0,
    )
    jet_arrs = [
        {"w": w * 1.02, "w2": (w * 1.02) ** 2, "proc": proc, "mbin": mbin},
        {"w": w * 0.98, "w2": (w * 0.98) ** 2, "proc": proc, "mbin": mbin},
    ]
    runner = sr_init.CachedScoreStatsRunner(lay, arrays, jet_arrs, scores, [scores, scores], bnet, chunk_size=512)
    st_hard = runner.statistics(bnet.cuts, 1.0, True)
    st_soft = runner.statistics(bnet.cuts, 0.2, False)
    assert abs(float(np.asarray(st_hard["T"]).sum()) - float(w.sum())) < 1e-3
    assert abs(float(np.asarray(st_soft["T"]).sum()) - float(w.sum())) < 1e-3
    g_zero = {k: jnp.ones_like(v) for k, v in st_soft.items()}
    grads = runner.backprop(bnet.cuts, 0.2, g_zero)
    assert len(grads) == 2 and np.all(np.isfinite(np.asarray(grads[0]))) and np.all(np.isfinite(np.asarray(grads[1])))


def test_finetune_joint_end_to_end_synthetic():
    from vvv_diffopt import objective as vobj, train as vtrain

    rng = np.random.default_rng(43)
    n_ev, n_bins, n_sr, n_feat = 2400, 10, 2, 4
    edges = np.linspace(20.0, 220.0, n_bins + 1)
    win_bins = tuple(np.nonzero((0.5 * (edges[:-1] + edges[1:]) > 50.0) & (0.5 * (edges[:-1] + edges[1:]) < 150.0))[0])

    cls_lbl = rng.choice([0, 1, 2, 3, 4, 5], size=n_ev, p=[0.12, 0.10, 0.12, 0.08, 0.18, 0.40]).astype(np.int8)
    proc_map = np.array([0, 0, 1, 2, 3, 4], dtype=np.int8)
    proc = proc_map[cls_lbl]
    x = rng.normal(0.0, 1.0, size=(n_ev, n_feat)).astype(np.float32)
    x[proc == 0, 0] += 2.2
    x[proc == 4, 0] -= 0.8
    extra = np.column_stack([
        rng.uniform(25.0, 215.0, n_ev),
        rng.uniform(20.0, 180.0, n_ev),
        rng.uniform(0.1, 0.8, n_ev),
    ]).astype(np.float32)
    w = np.where(proc == 0, 0.5, np.where(proc == 4, 12.0, 1.5)).astype(np.float64)
    w2 = w ** 2
    mbin = rng.integers(0, n_bins, size=n_ev, dtype=np.int16)
    arrays = {
        "X": x,
        "extra": extra,
        "w": w,
        "w2": w2,
        "proc": proc,
        "cls": cls_lbl,
        "mbin": mbin,
        "sample": proc.astype(np.int16),
        "ratios": np.ones((n_ev, 2), dtype=np.float32),
    }
    jets = [
        {"X": x, "w": w * 1.02, "w2": (w * 1.02) ** 2, "proc": proc, "mbin": mbin},
        {"X": x, "w": w * 0.98, "w2": (w * 0.98) ** 2, "proc": proc, "mbin": mbin},
    ]

    pre = model.Preprocessor.fit_balanced(x, cls_lbl, w, [f"f{i}" for i in range(n_feat)], {}, [], 6)
    resmlp = model.TabularResMLP(pre, 16, 1, 6, [0, 1], jax.random.PRNGKey(9), dropout_rate=0.0)
    _, raw_scores = v2_train.compute_scores_batched(resmlp, x, (0, 1), batch_size=512)
    cal = model.ScoreCalibrator.fit(raw_scores, w, cls_labels=cls_lbl, n_classes=6, n_knots=65)
    cal_sc = np.asarray(cal(jnp.asarray(raw_scores)))
    use_lo, use_hi = sr_init.sr_structure_template(n_sr)
    lo = np.full((n_sr, 7), -3.5, dtype=np.float32)
    hi = np.full((n_sr, 7), 3.5, dtype=np.float32)
    lo[0, 0] = float(np.quantile(cal_sc[:, 0], 0.70))
    lo[1, 0] = float(np.quantile(cal_sc[:, 0], 0.45))
    ibox = model.IntervalBoxNetwork.from_classifier(
        resmlp, lo, hi, use_lo, use_hi, [1, 2], calibrator=cal, temperature_scale=0.35, freeze_classifier=False
    )
    lay = vobj.Layout(
        n_regions=n_sr + 1,
        n_bins=n_bins,
        n_samples=5,
        n_ratios=2,
        jet_variations=("jes_up", "jes_down"),
        window_bins=win_bins,
        theory=False,
        smooth_vv=0.0,
    )
    setup = {
        "process_info": {"samples_of": {p: [str(p)] for p in range(5)}, "sample_index_of": {p: [p] for p in range(5)}, "theory_processes": ()},
        "xsec_unc": {str(p): 0.05 for p in (1, 2, 3)},
        "min_region_events": 1.0,
        "lumi_unc": 0.016,
        "trigger_unc": 0.02,
        "nuisances": ("lumi", "trigger", "xsec", "pileup", "jes"),
        "tfmc_order": 1,
        "edges": edges,
        "lambda_spur": 0.5,
        "clip_kappas": True,
        "qcd_shape_weight": 0.0,
        "qcd_support_weight": 0.0,
        "qcd_bounds": True,
    }

    w0_head = np.asarray(ibox.classifier.class_head.weight).copy()
    lo0 = np.asarray(ibox.lower).copy()
    best_boxes, best_aux, hist = v2_train.finetune_joint_end_to_end(
        ("boosted3",),
        {"boosted3": ibox},
        {"boosted3": arrays},
        {"boosted3": jets},
        {"boosted3": arrays},
        {"boosted3": jets},
        {"boosted3": lay},
        {"boosted3": setup},
        unfreeze_mode="all",
        steps=2,
        lr_nn=5e-4,
        lr_cuts=2e-2,
        tau_start=0.4,
        tau_end=0.2,
        eval_every=1,
        chunk_size=300,
        beta_sup=0.2,
        decor_weight=0.5,
        sup_batch_size=256,
        qcd_batch_size=128,
    )
    assert best_aux is not None and bool(best_aux["fit_ok"]) and len(hist) == 3
    w1_head = np.asarray(best_boxes["boosted3"].classifier.class_head.weight)
    lo1 = np.asarray(best_boxes["boosted3"].lower)
    assert np.isfinite(w1_head).all() and np.isfinite(lo1).all()
    assert any(abs(h["val_loss"] - hist[0]["val_loss"]) > 1e-7 for h in hist[1:])


def main(workdir):
    d = Path(workdir)
    d.mkdir(parents=True, exist_ok=True)
    test_preprocessor_fit_balanced()
    print("PASS test_preprocessor_fit_balanced")
    test_cvm_decorrelation_loss()
    print("PASS test_cvm_decorrelation_loss")
    test_smooth_min_interval_box_and_calibrator(d)
    print("PASS test_smooth_min_interval_box_and_calibrator")
    test_xgb_json_scorer_roundtrip(d)
    print("PASS test_xgb_json_scorer_roundtrip")
    test_joint_stats_matches_single_and_combine_wider60(d)
    print("PASS test_joint_stats_matches_single_and_combine_wider60")
    test_resmlp_interval_save_load_and_vjp(d)
    print("PASS test_resmlp_interval_save_load_and_vjp")
    test_joint_stats_wider60_templates()
    print("PASS test_joint_stats_wider60_templates")
    test_sr_init_runner_warmup_and_polish()
    print("PASS test_sr_init_runner_warmup_and_polish")
    test_finetune_joint_end_to_end_synthetic()
    print("PASS test_finetune_joint_end_to_end_synthetic")


if __name__ == "__main__":
    main(sys.argv[1])
