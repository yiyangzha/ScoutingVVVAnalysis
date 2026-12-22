"""Unit tests for ExactFullSkimStats parity, bisection weight cap, log_zero_floor, QCD box support, and 2-pass CvM."""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from vvv.ml.train import _cap
from vvv_diffopt import cvm, model, objective, sr_init, stats, train, v2_train


def _make_synthetic_layout_and_arrays(seed=13, n_nom=128, n_jet=48):
    rng = np.random.default_rng(seed)
    edges = np.array([20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 200.0, 250.0])
    lay = objective.Layout(
        n_regions=4,
        n_bins=len(edges) - 1,
        n_samples=6,
        n_ratios=4,
        jet_variations=("jes_up", "jes_down"),
        window_bins=(2, 3, 4, 5),
        theory=False,
        smooth_vv=2.0,
    )
    scores_nom = rng.normal(0.0, 1.5, size=(n_nom, 7)).astype(np.float32)
    # Mark first half as strictly out-of-envelope deep-fail
    scores_nom[: n_nom // 2, 0] = -12.0
    scores_nom[: n_nom // 2, 6] = 8.0
    proc_nom = np.where(np.arange(n_nom) < n_nom // 2, np.int8(4), rng.choice([0, 1, 2, 3, 4], size=n_nom).astype(np.int8))
    # Ensure signal and VV stay inside the active envelope
    proc_nom[: n_nom // 2] = 4
    sample_nom = np.where(proc_nom == 4, np.int16(rng.choice([4, 5], size=n_nom)), np.int16(proc_nom))
    nom = {
        "mbin": rng.integers(0, lay.n_bins, size=n_nom, dtype=np.int16),
        "w": rng.uniform(0.5, 5.0, size=n_nom).astype(np.float64),
        "w2": rng.uniform(0.5, 25.0, size=n_nom).astype(np.float64),
        "proc": proc_nom,
        "sample": sample_nom,
        "ratios": rng.uniform(0.9, 1.1, size=(n_nom, lay.n_ratios)).astype(np.float32),
    }

    jets = []
    scores_jets = []
    for _ in lay.jet_variations:
        sj = rng.normal(0.0, 1.5, size=(n_jet, 7)).astype(np.float32)
        sj[: n_jet // 2, 0] = -12.0
        sj[: n_jet // 2, 6] = 8.0
        pj = np.where(np.arange(n_jet) < n_jet // 2, np.int8(4), rng.choice([0, 1, 2, 3, 4], size=n_jet).astype(np.int8))
        jets.append({
            "mbin": rng.integers(0, lay.n_bins, size=n_jet, dtype=np.int16),
            "w": rng.uniform(0.5, 4.0, size=n_jet).astype(np.float64),
            "w2": rng.uniform(0.5, 16.0, size=n_jet).astype(np.float64),
            "proc": pj,
        })
        scores_jets.append(sj)
    return lay, nom, jets, scores_nom, scores_jets


def test_exact_full_skim_stats_parity():
    lay, nom, jets, s_nom, s_jets = _make_synthetic_layout_and_arrays()
    pre = model.Preprocessor.fit(np.ones((4, 3), np.float32), np.ones(4), ["a", "b", "c"], {}, [])
    clf = model.Network(pre, [8], 6, 4, (0, 1), jax.random.PRNGKey(0))
    lo = np.full((3, 7), -2.0, dtype=np.float32)
    hi = np.full((3, 7), 2.0, dtype=np.float32)
    lo[:, 0] = np.array([1.0, 0.5, 0.0], dtype=np.float32)
    hi[:, 6] = np.array([-1.0, -0.5, 0.0], dtype=np.float32)
    use_lo = np.ones((3, 7), dtype=bool)
    use_hi = np.ones((3, 7), dtype=bool)
    bnet = model.IntervalBoxNetwork.from_classifier(
        clf, lo, hi, use_lo, use_hi, [1, 2, 3], temperature_scale=0.5, gate_mode="product"
    )

    # Brute force full runner over all events
    full_runner = sr_init.CachedScoreStatsRunner(lay, nom, jets, s_nom, s_jets, bnet, chunk_size=32, weight_dtype=np.float64)
    st_full_hard = full_runner.statistics(bnet.cuts, 1.0, True)
    st_full_soft = full_runner.statistics(bnet.cuts, 0.1, False)

    # Split into static out-of-envelope fail base_stats + active envelope
    n_half = len(nom["w"]) // 2
    env_nom = {k: v[n_half:] for k, v in nom.items()}
    s_env_nom = s_nom[n_half:]
    env_jets = [{k: v[len(ja["w"]) // 2:] for k, v in ja.items()} for ja in jets]
    s_env_jets = [sj[len(sj) // 2:] for sj in s_jets]

    base_nom_only = sr_init.CachedScoreStatsRunner(
        lay,
        {k: v[:n_half] for k, v in nom.items()},
        [{k: v[: len(ja["w"]) // 2] for k, v in ja.items()} for ja in jets],
        s_nom[:n_half],
        [sj[: len(sj) // 2] for sj in s_jets],
        bnet,
        chunk_size=32,
        weight_dtype=np.float64,
    ).statistics(bnet.cuts, 1.0, True)
    base_stats = {
        "T": np.asarray(base_nom_only["T"][:, 0, :]),
        "S2": np.asarray(base_nom_only["S2"][:, 0, :]),
        "Ts": np.asarray(base_nom_only["Ts"][:, 0, :]),
        "Ywin": np.asarray(base_nom_only["Ywin"][:, 0, :]),
        "Y2win": np.asarray(base_nom_only["Y2win"][:, 0, :]),
        "Yjet": np.asarray(base_nom_only["Yjet"][:, :, 0]),
        "Y2jet": np.asarray(base_nom_only["Y2jet"][:, :, 0]),
    }

    split_runner = sr_init.CachedScoreStatsRunner(
        lay, env_nom, env_jets, s_env_nom, s_env_jets, bnet, chunk_size=32, weight_dtype=np.float64, base_stats=base_stats
    )
    st_split_hard = split_runner.statistics(bnet.cuts, 1.0, True)
    st_split_soft = split_runner.statistics(bnet.cuts, 0.1, False)
    for k in st_full_hard:
        np.testing.assert_allclose(np.asarray(st_split_hard[k]), np.asarray(st_full_hard[k]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(st_split_soft[k]), np.asarray(st_full_soft[k]), rtol=1e-6, atol=1e-6)


def test_bisection_weight_cap_and_log_zero_floor():
    rng = np.random.default_rng(5)
    w = rng.lognormal(mean=0.0, sigma=2.5, size=2000)
    y = np.zeros(2000, dtype=np.int32)
    ref = _cap(w, y, 1, 20.0)
    got = v2_train._cap_preserve_total(w, 20.0)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    assert abs(got.sum() - w.sum()) < 1e-9

    x = np.array([[0.0, 10.0], [1e-3, 10.0], [0.05, 10.0], [5.0, 10.0], [-99.0, 20.0]], dtype=np.float32)
    pre = model.Preprocessor.fit_balanced(x, np.array([0, 0, 0, 1, 1]), np.ones(5), ["m", "pt"], {}, ["m"], n_classes=2)
    assert pre.log_zero_floor == 0.01
    out = np.asarray(pre(x))
    assert np.isclose(out[0, 0], out[1, 0], atol=1e-6)
    assert out[1, 0] < out[2, 0] < out[3, 0]  # monotonic with floor 0.01 (no Z=0 inversion)


def test_two_pass_cvm_parity_and_positive_qcd_guard():
    rng = np.random.default_rng(21)
    n_q = 600
    x_q = rng.normal(size=(n_q, 4)).astype(np.float32)
    masses = np.column_stack([rng.uniform(20, 250, n_q), rng.uniform(5, 100, n_q), rng.uniform(0.1, 0.9, n_q)]).astype(np.float32)
    w_q = rng.uniform(0.5, 3.0, size=n_q).astype(np.float32)
    tgt = cvm.prepare_cvm_targets(masses, w_q, n_bins=8)
    sb = cvm.soft_bin_memberships_np(masses, log_mask=tgt["log_mask"], edges=tgt["edges"], tau_edges=tgt["tau_edges"])
    rho = jnp.asarray(tgt["rho"])
    pre = model.Preprocessor.fit_balanced(x_q, rng.integers(0, 6, size=n_q), w_q, ["a", "b", "c", "d"], {}, [], n_classes=6)
    net = model.TabularResMLP(pre, 16, 1, 6, (0, 1), jax.random.PRNGKey(3), dropout_rate=0.0)

    def ref_loss(m):
        lg = m.class_logits(x_q, inference=True)
        return cvm.cvm_decorrelation_loss(lg, jnp.asarray(sb), jnp.asarray(w_q), rho, signal_classes=(0, 1), tau_score=0.20)

    v_ref, g_ref = eqx.filter_value_and_grad(ref_loss)(net)
    v_2p, g_2p = v2_train.full_qcd_cvm_value_and_grad(net, x_q, sb, w_q, rho, signal_classes=(0, 1), tau_score=0.20, chunk_size=128)
    assert abs(float(v_ref) - v_2p) < 1e-6
    for a, b in zip(jax.tree_util.tree_leaves(g_ref), jax.tree_util.tree_leaves(g_2p)):
        if a is not None and b is not None and jax.numpy.issubdtype(a.dtype, jax.numpy.floating):
            np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-3, atol=1e-4)

    # Empty QCD SR box recovery
    sc = rng.normal(0.0, 1.0, size=(200, 7)).astype(np.float32)
    pr = rng.choice([0, 4], p=[0.2, 0.8], size=200)
    sc[pr == 4, 6] = 1.5
    sc[pr == 0, 0] = 2.0
    sc[pr == 0, 6] = -1.5
    bnet = model.IntervalBoxNetwork.from_classifier(
        net,
        np.array([[1.0, -5, -5, -5, -5, -5, -5.0]], dtype=np.float32),
        np.array([[5.0, 5, 5, 5, 5, 5, -1.0]], dtype=np.float32),
        np.array([[True, False, False, False, False, False, False]]),
        np.array([[False, False, False, False, False, False, True]]),
        [1],
    )
    fixed = sr_init.ensure_positive_qcd_boxes(bnet, sc, pr, np.ones(200), min_qcd_yield=2.0, min_qcd_entries=3)
    part, _ = fixed.partition_from_scores(jnp.asarray(sc), 1.0, True, 0.0)
    assert int(((np.asarray(part)[:, 1] > 0.5) & (pr == 4)).sum()) >= 3


def test_two_stage_pretrain_and_blended_reload(tmp_path):
    rng = np.random.default_rng(99)
    n_tr, n_va = 300, 120
    feats = ["a", "b", "c", "d"]
    cfg_raw = {
        "output_dir": str(tmp_path),
        "signal_classes": ["VVV", "VH"],
        "categories": {"boosted3": {"n_sr": 3}},
        "pretrain": {"weight_cap": 20.0},
    }

    class _Cfg(dict):
        training = {
            "class_groups": {"VVV": ["s1"], "VH": ["s2"], "Top": ["t1"], "VV": ["v1"], "VJets": ["j1"], "QCD": ["q1"]},
            "categories": {"boosted3": {"features": feats, "clip_ranges": {}, "log_transform": []}},
        }

    cfg = _Cfg(cfg_raw)

    def _mk(n):
        return {
            "X": rng.normal(size=(n, 4)).astype(np.float32),
            "extra": np.column_stack([rng.uniform(20, 250, n), rng.uniform(5, 80, n), rng.uniform(0.1, 0.9, n)]).astype(np.float32),
            "w": rng.uniform(0.5, 3.0, size=n).astype(np.float64),
            "cls": np.tile(np.arange(6, dtype=np.int8), n // 6 + 1)[:n],
            "sample": np.tile(np.arange(6, dtype=np.int16), n // 6 + 1)[:n],
        }

    out_dir = tmp_path / "nn_two_stage"
    net, layout, info = v2_train.pretrain_classifier_two_stage(
        cfg,
        "boosted3",
        0,
        _mk(n_tr),
        _mk(n_va),
        out_dir,
        arch="tabular_res_mlp",
        width=16,
        depth=1,
        epochs_stage1=3,
        epochs_stage2=2,
        batch_size=64,
        qcd_chunk_size=32,
        decor_weight=0.35,
    )
    assert info["two_stage"] is True
    assert layout["log_zero_floor"] == 0.01
    net_rel, _ = model.load_network(out_dir / "pretrained.eqx")
    probe = np.ones((4, 4), np.float32)
    np.testing.assert_allclose(
        np.asarray(net.class_logits(probe, inference=True)),
        np.asarray(net_rel.class_logits(probe, inference=True)),
        rtol=1e-6,
        atol=1e-6,
    )

    # Also test BlendedClassifier(TabularResMLP + XGBTreeEnsemble) + IntervalBoxNetwork save/reload
    xgb_path = tmp_path / "mini_xgb.json"
    trees = [
        {
            "left_children": [-1],
            "right_children": [-1],
            "split_indices": [0],
            "split_conditions": [0.0],
            "default_left": [0],
            "base_weights": [0.1 * (c + 1)],
        }
        for c in range(6)
    ]
    xgb_path.write_text(json.dumps({
        "learner": {
            "learner_model_param": {"num_class": "6", "base_score": "0.5"},
            "gradient_booster": {"model": {"trees": trees, "tree_info": list(range(6))}},
        }
    }))
    xgb_mod = model.XGBTreeEnsemble.from_xgb_json(xgb_path, feats, {}, [], signal_classes=(0, 1))
    blend = model.BlendedClassifier(net_rel, xgb_mod, weight_nn=0.6, freeze_xgb=True, freeze_nn=False)
    box_blend = model.IntervalBoxNetwork.from_classifier(
        blend,
        np.zeros((2, 7), np.float32),
        np.ones((2, 7), np.float32),
        np.ones((2, 7), bool),
        np.zeros((2, 7), bool),
        [1, 2],
    )
    blend_dir = tmp_path / "blend_box"
    v2_train.save_interval_model(
        blend_dir,
        box_blend,
        layout,
        n_sr=2,
        fold=0,
        temperature_scale=0.5,
        min_temp_ratio=0.5,
        extra_meta={"arch": "blended_res_xgb", "xgb_json_path": str(xgb_path), "xgb_transform": {"clip_ranges": {}, "log_transform": []}, "blend_weight_nn": 0.6},
    )
    box_rel, _ = model.load_network(blend_dir / "finetuned.eqx")
    np.testing.assert_allclose(
        np.asarray(box_blend.classifier.class_logits(probe, inference=True)),
        np.asarray(box_rel.classifier.class_logits(probe, inference=True)),
        rtol=1e-6,
        atol=1e-6,
    )


if __name__ == "__main__":
    import tempfile

    test_exact_full_skim_stats_parity()
    test_bisection_weight_cap_and_log_zero_floor()
    test_two_pass_cvm_parity_and_positive_qcd_guard()
    with tempfile.TemporaryDirectory() as td:
        test_two_stage_pretrain_and_blended_reload(Path(td))
    print("test_exact_full_skim_stats PASSED", flush=True)
