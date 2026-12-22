"""Unit and integration tests for blinded fail+sideband Data-driven QCD (v24)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import joint_stats, model as vmodel, objective as vobj, sr_init, stats

jax.config.update("jax_enable_x64", True)

EDGES = np.arange(20.0, 251.0, 10.0)
J = len(EDGES) - 1
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
WINDOW_BINS = tuple(i for i, c in enumerate(CENTRES) if 50.0 <= c <= 150.0)
SIDEBAND_MASK = jnp.asarray([i not in WINDOW_BINS for i in range(J)], dtype=bool)


def _synthetic_mc_and_data(n_sr=2):
    peak = np.exp(-0.5 * ((CENTRES - 85.0) / 10.0) ** 2)
    falling = 1.5e5 * np.exp(-CENTRES / 55.0)
    T = np.zeros((vobj.P, n_sr + 1, J), dtype=np.float64)
    S2 = np.zeros_like(T)
    T[stats.QCD, 0] = falling
    for r in range(1, n_sr + 1):
        T[stats.QCD, r] = falling * (0.012 / r) * np.exp(0.0015 * (CENTRES - 100.0))
        T[stats.SIGNAL, r] = 28.0 * peak / r
        T[1, r] = 40.0 * np.exp(-CENTRES / 100.0)
        T[2, r] = 18.0 * peak
        T[3, r] = 35.0 * peak
    T[stats.SIGNAL, 0] = 4.0 * peak
    T[1:4, 0] = 600.0 * np.exp(-CENTRES / 80.0)
    S2[:] = T * 0.08  # MC weights ~ 0.08

    # Blinded real Data (lumi scaled by e.g. 255.8/27.51 = 9.3, smooth QCD + EWK)
    ewk_T = T[1:stats.QCD].sum(axis=0)
    data_qcd = np.zeros((n_sr + 1, J), dtype=np.float64)
    data_qcd[0] = falling * 1.15
    for r in range(1, n_sr + 1):
        data_qcd[r] = falling * (0.010 / r) * np.exp(0.002 * (CENTRES - 100.0))
    data_T = data_qcd + ewk_T
    data_S2 = data_T * 9.3
    return jnp.asarray(T), jnp.asarray(S2), jnp.asarray(data_T), jnp.asarray(data_S2)


def _kappas(spec, n_sr):
    up = np.ones((len(spec.lnn_names), vobj.P, n_sr + 1, J), dtype=np.float64)
    down = np.ones_like(up)
    up[0, :4] = 1.016
    down[0, :4] = 1.0 / 1.016
    up[1, 1:4] = 1.10
    down[1, 1:4] = 0.90
    return jnp.asarray(up), jnp.asarray(down)


def test_strict_blinding_invariance_forward_and_grad():
    n_sr = 2
    spec = stats.ModelSpec(n_regions=n_sr + 1, n_bins=J, tfmc_order=2, lnn_names=("lumi", "bkg"), qcd_bounds=True)
    T, S2, data_T, data_S2 = _synthetic_mc_and_data(n_sr)
    up, down = _kappas(spec, n_sr)

    win = np.asarray(WINDOW_BINS, dtype=np.int32)
    data_T_zero = data_T.at[1:, win].set(0.0)
    data_S2_zero = data_S2.at[1:, win].set(0.0)
    data_T_poison = data_T.at[1:, win].set(1.0e9)
    data_S2_poison = data_S2.at[1:, win].set(1.0e12)

    def eval_fn(T_in, dT_in, dS2_in):
        inp = stats.prepare_inputs(
            spec, T_in, S2, up, down, jnp.asarray(EDGES),
            data_qcd_T=dT_in, data_qcd_S2=dS2_in, sideband_mask=SIDEBAND_MASK,
        )
        fixed = jax.tree_util.tree_map(jax.lax.stop_gradient, inp)
        z, ok = stats.significance(spec, inp, fixed)
        return z, (inp["F"], inp["shape"], inp["n0"], inp["tf_modes"], ok)

    z0, aux0 = jax.jit(lambda: eval_fn(T, data_T_zero, data_S2_zero))()
    z1, aux1 = jax.jit(lambda: eval_fn(T, data_T_poison, data_S2_poison))()
    assert bool(aux0[-1]) and bool(aux1[-1])
    assert float(z0) == float(z1), (float(z0), float(z1))
    for a, b in zip(aux0[:-1], aux1[:-1]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    g0 = jax.jit(jax.grad(lambda dT: eval_fn(T, dT, data_S2_zero)[0]))(data_T_zero)
    g1 = jax.jit(jax.grad(lambda dT: eval_fn(T, dT, data_S2_poison)[0]))(data_T_poison)
    np.testing.assert_array_equal(np.asarray(g0[1:, win]), 0.0)
    assert np.any(np.asarray(g0[0, win]) != 0.0)
    np.testing.assert_array_equal(np.asarray(g0), np.asarray(g1))

    gT0 = jax.jit(jax.grad(lambda Tin: eval_fn(Tin, data_T_zero, data_S2_zero)[0]))(T)
    gT1 = jax.jit(jax.grad(lambda Tin: eval_fn(Tin, data_T_poison, data_S2_poison)[0]))(T)
    np.testing.assert_array_equal(np.asarray(gT0), np.asarray(gT1))
    print(f"[PASS] Strict blinding invariance: Z={float(z0):.6f}, zero window grad verified bit-exact.")


def test_objective_and_joint_dual_truth():
    n_sr = 2
    T, S2, data_T, data_S2 = _synthetic_mc_and_data(n_sr)
    lay = vobj.Layout(
        n_regions=n_sr + 1, n_bins=J, n_samples=4, n_ratios=0, jet_variations=(),
        window_bins=WINDOW_BINS, theory=False, smooth_vv=0.0,
    )
    Ts = jnp.zeros((4, n_sr + 1, J), dtype=jnp.float64)
    Ts = Ts.at[0].set(T[0]).at[1].set(T[1]).at[2].set(T[2]).at[3].set(T[3])
    win_arr = jnp.zeros((vobj.P, n_sr + 1, 0), dtype=jnp.float64)
    st_base = {
        "T": T, "S2": S2, "Ts": Ts, "Ywin": win_arr, "Y2win": win_arr,
        "Yjet": jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
        "Y2jet": jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
    }
    setup = {
        "process_info": {
            "samples_of": {1: ("top_s",), 2: ("vv_s",), 3: ("vjets_s",)},
            "sample_index_of": {1: (1,), 2: (2,), 3: (3,)},
            "theory_processes": (),
        },
        "xsec_unc": {"top_s": 0.05, "vv_s": 0.05, "vjets_s": 0.10},
        "min_region_events": 1.0,
        "lumi_unc": 0.016,
        "trigger_unc": 0.02,
        "nuisances": ["lumi", "trigger", "xsec", "autoMCStats"],
        "tfmc_order": 2,
        "edges": EDGES.tolist(),
        "lambda_spur": 1.0,
        "qcd_bounds": True,
    }
    loss_mc, aux_mc = vobj.objective(st_base, lay, setup)

    st_data = dict(st_base, data_T=data_T, data_S2=data_S2)
    loss_d1, aux_d1 = vobj.objective(st_data, lay, setup)

    # Doubling Data sideband+fail QCD must reduce Z_joint while leaving MC Z_spur identical!
    st_data_2x = dict(st_base, data_T=data_T * 2.0, data_S2=data_S2 * 2.0)
    loss_d2, aux_d2 = vobj.objective(st_data_2x, lay, setup)
    assert bool(aux_mc["fit_ok"]) and bool(aux_d1["fit_ok"]) and bool(aux_d2["fit_ok"])
    assert float(aux_d2["Z"]) < float(aux_d1["Z"]), (float(aux_d2["Z"]), float(aux_d1["Z"]))
    assert abs(float(aux_d1["Z_spur"]) - float(aux_mc["Z_spur"])) < 1e-12
    assert abs(float(aux_d2["Z_spur"]) - float(aux_mc["Z_spur"])) < 1e-12

    # Joint multi-category check
    loss_j, aux_j = joint_stats.category_template_objective(
        ("catA", "catB"),
        {"catA": st_data, "catB": st_data},
        {"catA": lay, "catB": lay},
        {"catA": setup, "catB": setup},
    )
    assert bool(aux_j["fit_ok"])
    assert float(aux_j["joint_Z"]) > float(aux_d1["Z"])
    assert abs(float(aux_j["catA_Z_spur"]) - float(aux_mc["Z_spur"])) < 1e-12
    print(f"[PASS] Dual-truth objective: Z_mc={float(aux_mc['Z']):.4f}, Z_data={float(aux_d1['Z']):.4f}, "
          f"Z_data2x={float(aux_d2['Z']):.4f}, joint_Z={float(aux_j['joint_Z']):.4f}, Z_spur={float(aux_d1['Z_spur']):.4f}")


def test_cached_runner_data_qcd_grad_and_blinding():
    rng = np.random.default_rng(20261201)
    n_sr = 2
    n_mc, n_data = 1600, 900
    lay = vobj.Layout(
        n_regions=n_sr + 1, n_bins=J, n_samples=4, n_ratios=0, jet_variations=(),
        window_bins=WINDOW_BINS, theory=False, smooth_vv=0.0,
    )
    setup = {
        "process_info": {
            "samples_of": {1: ("top_s",), 2: ("vv_s",), 3: ("vjets_s",)},
            "sample_index_of": {1: (1,), 2: (2,), 3: (3,)},
            "theory_processes": (),
        },
        "xsec_unc": {"top_s": 0.05, "vv_s": 0.05, "vjets_s": 0.10},
        "min_region_events": 1.0,
        "lumi_unc": 0.016,
        "trigger_unc": 0.02,
        "nuisances": ["lumi", "trigger", "xsec", "autoMCStats"],
        "tfmc_order": 2,
        "edges": EDGES.tolist(),
        "lambda_spur": 1.0,
        "qcd_bounds": True,
    }
    mc_scores = rng.normal(0.0, 1.5, size=(n_mc, 7)).astype(np.float32)
    mc_proc = rng.integers(0, 5, size=n_mc, dtype=np.int32)
    mc_scores[mc_proc == 0, 0] += 1.6
    mc_mbin = rng.integers(0, J, size=n_mc, dtype=np.int32)
    mc_w = np.where(mc_proc == 0, 0.03, np.where(mc_proc == 4, 2.5, 0.25)).astype(np.float64)
    mc_arr = {
        "mbin": mc_mbin,
        "w": mc_w,
        "w2": np.square(mc_w) * 1.2,
        "proc": mc_proc,
        "sample": np.clip(mc_proc, 0, 3).astype(np.int32),
        "ratios": np.ones((n_mc, 0), dtype=np.float32),
    }

    sb_bins = np.asarray([b for b in range(J) if b not in WINDOW_BINS], dtype=np.int32)
    data_sb_scores = rng.normal(0.0, 1.5, size=(n_data, 7)).astype(np.float32)
    data_sb_mbin = rng.choice(sb_bins, size=n_data)
    data_sb_w = np.full(n_data, 9.3, dtype=np.float64)
    data_sb_arr = {"mbin": data_sb_mbin, "w": data_sb_w, "w2": np.square(data_sb_w)}

    falling = 4.0e4 * np.exp(-CENTRES / 55.0)
    data_fail_base = {
        "F_base": falling,
        "F2_base": falling * 9.3,
        "win_mask": np.asarray([b in WINDOW_BINS for b in range(J)], dtype=bool),
        "mc_win_ratio": 1.0,
        "data_scale": 9.3,
    }

    lo = np.full((n_sr, 7), -1.0, dtype=np.float32)
    lo[:, 0] = np.array([0.4, 0.1], dtype=np.float32)
    lsp = np.full((n_sr, 7), 1.5, dtype=np.float32)
    use_lo = tuple((i == 0,) + (False,) * 6 for i in range(n_sr))
    use_hi = tuple((False,) * 6 + (True,) for _ in range(n_sr))
    box = vmodel.IntervalBoxNetwork(
        classifier=None, calibrator=None,
        lower=jnp.asarray(lo), log_span=jnp.asarray(lsp),
        use_lower=use_lo, use_upper=use_hi, priority=(0, 1),
        temperature_scale=0.5, min_temp_ratio=0.35, min_span=0.05,
        signal_classes=(0, 1), freeze_classifier=True, gate_mode="smooth_min",
    )

    try:
        sr_init.CachedScoreStatsRunner(
            lay, mc_arr, [], mc_scores, [], box, chunk_size=512,
            data_sb_arrays={"mbin": np.array([WINDOW_BINS[0]], dtype=np.int32), "w": np.array([9.3]), "w2": np.array([86.49])},
            data_sb_scores=data_sb_scores[:1],
            data_fail_base=data_fail_base,
        )
        raise AssertionError("Expected blinding ValueError on window-bin data_sb_arrays")
    except ValueError:
        pass

    runner = sr_init.CachedScoreStatsRunner(
        lay, mc_arr, [], mc_scores, [], box, chunk_size=512,
        data_sb_arrays=data_sb_arr, data_sb_scores=data_sb_scores, data_fail_base=data_fail_base,
    )

    @jax.jit
    def obj_grad(st_in):
        return jax.value_and_grad(lambda s: vobj.objective(s, lay, setup), has_aux=True)(st_in)

    tau = 0.25
    st0 = runner.statistics(box.cuts, tau, False)
    assert "data_T" in st0 and "data_S2" in st0
    win_arr = np.asarray(WINDOW_BINS, dtype=np.int32)
    np.testing.assert_array_equal(np.asarray(st0["data_T"][1:, win_arr]), 0.0)
    np.testing.assert_array_equal(np.asarray(st0["data_S2"][1:, win_arr]), 0.0)

    (loss0, aux0), g_st = obj_grad(st0)
    assert bool(aux0["fit_ok"]) and np.isfinite(float(loss0))
    g_lo, g_lsp = runner.backprop(box.cuts, tau, g_st)

    eps = 1e-3
    def linear_probe(cuts_in):
        st_i = runner.statistics(cuts_in, tau, False)
        return sum(float(np.sum(np.asarray(g_st[k]) * np.asarray(st_i[k]))) for k in g_st if k in st_i)

    for name, idx, arr_g in (("lower[0,0]", (0, 0), g_lo), ("lower[1,0]", (1, 0), g_lo), ("log_span[0,6]", (0, 6), g_lsp)):
        is_lo = name.startswith("lower")
        lo_p, lsp_p = box.lower, box.log_span
        lo_m, lsp_m = box.lower, box.log_span
        if is_lo:
            lo_p = lo_p.at[idx].add(eps)
            lo_m = lo_m.at[idx].add(-eps)
        else:
            lsp_p = lsp_p.at[idx].add(eps)
            lsp_m = lsp_m.at[idx].add(-eps)
        fd = (linear_probe((lo_p, lsp_p)) - linear_probe((lo_m, lsp_m))) / (2.0 * eps)
        ad = float(arr_g[idx])
        assert abs(ad - fd) < 1e-3, f"Grad mismatch {name}: ad={ad:.6f} vs fd={fd:.6f}"
    print(f"[PASS] CachedScoreStatsRunner Data-QCD VJP vs FD parity (<1e-3) and strict blinding guard verified.")


def test_data_sb_support_penalty_gradient_and_blinding():
    n_sr = 2
    T, S2, data_T, data_S2 = _synthetic_mc_and_data(n_sr)
    lay = vobj.Layout(
        n_regions=n_sr + 1, n_bins=J, n_samples=4, n_ratios=0, jet_variations=(),
        window_bins=WINDOW_BINS, theory=False, smooth_vv=0.0,
    )
    Ts = jnp.zeros((4, n_sr + 1, J), dtype=jnp.float64)
    Ts = Ts.at[0].set(T[0]).at[1].set(T[1]).at[2].set(T[2]).at[3].set(T[3])
    win_arr = jnp.zeros((vobj.P, n_sr + 1, 0), dtype=jnp.float64)
    st_base = {
        "T": T, "S2": S2, "Ts": Ts, "Ywin": win_arr, "Y2win": win_arr,
        "Yjet": jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
        "Y2jet": jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
    }
    base_setup = {
        "process_info": {
            "samples_of": {1: ("top_s",), 2: ("vv_s",), 3: ("vjets_s",)},
            "sample_index_of": {1: (1,), 2: (2,), 3: (3,)},
            "theory_processes": (),
        },
        "xsec_unc": {"top_s": 0.05, "vv_s": 0.05, "vjets_s": 0.10},
        "min_region_events": 1.0,
        "lumi_unc": 0.016,
        "trigger_unc": 0.02,
        "nuisances": ["lumi", "trigger", "xsec", "autoMCStats"],
        "tfmc_order": 2,
        "edges": EDGES.tolist(),
        "lambda_spur": 1.0,
        "qcd_bounds": True,
        "data_sb_support_weight": 5.0,
    }
    win_idx = np.asarray(WINDOW_BINS, dtype=np.int32)
    sb_idx = np.asarray([b for b in range(J) if b not in WINDOW_BINS], dtype=np.int32)

    data_T_zero = data_T.at[1:, win_idx].set(0.0)
    data_S2_zero = data_S2.at[1:, win_idx].set(0.0)
    data_T_poison = data_T.at[1:, win_idx].set(1.0e9)
    data_S2_poison = data_S2.at[1:, win_idx].set(1.0e12)

    # First check above-threshold yields produce zero support penalty.
    setup_lo = dict(base_setup, data_sb_min_yield=1.0)
    _, aux_hi = joint_stats.category_template_objective(
        ("catA",), {"catA": dict(st_base, data_T=data_T_zero, data_S2=data_S2_zero)},
        {"catA": lay}, {"catA": setup_lo},
    )
    assert float(aux_hi["catA_data_sb_support_pen"]) == 0.0
    min_y = float(aux_hi["catA_min_data_sb_yield"])
    assert min_y > 1.0

    # Below-threshold yields produce positive penalty, negative gradient wrt data_T[1:, sb], and bit-exact blinding.
    setup_hi = dict(base_setup, data_sb_min_yield=min_y * 2.5)

    def _loss_and_aux(dT_in, dS2_in):
        st_in = dict(st_base, data_T=dT_in, data_S2=dS2_in)
        return joint_stats.category_template_objective(
            ("catA",), {"catA": st_in}, {"catA": lay}, {"catA": setup_hi},
        )

    (loss0, aux0), g_dt0 = jax.jit(jax.value_and_grad(lambda dT: _loss_and_aux(dT, data_S2_zero), has_aux=True))(data_T_zero)
    (loss1, aux1), g_dt1 = jax.jit(jax.value_and_grad(lambda dT: _loss_and_aux(dT, data_S2_poison), has_aux=True))(data_T_poison)
    assert float(aux0["catA_data_sb_support_pen"]) > 0.0
    assert float(loss0) == float(loss1)
    assert float(aux0["catA_data_sb_support_pen"]) == float(aux1["catA_data_sb_support_pen"])
    np.testing.assert_array_equal(np.asarray(g_dt0[1:, win_idx]), 0.0)
    np.testing.assert_array_equal(np.asarray(g_dt0), np.asarray(g_dt1))

    setup_zero_w = dict(setup_hi, data_sb_support_weight=0.0)
    _, g_no_pen = jax.jit(jax.value_and_grad(
        lambda dT: joint_stats.category_template_objective(
            ("catA",), {"catA": dict(st_base, data_T=dT, data_S2=data_S2_zero)},
            {"catA": lay}, {"catA": setup_zero_w},
        )[0]
    ))(data_T_zero)
    g_pen_diff = np.asarray(g_dt0 - g_no_pen)
    assert np.all(g_pen_diff[1:, sb_idx] < 0.0), g_pen_diff[1:, sb_idx]
    assert np.all(g_pen_diff[1:, win_idx] == 0.0)
    print(f"[PASS] Data SB support penalty: pen={float(aux0['catA_data_sb_support_pen']):.4f}, grad<0 on SB, blinded bit-exact.")


def test_align_srs_by_purity_shapes_and_invariance():
    work_dir = str(Path(__file__).resolve().parents[2] / "work" / "20261201_data_v6_skim")
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    import step2b_data_diffopt_v24 as s24

    n_sr = 5  # len(WINDOW_BINS) == 10 != n_sr to catch shape/indexing regressions
    T, S2, data_T, data_S2 = _synthetic_mc_and_data(n_sr)
    # Flip signal yields so purity strictly increases with SR index -> non-trivial reversal permutation
    sig_scales = jnp.asarray([0.2, 0.5, 1.0, 2.0, 4.0], dtype=jnp.float64)[:, None]
    T = T.at[stats.SIGNAL, 1:].set(T[stats.SIGNAL, 1:2] * sig_scales)

    lay = vobj.Layout(
        n_regions=n_sr + 1, n_bins=J, n_samples=4, n_ratios=0, jet_variations=(),
        window_bins=WINDOW_BINS, theory=False, smooth_vv=0.0,
    )
    Ts = jnp.zeros((4, n_sr + 1, J), dtype=jnp.float64)
    Ts = Ts.at[0].set(T[0]).at[1].set(T[1]).at[2].set(T[2]).at[3].set(T[3])
    win_arr = jnp.zeros((vobj.P, n_sr + 1, 0), dtype=jnp.float64)
    st_va = {
        "T": T, "S2": S2, "Ts": Ts, "Ywin": win_arr, "Y2win": win_arr,
        "Yjet": jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
        "Y2jet": jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
        "data_T": data_T, "data_S2": data_S2,
    }
    setup = {
        "process_info": {
            "samples_of": {1: ("top_s",), 2: ("vv_s",), 3: ("vjets_s",)},
            "sample_index_of": {1: (1,), 2: (2,), 3: (3,)},
            "theory_processes": (),
        },
        "xsec_unc": {"top_s": 0.05, "vv_s": 0.05, "vjets_s": 0.10},
        "min_region_events": 1.0,
        "lumi_unc": 0.016,
        "trigger_unc": 0.02,
        "nuisances": ["lumi", "trigger", "xsec", "autoMCStats"],
        "tfmc_order": 2,
        "edges": EDGES.tolist(),
        "lambda_spur": 1.0,
        "qcd_bounds": True,
    }
    lo = np.arange(n_sr * 7, dtype=np.float32).reshape(n_sr, 7) * 0.05
    lsp = np.ones((n_sr, 7), dtype=np.float32) * 1.2
    use_lo = tuple((True,) + (False,) * 6 for _ in range(n_sr))
    use_hi = tuple((False,) * 6 + (True,) for _ in range(n_sr))
    prio = (2, 0, 4, 1, 3)
    box = vmodel.IntervalBoxNetwork(
        classifier=None, calibrator=None,
        lower=jnp.asarray(lo), log_span=jnp.asarray(lsp),
        use_lower=use_lo, use_upper=use_hi, priority=prio,
        temperature_scale=0.5, min_temp_ratio=0.35, min_span=0.05,
        signal_classes=(0, 1), freeze_classifier=True, gate_mode="smooth_min",
    )

    aligned_box, order = s24._align_srs_by_purity(box, st_va, lay, setup)
    assert len(order) == n_sr and order != list(range(n_sr)), order
    assert tuple(aligned_box.lower.shape) == (n_sr, 7)
    inv = {int(old): new for new, old in enumerate(order)}
    assert aligned_box.priority == tuple(inv[p] for p in prio)

    # Permuting T/S2/data_T/data_S2 consistently must preserve joint_Z and per-event SR weights.
    p_full = [0] + [o + 1 for o in order]
    p_idx = jnp.asarray(p_full, dtype=jnp.int32)
    st_perm = dict(
        st_va,
        T=T[:, p_idx, :], S2=S2[:, p_idx, :], Ts=Ts[:, p_idx, :],
        Ywin=win_arr[:, p_idx, :], Y2win=win_arr[:, p_idx, :],
        Yjet=jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
        Y2jet=jnp.zeros((0, vobj.P, n_sr + 1), dtype=jnp.float64),
        data_T=data_T[p_idx, :], data_S2=data_S2[p_idx, :],
    )
    _, aux0 = vobj.objective(st_va, lay, setup)
    _, aux1 = vobj.objective(st_perm, lay, setup)
    assert abs(float(aux0["Z"]) - float(aux1["Z"])) < 1e-10
    rng = np.random.default_rng(7)
    sc = rng.normal(0.0, 1.0, size=(64, 7)).astype(np.float32)
    w0 = np.asarray(box.partition_from_scores(jnp.asarray(sc), 0.1, True, 0.0)[0])
    w1 = np.asarray(aligned_box.partition_from_scores(jnp.asarray(sc), 0.1, True, 0.0)[0])
    np.testing.assert_allclose(w1, w0[:, p_full], atol=1e-6)
    print(f"[PASS] _align_srs_by_purity n_sr={n_sr}, order={order}, Z invariance={float(aux0['Z']):.6f}")


def test_bounded_score_warp_envelope_and_serialization():
    import json
    import equinox as eqx
    from vvv_diffopt import v2_train

    rng = np.random.default_rng(123)
    warp = vmodel.ScoreWarp(d_dim=7, hidden_dim=16, key=jax.random.PRNGKey(0), max_delta_06=0.20)
    warp_big = eqx.tree_at(
        lambda w: (w.w2, w.b2),
        warp,
        (jnp.full_like(warp.w2, 5.0), jnp.array([4.0, 2.0, -3.0, 1.5, -2.5, 3.0, -4.0], dtype=jnp.float32)),
    )
    sc = jnp.asarray(rng.normal(0.0, 2.0, size=(128, 7)), dtype=jnp.float32)
    warped = warp_big(sc)
    delta = np.asarray(warped - sc)
    assert np.all(np.abs(delta[:, 0]) < 0.20 + 1e-6), np.max(np.abs(delta[:, 0]))
    assert np.all(np.abs(delta[:, 6]) < 0.20 + 1e-6), np.max(np.abs(delta[:, 6]))
    assert np.max(np.abs(delta[:, 1:6])) > 1.0

    # Envelope projection idempotency
    lo = np.array([[-1.5, 0.0, 0.0, 0.0, 0.0, 0.0, -7.0], [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0]], dtype=np.float32)
    lsp = np.ones((2, 7), dtype=np.float32)
    clf_layout = {
        "arch": "mlp",
        "features": ["f0", "f1"],
        "indicator_columns": [],
        "class_names": ["sig", "top", "vv", "vjets", "qcd", "other"],
        "signal_classes": ["sig"],
        "hidden": [8],
        "n_regions": 3,
    }
    clf = vmodel._instantiate_from_layout(clf_layout, Path("."))
    box = vmodel.IntervalBoxNetwork.from_classifier(
        clf,
        lo,
        lo + 2.0,
        tuple((i == 0,) + (False,) * 6 for i in range(2)),
        tuple((False,) * 6 + (True,) for _ in range(2)),
        (1, 2),
        temperature_scale=0.5,
        min_temp_ratio=0.35,
        min_span=0.05,
        freeze_classifier=True,
        gate_mode="smooth_min",
        score_warp=warp_big,
    )
    proj1 = sr_init.project_box_to_envelope(box, thr_env=3.6, warp_margin=0.20)
    proj2 = sr_init.project_box_to_envelope(proj1, thr_env=3.6, warp_margin=0.20)
    assert float(jnp.max(jnp.abs(proj1.lower - proj2.lower))) == 0.0
    assert float(jnp.max(jnp.abs(proj1.log_span - proj2.log_span))) == 0.0

    # Round-trip save_interval_model -> load_network with max_delta_06 preserved, plus legacy None compat
    rt_dir = Path(__file__).resolve().parents[2] / "work" / "20261201_data_v6_skim" / "jobs" / "test_scorewarp_roundtrip"
    v2_train.save_interval_model(
        rt_dir, proj1, clf_layout, n_sr=2, fold=1, temperature_scale=0.5, min_temp_ratio=0.35,
    )
    loaded, loaded_meta = vmodel.load_network(rt_dir / "finetuned.eqx")
    assert loaded_meta.get("score_warp_max_delta_06") == 0.20
    assert loaded.score_warp is not None
    assert loaded.score_warp.max_delta_06 == 0.20
    np.testing.assert_allclose(np.asarray(loaded.score_warp(sc)), np.asarray(proj1.score_warp(sc)), atol=1e-6)

    leg_meta = json.loads((rt_dir / "finetuned_model.json").read_text())
    leg_meta.pop("score_warp_max_delta_06", None)
    leg_dir = rt_dir / "legacy_compat"
    leg_dir.mkdir(parents=True, exist_ok=True)
    (leg_dir / "finetuned_model.json").write_text(json.dumps(leg_meta, indent=2))
    eqx.tree_serialise_leaves(leg_dir / "finetuned.eqx", eqx.tree_at(lambda m: m.score_warp, proj1, vmodel.ScoreWarp(d_dim=7, hidden_dim=16)))
    # Legacy JSON without key instantiates ScoreWarp with max_delta_06=None cleanly
    leg_loaded, _ = vmodel.load_network(leg_dir / "finetuned.eqx")
    assert leg_loaded.score_warp is not None and leg_loaded.score_warp.max_delta_06 is None
    print("[PASS] Bounded ScoreWarp (max_delta_06=0.20), idempotent envelope projection, and save/load round-trip verified.")


if __name__ == "__main__":
    test_strict_blinding_invariance_forward_and_grad()
    test_objective_and_joint_dual_truth()
    test_cached_runner_data_qcd_grad_and_blinding()
    test_data_sb_support_penalty_gradient_and_blinding()
    test_align_srs_by_purity_shapes_and_invariance()
    test_bounded_score_warp_envelope_and_serialization()
    print("ALL v24 BLINDED DATA QCD TESTS PASSED")
