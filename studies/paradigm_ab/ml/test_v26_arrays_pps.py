"""Unit tests for truncated PPS weight-aware subsampling in build_v26_arrays.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from build_v26_arrays import (
    GROUPS,
    GROUP_TO_ID,
    PPS_GROUPS,
    build_arrays,
    pps_inclusion_probs,
    solve_pps_tau,
)
from test_v26_audit import _make_full_skim_df


def test_solve_pps_tau_exact_and_edge_cases() -> None:
    rng = np.random.default_rng(101)

    # 1. Heavy-tailed Pareto + lognormal + bimodal weights with certainty rows
    for name, w in (
        ("uniform", rng.uniform(0.1, 10.0, size=5000)),
        ("lognormal", np.exp(rng.normal(0.0, 2.2, size=8000))),
        ("pareto", (rng.pareto(1.3, size=6000) + 1.0) * 0.05),
        ("bimodal", np.concatenate([np.full(4000, 0.01), np.full(150, 50.0), np.full(850, 0.5)])),
    ):
        for cap in (1, 10, 120, 500, 2000):
            if cap >= len(w):
                continue
            tau, n_cert = solve_pps_tau(w, cap)
            assert np.isfinite(tau) and tau > 0.0, (name, cap, tau)
            p = pps_inclusion_probs(w, tau)
            assert np.all((p > 0.0) & (p <= 1.0))
            assert abs(float(np.sum(p)) - float(cap)) <= 1e-9 * float(cap), (name, cap, np.sum(p))
            assert n_cert == int(np.sum(w >= tau))
            if n_cert > 0:
                rem = w[w < tau]
                assert len(rem) > 0
                expected_tau = float(np.sum(rem)) / float(cap - n_cert)
                assert abs(tau - expected_tau) <= 1e-11 * expected_tau, (name, cap, tau, expected_tau)

    # 2. Edge cases: cap >= raw, cap == 0, empty array
    w_small = np.array([1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    tau_eq, nc_eq = solve_pps_tau(w_small, 4)
    assert tau_eq == 0.0 and nc_eq == 4
    assert np.all(pps_inclusion_probs(w_small, tau_eq) == 1.0)

    tau_gt, nc_gt = solve_pps_tau(w_small, 10)
    assert tau_gt == 0.0 and nc_gt == 4
    assert np.all(pps_inclusion_probs(w_small, tau_gt) == 1.0)

    tau_z, nc_z = solve_pps_tau(w_small, 0)
    assert np.isinf(tau_z) and nc_z == 0
    assert np.all(pps_inclusion_probs(w_small, tau_z) == 0.0)

    tau_e, nc_e = solve_pps_tau(np.array([], dtype=np.float64), 5)
    assert np.isinf(tau_e) and nc_e == 0

    # 3. Ties: all equal, ties at certainty boundary, clustered sample weights
    w_eq = np.full(1000, 3.5, dtype=np.float64)
    tau_all_eq, nc_all_eq = solve_pps_tau(w_eq, 250)
    assert abs(tau_all_eq - 3.5 * 4.0) <= 1e-12 and nc_all_eq == 0
    assert np.allclose(pps_inclusion_probs(w_eq, tau_all_eq), 0.25)

    w_tie_b = np.array([1.0] * 100 + [10.0] * 20, dtype=np.float64)
    # 20 rows of 10.0, 100 rows of 1.0, cap = 25 -> 20 certainty rows (sum=200), remaining 100 rows sum=100, cap-20=5 -> tau=20 > 10? Wait:
    # For cap=30: 20 certainty rows with p=1, rem_sum=100, cap-20=10 -> tau=10.0 (exact boundary tie!)
    tau_tb, nc_tb = solve_pps_tau(w_tie_b, 30)
    p_tb = pps_inclusion_probs(w_tie_b, tau_tb)
    assert abs(float(np.sum(p_tb)) - 30.0) <= 1e-11
    assert abs(tau_tb - 10.0) <= 1e-12
    assert nc_tb == 20

    # In-place solve parity
    w_copy = w_tie_b.copy()
    tau_inp, nc_inp = solve_pps_tau(w_copy, 25, inplace=True)
    tau_oop, nc_oop = solve_pps_tau(w_tie_b, 25, inplace=False)
    assert tau_inp == tau_oop and nc_inp == nc_oop

    # 4. Invalid weights raise ValueError
    for bad_w in (
        np.array([1.0, 0.0, 2.0]),
        np.array([1.0, -0.5, 2.0]),
        np.array([1.0, np.nan, 2.0]),
        np.array([1.0, np.inf, 2.0]),
    ):
        try:
            solve_pps_tau(bad_w, 2)
            raise RuntimeError(f"Expected ValueError for bad_w={bad_w}")
        except ValueError:
            pass

    print("[PASS] test_solve_pps_tau_exact_and_edge_cases")


def test_pps_ht_unbiasedness_and_variance_reduction() -> None:
    rng = np.random.default_rng(2026)
    n_pop = 20_000
    cap = 1_000

    # Heavy-tailed weights spanning >10^4x, plus 5% negative weights (NLO-like)
    abs_w = np.exp(rng.normal(0.0, 2.4, size=n_pop))
    abs_w = np.clip(abs_w, 1e-3, 1e3)
    signs = np.where(rng.uniform(size=n_pop) < 0.05, -1.0, 1.0)
    w_pop = abs_w * signs
    t_exact = float(np.sum(w_pop))

    tau, n_cert = solve_pps_tau(abs_w, cap)
    assert n_cert > 0
    p_pps = pps_inclusion_probs(abs_w, tau)
    assert abs(float(np.sum(p_pps)) - float(cap)) <= 1e-9 * float(cap)

    # Exact theoretical Poisson-sampling HT variance: sum_i ((1 - p_i) / p_i) * w_i^2
    exact_var_pps = float(np.sum(((1.0 - p_pps) / p_pps) * (w_pop ** 2)))
    p_uni = float(cap) / float(n_pop)
    exact_var_uni = float(np.sum(((1.0 - p_uni) / p_uni) * (w_pop ** 2)))
    assert exact_var_pps * 25.0 < exact_var_uni, (exact_var_pps, exact_var_uni)

    n_trials = 400
    ht_yields = np.empty(n_trials, dtype=np.float64)
    est_vars = np.empty(n_trials, dtype=np.float64)
    kept_counts = np.empty(n_trials, dtype=np.float64)
    est_raw_counts = np.empty(n_trials, dtype=np.float64)
    kish_pps = np.empty(n_trials, dtype=np.float64)

    for i in range(n_trials):
        u = rng.uniform(0.0, 1.0, size=n_pop)
        sel = u < p_pps
        pk = p_pps[sel]
        wb = w_pop[sel]
        wk = wb / pk
        ht_yields[i] = float(np.sum(wk))
        est_vars[i] = float(np.sum(((1.0 - pk) / (pk ** 2)) * (wb ** 2)))
        kept_counts[i] = float(np.sum(sel))
        est_raw_counts[i] = float(np.sum(1.0 / pk))
        kish_pps[i] = float(np.sum(np.abs(wk)) ** 2 / np.sum(wk ** 2))

    # Mean HT yield within 3 sigma of exact yield
    mean_ht = float(np.mean(ht_yields))
    se_mean_ht = np.sqrt(exact_var_pps / n_trials)
    z_ht = abs(mean_ht - t_exact) / se_mean_ht
    assert z_ht < 3.0, (mean_ht, t_exact, se_mean_ht, z_ht)

    # Mean kept count within 3 sigma of cap
    var_count = float(np.sum(p_pps * (1.0 - p_pps)))
    z_cnt = abs(float(np.mean(kept_counts)) - float(cap)) / np.sqrt(var_count / n_trials)
    assert z_cnt < 3.0, z_cnt

    # Mean estimated raw count sum(1/p_i) within 3 sigma of n_pop
    var_n = float(np.sum((1.0 - p_pps) / p_pps))
    z_n = abs(float(np.mean(est_raw_counts)) - float(n_pop)) / np.sqrt(var_n / n_trials)
    assert z_n < 3.0, z_n

    # Mean HT variance estimator unbiased within 3 sigma
    se_var = float(np.std(est_vars, ddof=1) / np.sqrt(n_trials))
    z_var = abs(float(np.mean(est_vars)) - exact_var_pps) / se_var
    assert z_var < 3.0, (np.mean(est_vars), exact_var_pps, z_var)

    # Empirical Kish n_eff drastically beats uniform Kish n_eff
    u0 = rng.uniform(0.0, 1.0, size=n_pop) < p_uni
    w_uni_k = w_pop[u0] / p_uni
    kish_uni = float(np.sum(np.abs(w_uni_k)) ** 2 / np.sum(w_uni_k ** 2))
    assert float(np.mean(kish_pps)) > 5.0 * kish_uni, (np.mean(kish_pps), kish_uni)

    print(
        f"[PASS] test_pps_ht_unbiasedness_and_variance_reduction "
        f"(z_ht={z_ht:.3f}, z_cnt={z_cnt:.3f}, z_n={z_n:.3f}, z_var={z_var:.3f}, "
        f"kish_pps={np.mean(kish_pps):.1f} vs kish_uni={kish_uni:.1f})"
    )


def test_build_arrays_pps_determinism_and_group_rules() -> None:
    import build_v26_arrays as bmod

    base_tmp = Path(tempfile.gettempdir(), f"test_v26_pps_{os.getpid()}_{int(time.time())}")
    (base_tmp / "meta").mkdir(parents=True, exist_ok=True)
    (base_tmp / "parquet").mkdir(parents=True, exist_ok=True)

    # Create synthetic datasets for all 7 groups in channel 2, Pass_sb (reg_type=1)
    # Give background MC heavy-tailed gen_weight_pu spanning 10^4x
    rng = np.random.default_rng(77)
    specs = [
        ("mc", "www", "VVV", 232.8, 1000.0, 120, False),
        ("mc", "zh_4q", "VH", 100.0, 1000.0, 120, False),
        ("mc", "ttbar", "Top", 800000.0, 1e6, 200, True),
        ("mc", "ww", "VV", 100000.0, 1e6, 200, True),
        ("mc", "wjets_ht", "VJets", 500000.0, 1e6, 200, True),
        ("mc", "qcd_ht", "QCD", 3000000.0, 1e6, 200, True),
        ("data", "2024G_UParT_v6", "Data", 0.0, 0.0, 120, False),
    ]
    for tid, (kind, sname, pclass, xsec, sumw, n_rows, heavy) in enumerate(specs):
        df = _make_full_skim_df(
            n_rows,
            is_mc=1 if kind == "mc" else 0,
            ch_id=2,
            fit_vsc=0.40,
            fit_m_sd=180.0,
            fit_m_reg_w2p=185.0,
            seed=100 + tid,
            event_offset=1000 * (tid + 1),
        )
        if heavy:
            df["gen_weight_pu"] = np.exp(rng.normal(0.0, 2.2, size=n_rows))
            if pclass in ("Top", "VV"):
                # Include deterministic negative weights
                df.loc[:9, "gen_weight_pu"] *= -1.0
        pq_p = base_tmp / "parquet" / f"task_{tid:03d}_{sname}.parquet"
        df.to_parquet(pq_p, index=False)
        meta = {
            "task_id": tid,
            "tag": f"task_{tid:03d}_{sname}",
            "kind": kind,
            "sample": sname,
            "process_class": pclass,
            "xsec_fb": xsec,
            "n_files_requested": 1,
            "n_files_ok": 1,
            "n_files_failed": 0,
            "sum_genw_processed": sumw,
            "paths_by_key": {"nominal": str(pq_p)},
        }
        (base_tmp / "meta" / f"task_{tid:03d}_{sname}.json").write_text(json.dumps(meta))

    # Monkeypatch _stratum_cap temporarily so all 7 groups are subsampled in ch=2, reg_type=1
    orig_cap = bmod._stratum_cap
    bmod._stratum_cap = lambda grp_id, ch_id, reg_t: 40 if (ch_id == 2 and reg_t == 1) else 0
    try:
        out_1 = base_tmp / "out_1"
        out_2 = base_tmp / "out_2"
        build_arrays(base_tmp, out_1, allow_meta_norm=True, data_lumi_fb_override=2.558)
        build_arrays(base_tmp, out_2, allow_meta_norm=True, data_lumi_fb_override=2.558)
    finally:
        bmod._stratum_cap = orig_cap

    with np.load(out_1 / "ml_dataset_v26.npz", allow_pickle=False) as d1, np.load(
        out_2 / "ml_dataset_v26.npz", allow_pickle=False
    ) as d2:
        assert sorted(d1.files) == sorted(d2.files)
        assert len(d1.files) == 35
        for k in d1.files:
            a = d1[k]
            b = d2[k]
            assert a.shape == b.shape and a.dtype == b.dtype
            ba = np.ascontiguousarray(a).ravel().view(np.uint8)
            bb = np.ascontiguousarray(b).ravel().view(np.uint8)
            assert np.array_equal(ba, bb), f"Non-deterministic NPZ key: {k}"

        # Check sampling_scheme & pps_tau
        schemes = [str(x) for x in d1["sampling_scheme"].tolist()]
        assert schemes == ["pps_abs_w" if g in PPS_GROUPS else "uniform" for g in GROUPS]

        proc_id = d1["proc_id"]
        w_base = d1["w_base"]
        inv_kp = d1["inv_keep_prob"]
        w = d1["w"]
        pps_tau = d1["pps_tau"]
        keep_prob = d1["keep_prob"]
        raw_counts = d1["raw_counts"]

        assert np.allclose(w, w_base * inv_kp, rtol=1e-13, atol=0.0)
        assert np.all(inv_kp >= 1.0)

        for g, gname in enumerate(GROUPS):
            mg = proc_id == g
            assert np.any(mg)
            if gname in PPS_GROUPS:
                tau_g = float(pps_tau[g, 2, 1])
                assert tau_g > 0.0
                expected_p = np.minimum(1.0, np.abs(w_base[mg]) / tau_g)
                assert np.allclose(inv_kp[mg], 1.0 / expected_p, rtol=1e-13, atol=0.0)
                assert abs(float(keep_prob[g, 2, 1]) - 40.0 / float(raw_counts[g, 2, 1])) < 1e-14
                # Certainty rows must have inv_keep_prob == 1.0
                cert = np.abs(w_base[mg]) >= tau_g
                if np.any(cert):
                    assert np.all(inv_kp[mg][cert] == 1.0)
            else:
                assert pps_tau[g, 2, 1] == 0.0
                exp_kp = 40.0 / float(raw_counts[g, 2, 1])
                assert abs(float(keep_prob[g, 2, 1]) - exp_kp) < 1e-14
                assert np.allclose(inv_kp[mg], 1.0 / exp_kp, rtol=1e-13, atol=0.0)

    print(f"[PASS] test_build_arrays_pps_determinism_and_group_rules (tmp={base_tmp})")


def main() -> None:
    test_solve_pps_tau_exact_and_edge_cases()
    test_pps_ht_unbiasedness_and_variance_reduction()
    test_build_arrays_pps_determinism_and_group_rules()
    print("ALL v26 PPS array tests PASSED")


if __name__ == "__main__":
    main()
