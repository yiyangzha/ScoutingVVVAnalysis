"""Comprehensive audit test suite for v26 features, blinding, array building, metrics, and JAX decorrelation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING

import numpy as np

from locations import DATA_DIR

if TYPE_CHECKING:
    import pandas as pd


def _make_full_skim_df(
    n: int,
    *,
    is_mc: int,
    ch_id: int = 2,
    fit_vsc: float = 0.4,
    fit_m_sd: float = 85.0,
    fit_m_reg_w2p: float = 84.0,
    seed: int = 11,
    event_offset: int = 1,
    run_id: int = 385478,
    lumi_id: int = 43,
) -> pd.DataFrame:
    import pandas as pd

    rng = np.random.default_rng(seed)
    ev = np.arange(event_offset, event_offset + n, dtype=np.int64)
    d: dict[str, np.ndarray] = {
        "event": ev,
        "fold": (ev.astype(np.uint64) % np.uint64(5)).astype(np.int8),
        "run": np.full(n, run_id, dtype=np.int32),
        "luminosityBlock": np.full(n, lumi_id, dtype=np.int32),
        "gen_weight_raw": np.ones(n, dtype=np.float64),
        "pu_weight_nom": np.ones(n, dtype=np.float32),
        "pu_ratio_up": np.ones(n, dtype=np.float32),
        "pu_ratio_down": np.ones(n, dtype=np.float32),
        "gen_weight_pu": rng.uniform(0.5, 1.5, n).astype(np.float64),
        "gen_decay_class": np.zeros(n, dtype=np.int8) if is_mc else np.full(n, -1, dtype=np.int8),
        "gen_mult_bucket": np.zeros(n, dtype=np.int8) if is_mc else np.full(n, -1, dtype=np.int8),
        "n_lep_veto_legacy": np.zeros(n, dtype=np.int16),
        "is_mc": np.full(n, is_mc, dtype=np.int8),
        "n_ak8": np.full(n, 2, dtype=np.int16),
        "n_ak4_all": np.full(n, 3, dtype=np.int16),
        "n_ak4_clean": np.full(n, 2, dtype=np.int16),
        "n_ak8_cand": np.full(n, 2, dtype=np.int16),
        "n_ak4_avail": np.full(n, 2, dtype=np.int16),
        "n_ak8_pass": np.full(n, 2, dtype=np.int16),
        "n_ak4_avail_pass": np.full(n, 2, dtype=np.int16),
        "met_pt": rng.uniform(20.0, 200.0, n).astype(np.float32),
        "met_phi": rng.uniform(-np.pi, np.pi, n).astype(np.float32),
        "min_dphi_met_ak8": rng.uniform(0.0, 3.0, n).astype(np.float32),
        "min_dphi_met_ak4": rng.uniform(0.0, 3.0, n).astype(np.float32),
        "max_ak8_tau_prob": rng.uniform(0.0, 0.04, n).astype(np.float32),
        "ht_ak8": rng.uniform(400.0, 1200.0, n).astype(np.float32),
        "ht_ak4": rng.uniform(100.0, 500.0, n).astype(np.float32),
        "ht_total": rng.uniform(500.0, 1600.0, n).astype(np.float32),
        "m_jj_all_near84": rng.uniform(40.0, 150.0, n).astype(np.float32),
        "m_jj_avail_near84": rng.uniform(40.0, 150.0, n).astype(np.float32),
        "had_met_guarded": np.zeros(n, dtype=np.int8),
        "channel_id_uni": np.full(n, ch_id, dtype=np.int8),
        "fit_ak8_slot": np.ones(n, dtype=np.int8),
        "fit_pt": np.full(n, 230.0, dtype=np.float32),
        "fit_vsc": np.full(n, fit_vsc, dtype=np.float32),
        "fit_m_sd": np.full(n, fit_m_sd, dtype=np.float32),
        "fit_m_reg_w2p": np.full(n, fit_m_reg_w2p, dtype=np.float32),
        "fit_m_reg_gen": np.full(n, fit_m_reg_w2p, dtype=np.float32),
    }
    for k in range(4):
        d[f"ak8_{k}_pt"] = np.where(k < 2, 250.0 - 20.0 * k, 0.0).astype(np.float32)
        d[f"ak8_{k}_eta"] = rng.uniform(-2.0, 2.0, n).astype(np.float32)
        d[f"ak8_{k}_phi"] = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
        d[f"ak8_{k}_mass"] = np.full(n, 90.0 + 5.0 * k, dtype=np.float32)
        d[f"ak8_{k}_m_sd"] = np.full(n, fit_m_sd if k == 1 else 85.0 + 5.0 * k, dtype=np.float32)
        d[f"ak8_{k}_m_reg_w2p"] = np.full(n, fit_m_reg_w2p if k == 1 else 84.0 + 5.0 * k, dtype=np.float32)
        d[f"ak8_{k}_m_reg_gen"] = np.full(n, fit_m_reg_w2p, dtype=np.float32)
        d[f"ak8_{k}_vsc"] = np.full(n, fit_vsc if k == 1 else 0.6, dtype=np.float32)
        d[f"ak8_{k}_switched"] = np.zeros(n, dtype=np.int8)
        d[f"ak8_{k}_n_near_ak4_pass"] = np.zeros(n, dtype=np.int16)
        d[f"ak8_{k}_near_ak4_mjj"] = np.full(n, 82.0 + k, dtype=np.float32)
        d[f"ak8_{k}_min_dr_ak4_avail"] = np.full(n, 1.2, dtype=np.float32)
        for p in ("QCD", "Xbb", "Xbc", "Xbs", "Xcc", "Xcs", "Xgg", "Xqq", "Xss", "Xtauhtaue", "Xtauhtauh", "Xtauhtaum", "Xud"):
            d[f"ak8_{k}_prob_{p}"] = np.full(n, 0.05, dtype=np.float32)
        for s in ("n2b1", "n3b1", "tau1", "tau2", "tau3", "tau4"):
            d[f"ak8_{k}_{s}"] = np.full(n, 0.3, dtype=np.float32)
    for j in range(10):
        d[f"ak4_{j}_pt"] = np.where(j < 3, 60.0 - 5.0 * j, 0.0).astype(np.float32)
        d[f"ak4_{j}_eta"] = np.where(j < 3, rng.uniform(-2.0, 2.0, n), np.nan).astype(np.float32)
        d[f"ak4_{j}_phi"] = np.where(j < 3, rng.uniform(-np.pi, np.pi, n), np.nan).astype(np.float32)
        d[f"ak4_{j}_mass"] = np.where(j < 3, 10.0, np.nan).astype(np.float32)
        d[f"ak4_{j}_is_avail"] = np.where(j < 2, 1, 0).astype(np.int8)
        for p in ("probb", "probbb", "probleptonicB", "probc", "probg", "probuds"):
            d[f"ak4_{j}_{p}"] = np.where(j < 3, 0.15, 0.0).astype(np.float32)
    return pd.DataFrame(d)


def test_features_and_labels() -> None:
    from features_v26 import (
        apply_score_filter_masks,
        assert_data_blinded,
        build_event_part_tensors,
        build_tabular_features,
        build_target_labels,
        compute_ak4_upart_derived,
    )

    # Tiny denominator accuracy in compute_ak4_upart_derived
    df = _make_full_skim_df(4, is_mc=1)
    df["ak4_0_probb"] = np.float32(1e-8)
    df["ak4_0_probbb"] = np.float32(0.0)
    df["ak4_0_probleptonicB"] = np.float32(0.0)
    df["ak4_0_probc"] = np.float32(2e-8)
    df["ak4_0_probuds"] = np.float32(1e-8)
    df["ak4_0_probg"] = np.float32(1e-8)
    up = compute_ak4_upart_derived(df, 0)
    assert np.allclose(up["qvsg"], 3.0 / 4.0, atol=1e-6), up["qvsg"]
    assert np.allclose(up["bvsall"], 1.0 / 5.0, atol=1e-6), up["bvsall"]
    assert np.allclose(up["cvsl"], 2.0 / 3.0, atol=1e-6), up["cvsl"]
    assert np.allclose(up["cvsb"], 2.0 / 3.0, atol=1e-6), up["cvsb"]

    # Valid jet with ptot == 0 keeps bvsall = 1.0; padded jet gets NaN in build_tabular_features
    # Also verify +inf in ak8_0_min_dr_ak4_avail becomes NaN in X_tab and 1.0 (not 8.5e37) in tok8
    df_z = _make_full_skim_df(3, is_mc=1)
    df_z["ak8_0_min_dr_ak4_avail"] = np.float32(np.inf)
    for p in ("probb", "probbb", "probleptonicB", "probc", "probg", "probuds"):
        df_z[f"ak4_0_{p}"] = np.float32(0.0)
    X, names = build_tabular_features(df_z)
    assert np.all(X[:, names.index("ak4_0_bvsall")] == 1.0)
    assert np.all(np.isnan(X[:, names.index("ak4_5_bvsall")]))
    assert np.all(np.isnan(X[:, names.index("ak4_5_qvsg")]))
    assert np.all(np.isnan(X[:, names.index("ak8_0_min_dr_ak4_avail")]))
    assert np.all(~np.isinf(X))
    toks_z = build_event_part_tensors(df_z)
    assert np.allclose(toks_z["tok8"][:, 0, 9], 1.0), toks_z["tok8"][:, 0, 9]
    assert float(np.max(np.abs(toks_z["tok8"]))) < 20.0

    # apply_score_filter_masks boundary check: qvsg=0.50, bvsall=0.499 passes; bvsall=0.50 fails
    df_f = _make_full_skim_df(2, is_mc=1)
    df_f.loc[0, "ak8_1_switched"] = 1
    df_f.loc[0, "n_ak8_cand"] = 1
    df_f.loc[0, "channel_id_uni"] = 4
    df_f["ak4_0_probb"] = np.float32(0.499)
    df_f["ak4_0_probbb"] = np.float32(0.0)
    df_f["ak4_0_probleptonicB"] = np.float32(0.0)
    df_f["ak4_0_probc"] = np.float32(0.251)
    df_f["ak4_0_probuds"] = np.float32(0.0)
    df_f["ak4_0_probg"] = np.float32(0.250)  # qvsg = 0.251/0.501 > 0.50, bvsall = 0.499 < 0.50
    toks = build_event_part_tensors(df_f)
    m8_f, m4_f = apply_score_filter_masks(toks["tok8"], toks["m8"], toks["tok4"], toks["m4"])
    assert np.all(toks["is_fit8"] <= m8_f)
    assert toks["is_fit8"][0, 0] == 1.0 and toks["is_fit8"][1, 1] == 1.0
    assert m8_f[0, 1] == 0.0 and m8_f[1, 1] == 1.0
    assert m4_f[0, 0] == 1.0 and m4_f[0, 1] == 0.0

    # build_target_labels validations
    proc = np.array([0, 1, 1, 2, 3, 4, 5, 6], dtype=np.int8)
    sig = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int8)
    gmb = np.array([0, 1, 3, -1, -1, -1, -1, -1], dtype=np.int8)
    y_b, nb = build_target_labels(proc, sig, gmb, "binary")
    y_6, n6 = build_target_labels(proc, sig, gmb, "cls6")
    y_8, n8 = build_target_labels(proc, sig, gmb, "cls8")
    assert nb == 1 and n6 == 6 and n8 == 8
    assert np.array_equal(y_b, sig)
    assert np.array_equal(y_6, np.array([0, 1, 1, 2, 3, 4, 5, 5]))
    assert np.array_equal(y_8, np.array([0, 2, 3, 4, 5, 6, 7, 7]))

    for bad_proc, bad_sig, bad_gmb in (
        (np.array([0]), np.array([1]), np.array([-1])),
        (np.array([2]), np.array([1]), np.array([0])),
        (np.array([7]), np.array([0]), np.array([-1])),
    ):
        try:
            build_target_labels(bad_proc, bad_sig, bad_gmb, "cls8")
            raise RuntimeError("Expected ValueError for invalid cls8 label inputs")
        except ValueError:
            pass

    # Re-verify Data NaN mass raises AssertionError
    df_d = _make_full_skim_df(2, is_mc=0, fit_vsc=0.2, fit_m_sd=180.0, fit_m_reg_w2p=180.0)
    assert_data_blinded(df_d, context="ok_sb")
    df_d.loc[0, "fit_m_sd"] = np.nan
    try:
        assert_data_blinded(df_d, context="nan_pass")
        raise RuntimeError("Expected AssertionError for NaN Data Pass mass")
    except AssertionError:
        pass
    print("[PASS] test_features_and_labels")


def _make_ak8_case_df(
    n_ak8: int,
    n_ak8_cand: int,
    ch_id: int,
    pts: tuple[float, float, float, float],
    sws: tuple[int, int, int, int],
    vscs: tuple[float, float, float, float],
    msds: tuple[float, float, float, float],
    mregs: tuple[float, float, float, float],
    *,
    skim_slot: int = 0,
):
    import pandas as pd

    df = _make_full_skim_df(1, is_mc=1, ch_id=ch_id)
    df.loc[0, "n_ak8"] = np.int16(n_ak8)
    df.loc[0, "n_ak8_cand"] = np.int16(n_ak8_cand)
    df.loc[0, "fit_ak8_slot"] = np.int8(skim_slot)
    df.loc[0, "fit_pt"] = np.float32(pts[skim_slot])
    df.loc[0, "fit_vsc"] = np.float32(vscs[skim_slot])
    df.loc[0, "fit_m_sd"] = np.float32(msds[skim_slot])
    df.loc[0, "fit_m_reg_w2p"] = np.float32(mregs[skim_slot])
    df.loc[0, "fit_m_reg_gen"] = np.float32(mregs[skim_slot] + 1.0)
    for k in range(4):
        df.loc[0, f"ak8_{k}_pt"] = np.float32(pts[k])
        df.loc[0, f"ak8_{k}_switched"] = np.int8(sws[k])
        df.loc[0, f"ak8_{k}_vsc"] = np.float32(vscs[k])
        df.loc[0, f"ak8_{k}_m_sd"] = np.float32(msds[k])
        df.loc[0, f"ak8_{k}_m_reg_w2p"] = np.float32(mregs[k])
        df.loc[0, f"ak8_{k}_m_reg_gen"] = np.float32(mregs[k] + 1.0)
    return df


def test_derive_fit_jet_and_f2_f3() -> None:
    import pandas as pd
    import pyarrow.parquet as pq
    from features_v26 import (
        apply_score_filter_masks,
        assert_data_blinded,
        assert_pass_skim_matches_derived,
        build_event_part_tensors,
        build_tabular_features,
        derive_fit_jet,
    )

    # 1. No switched slot (2 candidates in slots 0, 1 -> fit_slot = 1)
    df1 = _make_ak8_case_df(
        2, 2, 2, (300, 220, 0, 0), (0, 0, 0, 0), (0.50, 0.06, -1, -1), (85, 92, np.nan, np.nan), (84, 90, np.nan, np.nan), skim_slot=1
    )
    r1 = derive_fit_jet(df1)
    assert r1["fit_slot"][0] == 1 and not r1["fit_outside_top4"][0]
    assert np.isclose(r1["fit_pt"][0], 220.0) and np.isclose(r1["fit_m_sd"][0], 92.0)

    # 2. Slot 0 switched with n_ak8_cand == 1 -> slot 1 is sole candidate -> fit_slot = 1
    df2 = _make_ak8_case_df(
        2, 1, 4, (280, 240, 0, 0), (1, 0, 0, 0), (0.08, 0.04, -1, -1), (110, 77, np.nan, np.nan), (105, 75, np.nan, np.nan), skim_slot=0
    )
    r2 = derive_fit_jet(df2)
    assert r2["fit_slot"][0] == 1 and not r2["fit_outside_top4"][0]
    assert np.isclose(r2["fit_pt"][0], 240.0) and np.isclose(r2["fit_m_sd"][0], 77.0)

    # 3. Slot 1 switched with 3 candidates interleaved (slots 0, 2, 3 are cand; rank 2 is slot 2)
    df3 = _make_ak8_case_df(
        4, 3, 0, (320, 270, 230, 210), (0, 1, 0, 0), (0.40, 0.07, 0.05, 0.02), (82, 120, 96, 65), (81, 118, 94, 64), skim_slot=1
    )
    r3 = derive_fit_jet(df3)
    assert r3["fit_slot"][0] == 2 and not r3["fit_outside_top4"][0]
    assert np.isclose(r3["fit_pt"][0], 230.0) and np.isclose(r3["fit_vsc"][0], 0.05) and np.isclose(r3["fit_m_sd"][0], 96.0)
    # Check is_fit8 <= m8_filt and fit-jet masking on slot 2
    X3, n3 = build_tabular_features(df3)
    t3 = build_event_part_tensors(df3)
    m8_f3, _ = apply_score_filter_masks(t3["tok8"], t3["m8"], t3["tok4"], t3["m4"])
    assert t3["is_fit8"][0, 2] == 1.0 and np.all(t3["is_fit8"] <= m8_f3)
    assert np.isnan(X3[0, n3.index("ak8_2_m_sd_nonfit")]) and np.isfinite(X3[0, n3.index("ak8_1_m_sd_nonfit")])
    assert t3["tok8"][0, 2, 3] == 0.0 and t3["tok8"][0, 1, 3] > 0.0

    # 4. Slots 0 and 1 switched -> slot 2 is 1st candidate, slot 3 is 2nd candidate -> fit_slot = 3
    df4 = _make_ak8_case_df(
        4, 2, 2, (340, 290, 240, 200), (1, 1, 0, 0), (0.08, 0.06, 0.04, 0.02), (100, 95, 88, 72), (99, 93, 87, 71), skim_slot=1
    )
    r4 = derive_fit_jet(df4)
    assert r4["fit_slot"][0] == 3 and not r4["fit_outside_top4"][0]
    assert np.isclose(r4["fit_pt"][0], 200.0) and np.isclose(r4["fit_m_sd"][0], 72.0)

    # 5. n_ak8 > 4 with target beyond stored top-4 (flagged fit_outside_top4=True, fit_slot=-1)
    # 5a: n_ak8=5, n_ak8_cand=2, only 1 cand in slots 0..3 -> 2nd cand is at hidden slot 4
    df5a = _make_ak8_case_df(
        5, 2, 2, (350, 300, 250, 210), (0, 1, 1, 1), (0.09, 0.05, 0.03, 0.02), (80, 90, 100, 110), (79, 89, 99, 109), skim_slot=1
    )
    r5a = derive_fit_jet(df5a)
    assert r5a["fit_slot"][0] == -1 and r5a["fit_outside_top4"][0]

    # 5b: n_ak8=5, n_ak8_cand=1, 0 cand in slots 0..3 -> 1st cand is at hidden slot 4
    df5b = _make_ak8_case_df(
        5, 1, 4, (350, 300, 250, 210), (1, 1, 1, 1), (0.09, 0.05, 0.03, 0.02), (80, 90, 100, 110), (79, 89, 99, 109), skim_slot=0
    )
    r5b = derive_fit_jet(df5b)
    assert r5b["fit_slot"][0] == -1 and r5b["fit_outside_top4"][0]

    # 6. n_ak8_cand == 0 outside channels 0..4 allowed; inside channels 0..4 must raise
    df6_ok = _make_ak8_case_df(
        1, 0, 5, (250, 0, 0, 0), (1, 0, 0, 0), (0.05, -1, -1, -1), (85, np.nan, np.nan, np.nan), (84, np.nan, np.nan, np.nan), skim_slot=0
    )
    r6 = derive_fit_jet(df6_ok)
    assert r6["fit_slot"][0] == -1 and not r6["fit_outside_top4"][0] and r6["fit_vsc"][0] == -1.0
    for bad_ch in range(5):
        df6_bad = df6_ok.copy()
        df6_bad.loc[0, "channel_id_uni"] = np.int8(bad_ch)
        try:
            derive_fit_jet(df6_bad)
            raise RuntimeError(f"Expected ValueError for n_ak8_cand==0 with ch_id={bad_ch}")
        except ValueError:
            pass

    # 7. Contradiction cases must raise ValueError
    contradictions = []
    c_nval = df1.copy()
    c_nval.loc[0, "n_ak8"] = 3  # only 2 valid slots (pt > 0)
    contradictions.append(c_nval)
    c_c4gt = df1.copy()
    c_c4gt.loc[0, "n_ak8_cand"] = 1  # both slot 0 and 1 unswitched so c4=2 > n_ak8_cand=1
    contradictions.append(c_c4gt)
    c_le4 = df1.copy()
    c_le4.loc[0, "ak8_1_switched"] = 1  # n_ak8=2<=4, c4=1 != n_ak8_cand=2
    contradictions.append(c_le4)
    c_swbad = df1.copy()
    c_swbad.loc[0, "ak8_0_switched"] = 2
    contradictions.append(c_swbad)
    for bad_df in contradictions:
        try:
            derive_fit_jet(bad_df)
            raise RuntimeError("Expected ValueError on contradictory AK8 inputs")
        except ValueError:
            pass

    # 8. Pass row skim-vs-derived exact equality + mismatch raises AssertionError
    df_pass = _make_ak8_case_df(
        2, 2, 2, (310, 240, 0, 0), (0, 0, 0, 0), (0.55, 0.25, -1, -1), (86.5, 81.25, np.nan, np.nan), (85.0, 82.5, np.nan, np.nan), skim_slot=1
    )
    rp = derive_fit_jet(df_pass)
    assert_pass_skim_matches_derived(df_pass, rp, context="unit_pass_ok")
    df_pass_bad = df_pass.copy()
    df_pass_bad.loc[0, "fit_m_sd"] = 999.0
    try:
        assert_pass_skim_matches_derived(df_pass_bad, rp, context="unit_pass_bad")
        raise RuntimeError("Expected AssertionError when Pass skim vs derived differ")
    except AssertionError:
        pass

    # 9. Guard against reading tau2 & verify F-3 n2b1/n3b1 log1p and -1 sentinel handling
    df_f3 = _make_ak8_case_df(
        2, 2, 2, (300, 220, 0, 0), (0, 0, 0, 0), (0.50, 0.06, -1, -1), (85, 92, np.nan, np.nan), (84, 90, np.nan, np.nan), skim_slot=1
    )
    df_f3 = df_f3.drop(columns=[f"ak8_{k}_tau2" for k in range(4)])
    df_f3.loc[0, "ak8_0_n2b1"] = np.float32(-1.0)
    df_f3.loc[0, "ak8_0_n3b1"] = np.float32(20.0)
    df_f3.loc[0, "ak8_1_n3b1"] = np.float32(-1.0)
    Xf3, nf3 = build_tabular_features(df_f3)
    tf3 = build_event_part_tensors(df_f3)
    assert np.isnan(Xf3[0, nf3.index("ak8_0_n2b1")])
    assert np.isnan(Xf3[0, nf3.index("ak8_1_n3b1")])
    assert np.isclose(Xf3[0, nf3.index("ak8_0_n3b1")], 20.0)
    # In tok8: SUBSTRUCT starts at col 24 -> 24=n2b1, 25=n3b1, 26=tau1, 27=tau3, 28=tau4
    assert tf3["tok8"][0, 0, 24] == 0.0
    assert tf3["tok8"][0, 1, 25] == 0.0
    assert np.isclose(tf3["tok8"][0, 0, 25], np.log1p(20.0))

    # 10. Real pilot variation parquets (jes_up and jms_up) — derive_fit_jet + Pass invariance
    vars_root = DATA_DIR / "pilot_out" / "parquet_vars"
    for var_name in ("jes_up", "jms_up"):
        vp = vars_root / var_name / "task_000_www_c00.parquet"
        df_var = pq.read_table(vp).to_pandas()
        der_var = derive_fit_jet(df_var)
        assert_pass_skim_matches_derived(df_var, der_var, context=f"pilot_{var_name}")
        in_top4 = ~der_var["fit_outside_top4"]
        assert int(np.sum(~in_top4)) < len(df_var)

    # Verify assert_data_blinded also works cleanly on concatenated synthetic batches
    assert_data_blinded(df_pass, context="mc_ok")
    print("[PASS] test_derive_fit_jet_and_f2_f3")


def test_metrics_roc_ties_and_small_classes() -> None:
    from sklearn.metrics import roc_auc_score
    from metrics_and_sr_v26 import roc_auc_and_tail

    # Constant scores must yield AUC == 0.5 regardless of label ordering
    for y_const in (
        np.r_[np.zeros(20, dtype=np.int64), np.ones(20, dtype=np.int64)],
        np.r_[np.ones(20, dtype=np.int64), np.zeros(20, dtype=np.int64)],
    ):
        res_c = roc_auc_and_tail(y_const, np.full(40, 0.5), np.ones(40))
        assert res_c["evaluable"] is True and abs(res_c["auc"] - 0.5) < 1e-12, res_c

    # Weighted ties vs sklearn.metrics.roc_auc_score
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    s = np.round(rng.uniform(0.0, 1.0, size=500), 1)  # lots of ties
    w = rng.uniform(0.1, 3.0, size=500)
    res_t = roc_auc_and_tail(y, s, w)
    sk_auc = float(roc_auc_score(y, s, sample_weight=w))
    assert res_t["evaluable"] is True
    assert abs(res_t["auc"] - sk_auc) < 1e-12, (res_t["auc"], sk_auc)

    # Small class must return evaluable=False, auc=None (never 0.5)
    res_sm = roc_auc_and_tail(np.r_[np.ones(5), np.zeros(20)], rng.uniform(0, 1, 25), np.ones(25))
    assert res_sm["evaluable"] is False and res_sm["auc"] is None and res_sm["eff_1e3"] is None

    # Non-finite score raises ValueError
    try:
        roc_auc_and_tail(np.r_[np.ones(15), np.zeros(15)], np.r_[np.nan, np.ones(29)], np.ones(30))
        raise RuntimeError("Expected ValueError on NaN score")
    except ValueError:
        pass
    print("[PASS] test_metrics_roc_ties_and_small_classes")


def test_metrics_sr_nonclosure_and_variance() -> None:
    from metrics_and_sr_v26 import eval_channel_or_union

    rng = np.random.default_rng(2026)
    n_sig, n_fn, n_ff, n_pass_q, n_data_fn, n_data_psb = 600, 1500, 1500, 1200, 1000, 300
    n_tot = n_sig + n_fn + n_ff + n_pass_q + n_data_fn + n_data_psb

    # Analytical linear-TF MC QCD: Pass(m) = Fail_near(m) * (0.1 + 0.0005 * m) and Fail_far(m) * (0.2 + 0.001 * m)
    # Build identical mass grids for Pass, Fail_near, Fail_far with exact weight ratios so linear TF nonclosure == 0
    m_grid = np.linspace(25.0, 245.0, 22)
    idx_g_pq = np.repeat(np.arange(len(m_grid)), n_pass_q // len(m_grid) + 1)[:n_pass_q]
    idx_g_fn = np.repeat(np.arange(len(m_grid)), n_fn // len(m_grid) + 1)[:n_fn]
    idx_g_ff = np.repeat(np.arange(len(m_grid)), n_ff // len(m_grid) + 1)[:n_ff]

    m_pq = m_grid[idx_g_pq]
    m_fn = m_grid[idx_g_fn]
    m_ff = m_grid[idx_g_ff]
    # Equal raw counts per mass bin -> weight per event proportional to TF(m)
    w_fn = np.full(n_fn, 1.0)
    w_ff = np.full(n_ff, 0.5)
    # Scale by count ratio so bin totals match
    c_fn = np.bincount(idx_g_fn, minlength=len(m_grid))
    c_pq = np.bincount(idx_g_pq, minlength=len(m_grid))
    c_ff = np.bincount(idx_g_ff, minlength=len(m_grid))
    tf_near_m = 0.10 + 0.0005 * m_pq
    tf_far_m = 0.20 + 0.0010 * m_pq
    w_pq = tf_near_m * (c_fn[idx_g_pq] / np.maximum(c_pq[idx_g_pq], 1))
    # Adjust w_ff per bin so sum(w_ff in bin) * tf_far == sum(w_pq in bin)
    w_ff = (c_fn[idx_g_ff] / np.maximum(c_ff[idx_g_ff], 1)) * 0.5  # since tf_far == 2 * tf_near

    m_sig = rng.normal(85.0, 8.0, size=n_sig).clip(25.0, 245.0)
    w_sig = np.full(n_sig, 0.08)

    m_da_fn = rng.uniform(25.0, 245.0, size=n_data_fn)
    m_da_psb = np.where(np.arange(n_data_psb) % 2 == 0, rng.uniform(22.0, 48.0, n_data_psb), rng.uniform(152.0, 248.0, n_data_psb))

    score = np.concatenate([
        np.linspace(0.86, 0.99, n_sig),
        np.full(n_fn, 0.85),
        np.full(n_ff, 0.85),
        np.full(n_pass_q, 0.93),
        np.full(n_data_fn, 0.85),
        np.full(n_data_psb, 0.93),
    ])
    fit_m = np.concatenate([m_sig, m_fn, m_ff, m_pq, m_da_fn, m_da_psb])
    fit_vsc = np.concatenate([
        np.full(n_sig, 0.50),
        np.full(n_fn, 0.05),
        np.full(n_ff, 0.005),
        np.full(n_pass_q, 0.30),
        np.full(n_data_fn, 0.05),
        np.full(n_data_psb, 0.30),
    ])
    w = np.concatenate([w_sig, w_fn, w_ff, w_pq, np.ones(n_data_fn), np.ones(n_data_psb)])
    w_base = w * np.concatenate([
        np.ones(n_sig),
        np.ones(n_fn),
        np.ones(n_ff),
        np.full(n_pass_q, 0.25),  # 4x Horvitz-Thompson subsampling on Pass QCD
        np.ones(n_data_fn),
        np.ones(n_data_psb),
    ])
    is_mc = np.concatenate([np.ones(n_sig + n_fn + n_ff + n_pass_q), np.zeros(n_data_fn + n_data_psb)]).astype(np.int8)
    is_sig = np.concatenate([np.ones(n_sig), np.zeros(n_tot - n_sig)]).astype(np.int8)
    is_qcd = np.concatenate([np.zeros(n_sig), np.ones(n_fn + n_ff + n_pass_q), np.zeros(n_data_fn + n_data_psb)]).astype(np.int8)
    gen_mult = np.zeros(n_tot, dtype=np.int8)

    res = eval_channel_or_union(score, fit_m, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=1, w_base=w_base)
    assert res["evaluable"] is True, res
    sr0 = res["srs"][0]
    assert abs(sr0["nonclosure_lin_near"]) < 1e-4, sr0
    assert abs(sr0["nonclosure_lin_far"]) < 1e-4, sr0

    # Check w_base lowers variance compared to w^2 when subsampled (w_base < w)
    res_nobase = eval_channel_or_union(score, fit_m, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=1)
    assert res["Z_stat"] > res_nobase["Z_stat"], (res["Z_stat"], res_nobase["Z_stat"])

    # Zero lower Data sideband -> data_tf_hi_over_lo is None (no 1e11 fabrication)
    fit_m_no_lo = fit_m.copy()
    da_lo_mask = (is_mc == 0) & (fit_vsc >= 0.10) & (fit_m_no_lo < 50.0)
    fit_m_no_lo[da_lo_mask] = 180.0
    res_nolo = eval_channel_or_union(score, fit_m_no_lo, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=1)
    assert res_nolo["srs"][0]["data_tf_hi_over_lo"] is None

    # Insufficient Fail_near SB -> evaluable=False, Z=None
    res_lowfn = eval_channel_or_union(score, fit_m, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, min_fail_sb=1e9)
    assert res_lowfn["evaluable"] is False and res_lowfn["Z_syst20_tot"] is None

    # Poisoned Data in [50, 150] raises AssertionError
    fit_m_bad = fit_m.copy()
    fit_m_bad[-1] = 100.0
    try:
        eval_channel_or_union(score, fit_m_bad, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult)
        raise RuntimeError("Expected AssertionError on poisoned Data")
    except AssertionError:
        pass
    print("[PASS] test_metrics_sr_nonclosure_and_variance")


def test_build_arrays_poisoned_window_and_unbiasedness() -> None:
    import pandas as pd
    from build_v26_arrays import build_arrays
    from features_v26 import assert_data_blinded

    base_tmp = Path(tempfile.gettempdir(), f"test_v26_audit_{os.getpid()}_{int(time.time())}")
    base_tmp.mkdir(parents=True, exist_ok=True)

    def _write_case(case_dir: Path, data_df: pd.DataFrame, sig_df_override: pd.DataFrame | None = None) -> Path:
        (case_dir / "meta").mkdir(parents=True, exist_ok=True)
        (case_dir / "parquet").mkdir(parents=True, exist_ok=True)
        if sig_df_override is not None:
            sig_df = sig_df_override
        else:
            sig_df = _make_full_skim_df(40, is_mc=1, ch_id=2, fit_vsc=0.5, fit_m_sd=85.0, fit_m_reg_w2p=85.0, seed=1, event_offset=100)
        qcd_df = _make_full_skim_df(60, is_mc=1, ch_id=2, fit_vsc=0.2, fit_m_sd=170.0, fit_m_reg_w2p=170.0, seed=2, event_offset=100)
        entries = [
            ("mc", "www", "VVV", 232.8, 1000.0, sig_df, "task_000_www_c00"),
            ("mc", "qcd_ht800to1000", "QCD", 3010000.0, 1e6, qcd_df, "task_001_qcd_c00"),
            ("data", "2024G_UParT_v6", "Data", 0.0, 0.0, data_df, "task_002_data_c00"),
        ]
        for tid, (kind, sname, pclass, xsec, sumw, df_in, tag) in enumerate(entries):
            pq_p = case_dir / "parquet" / f"{tag}.parquet"
            df_in.to_parquet(pq_p, index=False)
            meta = {
                "task_id": tid, "tag": tag, "kind": kind, "sample": sname, "process_class": pclass,
                "xsec_fb": xsec, "n_files_requested": 1, "n_files_ok": 1, "n_files_failed": 0,
                "sum_genw_processed": sumw, "paths_by_key": {"nominal": str(pq_p)},
            }
            (case_dir / "meta" / f"{tag}.json").write_text(json.dumps(meta))
        out_d = case_dir / "out"
        build_arrays(case_dir, out_d, allow_meta_norm=True, data_lumi_fb_override=2.558)
        return out_d

    # (a) Clean build including a fit_outside_top4 row excluded and counted identically
    sig_with_out = _make_full_skim_df(41, is_mc=1, ch_id=2, fit_vsc=0.5, fit_m_sd=85.0, fit_m_reg_w2p=85.0, seed=1, event_offset=100)
    # Row 40: n_ak8=5, n_ak8_cand=2, Fail_near skim fit_vsc=0.05, slots 1,2,3 switched -> fit_outside_top4=True
    sig_with_out.loc[40, "n_ak8"] = np.int16(5)
    sig_with_out.loc[40, "n_ak8_cand"] = np.int16(2)
    sig_with_out.loc[40, "fit_vsc"] = np.float32(0.05)
    sig_with_out.loc[40, "ak8_0_vsc"] = np.float32(0.20)
    sig_with_out.loc[40, "ak8_1_vsc"] = np.float32(0.05)
    for k in (1, 2, 3):
        sig_with_out.loc[40, f"ak8_{k}_pt"] = np.float32(200.0 - 10.0 * k)
        sig_with_out.loc[40, f"ak8_{k}_switched"] = np.int8(1)
        sig_with_out.loc[40, f"ak8_{k}_m_sd"] = np.float32(85.0)
        sig_with_out.loc[40, f"ak8_{k}_m_reg_w2p"] = np.float32(85.0)
        sig_with_out.loc[40, f"ak8_{k}_m_reg_gen"] = np.float32(85.0)

    clean_da = _make_full_skim_df(30, is_mc=0, ch_id=2, fit_vsc=0.3, fit_m_sd=180.0, fit_m_reg_w2p=185.0, seed=3, event_offset=100)
    out_clean = _write_case(base_tmp / "clean", clean_da, sig_df_override=sig_with_out)
    d_npz = np.load(out_clean / "ml_dataset_v26.npz", allow_pickle=False)
    for k in (
        "X_tab", "tok8", "m8", "is_fit8", "tok4", "m4", "ctx", "met_pt", "inv_keep_prob",
        "w", "w_base", "w_255", "fit_outside_top4_counts", "region_migration_ch0to4",
    ):
        assert k in d_npz.files, f"Missing {k}"
    assert d_npz["X_tab"].shape == (130, 160), d_npz["X_tab"].shape
    assert d_npz["tok8"].shape == (130, 4, 29), d_npz["tok8"].shape
    assert int(np.sum(d_npz["fit_outside_top4_counts"])) == 1
    assert int(d_npz["fit_outside_top4_counts"][0, 2, 2]) == 1  # VVV, 2_ak8_res, Fail_near
    assert np.allclose(d_npz["w"], d_npz["w_base"] * d_npz["inv_keep_prob"])
    assert np.all(np.isfinite(d_npz["met_pt"]))
    assert_data_blinded(
        pd.DataFrame({
            "is_mc": d_npz["is_mc"], "fit_vsc": d_npz["fit_vsc"],
            "fit_m_sd": d_npz["fit_msd"], "fit_m_reg_w2p": d_npz["fit_mreg"],
        }),
        context="pilot_npz_clean",
    )

    # (b) Poisoned fit_m_sd (set on both underlying ak8_1 and skim fit_m_sd so derived blinding catches it)
    bad_msd = clean_da.copy()
    bad_msd.loc[5, "fit_m_sd"] = 100.0
    bad_msd.loc[5, "ak8_1_m_sd"] = 100.0
    try:
        _write_case(base_tmp / "bad_msd", bad_msd)
        raise RuntimeError("Expected AssertionError for poisoned fit_m_sd")
    except AssertionError:
        pass

    # (c) Poisoned fit_m_reg_w2p even with sideband fit_m_sd
    bad_mreg = clean_da.copy()
    bad_mreg.loc[5, "fit_m_sd"] = 180.0
    bad_mreg.loc[5, "ak8_1_m_sd"] = 180.0
    bad_mreg.loc[5, "fit_m_reg_w2p"] = 90.0
    bad_mreg.loc[5, "ak8_1_m_reg_w2p"] = 90.0
    try:
        _write_case(base_tmp / "bad_mreg", bad_mreg)
        raise RuntimeError("Expected AssertionError for poisoned fit_m_reg_w2p")
    except AssertionError:
        pass

    # (d) Poisoned NaN mass in Pass
    bad_nan = clean_da.copy()
    bad_nan.loc[5, "fit_m_sd"] = np.nan
    bad_nan.loc[5, "ak8_1_m_sd"] = np.nan
    try:
        _write_case(base_tmp / "bad_nan", bad_nan)
        raise RuntimeError("Expected AssertionError for NaN fit_m_sd in Pass")
    except AssertionError:
        pass

    # (e) Skim Pass tampering (skim fit_m_sd disagrees with derived ak8_1_m_sd)
    bad_tamper = clean_da.copy()
    bad_tamper.loc[5, "fit_m_sd"] = 199.0
    try:
        _write_case(base_tmp / "bad_tamper", bad_tamper)
        raise RuntimeError("Expected AssertionError for skim/derived Pass disagreement")
    except AssertionError:
        pass
    print(f"[PASS] test_build_arrays_poisoned_window_and_unbiasedness (tmp={base_tmp})")


def _direct_disco_sq_on2_f64(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    n = len(x)
    w = np.maximum(w.astype(np.float64), 0.0)
    w_n = w / np.sum(w)
    a = np.zeros((n, n), dtype=np.float64)
    b = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            a[i, j] = abs(x[i] - x[j])
            b[i, j] = abs(y[i] - y[j])
    a_r = np.zeros(n, dtype=np.float64)
    b_r = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            a_r[i] += w_n[j] * a[i, j]
            b_r[i] += w_n[j] * b[i, j]
    a_m = float(np.sum(w_n * a_r))
    b_m = float(np.sum(w_n * b_r))
    vcov_xy = vcov_xx = vcov_yy = 0.0
    for i in range(n):
        for j in range(n):
            Aij = a[i, j] - a_r[i] - a_r[j] + a_m
            Bij = b[i, j] - b_r[i] - b_r[j] + b_m
            ww = w_n[i] * w_n[j]
            vcov_xy += ww * Aij * Bij
            vcov_xx += ww * Aij * Aij
            vcov_yy += ww * Bij * Bij
    return float(vcov_xy / np.sqrt(vcov_xx * vcov_yy))


def test_jax_losses_and_event_part() -> None:
    import jax
    import jax.numpy as jnp
    from event_part_v26 import EventParTV26, disco_sq, mode_penalty, stratified_disco_sq, verify_symmetries

    # 1. Weighted DisCo vs direct O(N^2) reference
    rng = np.random.default_rng(123)
    n = 64
    x_np = rng.normal(0.0, 1.0, n)
    y_np = 0.6 * x_np + 0.4 * rng.normal(0.0, 1.0, n)
    w_np = rng.uniform(0.05, 5.0, n)
    ref = _direct_disco_sq_on2_f64(x_np, y_np, w_np)
    got32 = float(disco_sq(jnp.asarray(x_np, dtype=jnp.float32), jnp.asarray(y_np, dtype=jnp.float32), jnp.asarray(w_np, dtype=jnp.float32)))
    assert abs(got32 - ref) < 1e-6, (got32, ref)

    # Perfect linear relation -> R^2 == 1.0
    got_lin = float(disco_sq(jnp.asarray(x_np, dtype=jnp.float32), jnp.asarray(3.0 * x_np + 1.0, dtype=jnp.float32), jnp.asarray(w_np, dtype=jnp.float32)))
    assert abs(got_lin - 1.0) < 1e-6, got_lin

    # Ties & zero weights -> finite gradient
    x_tie = jnp.asarray(np.r_[np.full(8, 0.5), rng.normal(0.0, 1.0, 24)], dtype=jnp.float32)
    y_tie = jnp.asarray(rng.uniform(0.0, 1.0, 32), dtype=jnp.float32)
    w_tie = jnp.asarray(np.r_[np.zeros(4), rng.uniform(0.1, 2.0, 28)], dtype=jnp.float32)
    g_tie = jax.grad(lambda x: disco_sq(x, y_tie, w_tie))(x_tie)
    assert np.all(np.isfinite(np.asarray(g_tie))), g_tie

    # N=1024 stability
    x_big = jnp.asarray(rng.normal(0.0, 1.0, 1024), dtype=jnp.float32)
    y_big = jnp.asarray(rng.uniform(0.0, 1.0, 1024), dtype=jnp.float32)
    w_big = jnp.asarray(rng.uniform(0.1, 3.0, 1024), dtype=jnp.float32)
    v_big = float(disco_sq(x_big, y_big, w_big))
    assert np.isfinite(v_big) and 0.0 <= v_big <= 1.0 + 1e-6, v_big

    # 2. Stratified DisCo: n=2 stratum skipped (no R^2=1.0 bias), active strata match exact weighted mean
    st = np.array([0] * 30 + [1] * 30 + [2] * 2, dtype=np.int32)
    xs = rng.normal(0.0, 1.0, 62).astype(np.float32)
    ys = rng.uniform(0.0, 1.0, 62).astype(np.float32)
    ws = np.full(62, 1.0, dtype=np.float32)
    s_got = float(stratified_disco_sq(jnp.asarray(xs), jnp.asarray(ys), jnp.asarray(ws), jnp.asarray(st), n_strata=5))
    d0 = float(disco_sq(jnp.asarray(xs[:30]), jnp.asarray(ys[:30]), jnp.asarray(ws[:30])))
    d1 = float(disco_sq(jnp.asarray(xs[30:60]), jnp.asarray(ys[30:60]), jnp.asarray(ws[30:60])))
    s_exp = 0.5 * (d0 + d1)  # stratum 2 (n=2) skipped, strata 3,4 empty
    assert abs(s_got - s_exp) < 1e-6, (s_got, s_exp)
    g_st = jax.grad(lambda x: stratified_disco_sq(x, jnp.asarray(ys), jnp.asarray(ws), jnp.asarray(st), n_strata=5))(jnp.asarray(xs))
    assert np.all(np.isfinite(np.asarray(g_st)))
    assert np.all(np.asarray(g_st)[60:] == 0.0)

    # 3. MoDe penalty degrees (Bonnet recurrence)
    m_grid = jnp.linspace(0.0, 1.0, 1001, dtype=jnp.float32)
    u_grid = 2.0 * m_grid - 1.0
    w_grid = jnp.ones_like(m_grid)
    p3 = 0.5 * (5.0 * u_grid**3 - 3.0 * u_grid)
    p4 = 0.125 * (35.0 * u_grid**4 - 30.0 * u_grid**2 + 3.0)
    assert float(mode_penalty(u_grid, m_grid, w_grid, max_deg=2)) < 1e-4
    assert float(mode_penalty(p3, m_grid, w_grid, max_deg=2)) < 1e-4
    assert float(mode_penalty(p3, m_grid, w_grid, max_deg=3)) > 0.4
    assert float(mode_penalty(p4, m_grid, w_grid, max_deg=3)) < 1e-4
    assert float(mode_penalty(p4, m_grid, w_grid, max_deg=4)) > 0.25
    try:
        mode_penalty(u_grid, m_grid, w_grid, max_deg=1)
        raise RuntimeError("Expected ValueError for max_deg=1")
    except ValueError:
        pass
    g_md = jax.grad(lambda p: mode_penalty(p, m_grid, w_grid, max_deg=3))(p3)
    assert np.all(np.isfinite(np.asarray(g_md)))

    # 4. EventParTV26 symmetries + explicit met_pt
    sym = verify_symmetries()
    print("[PASS] test_jax_losses_and_event_part", sym)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("vvv", "jax"))
    args = ap.parse_args()
    if args.mode == "vvv":
        test_features_and_labels()
        test_derive_fit_jet_and_f2_f3()
        test_metrics_roc_ties_and_small_classes()
        test_metrics_sr_nonclosure_and_variance()
        test_build_arrays_poisoned_window_and_unbiasedness()
    else:
        test_jax_losses_and_event_part()


if __name__ == "__main__":
    main()
