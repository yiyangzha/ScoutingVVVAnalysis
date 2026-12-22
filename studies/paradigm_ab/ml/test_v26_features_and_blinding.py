"""Unit tests for v26 blinding invariants, fit-jet mass masking, and token shapes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from features_v26 import apply_score_filter_masks, assert_data_blinded, build_event_part_tensors, build_tabular_features


def _make_dummy_df(n: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    d: dict[str, np.ndarray] = {
        "is_mc": np.ones(n, dtype=np.int8),
        "n_ak8": np.full(n, 2, dtype=np.int16),
        "n_ak4_all": np.full(n, 3, dtype=np.int16),
        "n_ak4_clean": np.full(n, 2, dtype=np.int16),
        "n_ak8_cand": np.full(n, 2, dtype=np.int16),
        "n_ak4_avail": np.full(n, 2, dtype=np.int16),
        "n_ak8_pass": np.full(n, 2, dtype=np.int16),
        "n_ak4_avail_pass": np.full(n, 2, dtype=np.int16),
        "met_pt": rng.uniform(20, 200, n).astype(np.float32),
        "met_phi": rng.uniform(-np.pi, np.pi, n).astype(np.float32),
        "min_dphi_met_ak8": rng.uniform(0, 3, n).astype(np.float32),
        "min_dphi_met_ak4": rng.uniform(0, 3, n).astype(np.float32),
        "max_ak8_tau_prob": rng.uniform(0, 0.1, n).astype(np.float32),
        "ht_ak8": rng.uniform(400, 1200, n).astype(np.float32),
        "ht_ak4": rng.uniform(100, 500, n).astype(np.float32),
        "ht_total": rng.uniform(500, 1600, n).astype(np.float32),
        "m_jj_all_near84": rng.uniform(40, 150, n).astype(np.float32),
        "m_jj_avail_near84": rng.uniform(40, 150, n).astype(np.float32),
        "had_met_guarded": np.zeros(n, dtype=np.int8),
        "channel_id_uni": np.full(n, 2, dtype=np.int8),
        "fit_ak8_slot": np.ones(n, dtype=np.int8),
        "fit_pt": np.full(n, 230.0, dtype=np.float32),
        "fit_vsc": np.full(n, 0.4, dtype=np.float32),
        "fit_m_sd": np.full(n, 85.0, dtype=np.float32),
        "fit_m_reg_w2p": np.full(n, 84.0, dtype=np.float32),
        "fit_m_reg_gen": np.full(n, 84.0, dtype=np.float32),
    }
    for k in range(4):
        d[f"ak8_{k}_pt"] = np.where(k < 2, 250.0 - 20 * k, 0.0).astype(np.float32)
        d[f"ak8_{k}_eta"] = rng.uniform(-2, 2, n).astype(np.float32)
        d[f"ak8_{k}_phi"] = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
        d[f"ak8_{k}_m_sd"] = np.full(n, 85.0 + 10 * k, dtype=np.float32)
        d[f"ak8_{k}_m_reg_w2p"] = np.full(n, 84.0 + 10 * k, dtype=np.float32)
        d[f"ak8_{k}_m_reg_gen"] = np.full(n, 84.0 + 10 * k, dtype=np.float32)
        d[f"ak8_{k}_vsc"] = np.full(n, 0.5 - 0.1 * k, dtype=np.float32)
        d[f"ak8_{k}_switched"] = np.zeros(n, dtype=np.int8)
        d[f"ak8_{k}_n_near_ak4_pass"] = np.zeros(n, dtype=np.int16)
        d[f"ak8_{k}_near_ak4_mjj"] = np.full(n, 82.0 + k, dtype=np.float32)
        d[f"ak8_{k}_min_dr_ak4_avail"] = np.full(n, 1.2, dtype=np.float32)
        for p in ("QCD", "Xbb", "Xbc", "Xbs", "Xcc", "Xcs", "Xgg", "Xqq", "Xss", "Xtauhtaue", "Xtauhtauh", "Xtauhtaum", "Xud"):
            d[f"ak8_{k}_prob_{p}"] = np.full(n, 0.05, dtype=np.float32)
        for s in ("n2b1", "n3b1", "tau1", "tau2", "tau3", "tau4"):
            d[f"ak8_{k}_{s}"] = np.full(n, 0.3, dtype=np.float32)
    for j in range(10):
        d[f"ak4_{j}_pt"] = np.where(j < 3, 60.0 - 5 * j, 0.0).astype(np.float32)
        d[f"ak4_{j}_eta"] = rng.uniform(-2, 2, n).astype(np.float32)
        d[f"ak4_{j}_phi"] = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
        d[f"ak4_{j}_mass"] = np.full(n, 10.0, dtype=np.float32)
        d[f"ak4_{j}_is_avail"] = np.where(j < 2, 1, 0).astype(np.int8)
        for p in ("probb", "probbb", "probleptonicB", "probc", "probg", "probuds"):
            d[f"ak4_{j}_{p}"] = np.full(n, 0.15, dtype=np.float32)
    return pd.DataFrame(d)


def test_blinding_and_mass_masking() -> None:
    df = _make_dummy_df(6)
    assert_data_blinded(df, context="mc_only")

    # Poison 1 Data row inside [50, 150] on m_reg_w2p even if m_sd is sideband
    df_p = df.copy()
    df_p.loc[2, "is_mc"] = 0
    df_p.loc[2, "fit_m_sd"] = 180.0
    df_p.loc[2, "fit_m_reg_w2p"] = 90.0
    try:
        assert_data_blinded(df_p, context="poisoned_mreg")
        raise RuntimeError("Expected blinding assertion to fail!")
    except AssertionError:
        pass

    # Sideband Data must pass
    df_sb = df.copy()
    df_sb["is_mc"] = 0
    df_sb["fit_m_sd"] = 180.0
    df_sb["fit_m_reg_w2p"] = 185.0
    assert_data_blinded(df_sb, context="data_sideband")

    # Fail (vsc=0.099) inside [50, 150] must pass blinding
    df_fail = df.copy()
    df_fail["is_mc"] = 0
    df_fail["fit_vsc"] = 0.099
    df_fail["fit_m_sd"] = 85.0
    df_fail["fit_m_reg_w2p"] = 85.0
    assert_data_blinded(df_fail, context="data_fail_in_win")

    # Missing is_mc must raise KeyError (fail-closed)
    df_no_mc = df.drop(columns=["is_mc"])
    try:
        assert_data_blinded(df_no_mc, context="missing_is_mc")
        raise RuntimeError("Expected KeyError for missing is_mc!")
    except KeyError:
        pass

    # Pass Data with NaN mass or NaN fit_vsc must raise AssertionError
    for bad_col, bad_val in (("fit_m_sd", np.nan), ("fit_m_reg_w2p", np.nan), ("fit_vsc", np.nan)):
        df_bad = df_sb.copy()
        df_bad.loc[1, bad_col] = bad_val
        try:
            assert_data_blinded(df_bad, context=f"nan_{bad_col}")
            raise RuntimeError(f"Expected AssertionError for NaN {bad_col}!")
        except AssertionError:
            pass

    # Exact closed window boundaries m=50.0 and m=150.0 with vsc=0.10 must fail blinding
    for col in ("fit_m_sd", "fit_m_reg_w2p"):
        for edge in (50.0, 150.0):
            df_edge = df_sb.copy()
            df_edge.loc[0, "fit_vsc"] = 0.10
            df_edge.loc[0, col] = edge
            try:
                assert_data_blinded(df_edge, context=f"edge_{col}_{edge}")
                raise RuntimeError(f"Expected AssertionError at {col}={edge}!")
            except AssertionError:
                pass

    # Fit-jet mass masking check in tabular & EventParT tokens
    X, names = build_tabular_features(df)
    assert X.shape == (6, 160), X.shape
    assert "m_jj_all_near84" not in names
    assert all("tau2" not in nm for nm in names), "Corrupted tau2/tau21/tau32 must be excluded from X_tab!"
    # Feature builders must not read ak8_*_tau2 at all
    df_notau2 = df.drop(columns=[f"ak8_{k}_tau2" for k in range(4)])
    X_nt2, names_nt2 = build_tabular_features(df_notau2)
    assert names_nt2 == names and np.array_equal(X_nt2, X, equal_nan=True)

    idx_m1 = names.index("ak8_1_m_sd_nonfit")
    idx_m0 = names.index("ak8_0_m_sd_nonfit")
    idx_nm1 = names.index("ak8_1_near_ak4_mjj_nonfit")
    idx_nm0 = names.index("ak8_0_near_ak4_mjj_nonfit")
    assert np.all(np.isnan(X[:, idx_m1])), "fit_jet slot 1 mass must be NaN in tabular!"
    assert np.all(np.isfinite(X[:, idx_m0])), "non-fit slot 0 mass should stay finite!"
    assert np.all(np.isnan(X[:, idx_nm1])), "fit_jet slot 1 near_ak4_mjj must be NaN in tabular!"
    assert np.all(np.isfinite(X[:, idx_nm0])), "non-fit slot 0 near_ak4_mjj should stay finite!"

    # Padded AK4 slots (j >= 3 in dummy df) must have NaN for qvsg/bvsall/cvsl/cvsb
    for j in range(3, 6):
        for suf in ("qvsg", "bvsall", "cvsl", "cvsb"):
            idx_j = names.index(f"ak4_{j}_{suf}")
            assert np.all(np.isnan(X[:, idx_j])), f"padded ak4_{j}_{suf} must be NaN in tabular!"

    toks = build_event_part_tensors(df)
    toks_nt2 = build_event_part_tensors(df_notau2)
    for tk in toks:
        assert np.array_equal(toks[tk], toks_nt2[tk])
    assert toks["tok8"].shape == (6, 4, 29), toks["tok8"].shape
    assert toks["tok4"].shape == (6, 10, 9)
    assert toks["ctx"].shape == (6, 12)
    # Cols 3,4 of tok8 are m_sd, m_reg_w2p; col 8 is near_ak4_mjj -> must be 0.0 on fit slot 1
    assert np.all(toks["tok8"][:, 1, 3:5] == 0.0), "fit_jet mass must be masked to 0 in tok8!"
    assert np.all(toks["tok8"][:, 0, 3:5] > 0.0), "non-fit slot 0 mass should stay non-zero in tok8!"
    assert np.all(toks["tok8"][:, 1, 8] == 0.0), "fit_jet near_ak4_mjj must be masked to 0 in tok8!"
    assert np.all(toks["tok8"][:, 0, 8] > 0.0), "non-fit slot 0 near_ak4_mjj should stay non-zero in tok8!"

    # Test B-ScoreFilt mask vs B-RawSym mask and Q3 invariant is_fit8 <= m8_filt
    m8_f, m4_f = apply_score_filter_masks(toks["tok8"], toks["m8"], toks["tok4"], toks["m4"])
    assert m8_f.shape == toks["m8"].shape and m4_f.shape == toks["m4"].shape
    assert np.all(toks["is_fit8"] <= m8_f), "is_fit8 must always sit on unswitched m8_filt == 1 slot!"
    # Dummy ak4 has uniform 0.15 -> qvsg = 0.30/0.45 = 0.667 >= 0.50, bvsall = 0.45/0.90 = 0.50 (not < 0.50) -> filtered out
    assert np.all(m4_f == 0.0), "ak4 failing BvsAll < 0.50 must be masked out in score_filt!"
    print("ALL v26 feature & blinding tests PASSED:", X.shape, toks["tok8"].shape, toks["tok4"].shape)


if __name__ == "__main__":
    test_blinding_and_mass_masking()
