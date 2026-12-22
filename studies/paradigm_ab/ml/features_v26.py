"""Unified v26 feature, token, pairwise, and strict blinding builders for Paradigm A & B.

Ensures:
  1. Strict Data blinding inside Pass [50, 150] GeV on BOTH m_SD and m_reg_w2p.
  2. Zero fit-jet mass leakage into classifier features (masks fit_jet mass/m_sd/m_reg
     for both Paradigm A tabular features and Paradigm B Event-ParT tokens).
  3. Exact AK8 <-> AK4 cross-object inputs for BOTH Paradigm A and Paradigm B.
  4. Exact AK8/AK4 permutation equivariance & azimuthal rotation invariance in Event-ParT tokens.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

PAR_T_PROBS = (
    "QCD", "Xbb", "Xbc", "Xbs", "Xcc", "Xcs", "Xgg",
    "Xqq", "Xss", "Xtauhtaue", "Xtauhtauh", "Xtauhtaum", "Xud",
)
# Exclude tau2: skim/run_v26_skim.py:407 wrote ak8.mass**2 via coffea LorentzVector.tau2
SUBSTRUCT = ("n2b1", "n3b1", "tau1", "tau3", "tau4")
UPART_AK4_PROBS = ("probb", "probbb", "probleptonicB", "probc", "probg", "probuds")

N_TABULAR_FEATURES = 160
TOK8_DIM = 29
TOK4_DIM = 9
CTX_DIM = 12

CHANNELS_UNI = {
    0: "3_ak8",
    1: "had_met_guarded",
    2: "2_ak8_res",
    3: "2_ak8_unr",
    4: "1_ak8_ge2j",
}


def derive_fit_jet(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Derive the spec-compliant fit jet from ak8_{0..3} candidate slots (the single source of truth).

    Rules (REQUIREMENTS.md 2.6, S1 fix):
      - Valid slot k in 0..3: ak8_{k}_pt > 0.
      - Candidate slot: valid AND ak8_{k}_switched == 0 (slot order == VvsQCD descending order).
      - Target candidate index r = 1 (2nd candidate) if n_ak8_cand >= 2, else r = 0 if n_ak8_cand == 1.
      - If n_ak8_cand == 0, there is no fit jet (fit_slot = -1, never allowed in channel_id_uni in 0..4).
      - If n_ak8_cand >= r + 1 but fewer than r + 1 candidate slots appear in 0..3, the fit jet sits
        beyond the stored top-4 AK8 jets and fit_outside_top4 is True (fit_slot = -1).
    Works identically on nominal parquets and jet-variation parquets (parquet_vars/<var>/).
    """
    n_ev = len(df)
    if n_ev == 0:
        return {
            "fit_slot": np.empty(0, dtype=np.int8),
            "fit_outside_top4": np.empty(0, dtype=bool),
            "fit_pt": np.empty(0, dtype=np.float32),
            "fit_vsc": np.empty(0, dtype=np.float32),
            "fit_m_sd": np.empty(0, dtype=np.float32),
            "fit_m_reg_w2p": np.empty(0, dtype=np.float32),
            "fit_m_reg_gen": np.empty(0, dtype=np.float32),
        }

    n_ak8 = df["n_ak8"].to_numpy(dtype=np.int64)
    n_ak8_cand = df["n_ak8_cand"].to_numpy(dtype=np.int64)
    ch_uni = df["channel_id_uni"].to_numpy(dtype=np.int64)

    pt4 = np.stack([df[f"ak8_{k}_pt"].to_numpy(dtype=np.float32) for k in range(4)], axis=1)
    sw4 = np.stack([df[f"ak8_{k}_switched"].to_numpy(dtype=np.int16) for k in range(4)], axis=1)
    vsc4 = np.stack([df[f"ak8_{k}_vsc"].to_numpy(dtype=np.float32) for k in range(4)], axis=1)
    msd4 = np.stack([df[f"ak8_{k}_m_sd"].to_numpy(dtype=np.float32) for k in range(4)], axis=1)
    mreg4 = np.stack([df[f"ak8_{k}_m_reg_w2p"].to_numpy(dtype=np.float32) for k in range(4)], axis=1)
    mgen4 = np.stack([df[f"ak8_{k}_m_reg_gen"].to_numpy(dtype=np.float32) for k in range(4)], axis=1)

    valid = pt4 > 0.0
    if np.any(valid & (sw4 != 0) & (sw4 != 1)):
        raise ValueError("ak8_{k}_switched must be 0 or 1 on all valid AK8 slots (pt > 0)")

    cand = valid & (sw4 == 0)
    n_valid = np.sum(valid, axis=1, dtype=np.int64)
    c4 = np.sum(cand, axis=1, dtype=np.int64)

    if np.any((n_ak8 < 0) | (n_ak8_cand < 0) | (n_ak8_cand > n_ak8)):
        raise ValueError("Inconsistent n_ak8 / n_ak8_cand: expected 0 <= n_ak8_cand <= n_ak8")
    if np.any(n_valid != np.minimum(n_ak8, 4)):
        raise ValueError("Inconsistent AK8 multiplicity: valid slots (pt > 0) != min(n_ak8, 4)")
    if np.any(c4 > n_ak8_cand):
        raise ValueError("Inconsistent AK8 candidates: candidate slots in top-4 exceed n_ak8_cand")
    if np.any((n_ak8 <= 4) & (c4 != n_ak8_cand)):
        raise ValueError("Inconsistent AK8 candidates: when n_ak8 <= 4, top-4 candidate count must equal n_ak8_cand")
    if np.any((n_ak8_cand == 0) & (ch_uni >= 0) & (ch_uni <= 4)):
        raise ValueError("Rows with n_ak8_cand == 0 must not carry channel_id_uni in 0..4")

    target_rank_1b = np.where(n_ak8_cand >= 2, 2, np.where(n_ak8_cand == 1, 1, 0))
    csum = np.cumsum(cand, axis=1, dtype=np.int64)
    match = cand & (csum == target_rank_1b[:, None]) & (target_rank_1b[:, None] > 0)
    found = np.any(match, axis=1)

    fit_slot = np.where(found, np.argmax(match, axis=1), -1).astype(np.int8)
    fit_outside_top4 = ((n_ak8_cand >= 1) & (~found)).astype(bool)

    row_idx = np.arange(n_ev)
    safe_slot = np.where(found, fit_slot.astype(np.int64), 0)
    fit_pt = np.where(found, pt4[row_idx, safe_slot], 0.0).astype(np.float32)
    fit_vsc = np.where(found, vsc4[row_idx, safe_slot], -1.0).astype(np.float32)
    fit_m_sd = np.where(found, msd4[row_idx, safe_slot], np.nan).astype(np.float32)
    fit_m_reg_w2p = np.where(found, mreg4[row_idx, safe_slot], np.nan).astype(np.float32)
    fit_m_reg_gen = np.where(found, mgen4[row_idx, safe_slot], np.nan).astype(np.float32)

    return {
        "fit_slot": fit_slot,
        "fit_outside_top4": fit_outside_top4,
        "fit_pt": fit_pt,
        "fit_vsc": fit_vsc,
        "fit_m_sd": fit_m_sd,
        "fit_m_reg_w2p": fit_m_reg_w2p,
        "fit_m_reg_gen": fit_m_reg_gen,
    }


def assert_pass_skim_matches_derived(
    df: pd.DataFrame,
    derived: dict[str, np.ndarray],
    *,
    context: str = "",
) -> None:
    """Assert that every skim Pass row (skim fit_vsc >= 0.10) matches derive_fit_jet identically."""
    skim_vsc = df["fit_vsc"].to_numpy(dtype=np.float32)
    pass_m = np.isfinite(skim_vsc) & (skim_vsc >= 0.10)
    if not np.any(pass_m):
        return
    if np.any(derived["fit_outside_top4"][pass_m]):
        n_out = int(np.sum(derived["fit_outside_top4"][pass_m]))
        raise AssertionError(f"Pass invariance failed ({context}): {n_out} skim Pass rows flagged fit_outside_top4")

    skim_slot = df["fit_ak8_slot"].to_numpy(dtype=np.int8)
    if not np.array_equal(skim_slot[pass_m], derived["fit_slot"][pass_m]):
        n_bad = int(np.sum(skim_slot[pass_m] != derived["fit_slot"][pass_m]))
        raise AssertionError(f"Pass invariance failed ({context}): {n_bad} skim Pass rows differ in fit_slot")

    for col in ("fit_pt", "fit_vsc", "fit_m_sd", "fit_m_reg_w2p", "fit_m_reg_gen"):
        a = df[col].to_numpy(dtype=np.float32)[pass_m]
        b = derived[col][pass_m]
        if not np.array_equal(a, b, equal_nan=True):
            n_bad = int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
            raise AssertionError(f"Pass invariance failed ({context}): {n_bad} skim Pass rows differ in {col}")


def assert_data_blinded(df: pd.DataFrame, *, context: str = "") -> None:
    """Raise KeyError if required blinding columns are missing, or AssertionError if any Data row
    has non-finite fit_vsc or sits inside Pass [50, 150] GeV (or has non-finite mass in Pass) on m_SD or m_reg_w2p."""
    required = ("is_mc", "fit_vsc", "fit_m_sd", "fit_m_reg_w2p")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"assert_data_blinded ({context}) missing required columns: {missing}")
    is_data = df["is_mc"].to_numpy() == 0
    if not np.any(is_data):
        return
    vsc = df["fit_vsc"].to_numpy()[is_data]
    msd = df["fit_m_sd"].to_numpy()[is_data]
    mreg = df["fit_m_reg_w2p"].to_numpy()[is_data]
    bad_vsc = ~np.isfinite(vsc)
    in_pass = np.isfinite(vsc) & (vsc >= 0.10)
    hit_mass = in_pass & (
        (~np.isfinite(msd))
        | ((msd >= 50.0) & (msd <= 150.0))
        | (~np.isfinite(mreg))
        | ((mreg >= 50.0) & (mreg <= 150.0))
    )
    n_bad_vsc = int(np.sum(bad_vsc))
    n_hit_mass = int(np.sum(hit_mass))
    if n_bad_vsc > 0 or n_hit_mass > 0:
        raise AssertionError(
            f"STRICT BLINDING VIOLATION ({context}): {n_hit_mass} Data Pass rows in [50, 150] GeV or non-finite mass, "
            f"{n_bad_vsc} Data rows with non-finite fit_vsc!"
        )


def compute_ak4_upart_derived(df: pd.DataFrame, j: int) -> dict[str, np.ndarray]:
    """Compute QvsG, BvsAll, CvsL, CvsB for ak4_all slot j."""
    pb = df[f"ak4_{j}_probb"].to_numpy(dtype=np.float32) + df[f"ak4_{j}_probbb"].to_numpy(dtype=np.float32) + df[f"ak4_{j}_probleptonicB"].to_numpy(dtype=np.float32)
    pc = df[f"ak4_{j}_probc"].to_numpy(dtype=np.float32)
    pg = df[f"ak4_{j}_probg"].to_numpy(dtype=np.float32)
    puds = df[f"ak4_{j}_probuds"].to_numpy(dtype=np.float32)
    pq = puds + pc
    den_qg = pq + pg
    ptot = pb + den_qg
    den_cl = pc + puds
    den_cb = pc + pb
    qvsg = np.where(den_qg > 0, pq / np.where(den_qg > 0, den_qg, 1.0), 0.0).astype(np.float32)
    bvsall = np.where(ptot > 0, pb / np.where(ptot > 0, ptot, 1.0), 1.0).astype(np.float32)
    cvsl = np.where(den_cl > 0, pc / np.where(den_cl > 0, den_cl, 1.0), 0.0).astype(np.float32)
    cvsb = np.where(den_cb > 0, pc / np.where(den_cb > 0, den_cb, 1.0), 0.0).astype(np.float32)
    return {"qvsg": qvsg, "bvsall": bvsall, "cvsl": cvsl, "cvsb": cvsb}


def _dphi_np(phi1: np.ndarray, phi2: np.ndarray) -> np.ndarray:
    return np.abs((phi1 - phi2 + np.pi) % (2.0 * np.pi) - np.pi)


def build_tabular_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Build leakage-free tabular features (160 cols) WITH AK8 <-> AK4 cross-object inputs for Paradigm A.

    Masks fit_jet mass/m_sd/m_reg_* so no fit-jet mass enters classifier inputs, derives fit_slot
    exclusively via derive_fit_jet(df), excludes corrupted ak8_*_tau2 columns, and maps -1 sentinels
    in n2b1/n3b1 to NaN.
    """
    n_ev = len(df)
    fit_slot = derive_fit_jet(df)["fit_slot"]

    cols: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, arr: np.ndarray) -> None:
        names.append(name)
        cols.append(np.asarray(arr, dtype=np.float32))

    # Global event & arbitration multiplicity context
    for c in (
        "n_ak8", "n_ak4_all", "n_ak4_clean", "n_ak8_cand", "n_ak4_avail",
        "n_ak8_pass", "n_ak4_avail_pass", "met_pt", "min_dphi_met_ak8",
        "min_dphi_met_ak4", "max_ak8_tau_prob", "ht_ak8", "ht_ak4", "ht_total",
        "m_jj_avail_near84", "had_met_guarded",
    ):
        add(c, df[c].to_numpy(dtype=np.float32))

    # Massless-jet diboson / triboson invariant kinematics (independent of fit_jet mass!)
    pt0 = df["ak8_0_pt"].to_numpy(dtype=np.float32)
    eta0 = np.nan_to_num(df["ak8_0_eta"].to_numpy(dtype=np.float32), nan=0.0)
    phi0 = np.nan_to_num(df["ak8_0_phi"].to_numpy(dtype=np.float32), nan=0.0)
    pt1 = df["ak8_1_pt"].to_numpy(dtype=np.float32)
    eta1 = np.nan_to_num(df["ak8_1_eta"].to_numpy(dtype=np.float32), nan=0.0)
    phi1 = np.nan_to_num(df["ak8_1_phi"].to_numpy(dtype=np.float32), nan=0.0)

    dr01 = np.where((pt0 > 0) & (pt1 > 0), np.hypot(eta0 - eta1, _dphi_np(phi0, phi1)), np.nan)
    mjj_massless_01 = np.where(
        (pt0 > 0) & (pt1 > 0),
        np.sqrt(np.maximum(2.0 * pt0 * pt1 * (np.cosh(np.clip(eta0 - eta1, -6.0, 6.0)) - np.cos(phi0 - phi1)), 0.0)),
        np.nan,
    )
    add("dr_ak8_01", dr01)
    add("m_massless_ak8_01", mjj_massless_01)
    add("pt_ratio_ak8_1_0", np.where(pt0 > 0, pt1 / np.maximum(pt0, 1.0), 0.0))

    # Top-3 AK8 jets (VvsQCD-ordered): mask mass/m_sd/m_reg when k == fit_slot
    for k in range(3):
        is_fit_k = (fit_slot == k)
        ptk = df[f"ak8_{k}_pt"].to_numpy(dtype=np.float32)
        valid_k = ptk > 0.0
        add(f"ak8_{k}_pt", ptk)
        add(f"ak8_{k}_eta", df[f"ak8_{k}_eta"].to_numpy(dtype=np.float32))
        add(f"ak8_{k}_vsc", df[f"ak8_{k}_vsc"].to_numpy(dtype=np.float32))
        add(f"ak8_{k}_switched", df[f"ak8_{k}_switched"].to_numpy(dtype=np.float32))
        add(f"ak8_{k}_is_fit", is_fit_k.astype(np.float32))

        # Non-fit AK8 jet mass & m_reg only (strictly NaN on fit_jet)
        for mcol in ("m_sd", "m_reg_w2p"):
            mvals = df[f"ak8_{k}_{mcol}"].to_numpy(dtype=np.float32).copy()
            mvals[is_fit_k | (~valid_k)] = np.nan
            add(f"ak8_{k}_{mcol}_nonfit", mvals)

        # GlobalParT 13 heads + H->WW*->4q combinations + Substructure
        for p in PAR_T_PROBS:
            add(f"ak8_{k}_prob_{p}", df[f"ak8_{k}_prob_{p}"].to_numpy(dtype=np.float32))
        # Explicit HWW4q proxy ratio: (Xqq+Xud+Xcs+Xcc)/(num+QCD)
        p_hww_num = (
            df[f"ak8_{k}_prob_Xqq"].to_numpy(dtype=np.float32)
            + df[f"ak8_{k}_prob_Xud"].to_numpy(dtype=np.float32)
            + df[f"ak8_{k}_prob_Xcs"].to_numpy(dtype=np.float32)
            + df[f"ak8_{k}_prob_Xcc"].to_numpy(dtype=np.float32)
        )
        p_qcd = df[f"ak8_{k}_prob_QCD"].to_numpy(dtype=np.float32)
        add(f"ak8_{k}_h4q_proxy", np.where((p_hww_num + p_qcd) > 0, p_hww_num / np.maximum(p_hww_num + p_qcd, 1e-6), 0.0))

        for s in SUBSTRUCT:
            val_s = df[f"ak8_{k}_{s}"].to_numpy(dtype=np.float32)
            if s in ("n2b1", "n3b1"):
                val_s = np.where((~valid_k) | (val_s == -1.0), np.nan, val_s)
            else:
                val_s = np.where(valid_k, val_s, np.nan)
            add(f"ak8_{k}_{s}", val_s)
        t3 = df[f"ak8_{k}_tau3"].to_numpy(dtype=np.float32)
        t4 = df[f"ak8_{k}_tau4"].to_numpy(dtype=np.float32)
        add(f"ak8_{k}_tau43", np.where(valid_k & (t3 > 0), t4 / np.maximum(t3, 1e-6), np.nan))

        # Cross-object AK8 <-> AK4 descriptors (mask in-cone AK4 dijet mass on fit_jet)
        add(f"ak8_{k}_n_near_ak4_pass", df[f"ak8_{k}_n_near_ak4_pass"].to_numpy(dtype=np.float32))
        near_mjj_k = df[f"ak8_{k}_near_ak4_mjj"].to_numpy(dtype=np.float32).copy()
        near_mjj_k[is_fit_k | (~valid_k)] = np.nan
        add(f"ak8_{k}_near_ak4_mjj_nonfit", near_mjj_k)
        mdr_k = df[f"ak8_{k}_min_dr_ak4_avail"].to_numpy(dtype=np.float32).copy()
        mdr_k[(~np.isfinite(mdr_k)) | (~valid_k)] = np.nan
        add(f"ak8_{k}_min_dr_ak4_avail", mdr_k)
        add(f"ak8_{k}_dphi_met", np.where(valid_k, _dphi_np(df[f"ak8_{k}_phi"].to_numpy(dtype=np.float32), df["met_phi"].to_numpy(dtype=np.float32)), np.nan))

    # Top-6 AK4_all (pT-ordered) with UParT derived scores & availability
    for j in range(6):
        ptj = df[f"ak4_{j}_pt"].to_numpy(dtype=np.float32)
        valid_j = ptj > 0.0
        up = compute_ak4_upart_derived(df, j)
        add(f"ak4_{j}_pt", ptj)
        add(f"ak4_{j}_eta", df[f"ak4_{j}_eta"].to_numpy(dtype=np.float32))
        add(f"ak4_{j}_mass", df[f"ak4_{j}_mass"].to_numpy(dtype=np.float32))
        add(f"ak4_{j}_is_avail", df[f"ak4_{j}_is_avail"].to_numpy(dtype=np.float32))
        add(f"ak4_{j}_qvsg", np.where(valid_j, up["qvsg"], np.nan))
        add(f"ak4_{j}_bvsall", np.where(valid_j, up["bvsall"], np.nan))
        add(f"ak4_{j}_cvsl", np.where(valid_j, up["cvsl"], np.nan))
        add(f"ak4_{j}_cvsb", np.where(valid_j, up["cvsb"], np.nan))

    X = np.stack(cols, axis=1).astype(np.float32)
    assert X.shape == (n_ev, N_TABULAR_FEATURES), (X.shape, N_TABULAR_FEATURES)
    return X, names


def build_event_part_tensors(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build permutation-equivariant padded token arrays for Event-ParT (Paradigm A or B).

    Tokens:
      - tok8: (N, 4, 29) -> [log1p(pt), eta, phi, m_sd_nonfit, m_reg_nonfit, vsc, switched,
                            n_near_ak4_pass, near_ak4_mjj_scaled, min_dr_ak4_avail, dphi_met,
                            13 GlobalParT probs, 5 Substruct (log1p(max(n2b1,0)), log1p(max(n3b1,0)), tau1, tau3, tau4)]
        Note: EventParT drops phi (col 2) from per-token embedding (only uses phi in 15x15
        pair_bias & dphi_met), ensuring exact azimuthal invariance and AK8/AK4 permutation equivariance.
      - m8: (N, 4) float32 validity mask (1.0 if pt > 0)
      - is_fit8: (N, 4) float32 binary flag (1.0 on derived fit_slot)
      - tok4: (N, 10, 9) -> [log1p(pt), eta, phi, log1p(mass), is_avail, qvsg, bvsall, cvsl, cvsb]
      - m4: (N, 10) float32 validity mask (1.0 if pt > 0)
      - ctx: (N, 12) float32 global context (invariant under AK8/AK4 permutations & phi rotations)
    """
    n_ev = len(df)
    fit_slot = derive_fit_jet(df)["fit_slot"]
    met_phi = df["met_phi"].to_numpy(dtype=np.float32)

    tok8_list = []
    m8 = np.zeros((n_ev, 4), dtype=np.float32)
    is_fit8 = np.zeros((n_ev, 4), dtype=np.float32)

    for k in range(4):
        pt = df[f"ak8_{k}_pt"].to_numpy(dtype=np.float32)
        valid = pt > 0.0
        m8[:, k] = valid.astype(np.float32)
        is_fit = (fit_slot == k) & valid
        is_fit8[:, k] = is_fit.astype(np.float32)

        eta = np.nan_to_num(df[f"ak8_{k}_eta"].to_numpy(dtype=np.float32), nan=0.0)
        phi = np.nan_to_num(df[f"ak8_{k}_phi"].to_numpy(dtype=np.float32), nan=0.0)
        msd = np.nan_to_num(df[f"ak8_{k}_m_sd"].to_numpy(dtype=np.float32), nan=0.0)
        mreg = np.nan_to_num(df[f"ak8_{k}_m_reg_w2p"].to_numpy(dtype=np.float32), nan=0.0)
        # Strict masking: hide fit_jet mass from token features
        msd = np.where(is_fit | (~valid), 0.0, np.clip(msd, 0.0, 500.0) / 250.0)
        mreg = np.where(is_fit | (~valid), 0.0, np.clip(mreg, 0.0, 500.0) / 250.0)

        vsc = np.where(valid, np.clip(np.nan_to_num(df[f"ak8_{k}_vsc"].to_numpy(dtype=np.float32), nan=0.0), 0.0, 1.0), 0.0)
        sw = np.where(valid, np.nan_to_num(df[f"ak8_{k}_switched"].to_numpy(dtype=np.float32), nan=0.0), 0.0)
        n_near = np.where(valid, np.nan_to_num(df[f"ak8_{k}_n_near_ak4_pass"].to_numpy(dtype=np.float32), nan=0.0) / 4.0, 0.0)
        near_mjj = np.where(is_fit | (~valid), 0.0, np.nan_to_num(df[f"ak8_{k}_near_ak4_mjj"].to_numpy(dtype=np.float32), nan=0.0) / 200.0)
        min_dr_raw = np.nan_to_num(
            df[f"ak8_{k}_min_dr_ak4_avail"].to_numpy(dtype=np.float32),
            nan=4.0,
            posinf=4.0,
            neginf=0.0,
        )
        min_dr = np.where(valid, np.clip(min_dr_raw, 0.0, 6.0) / 4.0, 0.0)
        dphi_m = np.where(valid, _dphi_np(phi, met_phi) / np.pi, 0.0)

        feats = [
            np.where(valid, np.log1p(np.clip(pt, 0.0, 5000.0)), 0.0),
            np.where(valid, eta, 0.0),
            np.where(valid, phi, 0.0),
            msd,
            mreg,
            vsc,
            sw,
            n_near,
            near_mjj,
            min_dr,
            dphi_m,
        ]
        for p in PAR_T_PROBS:
            feats.append(np.where(valid, np.nan_to_num(df[f"ak8_{k}_prob_{p}"].to_numpy(dtype=np.float32), nan=0.0), 0.0))
        for s in SUBSTRUCT:
            val_s = np.nan_to_num(
                df[f"ak8_{k}_{s}"].to_numpy(dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if s in ("n2b1", "n3b1"):
                # -1 sentinel maps to 0.0; non-negative values keep dynamic range via log1p
                scaled_s = np.log1p(np.maximum(val_s, 0.0))
            else:
                scaled_s = np.clip(val_s, 0.0, 5.0)
            feats.append(np.where(valid, scaled_s, 0.0))

        tok8_list.append(np.stack(feats, axis=1).astype(np.float32))

    tok8 = np.stack(tok8_list, axis=1)  # (N, 4, 29)
    assert tok8.shape == (n_ev, 4, TOK8_DIM), (tok8.shape, TOK8_DIM)

    tok4_list = []
    m4 = np.zeros((n_ev, 10), dtype=np.float32)
    for j in range(10):
        pt = df[f"ak4_{j}_pt"].to_numpy(dtype=np.float32)
        valid = pt > 0.0
        m4[:, j] = valid.astype(np.float32)
        eta = np.nan_to_num(df[f"ak4_{j}_eta"].to_numpy(dtype=np.float32), nan=0.0)
        phi = np.nan_to_num(df[f"ak4_{j}_phi"].to_numpy(dtype=np.float32), nan=0.0)
        mass = np.nan_to_num(df[f"ak4_{j}_mass"].to_numpy(dtype=np.float32), nan=0.0)
        avail = np.nan_to_num(df[f"ak4_{j}_is_avail"].to_numpy(dtype=np.float32), nan=0.0)
        up = compute_ak4_upart_derived(df, j)
        feats4 = [
            np.where(valid, np.log1p(np.clip(pt, 0.0, 5000.0)), 0.0),
            np.where(valid, eta, 0.0),
            np.where(valid, phi, 0.0),
            np.where(valid, np.log1p(np.clip(mass, 0.0, 500.0)), 0.0),
            np.where(valid, avail, 0.0),
            np.where(valid, up["qvsg"], 0.0),
            np.where(valid, up["bvsall"], 0.0),
            np.where(valid, up["cvsl"], 0.0),
            np.where(valid, up["cvsb"], 0.0),
        ]
        tok4_list.append(np.stack(feats4, axis=1).astype(np.float32))

    tok4 = np.stack(tok4_list, axis=1)  # (N, 10, 9)

    ctx = np.stack(
        [
            df["n_ak8_cand"].to_numpy(dtype=np.float32),
            df["n_ak4_avail"].to_numpy(dtype=np.float32),
            df["n_ak8_pass"].to_numpy(dtype=np.float32),
            df["n_ak4_avail_pass"].to_numpy(dtype=np.float32),
            np.log1p(np.clip(df["met_pt"].to_numpy(dtype=np.float32), 0.0, 5000.0)),
            np.nan_to_num(df["min_dphi_met_ak8"].to_numpy(dtype=np.float32), nan=3.14),
            np.nan_to_num(df["min_dphi_met_ak4"].to_numpy(dtype=np.float32), nan=3.14),
            np.nan_to_num(df["max_ak8_tau_prob"].to_numpy(dtype=np.float32), nan=0.0),
            np.log1p(np.clip(df["ht_ak8"].to_numpy(dtype=np.float32), 0.0, 10000.0)),
            np.log1p(np.clip(df["ht_ak4"].to_numpy(dtype=np.float32), 0.0, 10000.0)),
            np.nan_to_num(df["m_jj_avail_near84"].to_numpy(dtype=np.float32), nan=0.0) / 200.0,
            df["had_met_guarded"].to_numpy(dtype=np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    m8_filt, _ = apply_score_filter_masks(tok8, m8, tok4, m4)
    if np.any(is_fit8 > m8_filt):
        n_bad = int(np.sum(is_fit8 > m8_filt))
        raise AssertionError(f"Q3 violation: {n_bad} slots have is_fit8 > m8_filt")
    return {"tok8": tok8, "m8": m8, "is_fit8": is_fit8, "tok4": tok4, "m4": m4, "ctx": ctx}


def apply_score_filter_masks(
    tok8: np.ndarray,
    m8: np.ndarray,
    tok4: np.ndarray,
    m4: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (m8_filt, m4_filt) for B-ScoreFilt: keeps only ak8_cand and ak4_avail_pass."""
    # tok8[..., 6] == switched (1.0 if switched to AK4); tok4[..., 4] == is_avail, [5]=qvsg, [6]=bvsall
    m8_filt = m8 * (1.0 - np.clip(tok8[..., 6], 0.0, 1.0))
    pass4 = (tok4[..., 4] > 0.5) & (tok4[..., 5] >= 0.50) & (tok4[..., 6] < 0.50)
    m4_filt = m4 * pass4.astype(np.float32)
    return m8_filt.astype(np.float32), m4_filt.astype(np.float32)


def build_target_labels(
    proc_id: np.ndarray,
    is_sig: np.ndarray,
    gen_mult_bucket: np.ndarray,
    mode: str = "binary",
) -> tuple[np.ndarray, int]:
    """Build target class indices and n_classes for Binary, 6-Class, or 8-Class Topology/Decay.

    Groups in proc_id: 0=VVV, 1=VH, 2=Top, 3=VV, 4=VJets, 5=QCD, 6=Data(->QCD if used as bkg).
    """
    proc_arr = np.asarray(proc_id)
    sig_arr = np.asarray(is_sig)
    gen_arr = np.asarray(gen_mult_bucket)
    if np.any((proc_arr < 0) | (proc_arr > 6)):
        raise ValueError(f"proc_id out of valid range [0, 6]: min={proc_arr.min()}, max={proc_arr.max()}")
    if np.any((sig_arr != 0) & (sig_arr != 1)):
        raise ValueError("is_sig must contain only 0 and 1")

    n = len(proc_arr)
    if mode == "binary":
        return sig_arr.astype(np.int64), 1
    if mode == "cls6":
        y = np.where(proc_arr == 6, 5, proc_arr).astype(np.int64)
        return y, 6
    if mode == "cls8":
        sig_m = sig_arr == 1
        if np.any(sig_m & ((proc_arr != 0) & (proc_arr != 1))):
            raise ValueError("Signal rows (is_sig == 1) must have proc_id in {0 (VVV), 1 (VH)} for cls8")
        if np.any(sig_m & (gen_arr < 0)):
            raise ValueError("Signal rows (is_sig == 1) must have gen_mult_bucket >= 0 for cls8")
        y = np.full(n, -1, dtype=np.int64)
        y[proc_arr == 2] = 4  # Top
        y[proc_arr == 3] = 5  # VV
        y[proc_arr == 4] = 6  # VJets
        y[(proc_arr == 5) | (proc_arr == 6)] = 7  # QCD / Data-SB
        y[sig_m & (proc_arr == 0) & (gen_arr == 0)] = 0  # Sig_allhad_VVV
        y[sig_m & (proc_arr == 1) & (gen_arr == 0)] = 1  # Sig_allhad_VH
        y[sig_m & (gen_arr == 1)] = 2                   # Sig_had_MET
        y[sig_m & (gen_arr >= 2)] = 3                   # Sig_lep_leak
        if np.any(y < 0):
            raise ValueError(f"Unclassified rows remaining in cls8 target construction: {int(np.sum(y < 0))}")
        return y, 8
    raise ValueError(f"Unsupported target mode: {mode}")
