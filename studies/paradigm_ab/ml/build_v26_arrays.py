"""Two-pass streaming builder for unified v26 Paradigm A & B ML/evaluation arrays.

Joint Mass Pool Definition (Q5):
  POOL_MASS_MIN_GEV <= fit_m_sd <= POOL_MASS_MAX_GEV AND
  POOL_MASS_MIN_GEV <= fit_m_reg_w2p <= POOL_MASS_MAX_GEV
  with POOL_MASS_MIN_GEV = 20.0, POOL_MASS_MAX_GEV = 250.0 (head-to-head m_SD vs m_reg_w2p
  comparisons share the identical event pool; channel_id_uni in 0..4 and fit inside top-4).

Fit-Jet Derivation (F-1 / Q2):
  Always derives fit_slot and fit_* from ak8_{0..3}_{pt,switched,vsc,m_sd,m_reg_w2p,m_reg_gen}
  via derive_fit_jet(). Rows with fit_outside_top4 are excluded identically in MC and Data BEFORE
  region typing and subsampling, and their counts are stored in npz metadata and summary JSON.

Pass 1 streams 100% of skimmed Parquet files in batches (< 4 GB RAM) to:
  - Verify Pass/blinding invariance (skim Pass rows == derive_fit_jet) and assert strict Data blinding
    on derived fit_* across all batches (fit_vsc >= 0.10 inside [50, 150] GeV on m_SD or m_reg_w2p).
  - Record exact 100%-statistics MC yields & Data sideband counts across all 5 hadronic channels,
    plus fit_outside_top4 exclusions and skim-vs-derived region migration counts.
  - Determine per-stratum keep probabilities for unbiased stratified subsampling.

Pass 2 extracts:
  - X_tab (N, 160): leakage-free tabular features WITH AK8 <-> AK4 cross-object inputs (Paradigm A;
    tau2/tau21/tau32 dropped per Q7)
  - tok8 (N, 4, 29), m8 (N, 4), is_fit8 (N, 4), tok4 (N, 10, 9), m4 (N, 10), ctx (N, 12) (Paradigm B & Event-ParT)
  - Metadata & targets: fit_msd, fit_mreg, fit_vsc (derived), ch_id, had_met, fold, event,
    met_pt, met_phi, w_base, inv_keep_prob, w, w_255, is_mc, is_sig, is_qcd, proc_id,
    gen_decay_class, gen_mult_bucket, full_w_sum, raw_counts, kept_counts, keep_prob,
    fit_outside_top4_counts, region_migration_ch0to4, feature_names.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import time
import zipfile
import zlib

import numpy as np
from numpy.lib import format as npy_fmt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from features_v26 import (
    CHANNELS_UNI,
    N_TABULAR_FEATURES,
    PAR_T_PROBS,
    SUBSTRUCT,
    TOK8_DIM,
    UPART_AK4_PROBS,
    apply_score_filter_masks,
    assert_data_blinded,
    assert_pass_skim_matches_derived,
    build_event_part_tensors,
    build_tabular_features,
    derive_fit_jet,
)
from locations import DATA_DIR

TARGET_LUMI_FB = 255.8

# Named joint mass pool constants (Q5): identical pool for head-to-head m_SD vs m_reg_w2p comparisons
POOL_MASS_MIN_GEV = 20.0
POOL_MASS_MAX_GEV = 250.0

GROUPS = ("VVV", "VH", "Top", "VV", "VJets", "QCD", "Data")
GROUP_TO_ID = {g: i for i, g in enumerate(GROUPS)}
PPS_GROUPS = ("Top", "VV", "VJets", "QCD")
PPS_GROUP_IDS = frozenset(GROUP_TO_ID[g] for g in PPS_GROUPS)
REG_TYPES = ("Pass_win", "Pass_sb", "Fail_near", "Fail_far")


def solve_pps_tau(abs_w: np.ndarray, cap: int, *, inplace: bool = False) -> tuple[float, int]:
    """Solve exact truncated PPS threshold tau_s so sum_i min(1, |w_i| / tau_s) == cap_s.

    Returns (tau_s, n_certainty_rows):
      - tau_s = 0.0 when len(abs_w) <= cap (every row kept with p_i = 1.0).
      - tau_s = +inf when cap == 0 or len(abs_w) == 0 (0 rows kept).
      - Otherwise tau_s > 0.0 such that sum_i min(1, |w_i| / tau_s) == cap within float64 precision.
    """
    cap_i = int(cap)
    if cap_i < 0:
        raise ValueError(f"cap must be non-negative, got {cap_i}")
    w = np.asarray(abs_w, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"abs_w must be 1D, got shape {w.shape}")
    n = int(w.shape[0])
    if n > 0:
        if not np.all(np.isfinite(w)):
            raise ValueError("Non-finite weights passed to solve_pps_tau")
        if np.any(w <= 0.0):
            raise ValueError("Non-positive |w| passed to solve_pps_tau; all weights must be non-zero")
    if cap_i == 0 or n == 0:
        return float(np.inf), 0
    if n <= cap_i:
        return 0.0, n

    if inplace and isinstance(abs_w, np.ndarray) and abs_w.dtype == np.float64 and abs_w.ndim == 1:
        abs_w.sort()
        b = abs_w
    else:
        b = np.sort(w)

    cs = np.cumsum(b, dtype=np.float64)
    k_arr = np.arange(cap_i, dtype=np.int64)
    rem_idx = n - 1 - k_arr
    ok = cs[rem_idx] >= (cap_i - k_arr).astype(np.float64) * b[rem_idx]
    hits = np.flatnonzero(ok)
    if len(hits) == 0:
        raise RuntimeError(f"solve_pps_tau failed to find threshold for n={n}, cap={cap_i}")
    k = int(hits[0])

    rem_sum = float(np.sum(b[: n - k], dtype=np.float64))
    tau = rem_sum / float(cap_i - k)
    while k > 0 and tau > b[n - k]:
        k -= 1
        rem_sum = float(np.sum(b[: n - k], dtype=np.float64))
        tau = rem_sum / float(cap_i - k)
    while k < cap_i - 1 and tau < b[n - 1 - k]:
        k += 1
        rem_sum = float(np.sum(b[: n - k], dtype=np.float64))
        tau = rem_sum / float(cap_i - k)

    exp_kept = float(np.sum(np.minimum(1.0, b / tau), dtype=np.float64))
    if abs(exp_kept - float(cap_i)) > 1e-6 * float(cap_i):
        raise RuntimeError(
            f"solve_pps_tau sum(p) mismatch: got {exp_kept}, expected {cap_i} (tau={tau}, n={n}, k={k})"
        )
    n_cert = int(np.sum(b >= tau))
    return float(tau), n_cert


def pps_inclusion_probs(abs_w: np.ndarray, tau: float) -> np.ndarray:
    """Compute truncated PPS inclusion probabilities min(1, |w| / tau)."""
    w = np.asarray(abs_w, dtype=np.float64)
    if tau <= 0.0:
        return np.ones(len(w), dtype=np.float64)
    if np.isinf(tau):
        return np.zeros(len(w), dtype=np.float64)
    return np.minimum(1.0, w / float(tau))


def _splitmix64(arr: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = np.asarray(arr, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _reg_type(fit_vsc: np.ndarray, m_sd: np.ndarray, m_reg: np.ndarray) -> np.ndarray:
    """0=Pass_win, 1=Pass_sb, 2=Fail_near (0.01 <= vsc < 0.10), 3=Fail_far (vsc < 0.01)."""
    is_pass = fit_vsc >= 0.10
    in_win = ((m_sd >= 50.0) & (m_sd <= 150.0)) | ((m_reg >= 50.0) & (m_reg <= 150.0))
    rt = np.full(len(fit_vsc), 3, dtype=np.int8)
    rt[fit_vsc >= 0.01] = 2
    rt[is_pass & (~in_win)] = 1
    rt[is_pass & in_win] = 0
    return rt


def _stratum_cap(grp_id: int, ch_id: int, reg_t: int) -> int:
    grp = GROUPS[grp_id]
    if grp == "VVV":
        return 150_000
    if grp == "VH":
        return 80_000 if ch_id <= 4 else 0
    if grp == "Data":
        if reg_t == 0:
            return 0  # strictly blinded
        if reg_t == 1:
            return 100_000  # Pass sideband
        if reg_t == 2:
            return 60_000   # Fail_near
        return 25_000       # Fail_far
    if grp == "QCD":
        if reg_t == 0:
            return 80_000
        if reg_t == 1:
            return 60_000
        if reg_t == 2:
            return 60_000
        return 25_000
    # Top, VV, VJets
    return 50_000


def _sample_norm_from_metas(metas: list[dict]) -> dict[str, dict]:
    by_sample: dict[str, dict] = {}
    for m in metas:
        if m["kind"] != "mc":
            continue
        s = m["sample"]
        rec = by_sample.setdefault(
            s,
            {
                "sample": s,
                "process_class": m["process_class"],
                "xsec_fb": float(m["xsec_fb"]),
                "sum_genw_processed": 0.0,
            },
        )
        rec["sum_genw_processed"] += float(m["sum_genw_processed"])
    for s, rec in by_sample.items():
        if rec["sum_genw_processed"] <= 0.0:
            raise RuntimeError(f"Non-positive sum_genw_processed for {s}: {rec['sum_genw_processed']}")
        rec["weight_255_scale"] = rec["xsec_fb"] * TARGET_LUMI_FB / rec["sum_genw_processed"]
    return by_sample


def _dedup_cols(cols: list[str]) -> list[str]:
    out = list(dict.fromkeys(cols))
    for c in out:
        if (c.startswith("ak8_") and c.endswith("_tau2")) or c in ("m_vv_top2", "m_vvv_cand"):
            raise AssertionError(f"Forbidden column requested: {c}")
    return out


def _tab_feature_cols() -> list[str]:
    cols = [
        "n_ak8", "n_ak4_all", "n_ak4_clean", "n_ak8_cand", "n_ak4_avail",
        "n_ak8_pass", "n_ak4_avail_pass", "met_pt", "met_phi", "min_dphi_met_ak8",
        "min_dphi_met_ak4", "max_ak8_tau_prob", "ht_ak8", "ht_ak4", "ht_total",
        "m_jj_avail_near84", "had_met_guarded", "channel_id_uni",
    ]
    for k in range(4):
        cols.extend([
            f"ak8_{k}_pt", f"ak8_{k}_switched", f"ak8_{k}_vsc",
            f"ak8_{k}_m_sd", f"ak8_{k}_m_reg_w2p", f"ak8_{k}_m_reg_gen",
        ])
    for k in range(3):
        cols.extend([
            f"ak8_{k}_eta", f"ak8_{k}_phi",
            f"ak8_{k}_n_near_ak4_pass", f"ak8_{k}_near_ak4_mjj", f"ak8_{k}_min_dr_ak4_avail",
        ])
        cols.extend([f"ak8_{k}_prob_{p}" for p in PAR_T_PROBS])
        cols.extend([f"ak8_{k}_{s}" for s in SUBSTRUCT])
    for j in range(6):
        cols.extend([f"ak4_{j}_pt", f"ak4_{j}_eta", f"ak4_{j}_mass", f"ak4_{j}_is_avail"])
        cols.extend([f"ak4_{j}_{p}" for p in UPART_AK4_PROBS])
    return _dedup_cols(cols)


def _epart_feature_cols() -> list[str]:
    cols = [
        "n_ak8", "n_ak8_cand", "n_ak4_avail", "n_ak8_pass", "n_ak4_avail_pass",
        "met_pt", "met_phi", "min_dphi_met_ak8", "min_dphi_met_ak4",
        "max_ak8_tau_prob", "ht_ak8", "ht_ak4", "m_jj_avail_near84",
        "had_met_guarded", "channel_id_uni",
    ]
    for k in range(4):
        cols.extend([
            f"ak8_{k}_pt", f"ak8_{k}_eta", f"ak8_{k}_phi",
            f"ak8_{k}_m_sd", f"ak8_{k}_m_reg_w2p", f"ak8_{k}_m_reg_gen",
            f"ak8_{k}_vsc", f"ak8_{k}_switched",
            f"ak8_{k}_n_near_ak4_pass", f"ak8_{k}_near_ak4_mjj", f"ak8_{k}_min_dr_ak4_avail",
        ])
        cols.extend([f"ak8_{k}_prob_{p}" for p in PAR_T_PROBS])
        cols.extend([f"ak8_{k}_{s}" for s in SUBSTRUCT])
    for j in range(10):
        cols.extend([f"ak4_{j}_pt", f"ak4_{j}_eta", f"ak4_{j}_phi", f"ak4_{j}_mass", f"ak4_{j}_is_avail"])
        cols.extend([f"ak4_{j}_{p}" for p in UPART_AK4_PROBS])
    return _dedup_cols(cols)


def _write_npy_to_zip(zf: zipfile.ZipFile, name: str, arr: np.ndarray) -> None:
    with zf.open(f"{name}.npy", mode="w", force_zip64=True) as fid:
        npy_fmt.write_array(fid, np.asanyarray(arr), allow_pickle=False)


def build_arrays(
    prod_out: Path,
    out_dir: Path,
    *,
    batch_size: int = 200000,
    sample_norm_path: Path | None = None,
    lumi_json_path: Path | None = None,
    allow_meta_norm: bool = False,
    data_lumi_fb_override: float | None = None,
) -> dict:
    """Two-pass streaming build of unified v26 arrays with strict blinding and Horvitz-Thompson weights."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_threads = max(1, min(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")), os.cpu_count() or 1))
    pa.set_cpu_count(n_threads)
    pa.set_io_thread_count(n_threads)

    metas = [json.loads(p.read_text()) for p in sorted((prod_out / "meta").glob("task_*.json"))]
    assert len(metas) > 0, "No task metadata found!"
    for m in metas:
        if int(m.get("n_files_failed", 0)) != 0 or int(m.get("n_files_ok", -1)) != int(m.get("n_files_requested", -2)):
            raise RuntimeError(
                f"Incomplete/failed skim task {m.get('tag')}: ok={m.get('n_files_ok')}/"
                f"{m.get('n_files_requested')}, failed={m.get('n_files_failed')}"
            )

    norm_p = sample_norm_path if sample_norm_path is not None else (prod_out / "sample_norm.json")
    if norm_p.is_file():
        sample_norm = json.loads(norm_p.read_text())
    elif allow_meta_norm:
        sample_norm = _sample_norm_from_metas(metas)
    else:
        raise FileNotFoundError(f"Missing sample_norm.json: {norm_p} (pass --allow-meta-norm for pilot runs)")

    lumi_p = lumi_json_path if lumi_json_path is not None else (prod_out / "lumi_2024G_v26_exact.json")
    data_lumi_fb: float | None
    data_scale_255: float | None
    if data_lumi_fb_override is not None:
        if data_lumi_fb_override <= 0.0:
            raise ValueError(f"data_lumi_fb_override must be positive, got {data_lumi_fb_override}")
        data_lumi_fb = float(data_lumi_fb_override)
        data_scale_255 = TARGET_LUMI_FB / data_lumi_fb
    elif lumi_p.is_file():
        lumi_json = json.loads(lumi_p.read_text())
        data_lumi_fb = float(lumi_json["hlt_jetht_recorded_fb"])
        data_scale_255 = TARGET_LUMI_FB / data_lumi_fb
    elif allow_meta_norm:
        data_lumi_fb = None
        data_scale_255 = None
    else:
        raise FileNotFoundError(f"Missing lumi JSON: {lumi_p} (pass --lumi-json, --data-lumi-fb, or --allow-meta-norm)")

    # Pass 1: exact 100% yields, stratum raw counts, and background |w_base| for exact PPS tau solve
    raw_counts = np.zeros((len(GROUPS), 5, 4), dtype=np.int64)
    full_w_sum = np.zeros((len(GROUPS), 5, 4), dtype=np.float64)
    fit_outside_top4_counts = np.zeros((len(GROUPS), 5, 4), dtype=np.int64)
    fit_outside_top4_ch5_counts = np.zeros((len(GROUPS), 4), dtype=np.int64)
    region_migration_ch0to4 = np.zeros((len(GROUPS), 5, 4, 4), dtype=np.int64)
    slot_changed_ch0to4 = np.zeros((len(GROUPS), 5), dtype=np.int64)
    mass_changed_ch0to4 = np.zeros((len(GROUPS), 5, 3), dtype=np.int64)  # [msd_changed, mreg_changed, any_changed]
    pool_gain_loss_ch0to4 = np.zeros((len(GROUPS), 5, 4), dtype=np.int64)  # 0:both_out,1:both_in,2:skim_only,3:der_only
    bg_abs_w_chunks: dict[tuple[int, int, int], list[np.ndarray]] = {}

    scan_cols = [
        "event", "is_mc", "channel_id_uni", "gen_weight_pu", "n_ak8", "n_ak8_cand",
        # Read skim fit_* ONLY for Pass invariance assertion and migration reporting
        "fit_ak8_slot", "fit_pt", "fit_vsc", "fit_m_sd", "fit_m_reg_w2p", "fit_m_reg_gen",
    ]
    for k in range(4):
        scan_cols.extend([
            f"ak8_{k}_pt", f"ak8_{k}_switched", f"ak8_{k}_vsc",
            f"ak8_{k}_m_sd", f"ak8_{k}_m_reg_w2p", f"ak8_{k}_m_reg_gen",
        ])

    def _assert_derived_blinded(bdf_in: pd.DataFrame, derived_in: dict[str, np.ndarray], context: str) -> None:
        df_chk = pd.DataFrame(
            {
                "is_mc": bdf_in["is_mc"].to_numpy(),
                "fit_vsc": derived_in["fit_vsc"],
                "fit_m_sd": derived_in["fit_m_sd"],
                "fit_m_reg_w2p": derived_in["fit_m_reg_w2p"],
            }
        )
        assert_data_blinded(df_chk, context=context)

    for m in metas:
        nom_p = m["paths_by_key"].get("nominal")
        if not nom_p:
            continue
        is_mc = m["kind"] == "mc"
        grp = m["process_class"]
        grp_id = GROUP_TO_ID[grp]
        scale = float(sample_norm[m["sample"]]["weight_255_scale"]) if is_mc else 1.0

        pf = pq.ParquetFile(nom_p)
        for batch in pf.iter_batches(batch_size=batch_size, columns=scan_cols):
            bdf = batch.to_pandas()
            derived = derive_fit_jet(bdf)
            assert_pass_skim_matches_derived(bdf, derived, context=f"Pass1 {m['tag']}")
            if not is_mc:
                _assert_derived_blinded(bdf, derived, context=f"Pass1 derived {m['tag']}")

            ch = bdf["channel_id_uni"].to_numpy(dtype=np.int16)
            skim_slot = bdf["fit_ak8_slot"].to_numpy(dtype=np.int8)
            skim_vsc = bdf["fit_vsc"].to_numpy(dtype=np.float32)
            skim_msd = bdf["fit_m_sd"].to_numpy(dtype=np.float32)
            skim_mreg = bdf["fit_m_reg_w2p"].to_numpy(dtype=np.float32)
            rt_skim = _reg_type(skim_vsc, skim_msd, skim_mreg)

            vsc = derived["fit_vsc"]
            msd = derived["fit_m_sd"]
            mreg = derived["fit_m_reg_w2p"]
            outside = derived["fit_outside_top4"]
            in_top4_fit = ~outside

            # Record rows excluded because the true ak8_cand fit jet lies beyond stored top-4 AK8
            if np.any(outside):
                out_ch = outside & (ch >= 0) & (ch <= 4)
                if np.any(out_ch):
                    flat_out = ch[out_ch].astype(np.int64) * 4 + rt_skim[out_ch].astype(np.int64)
                    fit_outside_top4_counts[grp_id] += np.bincount(flat_out, minlength=20).reshape(5, 4)
                out_other = outside & ((ch < 0) | (ch > 4))
                if np.any(out_other):
                    fit_outside_top4_ch5_counts[grp_id] += np.bincount(rt_skim[out_other].astype(np.int64), minlength=4)

            # Migration & mass-change diagnostics across in_top4_fit rows in channels 0..4
            valid_ch = in_top4_fit & (ch >= 0) & (ch <= 4)
            if np.any(valid_ch):
                ch_v = ch[valid_ch].astype(np.int64)
                rt_s_v = rt_skim[valid_ch].astype(np.int64)
                rt_d_v = _reg_type(vsc[valid_ch], msd[valid_ch], mreg[valid_ch]).astype(np.int64)
                mig_idx = ch_v * 16 + rt_s_v * 4 + rt_d_v
                region_migration_ch0to4[grp_id] += np.bincount(mig_idx, minlength=80).reshape(5, 4, 4)

                slot_diff = derived["fit_slot"][valid_ch] != skim_slot[valid_ch]
                if np.any(slot_diff):
                    slot_changed_ch0to4[grp_id] += np.bincount(ch_v[slot_diff], minlength=5)

                msd_d = msd[valid_ch]
                msd_s = skim_msd[valid_ch]
                mreg_d = mreg[valid_ch]
                mreg_s = skim_mreg[valid_ch]
                msd_diff = ~((msd_d == msd_s) | (np.isnan(msd_d) & np.isnan(msd_s)))
                mreg_diff = ~((mreg_d == mreg_s) | (np.isnan(mreg_d) & np.isnan(mreg_s)))
                any_diff = msd_diff | mreg_diff
                for col_i, flag in enumerate((msd_diff, mreg_diff, any_diff)):
                    if np.any(flag):
                        mass_changed_ch0to4[grp_id, :, col_i] += np.bincount(ch_v[flag], minlength=5)

                in_win_s = (
                    (msd_s >= POOL_MASS_MIN_GEV)
                    & (msd_s <= POOL_MASS_MAX_GEV)
                    & (mreg_s >= POOL_MASS_MIN_GEV)
                    & (mreg_s <= POOL_MASS_MAX_GEV)
                ).astype(np.int64)
                in_win_d = (
                    (msd_d >= POOL_MASS_MIN_GEV)
                    & (msd_d <= POOL_MASS_MAX_GEV)
                    & (mreg_d >= POOL_MASS_MIN_GEV)
                    & (mreg_d <= POOL_MASS_MAX_GEV)
                ).astype(np.int64)
                code_gl = (in_win_d << 1) | in_win_s  # 0:both_out, 1:skim_only, 2:der_only, 3:both_in
                state_gl = np.where(code_gl == 3, 1, np.where(code_gl == 1, 2, np.where(code_gl == 2, 3, 0)))
                pool_gain_loss_ch0to4[grp_id] += np.bincount(ch_v * 4 + state_gl, minlength=20).reshape(5, 4)

            pool = (
                in_top4_fit
                & (ch >= 0)
                & (ch <= 4)
                & (msd >= POOL_MASS_MIN_GEV)
                & (msd <= POOL_MASS_MAX_GEV)
                & (mreg >= POOL_MASS_MIN_GEV)
                & (mreg <= POOL_MASS_MAX_GEV)
            )
            if not np.any(pool):
                continue
            ch_p = ch[pool]
            rt_p = _reg_type(vsc[pool], msd[pool], mreg[pool])
            w_p = bdf["gen_weight_pu"].to_numpy(dtype=np.float64)[pool] * scale
            if not is_mc:
                assert not np.any(rt_p == 0), "Data Pass window event detected in pool!"
            flat_idx = ch_p.astype(np.int64) * 4 + rt_p.astype(np.int64)
            raw_counts[grp_id] += np.bincount(flat_idx, minlength=20).reshape(5, 4)
            full_w_sum[grp_id] += np.bincount(flat_idx, weights=w_p, minlength=20).reshape(5, 4)
            if grp_id in PPS_GROUP_IDS:
                if not np.all(np.isfinite(w_p)):
                    raise RuntimeError(f"Non-finite background weight in Pass 1 ({m['tag']})")
                n_zero_w = int(np.sum(w_p == 0.0))
                if n_zero_w > 0:
                    raise RuntimeError(f"Found {n_zero_w} zero-weight rows in background pool ({m['tag']})")
                abs_w_p = np.abs(w_p).astype(np.float64)
                for cr in np.unique(flat_idx):
                    c_i = int(cr // 4)
                    r_i = int(cr % 4)
                    bg_abs_w_chunks.setdefault((grp_id, c_i, r_i), []).append(abs_w_p[flat_idx == cr])

    # Keep_prob stores uniform p_s for uniform groups and mean inclusion prob (cap_s / raw_s) for PPS groups
    keep_prob = np.zeros((len(GROUPS), 5, 4), dtype=np.float64)
    pps_tau = np.zeros((len(GROUPS), 5, 4), dtype=np.float64)
    pps_n_certainty = np.zeros((len(GROUPS), 5, 4), dtype=np.int64)
    sampling_scheme = np.array(["pps_abs_w" if g in PPS_GROUPS else "uniform" for g in GROUPS])
    for g in range(len(GROUPS)):
        for c in range(5):
            for r in range(4):
                n_tot = int(raw_counts[g, c, r])
                cap = _stratum_cap(g, c, r)
                if n_tot > 0:
                    keep_prob[g, c, r] = min(1.0, float(cap) / float(n_tot))
                if g in PPS_GROUP_IDS:
                    chunks = bg_abs_w_chunks.pop((g, c, r), [])
                    if n_tot > cap > 0:
                        arr_w = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
                        chunks.clear()
                        tau_s, n_cert = solve_pps_tau(arr_w, cap, inplace=True)
                        pps_tau[g, c, r] = tau_s
                        pps_n_certainty[g, c, r] = n_cert
                        del arr_w
                    else:
                        chunks.clear()
                        pps_n_certainty[g, c, r] = n_tot if cap > 0 else 0
    bg_abs_w_chunks.clear()
    gc.collect()
    pass1_peak_rss_mb = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
    print(f"[Pass 1] solved PPS tau across background strata (pass1_peak_rss_mb={pass1_peak_rss_mb})", flush=True)

    # Pass 2a: deterministic stratified selection & scalar metadata (bounded memory)
    kept_counts = np.zeros((len(GROUPS), 5, 4), dtype=np.int64)
    kept_w_sum = np.zeros((len(GROUPS), 5, 4), dtype=np.float64)
    scalar_keys = (
        "met_pt", "met_phi", "fit_msd", "fit_mreg", "fit_vsc", "ch_id", "had_met",
        "fold", "event", "w_base", "inv_keep_prob", "is_mc", "is_sig", "is_qcd",
        "proc_id", "gen_decay_class", "gen_mult_bucket",
    )
    scalar_parts: dict[str, list[np.ndarray]] = {k: [] for k in scalar_keys}
    kept_rg_map: dict[int, list[tuple[int, np.ndarray]]] = {}
    select_cols = _dedup_cols(
        list(scan_cols)
        + ["run", "luminosityBlock", "had_met_guarded", "fold", "met_pt", "met_phi", "gen_decay_class", "gen_mult_bucket"]
    )
    n_kept = 0

    for m_idx, m in enumerate(metas):
        nom_p = m["paths_by_key"].get("nominal")
        if not nom_p:
            continue
        is_mc = m["kind"] == "mc"
        grp = m["process_class"]
        grp_id = GROUP_TO_ID[grp]
        scale = float(sample_norm[m["sample"]]["weight_255_scale"]) if is_mc else 1.0
        sample_salt = _splitmix64(np.uint64(zlib.crc32(m["sample"].encode("utf-8")) & 0xFFFFFFFF))

        pf = pq.ParquetFile(nom_p)
        task_kept_rgs: list[tuple[int, np.ndarray]] = []
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i, columns=select_cols)
            if tbl.num_rows == 0:
                continue
            bdf = tbl.to_pandas()
            derived = derive_fit_jet(bdf)
            assert_pass_skim_matches_derived(bdf, derived, context=f"Pass2 {m['tag']}")
            if not is_mc:
                _assert_derived_blinded(bdf, derived, context=f"Pass2 derived {m['tag']}")

            ch = bdf["channel_id_uni"].to_numpy(dtype=np.int16)
            msd = derived["fit_m_sd"]
            mreg = derived["fit_m_reg_w2p"]
            vsc = derived["fit_vsc"]
            in_top4_fit = ~derived["fit_outside_top4"]
            pool = (
                in_top4_fit
                & (ch >= 0)
                & (ch <= 4)
                & (msd >= POOL_MASS_MIN_GEV)
                & (msd <= POOL_MASS_MAX_GEV)
                & (mreg >= POOL_MASS_MIN_GEV)
                & (mreg <= POOL_MASS_MAX_GEV)
            )
            if not np.any(pool):
                continue

            pool_idx = np.flatnonzero(pool)
            sub = bdf.loc[pool].reset_index(drop=True)
            ch_s = ch[pool]
            rt_s = _reg_type(vsc[pool], msd[pool], mreg[pool])
            w_base_s = sub["gen_weight_pu"].to_numpy(dtype=np.float64) * scale
            if grp_id in PPS_GROUP_IDS:
                taus_s = pps_tau[grp_id, ch_s, rt_s]
                probs = np.where(
                    taus_s > 0.0,
                    np.minimum(1.0, np.abs(w_base_s) / np.where(taus_s > 0.0, taus_s, 1.0)),
                    keep_prob[grp_id, ch_s, rt_s],
                )
            else:
                probs = keep_prob[grp_id, ch_s, rt_s]

            h = _splitmix64(sub["event"].to_numpy(dtype=np.uint64) ^ sample_salt)
            h = _splitmix64(
                h
                ^ (sub["run"].to_numpy(dtype=np.uint64) << np.uint64(32))
                ^ sub["luminosityBlock"].to_numpy(dtype=np.uint64)
            )
            h = _splitmix64(h ^ np.uint64(grp_id * 1009 + 17))
            u = (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)
            sel = u < probs
            if not np.any(sel):
                continue

            probs_k = probs[sel]
            if np.any(~np.isfinite(probs_k)) or np.any(probs_k <= 0.0):
                raise RuntimeError(f"Invalid kept inclusion probability in {m['tag']}")
            inv_kp_k = 1.0 / probs_k
            w_base_k = w_base_s[sel]

            task_kept_rgs.append((rg_i, pool_idx[sel].astype(np.int32)))
            kept = sub.loc[sel].reset_index(drop=True)
            derived_kept = derive_fit_jet(kept)
            if not is_mc:
                _assert_derived_blinded(kept, derived_kept, context=f"Pass2 kept derived {m['tag']}")
            ch_k = ch_s[sel]
            rt_k = rt_s[sel]
            flat_local = ch_k.astype(np.int64) * 4 + rt_k.astype(np.int64)
            kept_counts[grp_id] += np.bincount(flat_local, minlength=20).reshape(5, 4)
            kept_w_sum[grp_id] += np.bincount(flat_local, weights=w_base_k * inv_kp_k, minlength=20).reshape(5, 4)

            n_c = len(kept)
            n_kept += n_c
            scalar_parts["met_pt"].append(kept["met_pt"].to_numpy(dtype=np.float32))
            scalar_parts["met_phi"].append(kept["met_phi"].to_numpy(dtype=np.float32))
            scalar_parts["fit_msd"].append(derived_kept["fit_m_sd"])
            scalar_parts["fit_mreg"].append(derived_kept["fit_m_reg_w2p"])
            scalar_parts["fit_vsc"].append(derived_kept["fit_vsc"])
            scalar_parts["ch_id"].append(ch_k.astype(np.int8))
            scalar_parts["had_met"].append(kept["had_met_guarded"].to_numpy(dtype=np.int8))
            scalar_parts["fold"].append(kept["fold"].to_numpy(dtype=np.int8))
            scalar_parts["event"].append(kept["event"].to_numpy(dtype=np.int64))
            scalar_parts["w_base"].append(w_base_k)
            scalar_parts["inv_keep_prob"].append(inv_kp_k)
            scalar_parts["is_mc"].append(np.full(n_c, int(is_mc), dtype=np.int8))
            scalar_parts["is_sig"].append(np.full(n_c, int(grp in ("VVV", "VH")), dtype=np.int8))
            scalar_parts["is_qcd"].append(np.full(n_c, int(grp == "QCD"), dtype=np.int8))
            scalar_parts["proc_id"].append(np.full(n_c, grp_id, dtype=np.int8))
            scalar_parts["gen_decay_class"].append(kept["gen_decay_class"].to_numpy(dtype=np.int8))
            scalar_parts["gen_mult_bucket"].append(kept["gen_mult_bucket"].to_numpy(dtype=np.int8))

        if task_kept_rgs:
            kept_rg_map[m_idx] = task_kept_rgs
        if (m_idx + 1) % 40 == 0 or (m_idx + 1) == len(metas):
            print(f"[Pass 2a] selected {m_idx + 1}/{len(metas)} tasks (kept={n_kept})", flush=True)

    if n_kept == 0:
        raise RuntimeError("No events survived pool selection")

    scalars = {k: np.concatenate(v, axis=0) for k, v in scalar_parts.items()}
    del scalar_parts
    gc.collect()

    # Exact Horvitz-Thompson per-row inverse probability weights: E[sum(w_kept)] == sum(w_full_100pct)
    inv_keep_prob = scalars["inv_keep_prob"]
    if np.any(~np.isfinite(inv_keep_prob)) or np.any(inv_keep_prob < 1.0):
        raise RuntimeError("Invalid inv_keep_prob (< 1.0 or non-finite) on kept event")
    w_rescaled = scalars["w_base"] * inv_keep_prob
    scalars["w"] = w_rescaled.astype(np.float64)

    # Also store Data weight scaled to 255.8 fb^-1 in w_255 (NaN if Data lumi unavailable)
    w_255 = w_rescaled.copy()
    if data_scale_255 is not None:
        w_255[scalars["is_mc"] == 0] *= data_scale_255
    else:
        w_255[scalars["is_mc"] == 0] = np.nan
    scalars["w_255"] = w_255.astype(np.float64)

    # Final blinding verification on concatenated output arrays before writing disk
    final_df_chk = pd.DataFrame(
        {
            "is_mc": scalars["is_mc"],
            "fit_vsc": scalars["fit_vsc"],
            "fit_m_sd": scalars["fit_msd"],
            "fit_m_reg_w2p": scalars["fit_mreg"],
        }
    )
    assert_data_blinded(final_df_chk, context="final_npz")
    del final_df_chk

    kept_w_by_grp = {
        GROUPS[g]: round(float(np.sum(scalars["w"][scalars["proc_id"] == g])), 2)
        for g in range(len(GROUPS))
    }

    npz_path = out_dir / "ml_dataset_v26.npz"
    tab_cols = _tab_feature_cols()
    epart_cols = _epart_feature_cols()
    feat_names_ref: list[str] | None = None

    with zipfile.ZipFile(npz_path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for k, arr in scalars.items():
            _write_npy_to_zip(zf, k, arr)
        del scalars, inv_keep_prob, w_rescaled, w_255
        gc.collect()

        _write_npy_to_zip(zf, "full_w_sum", full_w_sum)
        _write_npy_to_zip(zf, "raw_counts", raw_counts)
        _write_npy_to_zip(zf, "kept_counts", kept_counts)
        _write_npy_to_zip(zf, "keep_prob", keep_prob)
        _write_npy_to_zip(zf, "pps_tau", pps_tau)
        _write_npy_to_zip(zf, "sampling_scheme", sampling_scheme)
        _write_npy_to_zip(zf, "fit_outside_top4_counts", fit_outside_top4_counts)
        _write_npy_to_zip(zf, "region_migration_ch0to4", region_migration_ch0to4)

        # Pass 2b: stream X_tab directly into ZIP64 .npy entry
        pos_tab = 0
        with zf.open("X_tab.npy", mode="w", force_zip64=True) as fid_tab:
            hdr_tab = {
                "descr": npy_fmt.dtype_to_descr(np.dtype(np.float32)),
                "fortran_order": False,
                "shape": (n_kept, N_TABULAR_FEATURES),
            }
            npy_fmt.write_array_header_1_0(fid_tab, hdr_tab)
            for m_idx, m in enumerate(metas):
                rgs = kept_rg_map.get(m_idx)
                if not rgs:
                    continue
                pf = pq.ParquetFile(m["paths_by_key"]["nominal"])
                for rg_i, kept_idx in rgs:
                    tbl = pf.read_row_group(rg_i, columns=tab_cols)
                    kept_df = tbl.take(pa.array(kept_idx, type=pa.int32())).to_pandas()
                    X_tab, fnames = build_tabular_features(kept_df)
                    if feat_names_ref is None:
                        feat_names_ref = fnames
                    fid_tab.write(np.ascontiguousarray(X_tab, dtype=np.float32).tobytes())
                    pos_tab += len(kept_df)
        assert pos_tab == n_kept, f"Pass 2b row mismatch: {pos_tab} != {n_kept}"
        _write_npy_to_zip(zf, "feature_names", np.array(feat_names_ref or []))
        print(f"[Pass 2b] streamed X_tab ({n_kept}, {N_TABULAR_FEATURES})", flush=True)
        gc.collect()

        # Pass 2c: stream tok8 directly into ZIP64 .npy entry & preallocate remaining Event-ParT arrays
        m8_arr = np.empty((n_kept, 4), dtype=np.float32)
        is_fit8_arr = np.empty((n_kept, 4), dtype=np.float32)
        tok4_arr = np.empty((n_kept, 10, 9), dtype=np.float32)
        m4_arr = np.empty((n_kept, 10), dtype=np.float32)
        ctx_arr = np.empty((n_kept, 12), dtype=np.float32)

        pos_ep = 0
        with zf.open("tok8.npy", mode="w", force_zip64=True) as fid_tok8:
            hdr_tok8 = {
                "descr": npy_fmt.dtype_to_descr(np.dtype(np.float32)),
                "fortran_order": False,
                "shape": (n_kept, 4, TOK8_DIM),
            }
            npy_fmt.write_array_header_1_0(fid_tok8, hdr_tok8)
            for m_idx, m in enumerate(metas):
                rgs = kept_rg_map.get(m_idx)
                if not rgs:
                    continue
                pf = pq.ParquetFile(m["paths_by_key"]["nominal"])
                for rg_i, kept_idx in rgs:
                    tbl = pf.read_row_group(rg_i, columns=epart_cols)
                    kept_df = tbl.take(pa.array(kept_idx, type=pa.int32())).to_pandas()
                    toks = build_event_part_tensors(kept_df)
                    m8_filt, _ = apply_score_filter_masks(toks["tok8"], toks["m8"], toks["tok4"], toks["m4"])
                    if np.any(toks["is_fit8"] > m8_filt):
                        raise AssertionError(f"Q3 violation in {m['tag']}: is_fit8 > m8_filt")
                    n_c = len(kept_df)
                    fid_tok8.write(np.ascontiguousarray(toks["tok8"], dtype=np.float32).tobytes())
                    m8_arr[pos_ep : pos_ep + n_c] = toks["m8"]
                    is_fit8_arr[pos_ep : pos_ep + n_c] = toks["is_fit8"]
                    tok4_arr[pos_ep : pos_ep + n_c] = toks["tok4"]
                    m4_arr[pos_ep : pos_ep + n_c] = toks["m4"]
                    ctx_arr[pos_ep : pos_ep + n_c] = toks["ctx"]
                    pos_ep += n_c
        assert pos_ep == n_kept, f"Pass 2c row mismatch: {pos_ep} != {n_kept}"
        _write_npy_to_zip(zf, "m8", m8_arr)
        _write_npy_to_zip(zf, "is_fit8", is_fit8_arr)
        _write_npy_to_zip(zf, "tok4", tok4_arr)
        _write_npy_to_zip(zf, "m4", m4_arr)
        _write_npy_to_zip(zf, "ctx", ctx_arr)
        del m8_arr, is_fit8_arr, tok4_arr, m4_arr, ctx_arr
        gc.collect()
        print(f"[Pass 2c] streamed tok8 ({n_kept}, 4, {TOK8_DIM}) and wrote Event-ParT arrays", flush=True)

    outside_summary: dict[str, dict] = {}
    migration_summary: dict[str, dict] = {}
    mass_change_summary: dict[str, dict] = {}
    for g, gname in enumerate(GROUPS):
        n_out_ch04 = int(fit_outside_top4_counts[g].sum())
        n_out_ch5 = int(fit_outside_top4_ch5_counts[g].sum())
        n_mig_tot = int(region_migration_ch0to4[g].sum())
        if n_out_ch04 > 0 or n_out_ch5 > 0:
            by_ch_out = {}
            for c in range(5):
                if fit_outside_top4_counts[g, c].sum() > 0:
                    by_ch_out[CHANNELS_UNI[c]] = {
                        REG_TYPES[r]: int(fit_outside_top4_counts[g, c, r])
                        for r in range(4)
                        if fit_outside_top4_counts[g, c, r] > 0
                    }
            outside_summary[gname] = {
                "total_ch0to4": n_out_ch04,
                "total_ch5": n_out_ch5,
                "by_channel_and_skim_region": by_ch_out,
                "ch5_by_skim_region": {
                    REG_TYPES[r]: int(fit_outside_top4_ch5_counts[g, r])
                    for r in range(4)
                    if fit_outside_top4_ch5_counts[g, r] > 0
                },
            }
        if n_mig_tot > 0:
            mat_g = region_migration_ch0to4[g].sum(axis=0)
            nz_pairs_g = {
                f"{REG_TYPES[rs]}->{REG_TYPES[rd]}": int(mat_g[rs, rd])
                for rs in range(4)
                for rd in range(4)
                if mat_g[rs, rd] > 0
            }
            by_ch_mig = {}
            for c in range(5):
                mat_c = region_migration_ch0to4[g, c]
                if mat_c.sum() > 0:
                    by_ch_mig[CHANNELS_UNI[c]] = {
                        f"{REG_TYPES[rs]}->{REG_TYPES[rd]}": int(mat_c[rs, rd])
                        for rs in range(4)
                        for rd in range(4)
                        if mat_c[rs, rd] > 0
                    }
            migration_summary[gname] = {
                "total_in_top4_ch0to4": n_mig_tot,
                "transitions": nz_pairs_g,
                "by_channel": by_ch_mig,
            }
            mass_change_summary[gname] = {
                "total_in_top4_ch0to4": n_mig_tot,
                "slot_changed": int(slot_changed_ch0to4[g].sum()),
                "fit_m_sd_changed": int(mass_changed_ch0to4[g, :, 0].sum()),
                "fit_m_reg_w2p_changed": int(mass_changed_ch0to4[g, :, 1].sum()),
                "any_mass_changed": int(mass_changed_ch0to4[g, :, 2].sum()),
                "pool_window_skim_only_left": int(pool_gain_loss_ch0to4[g, :, 2].sum()),
                "pool_window_derived_only_gained": int(pool_gain_loss_ch0to4[g, :, 3].sum()),
                "by_channel": {
                    CHANNELS_UNI[c]: {
                        "total": int(region_migration_ch0to4[g, c].sum()),
                        "slot_changed": int(slot_changed_ch0to4[g, c]),
                        "fit_m_sd_changed": int(mass_changed_ch0to4[g, c, 0]),
                        "fit_m_reg_w2p_changed": int(mass_changed_ch0to4[g, c, 1]),
                        "any_mass_changed": int(mass_changed_ch0to4[g, c, 2]),
                        "pool_window_skim_only_left": int(pool_gain_loss_ch0to4[g, c, 2]),
                        "pool_window_derived_only_gained": int(pool_gain_loss_ch0to4[g, c, 3]),
                    }
                    for c in range(5)
                    if region_migration_ch0to4[g, c].sum() > 0
                },
            }

    strata_sampling_summary = []
    for g, gname in enumerate(GROUPS):
        scheme_g = str(sampling_scheme[g])
        for c in range(5):
            for r in range(4):
                rc = int(raw_counts[g, c, r])
                cap = int(_stratum_cap(g, c, r))
                mkp = float(keep_prob[g, c, r])
                exp_kept = min(float(rc), float(cap)) if rc > 0 else 0.0
                strata_sampling_summary.append(
                    {
                        "group": gname,
                        "channel": CHANNELS_UNI[c],
                        "region": REG_TYPES[r],
                        "scheme": scheme_g,
                        "raw_count": rc,
                        "cap": cap,
                        "mean_keep_prob": mkp,
                        "pps_tau": float(pps_tau[g, c, r]),
                        "n_certainty_rows": int(pps_n_certainty[g, c, r]),
                        "expected_kept_rows": exp_kept,
                        "realized_kept_rows": int(kept_counts[g, c, r]),
                        "full_w_sum": float(full_w_sum[g, c, r]),
                        "kept_w_sum": float(kept_w_sum[g, c, r]),
                    }
                )

    peak_rss_mb = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
    summary = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "pass1_peak_rss_mb": pass1_peak_rss_mb,
        "peak_rss_mb": peak_rss_mb,
        "n_rows_ml_dataset": int(n_kept),
        "data_lumi_fb": data_lumi_fb,
        "data_scale_255": data_scale_255,
        "pool_mass_window_gev": [POOL_MASS_MIN_GEV, POOL_MASS_MAX_GEV],
        "groups": list(GROUPS),
        "channels": CHANNELS_UNI,
        "reg_types": list(REG_TYPES),
        "sampling_scheme_by_group": {GROUPS[g]: str(sampling_scheme[g]) for g in range(len(GROUPS))},
        "keep_prob_note": (
            "keep_prob (7,5,4) stores min(1, cap_s / raw_s): exact inclusion probability for uniform groups "
            "(VVV, VH, Data) and exact mean inclusion probability (cap_s / raw_s) for PPS groups (Top, VV, VJets, QCD)."
        ),
        "full_raw_counts_by_group": {GROUPS[g]: int(raw_counts[g].sum()) for g in range(len(GROUPS))},
        "full_weighted_yield_by_group": {GROUPS[g]: round(float(full_w_sum[g].sum()), 2) for g in range(len(GROUPS))},
        "kept_weighted_yield_by_group": kept_w_by_grp,
        "kept_rows_by_group": {GROUPS[g]: int(kept_counts[g].sum()) for g in range(len(GROUPS))},
        "n_tabular_features": len(feat_names_ref or []),
        "tok8_dim": int(TOK8_DIM),
        "fit_outside_top4_summary": outside_summary,
        "region_migration_summary": migration_summary,
        "fit_mass_changed_summary": mass_change_summary,
        "strata_sampling_summary": strata_sampling_summary,
        "npz_path": str(npz_path),
    }
    (out_dir / "ml_dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prod-out", type=Path, default=DATA_DIR / "prod_out")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "arrays")
    ap.add_argument("--batch-size", type=int, default=200000)
    ap.add_argument("--sample-norm", type=Path, default=None)
    ap.add_argument("--lumi-json", type=Path, default=None)
    ap.add_argument("--allow-meta-norm", action="store_true")
    ap.add_argument("--data-lumi-fb", type=float, default=None)
    args = ap.parse_args()

    summary = build_arrays(
        args.prod_out,
        args.out_dir,
        batch_size=args.batch_size,
        sample_norm_path=args.sample_norm,
        lumi_json_path=args.lumi_json,
        allow_meta_norm=args.allow_meta_norm,
        data_lumi_fb_override=args.data_lumi_fb,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
