"""Reusable v26 Hadronic Paradigm A vs B Re-Skim runner (v2).

Reuses official ScoutingVVVAnalysis EventSelection (lepton-subtracted JEC, JER,
JMS/JMR, Type-1 MET, JetVetoMap), official SampleWeights + metadata JSONs
(pileup nom/up/down and LHEScale/LHEPdf/PS theory members), Golden LumiMask,
Lepton-First prompt veto (n_id == 0), and 4-case AK8/AK4 score arbitration.

Changes relative to skim/run_v26_skim.py (v1):
  1. Fit jet and multi-boson masses (m_vv_top2, m_vvv_cand) from ak8_cand:
     selects ak8_cand[1] when n_ak8_cand >= 2, ak8_cand[0] when n_ak8_cand == 1,
     and no fit jet (-1 / NaN) when n_ak8_cand == 0; stores fit_ak8_slot as the
     index in the VvsQCD-sorted full ak8 list (int8, -1 when none).
  2. Strict item access for every NanoAOD field on coffea/awkward objects
     (e.g. ak8["tau2"], ak8["msoftdrop"], ak4_all[f"scoutUParT_{p}"],
     events["run"], ev_k["genWeight"], gp["pdgId"]), eliminating getattr and
     fixing the coffea LorentzVector.tau2 property collision. Only four-vector
     components (.pt, .eta, .phi, .mass) and vector methods (.delta_r, +) use
     attribute access.
  3. Raw NanoAOD index provenance columns ak8_{0..3}_raw_idx (int16) and
     ak4_{0..9}_raw_idx (int16), attached before truncation, filtering,
     lepton subtraction, and sorting (-1 for padded slots).
  4. Per-file retry on transient XRootD/IO errors: up to 3 outer retry rounds
     (4 rounds cycling redirectors) with short backoff, isolating each try
     in its own temporary directory, failing loudly if a file still fails or
     if a non-IO bug occurs, and recording per-file redirector try count
     (`attempts`: 1-indexed total redirector tries across rounds) and
     successful `redirector` in meta JSON `files_provenance`.
  5. MC files require valid Runs/genEventSumw (missing/empty/non-finite raises
     non-retryable MissingGenEventSumwError).
  6. Explicit --data-blind mode for Data tasks (m_sd, m_reg_w2p, union; no
     default), supporting single-pass multi-product output (e.g.
     --data-blind m_sd,m_reg_w2p with comma-separated --out-dir) and storing
     blinded_variable in both Arrow parquet metadata and task meta JSON.
  7. Explicit --data-row-filter mode for Data tasks (none or stage34_pool; no
     default for Data, disallowed for MC), keeping all 296 columns and
     recording data_row_filter + data_row_filter_definition in both Arrow
     parquet metadata and task meta JSON.

Never calls rm/rmtree/unlink.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import traceback

import awkward as ak
from coffea.lumi_tools import LumiMask
from coffea.nanoevents import NanoEventsFactory
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import uproot

SKIM_DIR = Path(__file__).resolve().parent
if str(SKIM_DIR) not in sys.path:
    sys.path.insert(0, str(SKIM_DIR))

from data_products_v2 import (  # noqa: E402
    DATA_ROW_FILTER_DEFINITIONS,
    assert_data_product_blinded,
    blind_mask_for_mode,
    data_row_filter_mask,
    read_blinded_variable,
    read_data_row_filter,
    validate_blind_mode,
    validate_data_row_filter,
)
from locations import DATA_V6_DIR, REPO  # noqa: E402
from vvv import config, objects, samples, schema, selection, weights as vvv_weights  # noqa: E402

SKIM_VERSION = "v2"
TARGET_LUMI_FB = 255.8
META_DIR = REPO / "metadata"
DATA_LUMIMASK = DATA_V6_DIR / "lumimask_2024G_UParT_v6_das_golden.json"
MC_REDIRECTORS = (
    "root://eos.cms.rcac.purdue.edu/",
    "root://cmsxrootd.fnal.gov/",
    "root://cms-xrd-global.cern.ch/",
)
DATA_REDIRECTORS = (
    "root://cmsxrootd.fnal.gov/",
    "root://cms-xrd-global.cern.ch/",
)

PAR_T_PROBS = (
    "QCD", "Xbb", "Xbc", "Xbs", "Xcc", "Xcs", "Xgg",
    "Xqq", "Xss", "Xtauhtaue", "Xtauhtauh", "Xtauhtaum", "Xud",
)
SUBSTRUCT = ("n2b1", "n3b1", "tau1", "tau2", "tau3", "tau4")
UPART_AK4_PROBS = ("probb", "probbb", "probleptonicB", "probc", "probg", "probuds")

JET_VARS = (
    "jes_up",
    "jes_down",
    "jer_up",
    "jer_down",
    "jms_up",
    "jms_down",
    "jmr_up",
    "jmr_down",
)

_RETRYABLE_MSG_PATTERNS = (
    "i/o operation on closed file",
    "xrootd",
    "timed out",
    "timeout",
    "connection reset",
    "connection refused",
    "connection aborted",
    "broken pipe",
    "operation expired",
    "socket",
    "network",
    "unable to open",
    "could not open",
    "stream closed",
    "server responded",
    "read failed",
    "remotefs",
    "no servers are available",
    "file read",
)

_NON_RETRYABLE_TYPES = (
    KeyError,
    AttributeError,
    TypeError,
    IndexError,
    AssertionError,
    NameError,
    SyntaxError,
    ZeroDivisionError,
    ImportError,
    FileExistsError,
    MemoryError,
    NotImplementedError,
)

_WORKER_CTX: dict = {}

try:
    _KEY_IN_FILE_ERROR = uproot.exceptions.KeyInFileError
except AttributeError:
    _KEY_IN_FILE_ERROR = None


class MissingGenEventSumwError(RuntimeError):
    """Raised when an MC input file lacks a valid Runs/genEventSumw branch."""


def _is_retryable_io_error(exc: BaseException) -> bool:
    """Classify transient XRootD/IO errors as retryable; never retry our own code bugs."""
    if isinstance(exc, MissingGenEventSumwError):
        return False
    if _KEY_IN_FILE_ERROR is not None and isinstance(exc, _KEY_IN_FILE_ERROR):
        return False

    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    this_file = str(Path(__file__).resolve())

    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))

        if isinstance(cur, MissingGenEventSumwError):
            return False
        if _KEY_IN_FILE_ERROR is not None and isinstance(cur, _KEY_IN_FILE_ERROR):
            return False
        if isinstance(cur, _NON_RETRYABLE_TYPES):
            return False

        tb = cur.__traceback__
        if tb is not None:
            frames = traceback.extract_tb(tb)
            if frames:
                last_frame = frames[-1]
                if str(Path(last_frame.filename).resolve()) == this_file and last_frame.name != "_open_single_url":
                    return False

        if isinstance(cur, (OSError, EOFError, TimeoutError)):
            return True

        exc_mod = type(cur).__module__.lower()
        exc_name = type(cur).__name__.lower()
        if any(tok in exc_mod for tok in ("xrootd", "fsspec")) or any(
            tok in exc_name for tok in ("xrootd", "timeout", "connection")
        ):
            return True

        msg = str(cur).lower()
        if any(pat in msg for pat in _RETRYABLE_MSG_PATTERNS):
            return True

        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)

    return False


def _init_worker(sample: str, is_mc: bool) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cfg = config.DEFAULT
    ev_sel = selection.EventSelection(cfg)
    cat_map = samples.load_samples()
    sample_obj = cat_map[sample] if is_mc else None
    sw = None
    if is_mc:
        sample_meta = json.loads((META_DIR / f"{sample}.json").read_text())
        sw = vvv_weights.SampleWeights(sample_obj, sample_meta)
    lumi_mask = LumiMask(str(DATA_LUMIMASK)) if not is_mc else None
    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "cfg": cfg,
            "ev_sel": ev_sel,
            "sample_obj": sample_obj,
            "sw": sw,
            "lumi_mask": lumi_mask,
            "is_mc": is_mc,
            "sample": sample,
        }
    )


def _wrap_dphi(dphi: np.ndarray) -> np.ndarray:
    return np.abs((dphi + np.pi) % (2.0 * np.pi) - np.pi)


def _pad_np(arr: ak.Array, k: int, fill: float) -> np.ndarray:
    if len(arr) == 0:
        return np.full((0, k), fill, dtype=np.float32)
    padded = ak.fill_none(ak.pad_none(arr, k, axis=1, clip=True), fill)
    return ak.to_numpy(padded).astype(np.float32)


def _pad_int(arr: ak.Array, k: int, fill: int, dtype) -> np.ndarray:
    if len(arr) == 0:
        return np.full((0, k), fill, dtype=dtype)
    padded = ak.fill_none(ak.pad_none(arr, k, axis=1, clip=True), fill)
    return ak.to_numpy(padded).astype(dtype)


def _compute_vvsqcd(ak8) -> ak.Array:
    num = (
        ak8["scoutGlobalParT_prob_Xud"]
        + ak8["scoutGlobalParT_prob_Xcs"]
        + ak8["scoutGlobalParT_prob_Xqq"]
        + ak8["scoutGlobalParT_prob_Xbb"]
        + ak8["scoutGlobalParT_prob_Xcc"]
        + ak8["scoutGlobalParT_prob_Xss"]
    )
    den = num + ak8["scoutGlobalParT_prob_QCD"]
    return ak.where(den > 0, num / ak.where(den > 0, den, 1.0), 0.0)


def _best_mjj_near_84(jets) -> np.ndarray:
    n_ev = len(jets)
    if n_ev == 0:
        return np.empty(0, dtype=np.float32)
    j = jets[:, :8]
    pairs = ak.combinations(j, 2, fields=["j1", "j2"])
    mjj = (pairs["j1"] + pairs["j2"]).mass
    idx = ak.argmin(abs(mjj - 84.0), axis=1, keepdims=True)
    best = ak.fill_none(ak.firsts(mjj[idx]), np.nan)
    return ak.to_numpy(best).astype(np.float32)


def _pair_mass_np(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2) -> np.ndarray:
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    pz = pt1 * np.sinh(eta1) + pt2 * np.sinh(eta2)
    e1 = np.sqrt(np.maximum((pt1 * np.cosh(eta1)) ** 2 + m1 ** 2, 0.0))
    e2 = np.sqrt(np.maximum((pt2 * np.cosh(eta2)) ** 2 + m2 ** 2, 0.0))
    e = e1 + e2
    m2_tot = e * e - (px * px + py * py + pz * pz)
    return np.sqrt(np.maximum(m2_tot, 0.0)).astype(np.float32)


def _gen_classification(ev_ak, is_mc: bool, pclass: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (gen_decay_class 0..8, gen_mult_bucket 0..7) matching run_gen_channel_study.py."""
    n = len(ev_ak)
    if (not is_mc) or (pclass not in ("VVV", "VH")) or n == 0:
        return np.full(n, -1, dtype=np.int8), np.full(n, -1, dtype=np.int8)

    gp = ev_ak["GenPart"]
    pid = gp["pdgId"]
    apid = abs(pid)
    sf = gp["statusFlags"]
    mom = gp["genPartIdxMother"]
    idx_m = ak.where(mom >= 0, mom, 0)
    m_apid = abs(pid[idx_m])

    is_hp = (sf & (1 << 7)) != 0
    from_boson = is_hp & ((m_apid == 23) | (m_apid == 24) | (m_apid == 25))
    n_emu = ak.to_numpy(ak.sum(from_boson & ((apid == 11) | (apid == 13)), axis=1)).astype(np.int16)
    n_tau = ak.to_numpy(ak.sum(from_boson & (apid == 15), axis=1)).astype(np.int16)
    n_nu_z = ak.to_numpy(
        ak.sum(is_hp & (m_apid == 23) & ((apid == 12) | (apid == 14) | (apid == 16)), axis=1)
    ).astype(np.int16)
    has_znunu = n_nu_z >= 2

    mult_b = np.full(n, 7, dtype=np.int8)
    mult_b[(n_emu == 0) & (n_tau == 0) & (~has_znunu)] = 0
    mult_b[(n_emu == 0) & (n_tau == 0) & has_znunu] = 1
    mult_b[(n_emu == 1) & (n_tau == 0)] = 2
    mult_b[(n_emu == 0) & (n_tau == 1)] = 3
    mult_b[(n_emu == 2) & (n_tau == 0)] = 4
    mult_b[(n_emu == 1) & (n_tau == 1)] = 5
    mult_b[(n_emu == 0) & (n_tau == 2)] = 6

    gen_row = np.full(n, 8, dtype=np.int8)
    gen_row[mult_b == 1] = 5
    gen_row[mult_b == 2] = 6
    gen_row[mult_b == 3] = 7

    all_had_idx = np.flatnonzero(mult_b == 0)
    if len(all_had_idx) > 0:
        gp_ah = gp[all_had_idx]
        pid_ah = gp_ah["pdgId"]
        sf_ah = gp_ah["statusFlags"]
        mom_ah = gp_ah["genPartIdxMother"]
        idx_m_ah = ak.where(mom_ah >= 0, mom_ah, 0)
        m_apid_ah = abs(pid_ah[idx_m_ah])
        is_q = (
            ((sf_ah & (1 << 7)) != 0)
            & ((m_apid_ah == 23) | (m_apid_ah == 24))
            & (abs(pid_ah) >= 1)
            & (abs(pid_ah) <= 5)
        )

        q_mom = ak.to_numpy(ak.fill_none(ak.pad_none(mom_ah[is_q], 10, clip=True), -1)).astype(np.int64)
        q_pt = ak.to_numpy(ak.fill_none(ak.pad_none(gp_ah.pt[is_q], 10, clip=True), 0.0)).astype(np.float64)
        q_eta = ak.to_numpy(ak.fill_none(ak.pad_none(gp_ah.eta[is_q], 10, clip=True), 99.0)).astype(np.float64)
        q_phi = ak.to_numpy(ak.fill_none(ak.pad_none(gp_ah.phi[is_q], 10, clip=True), 0.0)).astype(np.float64)

        for loc_i, orig_i in enumerate(all_had_idx):
            moms = q_mom[loc_i]
            n_mg = 0
            n_rs = 0
            for mv in np.unique(moms[moms >= 0]):
                pos = np.flatnonzero(moms == mv)
                if len(pos) < 2:
                    continue
                p1, p2 = pos[0], pos[1]
                drqq = np.hypot(
                    q_eta[loc_i, p1] - q_eta[loc_i, p2],
                    (q_phi[loc_i, p1] - q_phi[loc_i, p2] + np.pi) % (2.0 * np.pi) - np.pi,
                )
                px = q_pt[loc_i, p1] * np.cos(q_phi[loc_i, p1]) + q_pt[loc_i, p2] * np.cos(q_phi[loc_i, p2])
                py = q_pt[loc_i, p1] * np.sin(q_phi[loc_i, p1]) + q_pt[loc_i, p2] * np.sin(q_phi[loc_i, p2])
                vpt = np.hypot(px, py)
                veta = 0.5 * (q_eta[loc_i, p1] + q_eta[loc_i, p2])
                if vpt > 175.0 and abs(veta) < 2.5 and drqq < 0.8:
                    n_mg += 1
                elif (
                    q_pt[loc_i, p1] > 20.0
                    and q_pt[loc_i, p2] > 20.0
                    and abs(q_eta[loc_i, p1]) < 2.5
                    and abs(q_eta[loc_i, p2]) < 2.5
                ):
                    n_rs += 1
            if n_mg >= 3:
                gen_row[orig_i] = 0
            elif n_mg == 2 and n_rs >= 1:
                gen_row[orig_i] = 1
            elif n_mg == 2 and n_rs == 0:
                gen_row[orig_i] = 2
            elif n_mg == 1 and n_rs >= 1:
                gen_row[orig_i] = 3
            else:
                gen_row[orig_i] = 4

    return gen_row, mult_b


def _open_single_url(url: str, is_mc: bool, timeout: int = 90, max_events: int | None = None):
    file_sumw = 0.0
    if is_mc:
        with uproot.open(url, timeout=timeout) as rf:
            if "Runs" not in rf:
                raise MissingGenEventSumwError(f"Missing 'Runs' tree in MC file {url}")
            runs_tree = rf["Runs"]
            if "genEventSumw" not in runs_tree:
                raise MissingGenEventSumwError(f"Missing 'Runs/genEventSumw' branch in MC file {url}")
            sumw_arr = runs_tree["genEventSumw"].array(library="np")
            if len(sumw_arr) == 0 or not np.all(np.isfinite(sumw_arr)):
                raise MissingGenEventSumwError(f"Empty or non-finite 'Runs/genEventSumw' in MC file {url}")
            file_sumw = float(np.sum(sumw_arr))
    events = NanoEventsFactory.from_root(
        {url: "Events"},
        schemaclass=schema.VVVScoutingSchema,
        entry_stop=max_events,
        uproot_options={"timeout": timeout},
    ).events()
    return events, file_sumw


def _extract_config_df(
    ev_k,
    obj: dict,
    idx_keep: np.ndarray,
    n_lep_veto_legacy: np.ndarray,
    *,
    is_mc: bool,
    sample: str,
    pclass: str,
    is_nominal: bool,
    gen_decay_class: np.ndarray | None = None,
    gen_mult_bucket: np.ndarray | None = None,
    pu_nom: np.ndarray | None = None,
    pu_r_up: np.ndarray | None = None,
    pu_r_dn: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build unblinded flat DataFrame for events passing idx_keep in one jet configuration."""
    n_ev = len(idx_keep)
    ak8_orig = obj["ak8"][idx_keep]
    ak4_clean = obj["ak4"][idx_keep]
    ak4_all = obj["ak4_all"][idx_keep]
    met_pt = ak.to_numpy(obj["met_pt"][idx_keep]).astype(np.float32)
    met_phi = ak.to_numpy(obj["met_phi"][idx_keep]).astype(np.float32)

    # Sort AK8 descending by VvsQCD
    vsc = _compute_vvsqcd(ak8_orig)
    order8 = ak.argsort(vsc, axis=1, ascending=False, stable=True)
    ak8 = ak8_orig[order8]
    vsc_s = vsc[order8]
    ak8_slot_idx = ak.local_index(ak8.pt, axis=1)

    # AK4 UParT scores on ak4_all (pT-sorted descending)
    pb4 = ak4_all["scoutUParT_probb"] + ak4_all["scoutUParT_probbb"] + ak4_all["scoutUParT_probleptonicB"]
    pq4 = ak4_all["scoutUParT_probuds"] + ak4_all["scoutUParT_probc"]
    den_qg4 = pq4 + ak4_all["scoutUParT_probg"]
    qg4 = ak.where(den_qg4 > 0, pq4 / ak.where(den_qg4 > 0, den_qg4, 1.0), 0.0)
    ptot4 = pb4 + den_qg4
    bv4 = ak.where(ptot4 > 0, pb4 / ak.where(ptot4 > 0, ptot4, 1.0), 1.0)
    pass_ak4 = (qg4 >= 0.50) & (bv4 < 0.50)

    ak4_good_q = ak4_all[pass_ak4]
    pairs_84_pass = ak.cartesian([ak8, ak4_good_q], axis=1, nested=True)
    n_near_q4 = ak.sum(pairs_84_pass["0"].delta_r(pairs_84_pass["1"]) < 0.8, axis=2)

    # 4-case AK8/AK4 score arbitration
    switch_to_ak4 = (vsc_s < 0.10) & (n_near_q4 >= 2)
    ak8_cand = ak8[~switch_to_ak4]
    ak8_cand_slot_idx = ak8_slot_idx[~switch_to_ak4]
    vsc_cand = vsc_s[~switch_to_ak4]
    is_avail_ak4 = objects.min_delta_r(ak4_all, ak8_cand) > 0.8
    ak4_avail = ak4_all[is_avail_ak4]

    n_ak8 = ak.to_numpy(ak.num(ak8)).astype(np.int16)
    n_ak4_all = ak.to_numpy(ak.num(ak4_all)).astype(np.int16)
    n_ak4_clean = ak.to_numpy(ak.num(ak4_clean)).astype(np.int16)
    n_ak8_cand = ak.to_numpy(ak.num(ak8_cand)).astype(np.int16)
    n_ak4_avail = ak.to_numpy(ak.num(ak4_avail)).astype(np.int16)
    n_ak8_pass = ak.to_numpy(ak.sum(vsc_s >= 0.10, axis=1)).astype(np.int16)
    n_ak4_avail_pass = ak.to_numpy(ak.sum(pass_ak4 & is_avail_ak4, axis=1)).astype(np.int16)

    cols: dict[str, np.ndarray] = {}
    ev_num = ak.to_numpy(ev_k["event"]).astype(np.int64)
    cols["event"] = ev_num
    cols["fold"] = (ev_num.astype(np.uint64) % np.uint64(5)).astype(np.int8)
    if is_nominal:
        cols["run"] = ak.to_numpy(ev_k["run"]).astype(np.int32)
        cols["luminosityBlock"] = ak.to_numpy(ev_k["luminosityBlock"]).astype(np.int32)
        gw_raw = ak.to_numpy(ev_k["genWeight"]).astype(np.float64) if is_mc else np.ones(n_ev, dtype=np.float64)
        cols["gen_weight_raw"] = gw_raw
        cols["pu_weight_nom"] = pu_nom.astype(np.float32) if is_mc else np.ones(n_ev, dtype=np.float32)
        cols["pu_ratio_up"] = pu_r_up.astype(np.float32) if is_mc else np.ones(n_ev, dtype=np.float32)
        cols["pu_ratio_down"] = pu_r_dn.astype(np.float32) if is_mc else np.ones(n_ev, dtype=np.float32)
        cols["gen_weight_pu"] = (gw_raw * pu_nom).astype(np.float64) if is_mc else np.ones(n_ev, dtype=np.float64)
        cols["gen_decay_class"] = gen_decay_class
        cols["gen_mult_bucket"] = gen_mult_bucket
        cols["n_lep_veto_legacy"] = n_lep_veto_legacy.astype(np.int16)
        cols["is_mc"] = np.full(n_ev, int(is_mc), dtype=np.int8)
    else:
        gw_raw = ak.to_numpy(ev_k["genWeight"]).astype(np.float64)
        cols["gen_weight_pu"] = (gw_raw * pu_nom).astype(np.float64)

    cols["n_ak8"] = n_ak8
    cols["n_ak4_all"] = n_ak4_all
    cols["n_ak4_clean"] = n_ak4_clean
    cols["n_ak8_cand"] = n_ak8_cand
    cols["n_ak4_avail"] = n_ak4_avail
    cols["n_ak8_pass"] = n_ak8_pass
    cols["n_ak4_avail_pass"] = n_ak4_avail_pass
    cols["met_pt"] = met_pt
    cols["met_phi"] = met_phi

    # Extract top-4 VvsQCD-ordered AK8
    pt8 = _pad_np(ak8.pt, 4, 0.0)
    eta8 = _pad_np(ak8.eta, 4, np.nan)
    phi8 = _pad_np(ak8.phi, 4, np.nan)
    mass8 = _pad_np(ak8.mass, 4, np.nan)
    msd8 = _pad_np(ak8["msoftdrop"], 4, np.nan)
    mreg_gen8 = mass8 * _pad_np(ak8["scoutGlobalParT_massCorrGeneric"], 4, np.nan)
    mreg_w2p8 = mass8 * _pad_np(ak8["scoutGlobalParT_massCorrGenericW2p"], 4, np.nan)
    mreg_x2p8 = mass8 * _pad_np(ak8["scoutGlobalParT_massCorrGenericX2p"], 4, np.nan)
    mreg_res8 = mass8 * _pad_np(ak8["scoutGlobalParT_massCorrResonance"], 4, np.nan)
    vsc8 = _pad_np(vsc_s, 4, -1.0)
    sw8 = _pad_np(switch_to_ak4, 4, 0.0).astype(np.int8)
    raw_idx8 = _pad_int(ak8["raw_idx"], 4, -1, np.int16)

    # Cross-object AK8 <-> AK4 descriptors per AK8 slot
    n_near8 = _pad_np(n_near_q4, 4, 0.0).astype(np.int16)
    min_dr_avail8 = _pad_np(objects.min_delta_r(ak8, ak4_avail), 4, np.nan)

    # Invariant mass of the top-2 pT ak4_all inside dR < 0.8 of each AK8 cone
    pairs_84_all = ak.cartesian([ak8, ak4_all], axis=1, nested=True)
    in_cone = pairs_84_all["0"].delta_r(pairs_84_all["1"]) < 0.8
    near_ak4 = pairs_84_all["1"][in_cone]
    near_ak4_top2 = near_ak4[:, :, :2]
    has_2_near = ak.num(near_ak4_top2, axis=2) >= 2
    j0 = ak.firsts(near_ak4_top2[:, :, 0:1], axis=2)
    j1 = ak.firsts(near_ak4_top2[:, :, 1:2], axis=2)
    near_mjj_ak = ak.where(has_2_near, (j0 + j1).mass, np.nan)
    near_mjj8 = _pad_np(near_mjj_ak, 4, np.nan)

    for k in range(4):
        cols[f"ak8_{k}_pt"] = pt8[:, k]
        cols[f"ak8_{k}_eta"] = eta8[:, k]
        cols[f"ak8_{k}_phi"] = phi8[:, k]
        cols[f"ak8_{k}_mass"] = mass8[:, k]
        cols[f"ak8_{k}_m_sd"] = msd8[:, k]
        cols[f"ak8_{k}_m_reg_gen"] = mreg_gen8[:, k]
        cols[f"ak8_{k}_m_reg_w2p"] = mreg_w2p8[:, k]
        cols[f"ak8_{k}_m_reg_x2p"] = mreg_x2p8[:, k]
        cols[f"ak8_{k}_m_reg_res"] = mreg_res8[:, k]
        cols[f"ak8_{k}_vsc"] = vsc8[:, k]
        cols[f"ak8_{k}_switched"] = sw8[:, k]
        cols[f"ak8_{k}_raw_idx"] = raw_idx8[:, k]
        cols[f"ak8_{k}_n_near_ak4_pass"] = n_near8[:, k]
        cols[f"ak8_{k}_near_ak4_mjj"] = near_mjj8[:, k]
        cols[f"ak8_{k}_min_dr_ak4_avail"] = min_dr_avail8[:, k]

    tau_sum8 = np.zeros((n_ev, 4), dtype=np.float32)
    for p in PAR_T_PROBS:
        arr_p = _pad_np(ak8[f"scoutGlobalParT_prob_{p}"], 4, 0.0)
        for k in range(4):
            cols[f"ak8_{k}_prob_{p}"] = arr_p[:, k]
        if p in ("Xtauhtauh", "Xtauhtaum", "Xtauhtaue"):
            tau_sum8 += np.where(pt8 > 0.0, arr_p, 0.0)
    cols["max_ak8_tau_prob"] = np.max(tau_sum8, axis=1).astype(np.float32)

    for s in SUBSTRUCT:
        arr_s = _pad_np(ak8[s], 4, np.nan)
        for k in range(4):
            cols[f"ak8_{k}_{s}"] = arr_s[:, k]

    # Extract top-10 unstripped ak4_all (pT descending) with all 6 UParT heads + is_avail + raw_idx
    pt4 = _pad_np(ak4_all.pt, 10, 0.0)
    eta4 = _pad_np(ak4_all.eta, 10, np.nan)
    phi4 = _pad_np(ak4_all.phi, 10, np.nan)
    mass4 = _pad_np(ak4_all.mass, 10, np.nan)
    avail4 = _pad_np(is_avail_ak4, 10, 0.0).astype(np.int8)
    raw_idx4 = _pad_int(ak4_all["raw_idx"], 10, -1, np.int16)
    up4 = {p: _pad_np(ak4_all[f"scoutUParT_{p}"], 10, 0.0) for p in UPART_AK4_PROBS}

    for j in range(10):
        cols[f"ak4_{j}_pt"] = pt4[:, j]
        cols[f"ak4_{j}_eta"] = eta4[:, j]
        cols[f"ak4_{j}_phi"] = phi4[:, j]
        cols[f"ak4_{j}_mass"] = mass4[:, j]
        cols[f"ak4_{j}_is_avail"] = avail4[:, j]
        cols[f"ak4_{j}_raw_idx"] = raw_idx4[:, j]
        for p in UPART_AK4_PROBS:
            cols[f"ak4_{j}_{p}"] = up4[p][:, j]

    # Dijet & multi-boson invariant mass observables
    cols["m_jj_all_near84"] = _best_mjj_near_84(ak4_all)
    cols["m_jj_avail_near84"] = _best_mjj_near_84(ak4_avail)

    # Best-jj from ak4_avail closest to 84 GeV (for m_vv / m_vvv)
    j_av = ak4_avail[:, :8]
    p_av = ak.combinations(j_av, 2, fields=["j1", "j2"])
    p4_av = p_av["j1"] + p_av["j2"]
    idx_av = ak.argmin(abs(p4_av.mass - 84.0), axis=1, keepdims=True)
    best_jj = ak.firsts(p4_av[idx_av])
    jj_pt = ak.to_numpy(ak.fill_none(best_jj.pt, 0.0)).astype(np.float32)
    jj_eta = ak.to_numpy(ak.fill_none(best_jj.eta, np.nan)).astype(np.float32)
    jj_phi = ak.to_numpy(ak.fill_none(best_jj.phi, np.nan)).astype(np.float32)
    jj_m = ak.to_numpy(ak.fill_none(best_jj.mass, np.nan)).astype(np.float32)

    # Top-3 ak8_cand observables (for fit jet, m_vv_top2, m_vvv_cand)
    cand_pt = _pad_np(ak8_cand.pt, 3, 0.0)
    cand_eta = _pad_np(ak8_cand.eta, 3, np.nan)
    cand_phi = _pad_np(ak8_cand.phi, 3, np.nan)
    cand_mass = _pad_np(ak8_cand.mass, 3, np.nan)
    cand_msd = _pad_np(ak8_cand["msoftdrop"], 3, np.nan)
    cand_mreg_gen = cand_mass * _pad_np(ak8_cand["scoutGlobalParT_massCorrGeneric"], 3, np.nan)
    cand_mreg_w2p = cand_mass * _pad_np(ak8_cand["scoutGlobalParT_massCorrGenericW2p"], 3, np.nan)
    cand_vsc = _pad_np(vsc_cand, 3, -1.0)
    cand_slot = _pad_int(ak8_cand_slot_idx, 3, -1, np.int8)

    m_vv_2ak8 = _pair_mass_np(
        cand_pt[:, 0], cand_eta[:, 0], cand_phi[:, 0], cand_mass[:, 0],
        cand_pt[:, 1], cand_eta[:, 1], cand_phi[:, 1], cand_mass[:, 1],
    )
    m_vv_1ak8_jj = _pair_mass_np(
        cand_pt[:, 0], cand_eta[:, 0], cand_phi[:, 0], cand_mass[:, 0],
        jj_pt, jj_eta, jj_phi, jj_m,
    )
    m_vv_top2 = np.where(
        n_ak8_cand >= 2,
        m_vv_2ak8,
        np.where((n_ak8_cand == 1) & (n_ak4_avail >= 2), m_vv_1ak8_jj, np.nan),
    ).astype(np.float32)
    cols["m_vv_top2"] = m_vv_top2

    # m_vvv_cand: 3 AK8_cand or (2 AK8_cand + best_jj)
    px3 = (
        cand_pt[:, 0] * np.cos(cand_phi[:, 0])
        + cand_pt[:, 1] * np.cos(cand_phi[:, 1])
        + cand_pt[:, 2] * np.cos(cand_phi[:, 2])
    )
    py3 = (
        cand_pt[:, 0] * np.sin(cand_phi[:, 0])
        + cand_pt[:, 1] * np.sin(cand_phi[:, 1])
        + cand_pt[:, 2] * np.sin(cand_phi[:, 2])
    )
    pz3 = (
        cand_pt[:, 0] * np.sinh(cand_eta[:, 0])
        + cand_pt[:, 1] * np.sinh(cand_eta[:, 1])
        + cand_pt[:, 2] * np.sinh(cand_eta[:, 2])
    )
    e3 = (
        np.sqrt(np.maximum((cand_pt[:, 0] * np.cosh(cand_eta[:, 0])) ** 2 + cand_mass[:, 0] ** 2, 0.0))
        + np.sqrt(np.maximum((cand_pt[:, 1] * np.cosh(cand_eta[:, 1])) ** 2 + cand_mass[:, 1] ** 2, 0.0))
        + np.sqrt(np.maximum((cand_pt[:, 2] * np.cosh(cand_eta[:, 2])) ** 2 + cand_mass[:, 2] ** 2, 0.0))
    )
    m_3ak8 = np.sqrt(np.maximum(e3 * e3 - (px3 * px3 + py3 * py3 + pz3 * pz3), 0.0)).astype(np.float32)

    px2j = cand_pt[:, 0] * np.cos(cand_phi[:, 0]) + cand_pt[:, 1] * np.cos(cand_phi[:, 1]) + jj_pt * np.cos(jj_phi)
    py2j = cand_pt[:, 0] * np.sin(cand_phi[:, 0]) + cand_pt[:, 1] * np.sin(cand_phi[:, 1]) + jj_pt * np.sin(jj_phi)
    pz2j = cand_pt[:, 0] * np.sinh(cand_eta[:, 0]) + cand_pt[:, 1] * np.sinh(cand_eta[:, 1]) + jj_pt * np.sinh(jj_eta)
    e2j = (
        np.sqrt(np.maximum((cand_pt[:, 0] * np.cosh(cand_eta[:, 0])) ** 2 + cand_mass[:, 0] ** 2, 0.0))
        + np.sqrt(np.maximum((cand_pt[:, 1] * np.cosh(cand_eta[:, 1])) ** 2 + cand_mass[:, 1] ** 2, 0.0))
        + np.sqrt(np.maximum((jj_pt * np.cosh(jj_eta)) ** 2 + jj_m ** 2, 0.0))
    )
    m_2ak8_jj = np.sqrt(np.maximum(e2j * e2j - (px2j * px2j + py2j * py2j + pz2j * pz2j), 0.0)).astype(np.float32)
    cols["m_vvv_cand"] = np.where(
        n_ak8_cand >= 3, m_3ak8, np.where((n_ak8_cand == 2) & (n_ak4_avail >= 2), m_2ak8_jj, np.nan)
    ).astype(np.float32)

    ht_ak8 = np.sum(np.where(pt8 > 0.0, pt8, 0.0), axis=1).astype(np.float32)
    ht_ak4 = ak.to_numpy(ak.sum(ak4_all.pt, axis=1)).astype(np.float32)
    cols["ht_ak8"] = ht_ak8
    cols["ht_ak4"] = ht_ak4
    cols["ht_total"] = (ht_ak8 + ht_ak4).astype(np.float32)

    dphi8 = np.where(pt8 > 0.0, _wrap_dphi(phi8 - met_phi[:, None]), 9.9)
    cols["min_dphi_met_ak8"] = np.min(dphi8, axis=1).astype(np.float32)
    dphi4 = np.where(pt4 > 0.0, _wrap_dphi(phi4 - met_phi[:, None]), 9.9)
    cols["min_dphi_met_ak4"] = np.min(dphi4, axis=1).astype(np.float32)

    had_met = (
        (n_ak8_cand >= 1)
        & (n_ak8_cand <= 2)
        & (met_pt >= 150.0)
        & (cols["min_dphi_met_ak4"] >= 0.5)
        & (cols["max_ak8_tau_prob"] < 0.05)
    )
    cols["had_met_guarded"] = had_met.astype(np.int8)

    # conf7_unified priority: 0=3_ak8, 1=had_met_guarded, 2=2_ak8_res, 3=2_ak8_unr, 4=1_ak8_ge2j, 5=other_excl
    ch_id = np.full(n_ev, 5, dtype=np.int8)
    ch_id[(n_ak8_cand == 1) & (n_ak4_avail >= 2)] = 4
    ch_id[(n_ak8_cand == 2) & (n_ak4_avail < 2)] = 3
    ch_id[(n_ak8_cand == 2) & (n_ak4_avail >= 2)] = 2
    ch_id[had_met] = 1
    ch_id[n_ak8_cand >= 3] = 0
    cols["channel_id_uni"] = ch_id

    # Fit-jet axis from ak8_cand: ak8_cand[1] if n_ak8_cand >= 2, ak8_cand[0] if == 1, none (-1) if == 0
    has_fit = n_ak8_cand >= 1
    use1 = n_ak8_cand >= 2
    cols["fit_ak8_slot"] = np.where(use1, cand_slot[:, 1], np.where(has_fit, cand_slot[:, 0], -1)).astype(np.int8)
    cols["fit_pt"] = np.where(use1, cand_pt[:, 1], np.where(has_fit, cand_pt[:, 0], 0.0)).astype(np.float32)
    cols["fit_vsc"] = np.where(use1, cand_vsc[:, 1], np.where(has_fit, cand_vsc[:, 0], -1.0)).astype(np.float32)
    cols["fit_m_sd"] = np.where(use1, cand_msd[:, 1], np.where(has_fit, cand_msd[:, 0], np.nan)).astype(np.float32)
    cols["fit_m_reg_w2p"] = np.where(
        use1, cand_mreg_w2p[:, 1], np.where(has_fit, cand_mreg_w2p[:, 0], np.nan)
    ).astype(np.float32)
    cols["fit_m_reg_gen"] = np.where(
        use1, cand_mreg_gen[:, 1], np.where(has_fit, cand_mreg_gen[:, 0], np.nan)
    ).astype(np.float32)

    return pd.DataFrame(cols)


def _write_parquet_with_meta(
    df: pd.DataFrame,
    path: Path,
    extra_metadata: dict[str, str] | None = None,
) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    if extra_metadata:
        merged_meta = dict(table.schema.metadata or {})
        for mk, mv in extra_metadata.items():
            merged_meta[mk.encode("utf-8")] = mv.encode("utf-8")
        table = table.replace_schema_metadata(merged_meta)
    pq.write_table(table, path, compression="zstd")


def _process_one_file_once(
    f_idx: int,
    lfn: str,
    url: str,
    pclass: str,
    run_jvars: bool,
    save_th: bool,
    attempt_tmp: Path,
    data_blind_modes: tuple[str, ...],
    data_row_filter: str | None,
    max_events: int | None,
) -> dict:
    ctx = _WORKER_CTX
    cfg = ctx["cfg"]
    ev_sel = ctx["ev_sel"]
    sw = ctx["sw"]
    lumi_mask = ctx["lumi_mask"]
    is_mc = ctx["is_mc"]
    sample = ctx["sample"]

    events, file_sumw = _open_single_url(url, is_mc=is_mc, max_events=max_events)
    n_raw = len(events)

    obs_lumis: list[tuple[int, int]] = []
    if not is_mc and n_raw > 0:
        lm_all = lumi_mask(events["run"], events["luminosityBlock"])
        if np.any(lm_all):
            r_arr = ak.to_numpy(events["run"][lm_all]).astype(np.uint64)
            l_arr = ak.to_numpy(events["luminosityBlock"][lm_all]).astype(np.uint64)
            packed = np.unique((r_arr << np.uint64(32)) | l_arr)
            obs_lumis = [(int(v >> np.uint64(32)), int(v & np.uint64(0xFFFFFFFF))) for v in packed]

    trig = selection.trigger_bit(events, "DST_PFScouting_JetHT")
    mask_pre = (ak.num(events["ScoutingFatPFJetRecluster"]) >= 1) & trig
    if lumi_mask is not None:
        mask_pre = mask_pre & lumi_mask(events["run"], events["luminosityBlock"])

    ev_pre = events[mask_pre]
    if len(ev_pre) == 0:
        return {
            "f_idx": f_idx,
            "lfn": lfn,
            "url": url,
            "n_raw": int(n_raw),
            "n_presel_nom": 0,
            "n_after_row_filter": 0,
            "n_written_nom": 0,
            "n_written_by_mode": {m: 0 for m in data_blind_modes},
            "sum_genw": float(file_sumw),
            "obs_lumis": obs_lumis,
            "files_written": {},
        }

    # Attach raw NanoAOD jet indices before any truncation, raw-pT cut, lepton subtraction, or sorting
    ak8_raw = ev_pre["ScoutingFatPFJetRecluster"]
    ak4_raw = ev_pre["ScoutingPFJetRecluster2"]
    ev_pre = ak.with_field(
        ev_pre,
        ak.with_field(ak8_raw, ak.local_index(ak8_raw.pt, axis=1), "raw_idx"),
        "ScoutingFatPFJetRecluster",
    )
    ev_pre = ak.with_field(
        ev_pre,
        ak.with_field(ak4_raw, ak.local_index(ak4_raw.pt, axis=1), "raw_idx"),
        "ScoutingPFJetRecluster2",
    )

    # Lepton-first prompt lepton identification (independent of jets)
    _, _, elec_pre, muo_pre = selection.input_collections(ev_pre, cfg)
    id_leps = objects.identified_leptons(elec_pre, muo_pre, cfg.objects)
    n_id = ak.to_numpy(ak.num(id_leps)).astype(np.int16)

    confs = ("nominal",) + JET_VARS if (is_mc and run_jvars) else ("nominal",)
    sel_out, _ = ev_sel(ev_pre, is_mc=is_mc, configurations=confs, apply_triggers=False)

    files_written: dict[str, str] = {}
    n_presel_nom = 0
    n_after_row_filter = 0
    n_written_nom = 0
    n_written_by_mode: dict[str, int] = {m: 0 for m in data_blind_modes}

    for conf in confs:
        obj = sel_out[conf]
        n8_all = ak.num(obj["ak8"])
        n4_all = ak.num(obj["ak4_all"])
        superset_keep = (
            (~obj["jet_veto"])
            & (n_id == 0)
            & (n8_all >= 1)
            & ((n8_all >= 2) | ((n8_all == 1) & (n4_all >= 2)) | (obj["met_pt"] >= 120.0))
        )
        idx_keep = np.flatnonzero(ak.to_numpy(superset_keep))
        if conf == "nominal":
            n_presel_nom = len(idx_keep)
        if len(idx_keep) == 0:
            continue

        ev_k = ev_pre[idx_keep]
        n_lep_leg = ak.to_numpy(ak.num(obj["lep_veto"][idx_keep])).astype(np.int16)

        if is_mc:
            n_true = ak.to_numpy(ev_k["Pileup"]["nTrueInt"])
            pu_nom = sw.pileup(n_true, "nominal")
            with np.errstate(divide="ignore", invalid="ignore"):
                pu_r_up = np.where(pu_nom > 0, sw.pileup(n_true, "up") / pu_nom, 0.0)
                pu_r_dn = np.where(pu_nom > 0, sw.pileup(n_true, "down") / pu_nom, 0.0)
        else:
            pu_nom = pu_r_up = pu_r_dn = None

        if conf == "nominal":
            gen_dc, gen_mb = _gen_classification(ev_k, is_mc=is_mc, pclass=pclass)
        else:
            gen_dc = gen_mb = None

        df = _extract_config_df(
            ev_k,
            obj,
            idx_keep,
            n_lep_leg,
            is_mc=is_mc,
            sample=sample,
            pclass=pclass,
            is_nominal=(conf == "nominal"),
            gen_decay_class=gen_dc,
            gen_mult_bucket=gen_mb,
            pu_nom=pu_nom,
            pu_r_up=pu_r_up,
            pu_r_dn=pu_r_dn,
        )
        if len(df) == 0:
            continue

        if not is_mc:
            assert data_row_filter is not None
            row_filter_keep = data_row_filter_mask(df, data_row_filter)
            n_after_row_filter = int(np.sum(row_filter_keep))
            vsc_arr = df["fit_vsc"].to_numpy()
            msd_arr = df["fit_m_sd"].to_numpy()
            mreg_arr = df["fit_m_reg_w2p"].to_numpy()
            for mode in data_blind_modes:
                blind_mask = blind_mask_for_mode(vsc_arr, msd_arr, mreg_arr, mode)
                keep_after = np.flatnonzero(row_filter_keep & (~blind_mask))
                df_mode = df.iloc[keep_after].reset_index(drop=True)
                n_written_by_mode[mode] = len(df_mode)
                if len(df_mode) == 0:
                    continue
                assert_data_product_blinded(
                    df_mode,
                    mode,
                    context=f"{lfn}:{mode}",
                    check_derived=True,
                )
                p_mode = attempt_tmp / f"file_{f_idx:05d}_nominal_{mode}.parquet"
                _write_parquet_with_meta(
                    df_mode,
                    p_mode,
                    extra_metadata={
                        "blinded_variable": mode,
                        "data_row_filter": data_row_filter,
                        "data_row_filter_definition": DATA_ROW_FILTER_DEFINITIONS[data_row_filter],
                        "skim_version": SKIM_VERSION,
                    },
                )
                files_written[f"nominal_{mode}"] = str(p_mode)
        elif conf == "nominal":
            n_written_nom = len(df)
            p_nom = attempt_tmp / f"file_{f_idx:05d}_nominal.parquet"
            _write_parquet_with_meta(df, p_nom, extra_metadata={"skim_version": SKIM_VERSION})
            files_written["nominal"] = str(p_nom)

            if save_th:
                var_dict = sw.variations(ev_k)
                th_cols: dict[str, np.ndarray] = {
                    "event": df["event"].to_numpy(dtype=np.int64),
                    "gen_weight_pu": df["gen_weight_pu"].to_numpy(dtype=np.float64),
                }
                if "LHEScaleWeight" in var_dict:
                    sc = var_dict["LHEScaleWeight"]
                    for m_i in range(sc.shape[1]):
                        th_cols[f"weight_scale_{m_i}"] = sc[:, m_i].astype(np.float32)
                if "PSWeight" in var_dict:
                    ps = var_dict["PSWeight"]
                    for m_i in range(ps.shape[1]):
                        th_cols[f"weight_ps_{m_i}"] = ps[:, m_i].astype(np.float32)
                if "LHEPdfWeight" in var_dict:
                    pdf = var_dict["LHEPdfWeight"]
                    for m_i in range(pdf.shape[1]):
                        th_cols[f"weight_pdf_{m_i}"] = pdf[:, m_i].astype(np.float32)
                if "LHEPdfWeightAlphaS" in var_dict:
                    als = var_dict["LHEPdfWeightAlphaS"]
                    for m_i in range(als.shape[1]):
                        th_cols[f"weight_alphas_{m_i}"] = als[:, m_i].astype(np.float32)
                p_th = attempt_tmp / f"file_{f_idx:05d}_theory.parquet"
                _write_parquet_with_meta(
                    pd.DataFrame(th_cols),
                    p_th,
                    extra_metadata={"skim_version": SKIM_VERSION},
                )
                files_written["theory"] = str(p_th)
        else:
            p_var = attempt_tmp / f"file_{f_idx:05d}_{conf}.parquet"
            _write_parquet_with_meta(df, p_var, extra_metadata={"skim_version": SKIM_VERSION})
            files_written[conf] = str(p_var)

    return {
        "f_idx": f_idx,
        "lfn": lfn,
        "url": url,
        "n_raw": int(n_raw),
        "n_presel_nom": int(n_presel_nom),
        "n_after_row_filter": int(n_after_row_filter),
        "n_written_nom": int(n_written_nom),
        "n_written_by_mode": n_written_by_mode,
        "sum_genw": float(file_sumw),
        "obs_lumis": obs_lumis,
        "files_written": files_written,
    }


def _process_one_file(args_tuple) -> dict:
    """Process one input file with outer retry rounds across redirectors.

    Records ``res["attempts"]`` as the total number of redirector tries
    (1-indexed across all outer retry rounds and redirectors).
    """
    (
        f_idx,
        lfn,
        pclass,
        run_jvars,
        save_th,
        tmp_dir_str,
        data_blind_modes,
        data_row_filter,
        max_events,
        max_retries,
    ) = args_tuple
    is_mc = _WORKER_CTX["is_mc"]
    redirs = MC_REDIRECTORS if is_mc else DATA_REDIRECTORS
    tmp_dir = Path(tmp_dir_str)
    last_err: Exception | None = None
    total_tries = 0

    for attempt in range(1, max_retries + 2):
        if attempt > 1:
            time.sleep(min(2.0 * (attempt - 1), 10.0))
        for r_idx, redir in enumerate(redirs):
            total_tries += 1
            url = f"{redir}{lfn}"
            attempt_tmp = tmp_dir / f"f{f_idx:05d}_a{attempt}_r{r_idx}"
            attempt_tmp.mkdir(parents=True, exist_ok=True)
            try:
                res = _process_one_file_once(
                    f_idx=f_idx,
                    lfn=lfn,
                    url=url,
                    pclass=pclass,
                    run_jvars=run_jvars,
                    save_th=save_th,
                    attempt_tmp=attempt_tmp,
                    data_blind_modes=data_blind_modes,
                    data_row_filter=data_row_filter,
                    max_events=max_events,
                )
                res["attempts"] = int(total_tries)
                res["redirector"] = redir
                return res
            except Exception as exc:
                last_err = exc
                if not _is_retryable_io_error(exc):
                    raise
                print(
                    f"[WARN] retryable IO error on {lfn} (round={attempt}/{max_retries + 1}, "
                    f"try={total_tries}, redir={redir}): {type(exc).__name__}: {exc}",
                    flush=True,
                )

    raise RuntimeError(
        f"File {lfn} failed after {total_tries} tries ({max_retries + 1} rounds across {len(redirs)} redirectors): {last_err}"
    )


def _merge_parquets(
    file_paths: list[str],
    target: Path,
    extra_metadata: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Atomically concatenate per-file parquets into target. Return (n_rows, n_bytes)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing target: {target}")
    schema_ref = pq.read_schema(file_paths[0])
    merged_meta = dict(schema_ref.metadata or {})
    if extra_metadata:
        for mk, mv in extra_metadata.items():
            merged_meta[mk.encode("utf-8")] = mv.encode("utf-8")
    schema_out = schema_ref.with_metadata(merged_meta)

    tmp = target.parent / f".{target.name}.tmp"
    n_in = 0
    with tmp.open("wb") as fout, pq.ParquetWriter(fout, schema_out, compression="zstd") as writer:
        for fp in file_paths:
            with pq.ParquetFile(fp) as pf:
                if not pf.schema_arrow.equals(schema_ref):
                    raise ValueError(f"Schema mismatch in {fp} vs {file_paths[0]}")
                n_in += pf.metadata.num_rows
                for batch in pf.iter_batches(batch_size=65536):
                    writer.write_batch(batch)
    n_out = pq.ParquetFile(tmp).metadata.num_rows
    if n_in != n_out:
        raise RuntimeError(f"Row check failed for {target}: in={n_in} != out={n_out}")
    os.replace(tmp, target)
    return n_out, target.stat().st_size


def _parse_data_blind(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    modes = tuple(m.strip() for m in raw.split(",") if m.strip())
    if not modes:
        return ()
    if len(set(modes)) != len(modes):
        raise ValueError(f"Duplicate entries in --data-blind: {modes}")
    for m in modes:
        validate_blind_mode(m)
    return modes


def _parse_out_dirs(raw: str) -> list[Path]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--out-dir must not be empty")
    return [Path(p) for p in parts]


def process_task(
    task: dict,
    out_dirs: Path | list[Path],
    tmp_dir: Path,
    workers: int = 8,
    *,
    data_blind: str | tuple[str, ...] | None = None,
    data_row_filter: str | None = None,
    max_events: int | None = None,
    max_retries: int = 3,
) -> dict | dict[str, dict]:
    sample = task["sample"]
    pclass = task["process_class"]
    is_mc = task["kind"] == "mc"
    run_jvars = bool(task.get("run_jet_variations", False)) and is_mc
    save_th = bool(task.get("save_theory", False)) and is_mc
    lfns = list(task["files"])

    if isinstance(data_blind, str):
        data_blind_modes = _parse_data_blind(data_blind)
    elif data_blind is None:
        data_blind_modes = ()
    else:
        data_blind_modes = tuple(validate_blind_mode(m) for m in data_blind)

    out_dir_list = [out_dirs] if isinstance(out_dirs, Path) else list(out_dirs)
    if is_mc:
        if data_blind_modes:
            raise ValueError(f"MC task {task['task_id']} does not accept --data-blind ({data_blind_modes})")
        if data_row_filter is not None:
            raise ValueError(f"MC task {task['task_id']} does not accept --data-row-filter ({data_row_filter!r})")
        if len(out_dir_list) != 1:
            raise ValueError(f"MC task expects 1 --out-dir, got {len(out_dir_list)}")
        mc_out_dir = out_dir_list[0]
        mode_out_map: dict[str, Path] = {}
        data_row_filter_norm: str | None = None
    else:
        if not data_blind_modes:
            raise ValueError(
                f"Data task {task['task_id']} requires --data-blind (m_sd, m_reg_w2p, or union; no default)"
            )
        if data_row_filter is None:
            raise ValueError(
                f"Data task {task['task_id']} requires --data-row-filter (none or stage34_pool; no default)"
            )
        data_row_filter_norm = validate_data_row_filter(data_row_filter)
        if len(out_dir_list) != len(data_blind_modes):
            raise ValueError(
                f"Number of --out-dir paths ({len(out_dir_list)}) must match "
                f"number of --data-blind modes ({len(data_blind_modes)})"
            )
        resolved = [p.resolve() for p in out_dir_list]
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"Output directories for --data-blind modes must be distinct: {out_dir_list}")
        mode_out_map = dict(zip(data_blind_modes, out_dir_list))

    tag = f"task_{task['task_id']:03d}_{sample}_c{task['chunk_idx']:02d}"

    if is_mc:
        meta_path = mc_out_dir / "meta" / f"{tag}.json"
        if meta_path.is_file():
            print(f"[SKIP] {tag} already completed ({meta_path})", flush=True)
            return json.loads(meta_path.read_text())
    else:
        all_done = all((d / "meta" / f"{tag}.json").is_file() for d in mode_out_map.values())
        if all_done:
            print(f"[SKIP] {tag} already completed for all modes {list(mode_out_map)}", flush=True)
            return {m: json.loads((d / "meta" / f"{tag}.json").read_text()) for m, d in mode_out_map.items()}

    tmp_dir.mkdir(parents=True, exist_ok=True)
    work_items = [
        (
            i,
            lfn,
            pclass,
            run_jvars,
            save_th,
            str(tmp_dir),
            data_blind_modes,
            data_row_filter_norm,
            max_events,
            max_retries,
        )
        for i, lfn in enumerate(lfns)
    ]

    results: list[dict] = []
    failed: list[dict] = []

    if workers <= 1:
        _init_worker(sample, is_mc)
        for item in work_items:
            try:
                results.append(_process_one_file(item))
            except Exception as exc:
                failed.append({"lfn": item[1], "error": f"{type(exc).__name__}: {exc}"})
                print(f"[ERROR] failed {item[1]}: {type(exc).__name__}: {exc}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(sample, is_mc)) as ex:
            fut_map = {ex.submit(_process_one_file, item): item for item in work_items}
            for fut in as_completed(fut_map):
                item = fut_map[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:
                    failed.append({"lfn": item[1], "error": f"{type(exc).__name__}: {exc}"})
                    print(f"[ERROR] failed {item[1]}: {type(exc).__name__}: {exc}", flush=True)

    results.sort(key=lambda r: r["f_idx"])
    if len(results) == 0:
        raise RuntimeError(f"Task {tag} failed all {len(lfns)} files: {failed[:3]}")
    if len(failed) > 0:
        raise RuntimeError(f"Task {tag} had {len(failed)}/{len(lfns)} failed files: {failed[:3]}")

    n_raw_tot = sum(r["n_raw"] for r in results)
    n_presel_tot = sum(r["n_presel_nom"] for r in results)
    sum_genw_tot = sum(r["sum_genw"] for r in results)

    obs_ls_packed = sorted({(r_i, l_i) for res in results for r_i, l_i in res["obs_lumis"]})
    obs_by_run: dict[str, list[int]] = {}
    for r_i, l_i in obs_ls_packed:
        obs_by_run.setdefault(str(r_i), []).append(int(l_i))

    files_provenance = [
        {
            "f_idx": int(r["f_idx"]),
            "lfn": r["lfn"],
            "attempts": int(r["attempts"]),  # total redirector tries across retry rounds and redirectors
            "redirector": r["redirector"],
            "n_raw": int(r["n_raw"]),
            "n_presel_nom": int(r["n_presel_nom"]),
            "n_written_nom": int(r["n_written_nom"]) if is_mc else dict(r["n_written_by_mode"]),
        }
        for r in results
    ]

    if is_mc:
        bytes_by_key: dict[str, int] = {}
        rows_by_key: dict[str, int] = {}
        paths_by_key: dict[str, str] = {}
        mc_meta_extra = {"skim_version": SKIM_VERSION}

        nom_files = [r["files_written"]["nominal"] for r in results if "nominal" in r["files_written"]]
        if nom_files:
            nom_target = mc_out_dir / "parquet" / f"{tag}.parquet"
            n_rows, n_bytes = _merge_parquets(nom_files, nom_target, extra_metadata=mc_meta_extra)
            rows_by_key["nominal"] = n_rows
            bytes_by_key["nominal"] = n_bytes
            paths_by_key["nominal"] = str(nom_target)

        if save_th:
            th_files = [r["files_written"]["theory"] for r in results if "theory" in r["files_written"]]
            if th_files:
                th_target = mc_out_dir / "parquet_theory" / f"{tag}.parquet"
                n_rows, n_bytes = _merge_parquets(th_files, th_target, extra_metadata=mc_meta_extra)
                rows_by_key["theory"] = n_rows
                bytes_by_key["theory"] = n_bytes
                paths_by_key["theory"] = str(th_target)

        if run_jvars:
            for var in JET_VARS:
                v_files = [r["files_written"][var] for r in results if var in r["files_written"]]
                if v_files:
                    v_target = mc_out_dir / "parquet_vars" / var / f"{tag}.parquet"
                    n_rows, n_bytes = _merge_parquets(v_files, v_target, extra_metadata=mc_meta_extra)
                    rows_by_key[var] = n_rows
                    bytes_by_key[var] = n_bytes
                    paths_by_key[var] = str(v_target)

        cat_map = samples.load_samples()
        xsec_fb = float(cat_map[sample].xsec_fb)
        n_written_tot = sum(r["n_written_nom"] for r in results)

        summary = {
            "skim_version": SKIM_VERSION,
            "blinded_variable": None,
            "task_id": int(task["task_id"]),
            "tag": tag,
            "kind": task["kind"],
            "sample": sample,
            "process_class": pclass,
            "xsec_fb": xsec_fb,
            "run_jet_variations": run_jvars,
            "save_theory": save_th,
            "n_files_requested": len(lfns),
            "n_files_ok": len(results),
            "n_files_failed": len(failed),
            "n_events_raw": int(n_raw_tot),
            "n_events_presel_nom": int(n_presel_tot),
            "n_events_written_nom": int(n_written_tot),
            "sum_genw_processed": float(sum_genw_tot),
            "rows_by_key": rows_by_key,
            "bytes_by_key": bytes_by_key,
            "paths_by_key": paths_by_key,
            "obs_lumis_by_run": {},
            "files_provenance": files_provenance,
        }
        meta_path = mc_out_dir / "meta" / f"{tag}.json"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = meta_path.parent / f".{meta_path.name}.tmp"
        tmp_m.write_text(json.dumps(summary, indent=2))
        os.replace(tmp_m, meta_path)
        return summary

    # Data: separate outputs per requested blinding mode
    assert data_row_filter_norm is not None
    n_after_row_filter_tot = sum(int(r.get("n_after_row_filter", 0)) for r in results)
    summaries: dict[str, dict] = {}
    for mode, mode_out_dir in mode_out_map.items():
        meta_path = mode_out_dir / "meta" / f"{tag}.json"
        if meta_path.is_file():
            summaries[mode] = json.loads(meta_path.read_text())
            continue

        key = f"nominal_{mode}"
        mode_files = [r["files_written"][key] for r in results if key in r["files_written"]]
        bytes_by_key = {}
        rows_by_key = {}
        paths_by_key = {}
        if mode_files:
            nom_target = mode_out_dir / "parquet" / f"{tag}.parquet"
            n_rows, n_bytes = _merge_parquets(
                mode_files,
                nom_target,
                extra_metadata={
                    "blinded_variable": mode,
                    "data_row_filter": data_row_filter_norm,
                    "data_row_filter_definition": DATA_ROW_FILTER_DEFINITIONS[data_row_filter_norm],
                    "skim_version": SKIM_VERSION,
                },
            )
            pq_var = read_blinded_variable(nom_target)
            if pq_var != mode:
                raise RuntimeError(f"Merged parquet {nom_target} has blinded_variable={pq_var!r} != {mode!r}")
            pq_rf = read_data_row_filter(nom_target)
            if pq_rf != data_row_filter_norm:
                raise RuntimeError(
                    f"Merged parquet {nom_target} has data_row_filter={pq_rf!r} != {data_row_filter_norm!r}"
                )
            rows_by_key["nominal"] = n_rows
            bytes_by_key["nominal"] = n_bytes
            paths_by_key["nominal"] = str(nom_target)

        n_written_mode = sum(int(r["n_written_by_mode"].get(mode, 0)) for r in results)
        summary_m = {
            "skim_version": SKIM_VERSION,
            "blinded_variable": mode,
            "data_row_filter": data_row_filter_norm,
            "data_row_filter_definition": DATA_ROW_FILTER_DEFINITIONS[data_row_filter_norm],
            "task_id": int(task["task_id"]),
            "tag": tag,
            "kind": task["kind"],
            "sample": sample,
            "process_class": pclass,
            "xsec_fb": 0.0,
            "run_jet_variations": False,
            "save_theory": False,
            "n_files_requested": len(lfns),
            "n_files_ok": len(results),
            "n_files_failed": len(failed),
            "n_events_raw": int(n_raw_tot),
            "n_events_presel_nom": int(n_presel_tot),
            "n_events_after_row_filter": int(n_after_row_filter_tot),
            "n_events_written_nom": int(n_written_mode),
            "sum_genw_processed": float(sum_genw_tot),
            "rows_by_key": rows_by_key,
            "bytes_by_key": bytes_by_key,
            "paths_by_key": paths_by_key,
            "obs_lumis_by_run": obs_by_run,
            "files_provenance": files_provenance,
        }
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = meta_path.parent / f".{meta_path.name}.tmp"
        tmp_m.write_text(json.dumps(summary_m, indent=2))
        os.replace(tmp_m, meta_path)
        summaries[mode] = summary_m

    return summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Output directory (or comma-separated directories matching --data-blind modes for Data)",
    )
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--data-blind",
        default=None,
        help="Required for Data tasks (no default): m_sd, m_reg_w2p, union, or comma-separated list",
    )
    ap.add_argument(
        "--data-row-filter",
        default=None,
        help="Required for Data tasks (no default): none or stage34_pool",
    )
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    t0 = time.monotonic()
    payload = json.loads(Path(args.tasks).read_text())
    task = payload["tasks"][args.index]
    out_dirs = _parse_out_dirs(args.out_dir)
    res = process_task(
        task,
        out_dirs if len(out_dirs) > 1 else out_dirs[0],
        Path(args.tmp_dir),
        workers=int(args.workers),
        data_blind=args.data_blind,
        data_row_filter=args.data_row_filter,
        max_events=args.max_events,
        max_retries=int(args.max_retries),
    )
    elapsed = round(time.monotonic() - t0, 2)
    if task["kind"] == "mc":
        print(
            f"[DONE] {res['tag']} files={res['n_files_ok']}/{res['n_files_requested']} "
            f"raw={res['n_events_raw']} written={res['n_events_written_nom']} "
            f"MB_nom={res['bytes_by_key'].get('nominal', 0)/1e6:.2f} elapsed={elapsed}s",
            flush=True,
        )
    else:
        parts = [
            f"{m}:written={s['n_events_written_nom']}({s['bytes_by_key'].get('nominal', 0)/1e6:.2f}MB)"
            for m, s in res.items()
        ]
        first = next(iter(res.values()))
        print(
            f"[DONE] {first['tag']} files={first['n_files_ok']}/{first['n_files_requested']} "
            f"raw={first['n_events_raw']} {' '.join(parts)} elapsed={elapsed}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
