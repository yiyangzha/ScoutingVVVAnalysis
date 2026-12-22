"""Thorough provenance, raw-branch parity, independent derived re-computation,
unit retry, Data blinding, and physical range test suite for run_v26_skim_v2.py.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from unittest import mock

import correctionlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import uproot

SKIM_DIR = Path(__file__).resolve().parent
ML_DIR = SKIM_DIR.parent / "ml"

for _p in (SKIM_DIR, ML_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import data_products_v2 as dpv2  # noqa: E402
from features_v26 import derive_fit_jet  # noqa: E402
from locations import DATA_DIR as WORK, REPO  # noqa: E402
import run_v26_skim_v2 as skim_v2  # noqa: E402
import test_skim_v2_static_access as static_test  # noqa: E402

CORR_DIR = REPO / "data" / "corrections"
META_DIR = REPO / "metadata"

MC_REDIRECTORS = skim_v2.MC_REDIRECTORS
DATA_REDIRECTORS = skim_v2.DATA_REDIRECTORS

PAR_T_PROBS = skim_v2.PAR_T_PROBS
SUBSTRUCT = skim_v2.SUBSTRUCT
UPART_AK4_PROBS = skim_v2.UPART_AK4_PROBS


def build_column_classification() -> dict[str, tuple[str, str]]:
    """Classify every single column of the nominal v2 skim parquet."""
    cls: dict[str, tuple[str, str]] = {}

    # Bookkeeping (24)
    cls["event"] = ("bookkeeping", "Raw NanoAOD event number")
    cls["run"] = ("bookkeeping", "Raw NanoAOD run number")
    cls["luminosityBlock"] = ("bookkeeping", "Raw NanoAOD lumisection number")
    cls["fold"] = ("bookkeeping", "Deterministic 5-fold index uint64(event) % 5")
    cls["is_mc"] = ("bookkeeping", "Dataset flag (1=MC, 0=Data)")
    cls["gen_weight_raw"] = ("bookkeeping", "Raw NanoAOD genWeight (1.0 for Data)")
    cls["pu_weight_nom"] = ("bookkeeping", "Nominal pileup weight from metadata/<sample>.json & Pileup_nTrueInt")
    cls["pu_ratio_up"] = ("bookkeeping", "Pileup up/nominal weight ratio")
    cls["pu_ratio_down"] = ("bookkeeping", "Pileup down/nominal weight ratio")
    cls["gen_weight_pu"] = ("bookkeeping", "gen_weight_raw * pu_weight_nom")
    for k in range(4):
        cls[f"ak8_{k}_raw_idx"] = ("bookkeeping", "Index in raw NanoAOD ScoutingFatPFJetRecluster (-1 if padded)")
    for j in range(10):
        cls[f"ak4_{j}_raw_idx"] = ("bookkeeping", "Index in raw NanoAOD ScoutingPFJetRecluster2 (-1 if padded)")

    # Derived event-level & GEN labels (3 + 7 + 1 + 4 + 5 + 2 + 6 = 28, plus 20 ak8 + 10 ak4 = 58 total)
    cls["gen_decay_class"] = ("derived", "GEN decay topology class 0..8 for VVV/VH (-1 otherwise)")
    cls["gen_mult_bucket"] = ("derived", "GEN lepton/nu multiplicity bucket 0..7 for VVV/VH (-1 otherwise)")
    cls["n_lep_veto_legacy"] = ("derived", "Legacy cleaned lepton multiplicity (0 in n_id==0 hadronic pool)")

    for mult in (
        "n_ak8",
        "n_ak4_all",
        "n_ak4_clean",
        "n_ak8_cand",
        "n_ak4_avail",
        "n_ak8_pass",
        "n_ak4_avail_pass",
    ):
        cls[mult] = ("derived", f"Jet multiplicity {mult} from 4-case AK8/AK4 arbitration")

    cls["met_pt"] = ("corrected", "Type-1 corrected ScoutingMET pT (lepton-subtracted AK4)")
    cls["met_phi"] = ("corrected", "Type-1 corrected ScoutingMET phi (lepton-subtracted AK4)")

    for k in range(4):
        cls[f"ak8_{k}_pt"] = ("corrected", "AK8 pT after lepton subtraction, AK8PFHLT JEC, and MC JER")
        cls[f"ak8_{k}_eta"] = ("corrected", "AK8 eta after lepton subtraction (identical to raw when n_id==0)")
        cls[f"ak8_{k}_phi"] = ("corrected", "AK8 phi after lepton subtraction (identical to raw when n_id==0)")
        cls[f"ak8_{k}_mass"] = ("corrected", "AK8 mass after lepton subtraction, AK8PFHLT JEC, and MC JER")
        cls[f"ak8_{k}_m_sd"] = ("corrected", "AK8 softdrop mass scaled by (JEC/L1FastJet)*JER and MC JMS/JMR")
        cls[f"ak8_{k}_m_reg_gen"] = ("corrected", "ak8_k_mass * raw scoutGlobalParT_massCorrGeneric")
        cls[f"ak8_{k}_m_reg_w2p"] = ("corrected", "ak8_k_mass * raw scoutGlobalParT_massCorrGenericW2p")
        cls[f"ak8_{k}_m_reg_x2p"] = ("corrected", "ak8_k_mass * raw scoutGlobalParT_massCorrGenericX2p")
        cls[f"ak8_{k}_m_reg_res"] = ("corrected", "ak8_k_mass * raw scoutGlobalParT_massCorrResonance")

        cls[f"ak8_{k}_vsc"] = ("derived", "GlobalParT VvsQCD discriminant (sum Xqq..Xss)/(num + QCD)")
        cls[f"ak8_{k}_switched"] = ("derived", "4-case arbitration switch flag (vsc < 0.10 & n_near_ak4_pass >= 2)")
        cls[f"ak8_{k}_n_near_ak4_pass"] = ("derived", "Count of passing AK4_all within dR < 0.8 of AK8 slot k")
        cls[f"ak8_{k}_near_ak4_mjj"] = ("derived", "Invariant mass of top-2 pT AK4_all within dR < 0.8 of AK8 slot k")
        cls[f"ak8_{k}_min_dr_ak4_avail"] = ("derived", "Minimum dR from AK8 slot k to ak4_avail (inf if none)")

        for p in PAR_T_PROBS:
            cls[f"ak8_{k}_prob_{p}"] = ("raw-unmodified", f"Raw ScoutingFatPFJetRecluster_scoutGlobalParT_prob_{p}")
        for s in SUBSTRUCT:
            cls[f"ak8_{k}_{s}"] = ("raw-unmodified", f"Raw ScoutingFatPFJetRecluster_{s}")

    cls["max_ak8_tau_prob"] = ("derived", "Max over top-4 valid AK8 of (prob_Xtauhtauh + prob_Xtauhtaum + prob_Xtauhtaue)")

    for j in range(10):
        cls[f"ak4_{j}_pt"] = ("corrected", "AK4 pT after lepton subtraction, re-evaluated JEC, and MC JER")
        cls[f"ak4_{j}_eta"] = ("corrected", "AK4 eta after lepton subtraction (identical to raw when n_id==0)")
        cls[f"ak4_{j}_phi"] = ("corrected", "AK4 phi after lepton subtraction (identical to raw when n_id==0)")
        cls[f"ak4_{j}_mass"] = ("corrected", "AK4 mass after lepton subtraction, re-evaluated JEC, and MC JER")
        cls[f"ak4_{j}_is_avail"] = ("derived", "1 if min dR(ak4_all_j, ak8_cand) > 0.8 else 0")
        for p in UPART_AK4_PROBS:
            cls[f"ak4_{j}_{p}"] = ("raw-unmodified", f"Raw ScoutingPFJetRecluster2_scoutUParT_{p}")

    for c in ("m_jj_all_near84", "m_jj_avail_near84", "m_vv_top2", "m_vvv_cand"):
        cls[c] = ("derived", f"Multi-jet/boson invariant mass observable {c} (from ak8_cand + best_jj)")
    for c in ("ht_ak8", "ht_ak4", "ht_total", "min_dphi_met_ak8", "min_dphi_met_ak4"):
        cls[c] = ("derived", f"Event hadronic scale / MET separation observable {c}")
    cls["had_met_guarded"] = ("derived", "1 if 1<=n_ak8_cand<=2 & met>=150 & min_dphi_met_ak4>=0.5 & max_tau<0.05")
    cls["channel_id_uni"] = ("derived", "conf7_unified channel ID (0..5)")
    cls["fit_ak8_slot"] = ("derived", "Index of fit jet (ak8_cand[1] if >=2 else ak8_cand[0]) in VvsQCD-sorted ak8")
    cls["fit_pt"] = ("derived", "pT of fit jet from ak8_cand")
    cls["fit_vsc"] = ("derived", "VvsQCD of fit jet from ak8_cand")
    cls["fit_m_sd"] = ("derived", "m_SD of fit jet from ak8_cand")
    cls["fit_m_reg_w2p"] = ("derived", "m_reg_w2p of fit jet from ak8_cand")
    cls["fit_m_reg_gen"] = ("derived", "m_reg_gen of fit jet from ak8_cand")

    return cls


COLUMN_CLASSIFICATION = build_column_classification()


def test_unit_retry_and_blinding() -> dict:
    """Test static AST check, retry classification, mocked file retries, and Data product guards."""
    static_res = static_test.run_all()

    # 1. Retry classifier checks
    assert skim_v2._is_retryable_io_error(ValueError("I/O operation on closed file"))
    assert skim_v2._is_retryable_io_error(OSError("[ERROR] Server responded with an error: [3010]"))
    assert skim_v2._is_retryable_io_error(TimeoutError("XRootD read timed out"))
    assert skim_v2._is_retryable_io_error(EOFError("Unexpected end of stream"))
    assert not skim_v2._is_retryable_io_error(skim_v2.MissingGenEventSumwError("missing Runs"))
    assert not skim_v2._is_retryable_io_error(KeyError("tau2"))
    assert not skim_v2._is_retryable_io_error(AssertionError("bad shape"))
    assert not skim_v2._is_retryable_io_error(ValueError("negative weight encountered"))

    # Exception raised inside skim_v2 (outside _open_single_url) must NOT be retried,
    # even if its type (OSError) is normally retryable.
    skim_v2_path = str(Path(skim_v2.__file__).resolve())
    local_ns: dict = {}
    exec(
        compile(
            "def _simulated_local_bug():\n    raise OSError('broken pipe inside local skim bug')\n",
            skim_v2_path,
            "exec",
        ),
        local_ns,
    )
    try:
        local_ns["_simulated_local_bug"]()
    except OSError as local_err:
        assert not skim_v2._is_retryable_io_error(local_err)
    assert not skim_v2._is_retryable_io_error(AttributeError("FatJet has no attr"))

    # 2. Mocked _process_one_file retry, local-error non-retry, and exhaustion tests
    with tempfile.TemporaryDirectory(prefix="v2_retry_unit_") as td:
        td_path = Path(td)
        skim_v2._WORKER_CTX.clear()
        skim_v2._WORKER_CTX.update({"is_mc": False, "sample": "2024G_UParT_v6"})

        call_log: list[tuple[str, Path]] = []

        def fake_once(
            *,
            f_idx,
            lfn,
            url,
            pclass,
            run_jvars,
            save_th,
            attempt_tmp,
            data_blind_modes,
            data_row_filter,
            max_events,
        ):
            call_log.append((url, attempt_tmp))
            if len(call_log) == 1:
                # Write a dummy partial file that MUST NOT be reused
                (attempt_tmp / "file_00000_nominal_m_sd.parquet").write_text("CORRUPT_PARTIAL")
                raise ValueError("I/O operation on closed file")
            return {
                "f_idx": f_idx,
                "lfn": lfn,
                "url": url,
                "n_raw": 100,
                "n_presel_nom": 10,
                "n_after_row_filter": 8,
                "n_written_nom": 0,
                "n_written_by_mode": {"m_sd": 8},
                "sum_genw": 0.0,
                "obs_lumis": [(384000, 1)],
                "files_written": {"nominal_m_sd": str(attempt_tmp / "ok.parquet")},
            }

        with mock.patch.object(skim_v2, "_process_one_file_once", side_effect=fake_once), mock.patch.object(
            skim_v2.time, "sleep", return_value=None
        ):
            res = skim_v2._process_one_file(
                (0, "/store/test.root", "Data", False, False, str(td_path), ("m_sd",), "stage34_pool", None, 3)
            )
            assert res["attempts"] == 2  # failed on round 1 redir 0, succeeded on round 1 redir 1
            assert res["redirector"] == DATA_REDIRECTORS[1]
            assert len(call_log) == 2
            assert call_log[0][1] != call_log[1][1]
            assert (call_log[0][1] / "file_00000_nominal_m_sd.parquet").read_text() == "CORRUPT_PARTIAL"

        # Now fail all redirectors on round 1, succeed on round 2 redir 0
        call_log.clear()

        def fake_once_attempt2(
            *,
            f_idx,
            lfn,
            url,
            pclass,
            run_jvars,
            save_th,
            attempt_tmp,
            data_blind_modes,
            data_row_filter,
            max_events,
        ):
            call_log.append((url, attempt_tmp))
            if len(call_log) <= len(DATA_REDIRECTORS):
                raise OSError("XRootD connection reset")
            return {
                "f_idx": f_idx,
                "lfn": lfn,
                "url": url,
                "n_raw": 100,
                "n_presel_nom": 10,
                "n_after_row_filter": 8,
                "n_written_nom": 0,
                "n_written_by_mode": {"m_sd": 8},
                "sum_genw": 0.0,
                "obs_lumis": [(384000, 1)],
                "files_written": {},
            }

        with mock.patch.object(skim_v2, "_process_one_file_once", side_effect=fake_once_attempt2), mock.patch.object(
            skim_v2.time, "sleep", return_value=None
        ):
            res2 = skim_v2._process_one_file(
                (0, "/store/test.root", "Data", False, False, str(td_path), ("m_sd",), "stage34_pool", None, 3)
            )
            assert res2["attempts"] == len(DATA_REDIRECTORS) + 1
            assert len(call_log) == len(DATA_REDIRECTORS) + 1
            assert len({p for _, p in call_log}) == len(call_log)

        # Non-retryable MissingGenEventSumwError must fail immediately on first call (0 retries)
        call_log.clear()

        def fake_missing_runs(**kwargs):
            call_log.append((kwargs["url"], kwargs["attempt_tmp"]))
            raise skim_v2.MissingGenEventSumwError("Missing Runs/genEventSumw")

        with mock.patch.object(skim_v2, "_process_one_file_once", side_effect=fake_missing_runs):
            raised = False
            try:
                skim_v2._process_one_file(
                    (0, "/store/mc.root", "VVV", False, False, str(td_path), (), None, None, 3)
                )
            except skim_v2.MissingGenEventSumwError:
                raised = True
            assert raised and len(call_log) == 1

        # Non-retryable local errors (KeyError and local-frame OSError) must fail immediately (0 retries)
        call_log.clear()

        def fake_key_error(**kwargs):
            call_log.append((kwargs["url"], kwargs["attempt_tmp"]))
            raise KeyError("missing_branch")

        with mock.patch.object(skim_v2, "_process_one_file_once", side_effect=fake_key_error):
            raised = False
            try:
                skim_v2._process_one_file(
                    (0, "/store/test.root", "Data", False, False, str(td_path), ("m_sd",), "stage34_pool", None, 3)
                )
            except KeyError:
                raised = True
            assert raised and len(call_log) == 1

        call_log.clear()

        def fake_local_frame_oserror(**kwargs):
            call_log.append((kwargs["url"], kwargs["attempt_tmp"]))
            local_ns["_simulated_local_bug"]()

        with mock.patch.object(skim_v2, "_process_one_file_once", side_effect=fake_local_frame_oserror):
            raised = False
            try:
                skim_v2._process_one_file(
                    (0, "/store/test.root", "Data", False, False, str(td_path), ("m_sd",), "stage34_pool", None, 3)
                )
            except OSError:
                raised = True
            assert raised and len(call_log) == 1

        # Retry exhaustion in _process_one_file must raise RuntimeError after (max_retries + 1) * len(DATA_REDIRECTORS)
        call_log.clear()

        def fake_always_io_fail(**kwargs):
            call_log.append((kwargs["url"], kwargs["attempt_tmp"]))
            raise OSError("XRootD connection reset")

        with mock.patch.object(skim_v2, "_process_one_file_once", side_effect=fake_always_io_fail), mock.patch.object(
            skim_v2.time, "sleep", return_value=None
        ):
            raised = False
            try:
                skim_v2._process_one_file(
                    (0, "/store/test.root", "Data", False, False, str(td_path), ("m_sd",), "stage34_pool", None, 2)
                )
            except RuntimeError as exc:
                raised = "failed after" in str(exc)
            expected_tries = 3 * len(DATA_REDIRECTORS)
            assert raised and len(call_log) == expected_tries
            assert len({p for _, p in call_log}) == expected_tries

        # Retry exhaustion in process_task must fail the task loudly (no silent partial skip, no meta JSON written)
        call_log.clear()
        task_out = td_path / "task_exhaust_out"
        task_tmp = td_path / "task_exhaust_tmp"
        synth_task = {
            "task_id": 999,
            "chunk_idx": 0,
            "kind": "data",
            "sample": "2024G_UParT_v6",
            "process_class": "Data",
            "files": ["/store/good.root", "/store/bad.root"],
        }

        def fake_init_worker(sample: str, is_mc: bool) -> None:
            skim_v2._WORKER_CTX.clear()
            skim_v2._WORKER_CTX.update({"is_mc": is_mc, "sample": sample})

        def fake_task_once(**kwargs):
            call_log.append((kwargs["url"], kwargs["attempt_tmp"]))
            if kwargs["f_idx"] == 1:
                raise OSError("XRootD connection reset")
            return {
                "f_idx": kwargs["f_idx"],
                "lfn": kwargs["lfn"],
                "url": kwargs["url"],
                "n_raw": 100,
                "n_presel_nom": 10,
                "n_after_row_filter": 8,
                "n_written_nom": 0,
                "n_written_by_mode": {"m_sd": 8},
                "sum_genw": 0.0,
                "obs_lumis": [(384000, 1)],
                "files_written": {},
            }

        with mock.patch.object(skim_v2, "_init_worker", side_effect=fake_init_worker), mock.patch.object(
            skim_v2, "_process_one_file_once", side_effect=fake_task_once
        ), mock.patch.object(skim_v2.time, "sleep", return_value=None):
            raised = False
            try:
                skim_v2.process_task(
                    synth_task,
                    task_out,
                    task_tmp,
                    workers=1,
                    data_blind="m_sd",
                    data_row_filter="stage34_pool",
                    max_retries=1,
                )
            except RuntimeError as exc:
                raised = "1/2 failed files" in str(exc)
            assert raised
            assert len(call_log) == 1 + 2 * len(DATA_REDIRECTORS)
            assert not (task_out / "meta").exists()

    # 3. load_data_product positive and negative tests
    with tempfile.TemporaryDirectory(prefix="v2_dp_unit_") as td:
        td_path = Path(td)
        df_ok = pd.DataFrame(
            {
                "is_mc": np.array([0, 0], dtype=np.int8),
                "n_ak8": np.array([1, 1], dtype=np.int16),
                "n_ak8_cand": np.array([1, 1], dtype=np.int16),
                "channel_id_uni": np.array([4, 4], dtype=np.int8),
                "fit_vsc": np.array([0.2, 0.05], dtype=np.float32),
                "fit_m_sd": np.array([35.0, 90.0], dtype=np.float32),
                "fit_m_reg_w2p": np.array([85.0, 90.0], dtype=np.float32),
                "fit_m_reg_gen": np.array([85.0, 90.0], dtype=np.float32),
                **{
                    f"ak8_{k}_{f}": np.array([300.0 if (k == 0 and f == "pt") else 0.0, 300.0 if (k == 0 and f == "pt") else 0.0], dtype=np.float32 if f != "switched" else np.int8)
                    for k in range(4)
                    for f in ("pt", "switched", "vsc", "m_sd", "m_reg_w2p", "m_reg_gen")
                },
            }
        )
        df_ok.loc[0, "ak8_0_vsc"] = 0.2
        df_ok.loc[0, "ak8_0_m_sd"] = 35.0
        df_ok.loc[0, "ak8_0_m_reg_w2p"] = 85.0
        df_ok.loc[1, "ak8_0_vsc"] = 0.05
        df_ok.loc[1, "ak8_0_m_sd"] = 90.0
        df_ok.loc[1, "ak8_0_m_reg_w2p"] = 90.0

        def _make_unit_dp(sub: str, mode: str, row_filter: str | None, *, write_meta: bool = True,
                          meta_mode: str | None = None, meta_rf: str | None = None,
                          arrow_mode: str | None = None, frame: pd.DataFrame = df_ok) -> Path:
            prod = td_path / sub
            (prod / "parquet").mkdir(parents=True, exist_ok=True)
            (prod / "meta").mkdir(parents=True, exist_ok=True)
            pq_p = prod / "parquet" / "sample.parquet"
            extra = {}
            if (arrow_mode if arrow_mode is not None else mode) != "":
                extra["blinded_variable"] = arrow_mode if arrow_mode is not None else mode
            if row_filter is not None:
                extra["data_row_filter"] = row_filter
            skim_v2._write_parquet_with_meta(frame, pq_p, extra)
            if write_meta:
                m_payload = {"blinded_variable": meta_mode if meta_mode is not None else mode}
                if (meta_rf if meta_rf is not None else row_filter) is not None:
                    m_payload["data_row_filter"] = meta_rf if meta_rf is not None else row_filter
                (prod / "meta" / "sample.json").write_text(json.dumps(m_payload))
            return prod

        prod_msd = _make_unit_dp("dp_msd", "m_sd", "stage34_pool")
        loaded = dpv2.load_data_product(prod_msd, "m_sd", "stage34_pool")
        assert len(loaded) == 2

        # Union product loads ONLY when caller asks for "union"
        df_union_ok = df_ok.copy()
        df_union_ok.loc[0, "fit_m_reg_w2p"] = 180.0
        df_union_ok.loc[0, "ak8_0_m_reg_w2p"] = 180.0
        prod_union = _make_unit_dp("dp_union", "union", "stage34_pool", frame=df_union_ok)
        assert len(dpv2.load_data_product(prod_union, "union", "stage34_pool")) == 2
        for bad_var in ("m_sd", "m_reg_w2p"):
            try:
                dpv2.load_data_product(prod_union, bad_var, "stage34_pool")
                raise AssertionError(f"Expected ValueError loading union product as {bad_var}")
            except ValueError:
                pass

        # Wrong fit_variable on m_sd product must raise ValueError
        for bad_var in ("m_reg_w2p", "union"):
            try:
                dpv2.load_data_product(prod_msd, bad_var, "stage34_pool")
                raise AssertionError(f"Expected ValueError for {bad_var}")
            except ValueError:
                pass

        # Wrong expected_row_filter must raise ValueError
        try:
            dpv2.load_data_product(prod_msd, "m_sd", "none")
            raise AssertionError("Expected ValueError for mismatched expected_row_filter")
        except ValueError:
            pass

        # Missing sibling meta JSON must raise FileNotFoundError
        prod_no_json = _make_unit_dp("dp_no_json", "m_sd", "stage34_pool", write_meta=False)
        try:
            dpv2.load_data_product(prod_no_json, "m_sd", "stage34_pool")
            raise AssertionError("Expected FileNotFoundError for missing sibling meta JSON")
        except FileNotFoundError:
            pass

        # Mismatched blinded_variable or data_row_filter in sibling meta JSON must raise ValueError
        prod_bad_meta_mode = _make_unit_dp("dp_bad_meta_mode", "m_sd", "stage34_pool", meta_mode="m_reg_w2p")
        try:
            dpv2.load_data_product(prod_bad_meta_mode, "m_sd", "stage34_pool")
            raise AssertionError("Expected ValueError for meta JSON blinded_variable mismatch")
        except ValueError:
            pass

        prod_bad_meta_rf = _make_unit_dp("dp_bad_meta_rf", "m_sd", "stage34_pool", meta_rf="none")
        try:
            dpv2.load_data_product(prod_bad_meta_rf, "m_sd", "stage34_pool")
            raise AssertionError("Expected ValueError for meta JSON data_row_filter mismatch")
        except ValueError:
            pass

        # Missing Arrow data_row_filter metadata must raise ValueError
        prod_no_arrow_rf = _make_unit_dp("dp_no_arrow_rf", "m_sd", None, meta_rf="stage34_pool")
        try:
            dpv2.load_data_product(prod_no_arrow_rf, "m_sd", "stage34_pool")
            raise AssertionError("Expected ValueError for missing Arrow data_row_filter metadata")
        except ValueError:
            pass

        # Missing Arrow blinded_variable metadata must raise ValueError
        prod_no_arrow_var = _make_unit_dp("dp_no_arrow_var", "m_sd", "stage34_pool", arrow_mode="")
        try:
            dpv2.load_data_product(prod_no_arrow_var, "m_sd", "stage34_pool")
            raise AssertionError("Expected ValueError for missing Arrow blinded_variable metadata")
        except ValueError:
            pass

        # Poisoned Pass window row must raise AssertionError
        df_bad = df_ok.copy()
        df_bad.loc[0, "fit_m_sd"] = 85.0
        df_bad.loc[0, "ak8_0_m_sd"] = 85.0
        prod_poison = _make_unit_dp("dp_poison", "m_sd", "stage34_pool", frame=df_bad)
        try:
            dpv2.load_data_product(prod_poison, "m_sd", "stage34_pool")
            raise AssertionError("Expected AssertionError for poisoned window")
        except AssertionError:
            pass

    return {"static_access": static_res, "retry_and_blinding_unit_tests": "PASSED"}


def _open_uproot_with_fallback(lfn: str, is_mc: bool):
    redirs = MC_REDIRECTORS if is_mc else DATA_REDIRECTORS
    last_err = None
    for redir in redirs:
        url = f"{redir}{lfn}"
        try:
            return url, uproot.open(url, timeout=90)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"uproot failed for {lfn}: {last_err}")


def _dphi_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs((a - b + np.pi) % (2.0 * np.pi) - np.pi)


def _pair_mass(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2) -> float:
    px = pt1 * math.cos(phi1) + pt2 * math.cos(phi2)
    py = pt1 * math.sin(phi1) + pt2 * math.sin(phi2)
    pz = pt1 * math.sinh(eta1) + pt2 * math.sinh(eta2)
    e1 = math.sqrt(max((pt1 * math.cosh(eta1)) ** 2 + m1 * m1, 0.0))
    e2 = math.sqrt(max((pt2 * math.cosh(eta2)) ** 2 + m2 * m2, 0.0))
    e = e1 + e2
    return float(math.sqrt(max(e * e - (px * px + py * py + pz * pz), 0.0)))


def _tri_mass(p1, p2, p3) -> float:
    px = sum(p[0] * math.cos(p[2]) for p in (p1, p2, p3))
    py = sum(p[0] * math.sin(p[2]) for p in (p1, p2, p3))
    pz = sum(p[0] * math.sinh(p[1]) for p in (p1, p2, p3))
    e = sum(math.sqrt(max((p[0] * math.cosh(p[1])) ** 2 + p[3] ** 2, 0.0)) for p in (p1, p2, p3))
    return float(math.sqrt(max(e * e - (px * px + py * py + pz * pz), 0.0)))


def _recover_rho_bisect(jec_ak4, area, eta, phi, raw_pt, stored_jec) -> tuple[float | None, bool]:
    """Independent bisection for rho with carrying-jet sensitivity and multi-jet agreement check.

    Returns (rho, consensus_skipped). When carrying jets disagree (rare bin-edge consensus fallback),
    returns (None, True) so the caller can count consensus-skipped events separately.
    """
    carrying: list[tuple[float, float, float, float, float]] = []
    for a, e, p, r, s in zip(area, eta, phi, raw_pt, stored_jec):
        if r <= 0 or s <= 1e-3:
            continue
        v_lo = float(jec_ak4.evaluate(a, e, p, r, 0.0))
        v_hi = float(jec_ak4.evaluate(a, e, p, r, 70.0))
        if (v_lo - v_hi) > 1e-4 * s:
            carrying.append((a, e, p, r, s))
    if not carrying:
        return None, False

    rho = None
    for a, e, p, r, s in carrying:
        f_lo = float(jec_ak4.evaluate(a, e, p, r, 0.0)) - s
        f_hi = float(jec_ak4.evaluate(a, e, p, r, 70.0)) - s
        if f_lo >= 0.0 and f_hi <= 0.0 and f_lo > f_hi:
            lo, hi = -0.5, 70.5
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                r_eval = min(max(mid, 0.0), 70.0)
                fm = float(jec_ak4.evaluate(a, e, p, r, r_eval)) - s
                if fm > 0:
                    lo = mid
                else:
                    hi = mid
            rho = float(min(max(0.5 * (lo + hi), 0.0), 70.0))
            break

    if rho is None:
        return None, True

    for a, e, p, r, s in carrying:
        lower = float(jec_ak4.evaluate(a, e, p, r, min(rho + 1.0, 70.0)))
        upper = float(jec_ak4.evaluate(a, e, p, r, max(rho - 1.0, 0.0)))
        if not (lower - 1e-6 <= s <= upper + 1e-6):
            return None, True
    return rho, False


def _pu_lookup(edges: np.ndarray, vals: np.ndarray, x: float) -> float:
    idx = int(np.searchsorted(edges, x, side="right")) - 1
    if x == edges[-1]:
        idx = len(vals) - 1
    if 0 <= idx < len(vals):
        return float(vals[idx])
    return 0.0


def _independent_gen_row(pdg, sf, mom, pt, eta, phi) -> tuple[int, int]:
    """Independent scalar GEN classification from REQUIREMENTS.md & gen_study."""
    is_hp = (sf & (1 << 7)) != 0
    m_apid = np.where(mom >= 0, np.abs(pdg[np.maximum(mom, 0)]), 0)
    apid = np.abs(pdg)
    from_boson = is_hp & ((m_apid == 23) | (m_apid == 24) | (m_apid == 25))
    n_emu = int(np.sum(from_boson & ((apid == 11) | (apid == 13))))
    n_tau = int(np.sum(from_boson & (apid == 15)))
    n_nu_z = int(np.sum(is_hp & (m_apid == 23) & ((apid == 12) | (apid == 14) | (apid == 16))))
    has_znunu = n_nu_z >= 2

    if n_emu == 0 and n_tau == 0 and not has_znunu:
        mb = 0
    elif n_emu == 0 and n_tau == 0 and has_znunu:
        mb = 1
    elif n_emu == 1 and n_tau == 0:
        mb = 2
    elif n_emu == 0 and n_tau == 1:
        mb = 3
    elif n_emu == 2 and n_tau == 0:
        mb = 4
    elif n_emu == 1 and n_tau == 1:
        mb = 5
    elif n_emu == 0 and n_tau == 2:
        mb = 6
    else:
        mb = 7

    if mb == 1:
        return 5, mb
    if mb == 2:
        return 6, mb
    if mb == 3:
        return 7, mb
    if mb != 0:
        return 8, mb

    is_q = is_hp & ((m_apid == 23) | (m_apid == 24)) & (apid >= 1) & (apid <= 5)
    q_idx = np.flatnonzero(is_q)[:10]
    q_mom = mom[q_idx]
    n_mg = 0
    n_rs = 0
    for mv in np.unique(q_mom[q_mom >= 0]):
        pos = q_idx[q_mom == mv]
        if len(pos) < 2:
            continue
        p1, p2 = int(pos[0]), int(pos[1])
        dphi = (float(phi[p1]) - float(phi[p2]) + math.pi) % (2.0 * math.pi) - math.pi
        drqq = math.hypot(float(eta[p1]) - float(eta[p2]), dphi)
        px = float(pt[p1]) * math.cos(float(phi[p1])) + float(pt[p2]) * math.cos(float(phi[p2]))
        py = float(pt[p1]) * math.sin(float(phi[p1])) + float(pt[p2]) * math.sin(float(phi[p2]))
        vpt = math.hypot(px, py)
        veta = 0.5 * (float(eta[p1]) + float(eta[p2]))
        if vpt > 175.0 and abs(veta) < 2.5 and drqq < 0.8:
            n_mg += 1
        elif pt[p1] > 20.0 and pt[p2] > 20.0 and abs(eta[p1]) < 2.5 and abs(eta[p2]) < 2.5:
            n_rs += 1
    if n_mg >= 3:
        dc = 0
    elif n_mg == 2 and n_rs >= 1:
        dc = 1
    elif n_mg == 2 and n_rs == 0:
        dc = 2
    elif n_mg == 1 and n_rs >= 1:
        dc = 3
    else:
        dc = 4
    return dc, mb


def _verify_sample_provenance(
    sample_name: str,
    df: pd.DataFrame,
    lfn: str,
    is_mc: bool,
    max_events: int,
    jec_ak4,
    jec_ak4_l1,
    jec_ak8,
    jec_ak8_l1,
    jms_val: float,
) -> dict:
    # 1. Exhaustive column classification check
    actual_cols = set(df.columns)
    expected_cols = set(COLUMN_CLASSIFICATION.keys())
    missing_cols = sorted(expected_cols - actual_cols)
    extra_cols = sorted(actual_cols - expected_cols)
    assert not missing_cols and not extra_cols, (
        f"{sample_name} column mismatch! missing={missing_cols}, extra={extra_cols}"
    )

    # 2. Open raw ROOT file with uproot (no coffea)
    url, rf = _open_uproot_with_fallback(lfn, is_mc=is_mc)
    tree = rf["Events"]

    branches = [
        "run",
        "luminosityBlock",
        "event",
        "ScoutingMET_pt",
        "ScoutingMET_phi",
        "ScoutingFatPFJetRecluster_pt",
        "ScoutingFatPFJetRecluster_eta",
        "ScoutingFatPFJetRecluster_phi",
        "ScoutingFatPFJetRecluster_mass",
        "ScoutingFatPFJetRecluster_msoftdrop",
        "ScoutingFatPFJetRecluster_area",
        "ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrGeneric",
        "ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrGenericW2p",
        "ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrGenericX2p",
        "ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrResonance",
        *(f"ScoutingFatPFJetRecluster_scoutGlobalParT_prob_{p}" for p in PAR_T_PROBS),
        *(f"ScoutingFatPFJetRecluster_{s}" for s in SUBSTRUCT),
        "ScoutingPFJetRecluster2_pt",
        "ScoutingPFJetRecluster2_eta",
        "ScoutingPFJetRecluster2_phi",
        "ScoutingPFJetRecluster2_mass",
        "ScoutingPFJetRecluster2_rawFactor",
        "ScoutingPFJetRecluster2_area",
        "ScoutingPFJetRecluster2_muEF",
        "ScoutingPFJetRecluster2_chEmEF",
        "ScoutingPFJetRecluster2_neEmEF",
        *(f"ScoutingPFJetRecluster2_scoutUParT_{p}" for p in UPART_AK4_PROBS),
    ]
    if is_mc:
        branches.extend(
            [
                "genWeight",
                "Pileup_nTrueInt",
                "GenPart_pdgId",
                "GenPart_statusFlags",
                "GenPart_genPartIdxMother",
                "GenPart_pt",
                "GenPart_eta",
                "GenPart_phi",
            ]
        )

    raw = tree.arrays(branches, entry_stop=max_events, library="np")
    rf.close()

    # Map (run, ls, event) -> raw entry index
    raw_map: dict[tuple[int, int, int], int] = {}
    for idx_r, (r_i, l_i, e_i) in enumerate(zip(raw["run"], raw["luminosityBlock"], raw["event"])):
        k = (int(r_i), int(l_i), int(e_i))
        raw_map[k] = idx_r

    n_rows = len(df)
    assert n_rows > 0, f"{sample_name} has 0 rows!"
    row_to_raw = np.empty(n_rows, dtype=np.int64)
    for i, (r_i, l_i, e_i) in enumerate(zip(df["run"], df["luminosityBlock"], df["event"])):
        key = (int(r_i), int(l_i), int(e_i))
        assert key in raw_map, f"Missing raw event {key} in {sample_name}"
        row_to_raw[i] = raw_map[key]

    # Bookkeeping parity
    assert np.array_equal(df["fold"].to_numpy(dtype=np.int8), (df["event"].to_numpy(dtype=np.uint64) % np.uint64(5)).astype(np.int8))
    if is_mc:
        assert np.array_equal(df["gen_weight_raw"].to_numpy(dtype=np.float64), raw["genWeight"][row_to_raw].astype(np.float64))
        smeta = json.loads((META_DIR / f"{sample_name}.json").read_text())
        from vvv.processors.metadata import PU_EDGES

        pu_nom_arr = np.asarray(smeta["pileup_weights"]["nominal"], dtype=np.float64)
        pu_up_arr = np.asarray(smeta["pileup_weights"]["up"], dtype=np.float64)
        pu_dn_arr = np.asarray(smeta["pileup_weights"]["down"], dtype=np.float64)
        mu_nom = float(smeta["pileup_mean"]["nominal"])
        mu_up = float(smeta["pileup_mean"]["up"])
        mu_dn = float(smeta["pileup_mean"]["down"])
        exp_pu_nom = np.array(
            [_pu_lookup(PU_EDGES, pu_nom_arr, float(x)) / mu_nom for x in raw["Pileup_nTrueInt"][row_to_raw]],
            dtype=np.float32,
        )
        exp_pu_up = np.array(
            [_pu_lookup(PU_EDGES, pu_up_arr, float(x)) / mu_up for x in raw["Pileup_nTrueInt"][row_to_raw]],
            dtype=np.float32,
        )
        exp_pu_dn = np.array(
            [_pu_lookup(PU_EDGES, pu_dn_arr, float(x)) / mu_dn for x in raw["Pileup_nTrueInt"][row_to_raw]],
            dtype=np.float32,
        )
        assert np.allclose(df["pu_weight_nom"].to_numpy(), exp_pu_nom, rtol=1e-6, atol=1e-7)
        exp_rup = np.where(exp_pu_nom > 0, exp_pu_up / exp_pu_nom, 0.0).astype(np.float32)
        exp_rdn = np.where(exp_pu_nom > 0, exp_pu_dn / exp_pu_nom, 0.0).astype(np.float32)
        assert np.allclose(df["pu_ratio_up"].to_numpy(), exp_rup, rtol=1e-6, atol=1e-7)
        assert np.allclose(df["pu_ratio_down"].to_numpy(), exp_rdn, rtol=1e-6, atol=1e-7)
        assert np.allclose(
            df["gen_weight_pu"].to_numpy(dtype=np.float64),
            df["gen_weight_raw"].to_numpy(dtype=np.float64) * df["pu_weight_nom"].to_numpy(dtype=np.float64),
            rtol=1e-6,
        )
    else:
        assert np.all(df["gen_weight_raw"].to_numpy() == 1.0)
        assert np.all(df["pu_weight_nom"].to_numpy() == 1.0)
        assert np.all(df["gen_weight_pu"].to_numpy() == 1.0)

    # Row-by-row raw-unmodified, corrected, and independent derived checks
    max_raw_unmod_diff = 0.0
    max_tau2_diff = 0.0
    max_eta_phi_diff = 0.0
    max_mreg_diff = 0.0
    max_ak8_pt_rel_diff = 0.0
    max_ak8_msd_rel_diff = 0.0
    max_ak4_data_rel_diff = 0.0
    max_met_diff = 0.0
    n_full_derived_checked = 0
    n_gen_checked = 0
    n_rho_checked = 0
    n_rho_consensus_skipped = 0

    raw_ak8_prob_branches = {p: raw[f"ScoutingFatPFJetRecluster_scoutGlobalParT_prob_{p}"] for p in PAR_T_PROBS}
    raw_ak8_sub_branches = {s: raw[f"ScoutingFatPFJetRecluster_{s}"] for s in SUBSTRUCT}
    raw_ak8_mcorr_branches = {
        "m_reg_gen": raw["ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrGeneric"],
        "m_reg_w2p": raw["ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrGenericW2p"],
        "m_reg_x2p": raw["ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrGenericX2p"],
        "m_reg_res": raw["ScoutingFatPFJetRecluster_scoutGlobalParT_massCorrResonance"],
    }
    raw_ak4_upart_branches = {p: raw[f"ScoutingPFJetRecluster2_scoutUParT_{p}"] for p in UPART_AK4_PROBS}

    rows_dicts = df.to_dict(orient="records")
    for i, row in enumerate(rows_dicts):
        re = int(row_to_raw[i])
        n_raw_8 = len(raw["ScoutingFatPFJetRecluster_pt"][re])
        n_raw_4 = len(raw["ScoutingPFJetRecluster2_pt"][re])

        # Raw index uniqueness & validity for AK8 and AK4
        seen8: set[int] = set()
        for k in range(4):
            ridx = int(row[f"ak8_{k}_raw_idx"])
            pt_k = float(row[f"ak8_{k}_pt"])
            if pt_k <= 0.0:
                assert ridx == -1, f"Padded AK8 slot {k} has raw_idx={ridx}"
                for s in SUBSTRUCT:
                    assert np.isnan(row[f"ak8_{k}_{s}"])
                for p in PAR_T_PROBS:
                    assert row[f"ak8_{k}_prob_{p}"] == 0.0
                continue

            assert 0 <= ridx < n_raw_8 and ridx not in seen8
            seen8.add(ridx)

            # Raw-unmodified bit-for-bit
            for p in PAR_T_PROBS:
                rv = np.float32(raw_ak8_prob_branches[p][re][ridx])
                sv = np.float32(row[f"ak8_{k}_prob_{p}"])
                assert np.array_equal(sv, rv, equal_nan=True), f"AK8 {p} mismatch on {sample_name} row {i}"
                max_raw_unmod_diff = max(max_raw_unmod_diff, abs(float(sv) - float(rv)))
            for s in SUBSTRUCT:
                rv = np.float32(raw_ak8_sub_branches[s][re][ridx])
                sv = np.float32(row[f"ak8_{k}_{s}"])
                assert np.array_equal(sv, rv, equal_nan=True), f"AK8 {s} mismatch on {sample_name} row {i}: {sv} vs {rv}"
                diff = abs(float(sv) - float(rv))
                max_raw_unmod_diff = max(max_raw_unmod_diff, diff)
                if s == "tau2":
                    max_tau2_diff = max(max_tau2_diff, diff)

            # Corrected eta/phi bit-for-bit (n_id==0 => no lepton subtraction)
            for c_ep, r_br in (("eta", "ScoutingFatPFJetRecluster_eta"), ("phi", "ScoutingFatPFJetRecluster_phi")):
                rv = np.float32(raw[r_br][re][ridx])
                sv = np.float32(row[f"ak8_{k}_{c_ep}"])
                assert np.array_equal(sv, rv, equal_nan=True), f"AK8 {c_ep} mismatch"
                max_eta_phi_diff = max(max_eta_phi_diff, abs(float(sv) - float(rv)))

            # Corrected m_reg_* = float32(mass * massCorr*) bit-for-bit
            mass_f32 = np.float32(row[f"ak8_{k}_mass"])
            for mcol, r_arr in raw_ak8_mcorr_branches.items():
                corr_f32 = np.float32(r_arr[re][ridx])
                exp_mreg = np.float32(mass_f32 * corr_f32)
                sv_mreg = np.float32(row[f"ak8_{k}_{mcol}"])
                assert np.array_equal(sv_mreg, exp_mreg, equal_nan=True), f"m_reg {mcol} mismatch"
                max_mreg_diff = max(max_mreg_diff, abs(float(sv_mreg) - float(exp_mreg)))

            # Corrected pT / mass consistency
            raw_pt8 = float(raw["ScoutingFatPFJetRecluster_pt"][re][ridx])
            raw_m8 = float(raw["ScoutingFatPFJetRecluster_mass"][re][ridx])
            if raw_pt8 > 0 and raw_m8 > 0:
                rel = abs((float(row[f"ak8_{k}_pt"]) / raw_pt8) - (float(row[f"ak8_{k}_mass"]) / raw_m8)) / (
                    float(row[f"ak8_{k}_pt"]) / raw_pt8
                )
                assert rel < 1e-5, f"AK8 pt/mass scale mismatch: {rel}"

        seen4: set[int] = set()
        for j in range(10):
            ridx = int(row[f"ak4_{j}_raw_idx"])
            pt_j = float(row[f"ak4_{j}_pt"])
            if pt_j <= 0.0:
                assert ridx == -1
                for p in UPART_AK4_PROBS:
                    assert row[f"ak4_{j}_{p}"] == 0.0
                continue

            assert 0 <= ridx < n_raw_4 and ridx not in seen4
            seen4.add(ridx)

            for p in UPART_AK4_PROBS:
                rv = np.float32(raw_ak4_upart_branches[p][re][ridx])
                sv = np.float32(row[f"ak4_{j}_{p}"])
                assert np.array_equal(sv, rv, equal_nan=True), f"AK4 {p} mismatch"
                max_raw_unmod_diff = max(max_raw_unmod_diff, abs(float(sv) - float(rv)))

            for c_ep, r_br in (("eta", "ScoutingPFJetRecluster2_eta"), ("phi", "ScoutingPFJetRecluster2_phi")):
                rv = np.float32(raw[r_br][re][ridx])
                sv = np.float32(row[f"ak4_{j}_{c_ep}"])
                assert np.array_equal(sv, rv, equal_nan=True), f"AK4 {c_ep} mismatch"
                max_eta_phi_diff = max(max_eta_phi_diff, abs(float(sv) - float(rv)))

            raw_pt4 = float(raw["ScoutingPFJetRecluster2_pt"][re][ridx])
            raw_m4 = float(raw["ScoutingPFJetRecluster2_mass"][re][ridx])
            if not is_mc:
                rd_pt = abs(pt_j - raw_pt4) / max(raw_pt4, 1e-6)
                rd_m = abs(float(row[f"ak4_{j}_mass"]) - raw_m4) / max(raw_m4, 1e-6)
                assert rd_pt < 1e-5 and rd_m < 1e-5, f"Data AK4 pt/mass diff: {rd_pt}, {rd_m}"
                max_ak4_data_rel_diff = max(max_ak4_data_rel_diff, rd_pt, rd_m)
            elif raw_pt4 > 0 and raw_m4 > 0:
                rel = abs((pt_j / raw_pt4) - (float(row[f"ak4_{j}_mass"]) / raw_m4)) / (pt_j / raw_pt4)
                assert rel < 1e-5, f"MC AK4 pt/mass scale mismatch: {rel}"

        # Independent JEC/L1FastJet/Type-1 MET check (using bisected rho; Data has no JER, MC has JMS on m_sd)
        raw4_pt_all = raw["ScoutingPFJetRecluster2_pt"][re][:30]
        raw4_rf_all = raw["ScoutingPFJetRecluster2_rawFactor"][re][:30]
        raw4_keep = raw4_pt_all * (1.0 - raw4_rf_all) >= 19.9
        raw4_pt = raw4_pt_all[raw4_keep].astype(np.float64)
        raw4_rf = raw4_rf_all[raw4_keep].astype(np.float64)
        raw4_eta = raw["ScoutingPFJetRecluster2_eta"][re][:30][raw4_keep].astype(np.float64)
        raw4_phi = raw["ScoutingPFJetRecluster2_phi"][re][:30][raw4_keep].astype(np.float64)
        raw4_area = raw["ScoutingPFJetRecluster2_area"][re][:30][raw4_keep].astype(np.float64)
        raw4_rawpt = raw4_pt * (1.0 - raw4_rf)
        raw4_stored = 1.0 / (1.0 - raw4_rf)
        rho, consensus_skipped = _recover_rho_bisect(jec_ak4, raw4_area, raw4_eta, raw4_phi, raw4_rawpt, raw4_stored)
        if consensus_skipped:
            n_rho_consensus_skipped += 1
        if rho is not None:
            n_rho_checked += 1
            for k in range(4):
                ridx = int(row[f"ak8_{k}_raw_idx"])
                if ridx < 0:
                    continue
                a8 = float(raw["ScoutingFatPFJetRecluster_area"][re][ridx])
                e8 = float(raw["ScoutingFatPFJetRecluster_eta"][re][ridx])
                p8 = float(raw["ScoutingFatPFJetRecluster_phi"][re][ridx])
                pt8_r = float(raw["ScoutingFatPFJetRecluster_pt"][re][ridx])
                msd8_r = float(raw["ScoutingFatPFJetRecluster_msoftdrop"][re][ridx])
                j8 = float(jec_ak8.evaluate(a8, e8, p8, pt8_r, rho))
                l1_8 = float(jec_ak8_l1.evaluate(a8, e8, p8, pt8_r, rho))
                if not is_mc:
                    rel_pt = abs(float(row[f"ak8_{k}_pt"]) - pt8_r * j8) / max(pt8_r * j8, 1e-6)
                    assert rel_pt < 5e-4, f"AK8 Data JEC pt check failed: {rel_pt}"
                    max_ak8_pt_rel_diff = max(max_ak8_pt_rel_diff, rel_pt)
                    if msd8_r > 0:
                        exp_msd = msd8_r * (j8 / l1_8)
                        rel_msd = abs(float(row[f"ak8_{k}_m_sd"]) - exp_msd) / max(exp_msd, 1e-6)
                        assert rel_msd < 5e-4, f"AK8 Data m_sd check failed: {rel_msd}"
                        max_ak8_msd_rel_diff = max(max_ak8_msd_rel_diff, rel_msd)
                else:
                    if msd8_r > 0 and pt8_r > 0:
                        # For MC nominal: JMR=0.8868 (<1 => width=0), so m_sd = raw_msd * (pt_corr / raw_pt / l1_8) * JMS
                        exp_msd_mc = msd8_r * (float(row[f"ak8_{k}_pt"]) / pt8_r / l1_8) * jms_val
                        rel_msd_mc = abs(float(row[f"ak8_{k}_m_sd"]) - exp_msd_mc) / max(exp_msd_mc, 1e-6)
                        assert rel_msd_mc < 5e-4, f"AK8 MC m_sd check failed: {rel_msd_mc}"
                        max_ak8_msd_rel_diff = max(max_ak8_msd_rel_diff, rel_msd_mc)

            if not is_mc:
                raw4_muef = raw["ScoutingPFJetRecluster2_muEF"][re][:30][raw4_keep].astype(np.float64)
                raw4_emf = (
                    raw["ScoutingPFJetRecluster2_chEmEF"][re][:30][raw4_keep].astype(np.float64)
                    + raw["ScoutingPFJetRecluster2_neEmEF"][re][:30][raw4_keep].astype(np.float64)
                )
                l1_4 = np.array(
                    [float(jec_ak4_l1.evaluate(a, e, p, r, rho)) for a, e, p, r in zip(raw4_area, raw4_eta, raw4_phi, raw4_rawpt)],
                    dtype=np.float64,
                )
                nomu = raw4_rawpt * (1.0 - raw4_muef)
                t1_mask = (raw4_rawpt > 0.0) & (nomu * raw4_stored > 15.0) & (raw4_emf < 0.9)
                shift = np.where(t1_mask, nomu * (raw4_stored - l1_4), 0.0)
                rm_pt = float(raw["ScoutingMET_pt"][re])
                rm_phi = float(raw["ScoutingMET_phi"][re])
                mpx = rm_pt * math.cos(rm_phi) - float(np.sum(shift * np.cos(raw4_phi)))
                mpy = rm_pt * math.sin(rm_phi) - float(np.sum(shift * np.sin(raw4_phi)))
                exp_met_pt = math.hypot(mpx, mpy)
                met_diff = abs(exp_met_pt - float(row["met_pt"]))
                assert met_diff < 5e-2, f"Data Type-1 MET check failed: {met_diff}"
                max_met_diff = max(max_met_diff, met_diff)

        # Independent GEN decay classification check on MC www
        if is_mc and sample_name == "www":
            dc, mb = _independent_gen_row(
                raw["GenPart_pdgId"][re],
                raw["GenPart_statusFlags"][re],
                raw["GenPart_genPartIdxMother"][re],
                raw["GenPart_pt"][re],
                raw["GenPart_eta"][re],
                raw["GenPart_phi"][re],
            )
            assert int(row["gen_decay_class"]) == dc and int(row["gen_mult_bucket"]) == mb
            n_gen_checked += 1

        # Independent derived-column verification (exact for all rows with n_ak8 <= 4 and n_ak4_all <= 10)
        assert int(row["n_lep_veto_legacy"]) == 0
        if int(row["n_ak8"]) <= 4 and int(row["n_ak4_all"]) <= 10:
            n_full_derived_checked += 1
            n8 = int(row["n_ak8"])
            n4 = int(row["n_ak4_all"])

            ak8_list = [
                {
                    "pt": float(row[f"ak8_{k}_pt"]),
                    "eta": float(row[f"ak8_{k}_eta"]),
                    "phi": float(row[f"ak8_{k}_phi"]),
                    "mass": float(row[f"ak8_{k}_mass"]),
                    "m_sd": float(row[f"ak8_{k}_m_sd"]),
                    "m_reg_w2p": float(row[f"ak8_{k}_m_reg_w2p"]),
                    "m_reg_gen": float(row[f"ak8_{k}_m_reg_gen"]),
                }
                for k in range(n8)
            ]
            for k in range(n8):
                num = sum(float(row[f"ak8_{k}_prob_{p}"]) for p in ("Xud", "Xcs", "Xqq", "Xbb", "Xcc", "Xss"))
                den = num + float(row[f"ak8_{k}_prob_QCD"])
                vsc_k = num / den if den > 0 else 0.0
                assert abs(vsc_k - float(row[f"ak8_{k}_vsc"])) < 1e-6
                ak8_list[k]["vsc"] = vsc_k
                ak8_list[k]["slot"] = k

            ak4_list = []
            for j in range(n4):
                pb = sum(float(row[f"ak4_{j}_{p}"]) for p in ("probb", "probbb", "probleptonicB"))
                pq = float(row[f"ak4_{j}_probuds"]) + float(row[f"ak4_{j}_probc"])
                pg = float(row[f"ak4_{j}_probg"])
                den_qg = pq + pg
                qg = pq / den_qg if den_qg > 0 else 0.0
                ptot = pb + den_qg
                bv = pb / ptot if ptot > 0 else 1.0
                ak4_list.append(
                    {
                        "pt": float(row[f"ak4_{j}_pt"]),
                        "eta": float(row[f"ak4_{j}_eta"]),
                        "phi": float(row[f"ak4_{j}_phi"]),
                        "mass": float(row[f"ak4_{j}_mass"]),
                        "pass": (qg >= 0.50) and (bv < 0.50),
                    }
                )

            ak8_cand_list = []
            for k in range(n8):
                a8 = ak8_list[k]
                near_pass = 0
                near_all = []
                for a4 in ak4_list:
                    dr = math.hypot(a8["eta"] - a4["eta"], float(_dphi_np(a8["phi"], a4["phi"])))
                    if dr < 0.8:
                        near_all.append(a4)
                        if a4["pass"]:
                            near_pass += 1
                assert near_pass == int(row[f"ak8_{k}_n_near_ak4_pass"])
                if len(near_all) >= 2:
                    m_near = _pair_mass(
                        near_all[0]["pt"], near_all[0]["eta"], near_all[0]["phi"], near_all[0]["mass"],
                        near_all[1]["pt"], near_all[1]["eta"], near_all[1]["phi"], near_all[1]["mass"],
                    )
                    assert abs(m_near - float(row[f"ak8_{k}_near_ak4_mjj"])) <= max(2e-2, 2e-4 * abs(m_near))
                else:
                    assert np.isnan(row[f"ak8_{k}_near_ak4_mjj"])
                sw = 1 if (a8["vsc"] < 0.10 and near_pass >= 2) else 0
                assert sw == int(row[f"ak8_{k}_switched"])
                if sw == 0:
                    ak8_cand_list.append(a8)

            assert len(ak8_cand_list) == int(row["n_ak8_cand"])
            assert sum(1 for a in ak8_list if a["vsc"] >= 0.10) == int(row["n_ak8_pass"])

            ak4_avail_list = []
            for j, a4 in enumerate(ak4_list):
                if not ak8_cand_list:
                    avail = 1
                else:
                    mdr = min(
                        math.hypot(a4["eta"] - a8["eta"], float(_dphi_np(a4["phi"], a8["phi"])))
                        for a8 in ak8_cand_list
                    )
                    avail = 1 if mdr > 0.8 else 0
                assert avail == int(row[f"ak4_{j}_is_avail"])
                if avail:
                    ak4_avail_list.append(a4)

            assert len(ak4_avail_list) == int(row["n_ak4_avail"])
            assert sum(1 for a in ak4_avail_list if a["pass"]) == int(row["n_ak4_avail_pass"])

            # Best mjj near 84
            def _best_jj(jlist):
                best_pair = None
                best_diff = 1e18
                sub = jlist[:8]
                for u in range(len(sub)):
                    for v in range(u + 1, len(sub)):
                        mjj = _pair_mass(
                            sub[u]["pt"], sub[u]["eta"], sub[u]["phi"], sub[u]["mass"],
                            sub[v]["pt"], sub[v]["eta"], sub[v]["phi"], sub[v]["mass"],
                        )
                        if abs(mjj - 84.0) < best_diff:
                            best_diff = abs(mjj - 84.0)
                            # Compute 4-vector sum
                            px = sub[u]["pt"] * math.cos(sub[u]["phi"]) + sub[v]["pt"] * math.cos(sub[v]["phi"])
                            py = sub[u]["pt"] * math.sin(sub[u]["phi"]) + sub[v]["pt"] * math.sin(sub[v]["phi"])
                            pz = sub[u]["pt"] * math.sinh(sub[u]["eta"]) + sub[v]["pt"] * math.sinh(sub[v]["eta"])
                            e1 = math.sqrt(max((sub[u]["pt"] * math.cosh(sub[u]["eta"])) ** 2 + sub[u]["mass"] ** 2, 0.0))
                            e2 = math.sqrt(max((sub[v]["pt"] * math.cosh(sub[v]["eta"])) ** 2 + sub[v]["mass"] ** 2, 0.0))
                            e = e1 + e2
                            pt_sum = math.hypot(px, py)
                            eta_sum = math.asinh(pz / pt_sum) if pt_sum > 0 else 0.0
                            phi_sum = math.atan2(py, px)
                            best_pair = (pt_sum, eta_sum, phi_sum, mjj)
                return best_pair

            b_all = _best_jj(ak4_list)
            if b_all is None:
                assert np.isnan(row["m_jj_all_near84"])
            else:
                assert abs(b_all[3] - float(row["m_jj_all_near84"])) <= max(2e-2, 2e-4 * abs(b_all[3]))

            b_av = _best_jj(ak4_avail_list)
            if b_av is None:
                assert np.isnan(row["m_jj_avail_near84"])
            else:
                assert abs(b_av[3] - float(row["m_jj_avail_near84"])) <= max(2e-2, 2e-4 * abs(b_av[3]))

            # m_vv_top2 and m_vvv_cand from ak8_cand
            nc = len(ak8_cand_list)
            na = len(ak4_avail_list)
            if nc >= 2:
                exp_mvv = _pair_mass(
                    ak8_cand_list[0]["pt"], ak8_cand_list[0]["eta"], ak8_cand_list[0]["phi"], ak8_cand_list[0]["mass"],
                    ak8_cand_list[1]["pt"], ak8_cand_list[1]["eta"], ak8_cand_list[1]["phi"], ak8_cand_list[1]["mass"],
                )
                assert abs(exp_mvv - float(row["m_vv_top2"])) <= max(5e-2, 2e-4 * abs(exp_mvv))
            elif nc == 1 and na >= 2:
                exp_mvv = _pair_mass(
                    ak8_cand_list[0]["pt"], ak8_cand_list[0]["eta"], ak8_cand_list[0]["phi"], ak8_cand_list[0]["mass"],
                    b_av[0], b_av[1], b_av[2], b_av[3],
                )
                assert abs(exp_mvv - float(row["m_vv_top2"])) <= max(5e-2, 2e-4 * abs(exp_mvv))
            else:
                assert np.isnan(row["m_vv_top2"])

            if nc >= 3:
                exp_mvvv = _tri_mass(
                    (ak8_cand_list[0]["pt"], ak8_cand_list[0]["eta"], ak8_cand_list[0]["phi"], ak8_cand_list[0]["mass"]),
                    (ak8_cand_list[1]["pt"], ak8_cand_list[1]["eta"], ak8_cand_list[1]["phi"], ak8_cand_list[1]["mass"]),
                    (ak8_cand_list[2]["pt"], ak8_cand_list[2]["eta"], ak8_cand_list[2]["phi"], ak8_cand_list[2]["mass"]),
                )
                assert abs(exp_mvvv - float(row["m_vvv_cand"])) <= max(5e-2, 2e-4 * abs(exp_mvvv))
            elif nc == 2 and na >= 2:
                exp_mvvv = _tri_mass(
                    (ak8_cand_list[0]["pt"], ak8_cand_list[0]["eta"], ak8_cand_list[0]["phi"], ak8_cand_list[0]["mass"]),
                    (ak8_cand_list[1]["pt"], ak8_cand_list[1]["eta"], ak8_cand_list[1]["phi"], ak8_cand_list[1]["mass"]),
                    b_av,
                )
                assert abs(exp_mvvv - float(row["m_vvv_cand"])) <= max(5e-2, 2e-4 * abs(exp_mvvv))
            else:
                assert np.isnan(row["m_vvv_cand"])

            # HT, dphi, had_met, channel_id_uni
            exp_ht8 = sum(a["pt"] for a in ak8_list)
            exp_ht4 = sum(a["pt"] for a in ak4_list)
            assert abs(exp_ht8 - float(row["ht_ak8"])) <= max(5e-2, 1e-5 * abs(exp_ht8))
            assert abs(exp_ht4 - float(row["ht_ak4"])) <= max(5e-2, 1e-5 * abs(exp_ht4))
            assert abs((exp_ht8 + exp_ht4) - float(row["ht_total"])) <= max(5e-2, 1e-5 * abs(exp_ht8 + exp_ht4))

            met_pt = float(row["met_pt"])
            met_phi = float(row["met_phi"])
            exp_dphi8 = min(_dphi_np(a["phi"], met_phi) for a in ak8_list) if ak8_list else 9.9
            exp_dphi4 = min(_dphi_np(a["phi"], met_phi) for a in ak4_list) if ak4_list else 9.9
            assert abs(exp_dphi8 - float(row["min_dphi_met_ak8"])) <= 1e-5
            assert abs(exp_dphi4 - float(row["min_dphi_met_ak4"])) <= 1e-5

            max_tau = max(
                sum(float(row[f"ak8_{k}_prob_{t}"]) for t in ("Xtauhtauh", "Xtauhtaum", "Xtauhtaue"))
                for k in range(n8)
            )
            assert abs(max_tau - float(row["max_ak8_tau_prob"])) <= 1e-6

            had_met = 1 if (1 <= nc <= 2 and met_pt >= 150.0 and exp_dphi4 >= 0.5 and max_tau < 0.05) else 0
            assert had_met == int(row["had_met_guarded"])

            if nc >= 3:
                ch = 0
            elif had_met:
                ch = 1
            elif nc == 2 and na >= 2:
                ch = 2
            elif nc == 2 and na < 2:
                ch = 3
            elif nc == 1 and na >= 2:
                ch = 4
            else:
                ch = 5
            assert ch == int(row["channel_id_uni"])

            # Fit jet from ak8_cand
            if nc >= 2:
                fj = ak8_cand_list[1]
            elif nc == 1:
                fj = ak8_cand_list[0]
            else:
                fj = None

            if fj is None:
                assert int(row["fit_ak8_slot"]) == -1
                assert float(row["fit_pt"]) == 0.0
                assert float(row["fit_vsc"]) == -1.0
                assert np.isnan(row["fit_m_sd"]) and np.isnan(row["fit_m_reg_w2p"]) and np.isnan(row["fit_m_reg_gen"])
            else:
                assert int(row["fit_ak8_slot"]) == fj["slot"]
                assert float(row["fit_pt"]) == fj["pt"]
                assert abs(float(row["fit_vsc"]) - fj["vsc"]) < 1e-6
                assert np.array_equal(np.float32(row["fit_m_sd"]), np.float32(fj["m_sd"]), equal_nan=True)
                assert np.array_equal(np.float32(row["fit_m_reg_w2p"]), np.float32(fj["m_reg_w2p"]), equal_nan=True)
                assert np.array_equal(np.float32(row["fit_m_reg_gen"]), np.float32(fj["m_reg_gen"]), equal_nan=True)

    # Verify derive_fit_jet(df) agrees with stored fit_* on all rows where ~fit_outside_top4
    der = derive_fit_jet(df)
    in_top4 = ~der["fit_outside_top4"]
    assert np.array_equal(df["fit_ak8_slot"].to_numpy(dtype=np.int8)[in_top4], der["fit_slot"][in_top4])
    for col in ("fit_pt", "fit_vsc", "fit_m_sd", "fit_m_reg_w2p", "fit_m_reg_gen"):
        assert np.array_equal(df[col].to_numpy(dtype=np.float32)[in_top4], der[col][in_top4], equal_nan=True)

    # Physical value-range checks on EVERY float column
    float_stats: dict[str, dict] = {}
    range_violations: list[str] = []
    for col in df.columns:
        if not np.issubdtype(df[col].dtype, np.floating):
            continue
        arr = df[col].to_numpy(dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        float_stats[col] = {
            "n": int(len(arr)),
            "n_nan": int(np.isnan(arr).sum()),
            "n_inf": int(np.isinf(arr).sum()),
            "min": float(np.min(fin)) if len(fin) else None,
            "p50": float(np.median(fin)) if len(fin) else None,
            "max": float(np.max(fin)) if len(fin) else None,
        }

        if col in ("gen_weight_raw", "gen_weight_pu"):
            if not np.all(np.isfinite(arr)):
                range_violations.append(f"{col}: non-finite weights")
        elif col in ("pu_weight_nom", "pu_ratio_up", "pu_ratio_down"):
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                range_violations.append(f"{col}: negative or non-finite PU weight")
        elif col.endswith("_pt") and col.startswith("ak8_"):
            valid = arr > 0.0
            if np.any(arr[valid] < 174.99) or not np.all(np.isfinite(arr)):
                range_violations.append(f"{col}: out of range")
        elif col.endswith("_pt") and col.startswith("ak4_"):
            valid = arr > 0.0
            if np.any(arr[valid] < 29.99) or not np.all(np.isfinite(arr)):
                range_violations.append(f"{col}: out of range")
        elif col == "fit_pt":
            valid = arr > 0.0
            if np.any(arr[valid] < 174.99) or not np.all(np.isfinite(arr)):
                range_violations.append(f"{col}: out of range")
        elif col.endswith("_eta"):
            if len(fin) and np.any(np.abs(fin) > 2.501):
                range_violations.append(f"{col}: |eta| > 2.501")
        elif col.endswith("_phi") or col == "met_phi":
            if len(fin) and np.any(np.abs(fin) > math.pi + 1e-4):
                range_violations.append(f"{col}: |phi| > pi")
        elif any(col.endswith(f"_tau{t}") for t in (1, 2, 3, 4)):
            if len(fin) and (np.any(fin < 0.0) or np.any(fin > 1.0)):
                range_violations.append(f"{col}: tau outside [0, 1] (min={fin.min()}, max={fin.max()})")
        elif col.endswith("_n2b1") or col.endswith("_n3b1"):
            bad = fin[(fin != -1.0) & ((fin < 0.0) | (fin > 100.0))]
            if len(bad):
                range_violations.append(f"{col}: invalid n2b1/n3b1 values count={len(bad)}")
        elif "_prob_" in col or col == "max_ak8_tau_prob" or any(col.endswith(f"_{p}") for p in UPART_AK4_PROBS):
            if not np.all(np.isfinite(arr)) or np.any(arr < -1e-6) or np.any(arr > 1.0 + 1e-6):
                range_violations.append(f"{col}: prob outside [0, 1]")
        elif col.endswith("_vsc"):
            if not np.all(np.isfinite(arr)) or np.any((arr != -1.0) & ((arr < 0.0) | (arr > 1.0))):
                range_violations.append(f"{col}: vsc outside [0, 1]")
        elif col.endswith("_m_sd") or col == "fit_m_sd":
            neg_msd = fin[fin < 0.0]
            float_stats[col]["n_neg"] = int(len(neg_msd))
            if len(fin) and np.any(fin < -2.0):
                range_violations.append(f"{col}: m_sd < -2.0 GeV (min={fin.min()})")
        elif col.endswith("_mass") or "_m_reg_" in col or col.endswith("_mjj") or col.startswith("m_"):
            if len(fin) and np.any(fin < -1e-3):
                range_violations.append(f"{col}: negative mass min={fin.min()}")
        elif col.endswith("_min_dr_ak4_avail"):
            if len(fin) and np.any(fin < 0.0):
                range_violations.append(f"{col}: negative dR")
        elif col.startswith("min_dphi_met_"):
            if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | ((arr > math.pi + 1e-4) & (~np.isclose(arr, 9.9, atol=1e-4)))):
                range_violations.append(f"{col}: out of range")
        elif col in ("met_pt", "ht_ak8", "ht_ak4", "ht_total"):
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                range_violations.append(f"{col}: negative or non-finite")
        elif col.endswith("_n_near_ak4_pass"):
            pass

    # Probability-sum checks on valid AK8 (13-head subset of GlobalParT <= 1.001) and valid AK4 (6-head UParT partition ~ 1.0)
    for k in range(4):
        valid8 = df[f"ak8_{k}_pt"].to_numpy() > 0.0
        if np.any(valid8):
            psum8 = sum(df[f"ak8_{k}_prob_{p}"].to_numpy(dtype=np.float64) for p in PAR_T_PROBS)[valid8]
            if np.any(psum8 < -1e-5) or np.any(psum8 > 1.005):
                range_violations.append(
                    f"ak8_{k}_prob_sum: outside [0, 1.005] (min={psum8.min():.6f}, max={psum8.max():.6f})"
                )
    for j in range(10):
        valid4 = df[f"ak4_{j}_pt"].to_numpy() > 0.0
        if np.any(valid4):
            psum4 = sum(df[f"ak4_{j}_{p}"].to_numpy(dtype=np.float64) for p in UPART_AK4_PROBS)[valid4]
            if np.any(psum4 < 0.99) or np.any(psum4 > 1.01):
                range_violations.append(
                    f"ak4_{j}_upart_sum: outside [0.99, 1.01] (min={psum4.min():.6f}, max={psum4.max():.6f})"
                )

    assert not range_violations, f"Physical range violations in {sample_name}: {range_violations}"

    neg_msd_summary = {
        c: {"n_neg": st["n_neg"], "min": st["min"]}
        for c, st in float_stats.items()
        if st.get("n_neg", 0) > 0
    }

    return {
        "sample": sample_name,
        "url": url,
        "rows": int(n_rows),
        "cols": int(len(df.columns)),
        "fit_outside_top4": int(np.sum(der["fit_outside_top4"])),
        "n_full_derived_checked": int(n_full_derived_checked),
        "n_gen_checked": int(n_gen_checked),
        "n_rho_checked": int(n_rho_checked),
        "n_rho_consensus_skipped": int(n_rho_consensus_skipped),
        "max_raw_unmod_diff": float(max_raw_unmod_diff),
        "max_tau2_diff": float(max_tau2_diff),
        "max_eta_phi_diff": float(max_eta_phi_diff),
        "max_mreg_diff": float(max_mreg_diff),
        "max_ak8_pt_rel_diff": float(max_ak8_pt_rel_diff),
        "max_ak8_msd_rel_diff": float(max_ak8_msd_rel_diff),
        "max_ak4_data_rel_diff": float(max_ak4_data_rel_diff),
        "max_met_diff": float(max_met_diff),
        "float_columns_checked": len(float_stats),
        "range_violations": range_violations,
        "negative_msd_from_raw_nano": neg_msd_summary,
        "tau2_quantiles": float_stats["ak8_0_tau2"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=WORK / "audits" / "provenance_v2_out")
    ap.add_argument("--out-json", type=Path, default=WORK / "audits" / "05_provenance_report.json")
    args = ap.parse_args()

    unit_res = test_unit_retry_and_blinding()
    print(f"[PASS] Unit tests: {unit_res}", flush=True)

    tasks_payload = json.loads((WORK / "skim" / "tasks_v26.json").read_text())["tasks"]

    def _first_task(sample_name: str) -> dict:
        for t in tasks_payload:
            if t["sample"] == sample_name:
                out = dict(t)
                out["files"] = [t["files"][0]]
                out["n_files_task"] = 1
                return out
        raise KeyError(sample_name)

    t_www = _first_task("www")
    t_qcd = _first_task("qcd_ht800to1000")
    t_dat = _first_task("2024G_UParT_v6")

    prov_out = args.out_dir
    if prov_out.exists():
        raise FileExistsError(f"Refusing to overwrite existing {prov_out}")
    if args.out_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing {args.out_json}")

    max_ev = 2000
    with tempfile.TemporaryDirectory(prefix="v2_prov_") as td:
        td_path = Path(td)
        skim_v2.process_task(t_www, prov_out / "mc", td_path / "www", workers=1, max_events=max_ev)
        skim_v2.process_task(t_qcd, prov_out / "mc", td_path / "qcd", workers=1, max_events=max_ev)
        skim_v2.process_task(
            t_dat,
            [prov_out / "data_union", prov_out / "data_msd", prov_out / "data_mreg"],
            td_path / "dat",
            workers=1,
            data_blind="union,m_sd,m_reg_w2p",
            data_row_filter="none",
            max_events=max_ev,
        )

    # Load JEC payloads for independent Data checks
    ak4_cs = correctionlib.CorrectionSet.from_file(str(CORR_DIR / "jetHLT_jerc.json.gz"))
    ak8_cs = correctionlib.CorrectionSet.from_file(str(CORR_DIR / "fatJetHLT_jerc.json.gz"))
    jec_ak4 = ak4_cs.compound["Winter24HLT_V1_MC_L1L2L3Res_AK4PFHLT"]
    jec_ak4_l1 = ak4_cs["Winter24HLT_V1_MC_L1FastJet_AK4PFHLT"]
    jec_ak8 = ak8_cs.compound["Winter24HLT_V1_MC_L1L2L3Res_AK8PFHLT"]
    jec_ak8_l1 = ak8_cs["Winter24HLT_V1_MC_L1FastJet_AK8PFHLT"]
    jms_val = float(json.loads((CORR_DIR / "jms_jmr_results.json").read_text())["JMS"])

    www_tag = f"task_{t_www['task_id']:03d}_{t_www['sample']}_c{t_www['chunk_idx']:02d}"
    qcd_tag = f"task_{t_qcd['task_id']:03d}_{t_qcd['sample']}_c{t_qcd['chunk_idx']:02d}"
    dat_tag = f"task_{t_dat['task_id']:03d}_{t_dat['sample']}_c{t_dat['chunk_idx']:02d}"

    df_www = pd.read_parquet(prov_out / "mc" / "parquet" / f"{www_tag}.parquet")
    df_qcd = pd.read_parquet(prov_out / "mc" / "parquet" / f"{qcd_tag}.parquet")

    # Verify load_data_product on all 3 Data modes + cross-mode / row-filter errors
    df_dat_u = dpv2.load_data_product(prov_out / "data_union", "union", "none")
    df_dat_msd = dpv2.load_data_product(prov_out / "data_msd", "m_sd", "none")
    df_dat_mreg = dpv2.load_data_product(prov_out / "data_mreg", "m_reg_w2p", "none")
    for wrong_dir, wrong_var, wrong_rf in (
        (prov_out / "data_union", "m_sd", "none"),
        (prov_out / "data_msd", "m_reg_w2p", "none"),
        (prov_out / "data_mreg", "m_sd", "none"),
        (prov_out / "data_msd", "m_sd", "stage34_pool"),
    ):
        try:
            dpv2.load_data_product(wrong_dir, wrong_var, wrong_rf)
            raise AssertionError(f"Expected mismatch error for {wrong_dir} with {wrong_var}, {wrong_rf}")
        except ValueError:
            pass

    # union == m_sd ∩ m_reg_w2p
    keys_u = set(zip(df_dat_u["run"], df_dat_u["luminosityBlock"], df_dat_u["event"]))
    keys_msd = set(zip(df_dat_msd["run"], df_dat_msd["luminosityBlock"], df_dat_msd["event"]))
    keys_mreg = set(zip(df_dat_mreg["run"], df_dat_mreg["luminosityBlock"], df_dat_mreg["event"]))
    assert keys_u == (keys_msd & keys_mreg), (
        f"union != m_sd & m_reg_w2p on provenance sample: |u|={len(keys_u)}, |inter|={len(keys_msd & keys_mreg)}"
    )

    res_www = _verify_sample_provenance(
        "www", df_www, t_www["files"][0], True, max_ev, jec_ak4, jec_ak4_l1, jec_ak8, jec_ak8_l1, jms_val
    )
    res_qcd = _verify_sample_provenance(
        "qcd_ht800to1000", df_qcd, t_qcd["files"][0], True, max_ev, jec_ak4, jec_ak4_l1, jec_ak8, jec_ak8_l1, jms_val
    )
    res_dat = _verify_sample_provenance(
        "2024G_UParT_v6", df_dat_u, t_dat["files"][0], False, max_ev, jec_ak4, jec_ak4_l1, jec_ak8, jec_ak8_l1, jms_val
    )

    # Also verify missing Runs/genEventSumw error on real MC if synthetic file created without Runs
    with tempfile.TemporaryDirectory(prefix="v2_noruns_") as td:
        p_noruns = Path(td) / "mc_noruns.root"
        with uproot.recreate(p_noruns) as rf_out:
            rf_out["Events"] = {"event": np.array([1, 2], dtype=np.int64)}
        raised_noruns = False
        try:
            skim_v2._open_single_url(str(p_noruns), is_mc=True)
        except skim_v2.MissingGenEventSumwError:
            raised_noruns = True
        assert raised_noruns, "Expected MissingGenEventSumwError on MC file without Runs tree"

    cat_counts: dict[str, int] = {}
    for _, (cat, _) in COLUMN_CLASSIFICATION.items():
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    report = {
        "unit_tests": unit_res,
        "column_classification_counts": cat_counts,
        "total_nominal_columns": len(COLUMN_CLASSIFICATION),
        "data_modes_check": {
            "n_union": len(keys_u),
            "n_m_sd": len(keys_msd),
            "n_m_reg_w2p": len(keys_mreg),
            "union_equals_intersection": True,
        },
        "missing_runs_error_verified": True,
        "samples": {"www": res_www, "qcd_ht800to1000": res_qcd, "2024G_UParT_v6": res_dat},
        "column_classification": {k: {"category": v[0], "description": v[1]} for k, v in COLUMN_CLASSIFICATION.items()},
    }
    out_json = args.out_json
    out_json.write_text(json.dumps(report, indent=2))
    print(f"[PASS] Full provenance tests passed! Report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
