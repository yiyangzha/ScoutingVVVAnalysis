"""Stage 4: 5-fold CMS Combine v11.1.0 Strategy 1 evaluator, 9-scenario breakdown, and JAX parity check.

Aggregates held-out fold discrete templates from `v26_diffopt_fit.py`, builds Combine
massfit datacards and shape ROOT files (reusing `vvv.background.qcd_massfit` and
`vvv.stats.datacards`), evaluates `-M Significance -t -1 --expectSignal 1
--cminDefaultMinimizerStrategy 1` on the 14 nuisances (`Fail_far` excluded from model),
verifies `|Z_JAX - Z_Combine_S1| < 5e-3`, and runs all 9 breakdown scenarios in both
variance modes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence

import numpy as np

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_SRC), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vvv.stats import combine_run, datacards  # noqa: E402
from stage34 import templates_v26 as tpl  # noqa: E402
from stage34.model_loader import DEFAULT_ML_JAX_PY, DEFAULT_VVV_PY  # noqa: E402
from stage34.score_cache_builder import ensure_empty_output_dir  # noqa: E402

_THIS_FILE = Path(__file__).resolve()
_DETERMINISTIC_XLA_FLAGS = "--xla_cpu_multi_thread_eigen=false --xla_cpu_enable_platform_dependent_math=false"
_DETERMINISTIC_CPU_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "JAX_PLATFORMS": "cpu",
    "XLA_FLAGS": _DETERMINISTIC_XLA_FLAGS,
}


def _combine_channel_name(cat_name: str) -> str:
    """Return a Combine-safe channel/bin identifier (DatacardParser forbids leading digits)."""
    if cat_name and cat_name[0].isdigit():
        return f"ch_{cat_name}"
    return cat_name


def _scale_bundle_exposure(
    bundle: dict[str, Any],
    factor: float,
    *,
    allow_zero_sr_qcd: bool = False,
) -> dict[str, Any]:
    """Scale additive MC/Data yields by `factor` and variances by `factor**2` (used only for 1-fold pilot)."""
    if abs(float(factor) - 1.0) < 1e-12:
        return bundle
    f = float(factor)
    f2 = f * f
    out = dict(bundle)
    out["exposure"] = float(bundle["exposure"]) * f
    if "data_exposure" in out:
        out["data_exposure"] = float(bundle["data_exposure"]) * f
    cats_new: dict[str, Any] = {}

    def _scale_node(node: dict[str, Any]) -> dict[str, Any]:
        nd = dict(node)
        for k in list(nd.keys()):
            if k == "yield" or k.startswith("yield_") or k == "nom_sum":
                v = nd[k]
                if isinstance(v, list):
                    nd[k] = [float(x) * f for x in v]
                else:
                    nd[k] = float(v) * f
            elif k == "sumw2" or k.startswith("sumw2_"):
                v = nd[k]
                if isinstance(v, list):
                    nd[k] = [float(x) * f2 for x in v]
                else:
                    nd[k] = float(v) * f2
        if "n_eff" in nd:
            y = float(nd["yield"])
            w2 = float(nd["sumw2"])
            nd["n_eff"] = float(y * y / w2) if w2 > 0.0 else 0.0
            nd["n_events"] = int(round(nd["n_eff"]))
        return nd

    for cat_name, c in bundle["categories"].items():
        cn = dict(c)
        for arr_k in (
            "T",
            "pass_sample_y",
            "vv_loose_y",
            "data_T",
            "data_fail_far_T",
            "ewk_fail_far_T",
            "mc_F_far",
        ):
            cn[arr_k] = c[arr_k] * f
        for var_k in (
            "S2",
            "pass_sample_v",
            "vv_loose_v",
            "data_S2",
            "data_fail_far_S2",
            "ewk_fail_far_S2",
        ):
            cn[var_k] = c[var_k] * f2
        if "non_test_qcd_T" in c and "non_test_qcd_S2" in c:
            cn["non_test_qcd_T"] = np.asarray(c["non_test_qcd_T"], dtype=np.float64) * f
            cn["non_test_qcd_S2"] = np.asarray(c["non_test_qcd_S2"], dtype=np.float64) * f2

        # Scale syst_entries yields and sumw2
        se_new: dict[str, Any] = {}
        for sk, smap in c["syst_entries"].items():
            smap_n: dict[str, Any] = {}
            for sname, ent in smap.items():
                ent_n = _scale_node(ent)
                regs_n: dict[str, Any] = {}
                for rk, rn in ent["regions"].items():
                    rn_n = _scale_node(rn)
                    rn_n["mass_range"] = _scale_node(rn["mass_range"])
                    rn_n["mass_bins"] = [_scale_node(mb) for mb in rn["mass_bins"]]
                    regs_n[rk] = rn_n
                ent_n["regions"] = regs_n
                smap_n[sname] = ent_n
            se_new[sk] = smap_n
        cn["syst_entries"] = se_new

        mc_F_near = cn["T"][tpl.STAT_QCD, 0]
        ewk_T_near = np.vstack([cn["T"][tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], cn["T"][tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)])
        ewk_S2_near = np.vstack([cn["S2"][tpl.STAT_TOP : tpl.STAT_QCD, 0].sum(axis=0)[None, :], cn["S2"][tpl.STAT_TOP : tpl.STAT_QCD, 1:].sum(axis=0)])
        F_near_nom = np.maximum(cn["data_T"][0] - ewk_T_near[0], 0.0)
        used_mask = (F_near_nom > 0.0) & (mc_F_near > 0.0) if np.any(mc_F_near > 0.0) else (F_near_nom > 0.0)

        # vv_norm_error = sqrt(sum_w2 * f^2) / (sum_w * f) is scale-invariant under exposure scaling
        if c.get("vv_norm_error") is not None:
            cn["vv_norm_error"] = np.asarray(c["vv_norm_error"], dtype=np.float64).copy()
        else:
            cn["vv_norm_error"] = None
        vv_smoothed_pass = (cn["T"][tpl.STAT_VV, 1:], cn["S2"][tpl.STAT_VV, 1:]) if np.any(cn["T"][tpl.STAT_VV, 1:] > 0.0) else None
        fn_edge = float(bundle.get("fail_near_min_vsc", tpl.FAIL_NEAR_VSC_MIN))
        cat_ord = int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER)))
        r_base = np.asarray(c["R_base"] if "R_base" in c else c["qcd_abcd"]["R_base"], dtype=np.float64)
        cn["R_base"] = r_base.copy()
        cn["tf_mode"] = tpl.TF_FORM
        cn["qcd_abcd"] = tpl.compute_qcd_abcd_and_fail_far_crosscheck(
            cn["data_T"],
            cn["data_S2"],
            cn["data_fail_far_T"],
            cn["data_fail_far_S2"],
            ewk_T_near,
            ewk_S2_near,
            cn["ewk_fail_far_T"],
            cn["ewk_fail_far_S2"],
            R_base=r_base,
            mc_F_near=mc_F_near,
            mc_F_far=cn["mc_F_far"],
            fail_near_min_vsc=fn_edge,
            tfmc_order=cat_ord,
            allow_zero_sr_qcd=allow_zero_sr_qcd,
        )
        cn["tfmc_order"] = cat_ord
        cn["tf_ftest"] = c.get("tf_ftest")
        cn["fail_far_crosscheck"] = cn["qcd_abcd"]["crosscheck"]
        cn["tf_uncertainty"] = cn["qcd_abcd"]["tf_uncertainty"]

        qcd_nc_delta = None
        if c.get("qcd_nonclosure") is not None:
            qnc = dict(c["qcd_nonclosure"])
            if qnc.get("per_sr") is not None:
                scaled_psr = []
                for entry in qnc["per_sr"]:
                    en = dict(entry)
                    en["B_truth_win"] = float(en["B_truth_win"]) * f
                    en["B_pred_win"] = float(en["B_pred_win"]) * f
                    scaled_psr.append(en)
                qnc["per_sr"] = scaled_psr
            cn["qcd_nonclosure"] = qnc
            qcd_nc_delta = qnc.get("delta_nc")
        lnn_names, kup, kdn, sdiag = tpl.compute_merged_lnn_kappas_for_category(
            cat_name,
            int(cn["n_sr"]),
            bundle["sample_names"],
            bundle["sample_proc_stat"],
            cn["pass_sample_y"],
            se_new,
            vv_smoothed_pass,
            cn["vv_norm_error"],
            bundle["xsec_by_sample"],
            used_mask,
            bundle["enabled_nuisances"],
            qcd_nc_delta=qcd_nc_delta if "qcd_nc" in bundle["enabled_nuisances"] else None,
        )
        cn["lnn_names"] = lnn_names
        cn["kappa_up"] = kup
        cn["kappa_down"] = kdn
        cn["syst_diagnostics"] = sdiag
        cats_new[cat_name] = cn

    out["categories"] = cats_new
    return out


# --------------------------------------------------------------------------- Datacard & Shape ROOT Generation


def _write_category_qcd_root(
    root_path: Path,
    cat_name: str,
    cat_data: dict[str, Any],
    sample_names: Sequence[str],
    sample_proc_stat: np.ndarray,
    region_hash_hex: str,
) -> None:
    """Write `qcd_abcd_yields.root` compatible with `vvv.stats.datacards.load_channel`."""
    from vvv.background import qcd_massfit

    n_sr = int(cat_data["n_sr"])
    sr_ids = list(range(1, n_sr + 1))
    edges = tpl.MASS_EDGES
    in_win = tpl.IN_WINDOW_MASK
    class_names = ["Signal", "Top", "VV", "VJets", "QCD"]

    pass_y = cat_data["pass_sample_y"]
    pass_v = cat_data["pass_sample_v"]
    T = cat_data["T"]
    S2 = cat_data["S2"]
    qcd_abcd = cat_data["qcd_abcd"]
    F_near = qcd_abcd["F_near"]
    F2_near = qcd_abcd["F2_near"]
    n0 = qcd_abcd["n0_near"]
    tf_near = qcd_abcd["tf_near"]
    win_pred = np.array([float((n0[r] * F_near * tf_near["shape"])[in_win].sum()) for r in range(n_sr)], dtype=np.float64)

    samples_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    bundles: dict[str, dict[str, Any]] = {}
    for s_idx, sname in enumerate(sample_names):
        sw = np.maximum(pass_y[s_idx], 0.0).copy()
        sw2 = np.maximum(pass_v[s_idx], 0.0).copy()
        # Region 0 of non-QCD samples is not used in Pass; keep zero or small for non-QCD samples
        sw[0] = 0.0
        sw2[0] = 0.0
        neff = np.where(sw2 > 0.0, (sw ** 2) / np.where(sw2 > 0.0, sw2, 1.0), 0.0)
        samples_dict[sname] = (sw, sw2, neff)
        ay = sw[1:, in_win].sum(axis=1)
        av = sw2[1:, in_win].sum(axis=1)
        an = neff[1:, in_win].sum(axis=1)
        bundles[f"samples/{sname}"] = {"yield": ay, "var": av, "n_entries": an, "mean_event_weight": 0.0}

    groups_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for p_stat, cname in enumerate(class_names):
        sw = np.maximum(T[p_stat], 0.0).copy()
        sw2 = np.maximum(S2[p_stat], 0.0).copy()
        if p_stat == tpl.STAT_VV:
            # Store unsmoothed VV in groups/vv so datacards.smooth_pass_templates matches identically
            sm_vv = sample_proc_stat == tpl.STAT_VV
            if np.any(sm_vv):
                sw[1:] = np.maximum(pass_y[sm_vv, 1:].sum(axis=0), 0.0)
                sw2[1:] = np.maximum(pass_v[sm_vv, 1:].sum(axis=0), 0.0)
        neff = np.where(sw2 > 0.0, (sw ** 2) / np.where(sw2 > 0.0, sw2, 1.0), 0.0)
        groups_dict[cname] = (sw, sw2, neff)
        ay = sw[1:, in_win].sum(axis=1)
        av = sw2[1:, in_win].sum(axis=1)
        an = neff[1:, in_win].sum(axis=1)
        bundles[f"groups/{cname.lower()}"] = {"yield": ay, "var": av, "n_entries": an, "mean_event_weight": 0.0}

    qcd_sw = np.maximum(T[tpl.STAT_QCD], 0.0).copy()
    qcd_sw2 = np.maximum(S2[tpl.STAT_QCD], 0.0).copy()
    qcd_sw[0] = F_near
    qcd_sw2[0] = F2_near
    qcd_neff = np.where(qcd_sw2 > 0.0, (qcd_sw ** 2) / np.where(qcd_sw2 > 0.0, qcd_sw2, 1.0), 0.0)

    smooth_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if np.any(T[tpl.STAT_VV, 1:] > 0.0):
        ly = np.maximum(cat_data["vv_loose_y"], 0.0)
        lv = np.maximum(cat_data["vv_loose_v"], 0.0)
        ln = np.where(lv > 0.0, (ly ** 2) / np.where(lv > 0.0, lv, 1.0), 0.0)
        smooth_dict["VV"] = (ly, lv, ln)

    zeros = np.zeros(n_sr, dtype=np.float64)
    bundles["qcd_predict"] = {
        "yield": win_pred,
        "var": zeros,
        "n_entries": zeros,
        "mean_event_weight": 0.0,
        "covariance": np.zeros((n_sr, n_sr), dtype=np.float64),
        "abcd_scale": 1.0,
        "abcd_scale_error": 0.0,
    }
    bundles["qcd_true"] = bundles["groups/qcd"]
    non_qcd_y = sum((bundles[f"groups/{c.lower()}"]["yield"] for c in class_names[:-1]), np.zeros(n_sr))
    non_qcd_v = sum((bundles[f"groups/{c.lower()}"]["var"] for c in class_names[:-1]), np.zeros(n_sr))
    bundles["total_predict"] = {"yield": non_qcd_y + win_pred, "var": non_qcd_v, "n_entries": zeros, "mean_event_weight": 0.0}
    bundles["total_true"] = {"yield": non_qcd_y + bundles["groups/qcd"]["yield"], "var": non_qcd_v + bundles["groups/qcd"]["var"], "n_entries": zeros, "mean_event_weight": 0.0}

    cat_ord = int(cat_data.get("tfmc_order", (cat_data.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER)))
    mcfg = qcd_massfit.MassfitConfig(
        range=(tpl.POOL_MASS_MIN_GEV, tpl.POOL_MASS_MAX_GEV),
        width=tpl.MASS_BIN_WIDTH_GEV,
        tfmc_order=cat_ord,
        residual_order=0,
        tfmc_free=True,
        smooth_templates={"VV": tpl.SMOOTH_VV_FACTOR} if smooth_dict else {},
    )
    fit_res = {
        "edges": edges,
        "sr_ids": sr_ids,
        "class_names": class_names,
        "cfg": mcfg,
        "tf": tf_near,
        "n0": n0,
        "window_prediction": win_pred,
        "in_window": in_win,
        "samples": samples_dict,
        "groups": groups_dict,
        "qcd_true": (qcd_sw, qcd_sw2, qcd_neff),
        "smooth": smooth_dict,
        "data": None,
        "bundles": bundles,
    }
    qcd_massfit.write_root(root_path, fit_res, int(region_hash_hex, 16), tpl.TARGET_LUMI_FB, None, log=lambda *_: None)


def build_combine_workspace(
    bundle: dict[str, Any],
    work_dir: str | Path,
) -> dict[str, Any]:
    """Generate `qcd_abcd_yields.root`, `*_syst_yields.json`, per-category cards, `datacard.txt`, and ROOT workspaces."""
    work_p = ensure_empty_output_dir(work_dir)
    cats = list(bundle["categories"].keys())
    sample_names = list(bundle["sample_names"])
    sample_proc_stat = np.asarray(bundle["sample_proc_stat"], dtype=np.int8)

    registry_dir = work_p / "registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    samples_meta = [
        {
            "name": sname,
            "is_MC": True,
            "is_signal": int(sample_proc_stat[i]) == tpl.STAT_SIGNAL,
            "has_theory_weights": int(sample_proc_stat[i]) != tpl.STAT_QCD,
        }
        for i, sname in enumerate(sample_names)
    ]
    (registry_dir / "samples.json").write_text(json.dumps({"sample": samples_meta}, indent=1))
    class_groups = {
        cname: [s for i, s in enumerate(sample_names) if int(sample_proc_stat[i]) == p_stat]
        for p_stat, cname in enumerate(("Signal", "Top", "VV", "VJets", "QCD"))
    }
    (registry_dir / "config.json").write_text(
        json.dumps(
            {
                "sample_config": str((registry_dir / "samples.json").resolve()),
                "class_groups": class_groups,
            },
            indent=1,
        )
    )

    xsec_json_p = work_p / "xsec_unc_used.json"
    xsec_json_p.write_text(json.dumps({"uncertainties": dict(bundle["xsec_patterns"])}, indent=1))

    # Build combined *_syst_yields.json across categories
    syst_payloads: dict[str, dict[str, dict[str, Any]]] = {}
    channels_cfg: list[dict[str, str]] = []
    cb_to_cat: dict[str, str] = {}
    combine_channel_names: dict[str, str] = {}
    region_hash = "0000000000001"
    for cat_name in cats:
        cb_name = _combine_channel_name(cat_name)
        if cb_name in cb_to_cat:
            raise ValueError(f"Combine channel name collision: {cb_name} ({cb_to_cat[cb_name]} vs {cat_name})")
        cb_to_cat[cb_name] = cat_name
        combine_channel_names[cat_name] = cb_name
        c_data = bundle["categories"][cat_name]
        ch_dir = work_p / f"ch_{cat_name}"
        ch_dir.mkdir(parents=True, exist_ok=True)
        root_p = ch_dir / "qcd_abcd_yields.root"
        _write_category_qcd_root(root_p, cat_name, c_data, sample_names, sample_proc_stat, region_hash)
        channels_cfg.append(
            {
                "name": cb_name,
                "root_file": str(root_p.resolve()),
                "bdt_root": str(registry_dir.resolve()),
            }
        )
        for skey, smap in c_data["syst_entries"].items():
            for sname, entry in smap.items():
                ent_copy = json.loads(json.dumps(entry))
                ent_copy["sr_csv_hash"] = region_hash
                syst_payloads.setdefault(skey, {}).setdefault(sname, {})[cb_name] = ent_copy

    # Enabled nuisances passed to datacards.py (excluding mcnorm & qcd_nc: mcnorm is enabled via
    # smooth_templates={"VV": 2.0} + autoMCStats; qcd_nc is injected per-SR on window bkg_qcd below)
    validated_nuisances = tpl._validate_enabled_nuisances(bundle["enabled_nuisances"])
    datacards_nuisances = [n for n in validated_nuisances if n not in ("mcnorm", "qcd_nc")]
    cfg_dict: dict[str, Any] = {
        "channels": channels_cfg,
        "output_dir": str((work_p / "cards").resolve()),
        "keep_work": True,
        "data_mode": "asimov",
        "scenario_scopes": ["combined"],
        "enabled_nuisances": datacards_nuisances,
        "lumi_unc": tpl.LUMI_UNC,
        "trigger_unc": tpl.TRIGGER_UNC,
        "mc_stat_threshold": tpl.MC_STAT_THRESHOLD,
        "xsec_unc_json": str(xsec_json_p.resolve()),
    }
    for skey, spayload in syst_payloads.items():
        sp_path = work_p / f"{skey}_syst_yields.json"
        sp_path.write_text(json.dumps(spayload, indent=1))
        cfg_dict[f"{skey}_syst_json"] = str(sp_path.resolve())

    cfg_path = work_p / "combine_config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=1))

    ccfg = datacards.load_config(str(cfg_path), log=lambda *_: None)
    reg = datacards.load_registry(ccfg, log=lambda *_: None)
    ch_list = datacards.load_channels(ccfg, reg, log=lambda *_: None)
    (scenario,) = datacards.build_scenarios(reg, ccfg.scenario_scopes)
    run_entry = datacards.write_scenario(ccfg, reg, ch_list, scenario, use_fit=True, log=lambda *_: None)
    if run_entry["status"] != "ok":
        raise RuntimeError(f"Card generation failed: {run_entry['error']}")

    run_work = Path(run_entry["work"])

    # Inject per-SR uncorrelated `qcd_nc_{cat}_sr{r}` lnN rows onto window bkg_qcd columns before combineCards.py
    if "qcd_nc" in validated_nuisances:
        for card_p_str in run_entry["cards"]:
            card_p = Path(card_p_str)
            m_ch = re.search(r"card_([^/]+)\.txt$", card_p.name)
            if not m_ch:
                raise RuntimeError(f"Unexpected Combine card filename {card_p.name!r}")
            cb_name = m_ch.group(1)
            cat_name = cb_to_cat[cb_name]
            c_data = bundle["categories"][cat_name]
            qnc = c_data.get("qcd_nonclosure")
            if qnc is None or qnc.get("delta_nc") is None:
                raise ValueError(f"Missing qcd_nonclosure data for {cat_name} when injecting Combine qcd_nc lnN")
            deltas = [float(x) for x in qnc["delta_nc"]]
            lines = card_p.read_text().splitlines()
            bin_idxs = [idx for idx, ln in enumerate(lines) if ln.startswith("bin ") or ln.startswith("bin\t")]
            if not bin_idxs:
                raise RuntimeError(f"Failed to locate rate-matrix 'bin' row in {card_p}")
            b_idx = bin_idxs[-1]
            p_idx = b_idx + 1
            if p_idx >= len(lines) or not lines[p_idx].startswith("process"):
                raise RuntimeError(f"Failed to locate 'process' row after 'bin' in {card_p}")
            col_bins = lines[b_idx].split()[1:]
            col_procs = lines[p_idx].split()[1:]
            if len(col_bins) != len(col_procs):
                raise RuntimeError(f"Mismatched bin/process column counts in {card_p}")
            inj_rows: list[str] = []
            for sr_i, d_nc in enumerate(deltas, start=1):
                if not math.isfinite(d_nc) or d_nc < 0.0:
                    raise ValueError(f"Invalid qcd_nc delta {d_nc!r} for {cat_name} sr{sr_i}")
                if not d_nc > 0.0:
                    continue
                win_names = {f"{cb_name}_sr{sr_i}_m{j:02d}" for j in tpl.WINDOW_BINS}
                kappa_s = f"{1.0 + d_nc:.6f}"
                cells = [kappa_s if (b in win_names and p == "bkg_qcd") else "-" for b, p in zip(col_bins, col_procs)]
                if any(val != "-" for val in cells):
                    inj_rows.append(f"qcd_nc_{cat_name}_sr{sr_i} lnN " + " ".join(cells))
            if inj_rows:
                insert_at = next(
                    (
                        idx
                        for idx, ln in enumerate(lines)
                        if ln.startswith("* autoMCStats") or ln.startswith("qcdF_") or ln.startswith("n_")
                    ),
                    len(lines),
                )
                lines = lines[:insert_at] + inj_rows + lines[insert_at:]
                card_p.write_text("\n".join(lines) + "\n")

    # Combine category cards and build ws_full.root + ws_no_mc.root
    card_args = " ".join(combine_run.shell_quote(Path(c).name) for c in run_entry["cards"])
    cmssw_src = combine_run.DEFAULT_CMSSW_SRC
    cmd_cc = f"combineCards.py {card_args} > datacard.txt"
    r_cc = combine_run.cms_shell(cmssw_src, cmd_cc, run_work, log_path=run_work / "combineCards.log")
    if r_cc.returncode != 0:
        raise RuntimeError(f"combineCards.py failed (rc={r_cc.returncode}); see {run_work / 'combineCards.log'}")

    raw_card = (run_work / "datacard.txt").read_text()
    if "qcd_fail_near_vs_far" in raw_card:
        raise AssertionError("qcd_fail_near_vs_far must NOT appear in Round-3 datacards")
    no_mc_lines = [ln for ln in raw_card.splitlines(keepends=True) if not re.search(r"\bautoMCStats\b", ln)]
    (run_work / "card_no_mc.txt").write_text("".join(no_mc_lines))

    cmd_t2w = (
        "text2workspace.py -m 120 datacard.txt -o ws_full.root && "
        "text2workspace.py -m 120 card_no_mc.txt -o ws_no_mc.root"
    )
    r_t2w = combine_run.cms_shell(cmssw_src, cmd_t2w, run_work, log_path=run_work / "text2workspace.log")
    if r_t2w.returncode != 0:
        raise RuntimeError(f"text2workspace.py failed (rc={r_t2w.returncode}); see {run_work / 'text2workspace.log'}")

    return {
        "work_dir": str(work_p),
        "run_work": str(run_work),
        "datacard_txt": str(run_work / "datacard.txt"),
        "ws_full": str(run_work / "ws_full.root"),
        "ws_no_mc": str(run_work / "ws_no_mc.root"),
        "combine_channel_names": combine_channel_names,
    }


def _extract_card_params(card_text: str) -> dict[str, list[str]]:
    lnns, shapes, qcd_f, qcd_n, qcd_tf = set(), set(), set(), set(), set()
    for line in card_text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name, kind = parts[0], parts[1]
        if kind == "lnN":
            lnns.add(name)
        elif kind == "shape":
            shapes.add(name)
        elif kind in ("rateParam", "extArg"):
            if name.startswith("qcdF_"):
                qcd_f.add(name)
            elif name.startswith("n_"):
                qcd_n.add(name)
            elif name.startswith("tf_"):
                qcd_tf.add(name)
    return {
        "lnns": sorted(lnns),
        "shapes": sorted(shapes),
        "qcdF": sorted(qcd_f),
        "qcd_n": sorted(qcd_n),
        "qcd_tf": sorted(qcd_tf),
    }


def _build_9_scenarios(groups: dict[str, list[str]]) -> list[tuple[str, str, str]]:
    lnn_set = set(groups["lnns"])
    syst_all = sorted(groups["lnns"] + groups["shapes"])
    all_syst_str = ",".join(syst_all)
    jet_list = [n for n in ("jes", "jer", "jms", "jmr") if n in lnn_set]
    has_theory = any(n.startswith("theory_") for n in lnn_set)
    norm_xsec = [n for n in ("lumi", "trigger") if n in lnn_set]
    if any(n.startswith("xsec_") for n in lnn_set):
        norm_xsec.append("rgx{xsec_.+}")
    if any(n.startswith("mcnorm_") for n in lnn_set):
        norm_xsec.append("rgx{mcnorm_.+}")
    has_qcd_nc = any(n.startswith("qcd_nc_") for n in lnn_set)
    pure_sr = ",".join(syst_all + groups["qcdF"] + groups["qcd_n"] + groups["qcd_tf"])

    scenarios = [
        ("full_nominal", "full", ""),
        ("inf_mc", "no_mc", ""),
        ("freeze_lnn_with_mcstats", "full", all_syst_str),
        ("freeze_lnn_inf_mc", "no_mc", all_syst_str),
        ("freeze_jet", "full", ",".join(jet_list)),
        ("freeze_theory", "full", "rgx{theory_.+}" if has_theory else ""),
        ("freeze_norm_xsec", "full", ",".join(norm_xsec)),
        ("freeze_pileup", "full", "pileup" if "pileup" in lnn_set else ""),
        ("pure_sr_stat", "no_mc", pure_sr),
    ]
    if has_qcd_nc:
        scenarios.append(("freeze_qcd_nc", "full", "rgx{qcd_nc_.+}"))
    return scenarios


def _run_combine_s1(cmssw_src: Path, run_work: Path, ws_name: str, tag: str, freeze: str) -> dict[str, Any]:
    freeze_flag = f"--freezeParameters '{freeze}' " if freeze else ""
    sig_name = f"s1_{tag}"
    cmd = (
        f"combine -M Significance -t -1 --expectSignal 1 -m 120 "
        f"--rMin -5 --rMax 10 --cminDefaultMinimizerStrategy 1 "
        f"--setParameters 'rgx{{zc_.*}}=0' {freeze_flag}-n '{sig_name}' '{ws_name}'"
    )
    log_path = run_work / f"combine_{sig_name}.log"
    proc = combine_run.cms_shell(cmssw_src, cmd, run_work, log_path=log_path)
    root_p = run_work / f"higgsCombine{sig_name}.Significance.mH120.root"
    log_txt = log_path.read_text() if log_path.is_file() else ""
    z_val = float("nan")
    read_error: str | None = None
    if proc.returncode == 0 and root_p.is_file():
        try:
            z_val = float(combine_run.read_significance(str(root_p)))
        except Exception as exc:
            read_error = f"{type(exc).__name__}: {exc}"
            z_val = float("nan")

    has_fail_marker = any(
        m in log_txt
        for m in (
            "Minimization did NOT converge",
            "Fit failed",
            "FIT FAILED",
            "Status : FAILED",
            "Cannot compute significance",
        )
    )
    fit_ok = bool(
        proc.returncode == 0
        and root_p.is_file()
        and (read_error is None)
        and math.isfinite(z_val)
        and z_val >= 0.0
        and ("Significance:" in log_txt)
        and (not has_fail_marker)
    )
    return {
        "scenario": tag,
        "ws": ws_name,
        "freeze": freeze,
        "Z": z_val,
        "fit_ok": fit_ok,
        "read_error": read_error,
        "returncode": int(proc.returncode),
        "log": str(log_path),
    }


# --------------------------------------------------------------------------- JAX Parity Subprocess Helper


def _save_bundle_for_jax(bundle: dict[str, Any], npz_path: Path, meta_path: Path) -> None:
    arrs: dict[str, np.ndarray] = {"edges": np.asarray(bundle["edges"], dtype=np.float64)}
    cats_meta: dict[str, Any] = {}
    for cat_name, c in bundle["categories"].items():
        p = f"cat_{cat_name}__"
        arrs[p + "T"] = c["T"]
        arrs[p + "S2"] = c["S2"]
        arrs[p + "data_T"] = c["data_T"]
        arrs[p + "data_S2"] = c["data_S2"]
        arrs[p + "used"] = c["qcd_abcd"]["used"]
        arrs[p + "R_base"] = np.asarray(c["R_base"] if "R_base" in c else c["qcd_abcd"]["R_base"], dtype=np.float64)
        if "data_counts" in c:
            arrs[p + "data_counts"] = np.asarray(c["data_counts"], dtype=np.int64)
        arrs[p + "kappa_up"] = c["kappa_up"]
        arrs[p + "kappa_down"] = c["kappa_down"]
        cats_meta[cat_name] = {
            "n_sr": int(c["n_sr"]),
            "lnn_names": list(c["lnn_names"]),
            "tfmc_order": int(c.get("tfmc_order", (c.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER))),
            "floors": c.get("floors"),
        }
    np.savez(npz_path, **arrs)
    meta_path.write_text(json.dumps({"categories": cats_meta}, indent=1))


def _eval_jax_parity_local(npz_path: Path, meta_path: Path) -> dict[str, Any]:
    """Run inside `ml_jax`: compute exact reference JAX S1-comparable `full_nominal`, `inf_mc`, and wide-`mu` closure."""
    import jax
    from vvv_diffopt import joint_stats
    from stage34 import v26_diffopt_fit as dopt

    meta = json.loads(meta_path.read_text())
    with np.load(npz_path, allow_pickle=False) as zp:
        arrs = {k: zp[k] for k in zp.files}

    cats = list(meta["categories"].keys())
    bundle_like: dict[str, Any] = {"edges": arrs["edges"], "categories": {}}
    for cat_name in cats:
        p = f"cat_{cat_name}__"
        cat_rec = {
            "n_sr": meta["categories"][cat_name]["n_sr"],
            "lnn_names": meta["categories"][cat_name]["lnn_names"],
            "tfmc_order": int(meta["categories"][cat_name].get("tfmc_order", tpl.TFMC_ORDER)),
            "T": arrs[p + "T"],
            "S2": arrs[p + "S2"],
            "data_T": arrs[p + "data_T"],
            "data_S2": arrs[p + "data_S2"],
            "R_base": arrs[p + "R_base"],
            "qcd_abcd": {"used": arrs[p + "used"], "R_base": arrs[p + "R_base"]},
            "kappa_up": arrs[p + "kappa_up"],
            "kappa_down": arrs[p + "kappa_down"],
        }
        if (p + "data_counts") in arrs:
            cat_rec["data_counts"] = arrs[p + "data_counts"]
        if meta["categories"][cat_name].get("floors") is not None:
            cat_rec["floors"] = meta["categories"][cat_name]["floors"]
        bundle_like["categories"][cat_name] = cat_rec

    out: dict[str, Any] = {}
    for key, no_mc in (("full_nominal", False), ("inf_mc", True)):
        jspec, inps = dopt.build_jax_inputs_from_bundle(
            bundle_like,
            no_mc_stats=no_mc,
            freeze_nuisances=(),
            qcd_bounds=True,
        )
        z_j, ok_j = dopt.eval_joint_significance_jitted(jspec, tuple(inps), max_iter=120)
        out[key] = {"Z_JAX": float(z_j), "fit_ok": bool(ok_j)}
    qcd_nc_names = sorted({nm for c in cats for nm in bundle_like["categories"][c]["lnn_names"] if str(nm).startswith("qcd_nc_")})
    if qcd_nc_names:
        jspec_no_nc, inps_no_nc = dopt.build_jax_inputs_from_bundle(
            bundle_like,
            no_mc_stats=False,
            freeze_nuisances=qcd_nc_names,
            qcd_bounds=True,
        )
        z_no_nc, ok_no_nc = dopt.eval_joint_significance_jitted(jspec_no_nc, tuple(inps_no_nc), max_iter=120)
        out["freeze_qcd_nc"] = {"Z_JAX": float(z_no_nc), "fit_ok": bool(ok_no_nc)}
    out["closure"] = dopt.evaluate_bundle_va_closure(bundle_like)
    out["mmap_guard"] = tpl.release_jax_caches_and_check_maps("combine_jax_parity:end", clear_caches=True)
    return out


def _compute_jax_parity(bundle: dict[str, Any], work_p: Path, ml_jax_py: Path) -> dict[str, Any]:
    npz_p = work_p / "jax_parity_inputs.npz"
    meta_p = work_p / "jax_parity_meta.json"
    _save_bundle_for_jax(bundle, npz_p, meta_p)
    if importlib.util.find_spec("jax") is not None:
        return _eval_jax_parity_local(npz_p, meta_p)
    if not ml_jax_py.is_file():
        raise FileNotFoundError(f"ml_jax python not found for JAX parity: {ml_jax_py}")
    cmd = [str(ml_jax_py), "-Bu", str(_THIS_FILE), "--jax-eval-only", "--jax-npz", str(npz_p), "--jax-meta", str(meta_p)]
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(Path.home()),
        **_DETERMINISTIC_CPU_ENV,
        "PYTHONPATH": f"{_SRC}:{_WORK_DIR}:{_WORK_DIR / 'ml'}",
    }
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"ml_jax --jax-eval-only failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("JAX_PARITY_JSON:"):
            return json.loads(line[len("JAX_PARITY_JSON:") :])
    raise RuntimeError(f"Missing JAX_PARITY_JSON marker in output:\n{res.stdout}\n{res.stderr}")


def evaluate_combine(
    fold_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    allow_dev_pilot: bool = False,
    allow_single_fold_pilot: bool = False,
    parity_tol: float = 5e-3,
    override_variance_mode: str | None = None,
    ml_jax_py: Path = DEFAULT_ML_JAX_PY,
    vvv_py: Path = DEFAULT_VVV_PY,
) -> dict[str, Any]:
    """Sum held-out fold templates, run Combine v11.1.0 S1 + 10 breakdowns, and verify JAX parity."""
    if override_variance_mode not in (None, "scaled_current"):
        raise ValueError(f"override_variance_mode must be None or 'scaled_current', got {override_variance_mode!r}")

    # If invoked from ml_jax (which lacks xgboost for qcd_massfit), delegate Combine card phase to vvv_py
    if importlib.util.find_spec("xgboost") is None:
        if not vvv_py.is_file():
            raise FileNotFoundError(f"vvv_py python not found for Combine evaluation: {vvv_py}")
        cmd = [
            str(vvv_py),
            "-Bu",
            str(_THIS_FILE),
            "--fold-dirs",
            *[str(Path(d)) for d in fold_dirs],
            "--out-dir",
            str(Path(out_dir)),
            "--parity-tol",
            str(parity_tol),
        ]
        if allow_dev_pilot:
            cmd.append("--allow-dev-pilot")
        if allow_single_fold_pilot:
            cmd.append("--allow-single-fold-pilot")
        if override_variance_mode is not None:
            cmd.extend(["--override-variance-mode", str(override_variance_mode)])
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(Path.home()),
            **_DETERMINISTIC_CPU_ENV,
            "PYTHONPATH": f"{_SRC}:{_WORK_DIR}:{_WORK_DIR / 'ml'}",
        }
        subprocess.run(cmd, env=env, check=True)
        return json.loads((Path(out_dir) / "combine_eval_summary.json").read_text())

    bundle = tpl.load_and_sum_fold_templates(
        fold_dirs,
        allow_dev_pilot=allow_dev_pilot,
        allow_single_fold_pilot=allow_single_fold_pilot,
    )
    if len(bundle["folds"]) < 5:
        if not allow_single_fold_pilot:
            raise RuntimeError(f"Expected 5 folds, got {bundle['folds']}")
        bundle = _scale_bundle_exposure(
            bundle,
            5.0 / float(len(bundle["folds"])),
            allow_zero_sr_qcd=bool(allow_single_fold_pilot),
        )
    if override_variance_mode == "scaled_current":
        bundle = tpl.convert_bundle_to_scaled_current(
            bundle,
            allow_zero_sr_qcd=bool(allow_single_fold_pilot and len(bundle["folds"]) < 5),
        )

    out_p = ensure_empty_output_dir(out_dir)
    ws_info = build_combine_workspace(bundle, out_p / "combine_ws")
    run_work = Path(ws_info["run_work"])
    card_txt = Path(ws_info["datacard_txt"]).read_text()
    groups = _extract_card_params(card_txt)
    scenarios = _build_9_scenarios(groups)

    jax_res = _compute_jax_parity(bundle, out_p, ml_jax_py)
    cmssw_src = combine_run.DEFAULT_CMSSW_SRC

    breakdown: dict[str, Any] = {}
    for tag, ws_kind, freeze in scenarios:
        ws_file = "ws_full.root" if ws_kind == "full" else "ws_no_mc.root"
        rec = _run_combine_s1(cmssw_src, run_work, ws_file, tag, freeze)
        breakdown[tag] = rec
        print(
            f"  [Combine S1 | {tag:28s}] Z={rec['Z']:.6f} fit_ok={rec['fit_ok']} (rc={rec['returncode']})",
            flush=True,
        )

    z_comb_full = float(breakdown["full_nominal"]["Z"])
    z_jax_full = float(jax_res["full_nominal"]["Z_JAX"])
    dz_full = abs(z_jax_full - z_comb_full) if (math.isfinite(z_comb_full) and math.isfinite(z_jax_full)) else float("nan")
    parity_pass = bool(
        math.isfinite(dz_full)
        and (dz_full < float(parity_tol))
        and breakdown["full_nominal"]["fit_ok"]
        and jax_res["full_nominal"]["fit_ok"]
    )

    z_comb_inf = float(breakdown["inf_mc"]["Z"])
    z_jax_inf = float(jax_res["inf_mc"]["Z_JAX"])
    dz_inf = abs(z_jax_inf - z_comb_inf) if (math.isfinite(z_comb_inf) and math.isfinite(z_jax_inf)) else float("nan")

    # Collect per-category diagnostics, floors, TF orders, and Fail_far cross-check comparison
    cat_summaries: dict[str, Any] = {}
    for cname, cdata in bundle["categories"].items():
        cat_summaries[cname] = {
            "n_sr": int(cdata["n_sr"]),
            "intervals": cdata["intervals"],
            "floors": cdata["floors"],
            "raw_fail_near_counts": cdata.get("raw_fail_near_counts"),
            "tf_mode": cdata.get("tf_mode", tpl.TF_FORM),
            "tfmc_order": int(cdata.get("tfmc_order", (cdata.get("tf_uncertainty") or {}).get("tfmc_order", tpl.TFMC_ORDER))),
            "tf_ftest": cdata.get("tf_ftest"),
            "tf_uncertainty": cdata.get("tf_uncertainty"),
            "qcd_nonclosure": cdata.get("qcd_nonclosure"),
            "fail_far_crosscheck": cdata["fail_far_crosscheck"],
            "syst_diagnostics": cdata["syst_diagnostics"],
        }

    summed_floors = bundle["summed_floors_summary"]
    summed_floors_binding = bool(summed_floors["binding"])
    summed_floors_passed = bool(summed_floors["all_categories_pass"])
    if summed_floors_binding:
        floor_gate_status = "PASSED_BINDING_5FOLD_FLOORS" if summed_floors_passed else "FAILED_BINDING_5FOLD_FLOORS"
    else:
        floor_gate_status = "SINGLE_FOLD_PILOT_NON_BINDING"

    # Stage-3 gate evaluation per fold: any fold with va_fit_ok=False, used_nonconverged_spur_fallback=True,
    # spur_mu_at_bound=True, or max|Z_spur| >= 1.0 fails the Stage-3 gate and is never counted as passing.
    gates_raw = bundle.get("stage3_gates_by_fold") or {}
    stage3_gates_by_fold: dict[str, Any] = {}
    stage3_gate_failed_folds: list[dict[str, Any]] = []
    for f_i in bundle["folds"]:
        g = gates_raw.get(int(f_i))
        if g is None:
            g = gates_raw.get(str(int(f_i)))
        if g is None:
            reasons = ["missing_stage3_gate_metadata"] if not allow_dev_pilot else []
            g_rec = {
                "stage3_gate_passed": False if not allow_dev_pilot else True,
                "stage3_gate_reasons": reasons,
                "missing_metadata": True,
            }
        else:
            va_ok = bool(g.get("va_fit_ok", False))
            sup_ok_raw = g.get("support_constraint_ok")
            sup_ok = True if sup_ok_raw is None else bool(sup_ok_raw)
            if "support_constraint_violated" in (g.get("stage3_gate_reasons") or []):
                sup_ok = False
            fb = bool(g.get("used_nonconverged_spur_fallback", False))
            at_bnd = bool(g.get("any_mu_at_bound", False)) or ("spur_mu_at_bound" in (g.get("stage3_gate_reasons") or []))
            mz = float(g.get("max_abs_z_spur", float("nan")))
            thr = float(g.get("max_z_spur_threshold", 1.0))
            reasons = []
            if not va_ok:
                reasons.append("va_fit_ok_false")
            if not sup_ok:
                reasons.append("support_constraint_violated")
            if fb:
                reasons.append("used_nonconverged_spur_fallback")
            if at_bnd:
                reasons.append("spur_mu_at_bound")
            if (not math.isfinite(mz)) or (mz >= thr):
                reasons.append("max_abs_z_spur_ge_1")
            g_rec = {
                "stage3_gate_passed": bool(len(reasons) == 0),
                "stage3_gate_reasons": reasons,
                "va_fit_ok": va_ok,
                "support_constraint_ok": sup_ok_raw,
                "used_nonconverged_spur_fallback": fb,
                "any_mu_at_bound": at_bnd,
                "max_abs_z_spur": mz,
                "max_z_spur_threshold": thr,
                "spur_diagnostics": g.get("spur_diagnostics"),
            }
        stage3_gates_by_fold[str(int(f_i))] = g_rec
        if not bool(g_rec["stage3_gate_passed"]):
            stage3_gate_failed_folds.append({"fold": int(f_i), "reasons": g_rec["stage3_gate_reasons"]})

    support_val = tpl.validate_template_support(bundle, raise_on_fail=False)
    both_sides_ok = bool(support_val["both_sides_ok"])
    stage3_gate_all_folds_passed = bool(len(stage3_gate_failed_folds) == 0 and len(stage3_gates_by_fold) > 0)
    all_breakdown_fit_ok = bool(all(bool(r["fit_ok"]) for r in breakdown.values()))
    overall_gate_passed = bool(
        stage3_gate_all_folds_passed
        and parity_pass
        and all_breakdown_fit_ok
        and both_sides_ok
        and ((not summed_floors_binding) or summed_floors_passed)
    )

    summary = {
        "arm": bundle["arm"],
        "fit_var": bundle["fit_var"],
        "split_mode": bundle["split_mode"],
        "folds_used": bundle["folds"],
        "single_fold_pilot_scaled_to_5x": len(bundle["folds"]) < 5,
        "variance_mode": bundle["variance_mode"],
        "variance_mode_rule": bundle.get("variance_mode_rule"),
        "variance_mode_decided_by": bundle.get("variance_mode_decided_by"),
        "reused_primary_tfmc_orders": bundle.get("reused_primary_tfmc_orders"),
        "tf_mode": bundle.get("tf_mode", tpl.TF_FORM),
        "tfmc_order_by_cat": {c: int(bundle["categories"][c]["tfmc_order"]) for c in bundle["categories"]},
        "tf_order_rule": bundle.get("tf_order_rule", tpl.get_tf_order_rule_metadata()),
        "qcd_nc_tf_fit_mode": bundle.get("qcd_nc_tf_fit_mode", tpl.DEFAULT_QCD_NC_TF_FIT_MODE),
        "enabled_nuisances": bundle["enabled_nuisances"],
        "qcd_nonclosure": {c: bundle["categories"][c].get("qcd_nonclosure") for c in bundle["categories"]},
        "support_constraint_status": {
            "all_folds_ok": all(
                bool(g.get("support_constraint_ok", True))
                for g in stage3_gates_by_fold.values()
                if isinstance(g, dict)
            ),
            "by_fold": {
                k: g.get("support_constraint_ok")
                for k, g in stage3_gates_by_fold.items()
                if isinstance(g, dict)
            },
        },
        "fail_near_min_vsc": float(bundle.get("fail_near_min_vsc", tpl.FAIL_NEAR_VSC_MIN)),
        "fail_subband_edges": bundle.get("fail_subband_edges", list(tpl.FAIL_SUBBAND_EDGES)),
        "allow_dev_pilot": bool(allow_dev_pilot),
        "dev_single_model_all_folds": bundle["dev_single_model_all_folds"],
        "data_scale_info": bundle["data_scale_info"],
        "labels": bundle["labels"],
        "mreg_jms_jmr_proxy": bundle.get("mreg_jms_jmr_proxy"),
        "summed_floors": summed_floors,
        "summed_floors_binding": summed_floors_binding,
        "summed_floors_passed": summed_floors_passed,
        "both_sides_support_passed": both_sides_ok,
        "support_validation": support_val,
        "floor_gate_status": floor_gate_status,
        "stage3_gates_by_fold": stage3_gates_by_fold,
        "stage3_gate_failed_folds": stage3_gate_failed_folds,
        "stage3_gate_all_folds_passed": stage3_gate_all_folds_passed,
        "overall_gate_passed": overall_gate_passed,
        "test_fold_closure": jax_res.get("closure"),
        "parity": {
            "full_nominal": {
                "Z_JAX": z_jax_full,
                "Z_Combine_S1": z_comb_full,
                "abs_diff": dz_full,
                "parity_tol": float(parity_tol),
                "parity_pass": parity_pass,
                "jax_fit_ok": bool(jax_res["full_nominal"]["fit_ok"]),
                "combine_fit_ok": bool(breakdown["full_nominal"]["fit_ok"]),
            },
            "inf_mc": {
                "Z_JAX": z_jax_inf,
                "Z_Combine_S1": z_comb_inf,
                "abs_diff": dz_inf,
                "jax_fit_ok": bool(jax_res["inf_mc"]["fit_ok"]),
                "combine_fit_ok": bool(breakdown["inf_mc"]["fit_ok"]),
            },
            **(
                {
                    "freeze_qcd_nc": {
                        "Z_JAX": float(jax_res["freeze_qcd_nc"]["Z_JAX"]),
                        "Z_Combine_S1": float(breakdown["freeze_qcd_nc"]["Z"]),
                        "abs_diff": abs(float(jax_res["freeze_qcd_nc"]["Z_JAX"]) - float(breakdown["freeze_qcd_nc"]["Z"])),
                        "jax_fit_ok": bool(jax_res["freeze_qcd_nc"]["fit_ok"]),
                        "combine_fit_ok": bool(breakdown["freeze_qcd_nc"]["fit_ok"]),
                    }
                }
                if ("freeze_qcd_nc" in jax_res and "freeze_qcd_nc" in breakdown)
                else {}
            ),
        },
        "all_breakdown_fit_ok": all_breakdown_fit_ok,
        "breakdown": breakdown,
        "categories": cat_summaries,
        "combine_channel_names": ws_info["combine_channel_names"],
        "workspace": ws_info,
        "runtime_provenance": tpl.collect_runtime_provenance(),
    }
    (out_p / "combine_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[Combine Eval done] arm={bundle['arm']} var={bundle['fit_var']} mode={bundle['variance_mode']} "
        f"Z_JAX={z_jax_full:.5f} Z_Comb={z_comb_full:.5f} |dZ|={dz_full:.2e} parity={parity_pass}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold-dirs", type=Path, nargs="+", default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--allow-dev-pilot", action="store_true")
    ap.add_argument("--allow-single-fold-pilot", action="store_true")
    ap.add_argument("--parity-tol", type=float, default=5e-3)
    ap.add_argument("--override-variance-mode", type=str, default=None, choices=("scaled_current",))
    ap.add_argument("--jax-eval-only", action="store_true")
    ap.add_argument("--jax-npz", type=Path, default=None)
    ap.add_argument("--jax-meta", type=Path, default=None)
    args = ap.parse_args()

    if args.jax_eval_only:
        assert args.jax_npz is not None and args.jax_meta is not None
        res = _eval_jax_parity_local(args.jax_npz, args.jax_meta)
        print("JAX_PARITY_JSON:" + json.dumps(res), flush=True)
        return

    if not args.fold_dirs or args.out_dir is None:
        ap.error("--fold-dirs and --out-dir are required unless --jax-eval-only is set")
    evaluate_combine(
        args.fold_dirs,
        args.out_dir,
        allow_dev_pilot=args.allow_dev_pilot,
        allow_single_fold_pilot=args.allow_single_fold_pilot,
        parity_tol=args.parity_tol,
        override_variance_mode=args.override_variance_mode,
    )


if __name__ == "__main__":
    main()
