"""Stage 3: Fail_near lower-edge scan driver and full-chain runner at any chosen edge.

Reuses `v26_diffopt_fit`, `templates_v26`, and `v26_combine_eval` directly (no copied logic):
  - `scan`: runs DiffOpt once at the reference edge (0.01) to freeze per-fold SRs,
    accumulates Pass MC/Data once per fold, sweeps `fail_near_min_vsc in (0.01, 0.02, 0.03, 0.05)`,
    evaluates exact discrete `va_fold` closure (`stage3_gate`) and full Combine v11.1.0 S1
    per edge, reports the full per-edge table, and prints the flagged OQ-9 proposal
    without writing any configuration file.
  - `full-chain`: runs full DiffOpt re-optimisation + Combine S1 at any chosen edge in
    `(0.01, 0.02, 0.03, 0.05)`.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

_WORK_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WORK_DIR.parents[1]
_SRC = _REPO_ROOT / "src"
for _p in (str(_SRC), str(_WORK_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage34 import templates_v26 as tpl  # noqa: E402
from stage34 import v26_combine_eval as ceval  # noqa: E402
from stage34 import v26_diffopt_fit as dopt  # noqa: E402
from stage34.score_cache_builder import (  # noqa: E402
    DEFAULT_JMS_JMR_JSON,
    FAIL_NEAR_VSC_MIN,
    VALID_FAIL_NEAR_MIN_VSC,
    ensure_empty_output_dir,
    validate_fail_near_min_vsc,
)

OQ9_RULE_TEXT = (
    "Largest expected full-systematics Combine S1 significance among edges whose evaluated folds "
    "all pass stage3_gate (va_fit_ok and max|Z_spur| < 1.0); if none passes, report 'no edge passes' and stop."
)
OQ9_DECIDED_BY = "user #238"


def _edge_tag(edge: float) -> str:
    return f"{edge:.2f}".replace(".", "p")


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty integer list, got {raw!r}")
    return vals


def _parse_edge_list(raw: str) -> list[float]:
    edges: list[float] = []
    for tok in raw.split(","):
        if not tok.strip():
            continue
        val, _ = validate_fail_near_min_vsc(float(tok.strip()))
        if val not in edges:
            edges.append(val)
    if not edges:
        raise ValueError(f"Expected non-empty edge list in {VALID_FAIL_NEAR_MIN_VSC}, got {raw!r}")
    return edges


def select_fail_near_edge(edge_entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Select the Fail_near lower edge per binding user decision #238 (OQ-9).

    Rule: among edges whose evaluated folds all pass `stage3_gate` and whose Combine S1
    full_nominal fit succeeds (`fit_ok=True`), select the edge with the largest Combine S1 Z.
    If none passes, report `"no edge passes"` and `stop_recommended=True`.
    """
    passing: list[dict[str, Any]] = []
    for ent in edge_entries:
        gate_ok = bool(ent.get("stage3_gate_all_folds_passed", False))
        fit_ok = bool(ent.get("combine_full_nominal_fit_ok", False))
        floors_ok = (not bool(ent.get("summed_floors_binding", False))) or bool(ent.get("summed_floors_passed", True))
        z_val = float(ent.get("Z_combine_s1", float("nan")))
        if gate_ok and fit_ok and floors_ok and math.isfinite(z_val):
            passing.append(ent)

    if not passing:
        return {
            "status": "no edge passes",
            "selected_edge": None,
            "selected_Z_combine_s1": None,
            "passing_edges": [],
            "rule": OQ9_RULE_TEXT,
            "decided_by": OQ9_DECIDED_BY,
            "stop_recommended": True,
        }

    best = max(passing, key=lambda e: float(e["Z_combine_s1"]))
    return {
        "status": "selected",
        "selected_edge": float(best["edge"]),
        "selected_Z_combine_s1": float(best["Z_combine_s1"]),
        "passing_edges": [float(e["edge"]) for e in passing],
        "rule": OQ9_RULE_TEXT,
        "decided_by": OQ9_DECIDED_BY,
        "stop_recommended": False,
    }


def compute_oq9_proposal(edge_entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Backward-compatible wrapper around `select_fail_near_edge` (OQ-9 decided in #238)."""
    dec = select_fail_near_edge(edge_entries)
    return {
        **dec,
        "proposed_edge": dec["selected_edge"],
        "proposed_Z_combine_s1": dec["selected_Z_combine_s1"],
    }


def _load_verified_ref_diffopt(
    ref_dirs: Sequence[str | Path],
    fold_list: Sequence[int],
    *,
    fit_var: str,
    split_mode: str,
    variance_mode: str,
    k_by_cat: dict[str, int],
    ref_edge: float,
) -> dict[int, dict[str, Any]]:
    if len(ref_dirs) != len(fold_list):
        raise ValueError(
            f"--ref-diffopt-dirs count ({len(ref_dirs)}) must match --folds ({len(fold_list)})"
        )
    out: dict[int, dict[str, Any]] = {}
    for fd in ref_dirs:
        p = Path(fd)
        frz = json.loads((p / "frozen_thresholds.json").read_text())
        opt_p = p / "opt_summary.json"
        opt = json.loads(opt_p.read_text()) if opt_p.is_file() else frz
        tf = int(frz["test_fold"])
        if tf not in fold_list or tf in out:
            raise ValueError(f"Unexpected or duplicate test_fold={tf} in {p}")
        if frz["fit_var"] != fit_var:
            raise ValueError(f"fit_var mismatch in {p}: {frz['fit_var']} != {fit_var}")
        if frz["split_mode"] != split_mode:
            raise ValueError(f"split_mode mismatch in {p}: {frz['split_mode']} != {split_mode}")
        if frz["variance_mode"] != variance_mode:
            raise ValueError(f"variance_mode mismatch in {p}: {frz['variance_mode']} != {variance_mode}")
        if frz["k_by_cat"] != k_by_cat:
            raise ValueError(f"k_by_cat mismatch in {p}: {frz['k_by_cat']} != {k_by_cat}")
        if abs(float(frz["fail_near_min_vsc"]) - float(ref_edge)) > 1e-12:
            raise ValueError(f"ref_edge mismatch in {p}: {frz['fail_near_min_vsc']} != {ref_edge}")
        out[tf] = opt
    return out


def _format_edge_scan_markdown(summary: dict[str, Any]) -> str:
    dec = summary["oq9_decision"]
    lines: list[str] = [
        f"# Fail_near Lower-Edge Scan Summary ({summary['arm']} | {summary['fit_var']} | {summary['split_mode']} | {summary['variance_mode']})",
        "",
        f"- **Reference SR optimisation edge:** `{summary['ref_edge']:.2f}` (SR definitions frozen across scanned edges)",
        f"- **Folds:** `{summary['folds']}`",
        f"- **TF form:** `{summary.get('tf_mode', tpl.TF_FORM)}`",
        f"- **TF order rule:** `{summary.get('tf_order_rule', tpl.get_tf_order_rule_metadata())}`",
        f"- **Hard support & qcd_nc mode:** `enforce_hard_support={summary.get('enforce_hard_support', True)}`, `qcd_nc_tf_fit_mode={summary.get('qcd_nc_tf_fit_mode', tpl.DEFAULT_QCD_NC_TF_FIT_MODE)}`",
        f"- **Labels:** `{summary['labels']}`",
        f"- **OQ-9 decision (`{dec['decided_by']}`):** `{dec['status']}` | selected_edge=`{dec['selected_edge']}` | Z_Combine_S1=`{dec['selected_Z_combine_s1']}` | stop_recommended=`{dec['stop_recommended']}`",
        f"- **Rule:** {dec['rule']}",
    ]
    sc_ref = summary.get("scaled_current_reference")
    if sc_ref is not None:
        p_full = sc_ref["parity"]["full_nominal"]
        lines.append(
            f"- **Embedded `scaled_current` reference ({dopt.VARIANCE_MODE_DECIDED_BY}):** "
            f"Z_Comb={p_full['Z_Combine_S1']:.5f} | Z_JAX={p_full['Z_JAX']:.5f} | |dZ|={p_full['abs_diff']:.2e} "
            f"| parity={p_full['parity_pass']} | floor_gate={sc_ref.get('floor_gate_status')} "
            f"| TF_orders={sc_ref.get('reused_primary_tfmc_orders')}"
        )
    lines.extend([
        "",
        "## Overview per Edge",
        "",
        "| Edge | Fail_near Band | Fold Gates (all pass?) | Both-Sides SB | Worst max\\|Z_spur\\| | Fail_near Data (tot / win) | Fail_near MC (QCD / EWK / tot) | Min Floor (QCD_pk / Data_SB) | Max rel TF unc (shape / stat / tot) | Z_Comb S1 (inf_mc) | Z_JAX (\\|dZ\\|) | Max \\|Fail_far rel_diff_win\\| |",
        "|---:|---|---|---|---:|---|---|---|---:|---:|---:|---:|",
    ])
    for ent in summary["edges_summary"]:
        fg_parts = [f"f{f}:{'PASS' if g['stage3_gate_passed'] else 'FAIL'}" for f, g in sorted(ent["per_fold_gates"].items())]
        fg_str = f"{','.join(fg_parts)} ({ent['stage3_gate_all_folds_passed']})"
        rc = ent["raw_fail_near_counts_total"]
        lines.append(
            f"| {ent['edge']:.2f} | [{ent['edge']:.2f}, 0.10) | {fg_str} | {ent.get('both_sides_support_passed', False)} | {ent['max_abs_z_spur_across_folds']:.4f} | "
            f"{rc['data_total']:,} / {rc['data_window']:,} | "
            f"{rc['mc_qcd_total']:,} / {rc['mc_ewk_total']:,} / {rc['mc_total']:,} | "
            f"{ent['min_raw_qcd_pk']} / {ent['min_raw_data_sb']} | "
            f"{ent['max_rel_sigma_tf_shape_win']:.4f} / {ent['max_rel_sigma_fail_stat_win']:.4f} / {ent['max_rel_sigma_tf_total_win']:.4f} | "
            f"{ent['Z_combine_s1']:.5f} ({ent['Z_combine_inf_mc']:.5f}) | "
            f"{ent['Z_jax_s1']:.5f} ({ent['parity_abs_diff']:.2e}) | "
            f"{ent['max_abs_fail_far_rel_diff_win']:.4f} |"
        )

    lines.extend(["", "## Per-Category and Per-SR Detail", ""])
    lines.append(
        "| Edge | Category | Fail_near Data (tot / win) | Fail_near MC (QCD / EWK) | SR Floors QCD_pk / Data_SB | TF chi2/ndf | rel_sigma_tf (shape / stat / tot) | Fail_far rel_diff_win (per SR) |"
    )
    lines.append("|---:|---|---|---|---|---|---:|---|")
    for ent in summary["edges_summary"]:
        for cname, cdet in ent["categories_detail"].items():
            rc = cdet["raw_fail_near_counts"] or {}
            fl = cdet["floors"]
            tfu = cdet["tf_uncertainty"] or {}
            ff_s = ", ".join(f"sr{r['sr']}:{r['rel_diff_win']:+.3f}" for r in cdet["fail_far_crosscheck"]["per_sr_window"])
            lines.append(
                f"| {ent['edge']:.2f} | {cname} | {rc.get('data_total', 0):,} / {rc.get('data_window', 0):,} | "
                f"{rc.get('mc_qcd_total', 0):,} / {rc.get('mc_ewk_total', 0):,} | "
                f"{fl['n_raw_qcd_pk']} / {fl['n_raw_data_sb']} | {tfu.get('chi2_ndf', 'n/a')} | "
                f"{tfu.get('rel_sigma_tf_shape_win', 0.0):.4f} / {tfu.get('rel_sigma_fail_stat_win', 0.0):.4f} / {tfu.get('rel_sigma_tf_total_win', 0.0):.4f} | "
                f"{ff_s} |"
            )

    return "\n".join(lines) + "\n"


def run_edge_scan(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    out_dir: str | Path,
    fit_var: str,
    split_mode: str,
    k_by_cat: dict[str, int],
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    variance_mode: str = "projected_run3",
    edges: Sequence[float] = VALID_FAIL_NEAR_MIN_VSC,
    ref_edge: float = FAIL_NEAR_VSC_MIN,
    ref_diffopt_dirs: Sequence[str | Path] | None = None,
    enabled_nuisances: Sequence[str] = tpl.ALL_15_NUISANCES,
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    enforce_hard_support: bool = True,
    min_sb_bins_extra: int = 0,
    steps: int = 60,
    lr: float = 0.04,
    tau_start: float = 0.35,
    tau_end: float = 0.03,
    eval_every: int = 10,
    lambda_spur: float = 1.0,
    lambda_floor: float = 10.0,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    n_score_bins: int = 384,
    allow_dev_pilot: bool = False,
    allow_single_fold_pilot: bool = False,
    parity_tol: float = 5e-3,
    xsec_unc_json: str | Path = tpl.DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = tpl.DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Run the Fail_near lower-edge scan with frozen reference SRs and flag the OQ-9 proposal."""
    if not bool(enforce_hard_support):
        raise ValueError("enforce_hard_support=False is disabled by #250 Q4 (both-sides Data-SB support is mandatory).")
    if str(variance_mode) != "projected_run3":
        raise ValueError(
            f"Standalone edge scan under variance_mode={variance_mode!r} is disabled by {dopt.VARIANCE_MODE_DECIDED_BY}: "
            f"{dopt.VARIANCE_MODE_RULE}"
        )
    enabled_list = tpl._validate_enabled_nuisances(enabled_nuisances)
    qcd_nc_mode = tpl.validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    t0 = time.monotonic()
    out_p = ensure_empty_output_dir(out_dir)
    enabled_list = tpl._validate_enabled_nuisances(enabled_nuisances)
    qcd_nc_mode = tpl.validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    prov = tpl.collect_runtime_provenance()
    ref_e, _ = validate_fail_near_min_vsc(ref_edge)
    edge_list = [validate_fail_near_min_vsc(e)[0] for e in edges]
    fold_list = sorted({int(f) for f in folds})
    if not fold_list or any(f < 0 or f > 4 for f in fold_list):
        raise ValueError(f"Invalid folds {folds}")
    if len(fold_list) < 5 and not allow_single_fold_pilot:
        raise RuntimeError(f"Production edge scan requires all 5 folds [0..4], got {fold_list}")

    # 1. Reference DiffOpt per fold at `ref_edge` (default 0.01)
    if ref_diffopt_dirs:
        ref_summaries = _load_verified_ref_diffopt(
            ref_diffopt_dirs,
            fold_list,
            fit_var=fit_var,
            split_mode=split_mode,
            variance_mode=variance_mode,
            k_by_cat=k_by_cat,
            ref_edge=ref_e,
        )
    else:
        ref_summaries = {}
        ref_root = out_p / f"ref_edge_{_edge_tag(ref_e)}"
        ref_root.mkdir(parents=True, exist_ok=True)
        for tf in fold_list:
            ref_summaries[tf] = dopt.run_diffopt_fold(
                mc_cache_dir=mc_cache_dir,
                data_prepass_dir=data_prepass_dir,
                data_scored_dir=data_scored_dir,
                prod_out=prod_out,
                out_dir=ref_root / f"fold_{tf}",
                fit_var=fit_var,
                split_mode=split_mode,
                test_fold=tf,
                k_by_cat=k_by_cat,
                variance_mode=variance_mode,
                enabled_nuisances=enabled_list,
                qcd_nc_tf_fit_mode=qcd_nc_mode,
                enforce_hard_support=enforce_hard_support,
                min_sb_bins_extra=min_sb_bins_extra,
                fail_near_min_vsc=ref_e,
                steps=steps,
                lr=lr,
                tau_start=tau_start,
                tau_end=tau_end,
                eval_every=eval_every,
                lambda_spur=lambda_spur,
                lambda_floor=lambda_floor,
                min_raw_qcd_pk=min_raw_qcd_pk,
                min_raw_data_sb=min_raw_data_sb,
                n_score_bins=n_score_bins,
                allow_dev_pilot=allow_dev_pilot,
                xsec_unc_json=xsec_unc_json,
                data_tasks_json=data_tasks_json,
            )

    # Check if any fold's reference DiffOpt failed to produce a passing OQ-10 checkpoint
    failed_ref_folds = [
        tf for tf in fold_list
        if (ref_summaries[tf].get("aligned_intervals") is None)
        or (not bool(ref_summaries[tf].get("stage3_gate", {}).get("stage3_gate_passed", False)))
        and ref_summaries[tf].get("best_va_checkpoint") is None
    ]
    if failed_ref_folds:
        ref0 = ref_summaries[fold_list[0]]
        per_fold_gates_fail = {str(tf): ref_summaries[tf]["stage3_gate"] for tf in fold_list}
        oq9_decision = select_fail_near_edge([])
        decision_payload = {
            "arm": ref0["arm"],
            "fit_var": fit_var,
            "split_mode": split_mode,
            "k_by_cat": k_by_cat,
            "folds": fold_list,
            "variance_mode": variance_mode,
            "tf_order_rule": tpl.get_tf_order_rule_metadata(),
            "qcd_nc_tf_fit_mode": qcd_nc_mode,
            "enforce_hard_support": bool(enforce_hard_support),
            "enabled_nuisances": enabled_list,
            "support_constraint": {str(tf): ref_summaries[tf].get("support_constraint") for tf in fold_list},
            "qcd_nonclosure": None,
            "ref_edge": float(ref_e),
            "edges_scanned": [float(e) for e in edge_list],
            "failed_ref_diffopt_folds": failed_ref_folds,
            "per_fold_ref_gates": per_fold_gates_fail,
            **oq9_decision,
        }
        summary_fail: dict[str, Any] = {
            "scan_type": "fail_near_lower_edge_scan",
            "arm": ref0["arm"],
            "fit_var": fit_var,
            "split_mode": split_mode,
            "k_by_cat": k_by_cat,
            "folds": fold_list,
            "variance_mode": variance_mode,
            "variance_mode_rule": dopt.VARIANCE_MODE_RULE,
            "variance_mode_decided_by": dopt.VARIANCE_MODE_DECIDED_BY,
            "tf_order_rule": tpl.get_tf_order_rule_metadata(),
            "qcd_nc_tf_fit_mode": qcd_nc_mode,
            "enforce_hard_support": bool(enforce_hard_support),
            "enabled_nuisances": enabled_list,
            "support_constraint": {str(tf): ref_summaries[tf].get("support_constraint") for tf in fold_list},
            "qcd_nonclosure": None,
            "ref_edge": float(ref_e),
            "edges_scanned": [float(e) for e in edge_list],
            "labels": ref0["labels"],
            "mreg_jms_jmr_proxy": ref0["mreg_jms_jmr_proxy"],
            "data_scale_info": ref0["data_scale_info"],
            "failed_ref_diffopt_folds": failed_ref_folds,
            "per_fold_ref_gates": per_fold_gates_fail,
            "edge001_va_crosscheck": {},
            "edges_summary": [],
            "selected_edge": None,
            "scaled_current_reference": None,
            "oq9_decision": oq9_decision,
            "runtime_provenance": prov,
            "timing_s": {"total_s": round(time.monotonic() - t0, 3)},
        }
        md_lines = [
            f"# Fail_near Lower-Edge Scan Summary ({ref0['arm']} | {fit_var} | {split_mode} | {variance_mode})",
            "",
            f"- **Reference DiffOpt failed OQ-10 closure on folds:** `{failed_ref_folds}` (no checkpoint passes `va_fit_ok` and `max|Z_spur| < 1.0`).",
            f"- **OQ-9 decision (`{OQ9_DECIDED_BY}`):** `no edge passes` | `selected_edge=None` | `stop_recommended=True`",
            "",
        ]
        md_text = "\n".join(md_lines)
        (out_p / "edge_scan_summary.json").write_text(json.dumps(summary_fail, indent=2))
        (out_p / "edge_decision.json").write_text(json.dumps(decision_payload, indent=2))
        (out_p / "edge_scan_table.md").write_text(md_text)
        print(md_text, flush=True)
        print(
            f"[OQ-9 Decision | {OQ9_DECIDED_BY}] status=no edge passes selected_edge=None "
            f"stop_recommended=True (ref DiffOpt failed closure on folds {failed_ref_folds})",
            flush=True,
        )
        return summary_fail

    # Release DiffOpt 384-bin JIT caches before Pass template accumulation
    tpl.release_jax_caches_and_check_maps("edge_scan:after_ref_diffopt", clear_caches=True)

    # 2. Accumulate Pass once per fold (va_fold + test_fold) and assemble each edge
    fold_tpl_dirs_by_edge: dict[float, list[Path]] = {e: [] for e in edge_list}
    va_closures_by_edge: dict[float, dict[int, Any]] = {e: {} for e in edge_list}
    edge001_va_crosscheck: dict[str, Any] = {}
    ref_meta_src: dict[str, Any] | None = None

    for tf in fold_list:
        raw_iv = ref_summaries[tf]["aligned_intervals"]
        intervals_by_cat = {c: [(float(a), float(b)) for a, b in ivs] for c, ivs in raw_iv.items()}

        fold_states = dopt.accumulate_va_tr_nt_pass_states(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            fit_var=fit_var,
            split_mode=split_mode,
            test_fold=int(tf),
            intervals_by_cat=intervals_by_cat,
            variance_mode=variance_mode,
            enabled_nuisances=enabled_list,
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
            jms_jmr_json=jms_jmr_json,
            include_non_test_and_test=True,
        )
        tr_folds = fold_states["tr_folds"]
        non_test_folds = fold_states["non_test_folds"]
        va_pass_state = fold_states["va_pass_state"]
        tr_pass_state = fold_states["tr_pass_state"]
        non_test_ps = fold_states["non_test_pass_state"]
        test_pass_state = fold_states["test_pass_state"]
        if ref_meta_src is None:
            ref_meta_src = {
                "arm": test_pass_state["mc_mf"]["arm"],
                "labels": test_pass_state["labels"],
                "mreg_jms_jmr_proxy": test_pass_state["proxy_meta"],
                "data_scale_info": test_pass_state["scale_info"],
            }

        for edge in edge_list:
            va_bundle: dict[str, Any] | None = None
            nt_support_bundle: dict[str, Any] | None = None
            va_tfmc_order_by_cat: dict[str, int] | None = None
            tr_qcd_map, tr_oof_qcd_map, tr_r_base_map = (
                dopt.build_oof_qcd_context_from_pass_state(
                    tr_pass_state,
                    tr_folds,
                    fail_near_min_vsc=edge,
                )
                if tr_pass_state is not None
                else (None, None, None)
            )
            nt_qcd_map, nt_oof_qcd_map, nt_r_base_map = dopt.build_oof_qcd_context_from_pass_state(
                non_test_ps,
                non_test_folds,
                fail_near_min_vsc=edge,
            )
            try:
                nt_support_bundle = tpl._assemble_bundle_from_pass_and_fail(
                    non_test_ps,
                    fail_near_min_vsc=edge,
                    allow_zero_sr_qcd=True,
                    tfmc_order_by_cat=None,
                    qcd_nc_tf_fit_mode=qcd_nc_mode,
                    non_test_qcd_ts2_by_cat=(nt_qcd_map if "qcd_nc" in enabled_list else None),
                    non_test_r_base_by_cat=(nt_r_base_map if "qcd_nc" in enabled_list else None),
                    oof_mc_qcd_by_cat=nt_oof_qcd_map,
                )
                va_bundle = tpl._assemble_bundle_from_pass_and_fail(
                    va_pass_state,
                    fail_near_min_vsc=edge,
                    allow_zero_sr_qcd=True,
                    tfmc_order_by_cat=None,
                    qcd_nc_tf_fit_mode=qcd_nc_mode,
                    non_test_qcd_ts2_by_cat=tr_qcd_map,
                    non_test_r_base_by_cat=tr_r_base_map,
                    oof_mc_qcd_by_cat=tr_oof_qcd_map,
                )
                va_closure = dopt.evaluate_bundle_va_closure(
                    va_bundle,
                    support_bundle=nt_support_bundle,
                )
                va_tfmc_order_by_cat = dict(va_closure["tfmc_order_by_cat"])
                ref_sup = ref_summaries[tf].get("stage3_gate") or {}
                if abs(edge - ref_e) <= 1e-12 and "support_constraint_ok" in ref_sup:
                    es_sup_ok = bool(va_closure["stage3_gate"].get("support_constraint_ok"))
                    ref_sup_ok = bool(ref_sup["support_constraint_ok"])
                    if es_sup_ok != ref_sup_ok:
                        raise RuntimeError(
                            f"Edge-scan va support mismatch against ref DiffOpt on fold={tf} edge={edge}: "
                            f"edge_scan_support_ok={es_sup_ok} != ref_support_ok={ref_sup_ok}"
                        )
            except tpl.TfAbcdFitError as exc:
                va_closure = {
                    "va_Z": float("nan"),
                    "z_ok": False,
                    "va_fit_ok": False,
                    "va_Z_spur": {},
                    "va_mu_spur": {},
                    "spur_diagnostics": {},
                    "any_mu_at_bound": False,
                    "tfmc_order_by_cat": {},
                    "error": str(exc),
                    "stage3_gate": {
                        "stage3_gate_passed": False,
                        "stage3_gate_reasons": ["va_tf_fit_error"],
                        "va_fit_ok": False,
                        "used_nonconverged_spur_fallback": False,
                        "any_mu_at_bound": False,
                        "max_abs_z_spur": float("nan"),
                        "max_z_spur_threshold": 1.0,
                    },
                }
                va_tfmc_order_by_cat = ref_summaries[tf].get("tfmc_order_by_cat")

            va_closures_by_edge[edge][tf] = va_closure
            if abs(edge - ref_e) <= 1e-12 and "post_projection_va" in ref_summaries[tf]:
                opt_va = ref_summaries[tf]["post_projection_va"]
                opt_sp = opt_va.get("va_Z_spur", {})
                opt_max_sp = max((abs(float(v)) for v in opt_sp.values()), default=float("nan"))
                disc_max_sp = float(va_closure["stage3_gate"]["max_abs_z_spur"])
                edge001_va_crosscheck[str(tf)] = {
                    "opt_post_projection_va_Z": float(opt_va["va_Z"]),
                    "discrete_va_Z": float(va_closure["va_Z"]),
                    "abs_diff_va_Z": abs(float(opt_va["va_Z"]) - float(va_closure["va_Z"])),
                    "opt_post_projection_max_abs_z_spur": float(opt_max_sp),
                    "discrete_max_abs_z_spur": disc_max_sp,
                    "abs_diff_max_abs_z_spur": abs(float(opt_max_sp) - disc_max_sp),
                    "opt_va_Z_spur": opt_sp,
                    "discrete_va_Z_spur": va_closure["va_Z_spur"],
                    "opt_va_fit_ok": bool(opt_va["va_fit_ok"]),
                    "discrete_va_fit_ok": bool(va_closure["va_fit_ok"]),
                }

            test_bundle = tpl._assemble_bundle_from_pass_and_fail(
                test_pass_state,
                fail_near_min_vsc=edge,
                # One test fold per bundle (as in Step D): a signal region may be empty on a
                # single fold; the binding zero and floor checks act on the five-fold sum
                # (templates_v26.load_and_sum_fold_templates), user decision #241.
                allow_zero_sr_qcd=True,
                tfmc_order_by_cat=va_tfmc_order_by_cat,
                qcd_nc_tf_fit_mode=qcd_nc_mode,
                non_test_qcd_ts2_by_cat=(nt_qcd_map if "qcd_nc" in enabled_list else None),
                non_test_r_base_by_cat=(nt_r_base_map if "qcd_nc" in enabled_list else None),
                oof_mc_qcd_by_cat=nt_oof_qcd_map,
            )
            test_bundle["stage3_gate"] = va_closure["stage3_gate"]
            tpl_out = out_p / f"edge_{_edge_tag(edge)}" / f"fold_{tf}" / "test_fold_templates"
            tpl.save_fold_templates(test_bundle, tpl_out)
            fold_tpl_dirs_by_edge[edge].append(tpl_out)
            if va_bundle is not None:
                del va_bundle
            if nt_support_bundle is not None:
                del nt_support_bundle
            del test_bundle

        del va_pass_state, tr_pass_state, test_pass_state, non_test_ps
        gc.collect()

    # 3. Combine S1 evaluation per edge
    edge_entries: list[dict[str, Any]] = []
    for edge in edge_list:
        etag = _edge_tag(edge)
        comb_out = out_p / f"edge_{etag}" / "combine"
        comb_res = ceval.evaluate_combine(
            fold_tpl_dirs_by_edge[edge],
            comb_out,
            allow_dev_pilot=allow_dev_pilot,
            allow_single_fold_pilot=allow_single_fold_pilot,
            parity_tol=parity_tol,
        )

        tot_rc = {
            "data_total": 0,
            "data_window": 0,
            "mc_qcd_total": 0,
            "mc_qcd_window": 0,
            "mc_ewk_total": 0,
            "mc_ewk_window": 0,
            "mc_total": 0,
            "mc_window": 0,
        }
        min_qpk = 10 ** 9
        min_dsb = 10 ** 9
        max_tf_sh = 0.0
        max_tf_st = 0.0
        max_tf_tot = 0.0
        max_ff_rel = 0.0

        for cname, cdet in comb_res["categories"].items():
            rc = cdet.get("raw_fail_near_counts") or {}
            for k in tot_rc:
                tot_rc[k] += int(rc.get(k, 0))
            fl = cdet["floors"]
            min_qpk = min(min_qpk, int(fl["min_raw_qcd_pk"]))
            min_dsb = min(min_dsb, int(fl["min_raw_data_sb"]))
            tfu = cdet.get("tf_uncertainty") or {}
            max_tf_sh = max(max_tf_sh, float(tfu.get("rel_sigma_tf_shape_win", 0.0)))
            max_tf_st = max(max_tf_st, float(tfu.get("rel_sigma_fail_stat_win", 0.0)))
            max_tf_tot = max(max_tf_tot, float(tfu.get("rel_sigma_tf_total_win", 0.0)))
            for sr_r in cdet["fail_far_crosscheck"]["per_sr_window"]:
                max_ff_rel = max(max_ff_rel, abs(float(sr_r["rel_diff_win"])))

        per_fold_gates = {
            str(f): {
                **va_closures_by_edge[edge][f]["stage3_gate"],
                "va_Z": float(va_closures_by_edge[edge][f]["va_Z"]),
                "va_Z_spur": va_closures_by_edge[edge][f]["va_Z_spur"],
                "va_mu_spur": va_closures_by_edge[edge][f].get("va_mu_spur", {}),
                "va_sigma_mu_spur": va_closures_by_edge[edge][f].get("va_sigma_mu_spur", {}),
                "spur_diagnostics": va_closures_by_edge[edge][f].get("spur_diagnostics", {}),
                "any_mu_at_bound": bool(va_closures_by_edge[edge][f].get("any_mu_at_bound", False)),
                "tfmc_order_by_cat": va_closures_by_edge[edge][f].get("tfmc_order_by_cat", {}),
                **(
                    {"error": va_closures_by_edge[edge][f]["error"]}
                    if "error" in va_closures_by_edge[edge][f]
                    else {}
                ),
            }
            for f in fold_list
        }
        mz_vals = [float(g["max_abs_z_spur"]) for g in per_fold_gates.values()]
        worst_mz = float("nan") if any(not math.isfinite(x) for x in mz_vals) else max(mz_vals)

        edge_entries.append(
            {
                "edge": float(edge),
                "fail_near_band": [float(edge), 0.10],
                "fail_far_band": [0.0, float(edge)],
                "per_fold_gates": per_fold_gates,
                "stage3_gate_all_folds_passed": bool(comb_res["stage3_gate_all_folds_passed"]),
                "max_abs_z_spur_across_folds": worst_mz,
                "Z_combine_s1": float(comb_res["breakdown"]["full_nominal"]["Z"]),
                "Z_combine_inf_mc": float(comb_res["breakdown"]["inf_mc"]["Z"]),
                "Z_jax_s1": float(comb_res["parity"]["full_nominal"]["Z_JAX"]),
                "parity_abs_diff": float(comb_res["parity"]["full_nominal"]["abs_diff"]),
                "parity_pass": bool(comb_res["parity"]["full_nominal"]["parity_pass"]),
                "combine_full_nominal_fit_ok": bool(comb_res["breakdown"]["full_nominal"]["fit_ok"]),
                "all_breakdown_fit_ok": bool(comb_res["all_breakdown_fit_ok"]),
                "summed_floors": comb_res["summed_floors"],
                "summed_floors_binding": bool(comb_res["summed_floors_binding"]),
                "summed_floors_passed": bool(comb_res["summed_floors_passed"]),
                "both_sides_support_passed": bool(comb_res.get("both_sides_support_passed", False)),
                "support_validation": comb_res.get("support_validation"),
                "floor_gate_status": comb_res["floor_gate_status"],
                "tf_mode": comb_res.get("tf_mode", tpl.TF_FORM),
                "tfmc_order_by_cat": comb_res.get("tfmc_order_by_cat", {}),
                "qcd_nonclosure": comb_res.get("qcd_nonclosure"),
                "support_constraint_status": comb_res.get("support_constraint_status"),
                "test_fold_closure": comb_res.get("test_fold_closure"),
                "raw_fail_near_counts_total": tot_rc,
                "min_raw_qcd_pk": int(min_qpk),
                "min_raw_data_sb": int(min_dsb),
                "max_rel_sigma_tf_shape_win": max_tf_sh,
                "max_rel_sigma_fail_stat_win": max_tf_st,
                "max_rel_sigma_tf_total_win": max_tf_tot,
                "max_abs_fail_far_rel_diff_win": max_ff_rel,
                "categories_detail": comb_res["categories"],
                "combine_summary_path": str(comb_out / "combine_eval_summary.json"),
            }
        )

    oq9_decision = select_fail_near_edge(edge_entries)
    scaled_current_reference: dict[str, Any] | None = None
    if oq9_decision["selected_edge"] is not None:
        sel_e = float(oq9_decision["selected_edge"])
        sc_out = out_p / f"edge_{_edge_tag(sel_e)}" / "combine_scaled_current_ref"
        sc_comb = ceval.evaluate_combine(
            fold_tpl_dirs_by_edge[sel_e],
            sc_out,
            allow_dev_pilot=allow_dev_pilot,
            allow_single_fold_pilot=allow_single_fold_pilot,
            parity_tol=parity_tol,
            override_variance_mode="scaled_current",
        )
        scaled_current_reference = {
            "variance_mode": "scaled_current",
            "selected_edge": sel_e,
            "decided_by": dopt.VARIANCE_MODE_DECIDED_BY,
            "rule": dopt.VARIANCE_MODE_RULE,
            "reused_primary_tfmc_orders": sc_comb.get("reused_primary_tfmc_orders"),
            "overall_gate_passed": bool(sc_comb["overall_gate_passed"]),
            "floor_gate_status": sc_comb["floor_gate_status"],
            "parity": sc_comb["parity"],
            "breakdown": sc_comb["breakdown"],
            "test_fold_closure": sc_comb.get("test_fold_closure"),
            "combine_summary_path": str(sc_out / "combine_eval_summary.json"),
        }

    assert ref_meta_src is not None
    decision_payload = {
        "arm": ref_meta_src["arm"],
        "fit_var": fit_var,
        "split_mode": split_mode,
        "k_by_cat": k_by_cat,
        "folds": fold_list,
        "variance_mode": variance_mode,
        "variance_mode_rule": dopt.VARIANCE_MODE_RULE,
        "variance_mode_decided_by": dopt.VARIANCE_MODE_DECIDED_BY,
        "tf_mode": tpl.TF_FORM,
        "tf_order_rule": tpl.get_tf_order_rule_metadata(),
        "qcd_nc_tf_fit_mode": qcd_nc_mode,
        "enforce_hard_support": True,
        "enabled_nuisances": enabled_list,
        "support_constraint": {str(tf): ref_summaries[tf].get("support_constraint") for tf in fold_list},
        "both_sides_projection_stats": {str(tf): ref_summaries[tf].get("both_sides_projection_stats") for tf in fold_list},
        "ref_edge": float(ref_e),
        "edges_scanned": [float(e) for e in edge_list],
        **oq9_decision,
        "scaled_current_reference": scaled_current_reference,
        "runtime_provenance": prov,
    }
    summary: dict[str, Any] = {
        "scan_type": "fail_near_lower_edge_scan",
        "arm": ref_meta_src["arm"],
        "fit_var": fit_var,
        "split_mode": split_mode,
        "k_by_cat": k_by_cat,
        "folds": fold_list,
        "variance_mode": variance_mode,
        "variance_mode_rule": dopt.VARIANCE_MODE_RULE,
        "variance_mode_decided_by": dopt.VARIANCE_MODE_DECIDED_BY,
        "tf_mode": tpl.TF_FORM,
        "tf_order_rule": tpl.get_tf_order_rule_metadata(),
        "qcd_nc_tf_fit_mode": qcd_nc_mode,
        "enforce_hard_support": True,
        "enabled_nuisances": enabled_list,
        "support_constraint": {str(tf): ref_summaries[tf].get("support_constraint") for tf in fold_list},
        "both_sides_projection_stats": {str(tf): ref_summaries[tf].get("both_sides_projection_stats") for tf in fold_list},
        "ref_edge": float(ref_e),
        "edges_scanned": [float(e) for e in edge_list],
        "labels": ref_meta_src["labels"],
        "mreg_jms_jmr_proxy": ref_meta_src["mreg_jms_jmr_proxy"],
        "data_scale_info": ref_meta_src["data_scale_info"],
        "edge001_va_crosscheck": edge001_va_crosscheck,
        "edges_summary": edge_entries,
        "selected_edge": oq9_decision["selected_edge"],
        "oq9_decision": oq9_decision,
        "scaled_current_reference": scaled_current_reference,
        "runtime_provenance": prov,
        "timing_s": {"total_s": round(time.monotonic() - t0, 3)},
    }
    md_text = _format_edge_scan_markdown(summary)
    (out_p / "edge_scan_summary.json").write_text(json.dumps(summary, indent=2))
    (out_p / "edge_decision.json").write_text(json.dumps(decision_payload, indent=2))
    (out_p / "edge_scan_table.md").write_text(md_text)
    print(md_text, flush=True)
    print(
        f"[OQ-9 Decision | {oq9_decision['decided_by']}] "
        f"status={oq9_decision['status']} selected_edge={oq9_decision['selected_edge']} "
        f"Z={oq9_decision['selected_Z_combine_s1']} stop_recommended={oq9_decision['stop_recommended']}",
        flush=True,
    )
    return summary


def run_5fold_with_floor_escalation(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    out_dir: str | Path,
    fit_var: str,
    split_mode: str,
    k_by_cat: dict[str, int],
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    variance_mode: str = "projected_run3",
    edges: Sequence[float] = VALID_FAIL_NEAR_MIN_VSC,
    ref_edge: float = FAIL_NEAR_VSC_MIN,
    ref_diffopt_dirs: Sequence[str | Path] | None = None,
    enabled_nuisances: Sequence[str] = tpl.ALL_15_NUISANCES,
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    enforce_hard_support: bool = True,
    min_sb_bins_extra: int = 0,
    steps: int = 60,
    lr: float = 0.04,
    tau_start: float = 0.35,
    tau_end: float = 0.03,
    eval_every: int = 10,
    lambda_spur: float = 1.0,
    lambda_floor: float = 10.0,
    init_min_raw_qcd_pk: int = 3,
    init_min_raw_data_sb: int = 3,
    max_attempts: int = 10,
    n_score_bins: int = 384,
    allow_dev_pilot: bool = False,
    parity_tol: float = 5e-3,
    xsec_unc_json: str | Path = tpl.DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = tpl.DEFAULT_DATA_TASKS_JSON,
    jms_jmr_json: str | Path = DEFAULT_JMS_JMR_JSON,
) -> dict[str, Any]:
    """Run 5-fold edge scan with `+1` raw-event DiffOpt floor escalation if 5-fold summed Combine templates fail `N_raw >= 3` (`#241`)."""
    if str(variance_mode) != "projected_run3":
        raise ValueError(
            f"5-fold escalation under variance_mode={variance_mode!r} is disabled by {dopt.VARIANCE_MODE_DECIDED_BY}: "
            f"{dopt.VARIANCE_MODE_RULE}"
        )
    fold_list = sorted({int(f) for f in folds})
    if len(fold_list) < 5:
        raise ValueError(
            f"Binding 5-fold floor escalation requires all 5 folds [0..4], got {fold_list} ({tpl.FLOOR_DECIDED_BY})"
        )
    out_p = ensure_empty_output_dir(out_dir)
    cur_q = int(init_min_raw_qcd_pk)
    cur_d = int(init_min_raw_data_sb)
    escalation_history: list[dict[str, Any]] = []
    final_scan: dict[str, Any] | None = None
    status = "FAILED_MAX_ATTEMPTS"

    for attempt in range(int(max_attempts)):
        step_dir = out_p / f"floor_step_{attempt}"
        scan_res = run_edge_scan(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            out_dir=step_dir,
            fit_var=fit_var,
            split_mode=split_mode,
            k_by_cat=k_by_cat,
            folds=fold_list,
            variance_mode=variance_mode,
            edges=edges,
            ref_edge=ref_edge,
            ref_diffopt_dirs=(ref_diffopt_dirs if attempt == 0 else None),
            enabled_nuisances=enabled_nuisances,
            qcd_nc_tf_fit_mode=qcd_nc_tf_fit_mode,
            enforce_hard_support=enforce_hard_support,
            min_sb_bins_extra=min_sb_bins_extra,
            steps=steps,
            lr=lr,
            tau_start=tau_start,
            tau_end=tau_end,
            eval_every=eval_every,
            lambda_spur=lambda_spur,
            lambda_floor=lambda_floor,
            min_raw_qcd_pk=cur_q,
            min_raw_data_sb=cur_d,
            n_score_bins=n_score_bins,
            allow_dev_pilot=allow_dev_pilot,
            allow_single_fold_pilot=False,
            parity_tol=parity_tol,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
            jms_jmr_json=jms_jmr_json,
        )
        final_scan = scan_res
        any_floor_failed_candidate = any(
            bool(e.get("stage3_gate_all_folds_passed", False))
            and bool(e.get("combine_full_nominal_fit_ok", False))
            and bool(e.get("summed_floors_binding", False))
            and (not bool(e.get("summed_floors_passed", True)))
            for e in scan_res.get("edges_summary", [])
        )
        escalation_history.append(
            {
                "attempt": int(attempt),
                "min_raw_qcd_pk": int(cur_q),
                "min_raw_data_sb": int(cur_d),
                "selected_edge": scan_res.get("selected_edge"),
                "oq9_status": scan_res["oq9_decision"]["status"],
                "any_floor_failed_candidate": bool(any_floor_failed_candidate),
                "step_dir": str(step_dir),
            }
        )
        if scan_res.get("selected_edge") is not None:
            status = "PASSED_5FOLD_FLOORS"
            break
        if not any_floor_failed_candidate:
            status = "FAILED_NO_STAGE3_COMBINE_CANDIDATE"
            break
        cur_q += 1
        cur_d += 1

    out_summary = {
        "status": status,
        "decided_by": tpl.FLOOR_DECIDED_BY,
        "rule": tpl.FLOOR_RULE,
        "folds": fold_list,
        "n_attempts": len(escalation_history),
        "floor_escalation_history": escalation_history,
        "selected_edge": final_scan.get("selected_edge") if final_scan is not None else None,
        "selected_scan_dir": escalation_history[-1]["step_dir"] if escalation_history else None,
        "runtime_provenance": tpl.collect_runtime_provenance(),
    }
    (out_p / "floor_escalation_summary.json").write_text(json.dumps(out_summary, indent=2))
    return out_summary


def run_full_chain_at_edge(
    *,
    mc_cache_dir: str | Path,
    data_prepass_dir: str | Path,
    data_scored_dir: str | Path,
    prod_out: str | Path,
    out_dir: str | Path,
    fit_var: str,
    split_mode: str,
    k_by_cat: dict[str, int],
    fail_near_min_vsc: float,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    variance_mode: str = "projected_run3",
    enabled_nuisances: Sequence[str] = tpl.ALL_15_NUISANCES,
    qcd_nc_tf_fit_mode: str = tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
    enforce_hard_support: bool = True,
    min_sb_bins_extra: int = 0,
    steps: int = 60,
    lr: float = 0.04,
    tau_start: float = 0.35,
    tau_end: float = 0.03,
    eval_every: int = 10,
    lambda_spur: float = 1.0,
    lambda_floor: float = 10.0,
    min_raw_qcd_pk: int = 3,
    min_raw_data_sb: int = 3,
    n_score_bins: int = 384,
    allow_dev_pilot: bool = False,
    allow_single_fold_pilot: bool = False,
    parity_tol: float = 5e-3,
    xsec_unc_json: str | Path = tpl.DEFAULT_XSEC_UNC_JSON,
    data_tasks_json: str | Path = tpl.DEFAULT_DATA_TASKS_JSON,
) -> dict[str, Any]:
    """Run full DiffOpt SR re-optimisation + Combine S1 at any chosen edge in (0.01, 0.02, 0.03, 0.05)."""
    if not bool(enforce_hard_support):
        raise ValueError("enforce_hard_support=False is disabled by #250 Q4 (both-sides Data-SB support is mandatory).")
    if str(variance_mode) != "projected_run3":
        raise ValueError(
            f"Standalone full-chain under variance_mode={variance_mode!r} is disabled by {dopt.VARIANCE_MODE_DECIDED_BY}: "
            f"{dopt.VARIANCE_MODE_RULE}"
        )
    edge, _ = validate_fail_near_min_vsc(fail_near_min_vsc)
    fold_list = sorted({int(f) for f in folds})
    if not fold_list or any(f < 0 or f > 4 for f in fold_list):
        raise ValueError(f"Invalid folds {folds}")
    if len(fold_list) < 5 and not allow_single_fold_pilot:
        raise RuntimeError(f"Production full-chain run requires all 5 folds [0..4], got {fold_list}")

    enabled_list = tpl._validate_enabled_nuisances(enabled_nuisances)
    qcd_nc_mode = tpl.validate_qcd_nc_tf_fit_mode(qcd_nc_tf_fit_mode)
    prov = tpl.collect_runtime_provenance()
    out_p = ensure_empty_output_dir(out_dir)
    tpl_dirs: list[Path] = []
    opt_summaries: dict[str, Any] = {}
    for tf in fold_list:
        f_out = out_p / f"fold_{tf}"
        opt_s = dopt.run_diffopt_fold(
            mc_cache_dir=mc_cache_dir,
            data_prepass_dir=data_prepass_dir,
            data_scored_dir=data_scored_dir,
            prod_out=prod_out,
            out_dir=f_out,
            fit_var=fit_var,
            split_mode=split_mode,
            test_fold=tf,
            k_by_cat=k_by_cat,
            variance_mode=variance_mode,
            enabled_nuisances=enabled_list,
            qcd_nc_tf_fit_mode=qcd_nc_mode,
            enforce_hard_support=enforce_hard_support,
            min_sb_bins_extra=min_sb_bins_extra,
            fail_near_min_vsc=edge,
            steps=steps,
            lr=lr,
            tau_start=tau_start,
            tau_end=tau_end,
            eval_every=eval_every,
            lambda_spur=lambda_spur,
            lambda_floor=lambda_floor,
            min_raw_qcd_pk=min_raw_qcd_pk,
            min_raw_data_sb=min_raw_data_sb,
            n_score_bins=n_score_bins,
            allow_dev_pilot=allow_dev_pilot,
            xsec_unc_json=xsec_unc_json,
            data_tasks_json=data_tasks_json,
        )
        opt_summaries[str(tf)] = opt_s
        if opt_s.get("test_fold_templates_dir"):
            tpl_dirs.append(Path(opt_s["test_fold_templates_dir"]))

    if len(tpl_dirs) < len(fold_list):
        summary = {
            "mode": "full_chain",
            "status": "no checkpoint passes closure",
            "fail_near_min_vsc": float(edge),
            "folds": fold_list,
            "opt_summaries": opt_summaries,
            "combine": None,
            "stop_recommended": True,
        }
        (out_p / "full_chain_summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    comb_res = ceval.evaluate_combine(
        tpl_dirs,
        out_p / "combine",
        allow_dev_pilot=allow_dev_pilot,
        allow_single_fold_pilot=allow_single_fold_pilot,
        parity_tol=parity_tol,
    )
    sc_comb = ceval.evaluate_combine(
        tpl_dirs,
        out_p / "combine_scaled_current_ref",
        allow_dev_pilot=allow_dev_pilot,
        allow_single_fold_pilot=allow_single_fold_pilot,
        parity_tol=parity_tol,
        override_variance_mode="scaled_current",
    )
    summary = {
        "mode": "full_chain",
        "fail_near_min_vsc": float(edge),
        "folds": fold_list,
        "variance_mode": variance_mode,
        "variance_mode_rule": dopt.VARIANCE_MODE_RULE,
        "variance_mode_decided_by": dopt.VARIANCE_MODE_DECIDED_BY,
        "tf_mode": tpl.TF_FORM,
        "tf_order_rule": tpl.get_tf_order_rule_metadata(),
        "qcd_nc_tf_fit_mode": qcd_nc_mode,
        "enforce_hard_support": True,
        "enabled_nuisances": enabled_list,
        "both_sides_support_passed": bool(comb_res.get("both_sides_support_passed", False)),
        "both_sides_projection_stats": {str(tf): opt_summaries[str(tf)].get("both_sides_projection_stats") for tf in fold_list},
        "support_constraint": {str(tf): opt_summaries[str(tf)].get("support_constraint") for tf in fold_list},
        "qcd_nonclosure": comb_res.get("qcd_nonclosure"),
        "opt_summaries": opt_summaries,
        "combine": comb_res,
        "scaled_current_reference": {
            "variance_mode": "scaled_current",
            "reused_primary_tfmc_orders": sc_comb.get("reused_primary_tfmc_orders"),
            "overall_gate_passed": bool(sc_comb["overall_gate_passed"]),
            "floor_gate_status": sc_comb["floor_gate_status"],
            "parity": sc_comb["parity"],
            "breakdown": sc_comb["breakdown"],
            "test_fold_closure": sc_comb.get("test_fold_closure"),
            "combine_summary_path": str(out_p / "combine_scaled_current_ref" / "combine_eval_summary.json"),
        },
        "runtime_provenance": prov,
    }
    (out_p / "full_chain_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--mc-cache-dir", type=Path, required=True)
    ap.add_argument("--data-prepass-dir", type=Path, required=True)
    ap.add_argument("--data-scored-dir", type=Path, required=True)
    ap.add_argument("--prod-out", type=Path, default=tpl.DEFAULT_PROD_OUT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fit-var", type=str, required=True, choices=("m_sd", "m_reg_w2p"))
    ap.add_argument("--split-mode", type=str, required=True, choices=("per_ch", "1ch", "2ch"))
    ap.add_argument("--k-list", type=str, required=True)
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--variance-mode", type=str, default="projected_run3", choices=("projected_run3", "scaled_current"))
    ap.add_argument("--enabled-nuisances", type=str, default=",".join(tpl.ALL_15_NUISANCES))
    ap.add_argument(
        "--qcd-nc-tf-fit-mode",
        type=str,
        default=tpl.DEFAULT_QCD_NC_TF_FIT_MODE,
        choices=tpl.VALID_QCD_NC_TF_FIT_MODES,
    )
    ap.add_argument("--min-sb-bins-extra", type=int, default=0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.04)
    ap.add_argument("--tau-start", type=float, default=0.35)
    ap.add_argument("--tau-end", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--lambda-spur", type=float, default=1.0)
    ap.add_argument("--lambda-floor", type=float, default=10.0)
    ap.add_argument("--min-raw-qcd-pk", type=int, default=3)
    ap.add_argument("--min-raw-data-sb", type=int, default=3)
    ap.add_argument("--n-score-bins", type=int, default=384)
    ap.add_argument("--allow-dev-pilot", action="store_true")
    ap.add_argument("--allow-single-fold-pilot", action="store_true")
    ap.add_argument("--parity-tol", type=float, default=5e-3)
    ap.add_argument("--xsec-unc-json", type=Path, default=tpl.DEFAULT_XSEC_UNC_JSON)
    ap.add_argument("--data-tasks-json", type=Path, default=tpl.DEFAULT_DATA_TASKS_JSON)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("scan", help="Run reference DiffOpt at 0.01 and scan Fail_near lower edges.")
    _add_common_args(p_sc)
    p_sc.add_argument("--edges", type=str, default="0.01,0.02,0.03,0.05")
    p_sc.add_argument("--ref-edge", type=float, default=FAIL_NEAR_VSC_MIN)
    p_sc.add_argument("--ref-diffopt-dirs", type=Path, nargs="+", default=None)
    p_sc.add_argument("--jms-jmr-json", type=Path, default=DEFAULT_JMS_JMR_JSON)

    p_fc = sub.add_parser("full-chain", help="Run full DiffOpt re-optimisation + Combine S1 at a chosen edge.")
    _add_common_args(p_fc)
    p_fc.add_argument("--fail-near-min-vsc", type=float, required=True)

    args = ap.parse_args()
    k_by_cat = tpl.parse_k_list(args.k_list, args.split_mode)
    fold_list = _parse_int_list(args.folds)
    enabled_nuisances = tpl._validate_enabled_nuisances([s.strip() for s in args.enabled_nuisances.split(",") if s.strip()])

    if args.cmd == "scan":
        run_edge_scan(
            mc_cache_dir=args.mc_cache_dir,
            data_prepass_dir=args.data_prepass_dir,
            data_scored_dir=args.data_scored_dir,
            prod_out=args.prod_out,
            out_dir=args.out_dir,
            fit_var=args.fit_var,
            split_mode=args.split_mode,
            k_by_cat=k_by_cat,
            folds=fold_list,
            variance_mode=args.variance_mode,
            edges=_parse_edge_list(args.edges),
            ref_edge=args.ref_edge,
            ref_diffopt_dirs=args.ref_diffopt_dirs,
            enabled_nuisances=enabled_nuisances,
            qcd_nc_tf_fit_mode=args.qcd_nc_tf_fit_mode,
            enforce_hard_support=True,
            min_sb_bins_extra=int(args.min_sb_bins_extra),
            steps=args.steps,
            lr=args.lr,
            tau_start=args.tau_start,
            tau_end=args.tau_end,
            eval_every=args.eval_every,
            lambda_spur=args.lambda_spur,
            lambda_floor=args.lambda_floor,
            min_raw_qcd_pk=args.min_raw_qcd_pk,
            min_raw_data_sb=args.min_raw_data_sb,
            n_score_bins=args.n_score_bins,
            allow_dev_pilot=args.allow_dev_pilot,
            allow_single_fold_pilot=args.allow_single_fold_pilot,
            parity_tol=args.parity_tol,
            xsec_unc_json=args.xsec_unc_json,
            data_tasks_json=args.data_tasks_json,
            jms_jmr_json=args.jms_jmr_json,
        )
    elif args.cmd == "full-chain":
        run_full_chain_at_edge(
            mc_cache_dir=args.mc_cache_dir,
            data_prepass_dir=args.data_prepass_dir,
            data_scored_dir=args.data_scored_dir,
            prod_out=args.prod_out,
            out_dir=args.out_dir,
            fit_var=args.fit_var,
            split_mode=args.split_mode,
            k_by_cat=k_by_cat,
            fail_near_min_vsc=args.fail_near_min_vsc,
            folds=fold_list,
            variance_mode=args.variance_mode,
            enabled_nuisances=enabled_nuisances,
            qcd_nc_tf_fit_mode=args.qcd_nc_tf_fit_mode,
            enforce_hard_support=True,
            min_sb_bins_extra=int(args.min_sb_bins_extra),
            steps=args.steps,
            lr=args.lr,
            tau_start=args.tau_start,
            tau_end=args.tau_end,
            eval_every=args.eval_every,
            lambda_spur=args.lambda_spur,
            lambda_floor=args.lambda_floor,
            min_raw_qcd_pk=args.min_raw_qcd_pk,
            min_raw_data_sb=args.min_raw_data_sb,
            n_score_bins=args.n_score_bins,
            allow_dev_pilot=args.allow_dev_pilot,
            allow_single_fold_pilot=args.allow_single_fold_pilot,
            parity_tol=args.parity_tol,
            xsec_unc_json=args.xsec_unc_json,
            data_tasks_json=args.data_tasks_json,
        )


if __name__ == "__main__":
    main()
