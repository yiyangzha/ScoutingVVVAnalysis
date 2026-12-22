"""Generate CMS-compliant figures from Stage-2 fold-0 screening outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

from locations import CODE_DIR, DATA_DIR

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from plotting import cms_figs, cms_style  # noqa: E402

DEFAULT_SCREENING_JSON = DATA_DIR / "stage2_prod" / "screening_fold0" / "screening.json"
DEFAULT_PLOT_DIR = DATA_DIR / "stage2_prod" / "screening_fold0" / "plots"

_DIM_TITLES = {
    "loss": "Loss",
    "model": "Model",
    "decorrelation": "Decorrelation",
    "target": "Target",
    "target_0lep_weight": "0-lep weight",
    "fit_mass": "Fit mass",
    "split": "Split",
    "tokens": "Tokens",
    "pooling_vs_arch": "Pool vs arch",
    "pooling_target": "Pool target",
}


def _short_arm_label(arm_name: str, outcome: dict[str, Any], skey: str) -> str:
    tag = "*" if outcome.get("advances") else ""
    if outcome.get("is_supplementary"):
        tag = " (supp)"
    return f"{arm_name}{tag}"


def _build_ofat_groups(
    screening: dict[str, Any],
    par: str,
    skey: str,
) -> tuple[list[tuple[str, list[tuple[str, float, float]]]], float, str]:
    arms_block = screening["arms"]
    dim_map = screening["per_syst"][skey]["dimensions"][par]
    ref_arm = "a_ref_xgb_tailfp" if par == "A" else "b_ref_1ch_raw_disco"
    ref_val = float(arms_block[ref_arm]["by_syst"][skey]["primary_msd"] or 0.0)

    groups: list[tuple[str, list[tuple[str, float, float]]]] = []
    for dim, dinfo in dim_map.items():
        gtitle = _DIM_TITLES.get(dim, dim)
        variants: list[tuple[str, float, float]] = []
        if dim == "fit_mass":
            # Show native-axis values: m_SD for m_SD-trained twins, m_reg for m_reg-trained arms
            for a in dinfo["candidates"]:
                info = arms_block[a]
                is_mreg = info.get("mass_axis") == "mreg"
                field = "primary_mreg" if is_mreg else "primary_msd"
                sd_field = "boot_sd_mreg" if is_mreg else "boot_sd_msd"
                val = info["by_syst"][skey].get(field)
                sd = info["by_syst"][skey].get(sd_field) or 0.0
                if val is not None:
                    axis_lbl = "m_reg" if is_mreg else "m_SD"
                    variants.append((f"{_short_arm_label(a, info, skey)} [{axis_lbl}]", float(val), float(sd)))
        else:
            for a in dinfo["candidates"]:
                info = arms_block[a]
                val = info["by_syst"][skey].get("primary_msd")
                sd = info["by_syst"][skey].get("boot_sd_msd") or 0.0
                if val is not None:
                    variants.append((_short_arm_label(a, info, skey), float(val), float(sd)))
        if variants:
            groups.append((gtitle, variants))

    if par == "B":
        supp_variants: list[tuple[str, float, float]] = []
        for s_arm in screening.get("supplementary_controls", {}):
            if s_arm in arms_block:
                info = arms_block[s_arm]
                val = info["by_syst"][skey].get("primary_msd")
                sd = info["by_syst"][skey].get("boot_sd_msd") or 0.0
                if val is not None:
                    supp_variants.append((_short_arm_label(s_arm, info, skey), float(val), float(sd)))
        if supp_variants:
            groups.append(("Supp. control", supp_variants))

    return groups, ref_val, f"Ref: {ref_arm}"


def _plot_paradigm_ranking(
    screening: dict[str, Any],
    skey: str,
    out_stem: Path,
    script_path: str,
) -> dict[str, Path]:
    syst_pct = r"20\%" if skey == "syst20" else r"5\%"
    cms_style.setup(n_colors=6)
    fig, axes = plt.subplots(2, 1, figsize=(12.2, 13.5), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.35})
    fig.subplots_adjust(left=0.43, right=0.96, top=0.93, bottom=0.07)

    for ax_i, (par, p_title) in enumerate((("A", "Paradigm A"), ("B", "Paradigm B"))):
        ax = axes[ax_i]
        rows = screening["per_syst"][skey]["paradigm_rankings"][par]
        y_pos = np.arange(len(rows), dtype=float)
        vals = np.array([float(r["primary_msd"] or 0.0) for r in rows], dtype=float)
        errs = np.array([float(r["boot_sd_msd"] or 0.0) for r in rows], dtype=float)
        ylabels = []
        for r in rows:
            a = r["arm"]
            adv = screening["arms"][a]["advances"]
            p5 = r.get("p_top5")
            p5_s = f"{p5:.2f}" if p5 is not None else "n/a"
            mark = "*" if adv else ""
            ylabels.append(f"{r['rank']}. {a}{mark}  [P5={p5_s}]")

        for idx, (yp, val, err, r) in enumerate(zip(y_pos, vals, errs, rows)):
            fam = str(r.get("family", ""))
            col = cms_style.PETROFF6[0] if fam in ("xgb", "lgb", "catboost") else cms_style.PETROFF6[1]
            if idx == 0:
                lbl = "GBDT" if fam in ("xgb", "lgb", "catboost") else "Neural"
            else:
                lbl = None
            ax.errorbar(
                val, yp, xerr=err, fmt="o", color=col, ecolor=col, markersize=7.0, elinewidth=2.0, capsize=3.5, zorder=3
            )

        # Dummy handles for clean GBDT / Neural legend on top axes
        if ax_i == 0:
            h_gbdt = ax.errorbar([], [], xerr=[], fmt="o", color=cms_style.PETROFF6[0], label="GBDT (5-fold)", markersize=7.0)
            h_nn = ax.errorbar([], [], xerr=[], fmt="o", color=cms_style.PETROFF6[1], label="Neural (fold 0)", markersize=7.0)
            ax.legend([h_gbdt, h_nn], ["GBDT", "Neural"], loc="lower right", fontsize=14.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ylabels, fontsize=14.0)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(len(rows) - 0.4, -2.1 if ax_i == 0 else -1.2)
        xmin = max(0.0, float(np.min(vals - errs)) - 0.04)
        xmax = float(np.max(vals + errs)) + 0.06
        ax.set_xlim(xmin, xmax)
        ax.set_ylabel(p_title, labelpad=10.0)
        ax.set_xlabel(rf"Fold-0 $Z_{{\mathrm{{syst}}={syst_pct}}}$ ($m_{{\mathrm{{SD}}}}$, full-sample equiv.)")
        if ax_i == 0:
            cms_style.add_labels(ax, content="sim", lumi_fb=255.8, energy="13.6 TeV")

    return cms_style.save(
        fig,
        out_stem,
        provenance={
            "script_path": script_path,
            "figure": out_stem.name,
            "syst_key": skey,
            "normalisation": "fold0_x5g",
        },
        dpi=300,
    )


def _plot_gbdt_f0_vs_5f(
    screening: dict[str, Any],
    out_stem: Path,
    script_path: str,
) -> dict[str, Path] | None:
    cc = screening.get("gbdt_5fold_crosscheck", {})
    comp_arms = [a for a, info in cc.items() if info.get("status") == "complete"]
    if not comp_arms:
        return None

    cms_style.setup(n_colors=6)
    fig, ax = plt.subplots(figsize=(12.5, max(7.2, 2.2 + 0.70 * len(comp_arms))))
    fig.subplots_adjust(left=0.35, right=0.96, top=0.91, bottom=0.14)

    y_pos = np.arange(len(comp_arms), dtype=float)
    f0_20, sd_20, f5_20 = [], [], []
    for a in comp_arms:
        c20 = cc[a]["comparison"]["syst20"]
        f0_20.append(float(c20["primary_fold0_x5g"]))
        sd_20.append(float(c20["primary_fold0_boot_sd"] or 0.0))
        f5_20.append(float(c20["primary_oof_5fold"]))

    ax.errorbar(
        f0_20, y_pos - 0.14, xerr=sd_20, fmt="o", color=cms_style.PETROFF6[0],
        ecolor=cms_style.PETROFF6[0], markersize=7.5, elinewidth=2.0, capsize=3.5, label=r"Fold-0 ($\times 5$, floor $\times 5$) $\pm$ boot SD", zorder=3,
    )
    ax.plot(
        f5_20, y_pos + 0.14, "s", color=cms_style.PETROFF6[2],
        markersize=7.5, label="5-fold OOF (unscaled)", zorder=4,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp_arms, fontsize=14.5)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(len(comp_arms) - 0.3, -1.9)
    all_lo = min(min(np.array(f0_20) - np.array(sd_20)), min(f5_20))
    all_hi = max(max(np.array(f0_20) + np.array(sd_20)), max(f5_20))
    span = max(all_hi - all_lo, 0.05)
    ax.set_xlim(max(0.0, all_lo - 0.18 * span), all_hi + 0.38 * span)
    ax.set_xlabel(r"Primary $Z_{\mathrm{syst}=20\%}$ ($m_{\mathrm{SD}}$)")
    ax.set_ylabel("GBDT arm")
    cms_style.add_labels(ax, content="sim", lumi_fb=255.8, energy="13.6 TeV")
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.03), fontsize=14.5)

    return cms_style.save(
        fig,
        out_stem,
        provenance={
            "script_path": script_path,
            "figure": out_stem.name,
            "n_complete_gbdt_arms": len(comp_arms),
        },
        dpi=300,
    )


def generate_screening_plots(screening_json: Path, out_dir: Path) -> list[dict[str, Path]]:
    screening = json.loads(Path(screening_json).read_text())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = str(Path(__file__).resolve())
    saved: list[dict[str, Path]] = []

    def _stem_exists(stem: Path) -> bool:
        return all(stem.with_suffix(ext).exists() for ext in (".png", ".pdf", ".json"))

    def _existing_entry(stem: Path) -> dict[str, Path]:
        return {ext.lstrip("."): stem.with_suffix(ext) for ext in (".png", ".pdf", ".json")}

    for par in ("A", "B"):
        for skey, syst_lbl in (("syst20", r"20\%"), ("syst05", r"5\%")):
            stem = out_dir / f"fig_s2_f0_ofat_paradigm_{par.lower()}_{skey}"
            if _stem_exists(stem):
                saved.append(_existing_entry(stem))
                continue
            groups, ref_val, ref_lbl = _build_ofat_groups(screening, par, skey)
            fig, _ = cms_figs.ofat_effects(
                groups,
                xlabel=rf"Fold-0 $Z_{{\mathrm{{syst}}={syst_lbl}}}$ ($m_{{\mathrm{{SD}}}}$ / native)",
                ylabel=f"Paradigm {par} variant",
                reference_value=ref_val,
                reference_label=ref_lbl,
                content="sim",
                lumi_fb=255.8,
                energy="13.6 TeV",
                figsize=(14.0, max(8.5, 2.8 + 0.52 * sum(len(v) + 0.8 for _, v in groups))),
            )
            saved.append(
                cms_style.save(
                    fig,
                    stem,
                    provenance={
                        "script_path": script_path,
                        "figure": stem.name,
                        "paradigm": par,
                        "syst_key": skey,
                        "screening_json": str(screening_json),
                    },
                    dpi=300,
                )
            )
            plt.close(fig)

    for skey in ("syst20", "syst05"):
        stem = out_dir / f"fig_s2_f0_ranking_{skey}"
        if _stem_exists(stem):
            saved.append(_existing_entry(stem))
            continue
        res = _plot_paradigm_ranking(screening, skey, stem, script_path)
        saved.append(res)
        plt.close("all")

    gbdt_stem = out_dir / "fig_s2_f0_gbdt_f0_vs_5f"
    if _stem_exists(gbdt_stem):
        saved.append(_existing_entry(gbdt_stem))
    else:
        gbdt_res = _plot_gbdt_f0_vs_5f(screening, gbdt_stem, script_path)
        if gbdt_res is not None:
            saved.append(gbdt_res)
            plt.close("all")

    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--screening-json", type=Path, default=DEFAULT_SCREENING_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PLOT_DIR)
    args = ap.parse_args()
    saved = generate_screening_plots(args.screening_json, args.out_dir)
    print(f"=== DONE plot_stage2_screening: {len(saved)} CMS-compliant figures in {args.out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
