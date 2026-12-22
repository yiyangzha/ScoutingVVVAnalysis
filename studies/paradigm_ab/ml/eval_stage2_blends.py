"""Stage 2 (vvv_py): Strictly Out-of-Fold Blends for Paradigm A and Paradigm B.

Evaluates logit-blended and rank-averaged combinations of the best GBDT and Event-ParT models:
  - Paradigm A Blend: per-channel Best_A_GBDT + epart_a (blend weight alpha chosen per fold on va_fold)
  - Paradigm B Blend: Unified_XGB_TailFP + Best_B1_EventParT (alpha chosen per fold on va_fold)

Saves chosen per-fold blend weights, OOF blend scores, and m_SD / m_reg_w2p metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from features_v26 import CHANNELS_UNI
from locations import DATA_DIR
from metrics_and_sr_v26 import eval_channel_or_union, roc_auc_and_tail


ALPHAS = (0.20, 0.35, 0.50, 0.65, 0.80)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))).astype(np.float32)


def _rank_pct_fit_apply(ref: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Map target values monotonically into [0, 1] using empirical CDF of ref (fold-local)."""
    s_ref = np.sort(ref)
    if len(s_ref) == 0:
        return target.astype(np.float32)
    idx = np.searchsorted(s_ref, target, side="right")
    return (idx.astype(np.float64) / float(len(s_ref))).astype(np.float32)


def _oof_blend(
    s_gbdt: np.ndarray,
    s_nn: np.ndarray,
    subset_mask: np.ndarray,
    fold: np.ndarray,
    is_mc: np.ndarray,
    is_sig: np.ndarray,
    w: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, list[float]]:
    out = np.zeros_like(s_gbdt, dtype=np.float32)
    chosen_alphas: list[float] = []
    lg_g, lg_n = _logit(s_gbdt), _logit(s_nn)

    for k in range(5):
        va_f = (k + 1) % 5
        va_m = subset_mask & (is_mc == 1) & (fold == va_f) & (w > 0)
        te_m = subset_mask & (fold == k)
        tr_m = subset_mask & (is_mc == 1) & (fold != k) & (fold != va_f) & (w > 0)

        if mode == "rank":
            r_va_g = _rank_pct_fit_apply(s_gbdt[tr_m], s_gbdt[va_m])
            r_va_n = _rank_pct_fit_apply(s_nn[tr_m], s_nn[va_m])
            r_te_g = _rank_pct_fit_apply(s_gbdt[tr_m], s_gbdt[te_m])
            r_te_n = _rank_pct_fit_apply(s_nn[tr_m], s_nn[te_m])

        best_key = (-1.0, -1.0)
        best_a = 0.5
        for a in ALPHAS:
            sc_va = (
                (a * r_va_g + (1.0 - a) * r_va_n)
                if mode == "rank"
                else _sigmoid(a * lg_g[va_m] + (1.0 - a) * lg_n[va_m])
            )
            m_va = roc_auc_and_tail(is_sig[va_m], sc_va, w[va_m])
            key = (m_va["eff_1e4"], m_va["auc"])
            if key > best_key:
                best_key = key
                best_a = a

        chosen_alphas.append(best_a)
        out[te_m] = (
            (best_a * r_te_g + (1.0 - best_a) * r_te_n).astype(np.float32)
            if mode == "rank"
            else _sigmoid(best_a * lg_g[te_m] + (1.0 - best_a) * lg_n[te_m])
        )
    return out, chosen_alphas


def _pick_best_model_name(report: dict, key_metric: str = "Z_5ch_msd") -> str:
    models = report["models"]
    return max(models.keys(), key=lambda m: float(models[m][key_metric]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "arrays" / "ml_dataset_v26.npz")
    ap.add_argument("--a-gbdt-dir", type=Path, default=DATA_DIR / "stage2_a_gbdt")
    ap.add_argument("--b-gbdt-dir", type=Path, default=DATA_DIR / "stage2_b_gbdt")
    ap.add_argument("--neural-dir", type=Path, default=DATA_DIR / "stage2_neural")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "stage2_blends")
    ap.add_argument("--b1-nn-arm", type=str, default=None, help="Override Paradigm B EventParT arm name.")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.npz, allow_pickle=False)
    fit_msd, fit_mreg, fit_vsc = d["fit_msd"], d["fit_mreg"], d["fit_vsc"]
    ch_id, fold, w = d["ch_id"], d["fold"], d["w"]
    is_mc, is_sig, is_qcd, gen_mult = d["is_mc"], d["is_sig"], d["is_qcd"], d["gen_mult_bucket"]

    da_win_hits = int(
        np.sum(
            (is_mc == 0)
            & (fit_vsc >= 0.10)
            & (((fit_msd >= 50.0) & (fit_msd <= 150.0)) | ((fit_mreg >= 50.0) & (fit_mreg <= 150.0)))
        )
    )
    assert da_win_hits == 0, f"BLINDING VIOLATION: {da_win_hits}"

    rep_a = json.loads((args.a_gbdt_dir / "paradigm_a_gbdt_report.json").read_text())
    best_a_gbdt = _pick_best_model_name(rep_a, "Z_5ch_msd")
    oof_a_gbdt = np.load(args.a_gbdt_dir / "oof_paradigm_a_gbdt.npz", allow_pickle=False)[f"oof_{best_a_gbdt}"]
    oof_epart_a = np.load(args.neural_dir / "epart_a" / "oof.npz", allow_pickle=False)["oof_1d"]

    rep_b = json.loads((args.b_gbdt_dir / "paradigm_b_gbdt_report.json").read_text())
    best_b_gbdt = max(rep_b["models"].keys(), key=lambda m: float(rep_b["models"][m]["union_msd"]["K_12"]["Z_syst20_tot"]))
    oof_b_gbdt = np.load(args.b_gbdt_dir / "oof_paradigm_b_gbdt.npz", allow_pickle=False)[f"oof_{best_b_gbdt}"]

    b1_arm = args.b1_nn_arm
    if b1_arm is None:
        cand_reps = []
        for p in sorted(args.neural_dir.glob("b1_*/report.json")):
            r = json.loads(p.read_text())
            cand_reps.append((float(r["union_msd"]["K_12"]["Z_syst20_tot"]), r["arm"]))
        assert cand_reps, "No Paradigm B1 neural reports found!"
        b1_arm = max(cand_reps)[1]
    oof_epart_b = np.load(args.neural_dir / b1_arm / "oof.npz", allow_pickle=False)["oof_1d"]

    results: dict = {
        "best_a_gbdt": best_a_gbdt,
        "best_b_gbdt": best_b_gbdt,
        "best_b1_nn_arm": b1_arm,
        "blends": {},
    }
    oof_save: dict[str, np.ndarray] = {}

    # Paradigm A per-channel blends
    for mode in ("logit", "rank"):
        bname = f"Blend_A_{mode}"
        sc_a = np.zeros_like(oof_a_gbdt)
        alphas_by_ch = {}
        for cid, cname in CHANNELS_UNI.items():
            m_ch = ch_id == cid
            s_ch, als = _oof_blend(oof_a_gbdt, oof_epart_a, m_ch, fold, is_mc, is_sig, w, mode=mode)
            sc_a[m_ch] = s_ch[m_ch]
            alphas_by_ch[cname] = als
        oof_save[f"oof_{bname}"] = sc_a
        cats_msd, cats_mreg = {}, {}
        mc_all = is_mc == 1
        for cid, cname in CHANNELS_UNI.items():
            sel = ch_id == cid
            aucc = roc_auc_and_tail(is_sig[sel & mc_all], sc_a[sel & mc_all], w[sel & mc_all])
            cats_msd[cname] = {**aucc, **eval_channel_or_union(sc_a[sel], fit_msd[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3)}
            cats_mreg[cname] = {**aucc, **eval_channel_or_union(sc_a[sel], fit_mreg[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3)}
        results["blends"][bname] = {
            "alphas": alphas_by_ch,
            "Z_5ch_msd": float(np.sqrt(sum(cats_msd[c]["Z_syst20_tot"] ** 2 for c in CHANNELS_UNI.values()))),
            "Z_4ch_msd": float(np.sqrt(sum(cats_msd[CHANNELS_UNI[c]]["Z_syst20_tot"] ** 2 for c in (0, 2, 3, 4)))),
            "Z_5ch_mreg": float(np.sqrt(sum(cats_mreg[c]["Z_syst20_tot"] ** 2 for c in CHANNELS_UNI.values()))),
            "cats_msd": cats_msd,
            "cats_mreg": cats_mreg,
        }

    # Paradigm B unified blends
    union_m = (ch_id >= 0) & (ch_id <= 4)
    mc_all = is_mc == 1
    for mode in ("logit", "rank"):
        bname = f"Blend_B_{mode}"
        sc_b, als = _oof_blend(oof_b_gbdt, oof_epart_b, union_m, fold, is_mc, is_sig, w, mode=mode)
        oof_save[f"oof_{bname}"] = sc_b
        auc_u = roc_auc_and_tail(is_sig[mc_all], sc_b[mc_all], w[mc_all])
        u_msd = {
            f"K_{ks}": eval_channel_or_union(sc_b, fit_msd, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=ks)
            for ks in (6, 9, 12, 15)
        }
        u_mreg = {
            f"K_{ks}": eval_channel_or_union(sc_b, fit_mreg, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=ks)
            for ks in (6, 9, 12, 15)
        }
        results["blends"][bname] = {
            "alphas": als,
            "union_auc": auc_u,
            "union_msd": u_msd,
            "union_mreg": u_mreg,
        }

    np.savez(args.out_dir / "oof_stage2_blends.npz", **oof_save)
    results["elapsed_s"] = round(time.monotonic() - t0, 2)
    (args.out_dir / "stage2_blends_report.json").write_text(json.dumps(results, indent=2))
    print(f"=== DONE Stage 2 Blends ({results['elapsed_s']}s) ===")
    print("  Best A GBDT:", best_a_gbdt, "| Best B GBDT:", best_b_gbdt, "| Best B1 NN:", b1_arm)
    for k, v in results["blends"].items():
        if "Z_5ch_msd" in v:
            print(f"  {k:15s}: Z_5ch(mSD)={v['Z_5ch_msd']:.4f} Z_5ch(mReg)={v['Z_5ch_mreg']:.4f}")
        else:
            print(f"  {k:15s}: AUC={v['union_auc']['auc']:.4f} Z_K12(mSD)={v['union_msd']['K_12']['Z_syst20_tot']:.4f}")


if __name__ == "__main__":
    main()
