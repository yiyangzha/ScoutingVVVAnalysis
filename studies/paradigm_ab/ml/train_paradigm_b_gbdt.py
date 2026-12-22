"""Stage 2 (vvv_py): Paradigm B Unified Single-Channel GBDT Baselines.

Trains unified GBDT models on the full union hadronic pool (ch_id in 0..4) using
the 169 leakage-free tabular features (X_tab, with channel_id / topology features
already embedded in n_ak8, n_ak4, had_met_guarded, ak8_k_*):
  - Unified_XGB_TailFP_bin  (Binary, 6x tail emphasis)
  - Unified_XGB_TailFP_cls6 (6-class: VVV, VH, Top, VV, VJets, QCD)
  - Unified_XGB_TailFP_cls8 (8-class Decay/Topology)

Separates channel-pooling effects from the EventParTV26 set/pairwise architecture.
Strictly 4/5 out-of-fold isolated (3/5 train, 1/5 early-stopping val, 1/5 test_fold).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import xgboost as xgb

from features_v26 import CHANNELS_UNI, build_target_labels
from locations import DATA_DIR
from metrics_and_sr_v26 import eval_channel_or_union, roc_auc_and_tail
from train_paradigm_a_gbdt import (
    _norm_weights_binary,
    _norm_weights_multiclass,
    _score_from_probs,
)



def _make_xgb(seed: int, threads: int, *, num_class: int = 1) -> xgb.XGBClassifier:
    kw: dict = dict(
        n_estimators=2200,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=5.0,
        reg_lambda=2.0,
        tree_method="hist",
        early_stopping_rounds=80,
        n_jobs=threads,
        random_state=seed,
    )
    if num_class > 1:
        kw.update(objective="multi:softprob", num_class=num_class, eval_metric="mlogloss")
    else:
        kw.update(eval_metric="logloss")
    return xgb.XGBClassifier(**kw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "arrays" / "ml_dataset_v26.npz")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "stage2_b_gbdt")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    mdl_dir = args.out_dir / "models"
    mdl_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.npz, allow_pickle=False)
    X = d["X_tab"]
    fit_msd = d["fit_msd"]
    fit_mreg = d["fit_mreg"]
    fit_vsc = d["fit_vsc"]
    ch_id = d["ch_id"]
    fold = d["fold"]
    w = d["w"]
    is_mc = d["is_mc"]
    is_sig = d["is_sig"]
    is_qcd = d["is_qcd"]
    proc_id = d["proc_id"]
    gen_mult = d["gen_mult_bucket"]

    da_mask = is_mc == 0
    da_win_hits = int(
        np.sum(
            da_mask
            & (fit_vsc >= 0.10)
            & (((fit_msd >= 50.0) & (fit_msd <= 150.0)) | ((fit_mreg >= 50.0) & (fit_mreg <= 150.0)))
        )
    )
    assert da_win_hits == 0, f"BLINDING VIOLATION in {args.npz}: {da_win_hits} hits!"

    n_ev = len(w)
    model_names = [
        "Unified_XGB_TailFP_bin",
        "Unified_XGB_TailFP_cls6",
        "Unified_XGB_TailFP_cls8",
    ]
    oof: dict[str, np.ndarray] = {m: np.zeros(n_ev, dtype=np.float32) for m in model_names}
    oof_probs_cls6 = np.zeros((n_ev, 6), dtype=np.float32)
    oof_probs_cls8 = np.zeros((n_ev, 8), dtype=np.float32)
    best_iters: dict[str, list[int]] = {m: [] for m in model_names}

    y_cls6, _ = build_target_labels(proc_id, is_sig, gen_mult, mode="cls6")
    y_cls8, _ = build_target_labels(proc_id, is_sig, gen_mult, mode="cls8")

    union_m = (ch_id >= 0) & (ch_id <= 4)
    mc_union = union_m & (is_mc == 1) & (np.abs(w) > 0)

    for k in range(5):
        va_f = (k + 1) % 5
        tr_idx = np.flatnonzero(mc_union & (fold != k) & (fold != va_f))
        va_idx = np.flatnonzero(mc_union & (fold == va_f))
        te_idx = np.flatnonzero(union_m & (fold == k))

        X_tr, y_tr, w_tr = X[tr_idx], is_sig[tr_idx], w[tr_idx]
        X_va, y_va, w_va = X[va_idx], is_sig[va_idx], w[va_idx]
        X_te = X[te_idx]

        wn_tr = _norm_weights_binary(y_tr, w_tr, gen_mult[tr_idx], downweight_lep=False)
        wn_va = _norm_weights_binary(y_va, w_va, gen_mult[va_idx], downweight_lep=False)

        # Warm-up BCE for q95 hard-background identification strictly inside tr/va folds
        m_bce = _make_xgb(100 + k, args.threads)
        m_bce.fit(X_tr, y_tr, sample_weight=wn_tr, eval_set=[(X_va, y_va)], sample_weight_eval_set=[wn_va], verbose=False)
        p_tr0 = m_bce.predict_proba(X_tr)[:, 1]
        p_va0 = m_bce.predict_proba(X_va)[:, 1]
        thr95 = float(np.quantile(p_tr0[y_tr == 0], 0.95))

        wt_tr = wn_tr.copy(); wt_tr[(y_tr == 0) & (p_tr0 >= thr95)] *= 6.0
        wt_va = wn_va.copy(); wt_va[(y_va == 0) & (p_va0 >= thr95)] *= 6.0

        # 1. Unified_XGB_TailFP_bin
        m_bin = _make_xgb(200 + k, args.threads)
        m_bin.fit(X_tr, y_tr, sample_weight=wt_tr, eval_set=[(X_va, y_va)], sample_weight_eval_set=[wt_va], verbose=False)
        oof["Unified_XGB_TailFP_bin"][te_idx] = m_bin.predict_proba(X_te)[:, 1]
        m_bin.save_model(mdl_dir / f"Unified_XGB_TailFP_bin_f{k}.json")
        best_iters["Unified_XGB_TailFP_bin"].append(int(m_bin.best_iteration))

        # 2. Unified_XGB_TailFP_cls6
        yc6_tr, yc6_va = y_cls6[tr_idx], y_cls6[va_idx]
        wc6_tr = _norm_weights_multiclass(yc6_tr, w_tr, 6, (0, 1))
        wc6_va = _norm_weights_multiclass(yc6_va, w_va, 6, (0, 1))
        wc6_tr[(y_tr == 0) & (p_tr0 >= thr95)] *= 4.0
        wc6_va[(y_va == 0) & (p_va0 >= thr95)] *= 4.0
        m_c6 = _make_xgb(300 + k, args.threads, num_class=6)
        m_c6.fit(X_tr, yc6_tr, sample_weight=wc6_tr, eval_set=[(X_va, yc6_va)], sample_weight_eval_set=[wc6_va], verbose=False)
        pr6 = m_c6.predict_proba(X_te).astype(np.float32)
        oof_probs_cls6[te_idx] = pr6
        oof["Unified_XGB_TailFP_cls6"][te_idx] = _score_from_probs(pr6, (0, 1), (2, 3, 4, 5))
        m_c6.save_model(mdl_dir / f"Unified_XGB_TailFP_cls6_f{k}.json")
        best_iters["Unified_XGB_TailFP_cls6"].append(int(m_c6.best_iteration))

        # 3. Unified_XGB_TailFP_cls8
        yc8_tr, yc8_va = y_cls8[tr_idx], y_cls8[va_idx]
        wc8_tr = _norm_weights_multiclass(yc8_tr, w_tr, 8, (0, 1, 2))
        wc8_va = _norm_weights_multiclass(yc8_va, w_va, 8, (0, 1, 2))
        wc8_tr[(y_tr == 0) & (p_tr0 >= thr95)] *= 4.0
        wc8_va[(y_va == 0) & (p_va0 >= thr95)] *= 4.0
        m_c8 = _make_xgb(400 + k, args.threads, num_class=8)
        m_c8.fit(X_tr, yc8_tr, sample_weight=wc8_tr, eval_set=[(X_va, yc8_va)], sample_weight_eval_set=[wc8_va], verbose=False)
        pr8 = m_c8.predict_proba(X_te).astype(np.float32)
        oof_probs_cls8[te_idx] = pr8
        oof["Unified_XGB_TailFP_cls8"][te_idx] = _score_from_probs(pr8, (0, 1, 2), (3, 4, 5, 6, 7))
        m_c8.save_model(mdl_dir / f"Unified_XGB_TailFP_cls8_f{k}.json")
        best_iters["Unified_XGB_TailFP_cls8"].append(int(m_c8.best_iteration))

        print(
            f"  [Unified GBDT fold={k}] iters=(bin:{m_bin.best_iteration}, c6:{m_c6.best_iteration}, c8:{m_c8.best_iteration})",
            flush=True,
        )

    np.savez(
        args.out_dir / "oof_paradigm_b_gbdt.npz",
        oof_cls6=oof_probs_cls6,
        oof_cls8=oof_probs_cls8,
        **{f"oof_{m}": v for m, v in oof.items()},
    )

    mc_all = is_mc == 1
    m_ah, m_hm = ch_id != 1, ch_id == 1
    report: dict = {"elapsed_s": round(time.monotonic() - t0, 2), "best_iterations": best_iters, "models": {}}

    for m in model_names:
        sc = oof[m]
        auc_u = roc_auc_and_tail(is_sig[mc_all], sc[mc_all], w[mc_all])
        u_msd = {
            f"K_{ks}": eval_channel_or_union(sc, fit_msd, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=ks)
            for ks in (6, 9, 12, 15)
        }
        u_mreg = {
            f"K_{ks}": eval_channel_or_union(sc, fit_mreg, fit_vsc, w, is_mc, is_sig, is_qcd, gen_mult, n_srs=ks)
            for ks in (6, 9, 12, 15)
        }
        cats_msd, cats_mreg = {}, {}
        for cid, cname in CHANNELS_UNI.items():
            sel = ch_id == cid
            aucc = roc_auc_and_tail(is_sig[sel & mc_all], sc[sel & mc_all], w[sel & mc_all])
            cats_msd[cname] = {**aucc, **eval_channel_or_union(sc[sel], fit_msd[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3)}
            cats_mreg[cname] = {**aucc, **eval_channel_or_union(sc[sel], fit_mreg[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3)}
        z5_msd = float(np.sqrt(sum(cats_msd[c]["Z_syst20_tot"] ** 2 for c in CHANNELS_UNI.values())))
        z5_mreg = float(np.sqrt(sum(cats_mreg[c]["Z_syst20_tot"] ** 2 for c in CHANNELS_UNI.values())))
        z_ah = eval_channel_or_union(sc[m_ah], fit_msd[m_ah], fit_vsc[m_ah], w[m_ah], is_mc[m_ah], is_sig[m_ah], is_qcd[m_ah], gen_mult[m_ah], n_srs=9)["Z_syst20_tot"]
        z_hm = eval_channel_or_union(sc[m_hm], fit_msd[m_hm], fit_vsc[m_hm], w[m_hm], is_mc[m_hm], is_sig[m_hm], is_qcd[m_hm], gen_mult[m_hm], n_srs=3)["Z_syst20_tot"]

        report["models"][m] = {
            "union_auc": auc_u,
            "union_msd": u_msd,
            "union_mreg": u_mreg,
            "Z_2ch_msd": float(np.hypot(z_ah, z_hm)),
            "Z_5ch_msd": z5_msd,
            "Z_5ch_mreg": z5_mreg,
            "cats_msd": cats_msd,
            "cats_mreg": cats_mreg,
        }

    rep_path = args.out_dir / "paradigm_b_gbdt_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== DONE Paradigm B Unified GBDT ({report['elapsed_s']}s) -> {rep_path} ===", flush=True)
    for m, dm in report["models"].items():
        print(f"  {m:24s}: AUC={dm['union_auc']['auc']:.4f} eff1e4={dm['union_auc']['eff_1e4']:.4f} Z_K12(mSD)={dm['union_msd']['K_12']['Z_syst20_tot']:.4f} Z_2ch={dm['Z_2ch_msd']:.4f}")


if __name__ == "__main__":
    main()
