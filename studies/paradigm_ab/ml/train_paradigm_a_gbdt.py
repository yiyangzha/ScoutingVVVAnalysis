"""Stage 2 (vvv_py): Paradigm A Per-Channel Well-Optimized GBDT & Target-Granularity Study.

Trains 5-fold strictly OOF per-channel classifiers (3/5 train, 1/5 early-stopping val, 1/5 test)
on ml_dataset_v26.npz across all 5 conf7_unified hadronic channels:
  - XGB_BCE (baseline)
  - XGB_TailFP (Binary, 6x tail emphasis + early stopping)
  - LGB_TailFP (Binary, 6x tail emphasis + early stopping)
  - CatBoost_TailFP (Binary, 6x tail emphasis + early stopping)
  - XGB_TailFP_cls6 (6-class: VVV, VH, Top, VV, VJets, QCD -> saves full 6-class OOF probs)
  - XGB_TailFP_cls8 (8-class Decay/Topology -> saves full 8-class OOF probs, isolates Sig_lep_leak)
  - XGB_TailFP_gen0lep (Binary with 0.25x downweighted leptonic leakage in signal training)

Saves trained fold models for full-statistics Stage 3-4 DiffOpt + Combine scoring, plus
oof_paradigm_a_gbdt.npz and paradigm_a_gbdt_report.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import xgboost as xgb

from features_v26 import CHANNELS_UNI, build_target_labels
from locations import DATA_DIR
from metrics_and_sr_v26 import eval_channel_or_union, roc_auc_and_tail



def _norm_weights_binary(y: np.ndarray, w: np.ndarray, gen_mult: np.ndarray, downweight_lep: bool = False) -> np.ndarray:
    wn = np.abs(w).astype(np.float64).copy()
    if downweight_lep:
        lep_sig = (y == 1) & (gen_mult >= 2)
        wn[lep_sig] *= 0.25
    s_sum = float(np.sum(wn[y == 1]))
    b_sum = float(np.sum(wn[y == 0]))
    if s_sum > 0 and b_sum > 0:
        wn[y == 1] *= (b_sum / s_sum)
    return wn


def _norm_weights_multiclass(y: np.ndarray, w: np.ndarray, n_classes: int, sig_classes: tuple[int, ...]) -> np.ndarray:
    """Balance class totals so signal classes collectively equal background total and rare classes are visible."""
    wn = np.abs(w).astype(np.float64).copy()
    tot_target = float(np.sum(wn)) / float(n_classes)
    for c in range(n_classes):
        m = y == c
        sc = float(np.sum(wn[m]))
        if sc > 0:
            # Cap extreme upweighting of tiny classes at 50x while keeping balanced gradients
            factor = min(tot_target / sc, 50.0 * (tot_target / max(float(np.sum(wn[y == n_classes - 1])), 1.0)))
            wn[m] *= factor
    return wn


def _score_from_probs(probs: np.ndarray, sig_cols: tuple[int, ...], bkg_cols: tuple[int, ...]) -> np.ndarray:
    ps = np.sum(probs[:, sig_cols], axis=1)
    pb = np.sum(probs[:, bkg_cols], axis=1)
    return (1.0 / (1.0 + np.exp(-(np.log(np.maximum(ps, 1e-6)) - np.log(np.maximum(pb, 1e-6)))))).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "arrays" / "ml_dataset_v26.npz")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "stage2_a_gbdt")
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

    # Strict blinding check on loaded Data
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
        "XGB_BCE",
        "XGB_TailFP",
        "LGB_TailFP",
        "CatBoost_TailFP",
        "XGB_TailFP_gen0lep",
        "XGB_TailFP_cls6",
        "XGB_TailFP_cls8",
    ]
    oof: dict[str, np.ndarray] = {m: np.zeros(n_ev, dtype=np.float32) for m in model_names}
    oof_probs_cls6 = np.zeros((n_ev, 6), dtype=np.float32)
    oof_probs_cls8 = np.zeros((n_ev, 8), dtype=np.float32)

    y_cls6, _ = build_target_labels(proc_id, is_sig, gen_mult, mode="cls6")
    y_cls8, _ = build_target_labels(proc_id, is_sig, gen_mult, mode="cls8")
    best_iterations: dict[str, dict[str, list[int]]] = {m: {} for m in model_names}

    for cid, cname in CHANNELS_UNI.items():
        t_ch = time.monotonic()
        ch_m = ch_id == cid
        mc_ch = ch_m & (is_mc == 1) & (np.abs(w) > 0)
        da_ch = ch_m & da_mask
        print(f"\n[Channel {cid}: {cname}] MC={int(mc_ch.sum()):,}, Data={int(da_ch.sum()):,}", flush=True)
        for m in model_names:
            best_iterations[m][cname] = []

        for k in range(5):
            va_f = (k + 1) % 5
            tr_m = mc_ch & (fold != k) & (fold != va_f)
            va_m = mc_ch & (fold == va_f)
            te_m = ch_m & (fold == k)  # both MC and Data test_fold=k

            tr_idx = np.flatnonzero(tr_m)
            va_idx = np.flatnonzero(va_m)
            te_idx = np.flatnonzero(te_m)

            X_tr, y_tr, w_tr = X[tr_idx], is_sig[tr_idx], w[tr_idx]
            X_va, y_va, w_va = X[va_idx], is_sig[va_idx], w[va_idx]
            X_te = X[te_idx]

            wn_tr = _norm_weights_binary(y_tr, w_tr, gen_mult[tr_idx], downweight_lep=False)
            wn_va = _norm_weights_binary(y_va, w_va, gen_mult[va_idx], downweight_lep=False)

            # 1. XGB_BCE (early stopping on va_fold)
            m_bce = xgb.XGBClassifier(
                n_estimators=1800,
                max_depth=6,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=5.0,
                reg_lambda=2.0,
                tree_method="hist",
                eval_metric="logloss",
                early_stopping_rounds=80,
                n_jobs=args.threads,
                random_state=100 + k + cid * 10,
            )
            m_bce.fit(X_tr, y_tr, sample_weight=wn_tr, eval_set=[(X_va, y_va)], sample_weight_eval_set=[wn_va], verbose=False)
            oof["XGB_BCE"][te_idx] = m_bce.predict_proba(X_te)[:, 1]
            m_bce.save_model(mdl_dir / f"XGB_BCE_{cname}_f{k}.json")

            # TailFP hard-background reweighting (6x above q95 on tr_fold + va_fold)
            p_tr0 = m_bce.predict_proba(X_tr)[:, 1]
            p_va0 = m_bce.predict_proba(X_va)[:, 1]
            thr95 = float(np.quantile(p_tr0[y_tr == 0], 0.95))
            wt_tr = wn_tr.copy()
            wt_tr[(y_tr == 0) & (p_tr0 >= thr95)] *= 6.0
            wt_va = wn_va.copy()
            wt_va[(y_va == 0) & (p_va0 >= thr95)] *= 6.0

            # 2. XGB_TailFP
            m_xt = xgb.XGBClassifier(
                n_estimators=2000,
                max_depth=6,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=5.0,
                reg_lambda=2.0,
                tree_method="hist",
                eval_metric="logloss",
                early_stopping_rounds=80,
                n_jobs=args.threads,
                random_state=200 + k + cid * 10,
            )
            m_xt.fit(X_tr, y_tr, sample_weight=wt_tr, eval_set=[(X_va, y_va)], sample_weight_eval_set=[wt_va], verbose=False)
            oof["XGB_TailFP"][te_idx] = m_xt.predict_proba(X_te)[:, 1]
            m_xt.save_model(mdl_dir / f"XGB_TailFP_{cname}_f{k}.json")

            # 3. LGB_TailFP
            m_lgb = lgb.LGBMClassifier(
                n_estimators=2000,
                num_leaves=63,
                learning_rate=0.04,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                min_child_samples=80,
                reg_lambda=2.0,
                n_jobs=args.threads,
                random_state=300 + k + cid * 10,
                verbose=-1,
            )
            m_lgb.fit(
                X_tr, y_tr, sample_weight=wt_tr,
                eval_set=[(X_va, y_va)], eval_sample_weight=[wt_va],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            oof["LGB_TailFP"][te_idx] = m_lgb.predict_proba(X_te)[:, 1]
            m_lgb.booster_.save_model(str(mdl_dir / f"LGB_TailFP_{cname}_f{k}.txt"))

            # 4. CatBoost_TailFP
            m_cb = CatBoostClassifier(
                iterations=2000,
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=5.0,
                thread_count=args.threads,
                random_seed=400 + k + cid * 10,
                verbose=0,
            )
            m_cb.fit(X_tr, y_tr, sample_weight=wt_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
            oof["CatBoost_TailFP"][te_idx] = m_cb.predict_proba(X_te)[:, 1]
            m_cb.save_model(str(mdl_dir / f"CatBoost_TailFP_{cname}_f{k}.cbm"))

            # 5. XGB_TailFP_gen0lep (0.25x downweight leptonic signal contamination in training)
            wn_tr0 = _norm_weights_binary(y_tr, w_tr, gen_mult[tr_idx], downweight_lep=True)
            wn_va0 = _norm_weights_binary(y_va, w_va, gen_mult[va_idx], downweight_lep=True)
            wt_tr0 = wn_tr0.copy(); wt_tr0[(y_tr == 0) & (p_tr0 >= thr95)] *= 6.0
            wt_va0 = wn_va0.copy(); wt_va0[(y_va == 0) & (p_va0 >= thr95)] *= 6.0
            m_g0 = xgb.XGBClassifier(
                n_estimators=2000, max_depth=6, learning_rate=0.04, subsample=0.8,
                colsample_bytree=0.7, min_child_weight=5.0, reg_lambda=2.0,
                tree_method="hist", eval_metric="logloss", early_stopping_rounds=80,
                n_jobs=args.threads, random_state=500 + k + cid * 10,
            )
            m_g0.fit(X_tr, y_tr, sample_weight=wt_tr0, eval_set=[(X_va, y_va)], sample_weight_eval_set=[wt_va0], verbose=False)
            oof["XGB_TailFP_gen0lep"][te_idx] = m_g0.predict_proba(X_te)[:, 1]
            m_g0.save_model(mdl_dir / f"XGB_TailFP_gen0lep_{cname}_f{k}.json")

            # 6. XGB_TailFP_cls6 (VVV, VH, Top, VV, VJets, QCD)
            yc6_tr = y_cls6[tr_idx]
            yc6_va = y_cls6[va_idx]
            wc6_tr = _norm_weights_multiclass(yc6_tr, w_tr, 6, (0, 1))
            wc6_va = _norm_weights_multiclass(yc6_va, w_va, 6, (0, 1))
            wc6_tr[(y_tr == 0) & (p_tr0 >= thr95)] *= 4.0
            wc6_va[(y_va == 0) & (p_va0 >= thr95)] *= 4.0
            m_c6 = xgb.XGBClassifier(
                n_estimators=1800, max_depth=6, learning_rate=0.04, subsample=0.8,
                colsample_bytree=0.7, min_child_weight=5.0, reg_lambda=2.0,
                objective="multi:softprob", num_class=6, eval_metric="mlogloss",
                tree_method="hist", early_stopping_rounds=80,
                n_jobs=args.threads, random_state=600 + k + cid * 10,
            )
            m_c6.fit(X_tr, yc6_tr, sample_weight=wc6_tr, eval_set=[(X_va, yc6_va)], sample_weight_eval_set=[wc6_va], verbose=False)
            pr6 = m_c6.predict_proba(X_te).astype(np.float32)
            oof_probs_cls6[te_idx] = pr6
            oof["XGB_TailFP_cls6"][te_idx] = _score_from_probs(pr6, (0, 1), (2, 3, 4, 5))
            m_c6.save_model(mdl_dir / f"XGB_TailFP_cls6_{cname}_f{k}.json")

            # 7. XGB_TailFP_cls8 (Decay/Topology: VVV_had, VH_had, had_MET, lep_leak, Top, VV, VJets, QCD)
            yc8_tr = y_cls8[tr_idx]
            yc8_va = y_cls8[va_idx]
            wc8_tr = _norm_weights_multiclass(yc8_tr, w_tr, 8, (0, 1, 2))
            wc8_va = _norm_weights_multiclass(yc8_va, w_va, 8, (0, 1, 2))
            wc8_tr[(y_tr == 0) & (p_tr0 >= thr95)] *= 4.0
            wc8_va[(y_va == 0) & (p_va0 >= thr95)] *= 4.0
            m_c8 = xgb.XGBClassifier(
                n_estimators=1800, max_depth=6, learning_rate=0.04, subsample=0.8,
                colsample_bytree=0.7, min_child_weight=5.0, reg_lambda=2.0,
                objective="multi:softprob", num_class=8, eval_metric="mlogloss",
                tree_method="hist", early_stopping_rounds=80,
                n_jobs=args.threads, random_state=700 + k + cid * 10,
            )
            m_c8.fit(X_tr, yc8_tr, sample_weight=wc8_tr, eval_set=[(X_va, yc8_va)], sample_weight_eval_set=[wc8_va], verbose=False)
            pr8 = m_c8.predict_proba(X_te).astype(np.float32)
            oof_probs_cls8[te_idx] = pr8
            oof["XGB_TailFP_cls8"][te_idx] = _score_from_probs(pr8, (0, 1, 2), (3, 4, 5, 6, 7))
            m_c8.save_model(mdl_dir / f"XGB_TailFP_cls8_{cname}_f{k}.json")

            best_iterations["XGB_BCE"][cname].append(int(m_bce.best_iteration))
            best_iterations["XGB_TailFP"][cname].append(int(m_xt.best_iteration))
            best_iterations["LGB_TailFP"][cname].append(int(m_lgb.best_iteration_))
            best_iterations["CatBoost_TailFP"][cname].append(int(m_cb.get_best_iteration()))
            best_iterations["XGB_TailFP_gen0lep"][cname].append(int(m_g0.best_iteration))
            best_iterations["XGB_TailFP_cls6"][cname].append(int(m_c6.best_iteration))
            best_iterations["XGB_TailFP_cls8"][cname].append(int(m_c8.best_iteration))
            print(
                f"  fold={k}: best_iters=(bce:{m_bce.best_iteration}, xtfp:{m_xt.best_iteration}, "
                f"lgb:{m_lgb.best_iteration_}, cb:{m_cb.get_best_iteration()}, c6:{m_c6.best_iteration}, c8:{m_c8.best_iteration})",
                flush=True,
            )
        print(f"  [Channel {cname}] finished in {time.monotonic() - t_ch:.1f}s", flush=True)

    # Save OOF predictions
    np.savez(
        args.out_dir / "oof_paradigm_a_gbdt.npz",
        oof_cls6=oof_probs_cls6,
        oof_cls8=oof_probs_cls8,
        **{f"oof_{m}": v for m, v in oof.items()},
    )

    # Evaluate across all 5 channels (4-ch all-had & 5-ch +had_met) on BOTH m_SD and m_reg_w2p
    report: dict = {"elapsed_s": round(time.monotonic() - t0, 2), "best_iterations": best_iterations, "models": {}}
    allhad_cids = (0, 2, 3, 4)
    all5_cids = (0, 1, 2, 3, 4)
    for m in model_names:
        sc = oof[m]
        cats_msd, cats_mreg = {}, {}
        for cid, cname in CHANNELS_UNI.items():
            sel = ch_id == cid
            sel_mc = sel & (is_mc == 1)
            auc_d = roc_auc_and_tail(is_sig[sel_mc], sc[sel_mc], w[sel_mc])
            cats_msd[cname] = {
                **auc_d,
                **eval_channel_or_union(
                    sc[sel], fit_msd[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3
                ),
            }
            cats_mreg[cname] = {
                **auc_d,
                **eval_channel_or_union(
                    sc[sel], fit_mreg[sel], fit_vsc[sel], w[sel], is_mc[sel], is_sig[sel], is_qcd[sel], gen_mult[sel], n_srs=3
                ),
            }
        report["models"][m] = {
            "Z_4ch_msd": float(np.sqrt(sum(cats_msd[CHANNELS_UNI[c]]["Z_syst20_tot"] ** 2 for c in allhad_cids))),
            "Z_5ch_msd": float(np.sqrt(sum(cats_msd[CHANNELS_UNI[c]]["Z_syst20_tot"] ** 2 for c in all5_cids))),
            "Z_4ch_mreg": float(np.sqrt(sum(cats_mreg[CHANNELS_UNI[c]]["Z_syst20_tot"] ** 2 for c in allhad_cids))),
            "Z_5ch_mreg": float(np.sqrt(sum(cats_mreg[CHANNELS_UNI[c]]["Z_syst20_tot"] ** 2 for c in all5_cids))),
            "mean_auc": float(np.mean([cats_msd[CHANNELS_UNI[c]]["auc"] for c in all5_cids])),
            "mean_eff_1e4": float(np.mean([cats_msd[CHANNELS_UNI[c]]["eff_1e4"] for c in all5_cids])),
            "cats_msd": cats_msd,
            "cats_mreg": cats_mreg,
        }

    rep_path = args.out_dir / "paradigm_a_gbdt_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== DONE Paradigm A GBDT ({report['elapsed_s']}s) -> {rep_path} ===", flush=True)
    for m, d_m in report["models"].items():
        print(f"  {m:20s}: Z_5ch(mSD)={d_m['Z_5ch_msd']:.4f} Z_5ch(mReg)={d_m['Z_5ch_mreg']:.4f} Z_4ch(mSD)={d_m['Z_4ch_msd']:.4f} eff1e4={d_m['mean_eff_1e4']:.4f}")


if __name__ == "__main__":
    main()
