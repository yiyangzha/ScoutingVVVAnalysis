"""Stage-2 (vvv_py) GBDT training backend (XGBoost, LightGBM, CatBoost) with Pass_win stopping & HPO."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import numpy as np
import xgboost as xgb

from features_v26 import build_target_labels
from metrics_and_sr_v26 import roc_auc_and_tail
from stage2_common import (
    TARGET_CLASS_MAP,
    allocate_fold_output_dir,
    assert_arrays_blinded,
    compute_prior_log_offsets,
    get_fold_masks,
    get_peak_rss_mb,
    get_subset_specs,
    logits_to_signal_logit_and_score,
    normalize_training_weights,
    validate_gbdt_hpo_config,
)

PASS_WIN_VSC_MIN = 0.10
PASS_WIN_MASS_MIN_GEV = 50.0
PASS_WIN_MASS_MAX_GEV = 150.0
FAIL_NEAR_VSC_MIN = 0.01
FAIL_NEAR_VSC_MAX = 0.10
FAIL_NEAR_MASS_MIN_GEV = 20.0
FAIL_NEAR_MASS_MAX_GEV = 250.0


def _pass_win_and_fail_near_masks(
    wn: np.ndarray,
    fit_vsc: np.ndarray,
    fit_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks for Pass_win (stopping/selection) and Fail_near (diagnostic)."""
    pos_m = (wn > 0.0) & np.isfinite(fit_vsc) & np.isfinite(fit_m)
    pw_m = (
        pos_m
        & (fit_vsc >= PASS_WIN_VSC_MIN)
        & (fit_m >= PASS_WIN_MASS_MIN_GEV)
        & (fit_m <= PASS_WIN_MASS_MAX_GEV)
    )
    fn_m = (
        pos_m
        & (fit_vsc >= FAIL_NEAR_VSC_MIN)
        & (fit_vsc < FAIL_NEAR_VSC_MAX)
        & (fit_m >= FAIL_NEAR_MASS_MIN_GEV)
        & (fit_m <= FAIL_NEAR_MASS_MAX_GEV)
    )
    return pw_m, fn_m


def _xgb_bin_tailfp_obj(alpha: float):
    def _obj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
        y = dtrain.get_label()
        w = dtrain.get_weight()
        p = 1.0 / (1.0 + np.exp(-np.clip(preds, -20.0, 20.0)))
        mult = np.where(y < 0.5, 1.0 + alpha * p * p, 1.0)
        grad = w * mult * (p - y)
        hess = w * mult * np.maximum(p * (1.0 - p), 1e-4)
        return grad, hess

    def _eval(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
        y = dtrain.get_label()
        w = dtrain.get_weight()
        p = 1.0 / (1.0 + np.exp(-np.clip(preds, -20.0, 20.0)))
        mult = np.where(y < 0.5, 1.0 + alpha * p * p, 1.0)
        bce = np.maximum(preds, 0.0) - preds * y + np.log1p(np.exp(-np.abs(preds)))
        sw = max(float(np.sum(w)), 1e-12)
        return "tailfp", float(np.sum(w * mult * bce) / sw)

    return _obj, _eval


def _xgb_mc_tailfp_obj(n_classes: int, sig_cols: tuple[int, ...], alpha: float):
    sig_arr = np.array(sig_cols, dtype=np.int64)

    def _obj(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
        y = dtrain.get_label().astype(np.int64)
        w = dtrain.get_weight()
        sh = preds.shape
        m = preds.reshape(-1, n_classes) if preds.ndim == 1 else preds
        m_shift = m - np.max(m, axis=1, keepdims=True)
        ex = np.exp(m_shift)
        pr = ex / np.sum(ex, axis=1, keepdims=True)
        psig = np.sum(pr[:, sig_arr], axis=1)
        is_bkg = ~np.isin(y, sig_arr)
        mult = np.where(is_bkg, 1.0 + alpha * psig * psig, 1.0)
        oh = np.zeros_like(pr)
        oh[np.arange(len(y)), y] = 1.0
        wm = (w * mult)[:, None]
        grad = wm * (pr - oh)
        hess = wm * np.maximum(2.0 * pr * (1.0 - pr), 1e-4)
        return grad.reshape(sh), hess.reshape(sh)

    def _eval(preds: np.ndarray, dtrain: xgb.DMatrix) -> tuple[str, float]:
        y = dtrain.get_label().astype(np.int64)
        w = dtrain.get_weight()
        m = preds.reshape(-1, n_classes) if preds.ndim == 1 else preds
        m_max = np.max(m, axis=1, keepdims=True)
        lse = m_max[:, 0] + np.log(np.sum(np.exp(m - m_max), axis=1))
        ce = lse - m[np.arange(len(y)), y]
        pr = np.exp(m - lse[:, None])
        psig = np.sum(pr[:, sig_arr], axis=1)
        is_bkg = ~np.isin(y, sig_arr)
        mult = np.where(is_bkg, 1.0 + alpha * psig * psig, 1.0)
        sw = max(float(np.sum(w)), 1e-12)
        return "mc_tailfp", float(np.sum(w * mult * ce) / sw)

    return _obj, _eval


def _lgb_bin_tailfp_obj(alpha: float):
    def _obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        y = train_data.get_label()
        w = train_data.get_weight()
        p = 1.0 / (1.0 + np.exp(-np.clip(preds, -20.0, 20.0)))
        mult = np.where(y < 0.5, 1.0 + alpha * p * p, 1.0)
        grad = w * mult * (p - y)
        hess = w * mult * np.maximum(p * (1.0 - p), 1e-4)
        return grad, hess

    def _eval(preds: np.ndarray, val_data: lgb.Dataset) -> tuple[str, float, bool]:
        y = val_data.get_label()
        w = val_data.get_weight()
        p = 1.0 / (1.0 + np.exp(-np.clip(preds, -20.0, 20.0)))
        mult = np.where(y < 0.5, 1.0 + alpha * p * p, 1.0)
        bce = np.maximum(preds, 0.0) - preds * y + np.log1p(np.exp(-np.abs(preds)))
        sw = max(float(np.sum(w)), 1e-12)
        return "tailfp", float(np.sum(w * mult * bce) / sw), False

    return _obj, _eval


def _make_catboost_tailfp_obj_and_metric(alpha: float):
    """Build Numba-optimizable per-iteration CatBoost TailFP objective and metric (F-G2a-08)."""
    a_val = float(alpha)

    class TailFPObjective:
        def calc_ders_range(self, approxes, targets, weights):
            res = []
            for i in range(len(approxes)):
                x = approxes[i]
                if x > 20.0:
                    x = 20.0
                elif x < -20.0:
                    x = -20.0
                p = 1.0 / (1.0 + math.exp(-x))
                t = targets[i]
                mult = 1.0 + a_val * p * p if t < 0.5 else 1.0
                hb = p * (1.0 - p)
                if hb < 1e-4:
                    hb = 1e-4
                d1 = mult * (t - p)
                d2 = -mult * hb
                if weights is not None:
                    w = weights[i]
                    d1 *= w
                    d2 *= w
                res.append((d1, d2))
            return res

    class TailFPMetric:
        def is_max_optimal(self):
            return False

        def evaluate(self, approxes, target, weight):
            a = approxes[0]
            err = 0.0
            wsum = 0.0
            for i in range(len(a)):
                x = a[i]
                t = target[i]
                xc = 20.0 if x > 20.0 else (-20.0 if x < -20.0 else x)
                p = 1.0 / (1.0 + math.exp(-xc))
                mult = 1.0 + a_val * p * p if t < 0.5 else 1.0
                ax = x if x >= 0.0 else -x
                bce = (x if x > 0.0 else 0.0) - x * t + math.log1p(math.exp(-ax))
                w = 1.0 if weight is None else weight[i]
                err += w * mult * bce
                wsum += w
            return err, wsum

        def get_final_error(self, error, weight):
            return error / max(weight, 1e-12)

    return TailFPObjective(), TailFPMetric()


def _eval_gbdt_loss_np(
    margins: np.ndarray,
    y: np.ndarray,
    wn: np.ndarray,
    *,
    target_mode: str,
    loss_mode: str,
    alpha: float,
) -> float:
    """Evaluate the GBDT training objective on raw margins for a weighted validation slice."""
    sw = max(float(np.sum(wn)), 1e-12)
    m_arr = np.asarray(margins, dtype=np.float64)
    if np.any(~np.isfinite(m_arr)):
        return float("nan")
    if target_mode == "binary":
        z = m_arr.reshape(-1)
        yf = np.asarray(y, dtype=np.float64)
        bce = np.maximum(z, 0.0) - z * yf + np.log1p(np.exp(-np.abs(z)))
        if loss_mode == "bce" or alpha <= 0.0:
            return float(np.sum(wn * bce) / sw)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        mult = np.where(yf < 0.5, 1.0 + float(alpha) * p * p, 1.0)
        return float(np.sum(wn * mult * bce) / sw)

    n_cls = int(TARGET_CLASS_MAP[target_mode]["n_classes"])
    sig_arr = np.array(TARGET_CLASS_MAP[target_mode]["sig_cols"], dtype=np.int64)
    m = m_arr.reshape(-1, n_cls)
    yi = np.asarray(y, dtype=np.int64)
    m_max = np.max(m, axis=1, keepdims=True)
    lse = m_max[:, 0] + np.log(np.sum(np.exp(m - m_max), axis=1))
    ce = lse - m[np.arange(len(yi)), yi]
    if loss_mode in ("bce", "ce") or alpha <= 0.0:
        return float(np.sum(wn * ce) / sw)
    pr = np.exp(m - lse[:, None])
    psig = np.sum(pr[:, sig_arr], axis=1)
    is_bkg = ~np.isin(yi, sig_arr)
    mult = np.where(is_bkg, 1.0 + float(alpha) * psig * psig, 1.0)
    return float(np.sum(wn * mult * ce) / sw)


class PassWinEarlyStopper:
    """Monitor Pass_win validation eff_1e3 (AUC fallback if 0) matching neural Rule (ii)."""

    def __init__(
        self,
        *,
        eval_period: int,
        warmup_rounds: int,
        patience_rounds: int,
        rel_delta: float,
        max_rounds: int,
    ) -> None:
        if eval_period < 1:
            raise ValueError(f"eval_period must be >= 1, got {eval_period}")
        if warmup_rounds < 0:
            raise ValueError(f"warmup_rounds must be >= 0, got {warmup_rounds}")
        if patience_rounds < 1:
            raise ValueError(f"patience_rounds must be >= 1, got {patience_rounds}")
        if rel_delta < 0.0:
            raise ValueError(f"rel_delta must be >= 0.0, got {rel_delta}")
        if max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
        self.eval_period = int(eval_period)
        self.warmup_rounds = int(warmup_rounds)
        self.patience_rounds = int(patience_rounds)
        self.rel_delta = float(rel_delta)
        self.max_rounds = int(max_rounds)

        self.best_n_trees = 0
        self.best_pw_e3 = -1.0
        self.best_pw_e4 = -1.0
        self.best_pw_auc = -1.0
        self.best_pw_val_obj = float("nan")
        self.best_roc_pw: dict[str, Any] = {"evaluable": False}
        self.best_pw_margins: np.ndarray | None = None

        self.last_n_trees = 0
        self.last_pw_val_obj = float("nan")
        self.last_roc_pw: dict[str, Any] = {"evaluable": False}
        self.last_pw_margins: np.ndarray | None = None

        self.early_stopped = False
        self.non_finite = False
        self.curve: list[dict[str, Any]] = []

    def should_eval(self, n_trees: int) -> bool:
        return (int(n_trees) % self.eval_period == 0) or (int(n_trees) >= self.max_rounds)

    def record(
        self,
        n_trees: int,
        pw_margins: np.ndarray,
        roc_pw: dict[str, Any],
        pw_val_obj: float,
    ) -> tuple[bool, bool]:
        """Record one Pass_win evaluation point and return `(improved, should_stop)`."""
        nt = int(n_trees)
        margins_cp = np.asarray(pw_margins, dtype=np.float64).copy()
        obj_f = float(pw_val_obj)
        self.last_n_trees = nt
        self.last_pw_val_obj = obj_f
        self.last_roc_pw = roc_pw
        self.last_pw_margins = margins_cp

        if not math.isfinite(obj_f):
            self.non_finite = True
            self.curve.append(
                {
                    "n_trees": nt,
                    "in_post_warmup": bool(nt > self.warmup_rounds),
                    "pw_eff_1e3": None,
                    "pw_eff_1e4": None,
                    "pw_auc": None,
                    "pw_val_obj": None,
                }
            )
            return False, True

        ev_ok = bool(roc_pw.get("evaluable"))
        self.curve.append(
            {
                "n_trees": nt,
                "in_post_warmup": bool(nt > self.warmup_rounds),
                "pw_eff_1e3": round(float(roc_pw["eff_1e3"]), 6) if ev_ok else None,
                "pw_eff_1e4": round(float(roc_pw["eff_1e4"]), 6) if ev_ok else None,
                "pw_auc": round(float(roc_pw["auc"]), 6) if ev_ok else None,
                "pw_val_obj": round(obj_f, 6),
            }
        )

        if nt <= self.warmup_rounds:
            return False, False

        improved = False
        if ev_ok:
            cand_e3 = float(roc_pw["eff_1e3"])
            cand_e4 = float(roc_pw["eff_1e4"])
            cand_auc = float(roc_pw["auc"])
            if self.best_n_trees <= 0:
                improved = True
            elif cand_e3 > 0.0 or self.best_pw_e3 > 0.0:
                min_improv = self.rel_delta * max(abs(self.best_pw_e3), 1e-6)
                improved = (cand_e3 - self.best_pw_e3) >= min_improv
            else:
                min_improv = self.rel_delta * max(abs(self.best_pw_auc), 1e-6)
                improved = (cand_auc - self.best_pw_auc) >= min_improv

        if improved:
            self.best_n_trees = nt
            self.best_pw_e3 = cand_e3
            self.best_pw_e4 = cand_e4
            self.best_pw_auc = cand_auc
            self.best_pw_val_obj = obj_f
            self.best_roc_pw = roc_pw
            self.best_pw_margins = margins_cp
            return True, False

        if self.best_n_trees > 0 and (nt - self.best_n_trees) >= self.patience_rounds:
            self.early_stopped = True
            return False, True

        return False, False

    def finalize(self, fallback_n_trees: int) -> dict[str, Any]:
        """Finalize checkpoint, cap_hit, and convergence status matching neural Rule (ii)."""
        if self.non_finite:
            sel_nt = self.best_n_trees if self.best_n_trees > 0 else max(1, int(fallback_n_trees))
            roc_out = self.best_roc_pw if self.best_n_trees > 0 else self.last_roc_pw
            obj_out = self.best_pw_val_obj if self.best_n_trees > 0 else self.last_pw_val_obj
            margins_out = self.best_pw_margins if self.best_pw_margins is not None else self.last_pw_margins
            return {
                "best_n_trees": int(sel_nt),
                "cap_hit": True,
                "converged": False,
                "convergence_reason": "non_finite",
                "best_roc_pw": roc_out,
                "best_pw_val_obj": float(obj_out),
                "best_pw_margins": margins_out,
            }

        if self.best_n_trees <= 0 or self.best_n_trees <= self.warmup_rounds:
            sel_nt = self.last_n_trees if self.last_n_trees > 0 else max(1, int(fallback_n_trees))
            return {
                "best_n_trees": int(sel_nt),
                "cap_hit": True,
                "converged": False,
                "convergence_reason": "no_post_warmup_checkpoint",
                "best_roc_pw": self.last_roc_pw,
                "best_pw_val_obj": float(self.last_pw_val_obj),
                "best_pw_margins": self.last_pw_margins,
            }

        if self.early_stopped:
            cap_hit = False
            converged = True
            reason = "early_stopped"
        else:
            cap_hit = self.best_n_trees > (self.max_rounds - self.patience_rounds)
            converged = not cap_hit
            reason = "cap_hit" if cap_hit else "patience_elapsed_at_max_rounds"

        return {
            "best_n_trees": int(self.best_n_trees),
            "cap_hit": bool(cap_hit),
            "converged": bool(converged),
            "convergence_reason": reason,
            "best_roc_pw": self.best_roc_pw,
            "best_pw_val_obj": float(self.best_pw_val_obj),
            "best_pw_margins": self.best_pw_margins,
        }


def gbdt_trial_selection_key(
    *,
    converged: bool,
    roc_pw: dict[str, Any],
    pw_val_obj: float,
) -> tuple[float, float, float, float, float]:
    """Strict lexicographic 5-tuple matching the neural backend (no tie band)."""
    if roc_pw.get("evaluable"):
        pw_e3_k = float(roc_pw["eff_1e3"])
        pw_e4_k = float(roc_pw["eff_1e4"])
        pw_auc_k = float(roc_pw["auc"])
    else:
        pw_e3_k = -1.0
        pw_e4_k = -1.0
        pw_auc_k = -1.0
    neg_obj_k = -float(pw_val_obj) if math.isfinite(float(pw_val_obj)) else -1e30
    return (1.0 if converged else 0.0, pw_e3_k, pw_e4_k, pw_auc_k, neg_obj_k)


def compute_pass_win_bootstrap_sd(
    is_sig_pw: np.ndarray,
    score_pw: np.ndarray,
    w_pw: np.ndarray,
    *,
    n_rep: int = 200,
    seed: int = 23000,
) -> dict[str, Any]:
    """Compute fixed-seed Pass_win bootstrap SDs on (eff_1e3, eff_1e4, AUC) as effect sizes only."""
    y = np.asarray(is_sig_pw, dtype=np.int64)
    sc = np.asarray(score_pw, dtype=np.float64)
    w = np.asarray(w_pw, dtype=np.float64)
    n = len(y)
    if n == 0 or int(n_rep) < 2:
        raise ValueError(f"Invalid bootstrap inputs: n={n}, n_rep={n_rep}")

    rng = np.random.default_rng(int(seed))
    aucs: list[float] = []
    e3s: list[float] = []
    e4s: list[float] = []
    for _ in range(int(n_rep)):
        idx = rng.integers(0, n, size=n)
        r = roc_auc_and_tail(y[idx], sc[idx], w[idx])
        if r.get("evaluable"):
            aucs.append(float(r["auc"]))
            e3s.append(float(r["eff_1e3"]))
            e4s.append(float(r["eff_1e4"]))

    return {
        "n_rep": int(n_rep),
        "seed": int(seed),
        "n_valid_reps": len(e3s),
        "boot_mean_e3": round(float(np.mean(e3s)), 6) if e3s else None,
        "boot_sd_e3": round(float(np.std(e3s, ddof=1)), 6) if len(e3s) > 1 else None,
        "boot_sd_e4": round(float(np.std(e4s, ddof=1)), 6) if len(e4s) > 1 else None,
        "boot_sd_auc": round(float(np.std(aucs, ddof=1)), 6) if len(aucs) > 1 else None,
        "role": "diagnostic_effect_size_only",
    }


def _xgb_predict_chunked(
    bst: xgb.Booster,
    X_slice: np.ndarray,
    best_iter: int,
    *,
    chunk_size: int = 500_000,
    threads: int = 4,
) -> np.ndarray:
    """Predict raw margins in bounded-memory chunks without altering numerical output."""
    n = len(X_slice)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n <= chunk_size:
        dm = xgb.DMatrix(X_slice, nthread=threads)
        out = bst.predict(dm, iteration_range=(0, best_iter + 1), output_margin=True)
        del dm
        return np.asarray(out, dtype=np.float64)
    parts: list[np.ndarray] = []
    for s0 in range(0, n, chunk_size):
        e0 = min(s0 + chunk_size, n)
        dm = xgb.DMatrix(X_slice[s0:e0], nthread=threads)
        parts.append(
            np.asarray(
                bst.predict(dm, iteration_range=(0, best_iter + 1), output_margin=True),
                dtype=np.float64,
            )
        )
        del dm
    return np.concatenate(parts, axis=0)


def _fit_single_gbdt_trial(
    family: str,
    loss_mode: str,
    target_mode: str,
    hp: dict[str, Any],
    *,
    Xt: np.ndarray | None,
    yt: np.ndarray,
    wt: np.ndarray,
    Xv_pw: np.ndarray | None,
    yv_pw: np.ndarray,
    wn_pw: np.ndarray,
    is_sig_pw: np.ndarray,
    w_phys_pw: np.ndarray,
    prior_offsets: np.ndarray,
    dtr: xgb.DMatrix | None = None,
    dva_pw: xgb.DMatrix | None = None,
    threads: int,
    max_rounds: int,
    eval_period: int,
    warmup_rounds: int,
    patience_rounds: int,
    early_stop_rel_delta: float,
    seed: int,
) -> dict[str, Any]:
    """Train one GBDT trial with Pass_win early stopping every eval_period rounds."""
    n_classes = TARGET_CLASS_MAP[target_mode]["n_classes"]
    sig_cols = TARGET_CLASS_MAP[target_mode]["sig_cols"]
    alpha = float(hp.get("tail_alpha", 6.0)) if loss_mode == "tail_fp" else 0.0

    stopper = PassWinEarlyStopper(
        eval_period=eval_period,
        warmup_rounds=warmup_rounds,
        patience_rounds=patience_rounds,
        rel_delta=early_stop_rel_delta,
        max_rounds=max_rounds,
    )

    def _eval_margins_on_pw(pw_margins: np.ndarray) -> tuple[dict[str, Any], float]:
        pw_m = np.asarray(pw_margins, dtype=np.float64)
        if np.any(~np.isfinite(pw_m)):
            return {"evaluable": False}, float("nan")
        pw_logit, _, _ = logits_to_signal_logit_and_score(
            pw_m,
            target_mode,
            prior_log_offsets=prior_offsets,
        )
        roc_pw = roc_auc_and_tail(is_sig_pw, pw_logit, w_phys_pw)
        pw_val_obj = _eval_gbdt_loss_np(
            pw_m,
            yv_pw,
            wn_pw,
            target_mode=target_mode,
            loss_mode=loss_mode,
            alpha=alpha,
        )
        return roc_pw, pw_val_obj

    n_rounds_trained = 0

    if family == "xgb":
        assert dtr is not None and dva_pw is not None
        params: dict[str, Any] = {
            "max_depth": int(hp["max_depth"]),
            "eta": float(hp["learning_rate"]),
            "min_child_weight": float(hp["min_child_weight"]),
            "reg_lambda": float(hp["reg_lambda"]),
            "colsample_bytree": float(hp["colsample_bytree"]),
            "subsample": float(hp["subsample"]),
            "tree_method": "hist",
            "nthread": int(threads),
            "seed": int(seed),
        }

        class _XGBPassWinCallback(xgb.callback.TrainingCallback):
            def after_iteration(self, model: xgb.Booster, epoch: int, evals_log: dict[str, Any]) -> bool:
                n_trees = int(epoch) + 1
                if not stopper.should_eval(n_trees):
                    return False
                pw_margins = model.predict(dva_pw, iteration_range=(0, n_trees), output_margin=True)
                roc_pw, pw_val_obj = _eval_margins_on_pw(pw_margins)
                _, should_stop = stopper.record(n_trees, pw_margins, roc_pw, pw_val_obj)
                return bool(should_stop)

        cb = _XGBPassWinCallback()
        if target_mode == "binary" and loss_mode == "bce":
            params.update({"objective": "binary:logistic", "eval_metric": "logloss"})
            bst = xgb.train(
                params,
                dtr,
                num_boost_round=max_rounds,
                evals=[],
                callbacks=[cb],
                verbose_eval=False,
            )
        elif target_mode == "binary":
            params.update({"base_score": 0.0, "disable_default_eval_metric": 1})
            obj_fn, _ = _xgb_bin_tailfp_obj(alpha)
            bst = xgb.train(
                params,
                dtr,
                num_boost_round=max_rounds,
                evals=[],
                obj=obj_fn,
                callbacks=[cb],
                verbose_eval=False,
            )
        else:
            params.update({"num_class": n_classes, "base_score": 0.0, "disable_default_eval_metric": 1})
            obj_fn, _ = _xgb_mc_tailfp_obj(n_classes, sig_cols, alpha)
            bst = xgb.train(
                params,
                dtr,
                num_boost_round=max_rounds,
                evals=[],
                obj=obj_fn,
                callbacks=[cb],
                verbose_eval=False,
            )

        n_rounds_trained = int(bst.num_boosted_rounds())
        fin = stopper.finalize(n_rounds_trained)
        sel_n_trees = int(fin["best_n_trees"])
        bst_trunc = bst[:sel_n_trees]
        if bst_trunc is not bst:
            del bst
        if int(bst_trunc.num_boosted_rounds()) != sel_n_trees:
            raise RuntimeError(
                f"XGBoost truncation mismatch: got {bst_trunc.num_boosted_rounds()} != {sel_n_trees}"
            )
        best_iter = sel_n_trees - 1
        model_obj = bst_trunc
        model_ext = "json"

    elif family == "lgb":
        if target_mode != "binary":
            raise ValueError("LightGBM backend currently supports binary target_mode only")
        assert Xt is not None and Xv_pw is not None
        ltr = lgb.Dataset(Xt, label=yt, weight=wt)
        eff_min_child = min(int(hp["min_child_samples"]), max(5, len(Xt) // 10))
        lgb_params: dict[str, Any] = {
            "num_leaves": int(hp["num_leaves"]),
            "min_child_samples": eff_min_child,
            "learning_rate": float(hp["learning_rate"]),
            "reg_lambda": float(hp["reg_lambda"]),
            "colsample_bytree": float(hp["colsample_bytree"]),
            "subsample": float(hp["subsample"]),
            "subsample_freq": 1,
            "n_jobs": int(threads),
            "seed": int(seed),
            "deterministic": True,
            "verbose": -1,
        }
        if loss_mode == "bce":
            lgb_params.update({"objective": "binary", "metric": "None"})
        else:
            obj_fn, _ = _lgb_bin_tailfp_obj(alpha)
            lgb_params.update({"objective": obj_fn, "metric": "None"})

        def _lgb_pass_win_cb(env: lgb.callback.CallbackEnv) -> None:
            n_trees = int(env.iteration) + 1
            if not stopper.should_eval(n_trees):
                return
            pw_margins = env.model.predict(Xv_pw, raw_score=True, num_iteration=n_trees)
            roc_pw, pw_val_obj = _eval_margins_on_pw(pw_margins)
            _, should_stop = stopper.record(n_trees, pw_margins, roc_pw, pw_val_obj)
            if should_stop:
                stop_idx = max(0, (stopper.best_n_trees if stopper.best_n_trees > 0 else n_trees) - 1)
                raise lgb.EarlyStopException(stop_idx, [("pw_eff_1e3", "pw", 0.0, True)])

        lbst = lgb.train(
            lgb_params,
            ltr,
            num_boost_round=max_rounds,
            callbacks=[_lgb_pass_win_cb],
        )
        n_rounds_trained = int(lbst.current_iteration())
        fin = stopper.finalize(n_rounds_trained)
        sel_n_trees = int(fin["best_n_trees"])
        best_iter = sel_n_trees
        model_obj = lbst
        model_ext = "txt"
        del ltr

    elif family == "catboost":
        if target_mode != "binary":
            raise ValueError("CatBoost backend currently supports binary target_mode only")
        assert Xt is not None and Xv_pw is not None
        ptr = Pool(Xt, label=yt, weight=wt)
        cb_base_kwargs: dict[str, Any] = {
            "depth": int(hp["depth"]),
            "learning_rate": float(hp["learning_rate"]),
            "l2_leaf_reg": float(hp["l2_leaf_reg"]),
            "thread_count": int(threads),
            "random_seed": int(seed),
            "eval_metric": "Logloss",
            "verbose": 0,
        }
        if loss_mode == "tail_fp" and alpha > 0.0:
            obj_cb, _ = _make_catboost_tailfp_obj_and_metric(alpha)
            cb_base_kwargs["loss_function"] = obj_cb

        cur_model: CatBoostClassifier | None = None
        best_model: CatBoostClassifier | None = None
        cur_trees = 0
        while cur_trees < max_rounds:
            step = min(int(eval_period), int(max_rounds) - cur_trees)
            next_model = CatBoostClassifier(iterations=int(step), **cb_base_kwargs)
            next_model.fit(ptr, init_model=cur_model, verbose=False)
            if cur_model is not None and cur_model is not best_model:
                del cur_model
            cur_model = next_model
            cur_trees += step
            n_rounds_trained = cur_trees
            pw_margins = cur_model.predict(Xv_pw, prediction_type="RawFormulaVal")
            roc_pw, pw_val_obj = _eval_margins_on_pw(pw_margins)
            improved, should_stop = stopper.record(cur_trees, pw_margins, roc_pw, pw_val_obj)
            if improved:
                if best_model is not None and best_model is not cur_model:
                    del best_model
                best_model = cur_model
            if should_stop:
                break

        fin = stopper.finalize(n_rounds_trained)
        sel_n_trees = int(fin["best_n_trees"])
        chosen_model = best_model if best_model is not None else cur_model
        assert chosen_model is not None
        if int(chosen_model.tree_count_) != sel_n_trees:
            raise RuntimeError(
                f"CatBoost checkpoint tree_count_ mismatch: got {chosen_model.tree_count_} != {sel_n_trees}"
            )
        if cur_model is not None and cur_model is not chosen_model:
            del cur_model
        best_iter = sel_n_trees - 1
        model_obj = chosen_model
        model_ext = "cbm"
        del ptr
    else:
        raise ValueError(f"Unsupported GBDT family: {family}")

    if fin["best_pw_margins"] is None:
        if Xv_pw is not None:
            fin["best_pw_margins"] = _predict_split_margins(family, model_obj, best_iter, Xv_pw, threads=threads)
        else:
            assert dva_pw is not None
            fin["best_pw_margins"] = np.asarray(
                model_obj.predict(dva_pw, iteration_range=(0, best_iter + 1), output_margin=True),
                dtype=np.float64,
            )

    return {
        "best_iter": int(best_iter),
        "best_n_trees": int(sel_n_trees),
        "n_rounds_trained": int(n_rounds_trained),
        "max_rounds": int(max_rounds),
        "cap_hit": bool(fin["cap_hit"]),
        "converged": bool(fin["converged"]),
        "convergence_reason": str(fin["convergence_reason"]),
        "early_stopped": bool(stopper.early_stopped),
        "best_pw_val_obj": float(fin["best_pw_val_obj"]),
        "best_roc_pw": fin["best_roc_pw"],
        "best_pw_margins": np.asarray(fin["best_pw_margins"], dtype=np.float64),
        "pw_curve": stopper.curve,
        "model_obj": model_obj,
        "model_ext": model_ext,
    }


def _predict_split_margins(
    family: str,
    model_obj: Any,
    best_iter: int,
    X_slice: np.ndarray,
    *,
    threads: int = 4,
) -> np.ndarray:
    if family == "xgb":
        return _xgb_predict_chunked(model_obj, X_slice, best_iter, threads=threads)
    if family == "lgb":
        return np.asarray(model_obj.predict(X_slice, raw_score=True, num_iteration=best_iter), dtype=np.float64)
    if family == "catboost":
        return np.asarray(model_obj.predict(X_slice, prediction_type="RawFormulaVal"), dtype=np.float64)
    raise ValueError(f"Unsupported GBDT family: {family}")


def run_gbdt_fold(
    arm_spec: dict[str, Any],
    *,
    npz_path: Path,
    out_root: Path,
    test_fold: int,
    threads: int = 4,
    hpo_trials: int | None = None,
    max_rounds_override: int | None = None,
    auto_raise_cap: bool = True,
    allow_cap_hit: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train one GBDT arm on one held-out test fold with Pass_win early stopping & strict HPO."""
    t0 = time.monotonic()
    family = str(arm_spec["family"])
    target_mode = str(arm_spec["target_mode"])
    loss_mode = str(arm_spec["loss_mode"])
    decor_mode = str(arm_spec.get("decor_mode", "none"))
    lambda_decor = float(arm_spec.get("lambda_decor", 0.0))
    if decor_mode != "none" or lambda_decor != 0.0:
        raise ValueError(
            f"{arm_spec['arm']}: GBDT arms do not support mass decorrelation "
            f"(got decor_mode={decor_mode!r}, lambda_decor={lambda_decor})"
        )

    hpo_cfg = arm_spec["hpo"]
    gbdt_recipe = validate_gbdt_hpo_config(hpo_cfg, family=family, arm_name=arm_spec["arm"])
    trials = list(hpo_cfg["trials"])
    if hpo_trials is not None:
        trials = trials[: max(1, int(hpo_trials))]

    base_max_rounds = int(max_rounds_override if max_rounds_override is not None else gbdt_recipe["max_rounds"])
    eval_period = int(gbdt_recipe["eval_period"])
    warmup_rounds = int(gbdt_recipe["warmup_rounds"])
    patience_rounds = int(gbdt_recipe["patience_rounds"])
    early_stop_rel_delta = float(gbdt_recipe["early_stop_rel_delta"])
    boot_reps = int(gbdt_recipe["bootstrap_reps"])
    boot_seed_base = int(gbdt_recipe["bootstrap_seed_base"])

    neg_mode = str(arm_spec.get("neg_weight_mode", "drop"))
    gen0_dw = float(arm_spec.get("gen0lep_downweight", 1.0))
    base_seed = int(arm_spec.get("base_seed", 20261213))
    mass_axis = str(arm_spec.get("mass_axis", "msd"))

    out_dir = allocate_fold_output_dir(out_root, arm_spec["arm"], test_fold)
    mdl_dir = out_dir / "models"
    mdl_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Load only 1D metadata (do NOT keep full X_tab resident across DMatrix/training)
    with np.load(npz_path, allow_pickle=False) as d:
        feature_names = d["feature_names"]
        fit_msd = d["fit_msd"]
        fit_mreg = d["fit_mreg"]
        fit_vsc = d["fit_vsc"]
        ch_id = d["ch_id"]
        fold = d["fold"]
        w = d["w"]
        is_mc = d["is_mc"]
        is_sig = d["is_sig"]
        proc_id = d["proc_id"]
        gen_mult = d["gen_mult_bucket"]

    assert_arrays_blinded(is_mc, fit_vsc, fit_msd, fit_mreg, context=f"gbdt:{arm_spec['arm']}:fold{test_fold}")

    fit_m = fit_msd if mass_axis == "msd" else fit_mreg
    y_tgt, _ = build_target_labels(proc_id, is_sig, gen_mult, mode=target_mode)
    n_tab_features = int(len(feature_names))

    subsets = get_subset_specs(arm_spec["split"], ch_id)
    te_idx_parts: list[np.ndarray] = []
    te_logit_parts: list[np.ndarray] = []
    te_score_parts: list[np.ndarray] = []
    te_probs_parts: list[np.ndarray] = []
    va_idx_parts: list[np.ndarray] = []
    va_logit_parts: list[np.ndarray] = []
    va_score_parts: list[np.ndarray] = []
    subset_summaries: dict[str, Any] = {}
    all_converged = True
    failed_nonconv_subsets: list[str] = []

    for sub_i, (sub_name, sub_mask) in enumerate(subsets):
        fm = get_fold_masks(sub_mask, fold, is_mc, test_fold, n_folds=int(arm_spec["n_folds"]))
        tr_idx = np.flatnonzero(fm["tr_mask"])
        va_idx = np.flatnonzero(fm["va_mask"])
        te_idx = np.flatnonzero(fm["te_mask"])

        y_tr, w_tr = y_tgt[tr_idx], w[tr_idx]
        y_va, w_va = y_tgt[va_idx], w[va_idx]

        wn_tr, tr_w_stats = normalize_training_weights(
            y_tr,
            w_tr,
            target_mode=target_mode,
            gen_mult=gen_mult[tr_idx],
            gen0lep_downweight=gen0_dw,
            neg_weight_mode=neg_mode,
        )
        wn_va, va_w_stats = normalize_training_weights(
            y_va,
            w_va,
            target_mode=target_mode,
            gen_mult=gen_mult[va_idx],
            gen0lep_downweight=gen0_dw,
            neg_weight_mode=neg_mode,
        )

        tr_pos = wn_tr > 0.0
        va_pos = wn_va > 0.0
        yt, wt = y_tr[tr_pos], wn_tr[tr_pos]

        pw_va_m, fn_va_m = _pass_win_and_fail_near_masks(wn_va, fit_vsc[va_idx], fit_m[va_idx])
        if not np.any(pw_va_m):
            raise ValueError(f"{arm_spec['arm']} f{test_fold} {sub_name}: empty Pass_win validation slice")
        va_pw_global = va_idx[pw_va_m]
        is_sig_pw = is_sig[va_pw_global]
        n_pw_sig = int(np.sum(is_sig_pw == 1))
        n_pw_bkg = int(np.sum(is_sig_pw == 0))
        if n_pw_sig == 0 or n_pw_bkg == 0:
            raise ValueError(
                f"{arm_spec['arm']} f{test_fold} {sub_name}: Pass_win validation lacks class support "
                f"(n_sig={n_pw_sig}, n_bkg={n_pw_bkg})"
            )
        yv_pw = y_va[pw_va_m]
        w_phys_pw = np.asarray(w[va_pw_global], dtype=np.float64)
        wn_pw, _ = normalize_training_weights(
            yv_pw,
            w_phys_pw,
            target_mode=target_mode,
            gen_mult=gen_mult[va_pw_global],
            gen0lep_downweight=gen0_dw,
            neg_weight_mode=neg_mode,
        )

        # Slice ONLY positive-weight training rows & Pass_win validation rows; release full X_tab immediately
        with np.load(npz_path, allow_pickle=False) as d:
            X = d["X_tab"]
            if X.ndim != 2 or n_tab_features != X.shape[1]:
                raise ValueError(f"X_tab shape {X.shape} inconsistent with feature_names {feature_names.shape}")
            Xt = X[tr_idx[tr_pos]]
            Xv_pw = X[va_pw_global]
            del X
        gc.collect()

        dtr: xgb.DMatrix | None = None
        dva_pw: xgb.DMatrix | None = None
        if family == "xgb":
            dtr = xgb.DMatrix(Xt, label=yt, weight=wt, nthread=threads)
            del Xt
            gc.collect()
            dva_pw = xgb.DMatrix(Xv_pw, nthread=threads)
            del Xv_pw
            gc.collect()
            Xt_arg: np.ndarray | None = None
            Xv_pw_arg: np.ndarray | None = None
        else:
            Xt_arg = Xt
            Xv_pw_arg = Xv_pw

        prior_info = compute_prior_log_offsets(
            y_tr, w_tr, wn_tr, target_mode=target_mode, loss_mode=loss_mode
        )
        prior_offsets = prior_info["offsets"]

        trial_records: list[dict[str, Any]] = []
        best_conv_key: tuple[float, float, float, float, float] | None = None
        best_conv_bundle: dict[str, Any] | None = None
        best_any_key: tuple[float, float, float, float, float] | None = None
        best_any_bundle: dict[str, Any] | None = None
        boot_seed_sub = boot_seed_base + int(sub_i)

        for t_i, hp in enumerate(trials):
            t_tr0 = time.monotonic()
            t_seed = base_seed + int(test_fold) * 1009 + sub_i * 97 + t_i * 13
            cur_cap = base_max_rounds
            res = _fit_single_gbdt_trial(
                family,
                loss_mode,
                target_mode,
                hp,
                Xt=Xt_arg,
                yt=yt,
                wt=wt,
                Xv_pw=Xv_pw_arg,
                yv_pw=yv_pw,
                wn_pw=wn_pw,
                is_sig_pw=is_sig_pw,
                w_phys_pw=w_phys_pw,
                prior_offsets=prior_offsets,
                dtr=dtr,
                dva_pw=dva_pw,
                threads=threads,
                max_rounds=cur_cap,
                eval_period=eval_period,
                warmup_rounds=warmup_rounds,
                patience_rounds=patience_rounds,
                early_stop_rel_delta=early_stop_rel_delta,
                seed=t_seed,
            )
            if res["cap_hit"] and auto_raise_cap:
                del res["model_obj"]
                gc.collect()
                cur_cap = base_max_rounds * 2
                res = _fit_single_gbdt_trial(
                    family,
                    loss_mode,
                    target_mode,
                    hp,
                    Xt=Xt_arg,
                    yt=yt,
                    wt=wt,
                    Xv_pw=Xv_pw_arg,
                    yv_pw=yv_pw,
                    wn_pw=wn_pw,
                    is_sig_pw=is_sig_pw,
                    w_phys_pw=w_phys_pw,
                    prior_offsets=prior_offsets,
                    dtr=dtr,
                    dva_pw=dva_pw,
                    threads=threads,
                    max_rounds=cur_cap,
                    eval_period=eval_period,
                    warmup_rounds=warmup_rounds,
                    patience_rounds=patience_rounds,
                    early_stop_rel_delta=early_stop_rel_delta,
                    seed=t_seed,
                )

            roc_pw = res["best_roc_pw"]
            pw_logit, _, _ = logits_to_signal_logit_and_score(
                res["best_pw_margins"],
                target_mode,
                prior_log_offsets=prior_offsets,
            )
            key = gbdt_trial_selection_key(
                converged=res["converged"],
                roc_pw=roc_pw,
                pw_val_obj=res["best_pw_val_obj"],
            )
            pw_boot_sd = compute_pass_win_bootstrap_sd(
                is_sig_pw,
                pw_logit,
                w_phys_pw,
                n_rep=boot_reps,
                seed=boot_seed_sub,
            )
            rec = {
                "trial": t_i,
                "hyperparams": hp,
                "best_iter": res["best_iter"],
                "best_n_trees": res["best_n_trees"],
                "n_rounds_trained": res["n_rounds_trained"],
                "max_rounds": res["max_rounds"],
                "cap_hit": res["cap_hit"],
                "converged": res["converged"],
                "convergence_reason": res["convergence_reason"],
                "early_stopped": res["early_stopped"],
                "best_pw_val_obj": round(res["best_pw_val_obj"], 6) if math.isfinite(res["best_pw_val_obj"]) else None,
                "val_selection": roc_pw,
                "val_selection_pass_win": roc_pw,
                "pw_boot_sd": pw_boot_sd,
                "key": list(key),
            }
            trial_records.append(rec)
            dt_tr = time.monotonic() - t_tr0
            e3_s = f"{roc_pw['eff_1e3']:.5f}" if roc_pw.get("evaluable") else "nan"
            e4_s = f"{roc_pw['eff_1e4']:.5f}" if roc_pw.get("evaluable") else "nan"
            auc_s = f"{roc_pw['auc']:.5f}" if roc_pw.get("evaluable") else "nan"
            obj_s = f"{res['best_pw_val_obj']:.5f}" if math.isfinite(res["best_pw_val_obj"]) else "nan"
            print(
                f"[GBDT] {arm_spec['arm']} f{test_fold} {sub_name} t={threads} tr={t_i + 1}/{len(trials)} "
                f"rounds={res['n_rounds_trained']} best_nt={res['best_n_trees']} best_iter={res['best_iter']} "
                f"cap={res['max_rounds']} eval_period={eval_period} "
                f"dt={dt_tr:.1f}s ({dt_tr / max(res['n_rounds_trained'], 1):.3f}s/rnd) "
                f"pw_e3={e3_s} pw_e4={e4_s} pw_auc={auc_s} pw_obj={obj_s} "
                f"conv={res['converged']} reason={res['convergence_reason']}",
                flush=True,
            )

            kept_as_winner = False
            if res["converged"] and (best_conv_key is None or key > best_conv_key):
                if best_conv_bundle is not None and best_conv_bundle is not best_any_bundle:
                    del best_conv_bundle["model_obj"]
                best_conv_key = key
                best_conv_bundle = {
                    "model_obj": res["model_obj"],
                    "model_ext": res["model_ext"],
                    "rec": rec,
                    "prior_info": prior_info,
                    "pw_curve": res["pw_curve"],
                }
                kept_as_winner = True
            if best_any_key is None or key > best_any_key:
                if best_any_bundle is not None and best_any_bundle is not best_conv_bundle:
                    del best_any_bundle["model_obj"]
                best_any_key = key
                best_any_bundle = {
                    "model_obj": res["model_obj"],
                    "model_ext": res["model_ext"],
                    "rec": rec,
                    "prior_info": prior_info,
                    "pw_curve": res["pw_curve"],
                }
                kept_as_winner = True
            if not kept_as_winner:
                del res["model_obj"]
            gc.collect()

        # Free training data/DMatrix BEFORE loading validation/test slices for prediction
        del dtr, dva_pw, Xt_arg, Xv_pw_arg
        gc.collect()

        if best_conv_bundle is not None:
            best_bundle = best_conv_bundle
            sub_converged = True
        else:
            all_converged = False
            sub_converged = False
            failed_nonconv_subsets.append(sub_name)
            best_bundle = best_any_bundle

        assert best_bundle is not None
        win_rec = best_bundle["rec"]
        win_model = best_bundle["model_obj"]
        win_ext = best_bundle["model_ext"]
        win_prior = best_bundle["prior_info"]
        win_pw_curve = best_bundle["pw_curve"]

        if not sub_converged and not allow_cap_hit:
            del win_model
            if best_any_bundle is not None and best_any_bundle is not best_bundle and "model_obj" in best_any_bundle:
                del best_any_bundle["model_obj"]
            gc.collect()
            subset_summaries[sub_name] = {
                "n_tr": int(len(tr_idx)),
                "n_va": int(len(va_idx)),
                "n_va_pass_win": int(np.sum(pw_va_m)),
                "n_va_fail_near": int(np.sum(fn_va_m)),
                "n_te": int(len(te_idx)),
                "tr_weight_stats": tr_w_stats,
                "va_weight_stats": va_w_stats,
                "prior_correction": win_prior["summary"],
                "chosen_trial": None,
                "converged": False,
                "convergence_reason": win_rec["convergence_reason"],
                "hpo_trials": trial_records,
            }
            continue

        # Predict full va_idx and te_idx strictly for the winning model
        with np.load(npz_path, allow_pickle=False) as d:
            X = d["X_tab"]
            X_va_full = X[va_idx]
            X_te_full = X[te_idx]
            del X
        gc.collect()

        va_margins = _predict_split_margins(family, win_model, int(win_rec["best_iter"]), X_va_full, threads=threads)
        del X_va_full
        gc.collect()
        te_margins = _predict_split_margins(family, win_model, int(win_rec["best_iter"]), X_te_full, threads=threads)
        del X_te_full
        gc.collect()

        va_logit, va_score, _ = logits_to_signal_logit_and_score(
            va_margins, target_mode, prior_log_offsets=win_prior["offsets"]
        )
        te_logit, te_score, te_probs = logits_to_signal_logit_and_score(
            te_margins, target_mode, prior_log_offsets=win_prior["offsets"]
        )

        # Diagnostic ROC metrics on Fail_near and full va_pos (not used for stopping or selection)
        roc_fn = (
            roc_auc_and_tail(is_sig[va_idx[fn_va_m]], va_logit[fn_va_m], w[va_idx[fn_va_m]])
            if np.any(fn_va_m)
            else {"evaluable": False}
        )
        roc_full_diag = (
            roc_auc_and_tail(is_sig[va_idx[va_pos]], va_logit[va_pos], w[va_idx[va_pos]])
            if np.any(va_pos)
            else {"evaluable": False}
        )

        mdl_path = mdl_dir / f"{sub_name}.{win_ext}"
        if family == "xgb":
            win_model.save_model(str(mdl_path))
        elif family == "lgb":
            win_model.save_model(str(mdl_path), num_iteration=int(win_rec["best_iter"]))
        else:
            win_model.save_model(str(mdl_path))
        del win_model
        gc.collect()

        te_idx_parts.append(te_idx)
        te_logit_parts.append(te_logit)
        te_score_parts.append(te_score)
        te_probs_parts.append(te_probs)
        va_idx_parts.append(va_idx)
        va_logit_parts.append(va_logit)
        va_score_parts.append(va_score)

        subset_summaries[sub_name] = {
            "n_tr": int(len(tr_idx)),
            "n_va": int(len(va_idx)),
            "n_va_pass_win": int(np.sum(pw_va_m)),
            "n_va_fail_near": int(np.sum(fn_va_m)),
            "n_te": int(len(te_idx)),
            "tr_weight_stats": tr_w_stats,
            "va_weight_stats": va_w_stats,
            "prior_correction": win_prior["summary"],
            "chosen_trial": win_rec["trial"],
            "chosen_hyperparams": win_rec["hyperparams"],
            "best_iter": win_rec["best_iter"],
            "best_n_trees": win_rec["best_n_trees"],
            "n_rounds_trained": win_rec["n_rounds_trained"],
            "max_rounds": win_rec["max_rounds"],
            "converged": sub_converged,
            "convergence_reason": win_rec["convergence_reason"],
            "val_selection": win_rec["val_selection_pass_win"],
            "val_selection_pass_win": win_rec["val_selection_pass_win"],
            "val_selection_fail_near": roc_fn,
            "val_selection_full_diag": roc_full_diag,
            "pw_boot_sd": win_rec["pw_boot_sd"],
            "selected_trial_pw_curve": win_pw_curve,
            "model_path": str(mdl_path),
            "hpo_trials": trial_records,
        }

    summary = {
        "arm": arm_spec["arm"],
        "family": family,
        "split": arm_spec["split"],
        "target_mode": target_mode,
        "loss_mode": loss_mode,
        "mass_axis": mass_axis,
        "n_tabular_features": n_tab_features,
        "test_fold": int(test_fold),
        "va_fold": (int(test_fold) + 1) % int(arm_spec["n_folds"]),
        "threads": int(threads),
        "attempt_dir": out_dir.name,
        "smoke": bool(smoke),
        "converged": bool(all_converged),
        "failed_nonconverged_subsets": failed_nonconv_subsets,
        "region_definitions": {
            "pass_win": {
                "fit_vsc_min": PASS_WIN_VSC_MIN,
                "fit_mass_min_gev": PASS_WIN_MASS_MIN_GEV,
                "fit_mass_max_gev": PASS_WIN_MASS_MAX_GEV,
            },
            "fail_near": {
                "fit_vsc_min": FAIL_NEAR_VSC_MIN,
                "fit_vsc_max_excl": FAIL_NEAR_VSC_MAX,
                "fit_mass_min_gev": FAIL_NEAR_MASS_MIN_GEV,
                "fit_mass_max_gev": FAIL_NEAR_MASS_MAX_GEV,
            },
        },
        "stopping_rule": {
            "stop_metric": gbdt_recipe["stop_metric"],
            "eval_period": eval_period,
            "warmup_rounds": warmup_rounds,
            "patience_rounds": patience_rounds,
            "early_stop_rel_delta": early_stop_rel_delta,
            "max_rounds": base_max_rounds,
            "auto_raise_cap": bool(auto_raise_cap),
            "trial_ranking": "strict_lexicographic_no_tie_band",
            "bootstrap_reps": boot_reps,
            "bootstrap_seed_base": boot_seed_base,
        },
        "elapsed_s": round(time.monotonic() - t0, 3),
        "peak_rss_mb": get_peak_rss_mb(),
        "subsets": subset_summaries,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if failed_nonconv_subsets and not allow_cap_hit:
        raise RuntimeError(
            f"All HPO trials failed to converge for {arm_spec['arm']} fold={test_fold} "
            f"subsets={failed_nonconv_subsets} (see {out_dir / 'summary.json'})"
        )

    te_idx_all = np.concatenate(te_idx_parts)
    order_te = np.argsort(te_idx_all)
    va_idx_all = np.concatenate(va_idx_parts)
    order_va = np.argsort(va_idx_all)

    np.savez(
        out_dir / "preds.npz",
        te_idx=te_idx_all[order_te],
        te_logit=np.concatenate(te_logit_parts)[order_te],
        te_score=np.concatenate(te_score_parts)[order_te],
        te_probs=np.concatenate(te_probs_parts, axis=0)[order_te],
        va_idx=va_idx_all[order_va],
        va_logit=np.concatenate(va_logit_parts)[order_va],
        va_score=np.concatenate(va_score_parts)[order_va],
    )
    return summary
