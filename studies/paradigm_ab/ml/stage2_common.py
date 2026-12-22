"""Shared pure-NumPy/PyYAML utilities for the config-driven Stage-2 OFAT framework."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re
import resource
from typing import Any

import numpy as np
import yaml

from features_v26 import CHANNELS_UNI
from metrics_and_sr_v26 import roc_auc_and_tail

TARGET_CLASS_MAP: dict[str, dict[str, Any]] = {
    "binary": {"n_classes": 1, "sig_cols": (1,), "bkg_cols": (0,)},
    "cls6": {"n_classes": 6, "sig_cols": (0, 1), "bkg_cols": (2, 3, 4, 5)},
    "cls8": {"n_classes": 8, "sig_cols": (0, 1, 2, 3), "bkg_cols": (4, 5, 6, 7)},
}


def load_stage2_config(path: Path) -> dict[str, Any]:
    """Load and validate stage2_arms.yaml."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "arms" not in raw or "hpo_spaces" not in raw:
        raise ValueError(f"Invalid Stage-2 config structure in {path}")
    supp = raw.get("supplementary_arms")
    if supp is not None:
        if not isinstance(supp, dict):
            raise ValueError(f"supplementary_arms must be a mapping in {path}")
        overlap = set(raw["arms"]) & set(supp)
        if overlap:
            raise ValueError(f"Arm name collision between arms and supplementary_arms in {path}: {sorted(overlap)}")
    return raw


def get_n_srs_per_category(cfg: dict[str, Any]) -> int:
    """Read and validate required defaults.n_srs_per_category from Stage-2 config."""
    defaults = cfg.get("defaults")
    if not isinstance(defaults, dict) or "n_srs_per_category" not in defaults or defaults["n_srs_per_category"] is None:
        raise KeyError("Missing required defaults.n_srs_per_category in Stage-2 config")
    val = defaults["n_srs_per_category"]
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"defaults.n_srs_per_category must be an integer >= 1, got {val!r}")
    return int(val)


def _req_int(mapping: dict[str, Any], key: str, *, min_val: int, prefix: str, kind: str = "neural") -> int:
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"{prefix}missing required {kind} HPO key '{key}'")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{prefix}{key} must be an integer >= {min_val}, got {val!r}")
    return int(val)


def _req_float(
    mapping: dict[str, Any],
    key: str,
    *,
    min_val: float | None = None,
    min_strict: bool = False,
    max_val: float | None = None,
    max_strict: bool = False,
    prefix: str,
    kind: str = "neural",
) -> float:
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"{prefix}missing required {kind} HPO key '{key}'")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{prefix}{key} must be a real number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{prefix}{key} must be finite, got {val!r}")
    if min_val is not None:
        if (min_strict and fval <= min_val) or ((not min_strict) and fval < min_val):
            op = ">" if min_strict else ">="
            raise ValueError(f"{prefix}{key} must be {op} {min_val}, got {val!r}")
    if max_val is not None:
        if (max_strict and fval >= max_val) or ((not max_strict) and fval > max_val):
            op = "<" if max_strict else "<="
            raise ValueError(f"{prefix}{key} must be {op} {max_val}, got {val!r}")
    return fval


def _req_exact_str(mapping: dict[str, Any], key: str, expected: str, *, prefix: str, kind: str = "neural") -> str:
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"{prefix}missing required {kind} HPO key '{key}'")
    val = mapping[key]
    if not isinstance(val, str) or val != expected:
        raise ValueError(f"{prefix}{key} must be {expected!r}, got {val!r}")
    return val


def validate_neural_hpo_config(hpo_cfg: dict[str, Any], *, arm_name: str = "") -> dict[str, Any]:
    """Validate required neural HPO recipe keys (no silent defaults) and return normalized recipe dict."""
    if not isinstance(hpo_cfg, dict):
        raise ValueError(f"{arm_name + ': ' if arm_name else ''}hpo config must be a mapping")
    prefix = f"{arm_name}: " if arm_name else ""
    for forbidden in ("lr_plateau_factor", "lr_plateau_patience", "decor_guard_floor", "auto_extend_epochs"):
        if forbidden in hpo_cfg:
            raise ValueError(f"{prefix}forbidden legacy neural HPO key '{forbidden}' is not allowed")

    max_epochs = _req_int(hpo_cfg, "max_epochs", min_val=1, prefix=prefix)
    warmup_epochs = _req_int(hpo_cfg, "warmup_epochs", min_val=1, prefix=prefix)
    cosine_epochs = _req_int(hpo_cfg, "cosine_epochs", min_val=1, prefix=prefix)
    lr_floor_tail_epochs = _req_int(hpo_cfg, "lr_floor_tail_epochs", min_val=3, prefix=prefix)
    if (warmup_epochs + cosine_epochs + lr_floor_tail_epochs) != max_epochs:
        raise ValueError(
            f"{prefix}warmup_epochs ({warmup_epochs}) + cosine_epochs ({cosine_epochs}) "
            f"+ lr_floor_tail_epochs ({lr_floor_tail_epochs}) must equal max_epochs ({max_epochs})"
        )
    decor_ref_epochs = _req_int(hpo_cfg, "decor_ref_epochs", min_val=1, prefix=prefix)
    min_ckpt_epoch = _req_int(hpo_cfg, "min_ckpt_epoch", min_val=warmup_epochs + decor_ref_epochs, prefix=prefix)
    min_early_stop_epoch = _req_int(hpo_cfg, "min_early_stop_epoch", min_val=min_ckpt_epoch, prefix=prefix)

    recipe: dict[str, Any] = {
        "max_epochs": max_epochs,
        "patience": _req_int(hpo_cfg, "patience", min_val=1, prefix=prefix),
        "early_stop_rel_delta": _req_float(hpo_cfg, "early_stop_rel_delta", min_val=0.0, prefix=prefix),
        "batch_size": _req_int(hpo_cfg, "batch_size", min_val=2, prefix=prefix),
        "hpo_train_fraction": _req_float(
            hpo_cfg, "hpo_train_fraction", min_val=0.0, min_strict=True, max_val=1.0, prefix=prefix
        ),
        "tail_alpha_ref": _req_float(hpo_cfg, "tail_alpha_ref", min_val=0.0, prefix=prefix),
        "lr_schedule": _req_exact_str(hpo_cfg, "lr_schedule", "warmup_cosine", prefix=prefix),
        "warmup_epochs": warmup_epochs,
        "cosine_epochs": cosine_epochs,
        "lr_floor_ratio": _req_float(
            hpo_cfg, "lr_floor_ratio", min_val=0.0, min_strict=True, max_val=1.0, max_strict=True, prefix=prefix
        ),
        "lr_floor_tail_epochs": lr_floor_tail_epochs,
        "dropout": _req_float(hpo_cfg, "dropout", min_val=0.0, max_val=1.0, max_strict=True, prefix=prefix),
        "sampler": _req_exact_str(hpo_cfg, "sampler", "weighted_replace", prefix=prefix),
        "weight_transform": _req_exact_str(hpo_cfg, "weight_transform", "raw", prefix=prefix),
        "stop_metric": _req_exact_str(hpo_cfg, "stop_metric", "ema05_pw_eff_1e3_guarded", prefix=prefix),
        "ema_alpha": _req_float(
            hpo_cfg, "ema_alpha", min_val=0.0, min_strict=True, max_val=1.0, prefix=prefix
        ),
        "min_ckpt_epoch": min_ckpt_epoch,
        "min_early_stop_epoch": min_early_stop_epoch,
        "decor_guard_factor": _req_float(hpo_cfg, "decor_guard_factor", min_val=1.0, prefix=prefix),
        "decor_guard_nsigma": _req_float(hpo_cfg, "decor_guard_nsigma", min_val=0.0, prefix=prefix),
        "decor_ref_epochs": decor_ref_epochs,
        "decor_guard_boot_n": _req_int(hpo_cfg, "decor_guard_boot_n", min_val=20, prefix=prefix),
    }
    if "freq_scale" in hpo_cfg:
        recipe["freq_scale"] = _req_float(hpo_cfg, "freq_scale", min_val=0.0, min_strict=True, prefix=prefix)

    if "trials" not in hpo_cfg or not isinstance(hpo_cfg["trials"], list) or not hpo_cfg["trials"]:
        raise KeyError(f"{prefix}missing non-empty 'trials' list in neural HPO config")
    trial_groups: list[tuple[str, Any]] = [("trials", hpo_cfg["trials"])]
    if "trials_by_split" in hpo_cfg and hpo_cfg["trials_by_split"] is not None:
        if not isinstance(hpo_cfg["trials_by_split"], dict):
            raise ValueError(f"{prefix}trials_by_split must be a mapping")
        for sp_name, sp_trials in hpo_cfg["trials_by_split"].items():
            trial_groups.append((f"trials_by_split.{sp_name}", sp_trials))

    for gname, tlist in trial_groups:
        if not isinstance(tlist, list) or not tlist:
            raise ValueError(f"{prefix}{gname} must be a non-empty list")
        for t_idx, tr in enumerate(tlist):
            if not isinstance(tr, dict):
                raise ValueError(f"{prefix}{gname}[{t_idx}] must be a mapping")
            t_prefix = f"{prefix}{gname}[{t_idx}]: "
            _req_float(tr, "lr", min_val=0.0, min_strict=True, prefix=t_prefix)
            _req_float(tr, "weight_decay", min_val=0.0, prefix=t_prefix)
            _req_float(tr, "tail_alpha", min_val=0.0, prefix=t_prefix)
    return recipe


def validate_gbdt_hpo_config(hpo_cfg: dict[str, Any], *, family: str, arm_name: str = "") -> dict[str, Any]:
    """Validate required GBDT Pass_win stopping/selection HPO keys (no silent defaults)."""
    if not isinstance(hpo_cfg, dict):
        raise ValueError(f"{arm_name + ': ' if arm_name else ''}hpo config must be a mapping")
    prefix = f"{arm_name}: " if arm_name else ""
    for forbidden in ("early_stopping_rounds", "tie_band_sd"):
        if forbidden in hpo_cfg:
            raise ValueError(f"{prefix}forbidden legacy GBDT HPO key '{forbidden}' is not allowed")

    recipe = {
        "max_rounds": _req_int(hpo_cfg, "max_rounds", min_val=1, prefix=prefix, kind="GBDT"),
        "eval_period": _req_int(hpo_cfg, "eval_period", min_val=1, prefix=prefix, kind="GBDT"),
        "warmup_rounds": _req_int(hpo_cfg, "warmup_rounds", min_val=0, prefix=prefix, kind="GBDT"),
        "patience_rounds": _req_int(hpo_cfg, "patience_rounds", min_val=1, prefix=prefix, kind="GBDT"),
        "early_stop_rel_delta": _req_float(
            hpo_cfg, "early_stop_rel_delta", min_val=0.0, prefix=prefix, kind="GBDT"
        ),
        "stop_metric": _req_exact_str(hpo_cfg, "stop_metric", "pw_eff_1e3", prefix=prefix, kind="GBDT"),
        "bootstrap_reps": _req_int(hpo_cfg, "bootstrap_reps", min_val=2, prefix=prefix, kind="GBDT"),
        "bootstrap_seed_base": _req_int(hpo_cfg, "bootstrap_seed_base", min_val=0, prefix=prefix, kind="GBDT"),
    }

    if "trials" not in hpo_cfg or not isinstance(hpo_cfg["trials"], list) or not hpo_cfg["trials"]:
        raise KeyError(f"{prefix}missing non-empty 'trials' list in GBDT HPO config")
    req_depth_key = {"xgb": "max_depth", "lgb": "num_leaves", "catboost": "depth"}.get(family)
    if req_depth_key is None:
        raise ValueError(f"{prefix}unsupported GBDT family {family!r}")
    for t_idx, tr in enumerate(hpo_cfg["trials"]):
        if not isinstance(tr, dict):
            raise ValueError(f"{prefix}trials[{t_idx}] must be a mapping")
        t_prefix = f"{prefix}trials[{t_idx}]: "
        _req_int(tr, req_depth_key, min_val=1, prefix=t_prefix, kind="GBDT")
        _req_float(tr, "learning_rate", min_val=0.0, min_strict=True, prefix=t_prefix, kind="GBDT")
        _req_float(tr, "tail_alpha", min_val=0.0, prefix=t_prefix, kind="GBDT")
    return recipe


def get_arm_spec(cfg: dict[str, Any], arm_name: str) -> dict[str, Any]:
    """Merge defaults, arm entry (from arms or supplementary_arms), and hpo_spaces[family] into a resolved arm spec."""
    arms = cfg["arms"]
    supp = cfg.get("supplementary_arms") or {}
    if not isinstance(supp, dict):
        raise ValueError("supplementary_arms must be a mapping")
    overlap = set(arms) & set(supp)
    if overlap:
        raise ValueError(f"Arm name collision between arms and supplementary_arms: {sorted(overlap)}")
    if arm_name in arms:
        arm_entry = arms[arm_name]
        is_supp = False
    elif arm_name in supp:
        arm_entry = supp[arm_name]
        is_supp = True
    else:
        raise KeyError(
            f"Unknown Stage-2 arm '{arm_name}'. Available: {sorted(list(arms) + list(supp))}"
        )
    spec = deepcopy(cfg.get("defaults", {}))
    spec.update(deepcopy(arm_entry))
    spec["arm"] = arm_name
    spec["is_supplementary"] = is_supp
    fam = spec["family"]
    if fam in ("plr", "epart") and "mask_fit_cone_pairs" not in spec:
        raise KeyError(f"{arm_name}: missing mask_fit_cone_pairs in resolved arm spec")
    if "mask_fit_cone_pairs" in spec:
        mask_val = spec["mask_fit_cone_pairs"]
        if not isinstance(mask_val, bool):
            raise ValueError(f"{arm_name}: mask_fit_cone_pairs must be bool, got {mask_val!r}")
        if (not mask_val) and fam != "epart":
            raise ValueError(
                f"{arm_name}: mask_fit_cone_pairs=False is allowed only for family='epart', got family={fam!r}"
            )
    if fam != "blend":
        if fam not in cfg["hpo_spaces"]:
            raise KeyError(f"Missing hpo_spaces entry for family '{fam}'")
        spec["hpo"] = deepcopy(cfg["hpo_spaces"][fam])
        if spec.get("loss_mode") == "bce":
            for tr in spec["hpo"].get("trials", []):
                tr["tail_alpha"] = 0.0
            for sp_trials in spec["hpo"].get("trials_by_split", {}).values():
                for tr in sp_trials:
                    tr["tail_alpha"] = 0.0
        if fam in ("plr", "epart"):
            validate_neural_hpo_config(spec["hpo"], arm_name=arm_name)
            if fam == "plr":
                _req_float(spec["hpo"], "freq_scale", min_val=0.0, min_strict=True, prefix=f"{arm_name}: ")
        elif fam in ("xgb", "lgb", "catboost"):
            dmode = str(spec.get("decor_mode", "none"))
            lam = float(spec.get("lambda_decor", 0.0))
            if dmode != "none" or lam != 0.0:
                raise ValueError(
                    f"{arm_name}: GBDT arms do not support mass decorrelation "
                    f"(got decor_mode={dmode!r}, lambda_decor={lam})"
                )
            validate_gbdt_hpo_config(spec["hpo"], family=fam, arm_name=arm_name)
    return spec


def assert_arrays_blinded(
    is_mc: np.ndarray,
    fit_vsc: np.ndarray,
    fit_msd: np.ndarray,
    fit_mreg: np.ndarray,
    *,
    context: str = "",
) -> None:
    """Fail-closed NumPy Data blinding check matching features_v26.assert_data_blinded."""
    is_data = np.asarray(is_mc) == 0
    if not np.any(is_data):
        return
    vsc = np.asarray(fit_vsc)[is_data]
    msd = np.asarray(fit_msd)[is_data]
    mreg = np.asarray(fit_mreg)[is_data]
    bad_vsc = ~np.isfinite(vsc)
    in_pass = np.isfinite(vsc) & (vsc >= 0.10)
    hit_mass = in_pass & (
        (~np.isfinite(msd))
        | ((msd >= 50.0) & (msd <= 150.0))
        | (~np.isfinite(mreg))
        | ((mreg >= 50.0) & (mreg <= 150.0))
    )
    n_bad_vsc = int(np.sum(bad_vsc))
    n_hit_mass = int(np.sum(hit_mass))
    if n_bad_vsc > 0 or n_hit_mass > 0:
        raise AssertionError(
            f"STRICT BLINDING VIOLATION ({context}): {n_hit_mass} Data Pass rows in [50, 150] GeV or non-finite mass, "
            f"{n_bad_vsc} Data rows with non-finite fit_vsc!"
        )


def get_subset_specs(split_mode: str, ch_id: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Return ordered (subset_name, boolean_mask) pairs partitioning ch_id in 0..4."""
    ch = np.asarray(ch_id)
    in_pool = (ch >= 0) & (ch <= 4)
    if split_mode == "per_ch":
        return [(cname, in_pool & (ch == cid)) for cid, cname in CHANNELS_UNI.items()]
    if split_mode == "2ch":
        return [
            ("all_had_union", in_pool & (ch != 1)),
            ("had_met", in_pool & (ch == 1)),
        ]
    if split_mode == "1ch":
        return [("union", in_pool)]
    raise ValueError(f"Unsupported split_mode: {split_mode}")


def get_fold_masks(
    subset_mask: np.ndarray,
    fold: np.ndarray,
    is_mc: np.ndarray,
    test_fold: int,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Build strictly disjoint train/val/test masks for a single test_fold."""
    if not (0 <= int(test_fold) < int(n_folds)):
        raise ValueError(f"test_fold must be in 0..{n_folds - 1}, got {test_fold}")
    fold_arr = np.asarray(fold)
    if np.any((fold_arr < 0) | (fold_arr >= n_folds)):
        raise ValueError(f"Invalid fold values outside 0..{n_folds - 1}")
    sub = np.asarray(subset_mask, dtype=bool)
    mc = np.asarray(is_mc) == 1
    va_fold = (int(test_fold) + 1) % int(n_folds)
    tr_mask = sub & mc & (fold_arr != test_fold) & (fold_arr != va_fold)
    va_mask = sub & mc & (fold_arr == va_fold)
    te_mask = sub & (fold_arr == test_fold)
    return {
        "test_fold": int(test_fold),
        "va_fold": int(va_fold),
        "tr_mask": tr_mask,
        "va_mask": va_mask,
        "te_mask": te_mask,
    }


def normalize_training_weights(
    y: np.ndarray,
    w: np.ndarray,
    *,
    target_mode: str,
    gen_mult: np.ndarray | None = None,
    gen0lep_downweight: float = 1.0,
    neg_weight_mode: str = "drop",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Normalize training weights with explicit negative-weight handling and 50/50 sig-vs-bkg balance.

    Guarantees on positive-weight rows (wn > 0):
      - sum(wn[sig]) == sum(wn[bkg]) == 0.5 * N_eff
      - mean(wn[wn > 0]) == 1.0
      - For multiclass (cls6/cls8), each present signal class receives equal total weight
        and each present background class receives equal total weight.
    """
    if target_mode not in TARGET_CLASS_MAP:
        raise ValueError(f"Unknown target_mode: {target_mode}")
    y_arr = np.asarray(y, dtype=np.int64)
    w_arr = np.asarray(w, dtype=np.float64)
    if len(y_arr) != len(w_arr):
        raise ValueError("y and w must have identical length")
    if np.any(~np.isfinite(w_arr)):
        raise ValueError("Non-finite weights passed to normalize_training_weights")

    n_total = len(w_arr)
    neg_mask = w_arr <= 0.0
    n_neg = int(np.sum(w_arr < 0.0))
    n_nonpos = int(np.sum(neg_mask))
    abs_tot = float(np.sum(np.abs(w_arr)))
    neg_abs_frac = float(np.sum(np.abs(w_arr[w_arr < 0.0])) / abs_tot) if abs_tot > 0.0 else 0.0

    if neg_weight_mode == "drop":
        wn = np.where(w_arr > 0.0, w_arr, 0.0)
    elif neg_weight_mode == "abs":
        wn = np.abs(w_arr)
    else:
        raise ValueError(f"Unsupported neg_weight_mode: {neg_weight_mode}")

    sig_cols = TARGET_CLASS_MAP[target_mode]["sig_cols"]
    bkg_cols = TARGET_CLASS_MAP[target_mode]["bkg_cols"]
    is_sig_row = np.isin(y_arr, sig_cols)

    if gen0lep_downweight < 1.0:
        if gen_mult is None:
            raise ValueError("gen_mult is required when gen0lep_downweight < 1.0")
        gm = np.asarray(gen_mult)
        lep_sig = is_sig_row & (gm >= 2)
        wn[lep_sig] *= float(gen0lep_downweight)

    n_eff = int(np.sum(wn > 0.0))
    if n_eff == 0:
        raise ValueError("Zero positive-weight training events after negative-weight handling")

    present_sig = [c for c in sig_cols if float(np.sum(wn[y_arr == c])) > 0.0]
    present_bkg = [c for c in bkg_cols if float(np.sum(wn[y_arr == c])) > 0.0]
    if not present_sig:
        raise ValueError(f"No positive-weight signal events present for target_mode={target_mode}")
    if not present_bkg:
        raise ValueError(f"No positive-weight background events present for target_mode={target_mode}")

    target_sig_per_cls = (0.5 * float(n_eff)) / float(len(present_sig))
    target_bkg_per_cls = (0.5 * float(n_eff)) / float(len(present_bkg))

    wn_out = np.zeros_like(wn, dtype=np.float64)
    for c in present_sig:
        m = y_arr == c
        sc = float(np.sum(wn[m]))
        wn_out[m] = wn[m] * (target_sig_per_cls / sc)
    for c in present_bkg:
        m = y_arr == c
        sc = float(np.sum(wn[m]))
        wn_out[m] = wn[m] * (target_bkg_per_cls / sc)

    stats = {
        "n_total": n_total,
        "n_neg": n_neg,
        "n_nonpos": n_nonpos,
        "n_eff": n_eff,
        "neg_weight_mode": neg_weight_mode,
        "neg_abs_frac": round(neg_abs_frac, 6),
        "present_sig_classes": present_sig,
        "present_bkg_classes": present_bkg,
        "sum_sig_after": float(np.sum(wn_out[is_sig_row])),
        "sum_bkg_after": float(np.sum(wn_out[~is_sig_row])),
    }
    return wn_out, stats


def _logsumexp_2d(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    if np.any(~np.isfinite(m)):
        raise ValueError("All class logits are non-finite (-inf/NaN) in _logsumexp_2d")
    return (m[:, 0] + np.log(np.sum(np.exp(x - m), axis=1))).astype(np.float64)


def compute_prior_log_offsets(
    y_tr: np.ndarray,
    w_tr_phys: np.ndarray,
    w_tr_train: np.ndarray,
    *,
    target_mode: str,
    loss_mode: str = "tail_fp",
) -> dict[str, Any]:
    """Compute exact Bayes prior log-ratio offsets log(pi_phys,c / pi_train,c) on the training fold.

    Note: Exact for BCE/CE losses; for TailFP-trained models the raw score is not a calibrated
    posterior so this correction is approximate (documented per F-G2a-01).
    """
    if target_mode not in TARGET_CLASS_MAP:
        raise ValueError(f"Unknown target_mode: {target_mode}")
    y = np.asarray(y_tr, dtype=np.int64)
    wp = np.asarray(w_tr_phys, dtype=np.float64)
    wt = np.asarray(w_tr_train, dtype=np.float64)
    if len(y) != len(wp) or len(y) != len(wt):
        raise ValueError("y_tr, w_tr_phys, and w_tr_train must have equal length")

    exact_for_loss = loss_mode in ("bce", "ce")
    note = (
        "Exact Bayes prior correction (BCE/CE)."
        if exact_for_loss
        else "Approximate prior correction (TailFP-trained logits are not calibrated posteriors)."
    )

    if target_mode == "binary":
        ws_p = float(np.sum(wp[y == 1]))
        wb_p = float(np.sum(wp[y == 0]))
        ws_t = float(np.sum(wt[y == 1]))
        wb_t = float(np.sum(wt[y == 0]))
        if ws_p <= 0.0 or wb_p <= 0.0 or ws_t <= 0.0 or wb_t <= 0.0:
            raise ValueError(
                f"Non-positive class weight sum in compute_prior_log_offsets(binary): "
                f"phys=({ws_p}, {wb_p}), train=({ws_t}, {wb_t})"
            )
        tot_p = ws_p + wb_p
        tot_t = ws_t + wb_t
        pi_p = [wb_p / tot_p, ws_p / tot_p]
        pi_t = [wb_t / tot_t, ws_t / tot_t]
        offset = math.log(ws_p / wb_p) - math.log(ws_t / wb_t)
        offsets = np.array([offset], dtype=np.float64)
        summary = {
            "target_mode": target_mode,
            "loss_mode": loss_mode,
            "exact_for_loss": exact_for_loss,
            "calibration_note": note,
            "binary_logit_offset": round(offset, 8),
            "offsets_list": [round(offset, 8)],
            "pi_phys": [round(x, 10) for x in pi_p],
            "pi_train": [round(x, 10) for x in pi_t],
            "w_phys_by_class": [round(wb_p, 6), round(ws_p, 6)],
            "w_train_by_class": [round(wb_t, 6), round(ws_t, 6)],
        }
        return {"offsets": offsets, "summary": summary}

    n_cls = int(TARGET_CLASS_MAP[target_mode]["n_classes"])
    w_phys_c = [float(np.sum(wp[y == c])) for c in range(n_cls)]
    w_tr_c = [float(np.sum(wt[y == c])) for c in range(n_cls)]
    present = [c for c in range(n_cls) if w_tr_c[c] > 0.0]
    if not present:
        raise ValueError(f"No present classes in training fold for target_mode={target_mode}")
    for c in present:
        if w_phys_c[c] <= 0.0:
            raise ValueError(f"Non-positive physical weight sum for present class {c}: {w_phys_c[c]}")
    tot_p = sum(w_phys_c[c] for c in present)
    tot_t = sum(w_tr_c[c] for c in present)

    offsets = np.full(n_cls, -np.inf, dtype=np.float64)
    pi_p: list[float] = []
    pi_t: list[float] = []
    offsets_list: list[float | None] = []
    for c in range(n_cls):
        if c in present:
            pp = w_phys_c[c] / tot_p
            pt = w_tr_c[c] / tot_t
            off = math.log(pp / pt)
            offsets[c] = off
            pi_p.append(round(pp, 10))
            pi_t.append(round(pt, 10))
            offsets_list.append(round(off, 8))
        else:
            pi_p.append(0.0)
            pi_t.append(0.0)
            offsets_list.append(None)

    summary = {
        "target_mode": target_mode,
        "loss_mode": loss_mode,
        "exact_for_loss": exact_for_loss,
        "calibration_note": note,
        "offsets_list": offsets_list,
        "pi_phys": pi_p,
        "pi_train": pi_t,
        "w_phys_by_class": [round(x, 6) for x in w_phys_c],
        "w_train_by_class": [round(x, 6) for x in w_tr_c],
    }
    return {"offsets": offsets, "summary": summary}


def logits_to_signal_logit_and_score(
    logits: np.ndarray,
    target_mode: str,
    prior_log_offsets: np.ndarray | list[float | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map binary or multiclass logits consistently to (sig_logit float64, sig_score float32, probs float32).

    Applies optional prior_log_offsets (+log(pi_phys,c / pi_train,c)) before the signal-vs-background
    log-sum-exp, using float64 without 1e-6 probability clipping so extreme tails remain strictly ordered.
    """
    if target_mode not in TARGET_CLASS_MAP:
        raise ValueError(f"Unknown target_mode: {target_mode}")
    lg = np.asarray(logits, dtype=np.float64)
    if np.any(~np.isfinite(lg)):
        raise ValueError("Non-finite logits encountered in logits_to_signal_logit_and_score")

    if target_mode == "binary":
        sig_logit = lg.reshape(-1)
        if prior_log_offsets is not None:
            off_arr = np.asarray(prior_log_offsets, dtype=np.float64).reshape(-1)
            if len(off_arr) != 1 or not np.isfinite(off_arr[0]):
                raise ValueError(f"Invalid binary prior_log_offsets: {prior_log_offsets}")
            sig_logit = sig_logit + float(off_arr[0])
        sig_score = (1.0 / (1.0 + np.exp(-np.clip(sig_logit, -35.0, 35.0)))).astype(np.float32)
        probs = sig_score[:, None]
        return sig_logit, sig_score, probs

    n_cls = TARGET_CLASS_MAP[target_mode]["n_classes"]
    if lg.ndim != 2 or lg.shape[1] != n_cls:
        raise ValueError(f"Expected logits shape (N, {n_cls}) for {target_mode}, got {lg.shape}")
    if prior_log_offsets is not None:
        off_list = [(-np.inf if v is None else float(v)) for v in prior_log_offsets]
        off_arr = np.asarray(off_list, dtype=np.float64)
        if off_arr.shape != (n_cls,):
            raise ValueError(f"Expected prior_log_offsets shape ({n_cls},), got {off_arr.shape}")
        lg = lg + off_arr[None, :]
    sig_cols = TARGET_CLASS_MAP[target_mode]["sig_cols"]
    bkg_cols = TARGET_CLASS_MAP[target_mode]["bkg_cols"]

    lse_all = _logsumexp_2d(lg)
    probs = np.exp(lg - lse_all[:, None]).astype(np.float32)
    sig_logit = _logsumexp_2d(lg[:, sig_cols]) - _logsumexp_2d(lg[:, bkg_cols])
    if np.any(~np.isfinite(sig_logit)):
        raise ValueError("Non-finite signal logit after prior-corrected log-sum-exp")
    sig_score = (1.0 / (1.0 + np.exp(-np.clip(sig_logit, -35.0, 35.0)))).astype(np.float32)
    return sig_logit, sig_score, probs


def allocate_fold_output_dir(out_root: Path, arm_name: str, test_fold: int) -> Path:
    """Allocate a non-existing or empty fold output directory without overwriting prior attempts."""
    arm_dir = Path(out_root) / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    base_dir = arm_dir / f"fold{int(test_fold)}"
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=False)
        return base_dir
    if base_dir.is_dir() and not any(base_dir.iterdir()):
        return base_dir
    attempt = 2
    while True:
        cand = arm_dir / f"fold{int(test_fold)}_attempt{attempt}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=False)
            return cand
        attempt += 1


def _summary_is_converged(summary: dict[str, Any]) -> bool:
    """Return True iff summary.json and every present subset entry report converged=True."""
    if not bool(summary.get("converged", False)):
        return False
    subs = summary.get("subsets")
    if isinstance(subs, dict) and subs:
        for sv in subs.values():
            if isinstance(sv, dict) and "converged" in sv and not bool(sv.get("converged", False)):
                return False
    return True


def resolve_latest_complete_fold_dir(
    arm_dir: Path,
    test_fold: int,
    *,
    require_converged: bool = False,
) -> Path | None:
    """Return the latest complete fold directory (fold<k> or highest fold<k>_attempt<n>).

    Requires both preds.npz and a valid JSON-dict summary.json; when require_converged=True,
    also requires converged=True at both fold and subset levels.
    """
    arm_p = Path(arm_dir)
    if not arm_p.is_dir():
        return None
    f = int(test_fold)
    candidates: list[tuple[int, Path]] = []
    base = arm_p / f"fold{f}"
    if base.is_dir():
        candidates.append((1, base))
    pat = re.compile(rf"^fold{f}_attempt(\d+)$")
    for p in arm_p.iterdir():
        if not p.is_dir():
            continue
        m = pat.match(p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    for _, p in sorted(candidates, key=lambda kv: kv[0], reverse=True):
        preds_p = p / "preds.npz"
        sum_p = p / "summary.json"
        if not preds_p.is_file() or not sum_p.is_file():
            continue
        try:
            js = json.loads(sum_p.read_text())
            if not isinstance(js, dict):
                continue
        except Exception:
            continue
        if require_converged and not _summary_is_converged(js):
            continue
        return p
    return None


def infer_log_feature_mask(feature_names: list[str] | np.ndarray) -> np.ndarray:
    """Identify heavy-tailed non-negative kinematic/mass tabular columns for log1p scaling in PLR."""
    mask = np.zeros(len(feature_names), dtype=bool)
    for i, raw_name in enumerate(feature_names):
        name = str(raw_name)
        if (
            name == "met_pt"
            or name.endswith("_pt")
            or name.startswith("ht_")
            or name.startswith("m_jj")
            or name.startswith("m_massless")
            or name.endswith("_mass")
            or name.endswith("_m_sd_nonfit")
            or name.endswith("_m_reg_w2p_nonfit")
            or name.endswith("_near_ak4_mjj_nonfit")
        ):
            mask[i] = True
    return mask


def fit_tabular_preprocessor(X_tr: np.ndarray, feature_names: list[str] | np.ndarray) -> dict[str, np.ndarray]:
    """Fit imputation medians, log1p mask, mean, and std strictly on training fold X_tr."""
    X = np.asarray(X_tr, dtype=np.float32).copy()
    log_mask = infer_log_feature_mask(feature_names)
    if np.any(log_mask):
        sub = X[:, log_mask]
        fin = np.isfinite(sub)
        sub_t = np.where(fin, np.log1p(np.maximum(sub, 0.0)), np.nan)
        X[:, log_mask] = sub_t

    n_cols = X.shape[1]
    med = np.zeros(n_cols, dtype=np.float32)
    for j in range(n_cols):
        col = X[:, j]
        fin = np.isfinite(col)
        if np.any(fin):
            med[j] = np.float32(np.median(col[fin]))

    X_imp = np.where(np.isfinite(X), X, med[None, :])
    mean = np.mean(X_imp, axis=0).astype(np.float32)
    std = np.maximum(np.std(X_imp, axis=0), 1e-3).astype(np.float32)
    return {"med": med, "mean": mean, "std": std, "log_mask": log_mask}


def apply_tabular_preprocessor(X: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
    """Apply fold-local tabular preprocessor state without leaking other folds."""
    Xt = np.asarray(X, dtype=np.float32).copy()
    log_mask = state["log_mask"]
    if np.any(log_mask):
        sub = Xt[:, log_mask]
        fin = np.isfinite(sub)
        Xt[:, log_mask] = np.where(fin, np.log1p(np.maximum(sub, 0.0)), np.nan)
    med = state["med"]
    mean = state["mean"]
    std = state["std"]
    X_imp = np.where(np.isfinite(Xt), Xt, med[None, :])
    return np.clip((X_imp - mean[None, :]) / std[None, :], -8.0, 8.0).astype(np.float32)


def select_hpo_key(
    y_bin_va: np.ndarray,
    sig_logit_va: np.ndarray,
    w_va: np.ndarray,
    fallback_neg_loss: float,
) -> tuple[tuple[float, float, float, float], dict[str, Any]]:
    """Compute validation HPO ranking key and diagnostics, handling evaluable=False explicitly."""
    roc_d = roc_auc_and_tail(y_bin_va, sig_logit_va, w_va)
    if roc_d["evaluable"]:
        key = (1.0, float(roc_d["eff_1e4"]), float(roc_d["eff_1e3"]), float(roc_d["auc"]))
        meta = {**roc_d, "selection_fallback": False}
    else:
        key = (0.0, float(fallback_neg_loss), 0.0, 0.0)
        meta = {**roc_d, "selection_fallback": True, "fallback_neg_loss": float(fallback_neg_loss)}
    return key, meta


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB."""
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
