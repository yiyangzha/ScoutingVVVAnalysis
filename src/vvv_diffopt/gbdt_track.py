"""Same-skim, strictly fold-aligned CvM-decorrelated XGBoost track reusing vvv.ml.train."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from vvv_diffopt import data as vdata


def fold_sets(kfold, test_fold):
    val = (test_fold + 1) % kfold
    train = [f for f in range(kfold) if f not in (test_fold, val)]
    return train, [val], [test_fold]


def _build_split_for_category(cfg, baseline_cfg, category, test_fold, *, max_events_per_sample=750000,
                              eval_max_events_per_sample=500000, seed=42):
    """Build train={rest} and monitor={(test_fold+1)%k} splits from local production skims."""
    from vvv.ml.train import _balance, _cap

    t0 = time.time()
    cc = baseline_cfg["categories"][category]
    kfold = int(cfg["kfold"])
    tr_folds, val_folds, _ = fold_sets(kfold, test_fold)
    val_fold = val_folds[0]

    features = cc["features"]
    decor = cc["decorrelate"]
    mass_branch = cfg["mass"]["branch"]
    # Apply training thresholds excluding the primary mass window, matching fit-region skims
    thresholds = {k: v for k, v in cc["thresholds"].items() if k != mass_branch}
    m_lo, m_hi = cfg["mass"]["range"]
    cols = list(dict.fromkeys(["event", "weight", mass_branch] + features + decor + list(thresholds)))

    samples = cfg.samples()
    sample_names = sorted(samples)
    classes = list(cfg.training["class_groups"])
    configs_by_sample = vdata.sample_configurations(cfg, samples)
    inputs = None
    if cfg.get("production_tasks") is not None:
        inputs, nominal_rows = vdata.production_files(cfg, category, samples, configs_by_sample)
    else:
        nominal_rows = None

    splits = {"train": [], "monitor": []}
    for sample in sample_names:
        cls_name = samples[sample]
        label = classes.index(cls_name)
        files = inputs[sample, "nominal"] if inputs is not None else vdata._files(
            Path(cfg["skim_dir"]) / sample / category / "nominal"
        )
        if not files:
            continue

        # Read column subset efficiently in one pass per sample
        arrs = {c: [] for c in cols}
        for f in files:
            pf = pq.ParquetFile(f)
            tbl = pf.read(columns=cols)
            for c in cols:
                arrs[c].append(tbl[c].to_numpy(zero_copy_only=False))
        merged = {c: np.concatenate(v) for c, v in arrs.items()}
        del arrs

        event = merged["event"].astype(np.uint64)
        fold = (event % np.uint64(kfold)).astype(np.int8)
        mass = merged[mass_branch].astype(np.float64)
        keep = np.isfinite(mass) & (mass >= m_lo) & (mass < m_hi)
        if thresholds:
            keep &= vdata.threshold_mask(merged, thresholds)

        tr_mask = keep & np.isin(fold, tr_folds)
        mo_mask = keep & (fold == val_fold)

        for split_name, sel_mask, cap, expo in (
            ("train", tr_mask, int(max_events_per_sample), kfold / len(tr_folds)),
            ("monitor", mo_mask, int(eval_max_events_per_sample), float(kfold)),
        ):
            idx = np.flatnonzero(sel_mask)
            if idx.size == 0:
                continue
            n_avail = len(idx)
            if cap > 0 and n_avail > cap:
                rng = np.random.default_rng([seed, int.from_bytes(hashlib.blake2b(f"{sample}/{split_name}".encode(), digest_size=8).digest(), "little")])
                pick = np.sort(rng.choice(idx, size=cap, replace=False))
                scale_sub = float(n_avail) / float(cap)
            else:
                pick = idx
                scale_sub = 1.0
            w = merged["weight"][pick].astype(np.float64) * (expo * scale_sub)
            tot, abs_tot = float(w.sum()), float(np.abs(w).sum())
            if tot <= 0.0 or abs_tot <= 0.0:
                # Tiny rare sub-samples can have <=0 net weight in one split; fall back to clipped positive weight if tot > 0 else skip
                if tot <= 0.0:
                    continue
            w = np.abs(w) * (tot / abs_tot)
            splits[split_name].append({
                "X": {c: merged[c][pick].astype(np.float32) for c in features + decor},
                "w": w,
                "y": np.full(len(pick), label, dtype=np.int32),
                "event": merged["event"][pick],
                "sample": np.full(len(pick), sample, dtype=object),
            })

    out = {}
    cap_mult = float(cc.get("training_weight_cap", 20))
    for split_name, parts in splits.items():
        X = {c: np.concatenate([p["X"][c] for p in parts]) for c in features + decor}
        w_phys = np.concatenate([p["w"] for p in parts])
        y = np.concatenate([p["y"] for p in parts])
        w = w_diag = _balance(w_phys, y, len(classes))
        if cap_mult > 0:
            w = _cap(w, y, len(classes), cap_mult)
        out[split_name] = {
            "X": X,
            "w": w,
            "w_diag": w_diag,
            "w_phys": w_phys,
            "y": y,
            "event": np.concatenate([p["event"] for p in parts]),
            "sample": np.concatenate([p["sample"] for p in parts]),
        }
        parts.clear()

    if len(out["train"]["y"]):
        order = np.random.default_rng(seed + test_fold).permutation(len(out["train"]["y"]))
        tr = out["train"]
        out["train"] = {
            k_: ({c: v[order] for c, v in val.items()} if isinstance(val, dict) else val[order])
            for k_, val in tr.items()
        }
    print(
        f"[gbdt_track] {category} test_fold={test_fold} val_fold={val_fold} train_folds={tr_folds}: "
        f"train={len(out['train']['y']):,} monitor={len(out['monitor']['y']):,} ({time.time() - t0:.1f} s)",
        flush=True,
    )
    return out


def run_xgb_fold(
    study_config_path,
    category,
    test_fold,
    out_dir,
    *,
    decor_lambda=None,
    max_events_per_sample=750000,
    eval_max_events_per_sample=500000,
    device="cuda",
):
    """Train one strictly fold-isolated CvM-XGBoost model using vvv.ml.train.train_fold."""
    from vvv.ml.train import train_fold

    cfg = vdata.StudyConfig.load(study_config_path)
    base_cfg = json.loads(cfg.resolve(cfg["training_config"]).read_text())
    # Configure a clean standalone copy pointing output_dir to out_dir
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads(json.dumps(base_cfg))
    run_cfg["output_dir"] = str(out_dir)
    if decor_lambda is not None:
        run_cfg["decor_lambda"] = float(decor_lambda)
        run_cfg["categories"][category]["decor_lambda"] = float(decor_lambda)
    if device != "cuda":
        run_cfg["loss_device"] = "cpu"

    # Match baseline class order excluding no-QCD samples constraint cleanly
    split_data = _build_split_for_category(
        cfg,
        run_cfg,
        category,
        test_fold,
        max_events_per_sample=max_events_per_sample,
        eval_max_events_per_sample=eval_max_events_per_sample,
    )
    msg = train_fold(run_cfg, category, test_fold, device=device, data=split_data, plots=False)
    fold_dir = out_dir / category / f"fold{test_fold}"
    meta = {
        "category": category,
        "test_fold": int(test_fold),
        "val_fold": int((test_fold + 1) % int(cfg["kfold"])),
        "train_folds": fold_sets(int(cfg["kfold"]), int(test_fold))[0],
        "decor_lambda": float(run_cfg["categories"][category].get("decor_lambda", run_cfg.get("decor_lambda", 0))),
        "model_json": str(fold_dir / f"{category}_model.json"),
        "stage1_json": str(fold_dir / f"{category}_model_stage1.json"),
        "result": str(msg),
    }
    (fold_dir / "fold_split_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[gbdt_track] saved {meta['model_json']} ({msg})", flush=True)
    return fold_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("category")
    parser.add_argument("test_fold", type=int)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--decor-lambda", type=float, default=None)
    parser.add_argument("--max-events-per-sample", type=int, default=750000)
    parser.add_argument("--eval-max-events-per-sample", type=int, default=500000)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    run_xgb_fold(
        args.config,
        args.category,
        args.test_fold,
        args.output_dir,
        decor_lambda=args.decor_lambda,
        max_events_per_sample=args.max_events_per_sample,
        eval_max_events_per_sample=args.eval_max_events_per_sample,
        device=args.device,
    )


if __name__ == "__main__":
    main()
