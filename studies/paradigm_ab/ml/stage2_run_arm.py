"""Unified config-driven entry point for Stage-2 OFAT arms (one arm, one test fold per invocation)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from locations import DATA_DIR
from stage2_common import get_arm_spec, load_stage2_config

DEFAULT_CFG = Path(__file__).resolve().parent / "stage2_arms.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, help="Arm name defined in stage2_arms.yaml")
    ap.add_argument("--test-fold", type=int, required=True, choices=range(5), help="Held-out test fold (0..4)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--npz", type=Path, default=DATA_DIR / "arrays_v2" / "ml_dataset_v26.npz")
    ap.add_argument("--out-root", type=Path, default=DATA_DIR / "stage2")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Smoke mode flag recorded in summary")
    ap.add_argument("--hpo-trials", type=int, default=None, help="Limit number of HPO trials")
    ap.add_argument("--max-rounds", type=int, default=None, help="Override GBDT max boosting rounds")
    ap.add_argument("--max-epochs", type=int, default=None, help="Override neural max epochs")
    ap.add_argument("--steps-per-epoch", type=int, default=None, help="Override neural steps per epoch")
    ap.add_argument("--batch-size", type=int, default=None, help="Override neural batch size")
    ap.add_argument("--hpo-train-fraction", type=float, default=None, help="Override neural HPO training subset fraction")
    ap.add_argument("--reuse-fold0-hpo", action="store_true", help="Reuse each subset's fold-0 winning HPO trial (#247, folds 1-4 only)")
    ap.add_argument("--fold0-root", type=Path, default=None, help="Optional root directory containing fold-0 outputs (defaults to --out-root)")
    ap.add_argument("--require-gpu", action="store_true", help="Fail if JAX GPU backend is unavailable")
    ap.add_argument("--allow-cap-hit", action="store_true", help="Record converged=False instead of raising on cap hit (smoke)")
    ap.add_argument("--allow-nonconverged", action="store_true", help="Allow blending against non-converged parent folds (smoke)")
    ap.add_argument("--no-auto-raise-cap", action="store_true", help="Disable one-time 2x cap raise on GBDT iteration cap hit")
    ap.add_argument("--gbdt-arm", type=str, default=None, help="Override blend GBDT parent arm")
    ap.add_argument("--nn-arm", type=str, default=None, help="Override blend NN parent arm")
    ap.add_argument("--from-summary", type=Path, default=None, help="Resolve blend parent arms from Phase-1 stage2_summary.json")
    args = ap.parse_args()

    cfg = load_stage2_config(args.config)
    arm_spec = get_arm_spec(cfg, args.arm)
    fam = arm_spec["family"]

    if args.reuse_fold0_hpo and fam not in ("plr", "epart"):
        raise ValueError(f"--reuse-fold0-hpo is only valid for neural families (plr, epart), got family={fam!r}")

    if fam in ("xgb", "lgb", "catboost"):
        from stage2_gbdt_backend import run_gbdt_fold

        summary = run_gbdt_fold(
            arm_spec,
            npz_path=args.npz,
            out_root=args.out_root,
            test_fold=args.test_fold,
            threads=args.threads,
            hpo_trials=args.hpo_trials,
            max_rounds_override=args.max_rounds,
            auto_raise_cap=not args.no_auto_raise_cap,
            allow_cap_hit=args.allow_cap_hit,
            smoke=args.smoke,
        )
    elif fam in ("plr", "epart"):
        from stage2_neural_backend import run_neural_fold

        summary = run_neural_fold(
            arm_spec,
            npz_path=args.npz,
            out_root=args.out_root,
            test_fold=args.test_fold,
            hpo_trials=args.hpo_trials,
            max_epochs_override=args.max_epochs,
            steps_per_epoch_override=args.steps_per_epoch,
            batch_size_override=args.batch_size,
            allow_cap_hit=args.allow_cap_hit,
            hpo_train_fraction_override=args.hpo_train_fraction,
            reuse_fold0_hpo=args.reuse_fold0_hpo,
            fold0_root=args.fold0_root,
            require_gpu=args.require_gpu,
            smoke=args.smoke,
        )
    elif fam == "blend":
        from stage2_blend_backend import run_blend_fold

        if args.from_summary is not None:
            agg_sum = json.loads(Path(args.from_summary).read_text())
            par = str(arm_spec.get("paradigm", ""))
            rec_parents = agg_sum.get("recommended_blend_parents", {}).get(par)
            if not rec_parents:
                raise KeyError(f"No recommended_blend_parents[{par}] found in {args.from_summary}")
            arm_spec["gbdt_arm"] = rec_parents["gbdt_arm"]
            arm_spec["nn_arm"] = rec_parents["nn_arm"]
        if args.gbdt_arm is not None:
            arm_spec["gbdt_arm"] = args.gbdt_arm
        if args.nn_arm is not None:
            arm_spec["nn_arm"] = args.nn_arm

        summary = run_blend_fold(
            arm_spec,
            npz_path=args.npz,
            out_root=args.out_root,
            test_fold=args.test_fold,
            allow_nonconverged=bool(args.allow_nonconverged or args.allow_cap_hit or args.smoke),
        )
    else:
        raise ValueError(f"Unsupported arm family: {fam}")

    print(
        json.dumps(
            {
                "arm": summary["arm"],
                "test_fold": summary["test_fold"],
                "family": summary["family"],
                "attempt_dir": summary.get("attempt_dir"),
                "converged": summary.get("converged"),
                "elapsed_s": summary["elapsed_s"],
                "peak_rss_mb": summary["peak_rss_mb"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
