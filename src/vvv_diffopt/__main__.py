"""Command-line entry point for the standalone differentiable optimisation study."""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "produce":
        from vvv_diffopt import production

        return production.main(argv[1:])

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build the training or evaluation arrays")
    prepare.add_argument("config", type=Path)
    prepare.add_argument("category")
    prepare.add_argument("--purpose", choices=("train", "eval"), required=True)
    for command, help_text in (("pretrain", "Pre-train one category and fold"),
                               ("finetune", "Optimise the regions from a pre-trained fold")):
        stage = commands.add_parser(command, help=help_text)
        stage.add_argument("config", type=Path)
        stage.add_argument("category")
        stage.add_argument("--fold", type=int, required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate held-out hard regions in Parquet batches")
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("category")
    evaluate.add_argument("--fold", type=int, help="Evaluate just one held-out fold for a pilot")
    evaluate.add_argument("--batch-size", type=int, default=65536)
    combine = commands.add_parser("combine-inputs", help="Write fitted-QCD Asimov cards from evaluation outputs")
    combine.add_argument("config", type=Path)
    combine.add_argument("categories", nargs="+")
    combine.add_argument("--fold", type=int, help="Use single-fold pilot outputs")
    combine.add_argument("--run", action="store_true", help="Run Combine after writing the cards")
    combine.add_argument("--jobs", type=int, default=1)
    combine.add_argument("--cmssw-src", type=Path)
    commands.add_parser("produce", help="Plan, execute or check the simulation skim production")
    args = parser.parse_args(argv)

    from vvv_diffopt import data

    cfg = data.StudyConfig.load(args.config)
    categories = args.categories if args.command == "combine-inputs" else [args.category]
    if len(categories) != len(set(categories)) or any(c not in cfg["categories"] for c in categories):
        parser.error(f"specify distinct study categories from {', '.join(cfg['categories'])}")
    fold = getattr(args, "fold", None)
    if fold is not None and not 0 <= fold < cfg["kfold"]:
        parser.error(f"--fold must be between 0 and {cfg['kfold'] - 1}")
    if args.command == "prepare":
        data.prepare(cfg, args.category, args.purpose)
    elif args.command in ("pretrain", "finetune"):
        from vvv_diffopt import train

        train.run(cfg, args.category, fold, stages=(args.command,))
    elif args.command == "evaluate":
        from vvv_diffopt import evaluate

        evaluate.run(cfg, args.category, fold, args.batch_size)
    else:
        from vvv_diffopt import combine_inputs

        combine_inputs.run(cfg, categories, fold, args.run, args.jobs, args.cmssw_src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
