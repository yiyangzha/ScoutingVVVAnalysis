"""Exercise the preparation, training and held-out evaluation CLI on synthetic inputs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from test_streamed_evaluation import CATEGORY, fixture


def test_staged_training(directory, xsec):
    source = fixture(directory, xsec)
    cfg = json.loads(source.read_text())
    cfg["output_dir"] = str(directory / "training_output")
    cfg["hidden"] = [16]
    cfg["max_events_per_sample"] = 0
    cfg["pretrain"] = {"learning_rate": 0.001, "batch_size": 128, "epochs": 2, "patience": 2,
                       "weight_cap": 20, "seed": 1}
    cfg["finetune"] = {"learning_rate": 0.0001, "steps": 1, "chunk_size": 256, "tau_start": 1.0,
                       "tau_end": 0.5, "anneal_fraction": 1.0, "eval_every": 1}
    config = directory / "training_case.json"
    config.write_text(json.dumps(cfg))
    for command, arguments in (
        ("prepare", ("--purpose", "train")),
        ("pretrain", ("--fold", "0")),
        ("finetune", ("--fold", "0")),
        ("evaluate", ("--fold", "0", "--batch-size", "768")),
    ):
        subprocess.run([sys.executable, "-B", "-u", "-m", "vvv_diffopt", command, str(config),
                        CATEGORY, *arguments], check=True)
    output = Path(cfg["output_dir"])
    fit = json.loads((output / "evaluation" / "fold0" / CATEGORY / "jax_fit.json").read_text())
    checkpoint = output / "models" / CATEGORY / "fold0"
    train = json.loads((checkpoint / "train_info.json").read_text())
    assert json.loads((checkpoint / "model.json").read_text())["compute_dtype"] == "float32"
    assert fit["fit_ok"] and np.isfinite(fit["Z"])
    assert all(np.isfinite(fit[k]) and fit[k] >= 0 for k in (
        "background_saturated_deviance", "qcd_js_pass_fail", "qcd_js_pass_inclusive"))
    assert train["finetune"]["best"]["val_fit_ok"]
    print("Completed the synthetic preparation, pre-training, fine-tuning and held-out run")


if __name__ == "__main__":
    test_staged_training(Path(sys.argv[1]), Path(sys.argv[2]))
