"""Verify expanded classifier labels, physical process identity, and box reload."""

import hashlib
import json
from pathlib import Path
import sys

import equinox as eqx
import jax
import numpy as np

from vvv_diffopt import data, model, train


def main(directory):
    directory.mkdir()
    groups = {"VVV": ["signal"], "VJets": ["w", "z", "wlnu", "dy"], "Top": ["top"],
              "VV": ["vv"], "QCD": ["qcd"]}
    training = directory / "training.json"
    training.write_text(json.dumps({"class_groups": groups}))
    subclasses = {"WJets": ["w"], "ZJets": ["z"], "WLNuJets": ["wlnu"], "DYJets": ["dy"]}
    cfg = data.StudyConfig(directory / "study.json", {
        "training_config": str(training), "signal_classes": ["VVV"], "exclude_samples": [],
        "classifier_subclasses": {"VJets": subclasses}, "finetune": {"learning_rate": 0.001},
        "box_regions": {"seeds": str(directory / "seeds.json"), "candidate": "fixture"},
    })
    expanded = cfg.classifier_groups()
    assert list(expanded) == ["VVV", "WJets", "ZJets", "WLNuJets", "DYJets", "Top", "VV", "QCD"]
    assert cfg.samples()["dy"] == "VJets"
    np.testing.assert_array_equal(cfg.classifier_sample_indices(["dy", "z", "w", "top"], expanded), [4, 2, 1, 5])
    invalid = dict(subclasses, WJets=["w", "z"])
    rejected = data.StudyConfig(cfg.path, dict(cfg.raw, classifier_subclasses={"VJets": invalid}))
    try:
        rejected.classifier_groups()
    except ValueError as error:
        assert "must partition" in str(error)
    else:
        raise AssertionError("Overlapping classifier subclasses were accepted")

    features = np.asarray([[-1.0], [1.0]], dtype=np.float32)
    preprocessing = model.Preprocessor.fit(features, np.ones(2), ["x"], {}, [])
    network = model.Network(preprocessing, [], len(expanded), 3, [0], jax.random.PRNGKey(0))
    checkpoint = directory / "pretrained.eqx"
    eqx.tree_serialise_leaves(checkpoint, network)
    layout = {"category": "fixture", "fold": 0, "features": ["x"], "class_names": list(expanded),
              "signal_classes": ["VVV"], "hidden": [], "n_regions": 3}
    seeds = {"model_fold": 0, "training_folds": [2], "validation_folds": [1], "signal_order": ["VVV"],
             "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
             "background_order": list(expanded)[1:],
             "candidates": [{"name": "fixture", "priority": [2, 1], "thresholds": [[0.] * 7, [.1] * 7]}]}
    Path(cfg["box_regions"]["seeds"]).write_text(json.dumps({"by_category": {"fixture": seeds}}))
    box, saved = train.box_start(cfg, network, checkpoint, layout, [2], [1])
    path = directory / "finetuned.eqx"
    eqx.tree_serialise_leaves(path, box)
    (directory / "finetuned_model.json").write_text(json.dumps(saved))
    reloaded, metadata = model.load_network(path)
    assert metadata["background_order"] == list(expanded)[1:]
    assert reloaded.cuts.shape == (2, 7)
    np.testing.assert_allclose(reloaded.background_scores(features), box.background_scores(features))
    np.testing.assert_array_equal(reloaded.partition(features, 1., True, 0)[0], box.partition(features, 1., True, 0)[0])
    print("Verified disjoint sample coverage, preserved process grouping and seven-axis checkpoint reload.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
