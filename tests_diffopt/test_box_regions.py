"""Check exclusive boxes, live joint gradients and checkpoint reload through evaluation."""

import hashlib
import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from test_streamed_evaluation import CATEGORY, GROUPS, fixture
from vvv_diffopt import data, evaluate, train
from vvv_diffopt.model import BoxNetwork, Network, Preprocessor, load_network


def classifier():
    features = np.asarray([[-1.], [1.]], dtype=np.float32)
    prep = Preprocessor.fit(features, np.ones(2), ["x"], {}, [])
    net = Network(prep, [], len(GROUPS), 2, [0], jax.random.PRNGKey(2), dtype=jnp.float32)
    head = (jnp.array([[1.], [0.], [0.], [0.], [0.]], dtype=jnp.float32), jnp.zeros(5, dtype=jnp.float32))
    return eqx.tree_at(lambda model: (model.class_head.weight, model.class_head.bias), net, head)


def check_partition(net):
    axes = [1, 2, 3, 4]
    boxes = BoxNetwork.from_classifier(net, np.repeat([[-.5], [.25]], 4, axis=1), axes, [2, 1], .25)
    x = jnp.array([[-1.], [-.25], [.5]], dtype=jnp.float32)
    w, loose = boxes.partition(x, None, True, 2.)
    np.testing.assert_array_equal(np.argmax(w, axis=1), [0, 1, 2])
    np.testing.assert_array_equal(loose, [[1, 0], [1, 0], [0, 1]])
    soft, _ = boxes.partition(x, .02, False, 0.)
    assert np.all(soft >= 0)
    np.testing.assert_allclose(np.sum(soft, axis=1), 1., atol=1.e-6)
    np.testing.assert_allclose(soft, w, atol=1.e-6)


def main(directory, xsec):
    net = classifier()
    check_partition(net)
    original = fixture(directory, xsec)
    cfg = json.loads(original.read_bytes())
    study = directory / "joint"
    model = study / "models" / CATEGORY / "fold0"
    model.mkdir(parents=True)
    layout = {"category": CATEGORY, "fold": 0, "features": ["x"], "n_regions": 2, "hidden": [],
              "class_names": list(GROUPS), "signal_classes": ["VVV"], "indicator_columns": [],
              "compute_dtype": "float32"}
    (model / "model.json").write_text(json.dumps(layout))
    pretrained = model / "pretrained.eqx"
    eqx.tree_serialise_leaves(pretrained, net)
    source = directory / "thresholds.json"
    source.write_text(json.dumps({"by_category": {CATEGORY: {"model_fold": 0, "training_folds": [2],
        "validation_folds": [1], "checkpoint_sha256": hashlib.sha256(pretrained.read_bytes()).hexdigest(),
        "signal_order": ["VVV"], "background_order": list(GROUPS)[1:],
        "candidates": [{"name": "fixture", "thresholds": [[0.] * 4], "priority": [1]}]}}}))
    cfg.update(output_dir=str(study), hidden=[], max_events_per_sample=0,
               box_regions={"seeds": str(source), "candidate": "fixture", "temperature_scale": .25,
                            "threshold_learning_rate": .002},
               finetune={"learning_rate": .0001, "steps": 1, "chunk_size": 256, "tau_start": 1.,
                         "tau_end": .5, "anneal_fraction": 1., "eval_every": 1})
    config = directory / "joint.json"
    config.write_text(json.dumps(cfg))
    settings = data.StudyConfig.load(config)
    data.prepare(settings, CATEGORY, "train")
    train.run(settings, CATEGORY, 0, stages=("finetune",))
    history = json.loads((model / "finetune_history.json").read_text())
    for name in ("threshold_grad_norm", "classifier_head_grad_norm", "threshold_update_norm", "classifier_head_update_norm"):
        assert np.isfinite(history[0][name]) and history[0][name] > 0, name
    first = json.loads((model / "hard_candidates/step_000.json").read_text())
    movement = np.asarray(history[1]["thresholds"]) - np.asarray(first["thresholds"])
    assert .001 < np.abs(movement).max() <= .00201
    loaded, metadata = load_network(model / "finetuned.eqx")
    assert isinstance(loaded, BoxNetwork)
    assert metadata["region_head"] == "class_boxes"
    saved = evaluate.run(settings, CATEGORY, 0, batch_size=1536)
    assert json.loads((saved / "jax_fit.json").read_bytes())["fit_ok"]
    templates = json.loads((saved / "templates.json").read_bytes())
    assert templates["model_layout_sha256"]["0"] == hashlib.sha256((model / "finetuned_model.json").read_bytes()).hexdigest()
    print("Validated simultaneous classifier/threshold updates from the systematic likelihood and hard evaluation.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
