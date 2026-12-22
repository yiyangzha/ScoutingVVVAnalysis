"""Check that supervised updates preserve the fitted transform and missing-value layout."""

import json
from pathlib import Path
import sys

import equinox as eqx
import jax
import numpy as np

from vvv_diffopt import model, train


def main(destination):
    destination.mkdir()
    features = ["jet_angle", "kinematic"]
    x = np.array([[-99., 0.], [-999., 0.], [-1., -1.], [-.5, -.5], [.5, .5], [1., 1.]], dtype=np.float32)
    weights = np.array([1., 1., 1., 1., 1., 1.])
    labels = np.array([0, 0, 0, 0, 1, 1])
    archive = {"X": x, "w": weights, "cls": labels}
    decoded = model.Preprocessor.fit(x, weights, features, {}, [], {"jet_angle": -99})
    np.testing.assert_allclose(decoded.mean, [0., 0.], atol=1e-15, rtol=0.)
    np.testing.assert_allclose(decoded(x)[:2], [[0., 0., 1.], [0., 0., 1.]], atol=1e-15, rtol=0.)
    assert np.all(np.asarray(decoded.std) > 0)
    fit = model.Preprocessor.fit(x, weights, features, {}, [])
    assert np.asarray(fit.mean)[0] < -10.
    network = model.Network(decoded, [8], 2, 2, [0], jax.random.PRNGKey(1))
    pretraining = {"seed": 1, "weight_cap": 20, "learning_rate": 0.03,
                   "batch_size": 6, "epochs": 3, "patience": 3}
    for policy in ("frozen_class_balanced", "frozen_physical"):
        cfg = {"pretrain": dict(pretraining, preprocessing=policy)}
        updated, info = train.pretrain(cfg, network, archive, archive)
        assert info["preprocessing"] == policy and np.isfinite(info["val_loss"])
        for before, after in zip(jax.tree_util.tree_leaves(network.pre), jax.tree_util.tree_leaves(updated.pre)):
            np.testing.assert_array_equal(before, after)
        assert not np.array_equal(network.class_head.weight, updated.class_head.weight)
    checkpoint = destination / "pretrained.eqx"
    eqx.tree_serialise_leaves(checkpoint, updated)
    layout = {"features": features, "class_names": ["signal", "background"], "signal_classes": ["signal"],
              "n_regions": 2, "indicator_columns": list(decoded.indicator_columns), "hidden": [8],
              "preprocessing_missing_values": [list(item) for item in decoded.missing_values]}
    (destination / "model.json").write_text(json.dumps(layout))
    reloaded, _ = model.load_network(checkpoint)
    assert reloaded.pre.missing_values == ((0, -99.),)
    np.testing.assert_array_equal(updated.class_logits(x), reloaded.class_logits(x))
    print("Verified immutable standardisation, active classifier updates and exact missing-value reload.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
