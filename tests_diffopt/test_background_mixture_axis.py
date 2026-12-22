"""Check the additional physical-prior axis and its archived layout."""

import json
from pathlib import Path
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import model


def main(directory):
    directory.mkdir()
    x = np.linspace(-1., 1., 9, dtype=np.float32)[:, None]
    pre = model.Preprocessor.fit(x, np.ones(len(x)), ["x"], {}, [])
    classifier = model.Network(pre, [8], 3, 2, [0], jax.random.PRNGKey(0), dtype=jnp.float32)
    legacy = model.BoxNetwork.from_classifier(classifier, [[-.3, -.3]], [1, 2], [1], .25)
    score = legacy.background_scores(x)
    prior = np.array([.25, .75])
    combined = -np.log(np.sum(prior[None, :] * np.exp(-np.asarray(score)), axis=1))
    boxes = model.BoxNetwork.from_classifier(classifier, [[-.3, -.3, -.4]], [1, 2], [1], .25, prior)
    np.testing.assert_array_equal(boxes.background_scores(x)[:, :2], score)
    np.testing.assert_allclose(boxes.background_scores(x)[:, 2], combined, atol=1e-7, rtol=1e-6)

    def accepted(cuts):
        changed = eqx.tree_at(lambda instance: instance.cuts, boxes, cuts)
        return jnp.sum(changed.partition(x, 1., False, 0)[0][:, 1])

    gradient = np.asarray(jax.grad(accepted)(boxes.cuts))
    assert gradient.shape == (1, 3) and np.all(np.isfinite(gradient) & (gradient < 0))

    checkpoint = directory / "finetuned.eqx"
    eqx.tree_serialise_leaves(checkpoint, boxes)
    layout = {"features": ["x"], "class_names": ["signal", "a", "b"], "signal_classes": ["signal"],
              "background_order": ["a", "b"], "background_priors": prior.tolist(), "region_head": "class_boxes",
              "priority": [1], "temperature_scale": .25, "n_regions": 2, "hidden": [8],
              "indicator_columns": [], "compute_dtype": "float32"}
    (directory / "finetuned_model.json").write_text(json.dumps(layout))
    reloaded, _ = model.load_network(checkpoint)
    np.testing.assert_array_equal(reloaded.cuts, boxes.cuts)
    np.testing.assert_array_equal(reloaded.partition(x, 1., True, 2)[0], boxes.partition(x, 1., True, 2)[0])
    print("Verified combined-background score, all threshold gradients and round-trip region evaluation.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
