"""Study input and gradient checks with a fresh fixture directory."""

import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vvv_diffopt.data import StudyConfig, production_files
from vvv_diffopt.model import Network, Preprocessor
from vvv_diffopt.objective import Layout
from vvv_diffopt.train import StatsRunner


def test_production_files(directory):
    directory.mkdir()
    training = directory / "training.json"
    training.write_text("{}")
    skim_dir = directory / "skims"
    table = directory / "tasks.json"
    task = {"sample": "sample", "mode": "full", "start": 0, "stop": 1}
    table.write_text(json.dumps({"config_sha256": "production", "tasks": [task]}))
    cfg = StudyConfig(directory / "config.json", {"skim_dir": str(skim_dir), "production_tasks": str(table),
                                                 "training_config": str(training)})
    samples = {"sample": "VVV"}
    configs = {"sample": ["nominal", "jes_up"]}
    sample_dir = skim_dir / "sample"
    record_dir = sample_dir / "_tasks"
    record_dir.mkdir(parents=True)

    def assert_error(message, configurations):
        try:
            production_files(cfg, "boosted3", samples, configurations)
        except RuntimeError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"Expected an input error containing {message!r}")

    assert_error("is incomplete", configs)
    record = {"task_index": 0, "sample": "sample", "mode": "full", "files_range": [0, 1],
              "config_sha256": "production", "training_config_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
              "rows": {"boosted3/nominal": 1, "boosted3/jes_up": 0, "boosted3/jes_down": 1}}
    (record_dir / "files_00000_00001.json").write_text(json.dumps(record))
    assert_error("records 1 rows but the file is missing", configs)
    nominal = sample_dir / "boosted3" / "nominal" / "files_00000_00001.parquet"
    nominal.parent.mkdir(parents=True)
    pq.write_table(pa.table({"event": [1]}), nominal)
    files, rows = production_files(cfg, "boosted3", samples, configs)
    assert files == {("sample", "nominal"): [nominal], ("sample", "jes_up"): []}
    assert rows == {"sample": 1}
    assert_error("records 1 rows but the file is missing", {"sample": ["nominal", "jes_down"]})
    assert_error("missing or invalid recorded row count", {"sample": ["nominal", "jer_up"]})


def test_statistics_precision_and_gradient():
    X = np.asarray([[1.0, -999.0], [2.0, 1.0], [3.0, 2.0], [4.0, 3.0]], dtype=np.float32)
    w = np.array([1.0, -0.5, 2.0, 1.5])
    preprocess = Preprocessor.fit(X, w, ["x", "y"], {}, [])
    net = Network(preprocess, [4], 2, 2, [0], jax.random.PRNGKey(1))
    nominal = {"X": X, "w": w, "mbin": np.array([0, 0, 1, 1]), "proc": np.array([0, 2, 2, 4]),
               "sample": np.array([0, 1, 1, 2]), "ratios": np.ones((len(w), 2), dtype=np.float32)}
    layout = Layout(2, 2, 3, 2, ("jes_up", "jes_down"), (0,), False, 2.0)
    runner = StatsRunner(layout, nominal, [nominal, nominal], 3)
    values = runner.statistics(net, 0.7, False)
    assert all(value.dtype == jnp.float64 for value in values.values())

    cotangent = jax.tree_util.tree_map(jnp.ones_like, values)
    gradient = runner.backprop(net, 0.7, cotangent)
    reference = StatsRunner(layout, nominal, [nominal, nominal], len(w))
    for key, value in reference.statistics(net, 0.7, False).items():
        np.testing.assert_allclose(values[key], value, rtol=1e-6, atol=1e-7)
    for actual, expected in zip(jax.tree_util.tree_leaves(gradient),
                                jax.tree_util.tree_leaves(reference.backprop(net, 0.7, cotangent))):
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


def test_missing_nuisance_inputs(directory):
    for name, payload in (
        ("jes", {"jet_variations": [], "nuisances": ["jes"]}),
        ("theory", {"theory": False, "nuisances": ["theory_pdf"]}),
    ):
        path = directory / f"invalid_{name}.json"
        path.write_text(json.dumps(payload))
        try:
            StudyConfig.load(path)
        except ValueError as error:
            assert "enabled" in str(error), error
        else:
            raise AssertionError(f"Expected missing input error for {name}")


if __name__ == "__main__":
    fixture = Path(sys.argv[1])
    test_production_files(fixture)
    test_missing_nuisance_inputs(fixture)
    test_statistics_precision_and_gradient()
    print("Production input validation and chunk-gradient checks passed")
