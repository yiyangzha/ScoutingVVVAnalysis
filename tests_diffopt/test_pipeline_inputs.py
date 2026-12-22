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

from vvv_diffopt.data import StudyConfig, load, production_files
from vvv_diffopt.model import Network, Preprocessor
from vvv_diffopt.objective import Layout, jensen_shannon
from vvv_diffopt.train import StatsRunner, select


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


def test_shape_divergence():
    compare = jax.jit(jensen_shannon)
    a = jnp.array([1.0, 0.0])
    b = jnp.array([0.0, 2.0])
    assert float(compare(a, 2.0 * a)) == 0.0
    assert float(compare(a, b)) == 1.0
    assert np.isnan(float(compare(a, jnp.zeros_like(a))))


def test_nominal_field_loading(directory):
    out = directory / "arrays" / "train" / "boosted3"
    out.mkdir(parents=True)
    (out / "meta.json").write_text(json.dumps({"configurations": ["nominal", "jes_up"]}))
    np.savez(out / "nominal.npz", X=np.asarray([[1.0, 2.0]]), w=np.asarray([1.0]), ratios=np.ones((1, 6)))
    cfg = StudyConfig(directory / "study.json", {"output_dir": str(directory)})
    _, arrays = load(cfg, "boosted3", "train", configurations=("nominal",), fields=("X", "w"))
    assert set(arrays) == {"nominal"}
    assert set(arrays["nominal"]) == {"X", "w"}
    np.testing.assert_array_equal(arrays["nominal"]["X"], [[1.0, 2.0]])


def test_prescale_and_fold_moments(directory):
    # Each retained event represents P full-sample events with the same signed physical weight.
    # A literal replication gives an independent reference for every additive statistic.
    root = directory / "moments"
    out = root / "arrays" / "train" / "category"
    out.mkdir(parents=True)
    cfg = StudyConfig(root / "study.json", {"output_dir": str(root)})
    configurations = ("nominal", "jes_up", "jes_down")
    samples = ("sig", "top", "vv")
    factors = np.asarray([1, 2, 5])
    index = np.tile(np.arange(3), 5)
    p = factors[index]
    fold = np.repeat(np.arange(5), 3)
    x = np.linspace(-1, 1, len(p), dtype=np.float32)[:, None]
    w = 1.0 + np.arange(len(p)) / 4
    w[1::3] *= -1
    ratios = np.stack([w / 5, 1 - w / 10, np.full_like(w, -0.8)], axis=1).astype(np.float32)
    raw = {}
    for i, conf in enumerate(configurations):
        raw[conf] = {"X": x, "w": w * (1 + 0.25 * i), "proc": index, "sample": index, "fold": fold,
                     "mbin": (index + fold + i) % 2, "ratios": ratios}
        np.savez(out / f"{conf}.npz", **dict(raw[conf], w=raw[conf]["w"] * p))
    summary = {conf: {name: {"prescale": int(factor)} for name, factor in zip(samples, factors)}
               for conf in configurations}
    (out / "meta.json").write_text(json.dumps({"samples": samples, "configurations": configurations,
                                              "summary": summary}))
    _, prepared = load(cfg, "category", "train")
    _, variance_only = load(cfg, "category", "train", configurations=("nominal",), fields=("w2",))
    np.testing.assert_array_equal(variance_only["nominal"]["w2"], p * w ** 2)
    net = Network(Preprocessor.fit(x, w, ["x"], {}, []), [4], 3, 3, [0], jax.random.PRNGKey(1))
    layout = Layout(3, 2, 3, 3, configurations[1:], (1,), True, 2.0)
    for folds, hard in (([2, 3, 4], False), ([1], True)):
        mask = np.isin(fold, folds)
        exposure = 5 / len(folds)
        projected = [select(prepared[conf], folds, 5) for conf in configurations]
        np.testing.assert_allclose(projected[0]["w"], (p * w)[mask] * exposure)
        np.testing.assert_allclose(projected[0]["w2"], (p * w ** 2)[mask] * exposure)
        full = [{key: np.repeat(value[mask], p[mask], axis=0) for key, value in raw[conf].items()}
                for conf in configurations]
        actual = StatsRunner(layout, projected[0], projected[1:], 4).statistics(net, 0.7, hard)
        reference = StatsRunner(layout, full[0], full[1:], 5).statistics(net, 0.7, hard)
        for key in reference:
            np.testing.assert_allclose(actual[key], reference[key] * exposure, rtol=2e-6, atol=1e-6, err_msg=key)

    np.savez(out / "unknown.npz", w=w * p, sample=index)
    try:
        load(cfg, "category", "train", configurations=("unknown",))
    except ValueError as error:
        assert "prescale for unknown/sig" in str(error), error
    else:
        raise AssertionError("Training variance requires the hash prescale of every represented sample")


if __name__ == "__main__":
    fixture = Path(sys.argv[1])
    test_production_files(fixture)
    test_missing_nuisance_inputs(fixture)
    test_shape_divergence()
    test_nominal_field_loading(fixture)
    test_prescale_and_fold_moments(fixture)
    test_statistics_precision_and_gradient()
    print("Production input validation and chunk-gradient checks passed")
