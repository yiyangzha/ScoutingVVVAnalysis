"""Build and evaluate a synthetic pass/fail study in a new directory for a Combine cross-check."""

import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vvv_diffopt.data import StudyConfig, THEORY_SETS
from vvv_diffopt.evaluate import assign_regions, run
from vvv_diffopt.model import Network, Preprocessor


CATEGORY = "boosted3"
GROUPS = {"VVV": ["www"], "Top": ["ttbar_had"], "VV": ["WZto4Q"], "VJets": ["wjets_h400to800"],
          "QCD": ["qcd_ht1000to1200"]}
PROCESSES = {"VVV": "signal", "Top": "top", "VV": "vv", "VJets": "vjets", "QCD": "qcd"}
JETS = [f"{syst}_{direction}" for syst in ("jes", "jer", "jms", "jmr") for direction in ("up", "down")]
NUISANCES = ["lumi", "trigger", "xsec", "autoMCStats", "mcnorm", "pileup", "jes", "jer", "jms", "jmr",
             "theory_pdf", "theory_scale", "theory_ps_isr", "theory_ps_fsr"]


def fixture(directory, xsec):
    directory.mkdir()
    config = directory / "study.json"
    base = directory / "training.json"
    base.write_text(json.dumps({"class_groups": GROUPS, "categories": {
        CATEGORY: {"features": ["x"], "thresholds": {"x": [-2, 2]}, "clip_ranges": {}, "log_transform": []}
    }}))
    cfg = {
        "training_config": str(base), "skim_dir": str(directory / "skims"), "output_dir": str(directory / "output"),
        "categories": {CATEGORY: {"n_sr": 1}}, "process_of_class": PROCESSES, "signal_classes": ["VVV"],
        "exclude_samples": [], "kfold": 3, "mass": {"branch": "m", "range": [20, 250], "width": 10,
                                                   "window": [50, 150]},
        "jet_variations": JETS, "theory": True, "smooth_vv": 2.0, "lumi_fb": 255.8, "tfmc_order": 2,
        "nuisances": NUISANCES, "lumi_unc": 0.016, "trigger_unc": 0.02, "min_region_events": 10,
        "mc_stat_threshold": 10, "xsec_unc_json": str(xsec), "lambda_spur": 1.0,
    }
    config.write_text(json.dumps(cfg))

    features = np.asarray([[-1.0], [1.0]], dtype=np.float32)
    prep = Preprocessor.fit(features, np.ones(2), ["x"], {}, [])
    network = Network(prep, [], len(GROUPS), 2, [0], jax.random.PRNGKey(2))
    network = eqx.tree_at(lambda n: (n.region_a, n.region_w.weight), network,
                          (jnp.zeros_like(network.region_a), jnp.array([[0.0], [1.0]])))
    reversed_model = eqx.tree_at(lambda n: n.region_w.weight, network, -network.region_w.weight)
    assignments, _ = assign_regions({0: network, 1: reversed_model},
                                    np.repeat(features[1:], 2, axis=0), np.asarray([0, 1]), 2, 1, 0)
    np.testing.assert_array_equal(assignments, [1, 0])
    for fold in range(3):
        model_dir = directory / "output" / "models" / CATEGORY / f"fold{fold}"
        model_dir.mkdir(parents=True)
        (model_dir / "model.json").write_text(json.dumps({
            "features": ["x"], "class_names": list(GROUPS), "signal_classes": ["VVV"], "hidden": [],
            "n_regions": 2, "indicator_columns": [], "category": CATEGORY, "fold": fold,
        }))
        eqx.tree_serialise_leaves(model_dir / "finetuned.eqx", network)

    centres = np.arange(25.0, 250.0, 10.0)
    for cls, (sample,) in GROUPS.items():
        if cls == "QCD":
            fail = np.full(len(centres), 150)
            passed = np.round(18 * np.exp((centres - 135.0) / 400.0)).astype(int)
            weight = 1.0
        elif cls == "VVV":
            fail = np.full(len(centres), 3)
            passed = 3 + np.round(34 * np.exp(-0.5 * ((centres - 85.0) / 10.0) ** 2)).astype(int)
            weight = 0.2
        else:
            fail = np.full(len(centres), 44)
            passed = np.full(len(centres), 18)
            weight = 0.3
        mass = np.concatenate([np.repeat(centres, fail), np.repeat(centres, passed)])
        feature = np.concatenate([-np.linspace(0.8, 1.2, fail.sum()), np.linspace(0.8, 1.2, passed.sum())])
        for shift, variant in enumerate(["nominal", *JETS] if cls != "QCD" else ["nominal"]):
            path = directory / "skims" / sample / CATEGORY / variant / "part.parquet"
            path.parent.mkdir(parents=True)
            events = {"event": np.arange(len(mass)), "x": feature, "m": mass,
                      "weight": np.full(len(mass), weight * (1.0 + 0.001 * shift))}
            if cls != "QCD" and variant == "nominal":
                events["weight_pileup_up"] = np.full(len(mass), 1.01)
                events["weight_pileup_down"] = np.full(len(mass), 0.99)
                for name, members in THEORY_SETS:
                    if name == "LHEPdfWeightAlphaS" and cls == "VVV":
                        continue
                    for member in range(members):
                        events[f"{name}_{member}"] = np.full(len(mass), 1.0 + 0.0001 * member)
            pq.write_table(pa.table(events), path)
    return config


if __name__ == "__main__":
    path = fixture(Path(sys.argv[1]), Path(sys.argv[2]))
    result = run(StudyConfig.load(path), CATEGORY, batch_size=768)
    for regions in (result / "regions").glob("*/*.parquet"):
        out = pq.read_table(regions, columns=["event", "fold", "region"]).to_pydict()
        np.testing.assert_array_equal(np.asarray(out["event"]) % 3, out["fold"])
        assert set(out["region"]) == {0, 1}
    print(f"Completed synthetic streamed evaluation with fixture {path}")
