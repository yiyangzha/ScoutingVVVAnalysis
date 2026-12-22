"""Check the aggregate systematic ratio for a sample entering only under a jet variation."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vvv.stats import datacards
from vvv_diffopt.combine_inputs import systematic_inputs
from vvv_diffopt.data import StudyConfig


def test_jet_migration_with_zero_nominal():
    cfg = StudyConfig(Path("test"), {"mass": {"window": [50, 150]}, "min_region_events": 1})
    meta = {"category": "boosted3", "samples": ["base", "migrated"], "sample_class": {
        "base": "VJets", "migrated": "VJets"}, "process_of_class": {"VJets": "vjets"},
        "configurations": ["nominal", "jes_up", "jes_down"], "ratio_order": [], "sr_ids": [1],
        "lumi_fb": 1.0, "edges": [50, 150]}
    sums = np.zeros((2, 3, 2, 1))
    sums[0] = 10.0
    sums[1, 1, 1, 0] = 1.0
    catalogue = {sample: SimpleNamespace(has_theory_weights=False) for sample in meta["samples"]}
    payload = systematic_inputs(cfg, meta, {"sums": sums, "sumw2": sums}, "123456789abcd",
                                catalogue, ["jes"])["jes"]
    migrated = payload["migrated"]["boosted3"]
    assert migrated["ratios_available"] is False
    assert migrated["regions"]["1"]["yield"] == 0.0
    assert migrated["regions"]["1"]["yield_jes_up"] == 1.0
    spec = next(spec for spec in datacards.RATIO_SPECS if spec.nuisance == "jes")
    combined = datacards.load_syst_sums(payload, spec, "test")
    kappa = datacards.process_kappa(spec, combined, "boosted3", "V+jets", meta["samples"], catalogue,
                                   {"base": 10., "migrated": 0.}.get, 10., "window", 1, 0,
                                   datacards.FallbackCount())
    assert kappa.active and kappa.up == 1.1 and kappa.down == 1.0


if __name__ == "__main__":
    test_jet_migration_with_zero_nominal()
    print("Jet migration contributes to the merged Combine systematic ratio")
