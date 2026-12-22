"""Check event-specific and legacy sample-specific second moments."""

import json
from pathlib import Path
import sys

import numpy as np

from vvv_diffopt import data, train


def main(output):
    location = output / "arrays" / "train" / "category"
    location.mkdir(parents=True)
    meta = {"configurations": ["nominal", "jes_up"], "event_prescale_configurations": ["nominal"],
            "samples": ["qcd", "signal"], "summary": {"jes_up": {"signal": {"prescale": 3}}}}
    (location / "meta.json").write_text(json.dumps(meta))
    np.savez(location / "nominal.npz", w=[2., 20., -3.], fold=[1, 2, 1], sample=[0, 0, 1],
             prescale=np.asarray([1, 10, 1], dtype=np.uint32))
    np.savez(location / "jes_up.npz", w=[9.], fold=[1], sample=[1])
    cfg = data.StudyConfig(output / "config.json", {"output_dir": str(output)})
    _, archives = data.load(cfg, "category", "train", fields=("w", "w2", "fold"))
    np.testing.assert_array_equal(archives["nominal"]["w2"], [4., 40., 9.])
    np.testing.assert_array_equal(archives["jes_up"]["w2"], [27.])
    fold = train.select(archives["nominal"], [1], 5)
    np.testing.assert_array_equal(fold["w"], [10., -15.])
    np.testing.assert_array_equal(fold["w2"], [20., 45.])
    _, everything = data.load(cfg, "category", "train")
    np.testing.assert_array_equal(everything["nominal"]["w2"], archives["nominal"]["w2"])
    print("Verified event and sample prescales and one-time fold exposure for both physical moments.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
