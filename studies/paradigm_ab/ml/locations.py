"""Locations of the Paradigm A/B study, without user-specific absolute paths.

The code locations follow from this file. The data and the outputs come from the environment:
- VVV_PARADIGM_AB:  study data directory (skims, arrays, models, templates, logs);
                    default ${VVV_WORK}/paradigm_ab (VVV_WORK: see vvv.paths)
- VVV_PY:           Python of the repository environment; default <repository>/.pixi/envs/default/bin/python
- VVV_ML_JAX_PY:    Python of the JAX environment;
                    default <repository>/../../envs/ml-jax/.pixi/envs/default/bin/python
Inputs of other productions (data file list, luminosity mask, reference task list) are read from
directories next to the study data directory.
"""

import os
from pathlib import Path
import sys

ML_DIR = Path(__file__).resolve().parent
CODE_DIR = ML_DIR.parent
SKIM_DIR = CODE_DIR / "skim"
REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vvv.paths import environment  # noqa: E402

_ENV = environment()
LEGACY_DIR = Path(_ENV["VVV_LEGACY"])
DATA_DIR = Path(os.environ.get("VVV_PARADIGM_AB", f"{_ENV['VVV_WORK']}/paradigm_ab"))
DATA_V6_DIR = DATA_DIR.parent / "20261201_data_v6_skim"
REF_TASKS_JSON = DATA_DIR.parent / "20261123_diffopt_prod" / "tasks.json"

VVV_PY = Path(os.environ.get("VVV_PY", REPO / ".pixi/envs/default/bin/python"))
ML_JAX_PY = Path(os.environ.get("VVV_ML_JAX_PY", REPO.parents[1] / "envs/ml-jax/.pixi/envs/default/bin/python"))
