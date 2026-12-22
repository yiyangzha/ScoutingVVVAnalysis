"""Build task manifests for the reusable v26 Hadronic Paradigm A vs B Re-Skim.

Selects all 98 MC samples (HT >= 400 QCD + Signal + Top + VV + VJets) and 10% uniformly
spaced 2024G_UParT_v6 real Data, matching ScoutingVVVAnalysis sample metadata and
excluding data_2024.excluded.json bad LFNs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

_ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from locations import DATA_DIR, DATA_V6_DIR, REF_TASKS_JSON, REPO  # noqa: E402
from vvv import samples as vvv_samples  # noqa: E402

FILELIST_DIR = REPO / "data" / "filelists"
META_DIR = REPO / "metadata"
REF_TASKS_98 = REF_TASKS_JSON
DATA_FILELIST = DATA_V6_DIR / "filelist_2024G_UParT_v6.json"
DATA_EXCLUDED = FILELIST_DIR / "data_2024.excluded.json"
OUT_DIR = DATA_DIR / "skim"

HAD_MET_VV_SAMPLES = {
    "WWto4Q_powheg",
    "WWtoLNu2Q_powheg",
    "WZto4Q",
    "WZtoLNu2Q_powheg",
    "WZto2Nu2Q_powheg",
    "ZZto4Q",
    "ZZto2Nu2Q_powheg",
}

LOW_HT_PREFIXES = (
    "dy_h40to70_",
    "dy_h70to100_",
    "dy_h100to400_",
    "wjets_h100to400",
    "wlnu_h40to100_",
    "wlnu_h100to400_",
    "zjets_h100to400",
)


def _spaced_files(files: list[str], n: int) -> list[str]:
    if n >= len(files):
        return list(files)
    idx = np.linspace(0, len(files) - 1, n, dtype=int)
    return [files[int(i)] for i in idx]


def _chunk_list(items: list[str], chunk_size: int) -> list[list[str]]:
    if not items:
        return []
    n_chunks = max(1, math.ceil(len(items) / chunk_size))
    # Split as evenly as possible
    return [arr.tolist() for arr in np.array_split(np.array(items, dtype=object), n_chunks)]


def _choose_mc_policy(sample: str, pclass: str, n_total: int, has_theory: bool) -> tuple[int, int, bool, bool]:
    """Return (n_files_target, chunk_size, run_jet_variations, save_theory)."""
    if pclass in ("VVV", "VH"):
        return n_total, 30, True, has_theory
    if pclass == "QCD":
        n_tgt = min(n_total, max(30, int(round(0.30 * n_total))))
        return n_tgt, 35, False, False
    if pclass == "Top":
        n_tgt = min(n_total, max(25, int(round(0.30 * n_total))))
        return n_tgt, 35, True, has_theory
    if pclass == "VV":
        if sample in HAD_MET_VV_SAMPLES:
            n_tgt = min(n_total, min(350, max(25, int(round(0.30 * n_total)))))
        else:
            n_tgt = min(n_total, 20)
        return n_tgt, 35, True, has_theory
    if pclass == "VJets":
        if any(sample.startswith(pfx) for pfx in LOW_HT_PREFIXES):
            n_tgt = min(n_total, 15)
        else:
            n_tgt = min(n_total, min(120, max(20, int(round(0.20 * n_total)))))
        return n_tgt, 40, True, has_theory
    raise ValueError(f"Unexpected process_class {pclass!r} for {sample}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat_map = vvv_samples.load_samples()
    ref_payload = json.loads(REF_TASKS_98.read_text())
    samples_98 = sorted({t["sample"] for t in ref_payload["tasks"]})
    assert "qcd_ht200to400" not in samples_98
    assert len(samples_98) == 98, f"Expected 98 MC samples, got {len(samples_98)}"

    tasks: list[dict] = []
    summary_by_class: dict[str, dict] = {}

    for sample in samples_98:
        info = cat_map[sample]
        pclass = str(info.process_class)
        meta_path = META_DIR / f"{sample}.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing official sample metadata: {meta_path}")
        fl_path = FILELIST_DIR / f"{sample}.json"
        files_all = list(json.loads(fl_path.read_text())["files"])

        n_tgt, chunk_sz, run_jvars, save_th = _choose_mc_policy(
            sample, pclass, len(files_all), bool(info.has_theory_weights)
        )
        chosen = _spaced_files(files_all, n_tgt)
        chunks = _chunk_list(chosen, chunk_sz)

        st = summary_by_class.setdefault(pclass, {"samples": 0, "files_all": 0, "files_chosen": 0, "tasks": 0})
        st["samples"] += 1
        st["files_all"] += len(files_all)
        st["files_chosen"] += len(chosen)
        st["tasks"] += len(chunks)

        for c_idx, c_files in enumerate(chunks):
            tasks.append(
                {
                    "task_id": len(tasks),
                    "kind": "mc",
                    "sample": sample,
                    "process_class": pclass,
                    "chunk_idx": c_idx,
                    "n_chunks_sample": len(chunks),
                    "n_files_sample_all": len(files_all),
                    "n_files_sample_chosen": len(chosen),
                    "n_files_task": len(c_files),
                    "run_jet_variations": run_jvars,
                    "save_theory": save_th,
                    "files": c_files,
                }
            )

    # Real Data: 10% evenly spaced from 2024G_UParT_v6 excluding data_2024.excluded.json
    excluded = set()
    if DATA_EXCLUDED.is_file():
        raw_ex = json.loads(DATA_EXCLUDED.read_text())
        if isinstance(raw_ex, dict):
            excluded = set(raw_ex.get("files", []))
        elif isinstance(raw_ex, list):
            excluded = set(raw_ex)

    data_all = [f for f in json.loads(DATA_FILELIST.read_text())["files"] if f not in excluded]
    n_data_target = 6620
    data_chosen = _spaced_files(data_all, n_data_target)
    data_chunks = _chunk_list(data_chosen, 250)

    summary_by_class["Data"] = {
        "samples": 1,
        "files_all": len(data_all),
        "files_chosen": len(data_chosen),
        "tasks": len(data_chunks),
    }

    for c_idx, c_files in enumerate(data_chunks):
        tasks.append(
            {
                "task_id": len(tasks),
                "kind": "data",
                "sample": "2024G_UParT_v6",
                "process_class": "Data",
                "chunk_idx": c_idx,
                "n_chunks_sample": len(data_chunks),
                "n_files_sample_all": len(data_all),
                "n_files_sample_chosen": len(data_chosen),
                "n_files_task": len(c_files),
                "run_jet_variations": False,
                "save_theory": False,
                "files": c_files,
            }
        )

    full_payload = {
        "version": "v26_paradigm_ab",
        "n_tasks": len(tasks),
        "summary_by_class": summary_by_class,
        "tasks": tasks,
    }
    full_path = OUT_DIR / "tasks_v26.json"
    full_path.write_text(json.dumps(full_payload, indent=2))

    # Build 3-task Pilot manifest: www (2 files w/ jvars+theory), qcd_ht800to1000 (2 files nominal), data (8 files)
    def _find_first(sample_name: str) -> dict:
        for t in tasks:
            if t["sample"] == sample_name:
                return dict(t)
        raise KeyError(sample_name)

    t_sig = _find_first("www")
    t_sig["task_id"] = 0
    t_sig["chunk_idx"] = 0
    t_sig["n_chunks_sample"] = 1
    t_sig["files"] = t_sig["files"][:2]
    t_sig["n_files_task"] = len(t_sig["files"])

    t_qcd = _find_first("qcd_ht800to1000")
    t_qcd["task_id"] = 1
    t_qcd["chunk_idx"] = 0
    t_qcd["n_chunks_sample"] = 1
    t_qcd["files"] = t_qcd["files"][:2]
    t_qcd["n_files_task"] = len(t_qcd["files"])

    t_dat = _find_first("2024G_UParT_v6")
    t_dat["task_id"] = 2
    t_dat["chunk_idx"] = 0
    t_dat["n_chunks_sample"] = 1
    t_dat["files"] = t_dat["files"][:8]
    t_dat["n_files_task"] = len(t_dat["files"])

    pilot_payload = {
        "version": "v26_paradigm_ab_pilot",
        "n_tasks": 3,
        "tasks": [t_sig, t_qcd, t_dat],
    }
    pilot_path = OUT_DIR / "tasks_v26_pilot.json"
    pilot_path.write_text(json.dumps(pilot_payload, indent=2))

    print(f"Wrote {full_path} ({len(tasks)} tasks) and {pilot_path} (3 tasks)")
    print(json.dumps(summary_by_class, indent=2))


if __name__ == "__main__":
    main()
