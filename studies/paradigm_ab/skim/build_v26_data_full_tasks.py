"""Build task manifest for ALL 66,228 files of 2024G_UParT_v6 Data (Requirement 4'a).

Keeps the 27 exact 10% production Data chunks (6,620 files from skim/tasks_v26.json
tasks 217..243) as tasks 0..26 so the 10% subset audit comparison is 1-to-1 by task,
and chunks the remaining 59,608 files into tasks 27..269 (270 tasks total, ~245 files/task).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

_ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from locations import DATA_DIR, DATA_V6_DIR, REPO  # noqa: E402

DATA_FILELIST = DATA_V6_DIR / "filelist_2024G_UParT_v6.json"
DATA_EXCLUDED = REPO / "data" / "filelists" / "data_2024.excluded.json"
TASKS_10PCT = DATA_DIR / "skim" / "tasks_v26.json"
OUT_PATH = DATA_DIR / "skim" / "tasks_v26_data_full.json"


def _chunk_even(items: list[str], n_chunks: int) -> list[list[str]]:
    return [arr.tolist() for arr in np.array_split(np.array(items, dtype=object), n_chunks)]


def main() -> None:
    excluded: set[str] = set()
    if DATA_EXCLUDED.is_file():
        raw_ex = json.loads(DATA_EXCLUDED.read_text())
        if isinstance(raw_ex, dict):
            excluded = set(raw_ex.get("files", []))
        elif isinstance(raw_ex, list):
            excluded = set(raw_ex)

    data_all = [f for f in json.loads(DATA_FILELIST.read_text())["files"] if f not in excluded]
    assert len(data_all) == 66228, f"Expected 66228 files, got {len(data_all)}"
    data_all_set = set(data_all)
    assert len(data_all_set) == 66228, f"Duplicate LFNs in source filelist: {len(data_all_set)}"

    sorted_lfns_sha256 = hashlib.sha256("\n".join(sorted(data_all)).encode("utf-8")).hexdigest()

    v26_tasks = json.loads(TASKS_10PCT.read_text())["tasks"]
    data_10pct_tasks = [t for t in v26_tasks if t["kind"] == "data"]
    assert len(data_10pct_tasks) == 27, f"Expected 27 10% Data tasks, got {len(data_10pct_tasks)}"
    subset_10pct_files = [f for t in data_10pct_tasks for f in t["files"]]
    subset_10pct_set = set(subset_10pct_files)
    assert len(subset_10pct_files) == 6620 and len(subset_10pct_set) == 6620
    assert subset_10pct_set <= data_all_set, "10% Data files are not a strict subset of 66,228 files!"

    remaining = [f for f in data_all if f not in subset_10pct_set]
    assert len(remaining) == 66228 - 6620

    rem_chunks = _chunk_even(remaining, 243)
    all_chunks = [list(t["files"]) for t in data_10pct_tasks] + rem_chunks
    n_chunks = len(all_chunks)
    assert n_chunks == 270

    tasks: list[dict] = []
    for idx, c_files in enumerate(all_chunks):
        is_sub = idx < 27
        tasks.append(
            {
                "task_id": idx,
                "kind": "data",
                "sample": "2024G_UParT_v6",
                "process_class": "Data",
                "chunk_idx": idx,
                "n_chunks_sample": n_chunks,
                "n_files_sample_all": len(data_all),
                "n_files_sample_chosen": len(data_all),
                "n_files_task": len(c_files),
                "run_jet_variations": False,
                "save_theory": False,
                "is_subset_10pct": is_sub,
                "source_10pct_task_id": int(data_10pct_tasks[idx]["task_id"]) if is_sub else None,
                "files": c_files,
            }
        )

    flat = [f for t in tasks for f in t["files"]]
    assert len(flat) == 66228 and len(set(flat)) == 66228 and set(flat) == data_all_set

    payload = {
        "version": "v26_data_full_2024G",
        "n_tasks": n_chunks,
        "n_files_total": len(flat),
        "sorted_lfns_sha256": sorted_lfns_sha256,
        "n_subset_10pct_verified": len(subset_10pct_files),
        "subset_10pct_task_ids": list(range(27)),
        "summary_by_class": {
            "Data": {
                "samples": 1,
                "files_all": len(data_all),
                "files_chosen": len(data_all),
                "tasks": n_chunks,
            }
        },
        "tasks": tasks,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(
        f"Wrote {OUT_PATH}: n_tasks={n_chunks}, n_files_total={len(flat)}, "
        f"files_per_task=[{min(len(c) for c in all_chunks)}..{max(len(c) for c in all_chunks)}], "
        f"sha256={sorted_lfns_sha256}",
        flush=True,
    )


if __name__ == "__main__":
    main()
