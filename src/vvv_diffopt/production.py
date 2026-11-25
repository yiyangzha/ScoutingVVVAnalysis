"""Study MC production: fit-region skims of the hadronic categories with the unchanged AnalysisProcessor.

Runs in the repository's pixi environment (coffea; no JAX), from a frozen worktree:

    PYTHONPATH=src pixi run --frozen python -m vvv_diffopt.production plan CONFIG --tasks TASKS
    PYTHONPATH=src pixi run --frozen python -m vvv_diffopt.production run-task CONFIG --tasks TASKS --index I \
        --tmp-dir /tmp/$USER/<job> --output-dir OUT [--workers N]
    PYTHONPATH=src pixi run --frozen python -m vvv_diffopt.production status CONFIG --tasks TASKS --output-dir OUT

CONFIG (configs/diffopt/production.json): training_config (its category thresholds are the skim cut, as
`vvv run --skim-cut`), exclude_samples, categories (the categories kept on the output disk),
nominal_only_classes (samples of these classes get the nominal skim only, without theory columns), lumi_fb,
events_per_task {full, nominal}, chunksize, redirector, xrootd_timeout.

plan: one task per range of files of a sample, sized by the sample's mean events per file (metadata) so
that a task holds about events_per_task[mode] events; mode "full" (nominal + the eight jet variations
of AnalysisConfig, theory-weight columns) or "nominal" (nominal_only_classes). Writes TASKS (JSON).

run-task: processes the files of task I (data/filelists/<sample>.json through the configured redirector,
minus data/filelists/<sample>.excluded.json, as `vvv run`; no file may fail) with the skims written per
chunk to the node-local --tmp-dir; then, for every kept category and configuration, merges the chunk
files into OUT/<sample>/<category>/<configuration>/files_<start>_<stop>.parquet (write-then-rename),
checks the rows (merged = sum of the chunk files; nominal = the cutflow's <category>_skim count), writes
the task record OUT/<sample>/_tasks/files_<start>_<stop>.json (files, excluded files, cutflow, rows,
provenance) and deletes its own --tmp-dir. A task with a record is skipped; a failed task keeps its
--tmp-dir and writes no record.

status: tasks with and without a record, rows per category; writes the indices of the missing tasks to
<TASKS stem>.missing.txt.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MERGE_BATCH_ROWS = 65536


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    training = REPO / cfg["training_config"] if not Path(cfg["training_config"]).is_absolute() else Path(cfg["training_config"])
    cfg["_training_path"] = str(training)
    cfg["_training"] = json.loads(training.read_text())
    cfg["_path"] = str(Path(path).resolve())
    return cfg


def study_samples(cfg):
    """{sample: class} of the training config's class groups, without exclude_samples."""
    return {s: cls for cls, members in cfg["_training"]["class_groups"].items() for s in members
            if s not in cfg["exclude_samples"]}


# --------------------------------------------------------------------------- plan


def plan(cfg, tasks_path):
    from vvv.cli import FILELIST_DIR, METADATA_DIR

    tasks = []
    for sample, cls in sorted(study_samples(cfg).items()):
        files = json.loads((FILELIST_DIR / f"{sample}.json").read_text())["files"]
        meta = json.loads((METADATA_DIR / f"{sample}.json").read_text())
        mode = "nominal" if cls in cfg["nominal_only_classes"] else "full"
        per_file = meta["n_events"] / max(len(files), 1)
        n_tasks = max(1, math.ceil(meta["n_events"] / cfg["events_per_task"][mode]))
        size = math.ceil(len(files) / n_tasks)
        for start in range(0, len(files), size):
            stop = min(start + size, len(files))
            tasks.append({"sample": sample, "class": cls, "mode": mode, "start": start, "stop": stop,
                          "n_files": len(files), "events_estimate": round(per_file * (stop - start))})
    record = {"config": cfg["_path"], "config_sha256": _sha256(cfg["_path"]), "written": _now(), "tasks": tasks}
    Path(tasks_path).write_text(json.dumps(record, indent=1))
    by_mode = {m: [t for t in tasks if t["mode"] == m] for m in ("full", "nominal")}
    for m, ts in by_mode.items():
        print(f"{m}: {len(ts)} tasks, {sum(t['stop'] - t['start'] for t in ts)} files, "
              f"{sum(t['events_estimate'] for t in ts) / 1e9:.3f}e9 events")
    print(f"wrote {tasks_path}: {len(tasks)} tasks")


# --------------------------------------------------------------------------- run one task


def _task_name(task):
    return f"files_{task['start']:05d}_{task['stop']:05d}"


def _git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as err:
        raise RuntimeError(f"cannot read the commit of {REPO}: {err}") from err


def _merge(chunk_dir, target):
    """Concatenate the chunk Parquet files of one (category, configuration) into target; returns
    (rows of the chunk files, rows written)."""
    import pyarrow.parquet as pq

    files = sorted(chunk_dir.glob("*.parquet"))
    schema = pq.read_schema(files[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    tmp = target.parent / f".{target.name}.tmp"
    n_chunks = 0
    with tmp.open("xb") as output, pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for path in files:
            with pq.ParquetFile(path) as parquet:
                if not parquet.schema_arrow.equals(schema):
                    raise ValueError(f"{path}: chunk schema differs from {files[0]}")
                n_chunks += parquet.metadata.num_rows
                for batch in parquet.iter_batches(batch_size=MERGE_BATCH_ROWS):
                    writer.write_batch(batch)
    n_written = pq.ParquetFile(tmp).metadata.num_rows
    if n_chunks != n_written:
        raise RuntimeError(f"{tmp}: wrote {n_written} rows from {n_chunks} input rows")
    os.replace(tmp, target)
    return n_chunks, n_written


def run_task(cfg, tasks_path, index, tmp_dir, output_dir, workers):
    from coffea import processor

    from vvv.cli import METADATA_DIR, _drop_excluded, _executor, _load_filelist
    from vvv.config import DEFAULT
    from vvv.processors.analysis import AnalysisProcessor
    from vvv.samples import load_samples
    from vvv.schema import VVVScoutingSchema

    tasks = json.loads(Path(tasks_path).read_text())["tasks"]
    task = tasks[index]
    sample, mode = task["sample"], task["mode"]
    name = _task_name(task)
    output_dir = Path(output_dir)
    record_path = output_dir / sample / "_tasks" / f"{name}.json"
    if record_path.exists():
        print(f"task {index} ({sample} {name}): record exists, skipped")
        return 0
    started = _now()
    commit = _git_commit()
    files = _load_filelist(sample, cfg["redirector"])[task["start"]:task["stop"]]
    if len(files) != task["stop"] - task["start"]:
        raise RuntimeError(f"{sample}: file list shorter than the task range {task['start']}:{task['stop']}")
    files, dropped = _drop_excluded(sample, files)

    catalogue = load_samples()
    meta = {sample: json.loads((METADATA_DIR / f"{sample}.json").read_text())}
    full = mode == "full"
    skim_cut = {c: v["thresholds"] for c, v in cfg["_training"]["categories"].items()}
    tmp_dir = Path(tmp_dir)
    skim_tmp = tmp_dir / "skims"
    proc = AnalysisProcessor(DEFAULT, catalogue, meta, cfg["lumi_fb"], skim_dir=skim_tmp, skim_variations=full,
                             skim_theory=full, skim_cut=skim_cut, jet_variations=True, stream_variations=True)
    # No skipbadfiles: a skim has to cover every file of its range (the normalisation assumes all files).
    runner = processor.Runner(executor=_executor(workers, False), schema=VVVScoutingSchema,
                              chunksize=cfg["chunksize"], xrootdtimeout=cfg["xrootd_timeout"])
    print(f"task {index}: {sample} {mode} files {task['start']}:{task['stop']} ({len(files)} read, {len(dropped)} "
          f"excluded), tmp {tmp_dir}, start {started}", flush=True)
    out = runner({sample: {"files": {f: "Events" for f in files}}}, proc, treename="Events")
    cutflow = out["cutflow"][sample]
    print(f"task {index}: cutflow {json.dumps(cutflow)}", flush=True)

    configurations = ("nominal",) + (tuple(DEFAULT.jet_variations) if full else ())
    rows, problems = {}, []
    for category in cfg["categories"]:
        for conf in configurations:
            chunk_dir = skim_tmp / sample / category / conf
            target = output_dir / sample / category / conf / f"{name}.parquet"
            if not chunk_dir.is_dir() or not any(chunk_dir.glob("*.parquet")):
                rows[f"{category}/{conf}"] = 0
                if conf == "nominal" and cutflow.get(f"{category}_skim", 0):
                    problems.append(f"{category}/{conf}: no chunk files but cutflow {category}_skim = "
                                    f"{cutflow[f'{category}_skim']}")
                continue
            n_chunks, n_written = _merge(chunk_dir, target)
            rows[f"{category}/{conf}"] = n_written
            if n_written != n_chunks:
                problems.append(f"{category}/{conf}: {n_written} rows written, {n_chunks} in the chunk files")
            if conf == "nominal" and n_written != cutflow.get(f"{category}_skim", 0):
                problems.append(f"{category}/{conf}: {n_written} rows, cutflow {category}_skim = "
                                f"{cutflow.get(f'{category}_skim', 0)}")
    if problems:
        raise RuntimeError("row check failed:\n  " + "\n  ".join(problems))

    record = {
        "task_index": index, "sample": sample, "class": task["class"], "mode": mode,
        "files_range": [task["start"], task["stop"]], "files": files, "excluded_files": dropped,
        "configurations": list(configurations), "categories": cfg["categories"], "rows": rows,
        "cutflow": cutflow, "rho_failures": out["rho_failures"].get(sample, 0),
        "rho_consensus": out["rho_consensus"].get(sample, 0), "lumi_fb": cfg["lumi_fb"],
        "chunksize": cfg["chunksize"], "commit": commit, "config": cfg["_path"], "config_sha256": _sha256(cfg["_path"]),
        "stream_variations": True, "merge_batch_rows": MERGE_BATCH_ROWS,
        "training_config_sha256": _sha256(cfg["_training_path"]),
        "jms_jmr_sha256": _sha256(DEFAULT.jets.jms_jmr_file), "host": socket.getfqdn(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "started": started, "finished": _now(),
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = record_path.parent / f".{record_path.name}.tmp"
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, record_path)
    shutil.rmtree(tmp_dir)  # the task's own node-local intermediates, after the row check
    print(f"task {index}: rows {json.dumps(rows)}; record {record_path}; removed {tmp_dir}", flush=True)
    return 0


# --------------------------------------------------------------------------- status


def status(cfg, tasks_path, output_dir):
    tasks = json.loads(Path(tasks_path).read_text())["tasks"]
    missing, rows = [], {}
    for i, task in enumerate(tasks):
        path = Path(output_dir) / task["sample"] / "_tasks" / f"{_task_name(task)}.json"
        if not path.exists():
            missing.append(i)
            continue
        for key, n in json.loads(path.read_text())["rows"].items():
            if key.endswith("/nominal"):
                rows[key.split("/")[0]] = rows.get(key.split("/")[0], 0) + n
    print(f"{len(tasks) - len(missing)} of {len(tasks)} tasks done; nominal rows {json.dumps(rows)}")
    out = Path(tasks_path).with_suffix(".missing.txt")
    out.write_text("".join(f"{i}\n" for i in missing))
    print(f"wrote {out}: {len(missing)} missing task indices")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "run-task", "status"):
        s = sub.add_parser(name)
        s.add_argument("config")
        s.add_argument("--tasks", required=True)
        if name == "run-task":
            s.add_argument("--index", type=int, required=True)
            s.add_argument("--tmp-dir", required=True)
            s.add_argument("--workers", type=int, default=8)
        if name in ("run-task", "status"):
            s.add_argument("--output-dir", required=True)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "plan":
        plan(cfg, args.tasks)
    elif args.command == "run-task":
        return run_task(cfg, args.tasks, args.index, args.tmp_dir, args.output_dir, args.workers)
    else:
        status(cfg, args.tasks, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
