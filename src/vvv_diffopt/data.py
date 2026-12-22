"""Training and evaluation arrays of the study from the fit-region skims.

The skims are those of `vvv run --skim-dir --skim-cut <training config>` (with --skim-variations and
--skim-theory for the full study): <skim_dir>/<sample>/<category>/<configuration>/*.parquet (any depth
below <configuration>). For every hadronic category this writes one .npz per configuration with, per
event: the classifier features (as stored), the msoftdrop_1 bin, the stored weight times the
subsampling prescale, the process and class indices, the sample index, the fold
(event % kfold) and, for the nominal, the pileup and theory weight ratios.

Subsampling (training arrays only): a sample whose category holds more than max_events_per_sample
events keeps 1 in P of them, chosen by a hash of the event number (the same events in the nominal
and in every jet variation), with the weights x P. The per-sample prescales in meta.json also let
training recover the corresponding full-sample MC second moments P x weight^2. Evaluation keeps every event.
"""

import gc
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from vvv_diffopt.production import _task_name

PROCESS_INDEX = {"signal": 0, "top": 1, "vv": 2, "vjets": 3, "qcd": 4}
SENTINEL = -990.0
# theory members as written by vvv run --skim-theory (name, members); the alpha_s pair is absent for
# PDF sets without it (the nominal is used then, as in vvv.stats.datacards)
THEORY_SETS = (("LHEPdfWeight", 101), ("LHEPdfWeightAlphaS", 2), ("LHEScaleWeight", 9), ("PSWeight", 4))
N_THEORY = sum(n for _, n in THEORY_SETS)


def splitmix64(x):
    """The splitmix64 mixer (as vvv.corrections.jets): a deterministic hash of uint64 values."""
    z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@dataclass
class StudyConfig:
    path: Path
    raw: dict

    @classmethod
    def load(cls, path):
        path = Path(path)
        raw = json.loads(path.read_text())
        variations = raw.get("jet_variations", [])
        pairs = list(zip(variations[::2], variations[1::2]))
        if len(variations) % 2 or any(not up.endswith("_up") or down != f"{up[:-3]}_down" for up, down in pairs):
            raise ValueError(f"{path}: jet_variations must contain ordered up/down pairs")
        nuisances = set(raw.get("nuisances", []))
        missing = (nuisances & {"jes", "jer", "jms", "jmr"}) - {up[:-3] for up, _ in pairs}
        if missing:
            raise ValueError(f"{path}: enabled jet nuisances without input variations: {', '.join(sorted(missing))}")
        if any(name.startswith("theory_") for name in nuisances) and not raw.get("theory"):
            raise ValueError(f"{path}: enabled theory nuisances require theory inputs")
        if "mcnorm" in nuisances and (not raw.get("smooth_vv") or "autoMCStats" not in nuisances):
            raise ValueError(f"{path}: mcnorm requires VV smoothing and autoMCStats")
        return cls(path, raw)

    def __getitem__(self, key):
        return self.raw[key]

    def get(self, key, default=None):
        return self.raw.get(key, default)

    @property
    def repo(self):
        return Path(__file__).resolve().parents[2]

    def resolve(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.repo / p

    @property
    def training(self):
        return json.loads(self.resolve(self["training_config"]).read_text())

    @property
    def output_dir(self):
        return Path(self["output_dir"])

    def evaluation_dir(self, category, fold=None):
        root = self.output_dir / "evaluation"
        return root / category if fold is None else root / f"fold{fold}" / category

    @property
    def edges(self):
        lo, hi = self["mass"]["range"]
        return np.arange(lo, hi + 0.5 * self["mass"]["width"], self["mass"]["width"])

    def samples(self):
        """{sample: class} of the training config's class groups, without the excluded samples."""
        out = {}
        for cls_name, members in self.training["class_groups"].items():
            for s in members:
                if s not in self["exclude_samples"]:
                    out[s] = cls_name
        return out

    def classifier_groups(self):
        """Refine background labels for the NN while keeping the original template grouping."""
        groups = self.training["class_groups"]
        splits = self.get("classifier_subclasses", {})
        invalid = set(splits) - (set(groups) - set(self["signal_classes"]))
        if invalid:
            raise ValueError(f"Cannot split classifier labels: {', '.join(sorted(invalid))}")
        result = {}
        used_names = set(groups)
        for name, samples in groups.items():
            if name not in splits:
                result[name] = samples
                continue
            subclasses = splits[name]
            members = [sample for subset in subclasses.values() for sample in subset]
            if len(subclasses) < 2 or not all(subclasses.values()) or sorted(members) != sorted(samples):
                raise ValueError(f"Classifier subclasses must partition all samples of {name}")
            if used_names.intersection(subclasses):
                raise ValueError(f"Classifier subclass names must be distinct: {name}")
            result.update(subclasses)
            used_names.update(subclasses)
        return result

    def classifier_sample_indices(self, archive_samples, groups):
        """Map each archived sample index to its configured supervised output index."""
        by_sample = {sample: index for index, members in enumerate(groups.values()) for sample in members}
        return np.asarray([by_sample[sample] for sample in archive_samples], dtype=np.int32)


def threshold_mask(columns, thresholds):
    """The category thresholds as vvv.ml.inference.threshold_mask (sentinels fail, open intervals)."""
    n = len(next(iter(columns.values())))
    mask = np.ones(n, dtype=bool)
    for branch, (lo, hi) in thresholds.items():
        col = np.asarray(columns[branch], dtype=np.float64)
        mask &= ~(col < SENTINEL)
        if lo is not None:
            mask &= col > lo
        if hi is not None:
            mask &= col < hi
    return mask


def _files(directory):
    return sorted(Path(directory).rglob("*.parquet")) if Path(directory).is_dir() else []


def sample_configurations(cfg, samples):
    """The nominal and enabled jet configurations available for each sample."""
    all_configurations = ["nominal", *cfg["jet_variations"]]
    processes = cfg["process_of_class"]
    return {sample: ["nominal"] if processes[cls] == "qcd" else all_configurations
            for sample, cls in samples.items()}


def production_files(cfg, category, samples, sample_configurations):
    """Resolve one category's Parquet inputs against the completed production task records."""
    root = Path(cfg["skim_dir"])
    table_path = cfg.resolve(cfg["production_tasks"])
    table = json.loads(table_path.read_text())
    training_hash = hashlib.sha256(cfg.resolve(cfg["training_config"]).read_bytes()).hexdigest()
    files = {(sample, conf): [] for sample in samples for conf in sample_configurations[sample]}
    expected = {key: set() for key in files}
    nominal_rows = dict.fromkeys(samples, 0)
    covered = set()
    for index, task in enumerate(table["tasks"]):
        sample = task["sample"]
        if sample not in samples:
            continue
        covered.add(sample)
        stem = _task_name(task)
        sample_dir = root / sample
        record_path = sample_dir / "_tasks" / f"{stem}.json"
        if not record_path.is_file():
            raise RuntimeError(f"Production task {index} is incomplete: missing {record_path}")
        record = json.loads(record_path.read_text())
        provenance = {"task_index": index, "sample": sample, "mode": task["mode"],
                      "files_range": [task["start"], task["stop"]], "config_sha256": table["config_sha256"],
                      "training_config_sha256": training_hash}
        if "lumi_fb" in cfg.raw:
            provenance["lumi_fb"] = cfg["lumi_fb"]
        for key, value in provenance.items():
            if record.get(key) != value:
                raise RuntimeError(f"{record_path}: inconsistent {key} for production task {index}")
        for conf in sample_configurations[sample]:
            key = f"{category}/{conf}"
            n_rows = record["rows"].get(key)
            if type(n_rows) is not int or n_rows < 0:
                raise RuntimeError(f"{record_path}: missing or invalid recorded row count for {key}")
            path = sample_dir / key / f"{stem}.parquet"
            expected[sample, conf].add(path)
            if path.is_file():
                if pq.ParquetFile(path).metadata.num_rows != n_rows:
                    raise RuntimeError(f"{path}: row count disagrees with production task {index}")
            elif n_rows:
                raise RuntimeError(f"{path}: production task {index} records {n_rows} rows but the file is missing")
            if n_rows:
                files[sample, conf].append(path)
            if conf == "nominal":
                nominal_rows[sample] += n_rows
    missing = sorted(set(samples) - covered)
    if missing:
        raise RuntimeError(f"{table_path}: samples without production tasks: {', '.join(missing)}")
    for (sample, conf), paths in expected.items():
        extra = set(_files(root / sample / category / conf)) - paths
        if extra:
            raise RuntimeError(f"Parquet file has no production task: {min(extra)}")
    return files, nominal_rows


def _theory_columns(names):
    """The theory column names in THEORY_SETS order, a missing alpha_s pair mapped to None (the
    nominal); None for a sample without theory weights (it gets no theory rows)."""
    if not any(c.startswith(tuple(p for p, _ in THEORY_SETS)) for c in names):
        return None
    out = []
    for prefix, n in THEORY_SETS:
        cols = [f"{prefix}_{m}" for m in range(n)]
        present = [c in names for c in cols]
        if all(present):
            out += cols
        elif prefix == "LHEPdfWeightAlphaS" and not any(present):
            out += [None] * n
        else:
            raise RuntimeError(f"theory set {prefix}: columns incomplete ({sum(present)} of {n})")
    return out


def iter_category(cfg, category, configuration, sample, prescale, with_ratios, files=None, batch_size=None):
    """Yield selected events and available theory columns from one sample and configuration."""
    tcfg = cfg.training["categories"][category]
    features = tcfg["features"]
    mass_branch = cfg["mass"]["branch"]
    thresholds = {k: v for k, v in tcfg["thresholds"].items() if k != mass_branch}
    edges = cfg.edges
    directory = Path(cfg["skim_dir"]) / sample / category / configuration
    files = _files(directory) if files is None else files
    theory_layout = None
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        cols = list(dict.fromkeys(["event", "weight", mass_branch] + features + list(thresholds)))
        ratio_cols = []
        if with_ratios:
            ratio_cols = ["weight_pileup_up", "weight_pileup_down"]
            if cfg["theory"]:
                theory = _theory_columns(names)
                if theory is None and cfg.get("production_tasks") is not None:
                    raise RuntimeError(f"{f}: a full production skim has no enabled theory columns")
                layout = tuple(theory) if theory is not None else ()
                if theory_layout is not None and layout != theory_layout:
                    raise RuntimeError(f"{directory}: inconsistent theory columns across files")
                theory_layout = layout
                ratio_cols += theory if theory is not None else [None] * N_THEORY
        missing = [c for c in cols + [c for c in ratio_cols if c] if c not in names]
        if missing:
            raise RuntimeError(f"{f}: missing columns {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        columns = cols + [c for c in ratio_cols if c]
        batches = pf.iter_batches(batch_size=batch_size, columns=columns) if batch_size else (pf.read(columns=columns),)
        for batch in batches:
            values = {name: batch[name].to_numpy(zero_copy_only=False) for name in columns}
            event = values["event"].astype(np.uint64)
            keep = np.ones(len(event), dtype=bool) if prescale == 1 else (splitmix64(event) % np.uint64(prescale)) == 0
            if thresholds:
                keep &= threshold_mask(values, thresholds)
            mass = values[mass_branch].astype(np.float64)
            mbin = np.searchsorted(edges, mass, side="right") - 1
            keep &= (mbin >= 0) & (mbin < len(edges) - 1)
            event = event[keep]
            out = {
                "X": np.stack([values[c][keep].astype(np.float32) for c in features], axis=1),
                "mass": mass[keep],
                "mbin": mbin[keep].astype(np.int16),
                "w": (values["weight"][keep] * prescale).astype(np.float64),
                "event": event,
                "fold": (event % np.uint64(cfg["kfold"])).astype(np.int8),
            }
            if with_ratios:
                r = [values[c][keep] if c else np.ones(len(event), np.float64) for c in ratio_cols]
                out["ratios"] = np.stack(r, axis=1)
            yield out, theory_layout


def read_category(cfg, category, configuration, sample, prescale, with_ratios, files=None):
    """Materialise the selected arrays for one sample and configuration for training."""
    out = {}
    for chunk, theory in iter_category(cfg, category, configuration, sample, prescale, with_ratios, files):
        chunk.pop("mass")
        if with_ratios:
            chunk["ratios"] = chunk["ratios"].astype(np.float32)
            chunk["has_theory"] = np.full(len(chunk["w"]), bool(theory), bool)
        for key, values in chunk.items():
            out.setdefault(key, []).append(values)
    return {k: np.concatenate(v) for k, v in out.items()} if out else None


def prescales(cfg, category, samples, nominal_rows=None):
    """Per sample: 1 in P events kept so that at most max_events_per_sample remain (by the nominal
    row count of the skim)."""
    cap = cfg["max_events_per_sample"]
    if not cap:
        return dict.fromkeys(samples, 1)
    out = {}
    for s in samples:
        n = nominal_rows[s] if nominal_rows is not None else sum(
            pq.ParquetFile(f).metadata.num_rows for f in _files(Path(cfg["skim_dir"]) / s / category / "nominal"))
        out[s] = max(1, math.ceil(n / cap))
    return out


def prepare(cfg, category, purpose, log=print):
    """Write <output_dir>/arrays/<purpose>/<category>/<configuration>.npz (purpose: train, subsampled; or
    eval, every event) and meta.json."""
    samples = cfg.samples()
    sample_names = sorted(samples)
    sample_index = {s: i for i, s in enumerate(sample_names)}
    class_names = list(cfg.training["class_groups"])
    proc_of_class = cfg["process_of_class"]
    configurations = ["nominal"] + list(cfg["jet_variations"])
    configurations_by_sample = sample_configurations(cfg, samples)
    inputs, nominal_rows = (None, None)
    if cfg.get("production_tasks") is not None:
        inputs, nominal_rows = production_files(cfg, category, samples, configurations_by_sample)
    out_dir = cfg.output_dir / "arrays" / purpose / category
    out_dir.mkdir(parents=True)
    pres = prescales(cfg, category, sample_names, nominal_rows) if purpose == "train" else dict.fromkeys(sample_names, 1)
    summary = {}
    for conf in configurations:
        parts = []
        for s in sample_names:
            proc = proc_of_class[samples[s]]
            if conf not in configurations_by_sample[s]:
                continue
            files = inputs[s, conf] if inputs is not None else None
            d = read_category(cfg, category, conf, s, pres[s], with_ratios=(conf == "nominal" and proc != "qcd"),
                              files=files)
            if d is None:
                if inputs is not None:
                    summary.setdefault(conf, {})[s] = {"events": 0, "prescale": pres[s], "sumw": 0.0}
                    continue
                if conf == "nominal":
                    log(f"  {category}/{conf}/{s}: no skim files")
                    continue
                raise RuntimeError(f"{category}: sample {s} has no {conf} skim (an enabled jet variation)")
            n = len(d["w"])
            d["proc"] = np.full(n, PROCESS_INDEX[proc], np.int8)
            d["cls"] = np.full(n, class_names.index(samples[s]), np.int8)
            d["sample"] = np.full(n, sample_index[s], np.int16)
            if conf == "nominal" and "ratios" not in d:  # QCD: no weight variations are used
                d["ratios"] = np.ones((n, 2 + (N_THEORY if cfg["theory"] else 0)), np.float32)
                d["has_theory"] = np.zeros(n, bool)
            parts.append(d)
            summary.setdefault(conf, {})[s] = {"events": n, "prescale": pres[s], "sumw": float(d["w"].sum())}
        if not parts:
            raise RuntimeError(f"{category}/{conf}: no input events for any sample")
        arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez(out_dir / f"{conf}.npz", **arrays)
        log(f"  {category}/{conf}: {len(arrays['w'])} events from {len(parts)} samples")
    meta = {"category": category, "purpose": purpose, "samples": sample_names, "sample_class": samples,
            "class_names": class_names, "process_of_class": proc_of_class,
            "features": cfg.training["categories"][category]["features"],
            "clip_ranges": cfg.training["categories"][category]["clip_ranges"],
            "log_transform": cfg.training["categories"][category]["log_transform"],
            "edges": cfg.edges.tolist(), "configurations": configurations,
            "theory": bool(cfg["theory"]), "ratio_columns": ["pileup_up", "pileup_down"]
            + ([f"{p}_{m}" for p, n in THEORY_SETS for m in range(n)] if cfg["theory"] else []),
            "summary": summary, "config": str(cfg.path)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return out_dir


def load(cfg, category, purpose, *, configurations=None, fields=None):
    """Load requested fields. Training statistics also use w2, derived from the recorded hash prescales."""
    d = cfg.output_dir / "arrays" / purpose / category
    meta = json.loads((d / "meta.json").read_text())
    configurations = meta["configurations"] if configurations is None else configurations
    is_train = purpose.startswith("train")
    arrays = {}
    for conf in configurations:
        with np.load(d / f"{conf}.npz", allow_pickle=False) as archive:
            event_prescales = conf in meta.get("event_prescale_configurations", ())
            if event_prescales != ("prescale" in archive.files):
                raise ValueError(f"{d}/{conf}.npz: event prescale column differs from the metadata")
            columns = archive.files if fields is None else fields
            values = {column: archive[column] for column in columns if column != "w2"}
            if (is_train and fields is None) or (fields is not None and "w2" in fields):
                weight = values["w"] if "w" in values else archive["w"]
                w2 = np.square(weight, dtype=np.float64)
                if is_train and event_prescales:
                    factors = values["prescale"] if "prescale" in values else archive["prescale"]
                    if factors.shape != weight.shape or factors.dtype.kind not in "iu" or np.any(factors < 1):
                        raise ValueError(f"{d}/{conf}.npz: invalid event prescales")
                    w2 /= factors
                elif is_train:
                    sample = values["sample"] if "sample" in values else archive["sample"]
                    names = meta["samples"]
                    factors = np.empty(len(names), dtype=np.float64)
                    summary = meta.get("summary", {}).get(conf, {})
                    for index in np.unique(sample):
                        if index < 0 or index >= len(names):
                            raise ValueError(f"{d}/{conf}.npz: invalid sample index {index}")
                        name = names[index]
                        factor = summary.get(name, {}).get("prescale")
                        if type(factor) is not int or factor < 1:
                            raise ValueError(f"{d}/meta.json: missing or invalid prescale for {conf}/{name}")
                        factors[index] = factor
                    w2 /= factors[sample]
                values["w2"] = w2
            arrays[conf] = values
    return meta, arrays


def iter_category_with_extras(cfg, category, configuration, sample, prescale, with_ratios, *,
                              extra_cols=(), target_folds=None, files=None, batch_size=None):
    """Yield events with optional extra columns (e.g. decorrelation masses) and optional fold filter."""
    tcfg = cfg.training["categories"][category]
    features = tcfg["features"]
    mass_branch = cfg["mass"]["branch"]
    thresholds = {k: v for k, v in tcfg["thresholds"].items() if k != mass_branch}
    edges = cfg.edges
    directory = Path(cfg["skim_dir"]) / sample / category / configuration
    files = _files(directory) if files is None else files
    theory_layout = None
    extra_cols = tuple(c for c in extra_cols if c)
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        cols = list(dict.fromkeys(["event", "weight", mass_branch] + features + list(extra_cols) + list(thresholds)))
        ratio_cols = []
        if with_ratios:
            ratio_cols = ["weight_pileup_up", "weight_pileup_down"]
            if cfg["theory"]:
                theory = _theory_columns(names)
                if theory is None and cfg.get("production_tasks") is not None:
                    raise RuntimeError(f"{f}: a full production skim has no enabled theory columns")
                layout = tuple(theory) if theory is not None else ()
                if theory_layout is not None and layout != theory_layout:
                    raise RuntimeError(f"{directory}: inconsistent theory columns across files")
                theory_layout = layout
                ratio_cols += theory if theory is not None else [None] * N_THEORY
        missing = [c for c in cols + [c for c in ratio_cols if c] if c not in names]
        if missing:
            raise RuntimeError(f"{f}: missing columns {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        columns = cols + [c for c in ratio_cols if c]
        batches = pf.iter_batches(batch_size=batch_size, columns=columns) if batch_size else (pf.read(columns=columns),)
        for batch in batches:
            values = {name: batch[name].to_numpy(zero_copy_only=False) for name in columns}
            event = values["event"].astype(np.uint64)
            fold = (event % np.uint64(cfg["kfold"])).astype(np.int8)
            keep = np.ones(len(event), dtype=bool) if prescale == 1 else (splitmix64(event) % np.uint64(prescale)) == 0
            if target_folds is not None:
                keep &= np.isin(fold, target_folds)
            if thresholds:
                keep &= threshold_mask(values, thresholds)
            mass = values[mass_branch].astype(np.float64)
            mbin = np.searchsorted(edges, mass, side="right") - 1
            keep &= (mbin >= 0) & (mbin < len(edges) - 1)
            if not keep.any():
                continue
            out = {
                "X": np.stack([values[c][keep].astype(np.float32) for c in features], axis=1),
                "mbin": mbin[keep].astype(np.int16),
                "w": (values["weight"][keep] * prescale).astype(np.float64),
                "event": event[keep],
                "fold": fold[keep],
            }
            if extra_cols:
                out["extra"] = np.stack([values[c][keep].astype(np.float32) for c in extra_cols], axis=1)
            if with_ratios:
                r = [values[c][keep] if c else np.ones(int(keep.sum()), np.float64) for c in ratio_cols]
                out["ratios"] = np.stack(r, axis=1).astype(np.float32)
                out["has_theory"] = np.full(int(keep.sum()), bool(theory_layout), bool)
            yield out, theory_layout


def prepare_v2(cfg, category, sub_name, *, caps_by_class=None, caps_by_sample=None, extra_cols=(), target_folds=None,
               with_jets=True, log=print):
    """Materialize fold-filtered, class-budgeted arrays with extra decorrelation columns under output_dir."""
    samples = cfg.samples()
    sample_names = sorted(samples)
    sample_index = {s: i for i, s in enumerate(sample_names)}
    class_names = list(cfg.training["class_groups"])
    proc_of_class = cfg["process_of_class"]
    configurations = ["nominal"] + (list(cfg["jet_variations"]) if with_jets else [])
    configurations_by_sample = sample_configurations(cfg, samples)
    inputs, nominal_rows = (None, None)
    if cfg.get("production_tasks") is not None:
        inputs, nominal_rows = production_files(cfg, category, samples, configurations_by_sample)
    out_dir = cfg.output_dir / "arrays" / sub_name / category
    out_dir.mkdir(parents=True)

    pres = {}
    default_cap = int(cfg.get("max_events_per_sample", 500000))
    for s in sample_names:
        cls_name = samples[s]
        if caps_by_sample and s in caps_by_sample:
            cap = int(caps_by_sample[s])
        elif caps_by_class and cls_name in caps_by_class:
            cap = int(caps_by_class[cls_name])
        else:
            cap = default_cap
        if cap <= 0:
            pres[s] = 1
        else:
            n = nominal_rows[s] if nominal_rows is not None else sum(
                pq.ParquetFile(f).metadata.num_rows for f in _files(Path(cfg["skim_dir"]) / s / category / "nominal")
            )
            pres[s] = max(1, math.ceil(n / cap))

    summary = {}
    for conf in configurations:
        parts = []
        for s in sample_names:
            proc = proc_of_class[samples[s]]
            if conf not in configurations_by_sample[s]:
                continue
            files = inputs[s, conf] if inputs is not None else None
            acc = {}
            for chunk, _ in iter_category_with_extras(
                cfg, category, conf, s, pres[s], (conf == "nominal" and proc != "qcd"),
                extra_cols=extra_cols, target_folds=target_folds, files=files, batch_size=200000,
            ):
                for key, val in chunk.items():
                    acc.setdefault(key, []).append(val)
            if not acc:
                summary.setdefault(conf, {})[s] = {"events": 0, "prescale": pres[s], "sumw": 0.0}
                continue
            d = {key: np.concatenate(acc.pop(key)) for key in list(acc)}
            n = len(d["w"])
            d["proc"] = np.full(n, PROCESS_INDEX[proc], np.int8)
            d["cls"] = np.full(n, class_names.index(samples[s]), np.int8)
            d["sample"] = np.full(n, sample_index[s], np.int16)
            if conf == "nominal" and "ratios" not in d:
                d["ratios"] = np.ones((n, 2 + (N_THEORY if cfg["theory"] else 0)), np.float32)
                d["has_theory"] = np.zeros(n, bool)
            parts.append(d)
            summary.setdefault(conf, {})[s] = {"events": n, "prescale": pres[s], "sumw": float(d["w"].sum())}
        if not parts:
            raise RuntimeError(f"{category}/{conf}: no input events matched")
        keys = list(parts[0])
        arrays = {k: np.concatenate([p.pop(k) for p in parts]) for k in keys}
        parts.clear()
        n_ev = len(arrays["w"])
        np.savez(out_dir / f"{conf}.npz", **arrays)
        del arrays
        gc.collect()
        log(f"  [{sub_name}] {category}/{conf}: {n_ev:,} events from {len(summary[conf])} active sources")

    meta = {
        "category": category,
        "purpose": sub_name,
        "samples": sample_names,
        "sample_class": samples,
        "class_names": class_names,
        "process_of_class": proc_of_class,
        "features": cfg.training["categories"][category]["features"],
        "extra_cols": list(extra_cols),
        "target_folds": list(target_folds) if target_folds is not None else None,
        "clip_ranges": cfg.training["categories"][category]["clip_ranges"],
        "log_transform": cfg.training["categories"][category]["log_transform"],
        "edges": cfg.edges.tolist(),
        "configurations": configurations,
        "theory": bool(cfg["theory"]),
        "ratio_columns": ["pileup_up", "pileup_down"]
        + ([f"{p}_{m}" for p, n in THEORY_SETS for m in range(n)] if cfg["theory"] else []),
        "summary": summary,
        "config": str(cfg.path),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return out_dir
