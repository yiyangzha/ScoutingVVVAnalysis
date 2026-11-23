"""Training and evaluation arrays of the study from the fit-region skims.

The skims are those of `vvv run --skim-dir --skim-cut <training config>` (with --skim-variations and
--skim-theory for the full study): <skim_dir>/<sample>/<category>/<configuration>/*.parquet (any depth
below <configuration>). For every hadronic category this writes one .npz per configuration with, per
event: the classifier features (as stored), the msoftdrop_1 bin, the weight (x the luminosity of the
skims, x the subsampling prescale), the process and class indices, the sample index, the fold
(event % kfold) and, for the nominal, the pileup and theory weight ratios.

Subsampling (training arrays only): a sample whose category holds more than max_events_per_sample
events keeps 1 in P of them, chosen by a hash of the event number (the same events in the nominal
and in every jet variation), with the weights x P. The evaluation arrays keep every event.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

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
        return cls(path, json.loads(path.read_text()))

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


def read_category(cfg, category, configuration, sample, prescale, with_ratios):
    """Arrays of one (sample, category, configuration) skim directory, after the thresholds (all but the
    msoftdrop_1 window) and the subsampling."""
    tcfg = cfg.training["categories"][category]
    features = tcfg["features"]
    mass_branch = cfg["mass"]["branch"]
    thresholds = {k: v for k, v in tcfg["thresholds"].items() if k != mass_branch}
    edges = cfg.edges
    directory = Path(cfg["skim_dir"]) / sample / category / configuration
    files = _files(directory)
    out = {k: [] for k in ("X", "mbin", "w", "fold", "event", "ratios")}
    has_theory = None
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        cols = list(dict.fromkeys(["event", "weight", mass_branch] + features + list(thresholds)))
        ratio_cols = []
        if with_ratios:
            ratio_cols = ["weight_pileup_up", "weight_pileup_down"]
            if cfg["theory"]:
                theory = _theory_columns(names)
                if has_theory is not None and has_theory != (theory is not None):
                    raise RuntimeError(f"{directory}: files with and without theory weights")
                has_theory = theory is not None
                ratio_cols += theory if theory is not None else [None] * N_THEORY
        missing = [c for c in cols + [c for c in ratio_cols if c] if c not in names]
        if missing:
            raise RuntimeError(f"{f}: missing columns {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        t = pq.read_table(f, columns=cols + [c for c in ratio_cols if c])
        event = t["event"].to_numpy().astype(np.uint64)
        keep = np.ones(len(event), dtype=bool) if prescale == 1 else (splitmix64(event) % np.uint64(prescale)) == 0
        colv = {c: t[c].to_numpy() for c in set(thresholds)}
        keep &= threshold_mask(colv, thresholds)
        mass = t[mass_branch].to_numpy().astype(np.float64)
        mbin = np.searchsorted(edges, mass, side="right") - 1
        keep &= (mbin >= 0) & (mbin < len(edges) - 1)
        out["X"].append(np.stack([t[c].to_numpy()[keep].astype(np.float32) for c in features], axis=1))
        out["mbin"].append(mbin[keep].astype(np.int16))
        out["w"].append((t["weight"].to_numpy()[keep] * prescale).astype(np.float64))
        out["event"].append(event[keep])
        out["fold"].append((event[keep] % np.uint64(cfg["kfold"])).astype(np.int8))
        if with_ratios:
            r = [t[c].to_numpy()[keep].astype(np.float32) if c else np.ones(int(keep.sum()), np.float32)
                 for c in ratio_cols]
            out["ratios"].append(np.stack(r, axis=1))
    if not files:
        return None
    res = {k: np.concatenate(v) for k, v in out.items() if v}
    if with_ratios:
        res["has_theory"] = np.full(len(res["w"]), bool(has_theory), bool)
    return res


def prescales(cfg, category, samples):
    """Per sample: 1 in P events kept so that at most max_events_per_sample remain (by the nominal
    row count of the skim)."""
    cap = cfg["max_events_per_sample"]
    out = {}
    for s in samples:
        n = sum(pq.ParquetFile(f).metadata.num_rows for f in _files(Path(cfg["skim_dir"]) / s / category / "nominal"))
        out[s] = max(1, math.ceil(n / cap)) if cap else 1
    return out


def prepare(cfg, category, purpose, log=print):
    """Write <output_dir>/arrays/<purpose>/<category>/<configuration>.npz (purpose: train, subsampled; or
    eval, every event) and meta.json."""
    samples = cfg.samples()
    sample_names = sorted(samples)
    sample_index = {s: i for i, s in enumerate(sample_names)}
    class_names = list(cfg.training["class_groups"])
    proc_of_class = cfg["process_of_class"]
    out_dir = cfg.output_dir / "arrays" / purpose / category
    out_dir.mkdir(parents=True, exist_ok=True)
    pres = prescales(cfg, category, sample_names) if purpose == "train" else {s: 1 for s in sample_names}
    configurations = ["nominal"] + list(cfg["jet_variations"])
    summary = {}
    for conf in configurations:
        parts = []
        for s in sample_names:
            proc = proc_of_class[samples[s]]
            if conf != "nominal" and proc == "qcd":
                continue  # the fitted QCD carries no lnN rows: no jet variations needed
            d = read_category(cfg, category, conf, s, pres[s], with_ratios=(conf == "nominal" and proc != "qcd"))
            if d is None:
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


def load(cfg, category, purpose):
    d = cfg.output_dir / "arrays" / purpose / category
    meta = json.loads((d / "meta.json").read_text())
    arrays = {conf: dict(np.load(d / f"{conf}.npz")) for conf in meta["configurations"]}
    return meta, arrays
