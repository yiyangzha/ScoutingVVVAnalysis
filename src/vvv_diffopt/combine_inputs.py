"""Assemble the fitted-QCD Asimov cards from held-out study regions."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from vvv.background import qcd_massfit
from vvv.samples import load_samples
from vvv.stats import combine_run, datacards, systematics


def _json(path, payload):
    with path.open("x") as output:
        json.dump(payload, output, indent=1, allow_nan=False)


def read_templates(cfg, category, fold):
    directory = cfg.evaluation_dir(category, fold)
    path = directory / "templates.json"
    contents = path.read_bytes()
    meta = json.loads(contents)
    folds = list(range(cfg["kfold"])) if fold is None else [fold]
    expected = {"category": category, "folds": folds, "lumi_fb": cfg["lumi_fb"],
                "sample_class": cfg.samples(), "edges": cfg.edges.tolist()}
    if any(meta.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"{path}: incompatible evaluation metadata")
    with np.load(directory / "templates.npz", allow_pickle=False) as f:
        arrays = dict(f)
    return directory, meta, arrays, hashlib.sha256(contents).hexdigest()[:13]


def massfit_inputs(cfg, directory, meta, arrays):
    """Recount the nominal output, with exact event-level window and weight summaries."""
    classes = meta["class_names"]
    process_of = meta["process_of_class"]
    qcd = [cls for cls in classes if process_of[cls] == "qcd"]
    vv = [cls for cls in classes if process_of[cls] == "vv"]
    factor = cfg["smooth_vv"]
    if factor and len(vv) != 1:
        raise RuntimeError("VV smoothing requires one VV class in the study registry")
    limits = cfg["mass"]
    mcfg = qcd_massfit.MassfitConfig(range=tuple(limits["range"]), width=limits["width"],
                                    tfmc_order=cfg["tfmc_order"], residual_order=0, tfmc_free=True)
    accumulator = qcd_massfit.MassfitAccumulator(mcfg, [(i, {}) for i in meta["sr_ids"]], classes,
                                                meta["sample_class"], qcd, tuple(limits["window"]))
    for i, sample in enumerate(meta["samples"]):
        nominal = directory / "regions" / sample / "nominal.parquet"
        expected_rows = arrays["counts"][i, 0]
        if expected_rows.sum():
            pf = pq.ParquetFile(nominal)
            for batch in pf.iter_batches(columns=["mass", "weight", "region"]):
                accumulator.fill(sample, batch["mass"].to_numpy(), batch["weight"].to_numpy(),
                                 region=batch["region"].to_numpy())
        yields, variance, counts = accumulator.sums[sample]
        np.testing.assert_array_equal(counts, expected_rows, err_msg=f"{sample}: evaluation row counts")
        np.testing.assert_allclose(yields, arrays["sums"][i, 0], rtol=1e-9, atol=1e-10,
                                   err_msg=f"{sample}: evaluation weighted mass templates")
        np.testing.assert_allclose(variance, arrays["sumw2"][i, 0], rtol=1e-9, atol=1e-10,
                                   err_msg=f"{sample}: evaluation mass-template sumw2")
    inputs = accumulator.inputs()
    if factor:
        mcfg.smooth_templates = {vv[0]: factor}
        inputs.smooth[vv[0]] = (arrays["loose_sums"], arrays["loose_sumw2"], arrays["loose_counts"])
    return inputs, mcfg


def systematic_inputs(cfg, meta, arrays, region_hash, catalogue, requested):
    """Use the existing per-sample reduction with the same hard-region templates as the card."""
    window = tuple(cfg["mass"]["window"])
    syst_cfg = systematics.SystConfig(meta["lumi_fb"], window, cfg["min_region_events"], "hessian_symmetric")
    ratio_names = meta["ratio_order"]

    def ratios(i, column_names):
        columns = [ratio_names.index(name) for name in column_names]
        values = arrays["ratios"][i, columns].transpose(1, 0, 2)
        variances = arrays["ratios2"][i, columns].transpose(1, 0, 2)
        return (values[:, 0], variances[:, 0]) if len(columns) == 1 else (values, variances)

    out = {syst: {} for syst in requested}
    for i, sample in enumerate(meta["samples"]):
        if meta["process_of_class"][meta["sample_class"][sample]] == "qcd":
            continue
        sums = {conf: (arrays["sums"][i, j], arrays["sumw2"][i, j])
                for j, conf in enumerate(meta["configurations"])}
        if "pileup" in requested:
            for direction in ("up", "down"):
                key = f"pileup_{direction}"
                sums[key] = ratios(i, [f"weight_{key}"])
        has_theory = catalogue[sample].has_theory_weights
        if "theory" in requested and has_theory:
            present = set(meta["theory_columns"].get(sample) or ())
            for key, prefix in systematics.MEMBER_SETS.items():
                names = [f"{prefix}_{member}" for member in range(systematics.N_MEMBERS[key])]
                if key != "alphas" or any(name in present for name in names):
                    if all(name in present for name in names):
                        sums[key] = ratios(i, names)
        cell = systematics.CellHists(np.asarray(meta["edges"]), sums)
        entries = systematics.category_entries(cell, meta["sr_ids"], region_hash, syst_cfg, requested,
                                               has_theory, where=f"{sample}/{meta['category']}")
        for syst, entry in entries.items():
            out[syst][sample] = {meta["category"]: entry}
    return out


def run(cfg, categories, fold=None, execute=False, jobs=1, cmssw_src=None, log=print):
    tag = "+".join(categories)
    destination = cfg.output_dir / "combine"
    destination = destination / tag if fold is None else destination / f"fold{fold}" / tag
    destination.mkdir(parents=True)
    catalogue = load_samples()
    samples = cfg.samples()
    registry = destination / "registry"
    registry.mkdir()
    _json(registry / "samples.json", {"sample": [
        {"name": sample, "is_MC": catalogue[sample].is_mc, "is_signal": catalogue[sample].kind == "signal",
         "has_theory_weights": catalogue[sample].has_theory_weights} for sample in samples
    ]})
    _json(registry / "config.json", {"sample_config": str((registry / "samples.json").resolve()),
                                    "class_groups": {cls: [s for s in samples if samples[s] == cls]
                                                     for cls in cfg.training["class_groups"]}})
    nuisances = [name for name in cfg["nuisances"] if name != "mcnorm"]
    requested = [name for name in systematics.SYSTS if (
        any(n.startswith("theory_") for n in nuisances) if name == "theory" else name in nuisances)]
    combined_systs = {syst: {} for syst in requested}
    channels = []
    for category in categories:
        directory, metadata, arrays, region_hash = read_templates(cfg, category, fold)
        channel = destination / category
        channel.mkdir()
        inputs, mcfg = massfit_inputs(cfg, directory, metadata, arrays)
        fit = qcd_massfit.estimate(inputs, mcfg, tuple(cfg["mass"]["window"]), log=log)
        root = channel / "qcd_abcd_yields.root"
        qcd_massfit.write_root(root, fit, int(region_hash, 16), metadata["lumi_fb"], None, log=log)
        channels.append({"name": category, "root_file": str(root.resolve()), "bdt_root": str(registry.resolve())})
        for syst, entries in systematic_inputs(cfg, metadata, arrays, region_hash, catalogue, requested).items():
            for sample, category_entry in entries.items():
                combined_systs[syst].setdefault(sample, {}).update(category_entry)
    syst_paths = systematics.write(combined_systs, destination, log=log)
    config = {"channels": channels, "output_dir": str(destination.resolve()), "keep_work": True,
              "data_mode": "asimov", "scenario_scopes": ["combined"], "enabled_nuisances": nuisances,
              "lumi_unc": cfg["lumi_unc"], "trigger_unc": cfg["trigger_unc"],
              "mc_stat_threshold": cfg["mc_stat_threshold"],
              "xsec_unc_json": str(cfg.resolve(cfg["xsec_unc_json"]).resolve())}
    config.update({f"{syst}_syst_json": str(path.resolve()) for syst, path in syst_paths.items()})
    config_path = destination / "combine_config.json"
    _json(config_path, config)
    ccfg = datacards.load_config(config_path, log=log)
    reg = datacards.load_registry(ccfg, log=log)
    ch = datacards.load_channels(ccfg, reg, log=log)
    scenario, = datacards.build_scenarios(reg, ccfg.scenario_scopes)
    runs = [datacards.write_scenario(ccfg, reg, ch, scenario, use_fit=True, log=log)]
    if len(ch) > 1:
        runs.extend(datacards.write_scenario(ccfg, reg, [channel], scenario, use_fit=True,
                                             tag_prefix=f"channel_{channel.name}", log=log) for channel in ch)
    manifest = {"output_dir": ccfg.output_dir, "data_mode": ccfg.data_mode, "combine_cmd": ccfg.combine_cmd,
                "combine_cards_cmd": ccfg.combine_cards_cmd, "keep_work": True, "runs": runs}
    _json(destination / "datacards.json", manifest)
    failed = [r["tag"] for r in runs if r["status"] != "ok"]
    if failed:
        raise RuntimeError(f"Card generation failed for {', '.join(failed)}")
    if execute:
        cmssw = Path(cmssw_src or combine_run.DEFAULT_CMSSW_SRC).resolve()
        result = combine_run.run_all(manifest, cmssw_src=cmssw, jobs=jobs, tags={r["tag"] for r in runs}, log=log)
        failed = [r["tag"] for r in result["runs"] if r["result"]["status"] != "ok"
                  or not math.isfinite(r["result"]["significance"])]
        if failed:
            raise RuntimeError(f"Combine failed for {', '.join(failed)}")
    return destination
