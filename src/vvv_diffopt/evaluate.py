"""Out-of-fold signal regions and mass templates from streamed skim batches."""

import hashlib
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from vvv_diffopt import data, objective, train
from vvv_diffopt.model import load_network, network_layout_path


@eqx.filter_jit
def _predict(network, features, smooth):
    weights, loose = objective.region_partition(network, features, None, True, smooth)
    return jnp.argmax(weights, axis=1), loose


def assign_regions(networks, features, folds, batch_size, n_sr, smooth):
    """Evaluate each event with its held-out network using fixed inference shapes."""
    regions = np.empty(len(features), dtype=np.int16)
    loose = np.empty((len(features), n_sr), dtype=bool) if smooth else None
    for fold, network in networks.items():
        indices = np.flatnonzero(folds == fold)
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            inputs = np.zeros((batch_size, features.shape[1]), dtype=np.float32)
            inputs[:len(selected)] = features[selected]
            predicted, loosened = _predict(network, inputs, smooth)
            regions[selected] = np.asarray(predicted)[:len(selected)]
            if smooth:
                loose[selected] = np.asarray(loosened)[:len(selected)]
    return regions, loose


def accumulate(sums, sumw2, flat_bin, weight):
    sums += np.bincount(flat_bin, weights=weight, minlength=sums.size).reshape(sums.shape)
    sumw2 += np.bincount(flat_bin, weights=weight ** 2, minlength=sums.size).reshape(sums.shape)


def likelihood(cfg, metadata, arrays, *, data_qcd=None):
    """Calculate the JAX comparison on the same hard regions as the Combine input."""
    meta = dict(metadata, theory=cfg["theory"])
    sample_process = np.asarray([data.PROCESS_INDEX[meta["process_of_class"][meta["sample_class"][sample]]]
                                 for sample in meta["samples"]])
    has_theory = np.asarray([bool(meta["theory_columns"].get(sample)) for sample in meta["samples"]])
    nonempty = arrays["counts"][:, 0].sum(axis=(1, 2)) > 0
    process_info = train.process_info(meta, sample_process[nonempty], has_theory[nonempty])
    layout, setup = train.make_setup(cfg, meta, len(meta["ratio_order"]), len(meta["sr_ids"]), process_info)

    def grouped(values):
        return np.stack([values[sample_process == index].sum(axis=0) for index in range(objective.P)])

    def window(values):
        return np.take(values, layout.window_bins, axis=-1).sum(axis=-1)

    statistics = {
        "T": grouped(arrays["sums"][:, 0]),
        "S2": grouped(arrays["sumw2"][:, 0]),
        "Ts": arrays["sums"][:, 0],
        "Ywin": grouped(window(arrays["ratios"])).transpose(0, 2, 1),
        "Y2win": grouped(window(arrays["ratios2"])).transpose(0, 2, 1),
        "Yjet": grouped(window(arrays["sums"][:, 1:])).transpose(1, 0, 2),
        "Y2jet": grouped(window(arrays["sumw2"][:, 1:])).transpose(1, 0, 2),
    }
    if layout.smooth_vv:
        statistics.update(TL=arrays["loose_sums"], S2L=arrays["loose_sumw2"])
    if data_qcd is not None:
        statistics.update(
            data_T=np.asarray(data_qcd[0], dtype=np.float64),
            data_S2=np.asarray(data_qcd[1], dtype=np.float64),
        )
    profile_inputs = jax.device_put(statistics, jax.devices("cpu")[0])
    loss, result = jax.jit(lambda st: objective.objective(st, layout, setup, paired=True))(profile_inputs)
    if not (bool(result["fit_ok"]) and np.isfinite(float(loss))):
        raise RuntimeError(f"{metadata['category']}: JAX fit on the hard regions did not converge")
    return {"loss": float(loss), **{k: np.asarray(v).tolist() for k, v in result.items()}}


def run(cfg, category, fold=None, batch_size=65536, log=print, *, model_fold=None, exposure=1.0):
    if batch_size < 1:
        raise ValueError("Evaluation batch size must be positive")
    if float(exposure) <= 0:
        raise ValueError("Evaluation exposure multiplier must be positive")
    folds = list(range(cfg["kfold"])) if fold is None else [fold]
    if model_fold is not None and len(folds) != 1:
        raise ValueError("Explicit model_fold override requires evaluating a single fold")
    train_cfg = cfg.training
    classifier_names = list(cfg.classifier_groups())
    features = train_cfg["categories"][category]["features"]
    n_sr = cfg["categories"][category]["n_sr"]
    networks = {}
    model_hashes = {}
    layout_hashes = {}
    for index in folds:
        ckpt_fold = index if model_fold is None else int(model_fold)
        checkpoint = cfg.output_dir / "models" / category / f"fold{ckpt_fold}" / "finetuned.eqx"
        network, layout = load_network(checkpoint)
        expected = {"category": category, "fold": ckpt_fold, "features": features, "n_regions": n_sr + 1,
                    "class_names": classifier_names, "signal_classes": cfg["signal_classes"]}
        if any(layout.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"{checkpoint}: model layout disagrees with the evaluation configuration")
        networks[index] = network
        model_hashes[index] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        layout_hashes[index] = hashlib.sha256(network_layout_path(checkpoint).read_bytes()).hexdigest()

    samples = cfg.samples()
    sample_names = sorted(samples)
    sample_configs = data.sample_configurations(cfg, samples)
    configurations = ["nominal", *cfg["jet_variations"]]
    paths = None
    if cfg.get("production_tasks") is not None:
        paths, _ = data.production_files(cfg, category, samples, sample_configs)
    directory = cfg.evaluation_dir(category, fold)
    directory.mkdir(parents=True)

    n_bins = len(cfg.edges) - 1
    shape = (len(samples), len(configurations), n_sr + 1, n_bins)
    sums = np.zeros(shape)
    sumw2 = np.zeros_like(sums)
    counts = np.zeros(shape, dtype=np.int64)
    ratio_order = ["weight_pileup_up", "weight_pileup_down"]
    if cfg["theory"]:
        ratio_order += [f"{name}_{i}" for name, size in data.THEORY_SETS for i in range(size)]
    ratios = np.zeros((len(samples), len(ratio_order), n_sr + 1, n_bins))
    ratios2 = np.zeros_like(ratios)
    loose_sums = np.zeros((n_sr, n_bins))
    loose_sumw2 = np.zeros_like(loose_sums)
    loose_counts = np.zeros_like(loose_sums, dtype=np.int64)
    theory = {}
    process_order = cfg["process_of_class"]
    for sample_index, sample in enumerate(sample_names):
        process = process_order[samples[sample]]
        for conf in sample_configs[sample]:
            conf_index = configurations.index(conf)
            verify_ratios = conf == "nominal" and process != "qcd"
            smooth = cfg["smooth_vv"] if conf == "nominal" and process == "vv" else 0
            path = directory / "regions" / sample / f"{conf}.parquet"
            inputs = paths[sample, conf] if paths is not None else data._files(
                Path(cfg["skim_dir"]) / sample / category / conf)
            if paths is None and not inputs:
                raise RuntimeError(f"No skim files for {sample}/{category}/{conf}")
            writer = None
            try:
                for arrays, layout in data.iter_category(cfg, category, conf, sample, 1, verify_ratios,
                                                        files=inputs, batch_size=batch_size):
                    if verify_ratios:
                        theory[sample] = layout
                    keep = np.isin(arrays["fold"], folds)
                    if not keep.any():
                        continue
                    w = arrays["w"][keep]
                    mass = arrays["mass"][keep]
                    mass_bin = arrays["mbin"][keep].astype(np.int64)
                    event_fold = arrays["fold"][keep]
                    region, loosened = assign_regions(networks, arrays["X"][keep], event_fold,
                                                       max(1, batch_size // cfg["kfold"]), n_sr, smooth)
                    flat = region.astype(np.int64) * n_bins + mass_bin
                    sw, sw2 = sums[sample_index, conf_index], sumw2[sample_index, conf_index]
                    accumulate(sw, sw2, flat, w)
                    counts[sample_index, conf_index] += np.bincount(flat, minlength=sw.size).reshape(sw.shape)
                    if verify_ratios:
                        for i, ratio in enumerate(arrays["ratios"][keep].T):
                            accumulate(ratios[sample_index, i], ratios2[sample_index, i], flat, w * ratio)
                    output = {"event": arrays["event"][keep], "fold": event_fold, "region": region,
                              "mass": mass, "weight": w}
                    if smooth:
                        for i, selection in enumerate(loosened.T):
                            bins, weights = mass_bin[selection], w[selection]
                            accumulate(loose_sums[i], loose_sumw2[i], bins, weights)
                            loose_counts[i] += np.bincount(bins, minlength=n_bins)
                            output[f"loose_sr{i + 1}"] = selection
                    table = pa.table(output)
                    if writer is None:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        writer = pq.ParquetWriter(path, table.schema, compression="zstd")
                    writer.write_table(table)
            finally:
                if writer is not None:
                    writer.close()
            log(f"{category}/{sample}/{conf}: {counts[sample_index, conf_index].sum()} evaluated events")

    if float(exposure) != 1.0:
        exp_f = float(exposure)
        sums *= exp_f
        sumw2 *= exp_f
        ratios *= exp_f
        ratios2 *= exp_f
        loose_sums *= exp_f
        loose_sumw2 *= exp_f

    templates = {"sums": sums, "sumw2": sumw2, "counts": counts, "ratios": ratios, "ratios2": ratios2,
                 "loose_sums": loose_sums, "loose_sumw2": loose_sumw2, "loose_counts": loose_counts}
    np.savez(directory / "templates.npz", **templates)
    metadata = {"category": category, "folds": folds, "samples": sample_names, "sample_class": samples,
                "process_of_class": process_order, "class_names": list(train_cfg["class_groups"]),
                "configurations": configurations, "ratio_order": ratio_order, "theory_columns": theory,
                "edges": cfg.edges.tolist(), "sr_ids": list(range(1, n_sr + 1)), "config": str(cfg.path),
                "lumi_fb": cfg["lumi_fb"], "exposure": float(exposure),
                "model_sha256": model_hashes, "model_layout_sha256": layout_hashes}
    with (directory / "templates.json").open("x") as output:
        json.dump(metadata, output, indent=1)
    fit = likelihood(cfg, metadata, templates)
    with (directory / "jax_fit.json").open("x") as output:
        json.dump(fit, output, indent=1, allow_nan=False)
    return directory
