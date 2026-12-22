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


def _migration_entry(cell, syst, sr_ids, region_hash, cfg):
    """Retain a sample's raw jet moments when its own nominal ratio is undefined."""
    bins = systematics.window_bins(cell.edges, cfg.window)

    def moments(regions):
        entry = {}
        for configuration, suffix in (("nominal", ""), (f"{syst}_up", f"_{syst}_up"),
                                      (f"{syst}_down", f"_{syst}_down")):
            total, variance = cell.total(configuration, regions, bins)
            entry[f"yield{suffix}"] = total / cfg.lumi
            entry[f"sumw2{suffix}"] = variance / cfg.lumi ** 2
        return entry

    inclusive = moments(np.arange(len(sr_ids) + 1))
    if not any(inclusive.values()):
        return None
    return dict(inclusive, regions={str(sr_id): moments(np.array([i + 1])) for i, sr_id in enumerate(sr_ids)},
                sr_csv_hash=region_hash, min_region_events=cfg.min_region_events, ratios_available=False)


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
        for syst in requested:
            if syst in systematics.JET_SYSTS and syst not in entries:
                entry = _migration_entry(cell, syst, meta["sr_ids"], region_hash, syst_cfg)
                if entry is not None:
                    entries[syst] = entry
        for syst, entry in entries.items():
            out[syst][sample] = {meta["category"]: entry}
    return out


def _fit_tf_masked(A, A2, F, F2, edges, order, fit_mask, used=None):
    """Fit exp(c0 + c1 x + ... + ck x^k) to R = A / F on used & fit_mask bins, predicting over x."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    if used is None:
        used = F > 0
    if int(used.sum()) < 2:
        raise RuntimeError("data_qcd massfit: fewer than two bins with fail-region support")
    lo, hi = float(centres[used].min()), float(centres[used].max())
    x = 2.0 * (centres - lo) / (hi - lo) - 1.0
    Fs = np.where(used, F, 1.0)
    r = A / Fs
    var = A2 / Fs ** 2 + r ** 2 * F2 / Fs ** 2
    ok = used & fit_mask & (A > 0) & (var > 0)
    if int(ok.sum()) <= order + 1:
        raise RuntimeError(f"data_qcd massfit: TF order {order} needs > {order + 1} sideband bins, found {int(ok.sum())}")
    X = np.vander(x[ok], order + 1, increasing=True)
    rv, vv = r[ok], var[ok]
    wl = rv ** 2 / vv
    beta = np.linalg.lstsq(X * np.sqrt(wl)[:, None], np.log(rv) * np.sqrt(wl), rcond=None)[0]
    for _ in range(50):
        model = np.exp(X @ beta)
        J = (model / np.sqrt(vv))[:, None] * X
        step = np.linalg.lstsq(J, (rv - model) / np.sqrt(vv), rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    model = np.exp(X @ beta)
    J = (model / np.sqrt(vv))[:, None] * X
    chi2 = float(np.sum((rv - model) ** 2 / vv))
    cov = np.linalg.inv(J.T @ J)
    X_all = np.vander(x, order + 1, increasing=True)[:, 1:]
    shape = np.exp(X_all @ beta[1:]) if order > 0 else np.ones_like(F)
    eig = []
    if order > 0:
        lam, vec = np.linalg.eigh(cov[1:, 1:])
        eig = [X_all @ (math.sqrt(lam[e]) * vec[:, e]) for e in range(len(lam)) if lam[e] > 0]
    return {"x": x, "shape": shape, "eig": eig, "coefficients": beta, "covariance": cov, "chi2": chi2,
            "ndf": int(ok.sum() - order - 1)}


def _apply_blinded_data_qcd_fit(fit, inputs, data_T, data_S2, cfg, log=print):
    """Replace fail + TF + n0 QCD predictions in `fit` using unblinded fail + sideband Data only."""
    data_T = np.asarray(data_T, dtype=np.float64)
    data_S2 = np.asarray(data_S2, dtype=np.float64)
    edges = np.asarray(fit["edges"], dtype=np.float64)
    in_win = np.asarray(fit["in_window"], dtype=bool)
    sb = ~in_win
    n_sr = len(fit["sr_ids"])
    if data_T.shape != (n_sr + 1, len(edges) - 1) or data_S2.shape != data_T.shape:
        raise ValueError(f"Expected data_T/data_S2 shape {(n_sr + 1, len(edges) - 1)}, got {data_T.shape}")

    signal_classes = set(cfg.get("signal_classes", ("VVV", "VH")))
    bkg_samples = [
        s for s, cls in inputs.sample_class.items()
        if cls not in inputs.qcd_classes and cls not in signal_classes and s in inputs.sums
    ]
    ewk_T = sum((inputs.sums[s][0] for s in bkg_samples), np.zeros_like(data_T))
    ewk_S2 = sum((np.maximum(inputs.sums[s][1], 0.0) for s in bkg_samples), np.zeros_like(data_S2))

    F = np.maximum(data_T[0] - ewk_T[0], 0.0)
    F2 = np.maximum(data_S2[0], 0.0) + ewk_S2[0]
    mc_F = np.asarray(fit["qcd_true"][0][0], dtype=np.float64)
    used = (F > 0) & (mc_F > 0) if np.any(mc_F > 0) else (F > 0)

    # Strict blinding: signal-window bins on pass SRs are zeroed unconditionally.
    pass_data_T = np.where(sb[None, :], data_T[1:], 0.0)
    pass_data_S2 = np.where(sb[None, :], np.maximum(data_S2[1:], 0.0), 0.0)
    A_sr = np.maximum(pass_data_T - np.where(sb[None, :], ewk_T[1:], 0.0), 0.0)
    A = A_sr.sum(axis=0)
    A2 = pass_data_S2.sum(axis=0) + np.where(sb, ewk_S2[1:].sum(axis=0), 0.0)

    tf = _fit_tf_masked(A, A2, F, F2, edges, int(cfg["tfmc_order"]), sb, used=used)
    fit_mask = used & sb
    denom = float((F * tf["shape"])[fit_mask].sum())
    if not denom > 0.0:
        raise RuntimeError("data_qcd massfit: zero fail * shape denominator in sidebands")
    n0 = np.zeros(n_sr, dtype=np.float64)
    for i in range(n_sr):
        qcd_sr_sb = float(A_sr[i][fit_mask].sum())
        if qcd_sr_sb <= 0.0:
            raise RuntimeError(f"data_qcd massfit: SR {i + 1} holds no unblinded sideband QCD yield")
        n0[i] = qcd_sr_sb / denom
    win_pred = np.array([float((n0[i] * F * tf["shape"])[in_win].sum()) for i in range(n_sr)], dtype=np.float64)

    q_sw, q_sw2, q_n = fit["qcd_true"]
    q_sw_new = q_sw.copy()
    q_sw_new[0] = F
    q_sw2_new = q_sw2.copy()
    q_sw2_new[0] = F2
    fit["qcd_true"] = (q_sw_new, q_sw2_new, q_n)
    fit["tf"] = tf
    fit["n0"] = n0
    fit["window_prediction"] = win_pred
    fit["bundles"]["qcd_predict"]["yield"] = win_pred
    non_qcd_yield = sum(
        (fit["bundles"][f"groups/{c.lower()}"]["yield"] for c in fit["class_names"] if c not in inputs.qcd_classes),
        np.zeros(n_sr, dtype=np.float64),
    )
    fit["bundles"]["total_predict"]["yield"] = non_qcd_yield + win_pred
    log(
        f"[Data-QCD Asimov] fit_bins={int(fit_mask.sum())}, F_sum={float(F.sum()):.1f}, "
        f"TF order={int(cfg['tfmc_order'])} chi2/ndf={tf['chi2']:.2f}/{tf['ndf']}, "
        f"win_pred={np.round(win_pred, 2).tolist()}"
    )
    return fit


def run(cfg, categories, fold=None, execute=False, jobs=1, cmssw_src=None, log=print, data_qcd_by_cat=None):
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
        if data_qcd_by_cat is not None and category in data_qcd_by_cat:
            dT, dS2 = data_qcd_by_cat[category]
            _apply_blinded_data_qcd_fit(fit, inputs, dT, dS2, cfg, log=log)
        root = channel / "qcd_abcd_yields.root"
        qcd_massfit.write_root(root, fit, int(region_hash, 16), metadata["lumi_fb"], None, log=log)
        channels.append({"name": category, "root_file": str(root.resolve()), "bdt_root": str(registry.resolve())})
        for syst, entries in systematic_inputs(cfg, metadata, arrays, region_hash, catalogue, requested).items():
            for sample, category_entry in entries.items():
                combined_systs[syst].setdefault(sample, {}).update(category_entry)
    syst_paths = {}
    for syst, payload in combined_systs.items():
        syst_paths[syst] = destination / f"{systematics.output_name(syst)}.json"
        _json(syst_paths[syst], payload)
        log(f"Wrote {syst_paths[syst]}")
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
