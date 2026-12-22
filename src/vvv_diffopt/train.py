"""Supervised pre-training (6 classes) and significance fine-tuning of one category and test fold.

Folds: events are in fold event % K. For test fold f the validation fold is (f + 1) % K and the other
K - 2 folds train. The yields and MC second moments of a subset are each scaled by K / (number of
its folds) to estimate their full-exposure sums.

Pre-training: weighted cross-entropy with class-balanced |weights| (each class sums to the same total,
event weights capped at cap x the class mean), Adam, early stopping on the validation loss.

Fine-tuning: the loss of vvv_diffopt.objective (-Z_A + lambda Z_spur^2) on the training folds with
soft regions and annealed temperature. On the full batch, pass 1 accumulates the
statistics chunk by chunk, the loss and its gradient with respect to the statistics follow, pass 2
back-propagates through every chunk (vector-Jacobian products). Every eval_every steps the hard
regions of the validation folds are evaluated with the same objective; the checkpoint with the best
validation loss is kept.
"""

import hashlib
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from vvv_diffopt import data as vdata
from vvv_diffopt import objective as vobj
from vvv_diffopt import stats
from vvv_diffopt.model import BoxNetwork, Network, Preprocessor, init_thresholds, load_network

NOMINAL_FIELDS = ("X", "mbin", "w", "w2", "proc", "sample", "ratios")
JET_FIELDS = ("X", "mbin", "w", "w2", "proc")


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


@jax.jit
def _finite_gradients(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(tree)]))


def _failed_step(directory, iteration, tau, statistics, diagnostics, reason):
    path = directory / f"failed_statistics_{iteration:03d}.npz"
    with path.open("xb") as output:
        np.savez(output, **{key: np.asarray(value) for key, value in statistics.items()},
                 **{f"diagnostic_{key}": np.asarray(value) for key, value in diagnostics.items()}, temperature=tau)
    raise RuntimeError(f"Fine-tuning step {iteration}: {reason}. Captured statistics in {path}")


# --------------------------------------------------------------------------- data handling


def fold_sets(kfold, test_fold):
    val = (test_fold + 1) % kfold
    train = [f for f in range(kfold) if f not in (test_fold, val)]
    return train, [val], [test_fold]


def select(arrays, folds, kfold, *, with_variance=True):
    """Project the selected events' moments once. Direct inputs without w2 carry physical weights."""
    m = np.isin(arrays["fold"], folds)
    out = {k: v[m] for k, v in arrays.items() if with_variance or k != "w2"}
    exposure = kfold / len(folds)
    if with_variance:
        w2 = out["w2"] if "w2" in out else np.square(out["w"], dtype=np.float64)
        out["w2"] = w2 * exposure
    out["w"] = out["w"] * exposure
    return out


def chunks(arrays, fields, size, weight_dtype=np.float32):
    """Fixed-size chunks (the last one padded with zero weights), as device-ready dicts."""
    n = len(arrays["w"])
    for start in range(0, max(n, 1), size):
        stop = min(start + size, n)
        c = {}
        for k in fields:
            # Direct callers can also pass physical, unscaled event weights.
            if k == "w2" and k not in arrays:
                v = np.square(arrays["w"][start:stop], dtype=np.float64)
            else:
                v = arrays[k][start:stop]
            if stop - start < size:
                pad = np.zeros((size - (stop - start),) + v.shape[1:], dtype=v.dtype)
                v = np.concatenate([v, pad])
            c[k] = v.astype(weight_dtype, copy=False) if k in ("w", "w2") else v
        yield c


def process_info(meta, processes, has_theory):
    """Samples of each process, and the processes with theory weights (all their samples)."""
    names = meta["samples"]
    proc_of = {s: vdata.PROCESS_INDEX[meta["process_of_class"][meta["sample_class"][s]]] for s in names}
    samples_of = {p: [s for s in names if proc_of[s] == p] for p in range(len(stats.PROCESSES))}
    theory = []
    if meta["theory"]:
        for p in range(stats.QCD):
            has = {bool(x) for x in np.unique(has_theory[processes == p])}
            if has == {True, False}:
                raise RuntimeError(f"process {stats.PROCESSES[p]} mixes samples with and without theory weights")
            if has == {True}:
                theory.append(p)
    return {"samples_of": samples_of, "sample_index_of": {p: [names.index(s) for s in v] for p, v in samples_of.items()},
            "theory_processes": tuple(theory)}


def make_setup(cfg, meta, n_ratios, n_sr, processes):
    edges = np.asarray(meta["edges"])
    centres = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = cfg["mass"]["window"]
    window_bins = tuple(int(j) for j in np.nonzero((centres > lo) & (centres < hi))[0])
    qcd_ranges = cfg.get("numerical_profile", {}).get("qcd_ranges", "legacy")
    if qcd_ranges not in ("legacy", "combine"):
        raise ValueError(f"Unknown QCD profile ranges: {qcd_ranges}")
    shape_weight = float(cfg.get("finetune", {}).get("qcd_shape_weight", 0.0))
    support_weight = float(cfg.get("finetune", {}).get("qcd_support_weight", 0.0))
    if not np.isfinite(shape_weight) or shape_weight < 0:
        raise ValueError("QCD shape weight must be finite and nonnegative")
    if shape_weight and (n_sr < 2 or not window_bins or window_bins[0] == 0 or window_bins[-1] == len(centres) - 1):
        raise ValueError("Shared QCD shape closure needs two SRs, both sidebands and a signal window")
    if not np.isfinite(support_weight) or support_weight < 0:
        raise ValueError("QCD support weight must be finite and nonnegative")
    if support_weight and (cfg["min_region_events"] <= 0 or not window_bins
                           or window_bins[0] == 0 or window_bins[-1] == len(centres) - 1):
        raise ValueError("QCD support needs a positive effective-count target and all three mass bands")
    xsec = (json.loads(cfg.resolve(cfg["xsec_unc_json"]).read_text())["uncertainties"]
            if "xsec" in cfg["nuisances"] else {})
    from fnmatch import fnmatchcase

    def unc(s):
        vals = {v for pat, v in xsec.items() if fnmatchcase(s, pat)}
        if len(vals) != 1:
            raise RuntimeError(f"xsec_unc_json: {len(vals)} distinct values match sample {s}")
        return float(vals.pop())

    lay = vobj.Layout(n_regions=n_sr + 1, n_bins=len(edges) - 1, n_samples=len(meta["samples"]),
                      n_ratios=n_ratios, jet_variations=tuple(cfg["jet_variations"]),
                      window_bins=window_bins, theory=bool(meta["theory"]),
                      smooth_vv=float(cfg["smooth_vv"]) if cfg["smooth_vv"] else 0.0,
                      qcd_shape_closure=shape_weight > 0, qcd_support=support_weight > 0)
    setup = {"process_info": processes,
             "xsec_unc": {s: unc(s) for p in (1, 2, 3) for s in processes["samples_of"][p]}
             if "xsec" in cfg["nuisances"] else {},
             "min_region_events": cfg["min_region_events"], "lumi_unc": cfg["lumi_unc"],
             "trigger_unc": cfg["trigger_unc"], "nuisances": tuple(cfg["nuisances"]),
             "tfmc_order": cfg["tfmc_order"], "edges": edges, "lambda_spur": cfg["lambda_spur"],
             "clip_kappas": True, "qcd_shape_weight": shape_weight, "qcd_support_weight": support_weight,
             "qcd_bounds": qcd_ranges == "combine"}
    return lay, setup


# --------------------------------------------------------------------------- statistics passes


class StatsRunner:
    """Pass 1 (statistics) and pass 2 (vector-Jacobian products) over all chunks."""

    def __init__(self, lay, nominal, jets, chunk_size, weight_dtype=np.float32, base_stats=None):
        self.lay = lay
        self.base_stats = base_stats
        self.nominal = list(chunks(nominal, NOMINAL_FIELDS, chunk_size, weight_dtype))
        self.jets = [list(chunks(a, JET_FIELDS, chunk_size, weight_dtype)) for a in jets]
        lay_ = lay

        @eqx.filter_jit
        def nom_stats(net, c, tau, hard):
            return vobj.nominal_chunk_stats(net, c, tau, hard, lay_)

        @eqx.filter_jit
        def jet_stats(net, c, tau, hard, v):
            return vobj.jet_chunk_stats(net, c, tau, hard, lay_, v)

        @eqx.filter_jit
        def nom_vjp(net, c, tau, g):
            values, reverse = eqx.filter_vjp(lambda n: vobj.nominal_chunk_stats(n, c, tau, False, lay_), net)
            cotangent = jax.tree_util.tree_map(lambda grad, value: grad.astype(value.dtype), g, values)
            return reverse(cotangent)[0]

        @eqx.filter_jit
        def jet_vjp(net, c, tau, v, g):
            values, reverse = eqx.filter_vjp(lambda n: vobj.jet_chunk_stats(n, c, tau, False, lay_, v), net)
            cotangent = jax.tree_util.tree_map(lambda grad, value: grad.astype(value.dtype), g, values)
            return reverse(cotangent)[0]

        self._nom, self._jet, self._nom_vjp, self._jet_vjp = nom_stats, jet_stats, nom_vjp, jet_vjp

    def statistics(self, net, tau, hard):
        tau = jnp.asarray(tau, dtype=jnp.float32)
        # Promote before adding chunks so signed sums enter the likelihood in float64.
        st = None
        for c in self.nominal:
            s = self._nom(net, c, tau, hard)
            s = jax.tree_util.tree_map(lambda value: value.astype(jnp.float64), s)
            st = s if st is None else jax.tree_util.tree_map(jnp.add, st, s)
        V = len(self.lay.jet_variations)
        st["Yjet"] = jnp.zeros((V, len(stats.PROCESSES), self.lay.n_regions), dtype=jnp.float64)
        st["Y2jet"] = jnp.zeros_like(st["Yjet"])
        for v, cs in enumerate(self.jets):
            v_arr = jnp.int32(v)
            for c in cs:
                s = self._jet(net, c, tau, hard, v_arr)
                st["Yjet"] = st["Yjet"] + s["Yjet"]
                st["Y2jet"] = st["Y2jet"] + s["Y2jet"]
        return vobj.add_fail_base_stats(st, self.base_stats)

    def backprop(self, net, tau, g):
        tau = jnp.asarray(tau, dtype=jnp.float32)
        g_jet = {"Yjet": g["Yjet"], "Y2jet": g["Y2jet"]}
        g_nom = {k: value for k, value in g.items() if k not in g_jet}
        grads = None
        for c in self.nominal:
            gr = self._nom_vjp(net, c, tau, g_nom)
            grads = gr if grads is None else jax.tree_util.tree_map(lambda a, b: a + b if a is not None else None,
                                                                    grads, gr, is_leaf=lambda x: x is None)
        for v, cs in enumerate(self.jets):
            v_arr = jnp.int32(v)
            for c in cs:
                gr = self._jet_vjp(net, c, tau, v_arr, g_jet)
                grads = jax.tree_util.tree_map(lambda a, b: a + b if a is not None else None, grads, gr,
                                               is_leaf=lambda x: x is None)
        return grads


# --------------------------------------------------------------------------- pre-training


def class_weights(arrays, n_classes, cap):
    w = np.abs(arrays["w"]).astype(np.float64)
    out = np.zeros_like(w)
    for c in range(n_classes):
        m = arrays["cls"] == c
        if not m.any():
            continue
        wc = w[m]
        wc = np.minimum(wc, cap * wc.mean())
        out[m] = wc / wc.sum()
    return out / out.sum() * len(out)


def physical_sample_class_weights(arrays, cap, scales, sample_names):
    """Positive CE weights with sample shares set by the signed expected selected yield."""
    physical = np.asarray(arrays["w"], dtype=np.float64)
    sample = arrays["sample"]
    labels = arrays["cls"]
    magnitude = np.abs(physical)
    count = np.bincount(sample, minlength=len(scales))
    signed = np.bincount(sample, weights=physical, minlength=len(scales))
    invalid = np.flatnonzero((count > 0) & (signed < 0))
    if invalid.size:
        names = ", ".join(sample_names[i] for i in invalid)
        raise ValueError(f"Negative selected training yield for samples: {names}")
    absolute = np.bincount(sample, weights=magnitude, minlength=len(scales))
    mean = np.divide(absolute, count, out=np.zeros_like(absolute), where=count > 0)
    clipped = np.minimum(magnitude, cap * mean[sample])
    mass = np.bincount(sample, weights=clipped, minlength=len(scales))
    factor = np.divide(signed * scales, mass, out=np.zeros_like(mass), where=mass > 0)
    weighted = clipped * factor[sample]
    class_mass = np.bincount(labels, weights=weighted)
    if not np.all(np.isfinite(class_mass[labels]) & (class_mass[labels] > 0)):
        raise ValueError("Selected training class has no finite positive expected yield")
    return weighted / class_mass[labels] * (len(weighted) / np.count_nonzero(class_mass))


def supervised_weights(cfg, train, val, n_classes, archive_meta):
    pc = cfg["pretrain"]
    boosts = pc.get("qcd_sample_scales", {} if cfg.get("classifier_subclasses") else None)
    if boosts is None:
        wt = class_weights(train, n_classes, pc["weight_cap"])
        wv = class_weights(val, n_classes, pc["weight_cap"])
    else:
        samples = archive_meta["samples"]
        scales = np.ones(len(samples))
        for name, multiplier in boosts.items():
            if (archive_meta["sample_class"].get(name) != "QCD" or type(multiplier) not in (int, float)
                    or not np.isfinite(multiplier) or multiplier < 1):
                raise ValueError(f"Expected an upweight of a registered QCD sample: {name}={multiplier}")
            scales[samples.index(name)] = multiplier
        wt = physical_sample_class_weights(train, pc["weight_cap"], scales, samples)
        # Compare models with the same physical sample shares during early stopping.
        wv = physical_sample_class_weights(val, pc["weight_cap"], np.ones_like(scales), samples)
    return wt, wv, boosts


def preprocessing_mode(settings):
    mode = settings.get("preprocessing", "legacy_trainable_physical")
    if mode not in ("legacy_trainable_physical", "frozen_physical", "frozen_class_balanced"):
        raise ValueError(f"Unknown supervised preprocessing mode: {mode}")
    return mode


def pretrain(cfg, net, train, val, log_every=1, *, archive_meta=None, weights=None):
    pc = cfg["pretrain"]
    mode = preprocessing_mode(pc)
    if weights is None:
        weights = supervised_weights(cfg, train, val, net.class_head.out_features, archive_meta)
    wt, wv, boosts = weights

    def trainable(network):
        params = eqx.filter(network, eqx.is_inexact_array)
        if mode != "legacy_trainable_physical":
            params = eqx.tree_at(lambda model: model.pre, params, replace_fn=lambda _: None)
        return params

    opt = optax.adam(pc["learning_rate"])
    state = opt.init(trainable(net))

    def ce(net, X, y, w):
        logits = net.class_logits(X)
        return jnp.sum(w * -jax.nn.log_softmax(logits)[jnp.arange(len(y)), y]) / jnp.sum(w)

    @eqx.filter_jit
    def step(net, state, X, y, w):
        loss, g = eqx.filter_value_and_grad(ce)(net, X, y, w)
        upd, state = opt.update(trainable(g), state, trainable(net))
        return eqx.apply_updates(net, upd), state, loss

    @eqx.filter_jit
    def eval_loss(net, X, y, w):
        logits = net.class_logits(X)
        return jnp.sum(w * -jax.nn.log_softmax(logits)[jnp.arange(len(y)), y]), jnp.sum(w)

    def val_loss(net):
        tot = norm = 0.0
        for s in range(0, len(wv), pc["batch_size"] * 4):
            sl = slice(s, s + pc["batch_size"] * 4)
            a, b = eval_loss(net, val["X"][sl], val["cls"][sl].astype(np.int32), wv[sl].astype(np.float32))
            tot, norm = tot + float(a), norm + float(b)
        return tot / norm

    rng = np.random.default_rng(pc["seed"])
    best, best_net, bad = np.inf, net, 0
    best_epoch = None
    history = []
    bs = pc["batch_size"]
    for epoch in range(pc["epochs"]):
        order = rng.permutation(len(wt))
        n_full = len(order) // bs
        if n_full == 0:
            raise ValueError(f"Pre-training batch size {bs} exceeds the {len(order)} training rows")
        losses = []
        for b in range(n_full):
            idx = np.sort(order[b * bs:(b + 1) * bs])
            net, state, loss = step(net, state, train["X"][idx], train["cls"][idx].astype(np.int32),
                                    wt[idx].astype(np.float32))
            losses.append(float(loss))
        vl = val_loss(net)
        if not (np.isfinite(vl) and np.all(np.isfinite(losses))):
            raise RuntimeError(f"Pre-training epoch {epoch}: non-finite cross-entropy")
        training_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "training_loss": training_loss, "validation_loss": vl})
        log(f"  pretrain epoch {epoch}: train {training_loss:.5f} val {vl:.5f}")
        if vl < best - 1e-5:
            best, best_net, bad = vl, net, 0
            best_epoch = epoch
        else:
            bad += 1
            if bad >= pc["patience"]:
                break
    info = {"val_loss": best, "best_epoch": best_epoch, "epochs": history, "preprocessing": mode}
    if boosts is not None:
        info.update(sample_composition="signed_selected_yield", qcd_sample_scales=boosts)
    return best_net, info


# --------------------------------------------------------------------------- fine-tuning


def finetune(cfg, net, lay, setup, train_runner, val_runner, out_dir):
    fc = cfg["finetune"]
    opt = optax.adam(fc["learning_rate"])
    params = eqx.filter(net, eqx.is_inexact_array)
    # the preprocessor is fixed
    params = eqx.tree_at(lambda m: m.pre, params, replace_fn=lambda _: None)
    state = opt.init(params)
    boxes = isinstance(net, BoxNetwork)
    cut_scale = box_threshold_rate(cfg) / fc["learning_rate"] if boxes else 1.0
    loss_grad = jax.jit(jax.value_and_grad(
        lambda st: vobj.objective(st, lay, setup, paired=boxes, regularize=True), has_aux=True))
    loss_only = jax.jit(lambda st: vobj.objective(st, lay, setup, paired=True, regularize=True))
    profile_device = jax.devices("cpu")[0]
    candidates = out_dir / "hard_candidates"
    candidates.mkdir()
    history = []
    best = (np.inf, net, None)
    steps = fc["steps"]
    for it in range(steps + 1):
        frac = min(it / max(fc["anneal_fraction"] * steps, 1), 1.0)
        tau = float(fc["tau_start"] * (fc["tau_end"] / fc["tau_start"]) ** frac)
        if it % fc["eval_every"] == 0 or it == steps:
            st_val = {name: np.asarray(value) for name, value in val_runner.statistics(net, tau, True).items()}
            vl, vaux = loss_only(jax.device_put(st_val, profile_device))
            rec = {"step": it, "tau": tau, "val_loss": float(vl), **{f"val_{k}": np.asarray(v).tolist()
                                                                      for k, v in vaux.items()}}
            if boxes:
                rec["thresholds"] = np.asarray(net.cuts).tolist()
            candidate = candidates / f"step_{it:03d}"
            with candidate.with_suffix(".npz").open("xb") as output:
                np.savez(output, **st_val)
            with candidate.with_suffix(".eqx").open("xb") as output:
                eqx.tree_serialise_leaves(output, net)
            with candidate.with_suffix(".json").open("x") as output:
                json.dump(rec, output, indent=1)
            if float(vl) < best[0] and bool(vaux["fit_ok"]):
                best = (float(vl), net, rec)
            log(f"  step {it} tau {tau:.3f}: val hard Z {float(vaux['Z']):.4f} Z_spur {float(vaux['Z_spur']):+.3f} "
                f"loss {float(vl):.4f} fit_ok {bool(vaux['fit_ok'])} "
                f"JS(pass,fail) {float(vaux['qcd_js_pass_fail']):.4f} "
                f"background deviance {float(vaux['background_saturated_deviance']):.4f} "
                f"spurious mu {float(vaux['mu_spur']):+.4f} "
                f"at bound {bool(vaux.get('spurious_mu_at_bound', False))}")
        if it == steps:
            history.append(rec)
            break
        st = train_runner.statistics(net, tau, False)
        (loss, aux), g = loss_grad(st)
        if not (bool(aux["fit_ok"]) and np.isfinite(float(loss))):
            checks = ", ".join(f"{key}={bool(aux[key])}" for key in
                               ("tfmc_ok", "qcd_regions_ok", "nuisance_inputs_ok", "asimov_fit_ok",
                                "spurious_null_fit_ok", "spurious_free_fit_ok", "qcd_shape_ok") if key in aux)
            _failed_step(out_dir, it, tau, st, aux, f"the training fit lacks a finite, converged loss ({checks})")
        if not bool(_finite_gradients(g)):
            _failed_step(out_dir, it, tau, st, aux, "the derivative with respect to the statistics is non-finite")
        grads = train_runner.backprop(net, tau, g)
        grads = eqx.tree_at(lambda m: m.pre, grads, replace_fn=lambda _: None)
        if not bool(_finite_gradients(grads)):
            _failed_step(out_dir, it, tau, st, aux, "the network gradient is non-finite")
        upd, state = opt.update(eqx.filter(grads, eqx.is_inexact_array), state)
        if cut_scale != 1.0:
            upd = eqx.tree_at(lambda model: model.cuts, upd, upd.cuts * cut_scale)
        net = eqx.apply_updates(net, upd)
        rec_t = {"step": it, "tau": tau, "loss": float(loss), **{k: np.asarray(v).tolist() for k, v in aux.items()}}
        if boxes:
            rec_t.update(threshold_grad_norm=float(jnp.linalg.norm(grads.cuts)),
                         classifier_head_grad_norm=float(jnp.linalg.norm(grads.class_head.weight)),
                         threshold_update_norm=float(jnp.linalg.norm(upd.cuts)),
                         classifier_head_update_norm=float(jnp.linalg.norm(upd.class_head.weight)))
        history.append(rec_t)
        if it % fc["eval_every"] == 0:
            log(f"  step {it}: train soft Z {float(aux['Z']):.4f} Z_spur {float(aux['Z_spur']):+.3f} loss {float(loss):.4f}")
    with (out_dir / "finetune_history.json").open("x") as output:
        json.dump(history, output, indent=1)
    if best[2] is None:
        raise RuntimeError("Fine-tuning produced no checkpoint with a converged validation fit")
    with (out_dir / "finetuned.eqx").open("xb") as output:
        eqx.tree_serialise_leaves(output, best[1])
    return best


# --------------------------------------------------------------------------- driver


def box_threshold_rate(cfg):
    rate = float(cfg["box_regions"].get("threshold_learning_rate", cfg["finetune"]["learning_rate"]))
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Box threshold learning rate must be finite and positive")
    return rate


def box_start(cfg, classifier, checkpoint, layout, training_folds, validation_folds):
    settings = cfg["box_regions"]
    source = cfg.resolve(settings["seeds"])
    contents = source.read_bytes()
    entry = json.loads(contents)["by_category"][layout["category"]]
    if "by_fold" in entry:
        entry = entry["by_fold"][str(layout["fold"])]
    expected = {"model_fold": layout["fold"], "training_folds": training_folds,
                "validation_folds": validation_folds, "signal_order": layout["signal_classes"],
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    if any(entry.get(name) != value for name, value in expected.items()):
        raise ValueError(f"{source}: box seed differs from the checkpoint or its fold partition")
    backgrounds = entry["background_order"]
    expected_backgrounds = set(layout["class_names"]) - set(layout["signal_classes"])
    if len(backgrounds) != len(expected_backgrounds) or set(backgrounds) != expected_backgrounds:
        raise ValueError(f"{source}: box seeds must include each background score once")
    matches = [candidate for candidate in entry["candidates"] if candidate["name"] == settings["candidate"]]
    if len(matches) != 1:
        raise ValueError(f"{source}: expected one named box candidate for the category and fold")
    candidate = matches[0]
    if len(candidate["thresholds"]) != layout["n_regions"] - 1:
        raise ValueError(f"{source}: box seed region count differs from the configuration")
    temperature = settings.get("temperature_scale", 0.25)
    indices = [layout["class_names"].index(name) for name in backgrounds]
    priors = candidate.get("background_priors", ())
    network = BoxNetwork.from_classifier(classifier, candidate["thresholds"], indices, candidate["priority"], temperature,
                                         priors)
    metadata = dict(layout, region_head="class_boxes", indicator_columns=network.pre.indicator_columns,
                    compute_dtype=str(network.cuts.dtype), background_order=backgrounds,
                    priority=candidate["priority"], temperature_scale=temperature,
                    threshold_learning_rate=box_threshold_rate(cfg),
                    seed_path=str(source), seed_sha256=hashlib.sha256(contents).hexdigest(),
                    seed_candidate=candidate["name"], initial_thresholds=candidate["thresholds"])
    if priors:
        metadata["background_priors"] = priors
    return network, metadata


def run(cfg, category, test_fold, stages=("pretrain", "finetune")):
    out_dir = cfg.output_dir / "models" / category / f"fold{test_fold}"
    if "pretrain" in stages:
        out_dir.mkdir(parents=True)
    elif "finetune" in stages:
        for name in ("finetuned.eqx", "finetuned_model.json", "finetune_history.json", "train_info.json", "hard_candidates"):
            if (out_dir / name).exists():
                raise FileExistsError(out_dir / name)
    split_classes = cfg.get("classifier_subclasses")
    with_variance = "finetune" in stages
    if with_variance:
        meta, arrays = vdata.load(cfg, category, "train", configurations=("nominal",))
    else:
        fields = ("X", "w", "fold", "cls")
        if split_classes or cfg["pretrain"].get("qcd_sample_scales") is not None:
            fields += ("sample",)
        meta, arrays = vdata.load(cfg, category, "train", configurations=("nominal",), fields=fields)
    intended_fold = meta.get("training_model_fold", test_fold)
    if type(intended_fold) is not int or intended_fold != test_fold:
        raise ValueError(f"{category}: training archive belongs to model fold {intended_fold}")
    kfold = cfg["kfold"]
    tr_f, va_f, _ = fold_sets(kfold, test_fold)
    nominal = arrays["nominal"]
    train = select(nominal, tr_f, kfold, with_variance=with_variance)
    val = select(nominal, va_f, kfold, with_variance=with_variance)
    n_sr = cfg["categories"][category]["n_sr"]
    if with_variance:
        processes = process_info(meta, nominal["proc"], nominal["has_theory"])
        lay, setup = make_setup(cfg, meta, nominal["ratios"].shape[1], n_sr, processes)
    del nominal, arrays
    class_names = meta["class_names"]
    if split_classes:
        groups = cfg.classifier_groups()
        class_names = list(groups)
        indices = cfg.classifier_sample_indices(meta["samples"], groups)
        if "pretrain" in stages:
            for name, block in (("training", train), ("validation", val)):
                block["cls"] = indices[block["sample"]]
                represented = np.bincount(block["cls"], weights=block["w"], minlength=len(class_names)) > 0
                if not represented.all():
                    missing = ", ".join(np.asarray(class_names)[~represented])
                    raise ValueError(f"{category} fold {test_fold}: no positive {name} yield for {missing}")
    log(f"{category} fold {test_fold}: train folds {tr_f} ({len(train['w'])} events), validation {va_f} "
        f"({len(val['w'])})")
    layout = {"features": meta["features"], "class_names": class_names,
              "signal_classes": cfg["signal_classes"], "hidden": cfg["hidden"], "n_regions": n_sr + 1,
              "category": category, "fold": test_fold}
    info = {"category": category, "test_fold": test_fold, "train_folds": tr_f, "val_folds": va_f}
    if "pretrain" in stages:
        key = jax.random.PRNGKey(cfg["pretrain"]["seed"] + test_fold)
        mode = preprocessing_mode(cfg["pretrain"])
        weights = supervised_weights(cfg, train, val, len(class_names), meta)
        fit_weight = weights[0] if mode == "frozen_class_balanced" else train["w"]
        pre = Preprocessor.fit(train["X"], fit_weight, meta["features"], meta["clip_ranges"], meta["log_transform"],
                               cfg["pretrain"].get("missing_values"))
        layout.update(preprocessing=mode, preprocessing_missing_values=[list(pair) for pair in pre.missing_values])
        signal_classes = [class_names.index(c) for c in cfg["signal_classes"]]
        net = Network(pre, cfg["hidden"], len(class_names), n_sr + 1, signal_classes, key, dtype=jnp.float32)
        net, pinfo = pretrain(cfg, net, train, val, weights=weights)
        with (out_dir / "pretrained.eqx").open("xb") as output:
            eqx.tree_serialise_leaves(output, net)
        with (out_dir / "model.json").open("x") as output:
            json.dump(dict(layout, indicator_columns=net.pre.indicator_columns, compute_dtype=str(net.region_t.dtype)),
                      output, indent=1)
        info["pretrain"] = pinfo
    else:
        net, saved_layout = load_network(out_dir / "pretrained.eqx")
        if any(saved_layout.get(k) != v for k, v in layout.items()):
            raise RuntimeError("The pre-trained checkpoint layout differs from the fine-tuning configuration")
        for key in ("preprocessing", "preprocessing_missing_values"):
            if key in saved_layout:
                layout[key] = saved_layout[key]
    if "finetune" in stages:
        box_layout = None
        if cfg.get("box_regions") is None:
            sig = train["proc"] == 0
            features = train["X"][sig]
            d = np.concatenate([np.asarray(net.signal_logodds(net.class_logits(features[s:s + 200000])))
                                for s in range(0, len(features), 200000)])
            net = init_thresholds(net, d, train["w"][sig], n_sr)
        else:
            net, box_layout = box_start(cfg, net, out_dir / "pretrained.eqx", layout, tr_f, va_f)
            log(f"Joint class-box fine-tuning from {box_layout['seed_candidate']} in {box_layout['seed_path']}")
        jets_tr, jets_va = [], []
        for variation in cfg["jet_variations"]:
            variation_meta, arrays = vdata.load(cfg, category, "train", configurations=(variation,),
                                                fields=(*JET_FIELDS, "fold"))
            if variation_meta != meta:
                raise RuntimeError(f"{category}: training archive metadata changed during loading")
            jets_tr.append(select(arrays[variation], tr_f, kfold))
            jets_va.append(select(arrays[variation], va_f, kfold))
            del arrays
        cs = cfg["finetune"]["chunk_size"]
        tr_run = StatsRunner(lay, train, jets_tr, cs)
        va_run = StatsRunner(lay, val, jets_va, cs, weight_dtype=np.float64)
        best_loss, net_best, rec = finetune(cfg, net, lay, setup, tr_run, va_run, out_dir)
        info["finetune"] = {"best_val_loss": best_loss, "best": rec}
        if box_layout is not None:
            with (out_dir / "finetuned_model.json").open("x") as output:
                json.dump(box_layout, output, indent=1, allow_nan=False)
    info_path = out_dir / ("train_info.json" if "finetune" in stages else "pretrain_info.json")
    with info_path.open("x") as output:
        json.dump(info, output, indent=1, default=float)
    log(f"{category} fold {test_fold}: done -> {out_dir}")
    return out_dir
