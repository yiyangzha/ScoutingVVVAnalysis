"""Supervised pre-training (6 classes) and significance fine-tuning of one category and test fold.

Folds: events are in fold event % K. For test fold f the validation fold is (f + 1) % K and the other
K - 2 folds train; the weights of a fold subset are scaled by K / (number of its folds) so that every
subset represents the full luminosity.

Pre-training: weighted cross-entropy with class-balanced |weights| (each class sums to the same total,
event weights capped at cap x the class mean), Adam, early stopping on the validation loss.

Fine-tuning: the loss of vvv_diffopt.objective (-Z_A + lambda Z_spur^2) on the training folds with
soft regions (softmax of the region logits / tau, tau annealed), full batch: pass 1 accumulates the
statistics chunk by chunk, the loss and its gradient with respect to the statistics follow, pass 2
back-propagates through every chunk (vector-Jacobian products). Every eval_every steps the hard
regions of the validation folds are evaluated with the same objective; the checkpoint with the best
validation loss is kept.
"""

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
from vvv_diffopt.model import Network, Preprocessor, init_thresholds

NOMINAL_FIELDS = ("X", "mbin", "w", "proc", "sample", "ratios")
JET_FIELDS = ("X", "mbin", "w", "proc")


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- data handling


def fold_sets(kfold, test_fold):
    val = (test_fold + 1) % kfold
    train = [f for f in range(kfold) if f not in (test_fold, val)]
    return train, [val], [test_fold]


def select(arrays, folds, kfold):
    """Events of the given folds, weights x kfold / len(folds)."""
    m = np.isin(arrays["fold"], folds)
    out = {k: v[m] for k, v in arrays.items()}
    out["w"] = out["w"] * (kfold / len(folds))
    return out


def chunks(arrays, fields, size):
    """Fixed-size chunks (the last one padded with zero weights), as device-ready dicts."""
    n = len(arrays["w"])
    for start in range(0, max(n, 1), size):
        stop = min(start + size, n)
        c = {}
        for k in fields:
            v = arrays[k][start:stop]
            if stop - start < size:
                pad = np.zeros((size - (stop - start),) + v.shape[1:], dtype=v.dtype)
                v = np.concatenate([v, pad])
            c[k] = v
        c["w"] = c["w"].astype(np.float32)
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
                      smooth_vv=float(cfg["smooth_vv"]) if cfg["smooth_vv"] else 0.0)
    setup = {"process_info": processes,
             "xsec_unc": {s: unc(s) for p in (1, 2, 3) for s in processes["samples_of"][p]}
             if "xsec" in cfg["nuisances"] else {},
             "min_region_events": cfg["min_region_events"], "lumi_unc": cfg["lumi_unc"],
             "trigger_unc": cfg["trigger_unc"], "nuisances": tuple(cfg["nuisances"]),
             "tfmc_order": cfg["tfmc_order"], "edges": edges, "lambda_spur": cfg["lambda_spur"],
             "clip_kappas": True}
    return lay, setup


# --------------------------------------------------------------------------- statistics passes


class StatsRunner:
    """Pass 1 (statistics) and pass 2 (vector-Jacobian products) over all chunks."""

    def __init__(self, lay, nominal, jets, chunk_size):
        self.lay = lay
        self.nominal = list(chunks(nominal, NOMINAL_FIELDS, chunk_size))
        self.jets = [list(chunks(a, JET_FIELDS, chunk_size)) for a in jets]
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
            for c in cs:
                s = self._jet(net, c, tau, hard, v)
                st["Yjet"] = st["Yjet"] + s["Yjet"]
                st["Y2jet"] = st["Y2jet"] + s["Y2jet"]
        return st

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
            for c in cs:
                gr = self._jet_vjp(net, c, tau, v, g_jet)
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


def pretrain(cfg, net, train, val, log_every=1):
    pc = cfg["pretrain"]
    n_classes = len(cfg.training["class_groups"])
    wt = class_weights(train, n_classes, pc["weight_cap"])
    wv = class_weights(val, n_classes, pc["weight_cap"])
    opt = optax.adam(pc["learning_rate"])
    state = opt.init(eqx.filter(net, eqx.is_inexact_array))

    def ce(net, X, y, w):
        logits = net.class_logits(X)
        return jnp.sum(w * -jax.nn.log_softmax(logits)[jnp.arange(len(y)), y]) / jnp.sum(w)

    @eqx.filter_jit
    def step(net, state, X, y, w):
        loss, g = eqx.filter_value_and_grad(ce)(net, X, y, w)
        upd, state = opt.update(g, state, eqx.filter(net, eqx.is_inexact_array))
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
    bs = pc["batch_size"]
    for epoch in range(pc["epochs"]):
        order = rng.permutation(len(wt))
        n_full = len(order) // bs
        losses = []
        for b in range(n_full):
            idx = np.sort(order[b * bs:(b + 1) * bs])
            net, state, loss = step(net, state, train["X"][idx], train["cls"][idx].astype(np.int32),
                                    wt[idx].astype(np.float32))
            losses.append(float(loss))
        vl = val_loss(net)
        log(f"  pretrain epoch {epoch}: train {np.mean(losses):.5f} val {vl:.5f}")
        if vl < best - 1e-5:
            best, best_net, bad = vl, net, 0
        else:
            bad += 1
            if bad >= pc["patience"]:
                break
    return best_net, {"val_loss": best}


# --------------------------------------------------------------------------- fine-tuning


def finetune(cfg, net, lay, setup, train_runner, val_runner, out_dir):
    fc = cfg["finetune"]
    opt = optax.adam(fc["learning_rate"])
    params = eqx.filter(net, eqx.is_inexact_array)
    # the preprocessor is fixed
    params = eqx.tree_at(lambda m: m.pre, params, replace_fn=lambda _: None)
    state = opt.init(params)
    loss_grad = jax.jit(jax.value_and_grad(lambda st: vobj.objective(st, lay, setup), has_aux=True))
    loss_only = jax.jit(lambda st: vobj.objective(st, lay, setup))
    history = []
    best = (np.inf, net, None)
    steps = fc["steps"]
    for it in range(steps + 1):
        frac = min(it / max(fc["anneal_fraction"] * steps, 1), 1.0)
        tau = float(fc["tau_start"] * (fc["tau_end"] / fc["tau_start"]) ** frac)
        if it % fc["eval_every"] == 0 or it == steps:
            st_val = val_runner.statistics(net, tau, True)
            vl, vaux = loss_only(st_val)
            rec = {"step": it, "tau": tau, "val_loss": float(vl), **{f"val_{k}": np.asarray(v).tolist()
                                                                      for k, v in vaux.items()}}
            if float(vl) < best[0] and bool(vaux["fit_ok"]):
                best = (float(vl), net, rec)
            log(f"  step {it} tau {tau:.3f}: val hard Z {float(vaux['Z']):.4f} Z_spur {float(vaux['Z_spur']):+.3f} "
                f"loss {float(vl):.4f} fit_ok {bool(vaux['fit_ok'])}")
        if it == steps:
            history.append(rec)
            break
        st = train_runner.statistics(net, tau, False)
        (loss, aux), g = loss_grad(st)
        if not (bool(aux["fit_ok"]) and np.isfinite(float(loss))):
            raise RuntimeError(f"Fine-tuning step {it}: the profiled training fit did not give a finite, converged loss")
        grads = train_runner.backprop(net, tau, g)
        grads = eqx.tree_at(lambda m: m.pre, grads, replace_fn=lambda _: None)
        upd, state = opt.update(eqx.filter(grads, eqx.is_inexact_array), state)
        net = eqx.apply_updates(net, upd)
        rec_t = {"step": it, "tau": tau, "loss": float(loss), **{k: np.asarray(v).tolist() for k, v in aux.items()}}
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


def run(cfg, category, test_fold, stages=("pretrain", "finetune")):
    out_dir = cfg.output_dir / "models" / category / f"fold{test_fold}"
    if "pretrain" in stages:
        out_dir.mkdir(parents=True)
    elif "finetune" in stages:
        for name in ("finetuned.eqx", "finetune_history.json", "train_info.json"):
            if (out_dir / name).exists():
                raise FileExistsError(out_dir / name)
    meta, arrays = vdata.load(cfg, category, "train")
    kfold = cfg["kfold"]
    tr_f, va_f, _ = fold_sets(kfold, test_fold)
    nominal = arrays["nominal"]
    train, val = select(nominal, tr_f, kfold), select(nominal, va_f, kfold)
    n_sr = cfg["categories"][category]["n_sr"]
    log(f"{category} fold {test_fold}: train folds {tr_f} ({len(train['w'])} events), validation {va_f} "
        f"({len(val['w'])})")
    key = jax.random.PRNGKey(cfg["pretrain"]["seed"] + test_fold)
    pre = Preprocessor.fit(train["X"], train["w"], meta["features"], meta["clip_ranges"], meta["log_transform"])
    signal_classes = [meta["class_names"].index(c) for c in cfg["signal_classes"]]
    net = Network(pre, cfg["hidden"], len(meta["class_names"]), n_sr + 1, signal_classes, key)
    info = {"category": category, "test_fold": test_fold, "train_folds": tr_f, "val_folds": va_f}
    if "pretrain" in stages:
        net, pinfo = pretrain(cfg, net, train, val)
        with (out_dir / "pretrained.eqx").open("xb") as output:
            eqx.tree_serialise_leaves(output, net)
        with (out_dir / "model.json").open("x") as output:
            json.dump({"features": meta["features"], "class_names": meta["class_names"],
                       "signal_classes": cfg["signal_classes"], "hidden": cfg["hidden"], "n_regions": n_sr + 1,
                       "indicator_columns": net.pre.indicator_columns, "category": category, "fold": test_fold},
                      output, indent=1)
        info["pretrain"] = pinfo
    else:
        net = eqx.tree_deserialise_leaves(out_dir / "pretrained.eqx", net)
    if "finetune" in stages:
        # thresholds at signal quantiles of the pre-trained signal log-odds (training events)
        sig = train["proc"] == 0
        d = np.concatenate([np.asarray(net.signal_logodds(net.class_logits(train["X"][sig][s:s + 200000])))
                            for s in range(0, int(sig.sum()), 200000)])
        net = init_thresholds(net, d, train["w"][sig], n_sr)
        processes = process_info(meta, nominal["proc"], nominal["has_theory"])
        lay, setup = make_setup(cfg, meta, nominal["ratios"].shape[1], n_sr, processes)
        jets_tr = [select(arrays[v], tr_f, kfold) for v in cfg["jet_variations"]]
        jets_va = [select(arrays[v], va_f, kfold) for v in cfg["jet_variations"]]
        cs = cfg["finetune"]["chunk_size"]
        tr_run = StatsRunner(lay, train, jets_tr, cs)
        va_run = StatsRunner(lay, val, jets_va, cs)
        best_loss, net_best, rec = finetune(cfg, net, lay, setup, tr_run, va_run, out_dir)
        info["finetune"] = {"best_val_loss": best_loss, "best": rec}
    info_path = out_dir / ("train_info.json" if "finetune" in stages else "pretrain_info.json")
    with info_path.open("x") as output:
        json.dump(info, output, indent=1, default=float)
    log(f"{category} fold {test_fold}: done -> {out_dir}")
    return out_dir
