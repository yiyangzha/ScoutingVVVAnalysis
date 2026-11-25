"""The network: feature preprocessing, a shared MLP body, a 6-class head (supervised pre-training)
and a (K+1)-region head (fail + K signal regions) used by the significance fine-tuning.

Preprocessing follows the BDT inputs (clip ranges and log transforms of the training config), then
standardises each feature over its valid entries; a sentinel value (< -990, a missing object) maps to
0 and sets a missing-indicator input for the features that have sentinels.

Region head: logits_r = ordinal_r(d) + W_r . h, with d the pre-trained signal log-odds
log(p_VVV + p_VH) - log(1 - p_VVV - p_VH), ordinal_r(d) = r a d - a sum_{s <= r} t_s (ordered slices of d
at the thresholds t_1 < ... < t_K, sharpness a) and W initialised to zero: the fine-tuning starts from
signal-score slices (doppio's multi-threshold) and can move to any partition.
"""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

SENTINEL = -990.0


class Preprocessor(eqx.Module):
    lo: jax.Array
    hi: jax.Array
    log_mask: jax.Array
    mean: jax.Array
    std: jax.Array
    indicator_columns: tuple[int, ...] = eqx.field(static=True)

    @classmethod
    def fit(cls, X, w, features, clip_ranges, log_transform):
        lo = np.array([clip_ranges.get(f, [None, None])[0] if clip_ranges.get(f) else -np.inf for f in features],
                      dtype=np.float64)
        hi = np.array([clip_ranges.get(f, [None, None])[1] if clip_ranges.get(f) else np.inf for f in features],
                      dtype=np.float64)
        lo = np.where(np.isnan(lo.astype(float)), -np.inf, lo)
        hi = np.where(np.isnan(hi.astype(float)), np.inf, hi)
        log_mask = np.array([f in set(log_transform) for f in features])
        Z, valid = _transform(np.asarray(X, np.float64), lo, hi, log_mask)
        aw = np.abs(np.asarray(w, np.float64))
        mean, std = np.zeros(len(features)), np.ones(len(features))
        for j in range(len(features)):
            v = valid[:, j]
            if v.any():
                ww = aw[v] / aw[v].sum()
                mean[j] = float((ww * Z[v, j]).sum())
                std[j] = float(np.sqrt(max((ww * (Z[v, j] - mean[j]) ** 2).sum(), 1e-12)))
        indicator_columns = tuple(np.flatnonzero((~valid).any(axis=0)).tolist())
        return cls(jnp.asarray(lo, jnp.float32), jnp.asarray(hi, jnp.float32), jnp.asarray(log_mask),
                   jnp.asarray(mean, jnp.float32), jnp.asarray(std, jnp.float32), indicator_columns)

    @property
    def n_inputs(self):
        return self.lo.shape[0] + len(self.indicator_columns)

    def __call__(self, X):
        valid = ~(X < SENTINEL)
        Z = jnp.clip(X, self.lo, self.hi)
        Z = jnp.where(self.log_mask & (Z > 0), jnp.log(jnp.maximum(Z, 1e-30)), Z)
        Z = jnp.where(valid, (Z - self.mean) / self.std, 0.0)
        Z = jnp.clip(Z, -8.0, 8.0)
        indices = jnp.asarray(self.indicator_columns, dtype=jnp.int32)
        miss = jnp.take(~valid, indices, axis=1).astype(jnp.float32)
        return jnp.concatenate([Z, miss], axis=1)


def _transform(X, lo, hi, log_mask):
    valid = ~(X < SENTINEL)
    Z = np.clip(X, lo, hi)
    pos = log_mask[None, :] & (Z > 0)
    Z = np.where(pos, np.log(np.where(pos, Z, 1.0)), Z)
    return Z, valid


class Network(eqx.Module):
    pre: Preprocessor
    body: list
    class_head: eqx.nn.Linear
    region_w: eqx.nn.Linear
    region_a: jax.Array  # sharpness of the ordinal slices
    region_t: jax.Array  # K thresholds (as t_1 and K-1 log-increments, so they stay ordered)
    signal_classes: tuple = eqx.field(static=True)

    def __init__(self, pre, hidden, n_classes, n_regions, signal_classes, key):
        keys = jax.random.split(key, len(hidden) + 2)
        sizes = [pre.n_inputs] + list(hidden)
        self.pre = pre
        self.body = [eqx.nn.Linear(a, b, key=k) for a, b, k in zip(sizes[:-1], sizes[1:], keys)]
        self.class_head = eqx.nn.Linear(sizes[-1], n_classes, key=keys[-2])
        lin = eqx.nn.Linear(sizes[-1], n_regions, key=keys[-1])
        self.region_w = eqx.tree_at(lambda m: (m.weight, m.bias), lin,
                                    (jnp.zeros_like(lin.weight), jnp.zeros_like(lin.bias)))
        self.region_a = jnp.asarray(4.0)
        self.region_t = jnp.zeros(n_regions - 1)
        self.signal_classes = tuple(signal_classes)

    def features(self, X):
        h = self.pre(X)
        for layer in self.body:
            h = jax.nn.silu(jax.vmap(layer)(h))
        return h

    def class_logits(self, X):
        return jax.vmap(self.class_head)(self.features(X))

    def signal_logodds(self, logits):
        logp = jax.nn.log_softmax(logits, axis=-1)
        s = jax.nn.logsumexp(logp[:, list(self.signal_classes)], axis=-1)
        b = jnp.log1p(-jnp.exp(jnp.minimum(s, -1e-7)))
        return s - b

    def thresholds(self):
        t = self.region_t
        return jnp.concatenate([t[:1], t[:1] + jnp.cumsum(jnp.exp(t[1:]))])

    def region_logits(self, X):
        h = self.features(X)
        d = self.signal_logodds(jax.vmap(self.class_head)(h))
        t = self.thresholds()
        k = jnp.arange(len(t) + 1)
        cum = jnp.concatenate([jnp.zeros(1), jnp.cumsum(t)])
        ordinal = self.region_a * (k[None, :] * d[:, None] - cum[None, :])
        return ordinal + jax.vmap(self.region_w)(h)


def init_thresholds(net, d_signal, w_signal, n_sr):
    """Region thresholds at signal-weighted quantiles of d: the top 50 % of the signal split into n_sr
    slices of equal signal (the lower half is the fail region)."""
    order = np.argsort(d_signal)
    cw = np.cumsum(np.abs(w_signal[order]))
    cw /= cw[-1]
    qs = np.linspace(0.5, 1.0, n_sr + 1)[:-1]
    t = np.array([d_signal[order][np.searchsorted(cw, q)] for q in qs], dtype=np.float64)
    t = np.maximum.accumulate(t + np.arange(n_sr) * 1e-3)
    raw = np.concatenate([t[:1], np.log(np.maximum(np.diff(t), 1e-3))])
    return eqx.tree_at(lambda m: m.region_t, net, jnp.asarray(raw, dtype=net.region_t.dtype))


def load_network(checkpoint):
    """Reload a fold model from its checkpoint and saved static input layout."""
    checkpoint = Path(checkpoint)
    layout = json.loads((checkpoint.parent / "model.json").read_text())
    n_features = len(layout["features"])
    feature_template = jnp.zeros(n_features, dtype=jnp.float32)
    preprocessing = Preprocessor(feature_template, feature_template, jnp.zeros(n_features, dtype=bool),
                                 feature_template, feature_template, tuple(layout["indicator_columns"]))
    signal_classes = [layout["class_names"].index(c) for c in layout["signal_classes"]]
    net = Network(preprocessing, layout["hidden"], len(layout["class_names"]), layout["n_regions"], signal_classes,
                  jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(checkpoint, net), layout
