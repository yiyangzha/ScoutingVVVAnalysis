"""Network architectures, preprocessing, score calibration, XGBoost JAX scorer, and SR heads."""

from __future__ import annotations

import json
import re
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
    missing_values: tuple[tuple[int, float], ...] = eqx.field(static=True, default=())
    frozen: bool = eqx.field(static=True, default=False)
    z_clip: float = eqx.field(static=True, default=8.0)
    log_zero_floor: float | None = eqx.field(static=True, default=None)
    logit_columns: tuple[int, ...] = eqx.field(static=True, default=())

    @classmethod
    def fit(cls, X, w, features, clip_ranges, log_transform, missing_values=None):
        lo, hi, log_mask, missing, Z, valid = _prepare_transform_inputs(
            X, features, clip_ranges, log_transform, missing_values, auto_sentinels=()
        )
        aw = np.abs(np.asarray(w, np.float64))
        mean, std = np.zeros(len(features)), np.ones(len(features))
        for j in range(len(features)):
            v = valid[:, j] & (aw > 0)
            if v.any():
                ww = aw[v] / aw[v].sum()
                mean[j] = float((ww * Z[v, j]).sum())
                std[j] = float(np.sqrt(max((ww * (Z[v, j] - mean[j]) ** 2).sum(), 1e-12)))
        indicator_columns = tuple(np.flatnonzero((~valid).any(axis=0)).tolist())
        return cls(
            jnp.asarray(lo, jnp.float32),
            jnp.asarray(hi, jnp.float32),
            jnp.asarray(log_mask),
            jnp.asarray(mean, jnp.float32),
            jnp.asarray(std, jnp.float32),
            indicator_columns,
            missing,
        )

    @classmethod
    def fit_balanced(
        cls,
        X,
        y,
        w,
        features,
        clip_ranges,
        log_transform,
        n_classes,
        missing_values=None,
        auto_sentinels=(-99.0,),
        z_clip=15.0,
        min_std=1e-4,
        log_zero_floor=0.01,
        expand_bounded_logits=False,
    ):
        """Fit class-balanced frozen standardization with automatic sentinel masking."""
        lo, hi, log_mask, missing, Z, valid = _prepare_transform_inputs(
            X,
            features,
            clip_ranges,
            log_transform,
            missing_values,
            auto_sentinels=auto_sentinels,
            log_zero_floor=log_zero_floor,
        )
        aw = np.abs(np.asarray(w, np.float64))
        labels = np.asarray(y, dtype=np.int32)
        mean, std = np.zeros(len(features)), np.ones(len(features))
        for j in range(len(features)):
            v = valid[:, j] & (aw > 0)
            if not v.any():
                continue
            ww = np.zeros(len(aw), dtype=np.float64)
            present_classes = 0
            for c in range(n_classes):
                mc = v & (labels == c)
                if mc.any():
                    s = aw[mc].sum()
                    if s > 0:
                        ww[mc] = aw[mc] / s
                        present_classes += 1
            if present_classes == 0:
                continue
            ww /= float(present_classes)
            mean[j] = float((ww[v] * Z[v, j]).sum())
            var = float((ww[v] * (Z[v, j] - mean[j]) ** 2).sum())
            std[j] = float(max(np.sqrt(var), min_std))
        # Emit missingness indicators only on columns with mixed valid/missing entries.
        indicator_columns = tuple(np.flatnonzero(valid.any(axis=0) & (~valid).any(axis=0)).tolist())
        logit_columns = ()
        if expand_bounded_logits:
            x_np = np.asarray(X, dtype=np.float64)
            lcols = []
            for j in range(len(features)):
                if bool(log_mask[j]):
                    continue
                vj = valid[:, j] & (aw > 0)
                if not vj.any():
                    continue
                vmin, vmax = float(x_np[vj, j].min()), float(x_np[vj, j].max())
                if vmin >= -1e-4 and vmax <= 1.0 + 1e-4 and vmax >= 0.85 and vmin <= 0.25:
                    lcols.append(j)
            logit_columns = tuple(lcols)
        return cls(
            jnp.asarray(lo, jnp.float32),
            jnp.asarray(hi, jnp.float32),
            jnp.asarray(log_mask),
            jnp.asarray(mean, jnp.float32),
            jnp.asarray(std, jnp.float32),
            indicator_columns,
            missing,
            frozen=True,
            z_clip=float(z_clip),
            log_zero_floor=log_zero_floor,
            logit_columns=logit_columns,
        )

    @property
    def n_inputs(self):
        return self.lo.shape[0] + len(self.logit_columns) + len(self.indicator_columns)

    def __call__(self, X):
        X = jnp.asarray(X, dtype=jnp.float32)
        lo = jax.lax.stop_gradient(self.lo) if self.frozen else self.lo
        hi = jax.lax.stop_gradient(self.hi) if self.frozen else self.hi
        mean = jax.lax.stop_gradient(self.mean) if self.frozen else self.mean
        std = jax.lax.stop_gradient(self.std) if self.frozen else self.std

        valid = jnp.isfinite(X) & ~(X < SENTINEL)
        if self.missing_values:
            columns, values = zip(*self.missing_values)
            index = jnp.asarray(columns, dtype=jnp.int32)
            observed = X[:, index] != jnp.asarray(values, dtype=X.dtype)
            valid = valid.at[:, index].set(valid[:, index] & observed)
        Z = jnp.clip(jnp.where(valid, X, 0.0), lo, hi)
        if self.log_zero_floor is not None:
            Z = jnp.where(valid & self.log_mask, jnp.log(jnp.maximum(Z, float(self.log_zero_floor))), Z)
        else:
            Z = jnp.where(self.log_mask & (Z > 0), jnp.log(jnp.maximum(Z, 1e-30)), Z)
        safe_std = jnp.where(jnp.abs(std) >= 1e-6, std, jnp.where(std < 0, -1e-6, 1e-6))
        Z = jnp.where(valid, (Z - mean) / safe_std, 0.0)
        Z = jnp.clip(Z, -float(self.z_clip), float(self.z_clip))
        parts = [Z]
        if self.logit_columns:
            lidx = jnp.asarray(self.logit_columns, dtype=jnp.int32)
            x_b = jnp.clip(jnp.take(X, lidx, axis=1), 1e-5, 1.0 - 1e-5)
            v_b = jnp.take(valid, lidx, axis=1)
            lgt = jnp.where(v_b, 0.25 * jnp.log(x_b / (1.0 - x_b)), 0.0)
            parts.append(jnp.clip(lgt, -4.0, 4.0))
        if self.indicator_columns:
            indices = jnp.asarray(self.indicator_columns, dtype=jnp.int32)
            miss = jnp.take(~valid, indices, axis=1).astype(jnp.float32)
            parts.append(miss)
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)


def _prepare_transform_inputs(X, features, clip_ranges, log_transform, missing_values, auto_sentinels,
                              log_zero_floor=None):
    X_arr = np.asarray(X, dtype=np.float64)
    lo = np.array(
        [clip_ranges.get(f, [None, None])[0] if clip_ranges.get(f) else -np.inf for f in features],
        dtype=np.float64,
    )
    hi = np.array(
        [clip_ranges.get(f, [None, None])[1] if clip_ranges.get(f) else np.inf for f in features],
        dtype=np.float64,
    )
    lo = np.where(np.isnan(lo.astype(float)), -np.inf, lo)
    hi = np.where(np.isnan(hi.astype(float)), np.inf, hi)
    log_mask = np.array([f in set(log_transform) for f in features], dtype=bool)
    missing_dict = dict(missing_values or {})
    missing_pairs = []
    seen_pairs = set()
    for name, value in missing_dict.items():
        val = float(value)
        if not np.isfinite(val):
            raise ValueError("Additional feature sentinels must be finite")
        col = features.index(name)
        missing_pairs.append((col, val))
        seen_pairs.add((col, val))
    for sentinel in auto_sentinels:
        sval = float(sentinel)
        for col in range(len(features)):
            if (col, sval) not in seen_pairs and np.any(X_arr[:, col] == sval):
                missing_pairs.append((col, sval))
                seen_pairs.add((col, sval))
    missing = tuple(missing_pairs)
    Z, valid = _transform(X_arr, lo, hi, log_mask, missing, log_zero_floor=log_zero_floor)
    return lo, hi, log_mask, missing, Z, valid


def _transform(X, lo, hi, log_mask, missing=(), log_zero_floor=None):
    valid = np.isfinite(X) & ~(X < SENTINEL)
    for column, sentinel in missing:
        valid[:, column] &= X[:, column] != sentinel
    Z = np.clip(np.where(valid, X, 0.0), lo, hi)
    if log_zero_floor is not None:
        pos = valid & log_mask[None, :]
        Z = np.where(pos, np.log(np.maximum(Z, float(log_zero_floor))), Z)
    else:
        pos = valid & log_mask[None, :] & (Z > 0)
        Z = np.where(pos, np.log(np.where(pos, Z, 1.0)), Z)
    return Z, valid


def _features(pre, layers, X):
    h = pre(X)
    for layer in layers:
        h = jax.nn.silu(jax.vmap(layer)(h))
    return h


class Network(eqx.Module):
    pre: Preprocessor
    body: list
    class_head: eqx.nn.Linear
    region_w: eqx.nn.Linear
    region_a: jax.Array
    region_t: jax.Array
    signal_classes: tuple = eqx.field(static=True)

    def __init__(self, pre, hidden, n_classes, n_regions, signal_classes, key, *, dtype=None):
        keys = jax.random.split(key, len(hidden) + 2)
        sizes = [pre.n_inputs] + list(hidden)
        self.pre = pre
        self.body = [eqx.nn.Linear(a, b, dtype=dtype, key=k) for a, b, k in zip(sizes[:-1], sizes[1:], keys)]
        self.class_head = eqx.nn.Linear(sizes[-1], n_classes, dtype=dtype, key=keys[-2])
        lin = eqx.nn.Linear(sizes[-1], n_regions, dtype=dtype, key=keys[-1])
        self.region_w = eqx.tree_at(
            lambda m: (m.weight, m.bias), lin, (jnp.zeros_like(lin.weight), jnp.zeros_like(lin.bias))
        )
        self.region_a = jnp.asarray(4.0, dtype=dtype)
        self.region_t = jnp.zeros(n_regions - 1, dtype=dtype)
        self.signal_classes = tuple(signal_classes)

    def features(self, X):
        return _features(self.pre, self.body, X)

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
        k = jnp.arange(len(t) + 1, dtype=d.dtype)
        cum = jnp.concatenate([jnp.zeros(1, dtype=t.dtype), jnp.cumsum(t)])
        ordinal = self.region_a * (k[None, :] * d[:, None] - cum[None, :])
        return ordinal + jax.vmap(self.region_w)(h)


class ResBlock(eqx.Module):
    """Pre-LayerNorm residual MLP block with optional training-time dropout."""

    norm: eqx.nn.LayerNorm
    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(self, width, dropout_rate, key, *, dtype=None):
        k1, k2 = jax.random.split(key, 2)
        self.norm = eqx.nn.LayerNorm(width, dtype=dtype)
        self.fc1 = eqx.nn.Linear(width, width, dtype=dtype, key=k1)
        self.fc2 = eqx.nn.Linear(width, width, dtype=dtype, key=k2)
        self.dropout = eqx.nn.Dropout(p=float(dropout_rate))

    def __call__(self, h, *, key=None, inference=True):
        z = jax.vmap(self.norm)(h)
        z = jax.nn.silu(jax.vmap(self.fc1)(z))
        z = self.dropout(z, key=key, inference=inference)
        z = jax.vmap(self.fc2)(z)
        return h + z


class TabularResMLP(eqx.Module):
    """Regularized residual tabular classifier with frozen standardization and LayerNorm."""

    pre: Preprocessor
    in_scale: jax.Array
    in_bias: jax.Array
    in_proj: eqx.nn.Linear
    in_norm: eqx.nn.LayerNorm
    blocks: list
    out_norm: eqx.nn.LayerNorm
    class_head: eqx.nn.Linear
    signal_classes: tuple = eqx.field(static=True)
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)

    def __init__(
        self,
        pre,
        width,
        depth,
        n_classes,
        signal_classes,
        key,
        *,
        dropout_rate=0.15,
        dtype=jnp.float32,
    ):
        keys = jax.random.split(key, depth + 2)
        self.pre = pre
        self.in_scale = jnp.ones(pre.n_inputs, dtype=dtype)
        self.in_bias = jnp.zeros(pre.n_inputs, dtype=dtype)
        self.in_proj = eqx.nn.Linear(pre.n_inputs, width, dtype=dtype, key=keys[0])
        self.in_norm = eqx.nn.LayerNorm(width, dtype=dtype)
        self.blocks = [ResBlock(width, dropout_rate, keys[i + 1], dtype=dtype) for i in range(depth)]
        self.out_norm = eqx.nn.LayerNorm(width, dtype=dtype)
        self.class_head = eqx.nn.Linear(width, n_classes, dtype=dtype, key=keys[-1])
        self.signal_classes = tuple(signal_classes)
        self.width = int(width)
        self.depth = int(depth)
        self.dropout_rate = float(dropout_rate)

    def features(self, X, *, key=None, inference=True):
        h0 = self.pre(X) * self.in_scale + self.in_bias
        h = jax.nn.silu(jax.vmap(self.in_norm)(jax.vmap(self.in_proj)(h0)))
        if key is None:
            subkeys = [None] * len(self.blocks)
        else:
            subkeys = jax.random.split(key, len(self.blocks))
        for block, k in zip(self.blocks, subkeys):
            h = block(h, key=k, inference=inference)
        return jax.vmap(self.out_norm)(h)

    def class_logits(self, X, *, key=None, inference=True):
        return jax.vmap(self.class_head)(self.features(X, key=key, inference=inference))


class GatedResBlock(eqx.Module):
    """Pre-LayerNorm SwiGLU gated residual block."""

    norm: eqx.nn.LayerNorm
    fc_val: eqx.nn.Linear
    fc_gate: eqx.nn.Linear
    fc_out: eqx.nn.Linear
    dropout: eqx.nn.Dropout

    def __init__(self, width, dropout_rate, key, *, dtype=None):
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm = eqx.nn.LayerNorm(width, dtype=dtype)
        self.fc_val = eqx.nn.Linear(width, width, dtype=dtype, key=k1)
        self.fc_gate = eqx.nn.Linear(width, width, dtype=dtype, key=k2)
        self.fc_out = eqx.nn.Linear(width, width, dtype=dtype, key=k3)
        self.dropout = eqx.nn.Dropout(p=float(dropout_rate))

    def __call__(self, h, *, key=None, inference=True):
        z = jax.vmap(self.norm)(h)
        u = jax.nn.silu(jax.vmap(self.fc_val)(z)) * jax.vmap(self.fc_gate)(z)
        u = self.dropout(u, key=key, inference=inference)
        return h + jax.vmap(self.fc_out)(u)


class PLRGatedClassifier(eqx.Module):
    """Tabular classifier combining Periodic Linear Embeddings (PLR) with SwiGLU gated residual blocks."""

    pre: Preprocessor
    plr_freq: jax.Array
    plr_w: jax.Array
    plr_b: jax.Array
    in_proj: eqx.nn.Linear
    in_norm: eqx.nn.LayerNorm
    blocks: list
    out_norm: eqx.nn.LayerNorm
    class_head: eqx.nn.Linear
    signal_classes: tuple = eqx.field(static=True)
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)
    dropout_rate: float = eqx.field(static=True)
    n_freq: int = eqx.field(static=True, default=12)
    token_dim: int = eqx.field(static=True, default=4)

    def __init__(
        self,
        pre,
        width,
        depth,
        n_classes,
        signal_classes,
        key,
        *,
        n_freq=12,
        token_dim=4,
        dropout_rate=0.02,
        dtype=jnp.float32,
    ):
        d_in = int(pre.n_inputs)
        keys = jax.random.split(key, depth + 4)
        self.pre = pre
        self.plr_freq = jnp.asarray(0.25, dtype=dtype) * jax.random.normal(keys[0], (d_in, int(n_freq)), dtype=dtype)
        w_scale = jnp.asarray(np.sqrt(1.0 / max(2 * int(n_freq), 1)), dtype=dtype)
        self.plr_w = jax.random.normal(keys[1], (d_in, 2 * int(n_freq), int(token_dim)), dtype=dtype) * w_scale
        self.plr_b = jnp.zeros((d_in, int(token_dim)), dtype=dtype)
        proj_in = d_in * (1 + int(token_dim))
        self.in_proj = eqx.nn.Linear(proj_in, int(width), dtype=dtype, key=keys[2])
        self.in_norm = eqx.nn.LayerNorm(int(width), dtype=dtype)
        self.blocks = [GatedResBlock(int(width), dropout_rate, keys[3 + i], dtype=dtype) for i in range(depth)]
        self.out_norm = eqx.nn.LayerNorm(int(width), dtype=dtype)
        self.class_head = eqx.nn.Linear(int(width), n_classes, dtype=dtype, key=keys[-1])
        self.signal_classes = tuple(signal_classes)
        self.width = int(width)
        self.depth = int(depth)
        self.dropout_rate = float(dropout_rate)
        self.n_freq = int(n_freq)
        self.token_dim = int(token_dim)

    def features(self, X, *, key=None, inference=True):
        x0 = self.pre(X)
        ang = (2.0 * np.pi) * x0[:, :, None] * self.plr_freq[None, :, :]
        periodic = jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)
        tok = jax.nn.silu(jnp.einsum("ndf,dfk->ndk", periodic, self.plr_w) + self.plr_b[None, :, :])
        h0 = jnp.concatenate([x0, tok.reshape(x0.shape[0], -1)], axis=1)
        h = jax.nn.silu(jax.vmap(self.in_norm)(jax.vmap(self.in_proj)(h0)))
        subkeys = [None] * len(self.blocks) if key is None else jax.random.split(key, len(self.blocks))
        for block, k in zip(self.blocks, subkeys):
            h = block(h, key=k, inference=inference)
        return jax.vmap(self.out_norm)(h)

    def class_logits(self, X, *, key=None, inference=True):
        return jax.vmap(self.class_head)(self.features(X, key=key, inference=inference))


class ScoreWarp(eqx.Module):
    """Exact-identity-initialized smooth residual warp mapping 7D log-odds scores onto curved boundaries."""

    w1: jax.Array
    b1: jax.Array
    w2: jax.Array
    b2: jax.Array
    hidden_dim: int = eqx.field(static=True, default=24)
    max_delta_06: float | None = eqx.field(static=True, default=None)

    def __init__(self, d_dim=7, hidden_dim=24, key=None, *, dtype=jnp.float32, max_delta_06=None):
        if key is None:
            key = jax.random.PRNGKey(0)
        scale1 = jnp.asarray(np.sqrt(1.0 / max(int(d_dim), 1)), dtype=dtype)
        self.w1 = jax.random.normal(key, (int(d_dim), int(hidden_dim)), dtype=dtype) * scale1
        self.b1 = jnp.zeros((int(hidden_dim),), dtype=dtype)
        self.w2 = jnp.zeros((int(hidden_dim), int(d_dim)), dtype=dtype)
        self.b2 = jnp.zeros((int(d_dim),), dtype=dtype)
        self.hidden_dim = int(hidden_dim)
        self.max_delta_06 = None if max_delta_06 is None else float(max_delta_06)

    def __call__(self, scores):
        h = jax.nn.silu(scores @ self.w1 + self.b1[None, :])
        delta = h @ self.w2 + self.b2[None, :]
        if self.max_delta_06 is not None:
            lim = float(self.max_delta_06)
            delta = delta.at[:, 0].set(lim * jnp.tanh(delta[:, 0] / lim))
            delta = delta.at[:, 6].set(lim * jnp.tanh(delta[:, 6] / lim))
        return scores + delta


class StackedClassifier(eqx.Module):
    """Per-class convex log-odds stacking ensemble combining XGBTreeEnsemble and multiple neural classifiers."""

    nns: tuple
    xgb: XGBTreeEnsemble | None
    stack_weights: jax.Array
    freeze_xgb: bool = eqx.field(static=True, default=True)
    freeze_nns: bool = eqx.field(static=True, default=True)
    signal_classes: tuple = eqx.field(static=True, default=(0, 1))

    def __init__(self, nns, xgb=None, init_priors=None, n_classes=6, *, freeze_xgb=True, freeze_nns=True):
        self.nns = tuple(nns)
        self.xgb = xgb
        m_cnt = len(self.nns) + (1 if xgb is not None else 0)
        if init_priors is None:
            w0 = np.zeros((m_cnt, n_classes), dtype=np.float32)
        else:
            p = np.maximum(np.asarray(init_priors, dtype=np.float32), 1e-3)
            p = p / p.sum()
            w0 = np.broadcast_to(np.log(p)[:, None], (m_cnt, n_classes)).copy()
        self.stack_weights = jnp.asarray(w0, dtype=jnp.float32)
        self.freeze_xgb = bool(freeze_xgb)
        self.freeze_nns = bool(freeze_nns)
        self.signal_classes = tuple(self.nns[0].signal_classes) if self.nns else tuple(xgb.signal_classes)

    def class_logits(self, X, *, key=None, inference=True):
        logits_list = []
        if self.xgb is not None:
            lx = self.xgb.class_logits(X)
            if self.freeze_xgb:
                lx = jax.lax.stop_gradient(lx)
            logits_list.append(lx - jnp.mean(lx, axis=1, keepdims=True))
        subkeys = [None] * len(self.nns) if key is None else jax.random.split(key, len(self.nns))
        for nn_m, k in zip(self.nns, subkeys):
            ln = nn_m.class_logits(X, key=k, inference=inference) if isinstance(nn_m, (TabularResMLP, PLRGatedClassifier)) else nn_m.class_logits(X)
            if self.freeze_nns:
                ln = jax.lax.stop_gradient(ln)
            logits_list.append(ln - jnp.mean(ln, axis=1, keepdims=True))
        stacked = jnp.stack(logits_list, axis=0)
        weights = jax.nn.softmax(self.stack_weights, axis=0)
        return jnp.einsum("mc,mnc->nc", weights, stacked)


class XGBTreeEnsemble(eqx.Module):
    """Pure-JAX evaluator for exported XGBoost JSON multi:softprob depth-bounded trees."""

    pre_lo: jax.Array
    pre_hi: jax.Array
    pre_log: jax.Array
    left_children: jax.Array
    right_children: jax.Array
    split_indices: jax.Array
    split_conditions: jax.Array
    default_left: jax.Array
    leaf_values: jax.Array
    tree_class: jax.Array
    base_margin: jax.Array
    n_classes: int = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)
    signal_classes: tuple = eqx.field(static=True)

    @classmethod
    def from_xgb_json(cls, json_path, features, clip_ranges, log_transform, signal_classes=(0, 1), tree_limit=None):
        payload = json.loads(Path(json_path).read_text())
        learner = payload["learner"]
        n_classes = int(learner["learner_model_param"]["num_class"])
        raw_bs = learner["learner_model_param"].get("base_score", "0.5")
        if isinstance(raw_bs, str) and raw_bs.startswith("["):
            bs_vals = np.asarray(json.loads(raw_bs), dtype=np.float32)
        else:
            bs_vals = np.full(n_classes, float(raw_bs), dtype=np.float32)
        base_margin = np.zeros(n_classes, dtype=np.float32)
        if bs_vals.size == n_classes and np.ptp(bs_vals) > 0:
            base_margin = np.log(np.maximum(bs_vals, 1e-12)).astype(np.float32)

        model = learner["gradient_booster"]["model"]
        trees = model["trees"]
        if tree_limit is not None:
            trees = trees[: int(tree_limit) * n_classes]
        tree_info = model.get("tree_info", [i % n_classes for i in range(len(trees))])[: len(trees)]
        n_trees = len(trees)
        max_nodes = max(len(t["left_children"]) for t in trees)

        def _tree_depth(t):
            left = t["left_children"]
            right = t["right_children"]
            stack = [(0, 0)]
            best = 0
            while stack:
                node, d = stack.pop()
                best = max(best, d)
                if left[node] >= 0:
                    stack.append((left[node], d + 1))
                if right[node] >= 0:
                    stack.append((right[node], d + 1))
            return best

        max_depth = max(_tree_depth(t) for t in trees)

        left_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
        right_arr = np.full((n_trees, max_nodes), -1, dtype=np.int32)
        sidx_arr = np.zeros((n_trees, max_nodes), dtype=np.int32)
        scond_arr = np.zeros((n_trees, max_nodes), dtype=np.float32)
        defleft_arr = np.zeros((n_trees, max_nodes), dtype=bool)
        val_arr = np.zeros((n_trees, max_nodes), dtype=np.float32)

        for i, t in enumerate(trees):
            m = len(t["left_children"])
            left_arr[i, :m] = t["left_children"]
            right_arr[i, :m] = t["right_children"]
            sidx_arr[i, :m] = t["split_indices"]
            scond_arr[i, :m] = t["split_conditions"]
            defleft_arr[i, :m] = np.asarray(t["default_left"], dtype=bool)
            # In XGBoost JSON, 1-node stump trees store the eta-scaled prediction in split_conditions[0].
            if m == 1 and int(t["left_children"][0]) < 0:
                val_arr[i, 0] = float(t["split_conditions"][0])
            else:
                val_arr[i, :m] = t["base_weights"]

        lo = np.array(
            [clip_ranges.get(f, [None, None])[0] if clip_ranges.get(f) else -np.inf for f in features],
            dtype=np.float32,
        )
        hi = np.array(
            [clip_ranges.get(f, [None, None])[1] if clip_ranges.get(f) else np.inf for f in features],
            dtype=np.float32,
        )
        lo = np.where(np.isnan(lo.astype(float)), -np.inf, lo)
        hi = np.where(np.isnan(hi.astype(float)), np.inf, hi)
        log_mask = np.array([f in set(log_transform) for f in features], dtype=bool)

        return cls(
            pre_lo=jnp.asarray(lo),
            pre_hi=jnp.asarray(hi),
            pre_log=jnp.asarray(log_mask),
            left_children=jnp.asarray(left_arr),
            right_children=jnp.asarray(right_arr),
            split_indices=jnp.asarray(sidx_arr),
            split_conditions=jnp.asarray(scond_arr),
            default_left=jnp.asarray(defleft_arr),
            leaf_values=jnp.asarray(val_arr),
            tree_class=jnp.asarray(tree_info, dtype=jnp.int32),
            base_margin=jnp.asarray(base_margin),
            n_classes=n_classes,
            max_depth=max_depth,
            signal_classes=tuple(signal_classes),
        )

    def _standardize_for_xgb(self, X):
        X = jnp.asarray(X, dtype=jnp.float32)
        valid = ~(X < SENTINEL)
        Z = jnp.clip(X, self.pre_lo, self.pre_hi)
        Z = jnp.where(valid, Z, X)
        Z = jnp.where(valid & self.pre_log & (Z > 0), jnp.log(jnp.maximum(Z, 1e-30)), Z)
        return Z

    def _eval_block(self, Z_block):
        n_trees = self.left_children.shape[0]
        nodes = jnp.zeros((Z_block.shape[0], n_trees), dtype=jnp.int32)
        t_idx = jnp.arange(n_trees, dtype=jnp.int32)[None, :]

        for _ in range(self.max_depth):
            lc = self.left_children[t_idx, nodes]
            rc = self.right_children[t_idx, nodes]
            is_leaf = lc < 0
            fidx = self.split_indices[t_idx, nodes]
            thresh = self.split_conditions[t_idx, nodes]
            dleft = self.default_left[t_idx, nodes]
            feat_val = jnp.take_along_axis(Z_block, fidx, axis=1)
            is_missing = jnp.isnan(feat_val)
            go_left = jnp.where(is_missing, dleft, feat_val < thresh)
            next_node = jnp.where(go_left, lc, rc)
            nodes = jnp.where(is_leaf, nodes, next_node)

        vals = self.leaf_values[t_idx, nodes]
        out = jnp.zeros((Z_block.shape[0], self.n_classes), dtype=jnp.float32) + self.base_margin[None, :]
        for c in range(self.n_classes):
            mask = (self.tree_class == c).astype(jnp.float32)[None, :]
            out = out.at[:, c].add(jnp.sum(vals * mask, axis=1))
        return out

    def class_logits(self, X):
        Z = self._standardize_for_xgb(X)
        n = Z.shape[0]
        sub = 4096
        if n <= sub or n % sub != 0:
            return self._eval_block(Z)
        blocks = Z.reshape(n // sub, sub, Z.shape[1])
        _, outs = jax.lax.scan(lambda _, blk: (None, self._eval_block(blk)), None, blocks)
        return outs.reshape(n, self.n_classes)


class BlendedClassifier(eqx.Module):
    """Frozen/tunable convex log-odds blend combining Network/TabularResMLP and XGBTreeEnsemble."""

    nn: eqx.Module
    xgb: XGBTreeEnsemble
    blend_logit: jax.Array
    freeze_xgb: bool = eqx.field(static=True, default=True)
    freeze_nn: bool = eqx.field(static=True, default=False)
    signal_classes: tuple = eqx.field(static=True, default=(0, 1))

    def __init__(self, nn, xgb, weight_nn=0.5, *, freeze_xgb=True, freeze_nn=False):
        self.nn = nn
        self.xgb = xgb
        w = float(np.clip(weight_nn, 1e-4, 1.0 - 1e-4))
        self.blend_logit = jnp.asarray(np.log(w / (1.0 - w)), dtype=jnp.float32)
        self.freeze_xgb = bool(freeze_xgb)
        self.freeze_nn = bool(freeze_nn)
        self.signal_classes = tuple(nn.signal_classes)

    def class_logits(self, X, *, key=None, inference=True):
        if isinstance(self.nn, (TabularResMLP, PLRGatedClassifier)):
            l_nn = self.nn.class_logits(X, key=key, inference=inference)
        else:
            l_nn = self.nn.class_logits(X)
        if self.freeze_nn:
            l_nn = jax.lax.stop_gradient(l_nn)
        l_xgb = self.xgb.class_logits(X)
        if self.freeze_xgb:
            l_xgb = jax.lax.stop_gradient(l_xgb)
        l_nn = l_nn - jnp.mean(l_nn, axis=1, keepdims=True)
        l_xgb = l_xgb - jnp.mean(l_xgb, axis=1, keepdims=True)
        alpha = jax.nn.sigmoid(self.blend_logit)
        return alpha * l_nn + (1.0 - alpha) * l_xgb


class ScoreCalibrator(eqx.Module):
    """Strictly monotonic piecewise-linear fold score calibrator onto reference normal quantiles."""

    x_knots: jax.Array
    y_knots: jax.Array

    @classmethod
    def fit(cls, raw_scores, w, cls_labels=None, n_classes=6, n_knots=257, z_max=4.5):
        """Fit class-balanced empirical normal-quantile calibration with exponential tail resolution."""
        from scipy.stats import norm

        scores = np.asarray(raw_scores, dtype=np.float64)
        weights = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        if cls_labels is not None:
            labels = np.asarray(cls_labels, dtype=np.int32)
            bal = np.zeros_like(weights)
            n_rep = 0
            for c in range(int(n_classes)):
                mc = (labels == c) & (weights > 0)
                if mc.any():
                    bal[mc] = weights[mc] / float(weights[mc].sum())
                    n_rep += 1
            if n_rep > 0:
                weights = bal / float(n_rep)
        d_dim = scores.shape[1]
        y_ref = np.linspace(-float(z_max), float(z_max), int(n_knots)).astype(np.float32)
        qs = norm.cdf(y_ref)
        x_knots = np.zeros((d_dim, int(n_knots)), dtype=np.float32)
        y_knots = np.broadcast_to(y_ref[None, :], (d_dim, int(n_knots))).copy()

        for d in range(d_dim):
            s = scores[:, d]
            valid = np.isfinite(s) & (weights > 0)
            if not valid.any():
                x_knots[d] = y_ref
                continue
            sv = s[valid]
            wv = weights[valid]
            order = np.argsort(sv, kind="mergesort")
            sv, wv = sv[order], wv[order]
            cw = np.cumsum(wv) / max(float(wv.sum()), 1e-12)
            xk = np.interp(qs, cw, sv)
            for i in range(1, len(xk)):
                if xk[i] <= xk[i - 1] + 1e-5:
                    xk[i] = xk[i - 1] + 1e-5
            x_knots[d] = xk.astype(np.float32)
        return cls(jnp.asarray(x_knots), jnp.asarray(y_knots))

    def __call__(self, scores):
        xk = jax.lax.stop_gradient(self.x_knots)
        yk = jax.lax.stop_gradient(self.y_knots)

        def interp_one(col, xk_d, yk_d):
            inner = jnp.interp(col, xk_d, yk_d)
            below = yk_d[0] + (col - xk_d[0])
            above = yk_d[-1] + (col - xk_d[-1])
            return jnp.where(col < xk_d[0], below, jnp.where(col > xk_d[-1], above, inner))

        return jax.vmap(interp_one, in_axes=(1, 0, 0), out_axes=1)(scores, xk, yk)


def _scores_7d_from_logits(logits, signal_classes):
    """Compute [N, C+1] scores: combined signal log-odds at idx 0, then per-class log-odds."""
    n_classes = logits.shape[1]
    sig = list(signal_classes)
    bkg = [c for c in range(n_classes) if c not in sig]
    sig_lo = jax.nn.logsumexp(logits[:, sig], axis=1) - jax.nn.logsumexp(logits[:, bkg], axis=1)
    cols = [sig_lo]
    for k in range(n_classes):
        other = [c for c in range(n_classes) if c != k]
        cols.append(logits[:, k] - jax.nn.logsumexp(logits[:, other], axis=1))
    return jnp.stack(cols, axis=1)


class IntervalBoxNetwork(eqx.Module):
    """Exclusive ordered two-sided [lo, hi) multi-class SRs over 7D log-odds scores."""

    classifier: eqx.Module
    calibrator: ScoreCalibrator | None
    lower: jax.Array
    log_span: jax.Array
    use_lower: tuple = eqx.field(static=True)
    use_upper: tuple = eqx.field(static=True)
    priority: tuple = eqx.field(static=True)
    temperature_scale: float = eqx.field(static=True)
    min_temp_ratio: float = eqx.field(static=True, default=0.5)
    min_span: float = eqx.field(static=True, default=0.05)
    signal_classes: tuple = eqx.field(static=True, default=(0, 1))
    freeze_classifier: bool = eqx.field(static=True, default=True)
    gate_mode: str = eqx.field(static=True, default="product")
    score_warp: ScoreWarp | None = None

    @property
    def cuts(self):
        return (self.lower, self.log_span)

    def upper(self):
        return self.lower + jax.nn.softplus(self.log_span) + float(self.min_span)

    @classmethod
    def from_classifier(
        cls,
        classifier,
        lower,
        upper,
        use_lower,
        use_upper,
        priority,
        *,
        calibrator=None,
        temperature_scale=0.25,
        min_temp_ratio=0.5,
        min_span=0.05,
        freeze_classifier=True,
        gate_mode="product",
        score_warp=None,
    ):
        lo = np.asarray(lower, dtype=np.float32)
        up = np.asarray(upper, dtype=np.float32)
        if lo.ndim != 2 or up.shape != lo.shape:
            raise ValueError("Expected matching 2D arrays for interval lower/upper bounds")
        k_sr = lo.shape[0]
        if sorted(priority) != list(range(1, k_sr + 1)):
            raise ValueError("Priority must be a permutation of 1..K")
        if gate_mode not in ("product", "smooth_min"):
            raise ValueError(f"Unsupported IntervalBoxNetwork gate_mode: {gate_mode}")
        span = np.maximum(up - lo - float(min_span), 1e-4)
        log_sp = np.where(span > 20.0, span, np.log(np.expm1(span)))
        return cls(
            classifier=classifier,
            calibrator=calibrator,
            lower=jnp.asarray(lo),
            log_span=jnp.asarray(log_sp, dtype=jnp.float32),
            use_lower=tuple(tuple(bool(v) for v in row) for row in use_lower),
            use_upper=tuple(tuple(bool(v) for v in row) for row in use_upper),
            priority=tuple(int(i) - 1 for i in priority),
            temperature_scale=float(temperature_scale),
            min_temp_ratio=float(min_temp_ratio),
            min_span=float(min_span),
            signal_classes=tuple(classifier.signal_classes),
            freeze_classifier=bool(freeze_classifier),
            gate_mode=str(gate_mode),
            score_warp=score_warp,
        )

    def raw_scores(self, X):
        logits = self.classifier.class_logits(X)
        if self.freeze_classifier:
            logits = jax.lax.stop_gradient(logits)
        return _scores_7d_from_logits(logits, self.signal_classes)

    def scores(self, X):
        raw = self.raw_scores(X)
        if self.calibrator is not None:
            return self.calibrator(raw)
        return raw

    def _box_weights_from_scores(self, s, tau, hard, loosen):
        up = self.upper()
        m_lo = s[:, None, :] - self.lower[None, :, :] + loosen
        m_hi = up[None, :, :] - s[:, None, :] + loosen
        mask_lo = jnp.asarray(self.use_lower, dtype=bool)[None, :, :]
        mask_hi = jnp.asarray(self.use_upper, dtype=bool)[None, :, :]
        active = jnp.concatenate([mask_lo, mask_hi], axis=-1)
        margins = jnp.concatenate([m_lo, m_hi], axis=-1)
        if hard:
            return jnp.all(jnp.where(active, margins >= 0.0, True), axis=-1).astype(s.dtype)
        eff_tau = jnp.maximum(jnp.asarray(tau, dtype=s.dtype) * float(self.temperature_scale), 1e-4)
        has_any = jnp.any(active, axis=-1)
        if self.gate_mode == "product":
            log_gate = jnp.where(active, jax.nn.log_sigmoid(margins / eff_tau), 0.0)
            return jnp.where(has_any, jnp.exp(jnp.sum(log_gate, axis=-1)), 0.0)
        tau_min = jnp.maximum(eff_tau * float(self.min_temp_ratio), 1e-4)
        large = jnp.asarray(1e6, dtype=s.dtype)
        padded = jnp.where(active, margins, large)
        min_m = jnp.min(padded, axis=-1, keepdims=True)
        neg_scaled = jnp.where(active, -(padded - min_m) / tau_min, -large)
        smooth_min = min_m[..., 0] - tau_min * jax.nn.logsumexp(neg_scaled, axis=-1)
        return jnp.where(has_any, jax.nn.sigmoid(smooth_min / eff_tau), 0.0)

    def partition_from_scores(self, s, tau, hard, smooth):
        if self.score_warp is not None:
            s = self.score_warp(s)
        weights = self._box_weights_from_scores(s, tau, hard, 0.0)
        priority = jnp.asarray(self.priority, dtype=jnp.int32)
        passing = weights[:, priority]
        remaining = jnp.cumprod(1.0 - passing, axis=1)
        before = jnp.concatenate([jnp.ones_like(remaining[:, :1]), remaining[:, :-1]], axis=1)
        passed = jnp.zeros_like(weights).at[:, priority].set(before * passing)
        failed = remaining[:, -1:]
        loosened = None
        if smooth:
            loosen_val = jnp.log(jnp.asarray(smooth, dtype=s.dtype))
            box = self._box_weights_from_scores(s, tau, hard, loosen_val)
            loosened = box * (failed + passed)
        return jnp.concatenate([failed, passed], axis=1), loosened

    def partition(self, X, tau, hard, smooth):
        s = self.scores(X)
        return self.partition_from_scores(s, tau, hard, smooth)


class BoxNetwork(eqx.Module):
    """Train the classifier and the independent per-SR background thresholds together."""

    pre: Preprocessor
    body: list
    class_head: eqx.nn.Linear
    cuts: jax.Array
    signal_classes: tuple = eqx.field(static=True)
    background_classes: tuple = eqx.field(static=True)
    priority: tuple = eqx.field(static=True)
    temperature_scale: float = eqx.field(static=True)
    background_log_priors: tuple = eqx.field(static=True, default=())

    @classmethod
    def from_classifier(cls, classifier, cuts, background_classes, priority, temperature_scale, background_priors=()):
        cuts = np.asarray(cuts)
        logs = ()
        if len(background_priors):
            weights = np.asarray(background_priors, dtype=np.float64)
            if (weights.shape != (len(background_classes),) or not np.all(np.isfinite(weights) & (weights > 0))
                    or not np.isfinite(weights.sum())):
                raise ValueError("The background mixture needs a finite positive prior for each background")
            logs = tuple((np.log(weights) - np.log(weights.sum())).tolist())
        if (cuts.ndim != 2 or cuts.shape[0] < 1 or cuts.shape[1] != len(background_classes) + bool(logs)
                or not np.isfinite(cuts).all()):
            raise ValueError("Expected a finite matrix of signal-region by background thresholds")
        if sorted(priority) != list(range(1, cuts.shape[0] + 1)):
            raise ValueError("Box priority must contain every signal region exactly once")
        if not np.isfinite(temperature_scale) or temperature_scale <= 0:
            raise ValueError("Box temperature scale must be finite and positive")
        return cls(classifier.pre, classifier.body, classifier.class_head,
                   jnp.asarray(cuts, dtype=classifier.class_head.weight.dtype), tuple(classifier.signal_classes),
                   tuple(background_classes), tuple(i - 1 for i in priority), float(temperature_scale), logs)

    def class_logits(self, X):
        return jax.vmap(self.class_head)(_features(self.pre, self.body, X))

    def background_scores(self, X):
        logits = self.class_logits(X)
        signal = jax.nn.logsumexp(logits[:, list(self.signal_classes)], axis=1)
        scores = signal[:, None] - logits[:, list(self.background_classes)]
        if self.background_log_priors:
            priors = jnp.asarray(self.background_log_priors, dtype=scores.dtype)
            total = -jax.nn.logsumexp(priors[None, :] - scores, axis=1)
            scores = jnp.concatenate((scores, total[:, None]), axis=1)
        return scores

    def _box_weights(self, scores, tau, hard, loosen):
        margins = scores[:, None, :] - self.cuts[None, :, :] + loosen
        if hard:
            return jnp.all(margins >= 0, axis=-1).astype(scores.dtype)
        log_pass = jax.nn.log_sigmoid(margins / (tau * self.temperature_scale)).sum(axis=-1)
        return jnp.exp(log_pass)

    def partition(self, X, tau, hard, smooth):
        """Exclusive soft probabilities and their hard limit use the same priority."""
        scores = self.background_scores(X)
        weights = self._box_weights(scores, tau, hard, 0.0)
        priority = jnp.asarray(self.priority)
        passing = weights[:, priority]
        remaining = jnp.cumprod(1.0 - passing, axis=1)
        before = jnp.concatenate([jnp.ones_like(remaining[:, :1]), remaining[:, :-1]], axis=1)
        passed = jnp.zeros_like(weights).at[:, priority].set(before * passing)
        failed = remaining[:, -1:]
        loosened = None
        if smooth:
            box = self._box_weights(scores, tau, hard, jnp.log(jnp.asarray(smooth, dtype=scores.dtype)))
            loosened = box * (failed + passed)
        return jnp.concatenate([failed, passed], axis=1), loosened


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


def network_layout_path(checkpoint):
    """The distinct box sidecar protects the original pretrained checkpoint layout."""
    checkpoint = Path(checkpoint)
    sidecar = checkpoint.with_name(checkpoint.stem + "_model.json")
    return sidecar if sidecar.is_file() else checkpoint.parent / "model.json"


def _build_preprocessor_from_layout(layout):
    n_features = len(layout["features"])
    feature_template = jnp.zeros(n_features, dtype=jnp.float32)
    return Preprocessor(
        feature_template,
        feature_template,
        jnp.zeros(n_features, dtype=bool),
        feature_template,
        feature_template,
        tuple(layout["indicator_columns"]),
        tuple(tuple(pair) for pair in layout.get("preprocessing_missing_values", ())),
        frozen=bool(layout.get("preprocessing_frozen", False)),
        z_clip=float(layout.get("z_clip", 8.0)),
        log_zero_floor=layout.get("log_zero_floor", None),
        logit_columns=tuple(layout.get("logit_columns", ())),
    )


def _build_nn_from_layout(layout, dtype=None):
    arch = layout.get("arch", "mlp")
    signal_classes = [layout["class_names"].index(c) for c in layout["signal_classes"]]
    if dtype is None and "compute_dtype" in layout:
        dtype = jnp.dtype(layout["compute_dtype"])
    preprocessing = _build_preprocessor_from_layout(layout)
    if arch == "tabular_res_mlp":
        return TabularResMLP(
            preprocessing,
            int(layout["width"]),
            int(layout["depth"]),
            len(layout["class_names"]),
            signal_classes,
            jax.random.PRNGKey(0),
            dropout_rate=float(layout.get("dropout_rate", 0.15)),
            dtype=dtype or jnp.float32,
        )
    if arch == "plr_gated_mlp":
        return PLRGatedClassifier(
            preprocessing,
            int(layout["width"]),
            int(layout["depth"]),
            len(layout["class_names"]),
            signal_classes,
            jax.random.PRNGKey(0),
            n_freq=int(layout.get("n_freq", 12)),
            token_dim=int(layout.get("token_dim", 4)),
            dropout_rate=float(layout.get("dropout_rate", 0.02)),
            dtype=dtype or jnp.float32,
        )
    return Network(
        preprocessing,
        layout["hidden"],
        len(layout["class_names"]),
        int(layout.get("classifier_n_regions", layout["n_regions"])),
        signal_classes,
        jax.random.PRNGKey(0),
        dtype=dtype,
    )


def _build_classifier_from_layout(layout, checkpoint_dir):
    arch = layout.get("arch", "mlp")
    signal_classes = [layout["class_names"].index(c) for c in layout["signal_classes"]]
    dtype = jnp.dtype(layout["compute_dtype"]) if "compute_dtype" in layout else None
    if arch == "xgb_json":
        tcfg = layout.get("xgb_transform", {})
        xgb_path = Path(layout["xgb_json_path"])
        if not xgb_path.is_absolute():
            xgb_path = checkpoint_dir / xgb_path
        return XGBTreeEnsemble.from_xgb_json(
            xgb_path,
            layout["features"],
            tcfg.get("clip_ranges", {}),
            tcfg.get("log_transform", ()),
            signal_classes=signal_classes,
            tree_limit=layout.get("xgb_tree_limit"),
        )
    if arch in ("tabular_res_mlp", "plr_gated_mlp", "mlp"):
        return _build_nn_from_layout(layout, dtype=dtype)
    if arch in ("blended_res_xgb", "blended_plr_xgb", "blended_mlp_xgb"):
        nn_arch = {"blended_res_xgb": "tabular_res_mlp", "blended_plr_xgb": "plr_gated_mlp"}.get(arch, "mlp")
        nn_layout = dict(layout, arch=nn_arch)
        nn = _build_nn_from_layout(nn_layout, dtype=dtype or jnp.float32)
        tcfg = layout.get("xgb_transform", {})
        xgb_path = Path(layout["xgb_json_path"])
        if not xgb_path.is_absolute():
            xgb_path = checkpoint_dir / xgb_path
        xgb = XGBTreeEnsemble.from_xgb_json(
            xgb_path,
            layout["features"],
            tcfg.get("clip_ranges", {}),
            tcfg.get("log_transform", ()),
            signal_classes=signal_classes,
            tree_limit=layout.get("xgb_tree_limit"),
        )
        return BlendedClassifier(
            nn,
            xgb,
            weight_nn=float(layout.get("blend_weight_nn", 0.5)),
            freeze_xgb=True,
            freeze_nn=bool(layout.get("freeze_nn", False)),
        )
    if arch == "stacked_3way":
        nns = [_build_nn_from_layout(sub, dtype=dtype or jnp.float32) for sub in layout["stack_nns"]]
        xgb = None
        if layout.get("xgb_json_path"):
            tcfg = layout.get("xgb_transform", {})
            xgb_path = Path(layout["xgb_json_path"])
            if not xgb_path.is_absolute():
                xgb_path = checkpoint_dir / xgb_path
            xgb = XGBTreeEnsemble.from_xgb_json(
                xgb_path,
                layout["features"],
                tcfg.get("clip_ranges", {}),
                tcfg.get("log_transform", ()),
                signal_classes=signal_classes,
                tree_limit=layout.get("xgb_tree_limit"),
            )
        return StackedClassifier(
            nns,
            xgb,
            init_priors=layout.get("stack_init_weights"),
            n_classes=len(layout["class_names"]),
            freeze_xgb=bool(layout.get("freeze_xgb", True)),
            freeze_nns=bool(layout.get("freeze_nns", True)),
        )
    return _build_nn_from_layout(layout, dtype=dtype)


def _instantiate_from_layout(layout, checkpoint_dir):
    net = _build_classifier_from_layout(layout, checkpoint_dir)
    head = layout.get("region_head")
    if head == "class_boxes":
        axes = [layout["class_names"].index(name) for name in layout["background_order"]]
        priors = layout.get("background_priors", ())
        n_axes = len(axes) + bool(priors)
        net = BoxNetwork.from_classifier(
            net, np.zeros((layout["n_regions"] - 1, n_axes)), axes, layout["priority"], layout["temperature_scale"], priors
        )
    elif head == "interval_boxes":
        k_sr = layout["n_regions"] - 1
        d_dim = int(layout["score_dim"])
        cal = None
        if layout.get("has_calibrator", False):
            cal = ScoreCalibrator(
                jnp.zeros((d_dim, int(layout["calibrator_knots"])), dtype=jnp.float32),
                jnp.zeros((d_dim, int(layout["calibrator_knots"])), dtype=jnp.float32),
            )
        warp = None
        if layout.get("has_score_warp", False):
            warp = ScoreWarp(
                d_dim=d_dim,
                hidden_dim=int(layout.get("score_warp_hidden", 24)),
                max_delta_06=layout.get("score_warp_max_delta_06"),
            )
        net = IntervalBoxNetwork.from_classifier(
            net,
            np.zeros((k_sr, d_dim), dtype=np.float32),
            np.ones((k_sr, d_dim), dtype=np.float32),
            layout["use_lower"],
            layout["use_upper"],
            layout["priority"],
            calibrator=cal,
            temperature_scale=float(layout.get("temperature_scale", 0.25)),
            min_temp_ratio=float(layout.get("min_temp_ratio", 0.5)),
            min_span=float(layout.get("min_span", 0.05)),
            freeze_classifier=bool(layout.get("freeze_classifier", True)),
            gate_mode=str(layout.get("gate_mode", "smooth_min")),
            score_warp=warp,
        )
    return net


def load_network(checkpoint):
    """Reload a fold model from its checkpoint and saved static input layout."""
    checkpoint = Path(checkpoint)
    layout = json.loads(network_layout_path(checkpoint).read_text())
    net = _instantiate_from_layout(layout, checkpoint.parent)
    try:
        return eqx.tree_deserialise_leaves(checkpoint, net), layout
    except RuntimeError as exc:
        if (
            "classifier_n_regions" not in layout
            and layout.get("region_head") == "interval_boxes"
            and layout.get("arch", "mlp") == "mlp"
        ):
            match = re.search(r"region_w.*to \((\d+),", str(exc))
            if match is not None:
                patched_layout = dict(layout, classifier_n_regions=int(match.group(1)))
                net = _instantiate_from_layout(patched_layout, checkpoint.parent)
                return eqx.tree_deserialise_leaves(checkpoint, net), layout
        raise
