"""K-fold multiclass BDT training with mass decorrelation (port of legacy selections/BDT/train.py).

One call of train_fold trains one (category, fold) on one GPU:

1. Data: the category's Parquet skims of every sample in the class groups.
   Fold of an event = event % K. Rotation r: test = fold r, monitor = fold
   (r - 1) % K, train = the other K - 2 folds.
2. Weights, as legacy: per sample the physics weight scaled to the full
   sample (x N_sample / n_read), made positive with the sample's signed total
   kept, training thresholds applied, every class balanced to N_pass / n_classes,
   then capped at 20 x the class mean with the class total kept (train and monitor).
3. Stage 1: multi:softprob, monitored every 5 rounds on the monitor fold
   (weighted cross-entropy sum); the learning rate halves at every check that
   does not improve, down to the floor, after which 4 misses stop the training.
   The booster is cut at the best round.
4. Stage 2: continues from stage 1 with a custom objective, cross-entropy +
   lambda * decor_scale * smooth Cramer-von Mises penalty of every class
   score's log-odds against the mass variables, on QCD events, with decor_scale
   = (stage-1 train cross-entropy + regularisation) / penalty. The penalty and
   its gradient run in torch on the GPU.

Deliberate differences from legacy: folds by event number (legacy: contiguous
entry blocks), random instead of contiguous per-sample subsampling, and a GPU
'hist' tree builder (legacy ran CPU hist; XGBoost 1.7 ignored device=cuda).
"""

import json
import time
import zlib
from pathlib import Path

import numpy as np

SENTINEL = -990.0
EPS = 1e-12
HESS_FLOOR = 1e-6
EFF_NORM_FLOOR = 1e-4


# --- data -------------------------------------------------------------------


def _read_sample(skim_dir, sample, category, columns):
    import pyarrow.dataset as ds

    if not (Path(skim_dir) / sample / "_DONE.json").exists():
        raise FileNotFoundError(f"{skim_dir}/{sample}: no finished skim (_DONE.json)")
    path = Path(skim_dir) / sample / category / "nominal"
    if not path.exists():
        return None
    table = ds.dataset(str(path), format="parquet").to_table(columns=columns)
    return {c: table.column(c).to_numpy() for c in columns}


def threshold_mask(columns, thresholds):
    from vvv.ml.inference import threshold_mask as legacy_mask

    return legacy_mask(columns, thresholds, apply_to_sentinel=True)


def _water_fill(budget, caps, shares):
    """Split budget in proportion to shares, capping each at caps (legacy _apply_class_budget)."""
    alloc = np.zeros(len(caps))
    free = np.ones(len(caps), dtype=bool)
    remaining = float(budget)
    while remaining > 0 and free.any():
        share = np.where(free, shares, 0.0)
        if share.sum() <= 0:
            break
        trial = remaining * share / share.sum()
        over = free & (alloc + trial >= caps)
        if not over.any():
            alloc += trial
            break
        remaining -= (caps[over] - alloc[over]).sum()
        alloc[over] = caps[over]
        free &= ~over
    return np.floor(alloc).astype(np.int64)


def _subsample(n, k, seed_key):
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng([42, zlib.crc32(seed_key.encode())])
    return np.sort(rng.choice(n, size=k, replace=False))


def load_split_data(cfg, category, fold):
    """Train / monitor / test arrays of one rotation, with legacy weights and labels."""
    cc = cfg["categories"][category]
    k = cfg["kfold"]
    features = cc["features"]
    decor = cc["decorrelate"]
    thresholds = cc["thresholds"]
    train_thresholds = {}
    for name, cond in thresholds.items():
        if name in decor:
            continue
        train_thresholds[name] = cond
    for name in decor:
        if "msoftdrop" in name:
            train_thresholds[name] = [0, cfg["decor_msoftdrop_training_max"]]
    columns = sorted(set(features) | set(decor) | set(thresholds) | {"event", "weight"})
    classes = list(cfg["class_groups"])

    splits = {"train": [], "monitor": [], "test": []}
    split_folds = (("train", None), ("monitor", (fold - 1) % k), ("test", fold))

    def selections(event):
        folds = (event.astype(np.uint64) % np.uint64(k)).astype(np.int64)
        return {split: np.flatnonzero(folds == wanted) if wanted is not None else
                np.flatnonzero((folds != fold) & (folds != (fold - 1) % k)) for split, wanted in split_folds}

    for label, cls in enumerate(classes):
        samples = [s for s in cfg["class_groups"][cls] if s not in cc.get("exclude_samples", [])]
        # Pass 1, event and weight only: per-sample caps. A class can hold ~80M skim rows,
        # so the full columns are read one sample at a time in pass 2.
        info = []
        for sample in samples:
            data = _read_sample(cfg["skim_dir"], sample, category, ["event", "weight"])
            if data is None or len(data["event"]) == 0:
                print(f"  {category}: no skim entries for {sample}, skipped", flush=True)
                continue
            n_sel = {split: len(sel) for split, sel in selections(data["event"]).items()}
            info.append((sample, n_sel, max(float(np.sum(np.abs(data["weight"]))), 0.0)))
        if not info:
            raise RuntimeError(f"{category}: class {cls} has no training events")

        caps = {}
        for split, _ in split_folds:
            # Per-sample entry caps; a class budget is water-filled over its samples.
            n_avail = np.array([n_sel[split] for _, n_sel, _ in info], dtype=np.float64)
            if split == "train":
                budget = cc.get("train_events_per_class", {}).get(cls)
                if budget:
                    shares = np.array([abs_w for _, _, abs_w in info])
                    c = _water_fill(budget, n_avail, shares)
                    caps[split] = np.minimum(np.maximum(c, np.minimum(8192, n_avail)), n_avail).astype(np.int64)
                else:
                    per_sample_cap = cc.get("entries_per_sample_by_class", {}).get(cls, cfg["entries_per_sample"])
                    caps[split] = np.minimum(n_avail, per_sample_cap).astype(np.int64)
            else:
                caps[split] = np.minimum(n_avail, cfg["eval_entries_per_sample"]).astype(np.int64)

        for i, (sample, _, _) in enumerate(info):
            data = _read_sample(cfg["skim_dir"], sample, category, columns)
            for split, sel in selections(data["event"]).items():
                cap = caps[split][i]
                if len(sel) == 0:
                    continue
                pick = sel[_subsample(len(sel), int(cap), f"{category}/{sample}/{split}")]
                w = data["weight"][pick].astype(np.float64) * (len(data["event"]) / max(len(pick), 1))
                total, abs_total = w.sum(), np.abs(w).sum()
                if total <= 0:
                    raise RuntimeError(f"{category}/{sample}/{split}: non-positive signed weight sum")
                w = np.abs(w) * (total / abs_total)
                cols = {c: data[c][pick] for c in columns}
                keep = threshold_mask(cols, train_thresholds)
                splits[split].append({
                    "X": {c: cols[c][keep] for c in features + decor},
                    "w": w[keep],
                    "y": np.full(int(keep.sum()), label, dtype=np.int32),
                    "event": cols["event"][keep],
                    "sample": np.full(int(keep.sum()), sample, dtype=object),
                })

    out = {}
    for split, parts in splits.items():
        X = {c: np.concatenate([p["X"][c] for p in parts]) for c in features + decor}
        w_phys = np.concatenate([p["w"] for p in parts])
        y = np.concatenate([p["y"] for p in parts])
        w = w_diag = _balance(w_phys, y, len(classes))
        if split in ("train", "monitor") and cfg["categories"][category].get("training_weight_cap"):
            w = _cap(w, y, len(classes), cfg["categories"][category]["training_weight_cap"])
        # Optional per-class factors on the fitted and monitored weights, after the cap (e.g. VVV x2
        # in 1lep, from the BDT configuration study; not a legacy option).
        for cls_name, factor in cfg["categories"][category].get("class_weight_scale", {}).items():
            if split in ("train", "monitor"):
                w = np.where(y == classes.index(cls_name), w * factor, w)
        # w: what the model is fitted and monitored with; w_diag: before the cap (diagnostic plots);
        # w_phys: the physics weight (x lumi, subsampling corrected), before class balancing.
        out[split] = {"X": X, "w": w, "w_diag": w_diag, "w_phys": w_phys, "y": y,
                      "event": np.concatenate([p["event"] for p in parts]),
                      "sample": np.concatenate([p["sample"] for p in parts])}
        parts.clear()
    if len(out["train"]["y"]):
        order = np.random.default_rng(42).permutation(len(out["train"]["y"]))
        tr = out.pop("train")
        out["train"] = {k_: ({c: v[order] for c, v in val.items()} if isinstance(val, dict) else val[order])
                        for k_, val in tr.items()}
        del tr
    return out


def _balance(w, y, n_classes):
    """Each class scaled to a total of N / n_classes (legacy class balancing after cuts)."""
    target = len(y) / n_classes
    out = w.copy()
    for c in range(n_classes):
        m = y == c
        s = w[m].sum()
        if s > 0:
            out[m] = w[m] * (target / s)
    return out


def _cap(w, y, n_classes, cap):
    """Legacy _cap_training_weights: limit = cap x class mean, class total kept."""
    out = w.copy()
    for c in range(n_classes):
        m = (y == c) & (w > 0)
        if not m.any():
            continue
        wc = w[m]
        total = wc.sum()
        limit = cap * wc.mean()
        if wc.max() <= limit:
            continue
        lo, hi = 1.0, limit / wc.min()
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.minimum(mid * wc, limit).sum() < total:
                lo = mid
            else:
                hi = mid
        capped = np.minimum(hi * wc, limit)
        out[m] = capped * (total / capped.sum())
    return out


def standardize(X, features, clip_ranges, log_transform):
    from vvv.ml.inference import standardize as legacy_standardize

    return legacy_standardize(X, features, clip_ranges, log_transform)


# --- decorrelation penalty (torch) ---------------------------------------------


def threshold_grid(tail_min_prob=2e-4, tail_n=10, n_thresholds=15):
    low = np.geomspace(tail_min_prob, 0.02, tail_n + 1)[:-1]
    p = np.unique(np.concatenate([low, np.linspace(0.02, 0.98, n_thresholds), 1.0 - low]))
    return np.log(p / (1.0 - p))


class DecorState:
    """Bin memberships of the QCD events of one split for the smooth CvM penalty.

    The penalty is evaluated in chunks of decor_chunk events (two passes: the per-bin
    efficiencies, then the per-event gradients), so GPU memory stays bounded at ~10M QCD events.
    """

    def __init__(self, Z, w, is_qcd, cfg, device):
        try:
            import torch
        except ModuleNotFoundError:
            if device == "cuda":
                raise
            torch = None

        self.torch = torch
        self.device = device
        n_bins = cfg["decor_n_bins"]
        self.idx = np.flatnonzero(is_qcd)
        if torch is None:
            from scipy.special import expit

            dt = np.float64 if cfg.get("decor_dtype", "float64") == "float64" else np.float32
            self.dtype = dt
            self.chunk = int(cfg.get("decor_chunk", 250_000))
            wq = np.asarray(w[self.idx], dtype=dt)
            self.w = wq
            self.total_w = float(wq.sum())
            self.features = []
            for j in range(Z.shape[1]):
                z_all = Z[:, j]
                edges = np.linspace(z_all.min(), z_all.max(), n_bins + 1)
                tau = cfg["decor_bin_tau_scale"] * (edges[1] - edges[0])
                z = np.asarray(z_all[self.idx], dtype=dt)[:, None]
                e = np.asarray(edges, dtype=dt)
                if tau > 0:
                    m = expit((z - e[None, :-1]) / tau) * expit((e[None, 1:] - z) / tau)
                else:
                    m = np.zeros((len(self.idx), n_bins), dtype=dt)
                row = m.sum(axis=1, keepdims=True)
                hard = np.clip(np.searchsorted(e[1:-1], z[:, 0], side="left"), 0, n_bins - 1)
                oh = np.eye(n_bins, dtype=dt)[hard]
                m = np.where(row > EPS, m / np.maximum(row, EPS), oh)
                del row, hard, oh, z
                bin_tot = wq @ m
                keep = bin_tot > EPS
                self.features.append({
                    "m": np.ascontiguousarray(m[:, keep]),
                    "bin_tot": bin_tot[keep],
                    "rho": bin_tot[keep] / self.total_w,
                })
                del m
            self.c = np.asarray(
                threshold_grid(cfg["decor_tail_min_prob"], cfg["decor_tail_n"], cfg["decor_n_thresholds"]),
                dtype=dt,
            )
            self.score_tau = cfg["decor_score_tau"]
            return

        # float64 matches legacy numpy; float32 is much faster on T4s (decor_dtype in the config).
        dt = torch.float64 if cfg.get("decor_dtype", "float64") == "float64" else torch.float32
        self.dtype = dt
        self.chunk = int(cfg.get("decor_chunk", 1_000_000))
        wq = torch.as_tensor(w[self.idx], dtype=dt, device=device)
        self.w = wq
        self.total_w = wq.sum()
        self.features = []
        for j in range(Z.shape[1]):
            z_all = Z[:, j]
            edges = np.linspace(z_all.min(), z_all.max(), n_bins + 1)
            tau = cfg["decor_bin_tau_scale"] * (edges[1] - edges[0])
            z = torch.as_tensor(z_all[self.idx], dtype=dt, device=device)[:, None]
            e = torch.as_tensor(edges, dtype=dt, device=device)
            if tau > 0:
                m = torch.sigmoid((z - e[None, :-1]) / tau) * torch.sigmoid((e[None, 1:] - z) / tau)
            else:
                m = torch.zeros(len(self.idx), n_bins, dtype=dt, device=device)
            row = m.sum(dim=1, keepdim=True)
            hard = torch.clamp(torch.bucketize(z[:, 0], e[1:-1]), 0, n_bins - 1)
            m = torch.where(row > EPS, m / torch.clamp(row, min=EPS), torch.nn.functional.one_hot(hard, n_bins).to(dt))
            del row, hard, z
            bin_tot = wq @ m
            keep = bin_tot > EPS
            self.features.append({
                "m": m[:, keep].contiguous(),  # (n, B)
                "bin_tot": bin_tot[keep],
                "rho": bin_tot[keep] / self.total_w,
            })
            del m
        self.c = torch.as_tensor(threshold_grid(cfg["decor_tail_min_prob"], cfg["decor_tail_n"], cfg["decor_n_thresholds"]),
                                 dtype=dt, device=device)
        self.score_tau = cfg["decor_score_tau"]

    def _chunks(self, n):
        return [slice(i, min(i + self.chunk, n)) for i in range(0, n, self.chunk)]

    def _score(self, z, k):
        others = torch_cat_without(self.torch, z, k)
        return z[:, k] - self.torch.logsumexp(others, dim=1), others

    def _score_np(self, z, k):
        from scipy.special import logsumexp

        others = np.concatenate([z[:, :k], z[:, k + 1:]], axis=1)
        return z[:, k] - logsumexp(others, axis=1), others

    def __call__(self, margins, with_grad=True):
        """(raw penalty, grad (n_qcd, K), hess (n_qcd, K)) for margins of the QCD events."""
        torch = self.torch
        dt = self.dtype
        if torch is None:
            from scipy.special import expit, softmax as sp_softmax

            z = np.asarray(margins[self.idx], dtype=dt)
            n, K = z.shape
            T = float(len(self.c))
            w, W = self.w, self.total_w
            chunks = self._chunks(n)
            total = 0.0
            grad = np.zeros_like(z) if with_grad else None
            hess = np.zeros_like(z) if with_grad else None
            for k in range(K):
                g_num = np.zeros(len(self.c), dtype=dt)
                local_num = [np.zeros((len(f["rho"]), len(self.c)), dtype=dt) for f in self.features]
                for sl in chunks:
                    s, _ = self._score_np(z[sl], k)
                    wsig = w[sl, None] * expit((s[:, None] - self.c[None, :]) / self.score_tau)
                    g_num += wsig.sum(axis=0)
                    for f, acc in zip(self.features, local_num):
                        acc += f["m"][sl].T @ wsig
                g = g_num / W
                var = g * (1.0 - g)
                a = 1.0 / np.maximum(var, EFF_NORM_FLOOR)
                a_d = np.where(var > EFF_NORM_FLOOR, -(1.0 - 2.0 * g) * a * a, np.zeros_like(a))
                per_feature = []
                for f, acc in zip(self.features, local_num):
                    delta = acc / (f["rho"] * W)[:, None] - g[None, :]
                    wd = f["rho"][:, None] * delta * a[None, :]
                    total += float((wd * delta).sum() / T)
                    global_term = wd.sum(axis=0) / W - a_d * (f["rho"][:, None] * delta * delta).sum(axis=0) / (2.0 * W)
                    per_feature.append((wd / f["bin_tot"][:, None], global_term))
                if not with_grad:
                    continue
                for sl in chunks:
                    s, others = self._score_np(z[sl], k)
                    sig = expit((s[:, None] - self.c[None, :]) / self.score_tau)
                    w_dsig = w[sl, None] * sig * (1.0 - sig) / self.score_tau
                    s_grad = np.zeros(len(s), dtype=dt)
                    s_hess = np.zeros(len(s), dtype=dt)
                    for f, (wd_bt, global_term) in zip(self.features, per_feature):
                        wc = w_dsig * (f["m"][sl] @ wd_bt - global_term[None, :])
                        s_grad += 2.0 * wc.sum(axis=1) / T
                        s_hess += 2.0 * (wc * wc).sum(axis=1) / T
                    q = sp_softmax(others, axis=1)
                    q = np.concatenate([q[:, :k], np.zeros((len(s), 1), dtype=dt), q[:, k:]], axis=1)
                    grad[sl] -= s_grad[:, None] * q
                    grad[sl, k] += s_grad
                    hess[sl] += s_hess[:, None] * q * q
                    hess[sl, k] += s_hess
            if not with_grad:
                return total, None, None
            return total, grad.astype(np.float64), np.maximum(hess, HESS_FLOOR).astype(np.float64)
        z = torch.as_tensor(margins[self.idx], dtype=dt, device=self.device)
        n, K = z.shape
        T = float(len(self.c))
        w, W = self.w, self.total_w
        chunks = self._chunks(n)
        total = 0.0
        grad = torch.zeros_like(z) if with_grad else None
        hess = torch.zeros_like(z) if with_grad else None
        for k in range(K):
            # Pass 1: global and per-bin weighted efficiencies over the threshold grid.
            g_num = torch.zeros(len(self.c), dtype=dt, device=self.device)
            local_num = [torch.zeros(len(f["rho"]), len(self.c), dtype=dt, device=self.device) for f in self.features]
            for sl in chunks:
                s, _ = self._score(z[sl], k)
                wsig = w[sl, None] * torch.sigmoid((s[:, None] - self.c[None, :]) / self.score_tau)  # (n_c, T)
                g_num += wsig.sum(dim=0)
                for f, acc in zip(self.features, local_num):
                    acc += f["m"][sl].T @ wsig
            g = g_num / W
            var = g * (1.0 - g)
            a = 1.0 / torch.clamp(var, min=EFF_NORM_FLOOR)
            a_d = torch.where(var > EFF_NORM_FLOOR, -(1.0 - 2.0 * g) * a * a, torch.zeros_like(a))
            per_feature = []
            for f, acc in zip(self.features, local_num):
                delta = acc / (f["rho"] * W)[:, None] - g[None, :]  # (B, T)
                wd = f["rho"][:, None] * delta * a[None, :]
                total += float((wd * delta).sum() / T)
                global_term = wd.sum(dim=0) / W - a_d * (f["rho"][:, None] * delta * delta).sum(dim=0) / (2.0 * W)
                per_feature.append((wd / f["bin_tot"][:, None], global_term))
            if not with_grad:
                continue
            # Pass 2: per-event gradient and Gauss-Newton hessian of the score s_k.
            for sl in chunks:
                s, others = self._score(z[sl], k)
                sig = torch.sigmoid((s[:, None] - self.c[None, :]) / self.score_tau)
                w_dsig = w[sl, None] * sig * (1.0 - sig) / self.score_tau
                s_grad = torch.zeros(len(s), dtype=dt, device=self.device)
                s_hess = torch.zeros(len(s), dtype=dt, device=self.device)
                for f, (wd_bt, global_term) in zip(self.features, per_feature):
                    wc = w_dsig * (f["m"][sl] @ wd_bt - global_term[None, :])
                    s_grad += 2.0 * wc.sum(dim=1) / T
                    s_hess += 2.0 * (wc * wc).sum(dim=1) / T
                q = torch.softmax(others, dim=1)
                q = torch.cat([q[:, :k], torch.zeros(len(s), 1, dtype=dt, device=self.device), q[:, k:]], dim=1)
                grad[sl] -= s_grad[:, None] * q
                grad[sl, k] += s_grad
                hess[sl] += s_hess[:, None] * q * q
                hess[sl, k] += s_hess
        if not with_grad:
            return total, None, None
        return total, grad.double().cpu().numpy(), torch.clamp(hess, min=HESS_FLOOR).double().cpu().numpy()


def torch_cat_without(torch, z, k):
    return torch.cat([z[:, :k], z[:, k + 1:]], dim=1)


# --- training ---------------------------------------------------------------------


def softmax(m):
    m = m - m.max(axis=1, keepdims=True)
    e = np.exp(m)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_sum(margins, y, w):
    p = softmax(margins)
    return float(np.sum(w * -np.log(p[np.arange(len(y)), y] + EPS)))


class TorchLoss:
    """cross_entropy_sum and the softmax gradient / hessian in float64 torch on the GPU
    (loss_device "cuda"): the same arithmetic, without the per-round numpy work that leaves the
    GPU idle on hosts with few cores."""

    def __init__(self, n_classes, device):
        import torch

        self.torch, self.device, self.n_classes = torch, device, n_classes
        self.cache = {}

    def _const(self, a):
        key = id(a)
        if key not in self.cache:
            self.cache[key] = (a, self.torch.as_tensor(a, device=self.device))
        return self.cache[key][1]

    def softmax(self, m):
        return self.torch.softmax(self.torch.as_tensor(m, device=self.device, dtype=self.torch.float64), dim=1)

    def cross_entropy_sum(self, m, y, w):
        p = self.softmax(m)
        py = p.gather(1, self._const(y).long()[:, None])[:, 0]
        return float((self._const(w) * -self.torch.log(py + EPS)).sum())

    def grad_hess(self, m, y, w):
        p = self.softmax(m)
        wt = self._const(w)[:, None]
        grad = p * wt
        grad[self.torch.arange(len(y), device=self.device), self._const(y).long()] -= wt[:, 0]
        hess = self.torch.clamp(2.0 * p * (1.0 - p) * wt, min=HESS_FLOOR)
        return grad, hess


def _callback(loss_fn, cfg, cc, lr0, tree_offset, record):
    """Legacy _DetailedLossMonitor: check every 5 rounds, halve lr on a miss, stop at the floor.

    loss_fn(model, rounds) returns {"monitor": {...}, "train": {...}} loss components; the
    monitor "total" drives the schedule, all of them go to record["components"] (loss plots).
    """
    import xgboost as xgb

    every = cfg["metric_eval_every"]

    class LossMonitor(xgb.callback.TrainingCallback):
        def __init__(self):
            self.lr = lr0
            self.best = np.inf
            self.best_iter = 0
            self.stale = 0
            self.lr_stale = 0

        def after_iteration(self, model, epoch, evals_log):
            record["eta"].append(self.lr)
            if epoch % every:
                return False
            comps = loss_fn(model, tree_offset + epoch + 1)
            loss = comps["monitor"]["total"]
            record["loss"].append((epoch, loss, self.lr))
            record.setdefault("components", []).append((tree_offset + epoch + 1, comps))
            if loss < self.best - 1e-12:
                self.best, self.best_iter, self.stale, self.lr_stale = loss, epoch, 0, 0
                return False
            self.stale += 1
            if self.lr > cc["min_learning_rate"]:
                self.lr_stale += 1
                if self.lr_stale * every >= cc["lr_reduce_patience"]:
                    self.lr = max(self.lr / 2.0, cc["min_learning_rate"])
                    model.set_param("eta", self.lr)
                    self.lr_stale = self.stale = 0
                return False
            return self.stale * every >= cc["early_stopping_rounds"]

    return LossMonitor()


def _regularisation(booster, n_rounds, etas, cc, n_classes):
    """Legacy stage-1 regularisation loss: sum over trees of gamma*leaves + l2/l1 of leaf/eta."""
    model = json.loads(booster.save_raw("json"))
    trees = model["learner"]["gradient_booster"]["model"]["trees"]
    total = 0.0
    for i, tree in enumerate(trees[: n_rounds * n_classes]):
        eta = etas[i // n_classes]
        left = np.asarray(tree["left_children"])
        leaves = np.asarray(tree["base_weights"])[left == -1] / eta
        total += cc["gamma"] * len(leaves) + 0.5 * cc["reg_lambda"] * np.sum(leaves**2) + cc["reg_alpha"] * np.sum(np.abs(leaves))
    return total


def _device_name(device):
    if device != "cuda":
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("device cuda requested but no GPU is visible")
    return torch.cuda.get_device_name(0)


def train_fold(cfg, category, fold, device="cuda", data=None, plots=True):
    """Train one (category, fold) into <output_dir>/<category>/fold<fold>; data: the
    load_split_data output, if already loaded (BDT configuration studies)."""
    import xgboost as xgb

    t0 = time.time()
    cc = cfg["categories"][category]
    out = Path(cfg["output_dir"]) / category / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    classes = list(cfg["class_groups"])
    n_classes = len(classes)
    qcd = [i for i, c in enumerate(classes) if "qcd" in c.lower()]
    features, decor = cc["features"], cc["decorrelate"]

    if data is None:
        data = load_split_data(cfg, category, fold)
    log = {"category": category, "fold": fold, "n": {s: int(len(d["y"])) for s, d in data.items()},
           "device": _device_name(device), "xgboost": xgb.__version__}
    print(f"{category} fold{fold}: training on {log['device']}", flush=True)
    print(f"{category} fold{fold}: {log['n']} events after cuts ({time.time() - t0:.0f} s)", flush=True)

    def matrices(split):
        d = data[split]
        X = standardize(d["X"], features + decor, cc["clip_ranges"], cc["log_transform"])
        return X[:, : len(features)], X[:, len(features):], d["y"], d["w"]

    Xtr, Ztr, ytr, wtr = matrices("train")
    Xmo, Zmo, ymo, wmo = matrices("monitor")
    dtrain = xgb.QuantileDMatrix(Xtr, label=ytr, weight=wtr, feature_names=features)
    dmon = xgb.DMatrix(Xmo, label=ymo, weight=wmo, feature_names=features)

    params = {
        "objective": "multi:softprob",
        "num_class": n_classes,
        "base_score": 0.5,
        "max_depth": cc["max_depth"],
        "gamma": cc["gamma"],
        "reg_lambda": cc["reg_lambda"],
        "reg_alpha": cc["reg_alpha"],
        "min_child_weight": cc["min_child_weight"],
        "subsample": cc["subsample"],
        "colsample_bytree": cc["colsample_bytree"],
        "colsample_bynode": cc["colsample_bynode"],
        "tree_method": "hist",
        "device": device,
        "seed": cc.get("seed", 42),
        "disable_default_eval_metric": 1,
        "eta": cc["learning_rate"],
    }

    def margins(model, d, rounds):
        return model.predict(d, output_margin=True, iteration_range=(0, rounds)).reshape(-1, n_classes)

    tl = TorchLoss(n_classes, "cuda") if cfg.get("loss_device") == "cuda" and device == "cuda" else None
    ce_sum = tl.cross_entropy_sum if tl else cross_entropy_sum

    def components(m, y, w, decor_term=0.0):
        ce = ce_sum(m, y, w)
        return {"classification": ce, "mlogloss": ce / w.sum(), "decorrelation": decor_term, "total": ce + decor_term}

    def stage1_loss(model, r):
        # The training-set margins come from XGBoost's prediction cache (no iteration_range).
        m_tr = model.predict(dtrain, output_margin=True).reshape(-1, n_classes)
        return {"monitor": components(margins(model, dmon, r), ymo, wmo), "train": components(m_tr, ytr, wtr)}

    # Stage 1
    rec1 = {"eta": [], "loss": []}
    cb1 = _callback(stage1_loss, cfg, cc, cc["learning_rate"], 0, rec1)
    stage1 = xgb.train(params, dtrain, num_boost_round=cc["n_estimators"], callbacks=[cb1], verbose_eval=False)
    rounds1 = cb1.best_iter + 1
    stage1 = stage1[:rounds1]
    stage1.save_model(str(out / f"{category}_model_stage1.json"))
    log["stage1"] = {"rounds": rounds1, "best_monitor_loss": cb1.best, "time_s": time.time() - t0}
    print(f"{category} fold{fold}: stage 1 {rounds1} rounds, monitor loss {cb1.best:.6g} ({time.time() - t0:.0f} s)", flush=True)

    final = stage1
    # decor_lambda per category overrides the global one (0: no stage 2, e.g. where QCD comes from MC)
    lam = cc.get("decor_lambda", cfg.get("decor_lambda", 0))
    if lam > 0 and decor and qcd:
        torch_device = "cuda" if device == "cuda" else "cpu"
        dec_tr = DecorState(Ztr, wtr, np.isin(ytr, qcd), cfg, torch_device)
        dec_mo = DecorState(Zmo, wmo, np.isin(ymo, qcd), cfg, torch_device)
        m_tr = margins(stage1, dtrain, rounds1)
        reg = _regularisation(stage1, rounds1, rec1["eta"], cc, n_classes)
        raw_tr, _, _ = dec_tr(m_tr, with_grad=False)
        scale = (ce_sum(m_tr, ytr, wtr) + reg) / max(raw_tr, EPS)
        log["decor_scale"] = scale
        print(f"{category} fold{fold}: decorrelation scale {scale:.6g} (raw {raw_tr:.6g}, reg {reg:.6g})", flush=True)
        onehot = np.eye(n_classes)[ytr]

        def objective_gpu(predt, _dtrain):
            m = predt.reshape(-1, n_classes)
            grad, hess = tl.grad_hess(m, ytr, wtr)
            _, g_dec, h_dec = dec_tr(m.astype(np.float64))
            idx = tl._const(dec_tr.idx)
            grad[idx] += lam * scale * tl.torch.as_tensor(g_dec, device="cuda")
            hess[idx] = tl.torch.clamp(hess[idx] + lam * scale * tl.torch.as_tensor(h_dec, device="cuda"), min=HESS_FLOOR)
            return grad.float().cpu().numpy(), hess.float().cpu().numpy()

        def objective(predt, _dtrain):
            m = predt.reshape(-1, n_classes).astype(np.float64)
            p = softmax(m)
            grad = (p - onehot) * wtr[:, None]
            hess = np.maximum(2.0 * p * (1.0 - p) * wtr[:, None], HESS_FLOOR)
            _, g_dec, h_dec = dec_tr(m)
            grad[dec_tr.idx] += lam * scale * g_dec
            hess[dec_tr.idx] = np.maximum(hess[dec_tr.idx] + lam * scale * h_dec, HESS_FLOOR)
            return grad.astype(np.float32), hess.astype(np.float32)

        def total_loss(model, r):
            m = margins(model, dmon, r)
            m_tr = model.predict(dtrain, output_margin=True).reshape(-1, n_classes).astype(np.float64)
            return {"monitor": components(m, ymo, wmo, lam * scale * dec_mo(m, with_grad=False)[0]),
                    "train": components(m_tr, ytr, wtr, lam * scale * dec_tr(m_tr, with_grad=False)[0])}

        rec2 = {"eta": [], "loss": []}
        cb2 = _callback(total_loss, cfg, cc, cc["learning_rate_decorr"], rounds1, rec2)
        params2 = dict(params, eta=cc["learning_rate_decorr"])
        stage2 = xgb.train(params2, dtrain, num_boost_round=cc["n_estimators_decorr"], obj=objective_gpu if tl else objective,
                           xgb_model=stage1, callbacks=[cb2], verbose_eval=False)
        final = stage2[: rounds1 + cb2.best_iter + 1]
        log["stage2"] = {"rounds": cb2.best_iter + 1, "best_monitor_loss": cb2.best, "time_s": time.time() - t0}
        print(f"{category} fold{fold}: stage 2 {cb2.best_iter + 1} rounds ({time.time() - t0:.0f} s)", flush=True)
        log["loss_stage2"] = rec2["loss"]
    log["loss_stage1"] = rec1["loss"]
    # Per split and component, at the evaluated rounds (legacy loss_history, for the loss plots).
    kept = [(r, c) for r, c in rec1["components"] if r <= rounds1]
    if final is not stage1:
        kept += [(r, c) for r, c in rec2["components"] if r <= final.num_boosted_rounds()]
    if kept:
        log["loss_components"] = {
            split: {"round": [r for r, _ in kept], **{k: [c[split][k] for _, c in kept] for k in kept[0][1][split]}}
            for split in ("train", "monitor")
        }

    # Legacy layout, read by vvv.ml.inference.CategoryModel.
    (out / "branch.json").write_text(json.dumps({category: [{"name": f} for f in features]}, indent=1))
    (out / "selection.json").write_text(json.dumps({category: {
        "clip_ranges": cc["clip_ranges"], "log_transform": cc["log_transform"], "thresholds": cc["thresholds"]}}, indent=1))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "training_log.json").write_text(json.dumps(log, indent=1, default=float))
    final.save_model(str(out / f"{category}_model.json"))  # last: marks the fold as done

    # Diagnostic plots into the fold directory; a failure is reported, never fails the fold
    # (scripts/plot_training.py redoes them).
    if not plots:
        return final
    try:
        from vvv.ml.plots import plot_fold

        del dtrain, dmon, Xtr, Xmo
        written, summary = plot_fold(out, category, cfg, stage1, final, data, log)
        (out / "plot_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"{category} fold{fold}: {len(written)} plot files ({time.time() - t0:.0f} s)", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"{category} fold{fold}: plotting FAILED ({type(err).__name__}: {err}); "
              f"rerun scripts/plot_training.py", flush=True)
    return f"{final.num_boosted_rounds()} rounds in {time.time() - t0:.0f} s"
