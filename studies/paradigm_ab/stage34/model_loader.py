"""Unified Stage 3-4 fold-model loader and batch scorer for all 6 Stage-2 model families.

Supports:
  - GBDT families (`xgb`, `lgb`, `catboost`) in `vvv_py` (or via a pipe-connected `vvv_py`
    worker when invoked from `ml_jax`)
  - Neural families (`plr`, `epart`) in `ml_jax` on GPU (or via a pipe-connected `ml_jax`
    worker when invoked from `vvv_py`), refusing CPU execution unless explicitly allowed
  - Recursive `blend` arms (`logit` and `rank` modes, with `va_fold` reference CDF caching)
  - Both `pandas.DataFrame` and `pyarrow.Table` / `RecordBatch` / `dict` inputs via
    `_ArrowFrame` (zero pandas dependency in `ml_jax`, bitwise feature/token parity).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Any

import numpy as np
import pyarrow as pa

_WORK_DIR = Path(__file__).resolve().parents[1]
_ML_DIR = _WORK_DIR / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from features_v26 import (  # noqa: E402
    CHANNELS_UNI,
    CTX_DIM,
    N_TABULAR_FEATURES,
    PAR_T_PROBS,
    SUBSTRUCT,
    TOK4_DIM,
    TOK8_DIM,
    UPART_AK4_PROBS,
    apply_score_filter_masks,
    build_event_part_tensors,
    build_tabular_features,
    derive_fit_jet,
)
from locations import DATA_DIR, ML_JAX_PY, SRC, VVV_PY  # noqa: E402
from stage2_blend_backend import _weighted_rank_cdf_apply  # noqa: E402
from stage2_common import (  # noqa: E402
    TARGET_CLASS_MAP,
    apply_tabular_preprocessor,
    get_subset_specs,
    load_stage2_config,
    logits_to_signal_logit_and_score,
    resolve_latest_complete_fold_dir,
)

DEFAULT_STAGE2_CONFIG = _ML_DIR / "stage2_arms.yaml"
DEFAULT_VVV_PY = VVV_PY
DEFAULT_ML_JAX_PY = ML_JAX_PY
DEFAULT_ARRAYS_V2 = DATA_DIR / "arrays_v2" / "ml_dataset_v26.npz"

GBDT_FAMILIES = ("xgb", "lgb", "catboost")
NEURAL_FAMILIES = ("plr", "epart")
ALL_FAMILIES = (*GBDT_FAMILIES, *NEURAL_FAMILIES, "blend")
FORBIDDEN_COLS = ("m_vv_top2", "m_vvv_cand")


class _ArrowCol:
    """Minimal Series-like wrapper over a pyarrow Array or ChunkedArray."""

    def __init__(self, arr: pa.Array | pa.ChunkedArray) -> None:
        self._arr = arr

    def to_numpy(self, dtype: Any = None) -> np.ndarray:
        out = self._arr.to_numpy(zero_copy_only=False)
        if dtype is not None:
            out = out.astype(dtype, copy=False)
        return out


class _ArrowFrame:
    """Minimal pyarrow.Table adapter matching the DataFrame contract used by features_v26."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table
        self.columns = list(table.column_names)

    def __len__(self) -> int:
        return self._table.num_rows

    def __getitem__(self, key: str) -> _ArrowCol:
        return _ArrowCol(self._table[key])

    @property
    def table(self) -> pa.Table:
        return self._table


class _DictCol:
    """Minimal Series-like wrapper over a NumPy array."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def to_numpy(self, dtype: Any = None) -> np.ndarray:
        if dtype is not None:
            return self._arr.astype(dtype, copy=False)
        return self._arr


class _DictFrame:
    """Minimal dict-of-arrays adapter matching the DataFrame contract used by features_v26."""

    def __init__(self, mapping: dict[str, Any]) -> None:
        self._data = {k: np.asarray(v) for k, v in mapping.items()}
        self.columns = list(self._data.keys())
        lengths = {len(v) for v in self._data.values()}
        if len(lengths) > 1:
            raise ValueError(f"Column lengths in dict frame are inconsistent: {lengths}")
        self._len = next(iter(lengths)) if lengths else 0

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, key: str) -> _DictCol:
        return _DictCol(self._data[key])


def ensure_feature_frame(data: Any) -> Any:
    """Normalize pyarrow.Table, pyarrow.RecordBatch, dict, or pandas.DataFrame to a features_v26 frame."""
    if isinstance(data, (_ArrowFrame, _DictFrame)):
        return data
    if isinstance(data, pa.Table):
        return _ArrowFrame(data)
    if isinstance(data, pa.RecordBatch):
        return _ArrowFrame(pa.Table.from_batches([data]))
    if isinstance(data, dict):
        return _DictFrame(data)
    if hasattr(data, "columns") and hasattr(data, "__len__") and hasattr(data, "__getitem__"):
        return data
    raise TypeError(f"Unsupported feature frame type: {type(data)!r}")


def _frame_to_arrow_table(frame: Any, columns: list[str]) -> pa.Table:
    """Convert a feature frame slice into a pyarrow.Table containing `columns`."""
    if isinstance(frame, _ArrowFrame):
        return frame.table.select(columns)
    arrays = {c: pa.array(frame[c].to_numpy()) for c in columns}
    return pa.table(arrays)


def _derive_fit_columns() -> list[str]:
    cols = ["n_ak8", "n_ak8_cand", "channel_id_uni"]
    for k in range(4):
        cols.extend(
            [
                f"ak8_{k}_pt",
                f"ak8_{k}_switched",
                f"ak8_{k}_vsc",
                f"ak8_{k}_m_sd",
                f"ak8_{k}_m_reg_w2p",
                f"ak8_{k}_m_reg_gen",
            ]
        )
    return cols


def _tabular_columns() -> list[str]:
    cols = _derive_fit_columns() + [
        "n_ak4_all",
        "n_ak4_clean",
        "n_ak4_avail",
        "n_ak8_pass",
        "n_ak4_avail_pass",
        "met_pt",
        "met_phi",
        "min_dphi_met_ak8",
        "min_dphi_met_ak4",
        "max_ak8_tau_prob",
        "ht_ak8",
        "ht_ak4",
        "ht_total",
        "m_jj_avail_near84",
        "had_met_guarded",
    ]
    for k in range(3):
        cols.extend(
            [
                f"ak8_{k}_eta",
                f"ak8_{k}_phi",
                f"ak8_{k}_n_near_ak4_pass",
                f"ak8_{k}_near_ak4_mjj",
                f"ak8_{k}_min_dr_ak4_avail",
            ]
        )
        cols.extend([f"ak8_{k}_prob_{p}" for p in PAR_T_PROBS])
        cols.extend([f"ak8_{k}_{s}" for s in SUBSTRUCT])
    for j in range(6):
        cols.extend([f"ak4_{j}_pt", f"ak4_{j}_eta", f"ak4_{j}_mass", f"ak4_{j}_is_avail"])
        cols.extend([f"ak4_{j}_{p}" for p in UPART_AK4_PROBS])
    return list(dict.fromkeys(cols))


def _epart_columns() -> list[str]:
    cols = _derive_fit_columns() + [
        "n_ak4_avail",
        "n_ak8_pass",
        "n_ak4_avail_pass",
        "met_pt",
        "met_phi",
        "min_dphi_met_ak8",
        "min_dphi_met_ak4",
        "max_ak8_tau_prob",
        "ht_ak8",
        "ht_ak4",
        "m_jj_avail_near84",
        "had_met_guarded",
    ]
    for k in range(4):
        cols.extend(
            [
                f"ak8_{k}_pt",
                f"ak8_{k}_eta",
                f"ak8_{k}_phi",
                f"ak8_{k}_m_sd",
                f"ak8_{k}_m_reg_w2p",
                f"ak8_{k}_m_reg_gen",
                f"ak8_{k}_vsc",
                f"ak8_{k}_switched",
                f"ak8_{k}_n_near_ak4_pass",
                f"ak8_{k}_near_ak4_mjj",
                f"ak8_{k}_min_dr_ak4_avail",
            ]
        )
        cols.extend([f"ak8_{k}_prob_{p}" for p in PAR_T_PROBS])
        cols.extend([f"ak8_{k}_{s}" for s in SUBSTRUCT])
    for j in range(10):
        cols.extend([f"ak4_{j}_pt", f"ak4_{j}_eta", f"ak4_{j}_phi", f"ak4_{j}_mass", f"ak4_{j}_is_avail"])
        cols.extend([f"ak4_{j}_{p}" for p in UPART_AK4_PROBS])
    return list(dict.fromkeys(cols))


def required_input_columns(family: str) -> list[str]:
    """Return deduplicated Parquet input columns required by `family` (excluding forbidden columns)."""
    if family in (*GBDT_FAMILIES, "plr"):
        cols = _tabular_columns()
    elif family == "epart":
        cols = _epart_columns()
    elif family == "blend":
        cols = list(dict.fromkeys(_tabular_columns() + _epart_columns()))
    else:
        raise ValueError(f"Unsupported model family {family!r}; expected one of {ALL_FAMILIES}")
    for c in cols:
        if (c.startswith("ak8_") and c.endswith("_tau2")) or c in FORBIDDEN_COLS:
            raise AssertionError(f"Forbidden column in required_input_columns({family}): {c}")
    return cols


def _write_msg(stream: Any, payload: bytes) -> None:
    stream.write(struct.pack("<Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF while reading cross-environment worker pipe")
        buf.extend(chunk)
    return bytes(buf)


def _read_msg(stream: Any) -> bytes:
    hdr = _read_exact(stream, 8)
    (n,) = struct.unpack("<Q", hdr)
    return _read_exact(stream, n)


class _CrossEnvWorker:
    """Persistent stdin/stdout pipe worker bridging `vvv_py` and `ml_jax` without temp files."""

    def __init__(
        self,
        *,
        python_exe: Path,
        load_kwargs: dict[str, Any],
        input_columns: list[str],
    ) -> None:
        if not python_exe.is_file():
            raise FileNotFoundError(f"Cross-environment Python interpreter not found: {python_exe}")
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        py_parts = [str(SRC), str(_ML_DIR), str(_WORK_DIR)]
        if env.get("PYTHONPATH"):
            py_parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(py_parts))

        self.input_columns = list(input_columns)
        self._proc = subprocess.Popen(
            [str(python_exe), "-Bu", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=env,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        _write_msg(self._proc.stdin, json.dumps({"cmd": "load", **load_kwargs}).encode("utf-8"))
        try:
            resp = json.loads(_read_msg(self._proc.stdout).decode("utf-8"))
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Failed to start cross-env worker ({python_exe}): {exc}") from exc
        if not resp.get("ok", False):
            err = resp.get("error", "Unknown cross-env worker error")
            self.close()
            raise RuntimeError(f"Cross-env worker load failed: {err}")
        self.remote_metadata: dict[str, Any] = resp["metadata"]

    def score_batch(self, frame: Any, *, return_class_logits: bool) -> dict[str, np.ndarray | None]:
        if self._proc.poll() is not None:
            raise RuntimeError(f"Cross-env worker exited unexpectedly with code {self._proc.returncode}")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        tbl = _frame_to_arrow_table(frame, self.input_columns)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, tbl.schema) as writer:
            writer.write_table(tbl)
        arrow_bytes = sink.getvalue().to_pybytes()

        req = json.dumps({"cmd": "score", "return_class_logits": bool(return_class_logits)}).encode("utf-8")
        _write_msg(self._proc.stdin, req)
        _write_msg(self._proc.stdin, arrow_bytes)

        resp = json.loads(_read_msg(self._proc.stdout).decode("utf-8"))
        if not resp.get("ok", False):
            raise RuntimeError(f"Cross-env worker score failed: {resp.get('error', 'unknown')}")
        npz_bytes = _read_msg(self._proc.stdout)
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as zp:
            return {
                "sig_logit": zp["sig_logit"],
                "sig_score": zp["sig_score"],
                "probs": zp["probs"],
                "class_logits": zp["class_logits"] if "class_logits" in zp.files else None,
            }

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    _write_msg(proc.stdin, json.dumps({"cmd": "close"}).encode("utf-8"))
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        self._proc = None


@dataclass
class ArmFoldPredictor:
    """Loaded Stage-2 fold predictor supporting direct or cross-environment scoring."""

    arm_name: str
    arm_dir: Path
    fold_dir: Path
    attempt_dir: str
    test_fold: int
    va_fold: int
    family: str
    split: str
    target_mode: str
    n_classes: int
    filter_mode: str
    converged: bool
    require_converged_overridden: bool
    jax_backend: str | None
    cpu_neural_override: bool
    threads: int
    eval_bs: int
    subsets: dict[str, dict[str, Any]] = field(default_factory=dict)
    gbdt_parent: ArmFoldPredictor | None = None
    nn_parent: ArmFoldPredictor | None = None
    remote_worker: _CrossEnvWorker | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __enter__(self) -> ArmFoldPredictor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self.remote_worker is not None:
            self.remote_worker.close()
            self.remote_worker = None
        if self.gbdt_parent is not None:
            self.gbdt_parent.close()
        if self.nn_parent is not None:
            self.nn_parent.close()


def _resolve_blend_split(
    summary: dict[str, Any],
    arm_dir: Path,
    stage2_config: str | Path | None,
) -> str:
    split = summary.get("split")
    if split is None:
        cfg_path = Path(stage2_config) if stage2_config is not None else DEFAULT_STAGE2_CONFIG
        arm_name = str(summary.get("arm", arm_dir.name))
        if cfg_path.is_file():
            cfg = load_stage2_config(cfg_path)
            if arm_name in cfg.get("arms", {}):
                split = cfg["arms"][arm_name].get("split")
    if split is None:
        sub_keys = set(summary.get("subsets", {}).keys())
        if sub_keys == {"union"}:
            split = "1ch"
        elif sub_keys == {"all_had_union", "had_met"}:
            split = "2ch"
        elif sub_keys == set(CHANNELS_UNI.values()):
            split = "per_ch"
        else:
            raise ValueError(f"Cannot infer blend split for {arm_dir} from subsets={sorted(sub_keys)}")
    expected_subs = [s for s, _ in get_subset_specs(str(split), np.arange(5, dtype=np.int8))]
    actual_subs = list(summary.get("subsets", {}).keys())
    if actual_subs != expected_subs:
        raise ValueError(
            f"Blend subset mismatch for {arm_dir} (split={split}): summary has {actual_subs}, expected {expected_subs}"
        )
    return str(split)


def _resolve_arrays_npz_for_blend(arm_dir: Path, arrays_npz: str | Path | None) -> Path:
    if arrays_npz is not None:
        p = Path(arrays_npz)
        if not p.is_file():
            raise FileNotFoundError(f"Requested arrays_npz not found: {p}")
        return p
    stage2_summary_p = arm_dir.parent / "stage2_summary.json"
    if stage2_summary_p.is_file():
        js = json.loads(stage2_summary_p.read_text())
        if js.get("npz"):
            p = Path(js["npz"])
            if p.is_file():
                return p
            raise FileNotFoundError(f"arrays npz referenced in {stage2_summary_p} not found: {p}")
    if DEFAULT_ARRAYS_V2.is_file():
        return DEFAULT_ARRAYS_V2
    raise FileNotFoundError(
        f"Cannot resolve arrays npz for rank-mode blend under {arm_dir}; pass arrays_npz explicitly"
    )


def _validate_prior_offsets(offsets: Any, target_mode: str, context: str) -> list[float | None]:
    if not isinstance(offsets, list):
        raise ValueError(f"{context}: prior_correction.offsets_list must be a list, got {type(offsets)!r}")
    expected_len = 1 if target_mode == "binary" else int(TARGET_CLASS_MAP[target_mode]["n_classes"])
    if len(offsets) != expected_len:
        raise ValueError(f"{context}: expected {expected_len} prior offsets for {target_mode}, got {len(offsets)}")
    if target_mode == "binary" and (offsets[0] is None or not np.isfinite(float(offsets[0]))):
        raise ValueError(f"{context}: invalid binary prior offset {offsets}")
    return [None if v is None else float(v) for v in offsets]


def _load_gbdt_subsets(
    *,
    family: str,
    target_mode: str,
    summary: dict[str, Any],
    fold_dir: Path,
) -> dict[str, dict[str, Any]]:
    if int(summary.get("n_tabular_features", N_TABULAR_FEATURES)) != N_TABULAR_FEATURES:
        raise ValueError(
            f"{fold_dir}: n_tabular_features={summary.get('n_tabular_features')} != {N_TABULAR_FEATURES}"
        )
    if family == "xgb":
        import xgboost as xgb
    elif family == "lgb":
        import lightgbm as lgb
    elif family == "catboost":
        from catboost import CatBoostClassifier
    else:
        raise ValueError(f"Unexpected GBDT family: {family}")

    subsets_out: dict[str, dict[str, Any]] = {}
    for sub_name, ss in summary["subsets"].items():
        mdl_path = Path(ss["model_path"])
        if not mdl_path.is_file():
            raise FileNotFoundError(f"Missing GBDT model checkpoint: {mdl_path}")
        best_iter = int(ss["best_iter"])
        offsets = _validate_prior_offsets(
            ss.get("prior_correction", {}).get("offsets_list"),
            target_mode,
            f"{fold_dir.parent.name}/{fold_dir.name}/{sub_name}",
        )
        if family == "xgb":
            model_obj = xgb.Booster()
            model_obj.load_model(str(mdl_path))
        elif family == "lgb":
            model_obj = lgb.Booster(model_file=str(mdl_path))
        else:
            model_obj = CatBoostClassifier()
            model_obj.load_model(str(mdl_path))
        subsets_out[sub_name] = {
            "model_obj": model_obj,
            "best_iter": best_iter,
            "offsets": offsets,
            "model_path": str(mdl_path),
        }
    return subsets_out


def _load_neural_subsets(
    *,
    family: str,
    target_mode: str,
    n_classes: int,
    summary: dict[str, Any],
    fold_dir: Path,
    allow_cpu_neural: bool,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Load PLRNet or EventParTV26 checkpoints and normalization states for one fold.

    For `epart`, `mask_fit_cone_pairs` is a static Equinox field not stored in `.eqx` leaves
    and is read from `summary.json` (must be bool when present). When the key is absent from
    a legacy fold `summary.json`, it defaults to `True` because the F-G2a-05 in-cone AK4-AK4
    pair masking (`both_in_fit_cone_44`) was hard-coded on in `ml/event_part_v26.py` at
    `2026-12-14 01:31:59-05:00` (between `.bak_20261214-0131` and `.bak_20261214-0818`),
    and every Stage-2 directory used by Stage 3-4 (`stage2_smoke_g2a_fix`,
    `stage2_smoke_g2a_rereview`, `stage2_smoke_g2a_fix2`, `stage2_smoke_g2a_rereview2`,
    `stage2_prod`) was produced after that timestamp while earlier directories
    (`stage2_smoke_v2`, `stage2_smoke_full`) are unused by any Stage-3 code, test, or pilot.
    """
    import equinox as eqx
    import jax

    from event_part_v26 import EventParTV26
    from stage2_neural_backend import PLRNet

    backend = str(jax.default_backend())
    if backend != "gpu" and not allow_cpu_neural:
        raise RuntimeError(
            f"Refusing neural model '{summary.get('arm')}' on JAX backend='{backend}' "
            f"(devices={[str(d) for d in jax.devices()]}): Task 13 observed CPU float32 attention drift "
            "up to 2.26e-3. Run on a GPU node or pass allow_cpu_neural=True for unit tests only."
        )

    @eqx.filter_jit
    def _infer_fn(model, *args_in):
        return jax.vmap(model)(*args_in)

    subsets_out: dict[str, dict[str, Any]] = {}
    for sub_name, ss in summary["subsets"].items():
        hp = ss["chosen_hyperparams"]
        ckpt_path = Path(ss["ckpt_path"])
        norm_path = Path(ss["norm_path"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing neural checkpoint: {ckpt_path}")
        if not norm_path.is_file():
            raise FileNotFoundError(f"Missing neural norm file: {norm_path}")
        offsets = _validate_prior_offsets(
            ss.get("prior_correction", {}).get("offsets_list"),
            target_mode,
            f"{fold_dir.parent.name}/{fold_dir.name}/{sub_name}",
        )
        with np.load(norm_path, allow_pickle=False) as zn:
            norm_state = {k: zn[k] for k in zn.files}

        if family == "plr":
            for k in ("med", "mean", "std", "log_mask"):
                if k not in norm_state or norm_state[k].shape != (N_TABULAR_FEATURES,):
                    raise ValueError(f"{norm_path}: invalid PLR norm key '{k}'")
            skel = PLRNet(
                in_dim=N_TABULAR_FEATURES,
                n_classes=n_classes,
                n_freq=int(hp["n_freq"]),
                width=int(hp["width"]),
                n_blocks=int(hp["n_blocks"]),
                key=jax.random.PRNGKey(0),
            )
        else:
            for k in ("ctx_mean", "ctx_std"):
                if k not in norm_state or norm_state[k].shape != (CTX_DIM,):
                    raise ValueError(f"{norm_path}: invalid EventParT norm key '{k}'")
            if "mask_fit_cone_pairs" in summary:
                raw_mask_flag = summary["mask_fit_cone_pairs"]
                if not isinstance(raw_mask_flag, bool):
                    raise ValueError(
                        f"{fold_dir}/summary.json: mask_fit_cone_pairs must be bool, got {raw_mask_flag!r}"
                    )
                mask_fit_cone_pairs = raw_mask_flag
            else:
                mask_fit_cone_pairs = True
            skel = EventParTV26(
                f8_in_dim=TOK8_DIM,
                f4_in_dim=TOK4_DIM - 1,
                ctx_dim=CTX_DIM,
                n_classes=n_classes,
                d_model=int(hp["d_model"]),
                n_heads=int(hp["n_heads"]),
                n_layers=int(hp["n_layers"]),
                mask_fit_cone_pairs=mask_fit_cone_pairs,
                key=jax.random.PRNGKey(0),
            )

        model = eqx.tree_deserialise_leaves(ckpt_path, skel)
        subsets_out[sub_name] = {
            "model": model,
            "infer_fn": _infer_fn,
            "norm_state": norm_state,
            "offsets": offsets,
            "chosen_hyperparams": hp,
            "ckpt_path": str(ckpt_path),
            "norm_path": str(norm_path),
        }
    return subsets_out, backend


def _load_blend_subsets(
    *,
    arm_dir: Path,
    fold_dir: Path,
    summary: dict[str, Any],
    split: str,
    test_fold: int,
    va_fold: int,
    gbdt_fold_dir: Path,
    nn_fold_dir: Path,
    arrays_npz: str | Path | None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    subsets_out: dict[str, dict[str, Any]] = {}
    need_rank = any(sv.get("chosen_mode") == "rank" for sv in summary["subsets"].values())
    arrays_used: str | None = None

    g_va_map: np.ndarray | None = None
    n_va_map: np.ndarray | None = None
    npz_ch: np.ndarray | None = None
    npz_fold: np.ndarray | None = None
    npz_w: np.ndarray | None = None
    npz_mc: np.ndarray | None = None
    npz_subsets: dict[str, np.ndarray] = {}

    if need_rank:
        npz_path = _resolve_arrays_npz_for_blend(arm_dir, arrays_npz)
        arrays_used = str(npz_path)
        with np.load(npz_path, allow_pickle=False) as d:
            npz_ch = d["ch_id"]
            npz_fold = d["fold"]
            npz_w = d["w"].astype(np.float64)
            npz_mc = d["is_mc"]
        n_ev = len(npz_w)
        with np.load(gbdt_fold_dir / "preds.npz", allow_pickle=False) as gp, np.load(
            nn_fold_dir / "preds.npz", allow_pickle=False
        ) as np_z:
            g_va_idx = gp["va_idx"]
            g_va_logit = gp["va_logit"].astype(np.float64)
            n_va_idx = np_z["va_idx"]
            n_va_logit = np_z["va_logit"].astype(np.float64)
        if not np.array_equal(g_va_idx, n_va_idx):
            raise ValueError(f"va_idx mismatch between {gbdt_fold_dir} and {nn_fold_dir} for rank blend")
        if len(g_va_idx) > 0 and int(np.max(g_va_idx)) >= n_ev:
            raise ValueError(
                f"Parent preds va_idx max={int(np.max(g_va_idx))} >= len({npz_path})={n_ev}; "
                "wrong arrays_npz passed for rank blend"
            )
        g_va_map = np.full(n_ev, np.nan, dtype=np.float64)
        n_va_map = np.full(n_ev, np.nan, dtype=np.float64)
        g_va_map[g_va_idx] = g_va_logit
        n_va_map[n_va_idx] = n_va_logit
        npz_subsets = dict(get_subset_specs(split, npz_ch))

    for sub_name, ss in summary["subsets"].items():
        mode = str(ss["chosen_mode"])
        alpha = float(ss["chosen_alpha"])
        st = ss["logit_stats_va"]
        entry: dict[str, Any] = {
            "chosen_mode": mode,
            "chosen_alpha": alpha,
            "logit_stats_va": {k: float(v) for k, v in st.items()},
        }
        if mode == "rank":
            assert g_va_map is not None and n_va_map is not None
            assert npz_fold is not None and npz_mc is not None and npz_w is not None
            va_sub = np.flatnonzero(npz_subsets[sub_name] & (npz_fold == va_fold) & (npz_mc == 1) & (npz_w > 0.0))
            if len(va_sub) != int(ss["n_va"]):
                raise ValueError(
                    f"Rank blend {fold_dir}/{sub_name}: n_va mismatch ({len(va_sub)} vs summary {ss['n_va']}) "
                    f"using arrays_npz={arrays_used}"
                )
            gv = g_va_map[va_sub]
            nv = n_va_map[va_sub]
            wv = npz_w[va_sub]
            if np.any(~np.isfinite(gv)) or np.any(~np.isfinite(nv)):
                raise ValueError(f"Non-finite parent validation logits in rank blend {fold_dir}/{sub_name}")
            wv_n = wv / float(np.sum(wv))
            mu_g = float(np.sum(wv_n * gv))
            mu_n = float(np.sum(wv_n * nv))
            sd_g = max(float(np.sqrt(np.sum(wv_n * (gv - mu_g) ** 2))), 1e-6)
            sd_n = max(float(np.sqrt(np.sum(wv_n * (nv - mu_n) ** 2))), 1e-6)
            if (
                abs(mu_g - float(st["mu_g"])) > 1e-9
                or abs(sd_g - float(st["sd_g"])) > 1e-9
                or abs(mu_n - float(st["mu_n"])) > 1e-9
                or abs(sd_n - float(st["sd_n"])) > 1e-9
            ):
                raise ValueError(
                    f"Rank blend {fold_dir}/{sub_name} validation stats mismatch vs arrays_npz={arrays_used}"
                )
            entry["gv"] = np.ascontiguousarray(gv, dtype=np.float64)
            entry["nv"] = np.ascontiguousarray(nv, dtype=np.float64)
            entry["wv"] = np.ascontiguousarray(wv, dtype=np.float64)
        elif mode != "logit":
            raise ValueError(f"Unsupported blend mode {mode!r} in {fold_dir}/{sub_name}")
        subsets_out[sub_name] = entry
    return subsets_out, arrays_used


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def load_arm_fold_predictor(
    arm_dir: str | Path,
    test_fold: int,
    require_converged: bool = True,
    *,
    allow_cpu_neural: bool = False,
    stage2_config: str | Path | None = None,
    arrays_npz: str | Path | None = None,
    threads: int = 4,
    eval_bs: int = 4096,
    allow_cross_env: bool = True,
    vvv_py: str | Path | None = None,
    ml_jax_py: str | Path | None = None,
) -> ArmFoldPredictor:
    """Load the latest complete attempt for `(arm_dir, test_fold)` and enforce convergence/GPU rules."""
    arm_p = Path(arm_dir)
    f = int(test_fold)
    fold_dir = resolve_latest_complete_fold_dir(arm_p, f)
    if fold_dir is None:
        raise FileNotFoundError(f"No complete fold{f} directory (with preds.npz) found under {arm_p}")
    sum_p = fold_dir / "summary.json"
    if not sum_p.is_file():
        raise FileNotFoundError(f"Missing summary.json in resolved fold directory: {fold_dir}")
    summary = json.loads(sum_p.read_text())
    if int(summary.get("test_fold", f)) != f:
        raise ValueError(f"{sum_p}: test_fold={summary.get('test_fold')} != requested {f}")

    family = str(summary["family"])
    if family not in ALL_FAMILIES:
        raise ValueError(f"{sum_p}: unsupported family {family!r}")
    arm_name = str(summary.get("arm", arm_p.name))
    va_fold = int(summary.get("va_fold", (f + 1) % 5))

    if family == "blend":
        split = _resolve_blend_split(summary, arm_p, stage2_config)
        target_mode = str(summary.get("target_mode", "binary"))
        if target_mode != "binary":
            raise ValueError(f"Blend arm {arm_name} has unexpected target_mode={target_mode!r}")
        filter_mode = "raw_sym"
        own_converged = bool(summary.get("converged", False))
        if not summary.get("prior_calibrated", False):
            raise RuntimeError(f"{arm_name} fold{f}: blend summary missing prior_calibrated=True")
    else:
        split = str(summary["split"])
        target_mode = str(summary["target_mode"])
        if target_mode not in TARGET_CLASS_MAP:
            raise ValueError(f"{sum_p}: unsupported target_mode {target_mode!r}")
        filter_mode = str(summary.get("filter_mode", "raw_sym"))
        nonconv_subs = [sn for sn, sv in summary.get("subsets", {}).items() if not bool(sv.get("converged", False))]
        own_converged = bool(summary.get("converged", False)) and (len(nonconv_subs) == 0)

    n_classes = int(TARGET_CLASS_MAP[target_mode]["n_classes"])

    if require_converged and not own_converged:
        raise RuntimeError(
            f"Refusing non-converged fold: arm={arm_name}, fold={f}, attempt={fold_dir.name}, "
            f"converged={summary.get('converged')}. Pass require_converged=False for smoke validation only."
        )

    vvv_py_p = Path(vvv_py) if vvv_py is not None else DEFAULT_VVV_PY
    ml_jax_py_p = Path(ml_jax_py) if ml_jax_py is not None else DEFAULT_ML_JAX_PY

    if family in GBDT_FAMILIES:
        mod_map = {"xgb": "xgboost", "lgb": "lightgbm", "catboost": "catboost"}
        if _has_module(mod_map[family]):
            subsets = _load_gbdt_subsets(family=family, target_mode=target_mode, summary=summary, fold_dir=fold_dir)
            meta = {
                "arm": arm_name,
                "family": family,
                "split": split,
                "target_mode": target_mode,
                "n_classes": n_classes,
                "filter_mode": filter_mode,
                "test_fold": f,
                "va_fold": va_fold,
                "attempt_dir": fold_dir.name,
                "fold_dir": str(fold_dir),
                "converged": own_converged,
                "require_converged_overridden": (not require_converged) and (not own_converged),
                "jax_backend": None,
                "cpu_neural_override": False,
                "cross_env_worker": False,
                "subsets": {
                    sn: {"best_iter": sv["best_iter"], "offsets": sv["offsets"], "model_path": sv["model_path"]}
                    for sn, sv in subsets.items()
                },
            }
            return ArmFoldPredictor(
                arm_name=arm_name,
                arm_dir=arm_p,
                fold_dir=fold_dir,
                attempt_dir=fold_dir.name,
                test_fold=f,
                va_fold=va_fold,
                family=family,
                split=split,
                target_mode=target_mode,
                n_classes=n_classes,
                filter_mode=filter_mode,
                converged=own_converged,
                require_converged_overridden=meta["require_converged_overridden"],
                jax_backend=None,
                cpu_neural_override=False,
                threads=int(threads),
                eval_bs=int(eval_bs),
                subsets=subsets,
                metadata=meta,
            )
        if not allow_cross_env:
            raise ImportError(f"Family {family} requires vvv_py ({mod_map[family]} not installed in current env)")
        worker = _CrossEnvWorker(
            python_exe=vvv_py_p,
            load_kwargs={
                "arm_dir": str(arm_p),
                "test_fold": f,
                "require_converged": bool(require_converged),
                "allow_cpu_neural": bool(allow_cpu_neural),
                "stage2_config": str(stage2_config) if stage2_config is not None else None,
                "arrays_npz": str(arrays_npz) if arrays_npz is not None else None,
                "threads": int(threads),
                "eval_bs": int(eval_bs),
            },
            input_columns=required_input_columns(family),
        )
        remote_meta = dict(worker.remote_metadata)
        remote_meta["cross_env_worker"] = True
        return ArmFoldPredictor(
            arm_name=arm_name,
            arm_dir=arm_p,
            fold_dir=fold_dir,
            attempt_dir=fold_dir.name,
            test_fold=f,
            va_fold=va_fold,
            family=family,
            split=split,
            target_mode=target_mode,
            n_classes=n_classes,
            filter_mode=filter_mode,
            converged=bool(remote_meta["converged"]),
            require_converged_overridden=bool(remote_meta["require_converged_overridden"]),
            jax_backend=remote_meta.get("jax_backend"),
            cpu_neural_override=bool(remote_meta.get("cpu_neural_override", False)),
            threads=int(threads),
            eval_bs=int(eval_bs),
            remote_worker=worker,
            metadata=remote_meta,
        )

    if family in NEURAL_FAMILIES:
        if _has_module("jax") and _has_module("equinox"):
            subsets, backend = _load_neural_subsets(
                family=family,
                target_mode=target_mode,
                n_classes=n_classes,
                summary=summary,
                fold_dir=fold_dir,
                allow_cpu_neural=allow_cpu_neural,
            )
            cpu_ov = (backend != "gpu") and bool(allow_cpu_neural)
            meta = {
                "arm": arm_name,
                "family": family,
                "split": split,
                "target_mode": target_mode,
                "n_classes": n_classes,
                "filter_mode": filter_mode,
                "test_fold": f,
                "va_fold": va_fold,
                "attempt_dir": fold_dir.name,
                "fold_dir": str(fold_dir),
                "converged": own_converged,
                "require_converged_overridden": (not require_converged) and (not own_converged),
                "jax_backend": backend,
                "cpu_neural_override": cpu_ov,
                "cross_env_worker": False,
                "subsets": {
                    sn: {
                        "chosen_hyperparams": sv["chosen_hyperparams"],
                        "offsets": sv["offsets"],
                        "ckpt_path": sv["ckpt_path"],
                        "norm_path": sv["norm_path"],
                    }
                    for sn, sv in subsets.items()
                },
            }
            return ArmFoldPredictor(
                arm_name=arm_name,
                arm_dir=arm_p,
                fold_dir=fold_dir,
                attempt_dir=fold_dir.name,
                test_fold=f,
                va_fold=va_fold,
                family=family,
                split=split,
                target_mode=target_mode,
                n_classes=n_classes,
                filter_mode=filter_mode,
                converged=own_converged,
                require_converged_overridden=meta["require_converged_overridden"],
                jax_backend=backend,
                cpu_neural_override=cpu_ov,
                threads=int(threads),
                eval_bs=int(eval_bs),
                subsets=subsets,
                metadata=meta,
            )
        if not allow_cross_env:
            raise ImportError(f"Family {family} requires ml_jax (jax/equinox not installed in current env)")
        worker = _CrossEnvWorker(
            python_exe=ml_jax_py_p,
            load_kwargs={
                "arm_dir": str(arm_p),
                "test_fold": f,
                "require_converged": bool(require_converged),
                "allow_cpu_neural": bool(allow_cpu_neural),
                "stage2_config": str(stage2_config) if stage2_config is not None else None,
                "arrays_npz": str(arrays_npz) if arrays_npz is not None else None,
                "threads": int(threads),
                "eval_bs": int(eval_bs),
            },
            input_columns=required_input_columns(family),
        )
        remote_meta = dict(worker.remote_metadata)
        remote_meta["cross_env_worker"] = True
        return ArmFoldPredictor(
            arm_name=arm_name,
            arm_dir=arm_p,
            fold_dir=fold_dir,
            attempt_dir=fold_dir.name,
            test_fold=f,
            va_fold=va_fold,
            family=family,
            split=split,
            target_mode=target_mode,
            n_classes=n_classes,
            filter_mode=filter_mode,
            converged=bool(remote_meta["converged"]),
            require_converged_overridden=bool(remote_meta["require_converged_overridden"]),
            jax_backend=remote_meta.get("jax_backend"),
            cpu_neural_override=bool(remote_meta.get("cpu_neural_override", False)),
            threads=int(threads),
            eval_bs=int(eval_bs),
            remote_worker=worker,
            metadata=remote_meta,
        )

    # Blend arm: recursively load both GBDT and NN parents
    gbdt_arm = str(summary["gbdt_arm"])
    nn_arm = str(summary["nn_arm"])
    gbdt_arm_dir = arm_p.parent / gbdt_arm
    nn_arm_dir = arm_p.parent / nn_arm
    gbdt_parent = load_arm_fold_predictor(
        gbdt_arm_dir,
        f,
        require_converged=require_converged,
        allow_cpu_neural=allow_cpu_neural,
        stage2_config=stage2_config,
        arrays_npz=arrays_npz,
        threads=threads,
        eval_bs=eval_bs,
        allow_cross_env=allow_cross_env,
        vvv_py=vvv_py,
        ml_jax_py=ml_jax_py,
    )
    try:
        nn_parent = load_arm_fold_predictor(
            nn_arm_dir,
            f,
            require_converged=require_converged,
            allow_cpu_neural=allow_cpu_neural,
            stage2_config=stage2_config,
            arrays_npz=arrays_npz,
            threads=threads,
            eval_bs=eval_bs,
            allow_cross_env=allow_cross_env,
            vvv_py=vvv_py,
            ml_jax_py=ml_jax_py,
        )
    except Exception:
        gbdt_parent.close()
        raise

    try:
        exp_g_att = summary.get("gbdt_attempt_dir")
        exp_n_att = summary.get("nn_attempt_dir")
        if exp_g_att and gbdt_parent.attempt_dir != exp_g_att:
            raise RuntimeError(
                f"Blend {arm_name} fold{f} expects gbdt_attempt_dir={exp_g_att}, resolved {gbdt_parent.attempt_dir}"
            )
        if exp_n_att and nn_parent.attempt_dir != exp_n_att:
            raise RuntimeError(
                f"Blend {arm_name} fold{f} expects nn_attempt_dir={exp_n_att}, resolved {nn_parent.attempt_dir}"
            )

        blend_subsets, arrays_used = _load_blend_subsets(
            arm_dir=arm_p,
            fold_dir=fold_dir,
            summary=summary,
            split=split,
            test_fold=f,
            va_fold=va_fold,
            gbdt_fold_dir=gbdt_parent.fold_dir,
            nn_fold_dir=nn_parent.fold_dir,
            arrays_npz=arrays_npz,
        )
    except Exception:
        gbdt_parent.close()
        nn_parent.close()
        raise

    all_converged = bool(own_converged and gbdt_parent.converged and nn_parent.converged)
    if require_converged and not all_converged:
        gbdt_parent.close()
        nn_parent.close()
        raise RuntimeError(
            f"Refusing blend {arm_name} fold{f} because parent convergence is incomplete: "
            f"gbdt={gbdt_parent.converged}, nn={nn_parent.converged}"
        )

    meta = {
        "arm": arm_name,
        "family": "blend",
        "split": split,
        "target_mode": target_mode,
        "n_classes": n_classes,
        "filter_mode": filter_mode,
        "test_fold": f,
        "va_fold": va_fold,
        "attempt_dir": fold_dir.name,
        "fold_dir": str(fold_dir),
        "converged": all_converged,
        "own_summary_converged": own_converged,
        "require_converged_overridden": (not require_converged) and (not all_converged),
        "jax_backend": nn_parent.jax_backend,
        "cpu_neural_override": nn_parent.cpu_neural_override,
        "arrays_npz_for_rank": arrays_used,
        "gbdt_parent": gbdt_parent.metadata,
        "nn_parent": nn_parent.metadata,
        "subsets": {
            sn: {
                "chosen_mode": sv["chosen_mode"],
                "chosen_alpha": sv["chosen_alpha"],
                "logit_stats_va": sv["logit_stats_va"],
            }
            for sn, sv in blend_subsets.items()
        },
    }
    return ArmFoldPredictor(
        arm_name=arm_name,
        arm_dir=arm_p,
        fold_dir=fold_dir,
        attempt_dir=fold_dir.name,
        test_fold=f,
        va_fold=va_fold,
        family="blend",
        split=split,
        target_mode=target_mode,
        n_classes=n_classes,
        filter_mode=filter_mode,
        converged=all_converged,
        require_converged_overridden=meta["require_converged_overridden"],
        jax_backend=nn_parent.jax_backend,
        cpu_neural_override=nn_parent.cpu_neural_override,
        threads=int(threads),
        eval_bs=int(eval_bs),
        subsets=blend_subsets,
        gbdt_parent=gbdt_parent,
        nn_parent=nn_parent,
        metadata=meta,
    )


def _apply_prior_offsets_to_margins(margins: np.ndarray, offsets: list[float | None]) -> np.ndarray:
    off_arr = np.asarray([-np.inf if v is None else float(v) for v in offsets], dtype=np.float64)
    return margins.astype(np.float64) + off_arr[None, :]


def combine_blend_logits(
    predictor: ArmFoldPredictor,
    ch_id: np.ndarray,
    gbdt_logit: np.ndarray,
    nn_logit: np.ndarray,
) -> dict[str, np.ndarray | None]:
    """Combine pre-computed parent `(gbdt_logit, nn_logit)` using a loaded blend predictor."""
    if predictor.family != "blend":
        raise ValueError(f"combine_blend_logits requires a blend predictor, got {predictor.family!r}")
    ch = np.asarray(ch_id, dtype=np.int8)
    gt_all = np.asarray(gbdt_logit, dtype=np.float64).reshape(-1)
    nt_all = np.asarray(nn_logit, dtype=np.float64).reshape(-1)
    n_rows = len(ch)
    if len(gt_all) != n_rows or len(nt_all) != n_rows:
        raise ValueError(f"Length mismatch in combine_blend_logits: ch={n_rows}, g={len(gt_all)}, n={len(nt_all)}")
    if n_rows == 0:
        return {
            "sig_logit": np.zeros(0, dtype=np.float64),
            "sig_score": np.zeros(0, dtype=np.float32),
            "probs": np.zeros((0, 1), dtype=np.float32),
            "class_logits": None,
        }
    if np.any((ch < 0) | (ch > 4)):
        raise ValueError("combine_blend_logits received channel_id_uni outside 0..4")

    out_logit = np.full(n_rows, np.nan, dtype=np.float64)
    for sub_name, sub_mask in get_subset_specs(predictor.split, ch):
        if not np.any(sub_mask):
            continue
        ss = predictor.subsets[sub_name]
        mode = ss["chosen_mode"]
        alpha = float(ss["chosen_alpha"])
        st = ss["logit_stats_va"]
        gt = gt_all[sub_mask]
        nt = nt_all[sub_mask]
        if mode == "logit":
            mu_mix = alpha * st["mu_g"] + (1.0 - alpha) * st["mu_n"]
            sd_mix = max(alpha * st["sd_g"] + (1.0 - alpha) * st["sd_n"], 1e-6)
            gt_z = (gt - st["mu_g"]) / st["sd_g"]
            nt_z = (nt - st["mu_n"]) / st["sd_n"]
            out_logit[sub_mask] = mu_mix + sd_mix * (alpha * gt_z + (1.0 - alpha) * nt_z)
        elif mode == "rank":
            rg_te = _weighted_rank_cdf_apply(ss["gv"], ss["wv"], gt)
            rn_te = _weighted_rank_cdf_apply(ss["nv"], ss["wv"], nt)
            p_mix = np.clip(alpha * rg_te + (1.0 - alpha) * rn_te, 1e-15, 1.0 - 1e-15)
            out_logit[sub_mask] = np.log(p_mix / (1.0 - p_mix)) + float(st["prior_shift_va"])
        else:
            raise ValueError(f"Unknown blend mode {mode!r}")

    if np.any(~np.isfinite(out_logit)):
        raise ValueError("Non-finite blend logits produced")
    sig_score = (1.0 / (1.0 + np.exp(-np.clip(out_logit, -35.0, 35.0)))).astype(np.float32)
    return {
        "sig_logit": out_logit,
        "sig_score": sig_score,
        "probs": sig_score[:, None],
        "class_logits": None,
    }


def _score_neural_subset(
    family: str,
    sub_state: dict[str, Any],
    *,
    eval_bs: int,
    X_sub: np.ndarray | None = None,
    toks_sub: dict[str, np.ndarray] | None = None,
    met_phi_sub: np.ndarray | None = None,
    met_pt_sub: np.ndarray | None = None,
) -> np.ndarray:
    import jax.numpy as jnp

    model = sub_state["model"]
    infer_fn = sub_state["infer_fn"]
    norm_state = sub_state["norm_state"]
    n_classes = int(model.n_classes)

    if family == "plr":
        assert X_sub is not None
        nv = len(X_sub)
        xn_all = apply_tabular_preprocessor(X_sub, norm_state)
        chunks: list[np.ndarray] = []
        for s0 in range(0, nv, eval_bs):
            e0 = min(s0 + eval_bs, nv)
            cnt = e0 - s0
            pad_n = eval_bs - cnt
            xb = xn_all[s0:e0]
            if pad_n > 0:
                xb = np.concatenate([xb, np.zeros((pad_n, xb.shape[1]), dtype=np.float32)], axis=0)
            mg = np.asarray(infer_fn(model, jnp.asarray(xb)), dtype=np.float32)[:cnt]
            chunks.append(mg)
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0,) if n_classes == 1 else (0, n_classes), dtype=np.float32)

    assert toks_sub is not None and met_phi_sub is not None and met_pt_sub is not None
    tok8 = toks_sub["tok8"]
    m8 = toks_sub["m8"]
    is_fit8 = toks_sub["is_fit8"]
    tok4 = toks_sub["tok4"]
    m4 = toks_sub["m4"]
    ctx = toks_sub["ctx"]
    nv = len(ctx)
    cmean = norm_state["ctx_mean"]
    cstd = norm_state["ctx_std"]
    cn_all = np.clip((ctx - cmean[None, :]) / cstd[None, :], -8.0, 8.0).astype(np.float32)

    chunks = []
    for s0 in range(0, nv, eval_bs):
        e0 = min(s0 + eval_bs, nv)
        cnt = e0 - s0
        pad_n = eval_bs - cnt
        b8 = tok8[s0:e0]
        bm8 = m8[s0:e0]
        bf8 = is_fit8[s0:e0]
        b4 = tok4[s0:e0]
        bm4 = m4[s0:e0]
        bc = cn_all[s0:e0]
        bmp = met_phi_sub[s0:e0]
        bmet = met_pt_sub[s0:e0]
        if pad_n > 0:
            b8 = np.concatenate([b8, np.zeros((pad_n, *b8.shape[1:]), dtype=np.float32)], axis=0)
            bm8 = np.concatenate([bm8, np.zeros((pad_n, bm8.shape[1]), dtype=np.float32)], axis=0)
            bf8 = np.concatenate([bf8, np.zeros((pad_n, bf8.shape[1]), dtype=np.float32)], axis=0)
            b4 = np.concatenate([b4, np.zeros((pad_n, *b4.shape[1:]), dtype=np.float32)], axis=0)
            bm4 = np.concatenate([bm4, np.zeros((pad_n, bm4.shape[1]), dtype=np.float32)], axis=0)
            bc = np.concatenate([bc, np.zeros((pad_n, bc.shape[1]), dtype=np.float32)], axis=0)
            bmp = np.concatenate([bmp, np.zeros(pad_n, dtype=np.float32)], axis=0)
            bmet = np.concatenate([bmet, np.zeros(pad_n, dtype=np.float32)], axis=0)
        mg = np.asarray(
            infer_fn(
                model,
                jnp.asarray(b8),
                jnp.asarray(bm8),
                jnp.asarray(bf8),
                jnp.asarray(b4),
                jnp.asarray(bm4),
                jnp.asarray(bc),
                jnp.asarray(bmp),
                jnp.asarray(bmet),
            ),
            dtype=np.float32,
        )[:cnt]
        chunks.append(mg)
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0,) if n_classes == 1 else (0, n_classes), dtype=np.float32)


def score_batch(
    predictor: ArmFoldPredictor,
    df_or_arrow: Any,
    *,
    return_class_logits: bool = True,
    parent_logits: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray | None]:
    """Score a batch of pool rows (`channel_id_uni in 0..4`) using `predictor`.

    Returns dict with keys:
      - `sig_logit`: float64 (N,)
      - `sig_score`: float32 (N,)
      - `probs`: float32 (N, n_classes)
      - `class_logits`: float64 (N, n_classes) with prior correction when `target_mode in ('cls6', 'cls8')`
        and `return_class_logits=True`, else `None`.
    """
    frame = ensure_feature_frame(df_or_arrow)
    n_rows = len(frame)
    want_class_logits = bool(return_class_logits and predictor.target_mode in ("cls6", "cls8"))

    if n_rows == 0:
        return {
            "sig_logit": np.zeros(0, dtype=np.float64),
            "sig_score": np.zeros(0, dtype=np.float32),
            "probs": np.zeros((0, predictor.n_classes), dtype=np.float32),
            "class_logits": np.zeros((0, predictor.n_classes), dtype=np.float64) if want_class_logits else None,
        }

    ch_id = frame["channel_id_uni"].to_numpy(dtype=np.int8)
    if np.any((ch_id < 0) | (ch_id > 4)):
        raise ValueError("score_batch requires channel_id_uni in 0..4 for all rows")

    if predictor.remote_worker is not None:
        res = predictor.remote_worker.score_batch(frame, return_class_logits=want_class_logits)
        if not want_class_logits:
            res["class_logits"] = None
        return res

    if predictor.family == "blend":
        if parent_logits is not None:
            gt, nt = parent_logits
        else:
            assert predictor.gbdt_parent is not None and predictor.nn_parent is not None
            g_out = score_batch(predictor.gbdt_parent, frame, return_class_logits=False)
            n_out = score_batch(predictor.nn_parent, frame, return_class_logits=False)
            gt = g_out["sig_logit"]
            nt = n_out["sig_logit"]
        return combine_blend_logits(predictor, ch_id, gt, nt)

    # Feature / token extraction via ml/features_v26.py
    if predictor.family in (*GBDT_FAMILIES, "plr"):
        X_tab, _ = build_tabular_features(frame)
        toks = None
        met_pt = met_phi = None
    else:
        X_tab = None
        toks = build_event_part_tensors(frame)
        met_pt = frame["met_pt"].to_numpy(dtype=np.float32)
        met_phi = frame["met_phi"].to_numpy(dtype=np.float32)
        if np.any(~np.isfinite(met_pt)) or np.any(~np.isfinite(met_phi)):
            raise ValueError("Non-finite met_pt or met_phi encountered in EventParT scoring")
        for k, arr in toks.items():
            if np.any(~np.isfinite(arr)):
                raise ValueError(f"Non-finite values in EventParT tensor '{k}'")
        if predictor.filter_mode == "score_filt":
            m8_u, m4_u = apply_score_filter_masks(toks["tok8"], toks["m8"], toks["tok4"], toks["m4"])
            if np.any(toks["is_fit8"] > m8_u):
                raise AssertionError("Q3 violation in score_batch: is_fit8 > m8_filt")
            toks["m8"] = m8_u
            toks["m4"] = m4_u

    out_logit = np.full(n_rows, np.nan, dtype=np.float64)
    out_score = np.full(n_rows, np.nan, dtype=np.float32)
    out_probs = np.full((n_rows, predictor.n_classes), np.nan, dtype=np.float32)
    out_cls_logits = np.full((n_rows, predictor.n_classes), np.nan, dtype=np.float64) if want_class_logits else None

    if predictor.family in GBDT_FAMILIES:
        from stage2_gbdt_backend import _predict_split_margins

    for sub_name, sub_mask in get_subset_specs(predictor.split, ch_id):
        if not np.any(sub_mask):
            continue
        ss = predictor.subsets[sub_name]
        offsets = ss["offsets"]
        if predictor.family in GBDT_FAMILIES:
            assert X_tab is not None
            margins = _predict_split_margins(
                predictor.family,
                ss["model_obj"],
                int(ss["best_iter"]),
                X_tab[sub_mask],
                threads=predictor.threads,
            )
        elif predictor.family == "plr":
            assert X_tab is not None
            margins = _score_neural_subset("plr", ss, eval_bs=predictor.eval_bs, X_sub=X_tab[sub_mask]).astype(np.float64)
        else:
            assert toks is not None and met_phi is not None and met_pt is not None
            toks_sub = {k: arr[sub_mask] for k, arr in toks.items()}
            margins = _score_neural_subset(
                "epart",
                ss,
                eval_bs=predictor.eval_bs,
                toks_sub=toks_sub,
                met_phi_sub=met_phi[sub_mask],
                met_pt_sub=met_pt[sub_mask],
            ).astype(np.float64)

        lg, sc, pr = logits_to_signal_logit_and_score(margins, predictor.target_mode, prior_log_offsets=offsets)
        out_logit[sub_mask] = lg
        out_score[sub_mask] = sc
        out_probs[sub_mask] = pr
        if out_cls_logits is not None:
            out_cls_logits[sub_mask] = _apply_prior_offsets_to_margins(margins, offsets)

    if np.any(~np.isfinite(out_logit)) or np.any(~np.isfinite(out_score)):
        raise ValueError(f"Non-finite predictions produced for arm={predictor.arm_name}")

    return {
        "sig_logit": out_logit,
        "sig_score": out_score,
        "probs": out_probs,
        "class_logits": out_cls_logits,
    }


def _run_worker_loop() -> None:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    predictor: ArmFoldPredictor | None = None
    try:
        while True:
            try:
                raw_req = _read_msg(stdin)
            except EOFError:
                break
            req = json.loads(raw_req.decode("utf-8"))
            cmd = req.get("cmd")
            if cmd == "close":
                break
            if cmd == "load":
                try:
                    predictor = load_arm_fold_predictor(
                        req["arm_dir"],
                        int(req["test_fold"]),
                        require_converged=bool(req.get("require_converged", True)),
                        allow_cpu_neural=bool(req.get("allow_cpu_neural", False)),
                        stage2_config=req.get("stage2_config"),
                        arrays_npz=req.get("arrays_npz"),
                        threads=int(req.get("threads", 4)),
                        eval_bs=int(req.get("eval_bs", 4096)),
                        allow_cross_env=False,
                    )
                    _write_msg(
                        stdout,
                        json.dumps({"ok": True, "metadata": predictor.metadata}).encode("utf-8"),
                    )
                except Exception as exc:
                    _write_msg(
                        stdout,
                        json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"),
                    )
                    break
            elif cmd == "score":
                if predictor is None:
                    _write_msg(
                        stdout,
                        json.dumps({"ok": False, "error": "Worker received score before load"}).encode("utf-8"),
                    )
                    break
                arrow_bytes = _read_msg(stdin)
                with pa.ipc.open_stream(pa.py_buffer(arrow_bytes)) as reader:
                    tbl = reader.read_all()
                res = score_batch(
                    predictor,
                    tbl,
                    return_class_logits=bool(req.get("return_class_logits", True)),
                )
                buf = io.BytesIO()
                save_kw: dict[str, Any] = {
                    "sig_logit": res["sig_logit"],
                    "sig_score": res["sig_score"],
                    "probs": res["probs"],
                }
                if res["class_logits"] is not None:
                    save_kw["class_logits"] = res["class_logits"]
                np.savez(buf, **save_kw)
                _write_msg(stdout, json.dumps({"ok": True}).encode("utf-8"))
                _write_msg(stdout, buf.getvalue())
            else:
                _write_msg(
                    stdout,
                    json.dumps({"ok": False, "error": f"Unknown worker command: {cmd}"}).encode("utf-8"),
                )
                break
    finally:
        if predictor is not None:
            predictor.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true", help="Run stdin/stdout binary pipe scoring worker.")
    args = ap.parse_args()
    if args.worker:
        _run_worker_loop()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
