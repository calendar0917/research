"""Shared constants / IO for ``shared_structural_computation_generalization_v0``.

Read-only reuse of the frozen structural enumeration and descriptor code of the
previous round (``structural_role_sharing_route_8h_v0`` / ``structure_role_response_v0``);
no file of those rounds is modified.  The only data inputs are the physically
isolated MolLipo Train/Valid cache and the two frozen D0/D1 splits of the
Official Train rows.  Official Test is never constructed, read or evaluated.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "shared_structural_computation_generalization_v0"
PROTOCOL_ID = "sscg-v0"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]
STRUCT = REPO / "tracks" / "structural-sufficiency"

SRR_CODE = STRUCT / "structure_role_response_v0" / "code"
SRSR_CODE = STRUCT / "structural_role_sharing_route_8h_v0" / "code"
for _p in (SRR_CODE, SRSR_CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
FIGURES = ROUND / "figures"
TESTS = ROUND / "tests"

ISOLATED_CACHE = STRUCT / "common_readout_confirmation_v1" / "data" / "mollipo_train_valid_v1.npz"
ISOLATED_SHA256 = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"

SPLIT_FILES = {
    "D0": STRUCT / "acra_relation_generalization_pilot_v1" / "data" / "split_train_sub_dev.json",
    "D1": STRUCT / "structural_path_composition_route_v1" / "data" / "split_train_sub_dev_d1.json",
}
SPLIT_KEYS = {
    "D0": ("train_sub_rows", "dev_rows"),
    "D1": ("fit_rows", "heldout_rows"),
}
SPLIT_IDENTITY = {
    "D0": "60ac13c04fb0dab484fc8e7cc28f2a85450794ed3ebeeb0a87d1b41c3532559e",
    "D1": "c94e2d4bd92e51ab91119923d61e955f5a2f686fc1751883e858fce88dab6bee",
}

TEACHER_CACHE = STRUCT / "shared_slot_operator_pilot_v0" / "data" / "teacher_z_v1.npz"
TEACHER_SHA256 = "8be72112cae1b0cb78fa076f7c8ec325619913da7c488c8c2c243a56fd5762b7"
TEACHER_CHECKPOINT = STRUCT / "structure_role_response_v0" / "results" / "RAW-GNN-V_s0" / "checkpoint_final.pt"

DATASET = "ogbg-mollipo"
N_OFFICIAL_TRAIN = 3360
N_OFFICIAL_VALID = 420

#: frozen SRR-v0 dictionary rule (CORE)
DICT_SIZES = (1, 2, 3, 4, 5)
MIN_DOC_FREQ = 10
MAX_PER_SIZE = 128
NODE_BASE = 6 * 6 * 16

#: architecture / recipe (inherited NLRE -> SRR DICT-V -> SRSR, unchanged)
Q_DIM = 128
K_RESPONSE = 4
HIDDEN = 64
EPOCHS = 360
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
PRED_HIDDEN = 192
PRED_DROPOUT = 0.10
LOCAL_DROPOUT_LOG = 0.20
MIN_EPOCHS = 80
PATIENCE = 50
SEED = 0
BOOTSTRAP_SEED = 1703
BOOTSTRAP_RESAMPLES = 2000
PERM_SEED = 1703

TRANSFORMS = ("LOG", "SCALED-LOG", "RAW-SCALED")
VARIANTS = ("core", "tail", "tail_null", "all", "all_null",
            "core_score", "tail_score", "tail_null_score", "all_score")


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"[{utcnow()}] {msg}", flush=True)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    """Canonical JSON hash with default separators (frozen split identity)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(obj), handle, indent=1, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def read_json(path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_npz(path, payload: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **{k: np.asarray(v) for k, v in payload.items()})
    tmp.replace(path)


def write_csv(path, rows: Sequence[Mapping[str, Any]], keys: Sequence[str] | None = None) -> None:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if keys is None:
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(keys), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    tmp.replace(path)


def git_state() -> dict[str, Any]:
    def run(args):
        try:
            out = subprocess.run(args, capture_output=True, text=True, check=False,
                                 cwd=str(REPO))
            return out.stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    return {"commit": run(["git", "rev-parse", "HEAD"]),
            "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty": bool(run(["git", "status", "--porcelain"]))}


def environment() -> dict[str, Any]:
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "hostname": platform.node(),
            "platform": platform.platform()}


def load_split(split: str) -> dict[str, Any]:
    path = SPLIT_FILES[split]
    info = read_json(path)
    fit_key, dev_key = SPLIT_KEYS[split]
    fit = np.asarray(info[fit_key], np.int64)
    dev = np.asarray(info[dev_key], np.int64)
    ident = sha256_json({fit_key: info[fit_key], dev_key: info[dev_key],
                         "seed": info["seed"]})
    if str(info.get("split_sha256")) != ident:
        raise ValueError(f"{split} file split_sha256 mismatch")
    out = {"split": split, "path": str(path), "file_sha256": sha256_file(path),
           "fit_rows": fit, "dev_rows": dev,
           "fit_rows_sha256": sha256_array(fit), "dev_rows_sha256": sha256_array(dev),
           "identity_sha256": ident,
           "scaffold_by_row": {int(k): str(v) for k, v in info["scaffold_by_row"].items()}}
    if ident != SPLIT_IDENTITY[split]:
        raise ValueError(f"{split} split identity mismatch: {ident}")
    if fit.size != 2856 or dev.size != 504:
        raise ValueError(f"{split} unexpected sizes {fit.size}/{dev.size}")
    return out


def teacher_load(keys: Sequence[str]) -> dict[str, np.ndarray]:
    """Whitelist reader: only the explicitly allowed Teacher keys are touched."""
    sha = sha256_file(TEACHER_CACHE)
    if sha != TEACHER_SHA256:
        raise ValueError(f"teacher cache sha mismatch: {sha}")
    allowed = set(keys)
    with np.load(TEACHER_CACHE, allow_pickle=False) as handle:
        present = set(handle.files)
        missing = sorted(allowed - present)
        if missing:
            raise KeyError(f"teacher keys missing: {missing}")
        out = {k: np.asarray(handle[k]) for k in sorted(allowed)}
    out["_sha256"] = np.asarray(sha)
    out["_keys_read"] = np.asarray(sorted(allowed))
    return out


def isolated_keys(split: str = "train") -> list[str]:
    with np.load(ISOLATED_CACHE, allow_pickle=False) as handle:
        return [k for k in handle.files if f"_{split}" in k]


def load_isolated(split: str, keys: Sequence[str]) -> dict[str, np.ndarray]:
    """Read only whitelisted keys of one split (never a Test key)."""
    sha = sha256_file(ISOLATED_CACHE)
    if sha != ISOLATED_SHA256:
        raise ValueError(f"isolated cache sha mismatch: {sha}")
    out: dict[str, np.ndarray] = {}
    with np.load(ISOLATED_CACHE, allow_pickle=False) as handle:
        files = set(handle.files)
        for key in keys:
            if "test" in key.lower():
                raise RuntimeError(f"test key requested: {key}")
            if key not in files:
                raise KeyError(key)
            out[key] = np.asarray(handle[key])
    out["_sha256"] = np.asarray(sha)
    return out
