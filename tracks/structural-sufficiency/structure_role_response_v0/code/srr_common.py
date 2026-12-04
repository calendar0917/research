"""Frozen constants, data identity and IO for ``structure_role_response_v0``.

The preparation and training processes read exactly one input file: the
physically isolated MolLipo Train/Valid cache inherited from
``common_readout_confirmation_v1``.  Official Test is never constructed, read
or evaluated.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "structure_role_response_v0"
PROTOCOL_ID = "srr-v0"
SCHEMA_RUN = "srr-run-v1"
SCHEMA_CHECKS = "srr-checks-v1"
SCHEMA_CHECKPOINT = "srr-checkpoint-v1"
SCHEMA_DICTIONARY = "srr-dictionary-v1"
SCHEMA_CACHE = "srr-cache-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
TESTS = ROUND / "tests"
FIGURES = ROUND / "figures"

TRACK_ROOT = TRACK
CRC = TRACK / "common_readout_confirmation_v1"
ISOLATED_CACHE = CRC / "data" / "mollipo_train_valid_v1.npz"
EXPECTED_ISOLATED_SHA256 = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"

DATASET = "ogbg-mollipo"
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}
EXPECTED_ROOT_ATOMS = {"train": 90514, "valid": 11467}
SCALER_MEAN = 2.1621607144740187
SCALER_STD = 1.211539840098397

#: node category vocabulary: (atom_class 0..15, charge bucket 0..5, h bucket 0..5)
NODE_BASE = 6 * 6 * 16                      # 576
NODE_LABEL_MAX = NODE_BASE - 1
CLS_MAX = 15
CHARGE_MAX = 5
H_MAX = 5
BOND_LABEL_MAX = 5                          # stored as raw class + 1
BOND_CLASS_MAX = 4

K_RESPONSE = 4
DICT_SIZES: tuple[int, ...] = (1, 2, 3, 4, 5)
MIN_DOC_FREQ = 10
MAX_PER_SIZE = 128
MAX_NON_SINGLE = 512

#: preprocessing seeds / probe streams
NULL_PROBE_SEED = 1703
NULL_PROBES = 8
NULL_REL_FLOOR = 1.0e-3
NULL_MIN_GRAPH_FRACTION = 0.10
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 1703

#: training recipe (inherited Rf, unchanged)
SEEDS: tuple[int, ...] = (0, 1, 2)
EPOCHS = 360
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
STEPS_PER_EPOCH = 27
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
PRED_HIDDEN = 192
DROPOUT = 0.10

HIDDEN = 128
Z_DIM = 556
K = 4
ORTHO_SEED = 20261202

ARMS: tuple[str, ...] = ("RAW-GNN-V", "DICT-S", "DICT-V", "DICT-V-NULL", "DICT-COUNT")
LOW_DIM_ARMS: tuple[str, ...] = ("DICT-S", "DICT-V", "DICT-V-NULL")
ARM_ORDER = ARMS

COMPETITIVE_MARGIN = 0.020
MOMENT_GAIN_FINAL_MIN = 0.010
ORGANISATION_GAIN_FINAL_MIN = 0.010
STRONG_FINAL_MAX = 0.6257809881113435
STRONG_LAST20_MAX = 0.6233203543110923

BUDGET = {
    "cpu_prepare_target_minutes": 60.0,
    "cpu_prepare_hard_minutes": 120.0,
    "gpu_target_a100_hours": 1.40,
    "gpu_hard_a100_hours": 2.00,
    "timing_precheck_epochs": 2,
    "max_units": 15,
}

#: 42 whole-graph descriptors are not read at all by this round.
#: only the raw npz arrays below are touched.
RAW_KEYS = (
    "atom_ptr", "edge_ptr", "atom_class", "atom_charge", "atom_h",
    "edge_u", "edge_v", "edge_class",
)

# ---------------------------------------------------------------------------
# hashing / IO
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode())
    digest.update(str(a.shape).encode())
    digest.update(a.tobytes())
    return digest.hexdigest()


def sha256_state(state: Mapping[str, Any]) -> str:
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            digest.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str))


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_json(path: Path | str, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def atomic_write_npz(path: Path | str, payload: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def utcnow() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(list(args), cwd=str(REPO), text=True,
                                       stderr=subprocess.DEVNULL).strip()

    try:
        commit = run("git", "rev-parse", "HEAD")
        branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
        dirty = bool(run("git", "status", "--porcelain"))
    except Exception:  # pragma: no cover
        commit, branch, dirty = None, None, None
    return {"commit": commit, "branch": branch, "dirty": dirty}


def environment() -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda": torch.version.cuda,
        "hostname": platform.node(),
        "cwd": os.getcwd(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["device"] = {"index": int(torch.cuda.current_device()), "name": props.name,
                         "total_memory": int(props.total_memory), "uuid": str(props.uuid)}
    return out


def log(message: str) -> None:
    print(f"[srr] {message}", flush=True)


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if pred.shape != target.shape:
        raise RuntimeError(f"RMSE shape mismatch {pred.shape} vs {target.shape}")
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for path in sorted((ROUND / "tests").glob("*.py")):
        out[f"tests/{path.name}"] = sha256_file(path)
    out["PROTOCOL.md"] = sha256_file(ROUND / "PROTOCOL.md")
    out["configs/experiment.yaml"] = sha256_file(CONFIGS / "experiment.yaml")
    return out


# ---------------------------------------------------------------------------
# isolated raw data (only Train/Valid keys are accepted)
# ---------------------------------------------------------------------------

_ARRAYS: dict[str, dict[str, np.ndarray]] = {}


def load_raw(path: Path | str | None = None, *, verify: bool = True) -> dict[str, Any]:
    """Load the isolated npz without rebuilding the LCRC/global caches.

    Only ``raw_*`` graph arrays, row ids and labels are materialised.  The
    GINE cache, global descriptors and any Test-like key are not read.
    """
    path = Path(path or ISOLATED_CACHE)
    if not path.is_file():
        raise FileNotFoundError(f"isolated Train/Valid cache missing: {path}")
    actual = sha256_file(path)
    if verify and actual != EXPECTED_ISOLATED_SHA256:
        raise RuntimeError(f"isolated cache SHA-256 mismatch: {actual}")
    with np.load(path, allow_pickle=False) as handle:
        keys = set(handle.files)
        bad = sorted(k for k in keys if "test" in k.lower())
        if bad:
            raise RuntimeError(f"isolated cache contains Test-like keys: {bad}")
        splits = tuple(str(x) for x in handle["split_names"].tolist())
        if splits != SPLITS:
            raise RuntimeError(f"split names {splits} != {SPLITS}")
        out: dict[str, Any] = {
            "path": str(path.relative_to(REPO)),
            "sha256": actual,
            "dataset": str(handle["dataset"]),
            "split_names": splits,
            "targets_raw": {},
            "row_ids": {},
            "raw": {},
            "n_atoms": {},
        }
        for split in SPLITS:
            row_ids = np.asarray(handle[f"row_ids_{split}"], dtype=np.int64)
            labels = np.asarray(handle[f"labels_{split}"], dtype=np.float64)
            if row_ids.size != EXPECTED_SPLIT_SIZES[split]:
                raise RuntimeError(f"{split} size {row_ids.size} != {EXPECTED_SPLIT_SIZES[split]}")
            if labels.size != row_ids.size:
                raise RuntimeError(f"{split} labels/row ids mismatch")
            block = {key: np.asarray(handle[f"raw_{split}_{key}"]) for key in RAW_KEYS}
            n_atoms = int(block["atom_ptr"][-1])
            if n_atoms != EXPECTED_ROOT_ATOMS[split]:
                raise RuntimeError(f"{split} atom total {n_atoms} != {EXPECTED_ROOT_ATOMS[split]}")
            out["row_ids"][split] = row_ids
            out["targets_raw"][split] = labels
            out["raw"][split] = block
            out["n_atoms"][split] = np.diff(block["atom_ptr"]).astype(np.int64)
    # y_std is fixed by the frozen Train-only scaler
    out["y_fit"] = {}
    for split in SPLITS:
        out["y_fit"][split] = (out["targets_raw"][split] - SCALER_MEAN) / SCALER_STD
    return out


def raw_cached(path: Path | str | None = None) -> dict[str, Any]:
    key = str(path or ISOLATED_CACHE)
    if key not in _ARRAYS:
        _ARRAYS[key] = load_raw(path)
    return _ARRAYS[key]


def split_order(data: Mapping[str, Any], split: str) -> np.ndarray:
    """Cache-local rows in ascending official row id (frozen evaluation order)."""
    if split not in SPLITS:
        raise PermissionError(f"split {split} outside the frozen set {SPLITS}")
    return np.argsort(np.asarray(data["row_ids"][split], dtype=np.int64), kind="stable")


# ---------------------------------------------------------------------------
# tiny LEB128 used by the structure codec (actual byte accounting)
# ---------------------------------------------------------------------------


def varint_size(value: int) -> int:
    value = int(value)
    if value < 0:
        raise ValueError("varint values must be non-negative")
    size = 1
    while value >= 0x80:
        value >>= 7
        size += 1
    return size


def varint_write(buffer: bytearray, value: int) -> None:
    value = int(value)
    if value < 0:
        raise ValueError("varint values must be non-negative")
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            buffer.append(byte | 0x80)
        else:
            buffer.append(byte)
            return


def varint_read(buffer: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if offset >= len(buffer):
            raise ValueError("truncated varint")
        byte = buffer[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")
