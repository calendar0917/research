"""Shared constants / IO for ``structural_role_sharing_route_8h_v0``.

Read-only with respect to every source round.  Inputs are the physically
isolated MolLipo Train/Valid cache and the two frozen D0/D1 splits of the
official Train rows.  Official Test is never constructed, read or evaluated.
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

ROUND_ID = "structural_role_sharing_route_8h_v0"
PROTOCOL_ID = "srsr-v0"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]
STRUCT = REPO / "tracks" / "structural-sufficiency"

SRR_CODE = STRUCT / "structure_role_response_v0" / "code"
SR_CODE = STRUCT / "structure_route_resolution_8h_v1" / "code"
for _p in (SRR_CODE, SR_CODE):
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

DATASET = "ogbg-mollipo"
N_OFFICIAL_TRAIN = 3360
N_OFFICIAL_VALID = 420

#: frozen SRR-v0 dictionary rule
DICT_SIZES = (1, 2, 3, 4, 5)
MIN_DOC_FREQ = 10
MAX_PER_SIZE = 128
MAX_NON_SINGLE = 512
NODE_BASE = 6 * 6 * 16

#: architecture / recipe (inherited NLRE -> SRR DICT-V, unchanged)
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

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 1703
PERM_SEED = 1703

RIDGE_LAMBDAS = (1.0e-3, 1.0e-2, 1.0e-1, 1.0)
SHARE_LAMBDAS = (0.01, 0.1)
RESIDUAL_LAMBDA = 0.1


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def sha256_json(payload: Any) -> str:
    """R2/GWIC canonicalisation (default separators), used for split identity."""
    return sha256_bytes(json.dumps(jsonable(payload), sort_keys=True).encode("utf-8"))


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.str_,)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path | str, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_npz(path: Path | str, payload: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(tmp, **{str(k): np.asarray(v) for k, v in payload.items()})
    tmp.replace(path)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git_state() -> dict[str, Any]:
    def run(args: Sequence[str]) -> str:
        try:
            return subprocess.run(args, cwd=REPO, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:  # pragma: no cover
            return ""

    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "short": run(["git", "rev-parse", "--short", "HEAD"]),
        "dirty": bool(run(["git", "status", "--porcelain"])),
        "branch": run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
    }


def environment() -> dict[str, Any]:
    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "hostname": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def load_split(split: str) -> dict[str, Any]:
    """Fit / Dev row lists of one frozen residual split, identity-verified."""
    if split not in SPLIT_FILES:
        raise KeyError(split)
    payload = read_json(SPLIT_FILES[split])
    fit_key, dev_key = SPLIT_KEYS[split]
    identity = sha256_json({
        fit_key: payload[fit_key],
        dev_key: payload[dev_key],
        "seed": payload["seed"],
    })
    if identity != SPLIT_IDENTITY[split]:
        raise ValueError(f"{split} identity mismatch: {identity}")
    if str(payload.get("split_sha256")) != identity:
        raise ValueError(f"{split} file split_sha256 mismatch")
    fit = np.asarray(payload[fit_key], np.int64)
    dev = np.asarray(payload[dev_key], np.int64)
    if fit.size != 2856 or dev.size != 504:
        raise ValueError(f"{split} sizes changed: {fit.size}/{dev.size}")
    if np.intersect1d(fit, dev).size:
        raise ValueError(f"{split} fit/dev overlap")
    if np.union1d(fit, dev).size != N_OFFICIAL_TRAIN:
        raise ValueError(f"{split} does not cover official Train")
    scaffold = {int(k): str(v) for k, v in payload["scaffold_by_row"].items()}
    return {
        "split": split,
        "fit_rows": fit,
        "dev_rows": dev,
        "scaffold_by_row": scaffold,
        "identity_sha256": identity,
        "file_sha256": sha256_file(SPLIT_FILES[split]),
        "fit_rows_sha256": sha256_array(fit),
        "dev_rows_sha256": sha256_array(dev),
    }


def split_dirs(split: str) -> tuple[str, str]:
    """Names of the two row sets inside one cache (fit first, then dev)."""
    return "fit", "dev"
