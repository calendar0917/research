"""Shared constants, IO and provenance helpers.

Round: ``pcba-structural-identity-transfer-pilot-v0``.

Every reusable historical asset is addressed by an explicit path plus a
SHA256 recorded in the analysis bundles.  Nothing in this round writes to a
historical directory.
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
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROUND_ID = "pcba-structural-identity-transfer-pilot-v0"
DATASET = "ogbg-molpcba"
N_TASKS = 128
N_MOLECULES = 437_929
SPLIT_SIZES = {"train": 350_343, "valid": 43_793, "test": 43_793}
SEED = 0

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

SCALE = TRACK / "lcrc_pcba_scale_pilot_v1"
CACHE_SRC = SCALE / "cache" / "pcba_v1"
LABEL_ARTIFACT = SCALE / "analysis" / "pcba_labels_trainvalid.npy"
SPLIT_JSON = SCALE / "analysis" / "pcba_split.json"
SPEC_JSON = SCALE / "analysis" / "pcba_spec.json"
SCALE_DATA_AUDIT = SCALE / "analysis" / "data_audit.json"
SCALE_CACHE_MANIFEST = SCALE / "analysis" / "cache_manifest.json"
SCALE_FEATURE_AUDIT = SCALE / "analysis" / "feature_cache_audit.json"

ANALYSIS = ROUND / "analysis"
CACHE = ROUND / "cache"
RUNS = ROUND / "runs"
TESTS = ROUND / "tests"

#: frozen identity of the historical feature cache used here
FEATURE_SPEC_NAME = "lipo_v1"
EXPECTED_FEATURE_SPEC_HASH = "7270f7677b349a46bb193174381abcb84f14d1b4f83bd1362d4aa20389a515ee"
EXPECTED_LABEL_SHA256 = "5c3b5fbe642d80113522832fe01090097b860010868c59f8696bc247d5027d01"
N_ATOM_TYPES = 16
N_BOND_TYPES = 5
N_NBR_CODES = N_ATOM_TYPES * N_BOND_TYPES  # 80, historical spec.n_nbr_codes
N_PATH_CATS = N_ATOM_TYPES * N_BOND_TYPES * N_BOND_TYPES  # 400, historical spec.n_path_codes
#: user-included auxiliary scalar block (fixed by the round instruction)
SIZE_NAMES = ("log1p_n_atoms", "log1p_n_bonds", "unrecorded_A", "unrecorded_S1", "unrecorded_S2")
N_SIZE = len(SIZE_NAMES)

VOCAB_RULES = {
    "A": {"min_df": 1, "cap": None},
    "S1": {"min_df": 10, "cap": 1024},
    "S2": {"min_df": 10, "cap": 4096},
}
FAMILIES = ("A", "S1", "S2")

RECIPE = {
    "seed": SEED,
    "batch_size": 1024,
    "optimizer": "AdamW",
    "peak_lr": 1e-3,
    "min_lr": 1e-4,
    "weight_decay": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "grad_clip": 5.0,
    "dtype": "float32",
    "tf32": False,
    "dropout": 0.0,
    "loss": "masked observed-entry BCEWithLogitsLoss (mean over observed entries)",
    "warmup_steps": "one epoch, linear 1e-4 -> 1e-3",
    "scheduler": "per-step cosine 1e-3 -> 1e-4 after warmup",
    "epochs": {"SOURCE": 8, "TARGET": 15, "REAL": 15, "NULL": 15},
    "epoch_ckpts": {"SOURCE": [1, 4, 8], "TARGET": [1, 5, 10, 15], "REAL": [1, 5, 10, 15], "NULL": [1, 5, 10, 15]},
    "e_model_init": "Normal(0, 0.05), torch gen seed0",
    "head_init": "torch.nn.init.xavier_uniform_ on [133, n_task], bias 0, seed0",
}
#: allowed short schedule (only used if the pre-check predicts the normal
#: schedule cannot fit the budget; decided before any formal training)
SHORT_RECIPE_OVERRIDE = {
    "epochs": {"SOURCE": 4, "TARGET": 8, "REAL": 8, "NULL": 8},
    "epoch_ckpts": {"SOURCE": [1, 2, 4], "TARGET": [1, 4, 8], "REAL": [1, 4, 8], "NULL": [1, 4, 8]},
}
TASK94_EXCLUDED = 94


# ---------------------------------------------------------------------------
# basic utilities
# ---------------------------------------------------------------------------


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"[{utcnow()}] {msg}", flush=True)


def sha256_file(path: Path | str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def index_hash(values: Iterable[int]) -> str:
    return sha256_array(np.asarray(list(values), dtype=np.int64))


def tree_sha(path: Path | str, names: Sequence[str] | None = None) -> dict[str, Any]:
    """Content hash over a directory (or a fixed file list), order-independent."""
    path = Path(path)
    if names is None:
        files = sorted(p for p in path.rglob("*") if p.is_file())
    else:
        files = [path / n for n in names]
    items = []
    total = 0
    for f in files:
        digest = sha256_file(f)
        items.append({"name": f.name, "bytes": int(f.stat().st_size), "sha256": digest})
        total += int(f.stat().st_size)
    h = hashlib.sha256()
    for it in items:
        h.update(f"{it['name']}:{it['sha256']}\n".encode())
    return {"root": str(path), "n_files": len(items), "bytes": total, "sha256": h.hexdigest(), "files": items}


def json_dump(path: Path | str, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def json_load(path: Path | str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def repo_rel(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
        return out.stdout.strip()

    commit = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain"))
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "git_subject": run("log", "-1", "--pretty=%s"),
    }


def env_state() -> dict[str, Any]:
    import torch

    out = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "hostname": platform.node(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cudnn": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        out["cuda_devices"] = [
            {"index": i, "name": torch.cuda.get_device_name(i), "capability": list(torch.cuda.get_device_capability(i))}
            for i in range(torch.cuda.device_count())
        ]
    return out


def atomic_save_npz(path: Path | str, **arrays: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load_spec() -> dict[str, Any]:
    spec = json_load(SPEC_JSON)
    return spec


def read_split() -> dict[str, np.ndarray]:
    payload = json_load(SPLIT_JSON)
    split = {k: np.asarray(payload["rows"][k], dtype=np.int64) for k in ("train", "valid", "test")}
    return split


def boundary() -> dict[str, Any]:
    return {
        "test_policy": "official Test rows are never read, predicted or evaluated",
        "test_rows_used": 0,
        "valid_role": "development evaluation only",
        "datasets": [DATASET],
    }
