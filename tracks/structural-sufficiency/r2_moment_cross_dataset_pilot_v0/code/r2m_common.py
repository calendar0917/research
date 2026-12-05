"""Shared plumbing for ``r2_moment_cross_dataset_pilot_v0``.

Only paths, frozen-source pins, IO/hashing helpers and the two LR schedules live
here.  Every scientific choice is frozen in ``PROTOCOL.md`` and
``configs/pilot.json`` before the formal runs.

The round *imports* the frozen R2/GWIC encoder and the frozen QSR model code; it
never copies or edits them.  ``assert_frozen_sources`` re-verifies every sha256
before a training process is allowed to start.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROUND_DIR = CODE_DIR.parent
REPO_ROOT = ROUND_DIR.parents[2]
STRUCT = REPO_ROOT / "tracks" / "structural-sufficiency"

QSR_ROUND = STRUCT / "quadratic_structural_response_pilot_v0"
QSR_CODE = QSR_ROUND / "code"
R2_CODE = STRUCT / "r2_sentence_replication_v1" / "code"
GWIC_ROUND = STRUCT / "graph_word_incidence_composition_pilot_v0"
GWIC_CODE = GWIC_ROUND / "code"
GWIC_CONFIG = GWIC_ROUND / "configs" / "gwic.json"
PREP_CODE = STRUCT / "lcrc_cross_task_preparation_v1" / "code"
PCBA_CODE = STRUCT / "lcrc_pcba_scale_pilot_v1" / "code"

for _p in (str(R2_CODE), str(QSR_CODE), str(GWIC_CODE), str(PREP_CODE), str(PCBA_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA_DIR = ROUND_DIR / "data"
RUNS_DIR = ROUND_DIR / "runs"
RESULTS_DIR_ALIAS = ROUND_DIR / "results"  # committed copy of the run artefacts
ANALYSIS_DIR = ROUND_DIR / "analysis"
CONFIG_PATH = ROUND_DIR / "configs" / "pilot.json"

# ---------------------------------------------------------------------------
# frozen identities (re-verified at runtime)
# ---------------------------------------------------------------------------
FROZEN = {
    "qsr_model.py": (QSR_CODE / "qsr_model.py",
                     "12ae3da4bf35624c87e2f843282656ad7f554d6bdb2c8b40810768ddc85d9a30"),
    "qsr_common.py": (QSR_CODE / "qsr_common.py",
                      "dd43c39adf9b850698b89ad579cebe59e5175a8a0e168af9920717912f8be2d0"),
    "r2_common.py": (R2_CODE / "r2_common.py",
                     "6d0e0a5f7fc3d901ff89e2e24d04656e6fdf3cf9ae5a25b5ad1928561b9100c5"),
    "gwic_model.py": (GWIC_CODE / "gwic_model.py",
                      "66926facafc97935905ba32ae4771f2a15585a34e0749f26cdb2fb8dff187e73"),
    "gwic_structure.py": (GWIC_CODE / "gwic_structure.py",
                          "97e2e35b272e36043e03a476f58fb6a2edeb3beefc60b15e967c1096c65ecb56"),
    "gwic_common.py": (GWIC_CODE / "gwic_common.py",
                       "6d081769940ed00682c95c8a7c8be382f1592763db269c3067fc14bc3f1a97cb"),
    "gwic.json": (GWIC_CONFIG,
                  "9ed13ab795e7ae8c9e2c447d74a452fa9b6a8e0c3c6c6990b578e1f963a7e090"),
    "molecular_graph.py": (
        PREP_CODE / "molecular_graph.py",
        "59a49724c890efc5aa41f7eed8cb2d848fb782aab768ce990864d990cbbe46db"),
    "pc_metrics.py": (
        PCBA_CODE / "pc_metrics.py",
        "1faaf09b4e759e3389d96be91cb34ada715a81d1255f215f1b28958515e0db5f"),
}

#: frozen 440-dim moment state (definition identical to QSR v0)
STATE_DIM = 440
H_DIM = 96
ATOM_DIM = 48
BOND_DIM = 24
GRAPH_DIM = 8
BLOCK_NAMES = ("h_sum_scaled", "h_mean", "h_moment2", "a_mean", "a_moment2",
               "b_mean", "b_moment2", "graph_scalars")

ZINC_ARCHIVE_SHA256 = {
    "train.pt": "e0f1837b4a19714fcf3a5c6727a30c23f57c3398c8987cab2983214a0e76955b",
    "val.pt": "3f343e47281b85a52bae4b996beb8a230c3d9146d39a45f443bdc36e7e7ab809",
}
#: PyG file name per split
ZINC_SPLIT_FILE = {"train": "train.pt", "valid": "val.pt"}
PCBA_SOURCE_SHA256 = {
    "mapping/mol.csv.gz": "9331d63dc3e6c1793ac96163f45a2edb9c9f02cf040ef05cd4fea5bc1d8dd1a7",
    "split/scaffold/train.csv.gz": "d0c117a0b524ccccf5f6fc9f8a08eac768a3d8074e9c89ccf3353860dda68613",
    "split/scaffold/valid.csv.gz": "f5585e37a88202c0d3348ed8f8db61d4ff6960adbde761bd17a5df07a92828c6",
    "raw/graph-label.csv.gz": "ae9430cf3c2c7697c0318ef1a9f32d6536e4ade48e7e09a81da9ade9fb7bb7a2",
}


class FrozenSourceMismatch(RuntimeError):
    pass


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
        return None if (np.isnan(value) or np.isinf(value)) else value
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return None if (np.isnan(value) or np.isinf(value)) else value
    return value


def write_json(path: Path, payload: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(jsonable(payload), indent=1, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import csv

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(r) for r in rows]
    if not rows:
        Path(path).write_text("")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: jsonable(row.get(k)) for k in fields})


def now_utc() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                         capture_output=True, text=True, check=False)
    return bool(out.stdout.strip())


def seed_everything(seed: int) -> None:
    import random

    import torch

    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def assert_frozen_sources() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (path, expected) in FROZEN.items():
        if not Path(path).is_file():
            raise FrozenSourceMismatch(f"frozen source missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise FrozenSourceMismatch(f"{name}: {actual} != {expected}")
        out[name] = {"path": str(Path(path).relative_to(REPO_ROOT)),
                     "sha256": actual}
    return out


def gwic_dims() -> dict[str, Any]:
    cfg = read_json(GWIC_CONFIG)
    return dict(cfg["dims"])


# ---------------------------------------------------------------------------
# LR schedules (both copied verbatim from the historical recipes)
# ---------------------------------------------------------------------------
def zinc_lr_at(step: int, *, warmup_steps: int, total_steps: int,
               peak: float, minimum: float) -> float:
    """ZINC R0: linear warm-up then per-step cosine (``zinc_arch_discovery``)."""
    step = int(step)
    if step < int(warmup_steps):
        return float(peak) * float(step + 1) / float(max(1, warmup_steps))
    frac = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return float(minimum) + 0.5 * (float(peak) - float(minimum)) * (1.0 + math.cos(math.pi * frac))


def pcba_lr_at(step: int, *, steps_per_epoch: int, total_steps_40: int,
               warmup_start: float, peak: float, minimum: float) -> float:
    """PCBA W2/FIXED1: 1-epoch linear warm-up then per-step cosine over 40 epochs.

    The horizon is always a *prefix* of the frozen 40-epoch schedule; the
    schedule is never recompressed.
    """
    step = int(step)
    warmup = int(steps_per_epoch)
    if step < warmup:
        return float(warmup_start + (peak - warmup_start) * (step + 1) / float(max(1, warmup)))
    frac = min(1.0, (step - warmup) / float(max(1, total_steps_40 - warmup)))
    return float(minimum + (peak - minimum) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def environment() -> dict[str, Any]:
    import os
    import platform
    import socket

    import torch

    return {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "commit": git_commit(),
        "dirty": git_dirty(),
        "utc": now_utc(),
    }
