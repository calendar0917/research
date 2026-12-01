"""Shared utilities for ``structural_operator_assembly_network_v0``.

This round is a new architecture exploration, not an improvement of a stored
model.  Nothing here loads a historical checkpoint, a historical SSL encoder or
a historical prediction path.  The only reused objects are the raw PyG ZINC
split and generic engineering helpers (I/O, seeding, LR schedule, metrics).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
EXP = _HERE.parent
TRACK = EXP.parent
REPO = EXP.parents[2]

CONFIG_PATH = EXP / "configs" / "soan_v0.json"
CACHE = EXP / "cache"
RUNS = EXP / "runs"
ANALYSIS = EXP / "analysis"
ZINC_ROOT = REPO / "data" / "ZINC"
PROTOCOL = "soan-v0"
PROTOCOL_VERSION = "soan-v0.1-2026-12-02"


def log(msg: Any) -> None:
    print(msg, flush=True)


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def read_json(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path | str, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, default=_json_default)
        fh.write("\n")
    os.replace(tmp, path)


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serializable: {type(obj)!r}")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    return sha256_bytes(a.tobytes())


def atomic_torch_save(obj: Any, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    cfg = read_json(path)
    cfg["_config_path"] = str(Path(path))
    cfg["_config_sha256"] = sha256_file(Path(path))
    return cfg


def set_seed(seed: int) -> None:
    """The formal model seed is set before model construction (seed 0)."""
    import random

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_fp32() -> dict:
    """Keep FP32 numerics deterministic enough for the 1e-5 invariance checks."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    return {
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def get_device(spec: str = "auto"):
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {spec} but CUDA is unavailable")
    return dev


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {target.shape}")
    return float(np.mean(np.abs(pred - target)))


def cosine_with_warmup_lr(
    step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float
) -> float:
    """Per-step linear warm-up then cosine decay (step is 1-based)."""
    step = int(step)
    if warmup_steps > 0 and step <= warmup_steps:
        return float(base_lr) * float(step) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return float(base_lr)
    frac = float(step - warmup_steps) / float(total_steps - warmup_steps)
    frac = min(max(frac, 0.0), 1.0)
    return float(min_lr) + 0.5 * (float(base_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * frac))


def environment() -> dict:
    import platform

    import torch_geometric

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cwd": str(Path.cwd()),
    }
    if torch.cuda.is_available():
        info["gpu"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["gpu_total_memory_mib"] = [
            int(torch.cuda.get_device_properties(i).total_memory / (1 << 20))
            for i in range(torch.cuda.device_count())
        ]
    info["git_commit"] = git_commit()
    info["git_status_short"] = git_status_short()
    info["fp32"] = configure_fp32()
    return info


def git_commit() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def git_status_short() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def refuse_test(split: str) -> None:
    if split == "test":
        raise RuntimeError(
            "Official Test access is forbidden for this round (terminal test policy)."
        )
    if split not in ("train", "valid"):
        raise ValueError(f"unknown split {split!r}")
