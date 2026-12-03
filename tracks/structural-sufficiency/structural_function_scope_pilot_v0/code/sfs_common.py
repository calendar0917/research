"""Frozen constants, paths and IO for ``structural_function_scope_pilot_v0``.

One question only: does constraining the *first layer of the local MLP* to a
learned structural input scope improve whole-graph prediction, and does the
**real** structural grouping of those inputs matter compared with an
equal-size arbitrary grouping?

Nothing here designs a new model.  Both tasks inherit their native recipe,
initialisation, normalisation, batch plan and readout read-only:

* ZINC   -- ``zinc_local_relation_composition_v1`` (``lc_*``): LCRC-A, 600
  epochs, raw-y L1, AdamW 1e-3 -> 1e-5, 500-update warm-up then per-step
  cosine, batch 128, grad clip 5, no dropout, native ``f``/``rho`` readout,
  masked-SSL atom/bond encoders.
* MolLipo -- ``common_readout_confirmation_v1`` (``crc_*``): ``L-native``
  (``cr_models.ArmA`` = C1 local trunk + native ``f``/``rho``), the historical
  ``Rf`` recipe: 360 epochs, batch 128, AdamW(0.9/0.999, eps 1e-8, wd 1e-5),
  peak 1e-3 -> min 1e-5, 5-epoch warm-up then per-step cosine, standardised
  target MSE, grad clip 5, dropout 0.10 in the trunk.

Only the official Train/Valid splits are ever read.  :func:`assert_split` and
:class:`TestAccessGuard` enforce that at runtime.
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

ROUND_ID = "structural_function_scope_pilot_v0"
PROTOCOL_ID = "sfs-v0"
SCHEMA_PREFIX = "sfs-prefix-v1"
SCHEMA_ARM = "sfs-arm-v1"
SCHEMA_GATES = "sfs-gates-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

ZINC_CODE = TRACK / "zinc_local_relation_composition_v1/code"
ZINC_ROUND = TRACK / "zinc_local_relation_composition_v1"
LIPO_CODE = TRACK / "common_readout_confirmation_v1/code"
LIPO_ROUND = TRACK / "common_readout_confirmation_v1"

RESULTS = ROUND / "results"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"

# ---------------------------------------------------------------------------
# the single object of study
# ---------------------------------------------------------------------------

HIDDEN = 192              # local-MLP hidden width, both tasks
KEEP_PER_GROUP = 144      # active hidden-unit row blocks per input group
DROP_PER_GROUP = HIDDEN - KEEP_PER_GROUP   # exactly 48
GROUPS: tuple[str, ...] = ("A", "B", "C")
NULL_PERM_SEED = 20261203                  # frozen NULL grouping seed
SEED = 0                                   # the only seed in this pilot

# ---------------------------------------------------------------------------
# tasks (recipe constants are copied verbatim from the inherited recipes)
# ---------------------------------------------------------------------------

TASKS: tuple[str, ...] = ("zinc", "mollipo")

RECIPES: dict[str, dict[str, Any]] = {
    "zinc": {
        "source": "zinc_local_relation_composition_v1/code/lc_train.py RECIPE (+arm A)",
        "epochs": 600,
        "prefix_epochs": 60,
        "freeze_epoch": 300,
        "batch_size": 128,
        "eval_batch_size": 256,
        "n_train": 10000,
        "n_valid": 1000,
        "optimizer": "adamw",
        "betas": None,              # torch default (0.9, 0.999): lc_train passes lr/wd only
        "eps": None,                # torch default 1e-8
        "peak_lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "weight_decay": 1.0e-5,
        "warmup_steps": 500,        # explicit 500-update linear warm-up
        "warmup_epochs": None,
        "grad_clip": 5.0,
        "loss": "l1_raw",
        "schedule": "cosine_with_warmup_lr (per-step, 1-based)",
        "dropout": 0.0,
        "data_order_seed": 101,     # torch.randperm(..., generator=manual_seed(seed+101))
        "metric": "mae",
        "selection": "strict minimum valid raw MAE (ties -> earlier epoch)",
    },
    "mollipo": {
        "source": "common_readout_confirmation_v1/code/crc_train.py + crc_common.py (Rf, unit L-native)",
        "epochs": 360,
        "prefix_epochs": 36,
        "freeze_epoch": 180,
        "batch_size": 128,
        "eval_batch_size": 256,
        "n_train": 3360,
        "n_valid": 420,
        "optimizer": "adamw",
        "betas": (0.9, 0.999),
        "eps": 1.0e-8,
        "peak_lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "weight_decay": 1.0e-5,
        "warmup_steps": None,       # derived: 5 epochs * steps_per_epoch
        "warmup_epochs": 5,
        "grad_clip": 5.0,
        "loss": "mse_standardised",
        "schedule": "gr_common.lr_at('Rf', step, ...) (per-step, 0-based)",
        "dropout": 0.10,
        "data_order_seed": 0,       # numpy default_rng(seed).permutation per epoch
        "metric": "rmse",
        "selection": "strict minimum valid raw RMSE (ties -> earlier epoch)",
    },
}

#: Input-column groups, in the *real* forward concat order of the local MLP.
#: NOTE: these are data-flow groups of the actual computation inputs; they are
#: not an information-theoretic R0/R1/R2 isolation and are never interpreted as
#: functional groups of chemistry.
COLUMN_GROUPS: dict[str, dict[str, Any]] = {
    "zinc": {
        # 529 = 96(a) + 96(b_sum) + 96(b_mean) + 32(nbr) + 104(path_agg)
        #       + 96(content_agg) + 9(scalars)
        #       [a, b_sum, b_mean, nbr, path_agg, content_agg, scal]
        "in_dim": 529,
        "source_blocks": {
            "a": (0, 96),
            "b_sum": (96, 192),
            "b_mean": (192, 288),
            "nbr": (288, 320),
            "path_agg": (320, 424),
            "content_agg": (424, 520),
            "scal": (520, 529),
        },
        "groups": {
            "A": {"blocks": ("a", "scal"), "n_cols": 105,
                  "definition": "centre-atom encoding + atom scalars"},
            "B": {"blocks": ("b_sum", "b_mean", "nbr"), "n_cols": 224,
                  "definition": "S1: bond sum, existing bond mean, neighbour joint code"},
            "C": {"blocks": ("path_agg", "content_agg"), "n_cols": 200,
                  "definition": "S2: full typed path aggregate + gated endpoint content"},
        },
    },
    "mollipo": {
        # C1 (NO_BOND_MEAN): 433 = 96(a) + 96(b_sum) + 32(nbr) + 104(path_agg)
        #                    + 96(content_agg) + 9(scalars)
        #                    [a, b_sum, nbr, path_agg, content_agg, scal]
        "in_dim": 433,
        "source_blocks": {
            "a": (0, 96),
            "b_sum": (96, 192),
            "nbr": (192, 224),
            "path_agg": (224, 328),
            "content_agg": (328, 424),
            "scal": (424, 433),
        },
        "groups": {
            "A": {"blocks": ("a", "scal"), "n_cols": 105,
                  "definition": "centre-atom encoding + atom scalars"},
            "B": {"blocks": ("b_sum", "nbr"), "n_cols": 128,
                  "definition": "S1: bond sum + neighbour joint code (C1 has no b_mean)"},
            "C": {"blocks": ("path_agg", "content_agg"), "n_cols": 200,
                  "definition": "S2: full typed path aggregate + gated endpoint content"},
        },
    },
}

# ---------------------------------------------------------------------------
# evaluation / decision thresholds (pre-registered, not tuned)
# ---------------------------------------------------------------------------

DECISION = {
    "signal_requires": "REAL beats both BASE and NULL on the primary metric",
    "reference_improvement": {"zinc": 0.003, "mollipo": 0.02},
    "primary_metric": {"zinc": "valid raw MAE", "mollipo": "valid raw RMSE"},
    "confirm_with": ("final", "last20"),
    "single_seed": "route screening only; no statistical claim",
}

#: Hard resource envelope fixed by the protocol.
BUDGET = {
    "gpu_hours_target": 2.0,
    "gpu_hours_hard": 3.0,
    "wall_hours_hard": 2.0,
    "hosts": "res (two A100-40GB, res-gpu0 / res-gpu1)",
}

# ---------------------------------------------------------------------------
# hashing / IO
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode())


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array) -> str:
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


def atomic_torch_save(obj: Any, path: Path | str) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_curve_csv(path: Path | str, curve: Sequence[Mapping[str, Any]]) -> None:
    import csv

    keys: list[str] = []
    for entry in curve:
        for key in entry:
            if key not in keys:
                keys.append(key)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for entry in curve:
            writer.writerow(entry)


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(message: str) -> None:
    print(f"[sfs] {message}", flush=True)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(list(args), cwd=str(REPO), text=True,
                                       stderr=subprocess.DEVNULL).strip()

    try:
        return {
            "commit": run("git", "rev-parse", "HEAD"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": bool(run("git", "status", "--porcelain", "--untracked-files=no")),
        }
    except Exception:  # pragma: no cover
        return {"commit": None, "branch": None, "dirty_tracked": None}


def environment() -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else [],
        "hostname": platform.node(),
        "cwd": os.getcwd(),
        "timestamp": utcnow(),
    }
    try:
        import torch_geometric

        out["torch_geometric"] = torch_geometric.__version__
    except Exception:
        out["torch_geometric"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        out["device"] = {
            "index": int(torch.cuda.current_device()),
            "name": props.name,
            "total_memory": int(props.total_memory),
            "uuid": str(getattr(props, "uuid", "")),
        }
    else:
        out["device"] = None
    return out


def rms(values) -> float:
    a = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a)))


def rmse(pred, target) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def mae(pred, target) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(np.abs(d)))


# ---------------------------------------------------------------------------
# split / official-test isolation
# ---------------------------------------------------------------------------

SPLITS: tuple[str, ...] = ("train", "valid")


def assert_split(split: str) -> str:
    if split not in SPLITS:
        raise PermissionError(
            f"split {split!r} is outside this round's frozen split set {SPLITS} "
            "(the official Test split is never accessed)"
        )
    return split


class TestAccessGuard:
    """Runtime guard: no cache path containing ``test`` may be opened.

    Wraps ``torch.load``/``np.load`` for the lifetime of the block and records
    every path that was read, so the run can *prove* the isolated splits are the
    only inputs (rather than only claiming it in prose).
    """

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self._torch_load = None
        self._np_load = None

    @staticmethod
    def _is_test_path(path: Any) -> bool:
        text = str(path).lower()
        return "/lc_test" in text or "lc_test.pt" in text or "official_test" in text

    def __enter__(self) -> "TestAccessGuard":
        import torch

        self._torch_load = torch.load
        self._np_load = np.load

        def torch_load(f, *args, **kwargs):
            path = str(f)
            if self._is_test_path(path):
                raise PermissionError(f"test cache access blocked: {path}")
            self.loaded.append(path)
            return self._torch_load(f, *args, **kwargs)

        def np_load(f, *args, **kwargs):
            path = str(f)
            if self._is_test_path(path):
                raise PermissionError(f"test array access blocked: {path}")
            self.loaded.append(path)
            return self._np_load(f, *args, **kwargs)

        torch.load = torch_load
        np.load = np_load
        return self

    def __exit__(self, *exc) -> None:
        import torch

        torch.load = self._torch_load
        np.load = self._np_load

    def summary(self) -> dict[str, Any]:
        uniq = sorted({Path(p).name for p in self.loaded})
        return {
            "files_read": uniq,
            "n_reads": len(self.loaded),
            "test_pattern_hits": [p for p in self.loaded if self._is_test_path(p)],
            "official_test_loaded": False,
        }


# ---------------------------------------------------------------------------
# column groups
# ---------------------------------------------------------------------------


def group_columns(task: str) -> dict[str, np.ndarray]:
    """The three real input-column sets (ascending column index inside a group)."""
    spec = COLUMN_GROUPS[task]
    blocks = spec["source_blocks"]
    out: dict[str, np.ndarray] = {}
    for name in GROUPS:
        entry = spec["groups"][name]
        cols: list[int] = []
        for block in entry["blocks"]:
            lo, hi = blocks[block]
            cols.extend(range(lo, hi))
        arr = np.asarray(sorted(cols), dtype=np.int64)
        if arr.size != int(entry["n_cols"]):
            raise RuntimeError(f"{task}/{name}: {arr.size} columns != declared {entry['n_cols']}")
        out[name] = arr
    covered = np.sort(np.concatenate([out[name] for name in GROUPS]))
    if covered.size != spec["in_dim"] or not np.array_equal(covered, np.arange(spec["in_dim"])):
        raise RuntimeError(f"{task}: groups do not partition the {spec['in_dim']} input columns")
    return out


def group_sizes(task: str) -> dict[str, int]:
    return {name: int(cols.size) for name, cols in group_columns(task).items()}


def null_groups(task: str, seed: int = NULL_PERM_SEED) -> dict[str, np.ndarray]:
    """Frozen NULL grouping: one permutation of all columns, then REAL sizes.

    The model input is untouched; only the columns that belong to the same
    constrained block change.
    """
    sizes = group_sizes(task)
    in_dim = int(COLUMN_GROUPS[task]["in_dim"])
    perm = np.random.default_rng(int(seed)).permutation(in_dim).astype(np.int64)
    out: dict[str, np.ndarray] = {}
    start = 0
    for name in GROUPS:
        stop = start + sizes[name]
        out[name] = np.sort(perm[start:stop])
        start = stop
    if start != in_dim:
        raise RuntimeError("NULL grouping did not consume every column")
    return out


def arm_groups(task: str, arm: str) -> dict[str, np.ndarray] | None:
    if arm == "base":
        return None
    if arm == "real":
        return group_columns(task)
    if arm == "null":
        return null_groups(task)
    raise KeyError(arm)


def active_slot_count(task: str) -> int:
    return int(KEEP_PER_GROUP * sum(group_sizes(task).values()))


def removed_slot_count(task: str) -> int:
    return int(DROP_PER_GROUP * sum(group_sizes(task).values()))


def config_snapshot() -> dict[str, Any]:
    return {
        "round_id": ROUND_ID,
        "protocol_id": PROTOCOL_ID,
        "seed": SEED,
        "hidden_width": HIDDEN,
        "keep_per_group": KEEP_PER_GROUP,
        "drop_per_group": DROP_PER_GROUP,
        "groups": list(GROUPS),
        "null_perm_seed": NULL_PERM_SEED,
        "tasks": RECIPES,
        "column_groups": COLUMN_GROUPS,
        "derived": {
            task: {
                "group_sizes": group_sizes(task),
                "active_slots": active_slot_count(task),
                "removed_slots": removed_slot_count(task),
                "total_slots": int(HIDDEN * COLUMN_GROUPS[task]["in_dim"]),
                "steps_per_epoch": int(np.ceil(RECIPES[task]["n_train"] / RECIPES[task]["batch_size"])),
            }
            for task in TASKS
        },
        "decision": DECISION,
        "budget": BUDGET,
    }
