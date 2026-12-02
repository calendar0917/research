"""Shared plumbing for ``structural_function_differentiation_v0``.

The round reuses the frozen ZINC architecture-discovery cache, the native
DCC-L model, the DCC seed-0 initial state and the R0 recipe from
``zinc_performance_search_v1``.  This module only holds round paths, frozen
constants, hashing and provenance helpers; it contains no model or data logic.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
EXP = _HERE.parent
SSUF = EXP.parent
REPO = EXP.parents[2]
V1 = SSUF / "zinc_arch_discovery_v1"
V2 = SSUF / "zinc_recipe_trunk_v2"
DCC = SSUF / "zinc_dual_channel_composer_v1"
ZPS = SSUF / "zinc_performance_search_v1"

for _p in (str(_HERE), str(V1 / "code"), str(V2 / "code"), str(DCC / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ad_common as C  # noqa: E402

ROUND_ID = "structural-function-differentiation-v0"
PROTOCOL_ID = "sfd-v0"
SCHEMA_RULESET = "sfd/ruleset/v1"
SCHEMA_PREFIX = "sfd/prefix/v1"
SCHEMA_UNIT = "sfd/unit/v1"

CACHE = V1 / "cache"
ANALYSIS = EXP / "analysis"
RUNS = EXP / "runs"
CONFIGS = EXP / "configs"

#: The exact R0 recipe used by ``zinc_performance_search_v1`` B-R0 and by the
#: historical DCC-L seed-0 run.  Declared once, never modified by a branch.
RECIPE: dict[str, Any] = dict(
    optimizer="adamw",
    lr=1.0e-3,
    min_lr=1.0e-5,
    weight_decay=1.0e-5,
    warmup_steps=500,
    epochs=600,
    dropout=0.0,
    grad_clip=5.0,
    batch_size=128,
    valid_batch_size=256,
    loss="raw-y L1",
)
SEED = 0
PREFIX_EPOCH = 60
BATCH_PLAN_SEED = SEED + 101  # identical to ad_train.train
N_TRAIN = 10000
N_VALID = 1000
STEPS_PER_EPOCH = 79

#: Frozen identity of the historical B-R0 / DCC-L seed-0 run
#: (``zinc_dual_channel_composer_v1/runs/L_s0``).
HISTORY = {
    "run": "tracks/structural-sufficiency/zinc_dual_channel_composer_v1/runs/L_s0",
    "candidate": "DCC_L",
    "parameters": 494193,
    "initial_state_sha256": "f5c34c285c98b4d8a88361cb7dc1043b5abf07799f4f6121b25a59c904166e33",
    "p3_reference_state_sha256": "21963b431329532f7b2411845c06e00eece54d0ddbb64774a63719b791716a30",
    "ssl_sha256": "006fabc11efede091420fc2126ef2ef1c46cb3948ab91648a96843c0352bfa97",
    "train_label_sha256": "f0222d20f99c63e54c182a772824f34a570665e9d774eab5cf3407824435d30e",
    "valid_label_sha256": "72a9cfc31055ee0931ae9d094bcf605bd7853b6618bdbd62e02a87686959e88f",
    "best_valid": 0.07853714964160463,
    "best_epoch": 489,
    "final_valid": 0.07907641661533853,
    "best_train_eval": 0.005509941598307341,
    "final_train_eval": 0.0004938588567310944,
    "wall_seconds": 1242.7535646159668,
    "gpu_hours": 0.34520932350443523,
    "four_seed_best_mean": 0.075990,
}

#: Four historical B-R0 seed bests, for the frozen cross-check.
B_R0_SEED_BESTS = {
    0: 0.07853714964160463,
    1: 0.07383690453314921,
    2: 0.07467677348852158,
    3: 0.07691095769405365,
}

#: Raw ZINC-subset atom vocabulary (``data/ZINC/raw/atom_dict.pickle``,
#: ``word2idx``).  Only categories 0..20 occur in the official subset.
ATOM_LABELS = {
    0: "C", 1: "O", 2: "N", 3: "F", 4: "C H1", 5: "S", 6: "Cl", 7: "O -",
    8: "N H1 +", 9: "Br", 10: "N H3 +", 11: "N H2 +", 12: "N +", 13: "N -",
    14: "S -", 15: "I", 16: "P", 17: "O H1 +", 18: "N H1 -", 19: "O +",
    20: "S +", 21: "P H1", 22: "P H2", 23: "C H2 -", 24: "P +", 25: "S H1 +",
    26: "C H1 -", 27: "P H1 +",
}
BOND_LABELS = {1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE"}


def log(msg: str) -> None:
    C.log(msg)


def utcnow() -> str:
    return C.utcnow()


def git_commit() -> str:
    return C.git_commit()


def git_dirty() -> bool:
    return C.git_dirty()


def sha256_file(path: Path | str) -> str:
    return C.sha256_file(path)


def sha256_array(a: np.ndarray) -> str:
    return C.sha256_array(a)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_default(obj: Any):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def write_json(path: Path | str, payload: Any) -> None:
    C.write_json(path, payload)


def read_json(path: Path | str) -> Any:
    return C.read_json(path)


def atomic_save(obj: Any, path: Path | str) -> None:
    C.atomic_torch_save(obj, path)


def cpu_state(model) -> dict:
    return C.cpu_state(model)


def load_state(model, state, device) -> None:
    C.load_state(model, state, device)


def parameter_count(model) -> int:
    return C.parameter_count(model)


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return C.mae(pred, y)


def cosine_with_warmup_lr(step: int, total: int, warmup: int, base: float, mn: float) -> float:
    return C.cosine_with_warmup_lr(step, total, warmup, base, mn)


def environment() -> dict:
    env = C.environment()
    env["round_id"] = ROUND_ID
    env["protocol_id"] = PROTOCOL_ID
    env["git_commit"] = git_commit()
    env["git_dirty_tracked"] = git_dirty()
    env["platform"] = platform.platform()
    return env


def git_state() -> dict:
    return {
        "commit": git_commit(),
        "dirty_tracked": git_dirty(),
        "branch": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip(),
    }


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def check_no_test_access(description: str) -> dict:
    """Declare (and make auditable) that official test is never loaded."""
    return {
        "description": description,
        "official_test_cache": rel(CACHE / "ad_test.pt"),
        "official_test_loaded": False,
        "policy": "train/valid caches only; ad_test.pt is never opened by this round",
    }


def write_curve_csv(path: Path | str, curve) -> None:
    C.write_curve_csv(path, curve)
