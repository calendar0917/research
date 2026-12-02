"""Shared plumbing for ``structural_knowledge_formation_8h_v0``.

Only paths, frozen constants, hashing/IO helpers and the read-only reuse of the
historical LCRC-v1 / L-COMMON code live here.  No model or data logic.

Read-only reuse (never modified in this round):

* ``zinc_local_relation_composition_v1/code``  -- native LCRC-A model, cache,
  collate and the frozen 600-epoch recipe;
* ``common_readout_confirmation_v1/code``      -- LCRC-C1 encoder + CommonReader
  (L-COMMON), used only for the MolLipo cross-task stage.

Official Test is never constructed: :data:`SPLITS` is ``("train", "valid")``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROUND_ID = "structural_knowledge_formation_8h_v0"
PROTOCOL_ID = "skf-v0"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

ZINC = TRACK / "zinc_local_relation_composition_v1"
ZINC_CODE = ZINC / "code"
LIPO = TRACK / "common_readout_confirmation_v1"
LIPO_CODE = LIPO / "code"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
RESULTS = ROUND / "results"
DATA = ROUND / "data"

SPLITS: tuple[str, ...] = ("train", "valid")

# ---------------------------------------------------------------------------
# frozen round constants
# ---------------------------------------------------------------------------

SEED = 0
N_FUNCTION_BLOCKS = 8
BLOCK_WIDTH = 24
N_STRUCTURE_GROUPS = 8
GAIN_SCALE = 0.5

SUPPORT_SIZE = 256
QUERY_SIZE = 128
SUPPORT_RNG_OFFSET = 20261203
NULL_RNG_BASE = 20261203
NULL_CANDIDATES = 64
NULL_SHARE_TOL = 0.03
NULL_REASSIGN_MIN = 0.20

INNER_ALPHAS = (0.25, 0.20, 0.15, 0.10)
INNER_BETAS = (1.0, 0.5, 0.25, 0.0)
INNER_STEPS = 4
LONG_SOLVE_EXTRA_ALPHAS = tuple(0.05 for _ in range(12))
SMOOTH_RHO = 0.05
INNER_GRAD_FLOOR = 1e-4
INNER_LAMBDA_SCALE = 0.01 * SUPPORT_SIZE

ZINC_EPOCHS = 600
ZINC_BATCH = 128
ZINC_VALID_BATCH = 256
ZINC_STEPS_PER_EPOCH = 79
ZINC_TOTAL_UPDATES = ZINC_STEPS_PER_EPOCH * ZINC_EPOCHS
ZINC_LR = 1.0e-3
ZINC_MIN_LR = 1.0e-5
ZINC_WARMUP = 500
ZINC_WD = 1.0e-5
ZINC_CLIP = 5.0
EVAL_EVERY = 10

MOMENT_MATCH_SHARE_TOL = 0.03

# deployment / diagnostics
DS_SUBSET_FRACTIONS = {"QUARTER": 0.25, "HALF": 0.50}


def _add_paths() -> None:
    for path in (str(ZINC_CODE), str(LIPO_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)


_add_paths()

import lc_common as LC  # noqa: E402
import lc_data as LD  # noqa: E402
import lc_models as LM  # noqa: E402

C = LC.C  # ad_common (checkpoint IO, hashing, cosine schedule, env)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def write_json(path: Path | str, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def read_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json_or_none(path: Path | str):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    return C.sha256_file(path)


def track_rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def utcnow() -> str:
    return C.utcnow()


def log(msg: str) -> None:
    C.log(msg)


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def atomic_save(obj, path: Path | str) -> None:
    C.atomic_torch_save(obj, path)


def array_hash(values) -> str:
    import numpy as np

    arr = np.ascontiguousarray(np.asarray(values))
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode())
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def state_hash(model) -> str:
    return C.state_hash(model)


def lr_at(step: int) -> float:
    """Full 600-epoch cosine schedule; short runs are true prefixes."""
    return C.cosine_with_warmup_lr(
        step, ZINC_TOTAL_UPDATES, ZINC_WARMUP, ZINC_LR, ZINC_MIN_LR
    )


def env_summary() -> dict:
    out = dict(C.environment())
    out["protocol_id"] = PROTOCOL_ID
    out["round_id"] = ROUND_ID
    out["splits"] = list(SPLITS)
    return out


__all__ = [
    "ROUND_ID", "PROTOCOL_ID", "CODE_DIR", "ROUND", "TRACK", "REPO", "ZINC",
    "ZINC_CODE", "LIPO", "LIPO_CODE", "ANALYSIS", "CONFIGS", "RUNS", "RESULTS",
    "DATA", "SPLITS", "SEED", "N_FUNCTION_BLOCKS", "BLOCK_WIDTH",
    "N_STRUCTURE_GROUPS", "GAIN_SCALE", "SUPPORT_SIZE", "QUERY_SIZE",
    "SUPPORT_RNG_OFFSET", "NULL_RNG_BASE", "NULL_CANDIDATES",
    "NULL_SHARE_TOL", "NULL_REASSIGN_MIN", "INNER_ALPHAS", "INNER_BETAS",
    "INNER_STEPS", "LONG_SOLVE_EXTRA_ALPHAS", "SMOOTH_RHO", "INNER_GRAD_FLOOR",
    "INNER_LAMBDA_SCALE", "ZINC_EPOCHS", "ZINC_BATCH", "ZINC_VALID_BATCH",
    "ZINC_STEPS_PER_EPOCH", "ZINC_TOTAL_UPDATES", "ZINC_LR", "ZINC_MIN_LR",
    "ZINC_WARMUP", "ZINC_WD", "ZINC_CLIP", "EVAL_EVERY",
    "MOMENT_MATCH_SHARE_TOL", "DS_SUBSET_FRACTIONS", "LC", "LD", "LM", "C",
    "write_json", "read_json", "read_json_or_none", "sha256_bytes",
    "sha256_file", "track_rel", "utcnow", "log", "ensure_dir", "atomic_save",
    "array_hash", "state_hash", "lr_at", "env_summary",
]
