"""Shared plumbing for SCS v0 (structural contrast supervision).

This round *reuses the frozen LCRC-A implementation verbatim* by importing
``tracks/structural-sufficiency/zinc_local_relation_composition_v1/code``
(``lc_models`` / ``lc_data`` / ``lc_train`` recipe constants).  Nothing in those
modules is copied, subclassed or edited: the import path is the frozen code.

Only paths, provenance helpers and the SCS-specific knobs live here.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROUND_ID = "structural-contrast-supervision-v0"

CODE_DIR = Path(__file__).resolve().parent
EXP_DIR = CODE_DIR.parent
REPO = EXP_DIR.parents[2]
GRAM = EXP_DIR / "gram"
CONFIGS = EXP_DIR / "configs"
ANALYSIS = EXP_DIR / "analysis"
RUNS = EXP_DIR / "runs"

# Frozen LCRC-A implementation (imported read-only, never edited in this round).
LCRC_DIR = REPO / "tracks/structural-sufficiency/zinc_local_relation_composition_v1"
LCRC_CODE = LCRC_DIR / "code"
ZCT_CODE = REPO / "tracks/structural-sufficiency/zinc_composition_transfer_v1/code"
for _p in (str(LCRC_CODE), str(ZCT_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lc_common as LC  # noqa: E402  (frozen LCRC plumbing)
import lc_data as LD  # noqa: E402  (frozen LCRC input cache)
import lc_models as LM  # noqa: E402  (frozen LCRC-A implementation)

#: The only arms of this round.  Both are LCRC-A; only the learning rule differs.
ARMS = ("BASE", "SCS")
SEED = 0
MODEL_ARM = "A"

#: Frozen LCRC-A recipe (Recipe B) -- read from the frozen module, not re-typed.
RECIPE = dict(
    optimizer="adamw",
    lr=1.0e-3,
    min_lr=1.0e-5,
    weight_decay=1.0e-5,
    warmup_steps=500,
    epochs=600,
    batch_size=128,
    valid_batch_size=256,
    dropout=0.0,
    grad_clip=5.0,
    loss="l1",
)

#: SCS rule constants frozen before the GPU phase.
SCS = {
    "mix": 0.5,             # w = mix * uc + (1 - mix) * p   (fixed, no tuning)
    "scale_floor": 1.0e-8,  # scale <= floor  ->  fall back to plain L1
    "norm_floor": 1.0e-8,   # ||uc|| or ||w|| <= floor -> v = u
    "dtype": "float64",     # linear-algebra dtype for centering / solve / mix
}

_GRAM_ARTIFACT = GRAM / "sc_x_train.npz"
_GRAM_META = GRAM / "gram_meta.json"

# Historical performance coordinates (read-only; not retrained here).
HISTORICAL = {
    "lcrc_A_seed0_valid_mae": 0.076582,
    "dccl_4seed_mean_valid_mae": 0.075990,
}

#: Pre-registered decision thresholds.
GATES = {
    "promising_best_valid": 0.073,
    "promising_delta_best": -0.005,
    "strong_best_valid": 0.070,
}


def track_rel(path: Path | str) -> str:
    return LC.track_rel(path)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path | str, obj) -> None:
    LC.write_json(path, obj)


def read_json(path: Path | str):
    return LC.read_json(path)


def now() -> str:
    return LC.now()


def log(msg: str) -> None:
    LC.log(msg)


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: Path | str) -> str:
    return LC.C.sha256_file(path)


def sha256_array(array) -> str:
    return LC.C.sha256_array(array)


def cached_lc(split: str) -> dict:
    """Load the frozen LCRC input cache for ``split`` (train/valid only)."""
    if split not in ("train", "valid"):
        raise ValueError("this round only touches train/valid")
    return LD.load_cache(split)


def frozen_cache_provenance(split: str, cache: dict) -> dict:
    import numpy as np

    path = LD.cache_path(split)
    return {
        "path": track_rel(path),
        "file_sha256": sha256_file(path),
        "content_sha256": LD.content_fingerprint(cache),
        "n_molecules": int(cache["n_molecules"]),
        "atom_type_sha256": sha256_array(np.asarray(cache["atom_type"])),
        "bond_type_sha256": sha256_array(np.asarray(cache["bond_type"])),
        "bond_index_sha256": sha256_array(np.asarray(cache["bond_index"])),
        "feature_version": cache["meta"]["feature_version"],
    }


def gram_paths() -> dict:
    return {"x": str(_GRAM_ARTIFACT), "meta": str(_GRAM_META)}


def env_summary() -> dict:
    return LC.env_summary()


def git_commit() -> str:
    return LC.C.git_commit()


__all__ = [
    "ROUND_ID", "CODE_DIR", "EXP_DIR", "REPO", "GRAM", "CONFIGS", "ANALYSIS",
    "RUNS", "LCRC_DIR", "LCRC_CODE", "ZCT_CODE", "ARMS", "SEED", "MODEL_ARM",
    "RECIPE", "SCS", "HISTORICAL", "GATES", "track_rel", "sha256_bytes",
    "write_json", "read_json", "now", "log", "ensure_dir", "sha256_file",
    "sha256_array", "cached_lc", "frozen_cache_provenance", "gram_paths",
    "env_summary", "git_commit",
]
