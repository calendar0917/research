"""Shared paths, constants and IO for the partial-structural-supervision round.

Round: ``partial_structural_supervision_transfer_v0`` (track structural-sufficiency).

Historical code is imported **read-only**:

* ``pcba_structural_identity_transfer_pilot_v0/code`` (pit_*) for the PCBA
  structure cache, panels, model and evaluator used by part A;
* ``zinc_composition_transfer_v1/code`` (zct_*) for the ZINC radius-1/radius-2
  keys, the historical support sets, the P3-Null model builder and the frozen
  ``fit_batches`` donor-slot schedule;
* ``zinc_arch_discovery_v1/code`` (ad_*) and ``zinc_recipe_trunk_v2/code``
  (ad2_*) for the frozen data cache, collate/evaluate helpers and Recipe B.

Nothing in this round writes into a historical directory.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROUND_ID = "partial-structural-supervision-transfer-v0"
TRACK_ID = "structural-sufficiency"
SEED = 0

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

PCBA_PRIOR = TRACK / "pcba_structural_identity_transfer_pilot_v0"
PCBA_ZST = TRACK / "pcba_zero_target_support_transfer_v1"
ZCT = TRACK / "zinc_composition_transfer_v1"
ZAD = TRACK / "zinc_arch_discovery_v1"

for _p in (
    str(PCBA_PRIOR / "code"),
    str(PCBA_ZST / "code"),
    str(ZCT / "code"),
    str(ZAD / "code"),
    str(TRACK / "zinc_recipe_trunk_v2" / "code"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_common as PC  # noqa: E402
import pit_eval as PE  # noqa: E402,F401
import pit_model as PM  # noqa: E402,F401
import pit_structure as PS  # noqa: E402,F401

ANALYSIS = ROUND / "analysis"
CACHE = ROUND / "cache"
RUNS = ROUND / "runs"
CONFIGS = ROUND / "configs"
TESTS = ROUND / "tests"

# ---------------------------------------------------------------------------
# Part A constants (frozen)
# ---------------------------------------------------------------------------

#: The fixed S2 holdout of the zero-target-support round (S2 bucket 14, block 2).
H_ADDRESSES = (205, 289, 319, 323, 428, 473, 485, 654)
#: Part A evaluation set: Official Valid molecules containing >= 1 H type.
A_MIN_POS = 20
A_MIN_NEG = 20
A_VARIANTS = ("NATIVE", "H_ZERO", "H_PERM")
A_CHECKPOINTS = ("SOURCE", "TARGET", "REAL")

#: Expected asset identities (recorded by the historical rounds).
EXPECTED = {
    "struct_csr_identity_sha256": "b4434bf09407e243a730b9a4b0c9e7d1ce594f377976804d432b2816a8a32e8b",
    "scaler_sha256": "20451a133a7420d8cf71e683e5e0f631948a739ef14da6eb595336775b00c35f",
    "permutation_sha256": "826894a5d5198eece9cdee92b8f1bce69c71abce04010bfd9e783e65f63aaf46",
    "e_source_sha256": "7743bdd30d9be91b3681269f0ce980f029aa40ee65fe5087b6d07f2c35125822",
    "e_init_sha256": "97fe30b3152080218256332164d6b1fef7463c5ad466275f0a7d287c2d08f625",
    "target_tasks": [4, 5, 7, 18, 24, 29, 49, 56, 60, 66, 67, 81, 84, 86, 98, 116],
    "n_valid_with_h": 9163,
    "zct_keys_npz_sha256": "5c5e21721e9c397cd379697bfdcbfd7b0feb128e180ae03ae7bd611408b80d9e",
}

#: H types come in reverse-path pairs with identical molecule-count vectors.
H_REVERSE_PAIRS = ((205, 428), (289, 473), (319, 323), (485, 654))

# ---------------------------------------------------------------------------
# Part B constants (frozen; see PROTOCOL.md)
# ---------------------------------------------------------------------------

B_ROUND = ZCT
N_PAIRS = 451
B0_SIZE = 6647
F_SIZE = 7098
PART_FRAC = 0.25
CONTROL_FRAC = 0.50
MIN_EVALUABLE_KEYS = 30
MIN_Q_TARGET_COVERED = 150
MIN_MEDIAN_RATIO = 1.20
MIN_FRACTION_RATIO_GT1 = 0.60
MAX_MEDIAN_ABS_SMD = 0.10
MAX_ABS_SMD = 0.35
M_SIZE = 1000
Q_TARGET_SIZE = 350
Q_BACKGROUND_SIZE = 650
N_H_MOLECULES = 801
N_TARGET_TASKS_ZINC = 1


def _u32(x: float) -> float:  # pragma: no cover - tiny helper
    return float(x)


# thin re-exports so downstream modules only import pst_common
utcnow = PC.utcnow
log = PC.log
sha256_file = PC.sha256_file
sha256_array = PC.sha256_array
index_hash = PC.index_hash
json_dump = PC.json_dump
json_load = PC.json_load
repo_rel = PC.repo_rel
git_state = PC.git_state
env_state = PC.env_state
boundary = PC.boundary
atomic_save_npz = PC.atomic_save_npz


def load_train_cache(keep_labels: bool = True) -> dict[str, Any]:
    """Load the frozen official-train P3 cache and drop the heavy feature blocks.

    Only graph connectivity, atom/bond types and (optionally) the labels are kept,
    which keeps the resident set ~15 MB instead of the ~1.5 GB of the full cache.
    """
    import torch

    full = torch.load(ZAD / "cache" / "ad_train.pt", map_location="cpu", weights_only=False)
    out: dict[str, Any] = {
        "n_molecules": int(full["n_molecules"]),
        "atom_ptr": full["atom_ptr"],
        "atom_type": full["atom_type"],
        "bond_ptr": full["bond_ptr"],
        "bond_index": full["bond_index"],
        "bond_type": full["bond_type"],
        "meta": full.get("meta"),
    }
    if keep_labels:
        out["labels"] = full["labels"]
    del full
    return out


def round_paths() -> dict[str, Any]:
    return {
        "round": repo_rel(ROUND),
        "analysis": repo_rel(ANALYSIS),
        "cache": repo_rel(CACHE),
        "runs": repo_rel(RUNS),
        "pcba_prior": repo_rel(PCBA_PRIOR),
        "pcba_zst": repo_rel(PCBA_ZST),
        "zct": repo_rel(ZCT),
    }


def array_content_hashes(arrays: Mapping[str, np.ndarray]) -> dict[str, str]:
    """Deterministic per-array hash (container bytes such as zip timestamps excluded)."""
    import hashlib

    out: dict[str, str] = {}
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h = hashlib.sha256()
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
        out[name] = h.hexdigest()
    return out


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)
