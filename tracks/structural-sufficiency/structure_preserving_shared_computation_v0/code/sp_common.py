"""Shared constants / IO for ``structure_preserving_shared_computation_v0``.

Read-only reuse of the frozen assets of the immediately preceding round
(``shared_structural_computation_generalization_v0`` / sscg-v0): the isolated
MolLipo Train/Valid cache, the two frozen D0/D1 splits, the per-split ALL
dictionary, sparse role counts and the six-block role descriptor matrix.

New in this round: alternative fixed 128-dimensional shared bases (per-size,
occupancy-driven, random) plus the untruncated descriptor matrix, and the
``U``-space local-response arms.  Official Test is never constructed, read or
evaluated.  Only Train/Fit labels are used for training and selection.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "structure_preserving_shared_computation_v0"
PROTOCOL_ID = "spsc-v0"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]
STRUCT = REPO / "tracks" / "structural-sufficiency"

SSCG_CODE = STRUCT / "shared_structural_computation_generalization_v0" / "code"
SRSR_CODE = STRUCT / "structural_role_sharing_route_8h_v0" / "code"
for _p in (SSCG_CODE, SRSR_CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scg_common as SC  # noqa: E402  (frozen identity/IO of the previous round)

DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
FIGURES = ROUND / "figures"
TESTS = ROUND / "tests"

#: previous-round assets (read only)
PREV = SC.DATA
SSCG_ANALYSIS = SC.ANALYSIS

SPLITS = ("D0", "D1")
DICT_SIZES = SC.DICT_SIZES

# architecture / recipe (inherited unchanged; only the local map changes)
Q_DIM = SC.Q_DIM
K_RESPONSE = SC.K_RESPONSE
HIDDEN = SC.HIDDEN
EPOCHS = SC.EPOCHS
BATCH_SIZE = SC.BATCH_SIZE
EVAL_BATCH_SIZE = SC.EVAL_BATCH_SIZE
PEAK_LR = SC.PEAK_LR
MIN_LR = SC.MIN_LR
WEIGHT_DECAY = SC.WEIGHT_DECAY
WARMUP_EPOCHS = SC.WARMUP_EPOCHS
GRAD_CLIP = SC.GRAD_CLIP
ADAM_BETAS = SC.ADAM_BETAS
ADAM_EPS = SC.ADAM_EPS
PRED_HIDDEN = SC.PRED_HIDDEN
PRED_DROPOUT = SC.PRED_DROPOUT
MIN_EPOCHS = SC.MIN_EPOCHS
PATIENCE = SC.PATIENCE
SEED = SC.SEED
BOOTSTRAP_SEED = SC.BOOTSTRAP_SEED
BOOTSTRAP_RESAMPLES = SC.BOOTSTRAP_RESAMPLES
PERM_SEED = SC.PERM_SEED
LOCAL_DROPOUT_LOG = SC.LOCAL_DROPOUT_LOG

TRANSFORMS = ("LOG", "RAW")

REPRESENTATIONS = ("GLOBAL-128", "SIZE-128", "OCC-128", "RANDOM-128", "FULL-DESC")
SHARED_REPRS = ("GLOBAL-128", "SIZE-128", "OCC-128", "RANDOM-128")

ARMS = ("SHARED-NL", "SHARED-LIN", "DIRECT-LIN", "DIRECT-RIDGE", "SHARED+DIRECT")

#: ridge coefficient of the three regularised local responses (fixed, not tuned)
RIDGE_LAMBDA = 0.01

utcnow = SC.utcnow
log = SC.log
sha256_file = SC.sha256_file
sha256_array = SC.sha256_array
sha256_json = SC.sha256_json
write_json = SC.write_json
read_json = SC.read_json
write_csv = SC.write_csv
atomic_write_npz = SC.atomic_write_npz
git_state = SC.git_state
environment = SC.environment
load_split = SC.load_split
isolated_keys = SC.isolated_keys
load_isolated = SC.load_isolated
teacher_load = SC.teacher_load

_X_CACHE: dict[str, dict[str, np.ndarray]] = {}
_D_CACHE: dict[str, dict[str, np.ndarray]] = {}
_B_CACHE: dict[str, np.ndarray] = {}


def load_x(split: str) -> dict[str, np.ndarray]:
    if split not in _X_CACHE:
        with np.load(PREV / split / "x.npz", allow_pickle=False) as handle:
            _X_CACHE[split] = {k: np.asarray(handle[k]) for k in handle.files}
    return _X_CACHE[split]


def load_desc(split: str) -> dict[str, np.ndarray]:
    if split not in _D_CACHE:
        with np.load(PREV / split / "desc.npz", allow_pickle=False) as handle:
            _D_CACHE[split] = {k: np.asarray(handle[k]) for k in handle.files}
    return _D_CACHE[split]


def role_k(split: str) -> np.ndarray:
    return load_x(split)["role_k"].astype(np.int64)


def fit_df(split: str) -> np.ndarray:
    return load_x(split)["role_df_fit"].astype(np.int64)


def full_desc(split: str) -> np.ndarray:
    """The untruncated six-block descriptor matrix ``F`` (P x 1051-1142)."""
    import rs_struct as S

    d = load_desc(split)
    return np.concatenate([d[f"raw_{key}"] for key in S.BLOCK_ORDER], axis=1)


def basis(split: str, repr_name: str) -> np.ndarray:
    """Role-space factor ``D`` (P x dim) of a named representation."""
    if repr_name == "GLOBAL-128":
        return load_desc(split)["basis"].astype(np.float32)
    if repr_name == "FULL-DESC":
        return full_desc(split).astype(np.float32)
    key = f"{split}:{repr_name}"
    if key not in _B_CACHE:
        path = DATA / split / "bases.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"alternative basis cache missing: {path} (run sp_basis.py --split {split})")
        with np.load(path, allow_pickle=False) as handle:
            if repr_name not in handle.files:
                raise KeyError(f"{repr_name} not in {path}")
            _B_CACHE[key] = np.asarray(handle[repr_name], np.float32)
    return _B_CACHE[key]


def basis_dim(split: str, repr_name: str) -> int:
    return int(basis(split, repr_name).shape[1])


def tail_roles(split: str) -> np.ndarray:
    return load_x(split)["tail_role_ids"].astype(np.int64)


def core_roles(split: str) -> np.ndarray:
    return load_x(split)["core_role_ids"].astype(np.int64)


def tail_perm(split: str) -> np.ndarray:
    return load_desc(split)["tail_perm"].astype(np.int64)


def basis_variant(split: str, repr_name: str, variant: str) -> np.ndarray:
    """``real`` or ``tail_null`` basis rows (CORE rows untouched)."""
    if variant == "real":
        return basis(split, repr_name)
    if variant != "tail_null":
        raise KeyError(variant)
    base = np.array(basis(split, repr_name), dtype=np.float32, copy=True)
    tail = tail_roles(split)
    perm = tail_perm(split)
    base[tail] = base[perm[tail]]
    return base


def sparse_counts(split: str, transform: str):
    """(n_atoms x P) ALL role counts with the named input transform."""
    import scipy.sparse as sp

    x = load_x(split)
    k = x["role_k"].astype(np.int64)
    n_atoms = int(x["graph_atom_ptr"][-1])
    vals = x["x_val"].astype(np.float32)
    if transform == "LOG":
        vals = np.log1p(vals)
    elif transform != "RAW":
        raise KeyError(transform)
    return sp.csr_matrix((vals, x["x_idx"].astype(np.int64), x["x_ptr"].astype(np.int64)),
                         shape=(n_atoms, int(k.size)))


def atom_design(split: str, repr_name: str, transform: str) -> np.ndarray:
    """Per-atom representation matrix ``U @ D`` (dense, fit + dev atoms)."""
    u = sparse_counts(split, transform)
    d = basis(split, repr_name)
    return np.asarray(u @ d.astype(np.float32), dtype=np.float32)


# ---------------------------------------------------------------------------
# role weight helpers
# ---------------------------------------------------------------------------


def role_occ_class(split: str, quantiles: Sequence[float] = (0.2, 0.8)) -> dict[str, np.ndarray]:
    df = fit_df(split)
    lo, hi = np.quantile(df, quantiles)
    return {"low": np.flatnonzero(df <= lo), "high": np.flatnonzero(df >= hi),
            "median": float(np.median(df)), "low_threshold": float(lo),
            "high_threshold": float(hi)}


def comparable(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return (a.get("split") == b.get("split")
            and float(a.get("fit_fraction", 1.0)) == float(b.get("fit_fraction", 1.0)))
