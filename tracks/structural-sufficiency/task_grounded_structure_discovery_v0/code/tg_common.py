"""Shared constants / read-only reuse for ``task_grounded_structure_discovery_v0``.

The round reuses, without modification:

* the isolated MolLipo Train cache and the frozen D0/D1 Fit/Dev splits;
* the CACHE-LEGACY assets of ``structure_preserving_shared_computation_v0``
  (ALL role counts, LOG transform, GLOBAL-128 ALL basis, hidden 64, K=4,
  original LN/SiLU/dropout, SN-V reader, calibration and recipe);
* the frozen ALL dictionary / rooted-role enumeration of
  ``shared_structural_computation_generalization_v0``.

Official Valid and Official Test are never constructed, read or evaluated.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROUND_ID = "task_grounded_structure_discovery_v0"
PROTOCOL_ID = "tgsd-v0"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
REPO = ROUND.parents[2]
STRUCT = REPO / "tracks" / "structural-sufficiency"

SP_CODE = STRUCT / "structure_preserving_shared_computation_v0" / "code"
if str(SP_CODE) not in sys.path:
    sys.path.insert(0, str(SP_CODE))

import sp_common as SP  # noqa: E402  (read-only CACHE-LEGACY layer)
import scg_common as SC  # noqa: E402
import srr_enum as E  # noqa: E402

DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
FIGURES = ROUND / "figures"
TESTS = ROUND / "tests"

SPLITS = ("D0", "D1")
#: fixed OOF stop epoch: the historical Dev-selected CACHE-LEGACY best epoch
OOF_EPOCH = {"D0": 174, "D1": 107}
OOF_HORIZON = 360
N_FOLDS = 3
FOLD_SEED = 20261124

N_SELECT = 32
SELECT_MIN_FOLDS_POSITIVE = 2
MATCH_SEEDS = (1703, 1704, 1705)
MATCH_TOL = 0.15

HARM_THRESHOLD = 0.015
DISCOVERY_GAIN_THRESHOLD = 0.015
STAGE2_THRESHOLD = 0.015

BOOTSTRAP_SEED = 1703
BOOTSTRAP_RESAMPLES = 2000

#: frozen CACHE-LEGACY recipe (same as the previous round)
ARM = "SHARED-NL"
REPR = "GLOBAL-128"
TRANSFORM = "LOG"
INIT = "copy_legacy"
LOCAL_DROPOUT = 0.2
RIDGE = 0.0
SEED = 0
EPOCHS = 360

#: 15-class frozen lipo_v1 atom vocabulary (class index = element, aromatic)
ATOM_CLASSES = (
    ("B", False), ("Br", False), ("C", False), ("C", True), ("Cl", False),
    ("F", False), ("I", False), ("N", False), ("N", True), ("O", False),
    ("O", True), ("P", False), ("S", False), ("S", True), ("Si", False),
)
BOND_NAMES = {0: "single", 1: "double", 2: "triple", 3: "aromatic", 4: "unknown"}
CHARGE_FORMAL = {0: -2, 1: -1, 2: 0, 3: 1, 4: 2, 5: "UNK"}

utcnow = SC.utcnow
log = SC.log
sha256_file = SC.sha256_file
sha256_array = SC.sha256_array
sha256_json = SC.sha256_json
write_json = SC.write_json
read_json = SC.read_json
write_csv = SC.write_csv


_X: dict[str, dict[str, np.ndarray]] = {}
_DICT: dict[str, dict[str, np.ndarray]] = {}
_CORE: dict[str, dict[str, np.ndarray]] = {}
_BASIS: dict[str, np.ndarray] = {}
_SPLIT: dict[str, dict[str, Any]] = {}
_U: dict[str, Any] = {}


def load_x(split: str) -> dict[str, np.ndarray]:
    if split not in _X:
        _X[split] = SP.load_x(split)
    return _X[split]


def load_dict(split: str) -> dict[str, np.ndarray]:
    if split not in _DICT:
        path = SP.PREV / split / "ALL_dict.npz"
        with np.load(path, allow_pickle=False) as handle:
            _DICT[split] = {k: np.asarray(handle[k]) for k in handle.files}
    return _DICT[split]


def load_core_dict(split: str) -> dict[str, np.ndarray]:
    if split not in _CORE:
        path = SP.PREV / split / "CORE_dict.npz"
        with np.load(path, allow_pickle=False) as handle:
            _CORE[split] = {k: np.asarray(handle[k]) for k in handle.files}
    return _CORE[split]


def basis(split: str) -> np.ndarray:
    if split not in _BASIS:
        _BASIS[split] = SP.basis(split, REPR)
    return _BASIS[split]


def split_info(split: str) -> dict[str, Any]:
    if split not in _SPLIT:
        _SPLIT[split] = SC.load_split(split)
    return _SPLIT[split]


def u_log(split: str):
    """Sparse ``log1p`` ALL role-count matrix (n_atoms x P), read-only."""
    if split not in _U:
        _U[split] = SP.sparse_counts(split, TRANSFORM)
    return _U[split]


def role_type(split: str) -> np.ndarray:
    return np.asarray(load_x(split)["role_type"], np.int64)


def type_roles(split: str) -> list[np.ndarray]:
    rt = role_type(split)
    order = np.argsort(rt, kind="stable")
    counts = np.bincount(rt, minlength=int(rt.max()) + 1)
    bounds = np.concatenate([[0], np.cumsum(counts)])
    return [order[bounds[t]:bounds[t + 1]] for t in range(counts.size)]


def core_type_keys(split: str) -> set[tuple[int, int]]:
    d = load_core_dict(split)
    return set(zip(d["node_code"].tolist(), d["edge_code"].tolist()))


def type_keys(split: str) -> list[tuple[int, int]]:
    d = load_dict(split)
    return list(zip(d["node_code"].tolist(), d["edge_code"].tolist()))


def key_string(k: int, node_code: int, edge_code: int) -> str:
    return f"{int(k)}:{int(node_code)}:{int(edge_code)}"


def decode_structure(split: str, t: int) -> dict[str, Any]:
    """Readable exact structure of dictionary type ``t``."""
    d = load_dict(split)
    k = int(d["k"][t])
    labels = E.decode_node_code(int(d["node_code"][t]), k)
    edge = E.decode_edge_code(int(d["edge_code"][t]), k)
    atoms = []
    for lab in labels.tolist():
        h = lab % 6
        q = (lab // 6) % 6
        cls = lab // 36
        el, arom = ATOM_CLASSES[int(cls)]
        atoms.append({"class": int(cls), "element": el, "aromatic": bool(arom),
                      "charge_bucket": int(q), "formal_charge": CHARGE_FORMAL.get(int(q), "UNK"),
                      "h_bucket": int(h), "h": int(h) if h < 5 else "UNK/4+"})
    bonds = [{"i": i, "j": j, "class": int(edge[i, j]) - 1,
              "name": BOND_NAMES.get(int(edge[i, j]) - 1, "unknown")}
             for i in range(k) for j in range(i + 1, k) if int(edge[i, j]) > 0]
    return {"type": int(t), "k": k, "node_code": int(d["node_code"][t]),
            "edge_code": int(d["edge_code"][t]), "type_key": key_string(k, int(d["node_code"][t]), int(d["edge_code"][t])),
            "atoms": atoms, "bonds": bonds}


def scaffold_by_row(split: str) -> dict[int, str]:
    return split_info(split)["scaffold_by_row"]


def graph_atom_ptr(split: str) -> np.ndarray:
    return np.asarray(load_x(split)["graph_atom_ptr"], np.int64)


def n_atoms(split: str) -> np.ndarray:
    return np.asarray(load_x(split)["n_atoms"], np.int64)


def fit_index(split: str) -> np.ndarray:
    return np.flatnonzero(np.asarray(load_x(split)["is_fit"], bool))


def dev_index(split: str) -> np.ndarray:
    return np.flatnonzero(~np.asarray(load_x(split)["is_fit"], bool))


def entry_atom(split: str) -> np.ndarray:
    x = load_x(split)
    ptr = np.asarray(x["x_ptr"], np.int64)
    return np.repeat(np.arange(ptr.size - 1), np.diff(ptr))


def type_graphs(split: str, t: int, tg=None) -> np.ndarray:
    """Fit graph indices containing type ``t``."""
    if tg is None:
        tg = load_tg(split)
    return tg.indices[tg.indptr[t]:tg.indptr[t + 1]].astype(np.int64)


_TG: dict[str, Any] = {}


def load_tg(split: str):
    """Sparse Fit graph x dictionary-type incidence (cached from preflight)."""
    if split not in _TG:
        import scipy.sparse as sp

        path = DATA / split / "tg.npz"
        if path.is_file():
            _TG[split] = sp.load_npz(path).tocsc()
        else:
            raise FileNotFoundError(f"missing {path}; run tg_assets.py --split {split}")
    return _TG[split]


def candidate_table(split: str) -> dict[str, Any]:
    path = ANALYSIS / f"candidates_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run tg_assets.py --split {split}")
    return read_json(path)


def candidate_arrays(split: str) -> dict[str, np.ndarray]:
    path = DATA / split / "candidates.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run tg_assets.py --split {split}")
    with np.load(path, allow_pickle=False) as handle:
        return {k: np.asarray(handle[k]) for k in handle.files}


def folds(split: str) -> dict[str, Any]:
    path = ANALYSIS / f"folds_{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run tg_assets.py --split {split}")
    return read_json(path)


def fold_of_row(split: str) -> dict[int, int]:
    payload = folds(split)
    return {int(k): int(v) for k, v in payload["fold_by_row"].items()}


def q_all(split: str) -> np.ndarray:
    """Full ALL CACHE-LEGACY input ``q = U D`` for every atom (float32)."""
    return np.asarray(u_log(split) @ basis(split), dtype=np.float32)


def q_for_roles(split: str, roles: np.ndarray) -> np.ndarray:
    """``q`` restricted to a real role set (same ALL basis rows)."""
    roles = np.asarray(roles, np.int64)
    u = u_log(split)
    return np.asarray(u[:, roles] @ basis(split)[roles], dtype=np.float32)


def type_stats(split: str) -> dict[str, Any]:
    """Candidate support table indexed by eligible type id order."""
    arr = candidate_arrays(split)
    return {"type_id": arr["type_id"], "k": arr["k"], "df": arr["df"],
            "sdf": arr["sdf"], "role_count": arr["role_count"],
            "role_entries": arr["role_entries"], "occurrences": arr["occurrences"],
            "root_cov": arr["root_cov"], "mol_cov": arr["mol_cov"]}


def structure_json(split: str, t: int) -> dict[str, Any]:
    out = decode_structure(split, t)
    d = load_dict(split)
    out["doc_freq"] = int(d["doc_freq"][t])
    out["occ_freq"] = int(d["occ_freq"][t])
    return out


def selection_path(split: str) -> Path:
    return ANALYSIS / f"selection_{split}.json"


def load_selection(split: str) -> dict[str, Any]:
    path = selection_path(split)
    if not path.is_file():
        raise FileNotFoundError(f"missing frozen selection: {path}")
    payload = read_json(path)
    expected = payload.get("selection_sha256")
    body = {k: v for k, v in payload.items() if k != "selection_sha256"}
    actual = sha256_json(body)
    if expected != actual:
        raise ValueError(f"selection hash mismatch for {path}: {actual} != {expected}")
    return payload


def relative_diff(value: float, reference: float) -> float:
    if abs(reference) < 1e-12:
        return 0.0 if abs(value) < 1e-12 else float("inf")
    return abs(float(value) - float(reference)) / abs(float(reference))


def bootstrap_scaffold_rmse(se: Mapping[str, np.ndarray], scaffold: np.ndarray,
                            seed: int = BOOTSTRAP_SEED,
                            n_resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Paired scaffold-cluster bootstrap of RMSE contrasts.

    ``se`` maps arm name -> per-molecule squared errors in the same order as
    ``scaffold``.  Returns point estimates and 95 % percentile intervals.
    """
    se = {k: np.asarray(v, np.float64) for k, v in se.items()}
    scaffold = np.asarray(scaffold)
    names = list(se)
    unique = np.unique(scaffold)
    groups = [np.flatnonzero(scaffold == s) for s in unique]
    rng = np.random.default_rng(int(seed))
    point = {k: float(np.sqrt(np.mean(se[k]))) for k in names}
    draws = {k: np.zeros(int(n_resamples), np.float64) for k in names}
    for b in range(int(n_resamples)):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        for k in names:
            draws[k][b] = float(np.sqrt(np.mean(se[k][idx])))
    out = {"point_rmse": point, "n_resamples": int(n_resamples),
           "seed": int(seed), "n_scaffolds": int(len(unique))}
    base = names[0]
    for k in names[1:]:
        delta = draws[base] - draws[k]
        out[f"gain_{k}_minus_{base}"] = {
            "point": point[base] - point[k],
            "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))]}
    return out
