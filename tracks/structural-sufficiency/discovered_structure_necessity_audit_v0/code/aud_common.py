"""Shared frozen assets and small helpers for the necessity audit.

Read-only reuse of task_grounded_structure_discovery_v0 (selection, ALL/CORE
dictionaries, q cache, full and OOF checkpoints) and of the CACHE-LEGACY model
and recipe.  No new basis, vocabulary, target or architecture is constructed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND = Path(__file__).resolve().parents[1]
CODE = ROUND / "code"
ANALYSIS = ROUND / "analysis"
RESULTS = ROUND / "results"
FIGURES = ROUND / "figures"
CONFIGS = ROUND / "configs"
TESTS = ROUND / "tests"

ROUND_ID = "discovered_structure_necessity_audit_v0"
PROTOCOL_ID = "dsna-v0"

STRUCT = ROUND.parents[1] / "structural-sufficiency"
PREV = STRUCT / "task_grounded_structure_discovery_v0"
PREV_CODE = PREV / "code"
if str(PREV_CODE) not in sys.path:
    sys.path.insert(0, str(PREV_CODE))

import tg_common as TGC  # noqa: E402

# provenance fields written by the reused trainer
TGC.ROUND_ID = ROUND_ID
TGC.PROTOCOL_ID = PROTOCOL_ID

import tg_train as TGT  # noqa: E402

SPLITS = ("D0", "D1")
CONFIG = json.loads((CONFIGS / "audit.json").read_text())
CONFIG_SHA256 = hashlib.sha256((CONFIGS / "audit.json").read_bytes()).hexdigest()
TYPE_KEYS = tuple(CONFIG["frozen_type_keys"])
CORE_KEY = CONFIG["common_core_key"]
SEED = int(CONFIG["seed"])
BOOTSTRAP_SEED = int(CONFIG["bootstrap"]["seed"])
BOOTSTRAP_RESAMPLES = int(CONFIG["bootstrap"]["resamples"])
GATE_THRESHOLD = float(CONFIG["gate"]["threshold"])

utcnow = TGC.utcnow
log = TGC.log
write_json = TGC.write_json
read_json = TGC.read_json
sha256_array = TGC.sha256_array
sha256_json = TGC.sha256_json


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def type_key_to_id(split: str) -> dict[str, int]:
    d = TGC.load_dict(split)
    return {TGC.key_string(int(k), int(nc), int(ec)): i
            for i, (k, nc, ec) in enumerate(zip(d["k"], d["node_code"], d["edge_code"]))}


def frozen_type_ids(split: str) -> dict[str, int]:
    m = type_key_to_id(split)
    out = {}
    for key in TYPE_KEYS:
        if key not in m:
            raise KeyError(f"{split}: frozen type key absent: {key}")
        out[key] = int(m[key])
    if len(set(out.values())) != 3:
        raise RuntimeError(f"{split}: frozen keys do not resolve to three types")
    return out


def core_type_id(split: str) -> int:
    m = type_key_to_id(split)
    if CORE_KEY not in m:
        raise KeyError(f"{split}: common core key absent: {CORE_KEY}")
    return int(m[CORE_KEY])


def roles_of_types(split: str, types: Sequence[int]) -> np.ndarray:
    rr = TGC.type_roles(split)
    return np.sort(np.asarray(sorted({int(r) for t in types for r in rr[int(t)]}), np.int64))


def selection(split: str) -> dict[str, Any]:
    return TGC.load_selection(split)


def disc_types(split: str) -> list[int]:
    return [int(e["type_id"]) for e in selection(split)["discovered"]]


def match_types(split: str) -> list[int]:
    return [int(t) for t in selection(split)["matched_controls"]["sets"][0]["type_ids"]]


def scaffold_for_graphs(split: str, graph_idx: Sequence[int]) -> np.ndarray:
    x = TGC.load_x(split)
    row = np.asarray(x["row_id"], np.int64)
    scaf = TGC.scaffold_by_row(split)
    return np.asarray([scaf[int(row[int(g)])] for g in np.asarray(graph_idx, np.int64)], dtype=str)


def q_delta(split: str, roles: Sequence[int], q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``q - U[:,roles] D[roles]`` and the changed-atom mask.

    The subtraction is exact within float32; no dictionary or basis is rebuilt.
    """
    roles = np.asarray(sorted(set(int(r) for r in roles)), np.int64)
    if roles.size == 0:
        base = TGC.q_all(split) if q is None else np.asarray(q, np.float32)
        return base.copy(), np.zeros(base.shape[0], bool)
    base = TGC.q_all(split) if q is None else np.asarray(q, np.float32)
    u = TGC.u_log(split)
    sub = np.asarray(u[:, roles].toarray(), np.float32)
    delta = sub @ TGC.basis(split)[roles]
    changed = np.any(sub != 0, axis=1)
    out = base.copy()
    out[changed] -= delta[changed]
    return out, changed


def changed_graphs(split: str, changed_atoms: np.ndarray, graph_mask: np.ndarray | None = None) -> np.ndarray:
    n = TGC.n_atoms(split)
    atom_graph = np.repeat(np.arange(n.size), n)
    g = np.unique(atom_graph[np.asarray(changed_atoms, bool)])
    if graph_mask is not None:
        g = g[np.asarray(graph_mask, bool)[g]]
    return g.astype(np.int64)


def bootstrap_rmse(se: Mapping[str, np.ndarray], scaffold: np.ndarray,
                   seed: int = BOOTSTRAP_SEED, n_resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Paired scaffold bootstrap of RMSE contrasts; first arm is the base."""
    se = {k: np.asarray(v, np.float64) for k, v in se.items()}
    scaffold = np.asarray(scaffold)
    names = list(se)
    unique = np.unique(scaffold)
    groups = [np.flatnonzero(scaffold == s) for s in unique]
    rng = np.random.default_rng(int(seed))
    draws = {k: np.zeros(int(n_resamples), np.float64) for k in names}
    for b in range(int(n_resamples)):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        for k in names:
            draws[k][b] = float(np.sqrt(np.mean(se[k][idx])))
    point = {k: float(np.sqrt(np.mean(se[k]))) for k in names}
    out = {"point_rmse": point, "n_resamples": int(n_resamples),
           "seed": int(seed), "n_scaffolds": int(len(unique))}
    base = names[0]
    for k in names[1:]:
        # positive ``gain`` = candidate lower RMSE than base
        gain = draws[base] - draws[k]
        out[f"gain_{k}_minus_{base}"] = {
            "point": point[base] - point[k],
            "ci95": [float(np.quantile(gain, 0.025)), float(np.quantile(gain, 0.975))]}
    return out


def roles_support(split: str, types: Sequence[int]) -> dict[str, int]:
    d = TGC.load_dict(split)
    rr = TGC.type_roles(split)
    types = [int(t) for t in types]
    return {
        "roles": int(sum(int(rr[t].size) for t in types)),
        "type_roles": {str(t): int(rr[t].size) for t in types},
        "df_union": int(len(set().union(*[set(TGC.type_graphs(split, t).tolist()) for t in types]))) if types else 0,
        "occurrences": int(sum(int(d["occ_freq"][t]) for t in types)),
    }


def bootstrap_contrasts(se: Mapping[str, np.ndarray], scaffold: np.ndarray,
                        contrasts: Sequence[tuple[str, str, str]],
                        seed: int = BOOTSTRAP_SEED,
                        n_resamples: int = BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    """Paired scaffold bootstrap for arbitrary RMSE(a)-RMSE(b) contrasts."""
    se = {k: np.asarray(v, np.float64) for k, v in se.items()}
    scaffold = np.asarray(scaffold)
    unique = np.unique(scaffold)
    groups = [np.flatnonzero(scaffold == s) for s in unique]
    rng = np.random.default_rng(int(seed))
    names = list(se)
    draws = {k: np.zeros(int(n_resamples), np.float64) for k in names}
    for i in range(int(n_resamples)):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        for k in names:
            draws[k][i] = float(np.sqrt(np.mean(se[k][idx])))
    point = {k: float(np.sqrt(np.mean(se[k]))) for k in names}
    out = {"point_rmse": point, "n_resamples": int(n_resamples),
           "seed": int(seed), "n_scaffolds": int(len(unique)), "contrasts": {}}
    for label, a, b in contrasts:
        delta = draws[a] - draws[b]
        out["contrasts"][label] = {
            "a": a, "b": b, "point": point[a] - point[b],
            "ci95": [float(np.quantile(delta, 0.025)), float(np.quantile(delta, 0.975))]}
    return out
