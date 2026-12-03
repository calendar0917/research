"""Isolated Train/Valid structure enumeration and the non-negative design for SPDL-v0.

Input
-----
Exactly one file: ``common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz``
(3360 Official Train + 420 Official Valid rows; no Test row, no Test target, no
full-dataset label array -- see that round's ``data/manifest.json``).

Structures
----------
The frozen SKR/USK enumeration of ``understandable_structural_knowledge_v0``
(``msds_enum``: attributed connected induced 2/3/4-node subgraphs and chordless
5/6-cycles, exact typed canonical keys) with the frozen vocabulary rules
(COARSE 20/5/256, FULL 5/3/1024, FULL needs its COARSE parent).  The vocabulary is
fitted on the 3360 Official Train molecules, exactly as in the USK round; the
expected column counts are 423 COARSE and 1209 FULL.

Design
------
``X[:, 0] = 1`` (constant), ``X[:, 1] = log(1+N_G)``, ``X[:, 2] = log(1+E_G)``,
then the 423 COARSE and 1209 FULL counts divided by ``sqrt(max(N_G,1))``.  Every
column is then divided by the RMS of its *non-zero* values **inside the fitting
range** (D_fit for parameter selection, full Official Train for the formal refit),
which keeps all entries non-negative.  No mean subtraction, no clipping.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import spdl_common as C

sys.path.insert(0, str(C.MSDS / "code"))
import msds_enum as E  # noqa: E402

CACHE_KEYS = ("atom_ptr", "edge_ptr", "atom_class", "atom_charge", "atom_h", "edge_u",
              "edge_v", "edge_class", "edge_stereo", "n_components", "smiles")
GINE_KEYS = ("node_ptr", "bond_ptr", "atom_feat", "degree", "min_ring", "bond_u",
             "bond_v", "bond_feat")


# ---------------------------------------------------------------------------
# isolated cache
# ---------------------------------------------------------------------------


def load_isolated() -> dict[str, Any]:
    """Load the physically isolated Train/Valid cache and refuse anything else."""
    path = C.ISOLATED_CACHE
    if not path.is_file():
        raise FileNotFoundError(f"isolated Train/Valid cache missing: {path}")
    manifest = C.read_json(C.ISOLATED_MANIFEST)
    if manifest["splits"] != C.EXPECTED_N:
        raise RuntimeError(f"isolated cache split sizes {manifest['splits']} != {C.EXPECTED_N}")
    if manifest.get("contains_test_rows") or manifest.get("contains_full_label_array"):
        raise RuntimeError("isolated cache is not Test-free")
    files = np.load(path, allow_pickle=False).files
    if any("test" in k for k in files):
        raise RuntimeError(f"isolated cache carries a Test member: {[k for k in files if 'test' in k]}")
    out: dict[str, Any] = {"path": C.rel(path), "sha256": C.sha256_file(path),
                           "manifest_sha256": C.sha256_file(C.ISOLATED_MANIFEST),
                           "members": list(files)}
    with np.load(path, allow_pickle=False) as z:
        for split in C.SPLITS:
            out[split] = {
                "row_ids": np.asarray(z[f"row_ids_{split}"], dtype=np.int64),
                "y": np.asarray(z[f"labels_{split}"], dtype=np.float64),
                "raw": {k: np.asarray(z[f"raw_{split}_{k}"]) for k in CACHE_KEYS},
                "gine": {k: np.asarray(z[f"gine_{split}_{k}"]) for k in GINE_KEYS},
            }
            if out[split]["row_ids"].size != C.EXPECTED_N[split]:
                raise RuntimeError(f"{split}: unexpected row count {out[split]['row_ids'].size}")
    return out


# ---------------------------------------------------------------------------
# molecule adapter for ``msds_enum`` (built from the isolated rows only)
# ---------------------------------------------------------------------------


class Mols:
    """Minimal multi-molecule adapter with the attributes ``msds_enum`` expects."""

    def __init__(self, atoms: dict[str, Any], bonds: dict[str, Any]) -> None:
        self.n_atoms = np.asarray(atoms["node_ptr"][1:] - atoms["node_ptr"][:-1], dtype=np.int64)
        self.atom_feat = np.asarray(atoms["atom_feat"], dtype=np.int16)
        self.atom_offsets = np.asarray(atoms["node_ptr"], dtype=np.int64)
        self.bond_u = np.asarray(bonds["bond_u"], dtype=np.int64)
        self.bond_v = np.asarray(bonds["bond_v"], dtype=np.int64)
        self.bond_feat = np.asarray(bonds["bond_feat"], dtype=np.int16)
        self.bond_offsets = np.asarray(bonds["bond_ptr"], dtype=np.int64)
        self.n = int(self.n_atoms.size)
        assert self.bond_u.size == self.bond_feat.shape[0] == int(self.bond_offsets[-1])
        assert np.all(self.bond_u < self.bond_v), "bonds must be stored once as u<v"

    def n_bonds(self) -> np.ndarray:
        return np.asarray(self.bond_offsets[1:] - self.bond_offsets[:-1], dtype=np.int64)


def adjacency_maps(mols: Mols) -> list[dict[int, dict[int, tuple]]]:
    out: list[dict[int, dict[int, tuple]]] = []
    for g in range(mols.n):
        lo, hi = int(mols.bond_offsets[g]), int(mols.bond_offsets[g + 1])
        m: dict[int, dict[int, tuple]] = {}
        for a, b, f in zip(mols.bond_u[lo:hi].tolist(), mols.bond_v[lo:hi].tolist(),
                           mols.bond_feat[lo:hi]):
            key = tuple(int(x) for x in f)
            m.setdefault(a, {})[b] = key
            m.setdefault(b, {})[a] = key
        out.append(m)
    return out


def molecule_keys(mols: Mols, adj: list[dict[int, dict[int, tuple]]], g: int,
                  granularity: str) -> list[tuple[int, tuple]]:
    lo, hi = int(mols.bond_offsets[g]), int(mols.bond_offsets[g + 1])
    inst = E.instances_for_molecule(int(mols.n_atoms[g]), mols.bond_u[lo:hi], mols.bond_v[lo:hi])
    return [(fam, E.instance_key(mols, g, nodes, granularity=granularity, adjacency_map=adj[g]))
            for fam, nodes in inst]


_WORK: dict[str, Any] = {}


def _init_worker(gine_atoms: dict[str, Any], gine_bonds: dict[str, Any]) -> None:
    mols = Mols(gine_atoms, gine_bonds)
    _WORK["mols"] = mols
    _WORK["adj"] = adjacency_maps(mols)


def _worker(g: int) -> tuple[int, list, list]:
    mols, adj = _WORK["mols"], _WORK["adj"]
    return g, molecule_keys(mols, adj, g, "COARSE"), molecule_keys(mols, adj, g, "FULL")


def enumerate_all(gine_atoms: dict[str, Any], gine_bonds: dict[str, Any],
                  workers: int = 8) -> tuple[list[list], list[list], float]:
    import multiprocessing as mp
    import time

    mols = Mols(gine_atoms, gine_bonds)
    n = mols.n
    per_co: list[list] = [[] for _ in range(n)]
    per_fu: list[list] = [[] for _ in range(n)]
    t0 = time.perf_counter()
    if workers > 1:
        with mp.get_context("fork").Pool(workers, initializer=_init_worker,
                                         initargs=(gine_atoms, gine_bonds)) as pool:
            for k, (g, co, fu) in enumerate(pool.imap_unordered(_worker, range(n), chunksize=16)):
                per_co[g] = co
                per_fu[g] = fu
                if (k + 1) % 1000 == 0:
                    print(f"[enum] {k + 1}/{n} {time.perf_counter() - t0:.0f}s", flush=True)
    else:
        _init_worker(gine_atoms, gine_bonds)
        for g in range(n):
            _, co, fu = _worker(g)
            per_co[g], per_fu[g] = co, fu
    return per_co, per_fu, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# frozen vocabulary (identical logic to USK ``lipo_enum.build_vocab``)
# ---------------------------------------------------------------------------


def build_vocab(per_mol: list[list[tuple[int, tuple]]], rows: np.ndarray,
                scaffolds: np.ndarray, granularity: str) -> dict[str, Any]:
    rules = C.FROZEN_VOCAB_RULES[granularity]
    fam_of: dict[tuple, int] = {}
    doc: Counter = Counter()
    scaf_seen: dict[tuple, set] = {}
    for g in rows.tolist():
        seen = set()
        for fam, key in per_mol[g]:
            fam_of.setdefault(key, fam)
            seen.add(key)
        for key in seen:
            doc[key] += 1
            scaf_seen.setdefault(key, set()).add(scaffolds[g])
    scaf = {k: len(v) for k, v in scaf_seen.items()}
    cand = [k for k in doc if doc[k] >= rules["min_mol"] and scaf[k] >= rules["min_scaffold"]]
    by_family: dict[int, list[tuple]] = {}
    for k in sorted(cand):
        by_family.setdefault(fam_of[k], []).append(k)
    kept: list[tuple] = []
    per_family: dict[str, int] = {}
    for fam_idx in range(len(C.FAMILIES)):
        pool = sorted(by_family.get(fam_idx, []), key=lambda k: (-doc[k], k))
        take = pool[:rules["max_per_family"]]
        per_family[C.FAMILIES[fam_idx]] = len(take)
        kept.extend(take)
    kept_sorted = sorted(kept)
    return {"keys": kept_sorted, "family": {k: fam_of[k] for k in kept_sorted},
            "doc": {k: doc[k] for k in kept_sorted}, "scaffold": {k: scaf[k] for k in kept_sorted},
            "n_candidates": len(cand), "n_kept": len(kept_sorted),
            "per_family_kept": per_family,
            "per_family_candidates": {C.FAMILIES[i]: len(v) for i, v in sorted(by_family.items())},
            "n_all_keys": len(doc),
            # unfiltered Train statistics, used for the support / OOV diagnostics only
            "doc_all": dict(doc), "family_all": dict(fam_of), "candidates": set(cand)}


def parent_key_of_full(full_key: tuple) -> tuple:
    node_part, edge_part = full_key
    nodes = tuple(tuple(int(a[c]) for c in C.COARSE_ATOM_COLUMNS) for a in node_part)
    edges = tuple((int(e[0]), int(e[1]),
                   tuple(int(e[2][c]) for c in C.COARSE_BOND_COLUMNS)) for e in edge_part)
    return (nodes, edges)


# ---------------------------------------------------------------------------
# scaffolds (label-free, from the isolated smiles only)
# ---------------------------------------------------------------------------


def murcko_scaffolds(smiles: list[str]) -> list[str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        out.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                   if mol is not None else "")
    return out


# ---------------------------------------------------------------------------
# design
# ---------------------------------------------------------------------------


def build_design(per_co, per_fu, co_index, fu_index, n_atoms, n_bonds) -> sp.csr_matrix:
    """[1 | log1p N | log1p E | coarse counts/sqrt(N) | full counts/sqrt(N)] (CSR, float64)."""
    n = n_atoms.size
    scale = 1.0 / np.sqrt(np.maximum(n_atoms, 1).astype(np.float64))
    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    off_c = 3
    off_f = 3 + len(co_index)
    for g in range(n):
        rows_idx.extend([g] * 3)
        cols_idx.extend([0, 1, 2])
        vals.extend([1.0, float(np.log1p(n_atoms[g])), float(np.log1p(n_bonds[g]))])
        for per_mol, index, off in ((per_co, co_index, off_c), (per_fu, fu_index, off_f)):
            counts = Counter(k for _, k in per_mol[g])
            for key, c in counts.items():
                j = index.get(key)
                if j is not None:
                    rows_idx.append(g)
                    cols_idx.append(off + j)
                    vals.append(float(c) * float(scale[g]))
    width = 3 + len(co_index) + len(fu_index)
    order = np.lexsort((np.asarray(cols_idx), np.asarray(rows_idx)))
    X = sp.csr_matrix((np.asarray(vals, dtype=np.float64)[order],
                       (np.asarray(rows_idx, dtype=np.int64)[order],
                        np.asarray(cols_idx, dtype=np.int64)[order])), shape=(n, width))
    X.sum_duplicates()
    return X


def fit_scaler(X: sp.csr_matrix, rows: np.ndarray) -> dict[str, Any]:
    """Per-column RMS of the non-zero (positive) values inside ``rows``."""
    sub = X[rows]
    rms = np.zeros(X.shape[1], dtype=np.float64)
    n_pos = np.zeros(X.shape[1], dtype=np.int64)
    dense = np.asarray(sub.todense(), dtype=np.float64)
    for j in range(X.shape[1]):
        v = dense[:, j]
        nz = v[v > 0]
        n_pos[j] = nz.size
        rms[j] = float(np.sqrt(np.mean(nz ** 2))) if nz.size else 0.0
    del dense
    scale = np.where(rms > 0, rms, 1.0)
    scale[0] = 1.0  # constant coordinate stays exactly 1
    return {"rms": rms, "scale": scale, "n_nonzero_fit": n_pos,
            "n_columns_without_positive": int((n_pos == 0).sum())}


def apply_scaler(X: sp.csr_matrix, scale: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(X.multiply(1.0 / scale[None, :]))


def design_columns(co_keys: np.ndarray, fu_keys: np.ndarray) -> list[str]:
    names = ["const", "log1p_n_atoms", "log1p_n_bonds"]
    names += [f"C{j}" for j in range(co_keys.size)]
    names += [f"F{j}" for j in range(fu_keys.size)]
    return names
