"""Fast R2 sentence construction (no candidate-word enumeration).

The frozen GWIC-v0 builder ``gwic_structure.build_molecule_struct`` also
enumerates every connected candidate *word* support of size 2..4 containing each
root, plus its boundary bonds and induced distances.  Neither the QSR MLP readout
nor the QUAD readout reads any word field (``GM.build_model(use_words=False)``;
``qsr_model.readout_state`` only consumes ``h``/``a``/``b``/``g``).  Removing that
enumeration is therefore a pure *engineering* change: it produces the same R2
sentence tensors and skips work that the model never sees.

``build_fast`` is verified field-by-field against
``gwic_structure.build_molecule_struct`` (``r2m_checks.check_builder_parity``).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _bfs(n_atoms: int, adj: list[list[int]], source: int) -> np.ndarray:
    dist = np.full(n_atoms, -1, np.int16)
    dist[source] = 0
    frontier = [int(source)]
    d = 0
    while frontier:
        d += 1
        nxt: list[int] = []
        for x in frontier:
            for y in adj[x]:
                if dist[y] < 0:
                    dist[y] = d
                    nxt.append(int(y))
        frontier = nxt
    return dist


def build_fast(view: Mapping[str, Any]) -> dict[str, Any]:
    """R2 sentence tensors for one molecule (molecule-local ids).

    Fields are byte-identical to the frozen builder's non-word fields.
    """
    n = int(view["n_atoms"])
    m = int(view["n_bonds"])
    atom_feat = np.asarray(view["atom_feat"], np.int64)
    bond_feat = np.asarray(view["bond_feat"], np.int64)
    bu = np.asarray(view["bond_u"], np.int64)
    bv = np.asarray(view["bond_v"], np.int64)
    atom_type = atom_feat[:, 0]
    bond_type = bond_feat[:, 0]

    adj: list[list[int]] = [[] for _ in range(n)]
    bond_adj: list[list[int]] = [[] for _ in range(n)]
    for e in range(m):
        u, v = int(bu[e]), int(bv[e])
        adj[u].append(v)
        adj[v].append(u)
        bond_adj[u].append(e)
        bond_adj[v].append(e)

    dist1_parts: list[np.ndarray] = []
    dist2_parts: list[np.ndarray] = []
    dist1_ptr = np.zeros(n + 1, np.int64)
    dist2_ptr = np.zeros(n + 1, np.int64)
    path_cat_parts: list[np.ndarray] = []
    path_end_type_parts: list[np.ndarray] = []
    path_closure_parts: list[np.ndarray] = []
    path_end_atom_parts: list[np.ndarray] = []
    path_ptr = np.zeros(n + 1, np.int64)
    r2_bond_parts: list[np.ndarray] = []
    r2_bucket_parts: list[np.ndarray] = []
    r2_bond_ptr = np.zeros(n + 1, np.int64)

    for v in range(n):
        dist = _bfs(n, adj, v)
        r2_atoms = np.flatnonzero((dist >= 0) & (dist <= 2))
        r2_set = set(int(x) for x in r2_atoms.tolist())
        dist1 = np.flatnonzero(dist == 1)
        dist2 = np.flatnonzero(dist == 2)
        dist1_parts.append(dist1.astype(np.int64))
        dist2_parts.append(dist2.astype(np.int64))
        dist1_ptr[v + 1] = dist1_ptr[v] + dist1.size
        dist2_ptr[v + 1] = dist2_ptr[v] + dist2.size

        cats: list[int] = []
        ends: list[int] = []
        closures: list[int] = []
        end_atoms: list[int] = []
        nbr_v = set(int(x) for x in adj[v])
        for b1 in bond_adj[v]:
            w = int(bv[b1]) if int(bu[b1]) == v else int(bu[b1])
            for b2 in bond_adj[w]:
                u = int(bv[b2]) if int(bu[b2]) == w else int(bu[b2])
                if int(u) == int(v):
                    continue
                bt1 = int(bond_type[b1])
                bt2 = int(bond_type[b2])
                cats.append(int(atom_type[w]) * 25 + bt1 * 5 + bt2)
                ends.append(int(atom_type[u]))
                closures.append(1 if int(u) in nbr_v else 0)
                end_atoms.append(int(u))
        path_cat_parts.append(np.asarray(cats, np.int64))
        path_end_type_parts.append(np.asarray(ends, np.int64))
        path_closure_parts.append(np.asarray(closures, np.int64))
        path_end_atom_parts.append(np.asarray(end_atoms, np.int64))
        path_ptr[v + 1] = path_ptr[v] + len(cats)

        r2_bonds = [e for e in range(m)
                    if int(bu[e]) in r2_set and int(bv[e]) in r2_set]
        r2_bond_parts.append(np.asarray(r2_bonds, np.int64))
        r2_bucket_parts.append(np.asarray(
            [min(int(dist[bu[e]]), int(dist[bv[e]])) for e in r2_bonds], np.int64))
        r2_bond_ptr[v + 1] = r2_bond_ptr[v] + len(r2_bonds)

    return {
        "row": int(view["row"]),
        "parse_mode": int(view.get("parse_mode", 0)),
        "n_atoms": n,
        "n_bonds": m,
        "atom_feat": atom_feat.astype(np.int16),
        "bond_feat": bond_feat.astype(np.int16),
        "bond_u": bu.astype(np.int32),
        "bond_v": bv.astype(np.int32),
        "atom_scalars": np.asarray(view["atom_scalars"], np.float32),
        "graph_scalars": np.asarray(view["graph_scalars"], np.float32),
        "dist1_atoms": np.concatenate(dist1_parts) if dist1_parts else np.zeros(0, np.int64),
        "dist1_ptr": dist1_ptr,
        "dist2_atoms": np.concatenate(dist2_parts) if dist2_parts else np.zeros(0, np.int64),
        "dist2_ptr": dist2_ptr,
        "path_cat": np.concatenate(path_cat_parts) if path_cat_parts else np.zeros(0, np.int64),
        "path_end_type": np.concatenate(path_end_type_parts) if path_end_type_parts else np.zeros(0, np.int64),
        "path_closure": np.concatenate(path_closure_parts) if path_closure_parts else np.zeros(0, np.int64),
        "path_end_atom": np.concatenate(path_end_atom_parts) if path_end_atom_parts else np.zeros(0, np.int64),
        "path_ptr": path_ptr,
        "r2_bond": np.concatenate(r2_bond_parts) if r2_bond_parts else np.zeros(0, np.int64),
        "r2_bond_bucket": np.concatenate(r2_bucket_parts) if r2_bucket_parts else np.zeros(0, np.int64),
        "r2_bond_ptr": r2_bond_ptr,
    }
