"""Frozen-dictionary matching, role occurrence matrices and prediction caches.

`X_G in N^{N x P}` counts, for every real atom, how many matched dictionary
instances put that atom in a radius-2-eligible role.  Counts are kept as
integers (uint16 on disk); no binarisation and no manually engineered column.

The cache is built from the decoder output.  The preparation step additionally
verifies that the original graph produces exactly the same X, instance set and
inputs; that comparison is recorded in the coverage/reconstruction report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import srr_common as C
import srr_dict as D
import srr_enum as E
import srr_graph as G

FP_MUL_NODE = np.uint64(0x9E3779B97F4A7C15)
FP_MUL_EDGE = np.uint64(0xC2B2AE3D27D4EB4F)
FP_SALT = np.uint64(0xA5A5A5A55A5A5A5A)


def fingerprint(node_code: np.ndarray, edge_code: np.ndarray) -> np.ndarray:
    nc = np.asarray(node_code, dtype=np.uint64)
    ec = np.asarray(edge_code, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return ((nc * FP_MUL_NODE) ^ (ec * FP_MUL_EDGE)) ^ FP_SALT


class DictionaryIndex:
    """Vectorised exact lookup of canonical keys in the frozen dictionary."""

    def __init__(self, dictionary: D.Dictionary) -> None:
        self.dictionary = dictionary
        self.fp_all = fingerprint(dictionary.node_code, dictionary.edge_code)
        order = np.argsort(self.fp_all, kind="stable")
        self.order = order
        self.fp = self.fp_all[order]
        self.type_sorted = order.astype(np.int32)
        if np.unique(self.fp).size != self.fp.size:
            raise RuntimeError("dictionary fingerprint collision: exact lookup needs a fallback")
        self.fp_unique = bool(np.unique(self.fp_all).size == self.fp_all.size)

    def lookup(self, node_code: np.ndarray, edge_code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (dictionary type ids, match mask); -1 where there is no match."""
        nc = np.asarray(node_code, dtype=np.int64)
        ec = np.asarray(edge_code, dtype=np.int64)
        if nc.shape != ec.shape:
            raise ValueError("node/edge code shapes differ")
        fp = fingerprint(nc, ec)
        pos = np.searchsorted(self.fp, fp)
        inside = pos < self.fp.size
        ids = np.full(nc.shape, -1, dtype=np.int32)
        hit = np.zeros(nc.shape, dtype=bool)
        if np.any(inside):
            idx = pos[inside]
            cand = self.type_sorted[idx]
            exact = ((self.dictionary.node_code[cand] == nc[inside])
                     & (self.dictionary.edge_code[cand] == ec[inside]))
            hit_idx = np.flatnonzero(inside)[exact]
            ids[hit_idx] = cand[exact]
            hit[hit_idx] = True
        return ids, hit

    def exact_key(self, type_id: int) -> tuple[int, int]:
        return int(self.dictionary.node_code[type_id]), int(self.dictionary.edge_code[type_id])


@dataclass
class MatchedInstance:
    type_id: int
    k: int
    nodes: tuple[int, ...]          # canonical slot -> real atom


@dataclass
class MatchResult:
    graph: G.RawGraph
    x: np.ndarray                   # (N, P) uint16
    instances: list[MatchedInstance]
    per_size_matched: dict[int, int]
    per_size_total: dict[int, int]
    n_roles: int
    role_occurrences: np.ndarray    # (P,) int64 counts
    nonzero_rows: int
    nonzero_entries: int
    matched_atoms: np.ndarray       # bool (N,)
    matched_bonds: np.ndarray       # bool (N, N), symmetric
    category_ids: np.ndarray
    category_n: np.ndarray
    category_b: np.ndarray          # (C, P) int32
    category_d: np.ndarray          # (C, P) int32


def _category_statistics(graph: G.RawGraph, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cats, inverse = np.unique(graph.node_label, return_inverse=True)
    n_cat = int(cats.size)
    p = int(x.shape[1])
    b = np.zeros((n_cat, p), dtype=np.int32)
    d = np.zeros((n_cat, p), dtype=np.int32)
    n = np.bincount(inverse, minlength=n_cat).astype(np.int32)
    x64 = x.astype(np.int64)
    for c in range(n_cat):
        rows = x64[inverse == c]
        if rows.size:
            b[c] = rows.sum(axis=0).astype(np.int32)
            d[c] = (rows * rows).sum(axis=0).astype(np.int32)
    return cats.astype(np.int16), n, b, d


def match_graph(graph: G.RawGraph, index: DictionaryIndex, *,
                return_instances: bool = True) -> MatchResult:
    d = index.dictionary
    p = d.n_roles
    x = np.zeros((graph.n, p), dtype=np.uint16)
    nbr = graph.neighbour_lists()
    adj = graph.adjacency()
    instances: list[MatchedInstance] = []
    role_occ = np.zeros(p, dtype=np.int64)
    per_size_matched: dict[int, int] = {}
    per_size_total: dict[int, int] = {}
    for k in range(1, 6):
        subsets = E.connected_subsets(nbr, k, graph.n)
        per_size_total[k] = int(subsets.shape[0])
        if subsets.size == 0:
            per_size_matched[k] = 0
            continue
        out = E.canonicalize(subsets, graph.node_label, adj, k)
        ids, hit = index.lookup(out["node_code"], out["edge_code"])
        matched_ids = ids[hit]
        per_size_matched[k] = int(matched_ids.size)
        if matched_ids.size == 0:
            continue
        canonical = out["canonical_nodes"][hit]
        slots = d.slot_role[matched_ids]                      # (M, 5), -1 padded
        for i in range(matched_ids.size):
            t = int(matched_ids[i])
            kk = int(d.k[t])
            atoms = canonical[i, :kk]
            roles = slots[i, :kk]
            good = roles >= 0
            if np.any(good):
                np.add.at(x, (atoms[good].astype(np.int64), roles[good].astype(np.int64)), 1)
                role_occ += np.bincount(roles[good].astype(np.int64), minlength=p)
            if return_instances:
                instances.append(MatchedInstance(t, kk, tuple(int(v) for v in atoms)))
    cats, cat_counts, cat_b, cat_d = _category_statistics(graph, x)
    matched_atoms = np.any(x > 0, axis=1)
    matched_bonds = np.zeros((graph.n, graph.n), dtype=bool)
    for inst in instances:
        if inst.k <= 1:
            continue
        nodes = inst.nodes
        for a in range(len(nodes)):
            for bb in range(a + 1, len(nodes)):
                u, v = nodes[a], nodes[bb]
                if adj[u, v]:
                    matched_bonds[u, v] = matched_bonds[v, u] = True
    return MatchResult(
        graph=graph, x=x, instances=instances,
        per_size_matched=per_size_matched, per_size_total=per_size_total,
        n_roles=p, role_occurrences=role_occ,
        nonzero_rows=int(np.count_nonzero(np.any(x > 0, axis=1))),
        nonzero_entries=int(np.count_nonzero(x)),
        matched_atoms=matched_atoms, matched_bonds=matched_bonds,
        category_ids=cats, category_n=cat_counts,
        category_b=cat_b, category_d=cat_d,
    )


# ---------------------------------------------------------------------------
# cache assembly
# ---------------------------------------------------------------------------


def assemble_split(results: Sequence[MatchResult], graph: Sequence[G.RawGraph],
                   dictionary: D.Dictionary) -> dict[str, np.ndarray]:
    """Flatten per-graph match results into contiguous arrays."""
    p = dictionary.n_roles
    n_graphs = len(results)
    atom_ptr = np.zeros(n_graphs + 1, dtype=np.int64)
    for i, g in enumerate(graph):
        atom_ptr[i + 1] = atom_ptr[i] + g.n
    x = np.zeros((int(atom_ptr[-1]), p), dtype=np.uint16)
    b = np.zeros((n_graphs, p), dtype=np.int32)
    csr_ptr: list[np.ndarray] = []
    csr_col: list[np.ndarray] = []
    csr_val: list[np.ndarray] = []
    cat_ptr = np.zeros(n_graphs + 1, dtype=np.int64)
    cat_id: list[np.ndarray] = []
    cat_n: list[np.ndarray] = []
    cat_b: list[np.ndarray] = []
    cat_d: list[np.ndarray] = []
    inst_ptr = np.zeros(n_graphs + 1, dtype=np.int64)
    inst_dict: list[np.ndarray] = []
    inst_k: list[np.ndarray] = []
    inst_atoms: list[np.ndarray] = []
    n_atoms = np.zeros(n_graphs, dtype=np.int32)
    n_bonds = np.zeros(n_graphs, dtype=np.int32)
    nz_entries = 0
    nz_rows = 0
    matched_atoms_total = 0
    matched_bonds_total = 0
    for i, r in enumerate(results):
        a0, a1 = int(atom_ptr[i]), int(atom_ptr[i + 1])
        x[a0:a1] = r.x
        b[i] = r.x.sum(axis=0, dtype=np.int64).astype(np.int32)
        nz = np.nonzero(r.x)
        rows, cols = nz
        counts = np.bincount(rows, minlength=r.graph.n).astype(np.int64)
        csr_ptr.append(np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
        csr_col.append(cols.astype(np.int16))
        csr_val.append(r.x[rows, cols].astype(np.uint16))
        n_atoms[i] = r.graph.n
        n_bonds[i] = r.graph.n_edges
        nz_entries += r.nonzero_entries
        nz_rows += r.nonzero_rows
        matched_atoms_total += int(r.matched_atoms.sum())
        matched_bonds_total += int(r.matched_bonds.sum() // 2)
        cat_id.append(r.category_ids)
        cat_n.append(r.category_n)
        cat_b.append(r.category_b)
        cat_d.append(r.category_d)
        cat_ptr[i + 1] = cat_ptr[i] + r.category_ids.size
        inst_ptr[i + 1] = inst_ptr[i] + len(r.instances)
        if r.instances:
            inst_dict.append(np.asarray([o.type_id for o in r.instances], dtype=np.int16))
            inst_k.append(np.asarray([o.k for o in r.instances], dtype=np.int8))
            atoms = np.full((len(r.instances), 5), -1, dtype=np.int16)
            for j, o in enumerate(r.instances):
                atoms[j, : o.k] = np.asarray(o.nodes, dtype=np.int16)
            inst_atoms.append(atoms)
        else:
            inst_dict.append(np.zeros(0, dtype=np.int16))
            inst_k.append(np.zeros(0, dtype=np.int8))
            inst_atoms.append(np.zeros((0, 5), dtype=np.int16))
    csr_ptr_cat = np.zeros(1, dtype=np.int64)
    csr_col_cat = np.zeros(0, dtype=np.int16)
    csr_val_cat = np.zeros(0, dtype=np.uint16)
    for ptr, col, val in zip(csr_ptr, csr_col, csr_val):
        csr_ptr_cat = np.concatenate([csr_ptr_cat, ptr[1:] + csr_ptr_cat[-1]])
        csr_col_cat = np.concatenate([csr_col_cat, col])
        csr_val_cat = np.concatenate([csr_val_cat, val])
    return {
        "atom_ptr": atom_ptr,
        "x": x,
        "x_csr_ptr": csr_ptr_cat.astype(np.int64),
        "x_csr_col": csr_col_cat.astype(np.int16),
        "x_csr_val": csr_val_cat.astype(np.uint16),
        "b": b,
        "n_atoms": n_atoms,
        "n_bonds": n_bonds,
        "cat_ptr": cat_ptr,
        "cat_id": np.concatenate(cat_id) if cat_id else np.zeros(0, np.int16),
        "cat_n": np.concatenate(cat_n) if cat_n else np.zeros(0, np.int32),
        "cat_b": np.concatenate(cat_b) if cat_b else np.zeros((0, p), np.int32),
        "cat_d": np.concatenate(cat_d) if cat_d else np.zeros((0, p), np.int32),
        "inst_ptr": inst_ptr,
        "inst_dict": np.concatenate(inst_dict) if inst_dict else np.zeros(0, np.int16),
        "inst_k": np.concatenate(inst_k) if inst_k else np.zeros(0, np.int8),
        "inst_atoms": np.concatenate(inst_atoms) if inst_atoms else np.zeros((0, 5), np.int16),
        "n_nonzero_entries": np.asarray(nz_entries, dtype=np.int64),
        "n_nonzero_rows": np.asarray(nz_rows, dtype=np.int64),
        "n_matched_atoms": np.asarray(matched_atoms_total, dtype=np.int64),
        "n_matched_bonds": np.asarray(matched_bonds_total, dtype=np.int64),
    }


def save_cache(payload: Mapping[str, np.ndarray], path: Any) -> None:
    C.atomic_write_npz(path, payload)


def load_cache(path: Any) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


# ---------------------------------------------------------------------------
# X / Z response calculations
# ---------------------------------------------------------------------------


def x_rows_for_graph(cache: Mapping[str, np.ndarray], split_atom_ptr: np.ndarray,
                     row: int) -> np.ndarray:
    a0, a1 = int(split_atom_ptr[row]), int(split_atom_ptr[row + 1])
    return cache["x"][a0:a1]
