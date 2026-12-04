"""RAW whitelist graphs built directly from the isolated npz arrays.

Only the three node category labels (atom_class, atom_charge, atom_h) and the
raw bond class are exposed.  `edge_u`/`edge_v` are molecule-local, as stored in
the frozen raw cache.  The module also provides exact graph equality and
deterministic atom renumbering for the invariance checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

import srr_common as C


def encode_node_label(atom_class: np.ndarray, atom_charge: np.ndarray,
                      atom_h: np.ndarray) -> np.ndarray:
    cls = np.asarray(atom_class, dtype=np.int64)
    charge = np.asarray(atom_charge, dtype=np.int64)
    h = np.asarray(atom_h, dtype=np.int64)
    if cls.shape != charge.shape or cls.shape != h.shape:
        raise ValueError("node category arrays must have the same shape")
    if np.any(cls < 0) or np.any(cls > C.CLS_MAX):
        raise ValueError("atom_class outside 0..15")
    if np.any(charge < 0) or np.any(charge > C.CHARGE_MAX):
        raise ValueError("atom_charge outside 0..5")
    if np.any(h < 0) or np.any(h > C.H_MAX):
        raise ValueError("atom_h outside 0..5")
    return ((cls * 6 + charge) * 6 + h).astype(np.int32)


def decode_node_label(label: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    value = np.asarray(label, dtype=np.int64)
    h = value % 6
    charge = (value // 6) % 6
    cls = value // 36
    return cls.astype(np.int16), charge.astype(np.int16), h.astype(np.int16)


@dataclass
class RawGraph:
    """One attributed RAW-whitelist graph with original address order."""

    n: int
    node_label: np.ndarray                 # (n,) int32, encoded triple
    edge_u: np.ndarray                     # (m,) int32, u < v, lexicographic
    edge_v: np.ndarray
    edge_label: np.ndarray                 # (m,) uint8, raw bond class 0..4
    row_index: int = -1
    row_id: int = -1
    tree_ok: bool = True
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.node_label = np.ascontiguousarray(self.node_label, dtype=np.int32)
        self.edge_u = np.ascontiguousarray(self.edge_u, dtype=np.int32)
        self.edge_v = np.ascontiguousarray(self.edge_v, dtype=np.int32)
        self.edge_label = np.ascontiguousarray(self.edge_label, dtype=np.uint8)
        if self.n != self.node_label.size:
            raise ValueError("n does not match node_label")
        if self.edge_u.shape != self.edge_v.shape or self.edge_u.shape != self.edge_label.shape:
            raise ValueError("edge arrays are not aligned")
        if self.edge_u.size:
            if np.any(self.edge_u >= self.edge_v):
                raise ValueError("edges must be stored with u < v")
            if np.any(self.edge_v >= self.n):
                raise ValueError("edge endpoint outside the graph")
            if np.unique(np.stack([self.edge_u, self.edge_v], axis=1), axis=0).shape[0] != self.edge_u.size:
                raise ValueError("duplicate undirected edge")

    @property
    def n_edges(self) -> int:
        return int(self.edge_u.size)

    def adjacency(self) -> np.ndarray:
        """Dense bond-label matrix with 0 = non-edge and raw class + 1 = bond."""
        adj = np.zeros((self.n, self.n), dtype=np.uint8)
        idx_u = self.edge_u.astype(np.int64)
        idx_v = self.edge_v.astype(np.int64)
        adj[idx_u, idx_v] = self.edge_label + 1
        adj[idx_v, idx_u] = self.edge_label + 1
        return adj

    def neighbour_lists(self) -> list[list[int]]:
        nbr: list[list[int]] = [[] for _ in range(self.n)]
        for u, v in zip(self.edge_u.tolist(), self.edge_v.tolist()):
            nbr[u].append(v)
            nbr[v].append(u)
        return nbr

    def edge_map(self) -> dict[tuple[int, int], int]:
        return {(int(u), int(v)): int(c) for u, v, c in
                zip(self.edge_u.tolist(), self.edge_v.tolist(), self.edge_label.tolist())}

    def induced(self, nodes: Sequence[int]) -> "RawGraph":
        nodes = np.asarray(sorted(int(x) for x in nodes), dtype=np.int64)
        if nodes.size == 0:
            raise ValueError("empty induced graph")
        if np.any(nodes < 0) or np.any(nodes >= self.n):
            raise ValueError("induced node outside the graph")
        pos = np.full(self.n, -1, dtype=np.int64)
        pos[nodes] = np.arange(nodes.size, dtype=np.int64)
        pu = pos[self.edge_u.astype(np.int64)]
        pv = pos[self.edge_v.astype(np.int64)]
        keep = (pu >= 0) & (pv >= 0)
        u = pu[keep]
        v = pv[keep]
        labels = self.edge_label[keep]
        order = np.lexsort((v, u))
        u, v, labels = u[order], v[order], labels[order]
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        order = np.lexsort((hi, lo))
        return RawGraph(
            n=int(nodes.size),
            node_label=self.node_label[nodes],
            edge_u=lo[order].astype(np.int32),
            edge_v=hi[order].astype(np.int32),
            edge_label=labels[order],
            meta={"parent_nodes": nodes.tolist()},
        )

    def permuted(self, perm: Sequence[int], *, row_index: int | None = None,
                 row_id: int | None = None) -> "RawGraph":
        """Renumber atoms: new graph node i is old atom ``perm[i]``.

        The returned graph is the same attributed graph with all atom addresses
        changed; its structure is identical by construction.
        """
        perm = np.asarray(perm, dtype=np.int64)
        if perm.size != self.n or not np.array_equal(np.sort(perm), np.arange(self.n)):
            raise ValueError("perm must be a permutation of 0..n-1")
        inverse = np.empty_like(perm)
        inverse[perm] = np.arange(perm.size, dtype=np.int64)
        u = inverse[self.edge_u.astype(np.int64)]
        v = inverse[self.edge_v.astype(np.int64)]
        lo = np.minimum(u, v)
        hi = np.maximum(u, v)
        order = np.lexsort((hi, lo))
        return RawGraph(
            n=self.n,
            node_label=self.node_label[perm],
            edge_u=lo[order].astype(np.int32),
            edge_v=hi[order].astype(np.int32),
            edge_label=self.edge_label[order],
            row_index=self.row_index if row_index is None else int(row_index),
            row_id=self.row_id if row_id is None else int(row_id),
            meta={"perm": perm.tolist()},
        )

    def counts(self) -> dict[str, int]:
        return {"n_atoms": int(self.n), "n_bonds": int(self.n_edges)}


def graph_from_raw(data: Mapping[str, Any], split: str, row: int) -> RawGraph:
    C.SPLITS.index(split)
    raw = data["raw"][split]
    ap = np.asarray(raw["atom_ptr"], dtype=np.int64)
    ep = np.asarray(raw["edge_ptr"], dtype=np.int64)
    a0, a1 = int(ap[row]), int(ap[row + 1])
    e0, e1 = int(ep[row]), int(ep[row + 1])
    node = encode_node_label(raw["atom_class"][a0:a1], raw["atom_charge"][a0:a1],
                             raw["atom_h"][a0:a1])
    u = np.asarray(raw["edge_u"][e0:e1], dtype=np.int64)
    v = np.asarray(raw["edge_v"][e0:e1], dtype=np.int64)
    cls = np.asarray(raw["edge_class"][e0:e1], dtype=np.uint8)
    if np.any(cls > C.BOND_CLASS_MAX):
        raise ValueError("bond class outside the whitelist vocabulary")
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    if np.any(lo == hi):
        raise ValueError("self loop in raw graph")
    # The frozen raw cache stores each physical bond twice, once per direction
    # (the inherited adapter deduplicates these records and keeps one
    # undirected attributed bond).  Verify that the two records agree and keep
    # exactly one.
    order = np.lexsort((cls, hi, lo))
    lo, hi, cls = lo[order], hi[order], cls[order]
    pairs = np.stack([lo, hi], axis=1)
    uniq, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    last = first + counts - 1
    if not np.array_equal(cls[first], cls[last]):
        raise ValueError("inconsistent directed records for the same physical bond")
    lo_u = uniq[:, 0].astype(np.int64)
    hi_u = uniq[:, 1].astype(np.int64)
    cls_u = cls[first]
    order = np.lexsort((hi_u, lo_u))
    return RawGraph(
        n=a1 - a0,
        node_label=node,
        edge_u=lo_u[order].astype(np.int32),
        edge_v=hi_u[order].astype(np.int32),
        edge_label=cls_u[order],
        row_index=int(row),
        row_id=int(data["row_ids"][split][row]),
        meta={"split": split},
    )


def all_graphs(data: Mapping[str, Any], split: str) -> list[RawGraph]:
    n = int(np.asarray(data["raw"][split]["atom_ptr"]).size - 1)
    return [graph_from_raw(data, split, row) for row in range(n)]


# ---------------------------------------------------------------------------
# exact equality / isomorphism
# ---------------------------------------------------------------------------


def exact_same_addressing(a: RawGraph, b: RawGraph) -> bool:
    if a.n != b.n or a.n_edges != b.n_edges:
        return False
    if not np.array_equal(a.node_label, b.node_label):
        return False
    if not np.array_equal(a.edge_u, b.edge_u) or not np.array_equal(a.edge_v, b.edge_v):
        return False
    return bool(np.array_equal(a.edge_label, b.edge_label))


def edge_set(graph: RawGraph) -> set[tuple[int, int, int]]:
    return {(int(u), int(v), int(c)) for u, v, c in
            zip(graph.edge_u.tolist(), graph.edge_v.tolist(), graph.edge_label.tolist())}


def exact_same_unordered(a: RawGraph, b: RawGraph) -> bool:
    if a.n != b.n or a.n_edges != b.n_edges:
        return False
    if not np.array_equal(np.sort(a.node_label), np.sort(b.node_label)):
        return False
    return edge_set(a) == edge_set(b)


def graph_distance(nbr: Sequence[Sequence[int]], root: int) -> np.ndarray:
    dist = np.full(len(nbr), -1, dtype=np.int64)
    dist[int(root)] = 0
    frontier = [int(root)]
    while frontier:
        nxt = []
        for u in frontier:
            for v in nbr[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist
