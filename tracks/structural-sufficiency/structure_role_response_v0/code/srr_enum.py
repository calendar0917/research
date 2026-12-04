"""Exact connected induced-subgraph enumeration and attributed canonical keys.

Only the RAW whitelist labels are used.  For a maximum size of 5 the exact
canonical form is the lexicographic minimum over the at most 5! node
permutations that sort the node label sequence:

    key = (node labels in sorted order, internal bond labels in lexicographic
           pair order)

The implementation groups instances by their exact node-label sequence and
only enumerates the permutations of equal-label positions that produce the
sorted node part.  This is the same minimum as the full 5! brute force; the
brute force is kept as a test reference.

WL refinement is deliberately not used as the identity here: the candidate
restriction is unnecessary at this size and would add a proof obligation.  A
full permutation minimum is exact.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product
from typing import Any, Iterable, Sequence

import numpy as np

import srr_common as C
import srr_graph as G

_W_NODE: dict[int, np.ndarray] = {}
_W_EDGE: dict[int, np.ndarray] = {}
_PAIRS: dict[int, list[tuple[int, int]]] = {}
_PERMS: dict[tuple[int, ...], np.ndarray] = {}


def node_weights(k: int) -> np.ndarray:
    if k not in _W_NODE:
        _W_NODE[k] = (C.NODE_BASE ** np.arange(k - 1, -1, -1)).astype(np.int64)
    return _W_NODE[k]


def edge_pairs(k: int) -> list[tuple[int, int]]:
    if k not in _PAIRS:
        _PAIRS[k] = [(i, j) for i in range(k) for j in range(i + 1, k)]
    return _PAIRS[k]


def edge_weights(k: int) -> np.ndarray:
    if k not in _W_EDGE:
        m = len(edge_pairs(k))
        _W_EDGE[k] = (6 ** np.arange(m - 1, -1, -1)).astype(np.int64)
    return _W_EDGE[k]


def label_sorting_permutations(labels: Sequence[int]) -> np.ndarray:
    """All permutations that put the node labels in ascending order.

    The returned array has one row per permutation; row entries are positions
    in the *original* local order, in canonical slot order.
    """
    key = tuple(int(x) for x in labels)
    cached = _PERMS.get(key)
    if cached is not None:
        return cached
    groups: list[list[tuple[int, ...]]] = []
    for value in sorted(set(key)):
        positions = [i for i, x in enumerate(key) if x == value]
        groups.append(list(permutations(positions)))
    rows = [tuple(v for block in combo for v in block) for combo in product(*groups)]
    out = np.asarray(rows, dtype=np.int32).reshape(len(rows), len(key))
    if out.size > 4096:
        raise RuntimeError("permutation cache entry unexpectedly large")
    _PERMS[key] = out
    return out


# ---------------------------------------------------------------------------
# enumeration
# ---------------------------------------------------------------------------


def connected_subsets(nbr: Sequence[Sequence[int]], k: int,
                      n_atoms: int | None = None) -> np.ndarray:
    """All connected k-node subsets, deduplicated by node set.

    Growth is breadth-first over node sets: every connected (s+1)-set is
    obtained from at least one connected s-set (remove a leaf), and adding a
    neighbour of an existing node always keeps the set connected.  The node
    set itself is the identity, so the same subset obtained through different
    growth orders collapses in the set.  Each row is sorted ascending.

    k is at most 5 in this round; the number of intermediate connected sets is
    small for molecular graphs.
    """
    n = int(n_atoms if n_atoms is not None else len(nbr))
    if k < 1 or k > n:
        return np.zeros((0, max(k, 1)), dtype=np.int32)
    if k == 1:
        return np.arange(n, dtype=np.int32).reshape(n, 1)
    current: set[tuple[int, ...]] = {(i,) for i in range(n)}
    for _size in range(2, k + 1):
        nxt: set[tuple[int, ...]] = set()
        for sub in current:
            candidates: set[int] = set()
            for v in sub:
                candidates.update(nbr[v])
            candidates.difference_update(sub)
            for u in candidates:
                nxt.add(tuple(sorted(sub + (u,))))
        current = nxt
        if not current:
            break
    if not current:
        return np.zeros((0, k), dtype=np.int32)
    arr = np.asarray(sorted(current), dtype=np.int32)
    if arr.shape[0] != len(current):
        raise RuntimeError("subset set is inconsistent")
    return arr


def brute_force_connected_subsets(n_atoms: int, bonds: Sequence[tuple[int, int]],
                                  k: int) -> np.ndarray:
    """Naive all-k-subsets + BFS reference (tests only)."""
    import itertools

    edges = {tuple(sorted(b)) for b in bonds}
    found = []
    for sub in itertools.combinations(range(int(n_atoms)), int(k)):
        s = set(sub)
        internal = [e for e in edges if e[0] in s and e[1] in s]
        if len(internal) < k - 1:
            continue
        seen = {sub[0]}
        frontier = [sub[0]]
        while frontier:
            x = frontier.pop()
            for a, b in internal:
                if a == x and b not in seen:
                    seen.add(b)
                    frontier.append(b)
                elif b == x and a not in seen:
                    seen.add(a)
                    frontier.append(a)
        if len(seen) == k:
            found.append(tuple(sub))
    if not found:
        return np.zeros((0, k), dtype=np.int32)
    return np.asarray(found, dtype=np.int32)


# ---------------------------------------------------------------------------
# exact canonicalisation
# ---------------------------------------------------------------------------


def canonicalize(subsets: np.ndarray, node_label: np.ndarray, adj: np.ndarray,
                 k: int) -> dict[str, np.ndarray]:
    """Return exact key and one deterministic canonical map for each instance.

    ``subsets`` is (M, k) graph-local node ids sorted ascending.
    ``adj`` is a dense (n, n) uint8 matrix: 0 = non-edge, raw bond class + 1.
    """
    subsets = np.ascontiguousarray(subsets, dtype=np.int64)
    if subsets.ndim != 2 or subsets.shape[1] != k:
        raise ValueError(f"subsets must be (M, {k})")
    m_candidates = subsets.shape[0]
    n_perm_weights = node_weights(k)
    n_edges = len(edge_pairs(k))
    ew = edge_weights(k)
    out_node = np.zeros(m_candidates, dtype=np.int64)
    out_edge = np.zeros(m_candidates, dtype=np.int64)
    out_perm = np.zeros((m_candidates, k), dtype=np.int32)
    if m_candidates == 0:
        return {"node_code": out_node, "edge_code": out_edge,
                "perm": out_perm, "canonical_nodes": subsets.astype(np.int32)}
    labels = np.asarray(node_label, dtype=np.int64)[subsets]              # (M, k)
    node_code = np.sort(labels, axis=1).dot(n_perm_weights)               # same for every allowed perm
    # labels are grouped by their exact ordered sequence; all rows in a group
    # share the same admissible permutation set.
    uniq_labels, group_inverse = np.unique(labels, axis=0, return_inverse=True)
    adj_local = adj[subsets[:, :, None], subsets[:, None, :]].astype(np.int64)  # (M, k, k)
    for group_index in range(uniq_labels.shape[0]):
        rows = np.where(group_inverse == group_index)[0]
        if rows.size == 0:
            continue
        perms = label_sorting_permutations(labels[rows[0]].tolist())
        p_count = perms.shape[0]
        # For each of the k(k-1)/2 bond slots, gather the bond class under each
        # allowed permutation.  The slot order is the canonical lexicographic
        # pair order, so the base-6 code is itself lexicographic.
        edge_code = np.zeros((rows.size, p_count), dtype=np.int64)
        local = adj_local[rows]
        for slot, (i, j) in enumerate(edge_pairs(k)):
            values = local[:, perms[:, i], perms[:, j]]                    # (rows, perms)
            edge_code += values * int(ew[slot])
        best = edge_code.argmin(axis=1)                                    # first index on ties
        out_node[rows] = node_code[rows]
        out_edge[rows] = edge_code[np.arange(rows.size), best]
        out_perm[rows] = perms[best]
    canonical_nodes = np.take_along_axis(subsets, out_perm.astype(np.int64), axis=1)
    return {
        "node_code": out_node,
        "edge_code": out_edge,
        "perm": out_perm,
        "canonical_nodes": canonical_nodes.astype(np.int32),
    }


def canonical_key(graph: G.RawGraph, nodes: Sequence[int]) -> tuple[int, int]:
    nodes = np.asarray(sorted(int(x) for x in nodes), dtype=np.int64)
    k = int(nodes.size)
    out = canonicalize(nodes.reshape(1, k), graph.node_label, graph.adjacency(), k)
    return int(out["node_code"][0]), int(out["edge_code"][0])


def brute_force_key(graph: G.RawGraph, nodes: Sequence[int]) -> tuple[int, int]:
    """All k! permutations, no grouping, exact reference for tests."""
    nodes = sorted(int(x) for x in nodes)
    k = len(nodes)
    lab = graph.node_label[nodes].astype(np.int64)
    adj = graph.adjacency()
    local = adj[np.ix_(nodes, nodes)].astype(np.int64)
    nw = node_weights(k)
    ew = edge_weights(k)
    pairs = edge_pairs(k)
    best: tuple[int, int] | None = None
    for perm in permutations(range(k)):
        node_part = tuple(int(lab[perm[i]]) for i in range(k))
        node_code = int(np.asarray(node_part, dtype=np.int64).dot(nw))
        edge_code = 0
        for slot, (i, j) in enumerate(pairs):
            edge_code += int(local[perm[i], perm[j]]) * int(ew[slot])
        candidate = (node_code, int(edge_code))
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# canonical key <-> attributed structure
# ---------------------------------------------------------------------------


def decode_node_code(node_code: int, k: int) -> np.ndarray:
    value = int(node_code)
    out = np.zeros(k, dtype=np.int32)
    for i in range(k - 1, -1, -1):
        out[i] = value % C.NODE_BASE
        value //= C.NODE_BASE
    if value != 0:
        raise ValueError("node code does not fit k slots")
    return out


def decode_edge_code(edge_code: int, k: int) -> np.ndarray:
    value = int(edge_code)
    pairs = edge_pairs(k)
    mat = np.zeros((k, k), dtype=np.uint8)
    for slot in range(len(pairs) - 1, -1, -1):
        label = value % 6
        value //= 6
        i, j = pairs[slot]
        mat[i, j] = label
        mat[j, i] = label
    if value != 0:
        raise ValueError("edge code does not fit the pair count")
    return mat


def encode_structure(node_code: int, edge_code: int, k: int) -> dict[str, Any]:
    labels = decode_node_code(node_code, k)
    mat = decode_edge_code(edge_code, k)
    if not np.array_equal(np.sort(labels), labels):
        raise ValueError("canonical node labels are not sorted")
    pairs = edge_pairs(k)
    # re-encode to prove the decoder is exact
    node_check = int(labels.astype(np.int64).dot(node_weights(k)))
    edge_check = sum(int(mat[i, j]) * int(edge_weights(k)[slot])
                     for slot, (i, j) in enumerate(pairs))
    if node_check != int(node_code) or edge_check != int(edge_code):
        raise RuntimeError("canonical key round-trip failed")
    return {"k": int(k), "node_labels": labels, "edge_matrix": mat}


# ---------------------------------------------------------------------------
# role orbits
# ---------------------------------------------------------------------------


def automorphism_group(node_labels: np.ndarray, edge_matrix: np.ndarray) -> list[tuple[int, ...]]:
    """Every node permutation preserving all node and bond labels (exact)."""
    k = int(node_labels.size)
    labels = np.asarray(node_labels, dtype=np.int64)
    edges = np.asarray(edge_matrix, dtype=np.uint8)
    out: list[tuple[int, ...]] = []
    for perm in permutations(range(k)):
        p = np.asarray(perm, dtype=np.int64)
        if not np.array_equal(labels[p], labels):
            continue
        if not np.array_equal(edges[np.ix_(p, p)], edges):
            continue
        out.append(tuple(int(x) for x in perm))
    if not out:
        raise RuntimeError("identity must be an automorphism")
    return out


def orbits_from_group(k: int, group: Iterable[Sequence[int]]) -> list[list[int]]:
    parent = list(range(k))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for perm in group:
        for i, j in enumerate(perm):
            union(i, int(j))
    buckets: dict[int, list[int]] = {}
    for i in range(k):
        buckets.setdefault(find(i), []).append(i)
    return sorted((sorted(v) for v in buckets.values()), key=lambda v: v[0])


def eccentricities(edge_matrix: np.ndarray) -> np.ndarray:
    k = int(edge_matrix.shape[0])
    nbr = [[j for j in range(k) if edge_matrix[i, j] != 0] for i in range(k)]
    out = np.zeros(k, dtype=np.int64)
    for root in range(k):
        dist = G.graph_distance(nbr, root)
        if np.any(dist < 0):
            raise RuntimeError("canonical structure is not connected")
        out[root] = int(dist.max())
    return out


def role_table(node_labels: np.ndarray, edge_matrix: np.ndarray) -> dict[str, Any]:
    """Exact automorphism orbits plus the radius-2 eligibility of each orbit."""
    k = int(node_labels.size)
    group = automorphism_group(node_labels, edge_matrix)
    orbits = orbits_from_group(k, group)
    ecc = eccentricities(edge_matrix)
    orbit_of = np.full(k, -1, dtype=np.int32)
    rows = []
    for r, orbit in enumerate(orbits):
        orbit_of[orbit] = r
        e = int(ecc[orbit].max())
        if len(set(int(ecc[v]) for v in orbit)) != 1:
            raise RuntimeError("eccentricity is not orbit-invariant")
        rows.append({"orbit": int(r), "slots": [int(v) for v in orbit],
                     "eccentricity": e, "eligible": bool(e <= 2)})
    return {
        "k": k,
        "automorphisms": [list(p) for p in group],
        "orbit_of_slot": orbit_of,
        "orbits": rows,
        "eccentricity": ecc,
    }
