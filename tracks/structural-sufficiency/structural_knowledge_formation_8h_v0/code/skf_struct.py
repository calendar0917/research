"""Exact rooted ego identities and the frozen REAL / NULL structure registries.

Structure objects
-----------------
For every atom ``v`` of every Train/Valid molecule we take the *complete real
induced* ego:

* ``p_v`` -- radius 1 : ``{v} ∪ N(v)`` and **all** physical bonds with both
  endpoints in that set;
* ``t_v`` -- radius 2 : all atoms at graph distance <= 2 from ``v`` and all
  physical bonds among them.

The exact identity is a canonical form of the **coloured incidence graph**:

* one vertex per ego atom, coloured by the *raw* atom type;
* one vertex per induced bond, coloured by the *raw* bond type;
* one incidence edge per (atom, bond) pair;
* the root atom is split out into its own colour class.

``pynauty.certificate`` is a complete invariant of coloured graphs, so the byte
string is an exact key (no WL-hash collisions).  ZINC uses the raw PyG atom type
(0..20) and bond type (1..3); MolLipo uses all 9 OGB atom categorical fields and
all 3 bond categorical fields.

Registries (frozen, label-free)
-------------------------------
``REAL``: root occurrence counts of R1 keys over Official Train only.  The 7
highest-count keys become groups 0..6 (ties broken by ascending canonical key
bytes); every remaining R1 key maps to group 7 (OTHER).

``NULL``: a *matched* alternative grouping that keeps exact R2 identity
consistent (all occurrences of one R2 key get one NULL group).  R2 types are
bucketed by ``(floor(log2 occ), floor(log2 df))`` and, inside each bucket, the
REAL group labels are randomly permuted.  The best of 64 deterministic candidate
permutations is kept under the matching constraints.

Nothing here reads a label.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

import skf_common as S

N_ATOM_TYPES = S.LC.N_ATOM_TYPES
N_BOND_TYPES = S.LC.N_BOND_TYPES


# ---------------------------------------------------------------------------
# exact canonical certificate
# ---------------------------------------------------------------------------

def _pynauty():
    import pynauty

    return pynauty


def ego(n_atoms: int, adj: Sequence[Sequence[tuple[int, int]]], root: int, radius: int):
    """Nodes within ``radius`` of ``root`` and the induced bond list.

    ``adj[v]`` is a list of ``(u, bond_type)`` with ``u`` a molecule-local index.
    Returns ``(nodes_sorted, induced_edges)`` where each edge is
    ``(i, j, bond_type)`` in local order ``i < j``.
    """
    dist = {root: 0}
    frontier = [root]
    while frontier and max(dist.values()) < radius:
        nxt = []
        for u in frontier:
            for v, _bt in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    nodes = sorted(dist)
    keep = set(nodes)
    local = {u: i for i, u in enumerate(nodes)}
    edges = []
    for u in nodes:
        for v, bt in adj[u]:
            if v in keep and u < v:
                edges.append((local[u], local[v], bt if not isinstance(bt, (int, np.integer)) else int(bt)))
    edges.sort()
    return nodes, edges


def certificate(n_local: int, root_local: int, atom_colors: Sequence[Any],
                edges: Sequence[tuple[int, int, Any]]) -> bytes:
    """Exact canonical bytes of the rooted, attributed induced ego.

    Uses the repository's complete-individualisation canonical form
    (``structure_context_support_v1/code/attributed_canon.py``): 1-WL colour
    refinement with canonically numbered colours, then a *complete* enumeration
    of the individualisation tree, keeping the lexicographically smallest
    certificate that records every vertex attribute, every bond attribute and
    the root anchor.  This is an exact invariant (no WL-hash collisions) and it
    is the definition used for ``t(v)`` and ``p(v)``.
    """
    return _reference_canonical_form(n_local, root_local, atom_colors, edges).encode("utf-8")


def _reference_canonical_form(n_local, root_local, atom_colors, edges) -> str:
    import sys as _sys

    path = str(S.REPO / "tracks/structure-contribution/results/structure_context_support_v1/code")
    if path not in _sys.path:
        _sys.path.insert(0, path)
    from attributed_canon import canonical_form

    nodes = [atom_colors[i] for i in range(n_local)]
    return canonical_form(n_local, nodes, [(u, v, bt) for u, v, bt in edges],
                          anchors=(root_local,))


def reference_certificate(n_local: int, root_local: int, atom_colors, edges) -> str:
    """Repo ``attributed_canon.canonical_form`` on the same rooted ego."""
    return _reference_canonical_form(n_local, root_local, atom_colors, edges)


def pynauty_certificate(n_local: int, root_local: int, atom_colors: Sequence[int],
                        edges: Sequence[tuple[int, int, int]]) -> bytes:
    """Independent coloured-incidence canonical form (gates only).

    ``pynauty.certificate`` is a canonical form of the *coloured* incidence
    graph: it is invariant under vertex relabelling.  It is **not injective**
    with respect to the colouring (the certificate records the canonical
    adjacency, not the colour vector), so it is used only as a cross-check of
    invariance, never as an identity key.
    """
    pynauty = _pynauty()
    n_edges = len(edges)
    total = n_local + n_edges
    adjacency: dict[int, list[int]] = {i: [] for i in range(total)}
    for e, (u, v, _bt) in enumerate(edges):
        node = n_local + e
        adjacency[u].append(node)
        adjacency[node].append(u)
        adjacency[v].append(node)
        adjacency[node].append(v)
    atom_classes: dict[int, set[int]] = {}
    for i in range(n_local):
        if i == root_local:
            continue
        atom_classes.setdefault(int(atom_colors[i]), set()).add(i)
    bond_classes: dict[int, set[int]] = {}
    for e, (_u, _v, bt) in enumerate(edges):
        bond_classes.setdefault(int(bt), set()).add(n_local + e)
    coloring = [{root_local}]
    coloring += [atom_classes[k] for k in sorted(atom_classes)]
    coloring += [bond_classes[k] for k in sorted(bond_classes)]
    graph = pynauty.Graph(
        number_of_vertices=total,
        directed=False,
        adjacency_dict=adjacency,
        vertex_coloring=coloring,
    )
    return pynauty.certificate(graph)


# ---------------------------------------------------------------------------
# molecules
# ---------------------------------------------------------------------------

def molecule_adjacency(atom_ptr, bond_ptr, bond_index, bond_type, mol: int):
    a0, a1 = int(atom_ptr[mol]), int(atom_ptr[mol + 1])
    n = a1 - a0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    b0, b1 = int(bond_ptr[mol]), int(bond_ptr[mol + 1])
    for e in range(b0, b1):
        u = int(bond_index[e][0])
        v = int(bond_index[e][1])
        bt = int(bond_type[e])
        adj[u].append((v, bt))
        adj[v].append((u, bt))
    for v in range(n):
        adj[v].sort()
    return adj


_WORKER: dict[str, Any] = {}


def _init_worker(atom_ptr, bond_ptr, atom_type, bond_index, bond_type) -> None:
    _WORKER["atom_ptr"] = atom_ptr
    _WORKER["bond_ptr"] = bond_ptr
    _WORKER["atom_type"] = atom_type
    _WORKER["bond_index"] = bond_index
    _WORKER["bond_type"] = bond_type


def _mol_egos(mol: int):
    atom_ptr = _WORKER["atom_ptr"]
    bond_ptr = _WORKER["bond_ptr"]
    atom_type = _WORKER["atom_type"]
    bond_index = _WORKER["bond_index"]
    bond_type = _WORKER["bond_type"]
    a0, a1 = int(atom_ptr[mol]), int(atom_ptr[mol + 1])
    n = a1 - a0
    adj = molecule_adjacency(atom_ptr, bond_ptr, bond_index, bond_type, mol)
    colors = [int(x) for x in atom_type[a0:a1]]
    r1, r2 = [], []
    for root in range(n):
        nodes1, edges1 = ego(n, adj, root, 1)
        r1.append(certificate(len(nodes1), nodes1.index(root),
                              [colors[i] for i in nodes1], edges1))
        nodes2, edges2 = ego(n, adj, root, 2)
        r2.append(certificate(len(nodes2), nodes2.index(root),
                              [colors[i] for i in nodes2], edges2))
    return mol, r1, r2


def build_identities(cache: Mapping[str, Any], *, workers: int | None = None,
                     limit: int | None = None,
                     shared: dict[str, Any] | None = None) -> dict[str, Any]:
    """Exact R1/R2 keys for every atom of a split cache.

    ``shared`` (a dict with ``keys`` and ``key_index``) makes the returned ids
    comparable across splits; pass the same dict for train and valid.
    """
    import multiprocessing as mp

    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    atom_type = np.asarray(cache["atom_type"], dtype=np.int64)
    bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
    bond_type = np.asarray(cache["bond_type"], dtype=np.int64)
    n_mols = int(len(atom_ptr) - 1) if limit is None else int(min(limit, len(atom_ptr) - 1))

    tasks = list(range(n_mols))
    r1_lists: dict[int, list[bytes]] = {}
    r2_lists: dict[int, list[bytes]] = {}
    if workers is None:
        workers = min(16, max(1, (mp.cpu_count() or 2)))
    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker,
                      initargs=(atom_ptr, bond_ptr, atom_type, bond_index, bond_type)) as pool:
            for mol, r1, r2 in pool.imap_unordered(_mol_egos, tasks, chunksize=16):
                r1_lists[mol] = r1
                r2_lists[mol] = r2
    else:
        _init_worker(atom_ptr, bond_ptr, atom_type, bond_index, bond_type)
        for task in tasks:
            mol, r1, r2 = _mol_egos(task)
            r1_lists[mol] = r1
            r2_lists[mol] = r2

    if shared is None:
        shared = {"key_index": {}, "keys": []}
    key_index: dict[bytes, int] = shared["key_index"]
    keys: list[bytes] = shared["keys"]
    r1_id = np.zeros(int(atom_ptr[n_mols]), dtype=np.int32)
    r2_id = np.zeros(int(atom_ptr[n_mols]), dtype=np.int32)
    atom_mol = np.zeros(int(atom_ptr[n_mols]), dtype=np.int32)
    for mol in range(n_mols):
        a0, a1 = int(atom_ptr[mol]), int(atom_ptr[mol + 1])
        atom_mol[a0:a1] = mol
        for k, (k1, k2) in enumerate(zip(r1_lists[mol], r2_lists[mol])):
            for slot, key in ((0, k1), (1, k2)):
                idx = key_index.get(key)
                if idx is None:
                    idx = len(keys)
                    key_index[key] = idx
                    keys.append(key)
                (r1_id if slot == 0 else r2_id)[a0 + k] = idx
    return {
        "n_molecules": n_mols,
        "n_atoms": int(atom_ptr[n_mols]),
        "keys": keys,
        "r1_id": r1_id,
        "r2_id": r2_id,
        "atom_mol": atom_mol,
        "shared": shared,
    }


# ---------------------------------------------------------------------------
# REAL registry
# ---------------------------------------------------------------------------

def real_registry(train_r1_id: np.ndarray, keys: Sequence[bytes], n_groups: int = 8):
    """Top-(n_groups-1) R1 keys by Train occurrence; the rest is OTHER."""
    n_keys = len(keys)
    counts = np.bincount(np.asarray(train_r1_id, dtype=np.int64), minlength=n_keys)
    order = sorted(range(n_keys), key=lambda i: (-int(counts[i]), keys[i]))
    mapping = np.full(n_keys, n_groups - 1, dtype=np.int8)
    top = order[: n_groups - 1]
    for group, key_id in enumerate(top):
        mapping[key_id] = group
    return mapping, counts


# ---------------------------------------------------------------------------
# NULL registry
# ---------------------------------------------------------------------------

def _bucket(occ: int, df: int) -> tuple[int, int]:
    return (int(math.floor(math.log2(max(int(occ), 1)))),
            int(math.floor(math.log2(max(int(df), 1)))))


def null_registry(keys, train_r1_id, train_r2_id, train_atom_mol, real_map,
                  r2_to_r1: np.ndarray,
                  n_groups: int = 8, base_seed: int = S.NULL_RNG_BASE,
                  n_candidates: int = S.NULL_CANDIDATES):
    """Matched R2-consistent relabelling of the REAL groups (train-only)."""
    n_keys = len(keys)
    occ = np.bincount(np.asarray(train_r2_id, dtype=np.int64), minlength=n_keys)
    df = np.zeros(n_keys, dtype=np.int64)
    mol = np.asarray(train_atom_mol, dtype=np.int64)
    r2 = np.asarray(train_r2_id, dtype=np.int64)
    order = np.argsort(r2, kind="stable")
    r2s = r2[order]
    ms = mol[order]
    uniq, starts = np.unique(r2s, return_index=True)
    bounds = list(starts) + [len(r2s)]
    for i, key_id in enumerate(uniq):
        df[int(key_id)] = len(np.unique(ms[bounds[i]:bounds[i + 1]]))

    present = np.nonzero(occ > 0)[0]
    buckets: dict[tuple[int, int], list[int]] = {}
    for key_id in present:
        buckets.setdefault(_bucket(int(occ[key_id]), int(df[key_id])), []).append(int(key_id))
    for key in buckets:
        buckets[key].sort(key=lambda i: keys[i])

    # real group of an R2 type = real group of its (unique) R1 parent
    r2_real = np.full(n_keys, -1, dtype=np.int8)
    for key_id in present:
        r2_real[int(key_id)] = int(real_map[int(r2_to_r1[int(key_id)])])
    if np.any(r2_real[present] < 0):
        raise RuntimeError("R2 type without a REAL parent group")

    total_occ = int(occ[present].sum())
    real_group_occ = np.zeros(n_groups, dtype=np.int64)
    for key_id in present:
        real_group_occ[int(r2_real[key_id])] += int(occ[key_id])
    real_share = real_group_occ / max(total_occ, 1)

    candidates = []
    for j in range(int(n_candidates)):
        rng = np.random.default_rng(int(base_seed) + j)
        null_map = np.full(n_keys, -1, dtype=np.int8)
        for bucket_key in sorted(buckets):
            ids = buckets[bucket_key]
            labels = [int(r2_real[i]) for i in ids]
            perm = rng.permutation(len(labels))
            for pos, key_id in enumerate(ids):
                null_map[key_id] = labels[int(perm[pos])]
        pool = present
        group_occ = np.zeros(n_groups, dtype=np.int64)
        reassigned = 0
        for key_id in pool:
            group_occ[int(null_map[key_id])] += int(occ[key_id])
            if int(null_map[key_id]) != int(r2_real[key_id]):
                reassigned += int(occ[key_id])
        share = group_occ / max(total_occ, 1)
        entry = {
            "j": int(j),
            "seed": int(base_seed) + j,
            "group_occurrence": [int(x) for x in group_occ],
            "group_share": [float(x) for x in share],
            "max_abs_share_diff": float(np.max(np.abs(share - real_share))),
            "reassigned_fraction": float(reassigned / max(total_occ, 1)),
            "nonempty_groups": int((group_occ > 0).sum()),
        }
        entry["valid"] = bool(
            entry["nonempty_groups"] == n_groups
            and entry["max_abs_share_diff"] <= S.NULL_SHARE_TOL
            and entry["reassigned_fraction"] >= S.NULL_REASSIGN_MIN
        )
        entry["_map"] = null_map
        candidates.append(entry)

    valid = [c for c in candidates if c["valid"]]
    chosen = None
    if valid:
        chosen = min(valid, key=lambda c: (c["max_abs_share_diff"], c["j"]))
    report = {
        "n_candidates": int(n_candidates),
        "r2_real_group_occurrence": [int(x) for x in real_group_occ],
        "n_valid": len(valid),
        "real_group_share": [float(x) for x in real_share],
        "real_group_occurrence": [int(x) for x in real_group_occ],
        "buckets": [
            {"bucket": list(b), "n_types": len(v),
             "occurrence": int(sum(int(occ[i]) for i in v))}
            for b, v in sorted(buckets.items())
        ],
        "candidate_summary": [
            {k: v2 for k, v2 in c.items() if k != "_map"} for c in candidates
        ],
        "chosen_j": None if chosen is None else int(chosen["j"]),
    }
    if chosen is None:
        return None, report
    report["chosen"] = {k: v2 for k, v2 in chosen.items() if k != "_map"}
    return chosen["_map"], report


# ---------------------------------------------------------------------------
# unseen-key fallback
# ---------------------------------------------------------------------------

def fallback_group(key: bytes, group_occurrence: Sequence[int]) -> int:
    """Deterministic SHA256 -> Train NULL group occurrence distribution."""
    spans = bytes.fromhex(S.sha256_bytes(key))
    value = int.from_bytes(spans, "big")
    total = int(sum(group_occurrence))
    if total <= 0:
        return 0
    target = value % total
    acc = 0
    for group, count in enumerate(group_occurrence):
        acc += int(count)
        if target < acc:
            return group
    return len(group_occurrence) - 1


def resolve_mapping(keys, train_r2_id, mapping: np.ndarray, group_occurrence) -> np.ndarray:
    """Fill keys never seen in Train by the deterministic fallback."""
    out = np.array(mapping, dtype=np.int8)
    unseen = [i for i in range(len(keys)) if out[i] < 0]
    for i in unseen:
        out[i] = fallback_group(keys[i], group_occurrence)
    return out


__all__ = [
    "ego", "certificate", "reference_certificate", "molecule_adjacency",
    "build_identities", "real_registry", "null_registry", "fallback_group",
    "resolve_mapping",
]
