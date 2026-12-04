"""SHARED-ALL: real 1-5 node rooted instances under a shared low-rank multilinear
slot operator.

The only new computational form of this round.  Every real connected induced
subgraph of 1-5 nodes is a candidate; a role is the pair (real node set, root
node) whose every node is at internal graph distance <= 2 from the root.  The
unlabelled *rooted* topology is the parameter-sharing class, so different
attribute realisations of one topology share one function and a Valid attribute
combination can enter an existing topology directly.  Each symmetric instance is
averaged over the full root-preserving automorphism group before it contributes.

    F_T(X, E) = sum_l c_{T l} prod_i (1 + u_{T i l}^T x_i)
                              prod_{ij} (1 + w_{T i j l}^T e_{ij})

    zhat_v = b + sum_k (1/s_k) sum_{I in I_{v,k}} Fbar_{T(I)}(I)

with a fixed rank 16, raw 28-dim atom one-hot / sqrt(3), raw 5-dim bond one-hot,
a common four-dim bias, and the frozen Train-only instance-count scale s_k.
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Mapping, Sequence

import numpy as np

import sso_common as C


PAIRS: dict[int, list[tuple[int, int]]] = {
    k: [(i, j) for i in range(k) for j in range(i + 1, k)] for k in C.K_SIZES}
MAX_PAIRS = len(PAIRS[5])

_PAIR_I = {k: np.asarray([i for i, _ in PAIRS[k]], dtype=np.int64) for k in C.K_SIZES}
_PAIR_J = {k: np.asarray([j for _, j in PAIRS[k]], dtype=np.int64) for k in C.K_SIZES}


def _bits(k: int) -> np.ndarray:
    return (1 << np.arange(len(PAIRS[k]))).astype(np.int64)


_PERM_CACHE: dict[tuple[int, int], np.ndarray] = {}


def rooted_perm_table(k: int, root: int) -> np.ndarray:
    """All labelings with the root at slot 0 (rooted canonicalisation)."""
    key = (int(k), int(root))
    if key not in _PERM_CACHE:
        others = [i for i in range(int(k)) if i != int(root)]
        rows = [(int(root),) + tuple(p) for p in itertools.permutations(others)]
        _PERM_CACHE[key] = np.asarray(rows, dtype=np.int64)
    return _PERM_CACHE[key]


def canonical_rooted_topology(adj_bool: np.ndarray, root: int) -> tuple[np.ndarray, np.ndarray]:
    """Canonical rooted unlabelled topology of a batch of instances.

    ``adj_bool`` is ``(M, k, k)`` boolean adjacency; ``root`` is the local root
    position shared by the batch.  The canonical form puts the root at slot 0
    and minimises the upper-triangle bit code over the ``(k-1)!`` relabelings,
    which is a complete invariant of the *rooted* topology.  Returns the code
    and the labeling ``perm`` (canonical slot -> local node).
    """
    adj_bool = np.asarray(adj_bool, dtype=bool)
    m, k, _ = adj_bool.shape
    table = rooted_perm_table(k, root)
    if len(PAIRS[k]) == 0:
        return np.zeros(m, dtype=np.int64), table[np.zeros(m, dtype=np.int64)]
    src = table[:, _PAIR_I[k]].T
    dst = table[:, _PAIR_J[k]].T
    values = adj_bool[:, src, dst]
    codes = np.einsum("mep,e->mp", values.astype(np.int64), _bits(k))
    best = codes.argmin(axis=1)
    return codes[np.arange(m), best], table[best]


# ---------------------------------------------------------------------------
# enumeration
# ---------------------------------------------------------------------------


def _distance_matrix(loc: np.ndarray) -> np.ndarray:
    m, k, _ = loc.shape
    big = np.int64(10 ** 6)
    d = np.where(loc > 0, np.int64(1), big)
    idx = np.arange(k)
    d[:, idx, idx] = 0
    for step in range(k):
        d = np.minimum(d, d[:, :, step:step + 1] + d[:, step:step + 1, :])
    return d


def enumerate_graph(graph, *, radius: int = 2) -> list[dict[str, np.ndarray]]:
    """All rooted real instances of one RAW graph (1-5 nodes, root distance <=2)."""
    n = int(graph.n)
    nbr = graph.neighbour_lists()
    adj = graph.adjacency().astype(np.int64)
    out: list[dict[str, np.ndarray]] = []
    for k in C.K_SIZES:
        subsets = C.SE.connected_subsets(nbr, k, n)
        if subsets.size == 0:
            continue
        loc = adj[subsets[:, :, None], subsets[:, None, :]]
        dist = _distance_matrix(loc)
        ecc = dist.max(axis=2)
        pairs = PAIRS[k]
        for r in range(k):
            sel = ecc[:, r] <= radius
            if not sel.any():
                continue
            sub = subsets[sel]
            codes, perms = canonical_rooted_topology(loc[sel] > 0, r)
            idx = np.arange(sub.shape[0])[:, None, None]
            canon = loc[sel][idx, perms[:, :, None], perms[:, None, :]]
            if pairs:
                bonds = np.stack([canon[:, i, j] for i, j in pairs], axis=1)
            else:
                bonds = np.zeros((sub.shape[0], 0), dtype=np.int64)
            out.append({
                "k": int(k),
                "code": codes.astype(np.int64),
                "atoms": sub[np.arange(sub.shape[0])[:, None], perms].astype(np.int64),
                "bonds": bonds.astype(np.int8),
            })
    return out


def enumerate_split(graphs: Sequence[Any], *, log_every: int = 1000) -> dict[str, Any]:
    """Concatenate every rooted instance of one split in cache-local atom order."""
    t0 = time.perf_counter()
    atom_ptr = [0]
    kinds: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    roots: list[np.ndarray] = []
    nodes: list[np.ndarray] = []
    bonds: list[np.ndarray] = []
    atom_base = 0
    for row, graph in enumerate(graphs):
        for rec in enumerate_graph(graph):
            k = int(rec["k"])
            m = int(rec["code"].size)
            if m == 0:
                continue
            kinds.append(np.full(m, k, dtype=np.int8))
            codes.append(rec["code"])
            roots.append(np.full(m, atom_base, dtype=np.int64) + rec["atoms"][:, 0])
            padded = np.full((m, 5), -1, dtype=np.int32)
            padded[:, :k] = rec["atoms"] + atom_base
            nodes.append(padded)
            bp = np.zeros((m, MAX_PAIRS), dtype=np.int8)
            bp[:, : rec["bonds"].shape[1]] = rec["bonds"]
            bonds.append(bp)
        atom_base += graph.n
        atom_ptr.append(atom_base)
        if log_every and (row + 1) % log_every == 0:
            C.log(f"shared-all enumeration {row + 1}/{len(graphs)} molecules; "
                  f"{sum(x.size for x in codes)} rooted instances "
                  f"{time.perf_counter() - t0:.1f}s")
    return {
        "k": np.concatenate(kinds) if kinds else np.zeros(0, np.int8),
        "code": np.concatenate(codes) if codes else np.zeros(0, np.int64),
        "root": np.concatenate(roots) if roots else np.zeros(0, np.int64),
        "nodes": np.concatenate(nodes) if nodes else np.zeros((0, 5), np.int16),
        "bonds": np.concatenate(bonds) if bonds else np.zeros((0, MAX_PAIRS), np.int8),
        "atom_ptr": np.asarray(atom_ptr, dtype=np.int64),
        "seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# topology templates
# ---------------------------------------------------------------------------


def decode_topology(k: int, code: int) -> np.ndarray:
    adj = np.zeros((k, k), dtype=np.uint8)
    for e, (i, j) in enumerate(PAIRS[k]):
        if (int(code) >> e) & 1:
            adj[i, j] = adj[j, i] = 1
    return adj


def rooted_automorphisms(adj: np.ndarray) -> np.ndarray:
    """All root-fixing labelings ``perm``: slot i takes old slot perm[i]."""
    k = int(adj.shape[0])
    rows = [(0,) + p for p in itertools.permutations(range(1, k))]
    keep = []
    for perm in rows:
        p = np.asarray(perm, dtype=np.int64)
        if np.array_equal(adj[np.ix_(p, p)], adj):
            keep.append(p)
    if not keep:
        raise RuntimeError("the identity must be a root-fixing automorphism")
    return np.stack(keep, axis=0)


def build_templates(kind: np.ndarray, code: np.ndarray) -> dict[str, Any]:
    """Discover rooted unlabelled topologies from real Train instances only."""
    keys = np.stack([kind.astype(np.int64), code], axis=1)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    n_types = int(uniq.shape[0])
    max_aut = 0
    for k, c in uniq.tolist():
        max_aut = max(max_aut, int(rooted_automorphisms(decode_topology(int(k), int(c))).shape[0]))
    aut_node = np.full((n_types, max_aut, 5), -1, dtype=np.int8)
    aut_edge = np.full((n_types, max_aut, MAX_PAIRS), -1, dtype=np.int8)
    aut_pair = np.full((n_types, max_aut, MAX_PAIRS), -1, dtype=np.int8)
    tpl_k = np.zeros(n_types, dtype=np.int8)
    tpl_code = np.zeros(n_types, dtype=np.int64)
    tpl_n_edge = np.zeros(n_types, dtype=np.int8)
    tpl_n_aut = np.zeros(n_types, dtype=np.int8)
    tpl_edge_pair = np.full((n_types, MAX_PAIRS), -1, dtype=np.int8)
    tpl_adj = np.zeros((n_types, MAX_PAIRS), dtype=np.uint8)
    for t, (k, c) in enumerate(uniq.tolist()):
        k = int(k)
        adj = decode_topology(k, int(c))
        pairs = PAIRS[k]
        edge_slots = [e for e, (i, j) in enumerate(pairs) if adj[i, j]]
        if len(edge_slots) < k - 1:
            raise RuntimeError("a connected topology must have at least k-1 edges")
        auts = rooted_automorphisms(adj)
        tpl_k[t] = k
        tpl_code[t] = int(c)
        tpl_n_edge[t] = len(edge_slots)
        tpl_n_aut[t] = auts.shape[0]
        for j, e in enumerate(edge_slots):
            tpl_edge_pair[t, j] = e
        for e in range(len(pairs)):
            tpl_adj[t, e] = int(adj[pairs[e][0], pairs[e][1]])
        for a in range(auts.shape[0]):
            perm = auts[a]
            aut_node[t, a, :k] = perm.astype(np.int8)
            for e, (i, j) in enumerate(pairs):
                mapped = (int(perm[i]), int(perm[j]))
                aut_pair[t, a, e] = pairs.index((min(mapped), max(mapped)))
            for j, e in enumerate(edge_slots):
                aut_edge[t, a, j] = aut_pair[t, a, e]
    order = np.lexsort((tpl_code, tpl_k))
    return {
        "k": tpl_k[order], "code": tpl_code[order], "n_edge": tpl_n_edge[order],
        "n_aut": tpl_n_aut[order], "edge_pair": tpl_edge_pair[order],
        "adj": tpl_adj[order], "aut_node": aut_node[order],
        "aut_edge": aut_edge[order], "aut_pair": aut_pair[order],
        "train_instance_count": counts[order],
        "n_types": n_types, "max_aut": int(max_aut),
        "unique_keys": uniq[order],
    }


# ---------------------------------------------------------------------------
# exact rooted attributed identity
# ---------------------------------------------------------------------------


def _node_weights(k: int) -> np.ndarray:
    return (C.NODE_BASE ** np.arange(k - 1, -1, -1)).astype(np.int64)


def _bond_weights(k: int) -> np.ndarray:
    n_pairs = len(PAIRS[k])
    return (6 ** np.arange(n_pairs - 1, -1, -1)).astype(np.int64)


def attributed_rooted_keys(template: Mapping[str, Any], t: int,
                           labels: np.ndarray, bonds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact rooted attributed type: min over root-fixing topology automorphisms."""
    k = int(template["k"][t])
    n_pairs = len(PAIRS[k])
    node_w = _node_weights(k)
    bond_w = _bond_weights(k)
    labels = np.asarray(labels, dtype=np.int64)
    bonds = np.asarray(bonds, dtype=np.int64)
    n = labels.shape[0]
    best_lab = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    best_bond = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    for a in range(int(template["n_aut"][t])):
        perm = np.asarray(template["aut_node"][t, a, :k], dtype=np.int64)
        lab = labels[:, perm].dot(node_w)
        eperm = np.asarray(template["aut_pair"][t, a, :n_pairs], dtype=np.int64)
        bond = bonds[:, eperm].dot(bond_w)
        better = lab < best_lab
        equal = lab == best_lab
        best_bond = np.where(better, bond,
                             np.where(equal, np.minimum(best_bond, bond), best_bond))
        best_lab = np.where(better, lab, best_lab)
    return best_lab, best_bond


def rooted_key_of_one(k: int, labels: np.ndarray, bonds: np.ndarray) -> tuple[int, int]:
    """Rooted attributed key of a single canonical-slot structure (root slot 0)."""
    labels = np.asarray(labels, dtype=np.int64).reshape(1, k)
    bonds = np.asarray(bonds, dtype=np.int64).reshape(1, len(PAIRS[k]))
    adj = np.zeros((k, k), dtype=np.uint8)
    for e, (i, j) in enumerate(PAIRS[k]):
        if bonds[0, e] > 0:
            adj[i, j] = adj[j, i] = 1
    auts = rooted_automorphisms(adj)
    probe = {"k": np.asarray([k]), "n_aut": np.asarray([auts.shape[0]]),
             "aut_node": np.full((1, auts.shape[0], 5), -1, dtype=np.int8),
             "aut_pair": np.full((1, auts.shape[0], MAX_PAIRS), -1, dtype=np.int8)}
    for a in range(auts.shape[0]):
        probe["aut_node"][0, a, :k] = auts[a].astype(np.int8)
        for e, (i, j) in enumerate(PAIRS[k]):
            mapped = (int(auts[a, i]), int(auts[a, j]))
            probe["aut_pair"][0, a, e] = PAIRS[k].index((min(mapped), max(mapped)))
    lab, bond = attributed_rooted_keys(probe, 0, labels, bonds)
    return int(lab[0]), int(bond[0])


# ---------------------------------------------------------------------------
# instance store
# ---------------------------------------------------------------------------


class InstanceStore:
    """Per-split rooted instances, root counts and the atom-label lookup."""

    def __init__(self, cache: Mapping[str, np.ndarray], split: str) -> None:
        self.split = split
        self.inst_tpl = np.asarray(cache[f"{split}_inst_tpl"], dtype=np.int64)
        self.inst_root = np.asarray(cache[f"{split}_inst_root"], dtype=np.int64)
        self.inst_nodes = np.asarray(cache[f"{split}_inst_nodes"], dtype=np.int64)
        self.inst_bonds = np.asarray(cache[f"{split}_inst_bonds"], dtype=np.int64)
        self.root_counts = np.asarray(cache[f"{split}_root_counts"], dtype=np.int64)
        self.atom_label = np.asarray(cache[f"{split}_atom_label"], dtype=np.int64)
        self.atom_ptr = np.asarray(cache[f"{split}_atom_ptr"], dtype=np.int64)
        n_atoms = int(self.atom_ptr[-1])
        self.n_atoms = n_atoms
        order = np.argsort(self.inst_root, kind="stable")
        counts = np.bincount(self.inst_root[order], minlength=n_atoms).astype(np.int64)
        self.root_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.root_ids = order.astype(np.int64)
        if int(self.root_ptr[-1]) != int(self.inst_root.size):
            raise RuntimeError("root pointer does not cover every instance")
        if int(self.atom_label.size) != n_atoms:
            raise RuntimeError("atom label array does not match the atom count")

    def gather(self, roots: np.ndarray, n_templates: int) -> dict[str, np.ndarray]:
        roots = np.asarray(roots, dtype=np.int64)
        counts = self.root_ptr[roots + 1] - self.root_ptr[roots]
        total = int(counts.sum())
        starts = np.repeat(self.root_ptr[roots], counts)
        offsets = np.arange(total, dtype=np.int64) - np.repeat(
            np.cumsum(counts) - counts, counts)
        ids = self.root_ids[starts + offsets]
        tpl = self.inst_tpl[ids]
        order = np.argsort(tpl, kind="stable")
        ids = ids[order]
        tpl = tpl[order]
        bounds = np.searchsorted(tpl, np.arange(n_templates + 1))
        return {"ids": ids, "ptr": bounds}


def build_cache(template: Mapping[str, Any], train: Mapping[str, Any],
                valid: Mapping[str, Any], atom_label: Mapping[str, np.ndarray],
                template_lookup: Mapping[tuple[int, int], int]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    payload: dict[str, np.ndarray] = {}
    report: dict[str, Any] = {"splits": {}}
    for split, rec in (("train", train), ("valid", valid)):
        k = np.asarray(rec["k"], dtype=np.int64)
        code = np.asarray(rec["code"], dtype=np.int64)
        tpl = np.empty(k.size, dtype=np.int64)
        for i in range(k.size):
            tpl[i] = template_lookup.get((int(k[i]), int(code[i])), -1)
        unseen = tpl < 0
        n_unseen = int(unseen.sum())
        if split == "train" and n_unseen:
            raise RuntimeError("a Train instance has no discovered template")
        keep = ~unseen
        nodes = np.asarray(rec["nodes"], dtype=np.int64)[keep]
        bonds = np.asarray(rec["bonds"], dtype=np.int64)[keep]
        roots = np.asarray(rec["root"], dtype=np.int64)[keep]
        n_atoms = int(rec["atom_ptr"][-1])
        root_counts = np.zeros((n_atoms, len(C.K_SIZES)), dtype=np.int64)
        for j, kk in enumerate(C.K_SIZES):
            sel = keep & (k == int(kk))
            if np.any(sel):
                root_counts[:, j] = np.bincount(roots[sel], minlength=n_atoms)
        payload[f"{split}_inst_tpl"] = tpl[keep].astype(np.int16)
        payload[f"{split}_inst_root"] = roots.astype(np.int32)
        payload[f"{split}_inst_nodes"] = nodes.astype(np.int32)
        payload[f"{split}_inst_bonds"] = bonds.astype(np.int8)
        payload[f"{split}_root_counts"] = root_counts.astype(np.uint16)
        payload[f"{split}_atom_ptr"] = np.asarray(rec["atom_ptr"], dtype=np.int64)
        payload[f"{split}_atom_label"] = np.asarray(atom_label[split], dtype=np.int16)
        payload[f"{split}_inst_k"] = k[keep].astype(np.int8)
        report["splits"][split] = {
            "n_instances": int(keep.sum()),
            "n_instances_unseen_topology": n_unseen,
            "n_instances_per_k": {str(int(kk)): int(np.sum(keep & (k == kk)))
                                  for kk in C.K_SIZES},
            "n_atoms": n_atoms,
            "root_count_mean_per_k": {str(int(kk)): (float(root_counts[:, j].mean())
                                                     if n_atoms else 0.0)
                                      for j, kk in enumerate(C.K_SIZES)},
            "root_count_max_per_k": {str(int(kk)): (int(root_counts[:, j].max())
                                                   if n_atoms else 0)
                                     for j, kk in enumerate(C.K_SIZES)},
        }
    payload["template_k"] = np.asarray(template["k"], dtype=np.int8)
    payload["template_code"] = np.asarray(template["code"], dtype=np.int64)
    payload["template_n_edge"] = np.asarray(template["n_edge"], dtype=np.int8)
    payload["template_n_aut"] = np.asarray(template["n_aut"], dtype=np.int8)
    payload["template_edge_pair"] = np.asarray(template["edge_pair"], dtype=np.int8)
    payload["template_adj"] = np.asarray(template["adj"], dtype=np.uint8)
    payload["template_aut_node"] = np.asarray(template["aut_node"], dtype=np.int8)
    payload["template_aut_edge"] = np.asarray(template["aut_edge"], dtype=np.int8)
    payload["template_aut_pair"] = np.asarray(template["aut_pair"], dtype=np.int8)
    payload["template_train_count"] = np.asarray(template["train_instance_count"],
                                                 dtype=np.int64)
    payload["template_unique_keys"] = np.asarray(template["unique_keys"], dtype=np.int64)
    payload["schema"] = np.asarray(C.SCHEMA_SHARED)
    return payload, report


def root_scale(root_counts: np.ndarray) -> np.ndarray:
    """Frozen Train-only per-size scale s_k = max(1, sqrt(mean_v n_{v,k}^2))."""
    rc = np.asarray(root_counts, dtype=np.float64)
    return np.maximum(1.0, np.sqrt(np.mean(rc * rc, axis=0)))


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def init_parameters(template: Mapping[str, Any], *, rank: int = C.RANK,
                    seed: int = C.SEED) -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng([int(seed), 29])
    u, w, c = [], [], []
    for t in range(int(template["k"].size)):
        k = int(template["k"][t])
        e = int(template["n_edge"][t])
        u.append(rng.normal(0.0, 0.1, size=(k, rank, C.NODE_ATTR_DIM)).astype(np.float32))
        w.append(rng.normal(0.0, 0.1, size=(e, rank, C.BOND_DIM)).astype(np.float32))
        c.append(rng.normal(0.0, 0.1 / np.sqrt(rank),
                            size=(rank, C.K_RESPONSE)).astype(np.float32))
    return {"u": u, "w": w, "c": c}


def parameter_count(template: Mapping[str, Any], rank: int = C.RANK) -> int:
    total = C.K_RESPONSE
    for t in range(int(template["k"].size)):
        k = int(template["k"][t])
        e = int(template["n_edge"][t])
        total += k * rank * C.NODE_ATTR_DIM + e * rank * C.BOND_DIM + rank * C.K_RESPONSE
    return int(total)


def build_model(template: Mapping[str, Any], init: Mapping[str, Any], device,
                *, rank: int = C.RANK):
    import torch
    from torch import nn

    class SharedAll(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rank = int(rank)
            self.n_types = int(template["k"].size)
            self.u = nn.ParameterList([nn.Parameter(torch.as_tensor(x)) for x in init["u"]])
            self.w = nn.ParameterList([nn.Parameter(torch.as_tensor(x)) for x in init["w"]])
            self.c = nn.ParameterList([nn.Parameter(torch.as_tensor(x)) for x in init["c"]])
            self.bias = nn.Parameter(torch.zeros(C.K_RESPONSE, dtype=torch.float32))
            self.register_buffer("tpl_k", torch.as_tensor(template["k"], dtype=torch.long))
            self.register_buffer("tpl_n_edge", torch.as_tensor(template["n_edge"], dtype=torch.long))
            self.register_buffer("tpl_edge_pair", torch.as_tensor(template["edge_pair"], dtype=torch.long))
            self.register_buffer("tpl_n_aut", torch.as_tensor(template["n_aut"], dtype=torch.long))
            self.register_buffer("tpl_aut_node", torch.as_tensor(template["aut_node"], dtype=torch.long))
            self.register_buffer("tpl_aut_edge", torch.as_tensor(template["aut_edge"], dtype=torch.long))
            lab = np.arange(C.NODE_BASE, dtype=np.int64)
            self.register_buffer("idx_type", torch.as_tensor(lab // 36, dtype=torch.long))
            self.register_buffer("idx_charge", torch.as_tensor((lab // 6) % 6, dtype=torch.long))
            self.register_buffer("idx_h", torch.as_tensor(lab % 6, dtype=torch.long))

        def node_table(self, t: int):
            k = int(self.tpl_k[t].item())
            u = self.u[t]
            types = u[:, :, 0:C.ATOM_TYPE_DIM]
            charge = u[:, :, C.ATOM_TYPE_DIM:C.ATOM_TYPE_DIM + C.CHARGE_DIM]
            hydro = u[:, :, C.ATOM_TYPE_DIM + C.CHARGE_DIM:]
            table = (types.index_select(2, self.idx_type)
                     + charge.index_select(2, self.idx_charge)
                     + hydro.index_select(2, self.idx_h))
            return table.reshape(k, -1) * C.NODE_ONE_HOT_SCALE

        def instance_response(self, t: int, labels, bonds):
            """Automorphism-averaged response of one template's instances."""
            import torch

            k = int(self.tpl_k[t].item())
            n_edge = int(self.tpl_n_edge[t].item())
            n_aut = int(self.tpl_n_aut[t].item())
            n = int(labels.shape[0])
            table = self.node_table(t)
            rank_index = torch.arange(self.rank, device=labels.device)
            out = None
            for a in range(n_aut):
                perm = self.tpl_aut_node[t, a, :k]
                lab = labels.index_select(1, perm)
                gidx = (rank_index * C.NODE_BASE).view(1, 1, -1) + lab.unsqueeze(-1)
                nl = torch.gather(table.unsqueeze(0).expand(n, -1, -1), 2, gidx)
                factor = (1.0 + nl).prod(dim=1)
                if n_edge:
                    eperm = self.tpl_aut_edge[t, a, :n_edge]
                    cls = bonds.index_select(1, eperm)
                    w = self.w[t].reshape(n_edge, -1)
                    eidx = (rank_index * C.BOND_DIM).view(1, 1, -1) + cls.unsqueeze(-1)
                    el = torch.gather(w.unsqueeze(0).expand(n, -1, -1), 2, eidx)
                    factor = factor * (1.0 + el).prod(dim=1)
                contrib = factor @ self.c[t]
                out = contrib if out is None else out + contrib
            return out / float(n_aut)

        def forward(self, batch):
            import torch

            out = torch.zeros((int(batch["roots"].shape[0]), C.K_RESPONSE),
                              dtype=torch.float32, device=self.bias.device)
            ptr = batch["ptr"]
            ids = batch["ids"]
            for t in range(self.n_types):
                lo, hi = int(ptr[t]), int(ptr[t + 1])
                if hi <= lo:
                    continue
                k = int(self.tpl_k[t].item())
                sel = ids[lo:hi]
                resp = self.instance_response(t, batch["labels"][lo:hi],
                                              batch["bonds"][lo:hi])
                root_pos = batch["pos_lookup"].index_select(0, batch["inst_root"][lo:hi])
                out.index_add_(0, root_pos,
                               resp * float(batch["inv_scale"][k - 1]))
            return out + self.bias

        def n_parameters(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

    model = SharedAll().to(device)
    return model


def make_batch(store: InstanceStore, roots: np.ndarray, n_templates: int,
               inv_scale: np.ndarray, device, n_atoms: int,
               pos_lookup: np.ndarray) -> dict[str, Any]:
    import torch

    roots = np.asarray(roots, dtype=np.int64)
    gathered = store.gather(roots, int(n_templates))
    ids = gathered["ids"]
    nodes = store.inst_nodes[ids]
    labels = store.atom_label[nodes]
    bonds = store.inst_bonds[ids]
    inst_root = store.inst_root[ids]
    pos_lookup[:] = -1
    pos_lookup[roots] = np.arange(roots.size, dtype=np.int64)
    return {
        "roots": torch.as_tensor(roots, dtype=torch.long, device=device),
        "ids": torch.as_tensor(ids, dtype=torch.long, device=device),
        "ptr": gathered["ptr"],
        "labels": torch.as_tensor(labels, dtype=torch.long, device=device),
        "bonds": torch.as_tensor(bonds, dtype=torch.long, device=device),
        "inst_root": torch.as_tensor(inst_root, dtype=torch.long, device=device),
        "pos_lookup": torch.as_tensor(pos_lookup, dtype=torch.long, device=device),
        "inv_scale": torch.as_tensor(inv_scale, dtype=torch.float32, device=device),
    }


def predict_atoms(model, store: InstanceStore, n_templates: int,
                  inv_scale: np.ndarray, device, *, chunk: int = 16384) -> np.ndarray:
    """Standardised four-dim response for every atom of one split."""
    import torch

    n_atoms = int(store.n_atoms)
    out = np.zeros((n_atoms, C.K_RESPONSE), dtype=np.float32)
    pos_lookup = np.zeros(n_atoms, dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for start in range(0, n_atoms, int(chunk)):
            roots = np.arange(start, min(n_atoms, start + int(chunk)), dtype=np.int64)
            batch = make_batch(store, roots, n_templates, inv_scale, device,
                               n_atoms, pos_lookup)
            out[roots] = model(batch).detach().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def validate_instances(cache: Mapping[str, np.ndarray], graphs: Mapping[str, Sequence[Any]],
                       *, max_check: int | None = None) -> dict[str, Any]:
    """Verify induced topology, root distance, root slot and one-count-per-root."""
    tpl_k = np.asarray(cache["template_k"], dtype=np.int64)
    tpl_adj = np.asarray(cache["template_adj"], dtype=np.uint8)
    report: dict[str, Any] = {"splits": {}}
    for split in C.SPLITS:
        graph_list = graphs[split]
        atom_ptr = np.asarray(cache[f"{split}_atom_ptr"], dtype=np.int64)
        tpl = np.asarray(cache[f"{split}_inst_tpl"], dtype=np.int64)
        roots = np.asarray(cache[f"{split}_inst_root"], dtype=np.int64)
        nodes = np.asarray(cache[f"{split}_inst_nodes"], dtype=np.int64)
        bonds = np.asarray(cache[f"{split}_inst_bonds"], dtype=np.int64)
        n = int(tpl.size)
        take = np.arange(n) if max_check is None else np.linspace(
            0, n - 1, num=min(int(max_check), n)).astype(np.int64)
        rows = np.searchsorted(atom_ptr, roots[take], side="right") - 1
        bad_topology = 0
        bad_distance = 0
        bad_root = 0
        for i, row in zip(take.tolist(), rows.tolist()):
            graph = graph_list[int(row)]
            k = int(tpl_k[tpl[i]])
            atoms = nodes[i, :k]
            local = atoms - int(atom_ptr[row])
            if int(roots[i]) != int(atoms[0]):
                bad_root += 1
            adj = graph.adjacency()
            sub = adj[np.ix_(local, local)] > 0
            nbr = graph.neighbour_lists()
            dist = C.SG.graph_distance(nbr, int(local[0]))
            if int(dist[local].max()) > 2:
                bad_distance += 1
            expected = np.zeros((k, k), dtype=bool)
            for e in range(len(PAIRS[k])):
                if tpl_adj[tpl[i], e]:
                    a, b = PAIRS[k][e]
                    expected[a, b] = expected[b, a] = True
            if not np.array_equal(sub, expected):
                bad_topology += 1
            if k > 1:
                for e, (a, b) in enumerate(PAIRS[k]):
                    want = int(adj[local[a], local[b]])
                    if int(bonds[i, e]) != want:
                        bad_topology += 1
                        break
        # uniqueness of (node set, root)
        keys = set()
        dup = 0
        for i in range(n):
            k = int(tpl_k[tpl[i]])
            key = (tuple(sorted(nodes[i, :k].tolist())), int(roots[i]))
            if key in keys:
                dup += 1
            keys.add(key)
        report["splits"][split] = {
            "n_instances": n, "n_checked": int(take.size),
            "bad_induced_topology": int(bad_topology),
            "bad_root_distance": int(bad_distance),
            "bad_root_slot": int(bad_root),
            "duplicate_rooted_node_sets": int(dup),
            "passes": bool(bad_topology == 0 and bad_distance == 0
                           and bad_root == 0 and dup == 0),
        }
    report["passes"] = bool(all(v["passes"] for v in report["splits"].values()))
    return report


# ---------------------------------------------------------------------------
# preparation entry point
# ---------------------------------------------------------------------------


def prepare(teacher_cache: Mapping[str, np.ndarray]) -> dict[str, Any]:
    import srr_dict as SD

    t0 = time.perf_counter()
    data = C.raw_data()
    srr, _ = C.load_srr_cache()
    graphs = {split: C.SG.all_graphs(data, split) for split in C.SPLITS}
    enum = {split: enumerate_split(graphs[split]) for split in C.SPLITS}
    for split in C.SPLITS:
        ptr = np.asarray(data["raw"][split]["atom_ptr"], dtype=np.int64)
        if not np.array_equal(ptr, enum[split]["atom_ptr"]):
            raise RuntimeError(f"{split}: enumerated atom pointer mismatch")
    template = build_templates(enum["train"]["k"], enum["train"]["code"])
    lookup = {(int(k), int(c)): t for t, (k, c) in
              enumerate(template["unique_keys"].tolist())}
    labels_split = {split: C.SG.encode_node_label(
        data["raw"][split]["atom_class"], data["raw"][split]["atom_charge"],
        data["raw"][split]["atom_h"]) for split in C.SPLITS}
    payload, report = build_cache(template, enum["train"], enum["valid"],
                                  labels_split, lookup)
    scale = root_scale(payload["train_root_counts"])
    payload["scale"] = scale.astype(np.float64)
    # ---- exact attributed rooted type accounting -------------------------
    offs = C.global_offsets(srr)
    labels_global = np.concatenate([labels_split[split] for split in C.SPLITS])
    tpl_k = template["k"]
    inst_tpl = np.asarray(payload["train_inst_tpl"], dtype=np.int64)
    inst_nodes = np.asarray(payload["train_inst_nodes"], dtype=np.int64)
    inst_bonds = np.asarray(payload["train_inst_bonds"], dtype=np.int64)
    distinct_by_k: dict[int, int] = {k: 0 for k in C.K_SIZES}
    covered_by_k: dict[int, int] = {k: 0 for k in C.K_SIZES}
    dictionary, _ = SD.load()
    dict_keys: dict[int, set[tuple[int, int]]] = {k: set() for k in C.K_SIZES}
    for t in range(dictionary.n_types):
        k = int(dictionary.k[t])
        structure = C.SE.encode_structure(int(dictionary.node_code[t]),
                                          int(dictionary.edge_code[t]), k)
        loc = structure["edge_matrix"].astype(np.int64)
        adj = loc > 0
        for slot in range(k):
            if int(dictionary.slot_role[t, slot]) < 0:
                continue
            _, perms = canonical_rooted_topology(adj[None], slot)
            idx = np.zeros((1, 1, 1), dtype=np.int64)
            canon = loc[None][idx, perms[:, :, None], perms[:, None, :]]
            if PAIRS[k]:
                bond = np.stack([canon[:, i, j] for i, j in PAIRS[k]], axis=1)
            else:
                bond = np.zeros((1, 0), dtype=np.int64)
            lab = structure["node_labels"][perms]
            dict_keys[k].add(rooted_key_of_one(k, lab[0], bond[0]))
    for t in range(int(tpl_k.size)):
        k = int(tpl_k[t])
        sel = np.flatnonzero(inst_tpl == t)
        if sel.size == 0:
            continue
        lab = labels_global[inst_nodes[sel] + int(offs["train"])]
        lab_key, bond_key = attributed_rooted_keys(template, t, lab, inst_bonds[sel])
        uniq = set(zip(lab_key.tolist(), bond_key.tolist()))
        distinct_by_k[k] += len(uniq)
        covered_by_k[k] += len(uniq & dict_keys[k])
    # old dictionary rooted instance counts (per eligible role = per X entry)
    role_k = np.asarray(dictionary.role_k, dtype=np.int64)
    cols = np.asarray(srr["train_x_csr_col"], dtype=np.int64)
    vals = np.asarray(srr["train_x_csr_val"], dtype=np.int64)
    old_counts = {k: int(vals[role_k[cols] == int(k)].sum()) for k in C.K_SIZES}
    new_report: dict[str, Any] = {}
    for k in C.K_SIZES:
        n_inst = int(np.sum(np.asarray(payload["train_inst_k"]) == k))
        new_report[str(k)] = {
            "rooted_instances_this_round": n_inst,
            "rooted_instances_old_dictionary": int(old_counts[k]),
            "distinct_rooted_attribute_types": int(distinct_by_k[k]),
            "distinct_types_covered_by_old_dictionary": int(covered_by_k[k]),
            "distinct_new_rooted_attribute_types": int(distinct_by_k[k] - covered_by_k[k]),
        }
    path = C.DATA / "shared_all_v1.npz"
    C.atomic_write_npz(path, payload)
    checks = validate_instances(payload, graphs, max_check=4000)
    out = {
        "schema": C.SCHEMA_SHARED, "round": C.ROUND_ID, "test_accessed": False,
        "created_at": C.utcnow(), "git": C.git_state(),
        "radius": 2, "rank": C.RANK, "k_sizes": list(C.K_SIZES),
        "n_templates": int(template["k"].size),
        "templates_by_size": {str(k): int(np.sum(template["k"] == k)) for k in C.K_SIZES},
        "max_automorphisms": int(template["max_aut"]),
        "n_parameters": parameter_count(template),
        "template_parameters": {
            "rank": C.RANK, "node_one_hot_scale": float(C.NODE_ONE_HOT_SCALE),
            "atom_type_dims": C.ATOM_TYPE_DIM, "charge_dims": C.CHARGE_DIM,
            "hydrogen_dims": C.H_DIM, "bond_dims": C.BOND_DIM,
            "u_init": "N(0, 0.1)", "w_init": "N(0, 0.1)",
            "c_init": "N(0, 0.1/sqrt(16))", "bias_init": "zeros"},
        "enumeration_seconds": {split: float(enum[split]["seconds"]) for split in C.SPLITS},
        "instances": report,
        "scale_s_k": {str(k): float(scale[i]) for i, k in enumerate(C.K_SIZES)},
        "new_instances_vs_dictionary": new_report,
        "checks": checks,
        "cache": {"path": C.relative(path),
                  "sha256": C.sha256_file(path)},
        "seconds": time.perf_counter() - t0,
    }
    C.write_json(C.ANALYSIS / "shared_all.json", out)
    C.log(f"shared-all: {out['n_templates']} rooted topology templates, "
          f"{out['n_parameters']} parameters, "
          f"{report['splits']['train']['n_instances']} Train instances, "
          f"checks={checks['passes']}")
    if not checks["passes"]:
        raise RuntimeError("SHARED-ALL instance checks failed")
    return out


def load_cache() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = C.DATA / "shared_all_v1.npz"
    meta = C.read_json(C.ANALYSIS / "shared_all.json")
    if C.sha256_file(path) != meta["cache"]["sha256"]:
        raise RuntimeError("shared-all cache hash mismatch")
    with np.load(path, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in handle.files}
    if str(cache["schema"]) != C.SCHEMA_SHARED:
        raise RuntimeError("shared-all cache schema mismatch")
    return cache, meta


def template_from_cache(cache: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {
        "k": np.asarray(cache["template_k"], dtype=np.int8),
        "code": np.asarray(cache["template_code"], dtype=np.int64),
        "n_edge": np.asarray(cache["template_n_edge"], dtype=np.int8),
        "n_aut": np.asarray(cache["template_n_aut"], dtype=np.int8),
        "edge_pair": np.asarray(cache["template_edge_pair"], dtype=np.int8),
        "adj": np.asarray(cache["template_adj"], dtype=np.uint8),
        "aut_node": np.asarray(cache["template_aut_node"], dtype=np.int8),
        "aut_edge": np.asarray(cache["template_aut_edge"], dtype=np.int8),
        "aut_pair": np.asarray(cache["template_aut_pair"], dtype=np.int8),
        "train_instance_count": np.asarray(cache["template_train_count"], dtype=np.int64),
        "unique_keys": np.asarray(cache["template_unique_keys"], dtype=np.int64),
        "n_types": int(np.asarray(cache["template_k"]).size),
    }


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train_shared(template: Mapping[str, Any], cache: Mapping[str, np.ndarray],
                 z_std: Mapping[str, np.ndarray], device, *,
                 epochs: int = C.EPOCHS, batch: int = C.ROOT_BATCH,
                 seed: int = C.SEED, log_every: int = 5) -> dict[str, Any]:
    """Frozen 30-epoch recipe on the shared low-rank multilinear slots."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    init = init_parameters(template, seed=seed)
    model = build_model(template, init, device)
    init_sha = C.sha256_state({name: value.detach().clone()
                               for name, value in model.state_dict().items()
                               if name in dict(model.named_parameters())})
    n_params = model.n_parameters()
    train_store = InstanceStore(cache, "train")
    valid_store = InstanceStore(cache, "valid")
    scale = np.asarray(cache["scale"], dtype=np.float64)
    inv_scale = (1.0 / scale).astype(np.float32)
    n_templates = int(template["k"].size)
    target = {split: np.asarray(z_std[split], dtype=np.float32) for split in C.SPLITS}
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(int(seed))
    n_train = int(train_store.n_atoms)
    pos_lookup = np.zeros(n_train, dtype=np.int64)
    curve: list[dict[str, Any]] = []
    for epoch in range(1, int(epochs) + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_train)
        grad_max = 0.0
        finite = True
        for start in range(0, n_train, int(batch)):
            chunk = order[start:start + int(batch)]
            batch_t = make_batch(train_store, chunk, n_templates, inv_scale, device,
                                 n_train, pos_lookup)
            yb = torch.as_tensor(target["train"][chunk], dtype=torch.float32,
                                 device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch_t)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not torch.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        pred_train = predict_atoms(model, train_store, n_templates, inv_scale, device)
        pred_valid = predict_atoms(model, valid_store, n_templates, inv_scale, device)
        mse_train = float(np.mean((pred_train - target["train"]) ** 2))
        mse_valid = float(np.mean((pred_valid - target["valid"]) ** 2))
        curve.append({"epoch": epoch, "train_mse_std": mse_train,
                      "valid_mse_std": mse_valid, "grad_norm_max": grad_max,
                      "finite": bool(finite and np.isfinite([mse_train, mse_valid]).all()),
                      "epoch_seconds": time.perf_counter() - t_epoch})
        if not curve[-1]["finite"]:
            raise RuntimeError("SHARED-ALL produced a non-finite value")
        if log_every and (epoch % log_every == 0 or epoch == 1):
            C.log(f"SHARED-ALL s{seed}: epoch {epoch} train {mse_train:.5f} "
                  f"valid {mse_valid:.5f} {curve[-1]['epoch_seconds']:.2f}s")
    final_sha = C.sha256_state({name: value.detach().clone()
                                for name, value in model.state_dict().items()
                                if name in dict(model.named_parameters())})
    pred_train = predict_atoms(model, train_store, n_templates, inv_scale, device)
    pred_valid = predict_atoms(model, valid_store, n_templates, inv_scale, device)
    out = {
        "arm": "SHARED-ALL", "seed": int(seed), "epochs": int(epochs),
        "batch": int(batch), "lr": C.LR, "weight_decay": C.WEIGHT_DECAY,
        "grad_clip": C.GRAD_CLIP, "rank": C.RANK, "n_parameters": n_params,
        "n_templates": n_templates, "curve": curve,
        "seconds": time.perf_counter() - t0,
        "init_sha256": init_sha, "final_sha256": final_sha,
        "parameters_changed": bool(init_sha != final_sha),
        "grad_norm_max": float(max(r["grad_norm_max"] for r in curve)),
        "finite": bool(all(r["finite"] for r in curve)),
        "final": {"epoch": curve[-1]["epoch"],
                  "train_mse_std": curve[-1]["train_mse_std"],
                  "valid_mse_std": curve[-1]["valid_mse_std"]},
        "pred_train_std": pred_train, "pred_valid_std": pred_valid,
        "state": {name: value.detach().cpu().numpy()
                  for name, value in model.state_dict().items()
                  if name in dict(model.named_parameters())},
        "scale_s_k": scale.tolist(),
    }
    return out
