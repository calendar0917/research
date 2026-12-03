"""Real structural program definitions, binding enumeration and structure identity.

Pure CPU code shared by the real-data and synthetic phases.  Nothing here reads
a label; every function operates on raw graph attributes and connectivity.
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import rspl_common as C
import rspl_data as D


# ---------------------------------------------------------------------------
# template occurrence enumeration (section 5.1 / 5.2)
# ---------------------------------------------------------------------------


@dataclass
class Occurrence:
    """One five-node induced target structure."""

    template: str
    nodes: tuple[int, int, int, int, int]   # ascending real node ids (identity of the occurrence)
    mappings: tuple[tuple[int, int, int, int, int], ...]  # template position -> real node
    key: tuple[int, ...]

    def as_json(self) -> dict[str, Any]:
        return {
            "template": self.template,
            "nodes": list(self.nodes),
            "mappings": [list(m) for m in self.mappings],
            "canonical_key": list(self.key),
        }


def _template_order(template: str) -> list[tuple[int, int]]:
    """Order in which template positions are assigned (each new position via a template edge)."""
    edges = C.TEMPLATES[template]
    adjacency: dict[int, list[int]] = {}
    for a, b in edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    order = [0]
    parent: dict[int, int] = {}
    seen = {0}
    cursor = 0
    while len(order) < 5:
        while cursor < len(order):
            u = order[cursor]
            for v in sorted(adjacency[u]):
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    parent[v] = u
            cursor += 1
    return [(p, parent[p]) for p in order[1:]]


_TEMPLATE_ORDER = {name: _template_order(name) for name in C.TEMPLATES}


def _induced_bond_count(g: D.Graph, nodes: Sequence[int]) -> int:
    count = 0
    for a, b in itertools.combinations(nodes, 2):
        if g.adj[a, b]:
            count += 1
    return count


def _key_for_mapping(g: D.Graph, template: str, mapping: Sequence[int]) -> tuple[int, ...]:
    node_types = tuple(int(g.atom_type()[mapping[p]]) for p in range(5))
    edge_types = tuple(int(g.bond_type()[int(g.edge_bond[int(g.edge_index[mapping[a], mapping[b]])])])
                       for a, b in C.TEMPLATES[template])
    return node_types + edge_types


def enumerate_template(g: D.Graph, template: str) -> list[Occurrence]:
    """All occurrences of ``template`` as a real five-node induced subgraph."""
    if template not in C.TEMPLATES:
        raise ValueError(f"unknown template {template!r}")
    wanted_edges = len(C.TEMPLATES[template])
    found: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    order = _TEMPLATE_ORDER[template]

    def dfs(mapping: list[int], used: set[int], depth: int) -> None:
        if depth == len(order):
            if _induced_bond_count(g, mapping) != wanted_edges:
                return
            nodes = tuple(sorted(mapping))
            found.setdefault(nodes, set()).add(tuple(mapping))
            return
        pos, parent = order[depth]
        for cand in g.nbrs[mapping[parent]].tolist():
            if cand in used:
                continue
            mapping.append(int(cand))
            used.add(int(cand))
            dfs(mapping, used, depth + 1)
            used.remove(int(cand))
            mapping.pop()

    for v in range(g.n):
        dfs([v], {v}, 0)
    occurrences: list[Occurrence] = []
    for nodes, mappings in found.items():
        candidates = [_key_for_mapping(g, template, m) for m in mappings]
        key = min(candidates)
        canonical = tuple(m for m, k in zip(sorted(mappings), candidates) if k == key)
        occurrences.append(Occurrence(template, nodes, canonical, key))
    occurrences.sort(key=lambda o: o.nodes)
    return occurrences


def occurrence_counts(g: D.Graph, template: str) -> int:
    return len(enumerate_template(g, template))


# ---------------------------------------------------------------------------
# generic attribute/connectivity canonical key for small induced subgraphs
# ---------------------------------------------------------------------------

_PERMS = {k: list(itertools.permutations(range(k))) for k in (2, 3, 4)}


def subset_key(g: D.Graph, nodes: Sequence[int]) -> tuple[int, ...]:
    """Canonical key of a small induced subgraph (atom type + bond type + connectivity)."""
    nodes = tuple(int(v) for v in sorted(nodes))
    k = len(nodes)
    if k not in _PERMS:
        raise ValueError(f"subset_key only defined for sizes 2-4, got {k}")
    atom_type = g.atom_type()
    bond_type = g.bond_type()
    best: tuple[int, ...] | None = None
    for perm in _PERMS[k]:
        ordered = [nodes[p] for p in perm]
        node_part = tuple(int(atom_type[v]) for v in ordered)
        edge_part: list[int] = []
        for a in range(k):
            for b in range(a + 1, k):
                u, v = ordered[a], ordered[b]
                if g.adj[u, v]:
                    edge_part.append(int(bond_type[int(g.edge_bond[int(g.edge_index[u, v])])]))
                else:
                    edge_part.append(-1)
        key = node_part + tuple(edge_part)
        if best is None or key < best:
            best = key
    assert best is not None
    return (k,) + best


def connected_subsets(g: D.Graph, sizes: Sequence[int] = (2, 3, 4)) -> dict[int, list[tuple[int, ...]]]:
    """All connected induced subsets of the requested sizes, each exactly once."""
    sizes = tuple(sorted(set(int(s) for s in sizes)))
    max_size = max(sizes)
    out: dict[int, list[tuple[int, ...]]] = {s: [] for s in sizes}
    visited: set[frozenset[int]] = set()
    stack: list[frozenset[int]] = [frozenset([v]) for v in range(g.n)]
    for s in stack:
        visited.add(s)
    while stack:
        current = stack.pop()
        k = len(current)
        if k in out:
            out[k].append(tuple(sorted(current)))
        if k == max_size:
            continue
        for v in current:
            for u in g.nbrs[v].tolist():
                if u in current:
                    continue
                nxt = current | {u}
                if nxt in visited:
                    continue
                visited.add(nxt)
                stack.append(nxt)
    return out


def graph_substructure_keys(g: D.Graph, sizes: Sequence[int] = (2, 3, 4)) -> set[tuple[int, ...]]:
    subsets = connected_subsets(g, sizes)
    keys: set[tuple[int, ...]] = set()
    for k, items in subsets.items():
        for nodes in items:
            keys.add(subset_key(g, nodes))
    return keys


# ---------------------------------------------------------------------------
# abstract H structures (canonical key -> template + attributes)
# ---------------------------------------------------------------------------


def H_from_key(template: str, key: Sequence[int]) -> dict[str, Any]:
    edges = C.TEMPLATES[template]
    types = [int(x) for x in key[:5]]
    edge_types = [int(x) for x in key[5:]]
    return {
        "template": template,
        "types": types,
        "edge_types": edge_types,
        "edges": [list(e) for e in edges],
        "key": [int(x) for x in key],
        "canonical": f"{template}:{'-'.join(map(str, key))}",
    }


def H_substructure_keys(template: str, key: Sequence[int], sizes: Sequence[int] = (2, 3, 4)) -> list[tuple[int, ...]]:
    """Connected induced 2/3/4-node substructures of the abstract H (section 5.4)."""
    h = H_from_key(template, key)
    types = h["types"]
    edges = C.TEMPLATES[template]
    bond = {(a, b): t for (a, b), t in zip(edges, h["edge_types"])}
    adj = np.zeros((5, 5), bool)
    for a, b in edges:
        adj[a, b] = adj[b, a] = True
    out: list[tuple[int, ...]] = []
    for size in sizes:
        for subset in itertools.combinations(range(5), size):
            # connected?
            seen = {subset[0]}
            frontier = [subset[0]]
            while frontier:
                u = frontier.pop()
                for v in subset:
                    if v not in seen and adj[u, v]:
                        seen.add(v)
                        frontier.append(v)
            if len(seen) != size:
                continue
            best: tuple[int, ...] | None = None
            for perm in itertools.permutations(range(size)):
                ordered = [subset[p] for p in perm]
                node_part = tuple(int(types[v]) for v in ordered)
                edge_part: list[int] = []
                for a in range(size):
                    for b in range(a + 1, size):
                        u, v = ordered[a], ordered[b]
                        if adj[u, v]:
                            lo, hi = (u, v) if u < v else (v, u)
                            edge_part.append(int(bond[(lo, hi)]))
                        else:
                            edge_part.append(-1)
                cand = node_part + tuple(edge_part)
                if best is None or cand < best:
                    best = cand
            assert best is not None
            out.append((int(size),) + best)
    return sorted(set(out))


# ---------------------------------------------------------------------------
# structure index over graphs
# ---------------------------------------------------------------------------


def key_masks(graphs: Sequence[D.Graph], template: str) -> dict[tuple[int, ...], int]:
    """canonical key -> bitmask of graphs containing at least one occurrence."""
    masks: dict[tuple[int, ...], int] = {}
    for i, g in enumerate(graphs):
        seen: set[tuple[int, ...]] = set()
        for occ in enumerate_template(g, template):
            seen.add(occ.key)
        for key in seen:
            masks[key] = masks.get(key, 0) | (1 << i)
    return masks


def popcount(mask: int) -> int:
    return int(mask.bit_count())


def supports(mask: int) -> int:
    return popcount(mask)


def substructure_key_masks(graphs: Sequence[D.Graph], interest: Iterable[tuple[int, ...]]) -> dict[tuple[int, ...], int]:
    """For every interest key, the bitmask of graphs that contain it as an induced subgraph."""
    interest_set = set(interest)
    masks: dict[tuple[int, ...], int] = {key: 0 for key in interest_set}
    for i, g in enumerate(graphs):
        bit = 1 << i
        for key in graph_substructure_keys(g):
            if key in masks:
                masks[key] |= bit
    return masks


# ---------------------------------------------------------------------------
# candidate pool and deterministic beam search (section 5.3 / 5.4)
# ---------------------------------------------------------------------------


@dataclass
class Family:
    role: str
    template: str
    key: tuple[int, ...]
    mask: int
    exclusive_mask: int = 0
    exclusive_scaffolds: int = 0

    def as_json(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "template": self.template,
            "key": [int(x) for x in self.key],
            **H_from_key(self.template, self.key),
            "document_frequency": supports(self.mask),
            "exclusive_support": supports(self.exclusive_mask),
            "exclusive_scaffolds": int(self.exclusive_scaffolds),
        }


def candidate_pool(masks: Mapping[tuple[int, ...], int]) -> list[tuple[int, ...]]:
    rows = []
    for key, mask in masks.items():
        df = supports(mask)
        if C.MIN_DOC_FREQ <= df <= C.MAX_DOC_FREQ:
            rows.append((abs(df - C.TARGET_DOC_FREQ), key, df))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [key for _, key, _ in rows[: C.POOL_PER_TEMPLATE]]


def _scaffold_ids(scaffolds: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    order: dict[str, int] = {}
    vocab: list[str] = []
    ids = np.zeros(len(scaffolds), dtype=np.int64)
    for i, s in enumerate(scaffolds):
        if s not in order:
            order[s] = len(vocab)
            vocab.append(s)
        ids[i] = order[s]
    return ids, vocab


def _mask_graphs(mask: int, n: int) -> np.ndarray:
    raw = np.frombuffer(int(mask).to_bytes((n + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:n].astype(bool)


def exclusive_mask_of(family_mask: int, others: Sequence[int]) -> int:
    out = int(family_mask)
    for other in others:
        out &= ~int(other)
    return out


@dataclass
class BeamState:
    roles: tuple[str, ...]
    keys: tuple[tuple[int, ...], ...]
    masks: tuple[int, ...]
    exclusive: tuple[int, ...]
    exclusive_scaffolds: tuple[int, ...]
    source_mask: int

    def rank(self) -> tuple:
        min_scaf = min(self.exclusive_scaffolds)
        sum_scaf = sum(self.exclusive_scaffolds)
        return (-min_scaf, -sum_scaf, -popcount(self.source_mask), tuple(self.keys))


def _evaluate_state(roles: Sequence[str], keys: Sequence[tuple[int, ...]], masks: Sequence[int],
                    scaffold_ids: np.ndarray, n_graphs: int, full_mask: int,
                    substructure_masks: Mapping[tuple[int, ...], int]) -> BeamState | None:
    union = 0
    for m in masks:
        union |= m
    source = full_mask & ~union
    if popcount(source) < C.MIN_SOURCE_POOL:
        return None
    exclusive = []
    scaffold_counts = []
    for i, m in enumerate(masks):
        others = [m2 for j, m2 in enumerate(masks) if j != i]
        excl = exclusive_mask_of(m, others)
        sub = scaffold_ids[_mask_graphs(excl, n_graphs)]
        n_scaf = int(np.unique(sub).size)
        if n_scaf < C.MIN_EXCLUSIVE_SCAFFOLDS:
            return None
        exclusive.append(excl)
        scaffold_counts.append(n_scaf)
    # every selected H's connected induced 2/3/4-node substructures need >= 20 source graphs
    for role, key in zip(roles, keys):
        template = C.ROLE_TEMPLATE[role]
        for sub_key in H_substructure_keys(template, key):
            mask = substructure_masks.get(sub_key, 0)
            if popcount(mask & source) < C.MIN_SUBSTRUCTURE_SUPPORT:
                return None
    return BeamState(tuple(roles), tuple(keys), tuple(masks), tuple(exclusive),
                     tuple(scaffold_counts), source)


def beam_search(pools: Mapping[str, list[tuple[int, ...]]],
                masks: Mapping[str, Mapping[tuple[int, ...], int]],
                scaffold_ids: np.ndarray, n_graphs: int,
                substructure_masks: Mapping[tuple[int, ...], int]) -> tuple[list[Family], list[dict[str, Any]]]:
    """Deterministic width-16 beam over the fixed role order D1, D2, E1, E2."""
    full_mask = (1 << n_graphs) - 1
    states = [BeamState((), (), (), (), (), full_mask)]
    trace: list[dict[str, Any]] = []
    for level, role in enumerate(C.ROLE_ORDER):
        template = C.ROLE_TEMPLATE[role]
        expanded: list[BeamState] = []
        for state in states:
            for key in pools[template]:
                if key in state.keys:
                    continue
                masks_seq = list(state.masks) + [masks[template][key]]
                new_state = _evaluate_state(list(state.roles) + [role], list(state.keys) + [key],
                                            masks_seq, scaffold_ids, n_graphs, full_mask, substructure_masks)
                if new_state is not None:
                    expanded.append(new_state)
        expanded.sort(key=lambda s: s.rank())
        states = expanded[: C.BEAM_WIDTH]
        trace.append({
            "level": level + 1,
            "role": role,
            "template": template,
            "n_expansions": len(expanded),
            "kept": len(states),
            "best_rank": list(states[0].rank()) if states else None,
        })
        C.log(f"beam level {level + 1} ({role}): {len(expanded)} legal partial states, kept {len(states)}")
        if not states:
            raise RuntimeError("INSUFFICIENT_REAL_STRUCTURE_SUPPORT")
    best = states[0]
    families = [Family(role, C.ROLE_TEMPLATE[role], key, mask, excl, scaf)
                for role, key, mask, excl, scaf in zip(best.roles, best.keys, best.masks, best.exclusive, best.exclusive_scaffolds)]
    return families, trace


# ---------------------------------------------------------------------------
# support / query selection (section 5.5) and source split (5.6)
# ---------------------------------------------------------------------------


def _graph_sha(family: str, text: str) -> str:
    return hashlib.sha256(f"rspl-v0|{family}|{text}".encode()).hexdigest()


def select_support_query(graphs: Sequence[D.Graph], scaffolds: Sequence[str], canonical_smiles: Sequence[str],
                         exclusive_mask: int, family: str) -> dict[str, Any]:
    """One graph per scaffold, chosen by smallest SHA256, then first 64; 32 support / 32 query."""
    rows = _mask_graphs(exclusive_mask, len(graphs))
    best: dict[str, tuple[str, int]] = {}
    for i in np.flatnonzero(rows).tolist():
        h = _graph_sha(family, canonical_smiles[i])
        cur = best.get(scaffolds[i])
        if cur is None or (h, i) < cur:
            best[scaffolds[i]] = (h, i)
    chosen = sorted(best.values())
    chosen = chosen[: C.N_SUPPORT + C.N_QUERY]
    if len(chosen) < C.N_SUPPORT + C.N_QUERY:
        raise RuntimeError(f"{family}: only {len(chosen)} distinct scaffolds in the exclusive pool")
    support = [i for _, i in chosen[: C.N_SUPPORT]]
    query = [i for _, i in chosen[C.N_SUPPORT:]]
    return {
        "support": support,
        "query": query,
        "scaffold_sha256": {scaffolds[i]: _graph_sha(family, canonical_smiles[i]) for _, i in chosen},
    }


def source_split(scaffolds: Sequence[str], source_mask: int) -> dict[str, Any]:
    rows = np.flatnonzero(_mask_graphs(source_mask, len(scaffolds))).tolist()
    groups: dict[str, list[int]] = {}
    for i in rows:
        groups.setdefault(scaffolds[i], []).append(i)
    ordered = sorted(groups, key=lambda s: hashlib.sha256(f"rspl-v0|source|{s}".encode()).hexdigest())
    n_source = len(rows)
    target = int(np.ceil(0.10 * n_source))
    dev: list[int] = []
    dev_scaffolds: list[str] = []
    for s in ordered:
        if len(dev) >= target:
            break
        dev.extend(groups[s])
        dev_scaffolds.append(s)
    dev_set = set(dev)
    dev = sorted(dev)
    fit = [i for i in rows if i not in dev_set]
    return {
        "source_rows": sorted(rows),
        "source_dev_rows": dev,
        "source_fit_rows": fit,
        "source_dev_scaffolds": sorted(dev_scaffolds),
        "n_source": n_source,
        "n_dev": len(dev),
        "n_fit": len(fit),
    }


# ---------------------------------------------------------------------------
# program AST
# ---------------------------------------------------------------------------


def program_ast(candidate: str) -> dict[str, Any]:
    ast = {
        "program_id": candidate,
        "width": C.D,
        "shared_base": {
            "AtomMLP": "x_i -> Linear(atom_dim,128) -> SiLU -> Linear(128,64) = a_i",
            "EdgeMLP": "concat(a_i,a_j,e_ij) -> Linear(128+bond_dim,128) -> SiLU -> Linear(128,64) = P(i,j)",
        },
        "level1": {
            "name": "W",
            "binding": "i,j,k pairwise distinct; edge(i,j); edge(j,k); i-k may be bonded",
            "expression": "MLP_W(concat(P(i,j),P(j,k)))",
            "shared_parameters": True,
            "anchor": "j",
        },
        "level2": {
            "name": "B",
            "candidate": candidate,
            "shared_parameters": True,
            "anchor": "j",
        },
    }
    if candidate == "K-WW":
        ast["level2"].update({
            "binding": "i,j,k pairwise distinct; edge(i,j); edge(j,k) (same variables as W)",
            "expression": "MLP_B(concat(W(i,j,k),P(i,j)))",
            "structural_scope": "same as W",
        })
    elif candidate == "K-WL":
        ast["level2"].update({
            "binding": "i,j,k,l pairwise distinct; edge(i,j); edge(j,k); edge(k,l)",
            "expression": "MLP_B(concat(W(i,j,k),P(k,l)))",
            "structural_scope": "four-node walk (extends W along k->l)",
        })
    elif candidate == "K-WF":
        ast["level2"].update({
            "binding": "i,j,k,l pairwise distinct; edge(i,j); edge(j,k); edge(j,l)",
            "expression": "MLP_B(concat(W(i,j,k),P(j,l)))",
            "structural_scope": "four-node branch (extends W at anchor j)",
        })
    ast["reduction"] = {
        "E_v": "mean of P(i,v) over real in-edges",
        "A_v": "mean of W(i,j,k) with anchor j == v",
        "B_v": "mean of B(...,j,...) with anchor j == v",
        "empty": "exact 64-d zero",
    }
    ast["node_state"] = "LayerNorm(NodeMLP(concat(a_v,E_v,A_v,B_v,log1p(n_E),log1p(n_A),log1p(n_B))))"
    ast["graph_state"] = "one 2-head full-graph attention (distance bias) + one LayerNorm residual"
    ast["readout"] = "GraphMLP(concat(sum(u)/sqrt(N), mean(u), max(u), log1p(N)))"
    ast["call_graph"] = "AtomMLP/EdgeMLP -> W -> B -> node reduction -> attention -> GraphMLP"
    return ast
