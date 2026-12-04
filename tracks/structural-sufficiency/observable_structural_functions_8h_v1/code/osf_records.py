"""Structural record enumeration: V, E, W, P5, T5.

Every record is an *instance of the input graph*, not a learned object.  The
role pairing of the historical enumerator is fixed here: for one ordered list of
mappings every mapping's own key is computed first, and only the mappings whose
own key equals the minimum are kept (the old code zipped an unordered set of
mappings with a differently ordered key list).

A P5/T5 record is kept per **node set**: a node set with several legal
attribute-preserving role mappings contributes one instance whose (weight,
weighted value) pair is the average over those mappings.  Symmetric W directions
are one instance as well.  Base weights are species-uniform: every present
species owns an equal total base weight, and inside a species instances are
uniform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

import osf_common as C

# template edges (frozen, identical to rspl-v0)
P5_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4))
T5_EDGES = ((0, 1), (0, 2), (0, 3), (3, 4))
TEMPLATES = {"P5": P5_EDGES, "T5": T5_EDGES}
ANCHOR_POS = {"P5": 2, "T5": 0}


# ---------------------------------------------------------------------------
# attribute keys (type level, exactly the rspl-v0 identity)
# ---------------------------------------------------------------------------


def type_key(g, mapping: Sequence[int], template: str) -> tuple[int, ...]:
    nodes = [int(x) for x in mapping]
    node_part = tuple(int(g.atom_cat[v, 0]) for v in nodes)
    edge_part = tuple(int(g.bond_cat[int(g.edge_bond[int(g.edge_index[nodes[a], nodes[b]])]), 0])
                      for a, b in TEMPLATES[template])
    return node_part + edge_part


def _induced_edge_count(g, nodes: Sequence[int]) -> int:
    nodes = list(nodes)
    count = 0
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            if g.adj[nodes[a], nodes[b]]:
                count += 1
    return count


def _dfs_order(template: str) -> list[tuple[int, int]]:
    """Assignment order: each new template position is reached over a template edge."""
    edges = TEMPLATES[template]
    adj: dict[int, list[int]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    order = [0]
    parent = {}
    seen = {0}
    cursor = 0
    while len(order) < 5:
        while cursor < len(order):
            u = order[cursor]
            for v in sorted(adj[u]):
                if v not in seen:
                    seen.add(v)
                    order.append(v)
                    parent[v] = u
            cursor += 1
    return [(p, parent[p]) for p in order[1:]]


_DFS_ORDER = {name: _dfs_order(name) for name in TEMPLATES}


def enumerate_template(g, template: str) -> list[dict[str, Any]]:
    """All induced template occurrences as ``{nodes, mappings, key}``.

    ``mappings`` holds every ordered mapping (template position -> node) of the
    node set that realises exactly the template edges and whose own key equals
    the minimum key of the node set.  The list is sorted by the mapping tuple.
    """
    wanted = len(TEMPLATES[template])
    order = _DFS_ORDER[template]
    found: dict[tuple[int, ...], set[tuple[int, ...]]] = {}

    def dfs(mapping: list[int], used: set[int], depth: int) -> None:
        if depth == len(order):
            if _induced_edge_count(g, mapping) != wanted:
                return
            nodes = tuple(sorted(mapping))
            found.setdefault(nodes, set()).add(tuple(mapping))
            return
        pos, parent = order[depth]
        for cand in g.nbrs[mapping[parent]].tolist():
            c = int(cand)
            if c in used:
                continue
            mapping.append(c)
            used.add(c)
            dfs(mapping, used, depth + 1)
            used.remove(c)
            mapping.pop()

    for v in range(g.n):
        dfs([v], {v}, 0)

    out: list[dict[str, Any]] = []
    for nodes, mappings in found.items():
        ordered = sorted(mappings)
        keys = [type_key(g, m, template) for m in ordered]
        best = min(keys)
        legal = tuple(m for m, k in zip(ordered, keys) if k == best)
        out.append({"nodes": nodes, "mappings": legal, "key": best,
                    "n_legal": len(legal)})
    out.sort(key=lambda r: r["nodes"])
    return out


# ---------------------------------------------------------------------------
# wedge (unordered neighbour pair with its centre)
# ---------------------------------------------------------------------------


@dataclass
class Wedge:
    centre: int
    end0: int
    end1: int
    bond0: int            # bond id centre--end0
    bond1: int            # bond id centre--end1


def enumerate_wedges(g) -> list[Wedge]:
    out: list[Wedge] = []
    for j in range(g.n):
        nb = g.nbrs[j].tolist()
        nb.sort()
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                i, k = int(nb[a]), int(nb[b])
                out.append(Wedge(j, i, k,
                                 int(g.edge_bond[int(g.edge_index[i, j])]),
                                 int(g.edge_bond[int(g.edge_index[j, k])])))
    return out


# ---------------------------------------------------------------------------
# record bundle of one graph
# ---------------------------------------------------------------------------


@dataclass
class PTInstance:
    """One P5/T5 instance: one node set, its legal mappings and their calls."""

    anchor: int
    calls: np.ndarray            # (n_legal, 2) rows into the wedge list
    mappings_nodes: tuple[tuple[int, ...], ...] = ()


@dataclass
class RecordBundle:
    gid: int
    n: int
    m: int
    #: species -> raw integer field block (n_records, F)
    fields: dict[str, np.ndarray]
    #: species -> anchor atom (context lookup) for V/E/W
    anchors: dict[str, np.ndarray]
    #: species -> uniform-within-species base weight per instance
    base: dict[str, np.ndarray]
    wedges: list[Wedge]
    wedge_group: np.ndarray      # (n_wedges,) 0 -> centre degree 2, 1 -> >=3
    wedge_anchor: np.ndarray
    wedge_base: np.ndarray
    pt: dict[str, list[PTInstance]]
    pt_base: dict[str, np.ndarray]
    pt_pairs: dict[str, dict[str, np.ndarray]]
    pt_rewire: dict[str, dict[str, np.ndarray]]
    pt_keys: dict[str, list[tuple]]
    present: tuple[str, ...]

    @property
    def n_wedges(self) -> int:
        return len(self.wedges)


def _atom_fields(g, v: int) -> np.ndarray:
    return np.asarray(g.atom_cat[v], dtype=np.int64)


def _bond_fields(g, b: int) -> np.ndarray:
    return np.asarray(g.bond_cat[b], dtype=np.int64)


def build_bundle(g, gid: int = -1) -> RecordBundle:
    n, m = g.n, g.m
    wedges = enumerate_wedges(g)
    deg = np.asarray([g.nbrs[v].size for v in range(n)], dtype=np.int64)
    wedge_group = np.asarray([0 if deg[w.centre] == 2 else 1 for w in wedges], dtype=np.int64)
    wedge_anchor = np.asarray([w.centre for w in wedges], dtype=np.int64)

    # --- V -------------------------------------------------------------
    v_fields = np.asarray(g.atom_cat, dtype=np.int64).reshape(n, -1)

    # --- E -------------------------------------------------------------
    if m:
        e_fields = np.concatenate([
            np.asarray(g.atom_cat, dtype=np.int64)[g.src],
            np.asarray(g.atom_cat, dtype=np.int64)[g.dst],
            np.asarray(g.bond_cat, dtype=np.int64)[g.edge_bond],
        ], axis=1)
        e_anchor = np.asarray(g.src, dtype=np.int64)
    else:
        e_fields = np.zeros((0, C.N_FIELDS["E"]), dtype=np.int64)
        e_anchor = np.zeros(0, dtype=np.int64)

    # --- W -------------------------------------------------------------
    if wedges:
        w_fields = np.concatenate([
            np.asarray(g.atom_cat, dtype=np.int64)[[w.end0 for w in wedges]],
            np.asarray(g.atom_cat, dtype=np.int64)[[w.centre for w in wedges]],
            np.asarray(g.atom_cat, dtype=np.int64)[[w.end1 for w in wedges]],
            np.asarray(g.bond_cat, dtype=np.int64)[[w.bond0 for w in wedges]],
            np.asarray(g.bond_cat, dtype=np.int64)[[w.bond1 for w in wedges]],
        ], axis=1)
    else:
        w_fields = np.zeros((0, C.N_FIELDS["W0"]), dtype=np.int64)

    # --- P5 / T5 -------------------------------------------------------
    pt_lists: dict[str, list[PTInstance]] = {}
    pt_keys: dict[str, list[tuple]] = {}
    wedge_index = {(w.centre, w.end0, w.end1): i for i, w in enumerate(wedges)}
    for template, call_spec in (("P5", C.P5_CALLS), ("T5", C.T5_CALLS)):
        occ = enumerate_template(g, template)
        instances: list[PTInstance] = []
        for item in occ:
            legal = []
            for mapping in item["mappings"]:
                row = []
                for a, b, c in call_spec:
                    ends = sorted((mapping[a], mapping[c]))
                    key = (mapping[b], ends[0], ends[1])
                    idx = wedge_index.get(key)
                    if idx is None:  # pragma: no cover - structural invariant
                        raise RuntimeError(f"{template} call {key} is not an enumerated wedge")
                    row.append(int(idx))
                legal.append(tuple(row))
            instances.append(PTInstance(int(item["mappings"][0][ANCHOR_POS[template]]),
                                       np.asarray(legal, dtype=np.int64),
                                       tuple(item["mappings"])))
        pt_lists[template] = instances
        pt_keys[template] = [tuple(int(x) for x in item["key"]) for item in occ]

    present: list[str] = []
    base: dict[str, np.ndarray] = {}
    n_v = n
    n_e_inst = m
    n_w0 = int(np.sum(wedge_group == 0))
    n_w1 = int(np.sum(wedge_group == 1))
    if n_v:
        present.append("V")
    if n_e_inst:
        present.append("E")
    if n_w0:
        present.append("W0")
    if n_w1:
        present.append("W1")
    if pt_lists["P5"]:
        present.append("P5")
    if pt_lists["T5"]:
        present.append("T5")
    share = 1.0 / len(present)
    inv = share
    base["V"] = np.full(n_v, inv / n_v)
    base["E"] = (np.full(2 * n_e_inst, inv / (2 * n_e_inst)) if n_e_inst
                 else np.zeros(0))
    base["W0"] = np.zeros(len(wedges))
    base["W1"] = np.zeros(len(wedges))
    if n_w0:
        base["W0"][wedge_group == 0] = inv / n_w0
    if n_w1:
        base["W1"][wedge_group == 1] = inv / n_w1
    pt_base: dict[str, np.ndarray] = {}
    pt_pairs: dict[str, dict[str, np.ndarray]] = {}
    pt_rewire: dict[str, dict[str, np.ndarray]] = {}
    rewire_spec = {"P5": C.P5_REWIRE, "T5": C.T5_REWIRE}
    for template in ("P5", "T5"):
        k = len(pt_lists[template])
        pt_base[template] = np.full(k, inv / k) if k else np.zeros(0)
        a_rows: list[int] = []
        b_rows: list[int] = []
        w_rows: list[float] = []
        ra_rows: list[int] = []
        rb_rows: list[int] = []
        rw_rows: list[float] = []
        for i, inst in enumerate(pt_lists[template]):
            n_legal = inst.calls.shape[0]
            for row in inst.calls.tolist():
                a_rows.append(row[0])
                b_rows.append(row[1])
                w_rows.append(float(inv / k / n_legal))
            if k:
                for mapping in inst.mappings_nodes:
                    for pair in rewire_spec[template]:
                        calls = []
                        for (p, q, r) in pair:
                            ends = sorted((mapping[p], mapping[r]))
                            calls.append(wedge_index[(mapping[q], ends[0], ends[1])])
                        ra_rows.append(calls[0])
                        rb_rows.append(calls[1])
                        rw_rows.append(float(inv / k / (2 * n_legal)))
        pt_pairs[template] = {
            "a": np.asarray(a_rows, dtype=np.int64),
            "b": np.asarray(b_rows, dtype=np.int64),
            "w": np.asarray(w_rows, dtype=np.float64),
        }
        pt_rewire[template] = {
            "a": np.asarray(ra_rows, dtype=np.int64),
            "b": np.asarray(rb_rows, dtype=np.int64),
            "w": np.asarray(rw_rows, dtype=np.float64),
        }

    return RecordBundle(
        gid=gid, n=n, m=m,
        fields={"V": v_fields, "E": e_fields, "W0": w_fields, "W1": w_fields},
        anchors={"V": np.arange(n, dtype=np.int64), "E": e_anchor,
                 "W0": wedge_anchor, "W1": wedge_anchor},
        base=base,
        wedges=wedges,
        wedge_group=wedge_group,
        wedge_anchor=wedge_anchor,
        wedge_base=np.zeros(len(wedges)),
        pt=pt_lists,
        pt_base=pt_base,
        pt_pairs=pt_pairs,
        pt_rewire=pt_rewire,
        pt_keys=pt_keys,
        present=tuple(present),
    )


# ---------------------------------------------------------------------------
# context features (raw, before fit statistics)
# ---------------------------------------------------------------------------


def context_raw(g, bundle: RecordBundle) -> dict[str, np.ndarray]:
    """Raw 10-d context vectors per (species, record).

    Graph-level: log(1+n_atoms), log(1+n_bonds).
    Anchor-level: log(1+deg(anchor)), fraction of atoms at distance exactly
    2, exactly 3, >=4 or unreachable from the anchor.
    Graph-level degree distribution: fraction of atoms with degree 1,2,3,>=4.
    """
    n = g.n
    deg = np.asarray([g.nbrs[v].size for v in range(n)], dtype=np.float64)
    total = max(n, 1)
    graph_part = np.asarray([
        np.log1p(n),
        np.log1p(g.m),
        float(np.sum(deg == 1) / total),
        float(np.sum(deg == 2) / total),
        float(np.sum(deg == 3) / total),
        float(np.sum(deg >= 4) / total),
    ], dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    dist = g.dist
    for species in ("V", "E", "W0", "W1"):
        anchors = bundle.anchors[species]
        if anchors.size == 0:
            out[species] = np.zeros((0, C.CONTEXT_DIM))
            continue
        rows = np.empty((anchors.size, C.CONTEXT_DIM), dtype=np.float64)
        for i, a in enumerate(anchors.tolist()):
            d = dist[a]
            reach = d >= 0
            d2 = float(np.sum(d == 2))
            d3 = float(np.sum(d == 3))
            far = float(np.sum(reach & (d >= 4)) + np.sum(~reach))
            rows[i, :2] = np.log1p(n), np.log1p(g.m)
            rows[i, 2] = np.log1p(deg[a])
            rows[i, 3] = d2 / total
            rows[i, 4] = d3 / total
            rows[i, 5] = far / total
            rows[i, 6:] = graph_part[2:]
        out[species] = rows
    # P/T records: own anchor
    for template in ("P5", "T5"):
        inst = bundle.pt[template]
        if not inst:
            out[template] = np.zeros((0, C.CONTEXT_DIM))
            continue
        anchors = np.asarray([x.anchor for x in inst], dtype=np.int64)
        rows = np.empty((anchors.size, C.CONTEXT_DIM), dtype=np.float64)
        for i, a in enumerate(anchors.tolist()):
            d = dist[a]
            reach = d >= 0
            rows[i, :2] = np.log1p(n), np.log1p(g.m)
            rows[i, 2] = np.log1p(deg[a])
            rows[i, 3] = float(np.sum(d == 2)) / total
            rows[i, 4] = float(np.sum(d == 3)) / total
            rows[i, 5] = float(np.sum(reach & (d >= 4)) + np.sum(~reach)) / total
            rows[i, 6:] = graph_part[2:]
        out[template] = rows
    return out


# ---------------------------------------------------------------------------
# role / key verification
# ---------------------------------------------------------------------------


def verify_bundle(g, bundle: RecordBundle, *, tol_edges: int = 4) -> dict[str, Any]:
    """Recompute node sets, keys, role sequences and automorphism counts."""
    problems: list[str] = []
    stats: dict[str, Any] = {}
    for template in ("P5", "T5"):
        occ = enumerate_template(g, template)
        if len(occ) != len(bundle.pt[template]):
            problems.append(f"{template}: instance count {len(occ)} != stored {len(bundle.pt[template])}")
        n_auto = 0
        for item, inst in zip(occ, bundle.pt[template]):
            if int(item["mappings"][0][ANCHOR_POS[template]]) != inst.anchor:
                problems.append(f"{template}: anchor mismatch on {item['nodes']}")
            keys = [type_key(g, m, template) for m in item["mappings"]]
            if len(set(keys)) != 1:
                problems.append(f"{template}: legal mappings have distinct keys {keys}")
            if item["key"] != min(keys):
                problems.append(f"{template}: stored key is not the minimum")
            n_auto += int(len(item["mappings"]) > 1)
            for row, mapping in enumerate(item["mappings"]):
                # distinct nodes, exact template edges, induced topology
                if len(set(mapping)) != 5:
                    problems.append(f"{template}: mapping repeats a node")
                n_edges = sum(1 for a, b in TEMPLATES[template] if g.adj[mapping[a], mapping[b]])
                if n_edges != len(TEMPLATES[template]):
                    problems.append(f"{template}: a template edge is missing")
                if _induced_edge_count(g, mapping) != len(TEMPLATES[template]):
                    problems.append(f"{template}: induced topology has extra edges")
                if row >= len(inst.calls):
                    problems.append(f"{template}: call row missing")
        stats[template] = {"instances": len(occ), "automorphic": int(n_auto)}
    # wedge list is the set of unordered neighbour pairs
    pairs = set()
    for j in range(g.n):
        nb = sorted(g.nbrs[j].tolist())
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                pairs.add((j, nb[a], nb[b]))
    stored = {(w.centre, w.end0, w.end1) for w in bundle.wedges}
    if pairs != stored:
        problems.append("wedge list is not the unordered neighbour-pair set")
    stats["wedges"] = len(stored)
    stats["problems"] = problems
    return stats


def brute_force_template(g, template: str) -> list[tuple[int, ...]]:
    """Independent O(n^5) check of the induced node sets."""
    import itertools

    out = []
    for nodes in itertools.combinations(range(g.n), 5):
        if _induced_edge_count(g, nodes) != len(TEMPLATES[template]):
            continue
        # is the induced graph isomorphic to the template?
        for perm in itertools.permutations(range(5)):
            mapping = [nodes[p] for p in perm]
            if all(g.adj[mapping[a], mapping[b]] for a, b in TEMPLATES[template]):
                out.append(tuple(sorted(nodes)))
                break
    return sorted(out)
