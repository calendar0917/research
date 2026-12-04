"""Exact structural codec: greedy CODE-COVER plus an independent decoder.

Serialized object (LEB128 varints, one version byte):

    version
    N, n_instances, n_residual_nodes, n_residual_edges
    for each selected instance:
        dictionary type id
        canonical slot -> real atom id (k entries)
    residual nodes: (atom id, node category label)
    residual bonds: (u, v, bond class)

The decoder reads only the frozen dictionary and these bytes.  The cover is
chosen by the actual byte reduction of this format: adding an instance costs
its record, saves the node records of currently uncovered nodes and the bond
records of currently uncovered internal physical bonds, and includes the exact
header-length change.  Zero or negative gains are never accepted.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import srr_common as C
import srr_dict as D
import srr_graph as G
import srr_match as M

FORMAT_VERSION = 1


# ---------------------------------------------------------------------------
# byte-level helpers
# ---------------------------------------------------------------------------


def _header_size(n_atoms: int, n_inst: int, n_res_nodes: int, n_res_edges: int) -> int:
    return (1 + C.varint_size(n_atoms) + C.varint_size(n_inst)
            + C.varint_size(n_res_nodes) + C.varint_size(n_res_edges))


def _write_header(buffer: bytearray, n_atoms: int, n_inst: int,
                  n_res_nodes: int, n_res_edges: int) -> None:
    buffer.append(FORMAT_VERSION)
    C.varint_write(buffer, n_atoms)
    C.varint_write(buffer, n_inst)
    C.varint_write(buffer, n_res_nodes)
    C.varint_write(buffer, n_res_edges)


def _read_header(buffer: bytes) -> tuple[int, int, int, int, int]:
    if not buffer:
        raise ValueError("empty code")
    version = int(buffer[0])
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported code version {version}")
    offset = 1
    n_atoms, offset = C.varint_read(buffer, offset)
    n_inst, offset = C.varint_read(buffer, offset)
    n_res_nodes, offset = C.varint_read(buffer, offset)
    n_res_edges, offset = C.varint_read(buffer, offset)
    return version, n_atoms, n_inst, n_res_nodes, n_res_edges


def _node_record_size(node: int, label: int) -> int:
    return C.varint_size(node) + C.varint_size(label)


def _edge_record_size(u: int, v: int, bond: int) -> int:
    return C.varint_size(u) + C.varint_size(v) + C.varint_size(bond)


def _instance_record_size(type_id: int, nodes: Sequence[int]) -> int:
    return C.varint_size(type_id) + sum(C.varint_size(int(v)) for v in nodes)


# ---------------------------------------------------------------------------
# serialization / decoding
# ---------------------------------------------------------------------------


def serialize(n_atoms: int, node_label: np.ndarray,
              edges: Sequence[tuple[int, int, int]],
              instances: Sequence[tuple[int, Sequence[int]]]) -> bytes:
    """Serialize one code.  ``edges`` are currently uncovered residual bonds."""
    residual_nodes = [int(v) for v in range(n_atoms) if int(node_label[v]) >= 0]
    # callers pass node_label only for residual nodes; -1 marks covered
    buffer = bytearray()
    _write_header(buffer, n_atoms, len(instances), len(residual_nodes), len(edges))
    for type_id, nodes in instances:
        C.varint_write(buffer, int(type_id))
        for v in nodes:
            C.varint_write(buffer, int(v))
    for v in residual_nodes:
        C.varint_write(buffer, v)
        C.varint_write(buffer, int(node_label[v]))
    for u, v, bond in edges:
        C.varint_write(buffer, int(u))
        C.varint_write(buffer, int(v))
        C.varint_write(buffer, int(bond))
    return bytes(buffer)


def decode(dictionary: D.Dictionary, code: bytes) -> G.RawGraph:
    """Independent decoder: frozen dictionary + code only."""
    return decode_with_maps(dictionary, code)


def decode_with_maps(dictionary: D.Dictionary, code: bytes) -> G.RawGraph:
    """Decoder implementation with an explicit canonical map per instance."""
    _, n_atoms, n_inst, n_res_nodes, n_res_edges = _read_header(code)
    offset = 1 + C.varint_size(n_atoms) + C.varint_size(n_inst) \
        + C.varint_size(n_res_nodes) + C.varint_size(n_res_edges)
    labels = np.full(n_atoms, -1, dtype=np.int32)
    edges: dict[tuple[int, int], int] = {}
    for _ in range(n_inst):
        type_id, offset = C.varint_read(code, offset)
        if type_id < 0 or type_id >= dictionary.n_types:
            raise ValueError(f"type id {type_id} outside the frozen dictionary")
        k = int(dictionary.k[type_id])
        nodes = []
        for _slot in range(k):
            atom, offset = C.varint_read(code, offset)
            nodes.append(atom)
            if atom < 0 or atom >= n_atoms:
                raise ValueError(f"instance atom {atom} outside 0..{n_atoms - 1}")
        if len(set(nodes)) != k:
            raise ValueError("instance mapping is not injective")
        structure = D.E.encode_structure(int(dictionary.node_code[type_id]),
                                         int(dictionary.edge_code[type_id]), k)
        for slot, atom in enumerate(nodes):
            label = int(structure["node_labels"][slot])
            if labels[atom] >= 0 and int(labels[atom]) != label:
                raise ValueError("overlapping instances disagree on an atom label")
            labels[atom] = label
        mat = structure["edge_matrix"]
        for i in range(k):
            for j in range(i + 1, k):
                bond = int(mat[i, j])
                if bond == 0:
                    continue
                u, v = int(nodes[i]), int(nodes[j])
                if u > v:
                    u, v = v, u
                cls = bond - 1
                if (u, v) in edges and edges[(u, v)] != cls:
                    raise ValueError("overlapping instances disagree on a bond class")
                edges[(u, v)] = cls
    for _ in range(n_res_nodes):
        atom, offset = C.varint_read(code, offset)
        label, offset = C.varint_read(code, offset)
        if atom < 0 or atom >= n_atoms:
            raise ValueError("residual atom outside the graph")
        if labels[atom] >= 0:
            raise ValueError("residual node is already covered by an instance")
        if label < 0 or label > C.NODE_LABEL_MAX:
            raise ValueError("residual node label outside the vocabulary")
        labels[atom] = label
    for _ in range(n_res_edges):
        u, offset = C.varint_read(code, offset)
        v, offset = C.varint_read(code, offset)
        bond, offset = C.varint_read(code, offset)
        if not (0 <= u < v < n_atoms):
            raise ValueError("residual bond endpoints are not canonical")
        if bond < 0 or bond > C.BOND_CLASS_MAX:
            raise ValueError("residual bond class outside the vocabulary")
        if (u, v) in edges:
            raise ValueError("residual bond duplicates a dictionary bond")
        edges[(u, v)] = bond
    if offset != len(code):
        raise ValueError(f"trailing bytes in code: {len(code) - offset}")
    if np.any(labels < 0):
        missing = int(np.sum(labels < 0))
        raise ValueError(f"{missing} atoms have no label after decoding")
    e_u, e_v, e_c = [], [], []
    for (u, v), cls in sorted(edges.items()):
        e_u.append(u)
        e_v.append(v)
        e_c.append(cls)
    return G.RawGraph(
        n=n_atoms,
        node_label=labels,
        edge_u=np.asarray(e_u, dtype=np.int32),
        edge_v=np.asarray(e_v, dtype=np.int32),
        edge_label=np.asarray(e_c, dtype=np.uint8),
    )


# ---------------------------------------------------------------------------
# greedy cover
# ---------------------------------------------------------------------------


@dataclass
class CoverResult:
    selected: list[M.MatchedInstance]
    code: bytes
    baseline_bytes: int
    cover_bytes: int
    net_bytes: int
    n_res_nodes: int
    n_res_edges: int
    selected_by_size: dict[int, int]
    atom_covered_any: int
    atom_covered_nonsingle: int
    bond_covered_any: int
    bond_covered_nonsingle: int
    atom_covered_by_selected: int
    bond_covered_by_selected: int
    candidate_counts: dict[int, int]


def _candidate_data(dictionary: D.Dictionary, graph: G.RawGraph,
                    instances: Sequence[M.MatchedInstance]) -> list[dict[str, Any]]:
    edge_index = {(int(u), int(v)): i for i, (u, v) in enumerate(
        zip(graph.edge_u.tolist(), graph.edge_v.tolist()))}
    adj = graph.adjacency()
    out: list[dict[str, Any]] = []
    for order, inst in enumerate(instances):
        nodes = tuple(int(v) for v in inst.nodes)
        internal: list[int] = []
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                u, v = nodes[a], nodes[b]
                if adj[u, v]:
                    internal.append(edge_index[(min(u, v), max(u, v))])
        cost = _instance_record_size(inst.type_id, nodes)
        node_save = [_node_record_size(v, int(graph.node_label[v])) for v in nodes]
        edge_save = [_edge_record_size(int(graph.edge_u[e]), int(graph.edge_v[e]),
                                       int(graph.edge_label[e])) for e in internal]
        out.append({
            "order": order,
            "instance": inst,
            "nodes": nodes,
            "internal": internal,
            "cost": cost,
            "node_save": node_save,
            "edge_save": edge_save,
        })
    return out


def cover_graph(dictionary: D.Dictionary, graph: G.RawGraph,
                instances: Sequence[M.MatchedInstance]) -> CoverResult:
    n = graph.n
    m = graph.n_edges
    baseline = _header_size(n, 0, n, m) \
        + sum(_node_record_size(v, int(graph.node_label[v])) for v in range(n)) \
        + sum(_edge_record_size(int(u), int(v), int(c)) for u, v, c in
              zip(graph.edge_u.tolist(), graph.edge_v.tolist(), graph.edge_label.tolist()))
    candidates = _candidate_data(dictionary, graph, instances)
    node_cov = np.zeros(n, dtype=bool)
    edge_cov = np.zeros(m, dtype=bool)
    n_inst = 0
    n_res_nodes = n
    n_res_edges = m
    total_net = 0
    selected: list[M.MatchedInstance] = []
    selected_by_size: dict[int, int] = {}
    heap: list[tuple[int, int, int, int]] = []
    old_header = _header_size(n, 0, n, m)
    for cand in candidates:
        saved = sum(cand["node_save"]) + sum(cand["edge_save"])
        new_header = _header_size(n, 1, n - len(cand["nodes"]), m - len(cand["internal"]))
        net = saved + (new_header - old_header) - cand["cost"]
        if net > 0:
            t = cand["instance"].type_id
            heapq.heappush(heap, (-net, int(dictionary.node_code[t]),
                                  int(dictionary.edge_code[t]), cand["order"]))
    by_order = {cand["order"]: cand for cand in candidates}

    def current_gain(cand: Mapping[str, Any]) -> tuple[int, int, int]:
        new_nodes = [v for v in cand["nodes"] if not node_cov[v]]
        new_edges = [e for e in cand["internal"] if not edge_cov[e]]
        saved = sum(_node_record_size(v, int(graph.node_label[v])) for v in new_nodes) \
            + sum(_edge_record_size(int(graph.edge_u[e]), int(graph.edge_v[e]),
                                    int(graph.edge_label[e])) for e in new_edges)
        new_header = _header_size(n, n_inst + 1, n_res_nodes - len(new_nodes),
                                  n_res_edges - len(new_edges))
        old_header = _header_size(n, n_inst, n_res_nodes, n_res_edges)
        net = saved + (new_header - old_header) - cand["cost"]
        return int(net), len(new_nodes), len(new_edges)

    while heap:
        neg, node_key, edge_key, order = heapq.heappop(heap)
        cand = by_order[order]
        net, n_new_nodes, n_new_edges = current_gain(cand)
        if net <= 0:
            continue
        if heap and net < -heap[0][0]:
            heapq.heappush(heap, (-net, node_key, edge_key, order))
            continue
        # accept
        selected.append(cand["instance"])
        selected_by_size[cand["instance"].k] = selected_by_size.get(cand["instance"].k, 0) + 1
        for v in cand["nodes"]:
            node_cov[v] = True
        for e in cand["internal"]:
            edge_cov[e] = True
        n_inst += 1
        n_res_nodes -= n_new_nodes
        n_res_edges -= n_new_edges
        total_net += net

    # residual records
    residual_labels = np.full(n, -1, dtype=np.int32)
    for v in range(n):
        if not node_cov[v]:
            residual_labels[v] = int(graph.node_label[v])
    residual_edges = [(int(graph.edge_u[e]), int(graph.edge_v[e]), int(graph.edge_label[e]))
                      for e in range(m) if not edge_cov[e]]
    code = serialize(n, residual_labels, residual_edges,
                     [(inst.type_id, inst.nodes) for inst in selected])
    if len(code) != baseline - total_net:
        raise RuntimeError(f"codec byte accounting mismatch: {len(code)} vs "
                           f"{baseline} - {total_net}")
    # decoded graph is checked by the caller; coverage of all matches is
    # computed here for the report
    atom_any = np.zeros(n, bool)
    atom_nonsingle = np.zeros(n, bool)
    bond_any = np.zeros(m, bool)
    bond_nonsingle = np.zeros(m, bool)
    edge_index = {(int(u), int(v)): i for i, (u, v) in enumerate(
        zip(graph.edge_u.tolist(), graph.edge_v.tolist()))}
    adj = graph.adjacency()
    for inst in instances:
        nodes = inst.nodes
        for v in nodes:
            atom_any[v] = True
        if inst.k <= 1:
            continue
        for v in nodes:
            atom_nonsingle[v] = True
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                u, v = min(nodes[a], nodes[b]), max(nodes[a], nodes[b])
                if adj[u, v]:
                    idx = edge_index[(u, v)]
                    bond_any[idx] = True
                    bond_nonsingle[idx] = True
    atom_sel = np.zeros(n, bool)
    bond_sel = np.zeros(m, bool)
    for inst in selected:
        for v in inst.nodes:
            atom_sel[v] = True
        nodes = inst.nodes
        for a in range(len(nodes)):
            for b in range(a + 1, len(nodes)):
                u, v = min(nodes[a], nodes[b]), max(nodes[a], nodes[b])
                if adj[u, v]:
                    bond_sel[edge_index[(u, v)]] = True
    return CoverResult(
        selected=selected, code=code, baseline_bytes=baseline,
        cover_bytes=len(code), net_bytes=total_net,
        n_res_nodes=int(n_res_nodes), n_res_edges=int(n_res_edges),
        selected_by_size=selected_by_size,
        atom_covered_any=int(atom_any.sum()),
        atom_covered_nonsingle=int(atom_nonsingle.sum()),
        bond_covered_any=int(bond_any.sum()),
        bond_covered_nonsingle=int(bond_nonsingle.sum()),
        atom_covered_by_selected=int(atom_sel.sum()),
        bond_covered_by_selected=int(bond_sel.sum()),
        candidate_counts={k: sum(1 for c in candidates if c["instance"].k == k)
                          for k in range(1, 6)},
    )
