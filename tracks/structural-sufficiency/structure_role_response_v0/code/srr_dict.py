"""Data-driven real structural dictionary, frozen after Train-only discovery.

Rules (PROTOCOL section 3):

* enumerate every connected induced 1..5-node subgraph of every Train molecule;
* document frequency = number of distinct Train molecules containing the type;
* single-node: all Train types;
* k=2..5: document frequency >= 10, document frequency descending then
  canonical key ascending, at most 128 per size, at most 512 non-single total;
* the Valid split never adds or reorders a dictionary entry.

A structural role is an exact node-automorphism orbit of a dictionary type.  A
role is response-eligible iff every node of the orbit is at internal graph
distance <= 2 from the role root.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

import srr_common as C
import srr_enum as E
import srr_graph as G


@dataclass
class Dictionary:
    k: np.ndarray                    # (T,) int8
    node_code: np.ndarray            # (T,) int64
    edge_code: np.ndarray            # (T,) int64
    doc_freq: np.ndarray             # (T,) int32
    occ_freq: np.ndarray             # (T,) int32
    source_row: np.ndarray           # (T,) int32, Train cache-local row
    source_nodes: np.ndarray         # (T, 5) int16, sorted, -1 padded
    source_canonical: np.ndarray     # (T, 5) int16, canonical slot -> source atom
    slot_orbit: np.ndarray           # (T, 5) int16, -1 for absent slots
    slot_role: np.ndarray            # (T, 5) int32, -1 = not response-eligible
    role_type: np.ndarray            # (P,) int32
    role_orbit: np.ndarray           # (P,) int16
    role_k: np.ndarray               # (P,) int8
    role_min_slot: np.ndarray        # (P,) int8
    role_ecc: np.ndarray             # (P,) int8
    role_occ_freq: np.ndarray        # (P,) int64 (filled during matching)
    content_sha256: str = ""
    role_sha256: str = ""

    @property
    def n_types(self) -> int:
        return int(self.k.size)

    @property
    def n_roles(self) -> int:
        return int(self.role_type.size)

    def type_info(self, type_id: int) -> dict[str, Any]:
        k = int(self.k[type_id])
        node_labels = E.decode_node_code(int(self.node_code[type_id]), k)
        edge_matrix = E.decode_edge_code(int(self.edge_code[type_id]), k)
        return {
            "type_id": int(type_id),
            "k": k,
            "node_labels": node_labels.tolist(),
            "node_categories": [node_label_text(int(x)) for x in node_labels],
            "edge_matrix": edge_matrix.tolist(),
            "doc_freq": int(self.doc_freq[type_id]),
            "occ_freq": int(self.occ_freq[type_id]),
            "source_row": int(self.source_row[type_id]),
            "source_nodes": [int(x) for x in self.source_nodes[type_id] if x >= 0],
            "source_canonical": [int(x) for x in self.source_canonical[type_id]
                                 if x >= 0],
            "slot_orbit": [int(x) for x in self.slot_orbit[type_id][:k]],
            "slot_role": [int(x) for x in self.slot_role[type_id][:k]],
            "eligible_roles": [int(x) for x in self.slot_role[type_id][:k] if x >= 0],
        }

    def role_info(self, role_id: int) -> dict[str, Any]:
        t = int(self.role_type[role_id])
        return {
            "role_id": int(role_id),
            "type_id": t,
            "orbit": int(self.role_orbit[role_id]),
            "k": int(self.role_k[role_id]),
            "min_slot": int(self.role_min_slot[role_id]),
            "eccentricity": int(self.role_ecc[role_id]),
            "occ_freq_train": int(self.role_occ_freq[role_id]),
        }


# ---------------------------------------------------------------------------
# readable labels (no chemical/task semantics are inferred)
# ---------------------------------------------------------------------------


def node_label_text(label: int) -> str:
    value = int(label)
    h = value % 6
    charge = (value // 6) % 6
    cls = value // 36
    return f"c{cls:02d}/q{charge}/h{h}"


def bond_text(label: int) -> str:
    if int(label) == 0:
        return "-"
    return f"b{int(label) - 1}"


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def _insert(types: list[dict[tuple[int, int], list[Any]]], k: int,
            keys: np.ndarray, counts: np.ndarray, first: np.ndarray,
            subsets: np.ndarray, canonical_nodes: np.ndarray, row: int) -> None:
    table = types[k - 1]
    for j in range(keys.shape[0]):
        key = (int(keys[j, 0]), int(keys[j, 1]))
        entry = table.get(key)
        if entry is None:
            entry = [0, 0, int(row),
                     tuple(int(x) for x in subsets[first[j]]),
                     tuple(int(x) for x in canonical_nodes[first[j]])]
            table[key] = entry
        entry[0] += 1
        entry[1] += int(counts[j])


def discover(train_graphs: Sequence[G.RawGraph], *,
             log_every: int = 500) -> dict[str, Any]:
    """Enumerate every Train instance and count document/occurrence frequency."""
    types: list[dict[tuple[int, int], list[Any]]] = [dict() for _ in range(5)]
    totals = {k: 0 for k in range(1, 6)}
    for row, graph in enumerate(train_graphs):
        nbr = graph.neighbour_lists()
        adj = graph.adjacency()
        for k in range(1, 6):
            subsets = E.connected_subsets(nbr, k, graph.n)
            if subsets.size == 0:
                continue
            out = E.canonicalize(subsets, graph.node_label, adj, k)
            keys = np.stack([out["node_code"], out["edge_code"]], axis=1)
            uniq, first, counts = np.unique(keys, axis=0, return_index=True,
                                            return_counts=True)
            _insert(types, k, uniq, counts, first, subsets,
                    out["canonical_nodes"], row)
            totals[k] += int(subsets.shape[0])
        if log_every and (row + 1) % log_every == 0:
            C.log(f"discovery {row + 1}/{len(train_graphs)} molecules; "
                  f"types {{k: count}} = " + ", ".join(
                      f"{k}:{len(types[k - 1])}" for k in range(1, 6)))
    C.log("discovery totals: " + ", ".join(f"{k}:{totals[k]}" for k in range(1, 6)))
    return {"types": types, "instance_totals": totals}


def select(discovered: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the frozen selection rule and build roles/registry."""
    types = discovered["types"]
    selected: list[dict[str, Any]] = []

    singles = sorted(types[0].items(), key=lambda kv: kv[0])
    for key, (doc, occ, row, nodes, canonical) in singles:
        selected.append({"k": 1, "key": key, "doc": doc, "occ": occ,
                         "source_row": row, "source_nodes": nodes,
                         "source_canonical": canonical})
    non_single_total = 0
    per_size_stats = []
    for k in (2, 3, 4, 5):
        candidates = [(key, rec) for key, rec in types[k - 1].items()
                      if rec[0] >= C.MIN_DOC_FREQ]
        candidates.sort(key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))
        keep = candidates[: C.MAX_PER_SIZE]
        non_single_total += len(keep)
        per_size_stats.append({
            "k": k,
            "n_discovered": len(types[k - 1]),
            "n_doc_ge_floor": len(candidates),
            "n_kept": len(keep),
            "floor": C.MIN_DOC_FREQ,
            "cap": C.MAX_PER_SIZE,
        })
        for key, (doc, occ, row, nodes, canonical) in keep:
            selected.append({"k": k, "key": key, "doc": doc, "occ": occ,
                             "source_row": row, "source_nodes": nodes,
                             "source_canonical": canonical})
    if non_single_total > C.MAX_NON_SINGLE:
        raise RuntimeError("non-single dictionary entries exceed the frozen cap")
    # A deterministic global order: size ascending, within size the selection
    # order already is (-doc, canonical key) for non-single, key order for
    # singles.
    n = len(selected)
    k = np.asarray([r["k"] for r in selected], dtype=np.int8)
    node_code = np.asarray([r["key"][0] for r in selected], dtype=np.int64)
    edge_code = np.asarray([r["key"][1] for r in selected], dtype=np.int64)
    doc = np.asarray([r["doc"] for r in selected], dtype=np.int32)
    occ = np.asarray([r["occ"] for r in selected], dtype=np.int32)
    source_row = np.asarray([r["source_row"] for r in selected], dtype=np.int32)
    source_nodes = np.full((n, 5), -1, dtype=np.int16)
    source_canonical = np.full((n, 5), -1, dtype=np.int16)
    for i, r in enumerate(selected):
        source_nodes[i, : len(r["source_nodes"])] = np.asarray(r["source_nodes"], dtype=np.int16)
        source_canonical[i, : len(r["source_canonical"])] = np.asarray(
            r["source_canonical"], dtype=np.int16)

    slot_orbit = np.full((n, 5), -1, dtype=np.int16)
    slot_role = np.full((n, 5), -1, dtype=np.int32)
    role_type: list[int] = []
    role_orbit: list[int] = []
    role_k: list[int] = []
    role_min: list[int] = []
    role_ecc: list[int] = []
    type_roles: list[list[dict[str, Any]]] = []
    structures: list[dict[str, Any]] = []
    for t in range(n):
        kk = int(k[t])
        structure = E.encode_structure(int(node_code[t]), int(edge_code[t]), kk)
        structures.append(structure)
        roles = E.role_table(structure["node_labels"], structure["edge_matrix"])
        type_roles.append(roles["orbits"])
        for orbit_row in roles["orbits"]:
            for slot in orbit_row["slots"]:
                slot_orbit[t, slot] = int(orbit_row["orbit"])
            if orbit_row["eligible"]:
                rid = len(role_type)
                role_type.append(t)
                role_orbit.append(int(orbit_row["orbit"]))
                role_k.append(kk)
                role_min.append(int(min(orbit_row["slots"])))
                role_ecc.append(int(orbit_row["eccentricity"]))
                for slot in orbit_row["slots"]:
                    if slot_role[t, slot] != -1:
                        raise RuntimeError("slot mapped to two response roles")
                    slot_role[t, slot] = rid
    role_type_a = np.asarray(role_type, dtype=np.int32)
    role_orbit_a = np.asarray(role_orbit, dtype=np.int16)
    role_k_a = np.asarray(role_k, dtype=np.int8)
    role_min_a = np.asarray(role_min, dtype=np.int8)
    role_ecc_a = np.asarray(role_ecc, dtype=np.int8)
    role_occ = np.zeros(role_type_a.size, dtype=np.int64)
    d = Dictionary(
        k=k, node_code=node_code, edge_code=edge_code, doc_freq=doc, occ_freq=occ,
        source_row=source_row, source_nodes=source_nodes,
        source_canonical=source_canonical,
        slot_orbit=slot_orbit, slot_role=slot_role,
        role_type=role_type_a, role_orbit=role_orbit_a, role_k=role_k_a,
        role_min_slot=role_min_a, role_ecc=role_ecc_a, role_occ_freq=role_occ,
    )
    d.content_sha256 = dictionary_content_hash(d)
    per_size_stats.insert(0, {"k": 1, "n_discovered": len(types[0]),
                              "n_doc_ge_floor": len(types[0]),
                              "n_kept": len(types[0]), "floor": 1, "cap": None})
    return {
        "dictionary": d,
        "selected": selected,
        "structures": structures,
        "type_roles": type_roles,
        "per_size": per_size_stats,
        "non_single_total": non_single_total,
    }


def dictionary_content_hash(d: Dictionary) -> str:
    payload = {
        "schema": C.SCHEMA_DICTIONARY,
        "k": d.k.tolist(),
        "node_code": d.node_code.tolist(),
        "edge_code": d.edge_code.tolist(),
        "doc_freq": d.doc_freq.tolist(),
        "occ_freq": d.occ_freq.tolist(),
        "source_row": d.source_row.tolist(),
        "source_nodes": d.source_nodes.tolist(),
        "slot_orbit": d.slot_orbit.tolist(),
        "slot_role": d.slot_role.tolist(),
        "role_type": d.role_type.tolist(),
        "role_orbit": d.role_orbit.tolist(),
        "role_min_slot": d.role_min_slot.tolist(),
        "role_ecc": d.role_ecc.tolist(),
    }
    return C.sha256_json(payload)


def role_registry_hash(d: Dictionary) -> str:
    return C.sha256_json({
        "role_type": d.role_type.tolist(),
        "role_orbit": d.role_orbit.tolist(),
        "role_k": d.role_k.tolist(),
        "role_min_slot": d.role_min_slot.tolist(),
        "role_ecc": d.role_ecc.tolist(),
        "slot_role": d.slot_role.tolist(),
    })


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------


def save(d: Dictionary, path: str | Any | None = None) -> dict[str, Any]:
    path = C.DATA / "dictionary_v1.npz" if path is None else path
    payload = {
        "schema": np.asarray(C.SCHEMA_DICTIONARY),
        "k": d.k,
        "node_code": d.node_code,
        "edge_code": d.edge_code,
        "doc_freq": d.doc_freq,
        "occ_freq": d.occ_freq,
        "source_row": d.source_row,
        "source_nodes": d.source_nodes,
        "source_canonical": d.source_canonical,
        "slot_orbit": d.slot_orbit,
        "slot_role": d.slot_role,
        "role_type": d.role_type,
        "role_orbit": d.role_orbit,
        "role_k": d.role_k,
        "role_min_slot": d.role_min_slot,
        "role_ecc": d.role_ecc,
        "role_occ_freq": d.role_occ_freq,
    }
    C.atomic_write_npz(path, payload)
    meta = {
        "path": str(path),
        "sha256": C.sha256_file(path),
        "content_sha256": d.content_sha256,
        "role_sha256": d.role_sha256,
        "n_types": d.n_types,
        "n_roles": d.n_roles,
        "types_by_size": {int(k): int(np.sum(d.k == k)) for k in C.DICT_SIZES},
        "eligible_roles_by_size": {int(k): int(np.sum(d.role_k == k)) for k in C.DICT_SIZES},
    }
    C.write_json(C.DATA / "dictionary_v1.json", meta)
    return meta


def load(path: str | Any | None = None) -> tuple[Dictionary, dict[str, Any]]:
    path = C.DATA / "dictionary_v1.npz" if path is None else path
    meta_path = C.DATA / "dictionary_v1.json"
    with np.load(path, allow_pickle=False) as handle:
        if str(handle["schema"]) != C.SCHEMA_DICTIONARY:
            raise RuntimeError("dictionary schema mismatch")
        d = Dictionary(
            k=np.asarray(handle["k"], dtype=np.int8),
            node_code=np.asarray(handle["node_code"], dtype=np.int64),
            edge_code=np.asarray(handle["edge_code"], dtype=np.int64),
            doc_freq=np.asarray(handle["doc_freq"], dtype=np.int32),
            occ_freq=np.asarray(handle["occ_freq"], dtype=np.int32),
            source_row=np.asarray(handle["source_row"], dtype=np.int32),
            source_nodes=np.asarray(handle["source_nodes"], dtype=np.int16),
            source_canonical=np.asarray(handle["source_canonical"], dtype=np.int16),
            slot_orbit=np.asarray(handle["slot_orbit"], dtype=np.int16),
            slot_role=np.asarray(handle["slot_role"], dtype=np.int32),
            role_type=np.asarray(handle["role_type"], dtype=np.int32),
            role_orbit=np.asarray(handle["role_orbit"], dtype=np.int16),
            role_k=np.asarray(handle["role_k"], dtype=np.int8),
            role_min_slot=np.asarray(handle["role_min_slot"], dtype=np.int8),
            role_ecc=np.asarray(handle["role_ecc"], dtype=np.int8),
            role_occ_freq=np.asarray(handle["role_occ_freq"], dtype=np.int64),
        )
    d.content_sha256 = dictionary_content_hash(d)
    d.role_sha256 = role_registry_hash(d)
    meta = C.read_json(meta_path) if meta_path.is_file() else {}
    if meta:
        if meta.get("sha256") != C.sha256_file(path):
            raise RuntimeError("dictionary file hash mismatch")
        if meta.get("content_sha256") != d.content_sha256:
            raise RuntimeError(f"dictionary content hash mismatch: "
                               f"meta {meta.get('content_sha256')} vs loaded {d.content_sha256}")
    return d, meta


# ---------------------------------------------------------------------------
# visualisation payload
# ---------------------------------------------------------------------------


def visualisation(d: Dictionary, per_size: int = 5) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in (2, 3, 4, 5):
        idx = np.where(d.k == k)[0]
        idx = idx[np.lexsort((d.edge_code[idx], d.node_code[idx], -d.doc_freq[idx]))]
        for t in idx[:per_size]:
            info = d.type_info(int(t))
            rows.append(info)
    return rows
