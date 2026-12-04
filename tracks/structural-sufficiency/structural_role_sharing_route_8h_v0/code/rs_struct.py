"""Real attributed 1-5 node structural roles, descriptors and sparse role counts.

All enumeration / canonicalisation / orbit logic is imported unchanged from
``structure_role_response_v0`` (SRR-v0).  This module only adds:

* Fit-only dictionary building for an arbitrary Fit row set (CORE rule or the
  untruncated ALL-SEEN rule);
* sparse role-count matrices (no dense P-wide input matrix);
* the fixed structural descriptor blocks of a role, the deterministic SVD
  basis ``D``, the matched (stratified) NULL permutation, the data-driven
  ``XPCA`` basis and the SLOT generator tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any, Mapping, Sequence

import numpy as np

import rs_common as C
import srr_dict as D
import srr_enum as E
import srr_graph as G
import srr_match as SM

N_CLASS = 16
N_CHARGE = 6
N_H = 6
NODE_FEAT = N_CLASS + N_CHARGE + N_H       # 28 component one-hots
N_BOND = 5
DIST_BUCKETS = 4                            # 0, 1, 2, >=3
PAIRS5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
DIST_PAIRS = [(a, b) for a in range(DIST_BUCKETS) for b in range(a, DIST_BUCKETS)]


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------


def load_raw(split: str) -> dict[str, Any]:
    """Load the isolated Train/Valid npz arrays (no Test key exists)."""
    path = C.ISOLATED_CACHE
    sha = C.sha256_file(path)
    if sha != C.ISOLATED_SHA256:
        raise ValueError(f"isolated cache sha mismatch: {sha}")
    with np.load(path, allow_pickle=False) as handle:
        keys = list(handle.files)
        bad = sorted(k for k in keys if "test" in k.lower())
        if bad:
            raise RuntimeError(f"isolated cache has test-like keys: {bad}")
        out = {
            "row_ids": np.asarray(handle[f"row_ids_{split}"], np.int64),
            "labels": np.asarray(handle[f"labels_{split}"], np.float32),
            "atom_ptr": np.asarray(handle[f"raw_{split}_atom_ptr"], np.int64),
            "edge_ptr": np.asarray(handle[f"raw_{split}_edge_ptr"], np.int64),
            "atom_class": np.asarray(handle[f"raw_{split}_atom_class"], np.uint8),
            "atom_charge": np.asarray(handle[f"raw_{split}_atom_charge"], np.uint8),
            "atom_h": np.asarray(handle[f"raw_{split}_atom_h"], np.uint8),
            "edge_u": np.asarray(handle[f"raw_{split}_edge_u"], np.int32),
            "edge_v": np.asarray(handle[f"raw_{split}_edge_v"], np.int32),
            "edge_class": np.asarray(handle[f"raw_{split}_edge_class"], np.uint8),
            "smiles": [str(x) for x in handle[f"raw_{split}_smiles"]],
            "sha256": sha,
        }
    return out


def graph_at(raw: Mapping[str, Any], row: int) -> G.RawGraph:
    """One RAW-whitelist graph with each physical bond stored once."""
    a0, a1 = int(raw["atom_ptr"][row]), int(raw["atom_ptr"][row + 1])
    e0, e1 = int(raw["edge_ptr"][row]), int(raw["edge_ptr"][row + 1])
    node = G.encode_node_label(raw["atom_class"][a0:a1], raw["atom_charge"][a0:a1],
                               raw["atom_h"][a0:a1])
    u = np.asarray(raw["edge_u"][e0:e1], np.int64)
    v = np.asarray(raw["edge_v"][e0:e1], np.int64)
    cls = np.asarray(raw["edge_class"][e0:e1], np.uint8)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    order = np.lexsort((cls, hi, lo))
    lo, hi, cls = lo[order], hi[order], cls[order]
    pairs = np.stack([lo, hi], axis=1)
    uniq, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    last = first + counts - 1
    if not np.array_equal(cls[first], cls[last]):
        raise ValueError("inconsistent directed bond records")
    lo_u = uniq[:, 0].astype(np.int64)
    hi_u = uniq[:, 1].astype(np.int64)
    cls_u = cls[first]
    order = np.lexsort((hi_u, lo_u))
    return G.RawGraph(
        n=a1 - a0,
        node_label=node,
        edge_u=lo_u[order].astype(np.int32),
        edge_v=hi_u[order].astype(np.int32),
        edge_label=cls_u[order],
        row_index=int(row),
        row_id=int(raw["row_ids"][row]),
        meta={"split": "train"},
    )


# ---------------------------------------------------------------------------
# exact enumeration cache (canonicalisation is the expensive step)
# ---------------------------------------------------------------------------


def enumerate_graph(graph: G.RawGraph) -> dict[int, dict[str, np.ndarray]]:
    nbr = graph.neighbour_lists()
    adj = graph.adjacency()
    out: dict[int, dict[str, np.ndarray]] = {}
    for k in C.DICT_SIZES:
        subsets = E.connected_subsets(nbr, k, graph.n)
        if subsets.size == 0:
            out[k] = {"nodes": np.zeros((0, k), np.int32),
                      "node_code": np.zeros(0, np.int64),
                      "edge_code": np.zeros(0, np.int64),
                      "n": np.asarray(0, np.int64)}
            continue
        can = E.canonicalize(subsets, graph.node_label, adj, k)
        out[k] = {"nodes": can["canonical_nodes"].astype(np.int32),
                  "node_code": np.asarray(can["node_code"], np.int64),
                  "edge_code": np.asarray(can["edge_code"], np.int64),
                  "n": np.asarray(subsets.shape[0], np.int64)}
    return out


# ---------------------------------------------------------------------------
# dictionary: CORE (SRR rule) and ALL-SEEN (no truncation)
# ---------------------------------------------------------------------------


def _roles_from_types(k: np.ndarray, node_code: np.ndarray, edge_code: np.ndarray,
                      doc_freq: np.ndarray, occ_freq: np.ndarray,
                      source_row: np.ndarray, source_nodes: np.ndarray,
                      source_canonical: np.ndarray) -> D.Dictionary:
    n = k.size
    slot_orbit = np.full((n, 5), -1, np.int16)
    slot_role = np.full((n, 5), -1, np.int32)
    role_type: list[int] = []
    role_orbit: list[int] = []
    role_k: list[int] = []
    role_min: list[int] = []
    role_ecc: list[int] = []
    for t in range(n):
        kk = int(k[t])
        structure = E.encode_structure(int(node_code[t]), int(edge_code[t]), kk)
        roles = E.role_table(structure["node_labels"], structure["edge_matrix"])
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
                        raise RuntimeError("slot mapped to two roles")
                    slot_role[t, slot] = rid
    d = D.Dictionary(
        k=k.astype(np.int8), node_code=node_code.astype(np.int64),
        edge_code=edge_code.astype(np.int64), doc_freq=doc_freq.astype(np.int32),
        occ_freq=occ_freq.astype(np.int32), source_row=source_row.astype(np.int32),
        source_nodes=source_nodes.astype(np.int16),
        source_canonical=source_canonical.astype(np.int16),
        slot_orbit=slot_orbit, slot_role=slot_role,
        role_type=np.asarray(role_type, np.int32),
        role_orbit=np.asarray(role_orbit, np.int16),
        role_k=np.asarray(role_k, np.int8),
        role_min_slot=np.asarray(role_min, np.int8),
        role_ecc=np.asarray(role_ecc, np.int8),
        role_occ_freq=np.zeros(len(role_type), np.int64),
    )
    d.content_sha256 = D.dictionary_content_hash(d)
    d.role_sha256 = D.role_registry_hash(d)
    return d


def discover_fit(fit_graphs: Sequence[G.RawGraph]) -> dict[str, Any]:
    return D.discover(fit_graphs, log_every=500)


def dictionary_from_discovered(discovered: Mapping[str, Any], mode: str
                               ) -> tuple[D.Dictionary, dict[str, Any]]:
    types = discovered["types"]
    per_size: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    if mode == "CORE":
        res = D.select(discovered)
        d = res["dictionary"]
        return d, {"mode": mode, "per_size": res["per_size"],
                   "n_types": int(d.n_types), "n_roles": int(d.n_roles),
                   "content_sha256": d.content_sha256, "role_sha256": d.role_sha256}
    if mode != "ALL":
        raise KeyError(mode)
    for k in C.DICT_SIZES:
        table = types[k - 1]
        if k == 1:
            items = sorted(table.items(), key=lambda kv: kv[0])
        else:
            items = sorted(table.items(), key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))
        per_size.append({"k": k, "n_discovered": len(table), "n_kept": len(items)})
        for key, (doc, occ, row, nodes, canonical) in items:
            selected.append({"k": k, "key": key, "doc": doc, "occ": occ,
                             "source_row": row, "source_nodes": nodes,
                             "source_canonical": canonical})
    n = len(selected)
    node_code = np.asarray([r["key"][0] for r in selected], np.int64)
    edge_code = np.asarray([r["key"][1] for r in selected], np.int64)
    kk = np.asarray([r["k"] for r in selected], np.int8)
    doc = np.asarray([r["doc"] for r in selected], np.int32)
    occ = np.asarray([r["occ"] for r in selected], np.int32)
    src_row = np.asarray([r["source_row"] for r in selected], np.int32)
    src_nodes = np.full((n, 5), -1, np.int16)
    src_canon = np.full((n, 5), -1, np.int16)
    for i, r in enumerate(selected):
        src_nodes[i, : len(r["source_nodes"])] = np.asarray(r["source_nodes"], np.int16)
        src_canon[i, : len(r["source_canonical"])] = np.asarray(r["source_canonical"], np.int16)
    d = _roles_from_types(kk, node_code, edge_code, doc, occ, src_row, src_nodes, src_canon)
    return d, {"mode": mode, "per_size": per_size,
               "n_types": int(d.n_types), "n_roles": int(d.n_roles),
               "content_sha256": d.content_sha256, "role_sha256": d.role_sha256}


def save_dictionary(d: D.Dictionary, info: Mapping[str, Any], path) -> dict[str, Any]:
    payload = {
        "k": d.k, "node_code": d.node_code, "edge_code": d.edge_code,
        "doc_freq": d.doc_freq, "occ_freq": d.occ_freq,
        "source_row": d.source_row, "source_nodes": d.source_nodes,
        "source_canonical": d.source_canonical,
        "slot_orbit": d.slot_orbit, "slot_role": d.slot_role,
        "role_type": d.role_type, "role_orbit": d.role_orbit,
        "role_k": d.role_k, "role_min_slot": d.role_min_slot,
        "role_ecc": d.role_ecc, "role_occ_freq": d.role_occ_freq,
    }
    C.atomic_write_npz(path, payload)
    meta = dict(info)
    meta["sha256"] = C.sha256_file(path)
    meta["path"] = str(path)
    return meta


def load_dictionary(path) -> D.Dictionary:
    with np.load(path, allow_pickle=False) as handle:
        d = D.Dictionary(
            k=np.asarray(handle["k"], np.int8),
            node_code=np.asarray(handle["node_code"], np.int64),
            edge_code=np.asarray(handle["edge_code"], np.int64),
            doc_freq=np.asarray(handle["doc_freq"], np.int32),
            occ_freq=np.asarray(handle["occ_freq"], np.int32),
            source_row=np.asarray(handle["source_row"], np.int32),
            source_nodes=np.asarray(handle["source_nodes"], np.int16),
            source_canonical=np.asarray(handle["source_canonical"], np.int16),
            slot_orbit=np.asarray(handle["slot_orbit"], np.int16),
            slot_role=np.asarray(handle["slot_role"], np.int32),
            role_type=np.asarray(handle["role_type"], np.int32),
            role_orbit=np.asarray(handle["role_orbit"], np.int16),
            role_k=np.asarray(handle["role_k"], np.int8),
            role_min_slot=np.asarray(handle["role_min_slot"], np.int8),
            role_ecc=np.asarray(handle["role_ecc"], np.int8),
            role_occ_freq=np.asarray(handle["role_occ_freq"], np.int64),
        )
    d.content_sha256 = D.dictionary_content_hash(d)
    d.role_sha256 = D.role_registry_hash(d)
    return d


# ---------------------------------------------------------------------------
# sparse role counts
# ---------------------------------------------------------------------------


@dataclass
class MatchOut:
    atom_ptr: np.ndarray
    x_ptr: np.ndarray
    x_idx: np.ndarray
    x_val: np.ndarray
    n_atoms: np.ndarray
    class_counts: dict[str, int]
    occ_freq: np.ndarray
    per_graph_class: np.ndarray      # (n_graphs, 3) instance counts core/trunc/never


def match_corpus(enums: Sequence[Mapping[int, Mapping[str, np.ndarray]]],
                 n_atoms: Sequence[int], d: D.Dictionary, *,
                 seen_keys: set[tuple[int, int]] | None = None,
                 core_keys: set[tuple[int, int]] | None = None) -> MatchOut:
    """Sparse per-atom role counts; classification never changes X."""
    index = SM.DictionaryIndex(d)
    p = int(d.n_roles)
    n_graphs = len(enums)
    atom_ptr = np.zeros(n_graphs + 1, np.int64)
    for i, n in enumerate(n_atoms):
        atom_ptr[i + 1] = atom_ptr[i] + int(n)
    ptr_all: list[np.ndarray] = [np.zeros(1, np.int64)]
    idx: list[np.ndarray] = []
    val: list[np.ndarray] = []
    occ = np.zeros(p, np.int64)
    per_graph_class = np.zeros((n_graphs, 3), np.int64)
    cls_total = {"CORE": 0, "TRUNC": 0, "NEVER": 0}
    for gi, (enum, n) in enumerate(zip(enums, n_atoms)):
        n = int(n)
        local_rows: list[np.ndarray] = []
        local_cols: list[np.ndarray] = []
        for k in C.DICT_SIZES:
            block = enum[k]
            m = int(block["n"])
            if m == 0:
                continue
            ids, hit = index.lookup(block["node_code"], block["edge_code"])
            if core_keys is not None:
                if k == 1:
                    per_graph_class[gi, 0] += m
                    cls_total["CORE"] += m
                else:
                    nc = int(block["node_code"].size)
                    core_n = trunc_n = never_n = 0
                    for j in range(nc):
                        key = (int(block["node_code"][j]), int(block["edge_code"][j]))
                        if key in core_keys:
                            core_n += 1
                        elif key in seen_keys:
                            trunc_n += 1
                        else:
                            never_n += 1
                    per_graph_class[gi] += (core_n, trunc_n, never_n)
                    cls_total["CORE"] += core_n
                    cls_total["TRUNC"] += trunc_n
                    cls_total["NEVER"] += never_n
            matched = int(hit.sum())
            if matched == 0:
                continue
            canonical = block["nodes"][hit]
            types = ids[hit]
            slots = d.slot_role[types]
            for i in range(types.size):
                kk = int(d.k[types[i]])
                atoms = canonical[i, :kk]
                roles = slots[i, :kk]
                good = roles >= 0
                if np.any(good):
                    local_rows.append(atoms[good].astype(np.int64))
                    local_cols.append(roles[good].astype(np.int64))
        if local_rows:
            rows = np.concatenate(local_rows)
            cols = np.concatenate(local_cols)
            key = rows * p + cols
            uniq, counts = np.unique(key, return_counts=True)
            r = uniq // p
            c = uniq % p
            order = np.argsort(r, kind="stable")
            r, c, counts = r[order], c[order], counts[order]
            local = np.zeros(n + 1, np.int64)
            local[1:] = np.cumsum(np.bincount(r, minlength=n))
            ptr_all.append(local[1:] + int(ptr_all[-1][-1]))
            idx.append(c.astype(np.int32))
            val.append(counts.astype(np.uint16))
            np.add.at(occ, c, counts)
        else:
            ptr_all.append(np.full(n, int(ptr_all[-1][-1]), np.int64))
    return MatchOut(
        atom_ptr=atom_ptr,
        x_ptr=np.concatenate(ptr_all),
        x_idx=np.concatenate(idx) if idx else np.zeros(0, np.int32),
        x_val=np.concatenate(val) if val else np.zeros(0, np.uint16),
        n_atoms=np.asarray(n_atoms, np.int32),
        class_counts=cls_total,
        occ_freq=occ,
        per_graph_class=per_graph_class,
    )


def graph_counts(out: MatchOut, n_graphs: int) -> np.ndarray:
    """Dense graph-level role totals (n_graphs, P) int32 - small P only."""
    p = int(out.occ_freq.size)
    b = np.zeros((n_graphs, p), np.int32)
    for gi in range(n_graphs):
        a0, a1 = int(out.atom_ptr[gi]), int(out.atom_ptr[gi + 1])
        v0, v1 = int(out.x_ptr[a0]), int(out.x_ptr[a1])
        if v1 <= v0:
            continue
        np.add.at(b[gi], out.x_idx[v0:v1], out.x_val[v0:v1])
    return b


# ---------------------------------------------------------------------------
# structural descriptor of a role
# ---------------------------------------------------------------------------


def _node_component(labels: np.ndarray) -> np.ndarray:
    out = np.zeros((len(labels), NODE_FEAT), np.float32)
    for i, lab in enumerate(labels):
        lab = int(lab)
        h = lab % 6
        q = (lab // 6) % 6
        cls = lab // 36
        out[i, cls] = 1.0
        out[i, N_CLASS + q] = 1.0
        out[i, N_CLASS + N_CHARGE + h] = 1.0
    return out


def _dist_matrix(edge: np.ndarray) -> np.ndarray:
    n = edge.shape[0]
    dist = np.where((np.asarray(edge) > 0), 1, 99).astype(np.int64)
    np.fill_diagonal(dist, 0)
    for b in range(n):
        dist = np.minimum(dist, dist[:, b:b + 1] + dist[b:b + 1, :])
    return dist


def topology_root_key(node_labels: np.ndarray, edge: np.ndarray, root: int) -> tuple[int, int]:
    k = int(len(node_labels))
    binary = (np.asarray(edge) > 0).astype(np.int64)
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    best = None
    for perm in permutations(range(k)):
        p = list(perm)
        code = 0
        for i, j in pairs:
            code = code * 2 + int(binary[p[i], p[j]])
        key = (code, int(p.index(root)))
        if best is None or key < best:
            best = key
    assert best is not None
    return best


class TypeCache:
    """Per-type decoded structure, automorphism group and topology key cache."""

    def __init__(self, d: D.Dictionary) -> None:
        self.d = d
        self._info: dict[int, dict[str, Any]] = {}
        self._topo: dict[tuple[int, int], int] = {}

    def info(self, t: int) -> dict[str, Any]:
        t = int(t)
        if t in self._info:
            return self._info[t]
        k = int(self.d.k[t])
        labels = E.decode_node_code(int(self.d.node_code[t]), k)
        edge = E.decode_edge_code(int(self.d.edge_code[t]), k)
        group = E.automorphism_group(labels, edge)
        out = {"k": k, "labels": labels, "edge": edge, "group": group,
               "dist": _dist_matrix(edge), "cls": (labels // 36).astype(np.int64)}
        self._info[t] = out
        return out

    def topo_id(self, t: int, root: int, vocab: Mapping[tuple[int, int], int]) -> int | None:
        key = (int(t), int(root))
        if key not in self._topo:
            info = self.info(t)
            self._topo[key] = -1 if key[1] is None else 0
        info = self.info(t)
        return vocab.get(topology_root_key(info["labels"], info["edge"], int(root)))


def descriptor_for_role(d: D.Dictionary, cache: TypeCache, role_id: int,
                        topo_vocab: Mapping[tuple[int, int], int],
                        n_topo: int) -> dict[str, np.ndarray]:
    t = int(d.role_type[role_id])
    info = cache.info(t)
    k = int(info["k"])
    labels = info["labels"]
    edge = info["edge"]
    dist = info["dist"]
    root = int(d.role_min_slot[role_id])

    topo = np.zeros(n_topo, np.float32)
    tid = cache.topo_id(t, root, topo_vocab)
    if tid is not None:
        topo[int(tid)] = 1.0

    root_cat = _node_component(labels[root:root + 1])[0]

    near = np.zeros(3 * NODE_FEAT, np.float32)
    bucket = np.minimum(dist[root], 2)
    for i in range(k):
        feat = _node_component(labels[i:i + 1])[0]
        near[int(bucket[i]) * NODE_FEAT:(int(bucket[i]) + 1) * NODE_FEAT] += feat

    eb = np.zeros(len(DIST_PAIRS) * N_BOND, np.float32)
    for i in range(k):
        for j in range(i + 1, k):
            cls = int(edge[i, j])
            if cls == 0:
                continue
            a = int(min(dist[root, i], 3))
            b = int(min(dist[root, j], 3))
            if a > b:
                a, b = b, a
            pi = DIST_PAIRS.index((a, b))
            eb[pi * N_BOND + (cls - 1)] += 1.0

    joint = np.zeros(N_CLASS * (N_CLASS + 1) // 2 * N_BOND, np.float32)
    cls_of = info["cls"]
    for i in range(k):
        for j in range(i + 1, k):
            bond = int(edge[i, j])
            if bond == 0:
                continue
            a, b = sorted((int(cls_of[i]), int(cls_of[j])))
            pi = a * (2 * N_CLASS - a + 1) // 2 + (b - a)
            joint[(pi * N_BOND) + (bond - 1)] += 1.0

    root_group = [perm for perm in info["group"] if int(perm[root]) == root]
    slots = np.zeros(5 * NODE_FEAT + len(PAIRS5) * (N_BOND + 1), np.float32)
    for perm in root_group:
        order = [root] + [s for s in range(k) if s != root]
        inv = [0] * k
        for s in range(k):
            inv[int(perm[s])] = s
        vec_node = np.zeros((5, NODE_FEAT), np.float32)
        vec_edge = np.zeros((len(PAIRS5), N_BOND + 1), np.float32)
        pos = {int(s): i for i, s in enumerate(order)}
        for s in range(k):
            vec_node[pos[s]] = _node_component(labels[inv[s]:inv[s] + 1])[0]
        for pi, (i, j) in enumerate(PAIRS5):
            if i >= k or j >= k:
                vec_edge[pi, N_BOND] = 1.0
                continue
            bond = int(edge[inv[i], inv[j]])
            vec_edge[pi, (bond - 1) if bond else N_BOND] = 1.0
        slots += np.concatenate([vec_node.ravel(), vec_edge.ravel()])
    slots /= float(len(root_group))
    return {"topo": topo, "root": root_cat, "near": near, "edge": eb,
            "joint": joint, "slots": slots}


def _l2_rows(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norm, out=np.zeros_like(mat), where=norm > 0)


BLOCK_ORDER = ("topo", "root", "near", "edge", "joint", "slots")


def build_descriptors(d: D.Dictionary) -> dict[str, Any]:
    cache = TypeCache(d)
    topo_keys = set()
    for r in range(d.n_roles):
        t = int(d.role_type[r])
        info = cache.info(t)
        topo_keys.add(topology_root_key(info["labels"], info["edge"],
                                        int(d.role_min_slot[r])))
    topo_vocab = {key: i for i, key in enumerate(sorted(topo_keys))}
    p = int(d.n_roles)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in BLOCK_ORDER}
    for r in range(p):
        b = descriptor_for_role(d, cache, r, topo_vocab, len(topo_vocab))
        for key in BLOCK_ORDER:
            parts[key].append(b[key])
    raw = {}
    for key in BLOCK_ORDER:
        arr = np.stack(parts[key], axis=0).astype(np.float64)
        arr = _l2_rows(arr)
        if not np.any(arr):
            raise RuntimeError(f"empty descriptor block {key}")
        raw[key] = arr
    combined = np.concatenate([raw[key] for key in BLOCK_ORDER], axis=1)
    u, s, vt = np.linalg.svd(combined, full_matrices=False)
    tol = max(combined.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 0.0)
    rank = int(np.sum(s > tol))
    q = int(min(rank, 128))
    if q < 1:
        raise RuntimeError("descriptor rank is zero")
    basis = u[:, :q].copy()
    for c in range(q):
        idx = int(np.argmax(np.abs(basis[:, c])))
        if basis[idx, c] < 0:
            basis[:, c] *= -1.0
    basis = basis / np.sqrt(np.mean(np.sum(basis ** 2, axis=1)))
    return {
        "basis": basis.astype(np.float32),
        "q": q,
        "rank": rank,
        "singular_values": s[:q],
        "raw": {k: v.astype(np.float32) for k, v in raw.items()},
        "topo_vocab_size": len(topo_vocab),
        "raw_dim": int(combined.shape[1]),
    }


def xpca_basis(b: np.ndarray, q: int, seed: int = C.PERM_SEED) -> dict[str, Any]:
    """Right singular subspace of the Fit graph-level role-count matrix."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds

    mat = sp.csr_matrix(np.asarray(b, np.float64))
    n = mat.shape[0]
    col_mean = np.asarray(mat.mean(axis=0)).ravel()
    centered = mat - sp.csr_matrix(np.ones((n, 1))) @ sp.csr_matrix(col_mean.reshape(1, -1))
    k = int(min(q, min(centered.shape) - 1))
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(centered.shape))
    uu, ss, vv = svds(centered, k=k, v0=v0)
    order = np.argsort(-ss)
    vv = vv[order].T
    basis = vv / np.sqrt(np.mean(np.sum(vv ** 2, axis=1)))
    return {"basis": basis.astype(np.float32), "q": k,
            "singular_values": np.sort(ss)[::-1], "col_mean": col_mean}


def stratified_null_permutation(d: D.Dictionary, seed: int = C.PERM_SEED) -> dict[str, Any]:
    """Fixed within-(size x Fit DF quartile) row permutation of the role rows."""
    p = int(d.n_roles)
    df = np.asarray(d.doc_freq[d.role_type], np.int64)
    k = np.asarray(d.role_k, np.int64)
    strata: dict[tuple[int, int], list[int]] = {}
    for size in C.DICT_SIZES:
        idx = np.where(k == size)[0]
        if idx.size == 0:
            continue
        vals = df[idx]
        edges = np.quantile(vals, [0.25, 0.5, 0.75], method="inverted_cdf")
        quart = np.searchsorted(edges, vals, side="left")
        for j, qv in zip(idx.tolist(), quart.tolist()):
            strata.setdefault((int(size), int(qv)), []).append(int(j))
    rng = np.random.default_rng(int(seed))
    perm = np.arange(p)
    for key in sorted(strata):
        members = strata[key]
        if len(members) <= 1:
            continue
        order = rng.permutation(len(members))
        for src, dst in zip(members, [members[i] for i in order]):
            perm[src] = dst
    return {"perm": perm, "changed_fraction": float(np.mean(perm != np.arange(p))),
            "n_strata": len(strata),
            "strata_sizes": {f"{a}-{b}": len(v) for (a, b), v in strata.items()}}


# ---------------------------------------------------------------------------
# SLOT generator tensors
# ---------------------------------------------------------------------------

SLOT_DIM = 5 * NODE_FEAT + 5 + len(PAIRS5) * (N_BOND + 1)


def slot_tensors(d: D.Dictionary) -> dict[str, np.ndarray]:
    cache = TypeCache(d)
    p = int(d.n_roles)
    variants: list[np.ndarray] = []
    owner: list[int] = []
    counts = np.zeros(p, np.int32)
    for r in range(p):
        t = int(d.role_type[r])
        info = cache.info(t)
        k = int(info["k"])
        labels, edge = info["labels"], info["edge"]
        root = int(d.role_min_slot[r])
        group = [perm for perm in info["group"] if int(perm[root]) == root]
        order = [root] + [s for s in range(k) if s != root]
        for perm in group:
            inv = [0] * k
            for s in range(k):
                inv[int(perm[s])] = s
            feat = np.zeros(SLOT_DIM, np.float32)
            for i, s in enumerate(order):
                feat[i * NODE_FEAT:(i + 1) * NODE_FEAT] = _node_component(
                    labels[inv[s]:inv[s] + 1])[0]
                feat[5 * NODE_FEAT + i] = 1.0
            base = 5 * NODE_FEAT + 5
            for pi, (i, j) in enumerate(PAIRS5):
                slot_pi = base + pi * (N_BOND + 1)
                if i < k and j < k:
                    bond = int(edge[inv[i], inv[j]])
                    feat[slot_pi + ((bond - 1) if bond else N_BOND)] = 1.0
                else:
                    feat[slot_pi + N_BOND] = 1.0
            variants.append(feat)
            owner.append(r)
        counts[r] = len(group)
    mat = np.stack(variants, axis=0)
    return {"features": mat.astype(np.float32),
            "owner": np.asarray(owner, np.int32),
            "counts": counts,
            "dim": np.asarray(SLOT_DIM, np.int64)}


def slot_average(out: Any, owner: np.ndarray, counts: np.ndarray, p: int) -> Any:
    """Average generator outputs over the root-preserving variants of a role."""
    import torch

    agg = torch.zeros((p, out.shape[1]), dtype=out.dtype, device=out.device)
    agg.index_add_(0, torch.as_tensor(owner, device=out.device), out)
    return agg / torch.as_tensor(counts, dtype=out.dtype, device=out.device).view(-1, 1)
