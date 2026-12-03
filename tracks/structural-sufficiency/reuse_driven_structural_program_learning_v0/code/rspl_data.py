"""Graph representation, atomic/bond featurisation and the isolated real cache.

Everything here is CPU.  The real data layer reads exactly one file
(:data:`rspl_common.ISOLATED_CACHE`) and refuses Test-like keys.  The same
``Graph`` object is used by the synthetic Phase A generator so that program
enumeration is literally the same code for both phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

import rspl_common as C


# ---------------------------------------------------------------------------
# graph object
# ---------------------------------------------------------------------------


@dataclass
class Graph:
    """One molecule / synthetic tree with exactly the frozen input attributes."""

    gid: int
    atom_cat: np.ndarray            # (N, n_atom_fields) int64 raw category indices
    bond_u: np.ndarray              # (M,) int64 undirected bond endpoints, u < v
    bond_v: np.ndarray
    bond_cat: np.ndarray            # (M, n_bond_fields) int64 raw category indices
    atom_num: np.ndarray            # (N, n_numeric) float32 extra numeric attributes
    smiles: str = ""
    scaffold: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    # derived, filled by ``finalize``
    src: np.ndarray = field(init=False, repr=False)
    dst: np.ndarray = field(init=False, repr=False)
    edge_bond: np.ndarray = field(init=False, repr=False)
    edge_index: np.ndarray = field(init=False, repr=False)
    adj: np.ndarray = field(init=False, repr=False)
    nbrs: list = field(init=False, repr=False)
    dist: np.ndarray = field(init=False, repr=False)
    dist_bucket: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.atom_cat = np.asarray(self.atom_cat, dtype=np.int64).reshape(len(self.atom_cat), -1)
        self.atom_num = np.asarray(self.atom_num, dtype=np.float32).reshape(len(self.atom_num), -1)
        self.bond_u = np.asarray(self.bond_u, dtype=np.int64)
        self.bond_v = np.asarray(self.bond_v, dtype=np.int64)
        self.bond_cat = np.asarray(self.bond_cat, dtype=np.int64).reshape(len(self.bond_u), -1)
        self.finalize()

    @property
    def n(self) -> int:
        return int(self.atom_cat.shape[0])

    @property
    def m(self) -> int:
        return int(self.bond_u.size)

    def finalize(self) -> None:
        n, m = self.n, self.m
        if self.bond_cat.shape[0] != m:
            raise ValueError(f"graph {self.gid}: bond attribute rows != number of bonds")
        if self.bond_u.size and (self.bond_u.min() < 0 or self.bond_v.max() >= n):
            raise ValueError(f"graph {self.gid}: bond endpoint outside [0,{n})")
        if self.bond_u.size and not np.all(self.bond_u < self.bond_v):
            raise ValueError(f"graph {self.gid}: undirected bond endpoints are not (u<v)")
        # directed edges: two per physical bond, same order for u->v then v->u
        self.src = np.concatenate([self.bond_u, self.bond_v]).astype(np.int64)
        self.dst = np.concatenate([self.bond_v, self.bond_u]).astype(np.int64)
        self.edge_bond = np.concatenate([np.arange(m, dtype=np.int64)] * 2)
        idx = np.full((n, n), -1, dtype=np.int32)
        idx[self.src, self.dst] = np.arange(2 * m, dtype=np.int32)
        self.edge_index = idx
        self.adj = idx >= 0
        self.nbrs = [np.flatnonzero(self.adj[i]).astype(np.int64) for i in range(n)]
        # all-pairs shortest path on the *raw* graph (labels never used)
        dist = np.full((n, n), -1, dtype=np.int16)
        for start in range(n):
            dist[start, start] = 0
            frontier = [start]
            d = 0
            while frontier:
                d += 1
                nxt = []
                for u in frontier:
                    for v in self.nbrs[u].tolist():
                        if dist[start, v] < 0:
                            dist[start, v] = d
                            nxt.append(int(v))
                frontier = nxt
        self.dist = dist
        bucket = dist.copy()
        bucket[dist >= 9] = 9
        bucket[dist < 0] = 10
        self.dist_bucket = bucket.astype(np.int8)

    # featurisation ---------------------------------------------------------
    def atom_features(self, atom_dims: Sequence[int]) -> np.ndarray:
        parts = []
        for j, dim in enumerate(atom_dims):
            col = self.atom_cat[:, j]
            if col.min() < 0 or col.max() >= dim:
                raise ValueError(f"graph {self.gid}: atom field {j} value outside [0,{dim})")
            onehot = np.zeros((self.n, dim), dtype=np.float32)
            onehot[np.arange(self.n), col] = 1.0
            parts.append(onehot)
        if self.atom_num.shape[1]:
            parts.append(self.atom_num.astype(np.float32))
        return np.concatenate(parts, axis=1) if parts else np.zeros((self.n, 0), np.float32)

    def bond_features(self, bond_dims: Sequence[int]) -> np.ndarray:
        parts = []
        for j, dim in enumerate(bond_dims):
            col = self.bond_cat[:, j]
            if col.min() < 0 or col.max() >= dim:
                raise ValueError(f"graph {self.gid}: bond field {j} value outside [0,{dim})")
            onehot = np.zeros((self.m, dim), dtype=np.float32)
            onehot[np.arange(self.m), col] = 1.0
            parts.append(onehot)
        return np.concatenate(parts, axis=1) if parts else np.zeros((self.m, 0), np.float32)

    def bond_type(self) -> np.ndarray:
        """First bond category field (the structure-identity bond type)."""
        return self.bond_cat[:, 0]

    def atom_type(self) -> np.ndarray:
        """First atom category field (the structure-identity atom type)."""
        return self.atom_cat[:, 0]


# ---------------------------------------------------------------------------
# per-graph program binding index (section 3)
# ---------------------------------------------------------------------------


@dataclass
class Bindings:
    """All legal program bindings of one graph for one candidate library."""

    candidate: str
    w_nodes: np.ndarray        # (nW, 3) int32 [i, j, k]
    w_edges: np.ndarray        # (nW, 2) int32 directed edge ids [P(i,j), P(j,k)]
    b_w: np.ndarray            # (nB,) int32 index into ``w_nodes``
    b_extra_edge: np.ndarray   # (nB,) int32 directed edge id of the extra P
    b_anchor: np.ndarray       # (nB,) int32 anchor j
    b_nodes: np.ndarray        # (nB, 4) int32 [i, j, k, l] (-1 for unused l in K-WW)
    b_edges: np.ndarray        # (nB, 3) int32 flat-program P edges (-1 padding)

    def report(self) -> dict[str, int]:
        return {"n_W": int(self.w_nodes.shape[0]), "n_B": int(self.b_nodes.shape[0])}


def enumerate_w(g: Graph) -> tuple[np.ndarray, np.ndarray]:
    """Ordered triples (i,j,k), all distinct, with edges (i,j) and (j,k).

    i and k are distinct neighbours of j; i and k may be bonded (the spec does
    not require an induced 3-node path).
    """
    triples: list[tuple[int, int, int, int, int]] = []
    for j in range(g.n):
        nb = g.nbrs[j]
        if nb.size < 2:
            continue
        for i in nb.tolist():
            for k in nb.tolist():
                if i == k:
                    continue
                triples.append((i, j, k, int(g.edge_index[i, j]), int(g.edge_index[j, k])))
    if not triples:
        return np.zeros((0, 3), np.int32), np.zeros((0, 2), np.int32)
    arr = np.asarray(triples, dtype=np.int64)
    return arr[:, :3].astype(np.int32), arr[:, 3:5].astype(np.int32)


def enumerate_b(g: Graph, candidate: str, w_nodes: np.ndarray, w_edges: np.ndarray) -> tuple[np.ndarray, ...]:
    """Second-level bindings.  Returns (b_w, b_extra_edge, b_anchor, b_nodes, b_edges)."""
    if candidate == "K-WW":
        # same triple as W; extra P is P(i,j) which is exactly W's first edge
        n = w_nodes.shape[0]
        b_w = np.arange(n, dtype=np.int32)
        b_anchor = w_nodes[:, 1].astype(np.int32)
        b_nodes = np.concatenate([w_nodes, np.full((n, 1), -1, np.int32)], axis=1)
        b_edges = np.full((n, 3), -1, np.int32)
        b_edges[:, 0] = w_edges[:, 0]
        b_edges[:, 1] = w_edges[:, 1]
        return b_w, w_edges[:, 0].astype(np.int32), b_anchor, b_nodes, b_edges

    # (j, i, k) uniquely identifies the W triple
    w_key = {(int(j), int(i), int(k)): row for row, (i, j, k) in enumerate(w_nodes.tolist())}

    rows: list[tuple[int, int, int, list[int], list[int]]] = []
    if candidate == "K-WL":
        for j in range(g.n):
            for k in g.nbrs[j].tolist():
                for ell in g.nbrs[k].tolist():
                    if ell == j:
                        continue
                    for i in g.nbrs[j].tolist():
                        if i == j or i == k or i == ell:
                            continue
                        wrow = w_key[(j, i, k)]
                        e_ij = int(g.edge_index[i, j])
                        e_jk = int(g.edge_index[j, k])
                        e_kl = int(g.edge_index[k, ell])
                        rows.append((wrow, e_kl, j, [i, j, k, ell], [e_ij, e_jk, e_kl]))
    elif candidate == "K-WF":
        for j in range(g.n):
            nb = g.nbrs[j]
            if nb.size < 3:
                continue
            for i in nb.tolist():
                for k in nb.tolist():
                    if k == i:
                        continue
                    for ell in nb.tolist():
                        if ell == i or ell == k:
                            continue
                        wrow = w_key[(j, i, k)]
                        e_ij = int(g.edge_index[i, j])
                        e_jk = int(g.edge_index[j, k])
                        e_jl = int(g.edge_index[j, ell])
                        rows.append((wrow, e_jl, j, [i, j, k, ell], [e_ij, e_jk, e_jl]))
    else:  # pragma: no cover - guarded by the candidate table
        raise ValueError(f"unknown candidate {candidate!r}")
    if not rows:
        return (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32),
                np.zeros((0, 4), np.int32), np.zeros((0, 3), np.int32))
    b_w = np.asarray([r[0] for r in rows], dtype=np.int32)
    b_extra = np.asarray([r[1] for r in rows], dtype=np.int32)
    b_anchor = np.asarray([r[2] for r in rows], dtype=np.int32)
    b_nodes = np.asarray([r[3] for r in rows], dtype=np.int32)
    b_edges = np.asarray([r[4] for r in rows], dtype=np.int32)
    return b_w, b_extra, b_anchor, b_nodes, b_edges


def build_bindings(g: Graph, candidate: str) -> Bindings:
    if candidate not in C.CANDIDATES:
        raise ValueError(f"unknown candidate {candidate!r}; frozen set is {C.CANDIDATES}")
    w_nodes, w_edges = enumerate_w(g)
    b_w, b_extra, b_anchor, b_nodes, b_edges = enumerate_b(g, candidate, w_nodes, w_edges)
    return Bindings(candidate, w_nodes, w_edges, b_w, b_extra, b_anchor, b_nodes, b_edges)


# ---------------------------------------------------------------------------
# isolated real cache
# ---------------------------------------------------------------------------


@dataclass
class RealData:
    graphs: dict[str, list[Graph]]
    row_ids: dict[str, np.ndarray]
    labels: dict[str, np.ndarray]
    smiles: dict[str, list[str]]
    scaffolds: dict[str, list[str]]
    atom_dims: tuple[int, ...]
    bond_dims: tuple[int, ...]
    sha256: str
    meta: dict[str, Any]


_CACHE: dict[str, RealData] = {}


def ogb_feature_dims() -> tuple[tuple[int, ...], tuple[int, ...]]:
    from ogb.graphproppred.mol_encoder import get_atom_feature_dims, get_bond_feature_dims

    atom_dims = tuple(int(x) for x in get_atom_feature_dims())
    bond_dims = tuple(int(x) for x in get_bond_feature_dims())
    if len(atom_dims) != 9 or len(bond_dims) != 3:
        raise RuntimeError(f"unexpected OGB feature schema: atom {atom_dims}, bond {bond_dims}")
    return atom_dims, bond_dims


def _graph_from_gine_block(gine: Mapping[str, Any], local: int, gid: int, smiles: str,
                           atom_dims: Sequence[int], bond_dims: Sequence[int]) -> Graph:
    np_ptr = np.asarray(gine["node_ptr"], dtype=np.int64)
    bp_ptr = np.asarray(gine["bond_ptr"], dtype=np.int64)
    a0, a1 = int(np_ptr[local]), int(np_ptr[local + 1])
    b0, b1 = int(bp_ptr[local]), int(bp_ptr[local + 1])
    atom_cat = np.asarray(gine["atom_feat"])[a0:a1].astype(np.int64)
    bond_cat = np.asarray(gine["bond_feat"])[b0:b1].astype(np.int64)
    bond_u = np.asarray(gine["bond_u"])[b0:b1].astype(np.int64)
    bond_v = np.asarray(gine["bond_v"])[b0:b1].astype(np.int64)
    if atom_cat.shape[1] != len(atom_dims) or bond_cat.shape[1] != len(bond_dims):
        raise RuntimeError(f"graph {gid}: cached feature width does not match OGB dimensions")
    for j, dim in enumerate(atom_dims):
        if atom_cat[:, j].max(initial=0) >= dim:
            raise RuntimeError(f"graph {gid}: atom field {j} exceeds OGB dimension {dim}")
    for j, dim in enumerate(bond_dims):
        if bond_cat[:, j].max(initial=0) >= dim:
            raise RuntimeError(f"graph {gid}: bond field {j} exceeds OGB dimension {dim}")
    return Graph(
        gid=gid,
        atom_cat=atom_cat,
        bond_u=bond_u,
        bond_v=bond_v,
        bond_cat=bond_cat,
        atom_num=np.zeros((a1 - a0, 0), np.float32),
        smiles=smiles,
        meta={"local_row": int(local)},
    )


def load_real(verify: bool = True, with_scaffolds: bool = True) -> RealData:
    key = f"{C.ISOLATED_CACHE}:{verify}:{with_scaffolds}"
    if key in _CACHE:
        return _CACHE[key]
    path = C.ISOLATED_CACHE
    if not path.is_file():
        raise FileNotFoundError(f"isolated Train/Valid cache missing: {path}")
    actual = C.sha256_file(path)
    if verify and actual != C.ISOLATED_SHA256:
        raise RuntimeError(f"isolated cache SHA-256 mismatch: {actual} != {C.ISOLATED_SHA256}")
    atom_dims, bond_dims = ogb_feature_dims()

    with np.load(path, allow_pickle=False) as handle:
        keys = set(handle.files)
        if any("test" in name.lower() for name in keys):
            raise RuntimeError(f"isolated cache contains a Test-like key: {sorted(k for k in keys if 'test' in k.lower())}")
        splits = tuple(str(x) for x in handle["split_names"].tolist())
        if splits != C.SPLITS:
            raise RuntimeError(f"isolated cache splits {splits} != {C.SPLITS}")
        graphs: dict[str, list[Graph]] = {}
        row_ids: dict[str, np.ndarray] = {}
        labels: dict[str, np.ndarray] = {}
        smiles: dict[str, list[str]] = {}
        scaffolds: dict[str, list[str]] = {}
        meta: dict[str, Any] = {"sha256": actual, "atom_dims": list(atom_dims), "bond_dims": list(bond_dims)}
        for split in C.SPLITS:
            ids = np.asarray(handle[f"row_ids_{split}"], dtype=np.int64)
            n = int(np.asarray(handle[f"n_{split}"]).reshape(-1)[0]) if f"n_{split}" in keys else int(ids.size)
            if int(ids.size) != n or n != C.EXPECTED_SPLIT_SIZES[split]:
                raise RuntimeError(f"{split}: row count {ids.size}/{n} != {C.EXPECTED_SPLIT_SIZES[split]}")
            lab = np.asarray(handle[f"labels_{split}"], dtype=np.float64)
            if lab.size != n or not np.isfinite(lab).all():
                raise RuntimeError(f"{split}: label vector invalid")
            smi = [str(s) for s in np.asarray(handle[f"raw_{split}_smiles"]).tolist()]
            if len(smi) != n:
                raise RuntimeError(f"{split}: SMILES vector invalid")
            gine = {k[len(f"gine_{split}_"):]: np.asarray(handle[k]) for k in keys if k.startswith(f"gine_{split}_")}
            block = []
            for local in range(n):
                g = _graph_from_gine_block(gine, local, int(ids[local]), smi[local], atom_dims, bond_dims)
                if g.n < 1:
                    raise RuntimeError(f"{split}: empty graph at local row {local}")
                block.append(g)
            graphs[split] = block
            row_ids[split] = ids
            labels[split] = lab
            smiles[split] = smi
            if with_scaffolds:
                scaffolds[split] = [C.scaffold_from_smiles(s) for s in smi]
            else:
                scaffolds[split] = [""] * n
            meta[f"n_{split}"] = n
            meta[f"label_sha256_{split}"] = C.sha256_array(lab)
            meta[f"row_id_sha256_{split}"] = C.sha256_array(ids)
    data = RealData(graphs, row_ids, labels, smiles, scaffolds, atom_dims, bond_dims, actual, meta)
    _CACHE[key] = data
    return data


# ---------------------------------------------------------------------------
# batch construction
# ---------------------------------------------------------------------------


def build_batch(graphs: Sequence[Graph], bindings: Sequence[Bindings], atom_dims: Sequence[int],
                bond_dims: Sequence[int], device: Any = None) -> dict[str, Any]:
    """Concatenate a list of graphs into the tensors consumed by the model."""
    import torch

    n_graphs = len(graphs)
    xs, es, srcs, dsts = [], [], [], []
    w_nodes = []
    b_w, b_extra, b_anchor, b_edges = [], [], [], []
    node_counts, edge_counts = [], []
    node_graph, node_local = [], []
    node_off = 0
    edge_off = 0
    w_off = 0
    max_n = 1
    dist_list = []
    for gi, (g, bd) in enumerate(zip(graphs, bindings)):
        x = g.atom_features(atom_dims)
        e = g.bond_features(bond_dims)
        xs.append(x)
        es.append(np.concatenate([e, e], axis=0))
        srcs.append(g.src + node_off)
        dsts.append(g.dst + node_off)
        if bd.w_nodes.shape[0]:
            w_nodes.append(np.concatenate([bd.w_nodes + node_off, bd.w_edges + edge_off], axis=1))
        w_off += int(bd.w_nodes.shape[0])
        b_w.append(bd.b_w + w_off - int(bd.w_nodes.shape[0]))
        b_extra.append(bd.b_extra_edge + edge_off)
        b_anchor.append(bd.b_anchor + node_off)
        b_edges.append(np.where(bd.b_edges >= 0, bd.b_edges + edge_off, -1))
        node_counts.append(g.n)
        edge_counts.append(2 * g.m)
        dist_list.append(g.dist_bucket)
        node_graph.append(np.full(g.n, gi, dtype=np.int64))
        node_local.append(np.arange(g.n, dtype=np.int64))
        node_off += g.n
        edge_off += 2 * g.m
        max_n = max(max_n, g.n)
    x_all = np.concatenate(xs, axis=0) if xs else np.zeros((0, 0), np.float32)
    e_all = np.concatenate(es, axis=0) if es else np.zeros((0, 0), np.float32)
    src = np.concatenate(srcs) if srcs else np.zeros(0, np.int64)
    dst = np.concatenate(dsts) if dsts else np.zeros(0, np.int64)
    dist = np.full((n_graphs, max_n, max_n), 10, dtype=np.int64)
    mask = np.zeros((n_graphs, max_n), dtype=bool)
    for gi, (g, d) in enumerate(zip(graphs, dist_list)):
        dist[gi, : g.n, : g.n] = d
        mask[gi, : g.n] = True
    if w_nodes:
        w_all = np.concatenate(w_nodes, axis=0)
    else:
        w_all = np.zeros((0, 5), np.int64)
    payload = {
        "x": torch.as_tensor(x_all, dtype=torch.float32),
        "edge_feat": torch.as_tensor(e_all, dtype=torch.float32),
        "src": torch.as_tensor(src, dtype=torch.long),
        "dst": torch.as_tensor(dst, dtype=torch.long),
        "w_nodes": torch.as_tensor(w_all[:, :3], dtype=torch.long),
        "w_edge_ij": torch.as_tensor(w_all[:, 3], dtype=torch.long),
        "w_edge_jk": torch.as_tensor(w_all[:, 4], dtype=torch.long),
        "b_w": torch.as_tensor(np.concatenate(b_w) if b_w else np.zeros(0, np.int64), dtype=torch.long),
        "b_extra_edge": torch.as_tensor(np.concatenate(b_extra) if b_extra else np.zeros(0, np.int64), dtype=torch.long),
        "b_anchor": torch.as_tensor(np.concatenate(b_anchor) if b_anchor else np.zeros(0, np.int64), dtype=torch.long),
        "b_edges": torch.as_tensor(np.concatenate(b_edges) if b_edges else np.zeros((0, 3), np.int64), dtype=torch.long),

        "node_counts": torch.as_tensor(np.asarray(node_counts, dtype=np.int64), dtype=torch.long),
        "edge_counts": torch.as_tensor(np.asarray(edge_counts, dtype=np.int64), dtype=torch.long),
        "dist_bucket": torch.as_tensor(dist, dtype=torch.long),
        "mask": torch.as_tensor(mask, dtype=torch.bool),
        "node_graph": torch.as_tensor(np.concatenate(node_graph) if node_graph else np.zeros(0, np.int64), dtype=torch.long),
        "node_local": torch.as_tensor(np.concatenate(node_local) if node_local else np.zeros(0, np.int64), dtype=torch.long),
        "n_total": int(x_all.shape[0]),
        "n_edges": int(src.size),
        "n_graphs": n_graphs,
    }
    if device is not None:
        payload = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in payload.items()}
    return payload


def node_offsets(node_counts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.asarray(node_counts, dtype=np.int64))]).astype(np.int64)
