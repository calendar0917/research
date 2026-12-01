"""Real radius-2 rooted induced structures, exact type identity and mappings.

The data object is exactly the one frozen in ``DESIGN.md``:

* for every atom ``v`` of every official train/valid molecule, take the
  induced subgraph on ``{u : dist_G(u, v) <= 2}``;
* keep the original atom categories, every induced physical bond with its bond
  category, the root identity and the graph-distance shell 0/1/2 of every node;
* no frequency filter, no sampling, no truncation, no test split.

Exact type identity is rooted attributed induced-graph isomorphism.  A
deterministic 1-WL colour key is used only as a candidate bucket; every match
is then confirmed with an exact VF2 isomorphism test (networkx ``GraphMatcher``
with atom/shell/root node labels and bond-type edge labels).  A type id is used
for structural identity and computation reuse only; it is never embedded.
"""

from __future__ import annotations

import collections
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import soan_common as C  # noqa: E402

N_ATOM_TYPES = 21
N_BOND_TYPES = 3
N_BOND_EMB = 4  # 0 = no edge, 1..3 = physical bond categories
N_DIST_BUCKETS = 11  # 0..8, 9 = >=9 reachable, 10 = unreachable
N_SHELL = 4  # 0, 1, 2, 3 = no-root marker
INF_DIST = np.int16(1000)
FEATURE_VERSION = "soan-v0-radius2-induced-exact-v1"
GROUP_NAMES = ("diag", "d1", "d2", "d34", "d5p", "unreachable")
N_GROUPS = len(GROUP_NAMES)


# ---------------------------------------------------------------------------
# raw graph / local extraction
# ---------------------------------------------------------------------------


def pyg_zinc(split: str):
    C.refuse_test(split)
    from torch_geometric.datasets import ZINC

    pyg_split = "val" if split == "valid" else split
    return ZINC(root=str(C.ZINC_ROOT), subset=True, split=pyg_split)


def split_size(split: str) -> int:
    C.refuse_test(split)
    return {"train": 10000, "valid": 1000}[split]


def official_labels(split: str) -> np.ndarray:
    ds = pyg_zinc(split)
    return np.asarray(
        [float(ds[i].y.reshape(-1)[0]) for i in range(len(ds))], dtype=np.float32
    )


def raw_molecule(ds, i: int) -> dict:
    """Undirected, deduplicated physical graph with local node ids."""
    d = ds[int(i)]
    n = int(d.num_nodes)
    atom = d.x.reshape(-1).numpy().astype(np.int16)
    if atom.shape != (n,):
        raise RuntimeError(f"atom feature shape {atom.shape} for n={n}")
    if atom.min() < 0 or atom.max() >= N_ATOM_TYPES:
        raise RuntimeError(f"atom type outside 0..{N_ATOM_TYPES - 1}")
    ei = d.edge_index.numpy()
    ea = d.edge_attr.reshape(-1).numpy().astype(np.int16)
    seen: set[tuple[int, int]] = set()
    edges: list[tuple[int, int, int]] = []
    for (u, v), bt in zip(ei.T, ea):
        u, v, bt = int(u), int(v), int(bt)
        if u == v:
            raise RuntimeError("self loop in ZINC")
        if u > v:
            u, v = v, u
        if (u, v) in seen:
            continue
        seen.add((u, v))
        if bt < 1 or bt > N_BOND_TYPES:
            raise RuntimeError(f"bond type {bt} outside 1..{N_BOND_TYPES}")
        edges.append((u, v, bt))
    edges.sort()
    return {"n": n, "atom": atom, "edges": edges, "y": float(d.y.reshape(-1)[0])}


def adjacency(n: int, edges: Sequence[tuple[int, int, int]]) -> list[list[tuple[int, int]]]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, bt in edges:
        adj[u].append((v, int(bt)))
        adj[v].append((u, int(bt)))
    for a in adj:
        a.sort()
    return adj


def all_pairs_distance(
    n: int, edges: Sequence[tuple[int, int, int]]
) -> np.ndarray:
    adj = adjacency(n, edges)
    dist = np.full((n, n), INF_DIST, dtype=np.int16)
    for s in range(n):
        dist[s, s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            du = int(dist[s, u]) + 1
            for v, _bt in adj[u]:
                if dist[s, v] == INF_DIST:
                    dist[s, v] = du
                    q.append(v)
    return dist


def distance_bucket(dist: np.ndarray) -> np.ndarray:
    """0..8 exact, 9 = >=9 reachable, 10 = unreachable."""
    d = np.asarray(dist)
    out = np.full(d.shape, 10, dtype=np.uint8)
    finite = d < INF_DIST
    out[finite] = np.minimum(d[finite], 8)
    out[finite & (d > 8)] = 9
    return out


def pair_matrices(n: int, edges: Sequence[tuple[int, int, int]], dist: np.ndarray):
    bond = np.zeros((n, n), dtype=np.uint8)
    for u, v, bt in edges:
        bond[u, v] = bt
        bond[v, u] = bt
    return bond, distance_bucket(dist)


def _compress_labels(labels: Sequence[Any]) -> list[int]:
    uniq = {lab: i for i, lab in enumerate(sorted(set(labels)))}
    return [uniq[lab] for lab in labels]


def wl_key(
    atom: np.ndarray,
    shell: np.ndarray,
    root: int,
    local_edges: Sequence[tuple[int, int, int]],
    n: int,
) -> tuple:
    """Deterministic rooted attributed 1-WL candidate key (not an identity)."""
    adj = adjacency(n, local_edges)
    labels = _compress_labels(
        [(int(atom[i]), int(shell[i]), int(i == root)) for i in range(n)]
    )
    for _ in range(n + 1):
        sigs = []
        for i in range(n):
            nb = tuple(sorted((int(bt), labels[j]) for j, bt in adj[i]))
            sigs.append((labels[i], nb))
        new = _compress_labels(sigs)
        if new == labels:
            break
        labels = new
    edge_sig = tuple(
        sorted(
            (
                min(labels[u], labels[v]),
                max(labels[u], labels[v]),
                int(bt),
            )
            for u, v, bt in local_edges
        )
    )
    return (
        int(n),
        int(len(local_edges)),
        tuple(sorted(labels)),
        int(labels[root]),
        edge_sig,
    )


@dataclass
class LocalInstance:
    root: int
    nodes: np.ndarray  # rep-ready local order, root first
    shell: np.ndarray
    atom: np.ndarray
    bond: np.ndarray  # [s,s] uint8
    dist: np.ndarray  # [s,s] uint8, induced-subgraph bucket
    edges: list[tuple[int, int, int]]
    key: tuple
    graph: Any


def extract_local_instances(
    atom: np.ndarray, edges: Sequence[tuple[int, int, int]], n: int
) -> list[LocalInstance]:
    dist = all_pairs_distance(n, edges)
    out: list[LocalInstance] = []
    for root in range(n):
        ball = np.where(dist[root] <= 2)[0]
        shell = dist[root, ball].astype(np.int16)
        order = sorted(
            range(len(ball)),
            key=lambda k: (int(shell[k]), int(atom[ball[k]]), int(ball[k])),
        )
        rpos = next(k for k, o in enumerate(order) if int(ball[o]) == root)
        root_o = order[rpos]
        order = [root_o] + [o for o in order if o != root_o]
        nodes = ball[order].astype(np.int16)
        shell = shell[order]
        pos = {int(g): i for i, g in enumerate(nodes)}
        local_edges = [
            (pos[u], pos[v], int(bt))
            for u, v, bt in edges
            if int(u) in pos and int(v) in pos
        ]
        s = len(nodes)
        local_dist = all_pairs_distance(s, local_edges)
        bond, dbucket = pair_matrices(s, local_edges, local_dist)
        key = wl_key(atom[nodes], shell, 0, local_edges, s)
        g = _nx_graph(atom[nodes], shell, local_edges, s)
        out.append(
            LocalInstance(
                root=int(root),
                nodes=nodes.astype(np.int64),
                shell=shell,
                atom=atom[nodes].astype(np.int16),
                bond=bond,
                dist=dbucket,
                edges=local_edges,
                key=key,
                graph=g,
            )
        )
    return out


def _nx_graph(atom: np.ndarray, shell: np.ndarray, edges, s: int):
    import networkx as nx

    g = nx.Graph()
    for i in range(s):
        g.add_node(
            i,
            atom=int(atom[i]),
            shell=int(shell[i]),
            root=int(i == 0),
        )
    for u, v, bt in edges:
        g.add_edge(int(u), int(v), bt=int(bt))
    return g


def node_match(a: Mapping, b: Mapping) -> bool:
    return (
        a["atom"] == b["atom"]
        and a["shell"] == b["shell"]
        and a["root"] == b["root"]
    )


def edge_match(a: Mapping, b: Mapping) -> bool:
    return a["bt"] == b["bt"]


# ---------------------------------------------------------------------------
# exact type catalogue
# ---------------------------------------------------------------------------


@dataclass
class TypeEntry:
    type_id: int
    atom: np.ndarray
    shell: np.ndarray
    bond: np.ndarray
    dist: np.ndarray
    rep_nodes: np.ndarray
    graph: Any
    seen_train: bool
    first_mol: int
    first_root: int


@dataclass
class TypeCatalog:
    types: list[TypeEntry] = field(default_factory=list)
    by_key: dict[tuple, list[int]] = field(
        default_factory=lambda: collections.defaultdict(list)
    )
    n_train_types: int = -1

    @property
    def n_types(self) -> int:
        return len(self.types)

    def add_or_match(
        self, inst: LocalInstance, *, seen_train: bool, mol: int
    ) -> tuple[int, np.ndarray]:
        import networkx as nx

        for tid in self.by_key[inst.key]:
            rep = self.types[tid]
            if nx.is_isomorphic(
                rep.graph,
                inst.graph,
                node_match=node_match,
                edge_match=edge_match,
            ):
                gm = nx.algorithms.isomorphism.GraphMatcher(
                    rep.graph,
                    inst.graph,
                    node_match=node_match,
                    edge_match=edge_match,
                )
                mapping = next(gm.isomorphisms_iter())  # rep idx -> instance idx
                inv = np.empty(len(inst.nodes), dtype=np.int64)
                for ri, ii in mapping.items():
                    inv[int(ri)] = int(ii)
                map_global = inst.nodes[inv]
                # The representative is the same labelled graph; only the
                # mapping is used for assembly.
                return tid, map_global
        tid = len(self.types)
        entry = TypeEntry(
            type_id=tid,
            atom=inst.atom.copy(),
            shell=inst.shell.copy(),
            bond=inst.bond.copy(),
            dist=inst.dist.copy(),
            rep_nodes=inst.nodes.copy(),
            graph=inst.graph,
            seen_train=bool(seen_train),
            first_mol=int(mol),
            first_root=int(inst.root),
        )
        self.types.append(entry)
        self.by_key[inst.key].append(tid)
        return tid, inst.nodes.copy()

    def to_payload(self, *, support_train: np.ndarray | None) -> dict:
        n = len(self.types)
        size = np.asarray([len(t.atom) for t in self.types], dtype=np.int16)
        atom_ptr = np.zeros(n + 1, dtype=np.int32)
        shell_ptr = np.zeros(n + 1, dtype=np.int32)
        pair_ptr = np.zeros(n + 1, dtype=np.int32)
        rep_ptr = np.zeros(n + 1, dtype=np.int32)
        atoms, shells, bonds, dists, reps = [], [], [], [], []
        for i, t in enumerate(self.types):
            s = len(t.atom)
            atom_ptr[i + 1] = atom_ptr[i] + s
            shell_ptr[i + 1] = shell_ptr[i] + s
            pair_ptr[i + 1] = pair_ptr[i] + s * s
            rep_ptr[i + 1] = rep_ptr[i] + s
            atoms.append(t.atom.astype(np.int16))
            shells.append(t.shell.astype(np.int16))
            bonds.append(t.bond.reshape(-1).astype(np.uint8))
            dists.append(t.dist.reshape(-1).astype(np.uint8))
            reps.append(t.rep_nodes.astype(np.int16))
        support = (
            np.asarray(support_train, dtype=np.int32)
            if support_train is not None
            else np.zeros(n, dtype=np.int32)
        )
        if len(support) != n:
            raise RuntimeError(f"support length {len(support)} != n_types {n}")
        return {
            "type_size": torch.from_numpy(size),
            "type_atom_ptr": torch.from_numpy(atom_ptr),
            "type_atom": torch.from_numpy(
                np.concatenate(atoms) if atoms else np.zeros(0, np.int16)
            ),
            "type_shell_ptr": torch.from_numpy(shell_ptr),
            "type_shell": torch.from_numpy(
                np.concatenate(shells) if shells else np.zeros(0, np.int16)
            ),
            "type_pair_ptr": torch.from_numpy(pair_ptr),
            "type_bond": torch.from_numpy(
                np.concatenate(bonds) if bonds else np.zeros(0, np.uint8)
            ),
            "type_dist": torch.from_numpy(
                np.concatenate(dists) if dists else np.zeros(0, np.uint8)
            ),
            "type_rep_ptr": torch.from_numpy(rep_ptr),
            "type_rep_nodes": torch.from_numpy(
                np.concatenate(reps) if reps else np.zeros(0, np.int16)
            ),
            "type_seen_train": torch.from_numpy(
                np.asarray([t.seen_train for t in self.types], dtype=bool)
            ),
            "type_support_train": torch.from_numpy(support),
            "type_first_mol": torch.from_numpy(
                np.asarray([t.first_mol for t in self.types], dtype=np.int32)
            ),
            "type_first_root": torch.from_numpy(
                np.asarray([t.first_root for t in self.types], dtype=np.int16)
            ),
            "n_train_types": int(self.n_train_types),
            "n_types": int(n),
        }


# ---------------------------------------------------------------------------
# split construction
# ---------------------------------------------------------------------------


def _build_molecule_pair_arrays(
    atom: np.ndarray, edges: Sequence[tuple[int, int, int]], n: int
):
    dist = all_pairs_distance(n, edges)
    bond, dbucket = pair_matrices(n, edges, dist)
    counts = np.bincount(dbucket.reshape(-1), minlength=N_DIST_BUCKETS).astype(np.int64)
    if int(counts[0]) != n:
        raise RuntimeError(f"diagonal distance bucket mass {counts[0]} != n={n}")
    groups = np.asarray(
        [
            counts[0],
            counts[1],
            counts[2],
            counts[3] + counts[4],
            counts[5] + counts[6] + counts[7] + counts[8] + counts[9],
            counts[10],
        ],
        dtype=np.int64,
    )
    return dbucket, bond, groups


def build_split(
    split: str,
    catalog: TypeCatalog,
    *,
    limit: int | None = None,
    verbose: bool = True,
) -> dict:
    C.refuse_test(split)
    ds = pyg_zinc(split)
    n_mol = len(ds) if limit is None else min(int(limit), len(ds))
    t0 = time.perf_counter()

    atom_ptr = [0]
    bond_ptr = [0]
    pair_ptr = [0]
    inst_ptr = [0]
    inst_node_ptr = [0]
    atoms, bonds_u, bonds_v, bonds_t = [], [], [], []
    pair_dist, pair_bond, pair_cov = [], [], []
    labels = []
    n_atoms_l, n_bonds_l = [], []
    group_counts = []
    inst_type, inst_root, inst_size, inst_seen = [], [], [], []
    inst_nodes = []
    mol_inst_count, mol_unseen_count = [], []

    for mi in range(n_mol):
        raw = raw_molecule(ds, mi)
        n = raw["n"]
        atom = raw["atom"]
        edges = raw["edges"]
        labels.append(raw["y"])

        dbucket, bond, groups = _build_molecule_pair_arrays(atom, edges, n)
        atoms.append(atom.astype(np.int16))
        n_atoms_l.append(n)
        n_bonds_l.append(len(edges))
        group_counts.append(groups)
        for u, v, bt in edges:
            bonds_u.append(u)
            bonds_v.append(v)
            bonds_t.append(bt)
        atom_ptr.append(atom_ptr[-1] + n)
        bond_ptr.append(bond_ptr[-1] + len(edges))
        pair_ptr.append(pair_ptr[-1] + n * n)
        pair_dist.append(dbucket.reshape(-1))
        pair_bond.append(bond.reshape(-1))

        cov = np.zeros((n, n), dtype=np.uint16)
        insts = extract_local_instances(atom, edges, n)
        if len(insts) != n:
            raise RuntimeError(f"{split}[{mi}]: {len(insts)} roots for n={n}")
        seen_count = 0
        for inst in insts:
            tid, map_global = catalog.add_or_match(
                inst, seen_train=(split == "train"), mol=mi
            )
            seen = bool(catalog.types[tid].seen_train)
            inst_type.append(tid)
            inst_root.append(inst.root)
            inst_size.append(len(map_global))
            inst_seen.append(seen)
            inst_nodes.append(map_global.astype(np.int16))
            inst_node_ptr.append(inst_node_ptr[-1] + len(map_global))
            cov[np.ix_(map_global, map_global)] += 1
            if not seen:
                seen_count += 1
        inst_ptr.append(inst_ptr[-1] + n)
        mol_inst_count.append(n)
        mol_unseen_count.append(seen_count)

        if cov.shape != (n, n):
            raise RuntimeError("coverage shape")
        cov8 = cov.astype(np.uint8)
        if not np.array_equal(cov, cov.T):
            raise RuntimeError(f"{split}[{mi}]: coverage not symmetric")
        for u, v, _bt in edges:
            if cov8[u, v] < 1:
                raise RuntimeError(f"{split}[{mi}]: physical edge not covered")
        if np.any(np.diag(cov8) < 1):
            raise RuntimeError(f"{split}[{mi}]: diagonal not covered")
        pair_cov.append(cov8.reshape(-1))

        if (mi + 1) % 500 == 0 and verbose:
            C.log(
                f"[prep {split}] {mi + 1}/{n_mol} types={catalog.n_types} "
                f"t={time.perf_counter() - t0:.1f}s"
            )
        if limit is not None and split == "train" and mi + 1 >= n_mol:
            break

    if split == "train" and catalog.n_train_types < 0:
        catalog.n_train_types = catalog.n_types

    data = {
        "split": split,
        "n_molecules": int(n_mol),
        "labels": torch.from_numpy(np.asarray(labels, dtype=np.float32)),
        "n_atoms": torch.from_numpy(np.asarray(n_atoms_l, dtype=np.int64)),
        "n_bonds": torch.from_numpy(np.asarray(n_bonds_l, dtype=np.int64)),
        "group_counts": torch.from_numpy(np.stack(group_counts, 0).astype(np.int64)),
        "atom_ptr": torch.from_numpy(np.asarray(atom_ptr, dtype=np.int64)),
        "atom_type": torch.from_numpy(
            np.concatenate(atoms) if atoms else np.zeros(0, np.int16)
        ),
        "bond_ptr": torch.from_numpy(np.asarray(bond_ptr, dtype=np.int64)),
        "bond_u": torch.from_numpy(
            np.asarray(bonds_u, dtype=np.int16) if bonds_u else np.zeros(0, np.int16)
        ),
        "bond_v": torch.from_numpy(
            np.asarray(bonds_v, dtype=np.int16) if bonds_v else np.zeros(0, np.int16)
        ),
        "bond_type": torch.from_numpy(
            np.asarray(bonds_t, dtype=np.int16) if bonds_t else np.zeros(0, np.int16)
        ),
        "pair_ptr": torch.from_numpy(np.asarray(pair_ptr, dtype=np.int64)),
        "pair_dist": torch.from_numpy(
            np.concatenate(pair_dist) if pair_dist else np.zeros(0, np.uint8)
        ),
        "pair_bond": torch.from_numpy(
            np.concatenate(pair_bond) if pair_bond else np.zeros(0, np.uint8)
        ),
        "pair_cov": torch.from_numpy(
            np.concatenate(pair_cov) if pair_cov else np.zeros(0, np.uint8)
        ),
        "inst_ptr": torch.from_numpy(np.asarray(inst_ptr, dtype=np.int64)),
        "inst_type": torch.from_numpy(
            np.asarray(inst_type, dtype=np.int32) if inst_type else np.zeros(0, np.int32)
        ),
        "inst_root": torch.from_numpy(
            np.asarray(inst_root, dtype=np.int16) if inst_root else np.zeros(0, np.int16)
        ),
        "inst_size": torch.from_numpy(
            np.asarray(inst_size, dtype=np.int16) if inst_size else np.zeros(0, np.int16)
        ),
        "inst_seen_train": torch.from_numpy(
            np.asarray(inst_seen, dtype=bool) if inst_seen else np.zeros(0, bool)
        ),
        "inst_node_ptr": torch.from_numpy(np.asarray(inst_node_ptr, dtype=np.int64)),
        "inst_nodes": torch.from_numpy(
            np.concatenate(inst_nodes) if inst_nodes else np.zeros(0, np.int16)
        ),
        "mol_inst_count": torch.from_numpy(
            np.asarray(mol_inst_count, dtype=np.int16)
        ),
        "mol_unseen_count": torch.from_numpy(
            np.asarray(mol_unseen_count, dtype=np.int16)
        ),
        "meta": {
            "feature_version": FEATURE_VERSION,
            "split": split,
            "n_molecules": int(n_mol),
            "n_atoms": int(atom_ptr[-1]),
            "n_bonds": int(bond_ptr[-1]),
            "n_instances": int(len(inst_type)),
            "n_types_after_split": int(catalog.n_types),
            "n_unseen_instances": int(sum(1 for s in inst_seen if not s)),
            "n_molecules_all_seen": int(
                sum(1 for c in mol_unseen_count if c == 0)
            ),
            "label_sha256": C.sha256_array(np.asarray(labels, dtype=np.float32)),
            "extraction_seconds": float(time.perf_counter() - t0),
            "source": "official PyG ZINC subset=True; no test split read",
            "limit": None if limit is None else int(limit),
            "created": C.utcnow(),
        },
    }
    return data


# ---------------------------------------------------------------------------
# cache I/O / stats
# ---------------------------------------------------------------------------


def cache_path(split: str, tag: str = "") -> Path:
    suffix = f"_{tag}" if tag else ""
    return C.CACHE / f"soan_{split}{suffix}.pt"


def catalog_path(tag: str = "") -> Path:
    suffix = f"_{tag}" if tag else ""
    return C.CACHE / f"soan_catalog{suffix}.pt"


def save_cache(data: Mapping[str, Any], split: str, tag: str = "") -> Path:
    path = cache_path(split, tag)
    C.atomic_torch_save(dict(data), path)
    return path


def load_cache(split: str, tag: str = "") -> dict:
    path = cache_path(split, tag)
    if not path.exists():
        raise FileNotFoundError(f"missing cache {path}; run prep first")
    return torch.load(path, map_location="cpu", weights_only=False)


def load_catalog(tag: str = "") -> dict:
    path = catalog_path(tag)
    if not path.exists():
        raise FileNotFoundError(f"missing catalog {path}; run prep first")
    return torch.load(path, map_location="cpu", weights_only=False)


def frozen_group_means(train: Mapping[str, Any]) -> np.ndarray:
    gc = np.asarray(train["group_counts"], dtype=np.float64)
    return np.maximum(1.0, gc.mean(0))


def cache_to_device(cache: Mapping[str, Any], device) -> dict:
    out = {}
    for k, v in cache.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def catalog_to_device(catalog: Mapping[str, Any], device) -> dict:
    out = {}
    for k, v in catalog.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def audit_split(cache: Mapping[str, Any], catalog: Mapping[str, Any]) -> dict:
    split = str(cache["split"])
    n_mol = int(cache["n_molecules"])
    n_atoms = int(cache["atom_ptr"][-1])
    n_bonds = int(cache["bond_ptr"][-1])
    n_inst = int(cache["inst_ptr"][-1])
    if int(cache["atom_type"].numel()) != n_atoms:
        raise RuntimeError("atom count mismatch")
    if int(cache["pair_dist"].numel()) != int(cache["pair_ptr"][-1]):
        raise RuntimeError("pair count mismatch")
    if int(cache["pair_dist"].numel()) != int(
        (np.asarray(cache["n_atoms"], dtype=np.int64) ** 2).sum()
    ):
        raise RuntimeError("pair matrix total is not sum n^2")
    if int(cache["inst_nodes"].numel()) != int(cache["inst_node_ptr"][-1]):
        raise RuntimeError("instance node count mismatch")
    labels = np.asarray(cache["labels"], dtype=np.float32)
    if not np.isfinite(labels).all():
        raise RuntimeError("non-finite label")
    if int(cache["group_counts"].shape[0]) != n_mol:
        raise RuntimeError("group count rows")
    # coverage checks over the whole split
    ap = np.asarray(cache["atom_ptr"])
    bp = np.asarray(cache["bond_ptr"])
    pp = np.asarray(cache["pair_ptr"])
    bu = np.asarray(cache["bond_u"])
    bv = np.asarray(cache["bond_v"])
    cov = np.asarray(cache["pair_cov"])
    min_diag = 10**9
    min_edge = 10**9
    max_cov = 0
    covered_pairs = 0
    total_pairs = 0
    for i in range(n_mol):
        n = int(ap[i + 1] - ap[i])
        c = cov[pp[i] : pp[i + 1]].reshape(n, n)
        d = np.diag(c)
        min_diag = min(min_diag, int(d.min()))
        e = c[bu[bp[i] : bp[i + 1]].astype(np.int64), bv[bp[i] : bp[i + 1]].astype(np.int64)]
        if len(e):
            min_edge = min(min_edge, int(e.min()))
        max_cov = max(max_cov, int(c.max()))
        covered_pairs += int((c > 0).sum())
        total_pairs += n * n
    # instance mapping / type support
    inst_type = np.asarray(cache["inst_type"])
    inst_size = np.asarray(cache["inst_size"])
    inst_nodes = np.asarray(cache["inst_nodes"])
    inst_node_ptr = np.asarray(cache["inst_node_ptr"])
    if inst_type.size and (inst_type.min() < 0 or inst_type.max() >= int(catalog["n_types"])):
        raise RuntimeError("instance type id outside catalog")
    if inst_size.size and int(inst_size.sum()) != len(inst_nodes):
        raise RuntimeError("instance size / node total mismatch")
    # every instance node array has the representative type size
    tsize = np.asarray(catalog["type_size"])
    if inst_type.size:
        if not np.array_equal(inst_size, tsize[inst_type]):
            raise RuntimeError("instance size does not match type size")
    # each instance's nodes are distinct and in range of its molecule
    min_distinct = 10**9
    for k in range(min(len(inst_type), 5000)):
        nodes = inst_nodes[inst_node_ptr[k] : inst_node_ptr[k + 1]]
        min_distinct = min(min_distinct, len(set(int(x) for x in nodes)))
    return {
        "split": split,
        "n_molecules": n_mol,
        "n_atoms": n_atoms,
        "n_bonds": n_bonds,
        "n_instances": n_inst,
        "n_types_referenced": int(len(np.unique(inst_type))) if inst_type.size else 0,
        "n_unseen_instances": int((~np.asarray(cache["inst_seen_train"], dtype=bool)).sum()),
        "n_molecules_all_seen": int(
            (np.asarray(cache["mol_unseen_count"]) == 0).sum()
        ),
        "labels_mean": float(labels.mean()),
        "labels_std": float(labels.std()),
        "min_diag_coverage": int(min_diag),
        "min_edge_coverage": int(min_edge) if min_edge < 10**9 else None,
        "max_coverage_count": int(max_cov),
        "covered_pairs": int(covered_pairs),
        "total_pairs": int(total_pairs),
        "coverage_fraction": float(covered_pairs / max(total_pairs, 1)),
        "min_instance_nodes_distinct_sample": int(min_distinct),
        "label_sha256": C.sha256_array(labels),
    }


def prep(
    *,
    limit: int | None = None,
    tag: str = "",
    verbose: bool = True,
) -> dict:
    """Build train then valid against a single train-first exact catalogue."""
    C.CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    catalog = TypeCatalog()
    train = build_split("train", catalog, limit=limit, verbose=verbose)
    n_train_types = int(catalog.n_types)
    catalog.n_train_types = n_train_types
    valid = build_split("valid", catalog, limit=limit, verbose=verbose)

    support = np.bincount(
        np.asarray(train["inst_type"], dtype=np.int64),
        minlength=max(n_train_types, int(catalog.n_types)),
    ).astype(np.int32)[: int(catalog.n_types)]
    payload = catalog.to_payload(support_train=support)
    payload["meta"] = {
        "feature_version": FEATURE_VERSION,
        "n_train_types": int(n_train_types),
        "n_total_types": int(catalog.n_types),
        "n_valid_only_types": int(catalog.n_types - n_train_types),
        "n_train_instances": int(train["meta"]["n_instances"]),
        "n_valid_instances": int(valid["meta"]["n_instances"]),
        "identity": "rooted attributed induced-graph isomorphism (VF2 confirmed)",
        "wl_use": "candidate bucketing only; hash equality is never accepted as identity",
        "test_split_read": False,
        "created": C.utcnow(),
    }
    C.atomic_torch_save(payload, catalog_path(tag))

    trainsave = save_cache(train, "train", tag)
    validsave = save_cache(valid, "valid", tag)
    a_r = frozen_group_means(train)
    prep_doc = {
        "protocol": C.PROTOCOL,
        "version": C.PROTOCOL_VERSION,
        "feature_version": FEATURE_VERSION,
        "created": C.utcnow(),
        "config": {
            "limit": None if limit is None else int(limit),
            "tag": tag,
            "n_atom_types": N_ATOM_TYPES,
            "n_bond_types": N_BOND_TYPES,
            "n_bond_embedding_values": N_BOND_EMB,
            "n_distance_buckets": N_DIST_BUCKETS,
            "n_shell_values": N_SHELL,
            "group_names": list(GROUP_NAMES),
        },
        "catalog": {
            "path": str(catalog_path(tag)),
            "sha256": C.sha256_file(catalog_path(tag)),
            "n_train_types": int(n_train_types),
            "n_total_types": int(catalog.n_types),
            "n_valid_only_types": int(catalog.n_types - n_train_types),
            "train_instance_reuse_ratio": float(
                train["meta"]["n_instances"] / max(n_train_types, 1)
            ),
            "type_size_min": int(np.asarray(payload["type_size"]).min()),
            "type_size_max": int(np.asarray(payload["type_size"]).max()),
            "type_size_mean": float(np.asarray(payload["type_size"]).mean()),
            "support_hist": {
                str(k): int(v)
                for k, v in zip(
                    *np.unique(support, return_counts=True)
                )
            },
            "valid_only_support_zero": int((support == 0).sum()),
        },
        "splits": {
            "train": {
                "path": str(trainsave),
                "sha256": C.sha256_file(trainsave),
                "meta": train["meta"],
                "audit": audit_split(train, payload),
            },
            "valid": {
                "path": str(validsave),
                "sha256": C.sha256_file(validsave),
                "meta": valid["meta"],
                "audit": audit_split(valid, payload),
            },
        },
        "frozen_group_means_a_r": {
            name: float(a_r[i]) for i, name in enumerate(GROUP_NAMES)
        },
        "a_r_minimum": 1.0,
        "a_r_fit_split": "train",
        "valid_or_test_used_for_a_r": False,
        "total_seconds": float(time.perf_counter() - t0),
    }
    C.write_json(C.ANALYSIS / f"prep{('_' + tag) if tag else ''}.json", prep_doc)
    C.write_json(
        C.ANALYSIS / f"frozen_stats{('_' + tag) if tag else ''}.json",
        {
            "group_names": list(GROUP_NAMES),
            "a_r": {name: float(a_r[i]) for i, name in enumerate(GROUP_NAMES)},
            "fit_split": "train",
            "note": "a_r = mean true pair count per molecule over full Official Train, min 1; frozen before training",
        },
    )
    if verbose:
        C.log(
            f"[prep] types train={n_train_types} total={catalog.n_types} "
            f"train_inst={train['meta']['n_instances']} "
            f"valid_inst={valid['meta']['n_instances']} "
            f"a_r={a_r.tolist()} time={time.perf_counter() - t0:.1f}s"
        )
    return prep_doc


# ---------------------------------------------------------------------------
# historical k2 support grouping (descriptive only)
# ---------------------------------------------------------------------------


def _k1_k2_for_split(cache: Mapping[str, Any]) -> tuple[list[list[tuple]], list[list[tuple]]]:
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    at = np.asarray(cache["atom_type"], dtype=np.int64)
    bu = np.asarray(cache["bond_u"], dtype=np.int64)
    bv = np.asarray(cache["bond_v"], dtype=np.int64)
    bt = np.asarray(cache["bond_type"], dtype=np.int64)
    n_mol = int(cache["n_molecules"])
    k1_out, k2_out = [], []
    for i in range(n_mol):
        n = int(ap[i + 1] - ap[i])
        adj = [[] for _ in range(n)]
        for k in range(int(bp[i]), int(bp[i + 1])):
            u, v, t = int(bu[k]), int(bv[k]), int(bt[k])
            adj[u].append((v, t))
            adj[v].append((u, t))
        for a in adj:
            a.sort()
        k1 = [
            (int(at[ap[i] + v]), tuple(sorted((t, int(at[ap[i] + u])) for u, t in adj[v])))
            for v in range(n)
        ]
        k2 = [
            (int(at[ap[i] + v]), tuple(sorted((t, k1[u]) for u, t in adj[v])))
            for v in range(n)
        ]
        k1_out.append(k1)
        k2_out.append(k2)
    return k1_out, k2_out


def historical_k2_unseen(train_cache: Mapping[str, Any], valid_cache: Mapping[str, Any]) -> dict:
    """Old k2 (radius-2 nested content signature) support, for description only."""
    _, train_k2 = _k1_k2_for_split(train_cache)
    _, valid_k2 = _k1_k2_for_split(valid_cache)
    train_set: set[tuple] = set()
    for mol in train_k2:
        train_set.update(mol)
    frac = np.zeros(int(valid_cache["n_molecules"]), dtype=np.float64)
    flag = np.zeros(int(valid_cache["n_molecules"]), dtype=bool)
    n_atoms_unseen = 0
    n_atoms = 0
    for i, mol in enumerate(valid_k2):
        seen = np.asarray([k in train_set for k in mol], dtype=bool)
        frac[i] = float((~seen).mean()) if len(seen) else 0.0
        flag[i] = bool((~seen).any())
        n_atoms_unseen += int((~seen).sum())
        n_atoms += len(seen)
    ref_path = (
        C.REPO
        / "tracks/structural-sufficiency/zinc_restricted_adaptation_v1/analysis/reference_preds_valid.csv"
    )
    ref = {}
    if ref_path.exists():
        import csv

        with open(ref_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        ref_flag = np.asarray([int(r["signature_unseen"]) for r in rows], dtype=bool)
        ref_frac = np.asarray([float(r["r2_unseen_atom_frac"]) for r in rows], dtype=np.float64)
        ref = {
            "path": str(ref_path.relative_to(C.REPO)),
            "sha256": C.sha256_file(ref_path),
            "flag_mismatches": int((ref_flag != flag).sum()),
            "max_abs_frac_diff": float(np.max(np.abs(ref_frac - frac))) if len(ref_frac) else None,
            "n_rows": int(len(rows)),
        }
    return {
        "definition": (
            "k1(v)=(atom_type(v), sorted((bond_type, atom_type(u)))); "
            "k2(v)=(atom_type(v), sorted((bond_type, k1(u)))); "
            "unseen molecule = any atom whose k2 is absent from the train k2 set"
        ),
        "valid_k2_unseen_flag": flag.astype(np.int64),
        "valid_k2_unseen_frac": frac,
        "n_valid_unseen_molecules": int(flag.sum()),
        "n_valid_unseen_atoms": int(n_atoms_unseen),
        "n_valid_atoms": int(n_atoms),
        "reference_cross_check": ref,
        "usage": "supplementary description only; model/checkpoint selection never uses it",
    }


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", default="")
    args = p.parse_args(argv)
    doc = prep(limit=args.limit, tag=args.tag)
    C.log(doc["catalog"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
