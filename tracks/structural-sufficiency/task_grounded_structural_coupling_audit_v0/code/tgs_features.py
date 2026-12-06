"""Label-blind structural features of a frozen two-site rectangle.

Everything here is computed from the canonical fragment keys and the two-port
core graph.  No label, model output or error is read.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from rdkit import Chem

import tgs_common as C
import tgs_fragment as F


def atom_type(atom: Chem.Atom) -> str:
    return (
        f"{atom.GetAtomicNum()},{atom.GetFormalCharge()},"
        f"{int(atom.GetIsAromatic())},{atom.GetTotalNumHs()}"
    )


def bond_type(bond: Chem.Bond) -> str:
    return str(int(bond_type_code(bond)))


def bond_type_code(bond: Chem.Bond) -> int:
    t = bond.GetBondType()
    if t == Chem.BondType.SINGLE:
        return 1
    if t == Chem.BondType.DOUBLE:
        return 2
    if t == Chem.BondType.TRIPLE:
        return 3
    if t == Chem.BondType.AROMATIC:
        return 4
    return 5


def core_graph(core: dict[str, Any]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Real atoms of the two-port core plus its bonds (dummies removed)."""
    mol = core["mol"]
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    remap = {old: i for i, old in enumerate(keep)}
    edges = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in remap and v in remap:
            edges.append((remap[u], remap[v], bond_type_code(b)))
    return keep, np.asarray(edges, dtype=np.int64).reshape(-1, 3), mol


def _bcc_labels(n: int, edges: np.ndarray) -> np.ndarray:
    """Edge-biconnected (2-edge-connected) component label per real core atom."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # bridges split 2-edge-connected components
    bridges = set()
    adj2: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
    for e, (a, b, t) in enumerate(edges.tolist()):
        adj2[a].append((b, t, e))
        adj2[b].append((a, t, e))
    tin = [-1] * n
    low = [0] * n
    timer = 0
    for root in range(n):
        if tin[root] != -1:
            continue
        tin[root] = low[root] = timer
        timer += 1
        stack = [[root, -1, 0]]
        while stack:
            node, pe, pos = stack[-1]
            if pos < len(adj2[node]):
                nxt, _, eid = adj2[node][pos]
                stack[-1][2] += 1
                if eid == pe:
                    continue
                if tin[nxt] == -1:
                    tin[nxt] = low[nxt] = timer
                    timer += 1
                    stack.append([nxt, eid, 0])
                else:
                    low[node] = min(low[node], tin[nxt])
            else:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[node])
                    if low[node] > tin[p]:
                        bridges.add(int(pe))
    for e, (a, b, t) in enumerate(edges.tolist()):
        if e in bridges:
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.asarray([find(i) for i in range(n)], dtype=np.int64)


def shortest_path_summary(core: dict[str, Any]) -> dict[str, Any]:
    """Exact all-shortest-path summary between the two ports.

    Uses the shortest-path DAG and forward/backward path counts.  Every
    statistic is a weighted frequency over all shortest paths, so it is
    invariant to atom renumbering and does not pick one number-dependent path.
    """
    keep, edges, mol = core_graph(core)
    remap = {old: i for i, old in enumerate(keep)}
    s = remap[int(core["root1"])]
    t = remap[int(core["root2"])]
    n = len(keep)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for a, b, bt in edges.tolist():
        adj[a].append((b, bt))
        adj[b].append((a, bt))
    INF = 10 ** 9
    dist_s = [INF] * n
    dist_s[s] = 0
    frontier = [s]
    while frontier:
        nxt = []
        for u in frontier:
            for v, _ in adj[u]:
                if dist_s[v] == INF:
                    dist_s[v] = dist_s[u] + 1
                    nxt.append(v)
        frontier = nxt
    if dist_s[t] >= INF:
        return {}
    d = int(dist_s[t])
    dist_t = [INF] * n
    dist_t[t] = 0
    frontier = [t]
    while frontier:
        nxt = []
        for u in frontier:
            for v, _ in adj[u]:
                if dist_t[v] == INF:
                    dist_t[v] = dist_t[u] + 1
                    nxt.append(v)
        frontier = nxt
    # distance layers are exact; counts are exact integers
    fwd = [0] * n
    fwd[s] = 1
    order = sorted(range(n), key=lambda z: dist_s[z])
    for u in order:
        if dist_s[u] >= d:
            continue
        for v, _ in adj[u]:
            if dist_s[v] == dist_s[u] + 1:
                fwd[v] += fwd[u]
    bwd = [0] * n
    bwd[t] = 1
    order = sorted(range(n), key=lambda z: -dist_t[z])
    for v in order:
        if dist_t[v] >= d:
            continue
        for u, _ in adj[v]:
            if dist_t[u] == dist_t[v] + 1:
                bwd[u] += bwd[v]
    total = int(fwd[t])
    if total <= 0:
        return {}
    atoms: Counter[str] = Counter()
    bonds: Counter[str] = Counter()
    triples: Counter[str] = Counter()
    for u in range(n):
        if dist_s[u] + dist_t[u] != d:
            continue
        w = fwd[u] * bwd[u]
        if w:
            atoms[atom_type(mol.GetAtomWithIdx(int(keep[u])))] += w
    for a, b, bt in edges.tolist():
        if dist_s[a] + 1 + dist_t[b] == d:
            u, v = a, b
        elif dist_s[b] + 1 + dist_t[a] == d:
            u, v = b, a
        else:
            continue
        w = fwd[u] * bwd[v]
        if not w:
            continue
        bonds[str(int(bt))] += w
        triples[
            f"{atom_type(mol.GetAtomWithIdx(int(keep[u])))}|{int(bt)}|"
            f"{atom_type(mol.GetAtomWithIdx(int(keep[v])))}"
        ] += w
    bcc = _bcc_labels(n, edges)
    return {
        "d": d,
        "d_bin": C.dist_bin(d),
        "n_shortest_paths": total,
        "log1p_paths": float(np.log1p(total)),
        "same_biconnected": bool(bcc[s] == bcc[t] and s != t),
        "path_atoms": {k: v / total for k, v in atoms.items()},
        "path_bonds": {k: v / total for k, v in bonds.items()},
        "path_triples": {k: v / total for k, v in triples.items()},
        "port_atom_types": [
            atom_type(mol.GetAtomWithIdx(int(core["root1"]))),
            atom_type(mol.GetAtomWithIdx(int(core["root2"]))),
        ],
        "port_degrees": [
            int(mol.GetAtomWithIdx(int(core["root1"])).GetDegree()) - 1,
            int(mol.GetAtomWithIdx(int(core["root2"])).GetDegree()) - 1,
        ],
        "port_onehop": [
            _onehop(mol, int(core["root1"]), int(core["port1"])),
            _onehop(mol, int(core["root2"]), int(core["port2"])),
        ],
        "core_atom_types": dict(
            Counter(atom_type(mol.GetAtomWithIdx(int(keep[i]))) for i in range(n))
        ),
        "core_n_atoms": n,
        "core_n_bonds": int(len(edges)),
    }


def _onehop(mol: Chem.Mol, root: int, port_dummy: int) -> dict[str, int]:
    out: Counter[str] = Counter()
    atom = mol.GetAtomWithIdx(int(root))
    for bond in atom.GetBonds():
        other = bond.GetOtherAtomIdx(int(root))
        if other == int(port_dummy):
            continue
        oa = mol.GetAtomWithIdx(int(other))
        out[f"{bond_type(bond)}|{atom_type(oa)}"] += 1
    return dict(out)


def fragment_shape(key: str) -> dict[str, int]:
    mol = Chem.MolFromSmiles(str(key))
    if mol is None:
        return {"n_atoms": 0, "n_bonds": 0}
    heavy = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 0)
    return {"n_atoms": int(heavy), "n_bonds": int(mol.GetNumBonds()) - (mol.GetNumAtoms() - heavy)}
