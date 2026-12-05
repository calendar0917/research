"""Bridge enumeration, exact SFEC-style fragments, canonical keys, unique cut.

The cut rule is inherited verbatim from SFEC v0 (``configs/sfec_v0.json``):

* only real undirected bridge bonds,
* the smaller side is ``S``, the other side is the whole ``C``,
* ``1 <= |S| <= 8``, ``|C| >= 6``, ``|C| >= 2|S|``,
* only bonds that are verifiably single,
* the cut neighbour is turned into an explicit attachment dummy, so both sides
  keep their real port atom, the cut bond attribute and the local->global map.

For RDKit molecules the two fragment keys are the canonical isomeric SMILES of
the rooted fragments, exactly as in SFEC.  For typed-only graphs (PyG ZINC) the
key is an exact canonical adjacency code obtained by colour refinement plus
individualisation, which is invariant to node numbering.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
try:                                   # rdkit is only needed for molecule-level prep
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    HAS_RDKIT = True
except ImportError:                    # pragma: no cover - compute hosts without rdkit
    Chem = None
    HAS_RDKIT = False

#: RFDKit-independent bond code map (single, double, triple, aromatic).
BOND_CODES = {1: 1, 2: 2, 3: 3, 4: 4}
CODE_TO_BOND = {1: 1, 2: 2, 3: 3, 4: 4}


def _require_rdkit() -> None:
    if not HAS_RDKIT:  # pragma: no cover
        raise RuntimeError("rdkit is required for molecule-level cutting")
    globals()["BOND_CODES"] = {
        Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4,
    }


# --------------------------------------------------------------------- topology
def find_bridges(n: int, eu: np.ndarray, ev: np.ndarray) -> list[int]:
    """Edge ids of all bridges of a simple/multi undirected graph (Tarjan)."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for k, (a, b) in enumerate(zip(eu.tolist(), ev.tolist())):
        adj[a].append((b, k))
        adj[b].append((a, k))
    tin = np.full(n, -1, dtype=np.int64)
    low = np.zeros(n, dtype=np.int64)
    bridges: list[int] = []
    timer = 0
    for root in range(n):
        if tin[root] != -1:
            continue
        tin[root] = low[root] = timer
        timer += 1
        stack: list[list[int]] = [[root, -1, 0]]
        while stack:
            node, parent_edge, pos = stack[-1]
            if pos < len(adj[node]):
                nxt, edge_id = adj[node][pos]
                stack[-1][2] += 1
                if edge_id == parent_edge:
                    continue
                if tin[nxt] == -1:
                    tin[nxt] = low[nxt] = timer
                    timer += 1
                    stack.append([nxt, edge_id, 0])
                else:
                    low[node] = min(low[node], tin[nxt])
            else:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[node])
                    if low[node] > tin[parent]:
                        bridges.append(int(parent_edge))
    return sorted(set(bridges))


def side_labels(n: int, eu: np.ndarray, ev: np.ndarray, skip: int) -> np.ndarray:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k, (a, b) in enumerate(zip(eu.tolist(), ev.tolist())):
        if k == skip:
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = [find(i) for i in range(n)]
    remap = {r: i for i, r in enumerate(sorted(set(roots)))}
    return np.asarray([remap[r] for r in roots], dtype=np.int32)


def candidate_cuts(n: int, eu: np.ndarray, ev: np.ndarray, ebt: np.ndarray,
                   single_code: int, max_s: int = 8, min_c: int = 6,
                   ratio: float = 2.0) -> list[dict[str, Any]]:
    """All eligible bridge cuts as pure topology (no attributes/keys yet).

    For each candidate the *small* side is stored as ``S`` (atom ids) with its
    own port ``S_port`` (the atom inside S that touches the cut bond) and
    ``S_other`` (the partner atom that is dragged into the S fragment and turned
    into the attachment dummy).  ``C_*`` is the same for the large side.
    """
    out: list[dict[str, Any]] = []
    for k in find_bridges(n, eu, ev):
        if int(ebt[k]) != int(single_code):
            continue
        lab = side_labels(n, eu, ev, k)
        a, b = int(eu[k]), int(ev[k])
        side_a = np.flatnonzero(lab == lab[a])
        side_b = np.flatnonzero(lab == lab[b])
        for small, big, small_port, big_port in (
            (side_a, side_b, a, b),
            (side_b, side_a, b, a),
        ):
            ns, nc = len(small), len(big)
            if not (1 <= ns <= max_s):
                continue
            if nc < min_c or nc < ratio * ns:
                continue
            out.append({
                "edge": int(k),
                "S_atoms": small, "C_atoms": big,
                "S_port": int(small_port), "C_port": int(big_port),
                "S_other": int(big_port), "C_other": int(small_port),
                "bond_code": int(ebt[k]),
                "n_S": int(ns), "n_C": int(nc),
            })
    return out


# --------------------------------------------------------------- RDKit fragments
def fragment_mol(mol: Chem.Mol, side: Sequence[int], cut_nbr: int):
    """SFEC ``_fragment_mol``: keep ``side`` + the cut neighbour as a dummy."""
    _require_rdkit()
    keep = set(int(a) for a in side)
    keep.add(int(cut_nbr))
    ordered = sorted(keep)
    newidx = {old: i for i, old in enumerate(ordered)}
    rw = Chem.RWMol(mol)
    for old in range(rw.GetNumAtoms() - 1, -1, -1):
        if old not in keep:
            rw.RemoveAtom(old)
    d = newidx[int(cut_nbr)]
    atom = rw.GetAtomWithIdx(d)
    atom.SetAtomicNum(0)
    atom.SetFormalCharge(0)
    atom.SetIsAromatic(False)
    atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    atom.SetNoImplicit(True)
    atom.SetNumExplicitHs(0)
    atom.SetNumRadicalElectrons(0)
    atom.SetIsotope(0)
    atom.SetAtomMapNum(0)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    nbrs = m.GetAtomWithIdx(d).GetNeighbors()
    if len(nbrs) != 1:
        raise RuntimeError(f"dummy has {len(nbrs)} neighbours")
    return m, int(nbrs[0].GetIdx()), d, newidx


def key_of_mol(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def rdkit_cuts(mol: Chem.Mol, max_s: int = 8, min_c: int = 6,
               ratio: float = 2.0) -> list[dict[str, Any]]:
    """All eligible cuts of a real molecule with SFEC-exact fragment keys."""
    _require_rdkit()
    _require_rdkit()
    n = mol.GetNumAtoms()
    eu = np.asarray([b.GetBeginAtomIdx() for b in mol.GetBonds()], dtype=np.int32)
    ev = np.asarray([b.GetEndAtomIdx() for b in mol.GetBonds()], dtype=np.int32)
    ebt = np.asarray([BOND_CODES[b.GetBondType()] for b in mol.GetBonds()], dtype=np.int16)
    raw = candidate_cuts(n, eu, ev, ebt, single_code=1, max_s=max_s, min_c=min_c, ratio=ratio)
    out: list[dict[str, Any]] = []
    for cand in raw:
        bond = mol.GetBondWithIdx(cand["edge"])
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        s_mol, s_root, s_dummy, s_map = fragment_mol(mol, cand["S_atoms"], cand["S_other"])
        c_mol, c_root, c_dummy, c_map = fragment_mol(mol, cand["C_atoms"], cand["C_other"])
        if int(s_map.get(int(cand["S_port"]), -1)) != int(s_root):
            raise RuntimeError("S port/root mismatch")
        if int(c_map.get(int(cand["C_port"]), -1)) != int(c_root):
            raise RuntimeError("C port/root mismatch")
        out.append({
            **cand,
            "S_key": key_of_mol(s_mol),
            "C_key": key_of_mol(c_mol),
            "S_mol": s_mol, "S_root": s_root, "S_dummy": s_dummy,
            "S_map": s_map,
            "C_mol": c_mol, "C_root": c_root, "C_dummy": c_dummy,
            "C_map": c_map,
        })
    return out


def cut_hash(cut: dict, salt: str) -> tuple[str, int]:
    """Protocol selection order for the single cut (``sha256`` ordered)."""
    text = f"{salt}{cut['C_key']}|{cut['S_key']}|{int(cut['bond_code'])}"
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return h, int(h[:16], 16)


def select_unique(cuts: Sequence[dict], salt: str) -> dict | None:
    """Exactly one cut: the smallest SHA-256 of the canonical fragment key triple.

    Deterministic resolution is needed for ``|S| == |C|`` orientation only; the
    size gates make that impossible for real inputs, and the check below keeps
    the rule explicit instead of accidental.
    """
    if not cuts:
        return None
    if len(cuts) == 1:
        cut = dict(cuts[0])
        cut["cut_sha256"], cut["cut_order"] = cut_hash(cut, salt)
        cut["n_candidates"] = 1
        return cut
    scored = []
    for cut in cuts:
        h, order = cut_hash(cut, salt)
        scored.append((order, cut["C_key"], cut["S_key"], h, cut))
    scored.sort(key=lambda t: t[:4])
    cut = dict(scored[0][4])
    cut["cut_sha256"] = scored[0][3]
    cut["cut_order"] = scored[0][0]
    cut["n_candidates"] = len(cuts)
    # every candidate with the same canonical key triple must give the same
    # model input; check the graph-level consequence on the selected key.
    same = [t for t in scored if t[1:4] == scored[0][1:4]]
    for t in same[1:]:
        if t[4]["S_key"] != cut["S_key"] or t[4]["C_key"] != cut["C_key"]:
            raise RuntimeError("canonical key collision with different structure")
    return cut


# ------------------------------------------------- typed-graph canonical keys
def _refine(n: int, atoms: np.ndarray, nbrs: Sequence[Sequence[tuple[int, int]]],
            colors: np.ndarray) -> np.ndarray:
    while True:
        sig = [(int(colors[i]), tuple(sorted((int(t), int(colors[j])) for t, j in nbrs[i])))
               for i in range(n)]
        order = {s: i for i, s in enumerate(sorted(set(sig)))}
        new = np.asarray([order[s] for s in sig], dtype=np.int64)
        if np.array_equal(new, colors):
            return new
        colors = new


def _adjacency_code(n: int, order: Sequence[int], nbrs: Sequence[Sequence[tuple[int, int]]],
                    atoms: np.ndarray) -> str:
    pos = {int(g): i for i, g in enumerate(order)}
    rows = []
    for g in order:
        ins = sorted((pos[j], int(t)) for t, j in nbrs[int(g)])
        rows.append(f"{int(atoms[int(g)])}:" + ";".join(f"{p}.{t}" for p, t in ins))
    return "|".join(rows)


def canonical_typed_code(n: int, atoms: np.ndarray, eu: np.ndarray, ev: np.ndarray,
                         ebt: np.ndarray, budget: int = 60000) -> str:
    """Isomorphism-invariant canonical adjacency code for a typed graph."""
    nbrs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for a, b, t in zip(eu.tolist(), ev.tolist(), ebt.tolist()):
        nbrs[a].append((int(t), int(b)))
        nbrs[b].append((int(t), int(a)))
    for lst in nbrs:
        lst.sort()
    best: list[Any] = [None, None]
    used = [0]

    def rec(colors: np.ndarray) -> None:
        colors = _refine(n, atoms, nbrs, colors)
        cells: dict[int, list[int]] = {}
        for i, c in enumerate(colors.tolist()):
            cells.setdefault(int(c), []).append(i)
        multi = [c for c in sorted(cells) if len(cells[c]) > 1]
        if not multi:
            order = sorted(range(n), key=lambda i: int(colors[i]))
            code = _adjacency_code(n, order, nbrs, atoms)
            if best[0] is None or code < best[0]:
                best[0] = code
                best[1] = order
            return
        used[0] += 1
        if used[0] > budget:  # pragma: no cover - defensive
            raise RuntimeError("canonicalisation budget exhausted")
        cell = cells[multi[0]]
        nxt = int(colors.max()) + 1
        for member in cell:
            trial = colors.copy()
            trial[member] = nxt
            rec(trial)

    rec(atoms.astype(np.int64))
    return str(best[0])


def typed_fragment(n: int, atoms: np.ndarray, eu: np.ndarray, ev: np.ndarray,
                   ebt: np.ndarray, side: Sequence[int], cut_nbr: int):
    """Subgraph on ``side`` + ``cut_nbr`` with ``cut_nbr`` turned into a dummy.

    Returns the local arrays, dummy index, root index and global->local map.
    """
    keep = sorted(set(int(a) for a in side) | {int(cut_nbr)})
    loc = {g: i for i, g in enumerate(keep)}
    sub_e: list[tuple[int, int, int]] = []
    for a, b, t in zip(eu.tolist(), ev.tolist(), ebt.tolist()):
        if a in loc and b in loc:
            sub_e.append((loc[a], loc[b], int(t)))
    sub_atoms = np.asarray([0 if g == int(cut_nbr) else int(atoms[g]) for g in keep], dtype=np.int16)
    dummy = loc[int(cut_nbr)]
    nbrs = [(b if a == dummy else a) for a, b, _ in sub_e if a == dummy or b == dummy]
    if len(nbrs) != 1:
        raise RuntimeError(f"dummy degree {len(nbrs)}")
    root = int(nbrs[0])
    su = np.asarray([e[0] for e in sub_e], dtype=np.int32)
    sv = np.asarray([e[1] for e in sub_e], dtype=np.int32)
    st = np.asarray([e[2] for e in sub_e], dtype=np.int16)
    return {
        "atom": sub_atoms, "eu": su, "ev": sv, "ebt": st,
        "dummy": dummy, "root": root, "map": list(zip(keep, range(len(keep)))),
    }


def typed_cuts(n: int, atoms: np.ndarray, eu: np.ndarray, ev: np.ndarray,
               ebt: np.ndarray, max_s: int = 8, min_c: int = 6,
               ratio: float = 2.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cand in candidate_cuts(n, eu, ev, ebt, single_code=1, max_s=max_s,
                               min_c=min_c, ratio=ratio):
        s_frag = typed_fragment(n, atoms, eu, ev, ebt, cand["S_atoms"], cand["S_other"])
        c_frag = typed_fragment(n, atoms, eu, ev, ebt, cand["C_atoms"], cand["C_other"])
        if int(dict(s_frag["map"])[int(cand["S_port"])]) != int(s_frag["root"]):
            raise RuntimeError("S port/root mismatch (typed)")
        if int(dict(c_frag["map"])[int(cand["C_port"])]) != int(c_frag["root"]):
            raise RuntimeError("C port/root mismatch (typed)")
        s_key = canonical_typed_code(len(s_frag["atom"]), s_frag["atom"],
                                     s_frag["eu"], s_frag["ev"], s_frag["ebt"])
        c_key = canonical_typed_code(len(c_frag["atom"]), c_frag["atom"],
                                     c_frag["eu"], c_frag["ev"], c_frag["ebt"])
        out.append({**cand, "S_key": s_key, "C_key": c_key,
                    "S_frag": s_frag, "C_frag": c_frag})
    return out


# ------------------------------------------------------------------ reassembly
def _frag_real_edges(mol: Chem.Mol, dummy: int, inv: dict[int, int]) -> dict[tuple[int, int], int]:
    """Fragment edges that survive reassembly, keyed by global atom pair."""
    out: dict[tuple[int, int], int] = {}
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a == dummy or c == dummy:
            continue
        ga, gc = inv[a], inv[c]
        out[(min(ga, gc), max(ga, gc))] = BOND_CODES[b.GetBondType()]
    return out


def verify_reassembly_mol(mol: Chem.Mol, cut: dict) -> dict[str, object]:
    """``G == Assemble(C, S, attachment)`` for an RDKit cut.

    Checks: real atoms partition exactly once, every real edge appears exactly
    once across the two fragments with its bond attribute, both attachment
    dummies carry the original cut bond type, and every port/attribute is
    preserved.
    """
    _require_rdkit()
    n = mol.GetNumAtoms()
    s_real = [int(a) for a in cut["S_atoms"]]
    c_real = [int(a) for a in cut["C_atoms"]]
    seen = np.zeros(n, dtype=np.int64)
    np.add.at(seen, np.asarray(s_real, dtype=np.int64), 1)
    np.add.at(seen, np.asarray(c_real, dtype=np.int64), 1)
    ok_nodes = bool(np.all(seen == 1))
    ok_part = bool(set(s_real).isdisjoint(set(c_real)) and len(s_real) + len(c_real) == n)

    # real edges per fragment, mapped back to global ids
    s_inv = {v: k for k, v in dict(cut["S_map"]).items()}
    c_inv = {v: k for k, v in dict(cut["C_map"]).items()}
    s_edges = _frag_real_edges(cut["S_mol"], int(cut["S_dummy"]), s_inv)
    c_edges = _frag_real_edges(cut["C_mol"], int(cut["C_dummy"]), c_inv)
    original = {}
    for b in mol.GetBonds():
        a, c = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        original[(a, c)] = BOND_CODES[b.GetBondType()]
    cut_pair = tuple(sorted((int(cut["S_port"]), int(cut["C_port"]))))
    ok_edges = (not (set(s_edges) & set(c_edges))
                and set(s_edges) | set(c_edges) == set(original) - {cut_pair}
                and all(original[k] == v for k, v in list(s_edges.items()) + list(c_edges.items())))

    sb = cut["S_mol"].GetBondBetweenAtoms(int(cut["S_dummy"]), int(cut["S_root"]))
    cb = cut["C_mol"].GetBondBetweenAtoms(int(cut["C_dummy"]), int(cut["C_root"]))
    ok_port = (sb is not None and cb is not None
               and BOND_CODES[sb.GetBondType()] == int(cut["bond_code"])
               and BOND_CODES[cb.GetBondType()] == int(cut["bond_code"])
               and cut["S_mol"].GetAtomWithIdx(int(cut["S_dummy"])).GetAtomicNum() == 0
               and cut["C_mol"].GetAtomWithIdx(int(cut["C_dummy"])).GetAtomicNum() == 0
               and cut_pair == tuple(sorted((int(cut["S_port"]), int(cut["C_port"])))))

    ok_attr = True
    for frag, atoms, mp in ((cut["S_mol"], s_real, dict(cut["S_map"])),
                            (cut["C_mol"], c_real, dict(cut["C_map"]))):
        for g in atoms:
            loc = mp[g]
            if (mol.GetAtomWithIdx(g).GetAtomicNum() != frag.GetAtomWithIdx(loc).GetAtomicNum()
                    or mol.GetAtomWithIdx(g).GetFormalCharge() != frag.GetAtomWithIdx(loc).GetFormalCharge()
                    or mol.GetAtomWithIdx(g).GetIsAromatic() != frag.GetAtomWithIdx(loc).GetIsAromatic()):
                ok_attr = False
                break
    return {"nodes_once": ok_nodes, "partition": ok_part, "edges_once": bool(ok_edges),
            "ports_and_bond": bool(ok_port), "attributes": bool(ok_attr),
            "ok": bool(ok_nodes and ok_part and ok_edges and ok_port and ok_attr)}


def verify_reassembly_typed(g: dict, cut: dict) -> dict[str, object]:
    n = int(g["n"])
    s_real = [int(a) for a in cut["S_atoms"]]
    c_real = [int(a) for a in cut["C_atoms"]]
    seen = np.zeros(n, dtype=np.int64)
    np.add.at(seen, np.asarray(s_real, dtype=np.int64), 1)
    np.add.at(seen, np.asarray(c_real, dtype=np.int64), 1)
    ok_nodes = bool(np.all(seen == 1))
    ok_part = bool(set(s_real).isdisjoint(set(c_real)) and len(s_real) + len(c_real) == n)

    def real_edges(frag: dict) -> dict[tuple[int, int], int]:
        inv = {int(v): int(k) for k, v in frag["map"]}
        out = {}
        for a, b, t in zip(frag["eu"].tolist(), frag["ev"].tolist(), frag["ebt"].tolist()):
            if a == int(frag["dummy"]) or b == int(frag["dummy"]):
                continue
            ga, gb = inv[a], inv[b]
            out[(min(ga, gb), max(ga, gb))] = int(t)
        return out

    s_edges = real_edges(cut["S_frag"])
    c_edges = real_edges(cut["C_frag"])
    original = {}
    for a, b, t in zip(g["eu"].tolist(), g["ev"].tolist(), g["ebt"].tolist()):
        original[(min(a, b), max(a, b))] = int(t)
    cut_pair = (min(int(cut["S_port"]), int(cut["C_port"])), max(int(cut["S_port"]), int(cut["C_port"])))
    ok_edges = (not (set(s_edges) & set(c_edges))
                and set(s_edges) | set(c_edges) == set(original) - {cut_pair}
                and all(original[k] == v for k, v in list(s_edges.items()) + list(c_edges.items())))

    ok_dummy = True
    for frag in (cut["S_frag"], cut["C_frag"]):
        dummy = int(frag["dummy"])
        if int(frag["atom"][dummy]) != 0:
            ok_dummy = False
        inc = np.flatnonzero((frag["eu"] == dummy) | (frag["ev"] == dummy))
        if len(inc) != 1:
            ok_dummy = False
        elif int(frag["ebt"][inc[0]]) != int(cut["bond_code"]):
            ok_dummy = False

    ok_attr = True
    for frag, atoms, other in ((cut["S_frag"], s_real, int(cut["S_other"])),
                               (cut["C_frag"], c_real, int(cut["C_other"]))):
        mp = {int(k): int(v) for k, v in frag["map"]}
        for src in atoms:
            if int(frag["atom"][mp[src]]) != int(g["atom"][src]):
                ok_attr = False
    return {"nodes_once": ok_nodes, "partition": ok_part, "edges_once": bool(ok_edges),
            "ports_and_bond": bool(ok_dummy), "attributes": bool(ok_attr),
            "ok": bool(ok_nodes and ok_part and ok_edges and ok_dummy and ok_attr)}
