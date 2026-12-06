"""Exact two-port fragment identity and three-fragment reassembly.

The bridge finder, component labeller, rooted-fragment constructor and one-cut
reassembly check are the frozen historical implementations in
``structural_functional_equivalence_v0/code/sfec_pcqm.py``; they are imported
read-only.  This module adds only what a *two-port* edit needs:

* a canonical core key that carries **two explicitly ordered ports** (RDKit atom
  map numbers 1 and 2 on the two dummies), so node renumbering is invariant and
  a port swap is a different key;
* a port-swapped key used to group cores independent of port numbering;
* a three-fragment assembly used to prove ``Assemble(C,S,T) == original``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem, RDLogger

import sfec_pcqm as FP  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PORT1_MAP = 1
PORT2_MAP = 2


def _blank_dummy(atom: Chem.Atom, map_num: int = 0) -> None:
    atom.SetAtomicNum(0)
    atom.SetFormalCharge(0)
    atom.SetIsAromatic(False)
    atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    atom.SetNoImplicit(True)
    atom.SetNumExplicitHs(0)
    atom.SetNumRadicalElectrons(0)
    atom.SetIsotope(0)
    atom.SetAtomMapNum(int(map_num))


def _canon_mapkey(mol: Chem.Mol, port1: int, port2: int) -> str:
    """Canonical isomeric SMILES with the two ports tagged 1 and 2."""
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(int(port1)).SetAtomMapNum(PORT1_MAP)
    rw.GetAtomWithIdx(int(port2)).SetAtomMapNum(PORT2_MAP)
    return Chem.MolToSmiles(rw.GetMol(), isomericSmiles=True, canonical=True)


def two_port_core(mol: Chem.Mol, side: np.ndarray, dummy_idx: int, cut_nbr: int) -> dict[str, Any]:
    """Keep ``side`` (which contains the port-1 dummy) plus the cut neighbour.

    The cut neighbour becomes port 2.  Returns the fragment mol, both canonical
    keys, the port bond types and the two attachment atoms.
    """
    keep = set(int(a) for a in side)
    keep.add(int(cut_nbr))
    if int(dummy_idx) not in keep:
        raise RuntimeError("port-1 dummy outside the kept side")
    ordered = sorted(keep)
    newidx = {old: i for i, old in enumerate(ordered)}
    rw = Chem.RWMol(mol)
    for old in range(rw.GetNumAtoms() - 1, -1, -1):
        if old not in keep:
            rw.RemoveAtom(old)
    p1 = int(newidx[int(dummy_idx)])
    p2 = int(newidx[int(cut_nbr)])
    _blank_dummy(rw.GetAtomWithIdx(p2), PORT2_MAP)
    rw.GetAtomWithIdx(p1).SetAtomMapNum(PORT1_MAP)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    # the port-2 dummy keeps exactly one neighbour: the attachment atom in C0
    nbrs = m.GetAtomWithIdx(p2).GetNeighbors()
    if len(nbrs) != 1:
        raise RuntimeError("port-2 dummy does not have exactly one neighbour")
    root2 = int(nbrs[0].GetIdx())
    nbrs1 = m.GetAtomWithIdx(p1).GetNeighbors()
    if len(nbrs1) != 1:
        raise RuntimeError("port-1 dummy does not have exactly one neighbour")
    root1 = int(nbrs1[0].GetIdx())
    if root1 == root2:
        raise RuntimeError("both ports resolve to the same core atom")
    b1 = int(FP.bond_code(m.GetBondBetweenAtoms(p1, root1)))
    b2 = int(FP.bond_code(m.GetBondBetweenAtoms(p2, root2)))
    key = _canon_mapkey(m, p1, p2)
    swapped = _canon_mapkey(m, p2, p1)
    return {
        "mol": m,
        "port1": p1,
        "port2": p2,
        "root1": root1,
        "root2": root2,
        "bond_type1": b1,
        "bond_type2": b2,
        "core_key": key,
        "core_key_swapped": swapped,
        "core_group_key": min(key, swapped),
        "n_core": int(m.GetNumAtoms() - 2),
    }


def cut_all_pendants(mol: Chem.Mol) -> list[dict[str, Any]]:
    """Every second bridge cut of a one-port context graph.

    Only real single bonds are cut (the frozen SFEC convention).  A cut is kept
    when the pendant (the side *not* containing the port-1 dummy) has 1..8
    atoms and the remaining core has at least 4 real atoms.
    """
    n = int(mol.GetNumAtoms())
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return []
    dummy = int(dummies[0])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    bu = np.asarray([a for a, _ in bonds], dtype=np.int64)
    bv = np.asarray([b for _, b in bonds], dtype=np.int64)
    out: list[dict[str, Any]] = []
    for eid in FP.find_bridges(n, bu, bv):
        bond = mol.GetBondWithIdx(int(eid))
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        a, b = int(bu[eid]), int(bv[eid])
        lab = FP.component_labels(n, bu, bv, skip_edge=int(eid))
        side_a = np.flatnonzero(lab == lab[a])
        side_b = np.flatnonzero(lab == lab[b])
        if int(dummy) in side_a:
            core_side, pend_side, core_nbr, pend_nbr = side_a, side_b, a, b
        elif int(dummy) in side_b:
            core_side, pend_side, core_nbr, pend_nbr = side_b, side_a, b, a
        else:  # pragma: no cover - the dummy is always in one component
            continue
        n_t = int(len(pend_side))
        n_c = int(len(core_side))
        if not (MIN_PENDANT <= n_t <= MAX_PENDANT and n_c >= MIN_CORE_ATOMS):
            continue
        t_key, t_mol, t_root = FP._rooted_key(mol, pend_side, core_nbr)
        try:
            core = two_port_core(mol, core_side, dummy, pend_nbr)
        except Exception:
            continue
        out.append(
            {
                "t_key": t_key,
                "t_mol": t_mol,
                "t_root": int(t_root),
                "n_t": n_t,
                "n_core": core["n_core"],
                "core": core,
                "cut_id": int(eid),
                "port2_bond_type": int(core["bond_type2"]),
            }
        )
    return out


MIN_PENDANT = 1
MAX_PENDANT = 8
MIN_CORE_ATOMS = 4


def assemble3(core: dict[str, Any], s_mol: Chem.Mol, t_mol: Chem.Mol, *, stereo: bool = True) -> str:
    """Assemble ``C0 + S + T`` and return the canonical isomeric SMILES.

    Each fragment carries exactly one dummy per port.  The fragment order is
    fixed, so dummy identity is positional and never derived from an atom map
    that could collide across fragments.
    """
    c = core["mol"]
    n_c, n_s = int(c.GetNumAtoms()), int(s_mol.GetNumAtoms())
    comb = Chem.RWMol(Chem.CombineMols(Chem.CombineMols(c, s_mol), t_mol))
    d_c = [core["port1"], core["port2"]]
    d_s = [n_c + d for d in _dummy_indices(s_mol)]
    off_t = n_c + n_s
    d_t = [off_t + d for d in _dummy_indices(t_mol)]
    all_d = d_c + d_s + d_t
    roots = []
    for d in all_d:
        nbrs = comb.GetAtomWithIdx(int(d)).GetNeighbors()
        if len(nbrs) != 1:
            return ""
        roots.append(int(nbrs[0].GetIdx()))
    removed = sorted(all_d)
    keep_shift = {r: r - sum(1 for d in removed if d < r) for r in roots}
    roots = [keep_shift[r] for r in roots]
    for d in sorted(removed, reverse=True):
        comb.RemoveAtom(int(d))
    try:
        comb.AddBond(roots[0], roots[2], _bondtype(core["bond_type1"]))
        comb.AddBond(roots[1], roots[3], _bondtype(core["bond_type2"]))
    except Exception:
        return ""
    m = comb.GetMol()
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return ""
    return Chem.MolToSmiles(m, isomericSmiles=bool(stereo), canonical=True)


def _dummy_indices(mol: Chem.Mol) -> list[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]


def _bondtype(code: int) -> Chem.BondType:
    return {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
    }.get(int(code), Chem.BondType.SINGLE)


def graph_smiles(smiles: str) -> str:
    """Stereo-free canonical SMILES of a molecule string (graph identity)."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
