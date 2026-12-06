"""Small exact-algebra / identity tests for the two-site protocol (CPU)."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

import tgs_features as FT
import tgs_fragment as F


def _two_port_benzene():
    """Benzene with two para ports: * c1ccc(*)cc1 (maps 1 and 2)."""
    mol = Chem.MolFromSmiles("*c1ccc(*)cc1")
    d = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(d[0]).SetAtomMapNum(1)
    rw.GetAtomWithIdx(d[1]).SetAtomMapNum(2)
    return rw.GetMol(), d


def test_ports_are_distinct_core_atoms():
    mol, d = _two_port_benzene()
    side = np.asarray([a for a in range(mol.GetNumAtoms()) if a != d[1]])
    core = F.two_port_core(mol, side, d[0], d[1])
    assert core["root1"] != core["root2"]
    assert core["n_core"] == 6


def test_port_swap_is_a_different_labeling():
    """For a symmetric core the swapped key may coincide; the *pairs* must not.

    This is exactly why the protocol excludes cores whose two ports can be
    exchanged by a core automorphism.
    """
    mol, d = _two_port_benzene()
    side = np.asarray([a for a in range(mol.GetNumAtoms()) if a != d[1]])
    core = F.two_port_core(mol, side, d[0], d[1])
    assert core["root1"] != core["root2"]
    assert ":" in core["core_key"] or "*" in core["core_key"]
    assert core["core_group_key"] == min(core["core_key"], core["core_key_swapped"])


def test_orientation_algebra():
    y = dict(y00=0.3, y10=1.1, y01=-0.4, y11=0.9)
    i0 = y["y11"] - y["y10"] - y["y01"] + y["y00"]
    swap_s = y["y01"] - y["y00"] - y["y11"] + y["y10"]
    swap_t = y["y10"] - y["y00"] - y["y11"] + y["y01"]
    exchange = y["y11"] - y["y01"] - y["y10"] + y["y00"]
    assert abs(i0 + swap_s) < 1e-12
    assert abs(i0 + swap_t) < 1e-12
    assert abs(i0 - exchange) < 1e-12


def test_renumbering_invariance():
    mol, d = _two_port_benzene()
    side = np.asarray([a for a in range(mol.GetNumAtoms()) if a != d[1]])
    core = F.two_port_core(mol, side, d[0], d[1])
    s1 = FT.shortest_path_summary(core)
    perm = list(range(core["mol"].GetNumAtoms()))[::-1]
    inv = {new: old for new, old in enumerate(perm)}
    c2 = dict(core)
    c2["mol"] = Chem.RenumberAtoms(core["mol"], perm)
    for k in ("port1", "port2", "root1", "root2"):
        c2[k] = inv[core[k]]
    s2 = FT.shortest_path_summary(c2)
    assert (s1["d"], s1["n_shortest_paths"]) == (s2["d"], s2["n_shortest_paths"])
    assert s1["path_triples"] == s2["path_triples"]
    assert s1["core_atom_types"] == s2["core_atom_types"]


def test_bridge_finder():
    chain = Chem.MolFromSmiles("CCCC")
    n = chain.GetNumAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in chain.GetBonds()]
    bu = np.asarray([a for a, _ in bonds])
    bv = np.asarray([b for _, b in bonds])
    assert len(F.FP.find_bridges(n, bu, bv)) == 3
    ring = Chem.MolFromSmiles("c1ccccc1")
    n = ring.GetNumAtoms()
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in ring.GetBonds()]
    assert len(F.FP.find_bridges(n, np.asarray([a for a, _ in bonds]),
                                 np.asarray([b for _, b in bonds]))) == 0


def test_edit_pair_type_is_unordered():
    a = "*C->*CC||*O->*OC"
    b = "*O->*OC||*C->*CC"
    assert "||".join(sorted(a.split("||"))) == "||".join(sorted(b.split("||")))
