"""Lightweight CPU tests for the frozen predicate/identity definitions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import sfd_data as D  # noqa: E402


def synthetic_cache():
    # 4 atoms: C-C single, C-C single, C-N double, C-C single (not a cycle).
    return {
        "n_molecules": 1,
        "atom_ptr": np.array([0, 4], dtype=np.int64),
        "bond_ptr": np.array([0, 4], dtype=np.int64),
        "junc_ptr": np.array([0, 2], dtype=np.int64),
        "atom_type": np.array([0, 0, 0, 2], dtype=np.int64),
        "bond_type": np.array([1, 1, 2, 1], dtype=np.int64),
        "bond_index": np.array([[0, 1], [0, 2], [0, 3], [1, 2]], dtype=np.int64),
        "junc_bond": np.array([[0, 1], [0, 2]], dtype=np.int64),
        "junc_index": np.array([[1, 0, 2], [1, 0, 3]], dtype=np.int64),
    }


def test_descriptors_and_incidence():
    d = D.bond_descriptors(synthetic_cache())
    assert d["n_bonds"] == 4
    assert d["n_incident"].tolist() == [2, 1, 1, 0]
    assert d["endpoint_lo"].tolist() == [0, 0, 0, 0]
    assert d["endpoint_hi"].tolist() == [0, 0, 2, 0]
    # every junction touches exactly its two physical bonds
    assert sorted(d["inc_bond"].tolist()) == [0, 0, 1, 2]


def test_rule_keys_and_application_roundtrip():
    d = D.bond_descriptors(synthetic_cache())
    lib = D.freeze_library(d, min_side_frac=0.0, min_side_molecules=0)
    assert lib["rules"], "synthetic library must not be empty"
    for r in lib["rules"]:
        mask = D.apply_rule(d, r)
        assert int(mask.sum()) == r["train"]["n_pos_bonds"]
        assert len(r["key"]) > 0
    assert D.verify_library(d, lib)["ok"]


def test_split_is_deterministic_and_label_blind():
    a = D.split_abc(100)
    b = D.split_abc(100)
    for k in ("A", "B", "C"):
        assert np.array_equal(a[k], b[k])
    assert len(a["A"]) + len(a["B"]) + len(a["C"]) == 100
    assert len(set(a["A"]) & set(a["B"])) == 0
    assert len(set(a["A"]) & set(a["C"])) == 0
    assert len(set(a["B"]) & set(a["C"])) == 0


def test_identity_distinguishes_incident_junctions():
    d = D.bond_descriptors(synthetic_cache())
    ident = D.bond_identity(d)
    # bond 3 has no incident junction, so it cannot share an identity with 0-2
    assert ident["ids"][3] != ident["ids"][0]
    # bond 1 and bond 2 have different bond types / endpoints
    assert len({int(x) for x in ident["ids"]}) >= 3
