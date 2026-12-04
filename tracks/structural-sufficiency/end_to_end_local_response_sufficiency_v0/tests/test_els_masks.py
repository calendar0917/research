"""Data-free checks of the frozen masks and initialisation geometry."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import els_common as C


def test_raw_node_mask_is_the_whitelist():
    mask = C.node_input_mask("RAW")
    assert mask.shape == (60,)
    assert np.flatnonzero(mask).tolist() == list(range(28))
    assert not mask[28:].any()


def test_raw_edge_mask_is_bond_class_only():
    mask = C.edge_input_mask("RAW")
    assert mask.shape == (13,)
    assert np.flatnonzero(mask).tolist() == [0, 1, 2, 3, 4]


def test_inherited_masks_are_all_true():
    assert C.node_input_mask("INHERITED").all()
    assert C.edge_input_mask("INHERITED").all()


def test_part_a_blocks():
    assert C.PART_A_BLOCKS["SN-V"] == ("sum", "mean", "second_moment", "size")
    assert C.PART_A_BLOCKS["SN-Q"] == ("sum", "mean", "learned_pooling", "size")
    sn_v = C.part_a_block_mask("SN-V")
    sn_q = C.part_a_block_mask("SN-Q")
    assert sn_v.sum() == 3 * 128 + 2
    assert sn_q.sum() == 3 * 128 + 2
    assert not np.array_equal(sn_v, sn_q)


def test_reader_masks():
    full = C.reader_mask("FULL")
    sn_d = C.reader_mask("SN-D")
    assert full.all()
    assert int(sn_d.sum()) == 514
    lo, hi = C.BLOCKS["global"]
    assert not sn_d[lo:hi].any()


def test_nested_orthonormal_projection():
    ortho = C.GM.ortho_tensor().cpu().numpy()
    assert np.max(np.abs(ortho @ ortho.T - np.eye(128))) <= 1e-5
    w4 = C.GM.Bottleneck(4).weight.detach().cpu().numpy()
    w128 = C.GM.Bottleneck(128).weight.detach().cpu().numpy()
    assert np.array_equal(w4, w128[:4])
    assert np.array_equal(w128, ortho)


def test_audit_layout():
    from feature_spec import build_spec

    spec = build_spec("lipo_v1")
    rows = C.input_audit_rows(spec)
    kept = [r for r in rows if r["raw"]]
    assert {(r["tensor"], r["field"], r["offset"], r["dim"]) for r in kept} == {
        ("atom_feat", "atom_type", 0, 16),
        ("atom_feat", "formal_charge", 16, 6),
        ("atom_feat", "n_hydrogens", 22, 6),
        ("bond_feat", "bond_class", 0, 5),
    }
    assert sum(r["dim"] for r in rows if r["tensor"].startswith("atom")) == 60
    assert sum(r["dim"] for r in rows if r["tensor"] == "bond_feat") == 13
