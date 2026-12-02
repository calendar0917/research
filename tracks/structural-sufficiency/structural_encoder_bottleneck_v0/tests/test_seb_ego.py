"""Data-independent tests for the ego engine and the widened-trunk arithmetic.

Run from the repository root:

    uv run --no-sync pytest -q tracks/structural-sufficiency/structural_encoder_bottleneck_v0/tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import seb_common as C  # noqa: E402
import seb_ego as E  # noqa: E402


def _path(size: int):
    u = np.arange(size - 1, dtype=np.int64)
    v = u + 1
    return u, v


def test_radius_two_balls_on_a_path():
    u, v = _path(7)
    st = E.build_molecule_ego(u, v, 7, 2)
    sizes = np.diff(st.ego_node_ptr)
    assert sizes.tolist() == [3, 4, 5, 5, 5, 4, 3]
    assert st.node_local[st.ego_node_ptr[0]:st.ego_node_ptr[1]].tolist() == [0, 1, 2]
    assert st.node_local[st.ego_node_ptr[3]:st.ego_node_ptr[4]].tolist() == [1, 2, 3, 4, 5]
    assert st.root_pos.tolist() == [0, 1, 2, 2, 2, 2, 2]
    # every induced bond appears twice, forward and reverse
    for ego in range(7):
        e0, e1 = st.ego_edge_ptr[ego], st.ego_edge_ptr[ego + 1]
        bonds = st.edge_bond_local[e0:e1]
        assert bonds.size % 2 == 0
        counts = np.bincount(bonds, minlength=u.size)
        induced = 0
        ball = set(st.node_local[st.ego_node_ptr[ego]:st.ego_node_ptr[ego + 1]])
        for a, b in zip(u, v):
            induced += int(a in ball and b in ball)
        assert (counts == 2).sum() == induced


def test_full_molecule_ego_has_one_ball():
    u, v = _path(6)
    st = E.build_molecule_ego(u, v, 6, None)
    assert st.n_egos == 1
    assert st.node_local.tolist() == list(range(6))
    assert st.atom_root_row.tolist() == list(range(6))
    assert st.edge_pos_src.size == 2 * u.size
    assert st.ego_edge_ptr.tolist() == [0, 2 * u.size]


def test_disconnected_component():
    u = np.asarray([0, 1], dtype=np.int64)
    v = np.asarray([1, 2], dtype=np.int64)
    st = E.build_molecule_ego(u, v, 6, 2)
    # atoms 3..5 are isolated: their ego is only the root itself
    sizes = np.diff(st.ego_node_ptr)
    assert sizes.tolist()[:3] == [3, 3, 3]
    assert sizes.tolist()[3:] == [1, 1, 1]


class _FakeMolecule:
    def __init__(self, n_atoms: int, n_bonds: int, st):
        self.n_atoms = n_atoms
        self.n_bonds = n_bonds
        self._st = st

    def __getattr__(self, item):
        return getattr(self._st, item)


def test_batch_assembly_offsets_and_roots():
    stx = E.build_molecule_ego(*_path(4), 4, 2)
    sty = E.build_molecule_ego(*_path(3), 3, 2)
    index = E.EgoIndex({"train": [_FakeMolecule(4, 3, stx), _FakeMolecule(3, 2, sty)]})
    ego = index.build(0, np.asarray([1, 0], dtype=np.int64), torch.device("cpu"))
    assert ego.n_atoms == 7
    assert ego.n_egos == 7
    assert ego.n_edges == (stx.edge_pos_src.size + sty.edge_pos_src.size)
    # root rows are one per atom, in atom order
    assert torch.equal(ego.node_atom[ego.root_rows], torch.arange(7))
    assert torch.unique(ego.root_rows).numel() == 7
    # edge endpoints stay inside their molecule's atom block
    assert int(ego.node_atom[ego.edge_index[0]].max()) < 7
    assert int(ego.node_atom[ego.edge_index[1]].max()) < 7
    # the second molecule's atoms are offset by the first molecule's 4 atoms
    assert sorted(set(ego.node_atom.tolist())) == list(range(7))


def test_root_batch_norm_matches_torch_batch_norm():
    torch.manual_seed(0)
    bn_ref = nn.BatchNorm1d(6)
    bn = nn.BatchNorm1d(6)
    bn.load_state_dict(bn_ref.state_dict())
    bn_ref.train()
    bn.train()
    x = torch.randn(20, 6)
    rows = torch.as_tensor([0, 2, 4, 6, 8, 10, 12, 14, 16, 18], dtype=torch.long)
    out_ref = bn_ref(x.index_select(0, rows))
    out = E.root_batch_norm(bn, x, rows).index_select(0, rows)
    assert torch.allclose(out, out_ref, atol=1e-6, rtol=1e-6)
    for key in ("running_mean", "running_var"):
        assert torch.allclose(getattr(bn, key), getattr(bn_ref, key), atol=1e-6, rtol=1e-6)
    # eval uses the running statistics only
    bn.eval()
    bn_ref.eval()
    assert torch.allclose(E.root_batch_norm(bn, x, rows), bn_ref(x), atol=1e-6, rtol=1e-6)


def test_root_batch_norm_gradient_flows_through_statistics():
    torch.manual_seed(0)
    bn = nn.BatchNorm1d(4)
    bn.train()
    x = torch.randn(9, 4, requires_grad=True)
    rows = torch.as_tensor([0, 3, 6], dtype=torch.long)
    out = E.root_batch_norm(bn, x, rows)
    out.pow(2).sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert float(x.grad.abs().sum()) > 0.0


def test_parameter_arithmetic():
    mlp = 433 * 396 + 396 + 396 * 128 + 128
    norm = 2 * 128
    old = 433 * 192 + 192 + 192 * 64 + 64 + 2 * 64
    # inherited LCRC encoder without the local MLP/LN
    assert C.L_WIDE_ENCODER_PARAMS - (mlp + norm) == 213376 - old
    assert C.L_WIDE_TOTAL_PARAMS == 464153
    assert C.GX_FIXED_TOTAL_PARAMS == 464134
    assert C.L_WIDE_TOTAL_PARAMS - C.GX_FIXED_TOTAL_PARAMS == 19
    assert C.READER_PARAMS == 123649


def test_masks_are_per_physical_atom():
    """Identical copies of an atom must share the dropout mask."""

    class _Drop:
        p = 0.1

    from types import SimpleNamespace

    arm = SimpleNamespace(encoder=SimpleNamespace(drop=_Drop(), convs=[None]))
    masks = E.GxEgo2Arm.draw_masks(arm, 5, torch.device("cpu"))
    node_atom = torch.as_tensor([0, 1, 0, 1, 0, 2], dtype=torch.long)
    expanded = masks[0].index_select(0, node_atom)
    assert torch.equal(expanded[0], expanded[2])
    assert torch.equal(expanded[0], expanded[4])
    assert torch.equal(expanded[1], expanded[3])
    assert not torch.equal(expanded[0], expanded[1])
