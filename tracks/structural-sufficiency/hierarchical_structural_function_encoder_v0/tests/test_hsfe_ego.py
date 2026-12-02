"""Data-independent tests for the HSFE shell engine and parameter arithmetic.

Run from the repository root:

    uv run --no-sync pytest -q tracks/structural-sufficiency/hierarchical_structural_function_encoder_v0/tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import hsfe_common as C  # noqa: E402
import hsfe_ego as E  # noqa: E402
import seb_ego as SE  # noqa: E402


def _path(size: int):
    u = np.arange(size - 1, dtype=np.int64)
    return u, u + 1


def test_shells_on_a_path():
    u, v = _path(7)
    ego = SE.build_molecule_ego(u, v, 7, 2)
    se = E.build_shell_ego(ego, u, v)
    # ego 0: [0,1,2] -> shells 0,1,2; ego 3: [1..5] -> 2,1,0,1,2
    assert se.node_shell[ego.ego_node_ptr[0]:ego.ego_node_ptr[1]].tolist() == [0, 1, 2]
    assert se.node_shell[ego.ego_node_ptr[3]:ego.ego_node_ptr[4]].tolist() == [2, 1, 0, 1, 2]
    assert se.ego_n1.tolist() == [1, 2, 2, 2, 2, 2, 1]
    assert se.ego_n2.tolist() == [1, 1, 2, 2, 2, 1, 1]
    assert np.array_equal(se.node_ego, np.repeat(np.arange(7), np.diff(ego.ego_node_ptr)))


def test_disconnected_components_have_only_their_own_ball():
    u = np.asarray([0, 1], dtype=np.int64)
    v = np.asarray([1, 2], dtype=np.int64)
    ego = SE.build_molecule_ego(u, v, 6, 2)
    se = E.build_shell_ego(ego, u, v)
    sizes = np.diff(ego.ego_node_ptr)
    assert sizes.tolist() == [3, 3, 3, 1, 1, 1]
    for root in (3, 4, 5):
        s = ego.ego_node_ptr[root]
        assert se.node_shell[s:s + 1].tolist() == [0]
        assert int(se.ego_n1[root]) == 0 and int(se.ego_n2[root]) == 0


def test_batch_assembly_offsets_and_shells():
    stx = SE.build_molecule_ego(*_path(4), 4, 2)
    sty = SE.build_molecule_ego(*_path(3), 3, 2)
    sex = E.build_shell_ego(stx, *_path(4))
    sey = E.build_shell_ego(sty, *_path(3))
    index = E.ShellIndex({"train": [sex, sey]})
    batch = index.build(0, np.asarray([1, 0], dtype=np.int64), torch.device("cpu"))
    assert batch.n_atoms == 7
    assert batch.n_egos == 7
    assert batch.n_edges == stx.edge_pos_src.size + sty.edge_pos_src.size
    assert torch.equal(batch.node_atom[batch.root_rows], torch.arange(7))
    assert torch.unique(batch.root_rows).numel() == 7
    assert int((batch.node_shell == 0).sum()) == 7
    assert int(batch.node_shell.min()) == 0 and int(batch.node_shell.max()) == 2
    assert int(batch.node_atom[batch.edge_index[0]].max()) < 7
    assert int(batch.node_atom[batch.edge_index[1]].max()) < 7


def test_parameter_arithmetic():
    atom = 51 * 128 + 128 + 128 * 96 + 96
    bond = 301 * 160 + 160 + 160 * 96 + 96
    bond_component = 294 * 64 + 64 + 64 * 64 + 64
    atom_component = 173 * 128 + 128 + 128 * 64 + 64
    root = 427 * 156 + 156 + 156 * 64 + 64 + 2 * 64
    reader = 128 * 128 + 128 + 556 * 192 + 192 + 192 + 1
    assert atom + bond == C.CONTENT_ENCODER_PARAMS == 82816
    assert bond_component == C.BOND_COMPONENT_PARAMS == 23040
    assert atom_component == C.ATOM_COMPONENT_PARAMS == 30528
    assert root == C.ROOT_FUNCTION_PARAMS == 76944
    assert atom + bond + bond_component + atom_component + root == C.ENCODER_PARAMS == 213328
    assert reader == C.READER_PARAMS == 123649
    assert C.ENCODER_PARAMS + C.READER_PARAMS == C.TOTAL_PARAMS == 336977
