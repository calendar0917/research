"""Data-free unit tests of the repaired directed-edge -> physical-bond mapping.

Run with::

    uv run pytest -q tracks/structural-sufficiency/common_readout_confirmation_v1/tests

The tests build tiny synthetic batches; no dataset, checkpoint or GPU is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import crc_models as M  # noqa: E402


def make_batch(bond_counts, bond_edges, bond_feats, atom_counts):
    """Build the minimal collate-shaped batch for the mapping functions."""
    counts = torch.as_tensor(np.asarray(bond_counts, dtype=np.int64))
    n_bonds = int(counts.sum())
    assert n_bonds == sum(int(c) for c in bond_counts)
    offsets = np.concatenate([[0], np.cumsum(bond_counts)]).astype(np.int64)
    atom_offsets = np.concatenate([[0], np.cumsum(atom_counts)]).astype(np.int64)
    eidx_parts, ecat_parts = [], []
    bond_index = []
    for g, c in enumerate(bond_counts):
        a0 = int(atom_offsets[g])
        b0 = int(offsets[g])
        b1 = int(offsets[g + 1])
        u = np.asarray(bond_edges[g][0], dtype=np.int64) + a0
        v = np.asarray(bond_edges[g][1], dtype=np.int64) + a0
        eidx_parts.append(np.concatenate([np.stack([u, v]), np.stack([v, u])], axis=1))
        ecat_parts.append(np.concatenate([bond_feats[b0:b1], bond_feats[b0:b1]], axis=0))
        bond_index.append(np.stack([u, v], axis=1))
    edge_index = np.concatenate(eidx_parts, axis=1) if eidx_parts else np.zeros((2, 0), np.int64)
    atom_batch = np.repeat(np.arange(len(atom_counts), dtype=np.int64), np.asarray(atom_counts, dtype=np.int64))
    return {
        "n_graphs": len(bond_counts),
        "bond_counts": counts,
        "bond_feat": torch.as_tensor(np.asarray(bond_feats, dtype=np.float32)),
        "edge_index": torch.as_tensor(edge_index, dtype=torch.long),
        "bond_index": torch.as_tensor(np.concatenate(bond_index, axis=0) if bond_index else np.zeros((0, 2), np.int64),
                                      dtype=torch.long),
        "atom_batch": torch.as_tensor(atom_batch, dtype=torch.long),
        "bond_batch": torch.as_tensor(np.repeat(np.arange(len(bond_counts)), np.asarray(bond_counts)),
                                      dtype=torch.long),
    }


def sample():
    # three molecules: 2 bonds, 0 bonds, 3 bonds
    bond_counts = [2, 0, 3]
    bond_edges = [
        (np.asarray([0, 2]), np.asarray([1, 3])),
        (np.zeros(0, np.int64), np.zeros(0, np.int64)),
        (np.asarray([0, 1, 3]), np.asarray([1, 2, 4])),
    ]
    bond_feats = np.asarray([[1, 0, 0], [2, 1, 1], [1, 0, 1], [2, 0, 0], [1, 1, 1]], dtype=np.float32)
    atom_counts = [4, 1, 5]
    return make_batch(bond_counts, bond_edges, bond_feats, atom_counts)


@pytest.mark.parametrize("composition", ([2, 0, 3], [1], [0], [0, 0], [3, 1, 0, 2, 1], [1, 1, 1, 1, 1]))
def test_vectorised_mapping_matches_explicit_loop(composition):
    n_bonds = sum(composition)
    rng = np.random.default_rng(7)
    bond_feats = rng.normal(size=(n_bonds, 4)).astype(np.float32)
    edges, atom_counts = [], []
    for c in composition:
        atom_counts.append(max(1, c + 1))
        u = np.arange(c)
        edges.append((u, u + 1))
    batch = make_batch(composition, edges, bond_feats, atom_counts)
    fast = M.directed_to_physical(batch)
    slow = M.directed_to_physical_reference(batch)
    assert torch.equal(fast, slow)


def test_each_directed_edge_gets_its_own_physical_bond():
    batch = sample()
    phys = M.directed_to_physical(batch)
    ref = M.directed_to_physical_reference(batch)
    assert torch.equal(phys, ref)
    src, dst = batch["edge_index"]
    bi = batch["bond_index"]
    assert torch.equal(torch.minimum(src, dst), torch.minimum(bi[phys, 0], bi[phys, 1]))
    assert torch.equal(torch.maximum(src, dst), torch.maximum(bi[phys, 0], bi[phys, 1]))
    # both endpoints belong to the edge's own molecule
    assert torch.equal(batch["atom_batch"][src], batch["atom_batch"][dst])
    assert torch.equal(batch["bond_batch"][phys], batch["atom_batch"][src])


def test_single_molecule_is_exactly_the_inherited_assembly():
    composition = [3]
    bond_edges = [(np.asarray([0, 1, 2]), np.asarray([1, 2, 3]))]
    feats = np.asarray([[1, 0, 0], [2, 1, 0], [1, 0, 1]], dtype=np.float32)
    batch = make_batch(composition, bond_edges, feats, [4])
    new = batch["bond_feat"][M.directed_to_physical(batch)]
    old = torch.cat([batch["bond_feat"], batch["bond_feat"]], dim=0)
    assert torch.equal(new, old)


def test_multi_molecule_differs_from_inherited_assembly():
    batch = sample()
    new = batch["bond_feat"][M.directed_to_physical(batch)]
    old = torch.cat([batch["bond_feat"], batch["bond_feat"]], dim=0)
    assert new.shape == old.shape
    assert not torch.equal(new, old)


def test_edgeless_and_mixed_batches_are_handled():
    batch = make_batch([0, 0], [(np.zeros(0, np.int64), np.zeros(0, np.int64))] * 2,
                       np.zeros((0, 3), np.float32), [1, 2])
    assert M.directed_to_physical(batch).numel() == 0
    assert M.directed_to_physical_reference(batch).numel() == 0
    batch = sample()
    # zero-bond molecule contributes no edges and is never used as an index source
    phys = M.directed_to_physical(batch)
    assert int(phys.min()) >= 0 and int(phys.max()) < int(batch["bond_counts"].sum())
    assert torch.equal(batch["bond_batch"][phys], M.directed_graph_ids(batch))
