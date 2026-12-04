"""CPU unit tests for the frozen model / data / permutation definitions."""

from __future__ import annotations

import numpy as np
import torch

import nl_common as C
import nl_data as D
import nl_models as M
import nl_prepare as P


def test_parameter_shapes_and_predictor_initialisation():
    C.ensure_srr_path()
    import srr_models as SM

    reference = SM.build_compact_predictor(C.SEED).state_dict()
    expected = {
        "NL-R16-RAW": (16, "raw", 0.0),
        "NL-R32-LOG": (32, "log1p", 0.1),
        "NL-R64-LOG": (64, "log1p", 0.2),
        "NL-R32-LOG-PERM": (32, "log1p", 0.1),
    }
    for arm, (r, transform, dropout) in expected.items():
        model = M.build_model(arm, C.SEED)
        report = M.parameter_report(model)
        assert report["r"] == r
        assert report["transform"] == transform
        assert report["dropout"] == dropout
        assert report["w1_parameters"] == r * C.N_ROLES + r
        assert report["w2_parameters"] == 4 * r + 4
        assert tuple(model.w1.weight.shape) == (r, C.N_ROLES)
        assert tuple(model.w2.weight.shape) == (4, r)
        assert not hasattr(model, "global")
        assert not hasattr(model, "pool")
        for key, value in reference.items():
            assert torch.equal(model.predictor.state_dict()[key], value)


def test_sparse_path_matches_dense_reference():
    torch.manual_seed(7)
    model = M.build_model("NL-R32-LOG", C.SEED)
    model.eval()
    rng = np.random.default_rng(11)
    u = rng.integers(0, 4, size=(9, C.N_ROLES)).astype(np.uint16)
    u[:, 100:] = 0
    sparse = M.dense_sparse_from_blocks([u], C.N_ROLES, "log1p")
    with torch.no_grad():
        z_sparse = model.atom_latents(sparse).numpy().astype(np.float64)
    dense = np.log1p(u.astype(np.float32))
    z_dense = M.dense_atom_reference(model, dense)
    assert np.allclose(z_sparse, z_dense, atol=2e-5, rtol=1e-5)


def test_strict_per_atom_locality():
    model = M.build_model("NL-R64-LOG", C.SEED)
    model.eval()
    rng = np.random.default_rng(3)
    blocks = [rng.integers(0, 3, size=(n, C.N_ROLES)).astype(np.uint16) for n in (4, 6)]
    for block in blocks:
        block[:, 50:] = 0
    target_flat = [1, 4 + 3]
    blocks_a = [b.copy() for b in blocks]
    blocks_b = [b.copy() for b in blocks]
    offsets = [0]
    for block in blocks:
        offsets.append(offsets[-1] + block.shape[0])
    for i, target in enumerate((1, 3)):
        mask = np.ones(blocks[i].shape[0], dtype=bool)
        mask[target] = False
        blocks_a[i][mask] = blocks_a[i][mask] + 1
        blocks_b[i][target] = blocks_b[i][target] + 1
    xs = [M.dense_sparse_from_blocks(b, C.N_ROLES, "log1p") for b in (blocks, blocks_a, blocks_b)]
    with torch.no_grad():
        z = [model.atom_latents(x).numpy() for x in xs]
    idx = np.asarray(target_flat)
    assert np.max(np.abs(z[1][idx] - z[0][idx])) == 0.0
    assert np.max(np.abs(z[2][idx] - z[0][idx])) > 0.0


def test_permute_block_preserves_totals_and_column_multisets():
    rng = np.random.default_rng(C.PERM_SEED)
    block = rng.integers(0, 4, size=(8, 40)).astype(np.uint16)
    labels = np.asarray([2, 2, 2, 5, 5, 7, 7, 7])
    permuted = P.permute_block(block, labels, rng)
    assert np.array_equal(block.sum(axis=0), permuted.sum(axis=0))
    for value in np.unique(labels):
        idx = np.flatnonzero(labels == value)
        assert np.array_equal(np.sort(block[idx], axis=0), np.sort(permuted[idx], axis=0))
    assert not np.array_equal(block, permuted)
    # single-atom groups are untouched
    block2 = block.copy()
    block2[5] = block2[5]
    assert np.array_equal(P.permute_block(block2[:1], labels[:1], rng), block2[:1])


def test_assemble_batch_matches_naive_concatenation():
    atom_ptr = np.asarray([0, 2, 5, 6], dtype=np.int64)
    # atom rows: 0 -> [0,3], 1 -> [], 2 -> [2], 3 -> [1,4,5], 4 -> [], 5 -> [0]
    cols = np.asarray([0, 3, 2, 1, 4, 5, 0], dtype=np.int64)
    vals = np.asarray([1, 2, 3, 4, 5, 6, 7], dtype=np.float32)
    ptr = np.asarray([0, 2, 2, 3, 6, 6, 7], dtype=np.int64)
    rows = np.asarray([2, 0])
    packed = D.assemble_batch(atom_ptr, ptr, cols, vals, 8, rows)
    naive_rows, naive_cols, naive_vals, naive_graph = [], [], [], []
    offset = 0
    for j, row in enumerate(rows.tolist()):
        a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
        for i in range(a1 - a0):
            p0, p1 = int(ptr[a0 + i]), int(ptr[a0 + i + 1])
            naive_rows.extend([offset + i] * (p1 - p0))
            naive_cols.extend(cols[p0:p1].tolist())
            naive_vals.extend(vals[p0:p1].tolist())
            naive_graph.append(j)
        offset += a1 - a0
    assert packed["row"].tolist() == naive_rows
    assert packed["col"].tolist() == naive_cols
    assert np.allclose(packed["val"], naive_vals)
    assert packed["atom_graph"].tolist() == naive_graph
    assert packed["n_atoms"] == 3 and packed["nnz"] == 3
