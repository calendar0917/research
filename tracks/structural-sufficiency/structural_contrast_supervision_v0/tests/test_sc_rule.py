"""Fast, data-free unit tests for the SCS rule and the Train-only Gram.

These never touch labels of the official test split and need no GPU.  The
Gram-artifact test reads the committed sparse count artifact only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import sc_common as S  # noqa: E402
import sc_gram as G  # noqa: E402
import sc_rule as R  # noqa: E402


def _model():
    x = torch.randn(128, 12584, generator=torch.Generator().manual_seed(7))
    return (x / x.norm(dim=1, keepdim=True)).numpy().astype(np.float32)


def _reference_v(u, K, mix=0.5):
    u = np.asarray(u, dtype=np.float64)
    b = u.size
    H = np.eye(b) - np.ones((b, b)) / b
    Kc = H @ np.asarray(K, dtype=np.float64) @ H
    scale = np.trace(Kc) / b
    if scale <= 1e-8:
        return u.copy()
    T = np.eye(b) + Kc / scale
    um = u.mean()
    uc = u - um
    p = np.linalg.solve(T, uc)
    w = mix * uc + (1 - mix) * p
    return um + w * (np.linalg.norm(uc) / np.linalg.norm(w))


def test_solve_matches_fp64_reference():
    X = _model()
    K = (X[:32] @ X[:32].T).astype(np.float32)
    rng = np.random.default_rng(0)
    u = np.sign(rng.normal(size=32))
    v, info = R.scs_direction(torch.zeros(32, dtype=torch.float64),
                              torch.as_tensor(-u, dtype=torch.float64),
                              torch.as_tensor(K, dtype=torch.float64))
    v = v.numpy()
    ref = _reference_v(u, K)
    assert info["fallback"] is False
    assert np.max(np.abs(v - ref)) < 1e-10
    assert abs(v.mean() - u.mean()) < 1e-12
    assert abs(np.linalg.norm(v - v.mean()) - np.linalg.norm(u - u.mean())) < 1e-9


def test_permutation_equivariance():
    X = _model()
    K = (X[:16] @ X[:16].T).astype(np.float32)
    rng = np.random.default_rng(1)
    u = np.sign(rng.normal(size=16))
    perm = rng.permutation(16)
    v1, _ = R.scs_direction(torch.zeros(16, dtype=torch.float64),
                            torch.as_tensor(-u, dtype=torch.float64),
                            torch.as_tensor(K, dtype=torch.float64))
    v2, _ = R.scs_direction(torch.zeros(16, dtype=torch.float64),
                            torch.as_tensor(-u[perm], dtype=torch.float64),
                            torch.as_tensor(K[np.ix_(perm, perm)], dtype=torch.float64))
    assert np.max(np.abs(v1.numpy()[perm] - v2.numpy())) < 1e-12


def test_sign_and_cosine_statistics():
    X = _model()
    K = (X[:12] @ X[:12].T).astype(np.float32)
    u = np.array([1.0] * 6 + [-1.0] * 6)
    v, info = R.scs_direction(torch.zeros(12, dtype=torch.float64),
                              torch.as_tensor(-u, dtype=torch.float64),
                              torch.as_tensor(K, dtype=torch.float64))
    assert -1.0 <= info["cos_uv"] <= 1.0
    assert 0.0 <= info["sign_change_frac"] <= 1.0
    assert info["uc_norm"] <= np.sqrt(12.0) + 1e-12


def test_scale_floor_falls_back_to_l1():
    # K = J/b (all molecules identical) -> Kc = 0 -> scale = 0 -> plain L1 direction u
    K = np.ones((8, 8), dtype=np.float32)
    u = np.array([1.0, -1, 1, 1, -1, 1, -1, 1])
    v, info = R.scs_direction(torch.zeros(8, dtype=torch.float64),
                              torch.as_tensor(-u, dtype=torch.float64),
                              torch.as_tensor(K, dtype=torch.float64))
    assert info["fallback"] is True
    assert info["fallback_reason"] == "scale_floor"
    assert np.array_equal(v.numpy(), u)


def test_degenerate_batches_fall_back():
    K = np.ones((1, 1), dtype=np.float32)
    v, info = R.scs_direction(torch.zeros(1, dtype=torch.float64),
                              torch.zeros(1, dtype=torch.float64),
                              torch.as_tensor(K, dtype=torch.float64))
    assert info["fallback_reason"] == "batch_too_small"
    assert v.numel() == 1
    # ||uc|| = 0 (all-equal labels) -> norm floor
    K2 = torch.eye(4, dtype=torch.float64) * 2.0
    v2, info2 = R.scs_direction(torch.zeros(4, dtype=torch.float64),
                                torch.zeros(4, dtype=torch.float64),
                                K2, R.SCSConfig())
    assert info2["fallback"] is True


def test_no_gradient_through_k_u_or_v():
    X = _model()
    K = torch.as_tensor((X[:10] @ X[:10].T).astype(np.float32), dtype=torch.float32)
    K.requires_grad_(False)
    pred = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    v, _ = R.scs_direction(pred, torch.full((10,), 0.5, dtype=torch.float64), K.double())
    assert v.requires_grad is False
    assert K.requires_grad is False


def test_manual_direction_equals_l1_backward():
    """Check 5 at tensor level: backward(sign(r)/b) == backward(mean |r|)."""
    torch.manual_seed(0)
    w = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    x = torch.randn(16, 4, dtype=torch.float32)
    y = torch.randn(16, 8, dtype=torch.float32)

    pred = x @ w
    loss = F.l1_loss(pred, y)
    loss.backward()
    g_ref = w.grad.clone()

    w.grad = None
    pred2 = x @ w
    u = torch.sign(pred2.detach() - y)
    torch.autograd.backward(pred2, u / y.numel())
    assert torch.equal(g_ref, w.grad)


def test_gather_submatrix_selects_rows():
    K = torch.arange(100, dtype=torch.float64).reshape(10, 10)
    rows = torch.tensor([3, 1, 7])
    sub = R.gather_submatrix(K, rows)
    assert torch.equal(sub, K[rows][:, rows])


def test_gram_artifact_is_train_only_unit_norm():
    art = G.load_artifact()
    meta = art["meta"]
    assert meta["labels_used"] is False
    assert meta["valid_or_test_used"] is False
    assert meta["n_molecules"] == 10000
    X = G.x_matrix(art)
    assert X.shape[0] == 10000
    assert X.shape[1] == meta["n_k1_types"] + meta["n_k2_types"]
    norms = np.linalg.norm(X, axis=1)
    assert np.max(np.abs(norms - 1.0)) < 1e-5
    # the block artefact carries raw occurrence counts (not binary presence)
    assert float(art["X1"].max()) >= 2.0


def test_gram_check_rows_match_reference():
    art = G.load_artifact()
    X = G.x_matrix(art)
    ref_path = S.GRAM / "gram_check_rows_fp64.npy"
    if not ref_path.exists():
        pytest.skip("fp64 Gram reference rows are not committed")
    ref = np.load(ref_path)
    rows = np.arange(ref.shape[0], dtype=np.int64)
    K_rows = X[rows].astype(np.float64) @ X.astype(np.float64).T
    assert np.max(np.abs(K_rows - ref)) < 1e-9
