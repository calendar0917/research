"""Correctness tests for the observable-structural-function-interface round.

These are CPU-only and use tiny synthetic graphs; the formal gates are computed
from the real caches by ``code/run_checks.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import osfi_checks as CK
import osfi_cut as K
import osfi_graph as G
import osfi_model as M
import osfi_oracle as O


def chain_graph(n: int = 6, root: int = 0) -> dict:
    atom = np.ones(n, dtype=np.int16)
    eu = np.arange(n - 1, dtype=np.int32)
    ev = np.arange(1, n, dtype=np.int32)
    ebt = np.ones(n - 1, dtype=np.int16)
    return G.make_graph(atom, eu, ev, ebt, root=root)


def branched() -> dict:
    # 0-1, 1-2, 1-3 with a dummy at 4 attached to 3
    atom = np.asarray([1, 1, 1, 1, 0], dtype=np.int16)
    dummy = np.asarray([0, 0, 0, 0, 1], dtype=np.int16)
    eu = np.asarray([0, 1, 1, 3], dtype=np.int32)
    ev = np.asarray([1, 2, 3, 4], dtype=np.int32)
    ebt = np.ones(4, dtype=np.int16)
    return G.make_graph(atom, eu, ev, ebt, root=3, extra={"dummy": dummy})


def test_bridge_detection():
    g = chain_graph(5)
    assert K.find_bridges(5, g["eu"], g["ev"]) == [0, 1, 2, 3]
    # a triangle plus a tail: only the tail edge is a bridge
    eu = np.asarray([0, 1, 2, 2], dtype=np.int32)
    ev = np.asarray([1, 2, 0, 3], dtype=np.int32)
    assert K.find_bridges(4, eu, ev) == [3]


def test_candidate_cut_thresholds():
    g = chain_graph(10)
    cuts = K.candidate_cuts(10, g["eu"], g["ev"], g["ebt"], single_code=1,
                            max_s=8, min_c=6, ratio=2.0)
    assert cuts, "chain must admit a legal cut"
    for c in cuts:
        assert 1 <= c["n_S"] <= 8 and c["n_C"] >= 6 and c["n_C"] >= 2 * c["n_S"]


def test_typed_canonical_key_is_invariant():
    g = branched()
    code = K.canonical_typed_code(5, g["atom"], g["eu"], g["ev"], g["ebt"])
    perm = np.asarray([3, 1, 0, 4, 2])
    inv = np.argsort(perm)
    atom2 = g["atom"][perm]
    eu2 = inv[g["eu"]]
    ev2 = inv[g["ev"]]
    code2 = K.canonical_typed_code(5, atom2, eu2, ev2, g["ebt"])
    assert code == code2


def test_relabel_invariance_and_batch_consistency():
    spec = G.make_spec([("atom", 4)], 4)
    graphs = [chain_graph(7), branched()]
    enc = G.Enc(spec)
    enc.eval()
    with torch.no_grad():
        single = torch.cat([enc(G.build_batch([g], spec, torch.device("cpu"))) for g in graphs])
        batched = enc(G.build_batch(graphs, spec, torch.device("cpu")))
    assert torch.allclose(single, batched, atol=1e-5)


def asymmetric_shell_graph() -> dict:
    """Root 1 with a dist-1 shell of three structurally different nodes."""
    atom = np.asarray([1, 1, 2, 1, 2], dtype=np.int16)
    eu = np.asarray([0, 1, 1, 3], dtype=np.int32)
    ev = np.asarray([1, 2, 3, 4], dtype=np.int32)
    ebt = np.asarray([1, 1, 2, 2], dtype=np.int16)
    return G.make_graph(atom, eu, ev, ebt, root=1)


def test_mean_replaces_source_state():
    spec = G.make_spec([("atom", 4)], 4)
    graph = asymmetric_shell_graph()
    enc = G.Enc(spec)
    batch = G.build_batch([graph], spec, torch.device("cpu"))
    stats: dict = {}
    with torch.no_grad():
        h = enc.node_in(batch.node_input())
        gm = batch.group_mean(h)
        diag = G.mixing_diagnostic(batch, h, gm, layer=0)
        out_bind = enc(batch, mode="bind")
        out_mean = enc(batch, mode="mean", mixing_stats=stats)
    assert diag["layer0"]["nontrivial_fraction"] >= 0.3
    assert not torch.allclose(out_bind, out_mean, atol=1e-6)


def test_free_anchor_matched_layout():
    spec = G.make_spec([("atom", 4)], 4)
    out = CK.gate_matched_layout(spec, 2, "quadratic", [0, 1, 2], {0: 0, 1: 1, 2: 2})
    assert out["pass"]


def test_anchor_algebra_fp64():
    spec = G.make_spec([("atom", 4)], 4)
    samples = [
        {"C": chain_graph(8), "S": branched(), "S_id": 0},
        {"C": chain_graph(8), "S": branched(), "S_id": 1},
        {"C": chain_graph(9), "S": branched(), "S_id": 2},
        {"C": chain_graph(6), "S": branched(), "S_id": 7},
    ]
    for space in ("linear", "quadratic"):
        out = CK.gate_anchor_algebra(spec, 2, space, [0, 1, 2], {0: 0, 1: 1, 2: 2}, samples)
        assert out["pass"], out
        assert out["max_abs_error"] <= 1e-9
        if space == "quadratic":
            assert out["quadratic_anchor_high_order_zero"]


def test_synthetic_oracle_mechanism():
    out = CK.synthetic_oracle_check()
    assert out["positive_linear_pass"]
    assert not out["negative_independent_pass"]


def test_reference_pinning_synthetic():
    assert CK.check_reference_pinning_synthetic()["pass"]


def test_psi_shapes():
    q = torch.randn(5, 3)
    assert O.psi_np(q.numpy(), "linear").shape == (5, 3)
    assert O.psi_np(q.numpy(), "quadratic").shape == (5, 3 + 6)
    assert M.psi_dim(3, "quadratic") == 9
    assert torch.allclose(M.psi(q, "linear"), q)


def test_oracle_ridge_intercept_unpenalised():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 2))
    t = 1.5 + z @ np.asarray([0.3, -0.7])
    # penalising only w: the mean of the fitted values still matches the mean
    # target exactly, and the weights are the closed-form ridge solution.
    model = O.ridge_fit(z, t)
    pred = O.ridge_predict(model, z)
    assert abs(pred.mean() - t.mean()) < 1e-9
    Zc = z - z.mean(0)
    w = np.linalg.solve(Zc.T @ Zc + np.eye(2) * 0.01 * len(z), Zc.T @ (t - t.mean()))
    ref = np.concatenate([[t.mean() - float(z.mean(0) @ w)], w])
    assert np.abs(ref - model["coef"]).max() < 1e-8
    tiny = O.ridge_fit(z, t, lam=1e-12)
    assert np.abs(O.ridge_predict(tiny, z) - t).max() < 1e-6
