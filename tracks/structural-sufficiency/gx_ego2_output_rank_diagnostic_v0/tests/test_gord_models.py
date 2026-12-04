"""Data-free tests of the diagnostic arms (run: pytest -q tests/test_gord_models.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import torch  # noqa: E402

import gord_common as C  # noqa: E402
import gord_models as M  # noqa: E402


class _FakeBundle:
    dataset = "synthetic"

    def __init__(self) -> None:
        g = np.linspace(-1.0, 1.0, C.GLOBAL_DIM).astype(np.float32)
        self.norm = {
            "global_mean": g,
            "global_scale": np.ones(C.GLOBAL_DIM, dtype=np.float32),
            "scalar_mean": np.zeros(4, dtype=np.float32),
            "scalar_scale": np.ones(4, dtype=np.float32),
        }


def _batch(n_graphs: int = 5, atoms_per_graph: int = 3) -> dict:
    n_atoms = n_graphs * atoms_per_graph
    g = torch.Generator().manual_seed(0)
    h = torch.randn(n_atoms, C.HIDDEN, generator=g)
    atom_batch = torch.arange(n_graphs).repeat_interleave(atoms_per_graph)
    glob = torch.randn(n_graphs, C.GLOBAL_DIM, generator=g)
    return {"h": h, "atom_batch": atom_batch, "n_graphs": n_graphs, "global": glob}


@pytest.mark.parametrize("k", [0, 1, 4, 16, 128])
def test_family_a_width_and_zero_tail(k: int) -> None:
    model = M.build_arm(f"A{k}", _FakeBundle()).eval()
    batch = _batch()
    with torch.no_grad():
        parts = model.parts(batch)
    assert tuple(parts["z"].shape) == (batch["h"].shape[0], k)
    rin = parts["reader_input"]
    assert tuple(rin.shape) == (batch["h"].shape[0], C.HIDDEN)
    assert torch.equal(rin[:, k:], torch.zeros_like(rin[:, k:]))
    if k:
        expected = batch["h"] @ model.bottleneck.weight.T
        assert torch.allclose(rin[:, :k], expected, atol=1e-6)


@pytest.mark.parametrize("k", [1, 4, 16, 128])
def test_family_b_pooled_and_node_paths_agree(k: int) -> None:
    model = M.build_arm(f"B{k}", _FakeBundle()).eval()
    batch = _batch()
    pooled = torch.zeros(batch["n_graphs"], C.HIDDEN)
    with torch.no_grad():
        node = model(batch)
        z = model.bottleneck(batch["h"])
        summed = torch.zeros(batch["n_graphs"], k).index_add_(0, batch["atom_batch"], z)
        pooled_in = M.pad_to_hidden(summed)
        direct = model.predictor(pooled_in).view(-1)
    assert torch.allclose(node, direct, atol=1e-6)
    assert pooled_in.shape[1] == C.HIDDEN and torch.equal(pooled_in[:, k:], torch.zeros_like(pooled_in[:, k:]))
    del pooled


def test_projection_init_is_nested_and_orthonormal() -> None:
    w = C.orthogonal_matrix(C.HIDDEN, C.ORTHO_SEED)
    assert np.max(np.abs(w @ w.T - np.eye(C.HIDDEN))) <= 1e-12
    for k in (1, 4, 16, 128):
        model = M.build_arm(f"A{k}", _FakeBundle())
        assert torch.allclose(model.bottleneck.weight, torch.as_tensor(w[:k], dtype=torch.float32))


def test_head_init_identical_within_family() -> None:
    for family, arms in (("A", [f"A{k}" for k in C.FAMILY_A_K]), ("B", [f"B{k}" for k in C.FAMILY_B_K])):
        heads = {M.init_report(M.build_arm(a, _FakeBundle()))["head_sha256"] for a in arms}
        assert len(heads) == 1, family


def test_parameter_counts() -> None:
    for k in C.FAMILY_A_K:
        rep = M.parameter_report(M.build_arm(f"A{k}", _FakeBundle()))
        assert rep["bottleneck_parameters"] == k * C.HIDDEN
        assert rep["head_parameters"] == C.READER_PARAMS
    for k in C.FAMILY_B_K:
        rep = M.parameter_report(M.build_arm(f"B{k}", _FakeBundle()))
        assert rep["bottleneck_parameters"] == k * C.HIDDEN
        assert rep["head_parameters"] == C.HIDDEN * C.PRED_HIDDEN + C.PRED_HIDDEN + C.PRED_HIDDEN + 1


def test_cosine_schedule() -> None:
    total = C.EPOCHS * 27
    assert C.lr_at(0, total) == pytest.approx(C.PEAK_LR)
    assert C.lr_at(total - 1, total) == pytest.approx(C.MIN_LR)
    lrs = [C.lr_at(t, total) for t in range(total)]
    assert all(b <= a + 1e-12 for a, b in zip(lrs, lrs[1:]))


def test_zero_dimensional_head_does_not_see_features() -> None:
    model = M.build_arm("A0", _FakeBundle()).eval()
    batch = _batch()
    with torch.no_grad():
        p0 = model(batch)
        batch2 = dict(batch)
        batch2["h"] = torch.randn_like(batch["h"])
        p1 = model(batch2)
    assert torch.equal(p0, p1)
