"""CPU unit tests for spsc-v0 (structure-preserving shared computation).

Run with ``uv run --project <repo> pytest -q <this file>``.  They need the
previous round's D0 assets on disk (read only) and take ~40 s.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

import sp_common as C          # noqa: E402
import sp_model as M           # noqa: E402
import sp_train as T           # noqa: E402


@pytest.fixture(scope="module")
def split():
    return "D0"


def test_basis_shapes_and_scale(split):
    for name in ("GLOBAL-128", "SIZE-128", "OCC-128", "RANDOM-128"):
        b = C.basis(split, name).astype(np.float64)
        assert b.shape == (29828, 128), name
        assert np.all(np.sum(b ** 2, axis=1) > 0)
        assert abs(np.mean(np.sum(b ** 2, axis=1)) - 1.0) < 1e-6, name
        assert np.linalg.matrix_rank(b, tol=1e-6) == 128, name
    full = C.full_desc(split)
    assert full.shape[0] == 29828 and full.shape[1] > 1000


def test_tail_null_scope(split):
    real = C.basis(split, "OCC-128")
    null = C.basis_variant(split, "OCC-128", "tail_null")
    core, tail = C.core_roles(split), C.tail_roles(split)
    assert np.array_equal(real[core], null[core])
    assert np.array_equal(np.sort(real[tail], axis=0), np.sort(null[tail], axis=0))
    assert not np.array_equal(real[tail], null[tail])


def test_init_contract(split):
    spec = {"arm": "SHARED-LIN", "repr": "GLOBAL-128", "transform": "LOG",
            "init": "copy_legacy", "ridge": 0.01}
    lin, a1 = T.build_arm(split, spec)
    spec2 = dict(spec, arm="DIRECT-RIDGE", ridge=0.01)
    direct, a2 = T.build_arm(split, spec2)
    basis = a1["basis"]
    assert np.allclose((basis @ lin.M.detach().numpy()), direct.A.detach().numpy(), atol=1e-6)


def test_direct_formula(split):
    spec = {"arm": "DIRECT-RIDGE", "repr": "GLOBAL-128", "transform": "LOG",
            "init": "copy_legacy", "ridge": 0.01}
    model, assets = T.build_arm(split, spec)
    data = T.SPData(split, assets["q"], "LOG")
    ut = (torch.as_tensor(data.u_idx), torch.as_tensor(data.u_val))
    batch = T.make_batch(data, data.fit_index[:4], torch.device("cpu"),
                         torch.as_tensor(data.q), ut)
    with torch.no_grad():
        got = model.atom_z(batch).numpy()
        A = model.A.detach().numpy()
        explicit = np.zeros_like(got)
        for i in range(batch["u_idx"].shape[0]):
            cols = batch["u_idx"][i].numpy()
            vals = batch["u_val"][i].numpy()
            explicit[i] = vals @ A[cols] + model.c.detach().numpy()
    assert np.allclose(got, explicit, atol=1e-5)


def test_hybrid_initial_equivalence_and_gradient(split):
    base = {"repr": "GLOBAL-128", "transform": "LOG", "init": "copy_legacy",
            "local_dropout": 0.2}
    hybrid, ah = T.build_arm(split, dict(base, arm="SHARED+DIRECT", ridge=0.01))
    shared, ash = T.build_arm(split, dict(base, arm="SHARED-NL", ridge=0.0))
    data = T.SPData(split, ah["q"], "LOG")
    ut = (torch.as_tensor(data.u_idx), torch.as_tensor(data.u_val))
    batch = T.make_batch(data, data.fit_index[:8], torch.device("cpu"),
                         torch.as_tensor(data.q), ut)
    hybrid.eval()
    shared.eval()
    with torch.no_grad():
        assert np.allclose(hybrid(batch).numpy(), shared(batch).numpy(), atol=1e-6)
    hybrid.train()
    out = hybrid(batch)
    out.pow(2).mean().backward()
    assert hybrid.A.grad is not None and float(hybrid.A.grad.abs().max()) > 0


def test_atom_permutation_invariance(split):
    spec = {"arm": "SHARED+DIRECT", "repr": "SIZE-128", "transform": "LOG",
            "init": "rms", "local_dropout": 0.0, "ridge": 0.01}
    model, assets = T.build_arm(split, spec)
    data = T.SPData(split, assets["q"], "LOG")
    ut = (torch.as_tensor(data.u_idx), torch.as_tensor(data.u_val))
    batch = T.make_batch(data, data.fit_index[:6], torch.device("cpu"),
                         torch.as_tensor(data.q), ut)
    model.eval()
    with torch.no_grad():
        base = model(batch).numpy()
        perm = torch.arange(batch["q"].shape[0] - 1, -1, -1)
        shuffled = {k: (v[perm] if torch.is_tensor(v) and v.shape[:1] == perm.shape else v)
                    for k, v in batch.items()}
        shuffled["atom_graph"] = batch["atom_graph"][perm]
        # reconstruct a consistent graph index for the reversed atom order
        n = batch["n"].long()
        graph = torch.repeat_interleave(torch.arange(n.numel()), n)
        shuffled["atom_graph"] = graph[perm]
        out = model(shuffled).numpy()
    assert np.allclose(base, out, atol=1e-5)


def test_task_models_never_touch_teacher():
    for name in ("sp_model.py", "sp_train.py", "sp_batch.py"):
        text = (CODE / name).read_text()
        assert "teacher" not in text.lower(), name
        assert "teacher_z" not in text, name
