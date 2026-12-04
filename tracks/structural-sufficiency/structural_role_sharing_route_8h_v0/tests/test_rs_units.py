"""Fast CPU tests (no GPU, no prepared assets required unless marked)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import rs_common as C
import rs_model as M


def _synthetic_basis(p: int, q: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((p, q))
    return basis.astype(np.float32)


def test_lr_schedule_endpoints():
    import rs_train as T

    n = 2856
    spe = int(np.ceil(n / C.BATCH_SIZE))
    total = C.EPOCHS * spe
    assert T.lr_at(0, n) == pytest.approx(0.1 * C.PEAK_LR)
    assert T.lr_at(C.WARMUP_EPOCHS * spe, n) == pytest.approx(C.PEAK_LR, rel=1e-9)
    assert T.lr_at(total - 1, n) < 1.2e-5


def test_share_linear_effective_weight_is_basis_span():
    p, q = 37, 5
    basis = _synthetic_basis(p, q)
    model = M.build("SHARE-LIN-REAL", p, 0, basis=basis, perm=np.arange(p))
    model.calibrate()
    w = model.effective_w().detach()
    assert w.shape == (p, 64)
    # W = D B so every row is in the row-span of B
    assert torch.linalg.matrix_rank(w) <= q + 1


def test_free_and_shared_init_scale_match():
    p = 101
    basis = _synthetic_basis(p, 128)
    free = M.build("FREE-LOG", p, 0)
    shared = M.build("SHARE-LIN-REAL", p, 0, basis=basis, perm=np.arange(p))
    shared.calibrate()
    rms_f = float(free.effective_w().detach().pow(2).mean().sqrt())
    rms_s = float(shared.effective_w().detach().pow(2).mean().sqrt())
    assert abs(rms_f - rms_s) / rms_f < 0.01


def test_null_permutation_keeps_row_multiset():
    p = 40
    basis = _synthetic_basis(p, 6)
    perm = np.random.default_rng(3).permutation(p)
    real = M.build("SHARE-LIN-REAL", p, 0, basis=basis, perm=perm)
    null = M.build("SHARE-LIN-NULL", p, 0, basis=basis, perm=perm)
    assert M.parameter_report(real)["n_parameters"] == M.parameter_report(null)["n_parameters"]
    # the two models start from the same B; their bases differ by a row permutation
    torch.testing.assert_close(real.b_gen.detach(), null.b_gen.detach())
    assert not torch.allclose(real.basis, null.basis)


def test_residual_penalty_only_touches_delta_weight():
    p = 23
    basis = _synthetic_basis(p, 4)
    df = np.arange(1, p + 1)
    model = M.build("HYBRID-REAL", p, 0, basis=basis, perm=np.arange(p), df=df)
    model.calibrate()
    with torch.no_grad():
        model.delta.normal_()
    pen = model.penalty()
    model.zero_grad(set_to_none=True)
    pen.backward()
    assert float(model.delta.grad.abs().sum()) > 0
    assert float(model.df_weight.sum()) > 0
    assert model.delta.grad.shape == (p, 64)


def test_count_model_input_width():
    model = M.build("COUNT", 17, 0)
    assert model.net[0].in_features == 19


def test_slot_average_matches_manual():
    import rs_struct as S

    out = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    owner = np.asarray([0, 0, 1, 1, 1, 2], np.int32)
    counts = np.asarray([2, 3, 1], np.int32)
    agg = S.slot_average(out, owner, counts, 3)
    manual = torch.stack([out[:2].mean(0), out[2:5].mean(0), out[5:6].mean(0)])
    torch.testing.assert_close(agg, manual)


def test_nested_scaffold_subsets_are_nested():
    import rs_train as T

    scaffold = {i: f"s{i // 3}" for i in range(60)}
    rows = np.arange(60, dtype=np.int64)
    a = T.scaffold_nested_subset("D0", rows, scaffold, 0.25)
    b = T.scaffold_nested_subset("D0", rows, scaffold, 0.5)
    c = T.scaffold_nested_subset("D0", rows, scaffold, 1.0)
    assert set(a.tolist()) <= set(b.tolist()) <= set(c.tolist())
    assert len(c) == 60
    assert len(a) >= int(np.ceil(0.25 * 60))


def test_descriptor_blocks_are_finite_and_normalised():
    rs_struct = pytest.importorskip("rs_struct")
    path = C.DATA / "D0" / "CORE_desc.npz"
    if not path.is_file():
        pytest.skip("prepared assets not present")
    with np.load(path, allow_pickle=False) as handle:
        raw = {k: np.asarray(handle[k]) for k in handle.files if k.startswith("raw_")}
    for key, arr in raw.items():
        assert np.isfinite(arr).all(), key
        norms = np.linalg.norm(arr, axis=1)
        assert norms.max() <= 1.0 + 1e-6, key
