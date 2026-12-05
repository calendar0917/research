"""Fast CPU unit tests for the shared-computation round (no GPU, no assets)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import scg_common as C
import scg_model as M


def test_lr_schedule_endpoints():
    import scg_train as T

    n = 2856
    spe = int(np.ceil(n / C.BATCH_SIZE))
    total = C.EPOCHS * spe
    assert T.lr_at(0, n) == pytest.approx(0.1 * C.PEAK_LR)
    assert T.lr_at(C.WARMUP_EPOCHS * spe, n) == pytest.approx(C.PEAK_LR, rel=1e-9)
    assert T.lr_at(total - 1, n) < 1.2e-5


def test_linear_arm_is_purely_linear_local():
    model = M.build(local="lin", local_dropout=0.0, seed=0)
    q = torch.randn(7, C.Q_DIM)
    with torch.no_grad():
        z = model.atom_z(q)
        ref = model.C(q @ model.B + model.b)
    assert torch.equal(z, ref)
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.modules())


def test_calibration_matches_target_rms():
    model = M.build(local="nl", local_dropout=0.0, seed=0)
    q = np.random.default_rng(0).standard_normal((512, C.Q_DIM)).astype(np.float32)
    info = model.calibrate(q, target_rms=1.0)
    assert info["pre_rms_after"] == pytest.approx(1.0, rel=1e-4)
    assert info["pre_rms_before"] > 0


def test_real_null_init_and_params_identical():
    a = M.build(local="nl", local_dropout=0.0, seed=0)
    b = M.build(local="nl", local_dropout=0.0, seed=0)
    assert M.init_state_hash(a) == M.init_state_hash(b)
    assert M.parameter_report(a)["n_parameters"] == M.parameter_report(b)["n_parameters"]


def test_early_and_local_parameter_match():
    a = M.build(local="nl", local_dropout=0.0, seed=0)
    b = M.build(local="early", local_dropout=0.0, seed=0)
    assert M.parameter_report(a)["n_parameters"] == M.parameter_report(b)["n_parameters"]


def test_use_v_zero_makes_reader_input_depend_only_on_first_moment():
    torch.manual_seed(0)
    a = M.build(local="nl", local_dropout=0.0, seed=0, use_v=False).eval()
    batch = {"q": torch.randn(9, C.Q_DIM), "n": torch.tensor([3.0, 2.0, 4.0]),
             "atom_graph": torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2])}
    captured = {}
    handle = a.reader.register_forward_hook(lambda mod, inp, out: captured.setdefault("x", inp[0]))
    with torch.no_grad():
        a(batch)
    handle.remove()
    assert float(captured["x"][:, 8:12].abs().max()) == 0.0
