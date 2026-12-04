"""Data-free tests of the readout masks, matched heads and initial states."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import ldr_common as C  # noqa: E402
import ldr_models as M  # noqa: E402


def fake_bundle():
    norm = {
        "global_mean": np.zeros(C.GLOBAL_DIM, dtype=np.float32),
        "global_scale": np.ones(C.GLOBAL_DIM, dtype=np.float32),
    }
    return SimpleNamespace(norm=norm)


def fake_batch(n_atoms: int = 23, n_graphs: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    h = torch.as_tensor(rng.standard_normal((n_atoms, C.HIDDEN)).astype(np.float32))
    counts = np.array([4, 5, 6, 3, 5], dtype=np.int64)
    assert int(counts.sum()) == n_atoms and counts.size == n_graphs
    atom_batch = torch.as_tensor(np.repeat(np.arange(n_graphs), counts), dtype=torch.long)
    global_feat = torch.as_tensor(rng.standard_normal((n_graphs, C.GLOBAL_DIM)).astype(np.float32))
    return {"h": h, "atom_batch": atom_batch, "n_graphs": n_graphs, "global": global_feat}


def test_block_definitions():
    assert C.BLOCKS["sum"] == (0, 128)
    assert C.BLOCKS["mean"] == (128, 256)
    assert C.BLOCKS["second_moment"] == (256, 384)
    assert C.BLOCKS["learned_pooling"] == (384, 512)
    assert C.BLOCKS["global"] == (512, 554)
    assert C.BLOCKS["size"] == (554, 556)
    assert C.ARM_BLOCKS["S"] == ("sum",)
    assert C.ARM_BLOCKS["SN"] == ("sum", "mean", "size")
    assert C.ARM_BLOCKS["SN-D"] == ("sum", "mean", "second_moment", "learned_pooling", "size")
    assert C.ARM_BLOCKS["SN-G"] == ("sum", "mean", "global", "size")
    assert C.ARM_BLOCKS["FULL"] == tuple(C.BLOCK_ORDER)


def test_masks_are_exactly_zero_where_disabled():
    b = fake_bundle()
    batch = fake_batch()
    for arm in C.ARMS:
        model = M.build_arm(arm, b)
        model.eval()
        with torch.no_grad():
            parts = model.parts(batch)
        mask = C.block_mask(arm)
        assert parts["z"].shape == (batch["h"].shape[0], C.K)
        assert (parts["z_reader"][:, ~mask] == 0).all()
        assert parts["reader_input"].shape[1] == C.HIDDEN
        assert (parts["reader_input"][:, C.K:] == 0).all()
        manual = model.reader.predictor(parts["z_reader"]).view(-1)
        assert torch.equal(parts["pred_std"], manual)


def test_masked_reader_math_matches_inherited_reader_with_ones_mask():
    """With an all-ones mask the subclass must reproduce CommonReader.parts exactly."""
    import crc_models as CRM

    b = fake_bundle()
    batch = fake_batch(seed=3)
    masked = M.MaskedCommonReader(b.norm, np.ones(C.Z_DIM, dtype=bool))
    plain = CRM.CommonReader(b.norm)
    plain.load_state_dict({k: v for k, v in masked.state_dict().items()
                           if k in plain.state_dict()}, strict=True)
    masked.eval()
    plain.eval()
    with torch.no_grad():
        a = masked.parts(batch["h"], batch["atom_batch"], batch["n_graphs"],
                         {"global": batch["global"]})
        p = plain.parts(batch["h"], batch["atom_batch"], batch["n_graphs"],
                        {"global": batch["global"]})
    for key in ("s1", "m1", "m2", "sq", "global_z"):
        assert torch.equal(a[key], p[key]), key
    assert torch.equal(a["z_raw"], p["z"])
    assert torch.equal(a["z_reader"], p["z"])
    assert torch.equal(a["pred_std"], p["pred_std"])


def test_nan_in_disabled_blocks_cannot_leak():
    b = fake_bundle()
    batch = fake_batch(seed=5)
    for arm in C.ARMS:
        model = M.build_arm(arm, b)
        model.eval()
        mask = C.block_mask(arm)
        orig = model.reader.blocks

        def poisoned(h, atom_batch, n_graphs, batch_, *, _orig=orig, _mask=mask):
            parts = _orig(h, atom_batch, n_graphs, batch_)
            raw = parts["z_raw"].clone()
            raw[:, ~torch.as_tensor(_mask)] = float("nan")
            parts["z_raw"] = raw
            return parts

        model.reader.blocks = poisoned
        with torch.no_grad():
            pred = model(batch)
        assert torch.isfinite(pred).all(), arm
        assert (model.parts(batch)["z_reader"][:, ~mask] == 0).all(), arm


def test_q_bias_cannot_leak_when_disabled():
    b = fake_bundle()
    batch = fake_batch(seed=7)
    for arm in C.ARMS:
        model = M.build_arm(arm, b)
        model.eval()
        with torch.no_grad():
            before = model(batch).clone()
            model.reader.q.bias.add_(1.0)
            after = model(batch)
        if "learned_pooling" in C.ARM_BLOCKS[arm]:
            assert not torch.equal(before, after), arm
        else:
            assert torch.equal(before, after), arm


def test_global_perturbation_invariance_without_global_block():
    b = fake_bundle()
    batch = fake_batch(seed=9)
    for arm in C.ARMS:
        model = M.build_arm(arm, b)
        model.eval()
        with torch.no_grad():
            base = model(batch).clone()
            corrupted = dict(batch)
            corrupted["global"] = torch.full_like(batch["global"], float("nan"))
            nan_pred = model(corrupted)
            corrupted = dict(batch)
            corrupted["global"] = torch.zeros_like(batch["global"])
            zero_pred = model(corrupted)
        if "global" in C.ARM_BLOCKS[arm]:
            continue
        assert torch.isfinite(nan_pred).all()
        assert torch.equal(base, nan_pred), arm
        assert torch.equal(base, zero_pred), arm


def test_matched_parameter_counts_and_initial_states():
    b = fake_bundle()
    reports = {}
    for arm in C.ARMS:
        model = M.build_arm(arm, b)
        reports[arm] = {"params": M.parameter_report(model), "init": M.init_report(model),
                        "mask": M.mask_report(model)}
    reference = reports["FULL"]
    for arm, rep in reports.items():
        assert rep["params"]["n_parameters"] == C.READER_PARAMS + C.K * C.HIDDEN
        assert rep["params"]["parameter_shapes"] == reference["params"]["parameter_shapes"]
        assert rep["init"]["parameter_state_sha256"] == reference["init"]["parameter_state_sha256"]
        assert rep["init"]["bottleneck_sha256"] == reference["init"]["bottleneck_sha256"]
        assert rep["init"]["head_sha256"] == reference["init"]["head_sha256"]
        assert rep["mask"]["mask_sha256"] == C.mask_sha256(arm)


def test_full_initial_state_equals_previous_round_a4():
    b = fake_bundle()
    old = C.GM_OLD.FamilyA(C.K, C.GM_OLD.build_reader(b))
    new = M.build_arm("FULL", b)
    old_params = {k: v.detach().clone() for k, v in old.state_dict().items()
                  if k in dict(old.named_parameters())}
    new_params = {k: v.detach().clone() for k, v in new.state_dict().items()
                  if k in dict(new.named_parameters())}
    assert set(old_params) == set(new_params)
    for key in old_params:
        assert torch.equal(old_params[key], new_params[key]), key


def test_batch_order_matches_previous_round():
    rows = np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64)
    rng = np.random.default_rng(C.SEED)
    orders = [C.sha256_array(rng.permutation(rows)) for _ in range(C.EPOCHS)]
    assert C.sha256_json(orders) == "c7c3c97313f8099aa5760cc1709b4e370561af211b6311d605d7c2dd5a9bb02f"


def test_arm_priority_order():
    assert C.ARM_ORDER == ("FULL", "S", "SN", "SN-D", "SN-G")
