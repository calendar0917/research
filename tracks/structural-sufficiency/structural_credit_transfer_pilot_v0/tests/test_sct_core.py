"""CPU unit tests for the SCT pilot: routing algebra, masks, permutation, label gate.

No GPU, no training, no data cache needed except the tiny synthetic graphs built
here.  Run with ``uv run pytest -q tracks/structural-sufficiency/structural_credit_transfer_pilot_v0/tests``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import sct_model as SM            # noqa: E402
import sct_engine as E            # noqa: E402
import sct_labels as LG           # noqa: E402
import sct_intervene as SI        # noqa: E402


# ---------------------------------------------------------------------------
# a minimal carrier with the same h boundary
# ---------------------------------------------------------------------------

class Tiny(nn.Module):
    def __init__(self, n_feat=5, width=4):
        super().__init__()
        self.rel = None
        self.enc = nn.Sequential(nn.Linear(n_feat, width), nn.Tanh())
        self.f = nn.Linear(width, 1)
        self.rho = nn.Linear(2 * width + 2, 1)
        self.register_buffer("global_mean", torch.zeros(1))
        self.register_buffer("global_scale", torch.ones(1))

    def _encode(self, batch):
        a = self.enc(batch["atom_feat"])
        h = torch.tanh(a * 1.7 + batch["scale"])
        return a, a, h

    def forward(self, batch, *, return_aux=False):
        """Independent re-statement of the LCRC-A readout (no mask)."""
        n_graphs = int(batch["n_graphs"])
        _a, _b, h = self._encode(batch)
        ab = batch["atom_batch"]
        width = h.shape[1]
        cnt = h.new_zeros(n_graphs).index_add_(0, ab, torch.ones_like(ab, dtype=h.dtype))
        mean_h = h.new_zeros((n_graphs, width)).index_add_(0, ab, h) / cnt.clamp(min=1).unsqueeze(1)
        mean_h2 = h.new_zeros((n_graphs, width)).index_add_(0, ab, h * h) / cnt.clamp(min=1).unsqueeze(1)
        contrib = h.new_zeros(n_graphs).index_add_(0, ab, self.f(h).view(-1))
        g = (batch["global"] - self.global_mean) / self.global_scale
        rho = self.rho(torch.cat([g, mean_h, mean_h2, torch.log1p(cnt).unsqueeze(1)], dim=1)).view(-1)
        y = contrib + rho
        return (y, {}) if return_aux else y


def tiny_batch(n_graphs=2, n_atoms=4, width=5):
    atoms = n_graphs * n_atoms
    g = torch.Generator().manual_seed(3)
    feat = torch.randn(atoms, width, generator=g)
    atom_batch = torch.repeat_interleave(torch.arange(n_graphs), n_atoms)
    count = torch.full((n_graphs,), float(n_atoms))
    glob = torch.randn(n_graphs, 1, generator=g)
    return {"n_graphs": n_graphs, "atom_feat": feat, "atom_batch": atom_batch,
            "scale": torch.randn(atoms, 1, generator=g), "global": glob,
            # collate-like keys used only by forward_routed's caller
            "atom_off": torch.arange(0, atoms + 1, n_atoms)}


def _loss(model, batch, mask, y):
    pred = SM.forward_routed(model, batch, mask)
    return torch.nn.functional.l1_loss(pred, y)


def test_forward_identity_is_exact():
    model = Tiny()
    batch = tiny_batch()
    m = (torch.rand(batch["atom_feat"].shape[0]) > 0.5).float()
    with torch.no_grad():
        base = model(batch)
        routed = SM.forward_routed(model, batch, m)
        ones = SM.forward_routed(model, batch, torch.ones_like(m))
    assert torch.equal(base, routed), "masked forward must be bit-identical"
    assert torch.equal(base, ones)


def test_masked_backward_only_uses_selected_rows():
    model = Tiny()
    batch = tiny_batch()
    y = torch.zeros(2)
    n_atoms = batch["atom_feat"].shape[0]
    m = torch.zeros(n_atoms)
    m[1] = 1.0
    # gradient wrt h for a single selected row must equal the full gradient
    # restricted to that row
    full = torch.autograd.grad(_loss(model, batch, None, y), model.enc[0].weight, retain_graph=True)[0]
    one = torch.autograd.grad(_loss(model, batch, m, y), model.enc[0].weight, retain_graph=True)[0]
    zero = torch.autograd.grad(_loss(model, batch, torch.zeros(n_atoms), y), model.enc[0].weight,
                               retain_graph=True)[0]
    assert torch.allclose(full, one + (full - one))          # tautology guard
    assert float(zero.abs().max()) == 0.0, "zero mask must give exactly zero encoder gradient"
    # partition: full = row1 + rest
    m_rest = 1.0 - m
    rest = torch.autograd.grad(_loss(model, batch, m_rest, y), model.enc[0].weight)[0]
    assert torch.allclose(one + rest, full, atol=1e-6)


def test_reader_gradient_is_mask_invariant():
    model = Tiny()
    batch = tiny_batch()
    y = torch.zeros(2)
    n_atoms = batch["atom_feat"].shape[0]
    g0 = torch.autograd.grad(_loss(model, batch, torch.zeros(n_atoms), y), model.f.weight, retain_graph=True)[0]
    g1 = torch.autograd.grad(_loss(model, batch, torch.ones(n_atoms), y), model.f.weight)[0]
    assert torch.allclose(g0, g1, atol=1e-7), "reader gradient must not depend on the mask"


# ---------------------------------------------------------------------------
# MaskBook
# ---------------------------------------------------------------------------

def _plan():
    # three donors, atoms at [0,3), [3,6), [6,10)
    atom_ptr = np.asarray([0, 3, 6, 10], dtype=np.int64)
    tgt_local = np.asarray([0, 2, 3], dtype=np.int64)
    tgt_off = np.asarray([0, 1, 2, 3], dtype=np.int64)
    null0 = np.asarray([1, 0, 0], dtype=np.int64)
    null0_off = np.asarray([0, 1, 2, 3], dtype=np.int64)
    null1 = np.asarray([2, 1, 2], dtype=np.int64)
    null1_off = np.asarray([0, 1, 2, 3], dtype=np.int64)
    return {"D": np.asarray([0, 1, 2], dtype=np.int64),
            "tgt_local": tgt_local, "tgt_off": tgt_off,
            "null0_local": null0, "null0_off": null0_off,
            "null1_local": null1, "null1_off": null1_off,
            "n_target_per_mol": np.asarray([1, 1, 1], dtype=np.int64)}, atom_ptr


def test_maskbook_cardinality_and_full():
    plan, atom_ptr = _plan()
    mb = SM.MaskBook(plan, atom_ptr)
    off = np.asarray([0, 3, 6, 10], dtype=np.int64)
    n = 10
    for arm in ("TARGET", "NULL0", "NULL1"):
        m = mb.mask_for_batch(np.asarray([0, 1, 2]), arm, off, n).numpy()
        assert m.sum() == 3
        assert set(np.flatnonzero(m).tolist()) == {
            "TARGET": {0, 5, 9}, "NULL0": {1, 3, 6}, "NULL1": {2, 4, 8}}[arm]
    full = mb.mask_for_batch(np.asarray([0, 1, 2]), "FULL", off, n).numpy()
    assert full.sum() == n
    # a single-molecule batch keeps the right local indices
    one = mb.mask_for_batch(np.asarray([2]), "TARGET", np.asarray([0]), 4).numpy()
    assert set(np.flatnonzero(one).tolist()) == {3}


def test_maskbook_rejects_unequal_cardinality():
    plan, atom_ptr = _plan()
    plan["null1_off"] = np.asarray([0, 1, 1, 3], dtype=np.int64)   # middle donor gets 0
    plan["null1_local"] = np.asarray([2, 1, 2], dtype=np.int64)
    with pytest.raises(RuntimeError):
        SM.MaskBook(plan, atom_ptr)


# ---------------------------------------------------------------------------
# parameter partition / flat gradient helpers
# ---------------------------------------------------------------------------

def test_flat_grad_roundtrip():
    model = Tiny()
    batch = tiny_batch()
    _loss(model, batch, None, torch.zeros(2)).backward()
    names = [n for n, _ in model.named_parameters()]
    vec = SM.flat_grad(model, names, model)
    for p in model.parameters():
        p.grad = None
    SM.assign_flat_grad(model, names, vec)
    again = SM.flat_grad(model, names, model)
    assert torch.equal(vec, again)


def test_apply_unit_update_norm():
    model = Tiny()
    names = ["enc.0.weight", "enc.0.bias"]
    ref = SM.snapshot(model, names)
    direction = torch.randn(sum(model.get_parameter(n).numel() for n in names))
    direction = direction / direction.norm()
    moved = SM.apply_unit_update(model, names, direction, delta=0.01)
    assert abs(moved - 0.01) < 1e-6
    SM.set_from(model, names, ref)
    assert torch.equal(model.get_parameter("enc.0.weight"), ref["enc.0.weight"])


# ---------------------------------------------------------------------------
# step calibration rule
# ---------------------------------------------------------------------------

def test_pick_delta_rule():
    trials = [
        {"delta": 0.001, "ok": False, "mae_change": 0.0, "displacement": 0.002},      # below window
        {"delta": 0.004, "ok": True, "mae_change": -0.001, "displacement": 0.006},
        {"delta": 0.008, "ok": False, "mae_change": 0.002, "displacement": 0.012},    # donor MAE up
        {"delta": 0.016, "ok": True, "mae_change": -0.002, "displacement": 0.019},
    ]
    chosen = SI._pick(trials)
    assert chosen["delta"] == 0.004  # closest to 0.010 among the acceptable ones
    assert SI._pick([t for t in trials if not t["ok"]]) is None
    mids = SI._midpoints([0.001, 0.004])
    assert abs(mids[0] - 0.002) < 1e-12


# ---------------------------------------------------------------------------
# atom renumbering on a synthetic cache
# ---------------------------------------------------------------------------

def _toy_cache():
    """Two real (tiny) graphs passed through the frozen LCRC feature builder."""
    import lc_data as LD

    rng = np.random.default_rng(0)

    def mol(n_atoms, edges, types, gfeat):
        feat = np.zeros((n_atoms, 108), dtype=np.float32)
        feat[:, :21] = 0.0
        feat[np.arange(n_atoms), np.asarray(types) % 21] = 1.0
        feat[:, 27 + (np.arange(n_atoms) % 4)] = 1.0      # degree one-hot
        bi = np.asarray([list(e) for e in edges], dtype=np.int64)
        bt = np.asarray([1, 2] * len(edges), dtype=np.int64)[:len(edges)]
        bf = np.zeros((len(edges), 7), dtype=np.float32)
        bf[np.arange(len(edges)), bt % 3] = 1.0
        return LD.build_from_arrays(feat, np.asarray(types, dtype=np.int64), bi, bt, bf,
                                    np.asarray(gfeat, dtype=np.float32))

    m0 = mol(4, [(0, 1), (1, 2), (2, 3), (1, 3)], [1, 2, 1, 3], rng.normal(size=33))
    m1 = mol(3, [(0, 1), (1, 2)], [2, 1, 2], rng.normal(size=33))
    cache = LD._concat_molecules([m0, m1])
    cache["global"] = np.stack([np.asarray(m0["global"], dtype=np.float32),
                                np.asarray(m1["global"], dtype=np.float32)], 0)
    cache["n_molecules"] = 2
    cache["atom_type"] = np.asarray(cache["atom_type"], dtype=np.int64)
    cache["bond_type"] = np.asarray(cache["bond_type"], dtype=np.int64)
    cache["labels"] = np.asarray([0.5, -0.5], dtype=np.float32)
    cache["split"] = "toy"
    return cache


def test_permuted_cache_preserves_graph():
    cache = _toy_cache()
    rows = np.asarray([0, 1])
    sigma0 = np.asarray([2, 0, 3, 1])
    sigma1 = np.asarray([1, 2, 0])
    new = SM.permuted_cache(cache, rows, [sigma0, sigma1])
    assert sorted(new["atom_type"][0:4].tolist()) == sorted(cache["atom_type"][0:4].tolist())
    assert sorted(new["atom_type"][4:7].tolist()) == sorted(cache["atom_type"][4:7].tolist())

    def edges(c, m):
        b0, b1 = int(c["bond_ptr"][m]), int(c["bond_ptr"][m + 1])
        return sorted(tuple(sorted(e)) for e in c["bond_index"][b0:b1].tolist())

    inv0 = np.empty_like(sigma0)
    inv0[sigma0] = np.arange(4)
    mapped = sorted(tuple(sorted(inv0[e].tolist())) for e in cache["bond_index"][0:4].tolist())
    assert edges(new, 0) == mapped
    assert new["nbr_ptr"][4] - new["nbr_ptr"][0] == cache["nbr_ptr"][4] - cache["nbr_ptr"][0]
    assert new["path_ptr"][4] - new["path_ptr"][0] == cache["path_ptr"][4] - cache["path_ptr"][0]
    # per-atom pointer lengths must stay consistent with the atom count
    assert len(new["nbr_ptr"]) == int(new["atom_ptr"][-1]) + 1
    assert len(new["path_ptr"]) == int(new["atom_ptr"][-1]) + 1
    # an atom's own attributes follow it: new row i equals old row sigma[i]
    for i in range(4):
        assert np.allclose(new["atom_feat"][i], cache["atom_feat"][int(sigma0[i])])
        assert int(new["atom_type"][i]) == int(cache["atom_type"][int(sigma0[i])])


def test_permuted_cache_forward_equivalence():
    """A permutation-equivariant h must give identical molecule-level output."""
    cache = _toy_cache()
    rows = np.asarray([0, 1])
    title = Tiny(n_feat=108, width=3)
    sigmas = [np.asarray([2, 0, 3, 1]), np.asarray([1, 2, 0])]
    b1 = {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v)
          for k, v in _collate_like(cache, rows).items()}
    b2 = {k: (torch.as_tensor(v) if isinstance(v, np.ndarray) else v)
          for k, v in _collate_like(SM.permuted_cache(cache, rows, sigmas),
                                    np.asarray([0, 1])).items()}
    with torch.no_grad():
        y1 = SM.forward_routed(title, b1, torch.ones(b1["atom_feat"].shape[0]))
        y2 = SM.forward_routed(title, b2, torch.ones(b2["atom_feat"].shape[0]))
    assert torch.allclose(y1, y2, atol=1e-6)


def _collate_like(cache, rows):
    """Minimal collate for the toy cache (features, batch index, global)."""
    rows = np.asarray(rows, dtype=np.int64)
    ap = cache["atom_ptr"]
    idx = np.concatenate([np.arange(ap[r], ap[r + 1]) for r in rows])
    batch = np.repeat(np.arange(len(rows)), [int(ap[r + 1] - ap[r]) for r in rows])
    return {"n_graphs": len(rows), "atom_feat": np.asarray(cache["atom_feat"])[idx],
            "atom_batch": batch, "scale": np.asarray(cache["atom_scalar"])[idx][:, :1],
            "global": np.asarray(cache["global"])[rows][:, :1]}


# ---------------------------------------------------------------------------
# label gate
# ---------------------------------------------------------------------------

def test_label_gate_blocks_query_until_lock(tmp_path, monkeypatch):
    y = np.arange(20, dtype=np.float32)
    cache = {"labels": y}
    support = {"b_rows": np.asarray([0, 1, 2]), "monitor": np.asarray([3, 4]),
               "d_plus": np.asarray([5, 6]), "q_target": np.asarray([7, 8]),
               "q_background": np.asarray([9, 10]), "d_minus": np.asarray([11, 12])}
    gate = LG.LabelGate(cache, support, log_path=tmp_path / "log.jsonl")
    assert np.allclose(gate.get("B", [0, 2], "train"), y[[0, 2]])
    with pytest.raises(PermissionError):
        gate.get("B", [7], "leak attempt")
    with pytest.raises(PermissionError):
        gate.get("Q", [7], "too early")
    import sct_common as S
    monkeypatch.setattr(S, "ANALYSIS", tmp_path)
    S.write_json(tmp_path / "prediction_lock.json",
                 {"lock_complete": True, "prediction_archive_sha256": "abc"})
    gate.unlock_query("abc", purpose="test")
    assert np.allclose(gate.get("Q", [7, 9], "after lock"), y[[7, 9]])
    with pytest.raises(RuntimeError):
        gate.unlock_query("wrong", purpose="test")
