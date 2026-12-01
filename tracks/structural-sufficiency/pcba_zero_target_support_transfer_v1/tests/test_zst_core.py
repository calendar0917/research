"""CPU tests for the round's fixed mechanics (no GPU, no large cache)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import zst_common as C  # noqa: E402
import zst_eval as E  # noqa: E402
import zst_model as M  # noqa: E402
import zst_prep as P  # noqa: E402


def _block(bucket, index, addresses, frac=0.15, med=0.06, support=200, eligible=True,
           pos_in=None, neg_in=None, pos_out=None, neg_out=None):
    return {
        "bucket": bucket, "block_index": index, "size": len(addresses),
        "addresses": sorted(addresses), "local_indices": [a - C.S2_BASE for a in addresses],
        "frac_M": frac, "n_M": 0, "median_h_mass_ratio": med,
        "per_type_source_support": [support] * len(addresses),
        "min_per_type_source_support": support,
        "budget_inside": {"positive": pos_in or [20] * 16, "negative": neg_in or [500] * 16},
        "budget_outside": {"positive": pos_out or [30] * 16, "negative": neg_out or [800] * 16},
        "conditions": {"c1_frac": True, "c2_source_support": True, "c3_median_mass": True,
                       "c4_tasks": True, "c5_remaining": True},
        "eligible": eligible,
    }


def test_choose_holdout_closest_to_20pct_and_tiebreak():
    a = _block(10, 0, [300], frac=0.150)
    b = _block(12, 1, [301], frac=0.260)
    c = _block(11, 3, [302], frac=0.180)
    d = _block(11, 2, [303], frac=0.220)
    # both are 0.02 away -> tie broken by bucket then block index (11,2) wins
    assert P.choose_holdout([a, b, c, d])["addresses"] == [303]
    # ineligible candidates are ignored
    e = _block(9, 0, [304], frac=0.200, eligible=False)
    assert P.choose_holdout([e]) is None
    assert P.choose_holdout([e, a])["addresses"] == [300]


def test_evaluate_blocks_conditions_and_mass(tmp_path):
    dim = 16
    s2_base = 8
    n_train = 6
    # rows 0,1,2 have type 8; rows 3,4 have type 9; row 5 has no S2
    # one entry per (molecule, type), as in the real CSR
    s2_rows = np.array([0, 1, 2, 3, 4])
    s2_cols = np.array([8, 8, 8, 9, 9])
    s2_cnt = np.array([1, 2, 1, 1, 1])
    total = np.bincount(s2_rows, weights=s2_cnt.astype(float), minlength=n_train)
    src = np.array([True, True, True, True, True, False])
    y = np.full((n_train, 3), np.nan)
    y[:4, 0] = [1, 1, 0, 0]
    y[:4, 1] = [0, 0, 1, 1]
    y[4, 2] = 1
    y[5, 2] = 0
    blocks = [{"bucket": 1, "block_index": 0, "global_addresses": [8, 9]}]
    rec = P.evaluate_blocks(blocks, s2_rows, s2_cols, s2_cnt, total, src, y, [0, 1, 2], dim, s2_base)[0]
    assert rec["size"] == 2
    assert rec["n_M"] == 5
    assert rec["per_type_source_support"] == [3, 2]
    assert rec["median_h_mass_ratio"] == pytest.approx(1.0)
    assert rec["conditions"]["c1_frac"] is False  # 5/6 > 0.30
    assert rec["conditions"]["c2_source_support"] is False  # min support 3 < 100
    assert rec["conditions"]["c3_median_mass"] is True


class _Tiny:
    pass


def _frozen_model(dim=12, n_tasks=4, frozen=(2, 5), seed=0):
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(dim, C.WIDTH, generator=g) * 0.1
    w = torch.randn(n_tasks, C.WIDTH + C.N_SIZE, generator=g) * 0.1
    b = torch.zeros(n_tasks)
    return M.FrozenRowModel(dim, n_tasks, E, w, b, list(frozen)), E


def test_frozen_rows_bitexact_under_adamw_weight_decay():
    model, E0 = _frozen_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.5)
    rows = torch.as_tensor([2, 5])
    mask = torch.zeros(12, dtype=torch.bool)
    mask[rows] = True
    X = torch.randn(20, 12) * 0.1
    X[:, rows] = 0.0  # no H feature, exactly like the real training pool
    xyz = torch.randn(20, C.N_SIZE)
    for _ in range(5):
        out = model.forward_dense(X, xyz)
        loss = out.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert torch.all(model.E_free.grad[rows] == 0)
        opt.step()
        assert torch.all(model.E_free[rows] == 0)
    E1 = model.effective_E().detach()
    assert torch.equal(E1[rows], E0[rows])
    assert not torch.equal(E1[~mask], E0[~mask])


def test_frozen_row_reload_is_exact():
    model, _ = _frozen_model()
    with torch.no_grad():
        model.E_free.add_(torch.randn_like(model.E_free))
    state = model.state_for_checkpoint()
    model2, _ = _frozen_model(seed=99)
    model2.load_state_dicts(state)
    assert torch.equal(model.effective_E(), model2.effective_E())
    assert torch.equal(model.head.weight, model2.head.weight)


def test_scorable_tasks_and_macro():
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    p = np.array([[3, -3], [2, -2], [-2, 2], [-3, 3]], dtype=float)
    recs = E.per_task_ap(y, p, [0, 1])
    assert E.scorable_tasks(recs, min_pos=2, min_neg=2) == [0, 1]
    assert E.macro_over(recs, [0, 1]) == pytest.approx(1.0)
    assert E.scorable_tasks(recs, min_pos=3, min_neg=2) == []


def test_paired_bce_direction():
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    better = np.array([[4, -4], [4, -4], [-4, 4], [-4, 4]], dtype=float)
    worse = np.zeros_like(y)
    d = E.paired_bce(better, worse, y)
    assert d["positive"]["mean_bce_diff"] < 0
    assert d["negative"]["mean_bce_diff"] < 0
    assert d["positive"]["fraction_a_better"] == 1.0


def test_s2_view_selects_only_s2_of_train_rows():
    class CSR:
        indptr = np.array([0, 2, 5, 7], dtype=np.int64)
        indices = np.array([1, 8, 2, 9, 10, 3, 11], dtype=np.int32)
        counts = np.array([1, 2, 1, 1, 1, 1, 1], dtype=np.int16)
    rows, cols, cnt = P.s2_train_view(CSR, n_train=3, s2_base=8)
    assert rows.tolist() == [0, 1, 1, 2]
    assert cols.tolist() == [8, 9, 10, 11]
    assert cnt.tolist() == [2, 1, 1, 1]
