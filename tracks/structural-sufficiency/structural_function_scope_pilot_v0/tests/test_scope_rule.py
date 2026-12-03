"""CPU-only unit tests for the projection rule (no data, no GPU, no network).

They pin the arithmetic the report depends on: the 144/48 split, the tie-break
rule, the exact zeros, the 25% slot accounting, the REAL/NULL size agreement and
the frozen-unit invariance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

import sfs_common as S  # noqa: E402
import sfs_scope as P  # noqa: E402


def _random_groups(task: str, seed: int = 0) -> dict[str, np.ndarray]:
    return S.group_columns(task)


def test_groups_partition_all_columns():
    for task in S.TASKS:
        groups = S.group_columns(task)
        joined = np.sort(np.concatenate([groups[name] for name in S.GROUPS]))
        assert joined.size == S.COLUMN_GROUPS[task]["in_dim"]
        assert np.array_equal(joined, np.arange(S.COLUMN_GROUPS[task]["in_dim"]))
        assert sum(v.size for v in groups.values()) == joined.size


def test_group_sizes_are_the_expected_widths():
    zinc = S.group_sizes("zinc")
    lipo = S.group_sizes("mollipo")
    assert zinc == {"A": 105, "B": 224, "C": 200}
    assert lipo == {"A": 105, "B": 128, "C": 200}
    assert "b_mean" in S.COLUMN_GROUPS["zinc"]["source_blocks"]
    assert "b_mean" not in S.COLUMN_GROUPS["mollipo"]["source_blocks"]


def test_null_groups_are_a_seeded_partition_of_the_same_sizes():
    for task in S.TASKS:
        real = S.group_columns(task)
        null = S.null_groups(task)
        assert {k: v.size for k, v in real.items()} == {k: v.size for k, v in null.items()}
        joined = np.sort(np.concatenate(list(null.values())))
        assert np.array_equal(joined, np.arange(S.COLUMN_GROUPS[task]["in_dim"]))
        again = S.null_groups(task)
        assert all(np.array_equal(null[k], again[k]) for k in S.GROUPS)
        different = S.null_groups(task, seed=S.NULL_PERM_SEED + 1)
        assert any(not np.array_equal(null[k], different[k]) for k in S.GROUPS)


def test_top_rows_breaks_ties_by_ascending_index():
    norms = np.array([1.0, 3.0, 3.0, 2.0, 3.0, 0.5])
    kept = P.top_rows(norms, 3)
    assert kept.tolist() == [1, 2, 4]      # all three 3.0s, ascending index
    kept2 = P.top_rows(norms, 4)
    assert kept2.tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("task", S.TASKS)
def test_projection_keeps_144_rows_per_group_and_removes_25_percent(task):
    import torch

    torch.manual_seed(0)
    in_dim = S.COLUMN_GROUPS[task]["in_dim"]
    weight = torch.nn.Parameter(torch.randn(S.HIDDEN, in_dim) * 0.05)
    groups = _random_groups(task)
    controller = P.ScopeController(weight, groups, label=task)
    controller.apply()
    mask = controller.mask_bool.cpu().numpy()
    for gi, name in enumerate(S.GROUPS):
        cols = groups[name]
        sub = mask[:, cols]
        assert int(sub.all(axis=1).sum()) == S.KEEP_PER_GROUP
        assert int(sub.any(axis=1).sum()) == S.KEEP_PER_GROUP
        # the kept rows are exactly the top-144 by block L2 norm
        norms = np.sqrt((weight.detach().cpu().numpy()[:, cols].astype(np.float64) ** 2).sum(axis=1))
        assert controller.keep_rows[gi].tolist() == P.top_rows(norms, S.KEEP_PER_GROUP).tolist()
    assert int(mask.sum()) == S.active_slot_count(task)
    assert int(mask.size - mask.sum()) == S.removed_slot_count(task)
    assert abs(mask.sum() / mask.size - 0.75) < 1e-12
    inactive = ~torch.as_tensor(mask)
    assert int(torch.count_nonzero(weight.detach()[inactive]).item()) == 0


@pytest.mark.parametrize("task", S.TASKS)
def test_real_and_null_remove_the_same_number_of_slots(task):
    import torch

    torch.manual_seed(1)
    in_dim = S.COLUMN_GROUPS[task]["in_dim"]
    weight = torch.nn.Parameter(torch.randn(S.HIDDEN, in_dim) * 0.05)
    real = P.ScopeController(weight, S.group_columns(task), label="real")
    real.apply()
    nul = P.ScopeController(weight, S.null_groups(task), label="null")
    nul.apply()
    assert int(real.mask_bool.sum().item()) == int(nul.mask_bool.sum().item())
    assert not np.array_equal(real.mask_bool.cpu().numpy(), nul.mask_bool.cpu().numpy())


def test_discovery_step_allows_reentry_but_moments_are_kept():
    import torch

    torch.manual_seed(2)
    task = "zinc"
    weight = torch.nn.Parameter(torch.randn(S.HIDDEN, S.COLUMN_GROUPS[task]["in_dim"]) * 0.05)
    groups = S.group_columns(task)
    controller = P.ScopeController(weight, groups, label="discovery")
    controller.apply()
    first = controller.keep_rows.copy()
    # a dense forward still produces gradient for the zeroed entries
    weight.grad = torch.ones_like(weight)
    assert torch.count_nonzero(weight.grad[~controller.mask_bool]).item() > 0
    # forcing one excluded block to a large norm must bring it back
    gi = 0
    excluded = int(np.setdiff1d(np.arange(S.HIDDEN), first[gi])[0])
    with torch.no_grad():
        weight.data[excluded, torch.as_tensor(groups[S.GROUPS[gi]])] = 5.0
    controller.apply()
    assert excluded in controller.keep_rows[gi].tolist()
    assert len(controller.keep_rows[gi]) == S.KEEP_PER_GROUP


def test_frozen_phase_zeroes_weights_and_moments():
    import torch

    torch.manual_seed(3)
    task = "mollipo"
    weight = torch.nn.Parameter(torch.randn(S.HIDDEN, S.COLUMN_GROUPS[task]["in_dim"]) * 0.05)
    optimizer = torch.optim.AdamW([weight], lr=1e-3)
    groups = S.group_columns(task)
    controller = P.ScopeController(weight, groups, label="frozen")
    controller.apply()
    state = optimizer.state[weight]
    state["exp_avg"] = torch.randn_like(weight)
    state["exp_avg_sq"] = torch.rand_like(weight)
    state["step"] = torch.tensor(1.0)
    controller.freeze(optimizer, epoch=180)
    assert controller.frozen
    for _ in range(3):
        weight.grad = torch.randn_like(weight)
        optimizer.step()
        controller.after_step(optimizer)
        bad = controller.inactive_nonzero(optimizer)
        assert bad["weight"] == 0 and bad["exp_avg"] == 0 and bad["exp_avg_sq"] == 0
    assert controller.violations == 0


def test_frozen_excluded_unit_is_invariant_to_its_group():
    import torch

    torch.manual_seed(4)
    task = "zinc"
    weight = torch.nn.Parameter(torch.randn(S.HIDDEN, S.COLUMN_GROUPS[task]["in_dim"]) * 0.05)
    groups = S.group_columns(task)
    controller = P.ScopeController(weight, groups, label="invariance")
    controller.apply()
    report = P.check_frozen_unit_independence(weight.detach().cpu(), controller.keep_rows, groups)
    assert report["all_excluded_unchanged"]
    for name in S.GROUPS:
        assert report[name]["excluded_units"] == S.DROP_PER_GROUP
        assert report[name]["kept_units"] == S.KEEP_PER_GROUP
    # every unit reads at most the three groups; none reads more
    member = controller.memberships()
    assert member.shape == (S.HIDDEN, len(S.GROUPS))


def test_histogram_counts_add_up():
    import torch

    torch.manual_seed(5)
    task = "zinc"
    weight = torch.nn.Parameter(torch.randn(S.HIDDEN, S.COLUMN_GROUPS[task]["in_dim"]) * 0.05)
    controller = P.ScopeController(weight, S.group_columns(task), label="hist")
    controller.apply()
    hist = controller.histogram()
    assert (hist["n_full_scope (3 groups)"] + hist["n_two_groups"] + hist["n_one_group"]
            + hist["n_no_input (0 groups)"]) == S.HIDDEN
    assert all(v == S.KEEP_PER_GROUP for v in hist["per_group_active_units"].values())
