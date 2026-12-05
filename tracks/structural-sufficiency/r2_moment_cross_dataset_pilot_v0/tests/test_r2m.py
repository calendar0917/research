"""Focused unit tests for the cross-dataset pilot (CPU, no GPU needed).

Run with ``uv run pytest -q tracks/structural-sufficiency/r2_moment_cross_dataset_pilot_v0/tests``.
The heavy dataset-level checks live in ``code/r2m_checks.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import r2m_common as C  # noqa: E402
import r2m_data as D  # noqa: E402
import r2m_model as M  # noqa: E402
import r2m_sources as S  # noqa: E402
import r2m_struct as ST  # noqa: E402


def _toy_view(n_atoms: int = 5, zinc: bool = True) -> dict:
    rows = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]
    bond_u = np.asarray([r[0] for r in rows], np.int64)
    bond_v = np.asarray([r[1] for r in rows], np.int64)
    atom_feat = np.zeros((n_atoms, 1 if zinc else 9), np.int64)
    atom_feat[0, 0] = 2
    bond_feat = np.ones((len(rows), 1 if zinc else 3), np.int64)
    ring = S.ring_descriptors(n_atoms, bond_u, bond_v)
    scal = S.atom_scalars(ring["degree"], ring["min_ring"], ring["in_cycle"])
    graph = np.asarray([np.log1p(n_atoms), np.log1p(len(rows)), 1.0, 1.0,
                        float(ring["degree"].mean()), float(ring["degree"].max()),
                        float(ring["in_cycle"].mean()), 0.0], np.float64)
    return {"row": 0, "n_atoms": n_atoms, "n_bonds": len(rows), "atom_feat": atom_feat,
            "bond_feat": bond_feat, "bond_u": bond_u, "bond_v": bond_v,
            "degree": ring["degree"], "min_ring": ring["min_ring"],
            "in_cycle": ring["in_cycle"], "atom_scalars": scal, "graph_scalars": graph}


def test_builder_matches_frozen_gwic_on_toy() -> None:
    import gwic_structure as GS

    view = _toy_view(6, zinc=False)
    mine = ST.build_fast(view)
    ref = GS.build_molecule_struct(dict(view, graph_cycle_rank=1, graph_n_components=1))
    for field in ("dist1_atoms", "dist1_ptr", "dist2_atoms", "dist2_ptr", "path_cat",
                  "path_end_type", "path_closure", "path_end_atom", "path_ptr",
                  "r2_bond", "r2_bond_bucket", "r2_bond_ptr"):
        assert np.array_equal(np.asarray(mine[field]), np.asarray(getattr(ref, field))), field


def test_ring_descriptors_on_five_ring() -> None:
    view = _toy_view(5)
    assert np.asarray(view["min_ring"]).tolist() == [5, 5, 5, 5, 5]
    assert int(view["degree"].max()) == 2
    assert bool(np.asarray(view["in_cycle"]).all())


def test_state_is_permutation_invariant() -> None:
    view = _toy_view(7)
    perm = np.asarray([3, 0, 6, 2, 5, 1, 4])
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    pv = dict(view)
    for key in ("atom_feat", "atom_scalars", "degree", "min_ring", "in_cycle"):
        pv[key] = np.asarray(view[key])[perm]
    pv["bond_u"] = inv[np.asarray(view["bond_u"])]
    pv["bond_v"] = inv[np.asarray(view["bond_v"])]
    model = M.R2MModel([21], [5], 0,
                       {"atom_scalar_mean": np.zeros(5, np.float32),
                        "atom_scalar_scale": np.ones(5, np.float32),
                        "graph_mean": np.zeros(8, np.float32),
                        "graph_scale": np.ones(8, np.float32)},
                       {**C.gwic_dims(), "mean_fit_atom_count": 7.0}, 0.0, 1).eval()
    a = D.collate_structs([ST.build_fast(view)])
    b = D.collate_structs([ST.build_fast(pv)])
    with torch.no_grad():
        ua = model(a)["U"]
        ub = model(b)["U"]
    assert torch.allclose(ua, ub, atol=1e-5)


def test_repeat_index_matches_loop() -> None:
    starts = np.asarray([0, 5, 5, 9], np.int64)
    counts = np.asarray([5, 0, 4, 2], np.int64)
    expected = np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts)])
    assert np.array_equal(D._repeat_index(starts, counts), expected)


def test_no_recursive_module() -> None:
    model = M.R2MModel([21], [5], 0,
                       {"atom_scalar_mean": np.zeros(5, np.float32),
                        "atom_scalar_scale": np.ones(5, np.float32),
                        "graph_mean": np.zeros(8, np.float32),
                        "graph_scale": np.ones(8, np.float32)},
                       {**C.gwic_dims(), "mean_fit_atom_count": 7.0}, 0.0, 1)
    info = M.no_recursive_state(model)
    assert not info["recurrent_modules"]
    assert not info["encode_h_mentions_h_as_input"]


def test_lr_schedules_are_monotone_and_bounded() -> None:
    zinc = [C.zinc_lr_at(s, warmup_steps=50, total_steps=1000, peak=1e-3, minimum=1e-5)
            for s in range(1001)]
    pcba = [C.pcba_lr_at(s, steps_per_epoch=100, total_steps_40=4000,
                         warmup_start=3e-5, peak=3e-4, minimum=1e-5)
            for s in range(2000)]
    assert zinc[0] < zinc[49] <= 1e-3
    assert abs(zinc[-1] - 1e-5) < 1e-9
    assert pcba[0] < pcba[99] <= 3e-4
    assert all(x >= 9.9e-6 for x in pcba)
    assert pcba[100] > pcba[1999]
