"""Unit checks for the task-grounded structure discovery round.

Data-dependent tests are skipped when the frozen inherited assets are absent;
they never read official Valid/Test or the Teacher cache.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROUND = Path(__file__).resolve().parents[1]
CODE = ROUND / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import tg_common as C  # noqa: E402
import tg_match  # noqa: E402
from tg_discover import _roles_dense, _scaffold_stats  # noqa: E402
from tg_validate import _dev_pack, _mask_q  # noqa: E402

DATA_OK = (C.SP.PREV / "D0" / "x.npz").is_file() and \
          (C.ANALYSIS / "candidates_D0.json").is_file()


def test_score_formula():
    m = 40.0
    trimmed = 0.25
    assert m / (m + 10.0) * trimmed == pytest.approx(0.2)


def test_scaffold_stats_ignore_empty_ids():
    scaf = np.asarray([3, 3, 10, 10, 10, 40])
    contrib = np.asarray([0.1, 0.3, 0.2, 0.2, 0.2, -0.1])
    mean, trimmed, n = _scaffold_stats(scaf, contrib)
    assert n == 3
    assert mean == pytest.approx((0.2 + 0.2 - 0.1) / 3.0)
    assert trimmed == pytest.approx(mean)  # 10 % of 3 -> no observation trimmed


def test_relative_difference():
    assert C.relative_diff(1.15, 1.0) == pytest.approx(0.15)
    assert C.relative_diff(0.85, 1.0) == pytest.approx(0.15)
    assert C.relative_diff(0.0, 0.0) == 0.0


def test_bootstrap_shapes():
    rng = np.random.default_rng(0)
    se = {"a": rng.random(20), "b": rng.random(20)}
    scaf = np.repeat(np.arange(5), 4)
    out = C.bootstrap_scaffold_rmse(se, scaf, seed=1, n_resamples=20)
    assert out["n_resamples"] == 20
    assert out["gain_b_minus_a"]["point"] == pytest.approx(
        out["point_rmse"]["a"] - out["point_rmse"]["b"])


@pytest.mark.skipif(not DATA_OK, reason="inherited D0 assets absent")
def test_candidate_registry_frozen():
    reg = C.candidate_table("D0")
    body = {k: v for k, v in reg.items() if k != "registry_sha256"}
    assert C.sha256_json(body) == reg["registry_sha256"]
    arr = C.candidate_arrays("D0")
    assert arr["type_id"].size == reg["n_candidate_types"]
    assert np.all(arr["df"] >= 20)
    assert np.all(arr["sdf"] >= 10)
    assert np.all((arr["k"] >= 3) & (arr["k"] <= 5))


@pytest.mark.skipif(not DATA_OK, reason="inherited D0 assets absent")
def test_fold_partition_and_scaffold_isolation():
    folds = C.folds("D0")
    rows = [set(map(int, r)) for r in folds["fold_rows"]]
    assert sum(len(r) for r in rows) == 2856
    assert not (rows[0] & rows[1] or rows[0] & rows[2] or rows[1] & rows[2])
    scaf = C.scaffold_by_row("D0")
    scaf_sets = [set(scaf[r] for r in rr) for rr in rows]
    assert not (scaf_sets[0] & scaf_sets[1])
    assert not (scaf_sets[0] & scaf_sets[2])
    assert not (scaf_sets[1] & scaf_sets[2])


@pytest.mark.skipif(not DATA_OK, reason="inherited D0 assets absent")
def test_type_roles_exact():
    d = C.load_dict("D0")
    roles_of_type = C.type_roles("D0")
    arr = C.candidate_arrays("D0")
    for t in arr["type_id"][:200].tolist():
        slots = np.asarray(d["slot_role"][int(t)][:int(d["k"][t])], np.int64)
        slots = slots[slots >= 0]
        assert np.array_equal(np.sort(np.unique(slots)), np.sort(roles_of_type[int(t)]))


@pytest.mark.skipif(not DATA_OK, reason="inherited D0 assets absent")
def test_q_cache_and_mask_reconstruction():
    split = "D0"
    q = C.q_all(split)
    u = C.u_log(split)
    basis = C.basis(split)
    sample = np.arange(0, q.shape[0], 997, dtype=np.int64)
    assert np.max(np.abs(q[sample] - np.asarray(u[sample] @ basis))) < 1e-6
    arr = C.candidate_arrays(split)
    t = int(arr["type_id"][0])
    roles = C.type_roles(split)[t]
    pack = _dev_pack(split, q)
    masked, cov = _mask_q(pack, basis, roles)
    u0 = pack["u"].tolil()
    u0[:, np.asarray(roles, np.int64)] = 0.0
    recon = np.asarray(u0.tocsr() @ basis, np.float32)
    assert np.max(np.abs(masked - recon)) < 1e-5
    assert cov["roles_removed"] == len(roles)
    assert cov["changed_molecules"] > 0


@pytest.mark.skipif(not DATA_OK, reason="inherited D0 assets absent")
def test_roles_dense_matches_sparse():
    split = "D0"
    u = C.u_log(split).tocsc()
    basis = C.basis(split)
    role_atoms = [u.indices[u.indptr[r]:u.indptr[r + 1]].astype(np.int64)
                  for r in range(u.shape[1])]
    role_vals = [u.data[u.indptr[r]:u.indptr[r + 1]].astype(np.float32)
                 for r in range(u.shape[1])]
    arr = C.candidate_arrays(split)
    t = int(arr["type_id"][0])
    roles = C.type_roles(split)[t]
    graphs = np.sort(C.type_graphs(split, t))
    ptr = C.graph_atom_ptr(split)
    atom_ids = np.concatenate([np.arange(int(ptr[g]), int(ptr[g + 1]), dtype=np.int64)
                               for g in graphs])
    dense = _roles_dense(atom_ids, roles, role_atoms, role_vals, u.shape[1])
    ref = np.asarray(u[atom_ids][:, roles].toarray(), np.float32)
    assert np.array_equal(dense, ref)


@pytest.mark.skipif(not DATA_OK, reason="inherited D0 assets absent")
def test_matching_aggregates_and_tolerance():
    arr = C.candidate_arrays("D0")
    ids = arr["type_id"]
    # support-only pseudo-selection: the 32 largest scaffold DF (not a result)
    order = np.argsort(-arr["sdf"], kind="stable")[:32]
    disc = [int(ids[i]) for i in order]
    ref = tg_match.aggregates("D0", disc)
    assert ref["total_roles"] > 0
    assert ref["total_occurrences"] > 0
    assert 0.0 < ref["root_union_coverage"] <= 1.0
    assert 0.0 < ref["molecule_union_coverage"] <= 1.0
    result = tg_match.find_matches("D0", disc, max_attempts=10)
    assert len(result["sets"]) == 3
    for s in result["sets"]:
        assert len(s["type_ids"]) == 32
        assert s["max_required_relative_difference"] <= C.MATCH_TOL
