"""CPU-only tests for the crossed structural supervision round.

Artefact-gated tests skip when the corresponding file has not been produced
yet.  No test trains a model, reads a property label for selection, or touches
Official Test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import cst_common as C  # noqa: E402
import cst_build as B  # noqa: E402
import cst_evaluate as E  # noqa: E402


def _need(path: Path):
    if not path.exists():
        pytest.skip(f"missing artefact {path.name}")
    return path


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def test_jaccard_sparse_matches_bruteforce():
    rng = np.random.default_rng(0)
    a_sets = [set(rng.choice(30, size=rng.integers(0, 8), replace=False).tolist()) for _ in range(7)]
    b_sets = [set(rng.choice(30, size=rng.integers(0, 8), replace=False).tolist()) for _ in range(5)]
    a = B._csr([sorted(s) for s in a_sets], 30)
    b = B._csr([sorted(s) for s in b_sets], 30)
    mx, t5, jac = B._jaccard_stats(a, b)
    for i, sa in enumerate(a_sets):
        vals = []
        for sb in b_sets:
            u = sa | sb
            vals.append(len(sa & sb) / len(u) if u else 0.0)
        vals = np.asarray(vals)
        assert np.allclose(jac[i], vals)
        assert np.isclose(mx[i], vals.max())
        assert np.isclose(t5[i], np.sort(vals)[-min(5, vals.size):].mean())


def test_spearman_ties():
    a = np.asarray([1.0, 2.0, 2.0, 3.0])
    b = np.asarray([1.0, 2.0, 3.0, 4.0])
    r = C.spearman(a, b)
    assert -1.0 <= r <= 1.0
    assert np.isclose(C.spearman(b, b), 1.0)


def test_remove_top5():
    d = np.arange(10, dtype=np.float64) - 5.0
    d[7] = 100.0
    mean_wo, removed, values = E._remove_top5(d)
    assert removed[0] == 7
    assert len(removed) == 5
    assert np.isclose(mean_wo, d[np.setdiff1d(np.arange(10), removed)].mean())


def test_bootstrap_cross_independent_resampling():
    rng = np.random.default_rng(0)
    da = rng.normal(-0.01, 0.05, size=200)
    db = rng.normal(-0.01, 0.05, size=180)
    out = E._bootstrap_cross(da, db, seed=1)
    out2 = E._bootstrap_cross(da, db, seed=1)
    assert out == out2
    assert out["ci_low"] <= out["cross"] <= out["ci_high"]
    assert out["n_bootstrap"] == C.BOOTSTRAP


def _primary(da, db, cross, ci_contains_zero, da5, db5, fa, fb, bg):
    return {
        "best_M": {"d_a": da, "d_b": db, "cross": cross,
                   "cross_bootstrap": {"contains_zero": ci_contains_zero},
                   "d_a_after_removing_5_largest_abs_pairs": da5,
                   "d_b_after_removing_5_largest_abs_pairs": db5,
                   "d_background": bg},
        "final": {"d_a": fa, "d_b": fb},
    }


def _valid(bidirectional=True, sufficient=True):
    return {"best_M": {"bidirectional_support": bidirectional,
                       "valid_support_sufficient": sufficient}}


def test_decision_rule_all_branches():
    ex = {"intervention_gates_pass": True, "all_execution_checks_pass": True}
    promising = E.decide(_primary(-0.01, -0.01, -0.01, False, -0.008, -0.008, -0.008, -0.008, 0.0),
                         _valid(), ex)
    assert promising["label"] == "CROSSED_TRANSFER_PROMISING"
    one_sided = E.decide(_primary(-0.01, 0.001, -0.0045, False, -0.008, 0.001, -0.008, 0.001, 0.0),
                         _valid(), ex)
    assert one_sided["label"] == "ONE_SIDED_TRANSFER"
    generic = E.decide(_primary(-0.01, 0.01, 0.0, True, -0.01, 0.01, -0.01, 0.01, -0.01),
                       _valid(), ex)
    assert generic["label"] == "GENERIC_DONOR_ADVANTAGE"
    no_clear = E.decide(_primary(0.001, 0.002, 0.0015, True, 0.001, 0.002, 0.001, 0.002, 0.0),
                        _valid(), ex)
    assert no_clear["label"] == "NO_CLEAR_CROSSED_TRANSFER"
    weak = E.decide(_primary(-0.003, -0.002, -0.0025, True, -0.003, -0.002, -0.003, -0.002, 0.0),
                    _valid(), ex)
    assert weak["label"] == "INCONCLUSIVE"
    failed = E.decide(_primary(-0.01, -0.01, -0.01, False, -0.008, -0.008, -0.008, -0.008, 0.0),
                      _valid(), {"intervention_gates_pass": True,
                                 "all_execution_checks_pass": False})
    assert failed["label"] == "INCONCLUSIVE"
    ann = E.decide(_primary(0.001, 0.002, 0.0015, True, 0.001, 0.002, 0.001, 0.002, 0.02),
                   _valid(bidirectional=False, sufficient=False), ex)
    assert "BACKGROUND_IMBALANCE" in ann["annotations"]
    assert "VALID_GENERALIZATION_UNSUPPORTED" in ann["annotations"]
    assert "VALID_SUPPORT_INSUFFICIENT" in ann["annotations"]


def test_fit_batches_paired_slots():
    import zct_support as ZS

    rng = np.random.default_rng(0)
    base = np.arange(100, dtype=np.int64)
    da = np.arange(1000, 1451, dtype=np.int64)
    db = np.arange(2000, 2451, dtype=np.int64)
    ba = ZS.fit_batches(base, da, 3, 0)
    bb = ZS.fit_batches(base, db, 3, 0)
    _rng = np.random.default_rng([0, 3, 7])
    _rng.permutation(len(base))
    perm = _rng.permutation(len(da))
    assert len(ba) == len(bb)
    off = 0
    for (xa, xb) in zip(ba, bb):
        assert np.array_equal(xa[0], xb[0])
        n = len(xa[1])
        assert np.array_equal(xa[1], da[perm][off:off + n])
        assert np.array_equal(xb[1], db[perm][off:off + n])
        off += n


# ---------------------------------------------------------------------------
# artefact-gated checks
# ---------------------------------------------------------------------------


def test_asset_hashes():
    assert C.sha256_file(C.KEYS_NPZ) == C.EXPECTED["keys_npz_sha256"]
    assert C.sha256_file(C.SUPPORT_SETS_NPZ) == C.EXPECTED["support_sets_sha256"]
    if C.V0_PARTIAL_ENVS.exists():
        assert C.sha256_file(C.V0_PARTIAL_ENVS) == C.EXPECTED["partial_envs_sha256"]


def test_selected_pairs_and_sets():
    defs_path = C.ANALYSIS / "crossed_definitions.json"
    _need(defs_path)
    defs = json.loads(defs_path.read_text())
    assert len(defs["h_a"]) == len(defs["h_b"]) == 40
    assert len(set(defs["h_a"]) & set(defs["h_b"])) == 0
    assert sorted(defs["root_multiset_A"]) == sorted(defs["root_multiset_B"])
    per_root: dict[int, int] = {}
    for rec in defs["pairs"]:
        assert rec["ratio"] <= 2.0 + 1e-12
        assert not (set(rec["P_h_A"]) & set(rec["P_h_B"]))
        per_root[rec["root_k1"]] = per_root.get(rec["root_k1"], 0) + 1
    assert max(per_root.values()) <= 4

    d = dict(np.load(_need(C.ANALYSIS / "crossed_sets.npz")))
    assert d["f_a"].size == d["f_b"].size >= 6000
    assert np.array_equal(np.sort(np.concatenate([d["b0"], d["d_a"]])), np.sort(d["f_a"]))
    assert np.array_equal(np.sort(np.concatenate([d["b0"], d["d_b"]])), np.sort(d["f_b"]))
    assert np.intersect1d(d["d_a"], d["d_b"]).size == 0
    assert np.intersect1d(d["b0"], np.concatenate([d["d_a"], d["d_b"]])).size == 0
    forbidden = np.concatenate([d["q_a"], d["q_b"], d["q_background"], d["monitor"]])
    assert np.intersect1d(np.concatenate([d["f_a"], d["f_b"]]), forbidden).size == 0
    assert np.intersect1d(d["q_a"], d["q_b"]).size == 0

    keys = C.load_keys()
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    hu = set(d["h_a"].tolist()) | set(d["h_b"].tolist())
    for name in ("b0", "f_a", "f_b"):
        assert not any(set(mol2[off2[m]:off2[m + 1]].tolist()) & hu for m in d[name].tolist())


def test_support_and_matching_audits():
    sup_path = C.ANALYSIS / "support_audit.json"
    mat_path = C.ANALYSIS / "matching_audit.json"
    if not sup_path.exists() or not mat_path.exists():
        pytest.skip("audits not produced yet")
    sup = json.loads(sup_path.read_text())
    mat = json.loads(mat_path.read_text())
    g = sup["gates"]["intervention_strength"]
    assert g["median_R_A"] >= 1.20 and g["median_R_B"] >= 1.20
    assert g["fraction_R_A_gt1"] >= 0.70 and g["fraction_R_B_gt1"] >= 0.70
    assert len(sup["per_key_A"]) >= 25 and len(sup["per_key_B"]) >= 25
    assert mat["gates"]["donor_smd"]["median_abs"] <= 0.10
    assert mat["gates"]["donor_smd"]["max_abs"] <= 0.35
    assert mat["gates"]["k2_type_balance"]["rel_diff_F"] <= 0.03
    assert mat["gates"]["k2_type_balance"]["rel_diff_D"] <= 0.15
    for q, block in mat["query_coverage"].items():
        for metric, rec in block.items():
            assert rec["abs_mean_diff"] <= 0.02
            assert "per_molecule_abs_diff_median" in rec
            assert "per_molecule_abs_diff_p90" in rec


def test_preflight_and_runs_consistent():
    pre_path = C.ANALYSIS / "preflight.json"
    if not pre_path.exists():
        pytest.skip("preflight not produced yet")
    pre = json.loads(pre_path.read_text())
    assert pre["checks"]["initial_state_reproducible_and_historical"]["pass"]
    for arm in C.ARMS:
        run = C.RUNS / f"{arm}_s0" / "train.json"
        if not run.exists():
            continue
        rec = json.loads(run.read_text())
        assert rec["init_state_sha256"] == C.EXPECTED["seed0_initial_state_sha256"]
        assert rec["updates"] == 34800 and rec["epochs"] == 600
        assert rec["batch_signature_first"]["n_batches"] == 58
        assert rec["batch_signature_first"]["donor_slots"] == 451
        assert rec["batch_signature_first"]["b0_slots"] == 6930
