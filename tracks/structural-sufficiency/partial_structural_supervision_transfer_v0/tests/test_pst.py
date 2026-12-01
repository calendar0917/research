"""CPU-only checks for the partial-structural-supervision round.

Every test is artefact-gated: it skips when the corresponding cache/analysis file
has not been produced yet.  No test trains a model, reads a label for selection,
or touches Official Test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import pst_common as C  # noqa: E402  (inserts the historical code paths)
import pst_partial as PP  # noqa: E402


def _need(path: Path):
    if not path.exists():
        pytest.skip(f"missing artefact {path.name}")
    return path


# ---------------------------------------------------------------------------
# part A
# ---------------------------------------------------------------------------


def test_part_a_variants_only_touch_h_rows():
    import torch
    import pst_pcba_readonly as A

    H = np.asarray(sorted(C.H_ADDRESSES), dtype=np.int64)
    E = torch.arange(716 * 4, dtype=torch.float32).reshape(716, 4)
    pi = np.arange(716, dtype=np.int64)
    pi[H] = H[::-1]
    v = A.variants_of(E, H, pi)
    assert torch.equal(v["NATIVE"], E)
    assert torch.equal(v["H_ZERO"][H], torch.zeros((8, 4)))
    non_h = np.setdiff1d(np.arange(716), H)
    for name in ("H_ZERO", "H_PERM"):
        assert torch.equal(v[name][non_h], E[non_h])
    assert torch.equal(v["H_PERM"][H], E[torch.as_tensor(pi[H])])


def test_part_a_h_pairs_are_count_equivalent():
    path = C.ANALYSIS / "pcba_readonly.json"
    if not path.exists():
        pytest.skip("part A has not been executed")
    d = json.loads(path.read_text())
    eq = d["h_equivalence"]
    assert eq["all_pairs_identical"] is True
    assert eq["n_classes"] == 4
    assert all(len(c) == 2 for c in eq["equivalence_classes"])
    for name in ("SOURCE", "TARGET", "REAL"):
        rec = d["checkpoints"][name]
        if rec.get("status") != "OK":
            continue
        assert set(rec["macro_ap"]) == {"NATIVE", "H_ZERO", "H_PERM"}
        assert rec["n_molecules"] == 9163


# ---------------------------------------------------------------------------
# part B definitions
# ---------------------------------------------------------------------------


def test_partial_definition_matches_degree():
    _need(C.ANALYSIS / "partial_definitions.json")
    d = json.loads((C.ANALYSIS / "partial_definitions.json").read_text())
    for rec in d["target_keys"]:
        if rec["degree"] < 2:
            assert rec["n_partial_envs"] == 0
            continue
        # one partial environment per distinct branch value
        assert 1 <= rec["n_partial_envs"] <= rec["degree"]
        for p in rec["partial_envs"]:
            assert p["n_branches"] == rec["degree"] - 1
    assert d["verification"]["renumbering_all_identical"] is True
    assert d["verification"]["u_complete_h_support_zero"] is True


def test_partial_containment_is_real():
    """Every molecule that contains a partial key must contain its root k1."""
    if not (C.CACHE / "partial_envs.npz").exists():
        pytest.skip("partial environments have not been built")
    part = dict(np.load(C.CACHE / "partial_envs.npz"))
    keys = dict(np.load(C.ZCT / "cache" / "keys.npz"))
    off1 = np.asarray(keys["mol_k1_off"], dtype=np.int64)
    mol1 = np.asarray(keys["mol_k1"], dtype=np.int64)
    mol_ptr = np.asarray(part["mol_ptr"], dtype=np.int64)
    mol_pid = np.asarray(part["mol_pid"], dtype=np.int64)
    root_k1 = np.asarray(part["partial_root_k1"], dtype=np.int64)
    rng = np.random.default_rng(0)
    rows = rng.choice(len(mol_ptr) - 1, size=300, replace=False)
    for m in rows.tolist():
        present = set(mol1[off1[m]:off1[m + 1]].tolist())
        for pid in mol_pid[mol_ptr[m]:mol_ptr[m + 1]].tolist():
            assert int(root_k1[pid]) in present, "partial key without its real root"


def test_target_keys_have_zero_complete_support_in_u():
    if not (C.CACHE / "partial_envs.npz").exists():
        pytest.skip("partial environments have not been built")
    import zct_support as ZS

    part = dict(np.load(C.CACHE / "partial_envs.npz"))
    keys = dict(np.load(C.ZCT / "cache" / "keys.npz"))
    sup, _ = ZS.load_support()
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    h = set(int(x) for x in part["target_keys"].tolist())
    for m in np.asarray(sup["fit_minus"], dtype=np.int64).tolist():
        assert not (set(mol_k2[off2[m]:off2[m + 1]].tolist()) & h)


# ---------------------------------------------------------------------------
# part B selection and schedule
# ---------------------------------------------------------------------------


def test_donor_selection_properties():
    _need(C.CACHE / "donor_selection.npz")
    d = dict(np.load(C.CACHE / "donor_selection.npz"))
    assert d["d_part"].size == d["d_control"].size == 451
    assert np.intersect1d(d["d_part"], d["d_control"]).size == 0
    b0 = np.asarray(d["b0"], dtype=np.int64)
    assert b0.size == 6647
    assert np.array_equal(np.sort(np.concatenate([b0, d["d_part"]])), np.sort(d["f_part"]))
    assert np.array_equal(np.sort(np.concatenate([b0, d["d_control"]])), np.sort(d["f_control"]))
    assert np.intersect1d(b0, np.concatenate([d["d_part"], d["d_control"]])).size == 0
    # pools are disjoint and ordered by descending score with row-id tie-break
    score = np.asarray(d["score"], dtype=np.float64)
    pool = np.asarray(d["part_pool"], dtype=np.int64)
    keys = np.lexsort((pool, -score[pool]))
    assert np.array_equal(pool[keys], pool), "PART pool is not score-descending in row order"
    # selected PART donors are the first 451 pool entries
    assert np.array_equal(np.asarray(d["d_part"], dtype=np.int64), pool[:451])


def test_fit_batches_schedule_is_donor_agnostic():
    import zct_support as ZS

    if not (C.CACHE / "donor_selection.npz").exists():
        pytest.skip("donor selection missing")
    d = dict(np.load(C.CACHE / "donor_selection.npz"))
    b0 = np.asarray(d["b0"], dtype=np.int64)
    s1 = ZS.fit_batches(b0, np.asarray(d["d_part"], dtype=np.int64), 1, 0)
    s2 = ZS.fit_batches(b0, np.asarray(d["d_control"], dtype=np.int64), 1, 0)
    assert len(s1) == len(s2) == 56
    assert [len(b) for b, _ in s1] == [len(b) for b, _ in s2]
    assert [len(x) for _, x in s1] == [len(x) for _, x in s2]
    assert sum(len(b) + len(x) for b, x in s1) == 7098
    assert sum(len(x) for _, x in s1) == 451
    # identical B0 order and positions in both arms
    for (b1, _), (b2, _) in zip(s1, s2):
        assert np.array_equal(b1, b2)


def test_support_gates_recorded():
    path = C.ANALYSIS / "support_audit.json"
    if not path.exists():
        pytest.skip("support audit missing")
    d = json.loads(path.read_text())
    for name, g in d["gates"].items():
        assert "pass" in g, f"gate {name} has no verdict"
    assert d["verdict"] in {"PASS", "COMPONENT_SUPPORT_INTERVENTION_INSUFFICIENT"}
    if d["verdict"] == "PASS":
        assert all(g["pass"] for g in d["gates"].values())
