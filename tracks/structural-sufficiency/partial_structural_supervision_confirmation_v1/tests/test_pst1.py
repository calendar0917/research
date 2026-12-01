"""CPU-only checks for the seed-1 confirmation round.

No test trains a model, reads a label for selection, or touches Official Test.
Asset-dependent tests skip when the reused v0 cache is not present locally.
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

import pst1_common as C  # noqa: E402  (inserts the frozen v0/historical paths)
import pst1_checks as PCHK  # noqa: E402
import pst1_cross_seed as XS  # noqa: E402
import pst1_evaluate as EV  # noqa: E402


def _need_donors():
    if not C.DONOR_SELECTION.exists():
        pytest.skip("v0 donor selection missing")
    return dict(np.load(C.DONOR_SELECTION))


def test_donor_selection_reused_and_composed_correctly():
    d = _need_donors()
    b0 = np.asarray(d["b0"], dtype=np.int64)
    dp = np.asarray(d["d_part"], dtype=np.int64)
    dc = np.asarray(d["d_control"], dtype=np.int64)
    assert b0.size == 6647 and dp.size == dc.size == 451
    assert np.array_equal(np.sort(np.concatenate([b0, dp])), np.sort(d["f_part"]))
    assert np.array_equal(np.sort(np.concatenate([b0, dc])), np.sort(d["f_control"]))
    assert np.intersect1d(dp, dc).size == 0
    assert np.intersect1d(b0, np.concatenate([dp, dc])).size == 0
    assert C.sha256_file(C.DONOR_SELECTION) == C.EXPECTED_DONOR_SELECTION_SHA256


def test_seed1_schedule_matches_arms_and_differs_from_seed0():
    import zct_support as ZS

    d = _need_donors()
    b0 = np.asarray(d["b0"], dtype=np.int64)
    dp = np.asarray(d["d_part"], dtype=np.int64)
    dc = np.asarray(d["d_control"], dtype=np.int64)
    for epoch in (1, 2, 3):
        p = PCHK.batch_signature(ZS.fit_batches(b0, dp, epoch, 1))
        c = PCHK.batch_signature(ZS.fit_batches(b0, dc, epoch, 1))
        assert p["size_sha256"] == c["size_sha256"]
        assert p["b0_rows_sha256"] == c["b0_rows_sha256"]
        assert p["donor_slots"] == c["donor_slots"] == 451
        assert p["b0_slots"] == c["b0_slots"] == 6647
        s0 = PCHK.batch_signature(ZS.fit_batches(b0, dp, epoch, 0))
        assert s0["b0_rows_sha256"] != p["b0_rows_sha256"]
        assert s0["size_sha256"] == p["size_sha256"]


def test_seed1_initial_state_differs_and_ssl_shared():
    if not Path(C.P3_SSL_S0).exists():
        pytest.skip("frozen SSL encoder missing")
    import torch
    import ad_common as AC
    import ad_data as D
    import zct_train as ZT

    norm = D.load_norm()
    h = {}
    for seed in (0, 1):
        model, info = ZT.build_model(norm, seed, torch.device("cpu"))
        h[seed] = AC.state_hash(model)
        assert info["sha256"] == C.EXPECTED_SSL_SHA256
        del model
    assert h[0] == C.EXPECTED_INIT_S0
    assert h[1] == C.EXPECTED_INIT_S1
    assert h[0] != h[1]


def test_confirmation_classification_rules():
    def cls(**kw):
        base = dict(delta_target=-0.006, delta_background=0.001, did=-0.007,
                    delta_target_top5_removed=-0.005, final_delta_target=-0.004,
                    final_did=-0.005, execution_ok=True)
        base.update(kw)
        return EV.classify_v1(**base)["label"]

    assert cls() == "PARTIAL_TRANSFER_REPLICATED"
    # minimum effect size not met in either direction
    assert cls(delta_target=-0.004) == "INCONCLUSIVE"
    assert cls(did=-0.004) == "INCONCLUSIVE"
    # background improves about as much -> generic
    assert cls(delta_target=-0.006, delta_background=-0.005, did=-0.001) == \
        "GENERIC_DATA_SELECTION_SIGNAL"
    # target reverses and final does not rescue it
    assert cls(delta_target=+0.002, did=+0.003, final_delta_target=+0.001,
               final_did=+0.001) == "PARTIAL_TRANSFER_NOT_REPLICATED"
    # reversed best-M but both final values negative -> mixed -> INCONCLUSIVE
    assert cls(delta_target=+0.002, did=+0.003, final_delta_target=-0.001,
               final_did=-0.001) == "INCONCLUSIVE"
    # final conflict blocks A
    assert cls(final_did=+0.001) == "INCONCLUSIVE"
    assert cls(delta_target=-0.006, delta_background=-0.005, did=-0.004) == \
        "GENERIC_DATA_SELECTION_SIGNAL"
    assert cls(execution_ok=False) == "INCONCLUSIVE"


def test_valid_annotation_only_for_replication_and_reverse_valid():
    assert EV.valid_annotation("PARTIAL_TRANSFER_REPLICATED", 0.002) == \
        ["VALID_GENERALIZATION_UNSUPPORTED"]
    assert EV.valid_annotation("PARTIAL_TRANSFER_REPLICATED", -0.002) == []
    assert EV.valid_annotation("INCONCLUSIVE", 0.002) == []


def test_paired_stats_identical_arrays():
    d = np.asarray([-0.1, 0.2, -0.3, 0.4, -0.5], dtype=np.float64)
    s = XS.paired_stats(d, d)
    assert s["n"] == 5
    assert abs(s["pearson"] - 1.0) < 1e-12
    assert abs(s["spearman"] - 1.0) < 1e-12
    assert s["n_both_improve"] == 3
    assert s["n_both_worse"] == 2
    assert s["n_only_seed0_improves"] == 0
    assert s["n_only_seed1_improves"] == 0


def test_preflight_record_if_present():
    p = C.ANALYSIS / "preflight.json"
    if not p.exists():
        pytest.skip("preflight has not been executed")
    d = json.loads(p.read_text())
    assert d["verdict"] == "PASS"
    assert d["failed"] == []
    assert d["checks"]["zero_complete_h_in_f_part"]["pass"] is True
    assert d["checks"]["zero_complete_h_in_f_control"]["pass"] is True
    assert d["checks"]["seed1_b0_order_differs_from_seed0"]["pass"] is True


def test_prediction_naming_is_seed_parameterised():
    assert EV.prediction_name("PART", 1, "best_M") == "PART_s1_best_M.npz"
    assert EV.prediction_name("CONTROL", 1, "final") == "CONTROL_s1_final.npz"
