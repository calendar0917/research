"""Synthetic positive / negative controls for the fixed estimators.

These tables are never written into the real panel table or real metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import srcs_estimators as E


def _methods(yA, yB, yX, q_idx, cfg):
    coord = E.coord_predict(yA, yB, yX, q_idx, cfg)
    off_a = E.offset_a(yA, yX, q_idx)
    off_b = E.offset_b(yA, yB, yX, q_idx)
    abs_a = E.abs_predict(yA, yX, q_idx, cfg, off_a)
    abs_b = E.abs_predict(yB, yX, q_idx, cfg, off_b)
    q_ids = np.asarray([0, 0, 0, 0, 0], dtype=np.int64)
    local = E.local_q_predict(yA, yX, q_ids, q_idx, off_a)
    return {
        "coord": coord,
        "offset_a": off_a,
        "offset_b": off_b,
        "abs_a": abs_a,
        "abs_b": abs_b,
        "local_q": local["pred"],
    }


def run_controls(cfg: dict[str, Any]) -> dict[str, Any]:
    q_idx = [2, 3, 4]
    sc = cfg["synthetic_controls"]

    # positive: exact affine coordinate
    pos = sc["positive"]
    yA = np.asarray(pos["y_A"], dtype=np.float64)
    dB = np.asarray(pos["d_B"], dtype=np.float64)
    dX = float(pos["alpha"]) + float(pos["beta"]) * dB
    yB = yA + dB
    yX = yA + dX
    pm = _methods(yA, yB, yX, q_idx, cfg)
    pos_true = yX[q_idx]
    pos_pred = pm["coord"]["stable"]
    pos_err = pos_pred - pos_true
    pos_raw_err = pm["coord"]["raw"] - pos_true

    # negative: independent environment responses
    neg = sc["negative"]
    yA2 = np.asarray(neg["y_A"], dtype=np.float64)
    dB2 = np.asarray(neg["d_B"], dtype=np.float64)
    dX2 = np.asarray(neg["d_X"], dtype=np.float64)
    yB2 = yA2 + dB2
    yX2 = yA2 + dX2
    nm = _methods(yA2, yB2, yX2, q_idx, cfg)
    neg_true = yX2[q_idx]
    names = ["coord_stable", "offset_a", "offset_b", "abs_a", "abs_b", "local_q"]
    preds = {
        "coord_stable": nm["coord"]["stable"],
        "offset_a": nm["offset_a"],
        "offset_b": nm["offset_b"],
        "abs_a": nm["abs_a"]["stable"],
        "abs_b": nm["abs_b"]["stable"],
        "local_q": nm["local_q"],
    }
    mae = {name: float(np.mean(np.abs(preds[name] - neg_true))) for name in names}
    best_simple = min(mae["offset_a"], mae["offset_b"], mae["abs_a"], mae["abs_b"], mae["local_q"])

    return {
        "positive": {
            "y_A": yA.tolist(),
            "d_B": dB.tolist(),
            "d_X": dX.tolist(),
            "y_B": yB.tolist(),
            "y_X": yX.tolist(),
            "coord_alpha_hat": pm["coord"]["alpha"],
            "coord_beta_hat": pm["coord"]["beta"],
            "coord_enabled": pm["coord"]["enabled"].tolist(),
            "coord_raw_pred": pm["coord"]["raw"].tolist(),
            "coord_stable_pred": pm["coord"]["stable"].tolist(),
            "true_query": pos_true.tolist(),
            "max_abs_raw_error": float(np.max(np.abs(pos_raw_err))),
            "max_abs_stable_error": float(np.max(np.abs(pos_err))),
            "passes_exact_prediction": bool(np.max(np.abs(pos_err)) < 1e-10),
            "all_enabled": bool(np.all(pm["coord"]["enabled"])),
        },
        "negative": {
            "y_A": yA2.tolist(),
            "d_B": dB2.tolist(),
            "d_X": dX2.tolist(),
            "y_B": yB2.tolist(),
            "y_X": yX2.tolist(),
            "coord_alpha_hat": nm["coord"]["alpha"],
            "coord_beta_hat": nm["coord"]["beta"],
            "coord_enabled": nm["coord"]["enabled"].tolist(),
            "coord_stable_pred": nm["coord"]["stable"].tolist(),
            "true_query": neg_true.tolist(),
            "mae": mae,
            "best_simple_mae": float(best_simple),
            "coord_beats_best_simple": bool(mae["coord_stable"] < best_simple),
            "all_enabled": bool(np.all(nm["coord"]["enabled"])),
        },
    }
