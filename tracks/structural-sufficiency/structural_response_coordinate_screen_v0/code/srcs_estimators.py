"""Fixed estimators for the response-coordinate screen.

The same functions are used for real panels and for the synthetic positive /
negative controls.  They never see a query target label.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _finite(x: float) -> bool:
    return bool(math.isfinite(float(x)))


def offset_a(yA: np.ndarray, yX: np.ndarray, q_idx: list[int]) -> np.ndarray:
    d = float(np.mean([yX[0] - yA[0], yX[1] - yA[1]]))
    return np.asarray([yA[q] + d for q in q_idx], dtype=np.float64)


def offset_b(yA: np.ndarray, yB: np.ndarray, yX: np.ndarray, q_idx: list[int]) -> np.ndarray:
    d = float(np.mean([yX[0] - yB[0], yX[1] - yB[1]]))
    return np.asarray([yB[q] + d for q in q_idx], dtype=np.float64)


def coord_predict(
    yA: np.ndarray,
    yB: np.ndarray,
    yX: np.ndarray,
    q_idx: list[int],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    est = cfg["estimators"]
    denom_min = float(est["denominator_min_ev"])
    beta_max = float(est["absolute_beta_max"])
    span_mult = float(est["query_span_multiplier"])

    dB = np.asarray(yB, dtype=np.float64) - np.asarray(yA, dtype=np.float64)
    dX = np.asarray(yX, dtype=np.float64) - np.asarray(yA, dtype=np.float64)
    s = float(dB[1] - dB[0])
    if s == 0.0:
        beta = float("nan")
        alpha = float("nan")
    else:
        beta = float((dX[1] - dX[0]) / s)
        alpha = float(dX[0] - beta * dB[0])

    denom_ok = _finite(s) and abs(s) >= denom_min
    beta_ok = _finite(beta) and abs(beta) <= beta_max
    fallback = offset_a(yA, yX, q_idx)

    raw = np.full(len(q_idx), np.nan, dtype=np.float64)
    stable = fallback.copy()
    enabled = np.zeros(len(q_idx), dtype=bool)
    denom_fail = np.zeros(len(q_idx), dtype=bool)
    beta_fail = np.zeros(len(q_idx), dtype=bool)
    range_fail = np.zeros(len(q_idx), dtype=bool)
    range_ok = np.zeros(len(q_idx), dtype=bool)
    for j, q in enumerate(q_idx):
        raw_val = float(yA[q]) + alpha + beta * float(dB[q]) if _finite(alpha) and _finite(beta) else float("nan")
        r_ok = (
            _finite(dB[q])
            and _finite(dB[0])
            and _finite(s)
            and abs(float(dB[q]) - float(dB[0])) <= span_mult * abs(s)
        )
        ok = bool(denom_ok and beta_ok and r_ok)
        raw[j] = raw_val
        enabled[j] = ok
        denom_fail[j] = not bool(denom_ok)
        beta_fail[j] = not bool(beta_ok)
        range_fail[j] = not bool(r_ok)
        range_ok[j] = bool(r_ok)
        if ok:
            stable[j] = raw_val
        else:
            stable[j] = fallback[j]

    return {
        "raw": raw,
        "stable": stable,
        "fallback": fallback,
        "enabled": enabled,
        "denom_fail": denom_fail,
        "beta_fail": beta_fail,
        "range_fail": range_fail,
        "range_ok": range_ok,
        "denom": s,
        "beta": beta,
        "alpha": alpha,
        "dB": dB,
        "dX": dX,
    }


def abs_predict(
    y_ref: np.ndarray,
    yX: np.ndarray,
    q_idx: list[int],
    cfg: dict[str, Any],
    fallback: np.ndarray,
) -> dict[str, Any]:
    est = cfg["estimators"]
    denom_min = float(est["denominator_min_ev"])
    beta_max = float(est["absolute_beta_max"])
    span_mult = float(est["query_span_multiplier"])

    ref = np.asarray(y_ref, dtype=np.float64)
    target = np.asarray(yX, dtype=np.float64)
    denom = float(ref[1] - ref[0])
    if denom == 0.0:
        b = float("nan")
        a = float("nan")
    else:
        b = float((target[1] - target[0]) / denom)
        a = float(target[0] - b * ref[0])

    denom_ok = _finite(denom) and abs(denom) >= denom_min
    beta_ok = _finite(b) and abs(b) <= beta_max

    raw = np.full(len(q_idx), np.nan, dtype=np.float64)
    stable = np.asarray(fallback, dtype=np.float64).copy()
    enabled = np.zeros(len(q_idx), dtype=bool)
    range_fail = np.zeros(len(q_idx), dtype=bool)
    for j, q in enumerate(q_idx):
        raw_val = float(a + b * ref[q]) if _finite(a) and _finite(b) else float("nan")
        r_ok = (
            _finite(ref[q])
            and _finite(ref[0])
            and _finite(denom)
            and abs(float(ref[q]) - float(ref[0])) <= span_mult * abs(denom)
        )
        ok = bool(denom_ok and beta_ok and r_ok)
        raw[j] = raw_val
        enabled[j] = ok
        range_fail[j] = not bool(r_ok)
        if ok:
            stable[j] = raw_val
        else:
            stable[j] = fallback[j]

    return {
        "raw": raw,
        "stable": stable,
        "enabled": enabled,
        "denom": denom,
        "slope": b,
        "intercept": a,
        "range_fail": range_fail,
    }


def local_q_predict(
    yA: np.ndarray,
    yX: np.ndarray,
    q_ids: np.ndarray,
    q_idx: list[int],
    fallback: np.ndarray,
) -> dict[str, Any]:
    yA = np.asarray(yA, dtype=np.float64)
    yX = np.asarray(yX, dtype=np.float64)
    q_ids = np.asarray(q_ids, dtype=np.int64)
    dX_support = np.asarray([yX[0] - yA[0], yX[1] - yA[1]], dtype=np.float64)
    pred = np.asarray(fallback, dtype=np.float64).copy()
    matched = np.zeros(len(q_idx), dtype=bool)
    match_counts = np.zeros(len(q_idx), dtype=np.int64)
    for j, q in enumerate(q_idx):
        match = [i for i in (0, 1) if int(q_ids[i]) == int(q_ids[q])]
        match_counts[j] = len(match)
        if match:
            pred[j] = float(yA[q]) + float(np.mean(dX_support[match]))
            matched[j] = True
    return {
        "pred": pred,
        "matched": matched,
        "match_counts": match_counts,
    }
