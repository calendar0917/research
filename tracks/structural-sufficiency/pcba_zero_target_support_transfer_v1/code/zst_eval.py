"""Evaluation helpers (thin, fixed wrappers over the predecessor evaluator).

The AP definition, NaN policy and OGB cross-check are the predecessor's
``pit_eval`` functions, unchanged.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

import zst_common as C

predict = C.PE.predict
masked_bce = C.PE.masked_bce
per_task_ap = C.PE.per_task_ap
macro_ap = C.PE.macro_ap
ogb_crosscheck = C.PE.ogb_crosscheck


def scorable_tasks(records: Mapping[str, Any], min_pos: int = C.EVAL_MIN_POS,
                   min_neg: int = C.EVAL_MIN_NEG) -> list[int]:
    out = []
    for t, rec in records.items():
        if rec.get("ap") is None:
            continue
        if int(rec["n_positive"]) >= min_pos and int(rec["n_negative"]) >= min_neg:
            out.append(int(t))
    return sorted(out)


def macro_over(records: Mapping[str, Any], tasks: Sequence[int]) -> float:
    vals = [float(records[str(t)]["ap"]) for t in tasks
            if str(t) in records and records[str(t)].get("ap") is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _bce(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    t = y.astype(np.float64)
    return np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z)))


def paired_bce(logits_a: np.ndarray, logits_b: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Cell-level paired BCE difference a-b on observed cells, split by class."""
    mask = np.isfinite(y)
    ya = y[mask]
    d = _bce(logits_a[mask], ya) - _bce(logits_b[mask], ya)
    out: dict[str, Any] = {"negative_difference_means_a_better": True, "n_cells_total": int(mask.sum())}
    for name, sel in (("positive", ya == 1), ("negative", ya == 0)):
        dd = d[sel]
        out[name] = {
            "n_cells": int(dd.size),
            "mean_bce_diff": float(dd.mean()) if dd.size else float("nan"),
            "median_bce_diff": float(np.median(dd)) if dd.size else float("nan"),
            "fraction_a_better": float((dd < 0).mean()) if dd.size else float("nan"),
        }
    return out


def per_task_diff(records_a: Mapping[str, Any], records_b: Mapping[str, Any],
                  tasks: Sequence[int]) -> dict[str, Any]:
    diffs = []
    for t in tasks:
        a, b = records_a.get(str(t)), records_b.get(str(t))
        if a is None or b is None or a.get("ap") is None or b.get("ap") is None:
            continue
        diffs.append({"task": int(t), "ap_a": float(a["ap"]), "ap_b": float(b["ap"]),
                      "delta": float(a["ap"] - b["ap"]),
                      "n_positive": int(a["n_positive"]), "n_negative": int(a["n_negative"])})
    vals = np.asarray([d["delta"] for d in diffs], dtype=np.float64)
    return {
        "per_task": diffs,
        "n_tasks": int(vals.size),
        "macro_delta": float(vals.mean()) if vals.size else float("nan"),
        "median_delta": float(np.median(vals)) if vals.size else float("nan"),
        "n_improved": int((vals > 0).sum()),
        "n_degraded": int((vals < 0).sum()),
        "n_tied": int((vals == 0).sum()),
        "leave_one_task_out_macro": ([float((vals.sum() - v) / (vals.size - 1)) for v in vals]
                                     if vals.size > 1 else []),
        "leave_one_task_out_min": float((vals.sum() - vals.max()) / (vals.size - 1)) if vals.size > 1 else float("nan"),
        "leave_one_task_out_max": float((vals.sum() - vals.min()) / (vals.size - 1)) if vals.size > 1 else float("nan"),
    }
