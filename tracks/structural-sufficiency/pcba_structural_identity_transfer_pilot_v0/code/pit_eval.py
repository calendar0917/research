"""Evaluation helpers: per-task AP (sklearn) plus an OGB-evaluator cross-check."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

import pit_common as C


@torch.no_grad()
def predict(
    model,
    csr,
    rows: np.ndarray,
    scaler: Mapping[str, Any],
    device: str,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    out = []
    for lo in range(0, rows.size, batch_size):
        chunk = rows[lo : lo + batch_size]
        offsets, idx, vals, size_raw = csr.batch(chunk)
        size = (size_raw - mean) / scale
        logits = model(
            torch.from_numpy(offsets).to(device),
            torch.from_numpy(idx).to(device),
            torch.from_numpy(vals).to(device),
            torch.from_numpy(size).to(device),
        )
        out.append(logits.detach().cpu().numpy())
    model.train()
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.n_tasks), dtype=np.float32)


def masked_bce(logits: np.ndarray, y: np.ndarray) -> float:
    """Mean BCE over observed entries only (NaN labels are excluded)."""
    mask = np.isfinite(y)
    if not mask.any():
        return float("nan")
    z = logits[mask].astype(np.float64)
    t = y[mask].astype(np.float64)
    # numerically stable binary cross entropy with logits
    loss = np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z)))
    return float(loss.mean())


def per_task_ap(y: np.ndarray, logits: np.ndarray, tasks: Sequence[int]) -> dict[str, Any]:
    """OGB AveragePrecision definition: per task, ignore NaN rows, skip single-class tasks."""
    rows: dict[str, Any] = {}
    for j, t in enumerate(tasks):
        col = y[:, j]
        obs = np.isfinite(col)
        yt = col[obs]
        n_pos = int((yt == 1).sum())
        n_neg = int((yt == 0).sum())
        rec = {"task": int(t), "n_observed": int(obs.sum()), "n_positive": n_pos, "n_negative": n_neg}
        if n_pos > 0 and n_neg > 0:
            rec["ap"] = float(average_precision_score(yt, logits[obs, j]))
            rec["constant_prevalence_ap"] = float(n_pos / (n_pos + n_neg))
        else:
            rec["ap"] = None
            rec["constant_prevalence_ap"] = None
        rows[str(t)] = rec
    return rows


def macro_ap(task_rows: Mapping[str, Any]) -> dict[str, Any]:
    aps = [v["ap"] for v in task_rows.values() if v.get("ap") is not None]
    prev = [v["constant_prevalence_ap"] for v in task_rows.values() if v.get("constant_prevalence_ap") is not None]
    return {
        "macro_ap": float(np.mean(aps)) if aps else float("nan"),
        "macro_constant_prevalence_ap": float(np.mean(prev)) if prev else float("nan"),
        "n_tasks_scored": len(aps),
        "n_tasks_total": len(task_rows),
        "n_tasks_skipped_single_class": len(task_rows) - len(aps),
    }


def ogb_crosscheck(y: np.ndarray, logits: np.ndarray, tasks: Sequence[int]) -> dict[str, Any]:
    """Run the official OGB evaluator on a NaN-masked 128-column matrix."""
    from ogb.graphproppred import Evaluator

    y_full = np.full((y.shape[0], C.N_TASKS), np.nan, dtype=np.float64)
    p_full = np.zeros((y.shape[0], C.N_TASKS), dtype=np.float64)
    y_full[:, list(tasks)] = y
    p_full[:, list(tasks)] = logits
    ev = Evaluator(name="ogbg-molpcba")
    out = ev.eval({"y_true": y_full, "y_pred": p_full})
    rows = per_task_ap(y, logits, tasks)
    sk = macro_ap(rows)
    return {
        "ogb_evaluator_ap": float(out["ap"]),
        "sklearn_macro_ap": sk["macro_ap"],
        "abs_diff": float(abs(float(out["ap"]) - sk["macro_ap"])),
        "definition": "ogb.graphproppred.Evaluator('ogbg-molpcba') on the masked 128-column matrix",
        "matches": bool(abs(float(out["ap"]) - sk["macro_ap"]) < 1e-9),
    }


def per_task_differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    tasks = sorted(set(a) & set(b), key=int)
    diffs = []
    for t in tasks:
        if a[t].get("ap") is None or b[t].get("ap") is None:
            continue
        diffs.append({"task": int(t), "delta": float(a[t]["ap"] - b[t]["ap"]),
                      "ap_a": float(a[t]["ap"]), "ap_b": float(b[t]["ap"]),
                      "n_positive_valid": int(a[t]["n_positive"]), "n_negative_valid": int(a[t]["n_negative"])})
    vals = np.asarray([d["delta"] for d in diffs], dtype=np.float64)
    return {
        "per_task": diffs,
        "n_tasks": len(diffs),
        "macro_delta": float(vals.mean()) if vals.size else float("nan"),
        "median_delta": float(np.median(vals)) if vals.size else float("nan"),
        "n_improved": int((vals > 0).sum()),
        "n_degraded": int((vals < 0).sum()),
        "n_tied": int((vals == 0).sum()),
        "remove_one_task_macro_range": [
            float((vals.sum() - v) / (vals.size - 1)) for v in vals
        ] if vals.size > 1 else [],
    }
