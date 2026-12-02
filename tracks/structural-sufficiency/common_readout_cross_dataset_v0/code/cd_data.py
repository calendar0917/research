"""Dataset access and split evaluation for both arms.

PCBA
----
Everything comes from ``sg_data`` (which itself delegates to the audited
``lr_data`` loader): frozen feature cache, official scaffold split, Train-only
normalisation, masked labels (Test rows NaN), the frozen seed-0 40-epoch batch
plan and the official OGB macro AP.  The official Test labels are read through
``cc_data.read_official_test_labels`` only after a prediction freeze.

ZINC
----
Everything comes from ``lc_data`` / ``lc_common``: the frozen label-free
feature caches (``lc_train.pt`` / ``lc_valid.pt`` / ``lc_test.pt``), the
Train-only normalisation fitted by the historical round, and the official PyG
ZINC ``subset=True`` labels.  The Test cache is label-free by construction
(``meta["labels_loaded"] == false``) and is only scored after a freeze.

No function in this module writes to an inherited directory.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import cd_common as C


# ===========================================================================
# PCBA
# ===========================================================================


@dataclass
class PCBATask:
    task: Any
    identity: dict[str, Any]


def load_pcba_task() -> PCBATask:
    """Load the frozen PCBA task and re-check every inherited identity."""
    task = C.SD.load_task()
    d = C.PCBA
    checks = {
        "label_shape": tuple(task.labels.shape) == (d["n_molecules"], d["n_tasks"]),
        "train_rows": int(task.train_rows.size) == d["n_train"],
        "valid_rows": int(task.valid_rows.size) == d["n_valid"],
        "test_rows": int(task.test_rows.size) == d["n_test"],
        "test_labels_hidden": not bool(np.isfinite(task.labels[task.test_rows]).any()),
        "feature_spec_hash": task.spec.hash() == C.BC.SOURCE["feature_spec_hash"],
        "norm_fingerprint": task.norm["norm_fingerprint"] == C.BC.SOURCE["norm_fingerprint"],
        "split_partition_sha256": task.split_partition_sha256
        == C.BC.SOURCE["split_partition_sha256"],
        "label_artifact_sha256": task.label_artifact_sha256
        == C.BC.SOURCE["label_artifact_sha256"],
        "input_widths": {
            "atom_feat_dim": int(task.spec.atom_feat_dim),
            "bond_feat_dim": int(task.spec.bond_feat_dim),
            "atom_scalar_dim": int(task.spec.n_scalars),
            "global_dim": int(task.spec.global_dim),
            "n_nbr_codes": int(task.spec.n_nbr_codes),
            "n_path_codes": int(task.spec.n_path_codes),
        }
        == {
            "atom_feat_dim": d["input_widths"]["atom_feat_dim"],
            "bond_feat_dim": d["input_widths"]["bond_feat_dim"],
            "atom_scalar_dim": d["input_widths"]["atom_scalar_dim"],
            "global_dim": d["input_widths"]["global_dim"],
            "n_nbr_codes": d["input_widths"]["n_nbr_codes"],
            "n_path_codes": d["input_widths"]["n_path_codes"],
        },
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"PCBA identity gate failed: {failed}")
    identity = {
        "dataset": d["dataset"],
        "n_molecules": d["n_molecules"],
        "n_tasks": d["n_tasks"],
        "n_train": d["n_train"],
        "n_valid": d["n_valid"],
        "n_test": d["n_test"],
        "feature_spec_hash": task.spec.hash(),
        "norm_fingerprint": task.norm["norm_fingerprint"],
        "split_partition_sha256": task.split_partition_sha256,
        "label_artifact_sha256": task.label_artifact_sha256,
        "cache_identity": {
            k: v for k, v in (task.cache_identity or {}).items()
        },
        "test_labels_hidden": True,
        "checks": checks,
    }
    return PCBATask(task=task, identity=identity)


def pcba_plan(task: Any, epochs: int = C.PCBA["epochs"], seed: int = C.PCBA["order_seed"]):
    """The frozen seed-0 40-epoch plan, verified, truncated to ``epochs`` epochs.

    The schedule horizon stays at 40 epochs; only the *prefix* is executed
    (25 epochs == 68,450 of 109,520 scheduled updates).
    """
    plan = C.SD.make_plan40(task, seed=int(seed))
    if plan[0]["global_plan_sha256"] != C.PCBA["global_plan_sha256"]:
        raise RuntimeError(
            f"order plan {plan[0]['global_plan_sha256']} != frozen "
            f"{C.PCBA['global_plan_sha256']}"
        )
    if len(plan) != int(C.PCBA["schedule_horizon_epochs"]):
        raise RuntimeError(f"plan has {len(plan)} epochs")
    summary = C.SD.plan_summary(plan, task)
    prefix = [p["row_order_sha256"] for p in plan[: int(epochs)]]
    steps = [int(p["n_batches"]) for p in plan[: int(epochs)]]
    rows = [int(len(p["rows"])) for p in plan[: int(epochs)]]
    audit = {
        "global_plan_sha256": plan[0]["global_plan_sha256"],
        "order_seed": int(seed),
        "batch_size": int(C.PCBA["batch_size"]),
        "epochs_executed": int(epochs),
        "schedule_horizon_epochs": int(C.PCBA["schedule_horizon_epochs"]),
        "steps_per_epoch": sorted(set(steps)),
        "rows_per_epoch": sorted(set(rows)),
        "total_updates": int(sum(steps)),
        "prefix_sha256": C.sha256_bytes("|".join(prefix).encode()),
        "isolated_from_valid_test": bool(summary["isolation"]["passed"]),
    }
    if audit["steps_per_epoch"] != [int(C.PCBA["steps_per_epoch"])]:
        raise RuntimeError(f"unexpected steps per epoch: {audit['steps_per_epoch']}")
    if audit["total_updates"] != int(C.PCBA["total_updates"]):
        raise RuntimeError(f"prefix updates {audit['total_updates']} != 68,450")
    return plan[: int(epochs)], audit


def _pcba_report(y: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    """Official OGB macro AP plus an independent sklearn per-task recomputation."""
    probs = C.PC.sigmoid(logits)
    official = C.MET.official_ap(y, probs)
    task = C.MET.per_task_ap(y, probs)
    finite = [float(v) for v in task["per_task"] if v is not None and np.isfinite(v)]
    if not finite:
        raise RuntimeError("no finite per-task AP")
    independent = float(np.mean(finite))
    out = {
        "ap": float(official["value"]),
        "bce": float(C.MET.masked_bce_numpy(logits, y)),
        "n_tasks_scored": int(task["n_tasks_scored"]),
        "n_tasks_with_observed_labels": int(task["n_tasks_with_observed_labels"]),
        "per_task_ap": task["per_task"],
        "observed": task["observed"],
        "positive": task["positive"],
        "negative": task["negative"],
        "logits_sha256": C.array_sha256(logits),
        "probs_sha256": C.array_sha256(probs),
        "logits_shape": list(np.asarray(logits).shape),
        "official_ap": float(official["value"]),
        "independent_ap": independent,
        "ap_abs_delta": abs(float(official["value"]) - independent),
        "ap_source": "OGB official Evaluator(ogbg-molpcba)",
        "missing_label_policy": (
            "NaN rows are excluded per task; tasks without both classes are skipped by both paths"
        ),
    }
    if abs(out["ap"] - out["independent_ap"]) > 1e-9:
        raise RuntimeError(
            f"official AP {out['ap']} != independent sklearn AP {out['independent_ap']}"
        )
    return out


def predict_pcba(
    model: torch.nn.Module, task: Any, rows: np.ndarray, device: Any, *, batch_size: int
) -> np.ndarray:
    logits = C.PC.predict_logits(model, task.cache, np.asarray(rows), device, batch_size=int(batch_size))
    if not np.isfinite(logits).all():
        raise RuntimeError("non-finite PCBA logits")
    return logits


def evaluate_pcba(
    model: torch.nn.Module,
    task: Any,
    device: Any,
    split: str,
    *,
    y: np.ndarray | None = None,
    batch_size: int = 512,
    keep_logits: bool = False,
) -> dict[str, Any]:
    if split == "train":
        rows = task.train_rows
        y = np.asarray(task.labels[rows]) if y is None else y
    elif split == "valid":
        rows = task.valid_rows
        y = np.asarray(task.labels[rows]) if y is None else y
    elif split == "test":
        rows = task.test_rows
        if y is None:
            raise RuntimeError("Test scoring requires the post-freeze official labels")
    else:
        raise KeyError(split)
    t0 = time.perf_counter()
    model.eval()
    logits = predict_pcba(model, task, rows, device, batch_size=batch_size)
    infer = time.perf_counter() - t0
    report = _pcba_report(np.asarray(y), logits)
    report.update(
        {
            "split": split,
            "rows": int(len(rows)),
            "infer_seconds": float(infer),
            "seconds": float(time.perf_counter() - t0),
        }
    )
    if keep_logits:
        report["logits"] = logits
    return report


def load_pcba_test_labels(task: Any, *, freeze_path: Path) -> dict[str, Any]:
    """The only PCBA path that opens official Test targets (post-freeze)."""
    info = C.CCD.read_official_test_labels(task, freeze_path=freeze_path)
    d = C.PCBA
    y = np.asarray(info["labels"], dtype=np.float32)
    if tuple(y.shape) != (d["n_test"], d["n_tasks"]):
        raise RuntimeError(f"official Test label matrix {tuple(y.shape)}")
    finite = np.isfinite(y)
    info.update(
        {
            "shape_check": tuple(y.shape) == (d["n_test"], d["n_tasks"]),
            "full_matrix_shape": [d["n_molecules"], d["n_tasks"]],
            "raw_train_valid_alignment_verified": bool(
                info.get("train_valid_alignment_verified")
            ),
            "binary_labels": bool(np.isin(y[finite], (0.0, 1.0)).all()),
            "test_rows_sha256": C.sha256_int64(np.asarray(task.test_rows, dtype=np.int64).tolist()),
            "raw_file_sha256": info["sha256"],
            "test_role": C.TEST_ROLE,
        }
    )
    return info


# ===========================================================================
# ZINC
# ===========================================================================


@dataclass
class ZincTask:
    norm: dict[str, Any]
    train: dict[str, Any]
    valid: dict[str, Any]
    test: dict[str, Any]
    identity: dict[str, Any]


def load_zinc_task(*, require_test_cache: bool = True) -> ZincTask:
    norm = C.LZD.load_norm()
    train = C.LZD.load_cache("train")
    valid = C.LZD.load_cache("valid")
    test_path = C.LZD.cache_path("test")
    if test_path.exists():
        test = C.LZD.load_cache("test")
    elif require_test_cache:
        raise RuntimeError(f"label-free Test cache missing: {test_path}")
    else:
        test = {}
    checks = {
        "train_molecules": int(train["n_molecules"]) == C.ZINC["n_train"],
        "valid_molecules": int(valid["n_molecules"]) == C.ZINC["n_valid"],
        "train_labels": int(len(train["labels"])) == C.ZINC["n_train"],
        "valid_labels": int(len(valid["labels"])) == C.ZINC["n_valid"],
        "feature_version": train["meta"]["feature_version"] == C.LZ.FEATURE_VERSION
        and valid["meta"]["feature_version"] == C.LZ.FEATURE_VERSION,
        "train_labels_loaded": bool(train["meta"]["labels_loaded"]),
        "valid_labels_loaded": bool(valid["meta"]["labels_loaded"]),
        "norm_fit_split_is_train": norm["fit_split"] == "train",
        "norm_uses_valid_or_test": bool(norm["valid_or_test_used"]) is False,
        "global_dim": len(norm["global_mean"]) == C.ZINC["global_dim"],
        "scalar_dim": len(norm["scalar_mean"]) == 9,
    }
    if test_path.exists():
        checks.update(
            {
                "test_molecules": int(test["n_molecules"]) == C.ZINC["n_test"],
                "test_cache_label_free": bool(test["meta"]["labels_loaded"]) is False,
                "test_feature_version": test["meta"]["feature_version"]
                == C.LZ.FEATURE_VERSION,
            }
        )
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"ZINC identity gate failed: {failed}")
    identity = {
        "dataset": C.ZINC["dataset"],
        "n_train": C.ZINC["n_train"],
        "n_valid": C.ZINC["n_valid"],
        "n_test": C.ZINC["n_test"],
        "feature_version": C.LZ.FEATURE_VERSION,
        "norm_source": norm["source"],
        "norm_fingerprint": C.LZD.norm_fingerprint(norm),
        "caches": {
            split: {
                "path": C.track_rel(C.LZD.cache_path(split)),
                "sha256": C.sha256_file(C.LZD.cache_path(split)),
                "content_sha256": C.LZD.content_fingerprint(cache),
                "n_molecules": int(cache["n_molecules"]),
                "labels_loaded": bool(cache["meta"]["labels_loaded"]),
            }
            for split, cache in (("train", train), ("valid", valid), ("test", test))
            if cache
        },
        "labels": {
            "train_sha256": C.array_sha256(np.asarray(train["labels"], dtype=np.float32)),
            "valid_sha256": C.array_sha256(np.asarray(valid["labels"], dtype=np.float32)),
        },
        "checks": checks,
    }
    return ZincTask(norm=norm, train=train, valid=valid, test=test, identity=identity)


def _to_device(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


@torch.no_grad()
def predict_zinc(
    model: torch.nn.Module,
    cache: Mapping[str, Any],
    rows: Sequence[int],
    *,
    device: Any,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    rows = np.asarray(rows, dtype=np.int64)
    preds: list[np.ndarray] = []
    with C.LZ.C.isolated_rng():
        for start in range(0, len(rows), int(batch_size)):
            chunk = rows[start : start + int(batch_size)]
            batch = _to_device(C.LZD.collate(cache, chunk), device)
            preds.append(model(batch).detach().float().cpu().numpy().reshape(-1))
    pred = np.concatenate(preds, 0) if preds else np.zeros(0, dtype=np.float32)
    if len(pred) != len(rows):
        raise RuntimeError(f"ZINC predictions {len(pred)} != rows {len(rows)}")
    if not np.isfinite(pred).all():
        raise RuntimeError("non-finite ZINC predictions")
    return pred


def evaluate_zinc(
    model: torch.nn.Module,
    cache: Mapping[str, Any],
    *,
    device: Any,
    batch_size: int = 256,
    keep_predictions: bool = False,
) -> dict[str, Any]:
    rows = np.arange(int(cache["n_molecules"]), dtype=np.int64)
    y = np.asarray(cache["labels"], dtype=np.float64)
    t0 = time.perf_counter()
    pred = predict_zinc(model, cache, rows, device=device, batch_size=batch_size).astype(np.float64)
    mae = float(np.mean(np.abs(pred - y))) if len(y) else float("nan")
    out = {
        "mae": mae,
        "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        "rows": int(len(y)),
        "pred_sha256": C.array_sha256(pred),
        "seconds": float(time.perf_counter() - t0),
        "metric": "raw-y MAE",
    }
    if keep_predictions:
        out["pred"] = pred
        out["y"] = y
    return out


def zinc_test_labels() -> dict[str, Any]:
    """Official PyG ZINC test labels (single terminal read, post-freeze)."""
    labels = np.asarray(C.LZ.D.official_labels("test"), dtype=np.float32)
    if tuple(labels.shape) != (int(C.ZINC["n_test"]),):
        raise RuntimeError(f"official ZINC test labels {tuple(labels.shape)}")
    return {
        "labels": labels,
        "n": int(labels.shape[0]),
        "sha256": C.array_sha256(labels),
        "source": "official PyG ZINC subset=True test split (raw y)",
        "test_role": C.TEST_ROLE,
    }


def zinc_per_molecule(
    pred: np.ndarray, labels: np.ndarray, rows: Sequence[int] | None = None
) -> list[dict[str, Any]]:
    rows = np.arange(len(pred), dtype=np.int64) if rows is None else np.asarray(rows)
    out = []
    for r, p, t in zip(rows.tolist(), pred.tolist(), labels.tolist()):
        out.append(
            {
                "row": int(r),
                "y_raw": float(t),
                "pred": float(p),
                "signed_error": float(p - t),
                "abs_error": float(abs(p - t)),
            }
        )
    return out


__all__ = [
    "PCBATask",
    "ZincTask",
    "evaluate_pcba",
    "evaluate_zinc",
    "load_pcba_task",
    "load_pcba_test_labels",
    "load_zinc_task",
    "pcba_plan",
    "predict_pcba",
    "predict_zinc",
    "zinc_per_molecule",
    "zinc_test_labels",
]
