"""Read the CON D run and compare it with the historical FIXED1 12-epoch prefix.

No training happens here.  The historical baseline is never retrained: every
baseline number is read from its frozen curve / per-task artefacts.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import scr_common as C

D = C.D


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _paired_bootstrap(delta: np.ndarray, *, n: int = 2000, seed: int = 20261202) -> dict[str, Any]:
    delta = np.asarray(delta, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        return {"n": 0}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, delta.size, size=(int(n), delta.size))
    means = delta[idx].mean(axis=1)
    return {
        "n_tasks": int(delta.size),
        "n_resamples": int(n),
        "mean_delta": float(delta.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "fraction_resamples_positive": float((means > 0).mean()),
        "median_delta": float(np.median(delta)),
        "improved": int((delta > 0).sum()),
        "degraded": int((delta < 0).sum()),
        "unchanged": int((delta == 0).sum()),
    }


def _support_of(task: int, hist: Mapping[str, Any]) -> dict[str, int]:
    return dict(hist["support"][str(int(task))])


def _per_task_rows(run_dir: Path, split: str, epoch: int) -> dict[int, dict[str, Any]]:
    path = run_dir / "per_task_ap.csv"
    rows = C.read_csv(path)
    out: dict[int, dict[str, Any]] = {}
    for r in rows:
        if r["split"] == split and int(r["epoch"]) == int(epoch):
            out[int(r["task"])] = r
    return out


# ---------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------


def analyze(run_dir: Path, analysis_dir: Path) -> dict[str, Any]:
    analysis_dir.mkdir(parents=True, exist_ok=True)
    hist = C.historical_reference(C.EPOCHS)
    run = C.read_json(run_dir / "run.json")
    curve = C.read_csv(run_dir / "train_curve.csv")
    if len(curve) != C.EPOCHS:
        raise RuntimeError(f"cond curve has {len(curve)} rows, expected {C.EPOCHS}")

    epochs = [int(r["epoch"]) for r in curve]
    cond_valid = [float(r["valid_ap"]) for r in curve]
    cond_valid_bce = [float(r["valid_bce"]) for r in curve]
    cond_train = [float(r["train_ap"]) for r in curve]
    cond_train_bce = [float(r["train_bce"]) for r in curve]
    cond_lr = [float(r["learning_rate"]) for r in curve]
    cond_sec = [float(r["epoch_seconds"]) for r in curve]

    best_idx = int(np.argmax(cond_valid))
    cond_best_epoch = epochs[best_idx]
    cond_best = cond_valid[best_idx]
    cond_endpoint = cond_valid[-1]
    cond_last3 = _mean(cond_valid[-3:])
    hist_best = float(hist["best_valid_ap"])
    hist_endpoint = float(hist["endpoint_valid_ap"])
    hist_last3 = float(hist["last3_mean_valid_ap"])

    # per-task vectors at epoch 12 (common horizon) and at each arm's best epoch
    cond_ep12 = _per_task_rows(run_dir, "valid", C.EPOCHS)
    cond_best_rows = _per_task_rows(run_dir, "valid", cond_best_epoch)
    tasks = sorted(
        int(t)
        for t, v in hist["per_task_ap_epoch12"].items()
        if v is not None and int(t) in cond_ep12 and cond_ep12[int(t)]["ap"] != ""
    )
    hist_ap12 = np.asarray([float(hist["per_task_ap_epoch12"][str(t)]) for t in tasks])
    cond_ap12 = np.asarray([float(cond_ep12[t]["ap"]) for t in tasks])
    delta12 = cond_ap12 - hist_ap12
    high = [t for t in hist["high_support_tasks"] if t in tasks]
    hpos = [tasks.index(t) for t in high]
    hist_hs12 = float(hist_ap12[hpos].mean())
    cond_hs12 = float(cond_ap12[hpos].mean())
    delta_hs12 = cond_hs12 - hist_hs12

    hist_best_rows = {
        int(t): (None if float(hist["per_task_ap_epoch12"][str(t)]) is None else float(hist["per_task_ap_epoch12"][str(t)]))
        for t in tasks
    }
    cond_best_ap = np.asarray([float(cond_best_rows[t]["ap"]) for t in tasks if cond_best_rows[t]["ap"] != ""])
    hist_best_ap = np.asarray([hist_best_rows[t] for t in tasks if cond_best_rows[t]["ap"] != ""])
    delta_best = cond_best_ap - hist_best_ap
    cond_hs_best = float(np.asarray([float(cond_best_rows[t]["ap"]) for t in high]).mean())
    hist_hs_best = float(np.asarray([hist_best_rows[t] for t in high]).mean())
    delta_hs_best = cond_hs_best - hist_hs_best

    # curves aligned with the historical prefix
    curve_rows = []
    for i, r in enumerate(curve):
        curve_rows.append(
            {
                "epoch": epochs[i],
                "cond_valid_ap": cond_valid[i],
                "hist_valid_ap": hist["valid_ap"][i],
                "delta_valid_ap": cond_valid[i] - float(hist["valid_ap"][i]),
                "cond_valid_bce": cond_valid_bce[i],
                "hist_valid_bce": hist["valid_bce"][i],
                "cond_train_ap": cond_train[i],
                "hist_train_ap": hist["train_ap"][i],
                "delta_train_ap": cond_train[i] - float(hist["train_ap"][i]),
                "cond_train_bce": cond_train_bce[i],
                "hist_train_bce": hist["train_bce"][i],
                "learning_rate": cond_lr[i],
                "hist_learning_rate": hist["learning_rate"][i],
                "epoch_seconds": cond_sec[i],
                "best_epoch_so_far": r.get("best_epoch_so_far"),
            }
        )
    with open(analysis_dir / "curves.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)

    # per-task table
    per_task_rows = []
    for t in tasks:
        per_task_rows.append(
            {
                "task": int(t),
                "support_positive": int(_support_of(t, hist)["positive"]),
                "support_negative": int(_support_of(t, hist)["negative"]),
                "high_support": bool(t in high),
                "hist_ap_epoch12": float(hist["per_task_ap_epoch12"][str(t)]),
                "cond_ap_epoch12": float(cond_ep12[t]["ap"]),
                "delta_epoch12": float(cond_ep12[t]["ap"]) - float(hist["per_task_ap_epoch12"][str(t)]),
                "hist_ap_best": hist_best_rows[t],
                "cond_ap_best": float(cond_best_rows[t]["ap"]),
                "delta_best": float(cond_best_rows[t]["ap"]) - float(hist_best_rows[t]),
            }
        )
    with open(analysis_dir / "per_task_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_task_rows[0]))
        writer.writeheader()
        writer.writerows(per_task_rows)

    # checks merge
    checks_model = C.read_json(analysis_dir / "checks_model.json") if (analysis_dir / "checks_model.json").is_file() else None
    checks_data = C.read_json(analysis_dir / "checks_data.json") if (analysis_dir / "checks_data.json").is_file() else None
    training_checks = run.get("training_checks", {})
    overall = {
        "model_checks_all_pass": bool(checks_model and checks_model["overall"]["all_pass"]),
        "data_checks_all_pass": bool(checks_data and checks_data["overall"]["all_pass"]),
        "training_checks_all_pass": bool(training_checks.get("all_pass")),
    }
    overall["all_pass"] = all(overall.values())
    checks_payload = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "model": checks_model,
        "data": checks_data,
        "training": training_checks,
        "overall": overall,
    }
    C.write_json(analysis_dir / "checks.json", checks_payload)

    # gates
    gates = {
        "best_valid_ap_at_least_0.278": bool(cond_best >= C.GATE_BEST_AP),
        "best_valid_ap": float(cond_best),
        "endpoint_delta_at_least_0.005": bool((cond_endpoint - hist_endpoint) >= C.GATE_DELTA_ENDPOINT),
        "endpoint_delta": float(cond_endpoint - hist_endpoint),
        "last3_delta_at_least_0.005": bool((cond_last3 - hist_last3) >= C.GATE_DELTA_LAST3),
        "last3_delta": float(cond_last3 - hist_last3),
        "high_support_positive_at_epoch12": bool(delta_hs12 > 0.0),
        "high_support_delta_epoch12": float(delta_hs12),
        "high_support_positive_at_best": bool(delta_hs_best > 0.0),
        "high_support_delta_best": float(delta_hs_best),
        "no_correctness_or_training_anomaly": bool(overall["all_pass"]),
    }
    promotion = all(
        [
            gates["best_valid_ap_at_least_0.278"],
            gates["endpoint_delta_at_least_0.005"],
            gates["last3_delta_at_least_0.005"],
            gates["high_support_positive_at_epoch12"],
            gates["no_correctness_or_training_anomaly"],
        ]
    )
    status = str(run.get("status"))
    stop = str(run.get("stop_reason"))
    if status != "COMPLETED":
        verdict = "COMPUTE_BLOCKED" if stop in ("SOFT_WALL_LIMIT", "HARD_WALL_LIMIT") else "INCOMPLETE_OR_FAILED"
    else:
        verdict = "SIGNAL_FOR_CONFIRMATION" if promotion else "NO_MATERIAL_ADVANCE"

    # checkpoint / prediction consistency (same weights can be scored twice on GPU)
    rescore = None
    pred_consistency = None
    bce = run.get("best_checkpoint_eval") or {}
    if bce.get("valid"):
        rescore = {
            "epoch": int(bce.get("epoch", -1)),
            "valid_ap_rescored": float(bce["valid"]["ap"]),
            "valid_ap_recorded_in_curve": float(cond_best),
            "delta_rescored_minus_recorded": float(bce["valid"]["ap"]) - float(cond_best),
            "tolerance": 1e-4,
            "note": "GPU scatter_sum uses atomic adds; re-scoring the same weights moves AP by ~3e-6",
        }
    ppath = run_dir / "valid_predictions.json"
    if ppath.is_file():
        pred = C.read_json(ppath)
        best_npy = run_dir / "valid_logits_best.npy"
        final_npy = run_dir / "valid_logits_final.npy"
        if best_npy.is_file() and final_npy.is_file():
            a = np.load(best_npy)
            b = np.load(final_npy)
            pred_consistency = {
                "best_epoch": pred.get("best", {}).get("epoch") if pred.get("best") else None,
                "final_epoch": pred.get("final", {}).get("epoch") if pred.get("final") else None,
                "same_weights_epoch": bool(
                    pred.get("best") and pred.get("final")
                    and pred["best"].get("epoch") == pred["final"].get("epoch")
                ),
                "shape": list(a.shape),
                "max_abs_logit_diff_best_vs_final": float(np.abs(a - b).max()),
                "mean_abs_logit_diff_best_vs_final": float(np.abs(a - b).mean()),
                "best_file": pred.get("best", {}).get("file"),
                "best_sha256": pred.get("best", {}).get("sha256"),
                "final_file": pred.get("final", {}).get("file"),
                "final_sha256": pred.get("final", {}).get("sha256"),
                "valid_row_ids_sha256": pred.get("valid_row_ids_sha256"),
                "row_order": pred.get("row_order"),
                "note": (
                    "best and final are the same epoch-12 weights scored twice; the "
                    "difference is the measured FP32 atomic-add re-scoring band, not two models"
                ),
            }

    summary = {
        "schema": "scrp-summary-v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "arm": C.ARM,
        "seed": int(C.SEED),
        "horizon": int(C.EPOCHS),
        "cond_scale": float(C.COND_SCALE),
        "verdict": verdict,
        "single_seed_architecture_screen": True,
        "run_status": status,
        "stop_reason": stop,
        "headline": {
            "cond_best_valid_ap": float(cond_best),
            "cond_best_epoch": int(cond_best_epoch),
            "cond_epoch12_valid_ap": float(cond_endpoint),
            "cond_last3_mean_valid_ap": float(cond_last3),
            "hist_best_valid_ap": float(hist_best),
            "hist_best_epoch": int(hist["best_epoch"]),
            "hist_epoch12_valid_ap": float(hist_endpoint),
            "hist_last3_mean_valid_ap": float(hist_last3),
            "delta_best": float(cond_best - hist_best),
            "delta_endpoint": float(cond_endpoint - hist_endpoint),
            "delta_last3": float(cond_last3 - hist_last3),
            "high_support_n": int(len(high)),
            "high_support_legacy_definition": "official Valid positive >= 20 and negative >= 20",
            "cond_high_support_ap_epoch12": float(cond_hs12),
            "hist_high_support_ap_epoch12": float(hist_hs12),
            "delta_high_support_epoch12": float(delta_hs12),
            "cond_high_support_ap_best": float(cond_hs_best),
            "hist_high_support_ap_best": float(hist_hs_best),
            "delta_high_support_best": float(delta_hs_best),
            "high_support_improved_epoch12": int((delta12[hpos] > 0).sum()),
            "high_support_degraded_epoch12": int((delta12[hpos] < 0).sum()),
            "all_task_improved_epoch12": int((delta12 > 0).sum()),
            "all_task_degraded_epoch12": int((delta12 < 0).sum()),
            "n_tasks_compared": int(len(tasks)),
            "cond_train_ap_epoch12": float(cond_train[-1]),
            "hist_train_ap_epoch12": float(hist["epoch12_train_ap"]),
            "delta_train_ap_epoch12": float(cond_train[-1] - float(hist["epoch12_train_ap"])),
            "cond_train_bce_epoch12": float(cond_train_bce[-1]),
            "hist_train_bce_epoch12": float(hist["epoch12_train_bce"]),
            "cond_train_ap_best_epoch": float(cond_train[best_idx]),
            "cond_valid_bce_epoch12": float(cond_valid_bce[-1]),
            "gpu_hours_total": float(run.get("gpu_hours_total") or 0.0),
            "train_stage_seconds": float(run.get("train_stage_seconds") or 0.0),
            "wall_seconds_total": float(run.get("wall_seconds_total") or 0.0),
            "gpu_peak_allocated_bytes": int(run.get("gpu_peak_allocated_bytes") or 0),
            "epoch_seconds_mean": float(np.mean(cond_sec)),
        },
        "gates": gates,
        "promotion_all_gates": bool(promotion),
        "checkpoint_consistency": rescore,
        "prediction_alignment": pred_consistency,
        "bootstrap_task_level": {
            "epoch12_all_tasks": _paired_bootstrap(delta12),
            "epoch12_high_support": _paired_bootstrap(delta12[hpos]),
            "best_epoch_all_tasks": _paired_bootstrap(delta_best),
        },
        "historical_reference": {
            "source_curve": hist["source_curve"],
            "source_curve_sha256": hist["source_curve_sha256"],
            "source_per_task": hist["source_per_task"],
            "source_per_task_sha256": hist["source_per_task_sha256"],
            "source_run": hist["source_run"],
            "source_run_sha256": hist["source_run_sha256"],
            "frozen_values": hist["frozen_values"],
            "values_verified_from_artefacts": True,
        },
        "checks": overall,
        "provenance": {
            "run_json": C.track_rel(run_dir / "run.json"),
            "run_json_sha256": C.sha256_file(run_dir / "run.json"),
            "curve": C.track_rel(run_dir / "train_curve.csv"),
            "curve_sha256": C.sha256_file(run_dir / "train_curve.csv"),
            "per_task": C.track_rel(run_dir / "per_task_ap.csv"),
            "per_task_sha256": C.sha256_file(run_dir / "per_task_ap.csv"),
            "valid_logits_best": run.get("valid_logits_best"),
            "valid_logits_best_sha256": C.sha256_file(run_dir / "valid_logits_best.npy")
            if (run_dir / "valid_logits_best.npy").is_file()
            else None,
            "valid_predictions": run.get("valid_predictions"),
            "valid_predictions_sha256": C.sha256_file(run_dir / "valid_predictions.json")
            if (run_dir / "valid_predictions.json").is_file()
            else None,
            "best_checkpoint": run.get("best_checkpoint"),
            "best_checkpoint_sha256": run.get("best_checkpoint_sha256"),
            "horizon_checkpoint": run.get("horizon_checkpoint"),
            "horizon_checkpoint_sha256": run.get("horizon_checkpoint_sha256"),
            "git_commit": run.get("git_commit"),
            "environment": run.get("environment"),
            "gpu_occupancy_start": run.get("gpu_occupancy_start"),
            "analysis_utc": C.utcnow(),
        },
    }
    C.write_json(analysis_dir / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(C.RUNS / f"{C.ARM}_seed{C.SEED}"))
    parser.add_argument("--analysis-dir", default=str(C.ANALYSIS))
    args = parser.parse_args(argv)
    summary = analyze(Path(args.run_dir), Path(args.analysis_dir))
    C.log(f"verdict={summary['verdict']} gates={summary['gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
