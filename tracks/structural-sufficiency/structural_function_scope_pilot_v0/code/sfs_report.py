"""Post-hoc analysis for the scope pilot: metrics, scope record, decision.

Reads only this round's ``results/`` and the frozen historical record it
inherits (never the official Test split) and writes machine-readable tables:

    analysis/main_metrics.csv
    analysis/summary.json
    analysis/scope_analysis.json
    analysis/paired_deltas.json
    analysis/base_vs_history.json
    analysis/resource_ledger.json
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import sfs_common as S

ARMS: tuple[str, ...] = ("base", "real", "null")
ZINC_PRIMARY = "valid_mae"
LIPO_PRIMARY = "valid_rmse"


def primary_key(task: str) -> str:
    return ZINC_PRIMARY if task == "zinc" else LIPO_PRIMARY


def _rm(path: Path):
    if not path.exists():
        return None
    return S.read_json(path)


def load_task(task: str) -> dict[str, Any]:
    base = S.RESULTS / task
    out: dict[str, Any] = {
        "task": task,
        "primary": primary_key(task),
        "reference_improvement": S.DECISION["reference_improvement"][task],
        "prefix": _rm(base / "prefix" / "prefix.json"),
        "arms": {arm: _rm(base / arm / "arm.json") for arm in ARMS},
        "keep_rows": {},
    }
    for arm in ARMS:
        path = base / arm / "scope_keep_rows.npz"
        if path.exists():
            with np.load(path) as handle:
                out["keep_rows"][arm] = {key: np.asarray(handle[key]) for key in handle.files}
    return out


def _curve_series(curve: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) if row.get(key) is not None else np.nan for row in curve])


# ---------------------------------------------------------------------------
# BASE vs the historical native trajectory (ZINC only: a bit-exact reference)
# ---------------------------------------------------------------------------


def curve_contrasts(task: str, data: Mapping[str, Any], primary: str) -> dict[str, Any]:
    """Epoch-wise contrasts over the settled part of the horizon (last 100 epochs)."""
    curves = {arm: data["arms"][arm]["curve"] for arm in ARMS}
    records = {arm: data["arms"][arm] for arm in ARMS}
    out: dict[str, Any] = {"primary": primary}
    for a, b in (("real", "base"), ("real", "null"), ("null", "base")):
        va = _curve_series(curves[a], primary)
        vb = _curve_series(curves[b], primary)
        n = min(va.size, vb.size)
        va, vb = va[:n], vb[:n]
        tail = min(100, n)
        delta = va - vb
        out[f"{a}_minus_{b}"] = {
            "n_epochs": int(n),
            "mean_delta_last100": float(np.mean(delta[-tail:])),
            "median_delta_last100": float(np.median(delta[-tail:])),
            "epochs_a_better_last100": int((delta[-tail:] < 0).sum()),
            "epochs_a_better_all": int((delta < 0).sum()),
            "max_abs_delta": float(np.max(np.abs(delta))),
            "final_delta": float(delta[-1]),
            "best_epoch_a": int(records[a]["best"]["epoch"]),
            "best_epoch_b": int(records[b]["best"]["epoch"]),
        }
    return out


def base_vs_history() -> dict[str, Any]:
    hist = S.read_json(S.ZINC_ROUND / "runs/lcrcA_s0/train.json")
    ours = _rm(S.RESULTS / "zinc/base/arm.json")
    if ours is None:
        return {"available": False}
    ref_curve = hist["curve"]
    our_curve = ours["curve"]
    n = min(len(ref_curve), len(our_curve))
    diff_valid = [abs(float(ref_curve[i]["valid_mae"]) - float(our_curve[i]["valid_mae"]))
                  for i in range(n)]
    diff_online = [abs(float(ref_curve[i]["online_train_mae"]) - float(our_curve[i]["train_mae_online"]))
                   for i in range(n)]
    tail = min(100, n)
    payload = {
        "available": True,
        "historical_run": str((S.ZINC_ROUND / "runs/lcrcA_s0/train.json").relative_to(S.REPO)),
        "mean_abs_diff_valid_mae_last100": float(np.mean(diff_valid[-tail:])),
        "mean_abs_diff_valid_mae_all": float(np.mean(diff_valid)),
        "note_on_exactness": (
            "bit-identity is not attainable: CUDA float32 scatter/index_add is not "
            "run-to-run exact, so two identical runs diverge; see "
            "results/determinism_probe.json and arm.json/eval_repeat_noise"),
        "historical_git_commit": hist["git_commit"],
        "n_epochs_compared": n,
        "max_abs_diff_valid_mae": float(max(diff_valid)) if diff_valid else None,
        "max_abs_diff_online_train_mae": float(max(diff_online)) if diff_online else None,
        "bit_identical_valid_mae": bool(max(diff_valid) == 0.0) if diff_valid else False,
        "bit_identical_online_train_mae": bool(max(diff_online) == 0.0) if diff_online else False,
        "historical_best": hist["best"],
        "ours_best": ours["best"],
        "historical_final_valid_mae": float(hist["final_valid_mae"]),
        "ours_final_valid_mae": float(ours["final"]["valid_mae"]),
        "note": ("BASE is an unmodified continuation of the same native run, so a "
                 "bit-identical curve is the strongest possible identity check"),
    }
    S.write_json(S.ANALYSIS / "base_vs_history.json", payload)
    return payload


# ---------------------------------------------------------------------------
# main metrics
# ---------------------------------------------------------------------------


def metrics_row(task: str, arm: str, record: Mapping[str, Any], primary: str) -> dict[str, Any]:
    best = record["best"]
    final = record["final"]
    last20 = record["last20"]
    return {
        "task": task,
        "arm": arm,
        "primary_metric": primary,
        "best": float(best[primary]),
        "best_epoch": int(best["epoch"]),
        "final": float(final[primary]),
        "last20": float(last20[primary]),
        "train_at_best": _pick(best.get("train_at_best"), "mae" if primary == "valid_mae" else "rmse"),
        "train_final": _pick({"mae": final.get("train_mae"), "rmse": final.get("train_rmse")},
                             "mae" if primary == "valid_mae" else "rmse"),
        "train_last20": (last20.get("train_mae") if primary == "valid_mae" else last20.get("train_rmse"))
        or last20.get("train_mae_online"),
        "gpu_hours": float(sum(record.get("epoch_seconds") or []) / 3600.0),
        "wall_seconds": float(sum(record.get("epoch_seconds") or [])),
        "segment_seconds_total": float(record.get("seconds_total", float("nan"))),
        "resumed_segment": bool(len(record.get("epoch_seconds") or [])
                                < int(record["plan"]["epochs"] - record["plan"]["prefix_epochs"])),
        "epochs": int(record["plan"]["epochs"]),
        "parameters": int(record["init"]["model_info"].get("parameters",
                                                           record["init"]["model_info"].get("parameters", 0))),
        "active_slots": int(record["plan"]["scope"]["active_slots"]),
        "removed_slots": int(record["plan"]["scope"]["removed_slots"]),
    }


def _pick(mapping, key):
    if not mapping:
        return None
    return mapping.get(key)


def paired_deltas(task: str, primary: str) -> dict[str, Any]:
    base = S.RESULTS / task
    preds = {}
    for arm in ARMS:
        path = base / arm / "valid_best.npz"
        if path.exists():
            with np.load(path) as handle:
                preds[arm] = {k: np.asarray(handle[k]) for k in handle.files}
    if len(preds) < 2:
        return {"available": False}
    out: dict[str, Any] = {"available": True, "metric": primary, "n_rows": int(preds["base"]["row_id"].size)}
    rng = np.random.default_rng(20261203)
    err = {arm: np.abs(p["pred_raw"] - p["y_raw"]) if primary == "valid_mae"
           else (p["pred_raw"] - p["y_raw"]) ** 2 for arm, p in preds.items()}
    for a, b in (("real", "base"), ("real", "null"), ("null", "base")):
        if a not in err or b not in err:
            continue
        delta = err[a] - err[b]
        boot = []
        n = delta.size
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            boot.append(float(np.mean(delta[idx])))
        boot = np.asarray(boot)
        out[f"{a}_minus_{b}"] = {
            "mean_delta": float(np.mean(delta)),
            "median_delta": float(np.median(delta)),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "n_better": int((delta < 0).sum()),
            "n_worse": int((delta > 0).sum()),
            "note": "paired per-molecule error delta at the best checkpoint (lower = better)",
        }
    S.write_json(S.ANALYSIS / f"paired_deltas_{task}.json", out)
    return out


# ---------------------------------------------------------------------------
# scope analysis
# ---------------------------------------------------------------------------


def scope_analysis(task: str, data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"task": task, "arms": {}}
    degenerate_definition = ("144 hidden units read all three groups and the other 48 read "
                             "nothing -> plain width reduction")
    for arm in ("real", "null"):
        record = data["arms"].get(arm)
        if record is None:
            continue
        summary = record.get("scope_summary") or {}
        keep = data["keep_rows"].get(arm, {})
        entry = {
            "active_slots": summary.get("active_slots"),
            "active_fraction": summary.get("active_fraction"),
            "keep_per_group": summary.get("keep_per_group"),
            "group_sizes": summary.get("group_sizes"),
            "n_reselects": summary.get("n_reselects"),
            "histogram_first_record": summary.get("histogram_first_record"),
            "histogram_at_fork": (record.get("scope_at_fork") or {}).get("histogram"),
            "histogram_at_freeze": summary.get("histogram_at_freeze"),
            "histogram_final_rederived": summary.get("histogram_final_rederived"),
            "final_equals_frozen": summary.get("final_equals_frozen"),
            "churn": summary.get("churn"),
            "frozen_violations": summary.get("frozen_violations"),
            "keep_rows_sha256": summary.get("keep_rows_sha256"),
            "frozen_keep_rows_sha256": (record.get("freeze_info") or {}).get("keep_rows_sha256"),
            "participation": (record.get("unit_participation") or {}).get("classes"),
            "participation_top10": (record.get("unit_participation") or {}).get("top10_units"),
            "dead_units_zero_activation": (record.get("unit_participation") or {}).get(
                "dead_units_zero_activation"),
            "frozen_unit_independence": None,
        }
        frozen = keep.get("frozen_keep_rows")
        if frozen is not None:
            member = np.zeros((S.HIDDEN, len(S.GROUPS)), dtype=bool)
            for gi in range(len(S.GROUPS)):
                member[frozen[gi], gi] = True
            counts = member.sum(axis=1)
            entry["frozen_membership_counts"] = {
                "3": int((counts == 3).sum()), "2": int((counts == 2).sum()),
                "1": int((counts == 1).sum()), "0": int((counts == 0).sum()),
            }
            entry["degenerate_width_reduction"] = bool((counts == 3).sum() == S.KEEP_PER_GROUP
                                                       and (counts == 0).sum() == S.DROP_PER_GROUP)
            if "keep_rows" in keep and keep["keep_rows"].size:
                hist = keep["keep_rows"]
                churn = [float((hist[i] != hist[i - 1]).sum()) / float(hist[i].size)
                         for i in range(1, hist.shape[0])]
                entry["churn_recomputed"] = {
                    "n_pairs": len(churn),
                    "mean": float(np.mean(churn)) if churn else None,
                    "first": float(churn[0]) if churn else None,
                    "last": float(churn[-1]) if churn else None,
                    "max": float(np.max(churn)) if churn else None,
                }
                entry["n_distinct_masks_at_freeze_by_group"] = [
                    int(np.unique(hist[:-1, gi, :], axis=0).shape[0]) if hist.shape[0] > 1 else 1
                    for gi in range(hist.shape[1])
                ]
        out["arms"][arm] = entry
    out["degenerate_definition"] = degenerate_definition
    return out


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------


def decision(task: str, rows: Mapping[str, Mapping[str, Any]], primary: str,
             reference: float) -> dict[str, Any]:
    b = rows["base"]["best"]
    r = rows["real"]["best"]
    n = rows["null"]["best"]
    delta_real_base = r - b
    delta_real_null = r - n
    delta_null_base = n - b
    better_than = {"base": bool(delta_real_base < 0), "null": bool(delta_real_null < 0)}
    signal = bool(better_than["base"] and better_than["null"])
    reference_met = bool(signal and delta_real_base <= -reference and delta_real_null <= -reference)
    consistency = {}
    for horizon in ("final", "last20"):
        consistency[horizon] = {
            "real_minus_base": float(rows["real"][horizon] - rows["base"][horizon]),
            "real_minus_null": float(rows["real"][horizon] - rows["null"][horizon]),
            "null_minus_base": float(rows["null"][horizon] - rows["base"][horizon]),
        }
    sign_hold = all(consistency[h]["real_minus_base"] < 0 and consistency[h]["real_minus_null"] < 0
                    for h in consistency)
    if signal and reference_met and sign_hold:
        verdict = "real structural grouping: improvement over both controls holds at best/final/last20"
    elif signal and sign_hold:
        verdict = "REAL better than both controls at every horizon, but below the practical threshold"
    elif signal:
        verdict = "REAL better than both only at the best checkpoint (not at final/last20)"
    elif better_than["null"] and not better_than["base"]:
        verdict = "REAL beats NULL but not BASE: the real grouping only reduces constraint damage"
    elif (not signal) and delta_null_base < 0:
        verdict = "REAL and NULL both beat BASE: generic sparsity, no structural specificity"
    else:
        verdict = "no signal: the projection did not help under either grouping"
    return {
        "primary_metric": primary,
        "values": {"base": b, "real": r, "null": n},
        "real_minus_base": float(delta_real_base),
        "real_minus_null": float(delta_real_null),
        "null_minus_base": float(delta_null_base),
        "reference_improvement": float(reference),
        "reference_met_on_best": reference_met,
        "real_beats_both_on_best": signal,
        "sign_holds_at_final_and_last20": bool(sign_hold),
        "horizon_deltas": consistency,
        "verdict": verdict,
        "single_seed_warning": "one seed; screening signal only, not a statistical claim",
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def build(tasks: Sequence[str] = S.TASKS) -> dict[str, Any]:
    S.ANALYSIS.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"tasks": {}, "generated_at": S.utcnow(), "git": S.git_state()}
    rows_csv: list[dict[str, Any]] = []
    all_present = True
    for task in tasks:
        data = load_task(task)
        primary = data["primary"]
        present = data["prefix"] is not None and all(data["arms"][arm] is not None for arm in ARMS)
        all_present &= bool(present)
        entry: dict[str, Any] = {"present": bool(present), "primary": primary}
        if present:
            rows = {arm: metrics_row(task, arm, data["arms"][arm], primary) for arm in ARMS}
            entry["metrics"] = rows
            for arm in ARMS:
                rows_csv.append(rows[arm])
            entry["decision"] = decision(task, rows, primary,
                                         S.DECISION["reference_improvement"][task])
            entry["curve_contrasts"] = curve_contrasts(task, data, primary)
            entry["paired"] = paired_deltas(task, primary)
            entry["scope"] = scope_analysis(task, data)
            entry["prefix"] = {"epoch": data["prefix"]["prefix_epochs"],
                               "valid": data["prefix"]["curve"][-1][primary],
                               "state_sha256": data["prefix"]["init_state_sha256"],
                               "seconds": data["prefix"]["seconds_total"]}
            entry["trajectory"] = {
                arm: {"curve": data["arms"][arm]["curve"],
                      "epoch_seconds": data["arms"][arm]["epoch_seconds"]}
                for arm in ARMS
            }
        payload["tasks"][task] = entry

    payload["all_present"] = bool(all_present)
    payload["base_vs_history"] = base_vs_history()
    ledger = resource_ledger(tasks)
    payload["resource"] = ledger
    S.write_json(S.ANALYSIS / "summary.json", payload)
    S.write_json(S.ANALYSIS / "scope_analysis.json",
                 {task: payload["tasks"][task].get("scope") for task in tasks
                  if payload["tasks"][task]["present"]})
    _write_csv(S.ANALYSIS / "main_metrics.csv", rows_csv)
    return payload


def job_ledger() -> dict[str, Any]:
    """GPU ledger from the runner's own job records (one GPU per job)."""
    try:
        raw = subprocess.run(["rr", "jobs", "--json"], cwd=str(S.REPO), capture_output=True,
                             text=True, check=True).stdout
        jobs = json.loads(raw)
        if isinstance(jobs, dict):
            jobs = jobs.get("jobs", [])
    except Exception as exc:  # pragma: no cover
        return {"available": False, "error": str(exc)}
    rows = []
    for job in jobs:
        name = str(job.get("experiment", ""))
        if not name.startswith("sfs"):
            continue
        start = job.get("started_at")
        stop = job.get("completed_at")
        if not start:
            continue
        t0 = _parse_time(start)
        t1 = _parse_time(stop) if stop else _parse_time(S.utcnow())
        if t0 is None or t1 is None:
            continue
        if name.startswith("sfs-gates"):
            kind = "gates"
        elif name.startswith(("sfs-probe", "sfs-state", "sfs-determinism", "sfs-dbg")):
            kind = "probe_and_retries"
        else:
            kind = "formal_training"
        rows.append({"experiment": name, "run_id": job.get("run_id"), "kind": kind,
                     "state": job.get("state"), "started_at": start, "completed_at": stop,
                     "seconds": float((t1 - t0).total_seconds()),
                     "gpu_hours": float((t1 - t0).total_seconds() / 3600.0),
                     "commit": job.get("commit"), "gpus_used": 1})
    by_kind: dict[str, float] = {}
    for row in rows:
        by_kind[row["kind"]] = by_kind.get(row["kind"], 0.0) + row["gpu_hours"]
    starts = [r["started_at"] for r in rows if r["started_at"]]
    stops = [r["completed_at"] for r in rows if r["completed_at"]]
    wall = None
    if starts and stops:
        wall = float((_parse_time(max(stops)) - _parse_time(min(starts))).total_seconds() / 3600.0)
    return {
        "available": True,
        "jobs": sorted(rows, key=lambda r: r["started_at"]),
        "gpu_hours_by_kind": by_kind,
        "gpu_hours_total": float(sum(by_kind.values())),
        "wall_hours_first_to_last_job": wall,
        "source": "rr jobs --json (one GPU per job; two jobs ran concurrently)",
    }


def _parse_time(text: str):
    import datetime as dt

    try:
        return dt.datetime.fromisoformat(str(text))
    except Exception:
        return None


def resource_ledger(tasks: Sequence[str]) -> dict[str, Any]:
    jobs = []
    total = 0.0
    for task in tasks:
        base = S.RESULTS / task
        prefix = _rm(base / "prefix" / "prefix.json")
        if prefix:
            jobs.append({"job": f"{task}/prefix", "seconds": prefix["seconds_total"],
                         "gpu_hours": prefix["seconds_total"] / 3600.0,
                         "epochs": prefix["prefix_epochs"],
                         "device": prefix.get("device"), "host": prefix["environment"]["hostname"],
                         "driver": None, "torch": prefix["environment"]["torch"],
                         "gpu": prefix["environment"]["device"]})
            total += prefix["seconds_total"] / 3600.0
        for arm in ARMS:
            rec = _rm(base / arm / "arm.json")
            if rec is None:
                continue
            jobs.append({
                "job": f"{task}/{arm}", "seconds": rec["seconds_total"],
                "gpu_hours": rec["gpu_hours"], "epochs": rec["plan"]["epochs"]
                - rec["plan"]["prefix_epochs"],
                "scope_seconds": rec["timings"].get("scope_seconds"),
                "seconds_per_epoch": float(np.mean(rec["epoch_seconds"])) if rec["epoch_seconds"] else None,
                "device": rec.get("device"), "host": rec["environment"]["hostname"],
                "torch": rec["environment"]["torch"],
                "gpu": rec["environment"]["device"],
                "git": rec["git"]["commit"],
            })
            total += rec["gpu_hours"]
    gates = _rm(S.RESULTS / "gates" / "gates.json")
    gate_hours = None if gates is None else gates["seconds"] / 3600.0
    jobs_l = job_ledger()
    payload = {
        "jobs": jobs,
        "runner_jobs": jobs_l,
        "gpu_hours_formal_training_from_records": float(total),
        "gpu_hours_formal_training": float(jobs_l.get("gpu_hours_by_kind", {}).get("formal_training", total))
        if jobs_l.get("available") else float(total),
        "gpu_hours_gates_and_probes": float(jobs_l.get("gpu_hours_by_kind", {}).get("gates", 0.0)
                                            + jobs_l.get("gpu_hours_by_kind", {}).get("probe_and_retries", 0.0))
        if jobs_l.get("available") else None,
        "gpu_hours_all_sfs_jobs": float(jobs_l.get("gpu_hours_total", 0.0)) if jobs_l.get("available") else None,
        "wall_hours_all_sfs_jobs": jobs_l.get("wall_hours_first_to_last_job") if jobs_l.get("available") else None,
        "gpu_hours_gates": gate_hours,
        "budget": S.BUDGET,
    }
    all_jobs = payload.get("gpu_hours_all_sfs_jobs")
    payload["gpu_hours_total"] = float(all_jobs if all_jobs is not None else total + (gate_hours or 0.0))
    payload["within_gpu_target"] = bool(payload["gpu_hours_total"] <= S.BUDGET["gpu_hours_target"])
    payload["within_gpu_hard"] = bool(payload["gpu_hours_total"] <= S.BUDGET["gpu_hours_hard"])
    wall = payload.get("wall_hours_all_sfs_jobs")
    payload["within_wall_hard"] = bool(wall is None or wall <= S.BUDGET["wall_hours_hard"])
    S.write_json(S.ANALYSIS / "resource_ledger.json", payload)
    return payload


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv=None) -> int:
    payload = build()
    for task, entry in payload["tasks"].items():
        if not entry["present"]:
            S.log(f"{task}: results missing")
            continue
        dec = entry["decision"]
        S.log(f"{task}: base {dec['values']['base']:.6f} real {dec['values']['real']:.6f} "
              f"null {dec['values']['null']:.6f} -> {dec['verdict']}")
    S.log(f"gpu hours total {payload['resource']['gpu_hours_total']:.3f}")
    return 0 if payload["all_present"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
