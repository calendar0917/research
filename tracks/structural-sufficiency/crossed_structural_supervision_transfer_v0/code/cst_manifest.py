"""Assemble ``checks.json`` and ``run_manifest.json`` from existing artefacts.

Reads only files that already exist; never trains, never evaluates a model and
never touches Official Test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import cst_common as C


def _read(path: Path) -> dict[str, Any] | None:
    return C.json_load(path) if path.exists() else None


def _sha(path: Path) -> str | None:
    return C.sha256_file(path) if path.exists() else None


def _run_summary(arm: str) -> dict[str, Any] | None:
    run = C.RUNS / f"{arm}_s{C.SEED}"
    rec = _read(run / "train.json")
    if rec is None:
        return None
    ckpts = {}
    for name in ("best_M", "final"):
        p = run / f"{name}.pt"
        ckpts[name] = {"path": C.repo_rel(p), "sha256": _sha(p)} if p.exists() else None
    return {
        "rows": rec["rows"], "b0_rows": rec["b0_rows"], "donor_rows": rec["donor_rows"],
        "updates": rec["updates"], "steps_per_epoch": rec["steps_per_epoch"],
        "epochs": rec["epochs"], "init_state_sha256": rec["init_state_sha256"],
        "best_M": rec["best_M"], "final_M": rec["final_M"],
        "wall_seconds": rec["wall_seconds"], "gpu_hours": rec["gpu_hours"],
        "batch_signature_first": rec["batch_signature_first"],
        "batch_signature_all_equal": rec["batch_signature_all_equal"],
        "b0_order_distinct_epochs": rec["b0_order_distinct_epochs"],
        "donor_permutation_distinct_epochs": rec["donor_permutation_distinct_epochs"],
        "forward_mode_check": rec["forward_mode_check"],
        "data": rec["data"], "checkpoints": ckpts,
        "environment": rec["environment"], "git": rec["git"],
        "preflight_sha256": rec["preflight_sha256"],
        "feasibility_sha256": rec["feasibility_sha256"],
    }


def _flatten_gates(gates: dict[str, Any]) -> dict[str, bool]:
    return {k: bool(v.get("pass")) for k, v in gates.items()}


def build(rr_jobs: Path | None = None, deviations: Path | None = None) -> tuple[dict, dict]:
    feasibility = _read(C.ANALYSIS / "feasibility_attempts.json")
    selected = _read(C.ANALYSIS / "selected_gates.json")
    assets = _read(C.ANALYSIS / "asset_verification.json")
    support = _read(C.ANALYSIS / "support_audit.json")
    matching = _read(C.ANALYSIS / "matching_audit.json")
    preflight = _read(C.ANALYSIS / "preflight.json")
    freeze = _read(C.ANALYSIS / "predictions_freeze.json")
    analysis = _read(C.ANALYSIS / "analysis.json")
    defs = _read(C.ANALYSIS / "crossed_definitions.json")
    runs = {arm: _run_summary(arm) for arm in C.ARMS}
    jobs = C.json_load(rr_jobs) if rr_jobs and Path(rr_jobs).exists() else None
    jobs_summary = None
    if jobs is not None:
        jobs_summary = {"path": C.repo_rel(rr_jobs), "sha256": _sha(rr_jobs),
                        "n_jobs": len(jobs.get("jobs", [])),
                        "experiments": [j.get("experiment") for j in jobs.get("jobs", [])]}
    dev = C.json_load(deviations) if deviations and Path(deviations).exists() else []

    structural_attempts = [] if feasibility is None else [
        {"attempt": a["attempt"], "passed": a["passed"], "stopped_at": a["stopped_at"],
         "gates": _flatten_gates(a["gates"])}
        for a in feasibility.get("attempts", [])
    ]
    selected_gates = {} if selected is None else _flatten_gates(selected["gates"])
    preflight_checks = {} if preflight is None else {
        k: bool(v.get("pass")) for k, v in preflight.get("checks", {}).items()}
    execution = {} if analysis is None else analysis.get("execution_checks", {})
    decisions = {} if analysis is None else analysis.get("decisions", {})

    checkpoint_checks = {}
    pred_checks = {}
    if freeze is not None:
        checkpoint_checks = {
            "n_checkpoints": len(freeze["checkpoints"]),
            "all_seed_0": all(int(c.get("state_seed", -1)) == C.SEED for c in freeze["checkpoints"]),
            "arms_match": all(c["arm"] == c["state_arm"] for c in freeze["checkpoints"]),
            "epochs_recorded": all(int(c.get("epoch", -1)) > 0 for c in freeze["checkpoints"]),
            "hashes_recomputed_match": all(
                _sha(C.REPO / c["checkpoint"]) == c["checkpoint_sha256"]
                for c in freeze["checkpoints"]),
            "files": {f"{c['arm']}/{c['which']}": {
                "checkpoint": c["checkpoint"], "sha256": c["checkpoint_sha256"],
                "epoch": c["epoch"], "monitor_mae_at_save": c["monitor_mae_at_save"]}
                for c in freeze["checkpoints"]},
        }
        pred_checks = {
            "n_prediction_files": len(freeze["preds"]),
            "hashes_recomputed_match": all(_sha(C.REPO / p["path"]) == p["sha256"]
                                           for p in freeze["preds"]),
            "labels_read_during_freeze": freeze["labels_read_during_freeze"],
            "files": {f"{p['arm']}/{p['which']}": {"path": p["path"], "sha256": p["sha256"]}
                      for p in freeze["preds"]},
        }

    resource = {}
    if runs["A"] and runs["B"]:
        resource["training_wall_seconds_max"] = max(runs["A"]["wall_seconds"],
                                                    runs["B"]["wall_seconds"])
        resource["training_gpu_hours_sum"] = sum(
            (r["gpu_hours"] or 0.0) for r in runs.values() if r)
    if freeze is not None:
        resource["freeze_wall_seconds"] = freeze["runtime_seconds"]
        resource["freeze_gpu_hours"] = freeze.get("gpu_hours")
    if resource.get("training_gpu_hours_sum") is not None:
        resource["total_gpu_hours"] = float(resource["training_gpu_hours_sum"]
                                            + (resource.get("freeze_gpu_hours") or 0.0))
        resource["gpu_budget_hours"] = 1.2

    checks = {
        "schema": "cst-v0-checks-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "protocol": C.repo_rel(C.ROUND / "PROTOCOL.md"),
        "asset_verification": {
            "all_pass": None if assets is None else assets["all_pass"],
            "failed": [] if assets is None else assets["failed"],
            "path": C.repo_rel(C.ANALYSIS / "asset_verification.json"),
            "sha256": _sha(C.ANALYSIS / "asset_verification.json"),
        },
        "structural_search": {
            "verdict": None if feasibility is None else feasibility["verdict"],
            "selected_attempt": None if feasibility is None else feasibility["selected_attempt"],
            "n_attempts_executed": 0 if feasibility is None else feasibility["n_attempts_executed"],
            "search_seconds": None if feasibility is None else feasibility["search_seconds"],
            "search_budget_seconds": C.SEARCH_BUDGET_SECONDS,
            "attempts": structural_attempts,
            "selected_gates": selected_gates,
            "selected_all_pass": bool(selected_gates and all(selected_gates.values())),
            "path": C.repo_rel(C.ANALYSIS / "feasibility_attempts.json"),
            "sha256": _sha(C.ANALYSIS / "feasibility_attempts.json"),
        },
        "support_audit": {
            "path": C.repo_rel(C.ANALYSIS / "support_audit.json"),
            "sha256": _sha(C.ANALYSIS / "support_audit.json"),
            "median_R_A": None if support is None else support["gates"]["intervention_strength"]["median_R_A"],
            "median_R_B": None if support is None else support["gates"]["intervention_strength"]["median_R_B"],
            "fraction_R_A_gt1": None if support is None else support["gates"]["intervention_strength"]["fraction_R_A_gt1"],
            "fraction_R_B_gt1": None if support is None else support["gates"]["intervention_strength"]["fraction_R_B_gt1"],
        },
        "matching_audit": {
            "path": C.repo_rel(C.ANALYSIS / "matching_audit.json"),
            "sha256": _sha(C.ANALYSIS / "matching_audit.json"),
            "gates": {} if matching is None else {
                k: bool(v.get("pass")) for k, v in matching["gates"].items()},
        },
        "preflight": {
            "verdict": None if preflight is None else preflight["verdict"],
            "checks": preflight_checks,
            "all_pass": bool(preflight_checks and all(preflight_checks.values())),
            "path": C.repo_rel(C.ANALYSIS / "preflight.json"),
            "sha256": _sha(C.ANALYSIS / "preflight.json"),
        },
        "training_runs": runs,
        "checkpoint_checks": checkpoint_checks,
        "prediction_checks": pred_checks,
        "execution_checks": execution,
        "analysis": {
            "path": C.repo_rel(C.ANALYSIS / "analysis.json"),
            "sha256": _sha(C.ANALYSIS / "analysis.json"),
            "decision": decisions.get("label"),
            "checks": decisions.get("checks"),
            "annotations": decisions.get("annotations"),
        },
        "resource": resource,
        "deviations": dev,
    }
    matching_ok = bool(matching is not None
                       and all(bool(g.get("pass")) for g in matching["gates"].values()))
    checks["all_checks_pass"] = bool(
        (assets is not None and assets["all_pass"])
        and (feasibility is not None and feasibility["verdict"] == "PASS")
        and bool(selected_gates and all(selected_gates.values()))
        and (preflight is not None and preflight["verdict"] == "PASS")
        and (analysis is not None and execution.get("all_execution_checks_pass"))
        and matching_ok
        and all(v for k, v in checkpoint_checks.items() if isinstance(v, bool))
        and bool(pred_checks.get("hashes_recomputed_match"))
        and not bool(pred_checks.get("labels_read_during_freeze", True))
    )
    C.json_dump(C.ANALYSIS / "checks.json", checks)

    artifacts = {}
    for name, path in (
        ("PROTOCOL", C.ROUND / "PROTOCOL.md"),
        ("config", C.CONFIGS / "cst_v0.json"),
        ("asset_verification", C.ANALYSIS / "asset_verification.json"),
        ("feasibility_attempts", C.ANALYSIS / "feasibility_attempts.json"),
        ("selected_gates", C.ANALYSIS / "selected_gates.json"),
        ("crossed_definitions", C.ANALYSIS / "crossed_definitions.json"),
        ("crossed_sets", C.ANALYSIS / "crossed_sets.npz"),
        ("donor_pairs", C.ANALYSIS / "donor_pairs.csv"),
        ("support_audit", C.ANALYSIS / "support_audit.json"),
        ("matching_audit", C.ANALYSIS / "matching_audit.json"),
        ("query_coverage", C.ANALYSIS / "query_coverage.npz"),
        ("preflight", C.ANALYSIS / "preflight.json"),
        ("predictions_freeze", C.ANALYSIS / "predictions_freeze.json"),
        ("analysis", C.ANALYSIS / "analysis.json"),
        ("main_metrics", C.ANALYSIS / "main_metrics.csv"),
        ("per_key_metrics", C.ANALYSIS / "per_key_metrics.csv"),
        ("checks", C.ANALYSIS / "checks.json"),
        ("report", C.ROUND / "REPORT.md"),
    ):
        artifacts[name] = {"path": C.repo_rel(path), "sha256": _sha(path),
                           "exists": path.exists()}
    for arm in C.ARMS:
        for name in ("best_M", "final"):
            p = C.RUNS / f"{arm}_s{C.SEED}" / f"{name}.pt"
            artifacts[f"{arm}_{name}"] = {"path": C.repo_rel(p), "sha256": _sha(p),
                                          "exists": p.exists()}
        p = C.RUNS / f"{arm}_s{C.SEED}" / "train.json"
        artifacts[f"{arm}_train"] = {"path": C.repo_rel(p), "sha256": _sha(p),
                                     "exists": p.exists()}

    stages = []
    if feasibility is not None:
        stages.append({"stage": "structural_search", "created_utc": feasibility["created_utc"],
                       "git": feasibility.get("git"), "verdict": feasibility["verdict"]})
    if preflight is not None:
        stages.append({"stage": "preflight", "created_utc": preflight["created_utc"],
                       "git": preflight.get("git"), "verdict": preflight["verdict"]})
    for arm in C.ARMS:
        r = runs[arm]
        if r is not None:
            stages.append({"stage": f"train_{arm}", "git": r["git"],
                           "wall_seconds": r["wall_seconds"],
                           "best_M": r["best_M"], "final_M": r["final_M"]})
    if freeze is not None:
        stages.append({"stage": "predictions_freeze", "created_utc": freeze["created_utc"],
                       "git": freeze.get("git"), "runtime_seconds": freeze["runtime_seconds"]})
    if analysis is not None:
        stages.append({"stage": "analysis", "created_utc": analysis["created_utc"],
                       "decision": analysis["decisions"]["label"]})

    manifest = {
        "schema": "cst-v0-run-manifest-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "track": C.TRACK_ID,
        "seed": C.SEED,
        "protocol": {"path": C.repo_rel(C.ROUND / "PROTOCOL.md"),
                     "sha256": _sha(C.ROUND / "PROTOCOL.md")},
        "config": {"path": C.repo_rel(C.CONFIGS / "cst_v0.json"),
                   "sha256": _sha(C.CONFIGS / "cst_v0.json")},
        "report": {"path": C.repo_rel(C.ROUND / "REPORT.md"),
                   "sha256": _sha(C.ROUND / "REPORT.md")},
        "stages": stages,
        "selected_attempt": None if feasibility is None else feasibility["selected_attempt"],
        "sizes": None if defs is None else defs["sets"],
        "feasibility": {"verdict": None if feasibility is None else feasibility["verdict"],
                        "search_seconds": None if feasibility is None else feasibility["search_seconds"],
                        "n_attempts": 0 if feasibility is None else feasibility["n_attempts_executed"]},
        "decision": decisions.get("label"),
        "annotations": decisions.get("annotations"),
        "artifacts": artifacts,
        "resource": resource,
        "boundary": [
            "Official Test was never read, predicted or evaluated",
            "Official Valid is a secondary development evaluation only",
            "the frozen SSL encoder saw unlabelled Q_A/Q_B/Q_background/M graphs",
            "Q_A/Q_B molecules may have participated in earlier training rounds; "
            "this is a new structural holdout, not an independent blind test",
        ],
        "deviations": dev,
        "git": C.git_state(),
        "rr_jobs": jobs_summary,
    }
    C.json_dump(C.ANALYSIS / "run_manifest.json", manifest)
    C.log(f"[manifest] decision={manifest['decision']} all_checks={checks['all_checks_pass']} "
          f"gpu_hours={resource.get('total_gpu_hours')}")
    return checks, manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rr-jobs", default=None)
    ap.add_argument("--deviations", default=None)
    args = ap.parse_args(argv)
    build(Path(args.rr_jobs) if args.rr_jobs else None,
          Path(args.deviations) if args.deviations else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
