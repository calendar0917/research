"""Assemble the round manifest from the produced artefacts (local, post-run).

Reads only files that already exist: the frozen analyses, the two run records,
the prediction freeze, and (optionally) a dump of ``rr jobs --json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import pst_common as C


def _read(path: Path) -> dict[str, Any] | None:
    return C.json_load(path) if path.exists() else None


def build(rr_jobs: Path | None = None) -> dict[str, Any]:
    pcba = _read(C.ANALYSIS / "pcba_readonly.json")
    partial = _read(C.ANALYSIS / "partial_definitions.json")
    audit = _read(C.ANALYSIS / "support_audit.json")
    freeze = _read(C.ANALYSIS / "predictions_freeze.json")
    analysis = _read(C.ANALYSIS / "analysis.json")
    train = {arm: _read(C.RUNS / f"{arm}_s0" / "train.json") for arm in ("PART", "CONTROL")}
    jobs = C.json_load(rr_jobs) if rr_jobs and Path(rr_jobs).exists() else None

    runs = {}
    for arm, rec in train.items():
        ckpts = {}
        for name in ("best_M", "final"):
            p = C.RUNS / f"{arm}_s0" / f"{name}.pt"
            ckpts[name] = {"path": C.repo_rel(p), "sha256": C.sha256_file(p)} if p.exists() else None
        runs[arm] = None if rec is None else {
            "rows": rec["rows"], "b0_rows": rec["b0_rows"], "donor_rows": rec["donor_rows"],
            "updates": rec["updates"], "steps_per_epoch": rec["steps_per_epoch"],
            "init_state_sha256": rec["init_state_sha256"],
            "best_M": rec["best_M"], "final_M": rec["final_M"],
            "wall_seconds": rec["wall_seconds"], "gpu_hours": rec["gpu_hours"],
            "batch_signature_first": rec["batch_signature_first"],
            "batch_signature_all_equal": rec["batch_signature_all_equal"],
            "b0_order_distinct_epochs": rec["b0_order_distinct_epochs"],
            "forward_mode_check": rec["forward_mode_check"],
            "data": rec["data"],
            "checkpoints": ckpts,
            "environment": rec["environment"],
            "git": rec["git"],
        }

    checks: dict[str, Any] = {}
    if all(r is not None for r in runs.values()):
        p, c = runs["PART"], runs["CONTROL"]
        checks = {
            "same_initial_state": p["init_state_sha256"] == c["init_state_sha256"],
            "same_update_count": p["updates"] == c["updates"] == 33600,
            "same_batch_shape_signature": (p["batch_signature_first"]["size_sha256"]
                                          == c["batch_signature_first"]["size_sha256"]),
            "same_b0_sha256": (p["batch_signature_first"]["b0_rows_sha256"]
                               == c["batch_signature_first"]["b0_rows_sha256"]),
            "same_donor_slots": (p["batch_signature_first"]["donor_slots"]
                                 == c["batch_signature_first"]["donor_slots"] == 451),
            "same_labels": p["data"]["train_labels_sha256"] == c["data"]["train_labels_sha256"],
            "train_eval_forward_identical": all(
                r["forward_mode_check"]["max_abs_diff_train_vs_eval"] < 1e-5 for r in runs.values()),
            "no_valid_or_test_read_during_training": all(
                not r["data"]["official_valid_read"] and not r["data"]["official_test_read"]
                for r in runs.values()),
        }
        checks["all_execution_checks_pass"] = all(checks.values())

    out = {
        "schema": "pst-v0-run-manifest-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "protocol": C.repo_rel(C.ROUND / "PROTOCOL.md"),
        "report": C.repo_rel(C.ROUND / "REPORT.md"),
        "config": C.repo_rel(C.CONFIGS / "pst_v0.json"),
        "git": C.git_state(),
        "part_a": None if pcba is None else {
            "path": C.repo_rel(C.ANALYSIS / "pcba_readonly.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "pcba_readonly.json"),
            "runtime_seconds": pcba["runtime_seconds"],
            "checkpoints": {k: v.get("status") for k, v in pcba["checkpoints"].items()},
            "macro_ap": {k: v.get("macro_ap") for k, v in pcba["checkpoints"].items() if v.get("status") == "OK"},
        },
        "part_b": {
            "partial_definitions": None if partial is None else {
                "path": C.repo_rel(C.ANALYSIS / "partial_definitions.json"),
                "sha256": C.sha256_file(C.ANALYSIS / "partial_definitions.json"),
                "counts": partial["counts"],
                "runtime_seconds": partial["runtime_seconds"],
            },
            "support_audit": None if audit is None else {
                "path": C.repo_rel(C.ANALYSIS / "support_audit.json"),
                "sha256": C.sha256_file(C.ANALYSIS / "support_audit.json"),
                "verdict": audit["verdict"],
                "gates": audit["gates"],
                "sizes": audit["sizes"],
                "ratios_median": audit["ratios"]["median"],
                "matching": {k: audit["matching"][k] for k in
                             ("median_abs_smd", "max_abs_smd", "n_covariates")},
                "runtime_seconds": audit["runtime_seconds"],
            },
            "training_licensed": bool(audit is not None and audit["verdict"] == "PASS"),
            "runs": runs,
            "execution_checks": checks,
            "predictions_freeze": None if freeze is None else {
                "path": C.repo_rel(C.ANALYSIS / "predictions_freeze.json"),
                "sha256": C.sha256_file(C.ANALYSIS / "predictions_freeze.json"),
                "checkpoints": freeze["checkpoints"],
                "runtime_seconds": freeze["runtime_seconds"],
            },
            "analysis": None if analysis is None else {
                "path": C.repo_rel(C.ANALYSIS / "analysis.json"),
                "sha256": C.sha256_file(C.ANALYSIS / "analysis.json"),
                "label": analysis["decisions"]["label"],
                "primary": analysis["primary"],
                "runtime_seconds": analysis["runtime_seconds"],
            },
        },
        "resource_use": {
            "gpu_hours": {arm: (None if r is None else r["gpu_hours"]) for arm, r in runs.items()},
            "gpu_hours_total": None if any(r is None for r in runs.values())
            else float(sum(r["gpu_hours"] for r in runs.values())),
            "wall_seconds_training": {arm: (None if r is None else r["wall_seconds"]) for arm, r in runs.items()},
        },
        "rr_jobs": jobs,
        "boundary": C.boundary(),
        "notes": [
            "Official Test is never read, predicted or evaluated in this round",
            "Q_target/Q_background are historical development sets, not an independent blind test",
            "the frozen SSL encoder saw unlabelled H/Q/M graphs; no property label of those rows was used",
        ],
    }
    C.json_dump(C.ANALYSIS / "run_manifest.json", out)
    C.log(f"[manifest] written analysis/run_manifest.json "
          f"label={None if analysis is None else analysis['decisions']['label']}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rr-jobs", default=None)
    args = ap.parse_args(argv)
    build(Path(args.rr_jobs) if args.rr_jobs else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
