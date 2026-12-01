"""Assemble the seed-1 confirmation checks and run manifest.

Reads only files that already exist: the frozen preflight, the two run records,
the prediction freeze, the seed-1 analysis, the cross-seed analysis and
(optionally) ``rr jobs --json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import pst1_common as C


def _read(path: Path) -> dict[str, Any] | None:
    return C.json_load(path) if path.exists() else None


def _run_summary(seed: int) -> dict[str, Any]:
    runs = {}
    for arm in ("PART", "CONTROL"):
        rec = _read(C.RUNS / f"{arm}_s{int(seed)}" / "train.json")
        ckpts = {}
        for name in ("best_M", "final"):
            p = C.RUNS / f"{arm}_s{int(seed)}" / f"{name}.pt"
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
            "b0_order_all_epochs_sha256": rec.get("b0_order_all_epochs_sha256"),
            "forward_mode_check": rec["forward_mode_check"],
            "data": rec["data"],
            "checkpoints": ckpts,
            "environment": rec["environment"],
            "git": rec["git"],
            "preflight_sha256": rec.get("preflight_sha256"),
        }
    return runs


def build(rr_jobs: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    seed = C.SEED
    pre = _read(C.ANALYSIS / "preflight.json")
    freeze = _read(C.ANALYSIS / "predictions_freeze.json")
    analysis = _read(C.ANALYSIS / "analysis.json")
    cross = _read(C.ANALYSIS / "cross_seed_metrics.json")
    jobs = C.json_load(rr_jobs) if rr_jobs and Path(rr_jobs).exists() else None
    runs = _run_summary(seed)

    execution = (analysis or {}).get("execution_checks", {})
    asset_checks = {} if pre is None else {
        name: bool(rec.get("pass")) for name, rec in pre.get("checks", {}).items()
    }
    asset_all = bool(pre is not None and pre.get("verdict") == "PASS"
                     and all(asset_checks.values()))

    checkpoint_checks: dict[str, Any] = {}
    pred_checks: dict[str, Any] = {}
    if freeze is not None:
        ckpts = freeze.get("checkpoints", [])
        checkpoint_checks = {
            "n_checkpoints": len(ckpts),
            "all_seed_1": all(int(c.get("seed", -1)) == seed == int(c.get("state_seed", -2))
                              for c in ckpts),
            "arms_match": all(c.get("arm") == c.get("state_arm") for c in ckpts),
            "epochs_recorded": all(int(c.get("epoch", -1)) > 0 for c in ckpts),
            "paths": {f"{c['arm']}/{c['which']}": {"checkpoint": c["checkpoint"],
                                                   "sha256": c["checkpoint_sha256"],
                                                   "epoch": c["epoch"],
                                                   "seed": c["seed"]} for c in ckpts},
        }
        checkpoint_checks["all_checks_pass"] = bool(
            checkpoint_checks["n_checkpoints"] == 4
            and checkpoint_checks["all_seed_1"]
            and checkpoint_checks["arms_match"]
            and checkpoint_checks["epochs_recorded"])
        preds = freeze.get("preds", [])
        pred_checks = {
            "n_prediction_files": len(preds),
            "files": {f"{p['arm']}/{p['which']}": {"path": p["path"], "sha256": p["sha256"],
                                                   "seed": p.get("seed")} for p in preds},
            "hashes_recomputed_match": all(
                C.sha256_file(C.REPO / p["path"] if not Path(p["path"]).is_absolute() else Path(p["path"]))
                == p["sha256"] for p in preds),
        }
        pred_checks["all_checks_pass"] = bool(
            pred_checks["n_prediction_files"] == 4 and pred_checks["hashes_recomputed_match"])

    checks: dict[str, Any] = {
        "schema": "pst-v1-checks-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "seed": int(seed),
        "protocol": C.repo_rel(C.ROUND / "PROTOCOL.md"),
        "asset_preflight": {
            "verdict": None if pre is None else pre.get("verdict"),
            "failed": [] if pre is None else pre.get("failed", []),
            "checks": asset_checks,
            "all_pass": asset_all,
            "path": C.repo_rel(C.ANALYSIS / "preflight.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "preflight.json") if pre is not None else None,
        },
        "training_runs": runs,
        "execution_checks": execution,
        "checkpoint_checks": checkpoint_checks,
        "prediction_checks": pred_checks,
        "training_matches_preflight": {},
        "resource": {},
    }

    if all(r is not None for r in runs.values()) and pre is not None:
        p, c = runs["PART"], runs["CONTROL"]
        sched = pre.get("schedule", {}).get(str(seed), {})
        checks["training_matches_preflight"] = {
            "init_equals_preflight_seed1": bool(
                p["init_state_sha256"] == c["init_state_sha256"]
                == pre["initial_states"][str(seed)]["init_state_sha256"]),
            "first_b0_order_equals_preflight": bool(
                p["batch_signature_first"]["b0_rows_sha256"]
                == c["batch_signature_first"]["b0_rows_sha256"]
                == sched.get("first_b0_rows_sha256")),
            "all_epochs_b0_order_equals_preflight": bool(
                p.get("b0_order_all_epochs_sha256") == c.get("b0_order_all_epochs_sha256")
                == sched.get("all_epoch_b0_sha256")),
            "base_rows_sha256": {"PART": p["data"]["base_rows_sha256"],
                                 "CONTROL": c["data"]["base_rows_sha256"]},
            "donor_rows_sha256": {"PART": p["data"]["donor_rows_sha256"],
                                  "CONTROL": c["data"]["donor_rows_sha256"]},
        }
        checks["training_matches_preflight"]["all_pass"] = all(
            v for k, v in checks["training_matches_preflight"].items() if k != "all_pass")
        wall = max(p["wall_seconds"], c["wall_seconds"])
        gpu = sum(float(r["gpu_hours"] or 0.0) for r in runs.values())
        checks["resource"] = {
            "training_wall_seconds": {"PART": p["wall_seconds"], "CONTROL": c["wall_seconds"]},
            "parallel_wall_seconds": wall,
            "gpu_hours_sum": gpu,
            "gpu_hours_budget": 0.8,
            "within_gpu_budget": bool(gpu <= 0.8),
        }

    core = [
        checks["asset_preflight"]["all_pass"],
        bool(execution.get("all_execution_checks_pass", False)),
        bool(checks["checkpoint_checks"].get("all_checks_pass", False)),
        bool(checks["prediction_checks"].get("all_checks_pass", False)),
        bool(checks["training_matches_preflight"].get("all_pass", False)),
        bool(analysis is not None and analysis.get("order",
             "").startswith("predictions were frozen")),
        bool(cross is not None),
    ]
    checks["all_checks_pass"] = bool(all(core))

    manifest = {
        "schema": "pst-v1-run-manifest-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "protocol": C.repo_rel(C.ROUND / "PROTOCOL.md"),
        "report": C.repo_rel(C.ROUND / "REPORT.md"),
        "config": C.repo_rel(C.CONFIGS / "pst_v1.json"),
        "git": C.git_state(),
        "seed": int(seed),
        "historical_seed0": {
            "round": C.repo_rel(C.V0),
            "analysis": C.repo_rel(C.V0_ANALYSIS_JSON),
            "analysis_sha256": C.sha256_file(C.V0_ANALYSIS_JSON),
            "predictions_freeze_sha256": C.sha256_file(C.V0_PREDICTIONS_FREEZE),
        },
        "reused_assets": {
            "donor_selection": {"path": C.repo_rel(C.DONOR_SELECTION),
                                "sha256": C.sha256_file(C.DONOR_SELECTION)},
            "support_audit": {"path": C.repo_rel(C.SUPPORT_AUDIT),
                              "sha256": C.sha256_file(C.SUPPORT_AUDIT),
                              "canonical_sha256": C.canonical_audit_digest(C.json_load(C.SUPPORT_AUDIT))},
            "partial_envs": {"path": C.repo_rel(C.PARTIAL_ENVS),
                             "sha256": C.sha256_file(C.PARTIAL_ENVS)},
            "ssl_encoder_sha256": C.EXPECTED_SSL_SHA256,
            "train_labels_sha256": C.EXPECTED_TRAIN_LABELS_SHA256,
        },
        "preflight": None if pre is None else {
            "path": C.repo_rel(C.ANALYSIS / "preflight.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "preflight.json"),
            "verdict": pre.get("verdict"),
            "runtime_seconds": pre.get("runtime_seconds"),
            "initial_states": pre.get("initial_states"),
            "schedule": pre.get("schedule"),
        },
        "runs": runs,
        "execution_checks": execution,
        "predictions_freeze": None if freeze is None else {
            "path": C.repo_rel(C.ANALYSIS / "predictions_freeze.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "predictions_freeze.json"),
            "checkpoints": freeze.get("checkpoints"),
            "preds": freeze.get("preds"),
            "runtime_seconds": freeze.get("runtime_seconds"),
        },
        "analysis": None if analysis is None else {
            "path": C.repo_rel(C.ANALYSIS / "analysis.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "analysis.json"),
            "label": analysis["decisions"]["label"],
            "promising_v0": analysis["decisions"].get("promising_v0"),
            "promising_v0_criteria_met": analysis["decisions"].get("promising_v0_criteria_met"),
            "annotations": analysis["decisions"].get("annotations"),
            "primary": analysis["primary"],
            "per_key_strength_relation": analysis.get("per_key_strength_relation"),
            "valid": analysis["valid"],
            "runtime_seconds": analysis["runtime_seconds"],
        },
        "cross_seed": None if cross is None else {
            "path": C.repo_rel(C.ANALYSIS / "cross_seed_metrics.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "cross_seed_metrics.json"),
            "labels": cross.get("labels"),
            "direction_agreement": cross.get("direction_agreement"),
            "effect_sizes": cross.get("effect_sizes"),
            "per_molecule_q_target": cross.get("per_molecule_q_target"),
            "per_key_common_evaluable": cross.get("per_key_common_evaluable"),
            "runtime_seconds": cross.get("runtime_seconds"),
        },
        "checks": {
            "path": C.repo_rel(C.ANALYSIS / "checks.json"),
            "all_checks_pass": checks["all_checks_pass"],
        },
        "rr_jobs": jobs,
        "boundary": {
            "official_test_read": False,
            "test_rows_used": 0,
            "valid_role": "development evaluation only, never used for checkpoint selection",
            "training_seeds": [0, 1],
            "new_training_runs_this_round": 2,
            "new_supervised_seed_this_round": 1,
        },
        "notes": [
            "seed 0 was not retrained; its committed analysis and predictions are reused read-only",
            "Q_target/Q_background are historical development sets, not an independent blind test",
            "one additional supervised seed does not estimate training-randomness variance reliably",
            "Official Test was never read, predicted or evaluated",
        ],
    }
    C.json_dump(C.ANALYSIS / "checks.json", checks)
    C.json_dump(C.ANALYSIS / "run_manifest.json", manifest)
    C.log(f"[manifest] all_checks_pass={checks['all_checks_pass']} "
          f"gpu_hours={checks['resource'].get('gpu_hours_sum')}")
    return manifest, checks


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rr-jobs", default=None)
    args = ap.parse_args(argv)
    build(Path(args.rr_jobs) if args.rr_jobs else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
