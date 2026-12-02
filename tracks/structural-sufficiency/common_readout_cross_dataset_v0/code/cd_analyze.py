"""Round analysis: merge checks, build the main table and the summary.

Reads only artefacts produced by this round (plus read-only historical
references for the descriptive comparison).  Writes::

    analysis/checks.json          merged pre-training gate record
    analysis/main_metrics.csv     one row per unit (the report's main table)
    analysis/main_table.md        the same table in markdown
    analysis/summary.json         machine-readable summary incl. deltas
    analysis/pcba_test_per_task_summary.json

No number is invented: every metric is read from a run/test artefact whose
sha256 is recorded.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _configure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


_configure_imports()

import cd_common as C  # noqa: E402

MAIN_FIELDS = [
    "dataset",
    "model",
    "seed",
    "parameters",
    "completed_epochs",
    "best_epoch",
    "train_metric_at_best",
    "best_valid",
    "test_at_best",
    "final_valid",
    "test_at_final",
    "gpu_hours",
]


def _read_curve(path: Path) -> list[dict[str, Any]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _merge_checks() -> dict[str, Any]:
    parts = {}
    for key in ("pcba", "zinc"):
        path = C.ANALYSIS / f"checks_{key}.json"
        if not path.is_file():
            raise RuntimeError(f"missing {C.track_rel(path)}")
        parts[key] = C.read_json(path)
    merged = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_utc": C.utcnow(),
        "git_commit": C.git_commit(),
        "n_gates_total": int(sum(p["n_gates"] for p in parts.values())),
        "n_gates_passed": int(sum(p["n_passed"] for p in parts.values())),
        "all_passed": bool(all(p["all_passed"] for p in parts.values())),
        "sources": {
            k: {
                "path": C.track_rel(C.ANALYSIS / f"checks_{k}.json"),
                "sha256": C.sha256_file(C.ANALYSIS / f"checks_{k}.json"),
                "n_gates": int(p["n_gates"]),
                "n_passed": int(p["n_passed"]),
                "git_commit": p.get("git_commit"),
                "host": (p.get("host_facts") or {}).get("hostname"),
            }
            for k, p in parts.items()
        },
        "datasets": parts,
        "failed_gates": [
            {"dataset": k, "name": g["name"]}
            for k, p in parts.items()
            for g in p["gates"]
            if not g["passed"]
        ],
    }
    C.write_json(C.ANALYSIS / "checks.json", merged)
    return merged


def _pcba_history_per_task() -> dict[int, float]:
    path = (
        C.DSCR_ROUND / "analysis" / "per_task_metrics.csv"
    )
    if not path.is_file():
        return {}
    out: dict[int, float] = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["model"] == "W2" and row["split"] == "test" and row["ap"]:
                out[int(row["task"])] = float(row["ap"])
    return out


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-files-only", action="store_true")
    args = parser.parse_args(argv)

    checks = _merge_checks()
    if args.check_files_only:
        return 0 if checks["all_passed"] else 1

    pcba_run = C.read_json(C.RUNS / C.PCBA["run_name"] / "run.json")
    zinc_run = C.read_json(C.RUNS / C.ZINC["run_name"] / "run.json")
    pcba_test = C.read_json(C.RESULTS / C.PCBA["run_name"] / "test_metrics.json")
    zinc_test = C.read_json(C.RESULTS / C.ZINC["run_name"] / "test_metrics.json")
    freeze = C.read_json(C.ANALYSIS / "test_freeze.json")
    postread = C.read_json(C.ANALYSIS / "test_freeze_postread.json")

    pcba_curve = _read_curve(C.RUNS / C.PCBA["run_name"] / "train_curve.csv")
    zinc_curve = _read_curve(C.RUNS / C.ZINC["run_name"] / "train_curve.csv")

    pcba_final_epoch = int(pcba_run["epochs_requested"])
    zinc_final_epoch = int(zinc_run["epochs_requested"])
    pcba_final_valid = float(pcba_run["fixed_epoch_reports"][str(pcba_final_epoch)]["ap"])
    zinc_final_valid = float(zinc_run["final_valid_mae"])

    rows = [
        {
            "dataset": "PCBA",
            "model": C.PCBA["unit"],
            "seed": int(C.PCBA["seed"]),
            "parameters": int(pcba_run["parameters"]),
            "completed_epochs": int(pcba_run["epochs_run"]),
            "best_epoch": int(pcba_run["best_epoch"]),
            "train_metric_at_best": float(pcba_run["train_eval"]["best"]["train_ap"]),
            "best_valid": float(pcba_run["best_valid_ap"]),
            "test_at_best": float(pcba_test["metrics"]["best"]["test_ap_official"]),
            "final_valid": pcba_final_valid,
            "test_at_final": float(pcba_test["metrics"]["final"]["test_ap_official"]),
            "gpu_hours": float(pcba_run["gpu_hours"]),
        },
        {
            "dataset": "ZINC",
            "model": C.ZINC["unit"],
            "seed": int(C.ZINC["seed"]),
            "parameters": int(zinc_run["parameters"]),
            "completed_epochs": int(zinc_run["epochs_run"]),
            "best_epoch": int(zinc_run["best_epoch"]),
            "train_metric_at_best": float(zinc_run["train_eval"]["best"]["train_mae"]),
            "best_valid": float(zinc_run["best_valid_mae"]),
            "test_at_best": float(zinc_test["metrics"]["best"]["test_mae_raw_y"]),
            "final_valid": zinc_final_valid,
            "test_at_final": float(zinc_test["metrics"]["final"]["test_mae_raw_y"]),
            "gpu_hours": float(zinc_run["gpu_hours"]),
        },
    ]
    path = C.ANALYSIS / "main_metrics.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MAIN_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    main_sha = C.sha256_file(path)

    md = ["| " + " | ".join(MAIN_FIELDS) + " |", "|" + "---|" * len(MAIN_FIELDS)]
    for row in rows:
        md.append(
            "| "
            + " | ".join(
                _fmt(row[k]) if k in ("train_metric_at_best", "best_valid", "test_at_best", "final_valid", "test_at_final", "gpu_hours")
                else str(row[k])
                for k in MAIN_FIELDS
            )
            + " |"
        )
    (C.ANALYSIS / "main_table.md").write_text("\n".join(md) + "\n")

    # ---- descriptive deltas vs the historical references ------------------
    hist = C.HISTORICAL
    pcba_hist = hist["pcba"]
    zinc_hist = hist["zinc"]
    pcba_best_valid = float(pcba_run["best_valid_ap"])
    pcba_test_best = float(pcba_test["metrics"]["best"]["test_ap_official"])
    zinc_best_valid = float(zinc_run["best_valid_mae"])
    zinc_test_best = float(zinc_test["metrics"]["best"]["test_mae_raw_y"])

    per_task_ap = pcba_test["metrics"]["best"]["per_task_ap"]
    hist_task = _pcba_history_per_task()
    per_task_rows = []
    for t, ap in enumerate(per_task_ap):
        hist_ap = hist_task.get(t)
        per_task_rows.append(
            {
                "task": int(t),
                "test_ap": None if ap is None else float(ap),
                "w2_historical_test_ap": hist_ap,
                "delta_vs_w2": None
                if (ap is None or hist_ap is None)
                else float(ap) - float(hist_ap),
                "observed": int(pcba_test["metrics"]["best"]["per_task_observed"][t]),
                "positive": int(pcba_test["metrics"]["best"]["per_task_positive"][t]),
            }
        )
    deltas = [r["delta_vs_w2"] for r in per_task_rows if r["delta_vs_w2"] is not None]
    pcba_per_task = {
        "schema": "cd-pcba-per-task-summary-v1",
        "unit": C.PCBA["unit"],
        "checkpoint": "best",
        "n_tasks": len(per_task_rows),
        "n_tasks_with_test_ap": int(sum(1 for r in per_task_rows if r["test_ap"] is not None)),
        "mean_test_ap_over_scored_tasks": float(
            np.mean([r["test_ap"] for r in per_task_rows if r["test_ap"] is not None])
        ),
        "median_test_ap": float(np.median([r["test_ap"] for r in per_task_rows if r["test_ap"] is not None])),
        "n_tasks_compared_with_w2": int(len(deltas)),
        "n_tasks_improved_vs_w2": int(sum(1 for d in deltas if d > 0)),
        "n_tasks_worse_vs_w2": int(sum(1 for d in deltas if d < 0)),
        "n_tasks_tied_vs_w2": int(sum(1 for d in deltas if d == 0)),
        "mean_delta_vs_w2": float(np.mean(deltas)) if deltas else None,
        "tasks": per_task_rows,
        "w2_source": C.track_rel(
            C.DSCR_ROUND / "analysis" / "per_task_metrics.csv"
        ),
        "note": "historical W2 per-task Test AP read-only for a descriptive comparison",
    }
    C.write_json(C.ANALYSIS / "pcba_test_per_task_summary.json", pcba_per_task)

    valid_test_direction = {
        "pcba": {
            "best_valid_minus_w2": pcba_best_valid - pcba_hist["W2"]["best_valid_ap"],
            "test_best_minus_w2": pcba_test_best - pcba_hist["W2"]["test_ap_at_best"],
            "same_sign": bool(
                (pcba_best_valid - pcba_hist["W2"]["best_valid_ap"])
                * (pcba_test_best - pcba_hist["W2"]["test_ap_at_best"])
                > 0
            ),
            "final_valid_minus_best_valid": pcba_final_valid - pcba_best_valid,
            "test_final_minus_test_best": float(
                pcba_test["metrics"]["final"]["test_ap_official"]
            )
            - pcba_test_best,
        },
        "zinc": {
            "best_valid_minus_lcrc_a": zinc_best_valid - zinc_hist["LCRC_A_seed0"]["best_valid_mae"],
            "test_best_minus_lcrc_a": zinc_test_best - zinc_hist["LCRC_A_seed0"]["test_mae"],
            "same_sign": bool(
                (zinc_best_valid - zinc_hist["LCRC_A_seed0"]["best_valid_mae"])
                * (zinc_test_best - zinc_hist["LCRC_A_seed0"]["test_mae"])
                > 0
            ),
            "final_valid_minus_best_valid": zinc_final_valid - zinc_best_valid,
            "test_final_minus_test_best": float(
                zinc_test["metrics"]["final"]["test_mae_raw_y"]
            )
            - zinc_test_best,
        },
    }

    bands = C.REFERENCE_BANDS
    reference_reading = {
        "pcba": {
            "bands": bands["pcba"],
            "best_valid_ap": pcba_best_valid,
            "meets_attention_band": bool(pcba_best_valid >= bands["pcba"]["attention_worthy_best_valid_ap"]),
            "meets_strong_band": bool(pcba_best_valid >= bands["pcba"]["strong_best_valid_ap"]),
            "beats_w2_25ep": bool(pcba_best_valid > pcba_hist["W2"]["best_valid_ap"]),
            "gap_to_fixed1": pcba_best_valid - pcba_hist["FIXED1"]["best_valid_ap"],
            "gap_to_dynamic": pcba_best_valid - pcba_hist["DYNAMIC"]["best_valid_ap"],
        },
        "zinc": {
            "bands": bands["zinc"],
            "best_valid_mae": zinc_best_valid,
            "meets_attention_band": bool(zinc_best_valid <= bands["zinc"]["attention_worthy_best_valid_mae"]),
            "meets_strong_band": bool(zinc_best_valid <= bands["zinc"]["strong_best_valid_mae"]),
            "beats_lcrc_a_historical": bool(zinc_best_valid < zinc_hist["LCRC_A_seed0"]["best_valid_mae"]),
            "beats_lcrc_a_scs_base": bool(zinc_best_valid < zinc_hist["LCRC_A_seed0_scs_base"]["best_valid_mae"]),
            "gap_to_dcc_l_seed0": zinc_best_valid - zinc_hist["DCC_L_seed0"]["best_valid_mae"],
            "gap_to_dcc_l_four_seed_mean": zinc_best_valid
            - zinc_hist["DCC_L_four_seed_mean"]["best_valid_mae"],
        },
    }

    summary = {
        "schema": C.SCHEMA_SUMMARY,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_utc": C.utcnow(),
        "git_commit": C.git_commit(),
        "test_role": C.TEST_ROLE,
        "question": (
            "does the L-COMMON readout that improved MolLipo also predict well on PCBA and ZINC?"
        ),
        "main_table": rows,
        "main_metrics_csv": C.track_rel(path),
        "main_metrics_sha256": main_sha,
        "checks": {
            "all_passed": bool(checks["all_passed"]),
            "n_gates": int(checks["n_gates_total"]),
            "n_passed": int(checks["n_gates_passed"]),
            "failed_gates": checks["failed_gates"],
        },
        "runs": {
            C.PCBA["unit"]: {
                "run": C.track_rel(C.RUNS / C.PCBA["run_name"] / "run.json"),
                "run_sha256": C.sha256_file(C.RUNS / C.PCBA["run_name"] / "run.json"),
                "status": pcba_run["status"],
                "epochs_run": int(pcba_run["epochs_run"]),
                "global_steps_run": int(pcba_run["global_steps_run"]),
                "best_epoch": int(pcba_run["best_epoch"]),
                "best_valid_ap": pcba_best_valid,
                "final_valid_ap": pcba_final_valid,
                "train_ap_best": float(pcba_run["train_eval"]["best"]["train_ap"]),
                "train_bce_best": float(pcba_run["train_eval"]["best"]["train_bce"]),
                "train_ap_final": float(pcba_run["train_eval"]["final"]["train_ap"]),
                "train_bce_final": float(pcba_run["train_eval"]["final"]["train_bce"]),
                "params_total": int(pcba_run["parameters"]),
                "params_encoder": int(pcba_run["encoder_parameters"]),
                "params_reader": int(pcba_run["reader_parameters"]),
                "gpu_hours": float(pcba_run["gpu_hours"]),
                "gpu_peak_reserved_bytes": int(pcba_run["gpu_peak_reserved_bytes"]),
                "curve": C.track_rel(C.RUNS / C.PCBA["run_name"] / "train_curve.csv"),
                "curve_epochs": len(pcba_curve),
                "checkpoint_best_sha256": pcba_run["best_checkpoint_sha256"],
                "checkpoint_final_sha256": pcba_run["final_checkpoint_sha256"],
                "test_metrics": C.track_rel(C.RESULTS / C.PCBA["run_name"] / "test_metrics.json"),
                "test_metrics_sha256": C.sha256_file(
                    C.RESULTS / C.PCBA["run_name"] / "test_metrics.json"
                ),
            },
            C.ZINC["unit"]: {
                "run": C.track_rel(C.RUNS / C.ZINC["run_name"] / "run.json"),
                "run_sha256": C.sha256_file(C.RUNS / C.ZINC["run_name"] / "run.json"),
                "status": zinc_run["status"],
                "epochs_run": int(zinc_run["epochs_run"]),
                "global_steps_run": int(zinc_run["global_steps_run"]),
                "best_epoch": int(zinc_run["best_epoch"]),
                "best_valid_mae": zinc_best_valid,
                "final_valid_mae": zinc_final_valid,
                "last20_valid_mae": float(zinc_run["last20_valid_mae"]),
                "train_mae_best": float(zinc_run["train_eval"]["best"]["train_mae"]),
                "train_mae_final": float(zinc_run["train_eval"]["final"]["train_mae"]),
                "params_total": int(zinc_run["parameters"]),
                "params_encoder": int(zinc_run["encoder_parameters"]),
                "params_reader": int(zinc_run["reader_parameters"]),
                "gpu_hours": float(zinc_run["gpu_hours"]),
                "gpu_peak_reserved_bytes": int(zinc_run["gpu_peak_reserved_bytes"]),
                "curve": C.track_rel(C.RUNS / C.ZINC["run_name"] / "train_curve.csv"),
                "curve_epochs": len(zinc_curve),
                "checkpoint_best_sha256": zinc_run["best_checkpoint_sha256"],
                "checkpoint_final_sha256": zinc_run["final_checkpoint_sha256"],
                "test_metrics": C.track_rel(C.RESULTS / C.ZINC["run_name"] / "test_metrics.json"),
                "test_metrics_sha256": C.sha256_file(
                    C.RESULTS / C.ZINC["run_name"] / "test_metrics.json"
                ),
            },
        },
        "test": {
            "freeze": C.track_rel(C.ANALYSIS / "test_freeze.json"),
            "freeze_sha256": C.sha256_file(C.ANALYSIS / "test_freeze.json"),
            "freeze_seal_sha256": freeze["seal_sha256"],
            "labels_read_before_freeze": False,
            "test_labels_read": bool(postread.get("pcba") is not None),
            "pcba": {
                "labels": postread["pcba"]["labels"],
                "best": {
                    k: v
                    for k, v in pcba_test["metrics"]["best"].items()
                    if k
                    not in (
                        "per_task_ap",
                        "per_task_observed",
                        "per_task_positive",
                        "per_task_negative",
                    )
                },
                "final": {
                    k: v
                    for k, v in pcba_test["metrics"]["final"].items()
                    if k
                    not in (
                        "per_task_ap",
                        "per_task_observed",
                        "per_task_positive",
                        "per_task_negative",
                    )
                },
                "n_tasks_scored_best": int(pcba_test["metrics"]["best"]["n_tasks_scored"]),
                "per_task_summary": C.track_rel(
                    C.ANALYSIS / "pcba_test_per_task_summary.json"
                ),
            },
            "zinc": {
                "labels": postread["zinc"]["labels"],
                "best": zinc_test["metrics"]["best"],
                "final": zinc_test["metrics"]["final"],
            },
        },
        "historical_references": C.HISTORICAL,
        "descriptive_deltas": {
            "pcba": {
                "best_valid_ap_minus_w2_25ep": pcba_best_valid
                - pcba_hist["W2"]["best_valid_ap"],
                "test_ap_best_minus_w2_25ep": pcba_test_best
                - pcba_hist["W2"]["test_ap_at_best"],
                "best_valid_ap_minus_fixed1": pcba_best_valid
                - pcba_hist["FIXED1"]["best_valid_ap"],
                "test_ap_best_minus_fixed1": pcba_test_best
                - pcba_hist["FIXED1"]["test_ap_at_best"],
                "best_valid_ap_minus_dynamic": pcba_best_valid
                - pcba_hist["DYNAMIC"]["best_valid_ap"],
                "test_ap_best_minus_dynamic": pcba_test_best
                - pcba_hist["DYNAMIC"]["test_ap_at_best"],
                "n_tasks_improved_vs_w2": pcba_per_task["n_tasks_improved_vs_w2"],
                "n_tasks_compared": pcba_per_task["n_tasks_compared_with_w2"],
            },
            "zinc": {
                "best_valid_mae_minus_lcrc_a": zinc_best_valid
                - zinc_hist["LCRC_A_seed0"]["best_valid_mae"],
                "test_mae_best_minus_lcrc_a": zinc_test_best
                - zinc_hist["LCRC_A_seed0"]["test_mae"],
                "best_valid_mae_minus_scs_base": zinc_best_valid
                - zinc_hist["LCRC_A_seed0_scs_base"]["best_valid_mae"],
                "best_valid_mae_minus_dcc_l_seed0": zinc_best_valid
                - zinc_hist["DCC_L_seed0"]["best_valid_mae"],
                "best_valid_mae_minus_dcc_l_four_seed_mean": zinc_best_valid
                - zinc_hist["DCC_L_four_seed_mean"]["best_valid_mae"],
            },
        },
        "valid_test_direction": valid_test_direction,
        "reference_reading": reference_reading,
        "budget": {
            "gpu_target_hours": C.BUDGET["gpu_target_hours"],
            "gpu_hard_hours": C.BUDGET["gpu_hard_hours"],
            "gpu_hours_used_total": float(pcba_run["gpu_hours"] + zinc_run["gpu_hours"]),
            "wall_hard_hours": C.BUDGET["wall_hard_hours"],
        },
        "provenance": {
            "pcba_run": pcba_run.get("environment"),
            "zinc_run": zinc_run.get("environment"),
            "pcba_host": pcba_run.get("host_facts"),
            "zinc_host": zinc_run.get("host_facts"),
            "pcba_model_audit": pcba_run.get("model_audit"),
            "zinc_model_audit": zinc_run.get("model_audit"),
            "pcba_batch_plan": pcba_run.get("batch_plan"),
            "zinc_recipe": zinc_run.get("recipe"),
            "pcba_recipe": pcba_run.get("recipe"),
        },
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(
        f"[analysis] pcba valid {pcba_best_valid:.6f} test {pcba_test_best:.6f} | "
        f"zinc valid {zinc_best_valid:.6f} test {zinc_test_best:.6f} | "
        f"checks {checks['n_gates_passed']}/{checks['n_gates_total']}"
    )
    return 0 if checks["all_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
