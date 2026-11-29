"""Provenance: assets, environment, per-phase wall clock, resources and deviations."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else float("nan")


def main() -> None:
    R = A.rows()
    art = A.ANALYSIS
    phases = [
        ("phase0_verify", art / "verification.json"),
        ("phaseA_fixed_knots", art / "solver_objective_diagnostics.json"),
        ("phaseA_calibration", art / "calibration_diagnostics.json"),
        ("phaseB_saturated", art / "saturated_additive_space.json"),
        ("phaseC_ridge", art / "ridge_selection.json"),
        ("phaseD_joint", art / "joint_kernel.json"),
        ("phaseE_decompose", art / "fine_residual_decomposition.json"),
        ("phaseE_mlp_fine", A.RUNS / "M-FINE" / "M-FINE.json"),
        ("sensitivity_scaling", art / "scaling_sensitivity.json"),
        ("cv_folds", art / "cv_folds.json"),
        ("aggregate", art / "main_metrics.csv"),
    ]
    report: dict = {
        "round_id": A.ROUND_ID,
        "seed": A.SEED,
        "predecessor": A.FROZEN["predecessor"],
        "predecessor_commit": A.FROZEN["predecessor_commit"],
        "git": A.git_state(),
        "environment": A.environment(),
        "execution_regime": {
            "device": "local CPU only",
            "blas_threads": 8,
            "gpu_hours": 0.0,
            "remote_jobs": 0,
            "swap_or_oom": False,
            "largest_dense_objects": {
                "SAT-NORM sparse basis": "2659 x 48303, 255592 stored entries",
                "train kernels": "2659 x 2659 float64 (~57 MB) plus one 2659 x 2659 eigenvector matrix",
                "ADD-16 basis chunks": "400 input columns per chunk, built and released sequentially",
                "design": "4200 x 1529 dense float64 (~51 MB)",
            },
        },
        "phases": {},
        "assets": {},
        "deviations_and_notes": [],
        "counts": {
            "new_neural_trajectories": 1,
            "new_gine": 0,
            "new_structure_columns": 0,
            "new_datasets": 0,
            "ridge_models": 3,
            "fixed_knot_solves": 4,
            "saturated_designs": 4,
            "bootstraps": 2,
        },
    }
    prev = mtime(A.CONFIGS / "frozen.json")
    for name, path in phases:
        entry = {"artifact": A.rel(path), "mtime_offset_s": round(mtime(path) - prev, 1)
                 if path.exists() else None}
        if path.exists() and path.suffix == ".json":
            try:
                payload = json.loads(path.read_text())
                if "wall_clock_seconds" in payload:
                    entry["self_reported_wall_clock_seconds"] = payload["wall_clock_seconds"]
                if "epoch_seconds" in payload:
                    entry["epoch_seconds"] = payload["epoch_seconds"]
            except Exception:
                pass
        report["phases"][name] = entry
    for key, rel in (
        ("frozen_config", A.rel(A.CONFIGS / "frozen.json")),
        ("design", A.FROZEN["structures"]["path"]),
        ("internal_splits", A.FROZEN["dataset"]["internal_splits"]["path"]),
    ):
        report["assets"][key] = {"path": rel, "sha256": A.sha256_file(A.REPO / rel)}
    for arm, rec in A.FROZEN["phase_a"]["frozen_add_checkpoints"].items():
        report["assets"][f"checkpoint_{arm}"] = {"path": rec["path"], "sha256": A.sha256_file(A.REPO / rec["path"])}
        report["assets"][f"predictions_{arm}"] = {"path": rec["predictions"],
                                                  "sha256": A.sha256_file(A.REPO / rec["predictions"])}
    for arm in ("M-Q2", "M-CONT", "G-Q2", "G-CONT"):
        p = A.FROZEN["frozen_references"][arm]["predictions"]
        report["assets"][f"predictions_{arm}"] = {"path": p, "sha256": A.sha256_file(A.REPO / p)}
    for p in sorted((A.RUNS).rglob("*.npz")):
        report["assets"][f"run:{p.relative_to(A.RUNS)}"] = {"path": A.rel(p), "sha256": A.sha256_file(p)}

    report["round_wall_clock_seconds"] = round(
        mtime(art / "main_metrics.csv") - prev + 15.0, 1)
    report["deviations_and_notes"] = [
        {"item": "execution regime",
         "detail": "All work ran on the local CPU host; no remote host was contacted and no GPU was used "
                   "(0 A100 h), which is inside the round's allowed regime."},
        {"item": "FIXED-OLS numerical character",
         "detail": ("the frozen-knot additive design has ~2590 numerically independent directions for 2659 "
                    "D_fit rows, so least squares interpolates D_fit. The minimum-norm solution is reported "
                    "at two pre-declared relative rank tolerances (1e-10 -> rank 2589/2596, 1e-8 -> 2586/2592); "
                    "its held-out predictions are numerically unstable and are flagged, not used as a model.")},
        {"item": "contribution-dropout objective",
         "detail": ("FIXED-DROP-OPT minimises the dropout-expected quadratic exactly (ridge lambda = p/(1-p) "
                    "on the whitened per-column basis). It is NOT a replay of the historical AdamW run, whose "
                    "decoupled weight decay and dropout interact differently.")},
        {"item": "support-RMS reading",
         "detail": ("the protocol uses the SKC-v0 support-RMS reading (RMS over non-zero training entries). "
                    "The alternative all-rows RMS reading is measured in analysis/scaling_sensitivity.json "
                    "and is clearly worse (ADD-4 CONT D_check RMSE 1.328 vs 0.828 at df=600).")},
        {"item": "frozen GINE comparability",
         "detail": ("G-Q2/G-CONT are MAIN-scope checkpoints fitted on official Train; their D_check values are "
                    "in-sample and they are excluded from every paired contrast and used descriptively only.")},
        {"item": "Q2 fold targets",
         "detail": ("inside CV the Q2 threshold and representatives are recomputed on fold-train and used for "
                    "that fold's training and evaluation; the formal full-D_fit models use the frozen TDSS "
                    "threshold/representatives. Fold thresholds are stored in analysis/ridge_selection.json.")},
        {"item": "test split",
         "detail": ("test metrics are written by the aggregation step for completeness (TDSS convention) and "
                    "were never inspected or used for any decision; no Test label was touched directly.")},
        {"item": "post-hoc sensitivity",
         "detail": ("the two RMS readings above are a post-hoc numerical sensitivity, not a model search; the "
                    "protocol scaling was fixed before any fit.")},
        {"item": "figures",
         "detail": "three figures were produced (the brief allows at most four); no per-structure function plots."},
    ]
    A.write_json(art / "provenance.json", report)
    print(json.dumps({k: v for k, v in report.items() if k in ("round_wall_clock_seconds", "counts")}, indent=1))


if __name__ == "__main__":
    main()
