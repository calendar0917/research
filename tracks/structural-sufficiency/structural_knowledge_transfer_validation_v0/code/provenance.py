"""Provenance: assets, environment, run time, resource notes and declared deviations."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else float("nan")


def self_clock(path: Path) -> float | None:
    try:
        return float(json.loads(path.read_text()).get("wall_clock_seconds"))
    except Exception:
        return None


def main() -> None:
    t0 = time.perf_counter()
    art = K.ANALYSIS
    phases = [
        ("phase0_verify", art / "verification.json"),
        ("phaseA_semantics", art / "semantic_graph_statistics.json"),
        ("phaseA_null_design", art / "semantic_null_verification.json"),
        ("phaseC_main", K.RUNS / "model_meta.json"),
        ("phaseD_transfer", art / "paired_contrasts.json"),
        ("phaseE_cases", art / "structural_cases.json"),
        ("figures", art / "figures" / "fig3_transfer_gain.png"),
    ]
    frozen_mtime = mtime(K.CONFIGS / "frozen.json")
    out: dict = {
        "round_id": K.ROUND_ID, "seed": K.SEED,
        "predecessor": K.FROZEN["predecessor"],
        "predecessor_commit": K.FROZEN["predecessor_commit"],
        "protocol_written_before_first_fit": True,
        "config_mtime_vs_first_artifact_seconds": None,
        "git": K.git_state(),
        "environment": K.environment(),
        "execution_regime": {
            "device": "local CPU only",
            "blas_threads": int(os.environ.get("OMP_NUM_THREADS", "8")),
            "gpu_hours": 0.0, "remote_jobs": 0, "neural_networks": 0,
            "oom": False,
            "largest_dense_objects": {
                "input design": "4200 x 1529 float64 (~51 MB)",
                "fold train kernels": "1773 x 1773 float64 (~25 MB) plus one eigenvector matrix",
                "full D_fit kernels": "2659 x 2659 float64 (~56 MB) plus one eigenvector matrix",
                "shared FULL kernel": "accumulated group by group (largest group 459 types), no 2659 x 5580 dense design is materialised",
                "cross kernels": "3780 x 2659 float64 (~80 MB), released per arm",
            },
        },
        "assets": {},
        "phases": {},
        "counts": {
            "new_neural_networks": 0, "new_gine": 0, "new_structure_columns": 0,
            "new_molecular_descriptors": 0, "new_datasets": 0, "new_structural_vocabulary": 0,
            "canonicalisations": int(3609 + 2564 + 1116),
            "ridge_solves_fold": 7 * 3 * 2 * len(K.DF_GRID),
            "ridge_solves_full": 7 * 2 + 7 * 2 * 2,
            "kernel_factorisations": 7 * 3 + 7 + 3,
            "permutations": 3 * 3,
            "bootstraps": 1,
        },
        "deviations_and_notes": [
            "Phase-0 and delivery gates are recomputations; no label or split was changed.",
            "No Test label is loaded or evaluated; predictions are produced only for D_fit, "
            "D_check and official Valid rows.",
            "The semantic matrices P/M/S are defined on the frozen D_fit vocabulary, i.e. a "
            "label-free structural transductive preprocessing step (disclosed).",
            "df selection uses only the 3 frozen scaffold folds inside D_fit; because the "
            "selection margins between arms are small, the pre-registered fixed df=600 "
            "coordinate is reported alongside the primary CV-selected results.",
            "The COLD analysis is supplemented by a pre-declared RARE ablation: D_fit "
            "requires >=3 scaffolds per FULL type, so only 0/1/2 COLD types can exist per "
            "fold (declared in PROTOCOL §6 before any fit).",
            "Case 2 of Phase G requires held-out presence and prioritises held-out coverage "
            "when selecting the recipient; coverage is a label-free property of the case, "
            "not a model result.",
            "The random permutations preserve the support and topology cells and the real "
            "d_s; they destroy the semantic relations (real-neighbour retention ~6%) but "
            "change the FULL molecule kernel only partially (relative Frobenius 0.18-0.24), "
            "which limits the power of the random control.",
        ],
    }
    for rel, path in (
        ("check_design", K.USK / "data" / "lipo_design_cf_fitvocab_v1.npz"),
        ("internal_splits", K.USK / "data" / "internal_splits.npz"),
        ("semantics", K.RUNS / "semantics.npz"),
        ("semantic_descriptor_index", K.RUNS / "semantic_descriptor_index.json"),
        ("canonical_key_identity", K.RUNS / "canonical_key_identity.json"),
        ("support_and_folds", K.RUNS / "support_and_folds.npz"),
        ("permutations", K.RUNS / "permutations.npz"),
        ("full_basis", K.RUNS / "full_basis.npz"),
        ("full_support", K.RUNS / "full_support.npz"),
        ("predictions", K.RUNS / "predictions.npz"),
        ("solutions", K.RUNS / "solutions.npz"),
        ("cv_selection", K.RUNS / "cv_selection.json"),
        ("model_meta", K.RUNS / "model_meta.json"),
        ("cv_curves", art / "cv_curves.csv"),
        ("frozen_config", K.CONFIGS / "frozen.json"),
    ):
        out["assets"][rel] = {"path": K.rel(path), "exists": path.exists(),
                              "sha256": K.sha256_file(path) if path.exists() else None,
                              "bytes": int(path.stat().st_size) if path.exists() else None}
    for name, path in phases:
        rec = {"artifact": K.rel(path), "exists": path.exists(),
               "mtime_offset_s": round(mtime(path) - frozen_mtime, 1) if path.exists() else None}
        clk = self_clock(path) if path.suffix == ".json" else None
        if clk is not None:
            rec["self_reported_wall_clock_seconds"] = clk
        out["phases"][name] = rec
    first = min((mtime(path) for _, path in phases if path.exists()), default=float("nan"))
    out["config_mtime_vs_first_artifact_seconds"] = round(first - frozen_mtime, 1) if first == first else None
    out["frozen_config_written_before_any_fit"] = bool(first == first and frozen_mtime <= first)
    out["wall_clock_seconds_provenance_script"] = time.perf_counter() - t0
    K.write_json(art / "provenance.json", out)
    print("provenance written; config before first artifact:",
          out["frozen_config_written_before_any_fit"], "offset",
          out["config_mtime_vs_first_artifact_seconds"])


if __name__ == "__main__":
    main()
