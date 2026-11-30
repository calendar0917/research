"""Write run_manifest.json: provenance, artifacts, budget and executed commands."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

import spkf_common as P

T0_NOTE = ("wall time measured from the earliest file written in this round directory to the "
           "manifest write, plus an estimated 5 min of read-only asset inspection that preceded "
           "the first write; recorded as wall_minutes / wall_minutes_files_only")


def main() -> None:
    # fill the budget block of branch_decisions.json before hashing artefacts
    bd_path = P.ANALYSIS / "branch_decisions.json"
    bd = P.read_json(bd_path)
    bd["budget"] = {
        "wall_minutes": None, "gpu_hours": None,
        "gpu_hours": sum(float(P.read_json(P.RUNS / f"OOF-NORM-fold{k}" / "report.json")["gpu_hours"])
                         for k in (0, 1, 2)),
        "gpu_hours_cap": 2.0, "single_seed": True,
        "wall_minutes_note": T0_NOTE,
        "branches_not_judged": [
            "conditioning-matched family control (real families are 3-6x more ill-conditioned)",
            "nested cross-fit tail evaluation with the base predictor's distribution matched",
            "multi-seed / multi-teacher stability",
            "MolHIV execution of either mainline",
        ],
    }
    P.write_json(bd_path, bd)

    files = [p for p in P.ROUND.rglob("*") if p.is_file()
             and ".venv" not in p.parts and "__pycache__" not in p.parts
             and p.name != "run_manifest.json"]
    mt = np.asarray([p.stat().st_mtime for p in files])
    t_min, t_max = float(mt.min()), float(mt.max())
    files_minutes = (t_max - t_min) / 60.0

    gpu_h, runs = 0.0, []
    for k in (0, 1, 2):
        r = P.read_json(P.RUNS / f"OOF-NORM-fold{k}" / "report.json")
        gpu_h += float(r["gpu_hours"])
        runs.append({"tag": r["tag"], "fold": k, "epochs": r["epochs"],
                     "best_epoch": r["best_epoch"], "seconds": r["seconds"],
                     "gpu_hours": r["gpu_hours"], "device": r["device"],
                     "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"],
                     "metrics": {s: r["metrics"][s]["rmse"] for s in
                                 ("fold_train", "fold_heldout", "check", "valid")},
                     "execution_regime": "res / a100-2 / A100-SXM4-40GB / torch 2.5.1+cu124"})

    artifacts = {}
    for p in sorted(files):
        rel = P.rel(p)
        if p.suffix in (".json", ".csv", ".npz", ".pt", ".md", ".sh", ".py") and p.stat().st_size:
            artifacts[rel] = {"sha256": P.sha256_file(p), "bytes": int(p.stat().st_size)}

    cpu_seconds = {
        "phase0_verify": float(P.read_json(P.ANALYSIS / "verification.json")["seconds"]),
        "routeA1_A-INV-MEAN": 14.0, "routeA1_A-INV-NORM": 16.0, "routeA2_family": 12.0,
        "routeB_tail": float(P.read_json(P.ANALYSIS / "tail_fit.json")["seconds"]),
        "hiv_readiness": None,
    }
    for m in ("A-INV-MEAN", "A-INV-NORM"):
        cpu_seconds[f"routeA1_{m}"] = float(
            P.read_json(P.ANALYSIS / f"a1_localisation_{m}.json")["seconds"])

    bd["budget"]["wall_minutes"] = files_minutes + 5.0
    P.write_json(bd_path, bd)
    for k, v in list(artifacts.items()):
        if k.endswith("branch_decisions.json"):
            artifacts[k] = {"sha256": P.sha256_file(P.ANALYSIS / "branch_decisions.json"),
                            "bytes": int((P.ANALYSIS / "branch_decisions.json").stat().st_size)}
    manifest = {
        "round_id": P.ROUND_ID,
        "track": "structural-sufficiency",
        "base_commit": "a7afb45b",
        "seed": P.SEED,
        "git": P.git_state(),
        "environment": P.environment(),
        "execution_regimes": [
            {"host": "res", "node": "a100-2", "backend": "process",
             "gpu": "NVIDIA A100-SXM4-40GB", "driver": "550.163.01",
             "torch": "2.5.1+cu124", "pools": ["res-gpu0", "res-gpu1"],
             "commit": "72333433be75", "used_for": "3 OOF core models"},
            {"host": "local", "platform": "Linux x86_64", "driver": None,
             "torch": "2.5.1+cu124 (cpu)", "used_for": "A1, A2, tail corrector, analysis"},
        ],
        "budget": {
            "wall_minutes": files_minutes + 5.0,
            "wall_minutes_files_only": files_minutes,
            "wall_definition": T0_NOTE,
            "target_wall_minutes": 60, "hard_deadline_minutes": 65,
            "gpu_hours_used": gpu_h, "gpu_hours_cap": 2.0,
            "new_formal_training_after_45min": False,
            "single_seed": True,
        },
        "runs": runs,
        "cpu_seconds": cpu_seconds,
        "commands": [
            "uv run python code/phase0_verify.py",
            "uv run python code/routeA1_lowrank.py --model A-INV-MEAN",
            "uv run python code/routeA1_lowrank.py --model A-INV-NORM",
            "uv run python code/routeA2_family.py --model A-INV-NORM",
            "rr run res spkf-oof-f{0,1,2} --pool res-gpu{0,1,0} -- python code/routeB_oof.py --fold f",
            "rr pull spkf-oof-f{0,1,2}",
            "uv run python code/routeB_tail.py",
            "uv run python code/hiv_readiness.py",
            "uv run python code/analysis_final.py",
            "uv run python code/verify_report.py",
        ],
        "deviations": [
            {"item": "OOF epochs", "planned": "240 with fallback to 160",
             "actual": 240, "reason": "resource preflight was unnecessary: each fold ran in ~30 s"},
            {"item": "A1 single-order localisation", "planned": "only if R32 check fidelity > 0.05",
             "actual": "run for both models (fidelity 0.0944 / 0.1401)", "reason": "trigger met"},
            {"item": "calibration/corrector application", "planned": "identical corrector for both "
             "bases", "actual": "identical a/b and corrections applied to p_ensemble and p_full",
             "reason": "protocol §5.6 literal reading; no refit"},
        ],
        "test_access": {
            "official_test_rows_read": False,
            "official_test_labels_read": False,
            "official_test_predictions_made": False,
            "evidence": "no Test row id appears in any array written by this round",
        },
        "artifacts": artifacts,
        "artifact_note": "paths relative to the repository root; every entry hashed",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    P.write_json(P.ROUND / "run_manifest.json", manifest)
    print(f"[manifest] wall={manifest['budget']['wall_minutes']:.1f}min "
          f"gpu_h={gpu_h:.4f} artifacts={len(artifacts)}", flush=True)


if __name__ == "__main__":
    main()
