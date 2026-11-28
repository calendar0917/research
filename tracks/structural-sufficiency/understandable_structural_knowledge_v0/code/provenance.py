"""Provenance record: code, assets, runs, seeds, environment, timing."""

from __future__ import annotations

import json
import subprocess
import time

import usk_common as K

T0 = "2026-11-28T15:57:00Z"


def main() -> None:
    import compute_accounting as C

    code = sorted((K.CODE).glob("*.py"))
    assets = {}
    for name, path in (("hiv_bundle", K.HIV_BUNDLE), ("hiv_scaffolds", K.HIV_SCAFFOLDS),
                       ("structure_registry_coarse",
                        K.SGA / "analysis/registry_v1/structure_registry_coarse_v1.csv"),
                       ("structure_registry_full",
                        K.SGA / "analysis/registry_v1/structure_registry_full_v1.csv"),
                       ("msds_enum", K.MSDS / "code/msds_enum.py"),
                       ("historical_add_nn", K.SFL_MODELS / "H-NN-ADD_best.pt")):
        assets[name] = {"path": K.rel(path), "sha256": K.sha256_file(path)}
    data = {}
    for f in sorted((K.DATA).glob("*.npz")):
        data[f.name] = {"sha256": K.sha256_file(f), "bytes": f.stat().st_size}
    jobs = []
    try:
        out = subprocess.run(["rr", "jobs", "--json"], capture_output=True, text=True,
                             cwd=str(K.ROUND.parents[2]))
        for j in json.loads(out.stdout).get("jobs", []):
            if not j["experiment"].startswith("usk-"):
                continue
            jobs.append({"experiment": j["experiment"], "run_id": j["run_id"],
                         "state": j["state"], "pool": j.get("pool"),
                         "commit": j.get("commit"), "started_at": j.get("started_at"),
                         "completed_at": j.get("completed_at"),
                         "cuda_visible_devices": j.get("cuda_visible_devices"),
                         "gpu_names": j.get("gpu_names"),
                         "regime_trace": j.get("regime_trace")})
    except Exception as exc:  # pragma: no cover
        jobs = [{"error": str(exc)}]
    comp = K.read_json(K.ANALYSIS / "compute.json") if (K.ANALYSIS / "compute.json").exists() else {}
    payload = {
        "round_id": K.ROUND_ID,
        "t0_utc": T0,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": K.git_state(),
        "seed": K.SEED,
        "environment": K.environment(),
        "code": {p.name: {"sha256": K.sha256_file(p)} for p in code},
        "frozen_assets": assets,
        "derived_data": data,
        "runs": jobs,
        "a100_hours": comp.get("a100_hours_from_model_reports"),
        "execution_regime": {
            "driver": "550.163.01", "torch": "2.5.1+cu124",
            "cuda_visible_devices": "0/1 (res, one process per GPU; A-POINT shared GPU0)",
            "note": "torch/CUDA identical to the frozen SFL-v0 arms; the GINE backbone uses the "
                    "OGB AtomEncoder (no extra features) so the regime matches the historical "
                    "H-NN-ADD training environment apart from the GPU model",
        },
        "evidence_labels": {"train": "TRAIN", "valid": "VALID",
                            "internal_check": "INTERNAL_CHECK",
                            "test": "EXPOSED_DEVELOPMENT_TEST"},
        "predictions": sorted(str(p.relative_to(K.ROUND)) for d in ("models", "diag",
                                                                    "interventions")
                              for p in (K.RUNS / d).glob("*_predictions.npz")),
        "checkpoints": sorted(str(p.relative_to(K.ROUND)) for d in ("models", "diag",
                                                                    "interventions")
                              for p in list((K.RUNS / d).glob("*.pt"))
                              + list((K.RUNS / d).glob("*.json"))),
    }
    K.write_json(K.ANALYSIS / "provenance.json", payload)
    print(f"[provenance] code={len(code)} assets={len(assets)} runs={len(jobs)}")


if __name__ == "__main__":
    main()
