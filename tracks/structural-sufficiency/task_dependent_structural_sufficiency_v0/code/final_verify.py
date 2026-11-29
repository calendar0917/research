"""Delivery verification and provenance for TDSS-v0."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402

GATES: list[dict] = []


def _round_wall_seconds() -> float:
    from datetime import datetime

    start = datetime.fromisoformat("2026-11-29T14:33:00+08:00")
    return float((datetime.now(start.tzinfo) - start).total_seconds())


def gate(name: str, ok: bool, detail=None) -> None:
    GATES.append({"gate": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}", detail if detail is not None else "", flush=True)


def main() -> None:
    required = ["PROTOCOL.md", "configs/frozen.json", "REPORT.md", "NEXT_DIRECTION.md",
                "analysis/verification.json", "analysis/target_quantisation.json",
                "analysis/frozen_prediction_resolution.csv",
                "analysis/frozen_prediction_pair_resolution.csv",
                "analysis/main_metrics.csv", "analysis/common_metrics.csv",
                "analysis/precision_interactions.json", "analysis/local_resolution.json",
                "analysis/structural_cases.md"]
    for f in required:
        detail = {"sha256": C.sha256_file(C.ROUND / f)} if f != "analysis/verification.json" else {
            "note": "generated last; self-hash intentionally omitted"}
        gate(f"deliverable_exists:{f}", (C.ROUND / f).exists(), detail)
    gate("phase0_all_pass", json.loads((C.ANALYSIS / "verification.json").read_text())["all_pass"])
    gate("case_selection_frozen", (C.ANALYSIS / "case_selection.json").exists())

    arms = {}
    for arm in C.ARMS:
        d = C.RUNS / arm
        js = d / f"{arm}.json"
        ck = d / f"{arm}.pt"
        fc = d / f"{arm}_final.pt"
        pr = d / f"{arm}_predictions.npz"
        cv = d / f"{arm}_curve.csv"
        ok = all(p.exists() for p in (js, ck, fc, pr, cv))
        gate(f"arm_artifacts:{arm}", ok)
        if not ok:
            continue
        meta = json.loads(js.read_text())
        z = np.load(pr)
        arms[arm] = meta
        gate(f"arm_240_epochs:{arm}", len(meta["curve"]) == 240, {"epochs": len(meta["curve"])})
        gate(f"arm_input_1529:{arm}", meta["input_columns"] == 1529)
        gate(f"arm_fit_rows_hash:{arm}",
             meta["fit_rows_hash"] == C.hash_array(np.sort(C.rows()["fit"]).astype(np.int64)))
        gate(f"arm_checkpoint_sha:{arm}", C.sha256_file(ck) == meta["checkpoint"]["sha256"])
        gate(f"arm_final_checkpoint_sha:{arm}",
             C.sha256_file(fc) == meta["final_checkpoint"]["sha256"])
        gate(f"arm_predictions_sha:{arm}", C.sha256_file(pr) == meta["predictions"]["sha256"])
        pred = np.asarray(z["pred_all_best"], dtype=np.float64)
        final = np.asarray(z["pred_all_final"], dtype=np.float64)
        gate(f"arm_no_nan:{arm}", bool(np.isfinite(pred).all() and np.isfinite(final).all()),
             {"pred_min": float(pred.min()), "pred_max": float(pred.max())})
        valid_rmse = [r["valid_native_rmse"] for r in meta["curve"]]
        best_curve = int(np.argmin(valid_rmse)) + 1
        gate(f"arm_best_epoch_consistent:{arm}", best_curve == meta["best_epoch"],
             {"curve_argmin": best_curve, "recorded": meta["best_epoch"],
              "min": float(np.min(valid_rmse))})
        gate(f"arm_target:{arm}", z["target_kind"] == C.TARGET[arm])
        exp_params = {"A": 13762, "M": 212481, "G": 315009}[C.FAMILY[arm]]
        gate(f"arm_parameters:{arm}", meta["parameters"] == exp_params,
             {"parameters": meta["parameters"]})

    # within-family initialisation identity
    for fam in ("A", "M", "G"):
        hs = {arms[a].get("init_hash") or arms[a].get("init_hash_non_knot")
              for a in C.ARMS if C.FAMILY[a] == fam}
        gate(f"family_init_identical:{fam}", len(hs) == 1, {"hashes": list(hs)})

    # curves have expected fields and no missing valid rmse
    for arm, meta in arms.items():
        cv = meta["curve"]
        gate(f"arm_curve_valid_finite:{arm}",
             all(np.isfinite(r["valid_native_rmse"]) for r in cv))
        gate(f"arm_best_vs_final_present:{arm}",
             "best_metrics" in meta and "final_metrics" in meta)

    # figures
    figs = sorted(C.FIGURES.glob("tdss_fig*.png"))
    gate("four_figures", len(figs) == 4, {"files": [C.rel(f) for f in figs]})

    # provenance
    env = C.environment()
    training_threads = 8
    total_wall = float(sum(m["wall_clock_seconds"] for m in arms.values()))
    first_pass_wall = 1863.089708417072
    cumulative_training = first_pass_wall + total_wall
    cpu_core_hours = cumulative_training * training_threads / 3600.0
    prov = {
        "round_id": C.ROUND_ID,
        "git_head_at_verification_before_results_commit": C.git_state().get("commit"),
        "training_code_commit": "b6364f6c93c3c8af04a0a18c94822ed1283652bd",
        "execution_regime": {
            "planned": "res GPU0/GPU1 (A100), res-2 Slurm, 4 A100-h cap",
            "actual": "local CPU only; torch.set_num_threads(8)",
            "remote_ssh_status": "res: banner timeout / direct port timeout; res-2: pve-old DNS failure",
            "remote_jobs_launched": 0,
            "gpu_hours": 0.0,
            "cpu_core_hours_estimate": cpu_core_hours,
            "deviation_effect": ("all nine arms share one CPU regime; historical GPU checkpoints are "
                                 "used only as frozen references and are not treated as matched runs"),
            "artifact_rerun": {
                "reason": ("the first pass saved best-epoch checkpoints and both best/final predictions "
                           "but not final-epoch weights; a deterministic second pass persisted "
                           "<arm>_final.pt for every arm"),
                "arms": list(C.ARMS),
                "first_pass_wall_seconds": first_pass_wall,
                "second_pass_wall_seconds": total_wall,
                "determinism_checks": {
                    "A-Q2": "best/final predictions and all metrics identical",
                    "A-CONT": "best_epoch/best_valid_native_rmse/final metrics identical",
                },
            },
        },
        "environment": {**env, "training_torch_threads": training_threads,
                        "torch_threads_at_final_verification": env["torch_threads"]},
        "smoke": {"epochs": 2, "arms": ["A-CONT", "M-CONT", "G-CONT"],
                  "observed_epoch_seconds": {"ADD": [0.38, 0.10], "MLP": [0.03, 0.03],
                                             "GINE": [1.82, 1.75]},
                  "conclusion": "240-epoch budget feasible on local CPU; no remote GPU required"},
        "arms": {a: {"wall_clock_seconds": m["wall_clock_seconds"],
                     "parameters": m["parameters"], "checkpoint": m["checkpoint"],
                     "final_checkpoint": m["final_checkpoint"],
                     "predictions": m["predictions"], "init_hash": m.get("init_hash"),
                     "init_hash_non_knot": m.get("init_hash_non_knot"),
                     "fit_rows_hash": m["fit_rows_hash"], "best_epoch": m["best_epoch"],
                     "git": m.get("git")} for a, m in arms.items()},
        "total_wall_clock_seconds": total_wall,
        "hard_budget": {"wall_limit_seconds": 10800,
                        "round_start_estimate": "2026-11-29T14:33:00+08:00",
                        "wall_used_seconds": _round_wall_seconds(),
                        "first_pass_formal_training_seconds": first_pass_wall,
                        "artifact_rerun_seconds": total_wall,
                        "cumulative_training_seconds": cumulative_training,
                        "note": ("wall clock includes data audit, analysis, one formal training pass, "
                                 "and a deterministic artifact-repair pass for final-epoch weights")},
        "artifact_hashes": {},
    }
    for f in required:
        if f == "analysis/verification.json":
            continue  # self-referential: this file is written after provenance
        p = C.ROUND / f
        if p.exists():
            prov["artifact_hashes"][f] = C.sha256_file(p)
    C.write_json(C.ANALYSIS / "provenance.json", prov)

    gate("all_training_arms_9", len(arms) == 9, {"n": len(arms)})
    gate("gpu_hours_zero", prov["execution_regime"]["gpu_hours"] == 0.0,
         {"gpu_hours": prov["execution_regime"]["gpu_hours"]})
    gate("formal_training_wall_within_3h", cumulative_training < 10800,
         {"formal_training_wall_seconds": cumulative_training,
          "first_pass": first_pass_wall, "artifact_rerun": total_wall})
    gate("cpu_core_hours_reported", True,
         {"cpu_core_hours_estimate": cpu_core_hours, "note": "CPU core-hours are not the A100-h budget"})
    gate("provenance_written", (C.ANALYSIS / "provenance.json").exists(),
         {"sha256": C.sha256_file(C.ANALYSIS / "provenance.json")})
    payload = {"round_id": C.ROUND_ID, "all_pass": all(g["ok"] for g in GATES),
               "n_gates": len(GATES), "n_failed": sum(not g["ok"] for g in GATES),
               "delivery_gates": GATES, "provenance_sha256": C.sha256_file(C.ANALYSIS / "provenance.json")}
    # merge into verification.json without losing Phase-0 gates
    v = json.loads((C.ANALYSIS / "verification.json").read_text())
    v["delivery"] = payload
    C.write_json(C.ANALYSIS / "verification.json", v)
    print(f"delivery: {payload['n_gates'] - payload['n_failed']}/{payload['n_gates']} gates; "
          f"all_pass={payload['all_pass']}", flush=True)


if __name__ == "__main__":
    main()
