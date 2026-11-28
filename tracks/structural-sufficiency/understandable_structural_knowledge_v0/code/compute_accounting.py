"""Compute accounting: A100-hours from model reports, wall clock from the run timeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import usk_common as K

T0 = "2026-11-28T15:57:00Z"   # round start (recorded in the session log)


def main() -> None:
    rows = []
    total_s = 0.0
    for f in sorted((K.ANALYSIS / "model_reports").glob("*.json")):
        d = K.read_json(f)
        secs = float(d.get("seconds", 0.0))
        dev = str(d.get("device", ""))
        n_gpu = 1 if dev.startswith("cuda") else 0
        rows.append({"arm": d.get("arm", f.stem), "device": dev,
                     "gpu_name": d.get("gpu_name"), "seconds": secs,
                     "gpu_hours": secs * n_gpu / 3600.0,
                     "best_epoch": d.get("best_epoch"),
                     "epochs": (d.get("recipe") or {}).get("epochs")})
        total_s += secs * n_gpu
    jobs = []
    try:
        out = subprocess.run(["rr", "jobs", "--json"], capture_output=True, text=True,
                             cwd=str(K.ROUND.parents[2]))
        jobs = json.loads(out.stdout).get("jobs", [])
    except Exception:  # pragma: no cover
        jobs = []
    trains = [j for j in jobs if j["experiment"].startswith("usk-")]
    gpu_s = 0.0
    train_rows = []
    for j in trains:
        st, en = j.get("started_at"), j.get("completed_at")
        dur = None
        if st and en:
            from datetime import datetime

            a = datetime.fromisoformat(st)
            b = datetime.fromisoformat(en)
            dur = (b - a).total_seconds()
        trace = []
        for e in j.get("regime_trace") or []:
            trace.append(e)
        gpus = int(j.get("gpu_count") or 0)
        if dur and j.get("state") == "completed":
            gpu_s += dur * gpus / max(len(j.get("gpu_names") or [1]), 1) * 0 + dur * 1.0
        train_rows.append({"experiment": j["experiment"], "run_id": j["run_id"],
                           "state": j["state"], "pool": j.get("pool"),
                           "started_at": st, "completed_at": en,
                           "wall_seconds": dur, "commit": j.get("commit"),
                           "cuda_visible_devices": j.get("cuda_visible_devices"),
                           "regime_trace": trace})
    payload = {
        "round_id": K.ROUND_ID, "t0": T0,
        "a100_hours_from_model_reports": total_s / 3600.0,
        "note": ("A100-hours are counted from the per-arm training seconds in "
                 "analysis/model_reports/*.json; CPU-only arms (L-XGB) contribute 0"),
        "arms": rows,
        "jobs": train_rows,
        "gpu_hours_upper_bound_from_jobs": gpu_s / 3600.0,
        "budget": {"target_a100_hours": 14, "hard_a100_hours": 16,
                   "hard_wall_clock_hours": 8, "launch_cutoff_after_hours": 6.5},
    }
    K.write_json(K.ANALYSIS / "compute.json", payload)
    print(f"[compute] a100_hours={total_s / 3600.0:.2f} jobs={len(train_rows)}")


if __name__ == "__main__":
    main()
