"""Assemble ``analysis/provenance.json`` and ``analysis/compute_ledger.json``.

Run **locally** after every GPU stage has been pulled: it reads the pulled run
records, the frozen analysis artefacts and the ``rr`` job metadata (through the
``rr`` CLI, which is the only sanctioned way to query remote state).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import sct_common as S


def rr_jobs() -> list[dict]:
    try:
        out = subprocess.run(["rr", "jobs", "--json"], capture_output=True, text=True, timeout=120)
        data = json.loads(out.stdout)
        if isinstance(data, dict):
            data = data.get("jobs", data.get("runs", []))
        return list(data)
    except Exception as exc:  # pragma: no cover - informational only
        return [{"error": repr(exc)}]


def _run_seconds(job: dict) -> float | None:
    for k in ("duration_seconds", "wall_seconds", "elapsed_seconds"):
        if job.get(k) is not None:
            return float(job[k])
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="*", default=["sct-v0-base", "sct-v0-gates", "sct-v0-cal", "sct-v0-arms"])
    a = ap.parse_args()
    jobs = rr_jobs()
    mine = [j for j in jobs if str(j.get("experiment", "")).startswith(tuple(a.experiments))]
    job_rows = []
    total = 0.0
    for j in mine:
        secs = _run_seconds(j)
        gh = (secs / 3600.0) if secs else None
        if gh:
            total += gh
        job_rows.append({k: j.get(k) for k in
                         ("experiment", "run_id", "host", "pool", "backend", "state", "node", "gpu",
                          "commit", "created", "started", "completed", "driver", "torch")}
                        | {"wall_seconds": secs, "gpu_hours": gh})
    base = S.read_json(S.RUNS / "base_LCRCA_s0" / "train.json") if (S.RUNS / "base_LCRCA_s0" / "train.json").exists() else {}
    inter = S.read_json(S.ANALYSIS / "intervention_stats.json") if (S.ANALYSIS / "intervention_stats.json").exists() else {}
    cal = S.read_json(S.ANALYSIS / "step_calibration.json") if (S.ANALYSIS / "step_calibration.json").exists() else {}

    prov = {
        "round": S.ROUND_ID,
        "git_commit": S.git_commit(),
        "assets_observed": S.OBSERVED,
        "asset_expected": {
            "keys_content": S.ZCT_KEYS_CONTENT, "support_content": S.ZCT_SUPPORT_CONTENT,
            "lcrc_train_content": S.LCRC_TRAIN_CONTENT, "ssl_state_hash": S.SSL_STATE_HASH,
            "norm_fingerprint": S.LCRC_NORM_FP,
        },
        "frozen_config_sha256": S.sha256_file(S.CONFIGS / "frozen.json"),
        "base": {k: base.get(k) for k in ("run", "status", "git_commit", "environment", "data",
                                          "model", "training", "gates", "artefacts", "cost")
                 if base.get(k) is not None},
        "calibration": {k: cal.get(k) for k in
                        ("verdict", "delta_grid", "grid", "grid_refine", "displacement_window",
                         "encoder_grad_norms", "encoder_grad_cosines", "complement_gradient",
                         "eta_same_gradient_coefficient", "first_step_finite_difference")
                        if cal and cal.get(k) is not None},
        "spaces": {k: {"status": v.get("status"), "delta": v.get("delta")}
                   for k, v in (cal.get("spaces") or {}).items()} if cal else {},
        "intervention": {"base_state_sha256": inter.get("base_state_sha256"),
                         "reader_state_sha256": inter.get("reader_state_sha256"),
                         "encoder_state_sha256": inter.get("encoder_state_sha256"),
                         "arms": {k: {"status": v.get("status"), "mode": v.get("mode"),
                                      "updated_space": v.get("updated_space"),
                                      "cumulative_path_length": v.get("cumulative_path_length"),
                                      "reader_frozen": v.get("reader_frozen")}
                                  for k, v in (inter.get("arms") or {}).items()}} if inter else {},
        "prediction_lock_sha256": (S.read_json(S.ANALYSIS / "prediction_lock.json").get("prediction_archive_sha256")
                                   if (S.ANALYSIS / "prediction_lock.json").exists() else None),
        "environment": S.environment(),
        "official_valid_test": {"official_valid_used": False, "official_test_used": False},
    }
    S.write_json(S.ANALYSIS / "provenance.json", prov)

    ledger = {
        "round": S.ROUND_ID,
        "budget": {"soft_gpu_hours": 0.7, "hard_gpu_hours": 1.0, "wall_clock_minutes": 90,
                   "gpus": 2, "host": "res"},
        "jobs": job_rows,
        "base_training_gpu_hours": base.get("cost", {}).get("gpu_hours"),
        "intervention_wall_seconds": sum(v.get("wall_seconds", 0.0)
                                         for v in (inter.get("arms") or {}).values()),
        "total_gpu_hours_from_rr": float(total),
        "note": ("wall time on an exclusive A100-SXM4-40GB; torch/CUDA/driver are recorded per run "
                 "and the regime is one machine, so the numbers are internally comparable only"),
    }
    S.write_json(S.ANALYSIS / "compute_ledger.json", ledger)
    S.log(f"[ledger] jobs={len(job_rows)} total_gpu_h={total:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
