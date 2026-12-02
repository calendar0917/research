"""Resource ledger: one entry per launched job, GPU-hours from measured wall time."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import skf_common as S
import skf_train as T

#: jobs that are not formal arms (timing / smoke / cancelled restarts), with the
#: GPU-hours they actually consumed (1 GPU each unless stated).
EXTRA = {
    "skf-timing-20261203-010403": {"purpose": "first timing (collate excluded)", "gpu_hours": 0.008},
    "skf-timing-20261203-010819": {"purpose": "first timing (collate excluded)", "gpu_hours": 0.008},
    "skf-timing2-20261203-011840": {"purpose": "corrected timing (collate included)", "gpu_hours": 0.010},
    "skf-gpu0a-20261203-011300": {"purpose": "cancelled 600-epoch launch (E-G reached epoch 90)",
                                  "gpu_hours": 0.17},
    "skf-base-20261203-010415": {"purpose": "cancelled BASE restart after the GLOBAL-group fix",
                                 "gpu_hours": 0.05},
    "skf-gpu1a-20261203-013251": {"purpose": "L-BASE attempt that aborted on the missing registry",
                                  "gpu_hours": 0.02},
    "skf-diag1-20261203-053047": {"purpose": "mechanism diagnostics, 5 INFER arms (H=400 ckpts)",
                                  "gpu_hours": 0.010},
    "skf-ext1-20261203-054418": {"purpose": "stage-C extension I-N 400->600 (GPU-hours already "
                                            "inside the I-N record)", "gpu_hours": 0.0},
    "skf-ext2-20261203-054909": {"purpose": "A13 extension I-RC 400->600 (GPU-hours already "
                                            "inside the I-RC record)", "gpu_hours": 0.0},
    "skf-diag2-20261203-062704": {"purpose": "mechanism diagnostics, I-N/I-RC at H=600",
                                  "gpu_hours": 0.006},
}


def rr_jobs() -> list[dict]:
    out = subprocess.run(["rr", "jobs", "--json"], capture_output=True, text=True).stdout
    return json.loads(out).get("jobs", [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    horizon = S.read_json(S.CONFIGS / "execution_plan.json")["chosen_H"]
    entries = []
    total = 0.0

    # formal ZINC arms
    for arm in T.ARMS:
        path = S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "train.json"
        if not path.exists():
            continue
        r = S.read_json(path)
        gh = float(r["wall_seconds"] / 3600.0)
        total += gh
        entries.append({"name": f"zinc-{arm}", "host": "res", "pool": "res-gpu0/1",
                        "gpus": 1, "wall_seconds": r["wall_seconds"], "gpu_hours": gh,
                        "epochs": r["epochs_completed"], "status": "completed",
                        "commit": S.env_summary().get("git_commit")})

    # MolLipo arms
    for p in sorted((S.RUNS).glob("lipo_*/train.json")):
        r = S.read_json(p)
        gh = float(r["wall_seconds"] / 3600.0)
        total += gh
        entries.append({"name": f"mollipo-{r['arm']}", "host": "res", "pool": "res-gpu0/1",
                        "gpus": 1, "wall_seconds": r["wall_seconds"], "gpu_hours": gh,
                        "epochs": r["epochs_completed"], "status": "completed"})

    for key, meta in EXTRA.items():
        total += float(meta["gpu_hours"])
        entries.append({"name": key, "host": "res", "pool": "res-gpu0/1", "gpus": 1,
                        "gpu_hours": float(meta["gpu_hours"]), "status": meta["purpose"]})

    # CPU-only prepare/gates job (no GPU-hours)
    entries.append({"name": "skf-prep-20261203-010236", "host": "res", "pool": "res-local",
                    "gpus": 0, "gpu_hours": 0.0,
                    "status": "registry rebuild + 17 CPU gates (hash-verified reproducible)"})

    ledger = {
        "protocol_id": S.PROTOCOL_ID,
        "T0_utc": "2026-12-02T16:32:00Z",
        "T0_host_time": "2026-12-03 00:32 +08:00",
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "budget_target_gpu_hours": 14.0,
        "budget_hard_cap_gpu_hours": 16.0,
        "phase_ab_cap_gpu_hours": 10.5,
        "entries": entries,
        "consumed_gpu_hours": float(total),
        "note": "one A100 per running process; GPU-hours = measured wall seconds / 3600. "
                "The host is shared with three unrelated Graph_mae jobs, so wall time includes "
                "contention; memory never exceeded ~2 GiB per device.",
    }
    out = Path(args.out) if args.out else (S.ANALYSIS / "resource_ledger.json")
    S.write_json(out, ledger)
    print(f"entries={len(entries)} total_gpu_hours={total:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
