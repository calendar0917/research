"""Entry point for the two formal arms (and the CPU prep/checks stages).

    python cbr_run.py prep                 # frozen-file + row identity record
    python cbr_run.py checks               # section-8 correctness checks
    python cbr_run.py timing --epochs 2    # budget precheck, recipe untouched
    python cbr_run.py arm --arm L-COMMON   # one formal arm, Train+Valid only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np  # noqa: E402

import cbr_common as C  # noqa: E402
import cbr_data as D  # noqa: E402
import cbr_models as M  # noqa: E402
import cbr_train as T  # noqa: E402

#: Frozen plan of the round (task brief section 7); a mismatch is an implementation bug.
EXPECTED_PLAN = {
    "epochs": 360,
    "batch_size": 128,
    "eval_batch_size": 256,
    "steps_per_epoch": 27,
    "total_steps": 9720,
    "warmup_steps": 135,
    "peak_lr": 1e-3,
    "min_lr": 1e-5,
    "weight_decay": 1e-5,
    "grad_clip": 5.0,
}


def _torch():
    import torch

    return torch


def _device(name: str | None) -> str:
    torch = _torch()
    if name:
        return name
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def assert_plan(plan: dict[str, Any]) -> None:
    for key, expected in EXPECTED_PLAN.items():
        actual = plan.get(key)
        if isinstance(expected, float):
            if actual is None or abs(float(actual) - expected) > 1e-15:
                raise RuntimeError(f"plan mismatch for {key}: {actual} != {expected}")
        elif int(actual) != int(expected):
            raise RuntimeError(f"plan mismatch for {key}: {actual} != {expected}")


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------


def stage_prep() -> dict[str, Any]:
    b = D.bundle()
    mods = D.modules()
    payload = b.payload
    sizes = {split: int(b.global_row_ids[split].size) for split in C.SPLITS}
    union = np.concatenate([b.global_row_ids[split] for split in C.SPLITS])
    labels = np.asarray(payload["labels"], dtype=np.float64)
    out = {
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "dataset": b.dataset,
        "split_sizes": sizes,
        "splits_used": list(C.SPLITS),
        "splits_available_in_cache": ["train", "valid", "test"],
        "test_accessed": False,
        "train_valid_disjoint": bool(np.intersect1d(b.global_row_ids["train"], b.global_row_ids["valid"]).size == 0),
        "train_valid_union_size": int(union.size),
        "n_rows_official_table": int(labels.size),
        "row_id_sha256": {split: C.sha256_array(b.global_row_ids[split]) for split in C.SPLITS},
        "target_sha256": {split: C.sha256_array(b.targets_raw[split]) for split in C.SPLITS},
        "frozen_files": b.frozen_files,
        "feature_spec": {"name": b.extra["spec_name"], "hash": b.extra["spec_hash"], "global_dim": int(b.spec.global_dim)},
        "norm_fingerprint": b.extra["norm_fingerprint"],
        "target_scaler": {k: b.scaler[k] for k in ("mean", "std", "n", "min", "max", "ddof", "fit_split")},
        "graph_cache_sha256": payload.get("cache_sha256"),
        "lipo_raw_sha256": b.lipo_raw.get("cache_sha256"),
        "n_atoms": {split: int(b.n_atoms[split].sum()) for split in C.SPLITS},
        "n_bonds": {split: int(np.asarray(b.caches[split]["bond_feat"]).shape[0]) for split in C.SPLITS},
        "graph_build_seconds": float(b.graph_build_seconds),
        "historical_reference": {name: C.HISTORICAL[name] for name in C.HISTORICAL},
        "historical_stage1_csv": str(C.HIST_STAGE1_CSV.relative_to(C.REPO)),
        "historical_csv_check": {
            name: {key: C.historical_row(name)[key] for key in
                   ("valid_rmse_raw", "selected_epoch", "final_valid_rmse_raw", "last20_valid_rmse_raw",
                    "train_rmse_raw", "n_parameters", "seconds_total")}
            for name in C.HISTORICAL
        },
        "plan": T.plan_report(int(sizes["train"]), C.EPOCHS),
        "budget": {"target_gpu_hours": C.BUDGET_TARGET_HOURS, "hard_gpu_hours": C.BUDGET_HARD_HOURS,
                   "wall_clock_hard_minutes": C.WALL_CLOCK_HARD_MINUTES},
        "environment": C.environment(),
        "git": C.git_state(),
        "code_hashes": C.code_hashes(),
        "generated_at": C.utcnow(),
    }
    assert_plan(out["plan"])
    D.assert_split("valid")  # smoke: the allowed split set is what it claims to be
    try:
        D.assert_split("test")
    except PermissionError:
        out["split_guard"] = "blocks 'test'"
    else:  # pragma: no cover
        raise RuntimeError("split guard does not block Official Test")
    C.write_json(C.ANALYSIS / "prepare.json", out)
    C.log(f"prep: {sizes} norm={out['norm_fingerprint'][:12]} test_accessed=False")
    return out


def stage_checks() -> dict[str, Any]:
    b = D.bundle()
    arms = M.build_arms(b)
    out = __import__("cbr_checks").run_all(b, arms)
    C.write_json(C.ANALYSIS / "checks.json", out)
    C.write_json(C.ANALYSIS / "checks_summary.json", {
        key: out[key]["pass"] for key in ("data", "models", "invariance", "witness_gx", "witness_lcrc")
    } | {"pass": out["pass"], "generated_at": out["generated_at"]})
    C.log(f"checks: {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(2)
    return out


def stage_timing(epochs: int, device_name: str | None) -> dict[str, Any]:
    b = D.bundle()
    arms = M.build_arms(b)
    device = _device(device_name)
    torch = _torch()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    out: dict[str, Any] = {"stage": "timing", "epochs": int(epochs), "device": device,
                           "plan": T.plan_report(C.EXPECTED_SPLIT_SIZES["train"], C.EPOCHS),
                           "recipe_modified": False, "epochs_compressed": False,
                           "note": "only the run length is truncated; schedule/optimizer/data are the frozen ones",
                           "environment": C.environment(), "git": C.git_state()}
    assert_plan(out["plan"])
    per_arm = {}
    for name in C.ARMS:
        out_dir = C.RESULTS / "_timing" / name.replace("-", "_")
        summary = T.run_trajectory(arm=name, b=b, model=arms[name], out_dir=out_dir, device=device,
                                   epochs=epochs, schedule_epochs=C.EPOCHS, stop_after_epochs=epochs,
                                   save=False, log_every=1)
        curves = summary["curves"]
        per_epoch = [float(row["epoch_seconds"]) for row in curves]
        per_arm[name] = {
            "epoch_seconds": per_epoch,
            "mean_epoch_seconds": float(np.mean(per_epoch)),
            "median_epoch_seconds": float(np.median(per_epoch)),
            "train_seconds_total": float(summary["train_seconds"]),
            "eval_seconds_total": float(summary["eval_seconds"]),
            "first_epoch_valid_rmse_raw": float(curves[0]["valid_rmse_raw"]),
            "extrapolated_seconds_360": float(np.mean(per_epoch) * C.EPOCHS + 20.0),
        }
    out["per_arm"] = per_arm
    worst = max(v["extrapolated_seconds_360"] for v in per_arm.values())
    out["extrapolated_seconds_both_arms_parallel"] = float(worst + 30.0)
    out["extrapolated_gpu_hours_both_arms"] = float(2.0 * (worst + 30.0) / 3600.0)
    out["within_target_budget"] = bool(out["extrapolated_gpu_hours_both_arms"] <= C.BUDGET_TARGET_HOURS)
    out["within_hard_budget"] = bool(out["extrapolated_gpu_hours_both_arms"] <= C.BUDGET_HARD_HOURS)
    out["within_wall_clock"] = bool(worst + 30.0 <= C.WALL_CLOCK_HARD_MINUTES * 60)
    out["generated_at"] = C.utcnow()
    C.write_json(C.ANALYSIS / "timing.json", out)
    C.log(f"timing: {out['extrapolated_gpu_hours_both_arms']:.3f} GPU-h both arms, "
          f"worst arm {worst:.1f}s")
    return out


def stage_arm(arm: str, epochs: int, device_name: str | None, stop_after: int | None) -> dict[str, Any]:
    if arm not in C.ARMS:
        raise SystemExit(f"unknown arm {arm}; expected one of {C.ARMS}")
    b = D.bundle()
    model = M.build_arms(b)[arm]
    device = _device(device_name)
    out_dir = C.RESULTS / arm.replace("-", "_")
    summary = T.run_trajectory(arm=arm, b=b, model=model, out_dir=out_dir, device=device,
                               epochs=epochs, schedule_epochs=C.EPOCHS,
                               stop_after_epochs=stop_after)
    assert_plan(summary["plan"])
    if summary["parameters"]["encoder_params"] != C.ENCODER_PARAMS[arm]:
        raise RuntimeError("encoder parameter count mismatch")
    if summary["parameters"]["reader_params"] != C.READER_PARAMS:
        raise RuntimeError("reader parameter count mismatch")
    C.log(f"{arm}: best valid {summary['best']['valid_rmse_raw']:.6f} @ {summary['best']['epoch']}, "
          f"final {summary['final']['valid_rmse_raw']:.6f}, {summary['gpu_hours']:.3f} GPU-h")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    sub.add_parser("checks")
    p_t = sub.add_parser("timing")
    p_t.add_argument("--epochs", type=int, default=2)
    p_t.add_argument("--device", default=None)
    p_a = sub.add_parser("arm")
    p_a.add_argument("--arm", required=True, choices=list(C.ARMS))
    p_a.add_argument("--epochs", type=int, default=C.EPOCHS)
    p_a.add_argument("--stop-after", type=int, default=None)
    p_a.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if args.cmd == "prep":
        stage_prep()
    elif args.cmd == "checks":
        stage_checks()
    elif args.cmd == "timing":
        stage_timing(args.epochs, args.device)
    elif args.cmd == "arm":
        stage_arm(args.arm, args.epochs, args.device, args.stop_after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
