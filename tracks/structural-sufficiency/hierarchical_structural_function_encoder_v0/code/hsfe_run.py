"""Entry point for ``hierarchical_structural_function_encoder_v0``.

    python hsfe_run.py prepare              # inherited inputs / identity record
    python hsfe_run.py checks               # pre-training correctness checks
    python hsfe_run.py timing [--epochs N]  # GPU budget precheck
    python hsfe_run.py unit --unit HSFE-s0 [--device cuda:0]
    python hsfe_run.py checkpoints          # post-training checkpoint checks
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

import hsfe_common as C  # noqa: E402
import hsfe_data as D  # noqa: E402
import hsfe_ego as E  # noqa: E402
import hsfe_models as M  # noqa: E402
import hsfe_train as T  # noqa: E402


def _torch():
    import torch

    return torch


def _device(name: str | None) -> str:
    torch = _torch()
    if name:
        return name
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _unit_dir(unit: str) -> Path:
    return C.RESULTS / unit.replace("-", "_")


def stage_prepare() -> dict[str, Any]:
    b = D.load_bundle()
    ego = E.ShellIndex.from_bundle(b)
    model = M.build_unit("HSFE-s0", b, ego_index=ego)
    out: dict[str, Any] = {
        "schema": C.SCHEMA_PREPARE,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "test_accessed": False,
        "isolated_cache": D.isolated_cache_manifest(),
        "inherited_constants": {
            "spec_hash": b.extra["spec_hash"],
            "norm_fingerprint": b.extra["norm_fingerprint"],
            "scaler": {k: b.scaler[k] for k in ("mean", "std", "n", "fit_split")},
        },
        "history": {name: {k: v for k, v in row.items() if k != "results_dir"}
                    for name, row in C.HISTORY.items()},
        "ego": E.shell_statistics(ego),
        "unit": {
            "name": "HSFE-s0",
            "seed": C.UNIT_SEED["HSFE-s0"],
            "init": M.init_report(model),
            "parameters": M.parameter_report(model),
        },
    }
    C.write_json(C.ANALYSIS / "prepare.json", out)
    C.log("prepare: identity record written")
    return out


def stage_checks() -> dict[str, Any]:
    import hsfe_checks as K

    return K.run_all()


def stage_checkpoints() -> dict[str, Any]:
    import hsfe_checks as K

    return K.check_checkpoints()


def _assert_init(model) -> dict[str, Any]:
    init = M.init_report(model)
    checks = {
        "content_encoder_state_sha256": C.HISTORICAL_CONTENT_SHA256,
        "new_module_state_sha256": C.NEW_MODULE_SHA256,
        "encoder_state_sha256": C.HSFE_ENCODER_SHA256,
        "readout_state_sha256": C.READER_SEED0_SHA256,
        "state_sha256": C.HSFE_FULL_SHA256,
    }
    for key, expected in checks.items():
        if init[key] != expected:
            raise SystemExit(f"HSFE-s0: {key} drifted from the frozen initial state")
    return init


def stage_unit(unit: str, device_name: str | None = None, epochs: int = C.EPOCHS,
               stop_after: int | None = None, save: bool = True,
               schedule_epochs: int | None = None) -> dict[str, Any]:
    if unit not in C.UNITS:
        raise SystemExit(f"unknown unit {unit!r}; expected one of {C.UNITS}")
    if C.sha256_file(C.ISOLATED_CACHE) != C.EXPECTED_ISOLATED_SHA256:
        raise SystemExit("isolated Train/Valid cache SHA-256 mismatch")
    device = _device(device_name)
    b = D.load_bundle()
    ego = E.ShellIndex.from_bundle(b)
    model = M.build_unit(unit, b, ego_index=ego)
    init = _assert_init(model)
    seed = C.UNIT_SEED[unit]
    C.log(f"{unit}: device={device} isolated={b.extra['isolated_cache_sha256'][:12]} "
          f"init={init['state_sha256'][:12]} seed={seed} ego={E.shell_statistics(ego)['train']}")
    summary = T.run_trajectory(
        unit=unit,
        b=b,
        model=model,
        out_dir=_unit_dir(unit),
        device=device,
        seed=seed,
        epochs=int(epochs),
        schedule_epochs=int(epochs if schedule_epochs is None else schedule_epochs),
        stop_after_epochs=stop_after,
        save=bool(save),
    )
    C.log(f"{unit}: best valid {summary['best']['valid_rmse_raw']:.6f} @ "
          f"{summary['best']['epoch']} final {summary['final']['valid_rmse_raw']:.6f} "
          f"gpu_hours={summary['gpu_hours']:.4f}")
    return summary


def stage_timing(unit: str = "HSFE-s0", epochs: int = 3) -> dict[str, Any]:
    """Budget precheck: truncated length only; frozen recipe and data."""
    if unit not in C.UNITS:
        raise SystemExit(f"unknown unit {unit!r}")
    out: dict[str, Any] = {
        "stage": "timing",
        "unit": unit,
        "epochs": int(epochs),
        "recipe_modified": False,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "test_accessed": False,
    }
    b = D.load_bundle()
    ego = E.ShellIndex.from_bundle(b)
    model = M.build_unit(unit, b, ego_index=ego)
    _assert_init(model)
    summary = T.run_trajectory(
        unit=unit, b=b, model=model, out_dir=C.ANALYSIS / f"timing_{unit}",
        device=_device(None), seed=C.UNIT_SEED[unit], epochs=int(epochs),
        schedule_epochs=C.EPOCHS, stop_after_epochs=int(epochs), save=False, log_every=1,
    )
    per_epoch = [float(row["epoch_seconds"]) for row in summary["curves"]]
    median = float(np.median(per_epoch)) if per_epoch else None
    out["per_unit"] = {
        "epoch_seconds": per_epoch,
        "train_seconds_total": float(summary["train_seconds"]),
        "eval_seconds_total": float(summary["eval_seconds"]),
        "median_epoch_seconds": median,
        "extrapolated_seconds_360": float(median * C.EPOCHS) if median else None,
        "first_epoch_valid_rmse_raw": summary["curves"][0]["valid_rmse_raw"] if summary["curves"] else None,
        "parameters": summary["parameters"],
    }
    seconds = out["per_unit"]["extrapolated_seconds_360"] or 0.0
    out["extrapolated_gpu_hours"] = seconds / 3600.0
    out["extrapolated_wall_clock_minutes"] = seconds / 60.0
    out["within_target_budget"] = bool(out["extrapolated_gpu_hours"] <= C.BUDGET_TARGET_HOURS)
    out["within_hard_budget"] = bool(out["extrapolated_gpu_hours"] <= C.BUDGET_HARD_HOURS)
    out["within_wall_clock_hard_limit"] = bool(
        out["extrapolated_wall_clock_minutes"] <= C.WALL_CLOCK_HARD_MINUTES
    )
    C.write_json(C.ANALYSIS / "timing.json", out)
    C.log(f"timing: extrapolated {out['extrapolated_gpu_hours']:.4f} A100-h "
          f"({out['extrapolated_wall_clock_minutes']:.1f} min) for {unit}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "checks", "unit", "checkpoints", "timing"))
    parser.add_argument("--unit", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--schedule-epochs", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        stage_prepare()
        return 0
    if args.stage == "checks":
        result = stage_checks()
        return 0 if result["pass"] else 1
    if args.stage == "checkpoints":
        result = stage_checkpoints()
        return 0 if result["pass"] else 1
    if args.stage == "timing":
        result = stage_timing(args.unit or "HSFE-s0", epochs=3 if args.epochs is None else args.epochs)
        return 0 if (result["within_hard_budget"] and result["within_wall_clock_hard_limit"]) else 1
    stage_unit(args.unit, args.device, C.EPOCHS if args.epochs is None else args.epochs,
               args.stop_after, not args.no_save, args.schedule_epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
