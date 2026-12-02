"""Entry point for the confirmation round.

    python crc_run.py prepare            # isolated cache crosscheck record
    python crc_run.py checks             # section-3/4/5 correctness checks
    python crc_run.py unit --unit L-native-s1   # one formal unit (Train+Valid only)
    python crc_run.py checkpoints        # post-training checkpoint isolation checks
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

import crc_common as C  # noqa: E402
import crc_data as D  # noqa: E402
import crc_models as M  # noqa: E402
import crc_train as T  # noqa: E402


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


def stage_checks() -> dict[str, Any]:
    import crc_checks as K

    return K.run_all()


def stage_checkpoints() -> dict[str, Any]:
    import crc_checks as K

    return K.check_checkpoints()


def stage_unit(unit: str, device_name: str | None = None, epochs: int = C.EPOCHS,
               stop_after: int | None = None, save: bool = True, schedule_epochs: int | None = None) -> dict[str, Any]:
    if unit not in C.UNITS:
        raise SystemExit(f"unknown unit {unit!r}; expected one of {C.UNITS}")
    device = _device(device_name)
    b = D.load_bundle()
    model = M.build_unit(unit, b)
    seed = C.UNIT_SEED[unit]
    # runtime guards: the isolated input and the frozen initial state
    init = M.init_report(model)
    if unit == "GX-COMMON-FIXED-s0":
        if init.get("encoder_state_sha256") != C.FROZEN_INIT["gx_encoder_seed0"]:
            raise SystemExit(f"{unit}: encoder initial state drifted from the frozen seed-0 state")
        if init.get("readout_state_sha256") != C.FROZEN_INIT["reader_seed0"]:
            raise SystemExit(f"{unit}: readout initial state drifted from the frozen seed-0 state")
    if unit in ("L-native-s1", "L-COMMON-s1") and init.get("encoder_state_sha256") is None:
        raise SystemExit(f"{unit}: encoder initial state missing")
    C.log(f"{unit}: device={device} isolated_cache={b.extra['isolated_cache_sha256'][:12]} "
          f"init={init.get('state_sha256', '')[:12]} seed={seed}")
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
    C.log(f"{unit}: best valid {summary['best']['valid_rmse_raw']:.6f} @ {summary['best']['epoch']} "
          f"final {summary['final']['valid_rmse_raw']:.6f} gpu_hours={summary['gpu_hours']:.4f}")
    return summary


def stage_timing(units: list[str], epochs: int = 2) -> dict[str, Any]:
    """Budget precheck: truncated length only, frozen recipe and data."""
    out: dict[str, Any] = {"stage": "timing", "epochs": int(epochs), "recipe_modified": False,
                           "per_unit": {}, "generated_at": C.utcnow(), "git": C.git_state(),
                           "environment": C.environment(), "test_accessed": False}
    b = D.load_bundle()
    for unit in units:
        model = M.build_unit(unit, b)
        summary = T.run_trajectory(unit=unit, b=b, model=model, out_dir=C.ANALYSIS / f"timing_{unit}",
                                   device=_device(None), seed=C.UNIT_SEED[unit], epochs=int(epochs),
                                   schedule_epochs=C.EPOCHS, stop_after_epochs=int(epochs), save=False,
                                   log_every=1)
        per_epoch = [row["epoch_seconds"] for row in summary["curves"]]
        out["per_unit"][unit] = {
            "epoch_seconds": per_epoch,
            "median_epoch_seconds": float(np.median(per_epoch)) if per_epoch else None,
            "extrapolated_seconds_360": float(np.median(per_epoch) * C.EPOCHS) if per_epoch else None,
            "first_epoch_valid_rmse_raw": summary["curves"][0]["valid_rmse_raw"] if summary["curves"] else None,
        }
    total = sum(v["extrapolated_seconds_360"] or 0.0 for v in out["per_unit"].values())
    out["extrapolated_gpu_hours_all_units"] = total / 3600.0
    out["within_target_budget"] = bool(out["extrapolated_gpu_hours_all_units"] <= C.BUDGET_TARGET_HOURS)
    out["within_hard_budget"] = bool(out["extrapolated_gpu_hours_all_units"] <= C.BUDGET_HARD_HOURS)
    C.write_json(C.ANALYSIS / "timing.json", out)
    C.log(f"timing: extrapolated {out['extrapolated_gpu_hours_all_units']:.4f} A100-h for {len(units)} units")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "checks", "unit", "checkpoints", "timing"))
    parser.add_argument("--unit", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--schedule-epochs", type=int, default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        import crc_prepare

        result = crc_prepare.crosscheck()
        return 0 if result["pass"] else 1
    if args.stage == "checks":
        result = stage_checks()
        return 0 if result["pass"] else 1
    if args.stage == "checkpoints":
        result = stage_checkpoints()
        return 0 if result["pass"] else 1
    if args.stage == "timing":
        units = [args.unit] if args.unit else list(C.UNITS)
        result = stage_timing(units, epochs=args.epochs)
        return 0 if result["within_hard_budget"] else 1
    stage_unit(args.unit, args.device, args.epochs, args.stop_after, not args.no_save, args.schedule_epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
