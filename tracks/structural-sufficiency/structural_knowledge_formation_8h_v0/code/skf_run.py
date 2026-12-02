"""CLI driver: one arm, one horizon, one GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import skf_common as S
import skf_train as T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(T.ARMS))
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-wall-seconds", type=float, default=None)
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else (S.RUNS / (args.tag or f"{args.arm.lower()}_s{S.SEED}"))
    result = T.run_arm(args.arm, epochs=args.epochs, device=args.device, out_dir=out,
                       resume=not args.no_resume,
                       max_wall_seconds=args.max_wall_seconds)
    print(json.dumps({k: result[k] for k in (
        "arm", "epochs_completed", "global_step", "best_epoch", "best_valid",
        "endpoint_valid", "mean_last3_grid_valid", "parameters_theta",
        "parameters_state", "parameters_coupling", "deployment_parameter_count",
        "wall_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
