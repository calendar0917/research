"""CLI for ``end_to_end_local_response_sufficiency_v0``.

    python code/els_run.py parta      # Part A reference + timing + SN-V/SN-Q + replay
    python code/els_run.py checks     # common + RAW pre-training checks + Part B timing
    python code/els_run.py train-b --arms E128 E4 ...
    python code/els_run.py post       # post-training replay + RAW re-validation
    python code/els_run.py analyze    # tables, bootstrap, curves, flags
    python code/els_run.py all        # checks -> timing -> train all Part B -> post -> analyze

No command constructs or reads Official Test.  Training commands refuse to run
unless the frozen pre-training checks and the timing precheck passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

import numpy as np

import els_common as C


def _device(name: str):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"requested device {name} but CUDA is not available")
    return torch.device(name)


def _bundle():
    return C.SD.load_bundle(verify=True)


def cmd_parta(args: argparse.Namespace) -> dict[str, Any]:
    import els_part_a as A

    b = _bundle()
    cache = C.GC.RootCache(C.GC.load_cache())
    device = _device(args.device)
    out = A.run_all(b, cache, device, skip_training=args.skip_training)
    return {"status": "completed",
            "reference_passes": out["reference"]["passes"],
            "timing_verdict": out["timing"]["verdict"],
            "replay_passes": out["replay"]["passes"]}


def cmd_checks(args: argparse.Namespace) -> dict[str, Any]:
    import els_checks as K
    import els_part_b as B

    b = _bundle()
    device = _device(args.device)
    ego = B.build_ego_index(b)
    models = {arm: model.to(device) for arm, model in K.build_models(b, ego).items()}
    checks = K.run_checks(b, ego, device, models=models)
    if checks["passes"] and not args.skip_timing:
        B.timing_precheck(b, ego, device, epochs=C.BUDGET["part_b_timing_precheck_epochs"])
    return {"status": "completed", "passes": checks["passes"],
            "groups": checks["group_passes"], "seconds": checks["seconds"]}


def cmd_train_b(args: argparse.Namespace) -> dict[str, Any]:
    import els_part_b as B

    b = _bundle()
    device = _device(args.device)
    ego = B.build_ego_index(b)
    progress = B.train_arms(b, ego, device, arms=args.arms)
    return {"status": "completed", "runs": progress.get("runs", {})}


def cmd_post(args: argparse.Namespace) -> dict[str, Any]:
    import els_checks as K
    import els_part_b as B

    b = _bundle()
    device = _device(args.device)
    ego = B.build_ego_index(b)
    checks = K.run_post(b, ego, device)
    return {"status": "completed", "passes": checks["passes"],
            "groups": checks["group_passes"]}


def cmd_analyze(args: argparse.Namespace) -> dict[str, Any]:
    from els_analyze import analyze

    return analyze()


def cmd_all(args: argparse.Namespace) -> dict[str, Any]:
    cmd_checks(args)
    cmd_train_b(args)
    cmd_post(args)
    return cmd_analyze(args)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("parta", "checks", "train-b", "post", "analyze", "all"):
        p = sub.add_parser(name)
        p.add_argument("--device", default="cpu")
        p.add_argument("--arms", nargs="*", default=None)
        p.add_argument("--skip-training", action="store_true")
        p.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args(argv)
    handler = {
        "parta": cmd_parta, "checks": cmd_checks, "train-b": cmd_train_b,
        "post": cmd_post, "analyze": cmd_analyze, "all": cmd_all,
    }[args.command]
    result = handler(args)
    print(json.dumps({k: v for k, v in (result or {}).items()
                      if k in ("status", "passes", "groups", "seconds",
                               "timing_verdict", "reference_passes", "replay_passes")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
