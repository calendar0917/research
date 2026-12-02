"""Single entry point for the round (used by ``run_remote.sh`` and locally).

Subcommands
-----------
``checks``  pre-training correctness gates for one dataset (writes
            ``analysis/checks_<dataset>.json``);
``unit``    gates then formal training for one dataset, in one process, so a
            failed gate stops the launch before any GPU training step;
``test``    post-training freeze + one-shot official Test read for both units;
``analyze`` merge the gate records and build the main table / summary (CPU).
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Sequence


def _configure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


_configure_imports()

import torch  # noqa: E402

import cd_common as C  # noqa: E402


def _device(name: str) -> torch.device:
    return torch.device(name)


def cmd_checks(args: argparse.Namespace) -> int:
    import cd_checks as K

    device = _device(args.device)
    C.requires_cuda(device)
    t0 = time.perf_counter()
    payload = K.run_pcba(device) if args.dataset == "pcba" else K.run_zinc(device)
    payload["seconds"] = float(time.perf_counter() - t0)
    out = C.ANALYSIS / f"checks_{args.dataset}.json"
    C.write_json(out, payload)
    C.log(
        f"[checks {args.dataset}] {payload['n_passed']}/{payload['n_gates']} gates passed "
        f"({payload['seconds']:.1f}s) -> {C.track_rel(out)}"
    )
    return 0 if payload["all_passed"] else 1


def cmd_unit(args: argparse.Namespace) -> int:
    import cd_checks as K

    device = _device(args.device)
    C.requires_cuda(device)
    dataset = args.dataset
    checks_path = C.ANALYSIS / f"checks_{dataset}.json"
    payload = None
    if checks_path.is_file() and not args.force_checks:
        payload = C.read_json(checks_path)
        C.log(f"[unit {dataset}] reusing {C.track_rel(checks_path)}")
    else:
        t0 = time.perf_counter()
        payload = K.run_pcba(device) if dataset == "pcba" else K.run_zinc(device)
        payload["seconds"] = float(time.perf_counter() - t0)
        C.write_json(checks_path, payload)
        C.log(
            f"[checks {dataset}] {payload['n_passed']}/{payload['n_gates']} gates passed "
            f"({payload['seconds']:.1f}s)"
        )
    if not payload["all_passed"]:
        C.log(f"[unit {dataset}] ABORT: pre-training gates failed")
        return 4
    import cd_train_pcba as TP
    import cd_train_zinc as TZ

    out_dir = C.RUNS / (C.PCBA["run_name"] if dataset == "pcba" else C.ZINC["run_name"])
    if args.resume and not Path(args.resume).is_file():
        C.log(f"[unit {dataset}] resume checkpoint missing: {args.resume}")
        return 5
    resume = (
        torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    )
    try:
        if dataset == "pcba":
            run = TP.train(
                _load_pcba(),
                out_dir=out_dir,
                device=device,
                epochs=int(C.PCBA["epochs"]),
                resume=resume,
                soft_seconds=float(args.soft_seconds),
                hard_seconds=float(args.hard_seconds),
            )
        else:
            run = TZ.train(
                _load_zinc(),
                out_dir=out_dir,
                device=device,
                epochs=int(C.ZINC["epochs"]),
                resume=resume,
                soft_seconds=float(args.soft_seconds),
                hard_seconds=float(args.hard_seconds),
            )
    except Exception as exc:  # noqa: BLE001
        C.write_json(
            out_dir / "run.json",
            {
                "schema": C.SCHEMA_RUN,
                "round_id": C.ROUND_ID,
                "unit": C.PCBA["unit"] if dataset == "pcba" else C.ZINC["unit"],
                "status": "FAILED",
                "stop_reason": type(exc).__name__,
                "detail": str(exc),
                "traceback": traceback.format_exc(),
                "environment": C.environment(),
                "finished_utc": C.utcnow(),
                "test_evaluated": False,
            },
        )
        C.log(f"[unit {dataset}] FAILED: {exc}")
        return 1
    return 0 if run["status"] == "COMPLETED" else 3


def _load_pcba():
    import cd_data as D

    return D.load_pcba_task().task


def _load_zinc():
    import cd_data as D

    return D.load_zinc_task()


def cmd_test(args: argparse.Namespace) -> int:
    import cd_test as T

    return T.main(["--device", args.device])


def cmd_verify(args: argparse.Namespace) -> int:
    import cd_test as T

    device = _device(args.device)
    report = T.verify_frozen_predictions(device)
    return 0 if report["all_match"] else 6


def cmd_analyze(args: argparse.Namespace) -> int:
    import cd_analyze as A

    return A.main([])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_checks = sub.add_parser("checks")
    p_checks.add_argument("--dataset", required=True, choices=["pcba", "zinc"])
    p_checks.add_argument("--device", default="cuda")
    p_checks.set_defaults(func=cmd_checks)

    p_unit = sub.add_parser("unit")
    p_unit.add_argument("--dataset", required=True, choices=["pcba", "zinc"])
    p_unit.add_argument("--device", default="cuda")
    p_unit.add_argument("--soft-seconds", type=float, default=3000.0)
    p_unit.add_argument("--hard-seconds", type=float, default=3600.0)
    p_unit.add_argument("--resume", default="")
    p_unit.add_argument("--force-checks", action="store_true")
    p_unit.set_defaults(func=cmd_unit)

    p_test = sub.add_parser("test")
    p_test.add_argument("--device", default="cuda")
    p_test.set_defaults(func=cmd_test)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--device", default="cpu")
    p_ver.set_defaults(func=cmd_verify)

    p_an = sub.add_parser("analyze")
    p_an.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
