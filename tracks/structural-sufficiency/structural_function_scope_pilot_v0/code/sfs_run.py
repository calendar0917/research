"""CLI entry point for the structural-function-scope pilot.

    python .../code/sfs_run.py config
    python .../code/sfs_run.py gates  --device cuda:0
    python .../code/sfs_run.py prefix --task zinc --device cuda:0
    python .../code/sfs_run.py arm    --task zinc --arm real --device cuda:0
    python .../code/sfs_run.py all    --task zinc --device cuda:0 [--arms base,real,null]

Run it from the repository root (``rr`` does exactly that on the remote host).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sfs_common as S


def _task_dir(task: str) -> Path:
    return S.RESULTS / task


def cmd_config(_args) -> int:
    payload = S.config_snapshot()
    path = S.CONFIGS / "pilot_v0.json"
    S.write_json(path, payload)
    S.log(f"config written to {path.relative_to(S.REPO)}")
    return 0


def cmd_gates(args) -> int:
    import sfs_checks as G

    payload = G.run_all(args.device, args.out or (S.RESULTS / "gates"),
                        args.scratch or "/tmp/sfs_gate_scratch",
                        skip_replay=bool(args.skip_replay),
                        only=None if not args.only else args.only.split(","))
    return 0 if payload["all_pass"] else 1


def cmd_prefix(args) -> int:
    import sfs_train as T

    out = Path(args.out) if args.out else _task_dir(args.task) / "prefix"
    record = T.run_prefix(args.task, out, args.device, save_interval=int(args.save_interval),
                          epochs=args.epochs)
    S.log(f"prefix valid={record['curve'][-1]}")
    return 0


def cmd_arm(args) -> int:
    import sfs_train as T

    base = Path(args.out) if args.out else _task_dir(args.task)
    prefix = Path(args.prefix) if args.prefix else base / "prefix" / "prefix.pt"
    record = T.run_arm(args.task, args.arm, prefix, base / args.arm, args.device,
                       resume=bool(args.resume), save_interval=int(args.save_interval),
                       end_epoch=args.end_epoch)
    S.log(f"{args.arm}: best={record['best']} final={record['final']} last20={record['last20']}")
    return 0


def cmd_all(args) -> int:
    import sfs_train as T

    base = Path(args.out) if args.out else _task_dir(args.task)
    prefix = base / "prefix" / "prefix.pt"
    if not prefix.exists() or args.force_prefix:
        T.run_prefix(args.task, base / "prefix", args.device,
                     save_interval=int(args.save_interval))
    arms = [a for a in (args.arms.split(",") if args.arms else list(T.ARMS)) if a]
    for arm in arms:
        T.run_arm(args.task, arm, prefix, base / arm, args.device,
                  save_interval=int(args.save_interval), end_epoch=args.end_epoch)
    return 0


def cmd_report(args) -> int:
    import sfs_report as R

    payload = R.build(args.tasks.split(",") if args.tasks else list(S.TASKS))
    return 0 if payload["all_present"] else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="structural function scope pilot v0")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("config")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("gates")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    p.add_argument("--scratch", default=None)
    p.add_argument("--skip-replay", action="store_true")
    p.add_argument("--only", default=None,
                   help="comma separated gate ids to re-run; the others are reused")
    p.set_defaults(func=cmd_gates)

    p = sub.add_parser("prefix")
    p.add_argument("--task", required=True, choices=list(S.TASKS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    p.add_argument("--epochs", type=int, default=None,
                   help="debug only: shorten the prefix (never used for a formal arm)")
    p.add_argument("--save-interval", type=int, default=20)
    p.set_defaults(func=cmd_prefix)

    p = sub.add_parser("arm")
    p.add_argument("--task", required=True, choices=list(S.TASKS))
    p.add_argument("--arm", required=True, choices=["base", "real", "null"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prefix", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--save-interval", type=int, default=25)
    p.add_argument("--end-epoch", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=cmd_arm)

    p = sub.add_parser("all")
    p.add_argument("--task", required=True, choices=list(S.TASKS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default=None)
    p.add_argument("--arms", default=None)
    p.add_argument("--force-prefix", action="store_true")
    p.add_argument("--save-interval", type=int, default=25)
    p.add_argument("--end-epoch", type=int, default=None)
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("report")
    p.add_argument("--tasks", default=None)
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
