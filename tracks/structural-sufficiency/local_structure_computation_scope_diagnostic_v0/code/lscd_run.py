"""CLI for ``local_structure_computation_scope_diagnostic_v0``.

    python code/lscd_run.py checks       # 12 pre-training check groups
    python code/lscd_run.py timing       # 2-epoch prechecks, weights discarded
    python code/lscd_run.py train --arms CLEAN-s1 RAW-s1
    python code/lscd_run.py post         # final-checkpoint replay + invariants
    python code/lscd_run.py analyze      # tables, bootstrap, gate flags
    python code/lscd_run.py coverage     # no-training structure coverage

``train`` refuses an arm unless the frozen gate allows it and the recorded
budget still has room.  Official Test is never constructed or read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

import lscd_common as C


def _device(name: str):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"requested device {name} but CUDA is not available")
    return torch.device(name)


def _run(arm: str) -> dict[str, Any] | None:
    path = C.RESULTS / arm / "run.json"
    if not path.is_file():
        return None
    run = C.read_json(path)
    if run.get("status") != "completed" or int(run.get("epochs_run", -1)) != C.EPOCHS:
        return None
    return run


def _timing(arm: str) -> dict[str, Any] | None:
    path = C.ANALYSIS / f"timing_{arm.replace('-', '_')}.json"
    return C.read_json(path) if path.is_file() else None


def _gate_status() -> dict[str, Any]:
    clean, raw = _run("CLEAN-s1"), _run("RAW-s1")
    status: dict[str, Any] = {
        "clean_done": clean is not None, "raw_done": raw is not None,
        "strong_clean": False, "raw_gap_replicated": False,
        "local_done": _run("LOCAL-s1") is not None,
        "local_within_margin": None,
    }
    if clean is not None:
        status["strong_clean"] = bool(
            clean["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX
            and clean["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX)
    if clean is not None and raw is not None:
        status["raw_gap_final"] = (raw["final"]["valid_rmse_raw"]
                                   - clean["final"]["valid_rmse_raw"])
        status["raw_gap_last20"] = (raw["last20"]["valid_rmse_raw"]
                                    - clean["last20"]["valid_rmse_raw"])
        status["raw_gap_replicated"] = bool(status["raw_gap_final"] >= 0.030
                                            and status["raw_gap_last20"] >= 0.030)
    loc = _run("LOCAL-s1")
    if loc is not None and clean is not None:
        status["local_delta_final"] = (loc["final"]["valid_rmse_raw"]
                                       - clean["final"]["valid_rmse_raw"])
        status["local_delta_last20"] = (loc["last20"]["valid_rmse_raw"]
                                        - clean["last20"]["valid_rmse_raw"])
        status["local_within_margin"] = bool(status["local_delta_final"] <= C.TOLERANCE
                                             and status["local_delta_last20"] <= C.TOLERANCE)
    return status


def _arm_allowed(arm: str, gate: Mapping[str, Any]) -> tuple[bool, str]:
    if arm in C.STAGE_A:
        return True, "stage A is unconditional"
    if arm in C.STAGE_B1:
        if not gate["clean_done"]:
            return False, "CLEAN-s1 is not complete"
        if not gate["strong_clean"]:
            return False, "STRONG_CLEAN_NOT_REPLICATED: stop formal training"
        return True, "STRONG_CLEAN_REPLICATED"
    if arm in C.STAGE_B2:
        if not gate["strong_clean"]:
            return False, "STRONG_CLEAN_NOT_REPLICATED: stage B2 not triggered"
        if not gate["raw_gap_replicated"]:
            return False, "RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE: stage B2 not triggered"
        return True, "STRONG_CLEAN_REPLICATED and RAW_GAP_REPLICATED"
    if arm in C.STAGE_C:
        if not gate["local_done"]:
            return False, "LOCAL-s1 is not complete: stage C not triggered"
        if gate["local_within_margin"] is None:
            return False, "LOCAL comparison unavailable"
        if gate["local_within_margin"]:
            return False, "LOCAL_COMPUTATION_WITHIN_MARGIN: stage C not triggered"
        return True, "RESIDUAL_GAP_REMAINS"
    return False, f"unknown arm {arm}"


def _completed_gpu_hours() -> float:
    return float(sum((_run(arm) or {}).get("gpu_hours", 0.0) for arm in C.ARMS))


class _Resources:
    def __init__(self, b) -> None:
        self.b = b
        self._egos: dict[int, Any] = {}
        self._local = None

    def ego(self, radius: int):
        if radius not in self._egos:
            import lscd_ego as E
            self._egos[radius] = E.build_geometry_index(self.b, radius)
        return self._egos[radius]

    def local(self):
        if self._local is None:
            import lscd_ego as E
            self._local = E.build_local_index(self.b, 2)
        return self._local

    def for_arm(self, arm: str):
        spec = C.ARM_SPEC[arm]
        return self.local() if spec["input"] == "LOCAL" else self.ego(int(spec["radius"]))


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_checks(args) -> dict[str, Any]:
    import lscd_checks as K

    b = C.bundle()
    res = _Resources(b)
    egos = {2: res.ego(2), 3: res.ego(3)}
    out = K.run_checks(b, egos, res.local(), _device(args.device))
    if out["passes"] and not args.skip_timing:
        import lscd_train as T
        for arm in ("CLEAN-s1", "LOCAL-s1", "RAW-R3-s1"):
            T.timing_precheck(arm=arm, b=b, ego=res.for_arm(arm),
                              device=_device(args.device),
                              epochs=C.BUDGET["timing_precheck_epochs"])
    return {"status": "completed", "passes": out["passes"],
            "groups": out["group_passes"], "seconds": out["seconds"]}


def cmd_timing(args) -> dict[str, Any]:
    import lscd_train as T

    b = C.bundle()
    res = _Resources(b)
    reports = {}
    for arm in (args.arms or ["CLEAN-s1", "LOCAL-s1", "RAW-R3-s1"]):
        reports[arm] = T.timing_precheck(
            arm=arm, b=b, ego=res.for_arm(arm), device=_device(args.device),
            epochs=C.BUDGET["timing_precheck_epochs"])
    return {"status": "completed",
            "verdicts": {arm: r["verdict"] for arm, r in reports.items()},
            "gpu_hours": {arm: r["extrapolated_training_gpu_hours"]
                          for arm, r in reports.items()}}


def cmd_train(args) -> dict[str, Any]:
    import lscd_train as T

    checks_path = C.ANALYSIS / "checks_pretrain.json"
    if not checks_path.is_file() or not C.read_json(checks_path).get("passes"):
        raise SystemExit("pre-training checks did not pass: refusing to train")
    b = C.bundle()
    res = _Resources(b)
    gate = _gate_status()
    arms = list(args.arms or C.STAGE_A)
    ledger_path = C.ANALYSIS / "stage_ledger.json"
    ledger = C.read_json(ledger_path) if ledger_path.is_file() else {"events": []}
    completed = _completed_gpu_hours()
    reports = {}
    for arm in arms:
        if arm not in C.ARMS:
            raise SystemExit(f"unknown arm {arm}")
        allowed, reason = _arm_allowed(arm, gate)
        timing = _timing(arm)
        budget = {
            "completed_gpu_hours_before": completed,
            "arm_extrapolated_gpu_hours": (timing or {}).get("extrapolated_training_gpu_hours"),
            "hard_cap": C.BUDGET["total_hard_gpu_hours"],
        }
        event = {"arm": arm, "allowed": bool(allowed), "reason": reason,
                 "gate": dict(gate), "budget": budget, "at": C.utcnow()}
        if not allowed:
            ledger["events"].append(event)
            C.write_json(ledger_path, ledger)
            raise SystemExit(f"arm {arm} blocked: {reason}")
        if timing is None or timing.get("verdict") != "PASS":
            raise SystemExit(f"arm {arm} has no PASSing timing precheck")
        projected = completed + float(timing["extrapolated_training_gpu_hours"]) + 0.05
        budget["projected_with_reserve"] = projected
        event["budget"] = budget
        if projected > C.BUDGET["total_hard_gpu_hours"]:
            event["allowed"] = False
            event["reason"] = "BUDGET_BLOCKED: projected cost exceeds the hard cap"
            ledger["events"].append(event)
            C.write_json(ledger_path, ledger)
            raise SystemExit(event["reason"])
        ledger["events"].append(event)
        C.write_json(ledger_path, ledger)
        C.log(f"training {arm}: {reason}; projected {projected:.3f} A100-h")
        summary = T.train_arm(arm=arm, b=b, ego=res.for_arm(arm),
                              device=_device(args.device), out_dir=C.RESULTS / arm)
        completed += summary["gpu_hours"]
        reports[arm] = {
            "best": summary["best"], "final": summary["final"],
            "last20": summary["last20"], "gpu_hours": summary["gpu_hours"],
        }
        C.log(f"{arm} done: final {summary['final']['valid_rmse_raw']:.6f} "
              f"last20 {summary['last20']['valid_rmse_raw']:.6f}")
    return {"status": "completed", "runs": reports,
            "completed_gpu_hours_after": completed}


def cmd_post(args) -> dict[str, Any]:
    import lscd_checks as K

    b = C.bundle()
    res = _Resources(b)
    egos = {2: res.ego(2), 3: res.ego(3)}
    out = K.run_post(b, egos, res.local(), _device(args.device))
    return {"status": "completed", "passes": out["passes"],
            "groups": out["group_passes"]}


def cmd_analyze(args) -> dict[str, Any]:
    from lscd_analyze import analyze

    out = analyze()
    return {"status": "completed", "completed_arms": out["completed_arms"],
            "flags": {k: v for k, v in out["flags"].items()
                      if k not in ("cost", "skipped")}}


def cmd_coverage(args) -> dict[str, Any]:
    import lscd_coverage as COV

    b = C.bundle()
    out = COV.run_coverage(b)
    C.write_json(C.ANALYSIS / "structure_coverage.json", out)
    path = C.ANALYSIS / "structure_coverage.csv"
    keys = ["radius", "field", "stratum", "n", "n_equal", "fraction_equal",
            "mean_abs_diff", "fraction_local_lower", "fraction_local_higher"]
    lines = [",".join(keys)]
    for row in out["field_comparisons"]:
        lines.append(",".join(str(row.get(k, "")) for k in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")
    return {"status": "completed", "egos": out["ego_sizes"],
            "ring_coverage": out["ring_block_coverage"]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("checks", "timing", "train", "post", "analyze", "coverage"):
        p = sub.add_parser(name)
        p.add_argument("--device", default="cpu")
        p.add_argument("--arms", nargs="*", default=None)
        p.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args(argv)
    handler = {
        "checks": cmd_checks, "timing": cmd_timing, "train": cmd_train,
        "post": cmd_post, "analyze": cmd_analyze, "coverage": cmd_coverage,
    }[args.command]
    result = handler(args)
    print(json.dumps({k: v for k, v in (result or {}).items()
                      if k in ("status", "passes", "groups", "seconds", "runs",
                               "completed_arms", "flags", "verdicts", "gpu_hours",
                               "completed_gpu_hours_after", "egos", "ring_coverage")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
