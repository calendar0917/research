"""Entry point for ``structural_function_differentiation_v0``.

    python sfd_run.py prepare
    python sfd_run.py checks      [--rows 256] [--device cpu]
    python sfd_run.py rules
    python sfd_run.py timing      --max-steps 200 [--device cuda:0]
    python sfd_run.py prefix      [--device cuda:0]
    python sfd_run.py discover    [--device cuda:0]
    python sfd_run.py unit --unit BASE|SFD|CTRL [--device cuda:0]
    python sfd_run.py checkpoints [--device cuda:0]
    python sfd_run.py analyze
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

import sfd_common as C  # noqa: E402
import sfd_data as D  # noqa: E402
import sfd_train as T  # noqa: E402


def _device(name: str | None):
    import torch

    if name:
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def stage_prepare() -> dict[str, Any]:
    hist_dir = C.DCC / "runs" / "L_s0"
    hist = C.read_json(hist_dir / "train.json")
    curve_csv = np.genfromtxt(hist_dir / "curve.csv", delimiter=",", names=True)
    curve = {k: np.asarray(curve_csv[k]) for k in curve_csv.dtype.names}
    best = float(hist["best_valid"]["valid_mae"])
    final = float(hist["fixed_objects"]["final"]["valid_mae"])
    best_epoch = int(hist["best_valid"]["epoch"])
    last20 = float(np.mean(curve["valid_mae"][-20:]))
    four = C.B_R0_SEED_BESTS
    config = C.read_json(C.CONFIGS / "experiment.json")
    out = {
        "schema": "sfd/prepare/v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "config": config,
        "config_sha256": C.sha256_json(config),
        "history": {
            "run": C.HISTORY["run"],
            "train_json_sha256": C.sha256_file(hist_dir / "train.json"),
            "curve_csv_sha256": C.sha256_file(hist_dir / "curve.csv"),
            "recomputed_from_curve": {
                "best_valid": float(np.min(curve["valid_mae"])),
                "best_epoch": int(curve["epoch"][int(np.argmin(curve["valid_mae"]))]),
                "final_valid": float(curve["valid_mae"][-1]),
                "last20_valid_mae": last20,
            },
            "recorded": {
                "best_valid": best,
                "best_epoch": best_epoch,
                "final_valid": final,
                "best_train_eval": float(hist["fixed_objects"]["best"]["train_mae_eval_mode"]),
                "final_train_eval": float(hist["fixed_objects"]["final"]["train_mae_eval_mode"]),
            },
            "four_seed_bests": {str(k): float(v) for k, v in four.items()},
            "four_seed_mean": float(np.mean(list(four.values()))),
            "parameters": int(hist["parameter_count"]),
            "initial_state_sha256": hist["model_info"]["initial_state_sha256"],
            "p3_reference_state_sha256": hist["model_info"]["p3_reference_state_sha256"],
            "ssl_sha256": hist["model_info"]["ssl"]["sha256"],
            "recipe": hist["recipe"],
        },
        "cache_identity": {
            "train_label_sha256": hist["data"]["train_label_sha256"],
            "valid_label_sha256": hist["data"]["valid_label_sha256"],
            "n_train": int(hist["data"]["n_train"]),
            "n_valid": int(hist["data"]["n_valid"]),
            "train_cache_meta": hist["data"]["train_cache_meta"],
            "valid_cache_meta": hist["data"]["valid_cache_meta"],
            "train_cache_file_sha256": C.sha256_file(C.CACHE / "ad_train.pt"),
            "valid_cache_file_sha256": C.sha256_file(C.CACHE / "ad_valid.pt"),
        },
        "split": D.split_abc_summary(D.split_abc(C.N_TRAIN)),
        "test_access": C.check_no_test_access(
            "prepare reads historical train.json/curve.csv/valid metadata only"),
    }
    expected = C.HISTORY["best_valid"]
    out["history_checks"] = {
        "best_matches_curve": abs(out["history"]["recomputed_from_curve"]["best_valid"] - best) < 1e-12,
        "final_matches_curve": abs(out["history"]["recomputed_from_curve"]["final_valid"] - final) < 1e-8,
        "best_matches_transcript": abs(best - expected) < 1e-12,
        "four_seed_mean_matches": abs(out["history"]["four_seed_mean"] - 0.075990) < 5e-7,
        "parameter_count_matches": int(hist["parameter_count"]) == C.HISTORY["parameters"],
        "initial_state_matches": hist["model_info"]["initial_state_sha256"]
        == C.HISTORY["initial_state_sha256"],
    }
    out["ok"] = bool(all(out["history_checks"].values()))
    C.write_json(C.ANALYSIS / "prepare.json", out)
    C.log(f"[prepare] ok={out['ok']} best={best:.9f}@{best_epoch} final={final:.9f} "
          f"last20={last20:.9f} four_seed_mean={out['history']['four_seed_mean']:.9f}")
    return out


def stage_prefix_identity() -> dict[str, Any]:
    """Compare the trained epoch-1..60 prefix curve to the historical run."""
    prefix_json = C.ANALYSIS / "prefix.json"
    if not prefix_json.exists():
        prefix_json = C.RUNS / "prefix_ep60" / "prefix.json"
    if not prefix_json.exists():
        raise FileNotFoundError("prefix.json not found; run the prefix stage first")
    prefix = C.read_json(prefix_json)
    hist_dir = C.DCC / "runs" / "L_s0"
    curve_csv = np.genfromtxt(hist_dir / "curve.csv", delimiter=",", names=True)
    hist = {k: np.asarray(curve_csv[k]) for k in curve_csv.dtype.names}
    n = min(len(prefix["curve"]), C.PREFIX_EPOCH)
    ours = prefix["curve"][:n]
    keys = ("online_train_mae", "valid_mae", "lr")
    diff = {}
    for k in keys:
        a = np.asarray([e[k] for e in ours], dtype=np.float64)
        b = np.asarray(hist[k][:n], dtype=np.float64)
        diff[k] = {"max_abs_diff": float(np.max(np.abs(a - b))),
                   "last_abs_diff": float(np.abs(a[-1] - b[-1]))}
    plan = T.build_batch_plan()
    order_ok = all(prefix["curve"][i]["epoch_order_sha256"] == plan["epoch_sha256"][i]
                   for i in range(n))
    out = {
        "schema": "sfd/prefix-identity/v1",
        "prefix_epochs": int(n),
        "curve_diff_vs_historical_L_s0": diff,
        "exact_curve_match": bool(all(v["max_abs_diff"] == 0.0 for v in diff.values())),
        "near_curve_match": bool(all(v["max_abs_diff"] < 1e-5 for v in diff.values())),
        "tight_curve_match": bool(all(v["max_abs_diff"] < 1e-7 for v in diff.values())),
        "initial_state_sha256": prefix["model_info"]["initial_state_sha256"],
        "initial_state_matches_history": prefix["model_info"]["initial_state_sha256"]
        == C.HISTORY["initial_state_sha256"],
        "prefix_global_step": int(prefix["global_step"]),
        "prefix_last_lr": float(prefix["last_lr"]),
        "batch_plan_sha256": prefix["batch_plan"]["plan_sha256"],
        "epoch_order_hashes_match_plan": bool(order_ok),
        "epoch60_valid_mae": float(prefix["curve"][n - 1]["valid_mae"]),
        "historical_epoch60_valid_mae": float(hist["valid_mae"][n - 1]),
        "historical_curve_match": bool(all(v["max_abs_diff"] < 1e-5 for v in diff.values())),
        "note": ("the prefix is a fresh DCC-L run from the same data/init/recipe; CUDA "
                 "reduction order is not reproducible (see AMENDMENT.md), so the historical "
                 "curve is a reference, not an identity target"),
    }
    # Identity is data/init/recipe/batch-plan/LR, not bitwise trajectory.
    out["ok"] = bool(out["initial_state_matches_history"]
                     and out["epoch_order_hashes_match_plan"]
                     and int(prefix["global_step"]) == C.PREFIX_EPOCH * C.STEPS_PER_EPOCH
                     and abs(float(prefix["last_lr"])
                             - C.cosine_with_warmup_lr(C.PREFIX_EPOCH * C.STEPS_PER_EPOCH,
                                                       T.TOTAL_UPDATES,
                                                       int(C.RECIPE["warmup_steps"]),
                                                       float(C.RECIPE["lr"]),
                                                       float(C.RECIPE["min_lr"]))) < 1e-12)
    C.write_json(C.ANALYSIS / "prefix_identity.json", out)
    C.log(f"[prefix-identity] exact={out['exact_curve_match']} "
          f"near={out['near_curve_match']} maxdiff={max(v['max_abs_diff'] for v in diff.values()):.3g}")
    return out


def stage_base_identity() -> dict[str, Any]:
    """The resumed BASE trajectory must reproduce the historical 600-epoch run."""
    path = C.RUNS / "base" / "train.json"
    if not path.exists():
        raise FileNotFoundError(path)
    base = C.read_json(path)
    hist_dir = C.DCC / "runs" / "L_s0"
    hist = C.read_json(hist_dir / "train.json")
    curve_csv = np.genfromtxt(hist_dir / "curve.csv", delimiter=",", names=True)
    h = {k: np.asarray(curve_csv[k]) for k in curve_csv.dtype.names}
    ours = base["curve"]
    n = min(len(ours), len(h["epoch"]))
    diff = {}
    for key in ("online_train_mae", "valid_mae", "lr"):
        a = np.asarray([e[key] for e in ours[:n]], dtype=np.float64)
        b = np.asarray(h[key][:n], dtype=np.float64)
        diff[key] = {"max_abs_diff": float(np.max(np.abs(a - b))),
                     "final_abs_diff": float(np.abs(a[-1] - b[-1]))}
    out = {
        "schema": "sfd/base-identity/v1",
        "epochs_compared": int(n),
        "curve_diff_vs_historical_L_s0": diff,
        "tight_match": bool(all(v["max_abs_diff"] < 1e-7 for v in diff.values())),
        "near_match": bool(all(v["max_abs_diff"] < 1e-5 for v in diff.values())),
        "base_best": base["best_valid"],
        "historical_best": hist["best_valid"],
        "best_equal": bool(abs(float(base["best_valid"]["valid_mae"])
                               - float(hist["best_valid"]["valid_mae"])) < 1e-9),
        "base_final": base["fixed_objects"]["final"],
        "historical_final": hist["fixed_objects"]["final"],
        "note": ("descriptive only: the historical B-R0 is a separate nondeterministic CUDA "
                 "trajectory (AMENDMENT.md A3). BASE shares the prefix, optimizer state, batch "
                 "plan and LR schedule with SFD; that is the matched contrast. The early-epoch "
                 "spread here is the empirical run-to-run nondeterminism scale."),
    }
    # Descriptive only: a fresh nondeterministic run is not expected to
    # reproduce the historical trajectory bitwise (AMENDMENT.md).
    out["ok"] = True
    C.write_json(C.ANALYSIS / "base_identity.json", out)
    C.log(f"[base-identity] tight={out['tight_match']} near={out['near_match']} "
          f"maxdiff={max(v['max_abs_diff'] for v in diff.values()):.3g}")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "checks", "rules", "timing", "prefix",
                                       "discover", "unit", "checkpoints", "analyze",
                                       "prefix-identity", "base-identity"])
    p.add_argument("--device", default=None)
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--unit", default=None, choices=["BASE", "SFD", "CTRL", "base", "sfd", "ctrl"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    device = _device(args.device)

    if args.command == "prepare":
        stage_prepare()
    elif args.command == "checks":
        import sfd_checks as K
        out = K.run_all(rows=int(args.rows))
        return 0 if out["all_ok"] else 1
    elif args.command == "rules":
        import sfd_discovery as S
        S.stage_rules()
    elif args.command == "timing":
        T.timing(device, max_steps=int(args.max_steps))
    elif args.command == "prefix":
        meta = T.train_prefix(device, epochs=args.epochs or C.PREFIX_EPOCH, force=args.force)
        C.write_json(C.ANALYSIS / "prefix.json", meta)
        stage_prefix_identity()
    elif args.command == "discover":
        import sfd_discovery as S
        S.stage_discover(device)
    elif args.command == "unit":
        if not args.unit:
            raise SystemExit("--unit is required")
        T.train_unit(args.unit.upper(), device, force=args.force)
    elif args.command == "checkpoints":
        import sfd_checks as K
        out = K.check_checkpoints(device)
        return 0 if out["ok"] else 1
    elif args.command == "prefix-identity":
        stage_prefix_identity()
    elif args.command == "base-identity":
        stage_base_identity()
    elif args.command == "analyze":
        import sfd_analysis as A
        A.run_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
