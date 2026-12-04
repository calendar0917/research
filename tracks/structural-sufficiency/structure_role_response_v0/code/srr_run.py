"""CLI for Structure-Role Response v0.

    python code/srr_run.py prepare
    python code/srr_run.py checks --device cpu
    python code/srr_run.py timing --seed 0
    python code/srr_run.py train --seed 0
    python code/srr_run.py post --device cuda
    python code/srr_run.py analyze
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import srr_common as C


def _device(name: str):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"requested device {name} but CUDA is unavailable")
    return torch.device(name)


def _valid_arms() -> list[str]:
    gate_path = C.ANALYSIS / "null_gate.json"
    if not gate_path.is_file():
        raise SystemExit("null gate is missing; run prepare first")
    gate = C.read_json(gate_path)
    if not gate.get("passed"):
        return [a for a in C.ARMS if a != "DICT-V-NULL"]
    return list(C.ARMS)


def _done(arm: str, seed: int) -> bool:
    path = C.RESULTS / f"{arm}_s{seed}" / "run.json"
    if not path.is_file():
        return False
    run = C.read_json(path)
    return run.get("status") == "completed" and int(run.get("epochs_run", -1)) == C.EPOCHS


def _completed_hours() -> float:
    total = 0.0
    for arm in C.ARMS:
        for seed in C.SEEDS:
            path = C.RESULTS / f"{arm}_s{seed}" / "run.json"
            if path.is_file():
                run = C.read_json(path)
                if run.get("status") == "completed":
                    total += float(run.get("gpu_hours", 0.0))
    # timing prechecks consume the same exclusive GPU budget
    for path in C.ANALYSIS.glob("timing_*_s*.json"):
        try:
            report = C.read_json(path)
            total += float(report.get("actual_gpu_hours", 0.0))
        except Exception:
            pass
    return total


def _timing(arm: str, seed: int) -> dict[str, Any] | None:
    path = C.ANALYSIS / f"timing_{arm.replace('-', '_')}_s{seed}.json"
    return C.read_json(path) if path.is_file() else None


def _ledger() -> dict[str, Any]:
    path = C.ANALYSIS / "stage_ledger.json"
    return C.read_json(path) if path.is_file() else {"events": []}


def _write_ledger(ledger: dict[str, Any]) -> None:
    C.write_json(C.ANALYSIS / "stage_ledger.json", ledger)


def _seed_block_done(seed: int, arms: Sequence[str]) -> bool:
    return all(_done(arm, seed) for arm in arms)


def cmd_prepare(args) -> dict[str, Any]:
    import srr_prepare as P

    stage = P.prepare(limit_train=args.limit_train, limit_valid=args.limit_valid,
                      skip_checks=args.skip_checks, skip_null=args.skip_null,
                      log_every=args.log_every)
    return {"status": "completed", "passes": stage.get("checks_pretrain", {}).get("passes"),
            "seconds": stage["total_seconds"],
            "coverage": stage["coverage"]}


def cmd_checks(args) -> dict[str, Any]:
    import srr_checks as CH
    import srr_dict as D
    import srr_graph as G
    import srr_match as M

    data = C.raw_cached()
    dictionary, _ = D.load()
    cache, manifest = _load_cache()
    split_payload = {
        "train": {key[len("train_"):]: value for key, value in cache.items()
                  if key.startswith("train_")},
        "valid": {key[len("valid_"):]: value for key, value in cache.items()
                  if key.startswith("valid_")},
    }
    train_graphs = G.all_graphs(data, "train")
    valid_graphs = G.all_graphs(data, "valid")
    out = CH.run_structure_checks(data, dictionary, split_payload,
                                  train_graphs, valid_graphs)
    C.write_json(C.ANALYSIS / "checks_pretrain.json", out)
    return {"status": "completed", "passes": out["passes"],
            "groups": out["group_passes"], "seconds": out["seconds"]}


def _load_cache():
    import srr_train as T

    return T.load_cache()


def cmd_timing(args) -> dict[str, Any]:
    import srr_train as T

    device = _device(args.device)
    cache, _ = T.load_cache()
    train = T.SplitData(cache, "train")
    valid = T.SplitData(cache, "valid")
    arms = list(args.arms or _valid_arms())
    reports = {}
    b = ego = None
    if "RAW-GNN-V" in arms:
        import srr_models as MD
        MD._ensure_paths()
        import lscd_common as LC
        import lscd_ego as LE
        b = LC.bundle()
        ego = LE.build_geometry_index(b, 2)
    for arm in arms:
        reports[arm] = T.timing_precheck(
            arm=arm, seed=int(args.seed), cache=cache, train=train, valid=valid,
            b=b, ego=ego, device=device,
            epochs=int(args.epochs or C.BUDGET["timing_precheck_epochs"]))
    return {"status": "completed", "verdicts": {a: r["verdict"] for a, r in reports.items()},
            "gpu_hours": {a: r["extrapolated_training_gpu_hours"]
                          for a, r in reports.items()}}


def cmd_train(args) -> dict[str, Any]:
    import srr_train as T

    checks = C.ANALYSIS / "checks_pretrain.json"
    if not checks.is_file() or not C.read_json(checks).get("passes"):
        raise SystemExit("pre-training checks did not pass: refusing to train")
    if not (C.DATA / "cache_manifest.json").is_file():
        raise SystemExit("cache manifest missing: run prepare first")
    valid_arms = _valid_arms()
    arms = list(args.arms or valid_arms)
    for arm in arms:
        if arm not in valid_arms:
            raise SystemExit(f"arm {arm} is not valid under the frozen null gate")
    seeds = [int(args.seed)] if args.seed is not None else list(C.SEEDS)
    device = _device(args.device)
    ledger = _ledger()
    completed = _completed_hours()
    reports: dict[str, Any] = {}
    cache = train = valid = None
    b = ego = None
    need_dict = any(a != "RAW-GNN-V" for a in arms)
    need_gnn = any(a == "RAW-GNN-V" for a in arms)
    if need_dict:
        cache, _ = T.load_cache()
        train = T.SplitData(cache, "train")
        valid = T.SplitData(cache, "valid")
    if need_gnn:
        import srr_models as MD
        MD._ensure_paths()
        import lscd_common as LC
        import lscd_ego as LE
        b = LC.bundle()
        ego = LE.build_geometry_index(b, 2)
    for seed in seeds:
        # seed blocks must be completed in order for the whole valid arm set
        if seed > 0 and not _seed_block_done(seed - 1, valid_arms):
            raise SystemExit(f"seed {seed} blocked: seed {seed - 1} is incomplete")
        for arm in arms:
            if _done(arm, seed):
                C.log(f"{arm} s{seed}: already complete, skipping")
                continue
            timing = _timing(arm, 0) or _timing(arm, seed)
            if timing is None or timing.get("verdict") != "PASS":
                raise SystemExit(f"{arm} has no PASSing timing precheck")
            projected = completed + float(timing["extrapolated_training_gpu_hours"]) + 0.02
            event = {"arm": arm, "seed": seed, "at": C.utcnow(),
                     "completed_before": completed, "extrapolated": timing[
                         "extrapolated_training_gpu_hours"],
                     "projected_with_reserve": projected,
                     "hard_cap": C.BUDGET["gpu_hard_a100_hours"]}
            if projected > C.BUDGET["gpu_hard_a100_hours"]:
                event["allowed"] = False
                event["reason"] = "BUDGET_BLOCKED"
                ledger["events"].append(event)
                _write_ledger(ledger)
                raise SystemExit(f"budget blocked for {arm} s{seed}: {projected:.3f} h")
            event["allowed"] = True
            ledger["events"].append(event)
            _write_ledger(ledger)
            out_dir = C.RESULTS / f"{arm}_s{seed}"
            C.log(f"training {arm} seed {seed}; projected {projected:.3f} A100-h")
            if arm == "RAW-GNN-V":
                summary = T.train_gnn_arm(seed=seed, b=b, ego=ego, device=device,
                                          out_dir=out_dir)
            else:
                summary = T.train_dict_arm(arm=arm, seed=seed, cache=cache, train=train,
                                           valid=valid, device=device, out_dir=out_dir)
            completed += float(summary["gpu_hours"])
            reports[f"{arm}_s{seed}"] = {
                "best": summary["best"], "final": summary["final"],
                "last20": summary["last20"], "gpu_hours": summary["gpu_hours"],
            }
            C.write_json(C.ANALYSIS / "run_ledger.json", {
                "schema": "srr-run-ledger-v1",
                "completed_gpu_hours": completed,
                "runs": {f"{a}_s{s}": _run_brief(a, s) for a in valid_arms for s in C.SEEDS
                         if _done(a, s)},
                "updated_at": C.utcnow(),
            })
    return {"status": "completed", "runs": reports,
            "completed_gpu_hours": completed}


def _run_brief(arm: str, seed: int) -> dict[str, Any]:
    run = C.read_json(C.RESULTS / f"{arm}_s{seed}" / "run.json")
    return {"arm": arm, "seed": seed, "best": run["best"], "final": run["final"],
            "last20": run["last20"], "gpu_hours": run["gpu_hours"],
            "parameters": run["parameters"]["n_parameters"]}


def cmd_post(args) -> dict[str, Any]:
    import torch
    import srr_train as T

    device = _device(args.device)
    cache, _ = T.load_cache()
    data = {"train": T.SplitData(cache, "train"), "valid": T.SplitData(cache, "valid")}
    out: dict[str, Any] = {"schema": "srr-post-checks-v1", "arms": {}}
    ok = True
    import srr_models as _MD
    _MD._ensure_paths()
    for arm in C.ARMS:
        for seed in C.SEEDS:
            run_path = C.RESULTS / f"{arm}_s{seed}" / "run.json"
            if not run_path.is_file():
                continue
            run = C.read_json(run_path)
            if run.get("status") != "completed":
                continue
            entry: dict[str, Any] = {"seed": seed}
            if arm == "RAW-GNN-V":
                # replay through the inherited definition
                import lscd_common as LC
                import lscd_ego as LE
                import srr_models as MD
                b = LC.bundle()
                ego = LE.build_geometry_index(b, 2)
                model = MD.build_raw_gnn(b, ego, seed).to(device)
                ckpt = torch.load(C.RESULTS / f"{arm}_s{seed}" / "checkpoint_final.pt",
                                  map_location="cpu", weights_only=False)
                model.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()},
                                      strict=True)
                result = LC.ST.evaluate(model, b, "valid", device)
                with np.load(C.RESULTS / f"{arm}_s{seed}" / "final_predictions.npz",
                             allow_pickle=False) as handle:
                    stored = np.asarray(handle["valid_pred_raw"])
                entry["max_abs_pred_diff"] = float(np.max(np.abs(result["pred_raw"] - stored)))
                entry["replay_rmse"] = result["rmse_raw"]
                entry["passes"] = entry["max_abs_pred_diff"] <= 1e-4
            else:
                import srr_models as MD
                from srr_response import init_scale
                model = MD.build_compact_predictor(seed)
                if arm in ("DICT-S", "DICT-V", "DICT-V-NULL"):
                    scale = init_scale(cache)["scale"]
                    model = MD.DictResponseModel(arm, data["train"].p, MD.a_init(
                        data["train"].p, scale, seed), model)
                    need_x, need_cat = arm == "DICT-V", arm == "DICT-V-NULL"
                else:
                    stats = MD.count_input_statistics(data["train"].b, data["train"].n)
                    model = MD.CountModel(data["train"].p, stats["mean"], stats["scale"], seed)
                    need_x, need_cat = False, False
                model = model.to(device)
                ckpt = torch.load(C.RESULTS / f"{arm}_s{seed}" / "checkpoint_final.pt",
                                  map_location="cpu", weights_only=False)
                model.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()},
                                      strict=True)
                result = T.predict_dict(model, data["valid"], device,
                                        need_x=need_x, need_cat=need_cat)
                with np.load(C.RESULTS / f"{arm}_s{seed}" / "final_predictions.npz",
                             allow_pickle=False) as handle:
                    stored = np.asarray(handle["valid_pred_raw"])
                entry["max_abs_pred_diff"] = float(np.max(np.abs(result["pred_raw"] - stored)))
                entry["replay_rmse"] = result["rmse_raw"]
                entry["passes"] = entry["max_abs_pred_diff"] <= 1e-4
                # A/predictor changed from the frozen init
                init = run.get("init", {})
                now = MD.init_report_dict(model)
                entry["parameters_changed"] = bool(
                    now["response_sha256"] != init.get("response_sha256")
                    if "response_sha256" in init else True)
            ok = ok and entry["passes"]
            out["arms"][f"{arm}_s{seed}"] = entry
    out["passes"] = bool(ok)
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    return {"status": "completed", "passes": out["passes"],
            "n_units": len(out["arms"])}


def cmd_analyze(args) -> dict[str, Any]:
    from srr_analyze import analyze

    out = analyze()
    return {"status": "completed", "flags": out.get("flags", {}),
            "summary": out.get("summary", {})}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-valid", type=int, default=None)
    p.add_argument("--skip-checks", action="store_true")
    p.add_argument("--skip-null", action="store_true")
    p.add_argument("--log-every", type=int, default=500)
    for name in ("checks", "timing", "train", "post"):
        q = sub.add_parser(name)
        q.add_argument("--device", default="cpu")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--arms", nargs="*", default=None)
        q.add_argument("--epochs", type=int, default=None)
    sub.add_parser("analyze")
    args = parser.parse_args(argv)
    handler = {
        "prepare": cmd_prepare, "checks": cmd_checks, "timing": cmd_timing,
        "train": cmd_train, "post": cmd_post, "analyze": cmd_analyze,
    }[args.command]
    result = handler(args)
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    import torch  # post/train replay

    sys.exit(main())
