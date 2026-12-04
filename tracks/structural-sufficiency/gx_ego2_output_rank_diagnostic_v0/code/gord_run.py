"""CLI for ``gx_ego2_output_rank_diagnostic_v0``.

    python code/gord_run.py cache     # frozen-encoder root-state cache
    python code/gord_run.py checks    # the eight key correctness checks
    python code/gord_run.py timing    # 3-epoch timing precheck + budget verdict
    python code/gord_run.py train     # all arms in the frozen priority order
    python code/gord_run.py post      # post-training checks
    python code/gord_run.py all       # cache -> checks -> timing -> train -> post
    python code/gord_run.py analyze   # tables, curves, bootstrap, decision

Everything is resumable: completed arms are skipped when ``results/<arm>/run.json``
reports a completed run.  No arm launches unless the checks passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import gord_common as C


def _device(name: str):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"requested device {name} but CUDA is not available")
    return torch.device(name)


def _load_bundle_and_cache():
    import gord_data as D
    from gord_cache import RootCache, load_cache

    b = D.load_bundle(verify=True)
    cache = RootCache(load_cache())
    return b, cache


def cmd_cache(args: argparse.Namespace) -> dict[str, Any]:
    import gord_cache as GC
    import gord_data as D

    b = D.load_bundle(verify=True)
    device = _device(args.device)
    model, ckpt = GC.load_frozen_encoder(b)
    model = model.to(device)
    t0 = time.perf_counter()
    state_before = GC.encoder_state(model)
    out = GC.build_cache(b, model)
    state_after = GC.encoder_state(model)
    if state_before["sha256"] != state_after["sha256"]:
        raise RuntimeError("encoder state changed during the caching pass")
    manifest = out["manifest"]
    manifest["cache_seconds"] = time.perf_counter() - t0
    manifest["device"] = str(device)
    manifest["environment"] = C.environment()
    manifest["git"] = C.git_state()
    C.write_json(C.CACHE_MANIFEST, manifest)
    C.log(f"cache: train {manifest['splits']['train']['n_atoms']} atoms, "
          f"valid {manifest['splits']['valid']['n_atoms']} atoms, "
          f"sha256 {manifest['sha256'][:12]}, {manifest['cache_seconds']:.1f}s")
    return manifest


def _run_checks(b, cache, model, device, *, tag: str = "pretrain") -> dict[str, Any]:
    import gord_checks as K

    t0 = time.perf_counter()
    checks: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "test_accessed": False,
    }
    checks["projection_init"] = K.check_projection_init()
    checks["cache"] = K.check_cache(model, b, cache, device)
    checks["data"] = K.check_data(b, cache)
    checks["encoder"] = K.check_encoder(model, b)
    checks["bottleneck"] = {arm: K.check_bottleneck(arm, b, cache, device) for arm in C.ARMS}
    checks["family_b_no_globals"] = {arm: K.check_family_b_no_globals(arm, b, cache, device)
                                     for arm in C.ARMS if C.ARM_FAMILY[arm] == "B"}
    a0_model = __import__("gord_models").build_arm("A0", b).to(device)
    checks["a0_independence"] = K.check_a0(a0_model, cache, device)
    checks["gradients"] = {arm: K.check_gradients(arm, b, cache, device) for arm in C.ARMS}
    checks["pooled_consistency"] = {arm: K.check_pooled_consistency(arm, b, cache, device)
                                    for arm in C.ARMS if C.ARM_FAMILY[arm] == "B"}
    groups = {
        "projection_init": checks["projection_init"]["passes"],
        "cache": checks["cache"]["passes"],
        "data": checks["data"]["passes"],
        "encoder": checks["encoder"]["passes"],
        "bottleneck": all(v["passes"] for v in checks["bottleneck"].values()),
        "family_b_no_globals": all(v.get("passes", True) for v in checks["family_b_no_globals"].values()),
        "a0_independence": checks["a0_independence"]["passes"],
        "gradients": all(v["passes"] for v in checks["gradients"].values()),
        "pooled_consistency": all(v.get("passes", True) for v in checks["pooled_consistency"].values()),
    }
    checks["summary"] = {
        "checks": groups,
        "n_groups": len(groups),
        "n_passed": int(sum(1 for v in groups.values() if v)),
        "passes": bool(all(groups.values())),
        "seconds": time.perf_counter() - t0,
        "tag": tag,
    }
    C.write_json(C.ANALYSIS / f"checks_{tag}.json", checks)
    C.write_json(C.ANALYSIS / f"checks_summary_{tag}.json", checks["summary"])
    C.log(f"checks[{tag}]: {checks['summary']['n_passed']}/{checks['summary']['n_groups']} "
          f"groups passed in {checks['summary']['seconds']:.1f}s")
    if not checks["summary"]["passes"]:
        failed = [k for k, v in groups.items() if not v]
        C.write_json(C.ANALYSIS / f"checks_{tag}_FAILED.json", checks)
        raise RuntimeError(f"correctness checks failed: {failed}")
    return checks


def cmd_checks(args: argparse.Namespace) -> dict[str, Any]:
    import gord_cache as GC

    b, cache = _load_bundle_and_cache()
    device = _device(args.device)
    model, _ = GC.load_frozen_encoder(b)
    model = model.to(device)
    return _run_checks(b, cache, model, device, tag=args.tag)


def cmd_timing(args: argparse.Namespace) -> dict[str, Any]:
    import gord_cache as GC
    import gord_train as T

    b, cache = _load_bundle_and_cache()
    device = _device(args.device)
    model, _ = GC.load_frozen_encoder(b)
    epochs = int(C.BUDGET["timing_precheck_epochs"])
    per_arm: dict[str, Any] = {}
    for arm in C.BUDGET["timing_precheck_arms"]:
        out_dir = C.ANALYSIS / f"timing_{arm}"
        summary = T.train_arm(arm=arm, b=b, cache=cache, device=device, out_dir=out_dir,
                              epochs=epochs, save=False, log_every=1)
        per_arm[arm] = {"epochs": summary["epochs_run"],
                        "seconds": summary["seconds_total"],
                        "seconds_per_epoch": summary["seconds_total"] / max(summary["epochs_run"], 1)}
    s_per_epoch = {
        "A": float(np.median([per_arm["A128"]["seconds_per_epoch"]])),
        "B": float(np.median([per_arm["B128"]["seconds_per_epoch"]])),
    }
    n_per_family = {family: sum(1 for a in C.ARMS if C.ARM_FAMILY[a] == family) for family in ("A", "B")}
    extrapolated_seconds = sum(s_per_epoch[f] * n_per_family[f] * C.EPOCHS for f in s_per_epoch)
    cache_seconds = float(C.read_json(C.CACHE_MANIFEST)["cache_seconds"]) if C.CACHE_MANIFEST.is_file() else 0.0
    checks_seconds = 0.0
    pre = C.ANALYSIS / "checks_summary_pretrain.json"
    if pre.is_file():
        checks_seconds = float(C.read_json(pre)["seconds"])
    overhead = cache_seconds + checks_seconds
    report = {
        "epochs_per_arm_precheck": epochs,
        "per_arm": per_arm,
        "seconds_per_epoch_by_family": s_per_epoch,
        "arms_per_family": n_per_family,
        "epochs": C.EPOCHS,
        "extrapolated_training_seconds": extrapolated_seconds,
        "extrapolated_training_gpu_hours": extrapolated_seconds / 3600.0,
        "setup_seconds": {"cache": cache_seconds, "checks": checks_seconds, "total": overhead},
        "extrapolated_total_gpu_hours": (extrapolated_seconds + overhead) / 3600.0,
        "extrapolated_wall_clock_minutes": (extrapolated_seconds + overhead) / 60.0,
        "budget": dict(C.BUDGET),
        "created_at": C.utcnow(),
    }
    within_hard = report["extrapolated_total_gpu_hours"] <= C.BUDGET["hard_gpu_hours"]
    within_wall = report["extrapolated_wall_clock_minutes"] <= C.BUDGET["hard_wall_clock_minutes"]
    report["verdict"] = "PASS" if (within_hard and within_wall) else "COMPUTE_BLOCKED"
    C.write_json(C.ANALYSIS / "timing.json", report)
    C.log(f"timing: {report['extrapolated_total_gpu_hours']:.4f} A100-h, "
          f"{report['extrapolated_wall_clock_minutes']:.1f} min -> {report['verdict']}")
    if report["verdict"] != "PASS":
        raise RuntimeError("timing precheck exceeds the hard budget: COMPUTE_BLOCKED")
    return report


def _arm_done(arm: str) -> bool:
    path = C.RESULTS / arm / "run.json"
    if not path.is_file():
        return False
    try:
        return C.read_json(path).get("status") == "completed" and int(C.read_json(path)["epochs_run"]) == C.EPOCHS
    except Exception:
        return False


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    import gord_cache as GC
    import gord_train as T

    b, cache = _load_bundle_and_cache()
    device = _device(args.device)
    model, _ = GC.load_frozen_encoder(b)
    model = model.to(device)
    timing_path = C.ANALYSIS / "timing.json"
    if not timing_path.is_file():
        raise RuntimeError("run gord_run.py timing first")
    timing = C.read_json(timing_path)
    if timing.get("verdict") != "PASS":
        raise RuntimeError(f"timing precheck verdict {timing.get('verdict')}: refusing to train")
    encoder_before = GC.encoder_state(model)["sha256"]
    order = list(args.arms) if args.arms else list(C.ARM_ORDER)
    unknown = [a for a in order if a not in C.ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}")
    progress_path = C.ANALYSIS / "progress.json"
    progress = C.read_json(progress_path) if progress_path.is_file() else {"runs": {}}
    started = time.perf_counter()
    s_per_epoch = timing["seconds_per_epoch_by_family"]
    for arm in order:
        if _arm_done(arm) and not args.force:
            C.log(f"{arm}: already completed, skipping")
            progress["runs"][arm] = {"status": "completed", "skipped": True}
            continue
        est = s_per_epoch[C.ARM_FAMILY[arm]] * C.EPOCHS
        spent = (time.perf_counter() - started) / 3600.0
        if spent + est / 3600.0 > C.BUDGET["hard_gpu_hours"] and not args.ignore_budget:
            C.log(f"{arm}: skipped, projected {spent + est / 3600.0:.4f} A100-h > hard budget")
            progress["runs"][arm] = {"status": "skipped_budget",
                                     "projected_hours": spent + est / 3600.0}
            C.write_json(progress_path, progress)
            break
        C.log(f"{arm}: training ({est:.1f}s projected)")
        summary = T.train_arm(arm=arm, b=b, cache=cache, device=device,
                              out_dir=C.RESULTS / arm)
        progress["runs"][arm] = {"status": "completed", "gpu_hours": summary["gpu_hours"],
                                 "best": summary["best"], "final": summary["final"],
                                 "last20": summary["last20"]}
        progress["updated_at"] = C.utcnow()
        C.write_json(progress_path, progress)
        C.log(f"{arm}: done best {summary['best']['valid_rmse_raw']:.6f} "
              f"final {summary['final']['valid_rmse_raw']:.6f} "
              f"last20 {summary['last20']['valid_rmse_raw']:.6f} "
              f"({summary['gpu_hours'] * 60.0:.2f} min)")
        # invariant: the encoder must not have moved
        now = GC.encoder_state(model)["sha256"]
        if now != encoder_before:
            raise RuntimeError(f"encoder state changed while training {arm}")
    progress["encoder_state_sha256"] = encoder_before
    progress["total_seconds"] = time.perf_counter() - started
    progress["updated_at"] = C.utcnow()
    C.write_json(progress_path, progress)
    return progress


def cmd_post(args: argparse.Namespace) -> dict[str, Any]:
    import gord_cache as GC
    import gord_models as M
    import gord_train as T

    b, cache = _load_bundle_and_cache()
    device = _device(args.device)
    model, _ = GC.load_frozen_encoder(b)
    model = model.to(device)
    manifest = C.read_json(C.CACHE_MANIFEST)
    enc_before = manifest["encoder"]["sha256"]
    enc_now = GC.encoder_state(model)["sha256"]
    t = __import__("torch")
    out: dict[str, Any] = {
        "created_at": C.utcnow(),
        "encoder_sha256_manifest": enc_before,
        "encoder_sha256_now": enc_now,
        "encoder_unchanged": enc_before == enc_now,
        "arms": {},
        "test_accessed": False,
    }
    for arm in C.ARMS:
        run_path = C.RESULTS / arm / "run.json"
        ckpt_path = C.RESULTS / arm / "checkpoint_final.pt"
        if not run_path.is_file() or not ckpt_path.is_file():
            out["arms"][arm] = {"status": "missing"}
            continue
        arm_model = M.build_arm(arm, b).to(device)
        ckpt = t.load(str(ckpt_path), map_location="cpu", weights_only=False)
        arm_model.load_state_dict(ckpt["model_state"], strict=True)
        arm_model.eval()
        replay = T.predict(arm_model, cache, "valid", device)
        with np.load(C.RESULTS / arm / "final_predictions.npz", allow_pickle=False) as handle:
            stored = {k: np.asarray(handle[k]) for k in handle.files}
        arm_out = {
            "status": "ok",
            "epoch": int(ckpt.get("epoch", -1)),
            "replay_valid_rmse": replay["rmse_raw"],
            "stored_valid_rmse": C.rmse(stored["valid_pred_raw"], stored["valid_y_raw"]),
            "max_abs_pred_raw_diff": float(np.max(np.abs(replay["pred_raw"] - stored["valid_pred_raw"]))),
            "row_ids_identical": bool(np.array_equal(replay["row_ids"], stored["valid_row_id"])),
        }
        if C.ARM_FAMILY[arm] == "B":
            pooled = T.pooled_predictions(arm_model, cache, "valid", device,
                                          np.arange(cache.splits["valid"].n_graphs))
            pooled_raw = pooled * C.SCALER_STD + C.SCALER_MEAN
            arm_out["pooled_valid_rmse"] = C.rmse(pooled_raw, cache.splits["valid"].y_raw)
            arm_out["pooled_vs_node_max_abs_raw_diff"] = float(
                np.max(np.abs(pooled_raw - replay["pred_raw"])))
        arm_out["rmse_abs_diff"] = abs(arm_out["replay_valid_rmse"] - arm_out["stored_valid_rmse"])
        arm_out["prediction_tolerance"] = 1e-4
        arm_out["rmse_tolerance"] = 1e-6
        arm_out["passes"] = bool(arm_out["max_abs_pred_raw_diff"] <= 1e-4
                                 and arm_out["rmse_abs_diff"] <= 1e-6)
        out["arms"][arm] = arm_out
    curve_grad = {}
    for arm in C.ARMS:
        path = C.RESULTS / arm / "curve.csv"
        if not path.is_file():
            continue
        import csv

        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        curve_grad[arm] = {
            "epochs": len(rows),
            "all_finite": all(r["finite"] == "True" for r in rows),
            "grad_norm_max": max(float(r["grad_norm_max"]) for r in rows),
            "grad_norm_max_finite": all(np.isfinite(float(r["grad_norm_max"])) for r in rows),
        }
    out["curve_gradients"] = curve_grad
    out["passes"] = bool(out["encoder_unchanged"]
                         and all(v.get("passes", False) for v in out["arms"].values())
                         and all(v["all_finite"] and v["grad_norm_max_finite"]
                                 for v in curve_grad.values()))
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    C.log(f"post: {'PASS' if out['passes'] else 'FAIL'} ({len(out['arms'])} arms)")
    if not out["passes"]:
        raise RuntimeError("post-training checks failed")
    return out


def cmd_all(args: argparse.Namespace) -> dict[str, Any]:
    cmd_cache(args)
    cmd_checks(args)
    cmd_timing(args)
    cmd_train(args)
    cmd_post(args)
    from gord_analyze import analyze

    return analyze()


def cmd_analyze(args: argparse.Namespace) -> dict[str, Any]:
    from gord_analyze import analyze

    return analyze()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("cache", "checks", "timing", "train", "post", "analyze", "all"):
        p = sub.add_parser(name)
        p.add_argument("--device", default="cpu")
        p.add_argument("--tag", default="pretrain")
        p.add_argument("--arms", nargs="*", default=None)
        p.add_argument("--force", action="store_true")
        p.add_argument("--ignore-budget", action="store_true")
    args = parser.parse_args(argv)
    handler = {
        "cache": cmd_cache, "checks": cmd_checks, "timing": cmd_timing,
        "train": cmd_train, "post": cmd_post, "analyze": cmd_analyze, "all": cmd_all,
    }[args.command]
    result = handler(args)
    print(json.dumps({k: v for k, v in (result or {}).items()
                      if k in ("verdict", "passes", "status", "total_seconds", "sha256")},
                     default=str, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
