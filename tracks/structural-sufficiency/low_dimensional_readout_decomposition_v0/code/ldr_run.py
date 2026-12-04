"""CLI for ``low_dimensional_readout_decomposition_v0``.

    python code/ldr_run.py cache     # verify the inherited shared root-state cache
    python code/ldr_run.py checks    # the ten required correctness checks
    python code/ldr_run.py timing    # 3-epoch timing precheck + budget verdict
    python code/ldr_run.py train     # five arms in the frozen priority order
    python code/ldr_run.py post      # post-training replay checks
    python code/ldr_run.py all       # checks -> timing -> train -> post -> analyze
    python code/ldr_run.py analyze   # main table, comparisons, curves, flags
    python code/ldr_run.py activation  # A4 four-dimensional activation analysis (CPU)

Everything is resumable: completed arms are skipped when
``results/<arm>/run.json`` reports a completed 120-epoch run.  No arm launches
unless the checks and the timing precheck passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any, Sequence

import numpy as np

import ldr_common as C


def _device(name: str):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"requested device {name} but CUDA is not available")
    return torch.device(name)


def _load_bundle_and_cache():
    b = C.GD.load_bundle(verify=True)
    cache = C.GC.RootCache(C.GC.load_cache())
    return b, cache


def _cache_identity() -> dict[str, Any]:
    manifest = C.read_json(C.CACHE_MANIFEST) if C.CACHE_MANIFEST.is_file() else {}
    cache = C.GC.load_cache()
    root_sha = {split: C.sha256_array(cache[f"{split}_root"]) for split in C.SPLITS}
    return {
        "schema": "ldr-cache-identity-v1",
        "created_at": C.utcnow(),
        "npz_path": str(C.CACHE_PATH.relative_to(C.REPO)),
        "npz_sha256": C.sha256_file(C.CACHE_PATH),
        "manifest_sha256": manifest.get("sha256"),
        "npz_matches_manifest": C.sha256_file(C.CACHE_PATH) == manifest.get("sha256"),
        "root_state_sha256": root_sha,
        "manifest_root_state_sha256": {
            split: manifest.get("splits", {}).get(split, {}).get("root_state_sha256")
            for split in C.SPLITS
        },
        "root_state_matches_manifest": {
            split: root_sha[split] == manifest.get("splits", {}).get(split, {}).get("root_state_sha256")
            for split in C.SPLITS
        },
        "manifest": {
            "encoded_from": manifest.get("checkpoint"),
            "encoder_state_sha256": manifest.get("encoder", {}).get("sha256"),
            "created_at": manifest.get("created_at"),
            "device": manifest.get("device"),
        },
        "rebuilt": False,
        "note": C.IDENTITY_NOTE,
        "test_accessed": False,
    }


def cmd_cache(args: argparse.Namespace) -> dict[str, Any]:
    if not C.CACHE_PATH.is_file():
        raise SystemExit(
            f"inherited root-state cache missing: {C.CACHE_PATH}; this round reuses it "
            "read-only and does not modify the previous round's artefacts"
        )
    out = _cache_identity()
    C.write_json(C.ANALYSIS / "cache_identity.json", out)
    C.log(f"cache: reused {out['npz_path']} sha256 {out['npz_sha256'][:12]} "
          f"(manifest match={out['npz_matches_manifest']})")
    return out


def _freeze_encoder(device):
    b = C.GD.load_bundle(verify=True)
    model, _ = C.GC.load_frozen_encoder(b)
    model = model.to(device)
    return b, model


def cmd_checks(args: argparse.Namespace) -> dict[str, Any]:
    import ldr_checks as K

    b = C.GD.load_bundle(verify=True)
    cache = C.GC.RootCache(C.GC.load_cache())
    device = _device(args.device)
    model, _ = C.GC.load_frozen_encoder(b)
    model = model.to(device)
    return K.run_checks(b, cache, model, device, tag=args.tag)


def cmd_timing(args: argparse.Namespace) -> dict[str, Any]:
    import ldr_train as T
    import ldr_models as M

    b = C.GD.load_bundle(verify=True)
    cache = C.GC.RootCache(C.GC.load_cache())
    device = _device(args.device)
    epochs = int(C.BUDGET["timing_precheck_epochs"])
    per_arm: dict[str, Any] = {}
    for arm in C.BUDGET["timing_precheck_arms"]:
        out_dir = C.ANALYSIS / f"timing_{arm}"
        summary = T.train_arm(arm=arm, b=b, cache=cache, device=device, out_dir=out_dir,
                              epochs=epochs, save=False, log_every=1)
        per_arm[arm] = {"epochs": summary["epochs_run"], "seconds": summary["seconds_total"],
                        "seconds_per_epoch": summary["seconds_total"] / max(summary["epochs_run"], 1)}
    per_epoch = float(np.mean([v["seconds_per_epoch"] for v in per_arm.values()]))
    training_seconds = per_epoch * len(C.ARMS) * C.EPOCHS
    setup_seconds = 0.0
    setup_parts: dict[str, float] = {}
    for name, path, key in (("checks", C.ANALYSIS / "checks_summary_pretrain.json", "seconds"),
                            ("cache_verify", C.ANALYSIS / "cache_identity.json", None)):
        if path.is_file():
            value = C.read_json(path)
            setup_parts[name] = float(value.get(key, 0.0)) if key else 0.0
    setup_seconds = float(sum(setup_parts.values()))
    total_seconds = training_seconds + setup_seconds
    report = {
        "epochs_per_arm_precheck": epochs,
        "per_arm": per_arm,
        "seconds_per_epoch": per_epoch,
        "arms": len(C.ARMS),
        "epochs": C.EPOCHS,
        "extrapolated_training_seconds": training_seconds,
        "extrapolated_training_gpu_hours": training_seconds / 3600.0,
        "setup_parts_seconds": setup_parts,
        "setup_seconds": setup_seconds,
        "extrapolated_total_gpu_hours": total_seconds / 3600.0,
        "extrapolated_wall_clock_minutes": total_seconds / 60.0,
        "budget": dict(C.BUDGET),
        "created_at": C.utcnow(),
    }
    within_hard = report["extrapolated_total_gpu_hours"] <= C.BUDGET["hard_gpu_hours"]
    report["verdict"] = "PASS" if within_hard else "COMPUTE_BLOCKED"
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
        run = C.read_json(path)
        return run.get("status") == "completed" and int(run["epochs_run"]) == C.EPOCHS
    except Exception:
        return False


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    import ldr_train as T

    timing_path = C.ANALYSIS / "timing.json"
    if not timing_path.is_file():
        raise RuntimeError("run ldr_run.py timing first")
    timing = C.read_json(timing_path)
    if timing.get("verdict") != "PASS":
        raise RuntimeError(f"timing precheck verdict {timing.get('verdict')}: refusing to train")
    b = C.GD.load_bundle(verify=True)
    cache = C.GC.RootCache(C.GC.load_cache())
    device = _device(args.device)
    frozen, _ = C.GC.load_frozen_encoder(b)
    frozen = frozen.to(device)
    encoder_before = C.GC.encoder_state(frozen)["sha256"]
    order = list(args.arms) if args.arms else list(C.ARM_ORDER)
    unknown = [a for a in order if a not in C.ARMS]
    if unknown:
        raise SystemExit(f"unknown arms: {unknown}")
    progress_path = C.ANALYSIS / "progress.json"
    progress = C.read_json(progress_path) if progress_path.is_file() else {"runs": {}}
    started = time.perf_counter()
    per_epoch = float(timing["seconds_per_epoch"])
    for arm in order:
        if _arm_done(arm) and not args.force:
            C.log(f"{arm}: already completed, skipping")
            progress["runs"][arm] = {"status": "completed", "skipped": True}
            continue
        est = per_epoch * C.EPOCHS
        spent = time.perf_counter() - started
        if (spent + est) / 3600.0 > C.BUDGET["hard_gpu_hours"] and not args.ignore_budget:
            C.log(f"{arm}: skipped, projected {(spent + est) / 3600.0:.4f} A100-h "
                  f"> hard budget")
            progress["runs"][arm] = {"status": "skipped_budget",
                                     "projected_hours": (spent + est) / 3600.0}
            C.write_json(progress_path, progress)
            break
        C.log(f"{arm}: training (blocks={C.ARM_BLOCKS[arm]}; {est:.1f}s projected)")
        summary = T.train_arm(arm=arm, b=b, cache=cache, device=device,
                              out_dir=C.RESULTS / arm)
        progress["runs"][arm] = {"status": "completed", "gpu_hours": summary["gpu_hours"],
                                 "best": summary["best"], "final": summary["final"],
                                 "last20": summary["last20"],
                                 "enabled_blocks": summary["enabled_blocks"]}
        progress["updated_at"] = C.utcnow()
        C.write_json(progress_path, progress)
        C.log(f"{arm}: done best {summary['best']['valid_rmse_raw']:.6f} "
              f"final {summary['final']['valid_rmse_raw']:.6f} "
              f"last20 {summary['last20']['valid_rmse_raw']:.6f} "
              f"({summary['gpu_hours'] * 60.0:.2f} min)")
        if C.GC.encoder_state(frozen)["sha256"] != encoder_before:
            raise RuntimeError(f"encoder state changed while training {arm}")
    progress["encoder_state_sha256"] = encoder_before
    progress["isolated_cache_sha256"] = C.sha256_file(C.ISOLATED_CACHE)
    progress["root_state_cache_sha256"] = C.sha256_file(C.CACHE_PATH)
    progress["total_seconds"] = time.perf_counter() - started
    progress["updated_at"] = C.utcnow()
    C.write_json(progress_path, progress)
    return progress


def cmd_post(args: argparse.Namespace) -> dict[str, Any]:
    import ldr_checks as K

    b = C.GD.load_bundle(verify=True)
    cache = C.GC.RootCache(C.GC.load_cache())
    device = _device(args.device)
    frozen, _ = C.GC.load_frozen_encoder(b)
    frozen = frozen.to(device)
    return K.run_post(b, cache, frozen, device)


def cmd_all(args: argparse.Namespace) -> dict[str, Any]:
    cmd_cache(args)
    cmd_checks(args)
    cmd_timing(args)
    cmd_train(args)
    cmd_post(args)
    from ldr_analyze import analyze

    summary = analyze()
    # The A4 activation analysis is CPU-only; running it in the same process keeps
    # it on the same shared cache revision as the formal training run.
    from ldr_activation import run_activation_analysis

    run_activation_analysis(device="cpu")
    return summary


def cmd_analyze(args: argparse.Namespace) -> dict[str, Any]:
    from ldr_analyze import analyze

    return analyze()


def cmd_activation(args: argparse.Namespace) -> dict[str, Any]:
    from ldr_activation import run_activation_analysis

    return run_activation_analysis(device=args.device)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("cache", "checks", "timing", "train", "post", "analyze", "activation", "all"):
        p = sub.add_parser(name)
        p.add_argument("--device", default="cpu")
        p.add_argument("--tag", default="pretrain")
        p.add_argument("--arms", nargs="*", default=None)
        p.add_argument("--force", action="store_true")
        p.add_argument("--ignore-budget", action="store_true")
    args = parser.parse_args(argv)
    handler = {
        "cache": cmd_cache, "checks": cmd_checks, "timing": cmd_timing, "train": cmd_train,
        "post": cmd_post, "analyze": cmd_analyze, "activation": cmd_activation, "all": cmd_all,
    }[args.command]
    result = handler(args)
    print(json.dumps({k: v for k, v in (result or {}).items()
                      if k in ("verdict", "passes", "status", "total_seconds", "sha256")},
                     default=str, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
