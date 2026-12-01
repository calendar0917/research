"""Command entry point for SOAN v0 (prep / train / score / check / analyze)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import soan_common as C  # noqa: E402
import soan_data as D  # noqa: E402
import soan_model as M  # noqa: E402
import soan_train as T  # noqa: E402

RUN_NAMES = {
    "soan": "SOAN_s0",
    "flat": "FLAT_s0",
}


def run_dir(arm: str, tag: str = "") -> Path:
    name = RUN_NAMES[arm] + (f"_{tag}" if tag else "")
    return C.RUNS / name


def load_frozen(tag: str = "") -> tuple[dict, dict, dict, dict]:
    cfg = C.load_config()
    train = D.load_cache("train", tag)
    valid = D.load_cache("valid", tag)
    catalog = D.load_catalog(tag)
    return cfg, train, valid, catalog


def prep_command(args) -> int:
    tag = args.tag or ""
    if args.limit is not None and not tag:
        raise RuntimeError("a limited prep must use --tag (formal cache must be full)")
    cfg = C.load_config()
    t0 = time.perf_counter()
    prep = D.prep(limit=args.limit, tag=tag, verbose=True)
    train = D.load_cache("train", tag)
    valid = D.load_cache("valid", tag)
    if args.limit is None:
        if int(train["n_molecules"]) != 10000 or int(valid["n_molecules"]) != 1000:
            raise RuntimeError("formal prep must have full official train/valid")
        plan = T.plan_document(np.asarray(train["n_atoms"], dtype=np.int64))
        C.write_json(C.ANALYSIS / "batch_plan.json", plan)
        plan_info = {
            "path": str(C.ANALYSIS / "batch_plan.json"),
            "sha256": C.sha256_file(C.ANALYSIS / "batch_plan.json"),
            "epochs": plan["epochs"],
            "updates": plan["total_updates"],
        }
    else:
        plan_info = {"path": None, "sha256": None, "note": "limited prep"}
    # freeze the seed-0 initial state from FLAT, then prove SOAN loads it strictly
    C.set_seed(T.SEED)
    flat = M.SOANModel("flat")
    state = {k: v.detach().clone() for k, v in flat.state_dict().items()}
    soan = M.SOANModel("soan")
    missing, unexpected = soan.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"init state mismatch {missing} {unexpected}")
    init_path = C.CACHE / (f"init_state_{tag}.pt" if tag else "init_state.pt")
    C.atomic_torch_save(
        {
            "state_dict": state,
            "seed": T.SEED,
            "built_variant": "flat",
            "config_sha256": cfg["_config_sha256"],
            "param_audit_flat": M.parameter_audit(flat),
            "param_audit_soan": M.parameter_audit(soan),
        },
        init_path,
    )
    init_doc = {
        "path": str(init_path),
        "sha256": C.sha256_file(init_path),
        "seed": T.SEED,
        "built_variant": "flat",
        "state_dict_keys": len(state),
        "parameters": int(sum(v.numel() for v in state.values())),
        "flat": M.parameter_audit(flat),
        "soan": M.parameter_audit(soan),
        "loaded_strictly_by_soan": True,
        "config_sha256": cfg["_config_sha256"],
        "lr_checks": {
            str(s): C.cosine_with_warmup_lr(
                s, T.TOTAL_UPDATES, T.WARMUP_UPDATES, T.PEAK_LR, T.MIN_LR
            )
            for s in (1, 250, 500, 501, 1000, T.TOTAL_UPDATES)
        },
        "created": C.utcnow(),
    }
    C.write_json(C.ANALYSIS / (f"init_state_{tag}.json" if tag else "init_state.json"), init_doc)
    C.write_json(
        C.ANALYSIS / (f"prep_run_{tag}.json" if tag else "prep_run.json"),
        {
            "prep": prep,
            "batch_plan": plan_info,
            "init_state": init_doc,
            "seconds": float(time.perf_counter() - t0),
        },
    )
    C.log(f"[prep] init_state sha256={init_doc['sha256']} plan={plan_info}")
    return 0


def _load_common(tag: str = ""):
    cfg, train, valid, catalog = load_frozen(tag)
    stats = C.read_json(C.ANALYSIS / (f"frozen_stats_{tag}.json" if tag else "frozen_stats.json"))
    a_r = torch.tensor(
        [float(stats["a_r"][name]) for name in D.GROUP_NAMES], dtype=torch.float32
    )
    return cfg, train, valid, catalog, a_r


def _load_init(tag: str = "") -> dict:
    path = C.CACHE / (f"init_state_{tag}.pt" if tag else "init_state.pt")
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run prep first")
    return torch.load(path, map_location="cpu", weights_only=False)


def verify_plan_for_epochs(train_cache: Mapping[str, Any], epochs: int) -> dict:
    path = C.ANALYSIS / "batch_plan.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    doc = C.read_json(path)
    n_atoms = np.asarray(train_cache["n_atoms"], dtype=np.int64)
    if doc["n_atoms_sha256"] != C.sha256_array(n_atoms):
        raise RuntimeError("batch plan n_atoms hash mismatch")
    for ep in range(1, int(epochs) + 1):
        h = T.plan_hash(T.epoch_batches(ep, n_atoms))
        if h != doc["epoch_hashes"][ep - 1]:
            raise RuntimeError(f"batch plan hash mismatch at epoch {ep}")
    return {
        "verified_epochs": int(epochs),
        "plan_sha256": C.sha256_file(path),
        "epoch_hashes": doc["epoch_hashes"][: int(epochs)],
    }


def score_checkpoints(
    *,
    arm: str,
    run: Path,
    cache: Mapping[str, Any],
    valid_cache: Mapping[str, Any],
    catalog: Mapping[str, Any],
    init_state: Mapping[str, Any],
    a_r: torch.Tensor,
    device,
    cfg: Mapping[str, Any],
    train_eval: bool = True,
    reuse_types: bool = True,
) -> dict:
    pred_dir = run / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    valid_rows = np.arange(int(valid_cache["n_molecules"]), dtype=np.int64)
    train_rows = np.arange(int(cache["n_molecules"]), dtype=np.int64)
    for tag in ("best", "final"):
        ck_path = run / f"{tag}.pt"
        if not ck_path.exists():
            raise FileNotFoundError(ck_path)
        model = M.build_model(arm, seed=T.SEED, device=device, init_state=init_state)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        vp, vmae, vcost = T.evaluate(
            model, valid_cache, catalog, a_r, valid_rows, device, reuse_types=reuse_types
        )
        np.savez(
            pred_dir / f"valid_{tag}.npz",
            row=valid_rows,
            y=np.asarray(valid_cache["labels"].detach().cpu(), dtype=np.float64),
            pred=vp,
        )
        entry = {
            "checkpoint": str(ck_path),
            "sha256": C.sha256_file(ck_path),
            "epoch": int(ck["epoch"]),
            "stored_valid_mae": float(ck["best"]["valid_mae"]),
            "valid_mae": float(vmae),
            "valid_cost": vcost,
        }
        if tag == "best" and abs(float(vmae) - float(ck["best"]["valid_mae"])) > 1e-6:
            raise RuntimeError(
                f"reloaded best valid {vmae} != stored {ck['best']['valid_mae']}"
            )
        if train_eval:
            tp, tmae, tcost = T.evaluate(
                model, cache, catalog, a_r, train_rows, device, reuse_types=reuse_types
            )
            np.savez(
                pred_dir / f"train_{tag}.npz",
                row=train_rows,
                y=np.asarray(cache["labels"].detach().cpu(), dtype=np.float64),
                pred=tp,
            )
            entry["train_mae_eval_mode"] = float(tmae)
            entry["train_cost"] = tcost
            # frozen per-checkpoint valid group counts are stored by analysis
        out[tag] = entry
        C.log(
            f"[score {arm} {tag}] valid={vmae:.6f} "
            f"train={entry.get('train_mae_eval_mode')} "
            f"epoch={entry['epoch']} sha={entry['sha256'][:12]}"
        )
    out["config_sha256"] = cfg.get("_config_sha256")
    out["reuse_types"] = bool(reuse_types)
    C.write_json(run / "score.json", out)
    return out


def train_command(args) -> int:
    tag = args.tag or ""
    arm = args.arm
    if arm not in RUN_NAMES:
        raise ValueError(arm)
    cfg, train_cache, valid_cache, catalog, a_r = _load_common(tag)
    init_doc = _load_init(tag)
    init_state = init_doc["state_dict"]
    if args.timing:
        # timing runs use a dedicated directory and never touch formal runs
        run = C.RUNS / (f"timing_{RUN_NAMES[arm]}" + (f"_{tag}" if tag else ""))
    else:
        run = run_dir(arm, tag)
    device = C.get_device(args.device)
    env = C.environment()
    C.log(f"[env] {env}")
    epochs = int(args.epochs if args.epochs is not None else T.EPOCHS)
    if not args.timing and not tag and epochs != T.EPOCHS:
        raise RuntimeError("formal run is frozen at 600 epochs")
    plan_info = None
    if not tag and int(train_cache["n_molecules"]) == 10000:
        plan_info = verify_plan_for_epochs(train_cache, epochs)
    train_dev = D.cache_to_device(train_cache, device)
    valid_dev = D.cache_to_device(valid_cache, device)
    catalog_dev = D.catalog_to_device(catalog, device)
    a_r_dev = a_r.to(device)
    t0 = time.perf_counter()
    result = T.run_training(
        variant=arm,
        run_dir=run,
        cache=train_dev,
        valid_cache=valid_dev,
        catalog=catalog_dev,
        init_state=init_state,
        a_r=a_r_dev,
        cfg=cfg,
        device=device,
        epochs=epochs,
        resume=bool(args.resume),
        timing=bool(args.timing),
        max_seconds=args.max_seconds,
        reuse_types=not bool(args.no_type_reuse),
    )
    wall = time.perf_counter() - t0
    result["wall_seconds_runner"] = float(wall)
    result["gpu_hours"] = float(wall / 3600.0) if device.type == "cuda" else 0.0
    result["environment"] = env
    result["batch_plan"] = plan_info
    init_path = C.CACHE / (f"init_state_{tag}.pt" if tag else "init_state.pt")
    result["init_state_sha256"] = C.sha256_file(init_path)
    result["config_sha256"] = cfg.get("_config_sha256")
    result["run_dir"] = str(run)
    # checkpoint predictions / eval-mode MAEs
    scored = None
    if not args.skip_score:
        scored = score_checkpoints(
            arm=arm,
            run=run,
            cache=train_dev,
            valid_cache=valid_dev,
            catalog=catalog_dev,
            init_state=init_state,
            a_r=a_r_dev,
            device=device,
            cfg=cfg,
            train_eval=not args.timing,
            reuse_types=not bool(args.no_type_reuse),
        )
        result["score"] = scored
    C.write_json(run / "train.json", result)
    if args.timing:
        C.write_json(C.ANALYSIS / f"timing_{arm}.json", result)
    C.log(
        f"[done {arm}] wall={wall:.1f}s best={result['best']['valid_mae']:.6f}@"
        f"{result['best']['epoch']} gpu_h={result['gpu_hours']:.3f}"
    )
    return 0


def check_command(args) -> int:
    import soan_checks

    return soan_checks.main(["--device", args.device, "--tag", args.tag or ""])


def analyze_command(args) -> int:
    import soan_analysis

    return soan_analysis.main(["--tag", args.tag or ""])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pp = sub.add_parser("prep")
    pp.add_argument("--limit", type=int, default=None)
    pp.add_argument("--tag", default="")
    pp.set_defaults(func=prep_command)

    pt = sub.add_parser("train")
    pt.add_argument("--arm", choices=sorted(RUN_NAMES), required=True)
    pt.add_argument("--device", default="auto")
    pt.add_argument("--tag", default="")
    pt.add_argument("--epochs", type=int, default=None)
    pt.add_argument("--timing", action="store_true")
    pt.add_argument("--resume", action="store_true")
    pt.add_argument("--max-seconds", type=float, default=None)
    pt.add_argument("--skip-score", action="store_true")
    pt.add_argument("--no-type-reuse", action="store_true")
    pt.set_defaults(func=train_command)

    pc = sub.add_parser("check")
    pc.add_argument("--device", default="auto")
    pc.add_argument("--tag", default="")
    pc.set_defaults(func=check_command)

    pa = sub.add_parser("analyze")
    pa.add_argument("--tag", default="")
    pa.set_defaults(func=analyze_command)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
