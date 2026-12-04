"""Formal training / timing for the four frozen arms (single seed 0).

The optimisation recipe is copied unchanged from SRR-v0 ``DICT-V``: AdamW,
peak LR 1e-3, min LR 1e-5, weight decay 1e-5, betas (0.9, 0.999), eps 1e-8,
5 warmup epochs, cosine decay, gradient clip 5.0, MSE on the train-standardised
target, 360 epochs, batch size 128 (27 steps/epoch), no early stopping.

The per-epoch training batch order is drawn from ``numpy.random.default_rng(0)``
exactly once per epoch and is therefore bit-identical across all four arms.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import nl_common as C
import nl_data as D
import nl_models as M


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def lr_at(step: int, n_train: int, epochs: int = C.EPOCHS) -> float:
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    total = int(epochs) * spe
    warm = int(C.WARMUP_EPOCHS) * spe
    if warm > 0 and step < warm:
        return C.PEAK_LR * (0.1 + 0.9 * float(step) / float(warm))
    start = step - warm if warm > 0 else step
    span = max(1, total - warm)
    progress = min(1.0, max(0.0, float(start) / float(span)))
    return C.MIN_LR + 0.5 * (C.PEAK_LR - C.MIN_LR) * (1.0 + np.cos(np.pi * progress))


_CURVE_KEYS = ["epoch", "global_step", "lr", "train_rmse_raw", "valid_rmse_raw",
               "train_mae_raw", "valid_mae_raw", "train_seconds", "eval_seconds",
               "epoch_seconds", "grad_norm_max", "finite"]


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CURVE_KEYS)
        writer.writeheader()
        for row in curve:
            writer.writerow({key: row.get(key, "") for key in _CURVE_KEYS})
    tmp.replace(path)


def _save_checkpoint(path: Path, model, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, tmp)
    tmp.replace(path)


def _recipe() -> dict[str, Any]:
    return {
        "epochs": C.EPOCHS, "batch_size": C.BATCH_SIZE, "eval_batch_size": C.EVAL_BATCH_SIZE,
        "steps_per_epoch": C.STEPS_PER_EPOCH, "optimizer": "AdamW",
        "peak_lr": C.PEAK_LR, "min_lr": C.MIN_LR, "weight_decay": C.WEIGHT_DECAY,
        "betas": list(C.ADAM_BETAS), "eps": C.ADAM_EPS, "warmup_epochs": C.WARMUP_EPOCHS,
        "grad_clip": C.GRAD_CLIP, "loss": C.LOSS,
        "predictor_dropout": C.PREDICTOR_DROPOUT, "predictor_hidden": C.PRED_HIDDEN,
        "early_stopping": C.EARLY_STOPPING,
        "batch_order": "numpy.random.default_rng(seed).permutation(n_train) once per epoch",
        "lr_schedule": "linear 0.1x->1x warmup over 5 epochs then cosine 1e-3->1e-5",
        "source": "SRR-v0 DICT-V formal recipe, unchanged",
    }


def _split_inputs(split_data: D.SplitData, variant: str) -> dict[str, Any]:
    return {
        "n_graphs": int(split_data.n_graphs),
        "n_atoms": int(split_data.n_atoms_int.sum()),
        "n_roles": int(split_data.p),
        "variant": variant,
        "transform": split_data.transform,
        "csr_nnz": int(split_data.csr_ptr[-1]),
        "row_id_sha256": C.sha256_array(split_data.row_id),
        "csr_ptr_sha256": C.sha256_array(split_data.csr_ptr),
        "csr_col_sha256": C.sha256_array(split_data.csr_col),
        "csr_val_sha256": C.sha256_array(split_data.csr_val),
    }


# ---------------------------------------------------------------------------
# one arm
# ---------------------------------------------------------------------------


def train_arm(*, arm: str, seed: int, cache: Mapping[str, np.ndarray],
              perm_arrays: Mapping[str, np.ndarray] | None, device,
              out_dir: Path, epochs: int = C.EPOCHS, save: bool = True,
              log_every: int = 20, audit_summary: Mapping[str, Any] | None = None,
              asset_report: Mapping[str, Any] | None = None,
              timing_record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    spec = C.ARMS[arm]
    variant = str(spec["variant"])
    transform = str(spec["transform"])
    if variant == "perm" and perm_arrays is None:
        raise RuntimeError("PERM arm requires the frozen permutation cache")
    train = D.load_split(cache, "train", variant, transform, perm_arrays)
    valid = D.load_split(cache, "valid", variant, transform, perm_arrays)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = M.build_model(arm, seed).to(device)
    params = M.parameter_report(model)
    init = M.init_report(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    n_train = train.n_graphs
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    if spe != C.STEPS_PER_EPOCH:
        raise RuntimeError(f"steps/epoch {spe} != frozen {C.STEPS_PER_EPOCH}")
    C.log(f"{arm} s{seed}: {params['n_parameters']} parameters "
          f"(local map {params['local_map_parameters']}, predictor {params['predictor_parameters']}), "
          f"r={params['r']} transform={transform} dropout={params['dropout']} variant={variant}")

    rng = np.random.default_rng(int(seed))
    state: dict[str, Any] = {
        "global_step": 0, "curve": [], "order_hashes": [],
        "best": {"valid_rmse_raw": float("inf"), "epoch": None},
        "train_seconds": 0.0, "eval_seconds": 0.0, "started_at": C.utcnow(),
    }
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_train)
        state["order_hashes"].append(C.sha256_array(order))
        t_train = time.perf_counter()
        grad_max = 0.0
        finite = True
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = train.make_batch(chunk, device, need_x=True)
            lr = lr_at(state["global_step"], n_train, int(epochs))
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = F.mse_loss(pred, batch["y"].view(-1))
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not torch.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        train_seconds = time.perf_counter() - t_train
        state["train_seconds"] += train_seconds
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": state["global_step"],
                                   "train_seconds": train_seconds}
        t_eval = time.perf_counter()
        preds_epoch: dict[str, dict[str, Any]] = {}
        for split, data in (("train", train), ("valid", valid)):
            out = D.predict(model, data, device)
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            metrics[f"{split}_mae_raw"] = out["mae_raw"]
            preds_epoch[split] = out
        eval_seconds = time.perf_counter() - t_eval
        state["eval_seconds"] += eval_seconds
        metrics["eval_seconds"] = eval_seconds
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(
            [metrics["train_rmse_raw"], metrics["valid_rmse_raw"]]).all())
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        state["curve"].append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{arm} seed {seed}: non-finite value at epoch {epoch}")
        improved = metrics["valid_rmse_raw"] < state["best"]["valid_rmse_raw"]
        if improved:
            state["best"] = {"valid_rmse_raw": float(metrics["valid_rmse_raw"]),
                             "epoch": int(epoch),
                             "train_rmse_raw": float(metrics["train_rmse_raw"])}
            if save:
                _save_checkpoint(out_dir / "checkpoint_best.pt", model, {
                    "arm": arm, "seed": int(seed), "epoch": int(epoch), "k": C.K_RESPONSE,
                    "p": int(train.p), "r": int(params["r"]), "transform": transform,
                    "dropout": float(params["dropout"]), "variant": variant,
                    "valid_rmse_raw": float(metrics["valid_rmse_raw"]),
                    "init_state_sha256": init["parameter_state_sha256"]})
                C.atomic_write_npz(out_dir / "best_predictions.npz",
                                   {f"{s}_{k}": v for s, o in preds_epoch.items()
                                    for k, v in D.prediction_payload(o).items()})
        if save:
            C.atomic_write_npz(out_dir / "final_predictions.npz",
                               {f"{s}_{k}": v for s, o in preds_epoch.items()
                                for k, v in D.prediction_payload(o).items()})
            if epoch % 20 == 0 or epoch == int(epochs):
                _save_checkpoint(out_dir / "checkpoint_final.pt", model, {
                    "arm": arm, "seed": int(seed), "epoch": int(epoch), "k": C.K_RESPONSE,
                    "p": int(train.p), "r": int(params["r"]), "transform": transform,
                    "dropout": float(params["dropout"]), "variant": variant,
                    "init_state_sha256": init["parameter_state_sha256"]})
                _write_curve(out_dir / "curve.csv", state["curve"])
        if log_every and epoch % log_every == 0:
            C.log(f"{arm} s{seed}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.2f}s")
    elapsed = time.perf_counter() - t0
    best_epoch = int(state["best"]["epoch"])
    best_row = state["curve"][best_epoch - 1]
    last = state["curve"][-1]
    last20 = {f"{split}_rmse_raw": float(np.mean(
        [row[f"{split}_rmse_raw"] for row in state["curve"][-20:]]))
        for split in C.SPLITS}
    summary = {
        "schema": C.SCHEMA_RUN,
        "round": C.ROUND_ID,
        "arm": arm,
        "seed": int(seed),
        "dataset": C.DATASET,
        "parameters": params,
        "init": init,
        "inputs": {
            "train": _split_inputs(train, variant),
            "valid": _split_inputs(valid, variant),
            "isolated_cache_sha256": C.EXPECTED["isolated_cache"],
            "srr_cache_v1_sha256": C.EXPECTED["srr_cache_v1"],
            "srr_dictionary_content_sha256": C.EXPECTED["srr_dictionary_content"],
            "srr_dictionary_role_sha256": C.EXPECTED["srr_dictionary_role"],
            "perm_manifest_sha256": C.sha256_file(C.PERM_MANIFEST) if variant == "perm" else None,
            "target_scaler": {"mean": C.SCALER_MEAN, "std": C.SCALER_STD},
            "selection": "no Valid-based selection of the recipe; best checkpoint only reported",
        },
        "recipe": _recipe(),
        "k": C.K_RESPONSE,
        "test_accessed": False,
        "teacher_accessed": False,
        "git": C.git_state(),
        "environment": C.environment(),
        "code_hashes": C.code_hashes(),
        "asset_verification": dict(asset_report or {}),
        "open_audit": dict(audit_summary or {}),
        "timing_precheck": dict(timing_record or {}),
        "status": "completed",
        "epochs_requested": int(epochs),
        "epochs_run": len(state["curve"]),
        "stopped_early": bool(len(state["curve"]) < int(epochs)),
        "curve": state["curve"],
        "batch_order_sha256": C.sha256_json(state["order_hashes"]),
        "best": {"epoch": best_epoch,
                 "valid_rmse_raw": float(best_row["valid_rmse_raw"]),
                 "valid_mae_raw": float(best_row["valid_mae_raw"]),
                 "train_rmse_raw": float(best_row["train_rmse_raw"])},
        "final": {"epoch": int(last["epoch"]),
                  "valid_rmse_raw": float(last["valid_rmse_raw"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "valid_mae_raw": float(last["valid_mae_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"])},
        "last20": last20,
        "train_seconds": float(state["train_seconds"]),
        "eval_seconds": float(state["eval_seconds"]),
        "seconds_total": elapsed,
        "gpu_hours": elapsed / 3600.0,
        "device": str(device),
        "started_at": state["started_at"],
        "finished_at": C.utcnow(),
    }
    trajectory = dict(summary)
    if save:
        C.write_json(out_dir / "trajectory.json", trajectory)
        run = {key: summary[key] for key in (
            "schema", "round", "arm", "seed", "dataset", "parameters", "init", "inputs",
            "recipe", "k", "test_accessed", "teacher_accessed", "git", "environment",
            "code_hashes", "asset_verification", "open_audit", "timing_precheck",
            "status", "epochs_requested",
            "epochs_run", "stopped_early", "batch_order_sha256", "best", "final", "last20",
            "train_seconds", "eval_seconds", "seconds_total", "gpu_hours", "device",
            "started_at", "finished_at")}
        C.write_json(out_dir / "run.json", run)
        _write_curve(out_dir / "curve.csv", state["curve"])
    else:
        C.write_json(out_dir / "trajectory.json", trajectory)
        _write_curve(out_dir / "curve.csv", state["curve"])
    return summary


# ---------------------------------------------------------------------------
# timing precheck
# ---------------------------------------------------------------------------


def timing(cache: Mapping[str, np.ndarray], perm_arrays: Mapping[str, np.ndarray],
           device, audit_summary: Mapping[str, Any], asset_report: Mapping[str, Any],
           epochs: int = C.BUDGET["timing_precheck_epochs"]) -> dict[str, Any]:
    """Two-epoch per-arm precheck with a cold-start-corrected extrapolation.

    A two-epoch wall-clock/epochs estimate charges the one-time CUDA/process
    cold start to every one of the 360 epochs (the first epoch of the first arm
    is visibly cold).  The frozen estimator below therefore separates the
    measured fixed setup cost from the steady-state epoch time (last epoch) and
    charges the *maximum* observed setup cost to each formal arm, because each
    formal arm runs in its own process.  The naive wall-clock estimate is still
    recorded for auditability.
    """
    out_root = C.ANALYSIS / "timing"
    info: list[dict[str, Any]] = []
    for arm in C.ARM_ORDER:
        out_dir = out_root / f"{arm}_s0"
        t_wall = time.perf_counter()
        summary = train_arm(arm=arm, seed=C.SEED, cache=cache, perm_arrays=perm_arrays,
                            device=device, out_dir=out_dir, epochs=int(epochs), save=False,
                            log_every=1, audit_summary=audit_summary,
                            asset_report=asset_report)
        wall_seconds = time.perf_counter() - t_wall
        detail = [float(row["epoch_seconds"]) for row in summary["curve"]]
        fixed_seconds = max(0.0, float(wall_seconds) - float(np.sum(detail)))
        steady = float(np.mean(detail[1:])) if len(detail) > 1 else float(detail[-1])
        info.append({
            "arm": arm,
            "epoch_seconds_detail": detail,
            "wall_seconds_including_setup": float(wall_seconds),
            "fixed_setup_seconds_measured": fixed_seconds,
            "steady_state_epoch_seconds": steady,
            "naive_per_epoch_seconds_wall": float(wall_seconds) / max(int(epochs), 1),
            "epochs": int(epochs),
            "actual_timing_gpu_hours": float(summary["gpu_hours"]),
        })
    startup = max(a["fixed_setup_seconds_measured"] for a in info)
    total = 0.0
    naive_total = 0.0
    for a in info:
        per_arm_seconds = startup + a["steady_state_epoch_seconds"] * C.EPOCHS
        a["cold_start_seconds_charged"] = float(startup)
        a["extrapolated_arm_seconds"] = float(per_arm_seconds)
        a["extrapolated_arm_a100_hours"] = float(per_arm_seconds) / 3600.0
        a["naive_extrapolated_arm_a100_hours"] = (
            a["naive_per_epoch_seconds_wall"] * C.EPOCHS / 3600.0)
        total += a["extrapolated_arm_a100_hours"]
        naive_total += a["naive_extrapolated_arm_a100_hours"]
        report = {"schema": C.SCHEMA_TIMING, "seed": C.SEED, **a,
                  "created_at": C.utcnow()}
        C.write_json(C.ANALYSIS / f"timing_{a['arm'].replace('-', '_')}_s0.json", report)
        C.write_json(out_root / f"{a['arm']}_s0" / "timing.json", report)
        C.log(f"{a['arm']} timing: steady {a['steady_state_epoch_seconds']:.4f} s/epoch, "
              f"setup {startup:.3f} s -> {a['extrapolated_arm_a100_hours']:.4f} A100-h "
              f"(naive {a['naive_extrapolated_arm_a100_hours']:.4f})")
    target = float(C.BUDGET["target_a100_hours"])
    hard = float(C.BUDGET["hard_a100_hours"])
    verdict = "PASS" if total <= hard else "COMPUTE_BLOCKED"
    summary = {
        "schema": C.SCHEMA_TIMING + "-summary",
        "arms": [a["arm"] for a in info],
        "epochs_per_arm": C.EPOCHS,
        "per_arm": info,
        "estimator": ("cold_start_corrected: max(fixed setup seconds measured across arms) "
                      "+ steady_state_epoch_seconds(last epoch) * 360 per arm"),
        "cold_start_seconds_charged_per_arm": float(startup),
        "total_extrapolated_a100_hours": float(total),
        "total_naive_wall_extrapolated_a100_hours": float(naive_total),
        "target_a100_hours": target,
        "hard_a100_hours": hard,
        "target_met": bool(total <= target),
        "verdict": verdict,
        "timing_precheck_epochs": int(epochs),
        "device": str(device),
        "environment": C.environment(),
        "git": C.git_state(),
        "created_at": C.utcnow(),
        "test_accessed": False,
        "teacher_accessed": False,
    }
    C.write_json(C.ANALYSIS / "timing_summary.json", summary)
    C.log(f"timing total {total:.4f} A100-h (naive wall {naive_total:.4f}; "
          f"target {target}, hard {hard}) -> {verdict}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["timing", "train", "verify"])
    parser.add_argument("--arm", default=None, choices=list(C.ARM_ORDER))
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    audit = C.RepoOpenAudit()
    audit.install()
    assets = D.verify_assets()
    if not assets["passes"]:
        raise RuntimeError(f"asset verification failed: {assets['checks']}")
    if args.stage == "verify":
        C.write_json(C.ANALYSIS / "asset_verification.json", assets)
        C.log("asset verification PASS")
        return 0

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)
    C.log(f"device {device}; {C.environment()}")
    cache = D.load_cache_arrays()
    perm_arrays, perm_meta = D.load_perm_arrays()
    C.log(f"perm cache sha256 {perm_meta['sha256']}")

    if args.stage == "timing":
        summary = timing(cache, perm_arrays, device, audit.summary(), assets)
        return 0 if summary["verdict"] == "PASS" else 3

    if args.arm is None:
        raise SystemExit("--arm is required for the train stage")
    if int(args.epochs) != C.EPOCHS:
        raise SystemExit(f"formal training is frozen at {C.EPOCHS} epochs")
    timing_path = C.ANALYSIS / "timing_summary.json"
    if not timing_path.is_file():
        raise SystemExit("timing_summary.json missing: run the timing precheck first")
    timing_summary = C.read_json(timing_path)
    if timing_summary.get("verdict") != "PASS":
        raise SystemExit(f"timing verdict {timing_summary.get('verdict')}: refusing to train")
    total = float(timing_summary["total_extrapolated_a100_hours"])
    if total > float(C.BUDGET["hard_a100_hours"]):
        raise SystemExit(f"timing total {total} > hard cap {C.BUDGET['hard_a100_hours']}")
    out_dir = C.RESULTS / f"{args.arm}_s{int(args.seed)}"
    timing_record = {
        "verdict": timing_summary.get("verdict"),
        "estimator": timing_summary.get("estimator"),
        "total_extrapolated_a100_hours": total,
        "total_naive_wall_extrapolated_a100_hours":
            timing_summary.get("total_naive_wall_extrapolated_a100_hours"),
        "cold_start_seconds_charged_per_arm":
            timing_summary.get("cold_start_seconds_charged_per_arm"),
        "file_sha256": C.sha256_file(timing_path),
    }
    summary = train_arm(arm=args.arm, seed=int(args.seed), cache=cache,
                        perm_arrays=perm_arrays, device=device, out_dir=out_dir,
                        epochs=int(args.epochs), save=True, log_every=20,
                        audit_summary=audit.summary(), asset_report=assets,
                        timing_record=timing_record)
    C.log(f"{args.arm} s{args.seed} done: final valid {summary['final']['valid_rmse_raw']:.6f} "
          f"train {summary['final']['train_rmse_raw']:.6f} in {summary['gpu_hours']:.4f} A100-h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
