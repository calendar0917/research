"""Seed-1 formal training and checkpoint replay.

The recipe is the inherited Rf recipe verbatim: 360 epochs, batch 128, eval
batch 256, AdamW peak 1e-3 / min 1e-5 / weight decay 1e-5, betas (0.9, 0.999),
eps 1e-8, 5-epoch linear warmup then per-step cosine, gradient clipping 5.0,
standardised-target MSE, one shared dropout mask per physical atom, root-only
BatchNorm, no early stopping.  Only the random stream (seed 1) changes.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import lscd_common as C
import lscd_models as M


def predict(model, b, split: str, device, *, batch_size: int | None = None,
            rows: Sequence[int] | None = None) -> dict[str, Any]:
    C.SD.assert_split(split)
    order = (C.SD.eval_order(b, split)[0] if rows is None
             else np.asarray(rows, dtype=np.int64))
    size = int(batch_size if batch_size is not None else C.EVAL_BATCH_SIZE)
    was_training = model.training
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(order.size), size):
            chunk = np.asarray(order[start:start + size], dtype=np.int64)
            batch = C.ST._to_device(C.SD.collate(b, split, chunk), device)
            preds.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    if was_training:
        model.train()
    pred_std = np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)
    y_raw = b.targets_raw[split][order]
    pred_raw = pred_std * float(b.scaler["std"]) + float(b.scaler["mean"])
    return {
        "split": split, "rows": order, "row_ids": b.row_ids[split][order],
        "y_raw": np.asarray(y_raw, dtype=np.float64), "pred_std": pred_std,
        "pred_raw": pred_raw, "rmse_raw": C.rmse(pred_raw, y_raw),
        "n_rows": int(order.size),
    }


def _pred_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_ids"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
    }


def _write_curve_csv(path, curves) -> None:
    keys = ["epoch", "global_step", "lr", "train_rmse_raw", "valid_rmse_raw",
            "train_mae_raw", "valid_mae_raw", "train_seconds", "eval_seconds",
            "epoch_seconds", "grad_norm_max", "finite"]
    lines = [",".join(keys)]
    for row in curves:
        lines.append(",".join(str(row.get(key, "")) for key in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def _save_checkpoint(path, model, payload: Mapping[str, Any]) -> None:
    torch.save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, path)


def train_arm(*, arm: str, b, ego, device, out_dir, epochs: int = C.EPOCHS,
              stop_after_epochs: int | None = None, save: bool = True,
              log_every: int = 20) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = M.build_arm(arm, b, ego)
    init = M.init_report(model)
    params = M.parameter_report(model)
    inputs = M.input_report(model)
    model = model.to(device)
    n_train = int(b.caches["train"]["n_molecules"])
    if n_train != C.EXPECTED_SPLIT_SIZES["train"]:
        raise RuntimeError(f"Train rows {n_train} != {C.EXPECTED_SPLIT_SIZES['train']}")
    spe = int(C.GR.steps_per_epoch(n_train))
    if spe != C.STEPS_PER_EPOCH:
        raise RuntimeError(f"steps/epoch {spe} != frozen {C.STEPS_PER_EPOCH}")
    plan = C.ST.plan_report(n_train, C.EPOCHS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    # seed the training stream only here, so model construction cannot perturb it
    C.GR.set_global_seeds(C.SEED)
    rng = np.random.default_rng(C.SEED)
    train_rows = np.arange(n_train, dtype=np.int64)
    y_std = b.y_std["train"]
    model.train()
    state: dict[str, Any] = {
        "global_step": 0, "curves": [], "batch_order_hashes": [],
        "best": {"valid_rmse_raw": float("inf"), "epoch": None},
        "train_seconds": 0.0, "eval_seconds": 0.0, "started_at": C.utcnow(),
    }
    stop = int(stop_after_epochs) if stop_after_epochs is not None else int(epochs)
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        if epoch > stop:
            break
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(train_rows)
        state["batch_order_hashes"].append(C.sha256_array(order))
        t_train = time.perf_counter()
        grad_max = 0.0
        finite = True
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = C.ST._to_device(C.SD.collate(b, "train", chunk), device)
            C.ST._attach_target(batch, chunk, y_std, device)
            lr = float(C.GR.lr_at("Rf", state["global_step"], n_train, C.EPOCHS))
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
        state["train_seconds"] += time.perf_counter() - t_train
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": state["global_step"]}
        t_eval = time.perf_counter()
        preds_epoch: dict[str, Any] = {}
        for split in C.SPLITS:
            out = C.ST.evaluate(model, b, split, device)
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            metrics[f"{split}_mae_raw"] = out["mae_raw"]
            preds_epoch[split] = out
        state["eval_seconds"] += time.perf_counter() - t_eval
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(
            [metrics["train_rmse_raw"], metrics["valid_rmse_raw"],
             metrics["train_mae_raw"], metrics["valid_mae_raw"]]).all())
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        metrics["cumulative_seconds"] = time.perf_counter() - t0
        state["curves"].append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{arm}: non-finite value at epoch {epoch}")
        if metrics["valid_rmse_raw"] < state["best"]["valid_rmse_raw"]:
            state["best"] = {"valid_rmse_raw": metrics["valid_rmse_raw"], "epoch": epoch}
            if save:
                _save_checkpoint(out_dir / "checkpoint_best_val.pt", model,
                                 {"arm": arm, "seed": C.SEED, "epoch": epoch,
                                  "valid_rmse_raw": metrics["valid_rmse_raw"],
                                  "k": int(model.k), "input": model.input_mode,
                                  "radius": int(model.radius),
                                  "reader": C.ARM_SPEC[arm]["reader"]})
                C.atomic_write_npz(out_dir / "best_predictions.npz",
                                   {f"{s}_{k}": v for s, o in preds_epoch.items()
                                    for k, v in _pred_payload(o).items()})
        if save:
            C.atomic_write_npz(out_dir / "final_predictions.npz",
                               {f"{s}_{k}": v for s, o in preds_epoch.items()
                                for k, v in _pred_payload(o).items()})
            if epoch % 5 == 0 or epoch == stop:
                _save_checkpoint(out_dir / "checkpoint_final.pt", model,
                                 {"arm": arm, "seed": C.SEED, "epoch": epoch,
                                  "k": int(model.k), "input": model.input_mode,
                                  "radius": int(model.radius),
                                  "reader": C.ARM_SPEC[arm]["reader"]})
                _write_curve_csv(out_dir / "curve.csv", state["curves"])
        if log_every and epoch % log_every == 0:
            C.log(f"{arm}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.2f}s")
    elapsed = time.perf_counter() - t0
    curves = state["curves"]
    best_epoch = int(state["best"]["epoch"])
    best_row = curves[best_epoch - 1]
    last = curves[-1]
    last20 = {f"{split}_rmse_raw": float(np.mean([row[f"{split}_rmse_raw"] for row in curves[-20:]]))
              for split in C.SPLITS}
    summary = {
        "arm": arm,
        "k": int(params["k"]),
        "input": C.ARM_SPEC[arm]["input"],
        "reader": C.ARM_SPEC[arm]["reader"],
        "radius": int(params["radius"]),
        "seed": C.SEED,
        "dataset": b.dataset,
        "epochs_requested": int(epochs),
        "epochs_run": len(curves),
        "stopped_early": bool(len(curves) < int(epochs)),
        "plan": plan,
        "parameters": params,
        "inputs": inputs,
        "init": init,
        "mask": {
            "node_mask_sha256": inputs["node_mask_sha256"],
            "edge_mask_sha256": inputs["edge_mask_sha256"],
            "reader_mask_sha256": inputs["reader_mask_sha256"],
        },
        "curves": curves,
        "batch_order_sha256": C.sha256_json(state["batch_order_hashes"]),
        "best": {"epoch": best_epoch, "valid_rmse_raw": float(best_row["valid_rmse_raw"]),
                 "valid_mae_raw": float(best_row["valid_mae_raw"]),
                 "train_rmse_raw": float(best_row["train_rmse_raw"])},
        "final": {"epoch": int(last["epoch"]), "valid_rmse_raw": float(last["valid_rmse_raw"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "valid_mae_raw": float(last["valid_mae_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"])},
        "last20": last20,
        "train_seconds": float(state["train_seconds"]),
        "eval_seconds": float(state["eval_seconds"]),
        "seconds_total": elapsed,
        "gpu_hours": elapsed / 3600.0,
        "device": str(device),
        "environment": C.environment(),
        "git": C.git_state(),
        "started_at": state["started_at"],
        "finished_at": C.utcnow(),
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    }
    C.write_json(out_dir / "trajectory.json", summary)
    C.write_json(out_dir / "run.json", {
        "schema": C.SCHEMA_RUN, "arm": arm, "k": int(params["k"]),
        "input": summary["input"], "reader": summary["reader"], "radius": summary["radius"],
        "seed": C.SEED, "status": "completed", "epochs_run": len(curves),
        "best": summary["best"], "final": summary["final"], "last20": last20,
        "parameters": params, "inputs": inputs, "init": init, "mask": summary["mask"],
        "batch_order_sha256": summary["batch_order_sha256"],
        "seconds_total": elapsed, "gpu_hours": summary["gpu_hours"],
        "git": summary["git"], "environment": summary["environment"],
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    })
    _write_curve_csv(out_dir / "curve.csv", curves)
    return summary


# ---------------------------------------------------------------------------
# timing precheck
# ---------------------------------------------------------------------------


def timing_precheck(*, arm: str, b, ego, device, epochs: int = 2) -> dict[str, Any]:
    out_dir = C.ANALYSIS / f"timing_{arm.replace('-', '_')}"
    summary = train_arm(arm=arm, b=b, ego=ego, device=device, out_dir=out_dir,
                        epochs=epochs, save=False, log_every=1)
    per_epoch = summary["seconds_total"] / max(summary["epochs_run"], 1)
    predicted = per_epoch * C.EPOCHS
    report = {
        "arm": arm,
        "radius": int(C.ARM_SPEC[arm]["radius"]),
        "input": C.ARM_SPEC[arm]["input"],
        "epochs": int(epochs),
        "per_epoch_seconds": per_epoch,
        "epochs_per_arm": C.EPOCHS,
        "extrapolated_training_seconds": predicted,
        "extrapolated_training_gpu_hours": predicted / 3600.0,
        "budget": {
            "total_target_gpu_hours": C.BUDGET["total_target_gpu_hours"],
            "total_hard_gpu_hours": C.BUDGET["total_hard_gpu_hours"],
        },
        "created_at": C.utcnow(),
    }
    report["verdict"] = ("PASS" if report["extrapolated_training_gpu_hours"]
                         <= C.BUDGET["total_hard_gpu_hours"] else "COMPUTE_BLOCKED")
    C.write_json(C.ANALYSIS / f"timing_{arm.replace('-', '_')}.json", report)
    C.log(f"{arm} timing: {report['extrapolated_training_gpu_hours']:.4f} A100-h -> "
          f"{report['verdict']}")
    return report


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def _arm_done(arm: str) -> bool:
    path = C.RESULTS / arm / "run.json"
    if not path.is_file():
        return False
    try:
        run = C.read_json(path)
        return (run.get("status") == "completed"
                and int(run.get("epochs_run", -1)) == C.EPOCHS)
    except Exception:
        return False


def replay_checkpoints(b, egos: Mapping[int, Any], device,
                       arms: Sequence[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"arms": {}}
    ok = True
    for arm in (arms if arms is not None else C.ARMS):
        if not _arm_done(arm):
            out["arms"][arm] = {"status": "missing_or_incomplete"}
            ok = False
            continue
        run = C.read_json(C.RESULTS / arm / "run.json")
        with np.load(C.RESULTS / arm / "final_predictions.npz", allow_pickle=False) as handle:
            stored = {key: np.asarray(handle[key]) for key in handle.files}
        radius = int(C.ARM_SPEC[arm]["radius"])
        model = M.build_arm(arm, b, egos[radius]).to(device)
        load = M.load_checkpoint(model, C.RESULTS / arm / "checkpoint_final.pt")
        entry: dict[str, Any] = {"load": load, "splits": {}}
        for split in C.SPLITS:
            pred = predict(model, b, split, device)
            expected = float(run["final"]["valid_rmse_raw"] if split == "valid"
                             else run["final"]["train_rmse_raw"])
            entry["splits"][split] = {
                "rmse_raw": pred["rmse_raw"],
                "delta_vs_run_final": abs(pred["rmse_raw"] - expected),
                "max_abs_pred_raw_diff_vs_stored": float(np.max(np.abs(
                    pred["pred_raw"] - stored[f"{split}_pred_raw"]))),
                "row_id_identical": bool(np.array_equal(
                    pred["row_ids"], stored[f"{split}_row_id"].astype(np.int64))),
            }
        entry["passes"] = bool(
            entry["splits"]["valid"]["row_id_identical"]
            and entry["splits"]["valid"]["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
            and entry["splits"]["valid"]["delta_vs_run_final"] <= 1e-5)
        ok = ok and entry["passes"]
        out["arms"][arm] = entry
    out["passes"] = bool(ok)
    return out
