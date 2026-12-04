"""Frozen 120-epoch training loop for the diagnostic arms.

Protocol (identical for every arm):

* seed 0, batch 128, 120 epochs (27 steps/epoch, 3240 steps), same batch order;
* standardised-target MSE, AdamW (peak 3e-4, per-step cosine to 1e-5, weight
  decay 1e-3, betas 0.9/0.999, eps 1e-8), gradient clipping 5.0;
* only the bottleneck projection and the readout head are trained;
* no early stopping, no Valid-based recipe change; every epoch evaluates the
  full Train and Valid splits, best Valid is descriptive only;
* the reported Valid metric is the raw-target RMSE (inverse-scaled), as in the
  inherited round.

Family B training uses the cached graph-level sums (``W_K`` commutes with the
sum); the reported predictions always come from the definitional node-level
path and the two paths are cross-checked.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

import gord_common as C
import gord_models as M

_TORCH = None


def torch():
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def steps_per_epoch(n_train: int) -> int:
    return int(np.ceil(int(n_train) / C.BATCH_SIZE))


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def predict(model, cache, split: str, device, *, batch_graphs: int | None = None,
            rows: Sequence[int] | None = None) -> dict[str, Any]:
    """Predictions of one split in official row-id order (or explicit rows)."""
    t = torch()
    sd = cache.splits[split]
    order = sd.eval_rows if rows is None else np.asarray(rows, dtype=np.int64)
    size = int(batch_graphs if batch_graphs is not None else C.EVAL_BATCH_SIZE)
    was_training = model.training
    model.eval()
    preds: list[np.ndarray] = []
    with t.no_grad():
        for start in range(0, int(order.size), size):
            chunk = order[start:start + size]
            batch = cache.batch(split, chunk, device)
            preds.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    if was_training:
        model.train()
    pred_std = np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)
    y_raw = sd.y_raw[order]
    pred_raw = pred_std * C.SCALER_STD + C.SCALER_MEAN
    return {
        "split": split,
        "rows": order,
        "row_ids": sd.row_ids[order],
        "y_raw": y_raw,
        "pred_std": pred_std,
        "pred_raw": pred_raw,
        "rmse_raw": C.rmse(pred_raw, y_raw),
        "n_rows": int(order.size),
    }


def pooled_predictions(model, cache, split: str, device, rows: Sequence[int]) -> np.ndarray:
    """Family B prediction through the cached per-graph sums (training path)."""
    t = torch()
    batch = cache.pooled_batch(split, rows, device)
    was_training = model.training
    model.eval()
    with t.no_grad():
        out = model.pooled_forward(batch).detach().cpu().numpy().astype(np.float64)
    if was_training:
        model.train()
    return out


# ---------------------------------------------------------------------------
# trajectory
# ---------------------------------------------------------------------------


def _pred_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_ids"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
    }


def _write_curve_csv(path, curves) -> None:
    keys = ["epoch", "global_step", "lr", "train_rmse_raw", "valid_rmse_raw", "train_mae_raw",
            "valid_mae_raw", "train_seconds", "eval_seconds", "epoch_seconds",
            "grad_norm_max", "finite"]
    lines = [",".join(keys)]
    for row in curves:
        lines.append(",".join(str(row.get(key, "")) for key in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def _save_checkpoint(path, model, payload: Mapping[str, Any]) -> None:
    torch().save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, path)


def train_arm(*, arm: str, b, cache, device, out_dir, epochs: int = C.EPOCHS,
              stop_after_epochs: int | None = None, save: bool = True,
              log_every: int = 20) -> dict[str, Any]:
    """Train one arm and return its trajectory summary."""
    t = torch()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = M.build_arm(arm, b)
    init = M.init_report(model)
    params = M.parameter_report(model)
    model = model.to(device)
    n_train = int(cache.splits["train"].n_graphs)
    spe = steps_per_epoch(n_train)
    total_steps = int(epochs) * spe
    optimizer = t.optim.AdamW(model.parameters(), lr=C.PEAK_LR, betas=tuple(C.ADAM_BETAS),
                              eps=C.ADAM_EPS, weight_decay=C.WEIGHT_DECAY)
    # training randomness (dropout) on the frozen seed stream; batch order on its
    # own generator.  Both are identical for every arm of the same family.
    M.seed_streams(C.SEED)
    rng = np.random.default_rng(C.SEED)
    train_rows = np.arange(n_train, dtype=np.int64)
    y_std = cache.splits["train"].y_std
    model.train()
    state: dict[str, Any] = {"global_step": 0, "curves": [], "batch_order_hashes": [],
                             "best": {"valid_rmse_raw": float("inf"), "epoch": None},
                             "train_seconds": 0.0, "eval_seconds": 0.0,
                             "started_at": C.utcnow()}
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
            if C.ARM_FAMILY[arm] == "A":
                batch = cache.batch("train", chunk, device)
                pred = model(batch)
            else:
                batch = cache.pooled_batch("train", chunk, device)
                pred = model.pooled_forward(batch)
            target = t.as_tensor(y_std[chunk], dtype=t.float32, device=device)
            lr = C.lr_at(state["global_step"], total_steps)
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            loss = t.nn.functional.mse_loss(pred, target)
            loss.backward()
            gn = float(t.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not t.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        state["train_seconds"] += time.perf_counter() - t_train
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": state["global_step"]}
        t_eval = time.perf_counter()
        preds_epoch: dict[str, Any] = {}
        for split in C.SPLITS:
            out = predict(model, cache, split, device)
            preds_epoch[split] = out
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            d = np.abs(out["pred_raw"] - out["y_raw"])
            metrics[f"{split}_mae_raw"] = float(d.mean())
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
                                  "valid_rmse_raw": metrics["valid_rmse_raw"]})
                C.atomic_write_npz(out_dir / "best_predictions.npz",
                                   {f"{s}_{k}": v for s, o in preds_epoch.items()
                                    for k, v in _pred_payload(o).items()})
        if save:
            C.atomic_write_npz(out_dir / "final_predictions.npz",
                               {f"{s}_{k}": v for s, o in preds_epoch.items()
                                for k, v in _pred_payload(o).items()})
            if epoch % 5 == 0 or epoch == stop:
                _save_checkpoint(out_dir / "checkpoint_final.pt", model,
                                 {"arm": arm, "seed": C.SEED, "epoch": epoch})
                _write_curve_csv(out_dir / "curve.csv", state["curves"])
        if log_every and epoch % log_every == 0:
            C.log(f"{arm}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.3f}s")
    elapsed = time.perf_counter() - t0
    curves = state["curves"]
    best_epoch = int(state["best"]["epoch"])
    best_row = curves[best_epoch - 1]
    last = curves[-1]
    last20 = {f"{split}_rmse_raw": float(np.mean([row[f"{split}_rmse_raw"] for row in curves[-20:]]))
              for split in C.SPLITS}
    summary = {
        "arm": arm,
        "family": C.ARM_FAMILY[arm],
        "k": C.ARM_K[arm],
        "seed": C.SEED,
        "dataset": b.dataset,
        "epochs_requested": int(epochs),
        "epochs_run": len(curves),
        "stopped_early": bool(len(curves) < int(epochs)),
        "plan": {
            "epochs": int(epochs), "batch_size": C.BATCH_SIZE,
            "eval_batch_size": C.EVAL_BATCH_SIZE, "steps_per_epoch": spe,
            "total_steps": total_steps, "peak_lr": C.PEAK_LR, "min_lr": C.MIN_LR,
            "weight_decay": C.WEIGHT_DECAY, "grad_clip": C.GRAD_CLIP,
            "lr_schedule": C.LR_SCHEDULE, "optimizer": "AdamW",
            "loss": "mse_on_train_standardised_target",
            "selection": "strict minimum Valid raw RMSE (descriptive only, no early stopping)",
            "test_accessed": False,
        },
        "parameters": params,
        "init": init,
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
        "schema": C.SCHEMA_RUN, "arm": arm, "family": C.ARM_FAMILY[arm], "k": C.ARM_K[arm],
        "seed": C.SEED, "status": "completed", "epochs_run": len(curves),
        "best": summary["best"], "final": summary["final"], "last20": last20,
        "parameters": params, "init": summary["init"],
        "batch_order_sha256": summary["batch_order_sha256"],
        "seconds_total": elapsed, "gpu_hours": summary["gpu_hours"],
        "git": summary["git"], "environment": summary["environment"],
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    })
    _write_curve_csv(out_dir / "curve.csv", curves)
    return summary
