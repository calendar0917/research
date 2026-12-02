"""Frozen ``Rf`` training loop for the confirmation round (Train + Valid only).

The loop is the previous round's loop (itself the historical ``gr_train``
``Rf`` trajectory) with exactly one parameter added: the random seed that drives
the initialisation, the per-epoch batch order and the training random stream.

For seed 0 this reproduces the previous round bit-for-bit (verified by
``crc_checks.check_init``); for seed 1 it is a genuinely independent run of the
same recipe.  Nothing else changes: batch 128 / eval 256, standardised-target
MSE, AdamW (betas 0.9/0.999, eps 1e-8, wd 1e-5), per-step linear warmup +
cosine from ``gr_common.lr_at('Rf')``, clip 5, every-epoch full Train/Valid
evaluation, strict-minimum Valid selection (ties to the earlier epoch) and both
best and final checkpoints.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

import crc_common as C
import crc_data as D
import crc_models as M


def _torch():
    import torch

    return torch


def _gc():
    import gr_common

    return gr_common


def _to_device(batch: Mapping[str, Any], device) -> dict[str, Any]:
    return {key: (value.to(device) if hasattr(value, "to") else value) for key, value in batch.items()}


def _attach_target(batch: dict[str, Any], chunk: np.ndarray, y_std: np.ndarray, device=None) -> None:
    torch = _torch()
    batch["y"] = torch.as_tensor(
        np.asarray(y_std, dtype=np.float32)[chunk], dtype=torch.float32, device=device
    )


def split_targets(b, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cache-local order, official row ids, raw targets) in ascending row_id."""
    return D.eval_order(b, split)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


def _predict_chunks(model, b, split: str, order: np.ndarray, device, batch_size: int) -> np.ndarray:
    torch = _torch()
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(order.size), int(batch_size)):
            chunk = np.asarray(order[start:start + int(batch_size)], dtype=np.int64)
            batch = _to_device(D.collate(b, split, chunk), device)
            preds.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    return np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)


def predict_rows(model, b, split: str, rows: Sequence[int], device="cpu", batch_size: int | None = None) -> np.ndarray:
    """Predictions for an explicit row list, aligned with the input order."""
    D.assert_split(split)
    rows = np.asarray(rows, dtype=np.int64)
    return _predict_chunks(model, b, split, rows, device, batch_size or max(1, rows.size))


def evaluate(model, b, split: str, device, *, batch_size: int | None = None) -> dict[str, Any]:
    torch = _torch()
    D.assert_split(split)
    order, row_ids, targets_raw = split_targets(b, split)
    y_std = (targets_raw - b.scaler["mean"]) / b.scaler["std"]
    size = int(batch_size if batch_size is not None else C.EVAL_BATCH_SIZE)
    t0 = time.perf_counter()
    pred_std = _predict_chunks(model, b, split, order, device, size)
    pred_raw = pred_std * float(b.scaler["std"]) + float(b.scaler["mean"])
    return {
        "split": split,
        "row_ids": row_ids,
        "y_raw": targets_raw,
        "pred_std": pred_std,
        "pred_raw": pred_raw,
        "rmse_raw": C.rmse(pred_raw, targets_raw),
        "mae_raw": C.mae(pred_raw, targets_raw),
        "seconds": time.perf_counter() - t0,
        "n_rows": int(row_ids.size),
    }


# ---------------------------------------------------------------------------
# training plan identity
# ---------------------------------------------------------------------------


def plan_report(n_train: int, epochs: int = C.EPOCHS) -> dict[str, Any]:
    GC = _gc()
    spe = int(GC.steps_per_epoch(n_train))
    total = int(epochs) * spe
    lrs = {
        "step0": float(GC.lr_at("Rf", 0, n_train, epochs)),
        "step_warmup_minus1": float(GC.lr_at("Rf", C.WARMUP_EPOCHS * spe - 1, n_train, epochs)),
        "step_warmup": float(GC.lr_at("Rf", C.WARMUP_EPOCHS * spe, n_train, epochs)),
        "step_mid": float(GC.lr_at("Rf", total // 2, n_train, epochs)),
        "step_last": float(GC.lr_at("Rf", total - 1, n_train, epochs)),
    }
    return {
        "recipe": "Rf",
        "epochs": int(epochs),
        "n_train": int(n_train),
        "batch_size": C.BATCH_SIZE,
        "eval_batch_size": C.EVAL_BATCH_SIZE,
        "steps_per_epoch": spe,
        "total_steps": total,
        "warmup_steps": C.WARMUP_EPOCHS * spe,
        "peak_lr": C.PEAK_LR,
        "min_lr": C.MIN_LR,
        "weight_decay": C.WEIGHT_DECAY,
        "grad_clip": C.GRAD_CLIP,
        "lr_schedule": "per-step linear warmup (5 epochs) then cosine, gr_common.lr_at('Rf')",
        "lr_probe": lrs,
        "selection": "strict minimum Valid raw RMSE, ties to the earlier epoch",
        "splits_evaluated": list(C.SPLITS),
        "test_accessed": False,
    }


def run_signature(*, unit: str, b, plan: Mapping[str, Any], init: Mapping[str, Any], seed: int) -> dict[str, Any]:
    payload = {
        "round_id": C.ROUND_ID,
        "unit": unit,
        "seed": int(seed),
        "dataset": b.dataset,
        "splits": list(C.SPLITS),
        "plan": dict(plan),
        "scaler": {k: b.scaler[k] for k in ("mean", "std", "n", "fit_split")},
        "row_id_sha256": {split: C.sha256_array(b.row_ids[split]) for split in C.SPLITS},
        "norm_fingerprint": b.extra["norm_fingerprint"],
        "spec_hash": b.extra["spec_hash"],
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
        "init": dict(init),
        "code_hashes": C.code_hashes(),
    }
    payload["signature"] = C.sha256_json(payload)
    return payload


# ---------------------------------------------------------------------------
# trajectory
# ---------------------------------------------------------------------------


def _save_checkpoint(path, model, payload: Mapping[str, Any]) -> None:
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, tmp)
    tmp.replace(path)


def _pred_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_ids"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
    }


def _write_curve_csv(path, curves) -> None:
    if not curves:
        return
    keys = ["epoch", "global_step", "lr", "train_rmse_raw", "valid_rmse_raw",
            "train_mae_raw", "valid_mae_raw", "train_seconds", "eval_seconds",
            "epoch_seconds", "grad_norm_max", "finite"]
    lines = [",".join(keys)]
    for row in curves:
        lines.append(",".join(str(row.get(key, "")) for key in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def run_trajectory(
    *,
    unit: str,
    b,
    model,
    out_dir,
    device,
    seed: int,
    epochs: int = C.EPOCHS,
    schedule_epochs: int = C.EPOCHS,
    stop_after_epochs: int | None = None,
    save: bool = True,
    log_every: int = 20,
) -> dict[str, Any]:
    """Train ``unit`` for ``epochs`` epochs (schedule computed for ``schedule_epochs``)."""
    torch = _torch()
    GC = _gc()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_train = int(b.caches["train"]["n_molecules"])
    if n_train != C.EXPECTED_SPLIT_SIZES["train"]:
        raise RuntimeError(f"Train rows {n_train} != {C.EXPECTED_SPLIT_SIZES['train']}")
    plan = plan_report(n_train, schedule_epochs)
    init = M.init_report(model)
    model = model.to(device)
    params = M.parameter_report(model)
    signature = run_signature(unit=unit, b=b, plan=plan, init=init, seed=seed)
    train_rows = np.arange(n_train, dtype=np.int64)
    spe = int(plan["steps_per_epoch"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=C.PEAK_LR, betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS, weight_decay=C.WEIGHT_DECAY
    )
    # The only seed-parameterised part: reset the global RNG after construction,
    # then the frozen numpy generator drives the per-epoch batch order.
    GC.set_global_seeds(int(seed))
    rng = np.random.default_rng(int(seed))
    model.train()
    state: dict[str, Any] = {
        "global_step": 0,
        "curves": [],
        "best": {"valid_rmse_raw": float("inf"), "epoch": None},
        "batch_order_hashes": [],
        "train_seconds": 0.0,
        "eval_seconds": 0.0,
        "started_at": C.utcnow(),
    }
    best_state = None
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
        y_std = b.y_std["train"]
        grad_max = 0.0
        finite = True
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = _to_device(D.collate(b, "train", chunk), device)
            _attach_target(batch, chunk, y_std, device)
            lr = float(GC.lr_at("Rf", state["global_step"], n_train, schedule_epochs))
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = torch.nn.functional.mse_loss(pred, batch["y"].view(-1))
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
            out = evaluate(model, b, split, device)
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            metrics[f"{split}_mae_raw"] = out["mae_raw"]
            preds_epoch[split] = out
        state["eval_seconds"] += time.perf_counter() - t_eval
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(
            finite
            and np.isfinite(
                np.asarray(
                    [metrics["train_rmse_raw"], metrics["valid_rmse_raw"],
                     metrics["train_mae_raw"], metrics["valid_mae_raw"]],
                    dtype=np.float64,
                )
            ).all()
        )
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        metrics["cumulative_seconds"] = time.perf_counter() - t0
        state["curves"].append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{unit}: non-finite value at epoch {epoch}")
        if metrics["valid_rmse_raw"] < state["best"]["valid_rmse_raw"]:
            state["best"] = {"valid_rmse_raw": metrics["valid_rmse_raw"], "epoch": epoch}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if save:
                _save_checkpoint(
                    out_dir / "checkpoint_best_val.pt", model,
                    {"unit": unit, "seed": int(seed), "epoch": epoch, "signature": signature["signature"],
                     "valid_rmse_raw": metrics["valid_rmse_raw"]},
                )
                C.atomic_write_npz(
                    out_dir / "best_predictions.npz",
                    {f"{split}_{key}": value for split, out in preds_epoch.items() for key, value in _pred_payload(out).items()},
                )
        if save:
            C.atomic_write_npz(
                out_dir / "final_predictions.npz",
                {f"{split}_{key}": value for split, out in preds_epoch.items() for key, value in _pred_payload(out).items()},
            )
            if epoch % 5 == 0 or epoch == stop:
                _save_checkpoint(out_dir / "checkpoint_final.pt", model,
                                 {"unit": unit, "seed": int(seed), "epoch": epoch,
                                  "signature": signature["signature"]})
                _write_curve_csv(out_dir / "curve.csv", state["curves"])
        if log_every and (epoch % log_every == 0):
            C.log(f"{unit}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.2f}s")
    elapsed = time.perf_counter() - t0
    curves = state["curves"]
    best_epoch = int(state["best"]["epoch"])
    best_row = curves[best_epoch - 1]
    last20 = {
        f"{split}_rmse_raw": float(np.mean([row[f"{split}_rmse_raw"] for row in curves[-20:]]))
        for split in C.SPLITS
    }
    summary = {
        "unit": unit,
        "seed": int(seed),
        "signature": signature["signature"],
        "dataset": b.dataset,
        "epochs_requested": int(epochs),
        "epochs_run": len(curves),
        "schedule_epochs": int(schedule_epochs),
        "stopped_early": bool(len(curves) < int(epochs)),
        "plan": plan,
        "parameters": params,
        "init": init,
        "curves": curves,
        "batch_order_sha256": C.sha256_json(state["batch_order_hashes"]),
        "best": {
            "epoch": best_epoch,
            "valid_rmse_raw": float(best_row["valid_rmse_raw"]),
            "valid_mae_raw": float(best_row["valid_mae_raw"]),
            "train_rmse_raw": float(best_row["train_rmse_raw"]),
        },
        "final": {
            "epoch": int(curves[-1]["epoch"]),
            "valid_rmse_raw": float(curves[-1]["valid_rmse_raw"]),
            "train_rmse_raw": float(curves[-1]["train_rmse_raw"]),
        },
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
        "best_state_in_memory": best_state is not None,
        "checkpoints_saved": bool(save),
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    }
    C.write_json(out_dir / "trajectory.json", summary)
    C.write_json(out_dir / "run.json", {
        "schema": C.SCHEMA_RUN,
        "unit": unit,
        "seed": int(seed),
        "signature": signature,
        "status": "completed",
        "epochs_run": len(curves),
        "best": summary["best"],
        "final": summary["final"],
        "last20": last20,
        "seconds_total": elapsed,
        "gpu_hours": elapsed / 3600.0,
        "git": summary["git"],
        "environment": summary["environment"],
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    })
    _write_curve_csv(out_dir / "curve.csv", curves)
    return summary
