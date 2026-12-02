"""12-epoch seed-0 screen of the structural conditional response.

Frozen comparison: the *prefix* (epochs 1..12) of the historical FIXED1 seed-0
run, read read-only from its curve/per-task artefacts.  The baseline is never
retrained.  Only the full official Train split and the full official Valid
split are used; official Test labels are never read.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _configure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    os.environ.setdefault("OMP_NUM_THREADS", "8")


_configure_imports()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import scr_common as C  # noqa: E402
import scr_model as M  # noqa: E402
import ds_model as DSM  # noqa: E402

D = C.D
T = C.T

CURVE_FIELDS = [
    "epoch",
    "global_step",
    "steps_per_epoch",
    "learning_rate",
    "train_bce_step_mean",
    "train_bce",
    "train_ap",
    "valid_bce",
    "valid_ap",
    "n_tasks_scored_valid",
    "epoch_train_seconds",
    "train_eval_seconds",
    "valid_seconds",
    "epoch_seconds",
    "cumulative_seconds",
    "step_ms_mean",
    "step_ms_p50",
    "step_ms_p90",
    "steps_per_second",
    "gpu_peak_allocated_bytes",
    "gpu_peak_reserved_bytes",
    "grad_norm_max",
    "grad_norm_mean",
    "gradient_clip_events",
    "best_epoch_so_far",
    "best_valid_ap_so_far",
    "is_best",
    "R1",
    "R2",
    "Rtotal",
    "rms_h1_minus_h0",
    "rms_h2_minus_h1",
    "fc2_norm_blocks0",
    "fc2_norm_blocks1",
    "bond_proj_weight_norm",
    "cos_h0_h1",
    "n_directed_edges",
    "mean_degree",
    "max_degree",
    "grad_norm_bond_proj",
    "grad_norm_blocks0_fc1",
    "grad_norm_blocks0_fc2",
    "grad_norm_blocks1_fc1",
    "grad_norm_blocks1_fc2",
    "grad_norm_new_total",
    "grad_norm_w2_total",
    "rng_cpu_sha256",
    "rng_cuda_sha256",
]

GRAD_TENSORS = (
    "bond_proj.weight",
    "bond_proj.bias",
    "blocks.0.fc1.weight",
    "blocks.0.fc1.bias",
    "blocks.0.fc2.weight",
    "blocks.0.fc2.bias",
    "blocks.1.fc1.weight",
    "blocks.1.fc1.bias",
    "blocks.1.fc2.weight",
    "blocks.1.fc2.bias",
)


# ---------------------------------------------------------------------------
# recipe / checkpoint helpers
# ---------------------------------------------------------------------------


def recipe(epochs: int) -> dict[str, Any]:
    out = dict(D.RECIPE)
    out.update(
        {
            "round": C.ROUND_ID,
            "protocol_id": C.PROTOCOL_ID,
            "arm": C.ARM,
            "role": "FIXED1 with nonlinear conditional response to the receiver's fixed h0",
            "seed": int(C.SEED),
            "horizon": int(epochs),
            "prefix_of_frozen_40epoch_schedule": True,
            "cond_scale": float(C.COND_SCALE),
            "parameters": int(C.HIST_PARAMETERS),
            "widths": dict(D.BC.config_for_scale(2)),
            "eval_cadence": "every epoch: full official Train (AP/BCE) + full official Valid (AP/BCE/per-task)",
            "selection": "highest full official Valid macro AP within epochs 1..12, ties -> earlier epoch",
            "optimizer": "AdamW",
            "scheduler": "1-epoch linear warmup 3e-5->3e-4, then per-step cosine over the frozen 40 epochs (prefix only)",
            "batch_size": int(C.BATCH_SIZE),
            "steps_per_epoch": int(C.STEPS_PER_EPOCH),
            "learning_rate": 3e-4,
            "warmup_start_lr": 3e-5,
            "end_lr": 1e-5,
            "weight_decay": 1e-3,
            "dropout": 0.1,
            "gradient_clip": 5.0,
            "loss": "masked BCEWithLogitsLoss over observed entries only",
            "precision": "fp32",
            "test_policy": "official Test labels never read; no Test evaluation in this round",
            "test_used_for_selection": False,
        }
    )
    return out


def checkpoint_payload(
    *,
    epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    model_audit: Mapping[str, Any],
    plan: Mapping[str, Any],
    valid_ap: float | None,
    kind: str,
    epochs: int,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rng = C.capture_rng_state()
    payload: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKPOINT,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "arm": C.ARM,
        "seed": int(C.SEED),
        "horizon": int(epochs),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "checkpoint_kind": kind,
        "dataset": D.DATASET,
        "n_outputs": int(C.N_TASKS),
        "parameters": int(model_audit["parameters"]["total"]),
        "state_dict": D.state_cpu(model),
        "optimizer_state_dict": D.optimizer_state_cpu(optimizer),
        "optimizer": "AdamW",
        "scheduler_state": {
            "kind": "scratch_warmup_cosine_40epoch_prefix",
            "global_step": int(global_step),
            "total_steps_40_epochs": int(D.TOTAL_STEPS_40),
            "steps_per_epoch": int(C.STEPS_PER_EPOCH),
            "lr_now": [float(g["lr"]) for g in optimizer.param_groups],
        },
        "rng_state": rng,
        "rng_state_hashes": C.rng_state_hashes(rng),
        "batch_plan": dict(plan),
        "model_audit": dict(model_audit),
        "feature_spec_hash": D.SOURCE["feature_spec_hash"],
        "norm_fingerprint": D.SOURCE["norm_fingerprint"],
        "split_partition_sha256": D.SOURCE["split_partition_sha256"],
        "label_artifact_sha256": D.SOURCE["label_artifact_sha256"],
        "valid_ap": None if valid_ap is None else float(valid_ap),
        "selection_metric": "full official Valid macro AP (official OGB Evaluator)",
        "recipe": recipe(int(epochs)),
        "environment": C.environment(),
        "git_commit": C.git_commit(),
        "created_utc": C.utcnow(),
        "test_role": "UNUSED — official Test never accessed",
        "test_used_for_selection": False,
    }
    if extra:
        payload.update(dict(extra))
    return payload


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train(
    task: Any,
    *,
    out_dir: Path,
    device: torch.device,
    epochs: int,
    soft_seconds: float,
    hard_seconds: float,
    cond_scale: float,
    wall_start: float,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    started_utc = C.utcnow()
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(epochs)
    if epochs != C.EPOCHS:
        raise RuntimeError(f"this screen is frozen at {C.EPOCHS} epochs, got {epochs}")
    gpu_start = D.gpu_occupancy()

    model, model_audit = M.build_cr_model(
        task.spec, task.norm, C.N_TASKS, seed=C.SEED, device=device, cond_scale=cond_scale
    )
    model_audit = dict(model_audit)
    if not model_audit["initial_state_matches_historical_FIXED1_seed0"]:
        raise RuntimeError("initial state does not match the historical FIXED1 seed-0 state")
    optimizer, opt_audit = T.build_optimizer(model)
    plan, plan_audit = D.plan_for_seed(task, C.SEED)
    if plan[0]["global_plan_sha256"] != C.FROZEN_PLAN_SHA256:
        raise RuntimeError("order plan hash drifted from the frozen seed-0 plan")
    seed_info = D.seed_everything(C.SEED)
    rng_start_hashes = C.rng_state_hashes(C.capture_rng_state())

    C.write_json(
        out_dir / "training_order.json",
        {"plan": D.plan_meta(plan, epochs, C.SEED), **plan_audit},
    )

    stager = T.PinnedStager(device, depth=2)
    watchdog = T.Watchdog(float(hard_seconds))
    clip = float(D.RECIPE["gradient_clip"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    # ---- real-batch forward/backward gate on the actual device (eval mode:
    # no dropout, no RNG consumption), before the first optimizer step.
    first_rows = plan[0]["batches"][0].tolist()
    check_batch = stager.batch(D.PC.collate(task.cache, first_rows))
    check_y = stager.labels(task.labels[np.asarray(first_rows, dtype=np.int64)])
    model.eval()
    with torch.enable_grad():
        check_logits = model(check_batch)
        check_loss = T.MET.masked_bce_loss(check_logits, check_y)
        check_loss.backward()
    grad_sq = 0.0
    n_grad = 0
    n_nonfinite = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        n_grad += 1
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            n_nonfinite += 1
        grad_sq += float(g.float().pow(2).sum().item())
    first_batch_check = {
        "rows": len(first_rows),
        "logits_finite": bool(torch.isfinite(check_logits).all().item()),
        "loss_finite": bool(math.isfinite(float(check_loss.detach()))),
        "loss": float(check_loss.detach()),
        "n_parameter_grads": int(n_grad),
        "n_nonfinite_gradients": int(n_nonfinite),
        "grad_norm_total": float(math.sqrt(grad_sq)),
        "dropout_mode": "eval (RNG untouched)",
    }
    first_batch_check["passed"] = bool(
        first_batch_check["logits_finite"]
        and first_batch_check["loss_finite"]
        and n_grad == len(list(model.parameters()))
        and n_nonfinite == 0
        and math.isfinite(first_batch_check["grad_norm_total"])
    )
    optimizer.zero_grad(set_to_none=True)
    model.train()
    if not first_batch_check["passed"]:
        raise RuntimeError(f"real-batch forward/backward gate failed: {first_batch_check}")

    diag = T.diagnostic_batch(task, device)
    hist = C.historical_reference(epochs)
    hist_lr = C.lr_prefix(epochs)

    curve_rows: list[dict[str, Any]] = []
    per_task_rows: list[dict[str, Any]] = []
    usage_history: list[dict[str, Any]] = []
    rng_epoch_hashes: list[dict[str, Any]] = []
    lr_prefix_matches: list[bool] = []

    curve_path = out_dir / "train_curve.csv"
    per_task_path = out_dir / "per_task_ap.csv"
    usage_path = out_dir / "structural_usage.json"
    best_path = out_dir / "checkpoint_best.pt"
    last_path = out_dir / "checkpoint_last.pt"
    final_path = out_dir / f"checkpoint_epoch{epochs}.pt"

    best_epoch: int | None = None
    best_valid_ap = -math.inf
    best_checkpoint_sha = ""
    last_checkpoint_sha = ""
    final_checkpoint_sha = ""
    eval_completed: list[int] = []
    gpu_peak_alloc = 0
    gpu_peak_reserved = 0
    clip_events_total = 0
    final_valid_report: dict[str, Any] | None = None
    stop_reason = "RUNNING"

    def update_peak() -> None:
        nonlocal gpu_peak_alloc, gpu_peak_reserved
        if device.type == "cuda":
            gpu_peak_alloc = max(gpu_peak_alloc, int(torch.cuda.max_memory_allocated(device)))
            gpu_peak_reserved = max(gpu_peak_reserved, int(torch.cuda.max_memory_reserved(device)))

    def evaluate_all(epoch: int, keep: bool) -> tuple[dict[str, Any], float]:
        before = C.rng_state_hashes(C.capture_rng_state())["combined_sha256"]
        model.eval()
        t0 = time.perf_counter()
        with torch.inference_mode():
            train_rep = D.evaluate_split(
                model, task, device, "train", per_task=keep, keep_logits=False,
                reason=f"epoch_{epoch}_full_train",
            )
            valid_rep = D.evaluate_split(
                model, task, device, "valid", per_task=True, keep_logits=keep,
                reason=f"epoch_{epoch}_full_valid",
            )
        seconds = float(time.perf_counter() - t0)
        after = C.rng_state_hashes(C.capture_rng_state())["combined_sha256"]
        if before != after:
            raise RuntimeError("evaluation moved the training RNG state")
        model.train()
        return {"train": train_rep, "valid": valid_rep}, seconds

    def record_per_task(epoch: int, reports: Mapping[str, Any]) -> None:
        for split in ("train", "valid"):
            rep = reports[split]
            if rep.get("per_task_ap") is None:
                continue
            for t, ap in enumerate(rep["per_task_ap"]):
                per_task_rows.append(
                    {
                        "epoch": int(epoch),
                        "split": split,
                        "task": int(t),
                        "ap": "" if ap is None else float(ap),
                        "observed": int(rep["observed"][t]),
                        "positive": int(rep["positive"][t]),
                        "negative": int(rep["negative"][t]),
                    }
                )

    for epoch in range(1, epochs + 1):
        if watchdog.stop.is_set():
            stop_reason = "HARD_WALL_LIMIT"
            break
        if time.perf_counter() - t_start > float(soft_seconds):
            stop_reason = "SOFT_WALL_LIMIT"
            break
        model.train()
        t_epoch = time.perf_counter()
        batches = plan[epoch - 1]["batches"]
        losses: list[float] = []
        step_times: list[float] = []
        grad_norms_total: list[float] = []
        grad_acc: dict[str, list[float]] = {name: [] for name in GRAD_TENSORS}
        new_total_epoch: list[float] = []
        w2_total_epoch: list[float] = []
        clip_events_epoch = 0
        aborted = False
        for rows in batches:
            if watchdog.stop.is_set():
                aborted = True
                break
            t0 = time.perf_counter()
            batch = stager.batch(D.PC.collate(task.cache, rows.tolist()))
            y = stager.labels(task.labels[rows])
            out = T.train_step(
                model, optimizer, batch, y, global_step=len(curve_rows) * C.STEPS_PER_EPOCH + len(losses),
                clip=clip, audit_new=True,
            )
            losses.append(out["loss"])
            grad_norms_total.append(out["grad_norm"])
            clip_events_epoch += int(out["clipped"])
            new_total_epoch.append(float(out["grad_norm_new_total"]))
            w2_total_epoch.append(float(out["grad_norm_w2_total"]))
            for name in GRAD_TENSORS:
                value = out["new_grads"].get(name)
                if value is not None:
                    grad_acc[name].append(float(value))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times.append(float(time.perf_counter() - t0))
        if aborted:
            stop_reason = "HARD_WALL_LIMIT"
            C.log(f"[{C.ARM}] hard wall limit during epoch {epoch}; partial epoch discarded")
            break

        train_seconds = float(time.perf_counter() - t_epoch)
        arr = np.asarray(step_times, dtype=np.float64)
        is_final = epoch == epochs
        reports, eval_seconds = evaluate_all(epoch, keep=is_final)
        eval_completed.append(int(epoch))
        valid_ap = float(reports["valid"]["ap"])
        lr_now = float(optimizer.param_groups[0]["lr"])
        lr_prefix_matches.append(bool(abs(lr_now - hist_lr[epoch - 1]) <= 1e-15))
        strict = best_epoch is None or valid_ap > float(best_valid_ap)
        if strict:
            best_epoch = int(epoch)
            best_valid_ap = valid_ap
            payload = checkpoint_payload(
                epoch=epoch, global_step=len(curve_rows) * C.STEPS_PER_EPOCH + len(losses),
                model=model, optimizer=optimizer, model_audit=model_audit,
                plan=D.plan_meta(plan, epoch, C.SEED), valid_ap=best_valid_ap,
                kind="best_valid_ap", epochs=epochs,
                extra={
                    "optimizer_state_audit": opt_audit,
                    "valid_report_summary": {
                        k: reports["valid"][k]
                        for k in ("ap", "bce", "logits_sha256", "probs_sha256", "n_tasks_scored")
                    },
                },
            )
            best_checkpoint_sha = T._atomic_save(payload, best_path)
        record_per_task(epoch, reports)
        if is_final:
            final_valid_report = reports["valid"]
        usage = DSM.usage_metrics(model, diag)
        usage_history.append({"epoch": int(epoch), "global_step": len(curve_rows) * C.STEPS_PER_EPOCH + len(losses), **usage})
        rng_hashes = C.rng_state_hashes(C.capture_rng_state())
        rng_epoch_hashes.append({"epoch": int(epoch), **rng_hashes})
        update_peak()
        cumulative = float(time.perf_counter() - t_start)

        def _mean(values: Sequence[float]) -> float | None:
            return float(np.mean(values)) if len(values) else None

        row = {
            "epoch": int(epoch),
            "global_step": int(len(curve_rows) * C.STEPS_PER_EPOCH + len(losses)),
            "steps_per_epoch": int(len(batches)),
            "learning_rate": lr_now,
            "train_bce_step_mean": float(np.mean(losses)) if losses else float("nan"),
            "train_bce": float(reports["train"]["bce"]),
            "train_ap": float(reports["train"]["ap"]),
            "valid_bce": float(reports["valid"]["bce"]),
            "valid_ap": valid_ap,
            "n_tasks_scored_valid": int(reports["valid"]["n_tasks_scored"]),
            "epoch_train_seconds": train_seconds,
            "train_eval_seconds": float(reports["train"]["seconds"]),
            "valid_seconds": float(reports["valid"]["seconds"]),
            "epoch_seconds": float(time.perf_counter() - t_epoch),
            "cumulative_seconds": cumulative,
            "step_ms_mean": float(arr.mean() * 1e3) if arr.size else float("nan"),
            "step_ms_p50": float(np.percentile(arr, 50) * 1e3) if arr.size else float("nan"),
            "step_ms_p90": float(np.percentile(arr, 90) * 1e3) if arr.size else float("nan"),
            "steps_per_second": float(len(step_times) / train_seconds) if train_seconds > 0 else float("nan"),
            "gpu_peak_allocated_bytes": int(gpu_peak_alloc),
            "gpu_peak_reserved_bytes": int(gpu_peak_reserved),
            "grad_norm_max": float(max(grad_norms_total)) if grad_norms_total else None,
            "grad_norm_mean": float(np.mean(grad_norms_total)) if grad_norms_total else None,
            "gradient_clip_events": int(clip_events_epoch),
            "best_epoch_so_far": None if best_epoch is None else int(best_epoch),
            "best_valid_ap_so_far": None if best_epoch is None else float(best_valid_ap),
            "is_best": bool(strict),
            "R1": usage.get("R1"),
            "R2": usage.get("R2"),
            "Rtotal": usage.get("Rtotal"),
            "rms_h1_minus_h0": usage.get("rms_h1_minus_h0"),
            "rms_h2_minus_h1": usage.get("rms_h2_minus_h1"),
            "fc2_norm_blocks0": (usage.get("fc2_weight_norm") or {}).get("blocks.0"),
            "fc2_norm_blocks1": (usage.get("fc2_weight_norm") or {}).get("blocks.1"),
            "bond_proj_weight_norm": usage.get("bond_proj_weight_norm"),
            "cos_h0_h1": usage.get("cos_h0_h1"),
            "n_directed_edges": usage.get("n_directed_edges"),
            "mean_degree": usage.get("mean_degree"),
            "max_degree": usage.get("max_degree"),
            "grad_norm_bond_proj": _mean(grad_acc.get("bond_proj.weight", [])),
            "grad_norm_blocks0_fc1": _mean(grad_acc.get("blocks.0.fc1.weight", [])),
            "grad_norm_blocks0_fc2": _mean(grad_acc.get("blocks.0.fc2.weight", [])),
            "grad_norm_blocks1_fc1": _mean(grad_acc.get("blocks.1.fc1.weight", [])),
            "grad_norm_blocks1_fc2": _mean(grad_acc.get("blocks.1.fc2.weight", [])),
            "grad_norm_new_total": _mean(new_total_epoch),
            "grad_norm_w2_total": _mean(w2_total_epoch),
            "rng_cpu_sha256": rng_hashes["torch_cpu_sha256"],
            "rng_cuda_sha256": "|".join(rng_hashes["torch_cuda_sha256"]),
        }
        curve_rows.append(row)
        clip_events_total += int(clip_events_epoch)
        T._write_csv(curve_path, CURVE_FIELDS, curve_rows)
        T._write_csv(per_task_path, T.PER_TASK_FIELDS, per_task_rows)
        C.write_json(
            usage_path,
            {
                "schema": "scrp-structural-usage-v1",
                "round_id": C.ROUND_ID,
                "arm": C.ARM,
                "diagnostic_rows": int(D.DIAG_VALID_ROWS),
                "diagnostic_batch": "first official Validation rows, eval mode",
                "history": usage_history,
            },
        )
        C.log(
            f"[{C.ARM}] ep {epoch}/{epochs} bce {row['train_bce_step_mean']:.6f} "
            f"trainAP {row['train_ap']:.6f} validAP {valid_ap:.6f} LR {lr_now:.6e} "
            f"train {train_seconds:.1f}s eval {eval_seconds:.1f}s {'*best*' if strict else ''}"
        )

        if is_final:
            final_payload = checkpoint_payload(
                epoch=epoch, global_step=len(curve_rows) * C.STEPS_PER_EPOCH,
                model=model, optimizer=optimizer, model_audit=model_audit,
                plan=D.plan_meta(plan, epoch, C.SEED), valid_ap=valid_ap,
                kind=f"epoch{epochs}_horizon_endpoint", epochs=epochs,
                extra={
                    "optimizer_state_audit": opt_audit,
                    "consumed_epochs": int(epoch),
                    "consumed_steps": int(len(curve_rows) * C.STEPS_PER_EPOCH),
                    "status_at_save": "COMPLETED",
                    "valid_per_task_ap": reports["valid"].get("per_task_ap"),
                },
            )
            final_checkpoint_sha = T._atomic_save(final_payload, final_path)
            np.save(out_dir / "valid_logits_final.npy", reports["valid"]["logits"].astype(np.float32))
        last_payload = checkpoint_payload(
            epoch=epoch, global_step=len(curve_rows) * C.STEPS_PER_EPOCH,
            model=model, optimizer=optimizer, model_audit=model_audit,
            plan=D.plan_meta(plan, epoch, C.SEED), valid_ap=valid_ap,
            kind="last_epoch_resumable", epochs=epochs,
            extra={"status_at_save": "RUNNING_OR_COMPLETED", "optimizer_state_audit": opt_audit},
        )
        last_checkpoint_sha = T._atomic_save(last_payload, last_path)
        if watchdog.stop.is_set():
            stop_reason = "HARD_WALL_LIMIT"
            break

    watchdog.cancel()
    stager.release()

    expected_epochs = list(range(1, epochs + 1))
    completed = (
        len(eval_completed) == epochs
        and sorted(eval_completed) == expected_epochs
        and bool(final_checkpoint_sha)
    )
    status = "COMPLETED" if completed else "INCOMPLETE"
    if completed:
        stop_reason = "COMPLETED"
    elif stop_reason == "RUNNING":
        stop_reason = "MISSING_EPOCH"

    # ---- best checkpoint: aligned full-Valid predictions and per-task AP
    best_eval: dict[str, Any] | None = None
    if best_path.is_file():
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        t0 = time.perf_counter()
        with torch.inference_mode():
            brep = D.evaluate_split(
                model, task, device, "valid", per_task=True, keep_logits=True,
                reason="best_checkpoint_valid",
            )
        best_logits = brep["logits"].astype(np.float32)
        np.save(out_dir / "valid_logits_best.npy", best_logits)
        best_eval = {
            "epoch": int(payload["epoch"]),
            "seconds": float(time.perf_counter() - t0),
            "valid": {
                k: brep[k]
                for k in (
                    "ap", "bce", "logits_sha256", "probs_sha256", "n_tasks_scored",
                    "per_task_ap", "observed", "positive", "negative",
                )
            },
            "selection_metric": "valid.ap",
            "reported_valid_ap": float(best_valid_ap),
            "valid_ap_minus_recorded": float(brep["ap"]) - float(best_valid_ap),
            "test_role": "UNUSED — official Test never accessed",
        }
        C.write_json(out_dir / "best_checkpoint_eval.json", best_eval)
        # Re-scoring the same weights differs by ~1e-5 AP on GPU (atomic adds);
        # this is a corruption guard, not a bit-exactness claim.
        if abs(best_eval["valid_ap_minus_recorded"]) > 1e-4:
            raise RuntimeError(
                f"best-checkpoint Valid AP {brep['ap']} != recorded {best_valid_ap}"
            )

    # ---- aligned Valid predictions (official split row order)
    valid_rows = np.ascontiguousarray(task.valid_rows, dtype=np.int64)
    rows_sha = C.sha256_bytes(valid_rows.tobytes())
    np.save(out_dir / "valid_row_ids.npy", valid_rows)
    predictions: dict[str, Any] = {
        "schema": "scrp-valid-predictions-v1",
        "round_id": C.ROUND_ID,
        "row_order": "task.valid_rows, frozen official scaffold split (positional)",
        "valid_row_ids_file": C.track_rel(out_dir / "valid_row_ids.npy"),
        "valid_row_ids_sha256": rows_sha,
        "n_rows": int(valid_rows.size),
        "n_tasks": int(C.N_TASKS),
        "best": None,
        "final": None,
        "test_accessed": False,
    }
    if (out_dir / "valid_logits_best.npy").is_file():
        arr = np.load(out_dir / "valid_logits_best.npy")
        predictions["best"] = {
            "epoch": int(best_epoch),
            "file": C.track_rel(out_dir / "valid_logits_best.npy"),
            "sha256": C.sha256_file(out_dir / "valid_logits_best.npy"),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
    if (out_dir / "valid_logits_final.npy").is_file():
        arr = np.load(out_dir / "valid_logits_final.npy")
        predictions["final"] = {
            "epoch": int(eval_completed[-1]) if eval_completed else None,
            "file": C.track_rel(out_dir / "valid_logits_final.npy"),
            "sha256": C.sha256_file(out_dir / "valid_logits_final.npy"),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
    if predictions["best"] and predictions["final"]:
        a = np.load(out_dir / "valid_logits_best.npy")
        b = np.load(out_dir / "valid_logits_final.npy")
        predictions["best_equals_final"] = bool(
            predictions["best"]["sha256"] == predictions["final"]["sha256"]
            or (a.shape == b.shape and np.allclose(a, b, atol=1e-6))
        )
    C.write_json(out_dir / "valid_predictions.json", predictions)

    curve_sha = T._write_csv(curve_path, CURVE_FIELDS, curve_rows)
    per_task_sha = T._write_csv(per_task_path, T.PER_TASK_FIELDS, per_task_rows)
    train_stage_seconds = float(time.perf_counter() - t_start)
    wall_seconds_total = float(time.perf_counter() - wall_start)
    final_row = curve_rows[-1] if curve_rows else {}
    valid_aps = [float(r["valid_ap"]) for r in curve_rows]
    curve_finite = all(math.isfinite(float(r["valid_ap"])) and math.isfinite(float(r["train_ap"])) for r in curve_rows)
    grad_finite = all(
        (r["grad_norm_max"] is None or math.isfinite(float(r["grad_norm_max"])))
        and (r["grad_norm_mean"] is None or math.isfinite(float(r["grad_norm_mean"])))
        for r in curve_rows
    )
    test_finite = int(np.isfinite(np.asarray(task.labels[task.test_rows])).sum())
    training_checks = {
        "complete_12_epochs": bool(completed),
        "initial_state_matches_historical_FIXED1_seed0": bool(
            model_audit["initial_state_matches_historical_FIXED1_seed0"]
        ),
        "parameter_count_matches": bool(model_audit["parameters"]["total"] == C.HIST_PARAMETERS),
        "plan_global_sha256_matches_frozen": bool(
            plan[0]["global_plan_sha256"] == C.FROZEN_PLAN_SHA256
        ),
        "learning_rate_prefix_matches_historical_all_epochs": bool(
            len(lr_prefix_matches) == epochs and all(lr_prefix_matches)
        ),
        "real_batch_forward_backward_finite": bool(first_batch_check["passed"]),
        "curve_values_finite": bool(curve_finite),
        "gradient_norms_finite": bool(grad_finite),
        "official_test_labels_finite_entries": test_finite,
        "official_test_never_evaluated": True,
    }
    training_checks["all_pass"] = bool(
        training_checks["complete_12_epochs"]
        and training_checks["initial_state_matches_historical_FIXED1_seed0"]
        and training_checks["parameter_count_matches"]
        and training_checks["plan_global_sha256_matches_frozen"]
        and training_checks["learning_rate_prefix_matches_historical_all_epochs"]
        and training_checks["real_batch_forward_backward_finite"]
        and training_checks["curve_values_finite"]
        and training_checks["gradient_norms_finite"]
        and test_finite == 0
        and training_checks["official_test_never_evaluated"]
    )

    run = {
        "schema": C.SCHEMA_RUN,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "arm": C.ARM,
        "seed": int(C.SEED),
        "horizon": int(epochs),
        "status": status,
        "stop_reason": stop_reason,
        "dataset": D.DATASET,
        "n_outputs": int(C.N_TASKS),
        "parameters": int(model_audit["parameters"]["total"]),
        "epochs_run": int(len(eval_completed)),
        "global_steps_run": int(len(curve_rows) * C.STEPS_PER_EPOCH),
        "eval_epochs_completed": sorted(eval_completed),
        "model_audit": model_audit,
        "optimizer_state_audit": opt_audit,
        "batch_plan": D.plan_meta(plan, len(curve_rows), C.SEED),
        "plan_identity": plan_audit,
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "best_valid_ap": None if not valid_aps else float(max(valid_aps)),
        "horizon_endpoint": {
            "epoch": int(eval_completed[-1]) if eval_completed else None,
            "valid_ap": final_row.get("valid_ap"),
            "valid_bce": final_row.get("valid_bce"),
            "train_ap": final_row.get("train_ap"),
            "train_bce": final_row.get("train_bce"),
        },
        "best_checkpoint_eval": best_eval,
        "best_checkpoint": C.track_rel(best_path) if best_path.is_file() else None,
        "best_checkpoint_sha256": best_checkpoint_sha or None,
        "horizon_checkpoint": C.track_rel(final_path) if final_path.is_file() else None,
        "horizon_checkpoint_sha256": final_checkpoint_sha or None,
        "last_checkpoint": C.track_rel(last_path) if last_path.is_file() else None,
        "last_checkpoint_sha256": last_checkpoint_sha or None,
        "curve": C.track_rel(curve_path),
        "curve_sha256": curve_sha,
        "per_task_ap": C.track_rel(per_task_path),
        "per_task_ap_sha256": per_task_sha,
        "structural_usage": C.track_rel(usage_path),
        "structural_usage_sha256": C.sha256_file(usage_path),
        "valid_logits_best": C.track_rel(out_dir / "valid_logits_best.npy") if (out_dir / "valid_logits_best.npy").is_file() else None,
        "valid_logits_final": C.track_rel(out_dir / "valid_logits_final.npy") if (out_dir / "valid_logits_final.npy").is_file() else None,
        "valid_predictions": C.track_rel(out_dir / "valid_predictions.json"),
        "recipe": recipe(epochs),
        "model_dropout": float(getattr(model, "drop").p),
        "precision": "fp32",
        "cond_scale": float(cond_scale),
        "tf32": {
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "grad_clip": clip,
        "grad_clip_events": int(clip_events_total),
        "train_stage_seconds": train_stage_seconds,
        "wall_seconds_total": wall_seconds_total,
        "gpu_hours_total": wall_seconds_total / 3600.0,
        "train_seconds": float(sum(float(r.get("epoch_train_seconds") or 0.0) for r in curve_rows)),
        "eval_seconds": float(
            sum(float(r.get("epoch_seconds") or 0.0) - float(r.get("epoch_train_seconds") or 0.0) for r in curve_rows)
        ),
        "gpu_peak_allocated_bytes": int(gpu_peak_alloc),
        "gpu_peak_reserved_bytes": int(gpu_peak_reserved),
        "soft_seconds": float(soft_seconds),
        "hard_seconds": float(hard_seconds),
        "environment": C.environment(),
        "host_facts": D.host_facts(),
        "gpu_occupancy_start": gpu_start,
        "git_commit": C.git_commit(),
        "git_state": C.git_state(),
        "seed_state": seed_info,
        "rng_state_hashes_start": rng_start_hashes,
        "rng_state_hashes_end": C.rng_state_hashes(C.capture_rng_state()),
        "rng_epoch_hashes": rng_epoch_hashes,
        "started_utc": started_utc,
        "finished_utc": C.utcnow(),
        "first_batch_check": first_batch_check,
        "training_checks": training_checks,
        "test_role": "UNUSED — official Test never accessed",
        "test_used_for_selection": False,
        "test_scored_every_epoch": False,
        "test_accessed": False,
        "historical_reference": {
            "source_curve": hist["source_curve"],
            "source_curve_sha256": hist["source_curve_sha256"],
            "frozen_values": hist["frozen_values"],
        },
    }
    C.write_json(out_dir / "run.json", run)
    C.log(
        f"done arm={C.ARM} seed={C.SEED} status={status} epochs={len(eval_completed)}/{epochs} "
        f"best_epoch={best_epoch} best_valid={best_valid_ap} gpu_hours_total={run['gpu_hours_total']:.4f}"
    )
    return run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--soft-seconds", type=float, default=2700.0)
    parser.add_argument("--hard-seconds", type=float, default=3050.0)
    parser.add_argument("--cond-scale", type=float, default=C.COND_SCALE)
    args = parser.parse_args(argv)
    wall_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        C.write_json(out_dir / "run.json", {
            "schema": C.SCHEMA_RUN, "round_id": C.ROUND_ID, "arm": C.ARM,
            "seed": C.SEED, "status": "INCOMPLETE", "stop_reason": "CUDA_UNAVAILABLE",
            "finished_utc": C.utcnow(),
        })
        return 2
    try:
        task = C.D.SD.load_task()
        if int(np.isfinite(np.asarray(task.labels[task.test_rows])).sum()) != 0:
            raise RuntimeError("official Test labels are exposed; refusing to continue")
        if task.spec.hash() != D.SOURCE["feature_spec_hash"]:
            raise RuntimeError("feature spec hash drifted")
        if task.norm["norm_fingerprint"] != D.SOURCE["norm_fingerprint"]:
            raise RuntimeError("Train-only normalisation fingerprint drifted")
        if task.split_partition_sha256 != D.SOURCE["split_partition_sha256"]:
            raise RuntimeError("split partition hash drifted")
        if task.label_artifact_sha256 != D.SOURCE["label_artifact_sha256"]:
            raise RuntimeError("label artifact hash drifted")
        run = train(
            task,
            out_dir=out_dir,
            device=device,
            epochs=int(args.epochs),
            soft_seconds=float(args.soft_seconds),
            hard_seconds=float(args.hard_seconds),
            cond_scale=float(args.cond_scale),
            wall_start=wall_start,
        )
        return 0 if run["status"] == "COMPLETED" else 3
    except Exception as exc:  # noqa: BLE001
        C.write_json(out_dir / "run.json", {
            "schema": C.SCHEMA_RUN,
            "round_id": C.ROUND_ID,
            "protocol_id": C.PROTOCOL_ID,
            "arm": C.ARM,
            "seed": int(C.SEED),
            "horizon": int(args.epochs),
            "status": "FAILED",
            "stop_reason": type(exc).__name__,
            "detail": str(exc),
            "traceback": traceback.format_exc(),
            "environment": C.environment(),
            "finished_utc": C.utcnow(),
            "wall_seconds_total": float(time.perf_counter() - wall_start),
        })
        C.log(f"FAILED arm={C.ARM}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
