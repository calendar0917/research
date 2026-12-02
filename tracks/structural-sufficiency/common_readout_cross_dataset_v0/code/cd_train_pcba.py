"""Formal PCBA-COMMON-s0 training (25-epoch prefix of the frozen 40-epoch plan).

Inherited, unchanged: W2 scratch recipe (AdamW, betas, eps, wd 1e-3, peak LR
3e-4, 1-epoch linear warm-up from 3e-5, per-step cosine to 1e-5 over the
**40-epoch** horizon of 109,520 updates, clip 5.0, fp32, dropout 0.10), the
frozen seed-0 batch plan (global sha256 ``06f437…``), the observed-entry masked
BCE and the official OGB macro AP.

This round executes exactly the first 25 epochs (68,450 updates) of that
schedule.  The cosine is *not* re-normalised to 25 epochs: at the final update
the learning rate is still above ``min_lr`` by construction.

Every epoch: full Train loss, full official Valid AP, resumable state
(optimizer + scheduler + RNG + progress).  The best Valid AP checkpoint is kept
on strict improvement (ties keep the earlier epoch); the epoch-25 checkpoint is
kept as final.  Full Train AP is computed only for the best and final
checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import threading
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

import cd_common as C  # noqa: E402
import cd_data as D  # noqa: E402
import cd_models as M  # noqa: E402
from pf_pipeline import PinnedStager  # noqa: E402

CURVE_FIELDS = [
    "epoch",
    "global_step",
    "updates_this_epoch",
    "learning_rate",
    "train_bce",
    "valid_ap",
    "valid_bce",
    "n_tasks_scored",
    "n_tasks_with_observed_labels",
    "epoch_train_seconds",
    "epoch_valid_seconds",
    "epoch_seconds",
    "cumulative_seconds",
    "step_ms_mean",
    "step_ms_p50",
    "steps_per_second",
    "gpu_peak_allocated_bytes",
    "gpu_peak_reserved_bytes",
    "grad_norm_max",
    "grad_norm_mean",
    "gradient_clip_events",
    "best_epoch_so_far",
    "best_valid_ap_so_far",
    "is_best",
]
PER_TASK_FIELDS = [
    "epoch",
    "task",
    "ap",
    "observed",
    "positive",
    "negative",
    "train_observed",
    "train_positive",
]


# ---------------------------------------------------------------------------
# the single training step (identical arithmetic to the historical one)
# ---------------------------------------------------------------------------


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, Any],
    y: torch.Tensor,
    *,
    global_step: int,
    clip: float,
) -> dict[str, Any]:
    lr = C.BM.set_lrs(optimizer, step=int(global_step))
    logits = model(batch)
    if tuple(logits.shape) != (int(y.shape[0]), int(C.PCBA["n_out"])):
        raise RuntimeError(
            f"model output {tuple(logits.shape)} != {(int(y.shape[0]), int(C.PCBA['n_out']))}"
        )
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"non-finite logits at step {global_step}")
    loss = C.MET.masked_bce_loss(logits, y)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite loss at step {global_step}: {float(loss)}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
    if not math.isfinite(gnorm):
        raise RuntimeError(f"non-finite gradient norm at step {global_step}")
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "grad_norm": gnorm,
        "lr": lr,
        "clipped": bool(gnorm > clip),
    }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class Watchdog:
    def __init__(self, hard_seconds: float):
        self.hard_seconds = float(hard_seconds)
        self.stop = threading.Event()
        self.fired_at: float | None = None
        self._t0 = time.perf_counter()
        self._timer = threading.Timer(self.hard_seconds, self._fire)
        self._timer.daemon = True
        self._timer.start()

    def _fire(self) -> None:
        self.fired_at = time.perf_counter() - self._t0
        self.stop.set()

    def cancel(self) -> None:
        self._timer.cancel()


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in fields})
    return C.sha256_file(path)


def _atomic_save(payload: Mapping[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), tmp)
    os.replace(tmp, path)
    return C.sha256_file(path)


def scheduler_state(global_step: int, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    return {
        "kind": "scratch_warmup_cosine_40epoch_prefix",
        "global_step": int(global_step),
        "schedule_total_steps": int(C.PCBA["schedule_total_updates"]),
        "steps_per_epoch": int(C.PCBA["steps_per_epoch"]),
        "lr_now": [float(g["lr"]) for g in optimizer.param_groups],
        "lr_at_step_0": float(C.scheduled_lr(0, phase=3, kind="all")),
        "lr_at_final_step": float(
            C.scheduled_lr(int(C.PCBA["total_updates"]) - 1, phase=3, kind="all")
        ),
        "lr_at_schedule_end": float(
            C.scheduled_lr(int(C.PCBA["schedule_total_updates"]), phase=3, kind="all")
        ),
        "compressed_to_25_epochs": False,
    }


def checkpoint_payload(
    *,
    epoch: int,
    global_step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    rng_state: Mapping[str, Any],
    plan_audit: Mapping[str, Any],
    model_audit: Mapping[str, Any],
    valid_ap: float | None,
    valid_report: Mapping[str, Any] | None,
    kind: str,
    curve_rows: Sequence[Mapping[str, Any]],
    per_task_rows: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKPOINT,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "unit": C.PCBA["unit"],
        "dataset": C.PCBA["dataset"],
        "seed": int(C.PCBA["seed"]),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "checkpoint_kind": kind,
        "n_outputs": int(C.PCBA["n_out"]),
        "parameters": int(model_audit["parameters"]["n_parameters"]),
        "state_dict": C.BM.state_cpu(model),
        "optimizer_state_dict": C.BM.optimizer_state_cpu(optimizer),
        "optimizer": "AdamW",
        "scheduler_state": scheduler_state(global_step, optimizer),
        "rng_state": rng_state,
        "rng_state_hashes": C.rng_state_hashes(rng_state),
        "batch_plan": dict(plan_audit),
        "model_audit": dict(model_audit),
        "feature_spec_hash": C.BC.SOURCE["feature_spec_hash"],
        "norm_fingerprint": C.BC.SOURCE["norm_fingerprint"],
        "split_partition_sha256": C.BC.SOURCE["split_partition_sha256"],
        "label_artifact_sha256": C.BC.SOURCE["label_artifact_sha256"],
        "valid_ap": None if valid_ap is None else float(valid_ap),
        "valid_report_summary": None
        if valid_report is None
        else {
            "ap": float(valid_report["ap"]),
            "valid_bce": float(valid_report["bce"]),
            "n_tasks_scored": int(valid_report["n_tasks_scored"]),
            "valid_logits_sha256": valid_report["logits_sha256"],
        },
        "recipe": dict(C.PCBA),
        "curve_rows": [dict(r) for r in curve_rows],
        "per_task_rows": [dict(r) for r in per_task_rows],
        "environment": C.environment(),
        "git_commit": C.git_commit(),
        "created_utc": C.utcnow(),
        "test_evaluated": False,
        "test_policy": (
            "official Test is an exposed engineering comparison set; labels are read "
            "only after the post-training prediction freeze"
        ),
    }
    if extra:
        payload.update(dict(extra))
    return payload


def restore(
    payload: Mapping[str, Any], model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    if payload.get("schema") != C.SCHEMA_CHECKPOINT:
        raise RuntimeError(f"checkpoint schema {payload.get('schema')} != {C.SCHEMA_CHECKPOINT}")
    if payload.get("round_id") != C.ROUND_ID or payload.get("unit") != C.PCBA["unit"]:
        raise RuntimeError("checkpoint belongs to a different round/unit")
    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    steps = sorted(
        {
            float(v["step"].detach().cpu().item()) if torch.is_tensor(v["step"]) else float(v["step"])
            for v in optimizer.state_dict()["state"].values()
        }
    )
    if int(payload["global_step"]) > 0 and steps != [float(payload["global_step"])]:
        raise RuntimeError(f"restored AdamW steps {steps} != {payload['global_step']}")
    hashes = C.BM.restore_rng_state(payload["rng_state"])
    if hashes["combined_sha256"] != (payload.get("rng_state_hashes") or {}).get("combined_sha256"):
        raise RuntimeError("restored RNG state does not match the checkpoint hashes")
    return {
        "resumed_from_epoch": int(payload["epoch"]),
        "resumed_global_step": int(payload["global_step"]),
        "optimizer_state_restored": True,
        "rng_state_hashes": hashes,
        "curve_rows_restored": len(payload.get("curve_rows") or []),
        "per_task_rows_restored": len(payload.get("per_task_rows") or []),
    }


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train(
    task: Any,
    *,
    out_dir: Path,
    device: torch.device,
    epochs: int = int(C.PCBA["epochs"]),
    resume: Mapping[str, Any] | None = None,
    soft_seconds: float = 3600.0,
    hard_seconds: float = 5000.0,
    limit_batches: int | None = None,
    formal: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    started_utc = C.utcnow()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_start = C.gpu_occupancy()

    plan, plan_audit = D.pcba_plan(task, epochs=int(epochs))
    model, model_audit = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
    optimizer, opt_audit = C.BM.make_optimizer(model)

    if resume is None:
        seed_info = C.seed_everything(int(C.PCBA["seed"]))
        start_epoch = 1
        global_steps_run = 0
        curve_rows: list[dict[str, Any]] = []
        per_task_rows: list[dict[str, Any]] = []
        resume_audit = None
    else:
        resume_audit = restore(resume, model, optimizer)
        start_epoch = int(resume["epoch"]) + 1
        global_steps_run = int(resume["global_step"])
        curve_rows = [dict(r) for r in (resume.get("curve_rows") or [])]
        per_task_rows = [dict(r) for r in (resume.get("per_task_rows") or [])]
        saved = resume.get("batch_plan") or {}
        if saved.get("global_plan_sha256") != plan_audit["global_plan_sha256"]:
            raise RuntimeError("resumed plan does not match the frozen global plan")
        seed_info = {"resumed": True}
    rng_start_hashes = C.rng_state_hashes(C.capture_rng_state())

    C.write_json(
        out_dir / "training_order.json",
        {"plan": plan_audit, "limit_batches": limit_batches, "formal": bool(formal)},
    )

    stager = PinnedStager(device, depth=2)
    watchdog = Watchdog(hard_seconds)
    clip = float(C.PCBA["gradient_clip"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    counts = C.SD.task_counts(task)
    train_counts = counts["train"]

    curve_path = out_dir / "train_curve.csv"
    per_task_path = out_dir / "per_task_ap.csv"
    last_path = out_dir / "checkpoint_last.pt"
    best_path = out_dir / "checkpoint_best.pt"
    final_path = out_dir / f"checkpoint_epoch{int(epochs)}.pt"

    gpu_peak_alloc = 0
    gpu_peak_reserved = 0
    best_epoch: int | None = None
    best_ap = -math.inf
    best_sha = ""
    final_sha = ""
    last_sha = ""
    eval_completed: list[int] = []
    fixed_reports: dict[int, dict[str, Any]] = {}
    clip_events_total = 0
    epochs_run = int(start_epoch) - 1
    stop_reason = "RUNNING"

    def update_peak() -> None:
        nonlocal gpu_peak_alloc, gpu_peak_reserved
        if device.type == "cuda":
            gpu_peak_alloc = max(gpu_peak_alloc, int(torch.cuda.max_memory_allocated(device)))
            gpu_peak_reserved = max(gpu_peak_reserved, int(torch.cuda.max_memory_reserved(device)))

    def record_eval(epoch: int, report: Mapping[str, Any]) -> None:
        eval_completed.append(int(epoch))
        fixed_reports[int(epoch)] = {
            "ap": float(report["ap"]),
            "valid_bce": float(report["bce"]),
            "n_tasks_scored": int(report["n_tasks_scored"]),
            "n_tasks_with_observed_labels": int(report["n_tasks_with_observed_labels"]),
            "per_task_ap": report["per_task_ap"],
            "positive": report["positive"],
            "observed": report["observed"],
            "valid_logits_sha256": report["logits_sha256"],
            "step": int(global_steps_run),
        }
        for t, ap in enumerate(report["per_task_ap"]):
            per_task_rows.append(
                {
                    "epoch": int(epoch),
                    "task": int(t),
                    "ap": "" if ap is None else float(ap),
                    "observed": int(report["observed"][t]),
                    "positive": int(report["positive"][t]),
                    "negative": int(report["negative"][t]),
                    "train_observed": int(train_counts["observed"][t]),
                    "train_positive": int(train_counts["positive"][t]),
                }
            )
        update_peak()

    for epoch in range(int(start_epoch), int(epochs) + 1):
        if watchdog.stop.is_set():
            stop_reason = "HARD_WALL_LIMIT"
            break
        if time.perf_counter() - t_start > float(soft_seconds):
            stop_reason = "SOFT_WALL_LIMIT"
            break
        model.train()
        t_epoch = time.perf_counter()
        batches = plan[epoch - 1]["batches"]
        if limit_batches is not None:
            batches = batches[: int(limit_batches)]
        losses: list[float] = []
        step_times: list[float] = []
        grad_norms: list[float] = []
        clip_events_epoch = 0
        aborted = False
        for rows in batches:
            if watchdog.stop.is_set():
                aborted = True
                break
            t0 = time.perf_counter()
            batch = stager.batch(C.PC.collate(task.cache, rows.tolist()))
            y = stager.labels(task.labels[rows])
            out = train_step(model, optimizer, batch, y, global_step=global_steps_run, clip=clip)
            global_steps_run += 1
            losses.append(out["loss"])
            grad_norms.append(out["grad_norm"])
            clip_events_epoch += int(out["clipped"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_times.append(float(time.perf_counter() - t0))
        if aborted:
            stop_reason = "HARD_WALL_LIMIT"
            C.log(f"[pcba] hard wall limit during epoch {epoch}; partial epoch discarded")
            break

        train_seconds = float(time.perf_counter() - t_epoch)
        arr = np.asarray(step_times, dtype=np.float64)
        model.eval()
        t_eval = time.perf_counter()
        with torch.inference_mode():
            report = D.evaluate_pcba(model, task, device, "valid", batch_size=512)
        valid_seconds = float(time.perf_counter() - t_eval)
        strict = best_epoch is None or float(report["ap"]) > float(best_ap)
        if strict:
            best_epoch = int(epoch)
            best_ap = float(report["ap"])
            payload = checkpoint_payload(
                epoch=int(epoch),
                global_step=int(global_steps_run),
                model=model,
                optimizer=optimizer,
                rng_state=C.capture_rng_state(),
                plan_audit=plan_audit,
                model_audit=model_audit,
                valid_ap=best_ap,
                valid_report=report,
                kind="best_valid_ap",
                curve_rows=curve_rows,
                per_task_rows=per_task_rows,
                extra={"optimizer_state_audit": opt_audit, "formal_run": bool(formal)},
            )
            best_sha = _atomic_save(payload, best_path)
        record_eval(epoch, report)
        model.train()

        rng_hashes = C.rng_state_hashes(C.capture_rng_state())
        update_peak()
        epochs_run = int(epoch)
        row = {
            "epoch": int(epoch),
            "global_step": int(global_steps_run),
            "updates_this_epoch": int(len(step_times)),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_bce": float(np.mean(losses)) if losses else float("nan"),
            "valid_ap": float(report["ap"]),
            "valid_bce": float(report["bce"]),
            "n_tasks_scored": int(report["n_tasks_scored"]),
            "n_tasks_with_observed_labels": int(report["n_tasks_with_observed_labels"]),
            "epoch_train_seconds": train_seconds,
            "epoch_valid_seconds": valid_seconds,
            "epoch_seconds": float(time.perf_counter() - t_epoch),
            "cumulative_seconds": float(time.perf_counter() - t_start),
            "step_ms_mean": float(arr.mean() * 1e3) if arr.size else float("nan"),
            "step_ms_p50": float(np.percentile(arr, 50) * 1e3) if arr.size else float("nan"),
            "steps_per_second": float(len(step_times) / train_seconds) if train_seconds else float("nan"),
            "gpu_peak_allocated_bytes": int(gpu_peak_alloc),
            "gpu_peak_reserved_bytes": int(gpu_peak_reserved),
            "grad_norm_max": float(max(grad_norms)) if grad_norms else None,
            "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else None,
            "gradient_clip_events": int(clip_events_epoch),
            "best_epoch_so_far": int(best_epoch),
            "best_valid_ap_so_far": float(best_ap),
            "is_best": bool(strict),
        }
        curve_rows.append(row)
        clip_events_total += int(clip_events_epoch)
        write_csv(curve_path, CURVE_FIELDS, curve_rows)
        write_csv(per_task_path, PER_TASK_FIELDS, per_task_rows)
        C.log(
            f"[pcba] epoch {epoch}/{int(epochs)} bce {row['train_bce']:.6f} "
            f"validAP {row['valid_ap']:.6f} LR {row['learning_rate']:.3e} "
            f"train {train_seconds:.1f}s valid {valid_seconds:.1f}s"
            f"{' *best*' if strict else ''}"
        )

        if epoch == int(epochs):
            payload = checkpoint_payload(
                epoch=int(epoch),
                global_step=int(global_steps_run),
                model=model,
                optimizer=optimizer,
                rng_state=C.capture_rng_state(),
                plan_audit=plan_audit,
                model_audit=model_audit,
                valid_ap=float(report["ap"]),
                valid_report=report,
                kind=f"epoch{int(epochs)}_primary",
                curve_rows=curve_rows,
                per_task_rows=per_task_rows,
                extra={
                    "optimizer_state_audit": opt_audit,
                    "formal_run": bool(formal),
                    "status_at_save": "COMPLETED",
                    "best_epoch": int(best_epoch),
                    "best_valid_ap": float(best_ap),
                },
            )
            final_sha = _atomic_save(payload, final_path)

        payload_last = checkpoint_payload(
            epoch=int(epoch),
            global_step=int(global_steps_run),
            model=model,
            optimizer=optimizer,
            rng_state=C.capture_rng_state(),
            plan_audit=plan_audit,
            model_audit=model_audit,
            valid_ap=float(report["ap"]),
            valid_report=None,
            kind="last_epoch_resumable",
            curve_rows=curve_rows,
            per_task_rows=per_task_rows,
            extra={"status_at_save": "RUNNING_OR_COMPLETED", "formal_run": bool(formal)},
        )
        last_sha = _atomic_save(payload_last, last_path)
        if watchdog.stop.is_set():
            stop_reason = "HARD_WALL_LIMIT"
            break

    watchdog.cancel()
    stager.release()
    rng_end_hashes = C.rng_state_hashes(C.capture_rng_state())

    completed = (
        epochs_run >= int(epochs)
        and set(eval_completed) == set(range(1, int(epochs) + 1))
        and bool(final_sha)
    )
    status = "COMPLETED" if completed else "INCOMPLETE"
    if completed:
        stop_reason = "COMPLETED"
    elif stop_reason == "RUNNING":
        stop_reason = "MISSING_EPOCH_OR_EVAL"

    # Full Train AP only for the two frozen checkpoints.
    train_eval: dict[str, Any] = {}
    best_model = None
    if best_sha:
        best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
        best_model, _ = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
        best_model.load_state_dict(best_payload["state_dict"], strict=True)
        with torch.inference_mode():
            best_train = D.evaluate_pcba(best_model, task, device, "train", batch_size=512)
        best_valid_replay = D.evaluate_pcba(best_model, task, device, "valid", batch_size=512)
        train_eval["best"] = {
            "epoch": int(best_payload["epoch"]),
            "checkpoint_sha256": best_sha,
            "train_ap": float(best_train["ap"]),
            "train_bce": float(best_train["bce"]),
            "train_n_tasks_scored": int(best_train["n_tasks_scored"]),
            "train_logits_sha256": best_train["logits_sha256"],
            "valid_ap_replay": float(best_valid_replay["ap"]),
            "valid_ap_recorded": float(best_payload["valid_ap"]),
            "valid_ap_abs_delta": abs(
                float(best_valid_replay["ap"]) - float(best_payload["valid_ap"])
            ),
            "per_task_ap": best_train["per_task_ap"],
            "observed": best_train["observed"],
            "positive": best_train["positive"],
            "independent_ap": float(best_train["independent_ap"]),
            "ap_abs_delta": float(best_train["ap_abs_delta"]),
        }
        C.write_json(out_dir / "train_eval_best.json", train_eval["best"])
        del best_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if final_sha:
        final_payload = torch.load(final_path, map_location="cpu", weights_only=False)
        final_model, _ = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
        final_model.load_state_dict(final_payload["state_dict"], strict=True)
        with torch.inference_mode():
            final_train = D.evaluate_pcba(final_model, task, device, "train", batch_size=512)
        train_eval["final"] = {
            "epoch": int(final_payload["epoch"]),
            "checkpoint_sha256": final_sha,
            "train_ap": float(final_train["ap"]),
            "train_bce": float(final_train["bce"]),
            "train_n_tasks_scored": int(final_train["n_tasks_scored"]),
            "train_logits_sha256": final_train["logits_sha256"],
            "valid_ap_recorded": float(final_payload["valid_ap"]),
            "per_task_ap": final_train["per_task_ap"],
            "observed": final_train["observed"],
            "positive": final_train["positive"],
            "independent_ap": float(final_train["independent_ap"]),
            "ap_abs_delta": float(final_train["ap_abs_delta"]),
        }
        C.write_json(out_dir / "train_eval_final.json", train_eval["final"])
        del final_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    curve_sha = write_csv(curve_path, CURVE_FIELDS, curve_rows)
    per_task_sha = write_csv(per_task_path, PER_TASK_FIELDS, per_task_rows)
    total_seconds = float(time.perf_counter() - t_start)
    run = {
        "schema": C.SCHEMA_RUN,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "unit": C.PCBA["unit"],
        "run_name": C.PCBA["run_name"],
        "dataset": C.PCBA["dataset"],
        "seed": int(C.PCBA["seed"]),
        "formal_run": bool(formal) and int(epochs) == int(C.PCBA["epochs"]) and limit_batches is None,
        "status": status,
        "stop_reason": stop_reason,
        "epochs_requested": int(epochs),
        "epochs_run": int(epochs_run),
        "global_steps_run": int(global_steps_run),
        "schedule_horizon_updates": int(C.PCBA["schedule_total_updates"]),
        "schedule_compressed": False,
        "limit_batches": limit_batches,
        "parameters": int(model_audit["parameters"]["n_parameters"]),
        "encoder_parameters": int(model_audit["parameters"]["encoder_params"]),
        "reader_parameters": int(model_audit["parameters"]["reader_params"]),
        "model_audit": model_audit,
        "optimizer_state_audit": opt_audit,
        "batch_plan": plan_audit,
        "resume_audit": resume_audit,
        "seed_state": seed_info,
        "task_counts": counts,
        "fixed_epoch_reports": {str(k): v for k, v in fixed_reports.items()},
        "train_eval": train_eval,
        "best_epoch": int(best_epoch) if best_epoch else None,
        "best_valid_ap": float(best_ap) if best_epoch else None,
        "best_checkpoint": C.track_rel(best_path) if best_path.exists() else None,
        "best_checkpoint_sha256": best_sha or None,
        "final_checkpoint": C.track_rel(final_path) if final_path.exists() else None,
        "final_checkpoint_sha256": final_sha or None,
        "last_checkpoint": C.track_rel(last_path) if last_path.exists() else None,
        "last_checkpoint_sha256": last_sha or None,
        "curve": C.track_rel(curve_path),
        "curve_sha256": curve_sha,
        "per_task_ap": C.track_rel(per_task_path),
        "per_task_ap_sha256": per_task_sha,
        "rng_state_hashes_start": rng_start_hashes,
        "rng_state_hashes_end": rng_end_hashes,
        "recipe": dict(C.PCBA),
        "grad_clip": clip,
        "grad_clip_events": int(clip_events_total),
        "precision": C.PCBA["precision"],
        "gpu_seconds": total_seconds,
        "gpu_hours": total_seconds / 3600.0,
        "train_seconds": float(sum(float(r.get("epoch_train_seconds") or 0.0) for r in curve_rows)),
        "valid_seconds": float(sum(float(r.get("epoch_valid_seconds") or 0.0) for r in curve_rows)),
        "gpu_peak_allocated_bytes": int(gpu_peak_alloc),
        "gpu_peak_reserved_bytes": int(gpu_peak_reserved),
        "soft_seconds": float(soft_seconds),
        "hard_seconds": float(hard_seconds),
        "environment": C.environment(),
        "host_facts": C.host_facts(),
        "gpu_occupancy_start": gpu_start,
        "git_commit": C.git_commit(),
        "started_utc": started_utc,
        "finished_utc": C.utcnow(),
        "test_evaluated": False,
    }
    C.write_json(out_dir / "run.json", run)
    C.log(
        f"[pcba] done status={status} epochs={epochs_run}/{int(epochs)} "
        f"best_epoch={best_epoch} best_valid_ap={best_ap} gpu_hours={run['gpu_hours']:.4f}"
    )
    return run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=int(C.PCBA["epochs"]))
    parser.add_argument("--resume", default="")
    parser.add_argument("--soft-seconds", type=float, default=3600.0)
    parser.add_argument("--hard-seconds", type=float, default=5400.0)
    parser.add_argument("--limit-batches", type=int, default=None)
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    try:
        C.requires_cuda(device)
        loaded = D.load_pcba_task()
        resume = (
            torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
        )
        run = train(
            loaded.task,
            out_dir=out_dir,
            device=device,
            epochs=int(args.epochs),
            resume=resume,
            soft_seconds=float(args.soft_seconds),
            hard_seconds=float(args.hard_seconds),
            limit_batches=args.limit_batches,
            formal=args.limit_batches is None,
        )
        return 0 if run["status"] == "COMPLETED" else 3
    except Exception as exc:  # noqa: BLE001
        C.write_json(
            out_dir / "run.json",
            {
                "schema": C.SCHEMA_RUN,
                "round_id": C.ROUND_ID,
                "unit": C.PCBA["unit"],
                "status": "FAILED",
                "stop_reason": type(exc).__name__,
                "detail": str(exc),
                "traceback": traceback.format_exc(),
                "environment": C.environment(),
                "finished_utc": C.utcnow(),
                "test_evaluated": False,
            },
        )
        C.log(f"[pcba] FAILED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
