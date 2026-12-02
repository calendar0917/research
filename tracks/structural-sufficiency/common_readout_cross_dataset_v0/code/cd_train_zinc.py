"""Formal ZINC-COMMON-s0 training (600 epochs, historical LCRC-A recipe).

Inherited, unchanged from ``zinc_local_relation_composition_v1/code/lc_train.py``:

    AdamW, peak LR 1e-3, min LR 1e-5, 500-update linear warm-up, per-step
    cosine over 47,400 updates, weight decay 1e-5, batch 128, 79 steps/epoch,
    600 epochs, raw-y L1, gradient clip 5, no dropout, no EMA, no soup.
    Data order ``torch.randperm(10000, generator=Generator().manual_seed(seed+101))``
    reshuffled once per epoch, last partial batch kept.

Every epoch: full official Valid MAE, resumable state (optimizer + scheduler +
generator + progress).  The best Valid MAE checkpoint is kept on strict
improvement (ties keep the earlier epoch); the epoch-600 checkpoint is final.
Full Train MAE is computed only for the best and final checkpoints.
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
import torch.nn.functional as F  # noqa: E402

import cd_common as C  # noqa: E402
import cd_data as D  # noqa: E402
import cd_models as M  # noqa: E402

CURVE_FIELDS = [
    "epoch",
    "global_step",
    "learning_rate",
    "online_train_mae",
    "valid_mae",
    "epoch_seconds",
    "cumulative_seconds",
    "steps",
    "gpu_peak_allocated_bytes",
    "gpu_peak_reserved_bytes",
    "grad_norm_max",
    "gradient_clip_events",
    "best_epoch_so_far",
    "best_valid_mae_so_far",
    "is_best",
]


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


def _cpu_optimizer_state(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    state = optimizer.state_dict()
    out = {"state": {}, "param_groups": state["param_groups"]}
    for key, value in state["state"].items():
        out["state"][key] = {
            k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in value.items()
        }
    return out


def lr_at(step: int) -> float:
    return float(
        C.LZ.C.cosine_with_warmup_lr(
            int(step),
            int(C.ZINC["total_updates"]),
            int(C.ZINC["warmup_steps"]),
            float(C.ZINC["lr"]),
            float(C.ZINC["min_lr"]),
        )
    )


def scheduler_state(global_step: int, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    return {
        "kind": "historical_per_step_cosine_after_500_update_warmup",
        "global_step": int(global_step),
        "total_updates": int(C.ZINC["total_updates"]),
        "warmup_steps": int(C.ZINC["warmup_steps"]),
        "lr_now": [float(g["lr"]) for g in optimizer.param_groups],
        "lr_at_step_1": lr_at(1),
        "lr_at_step_500": lr_at(500),
        "lr_at_step_47400": lr_at(47400),
    }


def checkpoint_payload(
    *,
    epoch: int,
    global_step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    gen_state: torch.Tensor,
    model_audit: Mapping[str, Any],
    valid_mae: float | None,
    kind: str,
    curve_rows: Sequence[Mapping[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKPOINT,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "unit": C.ZINC["unit"],
        "dataset": C.ZINC["dataset"],
        "seed": int(C.ZINC["seed"]),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "checkpoint_kind": kind,
        "n_outputs": int(C.ZINC["n_out"]),
        "parameters": int(model_audit["parameters"]["n_parameters"]),
        "state_dict": C.LZ.C.cpu_state(model),
        "optimizer_state_dict": _cpu_optimizer_state(optimizer),
        "optimizer": "AdamW",
        "scheduler_state": scheduler_state(global_step, optimizer),
        "data_generator_state": gen_state,
        "data_generator_state_sha256": C.sha256_bytes(bytes(gen_state.cpu().numpy().tobytes())),
        "rng_state_hashes": C.rng_state_hashes(C.capture_rng_state()),
        "rng_state": C.capture_rng_state(),
        "model_audit": dict(model_audit),
        "valid_mae": None if valid_mae is None else float(valid_mae),
        "recipe": dict(C.ZINC),
        "curve_rows": [dict(r) for r in curve_rows],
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
    if payload.get("round_id") != C.ROUND_ID or payload.get("unit") != C.ZINC["unit"]:
        raise RuntimeError("checkpoint belongs to a different round/unit")
    model.load_state_dict(payload["state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    hashes = C.BM.restore_rng_state(payload["rng_state"])
    if hashes["combined_sha256"] != (payload.get("rng_state_hashes") or {}).get("combined_sha256"):
        raise RuntimeError("restored RNG state does not match the checkpoint hashes")
    return {
        "resumed_from_epoch": int(payload["epoch"]),
        "resumed_global_step": int(payload["global_step"]),
        "optimizer_state_restored": True,
        "rng_restore": hashes,
        "curve_rows_restored": len(payload.get("curve_rows") or []),
    }


def train(
    data: Any,
    *,
    out_dir: Path,
    device: torch.device,
    epochs: int = int(C.ZINC["epochs"]),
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

    norm = data.norm
    train_cache = data.train
    valid_cache = data.valid
    y_train = np.asarray(train_cache["labels"], dtype=np.float64)
    rows_train = np.arange(len(y_train), dtype=np.int64)
    rows_valid = np.arange(len(valid_cache["labels"]), dtype=np.int64)
    batch_size = int(C.ZINC["batch_size"])
    steps_per_epoch = int(math.ceil(len(rows_train) / batch_size))
    if steps_per_epoch != int(C.ZINC["steps_per_epoch"]):
        raise RuntimeError(f"steps per epoch {steps_per_epoch} != 79")
    total_updates = steps_per_epoch * int(epochs)

    model, model_audit = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(C.ZINC["lr"]),
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=float(C.ZINC["weight_decay"]),
    )
    opt_params = int(sum(p.numel() for g in optimizer.param_groups for p in g["params"]))
    opt_audit = {
        "optimizer": "AdamW",
        "n_parameters": opt_params,
        "model_parameters": int(model_audit["parameters"]["n_parameters"]),
        "parameters_in_optimizer": bool(
            opt_params == int(model_audit["parameters"]["n_parameters"])
        ),
        "lr": float(C.ZINC["lr"]),
        "min_lr": float(C.ZINC["min_lr"]),
        "weight_decay": float(C.ZINC["weight_decay"]),
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "scheduler": "historical_per_step_cosine",
        "warmup_steps": int(C.ZINC["warmup_steps"]),
        "total_updates": int(total_updates),
        "grad_clip": float(C.ZINC["gradient_clip"]),
        "loss": "raw-y L1",
        "ema": "none",
        "soup": "none",
    }
    if not opt_audit["parameters_in_optimizer"]:
        raise RuntimeError(f"optimizer does not cover all parameters: {opt_audit}")

    gen = torch.Generator().manual_seed(int(C.ZINC["seed"]) + int(C.ZINC["order_seed_offset"]))
    if resume is None:
        seed_info = C.seed_everything(int(C.ZINC["seed"]))
        start_epoch = 1
        global_step = 0
        curve_rows: list[dict[str, Any]] = []
        resume_audit = None
    else:
        resume_audit = restore(resume, model, optimizer)
        gen = torch.Generator()
        gen.set_state(resume["data_generator_state"])
        start_epoch = int(resume["epoch"]) + 1
        global_step = int(resume["global_step"])
        curve_rows = [dict(r) for r in (resume.get("curve_rows") or [])]
        seed_info = {"resumed": True}
    if steps_per_epoch * int(C.ZINC["epochs"]) != int(C.ZINC["total_updates"]):
        raise RuntimeError(
            f"historical horizon {steps_per_epoch}*{int(C.ZINC['epochs'])} != 47,400"
        )

    watchdog = Watchdog(hard_seconds)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    curve_path = out_dir / "train_curve.csv"
    last_path = out_dir / "checkpoint_last.pt"
    best_path = out_dir / "checkpoint_best.pt"
    final_path = out_dir / f"checkpoint_epoch{int(epochs)}.pt"

    gpu_peak_alloc = 0
    gpu_peak_reserved = 0
    best_epoch: int | None = None
    best_mae = math.inf
    best_sha = ""
    final_sha = ""
    last_sha = ""
    eval_completed: list[int] = []
    epochs_run = int(start_epoch) - 1
    stop_reason = "RUNNING"
    clip_events_total = 0

    def update_peak() -> None:
        nonlocal gpu_peak_alloc, gpu_peak_reserved
        if device.type == "cuda":
            gpu_peak_alloc = max(gpu_peak_alloc, int(torch.cuda.max_memory_allocated(device)))
            gpu_peak_reserved = max(gpu_peak_reserved, int(torch.cuda.max_memory_reserved(device)))

    for epoch in range(int(start_epoch), int(epochs) + 1):
        if watchdog.stop.is_set():
            stop_reason = "HARD_WALL_LIMIT"
            break
        if time.perf_counter() - t_start > float(soft_seconds):
            stop_reason = "SOFT_WALL_LIMIT"
            break
        model.train()
        t_epoch = time.perf_counter()
        order = torch.randperm(len(rows_train), generator=gen).numpy()
        bounds = list(range(0, len(order), batch_size))
        if limit_batches is not None:
            bounds = bounds[: int(limit_batches)]
        total_err, n_mol = 0.0, 0
        grad_norms: list[float] = []
        clip_events_epoch = 0
        aborted = False
        for start in bounds:
            if watchdog.stop.is_set():
                aborted = True
                break
            rows = rows_train[order[start : start + batch_size]]
            batch = D._to_device(C.LZD.collate(train_cache, rows), device)
            target = torch.as_tensor(y_train[rows], dtype=torch.float32, device=device)
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(C.ZINC["gradient_clip"]))
            gn_f = float(gn)
            if not math.isfinite(gn_f):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            grad_norms.append(gn_f)
            clip_events_epoch += int(gn_f > float(C.ZINC["gradient_clip"]))
            global_step += 1
            lr = lr_at(global_step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            total_err += float((pred.detach().view(-1) - target).abs().sum())
            n_mol += len(rows)
        if aborted:
            stop_reason = "HARD_WALL_LIMIT"
            C.log(f"[zinc] hard wall limit during epoch {epoch}; partial epoch discarded")
            break
        online = total_err / max(n_mol, 1)
        with torch.inference_mode():
            report = D.evaluate_zinc(
                model,
                valid_cache,
                device=device,
                batch_size=int(C.ZINC["valid_batch_size"]),
            )
        valid_mae = float(report["mae"])
        sec = float(time.perf_counter() - t_epoch)
        update_peak()
        strict = best_epoch is None or valid_mae < best_mae
        if strict:
            best_epoch = int(epoch)
            best_mae = valid_mae
            payload = checkpoint_payload(
                epoch=int(epoch),
                global_step=int(global_step),
                model=model,
                optimizer=optimizer,
                gen_state=gen.get_state(),
                model_audit=model_audit,
                valid_mae=best_mae,
                kind="best_valid_mae",
                curve_rows=curve_rows,
                extra={"optimizer_state_audit": opt_audit, "formal_run": bool(formal)},
            )
            best_sha = _atomic_save(payload, best_path)
        eval_completed.append(int(epoch))
        epochs_run = int(epoch)
        clip_events_total += clip_events_epoch
        row = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "online_train_mae": float(online),
            "valid_mae": valid_mae,
            "epoch_seconds": sec,
            "cumulative_seconds": float(time.perf_counter() - t_start),
            "steps": int(len(bounds)),
            "gpu_peak_allocated_bytes": int(gpu_peak_alloc),
            "gpu_peak_reserved_bytes": int(gpu_peak_reserved),
            "grad_norm_max": float(max(grad_norms)) if grad_norms else None,
            "gradient_clip_events": int(clip_events_epoch),
            "best_epoch_so_far": int(best_epoch),
            "best_valid_mae_so_far": float(best_mae),
            "is_best": bool(strict),
        }
        curve_rows.append(row)
        write_csv(curve_path, CURVE_FIELDS, curve_rows)
        if epoch % 25 == 0 or strict:
            C.log(
                f"[zinc] ep={epoch:03d} valid={valid_mae:.6f} online={online:.6f} "
                f"lr={row['learning_rate']:.3e} best={best_mae:.6f}@{best_epoch} {sec:.2f}s"
                f"{' *best*' if strict else ''}"
            )
        if epoch == int(epochs):
            payload = checkpoint_payload(
                epoch=int(epoch),
                global_step=int(global_step),
                model=model,
                optimizer=optimizer,
                gen_state=gen.get_state(),
                model_audit=model_audit,
                valid_mae=valid_mae,
                kind=f"epoch{int(epochs)}_primary",
                curve_rows=curve_rows,
                extra={
                    "optimizer_state_audit": opt_audit,
                    "formal_run": bool(formal),
                    "status_at_save": "COMPLETED",
                    "best_epoch": int(best_epoch),
                    "best_valid_mae": float(best_mae),
                },
            )
            final_sha = _atomic_save(payload, final_path)
        payload_last = checkpoint_payload(
            epoch=int(epoch),
            global_step=int(global_step),
            model=model,
            optimizer=optimizer,
            gen_state=gen.get_state(),
            model_audit=model_audit,
            valid_mae=valid_mae,
            kind="last_epoch_resumable",
            curve_rows=curve_rows,
            extra={"status_at_save": "RUNNING_OR_COMPLETED", "formal_run": bool(formal)},
        )
        last_sha = _atomic_save(payload_last, last_path)
        if watchdog.stop.is_set():
            stop_reason = "HARD_WALL_LIMIT"
            break

    watchdog.cancel()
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

    train_eval: dict[str, Any] = {}
    if best_sha:
        payload = torch.load(best_path, map_location="cpu", weights_only=False)
        replay, _ = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
        replay.load_state_dict(payload["state_dict"], strict=True)
        train_rep = D.evaluate_zinc(
            replay, train_cache, device=device, batch_size=int(C.ZINC["valid_batch_size"])
        )
        valid_rep = D.evaluate_zinc(
            replay, valid_cache, device=device, batch_size=int(C.ZINC["valid_batch_size"])
        )
        train_eval["best"] = {
            "epoch": int(payload["epoch"]),
            "checkpoint_sha256": best_sha,
            "train_mae": float(train_rep["mae"]),
            "train_rmse": float(train_rep["rmse"]),
            "valid_mae_replay": float(valid_rep["mae"]),
            "valid_mae_recorded": float(payload["valid_mae"]),
            "valid_mae_abs_delta": abs(float(valid_rep["mae"]) - float(payload["valid_mae"])),
            "pred_sha256": train_rep["pred_sha256"],
            "eval_seconds": float(train_rep["seconds"] + valid_rep["seconds"]),
        }
        C.write_json(out_dir / "train_eval_best.json", train_eval["best"])
        del replay
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if final_sha:
        payload = torch.load(final_path, map_location="cpu", weights_only=False)
        replay, _ = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
        replay.load_state_dict(payload["state_dict"], strict=True)
        train_rep = D.evaluate_zinc(
            replay, train_cache, device=device, batch_size=int(C.ZINC["valid_batch_size"])
        )
        train_eval["final"] = {
            "epoch": int(payload["epoch"]),
            "checkpoint_sha256": final_sha,
            "train_mae": float(train_rep["mae"]),
            "train_rmse": float(train_rep["rmse"]),
            "valid_mae_recorded": float(payload["valid_mae"]),
            "pred_sha256": train_rep["pred_sha256"],
            "eval_seconds": float(train_rep["seconds"]),
        }
        C.write_json(out_dir / "train_eval_final.json", train_eval["final"])
        del replay
        if device.type == "cuda":
            torch.cuda.empty_cache()

    last20 = (
        float(np.mean([float(r["valid_mae"]) for r in curve_rows[-20:]]))
        if len(curve_rows) >= 20
        else None
    )
    curve_sha = write_csv(curve_path, CURVE_FIELDS, curve_rows)
    total_seconds = float(time.perf_counter() - t_start)
    run = {
        "schema": C.SCHEMA_RUN,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "unit": C.ZINC["unit"],
        "run_name": C.ZINC["run_name"],
        "dataset": C.ZINC["dataset"],
        "seed": int(C.ZINC["seed"]),
        "formal_run": bool(formal) and int(epochs) == int(C.ZINC["epochs"]) and limit_batches is None,
        "status": status,
        "stop_reason": stop_reason,
        "epochs_requested": int(epochs),
        "epochs_run": int(epochs_run),
        "global_steps_run": int(global_step),
        "total_updates_planned": int(total_updates),
        "limit_batches": limit_batches,
        "parameters": int(model_audit["parameters"]["n_parameters"]),
        "encoder_parameters": int(model_audit["parameters"]["encoder_params"]),
        "reader_parameters": int(model_audit["parameters"]["reader_params"]),
        "model_audit": model_audit,
        "optimizer_state_audit": opt_audit,
        "resume_audit": resume_audit,
        "seed_state": seed_info,
        "data_order": {
            "generator": "torch.Generator().manual_seed(seed + 101)",
            "generator_seed": int(C.ZINC["seed"]) + int(C.ZINC["order_seed_offset"]),
            "reshuffle": "torch.randperm(len(train_rows)) once per epoch",
            "last_partial_batch_kept": True,
            "steps_per_epoch": int(steps_per_epoch),
            "batch_size": int(batch_size),
            "n_train_rows": int(len(rows_train)),
        },
        "train_eval": train_eval,
        "best_epoch": int(best_epoch) if best_epoch else None,
        "best_valid_mae": float(best_mae) if best_epoch else None,
        "final_valid_mae": float(curve_rows[-1]["valid_mae"]) if curve_rows else None,
        "last20_valid_mae": last20,
        "best_checkpoint": C.track_rel(best_path) if best_path.exists() else None,
        "best_checkpoint_sha256": best_sha or None,
        "final_checkpoint": C.track_rel(final_path) if final_path.exists() else None,
        "final_checkpoint_sha256": final_sha or None,
        "last_checkpoint": C.track_rel(last_path) if last_path.exists() else None,
        "last_checkpoint_sha256": last_sha or None,
        "curve": C.track_rel(curve_path),
        "curve_sha256": curve_sha,
        "rng_state_hashes_end": rng_end_hashes,
        "recipe": dict(C.ZINC),
        "grad_clip_events": int(clip_events_total),
        "gpu_seconds": total_seconds,
        "gpu_hours": total_seconds / 3600.0,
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
        f"[zinc] done status={status} epochs={epochs_run}/{int(epochs)} "
        f"best={best_mae}@{best_epoch} gpu_hours={run['gpu_hours']:.4f}"
    )
    return run


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=int(C.ZINC["epochs"]))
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
        data = D.load_zinc_task()
        resume = (
            torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
        )
        run = train(
            data,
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
                "unit": C.ZINC["unit"],
                "status": "FAILED",
                "stop_reason": type(exc).__name__,
                "detail": str(exc),
                "traceback": traceback.format_exc(),
                "environment": C.environment(),
                "finished_utc": C.utcnow(),
                "test_evaluated": False,
            },
        )
        C.log(f"[zinc] FAILED: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
