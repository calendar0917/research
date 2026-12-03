"""Prefix / fork / arm training for ``structural_function_scope_pilot_v0``.

Execution shape (identical for both tasks)::

    prefix run   : native model, one contiguous run to the prefix epoch
                   (ZINC 60, MolLipo 36), then model + optimizer + RNG state
                   are written to ``prefix.pt``.
    arm run      : every arm reloads that exact prefix and continues to the end
                   of the native horizon.  ``base`` continues untouched;
                   ``real`` / ``null`` apply the scope projection at the fork
                   and after every AdamW update, freezing the mask at the
                   native 50% epoch (ZINC 300, MolLipo 180).

Nothing about the network, optimiser, schedule, data order or readout changes.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import sfs_common as S
import sfs_data as D
import sfs_scope as P

ARMS: tuple[str, ...] = ("base", "real", "null")
ARM_NOTE = {
    "base": "native model, no projection",
    "real": "projection on the real A/B/C input-column groups",
    "null": f"projection on an equal-size arbitrary grouping (permutation seed {S.NULL_PERM_SEED})",
}

#: ZINC records the native online (train-mode) MAE; MolLipo records the native
#: eval-mode full-Train RMSE each epoch.
TRAIN_EVAL_EACH_EPOCH = {"zinc": False, "mollipo": True}

#: CUDA float32 scatter/index_add is not run-to-run bit-exact, so the same
#: checkpoint re-evaluated can differ at ~1e-7; the replay check uses 1e-6.
REPLAY_TOL = 1.0e-6


# ---------------------------------------------------------------------------
# device / state helpers
# ---------------------------------------------------------------------------


def torch_module():
    import torch

    return torch


def resolve_device(name: str):
    torch = torch_module()
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {name} but cuda is unavailable")
    return device


def cpu_state(model) -> dict[str, Any]:
    torch = torch_module()
    with torch.no_grad():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def cpu_optimizer_state(optimizer) -> dict[str, Any]:
    torch = torch_module()

    def move(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(move(v) for v in value)
        return value

    return move(optimizer.state_dict())


def _save_state(path: Path, payload: Mapping[str, Any]) -> str:
    S.atomic_torch_save(dict(payload), path)
    return S.sha256_file(path)


def _f(value):
    if value is None:
        return None
    v = float(value)
    return None if not math.isfinite(v) else v


def _predictions_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_ids"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# one epoch loop
# ---------------------------------------------------------------------------


def _epochs(*, task, model, optimizer, rng_state, controller, state, start, end,
            device, out_dir, save_interval, log_every=20, extra=None) -> dict[str, Any]:
    torch = torch_module()
    batch_size = int(task.recipe["batch_size"])
    clip = float(task.recipe["grad_clip"])
    eval_each_epoch = bool(TRAIN_EVAL_EACH_EPOCH[task.name])
    metric_key = task.metric_key
    train_rows = task.rows["train"]
    timings = {"train_seconds": 0.0, "eval_seconds": 0.0,
               "scope_seconds": 0.0, "epoch_seconds": []}
    t_wall = time.perf_counter()

    for epoch in range(int(start), int(end) + 1):
        t_epoch = time.perf_counter()
        if controller is not None and not controller.frozen and epoch == int(task.recipe["freeze_epoch"]):
            info = controller.freeze(optimizer, epoch)
            S.log(f"[{task.name}] mask frozen at epoch {epoch}: "
                  f"{info['histogram']['n_full_scope (3 groups)']} full-scope units, "
                  f"{info['histogram']['n_no_input (0 groups)']} no-input units")
            state["freeze_info"] = info
            state["frozen"] = True

        model.train()
        order = task.next_order(rng_state)
        total_err, seen = 0.0, 0
        grad_max, finite = 0.0, True
        lr = float("nan")
        t_train = time.perf_counter()
        for offset in range(0, int(order.size), batch_size):
            rows = train_rows[order[offset:offset + batch_size]]
            batch = task.to_device(task.make_batch("train", rows))
            target = task.target("train", rows)
            step_1based = int(state["global_step"]) + 1
            lr = task.lr_for_step(step_1based)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = task.loss(pred, target)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
            if not math.isfinite(gn):
                raise RuntimeError(f"{task.name}: non-finite gradient at step {step_1based}")
            optimizer.step()
            if controller is not None:
                t_scope = time.perf_counter()
                controller.after_step(optimizer)
                timings["scope_seconds"] += time.perf_counter() - t_scope
            state["global_step"] = step_1based
            grad_max = max(grad_max, gn)
            diff = pred.detach().view(-1) - target.view(-1)
            total_err += float((diff.abs() if task.name == "zinc" else diff * diff).sum())
            seen += int(rows.size)
            if not torch.isfinite(loss).item():
                finite = False
        timings["train_seconds"] += time.perf_counter() - t_train

        metrics: dict[str, Any] = {
            "epoch": int(epoch),
            "global_step": int(state["global_step"]),
            "lr": float(lr),
            "grad_norm_max": float(grad_max),
            "finite": bool(finite),
            "train_seconds": float(timings["train_seconds"]),
        }
        if not metrics["finite"]:
            raise RuntimeError(f"{task.name}: non-finite loss at epoch {epoch}")
        t_eval = time.perf_counter()
        if eval_each_epoch:
            train_out = task.evaluate(model, "train")
            metrics["train_mae"] = float(train_out["mae"])
            metrics["train_rmse"] = float(train_out["rmse"])
        else:
            metrics["train_mae_online"] = float(total_err / max(seen, 1))
        valid_out = task.evaluate(model, "valid")
        metrics["valid_mae"] = float(valid_out["mae"])
        metrics["valid_rmse"] = float(valid_out["rmse"])
        timings["eval_seconds"] += time.perf_counter() - t_eval
        metrics["eval_seconds"] = float(timings["eval_seconds"])
        metrics["epoch_seconds"] = float(time.perf_counter() - t_epoch)
        metrics["cumulative_seconds"] = float(time.perf_counter() - t_wall)
        state["curve"].append(metrics)

        value = float(metrics[metric_key])
        if value < state["best"]["value"]:
            state["best"] = {"value": value, "epoch": int(epoch)}
            state["best_state"] = cpu_state(model)
            state["best_valid"] = _predictions_payload(valid_out)
            state["best_train"] = _predictions_payload(train_out) if eval_each_epoch else None
            if state.get("persist_best", False):
                S.atomic_torch_save(
                    {"schema": S.SCHEMA_ARM, "task": task.name, "arm": state.get("arm"),
                     "epoch": int(epoch), "metric": metric_key, "value": value,
                     "model_state": state["best_state"]},
                    Path(out_dir) / "checkpoint_best.pt")
        if controller is not None:
            entry = controller.record_epoch(epoch)
            if epoch % 20 == 0 or epoch == int(end):
                S.log(f"[{task.name}/{state.get('arm')}] epoch {epoch} {metric_key} {value:.6f} "
                      f"lr {lr:.3e} churn {entry.get('changed_group_slot_fraction', 0.0):.3f} "
                      f"{metrics['epoch_seconds']:.2f}s")
        elif epoch % log_every == 0 or epoch == int(end):
            S.log(f"[{task.name}/{state.get('arm')}] epoch {epoch} {metric_key} {value:.6f} "
                  f"lr {lr:.3e} {metrics['epoch_seconds']:.2f}s")

        if save_interval and epoch % int(save_interval) == 0 and epoch != int(end):
            _save_state(Path(out_dir) / "state.pt",
                        _state_payload(task, state, model, optimizer, rng_state, controller, device,
                                       extra=extra))
            S.write_curve_csv(Path(out_dir) / "curve.csv", state["curve"])

    timings["epoch_seconds"] = [row["epoch_seconds"] for row in state["curve"]
                                [-(int(end) - int(start) + 1):]]
    timings["wall_seconds"] = float(time.perf_counter() - t_wall)
    return timings


def _state_payload(task, state, model, optimizer, rng_state, controller, device, extra=None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": S.SCHEMA_ARM,
        "round_id": S.ROUND_ID,
        "task": task.name,
        "arm": state.get("arm"),
        "seed": int(S.SEED),
        "epoch": int(state["curve"][-1]["epoch"]) if state["curve"] else 0,
        "global_step": int(state["global_step"]),
        "model_state": cpu_state(model),
        "optimizer_state": cpu_optimizer_state(optimizer),
        "rng": task.rng_packed(rng_state),
        "curve": state["curve"],
        "best": state["best"],
        "best_state": state.get("best_state"),
        "best_valid": state.get("best_valid"),
        "best_train": state.get("best_train"),
        "freeze_info": state.get("freeze_info"),
        "frozen": bool(state.get("frozen", False)),
        "plan": D.recipe_plan(task),
        "data_identity": task.data_identity(),
        "git": S.git_state(),
        "environment": S.environment(),
        "device": str(device),
    }
    if controller is not None:
        payload["scope"] = {"keep_rows": controller.keep_rows.copy(),
                            "frozen": bool(controller.frozen),
                            "history": [(e["epoch"], e["keep_rows"].copy()) for e in controller.history]}
    if extra:
        payload["extra"] = dict(extra)
    return payload


# ---------------------------------------------------------------------------
# prefix run
# ---------------------------------------------------------------------------


def run_prefix(task_name: str, out_dir: str | Path, device_name: str = "cuda:0",
               save_interval: int = 20, epochs: int | None = None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_name)
    task = D.make_task(task_name, device)
    plan = D.recipe_plan(task)
    S.write_json(out / "plan.json", plan)

    model, model_info = task.build_model()
    model = model.to(device)
    rng_state = task.init_rng()
    optimizer = task.make_optimizer(model)
    state: dict[str, Any] = {
        "arm": "prefix",
        "global_step": 0,
        "curve": [],
        "best": {"value": float("inf"), "epoch": None},
        "best_state": None,
        "persist_best": False,
    }
    init_state_sha = S.sha256_state(cpu_state(model))
    S.log(f"[{task_name}] prefix: {plan['prefix_epochs']} epochs from the native initialisation "
          f"(state {init_state_sha[:12]})")
    prefix_epochs = int(plan["prefix_epochs"] if epochs is None else epochs)
    timings = _epochs(task=task, model=model, optimizer=optimizer, rng_state=rng_state,
                      controller=None, state=state, start=1, end=prefix_epochs,
                      device=device, out_dir=out, save_interval=save_interval,
                      log_every=10)
    payload = _state_payload(task, state, model, optimizer, rng_state, None, device)
    payload.update({
        "schema": S.SCHEMA_PREFIX,
        "model_info": model_info,
        "init_state_sha256": init_state_sha,
        "prefix_epochs": int(prefix_epochs),
        "formal_prefix_epochs": int(plan["prefix_epochs"]),
        "debug_short_prefix": bool(prefix_epochs != int(plan["prefix_epochs"])),
        "timings": timings,
        "seconds_total": float(timings["wall_seconds"]),
        "status": "completed",
        "finished_at": S.utcnow(),
        "test_accessed": False,
    })
    sha = _save_state(out / "prefix.pt", payload)
    S.write_curve_csv(out / "curve.csv", state["curve"])
    record = {k: v for k, v in payload.items()
              if k not in ("model_state", "optimizer_state", "rng", "best_state",
                           "best_valid", "best_train")}
    record["checkpoint"] = {"path": "prefix.pt", "sha256": sha}
    S.write_json(out / "prefix.json", record)
    S.log(f"[{task_name}] prefix done: {timings['wall_seconds']:.1f}s "
          f"valid {state['curve'][-1][task.metric_key]:.6f}")
    return record


# ---------------------------------------------------------------------------
# arm run (fork from the prefix)
# ---------------------------------------------------------------------------


def run_arm(task_name: str, arm: str, prefix_path: str | Path, out_dir: str | Path,
            device_name: str = "cuda:0", resume: bool = False, save_interval: int = 20,
            end_epoch: int | None = None) -> dict[str, Any]:
    torch = torch_module()
    if arm not in ARMS:
        raise KeyError(arm)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_name)
    task = D.make_task(task_name, device)
    plan = D.recipe_plan(task)
    prefix = torch.load(Path(prefix_path), map_location="cpu", weights_only=False)
    if prefix["task"] != task_name or prefix["schema"] != S.SCHEMA_PREFIX:
        raise RuntimeError("prefix checkpoint does not belong to this task")
    if int(prefix["epoch"]) != int(plan["prefix_epochs"]):
        raise RuntimeError(f"prefix epoch {prefix['epoch']} != {plan['prefix_epochs']}")

    model, model_info = task.build_model()
    model = model.to(device)
    model.load_state_dict({k: v.to(device) for k, v in prefix["model_state"].items()})
    optimizer = task.make_optimizer(model)
    optimizer.load_state_dict(prefix["optimizer_state"])   # torch casts state to the param device
    for group in optimizer.param_groups:
        group["lr"] = float(task.lr_for_step(int(prefix["global_step"]) + 1))
    rng_state = task.rng_unpacked(prefix["rng"])

    state: dict[str, Any] = {
        "arm": arm,
        "global_step": int(prefix["global_step"]),
        "curve": list(prefix["curve"]),
        "best": dict(prefix["best"]),
        "best_state": prefix["best_state"],
        "best_valid": prefix.get("best_valid"),
        "best_train": prefix.get("best_train"),
        "persist_best": False,
        "frozen": False,
    }
    fork_state_sha = S.sha256_state(cpu_state(model))
    if fork_state_sha != S.sha256_state(prefix["model_state"]):
        raise RuntimeError("forked state differs from the prefix state")

    controller = None
    groups = S.arm_groups(task_name, arm)
    if groups is not None:
        if task.in_dim != int(S.COLUMN_GROUPS[task_name]["in_dim"]):
            raise RuntimeError("task input width mismatch")
        controller = P.ScopeController(D.scope_param(model), groups, label=f"{task_name}/{arm}")
        controller.apply()                       # projection immediately at the fork
        state["scope_at_fork"] = {
            "keep_rows_sha256": S.sha256_array(controller.keep_rows),
            "histogram": controller.histogram(),
            "inactive_nonzero_weight": int(
                torch.count_nonzero(controller.param.detach()[~controller.mask_bool]).item()),
        }
        S.log(f"[{task_name}/{arm}] projected at fork: "
              f"{controller.histogram()['n_full_scope (3 groups)']} full-scope units, "
              f"{controller.histogram()['n_no_input (0 groups)']} no-input units")

    resume_from = int(prefix["epoch"])
    if resume and (out / "state.pt").exists():
        saved = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.to(device) for k, v in saved["model_state"].items()})
        optimizer.load_state_dict(saved["optimizer_state"])
        rng_state = task.rng_unpacked(saved["rng"])
        state["global_step"] = int(saved["global_step"])
        state["curve"] = list(saved["curve"])
        state["best"] = dict(saved["best"])
        state["best_state"] = saved["best_state"]
        state["best_valid"] = saved.get("best_valid")
        state["best_train"] = saved.get("best_train")
        state["frozen"] = bool(saved.get("frozen", False))
        if controller is not None and saved.get("scope") is not None:
            controller.reload(int(saved["epoch"]), saved["scope"]["keep_rows"],
                              bool(saved["scope"]["frozen"]))
            if saved.get("freeze_info"):
                controller.freeze_epoch = int(saved["freeze_info"]["epoch"])
            for epoch, keep in saved["scope"]["history"]:
                controller.history.append({"epoch": int(epoch), "keep_rows": np.asarray(keep)})
        resume_from = int(saved["epoch"])
        S.log(f"[{task_name}/{arm}] resumed at epoch {resume_from}")

    stop_epoch = int(end_epoch or plan["epochs"])
    start_epoch = resume_from + 1
    if start_epoch > stop_epoch:
        raise RuntimeError(f"nothing to do: start {start_epoch} > stop {stop_epoch}")

    init_info = {
        "fork_state_sha256": fork_state_sha,
        "prefix_state_sha256": S.sha256_state(prefix["model_state"]),
        "prefix_epoch": int(prefix["epoch"]),
        "prefix_global_step": int(prefix["global_step"]),
        "prefix_checkpoint": str(Path(prefix_path)),
        "prefix_checkpoint_sha256": S.sha256_file(prefix_path),
        "model_info": model_info,
    }
    S.log(f"[{task_name}/{arm}] continuing epochs {start_epoch}..{stop_epoch} from the prefix")
    timings = _epochs(task=task, model=model, optimizer=optimizer, rng_state=rng_state,
                      controller=controller, state=state, start=start_epoch, end=stop_epoch,
                      device=device, out_dir=out, save_interval=save_interval,
                      extra={"arm": arm, "init": init_info})

    # -- end-of-run measurements -------------------------------------------
    final_state = cpu_state(model)
    final_out = task.evaluate(model, "valid")
    repeat_out = task.evaluate(model, "valid")
    eval_repeat = {
        "max_abs_pred_diff": float(np.max(np.abs(repeat_out["pred_raw"] - final_out["pred_raw"]))),
        "metric_delta": float(repeat_out[task.metric] - final_out[task.metric]),
        "note": ("two evaluations of the same weights differ because CUDA float32 "
                 "scatter/index_add is not run-to-run bit-exact"),
    }
    train_final = task.evaluate(model, "train") if not TRAIN_EVAL_EACH_EPOCH[task_name] else None
    best_out = final_out
    train_best = train_final
    max_pred_diff = 0.0
    if state.get("best_state") is not None:
        recorded = state.get("best_valid")
        model.load_state_dict({k: v.to(device) for k, v in state["best_state"].items()})
        best_out = task.evaluate(model, "valid")
        if recorded is not None:
            if not np.array_equal(np.asarray(recorded["row_id"]), np.asarray(best_out["row_ids"])):
                raise RuntimeError("best-checkpoint replay row ids changed")
            max_pred_diff = float(np.max(np.abs(np.asarray(recorded["pred_raw"])
                                                - np.asarray(best_out["pred_raw"]))))
        if state.get("best_train") is not None:
            train_best = {"row_ids": np.asarray(state["best_train"]["row_id"]),
                          "y_raw": np.asarray(state["best_train"]["y_raw"]),
                          "pred_raw": np.asarray(state["best_train"]["pred_raw"]),
                          "mae": S.mae(state["best_train"]["pred_raw"], state["best_train"]["y_raw"]),
                          "rmse": S.rmse(state["best_train"]["pred_raw"], state["best_train"]["y_raw"])}
        elif not TRAIN_EVAL_EACH_EPOCH[task_name]:
            train_best = task.evaluate(model, "train")
        model.load_state_dict({k: v.to(device) for k, v in final_state.items()})

    if abs(best_out[task.metric] - float(state["best"]["value"])) > REPLAY_TOL:
        raise RuntimeError(f"best replay mismatch: {best_out[task.metric]} vs {state['best']['value']}")
    if abs(final_out[task.metric] - float(state["curve"][-1][task.metric_key])) > REPLAY_TOL:
        raise RuntimeError(
            f"final replay mismatch: {final_out[task.metric]} vs "
            f"{state['curve'][-1][task.metric_key]}")

    np.savez(out / "valid_best.npz", **_predictions_payload(best_out))
    np.savez(out / "valid_final.npz", **_predictions_payload(final_out))
    if train_best is not None:
        np.savez(out / "train_best.npz", row_id=np.asarray(train_best["row_ids"], dtype=np.int64),
                 y_raw=np.asarray(train_best["y_raw"], dtype=np.float64),
                 pred_raw=np.asarray(train_best["pred_raw"], dtype=np.float64))

    # -- scope record / analysis -------------------------------------------
    scope_summary = None
    participation = None
    if controller is not None:
        final_selection = controller.select()
        scope_summary = controller.summary()
        scope_summary["final_rederived_keep_rows_sha256"] = S.sha256_array(final_selection)
        scope_summary["histogram_final_rederived"] = controller.histogram(final_selection)
        scope_summary["final_equals_frozen"] = bool(np.array_equal(final_selection,
                                                                  controller.freeze_keep_rows))
        frozen = controller.freeze_keep_rows if controller.freeze_keep_rows is not None else controller.keep_rows
        payload = controller.history_payload()
        payload["final_rederived_keep_rows"] = final_selection
        payload["frozen_keep_rows"] = frozen
        np.savez(out / "scope_keep_rows.npz", **payload)
        state["histories"] = len(controller.history)
        participation = unit_participation(task, model, frozen)

    best_ckpt_sha = None
    if state.get("best_state") is not None:
        best_ckpt_sha = _save_state(out / "checkpoint_best.pt", {
            "schema": S.SCHEMA_ARM, "task": task_name, "arm": arm,
            "epoch": int(state["best"]["epoch"]), "metric": task.metric_key,
            "value": float(state["best"]["value"]), "model_state": state["best_state"],
        })
    _save_state(out / "checkpoint_final.pt", {
        "schema": S.SCHEMA_ARM, "task": task_name, "arm": arm, "epoch": int(stop_epoch),
        "model_state": final_state, "metric": task.metric_key,
        "best": state["best"], "freeze_info": state.get("freeze_info"),
        "scope_keep_rows": None if controller is None else controller.keep_rows.copy(),
    })

    curve = state["curve"]
    last20 = {
        key: float(np.mean([row[key] for row in curve[-20:]]))
        for key in ("valid_mae", "valid_rmse", "train_mae", "train_rmse", "train_mae_online")
        if all(key in row for row in curve[-20:])
    }
    best_epoch = int(state["best"]["epoch"])
    best_row = next(row for row in curve if int(row["epoch"]) == best_epoch)
    record = {
        "schema": S.SCHEMA_ARM,
        "round_id": S.ROUND_ID,
        "task": task_name,
        "arm": arm,
        "arm_note": ARM_NOTE[arm],
        "seed": int(S.SEED),
        "status": "completed",
        "end_epoch": int(stop_epoch),
        "plan": plan,
        "init": init_info,
        "scope_groups": None if controller is None else {
            name: [int(v) for v in np.asarray(g)] for name, g in
            (groups or {}).items()},
        "scope_summary": scope_summary,
        "scope_at_fork": state.get("scope_at_fork"),
        "freeze_info": state.get("freeze_info"),
        "scope_histories": state.get("histories"),
        "unit_participation": participation,
        "curve": curve,
        "best": {
            "epoch": best_epoch,
            "valid_mae": float(best_row["valid_mae"]),
            "valid_rmse": float(best_row["valid_rmse"]),
            **{k: _f(best_row.get(k)) for k in ("train_mae", "train_rmse", "train_mae_online")},
            "best_state_valid_replay": {"mae": float(best_out["mae"]), "rmse": float(best_out["rmse"]),
                                        "max_abs_pred_diff_vs_recorded": max_pred_diff},
            "train_at_best": None if train_best is None else
            {"mae": float(train_best["mae"]), "rmse": float(train_best["rmse"])},
        },
        "final": {
            "epoch": int(curve[-1]["epoch"]),
            "valid_mae": float(final_out["mae"]),
            "valid_rmse": float(final_out["rmse"]),
            "train_mae": (float(train_final["mae"]) if train_final is not None
                          else _f(curve[-1].get("train_mae"))),
            "train_rmse": (float(train_final["rmse"]) if train_final is not None
                           else _f(curve[-1].get("train_rmse"))),
            "train_mae_online": _f(curve[-1].get("train_mae_online")),
        },
        "last20": last20,
        "timings": {k: v for k, v in timings.items() if k != "epoch_seconds"},
        "epoch_seconds": timings["epoch_seconds"],
        "seconds_total": float(timings["wall_seconds"]),
        "gpu_hours": float(timings["wall_seconds"] / 3600.0),
        "data_identity": task.data_identity(),
        "environment": S.environment(),
        "git": S.git_state(),
        "device": str(device),
        "checkpoints": {
            "best": None if best_ckpt_sha is None else
            {"path": "checkpoint_best.pt", "sha256": best_ckpt_sha},
            "final": {"path": "checkpoint_final.pt",
                      "sha256": S.sha256_file(out / "checkpoint_final.pt")},
            "prefix": {"path": str(Path(prefix_path)),
                       "sha256": init_info["prefix_checkpoint_sha256"]},
        },
        "stage": "prefix+continuation (prefix curve inherited verbatim)",
        "test_accessed": False,
        "local_frozen_violations": None if controller is None else int(controller.violations),
        "eval_repeat_noise": eval_repeat,
    }
    S.write_json(out / "arm.json", record)
    S.write_curve_csv(out / "curve.csv", curve)
    S.log(f"[{task_name}/{arm}] done: best {task.metric_key} {state['best']['value']:.6f}"
          f"@{best_epoch} final {curve[-1][task.metric_key]:.6f} "
          f"{timings['wall_seconds']:.1f}s")
    return record


# ---------------------------------------------------------------------------
# per-hidden-unit prediction participation
# ---------------------------------------------------------------------------


def unit_participation(task, model, keep_rows: np.ndarray, split: str = "valid") -> dict[str, Any]:
    """How much each hidden unit actually moves the prediction at the end.

    For hidden unit ``r`` the local MLP contributes ``B[:, r] * z_r`` to the
    pre-LayerNorm vector, so ``||B[:, r]|| * mean_batch |z_r|`` is its mean
    contribution norm; ``mean |z_r|`` is its raw activation.  Units are grouped
    by how many of the three input groups they are allowed to read.
    """
    import torch

    torch = torch_module()
    local, first, second, _ = D.local_mlp(model)
    weight = first.weight.detach().to(torch.float64)
    bias = first.bias.detach().to(torch.float64)
    b_col = torch.linalg.vector_norm(second.weight.detach().to(torch.float64), dim=0)
    z_abs = torch.zeros(weight.shape[0], dtype=torch.float64)
    n_atoms = 0
    rows = task.rows[split]
    batch_size = int(task.recipe["eval_batch_size"])
    before = model.training
    model.eval()
    grabbed: dict[str, torch.Tensor] = {}
    handle = first.register_forward_pre_hook(
        lambda _m, inputs: grabbed.__setitem__("x", inputs[0].detach()))
    with torch.no_grad():
        for start in range(0, int(rows.size), batch_size):
            chunk = rows[start:start + batch_size]
            batch = task.to_device(task.make_batch(split, chunk))
            model(batch)
            x = grabbed["x"].to(torch.float64)
            pre = weight @ x.T + bias.unsqueeze(1)
            z = torch.nn.functional.silu(pre)
            z_abs += z.abs().sum(dim=1).cpu()
            n_atoms += int(x.shape[0])
    handle.remove()
    model.train(before)
    mean_abs = (z_abs / max(n_atoms, 1)).cpu().numpy()
    contribution = (b_col.cpu().numpy() * mean_abs)
    member = np.zeros((weight.shape[0], len(S.GROUPS)), dtype=bool)
    keep = np.asarray(keep_rows, dtype=np.int64)
    for gi in range(len(S.GROUPS)):
        member[keep[gi], gi] = True
    counts = member.sum(axis=1)
    total = float(contribution.sum())
    classes = {}
    for label, mask in (("full_scope_3", counts == 3), ("two_groups", counts == 2),
                        ("one_group", counts == 1), ("no_input_0", counts == 0)):
        classes[label] = {
            "n_units": int(mask.sum()),
            "mean_activation_abs_z": float(np.mean(mean_abs[mask])) if mask.any() else None,
            "mean_contribution_norm": float(np.mean(contribution[mask])) if mask.any() else None,
            "contribution_share": float(contribution[mask].sum() / total) if (mask.any() and total > 0) else None,
        }
    order = np.argsort(-contribution)
    return {
        "split": split,
        "n_atoms": int(n_atoms),
        "per_group_counts": {name: int(keep[gi].size) for gi, name in enumerate(S.GROUPS)},
        "classes": classes,
        "top10_units": [
            {"unit": int(r), "groups": [S.GROUPS[gi] for gi in range(len(S.GROUPS)) if member[r, gi]],
             "mean_activation_abs_z": float(mean_abs[r]),
             "contribution_norm": float(contribution[r])}
            for r in order[:10]
        ],
        "dead_units_zero_activation": int((mean_abs == 0).sum()),
        "note": ("participation = ||B[:,r]|| * mean_atom |z_r| on the evaluation "
                 "split; a descriptive measure, never an interpretation of a unit "
                 "as a chemical group"),
    }
