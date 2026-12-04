"""Part A: frozen GX-EGO2 representation, K=4, the SN-V / SN-Q decomposition.

Reuses, read-only, the inherited shared root-state cache and the previous
round's ``MaskedCommonReader`` / ``Bottleneck`` / frozen 120-epoch recipe.  Only
two new arms are built and trained:

    SN-V  sum + mean + size + second moment
    SN-Q  sum + mean + size + learned nonlinear pooling

The historical ``SN`` and ``SN-D`` arms are replayed from their committed
checkpoints and compared with their committed metrics/predictions; they are
never retrained.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Mapping, Sequence

import numpy as np

import els_common as C

_TORCH = None


def torch():
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


# ---------------------------------------------------------------------------
# construction -- initial-state order identical to the previous round
# ---------------------------------------------------------------------------


def build_arm(arm: str, b) -> LM.ReadoutArm:
    if arm not in C.PART_A_BLOCKS:
        raise KeyError(arm)
    # ``gord_models.build_reader`` seeded once, then ``crc_models.build_reader``
    # seeded again; the projection was constructed afterwards.  Mirroring the
    # order preserves the previous round's bit-identical initial parameters.
    C.GR.set_global_seeds(C.PART_A_SEED)
    C.GR.set_global_seeds(C.PART_A_SEED)
    reader = C.LM.MaskedCommonReader(b.norm, C.part_a_block_mask(arm))
    bottleneck = C.GM.Bottleneck(C.PART_A_K)
    return C.LM.ReadoutArm(arm, bottleneck, reader)


def parameter_report(model: LM.ReadoutArm) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    bottleneck = int(sum(p.numel() for n, p in named if n.startswith("bottleneck.")))
    return {
        "n_parameters": total,
        "bottleneck_parameters": bottleneck,
        "head_parameters": total - bottleneck,
        "n_parameter_tensors": len(named),
        "parameter_names": [n for n, _ in named],
        "parameter_shapes": {n: list(p.shape) for n, p in named},
        "k": int(model.k),
    }


def init_report(model: LM.ReadoutArm) -> dict[str, Any]:
    named = dict(model.named_parameters())
    params = {k: v.detach().clone() for k, v in model.state_dict().items() if k in named}
    buffers = {k: v.detach().clone() for k, v in model.state_dict().items() if k not in named}
    bottleneck = {k: v for k, v in params.items() if k.startswith("bottleneck.")}
    head = {k: v for k, v in params.items() if not k.startswith("bottleneck.")}
    return {
        "parameter_state_sha256": C.sha256_state(params),
        "bottleneck_sha256": C.sha256_state(bottleneck),
        "head_sha256": C.sha256_state(head),
        "buffer_sha256": C.sha256_state(buffers),
        "parameter_names": sorted(params),
        "n_parameter_tensors": len(params),
    }


def mask_report(model: LM.ReadoutArm) -> dict[str, Any]:
    mask = model.reader.block_mask.detach().cpu().numpy().astype(bool)
    return {
        "mask_sha256": C.sha256_array(mask.astype(np.uint8)),
        "enabled_blocks": list(C.PART_A_BLOCKS[model.arm]),
        "disabled_blocks": [name for name in C.BLOCKS if name not in C.PART_A_BLOCKS[model.arm]],
        "n_enabled": int(mask.sum()),
        "n_disabled": int((~mask).sum()),
    }


def load_historical(model: LM.ReadoutArm, path) -> dict[str, Any]:
    ckpt = torch().load(str(path), map_location="cpu", weights_only=False)
    state = ckpt["model_state"]
    current = model.state_dict()
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    incompatible = sorted(k for k in state if k in current and tuple(state[k].shape) != tuple(current[k].shape))
    if missing or unexpected or incompatible:
        raise RuntimeError(f"historical checkpoint mismatch: missing={missing} "
                           f"unexpected={unexpected} incompatible={incompatible}")
    model.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)
    loaded_mask = state["reader.block_mask"].detach().cpu().numpy().astype(bool)
    expected_mask = C.part_a_block_mask(model.arm)
    if not np.array_equal(loaded_mask, expected_mask):
        raise RuntimeError("historical checkpoint block mask differs from the protocol mask")
    return {"epoch": int(ckpt.get("epoch", -1)), "unit": ckpt.get("arm", ckpt.get("unit")),
            "keys": len(state)}


# ---------------------------------------------------------------------------
# evaluation helpers (historical ldr_train semantics)
# ---------------------------------------------------------------------------


def predict(model, cache, split: str, device, batch_graphs: int | None = None,
            rows: Sequence[int] | None = None) -> dict[str, Any]:
    t = torch()
    sd = cache.splits[split]
    order = sd.eval_rows if rows is None else np.asarray(rows, dtype=np.int64)
    size = int(batch_graphs if batch_graphs is not None else C.PART_A_EVAL_BATCH_SIZE)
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
        "split": split, "rows": order, "row_ids": sd.row_ids[order],
        "y_raw": y_raw, "pred_std": pred_std, "pred_raw": pred_raw,
        "rmse_raw": C.rmse(pred_raw, y_raw), "n_rows": int(order.size),
    }


_PRED_KEYS = ("row_id", "y_raw", "pred_raw", "pred_std")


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
    torch().save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, path)


# ---------------------------------------------------------------------------
# training (verbatim previous-round protocol)
# ---------------------------------------------------------------------------


def train_arm(*, arm: str, b, cache, device, out_dir, epochs: int = C.PART_A_EPOCHS,
              stop_after_epochs: int | None = None, save: bool = True,
              log_every: int = 20) -> dict[str, Any]:
    t = torch()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_arm(arm, b)
    init = init_report(model)
    params = parameter_report(model)
    model = model.to(device)
    n_train = int(cache.splits["train"].n_graphs)
    spe = int(np.ceil(n_train / C.PART_A_BATCH_SIZE))
    total_steps = int(epochs) * spe
    optimizer = t.optim.AdamW(model.parameters(), lr=C.PART_A_PEAK_LR,
                              betas=tuple(C.PART_A_ADAM_BETAS), eps=C.PART_A_ADAM_EPS,
                              weight_decay=C.PART_A_WEIGHT_DECAY)
    C.GR.set_global_seeds(C.PART_A_SEED)
    rng = np.random.default_rng(C.PART_A_SEED)
    train_rows = np.arange(n_train, dtype=np.int64)
    y_std = cache.splits["train"].y_std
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
        for start in range(0, order.size, C.PART_A_BATCH_SIZE):
            chunk = order[start:start + C.PART_A_BATCH_SIZE]
            batch = cache.batch("train", chunk, device)
            pred = model(batch)
            target = t.as_tensor(y_std[chunk], dtype=t.float32, device=device)
            lr = C.G.lr_at(state["global_step"], total_steps)
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            loss = t.nn.functional.mse_loss(pred, target)
            loss.backward()
            gn = float(t.nn.utils.clip_grad_norm_(model.parameters(), C.PART_A_GRAD_CLIP))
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
            metrics[f"{split}_mae_raw"] = float(np.abs(out["pred_raw"] - out["y_raw"]).mean())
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
                                 {"arm": arm, "seed": C.PART_A_SEED, "epoch": epoch,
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
                                 {"arm": arm, "seed": C.PART_A_SEED, "epoch": epoch})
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
        "k": C.PART_A_K,
        "seed": C.PART_A_SEED,
        "dataset": b.dataset,
        "epochs_requested": int(epochs),
        "epochs_run": len(curves),
        "stopped_early": bool(len(curves) < int(epochs)),
        "enabled_blocks": list(C.PART_A_BLOCKS[arm]),
        "disabled_blocks": [n for n in C.BLOCKS if n not in C.PART_A_BLOCKS[arm]],
        "plan": {
            "epochs": int(epochs), "batch_size": C.PART_A_BATCH_SIZE,
            "eval_batch_size": C.PART_A_EVAL_BATCH_SIZE, "steps_per_epoch": spe,
            "total_steps": total_steps, "peak_lr": C.PART_A_PEAK_LR,
            "min_lr": C.PART_A_MIN_LR, "weight_decay": C.PART_A_WEIGHT_DECAY,
            "grad_clip": C.PART_A_GRAD_CLIP, "optimizer": "AdamW",
            "lr_schedule": "per-step cosine, no warmup",
            "loss": "mse_on_train_standardised_target",
            "selection": "strict minimum Valid raw RMSE (descriptive only)",
            "test_accessed": False,
        },
        "parameters": params,
        "init": init,
        "mask": mask_report(model),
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
        "root_state_cache_sha256": C.sha256_file(C.G.CACHE_PATH),
    }
    C.write_json(out_dir / "trajectory.json", summary)
    C.write_json(out_dir / "run.json", {
        "schema": C.SCHEMA_RUN, "arm": arm, "k": C.PART_A_K, "seed": C.PART_A_SEED,
        "status": "completed", "epochs_run": len(curves),
        "enabled_blocks": summary["enabled_blocks"], "disabled_blocks": summary["disabled_blocks"],
        "best": summary["best"], "final": summary["final"], "last20": last20,
        "parameters": params, "init": init, "mask": summary["mask"],
        "batch_order_sha256": summary["batch_order_sha256"],
        "seconds_total": elapsed, "gpu_hours": summary["gpu_hours"],
        "git": summary["git"], "environment": summary["environment"],
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
        "root_state_cache_sha256": summary["root_state_cache_sha256"],
    })
    _write_curve_csv(out_dir / "curve.csv", curves)
    return summary


# ---------------------------------------------------------------------------
# historical reference replay
# ---------------------------------------------------------------------------


def _load_stored(path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def historical_reference(b, cache, device) -> dict[str, Any]:
    """Verify the inherited SN / SN-D metrics, predictions and protocol."""
    out: dict[str, Any] = {"arms": {}, "check_epochs": {}}
    ok = True
    for arm in C.PART_A_HISTORICAL_ARMS:
        run = C.read_json(C.LDR_RESULTS / arm / "run.json")
        stored = _load_stored(C.LDR_RESULTS / arm / "final_predictions.npz")
        model = build_arm(arm, b).to(device)
        load = load_historical(model, C.LDR_RESULTS / arm / "checkpoint_final.pt")
        model.eval()
        entry: dict[str, Any] = {
            "load": load,
            "stored_metrics": {"best": run["best"], "final": run["final"],
                               "last20": run["last20"]},
            "expected_metrics": C.PART_A_HISTORY[arm],
            "metric_deltas": {
                key: abs(float(run[key]["valid_rmse_raw"] if key == "best" else run[key]["valid_rmse_raw"])
                         - C.PART_A_HISTORY[arm][key])
                for key in ("best", "final", "last20")
            },
            "splits": {},
        }
        for split in C.SPLITS:
            pred = predict(model, cache, split, device)
            stored_pred = stored[f"{split}_pred_raw"]
            entry["splits"][split] = {
                "rmse_raw": pred["rmse_raw"],
                "max_abs_pred_raw_diff_vs_stored": float(np.max(np.abs(pred["pred_raw"] - stored_pred))),
                "row_id_identical": bool(np.array_equal(
                    pred["row_ids"], stored[f"{split}_row_id"].astype(np.int64))),
                "n_rows": pred["n_rows"],
            }
        entry["passes"] = bool(
            max(entry["metric_deltas"].values()) <= 1e-12
            and entry["splits"]["valid"]["row_id_identical"]
            and entry["splits"]["valid"]["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
            and entry["splits"]["train"]["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
            and abs(entry["splits"]["valid"]["rmse_raw"] - C.PART_A_HISTORY[arm]["final"]) <= 1e-5
        )
        ok = ok and entry["passes"]
        out["arms"][arm] = entry
    # protocol identity: initial parameters and the 120-epoch batch order
    init_hashes = {arm: init_report(build_arm(arm, b))["parameter_state_sha256"]
                   for arm in C.PART_A_ALL_ARMS}
    out["init_parameter_sha256"] = init_hashes
    out["init_matches_history"] = all(v == C.PART_A_HISTORY_INIT for v in init_hashes.values())
    rng = np.random.default_rng(C.PART_A_SEED)
    rows = np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64)
    orders = [C.sha256_array(rng.permutation(rows)) for _ in range(C.PART_A_EPOCHS)]
    out["batch_order_120_sha256"] = C.sha256_json(orders)
    out["batch_order_matches_history"] = out["batch_order_120_sha256"] == C.BATCH_ORDER_120
    out["tolerance_note"] = (
        "historical metrics are exact committed values (<=1e-12); replayed predictions "
        "use the inherited chunking, tolerance 1e-4 raw (float32 reassociation); "
        "RMSE tolerance 1e-5"
    )
    out["passes"] = bool(ok and out["init_matches_history"] and out["batch_order_matches_history"])
    return out


def timing_precheck(b, cache, device, epochs: int = 2) -> dict[str, Any]:
    """Short Part A timing precheck; weights are discarded."""
    t0 = time.perf_counter()
    out_dir = C.ANALYSIS / "timing_part_a"
    summary = train_arm(arm="SN-V", b=b, cache=cache, device=device, out_dir=out_dir,
                        epochs=epochs, save=False, log_every=1)
    per_epoch = summary["seconds_total"] / max(summary["epochs_run"], 1)
    predicted = per_epoch * 2 * C.PART_A_EPOCHS
    report = {
        "epochs": int(epochs),
        "per_epoch_seconds": per_epoch,
        "arms": 2,
        "epochs_per_arm": C.PART_A_EPOCHS,
        "extrapolated_training_seconds": predicted,
        "extrapolated_training_gpu_hours": predicted / 3600.0,
        "budget": {
            "target_gpu_hours": C.BUDGET["part_a_target_gpu_hours"],
            "hard_gpu_hours": C.BUDGET["part_a_hard_gpu_hours"],
        },
        "created_at": C.utcnow(),
    }
    report["verdict"] = ("PASS" if report["extrapolated_training_gpu_hours"]
                         <= C.BUDGET["part_a_hard_gpu_hours"] else "COMPUTE_BLOCKED")
    C.write_json(C.ANALYSIS / "timing_part_a.json", report)
    C.log(f"part-a timing: {report['extrapolated_training_gpu_hours']:.4f} A100-h -> "
          f"{report['verdict']}")
    return report


def train_new_arms(b, cache, device, arms: Sequence[str] | None = None) -> dict[str, Any]:
    order = list(arms) if arms else list(C.PART_A_NEW_ARMS)
    timing = C.read_json(C.ANALYSIS / "timing_part_a.json")
    if timing.get("verdict") != "PASS":
        raise RuntimeError(f"Part A timing verdict {timing.get('verdict')}: refusing to train")
    progress_path = C.ANALYSIS / "progress_part_a.json"
    progress = C.read_json(progress_path) if progress_path.is_file() else {"runs": {}}
    t0 = time.perf_counter()
    for arm in order:
        if arm not in C.PART_A_NEW_ARMS:
            raise SystemExit(f"unknown Part A arm {arm}")
        done_path = C.RESULTS / arm / "run.json"
        if done_path.is_file():
            run = C.read_json(done_path)
            if run.get("status") == "completed" and int(run.get("epochs_run", -1)) == C.PART_A_EPOCHS:
                C.log(f"{arm}: already completed, skipping")
                progress["runs"][arm] = {"status": "completed", "skipped": True}
                continue
        C.log(f"{arm}: training {C.PART_A_EPOCHS} epochs (blocks={C.PART_A_BLOCKS[arm]})")
        summary = train_arm(arm=arm, b=b, cache=cache, device=device, out_dir=C.RESULTS / arm)
        progress["runs"][arm] = {
            "status": "completed", "gpu_hours": summary["gpu_hours"],
            "best": summary["best"], "final": summary["final"], "last20": summary["last20"],
            "enabled_blocks": summary["enabled_blocks"],
        }
        progress["updated_at"] = C.utcnow()
        C.write_json(progress_path, progress)
        C.log(f"{arm}: done best {summary['best']['valid_rmse_raw']:.6f} "
              f"final {summary['final']['valid_rmse_raw']:.6f} "
              f"last20 {summary['last20']['valid_rmse_raw']:.6f}")
    progress["total_seconds"] = time.perf_counter() - t0
    progress["updated_at"] = C.utcnow()
    C.write_json(progress_path, progress)
    return progress


def replay_new_checkpoints(b, cache, device) -> dict[str, Any]:
    """Post-training replay of the two new Part A checkpoints."""
    out: dict[str, Any] = {"arms": {}}
    ok = True
    for arm in C.PART_A_NEW_ARMS:
        run = C.read_json(C.RESULTS / arm / "run.json")
        stored = _load_stored(C.RESULTS / arm / "final_predictions.npz")
        model = build_arm(arm, b).to(device)
        load = load_historical(model, C.RESULTS / arm / "checkpoint_final.pt")
        model.eval()
        entry: dict[str, Any] = {"load": load, "splits": {}}
        for split in C.SPLITS:
            pred = predict(model, cache, split, device)
            entry["splits"][split] = {
                "rmse_raw": pred["rmse_raw"],
                "delta_vs_run_final": abs(pred["rmse_raw"] - float(
                    run["final"]["valid_rmse_raw"] if split == "valid" else run["final"]["train_rmse_raw"])),
                "max_abs_pred_raw_diff_vs_stored": float(np.max(np.abs(
                    pred["pred_raw"] - stored[f"{split}_pred_raw"]))),
                "row_id_identical": bool(np.array_equal(
                    pred["row_ids"], stored[f"{split}_row_id"].astype(np.int64))),
            }
        entry["passes"] = bool(
            entry["splits"]["valid"]["row_id_identical"]
            and entry["splits"]["valid"]["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
            and entry["splits"]["valid"]["delta_vs_run_final"] <= 1e-5
        )
        ok = ok and entry["passes"]
        out["arms"][arm] = entry
    out["passes"] = bool(ok)
    return out


def run_all(b, cache, device, *, skip_training: bool = False) -> dict[str, Any]:
    ref = historical_reference(b, cache, device)
    C.write_json(C.ANALYSIS / "part_a_reference.json", ref)
    if not ref["passes"]:
        raise RuntimeError("Part A historical reference could not be reproduced: REFERENCE_MISMATCH")
    timing = timing_precheck(b, cache, device)
    if timing["verdict"] != "PASS":
        raise RuntimeError("Part A timing precheck exceeds the hard budget: COMPUTE_BLOCKED")
    if not skip_training:
        train_new_arms(b, cache, device)
    replay = replay_new_checkpoints(b, cache, device)
    C.write_json(C.ANALYSIS / "part_a_post.json", replay)
    if not replay["passes"]:
        raise RuntimeError("Part A checkpoint replay failed")
    return {"reference": ref, "timing": timing, "replay": replay}
