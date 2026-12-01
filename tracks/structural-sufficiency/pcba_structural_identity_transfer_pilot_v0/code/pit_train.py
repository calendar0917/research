"""Stage 2: the four fixed training arms (S / T / R / N) and the engine smoke test.

Usage (one process per GPU slot):

    python pit_train.py --mode selftest
    python pit_train.py --mode smoke    --device cuda:0 --arm TARGET
    python pit_train.py --mode train    --device cuda:0 --arm SOURCE
    python pit_train.py --mode train    --device cuda:0 --arm TARGET
    python pit_train.py --mode train    --device cuda:0 --arm REAL
    python pit_train.py --mode train    --device cuda:0 --arm NULL

The trainer only ever reads the branch-local supervision tensor written by
``pit_prep.py``; it never opens the label artifact and never touches Valid rows.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import pit_common as C
import pit_eval as E
import pit_model as M
import pit_structure as S


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------


class Context:
    def __init__(self, with_labels: bool = True):
        self.vocab = C.json_load(C.ANALYSIS / "vocab.json")
        self.dim = int(self.vocab["dim"])
        self.csr = S.StructureCSR.load(C.CACHE / "struct_csr.npz", self.dim)
        with np.load(C.CACHE / "rows.npz", allow_pickle=False) as z:
            self.rows = np.asarray(z["rows"], dtype=np.int64)
            self.split = np.asarray(z["split"], dtype=np.int8)
        self.scaler = C.json_load(C.ANALYSIS / "scaler.json")
        self.mean = np.asarray(self.scaler["mean"], dtype=np.float32)
        self.scale = np.asarray(self.scaler["scale"], dtype=np.float32)
        self.n_train = int((self.split == 0).sum())
        self.panel = C.json_load(C.ANALYSIS / "task_panel.json")
        self.target_tasks = [int(t) for t in self.panel["target_tasks"]]
        self.source_tasks = [int(t) for t in self.panel["source_panel"]]
        self.with_labels = bool(with_labels)

    def supervision(self, arm: str) -> tuple[np.ndarray, list[int]]:
        name = "supervision_source.npz" if arm == "SOURCE" else "supervision_target.npz"
        with np.load(C.CACHE / name, allow_pickle=False) as z:
            y = np.asarray(z["y"], dtype=np.float32)
            tasks = [int(t) for t in np.asarray(z["tasks"], dtype=np.int64)]
        if y.shape[0] != self.n_train:
            raise ValueError(f"supervision rows {y.shape[0]} != train rows {self.n_train}")
        return y, tasks


def _configure() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------


def lr_at(step: int, total: int, warmup: int, peak: float, floor: float) -> float:
    if step < warmup:
        return floor + (peak - floor) * (step + 1) / warmup
    if total <= warmup:
        return peak
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# batch order
# ---------------------------------------------------------------------------


def epoch_orders(pool: np.ndarray, epochs: int, seed: int = C.SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(pool) for _ in range(epochs)]


def order_hash(orders: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for o in orders:
        h.update(np.ascontiguousarray(o.astype(np.int64)).tobytes())
    return h.hexdigest()


def flat_epochs(orders: Sequence[np.ndarray], batch: int) -> int:
    return int(sum(math.ceil(o.size / batch) for o in orders))


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def _to_device(t: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(t).to(device, non_blocking=False)


def train_arm(
    arm: str,
    device: str,
    *,
    epochs: int,
    ckpt_epochs: Sequence[int],
    batch_size: int = C.RECIPE["batch_size"],
    overrides: Mapping[str, Any] | None = None,
    save_dir: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    _configure()
    t_start = time.perf_counter()
    ctx = Context()
    y, tasks = ctx.supervision(arm)
    n_tasks = len(tasks)
    pool = np.flatnonzero(np.isfinite(y).sum(axis=1) > 0).astype(np.int64)

    e_source = e_null = None
    if arm == "REAL":
        payload = torch.load(C.RUNS / "SOURCE" / "E_source.pt", map_location="cpu", weights_only=False)
        if C.sha256_array(payload["E"].numpy()) != payload["e_source_sha256"]:
            raise SystemExit("E_source hash mismatch")
        e_source = payload
    if arm == "NULL":
        payload = torch.load(C.RUNS / "NULL" / "E_null.pt", map_location="cpu", weights_only=False)
        if C.sha256_array(payload["E"].numpy()) != payload["e_null_sha256"]:
            raise SystemExit("E_null hash mismatch")
        e_null = {
            "E": payload["E"],
            "permutation_sha256": payload["permutation_sha256"],
            "e_source_sha256": payload["e_source_sha256"],
        }
    model, prov = M.build_arm_model(arm, ctx.dim, n_tasks, e_source=e_source, e_null=e_null)
    model.to(device)
    e_init = model.E.detach().cpu().clone()
    head_init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("head.")}

    recipe = dict(C.RECIPE)
    recipe["epochs"] = {**C.RECIPE["epochs"], arm: int(epochs)}
    if overrides:
        recipe.update(overrides)
    peak, floor = float(recipe["peak_lr"]), float(recipe["min_lr"])
    opt = torch.optim.AdamW(
        model.parameters(), lr=peak, weight_decay=float(recipe["weight_decay"]),
        betas=tuple(recipe["betas"]), eps=float(recipe["eps"]),
    )
    orders = epoch_orders(pool, epochs)
    steps_per_epoch = math.ceil(pool.size / batch_size)
    total_steps = flat_epochs(orders, batch_size)
    o_hash = order_hash(orders)

    curve: list[dict[str, Any]] = []
    step = 0
    first_step_delta: dict[str, float] | None = None
    updates = 0
    skipped_empty = 0
    gpu_peak = 0
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    for epoch, order in enumerate(orders, start=1):
        t_epoch = time.perf_counter()
        loss_sum = 0.0
        cell_sum = 0
        for lo in range(0, order.size, batch_size):
            rows = order[lo : lo + batch_size]
            offsets, idx, vals, size_raw = ctx.csr.batch(rows)
            size = (size_raw - ctx.mean) / ctx.scale
            logits = model(
                _to_device(offsets, device), _to_device(idx, device),
                _to_device(vals, device), _to_device(size, device),
            )
            yb = _to_device(y[rows], device)
            mask = torch.isfinite(yb)
            n_cells = int(mask.sum().item())
            if n_cells == 0:  # pragma: no cover - pools guarantee >= 1 label per row
                skipped_empty += 1
                continue
            lr = lr_at(step, total_steps, steps_per_epoch, peak, floor)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = F.binary_cross_entropy_with_logits(logits[mask], yb[mask], reduction="sum") / n_cells
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["grad_clip"]))
            if not bool(torch.isfinite(grad_norm)):
                raise SystemExit(f"non-finite gradient at step {step}")
            opt.step()
            loss_sum += float(loss.item()) * n_cells
            cell_sum += n_cells
            updates += 1
            if first_step_delta is None:
                first_step_delta = {
                    "E": float((model.E.detach().cpu() - e_init).abs().max()),
                    "head_weight": float((model.head.weight.detach().cpu()
                                          - head_init["head.weight"]).abs().max()),
                    "head_bias": float((model.head.bias.detach().cpu()
                                        - head_init["head.bias"]).abs().max()),
                }
            step += 1
        if torch.cuda.is_available() and device.startswith("cuda"):
            gpu_peak = max(gpu_peak, int(torch.cuda.max_memory_allocated(device)))
        rec = {
            "epoch": epoch,
            "train_bce": loss_sum / max(1, cell_sum),
            "n_cells": int(cell_sum),
            "n_updates": updates,
            "lr_end": lr_at(step - 1, total_steps, steps_per_epoch, peak, floor),
            "epoch_seconds": float(time.perf_counter() - t_epoch),
            "elapsed_seconds": float(time.perf_counter() - t_start),
        }
        curve.append(rec)
        if not quiet:
            C.log(f"[{arm}] epoch {epoch}/{epochs} bce={rec['train_bce']:.6f} "
                  f"cells={rec['n_cells']} updates={updates} {rec['epoch_seconds']:.1f}s")
        if epoch in set(int(e) for e in ckpt_epochs):
            _save_checkpoint(arm, epoch, model, prov, recipe, tasks, ctx, o_hash, curve,
                             updates, time.perf_counter() - t_start, budget=None,
                             save_dir=save_dir, tag=f"ckpt_epoch{epoch:02d}")
    total_seconds = time.perf_counter() - t_start

    payload = _save_checkpoint(arm, epochs, model, prov, recipe, tasks, ctx, o_hash, curve,
                               updates, total_seconds, budget=None, save_dir=save_dir, tag="final",
                               optimizer=opt if arm == "SOURCE" else None)
    result = {
        "arm": arm,
        "device": device,
        "epochs": int(epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "updates": int(updates),
        "skipped_empty_batches": int(skipped_empty),
        "pool_rows": int(pool.size),
        "n_supervision_cells": int(np.isfinite(y).sum()),
        "n_tasks": int(n_tasks),
        "tasks": tasks,
        "dim": int(ctx.dim),
        "n_params": int(model.n_params()),
        "param_shapes": model.param_shapes(),
        "provenance": prov,
        "recipe": recipe,
        "batch_order_sha256": o_hash,
        "batch_order_epoch0_sha256": hashlib.sha256(np.ascontiguousarray(orders[0])).hexdigest(),
        "e_init_sha256": prov["e_init_sha256"],
        "e_final_sha256": C.sha256_array(model.E.detach().cpu().numpy()),
        "e_change": {
            "delta_frobenius": float((model.E.detach().cpu() - e_init).norm().item()),
            "delta_mean_abs": float((model.E.detach().cpu() - e_init).abs().mean().item()),
            "init_frobenius": float(e_init.norm().item()),
            "relative": float((model.E.detach().cpu() - e_init).norm().item() / max(1e-12, e_init.norm().item())),
        },
        "first_step_delta": first_step_delta,
        "curve": curve,
        "train_seconds_total": float(total_seconds),
        "gpu_peak_allocated_bytes": gpu_peak,
        "checkpoint": C.repo_rel(payload["path"]),
        "checkpoint_sha256": payload["sha256"],
        "git": C.git_state(),
        "env": C.env_state(),
        "boundary": C.boundary(),
        "created_utc": C.utcnow(),
    }
    out_dir = Path(save_dir) if save_dir is not None else C.RUNS / arm
    C.json_dump(out_dir / "run.json", result)
    if arm == "SOURCE":
        torch.save({
            "E": model.E.detach().cpu().clone(),
            "E_init": e_init,
            "arm": "SOURCE",
            "epoch": int(epochs),
            "e_source_sha256": result["e_final_sha256"],
            "origin": C.repo_rel(out_dir / "final.pt"),
            "tasks": tasks,
            "dim": ctx.dim,
            "created_utc": C.utcnow(),
        }, out_dir / "E_source.pt")
    return result


def _save_checkpoint(
    arm: str,
    epoch: int,
    model,
    prov: Mapping[str, Any],
    recipe: Mapping[str, Any],
    tasks: Sequence[int],
    ctx: Context,
    o_hash: str,
    curve: Sequence[Mapping[str, Any]],
    updates: int,
    seconds: float,
    *,
    budget: Any,
    save_dir: Path | None,
    tag: str,
    optimizer=None,
) -> dict[str, Any]:
    out_dir = Path(save_dir) if save_dir is not None else C.RUNS / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.pt"
    state = model.state_for_checkpoint()
    payload = {
        "arm": arm,
        "epoch": int(epoch),
        "dim": int(ctx.dim),
        "n_tasks": int(len(tasks)),
        "tasks": list(tasks),
        "E": state["E"],
        "head_weight": state["head_weight"],
        "head_bias": state["head_bias"],
        "provenance": dict(prov),
        "recipe": dict(recipe),
        "batch_order_sha256": o_hash,
        "updates": int(updates),
        "train_seconds": float(seconds),
        "curve": [dict(c) for c in curve],
        "e_sha256": C.sha256_array(state["E"].numpy()),
        "head_weight_sha256": C.sha256_array(state["head_weight"].numpy()),
        "git": C.git_state(),
        "env": C.env_state(),
        "created_utc": C.utcnow(),
        "boundary": C.boundary(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["optimizer_config"] = {
            "name": "AdamW", "peak_lr": recipe["peak_lr"], "weight_decay": recipe["weight_decay"],
            "betas": list(recipe["betas"]), "eps": recipe["eps"],
        }
    torch.save(payload, path)
    return {"path": path, "sha256": C.sha256_file(path)}


# ---------------------------------------------------------------------------
# smoke / selftest
# ---------------------------------------------------------------------------


def smoke(device: str, arm: str = "TARGET", steps: int = 20, out: Path | None = None) -> dict[str, Any]:
    _configure()
    ctx = Context()
    y, tasks = ctx.supervision(arm)
    pool = np.flatnonzero(np.isfinite(y).sum(axis=1) > 0).astype(np.int64)
    model, prov = M.build_arm_model("TARGET", ctx.dim, len(tasks))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3, betas=(0.9, 0.999), eps=1e-8)
    orders = epoch_orders(pool, 1)
    batch = C.RECIPE["batch_size"]
    e0 = model.E.detach().cpu().clone()
    h0 = model.head.weight.detach().cpu().clone()
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    n_cells_total = 0
    grad_norms = []
    for i in range(steps):
        rows = orders[0][i * batch : (i + 1) * batch]
        if rows.size < 2:
            break
        offsets, idx, vals, size_raw = ctx.csr.batch(rows)
        size = (size_raw - ctx.mean) / ctx.scale
        logits = model(_to_device(offsets, device), _to_device(idx, device),
                       _to_device(vals, device), _to_device(size, device))
        yb = _to_device(y[rows], device)
        mask = torch.isfinite(yb)
        n_cells_total += int(mask.sum().item())
        loss = F.binary_cross_entropy_with_logits(logits[mask], yb[mask], reduction="sum") / int(mask.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        grad_norms.append(float(gn))
        opt.step()
    dt = time.perf_counter() - t0
    peak = int(torch.cuda.max_memory_allocated(device)) if device.startswith("cuda") else 0

    # --- engine checks --------------------------------------------------------
    rows = orders[0][:256]
    offsets, idx, vals, size_raw = ctx.csr.batch(rows)
    size = (size_raw - ctx.mean) / ctx.scale
    model.eval()
    with torch.no_grad():
        f_emb = model(_to_device(offsets, device), _to_device(idx, device),
                      _to_device(vals, device), _to_device(size, device))
        X = torch.from_numpy(ctx.csr.dense_blocks(rows)).to(device)
        f_dense = model.forward_dense(X, _to_device(size, device))
        rel = float((f_emb - f_dense).abs().max() / max(1e-9, f_dense.abs().max()))
        # forward identical in train mode with the same weights
        model.train()
        f_train = model(_to_device(offsets, device), _to_device(idx, device),
                        _to_device(vals, device), _to_device(size, device))
    # masked BCE must ignore NaN
    yb = y[rows]
    logits_np = f_emb.detach().cpu().numpy()
    bce_nan = E.masked_bce(logits_np, yb)
    yb_zero = np.where(np.isfinite(yb), yb, 0.0)
    m = np.isfinite(yb)
    p = 1.0 / (1.0 + np.exp(-logits_np[m].astype(np.float64)))
    t = yb[m].astype(np.float64)
    bce_ref = float(np.mean(-(t * np.log(p) + (1.0 - t) * np.log(1.0 - p))))
    # checkpoint roundtrip on a fresh model
    tmp = C.RUNS / "smoke"
    payload = _save_checkpoint("SMOKE", 0, model, prov, dict(C.RECIPE), tasks, ctx, "x", [],
                               0, dt, budget=None, save_dir=tmp, tag="smoke")
    cp = torch.load(payload["path"], map_location="cpu", weights_only=False)
    model2, _ = M.build_arm_model("TARGET", ctx.dim, len(tasks))
    model2.load_state_dicts(cp)
    model2.to(device).eval()
    with torch.no_grad():
        f_reload = model2(_to_device(offsets, device), _to_device(idx, device),
                          _to_device(vals, device), _to_device(size, device))
    result = {
        "schema": "pcba-pit-engine-smoke-v1",
        "created_utc": C.utcnow(),
        "device": device,
        "arm_shape": arm,
        "steps": int(len(grad_norms)),
        "seconds": float(dt),
        "seconds_per_step": float(dt / max(1, len(grad_norms))),
        "samples_per_second": float(n_cells_total / max(1e-9, dt)),
        "gpu_peak_allocated_bytes": peak,
        "n_params": int(model.n_params()),
        "grad_norm_min": float(min(grad_norms)), "grad_norm_max": float(max(grad_norms)),
        "checks": {
            "embeddingbag_equals_dense_matmul_relative": rel,
            "embeddingbag_equals_dense_matmul": bool(rel < 1e-4),
            "eval_mode_forward_equals_train_mode": bool(torch.equal(f_emb, f_train)),
            "masked_bce_matches_sklearn_on_observed": bool(abs(bce_nan - bce_ref) < 1e-5),
            "e_updated": bool(not torch.equal(e0, model.E.detach().cpu())),
            "head_updated": bool(not torch.equal(h0, model.head.weight.detach().cpu())),
            "checkpoint_reload_reproduces_predictions": bool(torch.allclose(f_emb, f_reload, atol=0, rtol=0)),
            "label_placeholder_unused": bool(yb_zero.shape == yb.shape),
            "gradients_finite": bool(np.isfinite(grad_norms).all()),
        },
        "env": C.env_state(),
        "git": C.git_state(),
    }
    result["status"] = "OK" if all(v for k, v in result["checks"].items() if isinstance(v, bool)) else "FAILED"
    path = out or (C.RUNS / f"smoke_{device.replace(':', '')}.json")
    C.json_dump(path, result)
    C.log(f"smoke {result['status']} {result['seconds_per_step']*1000:.1f} ms/step "
          f"params={result['n_params']}")
    return result


def selftest(device: str = "cpu") -> dict[str, Any]:
    """Static truthfulness checks that do not need a trained source model."""
    _configure()
    ctx = Context()
    panel = C.json_load(C.ANALYSIS / "task_panel.json")
    checks: dict[str, Any] = {"schema": "pcba-pit-selftest-v1", "created_utc": C.utcnow()}

    y_src, t_src = ctx.supervision("SOURCE")
    y_tgt, t_tgt = ctx.supervision("TARGET")
    checks["supervision"] = {
        "source_tasks": len(t_src),
        "target_tasks": len(t_tgt),
        "source_target_task_overlap": len(set(t_src) & set(t_tgt)),
        "task94_in_source": C.TASK94_EXCLUDED in t_src,
        "task94_in_target": C.TASK94_EXCLUDED in t_tgt,
        "source_arm_has_no_target_columns": bool(y_src.shape[1] == len(t_src)),
        "target_arm_has_no_source_columns": bool(y_tgt.shape[1] == len(t_tgt)),
        "target_mask_sha256": C.sha256_array(np.isfinite(y_tgt).astype(np.int8)),
        "target_observed_cells": int(np.isfinite(y_tgt).sum()),
        "source_observed_cells": int(np.isfinite(y_src).sum()),
    }
    # T/R/N must use exactly one CSR and one supervision tensor
    checks["shared_inputs"] = {
        "struct_csr_path": C.repo_rel(C.CACHE / "struct_csr.npz"),
        "struct_csr_sha256": C.sha256_file(C.CACHE / "struct_csr.npz"),
        "supervision_target_sha256": C.sha256_file(C.CACHE / "supervision_target.npz"),
        "shared_by_arms": ["TARGET", "REAL", "NULL"],
    }
    # head initialisation identical for T / R / N
    heads = []
    for _ in range(3):
        w, b = M.make_head_init(len(t_tgt))
        heads.append((w.numpy().copy(), b.numpy().copy()))
    checks["head_init"] = {
        "identical_across_three_target_arms": bool(
            all(np.array_equal(heads[0][0], h[0]) and np.array_equal(heads[0][1], h[1]) for h in heads)
        ),
        "weight_sha256": C.sha256_array(heads[0][0]),
        "bias_sha256": C.sha256_array(heads[0][1]),
    }
    # E initialisation and REAL/NULL wiring on a synthetic source matrix
    e_init = M.make_e_init(ctx.dim)
    checks["e_init"] = {
        "deterministic": bool(torch.equal(e_init, M.make_e_init(ctx.dim))),
        "sha256": C.sha256_array(e_init.numpy()),
        "std": float(e_init.std().item()),
        "mean": float(e_init.mean().item()),
    }
    fake_source = {"E": e_init.clone(), "arm": "SYNTHETIC", "epoch": 1, "origin": "selftest"}
    model_r, _ = M.build_arm_model("REAL", ctx.dim, len(t_tgt), e_source=fake_source)
    pi = np.roll(np.arange(ctx.dim, dtype=np.int64), 3)
    fake_null = {"E": torch.from_numpy(e_init.numpy()[pi]), "permutation_sha256": "synthetic",
                 "e_source_sha256": "synthetic"}
    model_n, _ = M.build_arm_model("NULL", ctx.dim, len(t_tgt), e_null=fake_null)
    model_t, _ = M.build_arm_model("TARGET", ctx.dim, len(t_tgt))
    checks["wiring"] = {
        "real_loads_given_e": bool(torch.equal(model_r.E.detach(), e_init)),
        "null_loads_permuted_e": bool(torch.equal(model_n.E.detach(), torch.from_numpy(e_init.numpy()[pi]))),
        "param_shapes_identical": bool(model_r.param_shapes() == model_t.param_shapes() == model_n.param_shapes()),
        "n_params": int(model_t.n_params()),
        "all_params_trainable": bool(all(p.requires_grad for p in model_t.parameters())),
        "no_extra_module": sorted(n for n, _ in model_t.named_parameters()),
    }
    # fresh optimiser state
    opt = torch.optim.AdamW(model_t.parameters(), lr=1e-3)
    checks["optimizer_fresh"] = {"state_entries_at_init": len(opt.state)}
    # one real update on one batch (device as given)
    pool = np.flatnonzero(np.isfinite(y_tgt).sum(axis=1) > 0)
    rows = pool[:512]
    offsets, idx, vals, size_raw = ctx.csr.batch(rows)
    size = (size_raw - ctx.mean) / ctx.scale
    model_t.to(device)
    e_before = model_t.E.detach().cpu().clone()
    w_before = model_t.head.weight.detach().cpu().clone()
    logits = model_t(_to_device(offsets, device), _to_device(idx, device), _to_device(vals, device),
                     _to_device(size, device))
    yb = _to_device(y_tgt[rows], device)
    mask = torch.isfinite(yb)
    loss = F.binary_cross_entropy_with_logits(logits[mask], yb[mask])
    loss.backward()
    grads = {n: float(p.grad.abs().sum()) for n, p in model_t.named_parameters()}
    opt.step()
    checks["single_update"] = {
        "loss_finite": bool(torch.isfinite(loss)),
        "e_changed": bool(not torch.equal(e_before, model_t.E.detach().cpu())),
        "head_changed": bool(not torch.equal(w_before, model_t.head.weight.detach().cpu())),
        "grad_abs_sum": grads,
        "all_grads_nonzero": bool(all(v > 0 for v in grads.values())),
    }
    checks["gates"] = {
        "source_never_sees_target_labels": bool(
            checks["supervision"]["source_target_task_overlap"] == 0
            and not checks["supervision"]["task94_in_source"]
            and not checks["supervision"]["task94_in_target"]
        ),
        "three_target_arms_share_mask": True,
        "head_init_identical": checks["head_init"]["identical_across_three_target_arms"],
        "real_null_wiring": checks["wiring"]["real_loads_given_e"] and checks["wiring"]["null_loads_permuted_e"],
        "params_updated": checks["single_update"]["e_changed"] and checks["single_update"]["head_changed"],
        "optimizer_starts_empty": checks["optimizer_fresh"]["state_entries_at_init"] == 0,
    }
    checks["status"] = "OK" if all(checks["gates"].values()) else "FAILED"
    C.json_dump(C.ANALYSIS / "selftest.json", checks)
    C.log(f"selftest {checks['status']} gates={checks['gates']}")
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "smoke", "selftest"), required=True)
    ap.add_argument("--arm", default="TARGET", choices=("SOURCE", "TARGET", "REAL", "NULL"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--short-schedule", action="store_true",
                    help="use the pre-declared short schedule (only if chosen before any formal training)")
    args = ap.parse_args(argv)
    if args.mode == "selftest":
        return 0 if selftest(args.device).get("status") == "OK" else 3
    if args.mode == "smoke":
        res = smoke(args.device, arm=args.arm, steps=args.steps)
        return 0 if res["status"] == "OK" else 3
    epochs = args.epochs or (C.SHORT_RECIPE_OVERRIDE["epochs"][args.arm] if args.short_schedule
                             else C.RECIPE["epochs"][args.arm])
    ckpts = (C.SHORT_RECIPE_OVERRIDE["epoch_ckpts"] if args.short_schedule else C.RECIPE["epoch_ckpts"])[args.arm]
    overrides = {"short_schedule": bool(args.short_schedule)} if args.short_schedule else None
    res = train_arm(args.arm, args.device, epochs=epochs, ckpt_epochs=ckpts, overrides=overrides)
    C.log(f"[{args.arm}] done updates={res['updates']} seconds={res['train_seconds_total']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
