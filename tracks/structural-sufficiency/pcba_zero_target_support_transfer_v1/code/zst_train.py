"""Stage 2: the two formal training arms and the two zero-training controls.

    python zst_train.py --mode train --device cuda:0 --arm H_REAL
    python zst_train.py --mode train --device cuda:0 --arm H_TARGET
    python zst_train.py --mode variants            # after H_REAL final
    python zst_train.py --mode selftest --device cpu

Only ``cache/supervision_target_h.npz`` is read for target supervision.  Valid
rows never enter a training batch, and the S2 holdout rows are frozen with an
additive-buffer mechanism that makes AdamW weight decay unable to move them.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import zst_common as C
import zst_eval as E
import zst_model as M


class Context:
    def __init__(self):
        self.vocab = C.json_load(C.ANALYSIS / "vocab.json")
        self.dim = int(self.vocab["dim"])
        self.csr = C.PS.StructureCSR.load(C.CACHE / "struct_csr.npz", self.dim)
        with np.load(C.CACHE / "rows.npz", allow_pickle=False) as z:
            self.rows = np.asarray(z["rows"], dtype=np.int64)
            self.split = np.asarray(z["split"], dtype=np.int8)
        with np.load(C.CACHE / "supervision_target_h.npz", allow_pickle=False) as z:
            self.y = np.asarray(z["y"], dtype=np.float32)
            self.tasks = [int(t) for t in np.asarray(z["tasks"], dtype=np.int64)]
            self.holdout_rows = np.asarray(z["holdout_rows"], dtype=np.int64)
            self.h_addresses = np.asarray(z["h_addresses"], dtype=np.int64)
            self.pool_rows = np.asarray(z["pool_rows"], dtype=np.int64)
        self.scaler = C.json_load(C.ANALYSIS / "scaler.json")
        self.mean = np.asarray(self.scaler["mean"], dtype=np.float32)
        self.scale = np.asarray(self.scaler["scale"], dtype=np.float32)
        self.n_train = int((self.split == 0).sum())
        self.valid_rows = self.n_train + np.arange(C.N_VALID, dtype=np.int64)

    def batch(self, rows: np.ndarray):
        offsets, idx, vals, size_raw = self.csr.batch(rows)
        size = (size_raw - self.mean) / self.scale
        return offsets, idx, vals, size


def _configure() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)


def lr_at(step: int, total: int, warmup: int, peak: float, floor: float) -> float:
    if step < warmup:
        return floor + (peak - floor) * (step + 1) / warmup
    if total <= warmup:
        return peak
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def epoch_orders(pool: np.ndarray, epochs: int, seed: int = C.SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.permutation(pool) for _ in range(epochs)]


def order_hash(orders: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for o in orders:
        h.update(np.ascontiguousarray(o.astype(np.int64)).tobytes())
    return h.hexdigest()


def _to_device(t: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(t).to(device, non_blocking=False)


# ---------------------------------------------------------------------------
# initialisation
# ---------------------------------------------------------------------------


def load_prior_e() -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    payload = torch.load(C.PRIOR_PATHS["e_source"], map_location="cpu", weights_only=False)
    e_source = payload["E"].to(torch.float32)
    e_init = payload["E_init"].to(torch.float32)
    if C.sha256_array(e_source.numpy()) != C.EXPECTED["e_source_sha256"]:
        raise SystemExit("E_source hash mismatch")
    if C.sha256_array(e_init.numpy()) != C.EXPECTED["e_init_sha256"]:
        raise SystemExit("E_init hash mismatch")
    return e_source, e_init, {
        "e_source_sha256": C.sha256_array(e_source.numpy()),
        "e_init_sha256": C.sha256_array(e_init.numpy()),
        "e_source_file": C.repo_rel(C.PRIOR_PATHS["e_source"]),
        "e_source_file_sha256": C.sha256_file(C.PRIOR_PATHS["e_source"]),
        "e_source_origin": payload.get("origin"),
        "e_source_arm": payload.get("arm"),
        "e_source_epoch": payload.get("epoch"),
    }


def build_arm(arm: str, ctx: Context) -> tuple[M.FrozenRowModel, dict[str, Any]]:
    if arm not in ("H_REAL", "H_TARGET"):
        raise ValueError(arm)
    e_source, e_init, prior = load_prior_e()
    E0 = e_source if arm == "H_REAL" else e_init
    head_w, head_b = C.PM.make_head_init(len(ctx.tasks))
    prov = {
        "arm": arm,
        **prior,
        "e_init_used_sha256": C.sha256_array(E0.numpy()),
        "head_weight_init_sha256": C.sha256_array(head_w.numpy()),
        "head_bias_init_sha256": C.sha256_array(head_b.numpy()),
        "frozen_rows": ctx.h_addresses.tolist(),
        "frozen_rows_sha256": C.index_hash(ctx.h_addresses.tolist()),
        "supervision_target_h_sha256": C.sha256_file(C.CACHE / "supervision_target_h.npz"),
        "mask_rows_sha256": C.index_hash(ctx.holdout_rows.tolist()),
        "pool_rows": int(ctx.pool_rows.size),
    }
    model = M.FrozenRowModel(ctx.dim, len(ctx.tasks), E0, head_w, head_b, ctx.h_addresses)
    prov["param_shapes"] = model.param_shapes()
    prov["n_params"] = model.n_params()
    prov["n_frozen_rows"] = int(ctx.h_addresses.size)
    prov["n_free_e_rows_effective"] = int(ctx.dim - ctx.h_addresses.size)
    return model, prov


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def _save_checkpoint(arm: str, epoch: int, model: M.FrozenRowModel, prov: Mapping[str, Any],
                     recipe: Mapping[str, Any], ctx: Context, o_hash: str,
                     curve: Sequence[Mapping[str, Any]], updates: int, seconds: float,
                     checks: Mapping[str, Any], save_dir: Path, tag: str) -> dict[str, Any]:
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.pt"
    state = model.state_for_checkpoint()
    E = state["E"]
    rows = torch.as_tensor(ctx.h_addresses, dtype=torch.long)
    E_init_rows = model.E_frozen.detach().cpu()[rows]
    payload = {
        "arm": arm,
        "epoch": int(epoch),
        "dim": int(ctx.dim),
        "n_tasks": int(len(ctx.tasks)),
        "tasks": list(ctx.tasks),
        "E": E,
        "head_weight": state["head_weight"],
        "head_bias": state["head_bias"],
        "frozen_rows": ctx.h_addresses.tolist(),
        "frozen_rows_init": E_init_rows,
        "frozen_rows_sha256": C.sha256_array(E[rows].numpy()),
        "frozen_rows_init_sha256": C.sha256_array(E_init_rows.numpy()),
        "frozen_rows_unchanged": bool(torch.equal(E[rows], E_init_rows)),
        "nonfrozen_rows_sha256": C.sha256_array(E[~torch.isin(torch.arange(ctx.dim), rows)].numpy()),
        "provenance": dict(prov),
        "recipe": dict(recipe),
        "batch_order_sha256": o_hash,
        "updates": int(updates),
        "train_seconds": float(seconds),
        "curve": [dict(c) for c in curve],
        "checks": dict(checks),
        "e_sha256": C.sha256_array(E.numpy()),
        "head_weight_sha256": C.sha256_array(state["head_weight"].numpy()),
        "head_bias_sha256": C.sha256_array(state["head_bias"].numpy()),
        "git": C.git_state(),
        "env": C.env_state(),
        "created_utc": C.utcnow(),
        "boundary": C.boundary(),
    }
    torch.save(payload, path)
    return {"path": path, "sha256": C.sha256_file(path)}


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train_arm(arm: str, device: str, epochs: int | None = None, *,
              save_dir: Path | None = None, quiet: bool = False) -> dict[str, Any]:
    _configure()
    t_start = time.perf_counter()
    ctx = Context()
    recipe = dict(C.TARGET_RECIPE)
    epochs = int(epochs if epochs is not None else recipe["epochs"])
    recipe["epochs"] = epochs
    recipe["checkpoints"] = [e for e in recipe["checkpoints"] if e <= epochs] or [epochs]
    peak, floor = float(recipe["peak_lr"]), float(recipe["min_lr"])
    model, prov = build_arm(arm, ctx)
    model.to(device)
    frozen = torch.as_tensor(ctx.h_addresses, dtype=torch.long, device=device)
    e_init_full = model.effective_E().detach().cpu().clone()
    e_init_rows = e_init_full[frozen.cpu()].clone()
    head_init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("head.")}

    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=float(recipe["weight_decay"]),
                            betas=tuple(recipe["betas"]), eps=float(recipe["eps"]))
    orders = epoch_orders(ctx.pool_rows, epochs)
    steps_per_epoch = math.ceil(ctx.pool_rows.size / recipe["batch_size"])
    total_steps = int(sum(math.ceil(o.size / recipe["batch_size"]) for o in orders))
    o_hash = order_hash(orders)

    checks: dict[str, Any] = {
        "max_abs_frozen_free_row": 0.0,
        "max_abs_frozen_grad": 0.0,
        "h_feature_hits_in_batches": 0,
        "frozen_rows_bitwise_unchanged_every_epoch": True,
        "n_batches": 0,
        "first_step_delta": None,
        "frozen_rows_init_sha256": C.sha256_array(e_init_rows.numpy()),
    }
    curve: list[dict[str, Any]] = []
    step = 0
    updates = 0
    gpu_peak = 0
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    for epoch, order in enumerate(orders, start=1):
        t_epoch = time.perf_counter()
        loss_sum, cell_sum = 0.0, 0
        for lo in range(0, order.size, recipe["batch_size"]):
            rows_b = order[lo: lo + recipe["batch_size"]]
            offsets, idx, vals, size = ctx.batch(rows_b)
            hits = int(np.isin(idx, ctx.h_addresses).sum())
            if hits:
                checks["h_feature_hits_in_batches"] += hits
                raise SystemExit(f"H feature address appeared in a training batch (step {step})")
            logits = model(_to_device(offsets, device), _to_device(idx, device),
                           _to_device(vals, device), _to_device(size, device))
            yb = _to_device(ctx.y[rows_b], device)
            mask = torch.isfinite(yb)
            n_cells = int(mask.sum().item())
            if n_cells == 0:
                raise SystemExit("empty supervision batch in target pool")
            lr = lr_at(step, total_steps, steps_per_epoch, peak, floor)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = F.binary_cross_entropy_with_logits(logits[mask], yb[mask], reduction="sum") / n_cells
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_frozen = float(model.E_free.grad[frozen].abs().max().item()) if model.E_free.grad is not None else float("nan")
            checks["max_abs_frozen_grad"] = max(checks["max_abs_frozen_grad"], grad_frozen)
            if not np.isfinite(grad_frozen) or grad_frozen != 0.0:
                raise SystemExit(f"non-zero frozen-row gradient at step {step}: {grad_frozen}")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["grad_clip"]))
            if not bool(torch.isfinite(grad_norm)):
                raise SystemExit(f"non-finite gradient at step {step}")
            opt.step()
            frozen_free = float(model.E_free[frozen].abs().max().item())
            checks["max_abs_frozen_free_row"] = max(checks["max_abs_frozen_free_row"], frozen_free)
            if frozen_free != 0.0:
                raise SystemExit(f"frozen E_free row moved at step {step}: {frozen_free}")
            loss_sum += float(loss.item()) * n_cells
            cell_sum += n_cells
            updates += 1
            checks["n_batches"] += 1
            if checks["first_step_delta"] is None:
                eff = model.effective_E().detach().cpu()
                checks["first_step_delta"] = {
                    "frozen_rows_max_abs": float((eff[frozen.cpu()] - e_init_rows).abs().max()),
                    "free_rows_max_abs": float((eff[~torch.isin(torch.arange(ctx.dim), frozen.cpu())]
                                                - e_init_full[~torch.isin(torch.arange(ctx.dim), frozen.cpu())]).abs().max()),
                    "head_weight_max_abs": float((model.head.weight.detach().cpu() - head_init["head.weight"]).abs().max()),
                    "head_bias_max_abs": float((model.head.bias.detach().cpu() - head_init["head.bias"]).abs().max()),
                }
            step += 1
        eff = model.effective_E().detach().cpu()
        same = bool(torch.equal(eff[frozen.cpu()], e_init_rows))
        checks["frozen_rows_bitwise_unchanged_every_epoch"] = (
            checks["frozen_rows_bitwise_unchanged_every_epoch"] and same)
        if not same:
            raise SystemExit(f"frozen rows changed by epoch {epoch}")
        if torch.cuda.is_available() and str(device).startswith("cuda"):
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
        if epoch in set(int(e) for e in recipe["checkpoints"]):
            _save_checkpoint(arm, epoch, model, prov, recipe, ctx, o_hash, curve, updates,
                             time.perf_counter() - t_start, checks, save_dir or (C.RUNS / arm),
                             f"ckpt_epoch{epoch:02d}")
    total_seconds = time.perf_counter() - t_start

    out_dir = Path(save_dir) if save_dir is not None else C.RUNS / arm
    payload = _save_checkpoint(arm, epochs, model, prov, recipe, ctx, o_hash, curve, updates,
                               total_seconds, checks, out_dir, "final")
    eff = model.effective_E().detach().cpu()
    nonfrozen = ~torch.isin(torch.arange(ctx.dim), frozen.cpu())
    result = {
        "arm": arm,
        "device": device,
        "epochs": int(epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "updates": int(updates),
        "pool_rows": int(ctx.pool_rows.size),
        "n_supervision_cells": int(np.isfinite(ctx.y).sum()),
        "n_tasks": int(len(ctx.tasks)),
        "tasks": list(ctx.tasks),
        "dim": int(ctx.dim),
        "n_params": int(model.n_params()),
        "param_shapes": model.param_shapes(),
        "provenance": prov,
        "recipe": recipe,
        "batch_order_sha256": o_hash,
        "e_init_sha256": C.sha256_array(e_init_full.numpy()),
        "e_final_sha256": C.sha256_array(eff.numpy()),
        "e_change": {
            "free_delta_frobenius": float((eff[nonfrozen] - e_init_full[nonfrozen]).norm().item()),
            "free_delta_mean_abs": float((eff[nonfrozen] - e_init_full[nonfrozen]).abs().mean().item()),
            "init_frobenius": float(e_init_full.norm().item()),
            "relative_free": float((eff[nonfrozen] - e_init_full[nonfrozen]).norm().item()
                                   / max(1e-12, e_init_full[nonfrozen].norm().item())),
        },
        "checks": checks,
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
    C.json_dump(out_dir / "run.json", result)
    return result


# ---------------------------------------------------------------------------
# variants (no training)
# ---------------------------------------------------------------------------


def build_variants() -> dict[str, Any]:
    real_path = C.RUNS / "H_REAL" / "final.pt"
    real = torch.load(real_path, map_location="cpu", weights_only=False)
    e_source_payload = torch.load(C.PRIOR_PATHS["e_source"], map_location="cpu", weights_only=False)
    e_source = e_source_payload["E"].to(torch.float32)
    pi = np.load(C.PRIOR_PATHS["permutation"]).astype(np.int64)
    rows = np.asarray(real["frozen_rows"], dtype=np.int64)
    E_real = real["E"].to(torch.float32)
    if C.sha256_array(E_real.numpy()) != real["e_sha256"]:
        raise SystemExit("H_REAL effective E hash mismatch")
    if C.sha256_array(e_source.numpy()) != C.EXPECTED["e_source_sha256"]:
        raise SystemExit("E_source hash mismatch")
    H = np.zeros(E_real.shape[0], dtype=bool)
    H[rows] = True
    if not np.array_equal(E_real.numpy()[H], e_source.numpy()[H]):
        raise SystemExit("H_REAL frozen H rows are not E_source[H]")
    pi_H = pi[H]
    checks = {
        "pi_maps_H_to_H": bool(set(pi_H.tolist()) == set(np.flatnonzero(H).tolist())),
        "pi_bijective_on_H": bool(np.unique(pi_H).size == rows.size),
        "pi_no_fixed_point_on_H": bool(not np.any(pi_H == np.asarray(rows, dtype=np.int64))),
    }
    if not all(checks.values()):
        raise SystemExit("permutation does not restrict to a fixed-point-free bijection on H")

    def rows_multiset(t):
        return sorted(hashlib.sha256(np.ascontiguousarray(x.numpy()).tobytes()).hexdigest() for x in t)

    E_null = E_real.clone()
    E_null[H] = e_source[torch.as_tensor(pi_H, dtype=torch.long)]
    E_zero = E_real.clone()
    E_zero[H] = 0.0

    variants: dict[str, Any] = {}
    for name, Ev in (("H_NULL", E_null), ("H_ZERO", E_zero)):
        out_dir = C.RUNS / name
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "arm": name,
            "epoch": int(real["epoch"]),
            "dim": int(real["dim"]),
            "n_tasks": int(real["n_tasks"]),
            "tasks": list(real["tasks"]),
            "E": Ev,
            "head_weight": real["head_weight"],
            "head_bias": real["head_bias"],
            "frozen_rows": rows.tolist(),
            "frozen_rows_init": Ev[H],
            "provenance": {
                "derived_from": C.repo_rel(real_path),
                "derived_from_sha256": C.sha256_file(real_path),
                "base_arm": "H_REAL",
                "base_e_sha256": real["e_sha256"],
                "e_source_sha256": C.sha256_array(e_source.numpy()),
                "permutation_sha256": C.sha256_array(pi),
                "replacement": "E_source[pi] on H rows" if name == "H_NULL" else "exact zeros on H rows",
                "no_training": True,
            },
            "checks": checks,
            "e_sha256": C.sha256_array(Ev.numpy()),
            "head_weight_sha256": real["head_weight_sha256"],
            "head_bias_sha256": real["head_bias_sha256"],
            "git": C.git_state(),
            "env": C.env_state(),
            "created_utc": C.utcnow(),
            "boundary": C.boundary(),
        }
        path = out_dir / "final.pt"
        torch.save(payload, path)
        variants[name] = {
            "path": C.repo_rel(path),
            "sha256": C.sha256_file(path),
            "e_sha256": payload["e_sha256"],
            "nonfree_tensors_identical_to_real": bool(
                torch.equal(Ev[~torch.as_tensor(H)], E_real[~torch.as_tensor(H)])
                and torch.equal(payload["head_weight"], real["head_weight"])
                and torch.equal(payload["head_bias"], real["head_bias"])),
            "h_rows_multiset_sha256": hashlib.sha256("".join(rows_multiset(Ev[H])).encode()).hexdigest(),
        }
    variants["H_REAL"] = {
        "path": C.repo_rel(real_path),
        "sha256": C.sha256_file(real_path),
        "e_sha256": real["e_sha256"],
        "h_rows_multiset_sha256": hashlib.sha256("".join(rows_multiset(E_real[H])).encode()).hexdigest(),
    }
    audit = {
        "schema": "pcba-zst-variant-audit-v1",
        "created_utc": C.utcnow(),
        "base": C.repo_rel(real_path),
        "frozen_rows": rows.tolist(),
        "checks": {
            **checks,
            "non_h_tensors_bitwise_identical": bool(all(
                v["nonfree_tensors_identical_to_real"] for k, v in variants.items() if k != "H_REAL")),
            "h_row_multiset_real_equals_null": bool(
                variants["H_REAL"]["h_rows_multiset_sha256"] == variants["H_NULL"]["h_rows_multiset_sha256"]),
            "h_row_multiset_real_differs_from_zero": bool(
                variants["H_REAL"]["h_rows_multiset_sha256"] != variants["H_ZERO"]["h_rows_multiset_sha256"]),
            "h_real_rows_equal_e_source_h": bool(np.array_equal(E_real.numpy()[H], e_source.numpy()[H])),
        },
        "variants": variants,
        "prediction_note": "no prediction is combined across variants",
    }
    C.json_dump(C.RUNS / "variants.json", audit)
    return audit


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------


def selftest(device: str = "cpu") -> dict[str, Any]:
    _configure()
    ctx = Context()
    e_source, e_init, prior = load_prior_e()
    head_w, head_b = C.PM.make_head_init(len(ctx.tasks))
    rows = ctx.h_addresses
    model = M.FrozenRowModel(ctx.dim, len(ctx.tasks), e_source, head_w, head_b, rows).to(device)
    frozen = torch.as_tensor(rows, dtype=torch.long, device=device)
    nonfrozen = ~torch.isin(torch.arange(ctx.dim, device=device), frozen)
    init_rows = model.E_frozen.detach().clone()[frozen].clone()

    # a batch with no H features: mix real train rows and check frozen invariance
    orders = epoch_orders(ctx.pool_rows, 3)
    use = orders[0][:2048]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    before = model.effective_E().detach().cpu().clone()
    steps = 0
    for lo in range(0, use.size, 1024):
        b = use[lo: lo + 1024]
        offsets, idx, vals, size = ctx.batch(b)
        if np.isin(idx, rows).any():
            raise SystemExit("selftest batch contains H")
        logits = model(_to_device(offsets, device), _to_device(idx, device),
                       _to_device(vals, device), _to_device(size, device))
        yb = _to_device(ctx.y[b], device)
        mask = torch.isfinite(yb)
        loss = F.binary_cross_entropy_with_logits(logits[mask], yb[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g = float(model.E_free.grad[frozen].abs().max().item())
        if g != 0.0:
            raise SystemExit("frozen gradient not zero")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if float(model.E_free[frozen].abs().max().item()) != 0.0:
            raise SystemExit("frozen row moved")
        steps += 1
    after = model.effective_E().detach().cpu()
    grad_ok = True

    # variant derivation equivalence on no-H rows and H multiset
    E_real = after
    pi = np.load(C.PRIOR_PATHS["permutation"]).astype(np.int64)
    H = np.zeros(ctx.dim, dtype=bool)
    H[rows] = True
    pi_H = pi[H]
    E_null = E_real.clone()
    E_null[H] = e_source[torch.as_tensor(pi_H, dtype=torch.long)]
    E_zero = E_real.clone()
    E_zero[H] = 0.0

    def predict_rows(model_, rr):
        return E.predict(model_, ctx.csr, rr, ctx.scaler, device, 4096)

    no_h_valid = ctx.valid_rows[~np.load(C.ANALYSIS / "holdout_mask.npz")["valid_M"]][:2048]
    m_real = M.FrozenRowModel(ctx.dim, len(ctx.tasks), E_real, head_w, head_b, rows).to(device)
    m_null = M.FrozenRowModel(ctx.dim, len(ctx.tasks), E_null, head_w, head_b, rows).to(device)
    m_zero = M.FrozenRowModel(ctx.dim, len(ctx.tasks), E_zero, head_w, head_b, rows).to(device)
    p_real = predict_rows(m_real, no_h_valid)
    p_null = predict_rows(m_null, no_h_valid)
    p_zero = predict_rows(m_zero, no_h_valid)
    out = {
        "schema": "pcba-zst-selftest-v1",
        "created_utc": C.utcnow(),
        "steps": steps,
        "gates": {
            "frozen_grad_zero": bool(grad_ok),
            "frozen_rows_unchanged": bool(torch.equal(after[frozen.cpu()], init_rows.cpu())),
            "free_rows_updated": bool(not torch.equal(after[nonfrozen.cpu()], before[nonfrozen.cpu()])),
            "no_h_rows_bitwise_identical": bool(np.array_equal(p_real, p_null) and np.array_equal(p_real, p_zero)),
            "pi_bijective_on_H": bool(np.unique(pi_H).size == rows.size),
            "pi_maps_H_to_H": bool(set(pi_H.tolist()) == set(np.flatnonzero(H).tolist())),
            "pi_no_fixed_point_on_H": bool(not np.any(pi_H == np.asarray(rows, dtype=np.int64))),
        },
        "prior": prior,
        "env": C.env_state(),
        "boundary": C.boundary(),
    }
    out["status"] = "OK" if all(out["gates"].values()) else "FAILED"
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "variants", "selftest"], required=True)
    ap.add_argument("--arm", choices=["H_REAL", "H_TARGET"], default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args(argv)
    if args.mode == "train":
        if args.arm is None:
            raise SystemExit("--arm required for train")
        res = train_arm(args.arm, args.device, args.epochs)
        C.log(f"[{args.arm}] done updates={res['updates']} seconds={res['train_seconds_total']:.1f} "
              f"checks={res['checks']['frozen_rows_bitwise_unchanged_every_epoch']}")
        return 0
    if args.mode == "variants":
        audit = build_variants()
        C.json_dump(C.ANALYSIS / "variant_audit.json", audit)
        C.log(f"variants checks={audit['checks']}")
        return 0
    out = selftest(args.device)
    C.json_dump(C.ANALYSIS / "selftest.json", out)
    C.log(f"selftest status={out['status']} gates={out['gates']}")
    return 0 if out["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
