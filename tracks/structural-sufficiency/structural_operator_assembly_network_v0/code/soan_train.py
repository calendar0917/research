"""Training / evaluation / checkpointing for the two SOAN-v0 arms.

The recipe is frozen in PROTOCOL.md: full 10k train, 600 epochs, batch 128,
79 steps/epoch, 47,400 AdamW updates, raw-y L1, per-step cosine, seed 0.
"""

from __future__ import annotations

import csv
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import soan_batch as B  # noqa: E402
import soan_common as C  # noqa: E402
import soan_model as M  # noqa: E402

EPOCHS = 600
BATCH_SIZE = 128
STEPS_PER_EPOCH = 79
TOTAL_UPDATES = EPOCHS * STEPS_PER_EPOCH
WARMUP_UPDATES = 500
PEAK_LR = 1e-3
MIN_LR = 1e-5
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 5.0
SEED = 0
PLAN_SEED = 20261202
VALID_BATCH = 256
EVAL_TRAIN_BATCH = 256


# ---------------------------------------------------------------------------
# deterministic graph-size-bucketed batch plan
# ---------------------------------------------------------------------------


def epoch_batches(
    epoch: int,
    n_atoms: np.ndarray,
    *,
    seed: int = PLAN_SEED,
    batch_size: int = BATCH_SIZE,
    steps_per_epoch: int = STEPS_PER_EPOCH,
) -> list[np.ndarray]:
    """79 batches, 78 x 128 + one rotating 16-molecule batch (drop_last=False).

    The 16-molecule batch rotates through the size-sorted list by epoch so no
    molecule is permanently in the small batch.  All other batches are contiguous
    size windows, shuffled within and across the epoch.  Sample count and
    supervision weight are unchanged; both arms use the identical plan.
    """
    n_atoms = np.asarray(n_atoms)
    n = len(n_atoms)
    if n != 10000:
        raise RuntimeError(f"formal plan requires 10000 train rows, got {n}")
    if steps_per_epoch != 79 or batch_size != 128:
        raise RuntimeError("formal plan is frozen at 79 x 128 + 16")
    order = np.argsort(n_atoms, kind="stable")
    small_off = int(epoch % 78) * 128
    small = order[small_off : small_off + 16].copy()
    rest = np.concatenate([order[:small_off], order[small_off + 16 :]])
    if len(rest) != 78 * 128:
        raise RuntimeError(f"rest size {len(rest)}")
    rng = np.random.default_rng(int(seed) * 100003 + int(epoch))
    chunks = []
    for k in range(78):
        chunk = rest[k * 128 : (k + 1) * 128].copy()
        rng.shuffle(chunk)
        chunks.append(chunk)
    perm = rng.permutation(78)
    chunks = [chunks[int(i)] for i in perm]
    chunks.append(small)
    if sum(len(c) for c in chunks) != n:
        raise RuntimeError("plan sample count mismatch")
    return chunks


def plan_hash(batches: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for b in batches:
        arr = np.ascontiguousarray(b, dtype=np.int64)
        h.update(int(len(arr)).to_bytes(4, "little"))
        h.update(arr.tobytes())
    return h.hexdigest()


def plan_document(n_atoms: np.ndarray, *, epochs: int = EPOCHS) -> dict:
    n_atoms = np.asarray(n_atoms)
    hashes = []
    sizes = set()
    maxima = []
    for ep in range(1, epochs + 1):
        batches = epoch_batches(ep, n_atoms)
        hashes.append(plan_hash(batches))
        for b in batches:
            sizes.add(len(b))
            maxima.append(int(n_atoms[b].max()))
    return {
        "epochs": int(epochs),
        "steps_per_epoch": STEPS_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "drop_last": False,
        "plan_seed": PLAN_SEED,
        "n_atoms_sha256": C.sha256_array(n_atoms.astype(np.int64)),
        "epoch_hashes": hashes,
        "batch_sizes": sorted(sizes),
        "mean_batch_max_atoms": float(np.mean(maxima)),
        "max_batch_max_atoms": int(np.max(maxima)),
        "total_samples": int(epochs * int(n_atoms.shape[0])),
        "total_updates": int(epochs * STEPS_PER_EPOCH),
        "note": (
            "graph-size bucketing; one rotating 16-molecule batch per epoch; "
            "identical for both arms and independent of labels/valid"
        ),
    }


# ---------------------------------------------------------------------------
# optimizer / schedule
# ---------------------------------------------------------------------------


def make_optimizer(model: torch.nn.Module) -> torch.optim.AdamW:
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) != sum(1 for _ in model.parameters()):
        raise RuntimeError("some parameters do not require grad")
    return torch.optim.AdamW(
        params,
        lr=PEAK_LR,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
    )


def set_lr(optimizer: torch.optim.Optimizer, step: int) -> float:
    lr = C.cosine_with_warmup_lr(step, TOTAL_UPDATES, WARMUP_UPDATES, PEAK_LR, MIN_LR)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def grad_norm(params: Sequence[torch.nn.Parameter]) -> float:
    total = 0.0
    for p in params:
        if p.grad is None:
            continue
        total += float(p.grad.detach().double().pow(2).sum().item())
    return math.sqrt(total)


# ---------------------------------------------------------------------------
# one training epoch
# ---------------------------------------------------------------------------


def train_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cache: Mapping[str, Any],
    catalog: Mapping[str, Any],
    a_r: torch.Tensor,
    epoch: int,
    device,
    *,
    reuse_types: bool = True,
    max_seconds: float | None = None,
) -> dict:
    model.train()
    n_atoms_np = np.asarray(cache["n_atoms"].detach().cpu(), dtype=np.int64)
    batches = epoch_batches(epoch, n_atoms_np)
    if len(batches) != STEPS_PER_EPOCH:
        raise RuntimeError(f"epoch {epoch}: {len(batches)} steps")
    params = [p for p in model.parameters() if p.requires_grad]
    labels = cache["labels"]
    total_abs = 0.0
    n_mol = 0
    losses = []
    gnorms = []
    reuse = []
    unique_counts = []
    t0 = time.perf_counter()
    for bi, rows in enumerate(batches, start=1):
        step = (epoch - 1) * STEPS_PER_EPOCH + bi
        lr = set_lr(optimizer, step)
        batch = B.make_batch(
            cache,
            catalog,
            rows,
            a_r=a_r,
            reuse_types=reuse_types,
        )
        target = labels[batch["mol"]].to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch)
        loss = F.l1_loss(pred, target)
        if not torch.isfinite(loss.detach()):
            raise RuntimeError(f"non-finite loss at epoch {epoch} step {bi}: {loss}")
        loss.backward()
        gn = grad_norm(params)
        if not math.isfinite(gn):
            raise RuntimeError(f"non-finite grad norm at epoch {epoch} step {bi}: {gn}")
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        optimizer.step()
        total_abs += float((pred.detach() - target).abs().sum().item())
        n_mol += int(target.numel())
        losses.append(float(loss.detach().item()))
        gnorms.append(gn)
        reuse.append(float(1.0 - batch["n_unique_types"] / max(batch["n_instances"], 1)))
        unique_counts.append(int(batch["n_unique_types"]))
        if max_seconds is not None and (time.perf_counter() - t0) > max_seconds:
            raise TimeoutError(
                f"train epoch {epoch} exceeded {max_seconds}s at step {bi}"
            )
    seconds = time.perf_counter() - t0
    return {
        "epoch": int(epoch),
        "lr_last": float(lr),
        "online_train_mae": float(total_abs / max(n_mol, 1)),
        "loss_mean": float(np.mean(losses)),
        "grad_norm_mean": float(np.mean(gnorms)),
        "grad_norm_max": float(np.max(gnorms)),
        "grad_clip_fraction": float(np.mean(np.asarray(gnorms) > GRAD_CLIP)),
        "seconds": float(seconds),
        "steps": len(batches),
        "n_molecules": int(n_mol),
        "type_reuse_fraction_mean": float(np.mean(reuse)),
        "unique_types_mean": float(np.mean(unique_counts)),
        "order_sha256": plan_hash(batches),
    }


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    cache: Mapping[str, Any],
    catalog: Mapping[str, Any],
    a_r: torch.Tensor,
    rows: Sequence[int] | np.ndarray | torch.Tensor,
    device,
    *,
    batch_size: int = VALID_BATCH,
    reuse_types: bool = True,
    return_aux_rows: bool = False,
) -> tuple[np.ndarray, float, dict]:
    model.eval()
    rows_np = np.asarray(rows, dtype=np.int64)
    # size-sorted evaluation is faster; predictions are re-ordered to the input.
    n_atoms_np = np.asarray(cache["n_atoms"].detach().cpu(), dtype=np.int64)
    order = np.argsort(n_atoms_np[rows_np], kind="stable")
    sorted_rows = rows_np[order]
    preds_sorted = np.zeros(len(rows_np), dtype=np.float64)
    t0 = time.perf_counter()
    n_pairs_models = 0
    for start in range(0, len(sorted_rows), int(batch_size)):
        chunk = sorted_rows[start : start + int(batch_size)]
        batch = B.make_batch(
            cache, catalog, chunk, a_r=a_r, reuse_types=reuse_types
        )
        pred = model(batch)
        preds_sorted[start : start + len(chunk)] = (
            pred.detach().float().cpu().numpy().reshape(-1)
        )
        n_pairs_models += int(batch["n_instances"])
    preds = np.empty_like(preds_sorted)
    preds[order] = preds_sorted
    y = np.asarray(cache["labels"].detach().cpu(), dtype=np.float64)[rows_np]
    seconds = time.perf_counter() - t0
    return preds, C.mae(preds, y), {
        "n_molecules": int(len(rows_np)),
        "seconds": float(seconds),
        "molecules_per_second": float(len(rows_np) / max(seconds, 1e-9)),
        "ms_per_molecule": float(1000.0 * seconds / max(len(rows_np), 1)),
        "batch_size": int(batch_size),
        "n_local_instances": int(n_pairs_models),
    }


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def checkpoint_payload(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    variant: str,
    epoch: int,
    global_step: int,
    best: Mapping[str, Any],
    cfg: Mapping[str, Any],
    curve: Sequence[Mapping[str, Any]],
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "variant": variant,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best": dict(best),
        "config_sha256": cfg.get("_config_sha256"),
        "curve": list(curve),
    }


def load_checkpoint(path: Path | str, model, optimizer=None) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    if optimizer is not None and "optimizer" in ck:
        optimizer.load_state_dict(ck["optimizer"])
    return ck


def save_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not curve:
        return
    fields = list(curve[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in curve:
            w.writerow(row)


# ---------------------------------------------------------------------------
# full run
# ---------------------------------------------------------------------------


def run_training(
    *,
    variant: str,
    run_dir: Path,
    cache: Mapping[str, Any],
    valid_cache: Mapping[str, Any],
    catalog: Mapping[str, Any],
    init_state: Mapping[str, Any],
    a_r: torch.Tensor,
    cfg: Mapping[str, Any],
    device,
    epochs: int = EPOCHS,
    resume: bool = False,
    timing: bool = False,
    max_seconds: float | None = None,
    reuse_types: bool = True,
) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if str(valid_cache.get("split")) != "valid":
        raise RuntimeError("validation cache is not the official Valid split")
    C.log(
        f"[train {variant}] device={device} epochs={epochs} "
        f"train={cache['n_molecules']} valid={valid_cache['n_molecules']} run={run_dir}"
    )
    result: dict[str, Any] = {}
    model = M.build_model(
        variant, seed=SEED, device=device, init_state=init_state
    )
    opt = make_optimizer(model)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best: dict[str, Any] = {"valid_mae": float("inf"), "epoch": -1}
    curve: list[dict[str, Any]] = []
    start_epoch = 0
    global_step = 0
    resume_doc = {}
    last_path = run_dir / "last.pt"
    if resume and last_path.exists():
        ck = load_checkpoint(last_path, model, opt)
        start_epoch = int(ck["epoch"])
        global_step = int(ck["global_step"])
        best = dict(ck["best"])
        curve = list(ck.get("curve", []))
        resume_doc = {
            "resumed_from": str(last_path),
            "resume_epoch": start_epoch,
            "resume_global_step": global_step,
        }
        C.log(f"[train {variant}] resumed at epoch {start_epoch} step {global_step}")

    t_start = time.perf_counter()
    for epoch in range(start_epoch + 1, epochs + 1):
        rec = train_epoch(
            model,
            opt,
            cache,
            catalog,
            a_r,
            epoch,
            device,
            reuse_types=reuse_types,
            max_seconds=max_seconds,
        )
        global_step = epoch * STEPS_PER_EPOCH
        if global_step != int(rec["steps"]) * epoch:
            raise RuntimeError("global step drift")
        val_pred, val_mae, val_cost = evaluate(
            model,
            valid_cache,
            catalog,
            a_r,
            np.arange(int(valid_cache["n_molecules"]), dtype=np.int64),
            device,
            batch_size=VALID_BATCH,
            reuse_types=reuse_types,
        )
        rec["valid_mae"] = float(val_mae)
        rec["valid_seconds"] = float(val_cost["seconds"])
        rec["valid_ms_per_molecule"] = float(val_cost["ms_per_molecule"])
        rec["elapsed_seconds"] = float(time.perf_counter() - t_start)
        rec["global_step"] = int(global_step)
        is_best = bool(val_mae < best["valid_mae"])
        rec["is_best"] = is_best
        if is_best:
            best = {
                "valid_mae": float(val_mae),
                "epoch": int(epoch),
                "global_step": int(global_step),
            }
            C.atomic_torch_save(
                checkpoint_payload(
                    model,
                    opt,
                    variant=variant,
                    epoch=epoch,
                    global_step=global_step,
                    best=best,
                    cfg=cfg,
                    curve=curve + [rec],
                ),
                run_dir / "best.pt",
            )
        curve.append(rec)
        save_curve(run_dir / "curve.csv", curve)
        C.log(
            f"[{variant}] ep {epoch:3d}/{epochs} loss={rec['loss_mean']:.5f} "
            f"train_mae={rec['online_train_mae']:.5f} valid={val_mae:.6f} "
            f"best={best['valid_mae']:.6f}@{best['epoch']} "
            f"lr={rec['lr_last']:.3e} gnorm={rec['grad_norm_mean']:.3f} "
            f"t={rec['seconds']:.1f}s"
        )
        if epoch % 10 == 0 or epoch == epochs:
            C.atomic_torch_save(
                checkpoint_payload(
                    model,
                    opt,
                    variant=variant,
                    epoch=epoch,
                    global_step=global_step,
                    best=best,
                    cfg=cfg,
                    curve=curve,
                ),
                last_path,
            )
    total_seconds = time.perf_counter() - t_start
    C.atomic_torch_save(
        checkpoint_payload(
            model,
            opt,
            variant=variant,
            epoch=epochs,
            global_step=global_step,
            best=best,
            cfg=cfg,
            curve=curve,
        ),
        run_dir / "final.pt",
    )
    C.atomic_torch_save(
        checkpoint_payload(
            model,
            opt,
            variant=variant,
            epoch=epochs,
            global_step=global_step,
            best=best,
            cfg=cfg,
            curve=curve,
        ),
        last_path,
    )
    peak_mem = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    result = {
        "variant": variant,
        "epochs": int(epochs),
        "updates": int(epochs * STEPS_PER_EPOCH),
        "global_step": int(global_step),
        "best": best,
        "curve": curve,
        "total_seconds": float(total_seconds),
        "peak_memory_bytes": peak_mem,
        "peak_memory_mib": float(peak_mem / (1 << 20)),
        "reuse_types": bool(reuse_types),
        "validation_split": "valid",
        "n_valid_molecules": int(valid_cache["n_molecules"]),
        "resume": resume_doc,
        "parameter_audit": M.parameter_audit(model),
        "timing_only": bool(timing),
        "train_epoch_seconds_mean": float(np.mean([r["seconds"] for r in curve])),
        "valid_seconds_mean": float(np.mean([r["valid_seconds"] for r in curve])),
        "type_reuse_fraction_mean": float(
            np.mean([r["type_reuse_fraction_mean"] for r in curve])
        ),
    }
    return result
