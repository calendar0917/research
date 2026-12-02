"""Formal training loops for the ZINC arms (BASE / ERM / INFER).

Every arm shares:

* the same historical seed-0 initialisation of ``theta`` (native LCRC-A state);
* the full 600-epoch cosine LR schedule (short horizons are true prefixes);
* the same per-epoch data order ``randperm(10000, seed+101)``;
* the same 10-epoch deployment-evaluation grid (full-Train state + full Valid);
* strict-minimum grid Valid MAE checkpoint selection, ties to the earlier epoch.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import skf_common as S
import skf_data as D
import skf_models as M
import skf_solver as SOL

NP = np


# ---------------------------------------------------------------------------
# arm table
# ---------------------------------------------------------------------------

ARMS: dict[str, dict[str, Any]] = {
    "BASE": {"kind": "base", "grouping": None, "coupling": False},
    "E-G": {"kind": "erm", "grouping": "GLOBAL", "coupling": False},
    "E-R": {"kind": "erm", "grouping": "REAL", "coupling": False},
    "E-N": {"kind": "erm", "grouping": "NULL", "coupling": False},
    "I-G": {"kind": "infer", "grouping": "GLOBAL", "coupling": False},
    "I-R": {"kind": "infer", "grouping": "REAL", "coupling": False},
    "I-N": {"kind": "infer", "grouping": "NULL", "coupling": False},
    "I-RC": {"kind": "infer", "grouping": "REAL", "coupling": True},
    "I-NC": {"kind": "infer", "grouping": "NULL", "coupling": True},
}

PHASE_A = ["BASE", "E-G", "E-R", "E-N", "I-G", "I-R", "I-N"]
PHASE_B = ["I-RC", "I-NC"]


def arm_groups(arm: str) -> int:
    spec = ARMS[arm]
    return 1 if spec["grouping"] in (None, "GLOBAL") else S.N_STRUCTURE_GROUPS


# ---------------------------------------------------------------------------
# registry access
# ---------------------------------------------------------------------------

_REG: dict[str, np.ndarray] | None = None


def registry() -> dict[str, np.ndarray]:
    global _REG
    if _REG is None:
        path = S.DATA / "structure_registry.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run skf_prepare.py first")
        with np.load(path) as handle:
            _REG = {k: handle[k] for k in handle.files}
    return _REG


def group_arrays(arm: str) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    spec = ARMS[arm]
    grouping = spec["grouping"]
    reg = registry()
    if grouping is None:
        return None, None, "none"
    if grouping == "GLOBAL":
        n_train = int(np.asarray(reg["train_group_real"]).size)
        n_valid = int(np.asarray(reg["valid_group_real"]).size)
        return (np.zeros(n_train, dtype=np.int8), np.zeros(n_valid, dtype=np.int8),
                "GLOBAL(single group, all atoms)")
    key = grouping.lower()
    return reg[f"train_group_{key}"], reg[f"valid_group_{key}"], grouping


# ---------------------------------------------------------------------------
# support plan (identical for every INFER arm)
# ---------------------------------------------------------------------------

def support_plan(epoch: int, order: np.ndarray, *, n_rows: int = 10000,
                 batch_size: int = S.ZINC_BATCH, support_size: int = S.SUPPORT_SIZE,
                 seed: int = S.SEED) -> np.ndarray:
    """Support row ids for every query batch of ``epoch``.

    Drawn uniformly without replacement from the Train rows that are not in the
    query batch, from an independent RNG stream ``seed + 20261203 + epoch``.
    """
    rng = np.random.default_rng(int(seed) + S.SUPPORT_RNG_OFFSET + int(epoch))
    n_batches = int(math.ceil(n_rows / batch_size))
    plan = np.empty((n_batches, int(support_size)), dtype=np.int64)
    for b in range(n_batches):
        query = order[b * batch_size:(b + 1) * batch_size]
        blocked = np.zeros(int(n_rows), dtype=bool)
        blocked[query] = True
        taken = blocked.copy()
        picked = np.empty(int(support_size), dtype=np.int64)
        n = 0
        while n < int(support_size):
            draw = rng.integers(0, int(n_rows), size=max(64, (int(support_size) - n) * 2))
            for d in draw.tolist():
                if taken[d]:
                    continue
                taken[d] = True
                picked[n] = d
                n += 1
                if n == int(support_size):
                    break
        plan[b] = picked
    return plan


def plan_hash(plan: np.ndarray) -> str:
    return S.array_hash(plan)


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------

def predict_batches(model, cache, rows, group, w, device, batch_size: int = S.ZINC_VALID_BATCH,
                    native: bool = False) -> np.ndarray:
    model.eval()
    rows = np.asarray(rows, dtype=np.int64)
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), int(batch_size)):
            chunk = rows[start:start + int(batch_size)]
            batch = D.to_device(D.collate(cache, chunk, group), device)
            if native:
                pred = model(batch)
            else:
                pred, _aux = model.forward_full(batch, w)
            out.append(pred.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def mae(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64))))


def _train_chunks(cache, group, rows, device, chunk_rows: int):
    rows = np.asarray(rows, dtype=np.int64)
    out = []
    for start in range(0, len(rows), int(chunk_rows)):
        piece = rows[start:start + int(chunk_rows)]
        batch = D.to_device(D.collate(cache, piece, group), device)
        y = torch.as_tensor(np.asarray(cache["labels"], dtype=np.float32)[piece],
                            dtype=torch.float32, device=device)
        out.append((batch, y))
    return out


def deploy_eval(model, arm: str, *, cache_train, cache_valid, group_train, group_valid,
                s_y: float, device, chunk_rows: int = 1024,
                extra_alphas: Sequence[float] | None = None,
                return_state: bool = False) -> dict[str, Any]:
    """Freeze theta, build the deployed function state, score Train and Valid."""
    t0 = time.perf_counter()
    spec = ARMS[arm]
    n_train = int(cache_train["n_molecules"])
    out: dict[str, Any] = {"arm": arm}
    if spec["kind"] == "infer":
        # cache the graph-independent encoding once, then run the four steps
        enc = []
        with torch.no_grad():
            for start in range(0, n_train, int(chunk_rows)):
                rows = np.arange(start, min(start + int(chunk_rows), n_train), dtype=np.int64)
                batch = D.to_device(D.collate(cache_train, rows, group_train), device)
                y = torch.as_tensor(np.asarray(cache_train["labels"], dtype=np.float32)[rows],
                                    dtype=torch.float32, device=device)
                enc.append((model.encode_x(batch), batch, y))
        alphas = list(extra_alphas) if extra_alphas is not None else list(S.INNER_ALPHAS)
        u, solve_info = SOL.solve_full_train(model, enc, s_y, alphas=alphas,
                                            n_total=n_train, device=device)
        w = SOL.deploy_w(model, u)
        out["u_full"] = u.detach().cpu().numpy()
        out["w_full"] = w.detach().cpu().numpy()
        out["solve"] = solve_info
        with torch.no_grad():
            err, n_seen = 0.0, 0
            preds = []
            for x, batch, y in enc:
                pred, _aux = model.forward_cached(x, batch, w)
                err += float((pred - y).abs().sum())
                n_seen += int(y.numel())
                preds.append(pred.detach().float().cpu().numpy())
            out["train_mae"] = float(err / max(n_seen, 1))
        del enc
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    else:
        w = model.w.detach() if spec["kind"] == "erm" else None
        out["train_mae"] = float(_train_mae_erm(model, cache_train, group_train, w, device,
                                                arm == "BASE"))
        if w is not None:
            out["w_final"] = w.cpu().numpy()
    rows_valid = np.arange(int(cache_valid["n_molecules"]), dtype=np.int64)
    pred = predict_batches(model, cache_valid, rows_valid, group_valid, w, device,
                           native=(spec["kind"] == "base"))
    out["valid_mae"] = mae(pred, np.asarray(cache_valid["labels"], dtype=np.float64))
    out["valid_pred"] = pred
    out["seconds"] = float(time.perf_counter() - t0)
    return out


def _train_mae_erm(model, cache, group, w, device, native: bool) -> float:
    rows = np.arange(int(cache["n_molecules"]), dtype=np.int64)
    pred = predict_batches(model, cache, rows, group, w, device,
                           batch_size=S.ZINC_VALID_BATCH, native=native)
    return mae(pred, np.asarray(cache["labels"], dtype=np.float64))


# ---------------------------------------------------------------------------
# the arm runner
# ---------------------------------------------------------------------------

def run_arm(arm: str, *, epochs: int, device: str, out_dir: Path | None = None,
            resume: bool = True, max_wall_seconds: float | None = None,
            tag: str | None = None) -> dict[str, Any]:
    S.LC.require_cuda(device)
    spec = ARMS[arm]
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    out = Path(out_dir) if out_dir is not None else (S.RUNS / (tag or f"{arm.lower()}_s{S.SEED}"))
    S.ensure_dir(out)
    done_path = out / "train.json"
    resumable_path = out / "resumable.pt"

    norm = D.load_norm()
    cache_train = D.load_split("train")
    cache_valid = D.load_split("valid")
    group_train, group_valid, grouping_desc = group_arrays(arm)

    y_train = np.asarray(cache_train["labels"], dtype=np.float64)
    s_y = float(max(np.std(y_train), 1e-6))
    n_train = int(cache_train["n_molecules"])
    lam_state = 0.01 * 256.0 / float(n_train)

    native = M.native_base(norm, S.SEED)
    base_model, base_info = native
    init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    if spec["kind"] == "base":
        model = base_model.to(device)
        model_info = base_info
    else:
        model, model_info = M.build(
            norm, n_groups=arm_groups(arm), persistent_w=(spec["kind"] == "erm"),
            coupling=bool(spec["coupling"]), init_state=init_state, seed=S.SEED)
        model.to(device)
    if spec["kind"] == "infer" and getattr(model, "w", None) is not None:
        raise RuntimeError("INFER arm must not register a persistent w")
    param_info = (model.param_breakdown() if hasattr(model, "param_breakdown")
                  else {"parameters_theta": int(sum(p.numel() for p in model.parameters())),
                        "parameters_state": 0, "parameters_coupling": 0,
                        "parameters_total": int(sum(p.numel() for p in model.parameters()))})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=S.ZINC_LR, betas=(0.9, 0.999),
                                  eps=1e-8, weight_decay=S.ZINC_WD)
    audit = {
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "optimizer_parameters": int(sum(p.numel() for g in optimizer.param_groups for p in g["params"])),
    }
    audit["parameters_in_optimizer"] = audit["parameters"] == audit["optimizer_parameters"]
    if not audit["parameters_in_optimizer"]:
        raise RuntimeError(f"optimizer does not cover all trainable parameters: {audit}")

    rows_train = np.arange(n_train, dtype=np.int64)
    gen = torch.Generator().manual_seed(int(S.SEED) + 101)
    curve: list[dict[str, Any]] = []
    best = {"valid_mae": float("inf"), "epoch": -1, "train_mae": None}
    epoch_start = 1
    global_step = 0
    elapsed_prior = 0.0
    if resume and resumable_path.exists():
        ckpt = torch.load(resumable_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        gen.set_state(ckpt["gen_state"])
        epoch_start = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        curve = ckpt["curve"]
        best = ckpt["best"]
        elapsed_prior = float(ckpt.get("elapsed_seconds", 0.0))
        S.log(f"[{arm}] resumed at epoch {epoch_start} ({len(curve)} grid points)")

    started = time.perf_counter()
    model.train()
    ckpt_hashes: dict[str, str] = {}
    first_episode_hash = None
    last_info: dict[str, Any] = {}
    for epoch in range(epoch_start, int(epochs) + 1):
        order = torch.randperm(n_train, generator=gen).numpy()
        plan = None
        if spec["kind"] == "infer":
            plan = support_plan(epoch, order)
            h = plan_hash(plan)
            if first_episode_hash is None:
                first_episode_hash = h
            ckpt_hashes[str(epoch)] = h
        for b, start in enumerate(range(0, n_train, S.ZINC_BATCH)):
            rows = rows_train[order[start:start + S.ZINC_BATCH]]
            global_step += 1
            lr = S.lr_at(global_step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            batch = D.to_device(D.collate(cache_train, rows, group_train), device)
            y_q = torch.as_tensor(y_train[rows].astype(np.float32), dtype=torch.float32, device=device)
            if spec["kind"] == "infer":
                sup_rows = plan[b]
                batch_sup = D.to_device(D.collate(cache_train, sup_rows, group_train), device)
                y_sup = torch.as_tensor(y_train[sup_rows].astype(np.float32),
                                        dtype=torch.float32, device=device)
                x_sup = model.encode_x(batch_sup)
                u, info = SOL.episode_solve(model, x_sup, batch_sup, y_sup, s_y)
                w = model.effective_w(u)
                pred, _aux = model.forward_full(batch, w)
                loss = F.l1_loss(pred.view(-1), y_q.view(-1))
                last_info = info
            else:
                if spec["kind"] == "base":
                    pred = model(batch)
                    loss = F.l1_loss(pred.view(-1), y_q.view(-1))
                else:
                    pred, _aux = model.forward_full(batch, model.w)
                    loss = F.l1_loss(pred.view(-1), y_q.view(-1))
                    loss = loss + s_y * lam_state * (model.w * model.w).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, S.ZINC_CLIP)
            optimizer.step()
            if spec["kind"] == "infer":
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{arm}: non-finite outer loss at step {global_step}")

        if epoch % S.EVAL_EVERY == 0 or epoch == int(epochs):
            dep = deploy_eval(model, arm, cache_train=cache_train, cache_valid=cache_valid,
                              group_train=group_train, group_valid=group_valid,
                              s_y=s_y, device=device)
            entry = {
                "epoch": epoch,
                "valid_mae": float(dep["valid_mae"]),
                "train_mae": float(dep["train_mae"]),
                "deploy_seconds": float(dep["seconds"]),
                "global_step": global_step,
                "lr": float(lr),
            }
            if "w_full" in dep:
                wf = np.asarray(dep["w_full"])
                entry["rms_u"] = float(np.sqrt(np.mean(dep["u_full"] ** 2)))
                entry["rms_w"] = float(np.sqrt(np.mean(wf ** 2)))
                entry["gain_min"] = float(np.min(1 + 0.5 * np.tanh(wf)))
                entry["gain_max"] = float(np.max(1 + 0.5 * np.tanh(wf)))
                entry["solve_betas"] = dep["solve"]["betas"]
                entry["solve_objective"] = dep["solve"]["objective"]
            elif "w_final" in dep:
                wf = np.asarray(dep["w_final"])
                entry["rms_w"] = float(np.sqrt(np.mean(wf ** 2)))
            curve.append(entry)
            if entry["valid_mae"] < best["valid_mae"] - 1e-12:
                best = {"valid_mae": entry["valid_mae"], "epoch": epoch,
                        "train_mae": entry["train_mae"]}
                S.atomic_save({"model": {k: v.detach().cpu() for k, v in
                                         model.state_dict().items()},
                               "epoch": epoch, "valid_mae": entry["valid_mae"],
                               "arm": arm}, out / "best.pt")
            S.atomic_save({
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "gen_state": gen.get_state(),
                "epoch": epoch,
                "global_step": global_step,
                "curve": curve,
                "best": best,
                "elapsed_seconds": elapsed_prior + (time.perf_counter() - started),
                "arm": arm,
            }, resumable_path)
            S.log(f"[{arm}] epoch {epoch:4d} valid {entry['valid_mae']:.6f} "
                  f"train {entry['train_mae']:.6f} best {best['valid_mae']:.6f}@{best['epoch']}"
                  f" ({dep['seconds']:.1f}s)")
            if max_wall_seconds is not None and (time.perf_counter() - started) > max_wall_seconds:
                S.log(f"[{arm}] wall-clock guard hit at epoch {epoch}; stopping as BUDGET_TRUNCATED")
                break

    wall = elapsed_prior + (time.perf_counter() - started)
    grid = [c for c in curve]
    vals = [c["valid_mae"] for c in grid]
    tail = vals[-3:] if len(vals) >= 3 else vals
    final_entry = grid[-1] if grid else None
    result = {
        "arm": arm,
        "seed": S.SEED,
        "kind": spec["kind"],
        "grouping": grouping_desc,
        "coupling": bool(spec["coupling"]),
        "epochs_requested": int(epochs),
        "epochs_completed": int(final_entry["epoch"]) if final_entry else 0,
        "global_step": int(global_step),
        "parameters_theta": int(param_info.get("parameters_theta",
                                                param_info.get("parameters", audit["parameters"]))),
        "parameters_state": int(param_info.get("parameters_state", 0)),
        "parameters_coupling": int(param_info.get("parameters_coupling", 0)),
        "deployment_parameter_count": int(
            param_info.get("parameters_theta", param_info.get("parameters", audit["parameters"]))
            + param_info.get("parameters_coupling", 0)
            + (param_info.get("parameters_state", 0) if spec["kind"] != "infer" else 0)),
        "init_state_sha256": S.sha256_bytes(
            b"".join(v.detach().cpu().numpy().tobytes() for k, v in sorted(init_state.items()))),
        "optimizer_audit": audit,
        "best_epoch": int(best["epoch"]),
        "best_valid": float(best["valid_mae"]),
        "endpoint_valid": float(final_entry["valid_mae"]) if final_entry else None,
        "mean_last3_grid_valid": float(np.mean(tail)) if tail else None,
        "train_metric_at_best": None if best.get("train_mae") is None else float(best["train_mae"]),
        "train_metric_at_final": float(final_entry["train_mae"]) if final_entry else None,
        "wall_seconds": float(wall),
        "curve": curve,
        "s_y": s_y,
        "lambda_state": lam_state,
        "first_episode_plan_hash": first_episode_hash,
        "plan_hashes_tail": {k: v for k, v in list(ckpt_hashes.items())[-3:]},
        "environment": S.env_summary(),
        "test_accessed": False,
        "official_test_loaded": False,
    }
    S.write_json(done_path, result)
    if final_entry is not None:
        S.atomic_save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                       "epoch": final_entry["epoch"], "arm": arm,
                       "valid_mae": final_entry["valid_mae"]}, out / "final.pt")
    return result


__all__ = ["ARMS", "PHASE_A", "PHASE_B", "arm_groups", "registry", "group_arrays",
           "support_plan", "plan_hash", "predict_batches", "mae", "deploy_eval",
           "run_arm"]
