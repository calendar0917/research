"""SCS v0 training: LCRC-A with either the ordinary L1 rule (BASE) or SCS.

Everything except the backward direction is the frozen LCRC-A Recipe B (600
epochs, batch 128 with ``drop_last=False``, 47,400 AdamW updates, peak LR 1e-3,
min LR 1e-5, 500-update warm-up then per-step cosine, weight decay 1e-5,
gradient clip 5, dropout 0, full official Valid every epoch with strictly
smallest-MAE checkpoint selection).  The frozen ``lc_train`` module supplies the
recipe dict, the collate/device plumbing and the evaluation function; the model
is built by the frozen ``lc_models.build_model`` with arm ``A`` for both arms,
so the two arms start from a bit-identical state dict.

Only the backward call differs:

    BASE:   loss = F.l1_loss(pred, y);  loss.backward()
    SCS:    v = scs_direction(pred, y, K[rows, rows]);
            torch.autograd.backward(pred.reshape(-1), v / b)

``K`` is the Train-only structural Gram materialised by ``sc_checks.py``
(``cache/gram_train_f32.npy``), gathered by the real batch row ids.  Official
test is never constructed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import sc_common as S
import sc_rule as R

import lc_train as LT  # frozen LCRC-A training plumbing
import lc_models as M   # frozen LCRC-A model

#: Frozen recipe, taken from the frozen module (asserted, not re-typed).
RECIPE = dict(S.RECIPE)
if dict(LT.RECIPE) != RECIPE:  # pragma: no cover - guards a real regression
    raise RuntimeError(f"recipe drift: frozen {LT.RECIPE} vs round {RECIPE}")

evaluate = LT.evaluate
_to_device = LT._to_device


def run_dir(arm: str) -> Path:
    return S.RUNS / f"sc_{arm.lower()}_s{S.SEED}"


def gram_cache_path() -> Path:
    return S.EXP_DIR / "cache" / "gram_train_f32.npy"


def load_gpu_gram(device) -> tuple[torch.Tensor, dict]:
    """Load the prepared FP32 Gram onto the GPU and record its identity."""
    path = gram_cache_path()
    meta_path = path.with_suffix(".json")
    if not path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"missing prepared Gram {path}; run sc_checks.py gram first")
    meta = S.read_json(meta_path)
    K = np.load(path)
    if K.shape != (10000, 10000) or K.dtype != np.float32:
        raise RuntimeError(f"unexpected Gram shape/dtype {K.shape}/{K.dtype}")
    sha = S.sha256_file(path)
    if sha != meta["gram_sha256"]:
        raise RuntimeError("Gram file sha256 does not match its manifest")
    K_t = torch.from_numpy(np.ascontiguousarray(K)).to(device)
    info = {
        "gram_path": S.track_rel(path),
        "gram_sha256": sha,
        "gram_shape": list(K.shape),
        "gram_dtype": "float32",
        "x_artifact_sha256": meta["x_artifact_sha256"],
        "built_by_commit": meta.get("built_by_commit"),
        **{k: meta[k] for k in ("diag_max_abs_error", "symmetry_max_abs_error",
                               "reference_rows_max_abs_error") if k in meta},
    }
    return K_t, info


def _checkpoint(path: Path, model, *, arm, epoch, valid_mae, extra=None) -> str:
    payload = {
        "state_dict": S.LC.C.cpu_state(model),
        "arm": arm,
        "model_arm": S.MODEL_ARM,
        "seed": int(S.SEED),
        "epoch": int(epoch),
        "valid_mae": float(valid_mae),
        "config": model.cfg,
    }
    if extra:
        payload.update(extra)
    S.LC.C.atomic_torch_save(payload, path)
    return S.sha256_file(path)


def _window_diagnostics(curve: Sequence[Mapping[str, Any]]) -> dict:
    vals = [float(c["valid_mae"]) for c in curve]
    if not vals:
        return {"W20": None, "T100": None}
    w20 = None
    if len(vals) >= 20:
        w20 = min(float(np.median(vals[i:i + 20])) for i in range(len(vals) - 19))
    return {"W20": w20, "T100": float(np.median(vals[-min(100, len(vals)):]))}


def train(
    arm: str,
    *,
    epochs: int | None = None,
    max_seconds: float | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    tag: str | None = None,
) -> dict:
    if arm not in S.ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    device = "cuda:0"
    S.LC.require_cuda(device)
    out = Path(out_dir) if out_dir is not None else run_dir(arm)
    S.ensure_dir(out)
    train_json = out / "train.json"
    if train_json.exists() and not force:
        S.log(f"[{arm}] already complete: {train_json}")
        return S.read_json(train_json)

    norm = S.LD.load_norm()
    train_cache = S.cached_lc("train")
    valid_cache = S.cached_lc("valid")
    if train_cache["meta"]["feature_version"] != S.LC.FEATURE_VERSION:
        raise RuntimeError("train cache feature version mismatch")
    if valid_cache["meta"]["feature_version"] != S.LC.FEATURE_VERSION:
        raise RuntimeError("valid cache feature version mismatch")
    y_train = np.asarray(train_cache["labels"], dtype=np.float64)
    rows_train = np.arange(len(y_train), dtype=np.int64)
    rows_valid = np.arange(len(valid_cache["labels"]), dtype=np.int64)

    K_full, gram_info = load_gpu_gram(device)

    cfg = dict(M.DEFAULT_CONFIG)
    model, model_info = M.build_model(S.MODEL_ARM, norm, S.SEED, device, cfg)
    recipe = dict(RECIPE)
    n_epochs = int(recipe["epochs"] if epochs is None else epochs)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"]
    )
    batch_size = int(recipe["batch_size"])
    steps_per_epoch = math.ceil(len(rows_train) / batch_size)
    total_updates = steps_per_epoch * n_epochs
    warmup = min(int(recipe["warmup_steps"]), max(1, total_updates // 20))
    gen = torch.Generator().manual_seed(int(S.SEED) + 101)
    scs_cfg = R.SCSConfig(
        mix=S.SCS["mix"], scale_floor=S.SCS["scale_floor"],
        norm_floor=S.SCS["norm_floor"], dtype=S.SCS["dtype"],
    )

    curve: list[dict] = []
    best = {"valid_mae": float("inf"), "epoch": -1}
    best_state = None
    best_sha = None
    started = time.perf_counter()
    global_step = 0
    last_lr = float(recipe["lr"])
    first_batch_rows = None
    first_grad_audit = None
    truncated = False

    def _forward_backward(rows, batch, target):
        """One optimisation step; returns (pred, online abs error sum, extras)."""
        pred = model(batch)
        extras: dict[str, Any] = {}
        if arm == "BASE":
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        else:
            K_sub = R.gather_submatrix(K_full, torch.as_tensor(rows, dtype=torch.long,
                                                               device=device))
            v, info = R.scs_direction(pred, target, K_sub, scs_cfg)
            b = int(target.numel())
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(pred.reshape(-1), grad_tensors=(v.detach().reshape(-1) / b))
            extras["scs"] = info
        err = float((pred.detach().view(-1) - target).abs().sum())
        return pred, err, extras

    for epoch in range(1, n_epochs + 1):
        if max_seconds is not None and (time.perf_counter() - started) > float(max_seconds):
            truncated = True
            S.log(f"[{arm}] wall budget reached before epoch {epoch}; stopping")
            break
        model.train()
        order = torch.randperm(len(rows_train), generator=gen).numpy()
        total_err, n_mol = 0.0, 0
        t_ep = time.perf_counter()
        ep_stats = {
            "cos_uv_sum": 0.0, "sign_change_sum": 0.0, "fallbacks": 0,
            "batches": 0, "norm_ratio_sum": 0.0, "grad_norm_sum": 0.0,
            "removed_mean_residual_max": 0.0, "scale_min": float("inf"),
            "scale_max": 0.0,
        }
        for start in range(0, len(order), batch_size):
            rows = rows_train[order[start:start + batch_size]]
            if first_batch_rows is None:
                first_batch_rows = rows.copy()
            batch = _to_device(S.LD.collate(train_cache, rows), device)
            target = torch.as_tensor(y_train[rows], dtype=torch.float32, device=device)
            pred, err, extras = _forward_backward(rows, batch, target)
            if first_grad_audit is None:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                first_grad_audit = {
                    "grad_tensors": len(grads),
                    "all_grad_finite": bool(all(torch.isfinite(g).all().item() for g in grads)),
                    "nonzero_grad_tensors": int(sum(1 for g in grads
                                                    if torch.count_nonzero(g).item() > 0)),
                    "direction": arm,
                }
                if arm == "SCS":
                    first_grad_audit.update({k: extras["scs"][k] for k in
                                             ("cos_uv", "sign_change_frac", "scale",
                                              "ratio_norm_v_over_u", "v_mean", "u_mean")})
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["grad_clip"]))
            if not math.isfinite(float(gn)):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            global_step += 1
            last_lr = S.LC.C.cosine_with_warmup_lr(
                global_step, total_updates, warmup, float(recipe["lr"]), float(recipe["min_lr"])
            )
            for group in optimizer.param_groups:
                group["lr"] = last_lr
            optimizer.step()
            total_err += err
            n_mol += len(rows)
            if arm == "SCS":
                st = extras["scs"]
                ep_stats["cos_uv_sum"] += st["cos_uv"]
                ep_stats["sign_change_sum"] += st["sign_change_frac"]
                ep_stats["norm_ratio_sum"] += st["ratio_norm_v_over_u"]
                ep_stats["fallbacks"] += int(bool(st["fallback"]))
                ep_stats["removed_mean_residual_max"] = max(
                    ep_stats["removed_mean_residual_max"], st["removed_mean_residual"])
                ep_stats["scale_min"] = min(ep_stats["scale_min"], st["scale"])
                ep_stats["scale_max"] = max(ep_stats["scale_max"], st["scale"])
                ep_stats["batches"] += 1
                ep_stats["grad_norm_sum"] += float(gn)
        online = total_err / max(n_mol, 1)
        _, valid_mae = evaluate(model, valid_cache, rows_valid, device=device,
                               batch_size=int(recipe["valid_batch_size"]))
        sec = time.perf_counter() - t_ep
        entry = {
            "epoch": int(epoch),
            "online_train_mae": float(online),
            "valid_mae": float(valid_mae),
            "lr": float(last_lr),
            "seconds": float(sec),
            "steps": int(steps_per_epoch),
        }
        if arm == "SCS":
            nb = max(ep_stats["batches"], 1)
            entry.update({
                "scs_cos_uv": ep_stats["cos_uv_sum"] / nb,
                "scs_sign_change_frac": ep_stats["sign_change_sum"] / nb,
                "scs_norm_ratio": ep_stats["norm_ratio_sum"] / nb,
                "scs_fallbacks": int(ep_stats["fallbacks"]),
                "scs_scale_min": float(ep_stats["scale_min"]),
                "scs_scale_max": float(ep_stats["scale_max"]),
                "scs_removed_mean_residual_max": float(ep_stats["removed_mean_residual_max"]),
                "grad_norm_mean": ep_stats["grad_norm_sum"] / nb,
            })
        curve.append(entry)
        if valid_mae < best["valid_mae"]:
            best = {"valid_mae": float(valid_mae), "epoch": int(epoch)}
            best_state = S.LC.C.cpu_state(model)
            best_sha = _checkpoint(out / "best.pt", model, arm=arm, epoch=epoch,
                                  valid_mae=valid_mae)
        S.log(f"[{arm}] ep={epoch:03d} valid={valid_mae:.6f} online={online:.6f} "
              f"lr={last_lr:.3e} best={best['valid_mae']:.6f}@{best['epoch']} {sec:.2f}s"
              + (f" cos={entry['scs_cos_uv']:.4f} sc={entry['scs_sign_change_frac']:.4f}"
                 if arm == "SCS" else ""))

    if not curve:
        raise RuntimeError("no epoch completed within the wall budget")
    n_done = len(curve)
    wall = time.perf_counter() - started
    final_sha = _checkpoint(out / "final.pt", model, arm=arm, epoch=n_done,
                            valid_mae=curve[-1]["valid_mae"])
    S.LC.C.atomic_torch_save(
        {
            "state_dict": S.LC.C.cpu_state(model),
            "optimizer": optimizer.state_dict(),
            "gen_state": gen.get_state(),
            "epoch": n_done,
            "global_step": global_step,
            "best": best,
            "curve": curve,
            "arm": arm,
            "seed": int(S.SEED),
        },
        out / "final_state.pt",
    )

    best_model = M.load_model_from_state(S.MODEL_ARM, norm, best_state, device, cfg)
    best_pred_valid, best_valid_eval = evaluate(
        best_model, valid_cache, rows_valid, device=device,
        batch_size=int(recipe["valid_batch_size"]))
    _, best_train = evaluate(best_model, train_cache, rows_train, device=device,
                            batch_size=int(recipe["valid_batch_size"]))
    final_pred_valid, final_valid_eval = evaluate(
        model, valid_cache, rows_valid, device=device,
        batch_size=int(recipe["valid_batch_size"]))
    _, final_train = evaluate(model, train_cache, rows_train, device=device,
                             batch_size=int(recipe["valid_batch_size"]))
    if abs(best_valid_eval - best["valid_mae"]) > 1e-6:
        raise RuntimeError(f"best checkpoint replay mismatch: {best_valid_eval} vs {best['valid_mae']}")
    if abs(final_valid_eval - curve[-1]["valid_mae"]) > 1e-6:
        raise RuntimeError(f"final checkpoint replay mismatch: {final_valid_eval} vs "
                           f"{curve[-1]['valid_mae']}")

    pred_dir = S.ensure_dir(out / "predictions")
    np.savez(pred_dir / "valid_best.npz", row=rows_valid, pred=best_pred_valid)
    np.savez(pred_dir / "valid_final.npz", row=rows_valid, pred=final_pred_valid)
    S.LC.C.write_curve_csv(out / "curve.csv", curve)
    diag = _window_diagnostics(curve)
    tail20 = ([float(c["valid_mae"]) for c in curve[-20:]] if len(curve) >= 20 else None)
    payload = {
        "round": S.ROUND_ID,
        "arm": arm,
        "model": "LCRC-A",
        "seed": int(S.SEED),
        "status": "completed" if not truncated else "truncated_wall_budget",
        "truncated": bool(truncated),
        "horizon_epochs": int(n_done),
        "horizon_updates": int(global_step),
        "git_commit": S.git_commit(),
        "environment": S.env_summary(),
        "data": {
            "source": "official PyG ZINC subset=True train/valid",
            "n_train": int(len(y_train)),
            "n_valid": int(len(rows_valid)),
            "official_test_loaded": False,
            "train_cache": S.frozen_cache_provenance("train", train_cache),
            "valid_cache": S.frozen_cache_provenance("valid", valid_cache),
            "train_label_sha256": S.sha256_array(y_train),
            "valid_label_sha256": S.sha256_array(valid_cache["labels"]),
        },
        "model_info": model_info,
        "gram": gram_info,
        "recipe": recipe,
        "scs": scs_cfg.as_dict() if arm == "SCS" else None,
        "warmup_steps": int(warmup),
        "steps_per_epoch": int(steps_per_epoch),
        "total_updates_planned": int(total_updates),
        "param_audit": {
            "parameters": S.LC.C.parameter_count(model),
            "optimizer_parameters": S.LC.C.optimizer_parameter_count(optimizer),
        },
        "gradient_audit_first_batch": first_grad_audit,
        "first_batch_rows": None if first_batch_rows is None else first_batch_rows.tolist(),
        "data_order_seed": int(S.SEED) + 101,
        "norm": {"source": norm["source"], "fingerprint": S.LD.norm_fingerprint(norm)},
        "best": best,
        "final_valid_mae": float(final_valid_eval),
        "best_valid_mae_eval": float(best_valid_eval),
        "best_train_mae_eval": float(best_train),
        "final_train_mae_eval": float(final_train),
        "last20_valid_mae_mean": (float(np.mean(tail20)) if tail20 else None),
        "W20": diag["W20"],
        "T100": diag["T100"],
        "wall_seconds": float(wall),
        "gpu_hours_estimate": float(wall / 3600.0),
        "checkpoint_sha256": {"best": best_sha, "final": final_sha},
        "curve": curve,
    }
    S.write_json(train_json, payload)
    S.log(f"[{arm}] done best={best['valid_mae']:.6f}@{best['epoch']} "
          f"final={final_valid_eval:.6f} wall={wall:.1f}s horizon={n_done}")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SCS v0 train (LCRC-A carrier)")
    parser.add_argument("--arm", required=True, choices=list(S.ARMS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    res = train(args.arm, epochs=args.epochs, max_seconds=args.max_seconds,
                out_dir=None if args.out is None else Path(args.out),
                force=bool(args.force), tag=args.tag)
    S.log(json.dumps({"arm": args.arm, "best": res["best"],
                      "final": res["final_valid_mae"],
                      "horizon": res["horizon_epochs"],
                      "gpu_hours": res["gpu_hours_estimate"]}, indent=None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
