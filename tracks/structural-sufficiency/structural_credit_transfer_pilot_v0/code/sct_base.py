"""Base carrier training: LCRC-A on ``B`` only, selection on ``M`` only.

Frozen recipe (Recipe B of the LCRC carrier, applied to the smaller fit set):

    AdamW, lr 1e-3 -> 1e-5 per-step cosine after a 500-update linear warm-up,
    weight decay 1e-5, batch 128, 600 epochs, raw-y L1, clip 5, no dropout,
    no EMA, no soup, no seed averaging.

The initialisation is the frozen seed-0 train-only masked-SSL encoder pair plus
a freshly seeded trunk.  No checkpoint that has ever seen official-train
property labels is reused.  The SSL encoder has seen *structures* of the whole
official train (including donors and query molecules) without their labels, so
this round tests zero direct property supervision of the target environments, not
unseen graph structures -- recorded in the report as a limitation.

Checkpoint selection: strict minimum of ``M`` MAE, ties -> earlier epoch.  ``Q``
labels are never read here (``sct_labels.LabelGate`` enforces it).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sct_common as S
import sct_model as SM
from sct_labels import LabelGate

RECIPE = {
    "optimizer": "adamw",
    "lr": 1.0e-3,
    "min_lr": 1.0e-5,
    "weight_decay": 1.0e-5,
    "warmup_steps": 500,
    "epochs": 600,
    "batch_size": 128,
    "eval_batch_size": 256,
    "dropout": 0.0,
    "grad_clip": 5.0,
    "loss": "raw_y_l1",
    "betas": (0.9, 0.999),
    "eps": 1e-8,
}
M_MAE_READY_MAX = 0.15
RUN_TAG = "base_LCRCA_s0"


def run_dir(seed: int = 0, tag: str | None = None) -> Path:
    return S.RUNS / (tag or RUN_TAG)


def _to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict(model, cache, rows, *, device, batch_size: int = 256) -> np.ndarray:
    model.eval()
    rows = np.asarray(rows, dtype=np.int64)
    out = []
    with S.isolated_rng():
        for s in range(0, len(rows), batch_size):
            batch = _to_device(S.LD.collate(cache, rows[s:s + batch_size]), device)
            out.append(model(batch).detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(out, 0) if out else np.zeros(0, np.float32)


def mae(pred, y) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.abs(pred - y))) if y.size else float("nan")


def train(*, device: str = "cuda:0", epochs: int | None = None, tag: str | None = None,
          seed: int = 0, force: bool = False) -> dict:
    out = run_dir(seed, tag)
    S.ensure_dir(out)
    done = out / "train.json"
    if done.exists() and not force:
        S.log(f"[base] already complete -> {S.track_rel(done)}")
        return S.read_json(done)

    norm = S.load_norm()
    cache = S.load_lcrc_train()
    if cache["meta"]["feature_version"] != S.L.FEATURE_VERSION:
        raise RuntimeError("LCRC train cache feature version mismatch")
    support = S.load_support()
    gate = LabelGate(cache, support, log_path=out / "label_access_log.jsonl")
    rows_B = gate.rows["B"]
    rows_M = gate.rows["M"]
    y_B = gate.get("B", rows_B, "base_training_targets")
    y_M = gate.get("M", rows_M, "base_checkpoint_selection")
    y_M_np = y_M
    pos_in_B = {int(r): i for i, r in enumerate(rows_B.tolist())}

    model, info = SM.build_carrier(seed, norm, device)
    frozen = S.frozen_config()
    init_expected = frozen["carrier"]["initial_state_sha256"]
    if info["initial_state_sha256"] != init_expected:
        raise RuntimeError(f"carrier initial state {info['initial_state_sha256']} != frozen "
                           f"{init_expected}: the initialisation is not the frozen one")
    if S.ssl_state_hash(S.L.P3_SSL[0]) != S.SSL_STATE_HASH:
        raise RuntimeError("SSL encoder state does not match the frozen hash")
    counts = SM.param_counts(model)
    initial_state = SM.snapshot(model)
    torch.save({"state_dict": initial_state, "info": info}, out / "initial_state.pt")
    init_sha = S.sha256_file(out / "initial_state.pt")

    recipe = dict(RECIPE)
    n_epochs = int(recipe["epochs"] if epochs is None else epochs)
    opt = torch.optim.AdamW(
        model.parameters(), lr=recipe["lr"], betas=recipe["betas"], eps=recipe["eps"],
        weight_decay=recipe["weight_decay"],
    )
    if S.parameter_count(model) != S.C.optimizer_parameter_count(opt):
        raise RuntimeError("optimizer does not cover every parameter")

    bs = int(recipe["batch_size"])
    steps_per_epoch = math.ceil(len(rows_B) / bs)
    total_updates = steps_per_epoch * n_epochs
    warmup = min(int(recipe["warmup_steps"]), max(1, total_updates // 20))
    gen = torch.Generator().manual_seed(int(seed) + 101)
    curve: list[dict] = []
    best = {"M_mae": float("inf"), "epoch": -1}
    best_state = None
    t0 = time.perf_counter()
    step = 0
    first_batch = None

    for epoch in range(1, n_epochs + 1):
        model.train()
        order = torch.randperm(len(rows_B), generator=gen).numpy()
        terr, nmol = 0.0, 0
        t_ep = time.perf_counter()
        last_lr = float(recipe["lr"])
        for s in range(0, len(order), bs):
            sel = rows_B[order[s:s + bs]]
            batch = _to_device(S.LD.collate(cache, sel), device)
            target = torch.as_tensor(np.asarray([y_B[pos_in_B[int(r)]] for r in sel], dtype=np.float32),
                                     dtype=torch.float32, device=device)
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if first_batch is None:
                gs = [p.grad for p in model.parameters() if p.grad is not None]
                first_batch = {
                    "n_grad_tensors": len(gs),
                    "all_finite": bool(all(torch.isfinite(g).all().item() for g in gs)),
                    "loss_finite": bool(torch.isfinite(loss).item()),
                }
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["grad_clip"]))
            if not math.isfinite(float(gn)) or not math.isfinite(float(loss)):
                raise RuntimeError(f"non-finite loss/gradient at epoch {epoch}")
            step += 1
            last_lr = S.C.cosine_with_warmup_lr(step, total_updates, warmup,
                                                float(recipe["lr"]), float(recipe["min_lr"]))
            for g in opt.param_groups:
                g["lr"] = last_lr
            opt.step()
            terr += float((pred.detach().view(-1) - target).abs().sum())
            nmol += len(sel)
        online = terr / max(nmol, 1)
        pred_M = predict(model, cache, rows_M, device=device, batch_size=int(recipe["eval_batch_size"]))
        m_mae = mae(pred_M, y_M_np)
        if not math.isfinite(m_mae):
            raise RuntimeError("non-finite M MAE")
        entry = {"epoch": epoch, "online_train_mae": float(online), "M_mae": float(m_mae),
                 "lr": float(last_lr), "seconds": float(time.perf_counter() - t_ep)}
        curve.append(entry)
        if m_mae < best["M_mae"] - 1e-12:      # strict <, ties keep the earlier epoch
            best = {"M_mae": float(m_mae), "epoch": int(epoch)}
            best_state = SM.snapshot(model)
            torch.save({"state_dict": SM.full_state(model), "arm": "A", "epoch": epoch,
                        "M_mae": m_mae, "seed": int(seed), "config": model.cfg},
                       out / "best_M.pt")
        if epoch % 25 == 0 or epoch == n_epochs:
            S.log(f"[base] ep={epoch:03d} M={m_mae:.6f} online={online:.6f} lr={last_lr:.2e} "
                  f"best={best['M_mae']:.6f}@{best['epoch']} {entry['seconds']:.2f}s")
    wall = time.perf_counter() - t0

    final_state = SM.snapshot(model)
    torch.save({"state_dict": SM.full_state(model), "arm": "A", "epoch": n_epochs,
                "M_mae": curve[-1]["M_mae"], "seed": int(seed), "config": model.cfg},
               out / "final.pt")
    torch.save({"state_dict": final_state, "optimizer": opt.state_dict(),
                "gen_state": gen.get_state(), "epoch": n_epochs, "global_step": step,
                "best": best, "curve": curve}, out / "final_state.pt")
    S.C.write_curve_csv(out / "curve.csv", curve)

    # replay the selected checkpoint in a fresh module
    model_best, _ = SM.build_carrier(seed, norm, device)
    SM.set_from(model_best, list(best_state), best_state)
    pred_M_best = predict(model_best, cache, rows_M, device=device,
                          batch_size=int(recipe["eval_batch_size"]))
    m_best = mae(pred_M_best, y_M_np)
    pred_B_best = predict(model_best, cache, rows_B, device=device,
                          batch_size=int(recipe["eval_batch_size"]))
    b_mae_best = mae(pred_B_best, y_B)
    np.savez(out / "pred_M_best.npz", row=rows_M, pred=pred_M_best.astype(np.float32))

    ready = bool(m_best <= M_MAE_READY_MAX)
    payload = {
        "round": S.ROUND_ID,
        "run": RUN_TAG if tag is None else tag,
        "carrier": SM.CARRIER,
        "seed": int(seed),
        "status": "completed",
        "git_commit": S.git_commit(),
        "environment": S.environment(),
        "recipe": recipe,
        "data": {
            "fit_role": "B", "n_fit": int(len(rows_B)),
            "selection_role": "M", "n_select": int(len(rows_M)),
            "B_rows_sha256": S.sha256_array(rows_B),
            "M_rows_sha256": S.sha256_array(rows_M),
            "norm_fingerprint": S.LD.norm_fingerprint(norm),
            "train_cache_sha256": S.sha256_file(S.LCRC_TRAIN),
            "fit_label_sha256": S.sha256_array(y_B),
            "official_test_loaded": False,
            "ssl_encoder_sha256": info["ssl"]["sha256"],
            "ssl_seen_full_train_structures": True,
        },
        "model": {
            "parameters": counts,
            "param_partition": SM.param_partition(model),
            "initial_state_file_sha256": init_sha,
            "initial_state_parameter_hash": info["initial_state_sha256"],
            "config": info["config"],
        },
        "training": {
            "epochs": n_epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_updates": int(step),
            "warmup_steps": warmup,
            "best_M": best,
            "best_M_replay_mae": float(m_best),
            "fit_mae_at_best": float(b_mae_best),
            "final_M_mae": float(curve[-1]["M_mae"]),
            "first_batch": first_batch,
            "epoch_seconds_first": float(curve[0]["seconds"]),
            "epoch_seconds_median": float(np.median([c["seconds"] for c in curve[1:] or curve])),
        },
        "gates": {
            "finite_everywhere": True,
            "M_mae_ready_max": M_MAE_READY_MAX,
            "M_mae_at_best": float(m_best),
            "BASE_READY": ready,
            "label_access": gate.summary(),
        },
        "artefacts": {
            "initial_state": S.track_rel(out / "initial_state.pt"),
            "best_M": S.track_rel(out / "best_M.pt"),
            "best_M_sha256": S.sha256_file(out / "best_M.pt"),
            "final": S.track_rel(out / "final.pt"),
            "final_sha256": S.sha256_file(out / "final.pt"),
            "curve": S.track_rel(out / "curve.csv"),
        },
        "cost": {"wall_seconds": float(wall), "gpu_hours": float(wall / 3600.0),
                 "device": str(device),
                 "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")},
        "verdict": "BASE_READY" if ready else "BASE_NOT_READY",
    }
    S.write_json(done, payload)
    S.log(f"[base] {payload['verdict']} M={m_best:.6f} (best ep {best['epoch']}) "
          f"{wall / 60:.1f} min")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    S.ensure_dir(S.ANALYSIS)
    out = train(device=a.device, epochs=a.epochs, tag=a.tag, seed=a.seed, force=a.force)
    return 0 if out["gates"]["BASE_READY"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
