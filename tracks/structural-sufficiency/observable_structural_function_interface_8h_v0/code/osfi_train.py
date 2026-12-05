"""Frozen training recipes and the matched-arm runner.

All formal trajectories use ``seed=0``, FP32, AdamW, gradient clip 5.0, no AMP,
no early stopping, no per-arm tuning.  Matched arms of one dataset share the
initialisation RNG stream, the batch order and the optimiser recipe.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import osfi_common as C
import osfi_graph as G
import osfi_model as M

RECIPES: dict[str, dict[str, Any]] = {
    "mollipo": dict(epochs=240, batch=64, eval_batch=256, peak_lr=3e-4, min_lr=1e-5,
                    weight_decay=1e-4, warmup=5, dropout=0.10, loss="mse",
                    standardize=True, clip=5.0, select="rmse", eval_split="dev"),
    "zinc": dict(epochs=600, batch=128, eval_batch=256, peak_lr=1e-3, min_lr=1e-5,
                 weight_decay=1e-5, warmup_steps=500, dropout=0.0, loss="l1",
                 standardize=False, clip=5.0, select="mae", eval_split="valid"),
    "pcqm": dict(epochs=120, batch=128, eval_batch=256, peak_lr=3e-4, min_lr=1e-5,
                 weight_decay=1e-4, warmup=5, dropout=0.10, loss="mse",
                 standardize=True, clip=5.0, select="mae", eval_split="monitor"),
}


def arm_kind(arm: str) -> str:
    if arm == "FULL":
        return "full"
    if arm == "CUT-DENSE-BIND":
        return "dense-bind"
    if arm == "CUT-DENSE-MEAN":
        return "dense-mean"
    if arm in ("P-FULL",):
        return "full"
    if arm in ("P-DENSE-BIND",):
        return "dense-bind"
    if arm in ("P-FREE-BIND", "P-ANCHOR-BIND", "CUT-FREE-BIND", "CUT-ANCHOR-BIND"):
        return "function-bind"
    if arm in ("P-FREE-MEAN", "P-ANCHOR-MEAN"):
        return "function-mean"
    raise ValueError(arm)


def lr_at(step: int, total: int, warmup_steps: int, peak: float, floor: float) -> float:
    if step < warmup_steps:
        return peak * (step + 1) / max(1, warmup_steps)
    t = (step - warmup_steps) / max(1, total - warmup_steps)
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * min(1.0, t)))


class Batcher:
    def __init__(self, indices: np.ndarray, batch: int, seed: int):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.batch = int(batch)
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.indices)

    def new_epoch(self) -> None:
        self.order = self.rng.permutation(self.indices)

    def __iter__(self):
        for i in range(0, len(self.order), self.batch):
            yield self.order[i:i + self.batch]


def _predict(model, samples, kind: str, spec, device, mode: str, dropout: torch.nn.Module,
             ref_channel_of_sample) -> dict[str, Any]:
    graphs, slot0, slot1 = M.sample_graphs(samples, "full" if kind == "full" else "cut")
    batch = M.stack_graphs(graphs, spec, device)
    out = model.pool(batch, mode=mode)
    out = dropout(out)
    ref_idx = None
    if kind.startswith("function"):
        ref_idx = torch.as_tensor(ref_channel_of_sample, dtype=torch.long, device=device)
    pred = model.predict(out, torch.as_tensor(slot0, device=device),
                         torch.as_tensor(slot1, device=device), ref_idx)
    return pred


def evaluate(model, samples, indices, kind, spec, device, mode, dropout,
             label_mean, label_std, ref_channel) -> dict[str, Any]:
    ref_channel = ref_channel or {}
    model.eval()
    dropout.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(indices), 256):
            sel = indices[i:i + 256]
            sub = [samples[j] for j in sel]
            out = _predict(model, sub, kind, spec, device, mode, dropout,
                           [ref_channel[j] if isinstance(ref_channel, (list, np.ndarray))
                            else ref_channel.get(int(j), -1) for j in sel])
            preds.append(out["pred"].cpu().numpy() if isinstance(out, dict) else out.cpu().numpy())
    p = np.concatenate(preds) if preds else np.zeros(0)
    if label_std is not None:
        p = p * label_std + label_mean
    y = np.asarray([samples[j]["label"] for j in indices], dtype=np.float64)
    model.train()
    return {"mae": C.mae(y, p), "rmse": C.rmse(y, p), "n": int(len(y)),
            "pred": p, "y": y}


def run_arm(dataset: str, arm: str, samples: Sequence[dict], fit_idx: np.ndarray,
            eval_idx: np.ndarray, spec: G.FeatSpec, out_dir: Path, device: torch.device,
            k_ref: int = 0, space: str = "linear", ref_ids: Sequence[int] = (),
            ref_channel: dict[int, int] | None = None, epochs: int | None = None,
            seed: int = 0, log=print, d: int = 96) -> dict[str, Any]:
    recipe = dict(RECIPES[dataset])
    if epochs is not None:
        recipe["epochs"] = int(epochs)
    kind = arm_kind(arm)
    mode = "mean" if kind.endswith("-mean") else "bind"
    out_dir = Path(out_dir)
    (out_dir / "curve").parent.mkdir(parents=True, exist_ok=True)

    labels = np.asarray([s["label"] for s in samples], dtype=np.float64)
    label_mean = float(labels[fit_idx].mean()) if recipe["standardize"] else 0.0
    label_std = float(labels[fit_idx].std()) if recipe["standardize"] else 1.0
    if label_std <= 0:
        raise RuntimeError("degenerate Fit label scale")

    torch.manual_seed(seed)
    np.random.seed(seed)
    ref_channel = ref_channel or {}
    if kind in ("full", "full-mean"):
        model = M.FullModel(spec, d)
    elif kind.startswith("dense"):
        model = M.DenseModel(spec, d)
    else:
        model = M.FunctionModel(spec, k_ref, space, arm.startswith(("P-ANCHOR", "CUT-ANCHOR")),
                                list(ref_ids), ref_channel, d)
    model = model.to(device)
    # registered as a submodule so that ``model.eval()`` also switches it off;
    # a detached Dropout module would keep sampling during evaluation.
    dropout = torch.nn.Dropout(recipe["dropout"]).to(device)
    model.drop = dropout
    n_params = G.count_params(model)
    layout = G.parameter_layout(model)
    groups = model.parameter_groups()
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["peak_lr"],
                            weight_decay=recipe["weight_decay"])
    batcher = Batcher(fit_idx, recipe["batch"], seed)
    steps_per_epoch = math.ceil(len(fit_idx) / recipe["batch"])
    total_steps = steps_per_epoch * recipe["epochs"]
    warmup_steps = (recipe.get("warmup_steps")
                    if recipe.get("warmup_steps") is not None
                    else int(recipe.get("warmup", 0)) * steps_per_epoch)

    y_std = (labels - label_mean) / label_std
    ref_list = [int(ref_channel.get(int(s["S_id"]), -1)) if s.get("S_id") is not None else -1
                for s in samples]

    curve: list[dict[str, Any]] = []
    best = {"score": float("inf"), "epoch": -1, "state": None, "epoch_metrics": None}
    mixing: dict[str, Any] = {}
    step = 0
    t0 = time.time()
    model.train()
    for epoch in range(recipe["epochs"]):
        batcher.new_epoch()
        losses = []
        for sel in batcher:
            lr = lr_at(step, total_steps, warmup_steps, recipe["peak_lr"], recipe["min_lr"])
            for g in opt.param_groups:
                g["lr"] = lr
            sub = [samples[j] for j in sel]
            graphs, slot0, slot1 = M.sample_graphs(sub, "full" if kind == "full" else "cut")
            batch = M.stack_graphs(graphs, spec, device)
            stats = {} if (mode == "mean" and epoch == 0) else None
            out = model.pool(batch, mode=mode, stats=stats)
            if stats:
                for key, val in stats.items():
                    mixing.setdefault(key, []).append(val)
            out = dropout(out)
            ref_idx = None
            if kind.startswith("function"):
                ref_idx = torch.as_tensor([ref_list[j] for j in sel], dtype=torch.long, device=device)
            res = model.predict(out, torch.as_tensor(slot0, device=device),
                                torch.as_tensor(slot1, device=device), ref_idx)
            pred = res["pred"] if isinstance(res, dict) else res
            target = torch.as_tensor(y_std[np.asarray(sel)], dtype=torch.float32, device=device)
            loss = F.mse_loss(pred, target) if recipe["loss"] == "mse" else F.l1_loss(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip"])
            if not torch.isfinite(gn):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            opt.step()
            losses.append(float(loss.detach().cpu()))
            step += 1
        ev = evaluate(model, samples, eval_idx, kind, spec, device, mode, dropout,
                      label_mean if recipe["standardize"] else None,
                      label_std if recipe["standardize"] else None, ref_list)
        score = ev[recipe["select"]]
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "eval_mae": ev["mae"], "eval_rmse": ev["rmse"], "lr": lr}
        curve.append(rec)
        if score < best["score"] - 1e-9:
            best = {"score": float(score), "epoch": int(epoch),
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "epoch_metrics": rec}
        if epoch % 20 == 0 or epoch == recipe["epochs"] - 1:
            log(f"[{arm}] epoch {epoch:4d} loss {rec['train_loss']:.5f} "
                f"eval_mae {ev['mae']:.5f} eval_rmse {ev['rmse']:.5f} ({time.time()-t0:.0f}s)")
    elapsed = time.time() - t0

    # final / last20 / best evaluation (all on the frozen eval split)
    final_ev = evaluate(model, samples, eval_idx, kind, spec, device, mode, dropout,
                        label_mean if recipe["standardize"] else None,
                        label_std if recipe["standardize"] else None, ref_list)
    last20 = curve[-20:]
    torch.save({"state": model.state_dict(), "arm": arm, "dataset": dataset,
                "spec": spec.as_dict(), "params": n_params, "layout": layout,
                "recipe": recipe, "seed": seed, "label_mean": label_mean,
                "label_std": label_std, "k_ref": k_ref, "space": space,
                "ref_ids": list(ref_ids), "kind": kind},
               out_dir / "final.pt")
    best_model = model
    if best["state"] is not None:
        sd = best["state"]
        torch.save({**{k: v for k, v in torch.load(out_dir / "final.pt", map_location="cpu",
                                                   weights_only=False).items()
                       if k != "state"}, "state": sd}, out_dir / "best.pt")
        best_model = M.FullModel(spec, d) if kind == "full" else (
            M.DenseModel(spec, d) if kind.startswith("dense") else
            M.FunctionModel(spec, k_ref, space, arm.startswith(("P-ANCHOR", "CUT-ANCHOR")),
                            list(ref_ids), ref_channel, d))
        best_model.load_state_dict(sd)
        best_model = best_model.to(device)
    best_ev = evaluate(best_model, samples, eval_idx, kind, spec, device, mode, dropout,
                       label_mean if recipe["standardize"] else None,
                       label_std if recipe["standardize"] else None, ref_list)
    mixing_summary = {}
    for key, vals in mixing.items():
        mixing_summary[key] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    mixing_after = {}
    if mode == "mean":
        model.eval()
        with torch.no_grad():
            for k, sel in enumerate([fit_idx[i:i + recipe["batch"]]
                                     for i in range(0, len(fit_idx), recipe["batch"])][:4]):
                sub = [samples[j] for j in sel]
                graphs, slot0, slot1 = M.sample_graphs(sub, "cut")
                batch = M.stack_graphs(graphs, spec, device)
                stats = {}
                model.pool(batch, mode="mean", stats=stats)
                for key, val in stats.items():
                    mixing_after.setdefault(key, []).append(val)
        mixing_after = {key: {kk: float(np.mean([v[kk] for v in vals])) for kk in vals[0]}
                        for key, vals in mixing_after.items()}
        model.train()
    metrics = {
        "dataset": dataset, "arm": arm, "kind": kind, "mode": mode,
        "n_parameters": int(n_params), "parameter_groups": groups, "parameter_layout": layout,
        "epochs": int(recipe["epochs"]), "batch": int(recipe["batch"]),
        "steps_per_epoch": int(steps_per_epoch), "optimizer_steps": int(step),
        "seconds": float(elapsed), "seed": int(seed),
        "label_mean": float(label_mean), "label_std": float(label_std),
        "n_fit": int(len(fit_idx)), "n_eval": int(len(eval_idx)),
        "best": {"epoch": best["epoch"], "score": best["score"],
                 "mae": best_ev["mae"], "rmse": best_ev["rmse"],
                 "train_loss": best["epoch_metrics"]["train_loss"] if best["epoch_metrics"] else None},
        "final": {"mae": final_ev["mae"], "rmse": final_ev["rmse"],
                  "train_loss": curve[-1]["train_loss"]},
        "last20": {"mae": float(np.mean([c["eval_mae"] for c in last20])),
                   "rmse": float(np.mean([c["eval_rmse"] for c in last20])),
                   "train_loss": float(np.mean([c["train_loss"] for c in last20]))},
        "curve": curve, "mixing": mixing_summary, "mixing_after_training": mixing_after,
        "recipe": recipe, "k_ref": int(k_ref), "space": space,
        "ref_ids": [int(x) for x in ref_ids],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    C.write_json(out_dir / "metrics.json", metrics)
    np.savez(out_dir / "predictions.npz", best=best_ev["pred"], final=final_ev["pred"],
             y=best_ev["y"], eval_index=np.asarray(eval_idx))
    return metrics
