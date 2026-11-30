"""Unified training loop + arm wrappers for LSCF-v0.

One loop, one batch order (the SPBA-v0 shared D_fit permutation), one evaluation
schedule.  Every new end-to-end model uses the SPBA unified recipe; the frozen
readers use the protocol §4.2 reader recipe.  Official Valid selects the
checkpoint; D_check is the primary research evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

import lscf_common as L
import lscf_model as M
import lscf_structure as S
import spba_common as C
import spba_train as T


# ---------------------------------------------------------------------------
# batchers
# ---------------------------------------------------------------------------


class CompositionBatcher:
    """Builds per-batch rooted-occurrence segment tensors from the inventory."""

    def __init__(self, inv: Mapping[str, Any], device: str) -> None:
        self.inv = inv
        self.device = device
        self.U = torch.from_numpy(np.ascontiguousarray(inv["desc"])).to(device)
        self.ptr = np.asarray(inv["root_ptr"], np.int64)
        self.mol_atom_ptr = np.asarray(inv["mol_atom_ptr"], np.int64)

    def batch(self, mol_local: np.ndarray) -> dict[str, torch.Tensor]:
        mol_local = np.asarray(mol_local, np.int64)
        atom_parts, ent_parts, mol_parts = [], [], []
        for i, m in enumerate(mol_local.tolist()):
            a0, a1 = int(self.mol_atom_ptr[m]), int(self.mol_atom_ptr[m + 1])
            atom_parts.append(np.arange(a0, a1, dtype=np.int64))
            ent_parts.append(np.arange(int(self.ptr[a0]), int(self.ptr[a1]), dtype=np.int64))
            mol_parts.append(np.full(a1 - a0, i, dtype=np.int64))

        def cat(parts):
            return np.concatenate(parts) if parts else np.zeros(0, np.int64)

        ent_idx = cat(ent_parts)
        atom_idx = cat(atom_parts)
        mol = cat(mol_parts)
        counts = np.diff(self.ptr)[atom_idx]
        seg = np.repeat(np.arange(atom_idx.size, dtype=np.int64), counts) if counts.size else seg
        return {
            "ent_desc": torch.from_numpy(self.inv["ent_desc"][ent_idx]).to(self.device),
            "ent_order": torch.from_numpy(self.inv["ent_order"][ent_idx].astype(np.int64)).to(self.device),
            "ent_w": torch.from_numpy(np.asarray(self.inv["ent_w"][ent_idx], np.float32)).to(self.device),
            "ent_seg": torch.from_numpy(seg).to(self.device),
            "atom_mol": torch.from_numpy(mol).to(self.device),
            "n_atoms": int(atom_idx.size),
            "n_molecules": int(mol_local.size),
            "mol_local": mol_local,
        }

    def atom_tensor(self) -> torch.Tensor:
        return self.U


class CompositionArm:
    kind = "structural"

    def __init__(self, model: M.CompositionModel, inv, device: str,
                 tag: str) -> None:
        self.model = model.to(device)
        self.batcher = CompositionBatcher(inv, device)
        self.device = device
        self.tag = tag
        self.opt = torch.optim.AdamW(self.model.parameters(),
                                     lr=float(L.RECIPE["peak_lr"]),
                                     weight_decay=float(L.RECIPE["weight_decay"]))
        self.n_total = int(sum(p.numel() for p in self.model.parameters()))
        self.ledger = self.model.parameter_ledger()

    def step(self, rows_local: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = self.batcher.batch(rows_local)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.model(b, self.batcher.atom_tensor())
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                            float(L.RECIPE["gradient_clip"]))
        self.opt.step()
        return float(loss.detach()), float(gn)

    @torch.no_grad()
    def predict(self, rows_local: np.ndarray, batch: int = 256) -> np.ndarray:
        self.model.eval()
        rows_local = np.asarray(rows_local, np.int64)
        out = np.empty(rows_local.size, np.float64)
        for s in range(0, rows_local.size, batch):
            part = rows_local[s:s + batch]
            b = self.batcher.batch(part)
            out[s:s + part.size] = self.model(b, self.batcher.atom_tensor()).cpu().numpy()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd):
        self.model.load_state_dict({k: v for k, v in sd.items()})


class HReaderArm:
    kind = "reader"

    def __init__(self, model: M.Reader, H: np.ndarray, atom_mol: np.ndarray,
                 mol_atom_ptr: np.ndarray, device: str, recipe: Mapping[str, Any]) -> None:
        self.model = model.to(device)
        self.device = device
        self.H = torch.from_numpy(np.ascontiguousarray(H, np.float32)).to(device)
        self.atom_mol = torch.from_numpy(np.asarray(atom_mol, np.int64)).to(device)
        self.ptr = np.asarray(mol_atom_ptr, np.int64)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(recipe["lr"]),
                                     weight_decay=float(recipe["weight_decay"]))
        self.n_total = int(sum(p.numel() for p in self.model.parameters()))
        self.ledger = self.model.parameter_ledger()

    def _batch(self, mol_local: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, int]:
        mol_local = np.asarray(mol_local, np.int64)
        atom_idx, mol = [], []
        for i, m in enumerate(mol_local.tolist()):
            a0, a1 = int(self.ptr[m]), int(self.ptr[m + 1])
            atom_idx.append(np.arange(a0, a1, dtype=np.int64))
            mol.append(np.full(a1 - a0, i, dtype=np.int64))
        ai = np.concatenate(atom_idx)
        mo = np.concatenate(mol)
        return (self.H[torch.from_numpy(ai).to(self.device)],
                torch.from_numpy(mo).to(self.device), int(mol_local.size))

    def step(self, rows_local: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        h, mol, n_mol = self._batch(rows_local)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.model(h, mol, n_mol)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                            float(L.READER["gradient_clip"]))
        self.opt.step()
        return float(loss.detach()), float(gn)

    @torch.no_grad()
    def predict(self, rows_local: np.ndarray, batch: int = 256) -> np.ndarray:
        self.model.eval()
        rows_local = np.asarray(rows_local, np.int64)
        out = np.empty(rows_local.size, np.float64)
        for s in range(0, rows_local.size, batch):
            part = rows_local[s:s + batch]
            h, mol, n_mol = self._batch(part)
            out[s:s + part.size] = self.model(h, mol, n_mol).cpu().numpy()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd):
        self.model.load_state_dict({k: v for k, v in sd.items()})


class GineArmLscf:
    kind = "gine"

    def __init__(self, model: M.GineScalar, graphs, device: str,
                 recipe: Mapping[str, Any]) -> None:
        self.model = model.to(device)
        self.graphs = graphs
        self.allowed = L.allowed_rows()
        self.device = device
        self.clip = float(recipe.get("gradient_clip", 5.0))
        self.opt = torch.optim.AdamW(self.model.parameters(),
                                     lr=float(recipe["peak_lr"]),
                                     weight_decay=float(recipe["weight_decay"]))
        self.n_total = int(sum(p.numel() for p in self.model.parameters()))
        self.ledger = {"total": self.n_total}

    def _batch(self, rows_local: np.ndarray):
        from torch_geometric.data import Batch

        rows = self.allowed[np.asarray(rows_local, np.int64)]
        return Batch.from_data_list([self.graphs[int(r)] for r in rows.tolist()]).to(self.device)

    def step(self, rows_local: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = self._batch(rows_local)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.model(b)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        return float(loss.detach()), float(gn)

    @torch.no_grad()
    def predict(self, rows_local: np.ndarray, batch: int = 256) -> np.ndarray:
        self.model.eval()
        rows_local = np.asarray(rows_local, np.int64)
        out = np.empty(rows_local.size, np.float64)
        for s in range(0, rows_local.size, batch):
            part = rows_local[s:s + batch]
            out[s:s + part.size] = self.model(self._batch(part)).cpu().numpy()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd):
        self.model.load_state_dict({k: v for k, v in sd.items()})


class R2ArmLscf:
    kind = "r2"

    def __init__(self, model: M.R2Scalar, bundle, structs, device: str,
                 recipe: Mapping[str, Any]) -> None:
        self.model = model.to(device)
        self.bundle = bundle
        self.structs = structs
        self.device = device
        self.clip = float(recipe.get("gradient_clip", 5.0))
        self.opt = torch.optim.AdamW(self.model.parameters(),
                                     lr=float(recipe["peak_lr"]),
                                     weight_decay=float(recipe["weight_decay"]))
        self.n_total = int(sum(p.numel() for p in self.model.parameters()))
        self.ledger = self.model.parameter_ledger()

    def _batch(self, rows_local: np.ndarray):
        import spba_r2

        rows = L.allowed_rows()[np.asarray(rows_local, np.int64)]
        return spba_r2._collate(rows, self.structs, self.bundle["raw"], self.device)

    def step(self, rows_local: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = self._batch(rows_local)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.model(b)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        return float(loss.detach()), float(gn)

    @torch.no_grad()
    def predict(self, rows_local: np.ndarray, batch: int = 256) -> np.ndarray:
        self.model.eval()
        rows_local = np.asarray(rows_local, np.int64)
        out = np.empty(rows_local.size, np.float64)
        for s in range(0, rows_local.size, batch):
            part = rows_local[s:s + batch]
            out[s:s + part.size] = self.model(self._batch(part)).cpu().numpy()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd):
        self.model.load_state_dict({k: v for k, v in sd.items()})


# ---------------------------------------------------------------------------
# unified loop
# ---------------------------------------------------------------------------


def lr_at(step: int, warmup: int, total: int, peak: float, minimum: float) -> float:
    if warmup > 0 and step < warmup:
        return float(peak) * (step + 1) / float(warmup)
    p = (step - warmup) / max(1, total - warmup)
    p = min(1.0, max(0.0, p))
    return float(minimum) + 0.5 * (float(peak) - float(minimum)) * (1.0 + math.cos(math.pi * p))


def indices_of(rows_all: np.ndarray) -> dict[str, np.ndarray]:
    pos = {int(r): i for i, r in enumerate(rows_all.tolist())}
    return {s: np.asarray([pos[int(r)] for r in C.rows()[s].tolist()], np.int64)
            for s in ("fit", "check", "train", "valid")}


def evaluate(arm, rows_all: np.ndarray) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    idx = indices_of(rows_all)
    mu, sd = L.target_scaler()
    pred = arm.predict(np.arange(rows_all.size)) * sd + mu
    y = L.labels()
    out = {}
    for s in ("fit", "check", "train", "valid"):
        out[s] = C.point_metrics(y[C.rows()[s]], pred[idx[s]])
    return pred, out


def train(arm, tag: str, rows_all: np.ndarray, recipe: Mapping[str, Any],
          epochs: int | None = None, info: Mapping[str, Any] | None = None,
          save: bool = True, eval_every: int = 1) -> dict[str, Any]:
    rc = dict(recipe)
    epochs = int(rc["epochs"] if epochs is None else epochs)
    idx = indices_of(rows_all)
    fit_local = idx["fit"]
    y = L.labels()
    mu, sd = L.target_scaler()
    yz_full = (y - mu) / sd
    n_fit = int(fit_local.size)
    steps_per_epoch = int(math.ceil(n_fit / int(rc["batch_molecules"])))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(rc.get("warmup_epochs", 0)) * steps_per_epoch
    constant = str(rc.get("scheduler", "cosine")).lower() in ("none", "constant")
    rng = np.random.default_rng(L.SEED + 101)
    orders = [rng.permutation(n_fit) for _ in range(epochs)]
    if epochs == 0:
        orders = []
    init_hash = M.state_hash(arm.model)
    t0 = time.perf_counter()
    curve, best, final_state = [], None, None
    step = 0
    grad_first = None
    for epoch in range(1, epochs + 1):
        order = orders[epoch - 1]
        tot, seen, gns = 0.0, 0, []
        for start in range(0, n_fit, int(rc["batch_molecules"])):
            sel = order[start:start + int(rc["batch_molecules"])]
            if constant:
                lr = float(rc.get("lr", rc.get("peak_lr", 1e-3)))
            else:
                lr = lr_at(step, warmup_steps, total_steps, float(rc["peak_lr"]),
                           float(rc["min_lr"]))
            loss, gn = arm.step(fit_local[sel], yz_full[C.rows()["fit"][sel]], lr)
            tot += loss * sel.size
            seen += sel.size
            gns.append(gn)
            if grad_first is None:
                grad_first = gn
            step += 1
        row = {"epoch": epoch, "fit_loss": tot / seen,
               "grad_norm_mean": float(np.mean(gns)), "grad_norm_max": float(np.max(gns)),
               "lr": (float(rc.get("lr", rc.get("peak_lr", 1e-3))) if constant else
                      lr_at(max(0, step - 1), warmup_steps, total_steps,
                            float(rc["peak_lr"]), float(rc["min_lr"])))}
        if epoch % eval_every == 0 or epoch == epochs:
            _, em = evaluate(arm, rows_all)
            for s in ("fit", "check", "train", "valid"):
                row[f"{s}_rmse"] = em[s]["rmse"]
                row[f"{s}_mae"] = em[s]["mae"]
            if row["valid_rmse"] < (best["valid_rmse"] if best else float("inf")) - 1e-12:
                best = {"epoch": epoch, "valid_rmse": float(row["valid_rmse"]),
                        "state": arm.state()}
        final_state = arm.state()
        curve.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            extra = (f"check={row.get('check_rmse', float('nan')):.4f} "
                     f"valid={row.get('valid_rmse', float('nan')):.4f}")
            print(f"[{tag}] ep{epoch:03d} fit={row.get('fit_rmse', float('nan')):.4f} "
                  f"{extra} best={best['valid_rmse'] if best else float('nan'):.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    seconds = time.perf_counter() - t0
    if best is None:  # no valid selection possible (e.g. debug run)
        best = {"epoch": epoch, "valid_rmse": float("nan"), "state": final_state}
    arm.load(best["state"])
    pred_best, metrics_best = evaluate(arm, rows_all)
    arm.load(final_state)
    pred_final, metrics_final = evaluate(arm, rows_all)

    out_dir = L.RUNS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger = getattr(arm, "ledger", {"total": getattr(arm, "n_total", 0)})
    if save:
        torch.save({"tag": tag, "state_dict": best["state"], "best_epoch": best["epoch"],
                    "recipe": rc, "info": dict(info or {})}, out_dir / "best.pt")
        torch.save({"tag": tag, "state_dict": final_state, "epoch": epochs,
                    "recipe": rc, "info": dict(info or {})}, out_dir / "final.pt")
    C.write_csv(out_dir / "curve.csv", curve)
    np.savez_compressed(out_dir / "predictions.npz",
                        row_id=rows_all, pred_best=pred_best, pred_final=pred_final,
                        **{f"rows_{s}": C.rows()[s] for s in ("fit", "check", "train", "valid")},
                        **{f"best_{s}": pred_best[idx[s]] for s in idx},
                        **{f"final_{s}": pred_final[idx[s]] for s in idx},
                        best_epoch=np.asarray(best["epoch"]))
    np.savez_compressed(out_dir / "scaler.npz", mean=np.asarray(mu), std=np.asarray(sd))
    report = {
        "round_id": L.ROUND_ID, "tag": tag, "recipe": rc, "seed": L.SEED,
        "epochs": epochs, "steps_per_epoch": steps_per_epoch, "n_fit": n_fit,
        "n_predict_rows": int(rows_all.size),
        "active_parameters": int(ledger.get("total", 0)),
        "total_parameters": int(ledger.get("total", 0)),
        "parameter_ledger": ledger,
        "init_state_sha256": init_hash,
        "first_step_grad_norm": grad_first,
        "best_epoch": int(best["epoch"]),
        "seconds": seconds, "gpu_hours": seconds / 3600.0,
        "device": getattr(arm, "device", "cpu"),
        "environment": L.environment(), "git": L.git_state(),
        "metrics_best": metrics_best, "metrics_final": metrics_final,
        "info": dict(info or {}),
        "evidence": {"fit": "D_fit (training rows)", "check": "D_check (held out)",
                     "train": "Official Train (contains D_check)",
                     "valid": "Official Valid (checkpoint selection)",
                     "test": "NOT READ"},
        "checkpoint": L.rel(out_dir / "best.pt"),
        "checkpoint_sha256": L.sha256_file(out_dir / "best.pt") if save else None,
        "predictions": L.rel(out_dir / "predictions.npz"),
    }
    L.write_json(out_dir / "report.json", report)
    print(f"[{tag}] done best_epoch={best['epoch']} "
          f"check={metrics_best['check']['rmse']:.4f} "
          f"valid={metrics_best['valid']['rmse']:.4f} sec={seconds:.0f}", flush=True)
    return report
