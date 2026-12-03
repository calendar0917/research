"""Source training and new-structure adaptation loops (sections 8 and 9-12)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

import rspl_adapt as A
import rspl_common as C
import rspl_data as D
import rspl_model as M


# ---------------------------------------------------------------------------
# learning-rate schedule
# ---------------------------------------------------------------------------


def lr_at(step: int, total_steps: int, warmup_steps: int) -> float:
    """Per-step linear warmup (5 epochs, from 0 to peak) then step-wise cosine to min_lr."""
    step = int(step)
    if warmup_steps > 0 and step < warmup_steps:
        return float(C.PEAK_LR * (step + 1) / warmup_steps)
    span = max(1, total_steps - warmup_steps)
    t = min(1.0, max(0.0, (step - warmup_steps) / span))
    return float(C.MIN_LR + 0.5 * (C.PEAK_LR - C.MIN_LR) * (1.0 + math.cos(math.pi * t)))


# ---------------------------------------------------------------------------
# generic table of graphs (real split or synthetic set)
# ---------------------------------------------------------------------------


@dataclass
class Table:
    name: str
    graphs: list[D.Graph]
    labels: np.ndarray
    atom_dims: tuple[int, ...]
    bond_dims: tuple[int, ...]
    row_ids: np.ndarray | None = None
    scaffolds: list[str] | None = None
    _bindings: dict[str, list[D.Bindings]] = field(default_factory=dict, repr=False)
    _views: dict[tuple, A.FamilyView] = field(default_factory=dict, repr=False)

    def bindings(self, candidate: str) -> list[D.Bindings]:
        if candidate not in self._bindings:
            C.log(f"{self.name}: enumerating bindings for {candidate} over {len(self.graphs)} graphs")
            self._bindings[candidate] = [D.build_bindings(g, candidate) for g in self.graphs]
        return self._bindings[candidate]

    def batch(self, candidate: str, rows: Sequence[int], device=None) -> dict[str, Any]:
        rows = np.asarray(rows, dtype=np.int64)
        b = self.bindings(candidate)
        return D.build_batch([self.graphs[i] for i in rows], [b[i] for i in rows],
                             self.atom_dims, self.bond_dims, device=device)

    def view(self, candidate: str, template: str, rows: Sequence[int], device=None,
             key: Sequence[int] | None = None) -> A.FamilyView:
        cache_key = (candidate, template, tuple(int(i) for i in rows), str(device),
                     None if key is None else tuple(int(x) for x in key))
        if cache_key not in self._views:
            self._views[cache_key] = A.FamilyView(
                [self.graphs[i] for i in rows], candidate, template, self.atom_dims, self.bond_dims,
                device=device, key=key,
                row_ids=[int(self.row_ids[i]) if self.row_ids is not None else i for i in rows])
        return self._views[cache_key]


def subset(table: Table, rows: Sequence[int], name: str) -> Table:
    rows = np.asarray(rows, dtype=np.int64)
    return Table(
        name=name,
        graphs=[table.graphs[i] for i in rows],
        labels=np.asarray(table.labels)[rows],
        atom_dims=table.atom_dims,
        bond_dims=table.bond_dims,
        row_ids=None if table.row_ids is None else np.asarray(table.row_ids)[rows],
        scaffolds=None if table.scaffolds is None else [table.scaffolds[i] for i in rows],
    )


# ---------------------------------------------------------------------------
# prediction / evaluation
# ---------------------------------------------------------------------------


def _to_device(batch: Mapping[str, Any], device) -> dict[str, Any]:
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}


def predict(model: M.ProgramModel, table: Table, candidate: str, rows: Sequence[int],
            device=None, batch_size: int | None = None) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    model.eval()
    out: list[np.ndarray] = []
    size = int(batch_size or C.EVAL_BATCH_SIZE)
    with torch.no_grad():
        for start in range(0, rows.size, size):
            chunk = rows[start:start + size]
            batch = _to_device(table.batch(candidate, chunk), device)
            out.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, np.float64)


def evaluate_table(model: M.ProgramModel, table: Table, candidate: str, rows: Sequence[int],
                   device=None, scaler: Mapping[str, float] | None = None) -> dict[str, Any]:
    rows = np.asarray(rows, dtype=np.int64)
    pred_std = predict(model, table, candidate, rows, device)
    y = np.asarray(table.labels, dtype=np.float64)[rows]
    if scaler is None:
        pred_raw = pred_std
    else:
        pred_raw = pred_std * float(scaler["std"]) + float(scaler["mean"])
    return {
        "rows": rows,
        "pred_std": pred_std,
        "pred_raw": pred_raw,
        "y_raw": y,
        "rmse_raw": C.rmse(pred_raw, y),
        "mae_raw": C.mae(pred_raw, y),
    }


# ---------------------------------------------------------------------------
# source training
# ---------------------------------------------------------------------------


def target_scaler(labels: np.ndarray) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.float64)
    return {"mean": float(y.mean()), "std": float(y.std(ddof=0)), "n": int(y.size)}


def save_checkpoint(path, model: nn.Module, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, tmp)
    tmp.replace(path)


def load_checkpoint(path, map_location="cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def train_source(*, table_fit: Table, table_dev: Table, candidate: str, device,
                 epochs: int, out_dir, seed: int = C.SEED, log_every: int = 20,
                 save: bool = True, flat: bool = False, eval_train: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = M.build_model(atom_input_dim(table_fit), bond_input_dim(table_fit), candidate, seed,
                          flat=flat).to(device)
    init = M.init_report(model)
    scaler = target_scaler(table_fit.labels)
    y_std = (np.asarray(table_fit.labels, dtype=np.float64) - scaler["mean"]) / scaler["std"]
    fit_rows = np.arange(len(table_fit.graphs), dtype=np.int64)
    dev_rows = np.arange(len(table_dev.graphs), dtype=np.int64)
    spe = int(math.ceil(len(fit_rows) / C.BATCH_SIZE))
    total_steps = int(epochs) * spe
    warmup_steps = int(C.WARMUP_EPOCHS) * spe
    plan = {
        "candidate": candidate,
        "epochs": int(epochs),
        "batch_size": C.BATCH_SIZE,
        "steps_per_epoch": spe,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "peak_lr": C.PEAK_LR,
        "min_lr": C.MIN_LR,
        "weight_decay": C.WEIGHT_DECAY,
        "grad_clip": C.GRAD_CLIP,
        "betas": list(C.ADAM_BETAS),
        "eps": C.ADAM_EPS,
        "schedule": "linear warmup (5 epochs) then step-wise cosine",
        "selection": "strict minimum SourceDev raw RMSE, ties to the earlier epoch",
    }
    signature = C.sha256_json({
        "round": C.ROUND_ID, "phase": table_fit.name, "plan": plan, "init": init,
        "scaler": scaler, "labels_fit": C.sha256_array(np.asarray(table_fit.labels)),
        "code": C.code_hashes(), "git": C.git_state(),
    })
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR, betas=C.ADAM_BETAS,
                                  eps=C.ADAM_EPS, weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    curves: list[dict[str, Any]] = []
    best = {"dev_rmse_raw": float("inf"), "epoch": None}
    best_state = None
    t0 = time.perf_counter()
    grad_max = 0.0
    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = rng.permutation(fit_rows)
        t_epoch = time.perf_counter()
        step_loss = []
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = _to_device(table_fit.batch(candidate, chunk), device)
            y = torch.as_tensor(y_std[chunk], dtype=torch.float32, device=device)
            step_index = (epoch - 1) * spe + int(start // C.BATCH_SIZE)
            optimizer.param_groups[0]["lr"] = lr_at(step_index, total_steps, warmup_steps)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = torch.nn.functional.mse_loss(pred, y)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            step_loss.append(float(loss.item()))
            if not torch.isfinite(pred).all() or not math.isfinite(float(loss.item())):
                raise RuntimeError(f"{candidate}: non-finite training value at epoch {epoch}")
        dev = evaluate_table(model, table_dev, candidate, dev_rows, device, scaler)
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_mse_std": float(np.mean(step_loss)),
            "dev_rmse_raw": dev["rmse_raw"],
            "dev_mae_raw": dev["mae_raw"],
            "grad_norm_max": float(grad_max),
            "epoch_seconds": time.perf_counter() - t_epoch,
            "cumulative_seconds": time.perf_counter() - t0,
        }
        curves.append(row)
        if row["dev_rmse_raw"] < best["dev_rmse_raw"]:
            best = {"dev_rmse_raw": row["dev_rmse_raw"], "epoch": epoch}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if save:
                save_checkpoint(out_dir / "checkpoint_best_dev.pt", model, {
                    "candidate": candidate, "seed": seed, "epoch": epoch, "signature": signature,
                    "dev_rmse_raw": row["dev_rmse_raw"], "scaler": scaler,
                })
                _write_preds(out_dir / "best_dev_predictions.npz", table_dev, dev)
        if log_every and epoch % log_every == 0:
            C.log(f"{table_fit.name}/{candidate}: epoch {epoch} dev {row['dev_rmse_raw']:.6f} "
                  f"lr {row['lr']:.2e} {row['epoch_seconds']:.2f}s")
        if not math.isfinite(row["dev_rmse_raw"]):
            raise RuntimeError(f"{candidate}: non-finite dev RMSE")
    elapsed = time.perf_counter() - t0
    best_epoch = int(best["epoch"])
    # final checkpoint and aligned predictions
    final_dev = evaluate_table(model, table_dev, candidate, dev_rows, device, scaler)
    train_metrics: dict[str, Any] = {}
    if eval_train:
        train_final = evaluate_table(model, table_fit, candidate, fit_rows, device, scaler)
        train_metrics["final_rmse_raw"] = train_final["rmse_raw"]
        if best_state is not None:
            best_model = M.build_model(atom_input_dim(table_fit), bond_input_dim(table_fit), candidate, seed,
                                       flat=flat).to(device)
            best_model.load_state_dict(best_state)
            train_best = evaluate_table(best_model, table_fit, candidate, fit_rows, device, scaler)
            train_metrics["best_rmse_raw"] = train_best["rmse_raw"]
            train_metrics["best_epoch"] = best_epoch
    if save:
        save_checkpoint(out_dir / "checkpoint_final.pt", model, {
            "candidate": candidate, "seed": seed, "epoch": int(epochs), "signature": signature, "scaler": scaler,
        })
        _write_preds(out_dir / "final_predictions.npz", table_dev, final_dev)
        _write_curve(out_dir / "curve.csv", curves)
    best_row = curves[best_epoch - 1]
    summary = {
        "table": table_fit.name,
        "candidate": candidate,
        "seed": int(seed),
        "signature": signature,
        "plan": plan,
        "scaler": scaler,
        "init": init,
        "parameters": M.parameter_report(model),
        "curves": curves,
        "best": {"epoch": best_epoch, "dev_rmse_raw": float(best_row["dev_rmse_raw"]),
                 "dev_mae_raw": float(best_row["dev_mae_raw"])},
        "final": {"epoch": int(epochs), "dev_rmse_raw": float(curves[-1]["dev_rmse_raw"]),
                  "dev_mae_raw": float(curves[-1]["dev_mae_raw"])},
        "last20_dev_rmse_raw": float(np.mean([r["dev_rmse_raw"] for r in curves[-20:]])),
        "train": train_metrics,
        "train_seconds": elapsed,
        "gpu_hours": elapsed / 3600.0,
        "best_state_sha256": C.sha256_state(best_state) if best_state is not None else None,
        "device": str(device),
        "environment": C.environment(),
        "git": C.git_state(),
        "finished_at": C.utcnow(),
        "test_accessed": False,
        "fit_labels_sha256": C.sha256_array(np.asarray(table_fit.labels)),
        "dev_labels_sha256": C.sha256_array(np.asarray(table_dev.labels)),
    }
    C.write_json(out_dir / "trajectory.json", summary)
    return summary


def atom_input_dim(table: Table) -> int:
    numeric = int(table.graphs[0].atom_num.shape[1]) if table.graphs else 0
    return int(sum(table.atom_dims)) + numeric


def bond_input_dim(table: Table) -> int:
    return int(sum(table.bond_dims))


def _write_preds(path, table: Table, out: Mapping[str, Any]) -> None:
    payload = {
        "row_id": np.asarray((table.row_ids if table.row_ids is not None else np.arange(len(table.graphs)))[out["rows"]], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
    }
    C.atomic_write_npz(path, payload)


def _write_curve(path, curves: Sequence[Mapping[str, Any]]) -> None:
    if not curves:
        return
    keys = list(curves[0].keys())
    lines = [",".join(keys)] + [",".join(str(row[k]) for k in keys) for row in curves]
    C.atomic_write_text(path, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# adaptation (section 6 and 7)
# ---------------------------------------------------------------------------


def run_adaptation(*, model: M.ProgramModel, candidate: str, template: str, key: Sequence[int],
                   support: Table, support_rows: Sequence[int], query: Table, query_rows: Sequence[int],
                   method: str, k: int, scaler: Mapping[str, float], device,
                   steps: int = C.ADAPT_STEPS, seed: int = C.SEED,
                   collect: bool = True) -> dict[str, Any]:
    if method not in C.METHODS:
        raise ValueError(f"unknown method {method!r}")
    A.freeze_source(model)
    frozen_before = C.sha256_state(model.state_dict())
    support_rows = np.asarray(support_rows, dtype=np.int64)[: int(k)]
    query_rows = np.asarray(query_rows, dtype=np.int64)
    if k == 0:
        support_pred = np.zeros(0, np.float64)
        query_pred = predict_view_raw(model, query, candidate, template, query_rows, device, key=key)
        return {
            "method": method, "k": 0, "candidate": candidate, "template": template,
            "trainable_parameters": 0, "support_pred_std": support_pred, "query_pred_std": query_pred,
            "loss_curve": [], "seconds": 0.0, "frozen_before": frozen_before, "frozen_after": frozen_before,
            "adapter_state_sha256": None, "fresh_state_sha256": None, "updates": 0,
        }

    view = support.view(candidate, template, support_rows, device, key=key)
    state = view.source_state(model)
    adapt = A.build_adaptation(method, device=device, seed=seed)
    optimizer = torch.optim.AdamW(list(adapt.parameters()), lr=C.ADAPT_LR, betas=C.ADAM_BETAS,
                                  eps=C.ADAM_EPS, weight_decay=C.ADAPT_WEIGHT_DECAY)
    y_support = np.asarray(support.labels, dtype=np.float64)[support_rows]
    y_std = (y_support - float(scaler["mean"])) / float(scaler["std"])
    y_tensor = torch.as_tensor(y_std, dtype=torch.float32, device=device)
    loss_curve: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    model.eval()
    for step in range(1, int(steps) + 1):
        optimizer.zero_grad(set_to_none=True)
        w_module = adapt.fresh.w if adapt.fresh is not None else model.w
        b_module = adapt.fresh.b if adapt.fresh is not None else model.b
        slots = A.build_slots(view, state, method, w_module=w_module, b_module=b_module, model=model)
        delta = A.adapter_delta(view, adapt.adapter, slots)
        pred = model.head(view.batch, state, delta)
        loss = torch.nn.functional.mse_loss(pred, y_tensor)
        loss.backward()
        params = [p for p in adapt.parameters() if p.requires_grad]
        gn = float(torch.nn.utils.clip_grad_norm_(params, C.ADAPT_GRAD_CLIP))
        optimizer.step()
        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"{method}/{k}: non-finite adaptation loss at step {step}")
        if collect and (step % 10 == 0 or step == 1 or step == int(steps)):
            with torch.no_grad():
                raw = pred.detach().cpu().numpy().astype(np.float64) * float(scaler["std"]) + float(scaler["mean"])
            loss_curve.append({
                "step": step, "loss_std": float(loss.item()), "grad_norm": gn,
                "support_rmse_raw": C.rmse(raw, y_support),
            })
    seconds = time.perf_counter() - t0
    query_pred = predict_view_raw(model, query, candidate, template, query_rows, device, key=key,
                                  adapter=adapt.adapter, method=method, fresh=adapt.fresh)
    with torch.no_grad():
        slots = A.build_slots(view, state, method,
                              w_module=adapt.fresh.w if adapt.fresh else model.w,
                              b_module=adapt.fresh.b if adapt.fresh else model.b, model=model)
        delta = A.adapter_delta(view, adapt.adapter, slots)
        support_pred_t = model.head(view.batch, state, delta)
        support_pred = support_pred_t.detach().cpu().numpy().astype(np.float64)
    frozen_after = C.sha256_state(model.state_dict())
    if frozen_before != frozen_after:
        raise RuntimeError(f"{method}: source model parameters changed during adaptation")
    return {
        "method": method,
        "k": int(k),
        "candidate": candidate,
        "template": template,
        "trainable_parameters": adapt.trainable_parameters(),
        "adapter_parameters": adapt.adapter.trainable_parameters(),
        "fresh_parameters": adapt.fresh.trainable_parameters() if adapt.fresh is not None else 0,
        "support_pred_std": support_pred,
        "query_pred_std": query_pred,
        "loss_curve": loss_curve,
        "seconds": seconds,
        "frozen_before": frozen_before,
        "frozen_after": frozen_after,
        "adapter_state_sha256": C.sha256_state(adapt.adapter.state_dict()),
        "fresh_state_sha256": C.sha256_state(adapt.fresh.state_dict()) if adapt.fresh is not None else None,
        "adapter_state": adapt.adapter.state_dict(),
        "fresh_state": adapt.fresh.state_dict() if adapt.fresh is not None else None,
        "updates": int(steps),
        "support_rows": support_rows.tolist(),
        "query_rows": query_rows.tolist(),
    }


def predict_view_raw(model: M.ProgramModel, table: Table, candidate: str, template: str,
                     rows: Sequence[int], device, adapter: A.StructuralAdapter | None = None,
                     method: str = "REUSE", fresh: M.FreshProgram | None = None,
                     key: Sequence[int] | None = None) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    out: list[np.ndarray] = []
    for start in range(0, rows.size, C.EVAL_BATCH_SIZE):
        chunk = rows[start:start + C.EVAL_BATCH_SIZE]
        view = table.view(candidate, template, chunk, device, key=key)
        pred = A.predict_view(model, view, adapter=adapter, method=method, fresh=fresh)
        out.append(pred)
    return np.concatenate(out) if out else np.zeros(0, np.float64)


def adaptation_metrics(pred_std: np.ndarray, labels_raw: np.ndarray, scaler: Mapping[str, float]) -> dict[str, float]:
    pred_raw = np.asarray(pred_std, dtype=np.float64) * float(scaler["std"]) + float(scaler["mean"])
    y = np.asarray(labels_raw, dtype=np.float64)
    return {"rmse_raw": C.rmse(pred_raw, y), "mae_raw": C.mae(pred_raw, y),
            "pred_raw": pred_raw, "y_raw": y}
