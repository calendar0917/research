"""Fixed CACHE-LEGACY training / replay on a q-only batch.

The reader, local map, loss, optimiser, batch order, seed, target scaling and
learning-rate schedule are the frozen CACHE-LEGACY ones.  The only code
difference from the previous round's trainer is that the unused padded
role-count gather is not materialised: the SHARED-NL arm consumes only ``q``.
A dedicated fidelity check re-trains the D0 CACHE-LEGACY arm to epoch 174 and
compares the state dict with the frozen checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import tg_common as C

import scg_train as SCT
import sp_train as SPT

CURVE_KEYS = ["epoch", "global_step", "lr", "train_loss", "train_rmse_raw",
              "dev_rmse_raw", "train_mae_raw", "dev_mae_raw", "epoch_seconds",
              "grad_norm_max", "finite", "pre_rms", "shared_rms", "w_rms",
              "heldout_rmse_raw"]


def _spec(**kwargs) -> dict[str, Any]:
    base = {"arm": C.ARM, "repr": C.REPR, "transform": C.TRANSFORM,
            "variant": "real", "init": C.INIT, "local_dropout": C.LOCAL_DROPOUT,
            "ridge": C.RIDGE, "seed": C.SEED}
    base.update(kwargs)
    return base


class QData:
    """Per-atom q plus graph labels; no dense role matrix."""

    def __init__(self, split: str, q: np.ndarray, *, train_rows: np.ndarray | None = None):
        x = C.load_x(split)
        self.split = split
        self.q = np.ascontiguousarray(q, dtype=np.float32)
        self.y_raw = np.asarray(x["y_raw"], np.float64)
        self.n_atoms = np.asarray(x["n_atoms"], np.int64)
        self.graph_atom_ptr = np.asarray(x["graph_atom_ptr"], np.int64)
        self.row_id = np.asarray(x["row_id"], np.int64)
        self.is_fit = np.asarray(x["is_fit"], bool)
        self.n_graphs = int(self.n_atoms.size)
        if train_rows is None:
            self.fit_index = np.flatnonzero(self.is_fit)
            self.heldout_index = np.zeros(0, np.int64)
        else:
            wanted = np.asarray(train_rows, np.int64)
            mask = np.isin(self.row_id, wanted) & self.is_fit
            if int(mask.sum()) != wanted.size:
                raise RuntimeError("train_rows are not all Fit rows")
            self.fit_index = np.flatnonzero(mask)
            self.heldout_index = np.flatnonzero(
                self.is_fit & ~np.isin(self.row_id, wanted))
        self.dev_index = np.flatnonzero(~self.is_fit)
        self.label_mean = float(self.y_raw[self.fit_index].mean())
        self.label_std = float(self.y_raw[self.fit_index].std(ddof=0))
        self.y_std = ((self.y_raw - self.label_mean) / self.label_std).astype(np.float32)


def make_batch(data: QData, indices: Sequence[int], device, q_tensor: torch.Tensor):
    idx = np.asarray(indices, np.int64)
    counts = data.n_atoms[idx]
    base0 = data.graph_atom_ptr[idx]
    atom_ids = np.concatenate(
        [np.arange(int(base0[j]), int(base0[j] + counts[j]), dtype=np.int64)
         for j in range(idx.size)]) if idx.size else np.zeros(0, np.int64)
    atom_graph = np.repeat(np.arange(idx.size, dtype=np.int64), counts)
    return {
        "q": q_tensor.index_select(0, torch.as_tensor(atom_ids, device=device)),
        "n": torch.as_tensor(counts.astype(np.float32), device=device),
        "y": torch.as_tensor(data.y_std[idx], device=device).view(-1),
        "atom_graph": torch.as_tensor(atom_graph, device=device),
        "graph_index": idx,
    }


def predict_q(model, data: QData, indices: Sequence[int], device,
              q_tensor: torch.Tensor, batch_size: int = C.SC.EVAL_BATCH_SIZE) -> dict[str, np.ndarray]:
    model.eval()
    order = np.asarray(indices, np.int64)
    preds = np.zeros(order.size, np.float64)
    with torch.no_grad():
        for start in range(0, order.size, batch_size):
            chunk = order[start:start + batch_size]
            batch = make_batch(data, chunk, device, q_tensor)
            preds[start:start + chunk.size] = (
                model(batch).detach().float().cpu().numpy().reshape(-1))
    pred_raw = preds * data.label_std + data.label_mean
    y_raw = data.y_raw[order].astype(np.float64)
    resid = pred_raw - y_raw
    return {"index": order, "row_id": data.row_id[order], "pred_std": preds,
            "pred_raw": pred_raw, "y_raw": y_raw, "resid": resid,
            "rmse_raw": float(np.sqrt(np.mean(resid ** 2))),
            "mae_raw": float(np.mean(np.abs(resid)))}


def _save_checkpoint(path: Path, model, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": "tgsd-checkpoint-v1", "model_state": model.state_dict(),
                **payload}, tmp)
    tmp.replace(path)


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    import csv

    with open(tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_KEYS)
        writer.writeheader()
        for row in curve:
            writer.writerow({k: row.get(k, "") for k in CURVE_KEYS})
    tmp.replace(path)


def _pred_payload(out: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in out.items()
            if k in ("index", "row_id", "pred_std", "pred_raw", "y_raw", "resid")}


def load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def build_from_spec(split: str, spec: Mapping[str, Any]):
    model, assets = SPT.build_arm(split, spec)
    return model, assets


def load_model_from_checkpoint(path: Path):
    ckpt = load_checkpoint(path)
    split = str(ckpt["split"])
    model, assets = build_from_spec(split, ckpt["spec"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt, assets


def train(*, split: str, name: str, out_dir: Path, q_override: np.ndarray | None = None,
          train_rows: np.ndarray | None = None, eval_rows: np.ndarray | None = None,
          select_on: str = "none", spec: Mapping[str, Any] | None = None,
          seed: int = C.SEED, epochs: int = C.EPOCHS, early_stop: bool = False,
          stop_at: int | None = None, device=None, log_every: int = 40,
          save: bool = True) -> dict[str, Any]:
    """Train one CACHE-LEGACY-shaped arm.

    ``select_on`` is ``"dev"`` for the Stage-2 arms (best Dev checkpoint) and
    ``"none"`` for fixed-epoch OOF folds (no checkpoint selection).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = _spec() if spec is None else dict(spec)
    t_start = time.perf_counter()
    model, assets = build_from_spec(split, spec)
    q = np.asarray(assets["q"] if q_override is None else q_override, np.float32)
    data = QData(split, q, train_rows=train_rows)
    if eval_rows is None:
        eval_rows = data.heldout_index if data.heldout_index.size else data.dev_index
    eval_rows = np.asarray(eval_rows, np.int64)
    model = model.to(device)
    params = SPT.M.parameter_report(model)
    init_hash = SPT.M.init_state_hash(model)
    q_tensor = torch.as_tensor(data.q, device=device)
    # The frozen trainer performs a train-mode probe before the optimiser; it
    # consumes one local-dropout RNG block.  Reproduce it for recipe fidelity.
    probe_batch = make_batch(data, data.fit_index[:32], device, q_tensor)
    probe = model.activation_norms(probe_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.SC.PEAK_LR,
                                  betas=tuple(C.SC.ADAM_BETAS), eps=C.SC.ADAM_EPS,
                                  weight_decay=C.SC.WEIGHT_DECAY)
    n_train = int(data.fit_index.size)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = f"{split}/{name}"
    C.log(f"{label} s{seed}: {params['n_parameters']} params, {n_train} train graphs, "
          f"{eval_rows.size} eval graphs, q_dim={data.q.shape[1]}, stop_at={stop_at}")
    rng = np.random.default_rng(int(seed))
    curve: list[dict[str, Any]] = []
    order_hashes: list[str] = []
    best = {"dev_rmse_raw": float("inf"), "epoch": None, "train_rmse_raw": None}
    bad = 0
    global_step = 0
    train_seconds = eval_seconds = 0.0
    for epoch in range(1, int(epochs) + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_train)
        order_hashes.append(C.sha256_array(order.astype(np.int64)))
        t_tr = time.perf_counter()
        grad_max = 0.0
        finite = True
        loss_sum = 0.0
        for start in range(0, order.size, C.SC.BATCH_SIZE):
            chunk = data.fit_index[order[start:start + C.SC.BATCH_SIZE]]
            batch = make_batch(data, chunk, device, q_tensor)
            lr = SCT.lr_at(global_step, n_train, int(epochs))
            optimizer.param_groups[0]["lr"] = lr
            global_step += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = F.mse_loss(pred, batch["y"].view(-1)) + model.penalty()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.SC.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            loss_sum += float(loss.detach())
            if not torch.isfinite(pred).all() or not np.isfinite(float(loss)):
                finite = False
        train_seconds += time.perf_counter() - t_tr
        metrics: dict[str, Any] = {
            "epoch": epoch, "global_step": global_step,
            "train_loss": loss_sum / max(1, int(np.ceil(n_train / C.SC.BATCH_SIZE))),
            "grad_norm_max": float(grad_max), "finite": bool(finite),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        if select_on == "dev" or (epoch % max(1, int(log_every)) == 0):
            t_ev = time.perf_counter()
            fit_out = predict_q(model, data, data.fit_index, device, q_tensor)
            metrics["train_rmse_raw"] = fit_out["rmse_raw"]
            metrics["train_mae_raw"] = fit_out["mae_raw"]
            ev_out = predict_q(model, data, eval_rows, device, q_tensor)
            if select_on == "dev":
                metrics["dev_rmse_raw"] = ev_out["rmse_raw"]
                metrics["dev_mae_raw"] = ev_out["mae_raw"]
            else:
                metrics["heldout_rmse_raw"] = ev_out["rmse_raw"]
            eval_seconds += time.perf_counter() - t_ev
            try:
                metrics.update(model.diagnostics(probe_batch))
            except Exception:  # noqa: BLE001
                pass
            if select_on == "dev":
                score = metrics["dev_rmse_raw"]
                if score < best["dev_rmse_raw"]:
                    best = {"dev_rmse_raw": float(score), "epoch": int(epoch),
                            "train_rmse_raw": float(metrics["train_rmse_raw"])}
                    bad = 0
                    if save:
                        _save_checkpoint(out_dir / "checkpoint_best.pt", model, {
                            "split": split, "spec": dict(spec), "seed": int(seed),
                            "epoch": int(epoch), "label": label,
                            "label_mean": data.label_mean, "label_std": data.label_std,
                            "init": assets["init"], "params": params,
                            "init_state_sha256": init_hash})
                        payload = {f"fit_{k}": v for k, v in _pred_payload(fit_out).items()}
                        payload.update({f"dev_{k}": v for k, v in _pred_payload(ev_out).items()})
                        C.SC.atomic_write_npz(out_dir / "best_predictions.npz", payload)
                else:
                    bad += 1
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        curve.append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{label}: non-finite at epoch {epoch}")
        if log_every and epoch % int(log_every) == 0:
            C.log(f"{label}: ep {epoch} loss {metrics['train_loss']:.4f} "
                  f"{(metrics.get('dev_rmse_raw') or metrics.get('heldout_rmse_raw') or float('nan')):.4f} "
                  f"{metrics['epoch_seconds']:.2f}s")
        if early_stop and epoch >= C.SC.MIN_EPOCHS and bad >= C.SC.PATIENCE:
            C.log(f"{label}: early stop at epoch {epoch} (best {best['epoch']})")
            break
        if stop_at is not None and epoch >= int(stop_at):
            break
    elapsed = time.perf_counter() - t_start
    # final predictions on the evaluation rows and the training rows
    final_out = predict_q(model, data, eval_rows, device, q_tensor)
    fit_final = predict_q(model, data, data.fit_index, device, q_tensor)
    if save:
        _save_checkpoint(out_dir / "checkpoint_final.pt", model, {
            "split": split, "spec": dict(spec), "seed": int(seed),
            "epoch": len(curve), "label": label,
            "label_mean": data.label_mean, "label_std": data.label_std,
            "init": assets["init"], "params": params,
            "init_state_sha256": init_hash})
        payload = {f"fit_{k}": v for k, v in _pred_payload(fit_final).items()}
        payload.update({f"eval_{k}": v for k, v in _pred_payload(final_out).items()})
        C.SC.atomic_write_npz(out_dir / "final_predictions.npz", payload)
        _write_curve(out_dir / "curve.csv", curve)
    summary = {
        "schema": "tgsd-run-v1", "round": C.ROUND_ID, "name": name,
        "split": split, "arm": spec["arm"], "repr": spec["repr"],
        "transform": spec["transform"], "variant": spec.get("variant", "real"),
        "init": spec["init"], "local_dropout": float(spec["local_dropout"]),
        "ridge": float(spec.get("ridge", 0.0)), "seed": int(seed),
        "select_on": select_on, "q_dim": int(data.q.shape[1]),
        "parameters": params, "init_detail": assets["init"],
        "initial_activation_norms": probe, "init_state_sha256": init_hash,
        "data": {
            "fit_graphs": int(data.fit_index.size),
            "heldout_graphs": int(data.heldout_index.size),
            "eval_graphs": int(eval_rows.size),
            "dev_graphs": int(data.dev_index.size),
            "label_mean": data.label_mean, "label_std": data.label_std,
            "fit_rows_sha256": C.sha256_array(data.row_id[data.fit_index]),
            "eval_rows_sha256": C.sha256_array(data.row_id[eval_rows]),
            "official_valid_accessed": False, "test_accessed": False,
        },
        "recipe": {
            "epochs_planned": int(epochs), "batch_size": C.SC.BATCH_SIZE,
            "optimizer": "AdamW", "peak_lr": C.SC.PEAK_LR,
            "min_lr": C.SC.MIN_LR, "weight_decay": C.SC.WEIGHT_DECAY,
            "warmup_epochs": C.SC.WARMUP_EPOCHS, "grad_clip": C.SC.GRAD_CLIP,
            "early_stop": bool(early_stop), "min_epochs": C.SC.MIN_EPOCHS,
            "patience": C.SC.PATIENCE, "stop_at": stop_at,
            "lr_horizon_epochs": float(epochs),
        },
        "status": "completed", "epochs_run": len(curve),
        "batch_order_sha256": C.sha256_json(order_hashes),
        "best": best,
        "final": {"epoch": int(curve[-1]["epoch"]),
                  "eval_rmse_raw": float(final_out["rmse_raw"]),
                  "eval_mae_raw": float(final_out["mae_raw"]),
                  "train_rmse_raw": float(fit_final["rmse_raw"])},
        "train_seconds": float(train_seconds), "eval_seconds": float(eval_seconds),
        "seconds_total": float(elapsed), "gpu_hours": float(elapsed / 3600.0),
        "device": str(device), "git": C.SC.git_state(), "environment": C.SC.environment(),
        "started_at": C.utcnow(),
    }
    if save:
        C.write_json(out_dir / "run.json", summary)
        C.write_json(out_dir / "trajectory.json", {**summary, "curve": curve})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(C.SPLITS))
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--stop-at", type=int, default=None)
    parser.add_argument("--select-on", default="none", choices=["none", "dev"])
    args = parser.parse_args()
    summary = train(split=args.split, name=args.name, out_dir=Path(args.out),
                    seed=args.seed, epochs=args.epochs, stop_at=args.stop_at,
                    select_on=args.select_on,
                    early_stop=args.select_on == "dev")
    print(json.dumps({"best": summary["best"], "final": summary["final"],
                      "gpu_hours": summary["gpu_hours"]}, indent=2))


if __name__ == "__main__":
    main()
