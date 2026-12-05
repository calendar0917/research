"""Training / evaluation on the cached q representation (frozen NLRE recipe)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import scg_common as C
import scg_assets as A
import scg_model as M


CURVE_KEYS = ["epoch", "global_step", "lr", "train_rmse_raw", "dev_rmse_raw",
              "train_mae_raw", "dev_mae_raw", "train_seconds", "eval_seconds",
              "epoch_seconds", "grad_norm_max", "train_loss", "finite"]


class QData:
    """Per-atom q plus graph labels for one split (load once per run)."""

    def __init__(self, split: str, q: np.ndarray, *, valid: bool = False) -> None:
        self.split = split
        self.valid = valid
        if valid:
            with np.load(C.DATA / "TR" / "valid_x.npz", allow_pickle=False) as handle:
                x = {k: np.asarray(handle[k]) for k in handle.files}
            n_valid = int(np.asarray(x["row_id"]).size)
            self.y_raw = np.zeros(n_valid, np.float32)
            self.y_std = self.y_raw.copy()
            self.is_fit = np.zeros(n_valid, bool)
        else:
            with np.load(C.DATA / split / "x.npz", allow_pickle=False) as handle:
                x = {k: np.asarray(handle[k]) for k in handle.files}
            self.y_raw = x["y_raw"].astype(np.float32)
            self.y_std = x["y_std"].astype(np.float32)
            self.is_fit = x["is_fit"].astype(bool)
        self.q = np.ascontiguousarray(q, dtype=np.float32)
        self.graph_atom_ptr = x["graph_atom_ptr"].astype(np.int64)
        self.n_atoms = x["n_atoms"].astype(np.int64)
        self.row_id = x["row_id"].astype(np.int64)
        self.n_graphs = int(self.n_atoms.size)
        self.p = int(x["role_k"].size)
        self.fit_index = np.flatnonzero(self.is_fit) if not valid else np.zeros(0, np.int64)
        self.dev_index = np.flatnonzero(~self.is_fit) if not valid else np.arange(self.n_graphs)
        self.label_mean = float(self.y_raw[self.fit_index].mean()) if not valid else 0.0
        self.label_std = float(self.y_raw[self.fit_index].std(ddof=0)) if not valid else 1.0
        if valid:
            self.y_std = np.zeros(self.n_graphs, np.float32)

    def subset_fit(self, rows: np.ndarray) -> None:
        """Keep only the given Fit row ids as training rows (all labels seeable)."""
        keep = np.isin(self.row_id, np.asarray(rows, np.int64))
        self.is_fit = self.is_fit & keep
        self.fit_index = np.flatnonzero(self.is_fit)
        hidden = int(np.sum(~keep & ~np.isin(self.row_id, self.row_id[self.is_fit])))
        del hidden


def make_batch(data: QData, indices: Sequence[int], device,
               q_tensor: torch.Tensor) -> dict[str, Any]:
    idx = np.asarray(indices, np.int64)
    counts = data.n_atoms[idx]
    n_atoms_batch = int(counts.sum())
    atom_off = np.zeros(idx.size + 1, np.int64)
    atom_off[1:] = np.cumsum(counts)
    base0 = data.graph_atom_ptr[idx]
    lens = np.diff(data.graph_atom_ptr[idx[0]:idx[-1] + 1]) if idx.size else np.zeros(0)
    del lens
    atom_ids = np.concatenate([np.arange(int(base0[j]), int(base0[j] + counts[j]), dtype=np.int64)
                               for j in range(idx.size)]) if idx.size else np.zeros(0, np.int64)
    atom_graph = np.repeat(np.arange(idx.size, dtype=np.int64), counts)
    n = torch.as_tensor(counts.astype(np.float32), device=device)
    y = torch.as_tensor(data.y_std[idx], device=device).view(-1)
    q = q_tensor.index_select(0, torch.as_tensor(atom_ids, device=device))
    return {"q": q, "n": n, "y": y, "atom_graph": torch.as_tensor(atom_graph, device=device),
            "graph_index": idx}


def _pred_payload(out: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in out.items()
            if k in ("index", "row_id", "pred_std", "pred_raw", "y_raw", "resid")}


def predict(model, data: QData, indices: Sequence[int], device, *,
            batch_size: int = C.EVAL_BATCH_SIZE, labels: bool = True) -> dict[str, np.ndarray]:
    model.eval()
    order = np.asarray(indices, np.int64)
    preds = np.zeros(order.size, np.float64)
    q_tensor = torch.as_tensor(data.q, device=device)
    with torch.no_grad():
        for start in range(0, order.size, batch_size):
            chunk = order[start:start + batch_size]
            batch = make_batch(data, chunk, device, q_tensor)
            out = model(batch).detach().float().cpu().numpy().reshape(-1)
            preds[start:start + chunk.size] = out
    pred_raw = preds * data.label_std + data.label_mean
    y_raw = data.y_raw[order].astype(np.float64)
    resid = pred_raw - y_raw
    out = {"index": order, "row_id": data.row_id[order], "pred_std": preds,
           "pred_raw": pred_raw, "y_raw": y_raw, "resid": resid}
    if labels:
        out.update({"rmse_raw": float(np.sqrt(np.mean(resid ** 2))),
                    "mae_raw": float(np.mean(np.abs(resid)))})
    return out


def lr_at(step: int, n_train: int, epochs: int = C.EPOCHS) -> float:
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    total = int(epochs) * spe
    warm = int(C.WARMUP_EPOCHS) * spe
    if warm > 0 and step < warm:
        return C.PEAK_LR * (0.1 + 0.9 * float(step) / float(warm))
    start = step - warm if warm > 0 else step
    span = max(1, total - warm)
    progress = min(1.0, max(0.0, float(start) / float(span)))
    return C.MIN_LR + 0.5 * (C.PEAK_LR - C.MIN_LR) * (1.0 + np.cos(np.pi * progress))


def _save_checkpoint(path: Path, model, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": "sscg-checkpoint-v1", "model_state": model.state_dict(),
                **payload}, tmp)
    tmp.replace(path)


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_KEYS)
        writer.writeheader()
        for row in curve:
            writer.writerow({k: row.get(k, "") for k in CURVE_KEYS})
    tmp.replace(path)


def load_arm_q(split: str, transform: str, variant: str, *, valid: bool = False):
    return A.combined_q(split, transform, variant, valid=valid)


def train(*, split: str, transform: str, variant: str, mode: str,
          local_dropout: float, out_dir: Path, seed: int = C.SEED,
          use_v: bool = True,
          epochs: int = C.EPOCHS, early_stop: bool = True, stop_at: int | None = None,
          device=None, log_every: int = 40, save: bool = True,
          q_override: np.ndarray | None = None, arm_label: str | None = None,
          fit_rows: np.ndarray | None = None) -> dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    loaded = ({"q": q_override, "variant": variant, "transform": transform,
               "q_sha256": C.sha256_array(q_override)} if q_override is not None
              else load_arm_q(split, transform, variant))
    data = QData(split, loaded["q"])
    if fit_rows is not None:
        # fixed-structure OOF fold: only these Fit rows are labelled for training
        keep = np.isin(data.row_id, np.asarray(fit_rows, np.int64))
        data.is_fit = data.is_fit & keep
        data.fit_index = np.flatnonzero(data.is_fit)
        mean = float(data.y_raw[data.fit_index].mean())
        std = float(data.y_raw[data.fit_index].std(ddof=0))
        data.label_mean, data.label_std = mean, std
        data.y_std = ((data.y_raw.astype(np.float64) - mean) / std).astype(np.float32)

    model = M.build(local=mode, local_dropout=local_dropout, seed=seed, use_v=use_v)
    q_fit_sample = data.q[np.arange(0, int(data.graph_atom_ptr[data.fit_index[0]] + 4000))]
    calib = model.calibrate(q_fit_sample)
    model = model.to(device)
    params = M.parameter_report(model)
    init_hash = M.init_state_hash(model)
    probe = None
    with torch.no_grad():
        q_tensor = torch.as_tensor(data.q, device=device)
        probe_batch = make_batch(data, data.fit_index[:32], device, q_tensor)
        probe = model.activation_norms(probe_batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    fit_index = data.fit_index
    n_train = int(fit_index.size)
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    out_dir.mkdir(parents=True, exist_ok=True)
    label = arm_label or f"{variant}/{transform}/{mode}"
    C.log(f"{split} {label} s{seed}: {params['n_parameters']} params, "
          f"{n_train} Fit graphs, transform={transform}, local={mode}, "
          f"dropout={local_dropout}")
    rng = np.random.default_rng(int(seed))
    curve: list[dict[str, Any]] = []
    order_hashes: list[str] = []
    best = {"dev_rmse_raw": float("inf"), "epoch": None, "train_rmse_raw": None}
    bad = 0
    global_step = 0
    train_seconds = eval_seconds = 0.0
    stopped_early = False
    dev_index = data.dev_index if split != "TR" else np.zeros(0, np.int64)
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_train)
        order_hashes.append(C.sha256_array(order.astype(np.int64)))
        t_tr = time.perf_counter()
        grad_max = 0.0
        finite = True
        loss_sum = 0.0
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = fit_index[order[start:start + C.BATCH_SIZE]]
            batch = make_batch(data, chunk, device, q_tensor)
            lr = lr_at(global_step, n_train, int(epochs))
            optimizer.param_groups[0]["lr"] = lr
            global_step += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = F.mse_loss(pred, batch["y"].view(-1)) + model.penalty()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            loss_sum += float(loss.detach())
            if not torch.isfinite(pred).all() or not np.isfinite(float(loss)):
                finite = False
        train_seconds += time.perf_counter() - t_tr
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": global_step,
                                   "train_seconds": time.perf_counter() - t_tr,
                                   "train_loss": loss_sum / max(1, spe)}
        t_ev = time.perf_counter()
        fit_out = predict(model, data, fit_index, device)
        metrics["train_rmse_raw"] = fit_out["rmse_raw"]
        metrics["train_mae_raw"] = fit_out["mae_raw"]
        if dev_index.size:
            dev_out = predict(model, data, dev_index, device)
            metrics["dev_rmse_raw"] = dev_out["rmse_raw"]
            metrics["dev_mae_raw"] = dev_out["mae_raw"]
        else:
            metrics["dev_rmse_raw"] = float("nan")
            metrics["dev_mae_raw"] = float("nan")
        eval_seconds += time.perf_counter() - t_ev
        metrics["eval_seconds"] = time.perf_counter() - t_ev
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(metrics["train_rmse_raw"]))
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        curve.append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{label}: non-finite at epoch {epoch}")
        score = metrics["dev_rmse_raw"] if dev_index.size else metrics["train_rmse_raw"]
        if score < best["dev_rmse_raw"]:
            best = {"dev_rmse_raw": float(score), "epoch": int(epoch),
                    "train_rmse_raw": float(metrics["train_rmse_raw"])}
            bad = 0
            if save:
                _save_checkpoint(out_dir / "checkpoint_best.pt", model, {
                    "split": split, "transform": transform, "variant": variant,
                    "mode": mode, "seed": int(seed), "use_v": bool(use_v),
                    "local_dropout": float(local_dropout), "epoch": int(epoch),
                    "epochs_planned": int(epochs), "label": label,
                    "label_mean": data.label_mean, "label_std": data.label_std,
                    "init_state_sha256": init_hash, "params": params,
                    "calibration": calib})
                payload = {f"fit_{k}": v for k, v in _pred_payload(fit_out).items()}
                if dev_index.size:
                    payload.update({f"dev_{k}": v for k, v in _pred_payload(dev_out).items()})
                C.atomic_write_npz(out_dir / "best_predictions.npz", payload)
        else:
            bad += 1
        if early_stop and epoch >= C.MIN_EPOCHS and bad >= C.PATIENCE:
            stopped_early = True
            C.log(f"{label}: early stop at epoch {epoch} (best {best['epoch']})")
        if log_every and epoch % log_every == 0:
            C.log(f"{label} s{seed}: ep {epoch} train {metrics['train_rmse_raw']:.4f} "
                  f"dev {metrics['dev_rmse_raw']:.4f} {metrics['epoch_seconds']:.2f}s")
        if save and (epoch % 40 == 0 or epoch == int(epochs) or stopped_early):
            _write_curve(out_dir / "curve.csv", curve)
        if stopped_early:
            break
        if stop_at is not None and epoch >= int(stop_at):
            break
    elapsed = time.perf_counter() - t0
    if save:
        _save_checkpoint(out_dir / "checkpoint_final.pt", model, {
            "split": split, "transform": transform, "variant": variant,
            "mode": mode, "seed": int(seed), "use_v": bool(use_v),
            "local_dropout": float(local_dropout), "epoch": len(curve),
            "epochs_planned": int(epochs), "label": label,
            "label_mean": data.label_mean, "label_std": data.label_std,
            "init_state_sha256": init_hash, "params": params,
            "calibration": calib})
        final_fit = predict(model, data, fit_index, device)
        payload = {f"fit_{k}": v for k, v in _pred_payload(final_fit).items()}
        if dev_index.size:
            final_dev = predict(model, data, dev_index, device)
            payload.update({f"dev_{k}": v for k, v in _pred_payload(final_dev).items()})
        C.atomic_write_npz(out_dir / "final_predictions.npz", payload)
        _write_curve(out_dir / "curve.csv", curve)
    last = curve[-1]
    last20 = {key: float(np.mean([r[key] for r in curve[-20:]]))
              for key in ("train_rmse_raw", "dev_rmse_raw")}
    summary = {
        "schema": "sscg-run-v1", "round": C.ROUND_ID, "split": split,
        "transform": transform, "variant": variant, "local": mode,
        "local_dropout": float(local_dropout), "use_v": bool(use_v),
        "arm_label": label,
        "seed": int(seed), "dataset": C.DATASET, "parameters": params,
        "calibration": calib, "initial_activation_norms": probe,
        "init_state_sha256": init_hash,
        "q": {"q_sha256": loaded["q_sha256"],
              "q_rms": float(np.sqrt(np.mean(loaded["q"].astype(np.float64) ** 2)))},
        "data": {"fit_graphs": int(fit_index.size), "dev_graphs": int(dev_index.size),
                 "p_roles": int(data.p), "label_mean": data.label_mean,
                 "label_std": data.label_std,
                 "fit_rows_sha256": C.sha256_array(data.row_id[fit_index]),
                 "dev_rows_sha256": C.sha256_array(data.row_id[dev_index])
                 if dev_index.size else None,
                 "test_accessed": False, "official_valid_accessed": False},
        "recipe": {"epochs_planned": int(epochs), "batch_size": C.BATCH_SIZE,
                   "optimizer": "AdamW", "peak_lr": C.PEAK_LR, "min_lr": C.MIN_LR,
                   "weight_decay": C.WEIGHT_DECAY, "warmup_epochs": C.WARMUP_EPOCHS,
                   "grad_clip": C.GRAD_CLIP, "early_stop": bool(early_stop),
                   "min_epochs": C.MIN_EPOCHS, "patience": C.PATIENCE,
                   "stop_at": stop_at, "lr_horizon_epochs": int(epochs),
                   "batch_order": "numpy.default_rng(seed).permutation(n_fit) per epoch"},
        "status": "completed", "stopped_early": bool(stopped_early),
        "epochs_run": len(curve), "batch_order_sha256": C.sha256_json(order_hashes),
        "best": best,
        "final": {"epoch": int(last["epoch"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "dev_rmse_raw": float(last["dev_rmse_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"]),
                  "dev_mae_raw": float(last["dev_mae_raw"])},
        "last20": last20, "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds), "seconds_total": float(elapsed),
        "gpu_hours": float(elapsed / 3600.0), "device": str(device),
        "git": C.git_state(), "environment": C.environment(), "started_at": C.utcnow(),
    }
    if save:
        C.write_json(out_dir / "run.json", summary)
        C.write_json(out_dir / "trajectory.json", {**summary, "curve": curve})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--transform", required=True, choices=list(C.TRANSFORMS))
    parser.add_argument("--variant", required=True)
    parser.add_argument("--mode", default="nl", choices=["nl", "lin", "early"])
    parser.add_argument("--local-dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--stop-at", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=40)
    args = parser.parse_args()
    summary = train(split=args.split, transform=args.transform, variant=args.variant,
                    mode=args.mode, local_dropout=args.local_dropout,
                    out_dir=Path(args.out), seed=args.seed, epochs=args.epochs,
                    early_stop=not args.no_early_stop, stop_at=args.stop_at,
                    log_every=args.log_every)
    print(json.dumps({"arm": summary["arm_label"], "best": summary["best"],
                      "final": summary["final"], "gpu_hours": summary["gpu_hours"]},
                     indent=2))


if __name__ == "__main__":
    main()
