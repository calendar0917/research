"""One training run: frozen NLRE recipe, Dev-selected checkpoint.

The recipe is inherited unchanged from ``local_role_nonlinear_e2e_pilot_v0``:
AdamW, peak LR 1e-3, min LR 1e-5, weight decay 1e-5, betas (0.9, 0.999),
5 warmup epochs, cosine decay, gradient clip 5.0, MSE on the Fit-standardised
target, batch 128, FP32.  D0/D1 use Dev RMSE checkpoint selection with a
minimum of 80 epochs and patience 50; the final full-Train run uses a fixed
epoch count and never reads a Valid/Dev label.
"""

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

import rs_common as C
import rs_data as RD
import rs_model as M


CURVE_KEYS = ["epoch", "global_step", "lr", "train_rmse_raw", "dev_rmse_raw",
              "train_mae_raw", "dev_mae_raw", "train_seconds", "eval_seconds",
              "epoch_seconds", "grad_norm_max", "train_loss", "finite"]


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


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CURVE_KEYS)
        writer.writeheader()
        for row in curve:
            writer.writerow({key: row.get(key, "") for key in CURVE_KEYS})
    tmp.replace(path)


def _save_checkpoint(path: Path, model, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": "srsr-checkpoint-v1", "model_state": model.state_dict(),
                **payload}, tmp)
    tmp.replace(path)


def _pred_payload(out: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in out.items()
            if k in ("index", "row_id", "pred_std", "pred_raw", "y_raw", "resid")}


def scaffold_nested_subset(split: str, fit_rows: np.ndarray, scaffold: Mapping[int, str],
                           fraction: float, seed: int = C.BOOTSTRAP_SEED) -> np.ndarray:
    """Nested scaffold-group subset of Fit rows (25% subset of 50% of 100%)."""
    groups: dict[str, list[int]] = {}
    for rid in fit_rows.tolist():
        groups.setdefault(str(scaffold[int(rid)]), []).append(int(rid))
    names = sorted(groups)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(names))
    target = int(np.ceil(float(fraction) * fit_rows.size))
    chosen: list[int] = []
    for j in order.tolist():
        if len(chosen) >= target:
            break
        chosen.extend(groups[names[j]])
    out = np.sort(np.asarray(chosen, np.int64))
    if fraction >= 1.0:
        out = np.sort(fit_rows)
    return out


def build_model(arm: str, split: str, mode: str, seed: int = C.SEED,
                data: RD.SplitTensors | None = None) -> tuple[Any, dict[str, Any]]:
    base = C.DATA / split
    with np.load(base / f"{mode}_desc.npz", allow_pickle=False) as handle:
        desc = {k: np.asarray(handle[k]) for k in handle.files}
    with np.load(base / f"{mode}_x.npz", allow_pickle=False) as handle:
        df = np.asarray(handle["role_df_fit"])
    spec = M.spec_for(arm)
    basis = None
    if spec.get("gen") == "lin":
        basis = desc["xpca_basis"] if spec.get("basis") == "xpca" else desc["basis"]
    slot = {k: desc[f"slot_{k}"] for k in ("features", "owner", "counts")}
    model = M.build(arm, int(df.size), seed, basis=basis,
                    perm=desc["null_perm"].astype(np.int64), slot=slot, df=df)
    calib = model.calibrate() if hasattr(model, "calibrate") else {}
    return model, {"calibration": calib, "desc_q": int(desc["basis"].shape[1]),
                   "xpca_q": int(desc["xpca_basis"].shape[1])
                   if "xpca_basis" in desc else None}


def train(*, split: str, mode: str, arm: str, seed: int, out_dir: Path,
          fit_fraction: float = 1.0, epochs: int = C.EPOCHS,
          early_stop: bool = True, device=None, log_every: int = 20,
          save: bool = True, mode_label: str | None = None,
          stop_at: int | None = None) -> dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    meta = C.read_json(C.DATA / split / "meta.json")
    spec = M.spec_for(arm)
    transform = str(spec.get("transform", "raw"))
    variant = str(spec.get("variant", "real"))
    data = RD.load_split(split, mode, transform, variant=variant)
    # Fit subset (label-efficiency arms keep the full structural dictionary)
    if fit_fraction < 1.0:
        if split == "TR":
            raise RuntimeError("label efficiency is a D0/D1 experiment")
        scaffold = {int(k): str(v) for k, v in C.read_json(
            C.SPLIT_FILES[split])["scaffold_by_row"].items()}
        kept_ids = scaffold_nested_subset(split, np.asarray(
            C.read_json(C.SPLIT_FILES[split])[C.SPLIT_KEYS[split][0]], np.int64),
            scaffold, float(fit_fraction))
        used_ids = set(int(x) for x in kept_ids.tolist())
        fit_index = np.asarray([i for i in data.fit_index.tolist()
                                if int(data.row_id[i]) in used_ids], np.int64)
    else:
        fit_index = data.fit_index
    if fit_fraction < 1.0:
        # label isolation: unselected Fit labels are erased before any use
        keep = np.zeros(data.n_graphs, bool)
        keep[fit_index] = True
        keep[data.dev_index] = True
        data.y_raw = np.where(keep, data.y_raw, np.nan).astype(np.float32)
        if not np.isfinite(data.y_raw[fit_index]).all():
            raise RuntimeError("selected Fit label missing")
        hidden = int(np.sum(~keep & np.isfinite(data.y_raw)))
        if hidden:
            raise RuntimeError("unselected Fit labels still visible")
    y_fit = data.y_raw[fit_index].astype(np.float64)
    mean = float(y_fit.mean())
    std = float(y_fit.std(ddof=0))
    if not std > 0:
        raise RuntimeError("degenerate Fit target scale")
    data.y_std = ((data.y_raw.astype(np.float64) - mean) / std).astype(np.float32)

    model, extra = build_model(arm, split, mode, seed, data)
    model = model.to(device)
    params = M.parameter_report(model)
    init_hash = M.init_state_hash(model)
    probe = None
    with torch.no_grad():
        if hasattr(model, "activation_norms"):
            probe_batch = RD.make_batch(data, fit_index[:32], device)
            probe = model.activation_norms(probe_batch)
            del probe_batch
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    n_train = int(fit_index.size)
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    out_dir.mkdir(parents=True, exist_ok=True)
    C.log(f"{split}/{mode}/{arm} s{seed}: {params['n_parameters']} parameters "
          f"({n_train} Fit graphs, {spe} steps/epoch, transform={transform}, "
          f"gen={params.get('generator')}, out={params.get('out_dim')})")
    rng = np.random.default_rng(int(seed))
    curve: list[dict[str, Any]] = []
    order_hashes: list[str] = []
    best = {"dev_rmse_raw": float("inf"), "epoch": None, "train_rmse_raw": None}
    bad_epochs = 0
    global_step = 0
    train_seconds = eval_seconds = 0.0
    stopped_early = False
    t0 = time.perf_counter()
    dev_index = data.dev_index if split != "TR" else np.zeros(0, np.int64)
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
            batch = RD.make_batch(data, chunk, device)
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
        fit_out = RD.predict(model, data, fit_index, device, label_mean=mean,
                             label_std=std)
        metrics["train_rmse_raw"] = fit_out["rmse_raw"]
        metrics["train_mae_raw"] = fit_out["mae_raw"]
        if dev_index.size:
            dev_out = RD.predict(model, data, dev_index, device, label_mean=mean,
                                 label_std=std)
            metrics["dev_rmse_raw"] = dev_out["rmse_raw"]
            metrics["dev_mae_raw"] = dev_out["mae_raw"]
        else:
            metrics["dev_rmse_raw"] = float("nan")
            metrics["dev_mae_raw"] = float("nan")
        eval_seconds += time.perf_counter() - t_ev
        metrics["eval_seconds"] = time.perf_counter() - t_ev
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(
            metrics["train_rmse_raw"]))
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        curve.append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{arm}: non-finite value at epoch {epoch}")
        score = metrics["dev_rmse_raw"] if dev_index.size else metrics["train_rmse_raw"]
        if score < best["dev_rmse_raw"]:
            best = {"dev_rmse_raw": float(score), "epoch": int(epoch),
                    "train_rmse_raw": float(metrics["train_rmse_raw"])}
            bad_epochs = 0
            if save:
                _save_checkpoint(out_dir / "checkpoint_best.pt", model, {
                    "arm": arm, "split": split, "mode": mode, "seed": int(seed),
                    "epoch": int(epoch), "epochs_planned": int(epochs),
                    "fit_fraction": float(fit_fraction), "p": int(data.p),
                    "label_mean": mean, "label_std": std,
                    "init_state_sha256": init_hash,
                    "params": params})
                C.atomic_write_npz(out_dir / "best_predictions.npz", {
                    **{f"fit_{k}": v for k, v in _pred_payload(fit_out).items()},
                    **({f"dev_{k}": v for k, v in _pred_payload(dev_out).items()}
                       if dev_index.size else {})})
        else:
            bad_epochs += 1
        if early_stop and epoch >= C.MIN_EPOCHS and bad_epochs >= C.PATIENCE:
            stopped_early = True
            C.log(f"{arm}: early stop at epoch {epoch} (best {best['epoch']})")
        if log_every and epoch % log_every == 0:
            C.log(f"{arm} s{seed}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"dev {metrics['dev_rmse_raw']:.6f} lr {metrics['lr']:.2e} "
                  f"{metrics['epoch_seconds']:.2f}s")
        if epoch % 20 == 0 or epoch == int(epochs):
            if save:
                _write_curve(out_dir / "curve.csv", curve)
        if stopped_early:
            break
        if stop_at is not None and epoch >= int(stop_at):
            break
    elapsed = time.perf_counter() - t0
    if save:
        _save_checkpoint(out_dir / "checkpoint_final.pt", model, {
            "arm": arm, "split": split, "mode": mode, "seed": int(seed),
            "epoch": len(curve), "epochs_planned": int(epochs),
            "fit_fraction": float(fit_fraction), "p": int(data.p),
            "label_mean": mean, "label_std": std, "init_state_sha256": init_hash,
            "params": params})
        final_fit = RD.predict(model, data, fit_index, device, label_mean=mean,
                               label_std=std)
        payload = {f"fit_{k}": v for k, v in _pred_payload(final_fit).items()}
        if dev_index.size:
            final_dev = RD.predict(model, data, dev_index, device, label_mean=mean,
                                   label_std=std)
            payload.update({f"dev_{k}": v for k, v in _pred_payload(final_dev).items()})
        C.atomic_write_npz(out_dir / "final_predictions.npz", payload)
        _write_curve(out_dir / "curve.csv", curve)
    last = curve[-1]
    last20 = {key: float(np.mean([row[key] for row in curve[-20:]]))
              for key in ("train_rmse_raw", "dev_rmse_raw")}
    summary = {
        "schema": "srsr-run-v1",
        "round": C.ROUND_ID,
        "split": split,
        "mode": mode,
        "mode_label": mode_label or mode,
        "arm": arm,
        "seed": int(seed),
        "dataset": C.DATASET,
        "parameters": params,
        "calibration": extra["calibration"],
        "initial_activation_norms": probe,
        "desc_q": extra["desc_q"],
        "xpca_q": extra["xpca_q"],
        "init_state_sha256": init_hash,
        "data": {
            "fit_graphs": int(fit_index.size),
            "dev_graphs": int(dev_index.size),
            "n_atoms_total": int(data.n_atoms.sum()),
            "p_roles": int(data.p),
            "x_nnz": int(data.x_idx.size),
            "transform": transform,
            "input_variant": variant,
            "label_mean": mean,
            "label_std": std,
            "fit_fraction": float(fit_fraction),
            "fit_rows_sha256": C.sha256_array(data.row_id[fit_index]),
            "dev_rows_sha256": C.sha256_array(data.row_id[dev_index])
            if dev_index.size else None,
            "test_accessed": False,
            "official_valid_accessed": False,
        },
        "recipe": {
            "epochs_planned": int(epochs), "batch_size": C.BATCH_SIZE,
            "optimizer": "AdamW", "peak_lr": C.PEAK_LR, "min_lr": C.MIN_LR,
            "weight_decay": C.WEIGHT_DECAY, "warmup_epochs": C.WARMUP_EPOCHS,
            "grad_clip": C.GRAD_CLIP, "loss": "MSE(standardised target) + arm penalty",
            "early_stop": bool(early_stop), "min_epochs": C.MIN_EPOCHS,
            "patience": C.PATIENCE, "stop_at": stop_at,
            "lr_horizon_epochs": int(epochs),
            "batch_order": "numpy.default_rng(seed).permutation(n_fit) per epoch",
        },
        "status": "completed",
        "stopped_early": bool(stopped_early),
        "epochs_run": len(curve),
        "batch_order_sha256": C.sha256_json(order_hashes),
        "best": best,
        "final": {"epoch": int(last["epoch"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "dev_rmse_raw": float(last["dev_rmse_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"]),
                  "dev_mae_raw": float(last["dev_mae_raw"])},
        "last20": last20,
        "train_seconds": float(train_seconds),
        "eval_seconds": float(eval_seconds),
        "seconds_total": float(elapsed),
        "gpu_hours": float(elapsed / 3600.0),
        "device": str(device),
        "git": C.git_state(),
        "environment": C.environment(),
        "started_at": C.utcnow(),
    }
    if save:
        C.write_json(out_dir / "run.json", summary)
        C.write_json(out_dir / "trajectory.json", {**summary, "curve": curve})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--mode", default="CORE")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fit-fraction", type=float, default=1.0)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--mode-label", default=None)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--stop-at", type=int, default=None)
    args = parser.parse_args()
    summary = train(split=args.split, mode=args.mode, arm=args.arm,
                    seed=args.seed, out_dir=Path(args.out),
                    fit_fraction=args.fit_fraction, epochs=args.epochs,
                    early_stop=not args.no_early_stop,
                    log_every=args.log_every, mode_label=args.mode_label,
                    stop_at=args.stop_at)
    print(json.dumps({"arm": summary["arm"], "split": summary["split"],
                      "mode": summary["mode"], "best": summary["best"],
                      "final": summary["final"], "gpu_hours": summary["gpu_hours"]},
                     indent=2))


if __name__ == "__main__":
    main()
