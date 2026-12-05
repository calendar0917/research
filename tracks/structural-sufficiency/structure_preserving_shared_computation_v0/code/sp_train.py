"""Training / evaluation of the local structural response arms.

The recipe is the frozen NLRE recipe carried through srsr-v0 / sscg-v0: AdamW,
batch 128, peak LR 1e-3, min LR 1e-5, 5 warmup epochs, cosine horizon 360,
wd 1e-5, clip 5.0, MSE on the Fit-standardised target, min 80 epochs,
patience 50, Dev-RMSE checkpoint selection, seed 0.

Only the per-atom response changes (see ``sp_model``); the reader, pooling,
target standardisation, batch order and optimiser are identical across arms.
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

import sp_common as C
import sp_model as M
import scg_train as T

CURVE_KEYS = ["epoch", "global_step", "lr", "train_rmse_raw", "dev_rmse_raw",
              "train_mae_raw", "dev_mae_raw", "train_seconds", "eval_seconds",
              "epoch_seconds", "grad_norm_max", "train_loss", "finite",
              "pre_rms", "shared_rms", "direct_rms", "residual_share", "a_res_rms",
              "w_rms"]

PROBE_ATOMS = 4000


class SPData(T.QData):
    """Per-atom q plus the fixed-width padded ALL role-count gather."""

    def __init__(self, split: str, q: np.ndarray, transform: str) -> None:
        super().__init__(split, q)
        x = C.load_x(split)
        vals = x["x_val"].astype(np.float32)
        if transform == "LOG":
            vals = np.log1p(vals)
        elif transform != "RAW":
            raise KeyError(transform)
        idx, val = _pad_entries(x["x_ptr"].astype(np.int64),
                                x["x_idx"].astype(np.int64), vals)
        self.u_idx = idx
        self.u_val = val
        self.transform = transform


def _pad_entries(ptr: np.ndarray, idx: np.ndarray, vals: np.ndarray):
    n = int(ptr.size - 1)
    lens = np.diff(ptr)
    k = int(lens.max())
    pos = np.arange(k, dtype=np.int64)[None, :]
    mask = pos < lens[:, None]
    gather = (ptr[:-1, None] + pos)
    np.clip(gather, 0, idx.size - 1, out=gather)
    out_idx = np.where(mask, idx[gather], 0).astype(np.int64)
    out_val = np.where(mask, vals[gather], 0.0).astype(np.float32)
    return out_idx, out_val


def make_batch(data: SPData, indices: Sequence[int], device,
               q_tensor: torch.Tensor, u_tensors: tuple[torch.Tensor, torch.Tensor]):
    idx = np.asarray(indices, np.int64)
    counts = data.n_atoms[idx]
    base0 = data.graph_atom_ptr[idx]
    atom_ids = np.concatenate(
        [np.arange(int(base0[j]), int(base0[j] + counts[j]), dtype=np.int64)
         for j in range(idx.size)]) if idx.size else np.zeros(0, np.int64)
    atom_graph = np.repeat(np.arange(idx.size, dtype=np.int64), counts)
    n = torch.as_tensor(counts.astype(np.float32), device=device)
    y = torch.as_tensor(data.y_std[idx], device=device).view(-1)
    sel = torch.as_tensor(atom_ids, device=device)
    u_idx_t, u_val_t = u_tensors
    return {"q": q_tensor.index_select(0, sel), "n": n, "y": y,
            "atom_graph": torch.as_tensor(atom_graph, device=device),
            "u_idx": u_idx_t.index_select(0, sel),
            "u_val": u_val_t.index_select(0, sel),
            "graph_index": idx}


def predict(model, data: SPData, indices: Sequence[int], device, *,
            u_tensors, batch_size: int = C.EVAL_BATCH_SIZE) -> dict[str, np.ndarray]:
    model.eval()
    order = np.asarray(indices, np.int64)
    preds = np.zeros(order.size, np.float64)
    q_tensor = torch.as_tensor(data.q, device=device)
    with torch.no_grad():
        for start in range(0, order.size, batch_size):
            chunk = order[start:start + batch_size]
            batch = make_batch(data, chunk, device, q_tensor, u_tensors)
            preds[start:start + chunk.size] = (
                model(batch).detach().float().cpu().numpy().reshape(-1))
    pred_raw = preds * data.label_std + data.label_mean
    y_raw = data.y_raw[order].astype(np.float64)
    resid = pred_raw - y_raw
    return {"index": order, "row_id": data.row_id[order], "pred_std": preds,
            "pred_raw": pred_raw, "y_raw": y_raw, "resid": resid,
            "rmse_raw": float(np.sqrt(np.mean(resid ** 2))),
            "mae_raw": float(np.mean(np.abs(resid)))}


def _pred_payload(out: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in out.items()
            if k in ("index", "row_id", "pred_std", "pred_raw", "y_raw", "resid")}


def _save_checkpoint(path: Path, model, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": "spsc-checkpoint-v1", "model_state": model.state_dict(),
                **payload}, tmp)
    tmp.replace(path)


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=CURVE_KEYS)
        writer.writeheader()
        for row in curve:
            writer.writerow({k: row.get(k, "") for k in CURVE_KEYS})
    tmp.replace(path)


def legacy_state(split: str) -> dict[str, Any]:
    """Build the historical SHARE-LIN-REAL model (srsr-v0 code) and read its
    calibrated parameters.  Used only for the P0 initialisation recovery."""
    import rs_model as RM

    x = C.load_x(split)
    d = C.load_desc(split)
    p = int(x["role_k"].size)
    model = RM.build("SHARE-LIN-REAL", p, C.SEED, basis=d["basis"])
    calib = model.calibrate()
    state = {
        "b_gen": model.b_gen.detach().cpu().clone(),
        "b1": model.b1.detach().cpu().clone(),
        "ln.weight": model.ln.weight.detach().cpu().clone(),
        "ln.bias": model.ln.bias.detach().cpu().clone(),
        "w2.weight": model.w2.weight.detach().cpu().clone(),
        "w2.bias": model.w2.bias.detach().cpu().clone(),
        "reader": {k: v.detach().cpu().clone() for k, v in model.predictor.state_dict().items()},
    }
    return {"state": state, "calibration": calib, "p": p,
            "effective_w_rms": float((d["basis"] @ state["b_gen"].numpy()).astype(
                np.float64).__pow__(2).mean() ** 0.5)}


def build_arm(split: str, spec: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    x = C.load_x(split)
    p = int(x["role_k"].size)
    basis = C.basis_variant(split, str(spec["repr"]), str(spec.get("variant", "real")))
    dim = int(basis.shape[1])
    arm = str(spec["arm"])
    model = M.build(arm, p_roles=p, dim=dim, basis=basis, seed=int(spec.get("seed", C.SEED)),
                    local_dropout=float(spec.get("local_dropout", 0.0)),
                    ridge=float(spec.get("ridge", 0.0)))
    u = C.sparse_counts(split, str(spec["transform"]))
    q = np.asarray(u @ basis.astype(np.float32), dtype=np.float32)
    q_probe = q[:PROBE_ATOMS]
    init = str(spec.get("init", "rms"))
    if init == "copy_legacy":
        legacy = legacy_state(split)
        if init == "copy_legacy" and spec.get("calibration") == "preact":
            b = legacy["state"]["b_gen"].numpy()
            pre = q_probe @ b
            factor = 1.0 / max(float(np.sqrt(np.mean(pre.astype(np.float64) ** 2))), 1e-12)
        else:
            factor = 1.0
        info = M.copy_legacy_state(model, legacy["state"], factor, basis)
        info["legacy_calibration"] = legacy["calibration"]
        info["rule"] = "copy_legacy" + ("_preact_rescale" if spec.get("calibration") == "preact" else "")
    elif init == "preact":
        f = M.calibration_factor(model, basis, 1.0, q_sample=q_probe)
        info = M.apply_init(model, f, basis)
        info["rule"] = "preactivation_rms_1"
    elif init == "rms":
        target = 1.0 / np.sqrt(3.0 * p)
        f = M.calibration_factor(model, basis, target)
        info = M.apply_init(model, f, basis)
        info["rule"] = "generated_w_rms_1_over_sqrt_3P"
        info["target_w_rms"] = float(target)
    else:
        raise KeyError(init)
    with torch.no_grad():
        eff = model.effective_w().numpy().astype(np.float64)
    info.update({"q_rms": float(np.sqrt(np.mean(q.astype(np.float64) ** 2))),
                 "q_dim": dim, "p_roles": p,
                 "effective_w_rms": float(np.sqrt(np.mean(eff ** 2))),
                 "effective_w_rows": int(eff.shape[0])})
    return (model, {"q": q, "basis": basis, "init": info})


def train(*, split: str, name: str, spec: Mapping[str, Any], out_dir: Path,
          seed: int = C.SEED, epochs: int = C.EPOCHS, early_stop: bool = True,
          stop_at: int | None = None, device=None, log_every: int = 40,
          save: bool = True) -> dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    model, assets = build_arm(split, spec)
    q = assets.pop("q")
    data = SPData(split, q, str(spec["transform"]))
    del q
    model = model.to(device)
    params = M.parameter_report(model)
    init_hash = M.init_state_hash(model)
    u_tensors = (torch.as_tensor(data.u_idx, device=device),
                 torch.as_tensor(data.u_val, device=device))
    q_tensor = torch.as_tensor(data.q, device=device)
    probe_batch = make_batch(data, data.fit_index[:32], device, q_tensor, u_tensors)
    probe = model.activation_norms(probe_batch)          # train-mode probe (legacy stream)
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    fit_index = data.fit_index
    n_train = int(fit_index.size)
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    out_dir.mkdir(parents=True, exist_ok=True)
    label = str(spec.get("label", name))
    C.log(f"{split} {label} s{seed}: {params['n_parameters']} params, "
          f"arm={spec['arm']} repr={spec['repr']} transform={spec['transform']} "
          f"init={assets['init']['rule']} q_rms={assets['init']['q_rms']:.3f} "
          f"W_rms={assets['init']['effective_w_rms']:.5f}")
    rng = np.random.default_rng(int(seed))
    curve: list[dict[str, Any]] = []
    order_hashes: list[str] = []
    best = {"dev_rmse_raw": float("inf"), "epoch": None, "train_rmse_raw": None}
    bad = 0
    global_step = 0
    train_seconds = eval_seconds = 0.0
    stopped_early = False
    dev_index = data.dev_index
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
            batch = make_batch(data, chunk, device, q_tensor, u_tensors)
            lr = T.lr_at(global_step, n_train, int(epochs))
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
        metrics: dict[str, Any] = {
            "epoch": epoch, "global_step": global_step,
            "train_seconds": time.perf_counter() - t_tr,
            "train_loss": loss_sum / max(1, spe)}
        t_ev = time.perf_counter()
        fit_out = predict(model, data, fit_index, device, u_tensors=u_tensors)
        metrics["train_rmse_raw"] = fit_out["rmse_raw"]
        metrics["train_mae_raw"] = fit_out["mae_raw"]
        dev_out = predict(model, data, dev_index, device, u_tensors=u_tensors)
        metrics["dev_rmse_raw"] = dev_out["rmse_raw"]
        metrics["dev_mae_raw"] = dev_out["mae_raw"]
        eval_seconds += time.perf_counter() - t_ev
        metrics["eval_seconds"] = time.perf_counter() - t_ev
        try:
            metrics.update(model.diagnostics(probe_batch))
        except Exception:  # noqa: BLE001 - diagnostics must never stop a run
            pass
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(metrics["train_rmse_raw"]))
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        curve.append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{label}: non-finite at epoch {epoch}")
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
            "split": split, "spec": dict(spec), "seed": int(seed),
            "epoch": len(curve), "label": label,
            "label_mean": data.label_mean, "label_std": data.label_std,
            "init": assets["init"], "params": params,
            "init_state_sha256": init_hash})
        final_fit = predict(model, data, fit_index, device, u_tensors=u_tensors)
        final_dev = predict(model, data, dev_index, device, u_tensors=u_tensors)
        payload = {f"fit_{k}": v for k, v in _pred_payload(final_fit).items()}
        payload.update({f"dev_{k}": v for k, v in _pred_payload(final_dev).items()})
        C.atomic_write_npz(out_dir / "final_predictions.npz", payload)
        _write_curve(out_dir / "curve.csv", curve)
    last = curve[-1]
    last20 = {key: float(np.mean([r[key] for r in curve[-20:]]))
              for key in ("train_rmse_raw", "dev_rmse_raw")}
    summary = {
        "schema": "spsc-run-v1", "round": C.ROUND_ID, "name": name,
        "split": split, "arm": str(spec["arm"]), "repr": str(spec["repr"]),
        "variant": str(spec.get("variant", "real")),
        "transform": str(spec["transform"]),
        "local_dropout": float(spec.get("local_dropout", 0.0)),
        "ridge": float(spec.get("ridge", 0.0)),
        "use_v": True, "arm_label": label, "seed": int(seed),
        "dataset": C.SC.DATASET, "parameters": params, "init": assets["init"],
        "initial_activation_norms": probe, "init_state_sha256": init_hash,
        "data": {"fit_graphs": int(fit_index.size), "dev_graphs": int(dev_index.size),
                 "p_roles": int(data.p), "label_mean": data.label_mean,
                 "label_std": data.label_std,
                 "fit_rows_sha256": C.sha256_array(data.row_id[fit_index]),
                 "dev_rows_sha256": C.sha256_array(data.row_id[dev_index]),
                 "test_accessed": False, "official_valid_accessed": False},
        "recipe": {"epochs_planned": int(epochs), "batch_size": C.BATCH_SIZE,
                   "optimizer": "AdamW", "peak_lr": C.PEAK_LR, "min_lr": C.MIN_LR,
                   "weight_decay": C.WEIGHT_DECAY, "warmup_epochs": C.WARMUP_EPOCHS,
                   "grad_clip": C.GRAD_CLIP, "early_stop": bool(early_stop),
                   "min_epochs": C.MIN_EPOCHS, "patience": C.PATIENCE,
                   "stop_at": stop_at, "lr_horizon_epochs": int(epochs)},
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
        "git": C.git_state(), "environment": C.environment(),
        "started_at": C.utcnow(),
    }
    if save:
        C.write_json(out_dir / "run.json", summary)
        C.write_json(out_dir / "trajectory.json", {**summary, "curve": curve})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arm", required=True, choices=list(C.ARMS))
    parser.add_argument("--repr", default="GLOBAL-128", choices=list(C.REPRESENTATIONS))
    parser.add_argument("--transform", default="LOG", choices=list(C.TRANSFORMS))
    parser.add_argument("--variant", default="real")
    parser.add_argument("--local-dropout", type=float, default=0.0)
    parser.add_argument("--ridge", type=float, default=0.0)
    parser.add_argument("--init", default="rms")
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--stop-at", type=int, default=None)
    args = parser.parse_args()
    spec = {"arm": args.arm, "repr": args.repr, "transform": args.transform,
            "variant": args.variant, "local_dropout": args.local_dropout,
            "ridge": args.ridge, "init": args.init, "label": args.name}
    if args.calibration:
        spec["calibration"] = args.calibration
    summary = train(split=args.split, name=args.name, spec=spec,
                    out_dir=Path(args.out), seed=args.seed, epochs=args.epochs,
                    early_stop=not args.no_early_stop, stop_at=args.stop_at)
    print(json.dumps({"arm": args.name, "best": summary["best"],
                      "final": summary["final"], "gpu_hours": summary["gpu_hours"]},
                     indent=2))


if __name__ == "__main__":
    main()
