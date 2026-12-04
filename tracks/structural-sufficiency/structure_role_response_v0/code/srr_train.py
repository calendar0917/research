"""Formal training for the five SRR-v0 arms (Rf recipe, seeds 0/1/2).

The dictionary arms train on the frozen decoder-derived cache; the RAW-GNN
reference uses the inherited radius-2 ego pipeline.  Every arm saves aligned
Train/Valid predictions, best/final checkpoints and the full curve.  No early
stopping, no alternative recipe, no Valid-based model selection beyond the
reported best checkpoint.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import srr_common as C
import srr_models as MD


# ---------------------------------------------------------------------------
# cache-backed split data
# ---------------------------------------------------------------------------


class SplitData:
    def __init__(self, cache: Mapping[str, np.ndarray], split: str) -> None:
        self.split = split
        self.atom_ptr = np.asarray(cache[f"{split}_atom_ptr"], dtype=np.int64)
        self.csr_ptr = np.asarray(cache[f"{split}_x_csr_ptr"], dtype=np.int64)
        self.csr_col = np.asarray(cache[f"{split}_x_csr_col"], dtype=np.int16)
        self.csr_val = np.asarray(cache[f"{split}_x_csr_val"], dtype=np.uint16)
        self.b = np.asarray(cache[f"{split}_b"], dtype=np.float32)
        self.n = np.asarray(cache[f"{split}_n_atoms"], dtype=np.float32)
        self.n_atoms_int = np.asarray(cache[f"{split}_n_atoms"], dtype=np.int64)
        self.y_std = np.asarray(cache[f"{split}_y_std"], dtype=np.float32)
        self.y_raw = np.asarray(cache[f"{split}_target_raw"], dtype=np.float64)
        self.row_id = np.asarray(cache[f"{split}_row_id"], dtype=np.int64)
        self.cat_ptr = np.asarray(cache[f"{split}_cat_ptr"], dtype=np.int64)
        self.cat_id = np.asarray(cache[f"{split}_cat_id"], dtype=np.int16)
        self.cat_n = np.asarray(cache[f"{split}_cat_n"], dtype=np.float32)
        self.cat_b = np.asarray(cache[f"{split}_cat_b"], dtype=np.float32)
        self.cat_d = np.asarray(cache[f"{split}_cat_d"], dtype=np.float32)
        self.cat_corr = self.cat_d - self.cat_b * self.cat_b / np.maximum(self.cat_n, 1.0)[:, None]
        self.p = int(self.b.shape[1])
        self.n_graphs = int(self.n.size)
        if int(self.atom_ptr.size) != self.n_graphs + 1:
            raise RuntimeError("atom_ptr length mismatch")
        if int(self.csr_ptr.size) != int(self.atom_ptr[-1]) + 1:
            raise RuntimeError("CSR pointer length mismatch")
        self.eval_order = np.argsort(self.row_id, kind="stable")

    def make_batch(self, rows: Sequence[int] | np.ndarray, device,
                   *, need_x: bool = False, need_cat: bool = False) -> dict[str, Any]:
        rows = np.asarray(rows, dtype=np.int64)
        b = torch.as_tensor(self.b[rows], dtype=torch.float32, device=device)
        n = torch.as_tensor(self.n[rows], dtype=torch.float32, device=device)
        out: dict[str, Any] = {"b": b, "n": n,
                               "y": torch.as_tensor(self.y_std[rows], dtype=torch.float32,
                                                    device=device)}
        if need_x:
            work = torch.device("cpu")
            row_idx: list[np.ndarray] = []
            cols: list[np.ndarray] = []
            vals: list[np.ndarray] = []
            graph_of_atom: list[np.ndarray] = []
            atom_offset = 0
            for j, row in enumerate(rows.tolist()):
                a0, a1 = int(self.atom_ptr[row]), int(self.atom_ptr[row + 1])
                p0, p1 = int(self.csr_ptr[a0]), int(self.csr_ptr[a1])
                counts = np.diff(self.csr_ptr[a0:a1 + 1])
                if int(counts.sum()) != p1 - p0:
                    raise RuntimeError("CSR row counts do not match the slice")
                atom_local = np.repeat(np.arange(a1 - a0, dtype=np.int64), counts)
                row_idx.append(atom_local + atom_offset)
                cols.append(self.csr_col[p0:p1].astype(np.int64))
                vals.append(self.csr_val[p0:p1].astype(np.float32))
                graph_of_atom.append(np.full(a1 - a0, j, dtype=np.int64))
                atom_offset += a1 - a0
            idx = np.stack([np.concatenate(row_idx), np.concatenate(cols)], axis=0)
            val = np.concatenate(vals)
            x = torch.sparse_coo_tensor(
                torch.as_tensor(idx, dtype=torch.int64),
                torch.as_tensor(val, dtype=torch.float32),
                size=(int(atom_offset), int(self.p)),
            ).to(device)
            out["x"] = x
            out["atom_graph"] = torch.as_tensor(np.concatenate(graph_of_atom),
                                                dtype=torch.int64, device=device)
        if need_cat:
            cat_b, cat_corr, cat_n = [], [], []
            cat_graph: list[np.ndarray] = []
            for j, row in enumerate(rows.tolist()):
                c0, c1 = int(self.cat_ptr[row]), int(self.cat_ptr[row + 1])
                cat_b.append(self.cat_b[c0:c1])
                cat_corr.append(self.cat_corr[c0:c1])
                cat_n.append(self.cat_n[c0:c1])
                cat_graph.append(np.full(c1 - c0, j, dtype=np.int64))
            out["cat_b"] = torch.as_tensor(np.concatenate(cat_b, axis=0),
                                           dtype=torch.float32, device=device)
            out["cat_corr"] = torch.as_tensor(np.concatenate(cat_corr, axis=0),
                                              dtype=torch.float32, device=device)
            out["cat_n"] = torch.as_tensor(np.concatenate(cat_n),
                                           dtype=torch.float32, device=device)
            out["cat_graph"] = torch.as_tensor(np.concatenate(cat_graph),
                                               dtype=torch.int64, device=device)
        return out


def load_cache() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = C.DATA / "cache_v1.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing cache {path}; run prepare first")
    manifest = C.read_json(C.DATA / "cache_manifest.json")
    actual = C.sha256_file(path)
    if actual != manifest["cache"]["sha256"]:
        raise RuntimeError("cache file hash does not match the manifest")
    with np.load(path, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in handle.files}
    if str(cache["schema"]) != C.SCHEMA_CACHE:
        raise RuntimeError("cache schema mismatch")
    if str(cache["dictionary_sha256"]) != manifest["dictionary_content_sha256"]:
        raise RuntimeError("cache dictionary hash mismatch")
    return cache, manifest


# ---------------------------------------------------------------------------
# shared recipe helpers
# ---------------------------------------------------------------------------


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


def predict_dict(model, data: SplitData, device, *, batch_size: int = C.EVAL_BATCH_SIZE,
                 rows: np.ndarray | None = None, need_x: bool = True,
                 need_cat: bool = False) -> dict[str, Any]:
    order = data.eval_order if rows is None else np.asarray(rows, dtype=np.int64)
    was_training = model.training
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(order.size), int(batch_size)):
            chunk = order[start:start + int(batch_size)]
            batch = data.make_batch(chunk, device, need_x=need_x, need_cat=need_cat)
            preds.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    if was_training:
        model.train()
    pred_std = np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)
    y_raw = data.y_raw[order]
    pred_raw = pred_std * C.SCALER_STD + C.SCALER_MEAN
    return {
        "split": data.split, "rows": order, "row_ids": data.row_id[order],
        "y_raw": y_raw.astype(np.float64), "pred_std": pred_std,
        "pred_raw": pred_raw, "rmse_raw": C.rmse(pred_raw, y_raw),
        "mae_raw": float(np.mean(np.abs(pred_raw - y_raw))),
        "n_rows": int(order.size),
    }


def _pred_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_ids"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
    }


_CURVE_KEYS = ["epoch", "global_step", "lr", "train_rmse_raw", "valid_rmse_raw",
               "train_mae_raw", "valid_mae_raw", "train_seconds", "eval_seconds",
               "epoch_seconds", "grad_norm_max", "finite"]


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CURVE_KEYS)
        writer.writeheader()
        for row in curve:
            writer.writerow({key: row.get(key, "") for key in _CURVE_KEYS})
    tmp.replace(path)


def _save_checkpoint(path: Path, model, payload: Mapping[str, Any]) -> None:
    torch.save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, path)


def _common_run_payload(arm: str, seed: int, params: Mapping[str, Any],
                        inputs: Mapping[str, Any], init: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": C.SCHEMA_RUN,
        "round": C.ROUND_ID,
        "arm": arm,
        "seed": int(seed),
        "dataset": C.DATASET,
        "parameters": dict(params),
        "inputs": dict(inputs),
        "init": dict(init),
        "k": C.K_RESPONSE,
        "test_accessed": False,
        "git": C.git_state(),
        "environment": C.environment(),
    }


# ---------------------------------------------------------------------------
# dictionary-arm training
# ---------------------------------------------------------------------------


def _build_dict_model(arm: str, cache: Mapping[str, np.ndarray], train: SplitData,
                      seed: int) -> tuple[torch.nn.Module, dict[str, Any]]:
    from srr_response import init_scale

    p = train.p
    scale = init_scale(cache)["scale"]
    if arm in ("DICT-S", "DICT-V", "DICT-V-NULL"):
        a0 = MD.a_init(p, scale, seed)
        predictor = MD.build_compact_predictor(seed)
        model = MD.DictResponseModel(arm, p, a0, predictor)
        stats = MD.count_input_statistics(train.b, train.n)
        inputs = {
            "x_width": p, "readout_width": 14,
            "readout": arm,
            "v_columns": "exact_zero" if arm == "DICT-S" else (
                "analytic_deorganised" if arm == "DICT-V-NULL" else "real"),
            "a_init_scale": float(scale),
            "a_init_stream": f"numpy_default_rng([{int(seed)},17])",
            "predictor_init": "original CommonReader activation columns",
        }
    elif arm == "DICT-COUNT":
        stats = MD.count_input_statistics(train.b, train.n)
        model = MD.CountModel(p, stats["mean"], stats["scale"], seed)
        inputs = {
            "x_width": p, "readout_width": p + 2,
            "readout": "full role-count bag",
            "normalisation": "train per-column mean/std, zero-std scale=1",
            "normalisation_mean_sha256": C.sha256_array(stats["mean"]),
            "normalisation_scale_sha256": C.sha256_array(stats["scale"]),
            "predictor_init": "torch default Linear seed",
        }
    else:  # pragma: no cover
        raise KeyError(arm)
    return model, {"params": MD.parameter_report_dict(model),
                   "init": MD.init_report_dict(model), "inputs": inputs,
                   "stats": stats}


def train_dict_arm(*, arm: str, seed: int, cache: Mapping[str, np.ndarray],
                   train: SplitData, valid: SplitData, device,
                   out_dir: Path, epochs: int = C.EPOCHS,
                   stop_after_epochs: int | None = None, save: bool = True,
                   log_every: int = 20, strict_recipe: bool = True) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = _build_dict_model(arm, cache, train, seed)
    model = model.to(device)
    params = meta["params"]
    init = meta["init"]
    inputs = meta["inputs"]
    need_x = arm == "DICT-V"
    need_cat = arm == "DICT-V-NULL"
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    C.log(f"{arm} seed {seed}: {params['n_parameters']} parameters "
          f"(A {params['response_parameters']}, head {params['predictor_parameters'] + params['head_parameters']})")
    rng = np.random.default_rng(int(seed))
    n_train = train.n_graphs
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    if strict_recipe and spe != C.STEPS_PER_EPOCH:
        raise RuntimeError(f"steps/epoch {spe} != frozen {C.STEPS_PER_EPOCH}")
    state: dict[str, Any] = {
        "global_step": 0, "curve": [], "order_hashes": [],
        "best": {"valid_rmse_raw": float("inf"), "epoch": None},
        "train_seconds": 0.0, "eval_seconds": 0.0, "started_at": C.utcnow(),
    }
    stop = int(stop_after_epochs) if stop_after_epochs is not None else int(epochs)
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        if epoch > stop:
            break
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_train)
        state["order_hashes"].append(C.sha256_array(order))
        t_train = time.perf_counter()
        grad_max = 0.0
        finite = True
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = train.make_batch(chunk, device, need_x=need_x, need_cat=need_cat)
            lr = lr_at(state["global_step"], n_train, int(epochs))
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = F.mse_loss(pred, batch["y"].view(-1))
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not torch.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        state["train_seconds"] += time.perf_counter() - t_train
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": state["global_step"]}
        t_eval = time.perf_counter()
        preds_epoch = {}
        for split, data, nx, nc in (("train", train, need_x, need_cat),
                                    ("valid", valid, need_x, need_cat)):
            out = predict_dict(model, data, device, need_x=nx, need_cat=nc)
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            metrics[f"{split}_mae_raw"] = out["mae_raw"]
            preds_epoch[split] = out
        state["eval_seconds"] += time.perf_counter() - t_eval
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(
            [metrics["train_rmse_raw"], metrics["valid_rmse_raw"]]).all())
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        state["curve"].append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{arm} seed {seed}: non-finite value at epoch {epoch}")
        if metrics["valid_rmse_raw"] < state["best"]["valid_rmse_raw"]:
            state["best"] = {"valid_rmse_raw": metrics["valid_rmse_raw"], "epoch": epoch}
            if save:
                _save_checkpoint(out_dir / "checkpoint_best_val.pt", model,
                                 {"arm": arm, "seed": int(seed), "epoch": epoch,
                                  "valid_rmse_raw": metrics["valid_rmse_raw"],
                                  "k": C.K_RESPONSE})
                C.atomic_write_npz(out_dir / "best_predictions.npz",
                                   {f"{s}_{k}": v for s, o in preds_epoch.items()
                                    for k, v in _pred_payload(o).items()})
        if save:
            C.atomic_write_npz(out_dir / "final_predictions.npz",
                               {f"{s}_{k}": v for s, o in preds_epoch.items()
                                for k, v in _pred_payload(o).items()})
            if epoch % 5 == 0 or epoch == stop:
                _save_checkpoint(out_dir / "checkpoint_final.pt", model,
                                 {"arm": arm, "seed": int(seed), "epoch": epoch,
                                  "k": C.K_RESPONSE})
                _write_curve(out_dir / "curve.csv", state["curve"])
        if log_every and epoch % log_every == 0:
            C.log(f"{arm} s{seed}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.2f}s")
    elapsed = time.perf_counter() - t0
    best_epoch = int(state["best"]["epoch"])
    best_row = state["curve"][best_epoch - 1]
    last = state["curve"][-1]
    last20 = {f"{split}_rmse_raw": float(np.mean(
        [row[f"{split}_rmse_raw"] for row in state["curve"][-20:]]))
        for split in ("train", "valid")}
    summary = {
        **_common_run_payload(arm, seed, params, inputs, init),
        "status": "completed",
        "epochs_requested": int(epochs), "epochs_run": len(state["curve"]),
        "stopped_early": bool(len(state["curve"]) < int(epochs)),
        "curve": state["curve"],
        "batch_order_sha256": C.sha256_json(state["order_hashes"]),
        "best": {"epoch": best_epoch, "valid_rmse_raw": float(best_row["valid_rmse_raw"]),
                 "valid_mae_raw": float(best_row["valid_mae_raw"]),
                 "train_rmse_raw": float(best_row["train_rmse_raw"])},
        "final": {"epoch": int(last["epoch"]), "valid_rmse_raw": float(last["valid_rmse_raw"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "valid_mae_raw": float(last["valid_mae_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"])},
        "last20": last20,
        "train_seconds": float(state["train_seconds"]),
        "eval_seconds": float(state["eval_seconds"]),
        "seconds_total": elapsed,
        "gpu_hours": elapsed / 3600.0,
        "device": str(device),
        "started_at": state["started_at"],
        "finished_at": C.utcnow(),
    }
    C.write_json(out_dir / "trajectory.json", summary)
    run = {key: summary[key] for key in (
        "schema", "round", "arm", "seed", "dataset", "parameters", "inputs", "init",
        "k", "test_accessed", "git", "environment", "status", "epochs_requested",
        "epochs_run", "stopped_early", "batch_order_sha256", "best", "final",
        "last20", "train_seconds", "eval_seconds", "seconds_total", "gpu_hours",
        "device", "started_at", "finished_at")}
    C.write_json(out_dir / "run.json", run)
    _write_curve(out_dir / "curve.csv", state["curve"])
    return summary


# ---------------------------------------------------------------------------
# RAW GNN training
# ---------------------------------------------------------------------------


def train_gnn_arm(*, seed: int, b, ego, device, out_dir: Path,
                  epochs: int = C.EPOCHS, stop_after_epochs: int | None = None,
                  save: bool = True, log_every: int = 20) -> dict[str, Any]:
    import lscd_common as LC

    out_dir.mkdir(parents=True, exist_ok=True)
    model = MD.build_raw_gnn(b, ego, int(seed)).to(device)
    params = MD.raw_gnn_report(model)
    init = {
        "parameter_state_sha256": C.sha256_state({
            k: v.detach().clone() for k, v in model.state_dict().items()
            if k in dict(model.named_parameters())}),
        "encoder_state_sha256": C.sha256_state(
            {k[len("encoder."):]: v for k, v in model.state_dict().items()
             if k.startswith("encoder.")}),
    }
    inputs = {"node_enabled": params["node_enabled"], "edge_enabled": params["edge_enabled"],
              "reader_blocks": params["reader_enabled_blocks"],
              "global_enabled": params["global_enabled"],
              "learned_pooling_enabled": params["learned_pooling_enabled"],
              "radius": params["radius"], "k": params["k"]}
    n_train = int(b.caches["train"]["n_molecules"])
    spe = int(np.ceil(n_train / C.BATCH_SIZE))
    if spe != C.STEPS_PER_EPOCH:
        raise RuntimeError(f"steps/epoch {spe} != frozen {C.STEPS_PER_EPOCH}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    LC.GR.set_global_seeds(int(seed))
    rng = np.random.default_rng(int(seed))
    y_std = b.y_std["train"]
    state: dict[str, Any] = {
        "global_step": 0, "curve": [], "order_hashes": [],
        "best": {"valid_rmse_raw": float("inf"), "epoch": None},
        "train_seconds": 0.0, "eval_seconds": 0.0, "started_at": C.utcnow(),
    }
    stop = int(stop_after_epochs) if stop_after_epochs is not None else int(epochs)
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        if epoch > stop:
            break
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_train)
        state["order_hashes"].append(C.sha256_array(order))
        t_train = time.perf_counter()
        grad_max = 0.0
        finite = True
        for start in range(0, order.size, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = LC.ST._to_device(LC.SD.collate(b, "train", chunk), device)
            LC.ST._attach_target(batch, chunk, y_std, device)
            lr = lr_at(state["global_step"], n_train, int(epochs))
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = F.mse_loss(pred, batch["y"].view(-1))
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not torch.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        state["train_seconds"] += time.perf_counter() - t_train
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": state["global_step"]}
        t_eval = time.perf_counter()
        preds_epoch = {}
        for split in ("train", "valid"):
            out = LC.ST.evaluate(model, b, split, device)
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            metrics[f"{split}_mae_raw"] = out["mae_raw"]
            preds_epoch[split] = out
        state["eval_seconds"] += time.perf_counter() - t_eval
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(
            [metrics["train_rmse_raw"], metrics["valid_rmse_raw"]]).all())
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        state["curve"].append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"RAW-GNN-V seed {seed}: non-finite at epoch {epoch}")
        if metrics["valid_rmse_raw"] < state["best"]["valid_rmse_raw"]:
            state["best"] = {"valid_rmse_raw": metrics["valid_rmse_raw"], "epoch": epoch}
            if save:
                _save_checkpoint(out_dir / "checkpoint_best_val.pt", model,
                                 {"arm": "RAW-GNN-V", "seed": int(seed), "epoch": epoch,
                                  "valid_rmse_raw": metrics["valid_rmse_raw"],
                                  "k": C.K_RESPONSE})
                C.atomic_write_npz(out_dir / "best_predictions.npz",
                                   {f"{s}_{k}": v for s, o in preds_epoch.items()
                                    for k, v in _pred_payload(o).items()})
        if save:
            C.atomic_write_npz(out_dir / "final_predictions.npz",
                               {f"{s}_{k}": v for s, o in preds_epoch.items()
                                for k, v in _pred_payload(o).items()})
            if epoch % 5 == 0 or epoch == stop:
                _save_checkpoint(out_dir / "checkpoint_final.pt", model,
                                 {"arm": "RAW-GNN-V", "seed": int(seed), "epoch": epoch,
                                  "k": C.K_RESPONSE})
                _write_curve(out_dir / "curve.csv", state["curve"])
        if log_every and epoch % log_every == 0:
            C.log(f"RAW-GNN-V s{seed}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.2f}s")
    elapsed = time.perf_counter() - t0
    best_epoch = int(state["best"]["epoch"])
    best_row = state["curve"][best_epoch - 1]
    last = state["curve"][-1]
    last20 = {f"{split}_rmse_raw": float(np.mean(
        [row[f"{split}_rmse_raw"] for row in state["curve"][-20:]]))
        for split in ("train", "valid")}
    summary = {
        **_common_run_payload("RAW-GNN-V", seed, params, inputs, init),
        "status": "completed", "epochs_requested": int(epochs),
        "epochs_run": len(state["curve"]),
        "stopped_early": bool(len(state["curve"]) < int(epochs)),
        "curve": state["curve"],
        "batch_order_sha256": C.sha256_json(state["order_hashes"]),
        "best": {"epoch": best_epoch, "valid_rmse_raw": float(best_row["valid_rmse_raw"]),
                 "valid_mae_raw": float(best_row["valid_mae_raw"]),
                 "train_rmse_raw": float(best_row["train_rmse_raw"])},
        "final": {"epoch": int(last["epoch"]), "valid_rmse_raw": float(last["valid_rmse_raw"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "valid_mae_raw": float(last["valid_mae_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"])},
        "last20": last20,
        "train_seconds": float(state["train_seconds"]),
        "eval_seconds": float(state["eval_seconds"]),
        "seconds_total": elapsed, "gpu_hours": elapsed / 3600.0,
        "device": str(device), "started_at": state["started_at"],
        "finished_at": C.utcnow(),
    }
    C.write_json(out_dir / "trajectory.json", summary)
    run = {key: summary[key] for key in (
        "schema", "round", "arm", "seed", "dataset", "parameters", "inputs", "init",
        "k", "test_accessed", "git", "environment", "status", "epochs_requested",
        "epochs_run", "stopped_early", "batch_order_sha256", "best", "final",
        "last20", "train_seconds", "eval_seconds", "seconds_total", "gpu_hours",
        "device", "started_at", "finished_at")}
    C.write_json(out_dir / "run.json", run)
    _write_curve(out_dir / "curve.csv", state["curve"])
    return summary


# ---------------------------------------------------------------------------
# timing prechecks
# ---------------------------------------------------------------------------


def timing_precheck(*, arm: str, seed: int, cache: Mapping[str, np.ndarray] | None,
                    train: SplitData | None, valid: SplitData | None,
                    b, ego, device, epochs: int = 2) -> dict[str, Any]:
    out_dir = C.ANALYSIS / f"timing_{arm.replace('-', '_')}_s{seed}"
    if arm == "RAW-GNN-V":
        summary = train_gnn_arm(seed=seed, b=b, ego=ego, device=device,
                                out_dir=out_dir, epochs=epochs, save=False, log_every=1)
    else:
        summary = train_dict_arm(arm=arm, seed=seed, cache=cache, train=train,
                                 valid=valid, device=device, out_dir=out_dir,
                                 epochs=epochs, save=False, log_every=1)
    per_epoch = summary["seconds_total"] / max(summary["epochs_run"], 1)
    predicted = per_epoch * C.EPOCHS
    report = {
        "arm": arm, "seed": int(seed), "epochs": int(epochs),
        "per_epoch_seconds": per_epoch,
        "extrapolated_training_seconds": predicted,
        "extrapolated_training_gpu_hours": predicted / 3600.0,
        "epoch_seconds_detail": [row["epoch_seconds"] for row in summary["curve"]],
        "actual_gpu_hours": float(summary["gpu_hours"]),
        "budget": {"target": C.BUDGET["gpu_target_a100_hours"],
                   "hard": C.BUDGET["gpu_hard_a100_hours"]},
        "created_at": C.utcnow(),
    }
    report["verdict"] = "PASS" if report["extrapolated_training_gpu_hours"] <= \
        C.BUDGET["gpu_hard_a100_hours"] else "COMPUTE_BLOCKED"
    C.write_json(C.ANALYSIS / f"timing_{arm.replace('-', '_')}_s{seed}.json", report)
    C.log(f"{arm} s{seed} timing: {report['extrapolated_training_gpu_hours']:.4f} A100-h -> "
          f"{report['verdict']}")
    return report
