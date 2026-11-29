"""Phase B — one formal supervision-resolution arm (ADD / MLP / GINE × Q2/Q4/CONT).

Usage
-----
python code/phaseB_train.py --arm A-Q2 [--epochs 240] [--threads 8]
python code/phaseB_train.py --smoke            # 2-epoch throughput probe, no formal dir

The frozen CHECK NORM design, D_fit rows, targets and recipe come from
``configs/frozen.json``.  Only the target T(y) changes within a model family.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402

SPLITS5 = ("fit", "check", "train", "valid", "test")


def split_rows() -> dict[str, np.ndarray]:
    r = C.rows()
    lip = C.lipo()
    return {"fit": np.asarray(r["fit"], dtype=np.int64),
            "check": np.asarray(r["check"], dtype=np.int64),
            "train": np.asarray(lip.rows["train"], dtype=np.int64),
            "valid": np.asarray(lip.rows["valid"], dtype=np.int64),
            "test": np.asarray(lip.rows["test"], dtype=np.int64)}


def graph_list(target_z: np.ndarray):
    from torch_geometric.data import Data

    lip = C.lipo()
    a_off = np.zeros(lip.n + 1, dtype=np.int64)
    np.cumsum(lip.n_atoms, out=a_off[1:])
    out = []
    for i in range(lip.n):
        lo, hi = int(lip.bond_offsets[i]), int(lip.bond_offsets[i + 1])
        src = lip.bond_u[lo:hi].astype(np.int64)
        dst = lip.bond_v[lo:hi].astype(np.int64)
        ef = lip.bond_attr[lo:hi].astype(np.int64)
        ei = np.concatenate([np.stack([src, dst], 1), np.stack([dst, src], 1)], 0)
        ea = np.concatenate([ef, ef], 0)
        x = torch.from_numpy(lip.atom_feat[a_off[i]:a_off[i + 1]].astype(np.int64)).long()
        out.append(Data(x=x, edge_index=torch.from_numpy(ei.T.copy()).long(),
                        edge_attr=torch.from_numpy(ea).long(),
                        y=torch.tensor([float(target_z[i])], dtype=torch.float32)))
    return out


def param_hash(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def make_model(family: str, dense: np.ndarray, fit_rows: np.ndarray):
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    if family == "A":
        knots, active = C.SK.knot_init(dense[fit_rows])
        model = C.SK.AdditiveNN(knots, active)
        info = {"n_active": int(active.sum()), "n_inactive": int((~active).sum()),
                "knot_init_hash": hashlib.sha256(knots.tobytes() + active.tobytes()).hexdigest(),
                "init_hash_non_knot": C.SK.init_hash(model, exclude=("t",))}
        return model, info
    if family == "M":
        model = C.SK.MLP(dense.shape[1])
        return model, {"init_hash": param_hash(model)}
    if family == "G":
        model = C.UM.GINE(in_dim=9, edge_dim=3, hidden=128, layers=5, dropout=0.1)
        return model, {"init_hash": param_hash(model)}
    raise ValueError(family)


def optimizer_for(model, family: str):
    if family == "A":
        return torch.optim.AdamW(
            [{"params": [model.a, model.v, model.bias], "weight_decay": C.SK.WEIGHT_DECAY},
             {"params": [model.t], "weight_decay": 0.0}], lr=C.SK.LR)
    return torch.optim.AdamW(model.parameters(), lr=C.SK.LR, weight_decay=C.SK.WEIGHT_DECAY)


@torch.no_grad()
def predict_count(model, xt: torch.Tensor, sd: float, mu: float) -> np.ndarray:
    z = C.SK.predict_tensor(model, xt)
    return z * sd + mu


@torch.no_grad()
def predict_gine(model, graphs, sd: float, mu: float, dev: str) -> np.ndarray:
    from torch_geometric.loader import DataLoader

    model.eval()
    outs = []
    dl = DataLoader(graphs, batch_size=512, shuffle=False)
    for bd in dl:
        bd = bd.to(dev)
        outs.append(model(bd).detach().cpu().numpy())
    z = np.concatenate(outs)
    return z * sd + mu


def metrics_for(pred: np.ndarray, target: np.ndarray, y: np.ndarray,
                rows: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for s in SPLITS5:
        r = rows[s]
        p = pred[r]
        e = p - target[r]
        out[f"{s}_native_rmse"] = float(np.sqrt(np.mean(e ** 2)))
        out[f"{s}_native_mae"] = float(np.mean(np.abs(e)))
        out[f"{s}_native_mse"] = float(np.mean(e ** 2))
        er = p - y[r]
        out[f"{s}_raw_rmse"] = float(np.sqrt(np.mean(er ** 2)))
        out[f"{s}_raw_mae"] = float(np.mean(np.abs(er)))
        out[f"{s}_auc_q50"] = C.binary_auc(y[r], p, C.Q50)["roc_auc"]
        out[f"{s}_pred_std"] = float(np.std(p))
        out[f"{s}_pred_mean"] = float(np.mean(p))
    return out


def train(arm: str, epochs: int, threads: int, out_dir: Path) -> dict:
    family, kind = C.parse_arm(arm)
    t_start = time.perf_counter()
    torch.set_num_threads(threads)
    dev = "cpu"
    rows = split_rows()
    fit = rows["fit"]
    tstd = C.target_standard(kind)
    target = tstd["values"]
    z_target = tstd["z"]
    mu, sd = tstd["mean"], tstd["std"]
    y = np.asarray(C.lipo().y, dtype=np.float64)

    X, dmeta = C.design_check(fit)
    dense = np.ascontiguousarray(X.toarray(), dtype=np.float32)
    del X
    xt = torch.from_numpy(dense)
    zt = torch.from_numpy(z_target[fit].astype(np.float32))

    if family == "G":
        graphs = graph_list(z_target)
        model, minfo = make_model(family, dense, fit)
        model = model.to(dev)
        opt = optimizer_for(model, family)
        from torch_geometric.loader import DataLoader

        subset = [graphs[i] for i in fit.tolist()]
        loader_gen = torch.Generator().manual_seed(C.SEED)
        loader = DataLoader(subset, batch_size=C.SK.BATCH["lipo"], shuffle=True,
                            generator=loader_gen)
        eval_sets = {s: [graphs[i] for i in rows[s].tolist()] for s in SPLITS5}
    else:
        model, minfo = make_model(family, dense, fit)
        model = model.to(dev)
        opt = optimizer_for(model, family)
        rng = np.random.default_rng(C.SEED)
        orders = [rng.permutation(fit.size) for _ in range(epochs)]

    n_par = int(sum(p.numel() for p in model.parameters()))
    init_hash = minfo.get("init_hash", minfo.get("init_hash_non_knot"))
    fit_hash = hashlib.sha256(np.sort(fit).astype(np.int64).tobytes()).hexdigest()

    best = {"epoch": -1, "value": float("inf"), "state": None, "pred": None, "metrics": None}
    final_pred = None
    curve: list[dict] = []
    epoch_seconds: list[float] = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        te = time.perf_counter()
        model.train()
        if family == "G":
            tot, seen = 0.0, 0
            for bd in loader:
                bd = bd.to(dev)
                opt.zero_grad(set_to_none=True)
                out = model(bd)
                loss = Fn.mse_loss(out, bd.y.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.SK.CLIP)
                opt.step()
                tot += float(loss.item()) * int(bd.num_graphs)
                seen += int(bd.num_graphs)
            pred = predict_gine(model, graphs, sd, mu, dev)
        else:
            order = orders[epoch - 1]
            tot, seen = 0.0, 0
            for start in range(0, fit.size, C.SK.BATCH["lipo"]):
                sel = order[start:start + C.SK.BATCH["lipo"]]
                opt.zero_grad(set_to_none=True)
                out = model(xt[fit[sel]])
                loss = Fn.mse_loss(out, zt[sel])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.SK.CLIP)
                opt.step()
                tot += float(loss.item()) * sel.size
                seen += sel.size
            pred = predict_count(model, xt, sd, mu)
        m = metrics_for(pred, target, y, rows)
        row = {"epoch": epoch, "train_loss_standardised": tot / seen}
        row.update(m)
        curve.append(row)
        final_pred = pred.copy()
        val = m["valid_native_rmse"]
        if val < best["value"]:  # ties keep the earlier epoch
            best = {"epoch": epoch, "value": float(val),
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "pred": pred.copy(), "metrics": m}
        epoch_seconds.append(time.perf_counter() - te)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"[{arm}] ep{epoch:03d} train={tot/seen:.4f} "
                  f"check_native={m['check_native_rmse']:.4f} "
                  f"valid_native={m['valid_native_rmse']:.4f} "
                  f"check_raw={m['check_raw_rmse']:.4f} valid_raw={m['valid_raw_rmse']:.4f} "
                  f"{epoch_seconds[-1]:.2f}s", flush=True)

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best["state"])
    best_pred = best["pred"]
    final_metrics = metrics_for(final_pred, target, y, rows)
    # fixed-final vs best
    best_first_final = metrics_for(best_pred, target, y, rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{arm}.pt"
    torch.save({"arm": arm, "family": family, "target": kind,
                "state_dict": best["state"], "meta": {
                    "best_epoch": best["epoch"], "best_valid_native_rmse": best["value"],
                    "target_mean": mu, "target_std": sd, "fit_rows": fit,
                    "recipe": C.FROZEN["phase_b"]["recipe"]}}, ckpt)
    final_ckpt = out_dir / f"{arm}_final.pt"
    torch.save({"arm": arm, "family": family, "target": kind,
                "state_dict": final_state, "meta": {
                    "epoch": epochs, "target_mean": mu, "target_std": sd,
                    "fit_rows": fit, "recipe": C.FROZEN["phase_b"]["recipe"]}}, final_ckpt)
    all_rows = np.arange(C.lipo().n, dtype=np.int64)
    np.savez_compressed(out_dir / f"{arm}_predictions.npz",
                        pred_all_best=best_pred.astype(np.float32),
                        pred_all_final=final_pred.astype(np.float32),
                        rows_all=all_rows,
                        native_target=target.astype(np.float64),
                        raw_y=y.astype(np.float64),
                        target_kind=kind, target_mean=mu, target_std=sd,
                        fit_rows=fit, best_epoch=best["epoch"])
    with (out_dir / f"{arm}_curve.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)
    wall = time.perf_counter() - t_start
    payload = {
        "round_id": C.ROUND_ID, "arm": arm, "family": family, "target": kind,
        "architecture": {"A": "additive f_j(x) with 4 learnable knots; dropout 0.1",
                          "M": "1529->128->128->1, ReLU, dropout 0.1",
                          "G": "USK GINE: 9 atom / 3 bond embeddings, 5 layers, hidden 128, mean pool"}[family],
        "dataset": "ogbg-mollipo", "scope": "CHECK (411 COARSE + 1116 FULL, 1529 inputs)",
        "input_columns": int(dense.shape[1]), "n_fit_rows": int(fit.size),
        "fit_rows_hash": fit_hash, "init_hash": init_hash,
        **minfo,
        "parameters": n_par,
        "recipe": {**C.FROZEN["phase_b"]["recipe"], "epochs": epochs,
                   "torch_threads": threads, "device": "cpu"},
        "target": {"kind": kind, "mean_d_fit": mu, "std_d_fit": sd,
                   "representatives": (C.REPS_Q2.tolist() if kind == "Q2" else
                                       C.REPS_Q4.tolist() if kind == "Q4" else None),
                   "thresholds": [C.Q25, C.Q50, C.Q75] if kind != "CONT" else None},
        "checkpoint_selection": "min official Valid native-target RMSE; ties earlier epoch; "
                                 "D_check/Test never select",
        "best_epoch": int(best["epoch"]), "best_valid_native_rmse": float(best["value"]),
        "best_metrics": best_first_final, "final_metrics": final_metrics,
        "curve": curve, "epoch_seconds": {"mean": float(np.mean(epoch_seconds)),
                                          "median": float(np.median(epoch_seconds)),
                                          "total": float(np.sum(epoch_seconds))},
        "wall_clock_seconds": wall,
        "checkpoint": {"path": C.rel(ckpt), "sha256": C.sha256_file(ckpt)},
        "final_checkpoint": {"path": C.rel(final_ckpt), "sha256": C.sha256_file(final_ckpt)},
        "predictions": {"path": C.rel(out_dir / f"{arm}_predictions.npz"),
                        "sha256": C.sha256_file(out_dir / f"{arm}_predictions.npz")},
        "environment": C.environment(), "git": C.git_state(),
        "regime": "local CPU (remote SSH unavailable); seed 0",
    }
    C.write_json(out_dir / f"{arm}.json", payload)
    print(f"[{arm}] DONE best_ep={best['epoch']} best_valid_native={best['value']:.4f} "
          f"wall={wall:.1f}s params={n_par}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None)
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        for arm in ("A-CONT", "M-CONT", "G-CONT"):
            train(arm, 2, args.threads, C.RUNS / "smoke")
        return
    if args.arm is None:
        raise SystemExit("--arm required")
    arm = args.arm
    if arm not in C.ARMS:
        raise SystemExit(f"unknown arm {arm}")
    out = C.RUNS / arm
    train(arm, args.epochs, args.threads, out)


if __name__ == "__main__":
    main()
