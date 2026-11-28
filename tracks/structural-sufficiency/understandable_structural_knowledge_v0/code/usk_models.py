"""Models, frozen designs and the training loop shared by every USK-v0 model arm.

Design rules that must not drift:

* HIV design: ``[zsize(2) | C(754) | F(3652)]``, structure values frozen at
  ``count / sqrt(n_atoms)``, size terms standardised on official Train and clipped at
  +-10 (the historical Phase-C recipe, reproduced bit-for-bit by ``verification.json``).
* Lipo design: ``[zsize(2) | C | F]`` with the same structure scaling; the size terms
  are standardised on the *Fit* rows of the model being trained.
* checkpoint selection reads only the official Valid primary metric
  (HIV: max ROC-AUC, Lipo: min RMSE in original units), ties -> earlier epoch;
  official Test is evaluated every epoch and stored, never used for any decision.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import usk_common as K

EPOCHS_HIV = 50
EPOCHS_LIPO = 240
BATCH = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP = 5.0
DROPOUT = 0.1
KNOTS = 4
KNOT_QUANTILES = (0.25, 0.50, 0.75, 0.90)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class AdditiveNN(nn.Module):
    """``b + sum_j f_j(x_j)``, ``f_j(x) = a_j x + sum_k v_jk (relu(x-t_jk) - relu(-t_jk))``."""

    def __init__(self, knots: np.ndarray, active: np.ndarray, init_seed: int = K.SEED) -> None:
        super().__init__()
        p = knots.shape[0]
        rng = np.random.default_rng(init_seed)
        a0 = (rng.normal(0.0, 0.01, p) * active).astype(np.float32)
        v0 = (rng.normal(0.0, 0.01, (p, KNOTS)) * active[:, None]).astype(np.float32)
        self.a = nn.Parameter(torch.from_numpy(a0))
        self.v = nn.Parameter(torch.from_numpy(v0))
        self.t = nn.Parameter(torch.from_numpy(knots.astype(np.float32)))
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("active", torch.from_numpy(active.astype(np.float32)))

    def feature_values(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.relu(x.unsqueeze(-1) - self.t) - torch.relu(-self.t)
        return (self.a * x + (self.v * r).sum(-1)) * self.active

    def forward(self, x: torch.Tensor, dropon: bool = True) -> torch.Tensor:
        f = self.feature_values(x)
        if self.training and dropon:
            f = Fn.dropout(f, p=DROPOUT, training=True)
        return self.bias + f.sum(dim=1)


class MLP(nn.Module):
    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(n_in, 128)
        self.h2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, 1)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor, dropon: bool = True) -> torch.Tensor:
        z = self.drop(Fn.relu(self.w1(x))) if (self.training and dropon) else Fn.relu(self.w1(x))
        z = self.drop(Fn.relu(self.h2(z))) if (self.training and dropon) else Fn.relu(self.h2(z))
        return self.out(z).squeeze(-1)


def knot_init(x_fit: np.ndarray, active_floor: int = 1) -> tuple[np.ndarray, np.ndarray]:
    p = x_fit.shape[1]
    knots = np.zeros((p, KNOTS), dtype=np.float32)
    active = np.zeros(p, dtype=bool)
    for j in range(p):
        col = x_fit[:, j]
        nz = col[col != 0]
        if nz.size < active_floor:
            continue
        active[j] = True
        knots[j] = np.quantile(nz, KNOT_QUANTILES).astype(np.float32)
    return knots, active


# ---------------------------------------------------------------------------
# frozen designs
# ---------------------------------------------------------------------------


def hiv_design(fit_vocab: bool = False, rows: np.ndarray | None = None
               ) -> tuple[sp.csr_matrix, dict[str, Any]]:
    hiv = K.HIV()
    sel = np.arange(hiv.n) if rows is None else np.asarray(rows, dtype=np.int64)
    tr = hiv.rows["train"]
    mu = hiv.size_log[tr].mean(axis=0)
    sd = hiv.size_log[tr].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    size = np.clip((hiv.size_log[sel] - mu) / sd, -10.0, 10.0)
    if fit_vocab:
        with np.load(K.DATA / "hiv_fit_vocab_design.npz") as z:
            C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]))
            Fm = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]))
        meta = {"vocabulary": "D_fit-only (frozen MSDS rules refitted on D_fit)",
                "n_coarse": int(C.shape[1]), "n_full": int(Fm.shape[1]),
                "size_mean": mu, "size_std": sd, "size_clip": 10.0}
    else:
        C, Fm = hiv.C, hiv.F
        meta = {"vocabulary": "FROZEN_VOCAB_TRANSDUCTIVE_DIAGNOSTIC (historical Train vocabulary)",
                "n_coarse": K.HIV_N_C, "n_full": K.HIV_N_F,
                "size_mean": mu, "size_std": sd, "size_clip": 10.0}
    X = sp.hstack([sp.csr_matrix(size), C[sel], Fm[sel]], format="csr")
    meta["n_columns"] = int(X.shape[1])
    meta["structure_scale"] = "count / sqrt(n_atoms)"
    return X, meta


def lipo_design(fit_vocab: bool = False, fit_rows: np.ndarray | None = None,
                rows: np.ndarray | None = None) -> tuple[sp.csr_matrix, dict[str, Any]]:
    path = K.DATA / ("lipo_design_cf_fitvocab_v1.npz" if fit_vocab else "lipo_design_cf_v1.npz")
    with np.load(path) as z:
        n = int(z["n_atoms"].size)
        C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]))
        Fm = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]))
        n_atoms = np.asarray(z["n_atoms"], dtype=np.float64)
        n_bonds = np.asarray(z["n_bonds"], dtype=np.float64)
    sel = np.arange(n) if rows is None else np.asarray(rows, dtype=np.int64)
    fit = (K.Lipo().rows["train"] if fit_rows is None else np.asarray(fit_rows, dtype=np.int64))
    size_log = np.column_stack([np.log1p(n_atoms), np.log1p(n_bonds)])
    mu = size_log[fit].mean(axis=0)
    sd = size_log[fit].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    size = np.clip((size_log[sel] - mu) / sd, -10.0, 10.0)
    X = sp.hstack([sp.csr_matrix(size), C[sel], Fm[sel]], format="csr")
    meta = {"vocabulary": ("D_fit-only" if fit_vocab else "official Train"),
            "path": K.rel(path), "n_coarse": int(C.shape[1]), "n_full": int(Fm.shape[1]),
            "n_columns": int(X.shape[1]), "size_mean": mu, "size_std": sd,
            "size_standardised_on": ("D_fit" if fit_rows is not None else "official Train"),
            "size_clip": 10.0, "structure_scale": "count / sqrt(n_atoms)"}
    return X, meta


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def _to_dense(X: sp.csr_matrix) -> np.ndarray:
    return np.ascontiguousarray(X.toarray(), dtype=np.float32)


@torch.no_grad()
def _predict(model: nn.Module, xt: torch.Tensor, rows: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = np.empty(rows.size, dtype=np.float64)
    for s in range(0, rows.size, batch):
        sel = rows[s:s + batch]
        out[s:s + sel.size] = model(xt[sel]).detach().cpu().numpy()
    return out


def train_additive(task: str, arm: str, X: sp.csr_matrix, y: np.ndarray,
                   rows: dict[str, np.ndarray], epochs: int, fit_rows: np.ndarray,
                   out_dir: Path, pair_sampler: Any = None, pair_weight: float = 0.25,
                   source: str = "", extra_meta: dict | None = None,
                   device: str | None = None, select_best: bool = True,
                   init_from: dict | None = None,
                   extra_linear: dict | None = None) -> dict[str, Any]:
    """Train one additive arm; ``fit_rows`` defines the fitting rows (Train or D_fit)."""
    torch.manual_seed(K.SEED)
    np.random.seed(K.SEED)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] {arm} task={task} rows={fit_rows.size} cols={X.shape[1]} dev={dev}", flush=True)
    dense = _to_dense(X)
    xt = torch.from_numpy(dense).to(dev)
    knots, active = knot_init(dense[fit_rows])
    model = AdditiveNN(knots, active).to(dev)
    n_par = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW([{"params": [model.a, model.v, model.bias], "weight_decay": WEIGHT_DECAY},
                             {"params": [model.t], "weight_decay": 0.0}], lr=LR)
    if init_from is not None:
        sd = torch.load(init_from, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict({k: v for k, v in sd.items() if k in model.state_dict()})
    if extra_linear is not None:
        model = ExtraLinear(model, extra_linear["n_base"], extra_linear["n_extra"],
                            extra_linear["meta"]).to(dev)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": params, "weight_decay": WEIGHT_DECAY}], lr=LR)
        n_par = int(sum(p.numel() for p in model.parameters()))
    return _loop(task, arm, model, opt, xt, y, rows, epochs, fit_rows, out_dir,
                 n_par=n_par, pair_sampler=pair_sampler, pair_weight=pair_weight,
                 source=source, extra_meta=extra_meta, dev=dev, select_best=select_best,
                 arch=("b + sum_j f_j(x_j); f_j(x)=a_j x + sum_k v_jk(relu(x-t_jk)-relu(-t_jk)); "
                       "4 learnable knots; dropout(0.1) on single-feature outputs"),
                 knots_init={"quantiles": list(KNOT_QUANTILES),
                             "n_active": int(active.sum()), "n_inactive": int((~active).sum())})


def _loop(task: str, arm: str, model: nn.Module, opt: torch.optim.Optimizer, xt: torch.Tensor,
          y: np.ndarray, rows: dict[str, np.ndarray], epochs: int, fit_rows: np.ndarray,
          out_dir: Path, *, n_par: int, arch: str, source: str,
          extra_meta: dict | None, dev: str, pair_sampler: Any = None,
          pair_weight: float = 0.0, knots_init: dict | None = None,
          select_best: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_fit = fit_rows.size
    if task == "hiv":
        y_raw = np.asarray(y, dtype=np.float64)
        y_t = torch.from_numpy(y_raw[fit_rows].astype(np.float32)).to(dev)
        mu, sd = 0.0, 1.0
    else:
        y_raw = np.asarray(y, dtype=np.float64)
        mu = float(y_raw[fit_rows].mean())
        sd = float(y_raw[fit_rows].std())
        y_t = torch.from_numpy(((y_raw[fit_rows] - mu) / sd).astype(np.float32)).to(dev)
    rng = np.random.default_rng(K.SEED)
    orders = [rng.permutation(n_fit) for _ in range(epochs)]
    pair_rng = np.random.default_rng(K.SEED + 7)
    curve: list[dict[str, Any]] = []
    best = {"epoch": -1, "value": -np.inf if task == "hiv" else np.inf}
    best_state = None
    best_pred: dict[str, np.ndarray] = {}
    last_pred: dict[str, np.ndarray] = {}
    for epoch in range(1, epochs + 1):
        model.train()
        order = orders[epoch - 1]
        tot, seen, n_pairs, pair_tot = 0.0, 0, 0, 0.0
        for start in range(0, n_fit, BATCH):
            sel = order[start:start + BATCH]
            opt.zero_grad(set_to_none=True)
            out = model(xt[fit_rows[sel]])
            if task == "hiv":
                loss = Fn.binary_cross_entropy_with_logits(out, y_t[sel])
            else:
                loss = Fn.mse_loss(out, y_t[sel])
            tot += float(loss.item()) * sel.size
            seen += sel.size
            if pair_sampler is not None:
                a_idx, b_idx = pair_sampler(pair_rng, 64)
                za = model(xt[a_idx], dropon=False)
                zb = model(xt[b_idx], dropon=False)
                if task == "hiv":
                    sgn = torch.sign(torch.from_numpy((y_raw[b_idx] - y_raw[a_idx]).astype(np.float32)).to(dev))
                    ploss = Fn.softplus(-sgn * (zb - za)).mean()
                else:
                    dy = torch.from_numpy(((y_raw[b_idx] - y_raw[a_idx]) / sd).astype(np.float32)).to(dev)
                    ploss = Fn.mse_loss(zb - za, dy)
                loss = loss + pair_weight * ploss
                n_pairs += int(a_idx.size)
                pair_tot += float(ploss.item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
        row: dict[str, Any] = {"epoch": epoch, "fit_loss": tot / seen}
        if pair_sampler is not None:
            row["pair_loss"] = pair_tot / max(1, n_pairs // 64)
        preds: dict[str, np.ndarray] = {}
        for split in K.SPLITS:
            z = _predict(model, xt, rows[split])
            if task == "hiv":
                preds[split] = z
                m = K.hiv_metrics(y_raw[rows[split]], z)
                row[f"{split}_roc_auc"] = m["roc_auc"]
                row[f"{split}_ap"] = m["average_precision"]
                row[f"{split}_bce"] = m["bce"]
                row[f"{split}_brier"] = m["brier"]
            else:
                p = z * sd + mu
                preds[split] = p
                m = K.reg_metrics(y_raw[rows[split]], p)
                row[f"{split}_rmse"] = m["rmse"]
                row[f"{split}_mae"] = m["mae"]
        curve.append(row)
        value = row["valid_roc_auc"] if task == "hiv" else row["valid_rmse"]
        better = value > best["value"] if task == "hiv" else value < best["value"]
        if better or not select_best:
            best = {"epoch": epoch, "value": float(value)}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = {k: v.copy() for k, v in preds.items()}
        last_pred = preds
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            key = "valid_roc_auc" if task == "hiv" else "valid_rmse"
            print(f"[train] {arm} ep{epoch:03d} {key}={row[key]:.4f} "
                  f"train={row['train_roc_auc'] if task == 'hiv' else row['train_rmse']:.4f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "round_id": K.ROUND_ID, "arm": arm, "task": task, "architecture": arch,
        "recipe": {"epochs_planned": epochs, "epochs_run": epochs, "batch_size": BATCH,
                   "optimizer": f"AdamW lr={LR} wd={WEIGHT_DECAY} (knots t: wd=0)",
                   "grad_clip": CLIP, "dropout": DROPOUT, "scheduler": None,
                   "loss": ("binary cross-entropy with logits" if task == "hiv"
                            else "mean squared error on the Fit-standardised target"),
                   "pair_aux": (None if pair_sampler is None else
                                {"weight": pair_weight, "pairs_per_step": 64}),
                   "checkpoint": (("max Valid ROC-AUC" if task == "hiv" else "min Valid RMSE")
                                  + ", ties -> earlier epoch") if select_best
                                 else f"fixed horizon ({epochs} epochs), no checkpoint selection",
                   "selection_reads_test": False,
                   "target_standardisation": {"mean": mu, "std": sd, "fit_rows": int(n_fit)}},
        "seed": K.SEED, "parameters": n_par, "n_fit_rows": int(n_fit),
        "device": dev, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "best_epoch": int(best["epoch"]), "seconds": seconds, "curve": curve,
        "knots_init": knots_init, "source": source,
        "metrics": {s: (K.hiv_metrics(y_raw[rows[s]], best_pred[s]) if task == "hiv"
                        else K.reg_metrics(y_raw[rows[s]], best_pred[s])) for s in K.SPLITS},
        "evidence_label": {"train": "TRAIN", "valid": "VALID", "test": "EXPOSED_DEVELOPMENT_TEST"},
        "git": K.git_state(), "environment": K.environment(),
    }
    if extra_meta:
        payload.update(extra_meta)
    ckpt = out_dir / f"{arm}.pt"
    torch.save({"arm": arm, "task": task, "state_dict": {k: v.detach().cpu()
                                                         for k, v in model.state_dict().items()},
                "meta": {k: v for k, v in payload.items() if k != "curve"}}, ckpt)
    payload["checkpoint"] = {"path": K.rel(ckpt), "sha256": K.sha256_file(ckpt)}
    np.savez_compressed(out_dir / f"{arm}_predictions.npz",
                        **{f"pred_{s}": best_pred[s] for s in K.SPLITS},
                        **{f"last_{s}": last_pred[s] for s in K.SPLITS},
                        rows_train=rows["train"], rows_valid=rows["valid"],
                        rows_test=rows["test"], team=arm)
    import csv

    K.ANALYSIS.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{arm}_curve.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)
    K.write_json(K.ANALYSIS / "model_reports" / f"{arm}.json", payload)
    print(f"[train] {arm} best_epoch={best['epoch']} "
          f"valid={payload['metrics']['valid']} test={payload['metrics']['test']} "
          f"({seconds:.0f}s)", flush=True)
    return payload


def train_mlp(task: str, arm: str, X: sp.csr_matrix, y: np.ndarray,
              rows: dict[str, np.ndarray], epochs: int, fit_rows: np.ndarray,
              out_dir: Path) -> dict[str, Any]:
    torch.manual_seed(K.SEED)
    np.random.seed(K.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dense = _to_dense(X)
    xt = torch.from_numpy(dense).to(dev)
    model = MLP(X.shape[1]).to(dev)
    n_par = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    return _loop(task, arm, model, opt, xt, y, rows, epochs, fit_rows, out_dir,
                 n_par=n_par, source="USK-v0", extra_meta=None, dev=dev,
                 arch="Linear(d,128)->ReLU->Dropout->Linear(128,128)->ReLU->Dropout->Linear(128,1)")


def train_gine(task: str, arm: str, X: sp.csr_matrix, y: np.ndarray,
               rows: dict[str, np.ndarray], epochs: int, fit_rows: np.ndarray,
               out_dir: Path, graphs: list, batch: int = 128) -> dict[str, Any]:
    """Plain GINE reference: OGB Atom/BondEncoder, 5 layers, mean pooling, no extra features."""
    from torch_geometric.loader import DataLoader

    torch.manual_seed(K.SEED)
    np.random.seed(K.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GINE(in_dim=9, edge_dim=3).to(dev)
    n_par = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    y_raw = np.asarray(y, dtype=np.float64)
    if task == "hiv":
        yv = y_raw.astype(np.float32)
        mu, sd = 0.0, 1.0
    else:
        mu = float(y_raw[fit_rows].mean())
        sd = float(y_raw[fit_rows].std())
        yv = ((y_raw - mu) / sd).astype(np.float32)
    for i, g in enumerate(graphs):
        g.y = torch.tensor([yv[i]], dtype=torch.float)
    loader = DataLoader([graphs[i] for i in fit_rows.tolist()], batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(K.SEED))
    eval_list = {s: [graphs[i] for i in rows[s].tolist()] for s in K.SPLITS}
    t0 = time.perf_counter()
    curve, best, best_state, best_pred, last_pred = [], {"epoch": -1,
                                                         "value": -np.inf if task == "hiv" else np.inf}, None, {}, {}
    for epoch in range(1, epochs + 1):
        model.train()
        tot, seen = 0.0, 0
        for batch_data in loader:
            batch_data = batch_data.to(dev)
            opt.zero_grad(set_to_none=True)
            out = model(batch_data)
            loss = (Fn.binary_cross_entropy_with_logits(out, batch_data.y.view(-1)) if task == "hiv"
                    else Fn.mse_loss(out, batch_data.y.view(-1)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            tot += float(loss.item()) * int(batch_data.num_graphs)
            seen += int(batch_data.num_graphs)
        row = {"epoch": epoch, "fit_loss": tot / seen}
        preds = {}
        model.eval()
        with torch.no_grad():
            for s in K.SPLITS:
                dl = DataLoader(eval_list[s], batch_size=512, shuffle=False)
                outs = []
                for bd in dl:
                    bd = bd.to(dev)
                    outs.append(model(bd).detach().cpu().numpy())
                z = np.concatenate(outs)
                if task == "hiv":
                    preds[s] = z
                    m = K.hiv_metrics(y_raw[rows[s]], z)
                    row[f"{s}_roc_auc"] = m["roc_auc"]
                    row[f"{s}_ap"] = m["average_precision"]
                else:
                    p = z * sd + mu
                    preds[s] = p
                    m = K.reg_metrics(y_raw[rows[s]], p)
                    row[f"{s}_rmse"] = m["rmse"]
                    row[f"{s}_mae"] = m["mae"]
        curve.append(row)
        value = row["valid_roc_auc"] if task == "hiv" else row["valid_rmse"]
        better = value > best["value"] if task == "hiv" else value < best["value"]
        if better or not select_best:
            best = {"epoch": epoch, "value": float(value)}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = {k: v.copy() for k, v in preds.items()}
        last_pred = preds
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            key = "valid_roc_auc" if task == "hiv" else "valid_rmse"
            print(f"[gine] {arm} ep{epoch:03d} {key}={row[key]:.4f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{arm}.pt"
    torch.save({"arm": arm, "state_dict": best_state}, ckpt)
    payload = {"round_id": K.ROUND_ID, "arm": arm, "task": task,
               "architecture": ("OGB AtomEncoder/BondEncoder, 5 GINEConv layers hidden=128, "
                                "2-layer MLP + BatchNorm + ReLU per layer, dropout 0.1, "
                                "graph mean pooling, 128->64->1 readout"),
               "recipe": {"epochs": epochs, "batch_size": batch,
                          "optimizer": f"AdamW lr={LR} wd={WEIGHT_DECAY}", "grad_clip": CLIP,
                          "loss": "BCE with logits" if task == "hiv" else
                                  "MSE on Fit-standardised target",
                          "checkpoint": ("max Valid ROC-AUC" if task == "hiv" else "min Valid RMSE"),
                          "selection_reads_test": False},
               "seed": K.SEED, "parameters": n_par, "n_fit_rows": int(fit_rows.size),
               "device": dev, "gpu_name": (torch.cuda.get_device_name(0)
                                           if torch.cuda.is_available() else None),
               "best_epoch": int(best["epoch"]), "seconds": seconds, "curve": curve,
               "target_standardisation": {"mean": mu, "std": sd},
               "metrics": {s: (K.hiv_metrics(y_raw[rows[s]], best_pred[s]) if task == "hiv"
                               else K.reg_metrics(y_raw[rows[s]], best_pred[s])) for s in K.SPLITS},
               "evidence_label": {"train": "TRAIN", "valid": "VALID",
                                  "test": "EXPOSED_DEVELOPMENT_TEST"},
               "checkpoint": {"path": K.rel(ckpt), "sha256": K.sha256_file(ckpt)},
               "git": K.git_state(), "environment": K.environment()}
    np.savez_compressed(out_dir / f"{arm}_predictions.npz",
                        **{f"pred_{s}": best_pred[s] for s in K.SPLITS},
                        **{f"last_{s}": last_pred[s] for s in K.SPLITS},
                        rows_train=rows["train"], rows_valid=rows["valid"],
                        rows_test=rows["test"], arm=arm)
    import csv

    with (out_dir / f"{arm}_curve.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)
    K.write_json(K.ANALYSIS / "model_reports" / f"{arm}.json", payload)
    print(f"[gine] {arm} best_epoch={best['epoch']} "
          f"valid={payload['metrics']['valid']} test={payload['metrics']['test']} "
          f"({seconds:.0f}s)", flush=True)
    return payload


# ---------------------------------------------------------------------------
# GINE
# ---------------------------------------------------------------------------


def _mlp_block(hidden: int, dropout: float) -> nn.Module:
    return nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))


class ExtraLinear(nn.Module):
    """``z = base(x[:, :n_base]) + Linear(extra)(x[:, n_base:])``, linear zero-initialised.

    At epoch 0 the output is identical to the base model, so any later difference is
    produced by the extra block only.
    """

    def __init__(self, base: nn.Module, n_base: int, n_extra: int,
                 meta: dict[str, Any]) -> None:
        super().__init__()
        self.base = base
        self.n_base = n_base
        self.meta = meta
        self.lin = nn.Linear(n_extra, 1)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x: torch.Tensor, dropon: bool = True) -> torch.Tensor:
        z = self.base(x[:, : self.n_base], dropon=dropon)
        if self.n_base < x.shape[1]:
            z = z + self.lin(x[:, self.n_base:]).squeeze(-1)
        return z


class GINE(nn.Module):
    def __init__(self, in_dim: int = 9, edge_dim: int = 3, hidden: int = 128, layers: int = 5,
                 dropout: float = 0.1) -> None:
        super().__init__()
        from torch_geometric.nn import GINEConv

        self.atom_emb = nn.ModuleList([nn.Embedding(n, hidden) for n in
                                       (119, 4, 12, 12, 6, 6, 7, 2, 2)])
        self.bond_emb = nn.ModuleList([nn.Embedding(n, hidden) for n in (5, 6, 2)])
        self.atom_lin = nn.Linear(hidden, hidden)
        self.bond_lin = nn.Linear(hidden, hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(GINEConv(_mlp_block(hidden, dropout), edge_dim=hidden))
            self.norms.append(nn.BatchNorm1d(hidden))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, data) -> torch.Tensor:
        from torch_geometric.nn import global_mean_pool

        h = sum(emb(data.x[:, i].long()) for i, emb in enumerate(self.atom_emb))
        h = self.atom_lin(h)
        e = sum(emb(data.edge_attr[:, i].long()) for i, emb in enumerate(self.bond_emb))
        e = self.bond_lin(e)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(Fn.relu(norm(conv(h, data.edge_index, e))))
        g = global_mean_pool(h, data.batch)
        return self.head(g).view(-1)
