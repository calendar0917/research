"""Unified reader training for Route A / Route B arms (frozen recipe from configs/frozen.json).

Arms
----
``COUNT-MLP``      frozen NORM count design (1529 columns)
``A-BAG-MLP``      ``Z_BAG`` (per-landmark count / bucket / Morgan / size coordinates)
``A-ATOM-MLP``     ``Z_ATOM`` (pi_A alignment statistics, no motif identity)
``A-A-MOTIF-MLP``  ``Z_A-MOTIF`` (full generic statistics of pi_A)
``A-C-MOTIF-MLP``  ``Z_C-MOTIF`` (identical fields, pi_C)
``COUNT+*``        the frozen count design concatenated with one reference family
``B-ATOM``         role fields of pi_A with the occurrence block zeroed
``B-ROLE-A``       role fields of pi_A
``B-ROLE-C``       role fields of pi_C
``B-ROLE-C-ERASE`` role fields of pi_C with each occurrence field replaced by its
                   within-(landmark, FULL type) mean
``B-ROLE-A-ERASE`` the same erasure applied to pi_A

Recipe (frozen): seed 0, AdamW lr 1e-3 wd 1e-4, batch 128, dropout 0.1, grad clip 5,
max 240 epochs, no scheduler, no early stopping, D_fit mean/std target standardisation,
checkpoint = minimum Official Valid RMSE over all epochs (ties: earliest epoch), and
every epoch evaluates D_fit / D_check / Official Train / Official Valid in full.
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
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K
import scg_features as F
import scg_role as R

SPLITS = ("fit", "check", "train", "valid")
ROLE_ARMS = ("B-ATOM", "B-ROLE-A", "B-ROLE-C", "B-ROLE-C-ERASE", "B-ROLE-A-ERASE",
             "B-OTHER")


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------


def load_cache() -> dict:
    path = C.CACHE / "landmark_pairs.npz"
    if not path.exists():
        import phase2_cache as P2

        P2.main()
    return K.load(path)


def landmarks() -> np.ndarray:
    return np.asarray(C.read_json(C.ANALYSIS / "landmark_manifest.json")["rows"], dtype=np.int64)


def build_features(arm: str, which: str | None = None) -> tuple[np.ndarray, dict]:
    """Feature matrix for one arm (all 4200 rows) plus metadata for the reader."""
    cache = load_cache()
    lm = landmarks()
    if which is None:
        base = arm.split("+")[0] if "+" in arm else arm
        if arm in ("A-COUNT-RIDGE", "COUNT-MLP"):
            which = "count"
        elif arm.startswith("COUNT+"):
            which = {"BAG": "bag", "ATOM": "atom", "AMOTIF": "amotif",
                     "CMOTIF": "cmotif"}[arm.split("+")[1].split("-")[0]]
        elif arm in ("A-BAG-MLP",):
            which = "bag"
        elif arm in ("A-ATOM-MLP",):
            which = "atom"
        elif arm in ("A-A-MOTIF-MLP",):
            which = "amotif"
        elif arm in ("A-C-MOTIF-MLP",):
            which = "cmotif"
        elif base in ROLE_ARMS:
            which = "role"
        else:
            raise ValueError(f"unknown arm {arm}")
    rows = np.arange(C.lipo().n, dtype=np.int64)
    meta: dict = {"arm": arm, "which": which, "rows": rows.size}
    if which == "count":
        X = F.count_design(rows).astype(np.float32)
        meta.update({"family": "dense", "slices": None, "dim": int(X.shape[1])})
        return X, meta
    if which in ("bag", "atom", "amotif", "cmotif"):
        X, names = F.landmark_features(cache, rows, lm, which)
        if arm.startswith("COUNT+"):
            Xc = F.count_design(rows)
            X = np.hstack([Xc, X])
            meta.update({"family": "dense", "slices": None, "dim": int(X.shape[1]),
                         "concatenated": [which, "count"]})
            return X.astype(np.float32), meta
        meta.update({"family": "dense", "slices": None, "dim": int(X.shape[1]),
                     "n_landmarks": int(lm.size), "field_names": names[:40]})
        return X.astype(np.float32), meta
    if which == "role":
        layout = R.landmark_layout(lm)
        tag = "C" if arm.startswith(("B-ROLE-C", "B-OTHER")) else "A"
        cache_path = C.CACHE / f"role_{tag}.npy"
        if cache_path.exists():
            X = np.load(cache_path)
        else:
            t = time.perf_counter()
            X = R.role_matrix(cache, rows, lm, tag, layout)
            np.save(cache_path, X)
            print(f"[role] built {tag} matrix {X.shape} in {time.perf_counter() - t:.0f}s",
                  flush=True)
        slices = [b["atom_slice"][1] - b["atom_slice"][0] + b["bond_slice"][1] -
                  b["bond_slice"][0] + b["occ_slice"][1] - b["occ_slice"][0]
                  for b in layout["blocks"]]
        info_erase = None
        if arm in ("B-ATOM", "B-ROLE-C-ERASE", "B-ROLE-A-ERASE"):
            if arm == "B-ATOM":
                X = X.copy()
                for b in layout["blocks"]:
                    X[:, b["occ_slice"][0]:b["occ_slice"][1]] = 0.0
                info_erase = {"kind": "occurrence-block-zeroed", "n_groups": 0}
            else:
                X, info_erase = R.erase_roles(X, layout)
        meta.update({"family": "role", "slices": slices, "dim": int(X.shape[1]),
                     "n_landmarks": int(lm.size), "erasure": info_erase,
                     "layout_dim": int(layout["dim"]),
                     "atom_fields": R.ATOM_FIELDS, "bond_fields": R.BOND_FIELDS,
                     "occ_fields": R.OCC_FIELDS})
        return X.astype(np.float32), meta
    raise ValueError(which)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class DenseReader(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RoleReader(nn.Module):
    """Frozen per-landmark projection reader (Linear(d_l,64)-ReLU -> concat -> MLP)."""

    def __init__(self, slices, per_landmark: int = 64, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.slices = list(slices)
        offsets = np.cumsum([0] + self.slices)
        self.offsets = [int(x) for x in offsets]
        self.proj = nn.ModuleList([nn.Linear(int(s), per_landmark) for s in self.slices])
        d = per_landmark * len(self.slices)
        self.head = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, x):
        parts = [torch.relu(p(x[:, self.offsets[i]:self.offsets[i + 1]]))
                 for i, p in enumerate(self.proj)]
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def n_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def param_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def train_arm(arm: str, epochs: int, device: str, out_root: Path, threads: int = 8,
              save: bool = True, which: str | None = None, seed: int = C.SEED) -> dict:
    torch.set_num_threads(int(threads))
    sp = C.splits()
    y = C.targets().astype(np.float64)
    fit = np.asarray(sp["fit"], dtype=np.int64)
    X, meta = build_features(arm, which)
    d = X.shape[1]
    mu = X[fit].mean(axis=0)
    sd = X[fit].std(axis=0)
    keep = sd > 1e-8
    sd = np.where(keep, sd, 1.0)
    Z = np.ascontiguousarray((X - mu) / sd, dtype=np.float32)
    Z[:, ~keep] = 0.0
    ymu, ysd = float(y[fit].mean()), float(y[fit].std())
    t = torch.from_numpy((y - ymu) / ysd).float()
    Xt = torch.from_numpy(Z)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    if meta["family"] == "role":
        model = RoleReader(meta["slices"])
    else:
        model = DenseReader(d)
    model = model.to(device)
    n_par = n_parameters(model)
    init_hash = param_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    idx = {s: torch.from_numpy(np.asarray(sp[s], dtype=np.int64)) for s in SPLITS}
    Xt_dev = Xt.to(device)
    t_dev = t.to(device)
    fit_dev = idx["fit"].to(device)
    rng = np.random.default_rng(seed)
    curve = []
    best = {"valid_rmse": float("inf"), "epoch": -1, "state": None, "pred": None}
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(fit.size))
        for b in range(0, fit.size, 128):
            sel = fit_dev[perm[b:b + 128]]
            opt.zero_grad()
            out = model(Xt_dev[sel])
            loss = nn.functional.mse_loss(out, t_dev[sel])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xt_dev).cpu().numpy().astype(np.float64) * ysd + ymu
        row = {"epoch": epoch, "train_loss": float(loss.item())}
        for s in SPLITS:
            r = np.asarray(sp[s], dtype=np.int64)
            row[f"{s}_rmse"] = float(np.sqrt(np.mean((pred[r] - y[r]) ** 2)))
        curve.append(row)
        if row["valid_rmse"] < best["valid_rmse"] - 1e-12:
            best = {"valid_rmse": row["valid_rmse"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "pred": pred.copy()}
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"[{arm}] ep{epoch:03d} fit={row['fit_rmse']:.4f} "
                  f"check={row['check_rmse']:.4f} train={row['train_rmse']:.4f} "
                  f"valid={row['valid_rmse']:.4f} best_valid={best['valid_rmse']:.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    seconds = time.perf_counter() - t0
    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        pred_best = model(Xt_dev).cpu().numpy().astype(np.float64) * ysd + ymu
    final_pred = pred
    metrics = {}
    for s in SPLITS:
        r = np.asarray(sp[s], dtype=np.int64)
        m = C.reg_metrics(y[r], pred_best[r], ref_mean=float(y[fit].mean()))
        m["rmse_final_epoch"] = float(np.sqrt(np.mean((final_pred[r] - y[r]) ** 2)))
        metrics[s] = m
    # secondary metrics on D_check / Valid
    for s in ("check", "valid"):
        r = np.asarray(sp[s], dtype=np.int64)
        q = np.quantile(y[fit], [0.25, 0.5, 0.75])
        metrics[s]["q50_auc"] = C.q50_auc(y[r], pred_best[r], float(np.median(y[fit])))
        try:
            metrics[s]["same_q4_direction"] = C.same_q4_accuracy(y[r], pred_best[r], q)
        except Exception:
            metrics[s]["same_q4_direction"] = float("nan")
    payload = {"round_id": C.ROUND_ID, "arm": arm, "feature_meta": meta,
               "architecture": ("Linear(d,128)-ReLU-Dropout-Linear(128,128)-ReLU-Dropout-"
                                "Linear(128,1)" if meta["family"] == "dense" else
                                "per-landmark Linear(d_l,64)-ReLU -> concat -> "
                                "Linear(64L,128)-ReLU-Dropout-Linear(128,128)-ReLU-Dropout-"
                                "Linear(128,1)"),
               "recipe": C.FROZEN["reader"], "seed": seed, "parameters": n_par,
               "init_hash": init_hash, "device": device,
               "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
               "best_epoch": int(best["epoch"]), "seconds": float(seconds),
               "epochs_ran": int(len(curve)),
               "target_standardisation": {"mean": ymu, "std": ysd},
               "n_dropped_constant_columns": int((~keep).sum()),
               "metrics": metrics, "curve": curve,
               "environment": C.environment()}
    if save:
        out = Path(out_root) / arm
        out.mkdir(parents=True, exist_ok=True)
        ckpt = out / f"{arm}.pt"
        torch.save({"arm": arm, "state_dict": best["state"], "meta": meta}, ckpt)
        payload["checkpoint"] = {"path": C.rel(ckpt), "sha256": C.sha256_file(ckpt)}
        np.savez_compressed(out / f"{arm}_predictions.npz",
                            pred_all_best=pred_best, pred_all_final=final_pred,
                            rows_all=np.arange(y.size), arm=arm,
                            best_epoch=best["epoch"])
        with (out / f"{arm}_curve.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
            w.writeheader()
            w.writerows(curve)
        payload.pop("curve", None)
        C.write_json(out / f"{arm}_report.json", payload)
    payload["predictions"] = pred_best
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--epochs", type=int, default=240)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(C.RUNS / "lipo"))
    ap.add_argument("--which", default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    out = train_arm(a.arm, a.epochs, dev, Path(a.out), threads=a.threads,
                    which=a.which, seed=C.SEED if a.seed is None else a.seed)
    m = out["metrics"]
    print(json.dumps({"arm": a.arm, "params": out["parameters"], "device": dev,
                      "fit": round(m["fit"]["rmse"], 4), "check": round(m["check"]["rmse"], 4),
                      "valid": round(m["valid"]["rmse"], 4),
                      "best_epoch": out["best_epoch"], "seconds": round(out["seconds"], 1)},
                     indent=1))


if __name__ == "__main__":
    main()
