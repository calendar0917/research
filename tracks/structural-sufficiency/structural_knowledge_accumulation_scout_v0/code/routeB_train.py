"""Route B — MolHIV count-only MLP, one arm per invocation (GPU/CPU).

H-FROZEN  : 754 COARSE + 3652 FULL + 2 Train-standardised size features
H-ALL     : H-FROZEN + every Train-visible FULL type (zero-initialised)
H-SUPPORTED: H-FROZEN + Train-visible FULL types with doc_freq>=5 and
             scaffold_freq>=3 (zero-initialised)

Architecture:
    first layer (input -> 128) -> ReLU -> Dropout(0.1)
    -> Linear(128,128) -> ReLU -> Dropout(0.1) -> Linear(128,1)

The first layer is evaluated as an embedding-bag over sparse count columns plus
a dense 2-column size term; mathematically identical to ``Linear(input_dim,128)``
on the concatenated input.  Shared columns/initial weights are identical across
arms (same RNG stream, same construction order); extra TAIL columns start at 0.

Recipe: seed 0, AdamW lr 1e-3, wd 1e-4, batch 256, dropout 0.1, clip 5, no
scheduler, class-balanced BCE from Official Train only, <=50 epochs, checkpoint
= best Valid ROC-AUC (ties earliest).  Valid ROC-AUC never enters gradients.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

import skascout_common as K


def load_arm(name: str) -> dict:
    lab = np.load(K.DATA / "hiv_labels_allowed.npz", allow_pickle=False)
    y = np.asarray(lab["y"], np.int8)
    n_atoms = np.asarray(lab["n_atoms"], np.int64)
    n_bonds = np.asarray(lab["n_bonds"], np.int64)
    split_code = np.asarray(lab["split_code"], np.int8)
    train = split_code == 0
    valid = split_code == 1

    path = {"FROZEN": "hiv_core_sparse.npz", "ALL": "hiv_all_sparse.npz",
            "SUPPORTED": "hiv_supported_sparse.npz"}[name]
    z = np.load(K.DATA / path, allow_pickle=False)
    shape = tuple(int(v) for v in z["shape"])
    X = sp.csr_matrix((np.asarray(z["data"], np.float32),
                       np.asarray(z["indices"], np.int64),
                       np.asarray(z["indptr"], np.int64)), shape=shape)
    n_coarse = int(z["n_coarse"]) if "n_coarse" in z else 754
    n_full = int(z["n_full"]) if "n_full" in z else 3652
    n_tail = int(z["n_tail"]) if "n_tail" in z else 0
    z.close()
    assert X.shape[1] == n_coarse + n_full + n_tail
    size = K.hiv_size_block(n_atoms, n_bonds, train)
    return {"y": y, "train": train, "valid": valid, "X": X, "size": size,
            "n_coarse": n_coarse, "n_full": n_full, "n_tail": n_tail}


def sparse_batch(X: sp.csr_matrix, idx: np.ndarray, device) -> torch.Tensor:
    Xb = X[idx]
    crow = torch.from_numpy(np.asarray(Xb.indptr, np.int64))
    col = torch.from_numpy(np.asarray(Xb.indices, np.int64))
    val = torch.from_numpy(np.asarray(Xb.data, np.float32))
    return torch.sparse_csr_tensor(crow, col, val,
                                   size=(int(idx.size), X.shape[1]), device=device)


def build_model(n_shared: int, n_extra: int) -> nn.Module:
    torch.manual_seed(K.SEED)

    class SparseMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = nn.Linear(2 + n_shared, K.HIDDEN)
            self.h2 = nn.Linear(K.HIDDEN, K.HIDDEN)
            self.out = nn.Linear(K.HIDDEN, 1)
            self.drop = nn.Dropout(K.DROPOUT)
            self.extra = (nn.Linear(n_extra, K.HIDDEN, bias=False)
                          if n_extra > 0 else None)
            if self.extra is not None:
                nn.init.zeros_(self.extra.weight)

        def forward(self, x_size, xs_shared, xs_extra=None):
            z = torch.nn.functional.linear(x_size, self.first.weight[:, :2],
                                           self.first.bias)
            z = z + torch.sparse.mm(xs_shared, self.first.weight[:, 2:].t())
            if self.extra is not None and xs_extra is not None:
                z = z + torch.sparse.mm(xs_extra, self.extra.weight.t())
            z = self.drop(torch.relu(z))
            z = self.drop(torch.relu(self.h2(z)))
            return self.out(z).squeeze(-1)

    return SparseMLP()


def split_struct(X: sp.csr_matrix, n_shared: int):
    shared = X[:, :n_shared].tocsr()
    extra = X[:, n_shared:].tocsr() if X.shape[1] > n_shared else None
    return shared, extra


def evaluate(model, Xsh, Xex, size, y, rows, device, batch=4096) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    model.eval()
    out = np.empty(rows.size, np.float64)
    with torch.no_grad():
        for start in range(0, rows.size, batch):
            sel = rows[start:start + batch]
            xs = torch.from_numpy(size[sel]).to(device)
            xh = sparse_batch(Xsh, sel, device)
            xq = sparse_batch(Xex, sel, device) if Xex is not None else None
            out[start:start + sel.size] = model(xs, xh, xq).detach().cpu().numpy()
    p = 1.0 / (1.0 + np.exp(-np.clip(out, -60, 60)))
    yy = y[rows]
    return {"logit": out, "n": int(rows.size),
            "roc_auc": float(roc_auc_score(yy, p)),
            "ap": float(average_precision_score(yy, p)),
            "bce": float(np.mean(np.logaddexp(0.0, out) - yy * out))}


def class_weights(y_train: np.ndarray) -> tuple[np.ndarray, dict]:
    pos = float(y_train.sum())
    neg = float(y_train.size - pos)
    w_pos = 0.5 * y_train.size / pos
    w_neg = 0.5 * y_train.size / neg
    w = np.where(y_train > 0, w_pos, w_neg).astype(np.float32)
    assert abs(float(w.mean()) - 1.0) < 1e-6
    return w, {"pos_weight": w_pos, "neg_weight": w_neg,
               "mean": float(w.mean()), "fit_on": "Official Train only"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["FROZEN", "ALL", "SUPPORTED"])
    ap.add_argument("--epochs", type=int, default=K.EPOCHS_DEFAULT)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--profile-batches", type=int, default=0,
                    help="if >0, time only this many train batches and stop")
    args = ap.parse_args()

    out_dir = K.RUNS / (args.out_dir or f"hiv-{args.arm.lower()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    A = load_arm(args.arm)
    y, train, valid = A["y"], A["train"], A["valid"]
    X = A["X"]
    n_shared = A["n_coarse"] + A["n_full"]        # 4406
    Xsh, Xex = split_struct(X, n_shared)
    tr_rows = np.where(train)[0]
    va_rows = np.where(valid)[0]
    n_extra = 0 if Xex is None else Xex.shape[1]

    w, wmeta = class_weights(y[train])
    w_global = np.ones(y.size, np.float32)
    w_global[train] = w
    model = build_model(n_shared, n_extra).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    first_params = int(model.first.weight.numel() + model.first.bias.numel() +
                       (model.extra.weight.numel() if model.extra is not None else 0))

    # pre-training function-preservation check on a fixed molecule sample
    sample = np.concatenate([tr_rows[:64], va_rows[:64]])
    with torch.no_grad():
        model.eval()
        z0 = model(torch.from_numpy(A["size"][sample]).to(device),
                   sparse_batch(Xsh, sample, device),
                   sparse_batch(Xex, sample, device) if Xex is not None else None)
        pre_hash = K.P.U.array_sha256(z0.detach().cpu().numpy().astype(np.float64))
        del z0
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=K.LR, weight_decay=K.WEIGHT_DECAY)
    w_t = torch.from_numpy(w_global).to(device)
    y_t = torch.from_numpy(y.astype(np.float32)).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    curve, best = [], {"auc": -1.0, "epoch": -1, "state": None}
    times = []
    n_train = tr_rows.size
    for epoch in range(1, args.epochs + 1):
        e0 = time.perf_counter()
        rng = np.random.default_rng(1000 + epoch)
        perm = rng.permutation(n_train)
        tot, seen = 0.0, 0
        model.train()
        for start in range(0, n_train, K.BATCH):
            sel = tr_rows[perm[start:start + K.BATCH]]
            xs = torch.from_numpy(A["size"][sel]).to(device)
            xh = sparse_batch(Xsh, sel, device)
            xq = sparse_batch(Xex, sel, device) if Xex is not None else None
            logit = model(xs, xh, xq)
            loss = ((torch.nn.functional.binary_cross_entropy_with_logits(
                logit, y_t[sel], reduction="none")) * w_t[sel]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), K.CLIP)
            opt.step()
            tot += float(loss.item()) * sel.size
            seen += sel.size
            if args.profile_batches and seen >= args.profile_batches * K.BATCH:
                break
        t_train = time.perf_counter() - e0
        te0 = time.perf_counter()
        mtr = evaluate(model, Xsh, Xex, A["size"], y, tr_rows, device)
        mva = evaluate(model, Xsh, Xex, A["size"], y, va_rows, device)
        t_eval = time.perf_counter() - te0
        times.append({"epoch": epoch, "train_seconds": t_train,
                      "eval_seconds": t_eval})
        rec = {"epoch": epoch, "train_loss": tot / max(seen, 1),
               "train_auc": mtr["roc_auc"], "train_ap": mtr["ap"],
               "train_bce": mtr["bce"], "valid_auc": mva["roc_auc"],
               "valid_ap": mva["ap"], "valid_bce": mva["bce"],
               "train_seconds": t_train, "eval_seconds": t_eval}
        curve.append(rec)
        print(f"[{args.arm}] ep{epoch:02d} train_loss={rec['train_loss']:.4f} "
              f"train_auc={rec['train_auc']:.4f} valid_auc={rec['valid_auc']:.4f} "
              f"valid_ap={rec['valid_ap']:.4f} ({t_train:.1f}s+{t_eval:.1f}s)",
              flush=True)
        if mva["roc_auc"] > best["auc"]:
            best = {"auc": mva["roc_auc"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()},
                    "train": mtr, "valid": mva}
        if args.profile_batches and epoch == 1:
            break

    wall = time.perf_counter() - t0
    peak = {}
    if device.type == "cuda":
        peak = {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                "device": torch.cuda.get_device_name(device)}

    # fixed-epoch and final metrics + row-level predictions
    model.load_state_dict(best["state"])
    pred_best_tr = evaluate(model, Xsh, Xex, A["size"], y, tr_rows, device)
    pred_best_va = evaluate(model, Xsh, Xex, A["size"], y, va_rows, device)
    fixed = {}
    for ep in (10, 20, args.epochs):
        row = next((r for r in curve if r["epoch"] == ep), None)
        if row is not None:
            fixed[str(ep)] = row
    final_row = curve[-1]

    ckpt = out_dir / "best.pt"
    torch.save({"state_dict": best["state"], "arm": args.arm,
                "best_epoch": best["epoch"], "valid_auc": best["auc"],
                "n_shared": n_shared, "n_extra": n_extra,
                "columns": X.shape[1], "recipe": {
                    "seed": K.SEED, "epochs": args.epochs, "batch": K.BATCH,
                    "lr": K.LR, "weight_decay": K.WEIGHT_DECAY,
                    "dropout": K.DROPOUT, "clip": K.CLIP}}, ckpt)
    np.savez_compressed(
        out_dir / "predictions.npz",
        train_rows=tr_rows, valid_rows=va_rows,
        y_train=y[tr_rows], y_valid=y[va_rows],
        best_train_logit=pred_best_tr["logit"], best_valid_logit=pred_best_va["logit"],
        best_epoch=np.asarray(best["epoch"], np.int64))
    np.savez_compressed(out_dir / "curve.npz",
                        **{k2: np.asarray([r[k2] for r in curve])
                           for k2 in curve[0]})

    meta = {
        "arm": args.arm, "round_id": K.ROUND_ID, "seed": K.SEED,
        "device": str(device), "gpu": peak.get("device"),
        "columns": int(X.shape[1]), "n_shared": int(n_shared),
        "n_tail": int(n_extra), "n_params": n_params,
        "first_layer_params": first_params,
        "nnz_shared": int(Xsh.nnz), "nnz_extra": int(Xex.nnz) if Xex is not None else 0,
        "dtype": "float32", "size_block": "Train-only standardised log1p sizes",
        "pretrain_logit_sha256_sample128": pre_hash,
        "class_weights": wmeta,
        "epochs_run": len(curve), "epochs_planned": args.epochs,
        "best_epoch": int(best["epoch"]), "best_valid_auc": float(best["auc"]),
        "best_train": {k2: v for k2, v in best["train"].items() if k2 != "logit"},
        "best_valid": {k2: v for k2, v in best["valid"].items() if k2 != "logit"},
        "fixed_epochs": fixed, "final_epoch": final_row,
        "wall_seconds": float(wall),
        "train_seconds_total": float(sum(t["train_seconds"] for t in times)),
        "eval_seconds_total": float(sum(t["eval_seconds"] for t in times)),
        "seconds_per_epoch_median": float(np.median(
            [t["train_seconds"] + t["eval_seconds"] for t in times])),
        "peak_memory": peak,
        "checkpoint": K.rel(ckpt), "checkpoint_sha256": K.sha256_file(ckpt),
        "predictions": K.rel(out_dir / "predictions.npz"),
        "predictions_sha256": K.sha256_file(out_dir / "predictions.npz"),
        "git": K.git_state(), "environment": K.environment(),
        "profile_only": bool(args.profile_batches),
    }
    K.write_json(out_dir / "report.json", meta)
    print(f"[{args.arm}] done best_ep={best['epoch']} valid_auc={best['auc']:.4f} "
          f"wall={wall:.1f}s cols={X.shape[1]} params={n_params}", flush=True)


if __name__ == "__main__":
    main()
