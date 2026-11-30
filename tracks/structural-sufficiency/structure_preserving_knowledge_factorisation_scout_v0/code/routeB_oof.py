"""Route B — three-fold OOF core models (GPU), original A-INV-NORM recipe.

Same inventory / same 128x2 ReLU+dropout reader / same SPBA-LSCF recipe / seed 0 /
240 epochs.  Fold-train rows only enter the loss; the held-out fold never enters
the loss or the checkpoint selection (Official Valid selects the checkpoint).
Target scaler and fold-train unsupported input columns are fold-local.

Saves held-out fold, D_check and Official Valid predictions per fold.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

import spkf_common as P
import sucb_mlp as M
import lscf_common as L
import spba_common as C


def lr_at(step: int, warmup: int, total: int, peak: float, minimum: float) -> float:
    if warmup > 0 and step < warmup:
        return float(peak) * (step + 1) / float(warmup)
    p = (step - warmup) / max(1, total - warmup)
    p = min(1.0, max(0.0, p))
    return float(minimum) + 0.5 * (float(peak) - float(minimum)) * (1.0 + math.cos(math.pi * p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    tag = f"OOF-NORM-fold{args.fold}"
    t0 = time.perf_counter()

    D, d = P.frozen_design("A-INV-NORM")
    idx = P.split_index()
    fit = idx["fit"]
    fold = P.fit_fold_labels()
    y = P.labels()
    n_size = int(d["size"].shape[1])
    tr_local = fit[fold != args.fold]
    te_local = fit[fold == args.fold]

    # fold-train unsupported input columns are fixed to zero everywhere
    struct = D[:, n_size:]
    sup = np.asarray((struct[tr_local] != 0).any(axis=0)).ravel()
    D = D.copy()
    D[:, n_size:][:, ~sup] = 0.0
    zeroed = int((~sup).sum())

    mu = float(y[tr_local].mean())
    sd = float(y[tr_local].std())
    yz = (y - mu) / sd
    rc = dict(L.RECIPE)
    epochs = int(args.epochs or rc["epochs"])
    bs = int(rc["batch_molecules"])
    spe = int(math.ceil(tr_local.size / bs))
    warm = int(rc.get("warmup_epochs", 0)) * spe
    total = epochs * spe
    torch.manual_seed(P.SEED)
    np.random.seed(P.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(P.SEED)
    arm = M.DenseArm(D, {"input_dim": int(D.shape[1])}, args.device)
    print(f"[{tag}] design={D.shape} zeroed_cols={zeroed} fold_train={tr_local.size} "
          f"heldout={te_local.size} device={args.device}", flush=True)

    rng = np.random.default_rng(L.SEED + 101)
    orders = [rng.permutation(tr_local.size) for _ in range(epochs)]
    eval_rows_all = np.arange(D.shape[0])
    best, step = None, 0
    curve = []
    for epoch in range(1, epochs + 1):
        order = orders[epoch - 1]
        tot, seen = 0.0, 0
        for start in range(0, tr_local.size, bs):
            sel = order[start:start + bs]
            lr = lr_at(step, warm, total, float(rc["peak_lr"]), float(rc["min_lr"]))
            loss, _ = arm.step(tr_local[sel], yz[tr_local[sel]], lr)
            tot += loss * sel.size
            seen += sel.size
            step += 1
        pred = arm.predict(eval_rows_all) * sd + mu
        v = float(np.sqrt(np.mean((pred[idx["valid"]] - y[idx["valid"]]) ** 2)))
        h = float(np.sqrt(np.mean((pred[te_local] - y[te_local]) ** 2)))
        curve.append({"epoch": epoch, "fit_loss": tot / seen, "valid_rmse": v,
                      "heldout_rmse": h})
        if v < (best["valid_rmse"] if best else float("inf")) - 1e-12:
            best = {"epoch": epoch, "valid_rmse": v, "state": arm.state()}
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"[{tag}] ep{epoch:03d} loss={tot / seen:.4f} "
                  f"heldout={h:.4f} valid={v:.4f} best={best['valid_rmse']:.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    arm.load(best["state"])
    pred = arm.predict(eval_rows_all) * sd + mu
    secs = time.perf_counter() - t0
    out = P.RUNS / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"tag": tag, "state_dict": best["state"], "best_epoch": best["epoch"],
                "recipe": rc, "fold": args.fold}, out / "best.pt")
    np.savez_compressed(out / "predictions.npz", row_id=P.allowed_rows(), pred=pred,
                        fold=args.fold, fold_train_rows=P.allowed_rows()[tr_local],
                        heldout_rows=P.allowed_rows()[te_local],
                        best_epoch=np.asarray(best["epoch"]),
                        target_mean=np.asarray(mu), target_std=np.asarray(sd),
                        zeroed_cols=np.asarray(zeroed), support_mask=sup)
    met = {}
    groups = {"fold_train": tr_local, "fold_heldout": te_local,
              "check": idx["check"], "train": idx["train"], "valid": idx["valid"]}
    for s, rows in groups.items():
        met[s] = C.point_metrics(y[rows], pred[rows])
    P.write_json(out / "report.json", {
        "tag": tag, "fold": args.fold, "recipe": rc, "epochs": epochs,
        "steps_per_epoch": spe, "n_fold_train": int(tr_local.size),
        "n_heldout": int(te_local.size), "target_mean": mu, "target_std": sd,
        "zeroed_fold_unsupported_columns": zeroed, "input_dim": int(D.shape[1]),
        "best_epoch": int(best["epoch"]), "seconds": secs, "gpu_hours": secs / 3600.0,
        "device": args.device, "metrics": met, "curve": curve,
        "environment": P.environment(), "git": P.git_state(),
        "evidence": {"fold_heldout": "no label used in loss or checkpoint selection",
                     "valid": "Official Valid (checkpoint selection)",
                     "check": "D_check (held out)", "test": "NOT READ"},
        "checkpoint": P.rel(out / "best.pt"),
        "checkpoint_sha256": P.sha256_file(out / "best.pt")})
    print(f"[{tag}] done best_epoch={best['epoch']} heldout={met['fold_heldout']['rmse']:.4f} "
          f"check={met['check']['rmse']:.4f} valid={met['valid']['rmse']:.4f} "
          f"gpu_h={secs / 3600.0:.4f}", flush=True)


if __name__ == "__main__":
    main()
