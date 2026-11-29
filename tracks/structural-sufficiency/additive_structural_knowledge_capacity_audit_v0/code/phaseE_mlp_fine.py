"""Phase E3 — the single fixed neural trajectory of this round: MLP-FINE on R.

TDSS MLP architecture and recipe unchanged (1529-128-128-1, dropout 0.1, AdamW 1e-3,
wd 1e-4, batch 128, clip 5, 240 epochs, seed 0, same initialisation and batch order).
Only the supervision target changes: R = y - T_Q2(y).  Inputs are the frozen CHECK NORM
design; no Q2 class, no true property and no residual of another model is used as input.
Checkpoint selection uses official Valid R-RMSE only.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402

ARM = "M-FINE"
EPOCHS = 240
SPLITS5 = ("fit", "check", "train", "valid", "test")


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    out_dir = A.RUNS / ARM
    out_dir.mkdir(parents=True, exist_ok=True)
    R = A.rows()
    fit = R["fit"]
    X = A.X_norm()
    dense = np.ascontiguousarray(X, dtype=np.float32)
    xt = torch.from_numpy(dense)
    y = A.y_raw()
    Cq = A.target("Q2")
    Rf = y - Cq
    mu = float(Rf[fit].mean())
    sd = float(Rf[fit].std())
    z = ((Rf - mu) / sd).astype(np.float64)
    zt = torch.from_numpy(z[fit].astype(np.float32))

    torch.manual_seed(A.C.SEED)
    np.random.seed(A.C.SEED)
    model = A.C.SK.MLP(dense.shape[1])
    n_par = int(sum(p.numel() for p in model.parameters()))
    init_hash = A.hash_array(np.concatenate([p.detach().numpy().ravel()
                                             for p in model.parameters()]))
    opt = torch.optim.AdamW(model.parameters(), lr=A.C.SK.LR, weight_decay=A.C.SK.WEIGHT_DECAY)
    rng = np.random.default_rng(A.C.SEED)
    orders = [rng.permutation(fit.size) for _ in range(EPOCHS)]

    def predict_all() -> np.ndarray:
        return A.C.SK.predict_tensor(model, xt) * sd + mu

    def metrics_for(pred: np.ndarray) -> dict:
        out = {}
        for s in SPLITS5:
            rr = R[s]
            e = pred[rr] - Rf[rr]
            out[f"{s}_rmse"] = float(np.sqrt(np.mean(e ** 2)))
            out[f"{s}_mae"] = float(np.mean(np.abs(e)))
            out[f"{s}_mse"] = float(np.mean(e ** 2))
            out[f"{s}_pearson"] = (float(np.corrcoef(Rf[rr], pred[rr])[0, 1])
                                   if np.std(pred[rr]) > 0 else float("nan"))
            out[f"{s}_pred_std"] = float(np.std(pred[rr]))
            out[f"{s}_pred_mean"] = float(np.mean(pred[rr]))
            out[f"{s}_combined_rmse_vs_y"] = float(np.sqrt(np.mean((pred[rr] + Cq[rr] - y[rr]) ** 2)))
        return out

    curve: list[dict] = []
    best = {"epoch": -1, "value": float("inf"), "state": None, "pred": None, "metrics": None}
    final_pred = None
    epoch_seconds: list[float] = []
    for epoch in range(1, EPOCHS + 1):
        te = time.perf_counter()
        model.train()
        order = orders[epoch - 1]
        tot, seen = 0.0, 0
        for start in range(0, fit.size, A.C.SK.BATCH["lipo"]):
            sel = order[start:start + A.C.SK.BATCH["lipo"]]
            opt.zero_grad(set_to_none=True)
            out = model(xt[fit[sel]])
            loss = Fn.mse_loss(out, zt[sel])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), A.C.SK.CLIP)
            opt.step()
            tot += float(loss.item()) * sel.size
            seen += sel.size
        pred = predict_all()
        m = metrics_for(pred)
        row = {"epoch": epoch, "train_loss_standardised": tot / seen}
        row.update(m)
        curve.append(row)
        final_pred = pred.copy()
        val = m["valid_rmse"]
        if val < best["value"]:
            best = {"epoch": epoch, "value": float(val),
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "pred": pred.copy(), "metrics": m}
        epoch_seconds.append(time.perf_counter() - te)
        if epoch == 1 or epoch % 20 == 0 or epoch == EPOCHS:
            print(f"[{ARM}] ep{epoch:03d} train={tot/seen:.4f} fit_rmse={m['fit_rmse']:.4f} "
                  f"check_rmse={m['check_rmse']:.4f} valid_rmse={m['valid_rmse']:.4f} "
                  f"{epoch_seconds[-1]:.2f}s", flush=True)

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best["state"])
    best_pred = best["pred"]
    torch.save({"arm": ARM, "family": "M", "target": "R_FINE", "state_dict": best["state"],
                "meta": {"best_epoch": best["epoch"], "best_valid_native_rmse": best["value"],
                         "target_mean": mu, "target_std": sd, "fit_rows": fit}},
               out_dir / f"{ARM}.pt")
    torch.save({"arm": ARM, "family": "M", "target": "R_FINE", "state_dict": final_state,
                "meta": {"epoch": EPOCHS, "target_mean": mu, "target_std": sd, "fit_rows": fit}},
               out_dir / f"{ARM}_final.pt")
    np.savez_compressed(out_dir / f"{ARM}_predictions.npz",
                        pred_all_best=best_pred.astype(np.float32),
                        pred_all_final=final_pred.astype(np.float32),
                        rows_all=np.arange(4200, dtype=np.int64),
                        native_target=Rf.astype(np.float64), raw_y=y.astype(np.float64),
                        target_kind="R_FINE", target_mean=mu, target_std=sd,
                        fit_rows=fit, best_epoch=best["epoch"])
    with (out_dir / f"{ARM}_curve.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)

    payload = {
        "round_id": A.ROUND_ID, "arm": ARM, "family": "M", "target": "R_FINE",
        "architecture": "1529->128->128->1, ReLU, dropout 0.1",
        "dataset": "ogbg-mollipo", "scope": "CHECK (411 COARSE + 1116 FULL, 1529 inputs)",
        "n_fit_rows": int(fit.size), "fit_rows_hash": A.hash_array(np.sort(fit)),
        "init_hash": init_hash, "parameters": n_par,
        "recipe": {**A.C.FROZEN["phase_b"]["recipe"], "epochs": EPOCHS,
                   "torch_threads": 8, "device": "cpu"},
        "target": {"kind": "R_FINE", "definition": "y - T_Q2(y)",
                   "mean_d_fit": mu, "std_d_fit": sd,
                   "note": "R is not a physical fine-structure term; it is the interval deviation of the Q2 target"},
        "checkpoint_selection": "min official Valid R-RMSE; ties earlier epoch; D_check/Test never select",
        "best_epoch": int(best["epoch"]), "best_valid_rmse": float(best["value"]),
        "best_metrics": best["metrics"],
        "final_metrics": metrics_for(final_pred),
        "curve": curve,
        "epoch_seconds": {"mean": float(np.mean(epoch_seconds)),
                          "median": float(np.median(epoch_seconds)),
                          "total": float(np.sum(epoch_seconds))},
        "wall_clock_seconds": time.perf_counter() - t0,
        "environment": A.environment(), "git": A.git_state(),
    }
    A.write_json(out_dir / f"{ARM}.json", payload)
    print(f"[{ARM}] done best_ep={best['epoch']} best_valid_R_rmse={best['value']:.4f} "
          f"wall={payload['wall_clock_seconds']:.1f}s params={n_par}")


if __name__ == "__main__":
    main()
