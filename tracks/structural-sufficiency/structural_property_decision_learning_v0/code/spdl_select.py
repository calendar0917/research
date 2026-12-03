"""SPDL-v0 selection (D_fit / D_check) and the formal full-Train refit.

Selection
---------
* R / F / V: lambda in the frozen grid, fitted on D_fit, scored by the
  reconstructed-property RMSE on D_check (survival integral; R directly).
* M: epoch in 1..240, same D_check RMSE.
* Official Valid is NOT touched here in any way.

Refit
-----
The selected lambda / epoch is frozen, the scaler, label mean/std, label range and
thresholds are recomputed on the full Official Train (3360), and every arm is
refitted once.  M is re-trained for the selected number of epochs; both update
counts are reported.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp

import spdl_common as C
import spdl_models as M


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def predict_arm(arm: str, model: Any, ctx: M.FitContext, rows: np.ndarray,
                store_curves: bool = True) -> dict[str, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64)
    X = ctx.X[rows]
    if arm in ("F", "V"):
        model.set_kappa(ctx.kappa)
        H = model.H(X, ctx.Cmat)
        Hk = model.H(X, ctx.Ck)
        z_root, root_info = M.root_piecewise_linear(Hk, ctx.kappa)
        return {"mean": M.survival_integral(H, ctx),
                "root": ctx.mu + ctx.sigma * z_root,
                "H": H if store_curves else np.zeros((0, 0)),
                "Hk": Hk, "root_info": root_info}
    pred = ctx.mu + ctx.sigma * model.predict(X)
    return {"mean": pred, "root": np.full(rows.size, np.nan), "H": np.zeros((0, 0)),
            "Hk": np.zeros((0, 0))}


def select_and_refit(X_raw: sp.csr_matrix, y: np.ndarray, fit_rows: np.ndarray,
                     check_rows: np.ndarray, train_rows: np.ndarray, valid_rows: np.ndarray,
                     lam_grid: list[float], log: dict[str, Any]) -> dict[str, Any]:
    ctx_sel = M.FitContext(X_raw, y, fit_rows, "D_fit")
    log["fit_context_selection"] = ctx_sel.meta()
    ychk = ctx_sel.y[check_rows]
    sel: dict[str, Any] = {"lambda_grid": list(lam_grid), "arms": {}}

    # ---- R ---------------------------------------------------------------
    t0 = time.perf_counter()
    r_scan = []
    for lam in lam_grid:
        mdl = M.Ridge(lam).fit(ctx_sel, fit_rows)
        p = predict_arm("R", mdl, ctx_sel, check_rows)["mean"]
        r_scan.append({"lambda": lam, "check_rmse": _rmse(p, ychk),
                       "check_mae": float(np.mean(np.abs(p - ychk))),
                       "train_rmse": _rmse(predict_arm("R", mdl, ctx_sel, fit_rows)["mean"],
                                           ctx_sel.y[fit_rows])})
        print(f"[select] R lambda={lam:g} check_rmse={r_scan[-1]['check_rmse']:.4f}", flush=True)
    best_r = min(r_scan, key=lambda r: r["check_rmse"])
    sel["arms"]["R"] = {"scan": r_scan, "selected_lambda": best_r["lambda"],
                        "selected_check_rmse": best_r["check_rmse"],
                        "seconds": round(time.perf_counter() - t0, 2)}

    # ---- F / V -----------------------------------------------------------
    fits: dict[str, dict[float, M.DecisionModel]] = {"F": {}, "V": {}}
    for arm in ("F", "V"):
        t0 = time.perf_counter()
        scan = []
        for lam in lam_grid:
            mdl = M.DecisionModel(arm, X_raw.shape[1], lam)
            theta0 = None
            if arm == "V":
                theta0 = mdl.pack(fits["F"][lam].Wmat())     # V contains F
            mdl.fit(ctx_sel, fit_rows, theta0=theta0, maxiter=2500, gtol=1e-6, ftol=1e-14)
            budget = 2 if arm == "V" else 1
            for _ in range(budget):
                if mdl.info["projected_gradient_inf"] < 1e-4:
                    break
                mdl.fit(ctx_sel, fit_rows, theta0=mdl.theta, maxiter=1500, gtol=1e-6,
                        ftol=1e-14)
            fits[arm][lam] = mdl
            out = predict_arm(arm, mdl, ctx_sel, check_rows)
            scan.append({"lambda": lam, "check_rmse": _rmse(out["mean"], ychk),
                         "check_root_rmse": _rmse(out["root"], ychk),
                         "check_root_mae": float(np.mean(np.abs(out["root"] - ychk))),
                         "objective": mdl.info["objective"],
                         "projected_gradient_inf": mdl.info["projected_gradient_inf"],
                         "nit": mdl.info["nit"], "nfev": mdl.info["nfev"],
                         "status": mdl.info["status"], "seconds": mdl.info["seconds"]})
            print(f"[select] {arm} lambda={lam:g} check_rmse={scan[-1]['check_rmse']:.4f} "
                  f"root={scan[-1]['check_root_rmse']:.4f} obj={mdl.info['objective']:.6f} "
                  f"pg={mdl.info['projected_gradient_inf']:.1e} {mdl.info['seconds']:.0f}s",
                  flush=True)
        best = min(scan, key=lambda r: r["check_rmse"])
        sel["arms"][arm] = {"scan": scan, "selected_lambda": best["lambda"],
                            "selected_check_rmse": best["check_rmse"],
                            "selected_record": best,
                            "seconds": round(time.perf_counter() - t0, 2)}

    # ---- M ---------------------------------------------------------------
    t0 = time.perf_counter()
    Xs = ctx_sel.X[fit_rows]
    zs = ctx_sel.z[fit_rows]
    Xc, zc = ctx_sel.X[check_rows], ctx_sel.z[check_rows]
    res = M.train_mlp(Xs, zs, epochs=240, eval_sets={"check": (Xc, zc)},
                      record_every=1)
    curve = res["curve"]
    best_ep = min(curve, key=lambda r: r["check_mse"])["epoch"]
    sel["arms"]["M"] = {
        "selected_epoch": int(best_ep),
        "check_rmse": float(ctx_sel.sigma * np.sqrt(min(r["check_mse"] for r in curve))),
        "seconds": round(time.perf_counter() - t0, 2),
        "updates_at_selection": int(curve[best_ep - 1]["epoch"] * res["batches_per_epoch"]),
        "batches_per_epoch": int(res["batches_per_epoch"]),
        "curve": [{"epoch": r["epoch"], "train_mse": r["train_mse"],
                   "check_mse": r["check_mse"]} for r in curve],
        "architecture": "Linear(1635,128)-ReLU-Dropout(0.1)-Linear(128,128)-ReLU-Dropout(0.1)-Linear(128,1)",
        "optimiser": "AdamW lr=1e-3 wd=1e-4 batch=128 clip=5.0",
    }
    print(f"[select] M best_epoch={best_ep} check_rmse={sel['arms']['M']['check_rmse']:.4f}",
          flush=True)

    # ---- formal refit on the full Official Train -------------------------
    ctx = M.FitContext(X_raw, y, train_rows, "official_train")
    log["fit_context_full"] = ctx.meta()
    log["fit_context_shift"] = {
        "mu": [ctx_sel.mu, ctx.mu], "sigma": [ctx_sel.sigma, ctx.sigma],
        "L": [ctx_sel.L, ctx.L], "U": [ctx_sel.U, ctx.U],
        "n_scaler_columns_changed": int(np.sum(
            np.abs(ctx.scaler["scale"] - ctx_sel.scaler["scale"]) > 1e-12)),
    }
    models: dict[str, Any] = {}
    refit: dict[str, Any] = {}
    t0 = time.perf_counter()
    models["R"] = M.Ridge(sel["arms"]["R"]["selected_lambda"]).fit(ctx, train_rows)
    refit["R"] = {"seconds": 0.0, "lambda": sel["arms"]["R"]["selected_lambda"],
                  "n_params": int(ctx.X.shape[1]),
                  "iterations": models["R"].info["iterations"]}
    for arm in ("F", "V"):
        lam = sel["arms"][arm]["selected_lambda"]
        mdl = M.DecisionModel(arm, X_raw.shape[1], lam)
        theta0 = None
        if arm == "V":
            # V's own D_fit optimum at the selected lambda is a legitimate start
            # (V is a superset of F); the full-Train optimum is found from there.
            theta0 = mdl.pack(fits["V"][lam].Wmat())
        mdl.fit(ctx, train_rows, theta0=theta0, maxiter=2500, gtol=1e-6, ftol=1e-14)
        budget = 2 if arm == "V" else 1
        for _ in range(budget):
            if mdl.info["projected_gradient_inf"] < 1e-4:
                break
            mdl.fit(ctx, train_rows, theta0=mdl.theta, maxiter=1500, gtol=1e-6, ftol=1e-14)
        models[arm] = mdl
        refit[arm] = dict(mdl.info)
    # M refit with the frozen epoch count
    Xs_full = ctx.X[train_rows]
    zs_full = ctx.z[train_rows]
    res_full = M.train_mlp(Xs_full, zs_full, epochs=int(best_ep),
                           eval_sets={k: (ctx.X[v], ctx.z[v]) for k, v in
                                      (("train", train_rows), ("valid", valid_rows))})
    models["M"] = res_full["net"]
    refit["M"] = {"seconds": round(res_full["seconds"], 2),
                  "epochs": int(best_ep), "updates": int(res_full["updates"]),
                  "batches_per_epoch": int(res_full["batches_per_epoch"]),
                  "updates_at_selection": int(best_ep * res["batches_per_epoch"]),
                  "n_params": int(sum(p.numel() for p in res_full["net"].parameters())),
                  "refit_train_mse_std": float(np.mean((M.mlp_predict(
                      res_full["net"], ctx.X[train_rows]) - ctx.z[train_rows]) ** 2))}
    refit["total_refit_seconds"] = round(time.perf_counter() - t0, 2)
    sel["refit"] = refit

    # ---- frozen predictions ---------------------------------------------
    preds: dict[str, Any] = {}
    for arm in ("R", "F", "V", "M"):
        for split, rows in (("train", train_rows), ("valid", valid_rows)):
            out = predict_arm(arm, models[arm], ctx, rows) if arm != "M" else {
                "mean": ctx.mu + ctx.sigma * M.mlp_predict(models[arm], ctx.X[rows]),
                "root": np.full(rows.size, np.nan), "H": np.zeros((0, 0)),
                "Hk": np.zeros((0, 0))}
            preds[(arm, split)] = out
        info = models[arm].info if arm != "M" else {}
        if arm in ("F", "V"):
            preds[(arm, "informative")] = info
    sel["models"] = {arm: (models[arm].info if arm != "M" else refit["M"])
                     for arm in ("R", "F", "V", "M")}
    sel["fit_context"] = ctx.meta()
    return {"selection": sel, "ctx": ctx, "ctx_sel": ctx_sel, "models": models,
            "preds": preds, "refit": refit}
