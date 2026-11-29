"""Phase 1C — D_fit-only XGB-NORM and the frozen-recipe strong linear reference."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K

ISRD1 = K.SS / "interpretable_structural_rule_discovery_v1" / "code"
sys.path.insert(0, str(ISRD1))
import isrd1_common as I  # noqa: E402

XGB_PARAMS = {"max_depth": 5, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.8,
              "lambda": 5.0, "min_child_weight": 1, "tree_method": "hist", "seed": 0,
              "nthread": 8, "verbosity": 0}


def save_arm(dataset: str, arm: str, pred: np.ndarray, payload: dict) -> None:
    out = K.RUNS / dataset / "check" / arm
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{arm}_predictions.npz", pred_all=pred,
                        rows_all=np.arange(pred.size))
    K.write_json(K.ANALYSIS / "model_reports" / f"{arm}-{dataset}.json", payload)


def metrics(dataset: str, y: np.ndarray, pred: np.ndarray, ds) -> dict:
    return {s: (K.U.hiv_metrics(y[ds.rows[s]], pred[ds.rows[s]]) if dataset == "hiv"
                else K.U.reg_metrics(y[ds.rows[s]], pred[ds.rows[s]]))
            for s in K.U.SPLITS}


def run_xgb(dataset: str) -> None:
    import xgboost as xgb
    internal = K.internal()
    ds = K.data(dataset, "check")
    fit = internal[f"{dataset}_fit"]
    X, dmeta = ds.design("NORM", fit)
    dtrain = xgb.DMatrix(X[fit], label=ds.y[fit], nthread=8)
    params = dict(XGB_PARAMS)
    params["objective"] = "binary:logistic" if dataset == "hiv" else "reg:squarederror"
    t0 = time.perf_counter()
    booster = xgb.train(params, dtrain, num_boost_round=500)
    dall = xgb.DMatrix(X, nthread=8)
    if dataset == "hiv":
        pred = booster.predict(dall, output_margin=True).astype(np.float64)
    else:
        pred = booster.predict(dall).astype(np.float64)
    sec = time.perf_counter() - t0
    out = K.RUNS / dataset / "check" / "XGB-NORM"
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(out / "XGB-NORM.json")
    payload = {"round_id": K.ROUND_ID, "arm": "XGB-NORM", "dataset": dataset,
               "scope": "check", "architecture": "XGBoost hist, 500 rounds, no search",
               "params": params, "rounds": 500, "n_fit_rows": int(fit.size),
               "fit_rows_sha256": K.U.sha256_array(fit), "seconds": sec,
               "design": dmeta, "metrics": metrics(dataset, ds.y, pred, ds),
               "evidence_label": {"train": "TRAIN", "valid": "VALID_SELECTED",
                                  "test": "EXPOSED_DEVELOPMENT_TEST"},
               "model_file": {"path": K.rel(out / "XGB-NORM.json"),
                              "sha256": K.sha256_file(out / "XGB-NORM.json")},
               "git": K.git_state(), "environment": K.environment()}
    save_arm(dataset, "XGB-NORM", pred, payload)
    print(f"[xgb] {dataset} done {sec:.0f}s valid={payload['metrics']['valid']}", flush=True)


def run_linear_hiv() -> None:
    internal = K.internal()
    ds = K.data("hiv", "check")
    fit = internal["hiv_fit"]
    X, dmeta = ds.design("NORM", fit)
    stats = X[fit]
    mu = np.asarray(stats.mean(axis=0)).ravel()
    mu2 = np.asarray(stats.multiply(stats).mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    sd = np.where(sd > 0, sd, 1.0)
    y = ds.y
    sw = I.class_balanced_weights(y[fit])
    C = 3e-4
    t0 = time.perf_counter()
    res = I.fit_logistic_sparse_standardised(X[fit], y[fit], sw, C, mu, sd,
                                             penalize_intercept=True, max_iter=60, tol=1e-9)
    coef_raw = res["coef"] / sd
    intercept_raw = res["intercept"] - float((mu / sd) @ res["coef"])
    pred = intercept_raw + np.asarray(X @ coef_raw).ravel()
    sec = time.perf_counter() - t0
    payload = {"round_id": K.ROUND_ID, "arm": "LINEAR-FIT", "dataset": "hiv",
               "scope": "check", "architecture": "class-balanced L2 logistic, sparse Newton",
               "C": C, "penalize_intercept": True, "n_fit_rows": int(fit.size),
               "fit_rows_sha256": K.U.sha256_array(fit), "seconds": sec,
               "n_iter": res["n_iter"], "converged": res["converged"],
               "grad_inf": res["grad_inf"], "design": dmeta,
               "standardisation": {"mean": mu, "sd": sd, "fit_on": "D_fit"},
               "coef_raw": coef_raw, "intercept_raw": intercept_raw,
               "metrics": metrics("hiv", y, pred, ds),
               "evidence_label": {"train": "TRAIN", "valid": "VALID_SELECTED",
                                  "test": "EXPOSED_DEVELOPMENT_TEST"},
               "git": K.git_state(), "environment": K.environment()}
    save_arm("hiv", "LINEAR-FIT", pred, payload)
    K.write_json(K.ANALYSIS / "model_reports" / "LINEAR-FIT-hiv.json", payload)
    print(f"[linear] hiv done {sec:.0f}s valid={payload['metrics']['valid']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--linear", action="store_true")
    args = ap.parse_args()
    run_xgb(args.dataset)
    if args.linear and args.dataset == "hiv":
        run_linear_hiv()


if __name__ == "__main__":
    main()
