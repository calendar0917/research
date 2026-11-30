"""Single-model linear references (protocol 5.5): HIV logistic regression, Lipo kernel ridge.

These are *single* linear models on the exact counts, not ensembles.  They exist
only as a simple strong reference for the Phase A arms.  Selection (the C value /
the ridge df) uses D_check only; Official Valid is reported, never used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D
import asrl_model as M


def _save(dataset: str, arm: str, pred: dict, extra: dict) -> None:
    out = K.RUNS / dataset / f"{arm}_lin_seed0"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "chosen_predictions.npz", **pred)
    K.write_json(out / "summary.json", extra)
    print(f"[done] {K.rel(out)}")


def hiv_logreg() -> None:
    b = D.Bundle("hiv")
    from sklearn.linear_model import LogisticRegression

    grid = [3e-4, 3e-3, 3e-2]
    rows_by = {"fit": b.fit, "check": b.check, "valid": b.valid}
    res = {}
    for arm, X in (("A-CORE", b.core), ("A-ALL", b.all)):
        Xf = X[b.fit].tocsr()
        scale = np.asarray(Xf.max(axis=0).todense()).ravel()
        scale[scale <= 0] = 1.0
        Xs = sp.csr_matrix(X.multiply(1.0 / scale))
        best = None
        curve = []
        for C in grid:
            clf = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs",
                                     max_iter=2000, tol=1e-6)
            clf.fit(Xs[b.fit], b.y[b.fit])
            logit = {tag: clf.decision_function(Xs[rows]).astype(np.float64)
                     for tag, rows in rows_by.items()}
            m_check = K.auc_ap(b.y[b.check], K.sigmoid(logit["check"]))
            m_valid = K.auc_ap(b.y[b.valid], K.sigmoid(logit["valid"]))
            curve.append({"C": C, "check_roc_auc": m_check["roc_auc"],
                          "check_ap": m_check["ap"], "valid_roc_auc": m_valid["roc_auc"],
                          "valid_ap": m_valid["ap"]})
            score = m_check["roc_auc"]
            if best is None or score > best["score"]:
                best = {"score": score, "C": C, "logit": logit,
                        "check": m_check, "valid": m_valid}
            print(f"  [{arm}] C={C:g} check_auc={m_check['roc_auc']:.4f} "
                  f"check_ap={m_check['ap']:.4f} valid_auc={m_valid['roc_auc']:.4f}", flush=True)
        extra = {"arm": f"{arm}-LOGREG", "dataset": "hiv", "kind": "logreg",
                 "grid": grid, "selected_C": best["C"], "curve": curve,
                 "check": best["check"], "valid": best["valid"],
                 "n_params": int(X.shape[1]), "best_epoch": None,
                 "epochs": None, "seed": K.SEED,
                 "spec": {"arm": f"{arm}-LOGREG", "kind": "logreg", "C": best["C"]},
                 "git": K.git_state(), "environment": K.environment()}
        _save("hiv", f"{arm}-LOGREG", {f"{k}_logit": v for k, v in best["logit"].items()},
              extra)
        res[arm] = extra


def lipo_ridge() -> None:
    b = D.Bundle("lipo")
    grid = K.FROZEN_RIDGE_DF if hasattr(K, "FROZEN_RIDGE_DF") else [100, 300, 600, 1000]
    rows_by = {"fit": b.fit, "check": b.check, "valid": b.valid}
    y = b.y
    for arm, X in (("A-CORE", b.core), ("A-ALL", b.all)):
        Xf = X[b.fit].tocsr()
        Xc = X.tocsr()
        Kff = np.asarray((Xf @ Xf.T).todense(), np.float64)
        mu = float(y[b.fit].mean())
        yc = y[b.fit] - mu
        n = Kff.shape[0]
        rm = Kff.mean(axis=1, keepdims=True)
        gm = float(Kff.mean())
        Kc = Kff - rm - rm.T + gm
        w, V = np.linalg.eigh(Kc)
        w = np.maximum(w, 0.0)
        Vy = V.T @ yc
        curve = []
        best = None
        for df in grid:
            lo, hi = 1e-8, 1e8
            for _ in range(80):
                mid = np.sqrt(lo * hi)
                d = float(np.sum(w / (w + mid)))
                if d > df:
                    lo = mid
                else:
                    hi = mid
            lam = np.sqrt(lo * hi)
            alpha = V @ (Vy / (w + lam))
            pred = {}
            for tag, rows in rows_by.items():
                Kt = np.asarray((Xc[rows] @ Xf.T).todense(), np.float64)
                Kt = Kt - Kt.mean(axis=1, keepdims=True) - rm.reshape(1, -1) + gm
                pred[tag] = Kt @ alpha + mu
            m_check = {"rmse": K.rmse(y[b.check], pred["check"]),
                       "mae": K.mae(y[b.check], pred["check"]),
                       "spearman": K.spearman(y[b.check], pred["check"])}
            m_valid = {"rmse": K.rmse(y[b.valid], pred["valid"]),
                       "mae": K.mae(y[b.valid], pred["valid"]),
                       "spearman": K.spearman(y[b.valid], pred["valid"])}
            curve.append({"df": df, "lambda": float(lam), "check_rmse": m_check["rmse"],
                          "check_spearman": m_check["spearman"],
                          "valid_rmse": m_valid["rmse"]})
            if best is None or m_check["rmse"] < best["score"]:
                best = {"score": m_check["rmse"], "df": df, "pred": pred,
                        "check": m_check, "valid": m_valid}
            print(f"  [{arm}] df={df} check_rmse={m_check['rmse']:.4f} "
                  f"valid_rmse={m_valid['rmse']:.4f}", flush=True)
        extra = {"arm": f"{arm}-RIDGE", "dataset": "lipo", "kind": "ridge",
                 "grid": grid, "selected_df": best["df"], "curve": curve,
                 "check": best["check"], "valid": best["valid"],
                 "n_params": int(X.shape[1]), "best_epoch": None, "epochs": None,
                 "seed": K.SEED,
                 "spec": {"arm": f"{arm}-RIDGE", "kind": "ridge", "df": best["df"]},
                 "git": K.git_state(), "environment": K.environment()}
        _save("lipo", f"{arm}-RIDGE", {f"{k}": v for k, v in best["pred"].items()}, extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    args = ap.parse_args()
    if args.dataset == "hiv":
        hiv_logreg()
    else:
        lipo_ridge()


if __name__ == "__main__":
    main()
