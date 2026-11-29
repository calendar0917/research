"""Phase 2B -- Route A ridge diagnostics on the label-free reference bank.

Arms (all fitted on D_fit only, evaluated on D_fit CV / D_check / Official Valid):

  A-COUNT-RIDGE     the frozen 1529-column NORM COUNT design
  A-BAG-RIDGE       per-landmark count Dice / size-bucket Dice / Morgan / size contrast
  A-ATOM-RIDGE      per-landmark alignment statistics of pi_A, no motif identity
  A-A-MOTIF-RIDGE   full generic statistics of pi_A (identical fields to the C arm)
  A-C-MOTIF-RIDGE   full generic statistics of pi_C

Ridge uses fit-only standardisation, an unpenalised intercept, objective
``mean squared error + lambda ||w||^2`` and the frozen 3 scaffold folds of D_fit; the
penalty is chosen by CV MSE (ties -> stronger penalty).  All references are selected
without labels from full D_fit, so the internal CV inherits label-free structural
transductive preprocessing -- reported as such, never hidden.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K
import scg_features as F

T0 = time.perf_counter()
LAMBDAS = [float(x) for x in C.FROZEN["ridge"]["lambdas"]]


# ---------------------------------------------------------------------------
# ridge
# ---------------------------------------------------------------------------


def standardise(X: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X[rows].mean(axis=0)
    sd = X[rows].std(axis=0)
    keep = sd > 1e-12
    mu = np.where(keep, mu, 0.0)
    sd = np.where(keep, sd, 1.0)
    Z = (X - mu) / sd
    Z[:, ~keep] = 0.0
    return Z, mu, sd


def ridge_solve(Z: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    d = Z.shape[1]
    A = Z.T @ Z + lam * np.eye(d)
    b = Z.T @ y
    w = np.linalg.solve(A, b)
    return w, 0.0


def fit_ridge(X: np.ndarray, y: np.ndarray, fit_rows: np.ndarray, lam: float) -> dict:
    Z, mu, sd = standardise(X, fit_rows)
    ymu = float(y[fit_rows].mean())
    w, _ = ridge_solve(Z[fit_rows], y[fit_rows] - ymu, lam)
    return {"mu": mu, "sd": sd, "ymu": ymu, "w": w}


def predict_ridge(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - model["mu"]) / model["sd"]
    return Z @ model["w"] + model["ymu"]


def ridge_cv(X: np.ndarray, y: np.ndarray, fit: np.ndarray, lambdas=None) -> dict:
    folds_list = C.cv_splits_fit()
    best = None
    table = []
    for lam in (LAMBDAS if lambdas is None else lambdas):
        oof = np.zeros(fit.size, dtype=np.float64)
        for tr, va in folds_list:
            model = fit_ridge(X, y, tr, lam)
            oof[np.searchsorted(fit, va)] = predict_ridge(model, X[va])
        rmse = float(np.sqrt(np.mean((oof - y[fit]) ** 2)))
        table.append({"lambda": lam, "cv_rmse": rmse})
        if best is None or rmse < best[1] - 1e-12 or (abs(rmse - best[1]) <= 1e-12 and lam > best[0]):
            best = (lam, rmse, oof)
    lam, rmse, oof = best
    model = fit_ridge(X, y, fit, lam)
    out = {"lambda": lam, "cv_rmse": rmse, "oof": oof, "model": model, "table": table}
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    sp = C.splits()
    y = C.targets()
    fit = np.asarray(sp["fit"], dtype=np.int64)
    cache = K.load(C.CACHE / "landmark_pairs.npz")
    bank = C.read_json(C.ANALYSIS / "landmark_manifest.json")
    landmarks = np.asarray(bank["rows"], dtype=np.int64)
    L = int(landmarks.size)
    print(f"[routeA] ridge on {L} landmarks, cache {cache['A'].size} pairs", flush=True)

    arms: dict[str, tuple[np.ndarray, list[str]]] = {}
    Xc, _ = F.norm_count_reference(np.arange(C.lipo().n))
    arms["A-COUNT-RIDGE"] = (Xc, [f"count{i}" for i in range(Xc.shape[1])])
    for name, kind in (("A-BAG-RIDGE", "bag"), ("A-ATOM-RIDGE", "atom"),
                       ("A-A-MOTIF-RIDGE", "amotif"), ("A-C-MOTIF-RIDGE", "cmotif")):
        X, names = F.landmark_features(cache, np.arange(C.lipo().n), landmarks, kind)
        arms[name] = (X, names)
        print(f"[routeA] {name} dim={X.shape[1]}", flush=True)

    results = {}
    preds = {}
    for name, (X, names) in arms.items():
        t = time.perf_counter()
        cv = ridge_cv(X, y, fit)
        pred = predict_ridge(cv["model"], X)
        metrics = {}
        for split in ("fit", "check", "train", "valid"):
            r = np.asarray(sp[split], dtype=np.int64)
            metrics[split] = C.reg_metrics(y[r], pred[r], ref_mean=float(y[fit].mean()))
        metrics["fit"]["cv_rmse_oof"] = cv["cv_rmse"]
        metrics["cv_table"] = cv["table"]
        metrics["lambda"] = cv["lambda"]
        metrics["dim"] = int(X.shape[1])
        metrics["seconds"] = time.perf_counter() - t
        metrics["device"] = "cpu-ridge"
        results[name] = metrics
        preds[name] = pred
        np.save(C.CACHE / f"pred_{name}.npy", pred.astype(np.float64))
        print(f"[routeA] {name} lambda={cv['lambda']} cv={cv['cv_rmse']:.4f} "
              f"check={metrics['check']['rmse']:.4f} valid={metrics['valid']['rmse']:.4f} "
              f"fit={metrics['fit']['rmse']:.4f} ({metrics['seconds']:.0f}s)", flush=True)

    # ---- informative contrasts -------------------------------------------
    def rmse(name, split):
        return results[name][split]["rmse"]

    contrasts = {}
    pairs = [("A-C-MOTIF-RIDGE", "A-A-MOTIF-RIDGE"), ("A-C-MOTIF-RIDGE", "A-ATOM-RIDGE"),
             ("A-C-MOTIF-RIDGE", "A-BAG-RIDGE"), ("A-C-MOTIF-RIDGE", "A-COUNT-RIDGE"),
             ("A-A-MOTIF-RIDGE", "A-ATOM-RIDGE"), ("A-ATOM-RIDGE", "A-BAG-RIDGE")]
    scaf = C.scaffolds()
    for a, b in pairs:
        for split in ("check", "valid"):
            r = np.asarray(sp[split], dtype=np.int64)
            ea = (preds[a][r] - y[r]) ** 2
            eb = (preds[b][r] - y[r]) ** 2
            boot = C.cluster_bootstrap_two(ea, eb, scaf[r])
            contrasts[f"{a}|{b}|{split}"] = {
                "rmse_a": rmse(a, split), "rmse_b": rmse(b, split),
                "delta_rmse": rmse(a, split) - rmse(b, split),
                "mse_difference_boot": boot}
    # COUNT + best motif-alignment (Route A conditional enhancement, ridge-side check)
    enh = {}
    best_motif = min(("A-A-MOTIF-RIDGE", "A-C-MOTIF-RIDGE"), key=lambda n: rmse(n, "check"))
    X_extra = arms[best_motif][0]
    for name, base in (("COUNT+BAG", "A-BAG-RIDGE"), ("COUNT+ATOM", "A-ATOM-RIDGE"),
                       ("COUNT+MOTIF", best_motif)):
        X = np.hstack([arms["A-COUNT-RIDGE"][0], arms[base][0]])
        cv = ridge_cv(X, y, fit)
        pred = predict_ridge(cv["model"], X)
        m = {}
        for split in ("fit", "check", "valid"):
            r = np.asarray(sp[split], dtype=np.int64)
            m[split] = C.reg_metrics(y[r], pred[r], ref_mean=float(y[fit].mean()))
        m["lambda"] = cv["lambda"]
        m["cv_rmse"] = cv["cv_rmse"]
        m["dim"] = int(X.shape[1])
        enh[name] = m
        preds[name] = pred
        print(f"[routeA] {name} check={m['check']['rmse']:.4f} valid={m['valid']['rmse']:.4f} "
              f"cv={cv['cv_rmse']:.4f}", flush=True)

    csv_rows = []
    for name, m in list(results.items()) + list(enh.items()):
        csv_rows.append({"arm": name, "input": "structure" if "COUNT" in name else "reference",
                         "fit_scope": "D_fit", "params": m.get("dim"), "family": "ridge",
                         "d_fit": m["fit"]["rmse"], "d_check": m["check"]["rmse"],
                         "valid": m["valid"]["rmse"], "lambda": m.get("lambda"),
                         "status": "new"})
    with (C.ANALYSIS / "routeA_ridge.csv").open("w", newline="") as fh:
        import csv

        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    # feature diagnostics: which blocks carry the signal
    diag = {"n_landmarks": L, "arms": {k: {"lambda": v.get("lambda"),
                                           "cv_rmse": v["fit"].get("cv_rmse_oof"),
                                           "dim": v["dim"], "seconds": v["seconds"]}
                                       for k, v in results.items()},
            "enhancement": enh, "best_motif_for_enhancement": best_motif}
    # documented diagnostic: the frozen lambda grid {1e-4..1e-1} is far below the
    # regularisation needed after fit-only standardisation, so the registered ridge
    # numbers are dominated by an under-regularised regime.  This secondary grid is
    # reported separately and is NOT used to select or rank any arm.
    extended = {}
    for name, (X, names) in arms.items():
        cv = ridge_cv(X, y, fit, lambdas=[1.0, 10.0, 100.0, 300.0, 1000.0])
        pred = predict_ridge(cv["model"], X)
        m = {}
        for split in ("fit", "check", "valid"):
            r = np.asarray(sp[split], dtype=np.int64)
            m[split] = {"rmse": C.reg_metrics(y[r], pred[r], ref_mean=float(y[fit].mean()))["rmse"]}
        m["lambda"] = cv["lambda"]
        m["cv_rmse"] = cv["cv_rmse"]
        m["cv_table"] = cv["table"]
        extended[name] = m
        preds[name + "|EXT"] = pred
        print(f"[routeA-ext] {name} lambda={cv['lambda']} cv={cv['cv_rmse']:.4f} "
              f"check={m['check']['rmse']:.4f} valid={m['valid']['rmse']:.4f}", flush=True)
    C.write_json(C.ANALYSIS / "routeA_ridge_extended.json",
                 {"round_id": C.ROUND_ID, "note": ("SECONDARY DIAGNOSTIC: extended ridge "
                                                   "penalty grid; the frozen grid "
                                                   "{1e-4,1e-3,1e-2,1e-1} is the "
                                                   "registered primary and these numbers do "
                                                   "not select any arm"),
                  "lambdas": [1.0, 10.0, 100.0, 300.0, 1000.0], "results": extended})

    out = {"round_id": C.ROUND_ID, "environment": C.environment(), "results": results,
           "results_extended_grid_secondary": extended,
           "enhancement": enh, "contrasts": contrasts, "diagnostics": diag,
           "wall_clock_seconds": time.perf_counter() - T0}
    C.write_json(C.ANALYSIS / "routeA_ridge.json", out)
    # save the standardised feature matrices used (hashable, compact float32)
    np.savez_compressed(C.CACHE / "routeA_features.npz",
                        **{f"{k}": v[0].astype(np.float32) for k, v in arms.items()},
                        rows=np.arange(C.lipo().n), landmarks=landmarks)
    print(json.dumps({k: {"check": round(v["check"]["rmse"], 4),
                          "valid": round(v["valid"]["rmse"], 4)} for k, v in results.items()},
                     indent=1))


if __name__ == "__main__":
    main()
