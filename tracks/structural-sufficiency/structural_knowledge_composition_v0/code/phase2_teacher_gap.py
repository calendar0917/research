"""Phase 2 — teacher gap (MLP vs ADD) and the additive piecewise-linear surrogate.

Everything is frozen-asset arithmetic: no network is trained.  The two surrogate
penalties are
  * ``lam=0.01``  — the protocol's fixed ridge objective, primary;
  * ``lam=1.0``   — a rule-based robustness setting (with unit-RMS basis columns the
                    mean diagonal of ``X'X/n`` is exactly 1, so ``lam=1`` makes the
                    penalty equal to the average feature curvature).  It is reported
                    because with 6932 effective basis columns and 2659 D_fit rows the
                    prescribed 0.01 leaves the system strongly under-determined; the
                    choice is not tuned on any held-out metric and both settings are
                    reported for every surrogate.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K
import phase1_instances as P1

#: ``0.01`` is the protocol's fixed ridge objective.  ``0.02`` is the value chosen by a
#: label-blind scaffold-grouped 5-fold CV *inside D_fit only* (both tasks select 0.02);
#: ``1.0`` is a curvature-matched robustness value (see ``configs/frozen.json`` notes).
LAMBDAS = (0.01, 0.02, 1.0)
SCALINGS = ("support_rms", "column_rms")
_add_rows: list[dict] = []


def state_codes() -> dict[str, np.ndarray]:
    en = K.enumeration()
    lp = K.lipo()
    nB = np.array([len(en.instances["B"].get(g, [])) for g in range(lp.n)])
    nE = np.array([len(en.instances["E"].get(g, [])) for g in range(lp.n)])
    nF = np.array([len(en.instances["F"].get(g, [])) for g in range(lp.n)])
    H = np.zeros((lp.n, 4), dtype=np.int64)
    for g in range(lp.n):
        es = [set(e) for e in en.instances["E"].get(g, [])]
        fs = [set(f) for f in en.instances["F"].get(g, [])]
        for b in en.instances["B"].get(g, []):
            sb = set(b)
            H[g, (2 if any(sb <= e for e in es) else 0) + (1 if any(f <= sb for f in fs) else 0)] += 1
    return {"nB": nB, "nE": nE, "nF": nF, "H": H}


def teacher_gap(rows: np.ndarray, label: str) -> dict:
    lp = K.lipo()
    preds = K.predictions("check")
    A = preds["ADD-NORM"][rows]
    T = preds["MLP-NORM"][rows]
    X = preds["XGB-NORM"][rows]
    y = lp.y[rows]
    d = T - A
    e = y - A
    delta = e ** 2 - (e - d) ** 2          # == 2*e*d - d**2
    checks = float(np.abs(delta - (2 * e * d - d ** 2)).max())
    mse_A = float(np.mean(e ** 2))
    mse_T = float(np.mean((y - T) ** 2))
    order = np.argsort(-np.abs(delta))
    pos = np.sort(delta[delta > 0])[::-1]
    gain_mass = float(pos.sum())
    cum = np.cumsum(pos)
    improve = delta > 0

    def cell(sel: np.ndarray) -> dict:
        if int(sel.sum()) == 0:
            return {"n": 0}
        return {"n": int(sel.sum()),
                "mse_ADD": float(np.mean(e[sel] ** 2)),
                "mse_MLP": float(np.mean((y[sel] - T[sel]) ** 2)),
                "mse_XGB": float(np.mean((y[sel] - X[sel]) ** 2)),
                "mse_change": float(np.mean(delta[sel])),
                "improve_fraction": float(np.mean(delta[sel] > 0)),
                "mean_d": float(np.mean(d[sel])),
                "mean_abs_d": float(np.mean(np.abs(d[sel])))}

    st = state_codes()
    nB, nE, nF, H = (st["nB"][rows], st["nE"][rows], st["nF"][rows], st["H"][rows])
    sizes = np.quantile(lp.n_atoms[rows], [0.25, 0.5, 0.75])
    d_fit = lp.d_fit
    scaf_support = np.array([int((lp.scaffold == lp.scaffold[g]).sum()) for g in rows])
    cnt = lp.structure_counts()
    fit_doc = np.asarray((cnt[d_fit] > 0).sum(axis=0)).ravel()
    min_doc = np.array([int(fit_doc[cnt[r].indices].min()) if cnt[r].nnz else 10 ** 6
                        for r in rows])
    out = {
        "population": label,
        "n": int(rows.size),
        "mse_ADD_NORM": mse_A,
        "mse_MLP_NORM": mse_T,
        "mse_XGB_NORM": float(np.mean((y - X) ** 2)),
        "rmse_ADD_NORM": float(np.sqrt(mse_A)),
        "rmse_MLP_NORM": float(np.sqrt(mse_T)),
        "mse_difference_MLP_minus_ADD": float(mse_T - mse_A),
        "decomposition_identity_max_error": checks,
        "n_improved": int(improve.sum()),
        "fraction_improved": float(improve.mean()),
        "n_worsened": int((delta < 0).sum()),
        "fraction_worsened": float((delta < 0).mean()),
        "n_unchanged": int((delta == 0).sum()),
        "total_gain_mass": gain_mass,
        "total_loss_mass": float(-np.sort(delta[delta < 0]).sum()),
        "improvement_mass_share_top10_mols": float(cum[min(9, cum.size - 1)] / gain_mass)
        if gain_mass > 0 else 0.0,
        "improvement_mass_share_top50_mols": float(cum[min(49, cum.size - 1)] / gain_mass)
        if gain_mass > 0 else 0.0,
        "top_improvement_molecules": [
            {"graph_id": int(rows[i]), "delta_mse_improvement": float(delta[i]),
             "d": float(d[i]), "e": float(e[i]), "y": float(y[i]),
             "ADD": float(A[i]), "MLP": float(T[i])}
            for i in order[:12]],
        "by_size": {
            "n_atoms_q25": float(sizes[0]), "n_atoms_median": float(sizes[1]),
            "n_atoms_q75": float(sizes[2]),
            "small": cell(lp.n_atoms[rows] <= sizes[0]),
            "medium": cell((lp.n_atoms[rows] > sizes[0]) & (lp.n_atoms[rows] <= sizes[2])),
            "large": cell(lp.n_atoms[rows] > sizes[2]),
        },
        "by_scaffold_support": {
            "singleton": cell(scaf_support == 1),
            "2_4": cell((scaf_support >= 2) & (scaf_support <= 4)),
            "5plus": cell(scaf_support >= 5),
        },
        "by_vocabulary_coverage": {
            "all_structures_doc_ge_20": cell(min_doc >= 20),
            "has_structure_doc_lt_20": cell(min_doc < 20),
        },
        "by_BEF_state": {
            "no_B": cell(nB == 0),
            "B_unextended": cell((nB >= 1) & (nE == 0)),
            "B_extended": cell((nB >= 1) & (nE >= 1)),
            "H00": cell(H[:, 0] > 0), "H01": cell(H[:, 1] > 0),
            "H10": cell(H[:, 2] > 0), "H11": cell(H[:, 3] > 0),
        },
        "delta_diagnostics": {
            "mean_d": float(d.mean()), "std_d": float(d.std()),
            "corr_d_e": K.corr(d, e), "corr_d_y": K.corr(d, y),
            "linear_regression_of_d_on_y": float(np.polyfit(y, d, 1)[0]),
            "note": ("A useful d must correlate with the error e; a d that only tracks y "
                     "correlates with e through the label distribution."),
        },
    }
    return out


def internal_cv(M: sp.csr_matrix, lp: K.Lipo, target: np.ndarray) -> dict:
    """Scaffold-grouped 5-fold CV *inside D_fit only* to choose the ridge penalty."""
    fit = lp.d_fit
    sc = lp.scaffold[fit]
    uq, inv = np.unique(sc, return_inverse=True)
    rng = np.random.default_rng(K.SEED)
    perm = rng.permutation(uq.size)
    fold_of = np.zeros(uq.size, dtype=np.int64)
    fold_of[perm] = np.arange(uq.size) % 5
    folds = fold_of[inv]
    grid = np.array([0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1.0])
    t = target[fit]
    errs = {float(l): [] for l in grid}
    for f in range(5):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        sysm = K.ridge_system(M[fit][tr], np.arange(tr.size))
        for lam in grid:
            m = K.ridge_fit_system(sysm, t[tr], np.arange(tr.size), lam)
            errs[float(lam)].append(float(np.mean((t[te] - K.ridge_predict(
                m, M[fit][te])) ** 2)))
    rmse = {l: float(np.sqrt(np.mean(v))) for l, v in errs.items()}
    best = min(rmse, key=lambda l: rmse[l])
    return {"grid_rmse": {str(k): v for k, v in rmse.items()}, "best_lambda": best,
            "folds": 5, "grouping": "murcko scaffold, seed 0",
            "rows": "D_fit only"}


def main() -> None:
    lp = K.lipo()
    gap = {"D_fit (both models saw these labels)": teacher_gap(lp.d_fit, "D_fit"),
           "D_check (neither model fitted these labels)": teacher_gap(lp.d_check, "D_check"),
           "official_Valid": teacher_gap(lp.split["valid"], "official_Valid")}
    X = lp.design_norm()
    tgt_mlp = K.predictions("check")["MLP-NORM"]
    tgt_y = lp.y
    targets = {"DISTILL": tgt_mlp, "SUPERVISED": tgt_y}
    rows_eval = {"D_fit": lp.d_fit, "D_check": lp.d_check, "official_Valid": lp.split["valid"]}
    metrics: list[dict] = []
    fits: dict[str, dict] = {}
    basis_descriptors = {}
    cv = {}
    for scaling in SCALINGS:
        basis = K.Basis(X, lp.d_fit, scaling=scaling)
        basis_descriptors[scaling] = basis.descriptor()
        M = basis.matrix()
        system = K.ridge_system(M, lp.d_fit)
        for task, target in targets.items():
            for lam in LAMBDAS:
                model = K.ridge_fit_system(system, target, lp.d_fit, lam)
                fits[f"P-ADD|{task}|{lam}|{scaling}"] = {
                    "w": model["w"], "b": model["b"], "lam": lam, "task": task,
                    "scaling": scaling}
                for name, rows in rows_eval.items():
                    p = K.ridge_predict(model, M, rows)
                    metrics.append({
                        "model": "P-ADD", "task": task, "lam": lam, "evaluation": name,
                        "scaling": scaling,
                        "n": int(rows.size),
                        "rmse_vs_MLP_prediction": K.rmse(tgt_mlp[rows], p),
                        "corr_with_MLP_prediction": K.corr(tgt_mlp[rows], p),
                        "explained_variance_of_MLP_prediction": K.r2(tgt_mlp[rows], p),
                        "rmse_vs_y": K.rmse(tgt_y[rows], p),
                        "mae_vs_y": K.mae(tgt_y[rows], p),
                        "explained_variance_of_y": K.r2(tgt_y[rows], p),
                        "effective_dof": K.effective_dof(model),
                        "n_items": 0,
                    })
            # label-blind internal CV on D_fit only (no D_check/Valid/Test rows)
            cv[f"{task}|{scaling}"] = internal_cv(M, lp, target)
    payload = {"round_id": K.ROUND_ID, "environment": K.environment(),
               "populations": gap, "internal_cv_lambda": cv,
               "basis_descriptors": basis_descriptors,
               "scalings": list(SCALINGS), "lambdas": list(LAMBDAS)}
    global _add_rows
    _add_rows = metrics
    K.write_json(K.ANALYSIS / "teacher_gap.json", payload)
    # surrogate metrics for P-ADD (phase 2B appends the composition rows)
    import csv
    path = K.ANALYSIS / "surrogate_metrics.csv"
    fields = ["model", "scaling", "task", "lam", "evaluation", "n",
              "rmse_vs_MLP_prediction", "corr_with_MLP_prediction",
              "explained_variance_of_MLP_prediction", "rmse_vs_y", "mae_vs_y",
              "explained_variance_of_y", "effective_dof", "n_items"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in metrics:
            w.writerow({k: r.get(k) for k in fields})
    np.savez_compressed(
        K.DATA / "surrogate_fits_add.npz",
        **{k.replace("|", "__"): np.concatenate([v["w"], [v["b"]]])
           for k, v in fits.items()})
    print("[phase2] gap D_check: mse ADD %.3f -> MLP %.3f; improved %.1f%%"
          % (gap["D_check (neither model fitted these labels)"]["mse_ADD_NORM"],
             gap["D_check (neither model fitted these labels)"]["mse_MLP_NORM"],
             100 * gap["D_check (neither model fitted these labels)"]["fraction_improved"]))
    for r in metrics:
        if r["evaluation"] == "D_check" and r["lam"] in (0.01, 0.02):
            print(f"[phase2] P-ADD {r['scaling']:12s} {r['task']:10s} lam={r['lam']}: "
                  f"MLP-fidelity rmse {r['rmse_vs_MLP_prediction']:.3f} "
                  f"R2 {r['explained_variance_of_MLP_prediction']:+.3f} | "
                  f"y-rmse {r['rmse_vs_y']:.3f}")


if __name__ == "__main__":
    main()
