"""Phase D.1 (conditional) — exact local root-signature composition ridge (CPU).

D-SIGNATURE: bag of D_fit-seen exact per-atom root signatures, n/sqrt(N).
D-JOINT:     0.5 x trace-normalised FROZEN kernel + 0.5 x SIGNATURE kernel.
Same fold-centred CV / df grid / trace normalisation as Phase B.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

import sucb_common as U
import lscf_common as L
import lscf_structure as S
import spba_common as C


def signature_counts() -> tuple[sp.csr_matrix, dict]:
    inv = U.load_inventory()
    sig, entries = S.root_signatures(inv)
    atom_mol = np.asarray(inv["atom_mol"], np.int64)
    fit = U.split_index()["fit"]
    seen = np.unique(sig[np.isin(atom_mol, fit)])
    seen_set = set(int(x) for x in seen.tolist())
    col = {int(s): i for i, s in enumerate(seen.tolist())}
    keep = np.asarray([int(s) in seen_set for s in sig.tolist()], bool)
    rows = atom_mol[keep]
    cols = np.asarray([col[int(s)] for s in sig[keep].tolist()], np.int64)
    X = sp.coo_matrix((np.ones(rows.size), (rows, cols)),
                      shape=(U.allowed_rows().size, seen.size)).tocsr()
    X.sum_duplicates()
    info = {"n_unique_root_signatures_all": int(len(entries)),
            "n_seen_signatures": int(seen.size),
            "n_atoms": int(sig.size),
            "n_seen_atoms": int(keep.sum()),
            "unseen_root_mass": {
                s: float(1.0 - keep[np.isin(atom_mol, idx)].mean())
                for s, idx in U.split_index().items()},
            "definition": "exact multiset over roots of (order, rooted content id, weight); "
                          "D_fit-only vocabulary, no labels"}
    return X, info


def main() -> None:
    t0 = time.perf_counter()
    y = U.labels()
    fit = U.split_index()["fit"]
    fold = U.L.fit_folds()
    idx = U.split_index()
    Xs, sinfo = signature_counts()
    Xs = U.normalized(Xs, "norm")
    fit_support = np.asarray((Xs[fit] > 0).sum(axis=0)).ravel() > 0
    sinfo["n_columns"] = int(Xs.shape[1])
    sinfo["n_fit_supported_columns"] = int(fit_support.sum())
    sinfo["nnz"] = int(Xs.nnz)
    Xf, mf = U.frozen_norm_design()

    rows = []
    Ksig = U.trace_norm(U.raw_kernel(Xs), fit)
    Kfro = U.trace_norm(U.raw_kernel(Xf), fit)
    del Xf
    reps = {"D-SIGNATURE": Ksig, "D-JOINT": 0.5 * Kfro + 0.5 * Ksig}
    for name, K in reps.items():
        dof, cv = U.ridge_cv(K, y, fit, fold)
        pred, actual = U.ridge_final(K, y, fit, dof)
        extra = {"n_columns": int(Xs.shape[1]) if name == "D-SIGNATURE" else "1431+signatures",
                 "n_fit_supported_columns": sinfo["n_fit_supported_columns"],
                 "selected_dof": int(dof), "actual_dof": float(actual),
                 "cv_rmse": float(cv[str(int(dof))]), "cv_all": cv,
                 "n_atoms_scaling": "count/sqrt(max(n_atoms,1))",
                 "centering": "fold-train only", "kernel":
                     "signature only" if name == "D-SIGNATURE" else "0.5 frozen + 0.5 signature"}
        row = U.evaluate_pred(name, pred, y, idx, extra)
        row["pred_path"] = U.save_preds("ridge-" + name, pred)
        rows.append(row)
        print(f"[signature] {name} dof={dof} cv={row['cv_rmse']:.4f} "
              f"fit={row['fit_rmse']:.4f} check={row['check_rmse']:.4f} "
              f"valid={row['valid_rmse']:.4f}", flush=True)

    base = {r["representation"]: r for r in rows}
    frozen = U.read_json(U.ANALYSIS / "ridge.json")["rows"]
    fb = [r for r in frozen if r["representation"] == "B-FROZEN"][0]
    joint = base["D-JOINT"]
    out = {"signature_support": sinfo,
           "rows": [{k: v for k, v in r.items() if k != "pred"} for r in rows],
           "increment_vs_frozen": {
               "d_signature_check_gain": float(fb["check_rmse"] - base["D-SIGNATURE"]["check_rmse"]),
               "d_signature_cv_gain": float(fb["cv_rmse"] - base["D-SIGNATURE"]["cv_rmse"]),
               "d_joint_check_gain": float(fb["check_rmse"] - joint["check_rmse"]),
               "d_joint_cv_gain": float(fb["cv_rmse"] - joint["cv_rmse"]),
               "d_joint_valid_gain": float(fb["valid_rmse"] - joint["valid_rmse"]),
               "frozen_check_rmse": float(fb["check_rmse"]),
               "frozen_cv_rmse": float(fb["cv_rmse"]),
           },
           "seconds": time.perf_counter() - t0}
    U.write_json(U.ANALYSIS / "phaseD_signature.json", out)
    U.write_csv(U.ANALYSIS / "signature_ridge.csv",
                [{k: v for k, v in r.items() if k != "pred"} for r in rows])
    print(f"[signature] done {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
