"""Phase B — vocabulary truncation and structural-unit ridge comparison (CPU).

B-FROZEN  FROZEN-INV (1431 columns)
B-ALL     ALL-SEEN-INV (636 primitives + every D_fit-seen size-3/4 type)
B-ORIGINAL frozen FULL+COARSE structure columns (1527)
B-RECURSIVE SPBA recursive-key L0–L2 columns concatenated

All: n_s/sqrt(N_G), no size features, D_fit-only centring, linear kernel, trace
normalisation, fixed 3-fold scaffold CV, df grid {100,300,600,1000}.  CV uses
fold-train-only centring on both kernel sides (target = fold-train mean).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp

import sucb_common as U
import spba_common as C


def run_rep(name: str, X: sp.csr_matrix, y: np.ndarray, fit: np.ndarray,
            fold: np.ndarray, idx: dict[str, np.ndarray],
            info: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    K = U.trace_norm(U.raw_kernel(X), fit)
    dof, cv = U.ridge_cv(K, y, fit, fold)
    pred, actual = U.ridge_final(K, y, fit, dof)
    extra = {**info, "n_columns": int(X.shape[1]), "nnz": int(X.nnz),
             "n_fit_supported_columns": int((np.asarray((X[fit] > 0).sum(axis=0)).ravel() > 0).sum()),
             "selected_dof": int(dof), "actual_dof": float(actual),
             "cv_rmse": float(cv[str(int(dof))]), "cv_all": cv,
             "n_atoms_scaling": "count/sqrt(max(n_atoms,1))",
             "centering": "fold-train only (both kernel sides)",
             "kernel": "linear, fit-trace normalised",
             "seconds": time.perf_counter() - t0}
    row = U.evaluate_pred(name, pred, y, idx, extra)
    row["pred_path"] = U.save_preds("ridge-" + name, pred)
    print(f"[ridge] {name} cols={X.shape[1]} dof={dof} cv={row['cv_rmse']:.4f} "
          f"fit={row['fit_rmse']:.4f} check={row['check_rmse']:.4f} "
          f"valid={row['valid_rmse']:.4f} ({row['seconds']:.1f}s)", flush=True)
    return row


def main() -> None:
    t00 = time.perf_counter()
    y = U.labels()
    fit = U.split_index()["fit"]
    fold = U.L.fit_folds()
    idx = U.split_index()
    rows: list[dict[str, Any]] = []
    sensitivity: list[dict[str, Any]] = []
    info_meta: dict[str, Any] = {}

    # ---- FROZEN-INV ------------------------------------------------------
    Xf, mf = U.frozen_norm_design()
    meta_f = U.counts_meta(mf)
    info_meta["FROZEN"] = meta_f
    rows.append(run_rep("B-FROZEN", Xf, y, fit, fold, idx,
                        {"inventory": "FROZEN-INV", **{k: meta_f[k] for k in
                         ("n_columns", "n_fit_supported_columns", "n_eval_only_primitive_columns")}}))
    blocks_f = [Xf[:, np.where(mf["order"] == k)[0]] for k in (1, 2, 3, 4)]
    Kf = U.blocked_kernel(blocks_f, fit)
    dof, cv = U.ridge_cv(Kf, y, fit, fold)
    pred, actual = U.ridge_final(Kf, y, fit, dof)
    row = U.evaluate_pred("B-FROZEN", pred, y, idx,
                          {"variant": "equal-size-block kernel", "selected_dof": dof,
                           "actual_dof": actual, "cv_rmse": cv[str(dof)],
                           "n_columns": int(Xf.shape[1])})
    row["pred_path"] = U.save_preds("ridge-B-FROZEN-equalblocks", pred)
    sensitivity.append(row)
    print(f"[ridge] B-FROZEN equalblocks dof={dof} cv={row['cv_rmse']:.4f} "
          f"check={row['check_rmse']:.4f} valid={row['valid_rmse']:.4f}", flush=True)
    del Kf, blocks_f

    # ---- ALL-SEEN-INV ----------------------------------------------------
    Xa, ma = U.all_norm_design()
    meta_a = U.counts_meta(ma)
    info_meta["ALL"] = {**meta_a, "n_seen_size34_types": int(ma["n_size34_types"]),
                        "n_seen_type_instances": int(ma["n_seen_instances"])}
    rows.append(run_rep("B-ALL", Xa, y, fit, fold, idx,
                        {"inventory": "ALL-SEEN-INV", **{k: meta_a[k] for k in
                         ("n_columns", "n_fit_supported_columns", "n_eval_only_primitive_columns")}}))
    blocks_a = [Xa[:, np.where(ma["order"] == k)[0]] for k in (1, 2, 3, 4)]
    Ka = U.blocked_kernel(blocks_a, fit)
    dof, cv = U.ridge_cv(Ka, y, fit, fold)
    pred, actual = U.ridge_final(Ka, y, fit, dof)
    row = U.evaluate_pred("B-ALL", pred, y, idx,
                          {"variant": "equal-size-block kernel", "selected_dof": dof,
                           "actual_dof": actual, "cv_rmse": cv[str(dof)],
                           "n_columns": int(Xa.shape[1])})
    row["pred_path"] = U.save_preds("ridge-B-ALL-equalblocks", pred)
    sensitivity.append(row)
    print(f"[ridge] B-ALL equalblocks dof={dof} cv={row['cv_rmse']:.4f} "
          f"check={row['check_rmse']:.4f} valid={row['valid_rmse']:.4f}", flush=True)
    del Ka, blocks_a, Xa

    # ---- ORIGINAL FULL+COARSE -------------------------------------------
    Xo = U.original_design()
    rows.append(run_rep("B-ORIGINAL", Xo, y, fit, fold, idx,
                        {"inventory": "frozen FULL+COARSE (1527 structure columns)"}))
    del Xo

    # ---- RECURSIVE L0–L2 -------------------------------------------------
    blocks, layer_info = U.recursive_blocks()
    Xr = sp.hstack(blocks, format="csr")
    info_meta["RECURSIVE"] = {"layers": {str(k): v for k, v in layer_info.items()},
                              "n_columns": int(Xr.shape[1])}
    rows.append(run_rep("B-RECURSIVE", Xr, y, fit, fold, idx,
                        {"inventory": "SPBA recursive keys L0-L2 (columns concatenated)"}))
    del Xr
    Kr = U.blocked_kernel(blocks, fit)
    dof, cv = U.ridge_cv(Kr, y, fit, fold)
    pred, actual = U.ridge_final(Kr, y, fit, dof)
    row = U.evaluate_pred("B-RECURSIVE", pred, y, idx,
                          {"variant": "equal-layer kernel (historical coordinate)",
                           "selected_dof": dof, "actual_dof": actual,
                           "cv_rmse": cv[str(dof)],
                           "n_columns": int(sum(b.shape[1] for b in blocks))})
    row["pred_path"] = U.save_preds("ridge-B-RECURSIVE-equallayers", pred)
    sensitivity.append(row)
    print(f"[ridge] B-RECURSIVE equal-layers dof={dof} cv={row['cv_rmse']:.4f} "
          f"check={row['check_rmse']:.4f} valid={row['valid_rmse']:.4f}", flush=True)
    del Kr, blocks

    U.write_csv(U.ANALYSIS / "ridge_main.csv",
                [{k: v for k, v in r.items() if k != "pred"} for r in rows])
    U.write_csv(U.ANALYSIS / "ridge_sensitivity.csv",
                [{k: v for k, v in r.items() if k != "pred"} for r in sensitivity])
    U.write_json(U.ANALYSIS / "ridge.json",
                 {"rows": [{k: v for k, v in r.items() if k != "pred"} for r in rows],
                  "sensitivity": [{k: v for k, v in r.items() if k != "pred"}
                                  for r in sensitivity],
                  "inventory_meta": info_meta,
                  "seconds": time.perf_counter() - t00})
    print(f"[ridge] done {time.perf_counter() - t00:.1f}s", flush=True)


if __name__ == "__main__":
    main()
