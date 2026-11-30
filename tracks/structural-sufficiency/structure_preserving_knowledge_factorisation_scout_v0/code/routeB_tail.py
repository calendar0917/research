"""Route B — structural residual corrector on OOF core predictions (CPU).

BASE       : uncalibrated core prediction (p_ensemble or p_full)
CAL        : affine calibration a + b*p fitted on D_fit OOF only
CAL+CORE   : CAL + ridge on r_oof with the CORE kernel (1431 counts + 2 size features)
CAL+TAIL   : CAL + ridge on r_oof with the TAIL kernel (9545 truncated size-3/4 counts)
CAL+JOINT  : CAL + ridge on r_oof with 0.5 K_CORE + 0.5 K_TAIL

Every kernel is fit-centred and trace-normalised on D_fit, fixed effective df 300.
The calibration and the corrector are fitted once and applied unchanged to both
base predictions; nothing is refitted per split and no df/weight is searched.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

import spkf_common as P


def kern(F, fit: np.ndarray) -> np.ndarray:
    K = F @ F.T
    K = np.asarray(K.toarray() if sp.issparse(K) else K, np.float64)
    K = 0.5 * (K + K.T)
    s = float(np.trace(K[np.ix_(fit, fit)]) / fit.size)
    return K / s if s > 0 else K


def main() -> None:
    t0 = time.perf_counter()
    idx = P.split_index()
    fit = idx["fit"]
    y = P.labels()
    rows = P.allowed_rows()

    # --- OOF predictions -------------------------------------------------
    preds, held = [], np.zeros(rows.size, np.int64)
    for k in (0, 1, 2):
        z = np.load(P.RUNS / f"OOF-NORM-fold{k}" / "predictions.npz")
        assert np.array_equal(np.asarray(z["row_id"]), rows)
        preds.append(np.asarray(z["pred"], np.float64))
    preds = np.stack(preds)
    foldvec = P.fit_fold_labels()
    p_oof = np.full(rows.size, np.nan)
    for k in (0, 1, 2):
        rows_k = fit[foldvec == k]
        p_oof[rows_k] = preds[k][rows_k]
    excl = []
    for k in (0, 1, 2):
        rows_k = fit[foldvec == k]
        z = np.load(P.RUNS / f"OOF-NORM-fold{k}" / "predictions.npz")
        tr = np.asarray(z["fold_train_rows"])
        excl.append({"fold": k, "n_heldout": int(rows_k.size),
                     "heldout_rows_in_fold_train": int(np.isin(rows[rows_k], tr).sum()),
                     "n_fold_train": int(tr.size),
                     "oof_rows_filled": int(np.isfinite(p_oof[rows_k]).sum())})
    assert all(e["heldout_rows_in_fold_train"] == 0 for e in excl)
    assert np.isfinite(p_oof[fit]).all()
    p_ens = preds.mean(axis=0)
    p_full = P.predict_rows("A-INV-NORM")

    # --- calibration on D_fit OOF only -----------------------------------
    X = np.column_stack([np.ones(fit.size), p_oof[fit]])
    coef, *_ = np.linalg.lstsq(X, y[fit], rcond=None)
    a, b = float(coef[0]), float(coef[1])
    r_oof = y - (a + b * p_oof)
    r_oof_fit = r_oof[fit]

    # --- kernels ---------------------------------------------------------
    D, d = P.frozen_design("A-INV-NORM")
    ct = P.core_tail()
    F_core = D                                        # 1433 = size(2) + 1431 FROZEN
    tail = ct["tail_cols"]
    F_tail = P.norm_sparse(ct["all"]["X"][:, tail])   # sparse, n/sqrt(N)
    K_core = kern(F_core, fit)
    K_tail = kern(F_tail, fit)
    K_joint = 0.5 * K_core + 0.5 * K_tail
    print(f"[tail] kernels built {time.perf_counter() - t0:.0f}s "
          f"core={F_core.shape} tail={F_tail.shape}", flush=True)

    corr, meta_k = {}, {}
    for name, K in (("CORE", K_core), ("TAIL", K_tail), ("JOINT", K_joint)):
        pred, actual = P.U.ridge_final(K, r_oof, fit, P.TAIL_DF)
        corr[name] = pred
        meta_k[name] = {"effective_df": float(actual)}

    arms = {}
    for base_name, base in (("ensemble", p_ens), ("full", p_full)):
        arms[(base_name, "BASE")] = base
        arms[(base_name, "CAL")] = a + b * base
        for name in ("CORE", "TAIL", "JOINT"):
            arms[(base_name, f"CAL+{name}")] = a + b * base + corr[name]

    rows_out = []
    for (base_name, arm), pred in arms.items():
        rec = {"base": base_name, "arm": arm, "cal_a": a, "cal_b": b}
        for s in ("fit", "check", "valid"):
            e = pred[idx[s]] - y[idx[s]]
            rec[f"rmse_{s}"] = float(np.sqrt(np.mean(e ** 2)))
            rec[f"mae_{s}"] = float(np.mean(np.abs(e)))
            rec[f"corr_{s}"] = float(np.corrcoef(pred[idx[s]], y[idx[s]])[0, 1])
            base_e = arms[(base_name, "BASE")][idx[s]] - y[idx[s]]
            rec[f"mse_gain_vs_BASE_{s}"] = float(np.mean(base_e ** 2) - np.mean(e ** 2))
            ce = arms[(base_name, "CAL")][idx[s]] - y[idx[s]]
            rec[f"mse_gain_vs_CAL_{s}"] = float(np.mean(ce ** 2) - np.mean(e ** 2))
        if arm == "BASE":
            rec["correction_rms_check"] = 0.0
            rec["correction_rms_valid"] = 0.0
            rec["corr_correction_abserr_check"] = ""
        else:
            c = pred - (a + b * arms[(base_name, "BASE")])
            rec["correction_rms_check"] = float(np.sqrt(np.mean(c[idx["check"]] ** 2)))
            rec["correction_rms_valid"] = float(np.sqrt(np.mean(c[idx["valid"]] ** 2)))
            rec["corr_correction_abserr_check"] = float(np.corrcoef(
                c[idx["check"]], np.abs(arms[(base_name, "BASE")][idx["check"]] - y[idx["check"]]))[0, 1])
        for s in ("check", "valid"):
            base_e = arms[(base_name, "BASE")][idx[s]] - y[idx[s]]
            e = pred[idx[s]] - y[idx[s]]
            g = base_e ** 2 - e ** 2
            rec[f"gross_pos_gain_{s}"] = float(g[g > 0].sum())
            rec[f"gross_neg_gain_{s}"] = float(g[g < 0].sum())
            rec[f"net_sse_gain_{s}"] = float(g.sum())
        rows_out.append(rec)
        print(f"[tail] {base_name:8s} {arm:12s} check={rec['rmse_check']:.4f} "
              f"valid={rec['rmse_valid']:.4f} mae_check={rec['mae_check']:.4f}", flush=True)

    P.write_csv(P.ANALYSIS / "tail_increment_metrics.csv", rows_out)

    # --- paired scaffold-cluster bootstrap (same draw per split) ---------
    contrasts = []
    pairs = [("CAL+CORE", "CAL"), ("CAL+TAIL", "CAL"), ("CAL+TAIL", "CAL+CORE"),
             ("CAL+JOINT", "CAL+CORE"), ("CAL+JOINT", "CAL+TAIL"),
             ("CAL", "BASE"), ("CAL+CORE", "BASE")]
    for base_name in ("ensemble", "full"):
        for cand, base_arm in pairs:
            for s in ("check", "valid"):
                c = P.paired(arms[(base_name, base_arm)], arms[(base_name, cand)], s)
                contrasts.append({"family": "tail", "base_predictor": base_name,
                                  "candidate": cand, "baseline": base_arm,
                                  **{k: v for k, v in c.items() if k != "sign_convention"}})
        # best corrected vs the original full-D_fit model
        for s in ("check", "valid"):
            c = P.paired(p_full, arms[(base_name, "CAL+JOINT")], s)
            contrasts.append({"family": "tail", "base_predictor": base_name,
                              "candidate": "CAL+JOINT", "baseline": "A-INV-NORM-FULL",
                              **{k: v for k, v in c.items() if k != "sign_convention"}})
    P.write_json(P.ANALYSIS / "tail_contrasts.json", contrasts)

    np.savez_compressed(P.RUNS / "tail_correction.npz",
                        row_id=rows, p_oof=p_oof, p_ensemble=p_ens, p_full=p_full,
                        cal=np.asarray([a, b]), correction_core=corr["CORE"],
                        correction_tail=corr["TAIL"], correction_joint=corr["JOINT"],
                        r_oof=r_oof, fold=foldvec,
                        **{f"arm::{k[0]}::{k[1]}": v for k, v in arms.items()})
    P.write_json(P.ANALYSIS / "tail_fit.json", {
        "calibration": {"a": a, "b": b, "fit_scope": "D_fit OOF predictions only"},
        "r_oof_rms_fit": float(np.sqrt(np.mean(r_oof_fit ** 2))),
        "oof_exclusion_checks": excl,
        "kernels": {"n_core_features": int(F_core.shape[1]),
                    "n_tail_features": int(F_tail.shape[1]),
                    "tail_kernel_from": "sparse TAIL counts (n/sqrt(N))",
                    "df_requested": int(P.TAIL_DF), **meta_k},
        "base_predictor_rmse_check": {
            "ensemble": float(np.sqrt(np.mean((p_ens[idx["check"]] - y[idx["check"]]) ** 2))),
            "full": float(np.sqrt(np.mean((p_full[idx["check"]] - y[idx["check"]]) ** 2)))},
        "seconds": time.perf_counter() - t0})
    print(f"[tail] done {time.perf_counter() - t0:.0f}s a={a:.4f} b={b:.4f}", flush=True)


if __name__ == "__main__":
    main()
