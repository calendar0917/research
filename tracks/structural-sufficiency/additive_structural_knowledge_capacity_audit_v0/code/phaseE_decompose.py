"""Phase E1/E2 — coarse/fine supervision decomposition with one fixed linear smoother.

``C = T_Q2(y)`` and ``R = y - C``.  For ADD-4, ADD-16 and ADD+JOINT the *CONT-selected*
ridge operator (same df, same lambda) is applied separately to ``C``, ``R`` and ``y``.
Linearity of the solver gives ``H(y) = H(C) + H(R)`` up to numerical tolerance; that is
verified, not assumed.  The Q2-target model with its own independently selected df is a
different model and is stored separately (Phase C).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402
import kernel_engine as KE  # noqa: E402

MODELS = {"ADD-4": False, "ADD-16": False, "ADD-16+JOINT": True}


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    fit = R["fit"]
    X = A.X_norm()
    y = A.y_raw()
    Cq = A.target("Q2")
    Rf = y - Cq
    ycont = A.target("CONT")
    sel_df = {"ADD-4": 600, "ADD-16": 300}
    import json
    psel = json.loads((A.ANALYSIS / "ridge_selection.json").read_text())
    for m in ("ADD-4", "ADD-16"):
        sel_df[m] = int(psel["selection"][m]["CONT"]["selected_df"])
    jsel = json.loads((A.ANALYSIS / "joint_kernel.json").read_text())
    sel_df["ADD-16+JOINT"] = int(jsel["selected_df"]["CONT"])

    out: dict = {
        "definition": {"C": "T_Q2(y) frozen D_fit interval representatives",
                       "R": "y - T_Q2(y)  (interval deviation of the Q2 target)",
                       "note": ("R jumps at the Q2 thresholds, so it is a residual of the "
                                "quantised supervision, not a physical fine-structure effect")},
        "orthogonality": {},
        "models": {},
    }
    for split in ("fit", "check", "valid"):
        rr = R[split]
        c = Cq[rr] - Cq[rr].mean()
        r = Rf[rr] - Rf[rr].mean()
        out["orthogonality"][split] = {
            "centered_inner_product": float(c @ r),
            "corr": float(np.corrcoef(Cq[rr], Rf[rr])[0, 1]) if np.std(Rf[rr]) > 0 else None,
            "var_C": float(np.mean(c ** 2)), "var_R": float(np.mean(r ** 2)),
            "var_y": float(np.mean((y[rr] - y[rr].mean()) ** 2)),
            "var_share_C": float(np.mean(c ** 2) / np.mean((y[rr] - y[rr].mean()) ** 2)),
            "var_share_R": float(np.mean(r ** 2) / np.mean((y[rr] - y[rr].mean()) ** 2)),
        }

    all_splits = np.arange(4200)
    preds_store: dict[str, np.ndarray] = {}
    for name, joint in MODELS.items():
        m = KE.KernelModel.build(name, fit, X, joint=joint)
        df = sel_df[name]
        lam = m.lambda_for(df)
        sols = {}
        for tag, target in (("y", ycont), ("C", Cq), ("R", Rf)):
            sol = m.solve(target, lam)
            pred = m.predict_from_solution(sol, all_splits, X)
            sols[tag] = {"sol": sol, "pred": pred}
            preds_store[f"{name}__{tag}"] = pred
        closure = float(np.max(np.abs(sols["y"]["pred"] - (sols["C"]["pred"] + sols["R"]["pred"]))))
        rec: dict = {"joint": joint, "df_selected_from_CONT": int(df),
                     "lambda": float(lam), "df_actual": float(sols["y"]["sol"]["df_actual"]),
                     "additivity_closure_max_abs": closure, "components": {}}
        for tag in ("C", "R", "y"):
            pred = sols[tag]["pred"]
            tgt = {"C": Cq, "R": Rf, "y": ycont}[tag]
            const = float(tgt[fit].mean())
            crec = {}
            for split in ("fit", "check", "valid"):
                rr = R[split]
                mse = float(np.mean((pred[rr] - tgt[rr]) ** 2))
                var = float(np.mean((tgt[rr] - tgt[rr].mean()) ** 2))
                crec[split] = {
                    "mse": mse, "rmse": float(np.sqrt(mse)),
                    "mse_skill_vs_d_fit_mean": float(1 - mse / np.mean((tgt[rr] - const) ** 2)),
                    "explained_variance_this_split": float(1 - mse / var) if var > 0 else None,
                    "pearson": float(np.corrcoef(tgt[rr], pred[rr])[0, 1]) if np.std(pred[rr]) > 0 else None,
                    "spearman": A.C.spearman(tgt[rr], pred[rr]),
                    "pred_std": float(np.std(pred[rr])), "target_std": float(np.std(tgt[rr])),
                    "pred_mean": float(np.mean(pred[rr])), "target_mean": float(np.mean(tgt[rr])),
                }
            rec["components"][tag] = crec
        # R predictability at two common df values (the CONT-selected df differs by model)
        rec["R_at_common_df"] = {}
        for dfc in (300, 600):
            lamc = m.lambda_for(dfc)
            if lamc is None:
                continue
            solr = m.solve(Rf, lamc)
            pr = m.predict_from_solution(solr, all_splits, X)
            rec["R_at_common_df"][str(dfc)] = {}
            for split in ("check", "valid"):
                rr = R[split]
                var = float(np.mean((Rf[rr] - Rf[rr].mean()) ** 2))
                mser = float(np.mean((pr[rr] - Rf[rr]) ** 2))
                rec["R_at_common_df"][str(dfc)][split] = {
                    "mse": mser, "rmse": float(np.sqrt(mser)),
                    "explained_variance_this_split": float(1 - mser / var),
                    "pearson": float(np.corrcoef(Rf[rr], pr[rr])[0, 1]) if np.std(pr[rr]) > 0 else None,
                    "pred_std": float(np.std(pr[rr])), "target_std": float(np.std(Rf[rr])),
                    "df_actual": float(solr["df_actual"])}
        # error decomposition of the continuous-target prediction:
        # yhat - y = (yhat - C) + (C - y) = eC + eR with eR = -R
        for split in ("check", "valid", "fit"):
            rr = R[split]
            eC = sols["y"]["pred"][rr] - Cq[rr]
            eR = -Rf[rr]
            ey = sols["y"]["pred"][rr] - ycont[rr]
            rec.setdefault("error_decomposition", {})[split] = {
                "mse_y": float(np.mean(ey ** 2)),
                "mse_C_component": float(np.mean(eC ** 2)),
                "mse_R_component": float(np.mean(eR ** 2)),
                "cross_2_mean_eC_eR": float(2 * np.mean(eC * eR)),
                "closure_error": float(abs(float(np.mean(ey ** 2))
                                           - float(np.mean(eC ** 2) + np.mean(eR ** 2)
                                                   + 2 * np.mean(eC * eR)))),
                "corr_yhat_minus_C_with_R": float(np.corrcoef(eC, -eR)[0, 1]),
                "fine_share_of_mse": float(np.mean(eR ** 2) / np.mean(ey ** 2)),
                "cross_share_of_mse": float(2 * np.mean(eC * eR) / np.mean(ey ** 2)),
            }
        # separate R-fit error decomposition (how much of y's error a dedicated R model explains)
        for split in ("check", "valid"):
            rr = R[split]
            eC = sols["C"]["pred"][rr] - Cq[rr]
            eR = sols["R"]["pred"][rr] - Rf[rr]
            ey = eC + eR
            rec.setdefault("error_decomposition_of_sum", {})[split] = {
                "mse_sum": float(np.mean(ey ** 2)),
                "mse_C": float(np.mean(eC ** 2)), "mse_R": float(np.mean(eR ** 2)),
                "cross_2_mean_eC_eR": float(2 * np.mean(eC * eR)),
                "note": "H(C)+H(R) is not a CONT model; this only shows the two fitted components"}
        out["models"][name] = rec
        print(f"  {name} df={df} closure={closure:.2e} "
              f"R check EV={rec['components']['R']['check']['explained_variance_this_split']:.3f} "
              f"({time.perf_counter() - t0:.1f}s)")
        del m

    # frozen-model reference on the same decomposition (prediction of C, R with the
    # frozen ADD/MLP predictions already stored)
    ref: dict = {}
    for arm, kind in (("A-CONT", "CONT"), ("M-CONT", "CONT")):
        z = np.load(A.TDSS / f"runs/{arm}/{arm}_predictions.npz")
        p = np.asarray(z["pred_all_best"], dtype=np.float64)
        rec = {}
        for split in ("check", "valid"):
            rr = R[split]
            eC = p[rr] - Cq[rr]
            eR = -Rf[rr]
            rec[split] = {
                "mse_y": float(np.mean((p[rr] - ycont[rr]) ** 2)),
                "mse_C_component": float(np.mean(eC ** 2)),
                "mse_R_component": float(np.mean(eR ** 2)),
                "cross_2_mean_eC_eR": float(2 * np.mean(eC * eR)),
                "closure_error": float(abs(np.mean((eC + eR) ** 2)
                                           - (np.mean(eC ** 2) + np.mean(eR ** 2)
                                              + 2 * np.mean(eC * eR)))),
                "corr_yhat_minus_C_with_R": float(np.corrcoef(eC, -eR)[0, 1]),
                "fine_share_of_mse": float(np.mean(eR ** 2) / np.mean((eC + eR) ** 2)),
                "note": "frozen CONT checkpoint scored with the same eC/eR split",
            }
        ref[arm] = rec
    out["frozen_reference"] = ref
    out["wall_clock_seconds"] = time.perf_counter() - t0
    A.write_json(A.ANALYSIS / "fine_residual_decomposition.json", out)
    np.savez_compressed(A.RUNS / "ridge" / "phaseE_decomposition_predictions.npz", **preds_store)
    print(f"phaseE decomposition wall clock {time.perf_counter() - t0:.1f}s")
    for split in ("fit", "check", "valid"):
        o = out["orthogonality"][split]
        print(split, "C/R inner", o["centered_inner_product"], "var shares", round(o["var_share_C"], 3),
              round(o["var_share_R"], 3))


if __name__ == "__main__":
    main()
