"""Phase D — joint cross-column computation under the same ridge / df framework.

``K_cross = 0.5 * [(Z Z^T)^o2 - (Z^o2)(Z^o2)^T]`` is the Gram matrix of every distinct
off-diagonal column product ``z_s z_t`` (s < t).  It is added, after centring and trace
normalisation, to the normalised ADD-16 additive kernel with a fixed weight of 1.  No
weight scan, no pair selection, no new structural relation.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402
import kernel_engine as KE  # noqa: E402

MODEL = "ADD-16+JOINT"
CONTROL = "ADD-16"


def verify_cross_kernel(X: np.ndarray, fit: np.ndarray) -> dict:
    """Closed-form cross kernel vs an explicitly built ``s < t`` product design."""
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(fit, size=12, replace=False))
    cols = np.sort(rng.choice(np.arange(X.shape[1]), size=40, replace=False))
    rms = np.sqrt(np.mean(X[fit] ** 2, axis=0))
    rms = np.where(rms > 0, rms, 1.0)
    Zs = X[rows][:, cols] / rms[cols]
    Zf = X[rows] / rms
    K_closed = KE.cross_kernel(Zs, Zs)
    K_exp = KE.explicit_cross_kernel(Zs, Zs)
    manual_diag = 0.5 * (np.sum(Zs ** 2, axis=1) ** 2 - np.sum(Zs ** 4, axis=1))
    K_full = KE.cross_kernel(Zf, Zf)
    # self-square terms must be absent: a single-column design has an all-zero kernel
    K_single = KE.cross_kernel(Zs[:, :1], Zs[:, :1])
    return {
        "n_rows_checked": int(rows.size), "n_columns_checked": int(cols.size),
        "max_abs_diff_closed_form_vs_explicit": float(np.max(np.abs(K_closed - K_exp))),
        "max_abs_diff_diag_vs_manual_sqrtsum": float(np.max(np.abs(np.diag(K_closed) - manual_diag))),
        "single_column_kernel_max_abs": float(np.max(np.abs(K_single))),
        "max_abs_diff_subset_vs_full_columns": float(np.max(np.abs(K_closed - K_full))),
        "note": ("the 40-column subset and the full 1529-column cross kernels differ (as they "
                 "must); the closed form is verified against the explicit s<t product design on "
                 "the same 40 columns and against sum_{s<t} z_s^2 z_t^2 on the diagonal"),
    }


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    fit = R["fit"]
    folds = A.folds()
    X = A.X_norm()
    yq2 = A.target("Q2")
    ycont = A.target("CONT")
    grid = A.DF_GRID
    (A.RUNS / "joint").mkdir(parents=True, exist_ok=True)

    ver = verify_cross_kernel(X, fit)

    curve: list[dict] = []
    fold_pred: dict[tuple[str, int, int], np.ndarray] = {}
    fold_target_q2 = np.full(4200, np.nan)
    fold_target_q2[:] = yq2
    fold_meta: list[dict] = []
    joint_spectra: list[dict] = []
    for f in sorted(np.unique(folds)):
        tr = fit[folds != f]
        va = fit[folds == f]
        t_q2, q2_info = A.target_q2_fold(tr)
        fold_target_q2[va] = t_q2[va]
        m = KE.KernelModel.build(MODEL, tr, X, joint=True)
        fold_meta.append({"fold": int(f), "n_train": int(tr.size), "q2_fold": q2_info,
                          **m.spectrum})
        joint_spectra.append({"fold": int(f), "negative_eigen_mass": m.spectrum["negative_eigen_mass"],
                              "eig_min": float(m.w[-1]), "trace": m.spectrum["trace"]})
        for target in ("Q2", "CONT"):
            yt = t_q2 if target == "Q2" else ycont
            var_tr = float(np.mean((yt[tr] - yt[tr].mean()) ** 2))
            for df in grid:
                lam = m.lambda_for(df)
                if lam is None:
                    curve.append({"model": MODEL, "target": target, "fold": int(f),
                                  "df_target": df, "feasible": False, "n_train": int(tr.size)})
                    continue
                sol = m.solve(yt, lam)
                pred = m.predict_from_solution(sol, va, X)
                fold_pred[(target, int(f), int(df))] = pred
                mse = float(np.mean((pred - yt[va]) ** 2))
                curve.append({"model": MODEL, "target": target, "fold": int(f),
                              "df_target": df, "feasible": True, "lambda": float(lam),
                              "df_actual": float(sol["df_actual"]),
                              "fold_val_mse": mse, "fold_val_rmse": float(np.sqrt(mse)),
                              "fold_train_target_var": var_tr, "ratio": mse / var_tr,
                              "n_train": int(tr.size), "n_val": int(va.size)})
        print(f"  joint fold {f} done ({time.perf_counter() - t0:.1f}s)")
        del m

    selection: dict = {}
    selected: dict[str, int] = {}
    for target in ("Q2", "CONT"):
        sel = {}
        for df in grid:
            vals = [r["ratio"] for r in curve if r["target"] == target
                    and r["df_target"] == df and r["feasible"]]
            n_all = len([r for r in curve if r["target"] == target and r["df_target"] == df])
            ok = len(vals) == n_all and n_all > 0
            sel[str(df)] = {"mean_ratio": float(np.mean(vals)) if ok else None,
                            "n_folds_used": len(vals), "feasible_all_folds": ok}
        feasible = [df for df in grid if sel[str(df)]["feasible_all_folds"]]
        best = min(feasible, key=lambda d: (sel[str(d)]["mean_ratio"], d))
        selected[target] = int(best)
        selection[target] = {"grid": sel, "selected_df": int(best),
                             "selected_mean_ratio": sel[str(best)]["mean_ratio"]}

    oof: dict[str, np.ndarray] = {}
    rows_out: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    for target in ("Q2", "CONT"):
        df = selected[target]
        p = np.full(4200, np.nan)
        for f in sorted(np.unique(folds)):
            va = fit[folds == f]
            p[va] = fold_pred[(target, int(f), df)]
        oof[target] = p
        predictions[f"{MODEL}__OOF__{target}"] = p.copy()
        yt = fold_target_q2 if target == "Q2" else ycont
        mse = float(np.mean((p[fit] - yt[fit]) ** 2))
        rows_out.append({"model": MODEL, "target": target, "variant": "OOF", "split": "fit",
                         "n": int(fit.size), "mse": mse, "rmse": float(np.sqrt(mse)),
                         "mae": float(np.mean(np.abs(p[fit] - yt[fit]))),
                         "skill": A.skill(mse, float(yt[fit].mean()), yt[fit]),
                         "df_selected": df, "lambda": None,
                         "note": "fold-specific Q2 target for the Q2 rows"})

    mfull = KE.KernelModel.build(MODEL, fit, X, joint=True)
    meta = {"model": MODEL, "selected_df": selected, "full_spectrum": mfull.spectrum,
            "basis": mfull.spec.identities(), "cross_kernel": ver,
            "kernel_config": {"weight": 1.0, "normalisation": "centred trace",
                              "additive_normalised": True,
                              "includes_size_features": True,
                              "size_feature_disclosure": ("the two size features are inside Z, so the "
                                                          "joint kernel also contains structure x size "
                                                          "products")}}
    np.savez_compressed(A.RUNS / "joint" / "basis.npz", knots=mfull.spec.knots,
                        scale=mfull.spec.scale, keep=mfull.spec.keep, z_rms=mfull.z_rms)
    for target in ("Q2", "CONT"):
        yt = yq2 if target == "Q2" else ycont
        df = selected[target]
        lam = mfull.lambda_for(df)
        sol = mfull.solve(yt, lam)
        pred = mfull.predict_from_solution(sol, np.arange(4200), X)
        predictions[f"{MODEL}__FULL__{target}"] = pred
        meta[f"{target}_full"] = {"lambda": float(lam), "df_actual": float(sol["df_actual"]),
                                  "rank_used": int(sol["rank_used"]),
                                  "alpha_hash": A.hash_array(sol["alpha"]),
                                  "intercept": float(sol["intercept"]),
                                  "alpha_norm": float(np.linalg.norm(sol["alpha"]))}
        np.savez_compressed(A.RUNS / "joint" / f"{target}__solution.npz",
                            alpha=sol["alpha"], intercept=np.array([sol["intercept"]]),
                            lambda_=np.array([lam]), fit_rows=fit, df=np.array([df]))
        for split in A.SPLIT_ROWS:
            rr = R[split]
            m = A.full_metrics(yt[rr], pred[rr], A.target_constant(target))
            rows_out.append({"model": MODEL, "target": target, "variant": "FULL",
                             "split": split, **m, "df_selected": df, "lambda": float(lam)})

    # matched-df comparison against the already computed ADD-16 curve
    add16 = []
    import csv as _csv
    with open(A.ANALYSIS / "ridge_cv_curves.csv") as fh:
        for r in _csv.DictReader(fh):
            if r["model"] == CONTROL and r["feasible"] == "True":
                add16.append({"target": r["target"], "fold": int(r["fold"]),
                              "df_target": int(r["df_target"]), "ratio": float(r["ratio"])})
    matched = {}
    for target in ("Q2", "CONT"):
        for df in grid:
            a = [r["ratio"] for r in add16 if r["target"] == target and r["df_target"] == df]
            j = [r["ratio"] for r in curve if r["target"] == target and r["df_target"] == df
                 and r["feasible"]]
            if len(a) == len(j) and len(a) > 0:
                matched[f"{target}|{df}"] = {
                    "add16_mean_ratio": float(np.mean(a)),
                    "joint_mean_ratio": float(np.mean(j)),
                    "delta_ratio_joint_minus_add16": float(np.mean(j) - np.mean(a)),
                    "per_fold_delta": [float(x - y) for x, y in zip(j, a)]}
    A.write_csv(A.ANALYSIS / "phaseD_cv_curves.csv", curve)
    A.write_json(A.ANALYSIS / "joint_kernel.json",
                 {"selection": selection, "selected_df": selected,
                  "matched_df_comparison": matched,
                  "folds": fold_meta, "joint_kernel_verification": ver,
                  "psd": joint_spectra,
                  "config": meta["kernel_config"],
                  "note": ("same effective df still does not mean identical function complexity; "
                           "the comparison reduces but does not remove that ambiguity")})
    np.savez_compressed(A.RUNS / "joint" / "phaseD_predictions.npz", **predictions)
    A.write_json(A.RUNS / "joint" / "config.json", meta)
    A.write_csv(A.ANALYSIS / "phaseD_metrics.csv", rows_out)
    print(f"phaseD wall clock {time.perf_counter() - t0:.1f}s")
    print("selected", selected)
    for k, v in matched.items():
        print(k, round(v["add16_mean_ratio"], 4), round(v["joint_mean_ratio"], 4))


if __name__ == "__main__":
    main()
