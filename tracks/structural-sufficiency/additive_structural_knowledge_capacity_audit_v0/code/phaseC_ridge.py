"""Phase C — practical high-capacity additive functions (ADD-4 / ADD-16), ridge + CV.

Frozen input vocabulary, frozen scaffold folds, D_fit-only fitting, fixed effective-df
grid.  Knots come from the *input distribution* (not from a supervised checkpoint);
each model/target picks its df by the mean of ``fold-val native MSE / fold-train target
variance``.  D_check/Valid never select anything.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402
import kernel_engine as KE  # noqa: E402

MODELS = ("ADD-4", "ADD-16")
TARGETS = ("Q2", "CONT")


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    fit = R["fit"]
    folds = A.folds()
    X = A.X_norm()
    yq2 = A.target("Q2")
    ycont = A.target("CONT")
    grid = A.DF_GRID
    (A.RUNS / "ridge").mkdir(parents=True, exist_ok=True)

    curve: list[dict] = []
    fold_pred: dict[tuple[str, str, int, int], np.ndarray] = {}
    fold_targets: dict[str, np.ndarray] = {t: np.full(4200, np.nan) for t in TARGETS}
    fold_targets["Q2"][:] = yq2
    fold_targets["CONT"][:] = ycont
    fold_meta: list[dict] = []

    for model in MODELS:
        for f in sorted(np.unique(folds)):
            tr = fit[folds != f]
            va = fit[folds == f]
            t_q2, q2_info = A.target_q2_fold(tr)
            fold_targets["Q2"][va] = t_q2[va]
            m = KE.KernelModel.build(model, tr, X)
            fold_meta.append({"model": model, "fold": int(f), "n_train": int(tr.size),
                              "q2_fold": q2_info, **{k: m.spectrum[k] for k in
                                                     ("width", "eig_max", "rank_1e-10", "rank_1e-8",
                                                      "trace", "negative_eigen_mass")}})
            for target in TARGETS:
                yt = t_q2 if target == "Q2" else ycont
                var_tr = float(np.mean((yt[tr] - yt[tr].mean()) ** 2))
                for df in grid:
                    lam = m.lambda_for(df)
                    if lam is None:
                        curve.append({"model": model, "target": target, "fold": int(f),
                                      "df_target": df, "feasible": False, "n_train": int(tr.size)})
                        continue
                    sol = m.solve(yt, lam)
                    pred = m.predict_from_solution(sol, va, X)
                    pred = pred  # native units already
                    fold_pred[(model, target, int(f), int(df))] = pred
                    mse = float(np.mean((pred - yt[va]) ** 2))
                    curve.append({"model": model, "target": target, "fold": int(f),
                                  "df_target": df, "feasible": True, "lambda": float(lam),
                                  "df_actual": float(sol["df_actual"]),
                                  "fold_val_mse": mse, "fold_val_rmse": float(np.sqrt(mse)),
                                  "fold_train_target_var": var_tr, "ratio": mse / var_tr,
                                  "n_train": int(tr.size), "n_val": int(va.size)})
            print(f"  {model} fold {f} done ({time.perf_counter() - t0:.1f}s)")
            del m

    # ---- selection -----------------------------------------------------------
    selection: dict[str, dict] = {}
    selected: dict[tuple[str, str], int] = {}
    for model in MODELS:
        for target in TARGETS:
            sel = {}
            for df in grid:
                vals = [r["ratio"] for r in curve
                        if r["model"] == model and r["target"] == target
                        and r["df_target"] == df and r["feasible"]]
                n_all = len([r for r in curve if r["model"] == model and r["target"] == target
                             and r["df_target"] == df])
                ok = len(vals) == n_all and n_all > 0
                sel[str(df)] = {"mean_ratio": float(np.mean(vals)) if ok else None,
                                "n_folds_used": len(vals), "feasible_all_folds": ok}
            feasible = [df for df in grid if sel[str(df)]["feasible_all_folds"]]
            best = min(feasible, key=lambda d: (sel[str(d)]["mean_ratio"], d))
            selected[(model, target)] = int(best)
            selection.setdefault(model, {})[target] = {
                "grid": sel, "selected_df": int(best),
                "selected_mean_ratio": sel[str(best)]["mean_ratio"],
                "common_feasible_df": [int(d) for d in feasible],
            }

    # ---- OOF + full D_fit models --------------------------------------------
    main_rows: list[dict] = []
    predictions: dict[str, np.ndarray] = {}
    oof_mse: dict[tuple[str, str], float] = {}
    for model in MODELS:
        oof = np.full(4200, np.nan)
        for target in TARGETS:
            df = selected[(model, target)]
            for f in sorted(np.unique(folds)):
                va = fit[folds == f]
                oof[va] = fold_pred[(model, target, int(f), df)]
            oof_mse[(model, target)] = float(np.mean((oof[fit] - fold_targets[target][fit]) ** 2))
            predictions[f"{model}__OOF__{target}"] = oof.copy()
            ft = np.abs(oof[fit] - fold_targets[target][fit])
            main_rows.append({"model": model, "target": target, "variant": "OOF",
                              "split": "fit", "n": int(fit.size),
                              "mse": oof_mse[(model, target)],
                              "rmse": float(np.sqrt(oof_mse[(model, target)])),
                              "mae": float(ft.mean()),
                              "skill": A.skill(oof_mse[(model, target)],
                                               float(fold_targets[target][fit].mean()),
                                               fold_targets[target][fit]),
                              "df_selected": df, "lambda": None,
                              "note": "fold-specific Q2 target/reps for the Q2 OOF rows"})
        print(f"  {model} CV selected {[(t, selected[(model, t)]) for t in TARGETS]} "
              f"({time.perf_counter() - t0:.1f}s)")

        mfull = KE.KernelModel.build(model, fit, X)
        meta = {"model": model, "selected_df": {t: selected[(model, t)] for t in TARGETS},
                "full_spectrum": mfull.spectrum,
                "basis": mfull.spec.identities(),
                "knot_quantiles": {model: KE.KNOT_QUANTILES[model]}}
        np.savez_compressed(A.RUNS / "ridge" / f"{model}_basis.npz",
                            knots=mfull.spec.knots, scale=mfull.spec.scale,
                            keep=mfull.spec.keep)
        for target in TARGETS:
            yt = yq2 if target == "Q2" else ycont
            df = selected[(model, target)]
            lam = mfull.lambda_for(df)
            assert lam is not None
            sol = mfull.solve(yt, lam)
            pred = mfull.predict_from_solution(sol, np.arange(4200), X)
            predictions[f"{model}__FULL__{target}"] = pred
            meta[f"{target}_full"] = {"lambda": float(lam), "df_actual": float(sol["df_actual"]),
                                      "rank_used": int(sol["rank_used"]),
                                      "alpha_hash": A.hash_array(sol["alpha"]),
                                      "intercept": float(sol["intercept"]),
                                      "alpha_norm": float(np.linalg.norm(sol["alpha"]))}
            np.savez_compressed(A.RUNS / "ridge" / f"{model}__{target}__solution.npz",
                                alpha=sol["alpha"], intercept=np.array([sol["intercept"]]),
                                lambda_=np.array([lam]), fit_rows=fit, df=np.array([df]))
            for split in A.SPLIT_ROWS:
                rr = R[split]
                sv = rr[rr < 4200]
                if split == "fit":
                    m = A.full_metrics(yt[rr], pred[rr], A.target_constant(target))
                    main_rows.append({"model": model, "target": target, "variant": "FULL",
                                      "split": "fit", **{k: v for k, v in m.items()},
                                      "df_selected": df, "lambda": float(lam)})
                else:
                    m = A.full_metrics(yt[rr], pred[rr], A.target_constant(target))
                    main_rows.append({"model": model, "target": target, "variant": "FULL",
                                      "split": split, **{k: v for k, v in m.items()},
                                      "df_selected": df, "lambda": float(lam)})
        A.write_json(A.RUNS / "ridge" / f"{model}_config.json", meta)
        del mfull

    A.write_csv(A.ANALYSIS / "ridge_cv_curves.csv", curve)
    A.write_json(A.ANALYSIS / "ridge_selection.json",
                 {"selection": selection, "selected_df": {k[0] + "|" + k[1]: v for k, v in selected.items()},
                  "oof_mse": {k[0] + "|" + k[1]: v for k, v in oof_mse.items()},
                  "folds": fold_meta,
                  "df_grid": list(grid),
                  "selection_rule": "argmin over df of mean_fold(fold-val native MSE / fold-train target variance); ties -> smaller df"})
    np.savez_compressed(A.RUNS / "ridge" / "phaseC_predictions.npz", **predictions)
    A.write_csv(A.ANALYSIS / "phaseC_metrics.csv", main_rows)
    print(f"phaseC wall clock {time.perf_counter() - t0:.1f}s")
    for k, v in selected.items():
        print(k, v, "oof_mse", round(oof_mse[k], 4))


if __name__ == "__main__":
    main()
