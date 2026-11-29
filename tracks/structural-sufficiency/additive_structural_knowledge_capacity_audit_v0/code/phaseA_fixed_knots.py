"""Phase A — freeze the learned ADD structure functions, then solve directly.

A1 recovers the trained knots/coefficients and verifies that the checkpoint, the target
scaler and the reconstructed basis reproduce the stored predictions.
A2 solves three fixed-knot arms per target:

  FROZEN          the historical checkpoint prediction
  FIXED-OLS       least squares on the frozen-knot additive design (D_fit, no dropout)
  FIXED-DROP-OPT  exact minimiser of the contribution-dropout *expected* objective
                  ``J = mean((y-b-sum_s f_s)^2) + p/(1-p) sum_s mean(f_s^2)``,
                  i.e. ridge with ``lambda = p/(1-p)`` on the whitenend per-column basis

A4 audits output scale and in-sample affine calibration of the frozen ADD/MLP/GINE arms.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402

ARM_TARGET = {"A-Q2": "Q2", "A-CONT": "CONT"}
LAM_DROP = A.DROP_LAMBDA


def group_norm_sq_frozen(B: np.ndarray, a: np.ndarray, v: np.ndarray) -> tuple[float, np.ndarray]:
    """``sum_s ||f_s||^2`` and per-group squared norms for the checkpoint coefficients."""
    f = np.einsum("nmk,mk->nm", B, np.concatenate([a[:, None], v], axis=1))
    sq = (f ** 2).sum(axis=0)
    return float(sq.sum()), sq


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    fit, chk, valid = R["fit"], R["check"], R["valid"]
    X = A.X_norm()
    Bfit_all: dict[str, np.ndarray] = {}
    out_metrics: list[dict] = []
    objectives: dict[str, dict] = {}
    preds_store: dict[str, np.ndarray] = {}
    diag: dict[str, dict] = {}

    for arm, kind in ARM_TARGET.items():
        y = A.target(kind)
        const = A.target_constant(kind)
        spec, params = A.frozen_basis(arm)
        active = params["active"]
        a, v = params["a"] * active, params["v"] * active[:, None]
        bias = params["bias"]
        mu_t, sd_t = float(params["meta"]["target_mean"]), float(params["meta"]["target_std"])

        # ---- A1: basis-layout reproduction -----------------------------------
        Bfit = A.frozen_block(X[fit], spec, active)
        Bfit_all[arm] = Bfit
        w_np = np.concatenate([a[:, None], v], axis=1)
        z_fit = bias + np.einsum("nmk,mk->n", Bfit, w_np)
        stored = np.load(A.REPO / A.FROZEN["phase_a"]["frozen_add_checkpoints"][arm]["predictions"])
        stored_all = np.asarray(stored["pred_all_best"], dtype=np.float64)
        rep_err = float(np.max(np.abs((z_fit * sd_t + mu_t) - stored_all[fit])))
        pred_frozen = stored_all.copy()

        # ---- A2: fixed-knot direct solves ------------------------------------
        Ginv, ginfo = A.frozen_group_inverse(X[fit], spec, active)
        K = A.frozen_kernel(Bfit, Ginv)
        Kc = A.center_kernel(K)
        w, V = A.eig_desc(Kc)
        rel = w / max(w[0], 1e-300)
        n = fit.size
        yfit = y[fit]

        sol = {}
        for name, lam, rtol in (("FIXED-OLS", 0.0, 1e-10), ("FIXED-OLS-rtol1e-8", 0.0, 1e-8),
                                ("FIXED-DROP-OPT", LAM_DROP, None)):
            r = A.solve_alpha(Kc, yfit, lam, eig=(w, V), rtol=rtol or 1e-10)
            sol[name] = r

        sum_frozen, sq_frozen = group_norm_sq_frozen(Bfit, a, v)
        resid_frozen = pred_frozen[fit] - yfit
        J_frozen = float((resid_frozen ** 2).sum() + LAM_DROP * sum_frozen) / n

        arm_diag: dict = {
            "target": kind,
            "n_fit": int(n),
            "n_basis": int(Bfit.shape[1] * Bfit.shape[2]),
            "n_active_columns": int(active.sum()),
            "basis_layout_reproduction_max_abs_error": rep_err,
            "gram_info": {k: ginfo[k] for k in ("n_groups", "basis_per_group", "n_singular_groups",
                                               "gram_condition_quantiles")},
            "kernel_rank_1e-10": int(np.sum(rel > 1e-10)),
            "kernel_rank_1e-8": int(np.sum(rel > 1e-8)),
            "kernel_rank_1e-6": int(np.sum(rel > 1e-6)),
            "kernel_eig_max": float(w[0]),
            "kernel_eig_condition_1e-10": float(w[0] / w[w > w[0] * 1e-10].min()),
            "target_mean_fit": A.target_constant(kind),
            "frozen_bias_standardised": bias,
            "frozen_sum_group_norm_sq": sum_frozen,
            "frozen_group_norm_sq_quantiles": np.quantile(sq_frozen, [0.5, 0.9, 0.99, 1.0]).tolist(),
            "frozen_objective_J": J_frozen,
            "frozen_d_fit_mse": float(np.mean(resid_frozen ** 2)),
            "lambda_drop": LAM_DROP,
            "solutions": {},
        }

        for name, r in sol.items():
            alpha, intercept = r["alpha"], r["intercept"]
            pred = np.full(A.lipo().n if False else 4200, np.nan)
            for split in A.SPLIT_ROWS:
                rows_s = R[split]
                Be = A.frozen_block(X[rows_s], spec, active)
                pred[rows_s] = A.frozen_predict(Bfit, Be, Ginv, alpha, intercept)
            pen = float(alpha @ K @ alpha)
            resid = pred[fit] - yfit
            J = float((resid ** 2).sum() + LAM_DROP * pen) / n
            normal_resid = float(np.linalg.norm((Kc + LAM_DROP * np.eye(n)) @ alpha - (yfit - yfit.mean()))
                                 / max(np.linalg.norm(yfit - yfit.mean()), 1e-12))
            preds_store[f"{arm}:{name}"] = pred
            rec = {
                "d_fit_mse": float(np.mean(resid ** 2)),
                "d_fit_rmse": float(np.sqrt(np.mean(resid ** 2))),
                "penalty_sum_group_norm_sq": pen,
                "objective_J": J,
                "objective_J_delta_vs_frozen": J - J_frozen,
                "df": (float(r["df"]) if A.DROP_LAMBDA > 0 or name != "FIXED-OLS" else float(r["rank_used"])),
                "rank_used": int(r["rank_used"]),
                "normal_equation_relative_residual": normal_resid,
                "intercept": float(intercept),
                "alpha_norm": float(np.linalg.norm(alpha)),
                "alpha_plus_orthogonality": float(abs(alpha.sum()) / max(np.linalg.norm(alpha), 1e-30)),
                "pred_std_fit": float(np.std(pred[fit])),
            }
            for split in ("check", "valid"):
                m = A.point_metrics(y[R[split]], pred[R[split]], const)
                rec[f"{split}_rmse"] = m["rmse"]
                rec[f"{split}_mae"] = m["mae"]
                rec[f"{split}_skill"] = m["skill"]
                rec[f"{split}_mse"] = m["mse"]
                rec[f"{split}_pred_std"] = m["pred_std"]
                rec[f"{split}_pearson"] = m["pearson"]
            arm_diag["solutions"][name] = rec
            out_metrics.append({"arm": arm, "target": kind, "variant": name, **rec})

        # FROZEN row of the metrics table
        rec = {"d_fit_mse": float(np.mean(resid_frozen ** 2)),
               "d_fit_rmse": float(np.sqrt(np.mean(resid_frozen ** 2))),
               "penalty_sum_group_norm_sq": sum_frozen,
               "objective_J": J_frozen, "objective_J_delta_vs_frozen": 0.0,
               "df": float(n), "rank_used": int(n), "normal_equation_relative_residual": None,
               "intercept": float(bias * sd_t + mu_t), "alpha_norm": None,
               "alpha_plus_orthogonality": None, "pred_std_fit": float(np.std(pred_frozen[fit]))}
        for split in ("check", "valid"):
            m = A.point_metrics(y[R[split]], pred_frozen[R[split]], const)
            rec[f"{split}_rmse"] = m["rmse"]
            rec[f"{split}_mae"] = m["mae"]
            rec[f"{split}_skill"] = m["skill"]
            rec[f"{split}_mse"] = m["mse"]
            rec[f"{split}_pred_std"] = m["pred_std"]
            rec[f"{split}_pearson"] = m["pearson"]
        out_metrics.append({"arm": arm, "target": kind, "variant": "FROZEN", **rec})
        preds_store[f"{arm}:FROZEN"] = pred_frozen

        # per-column contribution amplitude distribution of the frozen model
        fmat = np.einsum("nmk,mk->nm", Bfit, w_np)
        amp = {
            "per_column_std_quantiles": np.quantile(fmat.std(axis=0), [0.5, 0.9, 0.99, 1.0]).tolist(),
            "per_column_absmean_quantiles": np.quantile(np.abs(fmat).mean(axis=0), [0.5, 0.9, 0.99, 1.0]).tolist(),
            "per_column_absmax_quantiles": np.quantile(np.abs(fmat).max(axis=0), [0.5, 0.9, 0.99, 1.0]).tolist(),
            "n_columns_std_below_0.01": int((fmat.std(axis=0) < 0.01).sum()),
            "top10_columns_by_std": [
                {"column": A.column_labels()[j], "std": float(fmat[:, j].std()),
                 "mean": float(fmat[:, j].mean()), "min": float(fmat[:, j].min()),
                 "max": float(fmat[:, j].max()), "support_rows": int((fmat[:, j] != 0).sum())}
                for j in np.argsort(-fmat.std(axis=0))[:10]],
        }
        arm_diag["contribution_amplitude_fit"] = amp
        # learned-knot sparsification: how much of the 4-knot basis is still alive on D_fit
        Xf = X[fit]
        r = np.maximum(Xf[:, :, None] - spec.knots[None], 0.0) - np.maximum(-spec.knots[None], 0.0)
        zero_hinge = (r == 0).all(axis=0)
        knots0, _ = A.quantile_knots(Xf, [0.25, 0.50, 0.75, 0.90])
        move = np.abs(spec.knots - knots0)
        arm_diag["learned_basis_sparsification"] = {
            "n_hinges": int(zero_hinge.size),
            "n_hinges_identically_zero_on_d_fit": int(zero_hinge.sum()),
            "n_columns_with_a_dead_hinge": int(zero_hinge.any(axis=1).sum()),
            "n_duplicate_knots_within_column": int(sum(
                len(set(np.round(spec.knots[j], 12))) < spec.knots.shape[1] for j in range(spec.knots.shape[0]))),
            "knot_movement_abs_quantiles": np.nanquantile(move, [0.5, 0.9, 0.99, 1.0]).tolist(),
            "n_active_columns": int(active.sum()),
            "note": "dead hinges and duplicate knots are learned capacity reductions, not input structure",
        }
        diag[arm] = arm_diag
        objectives[arm] = {
            "frozen_J": J_frozen,
            "FIXED-OLS_J": arm_diag["solutions"]["FIXED-OLS"]["objective_J"],
            "FIXED-DROP-OPT_J": arm_diag["solutions"]["FIXED-DROP-OPT"]["objective_J"],
            "J_scale": "sum-of-squares units divided by n; lambda = p/(1-p) = 0.1111",
            "dropout_expected_objective": "J = mean((y-b-sum_s f_s)^2) + p/(1-p) * sum_s mean(f_s^2)",
            "note": ("FIXED-DROP-OPT is the exact minimiser of this quadratic; AdamW decoupled "
                     "weight decay on (a,v) is not identical to it, so the comparison is a "
                     "diagnostic of the dropout-expected objective, not a replay of training"),
        }
        del Bfit_all[arm], Bfit, K, Kc, V, Ginv

    # ---- A4: output-scale and calibration diagnostics -------------------------
    calib: dict[str, dict] = {}
    frozen_preds = {k: v for k, v in preds_store.items() if k.endswith("FROZEN")}
    for arm in ("A-Q2", "M-Q2", "G-Q2", "A-CONT", "M-CONT", "G-CONT"):
        kind = "Q2" if arm.endswith("Q2") else "CONT"
        tgt = A.target(kind)
        const = A.target_constant(kind)
        if arm in frozen_preds:
            p = frozen_preds[arm]
        else:
            z = np.load(A.TDSS / f"runs/{arm}/{arm}_predictions.npz")
            p = np.asarray(z["pred_all_best"], dtype=np.float64)
        rec: dict = {"target": kind, "scope": "D_fit-only" if arm.startswith("A-") else "official-Train-fit",
                     "target_std_d_fit": float(np.std(tgt[fit])),
                     "raw_label_std_d_fit": float(np.std(A.y_raw()[fit]))}
        # in-sample affine calibration fitted on D_fit
        a_c, b_c = np.polyfit(p[fit], tgt[fit], 1)
        for split in ("fit", "check", "valid"):
            r = R[split]
            base = A.point_metrics(tgt[r], p[r], const)
            cal = A.point_metrics(tgt[r], a_c * p[r] + b_c, const)
            a_o, b_o = np.polyfit(p[r], tgt[r], 1)
            orc = A.point_metrics(tgt[r], a_o * p[r] + b_o, const)
            rec[split] = {
                "pred_mean": base["pred_mean"], "target_mean": base["label_mean"],
                "pred_std": base["pred_std"], "target_std": base["label_std"],
                "pred_std_over_target_std": base["pred_std"] / base["label_std"],
                "bias": base["bias"], "pearson": base["pearson"], "spearman": base["spearman"],
                "rmse": base["rmse"], "skill": base["skill"],
                "calibrated_d_fit_affine": {"a": float(a_c), "b": float(b_c), "rmse": cal["rmse"],
                                            "skill": cal["skill"]},
                "oracle_affine_this_split": {"a": float(a_o), "b": float(b_o), "rmse": orc["rmse"],
                                             "skill": orc["skill"],
                                             "note": "uses evaluation labels; descriptive only"},
            }
        calib[arm] = rec

    # ---- saved predictions ---------------------------------------------------
    (A.RUNS / "fixed_knots").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(A.RUNS / "fixed_knots" / "predictions.npz",
                        rows_all=np.arange(A.X_norm().shape[0]),
                        **{k.replace(":", "__"): v for k, v in preds_store.items()})
    A.write_csv(A.ANALYSIS / "fixed_knot_solver_metrics.csv", out_metrics)
    A.write_json(A.ANALYSIS / "solver_objective_diagnostics.json",
                 {"objectives": objectives, "per_arm": diag,
                  "wall_clock_seconds": time.perf_counter() - t0})
    A.write_json(A.ANALYSIS / "calibration_diagnostics.json", calib)
    print(f"phaseA wall clock {time.perf_counter() - t0:.1f}s")
    for arm in ARM_TARGET:
        d = diag[arm]
        print(arm, "J_frozen", round(d["frozen_objective_J"], 4),
              "OLS", round(d["solutions"]["FIXED-OLS"]["objective_J"], 4),
              "DROP", round(d["solutions"]["FIXED-DROP-OPT"]["objective_J"], 4),
              "rank10", d["kernel_rank_1e-10"], "fitMSE", round(d["frozen_d_fit_mse"], 4),
              round(d["solutions"]["FIXED-OLS"]["d_fit_mse"], 6))


if __name__ == "__main__":
    main()
