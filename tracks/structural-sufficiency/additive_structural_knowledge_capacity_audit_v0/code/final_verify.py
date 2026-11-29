"""Delivery verification: everything re-checkable from the stored artifacts.

Checks are recomputations, not statements: metrics are rebuilt from the saved
prediction files, selection is rebuilt from the saved CV curves, the closure identities
are re-evaluated, and the saved solutions are checked to be D_fit-only.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402


def gate(name: str, ok: bool, detail: dict | None = None) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail or {}}


def read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    t0 = time.perf_counter()
    gates: list[dict] = []
    R = A.rows()
    fit = R["fit"]
    chk = R["check"]
    valid = R["valid"]

    required = ["PROTOCOL.md", "configs/frozen.json", "REPORT.md", "NEXT_DIRECTION.md",
                "analysis/verification.json", "analysis/fixed_knot_solver_metrics.csv",
                "analysis/solver_objective_diagnostics.json",
                "analysis/saturated_additive_space.json",
                "analysis/value_support_statistics.json", "analysis/ridge_cv_curves.csv",
                "analysis/main_metrics.csv", "analysis/paired_contrasts.json",
                "analysis/calibration_diagnostics.json",
                "analysis/fine_residual_decomposition.json", "analysis/provenance.json",
                "analysis/ridge_selection.json", "analysis/joint_kernel.json",
                "analysis/phaseC_metrics.csv", "analysis/phaseD_metrics.csv",
                "analysis/scaling_sensitivity.json", "analysis/value_support.csv",
                "analysis/cv_folds.json",
                "runs/fixed_knots/predictions.npz", "runs/ridge/phaseC_predictions.npz",
                "runs/joint/phaseD_predictions.npz", "runs/M-FINE/M-FINE.json",
                "runs/ridge/ADD-4_basis.npz", "runs/ridge/ADD-16_basis.npz",
                "runs/ridge/ADD-4__CONT__solution.npz", "runs/ridge/ADD-16__CONT__solution.npz",
                "runs/joint/basis.npz", "runs/joint/CONT__solution.npz"]
    missing = [p for p in required if not (A.ROUND / p).exists()]
    gates.append(gate("deliverables_exist", not missing, {"missing": missing, "n_required": len(required)}))
    gates.append(gate("figures_exist_leq_4",
                      len(list(A.FIGURES.glob("*.png"))) <= 4,
                      {"figures": [p.name for p in sorted(A.FIGURES.glob("*.png"))]}))

    ver = json.loads((A.ANALYSIS / "verification.json").read_text())
    phase0_pass = bool(ver.get("phase0_all_pass", ver.get("all_pass", False)))
    gates.append(gate("phase0_all_pass", phase0_pass,
                      {"n_gates": ver["n_gates"], "failed": [g["gate"] for g in ver["gates"] if not g["ok"]]}))

    # ---- recompute headline metrics from saved predictions ------------------
    yc = A.target("CONT")
    yq = A.target("Q2")
    z = np.load(A.TDSS / "runs/A-CONT/A-CONT_predictions.npz")
    r_frozen = float(np.sqrt(np.mean((z["pred_all_best"][chk] - yc[chk]) ** 2)))
    ridge = np.load(A.RUNS / "ridge" / "phaseC_predictions.npz")
    r_add4 = float(np.sqrt(np.mean((ridge["ADD-4__FULL__CONT"][chk] - yc[chk]) ** 2)))
    r_add16 = float(np.sqrt(np.mean((ridge["ADD-16__FULL__CONT"][chk] - yc[chk]) ** 2)))
    joint = np.load(A.RUNS / "joint" / "phaseD_predictions.npz")
    r_joint = float(np.sqrt(np.mean((joint["ADD-16+JOINT__FULL__CONT"][chk] - yc[chk]) ** 2)))
    mm = read_csv(A.ANALYSIS / "main_metrics.csv")
    got = {(r["model"], r["split"]): float(r["rmse"]) for r in mm if r["rmse"] not in ("", "nan")}

    def near(a, b, tol=1e-9):
        return abs(a - b) <= tol * max(1.0, abs(b))

    ok = (near(got[("FROZEN:A-CONT", "check")], r_frozen)
          and near(got[("ADD-4:FULL:CONT", "check")], r_add4)
          and near(got[("ADD-16:FULL:CONT", "check")], r_add16)
          and near(got[("ADD+JOINT:FULL:CONT", "check")], r_joint))
    gates.append(gate("main_metrics_match_predictions", ok,
                      {"frozen_add_cont_dcheck_rmse": r_frozen, "ADD-4": r_add4,
                       "ADD-16": r_add16, "ADD+JOINT": r_joint}))

    # ---- selection rule reproduced from the CV curves -----------------------
    curves = read_csv(A.ANALYSIS / "ridge_cv_curves.csv") + read_csv(A.ANALYSIS / "phaseD_cv_curves.csv")
    sel = json.loads((A.ANALYSIS / "ridge_selection.json").read_text())
    jsel = json.loads((A.ANALYSIS / "joint_kernel.json").read_text())
    ok_sel = True
    details = {}
    for model, target in (("ADD-4", "CONT"), ("ADD-4", "Q2"), ("ADD-16", "CONT"), ("ADD-16", "Q2")):
        means = {}
        for df in A.DF_GRID:
            vals = [float(r["ratio"]) for r in curves if r["model"] == model and r["target"] == target
                    and r["df_target"] == str(df) and r["feasible"] == "True"]
            n_all = len([r for r in curves if r["model"] == model and r["target"] == target
                         and r["df_target"] == str(df)])
            if len(vals) == n_all and n_all == 3:
                means[df] = float(np.mean(vals))
        best = min(means, key=lambda d: (means[d], d))
        chosen = int(sel["selection"][model][target]["selected_df"])
        details[f"{model}|{target}"] = {"recomputed": best, "stored": chosen,
                                        "means": {str(k): round(v, 6) for k, v in means.items()}}
        ok_sel &= best == chosen
    for target in ("CONT", "Q2"):
        means = {}
        for df in A.DF_GRID:
            vals = [float(r["ratio"]) for r in curves if r["model"] == "ADD-16+JOINT"
                    and r["target"] == target and r["df_target"] == str(df) and r["feasible"] == "True"]
            n_all = len([r for r in curves if r["model"] == "ADD-16+JOINT" and r["target"] == target
                         and r["df_target"] == str(df)])
            if len(vals) == n_all and n_all == 3:
                means[df] = float(np.mean(vals))
        best = min(means, key=lambda d: (means[d], d))
        chosen = int(jsel["selected_df"][target])
        details[f"ADD-16+JOINT|{target}"] = {"recomputed": best, "stored": chosen}
        ok_sel &= best == chosen
    gates.append(gate("cv_selection_rule_reproduced", ok_sel, details))

    # ---- closure identities --------------------------------------------------
    fine = json.loads((A.ANALYSIS / "fine_residual_decomposition.json").read_text())
    closures = {m: v["additivity_closure_max_abs"] for m, v in fine["models"].items()}
    gates.append(gate("additivity_closure", all(c < 1e-10 for c in closures.values()),
                      {"max_abs_Hy_minus_HC_plus_HR": closures,
                       "C_R_orthogonality_d_fit": fine["orthogonality"]["fit"]["centered_inner_product"]}))

    dec = np.load(A.RUNS / "ridge" / "phaseE_decomposition_predictions.npz")
    key = "ADD-16+JOINT"
    cl = float(np.max(np.abs(dec[f"{key}__y"] - (dec[f"{key}__C"] + dec[f"{key}__R"]))))
    gates.append(gate("decomposition_predictions_close", cl < 1e-10, {"max_abs": cl}))

    sat = json.loads((A.ANALYSIS / "saturated_additive_space.json").read_text())
    ranks = {k: v["rank_by_tolerance"] for k, v in sat["designs"].items() if k.startswith("SAT")}
    reported = all(len(v) == 3 for v in ranks.values())
    intervals = {k: [min(v.values()), max(v.values())] for k, v in ranks.items()}
    gates.append(gate("saturated_rank_reported_with_intervals", reported,
                      {"rank_by_tolerance": ranks, "rank_intervals": intervals,
                       "stable_designs": [k for k, v in ranks.items() if len(set(v.values())) == 1],
                       "tolerance_dependent": [k for k, v in ranks.items() if len(set(v.values())) > 1],
                       "note": "SAT-RAWCOUNT rank is tolerance dependent and is reported as an interval"}))
    gates.append(gate("saturated_floor_below_actual_fit",
                      sat["designs"]["SAT-NORM"]["targets"]["CONT"]["tolerances"]["1e-10"]["mse_min"]
                      < sat["reference_actual_fit_error"]["M-CONT"]["d_fit_mse"],
                      {"sat_norm_floor": sat["designs"]["SAT-NORM"]["targets"]["CONT"]["tolerances"]["1e-10"]["mse_min"],
                       "mlp_actual_fit": sat["reference_actual_fit_error"]["M-CONT"]["d_fit_mse"],
                       "add_actual_fit": sat["reference_actual_fit_error"]["A-CONT"]["d_fit_mse"]}))
    coll = sat["collisions"]
    gates.append(gate("collision_floor_reported",
                      coll["irreducible_collision_mse_norm"] >= 0.0,
                      {"n_distinct_norm_rows": coll["n_distinct_norm_float32_rows"],
                       "collision_mse": coll["irreducible_collision_mse_norm"]}))
    vs = json.loads((A.ANALYSIS / "value_support_statistics.json").read_text())
    gates.append(gate("value_support_identities_reported",
                      vs["width_rational_structure_only"] > 0 and vs["frac_indicators_singleton"] > 0,
                      {"widths": vs["total_basis_width"],
                       "singleton_fraction": vs["frac_indicators_singleton"],
                       "float32_vs_float64_columns_differing": vs["columns_where_float32_differs_from_float64_distinct"]}))

    # ---- solver objective ----------------------------------------------------
    obj = json.loads((A.ANALYSIS / "solver_objective_diagnostics.json").read_text())
    ok_obj = all(v["FIXED-DROP-OPT_J"] < v["frozen_J"] for v in obj["objectives"].values())
    gates.append(gate("dropout_expected_objective_reduced", ok_obj,
                      {k: {"frozen_J": v["frozen_J"], "FIXED-OLS_J": v["FIXED-OLS_J"],
                           "FIXED-DROP-OPT_J": v["FIXED-DROP-OPT_J"]}
                       for k, v in obj["objectives"].items()}))
    fk = read_csv(A.ANALYSIS / "fixed_knot_solver_metrics.csv")
    ols = [float(r["d_fit_mse"]) for r in fk if r["variant"].startswith("FIXED-OLS")]
    frozen = [float(r["d_fit_mse"]) for r in fk if r["variant"] == "FROZEN"]
    gates.append(gate("fixed_ols_improves_training_fit", all(o < f for o, f in zip(sorted(ols), sorted(frozen) * 2)),
                      {"ols_d_fit_mse": sorted(ols), "frozen_d_fit_mse": sorted(frozen)}))

    # ---- paired contrasts are differences of the point skills ---------------
    pairs = json.loads((A.ANALYSIS / "paired_contrasts.json").read_text())
    ok_pair = True
    for split, rec in pairs["splits"].items():
        for k, v in rec.items():
            if k.startswith("_"):
                continue
            ok_pair &= near(v["delta_skill"], v["skill_a"] - v["skill_b"], 1e-9)
            ok_pair &= len(v["delta_skill_ci95"]) == 2
    gates.append(gate("paired_contrast_algebra", ok_pair,
                      {"n_contrasts": {s: len([k for k in r if not k.startswith('_')])
                                       for s, r in pairs["splits"].items()},
                       "n_boot": pairs["spec"]["n_boot"], "seed": pairs["spec"]["seed"]}))

    # ---- D_fit only ----------------------------------------------------------
    ok_fit = True
    for p in (A.RUNS / "ridge").glob("*__solution.npz"):
        zz = np.load(p)
        ok_fit &= int(zz["fit_rows"].size) == fit.size and bool(np.array_equal(np.sort(zz["fit_rows"]), np.sort(fit)))
    for p in (A.RUNS / "joint").glob("*__solution.npz"):
        zz = np.load(p)
        ok_fit &= int(zz["fit_rows"].size) == fit.size and bool(np.array_equal(np.sort(zz["fit_rows"]), np.sort(fit)))
    mf = json.loads((A.RUNS / "M-FINE" / "M-FINE.json").read_text())
    ok_fit &= int(mf["n_fit_rows"]) == fit.size
    ok_fit &= mf["fit_rows_hash"] == A.hash_array(np.sort(fit))
    gates.append(gate("all_solutions_use_df_it_only", ok_fit,
                      {"n_fit": int(fit.size), "fit_rows_hash": A.hash_array(np.sort(fit))}))

    # ---- MLP-FINE selection --------------------------------------------------
    curve = read_csv(A.RUNS / "M-FINE" / "M-FINE_curve.csv")
    idx = int(np.argmin([float(r["valid_rmse"]) for r in curve]))
    gates.append(gate("mlp_fine_best_epoch_is_valid_argmin",
                      int(curve[idx]["epoch"]) == int(mf["best_epoch"]),
                      {"best_epoch": mf["best_epoch"], "argmin_epoch": int(curve[idx]["epoch"]),
                       "n_epochs": len(curve), "best_valid_rmse": mf["best_valid_rmse"]}))

    # ---- saved CV fold identities -------------------------------------------
    cvd = json.loads((A.ANALYSIS / "cv_folds.json").read_text())
    ok_cv = all(v["n_val_rows"] + v["n_train_rows"] == fit.size for v in cvd["folds"].values())
    union = np.sort(np.concatenate([np.asarray(v["val_rows"], dtype=np.int64)
                                    for v in cvd["folds"].values()]))
    ok_cv &= bool(np.array_equal(union, np.sort(fit)))
    ok_cv &= sum(v["n_val_rows"] for v in cvd["folds"].values()) == fit.size * 3 // 3
    gates.append(gate("cv_fold_ids_saved_and_partition_d_fit", ok_cv,
                      {"fold_sizes": {k: v["n_val_rows"] for k, v in cvd["folds"].items()},
                       "val_rows_union_is_d_fit": bool(np.array_equal(union, np.sort(fit))),
                       "basis_hashes_recorded": len(cvd["basis_per_fold"])}))

    # ---- provenance ----------------------------------------------------------
    prov = json.loads((A.ANALYSIS / "provenance.json").read_text())
    gates.append(gate("provenance_complete",
                      prov["execution_regime"]["gpu_hours"] == 0.0
                      and prov["counts"]["new_gine"] == 0
                      and prov["counts"]["new_structure_columns"] == 0,
                      {"gpu_hours": prov["execution_regime"]["gpu_hours"],
                       "round_wall_clock_seconds": prov["round_wall_clock_seconds"],
                       "counts": prov["counts"]}))
    gates.append(gate("wall_clock_within_hard_limit",
                      prov["round_wall_clock_seconds"] < 120 * 60,
                      {"round_wall_clock_seconds": prov["round_wall_clock_seconds"]}))

    ver["phase0_all_pass"] = phase0_pass
    ver["delivery"] = {"all_pass": all(g["ok"] for g in gates), "n_gates": len(gates),
                       "gates": gates, "wall_clock_seconds": time.perf_counter() - t0}
    ver["all_pass"] = bool(phase0_pass and ver["delivery"]["all_pass"])
    A.write_json(A.ANALYSIS / "verification.json", ver)
    failed = [g["gate"] for g in gates if not g["ok"]]
    print(f"final_verify: {len(gates)} gates, failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
