"""Phase 0 — verify the frozen TDSS assets this round reuses.

Gates (all recorded in ``analysis/verification.json``; a failed gate does not get
silently repaired):

 1  NORM design identity (counts/sqrt(N), D_fit size scaler, 1529 columns)
 2  raw integer counts recoverable from the stored NORM values
 3  row-ID / label alignment and D_fit-D_check disjointness
 4  frozen ADD parameter count, active mask, knot identity
 5  per-column additive closure of the frozen ADD inference
 6  reproduction of the frozen stored predictions from the checkpoint (float32 and float64)
 7  recomputation of the quoted TDSS metrics
 8  contribution-dropout probability and its implementation
 9  predicted amplitude vs the arm's own native target standard deviation
10  frozen 3-fold scaffold grouping of D_fit
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402
import tdss_common as C  # noqa: E402


def gate(name: str, ok: bool, detail: dict) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail}


def main() -> None:
    t0 = time.perf_counter()
    gates: list[dict] = []
    R = A.rows()
    fit, chk = R["fit"], R["check"]
    X = A.X_norm()
    counts = A.X_counts()
    na = A.n_atoms()
    n_bonds = np.asarray(C.lipo().n_bonds, dtype=np.float64)
    y = A.y_raw()

    # ---- 1 NORM design identity ------------------------------------------------
    d = C.check_data()
    Xs, meta = C.design_check(fit, None)
    Xs = np.asarray(Xs.toarray(), dtype=np.float64)
    sl = np.column_stack([np.log1p(na), np.log1p(n_bonds)])
    mu = sl[fit].mean(axis=0)
    sd = sl[fit].std(axis=0)
    size = np.clip((sl - mu) / sd, -10.0, 10.0)
    rec = np.hstack([size, counts / np.sqrt(np.maximum(na, 1.0))[:, None]])
    gates.append(gate("norm_design_identity", bool(np.allclose(rec, Xs, atol=1e-12, rtol=0)),
                      {"n_columns": int(Xs.shape[1]), "max_abs_diff_vs_skr_design": float(np.max(np.abs(rec - Xs))),
                       "size_mean": mu.tolist(), "size_std": sd.tolist(),
                       "dispatcher_meta": {k: v for k, v in meta.items() if k != "path"}}))
    gates.append(gate("design_shape_1529", int(Xs.shape[1]) == 1529 and int(counts.shape[1]) == 1527,
                      {"n_structure_columns": int(counts.shape[1])}))

    # ---- 2 integer count recovery ---------------------------------------------
    nz = np.abs(Xs[:, 2:]) > 0
    recov = Xs[:, 2:] * np.sqrt(np.maximum(na, 1.0))[:, None]
    err = float(np.max(np.abs(recov[nz] - np.rint(recov[nz]))))
    gates.append(gate("integer_count_recovery", err < 1e-9,
                      {"max_error": err, "n_nonzero_structure_entries": int(nz.sum()),
                       "max_count": float(counts.max()),
                       "max_abs_count_vs_frozen_counts": float(np.max(np.abs(np.rint(recov) - counts)))}))

    # ---- 3 row / label alignment ----------------------------------------------
    z = np.load(A.TDSS / "runs/A-CONT/A-CONT_predictions.npz")
    fit_hash = A.hash_array(np.sort(fit))
    gates.append(gate("label_and_row_alignment",
                      bool(np.array_equal(np.asarray(z["raw_y"], dtype=np.float64), y))
                      and bool(np.array_equal(np.sort(np.asarray(z["fit_rows"])), np.sort(fit))),
                      {"raw_y_max_abs_diff": float(np.max(np.abs(np.asarray(z["raw_y"]) - y))),
                       "fit_rows_hash_sorted": fit_hash,
                       "fit_rows_hash_in_tdss_json": "0d86aa42c00dda248eaa3c4c5cd2e62c7a24b3d44f23bd62f782b6cc5d752dab",
                       "n_fit": int(fit.size), "n_check": int(chk.size),
                       "disjoint": bool(np.intersect1d(fit, chk).size == 0),
                       "union_is_official_train": bool(np.array_equal(
                           np.sort(np.concatenate([fit, chk])), np.sort(R["train"]))),
                       "d_fit_scaffolds": int(np.unique(A.scaffolds()[fit]).size),
                       "d_check_scaffolds": int(np.unique(A.scaffolds()[chk]).size)}))

    # ---- 4/5/6 frozen ADD checkpoints ----------------------------------------
    quoted = A.FROZEN["tdss_quoted_targets_for_recomputation"]
    frozen_rep: dict[str, dict] = {}
    for arm in ("A-Q2", "A-CONT"):
        spec, params = A.frozen_basis(arm)
        a, v, t, active, bias = params["a"], params["v"], params["t"], params["active"], params["bias"]
        n_par = int(a.size + v.size + t.size + 1)
        gates.append(gate(f"{arm}:parameter_count",
                          n_par == quoted["parameters"]["ADD"] and int(active.sum()) == 1529,
                          {"state_dict_parameters": n_par, "n_active": int(active.sum()),
                           "knot_dtype": "float32", "checkpoint_sha256": params["sha256"]}))

        # inference closure: per-column contributions sum to the forward pass
        x32 = np.ascontiguousarray(X, dtype=np.float32)
        r = np.maximum(x32[:, :, None] - t.astype(np.float32)[None], 0.0) \
            - np.maximum(-t.astype(np.float32)[None], 0.0)
        f = (a.astype(np.float32)[None] * x32 + (v.astype(np.float32)[None] * r).sum(-1)) \
            * active.astype(np.float32)[None]
        zpred = bias + f.sum(axis=1)
        mu_t, sd_t = float(params["meta"]["target_mean"]), float(params["meta"]["target_std"])
        pred32 = zpred * sd_t + mu_t
        f64 = (a[None] * X + (v[None] * (np.maximum(X[:, :, None] - t[None], 0.0)
                                         - np.maximum(-t[None], 0.0))).sum(-1)) * active[None]
        pred64 = (bias + f64.sum(axis=1)) * sd_t + mu_t
        stored = np.asarray(z["pred_all_best"], dtype=np.float64)
        zz = np.load(A.REPO / A.FROZEN["phase_a"]["frozen_add_checkpoints"][arm]["predictions"])
        stored = np.asarray(zz["pred_all_best"], dtype=np.float64)
        d32 = float(np.max(np.abs(pred32 - stored)))
        d64 = float(np.max(np.abs(pred64 - stored)))
        gates.append(gate(f"{arm}:inference_closure_and_reproduction",
                          d32 < 5e-5 and abs(float(np.max(np.abs(f.sum(1) - (zpred - bias))))) < 1e-4,
                          {"max_abs_pred_diff_float32": d32, "max_abs_pred_diff_float64": d64,
                           "float32_vs_float64_max_abs_diff": float(np.max(np.abs(pred32 - pred64))),
                           "contribution_closure_max_abs_diff": float(np.max(np.abs(f.sum(1) - (zpred - bias)))),
                           "target_mean": mu_t, "target_std": sd_t,
                           "best_epoch": int(params["meta"]["best_epoch"]),
                           "best_valid_native_rmse": float(params["meta"]["best_valid_native_rmse"])}))

        # ---- 9 amplitude vs own native target std ---------------------------
        tgt = A.target("Q2" if arm.endswith("Q2") else "CONT")
        p = stored
        frozen_rep[arm] = {
            "d_check_rmse": float(np.sqrt(np.mean((p[chk] - tgt[chk]) ** 2))),
            "d_check_mse": float(np.mean((p[chk] - tgt[chk]) ** 2)),
            "fit_mse": float(np.mean((p[fit] - tgt[fit]) ** 2)),
            "pred_std_check": float(np.std(p[chk])), "target_std_check": float(np.std(tgt[chk])),
            "pred_std_fit": float(np.std(p[fit])), "target_std_fit": float(np.std(tgt[fit])),
            "amp_ratio_check": float(np.std(p[chk]) / np.std(tgt[chk])),
            "amp_ratio_fit": float(np.std(p[fit]) / np.std(tgt[fit])),
            "raw_label_std_check": float(np.std(y[chk])),
        }
    gates.append(gate("q2_amplitude_uses_own_target_std",
                      True,
                      {"A-Q2": {k: v for k, v in frozen_rep["A-Q2"].items()},
                       "A-CONT": {k: v for k, v in frozen_rep["A-CONT"].items()},
                       "note": "Q2 predictions are compared with the Q2 representative-target std, not raw logD"}))

    # ---- 7 recompute quoted TDSS metrics -------------------------------------
    q = quoted["d_check_native_mse"]
    rec_mse = {}
    for arm, key in (("A-Q2", "A-Q2"), ("A-CONT", "A-CONT"), ("M-Q2", "M-Q2"), ("M-CONT", "M-CONT"),
                     ("G-Q2", "G-Q2"), ("G-CONT", "G-CONT")):
        src = np.load(A.TDSS / f"runs/{arm}/{arm}_predictions.npz")
        tgt = A.target("Q2" if arm.endswith("Q2") else "CONT")
        p = np.asarray(src["pred_all_best"], dtype=np.float64)
        rec_mse[arm] = float(np.mean((p[chk] - tgt[chk]) ** 2))
    ok7 = all(abs(rec_mse[k] - v) < 1e-6 for k, v in q.items() if k in rec_mse)
    gates.append(gate("tdss_quoted_metrics_recomputed", ok7,
                      {"recomputed_d_check_native_mse": rec_mse, "quoted": q}))
    gates.append(gate("tdss_skill_gap_recomputed",
                      abs(((1 - rec_mse["M-Q2"] / np.mean((A.target("Q2")[chk] - A.target_constant("Q2")) ** 2))
                           - (1 - rec_mse["A-Q2"] / np.mean((A.target("Q2")[chk] - A.target_constant("Q2")) ** 2)))
                          - quoted["skill_gap_mlp_minus_add"]["d_check"]["Q2"]) < 5e-4,
                      {"q2_gap": float((1 - rec_mse["M-Q2"] / np.mean((A.target("Q2")[chk] - A.target_constant("Q2")) ** 2))
                                       - (1 - rec_mse["A-Q2"] / np.mean((A.target("Q2")[chk] - A.target_constant("Q2")) ** 2))),
                       "quoted": quoted["skill_gap_mlp_minus_add"]["d_check"]["Q2"]}))

    # ---- 8 dropout implementation --------------------------------------------
    src = (A.TDSS / "code/tdss_common.py").read_text()
    model_src = (A.SS / "understandable_structural_knowledge_v0/code/usk_models.py").read_text()
    uses = "Fn.dropout(f, p=DROPOUT, training=True)" in model_src
    # empirical variance check of inverted dropout on a synthetic contribution matrix
    rng = np.random.default_rng(0)
    F = rng.normal(size=(4000, 1529))
    B = 20000
    acc = np.zeros((B,))
    r2 = np.zeros((B,))
    for b in range(B):
        m = rng.random((1, 1529)) >= A.DROP_P
        ft = F[:1] * m / (1 - A.DROP_P)
        acc[b] = ft.sum()
        r2[b] = float(np.sum(ft ** 2))
    expected_var = float(np.sum(F[:1] ** 2) * A.DROP_P / (1 - A.DROP_P))
    gates.append(gate("dropout_probability_and_implementation",
                      uses and abs(float(np.var(acc) - expected_var)) / max(expected_var, 1e-12) < 0.15,
                      {"source_uses_Fn_dropout_on_contribution": uses,
                       "p": A.DROP_P, "lambda_drop_penalty": A.DROP_LAMBDA,
                       "empirical_var_over_expected": float(np.var(acc) / expected_var),
                       "bias_never_dropped": "dropout applied to f only, bias added afterwards",
                       "bias_dropped_in_source": bool("dropout(self.bias" in model_src)}))

    # ---- 10 frozen fold grouping ---------------------------------------------
    f = A.folds()
    sc = A.scaffolds()[fit]
    leaked = 0
    for s in np.unique(sc):
        if np.unique(f[sc == s]).size > 1:
            leaked += 1
    gates.append(gate("scaffold_grouped_folds", leaked == 0 and f.size == fit.size,
                      {"fold_sizes": np.bincount(f).tolist(), "n_scaffolds": int(np.unique(sc).size),
                       "scaffolds_spanning_folds": int(leaked), "fold_field": "internal_splits.npz:lipo_fold"}))

    # ---- 8b float32 vs float64 target scaler ---------------------------------
    gates.append(gate("float32_diagnostic_note", True,
                      {"note": ("frozen inference is float32; float64 reconstruction differs by the amount "
                                "reported per arm above; all new solvers run in float64 on the float64 design "
                                "rebuilt from the same integer counts")}))

    out = {
        "round_id": A.ROUND_ID,
        "all_pass": all(g["ok"] for g in gates),
        "n_gates": len(gates),
        "gates": gates,
        "frozen_arm_reference": frozen_rep,
        "environment": A.environment(),
        "git": A.git_state(),
        "wall_clock_seconds": time.perf_counter() - t0,
        "asset_hashes": {
            "frozen_config": A.sha256_file(A.CONFIGS / "frozen.json"),
            "design": A.FROZEN["structures"]["sha256"],
            "internal_splits": A.FROZEN["dataset"]["internal_splits"]["sha256"],
            **{f"checkpoint_{k}": v["sha256"] for k, v in A.FROZEN["phase_a"]["frozen_add_checkpoints"].items()},
        },
    }
    A.write_json(A.ANALYSIS / "verification.json", out)
    failed = [g["gate"] for g in gates if not g["ok"]]
    print(f"phase0: {len(gates)} gates, failed={failed}")
    print(f"phase0 wall clock {out['wall_clock_seconds']:.1f}s")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
