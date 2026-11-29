"""Phases B-D — common basis, seven sharing kernels, CV, full D_fit models.

All kernels use the frozen inputs, the same per-fold common basis, the same COARSE+size
branch, the same solver and the same df grid.  Only the FULL coefficient-sharing block R
changes between arms.  Everything is fitted on D_fit rows; D_check/Valid are only
evaluated after the df has been selected from the fold-training curves.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402


def explicit_full_kernel(rows: np.ndarray, gb: dict, br: K.RBranch, Xall: np.ndarray) -> np.ndarray:
    n = rows.size
    out = np.zeros((n, n))
    for g, G in gb.items():
        if not G.transferable:
            continue
        x = Xall[np.ix_(rows, K.BASE + G.cols)]
        Rg = br.blocks[g]
        for k in range(G.n_basis()):
            Bk = G.vec(x, k)
            out += Bk @ Rg @ Bk.T
    return out


def mask_cols(h_full: np.ndarray, which: str) -> np.ndarray:
    if which == "cold":
        return np.nonzero(h_full == 0)[0]
    if which == "rare":
        return np.nonzero((h_full >= 1) & (h_full <= 5))[0]
    return np.zeros(0, dtype=np.int64)


def fitted_from_solution(ridge: K.Ridge, alpha: np.ndarray) -> np.ndarray:
    """intercept + Kn alpha (training fitted values of the centred ridge)."""
    return ridge.V @ (ridge.w * (ridge.V.T @ alpha))


def main() -> None:
    t0 = time.perf_counter()
    R = K.rows()
    fit, fold = R["fit"], R["fold"]
    chk, valid = R["check"], R["valid"]
    S = K.structures()
    sem = K.semantics()
    Xall = K.X()
    sf = np.load(K.RUNS / "support_and_folds.npz")
    perms = np.load(K.RUNS / "permutations.npz")
    perm_of = {f"fold{int(f)}": {s: perms[f"perm_fold{int(f)}_seed{s}"] for s in (0, 1, 2)}
               for f in np.unique(fold)}

    curve: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    solutions: dict[str, np.ndarray] = {}
    meta: dict = {"arms": list(K.ARMS), "targets": list(K.TARGETS), "df_grid": list(K.DF_GRID),
                  "folds": {}, "selection": {}, "kernel_spectra": {}, "checks": {},
                  "basis": {}, "support": {}}
    grid = K.DF_GRID
    fold_ids = sorted(int(f) for f in np.unique(fold))

    # ------------------------------------------------------------ fold assets
    fold_assets: dict[int, dict] = {}
    for f in fold_ids:
        tr = fit[fold != f]
        va = fit[fold == f]
        h = sf[f"h_full_fold{f}"]
        gb = K.build_group_basis(Xall, tr)
        spec = K.cs_basis(tr)
        K_cs = K.cs_train_kernel(spec, tr, Xall)
        Kcs_cross = K.cs_cross(spec, va, tr, Xall)
        fold_assets[f] = {"tr": tr, "va": va, "h": h, "gb": gb, "spec": spec, "K_cs": K_cs,
                          "Kcs_cross": Kcs_cross}
        meta["basis"][f"fold{f}"] = {
            "n_groups": len(gb),
            "n_transferable_groups": int(sum(g.transferable for g in gb.values())),
            "n_basis_total": int(sum(g.n_basis() for g in gb.values())),
            "n_not_transferable_groups": [int(g) for g in gb if not gb[g].transferable],
            "identities": {str(g): gb[g].identities() for g in sorted(gb)},
            "cs_spec": spec.identities(),
            "train_rows": int(tr.size), "val_rows": int(va.size),
            "support": {"h_min": int(h.min()), "h_max": int(h.max()),
                        "n_cold": int((h == 0).sum()),
                        "n_rare": int(((h >= 1) & (h <= 5)).sum()),
                        "n_seen": int((h > 5).sum())},
            "cs_kernel_trace_centred": float(np.trace(K.A.center_kernel(K_cs))),
        }
        print(f"  fold {f} assets: n_basis={meta['basis'][f'fold{f}']['n_basis_total']} "
              f"cs_width={spec.width()} cold={int((h == 0).sum())} "
              f"rare={int(((h >= 1) & (h <= 5)).sum())} ({time.perf_counter() - t0:.1f}s)",
              flush=True)

    # numerical verification of the factorised kernel (fixed 150-row subsample, fold 0)
    f0 = fold_ids[0]
    fa = fold_assets[f0]
    sample = fa["tr"][:150]
    br_real = K.r_branch("REAL", fa["h"], sem)
    K_fac = K.full_train_kernel(sample, fa["gb"], br_real, Xall)
    K_exp = explicit_full_kernel(sample, fa["gb"], br_real, Xall)
    meta["checks"]["kernel_factorisation"] = {
        "rows": int(sample.size), "fold": int(f0), "arm": "REAL",
        "max_abs_diff": float(np.abs(K_fac - K_exp).max()),
        "relative_frobenius": float(np.linalg.norm(K_fac - K_exp) / max(np.linalg.norm(K_exp), 1e-30)),
        "min_eig_explicit": float(np.linalg.eigvalsh((K_exp + K_exp.T) / 2).min()),
    }
    del K_fac, K_exp, br_real

    # ------------------------------------------------------------- fold CV
    for f in fold_ids:
        fa = fold_assets[f]
        tr, va, h, gb, spec, K_cs, Kcs_cross = (fa["tr"], fa["va"], fa["h"], fa["gb"], fa["spec"],
                                                fa["K_cs"], fa["Kcs_cross"])
        tq2, q2_info = K.A.target_q2_fold(tr)
        meta["folds"][f"fold{f}"] = {"q2": q2_info, "n_train": int(tr.size), "n_val": int(va.size)}
        ymap = {"CONT": K.y(), "Q2": tq2}
        cold = mask_cols(h, "cold")
        rare = mask_cols(h, "rare")
        for arm in K.ARMS:
            seed = int(arm.split("-")[1]) if arm.startswith("RANDOM") else None
            br = K.r_branch(arm, h, sem, perm=(perm_of[f"fold{f}"][seed] if seed is not None else None))
            K_full = K.full_train_kernel(tr, gb, br, Xall)
            ridge = K.Ridge.build(K_cs + K_full, tr, K_cs)
            del K_full
            Kcross = Kcs_cross + K.full_cross(va, tr, gb, br, Xall)
            Kcross_cold = (Kcs_cross + K.full_cross(va, tr, gb, br, Xall, zero_cols_a=cold)
                           if cold.size else None)
            Kcross_rare = (Kcs_cross + K.full_cross(va, tr, gb, br, Xall, zero_cols_a=rare)
                           if rare.size else None)
            meta["kernel_spectra"][f"fold{f}|{arm}"] = {**ridge.spectrum(), **br.info}
            for target in K.TARGETS:
                yt = ymap[target]
                var_tr = float(np.mean((yt[tr] - yt[tr].mean()) ** 2))
                for df in grid:
                    lam = ridge.lambda_for(df)
                    if lam is None:
                        curve.append({"arm": arm, "target": target, "fold": f, "df_target": df,
                                      "feasible": False, "n_train": int(tr.size)})
                        continue
                    sol = ridge.solve(yt, lam)
                    pred = ridge.predict(Kcross, sol)
                    mse = float(np.mean((pred - yt[va]) ** 2))
                    fitted = fitted_from_solution(ridge, sol["alpha"])
                    train_mse = float(np.mean((sol["intercept"] + fitted - yt[tr]) ** 2))
                    curve.append({"arm": arm, "target": target, "fold": f, "df_target": df,
                                  "feasible": True, "lambda": float(lam),
                                  "df_actual": float(sol["df_actual"]),
                                  "fold_val_mse": mse, "fold_val_rmse": float(np.sqrt(mse)),
                                  "fold_train_mse": train_mse,
                                  "fold_train_target_var": var_tr, "ratio": mse / var_tr,
                                  "n_train": int(tr.size), "n_val": int(va.size)})
                    solutions[f"fold{f}|{arm}|{target}|df{df}"] = sol["alpha"].astype(np.float64)
                    preds[f"foldval|fold{f}|{arm}|{target}|df{df}"] = pred.astype(np.float64)
                    if df in (K.DF_PRIMARY, K.DF_SENS):
                        preds[f"foldval_masked_cold|fold{f}|{arm}|{target}|df{df}"] = (
                            ridge.predict(Kcross_cold, sol).astype(np.float64)
                            if cold.size else pred.astype(np.float64))
                        preds[f"foldval_masked_rare|fold{f}|{arm}|{target}|df{df}"] = (
                            ridge.predict(Kcross_rare, sol).astype(np.float64)
                            if rare.size else pred.astype(np.float64))
                    if df == K.DF_PRIMARY:
                        beta = K.primal_coefficients(br, gb, tr, Xall, sol["alpha"], ridge)
                        fvals = K.structural_contributions(br, gb, beta, Xall, va)
                        d_cold = fvals[:, cold].sum(axis=1) if cold.size else np.zeros(va.size)
                        d_rare = fvals[:, rare].sum(axis=1) if rare.size else np.zeros(va.size)
                        key = f"fold{f}|{arm}|{target}"
                        cs_part = (Kcs_cross @ sol["alpha"]) / ridge.trace
                        corr = float(ridge.col_mean @ sol["alpha"]) / ridge.trace
                        total = sol["intercept"] + cs_part + fvals.sum(axis=1) - corr
                        meta["checks"][f"closure|{key}"] = {
                            "max_abs_prediction_closure": float(np.abs(total - pred).max()),
                            "cs_part_abs_mean": float(np.abs(cs_part).mean()),
                            "correction": float(corr),
                            "cold_delta_closure": (float(np.abs(
                                d_cold - (pred - ridge.predict(Kcross_cold, sol))).max())
                                if cold.size else 0.0),
                            "rare_delta_closure": (float(np.abs(
                                d_rare - (pred - ridge.predict(Kcross_rare, sol))).max())
                                if rare.size else 0.0),
                            "cold_contribution_abs_max": float(np.abs(d_cold).max()) if cold.size else 0.0,
                            "rare_contribution_abs_mean": float(np.abs(d_rare).mean()) if rare.size else 0.0,
                        }
                        beta_full = np.zeros((K.N_FULL, 5))
                        for g, B in beta.items():
                            if B.size:
                                beta_full[gb[g].cols, :B.shape[1]] = B
                        solutions[f"beta|fold{f}|{arm}|{target}|df{df}"] = beta_full
                        meta["checks"][f"beta|{key}"] = {
                            "beta_abs_max": float(np.abs(beta_full).max()),
                            "cold_beta_abs_max": float(np.abs(beta_full[cold]).max()) if cold.size else 0.0,
                            "rare_beta_abs_max": float(np.abs(beta_full[rare]).max()) if rare.size else 0.0,
                        }
                        del beta, fvals, beta_full
            print(f"  fold {f} arm {arm} done ({time.perf_counter() - t0:.1f}s)", flush=True)
            del br, Kcross, Kcross_cold, Kcross_rare

    # ------------------------------------------------------------- selection
    selection: dict[str, dict] = {}
    selected: dict[tuple[str, str], int] = {}
    for arm in K.ARMS:
        for target in K.TARGETS:
            sel = {}
            for df in grid:
                rr = [r for r in curve if r["arm"] == arm and r["target"] == target
                      and r["df_target"] == df]
                ok = len(rr) == len(fold_ids) and all(r["feasible"] for r in rr)
                sel[str(df)] = {"mean_ratio": float(np.mean([r["ratio"] for r in rr])) if ok else None,
                                "per_fold_ratio": [float(r["ratio"]) for r in rr] if ok else None,
                                "feasible_all_folds": bool(ok)}
            feasible = [df for df in grid if sel[str(df)]["feasible_all_folds"]]
            best = min(feasible, key=lambda d: (sel[str(d)]["mean_ratio"], d))
            selected[(arm, target)] = int(best)
            selection.setdefault(arm, {})[target] = {
                "grid": sel, "selected_df": int(best),
                "selected_mean_ratio": sel[str(best)]["mean_ratio"],
                "common_feasible_df": [int(d) for d in feasible]}
    meta["selection"] = selection
    meta["selected_df"] = {f"{a}|{t}": int(selected[(a, t)]) for a in K.ARMS for t in K.TARGETS}
    K.write_csv(K.ANALYSIS / "cv_curves.csv", curve)
    K.write_json(K.RUNS / "cv_selection.json",
                 {"selection": selection, "df_grid": list(grid),
                  "rule": K.FROZEN["kernel_and_solver"]["df_selection"]})

    # ------------------------------------------------------- OOF reconstruction
    tq2_fold = np.full(4200, np.nan)
    for f in fold_ids:
        tr, va = fold_assets[f]["tr"], fold_assets[f]["va"]
        tq2_fold[va] = K.A.target_q2_fold(tr)[0][va]
    np.savez_compressed(K.RUNS / "targets.npz", cont=K.y(), q2_frozen=K.A.target("Q2"),
                        q2_fold=tq2_fold, fit=fit, check=chk, valid=valid, test=R["test"],
                        train=R["train"], fold=fold)
    for arm in K.ARMS:
        for target in K.TARGETS:
            for df in grid:
                arr = np.full(4200, np.nan)
                for f in fold_ids:
                    key = f"foldval|fold{f}|{arm}|{target}|df{df}"
                    if key in preds:
                        arr[fold_assets[f]["va"]] = preds[key]
                if np.isfinite(arr[fit]).all():
                    preds[f"oof|{arm}|{target}|df{df}"] = arr
            for which in ("cold", "rare"):
                for df in (K.DF_PRIMARY, K.DF_SENS):
                    arr = np.full(4200, np.nan)
                    for f in fold_ids:
                        key = f"foldval_masked_{which}|fold{f}|{arm}|{target}|df{df}"
                        if key in preds:
                            arr[fold_assets[f]["va"]] = preds[key]
                    if np.isfinite(arr[fit]).all():
                        preds[f"oofmasked_{which}|{arm}|{target}|df{df}"] = arr
                    else:
                        raise RuntimeError(f"incomplete masked OOF {which} {arm} {target} {df}")

    # ---------------------------------------------------- full D_fit models
    gb_full = K.build_group_basis(Xall, fit)
    spec_full = K.cs_basis(fit)
    K_cs_full = K.cs_train_kernel(spec_full, fit, Xall)
    sup_fit = K.support(fit)
    h_fit = sup_fit["h_full"]
    meta["basis"]["full"] = {
        "n_basis_total": int(sum(g.n_basis() for g in gb_full.values())),
        "n_not_transferable_groups": [int(g) for g in gb_full if not gb_full[g].transferable],
        "identities": {str(g): gb_full[g].identities() for g in sorted(gb_full)},
        "cs_spec": spec_full.identities(),
        "support": {"h_min": int(h_fit.min()), "n_rare": int((h_fit <= 5).sum()),
                    "n_seen": int((h_fit > 5).sum())},
        "cs_kernel_trace_centred": float(np.trace(K.A.center_kernel(K_cs_full))),
    }
    max_cols = max(g.cols.size for g in gb_full.values())
    np.savez_compressed(
        K.RUNS / "full_basis.npz",
        knots=np.array([np.pad(g.knots, (0, 4 - g.knots.size), constant_values=np.nan)
                        for _, g in sorted(gb_full.items())]),
        scales=np.array([np.pad(g.scales, (0, 5 - g.scales.size), constant_values=np.nan)
                         for _, g in sorted(gb_full.items())]),
        gid=np.array(sorted(gb_full)),
        cols=np.array([np.pad(gb_full[g].cols, (0, max_cols - gb_full[g].cols.size), constant_values=-1)
                       for g in sorted(gb_full)]),
        cs_knots=spec_full.knots, cs_scale=spec_full.scale, cs_keep=spec_full.keep)
    np.savez_compressed(K.RUNS / "full_support.npz", h_full=h_fit, m_full=sup_fit["m_full"],
                        h_coarse=sup_fit["h_coarse"], m_coarse=sup_fit["m_coarse"])
    K.write_json(K.ANALYSIS / "basis_identities.json", meta["basis"])

    eval_rows = np.unique(np.r_[fit, chk, valid])
    for arm in K.ARMS:
        seed = int(arm.split("-")[1]) if arm.startswith("RANDOM") else None
        br = K.r_branch(arm, h_fit, sem,
                        perm=(K.make_perm(h_fit, S.topo_id, seed) if seed is not None else None))
        K_full = K.full_train_kernel(fit, gb_full, br, Xall)
        ridge = K.Ridge.build(K_cs_full + K_full, fit, K_cs_full)
        del K_full
        Kcross = K.cs_cross(spec_full, eval_rows, fit, Xall) + K.full_cross(
            eval_rows, fit, gb_full, br, Xall)
        meta["kernel_spectra"][f"full|{arm}"] = {**ridge.spectrum(), **br.info}
        for target in K.TARGETS:
            df = selected[(arm, target)]
            lam = ridge.lambda_for(df)
            assert lam is not None, (arm, target, df, ridge.rank)
            yt = K.target_full(target)
            sol = ridge.solve(yt, lam)
            pred = ridge.predict(Kcross, sol)
            full = np.full(4200, np.nan)
            full[eval_rows] = pred
            preds[f"full|{arm}|{target}"] = full
            solutions[f"full|{arm}|{target}"] = sol["alpha"]
            beta = K.primal_coefficients(br, gb_full, fit, Xall, sol["alpha"], ridge)
            beta_full = np.zeros((K.N_FULL, 5))
            for g, B in beta.items():
                if B.size:
                    beta_full[gb_full[g].cols, :B.shape[1]] = B
            solutions[f"beta|full|{arm}|{target}|df{df}"] = beta_full
            recon = sol["intercept"] + K.structural_contributions(
                br, gb_full, beta, Xall, eval_rows).sum(axis=1)
            meta["kernel_spectra"][f"full|{arm}"][f"{target}_solve"] = {
                "selected_df": int(df), "lambda": float(lam), "df_actual": float(sol["df_actual"]),
                "rank_used": int(sol["rank_used"]), "intercept": float(sol["intercept"]),
                "alpha_norm": float(np.linalg.norm(sol["alpha"])),
                "alpha_hash": K.hash_array(sol["alpha"]),
                "max_abs_prediction_closure": float(np.abs(recon - pred).max()),
                "fit_rmse": float(np.sqrt(np.mean((full[fit] - yt[fit]) ** 2))),
                "check_rmse": float(np.sqrt(np.mean((full[chk] - yt[chk]) ** 2))),
                "valid_rmse": float(np.sqrt(np.mean((full[valid] - yt[valid]) ** 2))),
            }
            del beta, beta_full
            # pre-registered alternative complexity coordinates (fixed df, no re-selection)
            for extra in (K.DF_PRIMARY, K.DF_SENS):
                if extra == df:
                    continue
                lam2 = ridge.lambda_for(extra)
                if lam2 is None:
                    continue
                sol2 = ridge.solve(yt, lam2)
                pred2 = ridge.predict(Kcross, sol2)
                full2 = np.full(4200, np.nan)
                full2[eval_rows] = pred2
                preds[f"full|{arm}|{target}|df{extra}"] = full2
                meta["kernel_spectra"][f"full|{arm}"][f"{target}_df{extra}"] = {
                    "df": int(extra), "lambda": float(lam2), "df_actual": float(sol2["df_actual"]),
                    "fit_rmse": float(np.sqrt(np.mean((full2[fit] - yt[fit]) ** 2))),
                    "check_rmse": float(np.sqrt(np.mean((full2[chk] - yt[chk]) ** 2))),
                    "valid_rmse": float(np.sqrt(np.mean((full2[valid] - yt[valid]) ** 2))),
                }
                if target == "CONT":
                    beta2 = K.primal_coefficients(br, gb_full, fit, Xall, sol2["alpha"], ridge)
                    beta2_full = np.zeros((K.N_FULL, 5))
                    for g, B in beta2.items():
                        if B.size:
                            beta2_full[gb_full[g].cols, :B.shape[1]] = B
                    solutions[f"beta|full|{arm}|{target}|df{extra}"] = beta2_full
                    solutions[f"full|{arm}|{target}|df{extra}"] = sol2["alpha"]
                    del beta2, beta2_full
                del sol2, pred2, full2
        print(f"  full arm {arm} done ({time.perf_counter() - t0:.1f}s)", flush=True)
        del br, Kcross

    np.savez_compressed(K.RUNS / "solutions.npz", **solutions)
    np.savez_compressed(K.RUNS / "predictions.npz", **preds)
    K.write_json(K.RUNS / "model_meta.json", meta)
    print(f"phaseC wall clock {time.perf_counter() - t0:.1f}s")
    for arm in K.ARMS:
        print(f"  {arm}: " + " ".join(
            f"{t} df={selected[(arm, t)]} ratio={selection[arm][t]['selected_mean_ratio']:.4f}"
            for t in K.TARGETS))


if __name__ == "__main__":
    main()
