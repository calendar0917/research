"""Delivery verification — every check is a recomputation from stored artifacts."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402


def gate(name: str, ok: bool, detail: dict | None = None) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail or {}}


def read_csv(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    t0 = time.perf_counter()
    art = K.ANALYSIS
    required = ["PROTOCOL.md", "configs/frozen.json", "REPORT.md", "NEXT_DIRECTION.md",
                "analysis/verification.json", "analysis/semantic_graph_statistics.json",
                "analysis/semantic_null_verification.json", "analysis/support_transfer_coverage.json",
                "analysis/cv_curves.csv", "analysis/main_metrics.csv",
                "analysis/cold_transfer_metrics.csv", "analysis/rare_support_metrics.csv",
                "analysis/paired_contrasts.json", "analysis/structural_cases.md",
                "analysis/structural_cases.json", "analysis/provenance.json",
                "analysis/basis_identities.json",
                "runs/semantics.npz", "runs/permutations.npz", "runs/support_and_folds.npz",
                "runs/full_basis.npz", "runs/full_support.npz", "runs/predictions.npz",
                "runs/solutions.npz", "runs/model_meta.json", "runs/cv_selection.json",
                "runs/canonical_key_identity.json", "runs/semantic_descriptor_index.json"]
    missing = [p for p in required if not (K.ROUND / p).exists()]
    gates: list[dict] = [gate("deliverables_exist", not missing,
                              {"missing": missing, "n_required": len(required)})]
    figs = sorted(p.name for p in K.FIGURES.glob("*.png"))
    gates.append(gate("figures_max_3", len(figs) <= 3, {"figures": figs}))

    ver = json.loads((art / "verification.json").read_text())
    if "phase0" in ver:  # already merged by an earlier delivery run
        p0 = ver["phase0"]
        if "gates" not in p0:  # legacy merged layout
            p0 = {"n_gates": p0.get("n_gates"),
                  "all_pass": p0.get("all_pass", p0.get("phase0_all_pass")),
                  "wall_clock_seconds": p0.get("wall_clock_seconds"),
                  "gates": ver.get("phase0_gates", [])}
    else:
        p0 = {"n_gates": ver.get("n_gates"), "all_pass": ver.get("phase0_all_pass"),
              "wall_clock_seconds": ver.get("wall_clock_seconds"),
              "gates": ver.get("gates", [])}
    p0_gates = p0["gates"]
    p0_ok = bool(p0["all_pass"])
    gates.append(gate("phase0_all_pass", p0_ok,
                      {"n_gates": len(p0_gates),
                       "failed": [g["gate"] for g in p0_gates if not g["ok"]]}))

    # ---- semantic invariants -------------------------------------------------
    sem = K.semantics()
    S = K.structures()
    P, M, Sreal = sem["P"], sem["M"], sem["S"]
    off = ~np.eye(K.N_FULL, dtype=bool)
    same_parent = S.parent[:, None] == S.parent[None, :]
    within = same_parent & off
    crossp = ~same_parent
    w = np.linalg.eigvalsh((M + M.T) / 2)
    wS = np.linalg.eigvalsh((Sreal + Sreal.T) / 2)
    stats = json.loads((art / "semantic_graph_statistics.json").read_text())
    gates.append(gate("semantic_matrices", bool(
        w.min() >= -1e-9 and wS.min() >= -1e-9
        and np.abs(np.diag(M) - 1).max() < 1e-12 and np.abs(np.diag(P) - 1).max() < 1e-12
        and np.allclose(Sreal, 0.5 * P + 0.5 * M, atol=1e-6)
        and (M[crossp] == 0.0).all()
        and int((M[within] > 1e-12).sum() // 2) == stats["similarity"]["M_within_parent_nonzero_pairs"]),
        {"M_min_eig": float(w.min()), "S_min_eig": float(wS.min()),
         "M_offdiag_pairs": int((M[off] > 1e-12).sum() // 2),
         "M_cross_parent_max": float(M[crossp].max()) if crossp.any() else 0.0,
         "S_is_half_P_half_M": float(np.abs(Sreal - 0.5 * P - 0.5 * M).max()),
         "n_descriptors": int(sem["n_desc"])}))

    # ---- folds and permutations ---------------------------------------------
    R = K.rows()
    fit, fold = R["fit"], R["fold"]
    scaf = np.asarray(K.A.scaffolds(), dtype=str)
    sizes = {int(f): int((fold == f).sum()) for f in np.unique(fold)}
    overlap = 0
    for a in np.unique(fold):
        for b in np.unique(fold):
            if a < b:
                overlap += len(set(scaf[fit[fold == a]]) & set(scaf[fit[fold == b]]))
    perms = np.load(K.RUNS / "permutations.npz")
    sf = np.load(K.RUNS / "support_and_folds.npz")
    perm_ok = True
    moved = {}
    for f in (0, 1, 2):
        h = sf[f"h_full_fold{f}"]
        key = S.topo_id * len(K.BINS) + K.support_bin(h)
        for seed in (0, 1, 2):
            p = perms[f"perm_fold{f}_seed{seed}"]
            perm_ok &= bool(np.array_equal(np.sort(p), np.arange(K.N_FULL)))
            perm_ok &= bool((key[p] == key).all())
            moved[f"fold{f}|seed{seed}"] = float((p != np.arange(K.N_FULL)).mean())
    gates.append(gate("folds_and_permutations", bool(
        sizes == {0: 886, 1: 886, 2: 887} and overlap == 0 and perm_ok
        and min(moved.values()) >= 0.95),
        {"fold_sizes": sizes, "scaffold_overlap": int(overlap),
         "permutation_bijection_and_cell_preserving": bool(perm_ok),
         "moved_fraction": moved}))

    # ---- selection reproduced from the saved curves -------------------------
    meta = json.loads((K.RUNS / "model_meta.json").read_text())
    curve = read_csv(art / "cv_curves.csv")
    sel_ok = True
    sel_detail = {}
    for arm in K.ARMS:
        for target in K.TARGETS:
            means = {}
            for df in K.DF_GRID:
                rr = [r for r in curve if r["arm"] == arm and r["target"] == target
                      and r["df_target"] == str(df)]
                if len(rr) == 3 and all(r["feasible"] == "True" for r in rr):
                    means[df] = float(np.mean([float(r["ratio"]) for r in rr]))
            best = min(means, key=lambda d: (means[d], d))
            got = int(meta["selected_df"][f"{arm}|{target}"])
            sel_ok &= best == got
            sel_detail[f"{arm}|{target}"] = {"recomputed_df": int(best), "saved_df": got,
                                             "mean_ratio": round(means[best], 6)}
    gates.append(gate("cv_selection_reproduced", bool(sel_ok), sel_detail))

    # ---- metrics recomputed from predictions --------------------------------
    T = np.load(K.RUNS / "targets.npz")
    P = np.load(K.RUNS / "predictions.npz")
    y, yq = T["cont"], T["q2_frozen"]
    chk, valid = T["check"], T["valid"]
    main = read_csv(art / "main_metrics.csv")
    got = {(r["model"], r["target"], r["variant"], r["split"]): float(r["rmse"]) for r in main
           if r["rmse"] not in ("", "nan", "None")}
    errs = {}
    for arm in K.ARMS:
        for target in K.TARGETS:
            p = P[f"full|{arm}|{target}"]
            tgt = y if target == "CONT" else yq
            for split, rr in (("check", chk), ("valid", valid), ("fit", T["fit"])):
                rec = float(np.sqrt(np.mean((p[rr] - tgt[rr]) ** 2)))
                errs[f"{arm}|{target}|{split}"] = abs(rec - got[(arm, target, "FULL", split)])
    gates.append(gate("main_metrics_recompute", max(errs.values()) < 1e-9,
                      {"max_abs_error": float(max(errs.values())), "n_rows": len(main)}))

    # ---- no test prediction, OOF coverage -----------------------------------
    test = T["test"] if "test" in T.files else K.rows()["test"]
    test_ok = all(not np.isfinite(P[k][test]).any() for k in P.files if k.startswith("full|"))
    oof = P["oof|INDEPENDENT|CONT|df600"]
    oof_ok = bool(np.isfinite(oof[fit]).all() and np.isnan(oof[test]).all())
    gates.append(gate("predictions_scope", bool(test_ok and oof_ok),
                      {"test_rows_with_prediction": int(sum(np.isfinite(P[k][test]).sum()
                                                            for k in P.files if k.startswith("full|"))),
                       "oof_fit_coverage": int(np.isfinite(oof[fit]).sum()), "n_fit": int(fit.size)}))

    # ---- closure and zero-contribution identities ---------------------------
    checks = meta["checks"]
    clo = [v for k, v in checks.items() if k.startswith("closure")]
    bet = [v for k, v in checks.items() if k.startswith("beta")]
    worst = max(v["max_abs_prediction_closure"] for v in clo)
    worst_cold = max(v["cold_delta_closure"] for v in clo)
    worst_rare = max(v["rare_delta_closure"] for v in clo)
    cold_zero = {}
    for arm in K.ARMS:
        for f in (1, 2):
            v = checks.get(f"closure|fold{f}|{arm}|CONT")
            if v:
                cold_zero[f"{arm}|fold{f}"] = v["cold_contribution_abs_max"]
    gate_ok = (worst < 1e-9 and worst_cold < 1e-9 and worst_rare < 1e-9
               and cold_zero["INDEPENDENT|fold1"] == 0.0 and cold_zero["SUPPORT|fold1"] == 0.0
               and cold_zero["INDEPENDENT|fold2"] == 0.0 and cold_zero["SUPPORT|fold2"] == 0.0
               and all(v["beta_abs_max"] > 0 for v in bet))
    gates.append(gate("contribution_identities", bool(gate_ok),
                      {"max_prediction_closure_error": worst,
                       "max_cold_delta_closure_error": worst_cold,
                       "max_rare_delta_closure_error": worst_rare,
                       "cold_contribution_of_independent_and_support": cold_zero,
                       "n_beta_blocks_checked": len(bet)}))

    # ---- R matrices and branch weights -------------------------------------
    h0 = sf["h_full_fold0"]
    rcheck = {}
    ok = True
    for arm in K.ARMS:
        seed = int(arm.split("-")[1]) if arm.startswith("RANDOM") else None
        br = K.r_branch(arm, h0, sem, perm=(perms[f"perm_fold0_seed{seed}"] if seed is not None else None))
        d = K.d_of(h0)
        if arm == "SUPPORT":
            for g, cols in S.topo_groups.items():
                dg = np.diag(br.blocks[g])
                ok &= bool(np.abs(dg - d[cols]).max() < 1e-12)
                ok &= bool(dg[d[cols] == 0.0].max(initial=0.0) == 0.0)
            dg_all = np.concatenate([np.diag(br.blocks[g]) for g in sorted(br.blocks)])
        else:
            dg_all = np.concatenate([np.diag(br.blocks[g]) for g in sorted(br.blocks)])
            ok &= bool(np.abs(dg_all - 1.0).max() < 1e-10)
        rcheck[arm] = {"diag_min": float(dg_all.min()), "diag_max": float(dg_all.max()),
                       "negative_eigen_mass": br.negative_mass}
    gates.append(gate("sharing_prior_identities", bool(ok), rcheck))

    # ---- contrasts and CSVs -------------------------------------------------
    con = json.loads((art / "paired_contrasts.json").read_text())
    need = ["SUPPORT - INDEPENDENT", "PARENT - SUPPORT", "REAL - SUPPORT", "REAL - PARENT",
            "REAL - mean(RANDOM)", "REAL - RANDOM-0", "REAL - RANDOM-1", "REAL - RANDOM-2",
            "REAL - HIST_ADD4", "REAL - HIST_TDSS_ADD"]
    have = list(con["PRIMARY_selected_df_check_CONT"]["contrasts"].keys())
    gates.append(gate("required_contrasts", all(n in have for n in need),
                      {"missing": [n for n in need if n not in have], "n_contrasts": len(have),
                       "ablation_blocks": [k for k in con if k.startswith(("ablation", "SUPPLEMENTARY"))]}))

    cold_rows = read_csv(art / "cold_transfer_metrics.csv")
    rare_rows = read_csv(art / "rare_support_metrics.csv")
    gates.append(gate("transfer_tables", len(cold_rows) > 0 and len(rare_rows) > 0
                      and {"gain_mean", "delta_abs_mean"} <= set(cold_rows[0])
                      and {"gain_mean", "delta_abs_mean"} <= set(rare_rows[0]),
                      {"cold_rows": len(cold_rows), "rare_rows": len(rare_rows),
                       "cold_columns": len(cold_rows[0]), "rare_columns": len(rare_rows[0])}))

    # ---- solutions / dual coefficients --------------------------------------
    sol = np.load(K.RUNS / "solutions.npz")
    need_sol = [f"fold{f}|{a}|{t}|df{df}" for f in (0, 1, 2) for a in K.ARMS
                for t in K.TARGETS for df in K.DF_GRID]
    need_beta = [f"beta|full|{a}|CONT|df600" for a in K.ARMS]
    miss_sol = [k for k in need_sol if k not in sol.files]
    miss_beta = [k for k in need_beta if k not in sol.files]
    gates.append(gate("saved_dual_and_primal_coefficients", not miss_sol and not miss_beta,
                      {"n_arrays": len(sol.files), "missing_alpha": len(miss_sol),
                       "missing_beta": miss_beta[:5],
                       "beta_shape": list(sol["beta|full|REAL|CONT|df600"].shape)}))

    # ---- report files -------------------------------------------------------
    rep = (K.ROUND / "REPORT.md").read_text()
    nxt = (K.ROUND / "NEXT_DIRECTION.md").read_text()
    gates.append(gate("report_and_next_direction",
                      len(rep) > 4000 and len(nxt) > 800
                      and "SEMANTIC" in rep and "NEXT_DIRECTION" not in rep[:10],
                      {"report_chars": len(rep), "next_direction_chars": len(nxt)}))

    payload = {"round_id": K.ROUND_ID, "phase": "delivery", "seed": K.SEED,
               "n_gates": len(gates), "gates": gates,
               "delivery_all_pass": all(g["ok"] for g in gates),
               "all_pass": p0_ok and all(g["ok"] for g in gates),
               "n_phase0_gates": len(p0_gates),
               "wall_clock_seconds": time.perf_counter() - t0,
               "environment": K.environment(),
               "phase0": p0, "phase0_gates": p0_gates}
    K.write_json(art / "verification.json", payload)
    print(f"delivery gates {sum(g['ok'] for g in gates)}/{len(gates)}; "
          f"phase0 {p0_ok}; all_pass {payload['all_pass']}")
    for g in gates:
        if not g["ok"]:
            print("FAILED", g["gate"], json.dumps(g["detail"], default=str)[:1500])


if __name__ == "__main__":
    main()
