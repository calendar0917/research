"""Phases E-F — coverage, OOF transfer performance, COLD/RARE ablations, contrasts.

All molecule groups are frozen before the errors are inspected (see PROTOCOL §6 and
``configs/frozen.json``).  The primary OOF coordinate is df = 600 (pre-fixed), df = 300 is
the fixed sensitivity; the CV-selected df is descriptive because the same folds selected it.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402

HIST = {
    "HIST_ADD4": (K.ASKC / "runs/ridge/phaseC_predictions.npz", "ADD-4__FULL__CONT"),
    "HIST_TDSS_ADD": (K.TDSS / "runs/A-CONT/A-CONT_predictions.npz", "pred_all_best"),
}


def hist_predictions() -> dict[str, np.ndarray]:
    out = {}
    z = np.load(HIST["HIST_ADD4"][0])
    out["HIST_ADD4"] = np.asarray(z[HIST["HIST_ADD4"][1]], dtype=np.float64)
    z = np.load(HIST["HIST_TDSS_ADD"][0])
    p = np.full(4200, np.nan)
    p[np.asarray(z["rows_all"], dtype=np.int64)] = np.asarray(z[HIST["HIST_TDSS_ADD"][1]], dtype=np.float64)
    out["HIST_TDSS_ADD"] = p
    return out


def full_rows(T: dict, Xc, S: np.ndarray, h: np.ndarray, rows_sel: np.ndarray) -> dict:
    """Frozen full-D_fit support exposure of every molecule in ``rows_sel``."""
    present = np.asarray(Xc[rows_sel][:, K.N_COARSE:] > 0, dtype=bool)
    xnorm = K.X()[np.ix_(rows_sel, K.BASE + np.arange(K.N_FULL))]
    rare = h <= 5
    seen_mass = np.where(present, xnorm, 0.0).sum(axis=1)
    rare_mass = np.where(present & rare[None, :], xnorm, 0.0).sum(axis=1)
    donor_rare = rare & (np.asarray((S[:, h > 5] > 1e-12).any(axis=1)))
    donor_mass = np.where(present & donor_rare[None, :], xnorm, 0.0).sum(axis=1)
    n_present = present.sum(axis=1)
    n_rare = (present & rare[None, :]).sum(axis=1)
    h_present = np.where(present, h[None, :], np.nan)
    with np.errstate(invalid="ignore"):
        med_h = np.nanmedian(h_present, axis=1)
    med_h = np.where(np.isfinite(med_h), med_h, 0.0)
    tiny = 1e-12
    rare_mass_frac = np.where(seen_mass > tiny, rare_mass / np.maximum(seen_mass, tiny), 0.0)
    donor_mass_frac = np.where(seen_mass > tiny, donor_mass / np.maximum(seen_mass, tiny), 0.0)
    return {"rare_mass_frac": rare_mass_frac, "rare_type_frac": n_rare / np.maximum(n_present, 1),
            "median_h": med_h, "donor_rare_mass_frac": donor_mass_frac,
            "n_present": n_present, "n_rare_types": n_rare,
            "rare_mass": rare_mass, "seen_mass": seen_mass}


def fields_of(rows: list[dict]) -> list[str]:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    return keys


def rare_bin(v: np.ndarray) -> np.ndarray:
    out = np.zeros(v.size, dtype=np.int64)
    out[(v > 1e-12) & (v <= 0.25)] = 1
    out[(v > 0.25) & (v <= 0.5)] = 2
    out[v > 0.5] = 3
    return out


BIN_LABELS = ["rare_mass=0", "(0,0.25]", "(0.25,0.5]", ">0.5"]


def rmse(p, r, y):
    return float(np.sqrt(np.mean((p[r] - y[r]) ** 2)))


def main() -> None:
    t0 = time.perf_counter()
    T = np.load(K.RUNS / "targets.npz")
    P = np.load(K.RUNS / "predictions.npz")
    S = np.load(K.RUNS / "support_and_folds.npz")
    FS = np.load(K.RUNS / "full_support.npz")
    meta = json.loads((K.RUNS / "model_meta.json").read_text())
    sem = K.semantics()
    structs = K.structures()
    Xc = K.A.X_counts()
    Xn = K.X()
    y = T["cont"]
    yq_frozen = T["q2_frozen"]
    yq_fold = T["q2_fold"]
    fit, fold, chk, valid = T["fit"], T["fold"], T["check"], T["valid"]
    h_fit = FS["h_full"]
    Sreal = sem["S"]
    selected = {f"{a}|{t}": int(v) for k, v in meta["selected_df"].items() for a, t in [k.split("|")]}
    fold_ids = [0, 1, 2]

    # ---------------------------------------------------------------- E1 coverage
    coverage = {"round_id": K.ROUND_ID, "seed": K.SEED,
                "definitions": {"COLD": "h_s=0 on fold-train", "RARE": "1<=h_s<=5",
                                "SEEN": "h_s>5", "donor": "S_REAL>0 and h_t>0",
                                "strong_donor": "S_REAL>0 and h_t>5"},
                "per_fold": {}, "full_fit": {}}
    for f in fold_ids:
        tr = fit[fold != f]
        va = fit[fold == f]
        h = S[f"h_full_fold{f}"]
        present = np.asarray(Xc[va][:, K.N_COARSE:] > 0, dtype=bool)
        types_present = present.any(axis=0)
        xnorm = Xn[np.ix_(va, K.BASE + np.arange(K.N_FULL))]
        mass_all = xnorm.sum(axis=1)
        rec = {
            "n_val_molecules": int(va.size),
            "n_val_scaffolds": int(np.unique(K.A.scaffolds()[va]).size),
            "h_histogram": {str(k): int(v) for k, v in
                            sorted(Counter(np.clip(h, 0, 6).tolist()).items())},
            "types": {},
            "molecule_exposure": {},
        }
        for label, sel in (("COLD", h == 0), ("RARE", (h >= 1) & (h <= 5)), ("SEEN", h > 5)):
            sel = sel & types_present
            idx = np.nonzero(sel)[0]
            carry = present[:, idx].any(axis=1) if idx.size else np.zeros(va.size, dtype=bool)
            mass = xnorm[:, idx].sum(axis=1) if idx.size else np.zeros(va.size)
            out = {"n_types": int(idx.size),
                   "n_molecules": int(carry.sum()),
                   "n_scaffolds": int(np.unique(K.A.scaffolds()[va][carry]).size) if carry.any() else 0,
                   "occurrence_mass_per_molecule": {
                       "mean": float(mass[carry].mean()) if carry.any() else 0.0,
                       "median": float(np.median(mass[carry])) if carry.any() else 0.0,
                       "max": float(mass[carry].max()) if carry.any() else 0.0},
                   "mass_fraction_per_molecule": {
                       "mean": float((mass[carry] / np.maximum(mass_all[carry], 1e-12)).mean()) if carry.any() else 0.0,
                       "median": float(np.median(mass[carry] / np.maximum(mass_all[carry], 1e-12))) if carry.any() else 0.0}}
            if label == "COLD" and idx.size:
                donors = (Sreal[np.ix_(idx, np.nonzero(h > 0)[0])] > 1e-12).sum(axis=1)
                strong = (Sreal[np.ix_(idx, np.nonzero(h > 5)[0])] > 1e-12).sum(axis=1)
                out["donors"] = {"n_with_any_seen_donor": int((donors > 0).sum()),
                                 "n_with_strong_donor": int((strong > 0).sum()),
                                 "n_without_donor": int((donors == 0).sum()),
                                 "donor_counts": donors.tolist(), "strong_donor_counts": strong.tolist()}
                out["cold_type_details"] = [
                    {"full_index": int(s), "topology_group": structs.topo_names[int(structs.topo_id[s])],
                     "coarse_parent": int(structs.parent[s]), "h": int(h[s]),
                     "n_seen_donors": int(donors[k]), "n_strong_donors": int(strong[k]),
                     "n_val_molecules_carrying": int(present[:, s].sum()),
                     "carried": bool(present[:, s].any())}
                    for k, s in enumerate(idx)]
            rec["types"][label] = out
            rec["molecule_exposure"][label] = {
                "rare_mass_frac_mean": float(np.mean(mass[carry] / np.maximum(mass_all[carry], 1e-12))) if carry.any() else 0.0}
        coverage["per_fold"][f"fold{f}"] = rec
        print(f"  coverage fold {f}: COLD {rec['types']['COLD']['n_types']} types/"
              f"{rec['types']['COLD']['n_molecules']} molecules, "
              f"RARE {rec['types']['RARE']['n_types']}/{rec['types']['RARE']['n_molecules']}", flush=True)

    cov_check = full_rows(T, Xc, Sreal, h_fit, chk)
    cov_valid = full_rows(T, Xc, Sreal, h_fit, valid)
    coverage["full_fit"] = {
        "n_full_types": int(K.N_FULL),
        "h_histogram": {str(k): int(v) for k, v in sorted(Counter(np.clip(h_fit, 0, 6).tolist()).items())},
        "n_rare_types": int((h_fit <= 5).sum()), "n_seen_types": int((h_fit > 5).sum()),
        "D_check": {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                        "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75))}
                    for k, v in cov_check.items()},
        "Valid": {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                      "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75))}
                  for k, v in cov_valid.items()},
        "D_check_rare_bin_counts": {BIN_LABELS[k]: int(v) for k, v in
                                    zip(range(4), np.bincount(rare_bin(cov_check["rare_mass_frac"]), minlength=4))},
        "Valid_rare_bin_counts": {BIN_LABELS[k]: int(v) for k, v in
                                  zip(range(4), np.bincount(rare_bin(cov_valid["rare_mass_frac"]), minlength=4))},
        "D_check_molecules_with_rare": int((cov_check["rare_type_frac"] > 0).sum()),
        "D_check_molecules_with_rare_donor": int((cov_check["donor_rare_mass_frac"] > 0).sum()),
        "Valid_molecules_with_rare": int((cov_valid["rare_type_frac"] > 0).sum()),
        "Valid_molecules_with_rare_donor": int((cov_valid["donor_rare_mass_frac"] > 0).sum()),
        "note": ("D_fit requires >=3 scaffolds per FULL type, so the final model has no true "
                 "COLD type; RARE (h<=5) is the low-support axis on D_check/Valid"),
    }
    K.write_json(K.ANALYSIS / "support_transfer_coverage.json", coverage)

    # ------------------------------------------------------- E2 OOF groups
    fold_groups: dict[int, dict[str, np.ndarray]] = {}
    for f in fold_ids:
        va = fit[fold == f]
        h = S[f"h_full_fold{f}"]
        present = np.asarray(Xc[va][:, K.N_COARSE:] > 0, dtype=bool)
        xnorm = Xn[np.ix_(va, K.BASE + np.arange(K.N_FULL))]
        cold = (h == 0) & present.any(axis=0)
        rare = ((h >= 1) & (h <= 5)) & present.any(axis=0)
        donors_strong = np.zeros(K.N_FULL, dtype=bool)
        if cold.any():
            donors_strong = (Sreal[:, np.nonzero(h > 5)[0]] > 1e-12).any(axis=1)
        cold_donor = cold & donors_strong
        mass_all = xnorm.sum(axis=1)
        rare_mass_frac = xnorm[:, rare].sum(axis=1) / np.maximum(mass_all, 1e-12) if rare.any() else np.zeros(va.size)
        fold_groups[f] = {
            "ALL": np.ones(va.size, dtype=bool),
            "COLD": present[:, cold].any(axis=1) if cold.any() else np.zeros(va.size, dtype=bool),
            "COLD_DONOR": present[:, cold_donor].any(axis=1) if cold_donor.any() else np.zeros(va.size, dtype=bool),
            "RARE_NO_COLD": ((~present[:, cold].any(axis=1)) if cold.any() else np.ones(va.size, dtype=bool))
                            & (present[:, rare].any(axis=1) if rare.any() else np.zeros(va.size, dtype=bool)),
            "NEITHER": ((~present[:, cold].any(axis=1)) if cold.any() else np.ones(va.size, dtype=bool))
                       & (~(present[:, rare].any(axis=1)) if rare.any() else np.ones(va.size, dtype=bool)),
            "rare_mass_frac": rare_mass_frac,
            "rare_bin": rare_bin(rare_mass_frac),
        }
    rows_oof: list[dict] = []
    for df in (K.DF_PRIMARY, K.DF_SENS):
        for group in ("ALL", "COLD", "COLD_DONOR", "RARE_NO_COLD", "NEITHER"):
            rows_g = np.concatenate([fit[fold == f][fold_groups[f][group]] for f in fold_ids])
            if rows_g.size == 0:
                continue
            for arm in K.ARMS:
                p = P[f"oof|{arm}|CONT|df{df}"]
                e = p[rows_g] - y[rows_g]
                rows_oof.append({"metric_family": "oof_group", "df": df, "group": group,
                                 "target": "CONT", "arm": arm, "n_molecules": int(rows_g.size),
                                 "n_scaffolds": int(np.unique(K.A.scaffolds()[rows_g]).size),
                                 "rmse": float(np.sqrt(np.mean(e ** 2))),
                                 "mae": float(np.mean(np.abs(e))),
                                 "bias": float(np.mean(e)),
                                 "mse": float(np.mean(e ** 2))})
        for b in range(4):
            rows_g = np.concatenate([fit[fold == f][fold_groups[f]["rare_bin"] == b] for f in fold_ids])
            if rows_g.size == 0:
                continue
            for arm in K.ARMS:
                p = P[f"oof|{arm}|CONT|df{df}"]
                e = p[rows_g] - y[rows_g]
                rows_oof.append({"metric_family": "oof_rare_bin", "df": df, "group": BIN_LABELS[b],
                                 "target": "CONT", "arm": arm, "n_molecules": int(rows_g.size),
                                 "n_scaffolds": int(np.unique(K.A.scaffolds()[rows_g]).size),
                                 "rmse": float(np.sqrt(np.mean(e ** 2))),
                                 "mae": float(np.mean(np.abs(e))),
                                 "bias": float(np.mean(e)),
                                 "mse": float(np.mean(e ** 2))})
    # OOF selected-df description
    for arm in K.ARMS:
        for target, tgt in (("CONT", y), ("Q2", yq_fold)):
            df = selected[f"{arm}|{target}"]
            p = P[f"oof|{arm}|{target}|df{df}"]
            e = p[fit] - tgt[fit]
            rows_oof.append({"metric_family": "oof_selected", "df": df, "group": "ALL",
                             "target": target, "arm": arm, "n_molecules": int(fit.size),
                             "n_scaffolds": int(np.unique(K.A.scaffolds()[fit]).size),
                             "rmse": float(np.sqrt(np.mean(e ** 2))),
                             "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
                             "mse": float(np.mean(e ** 2))})

    # --------------------------------------------------- E3/E4 ablation gains
    def ablation_stats(rows_m: np.ndarray, n_types: int, df: int, fold, which: str,
                       arm: str) -> dict:
        pf = P[f"oof|{arm}|CONT|df{df}"][rows_m]
        pm = P[f"oofmasked_{which}|{arm}|CONT|df{df}"][rows_m]
        delta = pf - pm
        gain = (y[rows_m] - pm) ** 2 - (y[rows_m] - pf) ** 2
        return {"metric_family": f"{which}_ablation", "df": df, "fold": fold, "arm": arm,
                "n_molecules": int(rows_m.size),
                "n_scaffolds": int(np.unique(K.A.scaffolds()[rows_m]).size),
                "n_types_masked": int(n_types),
                "delta_abs_mean": float(np.abs(delta).mean()),
                "delta_abs_max": float(np.abs(delta).max()),
                "delta_mean": float(delta.mean()),
                "gain_mean": float(gain.mean()),
                "gain_median": float(np.median(gain)),
                "gain_q25": float(np.quantile(gain, 0.25)),
                "gain_q75": float(np.quantile(gain, 0.75)),
                "gain_positive_fraction": float((gain > 0).mean()),
                "gain_positive_mass": float(gain[gain > 0].sum()),
                "gain_negative_mass": float(gain[gain < 0].sum()),
                "mse_full": float(np.mean((y[rows_m] - pf) ** 2)),
                "mse_masked": float(np.mean((y[rows_m] - pm) ** 2))}

    def ablation_table(which: str) -> list[dict]:
        out = []
        for df in (K.DF_PRIMARY, K.DF_SENS):
            pooled: dict[str, list] = {}
            for f in fold_ids:
                va = fit[fold == f]
                h = S[f"h_full_fold{f}"]
                sel = np.nonzero((h == 0) if which == "cold" else ((h >= 1) & (h <= 5)))[0]
                present = np.asarray(Xc[va][:, K.N_COARSE:] > 0, dtype=bool)
                sel = sel[present[:, sel].any(axis=0)] if sel.size else sel
                if sel.size == 0:
                    continue
                carry = present[:, sel].any(axis=1)
                rows_m = va[carry]
                if rows_m.size == 0:
                    continue
                for arm in K.ARMS:
                    out.append(ablation_stats(rows_m, sel.size, df, f, which, arm))
                    pooled.setdefault(arm, []).append((rows_m, int(sel.size)))
            for arm, chunks in pooled.items():
                rows_m = np.concatenate([c[0] for c in chunks])
                n_types = sum(c[1] for c in chunks)
                out.append(ablation_stats(rows_m, n_types, df, "all", which, arm))
        return out

    cold_rows = ablation_table("cold")
    rare_rows = ablation_table("rare")
    # model-level cold gain table (all folds pooled, primary df)
    K.write_csv(K.ANALYSIS / "cold_transfer_metrics.csv", cold_rows + rows_oof, fields_of(cold_rows + rows_oof))
    K.write_csv(K.ANALYSIS / "rare_support_metrics.csv", rare_rows, fields_of(rare_rows))

    # ------------------------------------- E5 full-model low-support exposure
    def group_metrics(cov: dict, rows_sel: np.ndarray) -> list[dict]:
        out = []
        b = rare_bin(cov["rare_mass_frac"])
        for target, tgt in (("CONT", y), ("Q2", yq_frozen)):
            for gname, gmask in ([(BIN_LABELS[k], b == k) for k in range(4)]
                                 + [("has_rare_donor", cov["donor_rare_mass_frac"] > 0),
                                    ("no_rare_donor", cov["donor_rare_mass_frac"] <= 0)]):
                rr = rows_sel[gmask]
                if rr.size == 0:
                    continue
                for arm in K.ARMS:
                    p = P[f"full|{arm}|{target}"]
                    e = p[rr] - tgt[rr]
                    out.append({"metric_family": "full_low_support", "split": "check" if rows_sel[0] in chk else "valid",
                                "target": target, "group": gname, "arm": arm,
                                "n_molecules": int(rr.size),
                                "n_scaffolds": int(np.unique(K.A.scaffolds()[rr]).size),
                                "rmse": float(np.sqrt(np.mean(e ** 2))),
                                "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e)),
                                "mse": float(np.mean(e ** 2))})
        return out

    rows_e5 = group_metrics(cov_check, chk) + group_metrics(cov_valid, valid)

    # ---------------------------------------------------------------- F1 metrics
    main_rows: list[dict] = []
    hist = hist_predictions()

    def metrics_row(arm: str, target: str, variant: str, split: str, p: np.ndarray,
                    df: int | None = None, lam: float | None = None) -> dict:
        tgt = y if target == "CONT" else yq_frozen
        rr = {"fit": fit, "check": chk, "valid": valid}[split]
        m = K.cont_metrics(tgt[rr], p[rr]) if target == "CONT" else K.q2_metrics(tgt[rr], p[rr])
        d = K.A.pair_direction_metrics(rr, {arm: p})
        return {"model": arm, "target": target, "variant": variant, "split": split,
                "n": int(rr.size), **{k: m.get(k) for k in
                                      ("mse", "rmse", "mae", "skill", "bias", "pred_std", "label_std",
                                       "spearman", "pairwise_concordance", "auc_q50_roc_auc",
                                       "auc_q50_average_precision")},
                "same_q4_direction": d[arm]["same_q4_direction"] if target == "CONT" else None,
                "df": df, "lambda": lam,
                "note": ("D_check is a repeated-use diagnostic, not an independent blind test; "
                         "D_fit RMSE is in-sample for this model")}

    for arm in K.ARMS:
        for target in K.TARGETS:
            df = selected[f"{arm}|{target}"]
            p = P[f"full|{arm}|{target}"]
            for split in ("fit", "check", "valid"):
                main_rows.append(metrics_row(arm, target, "FULL", split, p, df))
            for extra in (K.DF_PRIMARY, K.DF_SENS):
                pp = P.get(f"full|{arm}|{target}|df{extra}")
                if pp is None:
                    continue
                for split in ("fit", "check", "valid"):
                    main_rows.append(metrics_row(arm, target, f"FULL_sensitivity_df{extra}", split, pp, extra))
    for name, p in hist.items():
        for split in ("check", "valid"):
            main_rows.append(metrics_row(name, "CONT", "HISTORICAL", split, p))
    K.write_csv(K.ANALYSIS / "main_metrics.csv", main_rows, fields_of(main_rows))

    # ------------------------------------------------------------ contrasts
    def bootstrap_block(split: str, target: str, preds: dict[str, np.ndarray]) -> dict:
        rr = {"fit": fit, "check": chk, "valid": valid}[split]
        tgt = y if target == "CONT" else yq_frozen
        const = float(np.mean(tgt[fit]))
        boot = K.A.bootstrap_draws(split if split != "fit" else "fit")
        # A.bootstrap_draws uses rows()[split]; 'fit' exists
        W, inv = boot["W"], boot["inv"]
        per: dict[str, dict] = {}
        draws_mse: dict[str, np.ndarray] = {}
        for name, p in preds.items():
            mse_d, base_d, skill_d = K.A.boot_weighted_mse(tgt[rr], np.asarray(p)[rr], W, inv, const)
            e = np.asarray(p)[rr] - tgt[rr]
            per[name] = {"rmse": float(np.sqrt(np.mean(e ** 2))),
                         "mse": float(np.mean(e ** 2)),
                         "skill": K.A.skill(float(np.mean(e ** 2)), const, tgt[rr]),
                         "rmse_draws": np.sqrt(mse_d), "skill_draws": skill_d,
                         "mse_draws": mse_d}
            draws_mse[name] = mse_d
        out = {"split": split, "target": target, "n": int(rr.size),
               "n_scaffolds": int(np.unique(K.A.scaffolds()[rr]).size),
               "const_target_mean_D_fit": const,
               "point": {k: {kk: v[kk] for kk in ("rmse", "mse", "skill")} for k, v in per.items()},
               "contrasts": {}}
        rnd = [a for a in K.ARMS if a.startswith("RANDOM")]
        mean_rnd_draws = np.mean([per[a]["rmse_draws"] for a in rnd], axis=0)
        mean_rnd_mse = np.mean([per[a]["mse_draws"] for a in rnd], axis=0)
        mean_rnd_skill = np.mean([per[a]["skill_draws"] for a in rnd], axis=0)
        per["mean(RANDOM)"] = {"rmse": float(np.mean([per[a]["rmse"] for a in rnd])),
                               "mse": float(np.mean([per[a]["mse"] for a in rnd])),
                               "skill": float(np.mean([per[a]["skill"] for a in rnd])),
                               "rmse_draws": mean_rnd_draws, "mse_draws": mean_rnd_mse,
                               "skill_draws": mean_rnd_skill}
        out["point"]["mean(RANDOM)"] = {kk: per["mean(RANDOM)"][kk] for kk in ("rmse", "mse", "skill")}
        pairs = [("SUPPORT", "INDEPENDENT"), ("PARENT", "SUPPORT"), ("REAL", "SUPPORT"),
                 ("REAL", "PARENT"), ("REAL", "mean(RANDOM)"), ("REAL", "RANDOM-0"),
                 ("REAL", "RANDOM-1"), ("REAL", "RANDOM-2"), ("REAL", "HIST_ADD4"),
                 ("REAL", "HIST_TDSS_ADD"), ("PARENT", "mean(RANDOM)"),
                 ("SUPPORT", "mean(RANDOM)"), ("INDEPENDENT", "HIST_ADD4")]
        for a, b in pairs:
            if a not in per or b not in per:
                continue
            rmse_diff = per[a]["rmse"] - per[b]["rmse"]
            mse_diff = per[a]["mse"] - per[b]["mse"]
            skill_diff = per[a]["skill"] - per[b]["skill"]
            d_rmse = per[a]["rmse_draws"] - per[b]["rmse_draws"]
            d_skill = per[a]["skill_draws"] - per[b]["skill_draws"]
            out["contrasts"][f"{a} - {b}"] = {
                "rmse_diff": float(rmse_diff),
                "rmse_diff_ci95": K.A.ci(d_rmse),
                "mse_diff": float(mse_diff),
                "skill_diff": float(skill_diff),
                "skill_diff_ci95": K.A.ci(d_skill),
                "interpretation": "positive = first arm worse",
            }
        return out

    def pred_snapshot(which: str, target: str) -> dict[str, np.ndarray]:
        d = {}
        for arm in K.ARMS:
            if which == "selected":
                key = f"full|{arm}|{target}"
            else:
                key = f"full|{arm}|{target}|df{which}"
                if key not in P and str(selected[f"{arm}|{target}"]) == which:
                    key = f"full|{arm}|{target}"
            if key in P:
                d[arm] = P[key]
        d.update(hist if target == "CONT" else {})
        return d

    contrasts = {
        "round_id": K.ROUND_ID, "seed": K.SEED,
        "bootstrap": {"draws": 1000, "seed": 0, "cluster": "scaffold",
                      "shared_draw_across_arms": True,
                      "note": ("one shared scaffold-cluster draw for all arms; the interval is "
                               "evaluation-sample uncertainty, not independent training variance")},
        "selected_df": selected,
        "PRIMARY_selected_df_check_CONT": bootstrap_block("check", "CONT", pred_snapshot("selected", "CONT")),
        "SENSITIVITY_df600_check_CONT": bootstrap_block("check", "CONT", pred_snapshot("600", "CONT")),
        "SENSITIVITY_df300_check_CONT": bootstrap_block("check", "CONT", pred_snapshot("300", "CONT")),
        "selected_df_valid_CONT": bootstrap_block("valid", "CONT", pred_snapshot("selected", "CONT")),
        "selected_df_check_Q2": bootstrap_block("check", "Q2", pred_snapshot("selected", "Q2")),
        "OOF_fit_CONT_df600": bootstrap_block("fit", "CONT", {a: P[f"oof|{a}|CONT|df600"] for a in K.ARMS}),
        "OOF_fit_CONT_df300": bootstrap_block("fit", "CONT", {a: P[f"oof|{a}|CONT|df300"] for a in K.ARMS}),
    }

    # ------------------------------------------------------ ablation contrasts
    def gain_set(which: str, df: int) -> dict[str, dict]:
        rows_by_arm: dict[str, list] = {a: [] for a in K.ARMS}
        mols: dict[str, list] = {}
        for f in fold_ids:
            va = fit[fold == f]
            h = S[f"h_full_fold{f}"]
            sel = np.nonzero((h == 0) if which == "cold" else ((h >= 1) & (h <= 5)))[0]
            present = np.asarray(Xc[va][:, K.N_COARSE:] > 0, dtype=bool)
            sel = sel[present[:, sel].any(axis=0)] if sel.size else sel
            if sel.size == 0:
                continue
            carry = present[:, sel].any(axis=1)
            rows_m = va[carry]
            mols[f"fold{f}"] = rows_m
            for arm in K.ARMS:
                pf = P[f"oof|{arm}|CONT|df{df}"][rows_m]
                pm = P[f"oofmasked_{which}|{arm}|CONT|df{df}"][rows_m]
                rows_by_arm[arm].append((y[rows_m] - pm) ** 2 - (y[rows_m] - pf) ** 2)
        return {a: np.concatenate(v) for a, v in rows_by_arm.items() if v}, mols

    def gain_block(which: str) -> dict:
        out = {"ablation": which, "df": K.DF_PRIMARY, "by_arm": {}, "contrasts": {}, "per_fold": {}}
        g, mols = gain_set(which, K.DF_PRIMARY)
        if not g:
            return out
        rnd = [a for a in K.ARMS if a.startswith("RANDOM")]
        for a, v in g.items():
            out["by_arm"][a] = {"n_molecules": int(v.size), "gain_mean": float(v.mean()),
                                "gain_median": float(np.median(v)),
                                "positive_fraction": float((v > 0).mean()),
                                "positive_mass": float(v[v > 0].sum()),
                                "negative_mass": float(v[v < 0].sum())}
        out["by_arm"]["mean(RANDOM)"] = {
            "n_molecules": int(g[rnd[0]].size),
            "gain_mean": float(np.mean([g[a].mean() for a in rnd])),
            "positive_fraction": float(np.mean([(g[a] > 0).mean() for a in rnd]))}
        # paired cluster bootstrap of gain differences on the ablation molecule set
        rows_all = np.concatenate([mols[k] for k in sorted(mols)])
        # gain vectors aligned to rows_all
        gv: dict[str, np.ndarray] = {}
        for a in g:
            chunks = []
            for f in sorted(mols):
                rm = mols[f]
                pf = P[f"oof|{a}|CONT|df600"][rm]
                pm = P[f"oofmasked_{which}|{a}|CONT|df600"][rm]
                chunks.append((y[rm] - pm) ** 2 - (y[rm] - pf) ** 2)
            gv[a] = np.concatenate(chunks)
        W, inv = K.A.C.bootstrap_weights(rows_all, n_boot=1000, seed=0)
        Wr = W[:, inv]
        den = Wr.sum(1)

        def boot_mean(v: np.ndarray) -> np.ndarray:
            return (Wr * v[None, :]).sum(1) / den

        bm = {a: boot_mean(v) for a, v in gv.items()}
        mean_rnd_boot = np.mean([bm[a] for a in rnd], axis=0)
        bm["mean(RANDOM)"] = mean_rnd_boot
        for a, b in (("REAL", "mean(RANDOM)"), ("REAL", "SUPPORT"), ("REAL", "INDEPENDENT"),
                     ("REAL", "PARENT"), ("PARENT", "mean(RANDOM)"), ("SUPPORT", "INDEPENDENT")):
            if a not in gv or b not in bm:
                continue
            point = float(gv[a].mean() - (gv[b].mean() if b in gv else np.mean([gv[x].mean() for x in rnd])))
            out["contrasts"][f"{a} - {b}"] = {
                "gain_mean_diff": point,
                "gain_mean_diff_ci95": K.A.ci(bm[a] - bm[b]),
                "interpretation": "positive = the first arm's low-support contribution is more useful",
            }
        for f in sorted(mols):
            rm = mols[f]
            out["per_fold"][f] = {"n_molecules": int(rm.size), "by_arm": {}}
            for a in gv:
                pf = P[f"oof|{a}|CONT|df600"][rm]
                pm = P[f"oofmasked_{which}|{a}|CONT|df600"][rm]
                v = (y[rm] - pm) ** 2 - (y[rm] - pf) ** 2
                out["per_fold"][f]["by_arm"][a] = float(v.mean()) if a in gv else None
        out["note"] = ("feature ablation of the model's own low-support coefficients; the real "
                       "COARSE columns stay, so this is value beyond existing coarse information")
        return out

    contrasts["ablation_cold_df600"] = gain_block("cold")
    contrasts["SUPPLEMENTARY_ablation_rare_df600"] = gain_block("rare")
    K.write_json(K.ANALYSIS / "paired_contrasts.json", contrasts)

    # ------------------------------------------- semantic-null kernel differences
    null = json.loads((K.ANALYSIS / "semantic_null_verification.json").read_text())
    f = 0
    tr = fit[fold != f]
    h = S[f"h_full_fold{f}"]
    gb = K.build_group_basis(Xn, tr)
    sub = tr[:: max(1, tr.size // 400)][:400]
    K_real = K.full_train_kernel(sub, gb, K.r_branch("REAL", h, sem), Xn)
    off = ~np.eye(sub.size, dtype=bool)
    for seed in (0, 1, 2):
        br = K.r_branch(f"RANDOM-{seed}", h, sem,
                        perm=np.load(K.RUNS / "permutations.npz")[f"perm_fold0_seed{seed}"])
        Kr = K.full_train_kernel(sub, gb, br, Xn)
        d = Kr - K_real
        null["per_fold"]["fold0"]["seeds"][str(seed)]["kernel_difference"] = {
            "rows": int(sub.size), "arm": f"RANDOM-{seed}",
            "relative_frobenius": float(np.linalg.norm(d) / np.linalg.norm(K_real)),
            "offdiag_pearson": float(np.corrcoef(K_real[off], Kr[off])[0, 1]),
            "mean_abs_difference": float(np.abs(d).mean()),
        }
        del Kr, d
    K.write_json(K.ANALYSIS / "semantic_null_verification.json", null)

    # --------------------------------------------------------------- write
    K.write_csv(K.ANALYSIS / "rare_support_metrics.csv", rare_rows + rows_e5, fields_of(rare_rows + rows_e5))
    K.write_json(K.RUNS / "transfer_diagnostics.json",
                 {"cold_rows": cold_rows, "oof_rows": rows_oof, "rare_rows": rare_rows,
                  "e5_rows": rows_e5})
    print(f"phaseD wall clock {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
