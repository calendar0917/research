"""Build the 12-question knowledge ledger from the frozen analysis artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import skr_common as K

A = K.ANALYSIS
ROUTES = {
    "A": "REPRESENTATION_GLOBAL_EFFECT — representation changes global performance materially",
    "B": "READOUT_LIMITATION_SIGNAL — joint readout improves local structural change beyond additive",
    "C": "NORMALISATION_INTERPRETATION_ONLY — normalisation changes calibration/interpretation, not the main local mechanism",
    "D": "DATA_OR_SUPPORT_LIMITATION — support, confounding or pool construction limits the contrast",
    "E": "REPRESENTATION_OR_DATA_LIMIT_UNRESOLVED — the 2x2 does not isolate one bottleneck",
    "F": "STABILITY_NOT_BOTTLENECK — cross-fold function instability is not the limiting factor",
    "G": "KNOWLEDGE_ONLY_PARTLY_READABLE — functions are readable, but single-structure rules are not identified",
}


def load():
    main = pd.read_csv(A / "main_metrics.csv")
    pair = pd.read_csv(A / "pair_metrics.csv")
    contrasts = json.loads((A / "representation_contrasts.json").read_text())
    diag = json.loads((A / "normalisation_diagnostics.json").read_text())
    stab = json.loads((A / "function_stability_summary.json").read_text())
    trans = json.loads((A / "transformations.json").read_text())
    know = json.loads((A / "knowledge_candidates.json").read_text())
    change = json.loads((A / "real_structural_change.json").read_text())
    mmp = {ds: json.loads((A / f"mmp_{ds}.json").read_text()) for ds in ("hiv", "lipo")}
    verify = json.loads((A / "verification.json").read_text())
    return main, pair, contrasts, diag, stab, trans, know, change, mmp, verify


def metric(main, ds, scope, split, model, col):
    r = main[(main.dataset == ds) & (main.scope == scope) & (main.split == split) & (main.model == model)]
    return float(r[col].iloc[0]) if len(r) else None


def pairrow(pair, ds, scope, pool, model):
    r = pair[(pair.dataset == ds) & (pair.scope == scope) & (pair.pool == pool) & (pair.model == model)]
    return r.iloc[0] if len(r) else None


def cint(contrasts, ds, family, key, arm):
    return contrasts[ds][family][key][arm]


def pct(x):
    return round(100.0 * x, 2)


def main() -> None:
    main_t, pair, contrasts, diag, stab, trans, know, change, mmp, verify = load()
    qs = []

    hiv_norm = metric(main_t, "hiv", "main", "valid", "ADD-NORM", "roc_auc")
    hiv_raw = metric(main_t, "hiv", "main", "valid", "ADD-RAW", "roc_auc")
    hiv_norm_t = metric(main_t, "hiv", "main", "test", "ADD-NORM", "roc_auc")
    hiv_raw_t = metric(main_t, "hiv", "main", "test", "ADD-RAW", "roc_auc")
    lip_norm = metric(main_t, "lipo", "main", "valid", "ADD-NORM", "rmse")
    lip_raw = metric(main_t, "lipo", "main", "valid", "ADD-RAW", "rmse")
    lip_norm_t = metric(main_t, "lipo", "main", "test", "ADD-NORM", "rmse")
    lip_raw_t = metric(main_t, "lipo", "main", "test", "ADD-RAW", "rmse")
    qs.append({
        "id": "Q1",
        "question": "Did NORM beat RAW on global performance?",
        "route": "A",
        "answer": ("Yes in the Test intervals on both datasets (and marginally on HIV Valid), but the margin is dataset-specific. "
                   "HIV AUC fell from 0.819 to 0.797 Valid (delta -0.022, CI -0.045 to +0.0003) and "
                   "from 0.799 to 0.765 Test (delta -0.035, CI -0.057 to -0.014). Lipo RMSE rose "
                   "(worse) from 0.847 to 0.852 Valid (delta +0.005, CI -0.032 to +0.037) and from "
                   "0.761 to 0.789 Test (delta +0.028, CI +0.003 to +0.053). NORM is the retained "
                   "representation; RAW is not a free improvement."),
        "evidence": {"hiv_valid_auc": {"NORM": hiv_norm, "RAW": hiv_raw},
                     "hiv_test_auc": {"NORM": hiv_norm_t, "RAW": hiv_raw_t},
                     "lipo_valid_rmse": {"NORM": lip_norm, "RAW": lip_raw},
                     "lipo_test_rmse": {"NORM": lip_norm_t, "RAW": lip_raw_t},
                     "contrasts": {k: cint(contrasts, "hiv", "global", "main/valid", k)
                                   for k in ("ADD-RAW - ADD-NORM",)}},
        "confidence": "high for the direction on each dataset; medium for the size of the effect",
        "falsifier": "a rerun where RAW has a higher HIV AUC or lower Lipo RMSE with a CI excluding zero",
        "files": ["analysis/main_metrics.csv", "analysis/representation_contrasts.json"],
    })

    hiv_add = pairrow(pair, "hiv", "check", "check", "ADD-NORM")
    hiv_raw_p = pairrow(pair, "hiv", "check", "check", "ADD-RAW")
    lip_add = pairrow(pair, "lipo", "check", "check", "ADD-NORM")
    lip_raw_p = pairrow(pair, "lipo", "check", "check", "ADD-RAW")
    qs.append({
        "id": "Q2",
        "question": "Did RAW improve held-out local pair direction?",
        "route": "C",
        "answer": ("No. On the genuinely held-out D_check pool (D_fit-only models), HIV direction "
                   "was 0.524 for RAW vs 0.577 for NORM (delta -0.054, CI -0.114 to +0.008); Lipo "
                   "was 0.856 vs 0.873 (delta -0.017, CI -0.051 to +0.006). The normalisation term "
                   "changes global calibration more than it changes local direction."),
        "evidence": {"hiv": {"n": int(hiv_add.n_evaluable), "NORM": float(hiv_add.dir_micro),
                             "RAW": float(hiv_raw_p.dir_micro),
                             "contrast": cint(contrasts, "hiv", "pair", "check/check", "ADD-RAW - ADD-NORM")},
                     "lipo": {"n": int(lip_add.n_evaluable), "NORM": float(lip_add.dir_micro),
                              "RAW": float(lip_raw_p.dir_micro),
                              "contrast": cint(contrasts, "lipo", "pair", "check/check", "ADD-RAW - ADD-NORM")}},
        "confidence": "high (both point estimates negative; HIV CI excludes a 3pp gain)",
        "falsifier": "a held-out pool where RAW beats NORM by >=3pp with a CI excluding zero",
        "files": ["analysis/pair_metrics.csv", "analysis/representation_contrasts.json"],
    })

    hiv_mlp = pairrow(pair, "hiv", "check", "check", "MLP-NORM")
    lip_mlp = pairrow(pair, "lipo", "check", "check", "MLP-NORM")
    hiv_add_main = pairrow(pair, "hiv", "main", "check", "ADD-NORM")
    hiv_mlp_main = pairrow(pair, "hiv", "main", "check", "MLP-NORM")
    lip_add_main = pairrow(pair, "lipo", "main", "check", "ADD-NORM")
    lip_mlp_main = pairrow(pair, "lipo", "main", "check", "MLP-NORM")
    qs.append({
        "id": "Q3",
        "question": "Did the MLP readout beat the additive readout on local structural change?",
        "route": "B",
        "answer": ("Only in-sample. On D_check with MAIN models (D_check is in their training set), "
                   "MLP-NORM beat ADD-NORM by +6.7pp on HIV (0.671 vs 0.604, CI -0.007 to +0.142) and "
                   "+8.1pp on Lipo (1.000 vs 0.919, CI +0.047 to +0.120). With genuinely held-out CHECK "
                   "models the advantage vanishes: HIV 0.544 vs 0.577 (-3.4pp, CI -0.113 to +0.049); "
                   "Lipo 0.890 vs 0.873 (+1.7pp, CI -0.020 to +0.064). The readout signal is fit capacity, "
                   "not a demonstrated held-out mechanism."),
        "evidence": {"hiv": {"heldout": {"ADD": float(hiv_add.dir_micro), "MLP": float(hiv_mlp.dir_micro),
                                         "contrast": cint(contrasts, "hiv", "pair", "check/check", "MLP-NORM - ADD-NORM")},
                             "in_sample": {"ADD": float(hiv_add_main.dir_micro), "MLP": float(hiv_mlp_main.dir_micro),
                                           "contrast": cint(contrasts, "hiv", "pair", "main/check", "MLP-NORM - ADD-NORM")}},
                     "lipo": {"heldout": {"ADD": float(lip_add.dir_micro), "MLP": float(lip_mlp.dir_micro),
                                          "contrast": cint(contrasts, "lipo", "pair", "check/check", "MLP-NORM - ADD-NORM")},
                              "in_sample": {"ADD": float(lip_add_main.dir_micro), "MLP": float(lip_mlp_main.dir_micro),
                                            "contrast": cint(contrasts, "lipo", "pair", "main/check", "MLP-NORM - ADD-NORM")}}},
        "confidence": "high that the held-out difference is small; medium on the in-sample interpretation",
        "falsifier": "a held-out pool with >=5pp MLP advantage and a CI excluding zero on both datasets",
        "files": ["analysis/pair_metrics.csv", "analysis/representation_contrasts.json"],
    })

    hd = diag["hiv"]["runs"]["check/check"]["arms"]["ADD-NORM"]
    ld = diag["lipo"]["runs"]["check/check"]["arms"]["ADD-NORM"]
    qs.append({
        "id": "Q4",
        "question": "How much of the previous structure ranking was normalisation, and does removing it change the answer?",
        "route": "C",
        "answer": ("Normalisation is a real but secondary term. Per HIV D_check pair the mean absolute "
                   "count change is 1.37 and the mean absolute norm-only change is 0.226; on average 62 of 149 "
                   "pairs have norm-only changes. The frozen arithmetic removal changes HIV held-out direction "
                   "from 0.577 to 0.537, while on in-sample MAIN pairs it changes 0.604 to 0.638. Lipo "
                   "held-out changes 0.873 to 0.861; in-sample it is unchanged. It does not rescue or "
                   "destroy the local signal, so normalisation is not the main explanation."),
        "evidence": {"hiv": {"d_count_abs_mean": hd["d_count_abs_mean"], "d_norm_abs_mean": hd["d_norm_abs_mean"],
                             "n_norm_only_mean": hd["n_norm_only_mean"],
                             "direction_original": hd["direction_accuracy_original"],
                             "direction_without_norm": hd["direction_accuracy_without_norm"],
                             "corrected": hd["intervention_corrected"], "broken": hd["intervention_broken"]},
                     "lipo": {"d_count_abs_mean": ld["d_count_abs_mean"], "d_norm_abs_mean": ld["d_norm_abs_mean"],
                              "n_norm_only_mean": ld["n_norm_only_mean"],
                              "direction_original": ld["direction_accuracy_original"],
                              "direction_without_norm": ld["direction_accuracy_without_norm"],
                              "corrected": ld["intervention_corrected"], "broken": ld["intervention_broken"]}},
        "confidence": "high (exact decomposition, closure <=1e-6)",
        "falsifier": "a pair set where removing the norm term flips >20% of directions",
        "files": ["analysis/normalisation_diagnostics.json", "analysis/real_structural_change.json"],
    })

    qs.append({
        "id": "Q5",
        "question": "Is additive computation a clear bottleneck?",
        "route": "E",
        "answer": ("No single bottleneck is identified. Additive decomposition is exact and its held-out "
                   "direction is above chance on Lipo (0.873) but near chance on HIV (0.577). The MLP "
                   "advantage is large in-sample and absent/negative held-out on HIV; on Lipo it shrinks "
                   "to +1.7pp. A joint readout helps fit the seen pairs, but the 2x2 cannot attribute the "
                   "held-out failure to additivity rather than support, label noise or distribution shift."),
        "evidence": {"hiv_heldout": {"ADD": float(hiv_add.dir_micro), "MLP": float(hiv_mlp.dir_micro)},
                     "lipo_heldout": {"ADD": float(lip_add.dir_micro), "MLP": float(lip_mlp.dir_micro)},
                     "hiv_in_sample": {"ADD": float(hiv_add_main.dir_micro), "MLP": float(hiv_mlp_main.dir_micro)},
                     "lipo_in_sample": {"ADD": float(lip_add_main.dir_micro), "MLP": float(lip_mlp_main.dir_micro)}},
        "confidence": "medium (held-out CIs are wide; HIV direction is near chance)",
        "falsifier": "a held-out pool with a stable >=5pp MLP advantage and an additive model at chance",
        "files": ["analysis/pair_metrics.csv", "analysis/representation_contrasts.json"],
    })

    hs = stab["hiv"]["primary_medians"]
    ls = stab["lipo"]["primary_medians"]
    qs.append({
        "id": "Q6",
        "question": "Is RAW more stable across folds than NORM?",
        "route": "F",
        "answer": ("No. HIV cross-fold value std is 0.277 for NORM vs 0.321 for RAW (ratio 1.136); "
                   "NORM wins for 1,472 structures vs 1,092 for RAW. Lipo is 0.326 vs 0.340 (ratio "
                   "1.047); NORM wins 304 vs 271. RAW does not fix function instability, so stability "
                   "is not the reason to keep it."),
        "evidence": {"hiv": {"NORM_xfold_std": hs["NORM_xfold_std_norm"], "RAW_xfold_std": hs["RAW_xfold_std_norm"],
                             "ratio": hs["raw_vs_norm_std_ratio"],
                             "wins": stab["hiv"]["win_counts_primary"]},
                     "lipo": {"NORM_xfold_std": ls["NORM_xfold_std_norm"], "RAW_xfold_std": ls["RAW_xfold_std_norm"],
                              "ratio": ls["raw_vs_norm_std_ratio"],
                              "wins": stab["lipo"]["win_counts_primary"]}},
        "confidence": "high (three folds, same seed, matched rows)",
        "falsifier": "a fourth fold where RAW has a lower cross-fold std for most primary structures",
        "files": ["analysis/function_stability.csv", "analysis/function_stability_summary.json"],
    })

    ka = know["hiv"]["historical_alignment"]
    p1900 = ka["2811"]["profiles"]["1900"]
    p3718 = ka["2230"]["profiles"]["3718"]
    qs.append({
        "id": "Q7",
        "question": "Are single-structure functions readable in physical-count coordinates?",
        "route": "G",
        "answer": ("Readable, but not identified. Historical HIV col 2811 is exactly the same molecule "
                   "set as CHECK col 1900 (150 D_check molecules); its contribution is -0.238 at count 1 "
                   "and -0.831 at count 2+, and every supporting molecule has y=0. Historical col "
                   "2230 maps to CHECK col 3718 (25 D_check molecules); contribution -0.948 at count 2+, "
                   "again all y=0. Lipo col 95 falls from -0.36 at count 1 to -0.72 at count 2+ "
                   "while mean logD falls 2.14 -> 1.28 -> 0.87. The functions are monotone and readable, "
                   "but the top columns co-occur at r=0.72-0.82, so a single-column rule is not identified."),
        "evidence": {"hiv_2811_to_1900": {"support": p1900["support_eval_rows"], "groups": p1900["groups"]},
                     "hiv_2230_to_3718": {"support": p3718["support_eval_rows"], "groups": p3718["groups"]},
                     "hiv_alignment_method": ka["2811"]["method"],
                     "lipo_col95": know["lipo"]["new_candidates"][0]["profile_check_norm"]["groups"]},
        "confidence": "high for the profiles; low for causal single-column attribution",
        "falsifier": "a molecule set where the same structure changes sign after controlling for co-occurring columns",
        "files": ["analysis/knowledge_candidates.json", "analysis/knowledge_cases.md",
                  "analysis/function_stability.csv"],
    })

    htr = [r for r in trans["hiv"]["evaluation"] if r.get("pool") == "check"]
    ltr = [r for r in trans["lipo"]["evaluation"] if r.get("pool") == "check"]
    qs.append({
        "id": "Q8",
        "question": "Do repeated transformations confirm the local rules on held-out molecules?",
        "route": "D",
        "answer": ("No transformation reaches the frozen 10-direction held-out support. HIV Cl>>OC has "
                   "130 D_check pairs but only 7 discordant directions (ADD-NORM 0.571, MLP-NORM 0.714, "
                   "XGB-ALL 1.000, SIZE-ONLY 0.429); C>>Cl has 93 pairs and 5 directions (ADD 0.800, "
                   "MLP-RAW 1.000, SIZE-ONLY 0.000). Lipo transformations have at most 4 directions. All "
                   "are TRANSFORMATION_SUPPORT_INSUFFICIENT under the pre-registered rule; the point "
                   "estimates are illustrative, not confirmatory."),
        "evidence": {"hiv": [{"transformation": r["transformation"], "eval_n_pairs": r.get("eval_n_pairs"),
                               "eval_n_direction": r.get("eval_n_direction"),
                               "ADD-NORM": r.get("ADD-NORM_dir"), "MLP-NORM": r.get("MLP-NORM_dir"),
                               "XGB-ALL": r.get("XGB-ALL_dir"), "SIZE-ONLY": r.get("SIZE-ONLY_dir"),
                               "status": r.get("status")} for r in htr],
                     "lipo": [{"transformation": r["transformation"], "eval_n_pairs": r.get("eval_n_pairs"),
                               "eval_n_direction": r.get("eval_n_direction"),
                               "ADD-NORM": r.get("ADD-NORM_dir"), "MLP-NORM": r.get("MLP-NORM_dir"),
                               "status": r.get("status")} for r in ltr]},
        "confidence": "high that support is insufficient; low for any transformation-specific effect",
        "falsifier": "a transformation with >=10 discordant held-out directions and a CI excluding 0.5",
        "files": ["analysis/transformations.json"],
    })

    qs.append({
        "id": "Q9",
        "question": "Is there at least one real, readable, held-out-supported structural prediction rule?",
        "route": "G",
        "answer": ("One weak Lipo association; no positive HIV activity rule. Lipo columns 95 and 208 show "
                   "a monotone negative association with logD on D_check (mean y 2.14/2.19 at count 0, "
                   "1.28/1.35 at count 1, 0.87/0.92 at count 2+; corr -0.22/-0.27) and stable negative "
                   "contributions, but they co-occur at r=0.72 and are common size-correlated motifs, so "
                   "this is a background association, not a causal rule. On HIV the strongest stable "
                   "structures (1900/3718) occur only in inactive molecules, so their readable function is "
                   "a negative/background marker, not a positive prediction rule."),
        "evidence": {"lipo_col95": know["lipo"]["new_candidates"][0]["profile_check_norm"]["groups"],
                     "lipo_col208": know["lipo"]["new_candidates"][1]["profile_check_norm"]["groups"],
                     "lipo_cooccurrence": know["lipo"]["new_candidates"][0]["profile_check_norm"]["cooccurrence"][:3],
                     "hiv_1900": p1900["groups"], "hiv_3718": p3718["groups"]},
        "confidence": "medium for the Lipo negative association; high that no positive HIV rule was validated",
        "falsifier": "a molecule-disjoint held-out set where the Lipo association reverses after matching on size and co-occurrence",
        "files": ["analysis/knowledge_candidates.json"],
    })

    qs.append({
        "id": "Q10",
        "question": "Which prior conclusions no longer hold after the corrections?",
        "route": "C",
        "answer": ("Three. (i) Normalisation is not the main reason the structure ranking looked informative: "
                   "removing it changes held-out direction by only 1-7pp. (ii) The two historical HIV columns "
                   "are real, strong and stable, but they are inactivity/background markers (all supporting "
                   "D_check molecules have y=0), not positive 'supported actions'. (iii) The previous "
                   "family-failure ranking is not stable: corrected error rates are slightly higher and the "
                   "mean absolute rank change is about 94 positions, so it is not a priority list. The broad "
                   "claim that additive functions are stable survives; RAW does not improve it."),
        "evidence": {"hiv_intervention": {"original": hd["direction_accuracy_original"],
                                          "without_norm": hd["direction_accuracy_without_norm"],
                                          "corrected": hd["intervention_corrected"], "broken": hd["intervention_broken"]},
                     "family_rank": change["hiv"]["previous_comparison"],
                     "historical_2811": p1900["groups"], "historical_2230": p3718["groups"]},
        "confidence": "high for (i) and (ii); medium for the exact rank-change interpretation",
        "falsifier": "a label-blind replication where historical 2811/2230 support contains active molecules at the same rate as matched controls",
        "files": ["analysis/normalisation_diagnostics.json", "analysis/real_structural_change.json",
                  "analysis/knowledge_candidates.json"],
    })

    qs.append({
        "id": "Q11",
        "question": "Does size alone explain global and pair performance?",
        "route": "D",
        "answer": ("No globally, but it is a strong confound locally. SIZE-ONLY HIV AUC is 0.688 Valid / "
                   "0.708 Test; Lipo RMSE 1.171 / 1.074, far worse than the structure arms. On same-size "
                   "D_check pairs direction is 0.50 by construction; on different-size HIV pairs SIZE-ONLY "
                   "reaches 0.74, and ADD-RAW reaches 0.76. Size is not the global explanation, but cross-size "
                   "pair comparisons are partly a size test and must be reported separately."),
        "evidence": {"hiv_size_only_auc": {"valid": metric(main_t, "hiv", "main", "valid", "SIZE-ONLY", "roc_auc"),
                                           "test": metric(main_t, "hiv", "main", "test", "SIZE-ONLY", "roc_auc")},
                     "lipo_size_only_rmse": {"valid": metric(main_t, "lipo", "main", "valid", "SIZE-ONLY", "rmse"),
                                             "test": metric(main_t, "lipo", "main", "test", "SIZE-ONLY", "rmse")},
                     "size_groups": "analysis/size_group_metrics.csv"},
        "confidence": "high",
        "falsifier": "a size-stratified analysis where size-only matches the structure arms",
        "files": ["analysis/main_metrics.csv", "analysis/size_group_metrics.csv"],
    })

    qs.append({
        "id": "Q12",
        "question": "What is the single next priority?",
        "route": "E",
        "answer": ("Stop looking for a representation/readout winner on this endpoint. The 2x2 is "
                   "under-powered for held-out local change (149 HIV and 173 Lipo discordant directions, "
                   "wide CIs). The next round should first build a larger molecule-disjoint local-change "
                   "evaluation with a pre-registered power target, separating same-size from cross-size "
                   "pairs; only then retest the additive-vs-joint readout. B is the fallback only as an "
                   "in-sample readout-capacity probe. C/F/G are interpretation constraints, not next experiments."),
        "evidence": {"heldout_n": {"hiv": int(hiv_add.n_evaluable), "lipo": int(lip_add.n_evaluable)},
                     "hiv_ci_width": cint(contrasts, "hiv", "pair", "check/check", "MLP-NORM - ADD-NORM"),
                     "lipo_ci_width": cint(contrasts, "lipo", "pair", "check/check", "MLP-NORM - ADD-NORM")},
        "confidence": "high on the support limitation; medium on the exact next design",
        "falsifier": "a cheap external pool with >=500 molecule-disjoint local changes that resolves the HIV readout contrast",
        "files": ["analysis/pair_metrics.csv", "analysis/representation_contrasts.json"],
    })

    out = {
        "round_id": K.ROUND_ID,
        "overall_route": "E",
        "overall_route_name": ROUTES["E"],
        "secondary_routes": ["B", "C", "F", "G"],
        "route_definitions": ROUTES,
        "route_rationale": ("The 2x2 separates global representation effects (NORM > RAW) from an in-sample "
                            "readout-capacity signal (MLP > ADD on D_check when D_check is in-sample), but the "
                            "held-out local-change contrast is too imprecise and inconsistent to assign the "
                            "failure to additivity, representation or data alone. Normalisation is an "
                            "interpretation/calibration term, stability is not improved by RAW, and the "
                            "strongest single-structure functions are readable but not identified."),
        "questions": qs,
        "source_verification": verify,
    }
    (A / "knowledge_ledger.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[ledger] {len(qs)} questions; overall={out['overall_route']}", flush=True)


if __name__ == "__main__":
    main()
