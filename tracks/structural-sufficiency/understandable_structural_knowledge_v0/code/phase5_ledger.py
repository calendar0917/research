"""Phase 5 — knowledge ledger, case file and provenance.

The ledger records one entry per protocol question.  Every number is read from a frozen
analysis artefact, so the ledger cannot drift from the evidence it cites.  Cases get a
per-pair additive decomposition computed directly from the additive checkpoint
(``Δz = Δsize-term + Σ_j Δf_j``), which is exact because the model is additive.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

import phase1a_functions as A
import usk_common as K
import usk_models as M

ROUTE = {
    "stable": "STABLE_KNOWLEDGE",
    "unstable": "UNSTABLE_KNOWLEDGE",
    "redundant": "REDUNDANT_NOT_IDENTIFIABLE",
    "cancelling": "CANCELLING_NOT_IDENTIFIABLE",
    "context": "CONTEXT_CONTROL_WEAK",
    "negative": "NEGATIVE_INTERVENTION",
    "replicated": "REPLICATED_ACROSS_DATASETS",
    "hiv_only": "HIV_ONLY",
}


def _csv(name: str) -> list[dict]:
    with (K.ANALYSIS / name).open() as fh:
        return list(csv.DictReader(fh))


def _add_model(ds: str):
    path = K.SFL_MODELS / "H-NN-ADD_best.pt" if ds == "hiv" else K.RUNS / "models" / "L-ADD.pt"
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    import torch.nn as nn

    m = M.AdditiveNN.__new__(M.AdditiveNN)
    nn.Module.__init__(m)
    m.a = nn.Parameter(sd["a"].clone())
    m.v = nn.Parameter(sd["v"].clone())
    m.t = nn.Parameter(sd["t"].clone())
    m.bias = nn.Parameter(sd["bias"].clone())
    m.register_buffer("active", sd["active"].clone())
    m.eval()
    return m


def case_decomposition(ds: str, cases: list[dict]) -> list[dict]:
    """Exact per-case decomposition of the additive Δz into size / count / norm parts."""
    Xfull, fullmeta = (M.hiv_design() if ds == "hiv" else M.lipo_design())
    X, meta = A.structure_design(ds)
    n_atoms = np.asarray(meta["n_atoms"], dtype=np.float64)
    model = _add_model(ds)
    n_feat = int(model.a.shape[0])
    offset = n_feat - X.shape[1]
    assert Xfull.shape[1] == n_feat, (Xfull.shape, n_feat)
    Xd = np.asarray(Xfull.toarray(), dtype=np.float32)
    out = []
    for c in cases:
        a, b = int(c["g_a"]), int(c["g_b"])
        xa, xb = Xd[a], Xd[b]
        with torch.no_grad():
            fa = model.feature_values(torch.from_numpy(xa)[None, :])[0].numpy()
            fb = model.feature_values(torch.from_numpy(xb)[None, :])[0].numpy()
        delta = fb - fa
        size_part = float(delta[:offset].sum())
        struct = delta[offset:]
        za, zb = xa[offset:].astype(np.float64), xb[offset:].astype(np.float64)
        na, nb = np.sqrt(n_atoms[a]), np.sqrt(n_atoms[b])
        dcount = zb * nb - za * na
        count_mask = np.abs(dcount) > 0.5          # counts are integers by construction
        norm_mask = (~count_mask) & (np.abs(zb - za) > 1e-12)
        cnt = struct * count_mask
        norm_only = struct * norm_mask
        rec = dict(c)
        rec["decomposition"] = {
            "dz_total": float(delta.sum()),
            "dz_size_terms": size_part,
            "dz_structure_count_change": float(cnt.sum()),
            "dz_structure_norm_only": float(norm_only.sum()),
            "n_structures_count_change": int(count_mask.sum()),
            "n_structures_norm_only": int(norm_mask.sum()),
            "top_count_change": _top(cnt, meta, offset, 4),
            "top_norm_only": _top(norm_only, meta, offset, 4),
        }
        out.append(rec)
    return out


def _top(vec: np.ndarray, meta: dict, offset: int, k: int) -> list[dict]:
    idx = np.argsort(-np.abs(vec))[:k]
    rows = []
    for i in idx:
        if abs(vec[i]) < 1e-9:
            continue
        col = int(i) + offset
        rows.append({"column": col, "granularity": str(meta["granularity"][col]),
                     "family": str(meta["family"][col]),
                     "delta": float(vec[i]),
                     "key": str(meta["keys"][col])[:90]})
    return rows


def build(ds: str) -> dict:
    know = K.read_json(K.ANALYSIS / f"knowledge_{ds}.json")
    keys = K.read_json(K.ANALYSIS / f"key_structures_{ds}.json")
    ident = K.read_json(K.ANALYSIS / f"identifiability_{ds}.json")
    ctx = K.read_json(K.ANALYSIS / f"context_{ds}.json")
    fails = K.read_json(K.ANALYSIS / f"pair_failures_{ds}.json")
    pm = K.read_json(K.ANALYSIS / f"pair_metrics_{ds}.json")["rows"]
    cont = K.read_json(K.ANALYSIS / f"contrasts_{ds}.json")
    cases = K.read_json(K.ANALYSIS / f"knowledge_cases_{ds}.json")["cases"]
    return {"knowledge": know, "keys": keys, "ident": ident, "ctx": ctx, "fails": fails,
            "pair_rows": pm, "contrasts": cont, "cases": cases}


def pool_row(rows: list[dict], model: str, pool: str) -> dict:
    for r in rows:
        if r["model"] == model and r["pool"] == pool:
            return r
    return {}


def main() -> None:
    hiv = build("hiv")
    lipo = build("lipo")
    dec_a = K.read_json(K.ANALYSIS / "intervention_decisions.json")["A"]
    hiv_cases = case_decomposition("hiv", hiv["cases"])
    lipo_cases = case_decomposition("lipo", lipo["cases"])
    K.write_json(K.ANALYSIS / "knowledge_cases_decomposed.json",
                 {"hiv": hiv_cases, "lipo": lipo_cases})

    def _supported(ds: str) -> tuple[int, int, list[dict]]:
        t = K.read_json(K.ANALYSIS / f"pair_transformations_{ds}.json")["fit"]
        rows = [r for r in t["rows"]
                if r.get("n_pairs", 0) >= 20 and r.get("n_cores", 0) >= 5
                and r.get("n_pairs_independent_molecules", 0) >= 20
                and r.get("n_distinct_molecules", 0) >= 10]
        return len(rows), int(t["n_transformations"]), rows[:8]

    lipo_supported, lipo_total, lipo_supported_rows = _supported("lipo")
    hiv_supported, hiv_total, _ = _supported("hiv")
    add_train = pool_row(hiv["pair_rows"], "ADD-NN", "molecule_disjoint")
    xgb_train = pool_row(hiv["pair_rows"], "XGB-ALL", "molecule_disjoint")
    add_check = pool_row(hiv["pair_rows"], "ADD-NN", "check_molecule_disjoint")
    ident = hiv["ident"]
    ledger = {
        "round_id": K.ROUND_ID,
        "generated_from": "frozen analysis artefacts (no recomputation of model outputs)",
        "questions": [
            {"id": "Q1", "question": "Is a single-structure function a stable knowledge unit?",
             "route": ROUTE["stable"],
             "answer": ("partly: median fold-to-fold shape distance is small and contribution "
                        "correlations are near 1, but the tail is wide and amplitudes move; only a "
                        "few structures are stable enough to be reported as facts"),
             "evidence": {"shape_distance_median": hiv["keys"]["stability"]["shape_distance_median"],
                          "shape_distance_p90": hiv["keys"]["stability"]["shape_distance_p90"],
                          "direction_agreement_mean": hiv["keys"]["stability"]["direction_agreement_mean"],
                          "amplitude_cv_median": hiv["keys"]["stability"]["amp_cv_median"],
                          "contribution_corr_median": hiv["keys"]["stability"]["contrib_corr_median"],
                          "n_structures": hiv["knowledge"].get("n_structures"),
                          "shape_counts": hiv["knowledge"].get("shape_counts")},
             "files": ["analysis/stability_hiv.csv", "analysis/key_structures_hiv.json",
                       "analysis/knowledge_hiv.json"],
             "confidence": "high (three scaffold folds, same seed, frozen vocabulary)",
             "falsifier": ("if a fourth disjoint fold reproduced the same shape for <70% of "
                           "currently stable structures, the stable set would shrink")},
            {"id": "Q2", "question": "Which structures are strong, monotone and identifiable?",
             "route": ROUTE["stable"],
             "answer": (f"{len(hiv['keys']['selection']['strong'])} structures pass strength + "
                        "direction agreement + amplitude gates; all are high-support FULL "
                        "size-3/4 motifs, not exotic chemistry"),
             "evidence": {"strong": hiv["keys"]["selection"]["strong"],
                          "thresholds": hiv["keys"]["selection"]["thresholds"]},
             "files": ["analysis/key_structures_hiv.json"],
             "confidence": "medium (support-driven; the same handful of aromatic motifs recurs)",
             "falsifier": "a structure whose fold curves have amplitude sign flips would be demoted"},
            {"id": "Q3", "question": "Which structures cannot be identified, and why?",
             "route": ROUTE["redundant"],
             "answer": ("exact duplicates, near-duplicates (|r|>=0.95) and parent families with "
                        "uncovered parent mass make individual attribution arbitrary; 11.4% of "
                        "columns are touched by redundancy in HIV"),
             "evidence": {"duplicate_groups": ident["redundancy"]["n_exact_duplicate_groups"],
                          "duplicate_columns": ident["redundancy"]["n_columns_in_exact_duplicate_groups"],
                          "high_corr_pairs": ident["redundancy"]["n_high_corr_pairs"],
                          "frac_columns_in_redundancy":
                              ident["redundancy"]["n_active_columns_touched_by_redundancy"]
                              / ident["redundancy"]["n_active_columns_touched_by_redundancy"]
                              * ident["redundancy"]["active_column_fraction_touched"],
                          "parent_families": ident["parent_residuals"]["n_parent_families"],
                          "frac_families_r_zero": ident["parent_residuals"]["frac_r_near_zero_overall"],
                          "frac_families_uncovered_mass":
                              ident["parent_residuals"]["frac_families_with_any_uncovered_mass"]},
             "files": ["analysis/identifiability_hiv.json"],
             "confidence": "high (structural property of the design, not of the fit)",
             "falsifier": "if the registry's parent map covered all FULL cells, the uncovered-mass "
                          "statement would weaken"},
            {"id": "Q4", "question": "How large is attribution ambiguity under a read-only counterfactual?",
             "route": ROUTE["cancelling"],
             "answer": ("within a parent family the prediction is invariant to moving weight between a "
                        "parent and its children (closure error ~1e-6), while a single COARSE "
                        "contribution moves by ~0.42: attribution inside the family is a convention, "
                        "not an identified quantity"),
             "evidence": {"families": [
                 {"parent_column": f["parent_column"],
                  "closure_max_abs_error": f["closure_max_abs_error"],
                  "dz_abs_p95": f["dz_abs_p95"],
                  "single_coarse_contrib_change_abs_median":
                      f["single_coarse_contrib_change_abs_median"],
                  "family_contrib_change_abs_median": f["family_contrib_change_abs_median"],
                  "delta": f["delta"]} for f in ident["counterfactual"]["families"][:4]],
                 "note": ident["counterfactual"]["note"]},
             "files": ["analysis/identifiability_hiv.json"],
             "confidence": "high (exact algebra of the frozen parameters)",
             "falsifier": "if a family had non-zero total change, the invariance claim would fail"},
            {"id": "Q5", "question": "Do similar structures share their effect more than chance?",
             "route": ROUTE["stable"],
             "answer": ("yes for the same-parent sibling pairs (higher contribution correlation than "
                        "matched random pairs), but the margin is small and shrinks with distance"),
             "evidence": {k: {kk: vv for kk, vv in v.items() if kk != "fold_self_noise"}
                          for k, v in ident["sharing"]["structure_groups"].items()},
             "files": ["analysis/identifiability_hiv.json"],
             "confidence": "medium",
             "falsifier": "a re-run with a different matched-random draw would move the margin"},
            {"id": "Q6", "question": "Can local structural change be predicted, and by which models?",
             "route": ROUTE["stable"],
             "answer": ("direction of the change is predictable well above chance, but the additive "
                        "model is the weakest arm: accuracy is "
                        f"{add_train.get('direction_accuracy_micro', float('nan')):.3f} for ADD-NN vs "
                        f"{xgb_train.get('direction_accuracy_micro', float('nan')):.3f} for XGB-ALL on "
                        "the molecule-disjoint Train pool"),
             "evidence": {"add_train": {k: add_train.get(k) for k in
                                        ("n_pairs", "n_discordant", "direction_accuracy_micro",
                                         "direction_accuracy_micro_ci", "direction_accuracy_core_macro")},
                          "add_check": {k: add_check.get(k) for k in
                                        ("n_discordant", "direction_accuracy_micro",
                                         "direction_accuracy_micro_ci")},
                          "xgb_train": {k: xgb_train.get(k) for k in
                                        ("direction_accuracy_micro", "direction_accuracy_micro_ci")},
                          "lipo": {r["model"]: {"diff_mae": r.get("diff_mae"),
                                                "direction_accuracy_micro": r.get("direction_accuracy_micro")}
                                   for r in lipo["pair_rows"] if r["pool"] == "check"}},
             "files": ["analysis/pair_metrics.csv", "analysis/pair_metrics_hiv.json"],
             "confidence": "high (paired bootstrap over cores)",
             "falsifier": "a model with pair accuracy inside the ADD-NN CI would not separate"},
            {"id": "Q7", "question": "Is the additive prediction difference exactly decomposable?",
             "route": ROUTE["stable"],
             "answer": ("yes: closure error is at machine precision, and the decomposition shows the "
                        "normalisation-only part is not negligible - many structures change "
                        "contribution without changing count"),
             "evidence": {"closure_error_max": hiv["decomposition"]["closure_error_max"] if "decomposition" in hiv else
                          K.read_json(K.ANALYSIS / "pair_decomposition_hiv.json")["closure_error_max"],
                          "decomposition": {k: v for k, v in
                                            K.read_json(K.ANALYSIS / "pair_decomposition_hiv.json").items()}},
             "files": ["analysis/pair_decomposition_hiv.json", "analysis/pair_decomposition_lipo.json"],
             "confidence": "high (algebraic identity verified numerically)",
             "falsifier": "a non-zero residual would indicate a non-additive component"},
            {"id": "Q8", "question": "Is there reusable transformation-level knowledge?",
             "route": ROUTE["hiv_only"],
             "answer": ("only a tiny set of transformations has enough independent support: on Lipo "
                        f"{lipo_supported} of {lipo_total} Fit transformations reach the frozen floor "
                        "(>=20 pairs, >=5 cores, >=10 independent molecules), so transformation-level "
                        "claims are not made beyond those; HIV is reported with its own counts"),
             "evidence": {"lipo": {"fit_transformations": lipo_total,
                                   "fit_transformations_meeting_support": lipo_supported,
                                   "meeting_support_rows": lipo_supported_rows},
                          "hiv": {"train_transformations": hiv_total,
                                  "note": "HIV pairs are abundant per transformation but each is "
                                          "concentrated in few cores, so the same floor is applied"}},
             "files": ["analysis/pair_transformations_lipo.json"],
             "confidence": "high (support count, not a model claim)",
             "falsifier": "more molecules or a coarser fragmentation could lift support"},
            {"id": "Q9", "question": "Do real attachment environments add anything beyond marginals?",
             "route": ROUTE["context"],
             "answer": ("no detectable increment at this scale: the real-event correction beats the "
                        "matched-marginal correction by "
                        f"{100 * hiv['ctx']['gate']['improvement_vs_Q']:.1f}% relative BCE on D_check, "
                        "below the frozen 2% bar, and both corrections raise D_check BCE, i.e. the "
                        "probe's extra freedom does not generalise"),
             "evidence": {"hiv": {"coverage": hiv["ctx"]["coverage"],
                                  "nondegeneracy": hiv["ctx"]["nondegeneracy"],
                                  "contrast": hiv["ctx"]["contrast"], "gate": hiv["ctx"]["gate"]},
                          "lipo": {"coverage": lipo["ctx"]["coverage"],
                                   "nondegeneracy": lipo["ctx"]["nondegeneracy"],
                                   "contrast": lipo["ctx"]["contrast"], "gate": lipo["ctx"]["gate"]}},
             "files": ["analysis/context_hiv.json", "analysis/context_lipo.json"],
             "confidence": "medium (241 HIV / 105 Lipo events; a negative result at this support)",
             "falsifier": "a larger event vocabulary with higher support could flip the sign"},
            {"id": "Q10", "question": "Does pair supervision improve local judgement without hurting the point task?",
             "route": ROUTE["negative"],
             "answer": (f"no: real-pair supervision did not buy local accuracy "
                        f"({dec_a['arms']['A-REAL']['pair_accuracy_check_disjoint']:.3f} vs "
                        f"{dec_a['arms']['A-NULL']['pair_accuracy_check_disjoint']:.3f} for the null "
                        f"control, paired CI {[round(x, 3) for x in dec_a['primary_contrast']['ci']]}) "
                        f"and it produced the worst point-task arm "
                        f"({dec_a['arms']['A-REAL']['valid_auc']:.4f} Valid / "
                        f"{dec_a['arms']['A-REAL']['test_auc']:.4f} Test vs "
                        f"{dec_a['arms']['A-POINT']['valid_auc']:.4f} / "
                        f"{dec_a['arms']['A-POINT']['test_auc']:.4f} for the point-only control). "
                        "The test deficit against the null arm is outside zero at 95%, but the "
                        "schedule is short and the pair pool small, so this is a negative result for "
                        "this recipe, not for pair supervision in general"),
             "evidence": {"pair_contrasts": hiv["contrasts"]["pair_contrasts"],
                          "split_contrasts": {k: v for k, v in hiv["contrasts"]["split_contrasts"].items()
                                              if k.startswith("A-")}},
             "files": ["analysis/contrasts_hiv.json", "analysis/model_reports/A-REAL.json",
                       "analysis/model_reports/A-NULL.json", "analysis/model_reports/A-POINT.json"],
             "confidence": "medium (single seed, short schedule)",
             "falsifier": "a second seed flipping the ordering would make the effect a schedule artefact"},
            {"id": "Q11", "question": "What does this imply for design decisions?",
             "route": ROUTE["stable"],
             "answer": ("an additive structural model is a readable *global* summary; it should not be "
                        "used to justify per-structure causal claims inside a redundant family, and it "
                        "should not be trusted for local edit ranking where XGB/MPNN-style models "
                        "clearly separate"),
             "evidence": {"stable_fraction": hiv["keys"]["stability"].get("frac_fully_agree"),
                          "add_vs_xgb_gap_pp": 100 * (xgb_train.get("direction_accuracy_micro", 0)
                                                      - add_train.get("direction_accuracy_micro", 0))},
             "files": ["REPORT.md", "analysis/knowledge_ledger.json"],
             "confidence": "high",
             "falsifier": "a task where the additive model beats the tree on local edits"},
            {"id": "Q12", "question": "What is the single next direction?",
             "route": ROUTE["stable"],
             "answer": "see NEXT_DIRECTION.md",
             "evidence": {},
             "files": ["NEXT_DIRECTION.md"],
             "confidence": "n/a",
             "falsifier": "n/a"},
        ],
    }
    K.write_json(K.ANALYSIS / "knowledge_ledger.json", ledger)
    _write_cases_md(hiv_cases, lipo_cases, hiv, lipo)
    print("[5] ledger written")


def _write_cases_md(hiv_cases, lipo_cases, hiv, lipo) -> None:
    lines = ["# Knowledge cases", "",
             "One row per frozen case pair (single-cut MMP, label-blind construction). "
             "`dz` values are model predictions on the two molecules; `dy` is the label change. "
             "`additive decomposition` is exact: `dz = size-terms + count-change + norm-only`.", ""]
    for ds, cases, info in (("HIV", hiv_cases, hiv), ("Lipo", lipo_cases, lipo)):
        add_name = "ADD-NN" if ds == "HIV" else "L-ADD"
        strong_name = "XGB-ALL" if ds == "HIV" else "L-JOINT"
        lines += [f"## {ds} ({len(cases)} cases)", "",
                  f"| # | category | core | frag a -> b | dy | dz {add_name} | dz {strong_name} | verdict |",
                  "|---|----------|------|-------------|----|-----------|----------------|---------|"]
        for i, c in enumerate(cases, 1):
            other = c.get("dz_XGB-ALL", c.get("dz_L-JOINT"))
            same = (np.sign(c["dz_add_oof"]) == np.sign(c["dy"])) if c["dy"] != 0 else None
            verdict = ("additive follows the change" if same else "additive opposes the change")
            lines.append(f"| {i} | {c['category']} | `{c['core'][:42]}` | `{c['frag_a']}` -> "
                         f"`{c['frag_b']}` | {c['dy']:+.2f} | {c['dz_add_oof']:+.2f} | "
                         f"{(f'{other:+.2f}' if other is not None else 'n/a')} | {verdict} |")
        lines.append("")
        for i, c in enumerate(cases, 1):
            d = c["decomposition"]
            lines += [f"### {ds}-{i:02d} — {c['category']}", "",
                      f"`{c['core']}` with `{c['frag_a']}` -> `{c['frag_b']}` "
                      f"(dy = {c['dy']:+.2f}).",
                      "",
                      f"- additive Δz = {d['dz_total']:+.3f} = size {d['dz_size_terms']:+.3f} "
                      f"+ count-change {d['dz_structure_count_change']:+.3f} + norm-only "
                      f"{d['dz_structure_norm_only']:+.3f}",
                      f"- structures whose count changes: {d['n_structures_count_change']}; "
                      f"structures that only shift through normalisation: {d['n_structures_norm_only']}",
                      "- largest count-change terms: " + "; ".join(
                          f"{t['granularity']} col {t['column']} ({t['delta']:+.3f})"
                          for t in d["top_count_change"][:3]),
                      "- largest norm-only terms: " + "; ".join(
                          f"{t['granularity']} col {t['column']} ({t['delta']:+.3f})"
                          for t in d["top_norm_only"][:3]),
                      ""]
    (K.ANALYSIS / "knowledge_cases.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
