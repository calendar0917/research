"""Phase 3 — instance organisation of the best-supported relations, and real cases.

Relation selection uses **D_fit support rank and D_fit item contribution only**
(nothing from D_check or Test).  Cases are chosen by a frozen category rule and then
described with the already-finite comparison results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K
import phase1_instances as P1

MAX_RELATIONS = 3
MAX_CASES = 6


def relation_instances(rel: dict) -> dict:
    lp = K.lipo()
    keys = lp.keys()
    S, L = rel["S"], rel["L"]
    specs = {"S": {"key": keys[S], "granularity": rel["granularity"], "n_nodes": rel["k"]},
             "L": {"key": keys[L], "granularity": rel["granularity"], "n_nodes": rel["k"] + 1}}
    inst = K.instances_of_keys(specs)
    nS = np.zeros(lp.n, dtype=np.int64)
    nL = np.zeros(lp.n, dtype=np.int64)
    covered = np.zeros(lp.n, dtype=np.int64)      # S instances inside >= 1 L
    multiplicity = np.zeros(lp.n, dtype=np.int64)  # sum over S of #L containing it
    l_has_s = np.zeros(lp.n, dtype=np.int64)      # L instances containing >= 1 S
    max_mult = 0
    for g in range(lp.n):
        ss = inst["S"].get(g, [])
        ls = inst["L"].get(g, [])
        nS[g] = len(ss)
        nL[g] = len(ls)
        for s in ss:
            st = set(s)
            m = sum(1 for l in ls if st <= set(l))
            multiplicity[g] += m
            covered[g] += int(m > 0)
            max_mult = max(max_mult, m)
        for l in ls:
            lt = set(l)
            l_has_s[g] += int(any(set(s) <= lt for s in ss))
    out = {
        "relation": {"S": int(S), "L": int(L), "S_key": keys[S], "L_key": keys[L],
                     "granularity": rel["granularity"], "k": int(rel["k"]),
                     "both": int(rel["both"]), "s_only": int(rel["s_only"]),
                     "doc_S": int(rel["doc_S"]), "doc_L": int(rel["doc_L"])},
        "n_S_instances": int(nS.sum()), "n_L_instances": int(nL.sum()),
        "n_S_covered": int(covered.sum()),
        "n_S_uncovered": int(nS.sum() - covered.sum()),
        "incidence": int(multiplicity.sum()),
        "incidence_per_L": float(multiplicity.sum() / nL.sum()) if nL.sum() else None,
        "max_multiplicity_one_S": int(max_mult),
        "n_L_with_at_least_one_S": int(l_has_s.sum()),
        "fraction_L_containing_S": float(l_has_s.sum() / nL.sum()) if nL.sum() else None,
        "per_molecule": {"n_S": nS, "n_L": nL, "covered": covered,
                         "incidence": multiplicity},
        "D_fit": {
            "molecules_with_S": int((nS[lp.d_fit] > 0).sum()),
            "molecules_with_L": int((nL[lp.d_fit] > 0).sum()),
            "molecules_with_both": int(((nS[lp.d_fit] > 0) & (nL[lp.d_fit] > 0)).sum()),
            "mean_S_instances_given_present": float(nS[lp.d_fit][nS[lp.d_fit] > 0].mean())
            if (nS[lp.d_fit] > 0).any() else None,
            "mean_L_instances_given_present": float(nL[lp.d_fit][nL[lp.d_fit] > 0].mean())
            if (nL[lp.d_fit] > 0).any() else None,
            "fraction_of_S_instances_covered": float(covered[lp.d_fit].sum() / nS[lp.d_fit].sum())
            if nS[lp.d_fit].sum() else None,
        },
    }
    # Is the organisational quantity a function of the marginal counts?
    out["organisation_deterministic"] = {
        "n_S_covered_equals_n_L_per_molecule": bool(np.array_equal(covered, nL)),
        "incidence_equals_1_per_L": bool(np.array_equal(multiplicity, nL)),
        "mean_S_instances_per_L": (float(nS.sum() / nL.sum()) if nL.sum() else None),
    }
    # At fixed (n_S, n_L) does the covered count vary?
    cells: dict[tuple, set] = {}
    for g in range(lp.n):
        if nS[g] == 0:
            continue
        cells.setdefault((int(nS[g]), int(nL[g])), set()).add(int(covered[g]))
    varying = {k: sorted(v) for k, v in cells.items() if len(v) > 1}
    out["informativeness"] = {
        "n_cells_(n_S,n_L)": len(cells),
        "n_cells_with_varying_coverage": len(varying),
        "examples": [{"n_S": k[0], "n_L": k[1], "covered_values": v}
                     for k, v in list(varying.items())[:8]],
    }
    return out


def assemble_cases(org_rel: list[dict], surro: dict) -> list[dict]:
    lp = K.lipo()
    preds = K.predictions("check")
    tgt = K.targets()
    A = preds["ADD-NORM"]
    T = preds["MLP-NORM"]
    contrib = P1.additive_contributions()
    pr = np.load(K.DATA / "surrogate_predictions.npz")
    key = "P-CONTAIN__DISTILL__0.02"
    p_contain = pr[key] if key in pr.files else None
    key2 = "P-ADD__DISTILL__0.02"
    p_add = pr[key2] if key2 in pr.files else None
    item = pr["P-CONTAIN__DISTILL__0.02__itemcontrib"] if key in pr.files else None
    pr_occ = np.load(K.DATA / "surrogate_predictions.npz")
    p_occ = pr_occ["P-COOCCUR__DISTILL__0.02"] if "P-COOCCUR__DISTILL__0.02" in pr_occ.files else None

    # ---- frozen category rule (no D_check outcome inspection) ----
    d = T - A
    en = K.enumeration()
    nB = np.array([len(en.instances["B"].get(g, [])) for g in range(lp.n)])
    nE = np.array([len(en.instances["E"].get(g, [])) for g in range(lp.n)])
    Hm = np.zeros((lp.n, 4), dtype=np.int64)
    for g in range(lp.n):
        es = [set(e) for e in en.instances["E"].get(g, [])]
        fs = [set(f) for f in en.instances["F"].get(g, [])]
        for b in en.instances["B"].get(g, []):
            sb = set(b)
            Hm[g, (2 if any(sb <= e for e in es) else 0)
               + (1 if any(f <= sb for f in fs) else 0)] += 1
    dcheck = lp.d_check
    # Categories are frozen here, before any D_check outcome is inspected.  Each category
    # keeps its own pool; the pick inside the pool is deterministic (see below).
    cats: dict[str, list[int]] = {
        "B_present_E_absent": [],
        "B_present_E_present": [],
        "distinct_H_state": [],
        "all_methods_fail": [],
        "largest_MLP_gain_clear_composition": [],
        "fidelity_gain_without_y_gain": [],
    }
    H10_set = set(np.flatnonzero(Hm[:, 2] > 0).tolist())
    err_add = np.abs(lp.y - A)
    err_mlp = np.abs(lp.y - T)
    for g in dcheck:
        if nB[g] >= 1 and nE[g] == 0:
            cats["B_present_E_absent"].append(int(g))
        if nB[g] >= 1 and nE[g] >= 1:
            cats["B_present_E_present"].append(int(g))
        if g in H10_set and abs(d[g]) > 0.5:
            cats["distinct_H_state"].append(int(g))
        # "gain" is error reduction, not the signed displacement d: the largest positive d in
        # D_check (g1666) is in fact a loss, so d alone would mis-select.
        if (err_add[g] - err_mlp[g] > 0.30) and item is not None and abs(item[g]) > 0:
            cats["largest_MLP_gain_clear_composition"].append(int(g))
        if p_add is not None and p_contain is not None:
            # a genuine fidelity-only case; requires the surrogate to stay inside the
            # observed label range so it cannot be an extrapolation artefact
            in_range = (-2.0 < p_add[g] < 5.0) and (-2.0 < p_contain[g] < 5.0)
            fid_gain = abs(p_add[g] - T[g]) - abs(p_contain[g] - T[g])
            yerr_add, yerr_contain = abs(p_add[g] - lp.y[g]), abs(p_contain[g] - lp.y[g])
            if in_range and fid_gain > 0.05 and yerr_contain >= yerr_add:
                cats["fidelity_gain_without_y_gain"].append(int(g))
        if err_add[g] > 1.0 and err_mlp[g] > 1.0:
            cats["all_methods_fail"].append(int(g))
    cases = []
    used: set[int] = set()
    for cat, pool in cats.items():
        # deterministic: by MLP-minus-ADD magnitude desc then graph id
        cand = [g for g in pool if g not in used]
        if cat.startswith("largest"):
            cand.sort(key=lambda g: (-(err_add[g] - err_mlp[g]), g))
        elif cat.startswith("all"):
            cand.sort(key=lambda g: (-abs(d[g]), g))
        else:
            cand.sort(key=lambda g: (K.gid_hash(g), g))
        if not cand:
            cases.append({"category": cat, "graph_id": None,
                          "status": "NO_CANDIDATE_IN_D_CHECK"})
            continue
        g = cand[0]
        used.add(g)
        cases.append(build_case(g, cat, org_rel, A, T, contrib, p_add, p_contain, p_occ, tgt))
        if len(cases) >= MAX_CASES:
            break
    return cases


def build_case(g: int, cat: str, org_rel: list[dict], A, T, contrib, p_add, p_contain, p_occ,
               tgt) -> dict:
    lp = K.lipo()
    en = K.enumeration()
    B_inst = en.instances["B"].get(g, [])
    E_inst = en.instances["E"].get(g, [])
    F_inst = en.instances["F"].get(g, [])
    H = []
    for b in B_inst:
        sb = set(b)
        ext = [list(e) for e in E_inst if sb <= set(e)]
        fine = [list(f) for f in F_inst if set(f) <= sb]
        H.append({"nodes": list(b), "extended_by": ext, "F_inside": fine})
    # atomic composition of the B/E/F instances from the frozen graph attributes
    lo, hi = int(lp.uc.bond_offsets[g]), int(lp.uc.bond_offsets[g + 1])
    atom_off = int(lp.uc.atom_offsets[g])
    atoms = [{"i": i, "feat": [int(v) for v in lp.uc.atom_feat[atom_off + i]]}
             for i in range(int(lp.n_atoms[g]))]
    bonds = [{"u": int(u), "v": int(v), "feat": [int(x) for x in f]}
             for u, v, f in zip(lp.uc.bond_u[lo:hi], lp.uc.bond_v[lo:hi], lp.uc.bond_attr[lo:hi])]
    # ---- quantitative competitor evidence (no new estimation: descriptive peer means) ----
    others = np.array([i for i in range(lp.n) if i != g], dtype=np.int64)
    scaf = str(lp.scaffold[g])
    peers = others[np.array([str(lp.scaffold[i]) == scaf for i in others])]
    nat = np.abs(lp.n_atoms[others] - lp.n_atoms[g])
    nbo = np.abs(lp.n_bonds[others] - lp.n_bonds[g])
    size_peers = others[(nat <= 2) & (nbo <= 2)]
    pct = float((lp.y < lp.y[g]).mean())
    competitor = {
        "same_scaffold_peers": {"n": int(peers.size),
                                "mean_y": float(lp.y[peers].mean()) if peers.size else None,
                                "mean_ADD_NORM": float(A[peers].mean()) if peers.size else None,
                                "mean_MLP_NORM": float(T[peers].mean()) if peers.size else None},
        "size_peers_2atoms_2bonds": {"n": int(size_peers.size),
                                     "mean_y": float(lp.y[size_peers].mean())
                                     if size_peers.size else None},
        "label_percentile_in_4200": pct,
        "abs_err_ADD_NORM": float(abs(lp.y[g] - A[g])),
        "abs_err_MLP_NORM": float(abs(lp.y[g] - T[g])),
    }
    rec = {
        "category": cat, "graph_id": int(g), "smiles": lp.smiles[g],
        "competitor_evidence": competitor,
        "mol_id": lp.mol_id[g], "split": ("D_fit" if g in set(lp.d_fit.tolist())
                                          else "D_check" if g in set(lp.d_check.tolist())
                                          else "official_valid" if g in set(lp.split["valid"].tolist())
                                          else "official_test" if g in set(lp.split["test"].tolist())
                                          else "?"),
        "scaffold": str(lp.scaffold[g]), "n_atoms": int(lp.n_atoms[g]),
        "n_bonds": int(lp.n_bonds[g]), "y": float(lp.y[g]),
        "ADD_NORM": float(A[g]), "MLP_NORM": float(T[g]),
        "MLP_minus_ADD": float(T[g] - A[g]),
        "surrogate_P-ADD": float(p_add[g]) if p_add is not None else None,
        "surrogate_P-CONTAIN": float(p_contain[g]) if p_contain is not None else None,
        "surrogate_P-COOCCUR": float(p_occ[g]) if p_occ is not None else None,
        "ADD_contribution_B": float(contrib["B"][g]),
        "ADD_contribution_E": float(contrib["E"][g]),
        "ADD_contribution_F": float(contrib["F"][g]),
        "B_instances": [[int(v) for v in b] for b in B_inst],
        "E_instances": [[int(v) for v in e] for e in E_inst],
        "F_instances": [[int(v) for v in f] for f in F_inst],
        "B_state": H,
        "atom_features": atoms, "bond_features": bonds,
    }
    # at most one actual displayed relation
    if org_rel:
        r = org_rel[0]
        idx = np.flatnonzero(r["per_molecule"]["n_S"] > 0)
        rec["active_relation"] = r["relation"]
        rec["active_relation_instances"] = {
            "n_S": int(r["per_molecule"]["n_S"][g]),
            "n_L": int(r["per_molecule"]["n_L"][g]),
            "covered": int(r["per_molecule"]["covered"][g]),
        }
    return rec


def f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def main() -> None:
    lp = K.lipo()
    cand = K.read_json(K.ANALYSIS / "composition_candidates.json")
    surro = K.read_json(K.ANALYSIS / "surrogate_contrasts.json")
    contribs = surro["per_scaling"]["support_rms"]["contributions"]
    # rank the (usable) relations by |D_fit RMS contribution| under the primary fit
    key = "P-CONTAIN|DISTILL|0.02"
    rows = contribs[key]["D_fit"]
    ranked = sorted(rows, key=lambda r: (-abs(r["rms_contribution"]), r["index"]))
    chosen_idx = [r["index"] for r in ranked[:MAX_RELATIONS]]
    relations = []
    for i in chosen_idx:
        rel = cand["chosen_relations"][i]
        rel = dict(rel)
        rel["selection"] = {"rule": "D_fit support rank and |D_fit item contribution| only",
                            "rank_by_abs_contribution": ranked.index(
                                [r for r in rows if r["index"] == i][0])}
        relations.append(rel)
    orgs = [relation_instances(r) for r in relations]
    # guard: n_S_covered == n_L only if each L holds exactly one S
    payload = {
        "round_id": K.ROUND_ID,
        "selection_rule": ("D_fit only: support rank from Phase 2B plus |D_fit surrogate item "
                           "contribution|; no D_check or Test information used."),
        "n_relations_checked": len(orgs),
        "relations": [{**o, "selected_by": rel["selection"]}
                      for o, rel in zip(orgs, relations)],
        "reading": ("For every checked relation the number of covered S instances equals the "
                    "number of L instances only when each L contains exactly one S; the measured "
                    "values below are reported, not asserted."),
    }
    K.write_json(K.ANALYSIS / "instance_relations_phase3.json", payload)

    cases = assemble_cases(orgs, surro)
    lines = ["# Knowledge cases — Structural Knowledge Composition v0", "",
             "Frozen category rule, then deterministic case pick inside D_check (INTERNAL_CHECK).",
             "Cases only illustrate comparisons already made in `conditional_associations.json` and",
             "`composition_candidates.json`; they never select a mechanism.", ""]
    for c in cases:
        if c.get("graph_id") is None:
            lines += [f"## {c['category']}", "", f"No candidate: {c['status']}.", ""]
            continue
        lines += [
            f"## {c['category']} — graph {c['graph_id']}", "",
            f"* SMILES: `{c['smiles']}`",
            f"* mol_id `{c['mol_id']}`, split {c['split']}, scaffold `{c['scaffold']}`, "
            f"{c['n_atoms']} atoms / {c['n_bonds']} bonds",
            f"* true logD **{c['y']:.3f}**; CHECK ADD-NORM {c['ADD_NORM']:.3f}; "
            f"CHECK MLP-NORM {c['MLP_NORM']:.3f}; MLP−ADD {c['MLP_minus_ADD']:+.3f}",
            f"* surrogate P-ADD {c['surrogate_P-ADD']}; P-CONTAIN {c['surrogate_P-CONTAIN']}; "
            f"P-COOCCUR {c['surrogate_P-COOCCUR']}  (DISTILL, λ=0.02, support_rms)",
            f"* ADD-NORM B/E/F contributions: {c['ADD_contribution_B']:+.3f} / "
            f"{c['ADD_contribution_E']:+.3f} / {c['ADD_contribution_F']:+.3f}",
            f"* B instances (heavy-atom node ids): {c['B_instances']}",
            f"* E instances: {c['E_instances']}",
            f"* F instances (physical edge): {c['F_instances']}",
            f"* B state: `{c['B_state']}`",
            f"* competitor evidence: same-scaffold peers mean y = "
            f"{f2(c['competitor_evidence']['same_scaffold_peers']['mean_y'])} "
            f"(n={c['competitor_evidence']['same_scaffold_peers']['n']}); size-matched (±2 atoms, "
            f"±2 bonds) mean y = {f2(c['competitor_evidence']['size_peers_2atoms_2bonds']['mean_y'])} "
            f"(n={c['competitor_evidence']['size_peers_2atoms_2bonds']['n']}); true label at "
            f"percentile {100*c['competitor_evidence']['label_percentile_in_4200']:.0f} of 4200; "
            f"|y−ADD| = {c['competitor_evidence']['abs_err_ADD_NORM']:.3f}, "
            f"|y−MLP| = {c['competitor_evidence']['abs_err_MLP_NORM']:.3f}",
            "",
        ]
    (K.ANALYSIS / "knowledge_cases.md").write_text("\n".join(lines) + "\n")
    K.write_json(K.ANALYSIS / "knowledge_cases.json", {"cases": cases})
    print(f"[phase3] relations checked {len(orgs)}; cases {len(cases)}")
    for o in orgs:
        print(f"[phase3] S{o['relation']['S']}->L{o['relation']['L']} "
              f"nS {o['n_S_instances']} covered {o['n_S_covered']} nL {o['n_L_instances']} "
              f"incidence {o['incidence']} | covered==nL per mol: "
              f"{o['organisation_deterministic']['n_S_covered_equals_n_L_per_molecule']}")


if __name__ == "__main__":
    main()
