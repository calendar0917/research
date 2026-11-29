"""Phase 1 — real instance organisation of B/E/F and conditional property association.

Everything here is label-blind until the descriptive/association step; the matching
never reads labels, predictions or residuals (only atom/bond counts, scaffolds and the
deterministic graph-id hash).
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K

STATES = ("H00", "H01", "H10", "H11")


# ---------------------------------------------------------------------------
# instance organisation
# ---------------------------------------------------------------------------


def organisation() -> dict:
    lp = K.lipo()
    en = K.enumeration()
    B, E, F = en.instances["B"], en.instances["E"], en.instances["F"]
    n = lp.n
    nB = np.array([len(B.get(g, [])) for g in range(n)], dtype=np.int64)
    nE = np.array([len(E.get(g, [])) for g in range(n)], dtype=np.int64)
    nF = np.array([len(F.get(g, [])) for g in range(n)], dtype=np.int64)
    H = np.zeros((n, 4), dtype=np.int64)
    multiplicity = np.zeros(n, dtype=np.int64)          # sum over B of multiplicity(b)
    per_e_bcount = Counter()
    b_extended = np.zeros(n, dtype=np.int64)
    f_inside_b = np.zeros(n, dtype=np.int64)           # F edges inside some B instance
    f_outside_b = np.zeros(n, dtype=np.int64)
    records = []
    for g in range(n):
        bs = B.get(g, [])
        es = [set(e) for e in E.get(g, [])]
        fs = [set(f) for f in F.get(g, [])]
        per_e = []
        for e in es:
            c = sum(1 for b in bs if set(b) <= e)
            per_e.append(c)
            per_e_bcount[c] += 1
        for b in bs:
            sb = set(b)
            m = sum(1 for e in es if sb <= e)
            ext = m >= 1
            fine = any(f <= sb for f in fs)
            H[g, (2 if ext else 0) + (1 if fine else 0)] += 1
            multiplicity[g] += m
            b_extended[g] += int(ext)
            records.append({"graph_id": int(g), "nodes": [int(v) for v in b],
                            "extended": bool(ext), "multiplicity": int(m),
                            "fine": bool(fine)})
        for f in fs:
            if any(f <= set(b) for b in bs):
                f_inside_b[g] += 1
            else:
                f_outside_b[g] += 1
    incidence = int(multiplicity.sum())
    per_mol_rep = bool(np.array_equal(b_extended, nE))  # n_B_extended == n_E per molecule
    # theoretical: each E holds exactly one B sub-instance -> incidence == 1 * n_E
    deterministic_incidence = (set(per_e_bcount.keys()) == {1})
    return {
        "n_B": int(nB.sum()), "n_E": int(nE.sum()), "n_F": int(nF.sum()),
        "n_B_extended": int(b_extended.sum()),
        "n_B_unextended": int(nB.sum() - b_extended.sum()),
        "n_BE_incidence": incidence,
        "n_BE_incidence_per_E": (incidence / float(nE.sum())) if nE.sum() else None,
        "B_subinstances_per_E_distribution": {str(k): int(v) for k, v in
                                              sorted(per_e_bcount.items())},
        "multiplicity_distribution": {str(k): int(v) for k, v in
                                      sorted(Counter(r["multiplicity"]
                                                     for r in records).items())},
        "n_B_extended_equals_n_E_per_molecule": per_mol_rep,
        "incidence_is_one_per_E": deterministic_incidence,
        "n_F_inside_some_B": int(f_inside_b.sum()),
        "n_F_outside_every_B": int(f_outside_b.sum()),
        "molecules_with_F_outside_B": int((f_outside_b > 0).sum()),
        "per_molecule": {"n_B": nB, "n_E": nE, "n_F": nF, "H": H,
                         "n_B_extended": b_extended, "incidence": multiplicity,
                         "f_inside_b": f_inside_b},
        "instance_records": records,
        "states": {st: H[:, i] for i, st in enumerate(STATES)},
    }


def informativeness(org: dict) -> dict:
    """Is the instance organisation recoverable from the local marginal counts?"""
    nB = org["per_molecule"]["n_B"]
    nE = org["per_molecule"]["n_E"]
    nF = org["per_molecule"]["n_F"]
    H = org["per_molecule"]["H"]
    # (1) determinism: n_B_extended and incidence are functions of n_E only?
    n_ext = org["per_molecule"]["n_B_extended"]
    inc = org["per_molecule"]["incidence"]
    ext_from_nE = bool(np.array_equal(n_ext, nE))
    inc_from_nE = bool(np.array_equal(inc, nE))
    # (2) at fixed (n_B, n_E, n_F), how many distinct H-vectors occur?
    groups: dict[tuple, Counter] = defaultdict(Counter)
    for g in range(nB.size):
        key = (int(nB[g]), int(nE[g]), int(nF[g]))
        groups[key][tuple(int(v) for v in H[g])] += 1
    varying = {k: v for k, v in groups.items() if len(v) > 1}
    n_ambiguous_mol = sum(sum(v.values()) for v in varying.values())
    # (3) does n_F determine the fine-split of B?
    fine_counts = H[:, 1] + H[:, 3]
    n_fine_from_nF = bool(np.array_equal(fine_counts, nF))
    return {
        "n_B_extended_is_a_function_of_n_E": ext_from_nE,
        "n_BE_incidence_is_a_function_of_n_E": inc_from_nE,
        "n_BE_incidence_equals_n_E": bool(np.array_equal(inc, nE)),
        "fine_B_count_equals_n_F_per_molecule": n_fine_from_nF,
        "n_molecules_with_B": int((nB > 0).sum()),
        "n_distinct_(n_B,n_E,n_F)_cells": len(groups),
        "n_cells_with_varying_H": len(varying),
        "n_molecules_in_varying_cells": int(n_ambiguous_mol),
        "max_H_variants_per_cell": int(max((len(v) for v in groups.values()), default=0)),
        "examples_varying": [
            {"cell": {"n_B": k[0], "n_E": k[1], "n_F": k[2]},
             "H_variants": {"/".join(map(str, kk)): int(vv) for kk, vv in v.items()}}            for k, v in list(varying.items())[:12]],
        "reading": ("The B->E containment is one-to-one in position: every E instance holds exactly "
                    "one B sub-instance and no B instance is contained in two E instances in this "
                    "dataset. Consequently n_B_extended and n_BE_incidence are *exactly* n_E, so the "
                    "organisation of the B/E pair adds no information beyond the marginal E count. "
                    "The F-in-B split is a different question and is measured separately."),
    }


# ---------------------------------------------------------------------------
# additive contributions of B/E/F (frozen ADD-NORM, arithmetic only)
# ---------------------------------------------------------------------------


def additive_contributions(scope: str = "check") -> dict[str, np.ndarray]:
    """Per-column additive contribution of B/E/F from the frozen CHECK ADD-NORM."""
    import torch

    lp = K.lipo()
    tgt = K.targets()
    ck = torch.load(K.SKR / "runs" / "lipo" / scope / "ADD-NORM" / "ADD-NORM.pt",
                    map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    a = sd["a"].numpy().astype(np.float64)
    v = sd["v"].numpy().astype(np.float64)
    t = sd["t"].numpy().astype(np.float64)
    active = sd["active"].numpy().astype(bool)
    X = np.asarray(lp.design_norm().toarray())
    out = {}
    for sym in ("B", "E", "F"):
        j = int(tgt[sym]["column"]) + K.N_SIZE
        x = X[:, j]
        r = np.maximum(x[:, None] - t[j], 0.0) - np.maximum(-t[j], 0.0)
        f = (a[j] * x + (v[j] * r).sum(axis=1)) * active[j]
        out[sym] = f
    out["bias"] = np.array([float(sd["bias"].numpy()[0])])
    return out


# ---------------------------------------------------------------------------
# descriptive association tables
# ---------------------------------------------------------------------------


def describe(rows: np.ndarray, org: dict, preds: dict[str, np.ndarray],
             contrib: dict[str, np.ndarray], label: str) -> dict:
    lp = K.lipo()
    y = lp.y
    nB = org["per_molecule"]["n_B"][rows]
    nE = org["per_molecule"]["n_E"][rows]
    nF = org["per_molecule"]["n_F"][rows]
    H = org["per_molecule"]["H"][rows]
    sc = lp.scaffold[rows]
    add = preds["ADD-NORM"][rows]
    mlp = preds["MLP-NORM"][rows]
    csum = np.sum([contrib[s][rows] for s in ("B", "E", "F")], axis=0)

    def pack(sel: np.ndarray) -> dict:
        if int(sel.sum()) == 0:
            return {"n": 0}
        yy = y[rows][sel]
        q1, q3 = np.percentile(yy, [25, 75]) if yy.size > 1 else (np.nan, np.nan)
        return {
            "n": int(sel.sum()),
            "scaffolds": int(np.unique(sc[sel]).size),
            "n_atoms_mean": float(lp.n_atoms[rows][sel].mean()),
            "n_atoms_median": float(np.median(lp.n_atoms[rows][sel])),
            "n_bonds_mean": float(lp.n_bonds[rows][sel].mean()),
            "logD_mean": float(yy.mean()),
            "logD_median": float(np.median(yy)),
            "logD_iqr": float(q3 - q1) if yy.size > 1 else None,
            "ADD_NORM_mean": float(add[sel].mean()),
            "MLP_NORM_mean": float(mlp[sel].mean()),
            "add_BEF_contribution_sum_mean": float(csum[sel].mean()),
            "add_B_contribution_mean": float(contrib["B"][rows][sel].mean()),
            "add_E_contribution_mean": float(contrib["E"][rows][sel].mean()),
            "add_F_contribution_mean": float(contrib["F"][rows][sel].mean()),
            "MLP_minus_ADD_mean": float((mlp - add)[sel].mean()),
            "MLP_minus_ADD_std": float((mlp - add)[sel].std()),
        }

    groups = {}
    groups["no_B"] = pack(nB == 0)
    groups["B_any"] = pack(nB >= 1)
    groups["B_unextended"] = pack((nB >= 1) & (nE == 0))
    groups["B_extended"] = pack((nB >= 1) & (nE >= 1))
    for st, i in zip(STATES, range(4)):
        groups[f"{st}_instance_level_presence"] = pack(H[:, i] > 0)
    groups["B_count_1"] = pack(nB == 1)
    groups["B_count_2"] = pack(nB == 2)
    groups["B_count_ge3"] = pack(nB >= 3)
    groups["E_count_1"] = pack(nE == 1)
    groups["E_count_ge2"] = pack(nE >= 2)
    groups["F_count_0"] = pack(nF == 0)
    groups["F_count_1"] = pack(nF == 1)
    groups["F_count_ge2"] = pack(nF >= 2)
    # fixed n_B = 1 comparison cells
    groups["nB1_unextended"] = pack((nB == 1) & (nE == 0) & (nF == 0))
    groups["nB1_extended_noF"] = pack((nB == 1) & (nE == 1) & (nF == 0))
    groups["nB1_extended_withF"] = pack((nB == 1) & (nE == 1) & (nF >= 1))
    groups["nB1_unextended_withF"] = pack((nB == 1) & (nE == 0) & (nF >= 1))
    return {"population": label, "rows": int(rows.size), "groups": groups}


# ---------------------------------------------------------------------------
# conditional association with deterministic matching
# ---------------------------------------------------------------------------


def matched_test(rows: np.ndarray, org: dict, label: str,
                 require_f_equal: bool | None = None,
                 require_same_scaffold: bool = False) -> dict:
    lp = K.lipo()
    nB = org["per_molecule"]["n_B"]
    nE = org["per_molecule"]["n_E"]
    H = org["per_molecule"]["H"]
    sel = rows[nB[rows] == 1]
    if require_f_equal is not None:
        hasF = (H[sel, 1] + H[sel, 3]) > 0
        sel = sel[hasF == bool(require_f_equal)]
    t = sel[nE[sel] >= 1]
    c = sel[nE[sel] == 0]
    if require_same_scaffold:
        # allowed only within a shared scaffold; use the same greedy but require equality
        pairs = []
        used_t: set[int] = set()
        used_c: set[int] = set()
        cand = []
        for ti in sorted(t.tolist(), key=lambda g: (K.gid_hash(g), g)):
            for ci in c.tolist():
                if lp.scaffold[ti] != lp.scaffold[ci] or ti in used_t or ci in used_c:
                    continue
                da = abs(int(lp.n_atoms[ti]) - int(lp.n_atoms[ci]))
                db = abs(int(lp.n_bonds[ti]) - int(lp.n_bonds[ci]))
                if da > 2 or db > 2:
                    continue
                cand.append(((da + db, da, db, K.gid_hash(ci), ci), ti, ci))
        cand.sort()
        for _, ti, ci in cand:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            pairs.append((ti, ci))
    else:
        pairs = K.match_groups(t, c, lp.n_atoms, lp.n_bonds)
    out: dict = {"population": label, "n_treat_support": int(t.size),
                 "n_control_support": int(c.size), "n_matched_pairs": len(pairs),
                 "restriction": "n_B == 1", "f_state_constraint": (
                     "any" if require_f_equal is None else ("F inside B" if require_f_equal
                                                            else "no F inside B")),
                 "same_scaffold": require_same_scaffold}
    if not pairs:
        out["status"] = "NO_MATCHED_PAIRS"
        return out
    ti = np.array([p[0] for p in pairs])
    ci = np.array([p[1] for p in pairs])
    dy = lp.y[ti] - lp.y[ci]
    d_atoms = (lp.n_atoms[ti] - lp.n_atoms[ci]).astype(float)
    d_bonds = (lp.n_bonds[ti] - lp.n_bonds[ci]).astype(float)
    # dependence cluster: unordered scaffold pair of the two molecules
    clusters = np.array([f"{min(lp.scaffold[a], lp.scaffold[b])}|"
                         f"{max(lp.scaffold[a], lp.scaffold[b])}" for a, b in pairs])
    boot = K.pair_bootstrap(dy, clusters)
    pair_boot = K.pair_bootstrap(dy, np.arange(len(pairs)))
    out.update({
        "mean_dlogD_extended_minus_unextended": float(dy.mean()),
        "median_dlogD": float(np.median(dy)),
        "mean_dlogD_ci95_scaffold_pair_bootstrap": boot["ci95"],
        "cluster_bootstrap": boot,
        "pair_bootstrap_ci95": pair_boot["ci95"],
        "n_independent_scaffold_pairs": int(np.unique(clusters).size),
        "size_control": {"mean_datoms": float(d_atoms.mean()),
                         "mean_dbonds": float(d_bonds.mean()),
                         "max_abs_datoms": float(np.abs(d_atoms).max()),
                         "max_abs_dbonds": float(np.abs(d_bonds).max())},
        "unmatched_difference_for_reference": None,
        "pairs": [{"treat": int(a), "control": int(b), "dy": float(dy[k]),
                   "d_atoms": int(d_atoms[k]), "d_bonds": int(d_bonds[k])}
                  for k, (a, b) in enumerate(pairs)],
    })
    if require_same_scaffold:
        out["unmatched_difference_for_reference"] = float(
            lp.y[t].mean() - lp.y[c].mean()) if t.size and c.size else None
    if len(pairs) < K.FROZEN["matching"]["supp_sufficient_min_pairs"]:
        out["status"] = "CONDITIONAL_SUPPORT_INSUFFICIENT"
    else:
        out["status"] = "SUPPORTED"
    # status is a *support* label only; the verdict additionally requires the 95% interval to
    # exclude zero.  Keeping them separate prevents a small-n comparison from being read as a
    # directional claim.
    ci = out.get("mean_dlogD_ci95_scaffold_pair_bootstrap")
    m = out.get("mean_dlogD_extended_minus_unextended")
    if len(pairs) < K.FROZEN["matching"]["supp_sufficient_min_pairs"]:
        out["verdict"] = "UNDERPOWERED"
    elif ci is not None and m is not None and (ci[0] > 0 or ci[1] < 0):
        out["verdict"] = "DIRECTION_SUPPORTED"
    elif ci is not None and m is not None:
        out["verdict"] = "DIRECTION_UNCERTAIN"
    else:
        out["verdict"] = "NOT_ESTIMABLE"
    return out


def main() -> None:
    lp = K.lipo()
    org = organisation()
    info = informativeness(org)
    preds = K.predictions("check")
    contrib = additive_contributions()

    desc_fit = describe(lp.d_fit, org, preds, contrib, "D_fit")
    desc_chk = describe(lp.d_check, org, preds, contrib, "D_check")

    # the main test, on D_fit and D_check, plus the sensitivity variants
    tests = {
        "main_D_fit": matched_test(lp.d_fit, org, "D_fit"),
        "main_D_check": matched_test(lp.d_check, org, "D_check"),
        "f_matched_D_fit": matched_test(lp.d_fit, org, "D_fit", require_f_equal=True),
        "f_matched_D_check": matched_test(lp.d_check, org, "D_check", require_f_equal=True),
        "noF_matched_D_fit": matched_test(lp.d_fit, org, "D_fit", require_f_equal=False),
        "noF_matched_D_check": matched_test(lp.d_check, org, "D_check", require_f_equal=False),
        "same_scaffold_D_fit": matched_test(lp.d_fit, org, "D_fit",
                                            require_same_scaffold=True),
        "same_scaffold_D_check": matched_test(lp.d_check, org, "D_check",
                                              require_same_scaffold=True),
    }
    # unmatched (descriptive) counterparts
    for pop, name in ((lp.d_fit, "D_fit"), (lp.d_check, "D_check")):
        nB = org["per_molecule"]["n_B"][pop]
        nE = org["per_molecule"]["n_E"][pop]
        t = pop[(nB == 1) & (nE >= 1)]
        c = pop[(nB == 1) & (nE == 0)]
        tests[f"unmatched_{name}"] = {
            "population": name, "restriction": "n_B == 1",
            "n_extended": int(t.size), "n_unextended": int(c.size),
            "mean_dlogD": float(lp.y[t].mean() - lp.y[c].mean()) if t.size and c.size else None,
            "note": "unmatched reference; size and scaffold composition differ",
        }

    # F-only increment inside a fixed B/E state
    f_increment = {}
    for pop, name in ((lp.d_fit, "D_fit"), (lp.d_check, "D_check")):
        H = org["per_molecule"]["H"]
        nB = org["per_molecule"]["n_B"]
        sel = pop[nB[pop] == 1]
        withF = sel[(H[sel, 3] > 0)]
        withoutF = sel[(H[sel, 0] > 0) | (H[sel, 2] > 0)]
        f_increment[name] = {"with_F_n": int(withF.size), "without_F_n": int(withoutF.size),
                             "mean_dlogD": (float(lp.y[withF].mean() - lp.y[withoutF].mean())
                                            if withF.size and withoutF.size else None),
                             "status": "DESCRIPTIVE_ONLY"}

    # n_B >= 2 described separately (never mixed into the main test)
    large = {}
    for pop, name in ((lp.d_fit, "D_fit"), (lp.d_check, "D_check")):
        nB = org["per_molecule"]["n_B"][pop]
        nE = org["per_molecule"]["n_E"][pop]
        sel = pop[nB >= 2]
        large[name] = {
            "n": int(sel.size),
            "n_extended": int(((nE >= 1))[np.isin(pop, sel)].sum()) if sel.size else 0,
            "mean_logD_all": float(lp.y[sel].mean()) if sel.size else None,
            "mean_logD_by_extended": {
                "extended": (float(lp.y[sel[nE[np.isin(pop, sel)] >= 1]].mean())
                             if int((nE[np.isin(pop, sel)] >= 1).sum()) else None),
                "unextended": (float(lp.y[sel[nE[np.isin(pop, sel)] == 0]].mean())
                               if int((nE[np.isin(pop, sel)] == 0).sum()) else None)},
        }

    payload = {
        "round_id": K.ROUND_ID,
        "environment": K.environment(),
        "organisation": {k: v for k, v in org.items()
                         if k not in ("per_molecule", "instance_records", "states")},
        "informativeness": info,
        "states_by_population": {
            "all": {st: int(org["states"][st].sum()) for st in STATES},
            "D_fit": {st: int(org["states"][st][lp.d_fit].sum()) for st in STATES},
            "D_check": {st: int(org["states"][st][lp.d_check].sum()) for st in STATES},
        },
        "description": {"D_fit": desc_fit, "D_check": desc_chk},
        "conditional": tests,
        "f_increment": f_increment,
        "nB_ge2_descriptive": large,
        "additive_contribution_summary": {
            sym: {"mean_over_support": float(contrib[sym][contrib[sym] != 0].mean())
                  if np.any(contrib[sym] != 0) else 0.0,
                  "support_n": int((contrib[sym] != 0).sum())}
            for sym in ("B", "E", "F")},
    }
    K.write_json(K.ANALYSIS / "instance_relations.json", payload)

    # conditional association table (separate machine-readable file)
    K.write_json(K.ANALYSIS / "conditional_associations.json", {
        "round_id": K.ROUND_ID,
        "main_comparison": "n_B == 1; extended (n_E>=1) vs unextended (n_E==0)",
        "tests": tests,
        "f_increment": f_increment,
        "state_definitions": K.FROZEN["instance_analysis"]["state_definition"],
        "instance_informativeness": info,
        "interpretation_guard": ("Conditional empirical association only, not a causal effect. "
                                 "D_check is INTERNAL_CHECK; the official Test split is unused."),
    })

    # summary print
    print("[phase1] n_B/n_E/n_F =", org["n_B"], org["n_E"], org["n_F"],
          "n_B_extended =", org["n_B_extended"], "incidence =", org["n_BE_incidence"])
    for k, v in tests.items():
        if "n_matched_pairs" in v:
            print(f"[phase1] {k}: {v['n_matched_pairs']} pairs, "
                  f"dlogD={v.get('mean_dlogD_extended_minus_unextended')}, "
                  f"ci={v.get('mean_dlogD_ci95_scaffold_pair_bootstrap')}, {v.get('status')}")


if __name__ == "__main__":
    main()
