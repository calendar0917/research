"""Phase D — six real structural cases, frozen before new-model errors are inspected.

Outputs
-------
analysis/case_selection.json
analysis/structural_cases.md
analysis/figures/tdss_case_*.png
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402


def h_pair(i: int, j: int) -> str:
    a, b = sorted((int(i), int(j)))
    return hashlib.sha256(f"{a}:{b}".encode()).hexdigest()


def select_cases() -> dict:
    X, _ = C.design_check(C.rows()["fit"])
    Xs = X[:, 2:].toarray().astype(np.float32)
    nn = C.nn_pairs(C.rows()["check"], Xs)
    mmp = C.mmp_pairs("check", C.rows()["check"])
    used: set[int] = set()
    chosen = []

    def take(cands, label, rule):
        for p in cands:
            i, j = int(p["i"]), int(p["j"])
            if i in used or j in used:
                continue
            used.add(i); used.add(j)
            chosen.append({"label": label, "rule": rule,
                           "i": i, "j": j, "dy": float(C.lipo().y[i] - C.lipo().y[j]),
                           "hash": h_pair(i, j), **{k: v for k, v in p.items() if k not in ("i", "j", "dy")}})
            return True
        return False

    small = sorted([p for p in nn["pairs"] if abs(p["dy"]) <= 0.25],
                   key=lambda p: (p["distance"], h_pair(p["i"], p["j"])))
    large = sorted([p for p in nn["pairs"] if abs(p["dy"]) > 2.0],
                   key=lambda p: (p["distance"], h_pair(p["i"], p["j"])))
    for k in range(2):
        take(small, f"nn_small_{k+1}", "count-neighbour, |dy|<=0.25, ascending distance then hash")
    for k in range(2):
        take(large, f"nn_large_{k+1}", "count-neighbour, |dy|>2, ascending distance then hash")
    mmp_pos = sorted([p for p in mmp["pairs"] if abs(p["dy"]) >= 0.5],
                     key=lambda p: h_pair(p["i"], p["j"]))
    mmp_neg = sorted([p for p in mmp["pairs"] if abs(p["dy"]) < 0.5],
                     key=lambda p: h_pair(p["i"], p["j"]))
    take(mmp_pos, "mmp_pos", "MMP pair, |dy|>=0.5, sha256(row-pair) order")
    take(mmp_neg, "mmp_neg", "MMP pair, |dy|<0.5, sha256(row-pair) order")
    return {"round_id": C.ROUND_ID, "n_cases": len(chosen),
            "selection_uses_new_model_errors": False,
            "frozen_at_estimate": "2026-11-29T15:12:00+08:00",
            "frozen_note": ("selection was written while only A-Q2/A-CONT/M-Q2/M-CONT were "
                            "complete and G-Q2 was still training; it uses D_check structure and "
                            "labels plus deterministic hashes only"),
            "pool": "D_check only; all nine new arms were fitted on D_fit",
            "rules": {"small": "NN |dy|<=0.25", "large": "NN |dy|>2.0",
                      "mmp": "SKR-v1 fixed D_check MMP pool"},
            "cases": chosen}


def mcs_smiles(smiles_i: str, smiles_j: str) -> dict:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS

    RDLogger.DisableLog("rdApp.*")
    mi, mj = Chem.MolFromSmiles(smiles_i), Chem.MolFromSmiles(smiles_j)
    if mi is None or mj is None:
        return {"smarts": None, "n_atoms": None}
    res = rdFMCS.FindMCS([mi, mj], timeout=10, matchValences=True)
    return {"smarts": res.smartsString, "n_atoms": int(res.numAtoms),
            "n_bonds": int(res.numBonds)}


def draw_case(k: int, i: int, j: int, lip):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Draw

        RDLogger.DisableLog("rdApp.*")
        mi, mj = Chem.MolFromSmiles(lip.smiles[i]), Chem.MolFromSmiles(lip.smiles[j])
        fn = C.FIGURES / f"tdss_case_{k:02d}.png"
        img = Draw.MolsToGridImage([mi, mj], molsPerRow=2, subImgSize=(420, 320),
                                   legends=[f"row {i}  y={lip.y[i]:.2f}", f"row {j}  y={lip.y[j]:.2f}"])
        img.save(fn)
        return C.rel(fn)
    except Exception as e:  # drawing is optional; SMILES/core text remains
        print(f"[case {k}] drawing unavailable: {e}", flush=True)
        return None


def cont_contrib(arm: str, i: int, j: int):
    import torch

    ck = torch.load(C.RUNS / arm / f"{arm}.pt", map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    p = sd["a"].shape[0]
    model = C.SK.AdditiveNN(np.zeros((p, C.SK.KNOTS), dtype=np.float32), np.ones(p, dtype=bool))
    model.load_state_dict(sd)
    X, _ = C.design_check(C.rows()["fit"])
    x = X.toarray().astype(np.float32)
    ci = C.add_contributions(model, x[i])
    cj = C.add_contributions(model, x[j])
    d = ci - cj
    labels = C.column_labels()
    sd_target = float(json.loads((C.RUNS / arm / f"{arm}.json").read_text())["target"]["std_d_fit"])
    order = np.argsort(-np.abs(d))[:10]
    top = [{"column": labels[int(c)], "delta_contribution_standardised": float(d[c]),
            "delta_contribution_original": float(d[c] * sd_target)} for c in order]
    return {"top": top, "sum_delta_original": float(d.sum() * sd_target),
            "closure_abs_error": None, "target_std": sd_target}


def main() -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    sel = select_cases()
    C.write_json(C.ANALYSIS / "case_selection.json", sel)
    lip = C.lipo()
    y = np.asarray(lip.y, dtype=np.float64)
    cnt = C.counts().toarray().astype(np.int64)
    labels = C.column_labels()
    keys = C.struct_keys()
    fam = C.struct_family()
    gran = C.struct_granularity()

    arms_best = {a: np.asarray(np.load(C.RUNS / a / f"{a}_predictions.npz")["pred_all_best"],
                               dtype=np.float64) for a in C.ARMS}
    lines = ["# Structural cases — TDSS-v0", "",
             "Selection was frozen from structure and labels only (`analysis/case_selection.json`), "
             "before any new-model error was inspected. All nine new arms were fitted on D_fit; "
             "these D_check molecules are held out for every new arm. Contributions are arithmetic "
             "decompositions of the additive CONT model, not chemical causal effects.", ""]
    for k, case in enumerate(sel["cases"], 1):
        i, j = int(case["i"]), int(case["j"])
        dy = float(y[i] - y[j])
        lines += [f"## Case {k} — {case['label']}", "",
                  f"- rule: {case['rule']}",
                  f"- rows: {i}, {j}; true ΔlogD = {dy:+.3f} (y = {y[i]:.3f}, {y[j]:.3f})",
                  f"- SMILES i: `{lip.smiles[i]}`",
                  f"- SMILES j: `{lip.smiles[j]}`"]
        if case["label"].startswith("mmp"):
            lines += [f"- MMP common core: `{case.get('core', '')}`",
                      f"- replacement i: `{case.get('a_frag', '')}`; replacement j: `{case.get('b_frag', '')}`"]
        else:
            ms = mcs_smiles(lip.smiles[i], lip.smiles[j])
            lines += [f"- maximum common substructure (descriptive): `{ms['smarts']}` "
                      f"({ms['n_atoms']} atoms)"]
        fn = draw_case(k, i, j, lip)
        if fn:
            lines += [f"- structure image: `{fn}`", ""]
        # count differences
        d = cnt[i] - cnt[j]
        order = np.argsort(-np.abs(d))[:8]
        lines += ["| structure column | family | granularity | count i | count j | Δcount |",
                  "|---|---|---|---:|---:|---:|"]
        for c in order:
            if d[c] == 0:
                continue
            lines.append(f"| `{keys[int(c)][:60]}` | {fam[int(c)]} | {gran[int(c)]} | "
                         f"{cnt[i, c]} | {cnt[j, c]} | {d[c]:+d} |")
        lines += [f"| total L1 count change | | | | | {int(np.abs(d).sum())} |", ""]
        if int(np.abs(d).sum()) == 0:
            lines += ["**Count collision:** the 1527-column CHECK count vector is identical for the two "
                      "molecules; ADD and MLP therefore cannot represent any difference, while GINE still "
                      "sees the raw attributed graph. This is the representation limit measured by SRSR-v0.", ""]
        # predictions
        lines += ["| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |",
                  "|---|---:|---|---|"]
        for famname, c_arm, q2_arm, q4_arm in (("ADD", "A-CONT", "A-Q2", "A-Q4"),
                                               ("MLP", "M-CONT", "M-Q2", "M-Q4"),
                                               ("GINE", "G-CONT", "G-Q2", "G-Q4")):
            pc = arms_best[c_arm]
            p2 = arms_best[q2_arm]
            p4 = arms_best[q4_arm]
            dc = float(pc[i] - pc[j])
            d2 = float(p2[i] - p2[j])
            d4 = float(p4[i] - p4[j])
            o2 = "correct" if np.sign(d2) == np.sign(dy) else "wrong"
            o4 = "correct" if np.sign(d4) == np.sign(dy) else "wrong"
            lines.append(f"| {famname} | {dc:+.3f} | {d2:+.3f} ({o2}) | {d4:+.3f} ({o4}) |")
        lines += ["", "Q2/Q4 interval prediction (nearest representative):", "",
                  "| model | true Q2 | pred Q2 | true Q4 | pred Q4 |",
                  "|---|---|---|---|---|"]
        b2, b4 = C.target_bins()
        for famname, q2_arm, q4_arm in (("ADD", "A-Q2", "A-Q4"), ("MLP", "M-Q2", "M-Q4"),
                                        ("GINE", "G-Q2", "G-Q4")):
            p2 = arms_best[q2_arm]
            p4 = arms_best[q4_arm]
            def nearest(rep, val):
                return int(np.argmin(np.abs(rep - val)))
            lines.append(f"| {famname} | {int(b2[i])} / {int(b2[j])} | "
                         f"{nearest(C.REPS_Q2, p2[i])} / {nearest(C.REPS_Q2, p2[j])} | "
                         f"{int(b4[i])} / {int(b4[j])} | "
                         f"{nearest(C.REPS_Q4, p4[i])} / {nearest(C.REPS_Q4, p4[j])} |")
        lines += [""]
        # ADD closure
        cc = cont_contrib("A-CONT", i, j)
        pred_delta = float(arms_best["A-CONT"][i] - arms_best["A-CONT"][j])
        cc["closure_abs_error"] = float(abs(cc["sum_delta_original"] - pred_delta))
        lines += ["ADD-CONT contribution closure (top |Δ| columns):", "",
                  "| column | family | granularity | Δcontribution (original units) |",
                  "|---|---|---|---:|"]
        nz = [t for t in cc["top"] if abs(t["delta_contribution_original"]) > 1e-12]
        if not nz:
            lines.append("| (no non-zero count or contribution difference) | | | 0 |")
        for t in nz:
            idx = labels.index(t["column"]) - 2
            famv = fam[idx] if idx >= 0 else "size"
            granv = gran[idx] if idx >= 0 else "SIZE"
            lines.append(f"| `{t['column'][:60]}` | {famv} | {granv} | "
                         f"{t['delta_contribution_original']:+.5f} |")
        lines += [f"| **sum** | | | **{cc['sum_delta_original']:+.5f}** |",
                  f"| observed CONT Δpred | | | {pred_delta:+.5f} |",
                  f"| closure abs error | | | {cc['closure_abs_error']:.2e} |", ""]
    (C.ANALYSIS / "structural_cases.md").write_text("\n".join(lines) + "\n")
    print(f"cases: {len(sel['cases'])}; wrote structural_cases.md", flush=True)


if __name__ == "__main__":
    main()
