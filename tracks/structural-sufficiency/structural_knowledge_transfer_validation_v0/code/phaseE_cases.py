"""Phase G — three structural cases, selected by structure and support only.

The selection rule is deterministic and was fixed in the protocol before any new model
error was inspected:

1. strongest COLD recipient (the fold with the most COLD types present in fold-val) with a
   sufficiently supported donor in the same coarse family;
2. a RARE recipient (D_fit support 1..5) in a family with a strongly supported donor;
3. a same-parent pair with many donors and the largest number of differing non-coarse
   attribute fields at an exactly matching masked position (fine-grained relation).

Only the model contributions are reported; they are not chemical causal effects.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402

ELEM = {1: "H", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg",
        13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca", 33: "As", 34: "Se",
        35: "Br", 52: "Te", 53: "I", 30: "Zn", 26: "Fe", 29: "Cu", 24: "Cr", 25: "Mn"}
HYB = {0: "sp", 1: "sp2", 2: "sp3", 3: "sp3d", 4: "sp3d2", 5: "?"}
BOND = {0: "SINGLE", 1: "DOUBLE", 2: "TRIPLE", 3: "AROM", 4: "misc"}
ATOM_FIELDS = K.FROZEN["structures"]["atom_fields"]["names"]
BOND_FIELDS = K.FROZEN["structures"]["bond_fields"]["names"]


def node_label(a) -> str:
    a = [int(x) for x in a]
    z = ELEM.get(a[0] + 1, f"Z{a[0] + 1}")
    chg = a[3] - 5
    out = z
    if a[7]:
        out += "ar"
    if a[8]:
        out += "R"
    out += HYB.get(a[6], f"h{a[6]}")
    if a[4]:
        out += f"H{a[4]}"
    if chg:
        out += f"{chg:+d}"
    if a[1]:
        out += f"chi{a[1]}"
    if a[5]:
        out += f"rad{a[5]}"
    out += f"deg{a[2]}"
    return out


def bond_label(b) -> str:
    b = [int(x) for x in b]
    out = BOND.get(b[0], f"B{b[0]}")
    if b[1]:
        out += f"/st{b[1]}"
    if b[2]:
        out += "/cj"
    return out


def graph_text(S, s: int) -> dict:
    attrs = S.attrs(s)
    edges = S.edges(s)
    return {
        "atoms": [node_label(a) for a in attrs],
        "bonds": [f"{i}-{j}:{bond_label(e)}" for i, j, e in edges],
        "node_attributes": [[int(x) for x in a] for a in attrs],
        "bond_attributes": [[int(x) for x in e] for _, _, e in edges],
        "n_nodes": int(attrs.shape[0]), "n_edges": len(edges),
    }


def coarse_text(S, s: int) -> dict:
    key = S.coarse_keys[int(S.parent[s])]
    nodes, edges = key
    atoms = ["".join([ELEM.get(int(n[0]) + 1, f"Z{int(n[0]) + 1}"),
                      "ar" if int(n[2]) else "",
                      f"{int(n[1]):+d}" if int(n[1]) else ""]) for n in nodes]
    bonds = [f"{int(i)}-{int(j)}:{BOND.get(int(e[0]), int(e[0]))}" for i, j, e in edges]
    return {"atoms": atoms, "bonds": bonds, "n_nodes": len(nodes), "n_edges": len(edges)}


def masked_descriptors_of(S, s: int) -> list[tuple[int, int, str]]:
    attrs = S.attrs(s)
    edges = S.edges(s)
    out = []
    for v in range(attrs.shape[0]):
        a2 = attrs.copy()
        a2[v, list(K.NONCOARSE_ATOM_COLS)] = K.MASK_ATOM
        out.append((0, v, repr(K.canon_key(a2, edges))))
    for e_i in range(len(edges)):
        e2 = list(edges)
        i, j, battr = edges[e_i]
        b2 = list(battr)
        for c in K.NONCOARSE_BOND_COLS:
            b2[c] = K.MASK_BOND
        e2[e_i] = (i, j, tuple(b2))
        out.append((1, e_i, repr(K.canon_key(attrs, e2))))
    return out


def function_curve(S, gb, beta: np.ndarray, s: int, xs: np.ndarray) -> np.ndarray:
    g = int(S.topo_id[s])
    G = gb[g]
    out = np.zeros_like(xs)
    for k in range(min(G.n_basis(), beta.shape[1])):
        out += G.vec(xs, k) * float(beta[s, k])
    return out


def main() -> None:
    t0 = time.perf_counter()
    S = K.structures()
    R = K.rows()
    fit, fold = R["fit"], R["fold"]
    chk, valid = R["check"], R["valid"]
    T = np.load(K.RUNS / "targets.npz")
    sols = np.load(K.RUNS / "solutions.npz")
    P = np.load(K.RUNS / "predictions.npz")
    FS = np.load(K.RUNS / "full_support.npz")
    sf = np.load(K.RUNS / "support_and_folds.npz")
    meta = json.loads((K.RUNS / "model_meta.json").read_text())
    selected = {tuple(k.split("|")): int(v) for k, v in meta["selected_df"].items()}
    sem = K.semantics()
    Sreal = sem["S"]
    Xn = K.X()
    Xc = K.A.X_counts()
    y = T["cont"]
    h_fit = FS["h_full"]
    fam = defaultdict(list)
    for s in range(K.N_FULL):
        fam[int(S.parent[s])].append(s)
    present_fit = np.asarray(Xc[fit][:, K.N_COARSE:] > 0, dtype=bool)

    # ---------------- candidate descriptors for the fine-grained case (structure only)
    desc_vocab: dict[str, int] = {}
    per: list[list[tuple[int, int, int]]] = []
    for s in range(K.N_FULL):
        loc = []
        for ty, pos, key in masked_descriptors_of(S, s):
            d = desc_vocab.setdefault(key, len(desc_vocab))
            loc.append((ty, pos, d))
        per.append(loc)
    by_desc = defaultdict(list)
    for s in range(K.N_FULL):
        for ty, pos, d in per[s]:
            by_desc[d].append((s, ty, pos))
    best3 = None
    for d, members in by_desc.items():
        if len(members) < 2:
            continue
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                s, ty, ps = members[a]
                t, _, pt = members[b]
                if s == t or S.parent[s] != S.parent[t] or len(fam[int(S.parent[s])]) < 10:
                    continue
                if ty == 0:
                    diff = int(np.sum(S.attrs(s)[ps][list(K.NONCOARSE_ATOM_COLS)] !=
                                      S.attrs(t)[pt][list(K.NONCOARSE_ATOM_COLS)]))
                else:
                    diff = int(np.sum(np.asarray(S.edges(s)[ps][2])[list(K.NONCOARSE_BOND_COLS)] !=
                                      np.asarray(S.edges(t)[pt][2])[list(K.NONCOARSE_BOND_COLS)]))
                donors = sum(1 for u in fam[int(S.parent[s])] if h_fit[u] > 5)
                score = (diff, len(fam[int(S.parent[s])]), donors, float(Sreal[s, t]))
                if best3 is None or score > best3[0]:
                    best3 = (score, int(s), int(t), int(ty), int(ps), int(pt), int(d))

    # ---------------- case 1: COLD
    cold_counts = {}
    for f in (0, 1, 2):
        h = sf[f"h_full_fold{f}"]
        va = fit[fold == f]
        present = np.asarray(Xc[va][:, K.N_COARSE:] > 0, dtype=bool)
        cold = np.nonzero((h == 0) & present.any(axis=0))[0]
        cold_counts[f] = cold
    f1 = max(cold_counts, key=lambda f: (cold_counts[f].size, int(np.sum(
        np.asarray(Xc[fit[fold == f]][:, K.N_COARSE:] > 0, dtype=bool)[:, cold_counts[f]]))))
    h1 = sf[f"h_full_fold{f1}"]
    va1 = fit[fold == f1]
    present1 = np.asarray(Xc[va1][:, K.N_COARSE:] > 0, dtype=bool)
    cold1 = cold_counts[f1]
    rec1 = int(max(cold1, key=lambda s: (int(present1[:, s].sum()), -s)))
    donor1 = int(max([u for u in fam[int(S.parent[rec1])] if h1[u] > 0],
                     key=lambda u: (float(Sreal[rec1, u]), int(h1[u]), -u)))

    # ---------------- case 2: RARE with a strong donor
    present_check = np.asarray(Xc[chk][:, K.N_COARSE:] > 0, dtype=bool).any(axis=0)
    present_valid = np.asarray(Xc[valid][:, K.N_COARSE:] > 0, dtype=bool).any(axis=0)
    best2 = None
    for require in (present_check, present_check | present_valid):
        if best2 is not None:
            break
        for s in range(K.N_FULL):
            if not (1 <= h_fit[s] <= 5) or not require[s]:
                continue
            cand = [u for u in fam[int(S.parent[s])] if h_fit[u] >= 20 and Sreal[s, u] > 0]
            if not cand:
                continue
            d = int(max(cand, key=lambda u: (int(h_fit[u]), float(Sreal[s, u]), -u)))
            n_check = int(np.asarray(Xc[chk][:, K.N_COARSE + s] > 0).ravel().sum())
            score = (min(n_check, 5), len(fam[int(S.parent[s])]), float(Sreal[s, d]),
                     -int(h_fit[s]), -s)
            if best2 is None or score > best2[0]:
                best2 = (score, int(s), d)
    rec2, donor2 = int(best2[1]), int(best2[2])

    # ---------------- case 3
    (score3, s3a, s3b, ty3, pos3a, pos3b, d3) = best3
    donor3, rec3 = (s3a, s3b) if h_fit[s3a] >= h_fit[s3b] else (s3b, s3a)

    # ---------------- model contributions
    gb_full = K.build_group_basis(Xn, fit)
    gb_fold = {f: K.build_group_basis(Xn, fit[fold != f]) for f in (0, 1, 2)}

    def beta_of(scope: str) -> dict[str, np.ndarray]:
        out = {}
        for arm in K.ARMS:
            if scope == "full":
                key = f"beta|full|{arm}|CONT|df600"
                if key not in sols:
                    key = f"beta|full|{arm}|CONT|df{selected[(arm, 'CONT')]}"
            else:
                key = f"beta|fold{f1}|{arm}|CONT|df600"
            out[arm] = sols[key]
        return out

    beta_full = beta_of("full")
    beta_fold = beta_of("fold")

    def observed_values(rows_sel: np.ndarray, s: int) -> np.ndarray:
        v = Xn[np.ix_(rows_sel, [K.BASE + s])].ravel()
        return np.sort(v[v > 0])

    def case_block(name: str, recipient: int, donor: int, fold_scope: int | None,
                   note: str) -> dict:
        if fold_scope is None:
            rows_ref = fit
            gb = gb_full
            betas = beta_full
            eval_rows = chk
            preds = {a: P[f"full|{a}|CONT"] for a in K.ARMS}
            support = h_fit
        else:
            rows_ref = fit[fold != fold_scope]
            gb = gb_fold[fold_scope]
            betas = beta_fold
            eval_rows = fit[fold == fold_scope]
            preds = {a: P[f"oof|{a}|CONT|df600"] for a in K.ARMS}
            support = sf[f"h_full_fold{fold_scope}"]
        carry = np.asarray(Xc[eval_rows][:, K.N_COARSE + recipient] > 0).ravel()
        rows_c = eval_rows[carry]
        x_rec = Xn[np.ix_(eval_rows, [K.BASE + recipient])].ravel()
        x_don = Xn[np.ix_(rows_ref, [K.BASE + donor])].ravel()
        v_rec = np.sort(x_rec[x_rec > 0])
        v_don = np.sort(x_don[x_don > 0])
        parts = [np.zeros(1)]
        for v in (v_rec, v_don):
            if v.size:
                parts.append(np.quantile(v, np.linspace(0, 1, 7)))
        vmax = max([float(v.max()) for v in (v_rec, v_don) if v.size] or [1.0])
        parts.append(np.linspace(0.0, vmax * 1.05, 9))
        grid = np.unique(np.concatenate(parts))
        grid = grid[grid <= vmax * 1.05]
        funcs = {a: function_curve(S, gb, betas[a], recipient, grid) for a in K.ARMS}
        out = {
            "name": name, "note": note,
            "recipient": int(recipient), "donor": int(donor),
            "topology_group": S.topo_names[int(S.topo_id[recipient])],
            "coarse_parent": int(S.parent[recipient]),
            "same_parent": bool(S.parent[recipient] == S.parent[donor]),
            "S_real": float(Sreal[recipient, donor]),
            "P": float(sem["P"][recipient, donor]), "M": float(sem["M"][recipient, donor]),
            "h_recipient": int(support[recipient]), "h_donor": int(support[donor]),
            "recipient_graph": graph_text(S, recipient),
            "donor_graph": graph_text(S, donor),
            "coarse_parent_text": coarse_text(S, recipient),
            "recipient_values": {"n": int(v_rec.size), "min": float(v_rec.min()) if v_rec.size else 0.0,
                                 "median": float(np.median(v_rec)) if v_rec.size else 0.0,
                                 "max": float(v_rec.max()) if v_rec.size else 0.0},
            "donor_values": {"n": int(v_don.size), "min": float(v_don.min()) if v_don.size else 0.0,
                             "median": float(np.median(v_don)) if v_don.size else 0.0,
                             "max": float(v_don.max()) if v_don.size else 0.0},
            "grid": grid.tolist(), "functions": {a: funcs[a].tolist() for a in K.ARMS},
            "heldout": {"n_molecules": int(rows_c.size),
                        "n_scaffolds": int(np.unique(K.A.scaffolds()[rows_c]).size),
                        "x_range": [float(x_rec[carry].min()), float(x_rec[carry].max())]
                        if rows_c.size else None,
                        "by_arm": {}},
        }
        if rows_c.size:
            fv = {a: function_curve(S, gb, betas[a], recipient, x_rec[carry]) for a in K.ARMS}
            for a in K.ARMS:
                pf = preds[a][rows_c]
                pm = pf - fv[a]
                e_full = pf - y[rows_c]
                e_mask = pm - y[rows_c]
                out["heldout"]["by_arm"][a] = {
                    "contribution_mean": float(fv[a].mean()),
                    "contribution_abs_mean": float(np.abs(fv[a]).mean()),
                    "rmse_with": float(np.sqrt(np.mean(e_full ** 2))),
                    "rmse_without": float(np.sqrt(np.mean(e_mask ** 2))),
                    "rmse_change": float(np.sqrt(np.mean(e_full ** 2)) - np.sqrt(np.mean(e_mask ** 2))),
                    "gain_mean": float(np.mean(e_mask ** 2 - e_full ** 2)),
                }
        if fold_scope is not None:
            out["fold"] = int(fold_scope)
            out["scope"] = f"fold-{fold_scope} model (COLD recipient has h=0 on its training rows)"
        else:
            out["scope"] = "full D_fit model (RARE recipient)"
        return out

    cases = [
        case_block("Case 1 — COLD recipient with a supported family donor", rec1, donor1, f1,
                   "recipient has zero fold-training scaffold support and is present in fold-val; "
                   "the donor is the most semantically similar strongly supported family member"),
        case_block("Case 2 — RARE recipient with a strongly supported donor", rec2, donor2, None,
                   "recipient has D_fit support 1..5 scaffolds; the donor has >=20"),
        case_block("Case 3 — many donors, clear fine-grained attribute difference", rec3, donor3, None,
                   "same coarse parent, many donors in the family, largest number of differing "
                   "non-coarse attribute fields at an exactly matching masked position"),
    ]

    lines = ["# Structural cases — model contributions, not causal chemical effects", "",
             "Selection was deterministic and based only on structure and support "
             "(`PROTOCOL.md` §8). Function values are the model's own additive contribution "
             "`f_s(x)` in original logD units, shown over NORM input values that actually occur. "
             "The recipient's held-out contribution is removed without refitting.", ""]
    for c in cases:
        lines += [f"## {c['name']}", "", c["note"], "",
                  f"* topology group `{c['topology_group']}`, COARSE parent {c['coarse_parent']}, "
                  f"same parent: {c['same_parent']}",
                  f"* semantic similarity S_REAL = {c['S_real']:.3f} (P = {c['P']:.3f}, M = {c['M']:.3f})",
                  f"* support h: donor {c['h_donor']}, recipient {c['h_recipient']}"
                  + (f", fold {c['fold']}" if "fold" in c else ""),
                  "", f"**Donor graph** ({c['donor_graph']['n_nodes']} nodes, "
                  f"{c['donor_graph']['n_edges']} edges): "
                  + "; ".join(c["donor_graph"]["atoms"])
                  + " | bonds: " + ", ".join(c["donor_graph"]["bonds"]),
                  "", f"**Recipient graph** ({c['recipient_graph']['n_nodes']} nodes, "
                  f"{c['recipient_graph']['n_edges']} edges): "
                  + "; ".join(c["recipient_graph"]["atoms"])
                  + " | bonds: " + ", ".join(c["recipient_graph"]["bonds"]),
                  "", f"**Shared COARSE parent**: " + "; ".join(c["coarse_parent_text"]["atoms"])
                  + " | bonds: " + ", ".join(c["coarse_parent_text"]["bonds"]),
                  "", f"* donor observed NORM range: {c['donor_values']['min']:.4f} … "
                  f"{c['donor_values']['max']:.4f} (n={c['donor_values']['n']}, "
                  f"median {c['donor_values']['median']:.4f})",
                  f"* recipient observed NORM range: {c['recipient_values']['min']:.4f} … "
                  f"{c['recipient_values']['max']:.4f} (n={c['recipient_values']['n']}, "
                  f"median {c['recipient_values']['median']:.4f})",
                  "",
                  "| NORM x | " + " | ".join(K.ARMS) + " |",
                  "|---:|" + "---:|" * len(K.ARMS)]
        for j, x in enumerate(c["grid"]):
            lines.append(f"| {x:.4f} | " + " | ".join(f"{c['functions'][a][j]:+.4f}" for a in K.ARMS) + " |")
        lines += ["", f"Held-out molecules carrying the recipient: {c['heldout']['n_molecules']} "
                  f"({c['heldout']['n_scaffolds']} scaffolds), observed NORM range "
                  f"{c['heldout']['x_range']}.", "",
                  "| arm | mean contribution | |contribution| | RMSE with | RMSE without | change | gain/molecule |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for a, r in c["heldout"]["by_arm"].items():
            lines.append(f"| {a} | {r['contribution_mean']:+.4f} | {r['contribution_abs_mean']:.4f} | "
                         f"{r['rmse_with']:.4f} | {r['rmse_without']:.4f} | {r['rmse_change']:+.4f} | "
                         f"{r['gain_mean']:+.4f} |")
        lines += [""]

    if best3 is not None:
        s3, t3 = s3a, s3b
        attrs_s = S.attrs(s3)
        attrs_t = S.attrs(t3)
        if ty3 == 0:
            d_s = attrs_s[pos3a]
            d_t = attrs_t[pos3b]
            fields = [ATOM_FIELDS[c] for c in K.NONCOARSE_ATOM_COLS]
            vs = [int(d_s[c]) for c in K.NONCOARSE_ATOM_COLS]
            vt = [int(d_t[c]) for c in K.NONCOARSE_ATOM_COLS]
        else:
            d_s = S.edges(s3)[pos3a][2]
            d_t = S.edges(t3)[pos3b][2]
            fields = [BOND_FIELDS[c] for c in K.NONCOARSE_BOND_COLS]
            vs = [int(d_s[c]) for c in K.NONCOARSE_BOND_COLS]
            vt = [int(d_t[c]) for c in K.NONCOARSE_BOND_COLS]
        lines += ["### Case 3 — the exact local attribute difference", "",
                  "The two structures share one masked canonical graph, so they differ only at the "
                  "masked position:", "",
                  "| field | structure " + str(s3a) + " | structure " + str(s3b) + " |", "|---|---:|---:|"]
        for fname, a, b in zip(fields, vs, vt):
            lines.append(f"| {fname} | {a} | {b} |")
        lines += ["", f"Matched masked descriptor (type {'atom' if ty3 == 0 else 'bond'}): "
                  f"`{list(desc_vocab.keys())[d3][:160]}…`", ""]

    (K.ANALYSIS / "structural_cases.md").write_text("\n".join(lines) + "\n")
    K.write_json(K.ANALYSIS / "structural_cases.json", {
        "selection_rule": "deterministic, structure/support only (see PROTOCOL §8)",
        "cases": cases,
        "case3_attribute_difference": ({"fields": fields, "s": vs, "t": vt, "masked_type": int(ty3),
                                        "masked_positions": [int(pos3a), int(pos3b)],
                                        "pair": [int(s3a), int(s3b)]} if best3 else None),
        "wall_clock_seconds": time.perf_counter() - t0,
    })
    print(json.dumps({"case1": [rec1, donor1, int(f1)], "case2": [rec2, donor2],
                      "case3": [int(rec3), int(donor3)], "case3_score": score3},
                     default=int))
    print(f"cases written ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
