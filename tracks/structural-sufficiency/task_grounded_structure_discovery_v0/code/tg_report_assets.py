"""Build the human-readable structure/case tables used by REPORT.md.

Reads the frozen selection, Dev per-type table and cases; fetches SMILES and one
exact occurrence (atom indices) from the isolated Train cache.  No label and no
official Valid/Test access is needed here (Fit/Dev labels are already in the
frozen artifacts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import tg_common as C

TYPES = [1020, 1189, 1098, 449, 5154, 438, 1061, 5158]


def _smiles_map() -> dict[int, str]:
    got = C.SC.load_isolated("train", ["row_ids_train", "raw_train_smiles"])
    return {int(r): str(s) for r, s in zip(got["row_ids_train"].tolist(),
                                           got["raw_train_smiles"].tolist())}


def _raw_occurrence(row_id: int, type_key: str) -> dict[str, Any] | None:
    keys = ["row_ids_train", "raw_train_atom_ptr", "raw_train_edge_ptr",
            "raw_train_atom_class", "raw_train_atom_charge", "raw_train_atom_h",
            "raw_train_edge_u", "raw_train_edge_v", "raw_train_edge_class"]
    got = C.SC.load_isolated("train", keys)
    rows = np.asarray(got["row_ids_train"], np.int64)
    pos = int(np.flatnonzero(rows == int(row_id))[0])
    ap = np.asarray(got["raw_train_atom_ptr"], np.int64)
    ep = np.asarray(got["raw_train_edge_ptr"], np.int64)
    a0, a1 = int(ap[pos]), int(ap[pos + 1])
    e0, e1 = int(ep[pos]), int(ep[pos + 1])
    n = a1 - a0
    cls = np.asarray(got["raw_train_atom_class"], np.int64)[a0:a1]
    chg = np.asarray(got["raw_train_atom_charge"], np.int64)[a0:a1]
    h = np.asarray(got["raw_train_atom_h"], np.int64)[a0:a1]
    labels = C.SC.G.encode_node_label(cls, chg, h) if hasattr(C.SC, "G") else None
    # encode directly (srr_graph is already imported by tg_common as C.E's sibling)
    import srr_graph as G
    labels = G.encode_node_label(cls, chg, h)
    u = np.asarray(got["raw_train_edge_u"], np.int64)[e0:e1]
    v = np.asarray(got["raw_train_edge_v"], np.int64)[e0:e1]
    bc = np.asarray(got["raw_train_edge_class"], np.int64)[e0:e1]
    nbr: list[list[int]] = [[] for _ in range(n)]
    adj = np.zeros((n, n), np.uint8)
    for x, y, b in zip(u.tolist(), v.tolist(), bc.tolist()):
        nbr[x].append(y)
        nbr[y].append(x)
        adj[x, y] = adj[y, x] = b + 1
    k, node_code, edge_code = [int(z) for z in type_key.split(":")]
    subsets = C.E.connected_subsets(nbr, k, n)
    if subsets.size == 0:
        return None
    can = C.E.canonicalize(subsets, labels, adj, k)
    hit = np.flatnonzero((can["node_code"] == node_code) & (can["edge_code"] == edge_code))
    if hit.size == 0:
        return None
    atoms = subsets[int(hit[0])].tolist()
    atom_info = []
    for a in atoms:
        atom_info.append({"atom_index": int(a), "class": int(cls[a]),
                          "charge_bucket": int(chg[a]), "h_bucket": int(h[a])})
    bonds = []
    for i in range(k):
        for j in range(i + 1, k):
            if adj[atoms[i], atoms[j]] > 0:
                bonds.append({"i": i, "j": j, "class": int(adj[atoms[i], atoms[j]] - 1)})
    return {"atoms": atom_info, "bonds": bonds, "molecule_atom_count": int(n)}


def _fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def main() -> None:
    root = C.ANALYSIS
    sel_d0 = json.load(open(root / "selection_D0.json"))
    sel_d1 = json.load(open(root / "selection_D1.json"))
    per_d0 = {e["type_id"]: e for e in json.load(open(root / "per_type_D0.json"))["entries"]}
    per_d1 = {e["type_id"]: e for e in json.load(open(root / "per_type_D1.json"))["entries"]}
    cases_d0 = json.load(open(root / "cases_D0.json"))["cases"]
    smiles = _smiles_map()
    v0 = json.load(open(root / "validation_D0.json"))
    v1 = json.load(open(root / "validation_D1.json"))
    s2 = {sp: json.load(open(root / f"stage2_{sp}.json")) for sp in ("D0", "D1")}

    lines: list[str] = []
    lines.append("# Selected real structures — D0 cases\n")
    lines.append("The structure is the exact unrooted 1–5 node attributed graph of the "
                 "ALL dictionary; atoms are listed by canonical slot.  Bond class 0/1/2/3/4 "
                 "= single/double/triple/aromatic/unknown.  `charge_bucket` 0..4 = formal "
                 "charge −2..+2 (5 = unknown); `h_bucket` 0..4 = H count, 5 = 4+/unknown. "
                 "Occurrence atom indices are molecule-local and come from the exact "
                 "canonical match in the isolated Train graph.")
    lines.append("")
    lines.append("## D0 selection summary\n")
    lines.append("| rank | type | k | Fit DF | scaffold DF | occurrences | OOF mol mean | OOF scaffold mean | OOF trimmed | fold means | score | Dev n | Dev mean | Dev positive |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for i, e in enumerate(sel_d0["discovered"], start=1):
        p = per_d0[e["type_id"]]
        lines.append(f"| {i} | `{e['type_key']}` | {e['k']} | {e['df']} | {e['scaffold_df']} | "
                     f"{e['occurrences']} | {_fmt(e['mol_mean_contribution'])} | "
                     f"{_fmt(e['scaffold_mean_contribution'])} | "
                     f"{_fmt(e['trimmed_scaffold_mean_contribution'])} | "
                     f"{[round(x,3) for x in e['fold_means']]} | {_fmt(e['score'])} | "
                     f"{p['n_dev_molecules']} | {_fmt(p['dev_mol_mean_contribution'])} | "
                     f"{p['dev_positive_fraction']:.2f} |")
    lines.append("")
    lines.append("## Detailed cases\n")
    for t in TYPES:
        e = next(x for x in sel_d0["discovered"] if x["type_id"] == t)
        p = per_d0[t]
        lines.append(f"### type {t} — `{e['type_key']}`\n")
        lines.append(f"Fit support: DF **{e['df']}** molecules, **{e['scaffold_df']}** scaffolds, "
                     f"**{e['occurrences']}** occurrences, {e['role_count']} rooted roles; "
                     f"role ids {[int(r) for r in C.type_roles('D0')[t]]}.  OOF contribution: molecule mean "
                     f"**{_fmt(e['mol_mean_contribution'])}**, scaffold mean "
                     f"**{_fmt(e['scaffold_mean_contribution'])}**, trimmed scaffold mean "
                     f"**{_fmt(e['trimmed_scaffold_mean_contribution'])}**, folds "
                     f"{[round(x,3) for x in e['fold_means']]}, score **{_fmt(e['score'])}**.  "
                     f"Dev: {p['n_dev_molecules']} molecules "
                     f"({p['dev_coverage']*100:.1f}% coverage), mean contribution "
                     f"**{_fmt(p['dev_mol_mean_contribution'])}**, positive fraction "
                     f"{p['dev_positive_fraction']:.2f}.\n")
        lines.append("| slot | element | aromatic | formal charge | H bucket | class |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for i, a in enumerate(e["structure"]["atoms"]):
            lines.append(f"| {i} | {a['element']} | {a['aromatic']} | {a['formal_charge']} | "
                         f"{a['h_bucket']} | {a['class']} |")
        lines.append("")
        lines.append("| bond | type |")
        lines.append("|---|---|")
        for b in e["structure"]["bonds"]:
            lines.append(f"| {b['i']}–{b['j']} | {b['name']} ({b['class']}) |")
        lines.append("")
        cs = cases_d0.get(str(t), {"examples": []})
        seen: set[int] = set()
        unique = []
        for x in cs["examples"]:
            if int(x["row_id"]) in seen:
                continue
            seen.add(int(x["row_id"]))
            unique.append(x)
        successes = sorted((x for x in unique if x["success"]),
                           key=lambda x: -float(x["contribution"]))[:3]
        failures = sorted((x for x in unique if not x["success"]),
                          key=lambda x: float(x["contribution"]))[:3]
        lines.append("| outcome | row_id | molecule SMILES | y | pred full | pred masked | delta pred | contribution | exact occurrence atoms |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---|")
        for outcome, group in (("success", successes), ("failure", failures)):
            for x in group:
                occ = _raw_occurrence(int(x["row_id"]), e["type_key"])
                occ_txt = "" if occ is None else str([a["atom_index"] for a in occ["atoms"]])
                smi = smiles.get(int(x["row_id"]), "")
                if len(smi) > 80:
                    smi = smi[:77] + "..."
                lines.append(f"| {outcome} | {x['row_id']} | `{smi}` | {_fmt(x['y'],3)} | "
                             f"{_fmt(x['pred_full'],4)} | {_fmt(x['pred_masked'],4)} | "
                             f"{_fmt(x['delta_pred'],4)} | {_fmt(x['contribution'],4)} | {occ_txt} |")
        lines.append("")
    lines.append("## D0 / D1 Dev validation\n")
    lines.append("| split | arm | RMSE | delta vs FULL | changed molecules | roles removed | harm_disc | discovery_gain |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sp, v in (("D0", v0), ("D1", v1)):
        for arm, a in v["arms"].items():
            lines.append(f"| {sp} | {arm} | {_fmt(a['rmse'])} | {_fmt(a['delta_vs_full'])} | "
                         f"{a['coverage']['changed_molecules']} | {a['coverage']['roles_removed']} | "
                         f"{_fmt(v['gate']['harm_disc'])} | {_fmt(v['gate']['discovery_gain'])} |")
    lines.append("")
    lines.append("## Stage 2 (D0 gate failed; D1 is out-of-protocol)\n")
    lines.append("| split | arm | roles | best Dev RMSE | best epoch |")
    lines.append("|---|---|---:|---:|---:|")
    for sp in ("D0", "D1"):
        for arm, a in s2[sp]["arms"].items():
            lines.append(f"| {sp} | {arm} | {a['role_count']} | {_fmt(a['best_dev_rmse'])} | {a['best_epoch']} |")
    lines.append("")
    lines.append("## D1 selected types\n")
    lines.append("| rank | type | k | DF | scaffold DF | occurrences | score | Dev n | Dev mean |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for i, e in enumerate(sel_d1["discovered"], start=1):
        p = per_d1[e["type_id"]]
        lines.append(f"| {i} | `{e['type_key']}` | {e['k']} | {e['df']} | {e['scaffold_df']} | "
                     f"{e['occurrences']} | {_fmt(e['score'])} | {p['n_dev_molecules']} | "
                     f"{_fmt(p['dev_mol_mean_contribution'])} |")
    lines.append("")
    (root / "structures_selected.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {root / 'structures_selected.md'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
