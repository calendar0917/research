"""Figures + the human-readable structural cases (no new analysis, only rendering)."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

import srs_common as S

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

T0 = time.time()
ORG = S.read_json(S.ANALYSIS / "organisation_recovery.json")
COL = S.read_json(S.ANALYSIS / "count_collisions.json")
COST = S.read_json(S.ANALYSIS / "representation_costs.json")


def fig1() -> None:
    rels = [r["relation"] for r in ORG["relations"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    k2 = [r["populations"]["ALL4200"]["K2"] for r in ORG["relations"]]
    k2k = [r["populations"]["ALL4200"]["K2_known"] for r in ORG["relations"]]
    x = np.arange(len(rels))
    ax.bar(x, k2k, color="#3b7dd8", label="K2 recovered from in-vocabulary union types")
    ax.bar(x, np.array(k2) - np.array(k2k), bottom=k2k, color="#d8563b",
           label="K2 not recoverable (union type missing)")
    ax.set_xticks(x)
    ax.set_xticklabels([r.split("_")[0] for r in rels], rotation=0)
    ax.set_ylabel("pair coincidences K2 = sum_s C(m(s),2)")
    ax.set_title("(a) shared-instance organisation vs frozen vocabulary")
    ax.legend(fontsize=7)
    for i, (a, b) in enumerate(zip(k2, k2k)):
        ax.text(i, max(a, 1) * 1.02, f"{b}/{a}", ha="center", fontsize=7)

    ax = axes[1]
    one = [r["populations"]["ALL4200"]["covered_by_one_L"] for r in ORG["relations"]]
    multi = [r["populations"]["ALL4200"]["covered_by_multiple_L"] for r in ORG["relations"]]
    ax.bar(x, one, color="#7a7a7a", label="S instances inside exactly one L")
    ax.bar(x, multi, bottom=one, color="#e0a13b", label="S instances inside 2+ L")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([r.split("_")[0] for r in rels])
    ax.set_ylabel("covered S instances (log)")
    ax.set_title("(b) how much coverage needs 2+ larger structures")
    ax.legend(fontsize=7)

    ax = axes[2]
    for name, colour in (("D_fit", "#3b7dd8"), ("D_check", "#d8563b")):
        v = [r["populations"][name]["R_missing"] for r in ORG["relations"]]
        nz = [r["populations"][name]["n_molecules_R_missing_nonzero"] for r in ORG["relations"]]
        ax.scatter(nz, v, label=name, color=colour)
    for i, r in enumerate(ORG["relations"]):
        ax.annotate(r["relation"].split("_")[0],
                    (r["populations"]["ALL4200"]["n_molecules_R_missing_nonzero"],
                     r["populations"]["ALL4200"]["R_missing"]), fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("molecules with non-zero residual (all 4200)")
    ax.set_ylabel("R_missing (signed count expression)")
    ax.set_title("(c) residual after exact union-type recovery")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(S.FIGURES / "fig1_organisation_recovery.png", dpi=160)
    plt.close(fig)


def fig2() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    names = ["D_fit", "D_check"]
    vals = [COL["populations"][n]["R0_MODEL"]["rmse_floor"] for n in names]
    ax.bar(["D_fit", "D_check"], vals, color=["#3b7dd8", "#d8563b"])
    ax.set_ylabel("empirical RMSE floor (logD)")
    ax.set_title("(a) exact-count collision floor (finite sample)")
    for i, n in enumerate(names):
        r = COL["populations"][n]["R0_MODEL"]
        ax.text(i, r["rmse_floor"] * 1.05,
                f"{r['n_groups']} groups / {r['n_molecules_in_groups']} mols", ha="center",
                fontsize=8)
    ax.set_ylim(0, max(vals) * 1.6 if max(vals) > 0 else 1)

    ax = axes[1]
    for name, colour in (("D_fit", "#3b7dd8"), ("D_check", "#d8563b")):
        p = COL["approx_collisions"][name]["pairs"]
        ax.scatter([q["distance"] for q in p], [q["abs_dy"] for q in p], s=18, color=colour,
                   label=name)
    ax.set_xlabel("normalised structure-block distance (same n_atoms)")
    ax.set_ylabel("|Delta logD|")
    ax.set_title("(b) nearest count-space pairs that are different graphs")
    ax.legend(fontsize=7)

    ax = axes[2]
    fam = COL["populations"]["D_fit"]["pair_classification"]["missing_type_by_family"]
    items = sorted(fam.items(), key=lambda kv: -kv[1])[:8]
    ax.barh([k.replace("COARSE_", "C-") for k, _ in items], [v for _, v in items],
            color="#6aa84f")
    ax.invert_yaxis()
    ax.set_xlabel("instances present in one graph and absent in its count-identical twin")
    ax.set_title("(c) which real subgraphs the vocabulary fails to list")
    fig.tight_layout()
    fig.savefig(S.FIGURES / "fig2_count_collisions.png", dpi=160)
    plt.close(fig)


def fig3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    codes = ["CODE-ATOM", "CODE-ALL", "CODE-COVER"]
    means = [COST["costs"]["ALL4200"][c]["bytes_mean"] for c in codes]
    ax.bar(codes, means, color=["#7a7a7a", "#d8563b", "#3b7dd8"])
    for i, c in enumerate(codes):
        ax.text(i, means[i] * 1.02, f"{means[i]:.0f} B", ha="center", fontsize=8)
    ax.set_ylabel("bytes per molecule (varint field stream)")
    ax.set_title("(a) record cost, shared dictionary excluded")
    ax.tick_params(axis="x", labelsize=8)

    ax = axes[1]
    for name, colour in (("CODE-ALL", "#d8563b"), ("CODE-COVER", "#3b7dd8")):
        r = COST["costs"]["ALL4200"][name]
        ax.scatter(r["edge_cov_mean"], r["occ_per_atom_mean"], s=60, color=colour, label=name)
    ax.set_xlabel("fraction of physical bonds inside a template")
    ax.set_ylabel("occurrences per atom")
    ax.set_title("(b) the same coverage at very different redundancy")
    ax.legend(fontsize=8)

    ax = axes[2]
    rows = COST["per_graph"]
    ax.scatter([r["n_atoms"] for r in rows], [r["atom_bytes"] for r in rows], s=6,
               color="#7a7a7a", label="CODE-ATOM")
    ax.scatter([r["n_atoms"] for r in rows], [r["cover_bytes"] for r in rows], s=6,
               color="#3b7dd8", label="CODE-COVER")
    ax.set_xlabel("atoms in molecule")
    ax.set_ylabel("bytes")
    ax.set_title("(c) per-molecule cost of the sparse composition code")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(S.FIGURES / "fig3_composition_costs.png", dpi=160)
    plt.close(fig)


def struct_cases_md() -> None:
    lp = S.lipo()
    lines = ["# Structural cases — real molecules, real instances, real residuals", "",
             "Generated from `analysis/representation_costs.json` (CODE-ATOM / CODE-ALL / "
             "CODE-COVER) and `analysis/organisation_recovery.json` (union-type recovery). "
             "Every occurrence listed is a real induced subgraph of the frozen families whose FULL "
             "attribute key is a frozen CHECK FULL vocabulary entry. Nothing here is sampled from a "
             "model.", ""]
    lines += ["## A. Composition cases (CODE-COVER, decoder output verified)", ""]
    for name, c in COST["cases"].items():
        lines += [f"### {name} — graph {c['graph']} ({c['split']}), {c['n_atoms']} atoms / "
                  f"{c['n_bonds']} bonds", "",
                  f"`{c['smiles']}`", "",
                  f"* candidates: {c['n_candidates']} real vocabulary instances; selected: "
                  f"{c['n_selected']}",
                  f"* bytes: CODE-ATOM {c['code_atom_bytes']} → CODE-ALL {c['code_all_bytes']} → "
                  f"CODE-COVER {c['code_cover_bytes']}",
                  f"* residual: {len(c['residual_vertices'])} vertices "
                  f"{c['residual_vertices']}, {len(c['residual_edges'])} physical bonds",
                  f"* node coverage {c['metrics_cover']['frac_nodes_non_singleton']:.3f}, edge "
                  f"coverage {c['metrics_cover']['frac_edges_covered']:.3f}, edge multiplicity mean "
                  f"{c['metrics_cover']['edge_multiplicity_mean']:.2f} (CODE-ALL: "
                  f"{c['metrics_all']['edge_multiplicity_mean']:.2f})", ""]
        lines.append("| motif id | size | canonical slots → molecule vertices | template |")
        lines.append("|---:|---:|---|---|")
        for o in c["selected_occurrences"]:
            k = o["k"]
            t = S.key_graph(S.parsed_col(int(lp.n_coarse) + o["motif_id"]))
            atoms = Counter(a[0] for a in t[0])
            lines.append(f"| {o['motif_id']} | {k} | `{o['slots']}` | "
                         f"{k} nodes, {len(t[1])} bonds, atomic-number-index histogram "
                         f"{dict(sorted(atoms.items()))} |")
        lines.append("")
        if c["residual_edges"]:
            lines.append("Residual physical bonds (kept explicitly in `R_E`):")
            for i, j, b in c["residual_edges"][:12]:
                lines.append(f"* ({i}, {j}) bond attrs {b}")
            lines.append("")
    lines += ["## B. Organisation cases (what the counts cannot express)", ""]
    for r in ORG["relations"]:
        a = r["populations"]["ALL4200"]
        rec = (r["union_types"]["combos_by_source_class"])
        lines += [f"### {r['relation']} — S {r['S_n_nodes']} nodes → L {r['L_n_nodes']} nodes "
                  f"({r['granularity']})", "",
                  f"* S instances {a['n_S_instances']}, L instances {a['n_L_instances']}, "
                  f"multiplicity histogram {r['multiplicity_histogram']}",
                  f"* K1 = {a['K1']} (= {r['S_embeddings_per_L']} × n_L exactly), K2 = {a['K2']}, "
                  f"K3 = {a['K3']}",
                  f"* coverage: {a['covered']} S instances covered "
                  f"({a['covered_by_one_L']} by one L, {a['covered_by_multiple_L']} by 2+)",
                  f"* union types: {r['union_types']['n_types']} "
                  f"({r['union_types']['by_source_class']}), combos {rec}",
                  f"* K2 recovered from in-vocabulary larger structures: "
                  f"{a['K2_known']}/{a['K2']}", ""]
        for j, v in r["union_types"]["by_j"].items():
            for e in v["examples"][:2]:
                lines.append(f"* j={j}: {e['n_nodes']}-node union type `{e['source_class']}` "
                             f"×{e['combos']} combos. Example molecule {e['example']['graph']}, "
                             f"L node union {e['example']['nodes']}, shared S instance "
                             f"{e['example']['S_instance']}")
        lines.append("")
    (S.ANALYSIS / "structural_cases.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    S.FIGURES.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    struct_cases_md()
    print(f"[figures] 3 figures + structural_cases.md ({time.time() - T0:.1f}s)")


if __name__ == "__main__":
    main()
