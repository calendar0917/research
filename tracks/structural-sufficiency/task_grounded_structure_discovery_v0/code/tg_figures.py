"""Figures for the report (no model computation)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import tg_common as C

COLORS = {"C": "#333333", "N": "#1f4fd8", "O": "#d62728", "S": "#b8860b",
          "F": "#2ca02c", "Cl": "#2ca02c", "Br": "#8c564b", "I": "#7b1fa2",
          "P": "#e377c2", "Si": "#8c8c8c", "B": "#17becf"}
BOND_STYLE = {0: "-", 1: "--", 2: ":", 3: "-", 4: ":"}


def _hist(ax, split: str) -> None:
    d = json.load(open(C.ANALYSIS / f"discovery_{split}.json"))
    scores = np.asarray([e["score"] for e in d["entries"] if e["score"] > 0])
    sel = json.load(open(C.ANALYSIS / f"selection_{split}.json"))
    cut = min(e["score"] for e in sel["discovered"]) if sel["discovered"] else 0.0
    ax.hist(scores, bins=40, color="#4c72b0", alpha=0.8)
    ax.axvline(cut, color="#c44e52", lw=1.5, label=f"top-32 cut {cut:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel("frozen score $m/(m+10)\\,\\overline{c}_{\\mathrm{trim}}$")
    ax.set_ylabel("number of candidate types")
    ax.set_title(f"{split}: OOF score distribution ({scores.size} positive)")
    ax.legend(frameon=False, fontsize=8)


def fig_scores() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, split in zip(axes, ("D0", "D1")):
        _hist(ax, split)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig1_oof_score_distribution.png", dpi=160)
    plt.close(fig)


def fig_validation() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, split in zip(axes, ("D0", "D1")):
        v = json.load(open(C.ANALYSIS / f"validation_{split}.json"))
        names = ["FULL", "REMOVE-DISC", "REMOVE-MATCH-1", "REMOVE-MATCH-2", "REMOVE-MATCH-3"]
        vals = [v["full_rmse"]] + [v["arms"][n]["rmse"] for n in names[1:]]
        colors = ["#888888", "#c44e52", "#4c72b0", "#4c72b0", "#4c72b0"]
        ax.bar(range(len(names)), vals, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["FULL", "DISC", "MATCH-1", "MATCH-2", "MATCH-3"], rotation=20)
        ax.set_ylabel("Dev RMSE (raw labels)")
        ax.set_title(f"{split}: harm_disc={v['gate']['harm_disc']:.4f}, "
                     f"gain={v['gate']['discovery_gain']:.4f}")
        ax.set_ylim(min(vals) - 0.03, max(vals) + 0.03)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig2_dev_removal.png", dpi=160)
    plt.close(fig)


def _draw_structure(ax, e: dict) -> None:
    g = nx.Graph()
    for i, a in enumerate(e["structure"]["atoms"]):
        g.add_node(i, element=a["element"])
    for b in e["structure"]["bonds"]:
        g.add_edge(b["i"], b["j"], name=b["name"], cls=b["class"])
    pos = nx.spring_layout(g, seed=1703)
    ncolors = [COLORS.get(g.nodes[n]["element"], "#999999") for n in g.nodes]
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=ncolors, node_size=420,
                           edgecolors="white", linewidths=1.0)
    labels = {n: f"{g.nodes[n]['element']}{n}" for n in g.nodes}
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=8,
                            font_color="white")
    for u, v, dat in g.edges(data=True):
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color="#555555", lw=1.5, ls=BOND_STYLE.get(int(dat.get("cls", 0)), "-"))
        ax.text((pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2,
                dat["name"][:3], fontsize=6, color="#555555")
    ax.set_title(f"{e['type_key']}\nk={e['k']} DF={e['df']} score={e['score']:.3f}",
                 fontsize=8)
    ax.axis("off")


def fig_structures() -> None:
    sel = json.load(open(C.ANALYSIS / "selection_D0.json"))
    picks = sel["discovered"][:8]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, e in zip(axes.ravel(), picks):
        _draw_structure(ax, e)
    fig.suptitle("Top-8 D0 discovered structures (exact attributed graphs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig3_structures_D0.png", dpi=160)
    plt.close(fig)


def fig_cumulative() -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for split in ("D0", "D1"):
        d = json.load(open(C.ANALYSIS / f"single_type_{split}.json"))
        xs = [c["top_k"] for c in d["cumulative_topk"]]
        ys = [c["harm_rmse"] for c in d["cumulative_topk"]]
        ax.plot(xs, ys, marker="o", label=split)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("top-k discovered types (by frozen score)")
    ax.set_ylabel("Dev RMSE(remove top-k) - RMSE(FULL)")
    ax.axhline(0.015, color="#c44e52", ls=":", lw=1, label="0.015 gate")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Nested removal harm (post-hoc diagnostic)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig4_cumulative_harm.png", dpi=160)
    plt.close(fig)


def main() -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig_scores()
    fig_validation()
    fig_structures()
    fig_cumulative()
    print("figures written to", C.FIGURES)


if __name__ == "__main__":
    main()
