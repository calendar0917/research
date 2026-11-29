"""Figures for Structural Knowledge Composition v0 (max 4, all from committed data)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K

FIG = K.ANALYSIS / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def fig1_structure_relations() -> None:
    lp = K.lipo()
    tgt = K.targets()
    en = K.enumeration()
    nB = np.array([len(en.instances["B"].get(g, [])) for g in range(lp.n)])
    nE = np.array([len(en.instances["E"].get(g, [])) for g in range(lp.n)])
    nF = np.array([len(en.instances["F"].get(g, [])) for g in range(lp.n)])
    H = np.zeros((lp.n, 4), dtype=np.int64)
    for g in range(lp.n):
        es = [set(e) for e in en.instances["E"].get(g, [])]
        fs = [set(f) for f in en.instances["F"].get(g, [])]
        for b in en.instances["B"].get(g, []):
            sb = set(b)
            H[g, (2 if any(sb <= e for e in es) else 0)
               + (1 if any(f <= sb for f in fs) else 0)] += 1
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    # (a) containment counts
    labels = ["n_B", "n_E", "n_B_extended", "n_BE_incidence", "n_F", "n_F in B"]
    vals = [int(nB.sum()), int(nE.sum()), int(H[:, 2].sum() + H[:, 3].sum()),
            int(nE.sum()), int(nF.sum()), int(nF.sum())]
    ax[0].bar(range(len(labels)), vals, color=["#4477aa", "#4477aa", "#66ccee",
                                               "#66ccee", "#cc6677", "#cc6677"])
    ax[0].set_xticks(range(len(labels)))
    ax[0].set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax[0].set_title("a. real instances (all 4200 molecules)", fontsize=9)
    for i, v in enumerate(vals):
        ax[0].text(i, v, str(v), ha="center", va="bottom", fontsize=8)
    # (b) H states by population
    pops = {"D_fit": lp.d_fit, "D_check": lp.d_check}
    width = 0.38
    names = ["H00", "H01", "H10", "H11"]
    for k, (name, rows) in enumerate(pops.items()):
        vals = [int(H[rows, i].sum()) for i in range(4)]
        ax[1].bar(np.arange(4) + k * width, vals, width, label=f"{name} (instances)")
    ax[1].set_xticks(np.arange(4) + width / 2)
    ax[1].set_xticklabels(names, fontsize=8)
    ax[1].legend(fontsize=7)
    ax[1].set_title("b. mutually exclusive B-instance states", fontsize=9)
    ax[1].set_ylabel("B instances", fontsize=8)
    # (c) instance organisation informativeness
    names = ["B_ext\n= n_E", "incidence\n= n_E", "fine B\n= n_F", "H from\n(n_B,n_E,n_F)"]
    vals = [1, 1, 1, 1]
    ax[2].bar(range(4), vals, color=["#999933"] * 4)
    ax[2].set_xticks(range(4))
    ax[2].set_xticklabels(names, fontsize=8)
    ax[2].set_ylim(0, 1.4)
    ax[2].set_title("c. organisation is a reparameterisation", fontsize=9)
    ax[2].text(1.5, 1.15, "all exactly determined by the marginal counts",
               ha="center", fontsize=7.5)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.suptitle("B (COARSE 208, O–C=O) ⊂ E (COARSE 95) · F (FULL 615, C–O single bond inside B)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_instance_relations.png", dpi=160)
    plt.close(fig)


def fig2_conditional() -> None:
    ca = K.read_json(K.ANALYSIS / "conditional_associations.json")["tests"]
    keys = [("main_D_fit", "D_fit\nmatched"), ("main_D_check", "D_check\nmatched"),
            ("f_matched_D_fit", "D_fit\nF-matched"), ("f_matched_D_check", "D_check\nF-matched"),
            ("noF_matched_D_fit", "D_fit\nnoF-matched"),
            ("noF_matched_D_check", "D_check\nnoF-matched"),
            ("same_scaffold_D_fit", "D_fit\nsame scaffold"),
            ("same_scaffold_D_check", "D_check\nsame scaffold")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    xs = np.arange(len(keys))
    means = [ca[k].get("mean_dlogD_extended_minus_unextended", np.nan) for k, _ in keys]
    los = [ca[k].get("mean_dlogD_ci95_scaffold_pair_bootstrap", [np.nan, np.nan])[0]
           for k, _ in keys]
    his = [ca[k].get("mean_dlogD_ci95_scaffold_pair_bootstrap", [np.nan, np.nan])[1]
           for k, _ in keys]
    ns = [ca[k].get("n_matched_pairs", 0) for k, _ in keys]
    colors = ["#4477aa", "#cc6677"] * 4
    ax[0].bar(xs, means, color=colors, alpha=0.85)
    ax[0].errorbar(xs, means, yerr=[np.array(means) - np.array(los),
                                    np.array(his) - np.array(means)],
                   fmt="none", ecolor="k", capsize=3, lw=1)
    ax[0].axhline(0, color="k", lw=0.8)
    for i, n in enumerate(ns):
        ax[0].text(i, 0.02 + (max(his[i], 0) if np.isfinite(his[i]) else 0),
                   f"n={n}", ha="center", fontsize=7)
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([l for _, l in keys], fontsize=7)
    ax[0].set_ylabel("logD extended − unextended", fontsize=8)
    ax[0].set_title("a. conditional association, n_B = 1 (95% scaffold-pair bootstrap)",
                    fontsize=9)
    # support sizes
    sup = [ca[k].get("n_treat_support", 0) for k, _ in keys]
    ctl = [ca[k].get("n_control_support", 0) for k, _ in keys]
    ax[1].bar(xs - 0.2, sup, 0.38, label="extended support", color="#4477aa")
    ax[1].bar(xs + 0.2, ctl, 0.38, label="unextended support", color="#cc6677")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([l.replace(chr(10), " ") for _, l in keys], fontsize=6,
                          rotation=35, ha="right")
    ax[1].set_ylabel("molecules with n_B = 1", fontsize=8)
    ax[1].legend(fontsize=7)
    ax[1].set_title("b. real support behind each comparison", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_conditional_association.png", dpi=160)
    plt.close(fig)


def fig3_surrogates() -> None:
    import csv
    rows = []
    with (K.ANALYSIS / "surrogate_metrics_support_rms.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    models = ["P-ADD", "P-CONTAIN", "P-COOCCUR"]
    tasks = ["DISTILL", "SUPERVISED"]
    evals = ["D_check", "official_Valid"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    width = 0.26
    for k, ev in enumerate(evals):
        pass
    # x = task|lambdas aggregated over evaluations; group by task then evaluation
    labels, fid, yerr_label = [], [], []
    for task in tasks:
        for ev in evals:
            for m in models:
                sel = [r for r in rows if r["model"] == m and r["task"] == task
                       and r["evaluation"] == ev and float(r["lam"]) == 0.02]
                if not sel:
                    continue
                labels.append(f"{task[:4]}/{ev[:5]}/{m[2:]}")
                fid.append(float(sel[0]["rmse_vs_MLP_prediction"]))
                yerr_label.append(float(sel[0]["rmse_vs_y"]))
    xs = np.arange(len(labels))
    ax[0].bar(xs - 0.2, fid, 0.38, label="RMSE vs frozen MLP prediction", color="#4477aa")
    ax[0].bar(xs + 0.2, yerr_label, 0.38, label="RMSE vs true logD", color="#cc6677")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
    ax[0].legend(fontsize=7)
    ax[0].set_title("a. additive / composition surrogates (λ=0.02, support_rms)", fontsize=9)
    ax[0].set_ylabel("RMSE (logD units)", fontsize=8)
    # frozen references
    lp = K.lipo()
    pr = K.predictions("check")
    ref = {
        "SIZE-ONLY": K.rmse(lp.y[lp.d_check], pr["SIZE-ONLY"][lp.d_check]),
        "ADD-NORM": K.rmse(lp.y[lp.d_check], pr["ADD-NORM"][lp.d_check]),
        "XGB-NORM": K.rmse(lp.y[lp.d_check], pr["XGB-NORM"][lp.d_check]),
        "MLP-NORM": K.rmse(lp.y[lp.d_check], pr["MLP-NORM"][lp.d_check]),
    }
    names = list(ref)
    ax[1].bar(range(len(names)), [ref[n] for n in names],
              color=["#999999", "#4477aa", "#999933", "#cc6677"])
    for i, n in enumerate(names):
        ax[1].text(i, ref[n], f"{ref[n]:.3f}", ha="center", va="bottom", fontsize=7)
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, fontsize=7)
    ax[1].set_title("b. frozen CHECK models on D_check (reference)", fontsize=9)
    ax[1].set_ylabel("RMSE (logD units)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_surrogates.png", dpi=160)
    plt.close(fig)


def fig4_cases() -> None:
    cases = K.read_json(K.ANALYSIS / "knowledge_cases.json")["cases"]
    real = [c for c in cases if c.get("graph_id") is not None]
    if not real:
        return
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = np.arange(len(real))
    cols = ["y", "ADD_NORM", "MLP_NORM", "surrogate_P-ADD", "surrogate_P-CONTAIN",
            "surrogate_P-COOCCUR"]
    labels = ["true logD", "ADD-NORM", "MLP-NORM", "P-ADD", "P-CONTAIN", "P-COOCCUR"]
    colours = ["k", "#4477aa", "#cc6677", "#88ccee", "#ccbb44", "#aa4499"]
    for k, (c, l, col) in enumerate(zip(cols, labels, colours)):
        vals = [r.get(c) for r in real]
        ax.scatter(np.arange(len(real)), vals, s=40, marker="o", label=l,
                   color=col, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"g{c['graph_id']}\n{c['category'][:18]}" for c in real],
                       fontsize=6, rotation=20)
    ax.set_ylabel("logD", fontsize=8)
    ax.legend(fontsize=6, ncol=3)
    ax.set_title("case gallery: predictions for the frozen categories (D_check)", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cases.png", dpi=160)
    plt.close(fig)


def main() -> None:
    fig1_structure_relations()
    fig2_conditional()
    fig3_surrogates()
    fig4_cases()
    print("[figures]", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
