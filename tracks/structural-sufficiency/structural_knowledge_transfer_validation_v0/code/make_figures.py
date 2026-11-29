"""Three figures: (1) sharing and support coverage, (2) performance, (3) transfer gains."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402

FIG = K.FIGURES
FIG.mkdir(parents=True, exist_ok=True)
ARMS_ORDER = ["INDEPENDENT", "SUPPORT", "PARENT", "REAL", "RANDOM-0", "RANDOM-1", "RANDOM-2"]
COL = {"INDEPENDENT": "#333333", "SUPPORT": "#1f77b4", "PARENT": "#d62728", "REAL": "#2ca02c",
       "RANDOM-0": "#aaaaaa", "RANDOM-1": "#bbbbbb", "RANDOM-2": "#cccccc"}


def fig_semantics() -> None:
    cov = json.loads((K.ANALYSIS / "support_transfer_coverage.json").read_text())
    stats = json.loads((K.ANALYSIS / "semantic_graph_statistics.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    # (a) support classes per fold
    labels = ["COLD (h=0)", "RARE (1..5)", "SEEN (>5)"]
    folds = ["fold0", "fold1", "fold2"]
    width = 0.26
    for j, lab in enumerate(labels):
        vals = [cov["per_fold"][f]["types"][lab.split(" ")[0]]["n_types"] for f in folds]
        ax[0].bar(np.arange(3) + (j - 1) * width, vals, width, label=lab)
    ax[0].set_xticks(np.arange(3)); ax[0].set_xticklabels(folds)
    ax[0].set_ylabel("FULL types present in fold-val"); ax[0].legend(fontsize=7)
    ax[0].set_title("(a) low-support exposure is COLD-sparse", fontsize=9)
    # (b) M similarity distribution and family sizes
    sem = K.semantics()["M"]
    off = sem[~np.eye(K.N_FULL, dtype=bool)]
    vals = off[off > 1e-12]
    ax[1].hist(vals, bins=30, color="#2ca02c", alpha=0.85)
    ax[1].set_xlabel("M (masked local-attribute cosine)"); ax[1].set_ylabel("pairs")
    ax[1].set_title(f"(b) real fine-grained relations: {vals.size // 2} pairs, "
                    f"{stats['similarity']['isolated_fraction_M']:.0%} isolated", fontsize=9)
    # (c) donor availability for COLD/RARE types, real vs random
    null = json.loads((K.ANALYSIS / "semantic_null_verification.json").read_text())
    xpos = np.arange(2 * 3)
    real_v, rand_v = [], []
    lab = []
    for f in folds:
        for which in ("COLD", "RARE"):
            d = null["per_fold"][f]["seeds"]["0"]["donor_connections"][which]
            if d.get("n_types", 0) == 0:
                real_v.append(0); rand_v.append(0)
            else:
                real_v.append(d["n_types_with_seen_donor_real"]); rand_v.append(d["n_types_with_seen_donor_random"])
            lab.append(f"{f[-1]}-{which}")
    ax[2].bar(xpos - 0.2, real_v, 0.4, label="REAL semantics", color="#2ca02c")
    ax[2].bar(xpos + 0.2, rand_v, 0.4, label="RANDOM-0", color="#999999")
    ax[2].set_xticks(xpos); ax[2].set_xticklabels(lab, fontsize=7)
    ax[2].set_ylabel("types with a seen donor"); ax[2].legend(fontsize=7)
    ax[2].set_title("(c) donor availability survives the null by design", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_semantics_and_support.png", dpi=160)
    plt.close(fig)


def fig_performance() -> None:
    import csv

    rows = list(csv.DictReader((K.ANALYSIS / "main_metrics.csv").open()))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    # (a) D_check RMSE at selected df and df600
    sel = {r["model"]: float(r["rmse"]) for r in rows
           if r["split"] == "check" and r["target"] == "CONT" and r["variant"] in ("FULL", "HISTORICAL")}
    d600 = {r["model"]: float(r["rmse"]) for r in rows
            if r["split"] == "check" and r["target"] == "CONT" and r["variant"] == "FULL_sensitivity_df600"}
    x = np.arange(len(ARMS_ORDER))
    ax[0].bar(x - 0.2, [sel[a] for a in ARMS_ORDER], 0.4, label="CV-selected df", color="#444444")
    ax[0].bar(x + 0.2, [d600.get(a, sel[a]) for a in ARMS_ORDER], 0.4,
              label="fixed df=600", color="#7fb3d5")
    ax[0].axhline(sel["HIST_ADD4"], ls="--", lw=1, color="#d62728", label="historical ADD-4")
    ax[0].axhline(sel["HIST_TDSS_ADD"], ls=":", lw=1, color="#9467bd", label="frozen TDSS ADD")
    ax[0].set_xticks(x); ax[0].set_xticklabels([a.replace("RANDOM", "RND") for a in ARMS_ORDER],
                                               rotation=45, fontsize=7)
    ax[0].set_ylabel("D_check RMSE (logD)"); ax[0].legend(fontsize=6)
    ax[0].set_title("(a) overall held-out prediction", fontsize=9)
    # (b) D_check RMSE by rare-mass bin
    import collections
    e5 = [r for r in csv.DictReader((K.ANALYSIS / "rare_support_metrics.csv").open())
          if r["metric_family"] == "full_low_support" and r["target"] == "CONT" and r["split"] == "check"]
    bins = ["rare_mass=0", "(0,0.25]", "(0.25,0.5]", ">0.5"]
    show = ["INDEPENDENT", "SUPPORT", "PARENT", "REAL"]
    w = 0.2
    for j, a in enumerate(show):
        vals = []
        for b in bins:
            v = [float(r["rmse"]) for r in e5 if r["group"] == b and r["arm"] == a]
            vals.append(v[0] if v else np.nan)
        ax[1].bar(np.arange(3) + (j - 1.5) * w, vals[:3], w, label=a, color=COL[a])
    rnd = []
    for b in bins[:3]:
        v = [float(r["rmse"]) for r in e5 if r["group"] == b and r["arm"].startswith("RANDOM")]
        rnd.append(np.mean(v) if v else np.nan)
    ax[1].plot(np.arange(3), rnd, "o-", color="#999999", lw=1, ms=3, label="mean RANDOM")
    ax[1].set_xticks(np.arange(3)); ax[1].set_xticklabels(["0", "(0,.25]", "(.25,.5]"], fontsize=8)
    ax[1].set_xlabel("RARE NORM-mass fraction"); ax[1].set_ylabel("D_check RMSE")
    ax[1].legend(fontsize=6); ax[1].set_title("(b) no low-support concentration of the loss", fontsize=9)
    # (c) OOF RMSE by frozen group
    import csv as _csv
    cold = list(_csv.DictReader((K.ANALYSIS / "cold_transfer_metrics.csv").open()))
    groups = ["COLD", "RARE_NO_COLD", "NEITHER"]
    for j, a in enumerate(show):
        vals = []
        for g in groups:
            v = [float(r["rmse"]) for r in cold
                 if r["metric_family"] == "oof_group" and r["df"] == "600" and r["group"] == g
                 and r["arm"] == a]
            vals.append(v[0] if v else np.nan)
        ax[2].bar(np.arange(3) + (j - 1.5) * w, vals, w, label=a, color=COL[a])
    rnd = []
    for g in groups:
        v = [float(r["rmse"]) for r in cold if r["metric_family"] == "oof_group"
             and r["df"] == "600" and r["group"] == g and r["arm"].startswith("RANDOM")]
        rnd.append(np.mean(v) if v else np.nan)
    ax[2].plot(np.arange(3), rnd, "o-", color="#999999", lw=1, ms=3, label="mean RANDOM")
    ax[2].set_xticks(np.arange(3)); ax[2].set_xticklabels(["COLD", "RARE\n(no COLD)", "NEITHER"], fontsize=8)
    ax[2].set_ylabel("OOF RMSE (df=600)"); ax[2].legend(fontsize=6)
    ax[2].set_title("(c) fold-val transfer groups", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_performance.png", dpi=160)
    plt.close(fig)


def fig_gain() -> None:
    c = json.loads((K.ANALYSIS / "paired_contrasts.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, (name, lab) in enumerate((("ablation_cold_df600", "COLD (20 molecules)"),
                                     ("SUPPLEMENTARY_ablation_rare_df600", "RARE (1315 molecule-folds)"))):
        b = c[name]["by_arm"]
        arms = ARMS_ORDER + ["mean(RANDOM)"]
        vals = [b[a]["gain_mean"] for a in arms]
        colors = [COL.get(a, "#999999") for a in arms]
        ax[0].bar(np.arange(len(arms)) + j * 0.42 - 0.21, vals, 0.4, color=colors,
                  edgecolor="black", linewidth=0.4, label=lab)
    ax[0].set_xticks(np.arange(len(ARMS_ORDER) + 1))
    ax[0].set_xticklabels([a.replace("RANDOM", "RND") for a in ARMS_ORDER] + ["mean\nRND"],
                          rotation=45, fontsize=7)
    ax[0].axhline(0.0, color="black", lw=0.6)
    ax[0].set_ylabel("mean squared-error gain per molecule")
    ax[0].legend(fontsize=7); ax[0].set_title("(a) removing the low-support contribution", fontsize=9)
    # (b) per-fold direction of REAL - mean(RANDOM)
    folds = ["fold0", "fold1", "fold2"]
    for j, (name, lab) in enumerate((("ablation_cold_df600", "COLD"),
                                     ("SUPPLEMENTARY_ablation_rare_df600", "RARE"))):
        pf = c[name]["per_fold"]
        xs, vals = [], []
        for k, f in enumerate(folds):
            if f not in pf:
                continue
            rr = [pf[f]["by_arm"][a] for a in ("RANDOM-0", "RANDOM-1", "RANDOM-2")]
            xs.append(k + (j - 0.5) * 0.12)
            vals.append(pf[f]["by_arm"]["REAL"] - float(np.mean(rr)))
        ax[1].plot(xs, vals, "o-", label=lab)
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_xticks(np.arange(3)); ax[1].set_xticklabels(["fold0", "fold1", "fold2"])
    ax[1].set_ylabel("REAL - mean(RANDOM) gain")
    ax[1].legend(fontsize=7); ax[1].set_title("(b) the direction is not fold-consistent", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_transfer_gain.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_semantics()
    fig_performance()
    fig_gain()
    print("figures written:", [p.name for p in sorted(FIG.glob("*.png"))])
