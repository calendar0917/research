"""Four report figures for TDSS-v0."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402

GROUPS = ["(0,0.25]", "(0.25,0.5]", "(0.5,1]", "(1,2]", ">2"]


def read_csv(name: str) -> list[dict]:
    with (C.ANALYSIS / name).open() as fh:
        return list(csv.DictReader(fh))


def fig1() -> None:
    rows = read_csv("frozen_prediction_resolution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, scope, split, models in (
            (axes[0], "CHECK", "check", ["ADD", "MLP", "XGB"]),
            (axes[1], "MAIN", "valid", ["ADD", "MLP", "GINE", "XGB"])):
        for m in models:
            rec = [r for r in rows if r["scope"] == scope and r["split"] == split and r["model"] == m]
            if not rec:
                continue
            rec = rec[0]
            ys = [float(rec[f"auc_{q}_roc_auc"]) for q in ("q25", "q50", "q75")]
            ax.plot([0, 1, 2], ys, marker="o", label=f"{m} (macro {float(rec['auc_macro']):.3f})")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["q25", "q50", "q75"])
        ax.set_xlabel("coarse -> fine threshold")
        ax.set_ylabel("ROC-AUC (frozen regression score)")
        ax.set_title(f"{scope} / {split}")
        ax.set_ylim(0.75, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Frozen Lipo models: coarse-to-fine discrimination")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "tdss_fig1_frozen_resolution.png", dpi=160)
    plt.close(fig)


def fig2() -> None:
    d = json.loads((C.ANALYSIS / "precision_interactions.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    targets = ["Q2", "Q4", "CONT"]
    fams = ["A", "M", "G"]
    for col, split in enumerate(("check", "valid")):
        ax = axes[0, col]
        for fam in fams:
            vals = [d["splits"][split]["skills"][f"{fam}-{t}"]["skill"] for t in targets]
            ax.plot(targets, vals, marker="o", label=fam)
        ax.set_title(f"skill by supervision target — {split}")
        ax.set_ylabel("MSE skill vs D_fit constant")
        ax.grid(alpha=0.25)
        ax.legend()
        ax2 = axes[1, col]
        width = 0.35
        x = np.arange(len(targets))
        for k, (key, lab) in enumerate((("compute", "MLP-ADD"), ("graph", "GINE-MLP"))):
            vals = [d["splits"][split]["gaps"][t][key]["point"] for t in targets]
            lo = [d["splits"][split]["gaps"][t][key]["ci95"][0] for t in targets]
            hi = [d["splits"][split]["gaps"][t][key]["ci95"][1] for t in targets]
            err = np.array([np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)])
            ax2.bar(x + (k - 0.5) * width, vals, width, yerr=err, capsize=3, label=lab)
        ax2.axhline(0, color="k", lw=0.8)
        ax2.set_xticks(x); ax2.set_xticklabels(targets)
        ax2.set_title(f"skill gaps (95% cluster bootstrap) — {split}")
        ax2.set_ylabel("skill gap")
        ax2.grid(alpha=0.25, axis="y")
        ax2.legend(fontsize=8)
    fig.suptitle("Supervision resolution and model-family gaps")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "tdss_fig2_precision_gaps.png", dpi=160)
    plt.close(fig)


def fig3() -> None:
    rows = read_csv("common_metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for col, split in enumerate(("check", "valid")):
        for row, metric, ylab in ((0, "direction_accuracy", "direction accuracy"),
                                  (1, "delta_rmse", "RMSE(Δpred - Δy)")):
            ax = axes[row, col]
            for arm, lab in (("A-CONT", "ADD"), ("M-CONT", "MLP"), ("G-CONT", "GINE")):
                vals = []
                for g in GROUPS:
                    r = [x for x in rows if x["split"] == split and x["arm"] == arm
                         and x["metric"] == f"pair_delta_{g}_{metric}"]
                    vals.append(float(r[0]["value"]) if r else np.nan)
                ax.plot(GROUPS, vals, marker="o", label=lab)
            ax.set_title(f"{split}: {ylab}")
            ax.grid(alpha=0.25)
            if row == 0:
                ax.set_ylim(0.45, 1.0)
            if col == 0:
                ax.set_ylabel(ylab)
            ax.tick_params(axis="x", rotation=20)
            ax.legend(fontsize=8)
    fig.suptitle("Pair resolution by true |ΔlogD| (CONT arms)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "tdss_fig3_pair_resolution.png", dpi=160)
    plt.close(fig)


def fig4() -> None:
    sel = json.loads((C.ANALYSIS / "case_selection.json").read_text())
    y = np.asarray(C.lipo().y, dtype=np.float64)
    preds = {a: np.asarray(np.load(C.RUNS / a / f"{a}_predictions.npz")["pred_all_best"],
                           dtype=np.float64) for a in ("A-CONT", "M-CONT", "G-CONT")}
    labels = [c["label"] for c in sel["cases"]]
    true = np.array([y[c["i"]] - y[c["j"]] for c in sel["cases"]])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels))
    width = 0.26
    for k, (arm, lab) in enumerate((("A-CONT", "ADD"), ("M-CONT", "MLP"), ("G-CONT", "GINE"))):
        vals = np.array([preds[arm][c["i"]] - preds[arm][c["j"]] for c in sel["cases"]])
        ax.bar(x + (k - 1) * width, vals, width, label=lab)
    ax.scatter(x, true, color="k", marker="D", zorder=5, label="true ΔlogD")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("ΔlogD (i - j)")
    ax.set_title("Six frozen structural cases: true and CONT predicted differences")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "tdss_fig4_cases.png", dpi=160)
    plt.close(fig)


def main() -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig1(); fig2(); fig3(); fig4()
    print("figures written to", C.rel(C.FIGURES))


if __name__ == "__main__":
    main()
