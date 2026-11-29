"""Five key figures for the SKV-v1 report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K

A = K.ANALYSIS
F = K.FIGURES
F.mkdir(parents=True, exist_ok=True)
COL = {"ADD-NORM": "#1f77b4", "ADD-RAW": "#d62728", "MLP-NORM": "#2ca02c",
       "MLP-RAW": "#ff7f0e", "SIZE-ONLY": "#777777"}


def fig_global() -> None:
    h = pd.read_csv(A / "main_metrics_hiv.csv")
    l = pd.read_csv(A / "main_metrics_lipo.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, ds, d, metric in ((axes[0, 0], "HIV", h, "roc_auc"),
                              (axes[0, 1], "Lipo", l, "rmse")):
        arms = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW"]
        vals, errs = [], []
        for arm in arms:
            v = [d[(d.scope == "main") & (d.model == arm) & (d.split == s)][metric].iloc[0]
                 for s in ("valid", "test")]
            vals.append(v)
        x = np.arange(len(arms)); w = 0.35
        for j, s in enumerate(("Valid", "Test")):
            ax.bar(x + (j - 0.5) * w, [v[j] for v in vals], w, label=s)
        ax.set_xticks(x); ax.set_xticklabels(arms, rotation=20)
        ax.set_ylabel("ROC-AUC" if metric == "roc_auc" else "RMSE (logD)")
        ax.set_title(f"{ds} — MAIN (official Train), {'higher better' if metric=='roc_auc' else 'lower better'}")
        ax.legend()
    for ax, ds, d, metric in ((axes[1, 0], "HIV", h, "roc_auc"),
                              (axes[1, 1], "Lipo", l, "rmse")):
        arms = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY"]
        v = [d[(d.scope == "check") & (d.model == a) & (d.split == "check")][metric].iloc[0]
             for a in arms if len(d[(d.scope == "check") & (d.model == a) & (d.split == "check")])]
        ax.bar(range(len(v)), v, color=[COL.get(a, "#999") for a in arms[:len(v)]])
        ax.set_xticks(range(len(v))); ax.set_xticklabels(arms[:len(v)], rotation=20)
        ax.set_ylabel("ROC-AUC" if metric == "roc_auc" else "RMSE (logD)")
        ax.set_title(f"{ds} — CHECK models on held-out D_check")
    fig.tight_layout(); fig.savefig(F / "fig1_global_2x2.png", dpi=160); plt.close(fig)


def fig_pairs() -> None:
    h = pd.read_csv(A / "pair_metrics_hiv.csv")
    l = pd.read_csv(A / "pair_metrics_lipo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    arms = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "XGB-NORM"]
    for ax, ds, d, col in ((axes[0], "HIV", h, "dir_micro"),
                           (axes[1], "Lipo", l, "dir_micro")):
        groups = [("CHECK on D_fit\n(in-sample)", "check", "fit"),
                  ("CHECK on D_check\n(held-out)", "check", "check"),
                  ("MAIN on D_check\n(in-sample)", "main", "check")]
        x = np.arange(len(arms)); w = 0.26
        for j, (lab, scope, pool) in enumerate(groups):
            v, lo, hi = [], [], []
            for a in arms:
                r = d[(d.scope == scope) & (d.model == a) & (d.pool == pool)]
                if len(r) and pd.notna(r[col].iloc[0]):
                    v.append(float(r[col].iloc[0]))
                    lo.append(float(r["dir_lo"].iloc[0]) if pd.notna(r["dir_lo"].iloc[0]) else 0)
                    hi.append(float(r["dir_hi"].iloc[0]) if pd.notna(r["dir_hi"].iloc[0]) else 0)
                else:
                    v.append(np.nan); lo.append(0); hi.append(0)
            ax.bar(x + (j - 1) * w, v, w, label=lab)
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(arms, rotation=25)
        ax.set_ylim(0.3, 1.02); ax.set_ylabel("direction accuracy")
        ax.set_title(f"{ds}: seen vs held-out molecules")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig2_pair_seen_vs_heldout.png", dpi=160); plt.close(fig)


def fig_size() -> None:
    h = pd.read_csv(A / "size_group_metrics_hiv.csv")
    l = pd.read_csv(A / "size_group_metrics_lipo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, ds, d, metric in ((axes[0], "HIV", h, "dir_micro"),
                              (axes[1], "Lipo", l, "diff_mae")):
        arms = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY"]
        groups = ["same", "diff1", "diff2plus"]
        x = np.arange(len(groups)); w = 0.15
        for j, a in enumerate(arms):
            v = []
            for g in groups:
                r = d[(d.scope == "check") & (d.model == a) & (d.pool == "check") & (d.size_group == g)]
                v.append(float(r[metric].iloc[0]) if len(r) and pd.notna(r[metric].iloc[0]) else np.nan)
            ax.bar(x + (j - 2) * w, v, w, label=a, color=COL.get(a, "#999"))
        ax.set_xticks(x); ax.set_xticklabels(groups)
        ax.set_ylabel("direction accuracy" if metric == "dir_micro" else "difference MAE (logD)")
        ax.set_title(f"{ds}: held-out D_check by |N_B-N_A|")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig3_size_groups.png", dpi=160); plt.close(fig)


def fig_functions() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    picks = [("hiv", 3087), ("hiv", 1174), ("lipo", 95)]
    for ax, (ds, col) in zip(axes, picks):
        dsc = K.data(ds, "check")
        fit = K.internal()[f"{ds}_fit"]
        nrefs = np.percentile(dsc.n_atoms[fit], [25, 50, 75])
        N = float(nrefs[1])
        # shared count range observed across folds
        X = dsc.structure_counts().tocsr()
        fold = K.internal()[f"{ds}_fold"]
        sets = []
        for k in range(3):
            tr = fit[fold != k]
            vals = np.unique(X[tr, col].data.astype(int))
            sets.append(set(vals.tolist()))
        shared = sorted(set.intersection(*sets))
        if len(shared) < 2:
            shared = sorted(set.union(*sets))[:8]
        grid = np.arange(min(shared), max(shared) + 1, dtype=float)
        for k in range(3):
            pn = K.additive_params(K.RUNS / ds / f"fold{k}" / "ADD-NORM" / "ADD-NORM.pt")
            pr = K.additive_params(K.RUNS / ds / f"fold{k}" / "ADD-RAW" / "ADD-RAW.pt")
            a = float(pn["a"][col]); v = pn["v"][col]; t = pn["t"][col]
            x = grid / np.sqrt(N)
            r = np.maximum(x[:, None] - t, 0) - np.maximum(-t, 0)
            fn = a * x + (v * r).sum(axis=1)
            a = float(pr["a"][col]); v = pr["v"][col]; t = pr["t"][col]
            x = grid / np.sqrt(float(pr["meta"]["n_ref"]))
            r = np.maximum(x[:, None] - t, 0) - np.maximum(-t, 0)
            fr = a * x + (v * r).sum(axis=1)
            ax.plot(grid, fn, "-", color=f"C{k}", lw=1.6, label=f"fold{k} NORM")
            ax.plot(grid, fr, "--", color=f"C{k}", lw=1.2, label=f"fold{k} RAW")
        ax.set_title(f"{ds} col {col} (N={N:.0f})")
        ax.set_xlabel("integer structure count n"); ax.set_ylabel("f(n/scale)")
        ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(F / "fig4_functions_count_coordinates.png", dpi=160); plt.close(fig)


def fig_decomp() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, ds in zip(axes, ("hiv", "lipo")):
        z = np.load(K.DATA / f"decomp_{ds}_check_check_ADD-NORM.npz")
        dy = z["dy"].astype(float)
        dc = z["d_count"].sum(axis=1)
        dn = z["d_norm"].sum(axis=1)
        ev = (dy != 0) if ds == "hiv" else (np.abs(dy) >= 0.5)
        ax.scatter(dc[ev], dn[ev], s=8, alpha=0.35)
        ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("sum Δ_count"); ax.set_ylabel("sum Δ_norm")
        orig = z["dz_model"][ev]; no = z["dz_without_norm"][ev]
        if ds == "hiv":
            s = np.sign(dy[ev]); co = np.where(np.sign(orig) == s, 1.0, 0.0)
            cn = np.where(np.sign(no) == s, 1.0, 0.0)
        else:
            s = np.sign(dy[ev]); co = (np.sign(orig) == s).astype(float)
            cn = (np.sign(no) == s).astype(float)
        ax.set_title(f"{ds}: ADD-NORM held-out pairs\n"
                     f"accurate: {co.mean():.3f} → without norm {cn.mean():.3f}")
    fig.tight_layout(); fig.savefig(F / "fig5_decomposition_intervention.png", dpi=160); plt.close(fig)


def main() -> None:
    fig_global(); fig_pairs(); fig_size(); fig_functions(); fig_decomp()
    print("figures written to", K.rel(F), flush=True)


if __name__ == "__main__":
    main()
