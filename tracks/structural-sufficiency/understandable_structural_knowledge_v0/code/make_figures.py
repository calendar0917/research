"""Deliverable figures — small, deterministic, built only from frozen analysis JSON."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import phase1a_functions as A  # noqa: E402
import usk_common as K  # noqa: E402

FIG = K.ANALYSIS / "figures"


def _add_model(ds: str):
    import torch
    import usk_models as M

    if ds == "hiv":
        path, X, meta = K.SFL_MODELS / "H-NN-ADD_best.pt", *A.structure_design("hiv")
        offset = 2
    else:
        path, X, meta = K.RUNS / "models" / "L-ADD.pt", *A.structure_design("lipo")
        offset = 2
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    n_feat = sd["a"].shape[0]
    model = M.AdditiveNN.__new__(M.AdditiveNN)
    import torch.nn as nn

    nn.Module.__init__(model)
    model.a = nn.Parameter(sd["a"].clone())
    model.v = nn.Parameter(sd["v"].clone())
    model.t = nn.Parameter(sd["t"].clone())
    model.bias = nn.Parameter(sd["bias"].clone())
    model.register_buffer("active", sd["active"].clone())
    model.eval()
    return model, meta, offset, n_feat


def fig_structure_functions() -> None:
    import torch

    picks = {"hiv": [2811, 2230, 175, 136], "lipo": [646, 206]}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    for row, (ds, cols) in enumerate(picks.items()):
        model, meta, offset, n_feat = _add_model(ds)
        import csv as _csv

        rows = {int(r["column"]): r for r in _csv.DictReader(
            (K.ANALYSIS / f"structure_functions_{ds}.csv").open())}
        for j in range(3):
            ax = axes[row, j]
            if j >= len(cols):
                ax.axis("off")
                continue
            c = cols[j]
            jj = int(c) * 1 + offset
            if jj >= n_feat:
                ax.axis("off")
                continue
            grid = np.linspace(0.0, float(rows[int(c)]["q90"]) * 1.35, 200)
            with torch.no_grad():
                xt = torch.zeros(len(grid), n_feat)
                xt[:, jj] = torch.from_numpy(grid.astype(np.float32))
                f = model.feature_values(xt)[:, jj].numpy()
            ax.plot(grid, f, color="C0", lw=1.8)
            ax.axhline(0.0, color="0.6", lw=0.8)
            ax.axvline(float(rows[int(c)]["q50"]), color="C1", lw=0.8, ls=":")
            ax.set_title(f"{ds} col {c} | {meta['family'][c]} | doc {int(meta['doc'][c])}",
                         fontsize=8)
            ax.set_xlabel("z = count / sqrt(n_atoms)", fontsize=7)
            ax.set_ylabel("contribution", fontsize=7)
            ax.tick_params(labelsize=7)
            key = str(meta["keys"][c])
            ax.text(0.02, 0.90, key[:58], transform=ax.transAxes, fontsize=5.2, color="0.3")
    fig.suptitle("Additive single-structure functions f_j (dotted line = Fit median of z)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "structure_functions.png", dpi=150)
    plt.close(fig)


def fig_pair_direction() -> None:
    rows = json.loads((K.ANALYSIS / "pair_metrics.csv").read_text().splitlines() and "[]")
    del rows
    import csv

    recs = list(csv.DictReader((K.ANALYSIS / "pair_metrics_unified.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, ds in zip(axes, ("hiv", "lipo")):
        sub = [r for r in recs if r["dataset"] == ds]
        if ds == "hiv":
            pools = [("train_molecule_disjoint", "Train (molecule-disjoint)"),
                     ("check_molecule_disjoint", "D_check (molecule-disjoint)")]
            arms = ["ADD-NN", "MLP", "ADD-TREE", "XGB-ALL", "LINEAR", "COUNT-ALL", "LCRC-A"]
            metric = "direction_accuracy_micro"
        else:
            pools = [("train_molecule_disjoint", "Train (molecule-disjoint)"),
                     ("check", "D_check")]
            arms = ["L-ADD", "L-JOINT", "L-XGB", "L-GINE"]
            metric = "direction_accuracy_micro"
        x = np.arange(len(arms))
        w = 0.38
        for i, (pool, label) in enumerate(pools):
            vals, lo, hi = [], [], []
            for a in arms:
                r = [q for q in sub if q["arm"] == a and q["pool"] == pool]
                v = float(r[0][metric]) if r and r[0].get(metric) else np.nan
                vals.append(v)
                lo.append(v - float(r[0]["ci_lo"]) if r and r[0].get("ci_lo") else 0.0)
                hi.append(float(r[0]["ci_hi"]) - v if r and r[0].get("ci_hi") else 0.0)
            ax.bar(x + (i - 0.5) * w, vals, w, yerr=[lo, hi], capsize=2,
                   label=label, alpha=0.85, color=f"C{i}")
        ax.axhline(0.5, color="0.4", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(arms, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("pair direction accuracy", fontsize=8)
        ax.set_title(f"{ds}: local structural change", fontsize=9)
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "pair_direction.png", dpi=150)
    plt.close(fig)


def fig_intervention() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm, style in (("A-POINT", "C0"), ("A-REAL", "C2"), ("A-NULL", "C3")):
        f = K.ANALYSIS / "model_reports" / f"{arm}.json"
        if not f.exists():
            continue
        d = K.read_json(f)
        ep = [r["epoch"] for r in d["curve"]]
        axes[0].plot(ep, [r["valid_roc_auc"] for r in d["curve"]], style,
                     label=f"{arm} (best {d['best_epoch']})", lw=1.4)
        if "pair_loss" in d["curve"][0]:
            axes[1].plot(ep, [r["pair_loss"] for r in d["curve"]], style, label=arm, lw=1.4)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("official Valid ROC-AUC")
    axes[0].set_title("pair-supervised short training: point performance", fontsize=9)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("pair loss")
    axes[1].set_title("pair term (0 for A-POINT)", fontsize=9)
    for ax in axes:
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "intervention.png", dpi=150)
    plt.close(fig)


def fig_context() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ds in zip(axes, ("hiv", "lipo")):
        z = np.load(K.DATA / f"context_{ds}.npz")
        import scipy.sparse as sp

        R = sp.csr_matrix((z["R_data"], z["R_indices"], z["R_indptr"]))
        Q = sp.csr_matrix((z["Q_data"], z["Q_indices"], z["Q_indptr"]))
        r = np.asarray(R.sum(axis=1)).ravel()
        q = np.asarray(Q.sum(axis=1)).ravel()
        ax.scatter(r, q, s=3, alpha=0.25, color="C0")
        lim = max(r.max(), q.max()) * 1.02
        ax.plot([0, lim], [0, lim], color="0.5", lw=0.8, ls="--")
        d = K.read_json(K.ANALYSIS / f"context_{ds}.json")
        ax.set_title(f"{ds}: real vs matched-marginal event mass "
                     f"(R!=Q on {d['nondegeneracy']['frac_molecules_R_ne_Q']:.0%} of molecules)",
                     fontsize=8)
        ax.set_xlabel("|R_g| (real attachment events)")
        ax.set_ylabel("|Q_g| (matched marginal)")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "context_marginal.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_structure_functions()
    fig_pair_direction()
    fig_intervention()
    fig_context()
    print("[fig] wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
