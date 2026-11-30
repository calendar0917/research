"""At most four figures for LSCF-v0."""
from __future__ import annotations

import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T
import spba_common as C
import analysis_final as A


def bar_metrics(tags, title, path, baseline=None):
    rows = {r["arm"]: r for r in A.metrics_rows()}
    keep = [t for t in tags if t in rows]
    x = np.arange(len(keep))
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(keep)), 4))
    w = 0.38
    ax.bar(x - w / 2, [rows[t]["check_rmse"] for t in keep], w, label="D_check")
    ax.bar(x + w / 2, [rows[t]["valid_rmse"] for t in keep], w, label="Official Valid")
    if baseline is not None and baseline in rows:
        ax.axhline(rows[baseline]["check_rmse"], color="k", ls="--", lw=1,
                   label=f"{baseline} D_check")
    ax.set_xticks(x)
    ax.set_xticklabels(keep, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (logD)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    FIG = L.FIGURES
    FIG.mkdir(parents=True, exist_ok=True)
    bar_metrics(["P-GINE2", "A-LINEAR", "A-POST", "A-LOCAL",
                 "A-GINE2-POST", "A-GINE2-LOCAL", "P-R2", "B-POST", "B-LOCAL",
                 "B-R2-POST", "B-R2-LOCAL"],
                "Frozen/local scalar functions vs references", FIG / "fig1_local_scalar.png",
                baseline="P-GINE2")
    bar_metrics(["P-COUNT", "C3-PRIMITIVE-LOCAL", "C2-MOTIF-EARLY", "C1-MOTIF-LOCAL",
                 "B-R2-LOCAL", "P-GINE2"],
                "Real basic-structure composition (single seed)", FIG / "fig2_motif_arms.png",
                baseline="P-COUNT")
    # fig3 signature support / unseen composition mass
    sig = L.read_json(L.ANALYSIS / "local_signature_support.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    splits = ["fit", "check", "valid"]
    axes[0].bar(splits, [sig["per_split"][s]["unseen_local_composition_root_mass"]
                         for s in splits], color=["#777", "#c44", "#c44"])
    axes[0].set_ylabel("unseen root-signature mass")
    axes[0].set_title("Complete local compositions unseen in D_fit")
    sup = [sig["n_seen_signatures_common_ge3_molecules"],
           sig["n_seen_signatures_rare_lt3_molecules"]]
    axes[1].bar(["seen, >=3 mol", "seen, <3 mol"], sup, color=["#2a7", "#e90"])
    axes[1].set_ylabel("D_fit signatures")
    axes[1].set_title("Local-composition support (label-free)")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_signature_support.png", dpi=140)
    plt.close(fig)
    # fig4 case: C1 vs C2 prediction difference + per-root response of worst molecule
    p1 = A.pred_of("C1-MOTIF-LOCAL")
    p2 = A.pred_of("C2-MOTIF-EARLY")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    if p1 is not None and p2 is not None:
        d = np.abs(p1[1] - p2[1])
        axes[0].hist(d, bins=40, color="#36c")
        axes[0].set_xlabel("|C1 LOCAL - C2 EARLY| (logD)")
        axes[0].set_ylabel("molecules")
        axes[0].set_title("Local composition vs bag-style pooling")
        inv = S.load_inventory()
        model, _ = A.load_c1(inv)
        k = int(np.argmax(d))
        m = int(np.where(inv["allowed_rows"] == p1[0][k])[0][0])
        a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
        U = torch.from_numpy(np.ascontiguousarray(inv["desc"]))
        b = T.CompositionBatcher(inv, "cpu").batch(np.asarray([m]))
        with torch.no_grad():
            _, q, _ = model.per_atom(b, U)
        mu, sd = L.target_scaler()
        contrib = sd * q.numpy() / (a1 - a0)
        axes[1].bar(np.arange(a1 - a0), contrib, color="#c63")
        axes[1].set_xlabel("root atom (local index)")
        axes[1].set_ylabel("contribution (logD)")
        axes[1].set_title(f"Prediction decomposition, row {int(p1[0][k])}")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_case_decomposition.png", dpi=140)
    plt.close(fig)
    print("[figures] wrote 4 figures", flush=True)


if __name__ == "__main__":
    main()
