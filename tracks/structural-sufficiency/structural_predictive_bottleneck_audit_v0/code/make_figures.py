"""Six SPBA-v0 figures. Missing inputs are skipped, never invented."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANEL = ["P-COUNT", "P-GINE0", "P-GINE2", "P-GINE5", "P-R2", "P-RICE-RAW",
         "P-RICE-CUM", "R2-EARLY", "R2-UNBIND"]


def _curve(arm: str):
    p = C.RUNS / arm / "curve.csv"
    if not p.is_file():
        return None
    with p.open() as fh:
        return list(csv.DictReader(fh))


def fig_main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = []
    for arm in PANEL:
        rep = C.report_json(arm)
        if not rep:
            continue
        m = rep["metrics_best"]
        rows.append((arm, m["fit"]["rmse"], m["check"]["rmse"], m["valid"]["rmse"]))
    if rows:
        x = np.arange(len(rows))
        w = 0.27
        axes[0].bar(x - w, [r[1] for r in rows], w, label="D_fit")
        axes[0].bar(x, [r[2] for r in rows], w, label="D_check")
        axes[0].bar(x + w, [r[3] for r in rows], w, label="Valid")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([r[0].replace("P-", "") for r in rows], rotation=40,
                                ha="right", fontsize=8)
        axes[0].set_ylabel("RMSE")
        axes[0].legend(fontsize=8)
        axes[0].set_title("unified protocol: best-checkpoint RMSE")
    for arm, color in (("P-COUNT", "C0"), ("P-GINE2", "C1"), ("P-GINE5", "C2"),
                       ("P-R2", "C3"), ("P-RICE-CUM", "C4")):
        cur = _curve(arm)
        if not cur:
            continue
        ep = [int(r["epoch"]) for r in cur]
        axes[1].plot(ep, [float(r["check_rmse"]) for r in cur], color=color,
                     lw=1.2, label=arm)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("D_check RMSE")
    axes[1].legend(fontsize=8)
    axes[1].set_title("check curve (full evaluation every epoch)")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig1_main_models.png", dpi=140)
    plt.close(fig)


def fig_layers() -> None:
    p = C.ANALYSIS / "gine_layer_metrics.csv"
    if not p.is_file():
        return
    with p.open() as fh:
        rows = list(csv.DictReader(fh))
    layers = [int(r["layer"]) for r in rows]
    supp = C.read_json(C.ANALYSIS / "recursive_key_support.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].plot(layers, [float(r["mlp_check_rmse"]) for r in rows], "o-", label="MLP reader")
    axes[0].plot(layers, [float(r["ridge_check_rmse"]) for r in rows], "s--", label="ridge reader")
    axes[0].set_xlabel("frozen layer l")
    axes[0].set_ylabel("D_check RMSE")
    axes[0].set_title("how much of g_l is linearly/MLP readable")
    axes[0].legend(fontsize=8)
    cov = supp.get("coverage", {})
    if cov:
        keys = sorted(cov)
        axes[1].semilogy([int(k.replace("layer", "")) for k in keys],
                         [cov[k]["n_keys_df_it"] for k in keys], "o-", label="D_fit keys")
        axes[1].semilogy([int(k.replace("layer", "")) for k in keys],
                         [cov[k]["n_keys_allowed"] for k in keys], "s--",
                         label="all allowed keys")
        axes[1].set_xlabel("recursive layer l")
        axes[1].set_ylabel("unique keys")
        axes[1].legend(fontsize=8)
    ax2 = axes[1].twinx()
    if cov:
        ax2.plot([int(k.replace("layer", "")) for k in keys],
                 [cov[k]["unseen_node_mass"] for k in keys], "^-", color="C3",
                 label="unseen mass")
        ax2.set_ylabel("unseen node mass", color="C3")
    axes[1].set_title("key fragmentation and D_fit coverage")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig2_layer_and_support.png", dpi=140)
    plt.close(fig)


def fig_fallback() -> None:
    p = C.ANALYSIS / "key_fallback_metrics.json"
    if not p.is_file():
        return
    d = C.read_json(p)
    fb = d["fallbacks"]
    names = list(fb)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(names))
    ax.bar(x, [fb[n]["check_rmse_change"] for n in names], color="C3")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("layer", "l") for n in names], rotation=25, ha="right",
                       fontsize=8)
    ax.set_ylabel("D_check RMSE change when the state table replaces the encoder")
    grp = d.get("oov_grouping", {})
    txt = "\n".join(f"{k}: n={v['n']} base={v['base_rmse']:.4f} "
                    f"table={v['key_mean_rmse']:.4f}" for k, v in grp.items())
    ax.set_title("frozen key table substitution", fontsize=9)
    fig.text(0.02, -0.02, txt, fontsize=7)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig3_key_table_fallback.png", dpi=140)
    plt.close(fig)


def fig_r2() -> None:
    p = C.ANALYSIS / "local_binding_audit.json"
    if not p.is_file():
        return
    d = C.read_json(p)
    labels, vals = [], []
    for k, v in d.get("frozen_interventions", {}).get("variants", {}).items():
        labels.append(k)
        vals.append(v["check_rmse_change"])
    for k, v in d.get("matched_retraining", {}).items():
        labels.append(k + " (retrained)")
        base = C.report_json("P-R2")
        vals.append(v["metrics_best"]["check"]["rmse"]
                    - base["metrics_best"]["check"]["rmse"])
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    order = np.argsort(vals)
    ax.barh([labels[i] for i in order], [vals[i] for i in order],
            color=["C2" if vals[i] < 0 else "C3" for i in order])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("D_check RMSE change relative to P-R2 (negative = better)")
    ax.set_title("R2 local computation: frozen dependence and matched retraining")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig4_r2_binding.png", dpi=140)
    plt.close(fig)


def fig_rice() -> None:
    p = C.ANALYSIS / "rice_factorisation_audit.json"
    if not p.is_file():
        return
    d = C.read_json(p)
    mag = d.get("magnitude_audit", {})
    if not mag:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for arm, color in (("phi", "C0"), ("kappa", "C1")):
        if arm not in mag:
            continue
        orders = [f"order{k}" for k in (1, 2, 3, 4) if f"order{k}" in mag[arm]]
        axes[0].semilogy([int(o.replace("order", "")) for o in orders],
                         [mag[arm][o]["rms"] for o in orders], "o-", color=color,
                         label=arm)
    axes[0].set_xlabel("support size")
    axes[0].set_ylabel("per-support RMS")
    axes[0].legend(fontsize=8)
    axes[0].set_title("raw response vs cumulant magnitude")
    bl = d.get("block_interventions", {}).get("variants", {})
    if bl:
        names = [k for k in bl if "rmse_change" in bl[k]]
        axes[1].bar(range(len(names)), [bl[k]["check_rmse_change"] for k in names],
                    color="C3")
        axes[1].set_xticks(range(len(names)))
        axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        axes[1].axhline(0, color="k", lw=0.8)
        axes[1].set_ylabel("D_check RMSE change (frozen CUM)")
        axes[1].set_title("high-order block substitution")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig5_rice_factorisation.png", dpi=140)
    plt.close(fig)


def fig_gain() -> None:
    p = C.ANALYSIS / "predictive_gain_decomposition.json"
    if not p.is_file():
        return
    d = C.read_json(p)
    tags, gains = [], []
    for tag, rec in d.get("contrasts", {}).items():
        if rec.get("status") == "not_executed":
            continue
        tags.append(tag)
        gains.append(rec["splits"]["check"]["rmse_gain"])
    if not tags:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].barh(tags, gains, color=["C2" if g > 0 else "C3" for g in gains])
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_xlabel("D_check RMSE gain (positive = candidate better)")
    axes[0].tick_params(labelsize=7)
    sp = C.ANALYSIS / "support_stratified_metrics.csv"
    if sp.is_file():
        with sp.open() as fh:
            rows = list(csv.DictReader(fh))
        sel = [r for r in rows if r["stratifier"] == "recursive_unseen_mass_l5"]
        if sel:
            x = np.arange(len(sel))
            for arm, color in (("P-COUNT", "C0"), ("P-R2", "C3"), ("P-GINE5", "C2")):
                k = f"{arm}_rmse"
                if k in sel[0]:
                    axes[1].bar(x + 0.27 * (list(("P-COUNT", "P-R2", "P-GINE5")).index(arm) - 1),
                                [float(r[k]) for r in sel], 0.27, label=arm, color=color)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels([r["group"] for r in sel])
            axes[1].set_xlabel("unseen recursive-key mass at l=5 (D_check + Valid)")
            axes[1].set_ylabel("RMSE")
            axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig6_gain_and_support.png", dpi=140)
    plt.close(fig)


def main() -> None:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for fn in (fig_main, fig_layers, fig_fallback, fig_r2, fig_rice, fig_gain):
        try:
            fn()
            print("[fig]", fn.__name__, "ok")
        except Exception as exc:  # pragma: no cover
            print("[fig]", fn.__name__, "skipped:", repr(exc))
    print("[fig] files:", sorted(p.name for p in C.FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
