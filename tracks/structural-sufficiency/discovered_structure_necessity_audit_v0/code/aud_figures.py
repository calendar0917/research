"""Two core figures: retraining curves and carboxyl Dev response."""

from __future__ import annotations

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import aud_common as A

COLORS = {"ALL": "#222222", "ALL-DISC": "#c0392b", "ALL-MATCH": "#2e86c1"}
COND = ["delta_T1", "delta_T2", "delta_T3", "delta_CORE", "delta_EXT", "delta_BOTH"]


def fig_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, split in zip(axes, A.SPLITS):
        rows = list(csv.DictReader(open(A.ANALYSIS / f"necessity_curves_{split}.csv")))
        for arm in ("ALL", "ALL-DISC", "ALL-MATCH"):
            arm_rows = [r for r in rows if r["arm"] == arm]
            ep = np.asarray([int(r["epoch"]) for r in arm_rows])
            dev = np.asarray([float(r["dev_rmse_raw"]) for r in arm_rows])
            ax.plot(ep, dev, label=arm, color=COLORS[arm], lw=1.6)
            k = int(np.argmin(dev))
            ax.scatter([ep[k]], [dev[k]], color=COLORS[arm], s=22, zorder=3)
        ax.set_title(f"{split}: full-structure retraining")
        ax.set_xlabel("epoch")
        ax.set_ylabel("Dev RMSE (raw logD)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(A.FIGURES / "fig1_retraining_curves.png", dpi=180)
    plt.close(fig)


def fig_response() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split in zip(axes, A.SPLITS):
        rows = [r for r in csv.DictReader(open(A.ANALYSIS / f"carboxyl_molecules_{split}.csv"))
                if r["scaffold"].startswith("DEV:")]
        data, labels = [], []
        for i, (cond, name) in enumerate(zip(COND[:3], ("T1", "T2", "T3"))):
            sub = [r for r in rows if int(r[f"occ_{name}"]) > 0]
            data.append(np.asarray([float(r[cond]) for r in sub]))
            labels.append(f"{name}\n(n={len(sub)})")
        for cond, name in zip(COND[3:], ("core", "ext", "both")):
            data.append(np.asarray([float(r[cond]) for r in rows]))
            labels.append(f"{name}\n(n={len(rows)})")
        bp = ax.boxplot(data, patch_artist=True, widths=0.62, showfliers=False,
                        medianprops={"color": "black", "lw": 1.4})
        for patch, color in zip(bp["boxes"], ["#5dade2", "#5dade2", "#5dade2",
                                              "#58d68d", "#f5b041", "#af7ac5"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.axhline(0.0, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{split}: Dev signed response")
        ax.set_ylabel(r"$\delta$ = pred$_{full}$ - pred$_{masked}$")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(A.FIGURES / "fig2_carboxyl_response.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    A.FIGURES.mkdir(parents=True, exist_ok=True)
    fig_curves()
    fig_response()
    A.log("figures written")
