"""The three figures of this round, from the frozen analysis tables only.

1. ``fig1_transfer.png``   FULL / TARGET / NULL risk change on Q_target and Q_background
2. ``fig2_trajectory.png`` fixed step trajectories (0/1/5/10) per arm
3. ``fig3_norm_vs_raw.png`` norm-matched vs same-gradient-coefficient comparison
"""

from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sct_common as S

COLORS = {"FULL": "#1f4e79", "TARGET": "#c00000", "NULL0": "#7f7f7f", "NULL1": "#a6a6a6",
          "RAW_FULL": "#2e75b6", "RAW_TARGET": "#ff7c80", "HEAD_ONLY": "#548235", "JOINT": "#bf9000"}


def _mt() -> pd.DataFrame:
    return pd.read_csv(S.ANALYSIS / "main_table.csv")


def fig1(mt: pd.DataFrame, con: dict) -> str:
    step = 10
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    lo_all, hi_all = 0.0, 0.0
    for ax, group, title in zip(axes, ("Q_target", "Q_background"),
                                ("Q_target (350 held-out molecules)", "Q_background (650 molecules)")):
        sel = mt[(mt.step == step) & (mt.group == group)]
        arms = [a for a in ("FULL", "TARGET", "NULL0", "NULL1") if a in set(sel.arm)]
        base = float(sel.baseline_mae.iloc[0])
        vals = [base - float(sel[sel.arm == a].mae.iloc[0]) for a in arms]
        ax.bar(range(len(arms)), vals, color=[COLORS[a] for a in arms], width=0.62)
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(0.003, color="0.4", ls="--", lw=0.8)
        ax.axhline(-0.003, color="0.4", ls="--", lw=0.8)
        g = con["H1_groups"][group]
        lo, hi = g["A_ci"]
        lo_all = min([lo_all] + vals)
        hi_all = max([hi_all] + vals)
        ax.text(0.02, 0.03, f"A = {g['A']:+.4f}\n95% CI [{lo:+.4f}, {hi:+.4f}]\n"
                           f"n = {g['n']}, paired by molecule",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5, color="0.25")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms, fontsize=9)
        ax.set_title(f"{title}\nbase MAE {base:.4f} · step {step}", fontsize=9)
        ax.tick_params(labelsize=8)
    span = max(hi_all - lo_all, 1e-4)
    axes[0].set_ylim(lo_all - 0.42 * span, hi_all + 0.18 * span)
    axes[0].set_ylabel("MAE improvement vs base (positive = better)", fontsize=9)
    fig.suptitle("Structural credit transfer v0 — donor-update transfer by routing arm", fontsize=10)
    fig.tight_layout()
    out = S.FIGURES / "fig1_transfer.png"
    S.ensure_dir(S.FIGURES)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return S.track_rel(out)


def fig2(mt: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    for ax, group in zip(axes, ("Q_target", "Q_background")):
        for arm in ("FULL", "TARGET", "NULL0", "NULL1", "RAW_FULL", "RAW_TARGET"):
            sel = mt[(mt.group == group) & (mt.arm == arm)].sort_values("step")
            if sel.empty:
                continue
            ax.plot(sel.step, sel.mae, marker="o", ms=3, lw=1.2, color=COLORS[arm], label=arm)
        base = mt[(mt.group == group) & (mt.step == 0)].mae.iloc[0]
        ax.axhline(base, color="k", lw=0.7, ls=":", label="base (step 0)")
        ax.set_xlabel("donor update step (recorded: 0, 1, 5, 10)", fontsize=9)
        ax.set_ylabel("raw-y MAE", fontsize=9)
        ax.set_title(group, fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Fixed trajectories — no step is ever selected as the endpoint", fontsize=10)
    fig.tight_layout()
    out = S.FIGURES / "fig2_trajectory.png"
    S.ensure_dir(S.FIGURES)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return S.track_rel(out)


def fig3(con: dict) -> str:
    c = con["H1_groups"]["Q_target"]
    raw = con.get("RAW", {})
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels, vals, cols = [], [], []
    labels.append("FULL\n(norm-matched)")
    vals.append(c["risk_base"] - c["risk_full"])
    cols.append(COLORS["FULL"])
    labels.append("TARGET\n(norm-matched)")
    vals.append(c["T_target_vs_base"])
    cols.append(COLORS["TARGET"])
    if raw:
        labels.append("RAW_FULL\n(same η)")
        vals.append(raw["T_RAW_full_vs_base"])
        cols.append(COLORS["RAW_FULL"])
        labels.append("RAW_TARGET\n(same η)")
        vals.append(raw["T_RAW_target_vs_base"])
        cols.append(COLORS["RAW_TARGET"])
    ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    ax.axhline(0, color="k", lw=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Q_target MAE improvement vs base", fontsize=9)
    title = "Norm-matched vs same-gradient-coefficient (Q_target)"
    if raw:
        title += f"\nΔ(RAW_TARGET − RAW_FULL) = {raw['delta_RAW_TARGET_minus_RAW_FULL']:+.4f}"
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out = S.FIGURES / "fig3_norm_vs_raw.png"
    S.ensure_dir(S.FIGURES)
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return S.track_rel(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    mt = _mt()
    con = S.read_json(S.ANALYSIS / "transfer_contrasts.json")
    outs = [fig1(mt, con), fig2(mt), fig3(con)]
    S.log("[figures] " + " | ".join(outs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
