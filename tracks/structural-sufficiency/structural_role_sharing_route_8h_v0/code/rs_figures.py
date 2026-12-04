"""Figures for the round (matplotlib Agg, CPU only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rs_common as C

FIG = C.FIGURES
FIG.mkdir(parents=True, exist_ok=True)

ARM_COLORS = {
    "FREE-LOG": "#1b6ca8", "FREE-LOG-RIDGE0.01": "#48a9a6",
    "FREE-LOG-RIDGE0.1": "#8ac6a1", "SHARE-LIN-REAL": "#d1495b",
    "SHARE-LIN-NULL": "#edae49", "SHARE-LIN-XPCA": "#7d5ba6",
    "SLOT-REAL": "#b23a48", "SLOT-NULL": "#f2c14e", "LOCAL-S": "#3a6ea5",
    "LOCAL-V": "#9bc53d", "EARLY-S": "#c3423f", "COUNT": "#8d99ae",
    "LINEAR": "#6c757d", "FREE-RMS128": "#2a9d8f", "PERM-V": "#ff6b6b",
    "FREE-LOG-K32": "#457b9d", "SHARE-LIN-REAL-K32": "#e76f51",
}


def _curve(split: str, mode: str, arm: str, frac: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    suffix = "" if frac >= 1.0 else f"_frac{int(round(frac * 100))}"
    path = C.RESULTS / split / mode / f"{arm}_s0{suffix}" / "curve.csv"
    if not path.is_file():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return (np.asarray(data["epoch"], float), np.asarray(data["train_rmse_raw"], float),
            np.asarray(data["dev_rmse_raw"], float))


def fig_curves(split: str = "D0", mode: str = "CORE") -> str | None:
    arms = ["FREE-LOG", "SHARE-LIN-REAL", "SHARE-LIN-NULL", "SLOT-REAL",
            "SLOT-NULL", "LOCAL-V", "LOCAL-S", "EARLY-S", "COUNT", "LINEAR"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    any_curve = False
    for arm in arms:
        c = _curve(split, mode, arm)
        if c is None:
            continue
        any_curve = True
        ep, tr, dv = c
        axes[0].plot(ep, tr, label=arm, color=ARM_COLORS.get(arm, "k"), lw=1.2)
        axes[1].plot(ep, dv, label=arm, color=ARM_COLORS.get(arm, "k"), lw=1.2)
    if not any_curve:
        plt.close(fig)
        return None
    axes[0].set_title(f"{split}/{mode}: Fit RMSE (raw)")
    axes[1].set_title(f"{split}/{mode}: Dev RMSE (raw)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = FIG / f"training_curves_{split}_{mode}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def fig_comparison(split: str = "D0") -> str | None:
    rows = C.read_json(C.ANALYSIS / "main_table.json")
    sel = [r for r in rows if r["split"] == split and r["mode"] == "CORE"
           and r["fit_fraction"] >= 1.0]
    if not sel:
        return None
    order = ["FREE-LOG", "FREE-LOG-RIDGE0.01", "FREE-LOG-RIDGE0.1",
             "SHARE-LIN-REAL", "SHARE-LIN-NULL", "SHARE-LIN-XPCA",
             "SLOT-REAL", "SLOT-NULL", "LOCAL-V", "LOCAL-S", "EARLY-S",
             "PERM-V", "COUNT", "LINEAR", "FREE-RMS128",
             "FREE-LOG-K32", "SHARE-LIN-REAL-K32"]
    sel.sort(key=lambda r: (order.index(r["arm"]) if r["arm"] in order else 99))
    names = [r["arm"] for r in sel]
    best = [r["best_dev"] for r in sel]
    final = [r["final_dev"] for r in sel]
    fit = [r["best_train"] for r in sel]
    x = np.arange(len(sel))
    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(sel)), 4.8))
    ax.bar(x - 0.27, fit, 0.27, label="Fit (best epoch)", color="#adb5bd")
    ax.bar(x, best, 0.27, label="Dev (best epoch)", color="#1b6ca8")
    ax.bar(x + 0.27, final, 0.27, label="Dev (final)", color="#d1495b")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (raw target)")
    ax.set_title(f"{split}/CORE: Fit vs Dev RMSE by arm (seed 0)")
    ax.axhline(0.5477, color="k", ls="--", lw=1, label="R2_REF D0 historical 0.5477")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG / f"arm_comparison_{split}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def fig_support(split: str = "D0") -> str | None:
    path = C.ANALYSIS / "support_stratification.json"
    if not path.is_file():
        return None
    s = C.read_json(path).get(split, {}).get("models")
    if not s:
        return None
    bins = ["all", "truncated_mass_low", "truncated_mass_high",
            "unseen_mass_gt0", "low_support_df_bottom20", "high_support_df_top50"]
    arms = ["CORE/FREE-LOG", "CORE/SHARE-LIN-REAL", "CORE/SHARE-LIN-NULL",
            "CORE/COUNT", "CORE/LOCAL-S"]
    arms = [a for a in arms if a in s]
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    width = 0.8 / max(1, len(arms))
    for i, arm in enumerate(arms):
        vals = [s[arm].get(b, {}).get("rmse", np.nan) for b in bins]
        ax.bar(x + (i - len(arms) / 2 + 0.5) * width, vals, width,
               label=arm.split("/")[-1], color=list(ARM_COLORS.values())[i % 8])
    ax.set_xticks(x)
    ax.set_xticklabels(["all", "trunc low", "trunc high", "unseen>0",
                        "low DF (bottom 20%)", "high DF (top 50%)"], fontsize=8)
    ax.set_ylabel("Dev RMSE (raw)")
    ax.set_title(f"{split}: error by structural-support stratum")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIG / f"support_strata_{split}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def fig_coverage() -> str | None:
    metas = {}
    for split in ("D0", "D1", "TR"):
        path = C.DATA / split / "meta.json"
        if path.is_file():
            metas[split] = C.read_json(path)
    if "D0" not in metas:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    splits = [s for s in ("D0", "D1", "TR") if s in metas]
    x = np.arange(len(splits))
    width = 0.35
    core = [metas[s]["modes"]["CORE"]["n_roles"] for s in splits]
    allr = [metas[s]["modes"]["ALL"]["n_roles"] for s in splits]
    axes[0].bar(x - width / 2, core, width, label="CORE roles", color="#1b6ca8")
    axes[0].bar(x + width / 2, allr, width, label="ALL-SEEN roles", color="#d1495b")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].set_ylabel("roles")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Role coverage")
    class_fracs = []
    labels = ["CORE", "Fit-seen truncated", "never seen"]
    for s in splits:
        cc = metas[s]["modes"]["CORE"]["class_mass_fraction"]
        tot = sum(cc.values())
        class_fracs.append([cc.get("CORE", 0) / tot, cc.get("TRUNC", 0) / tot,
                            cc.get("NEVER", 0) / tot])
    class_fracs = np.asarray(class_fracs)
    bottom = np.zeros(len(splits))
    colors = ["#1b6ca8", "#edae49", "#d1495b"]
    for j, lab in enumerate(labels):
        axes[1].bar(x, class_fracs[:, j], 0.5, bottom=bottom, label=lab,
                    color=colors[j])
        bottom += class_fracs[:, j]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(splits)
    axes[1].set_ylabel("instance mass fraction")
    axes[1].set_title("Matched instance mass by coverage class")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    out = FIG / "coverage_core_vs_all.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def fig_label_efficiency(split: str = "D0") -> str | None:
    rows = C.read_json(C.ANALYSIS / "main_table.json")
    arms = ["FREE-LOG", "SHARE-LIN-REAL", "SHARE-LIN-NULL"]
    data: dict[str, list[tuple[float, float]]] = {a: [] for a in arms}
    for r in rows:
        if r["split"] != split or r["mode"] != "CORE" or r["arm"] not in arms:
            continue
        data[r["arm"]].append((r["fit_fraction"], r["best_dev"]))
    if not any(data.values()):
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for arm, pts in data.items():
        pts = sorted(pts)
        if not pts:
            continue
        xs = [p[0] * 100 for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, "o-", label=arm, color=ARM_COLORS.get(arm, "k"))
        for px, py in zip(xs, ys):
            ax.annotate(f"{py:.3f}", (px, py), textcoords="offset points",
                        xytext=(4, 4), fontsize=7)
    ax.set_xlabel("% of D0 Fit labels (nested scaffold subsets)")
    ax.set_ylabel("Dev RMSE (best checkpoint)")
    ax.set_title(f"{split}: label efficiency with a fixed full-Fit dictionary")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIG / f"label_efficiency_{split}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def fig_trace() -> str | None:
    paths = sorted(C.ANALYSIS.glob("trace_*.json"))
    if not paths:
        return None
    tr = C.read_json(paths[0])
    case = max(tr["cases"], key=lambda c: sum(i["score"] for i in c["top_instances"]))
    insts = case["top_instances"][:8]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labels = [f"k={i['k']} type {i['type_id']}" for i in insts]
    scores = [i["score"] for i in insts]
    ax.barh(np.arange(len(insts))[::-1], scores, color="#1b6ca8")
    ax.set_yticks(np.arange(len(insts))[::-1])
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("|sum of role-weight contributions| (first layer)")
    ax.set_title(f"Real occurrence contributions — {tr['arm']} / molecule {case['row_id']}\n"
                 f"pred {case['pred_raw']:.3f} vs y {case['y_raw']:.3f} "
                 f"(error {case['error']:+.3f})", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = FIG / "structure_contribution_trace.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def fig_evidence() -> str | None:
    path = C.ANALYSIS / "evidence_matrix.json"
    if not path.is_file():
        return None
    ev = C.read_json(path)
    crit = list(ev["criteria"])
    arms = list(ev["arms"])
    mat = np.zeros((len(arms), len(crit)))
    for i, a in enumerate(arms):
        for j, c in enumerate(crit):
            mat[i, j] = ev["arms"][a].get(c, np.nan)
    fig, ax = plt.subplots(figsize=(1.1 * len(crit) + 3, 0.45 * len(arms) + 2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(crit)))
    ax.set_xticklabels(crit, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms, fontsize=8)
    for i in range(len(arms)):
        for j in range(len(crit)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Research-route evidence matrix (normalised signed signals)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    out = FIG / "evidence_matrix.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return str(out)


def main() -> None:
    made = []
    for fn in (fig_curves, fig_comparison, fig_support, fig_coverage,
               fig_label_efficiency, fig_trace, fig_evidence):
        try:
            out = fn() if fn is not fig_support and fn is not fig_label_efficiency else fn()
            if out:
                made.append(out)
        except Exception as exc:  # noqa: BLE001
            C.log(f"figure {fn.__name__} failed: {type(exc).__name__}: {exc}")
    C.write_json(C.ANALYSIS / "figures.json", {"figures": made})
    C.log("figures: " + ", ".join(Path(m).name for m in made))


if __name__ == "__main__":
    main()
