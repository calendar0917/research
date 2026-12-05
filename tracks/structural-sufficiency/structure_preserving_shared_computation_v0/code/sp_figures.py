"""Three core figures for spsc-v0 (no large case studies)."""

from __future__ import annotations

import json
from typing import Any, Mapping

import sp_common as C


def _plt(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    return plt


def fig_representations(split: str = "D0") -> None:
    path = C.ANALYSIS / f"taskA_{split}.json"
    if not path.is_file():
        C.log(f"skip fig1: {path} missing")
        return
    d = json.loads(path.read_text())["results"]
    keys = [k for k in d if k.endswith("|RAW")]
    names = [k.split("|")[0] for k in keys]
    fit = [d[k]["ridge"]["fit_r2_mean"] for k in keys]
    dev = [d[k]["ridge"]["dev_r2_mean"] for k in keys]
    plt = _plt(C.FIGURES / f"fig1_representation_response_{split}.png")
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], fit, width=0.4, label="Fit R²", color="#7f8fa6")
    ax.bar([i + 0.2 for i in x], dev, width=0.4, label="Dev R²", color="#2f6f9f")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("linear Teacher response R² (mean 4 channels)")
    ax.set_title(f"{split}: what each role representation can linearly explain")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"fig1_representation_response_{split}.png", dpi=160)
    plt.close(fig)


def fig_arms(rows: list[Mapping[str, Any]], split: str = "D0") -> None:
    want = [r for r in rows if r["split"] == split and r["name"] != "x"]
    groups = [
        ("P0", ["p0_D0_LEGACY-EXACT", "p0_D0_CACHE-LEGACY", "p0_D0_CACHE-PREACT"]),
        ("B (LOG)", ["b_D0_SHARED-LIN", "b_D0_DIRECT-LIN", "b_D0_DIRECT-RIDGE",
                     "b_D0_SHARED+DIRECT"]),
        ("B (RAW)", ["b_D0_RAW-SHARED-LIN", "b_D0_RAW-DIRECT-RIDGE", "b_D0_RAW-SHARED-NL"]),
        ("C", ["c_D0_SIZE-128", "c_D0_OCC-128", "c_D0_FULL-DESC"]),
    ]
    plt = _plt(C.FIGURES / f"fig2_arms_{split}.png")
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    labels, values, colors = [], [], []
    palette = {"P0": "#8d99ae", "B (LOG)": "#2f6f9f", "B (RAW)": "#c0603a", "C": "#4c8b5f"}
    for gname, names in groups:
        for name in names:
            row = next((r for r in want if r["name"] == name), None)
            if row is None:
                continue
            labels.append(name.replace("p0_D0_", "").replace("b_D0_", "").replace("c_D0_", ""))
            values.append(row["dev_rmse_best"])
            colors.append(palette[gname])
    order = sorted(range(len(values)), key=lambda i: values[i])
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    colors = [colors[i] for i in order]
    ax.bar(range(len(values)), values, color=colors)
    ax.axhline(next(r["dev_rmse_best"] for r in want if r["name"] == "p0_D0_CACHE-LEGACY"),
               color="#444", ls="--", lw=1, label="SHARED-NL baseline")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Dev raw RMSE (best epoch)")
    ax.set_title(f"{split}: local-response arms (lower is better)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"fig2_arms_{split}.png", dpi=160)
    plt.close(fig)


def fig_complement(probes: Mapping[str, Any]) -> None:
    if not probes:
        return
    plt = _plt(C.FIGURES / "fig3_residual_usage.png")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    names, base, off = [], [], []
    for name, rec in probes.items():
        if "residual_off" not in rec:
            continue
        names.append("SHARED+DIRECT")
        base.append(rec["dev_rmse_best_replay"])
        off.append(rec["residual_off"]["dev_rmse_without_residual"])
    if not names:
        plt.close(fig)
        return
    x = range(len(names))
    ax.bar(x, base, width=0.45, label="full model", color="#2f6f9f")
    ax.bar([i + 0.47 for i in x], off, width=0.45, label="residual disabled", color="#c0603a")
    ax.set_xticks([i + 0.235 for i in x])
    ax.set_xticklabels(names)
    ax.set_ylabel("Dev raw RMSE")
    ax.set_title("The four-dimensional residual is used — and it hurts")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig3_residual_usage.png", dpi=160)
    plt.close(fig)


def main() -> None:
    import sp_analysis as A

    for split in ("D0", "D1"):
        fig_representations(split)
    rows = A.main_table()
    fig_arms(rows, "D0")
    path = C.ANALYSIS / "probes_D0.json"
    if path.is_file():
        fig_complement(json.loads(path.read_text()))
    C.write_json(C.FIGURES / "figures.json",
                 {"figures": [p.name for p in C.FIGURES.glob("*.png")]})
    C.log("figures written")


if __name__ == "__main__":
    main()
