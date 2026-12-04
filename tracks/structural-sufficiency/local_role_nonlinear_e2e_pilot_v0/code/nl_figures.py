"""Training-curve figure for the four frozen arms."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import nl_common as C


def _curve(arm: str) -> dict[str, list[float]]:
    path = C.RESULTS / f"{arm}_s0" / "curve.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    out: dict[str, list[float]] = {"epoch": [], "train": [], "valid": []}
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out["epoch"].append(float(row["epoch"]))
            out["train"].append(float(row["train_rmse_raw"]))
            out["valid"].append(float(row["valid_rmse_raw"]))
    return out


def main() -> int:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)
    colors = {
        "NL-R16-RAW": "#1f77b4",
        "NL-R32-LOG": "#d62728",
        "NL-R64-LOG": "#2ca02c",
        "NL-R32-LOG-PERM": "#9467bd",
    }
    curves = {}
    for arm in C.ARM_ORDER:
        curves[arm] = _curve(arm)
        run = C.read_json(C.RESULTS / f"{arm}_s0" / "run.json")
        label = (f"{arm}  (final {run['final']['valid_rmse_raw']:.4f}, "
                 f"train {run['final']['train_rmse_raw']:.4f})")
        axes[0].plot(curves[arm]["epoch"], curves[arm]["train"], color=colors[arm],
                     lw=1.6, label=label)
        axes[1].plot(curves[arm]["epoch"], curves[arm]["valid"], color=colors[arm],
                     lw=1.6, label=label)
        axes[1].scatter([run["best"]["epoch"]], [run["best"]["valid_rmse_raw"]],
                        color=colors[arm], s=18, zorder=5)
    axes[0].set_title("Train RMSE (raw target)")
    axes[1].set_title("Valid RMSE (raw target)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.3)
        ax.set_xlim(1, C.EPOCHS)
    axes[0].set_yscale("log")
    axes[1].axhline(C.REFERENCE["DICT-COUNT_s0"]["final_valid_rmse"], color="#555555",
                    ls="--", lw=1.0, label="DICT-COUNT s0 final 0.7828")
    axes[1].axhline(C.REFERENCE["RAW-GNN-V_s0"]["final_valid_rmse"], color="black",
                    ls="--", lw=1.0, label="RAW-GNN-V s0 final 0.6295")
    axes[1].axhline(C.BRANCH_A_FINAL_MAX, color="#cc4444", ls=":", lw=1.0,
                    label="branch A bound 0.680")
    axes[1].axhline(C.BRANCH_B_FINAL_MIN, color="#cc8844", ls=":", lw=1.0,
                    label="branch B bound 0.720")
    axes[1].set_ylim(0.5, 1.1)
    axes[0].legend(fontsize=7, loc="best")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.suptitle("local_role_nonlinear_e2e_pilot_v0 — four arms, seed 0, MolLipo Valid (420)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES / "training_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    C.write_json(C.ANALYSIS / "figure.json", {
        "path": str(path.relative_to(C.ROUND)),
        "sha256": C.sha256_file(path),
        "bytes": int(path.stat().st_size),
        "created_at": C.utcnow(),
    })
    C.log(f"figure {path} sha256 {C.sha256_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
