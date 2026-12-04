"""Result tables, curves, paired bootstrap and the frozen interpretive flags.

Outputs (all under ``analysis/``):

* ``main_metrics.csv`` / ``main_metrics.json`` -- the single main table;
* ``curves_A.png`` / ``curves_B.png`` -- K vs Best/Final/Last20 per family;
* ``training_curves.png`` -- every arm's full Train/Valid trajectory;
* ``bootstrap.json`` / ``bootstrap.csv`` -- Final Valid delta vs the family
  K=128 reference with a 2000-resample paired 95% CI (data-resampling
  uncertainty only, not training-seed variability);
* ``decision.json`` / ``summary.json`` -- the frozen LOW_DIMENSION_SIGNAL /
  COMPRESSION_LOSS flags and the descriptive coordinate check.

No arm is selected, tuned or extended here.
"""

from __future__ import annotations

import csv
from typing import Any, Mapping, Sequence

import numpy as np

import gord_common as C


def _curves(arm: str) -> list[dict[str, str]]:
    path = C.RESULTS / arm / "curve.csv"
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _row(arm: str) -> dict[str, Any]:
    run = C.read_json(C.RESULTS / arm / "run.json")
    curves = _curves(arm)
    last = curves[-1]
    return {
        "arm": arm,
        "family": C.ARM_FAMILY[arm],
        "k": C.ARM_K[arm],
        "n_parameters": run["parameters"]["n_parameters"],
        "bottleneck_parameters": run["parameters"]["bottleneck_parameters"],
        "head_parameters": run["parameters"]["head_parameters"],
        "best_valid": float(run["best"]["valid_rmse_raw"]),
        "best_epoch": int(run["best"]["epoch"]),
        "train_rmse_at_best": float(run["best"]["train_rmse_raw"]),
        "final_valid": float(run["final"]["valid_rmse_raw"]),
        "train_rmse_at_final": float(last["train_rmse_raw"]),
        "last20_valid": float(run["last20"]["valid_rmse_raw"]),
        "epochs_run": int(run["epochs_run"]),
        "gpu_hours": float(run["gpu_hours"]),
        "seconds_total": float(run["seconds_total"]),
        "batch_order_sha256": run["batch_order_sha256"],
        "init_sha256": run["init"]["state_sha256"],
        "head_init_sha256": run["init"]["head_sha256"],
        "bottleneck_init_sha256": run["init"]["bottleneck_sha256"],
    }


def _predictions(arm: str) -> dict[str, np.ndarray]:
    with np.load(C.RESULTS / arm / "final_predictions.npz", allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def paired_bootstrap(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, *,
                     n_resamples: int, seed: int) -> dict[str, Any]:
    """Paired bootstrap of the RMSE difference (a - b), rows resampled with replacement."""
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = int(y.size)
    if not (pred_a.size == pred_b.size == n):
        raise RuntimeError("paired bootstrap needs aligned predictions")
    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_resamples), dtype=np.float64)
    point = C.rmse(pred_a, y) - C.rmse(pred_b, y)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        ya = y[idx]
        deltas[i] = C.rmse(pred_a[idx], ya) - C.rmse(pred_b[idx], ya)
    return {
        "point": float(point),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_delta_gt_0": float(np.mean(deltas > 0.0)),
        "n_resamples": int(n_resamples),
        "n_rows": n,
        "seed": int(seed),
    }


def _k_axis(ax, ks: Sequence[int]):
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(k) for k in ks])


def _plot_k_curves(rows: Sequence[Mapping[str, Any]], family: str, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fam = [r for r in rows if r["family"] == family]
    fam.sort(key=lambda r: r["k"])
    ks = [r["k"] for r in fam]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for key, label, marker, style in (("best_valid", "Best Valid", "o", "-"),
                                      ("final_valid", "Final Valid", "s", "--"),
                                      ("last20_valid", "Last20 Valid", "^", "-.")):
        ax.plot(range(len(ks)), [r[key] for r in fam], marker=marker, label=label,
                linewidth=1.6, linestyle=style)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("bottleneck width K")
    ax.set_ylabel("Valid RMSE (raw target)")
    ax.set_title(f"Family {family}: K vs Valid RMSE")
    ax.grid(alpha=0.3)
    ax.axhline(C.HISTORY["GX-EGO2-s0"]["final"], color="gray", linestyle=":", linewidth=1.0,
               label="GX-EGO2-s0 historical final")
    ax.axhline(C.BEST_VALID_COORDINATE, color="black", linestyle="--", linewidth=0.8,
               label="0.600 coordinate")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_training_curves(rows: Sequence[Mapping[str, Any]], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), sharey=True)
    for ax, family in zip(axes, ("A", "B")):
        fam = sorted([r for r in rows if r["family"] == family], key=lambda r: r["k"])
        styles = ["-", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (6, 1, 1, 1, 1, 1))]
        colors = ["tab:blue", "tab:green", "tab:purple", "tab:pink", "tab:brown"]
        for i, row in enumerate(fam):
            curves = _curves(row["arm"])
            epochs = [int(c["epoch"]) for c in curves]
            ax.plot(epochs, [float(c["valid_rmse_raw"]) for c in curves],
                    linewidth=1.4, color=colors[i % len(colors)],
                    linestyle=styles[i % len(styles)], label=f"{row['arm']} valid")
            ax.plot(epochs, [float(c["train_rmse_raw"]) for c in curves],
                    linewidth=1.0, color=colors[i % len(colors)],
                    linestyle=(0, (1, 2)), alpha=0.75)
        ax.set_title(f"Family {family} (solid = Valid, dotted = Train)")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("RMSE (raw target)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def analyze() -> dict[str, Any]:
    rows = [_row(arm) for arm in C.ARMS if (C.RESULTS / arm / "run.json").is_file()]
    completed = {r["arm"] for r in rows}
    missing = [a for a in C.ARM_ORDER if a not in completed]
    if not rows:
        raise RuntimeError("no completed arms to analyze")
    # reference rows (fall back to the K=128 arm of the family)
    refs = {}
    for family, ref_arm in C.FAMILY_REFERENCE.items():
        refs[family] = next((r for r in rows if r["arm"] == ref_arm), None)
    # deltas vs the family K=128 reference
    preds = {r["arm"]: _predictions(r["arm"]) for r in rows}
    boot: dict[str, Any] = {}
    for row in rows:
        ref = refs[row["family"]]
        if ref is None:
            row["delta_final_vs_family_k128"] = None
            row["delta_last20_vs_family_k128"] = None
            row["delta_best_vs_family_k128"] = None
            continue
        row["delta_final_vs_family_k128"] = row["final_valid"] - ref["final_valid"]
        row["delta_last20_vs_family_k128"] = row["last20_valid"] - ref["last20_valid"]
        row["delta_best_vs_family_k128"] = row["best_valid"] - ref["best_valid"]
        if ref["arm"] == row["arm"]:
            boot[row["arm"]] = {"reference": ref["arm"], "point": 0.0, "ci_low": 0.0,
                                "ci_high": 0.0, "p_delta_gt_0": 0.0,
                                "n_resamples": C.BOOTSTRAP["n_resamples"],
                                "n_rows": int(preds[row["arm"]]["valid_y_raw"].size),
                                "seed": C.BOOTSTRAP["seed"]}
            continue
        a = preds[row["arm"]]
        b = preds[ref["arm"]]
        if not np.array_equal(a["valid_row_id"], b["valid_row_id"]):
            raise RuntimeError(f"row ids of {row['arm']} and {ref['arm']} are not aligned")
        boot[row["arm"]] = {"reference": ref["arm"], **paired_bootstrap(
            a["valid_pred_raw"], b["valid_pred_raw"], a["valid_y_raw"],
            n_resamples=C.BOOTSTRAP["n_resamples"], seed=C.BOOTSTRAP["seed"])}
    # frozen flags for every non-zero K
    flags: dict[str, Any] = {}
    for row in rows:
        if row["k"] == 0:
            flags[row["arm"]] = {"flag": "CONTROL_ONLY", "tolerance": C.LOW_DIM_TOLERANCE}
            continue
        delta_final = row.get("delta_final_vs_family_k128")
        delta_last20 = row.get("delta_last20_vs_family_k128")
        if delta_final is None or delta_last20 is None:
            flags[row["arm"]] = {"flag": "NO_REFERENCE", "tolerance": C.LOW_DIM_TOLERANCE}
            continue
        signal = bool(delta_final <= C.LOW_DIM_TOLERANCE and delta_last20 <= C.LOW_DIM_TOLERANCE)
        flags[row["arm"]] = {
            "flag": "LOW_DIMENSION_SIGNAL" if signal else "COMPRESSION_LOSS",
            "tolerance": C.LOW_DIM_TOLERANCE,
            "delta_final": float(delta_final),
            "delta_last20": float(delta_last20),
            "final_within_tolerance": bool(delta_final <= C.LOW_DIM_TOLERANCE),
            "last20_within_tolerance": bool(delta_last20 <= C.LOW_DIM_TOLERANCE),
            "best_valid_at_most_coordinate": bool(row["best_valid"] <= C.BEST_VALID_COORDINATE),
            "coordinate": C.BEST_VALID_COORDINATE,
        }
    rows.sort(key=lambda r: (r["family"], r["k"]))
    # outputs
    keys = ["arm", "family", "k", "n_parameters", "bottleneck_parameters", "head_parameters",
            "best_valid", "best_epoch", "train_rmse_at_best", "final_valid",
            "train_rmse_at_final", "last20_valid", "delta_best_vs_family_k128",
            "delta_final_vs_family_k128", "delta_last20_vs_family_k128", "gpu_hours",
            "seconds_total", "epochs_run", "batch_order_sha256", "init_sha256"]
    C.atomic_write_text(C.ANALYSIS / "main_metrics.csv",
                        ",".join(keys) + "\n" + "\n".join(
                            ",".join("" if r.get(k) is None else str(r.get(k)) for k in keys) for r in rows) + "\n")
    C.write_json(C.ANALYSIS / "main_metrics.json", {"rows": rows, "missing_arms": missing,
                                                    "test_accessed": False})
    C.write_json(C.ANALYSIS / "bootstrap.json", {
        "metric": "final Valid RMSE difference (arm - family K=128 reference)",
        "cluster": "none (paired per-molecule resampling of the 420 Valid rows)",
        "note": "reflects verification-set resampling uncertainty only, not training-seed variability",
        "rows": boot,
        "test_accessed": False,
    })
    C.atomic_write_text(C.ANALYSIS / "bootstrap.csv",
                        "arm,reference,point,ci_low,ci_high,p_delta_gt_0,n_resamples\n" + "\n".join(
                            f"{arm},{b['reference']},{b['point']},{b['ci_low']},{b['ci_high']},"
                            f"{b['p_delta_gt_0']},{b['n_resamples']}" for arm, b in boot.items()) + "\n")
    _plot_k_curves(rows, "A", C.ANALYSIS / "curves_A.png")
    _plot_k_curves(rows, "B", C.ANALYSIS / "curves_B.png")
    _plot_training_curves(rows, C.ANALYSIS / "training_curves.png")
    # supplementary comparisons
    by_arm = {r["arm"]: r for r in rows}
    comparisons: dict[str, Any] = {}
    if "A0" in by_arm and "A128" in by_arm:
        comparisons["a0_vs_a128"] = {
            "a0_final": by_arm["A0"]["final_valid"], "a128_final": by_arm["A128"]["final_valid"],
            "delta_final": by_arm["A0"]["final_valid"] - by_arm["A128"]["final_valid"],
            "a0_best": by_arm["A0"]["best_valid"], "a128_best": by_arm["A128"]["best_valid"],
            "delta_best": by_arm["A0"]["best_valid"] - by_arm["A128"]["best_valid"],
            **{f"a0_minus_a{k}": by_arm["A0"]["final_valid"] - by_arm[f"A{k}"]["final_valid"]
               for k in (1, 4, 16) if f"A{k}" in by_arm},
        }
    if "A128" in by_arm and "B128" in by_arm:
        comparisons["a128_vs_b128"] = {
            "a128_final": by_arm["A128"]["final_valid"], "b128_final": by_arm["B128"]["final_valid"],
            "delta_final": by_arm["B128"]["final_valid"] - by_arm["A128"]["final_valid"],
            "a128_best": by_arm["A128"]["best_valid"], "b128_best": by_arm["B128"]["best_valid"],
            "delta_best": by_arm["B128"]["best_valid"] - by_arm["A128"]["best_valid"],
            "bootstrap": boot.get("B128"),
        }
    if "A128" in by_arm:
        comparisons["a128_vs_history"] = {
            "a128_final": by_arm["A128"]["final_valid"],
            "history_gx_ego2_final": C.HISTORY["GX-EGO2-s0"]["final"],
            "delta_final_vs_history": by_arm["A128"]["final_valid"] - C.HISTORY["GX-EGO2-s0"]["final"],
            "a128_best": by_arm["A128"]["best_valid"],
            "history_gx_ego2_best": C.HISTORY["GX-EGO2-s0"]["best"],
            "delta_best_vs_history": by_arm["A128"]["best_valid"] - C.HISTORY["GX-EGO2-s0"]["best"],
        }
    # totals
    total_gpu_hours = float(sum(r["gpu_hours"] for r in rows))
    setup = 0.0
    setup_parts: dict[str, float] = {}
    if C.CACHE_MANIFEST.is_file():
        setup_parts["cache"] = float(C.read_json(C.CACHE_MANIFEST).get("cache_seconds", 0.0))
    for tag in ("pretrain", "post"):
        path = C.ANALYSIS / f"checks_summary_{tag}.json"
        if path.is_file():
            setup_parts[f"checks_{tag}"] = float(C.read_json(path).get("seconds", 0.0))
    if (C.ANALYSIS / "timing.json").is_file():
        setup_parts["timing_precheck"] = float(
            C.read_json(C.ANALYSIS / "timing.json")["extrapolated_training_seconds"] * 0.0
            + sum(v["seconds"] for v in C.read_json(C.ANALYSIS / "timing.json")["per_arm"].values()))
    setup = float(sum(setup_parts.values()))
    decision = {
        "round_id": C.ROUND_ID,
        "created_at": C.utcnow(),
        "tolerance": C.LOW_DIM_TOLERANCE,
        "tolerance_note": "exploratory practical band, not a statistical equivalence threshold",
        "flags": flags,
        "best_valid_coordinate": C.BEST_VALID_COORDINATE,
        "arms_below_coordinate": [r["arm"] for r in rows if r["best_valid"] <= C.BEST_VALID_COORDINATE],
        "comparisons": comparisons,
        "completed_arms": sorted(completed),
        "missing_arms": missing,
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "decision.json", decision)
    summary = {
        "round_id": C.ROUND_ID,
        "created_at": C.utcnow(),
        "arms": {r["arm"]: {"k": r["k"], "family": r["family"], "best_valid": r["best_valid"],
                            "final_valid": r["final_valid"], "last20_valid": r["last20_valid"],
                            "train_rmse_at_final": r["train_rmse_at_final"],
                            "gpu_hours": r["gpu_hours"], "flag": flags[r["arm"]]["flag"]}
                 for r in rows},
        "total_gpu_hours_arms": total_gpu_hours,
        "setup_seconds": setup_parts,
        "setup_gpu_hours": setup / 3600.0,
        "total_gpu_hours": total_gpu_hours + setup / 3600.0,
        "budget": dict(C.BUDGET),
        "missing_arms": missing,
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"analyze: {len(rows)} arms, total {summary['total_gpu_hours']:.4f} A100-h "
          f"({total_gpu_hours:.4f} training + {setup / 3600.0:.4f} setup)")
    return summary
