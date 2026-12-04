"""Result tables, curves, paired bootstrap and the frozen interpretive flags.

Outputs (all under ``analysis/``):

* ``main_metrics.csv`` / ``main_metrics.json`` -- the five-arm main table;
* ``training_curves.png`` -- all five full Train/Valid trajectories (+ A4 history);
* ``readout_decomposition.png`` -- Final/Last20 with the FULL reference band;
* ``comparisons.csv`` / ``comparisons.json`` -- the six required contrasts and
  the D×G interaction with 2000-resample paired 95% CIs;
* ``bootstrap.csv`` / ``bootstrap.json`` -- the same contrasts in the inherited
  layout;
* ``decision.json`` / ``summary.json`` -- WITHIN_PRACTICAL_MARGIN /
  OBSERVED_READOUT_LOSS flags, the FULL-vs-A4 reference check and totals.

No arm is selected, tuned or extended here.
"""

from __future__ import annotations

import csv
from typing import Any, Mapping, Sequence

import numpy as np

import ldr_common as C
import ldr_train as T
import gord_analyze as GA


def _curves(arm: str) -> list[dict[str, str]]:
    return T.read_curve(C.RESULTS / arm / "curve.csv")


def _row(arm: str) -> dict[str, Any]:
    run = C.read_json(C.RESULTS / arm / "run.json")
    curves = _curves(arm)
    last = curves[-1]
    return {
        "arm": arm,
        "enabled_blocks": list(C.ARM_BLOCKS[arm]),
        "disabled_blocks": [b for b in C.BLOCK_ORDER if b not in C.ARM_BLOCKS[arm]],
        "k": C.K,
        "n_parameters": run["parameters"]["n_parameters"],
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
        "init_parameter_sha256": run["init"]["parameter_state_sha256"],
        "mask_sha256": run["mask"]["mask_sha256"],
        "delta_final_vs_gx_history": float(run["final"]["valid_rmse_raw"] - C.GX_HISTORY_FINAL),
    }


def _predictions(arm: str) -> dict[str, np.ndarray]:
    with np.load(C.RESULTS / arm / "final_predictions.npz", allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _interaction_bootstrap(preds: Mapping[str, Mapping[str, np.ndarray]], *,
                           n_resamples: int, seed: int) -> dict[str, Any]:
    """Paired bootstrap of I = (R_SNG - R_FULL) - (R_SN - R_SND)."""
    names = ("SN-G", "FULL", "SN", "SN-D")
    aligned = []
    y = None
    for arm in names:
        p = preds[arm]
        if y is None:
            y = np.asarray(p["valid_y_raw"], dtype=np.float64)
        else:
            if not np.array_equal(np.asarray(p["valid_y_raw"]), y):
                raise RuntimeError("interaction rows are not aligned")
        aligned.append(np.asarray(p["valid_pred_raw"], dtype=np.float64))
    def point_of(sample_y, sample_preds):
        r = [C.rmse(p, sample_y) for p in sample_preds]
        return (r[0] - r[1]) - (r[2] - r[3])
    point = point_of(y, aligned)
    rng = np.random.default_rng(int(seed))
    n = int(y.size)
    draws = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        draws[i] = point_of(y[idx], [p[idx] for p in aligned])
    return {
        "definition": "(R_SN-G - R_FULL) - (R_SN - R_SN-D)",
        "point": float(point),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "p_interaction_gt_0": float(np.mean(draws > 0.0)),
        "n_resamples": int(n_resamples),
        "n_rows": n,
        "seed": int(seed),
    }


def _plot_training_curves(path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"FULL": "black", "S": "tab:red", "SN": "tab:orange",
              "SN-D": "tab:green", "SN-G": "tab:blue"}
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for arm in C.ARMS:
        curves = _curves(arm)
        epochs = [int(c["epoch"]) for c in curves]
        ax.plot(epochs, [float(c["valid_rmse_raw"]) for c in curves], color=colors[arm],
                linewidth=1.7, label=f"{arm} Valid")
        ax.plot(epochs, [float(c["train_rmse_raw"]) for c in curves], color=colors[arm],
                linewidth=0.9, linestyle=(0, (1, 2)), alpha=0.8)
    a4 = T.read_curve(C.A4_CURVE)
    ax.plot([int(c["epoch"]) for c in a4], [float(c["valid_rmse_raw"]) for c in a4],
            color="gray", linestyle="--", linewidth=1.2, label="A4 history Valid")
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE (raw target)")
    ax.set_title("Readout decomposition: solid = Valid, dotted = Train")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_decomposition(rows: Sequence[Mapping[str, Any]], decision: Mapping[str, Any], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full = next(r for r in rows if r["arm"] == "FULL")
    arms = [r["arm"] for r in rows]
    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(x, [r["final_valid"] for r in rows], "o", color="tab:blue", label="Final Valid")
    ax.plot(x, [r["last20_valid"] for r in rows], "s", color="tab:green", label="Last20 Valid")
    ax.fill_between([-0.5, len(arms) - 0.5],
                    full["final_valid"] - C.TOLERANCE, full["final_valid"] + C.TOLERANCE,
                    color="tab:blue", alpha=0.10, label="FULL ± 0.020 (Final)")
    ax.axhline(full["final_valid"], color="tab:blue", linestyle=":", linewidth=0.9)
    ax.axhline(C.GX_HISTORY_FINAL, color="gray", linestyle="--", linewidth=1.0,
               label="GX-EGO2 history final 0.6058")
    for i, r in enumerate(rows):
        ax.annotate(f"{r['final_valid']:.3f}", (i, r["final_valid"]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Valid RMSE (raw target)")
    ax.set_title("Final / Last20 Valid RMSE (FULL = reference)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze() -> dict[str, Any]:
    rows = [_row(arm) for arm in C.ARMS if (C.RESULTS / arm / "run.json").is_file()]
    completed = {r["arm"] for r in rows}
    missing = [a for a in C.ARM_ORDER if a not in completed]
    if "FULL" not in completed:
        raise RuntimeError("FULL must be completed before the comparison table")
    by_arm = {r["arm"]: r for r in rows}
    full = by_arm["FULL"]
    preds = {r["arm"]: _predictions(r["arm"]) for r in rows}
    for arm in completed:
        if not np.array_equal(preds[arm]["valid_row_id"], preds["FULL"]["valid_row_id"]):
            raise RuntimeError(f"{arm}: valid rows are not aligned with FULL")
    for row in rows:
        row["delta_final_vs_full"] = row["final_valid"] - full["final_valid"]
        row["delta_last20_vs_full"] = row["last20_valid"] - full["last20_valid"]
        row["flag"] = ("WITHIN_PRACTICAL_MARGIN"
                       if bool(row["delta_final_vs_full"] <= C.TOLERANCE
                               and row["delta_last20_vs_full"] <= C.TOLERANCE)
                       else "OBSERVED_READOUT_LOSS")
    # six required comparisons (positive = second arm lower RMSE)
    comparisons: dict[str, Any] = {}
    for first, second, label in C.COMPARISONS:
        if first not in completed or second not in completed:
            comparisons[f"{first} vs {second}"] = {"status": "missing", "label": label}
            continue
        a = preds[first]
        b = preds[second]
        point = C.rmse(a["valid_pred_raw"], a["valid_y_raw"]) - C.rmse(b["valid_pred_raw"], b["valid_y_raw"])
        boot = GA.paired_bootstrap(a["valid_pred_raw"], b["valid_pred_raw"], a["valid_y_raw"],
                                   n_resamples=C.BOOTSTRAP["n_resamples"], seed=C.BOOTSTRAP["seed"])
        comparisons[f"{first} vs {second}"] = {
            "label": label,
            "first": first, "second": second,
            "point": float(point),
            "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
            "p_delta_gt_0": boot["p_delta_gt_0"],
            "n_resamples": boot["n_resamples"], "n_rows": boot["n_rows"],
            "seed": boot["seed"],
            "interpretation_direction": "positive = the second arm has lower Final Valid RMSE",
        }
    interaction = _interaction_bootstrap(preds, n_resamples=C.BOOTSTRAP["n_resamples"],
                                         seed=C.BOOTSTRAP["seed"]) if "SN-G" in completed else {
        "status": "missing"}
    # reference check
    reference = {
        "historical_a4": dict(C.HISTORY_A4),
        "full": {"best": full["best_valid"], "final": full["final_valid"],
                 "last20": full["last20_valid"]},
        "delta_final": full["final_valid"] - C.HISTORY_A4["final"],
        "delta_last20": full["last20_valid"] - C.HISTORY_A4["last20"],
        "tolerance": C.TOLERANCE,
        "reference_mismatch": bool(abs(full["final_valid"] - C.HISTORY_A4["final"]) > C.TOLERANCE
                                   or abs(full["last20_valid"] - C.HISTORY_A4["last20"]) > C.TOLERANCE),
    }
    rows.sort(key=lambda r: C.ARM_ORDER.index(r["arm"]))
    keys = ["arm", "enabled_blocks", "disabled_blocks", "k", "n_parameters", "best_valid",
            "best_epoch", "final_valid", "train_rmse_at_final", "last20_valid",
            "delta_final_vs_full", "delta_last20_vs_full", "delta_final_vs_gx_history",
            "flag", "gpu_hours", "seconds_total", "epochs_run", "batch_order_sha256",
            "init_parameter_sha256", "mask_sha256"]
    C.atomic_write_text(C.ANALYSIS / "main_metrics.csv",
                        ",".join(keys) + "\n" + "\n".join(
                            ",".join("" if r.get(k) is None else str(r.get(k)) for k in keys)
                            for r in rows) + "\n")
    C.write_json(C.ANALYSIS / "main_metrics.json", {
        "rows": rows, "missing_arms": missing, "test_accessed": False,
        "note": "FULL is this round's matched reference arm, not a recovered strong baseline",
    })
    C.write_json(C.ANALYSIS / "comparisons.json", {
        "metric": "Final Valid raw-target RMSE difference",
        "comparisons": comparisons,
        "interaction": interaction,
        "bootstrap": {"n_resamples": C.BOOTSTRAP["n_resamples"], "seed": C.BOOTSTRAP["seed"],
                      "pairing": "per Valid row, aligned predictions",
                      "note": "validation-set row resampling uncertainty only, not seed variability"},
        "test_accessed": False,
    })
    comp_rows = [{"comparison": name, **{k: v for k, v in entries.items()
                                         if k in ("label", "point", "ci_low", "ci_high", "p_delta_gt_0")}}
                 for name, entries in comparisons.items() if "point" in entries]
    C.atomic_write_text(C.ANALYSIS / "comparisons.csv",
                        "comparison,label,point,ci_low,ci_high,p_delta_gt_0\n" +
                        "\n".join(f"{r['comparison']},\"{r['label']}\",{r['point']},{r['ci_low']},"
                                  f"{r['ci_high']},{r['p_delta_gt_0']}" for r in comp_rows) + "\n")
    boot_rows = {}
    for name, entries in comparisons.items():
        if "point" in entries:
            boot_rows[name] = {"point": entries["point"], "ci_low": entries["ci_low"],
                               "ci_high": entries["ci_high"], "p_delta_gt_0": entries["p_delta_gt_0"],
                               "n_resamples": entries["n_resamples"], "n_rows": entries["n_rows"],
                               "seed": entries["seed"]}
    C.write_json(C.ANALYSIS / "bootstrap.json", {
        "metric": "Final Valid raw-target RMSE difference (first - second)",
        "rows": boot_rows, "interaction": interaction, "test_accessed": False,
    })
    C.atomic_write_text(C.ANALYSIS / "bootstrap.csv",
                        "comparison,point,ci_low,ci_high,p_delta_gt_0,n_resamples\n" +
                        "\n".join(f"{name},{v['point']},{v['ci_low']},{v['ci_high']},"
                                  f"{v['p_delta_gt_0']},{v['n_resamples']}"
                                  for name, v in boot_rows.items()) + "\n")
    decision = {
        "round_id": C.ROUND_ID,
        "created_at": C.utcnow(),
        "reference_arm": C.ARM_REFERENCE,
        "tolerance": C.TOLERANCE,
        "tolerance_note": "exploratory practical band, not a statistical equivalence threshold",
        "flags": {r["arm"]: {
            "flag": r["flag"], "delta_final_vs_full": r["delta_final_vs_full"],
            "delta_last20_vs_full": r["delta_last20_vs_full"],
            "final_within": bool(r["delta_final_vs_full"] <= C.TOLERANCE),
            "last20_within": bool(r["delta_last20_vs_full"] <= C.TOLERANCE),
        } for r in rows},
        "reference_check": reference,
        "comparisons": comparisons,
        "interaction": interaction,
        "gx_history_final": C.GX_HISTORY_FINAL,
        "delta_vs_gx_history": {r["arm"]: r["delta_final_vs_gx_history"] for r in rows},
        "completed_arms": sorted(completed, key=C.ARM_ORDER.index),
        "missing_arms": missing,
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "decision.json", decision)
    _plot_training_curves(C.ANALYSIS / "training_curves.png")
    _plot_decomposition(rows, decision, C.ANALYSIS / "readout_decomposition.png")
    total_gpu = float(sum(r["gpu_hours"] for r in rows))
    setup_parts: dict[str, float] = {}
    if (C.ANALYSIS / "checks_summary_pretrain.json").is_file():
        setup_parts["checks_pretrain"] = float(
            C.read_json(C.ANALYSIS / "checks_summary_pretrain.json").get("seconds", 0.0))
    if (C.ANALYSIS / "timing.json").is_file():
        timing = C.read_json(C.ANALYSIS / "timing.json")
        setup_parts["timing_precheck"] = float(
            sum(v["seconds"] for v in timing["per_arm"].values()))
    summary = {
        "round_id": C.ROUND_ID,
        "created_at": C.utcnow(),
        "arms": {r["arm"]: {"enabled_blocks": r["enabled_blocks"],
                            "best_valid": r["best_valid"], "final_valid": r["final_valid"],
                            "last20_valid": r["last20_valid"],
                            "train_rmse_at_final": r["train_rmse_at_final"],
                            "delta_final_vs_full": r["delta_final_vs_full"],
                            "flag": r["flag"], "gpu_hours": r["gpu_hours"]} for r in rows},
        "total_gpu_hours_arms": total_gpu,
        "setup_seconds": setup_parts,
        "total_gpu_hours_round": total_gpu + float(sum(setup_parts.values())) / 3600.0,
        "budget": dict(C.BUDGET),
        "reference_check": reference,
        "missing_arms": missing,
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"analyze: {len(rows)} arms, total {summary['total_gpu_hours_round']:.4f} A100-h "
          f"({total_gpu:.4f} training)")
    return summary
