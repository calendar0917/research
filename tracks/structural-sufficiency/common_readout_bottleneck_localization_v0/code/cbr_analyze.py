"""Post-training analysis: four-row main table, paired scaffold bootstrap, decision.

Only the full-set main metric and the necessary curve comparisons are computed;
there is no subgroup / attribution / structure-deletion analysis in this round.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402

import cbr_common as C  # noqa: E402
import cbr_data as D  # noqa: E402
import cbr_models as M  # noqa: E402
import cbr_train as T  # noqa: E402

BOOTSTRAP_SEED = 1703
BOOTSTRAP_N = 2000


def _torch():
    import torch

    return torch


def arm_dir(arm: str) -> Path:
    return C.RESULTS / arm.replace("-", "_")


def load_arm(arm: str) -> dict[str, Any]:
    path = arm_dir(arm)
    traj = C.read_json(path / "trajectory.json")
    run = C.read_json(path / "run.json")
    with np.load(path / "best_predictions.npz") as handle:
        best = {key: handle[key] for key in handle.files}
    with np.load(path / "final_predictions.npz") as handle:
        final = {key: handle[key] for key in handle.files}
    return {"arm": arm, "dir": path, "trajectory": traj, "run": run, "best": best, "final": final}


# ---------------------------------------------------------------------------
# prediction alignment / identity
# ---------------------------------------------------------------------------


def check_predictions(b, arms: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "aligned_valid_predictions", "dataset": b.dataset}
    order, valid_ids, valid_targets = T.split_targets(b, "valid")
    per_arm: dict[str, Any] = {}
    for name, data in arms.items():
        best = data["best"]
        entry: dict[str, Any] = {}
        entry["row_ids_ascending"] = bool(np.all(np.diff(best["row_id"]) > 0))
        entry["row_ids_match_official_valid"] = bool(np.array_equal(best["row_id"], valid_ids))
        entry["targets_match_official_valid"] = bool(np.array_equal(best["y_raw"], valid_targets))
        rmse_stored = float(data["trajectory"]["best"]["valid_rmse_raw"])
        rmse_recomputed = C.rmse(best["pred_raw"], best["y_raw"])
        entry["best_valid_rmse_stored"] = rmse_stored
        entry["best_valid_rmse_recomputed"] = rmse_recomputed
        entry["best_rmse_consistent"] = bool(abs(rmse_stored - rmse_recomputed) < 1e-12)
        # independent replay: best checkpoint -> fresh model -> aligned Valid eval
        model = M.build_arms(b)[name]
        state = _torch().load(data["dir"] / "checkpoint_best_val.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"], strict=True)
        replayed = T.evaluate(model, b, "valid", "cpu")
        entry["checkpoint_epoch"] = int(state["epoch"])
        replay_close = {
            "max_abs_diff": float(np.max(np.abs(replayed["pred_std"] - best["pred_std"]))),
            "rmse": float(replayed["rmse_raw"]),
            "stored_rmse": rmse_stored,
        }
        replay_close["pass"] = bool(replay_close["max_abs_diff"] < 1e-5
                                    and abs(replay_close["rmse"] - rmse_stored) < 1e-9)
        entry["independent_replay"] = replay_close
        entry["train_predictions_present"] = bool("train_row_id" in best)
        entry["train_row_ids_match_official"] = bool(
            np.array_equal(best["train_row_id"], np.sort(b.row_ids_sorted("train")[1])))
        entry["pass"] = bool(
            entry["row_ids_ascending"] and entry["row_ids_match_official_valid"]
            and entry["targets_match_official_valid"] and entry["best_rmse_consistent"]
            and replay_close["pass"] and entry["train_row_ids_match_official"]
        )
        per_arm[name] = entry
    l_best = arms["L-COMMON"]["best"]
    gx_best = arms["GX-COMMON"]["best"]
    identical_inputs = {
        "row_ids_equal": bool(np.array_equal(l_best["row_id"], gx_best["row_id"])),
        "targets_equal": bool(np.array_equal(l_best["y_raw"], gx_best["y_raw"])),
    }
    out["per_arm"] = per_arm
    out["cross_arm_alignment"] = identical_inputs
    out["pass"] = bool(all(v["pass"] for v in per_arm.values()) and all(identical_inputs.values()))
    return out


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def scaffolds(smiles: Sequence[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    labels = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"unparsable valid SMILES: {smi!r}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        labels.append(scaffold if scaffold else "ACYCLIC")
    return np.asarray(labels, dtype=object)


def paired_bootstrap(l_errors: np.ndarray, gx_errors: np.ndarray, clusters: np.ndarray,
                     *, n_resamples: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique = np.unique(clusters)
    index = {c: np.where(clusters == c)[0] for c in unique}
    stats = {"rmse_l": [], "rmse_gx": [], "delta": []}
    for _ in range(int(n_resamples)):
        picked = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index[c] for c in picked])
        rmse_l = float(np.sqrt(np.mean(l_errors[rows])))
        rmse_gx = float(np.sqrt(np.mean(gx_errors[rows])))
        stats["rmse_l"].append(rmse_l)
        stats["rmse_gx"].append(rmse_gx)
        stats["delta"].append(rmse_l - rmse_gx)
    out = {}
    for key, values in stats.items():
        arr = np.asarray(values)
        out[key] = {
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "point": (float(np.sqrt(np.mean(l_errors))) if key == "rmse_l"
                      else float(np.sqrt(np.mean(gx_errors))) if key == "rmse_gx"
                      else float(np.sqrt(np.mean(l_errors)) - np.sqrt(np.mean(gx_errors)))),
        }
    out["delta"]["p_delta_positive"] = float(np.mean(np.asarray(stats["delta"]) > 0))
    out["n_clusters"] = int(unique.size)
    out["cluster_sizes"] = {
        "max": int(max(len(v) for v in index.values())),
        "mean": float(np.mean([len(v) for v in index.values()])),
        "singletons": int(sum(1 for v in index.values() if len(v) == 1)),
    }
    out["n_resamples"] = int(n_resamples)
    out["seed"] = int(seed)
    return out


# ---------------------------------------------------------------------------
# tables / decision
# ---------------------------------------------------------------------------


def historical_reference() -> dict[str, Any]:
    ref = {}
    for name, payload in C.HISTORICAL.items():
        row = C.historical_row(name)
        consistent = {
            "valid_rmse_raw": abs(float(row["valid_rmse_raw"]) - payload["best_valid_rmse_raw"]) < 1e-12,
            "selected_epoch": int(float(row["selected_epoch"])) == payload["best_epoch"],
            "final_valid_rmse_raw": abs(float(row["final_valid_rmse_raw"]) - payload["final_valid_rmse_raw"]) < 1e-12,
            "last20_valid_rmse_raw": abs(float(row["last20_valid_rmse_raw"]) - payload["last20_valid_rmse_raw"]) < 1e-12,
            "n_parameters": int(float(row["n_parameters"])) == payload["n_parameters"],
        }
        if not all(consistent.values()):
            raise RuntimeError(f"historical stage1.csv row for {name} disagrees with the frozen constants")
        ref[name] = {**payload, "stage1_csv_consistent": consistent}
    return ref


def main_table(arms: Mapping[str, dict[str, Any]], hist: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ref_name in ("L-native", "Gx-native"):
        payload = hist[ref_name]
        rows.append({
            "Model": ref_name,
            "Encoder params": int(payload["encoder_params"]),
            "Reader params": int(payload["reader_params"]),
            "Best Valid RMSE": float(payload["best_valid_rmse_raw"]),
            "Best epoch": int(payload["best_epoch"]),
            "Final Valid RMSE": float(payload["final_valid_rmse_raw"]),
            "Train RMSE@best": float(payload["train_rmse_raw_at_best"]),
            "GPU-h": float(payload["gpu_seconds_total"]) / 3600.0,
            "Last20 Valid RMSE": float(payload["last20_valid_rmse_raw"]),
            "Source": "historical Rf (stage1.csv), not re-run this round",
        })
    for name in C.ARMS:
        data = arms[name]
        traj = data["trajectory"]
        rows.append({
            "Model": name,
            "Encoder params": int(traj["parameters"]["encoder_params"]),
            "Reader params": int(traj["parameters"]["reader_params"]),
            "Best Valid RMSE": float(traj["best"]["valid_rmse_raw"]),
            "Best epoch": int(traj["best"]["epoch"]),
            "Final Valid RMSE": float(traj["final"]["valid_rmse_raw"]),
            "Train RMSE@best": float(traj["best"]["train_rmse_raw"]),
            "GPU-h": float(traj["gpu_hours"]),
            "Last20 Valid RMSE": float(traj["last20"]["valid_rmse_raw"]),
            "Source": "this round (seed 0, Rf, Train+Valid only)",
        })
    return rows


def write_main_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import io

    keys = ["Model", "Encoder params", "Reader params", "Best Valid RMSE", "Best epoch",
            "Final Valid RMSE", "Train RMSE@best", "GPU-h", "Last20 Valid RMSE", "Source"]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(keys)
    for row in rows:
        cells = []
        for key in keys:
            value = row[key]
            cells.append(f"{value:.10f}" if isinstance(value, float) else value)
        writer.writerow(cells)
    C.atomic_write_text(path, buffer.getvalue())


def curves_table(arms: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in C.ARMS:
        for row in arms[name]["trajectory"]["curves"]:
            rows.append({
                "arm": name,
                "epoch": int(row["epoch"]),
                "train_rmse_raw": float(row["train_rmse_raw"]),
                "valid_rmse_raw": float(row["valid_rmse_raw"]),
                "lr": float(row["lr"]),
                "epoch_seconds": float(row["epoch_seconds"]),
            })
    return rows


def write_curves_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    keys = ["arm", "epoch", "train_rmse_raw", "valid_rmse_raw", "lr", "epoch_seconds"]
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(f"{row[k]:.10f}" if isinstance(row[k], float) else str(row[k]) for k in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def plot_curves(path: Path, arms: Mapping[str, dict[str, Any]], hist: Mapping[str, Any]) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for name in C.ARMS:
        curves = arms[name]["trajectory"]["curves"]
        epochs = [row["epoch"] for row in curves]
        axes[0].plot(epochs, [row["valid_rmse_raw"] for row in curves], label=f"{name}", lw=1.2)
        axes[1].plot(epochs, [row["train_rmse_raw"] for row in curves], label=f"{name}", lw=1.0)
    for ax, title, hist_key in ((axes[0], "Valid RMSE (raw)", "best_valid_rmse_raw"),
                                (axes[1], "Train RMSE (raw at each epoch's own value)", "train_rmse_raw_at_best")):
        for ref_name, style in (("L-native", ":"), ("Gx-native", "--")):
            ax.axhline(float(hist[ref_name][hist_key]), color="gray", ls=style, lw=1.0,
                       label=f"{ref_name} historical {hist_key}" if ax is axes[0] else None)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"path": str(path.relative_to(C.ROUND)), "note": "dotted/dashed grey = historical native best Valid RMSE"}


def decision(rows: Sequence[Mapping[str, Any]], deltas: Mapping[str, Any]) -> dict[str, Any]:
    """Thresholds are this round's engineering decision scale, not an equivalence test."""
    hist = {row["Model"]: row for row in rows if row["Source"].startswith("historical")}
    new = {row["Model"]: row for row in rows if not row["Source"].startswith("historical")}
    l_h, gx_h = hist["L-native"], hist["Gx-native"]
    l_c, gx_c = new["L-COMMON"], new["GX-COMMON"]

    def metrics(metric: str) -> dict[str, float]:
        if metric == "best":
            return {
                "gx_regression": gx_c["Best Valid RMSE"] - gx_h["Best Valid RMSE"],
                "l_improvement": l_h["Best Valid RMSE"] - l_c["Best Valid RMSE"],
                "d_common": l_c["Best Valid RMSE"] - gx_c["Best Valid RMSE"],
                "d_old": l_h["Best Valid RMSE"] - gx_h["Best Valid RMSE"],
                "l_minus_gx_common": l_c["Best Valid RMSE"] - gx_c["Best Valid RMSE"],
            }
        if metric == "final":
            return {
                "gx_regression": gx_c["Final Valid RMSE"] - gx_h["Final Valid RMSE"],
                "l_improvement": l_h["Final Valid RMSE"] - l_c["Final Valid RMSE"],
                "d_common": l_c["Final Valid RMSE"] - gx_c["Final Valid RMSE"],
                "d_old": l_h["Final Valid RMSE"] - gx_h["Final Valid RMSE"],
                "l_minus_gx_common": l_c["Final Valid RMSE"] - gx_c["Final Valid RMSE"],
            }
        return {
            "gx_regression": gx_c["Last20 Valid RMSE"] - gx_h["Last20 Valid RMSE"],
            "l_improvement": l_h["Last20 Valid RMSE"] - l_c["Last20 Valid RMSE"],
            "d_common": l_c["Last20 Valid RMSE"] - gx_c["Last20 Valid RMSE"],
            "d_old": l_h["Last20 Valid RMSE"] - gx_h["Last20 Valid RMSE"],
            "l_minus_gx_common": l_c["Last20 Valid RMSE"] - gx_c["Last20 Valid RMSE"],
        }

    per_metric = {key: metrics(key) for key in ("best", "final", "last20")}
    rules: dict[str, Any] = {}
    for key, values in per_metric.items():
        rules[key] = {
            "gx_not_worse_than_0.02": bool(values["gx_regression"] <= 0.02),
            "l_improved_at_least_0.03": bool(values["l_improvement"] >= 0.03),
            "d_common_at_most_half_d_old": bool(values["d_common"] <= 0.5 * values["d_old"]),
            "gx_holds_history": bool(values["gx_regression"] <= 0.0),
            "l_worse_than_gx_by_at_least_0.04": bool(values["l_minus_gx_common"] >= 0.04),
        }
    a = all(all(rules[key][flag] for key in ("best", "final", "last20")) for flag in
            ("gx_not_worse_than_0.02", "l_improved_at_least_0.03", "d_common_at_most_half_d_old"))
    b = all(all(rules[key][flag] for key in ("best", "final", "last20")) for flag in
            ("gx_holds_history", "l_worse_than_gx_by_at_least_0.04"))
    c = bool(per_metric["best"]["gx_regression"] > 0.02)
    if c:
        label = "COMMON_INTERFACE_NOT_VALIDATED"
    elif a and b:
        label = "MIXED_OR_UNRESOLVED (A and B both satisfied -> goal conflict)"
    elif a:
        label = "READOUT_RELEVANT"
    elif b:
        label = "ENCODER_SIDE_GAP_REMAINS"
    else:
        label = "MIXED_OR_UNRESOLVED"
    competitive = {
        "L-COMMON_best": float(l_c["Best Valid RMSE"]),
        "GX-COMMON_best": float(gx_c["Best Valid RMSE"]),
        "beats_historical_L_native": bool(l_c["Best Valid RMSE"] < l_h["Best Valid RMSE"]),
        "beats_historical_Gx_native": bool(gx_c["Best Valid RMSE"] < gx_h["Best Valid RMSE"]),
        "best_ever_mollipo_Rf_reference": "Gx-native 0.6306711243",
    }
    return {
        "label": label,
        "rule_A_satisfied": bool(a),
        "rule_B_satisfied": bool(b),
        "rule_C_triggered": c,
        "per_metric": per_metric,
        "per_metric_rules": rules,
        "thresholds": {
            "gx_regression_max": 0.02,
            "l_improvement_min": 0.03,
            "d_common_over_d_old_max": 0.5,
            "l_minus_gx_common_min": 0.04,
        },
        "deltas": dict(deltas),
        "competitiveness": competitive,
        "note": ("thresholds are this round's engineering decision scale; historical references are "
                 "trajectory comparisons, not a same-round randomness control"),
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args(argv)

    b = D.bundle(verify=False)
    arms = {name: load_arm(name) for name in C.ARMS}
    hist = historical_reference()

    prediction_check = check_predictions(b, arms) if not args.skip_replay else {"skipped": True}
    C.write_json(C.ANALYSIS / "prediction_check.json", prediction_check)

    rows = main_table(arms, hist)
    write_main_table(C.ANALYSIS / "main_metrics.csv", rows)

    # paired scaffold-cluster bootstrap on the two new arms' aligned Valid predictions
    valid_rows = arms["L-COMMON"]["best"]["row_id"]
    order, valid_ids, _ = T.split_targets(b, "valid")
    position = {int(rid): i for i, rid in enumerate(order.tolist())}
    smiles = [b.smiles["valid"][position[int(rid)]] for rid in valid_rows.tolist()]
    clusters = scaffolds(smiles)
    l_err = (arms["L-COMMON"]["best"]["pred_raw"] - arms["L-COMMON"]["best"]["y_raw"]) ** 2
    gx_err = (arms["GX-COMMON"]["best"]["pred_raw"] - arms["GX-COMMON"]["best"]["y_raw"]) ** 2
    boot = paired_bootstrap(l_err, gx_err, clusters)
    boot["aligned"] = bool(np.array_equal(arms["L-COMMON"]["best"]["row_id"], arms["GX-COMMON"]["best"]["row_id"]))
    boot["units"] = "squared errors of aligned Valid predictions at each arm's own best epoch"
    C.write_json(C.ANALYSIS / "bootstrap.json", boot)

    deltas = {
        "D_old": float(C.HISTORICAL["L-native"]["best_valid_rmse_raw"] - C.HISTORICAL["Gx-native"]["best_valid_rmse_raw"]),
        "D_common": float(arms["L-COMMON"]["trajectory"]["best"]["valid_rmse_raw"]
                          - arms["GX-COMMON"]["trajectory"]["best"]["valid_rmse_raw"]),
        "gain_L": float(C.HISTORICAL["L-native"]["best_valid_rmse_raw"]
                        - arms["L-COMMON"]["trajectory"]["best"]["valid_rmse_raw"]),
        "gain_G": float(C.HISTORICAL["Gx-native"]["best_valid_rmse_raw"]
                        - arms["GX-COMMON"]["trajectory"]["best"]["valid_rmse_raw"]),
        "D_common_final": float(arms["L-COMMON"]["trajectory"]["final"]["valid_rmse_raw"]
                                - arms["GX-COMMON"]["trajectory"]["final"]["valid_rmse_raw"]),
        "D_common_last20": float(arms["L-COMMON"]["trajectory"]["last20"]["valid_rmse_raw"]
                                 - arms["GX-COMMON"]["trajectory"]["last20"]["valid_rmse_raw"]),
        "D_old_final": float(C.HISTORICAL["L-native"]["final_valid_rmse_raw"]
                             - C.HISTORICAL["Gx-native"]["final_valid_rmse_raw"]),
        "D_old_last20": float(C.HISTORICAL["L-native"]["last20_valid_rmse_raw"]
                              - C.HISTORICAL["Gx-native"]["last20_valid_rmse_raw"]),
        "D_common_bootstrap_ci95": boot["delta"]["ci95"],
        "D_common_bootstrap_p_positive": boot["delta"]["p_delta_positive"],
    }
    decision_payload = decision(rows, deltas)
    C.write_json(C.ANALYSIS / "decision.json", decision_payload)

    curves = curves_table(arms)
    write_curves_csv(C.ANALYSIS / "curves.csv", curves)
    figure = plot_curves(C.ANALYSIS / "curves.png", arms, hist)

    gpu_hours = {name: float(arms[name]["trajectory"]["gpu_hours"]) for name in C.ARMS}
    summary = {
        "round_id": C.ROUND_ID,
        "decision": decision_payload["label"],
        "main_table": rows,
        "deltas": deltas,
        "bootstrap": boot,
        "prediction_check_pass": bool(prediction_check.get("pass", False)) if not args.skip_replay else None,
        "curves": len(curves) // 2,
        "figure": figure,
        "gpu_hours": gpu_hours,
        "gpu_hours_total": float(sum(gpu_hours.values())),
        "budget": {"target": C.BUDGET_TARGET_HOURS, "hard": C.BUDGET_HARD_HOURS},
        "timing": C.read_json(C.ANALYSIS / "timing.json") if (C.ANALYSIS / "timing.json").is_file() else None,
        "test_accessed": False,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"decision {summary['decision']}; GPU-h {summary['gpu_hours_total']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
