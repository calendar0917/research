"""Post-training analysis: seven-row table, seed replication, Gx gap, bootstrap.

Only the required comparisons are computed; there is no subgroup, attribution or
structure-deletion analysis in this round.  Every number is recomputed from the
committed run records / aligned Valid predictions; the frozen history rows are
read from the previous round's records and cross-checked against the constants.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402

import crc_common as C  # noqa: E402
import crc_data as D  # noqa: E402
import crc_models as M  # noqa: E402
import crc_train as T  # noqa: E402

BOOTSTRAP_SEED = C.BOOTSTRAP["seed"]
BOOTSTRAP_N = C.BOOTSTRAP["n_resamples"]


def _torch():
    import torch

    return torch


def unit_dir(unit: str) -> Path:
    return C.RESULTS / unit.replace("-", "_")


def prev_dir(arm: str) -> Path:
    return C.PREV_RESULTS / arm


def _load_json(path: Path) -> dict[str, Any]:
    return C.read_json(path)


def _split_view(file: Path) -> dict[str, dict[str, np.ndarray]]:
    with np.load(file, allow_pickle=False) as handle:
        payload = {key: handle[key] for key in handle.files}
    return {
        split: {key[len(split) + 1:]: value for key, value in payload.items() if key.startswith(f"{split}_")}
        for split in C.SPLITS
    }


def load_run(unit: str) -> dict[str, Any]:
    path = unit_dir(unit)
    return {
        "unit": unit,
        "dir": path,
        "trajectory": _load_json(path / "trajectory.json"),
        "run": _load_json(path / "run.json"),
        "best": _split_view(path / "best_predictions.npz"),
        "final": _split_view(path / "final_predictions.npz"),
    }


def load_previous(arm: str, frozen: Mapping[str, Any]) -> dict[str, Any]:
    path = prev_dir(arm)
    traj = _load_json(path / "trajectory.json")
    checks = [("best", "best_valid_rmse_raw"), ("final", "final_valid_rmse_raw")]
    for key, field in checks:
        if key == "best":
            actual = float(traj["best"]["valid_rmse_raw"])
        else:
            actual = float(traj["final"]["valid_rmse_raw"])
        expected = float(frozen[field])
        if abs(actual - expected) > 1e-9:
            raise RuntimeError(f"previous-round {arm} {key} RMSE {actual} != frozen {expected}")
    if abs(float(traj["last20"]["valid_rmse_raw"]) - float(frozen["last20_valid_rmse_raw"])) > 1e-9:
        raise RuntimeError(f"previous-round {arm} last20 RMSE drifted from the frozen report")
    return {
        "unit": arm,
        "dir": path,
        "trajectory": traj,
        "run": _load_json(path / "run.json"),
        "best": _split_view(path / "best_predictions.npz"),
        "final": _split_view(path / "final_predictions.npz"),
    }


# ---------------------------------------------------------------------------
# prediction identity / replay
# ---------------------------------------------------------------------------


def check_predictions(b, runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "aligned_valid_predictions", "dataset": b.dataset}
    order, valid_ids, valid_targets = T.split_targets(b, "valid")
    per_unit: dict[str, Any] = {}
    for unit, data in runs.items():
        best = data["best"]["valid"]
        entry: dict[str, Any] = {
            "row_ids_ascending": bool(np.all(np.diff(best["row_id"]) > 0)),
            "row_ids_match_official_valid": bool(np.array_equal(best["row_id"], valid_ids)),
            "targets_match_isolated_cache": bool(np.array_equal(best["y_raw"], valid_targets)),
            "best_valid_rmse_stored": float(data["trajectory"]["best"]["valid_rmse_raw"]),
            "best_valid_rmse_recomputed": C.rmse(best["pred_raw"], best["y_raw"]),
        }
        entry["best_rmse_consistent"] = bool(
            abs(entry["best_valid_rmse_stored"] - entry["best_valid_rmse_recomputed"]) < 1e-12
        )
        # independent CPU replay of the best checkpoint
        model = M.build_unit(unit, b)
        state = _torch().load(data["dir"] / "checkpoint_best_val.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model_state"], strict=True)
        replayed = T.evaluate(model, b, "valid", "cpu")
        entry["checkpoint_epoch"] = int(state["epoch"])
        entry["independent_replay"] = {
            "max_abs_pred_std_diff": float(np.max(np.abs(replayed["pred_std"] - best["pred_std"]))),
            "rmse_replay": float(replayed["rmse_raw"]),
            "rmse_abs_diff": abs(float(replayed["rmse_raw"]) - entry["best_valid_rmse_stored"]),
            "device": "cpu replay of a gpu-trained checkpoint",
        }
        entry["train_predictions_present"] = bool(
            "row_id" in data["best"]["train"] and data["best"]["train"]["row_id"].size == C.EXPECTED_SPLIT_SIZES["train"]
        )
        entry["pass"] = bool(
            entry["row_ids_ascending"] and entry["row_ids_match_official_valid"]
            and entry["targets_match_isolated_cache"] and entry["best_rmse_consistent"]
            and entry["independent_replay"]["max_abs_pred_std_diff"] < 1e-5
            and entry["independent_replay"]["rmse_abs_diff"] < 1e-6
            and entry["train_predictions_present"]
        )
        per_unit[unit] = entry
    ref = runs[C.UNITS[0]]["best"]["valid"]
    alignment = {
        "all_row_ids_equal": bool(all(np.array_equal(runs[u]["best"]["valid"]["row_id"], ref["row_id"])
                                      for u in runs)),
        "all_targets_equal": bool(all(np.array_equal(runs[u]["best"]["valid"]["y_raw"], ref["y_raw"])
                                      for u in runs)),
    }
    out["per_unit"] = per_unit
    out["cross_unit_alignment"] = alignment
    out["pass"] = bool(all(v["pass"] for v in per_unit.values()) and all(alignment.values()))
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


def paired_bootstrap(a_errors: np.ndarray, b_errors: np.ndarray, clusters: np.ndarray,
                     *, n_resamples: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique = np.unique(clusters)
    index = {c: np.where(clusters == c)[0] for c in unique}
    stats = {"rmse_a": [], "rmse_b": [], "delta": []}
    for _ in range(int(n_resamples)):
        picked = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index[c] for c in picked])
        ra = float(np.sqrt(np.mean(a_errors[rows])))
        rb = float(np.sqrt(np.mean(b_errors[rows])))
        stats["rmse_a"].append(ra)
        stats["rmse_b"].append(rb)
        stats["delta"].append(ra - rb)
    out: dict[str, Any] = {}
    for key, values in stats.items():
        arr = np.asarray(values)
        point = (float(np.sqrt(np.mean(a_errors))) if key == "rmse_a"
                 else float(np.sqrt(np.mean(b_errors))) if key == "rmse_b"
                 else float(np.sqrt(np.mean(a_errors)) - np.sqrt(np.mean(b_errors))))
        out[key] = {"point": point, "mean": float(arr.mean()),
                    "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}
    out["delta"]["p_delta_positive"] = float(np.mean(np.asarray(stats["delta"]) > 0))
    out["n_clusters"] = int(unique.size)
    out["cluster_sizes"] = {"max": int(max(len(v) for v in index.values())),
                            "mean": float(np.mean([len(v) for v in index.values()])),
                            "singletons": int(sum(1 for v in index.values() if len(v) == 1))}
    out["n_resamples"] = int(n_resamples)
    out["seed"] = int(seed)
    return out


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def main_table(runs: Mapping[str, Mapping[str, Any]],
               prev: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source = {
        "L-native-s0": "historical Rf (gnn_route_clarification_8h_v1 stage1.csv), not re-run",
        "Gx-native-s0": "historical Rf (gnn_route_clarification_8h_v1 stage1.csv), not re-run",
        "L-COMMON-s0": "previous round (cbrl-v0), reused unchanged",
        "GX-COMMON-s0": "previous round (cbrl-v0), edge-feature mismatch, superseded",
    }
    for name in ("L-native-s0", "Gx-native-s0"):
        payload = C.HISTORY[name]
        rows.append({
            "Model": name, "Seed": 0,
            "Encoder params": payload["encoder_params"], "Reader params": payload["reader_params"],
            "Best Valid RMSE": payload["best_valid_rmse_raw"], "Best epoch": payload["best_epoch"],
            "Final Valid RMSE": payload["final_valid_rmse_raw"],
            "Last20 Valid RMSE": payload["last20_valid_rmse_raw"],
            "Train RMSE@best": payload["train_rmse_raw_at_best"],
            "GPU-h": payload["gpu_hours"], "Source": source[name],
        })
    for name in ("L-COMMON-s0", "GX-COMMON-s0"):
        traj = prev[name]["trajectory"]
        rows.append({
            "Model": name, "Seed": 0,
            "Encoder params": int(traj["parameters"]["encoder_params"]),
            "Reader params": int(traj["parameters"]["reader_params"]),
            "Best Valid RMSE": float(traj["best"]["valid_rmse_raw"]),
            "Best epoch": int(traj["best"]["epoch"]),
            "Final Valid RMSE": float(traj["final"]["valid_rmse_raw"]),
            "Last20 Valid RMSE": float(traj["last20"]["valid_rmse_raw"]),
            "Train RMSE@best": float(traj["best"]["train_rmse_raw"]),
            "GPU-h": float(traj["gpu_hours"]), "Source": source[name],
        })
    for unit in C.UNITS:
        traj = runs[unit]["trajectory"]
        rows.append({
            "Model": unit, "Seed": int(traj["seed"]),
            "Encoder params": int(traj["parameters"]["encoder_params"]),
            "Reader params": int(traj["parameters"]["reader_params"]),
            "Best Valid RMSE": float(traj["best"]["valid_rmse_raw"]),
            "Best epoch": int(traj["best"]["epoch"]),
            "Final Valid RMSE": float(traj["final"]["valid_rmse_raw"]),
            "Last20 Valid RMSE": float(traj["last20"]["valid_rmse_raw"]),
            "Train RMSE@best": float(traj["best"]["train_rmse_raw"]),
            "GPU-h": float(traj["gpu_hours"]),
            "Source": f"this round ({C.PROTOCOL_ID}, Rf, Train+Valid only)",
        })
    return rows


def write_main_table(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    keys = ["Model", "Seed", "Encoder params", "Reader params", "Best Valid RMSE", "Best epoch",
            "Final Valid RMSE", "Last20 Valid RMSE", "Train RMSE@best", "GPU-h", "Source"]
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


def curves_table(runs: Mapping[str, Mapping[str, Any]],
                 prev: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, data in list(prev.items()) + [(unit, runs[unit]) for unit in C.UNITS]:
        for row in data["trajectory"]["curves"]:
            rows.append({"unit": name, "epoch": int(row["epoch"]),
                         "train_rmse_raw": float(row["train_rmse_raw"]),
                         "valid_rmse_raw": float(row["valid_rmse_raw"]),
                         "lr": float(row["lr"]), "epoch_seconds": float(row["epoch_seconds"])})
    return rows


def write_curves_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    keys = ["unit", "epoch", "train_rmse_raw", "valid_rmse_raw", "lr", "epoch_seconds"]
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(f"{row[k]:.10f}" if isinstance(row[k], float) else str(row[k]) for k in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def plot_curves(path: Path, runs: Mapping[str, Mapping[str, Any]],
                prev: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"L-native-s1": "tab:blue", "L-COMMON-s1": "tab:green", "GX-COMMON-FIXED-s0": "tab:red",
              "L-COMMON-s0": "tab:olive", "GX-COMMON-s0": "tab:gray"}
    for name, data in [(u, runs[u]) for u in C.UNITS] + list(prev.items()):
        curves = data["trajectory"]["curves"]
        epochs = [row["epoch"] for row in curves]
        style = "--" if name.endswith("-s0") and name in prev else "-"
        axes[0].plot(epochs, [row["valid_rmse_raw"] for row in curves], lw=1.2, ls=style,
                     color=colors.get(name), label=name)
        axes[1].plot(epochs, [row["train_rmse_raw"] for row in curves], lw=1.0, ls=style,
                     color=colors.get(name))
    axes[0].axhline(C.HISTORY["L-native-s0"]["best_valid_rmse_raw"], color="gray", ls=":", lw=1.0,
                    label="L-native s0 historical best")
    axes[0].axhline(C.HISTORY["Gx-native-s0"]["best_valid_rmse_raw"], color="gray", ls="-.", lw=1.0,
                    label="Gx-native s0 historical best")
    axes[0].set_title("Valid RMSE (raw)")
    axes[1].set_title("Train RMSE (raw)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {"path": str(path.relative_to(C.ROUND)),
            "note": "dashed = reused previous-round seed-0 runs; solid = this round"}


# ---------------------------------------------------------------------------
# comparisons / decision
# ---------------------------------------------------------------------------


def _rmse(traj: Mapping[str, Any], metric: str) -> float:
    if metric == "best":
        return float(traj["best"]["valid_rmse_raw"])
    if metric == "final":
        return float(traj["final"]["valid_rmse_raw"])
    return float(traj["last20"]["valid_rmse_raw"])


def comparisons(runs: Mapping[str, Mapping[str, Any]], prev: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    traj = {unit: runs[unit]["trajectory"] for unit in C.UNITS}
    traj.update({name: prev[name]["trajectory"] for name in prev})

    def gain(native_values: Mapping[str, float], common_traj: Mapping[str, Any]) -> dict[str, float]:
        return {metric: float(native_values[metric] - _rmse(common_traj, metric))
                for metric in ("best", "final", "last20")}

    seed_gain = {
        "seed0": gain({metric: float(C.HIST_NATIVE["L"][metric]) for metric in ("best", "final", "last20")},
                      traj["L-COMMON-s0"]),
        "seed1": gain({metric: _rmse(traj["L-native-s1"], metric) for metric in ("best", "final", "last20")},
                      traj["L-COMMON-s1"]),
    }
    out = {
        "A_readout_gain_by_seed": {
            "definition": "RMSE(L-native at that seed) - RMSE(L-COMMON at that seed)",
            "seed0": {**seed_gain["seed0"], "source": "L-native-s0 historical stage1 vs L-COMMON-s0 (previous round)"},
            "seed1": {**seed_gain["seed1"], "source": "L-native-s1 vs L-COMMON-s1 (this round)"},
            "seed0_native_source": "historical L-native stage1 row (seed 0); no per-epoch curve was ever committed",
        },
        "B_seed_variability": {
            "n_seeds": 2,
            "best_gain": [seed_gain["seed0"]["best"], seed_gain["seed1"]["best"]],
            "final_gain": [seed_gain["seed0"]["final"], seed_gain["seed1"]["final"]],
            "last20_gain": [seed_gain["seed0"]["last20"], seed_gain["seed1"]["last20"]],
            "note": ("two point estimates only; the paired bootstrap below resamples Valid rows "
                     "and is NOT a substitute for seed variation"),
        },
        "C_gx_gap": {
            "definition": "RMSE(L-COMMON) - RMSE(GX-COMMON-FIXED-s0); positive = LCRC worse",
            "seed0": {metric: float(_rmse(traj["L-COMMON-s0"], metric) - _rmse(traj["GX-COMMON-FIXED-s0"], metric))
                      for metric in ("best", "final", "last20")},
            "seed1_reference": {metric: float(_rmse(traj["L-COMMON-s1"], metric) - _rmse(traj["GX-COMMON-FIXED-s0"], metric))
                                for metric in ("best", "final", "last20")},
        },
        "D_repair_effect": {
            "definition": "RMSE(GX-COMMON-FIXED-s0) - RMSE(GX-COMMON-s0); negative = repair improved",
            **{metric: float(_rmse(traj["GX-COMMON-FIXED-s0"], metric) - _rmse(traj["GX-COMMON-s0"], metric))
               for metric in ("best", "final", "last20")},
        },
    }
    return out


def decision(runs: Mapping[str, Mapping[str, Any]], comp: Mapping[str, Any],
             checks_pass: bool, post_checks_pass: bool) -> dict[str, Any]:
    traj = {unit: runs[unit]["trajectory"] for unit in C.UNITS}
    gains = comp["A_readout_gain_by_seed"]["seed1"]
    rules = C.DECISION["readout_gain_replicated"]
    conditions = {
        "all_correctness_checks_pass": bool(checks_pass and post_checks_pass),
        "best_gain_at_least_0.03": bool(gains["best"] >= rules["best_gain_min"]),
        "final_gain_at_least_0.02": bool(gains["final"] >= rules["final_gain_min"]),
        "last20_gain_at_least_0.02": bool(gains["last20"] >= rules["last20_gain_min"]),
    }
    replicated = all(conditions.values())
    gap = comp["C_gx_gap"]["seed0"]["best"]
    band = C.DECISION["gx_gap_reference"]
    gap_category = ("continue_independent_structure" if gap <= band["continue_independent_structure_max"]
                    else "clear_gap_targeted_design" if gap > band["clear_gap_over"]
                    else "unresolved_middle_band")
    return {
        "decision": "READOUT_GAIN_REPLICATED" if replicated else "UNCONFIRMED_OR_MIXED_READOUT_GAIN",
        "conditions": conditions,
        "thresholds": rules,
        "seed1_gains": gains,
        "gx_gap_seed0_best": float(gap),
        "gx_gap_category": gap_category,
        "gx_gap_bands": band,
        "note": ("development-scale decision, not a statistical equivalence test; no seed2 is added "
                 "automatically. The repaired Gx-native was not trained, so a full Gx readout gain "
                 "is not estimated in this round."),
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    b = D.load_bundle()
    runs = {unit: load_run(unit) for unit in C.UNITS}
    prev = {
        "L-COMMON-s0": load_previous("L_COMMON", {"best_valid_rmse_raw": C.HISTORY["L-COMMON-s0"]["best_valid_rmse_raw"],
                                                 "final_valid_rmse_raw": C.HISTORY["L-COMMON-s0"]["final_valid_rmse_raw"],
                                                 "last20_valid_rmse_raw": C.HISTORY["L-COMMON-s0"]["last20_valid_rmse_raw"]}),
        "GX-COMMON-s0": load_previous("GX_COMMON", {"best_valid_rmse_raw": C.HISTORY["GX-COMMON-s0"]["best_valid_rmse_raw"],
                                                   "final_valid_rmse_raw": C.HISTORY["GX-COMMON-s0"]["final_valid_rmse_raw"],
                                                   "last20_valid_rmse_raw": C.HISTORY["GX-COMMON-s0"]["last20_valid_rmse_raw"]}),
    }
    rows = main_table(runs, prev)
    write_main_table(C.ANALYSIS / "main_metrics.csv", rows)
    C.write_json(C.ANALYSIS / "main_metrics.json", rows)

    pred = check_predictions(b, runs)
    C.write_json(C.ANALYSIS / "prediction_check.json", pred)

    order, valid_ids, valid_targets = T.split_targets(b, "valid")
    smiles = [b.smiles["valid"][int(i)] for i in order.tolist()]
    clusters = scaffolds(smiles)
    C.write_json(C.ANALYSIS / "scaffold_check.json", {
        "n_rows": int(clusters.size), "n_clusters": int(np.unique(clusters).size),
        "singleton_clusters": int(sum(1 for c in np.unique(clusters) if int((clusters == c).sum()) == 1)),
    })
    boot: dict[str, Any] = {}
    pairs = {
        "A_Lnative_s1_vs_LCOMMON_s1": ("L-native-s1", runs["L-native-s1"], "L-COMMON-s1", runs["L-COMMON-s1"]),
        "C_LCOMMON_s0_vs_GXFIXED_s0": ("L-COMMON-s0", prev["L-COMMON-s0"], "GX-COMMON-FIXED-s0", runs["GX-COMMON-FIXED-s0"]),
        "D_GXCOMMON_s0_vs_GXFIXED_s0": ("GX-COMMON-s0", prev["GX-COMMON-s0"], "GX-COMMON-FIXED-s0", runs["GX-COMMON-FIXED-s0"]),
        "ref_LCOMMON_s1_vs_GXFIXED_s0": ("L-COMMON-s1", runs["L-COMMON-s1"], "GX-COMMON-FIXED-s0", runs["GX-COMMON-FIXED-s0"]),
    }
    for name, (a_name, a, b_name, bb) in pairs.items():
        out = {"a": a_name, "b": b_name}
        for kind in ("best", "final"):
            ea = (a[kind]["valid"]["pred_raw"] - a[kind]["valid"]["y_raw"]).astype(np.float64) ** 2
            eb = (bb[kind]["valid"]["pred_raw"] - bb[kind]["valid"]["y_raw"]).astype(np.float64) ** 2
            if not np.array_equal(a[kind]["valid"]["row_id"], bb[kind]["valid"]["row_id"]):
                raise RuntimeError(f"{name}: row ids are not aligned")
            out[kind] = paired_bootstrap(ea, eb, clusters)
        boot[name] = out
    C.write_json(C.ANALYSIS / "bootstrap.json", boot)

    comp = comparisons(runs, prev)
    checks = _load_json(C.ANALYSIS / "checks.json") if (C.ANALYSIS / "checks.json").is_file() else {"pass": False}
    post_path = C.ANALYSIS / "checks_post.json"
    post = _load_json(post_path) if post_path.is_file() else {"pass": False}
    dec = decision(runs, comp, bool(checks.get("pass")), bool(post.get("pass")))
    C.write_json(C.ANALYSIS / "decision.json", dec)

    curves = curves_table(runs, prev)
    write_curves_csv(C.ANALYSIS / "curves.csv", curves)
    plot = plot_curves(C.ANALYSIS / "curves.png", runs, prev)

    new_gpu_hours = float(sum(runs[unit]["trajectory"]["gpu_hours"] for unit in C.UNITS))
    ledger_path = C.ANALYSIS / "runs.json"
    ledger = _load_json(ledger_path) if ledger_path.is_file() else {}
    summary = {
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
        "main_table": rows,
        "comparisons": comp,
        "bootstrap_pairs": list(boot),
        "decision": dec,
        "checks": {"pre_training": bool(checks.get("pass")), "post_training": bool(post.get("pass"))},
        "curves": plot,
        "gpu_hours": {
            "new_units": {unit: float(runs[unit]["trajectory"]["gpu_hours"]) for unit in C.UNITS},
            "new_total": new_gpu_hours,
            "reused_runs_not_recounted": {"L-COMMON-s0": 0.1336876511, "GX-COMMON-s0": 0.1573738121},
            "target": C.BUDGET_TARGET_HOURS,
            "hard": C.BUDGET_HARD_HOURS,
        },
        "wall_clock_minutes": ledger.get("wall_clock_max_minutes"),
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"analysis done: decision={dec['decision']} seed1 gains={dec['seed1_gains']} "
          f"gx_gap(seed0 best)={dec['gx_gap_seed0_best']:.6f} [{dec['gx_gap_category']}] "
          f"new_gpu_hours={new_gpu_hours:.4f} prediction_check={pred['pass']}")
    return 0 if pred["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
