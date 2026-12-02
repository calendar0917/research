"""Post-training analysis for ``structural_encoder_bottleneck_v0``.

Everything is recomputed from the committed run records / aligned Valid
predictions; the frozen historical rows are re-read from the previous rounds'
records and re-checked against the frozen constants.

Outputs (all under ``analysis/``):

``main_metrics.csv/.json``   six-row main table (history + this round)
``prediction_check.json``    aligned Valid predictions + independent replay
``bootstrap.json``           paired scaffold-cluster bootstrap (best/final)
``decision.json``            Stage A / Stage B decision
``curves.csv/.png``          full training curves
``summary.json``             aggregate record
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

import seb_common as C  # noqa: E402
import seb_data as D  # noqa: E402
import seb_models as M  # noqa: E402
import seb_train as T  # noqa: E402

BOOTSTRAP_SEED = C.BOOTSTRAP["seed"]
BOOTSTRAP_N = C.BOOTSTRAP["n_resamples"]


def _torch():
    import torch

    return torch


def unit_dir(unit: str) -> Path:
    return C.RESULTS / unit.replace("-", "_")


def reference_dir(unit: str) -> Path:
    if unit == "L-COMMON-s0":
        return C.CBR_RESULTS / "L_COMMON"
    if unit == "GX-COMMON-FIXED-s0":
        return C.CRC_RESULTS / "GX_COMMON_FIXED_s0"
    raise KeyError(unit)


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


def load_reference(unit: str) -> dict[str, Any]:
    path = reference_dir(unit)
    traj = _load_json(path / "trajectory.json")
    frozen = C.HISTORY[unit]
    if abs(float(traj["best"]["valid_rmse_raw"]) - frozen["best"]) > 1e-9:
        raise RuntimeError(f"{unit}: reused best RMSE drifted")
    if abs(float(traj["final"]["valid_rmse_raw"]) - frozen["final"]) > 1e-9:
        raise RuntimeError(f"{unit}: reused final RMSE drifted")
    if abs(float(traj["last20"]["valid_rmse_raw"]) - frozen["last20"]) > 1e-9:
        raise RuntimeError(f"{unit}: reused last20 RMSE drifted")
    return {
        "unit": unit,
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
            "final_valid_rmse_stored": float(data["trajectory"]["final"]["valid_rmse_raw"]),
            "final_valid_rmse_recomputed": C.rmse(data["final"]["valid"]["pred_raw"], data["final"]["valid"]["y_raw"]),
        }
        entry["best_rmse_consistent"] = bool(
            abs(entry["best_valid_rmse_stored"] - entry["best_valid_rmse_recomputed"]) < 1e-12
        )
        entry["final_rmse_consistent"] = bool(
            abs(entry["final_valid_rmse_stored"] - entry["final_valid_rmse_recomputed"]) < 1e-12
        )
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
            and entry["final_rmse_consistent"]
            and entry["independent_replay"]["max_abs_pred_std_diff"] < 1e-5
            and entry["independent_replay"]["rmse_abs_diff"] < 1e-6
            and entry["train_predictions_present"]
        )
        per_unit[unit] = entry
    ref = runs[C.UNITS[0]]["best"]["valid"]
    alignment = {
        "all_row_ids_equal": bool(all(np.array_equal(runs[u]["best"]["valid"]["row_id"], ref["row_id"]) for u in runs)),
        "all_targets_equal": bool(all(np.array_equal(runs[u]["best"]["valid"]["y_raw"], ref["y_raw"]) for u in runs)),
    }
    out["per_unit"] = per_unit
    out["cross_unit_alignment"] = alignment
    out["pass"] = bool(all(v["pass"] for v in per_unit.values()) and all(alignment.values()))
    return out


# ---------------------------------------------------------------------------
# paired scaffold-cluster bootstrap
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
# main table
# ---------------------------------------------------------------------------


def main_table(runs: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in ("L-native-s0", "Gx-native-s0"):
        payload = C.HISTORY[name]
        rows.append({
            "Model": name, "Seed": 0,
            "Encoder params": payload["encoder_params"], "Reader params": payload["reader_params"],
            "Best Valid RMSE": payload["best"], "Best epoch": payload["best_epoch"],
            "Final Valid RMSE": payload["final"], "Last20 Valid RMSE": payload["last20"],
            "Train RMSE@best": payload["train_at_best"], "GPU-h": None,
            "Source": "historical Rf (gnn_route_clarification_8h_v1 stage1.csv), not re-run",
        })
    for name in ("L-COMMON-s0", "GX-COMMON-FIXED-s0"):
        traj = refs[name]["trajectory"]
        rows.append({
            "Model": name, "Seed": 0,
            "Encoder params": int(traj["parameters"]["encoder_params"]),
            "Reader params": int(traj["parameters"]["reader_params"]),
            "Best Valid RMSE": float(traj["best"]["valid_rmse_raw"]),
            "Best epoch": int(traj["best"]["epoch"]),
            "Final Valid RMSE": float(traj["final"]["valid_rmse_raw"]),
            "Last20 Valid RMSE": float(traj["last20"]["valid_rmse_raw"]),
            "Train RMSE@best": float(traj["best"]["train_rmse_raw"]),
            "GPU-h": float(traj.get("gpu_hours", float("nan"))),
            "Source": ("reused common_readout_bottleneck_localization_v0" if name == "L-COMMON-s0"
                       else "reused common_readout_confirmation_v1 (repaired edges)"),
        })
    for name in runs:
        traj = runs[name]["trajectory"]
        rows.append({
            "Model": name, "Seed": int(traj["seed"]),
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


def write_main_table(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = ["Model", "Seed", "Encoder params", "Reader params", "Best Valid RMSE", "Best epoch",
            "Final Valid RMSE", "Last20 Valid RMSE", "Train RMSE@best", "GPU-h", "Source"]
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: (f"{row[key]:.10f}" if isinstance(row[key], float) else row[key]) for key in keys})
    C.atomic_write_text(path, buffer.getvalue())


# ---------------------------------------------------------------------------
# comparisons / decision
# ---------------------------------------------------------------------------


def _rmse(traj: Mapping[str, Any], kind: str) -> float:
    if kind == "last20":
        return float(traj["last20"]["valid_rmse_raw"])
    return float(traj[kind]["valid_rmse_raw"])


def comparisons(runs: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    lw = runs["L-WIDE-s0"]["trajectory"]
    gx = refs["GX-COMMON-FIXED-s0"]["trajectory"]
    lc = refs["L-COMMON-s0"]["trajectory"]
    ego = runs["GX-EGO2-s0"]["trajectory"] if "GX-EGO2-s0" in runs else None
    out: dict[str, Any] = {"stage_a": {}, "stage_b": None}

    def diff(a, b) -> dict[str, float]:
        return {kind: _rmse(a, kind) - _rmse(b, kind) for kind in ("best", "final", "last20")}

    out["stage_a"]["L_WIDE_minus_GX_FIXED"] = diff(lw, gx)
    out["stage_a"]["L_WIDE_minus_L_COMMON"] = {kind: _rmse(lc, kind) - _rmse(lw, kind)
                                               for kind in ("best", "final", "last20")}
    out["stage_a"]["gap_before"] = diff(lc, gx)
    gap_closure = {}
    for kind in ("best", "final", "last20"):
        before = out["stage_a"]["gap_before"][kind]
        after = out["stage_a"]["L_WIDE_minus_GX_FIXED"][kind]
        gap_closure[kind] = {
            "gap_before": before, "gap_after": after,
            "absolute_reduction": before - after,
            "fraction_of_gap_closed": (before - after) / before if before else None,
        }
    out["stage_a"]["gap_closure"] = gap_closure
    out["stage_a"]["thresholds"] = {
        "band": C.STAGE_A_BAND,
        "max_best": _rmse(gx, "best") + C.STAGE_A_BAND,
        "max_final": _rmse(gx, "final") + C.STAGE_A_BAND,
        "max_last20": _rmse(gx, "last20") + C.STAGE_A_BAND,
    }
    out["stage_a"]["conditions"] = {
        "best_within_band": bool(_rmse(lw, "best") <= out["stage_a"]["thresholds"]["max_best"]),
        "final_within_band": bool(_rmse(lw, "final") <= out["stage_a"]["thresholds"]["max_final"]),
        "last20_within_band": bool(_rmse(lw, "last20") <= out["stage_a"]["thresholds"]["max_last20"]),
    }
    out["stage_a"]["capacity_route_promising"] = bool(all(out["stage_a"]["conditions"].values()))

    if ego is not None:
        reg = diff(ego, gx)
        out["stage_b"] = {
            "GX_EGO2_minus_GX_FIXED": reg,
            "L_WIDE_minus_GX_EGO2": {kind: _rmse(lw, kind) - _rmse(ego, kind)
                                     for kind in ("best", "final", "last20")},
            "GX_EGO2_minus_L_WIDE": {kind: _rmse(ego, kind) - _rmse(lw, kind)
                                     for kind in ("best", "final", "last20")},
            "thresholds": C.STAGE_B_GAP_BANDS,
            "sustained_regression_at_least_0.03": bool(
                reg["best"] >= C.STAGE_B_GAP_BANDS["reconsider_coverage_regression_min"]
                and reg["final"] >= C.STAGE_B_GAP_BANDS["reconsider_coverage_regression_min"]
                and reg["last20"] >= C.STAGE_B_GAP_BANDS["reconsider_coverage_regression_min"]
            ),
        }
        out["stage_b"]["conditions"] = {
            "best_regression_within_0.015": bool(
                reg["best"] <= C.STAGE_B_GAP_BANDS["prefer_local_function_best_regression_max"]),
            "final_regression_within_0.020": bool(
                reg["final"] <= C.STAGE_B_GAP_BANDS["prefer_local_function_final_last20_regression_max"]),
            "last20_regression_within_0.020": bool(
                reg["last20"] <= C.STAGE_B_GAP_BANDS["prefer_local_function_final_last20_regression_max"]),
            "better_than_L_WIDE_by_at_least_0.020": bool(
                _rmse(lw, "best") - _rmse(ego, "best")
                >= C.STAGE_B_GAP_BANDS["prefer_local_function_better_than_l_wide_min"]),
        }
    return out


def decision(comp: Mapping[str, Any], checks_ok: bool, post_ok: bool, stage_b_executed: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "development_scale": True,
        "note": ("development-scale decision rule, not a statistical equivalence test; "
                 "no extra seeds, no radius-3, no new architectures"),
        "checks": {"pre_training": bool(checks_ok), "post_training": bool(post_ok)},
    }
    a = comp["stage_a"]
    out["stage_a_conditions"] = a["conditions"]
    out["stage_a_gap_closure"] = a["gap_closure"]
    if not (checks_ok and post_ok):
        out["decision"] = "INVALID_CHECKS"
        return out
    if a["capacity_route_promising"]:
        out["decision"] = "CAPACITY_ROUTE_PROMISING"
        out["stage_b_executed"] = False
        out["priority"] = "capacity"
        out["next_step"] = ("prefer developing the existing structural architecture; "
                            "do not buy a more complex encoder mechanism yet")
        out["answer"] = "capacity"
        return out
    if not stage_b_executed:
        out["decision"] = "STAGE_B_NOT_RUN"
        out["stage_b_executed"] = False
        return out
    b = comp["stage_b"]
    out["stage_b_executed"] = True
    out["stage_b_conditions"] = b["conditions"]
    out["stage_b_regression"] = b["GX_EGO2_minus_GX_FIXED"]
    out["stage_b_advantage_over_l_wide"] = b["L_WIDE_minus_GX_EGO2"]
    if all(b["conditions"].values()):
        out["decision"] = "LOCAL_RANGE_SUFFICIENT_PREFER_LOCAL_LEARNING_FUNCTION"
        out["priority"] = "local_learning_function"
        out["next_step"] = ("prefer studying the learning function inside the truncated local "
                            "structure; the radius-2 local computation is nearly sufficient")
        out["answer"] = "internal_learning_function"
    elif b["sustained_regression_at_least_0.03"]:
        out["decision"] = "COVERAGE_LIMITATION"
        out["priority"] = "computation_range"
        out["next_step"] = ("reconsider the coverage of direct structural computation; the "
                            "radius-2 restriction loses a sustained >= 0.03")
        out["answer"] = "computation_range"
    else:
        out["decision"] = "MIXED_OR_UNRESOLVED"
        out["priority"] = "unresolved"
        out["next_step"] = "report the mixed pattern without promoting a single mechanism"
        out["answer"] = "mixed_or_unresolved"
    return out


# ---------------------------------------------------------------------------
# curves
# ---------------------------------------------------------------------------


def curves_table(runs: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    series = {
        "L-COMMON-s0": refs["L-COMMON-s0"]["trajectory"],
        "GX-COMMON-FIXED-s0": refs["GX-COMMON-FIXED-s0"]["trajectory"],
        **{unit: data["trajectory"] for unit, data in runs.items()},
    }
    for unit, traj in series.items():
        for row in traj["curves"]:
            rows.append({"unit": unit, "epoch": int(row["epoch"]),
                         "train_rmse_raw": float(row["train_rmse_raw"]),
                         "valid_rmse_raw": float(row["valid_rmse_raw"])})
    return rows


def write_curves_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import io

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["unit", "epoch", "train_rmse_raw", "valid_rmse_raw"],
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    C.atomic_write_text(path, buffer.getvalue())


def plot_curves(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    colors = {"L-COMMON-s0": "#7f7f7f", "GX-COMMON-FIXED-s0": "#1f77b4",
              "L-WIDE-s0": "#d62728", "GX-EGO2-s0": "#2ca02c"}
    for unit in colors:
        subset = [row for row in rows if row["unit"] == unit]
        if not subset:
            continue
        epochs = [row["epoch"] for row in subset]
        axes[0].plot(epochs, [row["valid_rmse_raw"] for row in subset], label=unit, color=colors[unit], lw=1.3)
        axes[1].plot(epochs, [row["train_rmse_raw"] for row in subset], label=unit, color=colors[unit], lw=1.3)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("Valid RMSE (raw)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("Train RMSE (raw)")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"path": str(path.relative_to(C.REPO)), "series": list(colors)}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    b = D.load_bundle()
    executed = [unit for unit in C.UNITS if (unit_dir(unit) / "trajectory.json").is_file()]
    if "L-WIDE-s0" not in executed:
        raise SystemExit("L-WIDE-s0 has no trajectory; nothing to analyse")
    runs = {unit: load_run(unit) for unit in executed}
    refs = {unit: load_reference(unit) for unit in ("L-COMMON-s0", "GX-COMMON-FIXED-s0")}

    rows = main_table(runs, refs)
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
    pairs: dict[str, tuple[str, Any, str, Any]] = {
        "A_L_WIDE_vs_GX_FIXED": ("L-WIDE-s0", runs["L-WIDE-s0"], "GX-COMMON-FIXED-s0", refs["GX-COMMON-FIXED-s0"]),
        "B_L_WIDE_vs_L_COMMON": ("L-WIDE-s0", runs["L-WIDE-s0"], "L-COMMON-s0", refs["L-COMMON-s0"]),
        "C_L_COMMON_vs_GX_FIXED_reference": ("L-COMMON-s0", refs["L-COMMON-s0"],
                                             "GX-COMMON-FIXED-s0", refs["GX-COMMON-FIXED-s0"]),
    }
    if "GX-EGO2-s0" in runs:
        pairs["D_GX_EGO2_vs_GX_FIXED"] = ("GX-EGO2-s0", runs["GX-EGO2-s0"],
                                          "GX-COMMON-FIXED-s0", refs["GX-COMMON-FIXED-s0"])
        pairs["E_GX_EGO2_vs_L_WIDE"] = ("GX-EGO2-s0", runs["GX-EGO2-s0"], "L-WIDE-s0", runs["L-WIDE-s0"])
    boot: dict[str, Any] = {}
    for name, (a_name, a, b_name, bb) in pairs.items():
        entry: dict[str, Any] = {"a": a_name, "b": b_name}
        for kind in ("best", "final"):
            ea = (a[kind]["valid"]["pred_raw"] - a[kind]["valid"]["y_raw"]).astype(np.float64) ** 2
            eb = (bb[kind]["valid"]["pred_raw"] - bb[kind]["valid"]["y_raw"]).astype(np.float64) ** 2
            if not np.array_equal(a[kind]["valid"]["row_id"], bb[kind]["valid"]["row_id"]):
                raise RuntimeError(f"{name}: row ids are not aligned")
            entry[kind] = paired_bootstrap(ea, eb, clusters)
        boot[name] = entry
    C.write_json(C.ANALYSIS / "bootstrap.json", boot)

    comp = comparisons(runs, refs)
    checks = _load_json(C.ANALYSIS / "checks.json") if (C.ANALYSIS / "checks.json").is_file() else {"pass": False}
    post_path = C.ANALYSIS / "checks_post.json"
    post = _load_json(post_path) if post_path.is_file() else {"pass": False}
    dec = decision(comp, bool(checks.get("pass")), bool(post.get("pass")), "GX-EGO2-s0" in runs)
    C.write_json(C.ANALYSIS / "decision.json", dec)

    curve_rows = curves_table(runs, refs)
    write_curves_csv(C.ANALYSIS / "curves.csv", curve_rows)
    try:
        plot = plot_curves(C.ANALYSIS / "curves.png", curve_rows)
    except Exception as exc:  # pragma: no cover - plotting is optional metadata
        plot = {"error": str(exc)}

    ledger_path = C.ANALYSIS / "runs.json"
    ledger = _load_json(ledger_path) if ledger_path.is_file() else {}
    summary = {
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
        "executed_units": executed,
        "main_table": rows,
        "comparisons": comp,
        "decision": dec,
        "checks": {"pre_training": bool(checks.get("pass")), "post_training": bool(post.get("pass"))},
        "bounds": {
            "capacity_claim": ("L-WIDE changes encoder capacity and, simultaneously, activates the "
                               "readout columns that were previously zero-padded; no claim that only "
                               "encoder capacity changed"),
            "stage_b_scope": ("GX-EGO2 is a diagnostic reference for the computation range, not a "
                              "final independent structural model"),
        },
        "curves": plot,
        "gpu_hours": {
            "new_units": {unit: float(runs[unit]["trajectory"]["gpu_hours"]) for unit in executed},
            "new_total": float(sum(runs[unit]["trajectory"]["gpu_hours"] for unit in executed)),
            "reused_runs_not_recounted": {"L-COMMON-s0": 0.1336876511},
            "target": C.BUDGET_TARGET_HOURS,
            "hard": C.BUDGET_HARD_HOURS,
        },
        "wall_clock_minutes": (ledger.get("wall_clock") or {}).get("formal_gpu_stage_minutes", ledger.get("wall_clock_max_minutes")),
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"analysis done: decision={dec['decision']} priority={dec.get('priority')} "
          f"prediction_check={pred['pass']} executed={executed}")
    return 0 if pred["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
