"""Post-training analysis for ``hierarchical_structural_function_encoder_v0``.

Everything is recomputed from the committed run records / aligned Valid
predictions.  The frozen historical rows are re-read from the previous rounds'
records and checked again against the frozen constants.

Outputs (all under ``analysis/``):

``main_metrics.csv/.json``   five-row main table (four history rows + HSFE)
``prediction_check.json``    aligned Valid predictions and identity checks
``bootstrap.json``           paired scaffold-cluster bootstrap
``decision.json``            promotion / signal decision
``curves.csv/.png``          full training curves
``summary.json``             aggregate record
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402

import hsfe_common as C  # noqa: E402
import hsfe_data as D  # noqa: E402
import hsfe_train as T  # noqa: E402

BOOTSTRAP_SEED = C.BOOTSTRAP["seed"]
BOOTSTRAP_N = C.BOOTSTRAP["n_resamples"]


def unit_dir(unit: str) -> Path:
    return C.RESULTS / unit.replace("-", "_")


def reference_dir(name: str) -> Path:
    return Path(C.HISTORY[name]["results_dir"])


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


def load_reference(name: str) -> dict[str, Any]:
    path = reference_dir(name)
    traj = _load_json(path / "trajectory.json")
    frozen = C.HISTORY[name]
    if abs(float(traj["best"]["valid_rmse_raw"]) - frozen["best"]) > 1e-9:
        raise RuntimeError(f"{name}: reused best RMSE drifted")
    if abs(float(traj["final"]["valid_rmse_raw"]) - frozen["final"]) > 1e-9:
        raise RuntimeError(f"{name}: reused final RMSE drifted")
    if abs(float(traj["last20"]["valid_rmse_raw"]) - frozen["last20"]) > 1e-9:
        raise RuntimeError(f"{name}: reused last20 RMSE drifted")
    return {
        "unit": name,
        "dir": path,
        "trajectory": traj,
        "run": _load_json(path / "run.json"),
        "best": _split_view(path / "best_predictions.npz"),
        "final": _split_view(path / "final_predictions.npz"),
    }


# ---------------------------------------------------------------------------
# prediction identity
# ---------------------------------------------------------------------------


def check_predictions(b, runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "aligned_valid_predictions", "dataset": b.dataset}
    order, valid_ids, valid_targets = T.split_targets(b, "valid")
    per_unit: dict[str, Any] = {}
    for unit, data in runs.items():
        best = data["best"]["valid"]
        entry = {
            "row_ids_ascending": bool(np.all(np.diff(best["row_id"]) > 0)),
            "row_ids_match_official_valid": bool(np.array_equal(best["row_id"], valid_ids)),
            "targets_match_isolated_cache": bool(np.array_equal(best["y_raw"], valid_targets)),
            "best_valid_rmse_stored": float(data["trajectory"]["best"]["valid_rmse_raw"]),
            "best_valid_rmse_recomputed": C.rmse(best["pred_raw"], best["y_raw"]),
            "final_valid_rmse_stored": float(data["trajectory"]["final"]["valid_rmse_raw"]),
            "final_valid_rmse_recomputed": C.rmse(data["final"]["valid"]["pred_raw"],
                                                  data["final"]["valid"]["y_raw"]),
            "last20_valid_rmse_stored": float(data["trajectory"]["last20"]["valid_rmse_raw"]),
        }
        entry["best_rmse_matches"] = bool(
            abs(entry["best_valid_rmse_stored"] - entry["best_valid_rmse_recomputed"]) <= 1e-12)
        entry["final_rmse_matches"] = bool(
            abs(entry["final_valid_rmse_stored"] - entry["final_valid_rmse_recomputed"]) <= 1e-12)
        entry["pass"] = bool(
            entry["row_ids_ascending"] and entry["row_ids_match_official_valid"]
            and entry["targets_match_isolated_cache"]
            and entry["best_rmse_matches"] and entry["final_rmse_matches"]
        )
        per_unit[unit] = entry
    out["units"] = per_unit
    out["pass"] = bool(all(entry["pass"] for entry in per_unit.values()))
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
        out[key] = {
            "point": point,
            "mean": float(arr.mean()),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
        }
    deltas = np.asarray(stats["delta"])
    out["delta"]["p_delta_positive"] = float(np.mean(deltas > 0))
    out["delta"]["p_delta_negative"] = float(np.mean(deltas < 0))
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
# main table
# ---------------------------------------------------------------------------


def main_table(runs: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in ("L-COMMON-s0", "L-COMMON-s1", "GX-EGO2-s0", "GX-FIXED-s0"):
        traj = refs[name]["trajectory"]
        frozen = C.HISTORY[name]
        rows.append({
            "Model": name,
            "Seed": int(frozen["seed"]),
            "Encoder params": int(traj["parameters"]["encoder_params"]),
            "Reader params": int(traj["parameters"]["reader_params"]),
            "Best Valid RMSE": float(traj["best"]["valid_rmse_raw"]),
            "Best epoch": int(traj["best"]["epoch"]),
            "Final Valid RMSE": float(traj["final"]["valid_rmse_raw"]),
            "Last20 Valid RMSE": float(traj["last20"]["valid_rmse_raw"]),
            "Train RMSE@best": float(traj["best"]["train_rmse_raw"]),
            "GPU-h": float(traj.get("gpu_hours", float("nan"))),
            "Source": frozen["source"],
        })
    for name, data in runs.items():
        traj = data["trajectory"]
        rows.append({
            "Model": name,
            "Seed": int(traj["seed"]),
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
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: (f"{row[key]:.10f}" if isinstance(row[key], float) else row[key]) for key in keys})
    C.atomic_write_text(path, buffer.getvalue())


def _metric(traj: Mapping[str, Any], kind: str) -> float:
    if kind == "last20":
        return float(traj["last20"]["valid_rmse_raw"])
    return float(traj[kind]["valid_rmse_raw"])


def _delta(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, float]:
    return {kind: _metric(a, kind) - _metric(b, kind) for kind in ("best", "final", "last20")}


# ---------------------------------------------------------------------------
# comparisons / decision
# ---------------------------------------------------------------------------


def comparisons(run: Mapping[str, Any], refs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    hsfe = run["trajectory"]
    lc = refs["L-COMMON-s0"]["trajectory"]
    out: dict[str, Any] = {"HSFE_minus_reference": {}, "gain_vs_reference": {}}
    for name in ("L-COMMON-s0", "L-COMMON-s1", "GX-EGO2-s0", "GX-FIXED-s0"):
        ref = refs[name]["trajectory"]
        out["HSFE_minus_reference"][name] = _delta(hsfe, ref)
        out["gain_vs_reference"][name] = {kind: _metric(ref, kind) - _metric(hsfe, kind)
                                          for kind in ("best", "final", "last20")}
    out["promotion_thresholds"] = {
        "best_max": C.PROMOTION_BEST_MAX,
        "gain_vs_l_common_min": C.PROMOTION_GAIN_VS_L_COMMON,
        "local_gnn_level_best_max": C.LOCAL_GNN_LEVEL_BEST_MAX,
        "modest_gain_min": C.MODEST_GAIN_MIN,
    }
    gains = out["gain_vs_reference"]["L-COMMON-s0"]
    out["promotion_conditions"] = {
        "best_at_most_0.600": bool(_metric(hsfe, "best") <= C.PROMOTION_BEST_MAX),
        "final_gain_vs_l_common_at_least_0.020": bool(
            gains["final"] >= C.PROMOTION_GAIN_VS_L_COMMON),
        "last20_gain_vs_l_common_at_least_0.020": bool(
            gains["last20"] >= C.PROMOTION_GAIN_VS_L_COMMON),
    }
    out["promising_performance"] = bool(all(out["promotion_conditions"].values()))
    out["local_gnn_level_signal"] = bool(
        _metric(hsfe, "best") <= C.LOCAL_GNN_LEVEL_BEST_MAX
    )
    out["modest_gain"] = bool(
        max(gains["best"], gains["final"], gains["last20"]) >= C.MODEST_GAIN_MIN
    )
    return out


def decision(comp: Mapping[str, Any], checks_ok: bool, post_ok: bool) -> dict[str, Any]:
    conditions = dict(comp["promotion_conditions"])
    conditions["all_correctness_checks_pass"] = bool(checks_ok and post_ok)
    promising = bool(comp["promising_performance"] and checks_ok and post_ok)
    if promising:
        verdict = "STRUCTURAL_FUNCTION_PROMISING"
    elif comp["modest_gain"]:
        verdict = "MODEST_GAIN_NOT_PROMOTED"
    else:
        verdict = "NO_MATERIAL_ADVANCE"
    return {
        "decision": verdict,
        "development_scale": True,
        "note": ("development-scale decision rule, not a statistical equivalence test; "
                 "no extra seeds, no wider model, no larger radius, no extra controls"),
        "checks": {"pre_training": bool(checks_ok), "post_training": bool(post_ok)},
        "promotion_conditions": conditions,
        "promising_performance": bool(comp["promising_performance"]),
        "local_gnn_level_signal": bool(comp["local_gnn_level_signal"]),
        "local_gnn_level_threshold": C.LOCAL_GNN_LEVEL_BEST_MAX,
        "modest_gain": bool(comp["modest_gain"]),
        "attribution_boundary": (
            "any gain is attributable to the whole new encoder design; separating the "
            "real internal organisation from the aggregation order requires later matched controls"
        ),
    }


# ---------------------------------------------------------------------------
# curves
# ---------------------------------------------------------------------------


def curves_table(run: Mapping[str, Any], refs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    series = {name: refs[name]["trajectory"]["curves"] for name in
              ("L-COMMON-s0", "GX-EGO2-s0", "GX-FIXED-s0")}
    series["HSFE-s0"] = run["trajectory"]["curves"]
    for name, curves in series.items():
        for row in curves:
            rows.append({
                "series": name,
                "epoch": int(row["epoch"]),
                "train_rmse_raw": float(row["train_rmse_raw"]),
                "valid_rmse_raw": float(row["valid_rmse_raw"]),
            })
    return rows


def write_curves_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = ["series", "epoch", "train_rmse_raw", "valid_rmse_raw"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    C.atomic_write_text(path, buffer.getvalue())


def plot_curves(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = sorted(set(row["series"] for row in rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for name in series:
        subset = [row for row in rows if row["series"] == name]
        epochs = [row["epoch"] for row in subset]
        axes[0].plot(epochs, [row["train_rmse_raw"] for row in subset], label=name, lw=1.2)
        axes[1].plot(epochs, [row["valid_rmse_raw"] for row in subset], label=name, lw=1.2)
    axes[0].set_title("Train RMSE (raw)")
    axes[1].set_title("Valid RMSE (raw)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("RMSE")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"path": str(path.relative_to(C.REPO)), "series": series}


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args(argv)

    b = D.load_bundle()
    run = load_run("HSFE-s0")
    refs = {name: load_reference(name) for name in
            ("L-COMMON-s0", "L-COMMON-s1", "GX-EGO2-s0", "GX-FIXED-s0")}
    runs = {"HSFE-s0": run}
    pred_check = check_predictions(b, {**refs, **runs})
    C.write_json(C.ANALYSIS / "prediction_check.json", pred_check)
    if not pred_check["pass"]:
        raise SystemExit("aligned Valid prediction check failed")

    rows = main_table(runs, refs)
    write_main_table(C.ANALYSIS / "main_metrics.csv", rows)
    C.write_json(C.ANALYSIS / "main_metrics.json", {
        "rows": rows,
        "protocol_id": C.PROTOCOL_ID,
        "round_id": C.ROUND_ID,
        "test_accessed": False,
        "isolated_cache_sha256": C.EXPECTED_ISOLATED_SHA256,
    })

    order, row_ids, y_raw = T.split_targets(b, "valid")
    smiles_sorted = [b.smiles["valid"][int(i)] for i in order]
    clusters = scaffolds(smiles_sorted)
    C.write_json(C.ANALYSIS / "scaffold_check.json", {
        "n_rows": int(clusters.size),
        "n_clusters": int(np.unique(clusters).size),
        "singleton_clusters": int(sum(1 for c in np.unique(clusters) if int((clusters == c).sum()) == 1)),
        "note": "Valid is a scaffold split; the Bemis-Murcko clusters are molecule-level here",
    })
    bootstrap: dict[str, Any] = {
        "cluster": C.BOOTSTRAP["cluster"],
        "split": "valid",
        "n_rows": int(row_ids.size),
        "note": "paired aligned Valid predictions; resampling uncertainty only, not seed variation",
        "comparisons": {},
    }
    for name in ("L-COMMON-s0", "L-COMMON-s1", "GX-EGO2-s0", "GX-FIXED-s0"):
        bootstrap["comparisons"][name] = {}
        for kind in ("best", "final"):
            hsfe_valid = run[kind]["valid"]
            ref_valid = refs[name][kind]["valid"]
            if not np.array_equal(hsfe_valid["row_id"], row_ids):
                raise RuntimeError(f"HSFE {kind} Valid predictions are not aligned")
            if not np.array_equal(ref_valid["row_id"], row_ids):
                raise RuntimeError(f"{name} {kind} Valid predictions are not aligned")
            hsfe_sq = (np.asarray(hsfe_valid["pred_raw"], dtype=np.float64)
                       - np.asarray(hsfe_valid["y_raw"], dtype=np.float64)) ** 2
            ref_sq = (np.asarray(ref_valid["pred_raw"], dtype=np.float64)
                      - np.asarray(ref_valid["y_raw"], dtype=np.float64)) ** 2
            if not np.isfinite(hsfe_sq).all() or not np.isfinite(ref_sq).all():
                raise RuntimeError(f"{name} {kind}: non-finite squared errors")
            if args.skip_bootstrap:
                bootstrap["comparisons"][name][kind] = {"skipped": True}
            else:
                bootstrap["comparisons"][name][kind] = paired_bootstrap(hsfe_sq, ref_sq, clusters)
    C.write_json(C.ANALYSIS / "bootstrap.json", bootstrap)

    comp = comparisons(run, refs)
    checks_summary = C.read_json(C.ANALYSIS / "checks_summary.json")
    checks_post_path = C.ANALYSIS / "checks_post.json"
    checks_post = C.read_json(checks_post_path) if checks_post_path.is_file() else {"pass": False}
    dec = decision(comp, bool(checks_summary.get("pass")), bool(checks_post.get("pass")))
    C.write_json(C.ANALYSIS / "decision.json", dec)

    curves = curves_table(run, refs)
    write_curves_csv(C.ANALYSIS / "curves.csv", curves)
    curve_meta = plot_curves(C.ANALYSIS / "curves.png", curves)

    summary = {
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "test_accessed": False,
        "isolated_cache_sha256": C.EXPECTED_ISOLATED_SHA256,
        "executed_units": ["HSFE-s0"],
        "main_table": rows,
        "comparisons": comp,
        "decision": dec,
        "checks": dec["checks"],
        "prediction_check": bool(pred_check["pass"]),
        "bootstrap_comparisons": list(bootstrap["comparisons"]),
        "gpu_hours": {
            "new_units": {"HSFE-s0": float(run["trajectory"]["gpu_hours"])},
            "target": C.BUDGET_TARGET_HOURS,
            "hard": C.BUDGET_HARD_HOURS,
        },
        "wall_clock_minutes": float(run["trajectory"]["seconds_total"]) / 60.0,
        "curves": curve_meta,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log(f"analysis: {dec['decision']} | LOCAL_GNN_LEVEL_SIGNAL={dec['local_gnn_level_signal']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
