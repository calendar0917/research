"""Post-run analysis: tables, budget accounting, thresholds and verdict.

Reads only the local run artefacts (``runs/<dataset>/.../manifest.json`` and
``curves.csv``), which are produced by ``r2m_train``.  Official Test data is not
read here either.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import r2m_common as C


def _curves(run_dir: Path) -> list[dict[str, Any]]:
    import csv

    path = run_dir / "curves.csv"
    with path.open() as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_runs(runs_dir: Path | None = None) -> dict[str, Any]:
    runs_dir = Path(runs_dir or C.RUNS_DIR)
    out: dict[str, Any] = {}
    for name in ("zinc", "pcba"):
        candidates = sorted((runs_dir / name).glob("*/manifest.json"))
        if not candidates:
            continue
        run_dir = candidates[-1].parent
        manifest = C.read_json(candidates[-1])
        out[name] = {"dir": str(run_dir), "manifest": manifest,
                     "curves": _curves(run_dir)}
    return out


def main_table(runs: Mapping[str, Any]) -> dict[str, Any]:
    cfg = C.read_json(C.CONFIG_PATH)
    table: dict[str, Any] = {}
    for name, run in runs.items():
        m = run["manifest"]
        curves = run["curves"]
        metric_key = "valid_mae" if name == "zinc" else "valid_ap"
        valid = np.asarray([float(r["valid_metric"]) for r in curves])
        window = 20 if name == "zinc" else 5
        medians = [float(np.median(valid[i:i + window]))
                   for i in range(0, max(1, valid.size - window + 1))]
        table[name] = {
            "run": m["run_id"], "dir": run["dir"],
            "best_valid": float(m["best"]["value"]), "best_epoch": int(m["best"]["epoch"]),
            "final_valid": float(m["final_valid"]),
            "final_valid_recomputed": float(m["final_valid_recomputed"]),
            "best_valid_recomputed": float(m["best_valid_recomputed"]),
            "tail_mean": float(m["tail"]["valid_mean"]),
            "tail_epochs": m["tail"]["epochs"],
            "window_median_best": float(min(medians)) if medians else None,
            "window": window,
            "epochs": int(m["epochs"]), "steps": int(m["total_steps_run"]),
            "horizon": m["horizon"],
            "params": m["params"], "wall_seconds": float(m["wall_seconds"]),
            "gpu_hours": float(m["gpu_hours"]),
            "train_seconds": float(m["train_seconds"]),
            "peak_vram_bytes": int(m["peak_vram_bytes"]),
            "epoch_seconds_mean": float(m["epoch_seconds_mean"]),
            "collate_seconds_mean": float(m["collate_seconds_mean"]),
            "metric": metric_key,
            "dataset": name,
            "n_fit": int(m["n_fit"]), "n_eval": int(m["n_eval"]),
            "test_read": False, "test_inference": False,
        }
    return table


def verdict(table: Mapping[str, Any]) -> dict[str, Any]:
    cfg = C.read_json(C.CONFIG_PATH)
    th = cfg["thresholds"]
    ref = cfg["historical_reference"]

    def zinc_band(mae: float) -> str:
        if mae <= th["zinc"]["strong_max_mae"]:
            return "STRONG"
        if mae <= th["zinc"]["near_max_mae"]:
            return "NEAR_REFERENCE"
        return "CLEARLY_BEHIND"

    def pcba_band(ap: float) -> str:
        if ap >= th["pcba"]["strong_min_ap"]:
            return "STRONG"
        if ap >= th["pcba"]["near_min_ap"]:
            return "NEAR_REFERENCE"
        if ap >= th["pcba"]["general_min_ap"]:
            return "GENERAL"
        return "BEHIND_W2"

    out: dict[str, Any] = {"bands": {}, "gaps": {}}
    if "zinc" in table:
        best = table["zinc"]["best_valid"]
        out["bands"]["zinc"] = zinc_band(best)
        out["gaps"]["zinc"] = {
            "vs_LCRC_A_s0": float(best - ref["zinc"]["LCRC-A_s0_valid_mae"]),
            "vs_DCCL_s0": float(best - ref["zinc"]["DCC-L_s0_valid_mae"]),
            "vs_DCCL_4seed_mean": float(best - ref["zinc"]["DCC-L_4seed_mean_valid_mae"]),
            "vs_L_COMMON": float(best - ref["zinc"]["L-COMMON_s0_valid_mae"]),
            "strongest_nonrecursive": "DCC-L 4-seed mean 0.075990 (train-only SSL init)",
        }
    if "pcba" in table:
        best = table["pcba"]["best_valid"]
        out["bands"]["pcba"] = pcba_band(best)
        out["gaps"]["pcba"] = {
            "vs_FIXED1_s0": float(best - ref["pcba"]["FIXED1_s0_valid_ap"]),
            "vs_FIXED1_s1": float(best - ref["pcba"]["FIXED1_s1_valid_ap"]),
            "vs_DYNAMIC_s0": float(best - ref["pcba"]["DYNAMIC_s0_valid_ap"]),
            "vs_W2": float(best - ref["pcba"]["W2_valid_ap"]),
            "vs_L_COMMON": float(best - ref["pcba"]["L-COMMON_valid_ap"]),
            "strongest_nonrecursive": "FIXED1 s0 0.275847 (single-hop fixed-source, not this architecture)",
        }
    reached = sum(1 for band in out["bands"].values()
                  if band in ("STRONG", "NEAR_REFERENCE"))
    horizon_limited = any(v["horizon"] != "full" for v in table.values())
    if len(out["bands"]) < 2:
        out["verdict"] = "INCONCLUSIVE_BUDGET"
    elif horizon_limited and reached == 0:
        out["verdict"] = "INCONCLUSIVE_BUDGET"
    elif reached == 2:
        out["verdict"] = "BOTH_COMPETITIVE"
    elif reached == 1:
        out["verdict"] = "DATASET_DEPENDENT"
    else:
        out["verdict"] = "BOTH_BELOW_REFERENCE" if not horizon_limited \
            else "INCONCLUSIVE_BUDGET"
    out["horizon_limited"] = bool(horizon_limited)
    out["n_datasets_at_or_above_near_reference"] = int(reached)
    out["note"] = ("single seed; thresholds are exploratory screening bands, "
                   "not statistical significance or equivalence tests")
    return out


def budget(table: Mapping[str, Any]) -> dict[str, Any]:
    cfg = C.read_json(C.CONFIG_PATH)
    wall = float(sum(v["wall_seconds"] for v in table.values()))
    gpu = float(sum(v["gpu_hours"] for v in table.values()))
    out = {
        "wall_seconds_sum": wall, "wall_minutes_sum": wall / 60.0,
        "wall_minutes_parallel": max((v["wall_seconds"] for v in table.values()),
                                     default=0.0) / 60.0,
        "gpu_hours": gpu,
        "peak_vram_bytes_max": int(max((v["peak_vram_bytes"] for v in table.values()),
                                       default=0)),
        "target_minutes": cfg["budget"]["wall_target_minutes"],
        "hard_minutes": cfg["budget"]["wall_hard_minutes"],
        "gpu_hours_hard": cfg["budget"]["gpu_hours_hard"],
        "within_wall_hard": bool(max((v["wall_seconds"] for v in table.values()),
                                     default=0.0) / 60.0 <= cfg["budget"]["wall_hard_minutes"]),
        "within_gpu_hard": bool(gpu <= cfg["budget"]["gpu_hours_hard"]),
        "per_dataset": {k: {"wall_minutes": v["wall_seconds"] / 60.0,
                            "gpu_hours": v["gpu_hours"],
                            "epochs": v["epochs"], "horizon": v["horizon"]}
                        for k, v in table.items()},
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=None)
    args = parser.parse_args()
    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit("no completed runs found")
    table = main_table(runs)
    verdict_payload = verdict(table)
    budget_payload = budget(table)
    C.write_json(C.ANALYSIS_DIR / "main_table.json", table)
    C.write_csv(C.ANALYSIS_DIR / "main_table.csv",
                [{**{k: v for k, v in row.items() if not isinstance(v, dict)},
                  "params_total": row["params"]["total"],
                  "params_encoder": row["params"]["encoder"],
                  "params_readout": row["params"]["readout"]}
                 for row in table.values()])
    C.write_json(C.ANALYSIS_DIR / "verdict.json", verdict_payload)
    C.write_json(C.ANALYSIS_DIR / "budget.json", budget_payload)
    print(json.dumps({"verdict": verdict_payload, "budget": budget_payload}, indent=1))


if __name__ == "__main__":
    main()
