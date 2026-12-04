"""Analysis: main table, paired bootstrap, fixed branch decision.

Only the four new arms and the frozen historical s0 references are compared.
No model is trained here; no hyper-parameter or model choice is made.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

import nl_common as C


def _load_predictions(path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _valid_view(payload: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Select the Valid block from a stored predictions npz."""
    return {
        "row_id": np.asarray(payload["valid_row_id"], dtype=np.int64),
        "y_raw": np.asarray(payload["valid_y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(payload["valid_pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(payload["valid_pred_std"], dtype=np.float64),
    }


def _load_runs(results=None) -> dict[str, dict[str, Any]]:
    root = results or C.RESULTS
    out = {}
    for arm in C.ARM_ORDER:
        path = root / f"{arm}_s0" / "run.json"
        if not path.is_file():
            continue
        run = C.read_json(path)
        if run.get("status") == "completed" and int(run.get("epochs_run", -1)) == C.EPOCHS:
            out[arm] = run
    return out


def _align(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    ra = np.asarray(a["row_id"], dtype=np.int64)
    rb = np.asarray(b["row_id"], dtype=np.int64)
    common, ia, ib = np.intersect1d(ra, rb, assume_unique=True, return_indices=True)
    if common.size != ra.size or common.size != rb.size:
        raise RuntimeError(f"row ids not aligned: {ra.size} vs {rb.size}, common {common.size}")
    if not np.allclose(np.asarray(a["y_raw"])[ia], np.asarray(b["y_raw"])[ib]):
        raise RuntimeError("valid targets differ between prediction files")
    return common, np.asarray(a["y_raw"])[ia], np.asarray(a["pred_raw"])[ia], \
        np.asarray(b["pred_raw"])[ib]


def _paired_bootstrap(pred_a: Mapping[str, np.ndarray], pred_b: Mapping[str, np.ndarray],
                      n_resamples: int = C.BOOTSTRAP_RESAMPLES,
                      seed: int = C.BOOTSTRAP_SEED) -> dict[str, Any]:
    row_id, y, pa, pb = _align(pred_a, pred_b)
    rng = np.random.default_rng(int(seed))
    n = int(y.size)
    base_a = C.rmse(pa, y)
    base_b = C.rmse(pb, y)
    deltas = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        aa = np.sqrt(np.mean((pa[idx] - yy) ** 2))
        bb = np.sqrt(np.mean((pb[idx] - yy) ** 2))
        deltas[i] = aa - bb
    return {
        "n_rows": n,
        "rmse_a": float(base_a),
        "rmse_b": float(base_b),
        "delta_a_minus_b": float(base_a - base_b),
        "ci95_low": float(np.quantile(deltas, 0.025)),
        "ci95_high": float(np.quantile(deltas, 0.975)),
        "bootstrap_mean": float(deltas.mean()),
        "fraction_delta_gt_0": float(np.mean(deltas > 0)),
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "row_id_sha256": C.sha256_array(row_id),
    }


def bootstrap_all(preds: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
    out: dict[str, Any] = {"pairs": {}, "passes": True}
    for ref in ("NL-R32-LOG-PERM", "RAW-GNN-V_s0", "DICT-COUNT_s0"):
        for arm in C.ARM_ORDER:
            if arm == ref:
                continue
            key = f"{ref}_minus_{arm}" if ref == "NL-R32-LOG-PERM" else f"{arm}_minus_{ref}"
            if ref == "NL-R32-LOG-PERM":
                # positive delta means the control is worse (arm is better)
                a, b = preds[ref], preds[arm]
            else:
                a, b = preds[arm], preds[ref]
            out["pairs"][key] = _paired_bootstrap(a, b)
    return out


def _main_table(runs: Mapping[str, Mapping[str, Any]],
                preds: Mapping[str, Mapping[str, np.ndarray]]) -> list[dict[str, Any]]:
    rows = []
    for arm in C.ARM_ORDER:
        if arm not in runs:
            continue
        run = runs[arm]
        spec = C.ARMS[arm]
        final_rmse = C.rmse(preds[arm]["pred_raw"], preds[arm]["y_raw"])
        rows.append({
            "arm": arm,
            "r": int(spec["r"]),
            "transform": spec["transform"],
            "dropout": float(spec["dropout"]),
            "variant": spec["variant"],
            "params": int(run["parameters"]["n_parameters"]),
            "train_final": float(run["final"]["train_rmse_raw"]),
            "best_valid": float(run["best"]["valid_rmse_raw"]),
            "best_epoch": int(run["best"]["epoch"]),
            "final_valid": float(run["final"]["valid_rmse_raw"]),
            "last20_valid": float(run["last20"]["valid_rmse_raw"]),
            "final_valid_recomputed": float(final_rmse),
            "delta_vs_dict_count": float(run["final"]["valid_rmse_raw"]
                                         - C.REFERENCE["DICT-COUNT_s0"]["final_valid_rmse"]),
            "delta_vs_raw_gnn": float(run["final"]["valid_rmse_raw"]
                                      - C.REFERENCE["RAW-GNN-V_s0"]["final_valid_rmse"]),
            "gpu_hours": float(run["gpu_hours"]),
            "epochs_run": int(run["epochs_run"]),
        })
    return rows


def _reference_rows() -> list[dict[str, Any]]:
    rows = []
    for name in ("RAW-GNN-V_s0", "DICT-COUNT_s0", "DICT-V_s0"):
        ref = C.REFERENCE[name]
        run = C.read_json(ref["run"])
        preds = _load_predictions(ref["predictions"])
        recomputed = C.rmse(preds["valid_pred_raw"], preds["valid_y_raw"])
        rows.append({
            "name": name,
            "params": int(ref["params"]),
            "train_final": float(run["final"]["train_rmse_raw"]),
            "best_valid": float(ref["best_valid_rmse"]),
            "final_valid": float(ref["final_valid_rmse"]),
            "last20_valid": float(ref["last20_valid_rmse"]),
            "final_valid_recomputed": float(recomputed),
            "gpu_hours_historical": float(run["gpu_hours"]),
            "comparison_regime": "same host/GPU model as this round (SRR-v0, res A100)",
        })
    return rows


def decide(rows: list[dict[str, Any]], comps: Mapping[str, Any]) -> dict[str, Any]:
    main = {r["arm"]: r for r in rows if r["arm"] in C.MAIN_ARMS}
    if len(main) != 3:
        return {"label": "INCOMPLETE", "reason": "main arms missing"}
    min_final = min(r["final_valid"] for r in main.values())
    perm_delta = comps["pairs"]["NL-R32-LOG-PERM_minus_NL-R32-LOG"]
    a_cond1 = bool(min_final <= C.BRANCH_A_FINAL_MAX)
    a_cond2 = bool(perm_delta["delta_a_minus_b"] >= C.BRANCH_A_PERM_MINUS_LOG_MIN
                   and perm_delta["ci95_low"] > 0.0)
    b_cond1 = all(r["train_final"] < C.BRANCH_B_TRAIN_MAX for r in main.values())
    b_cond2 = all(r["final_valid"] > C.BRANCH_B_FINAL_MIN for r in main.values())
    if a_cond1 and a_cond2:
        label = "BRANCH_A_E2E_PROMISING"
    elif b_cond1 and b_cond2:
        label = "BRANCH_B_E2E_OVERFIT_BOTTLENECK"
    else:
        label = "BRANCH_C_UNDERFIT_OR_MIXED"
    return {
        "label": label,
        "A": {
            "min_main_final_le_0.680": a_cond1,
            "min_main_final": float(min_final),
            "perm_minus_log_ge_0.030": bool(perm_delta["delta_a_minus_b"]
                                           >= C.BRANCH_A_PERM_MINUS_LOG_MIN),
            "perm_minus_log_delta": float(perm_delta["delta_a_minus_b"]),
            "perm_minus_log_ci95": [float(perm_delta["ci95_low"]),
                                    float(perm_delta["ci95_high"])],
            "perm_minus_log_ci_excludes_zero": bool(perm_delta["ci95_low"] > 0.0),
            "satisfied": bool(a_cond1 and a_cond2),
        },
        "B": {
            "all_main_train_lt_0.35": b_cond1,
            "all_main_final_gt_0.720": b_cond2,
            "train_final": {k: float(v["train_final"]) for k, v in main.items()},
            "final_valid": {k: float(v["final_valid"]) for k, v in main.items()},
            "satisfied": bool(b_cond1 and b_cond2),
        },
        "C": {"satisfied": bool(not (a_cond1 and a_cond2) and not (b_cond1 and b_cond2))},
    }


def _markdown(rows: list[dict[str, Any]], refs: list[dict[str, Any]],
              comps: Mapping[str, Any], decision: Mapping[str, Any]) -> str:
    lines = ["| arm | Params | Train@final | Best Valid | Final Valid | Last20 Valid | "
             "Δ DICT-COUNT | Δ RAW-GNN-V | A100·h |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['params']:,} | {r['train_final']:.6f} | "
                     f"{r['best_valid']:.6f} | {r['final_valid']:.6f} | "
                     f"{r['last20_valid']:.6f} | {r['delta_vs_dict_count']:+.6f} | "
                     f"{r['delta_vs_raw_gnn']:+.6f} | {r['gpu_hours']:.4f} |")
    lines += ["", "| reference (historical s0) | Params | Train@final | Best Valid | "
                  "Final Valid | Last20 Valid |", "|---|---:|---:|---:|---:|---:|"]
    for r in refs:
        lines.append(f"| {r['name']} | {r['params']:,} | {r['train_final']:.6f} | "
                     f"{r['best_valid']:.6f} | {r['final_valid']:.6f} | "
                     f"{r['last20_valid']:.6f} |")
    pd = comps["pairs"]["NL-R32-LOG-PERM_minus_NL-R32-LOG"]
    lines += ["", f"PERM − LOG Final delta = {pd['delta_a_minus_b']:+.6f}, "
                  f"95% CI [{pd['ci95_low']:+.6f}, {pd['ci95_high']:+.6f}]."]
    lines += ["", f"Decision: **{decision['label']}**"]
    return "\n".join(lines) + "\n"


def main() -> int:
    runs = _load_runs()
    missing = [arm for arm in C.ARM_ORDER if arm not in runs]
    if missing:
        raise SystemExit(f"completed runs missing: {missing}")
    preds = {arm: _valid_view(_load_predictions(
        C.RESULTS / f"{arm}_s0" / "final_predictions.npz")) for arm in C.ARM_ORDER}
    for arm in C.ARM_ORDER:
        stored_rmse = C.rmse(preds[arm]["pred_raw"], preds[arm]["y_raw"])
        logged = runs[arm]["final"]["valid_rmse_raw"]
        if abs(stored_rmse - logged) > 1e-9:
            raise RuntimeError(f"{arm}: stored predictions do not match the logged Final RMSE")
    refs = _reference_rows()
    ref_preds = {name: _valid_view(_load_predictions(C.REFERENCE[name]["predictions"]))
                 for name in ("RAW-GNN-V_s0", "DICT-COUNT_s0")}
    all_preds = dict(preds)
    all_preds.update(ref_preds)
    comps = bootstrap_all(all_preds)
    rows = _main_table(runs, preds)
    decision = decide(rows, comps)
    for arm in C.ARM_ORDER:
        pd = comps["pairs"][f"{arm}_minus_RAW-GNN-V_s0"]
        pd2 = comps["pairs"][f"{arm}_minus_DICT-COUNT_s0"]
        C.log(f"{arm}: final {runs[arm]['final']['valid_rmse_raw']:.6f} "
              f"vs RAW {pd['delta_a_minus_b']:+.6f} "
              f"vs COUNT {pd2['delta_a_minus_b']:+.6f}")

    payload = {
        "schema": "nlre-analysis-v1",
        "round": C.ROUND_ID,
        "git": C.git_state(),
        "arms": rows,
        "references": refs,
        "teacher_probe_reference_only": C.TEACHER_PROBE_REFERENCE,
        "bootstrap": comps,
        "decision": decision,
        "budget": {
            "total_actual_a100_hours": float(sum(r["gpu_hours"] for r in rows)),
            "total_timing_extrapolated_a100_hours": C.read_json(
                C.ANALYSIS / "timing_summary.json")["total_extrapolated_a100_hours"]
            if (C.ANALYSIS / "timing_summary.json").is_file() else None,
            "target": C.BUDGET["target_a100_hours"],
            "hard": C.BUDGET["hard_a100_hours"],
        },
        "test_accessed": False,
        "teacher_accessed": False,
        "created_at": C.utcnow(),
    }
    C.write_json(C.ANALYSIS / "results.json", payload)
    C.write_json(C.ANALYSIS / "comparisons.json", comps)
    C.write_json(C.ANALYSIS / "main_table.json", rows)
    import csv

    with (C.ANALYSIS / "main_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    C.atomic_write_text(C.ANALYSIS / "main_table.md", _markdown(rows, refs, comps, decision))
    C.log(f"decision {decision['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
