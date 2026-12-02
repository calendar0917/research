"""Aggregation, matched comparisons, support groups and branch decisions.

Reads only the round's own run records and per-molecule predictions.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import skf_common as S
import skf_train as T

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def read_runs(arms: Sequence[str]) -> dict[str, dict]:
    out = {}
    for arm in arms:
        path = S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "train.json"
        out[arm] = S.read_json(path) if path.exists() else None
    return out


def load_pred(arm: str) -> dict[str, np.ndarray] | None:
    path = S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "valid_pred.npz"
    if not path.exists():
        return None
    with np.load(path) as h:
        return {k: h[k] for k in h.files}


def paired_bootstrap(err_a: np.ndarray, err_b: np.ndarray, draws: int = BOOTSTRAP_DRAWS,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(err_a)
    idx = rng.integers(0, n, size=(draws, n))
    delta = err_a - err_b
    samples = delta[idx].mean(axis=1)
    return {
        "n": int(n),
        "mean_delta": float(delta.mean()),
        "ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
        "draws": int(draws),
        "seed": int(seed),
    }


def support_groups() -> dict[str, np.ndarray]:
    """Two clearly separated support definitions for Valid molecules.

    ``R1``  adapted historical口径: the molecule-level fraction of atoms whose
            exact rooted R1 environment occurs in Train.  ``fully_supported`` is
            fraction >= 0.999, ``low_support`` is 0 < unseen < 1, and
            ``unseen_environment`` is that *every* atom environment is unseen.
            NOTE: the historical DCC-L run used its own radius-2 environment
            vocabulary; this round's vocabulary is the exact rooted R1 ego
            identity, so the two are NOT byte-identical (reported as a
            limitation, not as a re-derivation of the historical numbers).
    ``R2``  this round's exact positivity: the molecule-level fraction of atoms
            whose exact rooted R2 identity occurs in Train, plus the atom-level
            Train occurrence count of that R2 identity (tercile cuts on Valid).
    """
    reg = np.load(S.DATA / "structure_registry.npz")
    valid = S.LD.load_cache("valid")
    tr_r1 = np.asarray(reg["train_r1_id"])
    tr_r2 = np.asarray(reg["train_r2_id"])
    v_r1 = np.asarray(reg["valid_r1_id"])
    v_r2 = np.asarray(reg["valid_r2_id"])
    seen_r1 = np.zeros(int(max(tr_r1.max(), v_r1.max())) + 1, dtype=bool)
    seen_r1[np.unique(tr_r1)] = True
    seen_r2 = np.zeros(int(max(tr_r2.max(), v_r2.max())) + 1, dtype=bool)
    seen_r2[np.unique(tr_r2)] = True
    occ_r2 = np.bincount(tr_r2, minlength=seen_r2.size)
    atom_ptr = np.asarray(valid["atom_ptr"], dtype=np.int64)
    n_mol = int(valid["n_molecules"])
    n_atoms = np.diff(atom_ptr)
    s1 = np.zeros(n_mol)
    s2 = np.zeros(n_mol)
    occ_valid = np.zeros(n_mol)
    for m in range(n_mol):
        a0, a1 = int(atom_ptr[m]), int(atom_ptr[m + 1])
        s1[m] = seen_r1[v_r1[a0:a1]].mean()
        s2[m] = seen_r2[v_r2[a0:a1]].mean()
        occ_valid[m] = np.mean(occ_r2[v_r2[a0:a1]])
    cuts = np.quantile(occ_valid, [1 / 3, 2 / 3])
    return {
        "r1_seen_fraction": s1,
        "r2_seen_fraction": s2,
        "r2_mean_occurrence": occ_valid,
        "r2_occurrence_cuts": cuts,
        "n_atoms": n_atoms,
    }


def group_table(preds: Mapping[str, np.ndarray], y: np.ndarray, masks: Mapping[str, np.ndarray],
                base: str = "BASE") -> list[dict]:
    rows = []
    errs = {arm: np.abs(p - y) for arm, p in preds.items()}
    total_err = {arm: float(e.sum()) for arm, e in errs.items()}
    for name, mask in masks.items():
        n = int(mask.sum())
        if n == 0:
            continue
        entry = {"group": name, "n": n, "fraction": float(n / len(y)),
                 "models": {}, "contrasts": {}}
        for arm, e in errs.items():
            entry["models"][arm] = {
                "mae": float(e[mask].mean()),
                "ae_share": float(e[mask].sum() / max(total_err[arm], 1e-12)),
            }
        for arm in errs:
            if arm == base or base not in errs:
                continue
            entry["contrasts"][f"{arm}_minus_{base}"] = paired_bootstrap(
                errs[arm][mask], errs[base][mask])
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    args = ap.parse_args(argv)
    arms = args.arms or [a for a in T.ARMS
                         if (S.RUNS / f"{a.lower().replace('-', '_')}_s0" / "train.json").exists()]
    runs = read_runs(arms)
    arms = [a for a in arms if runs.get(a)]

    main_rows = []
    for arm in arms:
        r = runs[arm]
        main_rows.append({
            "dataset": "zinc", "arm": arm, "seed": r["seed"], "training_scope": "official_train_10k",
            "train_unique_labels": 10000, "parameters_theta": r["parameters_theta"],
            "parameters_state": r["parameters_state"], "parameters_coupling": r["parameters_coupling"],
            # ERM: w is inside parameters_theta; INFER: theta + the 64 solved w numbers
            "deployment_parameter_count": int(r["parameters_theta"])
            + int(r.get("parameters_coupling") or 0)
            + (64 if r.get("kind") == "infer" else 0),
            "completed_epochs": r["epochs_completed"], "completed_outer_updates": r["global_step"],
            "best_epoch": r["best_epoch"], "best_valid": r["best_valid"],
            "endpoint_valid": r["endpoint_valid"], "tail3_valid": r["mean_last3_grid_valid"],
            "train_metric_at_best": r["train_metric_at_best"],
            "train_metric_at_final": r["train_metric_at_final"],
            "wall_seconds": r["wall_seconds"],
            "gpu_hours": float(r["wall_seconds"] / 3600.0),
            "grouping": r["grouping"], "coupling": r["coupling"],
        })
    with open(S.ANALYSIS / "main_metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(main_rows[0].keys()) if main_rows else [])
        if main_rows:
            writer.writeheader()
            writer.writerows(main_rows)
    # ---- MolLipo rows ---------------------------------------------------
    lipo_rows = []
    lipo_runs = {}
    for path in sorted((S.RUNS).glob("lipo_*/train.json")):
        r = S.read_json(path)
        lipo_runs[r["arm"]] = r
        p = r.get("parameters", {})
        lipo_rows.append({
            "dataset": "mollipo", "arm": r["arm"], "seed": r["seed"],
            "training_scope": "official_train_3360", "train_unique_labels": 3360,
            "parameters_theta": p.get("parameters_theta"), "parameters_state": p.get("parameters_state"),
            "parameters_coupling": p.get("parameters_coupling"),
            "deployment_parameter_count": (p.get("parameters_theta") or 0)
            + (p.get("parameters_coupling") or 0)
            + (64 if r.get("kind") == "infer" else 0),
            "completed_epochs": r["epochs_completed"], "completed_outer_updates": r["global_step"],
            "best_epoch": r["best_epoch"], "best_valid": r["best_valid"],
            "endpoint_valid": r["endpoint_valid"], "tail3_valid": r["mean_last3_grid_valid"],
            "train_metric_at_best": r["train_metric_at_best"],
            "train_metric_at_final": r["train_metric_at_final"],
            "wall_seconds": r["wall_seconds"], "gpu_hours": r["wall_seconds"] / 3600.0,
            "grouping": r["grouping"], "coupling": r["coupling"],
        })
    main_rows_all = main_rows + lipo_rows
    with open(S.ANALYSIS / "main_metrics.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(main_rows_all[0].keys()))
        writer.writeheader()
        writer.writerows(main_rows_all)
    S.write_json(S.ANALYSIS / "main_metrics.json",
                 {"rows": main_rows_all,
                  "horizon_epochs": {a: runs[a]["epochs_requested"] for a in arms}})
    lipo_comparison = []
    for a, b in (("L-I-R", "L-E-R"), ("L-I-R", "L-BASE"), ("L-E-R", "L-BASE"),
                 ("L-I-N", "L-BASE"), ("L-I-R", "L-I-N"), ("L-I-RC", "L-I-R"),
                 ("L-I-NC", "L-I-N"), ("L-I-RC", "L-I-NC")):
        if a in lipo_runs and b in lipo_runs:
            ra, rb = lipo_runs[a], lipo_runs[b]
            lipo_comparison.append({
                "a": a, "b": b, "a_best": ra["best_valid"], "b_best": rb["best_valid"],
                "gain_best": float(rb["best_valid"] - ra["best_valid"]),
                "a_endpoint": ra["endpoint_valid"], "b_endpoint": rb["endpoint_valid"],
                "gain_end": float(rb["endpoint_valid"] - ra["endpoint_valid"]),
            })
    with open(S.ANALYSIS / "matched_comparisons_lipo.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(lipo_comparison[0].keys())
                                if lipo_comparison else [])
        if lipo_comparison:
            writer.writeheader()
            writer.writerows(lipo_comparison)
    S.write_json(S.ANALYSIS / "matched_comparisons_lipo.json", {"rows": lipo_comparison})

    # ---- matched comparisons -------------------------------------------
    def grid_to(arm: str, horizon: int) -> dict:
        """Best / endpoint over the arm's own grid *up to* ``horizon`` epochs."""
        grid = [c for c in runs[arm]["curve"] if c["epoch"] <= horizon]
        if not grid:
            return {"best": None, "best_epoch": None, "endpoint": None}
        best = min(grid, key=lambda c: (c["valid_mae"], c["epoch"]))
        return {"best": best["valid_mae"], "best_epoch": best["epoch"],
                "endpoint": grid[-1]["valid_mae"], "endpoint_epoch": grid[-1]["epoch"]}

    pairs = [("I-G", "E-G"), ("I-R", "E-R"), ("I-N", "E-N"), ("I-R", "I-N"), ("E-R", "E-N"),
             ("I-RC", "I-R"), ("I-NC", "I-N"), ("I-RC", "E-R"), ("I-NC", "E-N"),
             ("I-RC", "I-NC"), ("I-G", "BASE"), ("E-R", "BASE"), ("I-R", "BASE"),
             ("E-G", "BASE"), ("I-N", "BASE"), ("E-N", "BASE")]
    comparison = []
    for a, b in pairs:
        if a not in runs or a not in runs or a == b:
            continue
        if b == "I-RC-NULLREF":
            b = "I-NC"
            if b not in runs:
                continue
        if b not in runs:
            continue
        ra, rb = runs[a], runs[b]
        h = int(ra["epochs_requested"])
        ga, gb = grid_to(a, h), grid_to(b, h)
        comparison.append({
            "a": a, "b": b,
            "horizon": h,
            "a_best": ra["best_valid"], "b_best": rb["best_valid"],
            "gain_best": float(rb["best_valid"] - ra["best_valid"]),
            "a_endpoint": ra["endpoint_valid"], "b_endpoint": rb["endpoint_valid"],
            "gain_end": float((rb["endpoint_valid"] or 0) - (ra["endpoint_valid"] or 0)),
            "same_horizon": ra["epochs_requested"] == rb["epochs_requested"],
            "a_best_up_to_H": ga["best"], "b_best_up_to_H": gb["best"],
            "gain_best_up_to_H": (None if ga["best"] is None or gb["best"] is None
                                  else float(gb["best"] - ga["best"])),
            "a_endpoint_up_to_H": ga["endpoint"], "b_endpoint_up_to_H": gb["endpoint"],
            "gain_end_up_to_H": (None if ga["endpoint"] is None or gb["endpoint"] is None
                                 else float(gb["endpoint"] - ga["endpoint"])),
        })
    with open(S.ANALYSIS / "matched_comparisons.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comparison[0].keys()) if comparison else [])
        if comparison:
            writer.writeheader()
            writer.writerows(comparison)

    # ---- support groups ------------------------------------------------
    preds = {a: load_pred(a) for a in arms}
    preds = {a: p for a, p in preds.items() if p is not None}
    groups_payload: dict[str, Any] = {}
    if preds:
        any_arm = next(iter(preds))
        y = preds[any_arm]["y"].astype(np.float64)
        pred_map = {a: p["pred"].astype(np.float64) for a, p in preds.items()}
        sg = support_groups()
        masks_r1 = {
            "r1_fully_supported": sg["r1_seen_fraction"] >= 0.999,
            "r1_low_support": (sg["r1_seen_fraction"] > 0) & (sg["r1_seen_fraction"] < 0.999),
            "r1_unseen_environment": sg["r1_seen_fraction"] <= 0,
        }
        masks_r2 = {
            "r2_all_atoms_seen": sg["r2_seen_fraction"] >= 0.999,
            "r2_partial": (sg["r2_seen_fraction"] > 0) & (sg["r2_seen_fraction"] < 0.999),
            "r2_no_atom_seen": sg["r2_seen_fraction"] <= 0,
        }
        q1, q2 = sg["r2_occurrence_cuts"]
        masks_r2freq = {
            "r2_occ_low": sg["r2_mean_occurrence"] <= q1,
            "r2_occ_mid": (sg["r2_mean_occurrence"] > q1) & (sg["r2_mean_occurrence"] <= q2),
            "r2_occ_high": sg["r2_mean_occurrence"] > q2,
        }
        groups_payload["r1_historical_adjusted"] = group_table(pred_map, y, masks_r1)
        groups_payload["r2_exact_identity"] = group_table(pred_map, y, masks_r2)
        groups_payload["r2_occurrence_tercile"] = group_table(pred_map, y, masks_r2freq)
        groups_payload["thresholds"] = {
            "r1_fully_supported": "fraction of atoms whose exact rooted R1 key occurs in Train >= 0.999",
            "r2_all_atoms_seen": "fraction of atoms whose exact rooted R2 key occurs in Train >= 0.999",
            "r2_occurrence_cuts": [float(q1), float(q2)],
            "note": "R1 is an adapted version of the historical support口径 (DCC-L used its own "
                    "radius-2 environment vocabulary); R2 is this round's exact induced identity.",
        }
        with open(S.ANALYSIS / "support_group_metrics.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["definition", "group", "n", "fraction", "arm", "mae", "ae_share",
                             "contrast_vs_BASE", "delta", "ci_low", "ci_high"])
            for definition, rows in groups_payload.items():
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    for arm, vals in row["models"].items():
                        c = row["contrasts"].get(f"{arm}_minus_BASE")
                        writer.writerow([definition, row["group"], row["n"], row["fraction"], arm,
                                         vals["mae"], vals["ae_share"],
                                         c is not None,
                                         None if c is None else c["mean_delta"],
                                         None if c is None else c["ci95"][0],
                                         None if c is None else c["ci95"][1]])
    S.write_json(S.ANALYSIS / "support_group_metrics.json", groups_payload)

    # ---- branch decisions ----------------------------------------------
    decisions: dict[str, Any] = {"protocol_id": S.PROTOCOL_ID, "arms_present": arms}
    nulls = S.read_json(S.ANALYSIS / "structure_registry.json")
    decisions["matched_null_available"] = bool(nulls["null_available"])
    decisions["horizon"] = {a: runs[a]["epochs_requested"] for a in arms}

    diag_path = S.ANALYSIS / "state_inference_summary.json"
    diag = S.read_json(diag_path) if diag_path.exists() else None
    activity = {}
    if diag:
        for arm, entry in diag.get("arms", {}).items():
            d = entry["episode_diagnostics"]
            activity[arm] = {"label": d.get("activity_label", "n/a"),
                             "median_relative_reduction": d.get("median_relative_reduction"),
                             "median_rms_pred_change": d.get("median_rms_pred_change")}
    decisions["state_activity"] = activity
    active = [a for a, v in activity.items() if v["label"] == "ACTIVE_STATE_INFERENCE"]
    decisions["phase_b_gate"] = {
        "matched_null_available": decisions["matched_null_available"],
        "active_infer_arms": active,
        "thresholds": {"relative_support_reduction": 0.01, "rms_query_prediction_change": 0.005},
        "valid_state_gain_alternative": 0.002,
    }
    # stage-C screen
    screen = []
    for i_arm, e_arm in (("I-G", "E-G"), ("I-R", "E-R"), ("I-N", "E-N"),
                         ("I-RC", "E-R"), ("I-NC", "E-N")):
        if i_arm in runs and e_arm in runs:
            h = int(runs[i_arm]["epochs_requested"])
            gi, ge_ = grid_to(i_arm, h), grid_to(e_arm, h)
            gb = float(ge_["best"] - gi["best"])
            gend = float(ge_["endpoint"] - gi["endpoint"])
            screen.append({"infer": i_arm, "erm": e_arm, "horizon": h,
                           "gain_best": gb, "gain_end": gend,
                           "gain_best_full_horizon": float(runs[e_arm]["best_valid"]
                                                           - runs[i_arm]["best_valid"]),
                           "passes": bool(gb >= 0.003 and gend > 0)})
    decisions["performance_screen"] = screen
    if "I-R" in runs and "I-N" in runs:
        decisions["structural_specificity_reference"] = {
            "I-R_minus_I-N_best": float(runs["I-N"]["best_valid"] - runs["I-R"]["best_valid"]),
            "I-R_minus_I-N_end": float((runs["I-N"]["endpoint_valid"] or 0)
                                       - (runs["I-R"]["endpoint_valid"] or 0)),
            "threshold": 0.002,
        }
    decisions["stage_c_triggered"] = bool(any(s["passes"] for s in screen))
    S.write_json(S.ANALYSIS / "branch_decisions.json", decisions)
    S.log(f"[analysis] arms={arms} written main_metrics/matched_comparisons/support_groups/branch_decisions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
