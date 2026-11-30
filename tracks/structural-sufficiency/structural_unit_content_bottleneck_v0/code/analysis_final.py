"""Assemble SUCB-v0 metrics, paired contrasts, branch decisions and manifest."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

import sucb_common as U
import spba_common as C

RR_EXPERIMENT = {"A-INV-MEAN": "sucb-inv-mean", "A-INV-NORM": "sucb-inv-norm",
                 "A-ALL-NORM": "sucb-all-norm", "C-FREE-TABLE": "sucb-free-table",
                 "EARLY-VECTOR": "sucb-early-vector", "LOCAL-VECTOR": "sucb-local-vector"}
REGISTRY = [
    # tag, inventory, normalisation, reader, params/df label
    ("P-COUNT", "FULL+COARSE 1527", "n/sqrt(N)+size", "MLP 1529-128-128-1", "212,481"),
    ("MOTIF-EARLY", "FROZEN-INV 1431", "n/N", "shared enc 784-64-32 + 132 head", "60,897"),
    ("MOTIF-LOCAL", "FROZEN-INV 1431", "n/N", "per-atom scalar + mean", "60,897"),
    ("PRIMITIVE-LOCAL", "primitives only", "n/N", "per-atom scalar + mean", "60,897"),
    ("B-FROZEN", "FROZEN-INV 1431", "n/sqrt(N)", "ridge (linear kernel)", "df"),
    ("B-ALL", "ALL-SEEN-INV 10976", "n/sqrt(N)", "ridge (linear kernel)", "df"),
    ("B-ORIGINAL", "FULL+COARSE 1527", "n/sqrt(N)", "ridge (linear kernel)", "df"),
    ("B-RECURSIVE", "L0-L2 13922", "n/sqrt(N)", "ridge (linear kernel)", "df"),
    ("D-SIGNATURE", "D_fit root signatures", "n/sqrt(N)", "ridge (linear kernel)", "df"),
    ("D-JOINT", "0.5 FROZEN + 0.5 SIGNATURE", "n/sqrt(N)", "ridge (two kernels)", "df"),
    ("A-INV-MEAN", "FROZEN-INV 1431", "n/N", "MLP 1431-128-128-1", "199,937"),
    ("A-INV-NORM", "FROZEN-INV 1431", "n/sqrt(N)+size", "MLP 1433-128-128-1", "200,193"),
    ("A-ALL-NORM", "ALL-SEEN-INV 10976", "n/sqrt(N)+size", "MLP 10978-128-128-1", "1,421,953"),
    ("C-FREE-TABLE", "FROZEN-INV 1431", "n/N", "free 32-d/type + 132 head", "54,369"),
    ("EARLY-VECTOR", "FROZEN-INV 1431", "n/N", "rho(F(mean z))", "65,090"),
    ("LOCAL-VECTOR", "FROZEN-INV 1431", "n/N", "rho(mean F(z))", "65,090"),
]
HIST = {"P-COUNT", "MOTIF-EARLY", "MOTIF-LOCAL", "PRIMITIVE-LOCAL"}
NEURAL = {"A-INV-MEAN", "A-INV-NORM", "A-ALL-NORM", "C-FREE-TABLE",
          "EARLY-VECTOR", "LOCAL-VECTOR"}
RIDGE_TAG = {"B-FROZEN": "ridge-B-FROZEN", "B-ALL": "ridge-B-ALL",
             "B-ORIGINAL": "ridge-B-ORIGINAL", "B-RECURSIVE": "ridge-B-RECURSIVE",
             "D-SIGNATURE": "ridge-D-SIGNATURE", "D-JOINT": "ridge-D-JOINT"}


def report(tag: str) -> dict:
    return json.loads((U.RUNS / tag / "report.json").read_text())


def metrics_rows() -> list[dict]:
    ver = U.read_json(U.ANALYSIS / "verification.json")
    hist = ver["checks"]["historical_predictions"]
    ridge = {r["representation"]: r for r in U.read_json(U.ANALYSIS / "ridge.json")["rows"]}
    ridge.update({r["representation"]: r for r in
                  U.read_json(U.ANALYSIS / "phaseD_signature.json")["rows"]})
    sens = {r["representation"]: r for r in
            U.read_json(U.ANALYSIS / "ridge.json")["sensitivity"]}
    out = []
    for tag, inv, norm, reader, cap in REGISTRY:
        row = {"arm": tag, "inventory": inv, "normalisation": norm, "reader": reader,
               "params_or_df": cap, "fit_rmse": "", "cv_rmse": "", "check_rmse": "",
               "valid_rmse": "", "selected_dof": "", "actual_dof": "",
               "n_columns": "", "n_fit_supported_columns": "", "notes": ""}
        try:
            if tag in HIST:
                m = hist[tag]
                row.update({"fit_rmse": m["fit_rmse"], "check_rmse": m["check_rmse"],
                            "valid_rmse": m["valid_rmse"], "notes": "historical, reused"})
            elif tag in RIDGE_TAG:
                r = ridge[tag if tag in ridge else tag]
                row.update({"fit_rmse": r["fit_rmse"], "cv_rmse": r["cv_rmse"],
                            "check_rmse": r["check_rmse"], "valid_rmse": r["valid_rmse"],
                            "selected_dof": r["selected_dof"], "actual_dof": r["actual_dof"],
                            "n_columns": r.get("n_columns", ""),
                            "n_fit_supported_columns": r.get("n_fit_supported_columns", "")})
            elif tag in NEURAL:
                r = report(tag)
                m = r["metrics_best"]
                row.update({"fit_rmse": m["fit"]["rmse"], "check_rmse": m["check"]["rmse"],
                            "valid_rmse": m["valid"]["rmse"],
                            "params_or_df": f"{r['active_parameters']:,}",
                            "n_columns": r["parameter_ledger"].get("input_dim", ""),
                            "notes": f"best epoch {r['best_epoch']}; gpu_h {r['gpu_hours']:.4f}"})
        except Exception as exc:  # missing conditional arm
            row["notes"] = f"not available ({exc})"
        out.append(row)
    # sensitivity rows
    for tag in ("B-FROZEN", "B-ALL", "B-RECURSIVE"):
        r = sens.get(tag)
        if not r:
            continue
        out.append({"arm": tag + "-EQUALBLOCK" if tag != "B-RECURSIVE" else tag + "-EQUALLY",
                    "inventory": "same", "normalisation": "n/sqrt(N)",
                    "reader": "ridge, equal block/layer kernel",
                    "params_or_df": f"df {r['selected_dof']}",
                    "fit_rmse": r["fit_rmse"], "cv_rmse": r["cv_rmse"],
                    "check_rmse": r["check_rmse"], "valid_rmse": r["valid_rmse"],
                    "selected_dof": r["selected_dof"], "actual_dof": r["actual_dof"],
                    "n_columns": r.get("n_columns", ""), "notes": "sensitivity only"})
    return out


def pred(tag: str) -> np.ndarray | None:
    try:
        if tag in HIST:
            return U.historical_pred(tag)
        if tag in RIDGE_TAG:
            return U.pred_of(RIDGE_TAG[tag])
        return U.pred_of(tag)
    except Exception:
        return None


def contrasts() -> dict:
    pairs = [
        ("A-INV-MEAN", "MOTIF-EARLY"),
        ("A-INV-NORM", "P-COUNT"),
        ("A-INV-MEAN", "A-INV-NORM"),
        ("A-INV-NORM", "A-ALL-NORM"),
        ("B-FROZEN", "B-ALL"),
        ("B-RECURSIVE", "B-ALL"),
        ("B-RECURSIVE", "B-FROZEN"),
        ("B-RECURSIVE", "B-ORIGINAL"),
        ("B-FROZEN", "D-JOINT"),
        ("B-ALL", "D-JOINT"),
        ("MOTIF-EARLY", "C-FREE-TABLE"),
        ("A-INV-MEAN", "C-FREE-TABLE"),
        ("EARLY-VECTOR", "LOCAL-VECTOR"),
        ("A-INV-MEAN", "EARLY-VECTOR"),
        ("A-INV-MEAN", "LOCAL-VECTOR"),
    ]
    out = {}
    for base, cand in pairs:
        pb, pc = pred(base), pred(cand)
        if pb is None or pc is None:
            out[f"{cand}_vs_{base}"] = {"status": "missing arm"}
            continue
        for split in ("check", "valid"):
            out[f"{cand}_vs_{base}_{split}"] = U.paired(pb, pc, split)
    # sensitivity: equal-weight kernels
    try:
        base = U.pred_of("ridge-B-RECURSIVE-equallayers")
        cand = U.pred_of("ridge-B-ALL-equalblocks")
        for split in ("check", "valid"):
            out[f"B-ALL-EQUALBLOCK_vs_B-RECURSIVE-EQUALLY_{split}"] = U.paired(base, cand, split)
    except Exception:
        pass
    return out


def decisions(rows: list[dict], con: dict) -> dict:
    m = {r["arm"]: r for r in rows}

    def g(tag, base):
        return float(m[base]["check_rmse"]) - float(m[tag]["check_rmse"])

    def cv(tag, base):
        return float(m[base]["cv_rmse"]) - float(m[tag]["cv_rmse"])

    # every "gap" below is candidate-minus-reference: positive = candidate WORSE
    content_gain = g("A-INV-MEAN", "MOTIF-EARLY")          # improvement, positive = better
    inv_vs_pcount = g("A-INV-NORM", "P-COUNT")             # improvement, positive = better
    inv_vs_mean = g("A-INV-NORM", "A-INV-MEAN")            # improvement, positive = better
    trunc = g("B-ALL", "B-FROZEN")
    trunc_cv = cv("B-ALL", "B-FROZEN")
    trunc_valid = float(m["B-FROZEN"]["valid_rmse"]) - float(m["B-ALL"]["valid_rmse"])
    rec_gap = g("B-RECURSIVE", "B-ALL")
    rec_gap_eq = abs(float(m.get("B-RECURSIVE-EQUALLY", {}).get("check_rmse", np.nan))
                     - float(m.get("B-ALL-EQUALBLOCK", {}).get("check_rmse", np.nan)))
    free_gain = g("C-FREE-TABLE", "MOTIF-EARLY")
    free_vs_mean = float(m["C-FREE-TABLE"]["check_rmse"]) - float(m["A-INV-MEAN"]["check_rmse"])
    joint_gain = g("D-JOINT", "B-FROZEN")
    joint_cv = cv("D-JOINT", "B-FROZEN")
    joint_vs_all = float(m["D-JOINT"]["check_rmse"]) - float(m["B-ALL"]["check_rmse"])
    joint_vs_all_cv = float(m["D-JOINT"]["cv_rmse"]) - float(m["B-ALL"]["cv_rmse"])
    all_mlp_vs_frozen = float(m["A-ALL-NORM"]["check_rmse"]) - float(m["A-INV-NORM"]["check_rmse"])
    early_vs_local = (float(m.get("LOCAL-VECTOR", {}).get("check_rmse", np.nan))
                      - float(m.get("EARLY-VECTOR", {}).get("check_rmse", np.nan)))
    early_vs_mean = (float(m.get("EARLY-VECTOR", {}).get("check_rmse", np.nan))
                     - float(m["A-INV-MEAN"]["check_rmse"]))

    d = {
        "phaseA": {
            "content_gain_check": content_gain,
            "threshold": 0.05,
            "content_bottleneck_signal": bool(content_gain >= 0.05),
            "a_inv_norm_minus_pcount_check": inv_vs_pcount,
            "inventory_not_missing_signal": bool(inv_vs_pcount >= -0.03),
            "a_inv_norm_minus_mean_check": inv_vs_mean,
            "note": "A-INV-MEAN vs A-INV-NORM differ in normalisation AND size "
                    "features; A-INV-NORM-NOSIZE was not run (gate not triggered)",
        },
        "phaseB": {
            "gain_truncation_check": trunc,
            "gain_truncation_cv": trunc_cv,
            "gain_truncation_valid": trunc_valid,
            "truncation_signal": bool(trunc >= 0.03 and trunc_cv > 0 and trunc_valid > 0),
            "gain_recursive_check": rec_gap,
            "gap_recursive_threshold": 0.04,
            "structural_unit_limited_signal": bool(rec_gap >= 0.04),
            "gap_recursive_equal_layer_check": rec_gap_eq,
            "kernel_weighting_explains_gap": bool(np.isfinite(rec_gap_eq) and rec_gap_eq < 0.02),
            "all_ridge_vs_frozen_fit": float(m["B-FROZEN"]["fit_rmse"]) - float(m["B-ALL"]["fit_rmse"]),
            "a_all_norm_minus_a_inv_norm_check": all_mlp_vs_frozen,
            "a_all_norm_note": "A-ALL-NORM has 7x the input width/parameters; the MLP "
                               "does not transfer the ALL ridge gain",
        },
        "phaseC": {
            "free_table_minus_motif_early_check": free_gain,
            "free_table_minus_a_inv_mean_check": free_vs_mean,
            "free_table_improves_c2": bool(free_gain > 0.03),
            "free_table_minus_a_inv_mean_check_positive_means_worse": free_vs_mean,
            "free_table_close_to_exact_counts_within_0.03": bool(free_vs_mean <= 0.03),
            "shared_content_constraint_is_one_bottleneck": bool(free_gain > 0.03),
            "low_dim_projection_or_reader_still_competitive": bool(free_vs_mean > 0.03),
        },
        "phaseD": {
            "d_joint_minus_frozen_check": joint_gain,
            "d_joint_minus_frozen_cv": joint_cv,
            "d_joint_minus_all_check": joint_vs_all,
            "d_joint_minus_all_cv": joint_vs_all_cv,
            "local_composition_signal_vs_frozen": bool(joint_gain >= 0.01 and joint_cv > 0),
            "local_composition_increment_beyond_all": bool(joint_vs_all <= -0.01
                                                          and joint_vs_all_cv < 0),
            "local_composition_signal": bool(joint_vs_all <= -0.01 and joint_vs_all_cv < 0),
            "d_signature_alone_minus_frozen_check": g("D-SIGNATURE", "B-FROZEN"),
            "early_vector_check": m.get("EARLY-VECTOR", {}).get("check_rmse"),
            "local_vector_check": m.get("LOCAL-VECTOR", {}).get("check_rmse"),
            "local_minus_early_check": early_vs_local,
            "early_vector_minus_a_inv_mean_check": early_vs_mean,
            "early_vector_minus_a_inv_mean_check_positive_means_worse": early_vs_mean,
            "content_path_still_limits_local_composition": bool(
                np.isfinite(early_vs_mean) and early_vs_mean > 0.05),
        },
    }
    labels = []
    if content_gain >= 0.05:
        labels.append("I_CONTENT_PARAMETERISATION_LIMITED")
    if trunc >= 0.03 and trunc_cv > 0 and trunc_valid > 0:
        labels.append("II_VOCABULARY_TRUNCATION_LIMITED")
    if rec_gap >= 0.04 and not d["phaseB"]["kernel_weighting_explains_gap"]:
        labels.append("III_STRUCTURAL_UNIT_LIMITED_SIGNAL")
    if d["phaseD"]["local_composition_signal"]:
        labels.append("IV_LOCAL_COMPOSITION_SIGNAL")
    if not labels:
        labels.append("V_NO_ACTIONABLE_INCREMENT")
    if d["phaseC"]["low_dim_projection_or_reader_still_competitive"]:
        labels.append("VI_UNRESOLVED_LOW_DIM_OR_READER")
    d["labels"] = labels
    return d


def main() -> None:
    t0 = time.perf_counter()
    rows = metrics_rows()
    U.write_csv(U.ANALYSIS / "main_metrics.csv", rows)
    con = contrasts()
    U.write_json(U.ANALYSIS / "paired_contrasts.json", con)
    dec = decisions(rows, con)
    U.write_json(U.ANALYSIS / "branch_decisions.json", dec)

    # --- run manifest -----------------------------------------------------
    runs = []
    for tag in [t for t, *_ in REGISTRY if t in NEURAL]:
        try:
            r = report(tag)
            runs.append({"tag": tag, "rr_experiment": RR_EXPERIMENT[tag],
                         "rr_run_id": None, "commit": r["git"]["commit"],
                         "host": "res", "node_gpu": r["environment"].get("gpu"),
                         "device": r["device"], "gpu_hours": r["gpu_hours"],
                         "best_epoch": r["best_epoch"],
                         "active_parameters": r["active_parameters"],
                         "checkpoint": r["checkpoint"],
                         "checkpoint_sha256": r.get("checkpoint_sha256"),
                         "predictions_sha256": U.sha256_file(U.RUNS / tag / "predictions.npz")})
        except Exception as exc:
            runs.append({"tag": tag, "status": f"missing: {exc}"})
    try:
        payload = json.loads(subprocess.check_output(["rr", "jobs", "--json"], text=True))
        jobs = payload.get("jobs", payload) if isinstance(payload, dict) else payload
    except Exception:
        jobs = []
    by_exp = {}
    for j in jobs:
        exp = j.get("experiment", "")
        if exp.startswith("sucb-"):
            by_exp.setdefault(exp, []).append(j)
    for rec in runs:
        cand = by_exp.get(rec.get("rr_experiment", ""), [])
        if cand:
            rec["rr_run_id"] = cand[0].get("run_id")
            rec["state"] = cand[0].get("state")
            rec["pool"] = cand[0].get("pool")
            rec["driver"] = cand[0].get("driver_version")
    ver = U.read_json(U.ANALYSIS / "verification.json")
    ridge = U.read_json(U.ANALYSIS / "ridge.json")
    total_gpu = sum(float(r.get("gpu_hours") or 0) for r in runs)
    manifest = {
        "round_id": U.ROUND_ID, "seed": U.SEED, "base_commit": "bb181ab6",
        "git": U.git_state(), "environment": U.environment(),
        "execution": {"host": "res", "backend": "process", "pools": ["res-gpu0", "res-gpu1"],
                      "driver": "550.163.01", "gpu": "NVIDIA A100-SXM4-40GB",
                      "torch": "2.5.1+cu124"},
        "gpu_hours": {"per_run": {r["tag"]: r.get("gpu_hours") for r in runs},
                      "total_measured": total_gpu, "cap": 3.0,
                      "note": "A-INV/A-ALL/C-FREE/vector arms measured from report.json; "
                              "ridge/verification are CPU-local and cost 0 GPU-h"},
        "runs": runs,
        "failed_launches": [{
            "experiment": "sucb-all-norm",
            "run_id": "sucb-all-norm-20261130-163437-0ba7ec24",
            "reason": "NameError in the cached ALL-SEEN loader before any training step; "
                      "fixed in commit 9f3ecf58 and the formal run is "
                      "sucb-all-norm-20261130-163654-f7e323ea",
            "gpu_cost": "negligible (failed during design construction)"}],
        "assets": {
            "inventory": {"path": "tracks/structural-sufficiency/local_structural_compositional_function_learning_v0/data/inventory.npz",
                          "sha256": ver["checks"]["frozen_inventory"]["inventory_sha256"]},
            "all_seen_counts": U.read_json(U.DATA / "all_seen_cache.json"),
            "labels": ver["checks"]["labels_asset"],
            "srsr_instances": ver["checks"]["srsr_instances"],
            "recursive_keys": ver["checks"]["recursive_keys"],
            "ridge_predictions": {r["representation"]: {
                "path": r["pred_path"],
                "sha256": U.sha256_file(U.REPO / r["pred_path"])} for r in ridge["rows"]},
        },
        "verification": {"all_assertions_passed": ver.get("all_assertions_passed"),
                         "test_read": False},
        "seconds": time.perf_counter() - t0,
    }
    U.write_json(U.ROUND / "run_manifest.json", manifest)
    print(f"[analysis] rows={len(rows)} contrasts={len(con)} labels={dec['labels']} "
          f"gpu_h={total_gpu:.4f}", flush=True)


if __name__ == "__main__":
    main()
