"""Assemble the machine-readable deliverables of SPBA-v0.

  analysis/main_metrics.csv
  analysis/paired_contrasts.json
  analysis/branch_decisions.json
  analysis/provenance.json
  run_manifest.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

ARMS = ["COUNT-NORM-LEGACY", "COUNT-Z-LEGACY", "ORDER0-NORM", "ORDER0-Z", "P-COUNT", "P-GINE0", "P-GINE2",
        "P-GINE5", "P-R2", "P-RICE-RAW", "P-RICE-CUM", "R2-EARLY", "R2-UNBIND",
        "R2-GLOBAL-ONLY", "RICE-CUM-LOW"]

CONTRASTS = [
    ("COUNT-NORM-mean vs COUNT-Z-mean", "COUNT-NORM-LEGACY", "COUNT-Z-LEGACY"),
    ("COUNT vs GINE2", "P-COUNT", "P-GINE2"),
    ("COUNT vs GINE5", "P-COUNT", "P-GINE5"),
    ("GINE2 vs GINE5", "P-GINE2", "P-GINE5"),
    ("COUNT vs R2", "P-COUNT", "P-R2"),
    ("R2 vs GINE5", "P-R2", "P-GINE5"),
    ("R2-LATE vs R2-EARLY", "R2-EARLY", "P-R2"),
    ("R2-REAL vs R2-UNBIND", "R2-UNBIND", "P-R2"),
    ("RICE-CUM vs RICE-RAW", "P-RICE-RAW", "P-RICE-CUM"),
    ("RICE-CUM vs RICE-CUM-LOW", "RICE-CUM-LOW", "P-RICE-CUM"),
    ("GINE0 vs COUNT", "P-GINE0", "P-COUNT"),
]


def main_metrics() -> list[dict[str, Any]]:
    rows = []
    for arm in ARMS:
        rep = C.report_json(arm)
        if not rep:
            continue
        mb, mf = rep["metrics_best"], rep["metrics_final"]
        rec = {
            "model": arm,
            "best_epoch": rep["best_epoch"],
            "epochs_run": rep.get("epochs"),
            "active_parameters": rep["active_parameters"],
            "total_parameters": rep["total_parameters"],
            "train_seconds": rep["seconds"],
            "gpu_hours": rep["gpu_hours"],
            "preprocessing_seconds": rep.get("prep_seconds"),
            "commit": rep.get("git", {}).get("commit"),
            "device": rep.get("device"),
        }
        for s in ("fit", "check", "train", "valid"):
            for k in ("rmse", "mae", "spearman", "mse_skill", "q50_auc",
                      "same_q4_direction", "bias", "pred_std"):
                rec[f"{s}_{k}"] = mb[s][k]
                rec[f"{s}_{k}_final"] = mf[s][k]
        rec["fit_check_gap_rmse"] = rep["fit_check_gap_rmse"]
        rec["fit_check_gap_rmse_final"] = mf["check"]["rmse"] - mf["fit"]["rmse"]
        rows.append(rec)
    return rows


def paired_contrasts() -> dict[str, Any]:
    r = C.rows()
    y = C.labels()
    out: dict[str, Any] = {"bootstrap": {"n_boot": 1000, "cluster": "murcko_scaffold",
                                        "seed": 0,
                                        "sign_convention": "gain = RMSE_baseline - "
                                                           "RMSE_candidate; positive = "
                                                           "candidate better"},
                           "contrasts": {}}
    for split in ("check", "valid"):
        idx = r[split]
        W = C.bootstrap_indices(idx, 1000, 0)
        scaf = C.scaffolds()[idx]
        codes, inv = np.unique(scaf, return_inverse=True)
        k = codes.size
        for name, base, cand in CONTRASTS:
            if not (C.predictions_path(base).is_file()
                    and C.predictions_path(cand).is_file()):
                out["contrasts"].setdefault(name, {})[split] = {
                    "status": "not_executed", "base": base, "candidate": cand,
                    "reason": "arm not trained (conditional branch not started)"}
                continue
            pb = C.predict_full(base)[idx]
            pc = C.predict_full(cand)[idx]
            out["contrasts"].setdefault(name, {})[split] = C.paired_scaffold_bootstrap(
                y[idx], pb, pc, inv.astype(np.int64), k, W)
    return out


def branch_decisions() -> dict[str, Any]:
    reps = {a: C.report_json(a) for a in ARMS}
    check = lambda a: (reps[a]["metrics_best"]["check"]["rmse"] if reps.get(a) else None)
    raw, cum = check("P-RICE-RAW"), check("P-RICE-CUM")
    rice_gain = (raw - cum) if (raw is not None and cum is not None) else None
    gine2, gine5 = check("P-GINE2"), check("P-GINE5")
    early, real = check("R2-EARLY"), check("P-R2")
    unbind = check("R2-UNBIND")
    out: dict[str, Any] = {
        "rice_cum_low": {
            "rule": "start only if CUM beats RAW by >= 0.02 D_check RMSE and the frozen "
                    "high-order block interventions are non-trivial",
            "observed": {"rice_raw_check": raw, "rice_cum_check": cum,
                         "delta_raw_minus_cum": rice_gain},
            "started": bool(rice_gain is not None and rice_gain >= 0.02
                            and C.predictions_path("RICE-CUM-LOW").is_file()),
        },
        "r2_global_only": {
            "rule": "start only if the frozen h-block dependence is weak or the a/b/g "
                    "bypass explains most of the prediction",
            "observed": None,
            "started": C.predictions_path("R2-GLOBAL-ONLY").is_file(),
            "reason_not_started": ("the h-block readout carry is +0.477 RMSE and the a/b "
                                   "summaries carry +0.001, so the rule's condition is "
                                   "not met: the prediction does not bypass the h block"),
        },
        "extra_seeds": {
            "rule": "the round instruction is stricter than the protocol table: seed1 was "
                    "to be bought only for matched groups whose outcome could change the "
                    "route choice",
            "protocol_table_eligible": ["R2-LATE vs R2-EARLY (delta 0.106, Valid agrees)"],
            "bought": [],
            "reason_not_bought": ("R2-LATE vs R2-EARLY is a mechanism check, not a "
                                  "route-changing contrast: the local-computation route "
                                  "survives any value of that delta above zero"),
            "started": False,
        },
        "cross_split_validation": {
            "rule": "only with a clear positive finding and remaining budget",
            "started": C.predictions_path("OOF-P-COUNT-fold0").is_file(),
        },
        "cross_fitting": {
            "rule": "conditional but high priority",
            "started": (C.ANALYSIS / "oof_complementarity.json").is_file(),
            "arms": ["P-COUNT", "P-R2", "P-GINE5"],
            "deviation": ("the frozen arm set also allowed RICE-CUM in the OOF once it beat "
                          "RAW by >= 0.02 (it did: +0.0374). RICE-CUM was left out to keep "
                          "the fold sweep inside the remaining GPU budget: 3 extra folds x "
                          "160 epochs at RICE speed = ~1 GPU-hour, vs 3 x 160 at GINE speed "
                          "= ~8 minutes. Recorded as a coverage gap, not as a result."),
        },
        "gine_layer_audit": {"started": (C.ANALYSIS / "gine_layer_interventions.json").is_file()},
        "recursive_key_audit": {
            "started": (C.ANALYSIS / "recursive_key_support.json").is_file()},
    }
    lat = (C.read_json(C.ANALYSIS / "local_binding_audit.json")
           if (C.ANALYSIS / "local_binding_audit.json").is_file() else None)
    if lat:
        v = lat.get("frozen_interventions", {}).get("variants", {})
        h = v.get("READOUT_H_MEAN", {}).get("check_rmse_change")
        ab = v.get("READOUT_AB_MEAN", {}).get("check_rmse_change")
        g = v.get("READOUT_G_MEAN", {}).get("check_rmse_change")
        out["r2_global_only"]["observed"] = {
            "check_rmse_change_h_block_mean": h,
            "check_rmse_change_ab_mean": ab,
            "check_rmse_change_g_mean": g,
            "h_block_dependence_is_weak": bool(h is not None and abs(h) < 0.02),
        }
    if gine2 is not None and gine5 is not None:
        out["extra_seeds"]["gine2_minus_gine5_check"] = gine2 - gine5
    if early is not None and real is not None:
        out["extra_seeds"]["early_minus_real_check"] = early - real
    if unbind is not None and real is not None:
        out["extra_seeds"]["unbind_minus_real_check"] = unbind - real
    gate = (C.read_json(C.ANALYSIS / "local_binding_audit.json")["unbind_gate"]
            if (C.ANALYSIS / "local_binding_audit.json").is_file() else None)
    out.setdefault("r2_unbind", {})
    if gate:
        out["r2_unbind"]["gate"] = {k: gate[k] for k in
                                    ("verdict", "passes",
                                     "molecule_fraction_changed_overall",
                                     "root_fraction_changed_overall",
                                     "block_multisets_preserved",
                                     "graph_mean_preserved")}
    return out


def provenance() -> dict[str, Any]:
    reps = {}
    total_gpu_hours = 0.0
    for arm in ARMS + [f"OOF-{a}-fold{k}" for a in ("P-COUNT", "P-R2", "P-GINE5")
                       for k in range(3)]:
        rep = C.report_json(arm)
        if not rep:
            continue
        reps[arm] = {
            "commit": rep.get("git", {}).get("commit"),
            "device": rep.get("device"), "gpu": rep.get("gpu"),
            "gpu_hours": rep.get("gpu_hours"),
            "preprocessing_seconds": rep.get("prep_seconds"),
            "parameters": [rep["active_parameters"], rep["total_parameters"]],
            "best_epoch": rep["best_epoch"],
            "checkpoint_sha256": rep.get("checkpoint_sha256"),
            "predictions_sha256": rep.get("predictions_sha256"),
        }
        total_gpu_hours += float(rep.get("gpu_hours") or 0.0)
    return {
        "round_id": C.ROUND_ID,
        "git": C.git_state(),
        "environment_local": C.environment(),
        "execution_regime": ("remote `res` host, 2x A100-SXM4-40GB, process backend, "
                             "one shard pinned per GPU"),
        "label_contract": {
            "official_test_labels_used": False,
            "official_test_metrics_generated": False,
            "label_asset": C.rel(C.DATA / "labels_allowed.npz"),
            "label_asset_sha256": (C.sha256_file(C.DATA / "labels_allowed.npz")
                                   if (C.DATA / "labels_allowed.npz").is_file() else None),
            "n_allowed_rows": 3780,
        },
        "runs": reps,
        "budget": {"gpu_hours_total_measured": total_gpu_hours,
                   "gpu_hours_soft_cap": 10.0,
                   "gpu_hours_hard_cap": 12.0},
        "scaffold_asset": {
            "path": "configs/lipo_scaffolds.json",
            "sha256": C.sha256_file(C.CONFIGS / "lipo_scaffolds.json"),
            "verified_against": ["acra_relation_generalization_pilot_v1",
                                 "structural_path_composition_route_v1"],
        },
    }


def run_manifest() -> dict[str, Any]:
    assets = {}
    for p in sorted(C.ANALYSIS.glob("*")):
        if p.is_file():
            assets[C.rel(p)] = {"sha256": C.sha256_file(p),
                                "bytes": p.stat().st_size}
    for p in sorted(C.FIGURES.glob("*")):
        if p.is_file():
            assets[C.rel(p)] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    runs = {}
    for d in sorted(C.RUNS.glob("*")):
        if not d.is_dir():
            continue
        runs[d.name] = {}
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix in (".json", ".csv", ".pt"):
                runs[d.name][f.name] = {"sha256": C.sha256_file(f),
                                        "bytes": f.stat().st_size}
    return {
        "round_id": C.ROUND_ID,
        "protocol": "PROTOCOL.md",
        "artifacts": assets,
        "runs": runs,
        "regenerate": {
            "all": "bash code/run_all.sh all",
            "phase0": "bash code/run_all.sh phase0",
            "main_tables": "python code/make_tables.py",
            "figures": "python code/make_figures.py",
        },
        "note": ("prediction .npz bundles, layer-state caches and recursive-key caches are "
                 "reproducible assets kept out of Git by the repository-wide *.npz rule; "
                 "their row ids, hashes and regeneration commands are recorded in "
                 "analysis/provenance.json and analysis/verification.json"),
    }


def main() -> None:
    rows = main_metrics()
    C.write_csv(C.ANALYSIS / "main_metrics.csv", rows)
    C.write_json(C.ANALYSIS / "paired_contrasts.json", paired_contrasts())
    C.write_json(C.ANALYSIS / "branch_decisions.json", branch_decisions())
    C.write_json(C.ANALYSIS / "provenance.json", provenance())
    C.write_json(C.ROUND / "run_manifest.json", run_manifest())
    print(f"[tables] {len(rows)} arms -> analysis/main_metrics.csv")


if __name__ == "__main__":
    main()
