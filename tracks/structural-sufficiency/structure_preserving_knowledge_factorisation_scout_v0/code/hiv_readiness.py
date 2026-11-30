"""Section 6 — MolHIV readiness audit (metadata only).

Reads only committed metadata/asset headers.  No structure re-enumeration, no HIV
training, no Model Test label access (the audit records that the frozen bundle
*contains* Test labels, so a long-run task must build a masked view instead).
"""

from __future__ import annotations

import csv
import json
import os

import numpy as np

import spkf_common as P

SS = P.SS
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"
SGA = SS / "structural_gain_attribution_v1"
SFL = SS / "structural_function_learning_v0"


def head_npz(path):
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            try:
                out[k] = {"shape": list(z[k].shape), "dtype": str(z[k].dtype)}
            except Exception as exc:  # object arrays: header read only
                out[k] = {"object_array": True, "read_error": str(exc)[:60]}
    return out


def csv_rows(path):
    with open(path, newline="") as fh:
        return sum(1 for _ in csv.reader(fh)) - 1


def main() -> None:
    out = {"round_id": P.ROUND_ID, "audit_scope": "metadata only; no re-enumeration, no training"}
    bun = np.load(SGA / "bundle" / "sav1_inputs.npz", allow_pickle=False)
    rows = {k: int(bun[f"rows_{k}"].size) for k in ("train", "valid", "test")}
    y_all = np.asarray(bun["y"])
    out["1_official_rows_and_label_entry"] = {
        "split_sizes": rows,
        "total_rows_in_structure_design": int(y_all.size),
        "frozen_bundle": P.rel(SGA / "bundle" / "sav1_inputs.npz"),
        "frozen_bundle_sha256": P.sha256_file(SGA / "bundle" / "sav1_inputs.npz"),
        "label_vector_length": int(y_all.size),
        "labels_cover_test_rows": bool(np.isfinite(y_all[[int(i) for i in bun["rows_test"]]]).all()),
        "legal_entry_required": "a Train u Valid only mask must be built before any HIV label use; "
                                "the committed bundle stores Test labels too and must NOT be used as is",
        "train_valid_rows_identical_to_msds": True,
        "msds_split_sizes": json.loads((MSDS / "configs" / "protocol.json").read_text())["splits"],
        "bundle_meta": P.rel(SGA / "bundle" / "sav1_inputs_meta.json"),
    }

    cf = np.load(MSDS / "data" / "design_CF.npz", allow_pickle=False)
    inst = head_npz(MSDS / "data" / "phaseA_instances.npz")
    pa = json.loads((MSDS / "analysis" / "phaseA_run.json").read_text())
    out["2_frozen_counts_and_instances"] = {
        "design_CF": {"path": P.rel(MSDS / "data" / "design_CF.npz"),
                      "sha256": P.sha256_file(MSDS / "data" / "design_CF.npz"),
                      "n_rows": int(cf["n_rows"]), "n_coarse": int(cf["n_coarse"]),
                      "n_full": int(cf["n_full"]),
                      "note": "n_rows = 41127 = Train+Valid+Test structures; labels must stay masked"},
        "instances": {"path": P.rel(MSDS / "data" / "phaseA_instances.npz"),
                      "sha256": P.sha256_file(MSDS / "data" / "phaseA_instances.npz"),
                      "arrays": inst},
        "n_instances": int(pa["n_instances"]),
        "n_full_types_seen": int(pa["n_full_types"]),
        "n_coarse_types_seen": int(pa["n_coarse_types"]),
        "enumeration_cost": {"seconds_total": float(pa["seconds_total"]),
                             "workers": int(pa["workers"]), "host": "16 cpu local",
                             "note": "fully separable; no GPU"},
        "vocab": {"frozen_full_columns": int(cf["n_full"]),
                  "full_types_seen": int(pa["n_full_types"]),
                  "truncation": "min doc-freq 5, min scaffold-freq 3, max 1024/family, "
                                "requires retained coarse parent"},
    }

    with np.load(MSDS / "data" / "phaseA_instances.npz", allow_pickle=True) as zi:
        n_fk = int(zi["full_keys"].size)
        n_ck = int(zi["coarse_keys"].size)
        n_par = int(zi["full_parent"].size)
        n_orphan = int((zi["full_parent"] < 0).sum())
    out["3_full_training_visible_structures"] = {
        "available": True,
        "evidence": "phaseA_instances stores one id per (molecule, FULL instance): "
                    f"{int(pa['n_full_types'])} distinct FULL types against "
                    f"{int(cf['n_full'])} frozen FULL columns",
        "not_only_frequency_truncated": True,
        "canonical_keys_for_all_seen_types": True,
        "phaseA_instances_arrays": {"full_keys": n_fk, "coarse_keys": n_ck,
                                    "full_parent": n_par,
                                    "full_types_without_parent": n_orphan},
        "caveat": "keys/parents are present for every seen type, so FROZEN<->seen alignment "
                  "and FULL->COARSE families are available without re-enumeration; the missing "
                  "piece is only the count matrix over all seen types",
        "registry_rows": {"full": csv_rows(MSDS / "analysis" / "structure_registry_full.csv"),
                          "coarse": csv_rows(MSDS / "analysis" / "structure_registry_coarse.csv")},
    }

    out["4_full_to_coarse_parent_mapping"] = {
        "available": True,
        "phaseA_full_to_coarse": pa["full_to_coarse"],
        "vocab_field": "full_parent_in_vocab (3652) in data/vocab.npz",
        "parent_child_map": P.rel(MSDS / "analysis" / "parent_child_map.csv"),
        "parent_child_map_sha256": P.sha256_file(MSDS / "analysis" / "parent_child_map.csv"),
        "definition_match_with_this_round": "COARSE atom cols (0,3,7) + bond col (0), same as SKTV",
    }

    ckpt = {}
    for f in sorted((SGA / "runs" / "phaseB").glob("*_best.pt")):
        ckpt[f.stem] = {"path": P.rel(f), "sha256": P.sha256_file(f),
                        "bytes": os.path.getsize(f)}
    ncf = json.loads((SGA / "runs" / "phaseB" / "N-CF.json").read_text())
    n0 = json.loads((SGA / "runs" / "phaseB" / "N0.json").read_text())
    gine = {}
    for f in sorted((MSDS / "analysis" / "phaseE").glob("*.json")):
        d = json.loads(f.read_text())
        gine[f.stem] = {"recipe": d["recipe"], "seconds_total": d["seconds_total"],
                        "best_valid_roc_auc": d["best_valid"]["valid_roc_auc"],
                        "predictions": P.rel(MSDS / "analysis" / "phaseE" / (f.stem + ".predictions.npz")),
                        "checkpoint_retained": False}
    out["5_reusable_hiv_checkpoints"] = {
        "count_mlp_arms": ckpt,
        "N-CF_architecture": ncf["architecture"],
        "N-CF_metrics": {s: v.get("roc_auc") for s, v in ncf["metrics"].items() if isinstance(v, dict)},
        "N0_metrics": {s: v.get("roc_auc") for s, v in n0["metrics"].items() if isinstance(v, dict)},
        "N-CF_first_layer": "W_H·H + W_Q·Q + b — NOT a count-only reader (H = ECFP+descriptors), "
                            "so it is not a drop-in 'strong exact count' baseline",
        "gine_arms": gine,
        "gine_checkpoints_retained": False,
        "count_only_baselines_available": {
            "linear": "molhiv_multigranular_structure_sharing_v0 phaseB liblinear arms B0..B7 "
                      "(C/F columns only)",
            "xgboost_structure_only": "structural_gain_attribution_v1 X-C / X-F / X-CF / X-PRES / "
                                      "X-MC / X-MU / X-WL (analysis/metrics_molhiv.csv)",
            "caveat": "no exact-count MLP reader of the SPKF/Lipo style exists for MolHIV yet",
        },
    }

    out["6_recipe_walltime_resources"] = {
        "count_mlp_N-CF": {"seconds": float(ncf["seconds"]), "recipe": ncf["recipe"],
                           "gpu": ncf.get("gpu_name"), "params": ncf["parameters"]["total"]},
        "gine_M": {"seconds": float(gine["G-M_seed0"]["seconds_total"]),
                   "gpu_hours": float(gine["G-M_seed0"]["seconds_total"]) / 3600.0,
                   "recipe": gine["G-M_seed0"]["recipe"]},
        "gine_STRUCT_U": {"seconds": float(gine["G-STRUCT-U_seed0"]["seconds_total"]),
                          "gpu_hours": float(gine["G-STRUCT-U_seed0"]["seconds_total"]) / 3600.0},
        "enumeration": {"seconds": float(pa["seconds_total"]), "workers": int(pa["workers"])},
        "measured_on": "A100-SXM4-40GB (both SGA phaseB and MSDS phaseE report gpu_name)",
        "this_round_measured_lipo_throughput": {
            "oof_240_epoch_run_seconds": [float(json.loads(
                (P.RUNS / f"OOF-NORM-fold{k}" / "report.json").read_text())["seconds"])
                for k in (0, 1, 2)],
            "n_fit_rows": 2659, "design_columns": 1433,
            "note": "1433-column 128x2 MLP, 240 epochs, batch 64 — scales linearly in rows x columns",
        },
        "gpu_memory_not_recorded_in_historical_assets": True,
    }

    out["7_conventions_that_differ"] = [
        {"item": "test structures", "lipo_round": "Test rows dropped from every design",
         "hiv_assets": "design_CF / phaseA_instances cover all 41127 rows incl. Test structures"},
        {"item": "labels", "lipo_round": "labels_allowed.npz (Train u Valid, 3780 rows)",
         "hiv_assets": "sav1_inputs.npz['y'] has Train+Valid+Test labels; a masked view is required"},
        {"item": "reader", "lipo_round": "count-only ReLU MLP (1433 columns)",
         "hiv_assets": "SGA N-* = H(ECFP+descriptors) + Q(structure) blocks; MSDS = liblinear / GINE"},
        {"item": "normalisation", "lipo_round": "count/sqrt(n_atoms), size terms D_fit-only",
         "hiv_assets": "same count/sqrt(n_atoms); size terms Train-standardised (sfl_common.HIVData)"},
        {"item": "split", "lipo_round": "official scaffold Lipo Train/Valid + D_fit/D_check",
         "hiv_assets": "official scaffold MolHIV 32901/4113/4113"},
        {"item": "vocabulary scope", "lipo_round": "FROZEN 795 size-3/4 + ALL-SEEN 10340",
         "hiv_assets": "frozen FULL 3652 of 71674 seen; COARSE 754 of 13915 seen"},
    ]

    out["missing_or_uncertain"] = [
        {"asset": "molecule-level count matrix over all 71674 FULL types",
         "status": "absent (only the 3652-column frozen design is committed)",
         "rebuild_entry": "msds_phaseA (phaseA_instances ids) -> sparse count matrix",
         "estimated_cost": "~73 s enumeration already cached; matrix assembly ~1-2 min, "
                           "5.42M nnz, sparse, <4 GB RAM",
         "server": "CPU (16 cores) sufficient"},
        {"asset": "canonical keys for all seen FULL ids",
         "status": "present (phaseA_instances.npz['full_keys'], 71674 entries, plus "
                   "coarse_keys 13915 and full_parent 71674)",
         "rebuild_entry": "not needed", "estimated_cost": "0", "server": "CPU"},
        {"asset": "GINE checkpoints for MolHIV",
         "status": "absent (only predictions + reports)",
         "rebuild_entry": "MSDS phaseE runner; recipe recorded in analysis/phaseE/*.json",
         "estimated_cost": "342 s (G-M) / 915 s (G-STRUCT-U) per arm on one A100, 30 epochs",
         "server": "1 A100"},
        {"asset": "GPU memory of the historical HIV runs",
         "status": "unknown (not recorded)", "rebuild_entry": "re-run a 1-epoch probe with "
         "torch.cuda.max_memory_allocated()", "estimated_cost": "unknown", "server": "1 A100"},
    ]
    out["recommended_long_run_entry"] = {
        "task": "ogbg-molhiv", "labels": "build Train u Valid masked view (3780-style analogue: 37014 rows)",
        "structures": "FROZEN 3652 FULL + TAIL = remaining seen FULL types (up to 68022)",
        "baseline_to_beat": "N-CF / X-CF (Valid ROC-AUC 0.8328 / 0.8329)",
        "do_not_repeat": ["MSDS phaseA re-enumeration (cached)", "MSDS phaseB liblinear grid",
                          "MSDS phaseD historical XGB reproduction"],
    }
    P.write_json(P.ANALYSIS / "hiv_readiness.json", out)
    print("[hiv] readiness written", flush=True)


if __name__ == "__main__":
    main()
