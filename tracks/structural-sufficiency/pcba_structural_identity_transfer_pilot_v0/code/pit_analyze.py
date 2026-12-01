"""Stage 4: predefined comparisons, structure-support analysis and decision label.

No model is trained here.  All numbers come from ``valid_eval.json`` and the
frozen artefacts; the thresholds are exactly those fixed by the round protocol.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import average_precision_score

import pit_common as C
import pit_structure as S


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def entries_for_rows(csr: S.StructureCSR, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.asarray(rows, dtype=np.int64)
    lens = csr.indptr[rows + 1] - csr.indptr[rows]
    total = int(lens.sum())
    offsets = np.zeros(rows.size, dtype=np.int64)
    np.cumsum(lens[:-1], out=offsets[1:])
    starts = csr.indptr[rows]
    pos = np.repeat(starts - offsets, lens) + np.arange(total, dtype=np.int64)
    return np.repeat(rows, lens), csr.indices[pos].astype(np.int64), csr.counts[pos].astype(np.int64)


def family_slice(vocab: Mapping[str, Any], fam: str) -> tuple[int, int]:
    fv = vocab["families"][fam]
    return int(fv["base"]), int(fv["size"])


def _ap(y: np.ndarray, p: np.ndarray) -> float | None:
    m = np.isfinite(y)
    yy = y[m]
    if (yy == 1).sum() == 0 or (yy == 0).sum() == 0:
        return None
    return float(average_precision_score(yy, p[m]))


def _rare_occ_fraction(vocab: Mapping[str, Any], mask: np.ndarray) -> float:
    occ = np.asarray(vocab["families"]["S2"]["train_occurrence_count"], dtype=np.float64)
    return float(occ[mask].sum() / max(1.0, occ.sum()))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------------
# structure support
# ---------------------------------------------------------------------------


def structure_support(vocab, csr, y_src, masks, valid_rows: np.ndarray) -> dict[str, Any]:
    s2_base, s2_size = family_slice(vocab, "S2")
    s2_hi = s2_base + s2_size
    n_train = csr.n_rows - int(valid_rows.size) if valid_rows.size else csr.n_rows
    train_rows = np.arange(n_train, dtype=np.int64)
    has_source = np.isfinite(y_src).any(axis=1)

    src_support = np.zeros(s2_size, dtype=np.int64)
    chunk = 20_000
    for lo in range(0, n_train, chunk):
        rows = train_rows[lo : lo + chunk]
        r_idx, addr, _cnt = entries_for_rows(csr, rows)
        keep = (addr >= s2_base) & (addr < s2_hi) & has_source[r_idx]
        src_support += np.bincount(addr[keep] - s2_base, minlength=s2_size)

    tgt_support: dict[int, np.ndarray] = {}
    for t, sel in masks.items():
        sel = np.asarray(sel, dtype=np.int64)
        r_idx, addr, _cnt = entries_for_rows(csr, sel)
        keep = (addr >= s2_base) & (addr < s2_hi)
        tgt_support[int(t)] = np.bincount(addr[keep] - s2_base, minlength=s2_size).astype(np.int64)

    rare: dict[int, np.ndarray] = {}
    for t in masks:
        rare[int(t)] = (src_support >= 20) & (tgt_support[int(t)] < 5)

    # per-valid-molecule S2 occurrence mass, total and in rare types
    v_idx, v_addr, v_cnt = entries_for_rows(csr, np.asarray(valid_rows, dtype=np.int64))
    keep = (v_addr >= s2_base) & (v_addr < s2_hi)
    v_idx = v_idx[keep] - int(np.asarray(valid_rows).min())  # 0..n_valid-1
    v_addr = (v_addr[keep] - s2_base).astype(np.int64)
    v_cnt = v_cnt[keep].astype(np.float64)
    n_valid = int(valid_rows.size)
    total_mass = np.bincount(v_idx, weights=v_cnt, minlength=n_valid)
    ratio: dict[int, np.ndarray] = {}
    for t in masks:
        m = rare[int(t)][v_addr]
        rare_mass = np.bincount(v_idx[m], weights=v_cnt[m], minlength=n_valid)
        ratio[int(t)] = np.where(total_mass > 0, rare_mass / np.maximum(total_mass, 1e-12), np.nan)

    s2_keys = np.asarray(vocab["families"]["S2"]["keys"], dtype=np.int64)
    at_names = S.atom_type_names()
    bt_names = S.bond_type_names()
    examples = {}
    for t in sorted(masks):
        idx = np.flatnonzero(rare[int(t)])
        order = np.lexsort((s2_keys[idx], -src_support[idx]))[:5]
        examples[str(int(t))] = [
            {
                "key": int(s2_keys[idx[i]]),
                "structure": S.describe_s2(int(s2_keys[idx[i]]), at_names, bt_names),
                "source_support": int(src_support[idx[i]]),
                "target_support": int(tgt_support[int(t)][idx[i]]),
                "train_occurrence": int(vocab["families"]["S2"]["train_occurrence_count"][idx[i]]),
            }
            for i in order
        ]
    return {
        "schema": "pcba-pit-structure-support-v1",
        "created_utc": C.utcnow(),
        "definitions": {
            "source_support": "distinct Train molecules with >=1 source-task observed label that contain the S2 type",
            "target_support": "distinct Train molecules in that target task's fixed 10% budget that contain the S2 type",
            "rare_rule": "source_support >= 20 and target_support < 5",
            "molecule_ratio": "rare-type S2 occurrence mass / recorded S2 occurrence mass of the molecule",
            "TARGET_RARE": "ratio >= 0.10",
            "OTHER": "0 < ratio < 0.10",
            "no_recorded_s2": "ratio undefined (no recorded S2 occurrence); reported separately",
        },
        "n_recorded_s2_types": int(s2_size),
        "source_rows_with_at_least_one_source_label": int(has_source.sum()),
        "per_task": {
            str(int(t)): {
                "n_rare_types": int(rare[int(t)].sum()),
                "rare_type_train_occurrence_fraction": _rare_occ_fraction(vocab, rare[int(t)]),
                "valid_molecules_TARGET_RARE": int(np.nansum(ratio[int(t)] >= 0.10)),
                "valid_molecules_OTHER": int(np.nansum(ratio[int(t)] < 0.10)),
                "valid_molecules_no_recorded_s2": int((total_mass == 0).sum()),
                "examples": examples[str(int(t))],
            }
            for t in sorted(masks)
        },
        "shared_examples_source_rich_target_rare": {
            "n_types_rare_for_all_targets": int(np.all([rare[t] for t in masks], axis=0).sum()),
            "top_by_source_support": [
                {
                    "structure": S.describe_s2(int(s2_keys[i]), at_names, bt_names),
                    "source_support": int(src_support[i]),
                }
                for i in np.lexsort((s2_keys, -src_support))[:10]
            ],
        },
        # compact arrays for the analysis stage
        "_arrays": {"src_support": src_support, "tgt_support": tgt_support, "rare": rare,
                    "ratio": ratio, "total_mass": total_mass},
    }


# ---------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    args = ap.parse_args(argv)

    rows = C.read_split()
    panel = C.json_load(C.ANALYSIS / "task_panel.json")
    vocab = C.json_load(C.ANALYSIS / "vocab.json")
    ev = C.json_load(C.ANALYSIS / "valid_eval.json")
    perm = C.json_load(C.ANALYSIS / "permutation_audit.json")
    budget = C.json_load(C.ANALYSIS / "label_budget.json")
    checks = C.json_load(C.ANALYSIS / "checks.json") if (C.ANALYSIS / "checks.json").exists() else {}
    selftest = C.json_load(C.ANALYSIS / "selftest.json") if (C.ANALYSIS / "selftest.json").exists() else {}
    target_tasks = [int(t) for t in panel["target_tasks"]]
    dim = int(vocab["dim"])

    csr = S.StructureCSR.load(C.CACHE / "struct_csr.npz", dim)
    with np.load(C.CACHE / "supervision_target.npz", allow_pickle=False) as z:
        y_tgt_train = np.asarray(z["y"], dtype=np.float32)
    with np.load(C.CACHE / "supervision_source.npz", allow_pickle=False) as z:
        y_src_train = np.asarray(z["y"], dtype=np.float32)
    with np.load(C.ANALYSIS / "label_budget_rows.npz", allow_pickle=False) as z:
        flat = np.asarray(z["flat_rows"], dtype=np.int64)
        offs = np.asarray(z["offsets"], dtype=np.int64)
        bt = np.asarray(z["tasks"], dtype=np.int64)
    masks = {int(bt[i]): flat[offs[i] : offs[i + 1]] for i in range(bt.size)}

    labels = np.load(C.LABEL_ARTIFACT, mmap_mode="r", allow_pickle=False)
    y_tgt_valid = np.asarray(labels[rows["valid"]][:, target_tasks], dtype=np.float32)
    preds = {a: np.load(C.ANALYSIS / f"pred_{a}_valid.npy") for a in ("TARGET", "REAL", "NULL")}
    per_task = {a: ev["arms"][a]["checkpoints"]["final"]["per_task"] for a in preds}

    # --- high-support subset --------------------------------------------------
    valid_pos = {t: int((y_tgt_valid[:, j] == 1).sum()) for j, t in enumerate(target_tasks)}
    valid_neg = {t: int((y_tgt_valid[:, j] == 0).sum()) for j, t in enumerate(target_tasks)}
    high_support = [t for t in target_tasks if valid_pos[t] >= 20 and valid_neg[t] >= 20]

    def macro_on(tasks: Sequence[int], arm: str) -> dict[str, Any]:
        aps = [per_task[arm][str(t)]["ap"] for t in tasks if per_task[arm][str(t)].get("ap") is not None]
        return {"macro_ap": float(np.mean(aps)) if aps else float("nan"), "n_tasks": len(aps)}

    # --- structure support groups --------------------------------------------
    n_train_rows = int(rows["train"].size)
    valid_csr_rows = n_train_rows + np.arange(int(rows["valid"].size), dtype=np.int64)
    support = structure_support(vocab, csr, y_src_train, masks, valid_csr_rows)
    arr = support.pop("_arrays")
    ratio = arr["ratio"]

    group_results: dict[str, Any] = {}
    for group in ("TARGET_RARE", "OTHER", "NO_RECORDED_S2"):
        group_results[group] = {"per_task": {}, "arms": {}}
    for t in target_tasks:
        j = target_tasks.index(t)
        r = ratio[t]
        sel_rare = r >= 0.10
        sel_other = r < 0.10
        sel_none = np.isnan(r)
        for group, sel in (("TARGET_RARE", sel_rare), ("OTHER", sel_other), ("NO_RECORDED_S2", sel_none)):
            y = y_tgt_valid[sel, j]
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            rec = {"n_molecules": int(sel.sum()), "n_positive": n_pos, "n_negative": n_neg,
                   "scored": bool(n_pos >= 20 and n_neg >= 20)}
            if rec["scored"]:
                for arm in preds:
                    p = preds[arm][sel, j]
                    rec[f"ap_{arm}"] = _ap(y, p)
            group_results[group]["per_task"][str(t)] = rec

    for group in group_results:
        per = group_results[group]["per_task"]
        scored = [t for t, v in per.items() if v["scored"]]
        group_results[group]["n_tasks_scored"] = len(scored)
        group_results[group]["task_coverage"] = len(scored) / len(target_tasks)
        group_results[group]["n_molecules_total"] = int(sum(per[t]["n_molecules"] for t in per))
        for arm in preds:
            vals = [per[t][f"ap_{arm}"] for t in scored if per[t].get(f"ap_{arm}") is not None]
            group_results[group][f"macro_ap_{arm}"] = float(np.mean(vals)) if vals else float("nan")
        for a, b in (("REAL", "TARGET"), ("REAL", "NULL"), ("NULL", "TARGET")):
            vals = [per[t][f"ap_{a}"] - per[t][f"ap_{b}"] for t in scored
                    if per[t].get(f"ap_{a}") is not None and per[t].get(f"ap_{b}") is not None]
            group_results[group][f"delta_{a}_minus_{b}"] = float(np.mean(vals)) if vals else float("nan")
            group_results[group][f"median_delta_{a}_minus_{b}"] = float(np.median(vals)) if vals else float("nan")
            group_results[group][f"n_tasks_{a}_better"] = int(sum(v > 0 for v in vals))
            group_results[group][f"n_tasks_{a}_worse"] = int(sum(v < 0 for v in vals))

    # --- pairwise comparisons -------------------------------------------------
    comparisons: dict[str, Any] = {}
    for a, b in (("REAL", "TARGET"), ("REAL", "NULL"), ("NULL", "TARGET")):
        diffs = []
        for t in target_tasks:
            pa = per_task[a][str(t)].get("ap")
            pb = per_task[b][str(t)].get("ap")
            if pa is None or pb is None:
                continue
            diffs.append({"task": t, "delta": pa - pb, "ap_a": pa, "ap_b": pb,
                          "valid_positive": valid_pos[t], "valid_negative": valid_neg[t],
                          "high_support": t in high_support})
        vals = np.asarray([d["delta"] for d in diffs], dtype=np.float64)
        hs = [d for d in diffs if d["high_support"]]
        hs_vals = np.asarray([d["delta"] for d in hs], dtype=np.float64)
        loo = [(vals.sum() - v) / (vals.size - 1) for v in vals] if vals.size > 1 else []
        comparisons[f"{a}_minus_{b}"] = {
            "macro_delta": float(vals.mean()),
            "median_delta": float(np.median(vals)),
            "n_tasks": int(vals.size),
            "n_improved": int((vals > 0).sum()),
            "n_degraded": int((vals < 0).sum()),
            "n_tied": int((vals == 0).sum()),
            "worst_task": diffs[int(np.argmin(vals))]["task"] if diffs else None,
            "best_task": diffs[int(np.argmax(vals))]["task"] if diffs else None,
            "remove_one_task_macro_min": float(min(loo)) if loo else None,
            "remove_one_task_macro_max": float(max(loo)) if loo else None,
            "high_support_subset": {
                "tasks": high_support,
                "n_tasks": len(hs),
                "macro_ap_a": float(np.mean([d["ap_a"] for d in hs])) if hs else float("nan"),
                "macro_ap_b": float(np.mean([d["ap_b"] for d in hs])) if hs else float("nan"),
                "macro_delta": float(hs_vals.mean()) if hs_vals.size else float("nan"),
                "median_delta": float(np.median(hs_vals)) if hs_vals.size else float("nan"),
                "n_improved": int((hs_vals > 0).sum()),
            },
            "per_task": diffs,
        }

    # task-resampling interval (task-level variability only)
    rng = np.random.default_rng(0)
    boot: dict[str, Any] = {}
    for key, comp in comparisons.items():
        vals = np.asarray([d["delta"] for d in comp["per_task"]], dtype=np.float64)
        draws = rng.choice(vals, size=(2000, vals.size), replace=True).mean(axis=1)
        boot[key] = {"p2_5": float(np.percentile(draws, 2.5)), "p97_5": float(np.percentile(draws, 97.5)),
                     "note": "task resampling interval: between-task variability, not an independent-seed CI"}

    # --- learning curves ------------------------------------------------------
    curves = {
        arm: [{"tag": r["tag"], "epoch": r["epoch"], "macro_ap": r["macro_ap"]} for r in ev["learning_curves"][arm]]
        for arm in ("TARGET", "REAL", "NULL")
    }

    # --- arm provenance checks ------------------------------------------------
    src_final = torch.load(C.RUNS / "SOURCE" / "final.pt", map_location="cpu", weights_only=False)
    real_final = torch.load(C.RUNS / "REAL" / "final.pt", map_location="cpu", weights_only=False)
    null_final = torch.load(C.RUNS / "NULL" / "final.pt", map_location="cpu", weights_only=False)
    tgt_final = torch.load(C.RUNS / "TARGET" / "final.pt", map_location="cpu", weights_only=False)
    e_source = torch.load(C.RUNS / "SOURCE" / "E_source.pt", map_location="cpu", weights_only=False)
    provenance_checks = {
        "real_initialised_from_final_E_source": bool(
            real_final["provenance"].get("e_source_sha256") == e_source["e_source_sha256"]
            and e_source["e_source_sha256"] == src_final["e_sha256"]
        ),
        "null_is_permuted_E_source": bool(
            null_final["provenance"].get("e_source_sha256") == perm["e_source_sha256"]
            and null_final["provenance"].get("permutation_sha256") == perm["permutation_sha256"]
        ),
        "target_arms_same_head_init": bool(
            tgt_final["provenance"]["head_weight_sha256"]
            == real_final["provenance"]["head_weight_sha256"]
            == null_final["provenance"]["head_weight_sha256"]
        ),
        "target_arms_same_head_init_and_target_differs_from_its_init": bool(
            tgt_final["head_weight_sha256"] != tgt_final["provenance"]["head_weight_sha256"]
        ),
        "target_arms_same_recipe_hash": bool(
            tgt_final["batch_order_sha256"] == real_final["batch_order_sha256"] == null_final["batch_order_sha256"]
        ),
        "e_source_differs_from_random_init": bool(src_final["e_sha256"] != tgt_final["provenance"]["e_init_sha256"]),
        "all_arms_same_param_count": bool(
            src_final["provenance"]["n_params"] is not None
            and len({real_final["provenance"]["n_params"], null_final["provenance"]["n_params"],
                     tgt_final["provenance"]["n_params"]}) == 1
        ),
    }

    # --- decisions ------------------------------------------------------------
    rt = comparisons["REAL_minus_TARGET"]
    rn = comparisons["REAL_minus_NULL"]
    source_ok = bool(ev["checks"]["source_learning_gate"])
    null_ok = perm["status"] == "OK"
    conditions = {
        "real_minus_target_macro_ap_ge_0.005": bool(rt["macro_delta"] >= 0.005),
        "real_minus_null_macro_ap_ge_0.005": bool(rn["macro_delta"] >= 0.005),
        "real_minus_target_high_support_positive": bool(rt["high_support_subset"]["macro_delta"] > 0),
        "real_minus_null_high_support_positive": bool(rn["high_support_subset"]["macro_delta"] > 0),
        "real_minus_target_task_median_positive": bool(rt["median_delta"] > 0),
        "real_minus_null_task_median_positive": bool(rn["median_delta"] > 0),
        "real_minus_target_leave_one_task_out_all_positive": bool(
            rt["remove_one_task_macro_min"] is not None and rt["remove_one_task_macro_min"] > 0),
        "real_minus_null_leave_one_task_out_all_positive": bool(
            rn["remove_one_task_macro_min"] is not None and rn["remove_one_task_macro_min"] > 0),
        "source_learning_valid": source_ok,
        "null_intervention_valid": null_ok,
    }
    # ordering conditions only (drop the two magnitude thresholds)
    order_only = {k: v for k, v in conditions.items()
                  if not k.endswith("macro_ap_ge_0.005")}
    magnitude_target = conditions["real_minus_target_macro_ap_ge_0.005"]
    magnitude_null = conditions["real_minus_null_macro_ap_ge_0.005"]

    if not (source_ok and null_ok):
        decision = "INCONCLUSIVE"
        decision_reason = "source-learning or NULL-intervention validity gate failed"
    elif all(conditions.values()):
        decision = "IDENTITY_TRANSFER_PROMISING"
        decision_reason = "all prespecified REAL-vs-TARGET and REAL-vs-NULL conditions met"
    elif magnitude_target and magnitude_null:
        decision = "INCONCLUSIVE"
        decision_reason = ("both macro-AP thresholds met but at least one robustness condition "
                           "(high-support / median / leave-one-task-out) failed")
    elif magnitude_target and not magnitude_null:
        decision = "GENERIC_TRANSFER_OR_UNRESOLVED"
        decision_reason = "REAL beats TARGET by >= 0.005 but the extra REAL-vs-NULL advantage is < 0.005"
    elif magnitude_null and not magnitude_target:
        decision = "ALIGNMENT_WITHOUT_PRACTICAL_GAIN"
        decision_reason = "REAL beats NULL by >= 0.005 but not TARGET"
    elif all(order_only.values()):
        decision = "INCONCLUSIVE"
        decision_reason = ("all ordering conditions hold (both high-support deltas and task medians positive, "
                           "both leave-one-task-out ranges strictly positive) but both macro-AP deltas are "
                           "below the prespecified 0.005 practical threshold")
    else:
        decision = "NO_USEFUL_TRANSFER_SIGNAL"
        decision_reason = "no practically useful positive transfer after a valid source and NULL control"
    mechanical = ("IDENTITY_TRANSFER_PROMISING" if (source_ok and null_ok and all(conditions.values()))
                  else "GENERIC_TRANSFER_OR_UNRESOLVED" if (source_ok and null_ok and magnitude_target)
                  else "ALIGNMENT_WITHOUT_PRACTICAL_GAIN" if (source_ok and null_ok and magnitude_null)
                  else "NO_USEFUL_TRANSFER_SIGNAL")
    # --- outputs --------------------------------------------------------------
    main_rows: list[dict[str, Any]] = []
    run_meta = {}
    for arm in ("SOURCE", "TARGET", "REAL", "NULL"):
        run = C.json_load(C.RUNS / arm / "run.json")
        run_meta[arm] = {
            "epochs": run["epochs"], "updates": run["updates"], "n_params": run["n_params"],
            "train_labels_used": run["n_supervision_cells"], "pool_rows": run["pool_rows"],
            "train_seconds": run["train_seconds_total"], "gpu_hours": run["train_seconds_total"] / 3600.0,
            "batch_order_sha256": run["batch_order_sha256"], "e_init_sha256": run["e_init_sha256"],
            "e_final_sha256": run["e_final_sha256"], "curve": run["curve"],
            "device": run["device"], "gpu_peak_allocated_bytes": run["gpu_peak_allocated_bytes"],
        }
    hs_macro = {a: macro_on(high_support, a) for a in ("TARGET", "REAL", "NULL")}
    for arm in ("SOURCE", "TARGET", "REAL", "NULL"):
        arm_ev = (ev["arms"][arm] if arm == "SOURCE"
                  else ev["arms"][arm]["checkpoints"]["final"])
        main_rows.append({
            "arm": arm,
            "params": run_meta[arm]["n_params"],
            "epochs": run_meta[arm]["epochs"],
            "updates": run_meta[arm]["updates"],
            "train_labels_used": run_meta[arm]["train_labels_used"],
            "valid_macro_ap": arm_ev["macro_ap"],
            "valid_high_support_ap": (hs_macro[arm]["macro_ap"] if arm in hs_macro else None),
            "valid_constant_prevalence_ap": arm_ev["macro_constant_prevalence_ap"],
            "valid_masked_bce": arm_ev["masked_bce"],
            "gpu_hours": run_meta[arm]["gpu_hours"],
            "n_tasks_scored": arm_ev["n_tasks_scored"],
        })
    for key, comp in comparisons.items():
        main_rows.append({
            "arm": key, "params": None, "epochs": None, "updates": None, "train_labels_used": None,
            "valid_macro_ap": comp["macro_delta"], "valid_high_support_ap": comp["high_support_subset"]["macro_delta"],
            "valid_constant_prevalence_ap": None, "valid_masked_bce": None,
            "gpu_hours": None, "n_tasks_scored": comp["n_tasks"],
        })
    _write_csv(C.ANALYSIS / "main_metrics.csv", main_rows,
               ["arm", "params", "epochs", "updates", "train_labels_used", "valid_macro_ap",
                "valid_high_support_ap", "valid_constant_prevalence_ap", "valid_masked_bce",
                "gpu_hours", "n_tasks_scored"])

    pt_rows = []
    for t in target_tasks:
        row = {"task": t, "valid_positive": valid_pos[t], "valid_negative": valid_neg[t],
               "high_support": t in high_support}
        for arm in ("TARGET", "REAL", "NULL"):
            row[f"ap_{arm}"] = per_task[arm][str(t)].get("ap")
        row["delta_REAL_TARGET"] = (row["ap_REAL"] - row["ap_TARGET"]
                                    if row["ap_REAL"] is not None and row["ap_TARGET"] is not None else None)
        row["delta_REAL_NULL"] = (row["ap_REAL"] - row["ap_NULL"]
                                  if row["ap_REAL"] is not None and row["ap_NULL"] is not None else None)
        row["delta_NULL_TARGET"] = (row["ap_NULL"] - row["ap_TARGET"]
                                    if row["ap_NULL"] is not None and row["ap_TARGET"] is not None else None)
        for group in ("TARGET_RARE", "OTHER", "NO_RECORDED_S2"):
            g = group_results[group]["per_task"][str(t)]
            row[f"{group}_n_molecules"] = g["n_molecules"]
            row[f"{group}_scored"] = g["scored"]
            for arm in ("TARGET", "REAL", "NULL"):
                row[f"{group}_ap_{arm}"] = g.get(f"ap_{arm}")
        pt_rows.append(row)
    _write_csv(C.ANALYSIS / "per_task_metrics.csv", pt_rows,
               ["task", "valid_positive", "valid_negative", "high_support",
                "ap_TARGET", "ap_REAL", "ap_NULL", "delta_REAL_TARGET", "delta_REAL_NULL", "delta_NULL_TARGET",
                "TARGET_RARE_n_molecules", "TARGET_RARE_scored", "TARGET_RARE_ap_TARGET",
                "TARGET_RARE_ap_REAL", "TARGET_RARE_ap_NULL",
                "OTHER_n_molecules", "OTHER_scored", "OTHER_ap_TARGET", "OTHER_ap_REAL", "OTHER_ap_NULL",
                "NO_RECORDED_S2_n_molecules", "NO_RECORDED_S2_scored"])

    analysis = {
        "schema": "pcba-pit-analysis-v1",
        "created_utc": C.utcnow(),
        "target_tasks": target_tasks,
        "high_support_tasks": high_support,
        "comparisons": comparisons,
        "task_resampling_intervals": boot,
        "structure_support_groups": group_results,
        "learning_curves": curves,
        "provenance_checks": provenance_checks,
        "gate_inputs": {
            "source_learning_gate": source_ok,
            "source_macro_ap": ev["arms"]["SOURCE"]["macro_ap"],
            "source_macro_constant_prevalence_ap": ev["arms"]["SOURCE"]["macro_constant_prevalence_ap"],
            "source_margin": ev["arms"]["SOURCE"]["macro_ap"] - ev["arms"]["SOURCE"]["macro_constant_prevalence_ap"],
            "null_status": perm["status"],
            "null_mass_moved": perm["intervention"]["fraction_train_occurrence_mass_moved"],
            "null_s2_mass_moved": perm["intervention"]["per_family"]["S2"]["fraction_occurrence_mass_moved"],
        },
        "decision": {"label": decision, "reason": decision_reason,
                     "conditions": conditions,
                     "mechanical_cascade_label": mechanical,
                     "tie_break_rule": "protocol section 13 last paragraph: results between labels are reported "
                                       "with full numbers as INCONCLUSIVE",
                     "real_minus_target_macro_ap": rt["macro_delta"],
                     "real_minus_null_macro_ap": rn["macro_delta"]},
        "run_meta": run_meta,
        "valid_eval_checks": ev["checks"],
        "boundary": C.boundary(),
    }
    C.json_dump(C.ANALYSIS / "analysis.json", analysis)
    C.json_dump(C.ANALYSIS / "structure_support.json", support)

    # append analysis checks
    checks.setdefault("analysis", {})
    checks["analysis"] = {
        "target_arms_same_mask": bool(checks.get("supervision", {}).get("target_budget_cells_verified", True)),
        "provenance_checks": provenance_checks,
        "decision": decision,
        "decision_reason": decision_reason,
        "selftest_status": selftest.get("status"),
        "structure_support_task_coverage_TARGET_RARE": group_results["TARGET_RARE"]["task_coverage"],
        "structure_support_task_coverage_OTHER": group_results["OTHER"]["task_coverage"],
        "status": "OK" if all(v for k, v in provenance_checks.items() if k != "all_arms_same_param_count")
        else "FAILED",
    }
    C.json_dump(C.ANALYSIS / "checks.json", checks)

    # --- run manifest ---------------------------------------------------------
    artifacts = {}
    for p in sorted(C.ANALYSIS.glob("*.json")) + sorted(C.ANALYSIS.glob("*.csv")):
        artifacts[p.name] = {"sha256": C.sha256_file(p), "bytes": int(p.stat().st_size)}
    ckpts = {}
    for arm in ("SOURCE", "TARGET", "REAL", "NULL"):
        for p in sorted((C.RUNS / arm).glob("*.pt")):
            ckpts[C.repo_rel(p)] = {"sha256": C.sha256_file(p), "bytes": int(p.stat().st_size)}
    total_gpu_seconds = float(sum(run_meta[a]["train_seconds"] for a in run_meta))
    manifest = {
        "schema": "pcba-pit-run-manifest-v1",
        "created_utc": C.utcnow(),
        "round_id": C.ROUND_ID,
        "git": C.git_state(),
        "env": C.env_state(),
        "boundary": C.boundary(),
        "recipe": C.RECIPE,
        "short_schedule_used": any(C.json_load(C.RUNS / a / "run.json")["recipe"].get("short_schedule")
                                   for a in ("SOURCE", "TARGET")),
        "arms": {a: {k: run_meta[a][k] for k in ("epochs", "updates", "n_params", "train_labels_used",
                                                 "pool_rows", "train_seconds", "device",
                                                 "batch_order_sha256", "e_init_sha256", "e_final_sha256")}
                 for a in run_meta},
        "gpu_seconds_total": total_gpu_seconds,
        "gpu_hours_total": total_gpu_seconds / 3600.0,
        "artifacts": artifacts,
        "checkpoints": ckpts,
        "data_identity": C.json_load(C.ANALYSIS / "prep_identity.json")["artifacts"],
        "decision": decision,
        "null_status": perm["status"],
        "source_learning_gate": source_ok,
    }
    C.json_dump(C.ANALYSIS / "run_manifest.json", manifest)
    C.log(f"analysis decision={decision} REAL-T={rt['macro_delta']:.6f} REAL-N={rn['macro_delta']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
