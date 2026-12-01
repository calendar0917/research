"""Stage 4: fixed contrasts, support strata, decision label and run manifest.

No training, no threshold change, no new subgroup.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import zst_common as C
import zst_eval as E


ARMS = ("H_REAL", "H_NULL", "H_ZERO", "H_TARGET")
PRIMARY_CONTRASTS = (("H_REAL", "H_NULL"), ("H_REAL", "H_ZERO"), ("H_REAL", "H_TARGET"))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def support_group(y: np.ndarray, pred: np.ndarray, tasks: Sequence[int]) -> dict[str, Any]:
    recs = E.per_task_ap(y, pred, tasks)
    scorable = E.scorable_tasks(recs)
    return {
        "per_task": recs,
        "scorable_tasks": scorable,
        "n_scorable": len(scorable),
        "macro_ap": E.macro_over(recs, scorable) if len(scorable) >= C.EVAL_MIN_TASKS else None,
        "masked_bce": E.masked_bce(pred, y),
        "n_observed_cells": int(np.isfinite(y).sum()),
        "n_positive_cells": int((y == 1).sum()),
        "n_negative_cells": int((y == 0).sum()),
        "status": "OK" if len(scorable) >= C.EVAL_MIN_TASKS else "SUPPORT_INSUFFICIENT",
    }


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)

    ev = C.json_load(C.ANALYSIS / "valid_eval.json")
    sel = C.json_load(C.ANALYSIS / "holdout_selection.json")
    mask = C.json_load(C.ANALYSIS / "holdout_mask.json")
    asset = C.json_load(C.ANALYSIS / "asset_identity.json")
    variants = C.json_load(C.RUNS / "variants.json")
    runs = {arm: C.json_load(C.RUNS / arm / "run.json") for arm in ("H_REAL", "H_TARGET")}
    rows = C.PC.read_split()
    tasks = [int(t) for t in ev["target_tasks"]]

    labels = np.load(C.PC.LABEL_ARTIFACT, mmap_mode="r", allow_pickle=False)
    yv = np.asarray(labels[rows["valid"]][:, tasks], dtype=np.float32)
    pred = {arm: np.load(C.ANALYSIS / f"pred_{arm}_valid.npy") for arm in ARMS}
    with np.load(C.ANALYSIS / "holdout_mask.npz", allow_pickle=False) as z:
        valid_M = np.asarray(z["valid_M"], dtype=bool)
        valid_ratio = np.asarray(z["valid_mass_ratio"], dtype=np.float32)

    # ---------------- main metric tables ------------------------------------
    main_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    for gname, g in ev["groups"].items():
        for arm in ARMS:
            rec = g["arms"][arm]
            main_rows.append({
                "group": gname,
                "arm": arm,
                "n_molecules": g["n_molecules"],
                "n_observed_cells": g["n_observed_cells"],
                "macro_ap": rec["macro_all_scorable"],
                "n_scorable_tasks": rec["n_scorable"],
                "macro_fixed_primary_task_subset": rec.get("macro_fixed_task_subset"),
                "n_fixed_primary_tasks": len(rec.get("fixed_task_subset", [])),
                "masked_bce": rec["masked_bce"],
                "checkpoint": rec["checkpoint"],
                "checkpoint_sha256": rec["checkpoint_sha256"],
            })
            for t in tasks:
                per = rec["per_task"][str(t)]
                task_rows.append({
                    "group": gname,
                    "arm": arm,
                    "task": int(t),
                    "n_observed": per["n_observed"],
                    "n_positive": per["n_positive"],
                    "n_negative": per["n_negative"],
                    "ap": per["ap"],
                    "constant_prevalence_ap": per["constant_prevalence_ap"],
                    "bce": rec["per_task_bce"][str(t)],
                    "in_primary_macro_set": int(t) in ev["holdout"]["primary_macro_task_set"],
                })
    _write_csv(C.ANALYSIS / "main_metrics.csv", main_rows,
               ["group", "arm", "n_molecules", "n_observed_cells", "macro_ap", "n_scorable_tasks",
                "macro_fixed_primary_task_subset", "n_fixed_primary_tasks", "masked_bce",
                "checkpoint", "checkpoint_sha256"])
    _write_csv(C.ANALYSIS / "per_task_metrics.csv", task_rows,
               ["group", "arm", "task", "n_observed", "n_positive", "n_negative", "ap",
                "constant_prevalence_ap", "bce", "in_primary_macro_set"])

    # ---------------- predefined contrasts ----------------------------------
    primary_tasks = [int(t) for t in ev["holdout"]["primary_macro_task_set"]]
    contrasts: dict[str, Any] = {}
    for a, b in PRIMARY_CONTRASTS:
        key = f"{a}-{b}"
        rec = E.per_task_diff(ev["groups"]["PRIMARY"]["arms"][a]["per_task"],
                              ev["groups"]["PRIMARY"]["arms"][b]["per_task"], primary_tasks)
        rec["macro_ap_a"] = ev["groups"]["PRIMARY"]["arms"][a]["macro_all_scorable"]
        rec["macro_ap_b"] = ev["groups"]["PRIMARY"]["arms"][b]["macro_all_scorable"]
        rec["masked_bce_a"] = ev["groups"]["PRIMARY"]["arms"][a]["masked_bce"]
        rec["masked_bce_b"] = ev["groups"]["PRIMARY"]["arms"][b]["masked_bce"]
        rec["paired_bce"] = E.paired_bce(pred[a][valid_M], pred[b][valid_M], yv[valid_M])
        # descriptive contrasts on FULL / NO_H (never part of the decision)
        for gname in ("FULL", "NO_H"):
            rec[f"descriptive_{gname}"] = E.per_task_diff(
                ev["groups"][gname]["arms"][a]["per_task"],
                ev["groups"][gname]["arms"][b]["per_task"],
                E.scorable_tasks(ev["groups"][gname]["arms"][a]["per_task"]))
        contrasts[key] = rec

    # ---------------- predefined mass strata ---------------------------------
    strata: list[dict[str, Any]] = []
    for lo, hi in C.MASS_STRATA:
        g = valid_M & (valid_ratio >= lo) & (valid_ratio < hi)
        entry: dict[str, Any] = {
            "lo": lo, "hi": hi,
            "n_molecules": int(g.sum()),
            "n_observed_cells": int(np.isfinite(yv[g]).sum()),
            "n_positive_cells": int((yv[g] == 1).sum()),
            "n_negative_cells": int((yv[g] == 0).sum()),
            "arms": {},
        }
        for arm in ARMS:
            rep = support_group(yv[g], pred[arm][g], tasks)
            entry["arms"][arm] = {
                k: rep[k] for k in ("scorable_tasks", "n_scorable", "macro_ap", "masked_bce",
                                    "n_observed_cells", "n_positive_cells", "n_negative_cells", "status")
            }
            if rep["status"] != "OK":
                entry["arms"][arm].pop("macro_ap", None)
        entry["status"] = ("OK" if all(entry["arms"][a]["status"] == "OK" for a in ARMS)
                           else "SUPPORT_INSUFFICIENT")
        if entry["status"] == "OK":
            for a, b in PRIMARY_CONTRASTS:
                key = f"{a}-{b}"
                entry.setdefault("contrasts", {})[key] = E.per_task_diff(
                    {t: r for t, r in E.per_task_ap(yv[g], pred[a][g], tasks).items()},
                    {t: r for t, r in E.per_task_ap(yv[g], pred[b][g], tasks).items()},
                    entry["arms"]["H_REAL"]["scorable_tasks"])
        strata.append(entry)

    # ---------------- decision ----------------------------------------------
    checks = ev["checks"]
    primary_ok = bool(checks["primary_support_sufficient"] and ev["holdout"]["primary_status"] == "OK")
    mech_ok = bool(checks["all_mechanism_gates_pass"])
    asset_ok = bool(asset["status"] == "OK")
    d_null = contrasts["H_REAL-H_NULL"]
    d_zero = contrasts["H_REAL-H_ZERO"]
    promising = bool(
        primary_ok and mech_ok and asset_ok
        and d_null["macro_delta"] >= C.DECISION_MIN_DELTA
        and d_zero["macro_delta"] >= C.DECISION_MIN_DELTA
        and d_null["median_delta"] > 0 and d_zero["median_delta"] > 0
        and d_null["leave_one_task_out_min"] > 0 and d_zero["leave_one_task_out_min"] > 0
    )
    if not (asset_ok and mech_ok):
        label = "MECHANISM_INVALID" if asset_ok else "INCONCLUSIVE"
        reason = "asset identity failed" if not asset_ok else "mechanism equivalence gates failed"
    elif not primary_ok:
        label = "INCONCLUSIVE"
        reason = "PRIMARY support insufficient"
    elif promising:
        label = "ZERO_SUPPORT_TRANSFER_PROMISING"
        reason = "dual-control macro delta >= 0.005, medians and leave-one-task-out positive"
    elif d_null["macro_delta"] > 0 and d_zero["macro_delta"] <= 0:
        label = "CORRECT_ALIGNMENT_WITHOUT_INCREMENT"
        reason = "REAL > NULL but REAL <= ZERO"
    else:
        label = "NO_CLEAR_ZERO_SUPPORT_TRANSFER"
        reason = "interventions and support sufficient, no clear positive dual-control signal"

    analysis = {
        "schema": "pcba-zst-analysis-v1",
        "created_utc": C.utcnow(),
        "decision": {
            "label": label,
            "reason": reason,
            "preconditions": {
                "asset_identity_ok": asset_ok,
                "mechanism_gates_ok": mech_ok,
                "primary_support_ok": primary_ok,
                "primary_scorable_tasks": primary_tasks,
                "n_primary_scorable_tasks": len(primary_tasks),
                "ev_thresholds": {"min_pos": C.EVAL_MIN_POS, "min_neg": C.EVAL_MIN_NEG,
                                  "min_tasks": C.EVAL_MIN_TASKS},
                "decision_min_delta": C.DECISION_MIN_DELTA,
            },
            "promising_requirements": {
                "real_minus_null_delta": d_null["macro_delta"],
                "real_minus_zero_delta": d_zero["macro_delta"],
                "real_minus_null_median": d_null["median_delta"],
                "real_minus_zero_median": d_zero["median_delta"],
                "real_minus_null_loto_min": d_null["leave_one_task_out_min"],
                "real_minus_zero_loto_min": d_zero["leave_one_task_out_min"],
            },
            "scope": "source representation, selected H and 16-task panel of this round only",
        },
        "groups": {
            g: {arm: {k: v for k, v in ev["groups"][g]["arms"][arm].items()
                      if k in ("macro_all_scorable", "macro_fixed_task_subset", "n_scorable",
                               "masked_bce", "scorable_tasks", "checkpoint_sha256", "e_sha256")}
                for arm in ARMS}
            for g in ev["groups"]
        },
        "contrasts": contrasts,
        "mass_strata": strata,
        "primary_prediction_differences": ev["primary_prediction_differences"],
        "checks": checks,
        "mechanism": {
            "selected_H": sel["selected"],
            "selection_status": sel["status"],
            "n_candidates": sel["n_candidates"],
            "n_eligible": sel["n_eligible"],
            "mask": mask,
            "variant_audit": variants,
            "dense_forward": ev["dense_forward"],
        },
        "asset_identity": asset,
        "training": {arm: {k: runs[arm][k] for k in
                           ("arm", "device", "epochs", "updates", "pool_rows", "n_supervision_cells",
                            "batch_order_sha256", "e_init_sha256", "e_final_sha256", "train_seconds_total",
                            "gpu_peak_allocated_bytes", "checks", "curve", "provenance", "checkpoint_sha256")}
                     for arm in runs},
        "boundary": C.boundary(),
    }
    C.json_dump(C.ANALYSIS / "analysis.json", analysis)

    # ---------------- checks bundle -----------------------------------------
    gates_flat = {
        "asset_identity": asset["gates"],
        "prep_mask": mask["gates"],
        "mechanism": checks,
    }
    all_ok = bool(asset["status"] == "OK" and mask["status"] == "OK"
                  and sel["status"] == "OK" and checks["all_mechanism_gates_pass"])
    checks_bundle = {
        "schema": "pcba-zst-checks-v1",
        "created_utc": C.utcnow(),
        "status": "OK" if all_ok else "FAILED",
        "all_gates": all_ok,
        "decision_label": label,
        "gates": gates_flat,
        "holdout_selection": {
            "status": sel["status"],
            "n_candidates": sel["n_candidates"],
            "n_eligible": sel["n_eligible"],
            "selected": {k: sel["selected"][k] for k in
                         ("bucket", "block_index", "size", "frac_M", "median_h_mass_ratio")},
        },
        "variant_audit_checks": variants["checks"],
        "run_checks": ev["run_checks"],
        "boundary": C.boundary(),
    }
    C.json_dump(C.ANALYSIS / "checks.json", checks_bundle)

    # ---------------- run manifest ------------------------------------------
    prep = C.json_load(C.ANALYSIS / "prep_identity.json")
    gpu_seconds = (float(runs["H_REAL"]["train_seconds_total"])
                   + float(runs["H_TARGET"]["train_seconds_total"])
                   + float(ev.get("eval_seconds", 0.0)))
    created = [prep["created_utc"], runs["H_REAL"]["created_utc"], runs["H_TARGET"]["created_utc"],
               ev["created_utc"], analysis["created_utc"]]
    manifest = {
        "schema": "pcba-zst-run-manifest-v1",
        "created_utc": C.utcnow(),
        "round_id": C.ROUND_ID,
        "prior_commit": "fb58098c673cb9e7a6ae38f53360b8a72e411576",
        "git": C.git_state(),
        "env": C.env_state(),
        "boundary": C.boundary(),
        "timestamps_utc": created,
        "wall_clock_seconds_from_prep_to_analysis": None,
        "prep_seconds": prep.get("seconds"),
        "artifact_identity": prep["artifacts"],
        "selected_H": prep["selected_H"],
        "mask": prep["mask"],
        "training_runs": {
            arm: {
                "checkpoint": runs[arm]["checkpoint"],
                "checkpoint_sha256": runs[arm]["checkpoint_sha256"],
                "updates": runs[arm]["updates"],
                "epochs": runs[arm]["epochs"],
                "train_seconds": runs[arm]["train_seconds_total"],
                "gpu_peak_allocated_bytes": runs[arm]["gpu_peak_allocated_bytes"],
                "device": runs[arm]["device"],
                "env": runs[arm]["env"],
                "git": runs[arm]["git"],
                "frozen_rows": runs[arm]["provenance"]["frozen_rows"],
                "frozen_rows_sha256": runs[arm]["provenance"]["frozen_rows_sha256"],
                "checks": runs[arm]["checks"],
            } for arm in runs
        },
        "variants": {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in variants["variants"].items()},
        "evaluation": {
            "eval_seconds": ev.get("eval_seconds"),
            "primary_tasks": primary_tasks,
            "primary_status": ev["holdout"]["primary_status"],
            "n_primary_molecules": ev["holdout"]["n_primary_molecules"],
        },
        "gpu_seconds_total": gpu_seconds,
        "gpu_hours_total": gpu_seconds / 3600.0,
        "budget": {"gpu_hours_cap": 0.5, "wall_clock_cap_minutes": 60},
        "decision_label": label,
        "report": C.repo_rel(C.ROUND / "REPORT.md"),
    }
    try:
        from datetime import datetime
        t0 = datetime.strptime(created[0], "%Y-%m-%dT%H:%M:%SZ")
        t1 = datetime.strptime(created[-1], "%Y-%m-%dT%H:%M:%SZ")
        manifest["wall_clock_seconds_from_prep_to_analysis"] = float((t1 - t0).total_seconds())
    except Exception:  # pragma: no cover
        pass
    C.json_dump(C.ANALYSIS / "run_manifest.json", manifest)

    C.log(f"decision={label}: {reason}")
    C.log(f"REAL-NULL={d_null['macro_delta']:+.6f} REAL-ZERO={d_zero['macro_delta']:+.6f} "
          f"REAL-TARGET={contrasts['H_REAL-H_TARGET']['macro_delta']:+.6f}")
    C.log(f"gpu_seconds={gpu_seconds:.1f} ({gpu_seconds/3600.0:.5f} A100-h)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
