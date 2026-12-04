"""Tables, paired bootstrap, fixed gate flags and the result ledger.

Only completed formal arms are read.  Missing arms are reported as skipped with
the protocol reason, never silently dropped.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import lscd_common as C

COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("RAW-s1", "CLEAN-s1", "RAW vs CLEAN under SN-D"),
    ("CLEAN-V-s1", "CLEAN-s1", "Q disabled (SN-V) vs SN-D"),
    ("LOCAL-s1", "RAW-s1", "ego-local derived computation vs raw"),
    ("LOCAL-s1", "CLEAN-s1", "ego-local derived computation vs inherited"),
    ("INHERITED-NS-s1", "CLEAN-s1", "stereo removed vs inherited"),
    ("LOCAL-s1", "INHERITED-NS-s1", "ego-local vs full-molecule derived, stereo matched"),
    ("RAW-R3-s1", "RAW-s1", "radius 3 vs radius 2 under RAW"),
    ("RAW-R3-s1", "CLEAN-s1", "radius 3 RAW vs inherited CLEAN"),
)
STAGE_ORDER = (C.STAGE_A, C.STAGE_B1, C.STAGE_B2, C.STAGE_C)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        C.atomic_write_text(path, "")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join("" if row.get(k) is None else str(row.get(k)) for k in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def _run(arm: str) -> dict[str, Any] | None:
    path = C.RESULTS / arm / "run.json"
    if not path.is_file():
        return None
    run = C.read_json(path)
    if run.get("status") != "completed" or int(run.get("epochs_run", -1)) != C.EPOCHS:
        return None
    return run


def _trajectory(arm: str) -> dict[str, Any] | None:
    path = C.RESULTS / arm / "trajectory.json"
    return C.read_json(path) if path.is_file() else None


def _errors(arm: str, split: str = "valid") -> dict[str, np.ndarray]:
    path = C.RESULTS / arm / "final_predictions.npz"
    with np.load(path, allow_pickle=False) as handle:
        row_id = np.asarray(handle[f"{split}_row_id"], dtype=np.int64)
        pred = np.asarray(handle[f"{split}_pred_raw"], dtype=np.float64)
        y = np.asarray(handle[f"{split}_y_raw"], dtype=np.float64)
    order = np.argsort(row_id, kind="stable")
    return {"row_id": row_id[order], "pred": pred[order], "y": y[order],
            "squared_error": (pred - y) ** 2}


def _rmse(errors: np.ndarray, rows: np.ndarray) -> float:
    return float(np.sqrt(np.mean(errors[rows])))


def paired_bootstrap(cand: str, ref: str, split: str = "valid",
                     n_resamples: int = C.BOOTSTRAP["n_resamples"],
                     seed: int = C.BOOTSTRAP["seed"]) -> dict[str, Any]:
    a = _errors(cand, split)
    b = _errors(ref, split)
    if not np.array_equal(a["row_id"], b["row_id"]):
        common = np.intersect1d(a["row_id"], b["row_id"])
        ia = np.searchsorted(a["row_id"], common)
        ib = np.searchsorted(b["row_id"], common)
        ea, eb = a["squared_error"][ia], b["squared_error"][ib]
    else:
        ea, eb = a["squared_error"], b["squared_error"]
    n = int(ea.size)
    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(n_resamples), dtype=np.float64)
    all_rows = np.arange(n)
    for i in range(int(n_resamples)):
        rows = rng.integers(0, n, size=n)
        diffs[i] = _rmse(ea, rows) - _rmse(eb, rows)
    return {
        "candidate": cand, "reference": ref,
        "point": _rmse(ea, all_rows) - _rmse(eb, all_rows),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_delta_gt_0": float(np.mean(diffs > 0)),
        "n_resamples": int(n_resamples), "n_rows": n, "seed": int(seed),
    }


def _within_candidate(cand: Mapping[str, Any], ref: Mapping[str, Any]) -> bool:
    return bool(cand["final"]["valid_rmse_raw"] - ref["final"]["valid_rmse_raw"] <= C.TOLERANCE
                and cand["last20"]["valid_rmse_raw"] - ref["last20"]["valid_rmse_raw"] <= C.TOLERANCE)


def _skipped_reason(arm: str, flags: Mapping[str, Any]) -> str:
    a = flags.get("stage_a", {})
    b1 = flags.get("stage_b1")
    if arm == "CLEAN-V-s1":
        if not a.get("strong_clean_replicated"):
            return ("SKIPPED_GATE_STRONG_CLEAN_NOT_REPLICATED: CLEAN-s1 did not reach the "
                    "strong coordinates, so all formal training stops")
        if b1 is None:
            return "not completed: gate allowed this arm but it was not run"
        return "not applicable (arm completed)"
    if arm == "LOCAL-s1":
        if not a.get("strong_clean_replicated"):
            return ("SKIPPED_GATE_STRONG_CLEAN_NOT_REPLICATED: CLEAN-s1 did not reach the "
                    "strong coordinates")
        if not a.get("raw_gap_replicated"):
            return ("SKIPPED_GATE_RAW_GAP_NOT_REPLICATED: RAW-CLEAN was "
                    f"{a.get('raw_gap_final'):+.6f} Final / {a.get('raw_gap_last20'):+.6f} "
                    "Last20, below the 0.030 trigger; LOCAL and everything gated on it "
                    "were not trained")
        return "not completed: gate allowed this arm but it was not run"
    if arm in C.STAGE_C:
        if "LOCAL-s1" not in flags["completed_arms"]:
            return ("SKIPPED_GATE_LOCAL_NOT_TRIGGERED: Stage C requires a completed LOCAL-s1 "
                    "with RESIDUAL_GAP_REMAINS; LOCAL-s1 was never allowed to run")
        if flags.get("stage_b2", {}).get("flag") != "RESIDUAL_GAP_REMAINS":
            return "SKIPPED_GATE_LOCAL_COMPUTATION_WITHIN_MARGIN: Stage C not triggered"
        return "not completed: gate allowed this arm but it was not run"
    return "not completed"


def analyze() -> dict[str, Any]:
    runs = {arm: _run(arm) for arm in C.ARMS}
    completed = [arm for arm in C.ARMS if runs[arm] is not None]
    main_table = []
    for arm in C.ARMS:
        run = runs[arm]
        seed0 = C.SEED0_ARMS.get(arm)
        row = {
            "arm": arm, "seed": C.SEED,
            "radius": C.ARM_SPEC[arm]["radius"],
            "input": C.ARM_SPEC[arm]["input"],
            "reader": C.ARM_SPEC[arm]["reader"],
            "status": "completed" if run else "skipped/not completed",
            "train_at_final": run["final"]["train_rmse_raw"] if run else None,
            "best": run["best"]["valid_rmse_raw"] if run else None,
            "best_epoch": run["best"]["epoch"] if run else None,
            "final": run["final"]["valid_rmse_raw"] if run else None,
            "last20": run["last20"]["valid_rmse_raw"] if run else None,
            "gpu_hours": run["gpu_hours"] if run else None,
            "batch_order_sha256": run["batch_order_sha256"] if run else None,
            "seed0_arm": seed0["arm"] if seed0 else None,
            "seed0_best": seed0["best"] if seed0 else None,
            "seed0_final": seed0["final"] if seed0 else None,
            "seed0_last20": seed0["last20"] if seed0 else None,
        }
        main_table.append(row)

    comparisons = {}
    for cand, ref, label in COMPARISONS:
        if runs[cand] is None or runs[ref] is None:
            comparisons[f"{cand} vs {ref}"] = {
                "label": label, "status": "skipped",
                "reason": f"missing completed arm {cand if runs[cand] is None else ref}",
            }
            continue
        boot = paired_bootstrap(cand, ref)
        cf, rf = runs[cand], runs[ref]
        d_final = cf["final"]["valid_rmse_raw"] - rf["final"]["valid_rmse_raw"]
        d_last20 = cf["last20"]["valid_rmse_raw"] - rf["last20"]["valid_rmse_raw"]
        d_best = cf["best"]["valid_rmse_raw"] - rf["best"]["valid_rmse_raw"]
        comparisons[f"{cand} vs {ref}"] = {
            "label": label, "status": "completed",
            "delta_final": d_final, "delta_last20": d_last20, "delta_best": d_best,
            "bootstrap": boot,
            "within_020": bool(d_final <= C.TOLERANCE and d_last20 <= C.TOLERANCE),
            "ci_excludes_zero": bool(boot["ci_low"] > 0 or boot["ci_high"] < 0),
        }

    flags: dict[str, Any] = {"completed_arms": completed}
    # Stage A gates
    clean, raw = runs["CLEAN-s1"], runs["RAW-s1"]
    if clean is not None:
        strong = bool(clean["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX
                      and clean["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX)
        within_history_020 = bool(clean["final"]["valid_rmse_raw"] <= 0.585739
                                  and clean["last20"]["valid_rmse_raw"] <= 0.584007)
        flags["stage_a"] = {
            "clean_final": clean["final"]["valid_rmse_raw"],
            "clean_last20": clean["last20"]["valid_rmse_raw"],
            "clean_best": clean["best"]["valid_rmse_raw"],
            "strong_clean_flag": ("STRONG_CLEAN_REPLICATED" if strong
                                  else "STRONG_CLEAN_NOT_REPLICATED"),
            "strong_clean_replicated": strong,
            "clean_final_at_or_below_0.585739": bool(
                clean["final"]["valid_rmse_raw"] <= 0.585739),
            "clean_last20_at_or_below_0.584007": bool(
                clean["last20"]["valid_rmse_raw"] <= 0.584007),
            "clean_within_history_plus_020": within_history_020,
        }
        if raw is not None:
            gap_final = raw["final"]["valid_rmse_raw"] - clean["final"]["valid_rmse_raw"]
            gap_last20 = raw["last20"]["valid_rmse_raw"] - clean["last20"]["valid_rmse_raw"]
            gap = bool(gap_final >= 0.030 and gap_last20 >= 0.030)
            flags["stage_a"].update({
                "raw_final": raw["final"]["valid_rmse_raw"],
                "raw_last20": raw["last20"]["valid_rmse_raw"],
                "raw_gap_final": gap_final,
                "raw_gap_last20": gap_last20,
                "raw_gap_flag": ("RAW_GAP_REPLICATED" if gap
                                 else "RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE"),
                "raw_gap_replicated": gap,
                "trigger_clean_v": strong,
                "trigger_local": bool(strong and gap),
            })
    # Stage B1
    cv = runs["CLEAN-V-s1"]
    if cv is not None and clean is not None:
        d_final = cv["final"]["valid_rmse_raw"] - clean["final"]["valid_rmse_raw"]
        d_last20 = cv["last20"]["valid_rmse_raw"] - clean["last20"]["valid_rmse_raw"]
        within = bool(d_final <= C.TOLERANCE and d_last20 <= C.TOLERANCE)
        cv_strong = bool(cv["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX
                         and cv["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX)
        flags["stage_b1"] = {
            "delta_final_vs_clean": d_final,
            "delta_last20_vs_clean": d_last20,
            "flag": "MOMENT_READER_WITHIN_MARGIN" if within else "MOMENT_READER_OUTSIDE_MARGIN",
            "within_margin": within,
            "at_strong_coordinates": cv_strong,
            "readout_conclusion": (
                "simple second-moment readout is a viable direction (within margin and strong)"
                if within and cv_strong else
                "deleting Q still shows a cost or misses the strong coordinates; reported as observed"),
        }
    # Stage B2
    loc = runs["LOCAL-s1"]
    if loc is not None and clean is not None:
        d_final = loc["final"]["valid_rmse_raw"] - clean["final"]["valid_rmse_raw"]
        d_last20 = loc["last20"]["valid_rmse_raw"] - clean["last20"]["valid_rmse_raw"]
        within = bool(d_final <= C.TOLERANCE and d_last20 <= C.TOLERANCE)
        loc_strong = bool(loc["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX
                          and loc["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX)
        block = {
            "delta_final_vs_clean": d_final,
            "delta_last20_vs_clean": d_last20,
            "flag": "LOCAL_COMPUTATION_WITHIN_MARGIN" if within else "RESIDUAL_GAP_REMAINS",
            "within_margin": within,
            "at_strong_coordinates": loc_strong,
        }
        if raw is not None:
            block["delta_final_vs_raw"] = (loc["final"]["valid_rmse_raw"]
                                           - raw["final"]["valid_rmse_raw"])
            block["delta_last20_vs_raw"] = (loc["last20"]["valid_rmse_raw"]
                                            - raw["last20"]["valid_rmse_raw"])
            denom_final = raw["final"]["valid_rmse_raw"] - clean["final"]["valid_rmse_raw"]
            denom_last20 = raw["last20"]["valid_rmse_raw"] - clean["last20"]["valid_rmse_raw"]
            gate = flags.get("stage_a", {}).get("raw_gap_replicated", False)
            block["eta_final"] = ((raw["final"]["valid_rmse_raw"]
                                   - loc["final"]["valid_rmse_raw"]) / denom_final
                                  if gate and denom_final > 0 else None)
            block["eta_last20"] = ((raw["last20"]["valid_rmse_raw"]
                                    - loc["last20"]["valid_rmse_raw"]) / denom_last20
                                   if gate and denom_last20 > 0 else None)
            block["eta_note"] = ("descriptive recovery fraction, not an information or "
                                 "causal share; not clipped")
        flags["stage_b2"] = block
    # Stage C
    ns = runs["INHERITED-NS-s1"]
    if ns is not None and clean is not None:
        d_final = ns["final"]["valid_rmse_raw"] - clean["final"]["valid_rmse_raw"]
        d_last20 = ns["last20"]["valid_rmse_raw"] - clean["last20"]["valid_rmse_raw"]
        flags["stage_c_inherited_ns"] = {
            "delta_final_vs_clean": d_final,
            "delta_last20_vs_clean": d_last20,
            "flag": ("STEREO_DELETION_COST" if (d_final > C.TOLERANCE or d_last20 > C.TOLERANCE)
                     else "STEREO_DELETION_WITHIN_MARGIN"),
            "at_strong_coordinates": bool(
                ns["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX
                and ns["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX),
        }
        if loc is not None:
            flags["stage_c_inherited_ns"]["delta_final_vs_local"] = (
                ns["final"]["valid_rmse_raw"] - loc["final"]["valid_rmse_raw"])
            flags["stage_c_inherited_ns"]["delta_last20_vs_local"] = (
                ns["last20"]["valid_rmse_raw"] - loc["last20"]["valid_rmse_raw"])
    r3 = runs["RAW-R3-s1"]
    if r3 is not None:
        block = {
            "final": r3["final"]["valid_rmse_raw"],
            "last20": r3["last20"]["valid_rmse_raw"],
            "best": r3["best"]["valid_rmse_raw"],
            "at_strong_coordinates": bool(
                r3["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX
                and r3["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX),
        }
        if clean is not None:
            d_final = r3["final"]["valid_rmse_raw"] - clean["final"]["valid_rmse_raw"]
            d_last20 = r3["last20"]["valid_rmse_raw"] - clean["last20"]["valid_rmse_raw"]
            block.update({
                "delta_final_vs_clean": d_final,
                "delta_last20_vs_clean": d_last20,
                "flag": ("RAW_EXPANDED_SCOPE_WITHIN_MARGIN"
                         if (d_final <= C.TOLERANCE and d_last20 <= C.TOLERANCE)
                         else "RAW_EXPANDED_SCOPE_NOT_WITHIN_MARGIN"),
            })
        if raw is not None:
            block["delta_final_vs_raw"] = (r3["final"]["valid_rmse_raw"]
                                           - raw["final"]["valid_rmse_raw"])
            block["delta_last20_vs_raw"] = (r3["last20"]["valid_rmse_raw"]
                                            - raw["last20"]["valid_rmse_raw"])
        flags["stage_c_raw_r3"] = block
    # skips
    flags["skipped"] = {arm: _skipped_reason(arm, flags) for arm in C.ARMS
                        if runs[arm] is None}
    # fixed interpretation case (protocol section 13)
    decision: dict[str, Any] = {"case": None, "reading": None}
    a = flags.get("stage_a", {})
    if a and not a.get("strong_clean_replicated"):
        decision = {
            "case": "A", "flag": "STRONG_CLEAN_NOT_REPLICATED",
            "reading": ("the historical 0.5657-level CLEAN performance is not established; "
                        "formal training stops and the 0.0761 RAW gap is not pursued"),
        }
    elif a and a.get("strong_clean_replicated") and not a.get("raw_gap_replicated"):
        decision = {
            "case": "B", "flag": "RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE",
            "reading": ("CLEAN reaches strong coordinates on the second seed while the large "
                        "RAW loss does not repeat; CLEAN-V may complete and the input-scope "
                        "diagnosis stops"),
        }
    elif a and a.get("raw_gap_replicated"):
        b2 = flags.get("stage_b2")
        if b2 is None:
            decision = {"case": "C-pending", "flag": "LOCAL_NOT_RUN"}
        elif b2.get("within_margin") and b2.get("at_strong_coordinates"):
            decision = {"case": "C", "flag": b2["flag"]}
        elif b2.get("within_margin"):
            decision = {"case": "C-weak", "flag": b2["flag"]}
        else:
            decision = {"case": "D/E-pending", "flag": b2["flag"]}
    flags["decision"] = decision
    # costs
    formal_seconds = float(sum((r["seconds_total"] for r in runs.values() if r), 0.0))
    timing = {}
    for arm in C.ARMS:
        path = C.ANALYSIS / f"timing_{arm.replace('-', '_')}.json"
        if path.is_file():
            timing[arm] = C.read_json(path)
    flags["cost"] = {
        "formal_seconds": formal_seconds,
        "formal_gpu_hours": formal_seconds / 3600.0,
        "per_arm_gpu_hours": {arm: (runs[arm]["gpu_hours"] if runs[arm] else None)
                              for arm in C.ARMS},
        "timing_precheck_extrapolated_gpu_hours": {
            arm: timing[arm]["extrapolated_training_gpu_hours"]
            for arm in timing},
        "timing_precheck_reports": {arm: str((C.ANALYSIS / f"timing_{arm.replace('-', '_')}.json").relative_to(C.ROUND))
                                    for arm in timing},
        "budget_target_gpu_hours": C.BUDGET["total_target_gpu_hours"],
        "budget_hard_gpu_hours": C.BUDGET["total_hard_gpu_hours"],
    }
    # seed0 / seed1 comparison
    seed_rows = []
    for arm in ("CLEAN-s1", "RAW-s1"):
        run = runs[arm]
        if run is None:
            continue
        seed0 = C.SEED0_ARMS[arm]
        seed_rows.append({
            "arm": arm, "seed0_arm": seed0["arm"],
            "seed0_final": seed0["final"], "seed1_final": run["final"]["valid_rmse_raw"],
            "seed0_last20": seed0["last20"], "seed1_last20": run["last20"]["valid_rmse_raw"],
            "seed0_best": seed0["best"], "seed1_best": run["best"]["valid_rmse_raw"],
        })
    if runs["CLEAN-s1"] and runs["RAW-s1"]:
        flags["seed_gap"] = {
            f"seed0_{k}": v for k, v in {
                "clean_final": C.SEED0_ARMS["CLEAN-s1"]["final"],
                "raw_final": C.SEED0_ARMS["RAW-s1"]["final"],
                "raw_minus_clean_final": (C.SEED0_ARMS["RAW-s1"]["final"]
                                          - C.SEED0_ARMS["CLEAN-s1"]["final"]),
                "clean_last20": C.SEED0_ARMS["CLEAN-s1"]["last20"],
                "raw_last20": C.SEED0_ARMS["RAW-s1"]["last20"],
                "raw_minus_clean_last20": (C.SEED0_ARMS["RAW-s1"]["last20"]
                                           - C.SEED0_ARMS["CLEAN-s1"]["last20"]),
            }.items()
        } | {
            "seed1_clean_final": runs["CLEAN-s1"]["final"]["valid_rmse_raw"],
            "seed1_raw_final": runs["RAW-s1"]["final"]["valid_rmse_raw"],
            "seed1_raw_minus_clean_final": (runs["RAW-s1"]["final"]["valid_rmse_raw"]
                                            - runs["CLEAN-s1"]["final"]["valid_rmse_raw"]),
            "seed1_clean_last20": runs["CLEAN-s1"]["last20"]["valid_rmse_raw"],
            "seed1_raw_last20": runs["RAW-s1"]["last20"]["valid_rmse_raw"],
            "seed1_raw_minus_clean_last20": (runs["RAW-s1"]["last20"]["valid_rmse_raw"]
                                             - runs["CLEAN-s1"]["last20"]["valid_rmse_raw"]),
        }

    payload = {
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "test_accessed": False,
        "seed": C.SEED,
        "protocol": C.PROTOCOL_ID,
        "main_table": main_table,
        "comparisons": comparisons,
        "seed_comparison": seed_rows,
        "flags": flags,
        "completed_arms": completed,
    }
    C.write_json(C.ANALYSIS / "metrics.json", payload)
    _write_csv(C.ANALYSIS / "main_metrics.csv", main_table)
    _write_csv(C.ANALYSIS / "comparisons.csv", [
        {"comparison": key,
         "status": value.get("status"),
         "delta_final": value.get("delta_final"),
         "delta_last20": value.get("delta_last20"),
         "delta_best": value.get("delta_best"),
         "ci_low": value.get("bootstrap", {}).get("ci_low"),
         "ci_high": value.get("bootstrap", {}).get("ci_high"),
         "p_delta_gt_0": value.get("bootstrap", {}).get("p_delta_gt_0"),
         "within_020": value.get("within_020"),
         "reason": value.get("reason")}
        for key, value in comparisons.items()])
    _write_csv(C.ANALYSIS / "seed_comparison.csv", seed_rows)
    _plot_curves(runs)
    C.log(f"analysis: {len(completed)} completed arms; flags "
          f"{flags.get('stage_a', {}).get('strong_clean_flag')} / "
          f"{flags.get('stage_a', {}).get('raw_gap_flag')}")
    return payload


def _plot_curves(runs: Mapping[str, Any]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        C.log(f"curve plot skipped: {exc}")
        return
    curves = {}
    for arm in C.ARMS:
        if runs.get(arm) is None:
            continue
        traj = _trajectory(arm)
        if traj is None:
            continue
        curves[arm] = traj["curves"]
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for arm, rows in curves.items():
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["train_rmse_raw"] for r in rows], label=arm, lw=1)
        axes[1].plot(epochs, [r["valid_rmse_raw"] for r in rows], label=arm, lw=1)
    axes[0].set_title("Train raw RMSE")
    axes[1].set_title("Valid raw RMSE")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[1].axhline(C.STRONG_FINAL_MAX, color="k", ls="--", lw=0.8,
                    label="strong Final coordinate")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(C.ANALYSIS / "training_curves.png", dpi=140)
    plt.close(fig)
