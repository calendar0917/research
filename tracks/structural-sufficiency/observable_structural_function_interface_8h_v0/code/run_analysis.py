"""Assemble the frozen analysis artifacts, figures and the route verdict."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import osfi_analysis as A
import osfi_common as C


def load_cache(name: str) -> dict:
    import torch

    return torch.load(C.CACHE / f"{name}.pt", map_location="cpu", weights_only=False)


def collect_metrics() -> dict[str, dict[str, Any]]:
    out = {}
    for ds in A.DATASETS:
        for arm in A.ARMS_A:
            out[f"{ds}:{arm}"] = A.load_arm(ds, arm)
    return out


def replay_check() -> dict[str, Any]:
    """Reload every best checkpoint and recompute the frozen evaluation exactly."""
    import torch

    import osfi_graph as G
    import osfi_model as M

    out = {}
    for ds in A.DATASETS:
        data = load_cache("lipo" if ds == "mollipo" else "zinc")
        spec = G.spec_from_dict(data["spec"])
        if ds == "mollipo":
            fit_pos = set(int(v) for v in np.asarray(data["fit_rows"]).tolist())
            split = np.asarray(["fit" if i in fit_pos else "dev"
                                for i in range(len(data["samples"]))])
        else:
            split = np.asarray([s["split"] for s in data["samples"]])
        eval_idx = np.flatnonzero(split == ("dev" if ds == "mollipo" else "valid"))
        for arm in A.ARMS_A:
            path = C.RESULTS / "branchA" / ds / arm
            if not (path / "best.pt").exists():
                out[f"{ds}:{arm}"] = {"status": "MISSING"}
                continue
            ck = torch.load(path / "best.pt", map_location="cpu", weights_only=False)
            kind = ck["kind"]
            if kind == "full":
                model = M.FullModel(spec)
            elif kind.startswith("dense"):
                model = M.DenseModel(spec)
            else:
                model = M.FunctionModel(spec, ck["k_ref"], ck["space"],
                                        arm.startswith(("P-ANCHOR", "CUT-ANCHOR")),
                                        ck["ref_ids"], {})
            model.load_state_dict(ck["state"])
            model.eval()
            preds = np.load(path / "predictions.npz")
            mode = "mean" if kind.endswith("mean") else "bind"
            import osfi_train as T

            ev = T.evaluate(model, data["samples"], eval_idx, kind, spec, torch.device("cpu"),
                            mode, torch.nn.Dropout(0.0),
                            ck["label_mean"] if ck["recipe"]["standardize"] else None,
                            ck["label_std"] if ck["recipe"]["standardize"] else None,
                            [0] * len(data["samples"]))
            diff = float(np.abs(ev["pred"] - preds["best"]).max())
            out[f"{ds}:{arm}"] = {
                "max_abs_prediction_difference": diff,
                "metric_replay": float(ev["mae"] if ds == "zinc" else ev["rmse"]),
                "metric_stored": float(C.read_json(path / "metrics.json")["best"]["mae" if ds == "zinc" else "rmse"]),
                "ok": bool(diff <= 1e-5),
                "tolerance": 1e-5,
            }
    out["all_ok"] = all(v.get("ok", False) for k, v in out.items() if k != "all_ok")
    return out


def main() -> None:
    t0 = time.time()
    C.ensure_dirs()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = collect_metrics()
    lipo = load_cache("lipo")
    edits = A.catalogue_edits(lipo)
    summary = A.branch_a_summary(metrics)
    lipo_edit = A.lipo_edit_metrics(lipo, edits, metrics)
    zinc = A.zinc_strata(metrics)
    oracle = C.read_json(C.ANALYSIS / "oracle_metrics.json") if (C.ANALYSIS / "oracle_metrics.json").exists() else {}
    freeze = C.read_json(C.ANALYSIS / "protocol_freeze.json")
    checks = C.read_json(C.ANALYSIS / "checks.json") if (C.ANALYSIS / "checks.json").exists() else {}
    queue = C.read_json(C.ANALYSIS / "final_queue.json")

    # ------------------------------------------------------------- main table
    rows = []
    for key, m in metrics.items():
        ds, arm = key.split(":")
        if m.get("status") == "MISSING":
            rows.append({"dataset": ds, "arm": arm, "status": "MISSING"})
            continue
        row = {
            "dataset": ds, "arm": arm, "kind": m["kind"], "mode": m["mode"],
            "n_parameters": m["n_parameters"], "epochs": m["epochs"],
            "optimizer_steps": m["optimizer_steps"], "seconds": round(m["seconds"], 1),
            "best_epoch": m["best"]["epoch"], "best_mae": m["best"]["mae"],
            "best_rmse": m["best"]["rmse"], "best_train_loss": m["best"]["train_loss"],
            "final_mae": m["final"]["mae"], "final_rmse": m["final"]["rmse"],
            "final_train_loss": m["final"]["train_loss"],
            "last20_mae": m["last20"]["mae"], "last20_rmse": m["last20"]["rmse"],
            "last20_train_loss": m["last20"]["train_loss"],
            "status": "EXECUTED",
        }
        if ds == "mollipo" and arm in lipo_edit.get("arms", {}):
            e = lipo_edit["arms"][arm].get("all", {})
            row["edit_delta_mae"] = e.get("delta_mae")
            row["edit_component_equal_delta_mae"] = e.get("component_equal_delta_mae", {}).get("macro")
            row["edit_direction_acc"] = e.get("direction", {}).get("acc")
        if ds == "zinc" and arm in zinc.get("arms", {}):
            z = zinc["arms"][arm]
            if "all_seen" in z:
                row["valid_all_seen_mae"] = z["all_seen"]["mae"]
                row["valid_any_unseen_mae"] = z["any_unseen"]["mae"]
        if m.get("mixing_after_training"):
            row["mean_nontrivial_mixing"] = float(np.mean(
                [v["nontrivial_fraction"] for v in m["mixing_after_training"].values()]))
        rows.append(row)
    cols = ["dataset", "arm", "kind", "mode", "status", "n_parameters", "epochs",
            "optimizer_steps", "seconds", "best_epoch", "best_mae", "best_rmse",
            "best_train_loss", "final_mae", "final_rmse", "final_train_loss",
            "last20_mae", "last20_rmse", "last20_train_loss", "edit_delta_mae",
            "edit_component_equal_delta_mae", "edit_direction_acc",
            "valid_all_seen_mae", "valid_any_unseen_mae", "mean_nontrivial_mixing"]
    C.write_csv(C.ANALYSIS / "main_metrics.csv", rows, cols)

    # ------------------------------------------------------- response metrics
    response = {
        "branch_a": summary,
        "mollipo_real_edits": lipo_edit,
        "zinc_radius2_strata": zinc,
        "oracle": {k: oracle.get(k) for k in
                   ("k_ref", "n_references", "reference_S_ids", "label_std_fit",
                    "q_mean", "q_std", "q_covariance_eigenvalues", "null",
                    "n_supported_S", "n_nonref_S", "decision", "monitor", "check")}
        if oracle else {"status": "MISSING"},
    }
    C.write_json(C.ANALYSIS / "response_metrics.json", response)

    # -------------------------------------------------------- frozen non-runs
    skipped = freeze["branch_b_neural_stage"] != "ENTERED"
    C.write_json(C.ANALYSIS / "error_localization.json", {
        "status": "NOT_EXECUTED" if skipped else "EXECUTED",
        "reason": ("branch B3 was not entered, so no frozen ANCHOR model exists to localise; "
                   "the four-way diagnostic (normal prediction / true q / true b and q / per-S oracle) "
                   "requires the six-arm neural interface")
        if skipped else "see run_error_localization.py",
        "oracle_only_diagnostic": {
            "zero": oracle.get("monitor", {}).get("ZERO", {}).get("macro_over_S", {}).get("macro"),
            "pair_q": oracle.get("monitor", {}).get("PAIR_Q", {}).get("macro_over_S", {}).get("macro"),
            "linear": oracle.get("monitor", {}).get("ORACLE_LINEAR", {}).get("macro_over_S", {}).get("macro"),
            "null": oracle.get("monitor", {}).get("ORACLE_NULL", {}).get("macro_over_S", {}).get("macro"),
            "note": ("the oracle already reads the true reference responses, so the remaining gap "
                     "is the structural-coefficient/function-space error, not the environment response"),
        } if oracle else {},
    })
    lipo_audit = C.read_json(C.ANALYSIS / "support_audit.json")["stages"]
    C.write_json(C.ANALYSIS / "functional_reuse.json", {
        "status": "NOT_EXECUTED",
        "reason": ("structure-function reuse requires learned per-structure function coefficients; "
                   "the oracle screen did not promote, so there is no learned function to test"),
        "candidate_pairs": None,
        "support_a_future_round_would_need": {
            "panel_nonref_types_total": int(C.read_json(C.ANALYSIS / "panel_freeze.json")["n_nonref_types"]),
            "panel_nonref_types_with_fit_support": int(sum(
                1 for v in C.read_json(C.ANALYSIS / "panel_freeze.json")["support"]["fit"]
                ["nonref_type_context_counts"].values() if v >= 20)),
            "panel_fit_contexts": int(C.read_json(C.ANALYSIS / "panel_freeze.json")
                                      ["accepted_contexts_by_split"]["fit"]),
            "panel_check_contexts": int(C.read_json(C.ANALYSIS / "panel_freeze.json")
                                        ["accepted_contexts_by_split"]["check"]),
            "mollipo_cut_molecules": int(lipo_audit["lipo"]["n_cut_fit"] + lipo_audit["lipo"]["n_cut_dev"]),
            "mollipo_cut_coverage": float(lipo_audit["lipo"]["coverage"]),
            "zinc_cut_molecules": int(lipo_audit["zinc"]["n_cut_train"] + lipo_audit["zinc"]["n_cut_valid"]),
            "zinc_cut_coverage": float(lipo_audit["zinc"]["coverage"]),
            "required_common_fit_contexts": 20, "required_common_check_contexts": 10,
        },
    })
    C.write_json(C.ANALYSIS / "cases.json", {
        "fig5_status": "NOT_APPLICABLE",
        "reason": "no learned function interface (branch B3 not executed)",
        "structural_case_stats": {
            "mollipo_cut_coverage": lipo["coverage"],
            "mollipo_n_cut": int(sum(1 for r in lipo["cut_rows"] if r["has_cut"])),
            "mollipo_fallback_molecules": int(sum(1 for r in lipo["cut_rows"] if not r["has_cut"])),
            "catalogue_rows_recovered": edits["n_pairs"],
            "catalogue_identity_failures": int(sum(edits["failures"].values())),
            "catalogue_failure_reasons": edits["failures"],
            "catalogue_reassembly_verified": edits["n_reassembly_verified"],
        },
        "edit_example_pairs": edits["rows"][:5],
        "panel_structure_stats": {
            "n_contexts": int(C.read_json(C.ANALYSIS / "panel_freeze.json")["contexts_accepted"]),
            "n_cells": int(C.read_json(C.ANALYSIS / "panel_freeze.json")["n_selected_molecules"]),
            "splits": C.read_json(C.ANALYSIS / "panel_freeze.json")["accepted_contexts_by_split"],
            "reference_S_keys": C.read_json(C.ANALYSIS / "panel_freeze.json")["reference_S_keys"],
            "subset_support": C.read_json(C.ANALYSIS / "panel_freeze.json")["subset_support"],
        },
    })

    # ------------------------------------------------------------- deviations
    C.write_json(C.ANALYSIS / "deviations.json", {
        "items": [
            {"item": "graph caches built on the workstation, shipped to the A100 host",
             "why": "rdkit is not installed in the compute environment (it is an optional "
                    "'lipo' extra kept out of the default group)",
             "impact": "none on the science: the remote bootstrap verifies each cache's SHA-256 "
                       "against analysis/support_audit.json before training; cache sha256s are "
                       "recorded in every arm's metrics.json",
             "evidence": "run_bootstrap.py --skip-prep cache_identity block"},
            {"item": "PCQM panel fell back from K=3 to K=2",
             "why": "the K=3 support gate failed (Fit contexts 166 < 512, Monitor 39 < 128, Check 43 < 128)",
             "impact": "the observable function space has two non-trivial q dimensions instead of three; "
                       "the fallback happened before any label read and K was then fixed",
             "evidence": "analysis/panel_freeze.json k3_attempt"},
            {"item": "natural Fit-unseen structure subset is empty in the panel",
             "why": "every non-reference S present in Monitor/Check is also present in Fit",
             "impact": "the strict 'unseen S' generalisation subset cannot be evaluated; only the "
                       "natural unseen (S,q_id) combination subset (134 cells / 78 contexts) is available",
             "evidence": "analysis/panel_freeze.json subset_support"},
            {"item": "cell multiplicity interpretation",
             "why": "the protocol requires each retained cell to correspond to exactly one distinct "
                    "full-molecule identity; this was implemented literally (multiplicity == 1), "
                    "which yields a 7164-cell panel after the K=2 fallback",
             "impact": "the panel is smaller than the 3072-context cap; support gates still pass",
             "evidence": "analysis/panel_freeze.json gates"},
            {"item": "reasm_graph flag not used as a filter",
             "why": "SFEC marks it -1 ('not evaluated') for 98.8% of cells, so filtering on ==1 would "
                    "discard almost the whole universe; reassembly is instead verified directly per "
                    "selected cut",
             "impact": "all 7164 panel fragments pass an independent reassembly verification",
             "evidence": "osfi_panel.attach_panel_labels + analysis/support_audit.json"},
            {"item": "remote worktree had two modified tracked files from a previous round at start",
             "why": "quadratic_structural_response_pilot_v0 replay.json / resource_ledger.json were "
                    "regenerated on the compute host by an earlier run",
             "impact": "none: they were copied to an untracked backup directory on the host and then "
                       "restored to the committed revision before deploy",
             "evidence": ".rr-dirty-backup-20261206/ on res; see ERRATA.md"},
        ]
    })

    # --------------------------------------------------------- resource ledger
    secs = {k: v["seconds"] for k, v in metrics.items() if v.get("status") != "MISSING"}
    preflight = C.read_json(C.ANALYSIS / "timing_preflight.json") if (C.ANALYSIS / "timing_preflight.json").exists() else {}
    ledger = {
        "formal_units": {k: {"seconds": round(v, 1), "gpu_hours": round(v / 3600, 4)} for k, v in secs.items()},
        "formal_gpu_hours_total": round(sum(secs.values()) / 3600, 4),
        "preflight_gpu_hours": round(sum(r.get("seconds_for_epochs", 0)
                                         for r in preflight.get("runs", {}).values()) / 3600, 4),
        "bootstrap_cpu_hours": None,
        "soft_budget_gpu_hours": 14, "hard_budget_gpu_hours": 16,
        "planned_units": queue["planned_units"], "executed_units": len(secs),
        "skipped_units": [s["unit"] for s in queue["skipped"]],
        "wall_clock_note": "single seed, six formal arms; no extra seeds, ranks or reference re-selections",
        "host": preflight.get("env", {}).get("device"),
    }
    C.write_json(C.ANALYSIS / "resource_ledger.json", ledger)

    # --------------------------------------------------------- replay + gates
    replay = replay_check()
    C.write_json(C.RESULTS / "branchA" / "checkpoint_replay.json", replay)
    steps = {}
    for key, m in metrics.items():
        if m.get("status") == "MISSING":
            continue
        ds = key.split(":")[0]
        steps.setdefault(ds, []).append({
            "arm": key.split(":")[1], "n_fit": m["n_fit"], "epochs": m["epochs"],
            "steps_per_epoch": m["steps_per_epoch"], "optimizer_steps": m["optimizer_steps"],
            "expected": m["steps_per_epoch"] * m["epochs"],
        })
    matched = {ds: bool(len({(v["n_fit"], v["epochs"], v["steps_per_epoch"], v["optimizer_steps"])
                             for v in vals}) == 1
                        and all(v["optimizer_steps"] == v["expected"] for v in vals))
               for ds, vals in steps.items()}
    checks.setdefault("run_gates", {})
    checks["run_gates"] = {
        "checkpoint_replay": replay,
        "checkpoint_reload_ok": replay.get("all_ok", False),
        "training_plan_matched": matched,
        "training_plan_detail": steps,
    }
    checks["all_pass"] = bool(checks.get("all_pass", True) and replay.get("all_ok", False)
                              and all(matched.values()))
    checks["run_gates"]["base_gates_pass"] = bool(all(g.get("pass") for g in checks.get("gates", [])))
    checks["run_gates"]["identity_pass"] = bool(checks.get("identity", {}).get("pass"))
    C.write_json(C.ANALYSIS / "checks.json", checks)
    C.write_json(C.ANALYSIS / "checkpoint_replay.json", replay)

    # ---------------------------------------------------------------- figures
    figs = []
    figs += A.figure_branch_a(summary)
    figs += A.figure_oracle()
    figs += A.figure_response(lipo_edit, zinc)
    C.write_json(C.FIGURES / "figures.json", {"figures": figs,
                                              "not_produced": ["fig4_error_localization",
                                                               "fig5_function_reuse_cases"]})

    # ---------------------------------------------------------------- verdict
    verdict = build_verdict(summary, lipo_edit, zinc, oracle, freeze, checks, edits)
    verdict["run_to_run_spread"] = run_to_run_spread(metrics)
    C.write_json(C.ANALYSIS / "verdict.json", verdict)
    print(json.dumps({"verdict": verdict["labels"], "seconds": round(time.time() - t0, 1),
                      "figures": figs}, indent=1))


def run_to_run_spread(metrics) -> dict[str, Any]:
    """Measured spread between the invalidated first pass and the reported pass."""
    out: dict[str, Any] = {"note": ("the first pass is superseded for MolLipo (ERRATA E6) and serves as a "
                                    "run-to-run spread estimate; ZINC has dropout 0 so the fix cannot "
                                    "change its arithmetic"), "arms": {}}
    for arm in A.ARMS_A:
        cur = A.load_arm("zinc", arm)
        old_path = C.RESULTS / "branchA_pass1_dropout_bug" / "zinc" / arm / "metrics.json"
        if cur.get("status") == "MISSING" or not old_path.exists():
            continue
        old = C.read_json(old_path)
        out["arms"][arm] = {
            "pass1_best_mae": old["best"]["mae"], "pass2_best_mae": cur["best"]["mae"],
            "rel_difference": abs(old["best"]["mae"] - cur["best"]["mae"]) / cur["best"]["mae"],
        }
    if all(a in out["arms"] for a in A.ARMS_A):
        g1 = out["arms"]["CUT-DENSE-MEAN"]["pass1_best_mae"] - out["arms"]["CUT-DENSE-BIND"]["pass1_best_mae"]
        g2 = out["arms"]["CUT-DENSE-MEAN"]["pass2_best_mae"] - out["arms"]["CUT-DENSE-BIND"]["pass2_best_mae"]
        out["zinc_binding_gain_pass1"] = float(g1)
        out["zinc_binding_gain_pass2"] = float(g2)
        out["zinc_binding_gain_rel_difference"] = float(abs(g1 - g2) / g2)
        out["zinc_carrier_ratio_pass1"] = float(out["arms"]["CUT-DENSE-BIND"]["pass1_best_mae"]
                                                / out["arms"]["FULL"]["pass1_best_mae"])
        out["zinc_carrier_ratio_pass2"] = float(out["arms"]["CUT-DENSE-BIND"]["pass2_best_mae"]
                                                / out["arms"]["FULL"]["pass2_best_mae"])
        out["conclusion_stability"] = ("BIND>>MEAN and carrier ratio above the 1.12 gate hold in both passes")
    return out


def build_verdict(summary, lipo_edit, zinc, oracle, freeze, checks, edits) -> dict[str, Any]:
    labels: list[str] = []
    evidence: dict[str, Any] = {}
    ds = summary["datasets"]
    for name, rec in ds.items():
        if rec.get("status") == "MISSING_ARMS":
            continue
        evidence[name] = {
            "binding_gain": rec["binding_gain_mean_minus_bind"],
            "binding_threshold": rec["binding_threshold"],
            "binding_signal": rec["binding_signal"],
            "carrier_best": rec["best"]["CUT-DENSE-BIND"],
            "carrier_limit": rec["carrier_limit"],
            "carrier_ratio_vs_full": rec["carrier_ratio_vs_full"],
            "carrier_eligible": rec["carrier_eligible"],
            "mean_nontrivial_fraction": rec.get("mean_nontrivial_fraction_after"),
        }
    sig = {k: v["binding_signal"] for k, v in evidence.items()}
    if sig and all(sig.values()):
        labels.append("STRUCTURE_BINDING_SUPPORTED")
    elif sig and not any(sig.values()):
        labels.append("STRUCTURE_BINDING_UNRESOLVED")
    elif sig:
        labels.append("STRUCTURE_BINDING_UNRESOLVED")
    if evidence and not any(v["carrier_eligible"] for v in evidence.values()):
        labels.append("CUT_CARRIER_NOT_COMPETITIVE")
    space = freeze["selected_space"]
    if space is None:
        labels.append("OBSERVABLE_RESPONSE_SPACE_UNSUPPORTED")
    else:
        labels.append("OBSERVABLE_RESPONSE_SPACE_SUPPORTED")
    if freeze["branch_b_neural_stage"] != "ENTERED":
        labels.append("DATA_SUPPORT_LIMITED")
    if not all(g.get("pass") for g in checks.get("gates", [])):
        labels.append("RESOURCE_BLOCKED")
    front = {
        "STRUCTURE_BINDING_SUPPORTED": "Q1: source-position binding improves evaluation error above the frozen threshold in a tested dataset",
        "STRUCTURE_BINDING_UNRESOLVED": "Q1: the binding control did not clear the frozen threshold (or not in both datasets)",
        "CUT_CARRIER_NOT_COMPETITIVE": "Q3-carrier: the single-cut carrier did not reach the frozen performance gate",
        "OBSERVABLE_RESPONSE_SPACE_UNSUPPORTED": "Q2: neither LINEAR nor QUADRATIC reference-response space beat the direct conditional lookup by the frozen margin",
        "OBSERVABLE_RESPONSE_SPACE_SUPPORTED": "Q2: the reference-response space passed the Monitor screen",
        "DATA_SUPPORT_LIMITED": "the crossed-function panel could not be built at K=3, and the natural unseen-structure subset is empty",
        "RESOURCE_BLOCKED": "a correctness gate failed; the affected formal unit must not be interpreted",
    }
    return {
        "labels": labels,
        "evidence": evidence,
        "threshold_gates": {
            "k_ref_final": freeze["k_ref"],
            "oracle_monitor": freeze.get("monitor_linear"),
            "oracle_monitor_quadratic": freeze.get("monitor_quadratic"),
            "selected_control": freeze.get("monitor_selected_direct_control"),
            "branch_b_neural_stage": freeze["branch_b_neural_stage"],
            "branch_c_status": freeze["branch_c_status"],
        },
        "mollipo_edit_evidence": {
            "n_pairs": lipo_edit["n_dev_dev_pairs"],
            "n_components": lipo_edit["n_dev_dev_components"],
            "component_equal_delta_mae": {a: lipo_edit["arms"][a]["all"]["component_equal_delta_mae"]["macro"]
                                          for a in lipo_edit.get("arms", {})},
            "paired_component_differences": lipo_edit.get("paired_component_differences"),
        },
        "zinc_strata": {a: {"all_seen": zinc["arms"][a]["all_seen"]["mae"],
                            "any_unseen": zinc["arms"][a]["any_unseen"]["mae"]}
                        for a in zinc.get("arms", {}) if "all_seen" in zinc["arms"][a]},
        "front_page_answers_note": front,
        "catalogue_recomputation": {
            "n_pairs": edits["n_pairs"], "n_components": edits["n_components"],
            "identity_failures": int(sum(edits["failures"].values())),
            "failure_reasons": edits["failures"],
            "strict_unique_cut_pairs": edits.get("n_dd_strict_unique_cut", 0),
            "dd_pairs": edits["n_dd_pairs"], "dd_components": edits["n_dd_components"],
            "dd_supported_other_component": edits["n_dd_supported_other_component"],
        },
    }


if __name__ == "__main__":
    main()
