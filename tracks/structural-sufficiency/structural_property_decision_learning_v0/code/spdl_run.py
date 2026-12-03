"""SPDL-v0 runner: checks -> formal fit -> Phase A -> Phase B -> decision.

    python spdl_run.py            # full round
    python spdl_run.py --stage b  # resume from Phase B with frozen predictions

Official Test is never loaded: the only data file opened is the physically isolated
Train/Valid cache.  Valid labels are read only after every prediction and every
certificate has been frozen (the prediction files are written before the evaluation
block runs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

import spdl_common as C
import spdl_analyze as A
import spdl_data as D
import spdl_lp as L
import spdl_models as M
import spdl_select as SEL
import spdl_synth as SYN

T0 = time.perf_counter()


def stage(name: str) -> float:
    t = time.perf_counter() - T0
    print(f"[stage] {name} at {t:.1f}s", flush=True)
    return t


def load_design() -> dict[str, Any]:
    z = np.load(C.DESIGN_CACHE, allow_pickle=False)
    X = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(z["X_shape"]))
    out = {k: z[k] for k in z.files}
    out["X"] = X
    return out


def test_isolation_audit() -> dict[str, Any]:
    """Static + dynamic evidence that no Test row can enter this round.

    The meaningful check is *which files the code can open*: every data-access
    expression in this round's code is extracted and must not mention a Test
    container, the OGB raw tree or a historic 4200-row artefact.  Documentation
    strings that name those paths as avoided are reported separately and do not
    count as access.
    """
    import re

    iso = C.read_json(C.ISOLATED_MANIFEST)
    code_files = sorted(p.name for p in C.CODE.glob("*.py"))
    access_re = re.compile(r"(?:np\.load|np\.loadtxt|torch\.load|open)\(\s*([^,\n)]{1,120})")
    forbidden = ("test_idx", "graph-label", "ogbg_mollipo/raw", "lipo_design_cf", "/test")
    accesses: list[dict[str, str]] = []
    for name in code_files:
        text = (C.CODE / name).read_text()
        for m in access_re.finditer(text):
            accesses.append({"file": name, "argument": m.group(1).strip()})
    bad_access = [a for a in accesses
                  if any(tok in a["argument"] for tok in forbidden)]
    doc_hits = {name: [tok for tok in forbidden if tok in (C.CODE / name).read_text()]
                for name in code_files}
    doc_hits = {k: v for k, v in doc_hits.items() if v}
    design = np.load(C.DESIGN_CACHE, allow_pickle=False)
    ok = (not bad_access
          and not iso.get("contains_test_rows")
          and not iso.get("contains_full_label_array")
          and not [m for m in iso["members"] if "test" in m.lower()]
          and int(design["X_shape"][0]) == 3780)
    return {
        "input_cache": C.rel(C.ISOLATED_CACHE),
        "input_sha256": C.sha256_file(C.ISOLATED_CACHE),
        "input_contains_test_rows": bool(iso.get("contains_test_rows")),
        "input_contains_full_label_array": bool(iso.get("contains_full_label_array")),
        "input_members_with_test": [m for m in iso["members"] if "test" in m.lower()],
        "rows_in_design_cache": int(design["X_shape"][0]),
        "rows_expected": 3780,
        "n_data_access_expressions": len(accesses),
        "data_access_expressions": accesses,
        "forbidden_access_expressions": bad_access,
        "documentation_path_mentions": doc_hits,
        "documentation_mention_note": ("string mentions are confined to prepare/audit records "
                                       "that list the avoided containers; no read expression "
                                       "references them"),
        "verdict": "PASS" if ok else "FAIL",
    }


def main(stages: str = "all") -> int:
    C.limit_threads()
    pd.set_option("display.width", 200)
    log: dict[str, Any] = {"round_id": C.ROUND_ID, "stages": {}, "git": C.git_state(),
                           "environment": C.environment(),
                           "config_sha256": C.sha256_file(C.FROZEN_JSON),
                           "code_sha256": {p.name: C.sha256_file(p)
                                           for p in sorted(C.CODE.glob("*.py"))}}
    log["stages"]["start"] = stage("start")

    # ---------------- synthetic controls ---------------------------------
    checks = SYN.run_all(C.SEED)
    print(f"[checks] S1-S5 all_pass={checks['all_pass']}", flush=True)
    log["stages"]["synthetic"] = stage("synthetic")

    design = load_design()
    X, y = design["X"], np.asarray(design["y"], dtype=np.float64)
    is_train = np.asarray(design["is_train"], dtype=bool)
    train_rows = np.flatnonzero(is_train)
    valid_rows = np.flatnonzero(~is_train)
    row_ids = np.asarray(design["row_ids"], dtype=np.int64)
    scaffolds = np.asarray(design["scaffolds"]).astype(str)

    if stages in ("all", "a"):
        res = SEL.select_and_refit(X, y, np.asarray(design["fit_rows"]), np.asarray(design["check_rows"]),
                                   train_rows, valid_rows,
                                   C.read_json(C.FROZEN_JSON)["fit_objective"]["lambda_grid"], log)
        log["stages"]["select_refit"] = stage("select_refit")
        ctx = res["ctx"]
        sel = res["selection"]
        meta = ctx.meta()
        meta["t"] = ctx.t.tolist()
        meta["kappa"] = ctx.kappa.tolist()

        # ---- freeze predictions (Valid labels are NOT used below this point yet)
        preds: dict[tuple, np.ndarray] = {}
        for arm in A.ARMS:
            for split in ("train", "valid"):
                for variant in ("mean", "root", "H"):
                    preds[(arm, split, variant)] = np.asarray(res["preds"][(arm, split)][variant])
        np.savez_compressed(
            C.ANALYSIS / "predictions.npz",
            row_ids=row_ids, is_train=is_train, y=y,
            **{f"{arm}_{split}_{variant}": preds[(arm, split, variant)]
               for arm in A.ARMS for split in ("train", "valid")
               for variant in ("mean", "root", "H")},
        )
        params: dict[str, Any] = {}
        for arm in ("R", "F", "V"):
            params[f"W_{arm}"] = np.asarray(res["models"][arm].w if arm == "R"
                                            else res["models"][arm].Wmat())
        np.savez_compressed(C.ANALYSIS / "model_params.npz", **params)
        import torch
        torch.save(res["models"]["M"].state_dict(), C.ANALYSIS / "model_mlp.pt")
        C.write_json(C.ANALYSIS / "model_info.json",
                     {"selection": sel, "fit_context": meta, "config": C.read_json(C.FROZEN_JSON)})
        frozen_stamp = stage("predictions_frozen")
        log["stages"]["predictions_frozen"] = frozen_stamp
        with open(C.ANALYSIS / "freeze_stamp.json", "w") as fh:
            json.dump({"frozen_at_seconds": frozen_stamp, "prediction_sha256":
                       C.sha256_file(C.ANALYSIS / "predictions.npz")}, fh, indent=2)

        # ---- Phase A (Valid labels are read here, after the freeze)
        ydict = {"train": y[train_rows], "valid": y[valid_rows]}
        pdict = {(arm, split, variant): np.asarray(res["preds"][(arm, split)][variant])
                 for arm in A.ARMS for split in ("train", "valid")
                 for variant in ("mean", "root")}
        # H for the direct arms is derived inside the analysis from their mean prediction
        for arm in ("F", "V"):
            for split in ("train", "valid"):
                pdict[(arm, split, "H")] = np.asarray(res["preds"][(arm, split)]["H"])
        pdict.update({(arm, split, "H"): np.zeros((0, 0)) for arm in ("R", "M")
                      for split in ("train", "valid")})
        main_m = A.main_metrics(pdict, ydict, meta)
        main_m.to_csv(C.ANALYSIS / "main_metrics.csv", index=False)
        thr = A.threshold_metrics(pdict, ydict, meta)
        thr.to_csv(C.ANALYSIS / "threshold_metrics.csv", index=False)
        support = {
            "n_oov_full_valid": np.asarray(design["n_oov_full"])[valid_rows],
            "min_full_support_valid": np.asarray(design["min_full_support"])[valid_rows],
            "n_oov_truncated_valid": np.asarray(design["n_oov_truncated"])[valid_rows],
            "n_oov_unseen_valid": np.asarray(design["n_oov_unseen"])[valid_rows],
        }
        sup = A.support_strata(support, ydict, pdict, meta)
        sup.to_csv(C.ANALYSIS / "support_metrics.csv", index=False)
        geo = A.decision_geometry(pdict, ydict, meta, {"valid": scaffolds[valid_rows]})
        boot = A.bootstraps(pdict, ydict, meta, row_ids[valid_rows], scaffolds[valid_rows])
        rank_cal = A.ranking_vs_calibration(thr, pdict, ydict, meta)
        C.write_json(C.ANALYSIS / "decision_geometry.json",
                     {"geometry": geo, "bootstrap": boot,
                      "ranking_vs_calibration": rank_cal,
                      "macro_auc": {split: {arm: A.macro_auc_by_arm(thr, split, arm)
                                            for arm in A.ARMS}
                                    for split in ("train", "valid")},
                      "support_composition": {
                          "valid_molecules_with_oov": int((support["n_oov_full_valid"] > 0).sum()),
                          "valid_n": int(valid_rows.size),
                          "oov_truncated_mean": float(support["n_oov_truncated_valid"].mean()),
                          "oov_unseen_mean": float(support["n_oov_unseen_valid"].mean()),
                      }})
        log["stages"]["phase_a"] = stage("phase_a")
    else:
        sel = C.read_json(C.ANALYSIS / "model_info.json")
        ctx = M.FitContext(X, y, train_rows, "official_train")
        meta = ctx.meta()
        meta["t"] = ctx.t.tolist()
        meta["kappa"] = ctx.kappa.tolist()
        z = np.load(C.ANALYSIS / "predictions.npz")
        pdict = {}
        for arm in A.ARMS:
            for split in ("train", "valid"):
                for variant in ("mean", "root"):
                    pdict[(arm, split, variant)] = z[f"{arm}_{split}_{variant}"]
        ydict = {"train": y[train_rows], "valid": y[valid_rows]}
        main_m = pd.read_csv(C.ANALYSIS / "main_metrics.csv")
        thr = pd.read_csv(C.ANALYSIS / "threshold_metrics.csv")
        sup = pd.read_csv(C.ANALYSIS / "support_metrics.csv")
        geo_boot = C.read_json(C.ANALYSIS / "decision_geometry.json")

    # ---------------- Phase B --------------------------------------------
    if stages in ("all", "b"):
        from spdl_models import apply_scaler
        scale = np.asarray(M.FitContext(X, y, train_rows, "train").scaler["scale"])
        Xs = sp.csr_matrix(apply_scaler(X, scale).todense())
        bstart = time.perf_counter()
        phase_b = L.run_phase_b(Xs[train_rows], y[train_rows], row_ids[train_rows],
                                scaffolds[train_rows], Xs[valid_rows], row_ids[valid_rows],
                                scaffolds[valid_rows],
                                max_seconds=float(C.read_json(C.FROZEN_JSON)["resources"]
                                                  ["phase_b_cap_minutes"]) * 60)
        log["stages"]["phase_b_lp"] = stage("phase_b_lp")
        # certificates are frozen here (written before any Valid label is used)
        C.write_json(C.ANALYSIS / "joint_certificates_frozen.json", phase_b)
        summary = L.summarise_phase_b(phase_b, y[valid_rows], row_ids[valid_rows],
                                      scaffolds[valid_rows])
        C.write_json(C.ANALYSIS / "joint_certificates.json",
                     {"thresholds": phase_b["thresholds"], "targets": phase_b["targets"],
                      "protocol": phase_b["protocol"], "solver": phase_b["solver"],
                      "planned": phase_b["planned"], "seconds": phase_b["seconds"],
                      "budget_exhausted": phase_b["budget_exhausted"],
                      "labels_read_after_certificate_freeze": True,
                      "summary": summary,
                      "certificate_records": [
                          {k: v for k, v in c.items() if k != "evidence"}
                          | {"n_evidence_graphs_listed": len(c.get("evidence", []))}
                          for c in phase_b["certificates"]]})
        log["stages"]["phase_b_eval"] = stage("phase_b_eval")
        gate_c = dict(summary["gate_C"])
        gate_c["completion"] = summary["completion"]
        gate_c["completion_note"] = (
            "C is reported as not established when fewer than the required evidence "
            "certificates are found; the attempted-vs-planned block is always disclosed.")
    else:
        jc = C.read_json(C.ANALYSIS / "joint_certificates.json")
        gate_c = jc["summary"]["gate_C"]
        summary = jc["summary"]

    # ---------------- decision -------------------------------------------
    mm = main_m.set_index(["arm", "split", "variant"])
    rmse = {(a, s): float(mm.loc[(a, s, "mean"), "rmse"]) for a in A.ARMS for s in ("train", "valid")}
    root_mae = {a: float(mm.loc[(a, "valid", "root"), "mae"]) for a in ("F", "V")}
    root_rmse = {a: float(mm.loc[(a, "valid", "root"), "rmse"]) for a in ("F", "V")}
    macro_auc = {a: float(thr[(thr.arm == a) & (thr.split == "valid") & (~thr.single_class)]
                          .auc.mean()) for a in A.ARMS}
    gate_p = {
        "v_minus_f_rmse_abs": rmse[("V", "valid")] - rmse[("F", "valid")],
        "v_minus_r_rmse_abs": rmse[("V", "valid")] - rmse[("R", "valid")],
        "v_minus_m_rmse_abs": rmse[("V", "valid")] - rmse[("M", "valid")],
        "v_minus_f_root_mae": root_mae["V"] - root_mae["F"],
        "v_minus_f_macro_auc": macro_auc["V"] - macro_auc["F"],
        "thresholds": {"v_minus_f_rmse": 0.03, "v_minus_r_rmse": 0.02,
                       "v_minus_m_rmse_max": 0.03, "v_minus_f_root_mae": 0.0,
                       "v_minus_f_macro_auc": 0.005},
    }
    gate_p["checks"] = {
        "c1_v_minus_f": bool(gate_p["v_minus_f_rmse_abs"] <= -0.03),
        "c2_v_minus_r": bool(gate_p["v_minus_r_rmse_abs"] <= -0.02),
        "c3_v_not_worse_than_m": bool(gate_p["v_minus_m_rmse_abs"] <= 0.03),
        "c4_root_mae": bool(gate_p["v_minus_f_root_mae"] < 0.0),
        "c5_macro_auc": bool(gate_p["v_minus_f_macro_auc"] >= 0.005),
    }
    gate_p["P"] = bool(all(gate_p["checks"].values()))
    convergence_ok = all(
        sel["arms"][arm]["selected_record"]["projected_gradient_inf"] < 1e-3
        and sel["refit"][arm]["projected_gradient_inf"] < 1e-3
        for arm in ("F", "V"))
    decision = {
        "gates": {"P": gate_p, "C": gate_c},
        "route": None,
        "core_analysis_valid": bool(checks["all_pass"] and convergence_ok
                                    and (summary.get("n_unsolved", 0) / max(1, summary["planned"])
                                         < 0.5)),
        "valid_rmse": {f"{a}": rmse[(a, "valid")] for a in A.ARMS},
        "train_rmse": {f"{a}": rmse[(a, "train")] for a in A.ARMS},
        "valid_root_rmse": root_rmse, "valid_root_mae": root_mae,
        "valid_macro_auc": macro_auc,
        "convergence_ok": bool(convergence_ok),
        "historic_reference": {"L_COMMON_s0": 0.629572, "L_COMMON_s1": 0.614750,
                              "GX_COMMON_FIXED_s0": 0.571187,
                              "note": "descriptive only; not a matched control in this round"},
        "gap_to_L_COMMON_seed0": rmse[("V", "valid")] - 0.629572,
    }
    if "summary" in dir():
        decision["phase_b"] = {
            "threshold_state": summary["completion"]["threshold_level_verdicts"],
            "m_t": {k: v.get("m_t") for k, v in
                    C.read_json(C.ANALYSIS / "joint_certificates.json")["thresholds"].items()},
            "R_t": {k: v.get("R_t") for k, v in
                    C.read_json(C.ANALYSIS / "joint_certificates.json")["thresholds"].items()},
            "n_evidence": summary["n_evidence"],
            "solved_fraction": summary["solved_fraction"],
        }
    if not decision["core_analysis_valid"]:
        decision["route"] = "INSUFFICIENT_OR_INVALID"
    elif gate_p["P"] and gate_c["C"]:
        decision["route"] = "PROPERTY_DECISION_MECHANISM_PROMISING"
    elif gate_p["P"]:
        decision["route"] = "PREDICTIVE_GAIN_WITHOUT_JOINT_EVIDENCE"
    elif gate_c["C"]:
        decision["route"] = "JOINT_EVIDENCE_WITHOUT_PREDICTIVE_GAIN"
    else:
        decision["route"] = "NO_SUPPORTED_DECISION_MECHANISM"
    C.write_json(C.ANALYSIS / "decision.json", decision)

    # ---------------- verification / compute / provenance -----------------
    verification = {
        "synthetic_controls_all_pass": checks["all_pass"],
        "synthetic_controls": {k: checks[k] for k in ("S1", "S2", "S3", "S4", "S5")},
        "test_isolation": test_isolation_audit(),
        "prepare": C.read_json(C.PREPARE_JSON),
        "optimisation": {arm: sel["arms"][arm]["scan"] for arm in ("F", "V")},
        "ridge_scan": sel["arms"]["R"],
        "mlp_selection": {k: v for k, v in sel["arms"]["M"].items() if k != "curve"},
        "refit": sel["refit"],
        "convergence_ok": bool(convergence_ok),
        "gradient_check_full": M.finite_difference_check(
            M.DecisionModel("V", X.shape[1], 1e-3), ctx, train_rows, n_probe=10)
        if stages in ("all", "a") else "see model_info.json",
    }
    if stages in ("all", "a"):
        ver = M.DecisionModel("V", X.shape[1], 1e-3)
        verification["gradient_check_full"] = {k: v for k, v in M.finite_difference_check(
            ver, ctx, train_rows, n_probe=10).items() if k != "probes"}
        verification["monotonicity_full"] = M.monotonicity_violations(
            np.asarray(res["preds"][("V", "valid")]["Hk"]))
        verification["monotonicity_full_F"] = M.monotonicity_violations(
            np.asarray(res["preds"][("F", "valid")]["Hk"]))
        rk = {a: np.asarray(res["preds"][(a, "valid")]["root_info"]) for a in ("F", "V")}
        verification["root_info"] = rk
        verification["root_clamp"] = {
            a: M.root_clamp_fraction(
                (np.asarray(res["preds"][(a, "valid")]["root"]) - ctx.mu) / ctx.sigma, ctx)
            for a in ("F", "V")}
    verification["holds"] = bool(
        verification["synthetic_controls_all_pass"]
        and verification["test_isolation"]["verdict"] == "PASS"
        and verification.get("gradient_check_full", {}).get("pass", True))
    C.write_json(C.ANALYSIS / "verification.json", verification)

    compute = {
        "device": "cpu", "gpu_used": False, "thread_cap": C.MAX_THREADS,
        "threads_available": int(__import__("os").cpu_count()),
        "wall_clock_seconds": round(time.perf_counter() - T0, 1),
        "wall_clock_target_seconds": 3600, "wall_clock_hard_cap_seconds": 5400,
        "stages": log["stages"],
        "per_model_fit_seconds": {
            "R": sel["refit"]["R"].get("seconds", 0.0),
            "F": sel["refit"]["F"]["seconds"],
            "V": sel["refit"]["V"]["seconds"],
            "M": sel["refit"]["M"]["seconds"],
        },
        "prediction_seconds": "single forward pass (numpy / torch CPU)",
        "n_parameters": {"R": int(X.shape[1]), "F": int(sel["refit"]["F"]["n_params"]),
                         "V": int(sel["refit"]["V"]["n_params"]),
                         "M": int(sel["refit"]["M"]["n_params"])},
        "phase_b_seconds": summary.get("seconds", None) if isinstance(summary, dict) else None,
    }
    C.write_json(C.ANALYSIS / "compute.json", compute)
    C.write_json(C.ANALYSIS / "runlog.json", log)
    provenance = {
        "round_id": C.ROUND_ID, "git": log["git"], "environment": log["environment"],
        "config": {"path": C.rel(C.FROZEN_JSON), "sha256": log["config_sha256"]},
        "code_sha256": log["code_sha256"],
        "data": {
            "isolated_cache": {"path": C.rel(C.ISOLATED_CACHE),
                               "sha256": C.sha256_file(C.ISOLATED_CACHE)},
            "design_cache": {"path": C.rel(C.DESIGN_CACHE),
                             "sha256": C.sha256_file(C.DESIGN_CACHE),
                             "git_ignored": True},
            "historic_internal_split": {"path": C.rel(C.USK_INTERNAL_SPLITS),
                                        "sha256": C.sha256_file(C.USK_INTERNAL_SPLITS)},
        },
        "official_test_access": "none at any stage; see analysis/prepare.json",
        "deviations": [],
    }
    C.write_json(C.ANALYSIS / "provenance.json", provenance)
    log["stages"]["end"] = stage("end")
    C.write_json(C.ANALYSIS / "runlog.json", log)
    print(f"[done] route={decision['route']} valid RMSE={decision['valid_rmse']}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "a", "b"), default="all")
    args = ap.parse_args()
    sys.exit(main(args.stage))
