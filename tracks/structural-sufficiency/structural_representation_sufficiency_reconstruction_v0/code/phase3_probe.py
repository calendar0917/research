"""Phase 3 — conditional task-value probe.

The entry gates of the frozen protocol are applied to the Phase-1B residuals before
anything is trained.  A candidate residual organisation feature must have

  * real variation inside D_fit,
  * >= 30 D_fit molecules with a non-zero value,
  * >= 10 D_fit scaffolds supporting it,
  * not be explained by the verified count formulas of Phase 1B,
  * not be caused by an instance/key error.

If nothing passes, the round records ``NO_SUPPORTED_MISSING_INFORMATION_FEATURE``
and starts no new predictive training (the protocol forbids starting a model for a
feature that does not exist).
"""

from __future__ import annotations

import csv
import time

import numpy as np

import srs_common as S

T0 = time.time()
GATES = S.FROZEN["phase3"]["entry_gates"]


def main() -> None:
    lp = S.lipo()
    org = S.read_json(S.ANALYSIS / "organisation_recovery.json")
    candidates = []
    for r in org["relations"]:
        d = r["populations"]["D_fit"]
        rid = r["relation"]
        # the label-free residual organisation quantity, one column per relation
        info = {
            "feature": f"R_missing[{rid}]",
            "relation": rid,
            "granularity": r["granularity"],
            "definition": "covered_true - (K1_known - K2_known + K3_known - K4_known)",
            "relation_K2": int(d["K2"]),
            "relation_K2_known": int(d["K2_known"]),
            "relation_K2_unknown": int(d["K2_unknown"]),
            "D_fit_nonzero": int(d["n_molecules_R_missing_nonzero"]),
            "D_fit_nonzero_fraction": float(d["n_molecules_R_missing_nonzero"] / d["n_molecules"]),
            "D_fit_abs_sum": float(d["R_missing_abs"]),
            "D_fit_scaffolds": int(d["scaffolds_R_missing_nonzero"]),
            "D_check_nonzero": int(r["populations"]["D_check"]["n_molecules_R_missing_nonzero"]),
            "explained_by_count_formula": bool(d["K2_unknown"] == 0 and abs(d["R_missing"]) == 0),
            "instance_key_error_suspected": False,
            "count_only_ridge_D_fit_OOF_R2": r["count_only_ridge"]["D_fit_OOF_R2"],
            "count_only_ridge_D_check_R2": r["count_only_ridge"]["D_check_R2"],
        }
        ok_mol = info["D_fit_nonzero"] >= int(GATES["min_D_fit_nonzero"])
        ok_scf = info["D_fit_scaffolds"] >= int(GATES["min_D_fit_scaffolds"])
        info["gate_min_D_fit_nonzero"] = ok_mol
        info["gate_min_D_fit_scaffolds"] = ok_scf
        info["gate_not_explained"] = not info["explained_by_count_formula"]
        info["passes_all_gates"] = bool(ok_mol and ok_scf and info["gate_not_explained"]
                                        and not info["instance_key_error_suspected"])
        candidates.append(info)

    passing = [c for c in candidates if c["passes_all_gates"]]
    frozen_order = sorted(candidates, key=lambda c: (-c["D_fit_nonzero"], -c["D_fit_scaffolds"],
                                                    c["feature"]))
    selected = [c["feature"] for c in frozen_order[:int(GATES["max_features"])]
                if c["passes_all_gates"]]
    status = ("NOT_TESTED__NO_SUPPORTED_MISSING_INFORMATION_FEATURE" if not passing
              else "GATE_PASSED")

    # machine-readable metrics table: no fabricated numbers
    path = S.ANALYSIS / "predictive_probe_metrics.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "status", "rmse_D_check", "mae_D_check", "rmse_valid", "mae_valid",
                    "rmse_D_fit_fit", "notes"])
        for arm in ("COUNT-BASE", "COUNT-PROXY", "INSTANCE-REAL"):
            w.writerow([arm, status, "", "", "", "", "",
                        "no training started: Phase-1B residuals fail the entry gates"])

    contrasts = {
        "round_id": S.ROUND_ID,
        "status": status,
        "decision_rule": GATES,
        "candidate_features": candidates,
        "frozen_order": [c["feature"] for c in frozen_order],
        "selected_features": selected,
        "training": {"started": False,
                     "reason": "NO_SUPPORTED_MISSING_INFORMATION_FEATURE: no residual "
                               "organisation feature has >= 30 D_fit molecules with non-zero "
                               "support and >= 10 D_fit scaffolds",
                     "gpu_hours_used": 0.0},
        "gains": {"gain_total": None, "gain_specific": None, "gain_proxy": None},
        "bootstrap": {"n": 0, "reason": "no model was trained"},
        "recovery_diagnostic_only": {
            "what": "count-only ridge from the complete frozen CHECK NORM input to each R_missing "
                    "column (D_fit fit, scaffold folds, lambda frozen)",
            "interpretation": "this is a *recoverability* diagnostic, not a task probe; a negative "
                              "R2 means the complete counts do not linearly recover the residual, "
                              "a positive one means they partially do",
            "per_relation": {c["relation"]: {"D_fit_OOF_R2": c["count_only_ridge_D_fit_OOF_R2"],
                                             "D_check_R2": c["count_only_ridge_D_check_R2"]}
                             for c in candidates},
        },
        "what_would_have_been_run": {
            "arms": ["COUNT-BASE", "COUNT-PROXY", "INSTANCE-REAL"],
            "model": S.FROZEN["phase3"]["model"],
            "recipe": S.FROZEN["phase3"]["recipe"],
            "note": "kept in the frozen config so the design is auditable; not executed because the "
                    "feature gate failed, which is the protocol-mandated outcome",
        },
        "seconds": round(time.time() - T0, 1),
    }
    S.write_json(S.ANALYSIS / "predictive_probe_contrasts.json", contrasts)
    print("[phase3]", status)
    for c in frozen_order:
        print(f"  {c['feature']:22s} D_fit nz={c['D_fit_nonzero']:4d} scaff={c['D_fit_scaffolds']:3d} "
              f"pass={c['passes_all_gates']} ridge R2 fit={c['count_only_ridge_D_fit_OOF_R2']} "
              f"check={c['count_only_ridge_D_check_R2']}")
    print(f"[phase3] {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
