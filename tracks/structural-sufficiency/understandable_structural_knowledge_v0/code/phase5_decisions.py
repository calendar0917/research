"""Intervention decisions — what was launched, what was not, and why.

Reads the gate records and the arm reports; never trains anything.
"""

from __future__ import annotations

import csv
import re

import usk_common as K

FILL = {"{{A_REAL_BEST}}": "best_epoch_real", "{{A_REAL_VALID}}": "valid_real",
        "{{A_REAL_TEST}}": "test_real", "{{A_REAL_PAIR}}": "pair_real",
        "{{A_NULL_BEST}}": "best_epoch_null", "{{A_NULL_VALID}}": "valid_null",
        "{{A_NULL_TEST}}": "test_null", "{{A_NULL_PAIR}}": "pair_null"}


def main() -> None:
    gate = K.read_json(K.ANALYSIS / "intervention_gate.json")["pair_gate_hiv"]
    rows = list(csv.DictReader((K.ANALYSIS / "pair_metrics_unified.csv").open()))
    contrasts = K.read_json(K.ANALYSIS / "contrasts_hiv.json")
    arms = {}
    for arm in ("A-POINT", "A-REAL", "A-NULL"):
        f = K.ANALYSIS / "model_reports" / f"{arm}.json"
        if not f.exists():
            arms[arm] = None
            continue
        d = K.read_json(f)
        pr = [r for r in rows if r["arm"] == arm and r["pool"] == "check_molecule_disjoint"]
        arms[arm] = {"best_epoch": d["best_epoch"], "seconds": d["seconds"],
                     "valid_auc": d["metrics"]["valid"]["roc_auc"],
                     "test_auc": d["metrics"]["test"]["roc_auc"],
                     "pair_accuracy_check_disjoint":
                         float(pr[0]["direction_accuracy_micro"]) if pr else None,
                     "pair_ci": [float(pr[0]["ci_lo"]), float(pr[0]["ci_hi"])] if pr else None,
                     "pair_n": int(pr[0]["n_discordant"]) if pr else None,
                     "pair_loss_final": d["curve"][-1].get("pair_loss"),
                     "recipe": d["recipe"]}
    pc = contrasts.get("pair_contrasts", {})
    real_null = pc.get("A-REAL_vs_A-NULL_check_molecule_disjoint", {})
    real_point = pc.get("A-REAL_vs_A-POINT_check_molecule_disjoint", {})
    dec_a = {
        "launched": True,
        "gate": gate,
        "arms": arms,
        "primary_contrast": {"name": "A-REAL vs A-NULL, D_check molecule-disjoint direction",
                             **real_null},
        "secondary_contrast": {"name": "A-REAL vs A-POINT, same pool", **real_point},
        "decision_rule": {"direction_pp": 0.03, "auc": 0.01,
                          "unit": "core cluster, paired bootstrap, 1000 draws"},
        "notes": ["only 31 discordant molecule-disjoint D_check pairs survive, so the CI is wide "
                  "by construction and a null result is not evidence of no effect",
                  "the NULL arm is a control for extra supervision, not for label noise"],
    }
    if real_null:
        sig = (real_null["ci"][0] > 0 or real_null["ci"][1] < 0)
        dec_a["verdict"] = ("REALPAIR_SEPARATES" if sig and abs(real_null["mean_diff"]) >= 0.03
                            else "REALPAIR_NOT_SEPARATED")
    ctx = {}
    for ds in ("hiv", "lipo"):
        c = K.read_json(K.ANALYSIS / f"context_{ds}.json")
        ctx[ds] = {"gate": c["gate"], "contrast": c["contrast"],
                   "vocabulary": c["vocabulary"]["n_events"],
                   "nondegeneracy": c["nondegeneracy"]}
    dec_b = {"launched": False, "gate": {ds: ctx[ds]["gate"] for ds in ctx},
             "reason": ("the real-environment correction does not beat the matched-marginal "
                        "correction by the frozen 2% relative bar in either dataset, and both "
                        "corrections worsen D_check loss; launching B would test a mechanism "
                        "whose premise is not supported"),
             "status": "CONTEXT_CONTROL_WEAK",
             "what_would_open_it": ("an event vocabulary with >= 20-molecule support per event and "
                                    "a D_check R-vs-Q gap of >= 2% relative with no overall loss "
                                    "increase; this needs more families or more molecules, not a "
                                    "different probe")}
    payload = {"round_id": K.ROUND_ID, "A": dec_a, "B": dec_b,
               "report_fill": {
                   "best_epoch_real": arms["A-REAL"]["best_epoch"] if arms["A-REAL"] else "n/a",
                   "valid_real": round(arms["A-REAL"]["valid_auc"], 4) if arms["A-REAL"] else "n/a",
                   "test_real": round(arms["A-REAL"]["test_auc"], 4) if arms["A-REAL"] else "n/a",
                   "pair_real": (round(arms["A-REAL"]["pair_accuracy_check_disjoint"], 3)
                                 if arms["A-REAL"] and arms["A-REAL"]["pair_accuracy_check_disjoint"]
                                 else "n/a"),
                   "best_epoch_null": arms["A-NULL"]["best_epoch"] if arms["A-NULL"] else "n/a",
                   "valid_null": round(arms["A-NULL"]["valid_auc"], 4) if arms["A-NULL"] else "n/a",
                   "test_null": round(arms["A-NULL"]["test_auc"], 4) if arms["A-NULL"] else "n/a",
                   "pair_null": (round(arms["A-NULL"]["pair_accuracy_check_disjoint"], 3)
                                 if arms["A-NULL"] and arms["A-NULL"]["pair_accuracy_check_disjoint"]
                                 else "n/a"),
                   "pair_contrast": real_null,
               }}
    K.write_json(K.ANALYSIS / "intervention_decisions.json", payload)
    print("[dec] A:", dec_a.get("verdict"), "B:", dec_b["status"])


if __name__ == "__main__":
    main()
