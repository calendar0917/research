"""Final verification gates (Phase 6) — appended to the Phase 0 verification record.

Each gate is a *falsifiable* statement about the delivered artefacts. The script never
trains or re-scores a model: it checks coverage, reproduction of the historical numbers,
absence of Test-driven selection, arithmetic consistency of the ledger against the frozen
JSON, the bootstrap seed, the errata record, and the budget.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import phase2_pairs as P
import usk_common as K

T0 = "2026-11-28T15:57:00Z"
HISTORICAL = {"ADD-NN": (0.8191, 0.7992), "XGB-ALL": (0.8153, 0.8174),
              "LCRC-A": (0.8365, 0.7524), "MLP": (0.8189, 0.7844),
              "ADD-TREE": (0.7871, 0.7696), "LINEAR": (0.7973, 0.7922),
              "COUNT-ALL": (0.7463, 0.7495)}


def load_csv(name: str) -> list[dict]:
    with (K.ANALYSIS / name).open() as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    gates: list[dict] = []

    def gate(name: str, ok: bool, value, scope: str, note: str = "") -> None:
        gates.append({"gate": name, "ok": bool(ok), "value": value, "scope": scope,
                      "note": note})

    rows = load_csv("main_metrics.csv")
    # 1. historical reproduction
    for arm, (v_valid, v_test) in HISTORICAL.items():
        got = {r["split"]: float(r["value"]) for r in rows
               if r["arm"] == arm and r["metric"] == "roc_auc" and r["dataset"] == "hiv"
               and r["split"] in ("valid", "test")}
        ok = (abs(got.get("valid", -1) - v_valid) < 1e-3
              and abs(got.get("test", -1) - v_test) < 1e-3)
        gate(f"reproduces_historical_{arm}", ok,
             {"expected": [v_valid, v_test], "got": [got.get("valid"), got.get("test")]},
             "main metrics", "frozen predictions scored through the round's own metric code")
    # 2. prediction coverage
    for ds, n in (("hiv", K.HIV().n), ("lipo", K.Lipo().n)):
        preds = P.model_predictions(ds, n)
        worst = []
        for arm, z in preds.items():
            if ds == "hiv" and not arm.startswith(("ADD", "MLP", "XGB", "LINEAR", "COUNT", "LCRC",
                                                   "H-")):
                continue
            if ds == "lipo" and not arm.startswith("L-"):
                continue
            frac = float(np.isfinite(z[K.HIV().rows["train"] if ds == "hiv"
                                       else K.Lipo().rows["train"]]).mean()) if z.size == n else -1
            worst.append((arm, round(frac, 6)))
        gate(f"prediction_coverage_{ds}", all(f == 1.0 for _, f in worst),
             {"n_arms": len(worst), "min_coverage": min((f for _, f in worst), default=None)},
             "main metrics", "every scored arm must cover the whole Train split")
    # 3. no Test-driven selection
    reports = []
    for f in sorted((K.ANALYSIS / "model_reports").glob("*.json")):
        d = K.read_json(f)
        rec = d.get("recipe") or {}
        reports.append({"arm": d.get("arm", f.stem),
                        "selection_reads_test": rec.get("selection_reads_test"),
                        "checkpoint_rule": rec.get("checkpoint") or rec.get("selection")})
    bad = [r for r in reports if r["selection_reads_test"] is True]
    gate("no_test_driven_selection", not bad,
         {"n_reports": len(reports), "violations": [b["arm"] for b in bad]}, "all models")
    # 4. case list integrity
    ok_cases, detail = True, {}
    for ds in ("hiv", "lipo"):
        cases = K.read_json(K.ANALYSIS / f"knowledge_cases_{ds}.json")
        pairs = P.orient(P.load_pairs(ds))
        idx = {(int(a), int(b)) for a, b in zip(pairs["g_a"], pairs["g_b"])}
        missing = [c["pair"] for c in cases["cases"]
                   if (int(c["g_a"]), int(c["g_b"])) not in idx]
        detail[ds] = {"n_cases": len(cases["cases"]), "missing_from_pair_table": missing}
        ok_cases = ok_cases and not missing
    gate("cases_are_real_mmp_pairs", ok_cases, detail, "knowledge cases")
    # 5. ledger arithmetic vs artefacts
    led = K.read_json(K.ANALYSIS / "knowledge_ledger.json")
    q9 = [q for q in led["questions"] if q["id"] == "Q9"][0]
    ctx_hiv = K.read_json(K.ANALYSIS / "context_hiv.json")
    delta = abs(q9["evidence"]["hiv"]["gate"]["improvement_vs_Q"]
                - ctx_hiv["gate"]["improvement_vs_Q"])
    gate("ledger_matches_context_artefact", delta < 1e-12,
         {"abs_diff": delta}, "knowledge ledger")
    q6 = [q for q in led["questions"] if q["id"] == "Q6"][0]
    pm = K.read_json(K.ANALYSIS / "pair_metrics_hiv.json")["rows"]
    add = [r for r in pm if r["model"] == "ADD-NN" and r["pool"] == "molecule_disjoint"][0]
    gate("ledger_matches_pair_artefact",
         abs(q6["evidence"]["add_train"]["direction_accuracy_micro"]
             - add["direction_accuracy_micro"]) < 1e-12,
         {"ledger": q6["evidence"]["add_train"]["direction_accuracy_micro"],
          "artefact": add["direction_accuracy_micro"]}, "knowledge ledger")
    # 6. bootstrap determinism
    pairs = P.orient(P.load_pairs("hiv"))
    y = K.HIV().y
    preds = P.model_predictions("hiv", K.HIV().n)
    mask = P.molecule_disjoint_mask(pairs["g_a"], pairs["g_b"])
    a, b = pairs["g_a"][mask], pairs["g_b"][mask]
    dy = np.sign(np.round(y[b] - y[a]))
    disc = dy != 0
    correct = (np.sign(preds["ADD-NN"][b][disc] - preds["ADD-NN"][a][disc]) == dy[disc]).astype(float)
    cores = pairs["core"][mask][disc]
    b1 = K.bootstrap_ci(correct, cores, lambda v: float(v.mean()), n_boot=1000, seed=K.SEED)
    b2 = K.bootstrap_ci(correct, cores, lambda v: float(v.mean()), n_boot=1000, seed=K.SEED)
    gate("bootstrap_is_deterministic", (b1["lo"], b1["hi"]) == (b2["lo"], b2["hi"]),
         {"lo": b1["lo"], "hi": b1["hi"], "n_clusters": b1["n_clusters"]}, "pair metrics")
    # 7. errata record
    errata = K.read_json(K.ANALYSIS / "errata.json") if (K.ANALYSIS / "errata.json").exists() else None
    gate("errata_recorded", bool(errata and errata.get("items")), {"items": len(
        (errata or {}).get("items", []))}, "historical reuse")
    # 8. budget
    comp = K.read_json(K.ANALYSIS / "compute.json") if (K.ANALYSIS / "compute.json").exists() else {}
    a100 = float(comp.get("a100_hours_from_model_reports", 0.0))
    gate("a100_hours_within_hard_cap", a100 <= 16.0, {"a100_hours": a100, "cap": 16.0},
         "compute")
    gate("a100_hours_within_target", a100 <= 14.0, {"a100_hours": a100, "target": 14.0},
         "compute")
    # 9. outputs present
    required = ["REPORT.md", "PROTOCOL.md", "NEXT_DIRECTION.md", "analysis/knowledge_cases.md",
                "analysis/knowledge_ledger.json", "analysis/main_metrics.csv",
                "analysis/pair_metrics.csv", "analysis/contrasts_hiv.json",
                "analysis/contrasts_lipo.json", "analysis/intervention_decisions.json",
                "analysis/provenance.json", "analysis/knowledge_cases_decomposed.json"]
    missing = [r for r in required if not (K.ROUND / r).exists()]
    gate("required_outputs_present", not missing, {"missing": missing}, "delivery")
    # 10. no Lipo random-split contamination
    gate("lipo_uses_official_split_only",
         all(r["dataset"] != "lipo" or "random" not in json.dumps(r) for r in rows),
         {"n_lipo_rows": sum(1 for r in rows if r["dataset"] == "lipo")}, "data")
    # 11. test labels
    labels = {r["evidence_label"] for r in rows if r["split"] == "test"}
    gate("test_is_marked_exposed", labels == {"EXPOSED_DEVELOPMENT_TEST"}, sorted(labels),
         "evidence labelling")

    payload = K.read_json(K.ANALYSIS / "verification.json")
    payload["final_checks"] = gates
    payload["final_n_pass"] = sum(1 for g in gates if g["ok"])
    payload["final_n_fail"] = sum(1 for g in gates if not g["ok"])
    payload["final_created_utc"] = K.time.strftime("%Y-%m-%dT%H:%M:%SZ", K.time.gmtime())
    K.write_json(K.ANALYSIS / "verification.json", payload)
    print(f"[6] final gates: {payload['final_n_pass']} pass, {payload['final_n_fail']} fail")
    for g in gates:
        if not g["ok"]:
            print("   FAIL", g["gate"], g["value"])


if __name__ == "__main__":
    main()
