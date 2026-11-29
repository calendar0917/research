"""Delivery checks: sizes, support, key metrics, hashes and no-Test-selection claims."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import skr_common as K

A = K.ANALYSIS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    gates = []

    def gate(name, ok, detail):
        gates.append({"gate": name, "ok": bool(ok), "detail": detail})

    required = ["REPORT.md", "PREVIOUS_ROUND_ERRATA.md", "NEXT_DIRECTION.md",
                "configs/frozen.json", "analysis/verification.json", "analysis/main_metrics.csv",
                "analysis/pair_metrics.csv", "analysis/representation_contrasts.json",
                "analysis/normalisation_diagnostics.json", "analysis/function_stability.csv",
                "analysis/transformations.json", "analysis/knowledge_cases.md",
                "analysis/knowledge_ledger.json", "analysis/provenance.json",
                "analysis/compute.json"]
    for rel in required:
        gate(f"exists:{rel}", (K.ROUND / rel).exists(), str((K.ROUND / rel).stat().st_size)
             if (K.ROUND / rel).exists() else "missing")

    figs = sorted((A / "figures").glob("*.png"))
    gate("figures:4-6", 4 <= len(figs) <= 6, [p.name for p in figs])

    v = json.loads((A / "verification.json").read_text())
    gate("phase0:all_pass", v["all_pass"] and v["n_pass"] == v["n_gates"],
         f"{v['n_pass']}/{v['n_gates']}")

    mmp = {ds: json.loads((A / f"mmp_{ds}.json").read_text()) for ds in ("hiv", "lipo")}
    gate("mmp:hiv_pool", mmp["hiv"]["pools"]["check"]["n_discordant"] == 149,
         mmp["hiv"]["pools"]["check"])
    gate("mmp:lipo_pool", mmp["lipo"]["pools"]["check"]["n_pairs"] == 365,
         mmp["lipo"]["pools"]["check"])
    gate("mmp:lipo_bad_reconstruction_recorded",
         mmp["lipo"]["n_cuts_bad_reconstruction"] == 782, mmp["lipo"]["n_cuts_bad_reconstruction"])

    pm = pd.read_csv(A / "pair_metrics.csv")
    need = pm[(pm.pool == "check") & (pm.scope.isin(["main", "check"])) &
              (pm.model.isin(["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY"]))]
    gate("pairs:no_missing_direction", need["dir_micro"].notna().all(),
         int(need["dir_micro"].isna().sum()))
    gate("pairs:hiv_n", int(pm[(pm.dataset == "hiv") & (pm.scope == "check") &
                              (pm.pool == "check") & (pm.model == "ADD-NORM")]["n_evaluable"].iloc[0]) == 149, 149)
    gate("pairs:lipo_n", int(pm[(pm.dataset == "lipo") & (pm.scope == "check") &
                               (pm.pool == "check") & (pm.model == "ADD-NORM")]["n_evaluable_direction"].iloc[0]) == 173, 173)

    mm = pd.read_csv(A / "main_metrics.csv")
    for ds, model in (("hiv", "ADD-NORM"), ("lipo", "ADD-NORM")):
        r = mm[(mm.dataset == ds) & (mm.scope == "main") & (mm.split == "valid") & (mm.model == model)]
        gate(f"global:{ds}_selected_present", len(r) == 1, float(r.iloc[0]["roc_auc" if ds == "hiv" else "rmse"])
             if len(r) else None)
    gate("global:hiv_norm_gt_raw", float(mm[(mm.dataset == "hiv") & (mm.scope == "main") &
                                            (mm.split == "valid") & (mm.model == "ADD-NORM")]["roc_auc"].iloc[0])
         > float(mm[(mm.dataset == "hiv") & (mm.scope == "main") & (mm.split == "valid") &
                    (mm.model == "ADD-RAW")]["roc_auc"].iloc[0]), "AUC")
    gate("global:lipo_norm_better_rmse", float(mm[(mm.dataset == "lipo") & (mm.scope == "main") &
                                                  (mm.split == "valid") & (mm.model == "ADD-NORM")]["rmse"].iloc[0])
         < float(mm[(mm.dataset == "lipo") & (mm.scope == "main") & (mm.split == "valid") &
                    (mm.model == "ADD-RAW")]["rmse"].iloc[0]), "RMSE")

    stab = json.loads((A / "function_stability_summary.json").read_text())
    gate("stability:raw_not_more_stable_hiv",
         stab["hiv"]["primary_medians"]["raw_vs_norm_std_ratio"] > 1.0,
         stab["hiv"]["primary_medians"]["raw_vs_norm_std_ratio"])
    gate("stability:raw_not_more_stable_lipo",
         stab["lipo"]["primary_medians"]["raw_vs_norm_std_ratio"] > 1.0,
         stab["lipo"]["primary_medians"]["raw_vs_norm_std_ratio"])

    led = json.loads((A / "knowledge_ledger.json").read_text())
    gate("ledger:12", len(led["questions"]) == 12, len(led["questions"]))
    gate("ledger:routes", all(q["route"] in led["route_definitions"] for q in led["questions"]), "A-G")
    gate("ledger:overall_route", led["overall_route"] in led["route_definitions"], led["overall_route"])

    cases = {ds: (A / f"knowledge_cases_{ds}.md").read_text() for ds in ("hiv", "lipo")}
    gate("cases:hiv", cases["hiv"].count("\n## ") >= 8, cases["hiv"].count("\n## "))
    gate("cases:lipo", cases["lipo"].count("\n## ") >= 4, cases["lipo"].count("\n## "))

    know = json.loads((A / "knowledge_candidates.json").read_text())
    gate("knowledge:historical_alignment", "historical_alignment" in know["hiv"],
         know["hiv"]["historical_alignment"]["2811"]["exact_support_hits"])

    # Lipo predictions must be in original logD units, not standardised units.
    for arm in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY"):
        p = K.RUNS / "lipo" / "main" / arm / f"{arm}_predictions.npz"
        z = np.load(p)
        gate(f"lipo_units:{arm}", -2.5 < float(z["pred_all"].mean()) < 6.0,
             float(z["pred_all"].mean()))

    prov = json.loads((A / "provenance.json").read_text())
    bad = []
    for name, rec in prov["code"].items():
        if sha256(K.ROUND / "code" / name) != rec["sha256"]:
            bad.append(name)
    gate("provenance:code_hashes", not bad, bad)
    gate("compute:a100_budget", prov["compute"]["a100_hours"] <= 8.0, prov["compute"]["a100_hours"])

    out = {"round_id": K.ROUND_ID, "n_gates": len(gates),
           "n_pass": sum(g["ok"] for g in gates), "all_pass": all(g["ok"] for g in gates),
           "gates": gates}
    (A / "delivery_verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[final] {out['n_pass']}/{out['n_gates']} gates pass", flush=True)
    if not out["all_pass"]:
        for g in gates:
            if not g["ok"]:
                print(" FAIL", g, flush=True)


if __name__ == "__main__":
    main()
