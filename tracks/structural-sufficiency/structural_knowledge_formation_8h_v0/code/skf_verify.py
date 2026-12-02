"""Post-hoc consistency verification of the round's reported numbers.

Independently re-derives every headline metric from `runs/*/train.json` curves and
`analysis/*.csv`, and checks that `REPORT.md` contains the same values.  Any mismatch is a
hard failure.
"""
from __future__ import annotations

import csv
import json

import skf_common as S

ARMS = ["BASE", "E-G", "E-R", "E-N", "I-G", "I-R", "I-N", "I-RC", "I-NC"]


def main() -> int:
    mm = {r["arm"]: r for r in csv.DictReader(open(S.ANALYSIS / "main_metrics.csv"))
          if r["dataset"] == "zinc"}
    report = (S.ROUND / "REPORT.md").read_text()
    problems: list[str] = []
    checks = 0

    for arm in ARMS:
        rec = S.read_json(S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "train.json")
        curve = [c for c in rec["curve"] if "valid_mae" in c]
        best = min(c["valid_mae"] for c in curve)
        checks += 2
        if abs(best - float(mm[arm]["best_valid"])) > 1e-9:
            problems.append(f"{arm}: best {best} vs csv {mm[arm]['best_valid']}")
        if abs(curve[-1]["valid_mae"] - float(mm[arm]["endpoint_valid"])) > 1e-9:
            problems.append(f"{arm}: endpoint mismatch")
        checks += 1
        if rec["test_accessed"]:
            problems.append(f"{arm}: TEST ACCESSED")
        checks += 1
        if f"{best:.6f}" not in report:
            problems.append(f"{arm}: best {best:.6f} missing from REPORT.md")

    v = {a: float(mm[a]["best_valid"]) for a in ARMS}
    stale = {
        "E-R − E-N": (v["E-N"] - v["E-R"], 0.004195),
        "I-RC @600 − E-R @600": (v["E-R"] - v["I-RC"], 0.000829),
        "I-N @600 − E-N @600": (v["E-N"] - v["I-N"], 0.004684),
    }
    for name, (got, want) in stale.items():
        checks += 1
        if abs(got - want) > 1e-6:
            problems.append(f"{name}: {got:.6f} != {want:.6f}")

    # the report must not contain an unresolved template marker
    checks += 1
    if "{{" in report:
        problems.append("REPORT.md still contains {{TOKEN}} markers")

    out = {"checks": checks, "problems": problems, "passed": not problems,
           "best_valid": {a: round(v[a], 6) for a in ARMS}}
    S.write_json(S.ANALYSIS / "verification.json", out)
    print(f"[verify] {checks - len(problems)}/{checks} checks passed"
          + ("" if not problems else f"; PROBLEMS: {problems}"))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
