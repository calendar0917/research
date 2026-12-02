"""Fill REPORT.md placeholders from analysis artefacts.

The report template keeps {{TOKEN}} markers; every numeric token is resolved from
`analysis/*` here so that the prose can never drift away from the recorded numbers.
Any unresolved marker is a hard error.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import skf_common as S

ROUND = S.ROUND
TPL = ROUND / "REPORT.template.md"
OUT = ROUND / "REPORT.md"
TOKEN = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def rows(name: str) -> list[dict]:
    with open(S.ANALYSIS / name, newline="") as fh:
        return list(csv.DictReader(fh))


def main_rows() -> dict[str, dict]:
    out = {}
    for r in rows("main_metrics.csv"):
        if r["dataset"] != "zinc":
            continue
        out[r["arm"]] = r
    return out


def pair_table() -> dict[tuple[str, str], dict]:
    return {(r["a"], r["b"]): r for r in rows("matched_comparisons.csv")}


def lipo_rows() -> dict[str, dict]:
    out = {}
    for p in sorted((S.RUNS).glob("lipo_*/train.json")):
        d = S.read_json(p)
        out[d["arm"]] = d
    return out


def fmt(x, nd=6):
    return f"{float(x):.{nd}f}"


def gain(a, b, field="gain_best_up_to_H"):
    """a - b advantage (positive => a better)."""
    return f"{float(a):+.6f}"


def build() -> dict[str, str]:
    import skf_report_prose as P

    M = main_rows()
    PR = pair_table()
    BD = S.read_json(S.ANALYSIS / "branch_decisions.json")
    SI = S.read_json(S.ANALYSIS / "state_inference_summary.json")["arms"]
    CP = S.read_json(S.ANALYSIS / "coupling_summary.json")
    IV = {}
    for r in rows("state_interventions.csv"):
        IV.setdefault(r["arm"], {})[r["state"]] = float(r["valid_mae"])
    L = lipo_rows()

    t: dict[str, str] = {}
    for arm in ("BASE", "E-G", "E-R", "E-N", "I-G", "I-R", "I-N", "I-RC", "I-NC"):
        r = M[arm]
        t[f"GPU_{arm.replace('-', '')}"] = f"{float(r['gpu_hours']):.3f}"
        k = arm.replace("-", "")
        t[f"{k}_BEST"] = fmt(r["best_valid"])
        t[f"{k}_EP"] = r["best_epoch"]
        t[f"{k}_END"] = fmt(r["endpoint_valid"])
        t[f"{k}_T3"] = fmt(r["tail3_valid"])
        t[f"{k}_TRAIN"] = fmt(r["train_metric_at_best"], 5)

    # up-to-400 ERM references
    for a, name in (("E-R", "ER_400"), ("E-N", "EN_400"), ("E-G", "EG_400")):
        r = PR[("I-" + a.split("-")[1], a)]
        t[name] = fmt(r["b_best_up_to_H"])
        t[name + "_END"] = fmt(r["b_endpoint_up_to_H"])

    # INFER-vs-ERM horizon-matched gains
    for a, name in (("I-G", "IG"), ("I-R", "IR"), ("I-N", "IN"), ("I-RC", "IRC"), ("I-NC", "INC")):
        b = "E-" + a.split("-")[1][0]
        r = PR[(a, b)]
        t[f"{name}_G_BEST"] = f"{float(r['gain_best_up_to_H']):+.6f}"
        t[f"{name}_G_END"] = f"{float(r['gain_end_up_to_H']):+.6f}"

    t["IR_MINUS_IN"] = f"{float(PR[('I-R', 'I-N')]['gain_best_up_to_H']):+.6f}"
    t["IRC_MINUS_INC"] = f"{float(PR[('I-RC', 'I-NC')]['gain_best_up_to_H']):+.6f}"
    t["IRN_BEST"] = t["IR_MINUS_IN"]
    t["IRN_END"] = f"{float(PR[('I-R', 'I-N')]['gain_end_up_to_H']):+.6f}"
    t["IR_N_MINUS"] = t["IRN_BEST"]

    # diagnostics
    for a, name in (("I-G", "IG"), ("I-R", "IR"), ("I-N", "IN"), ("I-RC", "IRC"), ("I-NC", "INC")):
        d = SI[a]["episode_diagnostics"]
        t[f"{name}_ACT"] = P._lab(d['median_relative_reduction'], d['median_rms_pred_change'],
                                  d['no_accepted_step_fraction'])
        t[f"{name}_RED"] = f"{d['median_relative_reduction']:.4f}"
        t[f"{name}_PRED"] = f"{d['median_rms_pred_change']:.4f}"
        t[f"{name}_QMAE"] = f"{d['median_query_mae_solved']:.4f}"
        t[f"{name}_QMAE0"] = f"{d['median_query_mae_zero']:.4f}"
        t[f"{name}_RMSU"] = f"{d['median_rms_u']:.3f}"
        t[f"{name}_GAIN"] = f"{d['gain_min']:.3f} – {d['gain_max']:.3f}"
        t[f"{name}_NOACC"] = f"{d['no_accepted_step_fraction']:.2f}"
        t[f"{name}_FULL"] = fmt(IV[a]["FULL"])
        for st, key in (("PRIOR", "PRIOR"), ("HALF", "HALF"), ("QUARTER", "QUARTER"),
                        ("LONG_SOLVE", "LONG"), ("PERMUTED_STATE", "PERM")):
            t[f"{name}_{key}"] = fmt(IV[a][st]) if st in IV[a] else "–"

    t["IG_PRIOR_MAE"] = t["IG_PRIOR"]

    # ---- horizon-matched (<=400) contrasts, computed from the curves so that extending
    #      I-N / I-RC cannot silently change a comparison that is meant to be horizon-matched.
    def curve(arm):
        rec = S.read_json(S.RUNS / f"{arm.lower().replace('-', '_')}_s0" / "train.json")
        return [c for c in rec["curve"] if c["epoch"] <= 400 and "valid_mae" in c]

    def best_at(arm):
        g = curve(arm)
        return min(c["valid_mae"] for c in g), g[-1]["valid_mae"]

    for a, b, key in (("I-R", "I-N", "IRN"), ("I-RC", "I-NC", "IRC_INC")):
        ab, ae = best_at(a)
        bb, be = best_at(b)
        t[f"{key}_BEST"] = f"{bb - ab:+.6f}"     # a - b, negative => a better
        t[f"{key}_END"] = f"{be - ae:+.6f}"
    t["IR_MINUS_IN"] = t["IRN_BEST"]
    t["IRC_MINUS_INC"] = t["IRC_INC_BEST"]
    for a, b, key in (("I-G", "E-G", "IG"), ("I-R", "E-R", "IR"),
                      ("I-N", "E-N", "IN"), ("I-RC", "E-R", "IRC"), ("I-NC", "E-N", "INC")):
        ab, ae = best_at(a)
        bb, be = best_at(b)
        t[f"HM_{key}_BEST"] = f"{bb - ab:+.6f}"   # ERM - INFER, positive => INFER better
        t[f"HM_{key}_END"] = f"{be - ae:+.6f}"
    # horizon-matched (<=400) values for the arms that were later extended
    import json as _json
    for a in ("I-N", "I-RC"):
        rec = _json.loads((S.RUNS / f"{a.lower().replace('-', '_')}_s0" / "train.json").read_text())
        g = [c for c in rec["curve"] if c["epoch"] <= 400 and "valid_mae" in c]
        k = a.replace("-", "") + "400"
        if g:
            b = min(g, key=lambda c: c["valid_mae"])
            t[f"{k}_BEST"] = fmt(b["valid_mae"])
            t[f"{k}_EP"] = b["epoch"]
            t[f"{k}_END"] = fmt(g[-1]["valid_mae"])
            t[f"{k}_T3"] = fmt(sum(c["valid_mae"] for c in g[-3:]) / 3)
    t["COUPLING_PARAMS"] = "deploy θ + the frozen 64-number `w` (the coupling is a function, not a parameter)"

    # MolLipo
    t["LIPO_ARMS"] = "`L-BASE`, `L-E-R`, `L-I-R`, `L-I-N`"
    t["LIPO_SECTION"] = P.lipo_section(L)
    t["LIPO_LIMIT"] = P.LIPO_LIMIT
    t["LIPO_ANSWER"] = P.LIPO_ANSWER
    t["LIPO_STATE"] = P.LIPO_STATE

    # structural support groups
    t["SUPPORT_GROUP_TABLE"] = P.support_table(rows("support_group_metrics.csv"), M)
    t["R2_PARTIAL"] = next(r["n"] for r in rows("support_group_metrics.csv")
                           if r["definition"] == "r2_exact_identity" and r["group"] == "r2_partial")
    r2n = [r for r in rows("support_group_metrics.csv")
           if r["definition"] == "r2_exact_identity" and r["group"] == "r2_no_atom_seen"]
    t["R2_NONE"] = r2n[0]["n"] if r2n else "0"

    t.update(P.prose(t, M, PR, BD, SI, CP, IV, L))

    t["COUPLING_SECTION"] = P.coupling_section(CP, PR, M)
    t["EXT_SECTION"] = P.extension_section(M, PR, BD)
    t["BASE_CONTRASTS"] = P.base_contrasts(M)
    t["PHASE_B_ROWS"] = P.phase_b_rows(M, PR)
    return t


def main() -> int:
    t = build()
    text = TPL.read_text()
    missing = sorted({m for m in TOKEN.findall(text) if m not in t})
    if missing:
        raise SystemExit(f"unresolved tokens: {missing}")
    out = TOKEN.sub(lambda m: str(t[m.group(1)]), text)
    OUT.write_text(out)
    print(f"[report] wrote {OUT.relative_to(ROUND)} ({len(out.splitlines())} lines, "
          f"{len(TOKEN.findall(text))} tokens filled)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
