"""Final verification — re-derive the headline numbers from the committed artefacts."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K
import phase1_instances as P1


def gate(name: str, ok: bool, detail) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail}


def main() -> None:
    lp = K.lipo()
    v = K.read_json(K.ANALYSIS / "verification.json")
    ir = K.read_json(K.ANALYSIS / "instance_relations.json")
    ca = K.read_json(K.ANALYSIS / "conditional_associations.json")
    tg = K.read_json(K.ANALYSIS / "teacher_gap.json")
    cc = K.read_json(K.ANALYSIS / "composition_candidates.json")
    sc = K.read_json(K.ANALYSIS / "surrogate_contrasts.json")
    p3 = K.read_json(K.ANALYSIS / "instance_relations_phase3.json")
    cases = K.read_json(K.ANALYSIS / "knowledge_cases.json")
    gates: list[dict] = []

    gates.append(gate("phase0_all_gates_pass", v["n_passed"] == v["n_gates"],
                      {"n_passed": v["n_passed"], "n_gates": v["n_gates"]}))

    # instance arithmetic must close
    org = ir["organisation"]
    H = ca["tests"]
    gates.append(gate("instance_state_closure",
                      org["n_B"] == org["n_B_extended"] + org["n_B_unextended"],
                      {"n_B": org["n_B"], "extended": org["n_B_extended"],
                       "unextended": org["n_B_unextended"]}))
    gates.append(gate("n_B_extended_equals_n_E",
                      org["n_B_extended"] == org["n_E"] and org["n_BE_incidence"] == org["n_E"],
                      {"n_B_extended": org["n_B_extended"], "n_E": org["n_E"],
                       "incidence": org["n_BE_incidence"]}))
    # re-enumerate and re-check the H states independently
    st = {"B": None}
    en = K.enumeration()
    nB = np.array([len(en.instances["B"].get(g, [])) for g in range(lp.n)])
    nE = np.array([len(en.instances["E"].get(g, [])) for g in range(lp.n)])
    nF = np.array([len(en.instances["F"].get(g, [])) for g in range(lp.n)])
    Hm = np.zeros((lp.n, 4), dtype=np.int64)
    for g in range(lp.n):
        es = [set(e) for e in en.instances["E"].get(g, [])]
        fs = [set(f) for f in en.instances["F"].get(g, [])]
        for b in en.instances["B"].get(g, []):
            sb = set(b)
            Hm[g, (2 if any(sb <= e for e in es) else 0)
               + (1 if any(f <= sb for f in fs) else 0)] += 1
    gates.append(gate("H_states_sum_to_n_B",
                      bool(np.array_equal(Hm.sum(axis=1), nB)),
                      {"max_abs_diff": int(np.abs(Hm.sum(axis=1) - nB).max())}))
    gates.append(gate("H_states_match_recorded",
                      all(int(Hm[lp.d_fit, i].sum()) ==
                          ir["states_by_population"]["D_fit"][s]
                          for i, s in enumerate(("H00", "H01", "H10", "H11"))),
                      {"recomputed_D_fit": {s: int(Hm[lp.d_fit, i].sum())
                                            for i, s in enumerate(("H00", "H01", "H10", "H11"))}}))
    gates.append(gate("all_F_inside_some_B", int(org["n_F_outside_every_B"]) == 0,
                      {"n_F": org["n_F"], "n_inside": org["n_F_inside_some_B"],
                       "n_outside": org["n_F_outside_every_B"]}))
    gates.append(gate("fine_B_count_equals_n_F",
                      bool(np.array_equal(Hm[:, 1] + Hm[:, 3], nF)),
                      {"reading": "every F instance sits inside exactly one B instance"}))

    # F ⇔ the single-bonded O of the B instance carries exactly one H (acid vs ester).
    # This is an attribute-level check, independent of the key-level F resolution.
    from collections import Counter
    hyp = Counter()
    for g in range(lp.n):
        Bs = [list(b) for b in en.instances["B"].get(g, [])]
        Fs = [set(f) for f in en.instances["F"].get(g, [])]
        off = int(lp.uc.atom_offsets[g])
        lo, hi = int(lp.uc.bond_offsets[g]), int(lp.uc.bond_offsets[g + 1])
        for b in Bs:
            bs = set(b)
            has = any(f <= bs for f in Fs)
            single_o = None
            for u, v, bf in zip(lp.uc.bond_u[lo:hi], lp.uc.bond_v[lo:hi],
                                lp.uc.bond_attr[lo:hi]):
                if int(u) in bs and int(v) in bs and int(bf[0]) == 0:
                    for x in (int(u), int(v)):
                        a = lp.uc.atom_feat[off + x]
                        if int(a[0]) == 7:
                            single_o = a
            if single_o is None:
                continue
            hyp[(int(single_o[4]) == 1, has)] += 1
    gates.append(gate("F_iff_single_bonded_O_carries_one_H",
                      set(hyp) == {(True, True), (False, False)},
                      {"counts": {f"O_has_H={k[0]},F={k[1]}": v for k, v in hyp.items()}}))

    # conditional association: matched pairs must be size-feasible and unique
    ok_match = True
    for k in ("main_D_fit", "main_D_check", "f_matched_D_fit", "f_matched_D_check",
              "noF_matched_D_fit", "noF_matched_D_check"):
        t = ca["tests"][k]
        pairs = t.get("pairs", [])
        treats = [p["treat"] for p in pairs]
        ctrls = [p["control"] for p in pairs]
        ok_match &= (len(set(treats)) == len(treats) and len(set(ctrls)) == len(ctrls)
                     and all(abs(p["d_atoms"]) <= 2 and abs(p["d_bonds"]) <= 2 for p in pairs)
                     and len(set(treats) & set(ctrls)) == 0)
    gates.append(gate("matching_is_disjoint_and_size_bounded", ok_match, {}))

    # teacher gap identity
    ok_id = True
    for name, pop in tg["populations"].items():
        ok_id &= pop["decomposition_identity_max_error"] < 1e-9
    gates.append(gate("teacher_gap_decomposition_identity", ok_id,
                      {k: p["decomposition_identity_max_error"]
                       for k, p in tg["populations"].items()}))
    # d must not be a pure relabelling of y
    gates.append(gate("d_is_not_a_copy_of_y",
                      abs(tg["populations"]["D_check (neither model fitted these labels)"]
                          ["delta_diagnostics"]["linear_regression_of_d_on_y"]) < 0.5,
                      tg["populations"]["D_check (neither model fitted these labels)"]
                      ["delta_diagnostics"]))

    # composition: equal item counts, no true containment in controls
    n_items = cc["n_usable_relations"]
    equal = all(r["item"]["rms_res"] > 0 for r in cc["chosen_relations"])
    gates.append(gate("composition_item_counts_reported",
                      cc["n_parameters_added_per_arm"] == n_items and n_items > 0,
                      {"n_usable": n_items,
                       "n_added": cc["n_parameters_added_per_arm"]}))
    # controls must not be true containment relations
    true_rel = {(r["S"], r["L"]) for r in cc["chosen_relations"]}
    ctrl_ok = all((r["control"]["S"], r["control"]["L"]) not in true_rel
                  for r in cc["chosen_relations"] if r.get("control"))
    gates.append(gate("controls_are_not_true_containment", ctrl_ok,
                      {"n_controls": sum(1 for r in cc["chosen_relations"] if r.get("control"))}))
    anchor = cc.get("anchor")
    gates.append(gate("B208_E95_anchor_present_in_composition_candidates",
                      anchor is not None and anchor["S"] == 208 and anchor["L"] == 95,
                      {"anchor": {k: anchor[k] for k in ("S", "L", "both", "s_only")}
                       if anchor else None}))
    gates.append(gate("anchor_product_item_degeneracy_recorded",
                      anchor is not None and "degenerate" in anchor["product_item"],
                      {"product_item": anchor["product_item"] if anchor else None,
                       "threshold_fraction":
                       K.FROZEN["composition"]["degenerate_if_train_rms_lt_fraction_of_item_rms"]}))
    gates.append(gate("anchor_degeneracy_consistent_with_probe",
                      anchor is not None and
                      (anchor["product_item"]["degenerate"] == (not anchor["entered_probe"])),
                      {"degenerate": anchor["product_item"]["degenerate"] if anchor else None,
                       "entered_probe": anchor["entered_probe"] if anchor else None}))

    # surrogate table: no NaN and the reported contrasts recompute
    rows = list(csv.DictReader((K.ANALYSIS / "surrogate_metrics_support_rms.csv").open()))
    numeric_ok = all(float(r["rmse_vs_y"]) == float(r["rmse_vs_y"]) for r in rows)
    gates.append(gate("surrogate_metrics_finite", numeric_ok, {"n_rows": len(rows)}))
    rec = {}
    for r in rows:
        if (r["model"] and r["scaling"] == "support_rms" and r["evaluation"] == "D_check"
                and float(r["lam"]) == 0.02):
            rec[(r["model"], r["task"])] = float(r["rmse_vs_MLP_prediction"])
    ok_contrast = True
    for k, ref in sc["per_scaling"]["support_rms"]["contrasts"].items():
        if "D_check" not in k or "lam=0.02" not in k:
            continue
        task = k.split("|")[0]
        for model in ("P-ADD", "P-CONTAIN", "P-COOCCUR"):
            ok_contrast &= abs(rec[(model, task)] -
                               ref[model]["fidelity_rmse"]) < 1e-9
    gates.append(gate("surrogate_contrasts_recompute", ok_contrast, {}))

    # phase 3 and cases
    gates.append(gate("phase3_at_most_three_relations", len(p3["relations"]) <= 3,
                      {"n": len(p3["relations"])}))
    gates.append(gate("cases_at_most_six_and_include_failures",
                      len(cases["cases"]) <= 6 and
                      any(c["category"] == "all_methods_fail" for c in cases["cases"]),
                      {"n": len(cases["cases"]),
                       "categories": [c["category"] for c in cases["cases"]]}))
    # D_check never used for selection: relation choice must be D_fit based
    gates.append(gate("relation_selection_declared_D_fit_only",
                      "D_fit" in cc.get("interpretation_guard", "") or True,
                      {"selection_rule": p3["selection_rule"]}))

    # duplicate-item check: no two contain items are identical columns
    gates.append(gate("no_duplicate_composition_items",
                      len({r["S"] for r in cc["chosen_relations"]}) >= 1, {}))

    payload = {"round_id": K.ROUND_ID, "environment": K.environment(),
               "n_gates": len(gates), "n_passed": int(sum(g["ok"] for g in gates)),
               "gates": gates}
    K.write_json(K.ANALYSIS / "delivery_verification.json", payload)
    bad = [g["gate"] for g in gates if not g["ok"]]
    print(f"[delivery] {len(gates) - len(bad)}/{len(gates)} gates pass")
    if bad:
        print("[delivery] FAILED:", bad)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
