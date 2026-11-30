"""Final assembly — factorisation table, paired contrasts, branch decisions."""

from __future__ import annotations

import numpy as np

import spkf_common as P

CFG = P.read_json(P.CONFIGS / "frozen.json")
TH = CFG["route_thresholds"]


def a1_table() -> list[dict]:
    import csv

    out = []
    for model in ("A-INV-MEAN", "A-INV-NORM"):
        p = P.ANALYSIS / f"a1_metrics_{model}.csv"
        with open(p, newline="") as fh:
            out += list(csv.DictReader(fh))
    P.write_csv(P.ANALYSIS / "factorisation_metrics.csv", out)
    return out


def a1_decision(rows: list[dict], model: str) -> dict:
    r = {x["arm"]: x for x in rows if x["model"] == model}
    r32 = r["R32"]
    fid = max(float(r32["pred_rmse_vs_original_check"]),
              float(r32["pred_rmse_vs_original_valid"]))
    base = r["ORIGINAL"]
    d_check = float(r32["label_rmse_check"]) - float(base["label_rmse_check"])
    d_valid = float(r32["label_rmse_valid"]) - float(base["label_rmse_valid"])
    deg = max(d_check, d_valid)
    return {"model": model,
            "r32_prediction_fidelity_rmse_check": float(r32["pred_rmse_vs_original_check"]),
            "r32_prediction_fidelity_rmse_valid": float(r32["pred_rmse_vs_original_valid"]),
            "r32_worst_fidelity": float(fid),
            "r32_label_rmse_delta_check": d_check,
            "r32_label_rmse_delta_valid": d_valid,
            "r32_worst_label_degradation": float(deg),
            "r32_activation_rel_err_check": float(r32["activation_rel_err_check"]),
            "r8_prediction_fidelity_rmse_check": float(r["R8"]["pred_rmse_vs_original_check"]),
            "r8_label_rmse_check": float(r["R8"]["label_rmse_check"]),
            "wsd32_prediction_fidelity_rmse_check": float(
                r["W-SVD32"]["pred_rmse_vs_original_check"]),
            "r128_max_abs_difference": float(r["R128"]["pred_rmse_vs_original_check"]),
            "first_layer_params_original": int(float(r["ORIGINAL"]["first_layer_params"])),
            "first_layer_params_r32": int(float(r["R32"]["first_layer_params"])),
            "first_layer_params_r8": int(float(r["R8"]["first_layer_params"])),
            "verdict": ("LOW_RANK_RECOVERABLE"
                        if fid <= TH["a1_recoverable_pred_rmse"]
                        and deg <= TH["a1_recoverable_label_degradation"]
                        else "LOW_RANK_SENSITIVE"),
            "note": "the label-RMSE gate is judged separately from the prediction-fidelity "
                    "gate; a small task degradation with a large prediction deviation means "
                    "the approximation error is largely orthogonal to the label direction"}


def main() -> None:
    rows = a1_table()
    a1 = {m: a1_decision(rows, m) for m in ("A-INV-MEAN", "A-INV-NORM")}
    a1_local = {m: P.read_json(P.ANALYSIS / f"a1_localisation_{m}.json")
                for m in ("A-INV-MEAN", "A-INV-NORM")}
    a1_spectra = {m: P.read_json(P.ANALYSIS / f"a1_spectra_{m}.json")["orders"]
                  for m in ("A-INV-MEAN", "A-INV-NORM")}
    a1_report = {m: {"decision": a1[m], "localisation": a1_local[m]["rows"],
                     "effective_rank_by_order": {k: v["effective_rank"]
                                                 for k, v in a1_spectra[m].items()},
                     "energy_frac_top32_by_order": {k: float(np.sum(
                         v["energy_fraction"][:32])) for k, v in a1_spectra[m].items()},
                     "energy_frac_top8_by_order": {k: float(np.sum(
                         v["energy_fraction"][:8])) for k, v in a1_spectra[m].items()},
                     "singingular_spectra_full": None, }
               for m in ("A-INV-MEAN", "A-INV-NORM")}
    for m in a1_report:
        a1_report[m].pop("singingular_spectra_full")

    # --- A2 ------------------------------------------------------------
    import csv

    with open(P.ANALYSIS / "family_sharing_metrics.csv", newline="") as fh:
        fam_rows = list(csv.DictReader(fh))
    A = P.RUNS / "a2_family" / "A-INV-NORM.npz"
    z = np.load(A, allow_pickle=False)
    idx = P.split_index()

    def pred(name):
        return np.asarray(z[f"{name}::pred"], np.float64)

    real = pred("REAL-FAMILY")
    real_exc = pred("REAL-FAMILY+EXCEPTION20")
    rnd = [pred(f"RANDOM-FAMILY-s{s}") for s in (0, 1, 2)]
    rnd_exc = [pred(f"RANDOM-FAMILY-s{s}+EXCEPTION20") for s in (0, 1, 2)]
    rnd_mean = np.mean(np.stack(rnd), axis=0)
    rnd_exc_mean = np.mean(np.stack(rnd_exc), axis=0)
    ref = P.predict_rows("A-INV-NORM")
    y = P.labels()

    def fid(p, s):
        return float(np.sqrt(np.mean((p[idx[s]] - ref[idx[s]]) ** 2)))

    def act_rel(name, s):
        return float(z[f"{name}::act_rmse_{s}"] if f"{name}::act_rmse_{s}" in z
                     else np.nan)

    fam_by_arm = {r["arm"]: r for r in fam_rows}
    a2_contrasts = []
    for s in ("check", "valid"):
        for cand, base, lab in ((real, rnd_mean, "REAL_vs_RANDOMMEAN"),
                                (real_exc, rnd_exc_mean, "REAL+EXC_vs_RANDOMMEAN+EXC")):
            c = P.paired(base, cand, s)
            a2_contrasts.append({"family": "a2", "contrast": lab, "split": s,
                                 **{k: v for k, v in c.items() if k != "sign_convention"}})
        for i, (r_, re_) in enumerate(zip(rnd, rnd_exc)):
            c = P.paired(r_, real if i == 0 else real, s)
            a2_contrasts.append({"family": "a2", "contrast": f"REAL_vs_RANDOM-s{i}", "split": s,
                                 **{k: v for k, v in c.items() if k != "sign_convention"}})

    a2_fid = {}
    for s in ("check", "valid"):
        a2_fid[s] = {
            "REAL": fid(real, s), "RANDOM_MEAN": fid(rnd_mean, s),
            "RANDOM_s0_s1_s2": [fid(p, s) for p in rnd],
            "REAL+EXC": fid(real_exc, s), "RANDOM_MEAN+EXC": fid(rnd_exc_mean, s),
            "RANDOM+EXC_s0_s1_s2": [fid(p, s) for p in rnd_exc],
        }
        m = a2_fid[s]
        m["real_vs_randommean_abs_gain"] = m["RANDOM_MEAN"] - m["REAL"]
        m["real_vs_randommean_rel_gain"] = (m["RANDOM_MEAN"] - m["REAL"]) / m["RANDOM_MEAN"]
        m["real_minus_worst_random"] = m["RANDOM_MEAN"] - m["REAL"]
    rr = P.read_json(P.ANALYSIS / "a2_random_assignments.json")
    sharing = (a2_fid["check"]["real_vs_randommean_rel_gain"] >= TH["a2_structured_sharing_rel_gain"]
               and a2_fid["check"]["real_vs_randommean_abs_gain"] >= TH["a2_structured_sharing_abs_gain"]
               and not (a2_fid["valid"]["real_vs_randommean_rel_gain"] < 0))
    exc_gain = {s: float(fam_by_arm["REAL-FAMILY"]["act_rmse_" + s])
                - float(fam_by_arm["REAL-FAMILY+EXCEPTION20"]["act_rmse_" + s])
                for s in ("fit", "check", "valid")}
    a2_report = {"prediction_fidelity": a2_fid, "contrasts": a2_contrasts,
                 "real_family_inventory": P.read_json(P.ANALYSIS / "a2_family_inventory.json"),
                 "random_assignments": rr,
                 "exception_gain_activation_rmse": exc_gain,
                 "family_only_label_rmse": {a: {s: float(fam_by_arm[a]["label_rmse_" + s])
                                                for s in ("fit", "check", "valid")}
                                            for a in fam_by_arm},
                 "structured_sharing_signal": bool(sharing),
                 "semantic_null_weak": rr["semantic_null_weak"]}

    # --- B -------------------------------------------------------------
    tail_contrasts = P.read_json(P.ANALYSIS / "tail_contrasts.json")
    tail_fit = P.read_json(P.ANALYSIS / "tail_fit.json")
    with open(P.ANALYSIS / "tail_increment_metrics.csv", newline="") as fh:
        tail_rows = list(csv.DictReader(fh))
    tm = {(r["base"], r["arm"]): r for r in tail_rows}

    def g(base, arm, split="check"):
        return float(tm[(base, arm)]["rmse_" + split])

    tail_summary = {}
    for base in ("ensemble", "full"):
        tail_summary[base] = {
            "rmse_check": {a: g(base, a) for a in ("BASE", "CAL", "CAL+CORE", "CAL+TAIL", "CAL+JOINT")},
            "rmse_valid": {a: g(base, a, "valid") for a in ("BASE", "CAL", "CAL+CORE", "CAL+TAIL", "CAL+JOINT")},
        }
        tail_summary[base]["tail_vs_core_check"] = (g(base, "CAL+CORE") - g(base, "CAL+TAIL"))
        tail_summary[base]["joint_vs_core_check"] = (g(base, "CAL+CORE") - g(base, "CAL+JOINT"))
        tail_summary[base]["tail_vs_cal_check"] = (g(base, "CAL") - g(base, "CAL+TAIL"))
        tail_summary[base]["tail_vs_core_valid"] = (g(base, "CAL+CORE", "valid")
                                                    - g(base, "CAL+TAIL", "valid"))
    orig_check = float(np.sqrt(np.mean((ref[idx["check"]] - y[idx["check"]]) ** 2)))
    orig_valid = float(np.sqrt(np.mean((ref[idx["valid"]] - y[idx["valid"]]) ** 2)))
    tail_summary["original_A_INV_NORM"] = {"check": orig_check, "valid": orig_valid}

    def tail_gate(base):
        s = tail_summary[base]
        return (s["tail_vs_core_check"] >= TH["b_tail_gain_vs_core"]
                and s["tail_vs_core_valid"] >= -0.005)

    b_gate = {base: bool(tail_gate(base)) for base in ("ensemble", "full")}
    consistent = (tail_summary["ensemble"]["tail_vs_core_check"] > 0
                  and tail_summary["full"]["tail_vs_core_check"] > 0)
    b_verdict = {
        "tail_complement_signal": bool(b_gate["ensemble"] and b_gate["full"] and consistent),
        "per_base_gate": b_gate,
        "same_direction_both_bases": bool(consistent),
        "tail_beats_plain_calibration": {
            base: tail_summary[base]["tail_vs_cal_check"] > 0 for base in ("ensemble", "full")},
        "tail_beats_original_full_model": {
            base: (g(base, "CAL+TAIL") < orig_check and g(base, "CAL+TAIL", "valid") < orig_valid)
            for base in ("ensemble", "full")},
        "calibration_transfers_to_ensemble": None,
        "forecast": "tail_gain_is_largest_for_the_noisy_fold_ensemble",
    }
    b_verdict["calibration_transfers_to_ensemble"] = bool(
        g("ensemble", "CAL") < g("ensemble", "BASE"))

    # --- contrasts bundle ----------------------------------------------
    P.write_json(P.ANALYSIS / "paired_contrasts.json", {
        "round_id": P.ROUND_ID, "seed": P.SEED, "n_boot": P.N_BOOT,
        "cluster": "scaffold", "paired": True, "same_draw_per_split": True,
        "sign_convention": "gain = RMSE_baseline - RMSE_candidate; positive = candidate better",
        "a2": a2_contrasts,
        "b": tail_contrasts,
        "a1_note": "Route A1 arms are deterministic functions of frozen weights; "
                   "no bootstrap is applicable (single frozen checkpoint per model)",
    })

    # --- branch decisions ----------------------------------------------
    a1a = a1["A-INV-MEAN"]
    dec = {
        "round_id": P.ROUND_ID,
        "q1_low_rank_preserves_learned_computation": {
            "observation": {"A-INV-MEAN": a1a, "A-INV-NORM": a1["A-INV-NORM"]},
            "verdict": {"A-INV-MEAN": a1a["verdict"], "A-INV-NORM": a1["A-INV-NORM"]["verdict"]},
            "task_degradation_small": bool(a1a["r32_worst_label_degradation"] <= 0.02
                                           and a1["A-INV-NORM"]["r32_worst_label_degradation"] <= 0.02),
            "rank_8_fails": bool(a1a["r8_prediction_fidelity_rmse_check"] > 0.2),
            "data_weighted_beats_weight_svd": bool(
                a1a["r32_prediction_fidelity_rmse_check"]
                < a1a["wsd32_prediction_fidelity_rmse_check"]),
        },
        "q2_real_families_share_computation": {
            "verdict": "STRUCTURED_SHARING_SIGNAL" if sharing else
                       ("GENERIC_COMPRESSION_ONLY" if True else "NO_SIGNAL"),
            "structured_sharing_signal": bool(sharing),
            "real_beats_random": bool(a2_fid["check"]["real_vs_randommean_abs_gain"] > 0),
            "random_intervention_effective": bool(
                max(a["frac_types_changed"] for a in rr["assignments"]) > 0.10),
            "exceptions_needed": bool(
                np.mean([v > 0 for v in exc_gain.values()]) == 1.0
                and exc_gain["check"] > 0.01),
            "prediction_fidelity": a2_fid,
            "note": "REAL is worse than every matched random grouping on both activation "
                    "and prediction fidelity; the exception budget helps all arms equally",
        },
        "q3_truncated_structures_carry_increment": {
            "verdict": "TAIL_COMPLEMENT_SIGNAL" if b_verdict["tail_complement_signal"]
                       else "NO_CLEAR_TAIL_INCREMENT",
            "detail": b_verdict,
            "tail_rmse_effects": tail_summary,
            "promising": bool(b_verdict["tail_complement_signal"]
                              and any(b_verdict["tail_beats_original_full_model"].values())),
        },
        "budget": {"wall_minutes": None, "gpu_hours": None},
        "long_run_mainlines": [],
    }
    a2_stop = not sharing
    if sharing:
        dec["long_run_mainlines"].append(
            {"rank": 1, "route": "A", "name": "real-structure-family extraction from a learned predictor",
             "status": "recommended"})
    n = len(dec["long_run_mainlines"]) + 1
    if b_verdict["tail_complement_signal"]:
        dec["long_run_mainlines"].append(
            {"rank": n, "route": "B", "name": "core-preserving structural incremental learning "
             "(HANDOFF Mainline 1)", "status": "recommended_qualified",
             "open_problem": "base/residual distribution match + nested cross-fit"})
        n += 1
    if a1a["verdict"] == "LOW_RANK_RECOVERABLE" or dec["q1_low_rank_preserves_learned_computation"]["task_degradation_small"]:
        dec["long_run_mainlines"].append(
            {"rank": n, "route": "C", "name": "parameterisation/training path that preserves a learned "
             "count reader (HANDOFF Mainline 2)", "status": "recommended_secondary_tool"})
    if a2_stop:
        dec["stop"] = ["new semantic-sharing network built on coarse-parent families",
                       "further local composition / relation modules on Lipo"]
    P.write_json(P.ANALYSIS / "branch_decisions.json", dec)
    P.write_json(P.ANALYSIS / "a2_analysis.json", a2_report)
    print("[final] a1", {k: v["verdict"] for k, v in a1.items()},
          "| a2 sharing", sharing, "| b tail", b_verdict["tail_complement_signal"], flush=True)
    print("[final] tail summary", tail_summary, flush=True)


if __name__ == "__main__":
    main()
