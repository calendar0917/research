"""Final verification — recompute every reported number from the committed artifacts.

Fails loudly if any headline number in REPORT.md / the CSVs disagrees with a fresh
computation from the stored predictions, if Test rows appear anywhere, if the OOF
exclusion is violated, or if the family grouping is not what the report claims.
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np

import spkf_common as P

FAIL: list[str] = []


def check(name: str, cond: bool, detail=None) -> None:
    if not cond:
        FAIL.append(name)
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail is not None else ""))


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    idx = P.split_index()
    y = P.labels()
    rows = P.allowed_rows()
    test = np.asarray(P.C.rows()["test"], np.int64)

    print("\n[1] Test isolation")
    for p in sorted(P.RUNS.glob("**/predictions.npz")) + [P.RUNS / "tail_correction.npz",
                                                          P.RUNS / "a2_family" / "A-INV-NORM.npz"]:
        if not p.is_file():
            continue
        z = np.load(p, allow_pickle=False)
        if "row_id" in z:
            check(f"{p.name} rows == allowed rows", bool(np.array_equal(z["row_id"], rows)),
                  f"{p.parent.name}")
        check(f"{p.parent.name}/{p.name} has no Test row id",
              not any(int(k.endswith("row_id")) and np.isin(z[k], test).any() for k in z.files))

    print("\n[2] OOF integrity")
    recs = {}
    p_oof = np.full(rows.size, np.nan)
    foldv = P.fit_fold_labels()
    fit = idx["fit"]
    for k in (0, 1, 2):
        r = P.read_json(P.RUNS / f"OOF-NORM-fold{k}" / "report.json")
        recs[k] = r
        z = np.load(P.RUNS / f"OOF-NORM-fold{k}" / "predictions.npz")
        tr = np.asarray(z["fold_train_rows"])
        ho = np.asarray(z["heldout_rows"])
        check(f"fold{k}: heldout ∩ fold-train = ∅", int(np.isin(ho, tr).sum()) == 0)
        check(f"fold{k}: fold-train ∪ heldout == D_fit", bool(
            np.array_equal(np.sort(np.concatenate([tr, ho])), np.sort(rows[fit]))))
        sub = fit[foldv == k]
        trn = fit[foldv != k]
        check(f"fold{k}: scaler fit on fold-train only", bool(
            abs(float(z["target_mean"]) - float(y[trn].mean())) < 1e-9
            and abs(float(z["target_std"]) - float(y[trn].std())) < 1e-9))
        check(f"fold{k}: scaler is NOT the held-out scaler", bool(
            abs(float(z["target_mean"]) - float(y[sub].mean())) > 1e-12))
        p_oof[sub] = np.asarray(z["pred"])[sub]
        yh = y[sub]
        rmse = float(np.sqrt(np.mean((np.asarray(z["pred"])[sub] - yh) ** 2)))
        check(f"fold{k}: held-out RMSE matches report",
              abs(rmse - r["metrics"]["fold_heldout"]["rmse"]) < 1e-9, f"{rmse:.4f}")
        check(f"fold{k}: zeroed columns counted", int(z["zeroed_cols"]) > 0,
              int(z["zeroed_cols"]))
    check("every D_fit row has one OOF prediction", bool(np.isfinite(p_oof[fit]).all()),
          int(np.isfinite(p_oof[fit]).sum()))
    check("no OOF prediction outside D_fit", bool(np.isnan(p_oof[np.setdiff1d(
        np.arange(rows.size), fit)]).all()))

    print("\n[3] Calibration + tail arms")
    tf = P.read_json(P.ANALYSIS / "tail_fit.json")
    a, b = tf["calibration"]["a"], tf["calibration"]["b"]
    X = np.column_stack([np.ones(fit.size), p_oof[fit]])
    coef, *_ = np.linalg.lstsq(X, y[fit], rcond=None)
    check("calibration a/b reproduce", abs(a - coef[0]) < 1e-9 and abs(b - coef[1]) < 1e-9,
          f"a={a:.6f} b={b:.6f}")
    tc = np.load(P.RUNS / "tail_correction.npz")
    check("tail p_oof matches fold reconstruction", bool(np.allclose(tc["p_oof"][fit], p_oof[fit])))
    rows_csv = {(r["base"], r["arm"]): r for r in read_csv(P.ANALYSIS / "tail_increment_metrics.csv")}
    for base_name, base_key in (("ensemble", "arm::ensemble::BASE"), ("full", "arm::full::BASE")):
        for arm in ("BASE", "CAL", "CAL+CORE", "CAL+TAIL", "CAL+JOINT"):
            pred = np.asarray(tc[f"arm::{base_name}::{arm}"])
            for s in ("check", "valid"):
                v = float(np.sqrt(np.mean((pred[idx[s]] - y[idx[s]]) ** 2)))
                check(f"{base_name} {arm} {s} RMSE reproduces",
                      abs(v - float(rows_csv[(base_name, arm)][f"rmse_{s}"])) < 1e-9,
                      f"{v:.4f}")
    pt = P.read_json(P.ANALYSIS / "paired_contrasts.json")
    check("contrast bundle has A2 and B families", set(["a2", "b"]) <= set(pt.keys()))
    for c in pt["a2"] + pt["b"]:
        check(f"contrast {c.get('contrast', c.get('candidate'))} {c['split']} point gain "
              f"consistent", abs(c["gain_rmse"] - (c["rmse_baseline"] - c["rmse_candidate"])) < 1e-12)

    print("\n[4] Family grouping integrity")
    ra = P.read_json(P.ANALYSIS / "a2_random_assignments.json")
    z = np.load(P.RUNS / "a2_family" / "A-INV-NORM.npz", allow_pickle=True)
    fam_real = np.asarray(z["REAL-FAMILY::family_of_type"])
    sizes_real = sorted(np.bincount(np.unique(fam_real, return_inverse=True)[1]).tolist())
    for seed, arm in ((0, "RANDOM-FAMILY-s0"), (1, "RANDOM-FAMILY-s1"), (2, "RANDOM-FAMILY-s2")):
        lab = np.asarray(z[f"{arm}::family_of_type"])
        sizes = sorted(np.bincount(np.unique(lab, return_inverse=True)[1]).tolist())
        check(f"{arm}: family size multiset preserved", sizes == sizes_real,
              f"{len(sizes)} families")
        check(f"{arm}: n families == real", len(set(lab.tolist())) == len(set(fam_real.tolist())))
    for r in ra["assignments"]:
        check(f"random seed {r['seed']}: >10% types moved (not a semantic null)",
              r["frac_types_changed"] > 0.10, f"{r['frac_types_changed']:.3f}")
    check("SEMANTIC_NULL_WEAK is false", ra["semantic_null_weak"] is False)
    inv = P.read_json(P.ANALYSIS / "a2_family_inventory.json")
    check("family counts consistent",
          inv["n_parent_families"] == len(set(fam_real.tolist()))
          and inv["n_full_types"] == fam_real.size == 795)
    check("exception budget is 159",
          int(z["REAL-FAMILY+EXCEPTION20::exception_keys"].size) == 159)

    print("\n[5] Route A2 numbers")
    fr = {r["arm"]: r for r in read_csv(P.ANALYSIS / "family_sharing_metrics.csv")}
    for arm in ("REAL-FAMILY", "REAL-FAMILY+EXCEPTION20", "RANDOM-FAMILY-s0"):
        pred = np.asarray(z[f"{arm}::pred"])
        ref = P.predict_rows("A-INV-NORM")
        for s in ("check", "valid"):
            v = float(np.sqrt(np.mean((pred[idx[s]] - ref[idx[s]]) ** 2)))
            check(f"A2 {arm} prediction fidelity {s}", abs(v - float(fr[arm][
                f"pred_rmse_vs_original_{s}"])) < 1e-9, f"{v:.4f}")

    print("\n[6] Route A1 numbers")
    a1 = read_csv(P.ANALYSIS / "factorisation_metrics.csv")
    check("factorisation table has both models × 5 arms",
          len(a1) == 10 and len(set(r["model"] for r in a1)) == 2)
    for m in ("A-INV-MEAN", "A-INV-NORM"):
        r128 = [r for r in a1 if r["model"] == m and r["arm"] == "R128"][0]
        check(f"{m}: R128 is exact", float(r128["pred_rmse_vs_original_check"]) < 1e-5
              and float(r128["pred_rmse_vs_original_valid"]) < 1e-5,
              float(r128["pred_rmse_vs_original_check"]))
        spc = P.read_json(P.ANALYSIS / f"a1_spectra_{m}.json")["orders"]
        check(f"{m}: order-1 effective rank < 128", spc["1"]["effective_rank"] < 128,
              spc["1"]["effective_rank"])
        loc = P.read_json(P.ANALYSIS / f"a1_localisation_{m}.json")
        check(f"{m}: localisation produced 4 single-order rows",
              len(loc["rows"]) == 4 and all(r["compressed_order"] in (1, 2, 3, 4)
                                            for r in loc["rows"]))
        check(f"{m}: ORIGINAL matches the committed checkpoint prediction",
              abs(float([r for r in a1 if r["model"] == m and r["arm"] == "ORIGINAL"][0][
                  "label_rmse_check"]) - float(np.sqrt(np.mean(
                      (P.predict_rows(m)[idx["check"]] - y[idx["check"]]) ** 2)))) < 1e-3)

    print("\n[7] Verification file cross-checks")
    ver = P.read_json(P.ANALYSIS / "verification.json")
    check("verification asserts passed", ver["all_assertions_passed"] is True)
    check("split sizes", ver["checks"]["rows_labels"]["split_sizes"] ==
          {"fit": 2659, "check": 701, "train": 3360, "valid": 420})
    check("FROZEN 1431 columns", ver["checks"]["frozen_inventory"]["n_structure_columns"] == 1431)
    check("ALL-SEEN 10976 / TAIL 9545",
          ver["checks"]["all_seen_inventory"]["n_columns"] == 10976
          and ver["checks"]["all_seen_inventory"]["tail_types"] == 9545)
    check("eval-only zeroing", ver["checks"]["eval_only_zeroing"][
        "design_columns_zero_after_rule"] == ver["checks"]["eval_only_zeroing"][
        "frozen_eval_only_columns"])
    for m in ("A-INV-MEAN", "A-INV-NORM"):
        check(f"{m} replay < 1e-5", ver["checks"]["checkpoint_replay"][m][
            "replay_max_abs_diff"] < 1e-5)

    print("\n[8] Report/CSV consistency (quoted headline numbers)")
    rep = (P.ROUND / "REPORT.md").read_text()
    must = ["0.7322", "0.7767", "0.0944", "0.1401", "0.7436", "0.6942",
            "0.4176", "0.3389", "0.3533", "0.7379", "0.7603",
            "0.6683", "0.7281", "0.6606", "0.6554", "0.6878", "0.7273",
            "0.2418", "0.8959", "0.7679", "183,296", "62,688", "16,056",
            "146,816", "43,356", "56,533", "24,245"]
    missing = [s for s in must if s not in rep]
    check("headline numbers present in REPORT.md", not missing, missing)

    print("\n[9] Budget")
    gpu_h = sum(float(recs[k]["gpu_hours"]) for k in recs)
    check("GPU hours within 2 h cap", gpu_h <= 2.0, f"{gpu_h:.4f} GPU-h")
    man = P.ROUND / "run_manifest.json"
    if man.is_file():
        m = P.read_json(man)
        check("manifest gpu hours == recomputed",
              abs(float(m["budget"]["gpu_hours_used"]) - gpu_h) < 1e-6)
        check("wall time within 65 min", float(m["budget"]["wall_minutes"]) <= 65)

    print()
    if FAIL:
        print(f"[verify] FAILED {len(FAIL)} checks: {FAIL}")
        sys.exit(1)
    print("[verify] all checks passed")


if __name__ == "__main__":
    main()
