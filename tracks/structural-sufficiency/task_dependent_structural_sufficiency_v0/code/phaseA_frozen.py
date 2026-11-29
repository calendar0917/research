"""Phase A — frozen-prediction resolution audit (no new training).

Outputs
-------
analysis/target_quantisation.json
analysis/frozen_prediction_resolution.csv
analysis/frozen_prediction_pair_resolution.csv
analysis/local_resolution.json
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402

SCOPE_MODELS = {
    "CHECK": ["CHECK:ADD-NORM", "CHECK:MLP-NORM", "CHECK:XGB-NORM"],
    "MAIN": ["MAIN:ADD-NORM", "MAIN:MLP-NORM", "MAIN:L-GINE", "MAIN:L-XGB"],
}
SHORT = {"CHECK:ADD-NORM": "ADD", "CHECK:MLP-NORM": "MLP", "CHECK:XGB-NORM": "XGB",
         "MAIN:ADD-NORM": "ADD", "MAIN:MLP-NORM": "MLP", "MAIN:L-GINE": "GINE",
         "MAIN:L-XGB": "XGB"}
EVIDENCE = {
    ("CHECK", "check"): "HELD_OUT_MOLECULE",
    ("CHECK", "valid"): "VALID_SELECTED",
    ("CHECK", "test"): "EXPOSED_DEVELOPMENT_TEST",
    ("CHECK", "fit"): "IN_SAMPLE_FIT",
    ("CHECK", "train"): "TRAIN",
    ("MAIN", "valid"): "VALID_SELECTED",
    ("MAIN", "test"): "EXPOSED_DEVELOPMENT_TEST",
    ("MAIN", "check"): "IN_SAMPLE_FIT",
    ("MAIN", "fit"): "IN_SAMPLE_FIT",
    ("MAIN", "train"): "TRAIN",
}


def split_rows(name: str) -> np.ndarray:
    r = C.rows()
    if name == "train":
        return np.asarray(C.lipo().rows["train"], dtype=np.int64)
    if name in ("fit", "check"):
        return np.asarray(r[name], dtype=np.int64)
    return np.asarray(C.lipo().rows[name], dtype=np.int64)


def target_quantisation() -> dict:
    y = np.asarray(C.lipo().y, dtype=np.float64)
    fit = C.rows()["fit"]
    b2, b4 = C.target_bins()
    out = {
        "round_id": C.ROUND_ID,
        "source": "D_fit raw logD only",
        "quantile_method": "numpy.quantile(linear)",
        "thresholds": {"q25": C.Q25, "q50": C.Q50, "q75": C.Q75},
        "tie_handling": C.FROZEN["target_quantisation"]["tie_handling"],
        "threshold_exact_hits": {},
        "splits": {},
        "representatives": {"Q2": C.REPS_Q2.tolist(), "Q4": C.REPS_Q4.tolist()},
        "target_mean_std_on_d_fit": {
            k: [C.target_standard(k)["mean"], C.target_standard(k)["std"]]
            for k in ("CONT", "Q2", "Q4")},
        "support": {},
    }
    for t in (C.Q25, C.Q50, C.Q75):
        out["threshold_exact_hits"][f"{t:.3f}"] = {
            "fit": int((y[fit] == t).sum()),
            "check": int((y[C.rows()['check']] == t).sum()),
            "train": int((y[C.lipo().rows['train']] == t).sum()),
            "valid": int((y[C.lipo().rows['valid']] == t).sum()),
            "test": int((y[C.lipo().rows['test']] == t).sum()),
        }
    for name in ("fit", "check", "train", "valid", "test"):
        rows = split_rows(name)
        out["splits"][name] = {
            "n": int(rows.size),
            "q2_sizes": np.bincount(b2[rows], minlength=2).tolist(),
            "q4_sizes": np.bincount(b4[rows], minlength=4).tolist(),
            "n_actual_q4_intervals": int(np.unique(b4[rows]).size),
            "y_min": float(y[rows].min()), "y_max": float(y[rows].max()),
            "y_mean": float(y[rows].mean()), "y_std": float(y[rows].std()),
        }
    # pair group support
    for name in ("check", "valid"):
        rows = split_rows(name)
        tb = C.pair_table(rows)
        dg = []
        for g, lab in enumerate(C.DELTA_LABELS):
            m = tb["delta_group"] == g
            dg.append({"group": lab, "n_pairs": int(m.sum()),
                       "n_molecules": int(np.unique(np.r_[tb['i'][m], tb['j'][m]]).size)
                       if m.any() else 0})
        cats = []
        for c, lab in enumerate(C.CATEGORY_LABELS):
            m = tb["category"] == c
            cats.append({"category": lab, "n_pairs": int(m.sum()),
                         "n_molecules": int(np.unique(np.r_[tb['i'][m], tb['j'][m]]).size)
                         if m.any() else 0})
        out["support"][name] = {"delta_groups": dg, "categories": cats,
                                "n_pairs_total": int(tb["dy"].size)}
    return out


def resolution_rows(frozen: dict) -> list[dict]:
    y = np.asarray(C.lipo().y, dtype=np.float64)
    rows_out = []
    for scope, models in SCOPE_MODELS.items():
        for model in models:
            pred = frozen[model]["pred"]
            for split in ("fit", "check", "train", "valid", "test"):
                rows = split_rows(split)
                m = C.point_bundle(y[rows], pred[rows])
                rec = {"scope": scope, "model": SHORT[model], "model_key": model,
                       "split": split, "evidence": EVIDENCE[(scope, split)],
                       "n": int(rows.size)}
                rec.update(m)
                rows_out.append(rec)
    return rows_out


def pair_rows(frozen: dict) -> list[dict]:
    out = []
    y = np.asarray(C.lipo().y, dtype=np.float64)
    plan = [
        ("CHECK", "check", ["CHECK:ADD-NORM", "CHECK:MLP-NORM", "CHECK:XGB-NORM"], True),
        ("CHECK", "valid", ["CHECK:ADD-NORM", "CHECK:MLP-NORM", "CHECK:XGB-NORM"], True),
        ("MAIN", "valid", ["MAIN:ADD-NORM", "MAIN:MLP-NORM", "MAIN:L-GINE", "MAIN:L-XGB"], True),
        ("MAIN", "check", ["MAIN:ADD-NORM", "MAIN:MLP-NORM", "MAIN:L-GINE", "MAIN:L-XGB"], False),
    ]
    for scope, split, models, do_boot in plan:
        rows = split_rows(split)
        table = C.pair_table(rows)
        preds = {SHORT[m]: frozen[m]["pred"] for m in models}
        _, inv = C.cluster_index(rows)
        W = C.bootstrap_weights(rows, 1000, 0)[0] if do_boot else None
        res = C.cluster_pair_bootstrap(table, preds, W, inv) if do_boot else None
        if res is None:
            # descriptive point-only version, same schema
            res = _point_only_pair(table, preds, inv)
        for gtype, key in (("delta", "delta_groups"), ("category", "categories")):
            for gname, rec in res[key].items():
                base = {"scope": scope, "split": split,
                        "evidence": EVIDENCE[(scope, split)], "group_type": gtype,
                        "group": gname, "n_pairs": rec.get("n_pairs", 0),
                        "n_molecules": rec.get("n_molecules", 0),
                        "mean_abs_dy": rec.get("mean_abs_dy")}
                if base["n_pairs"] == 0:
                    continue
                for model, mrec in rec.get("models", {}).items():
                    for metric in ("direction_accuracy", "mae_delta", "rmse_delta",
                                   "amplitude_ratio"):
                        if metric == "direction_accuracy":
                            src = "correct"
                        elif metric == "mae_delta":
                            src = "abs_err"
                        elif metric == "rmse_delta":
                            src = "sq_err"
                        else:
                            src = "abs_dp"
                        if src not in mrec:
                            continue
                        if metric == "rmse_delta":
                            val = float(np.sqrt(max(mrec[src]["point"], 0.0)))
                            ci = ([float(np.sqrt(max(mrec[src]["ci95"][0], 0.0))),
                                   float(np.sqrt(max(mrec[src]["ci95"][1], 0.0)))]
                                  if "ci95" in mrec[src] else [None, None])
                        elif metric == "amplitude_ratio":
                            if "amplitude_ratio" in mrec:
                                val = mrec["amplitude_ratio"]["point"]
                                ci = mrec["amplitude_ratio"].get("ci95", [None, None])
                            elif "abs_dy" in mrec and mrec["abs_dy"]["point"] > 0:
                                val = mrec["abs_dp"]["point"] / mrec["abs_dy"]["point"]
                                ci = [None, None]
                            else:
                                continue
                        else:
                            val = mrec[src]["point"]
                            ci = mrec[src].get("ci95", [None, None])
                        out.append({**base, "model": model, "metric": metric,
                                    "value": val, "ci_low": ci[0], "ci_high": ci[1]})
                # within-scope gaps between families on the matching pairs
                pairs = [("MLP", "ADD"), ("GINE", "MLP")]
                for hi, lo in pairs:
                    if hi not in rec.get("models", {}) or lo not in rec.get("models", {}):
                        continue
                    mh = rec["models"][hi]
                    ml = rec["models"][lo]
                    for metric, src in (("direction_accuracy", "correct"),
                                        ("mae_delta", "abs_err"),
                                        ("rmse_delta", "sq_err")):
                        if src not in mh or src not in ml:
                            continue
                        if metric == "rmse_delta":
                            val = float(np.sqrt(max(mh[src]["point"], 0)) - np.sqrt(max(ml[src]["point"], 0)))
                            ci = None
                        else:
                            val = mh[src]["point"] - ml[src]["point"]
                            ci = ([mh[src]["ci95"][0] - ml[src]["ci95"][1],
                                   mh[src]["ci95"][1] - ml[src]["ci95"][0]]
                                  if "ci95" in mh[src] and "ci95" in ml[src] else None)
                        out.append({**base, "model": f"{hi}-{lo}", "metric": f"{metric}_gap",
                                    "value": val,
                                    "ci_low": ci[0] if ci else None,
                                    "ci_high": ci[1] if ci else None})
    return out


def _point_only_pair(table: dict, preds: dict, inv: np.ndarray) -> dict:
    """Descriptive point estimates with no bootstrap (in-sample MAIN D_check)."""
    k = int(inv.max()) + 1
    # dummy bootstrap with one draw equal to all-ones weights, only to reuse point code
    W = np.ones((1, k), dtype=np.float64)
    # scale weights so the weighted point equals the unweighted point
    res = C.cluster_pair_bootstrap(table, preds, W, inv)
    for key in ("delta_groups", "categories"):
        for rec in res[key].values():
            for mrec in rec.get("models", {}).values():
                for stat in list(mrec.keys()):
                    if isinstance(mrec[stat], dict) and "ci95" in mrec[stat]:
                        del mrec[stat]["ci95"]
    return res


def local_resolution(frozen: dict) -> dict:
    y = np.asarray(C.lipo().y, dtype=np.float64)
    lip = C.lipo()
    X, _ = C.design_check(C.rows()["fit"])
    Xs = X[:, 2:].toarray().astype(np.float32)
    out = {"round_id": C.ROUND_ID, "rule": C.FROZEN["phase_a"]["local_pairs"],
           "sets": {}}
    plans = [
        ("CHECK", "D_check", C.rows()["check"], ["CHECK:ADD-NORM", "CHECK:MLP-NORM", "CHECK:XGB-NORM"]),
        ("MAIN", "official_Valid", np.asarray(lip.rows["valid"], dtype=np.int64),
         ["MAIN:ADD-NORM", "MAIN:MLP-NORM", "MAIN:L-GINE", "MAIN:L-XGB"]),
    ]
    for scope, setname, rows_sel, models in plans:
        preds = {SHORT[m]: frozen[m]["pred"] for m in models}
        side = {}
        for kind in ("count_neighbour", "mmp"):
            if kind == "count_neighbour":
                rec = C.nn_pairs(rows_sel, Xs)
                pairs = rec["pairs"]
            else:
                pool = "check" if scope == "CHECK" else "valid"
                rec = C.mmp_pairs(pool, rows_sel)
                pairs = rec["pairs"]
            res = C.compare_pairset(pairs, preds, y)
            small = [p for p in pairs if abs(p["dy"]) <= 0.25]
            large = [p for p in pairs if abs(p["dy"]) > 2.0]
            res["small_dy_le_0.25"] = C.compare_pairset(small, preds, y) if small else {"n_pairs": 0}
            res["large_dy_gt_2"] = C.compare_pairset(large, preds, y) if large else {"n_pairs": 0}
            res["support_flag"] = ("LOCAL_RESOLUTION_SUPPORT_LIMITED"
                                   if (len(pairs) < 100 or res["n_pairs"] < 100) else "OK")
            res["distance"] = rec.get("distance")
            res["abs_dy_summary"] = rec.get("abs_dy")
            res["n_molecules"] = rec.get("n_molecules")
            res["pairs"] = pairs[:50] if kind == "count_neighbour" else [
                {k: v for k, v in p.items() if k not in ("core",)} for p in pairs]
            side[kind] = res
        out["sets"][setname] = {"scope": scope, "n_rows": int(rows_sel.size), **side}
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.time()
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    frozen = C.frozen_predictions()
    tq = target_quantisation()
    C.write_json(C.ANALYSIS / "target_quantisation.json", tq)
    print("target quantisation written", flush=True)

    rr = resolution_rows(frozen)
    write_csv(C.ANALYSIS / "frozen_prediction_resolution.csv", rr)
    print("resolution rows", len(rr), f"{time.time()-t0:.1f}s", flush=True)

    pr = pair_rows(frozen)
    write_csv(C.ANALYSIS / "frozen_prediction_pair_resolution.csv", pr)
    print("pair rows", len(pr), f"{time.time()-t0:.1f}s", flush=True)

    lr = local_resolution(frozen)
    C.write_json(C.ANALYSIS / "local_resolution.json", lr)
    print("local resolution written", f"{time.time()-t0:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
