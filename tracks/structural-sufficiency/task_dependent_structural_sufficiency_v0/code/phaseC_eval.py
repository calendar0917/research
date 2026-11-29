"""Phase C — unified evaluation, skill gaps and paired scaffold-cluster bootstrap.

Outputs
-------
analysis/main_metrics.csv
analysis/common_metrics.csv
analysis/precision_interactions.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402

SPLIT_ROWS = {"check": C.rows()["check"], "valid": np.asarray(C.lipo().rows["valid"], dtype=np.int64)}
EVIDENCE = {"check": "INTERNAL_CHECK (held out for D_fit models; inspected historically)",
            "valid": "VALID_SELECTED (used for checkpoint selection; not independent confirmation)"}
TARGET_MODELS = {
    "CONT": ["A-CONT", "M-CONT", "G-CONT"],
    "Q4": ["A-Q4", "M-Q4", "G-Q4"],
    "Q2": ["A-Q2", "M-Q2", "G-Q2"],
}
CONST = {r: float(C.target_vector(r)[C.rows()["fit"]].mean()) for r in ("CONT", "Q4", "Q2")}


def load_arm(arm: str, which: str = "best") -> dict:
    d = np.load(C.RUNS / arm / f"{arm}_predictions.npz")
    key = "pred_all_best" if which == "best" else "pred_all_final"
    meta = json.loads((C.RUNS / arm / f"{arm}.json").read_text())
    return {"pred": np.asarray(d[key], dtype=np.float64), "meta": meta,
            "target": C.target_vector(C.TARGET[arm]), "raw": np.asarray(d["raw_y"], dtype=np.float64)}


def skill_from_mse(mse: float, base: float) -> float:
    return float(1.0 - mse / base) if base > 0 else float("nan")


def weighted_skill(y: np.ndarray, p: np.ndarray, w: np.ndarray, const: float) -> float:
    mse = C.weighted_mse(y, p, w)
    base = C.weighted_mse(y, np.full_like(y, const), w)
    return skill_from_mse(mse, base)


def bootstrap_skills(arms: dict[str, dict], split: str, W: np.ndarray, inv: np.ndarray) -> dict:
    rows = SPLIT_ROWS[split]
    out = {}
    for arm, rec in arms.items():
        t = rec["target"]
        y = t[rows]
        p = rec["pred"][rows]
        const = CONST[C.TARGET[arm]]
        mse = C.weighted_mse(y, p, np.ones(rows.size))
        base = C.weighted_mse(y, np.full(rows.size, const), np.ones(rows.size))
        boot = np.array([weighted_skill(y, p, W[b][inv], const) for b in range(W.shape[0])])
        out[arm] = {"mse": mse, "base_mse": base,
                    "skill": skill_from_mse(mse, base),
                    "skill_ci95": [float(np.nanpercentile(boot, 2.5)),
                                   float(np.nanpercentile(boot, 97.5))]}
    return out


def gap_arrays(skills: dict, target: str, W: np.ndarray, inv: np.ndarray,
               arms: dict[str, dict], split: str) -> dict:
    rows = SPLIT_ROWS[split]
    fams = {r: [a for a in TARGET_MODELS[r] if a in arms] for r in TARGET_MODELS}
    # recompute per-draw skills for this target so gaps share the draw
    per = {}
    for arm in fams[target]:
        t = arms[arm]["target"][rows]
        p = arms[arm]["pred"][rows]
        const = CONST[target]
        per[arm] = np.array([weighted_skill(t, p, W[b][inv], const) for b in range(W.shape[0])])
    gap_c = per[f"M-{target}"] - per[f"A-{target}"]
    gap_g = per[f"G-{target}"] - per[f"M-{target}"]
    return {"compute": {"point": float(skills[f"M-{target}"]["skill"] - skills[f"A-{target}"]["skill"]),
                        "ci95": [float(np.nanpercentile(gap_c, 2.5)),
                                 float(np.nanpercentile(gap_c, 97.5))]},
            "graph": {"point": float(skills[f"G-{target}"]["skill"] - skills[f"M-{target}"]["skill"]),
                      "ci95": [float(np.nanpercentile(gap_g, 2.5)),
                               float(np.nanpercentile(gap_g, 97.5))]},
            "_draws": {"compute": gap_c, "graph": gap_g}}


def common_weighted_metrics(arms: dict[str, dict], split: str, W: np.ndarray, inv: np.ndarray) -> dict:
    rows = SPLIT_ROWS[split]
    y = np.asarray(C.lipo().y, dtype=np.float64)[rows]
    b2, b4 = C.target_bins()
    b2 = b2[rows]
    out: dict[str, dict] = {}
    for arm, rec in arms.items():
        p = rec["pred"][rows]
        recm = {}
        point = {"raw_rmse": float(np.sqrt(np.mean((p - y) ** 2))),
                 "raw_mae": float(np.mean(np.abs(p - y))),
                 "raw_bias": float(np.mean(p - y)),
                 "spearman": C.spearman(y, p),
                 "q50_auc": C.binary_auc(y, p, C.Q50)["roc_auc"],
                 "q25_auc": C.binary_auc(y, p, C.Q25)["roc_auc"],
                 "q75_auc": C.binary_auc(y, p, C.Q75)["roc_auc"],
                 "pred_std": float(np.std(p))}
        point["macro_auc"] = float(np.nanmean([point["q25_auc"], point["q50_auc"], point["q75_auc"]]))
        boots = {k: [] for k in ("raw_rmse", "raw_mae", "raw_bias", "spearman",
                                 "q50_auc", "q25_auc", "q75_auc", "macro_auc", "pred_std")}
        for b in range(W.shape[0]):
            w = W[b][inv]
            boots["raw_rmse"].append(C.weighted_rmse(y, p, w))
            boots["raw_mae"].append(C.weighted_mae(y, p, w))
            boots["raw_bias"].append(float(np.sum(w * (p - y)) / np.sum(w)))
            boots["spearman"].append(C.weighted_spearman(y, p, w))
            a25 = C.weighted_auc(y, p, w, C.Q25)
            a50 = C.weighted_auc(y, p, w, C.Q50)
            a75 = C.weighted_auc(y, p, w, C.Q75)
            boots["q25_auc"].append(a25); boots["q50_auc"].append(a50); boots["q75_auc"].append(a75)
            boots["macro_auc"].append(float(np.nanmean([a25, a50, a75])))
            boots["pred_std"].append(float(np.sqrt(np.sum(w * (p - np.sum(w * p) / np.sum(w)) ** 2) / np.sum(w))))
        recm = {}
        for k, v in point.items():
            recm[k] = {"point": v,
                       "ci95": [float(np.nanpercentile(boots[k], 2.5)),
                                float(np.nanpercentile(boots[k], 97.5))]}
        out[arm] = recm
    return out


def pair_resolution(arms: dict[str, dict], split: str, W: np.ndarray, inv: np.ndarray) -> dict:
    rows = SPLIT_ROWS[split]
    table = C.pair_table(rows)
    preds = {a: rec["pred"] for a, rec in arms.items()}
    return C.cluster_pair_bootstrap(table, preds, W, inv)


def main() -> None:
    t0 = time.time()
    arms = {a: load_arm(a, "best") for a in C.ARMS}
    final = {a: load_arm(a, "final") for a in C.ARMS}
    out = {"round_id": C.ROUND_ID, "constant_target_means_d_fit": CONST,
           "splits": {}, "diagnostics": {}, "notes": {}}
    main_rows: list[dict] = []
    common_rows: list[dict] = []

    for split in ("check", "valid"):
        rows = SPLIT_ROWS[split]
        W, inv = C.bootstrap_weights(rows, 1000, 0)
        n_scaf = int(inv.max() + 1)
        # main metrics, best and final
        for ckname, store in (("best", arms), ("final", final)):
            for arm, rec in store.items():
                y_t = rec["target"][rows]
                p = rec["pred"][rows]
                y = np.asarray(C.lipo().y, dtype=np.float64)[rows]
                mse = float(np.mean((p - y_t) ** 2))
                base = float(np.mean((y_t - CONST[C.TARGET[arm]]) ** 2))
                rec_raw = C.reg_metrics(y, p)
                ab = C.auc_bundle(y, p)
                main_rows.append({
                    "split": split, "evidence": EVIDENCE[split], "arm": arm,
                    "family": C.FAMILY[arm], "target": C.TARGET[arm], "checkpoint": ckname,
                    "n": int(rows.size), "parameters": rec["meta"]["parameters"],
                    "best_epoch": rec["meta"]["best_epoch"], "wall_clock_seconds": rec["meta"]["wall_clock_seconds"],
                    "native_mse": mse, "native_rmse": float(np.sqrt(mse)),
                    "native_mae": float(np.mean(np.abs(p - y_t))),
                    "constant_mse": base, "skill_native": skill_from_mse(mse, base),
                    "raw_rmse": rec_raw["rmse"], "raw_mae": rec_raw["mae"],
                    "raw_bias": rec_raw["bias"], "spearman": rec_raw["spearman"],
                    "kendall_tau_b": rec_raw["kendall_tau_b"],
                    "q50_auc": ab["auc_q50_roc_auc"], "macro_auc": ab["auc_macro"],
                    "pred_std": rec_raw["pred_std"], "label_std": rec_raw["label_std"],
                })
        # skills / gaps / interactions (best arms)
        skills = bootstrap_skills(arms, split, W, inv)
        gaps = {}
        for target in ("CONT", "Q4", "Q2"):
            gaps[target] = gap_arrays(skills, target, W, inv, arms, split)
        inter = {}
        for key in ("compute", "graph"):
            d_cont = gaps["CONT"]["_draws"][key]
            d_q2 = gaps["Q2"]["_draws"][key]
            d_q4 = gaps["Q4"]["_draws"][key]
            for tgt, arr, point in (
                    ("CONT_vs_Q2", d_cont - d_q2,
                     gaps["CONT"][key]["point"] - gaps["Q2"][key]["point"]),
                    ("CONT_vs_Q4", d_cont - d_q4,
                     gaps["CONT"][key]["point"] - gaps["Q4"][key]["point"]),
                    ("Q4_vs_Q2", d_q4 - d_q2,
                     gaps["Q4"][key]["point"] - gaps["Q2"][key]["point"])):
                inter.setdefault(key, {})[tgt] = {
                    "point": float(point),
                    "ci95": [float(np.nanpercentile(arr, 2.5)),
                             float(np.nanpercentile(arr, 97.5))]}
        out["splits"][split] = {
            "n": int(rows.size), "n_scaffolds": n_scaf, "evidence": EVIDENCE[split],
            "constant_mse": {t: float(np.mean((C.target_vector(t)[rows] - CONST[t]) ** 2))
                             for t in ("CONT", "Q4", "Q2")},
            "skills": skills,
            "gaps": {t: {k: {kk: vv for kk, vv in rec.items() if not kk.startswith("_")}
                         for k, rec in gaps[t].items()} for t in gaps},
            "interactions": inter,
            "bootstrap": {"n": 1000, "seed": 0, "cluster": "Murcko scaffold",
                          "method": "paired multinomial cluster weights, same draws all arms"},
        }
        # common metrics long format
        cm = common_weighted_metrics(arms, split, W, inv)
        for arm, rec in cm.items():
            for metric, val in rec.items():
                common_rows.append({"split": split, "evidence": EVIDENCE[split],
                                    "arm": arm, "family": C.FAMILY[arm],
                                    "target": C.TARGET[arm], "metric": metric,
                                    "value": val["point"], "ci_low": val["ci95"][0],
                                    "ci_high": val["ci95"][1], "n": int(rows.size)})
        # pair categories + delta curves
        pr = pair_resolution(arms, split, W, inv)
        for gtype, key in (("delta", "delta_groups"), ("category", "categories")):
            for gname, g in pr[key].items():
                if g.get("n_pairs", 0) == 0:
                    continue
                for arm, mrec in g["models"].items():
                    for metric, src in (("direction_accuracy", "correct"),
                                        ("delta_mae", "abs_err"),
                                        ("delta_rmse", "sq_err")):
                        if src not in mrec:
                            continue
                        if metric == "delta_rmse":
                            val = float(np.sqrt(max(mrec[src]["point"], 0)))
                            ci = [float(np.sqrt(max(mrec[src]["ci95"][0], 0))),
                                  float(np.sqrt(max(mrec[src]["ci95"][1], 0)))]
                        else:
                            val = mrec[src]["point"]
                            ci = mrec[src]["ci95"]
                        common_rows.append({"split": split, "evidence": EVIDENCE[split],
                                            "arm": arm, "family": C.FAMILY[arm],
                                            "target": C.TARGET[arm],
                                            "metric": f"pair_{gtype}_{gname}_{metric}",
                                            "value": val, "ci_low": ci[0], "ci_high": ci[1],
                                            "n": g["n_pairs"]})
                    if gname != "d=0" and "amplitude_ratio" in mrec:
                        v = mrec["amplitude_ratio"]
                        common_rows.append({"split": split, "evidence": EVIDENCE[split],
                                            "arm": arm, "family": C.FAMILY[arm],
                                            "target": C.TARGET[arm],
                                            "metric": f"pair_{gtype}_{gname}_amplitude_ratio",
                                            "value": v["point"], "ci_low": v["ci95"][0],
                                            "ci_high": v["ci95"][1], "n": g["n_pairs"]})
        print(f"{split}: bootstrap + pair curves done {time.time()-t0:.1f}s", flush=True)

    # diagnostics C5
    for arm, rec in arms.items():
        m = rec["meta"]
        bm = m["best_metrics"]; fm = m["final_metrics"]
        out["diagnostics"][arm] = {
            "parameters": m["parameters"], "best_epoch": m["best_epoch"],
            "wall_clock_seconds": m["wall_clock_seconds"],
            "fit_native_mse_best": bm["fit_native_mse"],
            "check_native_mse_best": bm["check_native_mse"],
            "train_raw_rmse_best": bm["train_raw_rmse"],
            "check_raw_rmse_best": bm["check_raw_rmse"],
            "check_minus_fit_native_mse": bm["check_native_mse"] - bm["fit_native_mse"],
            "best_vs_final_check_native_rmse": [bm["check_native_rmse"], fm["check_native_rmse"]],
            "best_vs_final_valid_native_rmse": [bm["valid_native_rmse"], fm["valid_native_rmse"]],
            "check_pred_std_best": bm["check_pred_std"],
            "fit_pred_std_best": bm["fit_pred_std"],
            "epochs": len(m["curve"]),
        }
    out["notes"] = {
        "skill": "1 - MSE_r(model)/MSE_r(D_fit target mean); different target difficulties are not equated",
        "interaction": "Gap(CONT)-Gap(Q2) computed on paired scaffold draws; descriptive, not a causal decomposition",
        "single_seed": "bootstrap describes evaluation-set uncertainty only, not training randomness",
        "check_vs_valid": "D_check primary; Valid used for checkpoint selection and is same-direction support",
    }
    C.write_json(C.ANALYSIS / "precision_interactions.json", out)
    write_csv(C.ANALYSIS / "main_metrics.csv", main_rows)
    write_csv(C.ANALYSIS / "common_metrics.csv", common_rows)
    print(f"wrote main_metrics ({len(main_rows)}), common_metrics ({len(common_rows)}) "
          f"and precision_interactions {time.time()-t0:.1f}s", flush=True)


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


if __name__ == "__main__":
    main()
