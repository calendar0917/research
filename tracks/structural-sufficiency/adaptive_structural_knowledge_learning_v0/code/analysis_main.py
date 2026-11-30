"""ASKL-v0 analysis: main metrics, paired scaffold-cluster contrasts, strata, figures.

Every number written here is recomputed from the machine-readable run artefacts
(``runs/<dataset>/<arm>_seed*/summary.json`` + ``chosen_predictions.npz``); no
number is typed by hand.  D_check is the development split; Official Valid is
reported separately and never used for selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D

CONTRASTS = {
    "hiv": [
        ("A-CORE-DROP", "A-CORE"), ("A-ALL-DROP", "A-ALL"),
        ("A-ALL", "A-CORE"), ("A-CORE-RIDGE", "A-CORE"), ("A-ALL-RIDGE", "A-ALL"),
        ("A-CORE-L2", "A-CORE"), ("A-ALL-L2", "A-ALL"), ("A-ALL-L2", "A-CORE-L2"),
        ("B-RAW", "A-ALL"), ("B-DETAIL", "B-RAW"), ("B-RESOLUTION", "B-DETAIL"),
        ("B-RESOLUTION", "B-ERASE"), ("B-DETAIL", "A-ALL"), ("B-DETAIL", "A-CORE-L2"),
        ("PAIR-REAL", "POINT"), ("PAIR-NULL", "POINT"), ("PAIR-REAL", "PAIR-NULL"),
        ("POINT", "A-CORE"),
        ("SELECT-TASK", "SELECT-RANDOM"), ("SELECT-TASK", "SELECT-FREQ"),
        ("SELECT-FREQ", "SELECT-RANDOM"), ("SELECT-TASK", "B-RESOLUTION"),
        ("SCALE50-A-CORE", "A-CORE"), ("SCALE50-A-ALL", "A-ALL"),
    ],
    "lipo": [
        ("A-CORE-DROP", "A-CORE"), ("A-ALL-DROP", "A-ALL"),
        ("A-ALL", "A-CORE"), ("A-CORE-RIDGE", "A-CORE"), ("A-ALL-RIDGE", "A-ALL"),
        ("A-CORE-L2", "A-CORE"), ("A-ALL-L2", "A-ALL"), ("A-ALL-L2", "A-CORE-L2"),
        ("B-RAW", "A-ALL"), ("B-DETAIL", "B-RAW"), ("B-RESOLUTION", "B-DETAIL"),
        ("B-RESOLUTION", "B-ERASE"), ("B-DETAIL", "A-ALL"), ("B-DETAIL", "A-ALL-L2"),
        ("PAIR-REAL", "POINT"), ("PAIR-NULL", "POINT"), ("PAIR-REAL", "PAIR-NULL"),
        ("POINT", "A-CORE"),
        ("SELECT-TASK", "SELECT-FREQ"), ("SELECT-TASK", "SELECT-RANDOM"),
        ("SELECT-FREQ", "SELECT-RANDOM"), ("SELECT-TASK", "B-RESOLUTION"),
        ("SCALE50-A-CORE", "A-CORE"),
    ],
}
FIXED = {"hiv": (1, 2, 5, 10, 20, 50), "lipo": (10, 30, 60, 120, 240)}


SKIP_PREFIX = ("REFIT-", "CALIB-")


def _runs(dataset: str) -> dict[str, dict]:
    out = {}
    for d in sorted((K.RUNS / dataset).glob("*")):
        p = d / "summary.json"
        if p.is_file() and not d.name.startswith(SKIP_PREFIX) and "_seed1" not in d.name:
            s = K.read_json(p)
            s["_dir"] = d
            out[d.name.replace("_seed0", "").replace("_seed1", "") +
                ("" if "_seed0" in d.name else ("_seed1" if "_seed1" in d.name else ""))] = s
    return out


def _preds(summary: dict) -> dict[str, np.ndarray] | None:
    p = Path(summary["_dir"]) / "chosen_predictions.npz"
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: np.asarray(z[k], np.float64) for k in z.files}


def _metric(summary: dict, tag: str) -> dict:
    if "check" in summary and isinstance(summary["check"], dict):
        return summary[tag] if tag in summary else {}
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    args = ap.parse_args()
    names = ["hiv", "lipo"] if args.dataset == "all" else [args.dataset]
    rows, contrasts_all, strata_rows = [], {}, []
    for ds in names:
        b = D.Bundle(ds)
        runs = _runs(ds)
        boot = K.ClusterBootstrap(b.scaffold[b.check], n_boot=K.N_BOOT, seed=K.SEED)
        boot_valid = K.ClusterBootstrap(b.scaffold[b.valid], n_boot=K.N_BOOT, seed=K.SEED)
        for arm, s in sorted(runs.items()):
            pred = _preds(s)
            row = {"dataset": ds, "arm": arm, "kind": s.get("kind", s.get("spec", {}).get("kind", "")),
                   "n_params": s.get("n_params"), "best_epoch": s.get("best_epoch"),
                   "epochs": s.get("epochs"), "seconds": s.get("seconds"),
                   "seed": s.get("seed"), "run_dir": K.rel(s["_dir"])}
            fin = s.get("final") or {}
            for k in ("check_roc_auc", "check_ap", "check_rmse", "check_mae", "check_spearman",
                      "valid_roc_auc", "valid_ap", "valid_rmse", "valid_mae", "valid_spearman",
                      "fit_roc_auc", "fit_ap", "fit_rmse", "fit_mae", "fit_spearman",
                      "task_loss", "penalty"):
                if k in fin:
                    row[f"final_{k}"] = fin[k]
            if pred is not None:
                ychk = b.y[b.check]
                yval = b.y[b.valid]
                if ds == "hiv":
                    mchk = K.auc_ap(ychk, K.sigmoid(pred["check_logit"]))
                    mval = K.auc_ap(yval, K.sigmoid(pred["valid_logit"]))
                    row.update({"check_roc_auc": mchk["roc_auc"], "check_ap": mchk["ap"],
                                "valid_roc_auc": mval["roc_auc"], "valid_ap": mval["ap"],
                                "check_bce": K.bce(ychk, pred["check_logit"]),
                                "valid_bce": K.bce(yval, pred["valid_logit"])})
                else:
                    row.update({"check_rmse": K.rmse(ychk, pred["check"]),
                                "check_mae": K.mae(ychk, pred["check"]),
                                "check_spearman": K.spearman(ychk, pred["check"]),
                                "valid_rmse": K.rmse(yval, pred["valid"]),
                                "valid_mae": K.mae(yval, pred["valid"]),
                                "valid_spearman": K.spearman(yval, pred["valid"])})
            rows.append(row)
        # ---- paired contrasts -------------------------------------------
        res = {}
        for cand, base in CONTRASTS[ds]:
            if cand not in runs or base not in runs:
                continue
            pc, pb = _preds(runs[cand]), _preds(runs[base])
            if pc is None or pb is None:
                continue
            if ds == "hiv":
                chk = boot.paired_auc_ap(b.y[b.check], pb["check_logit"], pc["check_logit"])
                val = boot_valid.paired_auc_ap(b.y[b.valid], pb["valid_logit"],
                                               pc["valid_logit"])
            else:
                chk = boot.paired_rmse(b.y[b.check], pb["check"], pc["check"])
                val = boot_valid.paired_rmse(b.y[b.valid], pb["valid"], pc["valid"])
            res[f"{cand} vs {base}"] = {"candidate": cand, "baseline": base,
                                        "check": chk, "valid": val}
        contrasts_all[ds] = res
        # ---- support strata (fit-frozen thresholds) ----------------------
        prop = b.proportions()
        fit_vis = b.has_f_param
        mass = np.asarray(b.xF.sum(axis=0)).ravel()
        unseen_mass = mass * (~fit_vis)
        row_unseen = np.asarray(b.xF.multiply((~fit_vis)[None, :]).sum(axis=1)).ravel()
        row_vis = np.asarray(b.xF.sum(axis=1)).ravel()
        frac_unseen = np.divide(row_unseen, np.maximum(row_vis, 1e-12))
        core_mass = np.asarray(b.core.sum(axis=1)).ravel()
        frac_core = np.divide(core_mass, np.maximum(row_vis, 1e-12))
        for split, rows_idx in (("check", b.check), ("valid", b.valid)):
            if rows_idx.size == 0:
                continue
            atom_q = np.quantile(b.n_atoms[b.fit], [0.25, 0.5, 0.75])
            unseen_q = np.quantile(frac_unseen[b.fit], [0.25, 0.5, 0.75])
            for arm, s in sorted(runs.items()):
                pred = _preds(s)
                if pred is None:
                    continue
                p = (K.sigmoid(pred[f"{split}_logit"]) if ds == "hiv" else pred[split])
                y = b.y[rows_idx]
                for name, q, values in (("atom_count", atom_q, b.n_atoms[rows_idx]),
                                        ("unseen_full_mass", unseen_q, frac_unseen[rows_idx]),
                                        ("core_mass_frac", np.quantile(frac_core[b.fit],
                                                                       [0.25, 0.5, 0.75]),
                                         frac_core[rows_idx])):
                    buckets = np.digitize(values, q)
                    for bi in np.unique(buckets):
                        sel = buckets == bi
                        if sel.sum() < 15:
                            continue
                        rec = {"dataset": ds, "split": split, "arm": arm, "stratum": name,
                               "bucket": int(bi), "n": int(sel.sum()),
                               "n_scaffolds": int(np.unique(b.scaffold[rows_idx][sel]).size)}
                        if ds == "hiv":
                            mm = K.auc_ap(y[sel], p[sel])
                            rec.update({"roc_auc": mm["roc_auc"], "ap": mm["ap"],
                                        "pos": int(y[sel].sum())})
                        else:
                            rec.update({"rmse": K.rmse(y[sel], p[sel]),
                                        "mae": K.mae(y[sel], p[sel]),
                                        "target_mean": float(y[sel].mean())})
                        strata_rows.append(rec)
    # fixed-epoch table (protocol 5.6) - checkpoint-independent view
    fx = []
    for ds in names:
        for arm, s in sorted(_runs(ds).items()):
            for r in (s.get("history") or []):
                if r["epoch"] not in FIXED[ds]:
                    continue
                rec = {"dataset": ds, "arm": arm, "epoch": r["epoch"],
                       "task_loss": r.get("task_loss"), "penalty": r.get("penalty")}
                for k, v in r.items():
                    if k.startswith(("fit_", "check_", "valid_")):
                        rec[k] = v
                fx.append(rec)
    K.write_csv(K.ANALYSIS / "fixed_epoch_metrics.csv", fx)
    K.write_csv(K.ANALYSIS / "main_metrics.csv", rows)
    K.write_json(K.ANALYSIS / "paired_contrasts.json", contrasts_all)
    K.write_csv(K.ANALYSIS / "support_stratified_metrics.csv", strata_rows)
    print(json.dumps({ds: sorted(contrasts_all[ds].keys()) for ds in contrasts_all}, indent=1))


if __name__ == "__main__":
    main()
