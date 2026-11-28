"""Phase 4 — unified evaluation, paired cluster bootstrap and frozen decision rules.

Every arm is scored from its own prediction file so the table cannot drift from the
artefacts.  Pair direction accuracy is recomputed on the molecule-disjoint pool with a
core-clustered bootstrap; the Train pool additionally gets a scaffold-clustered bootstrap
so the reader can see how much of the apparent precision comes from re-using chemotypes.

Effect-size references (frozen before the interventions):
    HIV AUC 0.01 | Lipo RMSE 0.03 | pair direction 3 pp | Lipo diff-MAE 5% relative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import phase2_pairs as P
import usk_common as K

ALLOW = {"hiv": ("ADD-NN", "MLP", "ADD-TREE", "XGB-ALL", "LINEAR", "COUNT-ALL", "LCRC-A",
                "H-", "A-"),
         "lipo": ("L-",)}
EFFECT = {"auc": 0.01, "rmse": 0.03, "direction_pp": 0.03, "diff_mae_rel": 0.05}



def _split_metrics(dataset: str, y: np.ndarray, z: np.ndarray, rows: dict) -> dict:
    if dataset == "hiv":
        return {s: K.hiv_metrics(y[rows[s]], z[rows[s]]) for s in K.SPLITS}
    return {s: K.reg_metrics(y[rows[s]], z[rows[s]]) for s in K.SPLITS}


def direction_accuracy(dataset: str, y: np.ndarray, preds: np.ndarray,
                       pairs: dict, keep: np.ndarray) -> dict:
    a, b = pairs["g_a"][keep], pairs["g_b"][keep]
    za, zb = preds[a], preds[b]
    ok = np.isfinite(za) & np.isfinite(zb)
    a, b, za, zb = a[ok], b[ok], za[ok], zb[ok]
    cores = pairs["core"][keep][ok]
    if dataset == "hiv":
        return P.pair_metrics_hiv(y[np.stack([a, b])], zb - za, cores, None)
    return P.pair_metrics_lipo(y[np.stack([a, b])], zb - za, cores)


def scaffold_cluster_bootstrap(dataset: str, y: np.ndarray, preds: np.ndarray,
                               pairs: dict, keep: np.ndarray, rng_seed: int = K.SEED) -> dict:
    """Direction accuracy with a *scaffold* cluster bootstrap on the Train pool."""
    if dataset != "hiv":
        return {}
    scaf = K.HIV().scaffold
    a, b = pairs["g_a"][keep], pairs["g_b"][keep]
    dy = np.sign(np.round(y[b] - y[a]))
    disc = dy != 0
    if not disc.any():
        return {}
    correct = (np.sign(preds[b][disc] - preds[a][disc]) == dy[disc]).astype(float)
    clusters = np.array([min(scaf[x], scaf[y]) for x, y in zip(a[disc], b[disc])])
    boot = K.bootstrap_ci(correct, clusters, lambda v: float(v.mean()), n_boot=1000,
                          seed=rng_seed)
    return {"scaffold_cluster_n": boot["n_clusters"], "scaffold_ci": [boot["lo"], boot["hi"]],
            "scaffold_micro": float(correct.mean())}


def paired_bootstrap_direction(dataset: str, y: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                               pairs: dict, keep: np.ndarray, n_boot: int = 1000) -> dict:
    a, b = pairs["g_a"][keep], pairs["g_b"][keep]
    if dataset == "hiv":
        dy = np.sign(np.round(y[b] - y[a]))
    else:
        dy = y[b] - y[a]
    disc = dy != 0 if dataset == "hiv" else np.abs(dy) >= 0.5
    a, b, dy = a[disc], b[disc], dy[disc]
    c1 = (np.sign(p1[b] - p1[a]) == np.sign(dy)).astype(float)
    c2 = (np.sign(p2[b] - p2[a]) == np.sign(dy)).astype(float)
    d = c1 - c2
    cores = pairs["core"][keep][disc]
    uniq, inv = np.unique(cores, return_inverse=True)
    rng = np.random.default_rng(K.SEED)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, uniq.size, uniq.size)
        mask = np.concatenate([np.flatnonzero(inv == p) for p in pick])
        stats[i] = d[mask].mean()
    return {"mean_diff": float(d.mean()), "ci": [float(np.percentile(stats, 2.5)),
                                                float(np.percentile(stats, 97.5))],
            "n_pairs": int(d.size), "n_clusters": int(uniq.size),
            "acc_1": float(c1.mean()), "acc_2": float(c2.mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    dataset = args.dataset
    data = K.HIV() if dataset == "hiv" else K.Lipo()
    y = np.asarray(data.y, dtype=np.float64)
    rows = data.rows
    preds = P.model_predictions(dataset, data.n)
    split_rows: dict[str, dict[str, np.ndarray]] = {
        a: {s: np.asarray(rows[s]) for s in K.SPLITS} for a in preds}
    # every arm that saved a prediction file, whatever its directory
    allow = ALLOW[dataset]
    for d in ("models", "diag", "interventions", "probe"):
        for f in sorted((K.RUNS / d).glob("*_predictions.npz")):
            z = dict(np.load(f, allow_pickle=True))
            arm = str(z.get("arm", f.name.replace("_predictions.npz", "")))
            if arm in preds or not any(arm.startswith(p) for p in allow):
                continue
            v = np.full(data.n, np.nan)
            ok = True
            for s in K.SPLITS:
                rr = np.asarray(z[f"rows_{s}"], dtype=np.int64)
                if rr.min() < 0 or rr.max() >= data.n:
                    ok = False
                    break
                v[rr] = z[f"pred_{s}"]
            if ok and np.isfinite(v).any():
                preds[arm] = v
                split_rows[arm] = {s: np.asarray(z[f"rows_{s}"], dtype=np.int64)
                                   for s in K.SPLITS}
    pairs = P.orient(P.load_pairs(dataset))
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    check_set = set(np.asarray(internal[f"{dataset}_check"]).tolist())
    fit_set = set(np.asarray(internal[f"{dataset}_fit"]).tolist())
    in_check = np.array([a in check_set and b in check_set
                         for a, b in zip(pairs["g_a"], pairs["g_b"])])
    in_fit = np.array([a in fit_set and b in fit_set
                       for a, b in zip(pairs["g_a"], pairs["g_b"])])
    disjoint = P.molecule_disjoint_mask(pairs["g_a"], pairs["g_b"])
    pools = {"train_molecule_disjoint": disjoint,
             "check": in_check,
             "check_molecule_disjoint": in_check & disjoint,
             "fit": in_fit}
    metrics_rows, pair_rows = [], []
    for arm, z in preds.items():
        if not np.isfinite(z[rows["train"]]).any():
            continue
        own = split_rows.get(arm, {s: np.asarray(rows[s]) for s in K.SPLITS})
        is_diag = not np.array_equal(np.sort(own["train"]), np.sort(rows["train"]))
        for s in K.SPLITS:
            label = {"train": "TRAIN", "valid": "VALID",
                     "test": "EXPOSED_DEVELOPMENT_TEST"}[s]
            if is_diag and s == "valid":
                label = "INTERNAL_CHECK"
            n_rows = int(own[s].size)
            m = ((K.hiv_metrics(y[own[s]], z[own[s]]) if dataset == "hiv"
                  else K.reg_metrics(y[own[s]], z[own[s]])) if n_rows else {})
            for k, v in m.items():
                if isinstance(v, (int, float, np.floating)) and np.isfinite(v):
                    metrics_rows.append({"dataset": dataset, "arm": arm, "split": s,
                                         "metric": k, "value": float(v), "n": n_rows,
                                         "evidence_label": label,
                                         "selection_used": bool(s == "valid")})
        for pool, mask in pools.items():
            d = direction_accuracy(dataset, y, z, pairs, mask)
            row = {"dataset": dataset, "arm": arm, "pool": pool}
            row.update({k: v for k, v in d.items() if not isinstance(v, (list, dict))})
            if "direction_accuracy_micro_ci" in d:
                row["ci_lo"], row["ci_hi"] = d["direction_accuracy_micro_ci"]
            if pool == "train_molecule_disjoint":
                row.update(scaffold_cluster_bootstrap(dataset, y, z, pairs, mask))
            if "diff_mae" in d:
                row["diff_mae"] = d["diff_mae"]
            pair_rows.append(row)
    import csv

    def _write(path: Path, rows: list[dict]) -> None:
        keys = sorted({k for r in rows for k in r})
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    _write(K.ANALYSIS / f"main_metrics_{dataset}.csv", metrics_rows)
    _write(K.ANALYSIS / f"pair_metrics_unified_{dataset}.csv", pair_rows)
    merged_m, merged_p = [], []
    for ds in ("hiv", "lipo"):
        for name, sink in ((f"main_metrics_{ds}.csv", merged_m),
                           (f"pair_metrics_unified_{ds}.csv", merged_p)):
            f = K.ANALYSIS / name
            if f.exists():
                with f.open() as fh:
                    sink.extend(list(csv.DictReader(fh)))
    _write(K.ANALYSIS / "main_metrics.csv", merged_m)
    _write(K.ANALYSIS / "pair_metrics_unified.csv", merged_p)

    contrasts: dict[str, dict] = {}
    arms_have = set(preds)

    def add_contrast(name: str, a1: str, a2: str, metric: str, split: str) -> None:
        if a1 not in arms_have or a2 not in arms_have:
            return
        key = "roc_auc" if dataset == "hiv" else "rmse"
        if metric != key:
            return
        z1, z2 = preds[a1][rows[split]], preds[a2][rows[split]]
        if dataset == "hiv":
            v1, v2 = K.roc_auc(y[rows[split]], z1), K.roc_auc(y[rows[split]], z2)
            boot = _paired_auc(y[rows[split]], z1, z2)
        else:
            v1, v2 = K.reg_metrics(y[rows[split]], z1)["rmse"], K.reg_metrics(y[rows[split]], z2)["rmse"]
            boot = _paired_rmse(y[rows[split]], z1, z2)
        ref = EFFECT["auc"] if dataset == "hiv" else EFFECT["rmse"]
        contrasts[name] = {"arm_a": a1, "arm_b": a2, "split": split, "metric": key,
                           "value_a": float(v1), "value_b": float(v2),
                           "diff_a_minus_b": float(v1 - v2),
                           "ci": boot["ci"], "n_boot": boot["n_boot"],
                           "ci_unit": boot["unit"], "effect_reference": ref,
                           "exceeds_reference": bool(abs(v1 - v2) >= ref),
                           "direction_favours": (a1 if ((v1 > v2) if dataset == "hiv" else (v1 < v2))
                                                 else a2)}

    for a1, a2 in (("H-GINE", "ADD-NN"), ("XGB-ALL", "ADD-NN"), ("H-FITVOCAB", "ADD-NN"),
                   ("A-REAL", "A-NULL"), ("A-REAL", "A-POINT"), ("A-NULL", "A-POINT"),
                   ("ADD-NN", "XGB-ALL")):
        for split in ("valid", "test"):
            add_contrast(f"{a1}_vs_{a2}_{split}", a1, a2, "roc_auc", split)
    if dataset == "lipo":
        for a1, a2 in (("L-JOINT", "L-ADD"), ("L-GINE", "L-ADD"), ("L-FITVOCAB", "L-ADD")):
            for split in ("valid", "test"):
                add_contrast(f"{a1}_vs_{a2}_{split}", a1, a2, "rmse", split)

    pair_contrasts = {}
    if "A-REAL" in arms_have and "A-NULL" in arms_have:
        for pool, mask in (("check_molecule_disjoint", in_check & disjoint),
                           ("train_molecule_disjoint", disjoint)):
            pair_contrasts[f"A-REAL_vs_A-NULL_{pool}"] = paired_bootstrap_direction(
                dataset, y, preds["A-REAL"], preds["A-NULL"], pairs, mask)
            pair_contrasts[f"A-REAL_vs_A-POINT_{pool}"] = paired_bootstrap_direction(
                dataset, y, preds["A-REAL"], preds["A-POINT"], pairs, mask)
    if dataset == "hiv" and "ADD-NN" in arms_have and "XGB-ALL" in arms_have:
        for pool, mask in (("check_molecule_disjoint", in_check & disjoint),
                           ("train_molecule_disjoint", disjoint)):
            pair_contrasts[f"ADD-NN_vs_XGB-ALL_{pool}"] = paired_bootstrap_direction(
                dataset, y, preds["ADD-NN"], preds["XGB-ALL"], pairs, mask)
    payload = {"round_id": K.ROUND_ID, "dataset": dataset, "effect_references": EFFECT,
               "split_contrasts": contrasts, "pair_contrasts": pair_contrasts,
               "pair_contrast_notes": {
                   "unit": "core cluster (molecule-disjoint pool); endpoints never repeat a "
                           "molecule, so the pool is also mutation-disjoint by construction",
                   "direction_pp_reference": EFFECT["direction_pp"]}}
    K.write_json(K.ANALYSIS / f"contrasts_{dataset}.json", payload)
    print(f"[4] {dataset} arms={len(arms_have)} metrics_rows={len(metrics_rows)} "
          f"pair_rows={len(pair_rows)} contrasts={len(contrasts)}", flush=True)


def _paired_auc(y: np.ndarray, z1: np.ndarray, z2: np.ndarray, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(K.SEED)
    n = y.size
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if ys.min() == ys.max():
            vals[i] = np.nan
            continue
        vals[i] = K.roc_auc(ys, z1[idx]) - K.roc_auc(ys, z2[idx])
    vals = vals[np.isfinite(vals)]
    return {"ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "n_boot": int(vals.size), "unit": "molecule"}


def _paired_rmse(y: np.ndarray, z1: np.ndarray, z2: np.ndarray, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(K.SEED)
    n = y.size
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = (K.reg_metrics(y[idx], z1[idx])["rmse"]
                   - K.reg_metrics(y[idx], z2[idx])["rmse"])
    return {"ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "n_boot": int(n_boot), "unit": "molecule"}


if __name__ == "__main__":
    main()
