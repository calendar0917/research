"""Phase 2 — global metrics, representation/readout contrasts and size-group pairs."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K
from phase1_pairs import pair_key

HIV_MAIN = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY",
            "XGB-ALL", "COUNT-ALL", "LINEAR", "ADD-TREE", "LCRC-A", "H-GINE"]
HIV_CHECK = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY",
             "XGB-NORM", "LINEAR-FIT"]
LIPO_MAIN = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY",
             "L-ADD", "L-JOINT", "L-XGB", "L-GINE"]
LIPO_CHECK = ["ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY", "XGB-NORM"]
REF = {"XGB-ALL", "COUNT-ALL", "LINEAR", "ADD-TREE", "LCRC-A", "H-GINE",
       "L-ADD", "L-JOINT", "L-XGB", "L-GINE"}


def load_arm(dataset: str, scope: str, arm: str) -> np.ndarray:
    z = np.load(K.RUNS / dataset / scope / arm / f"{arm}_predictions.npz", allow_pickle=True)
    return np.asarray(z["pred_all"], dtype=np.float64)


def models_for(dataset: str, scope: str) -> dict[str, np.ndarray]:
    names = {"hiv": {"main": HIV_MAIN, "check": HIV_CHECK},
             "lipo": {"main": LIPO_MAIN, "check": LIPO_CHECK}}[dataset][scope]
    out: dict[str, np.ndarray] = {}
    frozen = K.frozen_predictions(dataset) if scope == "main" else {}
    for arm in names:
        if arm in frozen:
            if np.isfinite(frozen[arm]).all():
                out[arm] = frozen[arm]
            continue
        try:
            z = load_arm(dataset, scope, arm)
            if np.isfinite(z).all():
                out[arm] = z
        except FileNotFoundError:
            print(f"[global] missing {dataset}/{scope}/{arm}", flush=True)
    return out


def metric(dataset: str, y: np.ndarray, z: np.ndarray) -> dict[str, float]:
    return (K.U.hiv_metrics(y, z) if dataset == "hiv" else K.U.reg_metrics(y, z))


def point_metric(dataset: str, y: np.ndarray, z: np.ndarray) -> float:
    return metric(dataset, y, z)["roc_auc" if dataset == "hiv" else "rmse"]


def boot_metric_diff(dataset: str, y: np.ndarray, za: np.ndarray, zb: np.ndarray,
                     groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    uniq, inv = np.unique(groups, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    point = point_metric(dataset, y, za) - point_metric(dataset, y, zb)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        vals[b] = point_metric(dataset, y[idx], za[idx]) - point_metric(dataset, y[idx], zb[idx])
    return {"point": float(point), "lo": float(np.quantile(vals, 0.025)),
            "hi": float(np.quantile(vals, 0.975)), "n_boot": n_boot,
            "n_clusters": int(uniq.size)}


def boot_did(dataset: str, y: np.ndarray, z_an: np.ndarray, z_ar: np.ndarray,
             z_mn: np.ndarray, z_mr: np.ndarray, groups: np.ndarray,
             n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    uniq, inv = np.unique(groups, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)

    def did(idx):
        return ((point_metric(dataset, y[idx], z_ar[idx]) - point_metric(dataset, y[idx], z_an[idx]))
                - (point_metric(dataset, y[idx], z_mr[idx]) - point_metric(dataset, y[idx], z_mn[idx])))
    point = did(np.arange(y.size))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        vals[b] = did(idx)
    return {"point": float(point), "lo": float(np.quantile(vals, 0.025)),
            "hi": float(np.quantile(vals, 0.975)), "n_boot": n_boot,
            "n_clusters": int(uniq.size)}


def pair_acc(dataset: str, dy: np.ndarray, dz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "hiv":
        sel = dy != 0
        sign = np.sign(dy[sel])
        c = np.where(np.sign(dz[sel]) == sign, 1.0, 0.0)
        c = np.where(np.sign(dz[sel]) == 0, 0.5, c)
        return sel, c
    sel = np.abs(dy) >= 0.5
    c = (np.sign(dz[sel]) == np.sign(dy[sel])).astype(float)
    c = np.where(np.sign(dz[sel]) == 0, 0.5, c)
    return sel, c


def pair_boot_diff(dataset: str, dy: np.ndarray, dza: np.ndarray, dzb: np.ndarray,
                   cores: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    sel, ca = pair_acc(dataset, dy, dza)
    _, cb = pair_acc(dataset, dy, dzb)
    if sel.sum() == 0:
        return {"point": None, "lo": None, "hi": None, "n_eval": 0, "n_clusters": 0}
    cl = cores[sel]
    uniq, inv = np.unique(cl, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        vals[b] = ca[idx].mean() - cb[idx].mean()
    return {"point": float(ca.mean() - cb.mean()), "lo": float(np.quantile(vals, 0.025)),
            "hi": float(np.quantile(vals, 0.975)), "n_eval": int(sel.sum()),
            "n_clusters": int(uniq.size)}


def pair_boot_did(dataset: str, dy: np.ndarray, d_an: np.ndarray, d_ar: np.ndarray,
                  d_mn: np.ndarray, d_mr: np.ndarray, cores: np.ndarray,
                  n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    sel, can = pair_acc(dataset, dy, d_an)
    _, car = pair_acc(dataset, dy, d_ar)
    _, cmn = pair_acc(dataset, dy, d_mn)
    _, cmr = pair_acc(dataset, dy, d_mr)
    if sel.sum() == 0:
        return {"point": None, "lo": None, "hi": None, "n_eval": 0, "n_clusters": 0}
    cl = cores[sel]
    uniq, inv = np.unique(cl, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)

    def did(idx):
        return ((car[idx].mean() - can[idx].mean())
                - (cmr[idx].mean() - cmn[idx].mean()))
    point = did(np.arange(can.size))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        vals[b] = did(idx)
    return {"point": float(point), "lo": float(np.quantile(vals, 0.025)),
            "hi": float(np.quantile(vals, 0.975)), "n_eval": int(sel.sum()),
            "n_clusters": int(uniq.size)}


def param_count(dataset: str, scope: str, arm: str) -> Any:
    p = K.ANALYSIS / "model_reports" / f"{arm}.json"
    if p.exists():
        return K.read_json(p).get("parameters")
    p = K.ANALYSIS / "model_reports" / f"{arm}-{dataset}.json"
    if p.exists():
        return K.read_json(p).get("parameters", K.read_json(p).get("params"))
    return None


def global_table(dataset: str) -> tuple[list[dict], dict[str, dict[str, np.ndarray]]]:
    ds = K.data(dataset, "main")
    y = ds.y
    rows: list[dict] = []
    preds: dict[str, dict[str, np.ndarray]] = {}
    for scope in ("main", "check"):
        models = models_for(dataset, scope)
        preds[scope] = models
        for arm, z in models.items():
            ref = arm in REF
            s = scope
            for split in ("train", "valid", "test"):
                m = metric(dataset, y[ds.rows[split]], z[ds.rows[split]])
                rows.append({"dataset": dataset, "scope": scope, "model": arm, "split": split,
                             "evidence": ("VALID_SELECTED" if split == "valid" else
                                          "EXPOSED_DEVELOPMENT_TEST" if split == "test" else
                                          "TRAIN"), "n": m["n"],
                             "roc_auc": m.get("roc_auc"), "average_precision": m.get("average_precision"),
                             "bce": m.get("bce"), "brier": m.get("brier"),
                             "rmse": m.get("rmse"), "mae": m.get("mae"), "bias": m.get("bias"),
                             "parameters": param_count(dataset, scope, arm),
                             "is_reference": ref})
            for split, rowsx in (("fit", K.internal()[f"{dataset}_fit"]),
                                 ("check", K.internal()[f"{dataset}_check"])):
                m = metric(dataset, y[rowsx], z[rowsx])
                rows.append({"dataset": dataset, "scope": scope, "model": arm, "split": split,
                             "evidence": ("IN_SAMPLE_FIT" if (split == "fit" or ref or scope == "main")
                                          else "HELD_OUT_MOLECULE(D_CHECK_INSPECTED)"),
                             "n": m["n"], "roc_auc": m.get("roc_auc"),
                             "average_precision": m.get("average_precision"),
                             "bce": m.get("bce"), "brier": m.get("brier"),
                             "rmse": m.get("rmse"), "mae": m.get("mae"), "bias": m.get("bias"),
                             "parameters": param_count(dataset, scope, arm),
                             "is_reference": ref})
    return rows, preds


def size_group_table(dataset: str) -> list[dict]:
    ds = K.data(dataset, "main")
    rows = []
    for scope in ("main", "check"):
        models = models_for(dataset, scope)
        for pool in ("fit", "check", "valid", "test"):
            z = np.load(K.DATA / f"pair_eval_{dataset}_{scope}_{pool}.npz", allow_pickle=True)
            dy = z["dy"].astype(np.float64)
            na, nb = z["n_atoms_a"].astype(np.int64), z["n_atoms_b"].astype(np.int64)
            core = z["core"].astype(str)
            diff = np.abs(nb - na)
            groups = {"same": diff == 0, "diff1": diff == 1, "diff2plus": diff >= 2}
            for arm in models:
                dz = z[f"dz_{arm}"].astype(np.float64)
                for gname, sel in groups.items():
                    dyy, dzz = dy[sel], dz[sel]
                    if dataset == "hiv":
                        ev = dyy != 0
                        if ev.sum() == 0:
                            rows.append({"dataset": dataset, "scope": scope, "model": arm,
                                         "pool": pool, "size_group": gname, "n_pairs": int(sel.sum()),
                                         "n_evaluable": 0, "dir_micro": None,
                                         "diff_mae": None, "dz_abs_median": None})
                            continue
                        sign = np.sign(dyy[ev])
                        c = np.where(np.sign(dzz[ev]) == sign, 1.0, 0.0)
                        c = np.where(np.sign(dzz[ev]) == 0, 0.5, c)
                        rows.append({"dataset": dataset, "scope": scope, "model": arm,
                                     "pool": pool, "size_group": gname, "n_pairs": int(sel.sum()),
                                     "n_evaluable": int(ev.sum()), "dir_micro": float(c.mean()),
                                     "diff_mae": None,
                                     "dz_abs_median": float(np.median(np.abs(dzz[ev])))})
                    else:
                        ev = np.abs(dyy) >= 0.5
                        c = (np.sign(dzz[ev]) == np.sign(dyy[ev])).astype(float) if ev.any() else np.array([])
                        rows.append({"dataset": dataset, "scope": scope, "model": arm,
                                     "pool": pool, "size_group": gname, "n_pairs": int(sel.sum()),
                                     "n_evaluable": int(ev.sum()),
                                     "dir_micro": float(c.mean()) if c.size else None,
                                     "diff_mae": float(np.mean(np.abs(dzz - dyy))),
                                     "dz_abs_median": float(np.median(np.abs(dzz)))})
    return rows


def contrasts(dataset: str, preds: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    ds = K.data(dataset, "main")
    y = ds.y
    out: dict[str, Any] = {"global": {}, "pair": {}}
    groups = ds.uc.scaffold
    for scope in ("main", "check"):
        p = preds.get(scope, {})
        for split in ("valid", "test"):
            idx = ds.rows[split]
            gg = groups[idx]
            d = {}
            for a, b in (("ADD-RAW", "ADD-NORM"), ("MLP-RAW", "MLP-NORM"),
                         ("MLP-NORM", "ADD-NORM"), ("MLP-RAW", "ADD-RAW")):
                if a in p and b in p:
                    d[f"{a} - {b}"] = boot_metric_diff(dataset, y[idx], p[a][idx], p[b][idx], gg)
            if all(k in p for k in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW")):
                d["DiD (ADD:RAW-NORM) - (MLP:RAW-NORM)"] = boot_did(
                    dataset, y[idx], p["ADD-NORM"][idx], p["ADD-RAW"][idx],
                    p["MLP-NORM"][idx], p["MLP-RAW"][idx], gg)
            out["global"][f"{scope}/{split}"] = d
        # D_check global loss for every model
        idx = K.internal()[f"{dataset}_check"]
        d = {}
        for arm, z in p.items():
            m = metric(dataset, ds.y[idx], z[idx])
            d[arm] = {k: m[k] for k in ("roc_auc", "rmse", "mae") if k in m}
        out["global"][f"{scope}/d_check"] = d
    for scope in ("main", "check"):
        p = preds.get(scope, {})
        for pool in ("fit", "check", "valid", "test"):
            zz = np.load(K.DATA / f"pair_eval_{dataset}_{scope}_{pool}.npz", allow_pickle=True)
            dy = zz["dy"].astype(np.float64)
            core = zz["core"].astype(str)
            d = {}
            for a, b in (("ADD-RAW", "ADD-NORM"), ("MLP-RAW", "MLP-NORM"),
                         ("MLP-NORM", "ADD-NORM"), ("MLP-RAW", "ADD-RAW")):
                if a in p and b in p and f"dz_{a}" in zz and f"dz_{b}" in zz:
                    d[f"{a} - {b}"] = pair_boot_diff(dataset, dy,
                                                      zz[f"dz_{a}"].astype(np.float64),
                                                      zz[f"dz_{b}"].astype(np.float64), core)
            if all(k in p for k in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW")) and \
                    all(f"dz_{k}" in zz for k in ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW")):
                d["DiD (ADD:RAW-NORM) - (MLP:RAW-NORM)"] = pair_boot_did(
                    dataset, dy, zz["dz_ADD-NORM"].astype(np.float64),
                    zz["dz_ADD-RAW"].astype(np.float64), zz["dz_MLP-NORM"].astype(np.float64),
                    zz["dz_MLP-RAW"].astype(np.float64), core)
            out["pair"][f"{scope}/{pool}"] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    rows, preds = global_table(args.dataset)
    fields = sorted({k for r in rows for k in r})
    with (K.ANALYSIS / f"main_metrics_{args.dataset}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    size_rows = size_group_table(args.dataset)
    fields2 = sorted({k for r in size_rows for k in r})
    with (K.ANALYSIS / f"size_group_metrics_{args.dataset}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields2)
        w.writeheader(); w.writerows(size_rows)
    c = contrasts(args.dataset, preds)
    K.write_json(K.ANALYSIS / f"representation_contrasts_{args.dataset}.json", c)
    print(f"[global] {args.dataset} metrics={len(rows)} size_rows={len(size_rows)}", flush=True)


if __name__ == "__main__":
    main()
