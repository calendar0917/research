"""Phase 2A — corrected MMP pair metrics with explicit evidence identity.

Reads only frozen pair tables and frozen/stored predictions.  Every row carries the
identity of its evaluation set; Test is never used for selection.
"""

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


def load_arm(dataset: str, scope: str, arm: str) -> np.ndarray:
    f = K.RUNS / dataset / scope / arm / f"{arm}_predictions.npz"
    z = np.load(f, allow_pickle=True)
    return np.asarray(z["pred_all"], dtype=np.float64)


def load_models(dataset: str, scope: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    names = {"hiv": {"main": HIV_MAIN, "check": HIV_CHECK},
             "lipo": {"main": LIPO_MAIN, "check": LIPO_CHECK}}[dataset][scope]
    refs = {"XGB-ALL", "COUNT-ALL", "LINEAR", "ADD-TREE", "LCRC-A", "H-GINE",
            "L-ADD", "L-JOINT", "L-XGB", "L-GINE"}
    for arm in names:
        if arm in refs:
            continue
        try:
            out[arm] = load_arm(dataset, scope, arm)
        except FileNotFoundError:
            print(f"[pairs] missing {dataset}/{scope}/{arm}", flush=True)
    if scope == "main":
        frozen = K.frozen_predictions(dataset)
        for arm in names:
            if arm in frozen and np.isfinite(frozen[arm]).all():
                out[arm] = frozen[arm]
    return out


def load_pool(dataset: str, pool: str) -> dict[str, np.ndarray]:
    z = np.load(K.DATA / f"pairs_{dataset}_{pool}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def _greedy_disjoint(idx: np.ndarray, ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
    key = pair_key(ga[idx], gb[idx])
    order = np.lexsort((gb[idx], ga[idx], key))
    used: set[int] = set()
    keep = []
    for s in order:
        i = int(idx[s])
        a, b = int(ga[i]), int(gb[i])
        if a in used or b in used:
            continue
        used.add(a); used.add(b); keep.append(i)
    return np.asarray(sorted(keep), dtype=np.int64)


def _components(idx: np.ndarray, ga: np.ndarray, gb: np.ndarray) -> np.ndarray:
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in idx:
        union(int(ga[i]), int(gb[i]))
    return np.asarray([find(int(ga[i])) for i in idx], dtype=np.int64)


def _boot(values: np.ndarray, clusters: np.ndarray, stat, n_boot: int = 1000,
          seed: int = 0) -> dict[str, Any]:
    return K.U.bootstrap_ci(values, clusters, stat, n_boot=n_boot, seed=seed)


def _boot_diff(correct_a: np.ndarray, correct_b: np.ndarray, clusters: np.ndarray,
               n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    uniq, inv = np.unique(clusters, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        stats[b] = float(correct_a[idx].mean() - correct_b[idx].mean())
    return {"point": float(correct_a.mean() - correct_b.mean()),
            "lo": float(np.quantile(stats, 0.025)), "hi": float(np.quantile(stats, 0.975)),
            "n_boot": n_boot, "n_clusters": int(uniq.size)}


def metrics_hiv(dy: np.ndarray, dz: np.ndarray, cores: np.ndarray, n_mol: int,
                scaffolds: np.ndarray) -> dict[str, Any]:
    disc = dy != 0
    out = {"n_pairs": int(dy.size), "n_evaluable": int(disc.sum()),
           "n_molecules": int(n_mol), "n_scaffolds": int(np.unique(scaffolds).size)}
    if disc.sum() == 0:
        out.update({"dir_micro": None, "dir_lo": None, "dir_hi": None,
                    "dir_core_macro": None, "logloss": None, "dz_abs_median": None})
        return out
    dz = dz[disc]
    sign = np.sign(dy[disc])
    correct = np.where(np.sign(dz) == sign, 1.0, 0.0)
    correct = np.where(np.sign(dz) == 0, 0.5, correct)
    out["dir_micro"] = float(correct.mean())
    cl = cores[disc]
    uniq, inv = np.unique(cl, return_inverse=True)
    out["dir_core_macro"] = float(np.mean([correct[inv == i].mean() for i in range(uniq.size)]))
    out["n_cores"] = int(uniq.size)
    out["logloss"] = float(np.mean(np.logaddexp(0.0, -sign * dz)))
    out["dz_abs_median"] = float(np.median(np.abs(dz)))
    ci = _boot(correct, cl, lambda v: float(v.mean()))
    out.update({"dir_lo": ci["lo"], "dir_hi": ci["hi"], "core_clusters": ci["n_clusters"]})
    return out


def metrics_lipo(dy: np.ndarray, dz: np.ndarray, cores: np.ndarray, n_mol: int,
                 scaffolds: np.ndarray) -> dict[str, Any]:
    out = {"n_pairs": int(dy.size), "n_evaluable": int(dy.size),
           "n_molecules": int(n_mol), "n_scaffolds": int(np.unique(scaffolds).size)}
    err = dz - dy
    out["diff_mae"] = float(np.mean(np.abs(err)))
    out["diff_rmse"] = float(np.sqrt(np.mean(err ** 2)))
    out["diff_bias"] = float(np.mean(err))
    out["dy_abs_median"] = float(np.median(np.abs(dy)))
    out["dz_abs_median"] = float(np.median(np.abs(dz)))
    sel = np.abs(dy) >= 0.5
    out["n_evaluable_direction"] = int(sel.sum())
    if sel.sum() == 0:
        out["dir_micro"] = None; out["dir_lo"] = None; out["dir_hi"] = None
        out["dir_core_macro"] = None
        return out
    sign = np.sign(dy[sel])
    correct = (np.sign(dz[sel]) == sign).astype(float)
    correct = np.where(np.sign(dz[sel]) == 0, 0.5, correct)
    out["dir_micro"] = float(correct.mean())
    cl = cores[sel]
    uniq, inv = np.unique(cl, return_inverse=True)
    out["dir_core_macro"] = float(np.mean([correct[inv == i].mean() for i in range(uniq.size)]))
    out["n_cores"] = int(uniq.size)
    ci = _boot(correct, cl, lambda v: float(v.mean()))
    out.update({"dir_lo": ci["lo"], "dir_hi": ci["hi"], "core_clusters": ci["n_clusters"]})
    return out


def evidence(scope: str, pool: str) -> str:
    if scope in ("main", "ref"):
        return {"train": "IN_SAMPLE_FIT", "fit": "IN_SAMPLE_FIT",
                "check": "INTERNAL_CHECK", "valid": "VALID_SELECTED",
                "test": "EXPOSED_DEVELOPMENT_TEST",
                "fold0": "IN_SAMPLE_FIT", "fold1": "IN_SAMPLE_FIT",
                "fold2": "IN_SAMPLE_FIT"}[pool]
    return {"fit": "IN_SAMPLE_FIT", "check": "HELD_OUT_MOLECULE(D_CHECK_INSPECTED)",
            "valid": "VALID_SELECTED", "test": "EXPOSED_DEVELOPMENT_TEST",
            "train": "MIXED_NOT_USED"}[pool]


def evaluate(dataset: str, scope: str, pools: list[str]) -> tuple[list[dict], dict]:
    ds = K.data(dataset, "main")
    y = ds.y
    models = load_models(dataset, scope)
    rows: list[dict] = []
    extras: dict[str, Any] = {"models": sorted(models), "pools": {}}
    for pool in pools:
        pairs = load_pool(dataset, pool)
        ga, gb = pairs["a_g"].astype(np.int64), pairs["b_g"].astype(np.int64)
        core = pairs["core"].astype(str)
        dy_all = y[gb] - y[ga]
        n_mol = len(set(ga.tolist()) | set(gb.tolist()))
        scaffolds = ds.uc.scaffold
        scaf_set = np.unique(np.concatenate([scaffolds[ga], scaffolds[gb]]))
        eval_idx = (np.flatnonzero(dy_all != 0) if dataset == "hiv"
                    else np.flatnonzero(np.abs(dy_all) >= 0.5))
        blind_idx = _greedy_disjoint(np.arange(ga.size), ga, gb)
        eval_disjoint = _greedy_disjoint(eval_idx, ga, gb)
        comp = _components(eval_idx, ga, gb) if eval_idx.size else np.array([], dtype=np.int64)
        extras["pools"][pool] = {"n_pairs": int(ga.size), "n_evaluable": int(eval_idx.size),
                                 "n_blind_disjoint": int(blind_idx.size),
                                 "n_eval_disjoint": int(eval_disjoint.size),
                                 "n_eval_components": int(np.unique(comp).size)}
        store = {"dy": dy_all.astype(np.float32), "a_g": ga, "b_g": gb,
                 "core": core, "eval_idx": eval_idx,
                 "blind_idx": blind_idx, "eval_disjoint": eval_disjoint,
                 "n_atoms_a": ds.n_atoms[ga], "n_atoms_b": ds.n_atoms[gb]}
        for arm, z in models.items():
            dz = z[gb] - z[ga]
            store[f"dz_{arm}"] = dz.astype(np.float32)
            m = (metrics_hiv if dataset == "hiv" else metrics_lipo)(dy_all, dz, core, n_mol,
                                                                   np.concatenate([scaffolds[ga], scaffolds[gb]]))
            # blind disjoint evaluation
            if blind_idx.size:
                mb = (metrics_hiv if dataset == "hiv" else metrics_lipo)(
                    dy_all[blind_idx], dz[blind_idx], core[blind_idx],
                    len(set(ga[blind_idx].tolist()) | set(gb[blind_idx].tolist())),
                    np.concatenate([scaffolds[ga[blind_idx]], scaffolds[gb[blind_idx]]]))
                m["blind_n"] = mb.get("n_evaluable", mb.get("n_pairs"))
                m["blind_dir_micro"] = mb.get("dir_micro")
                m["blind_diff_mae"] = mb.get("diff_mae")
            else:
                m["blind_n"] = 0; m["blind_dir_micro"] = None; m["blind_diff_mae"] = None
            if eval_disjoint.size:
                me = (metrics_hiv if dataset == "hiv" else metrics_lipo)(
                    dy_all[eval_disjoint], dz[eval_disjoint], core[eval_disjoint],
                    len(set(ga[eval_disjoint].tolist()) | set(gb[eval_disjoint].tolist())),
                    np.concatenate([scaffolds[ga[eval_disjoint]], scaffolds[gb[eval_disjoint]]]))
                m["eval_disjoint_n"] = me.get("n_evaluable", me.get("n_pairs"))
                m["eval_disjoint_dir_micro"] = me.get("dir_micro")
                m["eval_disjoint_diff_mae"] = me.get("diff_mae")
            else:
                m["eval_disjoint_n"] = 0; m["eval_disjoint_dir_micro"] = None
                m["eval_disjoint_diff_mae"] = None
            if comp.size:
                sel = eval_idx
                sub_dy, sub_dz = dy_all[sel], dz[sel]
                if dataset == "hiv":
                    c = np.where(np.sign(sub_dz) == np.sign(sub_dy), 1.0, 0.0)
                    c = np.where(np.sign(sub_dz) == 0, 0.5, c)
                else:
                    c = (np.sign(sub_dz) == np.sign(sub_dy)).astype(float)
                cc = _boot(c, comp, lambda v: float(v.mean()))
                m["component_dir_micro"] = cc["point"]
                m["component_dir_lo"] = cc["lo"]
                m["component_dir_hi"] = cc["hi"]
                m["component_clusters"] = cc["n_clusters"]
            rows.append({"dataset": dataset, "scope": scope, "model": arm, "pool": pool,
                         "evidence": evidence(scope, pool), **m})
        np.savez_compressed(K.DATA / f"pair_eval_{dataset}_{scope}_{pool}.npz", **store)
    extras["n_models"] = len(models)
    return rows, extras


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    all_rows: list[dict] = []
    extras = {}
    for scope, pools in (("main", ["train", "fit", "check", "valid", "test"]),
                         ("check", ["fit", "check", "valid", "test"])):
        rows, ex = evaluate(args.dataset, scope, pools)
        all_rows.extend(rows)
        extras[scope] = ex
    fields = sorted({k for r in all_rows for k in r})
    out = K.ANALYSIS / f"pair_metrics_{args.dataset}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(all_rows)
    K.write_json(K.ANALYSIS / f"pair_metrics_{args.dataset}.json",
                 {"round_id": K.ROUND_ID, "dataset": args.dataset,
                  "rows": all_rows, "pools": extras})
    print(f"[pairs] {args.dataset} rows={len(all_rows)}", flush=True)


if __name__ == "__main__":
    main()
