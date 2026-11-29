"""Phase 3D — repeated transformation test on corrected endpoints (discovery D_fit)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K
from phase1_pairs import pair_key
from phase2_global import models_for


def load_pool(dataset: str, pool: str) -> dict[str, np.ndarray]:
    z = np.load(K.DATA / f"pairs_{dataset}_{pool}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def transformation_of(pairs: dict) -> np.ndarray:
    return np.array([f"{a}>>{b}" for a, b in zip(pairs["a_frag"].astype(str),
                                                  pairs["b_frag"].astype(str))])


def greedy_disjoint(idx: np.ndarray, ga: np.ndarray, gb: np.ndarray) -> int:
    if idx.size == 0:
        return 0
    key = pair_key(ga[idx], gb[idx])
    order = np.lexsort((gb[idx], ga[idx], key))
    used = set(); n = 0
    for s in order:
        i = int(idx[s]); a, b = int(ga[i]), int(gb[i])
        if a in used or b in used:
            continue
        used.add(a); used.add(b); n += 1
    return n


def discover(dataset: str, pairs: dict[str, np.ndarray], y: np.ndarray) -> list[dict]:
    tr = transformation_of(pairs)
    ga, gb = pairs["a_g"].astype(np.int64), pairs["b_g"].astype(np.int64)
    core = pairs["core"].astype(str)
    out = []
    for t in np.unique(tr):
        idx = np.flatnonzero(tr == t)
        n_disc = greedy_disjoint(idx, ga, gb) if idx.size else 0
        n_core = len(set(core[idx].tolist()))
        dy = y[gb[idx]] - y[ga[idx]]
        out.append({"transformation": str(t), "n_pairs": int(idx.size),
                    "n_cores": int(n_core), "n_molecule_disjoint": int(n_disc),
                    "dy_mean": float(dy.mean()), "dy_median": float(np.median(dy)),
                    "n_positive": int((dy > 0).sum()), "n_negative": int((dy < 0).sum()),
                    "n_zero": int((dy == 0).sum())})
    ok = [r for r in out if r["n_pairs"] >= 20 and r["n_cores"] >= 5
          and r["n_molecule_disjoint"] >= 10]
    ok.sort(key=lambda r: (-r["n_pairs"], r["transformation"]))
    return ok[:4]


def evaluate(dataset: str, trans: list[dict], scope: str, pool: str,
             models: dict[str, np.ndarray]) -> list[dict]:
    z = load_pool(dataset, pool)
    tr = transformation_of(z)
    ga, gb = z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)
    core = z["core"].astype(str)
    y = K.data(dataset, "main").y
    rows = []
    for rec in trans:
        idx = np.flatnonzero(tr == rec["transformation"])
        if idx.size == 0:
            rows.append({**rec, "scope": scope, "pool": pool, "eval_n_pairs": 0,
                         "eval_n_cores": 0, "eval_n_disjoint": 0,
                         "status": "TRANSFORMATION_SUPPORT_INSUFFICIENT"})
            continue
        dy = y[gb[idx]] - y[ga[idx]]
        ev = (dy != 0) if dataset == "hiv" else (np.abs(dy) >= 0.5)
        n_core = len(set(core[idx].tolist()))
        n_dis = greedy_disjoint(idx, ga, gb)
        status = ("OK" if (idx.size >= 5 and n_core >= 3 and n_dis >= 3 and ev.sum() >= 10)
                  else "TRANSFORMATION_SUPPORT_INSUFFICIENT")
        base = {**rec, "scope": scope, "pool": pool, "eval_n_pairs": int(idx.size),
                "eval_n_cores": int(n_core), "eval_n_disjoint": int(n_dis),
                "eval_n_direction": int(ev.sum()), "status": status,
                "eval_dy_mean": float(dy.mean()), "eval_dy_median": float(np.median(dy)),
                "eval_dy_std": float(dy.std()),
                "eval_core_dy_min": float(np.min([dy[core[idx] == c].mean()
                                                  for c in np.unique(core[idx])])),
                "eval_core_dy_max": float(np.max([dy[core[idx] == c].mean()
                                                  for c in np.unique(core[idx])]))}
        # Fit-mean constant baseline in the same orientation
        fit_mean = float(rec["dy_mean"])
        if dataset == "hiv":
            base["FIT-MEAN_dir"] = float((np.sign(fit_mean) == np.sign(dy[ev])).mean()) if ev.any() else None
        else:
            base["FIT-MEAN_diff_mae"] = float(np.mean(np.abs(fit_mean - dy))) if dy.size else None
            base["FIT-MEAN_dir"] = float((np.sign(fit_mean) == np.sign(dy[ev])).mean()) if ev.any() else None
        for arm, pred in models.items():
            dzz = pred[gb[idx]] - pred[ga[idx]]
            if dataset == "hiv":
                if ev.any():
                    c = (np.sign(dzz[ev]) == np.sign(dy[ev])).astype(float)
                    base[f"{arm}_dir"] = float(c.mean())
                else:
                    base[f"{arm}_dir"] = None
            else:
                base[f"{arm}_diff_mae"] = float(np.mean(np.abs(dzz - dy)))
                if ev.any():
                    base[f"{arm}_dir"] = float((np.sign(dzz[ev]) == np.sign(dy[ev])).mean())
                else:
                    base[f"{arm}_dir"] = None
        rows.append(base)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    y = K.data(args.dataset, "main").y
    fit = load_pool(args.dataset, "fit")
    discovered = discover(args.dataset, fit, y)
    payload = {"round_id": K.ROUND_ID, "dataset": args.dataset,
               "discovery_pool": "D_fit", "criteria": {"min_pairs": 20, "min_cores": 5,
                                                        "min_molecule_disjoint": 10},
               "selected": discovered, "evaluation": []}
    for scope in ("main", "check"):
        models = models_for(args.dataset, scope)
        for pool in ("check", "valid", "test"):
            payload["evaluation"].extend(evaluate(args.dataset, discovered, scope, pool, models))
    K.write_json(K.ANALYSIS / f"transformations_{args.dataset}.json", payload)
    print(f"[transform] {args.dataset} selected={len(discovered)} "
          f"{[(r['transformation'][:30], r['n_pairs']) for r in discovered]}", flush=True)


if __name__ == "__main__":
    main()
