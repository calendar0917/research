"""Phase 2 (continued) — out-of-fold pair failures, family attribution and knowledge cases.

The three D_fit scaffold-fold models are used as a *training-subset sensitivity* ensemble:
a molecule is scored by the fold model that did not see its scaffold group.  A pair is
scored out-of-fold only if one fold held out both endpoints, so the number of usable
pairs is smaller than the pool and is reported explicitly.

This module produces
* ``analysis/oof_predictions_{dataset}.npz``   per-molecule OOF additive prediction
* ``analysis/pair_failures_{dataset}.json``    failure rates, family attribution
* ``analysis/knowledge_cases_{dataset}.json``  the frozen case list (<=16 / <=8)
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import scipy.sparse as sp

import phase1a_functions as A
import phase2_pairs as P
import usk_common as K

CASE_BUDGET = {"hiv": 16, "lipo": 8}


def oof_predictions(dataset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-fold held-out predictions.

    Returns ``(oof_folds, fold_of_row, bagged)``.  ``oof_folds[k, i]`` is defined only
    for molecules in fold ``k`` (i.e. the model that never saw molecule ``i``);
    ``bagged`` averages whichever fold models produced a prediction for the molecule.
    A strictly out-of-sample *pair* difference uses one fold for both endpoints, so the
    pair analysis restricts itself to endpoints that share a fold.
    """
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    folds = np.asarray(internal[f"{dataset}_fold"])
    prefix = "H" if dataset == "hiv" else "L"
    n = (K.HIV().n if dataset == "hiv" else K.Lipo().n)
    oof_folds = np.full((3, n), np.nan)
    fold_of = np.full(n, -1, dtype=np.int8)
    for k in range(3):
        f = K.RUNS / "diag" / f"{prefix}-DIAG-FOLD{k}_predictions.npz"
        z = dict(np.load(f, allow_pickle=True))
        hold = fit[folds == k]
        pred = np.asarray(z["pred_valid"], dtype=np.float64)
        assert hold.size == pred.size, (hold.size, pred.size)
        oof_folds[k, hold] = pred
        fold_of[hold] = k
    have = np.isfinite(oof_folds).any(axis=0)
    bagged = np.nanmean(oof_folds, axis=0)
    return oof_folds, fold_of, bagged


def strict_pair_scores(pairs: dict[str, np.ndarray], oof_folds: np.ndarray,
                       fold_of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One held-out model for both endpoints: keep only same-fold pairs."""
    ka = fold_of[pairs["g_a"]]
    kb = fold_of[pairs["g_b"]]
    same = (ka == kb) & (ka >= 0)
    za = np.full(pairs["g_a"].size, np.nan)
    zb = np.full(pairs["g_b"].size, np.nan)
    idx = np.flatnonzero(same)
    za[idx] = oof_folds[ka[idx], pairs["g_a"][idx]]
    zb[idx] = oof_folds[ka[idx], pairs["g_b"][idx]]
    return same, za, zb


def family_attribution(dataset: str, pairs: dict[str, np.ndarray], y: np.ndarray,
                       same_fold: np.ndarray, za_all: np.ndarray,
                       zb_all: np.ndarray) -> dict[str, Any]:
    """Attribute each out-of-fold pair to the COARSE families whose count changed."""
    X, meta = A.structure_design(dataset)
    parent = meta["parent"]
    gran = meta["granularity"]
    roots = np.flatnonzero(parent < 0)
    root_of = np.full(X.shape[1], -1, dtype=np.int64)
    root_of[roots] = roots
    root_of[parent >= 0] = parent[parent >= 0]
    co_keys = {int(j): meta["keys"][j] for j in roots.tolist()}
    usable = same_fold
    recs = []
    fam_stats: dict[int, dict[str, int]] = {}
    for i in np.flatnonzero(usable):
        a, b = int(pairs["g_a"][i]), int(pairs["g_b"][i])
        za, zb = za_all[i], zb_all[i]
        if dataset == "hiv":
            dy = np.sign(np.round(y[b] - y[a]))
            if dy == 0:
                continue
            err = int(np.sign(zb - za) != dy)
        else:
            dy = y[b] - y[a]
            if abs(dy) < 0.5:
                continue
            err = int(np.sign(zb - za) != np.sign(dy))
        xa = X.getrow(a)
        xb = X.getrow(b)
        cols = np.union1d(xa.indices, xb.indices)
        va = np.zeros(cols.size)
        vb = np.zeros(cols.size)
        va[np.searchsorted(cols, xa.indices)] = xa.data
        vb[np.searchsorted(cols, xb.indices)] = xb.data
        changed = va != vb
        fams = sorted({int(root_of[c]) for c in cols[changed]})
        recs.append({"pair": i, "g_a": a, "g_b": b, "error": err, "dy": float(dy),
                     "dz": float(zb - za), "families": fams,
                     "core": str(pairs["core"][i]),
                     "transformation": str(pairs["transformation"][i])})
        for f in fams:
            st = fam_stats.setdefault(f, {"n_pairs": 0, "n_errors": 0})
            st["n_pairs"] += 1
            st["n_errors"] += err
    rows = []
    for f, st in fam_stats.items():
        if st["n_pairs"] < 15:
            continue
        rows.append({"coarse_column": int(f), "canonical_key": co_keys.get(int(f), ""),
                     "n_oof_pairs": st["n_pairs"], "n_errors": st["n_errors"],
                     "error_rate": st["n_errors"] / st["n_pairs"],
                     "support_doc": int(meta["doc"][f]),
                     "support_scaffold": int(meta["scaffold"][f])})
    rows.sort(key=lambda r: (-r["error_rate"], -r["n_oof_pairs"], r["coarse_column"]))
    return {"n_pairs_usable_oof": int(usable.sum()),
            "note": ("a pair is scored out-of-fold only when one fold model held out both "
                     "endpoints, so dz uses a single held-out model"),
            "n_pairs_scored": len(recs),
            "family_failure_table": rows,
            "pair_records": recs}


def pick_families(dataset: str, failure_table: list[dict], key_structures: dict,
                  limit: int = 12) -> list[dict]:
    """Deterministic family list for the attachment-event experiment."""
    chosen: list[dict] = []
    seen: set[int] = set()

    def add(col: int, why: str) -> None:
        if col in seen or len(chosen) >= limit:
            return
        seen.add(col)
        chosen.append({"coarse_column": int(col), "why": why})

    # 1. parents of the Phase-1 strong / unstable structures
    X, meta = A.structure_design(dataset)
    parent = meta["parent"]
    for s in key_structures["selection"]["strong"]:
        if s["granularity"] == "FULL" and parent[s["column"]] >= 0:
            add(int(parent[s["column"]]), "parent_of_strong_structure")
    for s in key_structures["selection"]["unstable"]:
        if s["granularity"] == "FULL" and parent[s["column"]] >= 0:
            add(int(parent[s["column"]]), "parent_of_unstable_structure")
    # 2. cancelling families
    for c in key_structures["selection"]["cancelling_families"]:
        add(int(c["column"]), "coarse_full_cancellation")
    # 3. families repeated in out-of-fold pair failures with high support
    for r in failure_table:
        if r["n_oof_pairs"] < 30:
            continue
        add(int(r["coarse_column"]), "oov_pair_failure")
    return chosen


def case_selection(dataset: str, pairs: dict[str, np.ndarray], y: np.ndarray,
                   same_fold: np.ndarray, za_all: np.ndarray, zb_all: np.ndarray,
                   preds: dict[str, np.ndarray],
                   failures: dict[str, Any], budget: int) -> dict[str, Any]:
    """Freeze <= budget cases covering the required qualitative categories."""
    X, meta = A.structure_design(dataset)
    usable = same_fold
    recs = failures["pair_records"]
    by_pair = {r["pair"]: r for r in recs}
    cand = []
    for i in np.flatnonzero(usable):
        a, b = int(pairs["g_a"][i]), int(pairs["g_b"][i])
        if dataset == "hiv":
            dy = y[b] - y[a]
            if dy == 0:
                continue
        else:
            dy = y[b] - y[a]
            if abs(dy) < 0.5:
                continue
        r = by_pair.get(int(i))
        if r is None:
            continue
        dz_add = zb_all[i] - za_all[i]
        m = {"pair": int(i), "g_a": a, "g_b": b, "dy": float(dy),
             "dz_add_oof": float(dz_add),
             "correct_add": bool(np.sign(dz_add) == np.sign(dy)),
             "core": str(pairs["core"][i]), "transformation": str(pairs["transformation"][i]),
             "families": r["families"], "frag_a": str(pairs["frag_a"][i]),
             "frag_b": str(pairs["frag_b"][i])}
        for name, z in preds.items():
            if np.isfinite(z[[a, b]]).all():
                m[f"dz_{name}"] = float(z[b] - z[a])
        cand.append(m)
    res: dict[str, Any] = {"n_candidates": len(cand), "cases": []}
    if not cand:
        return res
    # (i) additive correct and a strong model also correct
    strong = "XGB-ALL" if dataset == "hiv" else "L-JOINT"
    def take(name: str, pool: list[dict], n: int) -> None:
        for m in pool[:n]:
            m2 = dict(m)
            m2["category"] = name
            res["cases"].append(m2)

    def key(m):
        return (m["g_a"], m["g_b"], m["pair"])

    p1 = sorted([m for m in cand if m["correct_add"]],
                key=lambda m: (-abs(m["dy"]), key(m)))
    take("additive_correct", p1, 3)
    p2 = sorted([m for m in cand if not m["correct_add"]
                 and m.get(f"dz_{strong}") is not None
                 and np.sign(m[f"dz_{strong}"]) == np.sign(m["dy"])],
                key=lambda m: (-abs(m["dy"]), key(m)))
    take("additive_wrong_strong_model_correct", p2, 4)
    p3 = sorted([m for m in cand if not m["correct_add"]
                 and (m.get(f"dz_{strong}") is None
                      or np.sign(m[f"dz_{strong}"]) != np.sign(m["dy"]))],
                key=lambda m: (-abs(m["dy"]), key(m)))
    take("both_wrong", p3, 3)
    # transformation flips direction across cores
    flips = []
    for t in {m["transformation"] for m in cand}:
        sel = [m for m in cand if m["transformation"] == t]
        if len(sel) >= 3 and len({np.sign(m["dy"]) for m in sel}) > 1:
            flips.extend(sel[:2])
    take("same_transformation_different_direction", sorted(flips, key=key), 3)
    res["cases"] = res["cases"][:budget]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    dataset = args.dataset
    y = (K.HIV().y if dataset == "hiv" else K.Lipo().y)
    preds = P.model_predictions(dataset, y.size)
    oof_folds, fold_of, bagged = oof_predictions(dataset)
    np.savez_compressed(K.DATA / f"oof_predictions_{dataset}.npz", oof_folds=oof_folds,
                        fold_of=fold_of, bagged=bagged)
    pairs = P.orient(P.load_pairs(dataset))
    same_fold, za_all, zb_all = strict_pair_scores(pairs, oof_folds, fold_of)
    failures = family_attribution(dataset, pairs, y, same_fold, za_all, zb_all)
    key_structures = K.read_json(K.ANALYSIS / f"key_structures_{dataset}.json")
    fams = pick_families(dataset, failures["family_failure_table"], key_structures)
    cases = case_selection(dataset, pairs, y, same_fold, za_all, zb_all, preds, failures,
                           CASE_BUDGET[dataset])
    payload = {"round_id": K.ROUND_ID, "dataset": dataset,
               "oof": {"n_scored_molecules": int((fold_of >= 0).sum()),
                       "n_pairs_usable_oof": int(same_fold.sum()),
                       "note": "each molecule scored by the fold model that held it out"},
               "failures": {k: v for k, v in failures.items() if k != "pair_records"},
               "families": fams,
               "cases": cases}
    K.write_json(K.ANALYSIS / f"pair_failures_{dataset}.json", payload)
    K.write_json(K.ANALYSIS / f"knowledge_cases_{dataset}.json", cases)
    print(f"[2c] {dataset} usable_pairs={failures['n_pairs_usable_oof']} "
          f"scored={failures['n_pairs_scored']} families={[f['coarse_column'] for f in fams]} "
          f"cases={len(cases['cases'])}", flush=True)


if __name__ == "__main__":
    main()
