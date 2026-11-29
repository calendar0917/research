"""Phase 2C — true integer-count structural change, family table correction, OOV/remainder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K


def family_roots(ds) -> np.ndarray:
    root = np.empty(ds.n_struct, dtype=np.int64)
    for j in range(ds.n_struct):
        p = int(ds.parent[j])
        root[j] = j if p < 0 else p
    return root


def fold_family_table(dataset: str, arm: str = "ADD-NORM") -> dict[str, Any]:
    ds = K.data(dataset, "main")
    y = ds.y
    X = ds.structure_counts().tocsr()
    Xn, meta = ds.design("NORM", ds.rows["train"])
    root = family_roots(ds)
    stats_new: dict[int, list] = {}
    stats_old: dict[int, list] = {}
    for k in range(3):
        z = np.load(K.DATA / f"pairs_{dataset}_fold{k}.npz", allow_pickle=True)
        pred = np.load(K.RUNS / dataset / f"fold{k}" / arm / f"{arm}_predictions.npz",
                       allow_pickle=True)["pred_all"].astype(np.float64)
        ga, gb = z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)
        dy = y[gb] - y[ga]
        dz = pred[gb] - pred[ga]
        sel = (dy != 0) if dataset == "hiv" else (np.abs(dy) >= 0.5)
        if sel.sum() == 0:
            continue
        corr = (np.sign(dz[sel]) == np.sign(dy[sel])).astype(float)
        if dataset == "hiv":
            corr = np.where(np.sign(dz[sel]) == 0, 0.5, corr)
        err = 1.0 - corr
        for i, e in zip(np.flatnonzero(sel), err):
            a, b = int(ga[i]), int(gb[i])
            nA = np.asarray(X.getrow(a).toarray()).ravel()
            nB = np.asarray(X.getrow(b).toarray()).ravel()
            xA = np.asarray(Xn.getrow(a).toarray()).ravel()[2:]
            xB = np.asarray(Xn.getrow(b).toarray()).ravel()[2:]
            newf = {int(root[j]) for j in np.flatnonzero(nA != nB)}
            oldf = {int(root[j]) for j in np.flatnonzero(xA != xB)}
            for f in newf:
                stats_new.setdefault(f, []).append(e)
            for f in oldf:
                stats_old.setdefault(f, []).append(e)
    def table(stats):
        rows = []
        for f, vals in stats.items():
            if len(vals) < 15:
                continue
            rows.append({"coarse_column": int(f), "canonical_key": str(ds.keys[f]),
                         "n_pairs": len(vals), "error_rate": float(np.mean(vals)),
                         "support_doc": int((np.asarray(X[:, f].todense()).ravel() > 0).sum())
                         if ds.scope == "main" else None})
        rows.sort(key=lambda r: (-r["error_rate"], -r["n_pairs"], r["coarse_column"]))
        return rows
    return {"arm": arm, "new_rule": table(stats_new), "old_rule": table(stats_old)}


def compare_previous(new_rows: list[dict], old_rows: list[dict]) -> dict[str, Any]:
    prev_path = K.USK / "analysis" / "pair_failures_hiv.json"
    if not prev_path.exists():
        return {"available": False}
    prev = K.read_json(prev_path)["failures"]["family_failure_table"]
    pmap = {int(r["coarse_column"]): r for r in prev}
    merged = []
    for r in new_rows:
        p = pmap.get(int(r["coarse_column"]))
        if p:
            merged.append({"coarse_column": int(r["coarse_column"]),
                           "previous_error_rate": float(p["error_rate"]),
                           "previous_n": int(p["n_oof_pairs"]),
                           "corrected_error_rate": float(r["error_rate"]),
                           "corrected_n": int(r["n_pairs"])})
    def rank(rows, key):
        return {int(r["coarse_column"]): i for i, r in enumerate(
            sorted(rows, key=lambda x: (-x[key], -x.get("n_pairs", x.get("n_oof_pairs", 0)),
                                        int(x["coarse_column"]))))}
    rp = rank(prev, "error_rate")
    rn = rank(new_rows, "error_rate")
    old_ranked = {int(r["coarse_column"]): i for i, r in enumerate(old_rows)}
    common = [c for c in rp if c in rn]
    diffs = [rn[c] - rp[c] for c in common]
    top_prev = [int(r["coarse_column"]) for r in prev[:10]]
    top_new = [int(r["coarse_column"]) for r in new_rows[:10]]
    top_old = [int(r["coarse_column"]) for r in old_rows[:10]]
    common_new_old = [c for c in rn if c in old_ranked]
    rank_new_old = [rn[c] - old_ranked[c] for c in common_new_old]
    prev_top_rank_new = [rn[c] for c in top_prev if c in rn]
    return {"available": True, "n_previous_families": len(prev),
            "n_corrected_families": len(new_rows),
            "n_common_previous": len(common),
            "mean_abs_rank_change_new_vs_old_rule": (float(np.mean(np.abs(rank_new_old)))
                                                       if rank_new_old else None),
            "n_common_new_old_rule": len(common_new_old),
            "top10_previous_columns": top_prev,
            "top10_corrected_columns": top_new,
            "top10_old_rule_columns": top_old,
            "top10_overlap_previous_corrected": len(set(top_prev) & set(top_new)),
            "top10_overlap_old_corrected": len(set(top_old) & set(top_new)),
            "previous_top10_rank_in_corrected": prev_top_rank_new,
            "mean_abs_rank_change_vs_previous": float(np.mean(np.abs(diffs))) if diffs else None,
            "merged": sorted(merged, key=lambda r: -r["previous_error_rate"])[:30],
            "note": "previous table used the normalised input value to call a family changed; corrected uses integer counts"}


def oov_hiv(dataset: str = "hiv") -> dict[str, Any]:
    inst = K.U.hiv_instances()
    coarse_keys = np.asarray(inst["coarse_keys"], dtype=object).astype(str)
    full_keys = np.asarray(inst["full_keys"], dtype=object).astype(str)
    out = {}
    for scope, pool in (("main", "check"), ("check", "check"), ("main", "fit"), ("check", "fit")):
        ds = K.data(dataset, scope)
        vocab = set(ds.keys.tolist())
        z = np.load(K.DATA / f"pairs_{dataset}_{pool}.npz", allow_pickle=True)
        ga, gb = z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)
        def mol_keys(g):
            sets = []
            for gran, ptr, idx, keys in (("c", inst["coarse_indptr"], inst["coarse_indices"], coarse_keys),
                                          ("f", inst["full_indptr"], inst["full_indices"], full_keys)):
                lo, hi = int(ptr[g]), int(ptr[g + 1])
                sets.append({keys[int(t)] for t in idx[lo:hi]})
            return sets[0] | sets[1]
        cache: dict[int, set] = {}
        def get(g):
            if g not in cache:
                cache[g] = mol_keys(g)
            return cache[g]
        n_oov = []
        for a, b in zip(ga, gb):
            u = get(int(a)) | get(int(b))
            n_oov.append(len(u - vocab))
        n_oov = np.asarray(n_oov)
        out[f"{scope}/{pool}"] = {"n_pairs": int(n_oov.size),
                                  "n_with_oov": int((n_oov > 0).sum()),
                                  "mean_oov_keys": float(n_oov.mean()),
                                  "median_oov_keys": float(np.median(n_oov)),
                                  "p95_oov_keys": float(np.percentile(n_oov, 95))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    d = args.dataset
    payload: dict[str, Any] = {"round_id": K.ROUND_ID, "dataset": d}
    # change distributions from the frozen NORM decomposition (held-out check pool)
    for scope in ("main", "check"):
        f = K.DATA / f"decomp_{d}_{scope}_check_ADD-NORM.npz"
        if not f.exists():
            continue
        z = np.load(f)
        ds = K.data(d, scope)
        X = ds.structure_counts().tocsr()
        nch, nno = [], []
        for a, b in zip(z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)):
            nA = np.asarray(X.getrow(a).toarray()).ravel()
            nB = np.asarray(X.getrow(b).toarray()).ravel()
            nch.append(int((nA != nB).sum()))
            xA = nA / np.sqrt(max(ds.n_atoms[a], 1)); xB = nB / np.sqrt(max(ds.n_atoms[b], 1))
            nno.append(int(((nA == nB) & (xA != xB)).sum()))
        payload[f"change_distributions_{scope}_check"] = {
            "n_pairs": int(z["a_g"].size),
            "n_changed_mean": float(np.mean(nch)),
            "n_changed_median": float(np.median(nch)),
            "n_norm_only_mean": float(np.mean(nno)),
            "n_norm_only_median": float(np.median(nno)),
            "d_count_abs_total_mean": float(np.mean(np.abs(z["d_count"]).sum(axis=1))),
            "d_norm_abs_total_mean": float(np.mean(np.abs(z["d_norm"]).sum(axis=1))),
            "d_size_abs_total_mean": float(np.mean(np.abs(z["d_size"]))),
        }
    payload["family_table_add_norm"] = fold_family_table(d, "ADD-NORM")
    payload["family_table_add_raw"] = fold_family_table(d, "ADD-RAW")
    if d == "hiv":
        payload["previous_comparison"] = compare_previous(
            payload["family_table_add_norm"]["new_rule"],
            payload["family_table_add_norm"]["old_rule"])
    if d == "hiv":
        payload["oov"] = oov_hiv(d)
    K.write_json(K.ANALYSIS / f"real_structural_change_{d}.json", payload)
    nt = payload["family_table_add_norm"]["new_rule"][:8]
    print(f"[realchange] {d} top corrected families:", [(r['coarse_column'], round(r['error_rate'], 3), r['n_pairs']) for r in nt], flush=True)


if __name__ == "__main__":
    main()
