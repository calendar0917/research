"""Phase 3 — exact additive decomposition on real pairs and the frozen arithmetic intervention."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K


def model_path(dataset: str, scope: str, arm: str) -> Path:
    return K.RUNS / dataset / scope / arm / f"{arm}.pt"


def load_params(dataset: str, scope: str, arm: str) -> dict[str, Any]:
    p = K.additive_params(model_path(dataset, scope, arm))
    meta = p["meta"]
    ds = K.data(dataset, meta.get("vocab_scope", scope))
    return {"p": p, "ds": ds, "meta": meta,
            "sd": float(meta["target_std"]) if dataset != "hiv" else 1.0}


def pair_counts(X, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(X.getrow(a).toarray()).ravel(),
            np.asarray(X.getrow(b).toarray()).ravel())


def size_inputs(ds, meta, rows: np.ndarray) -> np.ndarray:
    sl = ds.size_log()[rows]
    mu = np.asarray(meta["size_mean"], dtype=np.float64)
    sd = np.asarray(meta["size_std"], dtype=np.float64)
    return np.clip((sl - mu) / sd, -K.SIZE_CLIP, K.SIZE_CLIP)


def root_family(ds) -> np.ndarray:
    root = np.full(ds.n_struct, -1, dtype=np.int64)
    for j in range(ds.n_struct):
        p = int(ds.parent[j])
        root[j] = j if p < 0 else p
    return root


def decompose_pair(params, ds, meta, X, a: int, b: int, rep: str, root: np.ndarray):
    nA, nB = pair_counts(X, a, b)
    NA, NB = float(ds.n_atoms[a]), float(ds.n_atoms[b])
    sz = size_inputs(ds, meta, np.asarray([a, b]))
    fs = K.f_eval_size(params, sz.T)  # sz rows=molecules -> features x molecules
    d_size = float(fs[:, 1].sum() - fs[:, 0].sum())
    if rep == "NORM":
        denA = np.sqrt(max(NA, 1.0)); denB = np.sqrt(max(NB, 1.0))
        X4 = np.column_stack([nA / denA, nB / denA, nA / denB, nB / denB])
        F = K.f_eval(params, X4)  # p x 4
        faA, fbA, faB, fbB = F[:, 0], F[:, 1], F[:, 2], F[:, 3]
        d_count = 0.5 * ((fbA - faA) + (fbB - faB))
        d_norm = 0.5 * ((faB - faA) + (fbB - fbA))
    else:
        nref = float(meta["n_ref"]); den = np.sqrt(nref)
        X2 = np.column_stack([nA / den, nB / den])
        F = K.f_eval(params, X2)
        fa, fb = F[:, 0], F[:, 1]
        d_count = fb - fa
        d_norm = np.zeros_like(d_count)
    d_struct = d_count + d_norm
    changed = nA != nB
    xA = nA / np.sqrt(max(NA, 1.0)); xB = nB / np.sqrt(max(NB, 1.0))
    norm_only = (~changed) & (xA != xB)
    fam_net: dict[int, float] = {}
    fam_changed: dict[int, int] = {}
    for j in np.flatnonzero(changed | norm_only):
        r = int(root[j])
        fam_net[r] = fam_net.get(r, 0.0) + float(d_struct[j])
        if changed[j]:
            fam_changed[r] = fam_changed.get(r, 0) + 1
    return {"d_size": d_size, "d_count": d_count, "d_norm": d_norm,
            "d_struct": d_struct, "n_changed": int(changed.sum()),
            "n_norm_only": int(norm_only.sum()),
            "n_family_changed": len(fam_changed),
            "n_family_norm_only": len({int(root[j]) for j in np.flatnonzero(norm_only)}),
            "fam_net": fam_net, "fam_changed": fam_changed}

def run(dataset: str, scope: str, pool: str) -> dict[str, Any]:
    z = np.load(K.DATA / f"pair_eval_{dataset}_{scope}_{pool}.npz", allow_pickle=True)
    ga, gb = z["a_g"].astype(np.int64), z["b_g"].astype(np.int64)
    dy = z["dy"].astype(np.float64)
    out: dict[str, Any] = {"dataset": dataset, "scope": scope, "pool": pool,
                           "n_pairs": int(ga.size), "arms": {}}
    for arm in ("ADD-NORM", "ADD-RAW"):
        P = load_params(dataset, scope, arm)
        params, ds, meta = P["p"], P["ds"], P["meta"]
        root = root_family(ds)
        X = ds.structure_counts().tocsr()
        recs = [decompose_pair(params, ds, meta, X, int(a), int(b),
                               "NORM" if arm.endswith("NORM") else "RAW", root)
                for a, b in zip(ga, gb)]
        sd = P["sd"]
        # per-pair matrices
        dc = np.stack([r["d_count"] for r in recs]) * sd
        dn = np.stack([r["d_norm"] for r in recs]) * sd
        dsiz = np.asarray([r["d_size"] for r in recs]) * sd
        dstruct = np.stack([r["d_struct"] for r in recs]) * sd
        dz_model = z[f"dz_{arm}"].astype(np.float64)
        closure = dsiz + dstruct.sum(axis=1) - dz_model
        scale = np.maximum(np.abs(dz_model), 1.0)
        # arithmetic intervention: drop the norm component
        dz_no_norm = dsiz + dc.sum(axis=1)
        if dataset == "hiv":
            ev = dy != 0
            sign = np.sign(dy[ev])
            def correct(dz):
                c = np.where(np.sign(dz[ev]) == sign, 1.0, 0.0)
                return np.where(np.sign(dz[ev]) == 0, 0.5, c)
        else:
            ev = np.abs(dy) >= 0.5
            sign = np.sign(dy[ev])
            def correct(dz):
                c = (np.sign(dz[ev]) == sign).astype(float)
                return np.where(np.sign(dz[ev]) == 0, 0.5, c)
        c_orig = correct(dz_model)
        c_no = correct(dz_no_norm)
        c_raw = correct(z["dz_ADD-RAW"].astype(np.float64))
        corrected = int(((c_orig < 0.5) & (c_no > 0.5)).sum())
        broken = int(((c_orig > 0.5) & (c_no < 0.5)).sum())
        fam_change: dict[int, int] = {}
        for r in recs:
            for f in r["fam_changed"]:
                fam_change[f] = fam_change.get(f, 0) + 1
        fam_rows = sorted(({"coarse_column": int(f), "n_pairs_changed": int(n),
                            "canonical_key": str(ds.keys[f]) if f < ds.n_struct else ""}
                           for f, n in fam_change.items()),
                          key=lambda x: (-x["n_pairs_changed"], x["coarse_column"]))
        out["arms"][arm] = {
            "n_evaluable": int(ev.sum()),
            "closure_max_abs": float(np.abs(closure).max()) if closure.size else 0.0,
            "closure_max_rel": float((np.abs(closure) / scale).max()) if closure.size else 0.0,
            "d_count_abs_mean": float(np.mean(np.abs(dc).sum(axis=1))) if ev.any() else None,
            "d_norm_abs_mean": float(np.mean(np.abs(dn).sum(axis=1))) if ev.any() else None,
            "d_size_abs_mean": float(np.mean(np.abs(dsiz))) if ev.any() else None,
            "net_vs_gross": float(np.mean(np.abs(dstruct.sum(axis=1)) /
                                          np.maximum(np.abs(dstruct).sum(axis=1), 1e-12)))
                                  if ev.any() else None,
            "n_changed_mean": float(np.mean([r["n_changed"] for r in recs])) if recs else None,
            "n_norm_only_mean": float(np.mean([r["n_norm_only"] for r in recs])) if recs else None,
            "n_family_changed_mean": float(np.mean([r["n_family_changed"] for r in recs])) if recs else None,
            "n_family_norm_only_mean": float(np.mean([r["n_family_norm_only"] for r in recs])) if recs else None,
            "direction_accuracy_original": float(c_orig.mean()) if ev.any() else None,
            "direction_accuracy_without_norm": float(c_no.mean()) if ev.any() else None,
            "direction_accuracy_add_raw": float(c_raw.mean()) if ev.any() else None,
            "intervention_corrected": corrected, "intervention_broken": broken,
            "family_change_table_top": fam_rows[:20],
            "family_change_table": fam_rows,
        }
        np.savez_compressed(K.DATA / f"decomp_{dataset}_{scope}_{pool}_{arm}.npz",
                            dy=dy, d_size=dsiz, d_count=dc, d_norm=dn,
                            dz_model=dz_model, dz_without_norm=dz_no_norm,
                            a_g=ga, b_g=gb, eval_idx=ev)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    payload = {"round_id": K.ROUND_ID, "dataset": args.dataset, "runs": {}}
    for scope, pool in (("main", "check"), ("check", "check"), ("main", "fit"), ("check", "fit")):
        key = f"{scope}/{pool}"
        payload["runs"][key] = run(args.dataset, scope, pool)
        print(f"[decomp] {args.dataset} {key} done", flush=True)
    K.write_json(K.ANALYSIS / f"normalisation_diagnostics_{args.dataset}.json", payload)


if __name__ == "__main__":
    main()
