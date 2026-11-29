"""Phase 2B — cross-fold structural-function stability in physical-count coordinates."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K


def f_one(params, j: int, x: np.ndarray) -> np.ndarray:
    a = float(params["a"][j]); v = params["v"][j]; t = params["t"][j]
    x = np.asarray(x, dtype=np.float64)
    r = np.maximum(x[..., None] - t, 0.0) - np.maximum(-t, 0.0)
    return a * x + (v * r).sum(axis=-1)


def load_folds(dataset: str, rep: str) -> list[dict[str, Any]]:
    out = []
    for k in range(3):
        arm = f"ADD-{rep}"
        p = K.additive_params(K.RUNS / dataset / f"fold{k}" / arm / f"{arm}.pt")
        out.append({"params": p, "nref": float(p["meta"]["n_ref"]),
                    "label": f"fold{k}"})
    return out


def family_root(ds) -> np.ndarray:
    root = np.empty(ds.n_struct, dtype=np.int64)
    for j in range(ds.n_struct):
        par = int(ds.parent[j])
        root[j] = j if par < 0 else par
    return root


def stability(dataset: str) -> tuple[list[dict], dict[str, Any]]:
    ds = K.data(dataset, "check")
    internal = K.internal()
    fit = internal[f"{dataset}_fit"]
    doc, scaf = ds.support(fit)
    min_mol, min_scaf = ((100, 10) if dataset == "hiv" else (40, 5))
    nrefs = np.percentile(ds.n_atoms[fit], [25, 50, 75]).astype(float)
    folds = {rep: load_folds(dataset, rep) for rep in ("NORM", "RAW")}
    Xs = ds.structure_counts().tocsr()
    Xchk = Xs[internal[f"{dataset}_check"]]
    n_chk = ds.n_atoms[internal[f"{dataset}_check"]].astype(np.float64)
    rows: list[dict] = []
    for j in range(ds.n_struct):
        if doc[j] < 1:
            continue
        # observed nonzero integer counts within each fold's actual training rows
        sets = []
        for k in range(3):
            tr = fit[internal[f"{dataset}_fold"] != k]
            col = Xs[tr, j]
            sets.append(set(np.unique(np.round(col.data).astype(np.int64)).tolist()))
        shared = sorted(set.intersection(*sets))
        if len(shared) < 2:
            continue
        grid = np.asarray(shared, dtype=np.float64)
        vals: dict[str, np.ndarray] = {}
        amps = {}
        for rep in ("NORM", "RAW"):
            F = np.empty((3, grid.size, nrefs.size if rep == "NORM" else 1))
            for k, f in enumerate(folds[rep]):
                if rep == "NORM":
                    for ni, N in enumerate(nrefs):
                        F[k, :, ni] = f_one(f["params"], j, grid / np.sqrt(N))
                else:
                    F[k, :, 0] = f_one(f["params"], j, grid / np.sqrt(f["nref"]))
            vals[rep] = F
            amp = np.median(np.ptp(F, axis=1))
            amps[rep] = float(amp) if np.isfinite(amp) else 0.0
        # D_check molecule contributions for this structure
        col = Xchk.getcol(j)
        rr = col.nonzero()[0]
        cc = np.asarray(col[rr].toarray()).ravel() if rr.size else np.array([])
        dchk = {}
        for rep in ("NORM", "RAW"):
            if rr.size == 0:
                dchk[rep] = {"std": None, "range_rel": None, "n": 0}
                continue
            V = np.empty((3, rr.size))
            for k, f in enumerate(folds[rep]):
                den = np.sqrt(n_chk[rr]) if rep == "NORM" else np.full(rr.size, np.sqrt(f["nref"]))
                V[k] = f_one(f["params"], j, cc / den)
            std = np.std(V, axis=0)
            amps_here = np.ptp(V, axis=0)
            dchk[rep] = {"std": float(np.median(std)),
                         "range_rel": float(np.median(std / np.maximum(amps_here, 1e-12))),
                         "n": int(rr.size)}
        rec = {"dataset": dataset, "structure_column": int(j),
               "canonical_key": str(ds.keys[j]), "granularity": str(ds.granularity[j]),
               "family": str(ds.family[j]), "support_doc": int(doc[j]),
               "support_scaffold": int(scaf[j]),
               "primary": bool(doc[j] >= min_mol and scaf[j] >= min_scaf),
               "count_min": int(grid[0]), "count_max": int(grid[-1]),
               "n_shared_counts": int(grid.size)}
        for rep in ("NORM", "RAW"):
            F = vals[rep]
            nN = F.shape[2]
            diff = F[-1] - F[0]  # placeholder to keep shape explicit
            ptp = np.ptp(F, axis=1)  # folds x Nref
            amp = amps[rep]
            # direction agreement across folds for each size reference
            hi = F[:, -1, :] - F[:, 0, :]
            signs = np.sign(hi)
            agree = []
            for ni in range(nN):
                s = signs[:, ni]
                nz = s[s != 0]
                agree.append(1.0 if nz.size and np.all(nz == nz[0]) else 0.0)
            dir_agree = float(np.mean(agree))
            # local interval direction agreement (more informative than endpoint sign)
            dsign = np.sign(np.diff(F, axis=1))
            loc_agree = []
            for ni in range(nN):
                for kk in range(dsign.shape[1]):
                    ss = dsign[:, kk, ni]
                    nz = ss[ss != 0]
                    loc_agree.append(1.0 if nz.size and np.all(nz == nz[0]) else 0.0)
            local_agree = float(np.mean(loc_agree)) if loc_agree else 1.0
            maj = np.sign(np.median(hi))
            flip = int(np.any((signs != 0) & (signs != maj)))
            std = np.std(F, axis=0)  # ncounts x Nref
            xstd = float(np.median(std))
            rec[f"{rep}_amp_median"] = amp
            rec[f"{rep}_direction_agreement"] = dir_agree
            rec[f"{rep}_local_direction_agreement"] = local_agree
            rec[f"{rep}_sign_flip"] = flip
            rec[f"{rep}_xfold_std_median"] = xstd
            rec[f"{rep}_xfold_std_norm"] = float(xstd / max(amp, 1e-12))
            rec[f"{rep}_dcheck_std_median"] = dchk[rep]["std"]
            rec[f"{rep}_dcheck_std_norm"] = dchk[rep]["range_rel"]
            rec[f"{rep}_dcheck_support_n"] = dchk[rep]["n"]
            # size-reference sensitivity at the median count
            mid = F.shape[1] // 2
            if rep == "NORM":
                rec[f"{rep}_size_ref_range"] = float(np.ptp(F[0, mid, :]) / max(amp, 1e-12))
            else:
                rec[f"{rep}_size_ref_range"] = 0.0
        rec["raw_vs_norm_std_ratio"] = (rec["RAW_xfold_std_norm"] /
                                        max(rec["NORM_xfold_std_norm"], 1e-12))
        rec["raw_vs_norm_dcheck_ratio"] = ((rec["RAW_dcheck_std_norm"] /
                                            max(rec["NORM_dcheck_std_norm"], 1e-12))
                                           if rec["RAW_dcheck_std_norm"] is not None else None)
        rows.append(rec)
    prim = [r for r in rows if r["primary"]]
    def med(key, subset):
        vals = [r[key] for r in subset if r[key] is not None and np.isfinite(r[key])]
        return float(np.median(vals)) if vals else None
    summary = {
        "round_id": K.ROUND_ID, "dataset": dataset,
        "n_structures_all": len(rows), "n_primary": len(prim),
        "support_rule": {"min_molecules": min_mol, "min_scaffolds": min_scaf},
        "size_references": nrefs.tolist(),
        "vocab": "D_FIT_VOCAB_TRANSDUCTIVE_FOLD_DIAGNOSTIC",
        "primary_medians": {
            "NORM_direction_agreement": med("NORM_direction_agreement", prim),
            "RAW_direction_agreement": med("RAW_direction_agreement", prim),
            "NORM_local_direction_agreement": med("NORM_local_direction_agreement", prim),
            "RAW_local_direction_agreement": med("RAW_local_direction_agreement", prim),
            "NORM_xfold_std_norm": med("NORM_xfold_std_norm", prim),
            "RAW_xfold_std_norm": med("RAW_xfold_std_norm", prim),
            "NORM_dcheck_std_norm": med("NORM_dcheck_std_norm", prim),
            "RAW_dcheck_std_norm": med("RAW_dcheck_std_norm", prim),
            "raw_vs_norm_std_ratio": med("raw_vs_norm_std_ratio", prim),
            "raw_vs_norm_dcheck_ratio": med("raw_vs_norm_dcheck_ratio", prim),
        },
        "win_counts_primary": {
            "RAW_more_stable_xfold": int(sum(1 for r in prim if r["raw_vs_norm_std_ratio"] < 1)),
            "NORM_more_stable_xfold": int(sum(1 for r in prim if r["raw_vs_norm_std_ratio"] > 1)),
            "ties": int(sum(1 for r in prim if r["raw_vs_norm_std_ratio"] == 1)),
        },
        "all_structure_medians": {
            "NORM_xfold_std_norm": med("NORM_xfold_std_norm", rows),
            "RAW_xfold_std_norm": med("RAW_xfold_std_norm", rows),
            "NORM_direction_agreement": med("NORM_direction_agreement", rows),
            "RAW_direction_agreement": med("RAW_direction_agreement", rows),
            "NORM_local_direction_agreement": med("NORM_local_direction_agreement", rows),
            "RAW_local_direction_agreement": med("RAW_local_direction_agreement", rows),
        },
    }
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    rows, summary = stability(args.dataset)
    fields = sorted({k for r in rows for k in r})
    with (K.ANALYSIS / f"function_stability_{args.dataset}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    K.write_json(K.ANALYSIS / f"function_stability_summary_{args.dataset}.json", summary)
    print(f"[stability] {args.dataset} rows={len(rows)} primary={summary['n_primary']} "
          f"medians={summary['primary_medians']}", flush=True)


if __name__ == "__main__":
    main()
