"""Phase 1A — the structural prediction functions a frozen model actually learned.

For every *activated* structure column of the frozen additive model we store the
canonical key (real structure identity), the D_fit non-zero input quantiles, the
function on a fixed grid (zero + 10/25/50/75/90 percentiles), the contribution range
over D_fit molecules, and the model's own function shape class.

Nothing here refits anything: the parameters are read from a frozen checkpoint and the
values are exact evaluations of ``f_j``.

Outputs
-------
``analysis/structure_functions_{dataset}.csv``  one row per activated structure column
``analysis/knowledge_{dataset}.json``           selection of the key families + stability
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch

import usk_common as K

GRID_Q = (0.10, 0.25, 0.50, 0.75, 0.90)
MIN_MOL_SUPPORT = {"hiv": 100, "lipo": 40}
MIN_SCAFFOLD_SUPPORT = {"hiv": 10, "lipo": 5}


# ---------------------------------------------------------------------------
# frozen designs / metadata
# ---------------------------------------------------------------------------


def structure_design(dataset: str) -> tuple[sp.csr_matrix, dict[str, Any]]:
    """Structure-only CSR block (no size columns) plus per-column metadata."""
    if dataset == "hiv":
        hiv = K.HIV()
        X = hiv.struct().tocsr()
        reg = K.hiv_registry()
        keys = np.concatenate([reg["C"]["canonical_key"].to_numpy().astype(str),
                               reg["F"]["canonical_key"].to_numpy().astype(str)])
        gran = np.array(["COARSE"] * K.HIV_N_C + ["FULL"] * K.HIV_N_F)
        family = np.concatenate([reg["C"]["family"].to_numpy().astype(str),
                                 reg["F"]["family"].to_numpy().astype(str)])
        doc = np.concatenate([reg["C"]["document_frequency_train"].to_numpy(),
                              reg["F"]["document_frequency_train"].to_numpy()])
        scaf = np.concatenate([reg["C"]["scaffold_frequency_train"].to_numpy(),
                               reg["F"]["scaffold_frequency_train"].to_numpy()])
        node_sig = np.concatenate([reg["C"]["node_signature"].to_numpy().astype(str),
                                   reg["F"]["node_signature"].to_numpy().astype(str)])
        bond_sig = np.concatenate([reg["C"]["bond_signature"].to_numpy().astype(str),
                                   reg["F"]["bond_signature"].to_numpy().astype(str)])
        parent = K.full_parent_columns()
        parent_col = np.concatenate([np.full(K.HIV_N_C, -1, dtype=np.int64), parent])
        types = None
        n_atoms = hiv.n_atoms
    else:
        lipo = K.Lipo()
        with np.load(K.DATA / "lipo_design_cf_v1.npz") as z:
            C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]))
            F = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]))
            keys = np.concatenate([np.asarray(z["coarse_keys"]).astype(str),
                                   np.asarray(z["full_keys"]).astype(str)])
            family = np.concatenate([z["coarse_family"], z["full_family"]]).astype(np.int64)
            family = np.array([K.FAMILIES[int(f)] for f in family])
            doc = np.concatenate([z["coarse_doc"], z["full_doc"]])
            scaf = np.concatenate([z["coarse_scaffold"], z["full_scaffold"]])
            parent = np.asarray(z["full_parent"], dtype=np.int64)
            n_atoms = np.asarray(z["n_atoms"], dtype=np.int64)
        X = sp.hstack([C, F], format="csr")
        gran = np.array(["COARSE"] * C.shape[1] + ["FULL"] * F.shape[1])
        parent_col = np.concatenate([np.full(C.shape[1], -1, dtype=np.int64), parent])
        node_sig = np.array([""] * len(keys))
        bond_sig = np.array([""] * len(keys))
        types = None
    meta = {"keys": keys, "granularity": gran, "family": family, "doc": doc.astype(np.int64),
            "scaffold": scaf.astype(np.int64), "parent": parent_col,
            "node_signature": node_sig, "bond_signature": bond_sig, "n_atoms": n_atoms}
    return X, meta


def load_model_params(path: Path, dataset: str) -> dict[str, np.ndarray]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: np.asarray(v, dtype=np.float64) for k, v in blob["state_dict"].items()}
    n_size = 2
    return {"a": sd["a"][n_size:], "v": sd["v"][n_size:], "t": sd["t"][n_size:],
            "bias": float(np.asarray(sd["bias"]).reshape(-1)[0]),
            "n_size_in_model": n_size, "meta": blob.get("meta", {})}


def f_eval(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """``f_j(x)`` for every column j and every value in ``x`` (broadcast over a grid)."""
    a, v, t = params["a"], params["v"], params["t"]
    x2 = np.asarray(x, dtype=np.float64)
    if x2.ndim == 1:
        x2 = x2[:, None]
    r = np.maximum(x2[:, :, None] - t[:, None, :], 0.0) - np.maximum(-t[:, None, :], 0.0)
    return a[:, None] * x2 + (v[:, None, :] * r).sum(axis=-1)


def row_feature_sums(X: sp.csr_matrix, params: dict[str, np.ndarray]) -> tuple[np.ndarray, sp.csr_matrix]:
    """Return per-cell contributions as a CSR matrix of the same sparsity as ``X``."""
    a, v, t = params["a"], params["v"], params["t"]
    out = X.tocsr(copy=True)
    indptr, indices, data = out.indptr, out.indices, out.data
    vals = np.empty_like(data)
    for start in range(0, X.shape[0], 8192):
        stop = min(start + 8192, X.shape[0])
        lo, hi = indptr[start], indptr[stop]
        if hi == lo:
            continue
        j = indices[lo:hi]
        x = data[lo:hi]
        r = np.maximum(x[:, None] - t[j], 0.0) - np.maximum(-t[j], 0.0)
        vals[lo:hi] = a[j] * x + (v[j] * r).sum(axis=1)
    out.data = vals
    return out, out.sum(axis=1).A.ravel()


def support_stats(X: sp.csr_matrix, meta: dict[str, Any], rows: np.ndarray,
                  scaffolds: np.ndarray) -> dict[str, np.ndarray]:
    sub = X[rows].tocsr()
    doc = np.asarray((sub > 0).sum(axis=0)).ravel().astype(np.int64)
    # scaffold support: count distinct scaffolds per column over ``rows``
    codes, inv = np.unique(scaffolds[rows].astype(str), return_inverse=True)
    coo = sub.tocoo()
    seen = np.zeros((len(codes), X.shape[1]), dtype=bool)
    seen[inv[coo.row], coo.col] = True
    scaf = seen.sum(axis=0).astype(np.int64)
    return {"doc_fit": doc, "scaffold_fit": scaf}


def quantile_grid(X: sp.csr_matrix, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-column non-zero D_fit quantiles (and count of non-zero cells)."""
    sub = X[rows].tocsr()
    n_cols = X.shape[1]
    grid = np.zeros((n_cols, len(GRID_Q)), dtype=np.float64)
    nz_count = np.zeros(n_cols, dtype=np.int64)
    coo = sub.tocoo()
    order = np.argsort(coo.col, kind="mergesort")
    cols_sorted = coo.col[order]
    vals_sorted = coo.data[order]
    bounds = np.searchsorted(cols_sorted, np.arange(n_cols + 1))
    for j in range(n_cols):
        lo, hi = bounds[j], bounds[j + 1]
        nz_count[j] = hi - lo
        if hi > lo:
            grid[j] = np.quantile(vals_sorted[lo:hi], GRID_Q)
    return grid, nz_count


def shape_class(fgrid: np.ndarray, amp: float, scale: float) -> str:
    """Classify the frozen function on its own percentile grid (zero included)."""
    if amp < 1e-3 * max(scale, 1e-9):
        return "weak_change"
    d = np.diff(fgrid)
    tol = 0.15 * amp
    up = (d > tol).sum()
    down = (d < -tol).sum()
    flat = (np.abs(d) <= tol).sum()
    # near-linear first: a straight line that changes a lot is "near_linear" even though
    # it is also monotone (the two labels are not independent, so we fix the order)
    x = np.arange(fgrid.size)
    coef = np.polyfit(x, fgrid, 1)
    resid = fgrid - np.polyval(coef, x)
    r2 = 1.0 - float((resid ** 2).sum() / max(((fgrid - fgrid.mean()) ** 2).sum(), 1e-12))
    if r2 > 0.98:
        return "near_linear"
    if down == 0 and up > 0:
        return "monotone_increasing"
    if up == 0 and down > 0:
        return "monotone_decreasing"
    if up > 0 and down > 0 and flat >= 1:
        return "saturating"
    return "non_monotone"


def analyse(dataset: str, model_path: Path, standardise_size: bool = True) -> dict[str, Any]:
    X, meta = structure_design(dataset)
    params = load_model_params(model_path, dataset)
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    check = np.asarray(internal[f"{dataset}_check"])
    if dataset == "hiv":
        data = K.HIV()
    else:
        data = K.Lipo()
    y = data.y
    if dataset == "hiv":
        scaffolds = K.HIV().scaffold
    else:
        scaffolds = K.Lipo().scaffold

    grid, nz_count = quantile_grid(X, fit)
    sup = support_stats(X, meta, fit, scaffolds)
    # function on the fixed grid, zero first
    xgrid = np.concatenate([np.zeros((X.shape[1], 1)), grid], axis=1)
    fgrid = f_eval(params, xgrid)                              # (n_cols, n_grid)
    contrib, row_sum = row_feature_sums(X, params)

    amp = fgrid.max(axis=1) - fgrid.min(axis=1)
    scale = float(np.median(amp) + 1e-12)
    shapes = [shape_class(fgrid[j], float(amp[j]), scale) for j in range(X.shape[1])]

    # contribution range on D_fit molecules (and on D_check)
    def ranges(rows: np.ndarray) -> dict[str, np.ndarray]:
        sub = contrib[rows]
        coo = sub.tocoo()
        lo = np.zeros(X.shape[1])
        hi = np.zeros(X.shape[1])
        if coo.nnz:
            order = np.argsort(coo.col, kind="mergesort")
            cs, vs = coo.col[order], coo.data[order]
            bounds = np.searchsorted(cs, np.arange(X.shape[1] + 1))
            for j in range(X.shape[1]):
                a, b = bounds[j], bounds[j + 1]
                if b > a:
                    lo[j] = vs[a:b].min()
                    hi[j] = vs[a:b].max()
        return {"lo": lo, "hi": hi, "n_cells": np.asarray(
            np.bincount(coo.col, minlength=X.shape[1]), dtype=np.int64)}

    rng_fit = ranges(fit)
    rng_check = ranges(check)

    # family aggregation: coarse + its retained FULL children (per molecule)
    parent = meta["parent"]
    full_children = {p: np.flatnonzero(parent == p) for p in np.unique(parent[parent >= 0])}
    root_cols = np.flatnonzero(parent < 0)
    dense_contrib = contrib
    # per-family totals
    fam_stats = []
    for p in root_cols.tolist():
        kids = full_children.get(p, np.array([], dtype=np.int64))
        coarse_c = np.asarray(dense_contrib[fit][:, p].sum(axis=1)).ravel()
        kid_c = (np.asarray(dense_contrib[fit][:, kids].sum(axis=1)).ravel() if kids.size
                 else np.zeros(fit.size))
        net = coarse_c + kid_c
        g = np.abs(coarse_c) + np.abs(kid_c)
        ratio = float(np.abs(net).mean() / max(np.abs(coarse_c).mean() + np.abs(kid_c).mean(), 1e-12))
        fam_stats.append({"column": int(p), "n_full_children": int(kids.size),
                          "mean_coarse": float(coarse_c.mean()),
                          "mean_full_sum": float(kid_c.mean()),
                          "mean_net": float(net.mean()),
                          "gross": float(g.mean()),
                          "cancel_ratio": ratio,
                          "support_doc": int(meta["doc"][p]),
                          "support_scaffold": int(meta["scaffold"][p])})

    rows_out = []
    for j in range(X.shape[1]):
        rows_out.append({
            "column": j, "granularity": meta["granularity"][j], "family": meta["family"][j],
            "canonical_key": meta["keys"][j], "parent_column": int(parent[j]),
            "node_signature": meta["node_signature"][j], "bond_signature": meta["bond_signature"][j],
            "doc_train": int(meta["doc"][j]), "scaffold_train": int(meta["scaffold"][j]),
            "doc_fit": int(sup["doc_fit"][j]), "scaffold_fit": int(sup["scaffold_fit"][j]),
            "nonzero_cells_fit": int(nz_count[j]),
            "q10": grid[j, 0], "q25": grid[j, 1], "q50": grid[j, 2], "q75": grid[j, 3],
            "q90": grid[j, 4],
            "f0": fgrid[j, 0], "f10": fgrid[j, 1], "f25": fgrid[j, 2], "f50": fgrid[j, 3],
            "f75": fgrid[j, 4], "f90": fgrid[j, 5],
            "amplitude": float(amp[j]), "shape": shapes[j],
            "contrib_min_fit": float(rng_fit["lo"][j]), "contrib_max_fit": float(rng_fit["hi"][j]),
            "contrib_cells_fit": int(rng_fit["n_cells"][j]),
            "contrib_min_check": float(rng_check["lo"][j]),
            "contrib_max_check": float(rng_check["hi"][j]),
        })
    import csv

    out_csv = K.ANALYSIS / f"structure_functions_{dataset}.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    payload = {"round_id": K.ROUND_ID, "dataset": dataset,
               "model": {"path": K.rel(model_path), "sha256": K.sha256_file(model_path),
                         "n_structure_columns": int(X.shape[1])},
               "grid": {"points": ["zero"] + [f"q{int(q * 100)}" for q in GRID_Q],
                        "quantiles": list(GRID_Q), "fit_rows": int(fit.size)},
               "absolute_sums": {"n_rows": int(X.shape[0]),
                                 "sum_abs_contrib_mean": float(np.abs(contrib.data).mean()),
                                 "row_sum_abs_mean": float(np.abs(row_sum).mean())},
               "family_stats": fam_stats,
               "shape_counts": {s: int(sum(1 for x in shapes if x == s))
                                for s in sorted(set(shapes))},
               "csv": {"path": K.rel(out_csv), "sha256": K.sha256_file(out_csv)}}
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    payload = analyse(args.dataset, Path(args.model))
    K.write_json(K.ANALYSIS / f"knowledge_{args.dataset}.json", payload)
    print(f"[1A] {args.dataset} shapes={payload['shape_counts']}", flush=True)


if __name__ == "__main__":
    main()
