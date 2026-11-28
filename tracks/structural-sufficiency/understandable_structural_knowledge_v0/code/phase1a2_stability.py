"""Phase 1A.2 — fold stability of the learned structure functions, and the key families.

Uses the three D_fit scaffold-fold diagnostic models (fixed 7 HIV / 120 Lipo epochs, no
checkpoint selection).  The comparison grid is fixed by the *D_fit* non-zero quantiles so
that shape differences are not produced by different input supports.

For every structure column and for every COARSE family aggregate we report
``direction agreement``, ``normalised shape distance``, ``amplitude variation`` and
``per-molecule contribution correlation`` across the three folds, and we compare the
single-structure values with the family-level values (H3/FAMILY_LEVEL_KNOWLEDGE).

Then six new key families per dataset are frozen by deterministic ranking:

1. two with the strongest function action among supported structures;
2. two with the least stable function across folds;
3. two COARSE families whose coarse and FULL contributions most strongly cancel.

The historical anchors (FULL1773/FULL1783, COARSE175/FULL820, COARSE419/FULL2078) are
reported separately and never counted as new findings.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import phase1a_functions as A
import usk_common as K

HISTORICAL_ANCHORS = {
    "hiv": {
        "FULL1773_vs_FULL1783": {"columns": [754 + 1773, 754 + 1783],
                                 "why": "same atom-attribute multiset, different internal topology"},
        "COARSE175_with_FULL820": {"columns": [175, 754 + 820],
                                   "why": "COARSE/FULL parent-child (CF2 group)"},
        "COARSE419_with_FULL2078": {"columns": [419, 754 + 2078],
                                    "why": "aromatic carbon–sulfur family, historical negative increment"},
    },
    "lipo": {},
}


def fold_features(model_paths: list[Path], X: sp.csr_matrix, fit: np.ndarray,
                  grid: np.ndarray) -> dict[str, Any]:
    """Function values on the fixed grid and per-molecule contributions, per fold."""
    xgrid = np.concatenate([np.zeros((X.shape[1], 1)), grid], axis=1)
    fg, contrib, params = [], [], []
    for p in model_paths:
        pr = A.load_model_params(p, "hiv")
        fg.append(A.f_eval(pr, xgrid))
        contrib.append(A.row_feature_sums(X, pr)[0])
        params.append(pr)
    centred = [f - f[:, :1] for f in fg]
    norm = [np.maximum(np.abs(c).max(axis=1), 1e-9) for c in centred]
    shape = [c / n[:, None] for c, n in zip(centred, norm)]
    direction = np.stack([np.sign(c[:, 3]) for c in centred])       # q50 column
    amp = np.stack([f.max(axis=1) - f.min(axis=1) for f in fg])
    return {"fgrid": np.stack(fg), "shape": np.stack(shape), "direction": direction,
            "amp": amp, "contrib": contrib, "params": params}


def stability_scores(feat: dict[str, Any], X: sp.csr_matrix, fit: np.ndarray) -> dict[str, np.ndarray]:
    shape = feat["shape"]
    direction = feat["direction"]
    amp = feat["amp"]
    n_folds = shape.shape[0]
    pairs = [(a, b) for a in range(n_folds) for b in range(a + 1, n_folds)]
    sd = np.mean([np.linalg.norm(shape[a] - shape[b], axis=1) / np.sqrt(shape.shape[2])
                  for a, b in pairs], axis=0)
    dir_agree = np.mean([(direction[a] == direction[b]).astype(float) for a, b in pairs], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        amp_cv = np.std(amp, axis=0) / np.maximum(np.abs(np.mean(amp, axis=0)), 1e-9)
    amp_mean = np.mean(amp, axis=0)
    # per-molecule contribution agreement (only molecules where the column is active)
    active = X[:, :].tocsr()
    contrib = feat["contrib"]
    corr = np.full(X.shape[1], np.nan)
    rel = np.full(X.shape[1], np.nan)
    for j in range(X.shape[1]):
        col = np.asarray(X[:, j].todense()).ravel()
        rows = np.flatnonzero(col > 0)
        if rows.size < 30:
            continue
        vals = [np.asarray(c[:, j].todense()).ravel()[rows] for c in contrib]
        if np.std(vals[0]) < 1e-12:
            corr[j] = 1.0 if np.allclose(vals[0], vals[1]) else 0.0
            continue
        corr[j] = float(np.mean([np.corrcoef(vals[a], vals[b])[0, 1] for a, b in pairs]))
        rel[j] = float(np.mean([np.mean(np.abs(vals[a] - vals[b]))
                                / max(np.mean(np.abs(vals[0])), 1e-12) for a, b in pairs]))
    return {"shape_distance": sd, "direction_agreement": dir_agree, "amp_cv": amp_cv,
            "amp_mean": amp_mean, "contrib_corr": corr, "contrib_rel_change": rel}


def family_aggregate_contrib(contrib_list: list[sp.csr_matrix], meta: dict[str, Any],
                             fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-family totals (COARSE + its retained FULL children) for every fold model."""
    parent = meta["parent"]
    roots = np.flatnonzero(parent < 0)
    n_cols = parent.size
    rows, cols = [], []
    for r_i, p in enumerate(roots.tolist()):
        rows.append(r_i)
        cols.append(p)
        for c in np.flatnonzero(parent == p).tolist():
            rows.append(r_i)
            cols.append(c)
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(roots.size, n_cols))
    fam = [(c[fit] @ M.T).tocsr() for c in contrib_list]
    return fam, roots


def select_keys(dataset: str, X: sp.csr_matrix, meta: dict[str, Any], fit: np.ndarray,
                feat: dict[str, Any], stab: dict[str, np.ndarray],
                knowledge: dict[str, Any]) -> dict[str, Any]:
    doc = meta["doc"]
    scaf = meta["scaffold"]
    min_mol = A.MIN_MOL_SUPPORT[dataset]
    min_scaf = A.MIN_SCAFFOLD_SUPPORT[dataset]
    pool = np.flatnonzero((doc >= min_mol) & (scaf >= min_scaf) & (stab["amp_mean"] > 1e-6))
    anchors = set()
    for v in HISTORICAL_ANCHORS.get(dataset, {}).values():
        anchors.update(v["columns"])

    def key(j: int) -> str:
        return meta["keys"][j]

    strong = sorted([j for j in pool.tolist() if j not in anchors],
                    key=lambda j: (-stab["amp_mean"][j], key(j)))[:2]
    # instability is only interesting among structures whose action is non-trivial:
    # restrict to amplitudes at or above the pool median before ranking by shape distance
    amp_med = float(np.median(stab["amp_mean"][pool]))
    non_trivial = [j for j in pool.tolist() if j not in anchors and j not in strong
                   and stab["amp_mean"][j] >= amp_med]
    unstable = sorted(non_trivial, key=lambda j: (-stab["shape_distance"][j], key(j)))[:2]
    family_rows = sorted([r for r in knowledge["family_stats"]
                          if r["support_doc"] >= min_mol and r["support_scaffold"] >= min_scaf
                          and r["n_full_children"] > 0 and r["cancel_ratio"] <= 0.85],
                         key=lambda r: (-(r["gross"] * (1.0 - r["cancel_ratio"])), r["column"]))
    cancelling = []
    for r in family_rows:
        if r["column"] in anchors or r["column"] in strong or r["column"] in unstable:
            continue
        cancelling.append(r["column"])
        if len(cancelling) == 2:
            break

    def describe(j: int, tag: str) -> dict[str, Any]:
        return {
            "role": tag, "column": int(j), "granularity": meta["granularity"][j],
            "family": meta["family"][j], "canonical_key": meta["keys"][j],
            "node_signature": meta["node_signature"][j],
            "bond_signature": meta["bond_signature"][j],
            "doc_fit": int(doc[j]), "scaffold_fit": int(meta["scaffold"][j]),
            "amp_mean_over_folds": float(stab["amp_mean"][j]),
            "shape_distance_over_folds": float(stab["shape_distance"][j]),
            "direction_agreement": float(stab["direction_agreement"][j]),
            "amp_cv": float(stab["amp_cv"][j]),
            "contrib_corr": (None if not np.isfinite(stab["contrib_corr"][j])
                             else float(stab["contrib_corr"][j])),
            "contrib_rel_change": (None if not np.isfinite(stab["contrib_rel_change"][j])
                                   else float(stab["contrib_rel_change"][j])),
            "fgrid_mean": [round(float(x), 6) for x in feat["fgrid"][:, j, :].mean(axis=0)],
            "parent_column": int(meta["parent"][j]),
        }

    out = {"pool_size": int(pool.size), "thresholds": {"min_mol": min_mol, "min_scaffold": min_scaf},
           "instability_pool": {"n_non_trivial": int(len(non_trivial)),
                                "amp_median_threshold": amp_med,
                                "cancellation_ratio_ceiling": 0.85},
           "strong": [describe(j, "strong_supported_action") for j in strong],
           "unstable": [describe(j, "fold_unstable") for j in unstable],
           "cancelling_families": [
               {"role": "coarse_full_cancellation", **{k: r[k] for k in
                                                       ("column", "n_full_children", "mean_coarse",
                                                        "mean_full_sum", "mean_net", "gross",
                                                        "cancel_ratio", "support_doc",
                                                        "support_scaffold")},
                "canonical_key": meta["keys"][r["column"]]}
               for r in family_rows if r["column"] in cancelling],
           "historical_anchors": HISTORICAL_ANCHORS.get(dataset, {})}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--model", required=True, help="full-Train frozen additive model")
    ap.add_argument("--folds", nargs="+", required=True, help="three D_fit fold models")
    args = ap.parse_args()
    X, meta = A.structure_design(args.dataset)
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{args.dataset}_fit"])
    grid, _ = A.quantile_grid(X, fit)
    feat = fold_features([Path(p) for p in args.folds], X, fit, grid)
    stab = stability_scores(feat, X, fit)
    fam, roots = family_aggregate_contrib(feat["contrib"], meta, fit)
    # family vs single-structure stability, on identical molecules (D_fit rows)
    rows = fit
    single_corr, family_corr = [], []
    for r_i, p in enumerate(roots.tolist()):
        vals = [np.asarray(c[rows][:, p].todense()).ravel() for c in feat["contrib"]]
        act = np.abs(vals[0]) > 0
        if act.sum() < 50 or np.std(vals[0][act]) < 1e-12:
            continue
        family_vals = [np.asarray(fam[k][:, r_i].todense()).ravel() for k in range(len(fam))]
        if np.std(family_vals[0][act]) < 1e-12:
            continue
        single_corr.append(np.corrcoef(vals[0][act], vals[1][act])[0, 1])
        family_corr.append(np.corrcoef(family_vals[0][act], family_vals[1][act])[0, 1])
    knowledge = K.read_json(K.ANALYSIS / f"knowledge_{args.dataset}.json")
    sel = select_keys(args.dataset, X, meta, fit, feat, stab, knowledge)
    oof = {}
    for k in range(3):
        f = K.RUNS / "diag" / f"{'H' if args.dataset == 'hiv' else 'L'}-DIAG-FOLD{k}_predictions.npz"
        if f.exists():
            z = dict(np.load(f, allow_pickle=True))
            oof[k] = np.asarray(z["pred_valid"])
    payload = {
        "round_id": K.ROUND_ID, "dataset": args.dataset,
        "fold_models": [{"path": K.rel(p), "sha256": K.sha256_file(p)} for p in args.folds],
        "full_model": {"path": K.rel(args.model), "sha256": K.sha256_file(args.model)},
        "grid_definition": "D_fit non-zero 10/25/50/75/90 percentiles (identical for all folds)",
        "stability": {
            "n_columns": int(X.shape[1]),
            "shape_distance_median": float(np.nanmedian(stab["shape_distance"])),
            "shape_distance_p90": float(np.nanquantile(stab["shape_distance"], 0.90)),
            "direction_agreement_mean": float(np.nanmean(stab["direction_agreement"])),
            "frac_direction_fully_agree": float(np.nanmean(stab["direction_agreement"] == 1.0)),
            "amp_cv_median": float(np.nanmedian(stab["amp_cv"])),
            "contrib_corr_median": float(np.nanmedian(stab["contrib_corr"])),
            "contrib_rel_change_median": float(np.nanmedian(stab["contrib_rel_change"])),
            "family_single_structure_contrib_corr_mean": float(np.mean(single_corr)),
            "family_aggregate_contrib_corr_mean": float(np.mean(family_corr)),
            "n_families_compared": int(len(family_corr)),
        },
        "selection": sel,
        "csv": K.rel(K.ANALYSIS / f"structure_functions_{args.dataset}.csv"),
    }
    # per-column stability table for the ledger
    import csv

    out_csv = K.ANALYSIS / f"stability_{args.dataset}.csv"
    fields = ["column", "granularity", "family", "canonical_key", "doc_fit", "scaffold_fit",
              "amp_mean", "shape_distance", "direction_agreement", "amp_cv",
              "contrib_corr", "contrib_rel_change"]
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for j in range(X.shape[1]):
            w.writerow({"column": j, "granularity": meta["granularity"][j],
                        "family": meta["family"][j], "canonical_key": meta["keys"][j],
                        "doc_fit": int(meta["doc"][j]), "scaffold_fit": int(meta["scaffold"][j]),
                        "amp_mean": float(stab["amp_mean"][j]),
                        "shape_distance": float(stab["shape_distance"][j]),
                        "direction_agreement": float(stab["direction_agreement"][j]),
                        "amp_cv": float(stab["amp_cv"][j]),
                        "contrib_corr": ("" if not np.isfinite(stab["contrib_corr"][j])
                                         else float(stab["contrib_corr"][j])),
                        "contrib_rel_change": ("" if not np.isfinite(stab["contrib_rel_change"][j])
                                              else float(stab["contrib_rel_change"][j]))})
    payload["stability_csv"] = {"path": K.rel(out_csv), "sha256": K.sha256_file(out_csv)}
    K.write_json(K.ANALYSIS / f"key_structures_{args.dataset}.json", payload)
    print(f"[1A2] {dataset}" + " " if False else "", end="")
    print(f"[1A2] {args.dataset} stability={payload['stability']}", flush=True)
    print(f"[1A2] strong={[s['column'] for s in sel['strong']]} "
          f"unstable={[s['column'] for s in sel['unstable']]} "
          f"cancel={[c['column'] for c in sel['cancelling_families']]}", flush=True)


if __name__ == "__main__":
    main()
