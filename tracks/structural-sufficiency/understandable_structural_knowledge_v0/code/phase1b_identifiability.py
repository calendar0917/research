"""Phase 1B — identifiability of the structural knowledge.

Three separate questions, no attribution ranking:

1. **co-occurrence and redundancy** — identical count columns, near-duplicate columns,
   FULL/COARSE parent-child overlap, cancellation between positive and negative
   contributions, correlation of structure contribution with the size terms;
2. **attribution ambiguity** — the read-only parameter counterfactual
   ``a_p -> a_p - d`` and ``a_s -> a_s + d`` on all retained FULL children.  It must
   reproduce ``dz = -d * r_p(G)`` exactly, and it measures how much a *single*
   structure contribution moves while the family total barely changes;
3. **similar structures versus matched random pairs** — is the frozen function of a
   genuinely similar structure pair more similar than that of a support-matched random
   pair, beyond what fold-to-fold estimation noise explains?

Output: ``analysis/identifiability_{dataset}.json``.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import phase1a_functions as A
import usk_common as K

MAX_CORR_PAIRS = 400
HIGH_CORR = 0.95


# ---------------------------------------------------------------------------
# 1. co-occurrence / redundancy
# ---------------------------------------------------------------------------


def redundancy(X: sp.csr_matrix, meta: dict[str, Any], fit: np.ndarray) -> dict[str, Any]:
    """Identical count columns and near-duplicate presence patterns on D_fit."""
    sub = X[fit].tocsr()
    n = sub.shape[0]
    doc = np.asarray((sub > 0).sum(axis=0)).ravel()
    keep = np.flatnonzero(doc >= 50)
    B = (sub[:, keep] > 0).astype(np.float32).tocsr()
    P = np.asarray(B.sum(axis=0)).ravel() / n
    live = (P > 0) & (P < 1)
    idx_live = np.flatnonzero(live)
    cols = keep[idx_live]
    P = P[idx_live]
    sdv = np.sqrt(P * (1 - P))
    pairs = []
    n_high = 0
    block = 256
    for start in range(0, cols.size, block):
        sel = idx_live[start:start + block]
        Cb = (B[:, sel].T @ B[:, idx_live]).toarray()          # (|sel|, n_live)
        corr = (Cb / n - np.outer(P[start:start + sel.size], P)) / np.outer(
            sdv[start:start + sel.size], sdv)
        np.fill_diagonal(corr[:, start:start + sel.size], 0.0)
        for i_local, i_global in enumerate(range(start, start + sel.size)):
            row = corr[i_local, i_global + 1:]
            hits = np.flatnonzero(row >= HIGH_CORR)
            n_high += hits.size
            for h in hits[:40]:
                j_global = i_global + 1 + int(h)
                a, b = int(cols[i_global]), int(cols[j_global])
                pairs.append({"a": a, "b": b, "corr": float(row[h]),
                              "key_a": meta["keys"][a][:90], "key_b": meta["keys"][b][:90],
                              "gran_a": meta["granularity"][a], "gran_b": meta["granularity"][b],
                              "doc_a": int(doc[a]), "doc_b": int(doc[b])})
    pairs.sort(key=lambda r: -r["corr"])
    pairs = pairs[:MAX_CORR_PAIRS]
    # exactly identical count columns (same values on all rows, not only D_fit)
    full = X.tocsc()
    sig: dict[tuple, list[int]] = {}
    for j in range(X.shape[1]):
        lo, hi = full.indptr[j], full.indptr[j + 1]
        payload = np.concatenate([full.indices[lo:hi].astype(np.int64),
                                  np.round(full.data[lo:hi] * 1e6).astype(np.int64)])
        sig.setdefault((int(hi - lo), K.sha256_array(payload)), []).append(j)
    dups = [v for v in sig.values() if len(v) > 1]
    involved = set()
    for p in pairs:
        involved.add(p["a"])
        involved.add(p["b"])
    for v in dups:
        involved.update(v)
    return {"n_columns": int(X.shape[1]), "n_columns_doc_ge_50": int(keep.size),
            "n_columns_live_presence": int(cols.size),
            "high_corr_threshold": HIGH_CORR,
            "n_high_corr_pairs": int(n_high),
            "n_high_corr_pairs_stored": len(pairs),
            "high_corr_pairs_top": pairs[:60],
            "n_exact_duplicate_groups": len(dups),
            "n_columns_in_exact_duplicate_groups": int(sum(len(v) for v in dups)),
            "exact_duplicate_groups": dups[:40],
            "duplicate_column_fraction": float(sum(len(v) for v in dups) / X.shape[1]),
            "n_active_columns_touched_by_redundancy": int(len(involved)),
            "active_column_fraction_touched": float(len(involved) / X.shape[1]),
            "note": ("high correlations are computed on D_fit presence indicators of columns "
                     "with D_fit document frequency >= 50; exact duplicates use the full count "
                     "column over all 41127 rows")}


def parent_residuals(X: sp.csr_matrix, meta: dict[str, Any],
                     inst: dict[str, Any] | None) -> dict[str, Any]:
    parent = meta["parent"]
    roots = np.flatnonzero(parent < 0)
    kids_of = {p: np.flatnonzero(parent == p) for p in roots}
    n, m = X.shape
    resid = {}
    for p in roots.tolist():
        kids = kids_of[p]
        if kids.size == 0:
            continue
        xp = np.asarray(X[:, p].todense()).ravel()
        xs = np.asarray(X[:, kids].sum(axis=1)).ravel()
        r = xp - xs
        resid[p] = r
    if not resid:
        return {"n_parent_families": 0}
    rmat = np.column_stack([resid[p] for p in sorted(resid)])
    absr = np.abs(rmat)
    nonzero = absr > 1e-9
    stats = []
    for i, p in enumerate(sorted(resid)):
        xp = np.asarray(X[:, p].todense()).ravel()
        active = xp > 0
        stats.append({
            "parent_column": int(p), "canonical_key": meta["keys"][p][:110],
            "n_full_children": int(kids_of[p].size),
            "n_molecules_parent_active": int(active.sum()),
            "mean_x_parent": float(xp[active].mean()) if active.any() else 0.0,
            "median_r_abs_active": float(np.median(absr[active, i])) if active.any() else 0.0,
            "frac_r_near_zero_active": float((absr[active, i] < 0.01).mean()) if active.any() else 1.0,
            "mean_uncovered_parent_mass": float(np.mean(np.maximum(xp - np.asarray(
                X[:, kids_of[p]].sum(axis=1)).ravel(), 0.0)[active])) if active.any() else 0.0,
        })
    stats.sort(key=lambda s: -s["n_molecules_parent_active"])
    return {"n_parent_families": len(resid),
            "r_abs_median_overall": float(np.median(absr)),
            "frac_r_near_zero_overall": float((absr < 0.01).mean()),
            "frac_families_with_any_uncovered_mass": float(
                sum(1 for s in stats if s["mean_uncovered_parent_mass"] > 1e-6) / len(stats)),
            "top_families": stats[:20]}


def cancellation(contrib: sp.csr_matrix, meta: dict[str, Any], fit: np.ndarray) -> dict[str, Any]:
    parent = meta["parent"]
    roots = np.flatnonzero(parent < 0)
    kids_of = {p: np.flatnonzero(parent == p) for p in roots}
    sub = contrib[fit]
    pos = np.asarray((sub > 0).sum(axis=1)).ravel()
    neg = np.asarray((sub < 0).sum(axis=1)).ravel()
    net = sub.sum(axis=1).A.ravel()
    gross = np.asarray(abs(sub).sum(axis=1)).ravel()
    fam = []
    for p in roots.tolist():
        kids = kids_of[p]
        if kids.size == 0:
            continue
        c = np.asarray(sub[:, p].todense()).ravel()
        k = np.asarray(sub[:, kids].sum(axis=1)).ravel()
        opp = ((c > 0) & (k < 0)) | ((c < 0) & (k > 0))
        fam.append({"parent_column": int(p), "canonical_key": meta["keys"][p][:110],
                    "n_children": int(kids.size),
                    "frac_molecules_opposite_sign": float(opp.mean()),
                    "mean_abs_coarse": float(np.abs(c).mean()),
                    "mean_abs_child_sum": float(np.abs(k).mean()),
                    "mean_abs_net": float(np.abs(c + k).mean()),
                    "cancel_ratio": float(np.abs(c + k).mean()
                                          / max(np.abs(c).mean() + np.abs(k).mean(), 1e-12))})
    fam.sort(key=lambda r: (-(r["mean_abs_coarse"] + r["mean_abs_child_sum"]) * (1 - r["cancel_ratio"])))
    return {"molecules_with_positive_and_negative_cells_frac": float(((pos > 0) & (neg > 0)).mean()),
            "mean_positive_cells_per_molecule": float(pos.mean()),
            "mean_negative_cells_per_molecule": float(neg.mean()),
            "mean_abs_net_over_gross": float(np.abs(net).mean() / max(gross.mean(), 1e-12)),
            "top_cancelling_families": fam[:20]}


def size_correlation(contrib: sp.csr_matrix, X_size: np.ndarray | None, dataset: str,
                     fit: np.ndarray) -> dict[str, Any]:
    struct_sum = np.asarray(contrib[fit].sum(axis=1)).ravel()
    out = {"struct_contrib_mean": float(struct_sum.mean()),
           "struct_contrib_abs_mean": float(np.abs(struct_sum).mean())}
    if dataset == "hiv":
        hiv = K.HIV()
        n_atoms = hiv.n_atoms.astype(float)
    else:
        n_atoms = K.Lipo().n_atoms.astype(float)
    out["corr_struct_sum_vs_n_atoms"] = float(np.corrcoef(struct_sum, n_atoms[fit])[0, 1])
    out["corr_abs_struct_sum_vs_n_atoms"] = float(np.corrcoef(np.abs(struct_sum), n_atoms[fit])[0, 1])
    return out


# ---------------------------------------------------------------------------
# 2. read-only parameter counterfactual
# ---------------------------------------------------------------------------


def counterfactual(dataset: str, model_path: Path, n_families: int = 3) -> dict[str, Any]:
    X, meta = A.structure_design(dataset)
    params = A.load_model_params(model_path, dataset)
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    check = np.asarray(internal[f"{dataset}_check"])
    y = (K.HIV().y if dataset == "hiv" else K.Lipo().y)
    parent = meta["parent"]
    roots = np.flatnonzero(parent < 0)
    kids_of = {p: np.flatnonzero(parent == p) for p in roots}
    with_kids = [p for p in roots.tolist() if kids_of[p].size > 0]
    cover = np.array([np.asarray(X[:, p].todense()).ravel() for p in with_kids])
    active_frac = (cover > 0).mean(axis=1)
    order = np.argsort(-active_frac)
    chosen = [with_kids[i] for i in order[:n_families]]

    def predict_with(a_shift: dict[int, float]) -> np.ndarray:
        pr = {k: v.copy() for k, v in params.items() if k in ("a", "v", "t")}
        for j, d in a_shift.items():
            pr["a"][j] += d
        # contributions from structure block + the model's own size term contribution
        c, s = A.row_feature_sums(X, pr)
        return c.sum(axis=1).A.ravel() + s

    base_struct = A.row_feature_sums(X, params)[0]
    out = []
    for p in chosen:
        q50 = float(np.quantile(np.asarray(X[fit][:, p].todense()).ravel()[
            np.asarray(X[fit][:, p].todense()).ravel() > 0], 0.5))
        if q50 <= 0:
            continue
        delta = 0.5 / q50
        kids = kids_of[p]
        xp = np.asarray(X[:, p].todense()).ravel()
        xs = np.asarray(X[:, kids].sum(axis=1)).ravel()
        r = xp - xs
        for sign in (1.0, -1.0):
            shift = {int(p): -sign * delta}
            for s in kids.tolist():
                shift[int(s)] = sign * delta
            pred = predict_with(shift)
            base = predict_with({})
            dz = pred - base
            pred_struct = A.row_feature_sums(X, {**params,
                                                 "a": params["a"] + np.array(
                                                     [shift.get(j, 0.0) for j in range(X.shape[1])])})[0]
            fam_before = np.asarray(base_struct[:, p].todense()).ravel() + \
                np.asarray(base_struct[:, kids].sum(axis=1)).ravel()
            fam_after = np.asarray(pred_struct[:, p].todense()).ravel() + \
                np.asarray(pred_struct[:, kids].sum(axis=1)).ravel()
            single_coarse = np.abs(np.asarray(pred_struct[:, p].todense()).ravel()
                                   - np.asarray(base_struct[:, p].todense()).ravel())
            zero_r = np.abs(r) < 1e-6
            out.append({
                "parent_column": int(p), "canonical_key": meta["keys"][p][:110],
                "n_children": int(kids.size), "delta": float(sign * delta),
                "parent_median_input": q50, "direction": ("increase_full_decrease_parent"
                                                          if sign > 0 else
                                                          "increase_parent_decrease_full"),
                "closure_max_abs_error": float(np.max(np.abs(dz - (-sign * delta * r)))),
                "dz_abs_median": float(np.median(np.abs(dz))),
                "dz_abs_p95": float(np.quantile(np.abs(dz), 0.95)),
                "family_contrib_change_abs_median": float(np.median(np.abs(fam_after - fam_before))),
                "single_coarse_contrib_change_abs_median": float(np.median(single_coarse)),
                "n_samples_r_near_zero": int(zero_r.sum()),
                "frac_samples_r_near_zero": float(zero_r.mean()),
                "n_samples_nonzero_parent": int((xp > 0).sum()),
                "mean_uncovered_child_mass": float(np.mean(
                    np.maximum(xp - xs, 0.0)[xp > 0])) if (xp > 0).any() else 0.0,
            })
    return {"families": out,
            "note": ("read-only parameter shift; the frozen checkpoint is unchanged. "
                     "dz = -delta * r_p holds algebraically and the reported error is the "
                     "numerical check of the implementation")}


# ---------------------------------------------------------------------------
# 3. similar structures versus matched random pairs
# ---------------------------------------------------------------------------


def function_features(params: dict[str, np.ndarray], X: sp.csr_matrix, fit: np.ndarray,
                      cols: np.ndarray) -> dict[str, np.ndarray]:
    grid = np.zeros((X.shape[1], len(A.GRID_Q)))
    sub = X[fit].tocsc()
    for j in cols.tolist():
        lo, hi = sub.indptr[j], sub.indptr[j + 1]
        vals = sub.data[lo:hi]
        if vals.size:
            grid[j] = np.quantile(vals, A.GRID_Q)
    fg = A.f_eval(params, np.concatenate([np.zeros((X.shape[1], 1)), grid], axis=1))
    amp = fg.max(axis=1) - fg.min(axis=1)
    # normalised shape over the grid (zero included) and its dominant direction
    centred = fg - fg[:, :1]
    norm = np.maximum(np.abs(centred).max(axis=1), 1e-9)
    shape = centred / norm[:, None]
    direction = np.sign(centred[:, -1])
    return {"grid": grid, "fgrid": fg, "amp": amp, "shape": shape, "direction": direction}


def _shape_distance(fa: dict, i: int, j: int) -> float:
    return float(np.linalg.norm(fa["shape"][i] - fa["shape"][j]) / np.sqrt(fa["shape"].shape[1]))


def sharing(dataset: str, model_path: Path, folds: list[Path], max_pairs: int = 4000) -> dict:
    X, meta = A.structure_design(dataset)
    params = A.load_model_params(model_path, dataset)
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    fa = function_features(params, X, fit, np.arange(X.shape[1]))
    doc = meta["doc"]
    parent = meta["parent"]
    eligible = np.flatnonzero((doc >= A.MIN_MOL_SUPPORT[dataset])
                              & (meta["scaffold"] >= A.MIN_SCAFFOLD_SUPPORT[dataset])
                              & (fa["amp"] > 1e-6))
    rng = np.random.default_rng(K.SEED)
    fam_groups: dict[str, list[int]] = {}
    for j in eligible.tolist():
        fam_groups.setdefault(meta["family"][j], []).append(j)

    def support_bin(j: int) -> int:
        return int(np.digitize(doc[j], np.quantile(doc[eligible], [0.2, 0.4, 0.6, 0.8])))

    def rand_pair() -> tuple[int, int]:
        keys = [(a, b) for a in fam_groups for b in fam_groups if a == b]
        for _ in range(100):
            k = keys[rng.integers(len(keys))]
            g = fam_groups[k[0]]
            if len(g) < 2:
                continue
            i, j = rng.choice(g, size=2, replace=False)
            i, j = int(eligible[np.searchsorted(eligible, i)]), int(eligible[np.searchsorted(eligible, j)])
            if support_bin(i) == support_bin(j) and meta["granularity"][i] == meta["granularity"][j]:
                return i, j
        i, j = rng.choice(eligible, size=2, replace=False)
        return int(i), int(j)

    def collect(name: str, pairs: list[tuple[int, int]]) -> dict[str, Any]:
        if not pairs:
            return {"name": name, "n_pairs": 0}
        d_shape = np.array([_shape_distance(fa, i, j) for i, j in pairs])
        same_dir = np.array([fa["direction"][i] == fa["direction"][j] for i, j in pairs])
        amp_ratio = np.array([min(fa["amp"][i], fa["amp"][j])
                              / max(fa["amp"][i], fa["amp"][j]) for i, j in pairs])
        return {"name": name, "n_pairs": len(pairs),
                "shape_distance_mean": float(d_shape.mean()),
                "shape_distance_median": float(np.median(d_shape)),
                "same_direction_frac": float(same_dir.mean()),
                "amplitude_ratio_mean": float(amp_ratio.mean()),
                "amp_abs_diff_mean": float(np.mean([abs(fa["amp"][i] - fa["amp"][j])
                                                    for i, j in pairs]))}

    groups: dict[str, list[tuple[int, int]]] = {"siblings_same_parent": [],
                                                "same_atom_multiset_diff_topology": [],
                                                "same_topology_diff_attributes": [],
                                                "matched_random": []}
    # (a) FULL siblings under the same COARSE parent
    by_parent: dict[int, list[int]] = {}
    for j in eligible.tolist():
        if parent[j] >= 0:
            by_parent.setdefault(int(parent[j]), []).append(j)
    for p, lst in by_parent.items():
        for i, j in itertools.combinations(lst[:12], 2):
            groups["siblings_same_parent"].append((int(i), int(j)))
    # (b) same atom multiset, different topology (COARSE node signature, different key)
    by_sig: dict[str, list[int]] = {}
    for j in eligible.tolist():
        if meta["granularity"][j] == "COARSE":
            by_sig.setdefault(meta["node_signature"][j], []).append(j)
    for sig, lst in by_sig.items():
        if 1 < len(lst) <= 12:
            for i, j in itertools.combinations(lst, 2):
                if meta["keys"][i] != meta["keys"][j]:
                    groups["same_atom_multiset_diff_topology"].append((int(i), int(j)))
    # (c) same topology, different attributes: equal node/edge signatures shape but
    #     different canonical key at FULL granularity (bond pattern identical string)
    by_topo: dict[str, list[int]] = {}
    for j in eligible.tolist():
        if meta["granularity"][j] == "FULL" and meta["bond_signature"][j]:
            topo = meta["bond_signature"][j].split(" | ")[0]
            by_topo.setdefault(topo, []).append(j)
    for topo, lst in by_topo.items():
        if 1 < len(lst) <= 12:
            for i, j in itertools.combinations(lst, 2):
                if meta["keys"][i] != meta["keys"][j]:
                    groups["same_topology_diff_attributes"].append((int(i), int(j)))
    for name in groups:
        if len(groups[name]) > max_pairs:
            idx = np.sort(rng.choice(len(groups[name]), size=max_pairs, replace=False))
            groups[name] = [groups[name][i] for i in idx]
    n_rand = max(1000, len(groups["siblings_same_parent"]) or 1000)
    groups["matched_random"] = [rand_pair() for _ in range(n_rand)]

    # fold-to-fold noise: the same structure's own function in different fold models
    fold_noise = []
    if len(folds) >= 2:
        fparams = [A.load_model_params(p, dataset) for p in folds]
        fg = [function_features(pp, X, fit, eligible) for pp in fparams]
        idx = rng.choice(eligible.size, size=min(600, eligible.size), replace=False)
        for a in range(len(fg)):
            for b in range(a + 1, len(fg)):
                d = [float(np.linalg.norm(fg[a]["shape"][int(eligible[k])]
                                          - fg[b]["shape"][int(eligible[k])])
                           / np.sqrt(fg[a]["shape"].shape[1])) for k in idx]
                sd = [fg[a]["direction"][int(eligible[k])] == fg[b]["direction"][int(eligible[k])]
                      for k in idx]
                fold_noise.append({"pair": f"fold{a}-fold{b}",
                                   "shape_distance_mean": float(np.mean(d)),
                                   "same_direction_frac": float(np.mean(sd))})
    res = {name: collect(name, prs) for name, prs in groups.items()}
    return {"structure_groups": res, "fold_self_noise": fold_noise,
            "eligible_structures": int(eligible.size),
            "support_thresholds": {"min_mol": A.MIN_MOL_SUPPORT[dataset],
                                   "min_scaffold": A.MIN_SCAFFOLD_SUPPORT[dataset]},
            "note": ("fold noise is the same structure's function across D_fit fold models, "
                     "so any similar-pair distance must be read against it")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--folds", nargs="*", default=[])
    args = ap.parse_args()
    X, meta = A.structure_design(args.dataset)
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{args.dataset}_fit"])
    params = A.load_model_params(Path(args.model), args.dataset)
    contrib, _ = A.row_feature_sums(X, params)
    payload = {
        "round_id": K.ROUND_ID, "dataset": args.dataset,
        "model": {"path": K.rel(args.model), "sha256": K.sha256_file(args.model)},
        "redundancy": redundancy(X, meta, fit),
        "parent_residuals": parent_residuals(X, meta, None),
        "cancellation": cancellation(contrib, meta, fit),
        "size_interaction": size_correlation(contrib, None, args.dataset, fit),
        "counterfactual": counterfactual(args.dataset, Path(args.model)),
        "sharing": sharing(args.dataset, Path(args.model), [Path(p) for p in args.folds]),
    }
    K.write_json(K.ANALYSIS / f"identifiability_{args.dataset}.json", payload)
    print(f"[1B] {args.dataset} high_corr={payload['redundancy']['n_high_corr_pairs']} "
          f"dup_groups={payload['redundancy']['n_exact_duplicate_groups']} "
          f"cf_families={len(payload['counterfactual']['families'])}", flush=True)


if __name__ == "__main__":
    main()
