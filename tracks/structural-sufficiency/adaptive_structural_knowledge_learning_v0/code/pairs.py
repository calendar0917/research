"""Phase C pair construction (protocol 10.2-10.4): REAL structural pairs + matched NULL.

All pairs come from D_fit molecules only; no evaluation label is used to build a
pair.  The NULL list is a fixed-degree partner rewiring: it preserves the number
of pairs, every endpoint's multiplicity, the scaffold constraint, the size
constraint and (Lipo) the absolute-label-difference bin exactly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D

DY_BINS = ((-1.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, np.inf))


def _dy_bin(d):
    for i, (lo, hi) in enumerate(DY_BINS):
        if lo < d <= hi:
            return i
    return len(DY_BINS) - 1


def _norm_rows(X: sp.csr_matrix) -> sp.csr_matrix:
    nrm = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    nrm[nrm <= 0] = 1.0
    return sp.csr_matrix(X.multiply(1.0 / nrm[:, None]))


def _size_ok(ni, nj) -> bool:
    return abs(int(ni) - int(nj)) <= max(2, 0.15 * max(int(ni), int(nj)))


def build_real(b: D.Bundle) -> dict:
    fit = b.fit
    local = {int(r): i for i, r in enumerate(fit.tolist())}
    X = _norm_rows(b.core[fit].tocsr())
    S = np.asarray((X @ X.T).todense(), np.float64)
    np.fill_diagonal(S, -np.inf)
    scaff = b.scaffold[fit]
    n_atoms = b.n_atoms[fit]
    y = b.y[fit]
    n = fit.size
    pairs_i, pairs_j = [], []
    if b.name == "lipo":
        for i in range(n):
            cand = [j for j in range(n) if scaff[j] != scaff[i]
                    and _size_ok(n_atoms[i], n_atoms[j])]
            if not cand:
                continue
            sims = S[i, cand]
            order = np.argsort(-sims)[:2]
            for o in order:
                j = cand[int(o)]
                if sims[o] > 0:
                    pairs_i.append(i)
                    pairs_j.append(j)
        # dedupe undirected
        seen, I, J = set(), [], []
        for i, j in zip(pairs_i, pairs_j):
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            I.append(key[0])
            J.append(key[1])
        I, J = np.asarray(I, np.int64), np.asarray(J, np.int64)
        dy = np.abs(y[I] - y[J])
        bins = np.asarray([_dy_bin(float(d)) for d in dy], np.int64)
        kind = "lipo"
    else:
        anchors = np.flatnonzero(y > 0)
        negs = np.flatnonzero(y <= 0)
        for a in anchors.tolist():
            cand = [j for j in negs.tolist() if scaff[j] != scaff[a]
                    and _size_ok(n_atoms[a], n_atoms[j])]
            if not cand:
                continue
            sims = S[a, cand]
            order = np.argsort(-sims)[:4]
            for o in order:
                j = cand[int(o)]
                if sims[o] > 0:
                    pairs_i.append(a)
                    pairs_j.append(j)
        I, J = np.asarray(pairs_i, np.int64), np.asarray(pairs_j, np.int64)
        dy = np.ones(I.size)
        bins = np.zeros(I.size, np.int64)
        kind = "hiv"
    return {"i": I, "j": J, "dy": dy, "bin": bins, "kind": kind,
            "scaffold": scaff, "n_atoms": n_atoms, "cos": S[I, J].copy(),
            "y": y}


def _is_ok(real, a, b_, scaff, n_atoms) -> bool:
    return (scaff[a] != scaff[b_]) and _size_ok(n_atoms[a], n_atoms[b_]) and a != b_


def build_null(real: dict, b: D.Bundle, seed: int = K.SEED, max_passes: int = 400) -> dict:
    rng = np.random.default_rng(seed)
    I, J = real["i"].copy(), real["j"].copy()
    dy_abs = real["dy"].copy()
    bins = real["bin"].copy()
    scaff, n_atoms, y = real["scaffold"], real["n_atoms"], real["y"]
    n_pairs = I.size
    same_bin = np.zeros((n_pairs, n_pairs), bool)
    for k in np.unique(bins):
        sel = np.flatnonzero(bins == k)
        same_bin[np.ix_(sel, sel)] = True
    np.fill_diagonal(same_bin, False)
    changed = np.zeros(n_pairs, bool)
    for _ in range(max_passes):
        done = changed.mean() >= 0.75
        if done and _ >= 20:
            break
        for _ in range(max(1, n_pairs // 4)):
            p = int(rng.integers(0, n_pairs))
            q = int(rng.integers(0, n_pairs))
            if not same_bin[p, q]:
                continue
            if real["kind"] == "hiv":
                # keep the anchor on each pair, swap the negative partners
                a1, b1 = I[p], J[p]
                a2, b2 = I[q], J[q]
                new1 = (a1, b2)
                new2 = (a2, b1)
            else:
                i1, j1 = I[p], J[p]
                i2, j2 = I[q], J[q]
                new1 = (i1, j2)
                new2 = (i2, j1)
            if new1[0] == new1[1] or new2[0] == new2[1]:
                continue
            if not (_is_ok(real, *new1, scaff, n_atoms) and _is_ok(real, *new2, scaff, n_atoms)):
                continue
            # Lipo: the rewired pair must stay in the same |dy| bin
            if real["kind"] == "lipo":
                b1 = _dy_bin(abs(float(y[new1[0]] - y[new1[1]])))
                b2 = _dy_bin(abs(float(y[new2[0]] - y[new2[1]])))
                if b1 != bins[p] or b2 != bins[q]:
                    continue
            if (new1[0], new1[1]) != (I[p], J[p]) or (new2[0], new2[1]) != (I[q], J[q]):
                changed[p] = changed[q] = True
            I[p], J[p] = new1
            I[q], J[q] = new2
    dy_new = np.abs(y[I] - y[J]) if real["kind"] == "lipo" else np.ones(I.size)
    return {"i": I, "j": J, "dy": dy_new,
            "bin": np.asarray([_dy_bin(float(d)) for d in np.abs(y[I] - y[J])]
                              if real["kind"] == "lipo" else np.zeros(I.size), np.int64),
            "changed": changed, "cos": real["cos"]}


def build(dataset: str) -> dict:
    b = D.Bundle(dataset)
    real = build_real(b)
    null = build_null(real, b)
    fit = b.fit
    local = {int(r): i for i, r in enumerate(fit.tolist())}
    out = {}
    for tag, d in (("real", real), ("null", null)):
        out[f"{tag}_i"] = fit[d["i"]]
        out[f"{tag}_j"] = fit[d["j"]]
        out[f"{tag}_dy"] = d["dy"]
        out[f"{tag}_bin"] = d["bin"]
    # null uses the same endpoint multiset by construction; verify it anyway
    deg_real = np.bincount(np.concatenate([real["i"], real["j"]]), minlength=fit.size)
    deg_null = np.bincount(np.concatenate([null["i"], null["j"]]), minlength=fit.size)
    X = _norm_rows(b.core[fit].tocsr())
    def cos_of(d):
        return np.asarray([float((X[i].multiply(X[j])).sum()) if X[i].nnz and X[j].nnz else 0.0
                           for i, j in zip(d["i"].tolist(), d["j"].tolist())])
    cos_real, cos_null = cos_of(real), cos_of(null)
    changed = null["changed"].mean()
    bins_real = np.bincount(real["bin"], minlength=5) / max(1, real["i"].size)
    bins_null = np.bincount(null["bin"], minlength=5) / max(1, null["i"].size)
    sizes_ok = all(_size_ok(b.n_atoms[fit[i]], b.n_atoms[fit[j]])
                   for i, j in zip(null["i"].tolist(), null["j"].tolist()))
    audit = {
        "dataset": dataset, "n_pairs": int(real["i"].size),
        "n_pairs_null": int(null["i"].size),
        "changed_fraction": float(changed),
        "endpoint_degree_identical": bool(np.array_equal(deg_real, deg_null)),
        "median_cos_real": float(np.median(cos_real)),
        "median_cos_null": float(np.median(cos_null)),
        "median_cos_gap": float(np.median(cos_real) - np.median(cos_null)),
        "size_constraint_satisfied_null": bool(sizes_ok),
        "dy_bin_fraction_real": bins_real.tolist(),
        "dy_bin_fraction_null": bins_null.tolist(),
        "scaffold_distinct_real": bool(all(real["scaffold"][i] != real["scaffold"][j]
                                          for i, j in zip(real["i"], real["j"]))),
        "scaffold_distinct_null": bool(all(real["scaffold"][i] != real["scaffold"][j]
                                          for i, j in zip(null["i"], null["j"]))),
    }
    audit["passes"] = bool(audit["changed_fraction"] >= 0.60
                           and audit["endpoint_degree_identical"]
                           and audit["median_cos_gap"] >= 0.10
                           and audit["size_constraint_satisfied_null"]
                           and audit["scaffold_distinct_null"])
    if dataset == "lipo":
        audit["dy_bin_match"] = float(np.abs(bins_real - bins_null).max())
    if real["i"].size == 0:
        audit["passes"] = False
        audit["reason"] = "no eligible pairs"
    p = K.DATA / f"pairs_{dataset}.npz"
    np.savez_compressed(p, **out, audit=np.asarray(str(audit)))
    K.write_json(K.ANALYSIS / f"pair_supervision_audit_{dataset}.json", audit)
    print(f"[pairs:{dataset}] " + str({k: audit[k] for k in
                                       ("n_pairs", "changed_fraction", "median_cos_gap",
                                        "endpoint_degree_identical", "passes")}))
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    build(args.dataset)


if __name__ == "__main__":
    main()
