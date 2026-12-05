"""Support-matched random structural controls (Fit-label-free).

The three control sets are drawn only from the frozen candidate pool with the
same size distribution as the discovered set.  Matching uses support statistics
only: molecule DF, scaffold DF, rooted-role count, occurrence mass and root /
molecule coverage.  No task contribution, Dev quantity or label enters.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

import tg_common as C


class InsufficientMatch(RuntimeError):
    pass


def _pool(split: str) -> dict[str, Any]:
    arr = C.candidate_arrays(split)
    ids = np.asarray(arr["type_id"], np.int64)
    feats = np.column_stack([
        np.log1p(arr["df"]), np.log1p(arr["sdf"]),
        np.log1p(arr["occurrences"]), np.log1p(arr["role_entries"]),
        np.log1p(arr["role_count"]), arr["root_cov"], arr["mol_cov"],
    ]).astype(np.float64)
    mu = feats.mean(axis=0)
    sd = feats.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return {"ids": ids, "k": np.asarray(arr["k"], np.int64),
            "feats": (feats - mu) / sd, "raw": feats, "mu": mu, "sd": sd,
            "pos": {int(t): i for i, t in enumerate(ids.tolist())}}


def _role_union_atoms(split: str, roles: Sequence[int]) -> np.ndarray:
    u = C.u_log(split)
    cols = np.asarray(sorted(set(int(r) for r in roles)), np.int64)
    if cols.size == 0:
        return np.zeros(0, np.int64)
    sub = u[:, cols]
    rows = np.unique(sub.nonzero()[0])
    return rows.astype(np.int64)


def aggregates(split: str, type_ids: Sequence[int]) -> dict[str, float]:
    arr = C.candidate_arrays(split)
    pos = {int(t): i for i, t in enumerate(np.asarray(arr["type_id"], np.int64).tolist())}
    take = [pos[int(t)] for t in type_ids]
    roles: list[int] = []
    for t in type_ids:
        roles.extend(int(r) for r in C.type_roles(split)[int(t)])
    u = C.u_log(split)
    fit_atoms = int(C.graph_atom_ptr(split)[C.fit_index(split).size])
    cols = np.asarray(sorted(set(roles)), np.int64)
    atom_rows = (np.unique(u[:, cols].nonzero()[0]) if cols.size
                 else np.zeros(0, np.int64))
    atom_rows = atom_rows[atom_rows < fit_atoms]
    tg = C.load_tg(split)
    graphs = np.unique(np.concatenate([
        tg.indices[tg.indptr[int(t)]:tg.indptr[int(t) + 1]] for t in type_ids]))
    n_fit = int(C.fit_index(split).size)
    return {
        "n_types": int(len(type_ids)),
        "total_roles": float(np.sum(arr["role_count"][take])),
        "total_occurrences": float(np.sum(arr["occurrences"][take])),
        "total_role_entries": float(np.sum(arr["role_entries"][take])),
        "root_union_atoms": float(atom_rows.size),
        "root_union_coverage": float(atom_rows.size) / float(fit_atoms),
        "molecule_union": float(graphs.size),
        "molecule_union_coverage": float(graphs.size) / float(n_fit),
        "mean_df": float(np.mean(arr["df"][take])),
        "mean_scaffold_df": float(np.mean(arr["sdf"][take])),
        "mean_roles": float(np.mean(arr["role_count"][take])),
        "mean_occurrences": float(np.mean(arr["occurrences"][take])),
    }


def _match_once(split: str, discovered: Sequence[int], seed: int,
                rng: np.random.Generator, exclude: set[int]) -> list[int]:
    pool = _pool(split)
    ids = pool["ids"]
    pos = pool["pos"]
    k = pool["k"]
    feats = pool["feats"]
    disc = [int(t) for t in discovered]
    disc_pos = [pos[t] for t in disc]
    disc_k = [int(k[pos[t]]) for t in disc]
    order = rng.permutation(len(disc))
    used: set[int] = set(int(t) for t in exclude)
    picked: list[int] = []
    for oi in order:
        t = disc[int(oi)]
        kk = int(k[pos[t]])
        candidates = np.flatnonzero((k == kk) & np.array([
            int(v) not in used for v in ids.tolist()], bool))
        if candidates.size == 0:
            raise InsufficientMatch(f"no same-size candidate left for type {t}")
        d = np.sqrt(np.sum((feats[candidates] - feats[pos[t]]) ** 2, axis=1))
        d = d + 0.02 * rng.random(candidates.size)
        j = int(candidates[int(np.argmin(d))])
        used.add(int(ids[j]))
        picked.append(int(ids[j]))
    return picked


def find_matches(split: str, discovered: Sequence[int],
                 seeds: Sequence[int] = C.MATCH_SEEDS,
                 max_attempts: int = 200,
                 tol: float = C.MATCH_TOL) -> dict[str, Any]:
    reference = aggregates(split, discovered)
    out = []
    global_used: set[int] = set()
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        accepted = None
        best = None
        for attempt in range(int(max_attempts)):
            try:
                picked = _match_once(split, discovered, int(seed), rng,
                                     set(int(t) for t in discovered))
            except InsufficientMatch:
                break
            agg = aggregates(split, picked)
            diffs = {
                "total_roles": C.relative_diff(agg["total_roles"], reference["total_roles"]),
                "total_occurrences": C.relative_diff(agg["total_occurrences"], reference["total_occurrences"]),
                "root_union_coverage": C.relative_diff(agg["root_union_coverage"], reference["root_union_coverage"]),
                "molecule_union_coverage": C.relative_diff(agg["molecule_union_coverage"], reference["molecule_union_coverage"]),
                "total_role_entries": C.relative_diff(agg["total_role_entries"], reference["total_role_entries"]),
            }
            key = (max(diffs[k] for k in ("total_roles", "total_occurrences",
                                         "root_union_coverage", "molecule_union_coverage")),
                   attempt)
            if best is None or key < best[0]:
                best = (key, picked, agg, diffs, attempt)
            if key[0] <= tol:
                accepted = (picked, agg, diffs, attempt)
                break
        if accepted is None:
            if best is None:
                raise InsufficientMatch(f"seed {seed}: no match")
            raise InsufficientMatch(
                f"seed {seed}: best aggregate relative difference {best[0][0]:.3f} "
                f"> {tol:.2f} after {best[4] + 1} attempts")
        picked, agg, diffs, attempt = accepted
        global_used.update(picked)
        out.append({
            "seed": int(seed), "attempt": int(attempt),
            "type_ids": [int(t) for t in picked],
            "n_types": len(picked),
            "aggregates": agg,
            "relative_difference": diffs,
            "max_required_relative_difference": max(
                diffs[k] for k in ("total_roles", "total_occurrences",
                                   "root_union_coverage", "molecule_union_coverage")),
        })
    return {"reference": reference, "sets": out,
            "duplicate_draws_across_sets": int(
                sum(len(s["type_ids"]) for s in out) -
                len(set(t for s in out for t in s["type_ids"])))}


def match_payload(split: str, discovered: Sequence[int]) -> dict[str, Any]:
    result = find_matches(split, discovered)
    for s in result["sets"]:
        hs = C.sha256_array(np.asarray(s["type_ids"], np.int64))
        s["set_sha256"] = hs
        s["structures"] = [C.structure_json(split, int(t)) for t in s["type_ids"]]
    result["match_sha256"] = C.sha256_json({
        "reference": result["reference"],
        "sets": [{k: v for k, v in s.items() if k not in ("structures",)}
                 for s in result["sets"]],
    })
    return result
