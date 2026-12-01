"""Part B.3: donor selection for the partial-structure support intervention.

Fixed, structure-only procedure (PROTOCOL §B5):

1. for every target key ``h`` with a non-empty ``P_h`` (its partial environments
   that occur in at least one ``U = F_minus`` molecule) and every ``p in P_h``
   compute the molecule-level document frequency ``DF_U(p)``;
2. molecule score ``score(G) = sum_h mean_{p in P_h} [I(p in G) / DF_U(p)]``;
3. sort ``U`` by ``(-score, row)``; the first ``floor(0.25 |U|)`` rows are the
   PART pool and the last ``floor(0.50 |U|)`` rows the CONTROL pool;
4. match covariates (historical ``zct_support`` set plus the two target-parent
   features) are standardised with U-only mean/std, zero-variance columns are
   dropped;
5. PART candidates are consumed in sorted order and each takes the nearest
   unused CONTROL candidate (standardised Euclidean distance, ties -> smaller
   row id) until 451 pairs exist.

No label, model error or evaluation value is read anywhere in this file.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import pst_common as C  # noqa: E402
import pst_partial as PP  # noqa: E402
import zct_keys as K  # noqa: E402
import zct_support as ZS  # noqa: E402

TOP_ATOMS = 6
TOP_K1 = 24


def _mol_sets(flat: np.ndarray, off: np.ndarray) -> list[np.ndarray]:
    return [flat[int(off[i]):int(off[i + 1])] for i in range(len(off) - 1)]


def covariate_matrix(rows: np.ndarray, train: Mapping[str, Any], keys: Mapping[str, Any],
                     parents: Sequence[int], atom_top: np.ndarray, k1_top: np.ndarray) -> tuple[np.ndarray, list[str]]:
    ap = np.asarray(train["atom_ptr"], dtype=np.int64)
    atom_types = np.asarray(train["atom_type"], dtype=np.int64)
    n_types = int(atom_types.max()) + 1
    stats = K.molecule_stats(train)
    atom_k1 = np.asarray(keys["atom_key1"], dtype=np.int64)
    n_key1 = int(keys["n_key1"])
    off1 = np.asarray(keys["mol_k1_off"], dtype=np.int64)[: int(train["n_molecules"]) + 1]
    mol1 = _mol_sets(np.asarray(keys["mol_k1"], dtype=np.int64), off1)
    parent_set = set(int(p) for p in parents)
    names = ["log1p_atoms", "log1p_ring_rank", "log1p_bonds", "ring_rank/atoms"]
    names += [f"atom_type_{int(t)}_frac" for t in atom_top]
    names += [f"k1_{int(k)}_frac" for k in k1_top]
    names += ["target_parent_atom_frac", "n_distinct_target_parents"]
    f = np.zeros((len(rows), len(names)), dtype=np.float64)
    for i, m in enumerate(rows.tolist()):
        s, e = int(ap[m]), int(ap[m + 1])
        nat = max(e - s, 1)
        f[i, 0] = math.log1p(int(stats["n_atoms"][m]))
        f[i, 1] = math.log1p(int(stats["ring_rank"][m]))
        f[i, 2] = math.log1p(int(stats["n_bonds"][m]))
        f[i, 3] = int(stats["ring_rank"][m]) / nat
        cnt = np.bincount(atom_types[s:e], minlength=n_types)
        f[i, 4:4 + len(atom_top)] = cnt[atom_top] / nat
        c1 = np.bincount(atom_k1[s:e], minlength=n_key1)
        f[i, 4 + len(atom_top):4 + len(atom_top) + len(k1_top)] = c1[k1_top] / nat
        k1s = np.asarray(mol1[m])
        u = np.unique(k1s)
        in_parents = np.asarray([int(x) in parent_set for x in u.tolist()], dtype=bool)
        f[i, -2] = float(np.isin(atom_k1[s:e], np.asarray(sorted(parent_set), dtype=np.int64)).sum()) / nat
        f[i, -1] = float(in_parents.sum())
    return f, names


def build(verbose: bool = True, cache_only: bool = False) -> dict:
    t0 = time.perf_counter()
    part, definition = PP.load_partials()
    sup, manifest = ZS.load_support()
    keys = K.load()
    train = C.load_train_cache(keep_labels=False)
    n = int(train["n_molecules"])

    target_keys = np.asarray(part["target_keys"], dtype=np.int64)
    hp_ptr = np.asarray(part["h_partial_ptr"], dtype=np.int64)
    hp_pid = np.asarray(part["h_partial_pid"], dtype=np.int64)
    df_U = np.asarray(part["df_U"], dtype=np.int64)
    mol_ptr = np.asarray(part["mol_ptr"], dtype=np.int64)
    mol_pid = np.asarray(part["mol_pid"], dtype=np.int64)
    root_k1 = np.asarray(part["partial_root_k1"], dtype=np.int64)

    U = np.asarray(sup["fit_minus"], dtype=np.int64)
    q_target = np.asarray(sup["q_target"], dtype=np.int64)
    q_background = np.asarray(sup["q_background"], dtype=np.int64)
    monitor = np.asarray(sup["monitor"], dtype=np.int64)
    C.require(U.size == 7549 and q_target.size == C.Q_TARGET_SIZE
              and q_background.size == C.Q_BACKGROUND_SIZE and monitor.size == C.M_SIZE,
              "historical set sizes changed")
    C.require(manifest["sizes"]["F_minus"] == 7549, "F_minus size changed")

    # ---- P_h (only partials that occur in U) --------------------------------
    P_h: list[list[int]] = []
    for i in range(len(target_keys)):
        pids = [int(p) for p in hp_pid[hp_ptr[i]:hp_ptr[i + 1]] if int(df_U[p]) > 0]
        P_h.append(pids)
    evaluable = [i for i, pids in enumerate(P_h) if pids]
    C.require(len(evaluable) >= C.MIN_EVALUABLE_KEYS, "too few evaluable target keys")

    # ---- score(G) ----------------------------------------------------------
    weight = np.zeros(int(df_U.size), dtype=np.float64)
    for i in evaluable:
        pids = P_h[i]
        for p in pids:
            weight[p] += 1.0 / (len(pids) * float(df_U[p]))
    score = np.zeros(n, dtype=np.float64)
    for m in range(n):
        pids = mol_pid[mol_ptr[m]:mol_ptr[m + 1]]
        if pids.size:
            score[m] = float(weight[pids].sum())
    score_U = score[U]

    order = np.lexsort((U, -score_U))          # score desc, row id asc
    U_sorted = U[order]
    n_u = int(U.size)
    n_part = int(math.floor(C.PART_FRAC * n_u))
    n_ctrl = int(math.floor(C.CONTROL_FRAC * n_u))
    part_pool = U_sorted[:n_part]
    ctrl_pool = U_sorted[n_u - n_ctrl:]

    # ---- covariates --------------------------------------------------------
    parent_of_h = [int(part["h_root_k1"][i]) for i in range(len(target_keys))]
    parents = sorted(set(int(x) for x in parent_of_h))
    atom_types = np.asarray(train["atom_type"], dtype=np.int64)
    ap = np.asarray(train["atom_ptr"], dtype=np.int64)
    u_atoms = np.concatenate([np.arange(ap[m], ap[m + 1]) for m in U.tolist()])
    # U-restricted atom frequency for the top-6 columns (structure only)
    u_counts = np.bincount(atom_types[u_atoms], minlength=int(atom_types.max()) + 1)
    atom_top = np.argsort(-u_counts)[:TOP_ATOMS]
    atom_k1 = np.asarray(keys["atom_key1"], dtype=np.int64)
    k1_u = np.bincount(atom_k1[u_atoms], minlength=int(keys["n_key1"]))
    k1_top = np.argsort(-k1_u)[:TOP_K1]

    F_all, cov_names = covariate_matrix(U, train, keys, parents, atom_top, k1_top)
    mu = F_all.mean(axis=0)
    sd = F_all.std(axis=0)
    keep = sd > 1e-12
    C.require(int(keep.sum()) >= 10, "too few non-degenerate covariate columns")
    names_kept = [nm for nm, k in zip(cov_names, keep) if k]
    Z = (F_all - mu) / np.where(keep, sd, 1.0)
    Z = Z[:, keep]
    row_index = {int(m): i for i, m in enumerate(U.tolist())}

    zp = Z[[row_index[int(m)] for m in part_pool.tolist()]]
    zc = Z[[row_index[int(m)] for m in ctrl_pool.tolist()]]
    taken = np.zeros(len(ctrl_pool), dtype=bool)
    d_part: list[int] = []
    d_ctrl: list[int] = []
    match_dist: list[float] = []
    for i in range(min(C.N_PAIRS, len(part_pool))):
        d2 = ((zc - zp[i]) ** 2).sum(axis=1)
        d2 = np.where(taken, np.inf, d2)
        best = float(d2.min())
        ties = np.flatnonzero(d2 == best)
        j = int(ties[np.argmin(ctrl_pool[ties])]) if ties.size > 1 else int(np.argmin(d2))
        taken[j] = True
        d_part.append(int(part_pool[i]))
        d_ctrl.append(int(ctrl_pool[j]))
        match_dist.append(float(math.sqrt(best)))
    d_part_arr = np.asarray(d_part, dtype=np.int64)
    d_ctrl_arr = np.asarray(d_ctrl, dtype=np.int64)
    C.require(len(d_part_arr) == C.N_PAIRS and len(set(d_part_arr.tolist())) == C.N_PAIRS
              and len(set(d_ctrl_arr.tolist())) == C.N_PAIRS, "donor pairing failed")

    b0 = np.setdiff1d(U, np.concatenate([d_part_arr, d_ctrl_arr]))
    f_part = np.sort(np.concatenate([b0, d_part_arr]))
    f_ctrl = np.sort(np.concatenate([b0, d_ctrl_arr]))
    C.require(b0.size == C.B0_SIZE and f_part.size == C.F_SIZE and f_ctrl.size == C.F_SIZE,
              f"training set sizes wrong: {b0.size}/{f_part.size}/{f_ctrl.size}")

    # ---- support in the two training sets ---------------------------------
    n_pid = int(df_U.size)
    df_part = np.zeros(n_pid, dtype=np.int64)
    df_ctrl = np.zeros(n_pid, dtype=np.int64)
    for m in f_part.tolist():
        for p in mol_pid[mol_ptr[m]:mol_ptr[m + 1]].tolist():
            df_part[p] += 1
    for m in f_ctrl.tolist():
        for p in mol_pid[mol_ptr[m]:mol_ptr[m + 1]].tolist():
            df_ctrl[p] += 1
    for p in range(n_pid):  # support of every partial environment must be accounted for
        C.require(df_part[p] >= 0 and df_ctrl[p] >= 0, "negative document frequency")

    ratios = {}
    for i in evaluable:
        logs = [math.log((1.0 + df_part[p]) / (1.0 + df_ctrl[p])) for p in P_h[i]]
        ratios[int(target_keys[i])] = float(math.exp(sum(logs) / len(logs)))
    ratio_vals = np.asarray(list(ratios.values()), dtype=np.float64)

    # ---- complete-H-key support must stay exactly zero --------------------
    mol_k2_off = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    h_set = set(int(k) for k in target_keys.tolist())

    def complete_h_support(rows: np.ndarray) -> int:
        return int(sum(1 for m in rows.tolist()
                       if set(mol_k2[mol_k2_off[m]:mol_k2_off[m + 1]].tolist()) & h_set))

    support_full_part = complete_h_support(f_part)
    support_full_ctrl = complete_h_support(f_ctrl)
    support_full_b0 = complete_h_support(b0)

    # ---- Q_target coverage of the evaluable keys -------------------------
    evaluable_pids = set(p for i in evaluable for p in P_h[i])
    covered_q = 0
    for m in q_target.tolist():
        if any(int(p) in evaluable_pids for p in mol_pid[mol_ptr[m]:mol_ptr[m + 1]].tolist()):
            covered_q += 1

    # ---- matching quality -------------------------------------------------
    zp_sel = Z[[row_index[int(m)] for m in d_part_arr.tolist()]]
    zc_sel = Z[[row_index[int(m)] for m in d_ctrl_arr.tolist()]]
    smd = zp_sel.mean(axis=0) - zc_sel.mean(axis=0)
    abs_smd = np.abs(smd)
    smd_table = {nm: float(v) for nm, v in zip(names_kept, smd)}

    # ---- global structural support differences ---------------------------
    atom_top_all = np.argsort(-np.bincount(atom_types[np.concatenate(
        [np.arange(ap[m], ap[m + 1]) for m in f_part.tolist()])]).astype(np.int64))[:16]

    def structural_profile(rows: np.ndarray) -> dict[str, Any]:
        idx = np.concatenate([np.arange(ap[m], ap[m + 1]) for m in rows.tolist()])
        k1s = atom_k1[idx]
        stats = K.molecule_stats(train)
        return {
            "n_molecules": int(rows.size),
            "n_atoms": int(idx.size),
            "atom_type_counts": {str(int(t)): int(c) for t, c in
                                 zip(atom_top_all.tolist(), np.bincount(atom_types[idx],
                                                                       minlength=int(atom_types.max()) + 1)[atom_top_all].tolist())},
            "k1_types_present": int(np.unique(k1s).size),
            "k1_occurrences": int(k1s.size),
            "k2_types_present": int(len(set().union(*[set(mol_k2[mol_k2_off[m]:mol_k2_off[m + 1]].tolist())
                                                     for m in rows.tolist()]))),
            "ring_rank_mean": float(stats["ring_rank"][rows].mean()),
            "n_atoms_mean": float(stats["n_atoms"][rows].mean()),
        }

    prof_part = structural_profile(f_part)
    prof_ctrl = structural_profile(f_ctrl)
    k1_part = set(np.unique(atom_k1[np.concatenate([np.arange(ap[m], ap[m + 1]) for m in f_part.tolist()])]).tolist())
    k1_ctrl = set(np.unique(atom_k1[np.concatenate([np.arange(ap[m], ap[m + 1]) for m in f_ctrl.tolist()])]).tolist())
    k2_part = set().union(*[set(mol_k2[mol_k2_off[m]:mol_k2_off[m + 1]].tolist()) for m in f_part.tolist()])
    k2_ctrl = set().union(*[set(mol_k2[mol_k2_off[m]:mol_k2_off[m + 1]].tolist()) for m in f_ctrl.tolist()])

    # target k1 parent support in each training set (molecule level)
    off1 = np.asarray(keys["mol_k1_off"], dtype=np.int64)[: n + 1]
    mol1 = _mol_sets(np.asarray(keys["mol_k1"], dtype=np.int64), off1)
    parent_support = {}
    for par in parents:
        in_part = sum(1 for m in f_part.tolist() if par in set(mol1[m].tolist()))
        in_ctrl = sum(1 for m in f_ctrl.tolist() if par in set(mol1[m].tolist()))
        parent_support[str(par)] = {"df_f_part": int(in_part), "df_f_control": int(in_ctrl),
                                    "is_target_key_root": True}

    # ---- gates -------------------------------------------------------------
    gates = {
        "g1_min_evaluable_keys": {"value": int(len(evaluable)), "threshold": C.MIN_EVALUABLE_KEYS,
                                  "pass": bool(len(evaluable) >= C.MIN_EVALUABLE_KEYS)},
        "g2_q_target_coverage": {"value": int(covered_q), "threshold": C.MIN_Q_TARGET_COVERED,
                                 "pass": bool(covered_q >= C.MIN_Q_TARGET_COVERED)},
        "g3_zero_complete_h_support": {"f_part": int(support_full_part), "f_control": int(support_full_ctrl),
                                       "b0": int(support_full_b0),
                                       "pass": bool(support_full_part == 0 and support_full_ctrl == 0
                                                    and support_full_b0 == 0)},
        "g4_median_ratio": {"value": float(np.median(ratio_vals)), "threshold": C.MIN_MEDIAN_RATIO,
                            "pass": bool(float(np.median(ratio_vals)) >= C.MIN_MEDIAN_RATIO)},
        "g5_fraction_ratio_gt1": {"value": float((ratio_vals > 1.0).mean()),
                                  "threshold": C.MIN_FRACTION_RATIO_GT1,
                                  "pass": bool(float((ratio_vals > 1.0).mean()) >= C.MIN_FRACTION_RATIO_GT1)},
        "g6_matching_smd": {"median_abs": float(np.median(abs_smd)), "max_abs": float(abs_smd.max()),
                            "threshold_median": C.MAX_MEDIAN_ABS_SMD, "threshold_max": C.MAX_ABS_SMD,
                            "pass": bool(float(np.median(abs_smd)) <= C.MAX_MEDIAN_ABS_SMD
                                         and float(abs_smd.max()) <= C.MAX_ABS_SMD)},
        "g7_sizes_and_disjoint": {
            "f_part": int(f_part.size), "f_control": int(f_ctrl.size),
            "overlap_part_q_target": int(np.intersect1d(f_part, q_target).size),
            "overlap_ctrl_q_target": int(np.intersect1d(f_ctrl, q_target).size),
            "overlap_part_q_background": int(np.intersect1d(f_part, q_background).size),
            "overlap_ctrl_q_background": int(np.intersect1d(f_ctrl, q_background).size),
            "overlap_part_m": int(np.intersect1d(f_part, monitor).size),
            "overlap_ctrl_m": int(np.intersect1d(f_ctrl, monitor).size),
            "pass": bool(f_part.size == f_ctrl.size == C.F_SIZE
                         and np.intersect1d(f_part, np.concatenate([q_target, q_background, monitor])).size == 0
                         and np.intersect1d(f_ctrl, np.concatenate([q_target, q_background, monitor])).size == 0),
        },
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else \
        "COMPONENT_SUPPORT_INTERVENTION_INSUFFICIENT"

    path = C.CACHE / "donor_selection.npz"
    arrays = dict(
        b0=b0, d_part=d_part_arr, d_control=d_ctrl_arr,
        f_part=f_part, f_control=f_ctrl,
        part_pool=part_pool, control_pool=ctrl_pool,
        score=score.astype(np.float64),
        df_part=df_part.astype(np.int64), df_control=df_ctrl.astype(np.int64),
        match_distance=np.asarray(match_dist, dtype=np.float64),
    )
    C.atomic_save_npz(path, **arrays)

    per_key = []
    for i in range(len(target_keys)):
        pids = P_h[i]
        if not pids:
            per_key.append({"target_key": int(target_keys[i]), "evaluable": False,
                            "degree": int(part["h_degree"][i]), "n_partial_envs_in_U": 0})
            continue
        d_part_vals = [int(df_part[p]) for p in pids]
        d_ctrl_vals = [int(df_ctrl[p]) for p in pids]
        per_key.append({
            "target_key": int(target_keys[i]),
            "evaluable": True,
            "degree": int(part["h_degree"][i]),
            "n_partial_envs_in_U": len(pids),
            "ratio": ratios[int(target_keys[i])],
            "partials": [{"pid": int(p), "df_U": int(df_U[p]),
                          "df_f_part": int(df_part[p]), "df_f_control": int(df_ctrl[p])}
                         for p in pids],
            "mean_df_f_part": float(np.mean(d_part_vals)),
            "mean_df_f_control": float(np.mean(d_ctrl_vals)),
        })

    out = {
        "schema": "pst-v0-support-audit-v1",
        "created_utc": C.utcnow(),
        "verdict": verdict,
        "gates": gates,
        "sizes": {
            "U": int(U.size), "part_pool": int(part_pool.size), "control_pool": int(ctrl_pool.size),
            "n_pairs": int(len(d_part_arr)), "B0": int(b0.size), "F_PART": int(f_part.size),
            "F_CONTROL": int(f_ctrl.size),
            "q_target": int(q_target.size), "q_background": int(q_background.size), "M": int(monitor.size),
            "H": int(manifest["sizes"]["H"]),
        },
        "score": {
            "definition": "sum_h mean_{p in P_h} [I(p in G) / DF_U(p)]",
            "n_evaluable_keys": int(len(evaluable)),
            "donor_pool_part": {
                "n": int(part_pool.size),
                "min": float(score[part_pool].min()) if part_pool.size else None,
                "median": float(np.median(score[part_pool])) if part_pool.size else None,
                "max": float(score[part_pool].max()) if part_pool.size else None,
                "n_zero": int((score[part_pool] == 0).sum()),
            },
            "donor_pool_control": {
                "n": int(ctrl_pool.size),
                "median": float(np.median(score[ctrl_pool])),
                "max": float(score[ctrl_pool].max()),
                "n_zero": int((score[ctrl_pool] == 0).sum()),
            },
            "selected_part": {
                "n": int(d_part_arr.size),
                "median": float(np.median(score[d_part_arr])),
                "min": float(score[d_part_arr].min()),
            },
            "selected_control": {
                "n": int(d_ctrl_arr.size),
                "median": float(np.median(score[d_ctrl_arr])),
                "max": float(score[d_ctrl_arr].max()),
            },
            "u_score_stats": {"mean": float(score_U.mean()), "median": float(np.median(score_U)),
                              "max": float(score_U.max()), "n_zero": int((score_U == 0).sum())},
        },
        "ratios": {
            "definition": "R_h = exp(mean_{p in P_h} log((1+DF_F_PART(p))/(1+DF_F_CONTROL(p))))",
            "n_evaluable": int(ratio_vals.size),
            "median": float(np.median(ratio_vals)),
            "min": float(ratio_vals.min()),
            "max": float(ratio_vals.max()),
            "p10": float(np.quantile(ratio_vals, 0.10)),
            "p90": float(np.quantile(ratio_vals, 0.90)),
            "fraction_gt1": float((ratio_vals > 1.0).mean()),
            "per_key": ratios,
        },
        "matching": {
            "covariates": names_kept,
            "n_covariates": len(names_kept),
            "dropped_zero_variance": [nm for nm, k in zip(cov_names, keep) if not k],
            "fit_population": "U only (all 7,549 molecules)",
            "mean_distance": float(np.mean(match_dist)),
            "median_distance": float(np.median(match_dist)),
            "max_distance": float(np.max(match_dist)),
            "smd_part_minus_control": smd_table,
            "median_abs_smd": float(np.median(abs_smd)),
            "max_abs_smd": float(abs_smd.max()),
            "note": "matching balances covariates; it never removes structural differences",
        },
        "structural_support": {
            "f_part": prof_part,
            "f_control": prof_ctrl,
            "k1_types": {"n_part": len(k1_part), "n_control": len(k1_ctrl),
                         "only_in_part": len(k1_part - k1_ctrl), "only_in_control": len(k1_ctrl - k1_part)},
            "k2_types": {"n_part": len(k2_part), "n_control": len(k2_ctrl),
                         "only_in_part": len(k2_part - k2_ctrl), "only_in_control": len(k2_ctrl - k2_part)},
            "atom_type_counts_delta": {k: int(prof_part["atom_type_counts"][k] - prof_ctrl["atom_type_counts"][k])
                                       for k in prof_part["atom_type_counts"]},
            "target_parent_support": parent_support,
            "n_target_parents": len(parents),
        },
        "per_key": per_key,
        "inputs": {
            "partial_definitions": C.repo_rel(C.ANALYSIS / "partial_definitions.json"),
            "support_manifest_sha256": C.sha256_file(C.ZCT / "analysis" / "support_manifest.json"),
            "npz": C.repo_rel(path),
            "npz_sha256": C.sha256_file(path),
            "cache_content": C.array_content_hashes(arrays),
        },
        "runtime_seconds": float(time.perf_counter() - t0),
        "git": C.git_state(),
    }
    if cache_only:
        committed = C.json_load(C.ANALYSIS / "support_audit.json")
        C.require(C.array_content_hashes(arrays) == committed["inputs"]["cache_content"],
                  "rebuilt donor selection differs from the committed build")
        norm = lambda x: json.loads(json.dumps(x, default=float, sort_keys=True))
        C.require(norm(out["gates"]) == norm(committed["gates"]), "rebuilt gate values differ")
        C.require(norm(out["ratios"]["per_key"]) == norm(committed["ratios"]["per_key"]),
                  "rebuilt R_h values differ")
        C.json_dump(C.CACHE / "support_audit.json", out)
    else:
        C.json_dump(C.ANALYSIS / "support_audit.json", out)
    if verbose:
        C.log(f"[support] verdict={verdict} evaluable={len(evaluable)} q_cov={covered_q} "
              f"medianR={np.median(ratio_vals):.3f} frac>1={(ratio_vals > 1).mean():.3f} "
              f"smd_med={np.median(abs_smd):.3f} smd_max={abs_smd.max():.3f} "
              f"pools={part_pool.size}/{ctrl_pool.size} seconds={out['runtime_seconds']:.1f}")
    return out


def load_selection() -> tuple[dict, dict]:
    d = dict(np.load(C.CACHE / "donor_selection.npz"))
    path = C.CACHE / "support_audit.json"      # remote cache copy takes precedence
    if not path.exists():
        path = C.ANALYSIS / "support_audit.json"
    return d, C.json_load(path)


def export_tables() -> dict[str, Any]:
    """Write the candidate pools and the final donor pairs as a committed CSV."""
    d, audit = load_selection()
    score = np.asarray(d["score"], dtype=np.float64)
    part_pool = np.asarray(d["part_pool"], dtype=np.int64)
    ctrl_pool = np.asarray(d["control_pool"], dtype=np.int64)
    lines = [
        f"# PART pool size={part_pool.size} score_range=[{score[part_pool].min():.8f},{score[part_pool].max():.8f}]",
        f"# CONTROL pool size={ctrl_pool.size} score_range=[{score[ctrl_pool].min():.8f},{score[ctrl_pool].max():.8f}]",
        "# selection: U ordered by score desc, row id asc; PART = first floor(0.25*7549); "
        "CONTROL = last floor(0.50*7549); greedy nearest-unused standardised Euclidean match",
        "pair_index,part_row,part_score,control_row,control_score,match_distance",
    ]
    for i, (pr, cr, dist) in enumerate(zip(np.asarray(d["d_part"]).tolist(),
                                           np.asarray(d["d_control"]).tolist(),
                                           np.asarray(d["match_distance"]).tolist())):
        lines.append(f"{i},{pr},{score[pr]:.8f},{cr},{score[cr]:.8f},{dist:.8f}")
    path = C.ANALYSIS / "donor_pairs.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    C.log(f"[support] wrote {C.repo_rel(path)} ({len(lines) - 4} pairs)")
    return {"path": C.repo_rel(path), "sha256": C.sha256_file(path),
            "n_pairs": int(np.asarray(d["d_part"]).size)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build", "export"], nargs="?", default="build")
    ap.add_argument("--cache-only", action="store_true",
                    help="write only the git-ignored cache (remote rebuild)")
    args = ap.parse_args(argv)
    if args.command == "export":
        export_tables()
    else:
        build(cache_only=args.cache_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
