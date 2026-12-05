"""Stage D: contribution-driven discovery of real structural units.

1. Candidates: non-CORE connected attributed types of size 3-5 with Fit molecule
   DF >= 10 and >= 3 Fit scaffolds.
2. Task residuals: fixed 3-fold scaffold-group OOF of the CORE-REAL model inside
   Fit (124 epochs per fold, no held-out-fold selection).
3. Structure residuals: candidate count/sqrt(N) residualised (ridge alpha=1, the
   same OOF folds) against its real lower-order connected parent counts.
4. score(S) = |median_fold corr(r_structure, OOF task residual)| with a
   direction/stability screen; the top 64 types form the TASK vocabulary and
   FREQ / RANDOM / TASK-NULL controls are matched to it.

Only Fit labels and Fit structural statistics are used.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Mapping, Sequence

import json

import numpy as np

import scg_common as C
import scg_assets as A
import scg_train as T
import rs_struct as S
import srr_enum as E
import srr_graph as G
import srr_dict as SD

MAX_TYPES = 64
MIN_DF = 10
MIN_SCAFFOLD_DF = 3
MIN_ABS_CORR = 0.05
ROBUST_MIN_ABS_CORR = 0.02
OOF_EPOCHS = 124


# ---------------------------------------------------------------------------
# type-level counts and candidates
# ---------------------------------------------------------------------------


def type_eligible_slots(d: SD.Dictionary) -> np.ndarray:
    out = np.zeros(d.n_types, np.int64)
    for t in range(d.n_types):
        out[t] = int(np.sum(d.slot_role[t] >= 0))
    return out


def type_counts(split: str, type_ids: Sequence[int],
                d: SD.Dictionary) -> np.ndarray:
    """(n_graphs, len(type_ids)) occurrence counts, exact from role counts."""
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    role_type = np.asarray(x["role_type"], np.int64)
    graph_atom_ptr = np.asarray(x["graph_atom_ptr"], np.int64)
    n_graphs = int(graph_atom_ptr.size - 1)
    n_atoms = np.repeat(np.arange(n_graphs), np.diff(graph_atom_ptr))
    ptr = np.asarray(x["x_ptr"], np.int64)
    idx = np.asarray(x["x_idx"], np.int64)
    val = np.asarray(x["x_val"], np.float64)
    rows = np.repeat(n_atoms, np.diff(ptr))
    want = {int(t): j for j, t in enumerate(type_ids)}
    compact = np.full(int(role_type.size), -1, np.int64)
    for r in range(role_type.size):
        compact[r] = want.get(int(role_type[r]), -1)
    acc = np.zeros((n_graphs, len(type_ids)), np.float64)
    keep = compact[idx] >= 0
    np.add.at(acc, (rows[keep], compact[idx[keep]]), val[keep])
    eligible = type_eligible_slots(d)[np.asarray(type_ids, np.int64)]
    if np.any(eligible <= 0):
        raise RuntimeError("candidate type without eligible role slot")
    return acc / eligible[None, :]


def scaffold_map(split: str) -> dict[int, str]:
    """Molecule scaffold label per Official Train row (split-independent).

    The two frozen split files carry identical scaffolds for all 3 360 rows
    (verified: 3 360/3 360 agree), so the full-Train rebuild uses the same map.
    """
    src = "D0" if split == "TR" else split
    info = C.read_json(C.SPLIT_FILES[src])
    return {int(k): str(v) for k, v in info["scaffold_by_row"].items()}


def scaffold_df(split: str, row_id: np.ndarray, is_fit: np.ndarray,
                counts: np.ndarray) -> np.ndarray:
    scaffold = scaffold_map(split)
    scaf = np.asarray([str(scaffold[int(r)]) for r in row_id.tolist()])
    out = np.zeros(counts.shape[1], np.int64)
    fit_rows = np.flatnonzero(is_fit)
    for j in range(counts.shape[1]):
        present = fit_rows[counts[fit_rows, j] > 0]
        out[j] = len({scaf[i] for i in present.tolist()})
    return out


def substructure_keys(d: SD.Dictionary, t: int) -> list[int]:
    """ALL type ids of all connected induced sub-structures of type ``t``."""
    k = int(d.k[t])
    labels = E.decode_node_code(int(d.node_code[t]), k)
    edge = E.decode_edge_code(int(d.edge_code[t]), k)
    adj = (np.asarray(edge) > 0).astype(np.int64)
    nbr = [np.flatnonzero(adj[i]).tolist() for i in range(k)]
    out: list[int] = []
    for m in range(1, k):
        subsets = E.connected_subsets(nbr, m, k)
        if subsets.size == 0:
            continue
        can = E.canonicalize(subsets, labels, adj, m)
        out.extend(zip(can["node_code"].tolist(), can["edge_code"].tolist()))
    return out


# ---------------------------------------------------------------------------
# OOF task residuals
# ---------------------------------------------------------------------------


def oof_folds(split: str) -> list[np.ndarray]:
    scaffold = scaffold_map(split)
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    fit_rows = np.asarray(x["row_id"], np.int64)[np.asarray(x["is_fit"], bool)]
    groups: dict[str, list[int]] = {}
    for rid in fit_rows.tolist():
        groups.setdefault(str(scaffold[int(rid)]), []).append(int(rid))
    names = sorted(groups)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    order = rng.permutation(len(names))
    assign = {names[g]: i % 3 for i, g in enumerate(order.tolist())}
    folds = [np.asarray(sorted(sum((groups[n] for n in names if assign[n] == f), [])),
                        np.int64) for f in range(3)]
    if sum(f.size for f in folds) != fit_rows.size:
        raise RuntimeError("fold assignment lost rows")
    if any(np.intersect1d(folds[i], folds[j]).size for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("fold overlap")
    return folds


def core_oof(split: str, cache: bool = True) -> dict[str, Any]:
    """Train CORE-REAL on two folds, predict the held-out fold (3 folds)."""
    cache_path = C.ANALYSIS / f"stageD_oof_{split}.npz"
    folds = oof_folds(split)
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    row_id = np.asarray(x["row_id"], np.int64)
    is_fit = np.asarray(x["is_fit"], bool)
    fit_rows = row_id[is_fit]
    resid = np.full(row_id.size, np.nan, np.float64)
    pred = np.full(row_id.size, np.nan, np.float64)
    y_raw = np.asarray(x["y_raw"], np.float64)
    records = []
    if cache and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as handle:
            resid = np.asarray(handle["resid_raw"], np.float64)
            pred = np.asarray(handle["pred_raw"], np.float64)
            records = [json.loads(str(v)) for v in np.asarray(handle["records"]).tolist()]
        std = float(y_raw[is_fit].std(ddof=0))
        if np.all(np.isfinite(resid[is_fit])):
            C.log(f"{split}: OOF residuals loaded from cache")
            return {"split": split, "resid_raw": resid, "pred_raw": pred,
                    "resid_std": resid / std, "records": records,
                    "fold_index": fold_index(row_id, is_fit, folds),
                    "rmse_oof": float(np.sqrt(np.mean(resid[is_fit] ** 2))),
                    "epochs_per_fold": OOF_EPOCHS, "cached": True}
    import torch
    torch.set_num_threads(4)
    for f in range(3):
        held = folds[f]
        train_rows = np.concatenate([folds[g] for g in range(3) if g != f])
        out_dir = C.RESULTS / f"_oof_{split}_fold{f}"
        summary = T.train(split=split, transform="LOG", variant="core", mode="nl",
                          local_dropout=0.2, seed=0, out_dir=out_dir,
                          epochs=C.EPOCHS, early_stop=False, stop_at=OOF_EPOCHS,
                          fit_rows=train_rows, log_every=60,
                          arm_label=f"OOF-{split}-fold{f}")
        import scg_model as M
        ckpt = torch.load(out_dir / "checkpoint_final.pt", map_location="cpu",
                          weights_only=False)
        model = M.build(local=ckpt["mode"], local_dropout=ckpt["local_dropout"],
                        seed=int(ckpt["seed"]), use_v=bool(ckpt.get("use_v", True)))
        model.load_state_dict(ckpt["model_state"])
        q = A.combined_q(split, "LOG", "core")["q"]
        data = T.QData(split, q)
        data.label_mean = float(summary["data"]["label_mean"])
        data.label_std = float(summary["data"]["label_std"])
        held_pos = np.asarray([np.flatnonzero(row_id == int(r))[0] for r in held.tolist()],
                              np.int64)
        out = T.predict(model, data, held_pos, torch.device("cpu"))
        pred[held_pos] = out["pred_raw"]
        resid[held_pos] = out["pred_raw"] - y_raw[held_pos]
        records.append({"fold": f, "n_held": int(held.size),
                        "held_rmse_raw": out["rmse_raw"],
                        "epochs": summary["epochs_run"],
                        "fit_rows_sha256": summary["data"]["fit_rows_sha256"]})
        C.log(f"{split} OOF fold {f}: held RMSE {out['rmse_raw']:.4f}")
    fit_ok = np.all(np.isfinite(resid[is_fit]))
    if not fit_ok:
        raise RuntimeError("OOF residual missing for some Fit molecule")
    std = float(y_raw[is_fit].std(ddof=0))
    if cache:
        C.atomic_write_npz(cache_path, {
            "resid_raw": resid, "pred_raw": pred,
            "records": np.asarray([json.dumps(r) for r in records])})
    return {"split": split, "resid_raw": resid, "pred_raw": pred,
            "resid_std": resid / std, "records": records,
            "fold_index": fold_index(row_id, is_fit, folds),
            "rmse_oof": float(np.sqrt(np.mean(resid[is_fit] ** 2))),
            "epochs_per_fold": OOF_EPOCHS, "cached": False}


def fold_index(row_id: np.ndarray, is_fit: np.ndarray, folds: Sequence[np.ndarray]) -> np.ndarray:
    out = np.full(row_id.size, -1, np.int64)
    pos = {int(r): i for i, r in enumerate(row_id.tolist())}
    for f, rows in enumerate(folds):
        out[[pos[int(r)] for r in rows.tolist()]] = f
    return out


# ---------------------------------------------------------------------------
# structure residualisation and scoring
# ---------------------------------------------------------------------------


def _ridge_small(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    xm = x.mean(axis=0)
    ym = y.mean()
    xc = x - xm
    yc = y - ym
    gram = xc.T @ xc + alpha * np.eye(xc.shape[1])
    coef = np.linalg.solve(gram, xc.T @ yc)
    return np.concatenate([coef, [ym - xm @ coef]])


def score_candidates(split: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    row_id = np.asarray(x["row_id"], np.int64)
    is_fit = np.asarray(x["is_fit"], bool)
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    core_types = set(np.unique(np.asarray(x["role_type"])[core_ids]).tolist())
    oof = core_oof(split)
    resid = oof["resid_std"]
    fold = oof["fold_index"]
    fit_pos = np.flatnonzero(is_fit)

    # candidates by DF / scaffold support
    key_to_type = {(int(a), int(b)): i for i, (a, b) in enumerate(
        zip(d.node_code.tolist(), d.edge_code.tolist()))}
    cand = [t for t in range(d.n_types)
            if int(d.k[t]) in (3, 4, 5) and t not in core_types
            and int(d.doc_freq[t]) >= MIN_DF]
    C.log(f"{split}: {len(cand)} candidate types with DF>={MIN_DF}")
    # parent type ids for every candidate
    parent_map: dict[int, list[int]] = {}
    for t in cand:
        parents = []
        for key in substructure_keys(d, t):
            pt = key_to_type.get(key)
            if pt is not None:
                parents.append(pt)
        parent_map[t] = sorted(set(parents))
    needed = sorted(set(cand) | {p for ps in parent_map.values() for p in ps})
    C.log(f"{split}: {len(needed)} types needed for counts")
    counts = type_counts(split, needed, d)
    col = {t: j for j, t in enumerate(needed)}
    scaf = scaffold_df(split, row_id, is_fit, counts)
    scaf_of = {t: int(scaf[col[t]]) for t in needed}
    cand = [t for t in cand if scaf_of[t] >= MIN_SCAFFOLD_DF]
    C.log(f"{split}: {len(cand)} candidates after scaffold support >={MIN_SCAFFOLD_DF}")

    n_fit_atom = np.asarray(x["n_atoms"], np.float64)
    scale = np.sqrt(np.maximum(1.0, n_fit_atom))[None, :]
    y_vec = counts / scale.T
    records = []
    for t in cand:
        parents = parent_map[t]
        if not parents:
            continue
        xp = np.concatenate([y_vec[:, [col[p] for p in parents]],
                             np.ones((counts.shape[0], 1))], axis=1)
        y = y_vec[:, col[t]]
        r = np.zeros(counts.shape[0])
        for f in range(3):
            tr = is_fit & (fold != f)
            te = fold == f
            coef = _ridge_small(xp[tr], y[tr], 1.0)
            r[te] = y[te] - (xp[te] @ coef[:-1] + coef[-1])
        # correlation on each held-out fold
        corrs = []
        for f in range(3):
            m = fold == f
            a, b = r[m], resid[m]
            if a.size < 10 or np.std(a) < 1e-12:
                continue
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
        # robustness: drop the top 1% |r| molecules inside Fit
        corrs_rb = []
        for f in range(3):
            m = np.flatnonzero(fold == f)
            if m.size < 10:
                continue
            keep = np.abs(r[m]) <= np.quantile(np.abs(r[m]), 0.99)
            a, b = r[m][keep], resid[m][keep]
            if np.std(a) < 1e-12:
                continue
            corrs_rb.append(float(np.corrcoef(a, b)[0, 1]))
        if len(corrs) < 2:
            continue
        med = float(np.median(corrs))
        med_rb = float(np.median(corrs_rb)) if corrs_rb else 0.0
        same_sign = int(np.sum(np.array(corrs) * med > 0))
        mass = float(y_vec[fit_pos, col[t]].sum())
        records.append({
            "type_id": int(t), "k": int(d.k[t]), "doc_freq": int(d.doc_freq[t]),
            "scaffold_df": int(scaf_of[t]), "n_parents": len(parents),
            "parent_types": parents,
            "corr_folds": corrs, "corr_median": med,
            "corr_median_robust": med_rb,
            "same_sign_folds": same_sign,
            "score": abs(med),
            "structure_mass_fit": mass,
            "raw_count_corr_median": _raw_corr_median(y_vec, resid, fold, col[t], is_fit),
        })
    records.sort(key=lambda r: -r["score"])
    passing = [r for r in records
               if r["same_sign_folds"] >= 2 and r["score"] >= MIN_ABS_CORR
               and abs(r["corr_median_robust"]) >= ROBUST_MIN_ABS_CORR
               and np.sign(r["corr_median_robust"]) == np.sign(r["corr_median"])]
    out = {"schema": "sscg-stageD-candidates-v1", "split": split,
           "n_candidates_screened": len(records), "n_passing": len(passing),
           "thresholds": {"min_df": MIN_DF, "min_scaffold_df": MIN_SCAFFOLD_DF,
                          "min_abs_corr": MIN_ABS_CORR,
                          "robust_min_abs_corr": ROBUST_MIN_ABS_CORR,
                          "oof_epochs": OOF_EPOCHS},
           "oof": {"rmse_oof": oof["rmse_oof"], "folds": oof["records"]},
           "records": records[:400],
           "passing": passing[:MAX_TYPES],
           "seconds": time.perf_counter() - t0}
    C.write_json(C.ANALYSIS / f"stageD_candidates_{split}.json", out)
    C.log(f"{split}: {len(passing)} candidates pass; top score "
          f"{records[0]['score'] if records else float('nan'):.3f}; "
          f"{out['seconds']:.1f}s")
    return out


def _raw_corr_median(y_vec: np.ndarray, resid: np.ndarray, fold: np.ndarray,
                     j: int, is_fit: np.ndarray) -> float:
    corrs = []
    for f in range(3):
        m = fold == f
        a = y_vec[m, j]
        if np.std(a) < 1e-12:
            continue
        corrs.append(float(np.corrcoef(a, resid[m])[0, 1]))
    return float(np.median(corrs)) if corrs else float("nan")


# ---------------------------------------------------------------------------
# matched vocabularies and q construction
# ---------------------------------------------------------------------------


def build_vocabularies(split: str, discovery: Mapping[str, Any],
                       core_roles: np.ndarray, role_type: np.ndarray) -> dict[str, Any]:
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    row_id = np.asarray(x["row_id"], np.int64)
    is_fit = np.asarray(x["is_fit"], bool)
    core_types = set(np.unique(role_type[core_roles]).tolist())
    task = [r["type_id"] for r in discovery["passing"]][:MAX_TYPES]
    all_cand = [t for t in range(d.n_types) if int(d.k[t]) in (3, 4, 5)
                and t not in core_types and int(d.doc_freq[t]) >= MIN_DF]
    counts = type_counts(split, sorted(set(all_cand) | core_types), d)
    col = {t: j for j, t in enumerate(sorted(set(all_cand) | core_types))}
    scaf = scaffold_df(split, row_id, is_fit, counts)
    scaf_of = {t: int(scaf[col[t]]) for t in col}
    fit_atom_ptr = np.asarray(x["graph_atom_ptr"], np.int64)
    n_fit_atoms = int(fit_atom_ptr[int(is_fit.sum())])

    # roles of a type set, and size distribution
    role_of_type: dict[int, np.ndarray] = {}
    for t in set(task) | core_types | set(all_cand):
        role_of_type[t] = np.flatnonzero(role_type == t)
    n_roles = {t: int(role_of_type[t].size) for t in all_cand}

    df_edges = np.quantile([int(d.doc_freq[u]) for u in all_cand],
                           np.linspace(0.1, 0.9, 9), method="inverted_cdf")

    def stratum(t: int) -> tuple[int, int]:
        return (int(d.k[t]), int(np.searchsorted(df_edges, int(d.doc_freq[t]), side="left")))

    rng = np.random.default_rng(C.PERM_SEED)
    task_set = set(task)
    strata_counts: dict[tuple, int] = {}
    for t in task:
        strata_counts[stratum(t)] = strata_counts.get(stratum(t), 0) + 1
    freq: list[int] = []
    used = set(task_set)
    for s in sorted(strata_counts):
        pool = [t for t in all_cand if t not in used and stratum(t) == s]
        pool.sort(key=lambda t: (-int(d.doc_freq[t]), t))
        pick = pool[:strata_counts[s]]
        freq.extend(pick)
        used.update(pick)
    random_sel: list[int] = []
    used_r = set(task_set) | set(freq)
    for s in sorted(strata_counts):
        pool = [t for t in all_cand if t not in used_r and stratum(t) == s]
        pool.sort()
        order = rng.permutation(len(pool))
        pick = [pool[i] for i in order[:strata_counts[s]].tolist()]
        random_sel.extend(pick)
        used_r.update(pick)

    def describe(types: Sequence[int]) -> dict[str, Any]:
        roles = np.concatenate([role_of_type[t] for t in types]) if types else np.array([], np.int64)
        mass = float(sum(float(counts[is_fit][:, col[t]].sum()) / np.sqrt(
            max(1, int(is_fit.sum()))) for t in types))
        # root coverage: fraction of Fit atoms touched by any role of these types
        touched = np.zeros(n_fit_atoms, bool)
        ptr = np.asarray(x["x_ptr"], np.int64)
        idx = np.asarray(x["x_idx"], np.int64)
        role_mask = np.zeros(int(role_type.size), bool)
        if roles.size:
            role_mask[roles] = True
        for a in range(n_fit_atoms):
            v0, v1 = int(ptr[a]), int(ptr[a + 1])
            if v1 > v0 and role_mask[idx[v0:v1]].any():
                touched[a] = True
        return {"n_types": len(types), "n_roles": int(roles.size),
                "size_distribution": {str(k): int(sum(1 for t in types if int(d.k[t]) == k))
                                      for k in (3, 4, 5)},
                "df_mean": float(np.mean([int(d.doc_freq[t]) for t in types])) if types else 0.0,
                "scaffold_df_mean": float(np.mean([scaf_of[t] for t in types])) if types else 0.0,
                "occurrence_mass_fit_over_sqrtN": mass,
                "root_coverage_fit": float(touched.mean()),
                "roles": roles.astype(np.int64),
                "types": [int(t) for t in types]}

    out = {"schema": "sscg-stageD-vocab-v1", "split": split,
           "thresholds": discovery["thresholds"],
           "task": describe(task), "freq": describe(freq), "random": describe(random_sel),
           "core": {"n_roles": int(core_roles.size)},
           "matching": {
               "n_roles": {"task": len(task), "freq": len(freq), "random": len(random_sel)},
               "role_count": {"task": int(sum(n_roles[t] for t in task)),
                              "freq": int(sum(n_roles[t] for t in freq)),
                              "random": int(sum(n_roles[t] for t in random_sel))},
           }}
    return out


def custom_q(split: str, transform: str, roles: np.ndarray,
             perm: np.ndarray | None = None) -> dict[str, Any]:
    """q for an arbitrary role subset of the ALL dictionary (same basis)."""
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    basis = np.asarray(d["basis"])
    u = A.sparse_counts(split, transform)
    sub = u[:, roles]
    rows = roles if perm is None else perm[roles]
    q = np.asarray(sub @ basis[rows].astype(np.float32), np.float32)
    return {"q": q, "q_sha256": C.sha256_array(q),
            "q_rms": float(np.sqrt(np.mean(q.astype(np.float64) ** 2)))}


def new_role_perm(split: str, roles: np.ndarray, seed: int = C.PERM_SEED) -> np.ndarray:
    """Within-size / within-DF-quartile permutation of *only* the new roles."""
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    df = np.asarray(x["role_df_fit"], np.int64)
    k = np.asarray(d.role_k, np.int64)
    out = np.arange(int(k.size), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    roles = np.asarray(roles, np.int64)
    for size in (3, 4, 5):
        sel = roles[k[roles] == size]
        if sel.size < 2:
            continue
        v = df[sel]
        edges = np.quantile(v, [0.25, 0.5, 0.75], method="inverted_cdf")
        bins = np.searchsorted(edges, v, side="left")
        for b in np.unique(bins):
            ids = sorted(sel[bins == b].tolist())
            if len(ids) < 2:
                continue
            local = rng.permutation(len(ids))
            for _ in range(len(ids)):
                if np.all(local != np.arange(len(ids))):
                    break
                local = np.roll(local, 1)
            for src, dst in zip(ids, [ids[i] for i in local.tolist()]):
                out[src] = dst
    return out


def build_q_assets(split: str) -> dict[str, Any]:
    """q caches for CORE+TASK / +FREQ / +RANDOM / +TASK-NULL (LOG)."""
    vocab_path = C.ANALYSIS / f"stageD_vocab_{split}.json"
    if not vocab_path.is_file():
        raise FileNotFoundError(f"vocabulary definition missing: {vocab_path}")
    vocab = C.read_json(vocab_path)
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    core = np.asarray(x["core_role_ids"], np.int64)
    role_type = np.asarray(x["role_type"], np.int64)
    role_k = np.asarray(role_k_of(x), np.int64)
    out = {"schema": "sscg-stageD-q-v1", "split": split, "arms": {}}
    arms = {"vocab_task": vocab["task"], "vocab_freq": vocab["freq"],
            "vocab_random": vocab["random"], "vocab_task_null": vocab["task"]}
    for name, desc in arms.items():
        new_roles = np.asarray(desc["roles"], np.int64)
        roles = np.unique(np.concatenate([core, new_roles]))
        perm = None
        if name == "vocab_task_null":
            perm = new_role_perm(split, new_roles)
            # verify CORE rows are untouched
            if not np.array_equal(perm[core], core):
                raise RuntimeError("task-null changed CORE rows")
        q = custom_q(split, "LOG", roles, perm=perm)
        payload = {"q": q["q"], "roles": roles, "new_roles": new_roles,
                   "role_k": role_k[roles].astype(np.int8),
                   "perm": (perm if perm is not None
                            else np.arange(int(role_k.size), dtype=np.int64))}
        C.atomic_write_npz(C.DATA / split / f"{name}.npz", payload)
        out["arms"][name] = {"n_roles": int(roles.size), "n_new_roles": int(new_roles.size),
                             "q_sha256": q["q_sha256"], "q_rms": q["q_rms"],
                             "n_types": int(desc["n_types"]),
                             "sha256": C.sha256_file(C.DATA / split / f"{name}.npz")}
        C.log(f"{name}: {roles.size} roles ({new_roles.size} new) q_rms {q['q_rms']:.3f}")
    C.write_json(C.ANALYSIS / f"stageD_q_{split}.json", out)
    return out


def role_k_of(x: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(x["role_k"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0")
    parser.add_argument("--stage", default="discover",
                        choices=["discover", "vocab", "oof", "q"])
    args = parser.parse_args()
    if args.stage == "discover":
        score_candidates(args.split)
    elif args.stage == "oof":
        core_oof(args.split)
    elif args.stage == "q":
        build_q_assets(args.split)
    else:
        discovery = C.read_json(C.ANALYSIS / f"stageD_candidates_{args.split}.json")
        x = np.load(C.DATA / args.split / "x.npz", allow_pickle=False)
        role_type = np.asarray(x["role_type"], np.int64)
        core_roles = np.asarray(x["core_role_ids"], np.int64)
        v = build_vocabularies(args.split, discovery, core_roles, role_type)
        C.write_json(C.ANALYSIS / f"stageD_vocab_{args.split}.json",
                     {k: val for k, val in v.items()})


if __name__ == "__main__":
    main()
