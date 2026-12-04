"""P0: support / coverage audit, PERM fingerprint audit, cheap kernel baselines.

CPU only.  Reads the prepared Fit-only assets of one split; never touches a
Test or Official Valid label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

import rs_common as C
import rs_data as RD
import rs_struct as S


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _row_hash_arrays(data: RD.SplitTensors) -> np.ndarray:
    """One 64-bit hash per atom row of the sparse role-count matrix."""
    n_atoms = int(data.graph_atom_ptr[-1])
    out = np.zeros(n_atoms, np.uint64)
    const = np.uint64(1000003)
    for a in range(n_atoms):
        v0, v1 = int(data.x_ptr[a]), int(data.x_ptr[a + 1])
        if v1 <= v0:
            continue
        h = 1469598103934665603
        for col, val in zip(data.x_idx[v0:v1].tolist(), data.x_val[v0:v1].tolist()):
            h = ((h ^ ((int(col) * 131 + int(val)) & 0xFFFFFFFF)) * 1000003) & 0xFFFFFFFFFFFFFFFF
        out[a] = np.uint64(h)
    return out


def ego_signature(graph, atom: int, radius: int = 2) -> tuple:
    """Exact-for-these-graphs WL signature of the rooted attributed ego."""
    nbr = graph.neighbour_lists()
    adj = graph.adjacency()
    dist = np.full(graph.n, -1, np.int64)
    dist[atom] = 0
    frontier = [atom]
    while frontier:
        nxt = []
        for u in frontier:
            if dist[u] >= radius:
                continue
            for v in nbr[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    nodes = np.flatnonzero((dist >= 0) & (dist <= radius))
    order = np.lexsort((nodes, dist[nodes]))
    nodes = nodes[order]
    pos = {int(v): i for i, v in enumerate(nodes.tolist())}
    colors = []
    for v in nodes.tolist():
        colors.append(hash(("n", int(graph.node_label[v]), v == atom)) & 0xFFFFFFFF)
    m = len(nodes)
    for _ in range(2 * radius + 1):
        new = []
        for i, v in enumerate(nodes.tolist()):
            acc = []
            for u in nbr[v]:
                if u in pos:
                    acc.append((int(adj[v, u]), colors[pos[u]]))
            acc.sort()
            new.append(hash((colors[i], tuple(acc))) & 0xFFFFFFFF)
        if new == colors:
            break
        colors = new
    return tuple(sorted(colors))


# ---------------------------------------------------------------------------
# support / coverage / collisions
# ---------------------------------------------------------------------------


def support_audit(split: str) -> dict[str, Any]:
    meta = C.read_json(C.DATA / split / "meta.json")
    info = C.load_split(split)
    scaffold = info["scaffold_by_row"]
    raw = S.load_raw("train")
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    fit_pos = np.asarray([pos[int(r)] for r in info["fit_rows"]])
    n_fit = int(fit_pos.size)
    data = RD.load_split(split, "CORE", "raw")
    with np.load(C.DATA / split / "CORE_x.npz", allow_pickle=False) as handle:
        h = {k: np.asarray(handle[k]) for k in handle.files}
    df_fit = h["role_df_fit"]
    df_dev = h["role_df_dev"]
    occ = h["role_occ"]
    role_k = h["role_k"] if "role_k" in h else None
    d = S.load_dictionary(C.DATA / split / "CORE_dict.npz")
    role_k = d.role_k

    # scaffold DF within Fit
    scaf_df = np.zeros(d.n_roles, np.int64)
    fit_scaffolds = [str(scaffold[int(rid)]) for rid in info["fit_rows"].tolist()]
    per_scaf: dict[str, np.ndarray] = {}
    for gi in range(n_fit):
        a0, a1 = int(data.graph_atom_ptr[gi]), int(data.graph_atom_ptr[gi + 1])
        v0, v1 = int(data.x_ptr[a0]), int(data.x_ptr[a1])
        if v1 <= v0:
            continue
        cols = np.unique(data.x_idx[v0:v1])
        s = fit_scaffolds[gi]
        arr = per_scaf.get(s)
        if arr is None:
            arr = np.zeros(d.n_roles, bool)
            per_scaf[s] = arr
        arr[cols] = True
    for arr in per_scaf.values():
        scaf_df += arr.astype(np.int64)

    def quantiles(x: np.ndarray) -> dict[str, float]:
        if x.size == 0:
            return {}
        q = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        return {f"q{int(p * 100)}": float(v) for p, v in zip(
            [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], q)}

    # role support by size
    by_size: dict[str, Any] = {}
    for k in C.DICT_SIZES:
        sel = role_k == k
        by_size[str(k)] = {
            "n_roles": int(sel.sum()),
            "mol_df_median": float(np.median(df_fit[sel])) if sel.any() else None,
            "mol_df_min": int(df_fit[sel].min()) if sel.any() else None,
            "mol_df_max": int(df_fit[sel].max()) if sel.any() else None,
            "scaffold_df_median": float(np.median(scaf_df[sel])) if sel.any() else None,
            "occ_median": float(np.median(occ[sel])) if sel.any() else None,
            "seen_in_dev_fraction": float(np.mean(df_dev[sel] > 0)) if sel.any() else None,
        }

    # per-molecule class mass and support
    n_graphs = data.n_graphs
    per_graph = h["per_graph_class"].astype(np.float64)
    totals = per_graph.sum(axis=1)
    frac = np.divide(per_graph, totals[:, None], out=np.zeros_like(per_graph),
                     where=totals[:, None] > 0)
    mean_df = np.zeros(n_graphs)
    for gi in range(n_graphs):
        a0, a1 = int(data.graph_atom_ptr[gi]), int(data.graph_atom_ptr[gi + 1])
        v0, v1 = int(data.x_ptr[a0]), int(data.x_ptr[a1])
        if v1 <= v0:
            continue
        cols = data.x_idx[v0:v1]
        vals = data.x_val[v0:v1].astype(np.float64)
        mean_df[gi] = float(np.sum(vals * df_fit[cols]) / max(1.0, vals.sum()))

    # X row statistics
    row_hash = _row_hash_arrays(data)
    fit_atoms = int(data.graph_atom_ptr[n_fit])
    atom_graph = np.repeat(np.arange(n_graphs), data.n_atoms)
    hash_fit = row_hash[:fit_atoms]
    hash_dev = row_hash[fit_atoms:]
    uniq_fit, counts_fit = np.unique(hash_fit, return_counts=True)
    seen = set(uniq_fit.tolist())
    dev_seen = np.asarray([h0 in seen for h0 in hash_dev.tolist()], bool) if hash_dev.size else np.zeros(0, bool)
    mol_rows: dict[int, set[int]] = defaultdict(set)
    for h0, g in zip(row_hash.tolist(), atom_graph.tolist()):
        mol_rows[int(g)].add(int(h0))
    multi = sum(1 for g, s in mol_rows.items() if any(
        int(h0) in seen for h0 in s))

    # ego-signature collisions for the same X row (Dev atoms only)
    raw_pos_all = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    dev_ids = info["dev_rows"].tolist()
    dev_graphs = [S.graph_at(raw, raw_pos_all[int(rid)]) for rid in dev_ids]
    ego_of_atom: list[tuple] = []
    for g in dev_graphs:
        for a in range(g.n):
            ego_of_atom.append(ego_signature(g, a))
    row_of_dev_atom: list[int] = []
    for gi in range(n_fit, n_graphs):
        a0 = int(data.graph_atom_ptr[gi])
        a1 = int(data.graph_atom_ptr[gi + 1])
        row_of_dev_atom.extend(int(x) for x in row_hash[a0:a1].tolist())
    groups: dict[int, set[tuple]] = defaultdict(set)
    for h0, ego in zip(row_of_dev_atom, ego_of_atom):
        groups[int(h0)].add(ego)
    multi_ego = {h0: len(s) for h0, s in groups.items() if len(s) > 1}
    atom_weight_collided = sum(1 for h0 in row_of_dev_atom if h0 in multi_ego)

    out = {
        "split": split,
        "n_roles": int(d.n_roles),
        "n_types": int(d.n_types),
        "support": {
            "role_df_fit": quantiles(df_fit.astype(np.float64)),
            "role_scaffold_df_fit": quantiles(scaf_df.astype(np.float64)),
            "role_occurrences_fit": quantiles(occ.astype(np.float64)),
            "by_size": by_size,
            "roles_seen_in_dev_fraction": float(np.mean(df_dev > 0)),
            "roles_dev_only_zero": int(np.sum(df_dev == 0)),
        },
        "coverage": {
            "fit_instance_mass": {
                "core": float(per_graph[:n_fit, 0].sum() / max(1, totals[:n_fit].sum())),
                "fit_seen_truncated": float(per_graph[:n_fit, 1].sum() / max(1, totals[:n_fit].sum())),
                "never_seen": float(per_graph[:n_fit, 2].sum() / max(1, totals[:n_fit].sum())),
            },
            "dev_instance_mass": {
                "core": float(per_graph[n_fit:, 0].sum() / max(1, totals[n_fit:].sum())),
                "fit_seen_truncated": float(per_graph[n_fit:, 1].sum() / max(1, totals[n_fit:].sum())),
                "never_seen": float(per_graph[n_fit:, 2].sum() / max(1, totals[n_fit:].sum())),
            },
            "fit_molecule_truncated_mass": quantiles(frac[:n_fit, 1]),
            "dev_molecule_truncated_mass": quantiles(frac[n_fit:, 1]),
            "fit_molecule_never_mass": quantiles(frac[:n_fit, 2]),
            "dev_molecule_never_mass": quantiles(frac[n_fit:, 2]),
            "molecule_mean_role_df": quantiles(mean_df),
        },
        "x_rows": {
            "n_atoms_fit": int(fit_atoms),
            "n_atoms_dev": int(row_hash.size - fit_atoms),
            "n_unique_fit": int(uniq_fit.size),
            "singleton_fraction_fit": float(np.mean(counts_fit == 1)),
            "repeat_fraction_fit": float(1.0 - uniq_fit.size / max(1, fit_atoms)),
            "dev_rows_seen_in_fit_fraction": float(dev_seen.mean()) if dev_seen.size else None,
            "molecules_sharing_a_row": int(multi),
            "same_row_multiple_ego_groups": int(len(multi_ego)),
            "dev_atoms_in_collided_rows": int(atom_weight_collided),
            "dev_atom_collision_fraction": float(atom_weight_collided / max(1, len(row_of_dev_atom))),
            "max_ego_variants_per_row": int(max(multi_ego.values()) if multi_ego else 1),
        },
        "per_graph": {
            "row_ids": data.row_id.tolist(),
            "is_fit": data.is_fit.tolist(),
            "truncated_mass": frac[:, 1].tolist(),
            "never_mass": frac[:, 2].tolist(),
            "mean_role_df": mean_df.tolist(),
            "n_atoms": data.n_atoms.tolist(),
        },
        "test_accessed": False,
    }
    return out


# ---------------------------------------------------------------------------
# PERM fingerprint audit
# ---------------------------------------------------------------------------


def perm_audit(split: str, seed: int = C.PERM_SEED) -> dict[str, Any]:
    d = S.load_dictionary(C.DATA / split / "CORE_dict.npz")
    data = RD.load_split(split, "CORE", "raw")
    meta = C.read_json(C.DATA / split / "meta.json")
    n_fit = int(meta["n_fit"])
    p = data.p
    rng = np.random.default_rng(int(seed))
    idx_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    ptr = np.zeros(int(data.graph_atom_ptr[-1]) + 1, np.int64)
    marginal_fail = nnz_fail = cat_fail = 0
    b_max_diff = 0
    changed = 0
    for gi in range(data.n_graphs):
        a0 = int(data.graph_atom_ptr[gi])
        a1 = int(data.graph_atom_ptr[gi + 1])
        n = a1 - a0
        block = np.zeros((n, p), np.int32)
        for r in range(n):
            v0, v1 = int(data.x_ptr[a0 + r]), int(data.x_ptr[a0 + r + 1])
            if v1 > v0:
                block[r, data.x_idx[v0:v1]] = data.x_val[v0:v1]
        labels = data.node_label[a0:a1]
        permuted = block.copy()
        for cat in np.unique(labels).tolist():
            rows = np.flatnonzero(labels == cat)
            if rows.size <= 1:
                continue
            sub = block[rows]
            nz_cols = np.flatnonzero(sub.any(axis=0))
            for col in nz_cols.tolist():
                permuted[rows, col] = sub[rng.permutation(rows.size), col]
        if not np.array_equal(permuted, block):
            changed += 1
        # invariants
        for cat in np.unique(labels).tolist():
            rows = np.flatnonzero(labels == cat)
            if not np.array_equal(np.sort(block[rows], axis=0),
                                  np.sort(permuted[rows], axis=0)):
                marginal_fail += 1
        if np.count_nonzero(permuted) != np.count_nonzero(block):
            nnz_fail += 1
        b_diff = int(np.abs(permuted.sum(axis=0).astype(np.int64)
                            - block.sum(axis=0).astype(np.int64)).max())
        b_max_diff = max(b_max_diff, b_diff)
        # write CSR
        rows_out = np.zeros(n + 1, np.int64)
        cols_out = []
        vals_out = []
        for r in range(n):
            nz = np.flatnonzero(permuted[r])
            rows_out[r + 1] = rows_out[r] + nz.size
            cols_out.append(nz.astype(np.int32))
            vals_out.append(permuted[r, nz].astype(np.uint16))
        idx_parts.extend(cols_out)
        val_parts.extend(vals_out)
        ptr[a0:a1 + 1] = rows_out + int(ptr[a0])
    perm_x = {
        "graph_atom_ptr": data.graph_atom_ptr,
        "x_ptr": ptr,
        "x_idx": np.concatenate(idx_parts) if idx_parts else np.zeros(0, np.int32),
        "x_val": np.concatenate(val_parts) if val_parts else np.zeros(0, np.uint16),
    }
    C.atomic_write_npz(C.DATA / split / "perm_x.npz", perm_x)
    perm_data = RD.load_split(split, "CORE", "raw")
    perm_data.x_ptr = perm_x["x_ptr"]
    perm_data.x_idx = perm_x["x_idx"].astype(np.int64)
    perm_data.x_val = perm_x["x_val"].astype(np.float32)

    stats = {}
    for name, dd in (("real", data), ("perm", perm_data)):
        rh = _row_hash_arrays(dd)
        uniq, counts = np.unique(rh, return_counts=True)
        atom_graph = np.repeat(np.arange(dd.n_graphs), dd.n_atoms)
        mol_sets: dict[int, frozenset[int]] = defaultdict(frozenset)
        sets: dict[int, set[int]] = defaultdict(set)
        for h0, g in zip(rh.tolist(), atom_graph.tolist()):
            sets[int(g)].add(int(h0))
        hist_sig = {}
        for g, s in sets.items():
            hist_sig[g] = tuple(sorted(s))
        uniq_hist = len(set(hist_sig.values()))
        # pairwise Jaccard similarity of molecule row-type sets
        order = np.arange(dd.n_graphs)
        rng2 = np.random.default_rng(seed)
        pick = rng2.choice(order, size=min(400, dd.n_graphs), replace=False)
        sims = []
        for i in range(0, pick.size, 2):
            a = sets[int(pick[i])]
            b = sets[int(pick[i + 1])] if i + 1 < pick.size else sets[int(pick[0])]
            if a or b:
                sims.append(len(a & b) / max(1, len(a | b)))
        stats[name] = {
            "n_unique_rows": int(uniq.size),
            "repeat_fraction": float(1.0 - uniq.size / max(1, rh.size)),
            "singleton_fraction": float(np.mean(counts == 1)),
            "molecules_with_unique_row_histogram": int(uniq_hist),
            "molecule_histogram_uniqueness_fraction": float(uniq_hist / dd.n_graphs),
            "pairwise_jaccard_mean": float(np.mean(sims)) if sims else None,
            "pairwise_jaccard_median": float(np.median(sims)) if sims else None,
        }

    # off-diagonal co-occurrence change (atom-pooled)
    def cooc(dd) -> np.ndarray:
        rows = []
        cols = []
        vals = []
        for a in range(int(dd.graph_atom_ptr[-1])):
            v0, v1 = int(dd.x_ptr[a]), int(dd.x_ptr[a + 1])
            if v1 <= v0:
                continue
            c = dd.x_idx[v0:v1]
            v = dd.x_val[v0:v1].astype(np.float64)
            rows.append(np.repeat(c, c.size))
            cols.append(np.tile(c, c.size))
            vals.append((v[:, None] * v[None, :]).ravel())
        if not rows:
            return np.zeros((p, p))
        mat = sp.coo_matrix((np.concatenate(vals),
                             (np.concatenate(rows), np.concatenate(cols))),
                            shape=(p, p)).tocsr()
        return np.asarray(mat.todense())
    c_real = cooc(data)
    c_perm = cooc(perm_data)
    off = ~np.eye(p, dtype=bool)
    pos = (c_real > 0) & off
    rel = np.abs(c_perm[pos] - c_real[pos]) / c_real[pos]
    diag_diff = float(np.abs(np.diag(c_perm) - np.diag(c_real)).max())
    out = {
        "split": split,
        "seed": int(seed),
        "n_graphs": int(data.n_graphs),
        "graphs_changed": int(changed),
        "graphs_changed_fraction": float(changed / data.n_graphs),
        "marginal_failures": int(marginal_fail),
        "nnz_failures": int(nnz_fail),
        "graph_total_max_abs_diff": int(b_max_diff),
        "diagonal_max_abs_diff": diag_diff,
        "cooccurrence_pairs": int(pos.sum()),
        "cooccurrence_median_relative_change": float(np.median(rel)) if rel.size else None,
        "cooccurrence_mean_relative_change": float(np.mean(rel)) if rel.size else None,
        "cooccurrence_p90_relative_change": float(np.quantile(rel, 0.9)) if rel.size else None,
        "cooccurrence_fraction_changed_gt_1e3": float(np.mean(rel > 1e-3)) if rel.size else None,
        "x_rows": stats,
        "all_pass": bool(marginal_fail == 0 and nnz_fail == 0 and b_max_diff == 0
                         and changed > 0.9 * data.n_graphs),
        "test_accessed": False,
    }
    C.write_json(C.DATA / split / "perm_audit.json", out)
    return out


# ---------------------------------------------------------------------------
# cheap kernel baselines
# ---------------------------------------------------------------------------


def _features(split: str, kind: str) -> tuple[sp.csr_matrix, sp.csr_matrix, list[str]]:
    d = S.load_dictionary(C.DATA / split / "CORE_dict.npz")
    data = RD.load_split(split, "CORE", "raw")
    n_fit = int(data.fit_index.size)
    if kind == "BAG":
        b = data.b.astype(np.float64)
        n = data.n_atoms.astype(np.float64)
        mat = np.concatenate([b / np.sqrt(n)[:, None],
                              n[:, None], np.log1p(n)[:, None]], axis=1)
        return sp.csr_matrix(mat[:n_fit]), sp.csr_matrix(mat[n_fit:]), ["role_counts_by_sqrtN", "N", "log1pN"]
    if kind == "HIST-X":
        rh = _row_hash_arrays(data)
        atom_graph = np.repeat(np.arange(data.n_graphs), data.n_atoms)
        mol_types: list[list[int]] = [[] for _ in range(data.n_graphs)]
        for h0, g in zip(rh.tolist(), atom_graph.tolist()):
            mol_types[int(g)].append(int(h0))
        vocab = {h0: i for i, h0 in enumerate(sorted(
            {h0 for g in range(n_fit) for h0 in mol_types[g]}))}
        rows, cols, vals = [], [], []
        for g in range(data.n_graphs):
            counts: dict[int, int] = defaultdict(int)
            for h0 in mol_types[g]:
                j = vocab.get(h0)
                if j is not None:
                    counts[j] += 1
            oov = sum(1 for h0 in mol_types[g] if h0 not in vocab)
            for j, c in counts.items():
                rows.append(g)
                cols.append(j)
                vals.append(c)
            rows.append(g)
            cols.append(len(vocab))
            vals.append(oov)
        shape = (data.n_graphs, len(vocab) + 1)
        mat = sp.csr_matrix((vals, (rows, cols)), shape=shape)
        return mat[:n_fit], mat[n_fit:], ["hist_x", "oov"]
    if kind == "HIST-EGO":
        raw = S.load_raw("train")
        info = C.load_split(split)
        pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
        ids = np.concatenate([info["fit_rows"], info["dev_rows"]])
        mol_ego: list[list[tuple]] = []
        for rid in ids.tolist():
            g = S.graph_at(raw, pos[int(rid)])
            mol_ego.append([ego_signature(g, a) for a in range(g.n)])
        vocab = {e: i for i, e in enumerate(sorted(
            {e for g in range(n_fit) for e in mol_ego[g]}))}
        rows, cols, vals = [], [], []
        for g in range(len(mol_ego)):
            counts: dict[int, int] = defaultdict(int)
            oov = 0
            for e in mol_ego[g]:
                j = vocab.get(e)
                if j is None:
                    oov += 1
                else:
                    counts[j] += 1
            for j, c in counts.items():
                rows.append(g)
                cols.append(j)
                vals.append(c)
            rows.append(g)
            cols.append(len(vocab))
            vals.append(oov)
        mat = sp.csr_matrix((vals, (rows, cols)), shape=(len(mol_ego), len(vocab) + 1))
        return mat[:n_fit], mat[n_fit:], ["hist_ego", "oov"]
    raise KeyError(kind)


def _standardise(x_fit: sp.csr_matrix, x_dev: sp.csr_matrix):
    mu = np.asarray(x_fit.mean(axis=0)).ravel()
    sd = np.asarray(x_fit.multiply(x_fit).mean(axis=0)).ravel() - mu * mu
    sd = np.sqrt(np.maximum(sd, 0.0))
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (sp.csr_matrix((x_fit - mu) / sd), sp.csr_matrix((x_dev - mu) / sd))


def kernel_baselines(splits: Sequence[str] = ("D0",)) -> dict[str, Any]:
    out: dict[str, Any] = {"kernels": {}, "lambdas": list(C.RIDGE_LAMBDAS),
                           "test_accessed": False}
    for split in splits:
        info = C.load_split(split)
        y_raw = np.load(C.DATA / split / "CORE_x.npz", allow_pickle=False)["y_raw"]
        data = RD.load_split(split, "CORE", "raw")
        n_fit = int(data.fit_index.size)
        y_fit = y_raw[:n_fit].astype(np.float64)
        y_dev = y_raw[n_fit:].astype(np.float64)
        y_mean = float(y_fit.mean())
        y_c = y_fit - y_mean
        out["kernels"][split] = {}
        for rep in ("BAG", "HIST-X", "HIST-EGO"):
            t = time.perf_counter()
            xf, xd, names = _features(split, rep)
            xf, xd = _standardise(xf, xd)
            kff = (xf @ xf.T).toarray()
            kdf = (xd @ xf.T).toarray()
            sq_f = np.diag(kff).copy()
            d2 = np.maximum(sq_f[:, None] + sq_f[None, :] - 2 * kff, 0.0)
            pos = d2[d2 > 0]
            sigma = float(np.median(pos)) if pos.size else 1.0
            sigma = max(sigma, 1e-6)
            kff_rbf = np.exp(-d2 / (2 * sigma))
            # dev-fit squared distances without forming a dense dev-dev Gram
            sq_d = (xd.multiply(xd)).sum(axis=1).A1
            d2_devfit = np.maximum(sq_d[:, None] + sq_f[None, :] - 2 * kdf, 0.0)
            kdf_rbf = np.exp(-d2_devfit / (2 * sigma))
            entries = []
            for lam in C.RIDGE_LAMBDAS:
                for kernel, kff_k, kdf_k in (("linear", kff, kdf),
                                             ("rbf", kff_rbf, kdf_rbf)):
                    a = np.linalg.solve(kff_k + lam * np.eye(n_fit), y_c)
                    pred = kdf_k @ a + y_mean
                    rmse = float(np.sqrt(np.mean((pred - y_dev) ** 2)))
                    mae = float(np.mean(np.abs(pred - y_dev)))
                    entries.append({"lambda": float(lam), "kernel": kernel,
                                    "dev_rmse_raw": rmse, "dev_mae_raw": mae})
            best = min(entries, key=lambda e: e["dev_rmse_raw"])
            out["kernels"][split][rep] = {
                "n_features": int(xf.shape[1]),
                "rbf_sigma": sigma,
                "grid": entries,
                "best": best,
                "seconds": time.perf_counter() - t,
                "feature_names": names[:4],
            }
            C.log(f"{split}/{rep}: best {best['kernel']} λ={best['lambda']} "
                  f"dev {best['dev_rmse_raw']:.6f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True,
                        choices=["support", "perm", "kernels", "all"])
    parser.add_argument("--splits", default="D0")
    args = parser.parse_args()
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    if args.task in ("support", "all"):
        for s in splits:
            t = time.perf_counter()
            out = support_audit(s)
            C.write_json(C.ANALYSIS / f"p0_support_{s}.json", out)
            C.log(f"{s} support audit done in {time.perf_counter() - t:.1f}s")
    if args.task in ("perm", "all"):
        for s in splits:
            t = time.perf_counter()
            out = perm_audit(s)
            C.write_json(C.ANALYSIS / f"p0_perm_{s}.json", out)
            C.log(f"{s} perm audit: all_pass={out['all_pass']} "
                  f"median_rel={out['cooccurrence_median_relative_change']:.3f} "
                  f"({time.perf_counter() - t:.1f}s)")
    if args.task in ("kernels", "all"):
        out = kernel_baselines(splits)
        C.write_json(C.ANALYSIS / f"p0_kernels_{'_'.join(splits)}.json", out)


if __name__ == "__main__":
    main()
