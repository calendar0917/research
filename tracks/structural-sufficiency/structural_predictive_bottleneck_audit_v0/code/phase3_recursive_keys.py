"""Phase 3 — discrete recursive computation identity vs shared continuous computation.

Builds the recursive edge-attribute-aware computation key

    c_v^0 = tuple(atom_attrs_v)
    c_v^l = (c_v^{l-1}, sorted multiset[(bond_attrs_uv, c_u^{l-1}) for u in N(v)])

with exact tuple interning (no short hashes), then runs five audits:

3.1 computational sufficiency of the key for the frozen GINE state
3.2 exact reconstruction of the frozen pooled state from key-mean states
3.3 D_fit-only dictionary coverage per layer (seen / rare / unseen mass)
3.4 frozen state-table substitution at l=5 (original head) and l=2 (prefix reader)
3.5 discrete recursive-key count reader (sparse ridge / linear kernel)

The keys are recursive *computation dependencies*.  Different graphs can share a
key, so a key is not a rooted induced-subgraph identity and never is described as one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C
import spba_train as T

MAX_LAYER = 5
KEY_CACHE = C.DATA / "recursive_keys.npz"
RARE_MAX_SCAFFOLDS = 5


# ---------------------------------------------------------------------------
# key construction
# ---------------------------------------------------------------------------


def build_keys(rows: np.ndarray, n_layers: int = MAX_LAYER) -> dict[str, Any]:
    lip = C.lipo()
    n_atoms = lip.n_atoms.astype(np.int64)
    off = np.zeros(lip.n + 1, np.int64)
    np.cumsum(n_atoms, out=off[1:])
    rows = np.asarray(rows, np.int64)
    total = int(sum(n_atoms[r] for r in rows))
    node_row = np.repeat(rows, n_atoms[rows])
    node_local = np.concatenate([np.arange(n_atoms[r]) for r in rows])
    node_ptr = np.zeros(rows.size + 1, np.int64)
    np.cumsum(n_atoms[rows], out=node_ptr[1:])

    ids = np.zeros((n_layers + 1, total), np.int64)
    parent = [None] + [np.zeros(0, np.int64) for _ in range(n_layers)]
    key_repr: list[list[Any]] = [[] for _ in range(n_layers + 1)]
    interner: list[dict[Any, int]] = [dict() for _ in range(n_layers + 1)]
    atom_feat = lip.atom_feat
    bond_attr = lip.bond_attr
    for m, r in enumerate(rows.tolist()):
        a0, a1 = int(off[r]), int(off[r + 1])
        af = np.asarray(atom_feat[a0:a1], np.int64)
        b0, b1 = int(lip.bond_offsets[r]), int(lip.bond_offsets[r + 1])
        bu = np.asarray(lip.bond_u[b0:b1], np.int64)
        bv = np.asarray(lip.bond_v[b0:b1], np.int64)
        ba = np.asarray(bond_attr[b0:b1], np.int64)
        n = a1 - a0
        adj: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in range(n)]
        for e in range(bu.size):
            u, v = int(bu[e]), int(bv[e])
            t = tuple(int(x) for x in ba[e])
            adj[u].append((v, t))
            adj[v].append((u, t))
        base = int(node_ptr[m])
        prev = [None] * n
        for v in range(n):
            k = tuple(int(x) for x in af[v])
            d = interner[0]
            j = d.get(k)
            if j is None:
                j = len(key_repr[0])
                d[k] = j
                key_repr[0].append(k)
            ids[0, base + v] = j
            prev[v] = j
        for l in range(1, n_layers + 1):
            d = interner[l]
            par = parent[l]
            if par.size == 0:
                par = np.zeros(len(key_repr[l]), np.int64)
            cur = [None] * n
            for v in range(n):
                nbrs = tuple(sorted((t + (prev[u],)) for (u, t) in adj[v]))
                k = (prev[v], nbrs)
                j = d.get(k)
                if j is None:
                    j = len(key_repr[l])
                    d[k] = j
                    key_repr[l].append(k)
                    par = np.append(par, prev[v])
                ids[l, base + v] = j
                cur[v] = j
            prev = cur
            parent[l] = par
    return {"rows": rows, "ids": ids, "parent": parent,
            "n_keys": [len(x) for x in key_repr],
            "node_ptr": node_ptr, "node_row": node_row,
            "node_local": node_local}


def save_keys(k: dict[str, Any]) -> None:
    C.DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(KEY_CACHE, rows=k["rows"], ids=k["ids"],
                        **{f"parent{l}": (k["parent"][l] if k["parent"][l] is not None
                                          else np.zeros(0, np.int64))
                           for l in range(1, MAX_LAYER + 1)},
                        node_ptr=k["node_ptr"], node_row=k["node_row"],
                        node_local=k["node_local"],
                        n_keys=np.asarray(k["n_keys"]))


# ---------------------------------------------------------------------------
# 3.1 computational sufficiency
# ---------------------------------------------------------------------------


def sufficiency(ids: np.ndarray, h: np.ndarray, node_row: np.ndarray,
                scaf: np.ndarray, rowset: dict[str, np.ndarray]) -> dict[str, Any]:
    key = ids
    uniq, inv = np.unique(key, return_inverse=True)
    K = uniq.size
    n = key.size
    cnt = np.bincount(inv, minlength=K).astype(np.float64)
    mean = np.zeros((K, h.shape[1]))
    for c in range(h.shape[1]):
        mean[:, c] = np.bincount(inv, weights=h[:, c], minlength=K) / np.maximum(cnt, 1)
    dev = h - mean[inv]
    dev_abs = np.abs(dev).max(axis=1)
    out = {
        "n_nodes": int(n), "n_unique_keys": int(K),
        "key_fragmentation": float(K / max(1, n)),
        "within_key_variance_mean": float(np.mean(dev ** 2)),
        "within_key_rmse_node": float(np.sqrt(np.mean(dev ** 2))),
        "state_rms": float(np.sqrt(np.mean(h ** 2))),
        "max_within_key_deviation": float(dev_abs.max()),
        "p99_within_key_deviation": float(np.quantile(dev_abs, 0.99)),
        "median_within_key_deviation": float(np.median(dev_abs)),
        "n_singleton_keys": int((cnt == 1).sum()),
    }
    # cross-molecule consistency: same key, different molecule -> state spread
    key_of_node = key
    mol_of_node = node_row
    order = np.lexsort((mol_of_node, key_of_node))
    k_sorted = key_of_node[order]
    m_sorted = mol_of_node[order]
    same_key_diff_mol = (k_sorted[1:] == k_sorted[:-1]) & (m_sorted[1:] != m_sorted[:-1])
    d2 = np.linalg.norm(h[order][1:] - h[order][:-1], axis=1)
    out["cross_molecule_pair_deviation_mean"] = (
        float(d2[same_key_diff_mol].mean()) if same_key_diff_mol.any() else 0.0)
    out["cross_molecule_pair_deviation_max"] = (
        float(d2[same_key_diff_mol].max()) if same_key_diff_mol.any() else 0.0)
    out["n_cross_molecule_pairs"] = int(same_key_diff_mol.sum())
    # per-split key support
    for s in ("fit", "check", "train", "valid"):
        mask = np.isin(node_row, rowset[s])
        out[f"{s}_nodes"] = int(mask.sum())
        out[f"{s}_unique_keys"] = int(np.unique(key[mask]).size)
    # scaffold support and molecule support of keys (whole allowed set)
    pairs = np.unique(np.stack([key, node_row], axis=1), axis=0)
    mol_per_key = np.bincount(pairs[:, 0], minlength=K).astype(np.int64)
    out["molecule_support_median"] = float(np.median(mol_per_key))
    out["molecule_support_q90"] = float(np.quantile(mol_per_key, 0.9))
    return out


# ---------------------------------------------------------------------------
# 3.4 frozen state table substitution
# ---------------------------------------------------------------------------


def conditional_fallback(h: np.ndarray, ids_by_layer: np.ndarray, parents: list,
                         node_row: np.ndarray, fit_rows: np.ndarray,
                         layer: int) -> tuple[np.ndarray, dict[str, Any]]:
    """KEY-MEAN / KEY-PARENT substitution at one layer."""
    ids = ids_by_layer[layer]
    n = ids.size
    fit_mask = np.isin(node_row, fit_rows)
    fit_ids = ids[fit_mask]
    fit_h = h[fit_mask]
    uniq, inv = np.unique(fit_ids, return_inverse=True)
    K = uniq.size
    cnt = np.bincount(inv, minlength=K).astype(np.float64)
    table = np.zeros((K, h.shape[1]))
    for c in range(h.shape[1]):
        table[:, c] = np.bincount(inv, weights=fit_h[:, c], minlength=K) / np.maximum(cnt, 1)
    glob = fit_h.mean(axis=0)
    remap = np.full(int(ids.max()) + 1 if ids.size else 1, -1, np.int64)
    remap[uniq] = np.arange(K)
    seen_pos = remap[ids]
    seen = seen_pos >= 0
    key_mean = np.where(seen[:, None], table[np.maximum(seen_pos, 0)], glob[None, :])

    # ancestor ids of every node at every shallower layer
    anc = [None] * (layer + 1)
    anc[layer] = ids
    for j in range(layer - 1, -1, -1):
        anc[j] = parents[j + 1][anc[j + 1]]
    # for each j: conditional mean of h_layer given the node's j-level key
    chain_means = []
    for j in range(layer):
        fid = anc[j][fit_mask]
        u, iv = np.unique(fid, return_inverse=True)
        cc = np.bincount(iv, minlength=u.size).astype(np.float64)
        m = np.zeros((u.size, h.shape[1]))
        for c in range(h.shape[1]):
            m[:, c] = np.bincount(iv, weights=fit_h[:, c], minlength=u.size) / np.maximum(cc, 1)
        r = np.full(int(anc[j].max()) + 1 if anc[j].size else 1, -1, np.int64)
        r[u] = np.arange(u.size)
        chain_means.append((r, m))
    parent_state = glob[None, :].repeat(n, axis=0)
    resolved = np.zeros(n, bool)
    for j in range(layer - 1, -1, -1):
        r, m = chain_means[j]
        pos = r[np.clip(anc[j], 0, r.size - 1)] if r.size else np.full(n, -1)
        ok = (pos >= 0) & (~resolved)
        if ok.any():
            parent_state[ok] = m[pos[ok]]
            resolved |= ok
    key_parent = np.where(seen[:, None], table[np.maximum(seen_pos, 0)], parent_state)
    return {"key_mean": key_mean, "key_parent": key_parent,
            "seen": seen, "global_mean": glob}


def head_forward(model, g: np.ndarray) -> np.ndarray:
    """Raw label units (the head itself predicts the D_fit-standardised target)."""
    import torch

    mu, sd = C.target_scaler()
    with torch.no_grad():
        return (model.head(torch.from_numpy(np.asarray(g, np.float32))).view(-1).numpy()
                * sd + mu)


def prefix_predict(layer: int, g: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn as nn

    blob = torch.load(C.DATA / f"prefix_g{layer}_head.pt", map_location="cpu",
                      weights_only=False)
    head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    head.load_state_dict(blob["state_dict"])
    head.eval()
    mu = float(np.load(C.DATA / "prefix_scaler.npz")["mean"])
    sd = float(np.load(C.DATA / "prefix_scaler.npz")["std"])
    with torch.no_grad():
        return (head(torch.from_numpy(np.asarray(g, np.float32))).view(-1).numpy()
                * sd + mu)


# ---------------------------------------------------------------------------
# 3.5 discrete count reader
# ---------------------------------------------------------------------------


def key_counts(mat_ids: np.ndarray, node_row: np.ndarray, rows: np.ndarray,
               n_atoms: np.ndarray, fit_rows: np.ndarray):
    """Sparse molecule x key count matrix; columns are D_fit-seen keys only."""
    fit_keys = set(np.unique(mat_ids[np.isin(node_row, fit_rows)]).tolist())
    keep = np.isin(mat_ids, np.asarray(sorted(fit_keys), np.int64))
    r = node_row[keep]
    k = mat_ids[keep]
    pos = {int(x): i for i, x in enumerate(rows.tolist())}
    ri = np.array([pos[int(x)] for x in r], np.int64)
    uk, kj = np.unique(k, return_inverse=True)
    M = sp.coo_matrix((np.ones(kj.size), (ri, kj)),
                      shape=(rows.size, uk.size)).tocsr()
    M.sum_duplicates()
    scale = np.sqrt(np.maximum(n_atoms[rows].astype(np.float64), 1.0))
    M = sp.diags(1.0 / scale) @ M
    return M.astype(np.float64), uk


def evaluate_bag(name: str, K: np.ndarray, y_rows: np.ndarray, rows: np.ndarray,
                 fit: np.ndarray, fold: np.ndarray, grid: list[int],
                 info: dict[str, Any]) -> dict[str, Any]:
    pos = {int(r): i for i, r in enumerate(rows.tolist())}
    fi = np.array([pos[int(r)] for r in fit])
    Kf = K[np.ix_(fi, fi)]
    best = None
    cv_all = {}
    for dof in grid:
        oof = np.full(fit.size, np.nan)
        for k in range(3):
            tr = fold != k
            te = fold == k
            m = C.KernelRidgeK(Kf[np.ix_(tr, tr)], y_rows[fi][tr], dof)
            oof[te] = m.predict(Kf[np.ix_(te, tr)])
        cv = C.rmse(y_rows[fi], oof)
        cv_all[str(dof)] = cv
        if best is None or cv < best[1]:
            best = (dof, cv)
    dof, cv = best
    m = C.KernelRidgeK(Kf, y_rows[fi], dof)
    out = {"bag": name, "selected_dof": int(dof), "cv_rmse": float(cv),
           "actual_dof": float(m.dof), "cv_all": cv_all, **info}
    for s in ("fit", "check", "train", "valid"):
        idx = C.rows()[s]
        ei = np.array([pos[int(r)] for r in idx])
        Ke = K[np.ix_(ei, fi)]
        p = m.predict(Ke)
        out[f"{s}_rmse"] = C.rmse(y_rows[ei], p)
        out[f"{s}_mae"] = C.mae(y_rows[ei], p)
        out[f"{s}_pred"] = p
    return out


def main() -> None:
    rows = T.allowed_rows()
    rowset = C.rows()
    fit = rowset["fit"]
    fold = C.fit_folds()
    y = C.labels()
    scaf = C.scaffolds()

    # ---- keys -------------------------------------------------------------
    if KEY_CACHE.is_file():
        z = np.load(KEY_CACHE, allow_pickle=False)
        keys = {"rows": z["rows"], "ids": z["ids"],
                "parent": [None] + [z[f"parent{l}"] for l in range(1, MAX_LAYER + 1)],
                "node_ptr": z["node_ptr"], "node_row": z["node_row"],
                "node_local": z["node_local"],
                "n_keys": z["n_keys"].tolist()}
    else:
        keys = build_keys(rows)
        save_keys(keys)
    ids = keys["ids"]
    node_row = keys["node_row"]
    node_ptr = keys["node_ptr"]

    # ---- hidden states ----------------------------------------------------
    z = np.load(C.DATA / "gine_layers_L5.npz")
    h = [z[f"h{l}"] for l in range(6)]
    g = [z[f"g{l}"] for l in range(6)]
    if not np.array_equal(z["rows"], rows):
        raise ValueError("layer-state cache row order differs from the allowed rows")

    # ---- 3.1 sufficiency --------------------------------------------------
    suff = {}
    for l in range(6):
        suff[f"layer{l}"] = sufficiency(ids[l], h[l], node_row, scaf, rowset)
        print(f"[phase3] l{l} keys={suff[f'layer{l}']['n_unique_keys']} "
              f"within_key_rmse={suff[f'layer{l}']['within_key_rmse_node']:.2e}", flush=True)

    # ---- 3.2 exact reconstruction ----------------------------------------
    recon = {}
    for l in range(6):
        u, inv = np.unique(ids[l], return_inverse=True)
        K = u.size
        cnt = np.bincount(inv, minlength=K).astype(np.float64)
        mean = np.zeros((K, 128))
        for c in range(128):
            mean[:, c] = np.bincount(inv, weights=h[l][:, c], minlength=K) / np.maximum(cnt, 1)
        rec = np.zeros((rows.size, 128))
        for m in range(rows.size):
            sl = slice(int(node_ptr[m]), int(node_ptr[m + 1]))
            rec[m] = mean[inv[sl]].mean(axis=0)
        recon[f"layer{l}"] = {
            "g_reconstruction_max_abs_diff": float(np.abs(rec - g[l]).max()),
            "g_reconstruction_rel_l2": float(np.linalg.norm(rec - g[l]) /
                                             max(1e-12, np.linalg.norm(g[l]))),
            "n_keys": int(K),
            "note": "identity check of the key-mean trace; not a prediction capability",
        }

    # ---- 3.3 D_fit-only dictionary coverage ------------------------------
    fit_mask = np.isin(node_row, fit)
    fit_scaf = scaf[fit]
    scaf_of_node = scaf[node_row]
    coverage = {}
    n_atoms = C.lipo().n_atoms.astype(np.int64)
    for l in range(6):
        key_fit = np.unique(ids[l][fit_mask])
        key_fit_set = set(key_fit.tolist())
        # scaffold support per key, D_fit only
        fm = fit_mask
        kk = ids[l][fm]
        ss = scaf_of_node[fm]
        # exact scaffold support via dict of sets (bounded by the fit node count)
        sup: dict[int, set] = {}
        for kv, sv in zip(kk.tolist(), ss.tolist()):
            sup.setdefault(int(kv), set()).add(sv)
        rare = {kv for kv, s in sup.items() if len(s) <= RARE_MAX_SCAFFOLDS}
        # per-molecule masses
        mol_seen, mol_unseen, mol_rare, mol_total = [], [], [], []
        for m in range(rows.size):
            sl = slice(int(node_ptr[m]), int(node_ptr[m + 1]))
            kk_m = ids[l][sl]
            tot = kk_m.size
            ns = sum(1 for x in kk_m.tolist() if int(x) in key_fit_set)
            nr = sum(1 for x in kk_m.tolist() if int(x) in rare)
            mol_total.append(tot)
            mol_seen.append(ns / tot)
            mol_unseen.append(1.0 - ns / tot)
            mol_rare.append(nr / tot)
        # node-weighted (not molecule-mean) coverage: the quantity a node-level
        # table reader actually experiences on held-out data
        nat_m = n_atoms[rows].astype(np.float64)
        seen_mass = float(np.sum(nat_m * np.asarray(mol_seen)) / np.sum(nat_m))
        coverage[f"layer{l}"] = {
            "n_keys_df_it": int(len(key_fit_set)),
            "n_keys_allowed": int(np.unique(ids[l]).size),
            "seen_node_mass": seen_mass,
            "unseen_node_mass": float(1.0 - seen_mass),
            "rare_node_mass": float(np.sum(nat_m * np.asarray(mol_rare)) / np.sum(nat_m)),
            "molecule_mean_unseen_mass": float(np.mean(mol_unseen)),
            "molecule_support_median": float(np.median([len(sup.get(int(k), ())) for k in key_fit])),
            "scaffold_support_median": float(np.median([len(s) for s in sup.values()])),
            "n_rare_keys": int(len(rare)),
            "n_keys_with_1_scaffold": int(sum(1 for s in sup.values() if len(s) == 1)),
            "molecules_with_any_unseen": int(np.sum(np.asarray(mol_unseen) > 0)),
            "per_split_unseen_mass": {
                s: float(np.mean([
                    float(1.0 - np.isin(ids[l][int(node_ptr[m]):int(node_ptr[m + 1])],
                                        key_fit).mean())
                    for m in np.nonzero(np.isin(rows, rowset[s]))[0]]))
                for s in ("fit", "check", "train", "valid")},
        }
        coverage[f"layer{l}"]["molecule_unseen_mass"] = mol_unseen

    # ---- 3.4 state-table substitution ------------------------------------
    import torch
    import spba_train as TT

    garm = TT.GineArm(5, C.gine_graphs(), rows)
    blob = torch.load(C.REPO / C.report_json("P-GINE5")["checkpoint"],
                      map_location="cpu", weights_only=False)
    garm.model.load_state_dict(blob["state_dict"])
    garm.model.eval()

    np.savez_compressed(C.DATA / "prefix_scaler.npz",
                        mean=np.asarray(float(y[fit].mean())),
                        std=np.asarray(float(y[fit].std())))
    base5 = head_forward(garm.model, g[5])
    fallback_rows = []
    fallback_out = {}
    for layer in (5, 2):
        tab = conditional_fallback(h[layer], ids, keys["parent"], node_row, fit, layer)
        for mode in ("key_mean", "key_parent"):
            st = tab[mode]
            gm = np.zeros((rows.size, 128))
            for m in range(rows.size):
                sl = slice(int(node_ptr[m]), int(node_ptr[m + 1]))
                gm[m] = st[sl].mean(axis=0)
            pred = (prefix_predict(layer, gm) if layer == 2
                    else head_forward(garm.model, gm))
            base = (prefix_predict(layer, g[layer]) if layer == 2
                    else head_forward(garm.model, g[layer]))
            rec = {
                "layer": layer, "fallback": mode,
                "node_state_rmse": float(np.sqrt(np.mean((st - h[layer]) ** 2))),
                "graph_state_rmse": float(np.sqrt(np.mean((gm - g[layer]) ** 2))),
                "pred_rms_change": float(np.sqrt(np.mean((pred - base) ** 2))),
                "seen_node_fraction": float(tab["seen"].mean()),
            }
            for s in ("fit", "check", "train", "valid"):
                idx = np.array([{int(r): i for i, r in enumerate(rows.tolist())}[int(r)]
                                for r in C.rows()[s]])
                rec[f"{s}_rmse"] = C.rmse(y[C.rows()[s]], pred[idx])
                rec[f"{s}_rmse_change"] = rec[f"{s}_rmse"] - C.rmse(
                    y[C.rows()[s]], base[idx])
            fallback_out[f"layer{layer}_{mode}"] = rec
            fallback_rows.append(rec)
            print(f"[phase3] fallback l{layer} {mode} check={rec['check_rmse']:.4f} "
                  f"(change {rec['check_rmse_change']:+.4f})", flush=True)

    # OOV-mass grouping at l=5
    unseen5 = np.asarray(coverage["layer5"]["molecule_unseen_mass"])
    chk = np.array([{int(r): i for i, r in enumerate(rows.tolist())}[int(r)]
                    for r in rowset["check"]])
    tab5 = conditional_fallback(h[5], ids, keys["parent"], node_row, fit, 5)
    gm5 = np.zeros((rows.size, 128))
    for m in range(rows.size):
        sl = slice(int(node_ptr[m]), int(node_ptr[m + 1]))
        gm5[m] = tab5["key_mean"][sl].mean(axis=0)
    p_fb = head_forward(garm.model, gm5)
    zero = unseen5[chk] == 0
    groups = {"zero_unseen": zero, "non_zero_unseen": ~zero}
    oov_group = {}
    for name, msk in groups.items():
        if msk.sum() == 0:
            continue
        oov_group[name] = {
            "n": int(msk.sum()),
            "base_rmse": C.rmse(y[rowset["check"]][msk], base5[chk][msk]),
            "key_mean_rmse": C.rmse(y[rowset["check"]][msk], p_fb[chk][msk]),
        }
    nz = unseen5[chk][~zero]
    if nz.size >= 20:
        thr = float(np.median(nz))
        hi = np.zeros(rows.size, bool)
        hi[chk] = unseen5[chk] >= thr
        oov_group["high_unseen_median_split"] = {
            "n": int(hi.sum()), "threshold": thr,
            "base_rmse": C.rmse(y[rowset["check"]][hi[chk]], base5[chk][hi[chk]]),
            "key_mean_rmse": C.rmse(y[rowset["check"]][hi[chk]], p_fb[chk][hi[chk]]),
        }

    C.write_json(C.ANALYSIS / "recursive_key_support.json",
                 {"sufficiency": suff, "coverage": {
                     k: {kk: vv for kk, vv in v.items() if kk != "molecule_unseen_mass"}
                     for k, v in coverage.items()},
                  "n_keys_per_layer": keys["n_keys"],
                  "rare_scaffold_threshold": RARE_MAX_SCAFFOLDS,
                  "definition": ("edge-attribute-aware recursive computation dependency; "
                                 "NOT a complete rooted induced-subgraph identity"),
                  "node_row_sha256": C.array_sha256(node_row),
                  "ids_sha256": C.array_sha256(ids)})
    C.write_json(C.ANALYSIS / "key_state_reconstruction.json",
                 {"reconstruction": recon,
                  "note": ("the D_fit-only dictionary coverage is reported separately; "
                           "this reconstruction uses the full allowed-row dictionary and "
                           "is therefore a trace check, not a generalisation claim")})
    C.write_csv(C.ANALYSIS / "key_fallback_metrics.csv", fallback_rows)
    np.savez_compressed(C.DATA / "molecule_unseen_mass.npz",
                        **{f"layer{l}": np.asarray(coverage[f"layer{l}"]["molecule_unseen_mass"])
                           for l in range(6)},
                        rows=rows)

    # ---- 3.5 discrete count reader ---------------------------------------
    full_counts, meta = C.count_design_norm()
    Xfull = sp.csr_matrix(full_counts[rows][:, 2:])   # allowed rows only
    fit_pos = np.array([{int(r): i for i, r in enumerate(rows.tolist())}[int(r)]
                        for r in fit], np.int64)
    bags: dict[str, Any] = {}

    Kf, _ = C.sparse_center_kernel(Xfull, fit_pos)
    tr = float(np.trace(Kf[np.ix_(fit_pos, fit_pos)]) / fit.size)
    bags["FULL+COARSE"] = (Kf / tr, {"n_columns": int(Xfull.shape[1]),
                                     "kernel_trace": tr,
                                     "rank_upper_bound": int(min(Xfull.shape))})

    layer_kernels = {}
    layer_meta = {}
    for l in range(6):
        M, uk = key_counts(ids[l], node_row, rows, n_atoms, fit)
        layer_meta[l] = {"n_columns": int(M.shape[1]),
                         "nnz": int(M.nnz),
                         "density": float(M.nnz / (M.shape[0] * M.shape[1]))}
        Kl, mu = C.sparse_center_kernel(M, fit_pos)
        t = float(np.trace(Kl[np.ix_(fit_pos, fit_pos)]) / fit.size)
        layer_kernels[l] = Kl / t
        layer_meta[l]["kernel_trace"] = t
        bags[f"recursive_key_l{l}"] = (layer_kernels[l],
                                       {"n_columns": layer_meta[l]["n_columns"],
                                        "kernel_trace": t,
                                        "rank_upper_bound": int(min(M.shape))})
        print(f"[phase3] bag l{l} cols={M.shape[1]} nnz={M.nnz}", flush=True)
    for name, layers in (("recursive_key_l0_2", [0, 1, 2]),
                         ("recursive_key_l0_5", [0, 1, 2, 3, 4, 5])):
        bags[name] = (sum(layer_kernels[l] for l in layers) / len(layers),
                      {"n_columns": int(sum(layer_meta[l]["n_columns"] for l in layers)),
                       "equal_weight_layers": layers,
                       "kernel_trace": float(np.mean([layer_meta[l]["kernel_trace"]
                                                      for l in layers]))})

    grid = [int(x) for x in C.read_json(C.CONFIGS / "frozen.json")["ridge_df_grid"]]
    bag_rows = []
    cv_log: dict[str, Any] = {}
    for name, (K, info) in bags.items():
        r = evaluate_bag(name, K, y[rows], rows, fit, fold, grid, info)
        cv_log[name] = r["cv_all"]
        bag_rows.append({k: v for k, v in r.items() if not k.endswith("_pred") and k != "cv_all"})
        np.savez_compressed(C.DATA / f"bag_{name}.npz",
                            **{f"{s}_pred": r[f"{s}_pred"] for s in
                               ("fit", "check", "train", "valid")},
                            selected_dof=np.asarray(r["selected_dof"]))
        print(f"[phase3] bag {name} dof={r['selected_dof']} "
              f"check={r['check_rmse']:.4f} valid={r['valid_rmse']:.4f}", flush=True)
    C.write_csv(C.ANALYSIS / "recursive_key_count_reader.csv", bag_rows)
    C.write_json(C.DATA / "recursive_key_reader_bags.json",
                 {"bags": {k: v[1] for k, v in bags.items()},
                  "cv": cv_log})
    C.write_json(C.ANALYSIS / "key_fallback_metrics.json",
                 {"fallbacks": fallback_out, "oov_grouping": oov_group,
                  "best_epoch": C.report_json("P-GINE5").get("best_epoch")})
    print("[phase3] done")


if __name__ == "__main__":
    main()
