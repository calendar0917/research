"""CPU structural feasibility build for the crossed-supervision round.

Everything in this module is **structure-only**.  No property label is read,
printed or used: the only label-valued object loaded is the official-train label
vector, and it is immediately hashed for asset identity and then dropped.

The module implements, literally:

1. asset identity verification (keys, support sets, v0 partial cache, labels,
   SSL checkpoint);
2. the candidate radius-2 keys and the fixed 40-pair search with
   ``default_rng(20261201 + attempt)``;
3. the query sets ``Q_A``/``Q_B``/``Q_background`` and the training candidate
   pool ``U``;
4. the group-specific partial support, the contrast score and the 650-molecule
   donor pools;
5. the symmetric 451-pair donor matching;
6. every CPU gate of PROTOCOL §7 (9.1-9.4), recorded for every attempt.

Only the first attempt that passes **all** gates is exported.  If none passes
(or the 15-minute budget is exhausted) the verdict is
``CROSSED_INTERVENTION_INFEASIBLE`` and no training data is written.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

import cst_common as C


# ---------------------------------------------------------------------------
# asset verification
# ---------------------------------------------------------------------------


class Checker:
    def __init__(self) -> None:
        self.checks: dict[str, Any] = {}

    def add(self, name: str, ok: bool, **detail: Any) -> bool:
        self.checks[name] = {"pass": bool(ok), **detail}
        return bool(ok)

    def require(self, name: str, ok: bool, **detail: Any) -> None:
        if not self.add(name, ok, **detail):
            raise RuntimeError(f"asset check failed: {name} {detail}")

    @property
    def all_pass(self) -> bool:
        return all(v["pass"] for v in self.checks.values())

    def failed(self) -> list[str]:
        return [k for k, v in self.checks.items() if not v["pass"]]


def verify_assets(graph: Mapping[str, Any], labels: np.ndarray,
                  verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    ch = Checker()
    for name, path, expected in (
        ("keys_npz", C.KEYS_NPZ, C.EXPECTED["keys_npz_sha256"]),
        ("support_sets_npz", C.SUPPORT_SETS_NPZ, C.EXPECTED["support_sets_sha256"]),
        ("support_manifest", C.SUPPORT_MANIFEST, C.EXPECTED["support_manifest_sha256"]),
        ("v0_partial_envs", C.V0_PARTIAL_ENVS, C.EXPECTED["partial_envs_sha256"]),
        ("ssl_encoder", C.AC.P3_SSL_S0, C.EXPECTED["ssl_encoder_sha256"]),
    ):
        got = C.sha256_file(path)
        ch.require(f"sha256_{name}", got == expected, got=got, expected=expected,
                   path=C.repo_rel(path))

    ch.require("train_labels_sha256", C.sha256_array(labels) == C.EXPECTED["train_labels_sha256"],
               got=C.sha256_array(labels), expected=C.EXPECTED["train_labels_sha256"])
    del labels
    gc.collect()

    keys = C.load_keys()
    sup, manifest = C.load_support()
    committed = C.json_load(C.SUPPORT_MANIFEST)
    cache_copy = C.json_load(C.SUPPORT_MANIFEST_CACHE)
    strip = lambda d: {k: v for k, v in d.items() if k != "npz"}
    ch.require("support_manifest_copies_identical", strip(cache_copy) == strip(committed),
               note="cache copy differs only by its host-specific npz path")
    ch.require("support_manifest_npz_sha256", manifest["npz_sha256"] == C.sha256_file(C.SUPPORT_SETS_NPZ),
               manifest=manifest["npz_sha256"], file=C.sha256_file(C.SUPPORT_SETS_NPZ))
    ch.require("keys_slices", int(keys["mol_k2_off"].size) == 11001
               and int(keys["n_atoms_per_mol"].size) == 11000
               and int(graph["atom_ptr"][-1]) == C.EXPECTED["n_atoms_train"],
               n_mol_off=int(keys["mol_k2_off"].size))

    H_old = np.asarray(sup["target_keys"], dtype=np.int64)
    U_old = np.asarray(sup["fit_minus"], dtype=np.int64)
    fit_plus = np.asarray(sup["fit_plus"], dtype=np.int64)
    q_target = np.asarray(sup["q_target"], dtype=np.int64)
    q_background = np.asarray(sup["q_background"], dtype=np.int64)
    monitor = np.asarray(sup["monitor"], dtype=np.int64)
    ch.require("historical_sizes",
               H_old.size == C.N_H_OLD and U_old.size == C.N_U_OLD
               and fit_plus.size == C.N_U_OLD and q_target.size == 350
               and q_background.size == 650 and monitor.size == C.N_MONITOR,
               H_old=int(H_old.size), U_old=int(U_old.size), q_target=int(q_target.size),
               q_background=int(q_background.size), monitor=int(monitor.size))
    forbidden = np.concatenate([q_target, q_background, monitor])
    ch.require("u_old_disjoint_from_q_m", np.intersect1d(U_old, forbidden).size == 0,
               overlap=int(np.intersect1d(U_old, forbidden).size))
    ch.require("fit_plus_disjoint_from_q_m", np.intersect1d(fit_plus, forbidden).size == 0)
    ch.require("manifest_sizes",
               all(int(manifest["sizes"][k]) == v for k, v in
                   {"H": 801, "Q_target": 350, "Q_background": 650, "M": 1000,
                    "B": 7098, "F_plus": 7549, "F_minus": 7549}.items()))

    # H_old support from the frozen molecule key sets, independent of the manifest
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    df2 = np.zeros(int(keys["n_key2"]), dtype=np.int64)
    for m in range(C.EXPECTED["n_train"]):
        df2[mol2[off2[m]:off2[m + 1]]] += 1
    manifest_df = manifest["key_support_train"]
    ch.require("h_old_support_matches_manifest",
               all(int(df2[int(h)]) == int(manifest_df[str(int(h))]) for h in H_old.tolist()),
               n_keys=len(H_old))
    ch.require("u_old_zero_h_old_support",
               not any(set(mol2[off2[m]:off2[m + 1]].tolist()) & set(H_old.tolist())
                       for m in U_old.tolist()))
    ch.require("fit_plus_positive_h_old_support",
               any(set(mol2[off2[m]:off2[m + 1]].tolist()) & set(H_old.tolist())
                   for m in fit_plus.tolist()))

    # v0 partial cache content identity
    pdefs = C.json_load(C.V0_PARTIAL_DEFINITIONS)
    pe = dict(np.load(C.V0_PARTIAL_ENVS))
    ch.require("v0_partial_npz_sha256_committed",
               pdefs["npz_sha256"] == C.EXPECTED["partial_envs_sha256"],
               got=pdefs["npz_sha256"], expected=C.EXPECTED["partial_envs_sha256"])
    ch.require("v0_partial_array_content",
               C.array_content_hashes({k: pe[k] for k in pdefs["cache_content"]})
               == pdefs["cache_content"],
               n_arrays=len(pdefs["cache_content"]))
    ch.require("v0_partial_molecule_rows", int(pe["mol_ptr"].size) == C.EXPECTED["n_train"] + 1,
               mol_ptr=int(pe["mol_ptr"].size))

    # recompute the v0 df_U for U_old from mol_pid / mol_ptr (independent check)
    mol_ptr = np.asarray(pe["mol_ptr"], dtype=np.int64)
    mol_pid = np.asarray(pe["mol_pid"], dtype=np.int64)
    df_recomputed = np.zeros(int(pe["df_U"].size), dtype=np.int64)
    for m in U_old.tolist():
        df_recomputed[mol_pid[mol_ptr[m]:mol_ptr[m + 1]]] += 1
    ch.require("v0_df_u_recomputed", np.array_equal(df_recomputed, np.asarray(pe["df_U"])),
               n_partial=int(df_recomputed.size))

    out = {
        "schema": "cst-v0-asset-verification-v1",
        "created_utc": C.utcnow(),
        "all_pass": ch.all_pass,
        "failed": ch.failed(),
        "checks": ch.checks,
        "assets": {
            "keys_npz": C.repo_rel(C.KEYS_NPZ),
            "support_sets_npz": C.repo_rel(C.SUPPORT_SETS_NPZ),
            "support_manifest": C.repo_rel(C.SUPPORT_MANIFEST),
            "v0_partial_envs": C.repo_rel(C.V0_PARTIAL_ENVS),
            "ssl_encoder": C.repo_rel(C.AC.P3_SSL_S0),
            "ssl_encoder_sha256": C.sha256_file(C.AC.P3_SSL_S0),
        },
        "sizes": {"n_key1": C.EXPECTED["n_key1"], "n_key2": C.EXPECTED["n_key2"],
                  "n_train": C.EXPECTED["n_train"], "n_valid": C.EXPECTED["n_valid"],
                  "n_u_old": C.N_U_OLD, "n_monitor": C.N_MONITOR},
        "runtime_seconds": float(time.perf_counter() - t0),
    }
    if verbose:
        C.log(f"[assets] pass={out['all_pass']} failed={out['failed']} "
              f"{out['runtime_seconds']:.1f}s")
    return out


# ---------------------------------------------------------------------------
# structure scan and candidate universe
# ---------------------------------------------------------------------------


def _k1_contents(cats: Sequence[int], adj: Sequence[Sequence[tuple[int, int]]]) -> list[tuple]:
    return [(int(cats[v]), tuple(sorted((int(t), int(cats[u])) for u, t in adj[v])))
            for v in range(len(cats))]


def _k2_contents(cats: Sequence[int], adj: Sequence[Sequence[tuple[int, int]]],
                 k1: Sequence[tuple]) -> list[tuple]:
    return [(int(cats[v]), tuple(sorted((int(t), k1[u]) for u, t in adj[v])))
            for v in range(len(cats))]


def _renumbering_invariance(graph: Mapping[str, Any], sample: np.ndarray) -> list[dict]:
    """Relabelling / edge-order invariance of the k1/k2 content (structure only)."""
    ap = np.asarray(graph["atom_ptr"], dtype=np.int64)
    bp = np.asarray(graph["bond_ptr"], dtype=np.int64)
    at = np.asarray(graph["atom_type"], dtype=np.int64)
    bi = np.asarray(graph["bond_index"], dtype=np.int64)
    bt = np.asarray(graph["bond_type"], dtype=np.int64)
    rng = np.random.default_rng(0)
    out = []
    for m in sample.tolist():
        a0, a1 = int(ap[m]), int(ap[m + 1])
        b0, b1 = int(bp[m]), int(bp[m + 1])
        cats = at[a0:a1].tolist()
        edges = [(int(u), int(v), int(t)) for (u, v), t in zip(bi[b0:b1], bt[b0:b1])]
        adj: list[list[tuple[int, int]]] = [[] for _ in range(len(cats))]
        for u, v, t in edges:
            adj[u].append((v, t))
            adj[v].append((u, t))
        for a in adj:
            a.sort()
        base1 = _k1_contents(cats, adj)
        base2 = sorted(set(_k2_contents(cats, adj, base1)))

        perm = rng.permutation(len(cats))
        inv = np.empty(len(cats), dtype=np.int64)
        inv[perm] = np.arange(len(cats))
        cats2 = [cats[int(perm[i])] for i in range(len(cats))]
        edges2 = [edges[i] for i in rng.permutation(len(edges)).tolist()]
        adj2: list[list[tuple[int, int]]] = [[] for _ in range(len(cats))]
        for u, v, t in edges2:
            if rng.random() < 0.5:
                u, v = v, u
            a, b = int(inv[u]), int(inv[v])
            adj2[a].append((b, t))
            adj2[b].append((a, t))
        for a in adj2:
            a.sort()
        k12 = _k1_contents(cats2, adj2)
        k22 = sorted(set(_k2_contents(cats2, adj2, k12)))
        out.append({"molecule": int(m), "k1_identical": sorted(base1) == sorted(k12),
                    "k2_identical": base2 == k22, "n_atoms": len(cats)})
    return out


def build_universe(graph: Mapping[str, Any], keys: Mapping[str, Any],
                   sup: Mapping[str, Any], pe: Mapping[str, Any],
                   verbose: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Content-level key scan, candidate keys and their partial environments."""
    t0 = time.perf_counter()
    n = int(graph["n_molecules"])
    ap = np.asarray(graph["atom_ptr"], dtype=np.int64)
    bp = np.asarray(graph["bond_ptr"], dtype=np.int64)
    at = np.asarray(graph["atom_type"], dtype=np.int64)
    bi = np.asarray(graph["bond_index"], dtype=np.int64)
    bt = np.asarray(graph["bond_type"], dtype=np.int64)
    atom_k1 = np.asarray(keys["atom_key1"], dtype=np.int64)
    atom_k2 = np.asarray(keys["atom_key2"], dtype=np.int64)
    n_key1 = int(keys["n_key1"])
    n_key2 = int(keys["n_key2"])

    # ---- content-level identity of every observed k1 / k2 key ---------------
    k2_branches: dict[int, tuple] = {}
    k2_root: dict[int, int] = {}
    id1_to_content: dict[int, tuple] = {}
    content1_to_id: dict[tuple, int] = {}
    n_atoms_seen = 0
    for m in range(n):
        a0, a1 = int(ap[m]), int(ap[m + 1])
        b0, b1 = int(bp[m]), int(bp[m + 1])
        cats = at[a0:a1]
        na = a1 - a0
        adj: list[list[tuple[int, int]]] = [[] for _ in range(na)]
        for e in range(b0, b1):
            u, v, t = int(bi[e, 0]), int(bi[e, 1]), int(bt[e])
            adj[u].append((v, t))
            adj[v].append((u, t))
        for a in adj:
            a.sort()
        k1c = _k1_contents(cats.tolist(), adj)
        k2c = _k2_contents(cats.tolist(), adj, k1c)
        for v in range(na):
            i1 = int(atom_k1[a0 + v])
            i2 = int(atom_k2[a0 + v])
            prev = id1_to_content.setdefault(i1, k1c[v])
            if prev != k1c[v]:
                raise RuntimeError(f"k1 id {i1} maps to two different contents")
            prev_id = content1_to_id.setdefault(k1c[v], i1)
            if prev_id != i1:
                raise RuntimeError("k1 content maps to two different ids")
            branches = tuple(sorted((int(t), int(atom_k1[a0 + u])) for u, t in adj[v]))
            prev = k2_branches.setdefault(i2, branches)
            if prev != branches:
                raise RuntimeError(f"k2 id {i2} has two branch multisets")
            prev = k2_root.setdefault(i2, i1)
            if prev != i1:
                raise RuntimeError(f"k2 id {i2} has two root k1 ids")
        n_atoms_seen += na
    C.require(n_atoms_seen == C.EXPECTED["n_atoms_train"],
              f"atom scan length {n_atoms_seen} != {C.EXPECTED['n_atoms_train']}")
    C.require(len(content1_to_id) == len(id1_to_content), "k1 content is not injective")

    k2_ids = np.asarray(sorted(k2_branches), dtype=np.int64)
    k2_deg = np.asarray([len(k2_branches[int(h)]) for h in k2_ids], dtype=np.int16)
    k2_flat = np.asarray([b for h in k2_ids.tolist() for b in k2_branches[int(h)]],
                         dtype=np.int16)
    k2_root_arr = np.asarray([k2_root[int(h)] for h in k2_ids.tolist()], dtype=np.int32)
    id2idx = {int(h): i for i, h in enumerate(k2_ids.tolist())}

    # relabelling invariance on a fixed 10-molecule sample
    sample = np.random.default_rng(0).choice(n, size=10, replace=False)
    invariance = _renumbering_invariance(graph, sample)
    C.require(all(r["k1_identical"] and r["k2_identical"] for r in invariance),
              "relabelling changed the structural key content")

    # ---- molecule-level key sets (from the frozen keys.npz) ----------------
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    mol2 = [set(mol_k2[int(off2[m]):int(off2[m + 1])].tolist()) for m in range(n)]
    off1 = np.asarray(keys["mol_k1_off"], dtype=np.int64)
    mol_k1 = np.asarray(keys["mol_k1"], dtype=np.int64)

    H_old = set(int(h) for h in np.asarray(sup["target_keys"], dtype=np.int64).tolist())
    U_old = np.sort(np.asarray(sup["fit_minus"], dtype=np.int64))
    monitor = np.sort(np.asarray(sup["monitor"], dtype=np.int64))
    U_old_set = set(U_old.tolist())
    M_set = set(monitor.tolist())

    df2_train = np.zeros(n_key2, dtype=np.int64)
    df2_uold = np.zeros(n_key2, dtype=np.int64)
    in_M = np.zeros(n_key2, dtype=bool)
    for m in range(n):
        ks = mol2[m]
        if not ks:
            continue
        idx = np.fromiter(ks, dtype=np.int64, count=len(ks))
        df2_train[idx] += 1
        if m in U_old_set:
            df2_uold[idx] += 1
        if m in M_set:
            in_M[idx] = True
    df1_train = np.zeros(n_key1, dtype=np.int64)
    for m in range(n):
        idx = np.asarray(mol_k1[int(off1[m]):int(off1[m + 1])], dtype=np.int64)
        df1_train[np.unique(idx)] += 1

    # ---- v0 partial universe: content -> pid ------------------------------
    pid_root = np.asarray(pe["partial_root_k1"], dtype=np.int64)
    bptr = np.asarray(pe["branch_ptr"], dtype=np.int64)
    bb = np.asarray(pe["branch_bond"], dtype=np.int64)
    bk = np.asarray(pe["branch_k1"], dtype=np.int64)
    content_to_pid: dict[tuple, int] = {}
    for p in range(pid_root.size):
        s, e = int(bptr[p]), int(bptr[p + 1])
        content = (int(pid_root[p]), tuple((int(bb[i]), int(bk[i])) for i in range(s, e)))
        content_to_pid[content] = p
    C.require(len(content_to_pid) == pid_root.size, "partial content is not injective")

    def partials_of(h: int) -> set[int]:
        i = id2idx[int(h)]
        root = int(k2_root_arr[i])
        branches = list(k2_branches[int(h)])
        out = set()
        for b in sorted(set(branches)):
            rest = list(branches)
            rest.remove(b)
            content = (root, tuple(sorted(rest)))
            pid = content_to_pid.get(content)
            if pid is None:
                raise RuntimeError(f"partial content not found in the v0 universe: {content}")
            out.add(pid)
        return out

    # ---- candidate radii-2 keys -------------------------------------------
    cand = []
    for h in k2_ids.tolist():
        i = id2idx[h]
        if int(k2_deg[i]) < 2:
            continue
        if h in H_old:
            continue
        if not (C.KEY_DF_TRAIN_LO <= int(df2_train[h]) <= C.KEY_DF_TRAIN_HI):
            continue
        if int(df2_uold[h]) < C.KEY_DF_U_OLD_MIN:
            continue
        if int(df1_train[int(k2_root_arr[i])]) < C.ROOT_K1_TRAIN_MIN:
            continue
        if in_M[h]:
            continue
        cand.append(int(h))
    cand = np.asarray(sorted(cand), dtype=np.int64)
    Pcache = {int(h): partials_of(int(h)) for h in cand.tolist()}

    mol_ptr = np.asarray(pe["mol_ptr"], dtype=np.int64)
    mol_pid = np.asarray(pe["mol_pid"], dtype=np.int64)
    df_U = np.asarray(pe["df_U"], dtype=np.int64)

    ctx = {
        "n": n, "n_key1": n_key1, "n_key2": n_key2,
        "graph": graph, "keys": keys, "sup": sup,
        "mol2": mol2, "mol_k2": mol_k2, "off2": off2,
        "mol_k1": mol_k1, "off1": off1, "atom_k1": atom_k1,
        "k2_ids": k2_ids, "k2_deg": k2_deg, "k2_root": k2_root_arr,
        "k2_flat": k2_flat, "id2idx": id2idx,
        "df2_train": df2_train, "df2_uold": df2_uold, "df1_train": df1_train,
        "in_M": in_M, "cand": cand, "Pcache": Pcache,
        "U_old": U_old, "U_old_set": U_old_set, "monitor": monitor,
        "mol_ptr": mol_ptr, "mol_pid": mol_pid, "df_U": df_U,
        "pid_root": pid_root, "content_to_pid": content_to_pid,
        "verification": {
            "k1_content_bijective": True,
            "k2_content_single_valued": True,
            "k2_root_k1_single_valued": True,
            "n_k1_ids_observed": int(len(id1_to_content)),
            "n_k2_ids_observed": int(len(k2_branches)),
            "n_atom_occurrences": int(n_atoms_seen),
            "renumbering_invariance": invariance,
            "renumbering_all_identical": True,
            "n_partial_ids_v0": int(pid_root.size),
            "partial_content_bijective": True,
            "candidate_partials_all_found": True,
        },
    }
    if verbose:
        C.log(f"[universe] k2_ids={len(k2_ids)} candidates={len(cand)} "
              f"roots={len(np.unique(k2_root_arr[np.isin(k2_ids, cand)]))} "
              f"{time.perf_counter() - t0:.1f}s")
    return ctx, ctx["verification"]


# ---------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------


def pair_attempt(ctx: Mapping[str, Any], attempt: int) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    rng = np.random.default_rng(C.PAIR_SEED_BASE + int(attempt))
    cand = np.asarray(ctx["cand"], dtype=np.int64)
    order = cand[rng.permutation(cand.size)].tolist()
    used: set[int] = set()
    root_pairs: dict[int, int] = {}
    pairs: list[tuple[int, int]] = []
    draws: list[float] = []
    id2idx = ctx["id2idx"]
    root = ctx["k2_root"]
    df2_uold = ctx["df2_uold"]
    Pcache = ctx["Pcache"]
    for h in order:
        if h in used:
            continue
        r = int(root[id2idx[h]])
        if root_pairs.get(r, 0) >= C.MAX_PAIRS_PER_ROOT:
            continue
        best: tuple[float, int] | None = None
        for g in order:
            if g == h or g in used:
                continue
            if int(root[id2idx[g]]) != r:
                continue
            if Pcache[h] & Pcache[g]:
                continue
            s1, s2 = int(df2_uold[h]), int(df2_uold[g])
            if max(s1, s2) > C.SUPPORT_RATIO_MAX * min(s1, s2):
                continue
            key = (abs(math.log(s1 / s2)), int(g))
            if best is None or key < best:
                best = key
        if best is None:
            continue
        g = int(best[1])
        u = float(rng.random())
        draws.append(u)
        a, b = (h, g) if u < 0.5 else (g, h)
        pairs.append((int(a), int(b)))
        used.add(h)
        used.add(g)
        root_pairs[r] = root_pairs.get(r, 0) + 1
        if len(pairs) == C.N_TARGET_PAIRS:
            break
    return pairs, {"n_pairs": len(pairs), "root_pairs": root_pairs,
                   "ab_draws": draws, "n_candidates": int(cand.size)}


# ---------------------------------------------------------------------------
# sparse structure helpers
# ---------------------------------------------------------------------------


def _csr(set_rows: Sequence[Sequence[int]], n_cols: int) -> sp.csr_matrix:
    indptr = np.zeros(len(set_rows) + 1, dtype=np.int64)
    idx: list[int] = []
    for i, s in enumerate(set_rows):
        if s:
            idx.extend(sorted(int(x) for x in s))
        indptr[i + 1] = len(idx)
    indices = np.asarray(idx, dtype=np.int32)
    data = np.ones(indices.size, dtype=np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(set_rows), n_cols))


def _jaccard_stats(a: sp.csr_matrix, b: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of ``a`` vs rows of ``b``: max, mean of top-5, full matrix."""
    sa = np.asarray(a.sum(axis=1)).ravel()
    sb = np.asarray(b.sum(axis=1)).ravel()
    inter = np.asarray((a @ b.T).todense(), dtype=np.float64)
    union = sa[:, None] + sb[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    mx = jac.max(axis=1)
    k = min(5, jac.shape[1])
    top5 = np.sort(jac, axis=1)[:, -k:].mean(axis=1) if k else np.zeros(a.shape[0])
    return mx, top5, jac


def _support_proportion(query: sp.csr_matrix, train: sp.csr_matrix,
                        n_train: int) -> np.ndarray:
    df = np.asarray(train.sum(axis=0)).ravel()
    sz = np.asarray(query.sum(axis=1)).ravel()
    val = np.asarray(query @ (df / float(n_train))).ravel()
    return np.divide(val, sz, out=np.zeros_like(val), where=sz > 0)


# ---------------------------------------------------------------------------
# one attempt
# ---------------------------------------------------------------------------


def _gate(name: str, ok: bool, **detail: Any) -> dict[str, Any]:
    return {"pass": bool(ok), **detail}


def build_attempt(ctx: Mapping[str, Any], attempt: int, pairs: list[tuple[int, int]],
                  pair_meta: Mapping[str, Any], verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = ctx["n"]
    nk2 = ctx["n_key2"]
    nk1 = ctx["n_key1"]
    graph = ctx["graph"]
    keys = ctx["keys"]
    id2idx = ctx["id2idx"]
    root = ctx["k2_root"]
    df2_uold = ctx["df2_uold"]
    df2_train = ctx["df2_train"]
    mol2 = ctx["mol2"]
    mol_ptr = ctx["mol_ptr"]
    mol_pid = ctx["mol_pid"]
    U_old = ctx["U_old"]
    monitor = ctx["monitor"]
    mol_k2 = ctx["mol_k2"]
    off2 = ctx["off2"]

    H_A_list = [int(a) for a, _ in pairs]
    H_B_list = [int(b) for _, b in pairs]
    H_A = set(H_A_list)
    H_B = set(H_B_list)
    H_union = H_A | H_B

    gates: dict[str, Any] = {}
    structural_ok = (
        len(pairs) == C.N_TARGET_PAIRS
        and len(H_A) == C.N_TARGET_PAIRS and len(H_B) == C.N_TARGET_PAIRS
        and not (H_A & H_B)
    )
    gates["g1_target_pairs"] = _gate(
        "g1_target_pairs", structural_ok,
        n_pairs=len(pairs), n_unique_A=len(H_A), n_unique_B=len(H_B), overlap=len(H_A & H_B),
        per_root_max=max(pair_meta["root_pairs"].values()) if pair_meta["root_pairs"] else 0,
        threshold={"n_pairs": C.N_TARGET_PAIRS, "max_pairs_per_root": C.MAX_PAIRS_PER_ROOT})
    if not structural_ok:
        return _attempt_record(attempt, pairs, pair_meta, gates, {}, t0, "target-pair construction")

    roots_a = sorted(int(root[id2idx[h]]) for h in H_A_list)
    roots_b = sorted(int(root[id2idx[h]]) for h in H_B_list)
    ratio_ok = all(
        max(int(df2_uold[a]), int(df2_uold[b])) <= C.SUPPORT_RATIO_MAX * min(int(df2_uold[a]), int(df2_uold[b]))
        for a, b in pairs)
    p_disjoint = all(not (ctx["Pcache"][a] & ctx["Pcache"][b]) for a, b in pairs)
    gates["g2_pair_constraints"] = _gate(
        "g2_pair_constraints", roots_a == roots_b and ratio_ok and p_disjoint,
        roots_identical=roots_a == roots_b, support_ratio_ok=ratio_ok,
        partial_disjoint=p_disjoint)
    if not gates["g2_pair_constraints"]["pass"]:
        return _attempt_record(attempt, pairs, pair_meta, gates, {}, t0, "pair constraints")

    # ---- query sets -------------------------------------------------------
    q_a = np.asarray([int(m) for m in U_old.tolist()
                      if (mol2[int(m)] & H_A) and not (mol2[int(m)] & H_B)], dtype=np.int64)
    q_b = np.asarray([int(m) for m in U_old.tolist()
                      if (mol2[int(m)] & H_B) and not (mol2[int(m)] & H_A)], dtype=np.int64)
    q_both = np.asarray([int(m) for m in U_old.tolist()
                         if (mol2[int(m)] & H_A) and (mol2[int(m)] & H_B)], dtype=np.int64)
    elig_bg = np.asarray([int(m) for m in U_old.tolist() if not (mol2[int(m)] & H_union)],
                         dtype=np.int64)
    rng_bg = np.random.default_rng(C.BACKGROUND_SEED_BASE + int(attempt))
    if elig_bg.size < C.Q_BACKGROUND_SIZE:
        gates["g3_query_sizes"] = _gate(
            "g3_query_sizes", False, n_q_a=int(q_a.size), n_q_b=int(q_b.size),
            n_background_eligible=int(elig_bg.size), threshold="background pool too small")
        return _attempt_record(attempt, pairs, pair_meta, gates, {}, t0, "query sizes")
    q_background = np.sort(rng_bg.choice(elig_bg, size=C.Q_BACKGROUND_SIZE, replace=False))
    ratio_q = (max(q_a.size, q_b.size) / max(1, min(q_a.size, q_b.size)))
    q_ok = (C.Q_SIZE_LO <= q_a.size <= C.Q_SIZE_HI and C.Q_SIZE_LO <= q_b.size <= C.Q_SIZE_HI
            and ratio_q <= C.Q_RATIO_MAX)
    gates["g3_query_sizes"] = _gate(
        "g3_query_sizes", q_ok, n_q_a=int(q_a.size), n_q_b=int(q_b.size),
        n_q_both=int(q_both.size), n_q_background=int(q_background.size),
        ratio=float(ratio_q),
        threshold={"lo": C.Q_SIZE_LO, "hi": C.Q_SIZE_HI, "ratio_max": C.Q_RATIO_MAX})
    if not q_ok:
        return _attempt_record(attempt, pairs, pair_meta, gates, {"q_a": q_a, "q_b": q_b,
                                                                 "q_background": q_background},
                               t0, "query sizes")

    # ---- training candidate pool U ---------------------------------------
    q_bg_set = set(q_background.tolist())
    m_set = set(monitor.tolist())
    has_union = np.asarray([bool(mol2[m] & H_union) for m in range(n)], dtype=bool)
    u_train = np.asarray([m for m in range(n)
                          if m not in m_set and m not in q_bg_set and not has_union[m]],
                         dtype=np.int64)
    u_ok = u_train.size - 2 * C.N_PAIRS >= C.MIN_F_TRAIN
    gates["g4_training_pool"] = _gate(
        "g4_training_pool", u_ok, n_u=int(u_train.size),
        projected_f_size=int(u_train.size - C.N_PAIRS),
        threshold={"min_f": C.MIN_F_TRAIN, "pairs": C.N_PAIRS})
    if not u_ok:
        return _attempt_record(attempt, pairs, pair_meta, gates,
                               {"q_a": q_a, "q_b": q_b, "q_background": q_background},
                               t0, "training pool")

    # ---- group-specific partial support ----------------------------------
    P_A_all = set().union(*[ctx["Pcache"][h] for h in H_A_list])
    P_B_all = set().union(*[ctx["Pcache"][h] for h in H_B_list])
    dfU = np.zeros(int(ctx["pid_root"].size), dtype=np.int64)
    for m in u_train.tolist():
        dfU[mol_pid[mol_ptr[m]:mol_ptr[m + 1]]] += 1
    P_h_A: dict[int, list[int]] = {}
    P_h_B: dict[int, list[int]] = {}
    excluded_zero = {"A": 0, "B": 0}
    for h in H_A_list:
        pids = sorted(int(p) for p in ctx["Pcache"][h] if p not in P_B_all)
        excluded_zero["A"] += sum(1 for p in pids if dfU[p] == 0)
        pids = [p for p in pids if dfU[p] > 0]
        if pids:
            P_h_A[h] = pids
    for h in H_B_list:
        pids = sorted(int(p) for p in ctx["Pcache"][h] if p not in P_A_all)
        excluded_zero["B"] += sum(1 for p in pids if dfU[p] == 0)
        pids = [p for p in pids if dfU[p] > 0]
        if pids:
            P_h_B[h] = pids
    eval_A = sorted(P_h_A)
    eval_B = sorted(P_h_B)
    eval_ok = len(eval_A) >= C.MIN_EVALUABLE_KEYS and len(eval_B) >= C.MIN_EVALUABLE_KEYS
    gates["g5_evaluable_keys"] = _gate(
        "g5_evaluable_keys", eval_ok, n_evaluable_A=len(eval_A), n_evaluable_B=len(eval_B),
        threshold=C.MIN_EVALUABLE_KEYS,
        partial_union_overlap=len(P_A_all & P_B_all),
        excluded_dfU_zero=excluded_zero)
    if not eval_ok:
        return _attempt_record(attempt, pairs, pair_meta, gates,
                               {"q_a": q_a, "q_b": q_b, "q_background": q_background,
                                "u_train": u_train, "evaluable_A": eval_A, "evaluable_B": eval_B},
                               t0, "evaluable keys")

    def coverage(rows: np.ndarray, eval_keys: Sequence[int], P_h: Mapping[int, list[int]]) -> float:
        pids = set(p for h in eval_keys for p in P_h[h])
        cnt = 0
        for m in rows.tolist():
            if set(mol_pid[mol_ptr[m]:mol_ptr[m + 1]].tolist()) & pids:
                cnt += 1
        return float(cnt / max(1, rows.size))

    cov_a = coverage(q_a, eval_A, P_h_A)
    cov_b = coverage(q_b, eval_B, P_h_B)
    cov_ok = cov_a >= C.MIN_EVAL_COVERAGE and cov_b >= C.MIN_EVAL_COVERAGE
    gates["g6_query_coverage"] = _gate(
        "g6_query_coverage", cov_ok, coverage_A=float(cov_a), coverage_B=float(cov_b),
        threshold=C.MIN_EVAL_COVERAGE)
    if not cov_ok:
        return _attempt_record(attempt, pairs, pair_meta, gates,
                               {"q_a": q_a, "q_b": q_b, "q_background": q_background,
                                "u_train": u_train, "evaluable_A": eval_A, "evaluable_B": eval_B},
                               t0, "query coverage")

    # ---- contrast score and donor pools ----------------------------------
    npid = int(ctx["pid_root"].size)
    w_a = np.zeros(npid, dtype=np.float64)
    w_b = np.zeros(npid, dtype=np.float64)
    for h in eval_A:
        ps = P_h_A[h]
        for p in ps:
            w_a[p] += 1.0 / (len(ps) * float(dfU[p]))
    for h in eval_B:
        ps = P_h_B[h]
        for p in ps:
            w_b[p] += 1.0 / (len(ps) * float(dfU[p]))
    score_a = np.zeros(u_train.size, dtype=np.float64)
    score_b = np.zeros(u_train.size, dtype=np.float64)
    for i, m in enumerate(u_train.tolist()):
        pids = mol_pid[mol_ptr[m]:mol_ptr[m + 1]]
        score_a[i] = float(w_a[pids].sum())
        score_b[i] = float(w_b[pids].sum())
    contrast = score_a - score_b

    pos = np.flatnonzero(contrast > 0)
    neg = np.flatnonzero(contrast < 0)
    take_a = pos[np.lexsort((u_train[pos], -contrast[pos]))][:C.DONOR_POOL_SIZE]
    take_b = neg[np.lexsort((u_train[neg], contrast[neg]))][:C.DONOR_POOL_SIZE]
    pool_ok = take_a.size >= C.MIN_DONOR_POOL and take_b.size >= C.MIN_DONOR_POOL
    gates["g7_donor_pools"] = _gate(
        "g7_donor_pools", pool_ok, n_contrast_pos=int(pos.size), n_contrast_neg=int(neg.size),
        n_taken_A=int(take_a.size), n_taken_B=int(take_b.size),
        threshold=C.MIN_DONOR_POOL)
    if not pool_ok:
        return _attempt_record(attempt, pairs, pair_meta, gates,
                               {"q_a": q_a, "q_b": q_b, "q_background": q_background,
                                "u_train": u_train, "evaluable_A": eval_A, "evaluable_B": eval_B,
                                "contrast": contrast},
                               t0, "donor pools")
    cand_a = u_train[take_a]
    cand_b = u_train[take_b]

    # ---- matching covariates --------------------------------------------
    t_match = time.perf_counter()
    match = _match_donors(ctx, u_train, cand_a, cand_b, q_a, q_b, H_union,
                          H_A_list, H_B_list)
    d_a = match["d_a"]
    d_b = match["d_b"]
    b0 = match["b0"]
    f_a = match["f_a"]
    f_b = match["f_b"]

    # ---- intervention support audit -------------------------------------
    def df_of(rows: np.ndarray) -> np.ndarray:
        x = np.zeros(npid, dtype=np.int64)
        for m in rows.tolist():
            x[mol_pid[mol_ptr[m]:mol_ptr[m + 1]]] += 1
        return x

    df_b0 = df_of(b0)
    df_da = df_of(d_a)
    df_db = df_of(d_b)
    df_fa = df_of(f_a)
    df_fb = df_of(f_b)
    support = _support_audit(P_h_A, P_h_B, eval_A, eval_B, dfU, df_b0, df_da, df_db,
                             df_fa, df_fb, H_A_list, H_B_list)
    gates["g8_intervention_strength"] = support["gates"]["intervention_strength"]
    gates["g9_donor_smd"] = match["gates"]["donor_smd"]
    gates["g10_k2_type_balance"] = match["gates"]["k2_type_balance"]
    gates["g11_query_structure_coverage"] = match["gates"]["query_structure_coverage"]

    # ---- complete-union support / set invariants ------------------------
    support_fa = int(has_union[f_a].sum())
    support_fb = int(has_union[f_b].sum())
    support_b0 = int(has_union[b0].sum())
    sizes_ok = f_a.size == f_b.size >= C.MIN_F_TRAIN and b0.size == u_train.size - 2 * C.N_PAIRS
    disjoint_forbidden = np.concatenate([q_a, q_b, q_background, monitor])
    overlap = int(np.intersect1d(f_a, disjoint_forbidden).size
                  + np.intersect1d(f_b, disjoint_forbidden).size
                  + np.intersect1d(b0, disjoint_forbidden).size)
    gates["g12_train_invariants"] = _gate(
        "g12_train_invariants",
        support_fa == 0 and support_fb == 0 and support_b0 == 0 and sizes_ok and overlap == 0,
        complete_union_support={"F_A": support_fa, "F_B": support_fb, "B0": support_b0},
        n_F_A=int(f_a.size), n_F_B=int(f_b.size), n_B0=int(b0.size),
        n_donors=int(d_a.size), overlap_with_q_m=int(overlap))
    gates["g13_all_gates"] = _gate(
        "g13_all_gates", all(g["pass"] for g in gates.values()),
        note="all gates of PROTOCOL §7")

    attempt_rec = _attempt_record(attempt, pairs, pair_meta, gates,
                                  {"q_a": q_a, "q_b": q_b, "q_background": q_background,
                                   "u_train": u_train, "evaluable_A": eval_A, "evaluable_B": eval_B},
                                  t0, None)
    attempt_rec["matching"] = {
        "gates": match["gates"],
        "covariate_names": match["covariate_names"],
        "dropped_zero_variance": match["dropped_zero_variance"],
        "match_distance": match["match_distance"],
        "smd": match["smd"],
        "coverage_gates": match["coverage_gates"],
        "k2_type_counts": match["k2_type_counts"],
    }
    attempt_rec["support"] = support
    attempt_rec["sizes"] = {
        "n_candidates": int(ctx["cand"].size),
        "n_pairs": len(pairs),
        "n_q_a": int(q_a.size), "n_q_b": int(q_b.size), "n_q_both": int(q_both.size),
        "n_q_background": int(q_background.size),
        "n_u": int(u_train.size), "n_b0": int(b0.size),
        "n_f_a": int(f_a.size), "n_f_b": int(f_b.size),
        "n_donors": int(d_a.size),
        "n_evaluable_A": len(eval_A), "n_evaluable_B": len(eval_B),
    }
    attempt_rec["runtime_seconds"] = float(time.perf_counter() - t0)
    attempt_rec["matching_runtime_seconds"] = float(time.perf_counter() - t_match)
    attempt_rec["_payload"] = {
        "q_a": q_a, "q_b": q_b, "q_both": q_both, "q_background": q_background,
        "u_train": u_train, "b0": b0, "d_a": d_a, "d_b": d_b, "f_a": f_a, "f_b": f_b,
        "contrast": contrast, "score_a": score_a, "score_b": score_b,
        "P_h_A": P_h_A, "P_h_B": P_h_B, "eval_A": eval_A, "eval_B": eval_B,
        "support": support, "match": match,
    }
    if verbose:
        C.log(f"[attempt {attempt}] pairs={len(pairs)} Q={q_a.size}/{q_b.size} "
              f"UA={len(eval_A)}/UB={len(eval_B)} cov={cov_a:.3f}/{cov_b:.3f} "
              f"B0={b0.size} F={f_a.size}/{f_b.size} "
              f"R={support['gates']['intervention_strength'].get('median_R_A'):.3f}/"
              f"{support['gates']['intervention_strength'].get('median_R_B'):.3f} "
              f"smd={match['gates']['donor_smd']['median_abs']:.3f}/"
              f"{match['gates']['donor_smd']['max_abs']:.3f} "
              f"pass={gates['g13_all_gates']['pass']} {attempt_rec['runtime_seconds']:.1f}s")
    return attempt_rec


def _attempt_record(attempt: int, pairs: Sequence[tuple[int, int]], pair_meta: Mapping[str, Any],
                    gates: Mapping[str, Any], sets: Mapping[str, Any], t0: float,
                    stopped_at: str | None) -> dict[str, Any]:
    rec = {
        "attempt": int(attempt),
        "pair_seed": int(C.PAIR_SEED_BASE + attempt),
        "background_seed": int(C.BACKGROUND_SEED_BASE + attempt),
        "pairs": [[int(a), int(b)] for a, b in pairs],
        "pair_meta": {k: v for k, v in pair_meta.items() if k != "ab_draws"},
        "ab_draws": [float(x) for x in pair_meta.get("ab_draws", [])],
        "gates": dict(gates),
        "passed": bool(len(gates) > 0 and all(g["pass"] for g in gates.values())),
        "stopped_at": stopped_at,
        "set_sizes": {k: int(np.asarray(v).size) for k, v in sets.items()
                      if isinstance(v, (np.ndarray, list))},
        "runtime_seconds": float(time.perf_counter() - t0),
    }
    return rec


# ---------------------------------------------------------------------------
# donor matching and audits
# ---------------------------------------------------------------------------


def _match_donors(ctx: Mapping[str, Any], u_train: np.ndarray, cand_a: np.ndarray,
                  cand_b: np.ndarray, q_a: np.ndarray, q_b: np.ndarray,
                  h_union: set[int], h_a: Sequence[int], h_b: Sequence[int]) -> dict[str, Any]:
    graph = ctx["graph"]
    keys = ctx["keys"]
    nk2 = ctx["n_key2"]
    nk1 = ctx["n_key1"]
    ap = np.asarray(graph["atom_ptr"], dtype=np.int64)
    atom_type = np.asarray(graph["atom_type"], dtype=np.int64)
    atom_k1 = np.asarray(ctx["atom_k1"], dtype=np.int64)
    mol2 = ctx["mol2"]
    mol_k2 = ctx["mol_k2"]
    off2 = ctx["off2"]
    id2idx = ctx["id2idx"]
    root = ctx["k2_root"]

    def excl(m: int) -> set[int]:
        return {int(x) for x in mol2[m] if int(x) not in h_union}

    # ---- per-molecule k2-set Jaccard to Q_A / Q_B (H_union keys removed) --
    def sets_for(rows: np.ndarray) -> list[set[int]]:
        return [excl(int(m)) for m in rows.tolist()]

    mat_u = _csr([excl(int(m)) for m in u_train.tolist()], nk2)
    mat_qa = _csr([excl(int(m)) for m in q_a.tolist()], nk2)
    mat_qb = _csr([excl(int(m)) for m in q_b.tolist()], nk2)
    mx_a, t5_a, _ = _jaccard_stats(mat_u, mat_qa)
    mx_b, t5_b, _ = _jaccard_stats(mat_u, mat_qb)

    # ---- document frequency of radius-2 keys inside U ---------------------
    df_k2_u = np.zeros(nk2, dtype=np.int64)
    for m in u_train.tolist():
        ks = np.fromiter(mol2[int(m)], dtype=np.int64, count=len(mol2[int(m)]))
        df_k2_u[ks] += 1

    # ---- top atom / k1 columns from U (structure only) --------------------
    u_atoms = np.concatenate([np.arange(ap[m], ap[m + 1]) for m in u_train.tolist()])
    atom_top = np.argsort(-np.bincount(atom_type[u_atoms],
                                       minlength=int(atom_type.max()) + 1))[:6]
    k1_top = np.argsort(-np.bincount(atom_k1[u_atoms], minlength=nk1))[:24]
    parents = sorted(set(int(root[id2idx[h]]) for h in list(h_a) + list(h_b)))
    parent_flag = np.zeros(nk1, dtype=bool)
    parent_flag[np.asarray(parents, dtype=np.int64)] = True

    names = (["log1p_atoms", "log1p_ring_rank", "log1p_bonds", "ring_rank/atoms"]
             + [f"atom_type_{int(t)}_frac" for t in atom_top]
             + [f"k1_{int(k)}_frac" for k in k1_top]
             + ["target_parent_atom_frac", "n_distinct_target_parents",
                "n_distinct_k2", "n_k2_df_lt5", "mean_log1p_df_U",
                "max_jaccard_q_a", "mean_top5_jaccard_q_a",
                "max_jaccard_q_b", "mean_top5_jaccard_q_b"])
    n_cols = len(names)
    X = np.zeros((u_train.size, n_cols), dtype=np.float64)
    n_bonds = np.diff(np.asarray(graph["bond_ptr"], dtype=np.int64))
    n_atoms = np.diff(ap)
    ring = n_bonds - n_atoms + 1
    for i, m in enumerate(u_train.tolist()):
        s, e = int(ap[m]), int(ap[m + 1])
        na = max(e - s, 1)
        X[i, 0] = math.log1p(int(n_atoms[m]))
        X[i, 1] = math.log1p(int(ring[m]))
        X[i, 2] = math.log1p(int(n_bonds[m]))
        X[i, 3] = float(ring[m]) / na
        cnt = np.bincount(atom_type[s:e], minlength=int(atom_type.max()) + 1)
        X[i, 4:10] = cnt[atom_top] / na
        c1 = np.bincount(atom_k1[s:e], minlength=nk1)
        X[i, 10:34] = c1[k1_top] / na
        X[i, 34] = float(parent_flag[atom_k1[s:e]].sum()) / na
        X[i, 35] = float(np.unique(atom_k1[s:e][parent_flag[atom_k1[s:e]]]).size)
        ks = np.fromiter(mol2[m], dtype=np.int64, count=len(mol2[m]))
        X[i, 36] = float(len(ks))
        X[i, 37] = float((df_k2_u[ks] < 5).sum())
        X[i, 38] = float(np.log1p(df_k2_u[ks]).mean()) if len(ks) else 0.0
        X[i, 39] = mx_a[i]
        X[i, 40] = t5_a[i]
        X[i, 41] = mx_b[i]
        X[i, 42] = t5_b[i]

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    keep = sd > 1e-12
    names_kept = [nm for nm, k in zip(names, keep) if k]
    Z = (X - mu) / np.where(keep, sd, 1.0)
    Z = Z[:, keep]
    C.require(len(names_kept) >= 10, "too few non-degenerate matching covariates")

    pos_of = {int(m): i for i, m in enumerate(u_train.tolist())}
    ia = np.asarray([pos_of[int(m)] for m in cand_a.tolist()], dtype=np.int64)
    ib = np.asarray([pos_of[int(m)] for m in cand_b.tolist()], dtype=np.int64)
    za = Z[ia].astype(np.float32)
    zb = Z[ib].astype(np.float32)
    d2 = ((za * za).sum(axis=1)[:, None] + (zb * zb).sum(axis=1)[None, :]
          - 2.0 * (za @ zb.T))
    d2 = np.maximum(d2, 0.0)
    ii, jj = np.meshgrid(np.arange(za.shape[0]), np.arange(zb.shape[0]), indexing="ij")
    order = np.lexsort((jj.ravel(), ii.ravel(), d2.ravel()))
    used_a = np.zeros(za.shape[0], dtype=bool)
    used_b = np.zeros(zb.shape[0], dtype=bool)
    pairs_idx: list[tuple[int, int]] = []
    dists: list[float] = []
    nb = zb.shape[0]
    for f in order.tolist():
        i, j = divmod(int(f), nb)
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = True
        used_b[j] = True
        pairs_idx.append((i, j))
        dists.append(float(math.sqrt(float(d2[i, j]))))
        if len(pairs_idx) == C.N_PAIRS:
            break
    C.require(len(pairs_idx) == C.N_PAIRS, "donor matching did not reach 451 pairs")
    d_a = np.asarray([int(cand_a[i]) for i, _ in pairs_idx], dtype=np.int64)
    d_b = np.asarray([int(cand_b[j]) for _, j in pairs_idx], dtype=np.int64)
    used_rows_a = np.unique(ia[[i for i, _ in pairs_idx]])
    used_rows_b = np.unique(ib[[j for _, j in pairs_idx]])
    smd = Z[used_rows_a].mean(axis=0) - Z[used_rows_b].mean(axis=0)
    abs_smd = np.abs(smd)

    donor_set_a = set(d_a.tolist())
    donor_set_b = set(d_b.tolist())
    b0 = np.asarray([m for m in u_train.tolist()
                     if m not in donor_set_a and m not in donor_set_b], dtype=np.int64)
    f_a = np.sort(np.concatenate([b0, d_a]))
    f_b = np.sort(np.concatenate([b0, d_b]))
    fa_rows = np.asarray([pos_of[int(m)] for m in f_a.tolist()], dtype=np.int64)
    fb_rows = np.asarray([pos_of[int(m)] for m in f_b.tolist()], dtype=np.int64)
    smd_f = Z[fa_rows].mean(axis=0) - Z[fb_rows].mean(axis=0)
    abs_smd_f = np.abs(smd_f)
    C.require(b0.size == u_train.size - 2 * C.N_PAIRS, "B0 size mismatch")
    C.require(f_a.size == f_b.size == u_train.size - C.N_PAIRS, "F size mismatch")

    # ---- global k2-type inventories --------------------------------------
    def k2_types(rows: np.ndarray) -> set[int]:
        out: set[int] = set()
        for m in rows.tolist():
            out |= excl(int(m))
        return out

    types_fa, types_fb = k2_types(f_a), k2_types(f_b)
    types_da, types_db = k2_types(d_a), k2_types(d_b)
    reldiff = lambda x, y: float(abs(x - y) / max(x, y)) if max(x, y) else 0.0
    rel_f = reldiff(len(types_fa), len(types_fb))
    rel_d = reldiff(len(types_da), len(types_db))

    # ---- query-set general structural coverage (PROTOCOL §7.3) -----------
    def query_coverage(q_rows: np.ndarray, f_rows: np.ndarray) -> dict[str, np.ndarray]:
        mq = _csr([excl(int(m)) for m in q_rows.tolist()], nk2)
        mf = _csr([excl(int(m)) for m in f_rows.tolist()], nk2)
        supp = _support_proportion(mq, mf, f_rows.size)
        mx, t5, _ = _jaccard_stats(mq, mf)
        return {"support_proportion": supp, "max_jaccard": mx, "mean_top5_jaccard": t5}

    cov = {}
    cov_gates = {}
    for qname, q_rows in (("Q_A", q_a), ("Q_B", q_b)):
        cov[qname] = {}
        for fname, f_rows in (("F_A", f_a), ("F_B", f_b)):
            cov[qname][fname] = query_coverage(q_rows, f_rows)
        cov_gates[qname] = {}
        for metric in ("support_proportion", "max_jaccard", "mean_top5_jaccard"):
            a = cov[qname]["F_A"][metric]
            b = cov[qname]["F_B"][metric]
            diff = np.abs(a - b)
            mean_a, mean_b = float(a.mean()), float(b.mean())
            abs_mean_diff = abs(mean_a - mean_b)
            cov_gates[qname][metric] = {
                "mean_F_A": mean_a, "mean_F_B": mean_b,
                "abs_mean_diff": float(abs_mean_diff),
                "per_molecule_abs_diff_median": float(np.median(diff)),
                "per_molecule_abs_diff_p90": float(np.quantile(diff, 0.90)),
                "threshold": C.MAX_COVERAGE_MEAN_ABS_DIFF,
                "pass": bool(abs_mean_diff <= C.MAX_COVERAGE_MEAN_ABS_DIFF),
            }

    gates = {
        "donor_smd": {
            "pass": bool(float(np.median(abs_smd)) <= C.MAX_MEDIAN_ABS_SMD
                         and float(abs_smd.max()) <= C.MAX_ABS_SMD),
            "median_abs": float(np.median(abs_smd)), "max_abs": float(abs_smd.max()),
            "threshold_median": C.MAX_MEDIAN_ABS_SMD, "threshold_max": C.MAX_ABS_SMD,
        },
        "k2_type_balance": {
            "pass": bool(rel_f <= C.MAX_K2_TYPE_RELDIF_F and rel_d <= C.MAX_K2_TYPE_RELDIF_D),
            "n_types_F_A": len(types_fa), "n_types_F_B": len(types_fb),
            "rel_diff_F": rel_f, "threshold_F": C.MAX_K2_TYPE_RELDIF_F,
            "n_types_D_A": len(types_da), "n_types_D_B": len(types_db),
            "rel_diff_D": rel_d, "threshold_D": C.MAX_K2_TYPE_RELDIF_D,
        },
        "query_structure_coverage": {
            "pass": bool(all(v["pass"] for q in cov_gates.values() for v in q.values())),
            "threshold": C.MAX_COVERAGE_MEAN_ABS_DIFF,
            "per_query_set": cov_gates,
        },
    }
    return {
        "d_a": d_a, "d_b": d_b, "b0": b0, "f_a": f_a, "f_b": f_b,
        "match_distance": np.asarray(dists, dtype=np.float64),
        "smd": smd, "abs_smd": abs_smd, "smd_f": smd_f, "abs_smd_f": abs_smd_f,
        "covariate_names": names_kept,
        "dropped_zero_variance": [nm for nm, k in zip(names, keep) if not k],
        "gates": gates, "coverage": cov, "coverage_gates": cov_gates,
        "k2_type_counts": {"F_A": len(types_fa), "F_B": len(types_fb),
                           "D_A": len(types_da), "D_B": len(types_db)},
        "Z": Z,
    }


def _support_audit(P_h_A: Mapping[int, list[int]], P_h_B: Mapping[int, list[int]],
                   eval_A: Sequence[int], eval_B: Sequence[int],
                   df_u: np.ndarray, df_b0: np.ndarray, df_da: np.ndarray,
                   df_db: np.ndarray, df_fa: np.ndarray, df_fb: np.ndarray,
                   H_A: Sequence[int], H_B: Sequence[int]) -> dict[str, Any]:
    def key_record(h: int, pids: Sequence[int], side: str) -> dict[str, Any]:
        logs = []
        for p in pids:
            if side == "A":
                logs.append(math.log((1.0 + df_fa[p]) / (1.0 + df_fb[p])))
            else:
                logs.append(math.log((1.0 + df_fb[p]) / (1.0 + df_fa[p])))
        ratio = float(np.exp(np.mean(logs))) if logs else None
        return {
            "target_key": int(h), "side": side, "evaluable": bool(pids),
            "n_partials": len(pids), "R_h": ratio,
            "mean_df_U": float(np.mean([df_u[p] for p in pids])) if pids else None,
            "mean_df_B0": float(np.mean([df_b0[p] for p in pids])) if pids else None,
            "mean_df_own_donor": float(np.mean([(df_da if side == "A" else df_db)[p]
                                                for p in pids])) if pids else None,
            "mean_df_opposite_donor": float(np.mean([(df_db if side == "A" else df_da)[p]
                                                     for p in pids])) if pids else None,
            "mean_df_F_own": float(np.mean([(df_fa if side == "A" else df_fb)[p]
                                            for p in pids])) if pids else None,
            "mean_df_F_opposite": float(np.mean([(df_fb if side == "A" else df_fa)[p]
                                                 for p in pids])) if pids else None,
            "partials": [{
                "pid": int(p),
                "df_U": int(df_u[p]), "df_B0": int(df_b0[p]),
                "df_own_donor": int((df_da if side == "A" else df_db)[p]),
                "df_opposite_donor": int((df_db if side == "A" else df_da)[p]),
                "df_F_own": int((df_fa if side == "A" else df_fb)[p]),
                "df_F_opposite": int((df_fb if side == "A" else df_fa)[p]),
            } for p in pids],
        }

    records_A = [key_record(h, P_h_A[h], "A") for h in eval_A]
    records_B = [key_record(h, P_h_B[h], "B") for h in eval_B]
    r_a = np.asarray([r["R_h"] for r in records_A], dtype=np.float64)
    r_b = np.asarray([r["R_h"] for r in records_B], dtype=np.float64)

    def support_summary(records: Sequence[dict], df_u_: np.ndarray, df_b0_: np.ndarray,
                        df_own: np.ndarray, df_opp: np.ndarray, df_fown: np.ndarray) -> dict:
        pids = [int(p["pid"]) for r in records for p in r["partials"]]
        new_b0 = np.asarray([int(df_fown[p]) - int(df_b0_[p]) for p in pids], dtype=np.int64)
        new_u = np.asarray([int(df_fown[p]) - int(df_u_[p]) for p in pids], dtype=np.int64)
        zero_b0 = [p for p in pids if int(df_b0_[p]) == 0]
        zero_b0_now = [p for p in zero_b0 if int(df_fown[p]) > 0]
        opp = np.asarray([int(df_opp[p]) for p in pids], dtype=np.int64)
        return {
            "n_keys": len(records), "n_partials": len(pids),
            "support_F_own_sum": int(sum(int(df_fown[p]) for p in pids)),
            "support_B0_sum": int(sum(int(df_b0_[p]) for p in pids)),
            "support_U_sum": int(sum(int(df_u_[p]) for p in pids)),
            "new_support_vs_B0_sum": int(new_b0.sum()),
            "new_support_vs_B0_median": float(np.median(new_b0)) if new_b0.size else None,
            "n_partials_new_support_vs_B0": int((new_b0 > 0).sum()),
            "net_support_vs_U_sum": int(new_u.sum()),
            "net_support_vs_U_median": float(np.median(new_u)) if new_u.size else None,
            "n_partials_zero_in_B0": len(zero_b0),
            "n_partials_zero_in_B0_now_supported": len(zero_b0_now),
            "opposite_donor_support_sum": int(opp.sum()),
            "n_partials_supported_by_opposite_donor": int((opp > 0).sum()),
            "opposite_donor_support_median": float(np.median(opp)) if opp.size else None,
            "note": "new supervision = F_own minus B0 (the donor contribution); "
                    "net vs U also removes the opposite donors from U",
        }

    support = {
        "definition": {
            "R_A(h)": "exp(mean_{p in P_h} log((1+DF_F_A(p))/(1+DF_F_B(p))))",
            "R_B(h)": "exp(mean_{p in P_h} log((1+DF_F_B(p))/(1+DF_F_A(p))))",
            "score": "mean over evaluable keys and p in P_h of I(p in G)/DF_U(p)",
        },
        "per_key_A": records_A,
        "per_key_B": records_B,
        "summary_A": support_summary(records_A, df_u, df_b0, df_da, df_db, df_fa),
        "summary_B": support_summary(records_B, df_u, df_b0, df_db, df_da, df_fb),
        "gates": {
            "intervention_strength": {
                "pass": bool(float(np.median(r_a)) >= C.MIN_MEDIAN_R
                             and float(np.median(r_b)) >= C.MIN_MEDIAN_R
                             and float((r_a > 1).mean()) >= C.MIN_FRACTION_R_GT1
                             and float((r_b > 1).mean()) >= C.MIN_FRACTION_R_GT1),
                "median_R_A": float(np.median(r_a)), "median_R_B": float(np.median(r_b)),
                "fraction_R_A_gt1": float((r_a > 1).mean()),
                "fraction_R_B_gt1": float((r_b > 1).mean()),
                "min_R_A": float(r_a.min()), "max_R_A": float(r_a.max()),
                "min_R_B": float(r_b.min()), "max_R_B": float(r_b.max()),
                "p10_R_A": float(np.quantile(r_a, 0.10)),
                "p10_R_B": float(np.quantile(r_b, 0.10)),
                "p90_R_A": float(np.quantile(r_a, 0.90)),
                "p90_R_B": float(np.quantile(r_b, 0.90)),
                "threshold_median": C.MIN_MEDIAN_R,
                "threshold_fraction": C.MIN_FRACTION_R_GT1,
            }
        },
    }
    return support


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _selected_payload(rec: Mapping[str, Any]) -> dict[str, Any]:
    return rec["_payload"]


def _public_attempt(rec: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if not k.startswith("_")}
    if "support" in out:
        out["support"] = {
            "gates": out["support"]["gates"],
            "summary_A": out["support"]["summary_A"],
            "summary_B": out["support"]["summary_B"],
        }
    if "matching" in out:
        m = out["matching"]
        out["matching"] = {
            "gates": m["gates"],
            "covariates": m["covariate_names"],
            "dropped_zero_variance": m["dropped_zero_variance"],
            "mean_distance": float(np.mean(m["match_distance"])),
            "median_distance": float(np.median(m["match_distance"])),
            "max_distance": float(np.max(m["match_distance"])),
            "k2_type_counts": m["k2_type_counts"],
            "coverage_gates": m["coverage_gates"],
        }
    return out


def build(out_root: Path | None = None, verbose: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    round_dir = Path(out_root) if out_root is not None else C.ROUND
    analysis = round_dir / "analysis"
    cache = round_dir / "cache"
    analysis.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    graph, labels = C.load_graph_only()
    assets = verify_assets(graph, labels)
    del labels
    gc.collect()
    C.json_dump(analysis / "asset_verification.json", assets)
    C.require(assets["all_pass"], "asset verification failed; structural search not run")

    sup, manifest = C.load_support()
    keys = C.load_keys()
    pe = dict(np.load(C.V0_PARTIAL_ENVS))
    ctx, verification = build_universe(graph, keys, sup, pe)

    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    search_start = time.perf_counter()
    stopped_reason = None
    for attempt in range(C.MAX_ATTEMPTS):
        if time.perf_counter() - search_start > C.SEARCH_BUDGET_SECONDS:
            stopped_reason = "budget"
            break
        pairs, meta = pair_attempt(ctx, attempt)
        rec = build_attempt(ctx, attempt, pairs, meta)
        attempts.append(rec)
        if rec["passed"]:
            selected = rec
            break
        del rec
        gc.collect()
    search_seconds = time.perf_counter() - search_start
    if selected is None and stopped_reason is None:
        if search_seconds > C.SEARCH_BUDGET_SECONDS:
            stopped_reason = "budget"

    passed = selected is not None and stopped_reason is None
    verdict = "PASS" if passed else "CROSSED_INTERVENTION_INFEASIBLE"

    feasibility = {
        "schema": "cst-v0-feasibility-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "verdict": verdict,
        "selected_attempt": int(selected["attempt"]) if selected is not None else None,
        "n_attempts_executed": len(attempts),
        "stopped_reason": stopped_reason,
        "search_seconds": float(search_seconds),
        "search_budget_seconds": C.SEARCH_BUDGET_SECONDS,
        "total_build_seconds": float(time.perf_counter() - t0),
        "universe": {
            "n_candidates": int(ctx["cand"].size),
            "candidate_rules": {
                "not_in_H_old": True, "root_degree_min": 2,
                "train_molecule_df": [C.KEY_DF_TRAIN_LO, C.KEY_DF_TRAIN_HI],
                "u_old_molecule_support_min": C.KEY_DF_U_OLD_MIN,
                "root_k1_train_molecule_support_min": C.ROOT_K1_TRAIN_MIN,
                "not_in_M": True,
            },
            "verification": verification,
        },
        "attempts": [_public_attempt(r) for r in attempts],
        "assets": {"path": C.repo_rel(analysis / "asset_verification.json"),
                   "sha256": C.sha256_file(analysis / "asset_verification.json"),
                   "all_pass": assets["all_pass"]},
        "git": C.git_state(),
    }
    C.json_dump(analysis / "feasibility_attempts.json", feasibility)
    C.log(f"[build] verdict={verdict} attempt={feasibility['selected_attempt']} "
          f"search={search_seconds:.1f}s total={feasibility['total_build_seconds']:.1f}s")
    if not passed:
        return feasibility

    payload = _selected_payload(selected)
    support = payload["support"]
    match = payload["match"]
    pairs = selected["pairs"]
    h_a = np.asarray(pairs, dtype=np.int64)[:, 0]
    h_b = np.asarray(pairs, dtype=np.int64)[:, 1]
    d_a = payload["d_a"]
    d_b = payload["d_b"]
    b0 = payload["b0"]
    f_a = payload["f_a"]
    f_b = payload["f_b"]

    # ---- committed molecular sets ----------------------------------------
    pids_A = np.asarray(sorted(p for h in payload["eval_A"] for p in payload["P_h_A"][h]),
                        dtype=np.int64)
    pids_B = np.asarray(sorted(p for h in payload["eval_B"] for p in payload["P_h_B"][h]),
                        dtype=np.int64)
    set_arrays = {
        "h_a": h_a, "h_b": h_b,
        "q_a": payload["q_a"], "q_b": payload["q_b"], "q_both": payload["q_both"],
        "q_background": payload["q_background"], "monitor": ctx["monitor"],
        "u_train": payload["u_train"], "b0": b0,
        "d_a": d_a, "d_b": d_b, "f_a": f_a, "f_b": f_b,
        "eval_A": np.asarray(payload["eval_A"], dtype=np.int64),
        "eval_B": np.asarray(payload["eval_B"], dtype=np.int64),
        "eval_pids_A": pids_A, "eval_pids_B": pids_B,
    }
    C.atomic_save_npz(analysis / "crossed_sets.npz", **set_arrays)
    C.atomic_save_npz(cache / "build.npz", **set_arrays,
                      contrast=payload["contrast"], score_a=payload["score_a"],
                      score_b=payload["score_b"],
                      match_distance=match["match_distance"])

    # ---- donor pair table -------------------------------------------------
    lines = ["pair_index,a_row,b_row,a_contrast,b_contrast,match_distance"]
    for i, (a, b) in enumerate(zip(d_a.tolist(), d_b.tolist())):
        ja = int(np.flatnonzero(payload["u_train"] == a)[0])
        jb = int(np.flatnonzero(payload["u_train"] == b)[0])
        lines.append(f"{i},{a},{b},{payload['contrast'][ja]:.10f},"
                     f"{payload['contrast'][jb]:.10f},{match['match_distance'][i]:.8f}")
    (analysis / "donor_pairs.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- definitions ------------------------------------------------------
    pair_records = []
    id2idx = ctx["id2idx"]
    root = ctx["k2_root"]
    df2_uold = ctx["df2_uold"]
    for i, (a, b) in enumerate(pairs):
        pair_records.append({
            "pair_index": i, "h_a": int(a), "h_b": int(b),
            "root_k1": int(root[id2idx[int(a)]]),
            "support_U_old_A": int(df2_uold[int(a)]), "support_U_old_B": int(df2_uold[int(b)]),
            "ratio": float(max(df2_uold[int(a)], df2_uold[int(b)])
                           / min(df2_uold[int(a)], df2_uold[int(b)])),
            "P_h_A": sorted(int(p) for p in ctx["Pcache"][int(a)]),
            "P_h_B": sorted(int(p) for p in ctx["Pcache"][int(b)]),
        })
    definitions = {
        "schema": "cst-v0-crossed-definitions-v1",
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "selected_attempt": int(selected["attempt"]),
        "attempt": selected["attempt"],
        "h_a": [int(x) for x in h_a.tolist()],
        "h_b": [int(x) for x in h_b.tolist()],
        "h_union": [int(x) for x in sorted(set(h_a.tolist()) | set(h_b.tolist()))],
        "pairs": pair_records,
        "root_multiset_A": sorted(int(root[id2idx[int(x)]]) for x in h_a.tolist()),
        "root_multiset_B": sorted(int(root[id2idx[int(x)]]) for x in h_b.tolist()),
        "P_h_A": {str(h): [int(p) for p in payload["P_h_A"][h]] for h in payload["eval_A"]},
        "P_h_B": {str(h): [int(p) for p in payload["P_h_B"][h]] for h in payload["eval_B"]},
        "evaluable_A": [int(x) for x in payload["eval_A"]],
        "evaluable_B": [int(x) for x in payload["eval_B"]],
        "sets": {k: int(v.size) for k, v in set_arrays.items()},
        "donor_pairs": {
            "n_pairs": int(d_a.size),
            "pairing_rule": "distance ascending, ties by A row id then B row id; greedy unused",
            "median_distance": float(np.median(match["match_distance"])),
            "max_distance": float(np.max(match["match_distance"])),
        },
        "definitions": {
            "k1": "(atom_type(v), sorted[(bond_type(v,u), atom_type(u))])",
            "k2": "(atom_type(v), sorted[(bond_type(v,u), k1(u))])",
            "partial": "p = (k1(root), sorted(branches(root) minus exactly one branch))",
            "dedup_rule": "branches are deduplicated before deletion; P(h) is a set",
            "containment": "a molecule contains p iff some real atom has k1(v)==k1(root) "
                           "and branch_multiset(v)==branch_multiset(p)+one branch",
            "P_h_A": "P(h) minus P_B_all, then remove DF_U==0",
            "P_h_B": "P(h) minus P_A_all, then remove DF_U==0",
        },
        "assets": {"asset_verification_sha256": C.sha256_file(analysis / "asset_verification.json"),
                   "keys_npz_sha256": C.EXPECTED["keys_npz_sha256"],
                   "support_sets_sha256": C.EXPECTED["support_sets_sha256"],
                   "partial_envs_sha256": C.EXPECTED["partial_envs_sha256"]},
        "sets_npz_sha256": C.sha256_file(analysis / "crossed_sets.npz"),
        "git": C.git_state(),
    }
    C.json_dump(analysis / "crossed_definitions.json", definitions)

    # ---- support audit ----------------------------------------------------
    support_audit = {
        "schema": "cst-v0-support-audit-v1",
        "created_utc": C.utcnow(),
        "selected_attempt": int(selected["attempt"]),
        "verdict": verdict,
        "gates": support["gates"],
        "summary_A": support["summary_A"],
        "summary_B": support["summary_B"],
        "per_key_A": support["per_key_A"],
        "per_key_B": support["per_key_B"],
        "excluded_dfU_zero": selected["gates"]["g5_evaluable_keys"]["excluded_dfU_zero"],
        "partial_union_overlap": selected["gates"]["g5_evaluable_keys"]["partial_union_overlap"],
        "input_sets_npz_sha256": C.sha256_file(analysis / "crossed_sets.npz"),
        "git": C.git_state(),
    }
    C.json_dump(analysis / "support_audit.json", support_audit)

    # ---- matching audit ---------------------------------------------------
    cov_arrays = {}
    for qname, block in match["coverage"].items():
        for fname, metrics in block.items():
            for metric, arr in metrics.items():
                cov_arrays[f"{qname}_{fname}_{metric}"] = np.asarray(arr, dtype=np.float64)
    C.atomic_save_npz(analysis / "query_coverage.npz", **cov_arrays)
    matching_audit = {
        "schema": "cst-v0-matching-audit-v1",
        "created_utc": C.utcnow(),
        "selected_attempt": int(selected["attempt"]),
        "verdict": verdict,
        "covariates": match["covariate_names"],
        "n_covariates": len(match["covariate_names"]),
        "dropped_zero_variance": match["dropped_zero_variance"],
        "fit_population": "U (new training candidate pool), structure only",
        "gates": match["gates"],
        "smd_donor_A_minus_B": {nm: float(v) for nm, v in
                                zip(match["covariate_names"], match["smd"])},
        "smd_F_A_minus_B": {nm: float(v) for nm, v in
                            zip(match["covariate_names"], match["smd_f"])},
        "smd_F_summary": {"median_abs": float(np.median(match["abs_smd_f"])),
                          "max_abs": float(np.max(match["abs_smd_f"]))},
        "match_distance": {"mean": float(np.mean(match["match_distance"])),
                           "median": float(np.median(match["match_distance"])),
                           "max": float(np.max(match["match_distance"])),
                           "min": float(np.min(match["match_distance"]))},
        "k2_type_counts": match["k2_type_counts"],
        "query_coverage": match["coverage_gates"],
        "query_coverage_npz": C.repo_rel(analysis / "query_coverage.npz"),
        "query_coverage_npz_sha256": C.sha256_file(analysis / "query_coverage.npz"),
        "note": "matching balances covariates; it never removes structural differences",
        "git": C.git_state(),
    }
    C.json_dump(analysis / "matching_audit.json", matching_audit)

    # ---- selected gate snapshot -----------------------------------------
    selected_snapshot = {
        "schema": "cst-v0-selected-gates-v1",
        "created_utc": C.utcnow(),
        "selected_attempt": int(selected["attempt"]),
        "verdict": verdict,
        "gates": selected["gates"],
        "sets": selected["sizes"],
        "feasibility_sha256": C.sha256_file(analysis / "feasibility_attempts.json"),
        "definitions_sha256": C.sha256_file(analysis / "crossed_definitions.json"),
        "support_audit_sha256": C.sha256_file(analysis / "support_audit.json"),
        "matching_audit_sha256": C.sha256_file(analysis / "matching_audit.json"),
    }
    C.json_dump(analysis / "selected_gates.json", selected_snapshot)
    C.log(f"[build] exported selected attempt {selected['attempt']} "
          f"F={f_a.size} donors={d_a.size} total={time.perf_counter() - t0:.1f}s")
    return feasibility


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["build"], nargs="?", default="build")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args(argv)
    build(Path(args.out_root) if args.out_root else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
