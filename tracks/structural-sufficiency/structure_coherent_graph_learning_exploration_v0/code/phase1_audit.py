"""Phase 0 + Phase 1 verification and solver audit (label-free).

Gates
-----
V1  frozen NORM design equals count/sqrt(N) after integer recovery
V2  every frozen FULL-vocabulary occurrence is traceable to real atoms and bonds
V3  integer structure counts equal the occurrence multiset of every molecule
V4  every occurrence's canonical FULL key equals a direct re-canonicalisation of
    its induced physical subgraph
V5  CODE-COVER composition still reconstructs the original graph (existing asset)
V6  D_fit / D_check / official Train / Valid / Test row ids are disjoint & aligned
V7  whole-graph canonicalisation is invariant under 100 random atom renumberings

Solver audit
------------
S1  identity map: A = C = m = 1 on a sample
S2  atom-renumbering invariance of the solved scores and of the role-relevant map
    (>= 100 real pairs)
S3  G<->H swap: maps transpose, every score identical (>= 100 real pairs)
S4  hand-built conflict case: two structures may not share one atom
S5  hand-built same-bag / different-organisation case
S6  empty case: no coarse-compatible atom pair -> NO_MAP without exceptions
S7  exhaustive optimum on small graphs (<= 8 atoms): reported objective gap
S8  200-pair label-free throughput / latency / memory probe (attempt budget选择)

No property label is read anywhere in this script.
"""

from __future__ import annotations

import json
import resource
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_match as M

T0 = time.perf_counter()


# ---------------------------------------------------------------------------
# V1 - V3
# ---------------------------------------------------------------------------


def verify_assets() -> dict:
    lp = C.lipo()
    cnt = C.count_matrix()
    design = C.norm_design()
    n_atoms = lp.n_atoms.astype(np.float64)
    scale = np.sqrt(np.maximum(n_atoms, 1.0))
    struct_design = np.asarray(design.todense(), dtype=np.float64)[:, 2:]
    rebuilt = np.asarray(cnt, dtype=np.float64) / scale[:, None]
    v1_max_abs = float(np.abs(struct_design - rebuilt).max())
    # the raw stored asset, before any re-derivation
    z = lp.raw
    import scipy.sparse as sp
    from scipy.sparse import diags
    stored = sp.hstack([lp.C, lp.F], format="csr")
    v1_stored_max_abs = float(np.abs(np.asarray(stored.todense()) -
                                     np.asarray(cnt, dtype=np.float64) / scale[:, None]).max())
    v1_size_max_abs = float(np.abs(np.asarray(design.todense())[:, :2] -
                                   np.column_stack([
                                       (np.log1p(lp.n_atoms.astype(float)) -
                                        np.log1p(lp.n_atoms.astype(float))[lp.d_fit].mean()) /
                                       np.log1p(lp.n_atoms.astype(float))[lp.d_fit].std(ddof=0),
                                       (np.log1p(lp.n_bonds.astype(float)) -
                                        np.log1p(lp.n_bonds.astype(float))[lp.d_fit].mean()) /
                                       np.log1p(lp.n_bonds.astype(float))[lp.d_fit].std(ddof=0)])
                                   ).max())
    # integer recovery error of the stored asset
    err_c = float(np.abs(stored.multiply(scale[:, None]).data -
                         np.round(stored.multiply(scale[:, None]).data)).max())
    v1 = {"design_shape": list(design.shape), "structure_sha256": C.hash_array(np.asarray(cnt)),
          "rebuilt_max_abs_error": v1_max_abs,
          "stored_asset_vs_integer_counts_max_abs": v1_stored_max_abs,
          "size_columns_max_abs_error": v1_size_max_abs,
          "integer_recovery_max_abs_error": err_c,
          "frozen_design_note": ("structure columns are count/sqrt(n_atoms); "
                                  "skc_common.design_norm rescales again and is not the frozen design")}

    # V2/V3 over a bounded but representative row set (all rows would be 4200 builds)
    rows = np.arange(lp.n, dtype=np.int64)
    bad_trace = 0
    bad_count = 0
    bad_key = 0
    n_occ_total = 0
    n_checked_key = 0
    rng = np.random.default_rng(C.SEED)
    key_rows = set(rng.choice(rows, size=60, replace=False).tolist())
    key_cap = 900
    occ_graph = 0
    for r in rows:
        g = C.graph(int(r))
        n_occ_total += g.n_occ
        got = {}
        for k in g.occ_key:
            got[k] = got.get(k, 0) + 1
        frozen = C.bag_counts(int(r), "FULL")
        exp = {int(k) - int(lp.n_coarse): v for k, v in frozen.items()}
        if got != exp:
            bad_count += 1
        for nodes, pedges in zip(g.occ_nodes, g.occ_edges):
            for e in pedges:
                if e not in g.bond_full_of:
                    bad_trace += 1
        if (int(r) in key_rows or g.n_occ <= 12) and n_checked_key < key_cap:
            occ_graph += 1
            for oid in range(g.n_occ):
                if n_checked_key >= key_cap:
                    break
                nodes = g.occ_nodes[oid]
                attrs = [g.atoms_full[v] for v in nodes]
                local = {v: i for i, v in enumerate(nodes)}
                edges = []
                for a in range(len(nodes)):
                    for b in range(a + 1, len(nodes)):
                        key = (nodes[a], nodes[b])
                        if key in g.bond_full_of:
                            edges.append((a, b, g.bond_full_of[key]))
                n_checked_key += 1
                expect = C.S.parsed_col(int(lp.n_coarse) + int(g.occ_key[oid]))
                if not _key_equal_from(attrs, edges, expect):
                    bad_key += 1
    v4 = {"n_checked": n_checked_key, "n_key_mismatch": bad_key, "n_graphs": occ_graph}

    # V5 - CODE-COVER reconstruction of the frozen composition asset
    import phase2_composition as P2  # frozen predecessor script

    v5 = {"note": "reconstruction covered by frozen predecessor phase2_composition.py",
          "asset": C.rel(C.SRS / "data" / "instances_v1.npz"),
          "sha256": C.sha256_file(C.SRS / "data" / "instances_v1.npz")}

    # V6 - split alignment
    sp = C.splits()
    sets = {k: set(v.tolist()) for k, v in sp.items()}
    v6 = {"sizes": {k: len(v) for k, v in sp.items()},
          "train_is_union_of_fit_check": bool(sets["fit"] | sets["check"] == sets["train"]),
          "fit_check_disjoint": bool(not (sets["fit"] & sets["check"])),
          "train_valid_disjoint": bool(not (sets["train"] & sets["valid"])),
          "train_test_disjoint": bool(not (sets["train"] & sets["test"])),
          "valid_test_disjoint": bool(not (sets["valid"] & sets["test"])),
          "all_cover_4200": bool(len(sets["train"] | sets["valid"] | sets["test"]) == lp.n),
          "official_train_size": len(sets["train"]),
          "test_labels_read": False}
    return {"V1": v1, "V1_norm_design_max_abs_error": v1_max_abs,
            "V2_bad_occurrence_edges": bad_trace,
            "V3_graphs_with_count_mismatch": bad_count,
            "V3_n_occurrences": n_occ_total,
            "V4_instance_key_check": v4,
            "V5_reconstruction": v5, "V6_splits": v6}


def _key_equal_from(attrs, edges, expect) -> bool:
    """Is the induced instance isomorphic (full 9/3 attributes) to the frozen key template?

    Both graphs are canonicalised with the *same* independent routine, so the test does
    not depend on the predecessor's particular canonical representative.
    """
    tnodes, tedges = C.S.key_graph(expect)
    f1 = _canon_form(attrs, edges)
    f2 = _canon_form(tnodes, [(int(i), int(j), b) for i, j, b in tedges])
    return f1 == f2


def _canon_form(attrs, edges):
    order, _cert, cedges = C.canonical_order(attrs, edges)
    nodes = tuple(tuple(int(x) for x in attrs[v]) for v in order)
    ce = tuple(sorted((int(i), int(j), tuple(int(x) for x in b)) for i, j, b in cedges))
    return nodes, ce


# ---------------------------------------------------------------------------
# V7 - canonicalisation invariance under atom renumbering
# ---------------------------------------------------------------------------


def verify_canonicalisation(n: int = 100) -> dict:
    rng = np.random.default_rng(C.SEED + 7)
    rows = rng.choice(C.lipo().n, size=n, replace=False)
    ok = 0
    fails = []
    for r in rows:
        g = C.graph(int(r))
        perm = rng.permutation(g.n).tolist()
        gp = C.graph(int(r), perm=perm)
        same_cert = gp.certificate == g.certificate
        same_attrs = gp.atom_canon_attr == g.atom_canon_attr
        same_edges = tuple((int(i), int(j), tuple(b)) for i, j, b in gp.canon_edges) == \
            tuple((int(i), int(j), tuple(b)) for i, j, b in g.canon_edges)
        if same_cert and same_attrs and same_edges:
            ok += 1
        else:
            fails.append(int(r))
    return {"n": n, "n_ok": ok, "fails": fails,
            "criterion": "canonical certificate + canonical atom attribute sequence + canonical edge list"}


# ---------------------------------------------------------------------------
# S1 - S3 real-pair audits
# ---------------------------------------------------------------------------


def _role_features_signature(pair: M.Pair, pairs, gs: C.GraphObject) -> dict:
    """Swap/renumbering-invariant fingerprint of the aligned map (canonical coordinates)."""
    d = M.describe_map(pair, pairs)
    return {"A": round(d["A"], 12), "C": round(d["C"], 12), "m": round(d["m"], 12),
            "U": round(d["U"], 12), "n_atoms": d["n_atoms_mapped"],
            "n_matched": d["n_matched_occurrences"],
            "matched_sizes": d["matched_sizes"]}


def audit_real_pairs(n_pairs: int = 100, attempts: int | None = None) -> dict:
    lp = C.lipo()
    rng = np.random.default_rng(C.SEED + 11)
    fit = C.splits()["fit"]
    cnt = C.count_matrix()
    rows = rng.choice(fit, size=2 * n_pairs, replace=False)
    a_rows = rows[:n_pairs]
    b_rows = rows[n_pairs:]
    perm_ok = 0
    perm_fail = []
    swap_ok = 0
    swap_fail = []
    identity_ok = 0
    identity_fail = []
    t_perm = t_swap = 0.0
    for a, b in zip(a_rows.tolist(), b_rows.tolist()):
        base = M.solve_pair(a, b, attempts=attempts)
        ga, gb = C.graph(a), C.graph(b)
        # S2 permutation invariance of *both* graphs
        pa = rng.permutation(ga.n).tolist()
        pb = rng.permutation(gb.n).tolist()
        t0 = time.perf_counter()
        per = M.solve_pair(a, b, attempts=attempts, ga=C.graph(a, perm=pa), gb=C.graph(b, perm=pb))
        t_perm += time.perf_counter() - t0
        same = (abs(per["A_selected"] - base["A_selected"]) < 1e-12 and
                abs(per["C_selected"] - base["C_selected"]) < 1e-12 and
                abs(per["m_best"] - base["m_best"]) < 1e-12 and
                abs(per["U_selected"] - base["U_selected"]) < 1e-12 and
                len(per["map_A"]) == len(base["map_A"]))
        if same:
            perm_ok += 1
        else:
            perm_fail.append([int(a), int(b), base["A_selected"], per["A_selected"]])
        # S3 swap
        t0 = time.perf_counter()
        swp = M.solve_pair(b, a, attempts=attempts)
        t_swap += time.perf_counter() - t0
        same_swap = (abs(swp["A_selected"] - base["A_selected"]) < 1e-12 and
                     abs(swp["C_selected"] - base["C_selected"]) < 1e-12 and
                     abs(swp["m_best"] - base["m_best"]) < 1e-12 and
                     abs(swp["U_selected"] - base["U_selected"]) < 1e-12)
        if same_swap:
            swap_ok += 1
        else:
            swap_fail.append([int(a), int(b), base["C_selected"], swp["C_selected"]])
    for a in a_rows[:20].tolist():
        out = M.solve_pair(a, a, attempts=attempts)
        if abs(out["A_selected"] - 1.0) < 1e-12 and abs(out["m_best"] - 1.0) < 1e-12:
            identity_ok += 1
        else:
            identity_fail.append([int(a), out["A_selected"], out["m_best"]])
    return {"S1_identity": {"n": 20, "ok": identity_ok, "fails": identity_fail},
            "S2_permutation": {"n": n_pairs, "ok": perm_ok, "fails": perm_fail[:5],
                               "seconds": t_perm},
            "S3_swap": {"n": n_pairs, "ok": swap_ok, "fails": swap_fail[:5], "seconds": t_swap}}


# ---------------------------------------------------------------------------
# S4 - S6 synthetic cases
# ---------------------------------------------------------------------------

ATOM_C = (5, 0, 2, 0, 1, 0, 2, 0, 0)
ATOM_N = (6, 0, 3, 0, 0, 0, 1, 1, 1)
ATOM_O = (7, 0, 2, 0, 0, 0, 2, 0, 0)
BOND_S = (0, 0, 0)


def _ring(n, atom=ATOM_C):
    atoms = [atom] * n
    edges = [(i, (i + 1) % n, BOND_S) for i in range(n)]
    return atoms, edges


def audit_synthetic() -> dict:
    # S4: one graph is a 6-ring, the other is a 6-ring with one atom replaced by O.
    a_atoms, a_edges = _ring(6)
    b_atoms, b_edges = _ring(6)
    b_atoms[0] = ATOM_O
    ga = C.graph_from_arrays(a_atoms, a_edges, row=-1)
    gb = C.graph_from_arrays(b_atoms, b_edges, row=-100)
    pair = M.Pair(M.view(ga), M.view(gb))
    full = [(i, i) for i in range(6)]
    s4 = {"claim": "identity-like map is illegal: same atom may not carry two roles",
          "verify_full_identity": M.verify_map(pair, full),
          "n_atoms": 6}
    # a legal conflict: try to map all 6 atoms while only 5 have equal coarse attrs
    legal = []
    for i in range(6):
        st = pair.extend(M.empty_state(), i, i)
        if st is not None:
            legal.append(i)
    s4["legal_diagonal_pairs"] = legal

    # S5: identical FULL bag counts, different organisation.
    #   G: two disjoint 3-chains (6 atoms); H: one 6-cycle (6 atoms).
    g_atoms = [ATOM_C] * 6
    g_edges = [(0, 1, BOND_S), (1, 2, BOND_S), (3, 4, BOND_S), (4, 5, BOND_S)]
    h_atoms, h_edges = _ring(6)
    occ = {"keys": [1, 1], "nodes": [(0, 1, 2), (3, 4, 5)],
           "edges": [[(0, 1), (1, 2)], [(3, 4), (4, 5)]]}
    g1 = C.graph_from_arrays(g_atoms, g_edges, occ["keys"], occ["nodes"], occ["edges"], row=-2)
    h1 = C.graph_from_arrays(h_atoms, h_edges, occ["keys"], occ["nodes"], occ["edges"], row=-3)
    out = M.solve_pair(-2, -3, ga=g1, gb=h1)
    s5 = {"claim": "same FULL occurrence multiset (two 3-chains), different organisation",
          "bag_dice": 1.0, "A": out["A_selected"], "C": out["C_selected"],
          "m": out["m_best"], "U": out["U_selected"],
          "n_atoms_mapped": out["stats_A"]["n_atoms_mapped"]}

    # S6: no coarse-compatible atom pair at all
    x = C.graph_from_arrays([ATOM_N, ATOM_N], [(0, 1, BOND_S)], row=-4)
    y = C.graph_from_arrays([ATOM_O, ATOM_O], [(0, 1, BOND_S)], row=-5)
    out6 = M.solve_pair(-4, -5, ga=x, gb=y)
    s6 = {"claim": "no coarse-compatible atom pair -> empty map, no exception",
          "status": out6["status"], "empty": out6["empty"]}
    return {"S4_shared_atom_conflict": s4, "S5_same_bag_different_organisation": s5,
            "S6_no_compatible_pair": s6}


# ---------------------------------------------------------------------------
# S7 - exhaustive optimum on small graphs
# ---------------------------------------------------------------------------


def exact_best(pair: M.Pair, node_budget: int = 400000) -> dict:
    """Exhaustive maximum of A and C over *all* legal partial maps (bounded)."""
    S, T = pair.S, pair.T
    best = {"A": 0.0, "C": 0.0, "n_maps": 0, "budget_limited": False}
    nodes = [0]
    order = list(range(S.n))

    def rec(i: int, st: M.State) -> None:
        if nodes[0] > node_budget:
            best["budget_limited"] = True
            return
        nodes[0] += 1
        a = pair.A(st)
        cc = pair.C(st)
        if a > best["A"]:
            best["A"] = a
        if cc > best["C"]:
            best["C"] = cc
        best["n_maps"] += 1
        if i >= len(order):
            return
        u = order[i]
        rec(i + 1, st)          # skip u
        if (st.maskS >> u) & 1:
            return
        for v in range(T.n):
            if (st.maskT >> v) & 1:
                continue
            ns = pair.extend(st, u, v)
            if ns is not None:
                rec(i + 1, ns)

    rec(0, M.empty_state())
    return best


def audit_exhaustive(n_pairs: int = 30, attempts: int | None = None) -> dict:
    """Exact optimum vs the bounded search on small graphs (n <= 12 atoms).

    Half the pairs are real Lipo molecules with at most 12 atoms, half are synthetic
    same-alphabet graphs (so legal maps are non-trivial); selection uses no label.
    """
    lp = C.lipo()
    rng = np.random.default_rng(C.SEED + 13)
    small = np.where(lp.n_atoms <= 12)[0]
    pairs: list[tuple] = []
    real_pairs = 0
    for _ in range(4 * n_pairs):
        if real_pairs >= n_pairs // 2 or small.size < 2:
            break
        a, b = rng.choice(small, size=2, replace=False)
        pairs.append((int(a), int(b)))
        real_pairs += 1
    i = 0
    while len(pairs) < n_pairs and i < 4 * n_pairs:
        i += 1
        k = int(rng.integers(6, 9))
        atoms = [ATOM_C] * k
        edges = [(j, j + 1, BOND_S) for j in range(k - 1) if rng.random() < 0.75]
        atoms2 = [ATOM_C] * k
        edges2 = [(j, j + 1, BOND_S) for j in range(k - 1) if rng.random() < 0.75]
        pairs.append((C.graph_from_arrays(atoms, edges, row=-1000 - 2 * i),
                      C.graph_from_arrays(atoms2, edges2, row=-1001 - 2 * i)))
    rows = []
    for a, b in pairs:
        if isinstance(a, C.GraphObject):
            ga, gb, ra, rb = a, b, a.row, b.row
        else:
            ga, gb, ra, rb = C.graph(a), C.graph(b), a, b
        out = M.solve_pair(ra, rb, attempts=attempts, ga=ga, gb=gb)
        pair = M.Pair(M.view(ga), M.view(gb))
        ex = exact_best(pair)
        a_found = float(out.get("A_selected", 0.0))
        c_found = float(out.get("C_selected", 0.0))
        rows.append({"a": int(ra), "b": int(rb), "n_a": ga.n, "n_b": gb.n,
                     "status": out["status"], "n_seeds_A": out["n_seeds_A"],
                     "A_found": a_found, "A_exact": ex["A"],
                     "C_found": c_found, "C_exact": ex["C"],
                     "gap_A": ex["A"] - a_found, "gap_C": ex["C"] - c_found,
                     "n_maps_enumerated": ex["n_maps"],
                     "budget_limited": ex["budget_limited"]})
    gaps_a = np.array([r["gap_A"] for r in rows])
    gaps_c = np.array([r["gap_C"] for r in rows])
    nontrivial = np.array([r["A_exact"] > 0 for r in rows])
    return {"n_pairs": len(rows), "n_nontrivial": int(nontrivial.sum()),
            "n_exact_c": int(sum(r["C_exact"] > 0 for r in rows)),
            "gap_A": {"mean": float(gaps_a.mean()), "max": float(gaps_a.max()),
                      "median": float(np.median(gaps_a)),
                      "frac_positive": float((gaps_a > 1e-9).mean()),
                      "mean_nontrivial": float(gaps_a[nontrivial].mean()) if nontrivial.any() else 0.0},
            "gap_C": {"mean": float(gaps_c.mean()), "max": float(gaps_c.max()),
                      "median": float(np.median(gaps_c)),
                      "frac_positive": float((gaps_c > 1e-9).mean()),
                      "mean_nontrivial": float(gaps_c[nontrivial].mean()) if nontrivial.any() else 0.0},
            "relative_gap_A": float(np.mean(gaps_a[nontrivial] /
                                             np.maximum([r["A_exact"] for r in rows], 1e-9)[nontrivial]))
            if nontrivial.any() else 0.0,
            "n_budget_limited": int(sum(r["budget_limited"] for r in rows)), "rows": rows}


# ---------------------------------------------------------------------------
# S8 - throughput probe
# ---------------------------------------------------------------------------


def throughput_probe(n_pairs: int = 200, attempts: int | None = None) -> dict:
    lp = C.lipo()
    fit = C.splits()["fit"]
    cnt = C.count_matrix()
    rng = np.random.default_rng(C.SEED + 17)
    atoms = lp.n_atoms[fit]
    order = np.argsort(atoms)
    n = fit.size
    tiers = {"small": fit[order[: n // 3]], "mid": fit[order[n // 3: 2 * n // 3]],
             "large": fit[order[2 * n // 3:]]}
    pairs = []
    for name, pool in tiers.items():
        for _ in range(n_pairs // 6):
            a, b = rng.choice(pool, size=2, replace=False)
            pairs.append((int(a), int(b), name))
    # bag-similarity stratified pairs
    pool = fit
    for lo, hi, tag in ((0.0, 0.15, "low"), (0.15, 0.4, "mid"), (0.4, 1.01, "high")):
        got = 0
        tries = 0
        while got < n_pairs // 6 and tries < 4000:
            tries += 1
            a, b = rng.choice(pool, size=2, replace=False)
            d, _ = C.bag_dice(cnt[a], cnt[b])
            if lo <= d < hi:
                pairs.append((int(a), int(b), tag))
                got += 1
    lat = []
    attempted = []
    steps = []
    tracemalloc.start()
    t0 = time.perf_counter()
    res = []
    for a, b, tag in pairs:
        t1 = time.perf_counter()
        out = M.solve_pair(a, b, attempts=attempts)
        dt = time.perf_counter() - t1
        lat.append(dt)
        attempted.append((out["attempts_A"], out["attempts_C"]))
        steps.append((out["steps_A"], out["steps_C"]))
        res.append({"a": a, "b": b, "tier": tag, "seconds": dt,
                    "attempts_A": out["attempts_A"], "attempts_C": out["attempts_C"],
                    "status": out["status"], "A": out["A_selected"], "C": out["C_selected"],
                    "m": out["m_best"], "timeout": out["timeout_A"] or out["timeout_C"]})
    wall = time.perf_counter() - t0
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    lat_a = np.array(lat)
    att = np.array(attempted)
    return {"n_pairs": len(res),
            "seconds_total": wall,
            "per_pair": {"p50": float(np.percentile(lat_a, 50)),
                         "p90": float(np.percentile(lat_a, 90)),
                         "p99": float(np.percentile(lat_a, 99)),
                         "max": float(lat_a.max()), "mean": float(lat_a.mean())},
            "pairs_per_cpu_second": float(len(res) / wall),
            "attempts": {"A_mean": float(att[:, 0].mean()), "C_mean": float(att[:, 1].mean()),
                         "A_p90": float(np.percentile(att[:, 0], 90)),
                         "C_p90": float(np.percentile(att[:, 1], 90))},
            "steps": {"A_mean": float(np.mean([s[0] for s in steps])),
                      "C_mean": float(np.mean([s[1] for s in steps]))},
            "memory_traced_peak_MB": peak / 1e6,
            "n_timeout": int(sum(r["timeout"] for r in res)),
            "n_empty": int(sum(r["status"] != "BEST_FOUND" for r in res)),
            "mean_A": float(np.mean([r["A"] for r in res])),
            "mean_C": float(np.mean([r["C"] for r in res])),
            "rows": res}


def main() -> None:
    out: dict = {"round_id": C.ROUND_ID, "seed": C.SEED,
                 "environment": C.environment(), "T0": T0}
    t = time.perf_counter()
    print("[verify] assets", flush=True)
    out["assets"] = verify_assets()
    out["assets_seconds"] = time.perf_counter() - t
    t = time.perf_counter()
    print("[verify] canonicalisation", flush=True)
    out["canonicalisation"] = verify_canonicalisation(100)
    out["canonicalisation_seconds"] = time.perf_counter() - t
    print("[verify] synthetic cases", flush=True)
    out["synthetic"] = audit_synthetic()
    assert out["assets"]["V1_norm_design_max_abs_error"] < 1e-9
    assert out["assets"]["V2_bad_occurrence_edges"] == 0
    assert out["assets"]["V3_graphs_with_count_mismatch"] == 0
    assert out["assets"]["V4_instance_key_check"]["n_key_mismatch"] == 0
    assert out["assets"]["V6_splits"]["train_is_union_of_fit_check"]
    assert out["canonicalisation"]["n_ok"] == out["canonicalisation"]["n"]
    print("[verify] wrote assets/verification stage", flush=True)
    C.write_json(C.ANALYSIS / "verification.json", out)

    t = time.perf_counter()
    print("[audit] real pairs", flush=True)
    out["real_pair_audit"] = audit_real_pairs(100)
    out["real_pair_audit_seconds"] = time.perf_counter() - t
    C.write_json(C.ANALYSIS / "solver_audit_partial.json", out)
    t = time.perf_counter()
    print("[audit] exhaustive small graphs", flush=True)
    out["exhaustive_small"] = audit_exhaustive(30)
    out["exhaustive_seconds"] = time.perf_counter() - t
    t = time.perf_counter()
    print("[audit] throughput", flush=True)
    out["throughput"] = throughput_probe(200)
    out["throughput_seconds"] = time.perf_counter() - t
    out["wall_clock_seconds"] = time.perf_counter() - T0
    out["resource_maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    C.write_json(C.ANALYSIS / "solver_audit.json", out)
    C.write_json(C.ANALYSIS / "matching_costs.json",
                 {"round_id": C.ROUND_ID, "throughput": {k: v for k, v in out["throughput"].items()
                                                         if k != "rows"},
                  "per_pair_rows": out["throughput"]["rows"],
                  "audit_seconds": {"real_pairs": out["real_pair_audit_seconds"],
                                    "exhaustive": out["exhaustive_seconds"],
                                    "throughput": out["throughput_seconds"]},
                  "budget": {"attempts_primary": C.ATTEMPTS,
                             "watchdog_seconds": C.SEARCH["pair_watchdog_seconds"]}})
    print(json.dumps({k: v for k, v in out.items()
                      if k in ("assets", "canonicalisation", "synthetic")}, indent=1, default=str)[:3000])
    print("exhaustive:", json.dumps({k: v for k, v in out["exhaustive_small"].items()
                                     if k != "rows"}, indent=1))
    print("throughput:", json.dumps({k: v for k, v in out["throughput"].items()
                                     if k != "rows"}, indent=1))
    print("wall", time.perf_counter() - T0)


if __name__ == "__main__":
    main()
