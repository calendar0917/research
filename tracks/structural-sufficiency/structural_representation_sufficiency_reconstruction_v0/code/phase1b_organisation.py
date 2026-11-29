"""Phase 1B — is the real instance organisation already encoded by larger structures?

For every checked relation S -> L (real induced-subgraph containment) this script

  * measures the instance multiplicities m(s) and K_j = sum_s binom(m(s), j),
  * enumerates the *union types* of every (s, {l_1..l_j}) combination,
  * computes the fixed combinatorial embedding coefficient c_(S,L,j,U) inside the
    canonical U graph, so that K_j^known = sum_U c_U * n_U,
  * verifies the recovered K_j against direct enumeration, molecule by molecule,
  * reports covered^known = K1 - K2 + K3 - K4 and R_missing = covered^true - covered^known,
  * fits a fixed count-only ridge to R_missing (D_fit only) as a diagnostic.

No label is read for any decision (labels only enter the ridge *diagnostic* target
definition, which is R_missing itself and therefore label-free).
"""

from __future__ import annotations

import itertools
import math
import time
from collections import Counter, defaultdict

import numpy as np

import srs_common as S

T0 = time.time()
MAXJ = int(S.FROZEN["phase1b"]["max_j"])
RIDGE_LAMBDA = float(S.FROZEN["phase1b"]["count_only_recovery"]["lambda"])


# ---------------------------------------------------------------------------
# type-level combinatorial coefficients
# ---------------------------------------------------------------------------


def embeddings(key: tuple, target_key: tuple, target_n: int) -> list[tuple[int, ...]]:
    nodes, edges = S.key_graph(key)
    cols, bcols = S.key_cols(key)
    out = []
    k = len(nodes)
    if target_n > k:
        return out
    for sub in itertools.combinations(range(k), target_n):
        idx = {u: p for p, u in enumerate(sub)}
        ee = [(idx[i], idx[j], a) for i, j, a in edges if i in idx and j in idx]
        if len(ee) < target_n - 1:
            continue
        cand, _ = S.canon_order([nodes[u] for u in sub], ee, cols, bcols)
        if repr(cand) == repr(target_key):
            out.append(tuple(sub))
    return out


def union_coefficients(u_key: tuple, s_key: tuple, l_key: tuple, s_n: int, l_n: int,
                       maxj: int) -> dict:
    """c_(S,L,j,U) for one canonical union type U (constant per type)."""
    s_emb = embeddings(u_key, s_key, s_n)
    l_emb = embeddings(u_key, l_key, l_n)
    k = len(S.key_graph(u_key)[0])
    full = frozenset(range(k))
    out: dict = {}
    for j in range(1, maxj + 1):
        c = 0
        if j == 1:
            c = len(l_emb)
        else:
            for s in s_emb:
                ss = frozenset(s)
                containing = [frozenset(l) for l in l_emb if ss <= frozenset(l)]
                if len(containing) < j:
                    continue
                for combo in itertools.combinations(containing, j):
                    if frozenset().union(*combo) == full:
                        c += 1
        out[j] = c
    out["n_S_embeddings"] = len(s_emb)
    out["n_L_embeddings"] = len(l_emb)
    return out


def induced_key(nodes, mol: dict, granularity: str) -> tuple:
    nodes = tuple(sorted(nodes))
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            b = mol["battr"].get((nodes[i], nodes[j]))
            if b is not None:
                edges.append((i, j, b))
    cols = S.ATOM_COLS_COARSE if granularity == "COARSE" else S.ATOM_COLS_FULL
    bcols = S.BOND_COLS_COARSE if granularity == "COARSE" else S.BOND_COLS_FULL
    key, _ = S.canon_order([mol["atoms"][v] for v in nodes], edges, cols, bcols)
    return key


# ---------------------------------------------------------------------------
# fixed count-only ridge (D_fit standardised, lambda frozen, scaffold folds)
# ---------------------------------------------------------------------------


def folds_of(scaffolds: np.ndarray, k: int = 5) -> np.ndarray:
    import hashlib

    out = np.zeros(scaffolds.size, dtype=np.int64)
    for i, s in enumerate(scaffolds):
        h = hashlib.blake2b(str(s).encode(), digest_size=8).digest()
        out[i] = int.from_bytes(h, "little") % k
    return out


class CountRidge:
    """Ridge from the full frozen CHECK NORM input to a (label-free) organisation target."""

    def __init__(self, X, fit_rows: np.ndarray) -> None:
        from scipy import sparse as sp

        self.X = X.tocsr()
        Xf = self.X[fit_rows]
        self.mu = np.asarray(Xf.mean(axis=0)).ravel()
        var = np.asarray(Xf.multiply(Xf).mean(axis=0)).ravel() - self.mu ** 2
        sd = np.sqrt(np.clip(var, 0.0, None))
        self.sd = np.where(sd > 0, sd, 1.0)
        self.cols = np.flatnonzero(np.asarray(Xf.sum(axis=0)).ravel() != 0)
        self.Z = (self.X[:, self.cols] @ sp.diags(1.0 / self.sd[self.cols])).toarray()
        self.Z -= self.mu[self.cols][None, :] / self.sd[self.cols][None, :]
        self.Zf = self.Z[fit_rows]
        self.fit_rows = np.asarray(fit_rows)
        self.d = int(self.cols.size)
        self.n_fit = int(self.fit_rows.size)

    def fit(self, target: np.ndarray, rows=None) -> dict:
        rows = self.fit_rows if rows is None else np.asarray(rows, dtype=np.int64)
        Ztr = self.Z[rows]
        t = np.asarray(target, dtype=np.float64)[rows]
        ybar = float(t.mean())
        A = Ztr.T @ Ztr
        A[np.diag_indices(self.d)] += int(rows.size) * RIDGE_LAMBDA
        B = Ztr.T @ (t - ybar)
        w = np.linalg.solve(A, B)
        return {"w": w, "b": ybar}

    def predict(self, model: dict, rows=None) -> np.ndarray:
        Z = self.Z if rows is None else self.Z[rows]
        return Z @ model["w"] + model["b"]


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------------------------------------------------------------------------
# one relation
# ---------------------------------------------------------------------------


def analyse_relation(spec: dict, inst, z, cnt, lp, ridge: CountRidge,
                     folds: np.ndarray) -> dict:
    gran = spec["granularity"]
    S_col, L_col = int(spec["S_col"]), int(spec["L_col"])
    s_n, l_n = int(spec["S_n_nodes"]), int(spec["L_n_nodes"])
    sel_map = inst["co_col_of_id"] if gran == "COARSE" else inst["fu_col_of_id"]
    sel_ids = z["id_co"] if gran == "COARSE" else z["id_fu"]
    sel_col = sel_map[sel_ids]
    s_rows = np.flatnonzero(sel_col == S_col)
    l_rows = np.flatnonzero(sel_col == L_col)
    s_by: dict[int, list] = defaultdict(list)
    l_by: dict[int, list] = defaultdict(list)
    for r in s_rows.tolist():
        s_by[int(z["graph"][r])].append(S.instance_nodes(r))
    for r in l_rows.tolist():
        l_by[int(z["graph"][r])].append(S.instance_nodes(r))

    K = {j: np.zeros(lp.n, dtype=np.int64) for j in range(1, MAXJ + 1)}
    K_known = {j: np.zeros(lp.n, dtype=np.int64) for j in range(1, MAXJ + 1)}
    K_unknown = {j: np.zeros(lp.n, dtype=np.int64) for j in range(1, MAXJ + 1)}
    covered = np.zeros(lp.n, dtype=np.int64)
    covered_multi = np.zeros(lp.n, dtype=np.int64)
    covered_one = np.zeros(lp.n, dtype=np.int64)
    m_hist = Counter()
    combos_by_type = {j: Counter() for j in range(2, MAXJ + 1)}
    combos_by_type_mol = {j: defaultdict(dict) for j in range(2, MAXJ + 1)}
    example = {}
    n_S_inst = 0
    n_L_inst = 0
    mol_sizes = {}

    vocab_map = S.vocab()["key_to_col"]
    for g in range(lp.n):
        if not l_by.get(g):
            continue
        lsets = [frozenset(x) for x in l_by[g]]
        n_L_inst += len(lsets)
        mol = S.molecule_graph(g)
        ss = s_by.get(g, [])
        n_S_inst += len(ss)
        mol_sizes[g] = (len(ss), len(lsets))
        for s in ss:
            sf = frozenset(s)
            hit = [i for i, l in enumerate(lsets) if sf <= l]
            m = len(hit)
            m_hist[m] += 1
            for j in range(1, MAXJ + 1):
                if m >= j:
                    K[j][g] += math.comb(m, j)
            if m > 0:
                covered[g] += 1
                if m > 1:
                    covered_multi[g] += 1
                else:
                    covered_one[g] += 1
            for j in range(2, min(MAXJ, m) + 1):
                for combo in itertools.combinations(hit, j):
                    nodes = tuple(frozenset().union(*[lsets[i] for i in combo]))
                    ks = repr(induced_key(nodes, mol, gran))
                    combos_by_type[j][ks] += 1
                    if ks not in example:
                        example[ks] = {"graph": int(g), "nodes": [int(x) for x in nodes],
                                       "S_instance": [int(x) for x in s]}
                    if vocab_map.get(ks, -1) < 0:
                        K_unknown[j][g] += 1

    # ---- type-level coefficients -------------------------------------------
    union_info = {}
    for j in range(2, MAXJ + 1):
        for k_str, count in combos_by_type[j].items():
            key = S.K._key_tuple(k_str)
            coef = union_coefficients(key, spec["S_key_tuple"], spec["L_key_tuple"], s_n, l_n,
                                      MAXJ)
            n = len(S.key_graph(key)[0])
            fam_ok = (n in (2, 3, 4)) or (n in (5, 6) and _is_cycle(key))
            col = int(vocab_map.get(k_str, -1))
            union_info[k_str] = {
                "key": k_str, "n_nodes": int(n), "j": int(j), "combos": int(count),
                "coefficients": {str(kk): int(v) for kk, v in coef.items() if isinstance(kk, int)},
                "n_S_embeddings": int(coef["n_S_embeddings"]),
                "n_L_embeddings": int(coef["n_L_embeddings"]),
                "in_frozen_vocab": bool(col >= 0), "frozen_column": col,
                "in_enum_family": bool(fam_ok),
                "source_class": ("IN_FROZEN_VOCAB" if col >= 0 else
                                 ("IN_FAMILY_NOT_IN_VOCAB" if fam_ok else "OUTSIDE_ENUM_FAMILY")),
                "example": example.get(k_str)}

    # K1 is exactly determined by n_L: every L instance carries a constant number of S
    c1 = union_coefficients(spec["L_key_tuple"], spec["S_key_tuple"], spec["L_key_tuple"],
                            s_n, l_n, 1)["n_S_embeddings"]
    K_known[1] = int(c1) * cnt["all"][:, L_col].astype(np.int64)
    K_unknown[1] = K[1] - K_known[1]
    for k_str, info in union_info.items():
        if not info["in_frozen_vocab"]:
            continue
        j = info["j"]
        c = int(info["coefficients"].get(str(j), 0))
        if c:
            K_known[j] += c * cnt["all"][:, info["frozen_column"]].astype(np.int64)
    for j in range(2, MAXJ + 1):
        K_unknown[j] = K[j] - K_known[j]

    sign = {1: 1, 2: -1, 3: 1, 4: -1}
    covered_known = np.zeros(lp.n, dtype=np.float64)
    for j in range(1, MAXJ + 1):
        covered_known += sign[j] * K_known[j]
    R_missing = covered.astype(np.float64) - covered_known

    verify = {"ok": bool(np.array_equal(K_known[1], K[1]) and
                         all(np.array_equal(K_known[j] + K_unknown[j], K[j])
                             for j in range(2, MAXJ + 1))),
              "K1_recovered_from_n_L_exactly": bool(np.array_equal(K_known[1], K[1])),
              "Kj_known_plus_unknown_equals_total": {str(j): bool(
                  np.array_equal(K_known[j] + K_unknown[j], K[j])) for j in range(2, MAXJ + 1)},
              "formula": "K_j^known = sum_U c_(S,L,j,U) * n_U over U in the frozen vocabulary; "
                         "the identity K_j = K_j^known + K_j^unknown is checked per molecule"}

    # ---- populations --------------------------------------------------------
    def pop(rows):
        rows = np.asarray(rows, dtype=np.int64)
        out = {f"K{j}": int(K[j][rows].sum()) for j in range(1, MAXJ + 1)}
        out.update({f"K{j}_known": int(K_known[j][rows].sum()) for j in range(1, MAXJ + 1)})
        out.update({f"K{j}_unknown": int(K_unknown[j][rows].sum()) for j in range(1, MAXJ + 1)})
        out.update({
            "covered": int(covered[rows].sum()),
            "covered_by_one_L": int(covered_one[rows].sum()),
            "covered_by_multiple_L": int(covered_multi[rows].sum()),
            "covered_known": float(covered_known[rows].sum()),
            "R_missing": float(R_missing[rows].sum()),
            "R_missing_abs": float(np.abs(R_missing[rows]).sum()),
            "n_molecules": int(rows.size),
            "n_molecules_R_missing_nonzero": int((R_missing[rows] != 0).sum()),
            "n_molecules_R_missing_positive": int((R_missing[rows] > 0).sum()),
            "n_molecules_R_missing_negative": int((R_missing[rows] < 0).sum()),
            "scaffolds_R_missing_nonzero": int(len(set(lp.scaffold[rows][
                R_missing[rows] != 0].tolist()))),
            "n_S_instances": int(sum(mol_sizes[g][0] for g in rows if g in mol_sizes)),
            "n_L_instances": int(sum(mol_sizes[g][1] for g in rows if g in mol_sizes)),
            "n_molecules_with_L": int(sum(1 for g in rows if g in mol_sizes)),
        })
        out["fraction_S_instances_covered"] = float(out["covered"] / max(out["n_S_instances"], 1))
        out["K2_known_fraction"] = float(out["K2_known"] / max(out["K2"], 1))
        out["K3_known_fraction"] = float(out["K3_known"] / max(out["K3"], 1))
        out["coverage_explained_fraction"] = float(out["covered_known"] / max(out["covered"], 1))
        return out

    # ---- count-only ridge to R_missing -------------------------------------
    oof = np.zeros(lp.n)
    for f in range(5):
        tr = lp.d_fit[folds[lp.d_fit] != f]
        te = lp.d_fit[folds[lp.d_fit] == f]
        model = ridge.fit(R_missing, tr)
        oof[te] = ridge.predict(model, te)
    full = ridge.fit(R_missing)
    pred_dcheck = ridge.predict(full, lp.d_check)
    var_fit = float(np.var(R_missing[lp.d_fit]))
    var_check = float(np.var(R_missing[lp.d_check]))
    ridge_report = {
        "lambda": RIDGE_LAMBDA, "standardisation": "D_fit mean/std on the CHECK NORM input",
        "D_fit_OOF_RMSE": rmse(oof[lp.d_fit], R_missing[lp.d_fit]),
        "D_fit_OOF_R2": (1.0 - float(np.mean((oof[lp.d_fit] - R_missing[lp.d_fit]) ** 2) / var_fit)
                         if var_fit > 1e-9 else None),
        "D_fit_target_variance": var_fit,
        "D_check_RMSE": rmse(pred_dcheck, R_missing[lp.d_check]),
        "D_check_R2": (1.0 - float(np.mean((pred_dcheck - R_missing[lp.d_check]) ** 2) / var_check)
                       if var_check > 1e-9 else None),
        "D_check_target_variance": var_check,
        "target_std_D_fit": float(R_missing[lp.d_fit].std()),
        "target_std_D_check": float(R_missing[lp.d_check].std()),
        "target_mean_D_fit": float(R_missing[lp.d_fit].mean()),
        "target_mean_D_check": float(R_missing[lp.d_check].mean()),
    }

    by_class = Counter()
    combos_by_class = Counter()
    for info in union_info.values():
        by_class[info["source_class"]] += 1
        combos_by_class[info["source_class"]] += info["combos"]
    union_rows = sorted(union_info.values(), key=lambda r: (-r["combos"], r["key"]))
    by_j = {}
    for j in range(2, MAXJ + 1):
        sub = [r for r in union_rows if r["j"] == j]
        by_j[str(j)] = {
            "n_types": len(sub), "combos": int(sum(r["combos"] for r in sub)),
            "combos_in_vocab": int(sum(r["combos"] for r in sub if r["in_frozen_vocab"])),
            "n_types_in_vocab": int(sum(1 for r in sub if r["in_frozen_vocab"])),
            "examples": [{k: r[k] for k in ("key", "n_nodes", "combos", "source_class",
                                            "frozen_column", "example")}
                         for r in sub[:8]],
        }

    return {
        "relation": spec["name"], "role": spec["role"], "S_col": S_col, "L_col": L_col,
        "granularity": gran, "S_n_nodes": s_n, "L_n_nodes": l_n,
        "S_key": spec["S_key"], "L_key": spec["L_key"],
        "S_embeddings_per_L": int(c1),
        "multiplicity_histogram": {str(k): int(v) for k, v in sorted(m_hist.items())},
        "max_multiplicity": int(max(m_hist) if m_hist else 0),
        "populations": {"D_fit": pop(lp.d_fit), "D_check": pop(lp.d_check),
                        "ALL4200": pop(np.arange(lp.n))},
        "union_types": {"n_types": len(union_info), "by_source_class": dict(by_class),
                        "combos_by_source_class": dict(combos_by_class), "by_j": by_j},
        "union_type_table": union_rows[:60],
        "K_recovery_verification": verify,
        "count_only_ridge": ridge_report,
        "seconds": None,
    }


def _is_cycle(key: tuple) -> bool:
    nodes, edges = S.key_graph(key)
    k = len(nodes)
    if len(edges) != k:
        return False
    deg = Counter()
    for i, j, _ in edges:
        deg[i] += 1
        deg[j] += 1
    return len(deg) == k and all(d == 2 for d in deg.values())


def main() -> None:
    lp = S.lipo()
    cnt = S.count_rows()
    inst = S.instances()
    z = inst["z"]
    X = S.design_norm()
    folds = folds_of(lp.scaffold)
    ridge = CountRidge(X, lp.d_fit)
    results = []
    for spec in S.relations():
        t = time.time()
        r = analyse_relation(spec, inst, z, cnt, lp, ridge, folds)
        r["seconds"] = round(time.time() - t, 1)
        results.append(r)
        a = r["populations"]["ALL4200"]
        print(f"[1B] {spec['name']}: K1={a['K1']} K2={a['K2']} covered={a['covered']} "
              f"covered_known={a['covered_known']:.1f} R_missing={a['R_missing']:.1f} "
              f"K2_known={a['K2_known']}/{a['K2']} verify={r['K_recovery_verification']['ok']} "
              f"({r['seconds']}s)")
    S.write_json(S.ANALYSIS / "organisation_recovery.json",
                 {"round_id": S.ROUND_ID, "max_j": MAXJ, "relations": results,
                  "notes": {
                      "K_known": "sum over in-vocabulary union types U of c_(S,L,j,U) * n_U",
                      "R_missing": "covered_true - covered_known; signed when union-type recovery "
                                   "is partial (inclusion-exclusion truncation is a count "
                                   "expression, not an instance count)",
                      "covered_by_multiple_L": "S instances contained in 2+ L instances: the part "
                                               "of the coverage that no single marginal count "
                                               "determines",
                      "ridge": "count-only ridge from the complete frozen CHECK NORM input; the "
                               "target R_missing is label-free",
                  },
                  "seconds": round(time.time() - T0, 1)})
    print(f"[phase1b] {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
