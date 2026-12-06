"""Stage B/C: real interaction statistics and the frozen relation probes.

Models are scientific probes, not an architecture: B0 (zero interaction),
B1 (edit-pair identity with support shrinkage), LOCAL (content / local
environment only), REL (LOCAL + real two-port relation descriptors) and
REL-NULL (REL with the relation block permuted inside frozen strata).

The Ridge recipe is frozen: target ``I_true / scale_I``, Fit-only standardisation
and vocabularies, unpenalised intercept, lambda = 0.01 on the weighted mean
squared error, every core carrying the same total weight.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import tgs_common as C

RNG = np.random.default_rng(C.SEED)


# ---------------------------------------------------------------------------
# feature construction
# ---------------------------------------------------------------------------

def _json(v: Any) -> dict:
    if isinstance(v, dict):
        return v
    try:
        return json.loads(v) if isinstance(v, str) else {}
    except Exception:
        return {}


def base_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for r in df.to_dict("records"):
        r["core_atom_types"] = _json(r.get("core_atom_types"))
        r["path_atoms"] = _json(r.get("path_atoms"))
        r["path_bonds"] = _json(r.get("path_bonds"))
        r["path_triples"] = _json(r.get("path_triples"))
        r["port_atom_types"] = _json(r.get("port_atom_types"))
        r["port_degrees"] = _json(r.get("port_degrees"))
        r["port_onehop"] = _json(r.get("port_onehop"))
        out.append(r)
    return out


def numeric_base(rows: list[dict[str, Any]]) -> tuple[list[list[float]], list[str]]:
    names = ["n_S0", "n_S1", "n_T0", "n_T1", "dS_n", "dT_n", "core_n_atoms",
             "core_n_bonds", "port_deg_1", "port_deg_2"]
    mat = []
    for r in rows:
        mat.append([
            r["n_S0"], r["n_S1"], r["n_T0"], r["n_T1"],
            r["n_S1"] - r["n_S0"], r["n_T1"] - r["n_T0"],
            r["core_n_atoms"], r["core_n_bonds"],
            float(r["port_degrees"][0]), float(r["port_degrees"][1]),
        ])
    return mat, names


def categorical_base(rows: list[dict[str, Any]]) -> list[list[str]]:
    out = []
    for r in rows:
        feats = [f"E1={r['E1']}", f"E2={r['E2']}", f"PAIR={r['edit_pair']}"]
        feats += [f"P1A={r['port_atom_types'][0]}", f"P2A={r['port_atom_types'][1]}"]
        for i, oh in enumerate(r["port_onehop"]):
            for k, v in oh.items():
                feats.append(f"OH{i}={k}")
        for k, v in r["core_atom_types"].items():
            feats.append(f"CAT={k}")
        out.append(feats)
    return out


def relation_features(rows: list[dict[str, Any]]) -> tuple[list[list[float]], list[str], list[list[str]]]:
    num, names = [], ["rel_d", "rel_log1p_paths", "rel_same_bcc"]
    cat: list[list[str]] = []
    for r in rows:
        num.append([float(r["d"]), float(r["log1p_paths"]), float(bool(r["same_biconnected"]))])
        feats = [f"DBIN={r['d_bin']}", f"PAIRxDBIN={r['edit_pair']}|{r['d_bin']}"]
        for k, v in r["path_atoms"].items():
            feats.append(f"PATM={k}")
        for k, v in r["path_bonds"].items():
            feats.append(f"PBND={k}")
        for k, v in r["path_triples"].items():
            feats.append(f"PTRI={k}")
        cat.append(feats)
    return num, names, cat


def build_matrix(
    rows: list[dict[str, Any]], vocab: dict[str, list[str]] | None
) -> tuple[np.ndarray, np.ndarray, list[list[str]], dict[str, list[str]], list[str]]:
    """Dense matrix: [intercept] + scaled numeric + one-hot categorical."""
    nb, nn = numeric_base(rows)
    cb = categorical_base(rows)
    rn, rnn, rc = relation_features(rows)
    num = np.asarray([a + b for a, b in zip(nb, rn)], dtype=np.float64)
    names = nn + rnn
    cats = [c + d for c, d in zip(cb, rc)]
    if vocab is None:
        vocab = {}
        for j in range(len(cats[0]) if cats else 0):
            vocab[str(j)] = []
        cols = sorted({f for row in cats for f in row})
        vocab = {"_all": cols}
    cols = vocab["_all"]
    pos = {c: i for i, c in enumerate(cols)}
    X = np.zeros((len(rows), 1 + num.shape[1] + len(cols)), dtype=np.float64)
    X[:, 0] = 1.0
    X[:, 1:1 + num.shape[1]] = num
    for i, row in enumerate(cats):
        for f in row:
            j = pos.get(f)
            if j is not None:
                X[i, 1 + num.shape[1] + j] = 1.0
    return X, num, cats, vocab, names


def scale_fit(num_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = num_fit.mean(axis=0)
    sd = num_fit.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return mu, sd


# ---------------------------------------------------------------------------
# Ridge
# ---------------------------------------------------------------------------

def fit_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    from sklearn.linear_model import Ridge

    n = X.shape[0]
    w = np.asarray(w, dtype=np.float64)
    w = w / w.mean() if w.mean() > 0 else np.ones_like(w)
    model = Ridge(alpha=lam * n, fit_intercept=False, solver="auto")
    model.fit(X, y, sample_weight=w)
    return np.asarray(model.coef_, dtype=np.float64)


def predict(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return X @ coef


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def core_equal_mae(y: np.ndarray, p: np.ndarray, core: np.ndarray) -> float:
    mae = np.abs(y - p)
    out = []
    for c in np.unique(core):
        m = core == c
        out.append(mae[m].mean())
    return float(np.mean(out))


def pair_macro_mae(y: np.ndarray, p: np.ndarray, pair: np.ndarray) -> float:
    mae = np.abs(y - p)
    out = [mae[pair == k].mean() for k in np.unique(pair)]
    return float(np.mean(out)) if out else float("nan")


def safe_corr(a: np.ndarray, b: np.ndarray, kind: str = "pearson") -> float:
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    if kind == "pearson":
        return float(np.corrcoef(a, b)[0, 1])
    return float(stats.spearmanr(a, b).statistic)


def direction_accuracy(y: np.ndarray, p: np.ndarray, floor: float) -> float:
    m = np.abs(y) >= floor
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(y[m]) == np.sign(p[m])))


def metrics(y: np.ndarray, p: np.ndarray, core: np.ndarray, pair: np.ndarray, floor: float) -> dict:
    mae = np.abs(y - p)
    return {
        "mae": float(mae.mean()),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "core_equal_mae": core_equal_mae(y, p, core),
        "pair_macro_mae": pair_macro_mae(y, p, pair),
        "pearson": safe_corr(y, p, "pearson"),
        "spearman": safe_corr(y, p, "spearman"),
        "direction_accuracy": direction_accuracy(y, p, floor),
        "n": int(y.size),
        "n_cores": int(np.unique(core).size),
    }


def paired_core_bootstrap(
    y: np.ndarray, pa: np.ndarray, pb: np.ndarray, core: np.ndarray, n_boot: int = C.BOOTSTRAP
) -> dict:
    """Bootstrap over cores; returns CI of MAE(b) - MAE(a) (negative = a better)."""
    cores = np.unique(core)
    ea = defaultdict(list)
    eb = defaultdict(list)
    for i, c in enumerate(core):
        ea[c].append(abs(y[i] - pa[i]))
        eb[c].append(abs(y[i] - pb[i]))
    arr_a = np.asarray([np.mean(ea[c]) for c in cores])
    arr_b = np.asarray([np.mean(eb[c]) for c in cores])
    rng = np.random.default_rng(C.SEED)
    idx = rng.integers(0, len(cores), size=(n_boot, len(cores)))
    diffs = arr_b[idx].mean(axis=1) - arr_a[idx].mean(axis=1)
    return {
        "delta_mae": float(arr_b.mean() - arr_a.mean()),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "n_cores": int(len(cores)),
    }


# ---------------------------------------------------------------------------
# NULL permutation of the relation block
# ---------------------------------------------------------------------------

def permute_relation(
    num_rel: np.ndarray, cats_rel: list[list[str]], rows: list[dict[str, Any]]
) -> tuple[np.ndarray, list[list[str]], dict]:
    """Cycle the relation block inside (edit_pair, core-size-bin) strata."""
    strata: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        strata[f"{r['edit_pair']}|{C.core_size_bin(int(r['core_n_atoms']))}"].append(i)
    perm = np.arange(len(rows))
    changed = 0
    cross_core = 0
    covered = 0
    for key, idx in sorted(strata.items()):
        if len(idx) < 2:
            continue
        idx = sorted(idx, key=lambda i: (C.key_hash(rows[i]["core_group_key"] + key), i))
        src = idx[1:] + idx[:1]
        for dst, s in zip(idx, src):
            # prefer a source from a different core
            if rows[s]["core_group_key"] == rows[dst]["core_group_key"] and len(idx) > 2:
                for s2 in idx:
                    if rows[s2]["core_group_key"] != rows[dst]["core_group_key"]:
                        s = s2
                        break
            perm[dst] = s
            covered += 1
            if rows[s]["core_group_key"] != rows[dst]["core_group_key"]:
                cross_core += 1
    out_num = num_rel[perm]
    out_cats = [cats_rel[s] for s in perm]
    # how many destination rows actually received a different relation vector
    zero = 0
    for dst in range(len(rows)):
        s = perm[dst]
        if np.allclose(num_rel[dst], num_rel[s]) and cats_rel[dst] == cats_rel[s]:
            zero += 1
    diag = {
        "n_rows": int(len(rows)),
        "covered_rows": int(covered),
        "covered_fraction": float(covered / max(len(rows), 1)),
        "cross_core_fraction": float(cross_core / max(covered, 1)),
        "nonzero_change_fraction": float(1.0 - zero / max(len(rows), 1)),
        "n_strata": int(len(strata)),
        "n_strata_ge2": int(sum(1 for v in strata.values() if len(v) >= 2)),
    }
    diag["LOW_RELATION_NULL_POWER"] = bool(diag["nonzero_change_fraction"] < 0.5)
    return out_num, out_cats, diag


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def run(tag: str) -> dict[str, Any]:
    path = C.ANALYSIS_DIR / ("rectangle_labeled.csv" if tag == "pcqm_train"
                             else f"rectangle_labeled_{tag}.csv")
    df = pd.read_csv(path)
    rows = base_rows(df)
    y = np.asarray([r["I_true"] for r in rows], dtype=np.float64)
    core = np.asarray([r["core_group_key"] for r in rows])
    pair = np.asarray([r["edit_pair"] for r in rows])
    split = np.asarray([r["split"] for r in rows])
    fit_m, chk_m = split == "Fit", split == "Check"

    scale_I = max(float(np.mean(np.abs(y[fit_m]))), 1e-8)
    floor = 0.05 * scale_I

    # vocabularies and scaling come from Fit only
    _, num_fit_all, cat_fit_all, vocab, names = build_matrix([r for r in rows if r["split"] == "Fit"], None)
    mu, sd = scale_fit(num_fit_all)
    X_all, num_all, cat_all, _, _ = build_matrix(rows, vocab)
    n_num = num_all.shape[1]
    X_all[:, 1:1 + n_num] = (num_all - mu) / sd

    # equal weight per core inside Fit
    w_fit = np.zeros(len(rows))
    for c in np.unique(core[fit_m]):
        m = fit_m & (core == c)
        w_fit[m] = 1.0 / m.sum()

    # B1: shrunk edit-pair median
    pair_fit_core: dict[str, set[str]] = defaultdict(set)
    pair_fit_vals: dict[str, list[float]] = defaultdict(list)
    for r, m in zip(rows, fit_m):
        if m:
            pair_fit_core[r["edit_pair"]].add(r["core_group_key"])
            pair_fit_vals[r["edit_pair"]].append(r["I_true"])
    b1_map = {}
    for p, vals in pair_fit_vals.items():
        n_pair = len(pair_fit_core[p])
        b1_map[p] = n_pair / (n_pair + 5.0) * float(np.median(vals))

    y_norm = y / scale_I
    preds: dict[str, np.ndarray] = {"B0": np.zeros_like(y)}
    preds["B1"] = np.asarray([b1_map.get(p, 0.0) for p in pair])

    # LOCAL / REL / NULL
    X_local = X_all.copy()
    X_local[:, 1 + n_num - 3:] = 0.0  # drop relation numeric columns
    rel_cols = [c for c in vocab["_all"] if c.startswith(("DBIN=", "PAIRxDBIN=", "PATM=", "PBND=", "PTRI="))]
    keep = np.ones(len(vocab["_all"]), dtype=bool)
    for c in rel_cols:
        keep[vocab["_all"].index(c)] = False
    X_local[:, 1 + n_num:] = X_all[:, 1 + n_num:] * keep
    coef_local = fit_ridge(X_local[fit_m], y_norm[fit_m], w_fit[fit_m], C.RIDGE_LAMBDA)
    preds["LOCAL"] = predict(X_all, coef_local) * scale_I

    num_rel = np.asarray(
        [[float(r["d"]), float(r["log1p_paths"]), float(bool(r["same_biconnected"]))] for r in rows]
    )
    cats_rel = [relation_features([r])[2][0] for r in rows]
    coef_rel = fit_ridge(X_all[fit_m], y_norm[fit_m], w_fit[fit_m], C.RIDGE_LAMBDA)
    preds["REL"] = predict(X_all, coef_rel) * scale_I

    # NULL: permute the relation block independently inside each role
    X_null = X_all.copy()
    null_diag = {}
    for role in ("Fit", "Check"):
        m = split == role
        sub_idx = np.flatnonzero(m)
        sub_rows = [rows[i] for i in sub_idx]
        # standardised relation numerics are in X_null already
        rn = (num_rel[sub_idx] - mu[n_num - 3:]) / sd[n_num - 3:]
        rc = [cats_rel[i] for i in sub_idx]
        rn2, rc2, diag = permute_relation(rn, rc, sub_rows)
        null_diag[role] = diag
        X_null[np.ix_(sub_idx, np.arange(1 + n_num - 3, 1 + n_num))] = rn2
        pos = {c: i for i, c in enumerate(vocab["_all"])}
        for k, i in enumerate(sub_idx):
            for c in rel_cols:
                j = pos.get(c)
                if j is not None:
                    X_null[i, 1 + n_num + j] = 0.0
            for f in rc2[k]:
                j = pos.get(f)
                if j is not None:
                    X_null[i, 1 + n_num + j] = 1.0
    coef_null = fit_ridge(X_null[fit_m], y_norm[fit_m], w_fit[fit_m], C.RIDGE_LAMBDA)
    preds["REL-NULL"] = predict(X_null, coef_null) * scale_I

    # repeated edit-pair subset (support gate)
    pair_fit_core2: dict[str, set[str]] = defaultdict(set)
    pair_chk_core2: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["split"] == "Fit":
            pair_fit_core2[r["edit_pair"]].add(r["core_group_key"])
        else:
            pair_chk_core2[r["edit_pair"]].add(r["core_group_key"])
    repeated = {p for p in pair_fit_core2
                if len(pair_fit_core2[p]) >= 3 and len(pair_chk_core2[p]) >= 2}
    rep_chk = chk_m & np.isin(pair, list(repeated)) if repeated else np.zeros_like(chk_m)

    # molecule-disjoint subset
    order = sorted(range(len(rows)), key=lambda i: (C.key_hash(rows[i]["core_group_key"] + rows[i]["E1"] + rows[i]["E2"]), i))
    used: set[int] = set()
    disj = np.zeros(len(rows), dtype=bool)
    for i in order:
        m = {rows[i][k] for k in ("m00", "m10", "m01", "m11")}
        if m & used:
            continue
        used |= m
        disj[i] = True

    global_m = (
        np.abs(y) >= scale_I
    )

    subsets = {
        "check_all": chk_m,
        "check_repeated": rep_chk,
        "check_unseen_pair": chk_m & ~np.isin(pair, list(pair_fit_core2)),
        "check_molecule_disjoint": chk_m & disj,
        "descriptive_large_I": chk_m & global_m,
    }
    for b in C.DIST_BINS:
        subsets[f"check_dist_{b}"] = chk_m & (np.asarray([r["d_bin"] for r in rows]) == b)

    table = []
    metric_by_subset: dict[str, dict] = {}
    for name, m in subsets.items():
        if m.sum() < 3:
            continue
        metric_by_subset[name] = {}
        for method in ("B0", "B1", "LOCAL", "REL", "REL-NULL"):
            met = metrics(y[m], preds[method][m], core[m], pair[m], floor)
            met["skill_vs_B0"] = (
                1.0 - met["core_equal_mae"] / metric_by_subset[name]["B0"]["core_equal_mae"]
                if name in metric_by_subset and "B0" in metric_by_subset[name] else np.nan
            )
            metric_by_subset[name][method] = met
            table.append([tag, name, method, m.sum(), met["n_cores"], met["mae"], met["rmse"],
                          met["core_equal_mae"], met["pair_macro_mae"], met["pearson"],
                          met["spearman"], met["direction_accuracy"], met["skill_vs_B0"]])

    contrasts = {}
    use_repeated = (rep_chk.sum() >= 50 and len(set(core[rep_chk].tolist())) >= 20)
    main_m = rep_chk if use_repeated else chk_m
    for a, b in (("B0", "B1"), ("B1", "REL"), ("LOCAL", "REL"), ("REL-NULL", "REL"), ("B0", "LOCAL")):
        contrasts[f"{a}->{b}"] = paired_core_bootstrap(
            y[main_m], preds[a][main_m], preds[b][main_m], core[main_m]
        )

    # real interaction statistics
    i_fit = y[fit_m]
    svals = {
        "mean": float(np.mean(y)), "median": float(np.median(y)),
        "std": float(np.std(y)),
        "abs_quantiles": {f"q{int(q * 100)}": float(np.quantile(np.abs(y), q))
                          for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
        "abs_I_vs_single_change": float(np.mean(np.abs(y)) / max(np.mean(np.abs(
            np.asarray([r["dS_T0"] for r in rows] + [r["dS_T1"] for r in rows] +
                       [r["dT_S0"] for r in rows] + [r["dT_S1"] for r in rows]))), 1e-12)),
        "sign_reversal": {
            "S": float(np.mean(np.sign(np.asarray([r["dS_T0"] for r in rows]))
                               != np.sign(np.asarray([r["dS_T1"] for r in rows])))),
            "T": float(np.mean(np.sign(np.asarray([r["dT_S0"] for r in rows]))
                               != np.sign(np.asarray([r["dT_S1"] for r in rows])))),
        },
        "scale_I": scale_I,
        "n": int(len(rows)),
        "n_fit": int(fit_m.sum()),
        "n_check": int(chk_m.sum()),
        "repeated_pair_types": sorted(repeated),
        "n_repeated_pair_types": len(repeated),
        "n_check_in_repeated": int(rep_chk.sum()),
    }

    C.write_csv(
        "relation_probe_metrics.csv",
        ["tag", "subset", "method", "n", "n_cores", "mae", "rmse", "core_equal_mae",
         "pair_macro_mae", "pearson", "spearman", "direction_accuracy", "skill_vs_B0"],
        table,
    ) if tag == "pcqm_train" else C.write_csv(
        f"relation_probe_metrics_{tag}.csv",
        ["tag", "subset", "method", "n", "n_cores", "mae", "rmse", "core_equal_mae",
         "pair_macro_mae", "pearson", "spearman", "direction_accuracy", "skill_vs_B0"],
        table,
    )
    payload = {
        "tag": tag, "scale_I": scale_I, "floor": floor,
        "main_check_subset": "check_repeated" if use_repeated else "check_all",
        "contrasts": contrasts, "metrics": metric_by_subset,
        "null": null_diag, "interaction": svals,
        "n_features": {
            "total": int(X_all.shape[1]), "numeric": int(n_num),
            "categorical": int(len(vocab["_all"])),
            "relation_numeric": 3,
            "relation_categorical": int(len(rel_cols)),
        },
        "nonzero_fit_support": int(np.sum(np.abs(X_all[fit_m, 1:]).sum(axis=0) > 0)),
    }
    C.write_json("paired_contrasts.json" if tag == "pcqm_train" else f"paired_contrasts_{tag}.json", payload)
    C.write_json("true_interaction_metrics.json" if tag == "pcqm_train" else f"true_interaction_metrics_{tag}.json", svals)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pcqm_train")
    args = ap.parse_args()
    C.thread_limit()
    p = run(args.tag)
    print(json.dumps({k: p[k] for k in ("scale_I", "main_check_subset")}, indent=0))
    for name, m in p["metrics"].get(p["main_check_subset"], {}).items():
        print(name, {k: round(v, 4) if isinstance(v, float) else v
                     for k, v in m.items() if k in ("mae", "core_equal_mae", "pair_macro_mae", "pearson")})
    print(json.dumps(p["contrasts"], indent=1))
