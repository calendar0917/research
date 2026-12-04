"""Response arithmetic shared by preparation, training and analysis.

All functions here are explicit about the four response channels and use the
same formulas as the frozen protocol:

    V      = (1/N) sum_v (X_v A)^2
    V_null = (1/N) sum_c [ (b_c A)^2 / n_c + (d_c - b_c^2/n_c) (A^2) ]

`A^2` is elementwise.  No dense P x P matrix is needed at scale; the explicit
matrix version is provided for correctness checks on small graphs.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

import srr_common as C


def init_scale(cache: Mapping[str, np.ndarray], split: str = "train") -> dict[str, float]:
    """q = mean over Train atoms of squared row L2 norm; response init scale."""
    x = cache[f"{split}_x"]
    # rows are independent; computing the row norm in blocks avoids a second
    # full-size float copy of X.
    total = 0.0
    n_rows = int(x.shape[0])
    block = 20000
    for start in range(0, n_rows, block):
        chunk = x[start:start + block].astype(np.float64)
        total += float(np.sum(chunk * chunk))
    q = total / max(n_rows, 1)
    scale = 1.0 / np.sqrt(max(1.0, q))
    return {"q": float(q), "scale": float(scale), "n_train_atoms": n_rows}


def v_from_x(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) @ np.asarray(a, dtype=np.float64)
    return np.mean(z * z, axis=0)


def v_null_from_stats(cat_b: np.ndarray, cat_d: np.ndarray, cat_n: np.ndarray,
                      a: np.ndarray, n_atoms: int) -> np.ndarray:
    """Efficient analytic de-organised second moment."""
    b = np.asarray(cat_b, dtype=np.float64)          # (C, P)
    d = np.asarray(cat_d, dtype=np.float64)
    n = np.asarray(cat_n, dtype=np.float64)          # (C,)
    aa = np.asarray(a, dtype=np.float64)
    a2 = aa * aa                                     # (P, K)
    out = np.zeros(aa.shape[1], dtype=np.float64)
    for c in range(b.shape[0]):
        nc = float(n[c])
        if nc <= 0:
            continue
        bc = b[c]
        out += (bc @ aa) ** 2 / nc
        out += (d[c] - bc * bc / nc) @ a2
    return out / max(int(n_atoms), 1)


def b_null_matrix(cat_b: np.ndarray, cat_d: np.ndarray, cat_n: np.ndarray) -> np.ndarray:
    """Explicit de-organised co-occurrence matrix (small-graph checks only)."""
    b = np.asarray(cat_b, dtype=np.float64)
    d = np.asarray(cat_d, dtype=np.float64)
    n = np.asarray(cat_n, dtype=np.float64)
    p = b.shape[1]
    out = np.zeros((p, p), dtype=np.float64)
    for c in range(b.shape[0]):
        nc = float(n[c])
        if nc <= 0:
            continue
        bc = b[c]
        out += np.outer(bc, bc) / nc
        out += np.diag(d[c] - bc * bc / nc)
    return out


def graph_moments(z: np.ndarray) -> dict[str, np.ndarray]:
    """S, M, V, T for one graph's atom responses z (N, K)."""
    z = np.asarray(z, dtype=np.float64)
    n = int(z.shape[0])
    s = z.sum(axis=0)
    m = s / max(n, 1)
    v = np.mean(z * z, axis=0) if n else np.zeros(z.shape[1])
    t = np.asarray([n, np.log1p(n)], dtype=np.float64)
    return {"S": s, "M": m, "V": v, "T": t, "z": z}


def relative_change(v: np.ndarray, v_null: np.ndarray) -> float:
    num = float(np.linalg.norm(v - v_null))
    den = max(float(np.linalg.norm(v)), float(np.linalg.norm(v_null)), 1.0e-8)
    return num / den


def null_gate(cache: Mapping[str, np.ndarray], scale: float,
              n_probes: int = C.NULL_PROBES,
              seed: int = C.NULL_PROBE_SEED) -> dict[str, Any]:
    """Organisation-contrast strength on all Train graphs (no labels)."""
    rng = np.random.default_rng(seed)
    p = int(cache["train_b"].shape[1])
    train_atom_ptr = np.asarray(cache["train_atom_ptr"], dtype=np.int64)
    cat_ptr = np.asarray(cache["train_cat_ptr"], dtype=np.int64)
    r_all: list[np.ndarray] = []
    per_graph_max = np.zeros(int(cache["train_b"].shape[0]), dtype=np.float64)
    for probe in range(int(n_probes)):
        a = rng.normal(0.0, float(scale), size=(p, C.K_RESPONSE))
        values: list[float] = []
        for g in range(per_graph_max.size):
            a0, a1 = int(train_atom_ptr[g]), int(train_atom_ptr[g + 1])
            c0, c1 = int(cat_ptr[g]), int(cat_ptr[g + 1])
            v = v_from_x(cache["train_x"][a0:a1], a)
            vn = v_null_from_stats(cache["train_cat_b"][c0:c1], cache["train_cat_d"][c0:c1],
                                   cache["train_cat_n"][c0:c1], a, a1 - a0)
            r = relative_change(v, vn)
            values.append(r)
            if r > per_graph_max[g]:
                per_graph_max[g] = r
        r_all.append(np.asarray(values, dtype=np.float64))
        C.log(f"null gate probe {probe + 1}/{n_probes}: "
              f"median {np.median(r_all[-1]):.6f} max {r_all[-1].max():.6f}")
    stacked = np.stack(r_all, axis=0)                # (probes, graphs)
    flat = stacked.reshape(-1)
    quantiles = {str(q): float(np.quantile(flat, q)) for q in
                 (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)}
    frac_graphs = float(np.mean(per_graph_max >= C.NULL_REL_FLOOR))
    passed = bool(frac_graphs >= C.NULL_MIN_GRAPH_FRACTION)
    return {
        "schema": "srr-null-gate-v1",
        "probes": int(n_probes),
        "seed": int(seed),
        "init_scale": float(scale),
        "n_train_graphs": int(per_graph_max.size),
        "relative_change_quantiles": quantiles,
        "relative_change_mean": float(flat.mean()),
        "fraction_graphs_at_least_floor_any_probe": frac_graphs,
        "floor": float(C.NULL_REL_FLOOR),
        "min_fraction": float(C.NULL_MIN_GRAPH_FRACTION),
        "passed": passed,
        "flag": None if passed else "ORGANISATION_CONTRAST_TOO_WEAK",
        "interpretation": ("detectable organisation contrast; NULL training may run"
                           if passed else
                           "near-identity intervention; DICT-V-NULL training is skipped"),
    }
