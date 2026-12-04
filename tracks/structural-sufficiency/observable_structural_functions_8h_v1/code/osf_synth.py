"""Independent auditable synthetic world and the mandatory feasibility gate.

One carrier = centre + three leaves joined by three *port* edges.  The old
function reads ``(attr(centre), attr(port1), attr(port3))``; the carrier pool
carries half of the total base weight and the connection between the first two
carriers carries the other half.  The source connection executes operation 0;
the five new connections execute the frozen mixture vectors of the prompt.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import osf_common as C
import osf_fit as F

N_ATTR = 4
NEUTRAL, PORT, SKELETON, CONNECT = 0, 1, 2, 3

#: the eight connected scopes on {centre, port1, port2, port3}
SCOPES: tuple[tuple[int, ...], ...] = (
    (0,), (0, 1), (0, 2), (0, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3), (0, 1, 2, 3),
)
TRUE_SCOPE = (0, 1, 3)

NEW_PI = {
    "chain2": np.asarray([0.1, 0.6, 0.1, 0.2]),
    "chain2_leaf": np.asarray([0.1, 0.1, 0.6, 0.2]),
    "chain3": np.asarray([0.05, 0.15, 0.15, 0.65]),
    "chain3_leaf": np.asarray([0.05, 0.55, 0.35, 0.05]),
}
DISCOVERY_CONNECTIONS = ("chain2", "chain2_leaf")
LOCKED_CONNECTIONS = ("chain3", "chain3_leaf")


# ---------------------------------------------------------------------------
# truth table
# ---------------------------------------------------------------------------


def make_table(rng: np.random.Generator) -> dict[str, np.ndarray]:
    d = rng.uniform(0.65, 1.35, size=N_ATTR ** 3)
    d = d / d.mean()
    u = rng.uniform(-1.5, 1.5, size=N_ATTR ** 3)
    n = d * u
    return {"d": d, "n": n}


def table_index(triple) -> np.ndarray:
    t = np.asarray(triple, dtype=np.int64)
    return (t[..., 0] * N_ATTR + t[..., 1]) * N_ATTR + t[..., 2]


def scope_tuple(attrs: np.ndarray, scope: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(attrs[i]) for i in scope)


def encode_scope(attrs: np.ndarray, scope: Sequence[int]) -> int:
    code = 0
    for pos in scope:
        code = code * N_ATTR + int(attrs[pos])
    return code


# ---------------------------------------------------------------------------
# graph generator
# ---------------------------------------------------------------------------


@dataclass
class SynthGraph:
    attrs: np.ndarray                     # (n,) 0..3
    edges: np.ndarray                     # (m, 3) u, v, category
    carriers: np.ndarray                  # (n_carriers, 4) node ids centre,p1,p2,p3
    signature: str = ""

    @property
    def n(self) -> int:
        return int(self.attrs.size)

    def as_json(self) -> dict[str, Any]:
        return {"n": self.n, "m": int(self.edges.shape[0]),
                "carriers": self.carriers.tolist(), "signature": self.signature}


def _renumber(attrs, edges, carriers, rng) -> tuple:
    n = attrs.size
    perm = rng.permutation(n)
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)
    edges = np.stack([inv[edges[:, 0]], inv[edges[:, 1]], edges[:, 2]], axis=1)
    carriers = inv[carriers]
    return attrs[perm], edges, carriers


def signature_of(attrs, edges, carriers) -> str:
    order = np.lexsort((edges[:, 2], edges[:, 1], edges[:, 0]))
    payload = (
        attrs.tolist(),
        [[int(u), int(v), int(c)] for u, v, c in edges[order].tolist()],
        [[int(x) for x in row] for row in carriers.tolist()],
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def generate_graph(rng: np.random.Generator, connection: str, blocked: bool = False) -> SynthGraph:
    n_carriers = int(rng.integers(3, 8))
    if blocked:
        centre_attr = int(rng.integers(0, N_ATTR))
        attrs_c = np.column_stack([np.full(n_carriers, centre_attr),
                                   rng.integers(0, N_ATTR, size=(n_carriers, 3))])
    else:
        attrs_c = rng.integers(0, N_ATTR, size=(n_carriers, 4))
    attrs: list[int] = []
    edges: list[tuple[int, int, int]] = []
    carriers: list[tuple[int, int, int, int]] = []
    for i in range(n_carriers):
        base = len(attrs)
        attrs.extend(int(x) for x in attrs_c[i])
        centres = base
        leaves = [base + 1, base + 2, base + 3]
        carriers.append((centres, leaves[0], leaves[1], leaves[2]))
        for leaf in leaves:
            edges.append((centres, leaf, PORT))
    # skeleton: one node per carrier, a path, each centre attached by a neutral edge
    skeleton = []
    for i in range(n_carriers):
        s = len(attrs)
        attrs.append(int(rng.integers(0, N_ATTR)))
        skeleton.append(s)
        edges.append((carriers[i][0], s, NEUTRAL))
    for i in range(n_carriers - 1):
        edges.append((skeleton[i], skeleton[i + 1], SKELETON))
    # the connection between carrier 0 and carrier 1
    a, b = carriers[0][0], carriers[1][0]
    if connection == "source":
        edges.append((a, b, CONNECT))
    elif connection in ("chain2", "chain2_leaf"):
        x = len(attrs)
        attrs.append(int(rng.integers(0, N_ATTR)))
        edges.extend([(a, x, CONNECT), (x, b, CONNECT)])
        if connection == "chain2_leaf":
            y = len(attrs)
            attrs.append(int(rng.integers(0, N_ATTR)))
            edges.append((x, y, CONNECT))
    elif connection in ("chain3", "chain3_leaf"):
        x = len(attrs)
        y = len(attrs) + 1
        attrs.extend([int(rng.integers(0, N_ATTR)), int(rng.integers(0, N_ATTR))])
        edges.extend([(a, x, CONNECT), (x, y, CONNECT), (y, b, CONNECT)])
        if connection == "chain3_leaf":
            z = len(attrs)
            attrs.append(int(rng.integers(0, N_ATTR)))
            edges.append((x, z, CONNECT))
    else:  # pragma: no cover
        raise ValueError(connection)
    attrs_arr = np.asarray(attrs, dtype=np.int64)
    edges_arr = np.asarray(edges, dtype=np.int64)
    carriers_arr = np.asarray(carriers, dtype=np.int64)
    attrs_arr, edges_arr, carriers_arr = _renumber(attrs_arr, edges_arr, carriers_arr, rng)
    return SynthGraph(attrs_arr, edges_arr, carriers_arr,
                      signature_of(attrs_arr, edges_arr, carriers_arr))


def generate_set(rng: np.random.Generator, connection: str, n_graphs: int,
                 blocked: bool = False) -> list[SynthGraph]:
    out: list[SynthGraph] = []
    seen: set[str] = set()
    attempts = 0
    while len(out) < n_graphs:
        attempts += 1
        g = generate_graph(rng, connection, blocked)
        if g.signature in seen:
            continue
        seen.add(g.signature)
        out.append(g)
    return out


# ---------------------------------------------------------------------------
# labels and designs
# ---------------------------------------------------------------------------


@dataclass
class SynthDesign:
    M: np.ndarray                 # (n_graphs, n_entries) at operation 0
    y: np.ndarray                 # (n_graphs,) ratio label (source units)
    y_table: np.ndarray           # (n_graphs, 2) (numerator, denominator) of the truth
    calls: list[tuple[int, int]]  # per graph the two connected carrier table indices
    n_carriers: np.ndarray


def _carrier_attrs(g: SynthGraph) -> np.ndarray:
    """(n_carriers, 4) the (centre, port1, port2, port3) attributes of every carrier."""
    c = g.carriers
    return np.stack([g.attrs[c[:, 0]], g.attrs[c[:, 1]], g.attrs[c[:, 2]], g.attrs[c[:, 3]]], axis=1)


def _carrier_triples(g: SynthGraph) -> np.ndarray:
    """(n_carriers, 3) the old-function input (centre, port1, port3)."""
    return _carrier_attrs(g)[:, [0, 1, 3]]


def label_graph(g: SynthGraph, table: Mapping[str, np.ndarray], pi: np.ndarray,
                scope_all: bool = True) -> tuple[float, float, float]:
    """(y, numerator, denominator) of one graph under full-table truth."""
    triples = _carrier_triples(g)
    idx = table_index(triples)
    d = table["d"][idx]
    n = table["n"][idx]
    if scope_all:
        w = np.full(len(idx), 0.5 / len(idx))
        N = float((w * n).sum())
        D = float((w * d).sum())
        a, b = 0, 1
        d_a, n_a, d_b, n_b = d[a], n[a], d[b], n[b]
        ops = _op_values(d_a, n_a, d_b, n_b)
        N += 0.5 * float(pi @ (ops[0] * ops[1]))
        D += 0.5 * float(pi @ ops[0])
        return N / D, N, D
    raise NotImplementedError


def _op_values(d_a, n_a, d_b, n_b) -> tuple[np.ndarray, np.ndarray]:
    s = 0.5 * (d_a + d_b)
    w = (n_a + n_b) / (d_a + d_b)
    h = 2.0 * d_a * d_b / (d_a + d_b)
    u_a, u_b = n_a / d_a, n_b / d_b
    v = 0.5 * abs(np.tanh(u_a) - np.tanh(u_b))
    return (np.asarray([s, s * (1 + v), s / (1 + v), h]),
            np.asarray([w, max(u_a, u_b), min(u_a, u_b), np.tanh(u_a) * np.tanh(u_b)]))


def design(graphs: Sequence[SynthGraph], scope: Sequence[int]) -> SynthDesign:
    k = N_ATTR ** len(scope)
    M = np.zeros((len(graphs), k))
    y = np.zeros(len(graphs))
    yt = np.zeros((len(graphs), 2))
    calls = []
    n_car = np.zeros(len(graphs), dtype=np.int64)
    for row, g in enumerate(graphs):
        attrs4 = _carrier_attrs(g)
        codes = np.asarray([encode_scope(t, scope) for t in attrs4], dtype=np.int64)
        w = 0.5 / len(codes)
        np.add.at(M[row], codes, w)
        # operation 0 flows half of the connection mass back to its two calls
        M[row, codes[0]] += 0.25
        M[row, codes[1]] += 0.25
        calls.append((int(codes[0]), int(codes[1])))
        n_car[row] = len(codes)
    return SynthDesign(M=M, y=y, y_table=yt, calls=calls, n_carriers=n_car)


def fill_labels(dsg: SynthDesign, graphs: Sequence[SynthGraph], table, pi) -> SynthDesign:
    out = []
    for g in graphs:
        yv, N, D = label_graph(g, table, pi)
        out.append((yv, N, D))
    arr = np.asarray(out)
    dsg.y = arr[:, 0]
    dsg.y_table = arr[:, 1:]
    dsg.y_std = None  # type: ignore[attr-defined]
    return dsg


def tables_of(designs: SynthDesign, coef_n: np.ndarray, coef_d: np.ndarray,
              scope: Sequence[int]) -> dict[str, np.ndarray]:
    return {"d": np.asarray(coef_d), "n": np.asarray(coef_n)}


def table_prediction(g: SynthGraph, scope: Sequence[int], d: np.ndarray, n: np.ndarray) -> float:
    attrs4 = _carrier_attrs(g)
    codes = np.asarray([encode_scope(t, scope) for t in attrs4], dtype=np.int64)
    dd = d[codes]
    nn = n[codes]
    w = np.full(len(codes), 0.5 / len(codes))
    N = float((w * nn).sum()) + 0.25 * float(nn[0] + nn[1])
    D = float((w * dd).sum()) + 0.25 * float(dd[0] + dd[1])
    return N / D


def predict(designs: SynthDesign, coef_n: np.ndarray, coef_d: np.ndarray) -> np.ndarray:
    return (designs.M @ coef_n) / (designs.M @ coef_d)


# ---------------------------------------------------------------------------
# fitting one scope
# ---------------------------------------------------------------------------


def fit_scope(M: np.ndarray, y: np.ndarray, *, ridge: float = 0.0,
              rounds: int = C.IRLS_ROUNDS) -> dict[str, Any]:
    p = M.shape[1]
    prob = F.Stage1Problem(M=np.asarray(M), y=np.asarray(y),
                           d_prev=np.ones(p), n_prev=np.zeros(p), ridge=ridge)
    sol = F.fit_ratio(prob, rounds=rounds, ridge=ridge)
    # exact common-scale alignment to the source mean denominator
    D = M @ sol["d"]
    sol["mean_denominator"] = float(D.mean())
    t = 1.0 / sol["mean_denominator"]
    sol["d_scaled"] = sol["d"] * t
    sol["n_scaled"] = sol["n"] * t
    return sol


def fit_clean(M: np.ndarray, y: np.ndarray, *, rank_tol: float = 1e-10) -> dict[str, Any]:
    """Unregularised noiseless fit: null-space SVD plus a feasible constrained projection.

    Solves ``min ||theta - theta0||^2`` over ``theta in null(H)`` with the frozen
    coefficient bounds, the positive denominator and the scale row.  For a
    rank-deficient consistent system this is the exact table (up to the common
    scale, which the scale row fixes).
    """
    from scipy.optimize import minimize

    p = M.shape[1]
    H = h_matrix(M, y)
    u, sv, vt = np.linalg.svd(H, full_matrices=True)
    thr = rank_tol * (sv[0] if sv.size else 1.0)
    rank = int(np.sum(sv > thr))
    Z = vt[rank:].T
    theta0 = np.concatenate([np.zeros(p), np.ones(p)])
    if Z.shape[1] == 0:
        return {"theta": np.zeros(2 * p), "rank": rank, "null_dim": 0, "singular": sv,
                "ok": False, "constraint_error": float("nan"), "residual": float("inf")}
    G, h = F._constraint_blocks(p)
    Gz = G @ Z
    a_row = np.zeros(2 * p)
    D_ref = M @ np.ones(p)
    A = M / D_ref[:, None]
    a_row[p:] = A.mean(axis=0)
    az = a_row @ Z
    b_target = float(a_row @ theta0)

    def fun(c):
        r = Z @ c - theta0
        return float(r @ r)

    def jac(c):
        return 2.0 * Z.T @ (Z @ c - theta0)

    cons = [{"type": "ineq", "fun": lambda c: h - Gz @ c, "jac": lambda c: -Gz},
            {"type": "eq", "fun": lambda c: np.asarray([float(az @ c) - b_target]),
             "jac": lambda c: az[None, :]}]
    start = np.linalg.lstsq(Z, theta0, rcond=None)[0]
    res = minimize(fun, start, jac=jac, method="SLSQP", constraints=cons,
                   options={"maxiter": 800, "ftol": 1e-16})
    theta = Z @ np.asarray(res.x)
    viol = float(np.max(np.maximum(G @ theta - h, 0.0)))
    eq_err = float(abs(a_row @ theta - 1.0))
    resid = float(np.max(np.abs(H @ theta)))
    return {"theta": theta, "d": theta[p:], "n": theta[:p], "rank": rank,
            "null_dim": int(Z.shape[1]), "singular": sv, "ok": bool(viol < 1e-9 and eq_err < 1e-8),
            "constraint_error": viol, "scale_error": eq_err, "residual": resid,
            "status": str(res.message)}


def rmse(pred, target) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(target)) ** 2)))


# ---------------------------------------------------------------------------
# rank / identifiability diagnostics
# ---------------------------------------------------------------------------


def h_matrix(M: np.ndarray, y: np.ndarray, d_ref: np.ndarray | None = None) -> np.ndarray:
    D = M @ (np.ones(M.shape[1]) if d_ref is None else d_ref)
    A = M / D[:, None]
    return np.concatenate([A, -y[:, None] * A], axis=1)


def rank_report(H: np.ndarray, rel: float = 1e-10) -> dict[str, Any]:
    sv = np.linalg.svd(H, compute_uv=False)
    thr = rel * (sv[0] if sv.size else 1.0)
    rank = int(np.sum(sv > thr))
    null = np.linalg.svd(H, full_matrices=True)[2][rank:]
    return {
        "singular": sv.tolist(),
        "rank": rank,
        "n_columns": int(H.shape[1]),
        "threshold": float(thr),
        "rank_x10": int(np.sum(sv > 10 * thr)),
        "rank_div10": int(np.sum(sv > thr / 10)),
        "null_dim": int(H.shape[1] - rank),
        "null_basis": null,
    }


def block_scale_report(M: np.ndarray, y: np.ndarray, scope: Sequence[int],
                       centre_values: Iterable[int]) -> dict[str, Any]:
    """Per-block scale directions that a constant-centre source cannot rule out."""
    out = {}
    tuples = np.asarray(np.meshgrid(*[range(N_ATTR)] * len(scope), indexing="ij")).reshape(len(scope), -1).T
    for c in centre_values:
        cols = np.asarray([i for i, t in enumerate(tuples) if int(t[0]) == c], dtype=np.int64)
        sub = M[:, cols]
        H = np.concatenate([sub, -y[:, None] * sub], axis=1)
        rep = rank_report(H)
        out[str(c)] = {"rank": rep["rank"], "n_columns": rep["n_columns"],
                       "null_dim": rep["null_dim"]}
    return out


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------


def _dedup(designs_list: list[SynthDesign]) -> SynthDesign:
    return SynthDesign(M=np.concatenate([d.M for d in designs_list], axis=0),
                       y=np.concatenate([d.y for d in designs_list]),
                       y_table=np.concatenate([d.y_table for d in designs_list]),
                       calls=sum([d.calls for d in designs_list], []),
                       n_carriers=np.concatenate([d.n_carriers for d in designs_list]))


def _vertices(graphs: Sequence[SynthGraph], scope: Sequence[int],
              d: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per graph (N, D) for the four operation vertices."""
    Nv = np.zeros((len(graphs), 4))
    Dv = np.zeros((len(graphs), 4))
    for row, g in enumerate(graphs):
        attrs4 = _carrier_attrs(g)
        codes = np.asarray([encode_scope(t, scope) for t in attrs4], dtype=np.int64)
        dd, nn = d[codes], n[codes]
        w = np.full(len(codes), 0.5 / len(codes))
        ops = _op_values(dd[0], nn[0], dd[1], nn[1])
        Nv[row] = (w * nn).sum() + 0.5 * (ops[0] * ops[1])
        Dv[row] = (w * dd).sum() + 0.5 * ops[0]
    return Nv, Dv


def _labels(graphs, table, pi) -> np.ndarray:
    return np.asarray([label_graph(g, table, pi)[0] for g in graphs])


def run_gate(out_path=None, *, seed: int = 0, quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    ss = np.random.SeedSequence(seed)
    (truth_stream, source_fit_stream, source_dev_stream, discovery_stream,
     locked_stream, second_truth_stream, second_fit_stream, second_dev_stream,
     noise_stream, aux_stream) = ss.spawn(10)
    table = make_table(np.random.default_rng(truth_stream))
    n_fit, n_dev = (256, 64) if quick else (1024, 256)
    e0 = np.asarray([1.0, 0.0, 0.0, 0.0])

    # ---- source world (positive) --------------------------------------
    fit_graphs = generate_set(np.random.default_rng(source_fit_stream), "source", n_fit)
    dev_graphs = generate_set(np.random.default_rng(source_dev_stream), "source", n_dev)
    y_fit = _labels(fit_graphs, table, e0)
    y_dev = _labels(dev_graphs, table, e0)
    sigma_y = float(np.std(y_fit))

    fits: dict[tuple, Any] = {}
    dev_rmse: dict[tuple, float] = {}
    for scope in SCOPES:
        M_fit = design(fit_graphs, scope).M
        M_dev = design(dev_graphs, scope).M
        sol = fit_scope(M_fit, y_fit, ridge=0.0)
        fits[scope] = (sol, M_fit, M_dev)
        dev_rmse[scope] = rmse(predict(design(dev_graphs, scope), sol["n_scaled"], sol["d_scaled"]),
                               y_dev)
        C.log(f"scope {scope}: dev RMSE {dev_rmse[scope]:.6f} (sigma {sigma_y:.6f})")
    best = min(dev_rmse.values())
    candidates = [s for s in SCOPES if dev_rmse[s] <= best + 1e-6 * sigma_y]
    selected = sorted(candidates, key=lambda s: (len(s), s))[0]

    # ---- clean positive checks ----------------------------------------
    sol, M_fit, M_dev = fits[TRUE_SCOPE]
    clean = fit_clean(M_fit, y_fit)
    if clean["ok"]:
        d_hat, n_hat = clean["d"], clean["n"]
    else:
        d_hat, n_hat = sol["d_scaled"], sol["n_scaled"]
    scale = float(np.mean(table["d"]))
    d_true, n_true = table["d"] / scale, table["n"] / scale
    align = float(np.sum(d_hat * d_true) / np.sum(d_hat * d_hat))
    table_err_d = float(np.linalg.norm(d_hat * align - d_true) / np.linalg.norm(d_true))
    table_err_n = float(np.linalg.norm(n_hat * align - n_true) / np.linalg.norm(n_true))
    H = h_matrix(M_fit, y_fit, d_hat)
    rep = rank_report(H)
    forward_err = 0.0
    preds = predict(design(fit_graphs, TRUE_SCOPE), n_hat, d_hat)
    for g, pr in list(zip(fit_graphs, preds.tolist()))[:64]:
        ind = table_index(_carrier_triples(g))
        dd, nn = table["d"][ind], table["n"][ind]
        w = np.full(len(ind), 0.5 / len(ind))
        N = float((w * nn).sum()) + 0.25 * float(nn[0] + nn[1])
        D = float((w * dd).sum()) + 0.25 * float(dd[0] + dd[1])
        forward_err = max(forward_err, abs(N / D - pr))

    # ---- new-operation discovery on the two discovery connections -----
    disc: dict[str, Any] = {}
    rng_disc = np.random.default_rng(discovery_stream)
    for conn in DISCOVERY_CONNECTIONS:
        sgraphs = generate_set(rng_disc, conn, 32)
        qgraphs = generate_set(rng_disc, conn, 256)
        pi_true = NEW_PI[conn]
        Ns, Ds = _vertices(sgraphs, TRUE_SCOPE, d_hat, n_hat)
        Nq, Dq = _vertices(qgraphs, TRUE_SCOPE, d_hat, n_hat)
        y_s = _labels(sgraphs, table, pi_true)
        y_q = _labels(qgraphs, table, pi_true)
        curve = {}
        for kk in (4, 8, 16, 32):
            pk = F.fit_pi(Ns[:kk], Ds[:kk], y_s[:kk], ridge=0.0)
            curve[str(kk)] = {
                "query_rmse": rmse((Nq @ pk["pi"]) / (Dq @ pk["pi"]), y_q),
                "pi": pk["pi"].tolist(),
            }
        pi_fit = F.fit_pi(Ns, Ds, y_s, ridge=0.0)
        rank8 = F.pi_tangent_rank(Ns[:8], Ds[:8], pi_fit["pi"])
        rank32 = F.pi_tangent_rank(Ns[:32], Ds[:32], pi_fit["pi"])
        pred_q = (Nq @ pi_fit["pi"]) / (Dq @ pi_fit["pi"])
        zero_q = (Nq @ e0) / (Dq @ e0)
        oracle_q = (Nq @ pi_true) / (Dq @ pi_true)
        disc[conn] = {
            "pi_fit": pi_fit["pi"].tolist(), "pi_true": pi_true.tolist(),
            "rank8": rank8["rank"], "rank32": rank32["rank"],
            "singular8": rank8["singular"], "singular32": rank32["singular"],
            "query_rmse": rmse(pred_q, y_q), "oracle_rmse": rmse(oracle_q, y_q),
            "zero_rmse": rmse(zero_q, y_q),
            "support_rmse": rmse((Ns @ pi_fit["pi"]) / (Ds @ pi_fit["pi"]), y_s),
            "query_rmse_over_sigma": rmse(pred_q, y_q) / sigma_y,
            "zero_over_sigma": rmse(zero_q, y_q) / sigma_y,
            "curve": curve,
        }

    # ---- second source world: is the *right* old table needed? --------
    table2s = make_table(np.random.default_rng(second_truth_stream))
    fit2 = generate_set(np.random.default_rng(second_fit_stream), "source", n_fit)
    y2 = _labels(fit2, table2s, e0)
    sol2 = fit_scope(design(fit2, TRUE_SCOPE).M, y2, ridge=0.0)
    d2, n2 = sol2["d_scaled"], sol2["n_scaled"]
    second = {}
    rng_second = np.random.default_rng(discovery_stream)
    for conn in DISCOVERY_CONNECTIONS:
        sgraphs = generate_set(rng_second, conn, 32)
        qgraphs = generate_set(rng_second, conn, 256)
        pi_true = NEW_PI[conn]
        y_s = _labels(sgraphs, table, pi_true)
        y_q = _labels(qgraphs, table, pi_true)
        Ns, Ds = _vertices(sgraphs, TRUE_SCOPE, d_hat, n_hat)
        Nq, Dq = _vertices(qgraphs, TRUE_SCOPE, d_hat, n_hat)
        Ns2, Ds2 = _vertices(sgraphs, TRUE_SCOPE, d2, n2)
        Nq2, Dq2 = _vertices(qgraphs, TRUE_SCOPE, d2, n2)
        main_pi = F.fit_pi(Ns, Ds, y_s, ridge=0.0)["pi"]
        wrong_pi = F.fit_pi(Ns2, Ds2, y_s, ridge=0.0)["pi"]
        second[conn] = {
            "main_query_rmse": rmse((Nq @ main_pi) / (Dq @ main_pi), y_q),
            "wrong_source_query_rmse": rmse((Nq2 @ wrong_pi) / (Dq2 @ wrong_pi), y_q),
            "main_over_sigma": rmse((Nq @ main_pi) / (Dq @ main_pi), y_q) / sigma_y,
            "wrong_over_sigma": rmse((Nq2 @ wrong_pi) / (Dq2 @ wrong_pi), y_q) / sigma_y,
            "wrong_pi": wrong_pi.tolist(),
        }

    # ---- FRESH on the locked connections (local values refit) ---------
    fresh: dict[str, Any] = {}
    rng_lock = np.random.default_rng(locked_stream)
    for conn in LOCKED_CONNECTIONS:
        sgraphs = generate_set(rng_lock, conn, 32)
        qgraphs = generate_set(rng_lock, conn, 256)
        pi_true = NEW_PI[conn]
        Ns, Ds = _vertices(sgraphs, TRUE_SCOPE, d_hat, n_hat)
        Nq, Dq = _vertices(qgraphs, TRUE_SCOPE, d_hat, n_hat)
        y_s = _labels(sgraphs, table, pi_true)
        y_q = _labels(qgraphs, table, pi_true)
        pi_fit = F.fit_pi(Ns, Ds, y_s, ridge=0.0)
        pred = (Nq @ pi_fit["pi"]) / (Dq @ pi_fit["pi"])
        # FRESH: the two calls' local (d,n) refit from the support labels only
        codes_s = [np.asarray([encode_scope(_carrier_attrs(g)[0], TRUE_SCOPE),
                               encode_scope(_carrier_attrs(g)[1], TRUE_SCOPE)]) for g in sgraphs]
        uniq = np.unique(np.concatenate(codes_s))
        lut = {int(c): i for i, c in enumerate(uniq)}
        n_all = N_ATTR ** len(TRUE_SCOPE)
        rng = np.random.default_rng(101)
        raw = np.concatenate([np.zeros(len(uniq)), np.ones(len(uniq))])
        # (penalised) fresh fit of the two call tables under operation 0
        def build(graphs, dvec, nvec):
            Nv = np.zeros((len(graphs), 4))
            Dv = np.zeros((len(graphs), 4))
            for row, g in enumerate(graphs):
                attrs4 = _carrier_attrs(g)
                codes = np.asarray([encode_scope(t, TRUE_SCOPE) for t in attrs4], dtype=np.int64)
                dd, nn = d_hat[codes], n_hat[codes]
                w = np.full(len(codes), 0.5 / len(codes))
                free_d = np.ones(n_all)
                free_n = np.zeros(n_all)
                free_d[uniq] = dvec
                free_n[uniq] = nvec
                a, b = int(codes[0]), int(codes[1])
                ops = _op_values(free_d[a], free_n[a], free_d[b], free_n[b])
                Nv[row] = (w * nn).sum() + 0.5 * (ops[0] * ops[1])
                Dv[row] = (w * dd).sum() + 0.5 * ops[0]
            return Nv, Dv
        from scipy.optimize import minimize
        def obj(x):
            m = len(uniq)
            dd = 0.25 + 3.75 / (1 + np.exp(-x[m:]))
            nn = 8 * dd * np.tanh(x[:m])
            Nv, Dv = build(sgraphs, dd, nn)
            pred = (Nv @ pi_fit["pi"]) / (Dv @ pi_fit["pi"])
            return float(np.mean((pred - y_s) ** 2) + 0.01 * np.mean((dd - 1) ** 2 + nn ** 2))
        res = minimize(obj, raw, method="L-BFGS-B",
                       options={"maxiter": 600, "maxfun": 3000, "ftol": 1e-14})
        m = len(uniq)
        dd_f = 0.25 + 3.75 / (1 + np.exp(-res.x[m:]))
        nn_f = 8 * dd_f * np.tanh(res.x[:m])
        Nq_f, Dq_f = build(qgraphs, dd_f, nn_f)
        pred_f = (Nq_f @ pi_fit["pi"]) / (Dq_f @ pi_fit["pi"])
        fresh[conn] = {
            "query_rmse": rmse(pred_f, y_q), "zero_rmse": rmse((Nq @ e0) / (Dq @ e0), y_q),
            "main_rmse": rmse(pred, y_q), "oracle_rmse": rmse((Nq @ pi_true) / (Dq @ pi_true), y_q),
            "main_over_sigma": rmse(pred, y_q) / sigma_y,
            "fresh_over_sigma": rmse(pred_f, y_q) / sigma_y,
        }

    # ---- unidentifiable world -----------------------------------------
    fg_blocked = generate_set(np.random.default_rng(source_fit_stream), "source", n_fit, blocked=True)
    M_blocked = design(fg_blocked, TRUE_SCOPE).M
    y_blocked = _labels(fg_blocked, table, e0)
    H_mixed = h_matrix(M_fit, y_fit)
    H_blocked = h_matrix(M_blocked, y_blocked)
    mixed_rep = rank_report(H_mixed)
    blocked_rep = rank_report(H_blocked)
    clean_blocked = fit_clean(M_blocked, y_blocked)

    tuples = np.asarray(np.meshgrid(*[range(N_ATTR)] * len(TRUE_SCOPE), indexing="ij")).reshape(len(TRUE_SCOPE), -1).T
    factors = np.asarray([0.75, 1.25, 0.85, 1.15])
    block_mask = np.zeros((N_ATTR, N_ATTR ** len(TRUE_SCOPE)))
    for c in range(N_ATTR):
        block_mask[c, tuples[:, 0] == c] = 1.0
    # the four block-scale directions of the blocked source (common scale inside them)
    scale_dirs = []
    for c in range(N_ATTR):
        vec = np.concatenate([block_mask[c] * clean_blocked["n"], block_mask[c] * clean_blocked["d"]])
        scale_dirs.append(vec)
    block_residual = [float(np.max(np.abs(H_blocked @ v)) / max(np.max(np.abs(v)), 1e-30))
                      for v in scale_dirs]

    table2 = {"d": table["d"] * factors[tuples[:, 0]],
              "n": table["n"] * factors[tuples[:, 0]]}
    t2 = float(np.mean(table2["d"]))
    table2 = {k: v / t2 for k, v in table2.items()}
    same_graphs = generate_set(np.random.default_rng(source_fit_stream), "source", 32, blocked=True)
    lab1 = _labels(same_graphs, table, e0)
    lab2 = _labels(same_graphs, table2, e0)
    q_graphs = generate_set(np.random.default_rng(locked_stream), "source", 256, blocked=False)
    q1 = _labels(q_graphs, table, e0)
    q2 = _labels(q_graphs, table2, e0)
    q_diff = float(np.sqrt(np.mean((q1 - q2) ** 2)))

    # three bridging labels (two-block whole graphs, structure order) -----
    bridge_graphs = []
    for a, b in ((0, 1), (1, 2), (2, 3)):
        g0 = generate_graph(np.random.default_rng((a, b, 17)), "source")
        bridge_graphs.append(_force_centres(g0, np.random.default_rng((a, b, 23)), (a, b)))
    bridge_y = _labels(bridge_graphs, table, e0)
    bridge_y2 = _labels(bridge_graphs, table2, e0)
    bridge_M = design(bridge_graphs, TRUE_SCOPE).M
    bridged = rank_report(np.concatenate([H_blocked, h_matrix(bridge_M, bridge_y2)], axis=0))
    fit_bridged = fit_clean(np.concatenate([M_blocked, bridge_M], axis=0),
                            np.concatenate([y_blocked, bridge_y2]))
    q_pred = predict(design(q_graphs, TRUE_SCOPE), fit_bridged["n"], fit_bridged["d"])
    rec_rmse2 = rmse(q_pred, q2)
    fit_bridged1 = fit_clean(np.concatenate([M_blocked, bridge_M], axis=0),
                             np.concatenate([y_blocked, bridge_y]))
    q_pred1 = predict(design(q_graphs, TRUE_SCOPE), fit_bridged1["n"], fit_bridged1["d"])
    rec_rmse1 = rmse(q_pred1, q1)
    # feasible interval before the bridge: the four block scales of the source
    lo = np.full(len(q_graphs), np.inf)
    hi = np.full(len(q_graphs), -np.inf)
    Mq = design(q_graphs, TRUE_SCOPE).M
    rng_int = np.random.default_rng(aux_stream)
    for _ in range(400):
        alpha = rng_int.uniform(-0.6, 0.6, size=N_ATTR)
        nvec = clean_blocked["n"].copy()
        dvec = clean_blocked["d"].copy()
        for c in range(N_ATTR):
            nvec = nvec + alpha[c] * block_mask[c] * clean_blocked["n"]
            dvec = dvec + alpha[c] * block_mask[c] * clean_blocked["d"]
        if np.any(dvec <= 0) or np.any(np.abs(nvec) > C.N_BOUND_RATIO * dvec):
            continue
        pr = (Mq @ nvec) / (Mq @ dvec)
        lo = np.minimum(lo, pr)
        hi = np.maximum(hi, pr)
    interval_width = float(np.mean(hi - lo)) if np.all(np.isfinite(lo)) else float("nan")

    unident = {
        "mixed_rank": mixed_rep["rank"], "mixed_null": mixed_rep["null_dim"],
        "blocked_rank": blocked_rep["rank"], "blocked_null": blocked_rep["null_dim"],
        "block_scale_residual": block_residual,
        "support_same_world_max_abs": float(np.max(np.abs(lab1 - lab2))),
        "query_world_rmse_diff": q_diff,
        "query_world_rmse_diff_over_sigma": q_diff / sigma_y,
        "feasible_interval_width_mean": interval_width,
        "singular_mixed_head": mixed_rep["singular"][:4],
        "singular_blocked_tail": blocked_rep["singular"][-6:],
        "rank_x10_div10": {"mixed": [mixed_rep["rank_x10"], mixed_rep["rank_div10"]],
                           "blocked": [blocked_rep["rank_x10"], blocked_rep["rank_div10"]]},
        "bridged_rank": bridged["rank"], "bridged_null": bridged["null_dim"],
        "bridged_singular_tail": bridged["singular"][-4:],
        "bridged_query_rmse_over_sigma": max(rec_rmse1, rec_rmse2) / sigma_y,
        "bridge_labels": bridge_y2.tolist(),
        "source_and_support_identical": bool(float(np.max(np.abs(lab1 - lab2))) < 1e-12),
        "clean_blocked_ok": bool(clean_blocked["ok"]),
        "clean_bridged_ok": bool(fit_bridged["ok"]),
    }

    # ---- noise and misspecification ------------------------------------
    rng = np.random.default_rng(noise_stream)
    noisy_y = y_fit + rng.normal(0.0, 0.05 * sigma_y, size=y_fit.size)
    noise_fit = fit_scope(M_fit, noisy_y, ridge=0.0)
    noise_report = {
        "observed_rmse": rmse(predict(design(fit_graphs, TRUE_SCOPE), noise_fit["n_scaled"],
                                      noise_fit["d_scaled"]), noisy_y),
        "clean_rmse": rmse(predict(design(fit_graphs, TRUE_SCOPE), noise_fit["n_scaled"],
                                   noise_fit["d_scaled"]), y_fit),
        "noise_sd_frac": 0.05,
    }
    c_lo = float(np.quantile(y_fit, 0.25))
    c_hi = float(np.quantile(y_fit, 0.75))
    miss = {}
    for name, c in (("low", c_lo), ("high", c_hi)):
        miss[name] = {"c": c, "n_shadowed": int(np.sum(y_fit < c)),
                      "shadowed_fraction": float(np.mean(y_fit < c))}

    # ---- the frozen gate verdict ---------------------------------------
    checks = {
        "scope_recovered": list(selected) == list(TRUE_SCOPE),
        "forward_matches_enumeration": forward_err < 1e-8,
        "table_d_err": table_err_d, "table_n_err": table_err_n,
        "table_aligned": bool(table_err_d < 1e-4 and table_err_n < 1e-4),
        "common_scale_only": bool(rep["rank"] == 127),
        "block_scales_four": bool(blocked_rep["rank"] == 124),
        "block_scales_span_source": bool(max(block_residual) < 1e-8),
        "support_identical": bool(np.max(np.abs(lab1 - lab2)) < 1e-8),
        "query_worlds_separated": bool(q_diff / sigma_y > 0.02),
        "bridged_rank_full": bool(bridged["rank"] == 127),
        "bridged_recovery": bool(max(rec_rmse1, rec_rmse2) / sigma_y < 1e-4),
        "pi_rank3": bool(all(d_["rank8"] == 3 and d_["rank32"] == 3 for d_ in disc.values())),
    }
    checks["new_operation_reuse"] = {}
    for conn, d_ in disc.items():
        extra = fresh.get(conn, {})
        ok = (d_["query_rmse_over_sigma"] < 0.02 and
              d_["query_rmse"] <= 0.75 * d_["zero_rmse"] and
              (not extra or d_["query_rmse"] <= 0.75 * extra["fresh_rmse"]))
        checks["new_operation_reuse"][conn] = bool(ok)
    checks["all_new_operations"] = bool(all(checks["new_operation_reuse"].values()))
    checks["second_source_worse"] = {conn: bool(v["wrong_source_query_rmse"] >
                                                v["main_query_rmse"])
                                     for conn, v in second.items()}
    checks["second_source_matters"] = bool(all(checks["second_source_worse"].values()))
    passed = bool(all([
        checks["scope_recovered"], checks["forward_matches_enumeration"],
        checks["table_aligned"], checks["common_scale_only"], checks["block_scales_four"],
        checks["block_scales_span_source"], checks["support_identical"],
        checks["query_worlds_separated"], checks["bridged_rank_full"],
        checks["bridged_recovery"], checks["pi_rank3"], checks["all_new_operations"],
        checks["second_source_matters"],
    ]))
    report = {
        "round": C.ROUND_ID, "schema": C.SCHEMA_SYNTH, "seed": int(seed), "quick": bool(quick),
        "sigma_y": sigma_y,
        "positive": {
            "selected_scope": list(selected), "true_scope": list(TRUE_SCOPE),
            "dev_rmse": {",".join(map(str, k)): float(v) for k, v in dev_rmse.items()},
            "table_err_d": table_err_d, "table_err_n": table_err_n,
            "h_rank": rep["rank"], "h_null": rep["null_dim"],
            "h_singular_tail": rep["singular"][-4:],
            "forward_vs_enumeration_max_abs": forward_err,
            "fit_rmse": rmse(predict(design(fit_graphs, TRUE_SCOPE), sol["n_scaled"],
                                     sol["d_scaled"]), y_fit),
            "dev_rmse_true_scope": dev_rmse[TRUE_SCOPE],
        },
        "new_operations": disc, "locked_fresh": fresh, "second_source": second,
        "unidentifiable": unident, "noise": noise_report, "misspecification": miss,
        "checks": checks, "passed": passed,
        "seconds": time.time() - t0,
    }
    if out_path is not None:
        slim = json.loads(json.dumps(report, default=lambda o: o.tolist() if hasattr(o, "tolist") else o))
        C.write_json(out_path, slim)
    return report


def _force_centres(g: SynthGraph, rng: np.random.Generator, blocks: Sequence[int]) -> SynthGraph:
    """Reassign the carrier centre attributes so both requested blocks occur."""
    attrs = g.attrs.copy()
    carriers = g.carriers
    k = len(carriers)
    assignment = [int(blocks[0]), int(blocks[1])] + [
        int(blocks[int(rng.integers(0, 2))]) for _ in range(k - 2)]
    for row, val in enumerate(assignment):
        attrs[carriers[row, 0]] = val
    return SynthGraph(attrs, g.edges, carriers, signature_of(attrs, g.edges, carriers))
