"""Target adaptation: ZERO, POINT, CARRY, FREE-DIR, FRESH, REWIRE, GLOBAL3.

Everything here consumes a *frozen* source model ``(n, d, pi0)``.  Only the
support labels of one family and one dose are ever read; query labels are used
by the D-stage selection only (never inside a fit).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import osf_basis as B
import osf_common as C
import osf_design as DS
import osf_fit as F


@dataclass
class SourceModel:
    n: np.ndarray
    d: np.ndarray
    pi0: np.ndarray
    name: str = "FIXED"
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class FamilyData:
    role: str
    template: str
    key: tuple
    support: list[DS.EvalGraph]
    query: list[DS.EvalGraph]
    y_support: np.ndarray
    y_query: np.ndarray

    def family(self) -> tuple[str, tuple]:
        return (self.template, self.key)


def family_vertices(fam: FamilyData, model: SourceModel, rows: str = "support",
                    *, mode: str = "point") -> tuple[np.ndarray, np.ndarray]:
    graphs = fam.support if rows == "support" else fam.query
    N = np.zeros((len(graphs), C.N_OP))
    D = np.zeros((len(graphs), C.N_OP))
    for i, ev in enumerate(graphs):
        N[i], D[i] = DS.vertices(ev, model.n, model.d, model.pi0,
                                 family=fam.family(),
                                 rewire=(mode == "rewire"),
                                 global3=(mode == "global3"))
    return N, D


# ---------------------------------------------------------------------------
# ZERO / POINT
# ---------------------------------------------------------------------------


def fit_point(N: np.ndarray, D: np.ndarray, y: np.ndarray, *, alpha: float,
              init: np.ndarray | None = None) -> dict[str, Any]:
    out = F.fit_pi(N, D, y, ridge=alpha, init=init)
    out["rank"] = F.pi_tangent_rank(N, D, out["pi"])
    return out


def evaluate_lambda(N: np.ndarray, D: np.ndarray, lam: np.ndarray) -> np.ndarray:
    return (N @ lam) / (D @ lam)


# ---------------------------------------------------------------------------
# CARRY / FREE-DIR
# ---------------------------------------------------------------------------


def _bank_of(group: int) -> str:
    return "W0" if group == 0 else "W1"


def target_call_rows(fam: FamilyData, model: SourceModel, k: int | None = None
                     ) -> tuple[list[dict[str, Any]], int]:
    """Rows of ``B``: every real W call inside the target H, every channel."""
    rows: list[dict[str, Any]] = []
    n_inst = 0
    graphs = fam.support if k is None else fam.support[:k]
    for ev in graphs:
        pieces = ev.pieces
        template, key = fam.family()
        flags = np.asarray([k == key for k in pieces.pt_keys[template]], dtype=bool)
        if not flags.any():
            continue
        groups = []
        for inst_i, inst in enumerate(pieces.pt[template]):
            if not flags[inst_i]:
                continue
            n_inst += 1
            for row in inst.calls.tolist():
                for call in row:
                    groups.append(int(call))
        seen = {}
        for call in groups:
            phi = pieces.wedge_phi[call]
            h = hashlib.sha256(np.round(phi, 12).tobytes()).hexdigest()
            bank = _bank_of(int(pieces.wedge_group[call]))
            rows.append({"phi": phi, "bank": bank, "hash": h})
    weight = 1.0 / max(n_inst, 1)
    for r in rows:
        r["weight"] = weight / (2.0 * C.CHANNELS)
    return rows, n_inst


def _row_vector(phi: np.ndarray, bank: str, channel: int, part: str) -> np.ndarray:
    vec = np.zeros(2 * C.N_COEF)
    sl = B._block_pos(bank, channel)
    if part == "d":
        vec[C.N_COEF + sl.start:C.N_COEF + sl.stop] = phi
    else:
        vec[sl.start:sl.stop] = phi
    return vec


def b_matrix(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    out = []
    for r in rows:
        for j in range(C.CHANNELS):
            for part in ("d", "n"):
                out.append(_row_vector(np.asarray(r["phi"]), r["bank"], j, part)
                           * np.sqrt(r["weight"]))
    return np.stack(out, axis=0) if out else np.zeros((0, 2 * C.N_COEF))


def carry_directions(L: np.ndarray, Bm: np.ndarray, *, j_max: int,
                     ridge: float = 1e-4, l_max: float = 0.15,
                     scale_row: np.ndarray | None = None) -> dict[str, Any]:
    """Generalised eigen-directions of ``RMS(Bv)`` against ``RMS(Lv)``."""
    p = 2 * C.N_COEF
    if Bm.shape[0] == 0 or L.shape[0] == 0:
        return {"vectors": np.zeros((p, 0)), "eigenvalues": np.zeros(0), "rms_l": np.zeros(0),
                "degenerate": True, "reason": "empty B or L"}
    Gb = Bm.T @ Bm / Bm.shape[0]
    Gl = L.T @ L / L.shape[0]
    Gl_reg = Gl + ridge * np.eye(p) / C.PER_CHANNEL
    if scale_row is not None:
        # project every row into the tangent space  scale_row . v = 0
        a = np.asarray(scale_row)
        na = float(a @ a)
        P = np.eye(p) - np.outer(a, a) / max(na, 1e-30)
        Gb = P @ Gb @ P
        Gl = P @ Gl @ P
        Gl_reg = P @ Gl_reg @ P + 0.0 * np.eye(p)
    from scipy.linalg import eigh

    try:
        vals, vecs = eigh(Gb, Gl_reg)
    except np.linalg.LinAlgError:
        return {"vectors": np.zeros((p, 0)), "eigenvalues": np.zeros(0), "rms_l": np.zeros(0),
                "degenerate": True, "reason": "eigh failed"}
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    keep = []
    rms = []
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        nb = float(np.sqrt(max(v @ Gb @ v, 0.0)))
        if nb <= 1e-14:
            continue
        v = v / nb
        if scale_row is not None:
            a = np.asarray(scale_row)
            v = v - a * (float(a @ v) / max(float(a @ a), 1e-30))
            v = v / max(float(np.sqrt(max(v @ Gb @ v, 0.0))), 1e-30)
        rl = float(np.sqrt(max(v @ Gl @ v, 0.0)))
        keep.append(v)
        rms.append(rl)
        if len(keep) >= max(j_max, 1) * 3:
            break
    keep = keep[:j_max]
    rms = rms[:j_max]
    selected = [i for i, r in enumerate(rms) if r <= l_max]
    return {"vectors": np.stack(keep, axis=1) if keep else np.zeros((p, 0)),
            "eigenvalues": vals[:len(keep)],
            "rms_l": np.asarray(rms),
            "selected": selected,
            "degenerate": False}


def free_directions(Bm: np.ndarray, *, j_max: int, scale_row: np.ndarray | None = None) -> dict[str, Any]:
    """The first J right singular directions of ``B`` (FREE-DIR control)."""
    if Bm.shape[0] == 0:
        return {"vectors": np.zeros((2 * C.N_COEF, 0)), "singular": np.zeros(0)}
    u, sv, vt = np.linalg.svd(Bm, full_matrices=False)
    vecs = []
    for i in range(min(j_max, vt.shape[0])):
        v = vt[i]
        if scale_row is not None:
            a = np.asarray(scale_row)
            v = v - a * (float(a @ v) / max(float(a @ a), 1e-30))
        nb = float(np.linalg.norm(Bm @ v))
        if nb <= 1e-14:
            continue
        vecs.append(v / nb)
    return {"vectors": np.stack(vecs, axis=1) if vecs else np.zeros((2 * C.N_COEF, 0)),
            "singular": sv}


def _support_mse(fam: FamilyData, model: SourceModel, delta: np.ndarray,
                 lam: np.ndarray, mode: str, k: int | None = None) -> float:
    n = model.n + delta[:C.N_COEF]
    d = model.d + delta[C.N_COEF:]
    graphs = fam.support if k is None else fam.support[:k]
    y = fam.y_support if k is None else fam.y_support[:k]
    N = np.zeros((len(graphs), C.N_OP))
    D = np.zeros_like(N)
    for i, ev in enumerate(graphs):
        N[i], D[i] = DS.vertices(ev, n, d, model.pi0, family=fam.family(),
                                 rewire=(mode == "rewire"), global3=(mode == "global3"))
    pred = (N @ lam) / (D @ lam)
    return float(np.mean((pred - y) ** 2))


def _source_mse(M_src: np.ndarray, y_src: np.ndarray, delta: np.ndarray,
                model: SourceModel) -> float:
    n = model.n + delta[:C.N_COEF]
    d = model.d + delta[C.N_COEF:]
    D = M_src @ d
    return float(np.mean(((M_src @ n) / np.maximum(D, 1e-12) - y_src) ** 2))


def carry_fit(fam: FamilyData, model: SourceModel, *, L: np.ndarray, M_src: np.ndarray,
              y_src: np.ndarray, alpha: float, k: int, mode: str = "point",
              kind: str = "carry", seed: int = 0) -> dict[str, Any]:
    """Joint bounded fit of the still-free coefficient directions and the mixing."""
    from scipy.optimize import minimize

    rows, n_inst = target_call_rows(fam, model, k)
    j_max = int(min(3, k // 8))
    scale_row = np.zeros(2 * C.N_COEF)
    D_ref = M_src @ model.d
    A_src = M_src / np.maximum(D_ref, 1e-12)[:, None]
    scale_row[C.N_COEF:] = A_src.mean(axis=0)
    Bm = b_matrix(rows)
    if kind == "carry":
        dirs = carry_directions(L, Bm, j_max=max(j_max, 1), scale_row=scale_row)
    else:
        dirs = free_directions(Bm, j_max=max(j_max, 1), scale_row=scale_row)
    vecs = np.asarray(dirs["vectors"])
    e0 = np.zeros(C.N_OP)
    e0[0] = 1.0
    point = fit_point(*family_vertices(fam, model), fam.y_support, alpha=alpha)
    base = {"n": model.n, "d": model.d}
    nominal_source = _source_mse(M_src, y_src, np.zeros(2 * C.N_COEF), model)
    sigma_fit = float(np.var(y_src))
    limit = nominal_source + 0.01 * sigma_fit

    if j_max < 1 or vecs.shape[1] == 0:
        return {"b": np.zeros(0), "lam": point["pi"], "J": 0, "degenerate": True,
                "delta": np.zeros(2 * C.N_COEF), "point": point,
                "vectors": np.zeros((2 * C.N_COEF, 0)), "rms_l": np.zeros(0), "kind": kind,
                "support_mse": point["objective"], "source_mse": nominal_source,
                "source_limit": limit, "source_ok": True, "bounds_violation": 0.0,
                "objective_gain_vs_point": 0.0, "n_instances": n_inst, "solver": "degenerate",
                "eigenvalues": np.zeros(0)}

    sel = [i for i in dirs.get("selected", list(range(vecs.shape[1])))]
    vecs = vecs[:, sel]
    J = int(min(j_max, vecs.shape[1]))
    vecs = vecs[:, :J]

    def unpack(x):
        b = x[:J]
        lam_raw = x[J:]
        lam = np.clip(lam_raw, 0, None)
        s = lam.sum()
        lam = lam / s if s > 0 else np.full(C.N_OP, 1.0 / C.N_OP)
        return b, lam

    def objective(x):
        b, lam = unpack(x)
        delta = vecs @ b
        mse = _support_mse(fam, model, delta, lam, mode, k)
        return mse + alpha * float(np.sum((lam - e0) ** 2)) + 0.02 * float(b @ b)

    def constraint_source(x):
        b, _ = unpack(x)
        return limit - _source_mse(M_src, y_src, vecs @ b, model)

    best = None
    starts = [np.concatenate([np.zeros(J), point["pi"]]),
              np.concatenate([np.zeros(J), np.full(C.N_OP, 0.25)])]
    for start in starts:
        res = minimize(objective, start, method="SLSQP",
                       bounds=[(-0.5, 0.5)] * J + [(0.0, 1.0)] * C.N_OP,
                       constraints=[{"type": "eq",
                                     "fun": lambda x: np.asarray([unpack(x)[1].sum() - 1.0]),
                                     "jac": lambda x: np.concatenate([np.zeros(J), np.ones(C.N_OP)])[None, :]},
                                    {"type": "ineq", "fun": constraint_source}],
                       options={"maxiter": 150, "ftol": 1e-12})
        x = np.asarray(res.x)
        val = objective(x)
        if best is None or val < best[0]:
            best = (val, x, res)
    assert best is not None
    val, x, res = best
    b, lam = unpack(x)
    delta = vecs @ b
    # feasibility of the primitive bounds
    dd = model.d + delta[C.N_COEF:]
    nn = model.n + delta[:C.N_COEF]
    bounds_viol = float(max(np.max(np.maximum(C.D_BOUND[0] - dd, 0)),
                            np.max(np.maximum(dd - C.D_BOUND[1], 0)),
                            np.max(np.maximum(np.abs(nn) - C.N_BOUND_RATIO * dd, 0))))
    src_mse = _source_mse(M_src, y_src, delta, model)
    return {
        "b": b, "lam": lam, "J": J, "delta": delta, "kind": kind,
        "vectors": vecs,
        "rms_l": (np.asarray(dirs.get("rms_l", np.zeros(0)))[:len(sel)][:J]
                  if len(dirs.get("rms_l", np.zeros(0))) else np.zeros(0)),
        "eigenvalues": np.asarray(dirs.get("eigenvalues", np.zeros(0)))[:J],
        "support_mse": val,
        "nominal_source_mse": nominal_source,
        "source_mse": src_mse,
        "source_limit": limit,
        "source_ok": bool(src_mse <= limit + 1e-12),
        "bounds_violation": bounds_viol,
        "point": point,
        "n_instances": n_inst,
        "solver": str(res.message),
        "objective_gain_vs_point": float(point["objective"] - val),
        "degenerate": False,
    }


# ---------------------------------------------------------------------------
# FRESH: the two calls' local table refit from target labels only
# ---------------------------------------------------------------------------


def _h_call_groups(fam: FamilyData, k: int | None = None) -> dict[str, Any]:
    template, key = fam.family()
    groups: dict[str, int] = {}
    calls: list[dict[int, int]] = []
    graphs = fam.support if k is None else fam.support[:k]
    for gid, ev in enumerate(graphs):
        pieces = ev.pieces
        flags = np.asarray([k == key for k in pieces.pt_keys[template]], dtype=bool)
        per_graph: dict[int, int] = {}
        for inst_i, inst in enumerate(pieces.pt[template]):
            if not flags[inst_i]:
                continue
            for row in inst.calls.tolist():
                for call in row:
                    phi = pieces.wedge_phi[int(call)]
                    h = hashlib.sha256(np.round(phi, 12).tobytes()).hexdigest()
                    if h not in groups:
                        groups[h] = len(groups)
                    per_graph[int(call)] = groups[h]
        calls.append(per_graph)
    return {"index": groups, "calls": calls, "n_groups": len(groups)}


def fresh_fit(fam: FamilyData, model: SourceModel, *, alpha: float, k: int | None = None,
              seed: int = 0, steps: int = 300, lr: float = 0.02) -> dict[str, Any]:
    """Refit the H-internal old values from the support labels only."""
    from scipy.optimize import minimize

    info = _h_call_groups(fam, k)
    graphs = fam.support if k is None else fam.support[:k]
    y_sup = fam.y_support if k is None else fam.y_support[:k]
    ng = info["n_groups"]
    if ng == 0:
        return {"error": "no H call groups", "n_groups": 0}
    e0 = np.zeros(C.N_OP)
    e0[0] = 1.0

    def build(gs, groups_per_graph, d_over, n_over):
        N = np.zeros((len(gs), C.N_OP))
        D = np.zeros_like(N)
        for i, ev in enumerate(gs):
            N[i], D[i] = DS.vertices_with_override(ev, model.n, model.d, model.pi0,
                                                   fam.family(), d_over, n_over,
                                                   groups_per_graph[i])
        return N, D

    rng = C.rng_from("fresh", seed)
    results = []
    for lam0 in (np.asarray([0.7, 0.1, 0.1, 0.1]), np.full(C.N_OP, 0.25)):
        raw = np.concatenate([np.zeros(ng * C.CHANNELS), np.zeros(ng * C.CHANNELS)])
        raw += 0.05 * rng.standard_normal(raw.size)

        def unpack(x):
            m = ng * C.CHANNELS
            d_over = 0.25 + 3.75 / (1.0 + np.exp(-x[m:]))
            n_over = 8.0 * d_over * np.tanh(x[:m])
            return d_over.reshape(ng, C.CHANNELS), n_over.reshape(ng, C.CHANNELS)

        def objective(x):
            d_over, n_over = unpack(x)
            N, D = build(graphs, info["calls"], d_over, n_over)
            pred = (N @ lam0) / (D @ lam0)
            return float(np.mean((pred - y_sup) ** 2)
                         + 0.01 * float(np.mean((d_over - 1.0) ** 2 + n_over ** 2))
                         + alpha * float(np.sum((lam0 - e0) ** 2)))

        res = minimize(objective, raw, method="L-BFGS-B",
                       options={"maxiter": steps, "maxfun": steps * 5, "ftol": 1e-14})
        d_over, n_over = unpack(np.asarray(res.x))
        Ns, Ds = build(graphs, info["calls"], d_over, n_over)
        results.append({"value": float(res.fun), "x": res.x, "lam": lam0,
                        "d": d_over, "n": n_over, "N": Ns, "D": Ds})
    best = min(results, key=lambda r: r["value"])
    return {"n_groups": ng, "groups": info["index"], "lam": best["lam"],
            "d": best["d"], "n": best["n"], "objective": best["value"],
            "all": [r["value"] for r in results]}


def query_call_groups(ev: DS.EvalGraph, fam: FamilyData,
                      groups: Mapping[str, int]) -> dict[int, int]:
    """Map a query graph's H-internal calls onto the support-side fresh groups."""
    template, key = fam.family()
    pieces = ev.pieces
    flags = np.asarray([k == key for k in pieces.pt_keys[template]], dtype=bool)
    out: dict[int, int] = {}
    if not flags.any():
        return out
    for inst_i, inst in enumerate(pieces.pt[template]):
        if not flags[inst_i]:
            continue
        for row in inst.calls.tolist():
            for call in row:
                phi = pieces.wedge_phi[int(call)]
                h = hashlib.sha256(np.round(phi, 12).tobytes()).hexdigest()
                if h in groups:
                    out[int(call)] = groups[h]
    return out
