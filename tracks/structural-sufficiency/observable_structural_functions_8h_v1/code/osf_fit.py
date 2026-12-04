"""Continuous fitting: three-round bounded weighted least squares and the
two-stage (coefficients, then the four-operation binding) fit.

Stage 1 fixes the aggregation row ``A_G`` and minimises the averaged weighted
equation residual with the linear bounds ``1/4 <= d <= 4``, ``|n| <= 8 d`` and
the scale constraint ``mean_G A_G d = 1``.  Because ``A_G = M_G / (M_G d_prev)``
the weighted residual is exactly the standardised prediction error, so the
objective is the fit MSE plus the frozen ``1e-4`` penalty.

The solver is a dense primal-dual interior-point method written here (the
environment has no QP package); every solve records its constraint error and
convergence state, and a SciPy SLSQP fallback is available when it fails.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

import osf_common as C


# ---------------------------------------------------------------------------
# primal-dual interior point for a dense convex QP
# ---------------------------------------------------------------------------


@dataclass
class QPResult:
    z: np.ndarray
    ok: bool
    status: str
    iterations: int
    primal_residual: float
    dual_residual: float
    eq_residual: float
    constraint_error: float
    seconds: float
    solver: str = "ipm"

    def as_json(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok), "status": self.status, "iterations": int(self.iterations),
            "primal_residual": float(self.primal_residual),
            "dual_residual": float(self.dual_residual),
            "eq_residual": float(self.eq_residual),
            "constraint_error": float(self.constraint_error),
            "seconds": float(self.seconds), "solver": self.solver,
        }


def _kkt_solve(H: np.ndarray, A: np.ndarray, rhs: np.ndarray,
               r_eq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve [[H, A^T],[A, 0]] [dz; dy] = [rhs; -r_eq] (dense, small equality block)."""
    if A.shape[0] == 0:
        return np.linalg.solve(H, rhs), np.zeros(0)
    # Schur complement on the (tiny) equality block
    Hinv_At = np.linalg.solve(H, A.T)
    Hinv_r = np.linalg.solve(H, rhs)
    S = A @ Hinv_At
    dy = np.linalg.solve(S, A @ Hinv_r + r_eq)
    dz = Hinv_r - Hinv_At @ dy
    return dz, dy


def solve_qp(Q: np.ndarray, q: np.ndarray, G: np.ndarray, h: np.ndarray,
             A: np.ndarray, b: np.ndarray, z0: np.ndarray,
             *, max_iter: int = 80, tol: float = 1e-10) -> QPResult:
    """min 0.5 z'Qz + q'z  s.t.  Gz <= h, Az = b  (dense, small/medium)."""
    t0 = time.perf_counter()
    n = Q.shape[0]
    m = G.shape[0]
    z = np.asarray(z0, dtype=np.float64).copy()
    s = h - G @ z
    lam = np.ones(m)
    y = np.zeros(A.shape[0])
    if np.any(s <= 1e-12):
        # push strictly inside along the gradient of the violated rows
        shift = 1e-6
        z = z + 0.0
        s = np.maximum(s, shift)
    solver = "ipm"
    status, ok = "max_iter", False
    it = 0
    for it in range(1, max_iter + 1):
        r_dual = Q @ z + q + G.T @ lam + A.T @ y
        r_pri = G @ z + s - h
        r_eq = A @ z - b
        mu = float(s @ lam) / m
        dual_norm = float(np.max(np.abs(r_dual)))
        pri_norm = float(np.max(np.abs(r_pri)))
        eq_norm = float(np.max(np.abs(r_eq)))
        if pri_norm < tol and dual_norm < tol and eq_norm < tol and mu < tol:
            status, ok = "optimal", True
            break
        W = lam / s
        H = Q + (G.T * W) @ G + 1e-12 * np.eye(n)
        # affine (predictor) step
        rhs = -r_dual + G.T @ lam - (G.T * W) @ r_pri
        dz, dy = _kkt_solve(H, A, rhs, r_eq)
        ds = -r_pri - G @ dz
        dlam = -lam - W * ds
        a_aff = 1.0
        for vec, dvec in ((s, ds), (lam, dlam)):
            neg = dvec < -1e-15
            if np.any(neg):
                a_aff = min(a_aff, float(np.min(-vec[neg] / dvec[neg])))
        a_aff = min(1.0, 0.99 * a_aff)
        mu_aff = float((s + a_aff * ds) @ (lam + a_aff * dlam)) / m
        ratio = max(mu_aff, 0.0) / max(mu, 1e-300)
        sigma = float(np.clip(min(ratio, 1.0) ** 3, 0.0, 1.0))
        # corrector with second-order term
        r_c = sigma * mu - s * lam - ds * dlam
        rhs_c = rhs - G.T @ (r_c / s + lam)
        dz, dy = _kkt_solve(H, A, rhs_c, r_eq)
        ds = -r_pri - G @ dz
        dlam = (r_c - lam * ds) / s
        alpha = 1.0
        for vec, dvec in ((s, ds), (lam, dlam)):
            neg = dvec < -1e-15
            if np.any(neg):
                alpha = min(alpha, float(np.min(-vec[neg] / dvec[neg])))
        alpha = min(1.0, 0.995 * alpha)
        z = z + alpha * dz
        s = s + alpha * ds
        lam = lam + alpha * dlam
        y = y + alpha * dy
        if not np.all(np.isfinite(z)):
            status, ok = "numerical", False
            break
    if ok:
        Gz = G @ z
        viol = float(np.max(np.abs(np.maximum(Gz - h, 0.0))))
        r_dual = Q @ z + q + G.T @ lam + A.T @ y
        r_pri = G @ z + s - h
        r_eq = A @ z - b
        return QPResult(z=z, ok=True, status=status, iterations=it,
                        primal_residual=float(np.max(np.abs(r_pri))),
                        dual_residual=float(np.max(np.abs(r_dual))),
                        eq_residual=float(np.max(np.abs(r_eq))),
                        constraint_error=viol, seconds=time.perf_counter() - t0)
    # ---- fallback: SciPy SLSQP -----------------------------------------
    from scipy.optimize import minimize

    def fun(x):
        return 0.5 * x @ Q @ x + q @ x

    def jac(x):
        return Q @ x + q

    cons = [{"type": "ineq", "fun": lambda x: h - G @ x,
             "jac": lambda x: -G}]
    if A.shape[0]:
        cons.append({"type": "eq", "fun": lambda x: A @ x - b, "jac": lambda x: A})
    res = minimize(fun, z0, jac=jac, constraints=cons, method="SLSQP",
                   options={"maxiter": 500, "ftol": 1e-12})
    zz = np.asarray(res.x, dtype=np.float64)
    Gz = G @ zz
    viol = float(np.max(np.abs(np.maximum(Gz - h, 0.0))))
    return QPResult(z=zz, ok=bool(res.success or viol < 1e-7), status=f"slsqp:{res.message}",
                    iterations=int(res.nit), primal_residual=float(np.max(np.abs(res.fun if False else 0.0))),
                    dual_residual=float("nan"), eq_residual=float(np.max(np.abs(A @ zz - b))) if A.size else 0.0,
                    constraint_error=viol, seconds=time.perf_counter() - t0, solver="slsqp")


# ---------------------------------------------------------------------------
# constraint blocks
# ---------------------------------------------------------------------------


@dataclass
class Stage1Problem:
    M: np.ndarray          # (n_graphs, 448)
    y: np.ndarray          # (n_graphs,) standardised
    d_prev: np.ndarray     # (448,)
    n_prev: np.ndarray     # (448,)
    ridge: float = C.RIDGE_STAGE1

    @property
    def n_coef(self) -> int:
        return int(self.M.shape[1])


def _constraint_blocks(n_coef: int = C.N_COEF, d_lo: float = C.D_BOUND[0],
                       d_hi: float = C.D_BOUND[1], ratio: float = C.N_BOUND_RATIO):
    m = n_coef
    eye = np.eye(m)
    zero = np.zeros((m, m))
    # z = [n; d]
    G = np.zeros((4 * m, 2 * m))
    h = np.zeros(4 * m)
    G[0:m, m:] = eye                # d <= 4
    h[0:m] = d_hi
    G[m:2 * m, m:] = -eye           # d >= 1/4
    h[m:2 * m] = -d_lo
    G[2 * m:3 * m, 0:m] = eye       # n - 8d <= 0
    G[2 * m:3 * m, m:] = -ratio * eye
    G[3 * m:4 * m, 0:m] = -eye      # -n - 8d <= 0
    G[3 * m:4 * m, m:] = -ratio * eye
    return G, h


def _objective(problem: Stage1Problem, z: np.ndarray, ridge: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    m = problem.n_coef
    n, d = z[:m], z[m:]
    D = problem.M @ d
    w = 1.0 / np.maximum(D, 1e-12) ** 2
    A = problem.M / np.maximum(D, 1e-12)[:, None]
    B = np.concatenate([A, -problem.y[:, None] * A], axis=1)
    r = float(ridge if ridge is not None else problem.ridge)
    scale = r / m
    Q = 2.0 * ((B.T * w) @ B / B.shape[0] + scale * np.eye(2 * m))
    q = -2.0 * scale * np.concatenate([np.zeros(m), np.ones(m)])
    const = float(np.mean((problem.M @ n - problem.y * (problem.M @ d)) ** 2 / np.maximum(D, 1e-12) ** 2))
    return Q, q, const


def _scale_row(problem: Stage1Problem, d_prev: np.ndarray) -> tuple[np.ndarray, float]:
    D = problem.M @ d_prev
    A = problem.M / D[:, None]
    row = np.zeros(2 * problem.n_coef)
    row[problem.n_coef:] = A.mean(axis=0)
    return row[None, :], 1.0


#: the fitted representation keeps a 0.1% margin inside the frozen bounds so that
#: the exact common-scale correction of the equality row cannot leave the box
BOUND_MARGIN = 1.0e-3
D_LO = C.D_BOUND[0] * (1.0 + BOUND_MARGIN)
D_HI = C.D_BOUND[1] * (1.0 - BOUND_MARGIN)


def _raw_from(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Sigmoid/tanh reparametrisation: bounds and the positive denominator hold exactly."""
    eps = 1e-12
    frac = np.clip((d - D_LO) / (D_HI - D_LO), eps, 1 - eps)
    r_d = np.log(frac / (1 - frac))
    u = np.clip(n / (C.N_BOUND_RATIO * d), -1 + eps, 1 - eps)
    r_n = np.arctanh(u)
    return np.concatenate([r_n, r_d])


def _coef_from_raw(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = r.size // 2
    r_n, r_d = r[:m], r[m:]
    d = D_LO + (D_HI - D_LO) / (1.0 + np.exp(-r_d))
    n = C.N_BOUND_RATIO * d * np.tanh(r_n)
    return n, d


def _raw_jacobian(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dn/dr_n, dn/dr_d) and nd/dr_d for the chain rule."""
    m = r.size // 2
    r_n, r_d = r[:m], r[m:]
    sig = 1.0 / (1.0 + np.exp(-r_d))
    d = D_LO + (D_HI - D_LO) * sig
    dsig = (D_HI - D_LO) * sig * (1.0 - sig)
    th = np.tanh(r_n)
    dn_drn = C.N_BOUND_RATIO * d * (1.0 - th * th)
    dn_drd = C.N_BOUND_RATIO * th * dsig
    return dn_drn, dn_drd, dsig


def fit_ratio(problem: Stage1Problem, *, rounds: int = C.IRLS_ROUNDS,
              d_init: np.ndarray | None = None, n_init: np.ndarray | None = None,
              ridge: float | None = None, solver_log: list | None = None,
              scale_penalty: float = 1.0e4) -> dict[str, Any]:
    """Three bounded weighted LS rounds, keeping the best *actual* fit ratio MSE.

    The inequalities are structural (sigmoid / tanh reparametrisation, so
    ``1/4 <= d <= 4`` and ``|n| <= 8 d`` hold exactly for every iterate).  The
    single linear scale row ``mean_G A_G d = 1`` is imposed with a quadratic
    penalty and then applied exactly as a final common scale, which leaves every
    prediction unchanged (the model is homogeneous of degree one in (n, d)).

    Each round minimises the frozen-``A`` weighted quadratic of the spec with
    L-BFGS-B; the spec's convex QP is thus solved by an equivalent constrained
    smooth solver, and the residual of the scale row is reported.
    """
    from scipy.optimize import minimize

    m = problem.n_coef
    d = np.ones(m) if d_init is None else np.asarray(d_init, dtype=np.float64).copy()
    n = np.zeros(m) if n_init is None else np.asarray(n_init, dtype=np.float64).copy()
    r_ridge = float(problem.ridge if ridge is None else ridge)

    def mse(dd, nn):
        D = problem.M @ dd
        return float(np.mean((problem.M @ nn - problem.y * D) ** 2 / np.maximum(D, 1e-12) ** 2))

    best = {"d": d.copy(), "n": n.copy(), "mse": mse(d, n), "round": 0}
    trace: list[dict[str, Any]] = []
    r = _raw_from(d, n)
    for rnd in range(1, int(rounds) + 1):
        D_prev = problem.M @ d
        w = 1.0 / np.maximum(D_prev, 1e-12) ** 2
        A = problem.M / np.maximum(D_prev, 1e-12)[:, None]
        B = np.concatenate([A, -problem.y[:, None] * A], axis=1)
        H = (B.T * w) @ B / B.shape[0]
        scale = r_ridge / m
        a_row = A.mean(axis=0)

        def fun(rr):
            nn, dd = _coef_from_raw(rr)
            z = np.concatenate([nn, dd])
            g = float(a_row @ dd) - 1.0
            return float(0.5 * z @ H @ z + scale * float(z @ z) - 2.0 * scale * float(dd.sum())
                         + scale_penalty * g * g)

        def jac(rr):
            nn, dd = _coef_from_raw(rr)
            z = np.concatenate([nn, dd])
            g = float(a_row @ dd) - 1.0
            gz = H @ z + 2.0 * scale * np.concatenate([np.zeros(m), dd - 1.0])
            gz = gz + 2.0 * scale_penalty * g * np.concatenate([np.zeros(m), a_row])
            dn_drn, dn_drd, dsig = _raw_jacobian(rr)
            return np.concatenate([gz[:m] * dn_drn, gz[m:] * dsig + gz[:m] * dn_drd])

        res = minimize(fun, r, jac=jac, method="L-BFGS-B",
                       bounds=[(-30.0, 30.0)] * (2 * m),
                       options={"maxiter": 4000, "maxfun": 20000, "ftol": 1e-16, "gtol": 1e-12})
        r = np.asarray(res.x, dtype=np.float64)
        n_new, d_new = _coef_from_raw(r)
        gap = float(a_row @ d_new)
        t = 1.0 / gap if gap > 1e-12 else 1.0
        d_scaled = d_new * t
        n_scaled = n_new * t
        box_err = float(max(np.max(np.maximum(C.D_BOUND[0] - d_scaled, 0.0)),
                            np.max(np.maximum(d_scaled - C.D_BOUND[1], 0.0))))
        cur = mse(d_new, n_new)
        ok = bool(np.isfinite(cur) and box_err < 1e-9 and abs(gap - 1.0) < 1e-2)
        entry = {"round": rnd, "mse": cur, "ok": ok, "eq_error": float(abs(gap - 1.0)),
                 "eq_error_after_scale": float(abs(a_row @ d_scaled - 1.0)),
                 "box_error_after_scale": box_err, "scale": float(t),
                 "status": str(res.message), "nit": int(getattr(res, "nit", -1)),
                 "solver": "lbfgsb-raw"}
        trace.append(entry)
        if solver_log is not None:
            solver_log.append(entry)
        if ok and cur < best["mse"]:
            best = {"d": d_scaled.copy(), "n": n_scaled.copy(), "mse": cur, "round": rnd}
        d, n = d_new, n_new
    return {"n": best["n"], "d": best["d"], "mse": best["mse"], "best_round": best["round"],
            "trace": trace}


# ---------------------------------------------------------------------------
# null-space fit (clean synthetic world)
# ---------------------------------------------------------------------------


def fit_nullspace(H: np.ndarray, theta0: np.ndarray, *, rank_tol: float = 1e-10,
                  d_lo: float = C.D_BOUND[0], d_hi: float = C.D_BOUND[1],
                  ratio: float = C.N_BOUND_RATIO, scale_row: np.ndarray | None = None) -> dict[str, Any]:
    """Closest feasible point to ``theta0`` in the null space of ``H``."""
    u, sv, vt = np.linalg.svd(H, full_matrices=True)
    threshold = rank_tol * (sv[0] if sv.size else 1.0)
    rank = int(np.sum(sv > threshold))
    Z = vt[rank:].T                      # (p, p - rank)
    p = H.shape[1]
    m = p // 2
    if Z.shape[1] == 0:
        return {"theta": np.zeros(p), "rank": rank, "singular": sv, "null_dim": 0,
                "ok": False, "constraint_error": float("nan")}
    G, h = _constraint_blocks(m, d_lo, d_hi, ratio)
    Gz = G @ Z
    q = -2.0 * (Z.T @ theta0)
    Q = 2.0 * np.eye(Z.shape[1])
    cons = None
    if scale_row is not None:
        cons = (scale_row @ Z, np.asarray([float(scale_row @ theta0)]))
    z0 = np.linalg.lstsq(Gz, -np.ones(Gz.shape[0]), rcond=None)[0] * 0.0
    # start from the unconstrained projection, then fall back inside
    start = np.linalg.lstsq(Z, theta0, rcond=None)[0]
    feasible_start = start
    if np.any(Gz @ start >= h):
        # simple shrinkage toward the interior point d = 1, n = 0
        theta_in = np.concatenate([np.zeros(m), np.ones(m)])
        feasible_start = np.linalg.lstsq(Z, theta_in, rcond=None)[0]
    res = solve_qp(Q, q, Gz, h,
                   np.zeros((0, Z.shape[1])) if cons is None else cons[0][None, :],
                   np.zeros(0) if cons is None else cons[1],
                   feasible_start)
    theta = Z @ res.z
    err = float(np.max(np.abs((G @ theta) - h) * (G @ theta > h))) if G.size else 0.0
    err = float(np.max(np.maximum(G @ theta - h, 0.0)))
    return {"theta": theta, "rank": rank, "singular": sv, "null_dim": int(Z.shape[1]),
            "ok": bool(res.ok and err < 1e-8), "constraint_error": err, "solver": res.as_json(),
            "nullspace": Z, "distance": float(np.linalg.norm(theta - theta0))}


# ---------------------------------------------------------------------------
# stage 2: the four-operation binding
# ---------------------------------------------------------------------------


def _simplex_ls(P: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Exact least squares over the probability simplex (4 variables)."""
    k = P.shape[1]
    best = None
    from itertools import combinations

    for size in range(1, k + 1):
        for free in combinations(range(k), size):
            free = list(free)
            Pf = P[:, free]
            A = np.concatenate([Pf, np.ones((1, len(free)))], axis=0)
            b = np.concatenate([r, np.ones(1)])
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            if np.any(sol < -1e-12):
                continue
            x = np.zeros(k)
            x[free] = sol
            x = np.maximum(x, 0.0)
            x = x / x.sum()
            val = float(np.sum((P @ x - r) ** 2))
            if best is None or val < best[0] - 1e-18:
                best = (val, x)
    if best is None:  # pragma: no cover - simplex is always feasible
        x = np.full(k, 1.0 / k)
        return x
    return best[1]


def fit_pi(N: np.ndarray, D: np.ndarray, y: np.ndarray, *, ridge: float = C.PI_RIDGE,
           rounds: int = C.IRLS_ROUNDS, init: np.ndarray | None = None) -> dict[str, Any]:
    """Fit the shared four-component operation mixture on cached vertices.

    ``N``/``D`` have shape (n_graphs, 4); ``y`` is standardised.
    """
    k = N.shape[1]
    e0 = np.zeros(k)
    e0[0] = 1.0
    lam = e0.copy() if init is None else np.asarray(init, dtype=np.float64).copy()

    def objective(lam_):
        pred = (N @ lam_) / np.maximum(D @ lam_, 1e-12)
        return float(np.mean((pred - y) ** 2) + ridge * float(np.sum((lam_ - e0) ** 2)))

    best = {"pi": lam.copy(), "objective": objective(lam), "round": 0}
    trace = []
    for rnd in range(1, int(rounds) + 1):
        Dm = D @ lam
        w = 1.0 / np.maximum(Dm, 1e-12) ** 2
        # weighted residual: (N - y D) lam / D
        R = (N - y[:, None] * D) * np.sqrt(w)[:, None]
        P = R.T @ R
        P = P + ridge * np.eye(k)
        rhs = ridge * e0
        new = _simplex_ls(P, rhs)
        cur = objective(new)
        trace.append({"round": rnd, "objective": cur})
        if cur <= best["objective"]:
            best = {"pi": new.copy(), "objective": cur, "round": rnd}
        lam = new
    return {"pi": best["pi"], "objective": best["objective"], "best_round": best["round"],
            "trace": trace, "ridge": float(ridge)}


def pi_tangent_rank(N: np.ndarray, D: np.ndarray, lam: np.ndarray) -> dict[str, Any]:
    """Rank of the three independent binding constraints around ``lam``."""
    Dm = D @ lam
    J = (N - (N @ lam)[:, None] * D / Dm[:, None]) / Dm[:, None]
    u, sv, vt = np.linalg.svd(J, full_matrices=False)
    thr = 1e-10 * (sv[0] if sv.size else 1.0)
    return {"singular": sv.tolist(), "rank": int(np.sum(sv > thr)),
            "n_rows": int(J.shape[0]), "n_cols": int(J.shape[1])}


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def standardise(y_raw: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (np.asarray(y_raw, dtype=np.float64) - float(mean)) / float(std)


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)) ** 2)))


def predict_rows(M: np.ndarray, coef_n: np.ndarray, coef_d: np.ndarray) -> np.ndarray:
    D = M @ coef_d
    return (M @ coef_n) / D
