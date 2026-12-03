"""SPDL-v0 models: direct ridge, fixed/variable threshold-direction decision models,
direct MLP, plus the survival-integral and piecewise-linear root recovery.

All four arms read the *same* non-negative design matrix, column order, rows and
scaling.  R / F / V are float64 convex problems; the MLP is the only torch model
and runs on CPU with ``torch.set_num_threads(<=8)``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

import spdl_common as C


# ---------------------------------------------------------------------------
# fitting context: scaler, label standardisation, thresholds, ramp basis
# ---------------------------------------------------------------------------


class FitContext:
    """Everything that is fitted on a fitting range (D_fit or full Official Train)."""

    def __init__(self, X_raw: sp.csr_matrix, y: np.ndarray, rows: np.ndarray,
                 label: str) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        self.label = label
        self.scaler = _fit_scaler(X_raw, self.rows)
        self.X = np.asarray(apply_scaler(X_raw, self.scaler["scale"]).todense(), dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        yfit = self.y[self.rows]
        self.mu = float(yfit.mean())
        self.sigma = float(yfit.std(ddof=0))
        L, U = float(yfit.min()), float(yfit.max())
        self.L, self.U = L, U
        self.l = (L - self.mu) / self.sigma
        self.u = (U - self.mu) / self.sigma
        self.t = self.l + (np.arange(C.N_THRESHOLDS) + 0.5) * (self.u - self.l) / C.N_THRESHOLDS
        self.kappa = self.l + np.arange(C.N_KNOTS) * (self.u - self.l) / (C.N_KNOTS - 1)
        self.R, self.Cmat = ramp_design(self.t, self.kappa)
        self.Rk, self.Ck = ramp_design(self.kappa, self.kappa)
        self.z = (self.y - self.mu) / self.sigma
        self.n_features = self.X.shape[1]

    def b(self, rows: np.ndarray) -> np.ndarray:
        """Threshold supervision b_ik = 1[z_i > t_k] (single real label per graph)."""
        z = self.z[np.asarray(rows, dtype=np.int64)]
        return (z[:, None] > self.t[None, :]).astype(np.float64)

    def meta(self) -> dict[str, Any]:
        return {"label": self.label, "n_rows": int(self.rows.size),
                "mu": self.mu, "sigma": self.sigma, "L": self.L, "U": self.U,
                "l": float(self.l), "u": float(self.u),
                "n_features": int(self.n_features),
                "scaler_columns_without_positive": int(self.scaler["n_columns_without_positive"]),
                "scaler_scale_min": float(self.scaler["scale"][self.scaler["scale"] > 0].min()),
                "scaler_scale_max": float(self.scaler["scale"].max()),
                "t_first": float(self.t[0]), "t_last": float(self.t[-1])}


def _fit_scaler(X: sp.csr_matrix, rows: np.ndarray) -> dict[str, Any]:
    sub = X[rows]
    scale = np.ones(X.shape[1], dtype=np.float64)
    rms = np.zeros(X.shape[1], dtype=np.float64)
    n_pos = np.zeros(X.shape[1], dtype=np.int64)
    dense = np.asarray(sub.todense(), dtype=np.float64)
    nz = dense > 0
    counts = nz.sum(axis=0)
    sums = np.where(nz, dense, 0.0)
    sq = np.einsum("ij,ij->j", sums, sums)
    n_pos[:] = counts
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(sq / np.maximum(counts, 1))
    rms[counts == 0] = 0.0
    scale = np.where(rms > 0, rms, 1.0)
    scale[0] = 1.0
    del dense
    return {"rms": rms, "scale": scale, "n_nonzero_fit": n_pos,
            "n_columns_without_positive": int((counts == 0).sum())}


def apply_scaler(X: sp.csr_matrix, scale: np.ndarray) -> sp.csr_matrix:
    return sp.csr_matrix(X.multiply(1.0 / scale[None, :]))


def ramp_design(t: np.ndarray, kappa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R[k, j] = r_j(t_k); Cmat[k] = [1, -R[k]] (row of the decision-function basis)."""
    t = np.asarray(t, dtype=np.float64)
    kappa = np.asarray(kappa, dtype=np.float64)
    R = np.zeros((t.size, C.N_KNOTS - 1), dtype=np.float64)
    for j in range(C.N_KNOTS - 1):
        lo, hi = kappa[j], kappa[j + 1]
        R[:, j] = np.clip((t - lo) / (hi - lo), 0.0, 1.0)
    Cmat = np.concatenate([np.ones((t.size, 1)), -R], axis=1)
    return R, Cmat


# ---------------------------------------------------------------------------
# R: direct ridge (intercept / constant coordinate unpenalised)
# ---------------------------------------------------------------------------


class Ridge:
    def __init__(self, lam: float) -> None:
        self.lam = float(lam)
        self.w: np.ndarray | None = None

    def fit(self, ctx: FitContext, rows: np.ndarray) -> "Ridge":
        rows = np.asarray(rows, dtype=np.int64)
        X = ctx.X[rows]
        z = ctx.z[rows]
        D = X.shape[1]
        G = X.T @ X / rows.size
        b = X.T @ z / rows.size
        pen = np.full(D, self.lam, dtype=np.float64)
        pen[0] = 0.0
        G[np.diag_indices(D)] += pen
        self.w = np.linalg.solve(G, b)
        self.info = {"lambda": self.lam, "iterations": 1,
                     "solve": "normal equations, constant coordinate unpenalised",
                     "condition_number_estimate": float(np.linalg.cond(G))}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w

    def predict_std(self, ctx: FitContext, rows: np.ndarray) -> np.ndarray:
        return self.predict(ctx.X[np.asarray(rows, dtype=np.int64)])


# ---------------------------------------------------------------------------
# F / V: threshold-conditioned monotone decision function
# ---------------------------------------------------------------------------


class DecisionModel:
    """H(G,t) = x(G)^T [a - sum_j d_j r_j(t)] with d_j >= 0 and d_j[const] >= 1e-4.

    ``arm="F"`` fixes ``d_j[s]=0`` for every structure coordinate; ``arm="V"`` lets
    every structure coordinate vary with the threshold.
    """

    def __init__(self, arm: str, n_features: int, lam: float) -> None:
        if arm not in ("F", "V"):
            raise ValueError(arm)
        self.arm = arm
        self.D = int(n_features)
        self.lam = float(lam)
        self.n_free_d = 1 if arm == "F" else self.D
        self.n_params = self.D + (C.N_KNOTS - 1) * self.n_free_d
        self.W: np.ndarray | None = None
        self.trace: list[dict[str, Any]] = []

    # -- packing ----------------------------------------------------------
    def bounds(self) -> list[tuple[float, float]]:
        lo = [-np.inf] * self.D + [0.0] * ((C.N_KNOTS - 1) * self.n_free_d)
        hi = [np.inf] * self.n_params
        for j in range(C.N_KNOTS - 1):
            lo[self.D + j * self.n_free_d] = C.CONST_DESCENT_MIN
        return list(zip(lo, hi))

    def unpack(self, theta: np.ndarray) -> np.ndarray:
        a = np.asarray(theta[: self.D], dtype=np.float64)
        if self.arm == "F":
            d = np.zeros((C.N_KNOTS - 1, self.D), dtype=np.float64)
            d[:, 0] = theta[self.D:]
        else:
            d = np.asarray(theta[self.D:], dtype=np.float64).reshape(C.N_KNOTS - 1, self.D)
        return np.vstack([a[None, :], d])

    def pack(self, W: np.ndarray) -> np.ndarray:
        if self.arm == "F":
            return np.concatenate([W[0], W[1:, 0]])
        return np.concatenate([W[0], W[1:].ravel()])

    # -- objective --------------------------------------------------------
    def loss_grad(self, theta: np.ndarray, X: np.ndarray, Cmat: np.ndarray,
                  B: np.ndarray) -> tuple[float, np.ndarray]:
        n, K = B.shape
        W = self.unpack(theta)
        G1 = X @ W.T                      # n x 9
        H = G1 @ Cmat.T                   # n x K
        # stable BCEWithLogits
        loss_bce = float(np.mean(np.logaddexp(0.0, H) - B * H))
        P = (0.5 * (1.0 + np.tanh(0.5 * H)) - B) / (n * K)
        G1bar = P @ Cmat                  # n x 9
        grad_W = G1bar.T @ X              # 9 x D
        # penalty: identical function of w(t) for F and V
        CtC = Cmat.T @ Cmat               # 9 x 9
        coef = self.lam / C.LAMBDA_L2_DIV
        reg = 0.0
        grad_reg = np.zeros_like(W)
        # structural penalty: sum_k ||w_struct(t_k)||^2 = tr(Wn^T CtC Wn) with
        # Wn = W[:, 1:] (the constant coordinate is excluded).  This is a proper
        # PSD quadratic form of the *decision function*, so F and V face the same
        # penalty whenever they realise the same w(t).
        Wn = W[:, 1:]
        if coef > 0 and Wn.size:
            CWn = CtC @ Wn
            reg = coef * float(np.sum(CWn * Wn))
            grad_reg[:, 1:] = 2.0 * coef * CWn
        CW = CtC @ W
        reg += C.STAB_EPS * float(np.sum(CW * W))
        grad_reg += 2.0 * C.STAB_EPS * CW
        grad_W = grad_W + grad_reg
        if self.arm == "F":
            g = np.concatenate([grad_W[0], grad_W[1:, 0]])
        else:
            g = np.concatenate([grad_W[0], grad_W[1:].ravel()])
        return loss_bce + reg, g

    def fit(self, ctx: FitContext, rows: np.ndarray, theta0: np.ndarray | None = None,
            maxiter: int = 3000, gtol: float = 1e-6, ftol: float = 1e-12,
            maxcor: int = 10, maxls: int = 50) -> "DecisionModel":
        """Projected L-BFGS with Armijo backtracking on the box-constrained objective.

        (scipy's L-BFGS-B pays a fixed O(n) Fortran overhead per iteration that made
        the 14.7k-parameter V fit 25x slower than the arithmetic requires; the
        arithmetic itself is 8 ms per function+gradient evaluation.)
        """
        rows = np.asarray(rows, dtype=np.int64)
        X = ctx.X[rows]
        B = ctx.b(rows)
        Cmat = ctx.Cmat
        lo = np.array([b[0] for b in self.bounds()], dtype=np.float64)
        hi = np.array([b[1] for b in self.bounds()], dtype=np.float64)
        if theta0 is None:
            theta = np.zeros(self.n_params, dtype=np.float64)
            theta[self.D::self.n_free_d] = C.CONST_DESCENT_MIN
        else:
            theta = np.asarray(theta0, dtype=np.float64).copy()
        theta = np.clip(theta, lo, hi)
        t0 = time.perf_counter()
        f, g = self.loss_grad(theta, X, Cmat, B)
        nfev, nit, fails = 1, 0, 0
        status, message = "maxiter", "iteration limit reached"
        S: list[np.ndarray] = []
        Y: list[np.ndarray] = []
        hist = [float(f)]
        for it in range(maxiter):
            nit = it + 1
            pg = theta - np.clip(theta - g, lo, hi)      # projected gradient
            pg_inf = float(np.max(np.abs(pg)))
            if pg_inf <= gtol:
                status, message = "converged", "projected gradient below gtol"
                break
            d = _two_loop(pg, S, Y)
            d = -d
            # feasible-descent correction along the active set
            if float(pg @ d) >= 0.0:
                d = -pg
            slope = float(g @ d)
            if slope >= 0.0:
                d = -pg
                slope = float(g @ d)
            accepted = False
            f_new, g_new, theta_new = f, g, theta
            for d_try in (d, -pg):
                dmax = float(np.max(np.abs(d_try)))
                alpha = 1.0 if dmax <= 1.0 else 1.0 / dmax
                for _ls in range(maxls):
                    theta_try = np.clip(theta + alpha * d_try, lo, hi)
                    step = theta_try - theta
                    if not np.any(step):
                        alpha *= 0.5
                        continue
                    f_try, g_try = self.loss_grad(theta_try, X, Cmat, B)
                    nfev += 1
                    if f_try <= f + 1e-4 * float(g @ step):
                        theta_new, f_new, g_new = theta_try, f_try, g_try
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break
            if not accepted:
                fails += 1
                status, message = "linesearch_failed", "Armijo line search failed"
                break
            s_vec = theta_new - theta
            y_vec = g_new - g
            sy = float(s_vec @ y_vec)
            if sy > 1e-12 * max(1.0, float(np.linalg.norm(s_vec) * np.linalg.norm(y_vec))):
                S.append(s_vec)
                Y.append(y_vec)
                if len(S) > maxcor:
                    S.pop(0)
                    Y.pop(0)
            rel = (f - f_new) / max(1e-30, abs(f))
            theta, f, g = theta_new, f_new, g_new
            hist.append(float(f))
            if rel <= ftol and pg_inf <= 1e3 * gtol:
                status, message = "converged", "relative objective decrease below ftol"
                break
        pg = theta - np.clip(theta - g, lo, hi)
        self.W = self.unpack(theta)
        self.theta = theta
        self.seconds = time.perf_counter() - t0
        self.info = {
            "arm": self.arm, "lambda": self.lam, "n_params": int(self.n_params),
            "n_free_structure_directions": int(self.n_free_d * (C.N_KNOTS - 1)),
            "status": status, "success": bool(status == "converged"),
            "message": message, "nit": int(nit), "nfev": int(nfev),
            "linesearch_failures": int(fails),
            "objective": float(f), "seconds": round(self.seconds, 3),
            "projected_gradient_inf": float(np.max(np.abs(pg))),
            "grad_inf": float(np.max(np.abs(g))),
            "gtol": gtol, "ftol": ftol, "maxcor": maxcor, "maxls": maxls,
            "optimizer": "projected L-BFGS (numpy), Armijo backtracking",
            "objective_history_head": hist[:5], "objective_history_tail": hist[-3:],
        }
        return self

    # -- decision function -------------------------------------------------
    def Wmat(self) -> np.ndarray:
        return self.W

    def H(self, X: np.ndarray, Cmat: np.ndarray) -> np.ndarray:
        return (X @ self.W.T) @ Cmat.T

    def H_at(self, X: np.ndarray, t: np.ndarray) -> np.ndarray:
        """H at arbitrary t (ramp basis recomputed for the given knots)."""
        _, Cm = ramp_design(t, self._kappa)
        return self.H(X, Cm)

    def set_kappa(self, kappa: np.ndarray) -> None:
        self._kappa = np.asarray(kappa, dtype=np.float64)


def _two_loop(grad: np.ndarray, S: list[np.ndarray], Y: list[np.ndarray]) -> np.ndarray:
    """L-BFGS two-loop recursion (returns H_k grad, to be negated by the caller)."""
    q = grad.copy()
    if not S:
        return q
    a = []
    for s_vec, y_vec in zip(reversed(S), reversed(Y)):
        rho = 1.0 / float(s_vec @ y_vec)
        alpha = rho * float(s_vec @ q)
        q = q - alpha * y_vec
        a.append((alpha, rho, s_vec, y_vec))
    s_last, y_last = S[-1], Y[-1]
    q = q * (float(s_last @ y_last) / float(y_last @ y_last))
    for alpha, rho, s_vec, y_vec in reversed(a):
        beta = rho * float(y_vec @ q)
        q = q + (alpha - beta) * s_vec
    return q


def _projected_gradient(theta: np.ndarray, grad: np.ndarray,
                        bounds: list[tuple[float, float]]) -> np.ndarray:
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    out = grad.copy()
    out[(theta <= lo + 1e-15) & (grad > 0)] = 0.0
    out[(theta >= hi - 1e-15) & (grad < 0)] = 0.0
    return out


# ---------------------------------------------------------------------------
# recovery: survival integral and piecewise-linear root
# ---------------------------------------------------------------------------


def survival_integral(H: np.ndarray, ctx: FitContext) -> np.ndarray:
    """yhat = mu + sigma * [ l + (u-l)/64 * sum_k p_k ] with p_k = sigmoid(H_k)."""
    p = 0.5 * (1.0 + np.tanh(0.5 * H))
    width = (ctx.u - ctx.l) / C.N_THRESHOLDS
    return ctx.mu + ctx.sigma * (ctx.l + width * p.sum(axis=1))


def root_piecewise_linear(Hk: np.ndarray, kappa: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact root of the piecewise-linear H on [kappa_0, kappa_8]; clamped outside."""
    Hk = np.asarray(Hk, dtype=np.float64)
    n = Hk.shape[0]
    z = np.empty(n, dtype=np.float64)
    signal = Hk[:, 0] <= 0.0
    below = Hk[:, -1] > 0.0                                  # root above the range
    interior = ~(signal | below)
    idx = np.flatnonzero(interior)
    if idx.size:
        H = Hk[idx]
        j = np.argmax(H <= 0.0, axis=1) - 1                  # first crossing, left index
        j = np.clip(j, 0, kappa.size - 2)
        h0 = H[np.arange(idx.size), j]
        h1 = H[np.arange(idx.size), j + 1]
        frac = h0 / (h0 - h1)
        z[idx] = kappa[j] + frac * (kappa[j + 1] - kappa[j])
    z[below] = kappa[-1]
    z[signal] = kappa[0]
    resid = np.zeros(n, dtype=np.float64)
    if idx.size:
        H = Hk[idx]
        j = np.clip(np.argmax(H <= 0.0, axis=1) - 1, 0, kappa.size - 2)
        # linear interpolation residual (should be ~0 by construction)
        h0 = H[np.arange(idx.size), j]
        h1 = H[np.arange(idx.size), j + 1]
        frac = np.clip((z[idx] - kappa[j]) / (kappa[j + 1] - kappa[j]), 0.0, 1.0)
        resid[idx] = h0 + frac * (h1 - h0)
    return z, {"n_root_above_range": int(below.sum()), "n_root_below_range": int(signal.sum()),
               "n_root_interior": int(idx.size),
               "max_abs_root_residual_std": float(np.max(np.abs(resid))) if n else 0.0}


def root_clamp_fraction(z: np.ndarray, ctx: FitContext) -> dict[str, Any]:
    return {"n": int(z.size),
            "frac_at_or_above_u": float(np.mean(z >= ctx.u - 1e-12)),
            "frac_at_or_below_l": float(np.mean(z <= ctx.l + 1e-12))}


# ---------------------------------------------------------------------------
# M: direct MLP (torch, CPU)
# ---------------------------------------------------------------------------


def mlp_module(n_in: int, seed: int = C.SEED):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(n_in, 128), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1),
        nn.Linear(128, 1),
    )


def train_mlp(X: np.ndarray, z: np.ndarray, epochs: int, seed: int = C.SEED,
              batch: int = 128, lr: float = 1e-3, wd: float = 1e-4,
              grad_clip: float = 5.0, eval_sets: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
              record_every: int = 0) -> dict[str, Any]:
    """Trained MLP + (optionally) per-epoch evaluation on external row sets."""
    import torch
    from torch import nn

    torch.set_num_threads(C.MAX_THREADS)
    torch.manual_seed(seed)
    net = mlp_module(X.shape[1], seed)
    opt_ = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    zt = torch.from_numpy(np.ascontiguousarray(z.reshape(-1, 1), dtype=np.float32))
    n = Xt.shape[0]
    eval_t = {k: (torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)),
                  torch.from_numpy(np.ascontiguousarray(b.reshape(-1, 1), dtype=np.float32)))
              for k, (a, b) in (eval_sets or {}).items()}
    g = torch.Generator().manual_seed(seed)
    curve: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    step = 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n - batch + 1, batch):
            idx = perm[i: i + batch]
            opt_.zero_grad(set_to_none=True)
            out = net(Xt[idx])
            loss = nn.functional.mse_loss(out, zt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt_.step()
            tot += float(loss.item()) * idx.numel()
            step += 1
        if record_every and (ep % record_every == 0 or ep == epochs):
            rec = {"epoch": ep, "train_mse": tot / (n - n % batch)}
            for k, (xa, za) in eval_t.items():
                net.eval()
                with torch.no_grad():
                    pred = net(xa)
                rec[f"{k}_mse"] = float(nn.functional.mse_loss(pred, za).item())
            curve.append(rec)
    net.eval()
    seconds = time.perf_counter() - t0
    preds = {}
    for k, (xa, za) in eval_t.items():
        with torch.no_grad():
            preds[k] = net(xa).numpy().reshape(-1).astype(np.float64)
    return {"net": net, "curve": curve, "seconds": seconds, "updates": step,
            "preds": preds, "batches_per_epoch": int(n // batch), "n": int(n)}


def mlp_predict(net, X: np.ndarray) -> np.ndarray:
    import torch

    net.eval()
    with torch.no_grad():
        out = net(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)))
    return out.numpy().reshape(-1).astype(np.float64)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------


def finite_difference_check(model: DecisionModel, ctx: FitContext, rows: np.ndarray,
                            n_probe: int = 12, eps: float = 1e-6,
                            seed: int = C.SEED) -> dict[str, Any]:
    """Central finite differences of the analytic gradient on random coordinates."""
    rows = np.asarray(rows, dtype=np.int64)
    X, B, Cmat = ctx.X[rows], ctx.b(rows), ctx.Cmat
    theta = np.zeros(model.n_params, dtype=np.float64)
    rng = np.random.default_rng(seed)
    theta += rng.normal(scale=0.01, size=theta.size)
    theta = np.maximum(theta, [b[0] if np.isfinite(b[0]) else -np.inf for b in model.bounds()])
    f0, g = model.loss_grad(theta, X, Cmat, B)
    # probe both the free structure directions and the constant coordinate
    idx = list(rng.choice(model.D, size=n_probe // 2, replace=False))
    if model.n_free_d > 1:
        idx += [int(model.D + k) for k in rng.choice((C.N_KNOTS - 1) * model.n_free_d,
                                                     size=n_probe // 2, replace=False)]
    else:
        idx += [int(model.D + k) for k in range(min(n_probe // 2, C.N_KNOTS - 1))]
    rows_out = []
    for i in idx:
        e = np.zeros_like(theta)
        step = eps * max(1.0, abs(theta[i]))
        e[i] = step
        fp, _ = model.loss_grad(theta + e, X, Cmat, B)
        fm, _ = model.loss_grad(theta - e, X, Cmat, B)
        fd = (fp - fm) / (2 * step)
        rows_out.append({"index": int(i), "analytic": float(g[i]), "finite_difference": float(fd),
                         "abs_error": float(abs(fd - g[i])),
                         "rel_error": float(abs(fd - g[i]) / max(1e-12, abs(fd)))})
    max_abs = max(r["abs_error"] for r in rows_out)
    return {"n_probe": len(rows_out), "eps": eps, "f0": float(f0),
            "max_abs_error": float(max_abs),
            "max_rel_error": float(max(r["rel_error"] for r in rows_out)),
            "pass": bool(max_abs < 1e-5), "probes": rows_out}


def monotonicity_violations(Hk: np.ndarray) -> dict[str, Any]:
    """H must be non-increasing along the knot grid (raw, un-repaired)."""
    d = np.diff(np.asarray(Hk, dtype=np.float64), axis=1)
    viol = d > 1e-12
    return {"n_rows": int(Hk.shape[0]), "n_edges": int(d.size),
            "n_violations": int(viol.sum()),
            "max_positive_increment": float(d.max()) if d.size else 0.0,
            "violation_rate": float(viol.mean()) if d.size else 0.0,
            "min_decrease_per_step": float((-d).min()) if d.size else 0.0}


def bce_logits(H: np.ndarray, B: np.ndarray) -> float:
    """Mean BCEWithLogits with the log-sum-exp form (float64)."""
    H = np.asarray(H, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, H) - B * H))
