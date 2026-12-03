"""SPDL-v0 engineering controls S1-S5 (run before the formal fit).

S1 fixed-direction positive control
S2 non-additive decision positive control (synthetic only -- never used for MolLipo)
S3 direct-interaction negative control (XOR)
S4 joint-evidence LP verification (target = 2*A - B, plus an undetermined target)
S5 generic checks: relabelling, independent enumeration, F/V subspace identity,
    analytic gradient, monotonicity, root residual, survival integral, row order
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

import spdl_common as C
import spdl_models as M


def _ctx(X: np.ndarray, y: np.ndarray) -> M.FitContext:
    return M.FitContext(sp.csr_matrix(np.asarray(X, dtype=np.float64)), np.asarray(y, np.float64),
                        np.arange(len(y)), "synthetic")


def _raw(ctx: M.FitContext, pred_std: np.ndarray) -> np.ndarray:
    return ctx.mu + ctx.sigma * pred_std


def analytic_weights(u: np.ndarray, v: np.ndarray, ctx: M.FitContext) -> tuple[np.ndarray, np.ndarray]:
    """Model-space weights for a raw-unit decision function H_raw = x.(u + v*t_raw).

    With t_raw = mu + sigma*t_std and t_std = kappa_0 + sum_j dk*r_j(t_std) on the knot
    range, H_raw/sigma = x.A - sum_j r_j (x.D_j) with A = u/sigma + v*(mu/sigma+kappa_0)
    and D_j = -dk*v.  Requiring D_j >= 0 is exactly the frozen monotonicity constraint.
    """
    mu, sd = ctx.mu, ctx.sigma
    k0 = float(ctx.kappa[0])
    dk = float(ctx.kappa[1] - ctx.kappa[0])
    A = u / sd + v * (mu / sd + k0)
    D = np.tile(-dk * v, (C.N_KNOTS - 1, 1))
    return A, D


def s1_fixed_direction(rng: np.random.Generator) -> dict[str, Any]:
    """Integer counts + directly linear label: F recovers the shared direction; V contains F."""
    n = 300
    counts = rng.poisson(2.0, size=(n, 6)).astype(np.float64)
    c = np.array([0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    y = counts @ c                     # exactly linear in the counts (no noise)
    X = np.concatenate([np.ones((n, 1)), counts], axis=1)
    ctx = _ctx(X, y)
    rows = np.arange(n)
    scale = ctx.scaler["scale"]
    u = np.concatenate([[0.0], c * scale[1:]])
    v = np.concatenate([[-1.0], np.zeros_like(c)])
    A, D = analytic_weights(u, v, ctx)
    D[:, 1:] = 0.0                      # F-compatible: only the constant coordinate moves
    W = np.vstack([A[None, :], D])
    vv = M.DecisionModel("V", X.shape[1], 0.0)
    vv.W = W
    vv.set_kappa(ctx.kappa)
    H = vv.H(ctx.X, ctx.Cmat)
    closed = ((counts @ c[:, None] - (ctx.mu + ctx.sigma * ctx.t)[None, :])
              / ctx.sigma)
    exact_err = float(np.max(np.abs(H - closed)))
    truth = (ctx.z[:, None] > ctx.t[None, :])
    sign_acc = float(np.mean((H > 0) == truth))
    mism = (H > 0) != truth
    max_abs_H_at_mismatch = float(np.max(np.abs(H[mism]))) if mism.any() else 0.0
    lam = 1e-3
    f = M.DecisionModel("F", X.shape[1], lam).fit(ctx, rows, gtol=1e-7)
    vfit = M.DecisionModel("V", X.shape[1], lam)
    vfit.fit(ctx, rows, theta0=vfit.pack(f.Wmat()), maxiter=1500, gtol=1e-7)
    Hf = f.H(ctx.X, ctx.Cmat)
    Hv = vfit.H(ctx.X, ctx.Cmat)
    truth = (ctx.z[:, None] > ctx.t[None, :])
    f_sign = float(np.mean((Hf > 0) == truth))
    v_sign = float(np.mean((Hv > 0) == truth))
    a_f = f.Wmat()[0, 1:]
    cos = float(a_f @ c / (np.linalg.norm(a_f) * np.linalg.norm(c) + 1e-30))
    Wf = f.Wmat()
    dV = np.zeros((C.N_KNOTS - 1, X.shape[1]))
    dV[:, 0] = Wf[1:, 0]
    WV = np.vstack([Wf[0][None, :], dV])
    H_sub = (ctx.X @ WV.T) @ ctx.Cmat.T
    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
    pf = M.survival_integral(Hf, ctx)
    pv = M.survival_integral(Hv, ctx)
    return {
        "n": n, "rmse_F": rmse(pf), "rmse_V": rmse(pv),
        "analytic_H_max_abs_error_vs_closed_form": exact_err,
        "analytic_sign_accuracy": sign_acc,
        "n_sign_mismatches": int(mism.sum()),
        "max_abs_H_at_sign_mismatch": max_abs_H_at_mismatch,
        "cosine_aF_vs_truth": cos,
        "F_sign_accuracy": f_sign, "V_sign_accuracy": v_sign,
        "V_contains_F_max_abs_H_diff": float(np.max(np.abs(Hf - H_sub))),
        "F_objective": f.info["objective"], "V_objective": vfit.info["objective"],
        "pass": bool(exact_err < 1e-10 and max_abs_H_at_mismatch < 1e-12 and cos > 0.9
                     and f_sign > 0.95
                     and np.max(np.abs(Hf - H_sub)) < 1e-12
                     and vfit.info["objective"] <= f.info["objective"] + 1e-9),
    }


def s2_nonadditive(rng: np.random.Generator) -> dict[str, Any]:
    """y=(a+2b)/(1+b): non-additive label, independently computable decision function.

    In raw units the decision function is H = a + (2-t)b - t = x.[0,1,2] - t(1+b), so the
    b-direction weight (2-t) *changes sign inside the label range* while the a-direction
    weight is fixed: F (one shared direction for every threshold) cannot reproduce every
    ordering, V can.  Expressed on the standardised threshold axis with the frozen ramp
    basis the same function is

        H_std = x.A - sum_j r_j(t) (x.D_j),
        A = [k0 - mu/sigma, 1/sigma, (2-mu)/sigma + k0],  D_j = dsigma * [1, 0, 1] >= 0,

    so the analytic coefficients are directly checkable against the model's own
    parameterisation.  This formula is synthetic only and never touches MolLipo.
    """
    a = rng.integers(0, 6, size=1500).astype(np.float64)
    b = rng.integers(0, 6, size=1500).astype(np.float64)
    y = (a + 2.0 * b) / (1.0 + b)
    X = np.stack([np.ones_like(a), a, b], axis=1)
    ctx = _ctx(X, y)
    K = C.N_THRESHOLDS
    t = ctx.t
    mu, sd = ctx.mu, ctx.sigma
    scale = ctx.scaler["scale"]
    sa, sb = float(scale[1]), float(scale[2])
    u = np.array([0.0, sa, 2.0 * sb])
    v = np.array([-1.0, 0.0, -sb])
    A, D = analytic_weights(u, v, ctx)
    W = np.vstack([A[None, :], D])
    v = M.DecisionModel("V", 3, 0.0)
    v.W = W
    v.set_kappa(ctx.kappa)
    H = v.H(ctx.X, ctx.Cmat)
    closed = ((a + 2.0 * b)[:, None] - (mu + sd * t[None, :]) * (1.0 + b)[:, None]) / sd
    exact_err = float(np.max(np.abs(H - closed)))
    b_true = (ctx.z[:, None] > t[None, :]).astype(np.float64)
    sign_acc = float(np.mean((H > 0) == (b_true > 0.5)))
    Hk = v.H(ctx.X, ctx.Ck)
    z_root, rinfo = M.root_piecewise_linear(Hk, ctx.kappa)
    y_root = _raw(ctx, z_root)
    root_err = float(np.max(np.abs(y_root - y)))
    root_mae = float(np.mean(np.abs(y_root - y)))
    d_nonneg = bool(np.all(D >= -1e-12) and np.all(D[:, 0] >= C.CONST_DESCENT_MIN))
    # F on the same structure set
    f = M.DecisionModel("F", 3, 1e-6).fit(ctx, np.arange(a.size), maxiter=800, gtol=1e-8)
    Hf = f.H(ctx.X, ctx.Cmat)
    f_sign_acc = float(np.mean((Hf > 0) == (b_true > 0.5)))
    sp_low_v = C.spearman(H[:, 0], y)
    sp_high_v = C.spearman(H[:, -1], y)
    sp_low_f = C.spearman(Hf[:, 0], y)
    sp_high_f = C.spearman(Hf[:, -1], y)

    def common_shift_dev(Hm: np.ndarray) -> float:
        """max_k max_i |(H_ik - H_i0) - mean_i(H_ik - H_i0)|: 0 iff the ordering is
        threshold-invariant (F), > 0 iff the implied molecule ordering changes with t."""
        d = Hm - Hm[:, [0]]
        return float(np.max(np.abs(d - d.mean(axis=0, keepdims=True))))

    dev_f = common_shift_dev(Hf)
    dev_v = common_shift_dev(H)
    combos = a.astype(int) * 6 + b.astype(int)
    uniq = np.unique(combos)
    hold = set(rng.choice(uniq, size=max(1, uniq.size // 5), replace=False).tolist())
    is_hold = np.array([c in hold for c in combos])
    return {
        "n": int(a.size), "n_structure_combinations": int(uniq.size),
        "n_held_out_combinations": len(hold),
        "n_held_out_rows": int(is_hold.sum()),
        "true_formula": "y=(a+2b)/(1+b)",
        "analytic_max_abs_error_vs_closed_form": exact_err,
        "analytic_weights_non_negative": d_nonneg,
        "b_direction_weight_first_threshold": float(2.0 - (mu + sd * t[0])),
        "b_direction_weight_last_threshold": float(2.0 - (mu + sd * t[-1])),
        "b_direction_changes_sign_in_range": bool((2.0 - (mu + sd * t[0])) *
                                                  (2.0 - (mu + sd * t[-1])) < 0),
        "V_analytic_sign_accuracy": sign_acc,
        "V_analytic_root_max_abs_error_raw": root_err,
        "V_analytic_root_mae_raw": root_mae,
        "V_analytic_root_info": rinfo,
        "F_sign_accuracy": f_sign_acc,
        "F_ordering_threshold_dependence": float(abs(sp_low_f - sp_high_f)),
        "V_ordering_threshold_dependence": float(abs(sp_low_v - sp_high_v)),
        "F_common_shift_max_abs_dev": dev_f,
        "V_common_shift_max_abs_dev": dev_v,
        "label_additivity_residual_vs_best_linear": float(np.sqrt(np.mean(
            (y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2))),
        "pass": bool(exact_err < 1e-10 and root_mae < 1e-6 and sign_acc > 0.999
                     and d_nonneg and f_sign_acc < sign_acc - 1e-3
                     and dev_f < 1e-10 and dev_v > 1e-3),
    }


def s3_xor(rng: np.random.Generator) -> dict[str, Any]:
    """XOR label: a single threshold's linear decision space is infeasible."""
    n = 400
    x1 = rng.integers(0, 2, size=n).astype(np.float64)
    x2 = rng.integers(0, 2, size=n).astype(np.float64)
    y = (x1 + x2 == 1).astype(np.float64) * 4.0
    X = np.stack([np.ones_like(x1), x1, x2], axis=1)
    t = 2.0                                   # strictly between the two label values
    keep = np.abs(y - t) > 1e-9
    B = np.sign(y[keep] - t)[:, None] * X[keep]
    res = opt.linprog(c=np.ones(6), A_ub=-np.hstack([B, -B]),
                      b_ub=-np.ones(B.shape[0]), bounds=[(0, None)] * 6, method="highs")
    return {"threshold": t, "n_constraints": int(B.shape[0]),
            "n_positive": int((y[keep] > t).sum()), "n_negative": int((y[keep] < t).sum()),
            "linprog_status": int(res.status),
            "solver_message": str(res.message),
            "feasible": bool(res.status == 0),
            "pass": bool(res.status == 2)}


def lp_feasibility(B: np.ndarray, method: str = "highs") -> dict[str, Any]:
    """m = min ||w||_1 s.t. B w >= 1 (w = w+ - w-)."""
    n, D = B.shape
    A = np.hstack([-B, B])          # -B(w+ - w-) <= -1
    res = opt.linprog(c=np.ones(2 * D), A_ub=A, b_ub=-np.ones(n),
                      bounds=[(0, None)] * (2 * D), method=method)
    if res.status != 0:
        return {"status": int(res.status), "feasible": False,
                "message": str(res.message)}
    w = res.x[:D] - res.x[D:]
    margin = float(np.min(B @ w))
    return {"status": 0, "feasible": True, "m": float(res.fun), "R": float(2 * res.fun),
            "min_margin": margin, "l1": float(np.abs(w).sum()), "w": w,
            "message": str(res.message)}


def lp_joint(B: np.ndarray, q: np.ndarray, R: float) -> dict[str, Any]:
    """max sum(lambda) - R r s.t. -r <= q - B^T lambda <= r, lambda >= 0."""
    n, D = B.shape
    # variables: lambda_0..lambda_{n-1}, r
    c = np.concatenate([-np.ones(n), [R]])          # minimise -sum lambda + R r
    A1 = np.hstack([B.T, -np.ones((D, 1))])         # q - B^T lam - r <= 0
    b1 = q.copy()
    A2 = np.hstack([-B.T, -np.ones((D, 1))])        # -q + B^T lam - r <= 0
    b2 = -q.copy()
    A = np.vstack([A1, A2])
    b = np.concatenate([b1, b2])
    bounds = [(0, None)] * n + [(0, None)]
    res = opt.linprog(c=c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        return {"status": "UNSOLVED", "solver_status": int(res.status),
                "message": str(res.message)}
    lam = res.x[:n]
    r = float(res.x[n])
    residual = q - B.T @ lam
    bound = float(lam.sum() - R * np.max(np.abs(residual)))
    return {"status": "SOLVED", "solver_status": 0, "objective": float(-res.fun),
            "lambda_sum": float(lam.sum()), "r": r,
            "residual_inf": float(np.max(np.abs(residual))),
            "recomputed_lower_bound": bound,
            "certified": bool(bound > 1e-6),
            "lambda": lam}


def s4_joint_evidence(rng: np.random.Generator) -> dict[str, Any]:
    """x_Q = 2 x_A - x_B with A on the positive and B on the negative side; plus UNDETERMINED."""
    D = 5
    n_side = 60
    w_true = np.ones(D) / np.sqrt(D)
    def side(sign: int, k: int) -> np.ndarray:
        base = sign * w_true
        out = np.empty((k, D))
        for i in range(k):
            v = rng.normal(size=D)
            v = v - (v @ w_true) * w_true              # orthogonal part
            v = 0.25 * v / (np.linalg.norm(v) + 1e-12)
            out[i] = base * (1.0 + 0.5 * abs(rng.normal())) + v
        return out
    X_pos, X_neg = side(+1, n_side), side(-1, n_side)
    Bm = np.vstack([X_pos, X_neg])
    s = np.concatenate([np.ones(n_side), -np.ones(n_side)])
    rows = s[:, None] * Bm
    feas = lp_feasibility(rows)
    if not feas["feasible"]:
        return {"pass": False, "feasibility": feas, "note": "synthetic constraint set infeasible"}
    R = feas["R"]
    w_star = feas["w"]
    A_vec, B_vec = X_pos[0], X_neg[0]
    targets = {
        "positive_2A_minus_B": 2 * A_vec - B_vec,
        "negative_minus_A": -A_vec,
        "zero": np.zeros(D),
        "opposite_side_of_minus_A": A_vec,
    }
    out = {"D": D, "n": int(rows.shape[0]),
           "feasibility": {k: v for k, v in feas.items() if k != "w"},
           "true_direction_positive_side_margin": float(A_vec @ w_true),
           "true_direction_negative_side_margin": float(B_vec @ w_true),
           "min_margin_witness": feas["min_margin"],
           "l1_witness": feas["l1"], "R": R}
    res = {}
    for name, q in targets.items():
        r = lp_joint(rows, q, R)
        r.pop("lambda", None)
        res[name] = r
        if r["status"] == "SOLVED":
            # independent re-check with a witness w* in W_t (constraints + ||w||_1 <= R)
            r["witness_q_dot_w"] = float(q @ w_star)
            r["certificate_holds_for_witness"] = bool(
                r["witness_q_dot_w"] >= r["recomputed_lower_bound"] - 1e-8)
            r["witness_l1_within_R"] = bool(np.abs(w_star).sum() <= R + 1e-8)
    out["targets"] = res
    out["pass"] = bool(res["positive_2A_minus_B"]["certified"]
                       and res["opposite_side_of_minus_A"]["certified"]
                       and not res["zero"]["certified"]
                       and all(res[k]["certificate_holds_for_witness"]
                               for k in res if res[k]["status"] == "SOLVED"))
    return out


def s5_generic(rng: np.random.Generator) -> dict[str, Any]:
    """Relabelling invariance, gradient, monotonicity, root residual, integral recomputation."""
    out: dict[str, Any] = {}
    # (a) relabelling invariance of the canonical keys is covered in prepare; here the
    # model-level invariance: permuting the design columns consistently leaves H unchanged
    n = 150
    X = rng.poisson(2.0, size=(n, 5)).astype(np.float64)
    X = np.concatenate([np.ones((n, 1)), X], axis=1)
    y = X[:, 1] * 0.5 - X[:, 2] * 0.3 + X[:, 3] * 0.2 + 0.05 * rng.normal(size=n)
    ctx = _ctx(X, y)
    rows = np.arange(n)
    m = M.DecisionModel("V", X.shape[1], 1e-3).fit(ctx, rows, maxiter=600, gtol=1e-7)
    H = m.H(ctx.X, ctx.Cmat)
    perm = rng.permutation(X.shape[1] - 1) + 1
    idx = np.concatenate([[0], perm])
    Wp = m.Wmat()[:, idx]
    Xp = ctx.X[:, idx]
    Hp = (Xp @ Wp.T) @ ctx.Cmat.T
    out["column_permutation_max_abs_H_diff"] = float(np.max(np.abs(H - Hp)))
    # (b) row order invariance
    order = rng.permutation(n)
    Ho = (ctx.X[order] @ m.Wmat().T) @ ctx.Cmat.T
    out["row_permutation_max_abs_H_diff"] = float(np.max(np.abs(H[order] - Ho)))
    # (c) analytic gradient
    gcheck = M.finite_difference_check(m, ctx, rows)
    out["gradient_check"] = {k: v for k, v in gcheck.items() if k != "probes"}
    # (d) monotonicity along thresholds and knots
    out["monotonicity_thresholds"] = M.monotonicity_violations(H)
    out["monotonicity_knots"] = M.monotonicity_violations(m.H(ctx.X, ctx.Ck))
    # (e) root residual
    Hk = m.H(ctx.X, ctx.Ck)
    z_root, rinfo = M.root_piecewise_linear(Hk, ctx.kappa)
    out["root"] = rinfo
    # (f) survival integral recomputed independently
    p = 1.0 / (1.0 + np.exp(-H))
    wide = (ctx.u - ctx.l) / C.N_THRESHOLDS
    y_int = ctx.mu + ctx.sigma * (ctx.l + wide * p.sum(axis=1))
    out["integral_recompute_max_abs_diff"] = float(np.max(np.abs(
        y_int - M.survival_integral(H, ctx))))
    # (g) float64 BCE against an independent stable implementation
    B = ctx.b(rows)
    Hc = H
    ref = float(np.mean(np.log1p(np.exp(-np.abs(Hc))) + np.maximum(Hc, 0.0) - B * Hc))
    out["bce_recompute_max_abs_diff"] = float(abs(ref - M.bce_logits(Hc, B)))
    out["bce_mean"] = ref
    out["pass"] = bool(out["column_permutation_max_abs_H_diff"] < 1e-10
                       and out["row_permutation_max_abs_H_diff"] < 1e-10
                       and gcheck["pass"]
                       and out["monotonicity_thresholds"]["n_violations"] == 0
                       and out["monotonicity_knots"]["n_violations"] == 0
                       and rinfo["max_abs_root_residual_std"] < 1e-9
                       and out["integral_recompute_max_abs_diff"] < 1e-10
                       and out["bce_recompute_max_abs_diff"] < 1e-10)
    return out


def run_all(seed: int = C.SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    res = {"S1": s1_fixed_direction(rng), "S2": s2_nonadditive(rng),
           "S3": s3_xor(rng), "S4": s4_joint_evidence(rng), "S5": s5_generic(rng),
           "seconds": round(time.perf_counter() - t0, 2), "seed": seed}
    res["all_pass"] = bool(all(res[k]["pass"] for k in ("S1", "S2", "S3", "S4", "S5")))
    return res
