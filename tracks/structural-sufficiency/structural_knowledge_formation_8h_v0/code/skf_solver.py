"""Four-step regularised nonlinear function-state inference and deployment.

Inner problem (fixed definition, no adaptation):

    e_i(u) = (F_theta(G_i, w(u)) - y_i) / s_y
    rho(e) = sqrt(e^2 + 0.05^2) - 0.05
    J_A(u) = mean_i rho(e_i(u)) + lambda_A * mean(u^2)
    lambda_A = 0.01 * 256 / |A|

Four steps, ``alpha = [0.25, 0.20, 0.15, 0.10]``, normalised steepest descent
with backtracking over ``beta in [1.0, 0.5, 0.25, 0.0]``.  The first ``beta``
that does not increase the support objective (within
``1e-7 * max(1, |J_A(u_t)|)``) is kept, with its full computation graph.

Deployment (``solve_full_train``) runs the *same* four steps from ``u = 0`` with
the whole Train split as support, accumulating the objective and gradient in
chunks so that the result equals the single-batch mathematical objective.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

import skf_common as S


# ---------------------------------------------------------------------------
# smooth L1 surrogate
# ---------------------------------------------------------------------------

def smooth_rho(e: torch.Tensor, eps: float = S.SMOOTH_RHO) -> torch.Tensor:
    return torch.sqrt(e * e + eps * eps) - eps


def standardised_error(pred: torch.Tensor, y: torch.Tensor, s_y: float) -> torch.Tensor:
    return (pred - y) / float(s_y)


# ---------------------------------------------------------------------------
# one-dimensional backtracking line search (control flow is not differentiated)
# ---------------------------------------------------------------------------

def inner_solve(objective: Callable[[torch.Tensor], torch.Tensor],
                u0: torch.Tensor,
                alphas: Sequence[float] = S.INNER_ALPHAS,
                betas: Sequence[float] = S.INNER_BETAS,
                grad_floor: float = S.INNER_GRAD_FLOOR) -> tuple[torch.Tensor, dict]:
    """Fixed-step normalised descent with backtracking on the support objective.

    ``objective`` must return a scalar tensor that depends on ``u`` and must be
    differentiable (used with ``create_graph=True`` so the outer loss sees the
    full unrolled solve).
    """
    u = u0
    info = {
        "betas": [],
        "inner_grad_norm": [],
        "objective": [],
        "steps": 0,
        "accepted": 0,
        "finite": True,
    }
    for t, alpha in enumerate(alphas):
        j_cur = objective(u)
        j_val = float(j_cur.detach())
        info["objective"].append(j_val)
        grad = torch.autograd.grad(j_cur, u, create_graph=True, retain_graph=False)[0]
        if not bool(torch.isfinite(grad).all()) or not np.isfinite(j_val):
            info["finite"] = False
            break
        gnorm = torch.sqrt((grad * grad).mean())
        info["inner_grad_norm"].append(float(gnorm.detach()))
        direction = grad / torch.clamp(gnorm, min=grad_floor)
        tolerance = 1e-7 * max(1.0, abs(j_val))
        chosen = None
        for beta in betas:
            if beta == 0.0:
                chosen = (0.0, None)
                break
            candidate = u - beta * alpha * direction
            with torch.no_grad():
                j_cand = float(objective(candidate).detach())
            if np.isfinite(j_cand) and j_cand <= j_val + tolerance:
                chosen = (float(beta), candidate)
                break
        if chosen is None:  # pragma: no cover - 0.0 is always tried
            chosen = (0.0, None)
        info["betas"].append(chosen[0])
        if chosen[1] is None:
            continue
        u = chosen[1]
        info["accepted"] += 1
        info["steps"] += 1
    return u, info


# ---------------------------------------------------------------------------
# support-set objective for one episode
# ---------------------------------------------------------------------------

class EpisodeObjective:
    """``J_A(u)`` over a cached support encoding."""

    def __init__(self, model, x_sup, batch_sup, y_sup, s_y: float, lam: float):
        self.model = model
        self.x_sup = x_sup
        self.batch_sup = batch_sup
        self.y_sup = y_sup
        self.s_y = float(s_y)
        self.lam = float(lam)

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        w = self.model.effective_w(u)
        pred, _aux = self.model.forward_cached(self.x_sup, self.batch_sup, w)
        e = standardised_error(pred, self.y_sup, self.s_y)
        return smooth_rho(e).mean() + self.lam * (u * u).mean()


def episode_solve(model, x_sup, batch_sup, y_sup, s_y: float, *,
                  alphas: Sequence[float] = S.INNER_ALPHAS,
                  support_size: int = S.SUPPORT_SIZE):
    """One episode: ``u0 = 0`` (never reused across episodes)."""
    lam = S.INNER_LAMBDA_SCALE / float(support_size)
    u0 = torch.zeros(model.n_groups, S.N_FUNCTION_BLOCKS,
                     dtype=torch.float32, device=x_sup.device)
    u0.requires_grad_(True)
    objective = EpisodeObjective(model, x_sup, batch_sup, y_sup, s_y, lam)
    u = u0
    info = {"betas": [], "inner_grad_norm": [], "objective": [], "accepted": 0}
    for t, alpha in enumerate(alphas):
        j_cur = objective(u)
        j_val = float(j_cur.detach())
        info["objective"].append(j_val)
        grad = torch.autograd.grad(j_cur, u, create_graph=True)[0]
        if not bool(torch.isfinite(grad).all()):
            info["finite"] = False
            break
        gnorm = torch.sqrt((grad * grad).mean())
        info["inner_grad_norm"].append(float(gnorm.detach()))
        direction = grad / torch.clamp(gnorm, min=S.INNER_GRAD_FLOOR)
        tolerance = 1e-7 * max(1.0, abs(j_val))
        accepted = None
        for beta in S.INNER_BETAS:
            if beta == 0.0:
                accepted = (0.0, None)
                break
            candidate = u - beta * alpha * direction
            with torch.no_grad():
                j_cand = float(objective(candidate).detach())
            if np.isfinite(j_cand) and j_cand <= j_val + tolerance:
                accepted = (float(beta), candidate)
                break
        if accepted is None:
            accepted = (0.0, None)
        info["betas"].append(accepted[0])
        if accepted[1] is None:
            continue
        u = accepted[1]
        info["accepted"] += 1
    info["u0_objective"] = info["objective"][0] if info["objective"] else None
    if info["objective"]:
        with torch.no_grad():
            info["final_objective"] = float(objective(u).detach())
    else:
        info["final_objective"] = None
    return u, info


# ---------------------------------------------------------------------------
# full-Train deployment solve (chunk-accumulated, no theta gradients)
# ---------------------------------------------------------------------------

class _NoParamGrad:
    def __init__(self, model):
        self.model = model
        self.saved: list[tuple[torch.nn.Parameter, bool]] = []

    def __enter__(self):
        for p in self.model.parameters():
            self.saved.append((p, p.requires_grad))
            p.requires_grad_(False)
        return self

    def __exit__(self, *exc):
        for p, flag in self.saved:
            p.requires_grad_(flag)
        return False


def cache_encoding(model, batch_iter) -> list[tuple[torch.Tensor, dict, torch.Tensor]]:
    out: list[tuple[torch.Tensor, dict, torch.Tensor]] = []
    with torch.no_grad():
        for batch, y in batch_iter:
            out.append((model.encode_x(batch), batch, y))
    return out


def full_train_objective(model, chunks, u: torch.Tensor, s_y: float,
                         lam: float, n_total: int, need_grad: bool):
    """Chunk-accumulated ``J_A(u)`` and (optionally) ``dJ_A/du``."""
    total = 0.0
    gacc = torch.zeros_like(u) if need_grad else None
    for x, batch, y in chunks:
        w = model.effective_w(u)
        pred, _aux = model.forward_cached(x, batch, w)
        e = standardised_error(pred, y, s_y)
        rho_sum = smooth_rho(e).sum()
        total += float(rho_sum.detach())
        if need_grad:
            gacc = gacc + torch.autograd.grad(rho_sum, u, retain_graph=False)[0]
    value = total / float(n_total) + lam * float((u * u).mean().detach())
    if not need_grad:
        return value, None
    grad = gacc / float(n_total) + lam * 2.0 * u / float(u.numel())
    return value, grad


def solve_full_train(model, cache_batches, s_y: float, *,
                     alphas: Sequence[float] = S.INNER_ALPHAS,
                     n_total: int | None = None,
                     group_per_atom=None, device="cpu",
                     collect: bool = False) -> tuple[torch.Tensor, dict]:
    """Four-step state inference with the whole Train split as support."""
    chunks = cache_batches
    if n_total is None:
        n_total = int(sum(int(b["n_graphs"]) for _x, b, _y in chunks))
    lam = S.INNER_LAMBDA_SCALE / float(n_total)
    u = torch.zeros(model.n_groups, S.N_FUNCTION_BLOCKS, dtype=torch.float32, device=device)
    info: dict[str, Any] = {"betas": [], "objective": [], "grad_norm": [], "n_total": n_total}
    with _NoParamGrad(model):
        for alpha in alphas:
            u = u.detach().requires_grad_(True)
            value, grad = full_train_objective(model, chunks, u, s_y, lam, n_total, True)
            info["objective"].append(float(value))
            gnorm = torch.sqrt((grad * grad).mean())
            info["grad_norm"].append(float(gnorm.detach()))
            direction = grad / torch.clamp(gnorm, min=S.INNER_GRAD_FLOOR)
            tolerance = 1e-7 * max(1.0, abs(value))
            chosen = 0.0
            best = None
            for beta in S.INNER_BETAS:
                if beta == 0.0:
                    break
                candidate = (u - beta * alpha * direction).detach()
                cand_value, _ = full_train_objective(
                    model, chunks, candidate, s_y, lam, n_total, False)
                if np.isfinite(cand_value) and cand_value <= value + tolerance:
                    chosen = float(beta)
                    best = candidate
                    break
            info["betas"].append(chosen)
            if best is not None:
                u = best
        u = u.detach()
        if collect:
            info["final_objective"] = float(full_train_objective(
                model, chunks, u, s_y, lam, n_total, False)[0])
    return u, info


def deploy_w(model, u: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model.effective_w(u).detach().clone()


__all__ = ["smooth_rho", "standardised_error", "inner_solve", "EpisodeObjective",
           "episode_solve", "cache_encoding", "full_train_objective",
           "solve_full_train", "deploy_w", "_NoParamGrad"]
