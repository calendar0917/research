"""SCS v0 learning rule: structural-contrast pre-conditioned L1 direction.

The rule replaces the *gradient direction* of the ordinary L1 objective.  It is
a custom pre-conditioned gradient learning rule, **not** the gradient of some
scalar loss; no scalar objective is claimed to be equivalent, and no local
pseudo-label is created.

Given a batch of ``b`` real Train molecules with predictions ``pred`` and real
labels ``y``:

    r      = pred - y                       (detached; the L1 subgradient direction)
    u      = sign(r)                        (raw L1 gradient before the 1/b factor)
    K      = K_full[batch_rows, batch_rows] (real structural Gram of those rows)
    H      = I - ones(b,b)/b
    Kc     = H K H
    scale  = trace(Kc)/b
    T      = I + Kc/scale                   (SPD)
    u_mean = mean(u);  uc = u - u_mean
    p      = solve(T, uc)                   (never an explicit inverse)
    w      = 0.5 uc + 0.5 p
    v      = u_mean + w * ||uc|| / ||w||    (same mean, same centred L2 norm)

then ``torch.autograd.backward(pred, v / b)``, followed by *the frozen*
gradient clipping and AdamW step.

Degenerate cases (frozen, no tuning):

* ``scale <= 1e-8``  -> ``v = u`` (plain L1 direction);
* ``||uc|| <= 1e-8`` or ``||w|| <= 1e-8`` -> ``v = u``;
* batches with ``b < 2`` -> ``v = u``.

Everything except the final cast back to the prediction dtype is done in FP64:
``K`` is the FP32 Gram from :mod:`sc_gram`, the linear algebra on a 128x128 SPD
system is cheap in FP64 and makes the solve match an independent FP64 reference.
The mean of ``p``/``w`` is mathematically zero (``1`` is an eigenvector of ``T``
with eigenvalue 1 and ``uc`` is orthogonal to it), so the explicitly removed
mean is pure floating-point residue.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class SCSConfig:
    mix: float = 0.5
    scale_floor: float = 1.0e-8
    norm_floor: float = 1.0e-8
    dtype: str = "float64"

    def as_dict(self) -> dict:
        return asdict(self)


def _dt(name: str) -> torch.dtype:
    return {"float64": torch.float64, "float32": torch.float32}[name]


def scs_direction(
    pred: torch.Tensor,
    target: torch.Tensor,
    k_sub: torch.Tensor,
    cfg: SCSConfig | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return the SCS direction ``v`` (same shape/dtype as ``pred``) and stats.

    ``pred`` is used *detached*: no gradient flows into ``K``, ``u`` or ``v``.
    """
    cfg = SCSConfig() if cfg is None else cfg
    pred_f = pred.detach().reshape(-1)
    target_f = target.detach().reshape(-1)
    if pred_f.numel() != target_f.numel():
        raise ValueError("prediction/target size mismatch")
    b = int(pred_f.numel())
    out_dtype = pred_f.dtype
    work = _dt(cfg.dtype)

    u = torch.sign(pred_f.to(work) - target_f.to(work))
    info: dict[str, Any] = {
        "batch": b,
        "fallback": False,
        "fallback_reason": None,
        "scale": float("nan"),
        "removed_mean_residual": 0.0,
        "u_norm": float(torch.linalg.vector_norm(u).item()),
        "uc_norm": float("nan"),
        "w_norm": float("nan"),
        "v_norm": float("nan"),
        "cos_uv": float("nan"),
        "sign_change_frac": float("nan"),
        "ratio_norm_v_over_u": float("nan"),
    }
    v = u
    if b < 2:
        info["fallback"] = True
        info["fallback_reason"] = "batch_too_small"
        return v.to(out_dtype).reshape(pred.shape), info

    K = k_sub.to(work)
    ones = torch.ones((b, b), dtype=work, device=K.device)
    H = torch.eye(b, dtype=work, device=K.device) - ones / b
    Kc = H @ K @ H
    Kc = 0.5 * (Kc + Kc.transpose(0, 1))
    scale = torch.trace(Kc) / b
    info["scale"] = float(scale.item())
    if not torch.isfinite(scale) or float(scale.item()) <= cfg.scale_floor:
        info["fallback"] = True
        info["fallback_reason"] = "scale_floor"
        return v.to(out_dtype).reshape(pred.shape), info

    T = torch.eye(b, dtype=work, device=K.device) + Kc / scale
    u_mean = u.mean()
    uc = u - u_mean
    p = torch.linalg.solve(T, uc.unsqueeze(1)).squeeze(1)
    resid = float(p.mean().abs().item())
    p = p - p.mean()
    w = cfg.mix * uc + (1.0 - cfg.mix) * p
    resid = max(resid, float(w.mean().abs().item()))
    w = w - w.mean()
    info["removed_mean_residual"] = resid

    nuc = torch.linalg.vector_norm(uc)
    nw = torch.linalg.vector_norm(w)
    info["uc_norm"] = float(nuc.item())
    info["w_norm"] = float(nw.item())
    if float(nuc.item()) <= cfg.norm_floor or float(nw.item()) <= cfg.norm_floor:
        info["fallback"] = True
        info["fallback_reason"] = "norm_floor"
        return v.to(out_dtype).reshape(pred.shape), info

    v = u_mean + w * (nuc / nw)
    info["v_norm"] = float(torch.linalg.vector_norm(v).item())
    info["ratio_norm_v_over_u"] = info["v_norm"] / max(info["u_norm"], 1e-300)
    info["cos_uv"] = float(torch.dot(u, v).item() / max(info["u_norm"] * info["v_norm"], 1e-300))
    info["sign_change_frac"] = float((torch.sign(v) != torch.sign(u)).to(work).mean().item())
    info["v_mean"] = float(v.mean().item())
    info["u_mean"] = float(u_mean.item())
    return v.to(out_dtype).reshape(pred.shape), info


def gather_submatrix(K_full: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``K_full[rows][:, rows]`` with the real Train row ids."""
    return K_full.index_select(0, rows).index_select(1, rows)


__all__ = ["SCSConfig", "scs_direction", "gather_submatrix"]
