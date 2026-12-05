"""Local structural response maps on the real ALL role space.

Every arm keeps the frozen compact SN-V reader ``[S, M, V, N, log1p N] -> 1``
(14 columns, 192 hidden, dropout 0.1) and changes only the per-atom response:

* ``SHARED-NL``      ``z_v = W2 Dropout(SiLU(LN(q_v B + b))) + b2``, ``q = U D``
* ``SHARED-LIN``     ``z_v = q_v M + c``                                  (128 x 4)
* ``DIRECT-LIN``     ``z_v = U_v A + c``                                  (P x 4)
* ``DIRECT-RIDGE``   same as DIRECT-LIN with ``0.01 ||A||_F^2 / 4``
* ``SHARED+DIRECT``  ``z_v = z_shared + U_v A_res``, ``A_res`` zero-init

``U`` is the per-atom ALL role count matrix (``log1p`` or raw), stored as a
fixed-width padded gather so the direct response is a deterministic reduction.
The local linear response is *not* a graph-linear model: SN-V and the reader
stay nonlinear.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sp_common as C


def _reader(seed: int) -> nn.Module:
    import srr_models as SM

    return SM.build_compact_predictor(int(seed))


class LocalMap(nn.Module):
    def __init__(self, arm: str, *, p_roles: int, dim: int, seed: int = C.SEED,
                 local_dropout: float = 0.0, ridge: float = 0.0,
                 use_v: bool = True) -> None:
        super().__init__()
        if arm not in C.ARMS:
            raise KeyError(arm)
        self.arm = arm
        self.p = int(p_roles)
        self.dim = int(dim)
        self.out = C.K_RESPONSE
        self.ridge = float(ridge)
        self.use_v = bool(use_v)
        self.local_dropout = float(local_dropout)
        torch.manual_seed(int(seed))
        draw = torch.randn(self.dim, C.HIDDEN) / np.sqrt(self.dim)   # one draw, all arms
        self.b = nn.Parameter(torch.zeros(C.HIDDEN))
        self.ln = nn.LayerNorm(C.HIDDEN)
        self.C = nn.Linear(C.HIDDEN, self.out)
        self.local_drop = nn.Dropout(self.local_dropout)
        self.reader = _reader(int(seed))
        self.has_shared = arm in ("SHARED-NL", "SHARED+DIRECT")
        self.has_direct = arm in ("DIRECT-LIN", "DIRECT-RIDGE", "SHARED+DIRECT")
        self.has_linear = arm == "SHARED-LIN"
        self.M = nn.Parameter(torch.zeros(self.dim, self.out)) if self.has_linear else None
        self.A = nn.Parameter(torch.zeros(self.p, self.out)) if self.has_direct else None
        self.c = nn.Parameter(torch.zeros(self.out)) if (
            self.has_linear or self.arm in ("DIRECT-LIN", "DIRECT-RIDGE")) else None
        self.B = nn.Parameter(draw.clone()) if self.has_shared else None
        self._draw = draw.detach().clone()     # kept for the init contract
        self.calibration: dict[str, Any] = {}
        self.register_buffer("_basis", torch.zeros(1, 1), persistent=False)

    # -- parameters --------------------------------------------------------
    def set_basis(self, basis: np.ndarray) -> None:
        self._basis = torch.as_tensor(np.asarray(basis, np.float32))

    def effective_w(self) -> torch.Tensor:
        """Per-role x 4 local response coefficients (for analysis)."""
        basis = self._basis.to(self.B.device if self.B is not None else
                               next(self.parameters()).device)
        if self.has_linear:
            return basis @ self.M
        if self.has_direct:
            return self.A
        return basis @ self.B

    # -- local responses ---------------------------------------------------
    def _shared(self, q: torch.Tensor) -> torch.Tensor:
        pre = q @ self.B + self.b
        h = F.silu(self.ln(pre))
        if self.local_dropout > 0:
            h = self.local_drop(h)
        return self.C(h)

    def _direct(self, u_idx: torch.Tensor, u_val: torch.Tensor,
                weight: torch.Tensor) -> torch.Tensor:
        rows = weight.index_select(0, u_idx.reshape(-1))
        rows = rows.view(u_idx.shape[0], u_idx.shape[1], weight.shape[1])
        return (u_val.unsqueeze(-1) * rows).sum(dim=1)

    def atom_z(self, batch: Mapping[str, Any]) -> torch.Tensor:
        if self.arm == "SHARED-NL":
            return self._shared(batch["q"])
        if self.arm == "SHARED-LIN":
            return batch["q"] @ self.M + self.c
        direct = self._direct(batch["u_idx"], batch["u_val"], self.A)
        if self.arm == "SHARED+DIRECT":
            return self._shared(batch["q"]) + direct
        return direct + self.c

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        n = batch["n"].float().reshape(-1)
        n_graphs = int(n.numel())
        z = self.atom_z(batch)
        s = torch.zeros((n_graphs, self.out), dtype=z.dtype, device=z.device)
        vsum = torch.zeros_like(s)
        s.index_add_(0, batch["atom_graph"], z)
        vsum.index_add_(0, batch["atom_graph"], z * z)
        m = s / n.view(-1, 1)
        v = vsum / n.view(-1, 1) if self.use_v else torch.zeros_like(vsum)
        t = torch.stack([n, torch.log1p(n)], dim=1)
        return self.reader(torch.cat([s, m, v, t], dim=1)).view(-1)

    # -- regularisation ----------------------------------------------------
    def penalty(self) -> torch.Tensor:
        if self.ridge <= 0:
            return torch.zeros((), device=self.b.device)
        if self.has_linear:
            w = self._basis @ self.M
        elif self.has_direct:
            w = self.A
        else:
            w = self._basis @ self.B
        return self.ridge * torch.sum(w * w) / float(self.out)

    # -- diagnostics -------------------------------------------------------
    @torch.no_grad()
    def activation_norms(self, batch: Mapping[str, Any]) -> dict[str, float]:
        """Dropping-in probe (kept in train mode so the legacy RNG stream matches)."""
        z = self.atom_z(batch)
        return {"z_rms": float(z.pow(2).mean().sqrt())}

    @torch.no_grad()
    def diagnostics(self, batch: Mapping[str, Any]) -> dict[str, float]:
        self.eval()
        out: dict[str, float] = {}
        if self.has_shared:
            q = batch["q"]
            pre = q @ self.B + self.b
            out["pre_rms"] = float(pre.pow(2).mean().sqrt())
            zs = self.C(F.silu(self.ln(pre)))
            out["shared_rms"] = float(zs.pow(2).mean().sqrt())
        if self.has_direct:
            zd = self._direct(batch["u_idx"], batch["u_val"], self.A)
            out["direct_rms"] = float(zd.pow(2).mean().sqrt())
            if self.arm == "SHARED+DIRECT":
                zs = self.C(F.silu(self.ln(batch["q"] @ self.B + self.b)))
                denom = float(zd.pow(2).mean().sqrt() + zs.pow(2).mean().sqrt())
                out["residual_share"] = float(
                    zd.pow(2).mean().sqrt() / max(denom, 1e-12))
                out["a_res_rms"] = float(self.A.detach().pow(2).mean().sqrt())
        if self.has_linear or self.arm == "SHARED-NL":
            w = self.effective_w()
            out["w_rms"] = float(w.pow(2).mean().sqrt())
        self.train()
        return out


def build(arm: str, *, p_roles: int, dim: int, basis: np.ndarray,
          seed: int = C.SEED, local_dropout: float = 0.0,
          ridge: float = 0.0, use_v: bool = True) -> LocalMap:
    model = LocalMap(arm, p_roles=p_roles, dim=dim, seed=seed,
                     local_dropout=local_dropout, ridge=ridge, use_v=use_v)
    model.set_basis(basis)
    return model


def calibration_factor(model: LocalMap, basis: np.ndarray, target_rms: float,
                       q_sample: np.ndarray | None = None) -> float:
    """Scale factor on the shared draw so the *rule* is satisfied.

    ``rms`` rule  : ``RMS(basis @ B) = target_rms`` (historical generated-W rule)
    ``preact`` rule: ``RMS(q_sample @ B) = target_rms`` (recent rule)
    """
    b = np.asarray(basis, np.float32)
    w = b @ model._draw.numpy().astype(np.float32)
    if q_sample is None:
        rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    else:
        pre = np.asarray(q_sample, np.float32) @ model._draw.numpy().astype(np.float32)
        rms = float(np.sqrt(np.mean(pre.astype(np.float64) ** 2)))
    return float(target_rms) / max(rms, 1e-12)


def apply_init(model: LocalMap, factor: float, basis: np.ndarray) -> dict[str, Any]:
    """Apply the calibrated draw to whatever parameters the arm uses."""
    draw = model._draw * float(factor)
    basis_t = torch.as_tensor(np.asarray(basis, np.float32))
    if model.has_shared:
        with torch.no_grad():
            model.B.copy_(draw)
    if model.has_linear:
        with torch.no_grad():
            model.M.copy_(draw[:, :model.out])
            model.c.zero_()
    if model.has_direct:
        with torch.no_grad():
            model.A.copy_(basis_t @ draw[:, :model.out])
            if model.c is not None:
                model.c.zero_()
    w = (basis_t @ draw)
    return {"init_factor": float(factor),
            "init_w_rms": float(w.pow(2).mean().sqrt()),
            "init_effective_w_shape": list(w.shape)}


def copy_legacy_state(model: LocalMap, legacy_state: Mapping[str, torch.Tensor],
                      factor: float, basis: np.ndarray) -> dict[str, Any]:
    """Clone a calibrated historical SHARE-LIN-REAL state into this model.

    Every arm derives from the same calibrated draw: ``M = B[:, :4]`` for the
    shared linear map, ``A = D M`` for the direct maps, the full ``B`` for the
    nonlinear maps, and a zero residual for the hybrid.
    """
    b_gen = legacy_state["b_gen"].detach().clone() * float(factor)
    basis_t = torch.as_tensor(np.asarray(basis, np.float32))
    with torch.no_grad():
        if model.has_shared:
            model.B.copy_(b_gen)
            model.b.copy_(legacy_state["b1"])
            model.ln.weight.copy_(legacy_state["ln.weight"])
            model.ln.bias.copy_(legacy_state["ln.bias"])
            model.C.weight.copy_(legacy_state["w2.weight"])
            model.C.bias.copy_(legacy_state["w2.bias"])
            model.reader.load_state_dict(legacy_state["reader"])
        if model.has_linear:
            model.M.copy_(b_gen[:, :model.out])
            model.c.zero_()
            model.reader.load_state_dict(legacy_state["reader"])
        if model.has_direct:
            if model.arm == "SHARED+DIRECT":
                model.A.zero_()          # residual starts at exactly zero
            else:
                model.A.copy_(basis_t @ b_gen[:, :model.out])
            if model.c is not None:
                model.c.zero_()
            model.reader.load_state_dict(legacy_state["reader"])
    return {"init_factor": float(factor), "source": "legacy_b_gen"}


def parameter_report(model: nn.Module) -> dict[str, Any]:
    groups: dict[str, int] = {}
    total = 0
    for name, param in model.named_parameters():
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + int(param.numel())
        total += int(param.numel())
    return {"n_parameters": int(total), "groups": groups,
            "n_parameter_tensors": sum(1 for _ in model.named_parameters()),
            "arm": getattr(model, "arm", None), "dim": getattr(model, "dim", None),
            "p_roles": getattr(model, "p", None),
            "direct_shape": list(model.A.shape) if model.has_direct else None,
            "linear_shape": list(model.M.shape) if model.has_linear else None}


def init_state_hash(model: nn.Module) -> str:
    payload = []
    for name, param in sorted(model.named_parameters()):
        payload.append(name)
        payload.append(C.sha256_array(param.detach().cpu().numpy()))
    return C.sha256_json(payload)
