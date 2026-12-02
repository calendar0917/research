"""Block-modulated LCRC-A: the only architectural change of this round.

The native ``lc_models.LocalContent`` computes

    z_v = SiLU(A x_v + a)                 # 192-dim SiLU hidden activation
    h_v = LayerNorm(B z_v + b)            # 64-dim local state

with ``x_v`` the unchanged concatenation of every original LCRC-A input.  This
round splits ``z_v`` into 8 contiguous 24-channel blocks and multiplies block
``j`` by ``gain_g[j] = 1 + 0.5 * tanh(w[g(v), j])`` for the root's structure
group ``g(v)``.  Nothing else changes: same inputs, same readout, same ``f`` /
``rho`` / ``global33``.  ``w = 0`` reproduces the native local function exactly
(verified bit-for-bit in the CPU gates).

``w`` is either

* a persistent trainable parameter (ERM arms), or
* inferred from a support set (INFER arms), optionally through the learned
  coupling ``w = L u`` with ``P = 0.25 I + 0.75 * 8 * A A^T / tr(A A^T)``,
  ``L = Cholesky(P)``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import skf_common as S

LM = S.LM


# ---------------------------------------------------------------------------
# local content: split into (graph-independent input x) and (w-dependent tail)
# ---------------------------------------------------------------------------

def local_x(local, batch: Mapping[str, torch.Tensor], a, b, scal):
    """Exactly ``LocalContent.forward`` up to the concatenated MLP input ``x``."""
    n_atoms = a.shape[0]
    width = a.shape[1]
    bond_index = batch["bond_index"]
    u, v = bond_index[:, 0], bond_index[:, 1]
    degree = a.new_zeros(n_atoms)
    degree = degree.index_add_(0, u, torch.ones_like(u, dtype=a.dtype))
    degree = degree.index_add_(0, v, torch.ones_like(v, dtype=a.dtype))
    b_sum = a.new_zeros((n_atoms, width)).index_add_(0, u, b).index_add_(0, v, b)
    b_mean = b_sum / degree.clamp(min=1.0).unsqueeze(1)
    nbr = a.new_zeros((n_atoms, local.rank)).index_add_(
        0, batch["nbr_atom"], local.nbr_emb(batch["nbr_code"])
    )
    path_joint = local.joint_proj(
        local.path_u(batch["path_cat"]) * local.path_v(batch["path_end63"])
    )
    path_emb = torch.cat(
        [
            local.path_emb(batch["path_cat"]),
            local.end_emb(batch["path_end63"]),
            path_joint,
            local.close_emb(batch["path_closure"]),
        ],
        dim=1,
    )
    path_agg = a.new_zeros((n_atoms, path_emb.shape[1])).index_add_(
        0, batch["path_atom"], path_emb
    )
    gate = local.path_gate(batch["path_cat"])
    path_content = a[batch["path_end"]] * gate
    content_agg = a.new_zeros((n_atoms, width)).index_add_(
        0, batch["path_atom"], path_content
    )
    return torch.cat([a, b_sum, b_mean, nbr, path_agg, content_agg, scal], dim=1)


def local_z(local, x):
    w1, c1 = local.mlp.lins[0].weight, local.mlp.lins[0].bias
    return F.silu(F.linear(x, w1, c1))


def local_from_z(local, z, gain_per_atom):
    """``gain_per_atom`` is [n_atoms, 8]; expand to 8 x 24 channels."""
    w2, c2 = local.mlp.lins[1].weight, local.mlp.lins[1].bias
    gain = gain_per_atom.repeat_interleave(S.BLOCK_WIDTH, dim=1)
    return local.norm(F.linear(z * gain, w2, c2))


def gains_from_w(w: torch.Tensor) -> torch.Tensor:
    return 1.0 + S.GAIN_SCALE * torch.tanh(w)


# ---------------------------------------------------------------------------
# learned coupling
# ---------------------------------------------------------------------------

class Coupling(nn.Module):
    """``w = L u`` with ``P = 0.25 I + 0.75 * n * A A^T / clamp(tr(A A^T))``."""

    def __init__(self, n_groups: int = S.N_STRUCTURE_GROUPS):
        super().__init__()
        self.n_groups = int(n_groups)
        self.A = nn.Parameter(torch.eye(n_groups))
        self.low = 0.25
        self.high = 0.75

    def precision(self) -> torch.Tensor:
        gram = self.A @ self.A.transpose(0, 1)
        trace = torch.clamp(torch.diagonal(gram).sum(), min=1e-8)
        p = self.low * torch.eye(self.n_groups, dtype=gram.dtype, device=gram.device)
        p = p + self.high * self.n_groups * gram / trace
        return p

    def scale(self) -> torch.Tensor:
        p = self.precision()
        p = 0.5 * (p + p.transpose(0, 1))
        jitter = 0.0
        for _ in range(6):
            try:
                chol = torch.linalg.cholesky(p + jitter * torch.eye(
                    self.n_groups, dtype=p.dtype, device=p.device))
                return chol
            except RuntimeError:
                jitter = 1e-6 if jitter == 0.0 else jitter * 10.0
        raise RuntimeError("coupling precision matrix is not positive definite")

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return u @ self.scale().transpose(0, 1)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class ModLCRC(nn.Module):
    """LCRC-A with 8 x 24 block gains on the SiLU hidden activation."""

    def __init__(self, norm: Mapping[str, Any], cfg: Mapping[str, Any] | None = None,
                 n_groups: int = S.N_STRUCTURE_GROUPS, *,
                 persistent_w: bool = False, coupling: bool = False):
        super().__init__()
        self.n_groups = int(n_groups)
        self.cfg = dict(LM.DEFAULT_CONFIG if cfg is None else {**LM.DEFAULT_CONFIG, **dict(cfg)})
        # identical sub-module tree and construction order to lc_models.LCRC('A')
        self.atom_encoder = LM.MLP([S.LC.ATOM_FEAT_DIM, int(self.cfg["atom_hidden"]),
                                    int(self.cfg["atom_out"])])
        self.bond_encoder = LM.MLP([3 * int(self.cfg["atom_out"]) + S.LC.BOND_FEAT_DIM,
                                    int(self.cfg["bond_hidden"]), int(self.cfg["bond_out"])])
        self.local = LM.LocalContent(self.cfg)
        self.f = LM.MLP([int(self.cfg["width"]), int(self.cfg["width"]), 1])
        self.rho = LM.MLP([S.LC.GLOBAL_DIM + 2 * int(self.cfg["width"]) + 1,
                           int(self.cfg["rho_hidden"]), 1])
        self.register_buffer("global_mean", torch.as_tensor(norm["global_mean"], dtype=torch.float32))
        self.register_buffer("global_scale", torch.as_tensor(norm["global_scale"], dtype=torch.float32))
        self.register_buffer("scalar_mean", torch.as_tensor(norm["scalar_mean"], dtype=torch.float32))
        self.register_buffer("scalar_scale", torch.as_tensor(norm["scalar_scale"], dtype=torch.float32))
        self.w = nn.Parameter(torch.zeros(self.n_groups, S.N_FUNCTION_BLOCKS)) if persistent_w else None
        self.coupling = Coupling(self.n_groups) if coupling else None

    # -- pieces ------------------------------------------------------------
    def encode_x(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        a = self.atom_encoder(batch["atom_feat"])
        idx = batch["bond_index"]
        au, av = a[idx[:, 0]], a[idx[:, 1]]
        bond_feat = torch.cat([au + av, (au - av).abs(), au * av, batch["bond_feat"]], dim=1)
        b = self.bond_encoder(bond_feat)
        scal = (batch["atom_scalar"] - self.scalar_mean) / self.scalar_scale
        return local_x(self.local, batch, a, b, scal)

    def hidden_from_x(self, x, w: torch.Tensor, atom_group: torch.Tensor | None = None) -> torch.Tensor:
        z = local_z(self.local, x)
        if atom_group is None:
            gain = gains_from_w(w)[0].unsqueeze(0).expand(z.shape[0], -1)
        else:
            gain = gains_from_w(w)[atom_group]
        return local_from_z(self.local, z, gain)

    def head(self, h: torch.Tensor, batch: Mapping[str, torch.Tensor]):
        n_graphs = int(batch["n_graphs"])
        atom_batch = batch["atom_batch"]
        width = h.shape[1]
        count = h.new_zeros(n_graphs).index_add_(
            0, atom_batch, torch.ones_like(atom_batch, dtype=h.dtype))
        denom = count.clamp(min=1.0).unsqueeze(1)
        mean_h = h.new_zeros((n_graphs, width)).index_add_(0, atom_batch, h) / denom
        mean_h2 = h.new_zeros((n_graphs, width)).index_add_(0, atom_batch, h * h) / denom
        contrib = h.new_zeros(n_graphs).index_add_(0, atom_batch, self.f(h).view(-1))
        g = (batch["global"] - self.global_mean) / self.global_scale
        rho_in = torch.cat([g, mean_h, mean_h2, torch.log1p(count).unsqueeze(1)], dim=1)
        rho = self.rho(rho_in).view(-1)
        return contrib + rho, {"contrib": contrib, "rho": rho, "mean_h": mean_h,
                               "mean_h2": mean_h2, "count": count}

    # -- forwards ----------------------------------------------------------
    def forward_full(self, batch: Mapping[str, torch.Tensor], w: torch.Tensor):
        x = self.encode_x(batch)
        h = self.hidden_from_x(x, w, batch["atom_group"])
        pred, aux = self.head(h, batch)
        aux["h"] = h
        aux["x"] = x
        return pred, aux

    def forward_cached(self, x, batch: Mapping[str, torch.Tensor], w: torch.Tensor):
        h = self.hidden_from_x(x, w, batch["atom_group"])
        pred, aux = self.head(h, batch)
        aux["h"] = h
        return pred, aux

    def effective_w(self, u: torch.Tensor) -> torch.Tensor:
        return u if self.coupling is None else self.coupling(u)

    def param_breakdown(self) -> dict[str, int]:
        theta = sum(p.numel() for n, p in self.named_parameters()
                    if not n.startswith("coupling"))
        state = 0 if self.w is None else int(self.w.numel())
        coupling = 0 if self.coupling is None else sum(
            p.numel() for p in self.coupling.parameters())
        return {"parameters_theta": int(theta), "parameters_state": int(state),
                "parameters_coupling": int(coupling),
                "parameters_total": int(theta + state + coupling)}

    def theta_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("coupling"):
                yield p

    def coupling_parameters(self):
        if self.coupling is not None:
            for p in self.coupling.parameters():
                yield p


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------

def build(norm, *, n_groups: int, persistent_w: bool = False, coupling: bool = False,
          cfg: Mapping[str, Any] | None = None, init_state: Mapping[str, torch.Tensor] | None = None,
          seed: int = 0):
    """Build the modulated model and install the historical seed-0 LCRC-A state.

    ``init_state`` is the state dict of the historical native ``LCRC('A')``
    built by ``lc_models.build_model('A', norm, seed, ...)``; every shared
    tensor is therefore identical to the BASE arm.
    """
    torch.manual_seed(int(seed))
    model = ModLCRC(norm, cfg, n_groups, persistent_w=persistent_w, coupling=coupling)
    info: dict[str, Any] = {"built": True}
    if init_state is not None:
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        extra = [k for k in unexpected if k not in ("w",) and not k.startswith("coupling.")]
        if extra:
            raise RuntimeError(f"unexpected init keys: {extra}")
        info["loaded_theta_keys"] = len(init_state)
        info["missing_keys"] = [k for k in missing if not k.startswith("coupling")]
        # the only keys that may differ are the new state/coupling tensors
        allowed = {"w"} | {k for k in model.state_dict() if k.startswith("coupling.")}
        bad = [k for k in missing if k not in allowed]
        if bad:
            raise RuntimeError(f"missing theta keys after load: {bad}")
    return model, info


def native_base(norm, seed: int = 0):
    """The unmodified native LCRC-A (BASE arm)."""
    model, info = LM.build_model("A", norm, seed, "cpu", dict(LM.DEFAULT_CONFIG))
    return model, info


__all__ = ["ModLCRC", "Coupling", "local_x", "local_z", "local_from_z",
           "gains_from_w", "build", "native_base"]
