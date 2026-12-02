"""SFD model: the native DCC-L local composer with one structural-conditioned
function-differentiation matrix.

The base computation is the unmodified ``dcc_models.DualChannel`` local path::

    x_b = [b, Wl, Vl, log1p(n_b), bond_feat]
    z_b = SiLU(local_composer.lins[0](x_b))          # 80 dims
    c_b = B z_b + bias                               # 96 dims

The only change is::

    q_b = real_structural_predicate(S_b)
    t_b = (q_b - p) / sqrt(p (1-p))
    c_b = B z_b + bias + t_b * (D z_b)

with ``D`` a 96 x 80 trainable matrix initialised to exact zero and ``p`` the
frozen Train positive-bond fraction.  At ``D = 0`` the forward value and the
gradient of every original parameter are identical to DCC-L; the extra
parameter only changes the function *after* a gradient step.  There is no
extra output head, no residual prediction and no added readout.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import sfd_common as C
import dcc_models as M

WIDTH = M.WIDTH              # 96
LOCAL_HIDDEN = M.LOCAL_HIDDEN  # 80


class SFDModel(M.DualChannel):
    """``DualChannel`` (L arm) with one zero-initialised 96x80 differentiation."""

    def __init__(self, norm: Mapping[str, object], *, dropout: float = 0.0):
        super().__init__(norm, dropout=dropout)
        self.organized_local = True
        # Declared as the only new parameter.  Zero init consumes no RNG.
        self.D = nn.Parameter(torch.zeros(WIDTH, LOCAL_HIDDEN))

    # -- forward ---------------------------------------------------------------
    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        a, b, w = self.encoders(batch)
        Wg, Vg, n_b = self.group_to_bonds(w, batch)
        c_glob = self.group_composer(
            torch.cat([b, Wg, Vg, torch.log1p(n_b).unsqueeze(1), batch["bond_feat"]], dim=1)
        )
        Wl, Vl, _ = self.local_grouping(w, batch, organized=bool(self.organized_local))
        x_loc = torch.cat([b, Wl, Vl, torch.log1p(n_b).unsqueeze(1), batch["bond_feat"]], dim=1)
        z = F.silu(self.local_composer.lins[0](x_loc))
        c_loc = F.linear(z, self.local_composer.lins[1].weight,
                         self.local_composer.lins[1].bias)
        if "t_bond" in batch:
            t = batch["t_bond"].to(dtype=c_loc.dtype, device=c_loc.device).unsqueeze(1)
            c_loc = c_loc + t * F.linear(z, self.D)
        B = int(batch["n_graphs"])
        zsum = c_glob.new_zeros((B, c_glob.shape[1])).index_add_(0, batch["bond_batch"], c_glob)
        zl = c_loc.new_zeros((B, c_loc.shape[1])).index_add_(0, batch["bond_batch"], c_loc)
        zl2 = c_loc.new_zeros((B, c_loc.shape[1])).index_add_(0, batch["bond_batch"], c_loc * c_loc)
        a_sum = a.new_zeros((B, a.shape[1])).index_add_(0, batch["atom_batch"], a)
        a_sq = a.new_zeros((B, a.shape[1])).index_add_(0, batch["atom_batch"], a * a)
        g = (batch["global"] - self.global_mean) / self.global_scale
        return self.reader(torch.cat([zsum, a_sum, a_sq, g, zl, zl2], dim=1)).view(-1)

    # -- helpers ---------------------------------------------------------------
    def d_norm(self) -> float:
        with torch.no_grad():
            return float(torch.linalg.vector_norm(self.D.detach()).item())

    def effective_local_matrices(self, t_pos: float, t_neg: float):
        """Return (B + t_pos D, B + t_neg D) for the two structural branches."""
        with torch.no_grad():
            b = self.local_composer.lins[1].weight.detach()
            d = self.D.detach()
            return b + float(t_pos) * d, b + float(t_neg) * d


def build_initial_sfd(norm: Mapping[str, object], seed: int = C.SEED) -> tuple[SFDModel, dict]:
    """Build the SFD model from the exact DCC seed-0 initial state, D = 0."""
    shared, info = M.build_initial_state(norm, int(seed))
    model = SFDModel(norm)
    missing, unexpected = model.load_state_dict(shared.state_dict(), strict=False)
    if unexpected or list(missing) != ["D"]:
        raise RuntimeError(f"unexpected SFD init mismatch: missing={missing} unexpected={unexpected}")
    with torch.no_grad():
        model.D.zero_()
    info = dict(info)
    info.update({
        "candidate": "SFD",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "base_parameters": int(sum(p.numel() for p in shared.parameters())),
        "added_parameters": int(model.D.numel()),
        "d_initial_zero": bool(torch.count_nonzero(model.D).item() == 0),
        "parameters_breakdown": dict(info["parameters_breakdown"],
                                     differentiation=int(model.D.numel())),
    })
    return model, info


def base_state_dict_from_sfd(model: SFDModel) -> dict:
    state = {k: v for k, v in model.state_dict().items() if k != "D"}
    return state


def load_base_state(model: nn.Module, state: Mapping[str, torch.Tensor], device) -> dict:
    """Load a native DCC-L state; for SFD all base tensors must match exactly."""
    keys = set(model.state_dict())
    missing = sorted(keys - set(state))
    unexpected = sorted(set(state) - keys)
    if unexpected:
        raise RuntimeError(f"unexpected state keys: {unexpected}")
    if missing and missing != ["D"]:
        raise RuntimeError(f"missing state keys: {missing}")
    out = model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=False)
    return {"missing": list(out.missing_keys), "unexpected": list(out.unexpected_keys)}
