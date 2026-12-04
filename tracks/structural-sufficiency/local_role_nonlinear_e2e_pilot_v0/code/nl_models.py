"""The four frozen arms: a strictly per-atom nonlinear role mapping + SN-V head.

    h_v = Dropout_p(SiLU(LayerNorm(W1 u_v + b1)))     in R^r
    z_v = W2 h_v + b2                                 in R^4
    S = sum_v z_v, M = S/N, V = (1/N) sum_v z_v^2, T = [N, log(1+N)]
    yhat = phi([S, M, V, T])

``u_v`` is the frozen sparse role-count row (raw or log1p).  ``phi`` is exactly
the 14-column compact predictor of SRR-v0 ``DICT-V`` (same construction and
seed stream).  There is no cross-atom interaction, no GNN message passing, no
learned pooling and no global descriptor.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nl_common as C


def _compact_predictor(seed: int) -> nn.Module:
    C.ensure_srr_path()
    import srr_models as SM

    return SM.build_compact_predictor(int(seed))


class LocalRoleNonlinear(nn.Module):
    """Strictly per-atom nonlinear role map followed by the frozen SN-V readout."""

    def __init__(self, arm: str, p: int, r: int, transform: str, dropout: float,
                 seed: int) -> None:
        super().__init__()
        if transform not in ("raw", "log1p"):
            raise KeyError(transform)
        self.arm = str(arm)
        self.p = int(p)
        self.r = int(r)
        self.transform = str(transform)
        self.dropout_p = float(dropout)
        # frozen init order and stream: W1, LayerNorm, W2, Dropout under one
        # torch.manual_seed(seed) stream; phi is built afterwards on its own
        # inherited CommonReader seed stream.
        torch.manual_seed(int(seed))
        self.w1 = nn.Linear(self.p, self.r)
        self.ln = nn.LayerNorm(self.r)
        self.w2 = nn.Linear(self.r, C.K_RESPONSE)
        self.drop = nn.Dropout(self.dropout_p)
        self.predictor = _compact_predictor(int(seed))

    # -- per-atom part ----------------------------------------------------
    def atom_latents(self, x_sparse: torch.Tensor) -> torch.Tensor:
        pre = torch.sparse.mm(x_sparse, self.w1.weight.t().contiguous()) + self.w1.bias
        pre = self.ln(pre)
        h = self.drop(F.silu(pre))
        return self.w2(h)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        z = self.atom_latents(batch["x"])
        n = batch["n"].float().reshape(-1)
        graph_of_atom = batch["atom_graph"].reshape(-1)
        n_graphs = int(n.numel())
        dtype, device = z.dtype, z.device
        s = torch.zeros((n_graphs, C.K_RESPONSE), dtype=dtype, device=device)
        vsum = torch.zeros_like(s)
        s.index_add_(0, graph_of_atom, z)
        vsum.index_add_(0, graph_of_atom, z * z)
        m = s / n.unsqueeze(-1)
        v = vsum / n.unsqueeze(-1)
        t = torch.stack([n, torch.log1p(n)], dim=1)
        inp = torch.cat([s, m, v, t], dim=1)
        if inp.shape[1] != 14:
            raise RuntimeError(f"SN-V readout width {inp.shape[1]} != 14")
        return self.predictor(inp).view(-1)


def build_model(arm: str, seed: int, p: int = C.N_ROLES) -> LocalRoleNonlinear:
    if arm not in C.ARMS:
        raise KeyError(arm)
    spec = C.ARMS[arm]
    return LocalRoleNonlinear(arm, p, int(spec["r"]), str(spec["transform"]),
                              float(spec["dropout"]), int(seed))


def parameter_report(model: nn.Module) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    groups = {"w1": 0, "ln": 0, "w2": 0, "predictor": 0}
    for name, param in named:
        key = name.split(".")[0]
        if key in groups:
            groups[key] += int(param.numel())
    return {
        "n_parameters": total,
        "local_map_parameters": int(groups["w1"] + groups["ln"] + groups["w2"]),
        "w1_parameters": int(groups["w1"]),
        "ln_parameters": int(groups["ln"]),
        "w2_parameters": int(groups["w2"]),
        "predictor_parameters": int(groups["predictor"]),
        "n_parameter_tensors": len(named),
        "parameter_shapes": {n: list(p.shape) for n, p in named},
        "r": int(model.r),
        "transform": model.transform,
        "dropout": float(model.dropout_p),
        "k": C.K_RESPONSE,
        "arm": model.arm,
    }


def init_report(model: nn.Module) -> dict[str, Any]:
    params = {k: v.detach().clone() for k, v in model.state_dict().items()
              if k in dict(model.named_parameters())}
    local = {k: v for k, v in params.items() if not k.startswith("predictor.")}
    return {
        "parameter_state_sha256": C.sha256_state(params),
        "local_map_state_sha256": C.sha256_state(local),
        "predictor_state_sha256": C.sha256_state(
            {k: v for k, v in params.items() if k.startswith("predictor.")}),
        "parameter_names": sorted(params),
    }


def dense_atom_reference(model: LocalRoleNonlinear, u: np.ndarray) -> np.ndarray:
    """Dense float64 reference of the per-atom map (testing only)."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        ut = torch.as_tensor(np.asarray(u, dtype=np.float32))
        pre = F.linear(ut, model.w1.weight, model.w1.bias)
        pre = model.ln(pre)
        h = F.silu(pre)
        z = F.linear(h, model.w2.weight, model.w2.bias)
    if was_training:
        model.train()
    return z.numpy().astype(np.float64)


def dense_sparse_from_blocks(blocks: list[np.ndarray], p: int,
                             transform: str = "raw") -> torch.Tensor:
    """Build a sparse COO row-block matrix from per-graph dense uint16 blocks."""
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    offset = 0
    for block in blocks:
        idx = np.argwhere(block > 0)
        rows.append(idx[:, 0].astype(np.int64) + offset)
        cols.append(idx[:, 1].astype(np.int64))
        vals.append(block[idx[:, 0], idx[:, 1]].astype(np.float32))
        offset += int(block.shape[0])
    value = np.concatenate(vals)
    if transform == "log1p":
        value = np.log1p(value).astype(np.float32)
    elif transform != "raw":
        raise KeyError(transform)
    return torch.sparse_coo_tensor(
        torch.as_tensor(np.stack([np.concatenate(rows), np.concatenate(cols)], axis=0)),
        torch.as_tensor(value),
        size=(offset, int(p))).coalesce()
