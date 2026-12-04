"""Bottleneck arms: Family A (inherited CommonReader) and Family B (local sum).

Family A
    ``z_v = W_K h_v`` (W_K is ``K x 128``, **no bias**), zero-padded back to 128
    dimensions and fed to the inherited ``CommonReader``:

        y_hat = CommonReader({[z_v, 0...0]}, g_G)

    The reader keeps sum, mean, second-moment and learned nonlinear pooling plus
    the 42 global descriptors and the two graph-size terms.  A proposed
    ``CommonReader`` is freshly initialised on the frozen seed-0 stream for every
    arm, so all Family A arms start from the same reader parameters.

Family B
    ``y_hat = phi(pad_128(sum_v z_v))`` with ``phi`` a single hidden layer MLP
    (128 -> 192, SiLU, dropout 0.10, 192 -> 1).  No global features, no graph
    size, no mean/second-moment/attention pooling, no 128-dim bypass.

The projection of every arm is initialised from rows ``[:K]`` of one
deterministic orthonormal 128x128 matrix, so the initialisation is nested
across K.  There is no activation, no local MLP and no extra hidden layer
between ``h_v`` and ``z_v``.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import gord_common as C

C.S.prepare_imports()
import crc_models as CRM  # noqa: E402

_ORTHO: torch.Tensor | None = None


def ortho_tensor() -> torch.Tensor:
    global _ORTHO
    if _ORTHO is None:
        w = C.orthogonal_matrix(C.HIDDEN, C.ORTHO_SEED)
        if not np_allclose(w @ w.T, 128):
            raise RuntimeError("orthogonal initialiser is not orthonormal")
        _ORTHO = torch.as_tensor(w, dtype=torch.float32)
    return _ORTHO


def np_allclose(m, n, tol: float = 1e-6) -> bool:
    import numpy as np

    return bool(np.max(np.abs(m - np.eye(n))) <= tol)


class Bottleneck(nn.Module):
    """Unbiased learnable linear bottleneck ``z_v = W_K h_v``."""

    def __init__(self, k: int) -> None:
        super().__init__()
        self.k = int(k)
        if self.k < 0 or self.k > C.HIDDEN:
            raise ValueError(f"K={self.k} outside [0, {C.HIDDEN}]")
        if self.k == 0:
            self.register_buffer("weight", torch.zeros((0, C.HIDDEN), dtype=torch.float32))
        else:
            init = ortho_tensor()[: self.k].clone()
            self.weight = nn.Parameter(init)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.shape[1] != C.HIDDEN:
            raise RuntimeError(f"bottleneck input width {h.shape[1]} != {C.HIDDEN}")
        if self.k == 0:
            return h.new_zeros((h.shape[0], 0))
        return F.linear(h, self.weight)

    def n_parameters(self) -> int:
        return int(self.k * C.HIDDEN)


def pad_to_hidden(z: torch.Tensor) -> torch.Tensor:
    """Zero-pad ``(N, K)`` to ``(N, 128)`` (dtype/device preserved)."""
    k = int(z.shape[1])
    if k > C.HIDDEN:
        raise RuntimeError(f"cannot pad width {k} to {C.HIDDEN}")
    if k == C.HIDDEN:
        return z
    pad = torch.zeros((z.shape[0], C.HIDDEN - k), dtype=z.dtype, device=z.device)
    return torch.cat([z, pad], dim=1)


class FamilyA(nn.Module):
    """Bottleneck + the inherited CommonReader (fresh seed-0 reader state)."""

    family = "A"

    def __init__(self, k: int, reader: nn.Module) -> None:
        super().__init__()
        self.k = int(k)
        self.bottleneck = Bottleneck(k)
        self.reader = reader

    def parts(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        z = self.bottleneck(batch["h"])
        tilde = pad_to_hidden(z)
        parts = self.reader.parts(tilde, batch["atom_batch"], int(batch["n_graphs"]),
                                  {"global": batch["global"]})
        parts["z"] = z
        parts["reader_input"] = tilde
        return parts

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return self.parts(batch)["pred_std"]

    def pooled_forward(self, batch: Mapping[str, Any]) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError("Family A is defined on the atom-level reader")


class FamilyB(nn.Module):
    """Bottleneck + graph-level sum + single hidden layer MLP."""

    family = "B"

    def __init__(self, k: int, predictor: nn.Module) -> None:
        super().__init__()
        self.k = int(k)
        self.bottleneck = Bottleneck(k)
        self.predictor = predictor

    def from_atoms(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        z = self.bottleneck(batch["h"])
        summed = z.new_zeros((int(batch["n_graphs"]), z.shape[1]))
        summed = summed.index_add_(0, batch["atom_batch"], z)
        tilde = pad_to_hidden(summed)
        return {"z": z, "pooled": summed, "mlp_input": tilde,
                "pred_std": self.predictor(tilde).view(-1)}

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Definitional path: per-atom projection then graph sum."""
        return self.from_atoms(batch)["pred_std"]

    def pooled_forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Training path: pre-cached graph sums (linear map commutes with sum)."""
        summed = self.bottleneck(batch["S"])
        tilde = pad_to_hidden(summed)
        return self.predictor(tilde).view(-1)


# ---------------------------------------------------------------------------
# initialisation (frozen seed streams)
# ---------------------------------------------------------------------------


def seed_streams(seed: int = C.SEED) -> None:
    import gr_common

    gr_common.set_global_seeds(int(seed))


def build_reader(b) -> nn.Module:
    """The inherited ``CommonReader`` on the frozen seed-0 stream."""
    seed_streams(C.SEED)
    return CRM.build_reader(b.norm, C.SEED)


def build_predictor() -> nn.Module:
    """Single hidden layer MLP, same width/activation/dropout as the reader."""
    seed_streams(C.SEED)
    return nn.Sequential(
        nn.Linear(C.HIDDEN, C.PRED_HIDDEN),
        nn.SiLU(),
        nn.Dropout(C.DROPOUT),
        nn.Linear(C.PRED_HIDDEN, 1),
    )


def build_arm(arm: str, b) -> nn.Module:
    if arm not in C.ARMS:
        raise KeyError(arm)
    k = C.ARM_K[arm]
    family = C.ARM_FAMILY[arm]
    if family == "A":
        return FamilyA(k, build_reader(b))
    return FamilyB(k, build_predictor())


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def parameter_report(model: nn.Module) -> dict[str, Any]:
    total = int(sum(p.numel() for p in model.parameters()))
    bottleneck = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("bottleneck.")))
    return {
        "n_parameters": total,
        "bottleneck_parameters": bottleneck,
        "head_parameters": total - bottleneck,
        "n_parameter_tensors": int(len(list(model.parameters()))),
        "family": model.family,
        "k": int(model.k),
    }


def init_report(model: nn.Module) -> dict[str, Any]:
    state = model.state_dict()
    out: dict[str, Any] = {"state_sha256": C.sha256_state(state), "n_keys": len(state)}
    bottleneck = {k: v for k, v in state.items() if k.startswith("bottleneck.")}
    head = {k: v for k, v in state.items() if not k.startswith("bottleneck.")}
    out["bottleneck_sha256"] = C.sha256_state(bottleneck)
    out["head_sha256"] = C.sha256_state(head)
    return out


def null_space_basis(k: int) -> torch.Tensor:
    """Orthonormal basis of the rows orthogonal to the first ``k`` init rows."""
    w = ortho_tensor()[: int(k)] if k else torch.zeros((0, C.HIDDEN))
    # rows k..127 of the orthonormal matrix span the orthogonal complement
    return ortho_tensor()[int(k):].clone() if k else ortho_tensor().clone()
