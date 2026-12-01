"""The one fixed model of this round.

``h = silu(X @ E)``; ``z = Linear(concat(h, size_features))``.

``X`` is the sparse rooted-structure count matrix scaled by ``1/sqrt(n_atoms)``.
The dense formulation and the ``EmbeddingBag`` formulation below are the same
matmul; both are kept so the equality can be checked numerically.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import pit_common as C

WIDTH = 128


def make_e_init(dim: int, seed: int = C.SEED) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.normal(mean=0.0, std=0.05, size=(dim, WIDTH), generator=g, dtype=torch.float32)


def make_head_init(n_tasks: int, seed: int = C.SEED) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed Xavier-uniform read-out initialisation (Linear weight layout [n_tasks, 133])."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.empty(n_tasks, WIDTH + C.N_SIZE, dtype=torch.float32)
    nn.init.xavier_uniform_(w, gain=1.0, generator=g)
    b = torch.zeros(n_tasks, dtype=torch.float32)
    return w, b


class StructuralTransferModel(nn.Module):
    """Structural knowledge matrix + a linear read-out; nothing else."""

    def __init__(self, dim: int, n_tasks: int, E: torch.Tensor, head_weight: torch.Tensor, head_bias: torch.Tensor):
        super().__init__()
        if E.shape != (dim, WIDTH):
            raise ValueError(f"E shape {tuple(E.shape)} != {(dim, WIDTH)}")
        if head_weight.shape != (n_tasks, WIDTH + C.N_SIZE):
            raise ValueError("head weight shape mismatch")
        self.dim = int(dim)
        self.n_tasks = int(n_tasks)
        self.E = nn.Parameter(E.clone().detach().to(torch.float32))
        self.head = nn.Linear(WIDTH + C.N_SIZE, n_tasks)
        with torch.no_grad():
            self.head.weight.copy_(head_weight)
            self.head.bias.copy_(head_bias)

    def forward(self, offsets: torch.Tensor, idx: torch.Tensor, vals: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        h = F.embedding_bag(
            idx, self.E, offsets=offsets, per_sample_weights=vals, mode="sum", sparse=False,
        )
        h = F.silu(h)
        return self.head(torch.cat([h, size], dim=1))

    def forward_dense(self, X: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        h = F.silu(X @ self.E)
        return self.head(torch.cat([h, size], dim=1))

    def param_shapes(self) -> dict[str, list[int]]:
        return {k: list(v.shape) for k, v in self.named_parameters()}

    def n_params(self) -> int:
        return int(sum(v.numel() for v in self.parameters()))

    @torch.no_grad()
    def state_for_checkpoint(self) -> dict[str, torch.Tensor]:
        return {
            "E": self.E.detach().cpu().clone(),
            "head_weight": self.head.weight.detach().cpu().clone(),
            "head_bias": self.head.bias.detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_state_dicts(self, payload: Mapping[str, torch.Tensor]) -> None:
        self.E.copy_(payload["E"].to(self.E.device))
        self.head.weight.copy_(payload["head_weight"].to(self.head.weight.device))
        self.head.bias.copy_(payload["head_bias"].to(self.head.bias.device))


def build_arm_model(
    arm: str,
    dim: int,
    n_tasks: int,
    *,
    e_source: Mapping[str, Any] | None = None,
    e_null: Mapping[str, Any] | None = None,
    n_atoms: int | None = None,
) -> tuple[StructuralTransferModel, dict[str, Any]]:
    """Create a model whose E/head initialisation follows the arm definition."""
    e_init = make_e_init(dim)
    head_w, head_b = make_head_init(n_tasks)
    prov: dict[str, Any] = {
        "arm": arm,
        "e_init": "Normal(0, 0.05) seed0",
        "e_init_sha256": C.sha256_array(e_init.numpy()),
        "head_init": "xavier_uniform seed0, bias 0",
        "head_weight_sha256": C.sha256_array(head_w.numpy()),
        "head_bias_sha256": C.sha256_array(head_b.numpy()),
        "n_tasks": int(n_tasks),
        "dim": int(dim),
    }
    if arm in ("SOURCE", "TARGET"):
        E0 = e_init
    elif arm == "REAL":
        if e_source is None:
            raise ValueError("REAL requires the final E_source")
        E0 = e_source["E"].to(torch.float32)
        prov.update({
            "e_source_sha256": C.sha256_array(E0.numpy()),
            "e_source_origin": e_source.get("origin"),
            "e_source_arm": e_source.get("arm"),
            "e_source_epoch": e_source.get("epoch"),
        })
    elif arm == "NULL":
        if e_null is None:
            raise ValueError("NULL requires E_source[pi]")
        E0 = e_null["E"].to(torch.float32)
        prov.update({
            "e_null_sha256": C.sha256_array(E0.numpy()),
            "permutation_sha256": e_null.get("permutation_sha256"),
            "e_source_sha256": e_null.get("e_source_sha256"),
        })
    else:
        raise ValueError(f"unknown arm {arm}")
    if tuple(E0.shape) != (dim, WIDTH):
        raise ValueError(f"E init shape {tuple(E0.shape)} != {(dim, WIDTH)}")
    model = StructuralTransferModel(dim, n_tasks, E0, head_w, head_b)
    prov["param_shapes"] = model.param_shapes()
    prov["n_params"] = model.n_params()
    return model, prov
