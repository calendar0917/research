"""The fixed predecessor model with an exact frozen-row mechanism for H.

``h = SiLU(X @ E)``; ``logits = Linear(concat(h, size5))``.

``E_eff = E_frozen + E_free``:

* ``E_frozen`` is a buffer, zero outside the holdout rows H and equal to the
  arm's initial E rows on H;
* ``E_free`` is the only trainable E tensor, initialised to zero on H.

AdamW weight decay acts on ``E_free`` only, whose H rows stay identically zero,
so the effective E rows on H are bitwise immutable for the whole run.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import zst_common as C


class FrozenRowModel(nn.Module):
    def __init__(
        self,
        dim: int,
        n_tasks: int,
        E_init: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor,
        frozen_rows: Sequence[int],
    ):
        super().__init__()
        if E_init.shape != (dim, C.WIDTH):
            raise ValueError(f"E shape {tuple(E_init.shape)} != {(dim, C.WIDTH)}")
        rows = torch.as_tensor(sorted({int(r) for r in frozen_rows}), dtype=torch.long)
        if rows.numel() == 0 or int(rows.min()) < 0 or int(rows.max()) >= dim:
            raise ValueError("invalid frozen rows")
        mask = torch.zeros(dim, 1, dtype=torch.float32)
        mask[rows] = 1.0
        E_init = E_init.detach().clone().to(torch.float32)
        self.dim = int(dim)
        self.n_tasks = int(n_tasks)
        self.register_buffer("frozen_mask", mask)
        self.register_buffer("E_frozen", E_init * mask)
        self.E_free = nn.Parameter(E_init * (1.0 - mask))
        self.register_buffer("frozen_rows", rows)
        self.head = nn.Linear(C.WIDTH + C.N_SIZE, n_tasks)
        with torch.no_grad():
            self.head.weight.copy_(head_weight)
            self.head.bias.copy_(head_bias)

    # -- effective parameters -------------------------------------------------
    def effective_E(self) -> torch.Tensor:
        return self.E_frozen + self.E_free

    # -- forward --------------------------------------------------------------
    def forward(self, offsets: torch.Tensor, idx: torch.Tensor, vals: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        h = F.embedding_bag(idx, self.effective_E(), offsets=offsets,
                            per_sample_weights=vals, mode="sum", sparse=False)
        h = F.silu(h)
        return self.head(torch.cat([h, size], dim=1))

    def forward_dense(self, X: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        h = F.silu(X @ self.effective_E())
        return self.head(torch.cat([h, size], dim=1))

    # -- bookkeeping ----------------------------------------------------------
    def param_shapes(self) -> dict[str, list[int]]:
        return {k: list(v.shape) for k, v in self.named_parameters()}

    def n_params(self) -> int:
        return int(sum(v.numel() for v in self.parameters()))

    @torch.no_grad()
    def state_for_checkpoint(self) -> dict[str, torch.Tensor]:
        return {
            "E": self.effective_E().detach().cpu().clone(),
            "head_weight": self.head.weight.detach().cpu().clone(),
            "head_bias": self.head.bias.detach().cpu().clone(),
        }

    @torch.no_grad()
    def load_state_dicts(self, payload: Mapping[str, torch.Tensor]) -> None:
        mask = self.frozen_mask
        E = payload["E"].to(self.E_free.device).to(torch.float32)
        self.E_frozen.copy_(E * mask)
        self.E_free.copy_(E * (1.0 - mask))
        self.head.weight.copy_(payload["head_weight"].to(self.head.weight.device))
        self.head.bias.copy_(payload["head_bias"].to(self.head.bias.device))
        if not torch.equal(self.effective_E().detach().cpu(), E.detach().cpu()):
            raise RuntimeError("effective E reload mismatch")


def load_model_from_checkpoint(path, device: str) -> tuple[FrozenRowModel, dict[str, Any]]:
    cp = torch.load(path, map_location="cpu", weights_only=False)
    dim = int(cp["dim"])
    n_tasks = int(cp["n_tasks"])
    frozen_rows = np.asarray(cp["frozen_rows"], dtype=np.int64).tolist()
    model = FrozenRowModel(dim, n_tasks, cp["E"], cp["head_weight"], cp["head_bias"], frozen_rows)
    model.load_state_dicts(cp)
    model.to(device)
    model.eval()
    return model, cp


def describe_init() -> dict[str, Any]:
    e = C.PM.make_e_init(C.EXPECTED["vocab_dim"])
    w, b = C.PM.make_head_init(16)
    return {
        "e_init_sha256": C.sha256_array(e.numpy()),
        "head_weight_init_sha256": C.sha256_array(w.numpy()),
        "head_bias_init_sha256": C.sha256_array(b.numpy()),
    }
