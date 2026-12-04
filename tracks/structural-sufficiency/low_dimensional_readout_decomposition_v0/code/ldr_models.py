"""Five matched readouts on the frozen GX-EGO2 root states.

The local state is the previous round's A4 state, unchanged::

    z_v = W h_v            W in R^{4x128}, no bias
    tilde z_v = [z_v, 0...0] in R^128

Every arm owns exactly one inherited ``crc_models.CommonReader``.  The only
difference between arms is a fixed boolean block mask applied to the reader's
556-dimensional pooled vector **after** the inherited computation and **before**
``reader.predictor``::

    z_reader = [S | M | V | Q | G_std | N | log1p N]

``torch.where(mask, z_reader, 0)`` guarantees exact zeros, so a disabled block
cannot reach the predictor through any value (including ``0 * NaN``), and a
disabled learned-pooling bias cannot leak.  Disabled modules are still present,
so all five arms have the same parameter names, shapes and count.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn

import ldr_common as C

C.G.S.prepare_imports()
import crc_models as CRM  # noqa: E402


# ---------------------------------------------------------------------------
# the inherited reader with a fixed block mask
# ---------------------------------------------------------------------------


class MaskedCommonReader(CRM.CommonReader):
    """``CommonReader`` with a fixed pre-predictor block mask.

    The pooling mathematics is byte-for-byte the inherited
    :meth:`crc_models.CommonReader.parts`; only the last line changes: the
    concatenated vector is masked before the predictor is applied.
    """

    def __init__(self, norm: Mapping[str, Any], mask: np.ndarray) -> None:
        super().__init__(norm)
        m = np.asarray(mask, dtype=bool)
        if m.shape != (C.Z_DIM,):
            raise RuntimeError(f"block mask shape {m.shape} != {(C.Z_DIM,)}")
        self.register_buffer("block_mask", torch.as_tensor(m, dtype=torch.bool))

    def blocks(self, h: torch.Tensor, atom_batch: torch.Tensor, n_graphs: int,
               batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        """The inherited pooled blocks, before the mask and the predictor."""
        if h.shape[1] != C.HIDDEN:
            raise RuntimeError(f"readout input width {h.shape[1]} != {C.HIDDEN}")
        n = CRM._counts(atom_batch, n_graphs)
        denom = n.clamp(min=1.0).unsqueeze(1)
        q = torch.nn.functional.silu(self.q(h))
        s1 = CRM._sum_pool(h, atom_batch, n_graphs)
        m1 = s1 / denom
        m2 = CRM._sum_pool(h * h, atom_batch, n_graphs) / denom
        sq = CRM._sum_pool(q, atom_batch, n_graphs)
        gz = self.z_global(batch)
        z_raw = torch.cat([s1, m1, m2, sq, gz, n.unsqueeze(1), torch.log1p(n).unsqueeze(1)], dim=1)
        if z_raw.shape[1] != C.Z_DIM:
            raise RuntimeError(f"pooled width {z_raw.shape[1]} != {C.Z_DIM}")
        return {"q": q, "s1": s1, "m1": m1, "m2": m2, "sq": sq,
                "global_z": gz, "n": n, "z_raw": z_raw, "h": h}

    def mask_vector(self, z_raw: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(z_raw)
        return torch.where(self.block_mask.view(1, -1), z_raw, zeros)

    def parts(self, h: torch.Tensor, atom_batch: torch.Tensor, n_graphs: int,
              batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        parts = self.blocks(h, atom_batch, n_graphs, batch)
        z_reader = self.mask_vector(parts["z_raw"])
        parts["z_reader"] = z_reader
        parts["pred_std"] = self.predictor(z_reader).view(-1)
        return parts


# ---------------------------------------------------------------------------
# the arm
# ---------------------------------------------------------------------------


class ReadoutArm(nn.Module):
    """Bottleneck (K=4) + the inherited/Masked CommonReader."""

    kind = "readout-decomposition"

    def __init__(self, arm: str, bottleneck: nn.Module, reader: MaskedCommonReader) -> None:
        super().__init__()
        self.arm = arm
        self.k = C.K
        self.bottleneck = bottleneck
        self.reader = reader

    def parts(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        z = self.bottleneck(batch["h"])
        if z.shape[1] != C.K:
            raise RuntimeError(f"{self.arm}: local output width {z.shape[1]} != {C.K}")
        tilde = C.GM_OLD.pad_to_hidden(z)
        out = self.reader.parts(tilde, batch["atom_batch"], int(batch["n_graphs"]),
                                {"global": batch["global"]})
        out["z"] = z
        out["reader_input"] = tilde
        return out

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return self.parts(batch)["pred_std"]


# ---------------------------------------------------------------------------
# construction (frozen initial-state streams)
# ---------------------------------------------------------------------------


def _masked_reader(b, arm: str) -> MaskedCommonReader:
    """Same seeding sequence as the previous round's ``gord_models.build_reader``.

    ``gord_models.build_reader`` seeds once, then ``crc_models.build_reader``
    seeds again before constructing the reader.  Mirroring both calls keeps the
    initial parameters bit-identical to the previous round's A4 reader.
    """
    import gr_common

    gr_common.set_global_seeds(C.SEED)
    gr_common.set_global_seeds(C.SEED)
    return MaskedCommonReader(b.norm, C.block_mask(arm))


def build_arm(arm: str, b) -> ReadoutArm:
    if arm not in C.ARMS:
        raise KeyError(arm)
    reader = _masked_reader(b, arm)          # reader first, exactly as gord_models
    bottleneck = C.GM_OLD.Bottleneck(C.K)    # then the projection
    return ReadoutArm(arm, bottleneck, reader)


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def parameter_report(model: ReadoutArm) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    bottleneck = int(sum(p.numel() for n, p in named if n.startswith("bottleneck.")))
    return {
        "n_parameters": total,
        "bottleneck_parameters": bottleneck,
        "head_parameters": total - bottleneck,
        "n_parameter_tensors": len(named),
        "parameter_names": [n for n, _ in named],
        "parameter_shapes": {n: list(p.shape) for n, p in named},
        "family": model.kind,
        "k": int(model.k),
    }


def init_report(model: ReadoutArm) -> dict[str, Any]:
    """Parameter-only initial state (buffers are reported separately)."""
    params = {k: v.detach().clone() for k, v in model.state_dict().items()
              if k in dict(model.named_parameters())}
    buffers = {k: v.detach().clone() for k, v in model.state_dict().items()
               if k not in params}
    bottleneck = {k: v for k, v in params.items() if k.startswith("bottleneck.")}
    head = {k: v for k, v in params.items() if not k.startswith("bottleneck.")}
    return {
        "parameter_state_sha256": C.sha256_state(params),
        "bottleneck_sha256": C.sha256_state(bottleneck),
        "head_sha256": C.sha256_state(head),
        "buffer_sha256": C.sha256_state(buffers),
        "parameter_names": sorted(params),
        "n_parameter_tensors": len(params),
    }


def mask_report(model: ReadoutArm) -> dict[str, Any]:
    mask = model.reader.block_mask.detach().cpu().numpy().astype(bool)
    return {"mask_sha256": C.sha256_array(mask.astype(np.uint8)),
            "enabled_blocks": list(C.ARM_BLOCKS[model.arm]),
            "n_enabled": int(mask.sum()),
            "n_disabled": int((~mask).sum())}


def load_state_compatible(model: ReadoutArm, state: Mapping[str, Any]) -> dict[str, Any]:
    """Load a checkpoint state that predates the mask buffer (e.g. A4)."""
    current = model.state_dict()
    missing = [k for k in current if k not in state]
    unexpected = [k for k in state if k not in current]
    incompatible = [k for k in state if k in current and tuple(state[k].shape) != tuple(current[k].shape)]
    if set(missing) - {"reader.block_mask"} or unexpected or incompatible:
        raise RuntimeError(f"incompatible state dict: missing={missing} unexpected={unexpected} "
                           f"incompatible={incompatible}")
    model.load_state_dict({k: v for k, v in state.items() if k != "reader.block_mask"}, strict=False)
    return {"missing": missing, "unexpected": unexpected, "incompatible": incompatible}


def null_space_basis(k: int = C.K) -> torch.Tensor:
    """Rows of the orthonormal init matrix orthogonal to the first ``k`` rows."""
    return C.GM_OLD.null_space_basis(int(k))


def seed_training_stream() -> None:
    """The frozen seed-0 stream used before the training loop (dropout)."""
    import gr_common

    gr_common.set_global_seeds(C.SEED)
