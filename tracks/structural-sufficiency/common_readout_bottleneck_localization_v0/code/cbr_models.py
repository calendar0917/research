"""The two encoders (inherited unchanged) and the one unified readout.

Encoders
--------
``L``  the original LCRC-C1 ``LocalTrunk`` from ``lcrc_readout_context_pilot_small_v1``
       (input, local structure computation, initialisation, 64-d output and its
       internal dropout unchanged; the original ``f``/``rho`` modules are simply
       not instantiated).
``Gx`` the original ``GineTrunk(kind="Gx")`` from ``gnn_route_clarification_8h_v1``
       (node/edge input projections, five GINE layers, BatchNorm, residual and
       dropout; the original ``DenseHead`` is not instantiated).

Readout (frozen by the task brief, section 5)
---------------------------------------------
``q_i = SiLU(Linear(128,128)(h_i))``; ``z = [sum h, mean h, mean h^2, sum q,
global42_normalized, n, log1p n]`` (dim 556); ``pred = Linear(556,192) -> SiLU ->
Dropout(0.1) -> Linear(192,1)``.  LCRC enters through the public interface by
appending 64 *exact* zeros.  The readout is one single instance whose state is
copied bit-for-bit into both arms.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cbr_common as C
import cbr_data as D


def _gr():
    D.prepare_imports()
    import gr_common
    import gr_models

    return gr_common, gr_models


def _rc():
    D.prepare_imports()
    import cr_models

    return cr_models


def _counts(atom_batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    return atom_batch.new_zeros(n_graphs, dtype=torch.float32).index_add_(
        0, atom_batch, torch.ones_like(atom_batch, dtype=torch.float32)
    )


def _sum_pool(values: torch.Tensor, atom_batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    out = values.new_zeros((n_graphs, values.shape[1]))
    return out.index_add_(0, atom_batch, values)


# ---------------------------------------------------------------------------
# unified readout
# ---------------------------------------------------------------------------


class CommonReader(nn.Module):
    """The single unified readout shared by both arms."""

    def __init__(self, norm: Mapping[str, Any]) -> None:
        super().__init__()
        self.q = nn.Linear(C.COMMON_WIDTH, C.COMMON_WIDTH)
        self.predictor = nn.Sequential(
            nn.Linear(C.Z_DIM, C.PRED_HIDDEN),
            nn.SiLU(),
            nn.Dropout(C.DROPOUT),
            nn.Linear(C.PRED_HIDDEN, 1),
        )
        self.register_buffer("global_mean", torch.as_tensor(norm["global_mean"], dtype=torch.float32))
        self.register_buffer("global_scale", torch.as_tensor(norm["global_scale"], dtype=torch.float32))
        if C.Z_DIM != 4 * C.COMMON_WIDTH + C.GLOBAL_DIM + 2:  # pragma: no cover - frozen constant
            raise RuntimeError("z dimension does not match the frozen definition")

    def z_global(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return (batch["global"] - self.global_mean) / self.global_scale

    def parts(self, h: torch.Tensor, atom_batch: torch.Tensor, n_graphs: int,
              batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        if h.shape[1] != C.COMMON_WIDTH:
            raise RuntimeError(f"readout input width {h.shape[1]} != {C.COMMON_WIDTH}")
        n = _counts(atom_batch, n_graphs)
        denom = n.clamp(min=1.0).unsqueeze(1)
        q = F.silu(self.q(h))
        s1 = _sum_pool(h, atom_batch, n_graphs)
        m1 = s1 / denom
        m2 = _sum_pool(h * h, atom_batch, n_graphs) / denom
        sq = _sum_pool(q, atom_batch, n_graphs)
        gz = self.z_global(batch)
        z = torch.cat([s1, m1, m2, sq, gz, n.unsqueeze(1), torch.log1p(n).unsqueeze(1)], dim=1)
        if z.shape[1] != C.Z_DIM:
            raise RuntimeError(f"z width {z.shape[1]} != {C.Z_DIM}")
        pred = self.predictor(z).view(-1)
        return {"pred_std": pred, "z": z, "q": q, "s1": s1, "m1": m1, "m2": m2, "sq": sq,
                "n": n, "global_z": gz, "h": h}


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------


class CommonArm(nn.Module):
    """``encoder`` (inherited) + ``reader`` (shared state)."""

    def __init__(self, name: str, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__()
        self.name = name
        self.encoder = encoder
        self.reader = reader

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def parts(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        h = self.encode(batch)
        parts = self.reader.parts(h, batch["atom_batch"], int(batch["n_graphs"]), batch)
        parts["h"] = h
        return parts

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.parts(batch)["pred_std"]


def _pad(h: torch.Tensor) -> torch.Tensor:
    """Append exactly ``COMMON_WIDTH - L_WIDTH`` zeros to a 64-d LCRC state."""
    pad = torch.zeros((h.shape[0], C.COMMON_WIDTH - h.shape[1]), dtype=h.dtype, device=h.device)
    return torch.cat([h, pad], dim=1)


class LCommonArm(CommonArm):
    def __init__(self, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__("L-COMMON", encoder, reader)

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        h = self.encoder(batch)
        if h.shape[1] != C.L_WIDTH:
            raise RuntimeError(f"LCRC trunk width {h.shape[1]} != {C.L_WIDTH}")
        return _pad(h)


class GXCommonArm(CommonArm):
    def __init__(self, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__("GX-COMMON", encoder, reader)

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        h = self.encoder(batch)
        if h.shape[1] != C.COMMON_WIDTH:
            raise RuntimeError(f"GINE trunk width {h.shape[1]} != {C.COMMON_WIDTH}")
        return h


# ---------------------------------------------------------------------------
# historical initial states (bit-for-bit)
# ---------------------------------------------------------------------------


def c1_canonical_state(spec, norm) -> dict[str, torch.Tensor]:
    return _rc().canonical_c1_state(spec, norm)


def historical_category_counts(payload: Mapping[str, Any]) -> dict[str, int]:
    """Vocabulary sizes of the frozen raw cache (``gr_data.GineCache`` semantics).

    The G0 embedding tables shape the RNG stream that produced the historical Gx
    convolution weights, so the exact historical sizes must be used.  They are
    computed from the frozen raw attribute arrays, never from labels.
    """
    atom_feat = np.asarray(payload["atom_feat"], dtype=np.int64)
    bond_feat = np.asarray(payload["bond_feat"], dtype=np.int64)
    counts = {f"atom_{j}": int(atom_feat[:, j].max()) + 1 for j in range(atom_feat.shape[1])}
    counts.update({f"bond_{j}": int(bond_feat[:, j].max()) + 1 for j in range(bond_feat.shape[1])})
    counts["degree"] = int(np.asarray(payload["degree"]).max()) + 1
    counts["ring"] = int(np.asarray(payload["min_ring"]).max()) + 1
    return counts


def historical_gx_state(spec, norm, counts: Mapping[str, int]) -> dict[str, torch.Tensor]:
    """Reproduce ``gr_models.ModelSet._build_gx_state`` exactly (G0 conv/BN inherited)."""
    GC, GM = _gr()
    GC.set_global_seeds(C.INIT_SEED_CANONICAL)
    g0 = GM.DenseGraphModel(GM.GineTrunk("G0", spec, norm, counts), GM.DenseHead("G0", C.GLOBAL_DIM))
    g0_state = {k: v.detach().clone() for k, v in g0.state_dict().items()}
    GC.set_global_seeds(C.INIT_SEED_GX)
    gx = GM.DenseGraphModel(GM.GineTrunk("Gx", spec, norm, counts), GM.DenseHead("Gx", C.GLOBAL_DIM))
    gx_state = {k: v.detach().clone() for k, v in gx.state_dict().items()}
    for key, value in g0_state.items():
        if key.startswith("trunk.convs.") or key.startswith("trunk.norms."):
            if key not in gx_state or gx_state[key].shape != value.shape:
                raise RuntimeError(f"Gx trunk cannot inherit {key}")
            gx_state[key] = value.detach().clone()
    return {"g0": g0_state, "gx": gx_state}


def build_lcrc_encoder(spec, norm) -> nn.Module:
    cr_models = _rc()
    trunk = cr_models.LocalTrunk(spec, norm)
    state = c1_canonical_state(spec, norm)
    trunk.load_canonical(state)
    return trunk


def build_gx_encoder(spec, norm, counts: Mapping[str, int], gx_state: Mapping[str, torch.Tensor] | None = None) -> nn.Module:
    GC, GM = _gr()
    if gx_state is None:
        gx_state = historical_gx_state(spec, norm, counts)["gx"]
    trunk = GM.GineTrunk("Gx", spec, norm, counts)
    subset = {k[len("trunk."):]: v.clone() for k, v in gx_state.items() if k.startswith("trunk.")}
    missing = set(trunk.state_dict()) - set(subset)
    if missing:
        raise RuntimeError(f"historical Gx trunk state missing keys: {sorted(missing)}")
    trunk.load_state_dict(subset, strict=True)
    return trunk


def build_reader(norm: Mapping[str, Any]) -> CommonReader:
    """The single shared readout, drawn once on the isolated seed-0 stream."""
    GC, _ = _gr()
    GC.set_global_seeds(C.INIT_SEED_READER)
    return CommonReader(norm)


def build_arms(bundle, *, gx_state: Mapping[str, torch.Tensor] | None = None) -> dict[str, CommonArm]:
    """Both arms; the reader state is copied so the two readers start identical."""
    spec, norm = bundle.spec, bundle.norm
    reader = build_reader(norm)
    reader_state = {k: v.detach().clone() for k, v in reader.state_dict().items()}
    counts = historical_category_counts(bundle.payload)
    l_encoder = build_lcrc_encoder(spec, norm)
    gx_encoder = build_gx_encoder(spec, norm, counts, gx_state=gx_state)
    arms: dict[str, CommonArm] = {}
    for name, encoder, cls in (
        ("L-COMMON", l_encoder, LCommonArm),
        ("GX-COMMON", gx_encoder, GXCommonArm),
    ):
        reader_i = CommonReader(norm)
        reader_i.load_state_dict({k: v.clone() for k, v in reader_state.items()}, strict=True)
        arms[name] = cls(encoder, reader_i)
    return arms


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def parameter_report(model: nn.Module) -> dict[str, Any]:
    total = int(sum(p.numel() for p in model.parameters()))
    by_module = {name: int(p.numel()) for name, p in model.named_parameters()}
    encoder = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("reader.")))
    return {
        "n_parameters": total,
        "encoder_params": encoder,
        "reader_params": reader,
        "n_parameter_tensors": len(by_module),
        "by_module": by_module,
    }


def encoder_state(model: CommonArm) -> dict[str, torch.Tensor]:
    return {k[len("encoder."):]: v for k, v in model.state_dict().items() if k.startswith("encoder.")}


def reader_state(model: CommonArm) -> dict[str, torch.Tensor]:
    return {k[len("reader."):]: v for k, v in model.state_dict().items() if k.startswith("reader.")}
