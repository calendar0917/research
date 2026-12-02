"""Models of the confirmation round: inherited encoders, fixed Gx edges, reader.

Three formal units, all inherited definitions:

``L-native-s1``        ``cr_models.ArmA`` -- the unchanged original LCRC C1
                       encoder plus its native ``f``/``rho`` readout.
``L-COMMON-s1``        the same ``LocalTrunk`` encoder (bit-identical initial
                       state) plus the unified common readout of the previous
                       round.
``GX-COMMON-FIXED-s0`` the same ``GineTrunk('Gx')`` encoder plus the same common
                       readout, with exactly one repair: the directed edge
                       features are assembled through an explicit
                       directed-edge -> physical-bond mapping instead of the
                       inherited ``cat([bond_feat, bond_feat])``, which only
                       happens to be correct for single-molecule batches.

Nothing else changes: parameter count, layer count, normalisation, dropout,
readout and initialisation streams are identical to the previous round.  The
repair is a pure index selection on ``bond_feat``; it adds no parameters and no
operations other than the gather.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import crc_common as C
import crc_data as D


def _gr():
    D.prepare_imports()
    import gr_common
    import gr_models

    return gr_common, gr_models


def _rc():
    D.prepare_imports()
    import cr_common
    import cr_models
    import dissect_model

    return cr_common, cr_models, dissect_model


def _counts(atom_batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    return atom_batch.new_zeros(n_graphs, dtype=torch.float32).index_add_(
        0, atom_batch, torch.ones_like(atom_batch, dtype=torch.float32)
    )


def _sum_pool(values: torch.Tensor, atom_batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    out = values.new_zeros((n_graphs, values.shape[1]))
    return out.index_add_(0, atom_batch, values)


# ---------------------------------------------------------------------------
# the repair: directed edge -> physical bond
# ---------------------------------------------------------------------------


def directed_to_physical(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Index of the physical bond behind every directed message edge.

    The frozen collate stores each graph's directed edges as
    ``[u->v block, v->u block]`` (in that order, graph after graph), while
    ``bond_feat`` holds one row per physical bond, also grouped by graph.  This
    function returns, for every directed edge, the row of ``bond_feat`` that is
    the real bond it traverses:

        graph g with c physical bonds -> positions [0, c) map to its first c
        bonds (u->v), positions [c, 2c) map to the same c bonds (v->u).

    It is a pure gather, vectorised, with no parameters.
    """
    counts = batch["bond_counts"].to(dtype=torch.long)
    n_graphs = int(batch["n_graphs"])
    total = int(counts.sum().item())
    if total == 0:
        return torch.zeros(0, dtype=torch.long, device=counts.device)
    two = 2 * counts
    out_start = torch.cumsum(two, dim=0) - two
    graph = torch.repeat_interleave(torch.arange(n_graphs, device=counts.device), two)
    pos = torch.arange(2 * total, device=counts.device) - out_start[graph]
    phys_start = torch.cumsum(counts, dim=0) - counts
    return phys_start[graph] + (pos % counts[graph].clamp(min=1))


def directed_to_physical_reference(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Explicit Python-loop reference of :func:`directed_to_physical` (checks only)."""
    out: list[int] = []
    start = 0
    for c in [int(x) for x in batch["bond_counts"].tolist()]:
        out.extend(range(start, start + c))
        out.extend(range(start, start + c))
        start += c
    return torch.as_tensor(out, dtype=torch.long)


def directed_graph_ids(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Molecule index of every directed message edge."""
    counts = batch["bond_counts"].to(dtype=torch.long)
    return torch.repeat_interleave(
        torch.arange(int(batch["n_graphs"]), device=counts.device), 2 * counts
    )


_FIXED_GX_CLASS: Any = None


def fixed_gx_class():
    """``GineTrunk('Gx')`` with the one repaired method (built once, lazily).

    Subclassing keeps every parameter, buffer and module path identical (the
    state dict transfers bit-for-bit); only ``encode_edges`` changes.
    """
    global _FIXED_GX_CLASS
    if _FIXED_GX_CLASS is None:
        _, GM = _gr()

        class FixedGineTrunk(GM.GineTrunk):
            def encode_edges(self, batch):  # noqa: D401 - narrow override
                return self.edge_proj(batch["bond_feat"][directed_to_physical(batch)])

        _FIXED_GX_CLASS = FixedGineTrunk
    return _FIXED_GX_CLASS


# ---------------------------------------------------------------------------
# unified common readout (byte-identical definition to the previous round)
# ---------------------------------------------------------------------------


class CommonReader(nn.Module):
    """The single unified readout shared by the common arms (unchanged)."""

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


def _pad(h: torch.Tensor) -> torch.Tensor:
    pad = torch.zeros((h.shape[0], C.COMMON_WIDTH - h.shape[1]), dtype=h.dtype, device=h.device)
    return torch.cat([h, pad], dim=1)


class CommonArm(nn.Module):
    """``encoder`` (inherited) + ``reader`` (shared definition)."""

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


class LCommonArm(CommonArm):
    def __init__(self, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__("L-COMMON", encoder, reader)

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        h = self.encoder(batch)
        if h.shape[1] != C.L_WIDTH:
            raise RuntimeError(f"LCRC trunk width {h.shape[1]} != {C.L_WIDTH}")
        return _pad(h)


class GxFixedCommonArm(CommonArm):
    def __init__(self, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__("GX-COMMON-FIXED", encoder, reader)

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        h = self.encoder(batch)
        if h.shape[1] != C.COMMON_WIDTH:
            raise RuntimeError(f"GINE trunk width {h.shape[1]} != {C.COMMON_WIDTH}")
        return h


class NativeLModel(nn.Module):
    """The original ``cr_models.ArmA`` (native ``f``/``rho`` readout).

    The historical adapter (``gr_models.LCRCModel``) additionally aliased
    ``arm.trunk`` as ``self.trunk``, which duplicates *identical* tensors in the
    state dict.  This adapter keeps a single registration; the learned function
    and every parameter tensor are exactly the historical ones.
    """

    name = "L-native"

    def __init__(self, arm: nn.Module) -> None:
        super().__init__()
        self.arm = arm

    @property
    def trunk(self) -> nn.Module:
        return self.arm.trunk

    def parts(self, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        return self.arm.parts(batch)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.arm.parts(batch)["pred_std"]


# ---------------------------------------------------------------------------
# initial states (seed-parameterised minimal change)
# ---------------------------------------------------------------------------


def canonical_c1_state(spec, norm, seed: int) -> dict[str, torch.Tensor]:
    """The C1 canonical state on seed ``seed`` (seed 0 == historical function)."""
    cr_common, _, dissect_model = _rc()
    cr_common.set_global_seeds(int(seed))
    model = dissect_model.DissectLCRC(spec, norm, "C1")
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def historical_gx_states(spec, norm, counts: Mapping[str, int], seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    """Reproduce ``gr_models.ModelSet._build_gx_state`` exactly (G0 conv/BN inherited)."""
    GC, GM = _gr()
    GC.set_global_seeds(int(seed))
    g0 = GM.DenseGraphModel(GM.GineTrunk("G0", spec, norm, counts), GM.DenseHead("G0", C.GLOBAL_DIM))
    g0_state = {k: v.detach().clone() for k, v in g0.state_dict().items()}
    GC.set_global_seeds(int(seed))
    gx = GM.DenseGraphModel(GM.GineTrunk("Gx", spec, norm, counts), GM.DenseHead("Gx", C.GLOBAL_DIM))
    gx_state = {k: v.detach().clone() for k, v in gx.state_dict().items()}
    for key, value in g0_state.items():
        if key.startswith("trunk.convs.") or key.startswith("trunk.norms."):
            if key not in gx_state or gx_state[key].shape != value.shape:
                raise RuntimeError(f"Gx trunk cannot inherit {key}")
            gx_state[key] = value.detach().clone()
    return {"g0": g0_state, "gx": gx_state}


def build_reader(norm: Mapping[str, Any], seed: int) -> CommonReader:
    """The shared readout drawn on the isolated seed stream (seed 0 == previous)."""
    GC, _ = _gr()
    GC.set_global_seeds(int(seed))
    return CommonReader(norm)


def _trunk_keys(state: Mapping[str, Any]) -> list[str]:
    _, cr_models, _ = _rc()
    return cr_models.trunk_keys(state)


def build_lcrc_trunk(spec, norm, seed: int) -> nn.Module:
    _, cr_models, _ = _rc()
    trunk = cr_models.LocalTrunk(spec, norm)
    trunk.load_canonical(canonical_c1_state(spec, norm, seed))
    return trunk


def build_native_l(spec, norm, seed: int) -> NativeLModel:
    _, cr_models, _ = _rc()
    arm = cr_models.ArmA(spec, norm)
    arm.load_canonical(canonical_c1_state(spec, norm, seed))
    return NativeLModel(arm)


def build_fixed_gx_trunk(spec, norm, seed: int = 0) -> nn.Module:
    state = historical_gx_states(spec, norm, C.CATEGORY_COUNTS, seed)["gx"]
    trunk = fixed_gx_class()("Gx", spec, norm, C.CATEGORY_COUNTS)
    subset = {k[len("trunk."):]: v.clone() for k, v in state.items() if k.startswith("trunk.")}
    missing = set(trunk.state_dict()) - set(subset)
    if missing:
        raise RuntimeError(f"historical Gx trunk state missing keys: {sorted(missing)}")
    trunk.load_state_dict(subset, strict=True)
    return trunk


def build_unit(unit: str, b, *, seed: int | None = None) -> nn.Module:
    """Construct one formal unit with its frozen initial state."""
    if unit not in C.UNITS:
        raise KeyError(unit)
    seed_value = int(C.UNIT_SEED[unit] if seed is None else seed)
    spec, norm = b.spec, b.norm
    kind = C.UNIT_KIND[unit]
    if kind == "L-native":
        return build_native_l(spec, norm, seed_value)
    if kind == "L-common":
        reader = build_reader(norm, seed_value)
        return LCommonArm(build_lcrc_trunk(spec, norm, seed_value), reader)
    if kind == "Gx-common-fixed":
        reader = build_reader(norm, seed_value)
        return GxFixedCommonArm(build_fixed_gx_trunk(spec, norm, seed_value), reader)
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def encoder_state(model: nn.Module) -> dict[str, torch.Tensor] | None:
    if hasattr(model, "encoder"):
        return {k[len("encoder."):]: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
    if hasattr(model, "arm"):
        state = model.state_dict()
        keys = [k for k in state if k.startswith("arm.trunk.")]
        out = {k[len("arm.trunk."):]: state[k] for k in keys}
        for name in ("global_mean", "global_scale", "scalar_mean", "scalar_scale"):
            key = f"arm.trunk.{name}"
            if key in state:
                out[name] = state[key]
        return out
    return None


def readout_state(model: nn.Module) -> dict[str, torch.Tensor] | None:
    if hasattr(model, "reader"):
        return {k[len("reader."):]: v for k, v in model.state_dict().items() if k.startswith("reader.")}
    if hasattr(model, "arm"):
        state = model.state_dict()
        return {k[len("arm."):]: v for k, v in state.items()
                if k.startswith("arm.f.") or k.startswith("arm.rho.")}
    return None


def init_report(model: nn.Module) -> dict[str, Any]:
    state = model.state_dict()
    out: dict[str, Any] = {
        "state_sha256": C.sha256_state(state),
        "n_keys": len(state),
    }
    enc = encoder_state(model)
    read = readout_state(model)
    if enc is not None:
        out["encoder_state_sha256"] = C.sha256_state(enc)
    if read is not None:
        out["readout_state_sha256"] = C.sha256_state(read)
    if hasattr(model, "arm"):
        out["c1_full_state_sha256"] = C.sha256_state(model.arm.state_dict())
    return out


def parameter_report(model: nn.Module) -> dict[str, Any]:
    total = int(sum(p.numel() for p in model.parameters()))
    encoder = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("reader.")))
    if encoder + reader == 0:
        encoder = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("arm.trunk.")))
        reader = total - encoder
    return {
        "n_parameters": total,
        "encoder_params": encoder,
        "reader_params": reader,
        "n_parameter_tensors": int(len(list(model.parameters()))),
    }
