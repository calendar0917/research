"""Formal units of ``structural_encoder_bottleneck_v0``.

Stage A -- ``L-WIDE``
    The inherited LCRC C1 encoder (``cr_models.LocalTrunk``) with exactly one
    architectural change: ``LocalMLP 433 -> 192 -> 64`` becomes
    ``433 -> 396 -> 128`` and the output ``LayerNorm`` becomes 128-wide.  Every
    shape-identical encoder tensor is copied bit-for-bit from the historical
    seed-0 C1 state; the widened MLP and the 128-wide LayerNorm come from a
    dedicated, deterministic seed-0 stream (same PyTorch default distributions,
    independent of the historical construction).  The common readout is the
    inherited ``crc_models.CommonReader`` with its historical seed-0 state and
    now consumes the real 128-wide state (no zero padding).

Stage B -- ``GX-EGO2`` (defined in :mod:`seb_ego`)
    The corrected 5-layer GINE with the inherited readout, evaluated on the
    induced radius-2 ego graph of every rooted atom.

No supervised weight of any previous round is loaded anywhere in this module.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

import seb_common as C

C.prepare_imports()

import crc_models as CRM  # noqa: E402

CRM._rc()  # import the inherited cr_* / dissect_model modules once
import cr_models  # noqa: E402
import dissect_model as DM  # noqa: E402
import gr_common  # noqa: E402


# ---------------------------------------------------------------------------
# Stage A initialisation
# ---------------------------------------------------------------------------


def historical_c1_state(b) -> dict[str, torch.Tensor]:
    """The inherited historical seed-0 C1 state (bit-for-bit)."""
    return CRM.canonical_c1_state(b.spec, b.norm, 0)


def wide_module_state(seed: int = 0) -> dict[str, torch.Tensor]:
    """The six widened tensors from a dedicated, deterministic seed-0 stream."""
    gr_common.set_global_seeds(int(seed))
    mlp = DM.MLP([C.LOCAL_COLS, C.WIDE_HIDDEN, C.WIDE_WIDTH])
    norm = nn.LayerNorm(C.WIDE_WIDTH)
    return {
        "local.mlp.lins.0.weight": mlp.lins[0].weight.detach().clone(),
        "local.mlp.lins.0.bias": mlp.lins[0].bias.detach().clone(),
        "local.mlp.lins.1.weight": mlp.lins[1].weight.detach().clone(),
        "local.mlp.lins.1.bias": mlp.lins[1].bias.detach().clone(),
        "local.norm.weight": norm.weight.detach().clone(),
        "local.norm.bias": norm.bias.detach().clone(),
    }


def wide_trunk_state_report(b, seed: int = 0) -> dict[str, Any]:
    """Construct the L-WIDE trunk state and prove the inheritance claim."""
    hist = historical_c1_state(b)
    gr_common.set_global_seeds(int(seed))
    trunk = cr_models.LocalTrunk(b.spec, b.norm, {"width": C.WIDE_WIDTH, "local_hidden": C.WIDE_HIDDEN})
    shape = {k: tuple(v.shape) for k, v in trunk.state_dict().items()}
    copied = [k for k, s in shape.items() if k in hist and tuple(hist[k].shape) == s]
    widened = sorted(set(shape) - set(copied))
    if sorted(widened) != sorted(C.WIDE_MODULE_KEYS):
        raise RuntimeError(f"unexpected widened keys: {widened}")
    new_state = wide_module_state(seed)
    state = {k: (hist[k].detach().clone() if k in copied else new_state[k].detach().clone()) for k in shape}
    # every shape-identical historical tensor is copied bit-for-bit
    mismatched = [k for k in copied if not torch.equal(state[k], hist[k])]
    if mismatched:
        raise RuntimeError(f"shape-identical tensors changed: {mismatched}")
    # the new modules must not perturb any inherited tensor
    perturbed = [k for k in copied if not torch.equal(state[k], hist[k])]
    if perturbed:  # pragma: no cover - same check as above, kept explicit
        raise RuntimeError("widening perturbed inherited tensors")
    return {
        "state": state,
        "shape": shape,
        "copied_keys": sorted(copied),
        "widened_keys": widened,
        "widened_module_sha256": C.sha256_state({k: state[k] for k in widened}),
        "encoder_sha256": C.sha256_state(state),
        "historical_encoder_sha256": C.sha256_state(hist, keys=_trunk_keys(hist)),
        "mismatched_shape_identical": mismatched,
    }


def _trunk_keys(state: Mapping[str, Any]) -> list[str]:
    return cr_models.trunk_keys(state)


def build_wide_trunk(b, seed: int = 0) -> nn.Module:
    report = wide_trunk_state_report(b, seed)
    trunk = cr_models.LocalTrunk(b.spec, b.norm, {"width": C.WIDE_WIDTH, "local_hidden": C.WIDE_HIDDEN})
    trunk.load_state_dict({k: v.clone() for k, v in report["state"].items()}, strict=True)
    if trunk.local.mlp.lins[0].in_features != C.LOCAL_COLS:
        raise RuntimeError("L-WIDE local input width changed")
    if trunk.local.mlp.lins[0].out_features != C.WIDE_HIDDEN:
        raise RuntimeError("L-WIDE hidden width changed")
    if trunk.local.mlp.lins[1].out_features != C.WIDE_WIDTH:
        raise RuntimeError("L-WIDE output width changed")
    return trunk


class LWideArm(CRM.CommonArm):
    """L-WIDE: 128-wide encoder state straight into the inherited readout."""

    def __init__(self, encoder: nn.Module, reader: CRM.CommonReader) -> None:
        super().__init__("L-WIDE", encoder, reader)

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        h = self.encoder(batch)
        if h.shape[1] != C.WIDE_WIDTH:
            raise RuntimeError(f"L-WIDE trunk width {h.shape[1]} != {C.WIDE_WIDTH}")
        return h


# ---------------------------------------------------------------------------
# Stage B model (imported lazily to keep the ego engine in its own module)
# ---------------------------------------------------------------------------


def build_gx_ego2(b) -> nn.Module:
    import seb_ego

    return seb_ego.GxEgo2Arm(
        trunk=CRM.build_fixed_gx_trunk(b.spec, b.norm, 0),
        reader=CRM.build_reader(b.norm, 0),
        ego=seb_ego.EgoIndex.from_bundle(b),
    )


def build_unit(unit: str, b) -> nn.Module:
    if unit not in C.UNITS:
        raise KeyError(unit)
    kind = C.UNIT_KIND[unit]
    if kind == "L-wide":
        return LWideArm(build_wide_trunk(b, 0), CRM.build_reader(b.norm, 0))
    if kind == "Gx-ego2":
        return build_gx_ego2(b)
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def encoder_state(model: nn.Module) -> dict[str, torch.Tensor] | None:
    if hasattr(model, "encoder"):
        return {k[len("encoder."):]: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
    return None


def readout_state(model: nn.Module) -> dict[str, torch.Tensor] | None:
    if hasattr(model, "reader"):
        return {k[len("reader."):]: v for k, v in model.state_dict().items() if k.startswith("reader.")}
    return None


def init_report(model: nn.Module) -> dict[str, Any]:
    state = model.state_dict()
    out: dict[str, Any] = {"state_sha256": C.sha256_state(state), "n_keys": len(state)}
    enc = encoder_state(model)
    read = readout_state(model)
    if enc is not None:
        out["encoder_state_sha256"] = C.sha256_state(enc)
    if read is not None:
        out["readout_state_sha256"] = C.sha256_state(read)
    return out


def parameter_report(model: nn.Module) -> dict[str, Any]:
    total = int(sum(p.numel() for p in model.parameters()))
    encoder = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("reader.")))
    return {
        "n_parameters": total,
        "encoder_params": encoder,
        "reader_params": reader,
        "n_parameter_tensors": int(len(list(model.parameters()))),
    }
