"""The six seed-1 end-to-end arms.

Every arm is the original GX-EGO2 five-layer radius-``r`` ego GINE with
root-only BatchNorm, physical-atom-shared dropout and one root state per real
atom, followed by an unbiased ``4 x 128`` projection and the inherited
``MaskedCommonReader``.  The reader input stays the original 556-dimensional
interface; disabled blocks are exact zeros before the predictor.

Only the local input tensor, the ego radius and the reader block mask differ:

    CLEAN-s1         inherited 60+13, radius 2, SN-D
    RAW-s1           raw 28+5,       radius 2, SN-D
    CLEAN-V-s1       inherited 60+13, radius 2, SN-V
    LOCAL-s1         raw labels + ego-local recomputed descriptors, radius 2, SN-D
    INHERITED-NS-s1  inherited 60+13 minus stereo, radius 2, SN-D
    RAW-R3-s1        raw 28+5,       radius 3, SN-D
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch

import lscd_common as C


class ScopeArm(C.SE.GxEgo2Arm):
    """GX-EGO2 root states -> K=4 projection -> masked CommonReader."""

    def __init__(self, trunk, reader, ego, arm: str, input_mode: str, radius: int) -> None:
        super().__init__(trunk, reader, ego)
        self.name = "GX-EGO2-scope"
        self.arm = str(arm)
        self.input_mode = str(input_mode)
        self.radius = int(radius)
        self.k = C.K
        self.bottleneck = C.GM.Bottleneck(C.K)
        node_mask = C.node_input_mask(input_mode)
        edge_mask = C.edge_input_mask(input_mode)
        self.register_buffer("node_input_mask", torch.as_tensor(node_mask, dtype=torch.bool))
        self.register_buffer("edge_input_mask", torch.as_tensor(edge_mask, dtype=torch.bool))

    # -- input encoding ---------------------------------------------------
    def encode_nodes(self, batch: Mapping[str, torch.Tensor], ego) -> torch.Tensor:
        trunk = self.encoder
        if self.input_mode == "LOCAL":
            scalar = (ego.node_scalar - trunk.scalar_mean) / trunk.scalar_scale
            x = torch.cat([ego.node_feat, scalar], dim=1)
            if x.shape[0] != ego.n_nodes:
                raise RuntimeError("LOCAL ego-node feature rows do not match the ego batch")
        else:
            scalar = (batch["atom_scalar"] - trunk.scalar_mean) / trunk.scalar_scale
            x = torch.cat([batch["atom_feat"], scalar], dim=1)
            x = x.index_select(0, ego.node_atom)
        if x.shape[1] != C.NODE_INPUT_DIM:
            raise RuntimeError(f"node input width {x.shape[1]} != {C.NODE_INPUT_DIM}")
        x = torch.where(self.node_input_mask.view(1, -1), x, torch.zeros_like(x))
        return torch.nn.functional.silu(trunk.node_proj(x))

    def encode_edges(self, batch: Mapping[str, torch.Tensor], ego) -> torch.Tensor:
        if self.input_mode == "LOCAL":
            bf = ego.edge_feat
        else:
            bf = batch["bond_feat"].index_select(0, ego.edge_bond)
        if bf.shape[1] != C.EDGE_INPUT_DIM:
            raise RuntimeError(f"bond input width {bf.shape[1]} != {C.EDGE_INPUT_DIM}")
        bf = torch.where(self.edge_input_mask.view(1, -1), bf, torch.zeros_like(bf))
        return self.encoder.edge_proj(bf)

    def encode(self, batch: Mapping[str, torch.Tensor], *, layers: int | None = None,
               masks=None, ego_index=None) -> torch.Tensor:
        ego = (ego_index or self.ego).build(
            batch["split_key"], batch["cache_rows"].cpu().numpy(), batch["atom_feat"].device)
        if masks is None and self.encoder.norms[0].training:
            masks = self.draw_masks(ego.n_atoms, batch["atom_feat"].device)
        h = self.encode_nodes(batch, ego)
        e = self.encode_edges(batch, ego)
        n_layers = int(layers if layers is not None else len(self.encoder.convs))
        for layer in range(n_layers):
            mask = None
            if masks is not None and self.encoder.norms[layer].training:
                mask = masks[layer].index_select(0, ego.node_atom)
            h = C.SE.gine_layer(self.encoder, layer, h, ego.edge_index, e,
                                bn_rows=ego.root_rows, mask=mask)
        return h.index_select(0, ego.root_rows)

    # -- readout ----------------------------------------------------------
    def parts(self, batch: Mapping[str, torch.Tensor], *, ego_index=None) -> dict[str, Any]:
        h = self.encode(batch, ego_index=ego_index)
        z = self.bottleneck(h)
        if z.shape[1] != self.k:
            raise RuntimeError(f"{self.arm}: local output width {z.shape[1]} != {self.k}")
        tilde = C.GM.pad_to_hidden(z)
        parts = self.reader.parts(tilde, batch["atom_batch"], int(batch["n_graphs"]), batch)
        parts["z"] = z
        parts["root_state"] = h
        parts["reader_input"] = tilde
        return parts

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.parts(batch)["pred_std"]


def _pad(z: torch.Tensor) -> torch.Tensor:
    return C.GM.pad_to_hidden(z)


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def build_arm(arm: str, b, ego) -> ScopeArm:
    if arm not in C.ARM_SPEC:
        raise KeyError(arm)
    spec = C.ARM_SPEC[arm]
    trunk = C.CRM.build_fixed_gx_trunk(b.spec, b.norm, C.SEED)
    C.GR.set_global_seeds(C.SEED)
    reader = C.LM.MaskedCommonReader(b.norm, C.reader_mask(spec["reader"]))
    model = ScopeArm(trunk, reader, ego, arm, str(spec["input"]), int(spec["radius"]))
    return model


def build_full_control(arm: str, b, ego) -> ScopeArm:
    """Same encoder/seed with the FULL reader (only used as a check control)."""
    spec = C.ARM_SPEC[arm]
    trunk = C.CRM.build_fixed_gx_trunk(b.spec, b.norm, C.SEED)
    C.GR.set_global_seeds(C.SEED)
    reader = C.LM.MaskedCommonReader(b.norm, C.reader_mask("FULL"))
    return ScopeArm(trunk, reader, ego, arm, str(spec["input"]), int(spec["radius"]))


# ---------------------------------------------------------------------------
# bookkeeping / IO
# ---------------------------------------------------------------------------


def encoder_state(model: ScopeArm) -> dict[str, torch.Tensor]:
    return {k[len("encoder."):]: v for k, v in model.state_dict().items()
            if k.startswith("encoder.")}


def reader_state(model: ScopeArm) -> dict[str, torch.Tensor]:
    return {k[len("reader."):]: v for k, v in model.state_dict().items()
            if k.startswith("reader.")}


def init_report(model: ScopeArm) -> dict[str, Any]:
    named = dict(model.named_parameters())
    state = model.state_dict()
    params = {k: v.detach().clone() for k, v in state.items() if k in named}
    enc = encoder_state(model)
    reader = reader_state(model)
    enc_named = {k: v for k, v in enc.items() if f"encoder.{k}" in named}
    reader_named = {k: v for k, v in reader.items() if f"reader.{k}" in named}
    reader_without_mask = {k: v for k, v in reader.items() if k != "block_mask"}
    return {
        "parameter_state_sha256": C.sha256_state(params),
        "encoder_state_sha256": C.sha256_state(enc),
        "encoder_named_parameters_sha256": C.sha256_state(enc_named),
        "reader_state_sha256": C.sha256_state(reader),
        "reader_named_parameters_sha256": C.sha256_state(reader_named),
        "reader_state_without_mask_sha256": C.sha256_state(reader_without_mask),
        "bottleneck_sha256": C.sha256_state({"bottleneck.weight": state["bottleneck.weight"]}),
        "parameter_names": sorted(params),
        "n_parameter_tensors": len(params),
    }


def parameter_report(model: ScopeArm) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    encoder = int(sum(p.numel() for n, p in named if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in named if n.startswith("reader.")))
    bottleneck = int(sum(p.numel() for n, p in named if n.startswith("bottleneck.")))
    return {
        "n_parameters": total,
        "encoder_parameters": encoder,
        "reader_parameters": reader,
        "bottleneck_parameters": bottleneck,
        "n_parameter_tensors": len(named),
        "parameter_shapes": {n: list(p.shape) for n, p in named},
        "k": int(model.k),
        "radius": int(model.radius),
        "input_mode": model.input_mode,
        "reader_kind": C.ARM_SPEC[model.arm]["reader"],
    }


def input_report(model: ScopeArm) -> dict[str, Any]:
    node = model.node_input_mask.detach().cpu().numpy().astype(bool)
    edge = model.edge_input_mask.detach().cpu().numpy().astype(bool)
    reader = model.reader.block_mask.detach().cpu().numpy().astype(bool)
    return {
        "input_mode": model.input_mode,
        "radius": int(model.radius),
        "node_input_width": int(node.size),
        "node_enabled_columns": int(node.sum()),
        "edge_input_width": int(edge.size),
        "edge_enabled_columns": int(edge.sum()),
        "enabled_input_dims_total": int(node.sum() + edge.sum()),
        "node_mask_sha256": C.sha256_array(node.astype(np.uint8)),
        "edge_mask_sha256": C.sha256_array(edge.astype(np.uint8)),
        "reader_enabled_blocks": [name for name in C.L.BLOCKS
                                  if reader[slice(*C.L.BLOCKS[name])].all()],
        "reader_disabled_blocks": [name for name in C.L.BLOCKS
                                   if not reader[slice(*C.L.BLOCKS[name])].all()],
        "reader_mask_sha256": C.sha256_array(reader.astype(np.uint8)),
        "global_enabled": bool(reader[slice(*C.L.BLOCKS["global"])].any()),
        "learned_pooling_enabled": bool(reader[slice(*C.L.BLOCKS["learned_pooling"])].any()),
        "stereo_enabled": bool(edge[slice(*C.STEREO_SLICE)].any()),
    }


def load_checkpoint(model: ScopeArm, path) -> dict[str, Any]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    model.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()}, strict=True)
    return {"epoch": int(ckpt.get("epoch", -1)), "arm": ckpt.get("arm"),
            "seed": ckpt.get("seed"), "valid_rmse_raw": ckpt.get("valid_rmse_raw")}
