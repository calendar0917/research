"""HSFE-v0 model: real internal bond components -> atom components -> root state.

The bottom content encoders are the original LCRC-C1 atom encoder
(51 -> 128 -> 96) and bond encoder (301 -> 160 -> 96), with the original atom
scalar9 and Train-only standardisation.  The old ``LocalContent`` S1/S2
embeddings/statistics and the old ``LocalMLP`` are *not* constructed, so no old
structural representation can become a prediction bypass.

For every complete induced radius-2 ego (inherited from :mod:`seb_ego`):

    x_uw = concat(a_u, a_w, b_uw, onehot(shell_u), onehot(shell_w))   [294]
    p_uw = MLP(294 -> 64 -> 64)(x_uw)                                  shared

    p_sum_u = sum_{w adjacent to u inside the ego} p_uw
    x_u = concat(a_u, scalar9_u, onehot(shell_u), p_sum_u,
                 log1p(degree_inside_ego_u))                           [173]
    c_u = MLP(173 -> 128 -> 64)(x_u)                                   shared

    C1 = sum_{shell=1} c_u,  C2 = sum_{shell=2} c_u
    M1 = C1 / max(1, n1),    M2 = C2 / max(1, n2)
    x_v = concat(a_v, scalar9_v, c_v, C1, C2, M1, M2,
                 log1p(n1), log1p(n2))                                 [427]
    h_v = Dropout(0.10)(LayerNorm(MLP(427 -> 156 -> 64)(x_v)))

One ``h_v`` per original atom.  ``a`` and ``b`` always come from the initial
content encoding; no component reads another component's hidden state and no
message is exchanged between egos.  The inherited ``CommonReader`` consumes the
64-wide ``h`` zero-padded to its 128-wide interface.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import hsfe_common as C

C.prepare_imports()

import crc_models as CRM  # noqa: E402

CRM._rc()
import dissect_model as DM  # noqa: E402
import hsfe_ego as E  # noqa: E402


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def _build_new_modules() -> tuple[nn.Module, nn.Module, nn.Module]:
    """All new MLPs from one dedicated deterministic seed-0 stream.

    Each ``DM.MLP`` uses plain ``nn.Linear`` default initialisation
    (kaiming_uniform(a=sqrt(5)) weight, U(-1/sqrt(fan_in), 1/sqrt(fan_in)) bias).
    The stream is independent of the historical C1 construction; the historical
    atom/bond tensors are loaded afterwards.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(C.NEW_MODULE_SEED))
        bond_component = DM.MLP([C.BOND_COMPONENT_IN, C.BOND_COMPONENT_HIDDEN, C.BOND_COMPONENT_OUT])
        atom_component = DM.MLP([C.ATOM_COMPONENT_IN, C.ATOM_COMPONENT_HIDDEN, C.ATOM_COMPONENT_OUT])
        root_mlp = DM.MLP([C.ROOT_IN, C.ROOT_HIDDEN, C.ROOT_WIDTH])
    return bond_component, atom_component, root_mlp


class HSFEEncoder(nn.Module):
    """Content encoders + the three shared structural functions."""

    def __init__(self, spec, norm: Mapping[str, Any]) -> None:
        super().__init__()
        self.atom_encoder = DM.MLP([spec.atom_feat_dim, C.ATOM_HIDDEN, C.ATOM_OUT])
        self.bond_encoder = DM.MLP(
            [3 * C.ATOM_OUT + spec.bond_feat_dim, C.BOND_HIDDEN, C.BOND_OUT]
        )
        self.bond_component, self.atom_component, self.root_mlp = _build_new_modules()
        self.root_norm = nn.LayerNorm(C.ROOT_WIDTH)
        self.drop = nn.Dropout(C.DROPOUT)
        self.register_buffer("scalar_mean", torch.as_tensor(norm["scalar_mean"], dtype=torch.float32))
        self.register_buffer("scalar_scale", torch.as_tensor(norm["scalar_scale"], dtype=torch.float32))

    # -- content ---------------------------------------------------------
    def encode_content(self, batch: Mapping[str, torch.Tensor]):
        a = self.atom_encoder(batch["atom_feat"])
        idx = batch["bond_index"]
        if idx.numel():
            au, av = a[idx[:, 0]], a[idx[:, 1]]
            bond_input = torch.cat([au + av, (au - av).abs(), au * av, batch["bond_feat"]], dim=1)
        else:
            bond_input = torch.zeros(
                (0, 3 * a.shape[1] + batch["bond_feat"].shape[1]), dtype=a.dtype, device=a.device
            )
        b = self.bond_encoder(bond_input)
        scal = (batch["atom_scalar"] - self.scalar_mean) / self.scalar_scale
        return a, b, scal

    # -- real internal bond components -----------------------------------
    def bond_components(self, ego: E.ShellBatch, a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
        src, dst = ego.edge_index[0], ego.edge_index[1]
        atom_src = ego.node_atom.index_select(0, src)
        atom_dst = ego.node_atom.index_select(0, dst)
        x = torch.cat(
            [
                a.index_select(0, atom_dst),          # a_u, destination
                a.index_select(0, atom_src),          # a_w, source
                b.index_select(0, ego.edge_bond),     # b_uw, real physical bond
                F.one_hot(ego.node_shell.index_select(0, dst), C.SHELLS).to(a.dtype),
                F.one_hot(ego.node_shell.index_select(0, src), C.SHELLS).to(a.dtype),
            ],
            dim=1,
        )
        if x.shape[1] != C.BOND_COMPONENT_IN:
            raise RuntimeError(f"bond component input width {x.shape[1]} != {C.BOND_COMPONENT_IN}")
        p = self.bond_component(x)
        p_sum = a.new_zeros((ego.n_nodes, C.BOND_COMPONENT_OUT)).index_add_(0, dst, p)
        degree = a.new_zeros(ego.n_nodes).index_add_(
            0, dst, torch.ones_like(dst, dtype=a.dtype)
        )
        return {"x": x, "p": p, "p_sum": p_sum, "degree": degree}

    # -- internal atom components ----------------------------------------
    def atom_component_states(
        self, ego: E.ShellBatch, a: torch.Tensor, scal: torch.Tensor,
        p_sum: torch.Tensor, degree: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat(
            [
                a.index_select(0, ego.node_atom),
                scal.index_select(0, ego.node_atom),
                F.one_hot(ego.node_shell, C.SHELLS).to(a.dtype),
                p_sum,
                torch.log1p(degree).unsqueeze(1),
            ],
            dim=1,
        )
        if x.shape[1] != C.ATOM_COMPONENT_IN:
            raise RuntimeError(f"atom component input width {x.shape[1]} != {C.ATOM_COMPONENT_IN}")
        c = self.atom_component(x)
        return {"x": x, "c": c}

    # -- complete root structure -----------------------------------------
    def root_states(
        self, ego: E.ShellBatch, a: torch.Tensor, scal: torch.Tensor, c: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        shell = ego.node_shell
        mask1 = shell == 1
        mask2 = shell == 2
        c1 = c.new_zeros((ego.n_egos, C.ATOM_COMPONENT_OUT)).index_add_(
            0, ego.node_ego[mask1], c[mask1]
        )
        c2 = c.new_zeros((ego.n_egos, C.ATOM_COMPONENT_OUT)).index_add_(
            0, ego.node_ego[mask2], c[mask2]
        )
        n1 = ego.ego_n1.to(dtype=c.dtype)
        n2 = ego.ego_n2.to(dtype=c.dtype)
        m1 = c1 / n1.clamp(min=1.0).unsqueeze(1)
        m2 = c2 / n2.clamp(min=1.0).unsqueeze(1)
        root_node = ego.root_rows
        root_atom = ego.node_atom.index_select(0, root_node)
        a_v = a.index_select(0, root_atom)
        scal_v = scal.index_select(0, root_atom)
        c_v = c.index_select(0, root_node)
        x = torch.cat(
            [a_v, scal_v, c_v, c1, c2, m1, m2,
             torch.log1p(n1).unsqueeze(1), torch.log1p(n2).unsqueeze(1)],
            dim=1,
        )
        if x.shape[1] != C.ROOT_IN:
            raise RuntimeError(f"root input width {x.shape[1]} != {C.ROOT_IN}")
        h = self.root_norm(self.root_mlp(x))
        return {"x": x, "h": h, "c1": c1, "c2": c2, "m1": m1, "m2": m2, "n1": n1, "n2": n2}

    # -- full ego forward ------------------------------------------------
    def ego_states(self, batch: Mapping[str, torch.Tensor], ego: E.ShellBatch) -> dict[str, Any]:
        a, b, scal = self.encode_content(batch)
        bond = self.bond_components(ego, a, b)
        atom = self.atom_component_states(ego, a, scal, bond["p_sum"], bond["degree"])
        root = self.root_states(ego, a, scal, atom["c"])
        return {"a": a, "b": b, "scalar": scal, **bond, **atom, **root}

    def forward_ego(self, batch: Mapping[str, torch.Tensor], ego: E.ShellBatch) -> torch.Tensor:
        return self.ego_states(batch, ego)["h"]


def _pad(h: torch.Tensor) -> torch.Tensor:
    pad = torch.zeros((h.shape[0], C.COMMON_WIDTH - h.shape[1]), dtype=h.dtype, device=h.device)
    return torch.cat([h, pad], dim=1)


class HSFEArm(CRM.CommonArm):
    """HSFE encoder + the inherited common readout."""

    def __init__(self, encoder: HSFEEncoder, reader: CRM.CommonReader, ego: E.ShellIndex) -> None:
        super().__init__("HSFE", encoder, reader)
        self.ego = ego

    def encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        ego = self.ego.build(
            int(batch["split_key"]), batch["cache_rows"].cpu().numpy(), batch["atom_feat"].device
        )
        h = self.encoder.forward_ego(batch, ego)
        if h.shape[1] != C.ROOT_WIDTH:
            raise RuntimeError(f"root state width {h.shape[1]} != {C.ROOT_WIDTH}")
        h = self.encoder.drop(h)
        return _pad(h)


# ---------------------------------------------------------------------------
# initial states
# ---------------------------------------------------------------------------


def content_state(b, seed: int = 0) -> dict[str, torch.Tensor]:
    """The historical LCRC-C1 seed-0 atom/bond encoder tensors."""
    hist = CRM.canonical_c1_state(b.spec, b.norm, int(seed))
    keys = sorted(k for k in hist if k.startswith("atom_encoder.") or k.startswith("bond_encoder."))
    if not keys:
        raise RuntimeError("historical C1 state has no atom/bond encoder tensors")
    return {k: hist[k].detach().clone() for k in keys}


def build_encoder(b) -> HSFEEncoder:
    enc = HSFEEncoder(b.spec, b.norm)
    hist = content_state(b, 0)
    state = enc.state_dict()
    expected = {k for k in state if k.startswith("atom_encoder.") or k.startswith("bond_encoder.")}
    if set(hist) != expected:
        raise RuntimeError(f"content encoder key mismatch: {sorted(set(hist) ^ expected)}")
    enc.load_state_dict({k: hist[k].clone() for k in expected}, strict=False)
    return enc


def build_unit(unit: str, b, *, ego_index: E.ShellIndex | None = None) -> HSFEArm:
    if unit not in C.UNITS:
        raise KeyError(unit)
    seed = int(C.UNIT_SEED[unit])
    if seed != 0:
        raise RuntimeError("this round has exactly one HSFE seed-0 unit")
    ego = ego_index if ego_index is not None else E.ShellIndex.from_bundle(b)
    return HSFEArm(build_encoder(b), CRM.build_reader(b.norm, seed), ego)


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def encoder_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k[len("encoder."):]: v for k, v in model.state_dict().items() if k.startswith("encoder.")}


def readout_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k[len("reader."):]: v for k, v in model.state_dict().items() if k.startswith("reader.")}


def new_module_state(model: nn.Module) -> dict[str, torch.Tensor]:
    prefixes = ("bond_component.", "atom_component.", "root_mlp.", "root_norm.")
    state = encoder_state(model)
    return {k: v for k, v in state.items() if k.startswith(prefixes)}


def content_encoder_state(model: nn.Module) -> dict[str, torch.Tensor]:
    state = encoder_state(model)
    return {k: v for k, v in state.items()
            if k.startswith("atom_encoder.") or k.startswith("bond_encoder.")}


def init_report(model: nn.Module) -> dict[str, Any]:
    state = model.state_dict()
    return {
        "state_sha256": C.sha256_state(state),
        "encoder_state_sha256": C.sha256_state(encoder_state(model)),
        "readout_state_sha256": C.sha256_state(readout_state(model)),
        "content_encoder_state_sha256": C.sha256_state(content_encoder_state(model)),
        "new_module_state_sha256": C.sha256_state(new_module_state(model)),
        "n_keys": len(state),
    }


def parameter_report(model: nn.Module) -> dict[str, Any]:
    total = int(sum(p.numel() for p in model.parameters()))
    encoder = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("reader.")))
    content = int(sum(p.numel() for n, p in model.named_parameters()
                      if n.startswith("encoder.atom_encoder.") or n.startswith("encoder.bond_encoder.")))
    bond = int(sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith("encoder.bond_component.")))
    atom = int(sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith("encoder.atom_component.")))
    root = int(sum(p.numel() for n, p in model.named_parameters()
                   if n.startswith("encoder.root_mlp.") or n.startswith("encoder.root_norm.")))
    return {
        "n_parameters": total,
        "encoder_params": encoder,
        "reader_params": reader,
        "content_encoder_params": content,
        "bond_component_params": bond,
        "atom_component_params": atom,
        "root_function_params": root,
        "n_parameter_tensors": int(len(list(model.parameters()))),
        "expected": {
            "content_encoder_params": C.CONTENT_ENCODER_PARAMS,
            "bond_component_params": C.BOND_COMPONENT_PARAMS,
            "atom_component_params": C.ATOM_COMPONENT_PARAMS,
            "root_function_params": C.ROOT_FUNCTION_PARAMS,
            "encoder_params": C.ENCODER_PARAMS,
            "reader_params": C.READER_PARAMS,
            "n_parameters": C.TOTAL_PARAMS,
        },
    }
