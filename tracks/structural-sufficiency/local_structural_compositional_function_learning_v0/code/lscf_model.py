"""Models: shared structural content encoder + scalar local response functions.

No GINE/R2 state, no teacher, no message passing, no learned motif identity,
no scaffold/atom-id feature enters the Phase-C models.  The only structural input
is the deterministic rooted content descriptor built in ``lscf_structure``.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import lscf_common as L


# ---------------------------------------------------------------------------
# Phase-C model
# ---------------------------------------------------------------------------


class ContentEncoder(nn.Module):
    """One shared encoder for every size / every real structure type."""

    def __init__(self, in_dim: int = L.DESC_DIM, hidden: int = 64, out_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), int(hidden)), nn.ReLU(),
            nn.Linear(int(hidden), int(out_dim)),
        )  # no dropout: identical content -> identical response in one forward

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return self.net(d)


class ScalarResponse(nn.Module):
    """f_phi: Linear(132,64) -> ReLU -> Dropout(0.1) -> Linear(64,1, bias=False)."""

    def __init__(self, in_dim: int = 132, hidden: int = 64,
                 out_dim: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden))
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden), int(out_dim), bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(Fn.relu(self.fc1(z))))


class CompositionModel(nn.Module):
    """MOTIF-LOCAL / MOTIF-EARLY / PRIMITIVE-LOCAL with one shared encoder."""

    def __init__(self, kind: str = "local", orders: Sequence[int] = (1, 2, 3, 4),
                 desc_dim: int = L.DESC_DIM, z_dim: int = 132) -> None:
        super().__init__()
        assert kind in ("local", "post")
        self.kind = kind
        self.orders = tuple(int(x) for x in orders)
        self.encoder = ContentEncoder(desc_dim, 64, 32)
        self.f = ScalarResponse(z_dim, 64, 1)
        self.bias = nn.Parameter(torch.zeros(1))

    def local_blocks(self, batch: Mapping[str, torch.Tensor],
                     U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        desc = batch["ent_desc"]
        uniq, inv = torch.unique(desc, return_inverse=True)
        e = self.encoder(U[uniq])                    # (n_unique_batch, 32)
        vals = e[inv] * batch["ent_w"].unsqueeze(-1)
        n_atoms = int(batch["n_atoms"])
        z = torch.zeros(n_atoms, 4 * 33, device=desc.device, dtype=e.dtype)
        seg = batch["ent_seg"]
        for k in self.orders:
            m = batch["ent_order"] == k
            if not bool(m.any()):
                continue
            a = torch.zeros(n_atoms, 32, device=desc.device, dtype=e.dtype)
            a.index_add_(0, seg[m], vals[m])
            cnt = torch.zeros(n_atoms, 1, device=desc.device, dtype=e.dtype)
            cnt.index_add_(0, seg[m], batch["ent_w"][m].unsqueeze(-1))
            z[:, (k - 1) * 33:(k - 1) * 33 + 32] = a
            z[:, (k - 1) * 33 + 32:(k - 1) * 33 + 33] = cnt
        return z, batch["atom_mol"]

    def forward(self, batch: Mapping[str, torch.Tensor], U: torch.Tensor) -> torch.Tensor:
        z, mol = self.local_blocks(batch, U)
        if self.kind == "local":
            q = self.f(z).view(-1)                    # (n_atoms,)
            n_mol = int(batch["n_molecules"])
            out = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            out.index_add_(0, mol, q)
            cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
            out = out / cnt
        else:
            n_mol = int(batch["n_molecules"])
            pooled = torch.zeros(n_mol, z.shape[1], device=z.device, dtype=z.dtype)
            pooled.index_add_(0, mol, z)
            cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
            pooled = pooled / cnt.unsqueeze(-1)
            out = self.f(pooled).view(-1)
        return out + self.bias

    @torch.no_grad()
    def per_atom(self, batch: Mapping[str, torch.Tensor], U: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        """z_v and q_v for one batch (used for the decomposition audit)."""
        z, mol = self.local_blocks(batch, U)
        q = self.f(z).view(-1)
        return z, q, mol

    def parameter_ledger(self) -> dict[str, int]:
        enc = int(sum(p.numel() for p in self.encoder.parameters()))
        f = int(sum(p.numel() for p in self.f.parameters()))
        return {"encoder": enc, "local_function": f, "intercept": int(self.bias.numel()),
                "total": enc + f + int(self.bias.numel())}


class CompositionK4(nn.Module):
    """Conditional low-dimensional response: k_v = f(z_v) in R^4, p = rho(mean k)."""

    def __init__(self, kind: str = "local", orders: Sequence[int] = (1, 2, 3, 4),
                 desc_dim: int = L.DESC_DIM, z_dim: int = 132) -> None:
        super().__init__()
        assert kind in ("local", "post")
        self.kind = kind
        self.orders = tuple(int(x) for x in orders)
        self.encoder = ContentEncoder(desc_dim, 64, 32)
        self.f = ScalarResponse(z_dim, 64, 4)
        self.rho = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, batch: Mapping[str, torch.Tensor], U: torch.Tensor) -> torch.Tensor:
        base = CompositionModel(self.kind, self.orders)
        base.encoder = self.encoder
        z, mol = base.local_blocks(batch, U)
        n_mol = int(batch["n_molecules"])
        if self.kind == "local":
            q = self.f(z)                                    # (n_atoms,4)
            out = torch.zeros(n_mol, 4, device=z.device, dtype=z.dtype)
            out.index_add_(0, mol, q)
            cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
            out = out / cnt.unsqueeze(-1)
        else:
            pooled = torch.zeros(n_mol, z.shape[1], device=z.device, dtype=z.dtype)
            pooled.index_add_(0, mol, z)
            cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
            pooled = pooled / cnt.unsqueeze(-1)
            out = self.f(pooled)
        return self.rho(out).view(-1)

    def parameter_ledger(self) -> dict[str, int]:
        enc = int(sum(p.numel() for p in self.encoder.parameters()))
        f = int(sum(p.numel() for p in self.f.parameters()))
        rho = int(sum(p.numel() for p in self.rho.parameters()))
        return {"encoder": enc, "local_function": f, "graph_mixer": rho,
                "total": enc + f + rho}


# ---------------------------------------------------------------------------
# frozen-state scalar readers (Phase A / B)
# ---------------------------------------------------------------------------


class Reader(nn.Module):
    """p = b + f(mean h)  (post)  vs  p = b + mean f(h)  (local)."""

    def __init__(self, kind: str, h_dim: int, hidden: int = 64) -> None:
        super().__init__()
        assert kind in ("post", "local")
        self.kind = kind
        self.f = ScalarResponse(int(h_dim), hidden, 1)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, h: torch.Tensor, mol: torch.Tensor,
                n_mol: int) -> torch.Tensor:
        if self.kind == "local":
            q = self.f(h).view(-1)
            out = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            out.index_add_(0, mol, q)
            cnt = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=h.dtype))
            out = out / cnt
        else:
            pooled = torch.zeros(n_mol, h.shape[1], device=h.device, dtype=h.dtype)
            pooled.index_add_(0, mol, h)
            cnt = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=h.dtype))
            out = self.f(pooled / cnt.unsqueeze(-1)).view(-1)
        return out + self.bias

    def parameter_ledger(self) -> dict[str, int]:
        return {"local_function": int(sum(p.numel() for p in self.f.parameters())),
                "intercept": int(self.bias.numel()),
                "total": int(sum(p.numel() for p in self.parameters()))}


# ---------------------------------------------------------------------------
# GINE end-to-end scalar function (Phase A.3)
# ---------------------------------------------------------------------------


class GineScalar(nn.Module):
    """Frozen-spirit GINE2 encoder with only its graph head replaced."""

    def __init__(self, kind: str, layers: int = 2) -> None:
        super().__init__()
        import spba_train as T

        wrapped = T.SpbaGINE(layers)
        self.model = wrapped.model
        self.init = wrapped.init
        # the historical graph head is removed; the encoder is untouched
        del self.model.head
        self.kind = kind
        self.f = ScalarResponse(128, 64, 1)
        self.bias = nn.Parameter(torch.zeros(1))

    def encode(self, data) -> torch.Tensor:
        m = self.model
        h = sum(emb(data.x[:, i].long()) for i, emb in enumerate(m.atom_emb))
        h = m.atom_lin(h)
        e = sum(emb(data.edge_attr[:, i].long()) for i, emb in enumerate(m.bond_emb))
        e = m.bond_lin(e)
        for conv, norm in zip(m.convs, m.norms):
            h = h + m.drop(Fn.relu(norm(conv(h, data.edge_index, e))))
        return h

    def forward(self, batch) -> torch.Tensor:
        h = self.encode(batch)
        mol = batch.batch
        n_mol = int(batch.num_graphs)
        if self.kind == "local":
            q = self.f(h).view(-1)
            out = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            out.index_add_(0, mol, q)
            cnt = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=h.dtype))
            out = out / cnt
        else:
            pooled = torch.zeros(n_mol, h.shape[1], device=h.device, dtype=h.dtype)
            pooled.index_add_(0, mol, h)
            cnt = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=h.dtype))
            out = self.f(pooled / cnt.unsqueeze(-1)).view(-1)
        return out + self.bias


# ---------------------------------------------------------------------------
# R2 end-to-end scalar function (Phase B.2)
# ---------------------------------------------------------------------------


class R2Scalar(nn.Module):
    """GWIC SENTENCE_BASE encoder with a matched mean-LOCAL / mean-POST readout.

    Both arms drop the historical h_sum/h_std, raw atom/bond and graph-scalar
    bypasses: the only graph-level feature is the h_v path.
    """

    def __init__(self, bundle: dict[str, Any], kind: str) -> None:
        super().__init__()
        import gwic_model as M
        import spba_r2 as R2

        cfg = L.read_json(L.GWIC / "configs" / "gwic.json")
        self.model, info = M.build_model(bundle["atom_dims"], bundle["bond_dims"],
                                         L.SEED, bundle["norm"], use_words=False,
                                         config=cfg)
        self.model.__class__ = R2.R2Variant
        self.init = info["init_hashes"]
        self.total_before_trim = int(sum(p.numel() for p in self.model.parameters()))
        # the historical readout is not part of either new arm
        del self.model.readout_mlp
        del self.model.beta
        import gwic_data as GD

        fit = L.rows()["fit"]
        atom_ok, bond_ok = GD.category_support(bundle["raw"], fit,
                                               bundle["atom_dims"], bundle["bond_dims"])
        self.zeroed = self.model.zero_unseen(atom_ok, bond_ok, bundle["atom_dims"],
                                             bundle["bond_dims"])
        self.kind = kind
        self.f = ScalarResponse(96, 64, 1)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        a = self.model.embed_atoms(batch["atom_feat"])
        braw = self.model.embed_bonds_raw(batch["bond_feat"])
        b = self.model.encode_bonds(a, batch["bond_index"], braw)
        h = self.model.encode_h_variant(batch, a, b)
        mol = batch["atom_mol"]
        n_mol = int(batch["n_molecules"])
        if self.kind == "local":
            q = self.f(h).view(-1)
            out = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            out.index_add_(0, mol, q)
            cnt = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=h.dtype))
            out = out / cnt
        else:
            pooled = torch.zeros(n_mol, h.shape[1], device=h.device, dtype=h.dtype)
            pooled.index_add_(0, mol, h)
            cnt = torch.zeros(n_mol, device=h.device, dtype=h.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=h.dtype))
            out = self.f(pooled / cnt.unsqueeze(-1)).view(-1)
        return out + self.bias

    def parameter_ledger(self) -> dict[str, int]:
        enc = int(sum(p.numel() for p in self.model.parameters()))
        f = int(sum(p.numel() for p in self.f.parameters()))
        return {"r2_encoder": enc, "local_function": f,
                "intercept": int(self.bias.numel()),
                "total": enc + f + int(self.bias.numel()),
                "historical_readout_removed": self.total_before_trim - enc}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def state_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def init_blocks(model: nn.Module, seed: int = L.SEED) -> str:
    """Deterministic init of only the *new* modules, from per-module generators."""

    def mseed(name: str) -> int:
        h = hashlib.sha256(f"lscf|{seed}|{name}".encode()).digest()
        return int.from_bytes(h[:8], "big") % (2 ** 31 - 1)

    for name, module in model.named_modules():
        if name.startswith("model."):  # frozen/imported encoder: leave untouched
            continue
        if isinstance(module, nn.Linear):
            g = torch.Generator().manual_seed(mseed(name))
            bound = 1.0 / math.sqrt(module.in_features)
            module.weight.data.uniform_(-bound, bound, generator=g)
            if module.bias is not None:
                module.bias.data.uniform_(-bound, bound, generator=g)
    if hasattr(model, "bias"):
        with torch.no_grad():
            model.bias.zero_()
    return state_hash(model)


def build_composition_model(kind: str, orders: Sequence[int]) -> CompositionModel:
    model = CompositionModel(kind, orders)
    init_blocks(model)
    return model


def build_reader(kind: str, h_dim: int, shared_init: Mapping[str, torch.Tensor] | None = None
                 ) -> Reader:
    model = Reader(kind, h_dim)
    if shared_init is None:
        torch.manual_seed(L.SEED)
        for m in model.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.uniform_(m.bias, -1.0 / math.sqrt(m.in_features),
                                     1.0 / math.sqrt(m.in_features))
        with torch.no_grad():
            model.bias.zero_()
    else:
        model.load_state_dict(dict(shared_init))
    return model


def matched_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
