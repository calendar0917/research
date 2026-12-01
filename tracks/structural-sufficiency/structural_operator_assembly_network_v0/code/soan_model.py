"""SOAN and FLAT: the two prescribed full models.

One parameter class is used for both arms, so the complete initial state dict is
shared exactly.  The only architectural difference is where the four relation
blocks are applied:

* FLAT: blocks 1-4 on the full-graph ordered-pair tensor.
* SOAN: blocks 1-2 on each real rooted radius-2 induced structure (computed once
  per exact type per batch), assembled by real graph position; blocks 3-4 on the
  full-graph ordered-pair tensor.

There is no atom/bond backbone, no attention/softmax/message passing, no local
scalar readout and no second prediction head.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import soan_common as C  # noqa: E402
import soan_data as D  # noqa: E402

PAIR_WIDTH = 96
CONTRACTION_RANK = 48
FFN_HIDDEN = 192
N_BLOCKS = 4
ATOM_EMB = 32
BOND_EMB = 8
DIST_EMB = 16
SHELL_EMB = 8
PAIR_INPUT = 2 * ATOM_EMB + BOND_EMB + DIST_EMB + 1 + 2 * SHELL_EMB
POS_INPUT = DIST_EMB + 1
READER_INPUT = 6 * 2 * PAIR_WIDTH + 6 + 2  # S and M are 96-D, N is scalar
READER_HIDDEN = 192
READER_MID = 128


class PairEncoder(nn.Module):
    """Shared encoder for local structures and full-graph direct pairs."""

    def __init__(self) -> None:
        super().__init__()
        self.atom_emb = nn.Embedding(D.N_ATOM_TYPES, ATOM_EMB)
        self.bond_emb = nn.Embedding(D.N_BOND_EMB, BOND_EMB)
        self.dist_emb = nn.Embedding(D.N_DIST_BUCKETS, DIST_EMB)
        self.shell_emb = nn.Embedding(D.N_SHELL, SHELL_EMB)
        self.mlp = nn.Sequential(
            nn.Linear(PAIR_INPUT, 192),
            nn.SiLU(),
            nn.Linear(192, PAIR_WIDTH),
        )

    def forward(
        self,
        atom1: torch.Tensor,
        atom2: torch.Tensor,
        bond: torch.Tensor,
        dist: torch.Tensor,
        diag: torch.Tensor,
        shell1: torch.Tensor,
        shell2: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat(
            [
                self.atom_emb(atom1),
                self.atom_emb(atom2),
                self.bond_emb(bond),
                self.dist_emb(dist),
                diag.unsqueeze(-1).to(self.atom_emb.weight.dtype),
                self.shell_emb(shell1),
                self.shell_emb(shell2),
            ],
            dim=-1,
        )
        return self.mlp(x)


class RelationBlock(nn.Module):
    """The prescribed ordered-pair relation block (no attention)."""

    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(PAIR_WIDTH)
        self.lin_l = nn.Linear(PAIR_WIDTH, CONTRACTION_RANK)
        self.lin_r = nn.Linear(PAIR_WIDTH, CONTRACTION_RANK)
        self.lin1 = nn.Linear(PAIR_WIDTH + CONTRACTION_RANK, FFN_HIDDEN)
        self.lin2 = nn.Linear(FFN_HIDDEN, PAIR_WIDTH)
        self.act = nn.SiLU()

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid: torch.Tensor | None = None,
        m_real: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, m, m, d]
        z = self.ln(x)
        left = self.act(self.lin_l(z))
        right = self.act(self.lin_r(z))
        b, m, _, rank = left.shape
        if valid is not None:
            # L[i,k,c]: mask the contracted intermediate index k (second axis).
            left = left * valid[:, None, :, None].to(left.dtype)
            # R[k,j,c]: mask the contracted intermediate index k (first axis).
            right = right * valid[:, :, None, None].to(right.dtype)
        lp = left.permute(0, 3, 1, 2).reshape(b * rank, m, m)
        rp = right.permute(0, 3, 1, 2).reshape(b * rank, m, m)
        u = torch.bmm(lp, rp).reshape(b, rank, m, m).permute(0, 2, 3, 1)
        if m_real is None:
            u = u / math.sqrt(float(m))
        else:
            denom = m_real.to(u.dtype).clamp_min(1.0).sqrt()
            u = u / denom.view(b, 1, 1, 1)
        d = self.lin2(self.act(self.lin1(torch.cat([z, u], dim=-1))))
        out = x + 0.5 * d
        if valid is not None:
            pair_valid = valid[:, :, None] & valid[:, None, :]
            out = out * pair_valid.unsqueeze(-1).to(out.dtype)
        return out


class SOANModel(nn.Module):
    """One class, two arms.  ``variant`` selects the block placement only."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        if variant not in ("soan", "flat"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.pair_encoder = PairEncoder()
        self.pos_linear = nn.Linear(POS_INPUT, PAIR_WIDTH)
        self.blocks = nn.ModuleList([RelationBlock() for _ in range(N_BLOCKS)])
        self.reader = nn.Sequential(
            nn.Linear(READER_INPUT, READER_HIDDEN),
            nn.SiLU(),
            nn.Linear(READER_HIDDEN, READER_MID),
            nn.SiLU(),
            nn.Linear(READER_MID, 1),
        )

    # -- pair construction -------------------------------------------------
    def full_pair_state(self, batch: Mapping[str, Any]) -> torch.Tensor:
        atom = batch["atom"]
        b, m = atom.shape
        device = atom.device
        rows = atom[:, :, None].expand(b, m, m)
        cols = atom[:, None, :].expand(b, m, m)
        shell = torch.full((b, m), D.N_SHELL - 1, dtype=torch.long, device=device)
        shell1 = shell[:, :, None].expand(b, m, m)
        shell2 = shell[:, None, :].expand(b, m, m)
        diag = torch.eye(m, dtype=torch.float32, device=device).expand(b, m, m)
        return self.pair_encoder(
            rows,
            cols,
            batch["pair_bond"],
            batch["pair_dist"],
            diag,
            shell1,
            shell2,
        ).reshape(b, m, m, PAIR_WIDTH)

    def positional(self, batch: Mapping[str, Any]) -> torch.Tensor:
        demb = self.pair_encoder.dist_emb(batch["pair_dist"])
        cov = torch.log1p(batch["pair_cov"].to(demb.dtype)).unsqueeze(-1)
        return self.pos_linear(torch.cat([demb, cov], dim=-1))

    def local_operator(self, group: Mapping[str, Any]) -> torch.Tensor:
        atom = group["atom"]
        shell = group["shell"]
        g, s = atom.shape
        device = atom.device
        rows = atom[:, :, None].expand(g, s, s)
        cols = atom[:, None, :].expand(g, s, s)
        shell1 = shell[:, :, None].expand(g, s, s)
        shell2 = shell[:, None, :].expand(g, s, s)
        diag = torch.eye(s, dtype=torch.float32, device=device).expand(g, s, s)
        x = self.pair_encoder(
            rows,
            cols,
            group["bond"],
            group["dist"],
            diag,
            shell1,
            shell2,
        ).reshape(g, s, s, PAIR_WIDTH)
        x = self.blocks[0](x)
        x = self.blocks[1](x)
        return x.reshape(g * s * s, PAIR_WIDTH)

    def assemble(
        self, kcat: torch.Tensor, batch: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter local ordered pairs to true graph positions (no dense P_s)."""
        b, m = batch["atom"].shape
        device = kcat.device
        sizes = batch["inst_size"].to(torch.long)
        counts = sizes * sizes
        total = int(counts.sum().item())
        if total == 0:
            return (
                torch.zeros(b * m * m, PAIR_WIDTH, device=device, dtype=kcat.dtype),
                torch.zeros(b * m * m, device=device, dtype=torch.float32),
            )
        p = torch.arange(total, device=device, dtype=torch.long)
        cum = torch.cumsum(counts, 0)
        off = cum - counts
        ii = torch.searchsorted(cum, p, right=True)
        local = p - off[ii]
        i = torch.div(local, sizes[ii], rounding_mode="floor")
        j = local - i * sizes[ii]
        slot = batch["inst_type_slot"][ii]
        src = batch["type_base"][slot] + i * batch["type_stride"][slot] + j
        start = batch["inst_node_ptr"][ii]
        node_i = batch["inst_nodes"][start + i].to(torch.long)
        node_j = batch["inst_nodes"][start + j].to(torch.long)
        mol = batch["inst_mol_slot"][ii].to(torch.long)
        dest = mol * (m * m) + node_i * m + node_j
        vals = kcat[src]
        a_flat = torch.zeros(
            b * m * m, PAIR_WIDTH, device=device, dtype=kcat.dtype
        ).index_add(0, dest, vals)
        c_flat = torch.zeros(b * m * m, device=device, dtype=torch.float32)
        c_flat.index_add_(0, dest, torch.ones(total, device=device, dtype=torch.float32))
        return a_flat, c_flat

    # -- readout -----------------------------------------------------------
    def readout_features(
        self,
        x: torch.Tensor,
        batch: Mapping[str, Any],
        a_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, m, _, d = x.shape
        pair_valid = batch["pair_valid"]
        pd = batch["pair_dist"]
        masks = torch.stack(
            [
                pd == 0,
                pd == 1,
                pd == 2,
                (pd >= 3) & (pd <= 4),
                (pd >= 5) & (pd <= 9),
                pd == 10,
            ],
            dim=1,
        ) & pair_valid[:, None, :, :]
        xv = x * pair_valid.unsqueeze(-1).to(x.dtype)
        sums, sqs = [], []
        for g in range(D.N_GROUPS):
            mask = masks[:, g]
            mf = mask.unsqueeze(-1).to(x.dtype)
            sums.append((xv * mf).sum(dim=(1, 2)))
            sqs.append((xv * xv * mf).sum(dim=(1, 2)))
        sums = torch.stack(sums, dim=1)  # [B,6,96]
        sqs = torch.stack(sqs, dim=1)
        counts = masks.sum(dim=(2, 3)).to(x.dtype)  # [B,6]
        ar = a_r.to(x.dtype).view(1, D.N_GROUPS, 1)
        s = sums / ar
        mom = sqs / ar
        nonempty = (counts > 0).unsqueeze(-1)
        s = s * nonempty.to(s.dtype)
        mom = mom * nonempty.to(mom.dtype)
        ncount = torch.log1p(counts) * (counts > 0).to(counts.dtype)
        feats = torch.cat(
            [
                s.flatten(1),
                mom.flatten(1),
                ncount,
                torch.log1p(batch["n_atoms"].to(x.dtype)).unsqueeze(-1),
                torch.log1p(batch["n_bonds"].to(x.dtype)).unsqueeze(-1),
            ],
            dim=1,
        )
        return feats, counts

    # -- forward -----------------------------------------------------------
    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        return_aux: bool = False,
    ):
        b_pair = self.full_pair_state(batch)
        pos = self.positional(batch)
        pair_valid = batch["pair_valid"]
        valid_node = batch["valid_node"]
        b, m = batch["atom"].shape
        aux: dict[str, Any] = {"B_pair": b_pair, "PE": pos}
        if self.variant == "flat":
            x = b_pair + pos
            x = x * pair_valid.unsqueeze(-1).to(x.dtype)
            for blk in self.blocks:
                x = blk(x, valid=valid_node, m_real=batch["n_atoms"])
            aux["X0"] = x
            aux["A"] = None
            aux["C"] = None
        else:
            kcat = torch.cat(
                [self.local_operator(g) for g in batch["local_groups"]], dim=0
            )
            a_flat, c_flat = self.assemble(kcat, batch)
            a = a_flat.view(b, m, m, PAIR_WIDTH)
            cov = c_flat.view(b, m, m)
            covered = cov > 0
            a_mean = a / cov.clamp_min(1.0).unsqueeze(-1).to(a.dtype)
            x0 = torch.where(covered.unsqueeze(-1), a_mean, b_pair)
            x0 = x0 + pos
            x0 = x0 * pair_valid.unsqueeze(-1).to(x0.dtype)
            x = self.blocks[2](x0, valid=valid_node, m_real=batch["n_atoms"])
            x = self.blocks[3](x, valid=valid_node, m_real=batch["n_atoms"])
            aux["X0"] = x0
            aux["A"] = a
            aux["C"] = cov
            aux["Kcat"] = kcat
        feats, counts = self.readout_features(x, batch, batch["a_r"])
        pred = self.reader(feats).reshape(-1)
        aux["X_final"] = x
        aux["readout_features"] = feats
        aux["group_counts_model"] = counts
        if return_aux:
            return pred, aux
        return pred


def parameter_audit(model: SOANModel) -> dict:
    total = sum(p.numel() for p in model.parameters())
    parts = {}
    for name, mod in model.named_children():
        parts[name] = sum(p.numel() for p in mod.parameters())
    shell_rows_used = 4 if model.variant == "soan" else 1
    shell_total = int(model.pair_encoder.shell_emb.weight.numel())
    shell_used = shell_rows_used * SHELL_EMB
    shell_unused = shell_total - shell_used
    return {
        "variant": model.variant,
        "parameters": int(total),
        "parts": {k: int(v) for k, v in parts.items()},
        "shell_embedding_parameters_total": int(shell_total),
        "shell_embedding_rows_used": int(shell_rows_used),
        "shell_embedding_parameters_used": int(shell_used),
        "shell_embedding_parameters_unused": int(shell_unused),
        "effective_parameters": int(total - shell_unused),
        "note": (
            "FLAT has the same state dict. Its full-graph encoder uses only shell "
            "index 3 (no-root), so shell rows 0..2 (24 parameters) are present but "
            "receive no gradient and are reported as ineffective, not as capacity."
        ),
    }


def build_model(
    variant: str, *, seed: int = 0, device=None, init_state: Mapping[str, Any] | None = None
) -> SOANModel:
    """Seed is set before construction; an optional frozen state is loaded strictly."""
    C.set_seed(int(seed))
    model = SOANModel(variant)
    if init_state is not None:
        missing, unexpected = model.load_state_dict(init_state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"state dict mismatch: {missing} {unexpected}")
    if device is not None:
        model.to(device)
    return model
