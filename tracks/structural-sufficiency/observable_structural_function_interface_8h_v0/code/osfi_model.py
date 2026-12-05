"""Models for the fixed observable-function interface experiments.

Every arm shares the same ``ENC`` (``osfi_graph.Enc``) and the same parameter
initialisation rule.  The four prediction families are

``full``    ``MLP(ENC(G))``
``dense``   ``MLP([ENC(C), ENC(S)])`` with a shared scalar fallback readout
``free``    ``b(C) + a(S) + w(S)^T psi(q(C))`` with every coefficient free
``anchor``  the same, but the reference structures carry exact hard coefficients
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import osfi_graph as G


def psi_dim(k: int, space: str) -> int:
    if space == "linear":
        return int(k)
    if space == "quadratic":
        return int(k + k * (k + 1) // 2)
    raise ValueError(space)


def psi(q: torch.Tensor, space: str) -> torch.Tensor:
    """The only two admissible observable-function spaces (protocol 9.1/9.2)."""
    if space == "linear":
        return q
    k = q.shape[-1]
    iu = torch.triu_indices(k, k, offset=0, device=q.device)
    outer = q[:, iu[0]] * q[:, iu[1]]
    return torch.cat([q, outer], dim=-1)


class ScalarHead(nn.Module):
    def __init__(self, d_in: int, d: int = 96):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class VectorHead(nn.Module):
    def __init__(self, d_in: int, d_out: int, d: int = 96):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d_out))

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------- batching
def stack_graphs(graphs: Sequence[dict], spec: G.FeatSpec, device, roots=None) -> G.GraphBatch:
    return G.build_batch(graphs, spec, device, roots=roots)


def sample_graphs(samples: Sequence[dict], arm: str) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Flatten a batch of samples into graph instances.

    Returns ``graphs``, ``slot0`` (index of the C/full graph per sample) and
    ``slot1`` (index of the S graph per sample, ``-1`` when the molecule has no
    legal cut and must use the shared fallback readout).
    """
    graphs: list[dict] = []
    slot0 = np.zeros(len(samples), dtype=np.int64)
    slot1 = np.full(len(samples), -1, dtype=np.int64)
    for i, s in enumerate(samples):
        if arm == "full" or s.get("C") is None:
            slot0[i] = len(graphs)
            graphs.append(s["full"])
        else:
            slot0[i] = len(graphs)
            graphs.append(s["C"])
            slot1[i] = len(graphs)
            graphs.append(s["S"])
    return graphs, slot0, slot1


# ------------------------------------------------------------------------ arms
class FullModel(nn.Module):
    kind = "full"

    def __init__(self, spec: G.FeatSpec, d: int = 96):
        super().__init__()
        self.spec = spec
        self.enc = G.Enc(spec, d)
        self.head = ScalarHead(d, d)

    def pool(self, batch: G.GraphBatch, mode: str = "bind", stats=None):
        return self.enc(batch, mode=mode, mixing_stats=stats)

    def predict(self, out: torch.Tensor, slot0, slot1, ref_index=None):
        return self.head(out[slot0])

    def parameter_groups(self) -> dict[str, int]:
        return {"enc": G.count_params(self.enc), "head": G.count_params(self.head)}


class DenseModel(nn.Module):
    kind = "dense"

    def __init__(self, spec: G.FeatSpec, d: int = 96):
        super().__init__()
        self.spec = spec
        self.enc = G.Enc(spec, d)
        self.head = ScalarHead(2 * d, d)
        self.fallback = nn.Linear(d, 1)          # shared scalar fallback readout

    def pool(self, batch: G.GraphBatch, mode: str = "bind", stats=None):
        return self.enc(batch, mode=mode, mixing_stats=stats)

    def predict(self, out: torch.Tensor, slot0, slot1, ref_index=None):
        c = out[slot0]
        has_cut = slot1 >= 0
        pred = self.fallback(c).squeeze(-1)
        if bool(has_cut.any()):
            s = out[slot1[has_cut]]
            pred = pred.clone()
            pred[has_cut] = self.head(torch.cat([c[has_cut], s], dim=-1))
        return pred

    def parameter_groups(self) -> dict[str, int]:
        return {"enc": G.count_params(self.enc), "head": G.count_params(self.head),
                "fallback": G.count_params(self.fallback)}


class FunctionModel(nn.Module):
    """``f(C,S) = b(C) + a(S) + w(S)^T psi(q(C))``.

    ``anchor=True`` pins the reference structures exactly (protocol 10.2):
    ``A0 -> (a=0, w=0)`` and ``Aj -> (a=0, w=e_j)``.  ``anchor=False`` is the
    matched FREE arm whose coefficients are all predicted.
    """

    kind = "function"

    def __init__(self, spec: G.FeatSpec, k_ref: int, space: str, anchor: bool,
                 ref_ids: Sequence[int], ref_channel: dict[int, int], d: int = 96):
        super().__init__()
        self.spec = spec
        self.k_ref = int(k_ref)             # K in the protocol (references-1)
        self.space = space
        self.anchor = bool(anchor)
        self.dim_psi = psi_dim(self.k_ref, space)
        self.d = d
        self.enc = G.Enc(spec, d)
        self.head_c = VectorHead(d, self.k_ref + 1, d)
        self.head_s = VectorHead(d, self.dim_psi + 1, d)
        self.fallback = nn.Linear(d, 1)
        self.register_buffer("ref_table", torch.zeros(0, self.dim_psi), persistent=False)
        ref_rows = []
        for sid in ref_ids:
            ch = int(ref_channel[sid])
            row = torch.zeros(self.dim_psi)
            if ch > 0:
                row[ch - 1] = 1.0           # first K psi entries are the linear terms
            ref_rows.append(row)
        self.register_buffer("anchor_rows",
                             torch.stack(ref_rows) if ref_rows else torch.zeros(0, self.dim_psi),
                             persistent=False)
        self.ref_ids = list(int(s) for s in ref_ids)

    def pool(self, batch: G.GraphBatch, mode: str = "bind", stats=None):
        return self.enc(batch, mode=mode, mixing_stats=stats)

    def predict(self, out: torch.Tensor, slot0, slot1, ref_index: torch.Tensor | None) -> dict[str, torch.Tensor]:
        c = out[slot0]
        has_cut = slot1 >= 0
        bq = self.head_c(c)
        b, q = bq[:, 0], bq[:, 1:]
        n = c.shape[0]
        dim = self.dim_psi
        pred = self.fallback(c).squeeze(-1)
        a = torch.zeros(n, device=c.device, dtype=c.dtype)
        w = torch.zeros(n, dim, device=c.device, dtype=c.dtype)
        if bool(has_cut.any()):
            s = out[slot1[has_cut]]
            aw = self.head_s(s)
            a = a.clone()
            w = w.clone()
            a[has_cut] = aw[:, 0]
            w[has_cut] = aw[:, 1:]
            if self.anchor and ref_index is not None:
                idx = ref_index[has_cut]
                is_ref = idx >= 0
                if bool(is_ref.any()):
                    rows = self.anchor_rows[idx[is_ref].long()].to(c.dtype)
                    a_sel = a[has_cut].clone()
                    w_sel = w[has_cut].clone()
                    a_sel[is_ref] = 0.0
                    w_sel[is_ref] = rows
                    a[has_cut] = a_sel
                    w[has_cut] = w_sel
            contrib = (w[has_cut] * psi(q[has_cut], self.space)).sum(-1)
            pred = pred.clone()
            pred[has_cut] = b[has_cut] + a[has_cut] + contrib
        return {"pred": pred, "b": b, "q": q, "a": a, "w": w, "has_cut": has_cut}

    def parameter_groups(self) -> dict[str, int]:
        return {"enc": G.count_params(self.enc), "head_c": G.count_params(self.head_c),
                "head_s": G.count_params(self.head_s), "fallback": G.count_params(self.fallback)}


def build_model(arm: str, spec: G.FeatSpec, **kw) -> nn.Module:
    if arm in ("full", "P-FULL", "FULL"):
        return FullModel(spec, kw.get("d", 96))
    if arm in ("dense", "CUT-DENSE", "P-DENSE-BIND", "DENSE"):
        return DenseModel(spec, kw.get("d", 96))
    anchor = arm in ("P-ANCHOR-BIND", "P-ANCHOR-MEAN", "CUT-ANCHOR-BIND", "anchor")
    return FunctionModel(spec, kw["k_ref"], kw["space"], anchor, kw["ref_ids"],
                         kw.get("ref_channel", {}), kw.get("d", 96))
