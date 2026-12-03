"""New-structure program C_H, its five adaptation arms, and permutation-invariant binding.

The adapter is a *new five-node structural program* that reads the frozen
program slots of H and writes into the ``B_v`` computational slot.  It is not a
property-residual head: its final layer is zero-initialised only to make the
insertion an identity at step zero (section 6.5).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rspl_common as C
import rspl_data as D
import rspl_model as M
import rspl_programs as P


# ---------------------------------------------------------------------------
# C_H
# ---------------------------------------------------------------------------


class StructuralAdapter(nn.Module):
    """C_H: 23 shared 64->8 projections, 184->32->40, per-position 8->64."""

    def __init__(self, seed: int = C.SEED) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.proj = nn.Linear(C.D, C.C_SHARED_OUT)
        self.c = nn.Sequential(
            nn.Linear(C.C_FLAT, C.C_HIDDEN), nn.SiLU(),
            nn.Linear(C.C_HIDDEN, C.C_OUT),
        )
        self.out = nn.Linear(C.C_SHARED_OUT, C.D)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (K, 23, 64) -> (K, 5, 64)
        t = F.silu(self.proj(x))
        flat = t.reshape(x.shape[0], C.C_FLAT)
        r = self.c(flat).reshape(x.shape[0], 5, C.C_SHARED_OUT)
        return self.out(r)

    def trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


# ---------------------------------------------------------------------------
# H-internal program calls (template level; identical for every occurrence)
# ---------------------------------------------------------------------------


@dataclass
class InternalCalls:
    """Position-level bindings entirely inside H (no H-external variable is read)."""

    template: str
    candidate: str
    base_edges: tuple[tuple[int, int], ...]       # (u,v) in fixed base order (8 entries)
    w_edges: np.ndarray                            # (nW, 2) indices into base_edges
    w_anchor: np.ndarray                           # (nW,) position
    b_w: np.ndarray                                # (nB,) index into internal W calls
    b_extra: np.ndarray                            # (nB,) index into base_edges
    b_anchor: np.ndarray                           # (nB,) position
    in_idx: np.ndarray                             # (5, maxdeg) base-edge indices (padded)
    in_mask: np.ndarray                            # (5, maxdeg)
    out_idx: np.ndarray
    out_mask: np.ndarray

    def report(self) -> dict[str, Any]:
        return {
            "template": self.template,
            "candidate": self.candidate,
            "base_edges": [list(e) for e in self.base_edges],
            "n_internal_W_calls": int(self.w_edges.shape[0]),
            "n_internal_B_calls": int(self.b_w.shape[0]),
            "internal_W_bindings": [
                {"i": int(i), "j": int(j), "k": int(k),
                 "P_edges": [list(self.base_edges[self.w_edges[r, 0]]), list(self.base_edges[self.w_edges[r, 1]])]}
                for r, (i, j, k) in enumerate(self._w_triples())
            ],
            "internal_B_bindings": [
                {"i": int(i), "j": int(j), "k": int(k), "l": int(ell),
                 "W_call": int(self.b_w[r]),
                 "extra_P_edge": list(self.base_edges[self.b_extra[r]])}
                for r, (i, j, k, ell) in enumerate(self._b_quads())
            ],
        }

    def _w_triples(self) -> list[tuple[int, int, int]]:
        adj = _template_adj(self.template)
        out = []
        for j in range(5):
            for i in range(5):
                for k in range(5):
                    if len({i, j, k}) == 3 and adj[i, j] and adj[j, k]:
                        out.append((i, j, k))
        return out

    def _b_quads(self) -> list[tuple[int, int, int, int]]:
        adj = _template_adj(self.template)
        out = []
        if self.candidate == "K-WW":
            return [(i, j, k, -1) for (i, j, k) in self._w_triples()]
        for i, j, k, ell in itertools.permutations(range(5), 4):
            if self.candidate == "K-WL" and adj[i, j] and adj[j, k] and adj[k, ell]:
                out.append((i, j, k, ell))
            elif self.candidate == "K-WF" and adj[i, j] and adj[j, k] and adj[j, ell]:
                out.append((i, j, k, ell))
        return out


def _template_adj(template: str) -> np.ndarray:
    adj = np.zeros((5, 5), bool)
    for a, b in C.TEMPLATES[template]:
        adj[a, b] = adj[b, a] = True
    return adj


def build_internal_calls(template: str, candidate: str) -> InternalCalls:
    base_edges: list[tuple[int, int]] = []
    base_lookup: dict[tuple[int, int], int] = {}
    for a, b in C.TEMPLATES[template]:
        base_lookup[(a, b)] = len(base_edges)
        base_edges.append((a, b))
        base_lookup[(b, a)] = len(base_edges)
        base_edges.append((b, a))
    adj = _template_adj(template)

    w_triples: list[tuple[int, int, int]] = []
    for j in range(5):
        for i in range(5):
            for k in range(5):
                if len({i, j, k}) == 3 and adj[i, j] and adj[j, k]:
                    w_triples.append((i, j, k))
    w_index = {t: r for r, t in enumerate(w_triples)}
    w_edges = np.asarray([[base_lookup[(i, j)], base_lookup[(j, k)]] for i, j, k in w_triples], dtype=np.int64)
    w_anchor = np.asarray([j for _, j, _ in w_triples], dtype=np.int64)

    b_quads: list[tuple[int, int, int, int]] = []
    b_w: list[int] = []
    b_extra: list[int] = []
    b_anchor: list[int] = []
    if candidate == "K-WW":
        for i, j, k in w_triples:
            b_quads.append((i, j, k, -1))
            b_w.append(w_index[(i, j, k)])
            b_extra.append(base_lookup[(i, j)])
            b_anchor.append(j)
    else:
        for i, j, k, ell in itertools.permutations(range(5), 4):
            if candidate == "K-WL":
                ok = adj[i, j] and adj[j, k] and adj[k, ell]
                extra = (k, ell)
            else:
                ok = adj[i, j] and adj[j, k] and adj[j, ell]
                extra = (j, ell)
            if not ok:
                continue
            b_quads.append((i, j, k, ell))
            b_w.append(w_index[(i, j, k)])
            b_extra.append(base_lookup[extra])
            b_anchor.append(j)

    max_deg = max(1, max(int(adj[r].sum()) for r in range(5)))
    in_idx = np.zeros((5, max_deg), dtype=np.int64)
    in_mask = np.zeros((5, max_deg), dtype=np.float32)
    out_idx = np.zeros((5, max_deg), dtype=np.int64)
    out_mask = np.zeros((5, max_deg), dtype=np.float32)
    for r in range(5):
        inc = [base_lookup[(u, r)] for u in range(5) if adj[u, r]]
        outg = [base_lookup[(r, u)] for u in range(5) if adj[r, u]]
        for pos, idx in enumerate(inc):
            in_idx[r, pos] = idx
            in_mask[r, pos] = 1.0
        for pos, idx in enumerate(outg):
            out_idx[r, pos] = idx
            out_mask[r, pos] = 1.0
    return InternalCalls(
        template=template,
        candidate=candidate,
        base_edges=tuple(base_edges),
        w_edges=w_edges,
        w_anchor=w_anchor,
        b_w=np.asarray(b_w, dtype=np.int64),
        b_extra=np.asarray(b_extra, dtype=np.int64),
        b_anchor=np.asarray(b_anchor, dtype=np.int64),
        in_idx=in_idx, in_mask=in_mask, out_idx=out_idx, out_mask=out_mask,
    )


# ---------------------------------------------------------------------------
# family view: graphs + occurrences + absolute gathers into one batch
# ---------------------------------------------------------------------------


class FamilyView:
    """A set of graphs (support or query) and their target-H occurrences."""

    def __init__(self, graphs: Sequence[D.Graph], candidate: str, template: str,
                 atom_dims: Sequence[int], bond_dims: Sequence[int], device: Any = None,
                 row_ids: Sequence[int] | None = None, key: Sequence[int] | None = None) -> None:
        self.graphs = list(graphs)
        self.candidate = candidate
        self.template = template
        self.key = None if key is None else tuple(int(x) for x in key)
        self.device = device
        self.row_ids = list(row_ids) if row_ids is not None else None
        self.bindings = [D.build_bindings(g, candidate) for g in self.graphs]
        self.batch = D.build_batch(self.graphs, self.bindings, atom_dims, bond_dims, device=device)
        self.calls = build_internal_calls(template, candidate)
        self.node_offsets = np.concatenate([[0], np.cumsum([g.n for g in self.graphs])]).astype(np.int64)
        self.edge_offsets = np.concatenate([[0], np.cumsum([2 * g.m for g in self.graphs])]).astype(np.int64)
        self.occurrences = [
            [occ for occ in P.enumerate_template(g, template) if self.key is None or occ.key == self.key]
            for g in self.graphs
        ]
        self._build_gathers()

    def _build_gathers(self) -> None:
        a_rows: list[np.ndarray] = []
        p_rows: list[np.ndarray] = []
        out_rows: list[np.ndarray] = []
        occ_rows: list[int] = []
        map_rows: list[int] = []
        for gi, (g, occs) in enumerate(zip(self.graphs, self.occurrences)):
            for oi, occ in enumerate(occs):
                for mi, mapping in enumerate(occ.mappings):
                    a_rows.append(self.node_offsets[gi] + np.asarray(mapping, dtype=np.int64))
                    p_abs = []
                    for u, v in self.calls.base_edges:
                        eid = int(g.edge_index[mapping[u], mapping[v]])
                        if eid < 0:
                            raise RuntimeError(f"graph {gi}: H-internal edge {(u, v)} missing after mapping")
                        p_abs.append(self.edge_offsets[gi] + eid)
                    p_rows.append(np.asarray(p_abs, dtype=np.int64))
                    out_rows.append(self.node_offsets[gi] + np.asarray(mapping, dtype=np.int64))
                    occ_rows.append(oi)
                    map_rows.append(mi)
        self.a_abs = torch.as_tensor(np.asarray(a_rows, dtype=np.int64).reshape(-1, 5), dtype=torch.long,
                                     device=self.device)
        self.p_abs = torch.as_tensor(np.asarray(p_rows, dtype=np.int64).reshape(-1, 8), dtype=torch.long,
                                     device=self.device)
        self.out_abs = torch.as_tensor(np.asarray(out_rows, dtype=np.int64).reshape(-1, 5), dtype=torch.long,
                                       device=self.device)
        self.occ_index = np.asarray(occ_rows, dtype=np.int64)
        self.map_index = np.asarray(map_rows, dtype=np.int64)

    # -- cached frozen source state ----------------------------------------
    def source_state(self, model: M.ProgramModel) -> dict[str, Any]:
        model.eval()
        with torch.no_grad():
            state = model.encode(self.batch)
        if not hasattr(self, "_state"):
            self._state = state
        return self._state

    def n_entries(self) -> int:
        return int(self.a_abs.shape[0])

    def n_occurrences(self) -> int:
        return int(sum(len(o) for o in self.occurrences))

    def report(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "template": self.template,
            "key": None if self.key is None else list(self.key),
            "graphs": len(self.graphs),
            "nodes": int(sum(g.n for g in self.graphs)),
            "occurrences": int(self.n_occurrences()),
            "mapping_entries": int(self.n_entries()),
            "occurrence_counts_per_graph": [len(o) for o in self.occurrences],
            "internal_calls": self.calls.report(),
            "bindings": [b.report() for b in self.bindings],
        }


# ---------------------------------------------------------------------------
# adapter inputs for the five arms
# ---------------------------------------------------------------------------


def _segment_mean(values: torch.Tensor, anchors: torch.Tensor, n: int) -> torch.Tensor:
    """values (K,N,64) -> (K,n,64) mean per anchor position (zero when empty)."""
    k, _, d = values.shape
    out = values.new_zeros((k, n, d))
    if anchors.numel():
        out.index_add_(1, anchors, values)
        counts = values.new_zeros((k, n)).index_add_(
            1, anchors, torch.ones((k, anchors.numel()), device=values.device, dtype=values.dtype)
        )
        out = out / counts.clamp(min=1.0).unsqueeze(-1)
    return out


def _mean_or_zero(values: torch.Tensor) -> torch.Tensor:
    if values.shape[1] == 0:
        return values.new_zeros((values.shape[0], values.shape[2]))
    return values.mean(dim=1)


def build_slots(view: FamilyView, state: Mapping[str, Any], method: str,
                w_module: nn.Module | None = None, b_module: nn.Module | None = None,
                model: M.ProgramModel | None = None) -> torch.Tensor:
    """(K, 23, 64) adapter input in the frozen slot order."""
    if method not in C.METHODS:
        raise ValueError(f"unknown adaptation method {method!r}")
    p = state["p"][view.p_abs]              # (K,8,64)
    a = state["a"][view.a_abs]              # (K,5,64)
    k = p.shape[0]
    base = torch.cat([a, p], dim=1)         # (K,13,64) fixed base order
    if method == "REP":
        a_v = state["a_v"][view.out_abs]     # (K,5,64)
        b_v = state["b_v"][view.out_abs]
        adv = torch.stack([a_v, b_v], dim=2).reshape(k, 10, C.D)
        return torch.cat([base, adv], dim=1)

    if method == "DIRECT":
        calls = view.calls
        pv = p
        in_idx = torch.as_tensor(calls.in_idx, device=p.device)
        in_mask = torch.as_tensor(calls.in_mask, device=p.device)
        out_idx = torch.as_tensor(calls.out_idx, device=p.device)
        out_mask = torch.as_tensor(calls.out_mask, device=p.device)
        incoming = (pv[:, in_idx] * in_mask[None, :, :, None]).sum(dim=2) / in_mask.sum(dim=1).clamp(min=1)[None, :, None]
        outgoing = (pv[:, out_idx] * out_mask[None, :, :, None]).sum(dim=2) / out_mask.sum(dim=1).clamp(min=1)[None, :, None]
        adv = torch.stack([incoming, outgoing], dim=2).reshape(k, 10, C.D)
        return torch.cat([base, adv], dim=1)

    w_module = model.w if w_module is None else w_module
    b_module = model.b if b_module is None else b_module
    calls = view.calls
    w_edges = torch.as_tensor(calls.w_edges, device=p.device)
    w_anchor = torch.as_tensor(calls.w_anchor, device=p.device)
    b_extra = torch.as_tensor(calls.b_extra, device=p.device)
    b_anchor = torch.as_tensor(calls.b_anchor, device=p.device)
    b_w = torch.as_tensor(calls.b_w, device=p.device)
    w_calls = w_module(torch.cat([p[:, w_edges[:, 0]], p[:, w_edges[:, 1]]], dim=-1))
    b_calls = b_module(torch.cat([w_calls[:, b_w], p[:, b_extra]], dim=-1))
    if method == "UNBOUND":
        wa = _mean_or_zero(w_calls).unsqueeze(1).expand(-1, 5, -1)
        ba = _mean_or_zero(b_calls).unsqueeze(1).expand(-1, 5, -1)
    else:  # REUSE / FRESH
        wa = _segment_mean(w_calls, w_anchor, 5)
        ba = _segment_mean(b_calls, b_anchor, 5)
    adv = torch.cat([wa, ba], dim=1)
    return torch.cat([base, adv], dim=1)


def adapter_delta(view: FamilyView, adapter: StructuralAdapter, slots: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant scatter of C_H outputs to real graph nodes."""
    out = adapter(slots)                     # (K,5,64)
    n_total = int(view.batch["x"].shape[0])
    delta = out.new_zeros((n_total, C.D))
    n_entries = int(view.out_abs.shape[0])
    nodes = view.out_abs.reshape(-1)
    if n_entries:
        delta.index_add_(0, nodes, out.reshape(-1, C.D))
        counts = out.new_zeros(n_total).index_add_(
            0, nodes, torch.ones(nodes.numel(), device=out.device, dtype=out.dtype)
        )
        delta = delta / counts.clamp(min=1.0).unsqueeze(-1)
    return delta


def predict_view(model: M.ProgramModel, view: FamilyView, adapter: StructuralAdapter | None = None,
                 method: str = "REUSE", fresh: M.FreshProgram | None = None) -> np.ndarray:
    """Source-prediction-scale output for the view's graphs (raw units handled by caller)."""
    model.eval()
    state = view.source_state(model)
    with torch.no_grad():
        delta = None
        if adapter is not None:
            w_module = fresh.w if fresh is not None else model.w
            b_module = fresh.b if fresh is not None else model.b
            slots = build_slots(view, state, method, w_module=w_module, b_module=b_module, model=model)
            delta = adapter_delta(view, adapter, slots)
        else:
            method = "ZERO"
        pred = model.head(view.batch, state, delta)
    return pred.detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# trainable set
# ---------------------------------------------------------------------------


@dataclass
class Adaptation:
    method: str
    adapter: StructuralAdapter
    fresh: M.FreshProgram | None = None
    seed: int = C.SEED

    def trainable_parameters(self) -> int:
        n = self.adapter.trainable_parameters()
        if self.fresh is not None:
            n += self.fresh.trainable_parameters()
        return int(n)

    def modules(self) -> list[nn.Module]:
        out: list[nn.Module] = [self.adapter]
        if self.fresh is not None:
            out.append(self.fresh)
        return out

    def parameters(self):
        for module in self.modules():
            yield from module.parameters()


def build_adaptation(method: str, device: Any = None, seed: int = C.SEED) -> Adaptation:
    adapter = StructuralAdapter(seed=seed)
    fresh = M.FreshProgram(seed=seed) if method == "FRESH" else None
    if device is not None:
        adapter = adapter.to(device)
        if fresh is not None:
            fresh = fresh.to(device)
    return Adaptation(method=method, adapter=adapter, fresh=fresh, seed=seed)


def freeze_source(model: nn.Module) -> None:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for buffer in model.buffers():
        buffer.requires_grad_(False)
