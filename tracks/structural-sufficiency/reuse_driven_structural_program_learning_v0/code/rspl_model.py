"""Neural program library (section 2-4) and the single graph-level property head.

Three candidate libraries share every module and every parameter count; only
the second-level binding/expression differs.  No structural-type embedding, no
node-index embedding, no unified ego radius, no GNN message passing.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

import rspl_common as C
import rspl_programs as P


def mlp(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, out_dim)]
    if dropout:
        layers.insert(3, nn.Dropout(dropout))
    return nn.Sequential(*layers)


def scatter_mean(values: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = values.new_zeros((n, values.shape[1]))
    if index.numel():
        out.index_add_(0, index, values)
        counts = torch.zeros(n, device=values.device, dtype=values.dtype).index_add_(
            0, index, torch.ones(index.numel(), device=values.device, dtype=values.dtype)
        )
        out = out / counts.clamp(min=1.0).unsqueeze(-1)
    return out


def scatter_count(index: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, device=index.device, dtype=torch.float32)
    if index.numel():
        out.index_add_(0, index, torch.ones(index.numel(), device=index.device, dtype=torch.float32))
    return out


class ProgramModel(nn.Module):
    """A candidate structural-program library plus the shared node/graph computation."""

    def __init__(self, atom_dim: int, bond_dim: int, candidate: str, flat: bool = False) -> None:
        super().__init__()
        if candidate not in C.CANDIDATES:
            raise ValueError(f"unknown candidate {candidate!r}")
        self.candidate = candidate
        self.flat = bool(flat)
        self.flat_k = 2 if candidate == "K-WW" else 3
        self.atom_dim = int(atom_dim)
        self.bond_dim = int(bond_dim)
        self.atom = mlp(atom_dim, C.ATOM_HIDDEN, C.D)
        self.edge = mlp(C.D + C.D + bond_dim, C.EDGE_HIDDEN, C.D)
        self.w = mlp(2 * C.D, C.W_HIDDEN, C.D)
        if self.flat:
            hidden = C.W_HIDDEN if self.flat_k == 2 else 96
            self.b = mlp(self.flat_k * C.D, hidden, C.D)
        else:
            self.b = mlp(2 * C.D, C.B_HIDDEN, C.D)
        self.node = mlp(C.NODE_IN, C.NODE_HIDDEN, C.NODE_OUT)
        self.node_norm = nn.LayerNorm(C.NODE_OUT)
        self.q = nn.Linear(C.NODE_OUT, C.ATTN_HEADS * C.ATTN_HEAD_DIM)
        self.k = nn.Linear(C.NODE_OUT, C.ATTN_HEADS * C.ATTN_HEAD_DIM)
        self.v = nn.Linear(C.NODE_OUT, C.ATTN_HEADS * C.ATTN_HEAD_DIM)
        self.out = nn.Linear(C.ATTN_HEADS * C.ATTN_HEAD_DIM, C.NODE_OUT)
        self.dist_bias = nn.Parameter(torch.zeros(C.ATTN_HEADS, C.N_DIST_BUCKETS))
        self.graph = nn.Sequential(
            nn.Linear(C.GRAPH_IN, C.GRAPH_HIDDEN1), nn.SiLU(), nn.Dropout(C.DROPOUT),
            nn.Linear(C.GRAPH_HIDDEN1, C.GRAPH_HIDDEN2), nn.SiLU(), nn.Dropout(C.DROPOUT),
            nn.Linear(C.GRAPH_HIDDEN2, 1),
        )

    # -- program execution --------------------------------------------------
    def encode(self, batch: Mapping[str, Any],
               w_module: nn.Module | None = None,
               b_module: nn.Module | None = None) -> dict[str, Any]:
        """Execute the candidate library on the batch and reduce it to node states."""
        w_module = self.w if w_module is None else w_module
        b_module = self.b if b_module is None else b_module
        x = batch["x"]
        a = self.atom(x)
        src, dst = batch["src"], batch["dst"]
        p = self.edge(torch.cat([a[src], a[dst], batch["edge_feat"]], dim=-1))
        n_total = batch["n_total"]
        e_v = scatter_mean(p, dst, n_total)
        n_e = scatter_count(dst, n_total)
        w_input = torch.cat([p[batch["w_edge_ij"]], p[batch["w_edge_jk"]]], dim=-1)
        wv = w_module(w_input)
        w_anchor = batch["w_nodes"][:, 1]
        a_v = scatter_mean(wv, w_anchor, n_total)
        n_a = scatter_count(w_anchor, n_total)
        if self.flat:
            edges = batch["b_edges"]
            b_input = torch.cat([p[edges[:, j]] for j in range(self.flat_k)], dim=-1)
            bv = b_module(b_input)
        else:
            b_input = torch.cat([wv[batch["b_w"]], p[batch["b_extra_edge"]]], dim=-1)
            bv = b_module(b_input)
        b_anchor = batch["b_anchor"]
        b_v = scatter_mean(bv, b_anchor, n_total)
        n_b = scatter_count(b_anchor, n_total)
        return {
            "a": a, "p": p, "e_v": e_v, "a_v": a_v, "b_v": b_v,
            "n_e": n_e, "n_a": n_a, "n_b": n_b,
            "w_values": wv, "b_values": bv,
        }

    def node_states(self, batch: Mapping[str, Any], state: Mapping[str, Any],
                    delta: torch.Tensor | None = None) -> torch.Tensor:
        b_v = state["b_v"]
        if delta is not None:
            b_v = b_v + delta
        node_input = torch.cat([
            state["a"], state["e_v"], state["a_v"], b_v,
            torch.log1p(state["n_e"]).unsqueeze(-1),
            torch.log1p(state["n_a"]).unsqueeze(-1),
            torch.log1p(state["n_b"]).unsqueeze(-1),
        ], dim=-1)
        return self.node_norm(self.node(node_input))

    def attention(self, batch: Mapping[str, Any], h: torch.Tensor) -> torch.Tensor:
        n_graphs = batch["n_graphs"]
        max_n = batch["mask"].shape[1]
        h_pad = h.new_zeros((n_graphs, max_n, C.NODE_OUT))
        h_pad[batch["node_graph"], batch["node_local"]] = h
        mask = batch["mask"]
        q = self.q(h_pad).view(n_graphs, max_n, C.ATTN_HEADS, C.ATTN_HEAD_DIM).permute(0, 2, 1, 3)
        k = self.k(h_pad).view(n_graphs, max_n, C.ATTN_HEADS, C.ATTN_HEAD_DIM).permute(0, 2, 1, 3)
        v = self.v(h_pad).view(n_graphs, max_n, C.ATTN_HEADS, C.ATTN_HEAD_DIM).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (C.ATTN_HEAD_DIM ** 0.5)
        bias = self.dist_bias[:, batch["dist_bucket"]].permute(1, 0, 2, 3)
        scores = scores + bias
        scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
        # padded *query* rows only need finite values; their outputs are never read
        scores = scores.masked_fill(~mask[:, None, :, None], 0.0)
        att = torch.softmax(scores, dim=-1)
        context = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(n_graphs, max_n, C.NODE_OUT)
        u_pad = self.node_norm(h_pad + self.out(context))
        u = u_pad[batch["node_graph"], batch["node_local"]]
        return u

    def graph_readout(self, batch: Mapping[str, Any], u: torch.Tensor) -> torch.Tensor:
        gid = batch["node_graph"]
        counts = batch["node_counts"].to(u.dtype)
        sums = u.new_zeros((batch["n_graphs"], C.NODE_OUT))
        sums.index_add_(0, gid, u)
        mean = sums / counts.unsqueeze(-1)
        sqrt_sum = sums / torch.sqrt(counts).unsqueeze(-1)
        padded = u.new_full((batch["n_graphs"], batch["mask"].shape[1], C.NODE_OUT), torch.finfo(u.dtype).min)
        padded[batch["node_graph"], batch["node_local"]] = u
        max_v = padded.max(dim=1).values
        zeros = sums.new_zeros((batch["n_graphs"], C.NODE_OUT))
        max_v = torch.where(torch.isfinite(max_v), max_v, zeros)
        g = torch.cat([sqrt_sum, mean, max_v, torch.log1p(counts).unsqueeze(-1)], dim=-1)
        return self.graph(g).squeeze(-1)

    def head(self, batch: Mapping[str, Any], state: Mapping[str, Any],
             delta: torch.Tensor | None = None) -> torch.Tensor:
        h = self.node_states(batch, state, delta)
        u = self.attention(batch, h)
        return self.graph_readout(batch, u)

    def forward(self, batch: Mapping[str, Any], delta: torch.Tensor | None = None) -> torch.Tensor:
        state = self.encode(batch)
        return self.head(batch, state, delta)


def build_model(atom_dim: int, bond_dim: int, candidate: str, seed: int = C.SEED,
                flat: bool = False) -> ProgramModel:
    torch.manual_seed(int(seed))
    return ProgramModel(atom_dim, bond_dim, candidate, flat=flat)


def build_candidate_set(atom_dim: int, bond_dim: int, seed: int = C.SEED,
                        flat: bool = False) -> dict[str, ProgramModel]:
    """One shared seed-0 initial state copied into all three candidate libraries."""
    base = build_model(atom_dim, bond_dim, C.CANDIDATES[0], seed, flat=flat)
    state = copy.deepcopy(base.state_dict())
    models = {}
    for candidate in C.CANDIDATES:
        model = ProgramModel(atom_dim, bond_dim, candidate, flat=flat)
        model.load_state_dict(state)
        models[candidate] = model
    return models


def parameter_report(model: nn.Module) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        group = name.split(".")[0]
        groups[group] = groups.get(group, 0) + int(parameter.numel())
    return {"total": int(sum(p.numel() for p in model.parameters())), "by_group": groups}


def init_report(model: nn.Module) -> dict[str, Any]:
    return {"state_sha256": C.sha256_state(model.state_dict()), "parameters": parameter_report(model)}


def binding_report(graphs: Sequence[Any], bindings: Sequence[Any], candidate: str) -> dict[str, Any]:
    n_w = int(sum(int(b.w_nodes.shape[0]) for b in bindings))
    n_b = int(sum(int(b.b_nodes.shape[0]) for b in bindings))
    n_edges = int(sum(2 * g.m for g in graphs))
    return {
        "candidate": candidate,
        "graphs": len(graphs),
        "nodes": int(sum(g.n for g in graphs)),
        "directed_edges": n_edges,
        "n_W_calls": n_w,
        "n_B_calls": n_b,
        "ast": P.program_ast(candidate),
    }


class FreshProgram(nn.Module):
    """Independent re-initialised copies of W and B used only inside H (FRESH)."""

    def __init__(self, seed: int = C.SEED) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.w = mlp(2 * C.D, C.W_HIDDEN, C.D)
        self.b = mlp(2 * C.D, C.B_HIDDEN, C.D)

    def trainable_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))
