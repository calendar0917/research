"""Real attributed graph objects, batched tensors and the fixed graph encoder.

The encoder is the protocol's measurement carrier (``ENC``): a plain
GINE-style message passing stack with three blocks, width 96, shared between the
C and S fragments.  Two source-binding regimes are supported:

``BIND``
    the true source state ``h_j`` drives each edge.
``MEAN``
    every edge's source state is replaced by the mean state of that source's
    *statistical group* inside the same fragment: (dummy flag, root-distance
    bucket).  Everything else (target identity, in-degree, edge attributes,
    node attributes, flags) is preserved, so the only removed information is the
    correspondence between a specific source node and the target it talks to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIST_BUCKETS = 6          # 0,1,2,3,4+ , ROOTLESS
DUMMY_GROUP = 2


# --------------------------------------------------------------------- features
@dataclass(frozen=True)
class FeatSpec:
    node_fields: tuple[tuple[str, int], ...]
    bond_vocab: int

    @property
    def node_dim(self) -> int:
        return int(sum(v for _, v in self.node_fields))

    @property
    def edge_dim(self) -> int:
        return int(self.bond_vocab)

    def offsets(self) -> list[int]:
        off, out = 0, []
        for _, v in self.node_fields:
            out.append(off)
            off += v
        return out

    def as_dict(self) -> dict:
        return {"node_fields": [list(f) for f in self.node_fields],
                "bond_vocab": int(self.bond_vocab),
                "node_dim": int(self.node_dim), "edge_dim": int(self.edge_dim)}


def make_spec(base_fields: Sequence[tuple[str, int]], bond_vocab: int) -> FeatSpec:
    """Dataset fields plus the mandatory interface fields."""
    fields = list(base_fields) + [("dummy", DUMMY_GROUP), ("root", 2), ("dist", DIST_BUCKETS)]
    return FeatSpec(tuple((str(n), int(v)) for n, v in fields), int(bond_vocab))


def spec_from_dict(obj: dict) -> FeatSpec:
    return FeatSpec(tuple((str(n), int(v)) for n, v in obj["node_fields"]), int(obj["bond_vocab"]))


# ------------------------------------------------------------------- graph dtype
def make_graph(atom: np.ndarray, eu: np.ndarray, ev: np.ndarray, ebt: np.ndarray,
               root: int = -1, extra: dict | None = None) -> dict:
    """A real graph: nodes carry categorical codes, edges carry a bond code.

    ``extra`` maps field name -> per-node int16 codes (e.g. charge, hcount); the
    dummy flag and root-distance bucket are derived here, never invented.
    """
    atom = np.asarray(atom, dtype=np.int16)
    ebt = np.asarray(ebt, dtype=np.int16)
    n = int(atom.shape[0])
    eu = np.asarray(eu, dtype=np.int32)
    ev = np.asarray(ev, dtype=np.int32)
    dummy = np.zeros(n, dtype=np.int16)
    for name, arr in (extra or {}).items():
        if name == "dummy":
            dummy = np.asarray(arr, dtype=np.int16)
    if root is not None and int(root) >= 0:
        dist = bfs_dist(n, eu, ev, int(root))
    else:
        # explicit ROOTLESS bucket for complete graphs / fallback objects
        dist = np.full(n, DIST_BUCKETS - 1, dtype=np.int16)
    g = {
        "n": n,
        "atom": atom,
        "eu": eu,
        "ev": ev,
        "ebt": ebt,
        "root": np.int32(-1 if root is None else int(root)),
        "dummy": dummy,
        "dist": dist,
    }
    for name, arr in (extra or {}).items():
        if name == "dummy":
            continue
        g[name] = np.asarray(arr, dtype=np.int16)
    return g


def bfs_dist(n: int, eu: np.ndarray, ev: np.ndarray, root: int) -> np.ndarray:
    """Root-distance bucket: 0,1,2,3,4+ (unreachable/rootless is handled outside)."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(eu.tolist(), ev.tolist()):
        adj[a].append(b)
        adj[b].append(a)
    dist = np.full(n, -1, dtype=np.int64)
    dist[root] = 0
    frontier = [root]
    d = 0
    while frontier:
        d += 1
        nxt: list[int] = []
        for u in frontier:
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = d
                    nxt.append(v)
        frontier = nxt
    dist[dist < 0] = 4            # disconnected parts share the 4+ bucket
    return np.clip(dist, 0, 4).astype(np.int16)


def graph_signature(g: dict) -> dict:
    """Structural (node-permutation free) summary used by identity checks."""
    return {
        "n": int(g["n"]),
        "m": int(len(g["ebt"])),
        "atom_counts": np.bincount(g["atom"].astype(np.int64)).tolist(),
        "bond_counts": np.bincount(g["ebt"].astype(np.int64), minlength=4).tolist(),
        "n_dummy": int(g["dummy"].sum()),
        "root": int(g["root"]),
    }


# ---------------------------------------------------------------------- batching
class GraphBatch:
    """Padded-free concatenation of graphs with canonical edge order."""

    def __init__(self, graphs: Sequence[dict], spec: FeatSpec, device: torch.device):
        self.spec = spec
        self.device = device
        n_g = len(graphs)
        n_node = [int(g["n"]) for g in graphs]
        n_edge = [int(len(g["ebt"])) for g in graphs]
        total_n = int(sum(n_node))
        nptr = np.zeros(n_g + 1, dtype=np.int64)
        nptr[1:] = np.cumsum(n_node)
        self.n_g = n_g
        self.nptr = torch.from_numpy(nptr).to(device)
        self.total_n = total_n

        codes = np.zeros((total_n, len(spec.node_fields)), dtype=np.int64)
        for i, g in enumerate(graphs):
            lo = int(nptr[i])
            hi = int(nptr[i + 1])
            for f, (name, vocab) in enumerate(spec.node_fields):
                if name == "root":
                    val = np.full(hi - lo, 0, dtype=np.int64)
                    if int(g["root"]) >= 0:
                        val[int(g["root"])] = 1
                else:
                    arr = g[name]
                    val = arr.astype(np.int64)
                    if val.min(initial=0) < 0 or val.max(initial=0) >= vocab:
                        raise ValueError(f"field {name} code out of range in graph {i}")
                codes[lo:hi, f] = val
        self.codes = torch.from_numpy(codes).to(device)

        src: list[np.ndarray] = []
        dst: list[np.ndarray] = []
        ecode: list[np.ndarray] = []
        base = 0
        for i, g in enumerate(graphs):
            eu = g["eu"].astype(np.int64) + base
            ev = g["ev"].astype(np.int64) + base
            s = np.concatenate([eu, ev])
            d = np.concatenate([ev, eu])
            c = np.concatenate([g["ebt"], g["ebt"]]).astype(np.int64)
            order = np.lexsort((s, d))
            src.append(s[order])
            dst.append(d[order])
            ecode.append(c[order])
            base += n_node[i]
        if src:
            src_a = np.concatenate(src)
            dst_a = np.concatenate(dst)
            ec_a = np.concatenate(ecode)
        else:  # pragma: no cover - empty batch guard
            src_a = dst_a = ec_a = np.zeros(0, dtype=np.int64)
        self.src = torch.from_numpy(src_a).to(device)
        self.dst = torch.from_numpy(dst_a).to(device)
        self.ecode = torch.from_numpy(ec_a).to(device)
        self.n_edges = int(len(ec_a))
        deg = np.zeros(total_n, dtype=np.float64)
        np.add.at(deg, dst_a, 1.0)
        self.inv_sqrt_deg = torch.from_numpy(1.0 / np.sqrt(np.maximum(1.0, deg))).to(device)

        # graph id per node, plus MEAN statistical groups
        gid = np.repeat(np.arange(n_g), np.asarray(n_node, dtype=np.int64))
        self.gid = torch.from_numpy(gid).to(device)
        dummy_col = spec.node_fields.index(("dummy", DUMMY_GROUP))
        dist_col = spec.node_fields.index(("dist", DIST_BUCKETS))
        dummy = codes[:, dummy_col]
        dist = codes[:, dist_col]
        grp = gid * (DUMMY_GROUP * DIST_BUCKETS) + dummy * DIST_BUCKETS + dist
        self.n_groups = n_g * DUMMY_GROUP * DIST_BUCKETS
        self.group = torch.from_numpy(grp).to(device)
        self.dummy = torch.from_numpy(dummy).to(device)
        self.is_real = (self.dummy == 0)

    # ------------------------------------------------------------ dense one-hot
    def node_input(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        spec = self.spec
        offs = spec.offsets()
        x = torch.zeros((self.total_n, spec.node_dim), dtype=dtype, device=self.device)
        idx = self.codes + torch.tensor(offs, dtype=torch.long, device=self.device)[None, :]
        x.scatter_(1, idx, 1.0)
        return x

    def edge_input(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        e = torch.zeros((self.n_edges, self.spec.edge_dim), dtype=dtype, device=self.device)
        if self.n_edges:
            e.scatter_(1, self.ecode[:, None], 1.0)
        return e

    def group_mean(self, h: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((self.n_groups, h.shape[1]), dtype=h.dtype, device=h.device)
        cnt = torch.zeros(self.n_groups, dtype=h.dtype, device=h.device)
        out.index_add_(0, self.group, h)
        cnt.index_add_(0, self.group, torch.ones_like(h[:, 0]))
        return out / cnt.clamp_min(1.0)[:, None]

    def group_size(self) -> torch.Tensor:
        cnt = torch.zeros(self.n_groups, dtype=torch.float32, device=self.device)
        cnt.index_add_(0, self.group, torch.ones(self.total_n, device=self.device))
        return cnt

    def pooling(self, h: torch.Tensor) -> torch.Tensor:
        """``[h_root, mean(real), sum(real)/sqrt(max(1,n_real))]`` per graph.

        Dummy atoms take part in message passing but are excluded from the two
        real-node summaries.  A rootless graph contributes a zero root vector.
        """
        d = h.shape[1]
        real = self.is_real.to(h.dtype)[:, None]
        total = torch.zeros((self.n_g, d), dtype=h.dtype, device=h.device)
        total.index_add_(0, self.gid, h * real)
        n_real = torch.zeros(self.n_g, dtype=h.dtype, device=h.device)
        n_real.index_add_(0, self.gid, real[:, 0])
        denom = n_real.clamp_min(1.0)[:, None]
        mean = total / denom
        scaled_sum = total / torch.sqrt(denom)
        root_state = torch.zeros((self.n_g, d), dtype=h.dtype, device=h.device)
        has_root = self.root_index >= 0
        if bool(has_root.any()):
            sel = torch.nonzero(has_root, as_tuple=False).flatten()
            root_state[sel] = h[self.root_index[sel]]
        return torch.cat([root_state, mean, scaled_sum], dim=-1)

    # filled by ``attach_roots``
    root_index: torch.Tensor


def build_batch(graphs: Sequence[dict], spec: FeatSpec, device: torch.device,
                roots: Sequence[int] | None = None) -> GraphBatch:
    b = GraphBatch(graphs, spec, device)
    if roots is None:
        roots = [int(g["root"]) for g in graphs]
    offs = []
    acc = 0
    for i, g in enumerate(graphs):
        r = int(roots[i])
        offs.append(acc + r if r >= 0 else -1)
        acc += int(g["n"])
    b.root_index = torch.tensor(offs, dtype=torch.long, device=device)
    return b


# ---------------------------------------------------------------------- encoder
class EncBlock(nn.Module):
    def __init__(self, d: int = 96):
        super().__init__()
        self.ffn = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, msg, dst, n):
        m = torch.zeros_like(h)
        m.index_add_(0, dst, msg)
        return self.norm(h + self.ffn(torch.cat([h, m], dim=-1)))


class Enc(nn.Module):
    """The fixed graph function ``ENC`` (protocol section 6.2)."""

    def __init__(self, spec: FeatSpec, d: int = 96, n_blocks: int = 3):
        super().__init__()
        self.spec = spec
        self.d = d
        self.node_in = nn.Sequential(nn.Linear(spec.node_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.edge_in = nn.Sequential(nn.Linear(spec.edge_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([EncBlock(d) for _ in range(n_blocks)])
        self.pool = nn.Linear(3 * d, d)
        self.act = nn.SiLU()

    def forward(self, batch: GraphBatch, mode: str = "bind",
                mixing_stats: dict | None = None) -> torch.Tensor:
        dtype = self.node_in[0].weight.dtype
        h = self.node_in(batch.node_input(dtype))
        e = self.edge_in(batch.edge_input(dtype))
        src, dst = batch.src, batch.dst
        for li, block in enumerate(self.blocks):
            if mode == "bind":
                hs = h[src]
            elif mode == "mean":
                gm = batch.group_mean(h)
                hs = gm[batch.group[src]]
                if mixing_stats is not None:
                    mixing_stats.update(mixing_diagnostic(batch, h, gm, layer=li))
            else:  # pragma: no cover
                raise ValueError(mode)
            inv = batch.inv_sqrt_deg.to(hs.dtype)
            msg = F.silu(hs + e) * inv[dst][:, None]
            h = block(h, msg, dst, batch.total_n)
        pooled = batch.pooling(h)
        return self.act(self.pool(pooled))


def mixing_diagnostic(batch: GraphBatch, h: torch.Tensor, gm: torch.Tensor,
                      layer: int = 0) -> dict:
    """Fraction of directed edges whose source state was actually replaced."""
    with torch.no_grad():
        src = batch.src
        if len(src) == 0:
            return {f"layer{layer}": {"edge_fraction": 0.0, "nontrivial_fraction": 0.0}}
        size = batch.group_size()[batch.group[src]]
        diff = (gm[batch.group[src]] - h[src]).abs().amax(dim=-1)
        scale = 1.0 + h[src].abs().amax(dim=-1)
        nontrivial = (size > 1) & (diff > 1e-6 * scale)
        return {
            f"layer{layer}": {
                "edge_fraction": float((size > 1).float().mean()),
                "nontrivial_fraction": float(nontrivial.float().mean()),
                "mean_group_size": float(size.mean()),
            }
        }


def count_params(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def parameter_layout(module: nn.Module) -> dict[str, list[int]]:
    return {n: list(p.shape) for n, p in module.named_parameters()}


def init_module(module: nn.Module, out_init_std: float = 1e-3) -> None:
    """Uniform rule: final linear layer normal(0, 1e-3) weights, zero bias."""
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    for m in linears[:-1]:
        nn.init.kaiming_uniform_(m.weight, a=5 ** 0.5)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    last = linears[-1]
    nn.init.normal_(last.weight, std=out_init_std)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


# ------------------------------------------------------------------ graph utils
def graph_from_arrays(n: int, atom: np.ndarray, eu: np.ndarray, ev: np.ndarray,
                      ebt: np.ndarray, root: int, extra: dict | None = None) -> dict:
    if n == 0:
        raise ValueError("empty graph")
    return make_graph(atom, eu, ev, ebt, root=root, extra=extra)
