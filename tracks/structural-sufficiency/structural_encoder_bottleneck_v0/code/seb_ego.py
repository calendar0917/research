"""GX-EGO2: the corrected GINE restricted to rooted radius-2 ego graphs.

Design (frozen before training)
--------------------------------
For every real root atom ``v`` of every molecule the *complete induced* radius-2
ego graph is constructed once: all atoms within graph distance two of ``v`` and
*all* physical bonds whose two endpoints are inside that atom set.  The original
five GINE layers (same parameters, eps, BatchNorm, residual, dropout) run on the
disjoint union of all ego graphs of a batch.  Only the final state of the root
row of each ego is returned; the inherited :class:`crc_models.CommonReader` then
reads those root states in the original atom order (one row per physical atom),
so the readout sees exactly the original molecule-level pooling inputs.

Every ego node carries the *original* atom descriptors (51-dim LCRC atom
features + 4 standardised scalars) and every ego edge carries the *original*
13-dim physical-bond features, selected through an explicit
directed-edge -> physical-bond mapping.  No truncated-graph descriptor is
recomputed.

Control of the BatchNorm sample weights
---------------------------------------
An ego graph repeats atoms, so ordinary BatchNorm over all ego rows would count
an atom once per ego that contains it.  Instead, each layer's batch mean and
biased variance -- and the running-statistic update -- are computed **only from
the root rows**, i.e. exactly one row per original atom of the batch (the same
sample set as the plain full-graph model).  All ego rows, including the copied
non-root states, are normalised with that same mean/variance and the same
trainable affine parameters; the mean/variance participate in the normal
gradient.  In eval mode the inherited running statistics are used, so a
molecule's prediction never depends on its batch companions.

Dropout is generated once per *physical atom* (``(n_atoms, 128)`` per layer) and
shared by every copy of that atom inside the ego union; the inherited probability
0.10 is unchanged.  The full-graph control therefore receives the same explicit
mask per atom.

The module is fully batched (one disjoint-union forward per batch); there is no
per-root Python model forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import seb_common as C

C.prepare_imports()

import crc_models as CRM  # noqa: E402


# ---------------------------------------------------------------------------
# per-molecule ego geometry (pure numpy, computed once per split)
# ---------------------------------------------------------------------------


@dataclass
class MoleculeEgo:
    """Flat ego tensors of one molecule, in cache-local atom/bond indices."""

    n_atoms: int
    n_bonds: int
    ego_node_ptr: np.ndarray      # (n_atoms + 1,) ego -> node block
    ego_edge_ptr: np.ndarray      # (n_atoms + 1,) ego -> directed edge block
    node_local: np.ndarray        # (E_node,) local atom id of every ego node
    edge_ego: np.ndarray          # (E_dir,) ego index of every directed edge
    edge_pos_src: np.ndarray      # (E_dir,) source position inside the ego
    edge_pos_dst: np.ndarray      # (E_dir,) destination position inside the ego
    edge_bond_local: np.ndarray   # (E_dir,) local physical bond id
    atom_root_row: np.ndarray     # (n_atoms,) root row of each atom in the node block
    root_pos: np.ndarray          # (n_atoms,) root position inside its own ego
    n_egos: int
    radius: int | None


def _bfs_ball(adj: Sequence[set[int]], root: int, radius: int | None) -> list[int]:
    if radius is None:
        return list(range(len(adj)))
    seen = {root}
    frontier = {root}
    for _ in range(int(radius)):
        nxt: set[int] = set()
        for node in frontier:
            nxt |= adj[node]
        nxt -= seen
        seen |= nxt
        frontier = nxt
        if not frontier:
            break
    return sorted(seen)


def build_molecule_ego(local_u: np.ndarray, local_v: np.ndarray, n_atoms: int,
                       radius: int | None = 2) -> MoleculeEgo:
    """Complete induced ``radius``-ego graph for every atom of one molecule.

    ``radius=None`` gives the single-ego "whole molecule" control used by the
    positive check: every root's ego is the complete molecule, and each atom has
    its own root row inside the same ego.
    """
    local_u = np.asarray(local_u, dtype=np.int64)
    local_v = np.asarray(local_v, dtype=np.int64)
    n = int(n_atoms)
    if n <= 0:
        raise ValueError("empty molecule")
    if local_u.size != local_v.size:
        raise ValueError("bond endpoint arrays differ in length")
    if local_u.size and (local_u.min() < 0 or local_v.min() < 0 or local_u.max() >= n or local_v.max() >= n):
        raise ValueError("bond endpoint outside molecule")
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in zip(local_u.tolist(), local_v.tolist()):
        if u == v:
            raise ValueError("self bond")
        adj[u].add(v)
        adj[v].add(u)

    if radius is None:
        balls = [list(range(n))]
        atom_ball = np.zeros(n, dtype=np.int64)
        root_pos = np.arange(n, dtype=np.int64)
    else:
        balls = [_bfs_ball(adj, r, radius) for r in range(n)]
        atom_ball = np.arange(n, dtype=np.int64)
        root_pos = np.zeros(n, dtype=np.int64)
        for r, ball in enumerate(balls):
            root_pos[r] = ball.index(r)

    node_ptr = [0]
    edge_ptr = [0]
    node_local: list[np.ndarray] = []
    edge_ego: list[np.ndarray] = []
    edge_src: list[np.ndarray] = []
    edge_dst: list[np.ndarray] = []
    edge_bond: list[np.ndarray] = []
    atom_root_row = np.zeros(n, dtype=np.int64)

    for ego, ball in enumerate(balls):
        start = node_ptr[-1]
        ball_arr = np.asarray(ball, dtype=np.int64)
        node_local.append(ball_arr)
        node_ptr.append(start + ball_arr.size)
        pos = {int(a): int(i) for i, a in enumerate(ball)}
        src, dst, bond = [], [], []
        for b in range(local_u.size):
            u, v = int(local_u[b]), int(local_v[b])
            if u in pos and v in pos:
                src.append(pos[u])
                dst.append(pos[v])
                bond.append(b)
                src.append(pos[v])
                dst.append(pos[u])
                bond.append(b)
        edge_ego.append(np.full(len(src), ego, dtype=np.int64))
        edge_src.append(np.asarray(src, dtype=np.int64))
        edge_dst.append(np.asarray(dst, dtype=np.int64))
        edge_bond.append(np.asarray(bond, dtype=np.int64))
        edge_ptr.append(edge_ptr[-1] + len(src))

    node_ptr_arr = np.asarray(node_ptr, dtype=np.int64)
    atom_root_row = node_ptr_arr[atom_ball] + root_pos

    return MoleculeEgo(
        n_atoms=n,
        n_bonds=int(local_u.size),
        ego_node_ptr=node_ptr_arr,
        ego_edge_ptr=np.asarray(edge_ptr, dtype=np.int64),
        node_local=np.concatenate(node_local) if node_local else np.zeros(0, np.int64),
        edge_ego=np.concatenate(edge_ego) if edge_ego else np.zeros(0, np.int64),
        edge_pos_src=np.concatenate(edge_src) if edge_src else np.zeros(0, np.int64),
        edge_pos_dst=np.concatenate(edge_dst) if edge_dst else np.zeros(0, np.int64),
        edge_bond_local=np.concatenate(edge_bond) if edge_bond else np.zeros(0, np.int64),
        atom_root_row=atom_root_row,
        root_pos=np.asarray(root_pos, dtype=np.int64),
        n_egos=int(len(balls)),
        radius=radius,
    )


# ---------------------------------------------------------------------------
# a batch of egos (assembled with vectorised numpy, transferred as tensors)
# ---------------------------------------------------------------------------


@dataclass
class EgoBatch:
    node_atom: torch.Tensor     # (E_node,) batch-local atom row of every ego node
    edge_index: torch.Tensor    # (2, E_dir)
    edge_bond: torch.Tensor     # (E_dir,) batch-local physical bond row
    edge_ego: torch.Tensor      # (E_dir,) batch-local ego index of every directed edge
    root_rows: torch.Tensor     # (A,) ego row of every root state, atom order
    n_atoms: int
    n_egos: int
    n_nodes: int
    n_edges: int


def _empty_tensor(device, dtype=torch.long) -> torch.Tensor:
    return torch.zeros(0, dtype=dtype, device=device)


class EgoIndex:
    """Radius-2 ego geometry of both splits, plus a bounded batch-assembly cache.

    ``structures`` is indexed by *position*, not by cache row: the production
    index is the identity mapping, while a control subset index carries a
    ``row_map`` from cache row -> position.
    """

    def __init__(self, structures: Mapping[str, list[MoleculeEgo]],
                 full_structures: Mapping[str, list[MoleculeEgo]] | None = None,
                 row_map: Mapping[int, int] | None = None) -> None:
        self.structures = {split: list(items) for split, items in structures.items()}
        self._full = full_structures
        self.row_map = dict(row_map) if row_map is not None else None
        self._cache: dict[tuple, EgoBatch] = {}
        self._cache_limit = 256

    # -- construction -----------------------------------------------------
    @classmethod
    def from_bundle(cls, b, *, with_full: bool = False) -> "EgoIndex":
        structures: dict[str, list[MoleculeEgo]] = {}
        full: dict[str, list[MoleculeEgo]] = {}
        for split in C.SPLITS:
            cache = b.caches[split]
            atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
            bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
            bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
            n_mol = int(cache["n_molecules"])
            items: list[MoleculeEgo] = []
            full_items: list[MoleculeEgo] = []
            for g in range(n_mol):
                a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
                b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
                idx = bond_index[b0:b1]
                items.append(build_molecule_ego(idx[:, 0], idx[:, 1], a1 - a0, C.EGO_RADIUS))
                if with_full:
                    full_items.append(build_molecule_ego(idx[:, 0], idx[:, 1], a1 - a0, None))
            structures[split] = items
            if with_full:
                full[split] = full_items
        return cls(structures, full if with_full else None)

    @classmethod
    def subset(cls, b, split: str, rows: Sequence[int], *, radius: int | None = None) -> "EgoIndex":
        """An index over an explicit row subset (used by the positive controls)."""
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
        rows = [int(g) for g in rows]
        items = []
        for g in rows:
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
            idx = bond_index[b0:b1]
            items.append(build_molecule_ego(idx[:, 0], idx[:, 1], a1 - a0, radius))
        return cls({split: items}, None, row_map={g: i for i, g in enumerate(rows)})

    def full(self) -> "EgoIndex":
        if self._full is None:
            raise RuntimeError("full-molecule control structures were not precomputed")
        return EgoIndex(self._full, None, row_map=self.row_map)

    def _position(self, split: str, g: int) -> int:
        return int(g if self.row_map is None else self.row_map[int(g)])

    # -- assembly ---------------------------------------------------------
    def build(self, split_key: int, rows: np.ndarray, device) -> EgoBatch:
        split = C.SPLITS[int(split_key)]
        rows = np.asarray(rows, dtype=np.int64)
        key = (int(split_key), rows.tobytes(), str(device))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        items = self.structures[split]
        node_parts, root_parts, src_parts, dst_parts, bond_parts, ego_parts = [], [], [], [], [], []
        node_off = 0
        bond_off = 0
        atom_off = 0
        ego_off = 0
        n_egos = 0
        for g in rows.tolist():
            st = items[self._position(split, g)]
            node_parts.append(atom_off + st.node_local)
            starts = node_off + st.ego_node_ptr[:-1]
            root_parts.append(node_off + st.atom_root_row)
            src_parts.append(starts[st.edge_ego] + st.edge_pos_src)
            dst_parts.append(starts[st.edge_ego] + st.edge_pos_dst)
            bond_parts.append(bond_off + st.edge_bond_local)
            ego_parts.append(ego_off + st.edge_ego)
            node_off += int(st.node_local.size)
            bond_off += int(st.n_bonds)
            atom_off += int(st.n_atoms)
            ego_off += int(st.n_egos)
            n_egos += int(st.n_egos)
        node_atom = np.concatenate(node_parts) if node_parts else np.zeros(0, np.int64)
        root_rows = np.concatenate(root_parts) if root_parts else np.zeros(0, np.int64)
        src = np.concatenate(src_parts) if src_parts else np.zeros(0, np.int64)
        dst = np.concatenate(dst_parts) if dst_parts else np.zeros(0, np.int64)
        bond = np.concatenate(bond_parts) if bond_parts else np.zeros(0, np.int64)
        edge_ego = np.concatenate(ego_parts) if ego_parts else np.zeros(0, np.int64)
        if root_rows.size != atom_off:
            raise RuntimeError(f"root rows {root_rows.size} != atoms {atom_off}")
        if node_atom.size and int(node_atom.max()) >= atom_off:
            raise RuntimeError("ego node points outside the batch atoms")
        if bond.size and int(bond.max()) >= bond_off:
            raise RuntimeError("ego edge points outside the batch bonds")
        out = EgoBatch(
            node_atom=torch.as_tensor(node_atom, dtype=torch.long, device=device),
            edge_index=torch.as_tensor(np.stack([src, dst]), dtype=torch.long, device=device),
            edge_bond=torch.as_tensor(bond, dtype=torch.long, device=device),
            edge_ego=torch.as_tensor(edge_ego, dtype=torch.long, device=device),
            root_rows=torch.as_tensor(root_rows, dtype=torch.long, device=device),
            n_atoms=int(atom_off),
            n_egos=int(n_egos),
            n_nodes=int(node_atom.size),
            n_edges=int(src.size),
        )
        if len(self._cache) >= self._cache_limit:
            self._cache.clear()
        self._cache[key] = out
        return out


# ---------------------------------------------------------------------------
# BatchNorm controlled by the unique root states
# ---------------------------------------------------------------------------


def root_batch_norm(norm: nn.BatchNorm1d, x: torch.Tensor, rows: torch.Tensor | None) -> torch.Tensor:
    """Normalise ``x`` with statistics from ``rows`` (root rows) only.

    ``rows=None`` reproduces ordinary BatchNorm over all rows (used only by the
    full-graph control).  Running statistics follow the standard BatchNorm
    convention (momentum 0.1, unbiased variance for the buffers, biased variance
    for normalisation); the batch statistics stay in the autograd graph.
    """
    if not norm.training:
        return (x - norm.running_mean) * torch.rsqrt(norm.running_var + norm.eps) * norm.weight + norm.bias
    sample = x if rows is None else x.index_select(0, rows)
    n = int(sample.shape[0])
    if n < 2:
        raise RuntimeError("BatchNorm needs at least two root samples in train mode")
    mean = sample.mean(dim=0)
    var = sample.var(dim=0, unbiased=False)
    with torch.no_grad():
        momentum = float(norm.momentum)
        norm.running_mean.mul_(1.0 - momentum).add_(mean.detach(), alpha=momentum)
        norm.running_var.mul_(1.0 - momentum).add_(var.detach() * (n / (n - 1.0)), alpha=momentum)
        norm.num_batches_tracked.add_(1)
    return (x - mean) * torch.rsqrt(var + norm.eps) * norm.weight + norm.bias


# ---------------------------------------------------------------------------
# one inherited GINE layer with an explicit root-row BatchNorm and mask
# ---------------------------------------------------------------------------


def gine_layer(trunk, layer: int, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
               *, bn_rows: torch.Tensor | None, mask: torch.Tensor | None) -> torch.Tensor:
    conv = trunk.convs[layer]
    norm = trunk.norms[layer]
    residual = h
    src, dst = edge_index[0], edge_index[1]
    msg = (h[src] + edge_attr).relu()
    agg = h.new_zeros((h.shape[0], h.shape[1])).index_add_(0, dst, msg)
    update = conv.nn((1.0 + conv.eps) * h + agg)
    update = root_batch_norm(norm, update, bn_rows)
    update = F.silu(update)
    if norm.training:
        if mask is None:
            update = trunk.drop(update)
        else:
            update = update * mask
    return update + residual


# ---------------------------------------------------------------------------
# the arm
# ---------------------------------------------------------------------------


class GxEgo2Arm(CRM.CommonArm):
    """GX-EGO2: radius-2 egos -> one root state per atom -> inherited readout.

    ``deepcopy``-free parameter identity: the trunk is exactly the inherited
    ``GX-COMMON-FIXED`` trunk (same module class, same tensors), so the
    parameter count is identical by construction and asserted at check time.
    """

    def __init__(self, trunk: nn.Module, reader: CRM.CommonReader, ego: EgoIndex) -> None:
        super().__init__("GX-EGO2", trunk, reader)
        self.ego = ego
        self.radius = C.EGO_RADIUS

    # -- input encoding ---------------------------------------------------
    def encode_nodes(self, batch: Mapping[str, torch.Tensor], ego: EgoBatch) -> torch.Tensor:
        trunk = self.encoder
        scalar = (batch["atom_scalar"] - trunk.scalar_mean) / trunk.scalar_scale
        x = torch.cat([batch["atom_feat"], scalar], dim=1)
        return F.silu(trunk.node_proj(x.index_select(0, ego.node_atom)))

    def encode_edges(self, batch: Mapping[str, torch.Tensor], ego: EgoBatch) -> torch.Tensor:
        # explicit directed-edge -> physical-bond gather on the original features
        return self.encoder.edge_proj(batch["bond_feat"].index_select(0, ego.edge_bond))

    # -- forward ----------------------------------------------------------
    # -- masks ------------------------------------------------------------
    def draw_masks(self, n_atoms: int, device, dtype=torch.float32) -> list[torch.Tensor]:
        """One inverted-dropout mask per layer, drawn per *physical atom*."""
        p = float(self.encoder.drop.p)
        keep = 1.0 - p
        if keep <= 0.0:
            raise RuntimeError("dropout probability 1 is not supported")
        masks = []
        for _ in range(len(self.encoder.convs)):
            mask = (torch.rand((int(n_atoms), C.COMMON_WIDTH), device=device, dtype=dtype) < keep).to(dtype) / keep
            masks.append(mask)
        return masks

    def encode(self, batch: Mapping[str, torch.Tensor], *, layers: int | None = None,
               masks: Sequence[torch.Tensor] | None = None,
               ego_index: EgoIndex | None = None,
               use_root_bn: bool = True) -> torch.Tensor:
        ego = (ego_index or self.ego).build(batch["split_key"], batch["cache_rows"].cpu().numpy(),
                                            batch["atom_feat"].device)
        if masks is None and self.encoder.norms[0].training:
            masks = self.draw_masks(ego.n_atoms, batch["atom_feat"].device)
        h = self.encode_nodes(batch, ego)
        e = self.encode_edges(batch, ego)
        n_layers = int(layers if layers is not None else len(self.encoder.convs))
        for layer in range(n_layers):
            mask = None
            if masks is not None and self.encoder.norms[layer].training:
                mask = masks[layer].index_select(0, ego.node_atom)
            h = gine_layer(self.encoder, layer, h, ego.edge_index, e,
                           bn_rows=(ego.root_rows if use_root_bn else None), mask=mask)
        return h.index_select(0, ego.root_rows)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.parts(batch)["pred_std"]

    # -- readout ----------------------------------------------------------
    def encode_atom_rows(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.encode(batch)


# ---------------------------------------------------------------------------
# convenience: plain full-graph two-layer reference with injected masks
# ---------------------------------------------------------------------------


def plain_two_layer_root_states(trunk, batch: Mapping[str, torch.Tensor],
                                masks: Sequence[torch.Tensor] | None = None) -> torch.Tensor:
    """First two inherited layers on the complete graph (control only)."""
    scalar = (batch["atom_scalar"] - trunk.scalar_mean) / trunk.scalar_scale
    x = torch.cat([batch["atom_feat"], scalar], dim=1)
    h = F.silu(trunk.node_proj(x))
    e = trunk.edge_proj(batch["bond_feat"][CRM.directed_to_physical(batch)])
    for layer in range(2):
        mask = masks[layer] if (masks is not None and trunk.norms[layer].training) else None
        h = gine_layer(trunk, layer, h, batch["edge_index"], e, bn_rows=None, mask=mask)
    return h
