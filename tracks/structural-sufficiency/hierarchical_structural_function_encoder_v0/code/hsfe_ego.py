"""The radius-2 induced ego engine with exact shell labels.

The geometry (complete induced radius-2 ego of every root atom, every real
physical bond inside the ego, every directed edge -> physical-bond mapping) is
built by the inherited :mod:`seb_ego` module.  This module adds only the three
labels the HSFE functions need:

* ``node_shell`` -- graph distance 0/1/2 of every ego node from its root;
* ``node_ego``   -- the ego (root) each ego node belongs to;
* ``ego_n1/n2``  -- number of shell-1 / shell-2 nodes of each ego.

No ego is truncated, no subset of egos is selected and no extra motif is
enumerated.  The original atom/bond descriptor rows are referenced by index;
they are never reconstructed from a truncated graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

import hsfe_common as C

C.prepare_imports()

import seb_ego as E  # noqa: E402


def _molecule_adjacency(local_u: np.ndarray, local_v: np.ndarray, n: int) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(int(n))]
    for u, v in zip(np.asarray(local_u, dtype=np.int64).tolist(),
                    np.asarray(local_v, dtype=np.int64).tolist()):
        if u == v:
            raise ValueError("self bond")
        adj[u].add(v)
        adj[v].add(u)
    return adj


def _shells_for_ego(adj: Sequence[set[int]], root: int, ball: np.ndarray) -> np.ndarray:
    """BFS distance of every ball node from ``root`` (only 0/1/2 can occur)."""
    dist = {int(root): 0}
    frontier = [int(root)]
    for depth in (1, 2):
        nxt: list[int] = []
        for node in frontier:
            for other in adj[node]:
                if other not in dist:
                    dist[other] = depth
                    nxt.append(other)
        frontier = nxt
    shell = np.asarray([dist[int(a)] for a in np.asarray(ball, dtype=np.int64)], dtype=np.int64)
    if shell.size and (shell.min() < 0 or shell.max() > 2):
        raise RuntimeError("radius-2 ego produced a shell outside {0,1,2}")
    return shell


@dataclass
class ShellEgo:
    """One molecule's complete ego geometry plus shell labels."""

    ego: E.MoleculeEgo
    node_shell: np.ndarray      # (E_node,) in 0/1/2
    node_ego: np.ndarray        # (E_node,) ego index of every ego node
    ego_n1: np.ndarray          # (n_atoms,) shell-1 count of every ego
    ego_n2: np.ndarray          # (n_atoms,) shell-2 count of every ego

    @property
    def n_atoms(self) -> int:
        return int(self.ego.n_atoms)

    @property
    def n_egos(self) -> int:
        return int(self.ego.n_egos)


def build_shell_ego(ego: E.MoleculeEgo, local_u: np.ndarray, local_v: np.ndarray) -> ShellEgo:
    """Add exact BFS shells to one inherited :class:`seb_ego.MoleculeEgo`."""
    n = int(ego.n_atoms)
    adj = _molecule_adjacency(local_u, local_v, n)
    counts = np.diff(np.asarray(ego.ego_node_ptr, dtype=np.int64))
    node_ego = np.repeat(np.arange(int(ego.n_egos), dtype=np.int64), counts)
    shells = np.empty(int(ego.node_local.size), dtype=np.int64)
    n1 = np.zeros(int(ego.n_egos), dtype=np.int64)
    n2 = np.zeros(int(ego.n_egos), dtype=np.int64)
    offset = 0
    for root in range(int(ego.n_egos)):
        ball = np.asarray(ego.node_local[offset:offset + int(counts[root])], dtype=np.int64)
        shell = _shells_for_ego(adj, root, ball)
        # root position inside the sorted ball must carry shell zero
        root_pos = int(ego.root_pos[root])
        if int(shell[root_pos]) != 0:
            raise RuntimeError(f"ego {root}: root position does not have shell 0")
        if int((shell == 0).sum()) != 1:
            raise RuntimeError(f"ego {root}: expected exactly one shell-0 node")
        shells[offset:offset + ball.size] = shell
        n1[root] = int((shell == 1).sum())
        n2[root] = int((shell == 2).sum())
        offset += int(ball.size)
    if offset != shells.size:
        raise RuntimeError("shell assembly length mismatch")
    return ShellEgo(ego=ego, node_shell=shells, node_ego=node_ego, ego_n1=n1, ego_n2=n2)


@dataclass
class ShellBatch:
    """Everything one HSFE batch forward needs, in the inherited ego order."""

    node_atom: torch.Tensor     # (E_node,) batch-local atom row of every ego node
    node_shell: torch.Tensor    # (E_node,) 0/1/2
    node_ego: torch.Tensor      # (E_node,) batch-local ego index
    edge_index: torch.Tensor    # (2, E_dir) [source, destination]
    edge_bond: torch.Tensor     # (E_dir,) batch-local physical bond row
    edge_ego: torch.Tensor      # (E_dir,) batch-local ego index
    root_rows: torch.Tensor     # (A,) ego row of every root, atom order
    ego_root_node: torch.Tensor # (G,) root node row of every ego
    ego_n1: torch.Tensor        # (G,) number of shell-1 nodes
    ego_n2: torch.Tensor        # (G,) number of shell-2 nodes
    n_atoms: int
    n_egos: int
    n_nodes: int
    n_edges: int


def _empty(device, dtype=torch.long) -> torch.Tensor:
    return torch.zeros(0, dtype=dtype, device=device)


class ShellIndex:
    """Radius-2 shell-labeled egos of both splits and a bounded batch cache."""

    def __init__(self, structures: Mapping[str, list[ShellEgo]],
                 base: E.EgoIndex | None = None,
                 row_map: Mapping[int, int] | None = None) -> None:
        self.structures = {split: list(items) for split, items in structures.items()}
        self.base = base
        self.row_map = dict(row_map) if row_map is not None else None
        self._cache: dict[tuple, ShellBatch] = {}
        self._cache_limit = 32

    @classmethod
    def from_bundle(cls, b) -> "ShellIndex":
        base = E.EgoIndex.from_bundle(b)
        structures: dict[str, list[ShellEgo]] = {}
        for split in C.SPLITS:
            cache = b.caches[split]
            atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
            bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
            bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
            items: list[ShellEgo] = []
            for g, ego in enumerate(base.structures[split]):
                a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
                b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
                idx = bond_index[b0:b1]
                if a1 - a0 != int(ego.n_atoms) or b1 - b0 != int(ego.n_bonds):
                    raise RuntimeError(f"split {split} molecule {g}: ego/cache size mismatch")
                items.append(build_shell_ego(ego, idx[:, 0], idx[:, 1]))
            if len(items) != int(cache["n_molecules"]):
                raise RuntimeError(f"split {split}: ego count != molecule count")
            structures[split] = items
        return cls(structures, base=base)

    @classmethod
    def single(cls, se: ShellEgo) -> "ShellIndex":
        return cls({"train": [se]}, base=None)

    def _position(self, split: str, g: int) -> int:
        return int(g if self.row_map is None else self.row_map[int(g)])

    def build(self, split_key: int, rows: np.ndarray, device) -> ShellBatch:
        split = C.SPLITS[int(split_key)]
        rows = np.asarray(rows, dtype=np.int64)
        key = (int(split_key), rows.tobytes(), str(device))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        items = self.structures[split]
        node_parts, shell_parts, node_ego_parts = [], [], []
        root_parts, ego_root_parts = [], []
        src_parts, dst_parts, bond_parts, edge_ego_parts = [], [], [], []
        n1_parts, n2_parts = [], []
        node_off = bond_off = atom_off = ego_off = n_egos = 0
        for g in rows.tolist():
            se = items[self._position(split, g)]
            ego = se.ego
            node_parts.append(atom_off + ego.node_local)
            shell_parts.append(se.node_shell)
            node_ego_parts.append(ego_off + se.node_ego)
            starts = node_off + ego.ego_node_ptr[:-1]
            root_rows_local = node_off + ego.atom_root_row
            root_parts.append(root_rows_local)
            ego_root_parts.append(root_rows_local)  # one ego per atom, same order
            src_parts.append(starts[ego.edge_ego] + ego.edge_pos_src)
            dst_parts.append(starts[ego.edge_ego] + ego.edge_pos_dst)
            bond_parts.append(bond_off + ego.edge_bond_local)
            edge_ego_parts.append(ego_off + ego.edge_ego)
            n1_parts.append(se.ego_n1)
            n2_parts.append(se.ego_n2)
            node_off += int(ego.node_local.size)
            bond_off += int(ego.n_bonds)
            atom_off += int(ego.n_atoms)
            ego_off += int(ego.n_egos)
            n_egos += int(ego.n_egos)
        node_atom = np.concatenate(node_parts) if node_parts else np.zeros(0, np.int64)
        node_shell = np.concatenate(shell_parts) if shell_parts else np.zeros(0, np.int64)
        node_ego = np.concatenate(node_ego_parts) if node_ego_parts else np.zeros(0, np.int64)
        root_rows = np.concatenate(root_parts) if root_parts else np.zeros(0, np.int64)
        ego_root = np.concatenate(ego_root_parts) if ego_root_parts else np.zeros(0, np.int64)
        src = np.concatenate(src_parts) if src_parts else np.zeros(0, np.int64)
        dst = np.concatenate(dst_parts) if dst_parts else np.zeros(0, np.int64)
        bond = np.concatenate(bond_parts) if bond_parts else np.zeros(0, np.int64)
        edge_ego = np.concatenate(edge_ego_parts) if edge_ego_parts else np.zeros(0, np.int64)
        n1 = np.concatenate(n1_parts) if n1_parts else np.zeros(0, np.int64)
        n2 = np.concatenate(n2_parts) if n2_parts else np.zeros(0, np.int64)
        if root_rows.size != atom_off or ego_root.size != n_egos:
            raise RuntimeError(f"root rows {root_rows.size}/{ego_root.size} != atoms/egos {atom_off}/{n_egos}")
        if atom_off != n_egos:
            raise RuntimeError("HSFE requires exactly one ego per original atom")
        if node_atom.size and int(node_atom.max()) >= atom_off:
            raise RuntimeError("ego node points outside the batch atoms")
        if bond.size and int(bond.max()) >= bond_off:
            raise RuntimeError("ego edge points outside the batch bonds")
        out = ShellBatch(
            node_atom=torch.as_tensor(node_atom, dtype=torch.long, device=device),
            node_shell=torch.as_tensor(node_shell, dtype=torch.long, device=device),
            node_ego=torch.as_tensor(node_ego, dtype=torch.long, device=device),
            edge_index=torch.as_tensor(np.stack([src, dst]), dtype=torch.long, device=device),
            edge_bond=torch.as_tensor(bond, dtype=torch.long, device=device),
            edge_ego=torch.as_tensor(edge_ego, dtype=torch.long, device=device),
            root_rows=torch.as_tensor(root_rows, dtype=torch.long, device=device),
            ego_root_node=torch.as_tensor(ego_root, dtype=torch.long, device=device),
            ego_n1=torch.as_tensor(n1, dtype=torch.long, device=device),
            ego_n2=torch.as_tensor(n2, dtype=torch.long, device=device),
            n_atoms=int(atom_off),
            n_egos=int(n_egos),
            n_nodes=int(node_atom.size),
            n_edges=int(src.size),
        )
        if len(self._cache) >= self._cache_limit:
            self._cache.clear()
        self._cache[key] = out
        return out


def shell_statistics(index: ShellIndex) -> dict:
    """Small descriptive record (no scientific decision uses it)."""
    out: dict[str, dict] = {}
    for split in C.SPLITS:
        items = index.structures[split]
        nodes = sum(int(se.node_shell.size) for se in items)
        n1 = sum(int(se.ego_n1.sum()) for se in items)
        n2 = sum(int(se.ego_n2.sum()) for se in items)
        egos = sum(int(se.n_egos) for se in items)
        atoms = sum(int(se.n_atoms) for se in items)
        out[split] = {
            "n_molecules": len(items),
            "n_atoms": atoms,
            "n_egos": egos,
            "n_ego_nodes": nodes,
            "shell1_nodes": n1,
            "shell2_nodes": n2,
            "mean_ego_size": float(nodes / egos) if egos else 0.0,
            "mean_shell1": float(n1 / egos) if egos else 0.0,
            "mean_shell2": float(n2 / egos) if egos else 0.0,
        }
    return out
