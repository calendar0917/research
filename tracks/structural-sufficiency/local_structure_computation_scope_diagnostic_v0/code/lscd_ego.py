"""Ego geometry and ego-local derived descriptors.

Two pieces:

``build_geometry_index(b, radius)``
    The exact inherited radius-``r`` induced ego construction
    (``seb_ego.build_molecule_ego``) for both splits.  Used unchanged by every
    non-LOCAL arm, including ``RAW-R3-s1`` with ``radius=3``.

``build_local_index(b, radius=2)``
    The same geometry plus every atom/bond input descriptor recomputed from
    **only** the current root ego: the induced subgraph on the ball
    ``B_r(v)``, all real physical bonds with both endpoints in the ball, and the
    allowed raw labels of those atoms/bonds.  The descriptor functions are the
    original definitions, called on the subgraph's own ``GraphAnalysis``:

        adapters.lipo_atom_features      -> 51 atom feature columns
        adapters.lipo_bond_features      -> 13 bond feature columns
        lcrc_data._atom_scalars          -> 9 atom scalar columns

    The molecule-level cached arrays are never read for the descriptor values.
    Only the raw label tables (atom class, charge, hydrogen count, bond class,
    bond stereo) are shared across egos, because they are per-atom/per-bond
    labels rather than graph-derived statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import lscd_common as C


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------


def build_geometry_index(b, radius: int) -> C.SE.EgoIndex:
    structures: dict[str, list[C.SE.MoleculeEgo]] = {}
    for split in C.SPLITS:
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
        items: list[C.SE.MoleculeEgo] = []
        for g in range(int(cache["n_molecules"])):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
            idx = bond_index[b0:b1]
            items.append(C.SE.build_molecule_ego(idx[:, 0], idx[:, 1], a1 - a0, int(radius)))
        structures[split] = items
    return C.SE.EgoIndex(structures)


# ---------------------------------------------------------------------------
# LOCAL: descriptor recomputation inside one ego
# ---------------------------------------------------------------------------


def ego_derived_features(graph: C.MG.MolecularGraph, ball: np.ndarray,
                         induced_bonds: np.ndarray, spec) -> dict[str, np.ndarray]:
    """Recompute the lipo_v1 atom/bond descriptors on one induced ego graph.

    ``ball`` is sorted molecule-local atom ids.  ``induced_bonds`` are the
    molecule-local physical-bond ids whose two endpoints are in the ball.
    Returns arrays aligned to ``ball`` / ``induced_bonds``.
    """
    ball = np.asarray(ball, dtype=np.int64)
    induced = np.asarray(induced_bonds, dtype=np.int64)
    n = int(graph.n_atoms)
    pos = np.full(n, -1, dtype=np.int64)
    pos[ball] = np.arange(ball.size, dtype=np.int64)
    u_full = np.asarray(graph.bond_u, dtype=np.int64)[induced]
    v_full = np.asarray(graph.bond_v, dtype=np.int64)[induced]
    if np.any(pos[u_full] < 0) or np.any(pos[v_full] < 0):
        raise RuntimeError("induced bond endpoint outside the ego ball")
    u = pos[u_full]
    v = pos[v_full]
    # canonical (u < v) order inside the ego; the inherited molecule bond list is
    # already sorted by (u, v), so this is a stable re-indexing only.
    order = np.lexsort((v, u))
    u, v = u[order], v[order]
    bond_ids = induced[order]
    if np.any(u >= v):
        raise RuntimeError("ego bond list is not canonical")
    bond_type = np.asarray(graph.bond_type)[bond_ids]
    stereo = np.asarray(graph.bond_stereo)[bond_ids]
    atom_type = np.asarray(graph.atom_type)[ball]
    charge = np.asarray(graph.raw_atom_charge)[ball]
    hydrogens = np.asarray(graph.raw_atom_h)[ball]

    zeros_a = np.zeros((ball.size, spec.atom_feat_dim), dtype=np.float32)
    zeros_b = np.zeros((induced.size, spec.bond_feat_dim), dtype=np.float32)
    temp = C.MG.build_molecular_graph(
        atom_type=atom_type,
        bond_index=np.stack([u, v], axis=1) if u.size else np.zeros((0, 2), np.int64),
        bond_type=bond_type,
        atom_feat=zeros_a,
        bond_feat=zeros_b,
        raw_atom_charge=charge,
        raw_atom_h=hydrogens,
        bond_stereo=stereo,
        molecule_id=str(graph.molecule_id),
    )
    analysis = C.MG.analyse_graph(temp)
    atom_feat = C.adapters.lipo_atom_features(
        temp.atom_type, temp.raw_atom_charge, temp.raw_atom_h, analysis)
    bond_feat = C.adapters.lipo_bond_features(temp.bond_type, temp.bond_stereo, analysis)
    s2 = C.MG.enumerate_s2(temp.atom_type, analysis.adj, spec.n_bond_types, analysis.dist)
    atom_scalar = C.lcrc_data._atom_scalars(temp, analysis, s2, spec)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size, dtype=np.int64)
    return {
        "atom_feat": np.ascontiguousarray(atom_feat, dtype=np.float32),
        "atom_scalar": np.ascontiguousarray(atom_scalar, dtype=np.float32),
        "bond_feat": np.ascontiguousarray(bond_feat[inverse], dtype=np.float32),
        "bond_u": u,
        "bond_v": v,
        "bond_ids": bond_ids,
        "n_components": int(analysis.n_components),
    }


@dataclass
class LocalMolecule:
    """Per-molecule ego geometry plus ego-local descriptor arrays."""

    geom: C.SE.MoleculeEgo
    node_feat: np.ndarray      # (E_node, 51) float32
    node_scalar: np.ndarray    # (E_node, 9)  float32
    bond_feat: np.ndarray      # (E_bond, 13) float32, ego-local physical bonds
    edge_bond_pos: np.ndarray  # (E_dir,) index into bond_feat for every directed edge
    ball_sizes: np.ndarray
    edge_counts: np.ndarray    # induced physical bonds per ego


def _local_molecule(graph: C.MG.MolecularGraph, radius: int, spec) -> LocalMolecule:
    geom = C.SE.build_molecule_ego(graph.bond_u, graph.bond_v, graph.n_atoms, int(radius))
    node_feat_parts: list[np.ndarray] = []
    scalar_parts: list[np.ndarray] = []
    bond_parts: list[np.ndarray] = []
    edge_pos = np.zeros(int(geom.edge_bond_local.size), dtype=np.int64)
    ball_sizes = np.zeros(geom.n_egos, dtype=np.int64)
    edge_counts = np.zeros(geom.n_egos, dtype=np.int64)
    bond_offset = 0
    for ego in range(geom.n_egos):
        a0, a1 = int(geom.ego_node_ptr[ego]), int(geom.ego_node_ptr[ego + 1])
        ball = np.asarray(geom.node_local[a0:a1], dtype=np.int64)
        e0, e1 = int(geom.ego_edge_ptr[ego]), int(geom.ego_edge_ptr[ego + 1])
        directed_bonds = np.asarray(geom.edge_bond_local[e0:e1], dtype=np.int64)
        induced = np.unique(directed_bonds)
        if induced.size * 2 != directed_bonds.size:
            raise RuntimeError("ego directed edges are not two copies of each induced bond")
        counts = np.bincount(np.searchsorted(induced, directed_bonds), minlength=induced.size)
        if not bool(np.all(counts == 2)):
            raise RuntimeError("ego directed edges are not two copies of each induced bond")
        feat = ego_derived_features(graph, ball, induced, spec)
        node_feat_parts.append(feat["atom_feat"])
        scalar_parts.append(feat["atom_scalar"])
        bond_parts.append(feat["bond_feat"])
        # map every directed edge to the global position of its induced bond
        rank = np.searchsorted(feat["bond_ids"], directed_bonds)
        if not np.array_equal(feat["bond_ids"][rank], directed_bonds):
            raise RuntimeError("directed edge does not map to an induced bond")
        edge_pos[e0:e1] = bond_offset + rank
        bond_offset += int(induced.size)
        ball_sizes[ego] = ball.size
        edge_counts[ego] = induced.size
    return LocalMolecule(
        geom=geom,
        node_feat=np.concatenate(node_feat_parts, axis=0),
        node_scalar=np.concatenate(scalar_parts, axis=0),
        bond_feat=np.concatenate(bond_parts, axis=0),
        edge_bond_pos=edge_pos,
        ball_sizes=ball_sizes,
        edge_counts=edge_counts,
    )


def build_local_index(b, radius: int = 2) -> "EgoIndexLocal":
    structures: dict[str, list[LocalMolecule]] = {}
    for split in C.SPLITS:
        cache = b.caches[split]
        n_mol = int(cache["n_molecules"])
        items: list[LocalMolecule] = []
        for g in range(n_mol):
            row = C.CRD.raw_row(b.raw[split], g, int(b.row_ids[split][g]))
            graph = C.adapters.lipo_row_to_graph(row, g, b.spec)
            items.append(_local_molecule(graph, radius, b.spec))
        structures[split] = items
        C.log(f"LOCAL: {split} descriptors built for {n_mol} molecules "
              f"({int(sum(it.geom.node_local.size for it in items))} ego nodes)")
    return EgoIndexLocal(structures)


class LocalEgoBatch:
    """The inherited ``EgoBatch`` plus ego-row descriptor tensors."""

    def __init__(self, base: C.SE.EgoBatch, node_feat: torch.Tensor,
                 node_scalar: torch.Tensor, edge_feat: torch.Tensor) -> None:
        self.base = base
        self.node_feat = node_feat
        self.node_scalar = node_scalar
        self.edge_feat = edge_feat

    def __getattr__(self, name: str):
        return getattr(self.base, name)


class EgoIndexLocal(C.SE.EgoIndex):
    """Radius-2 ego geometry with ego-local descriptor features.

    Geometry assembly is the inherited ``EgoIndex.build`` output; the feature
    tensors are concatenated in the same molecule/ego/node order, so row ``i``
    of ``node_feat`` belongs to row ``i`` of ``node_atom``.
    """

    def __init__(self, structures: Mapping[str, list[LocalMolecule]]) -> None:
        super().__init__({split: [it.geom for it in items]
                          for split, items in structures.items()})
        self.local = {split: list(items) for split, items in structures.items()}
        self._local_cache: dict[tuple, LocalEgoBatch] = {}

    def build(self, split_key: int, rows: np.ndarray, device) -> LocalEgoBatch:
        rows = np.asarray(rows, dtype=np.int64)
        key = (int(split_key), rows.tobytes(), str(device))
        cached = self._local_cache.get(key)
        if cached is not None:
            return cached
        base = super().build(split_key, rows, device)
        split = C.SPLITS[int(split_key)]
        node_feat, node_scalar, edge_feat = [], [], []
        for g in rows.tolist():
            st = self.local[split][self._position(split, g)]
            node_feat.append(st.node_feat)
            node_scalar.append(st.node_scalar)
            edge_feat.append(st.bond_feat[st.edge_bond_pos])
        out = LocalEgoBatch(
            base,
            torch.as_tensor(np.concatenate(node_feat, axis=0), dtype=torch.float32, device=device),
            torch.as_tensor(np.concatenate(node_scalar, axis=0), dtype=torch.float32, device=device),
            torch.as_tensor(np.concatenate(edge_feat, axis=0), dtype=torch.float32, device=device),
        )
        if out.node_feat.shape[0] != base.n_nodes:
            raise RuntimeError("LOCAL node features do not align with the ego node rows")
        if out.edge_feat.shape[0] != base.n_edges:
            raise RuntimeError("LOCAL edge features do not align with the directed edge rows")
        if len(self._local_cache) >= self._cache_limit:
            self._local_cache.clear()
        self._local_cache[key] = out
        return out


# ---------------------------------------------------------------------------
# statistics helpers (coverage analysis / correctness checks)
# ---------------------------------------------------------------------------


def ego_ball_sets(geom: C.SE.MoleculeEgo) -> list[np.ndarray]:
    return [np.asarray(geom.node_local[geom.ego_node_ptr[e]:geom.ego_node_ptr[e + 1]],
                       dtype=np.int64)
            for e in range(geom.n_egos)]


def induced_bond_ids(geom: C.SE.MoleculeEgo, ego: int) -> np.ndarray:
    e0, e1 = int(geom.ego_edge_ptr[ego]), int(geom.ego_edge_ptr[ego + 1])
    return np.unique(np.asarray(geom.edge_bond_local[e0:e1], dtype=np.int64))


def induced_endpoint_set(graph: C.MG.MolecularGraph, geom: C.SE.MoleculeEgo,
                         ego: int) -> set[tuple[int, int]]:
    """Induced bonds of one ego as molecule atom-id endpoint pairs."""
    ids = induced_bond_ids(geom, ego)
    u = np.asarray(graph.bond_u, dtype=np.int64)[ids]
    v = np.asarray(graph.bond_v, dtype=np.int64)[ids]
    return {(int(min(a, b)), int(max(a, b))) for a, b in zip(u.tolist(), v.tolist())}


def full_molecule_check(graph: C.MG.MolecularGraph, spec) -> dict[str, Any]:
    """Recompute on the complete molecule and compare with the inherited arrays."""
    ball = np.arange(graph.n_atoms, dtype=np.int64)
    induced = np.arange(graph.n_bonds, dtype=np.int64)
    feat = ego_derived_features(graph, ball, induced, spec)
    mol = C.lcrc_data.build_molecule(graph, spec)
    return {
        "atom_feat_max_abs_diff": float(np.max(np.abs(feat["atom_feat"] - graph.atom_feat)))
        if graph.atom_feat.size else 0.0,
        "atom_scalar_max_abs_diff": float(np.max(np.abs(feat["atom_scalar"] - mol["atom_scalar"])))
        if mol["atom_scalar"].size else 0.0,
        "bond_feat_max_abs_diff": float(np.max(np.abs(feat["bond_feat"] - graph.bond_feat)))
        if graph.bond_feat.size else 0.0,
        "bond_feat_non_stereo_max_abs_diff": float(
            np.max(np.abs(feat["bond_feat"][:, :8] - graph.bond_feat[:, :8])))
        if graph.bond_feat.size else 0.0,
    }
