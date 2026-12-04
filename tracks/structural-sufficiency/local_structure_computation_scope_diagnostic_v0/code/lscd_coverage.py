"""No-training structure-coverage analysis.

Uses the same ego geometry and the same original descriptor functions as the
LOCAL arm, but stores only aggregate statistics:

* radius-2 / radius-3 ego node and directed-edge count distributions;
* how often an ego-computed degree, ``log1p_n_d2``, ``log1p_n_paths2`` or ring
  field differs from the complete-molecule value, stratified by the atom's
  graph distance from the root (root / distance 1 / distance 2 / distance 3+);
* the fraction of real ring blocks (biconnected blocks with at least three
  edges, the inherited ring definition) that lie completely inside the root's
  ego for radius 2 and radius 3.

Only Train/Valid structures are read.  No target is used to select a field.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

import numpy as np

import lscd_common as C
import lscd_ego as E


SCALAR_FIELDS = (
    "log1p_n_d2", "log1p_n_paths2", "closure_ratio", "log1p_degree",
    "in_ring", "min_ring_size_over_8", "ring_bond_count_over_4",
    "is_terminal", "is_fused_or_spiro",
)
# offsets in the 51-dim atom_feat
DEGREE_SLICE = slice(28, 34)
IN_RING_OFFSET = 34
MIN_RING_SLICE = slice(35, 42)
RING_BOND_COUNT_OFFSET = 42
RING_BOND_FRACTION_OFFSET = 43
INCIDENT_SLICE = slice(44, 49)
TERMINAL_OFFSET = 49
FUSED_OFFSET = 50

STRATA = ("root", "d1", "d2", "d3plus")


def _stratum(d: int) -> str:
    if d <= 0:
        return "root"
    if d == 1:
        return "d1"
    if d == 2:
        return "d2"
    return "d3plus"


def _accum(store: dict, key, equal_row: bool, absdiff: float, delta: float) -> None:
    row = store[key]
    row["n"] += 1
    row["n_equal"] += int(bool(equal_row))
    row["sum_abs_diff"] += float(absdiff)
    row["n_lower"] += int(delta < 0)
    row["n_higher"] += int(delta > 0)


def _compare_row(store: dict, radius: int, field: str, stratum: str,
                 local: np.ndarray, full: np.ndarray) -> None:
    local = np.asarray(local, dtype=np.float64).reshape(-1)
    full = np.asarray(full, dtype=np.float64).reshape(-1)
    diff = local - full
    absdiff = float(np.max(np.abs(diff))) if diff.size else 0.0
    equal = bool(np.array_equal(local, full)) if diff.size else True
    _accum(store, (radius, field, stratum), equal, absdiff,
           float(diff[np.argmax(np.abs(diff))]) if diff.size else 0.0)


def run_coverage(b, *, splits=("train", "valid")) -> dict[str, Any]:
    field_store: dict[tuple[int, str, str], dict[str, float]] = defaultdict(
        lambda: {"n": 0, "n_equal": 0, "sum_abs_diff": 0.0, "n_lower": 0, "n_higher": 0})
    size_store: dict[tuple[int, str], dict[str, Any]] = {}
    ring_store: dict[tuple[int, int], dict[str, int]] = defaultdict(
        lambda: {"n": 0, "n_covered": 0})
    ring_overall: dict[int, dict[str, int]] = defaultdict(lambda: {"n": 0, "n_covered": 0})
    distribution: dict[tuple[int, str, str], dict[str, list[float]]] = defaultdict(
        lambda: {"local": [], "full": []})
    for radius in (2, 3):
        for split in splits:
            cache = b.caches[split]
            atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
            bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
            bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
            full_scalar = np.asarray(cache["atom_scalar"], dtype=np.float32)
            full_feat = np.asarray(cache["atom_feat"], dtype=np.float32)
            n_mol = int(cache["n_molecules"])
            nodes_hist: list[np.ndarray] = []
            edges_hist: list[np.ndarray] = []
            for g in range(n_mol):
                graph = C.adapters.lipo_row_to_graph(
                    C.CRD.raw_row(b.raw[split], g, int(b.row_ids[split][g])), g, b.spec)
                analysis = C.MG.analyse_graph(graph)
                geom = C.SE.build_molecule_ego(graph.bond_u, graph.bond_v, graph.n_atoms, radius)
                a_off = int(atom_ptr[g])
                nodes_hist.append(np.diff(geom.ego_node_ptr))
                edges_hist.append(np.diff(geom.ego_edge_ptr) // 2)
                for ego in range(geom.n_egos):
                    a0, a1 = int(geom.ego_node_ptr[ego]), int(geom.ego_node_ptr[ego + 1])
                    ball = np.asarray(geom.node_local[a0:a1], dtype=np.int64)
                    induced = E.induced_bond_ids(geom, ego)
                    feat = E.ego_derived_features(graph, ball, induced, b.spec)
                    root = ego
                    for pos, atom in enumerate(ball.tolist()):
                        d = int(analysis.dist[root, int(atom)])
                        stratum = _stratum(d)
                        full_row = a_off + int(atom)
                        for k, name in enumerate(SCALAR_FIELDS):
                            _compare_row(field_store, radius, name, stratum,
                                         feat["atom_scalar"][pos, k],
                                         full_scalar[full_row, k])
                            distribution[(radius, name, stratum)]["local"].append(
                                float(feat["atom_scalar"][pos, k]))
                            distribution[(radius, name, stratum)]["full"].append(
                                float(full_scalar[full_row, k]))
                        # decoded degree and the atom_feat ring/incident fields
                        local_deg = float(feat["atom_feat"][pos, DEGREE_SLICE].argmax())
                        full_deg = float(full_feat[full_row, DEGREE_SLICE].argmax())
                        _compare_row(field_store, radius, "degree_decoded", stratum,
                                     local_deg, full_deg)
                        _compare_row(field_store, radius, "in_ring_atom_feat", stratum,
                                     feat["atom_feat"][pos, IN_RING_OFFSET],
                                     full_feat[full_row, IN_RING_OFFSET])
                        _compare_row(field_store, radius, "min_ring_onehot", stratum,
                                     feat["atom_feat"][pos, MIN_RING_SLICE],
                                     full_feat[full_row, MIN_RING_SLICE])
                        _compare_row(field_store, radius, "ring_bond_count_over_4_atom_feat", stratum,
                                     feat["atom_feat"][pos, RING_BOND_COUNT_OFFSET],
                                     full_feat[full_row, RING_BOND_COUNT_OFFSET])
                        _compare_row(field_store, radius, "ring_bond_fraction", stratum,
                                     feat["atom_feat"][pos, RING_BOND_FRACTION_OFFSET],
                                     full_feat[full_row, RING_BOND_FRACTION_OFFSET])
                        _compare_row(field_store, radius, "incident_bond_class_fraction", stratum,
                                     feat["atom_feat"][pos, INCIDENT_SLICE],
                                     full_feat[full_row, INCIDENT_SLICE])
                        _compare_row(field_store, radius, "is_terminal_atom_feat", stratum,
                                     feat["atom_feat"][pos, TERMINAL_OFFSET],
                                     full_feat[full_row, TERMINAL_OFFSET])
                        _compare_row(field_store, radius, "is_fused_or_spiro_atom_feat", stratum,
                                     feat["atom_feat"][pos, FUSED_OFFSET],
                                     full_feat[full_row, FUSED_OFFSET])
                # ring-block coverage (inherited biconnected-block definition)
                for block in analysis.block_records:
                    if not block["is_ring_block"]:
                        continue
                    atoms = np.asarray(block["atoms"], dtype=np.int64)
                    size = int(atoms.size)
                    bucket = size if size <= 6 else 7
                    for root in atoms.tolist():
                        b0, b1 = int(geom.ego_node_ptr[root]), int(geom.ego_node_ptr[root + 1])
                        ball = set(int(x) for x in geom.node_local[b0:b1])
                        covered = bool(all(int(x) in ball for x in atoms.tolist()))
                        ring_store[(radius, bucket)]["n"] += 1
                        ring_store[(radius, bucket)]["n_covered"] += int(covered)
                        ring_overall[radius]["n"] += 1
                        ring_overall[radius]["n_covered"] += int(covered)
            all_nodes = np.concatenate(nodes_hist) if nodes_hist else np.zeros(0, np.int64)
            all_edges = np.concatenate(edges_hist) if edges_hist else np.zeros(0, np.int64)
            size_store[(radius, split)] = {
                "n_egos": int(all_nodes.size),
                "ego_nodes_mean": float(all_nodes.mean()) if all_nodes.size else 0.0,
                "ego_nodes_median": float(np.median(all_nodes)) if all_nodes.size else 0.0,
                "ego_nodes_max": int(all_nodes.max()) if all_nodes.size else 0,
                "ego_nodes_total": int(all_nodes.sum()),
                "ego_bonds_mean": float(all_edges.mean()) if all_edges.size else 0.0,
                "ego_bonds_max": int(all_edges.max()) if all_edges.size else 0,
                "ego_bonds_total": int(all_edges.sum()),
                "node_histogram": {str(int(k)): int(v) for k, v in
                                   zip(*np.unique(all_nodes, return_counts=True))},
                "bond_histogram": {str(int(k)): int(v) for k, v in
                                   zip(*np.unique(all_edges, return_counts=True))},
            }
            C.log(f"coverage: radius {radius} {split} done")
    fields = []
    for (radius, field, stratum), row in sorted(field_store.items()):
        n = int(row["n"])
        fields.append({
            "radius": int(radius), "field": field, "stratum": stratum,
            "n": n,
            "n_equal": int(row["n_equal"]),
            "fraction_equal": float(row["n_equal"] / n) if n else None,
            "mean_abs_diff": float(row["sum_abs_diff"] / n) if n else None,
            "fraction_local_lower": float(row["n_lower"] / n) if n else None,
            "fraction_local_higher": float(row["n_higher"] / n) if n else None,
        })
    rings = []
    for radius in (2, 3):
        for bucket in sorted({k[1] for k in ring_store if k[0] == radius}):
            row = ring_store[(radius, bucket)]
            rings.append({
                "radius": int(radius),
                "ring_block_atoms": ("7+" if bucket == 7 else str(bucket)),
                "n_root_in_ring_block": int(row["n"]),
                "n_fully_inside_ego": int(row["n_covered"]),
                "fraction_fully_inside": (float(row["n_covered"] / row["n"])
                                          if row["n"] else None),
            })
        row = ring_overall[radius]
        rings.append({
            "radius": int(radius), "ring_block_atoms": "all",
            "n_root_in_ring_block": int(row["n"]),
            "n_fully_inside_ego": int(row["n_covered"]),
            "fraction_fully_inside": (float(row["n_covered"] / row["n"])
                                      if row["n"] else None),
        })
    dist = {}
    for (radius, name, stratum), values in distribution.items():
        loc = np.asarray(values["local"], dtype=np.float64)
        full = np.asarray(values["full"], dtype=np.float64)
        dist[f"r{radius}_{name}_{stratum}"] = {
            "n": int(loc.size),
            "local_mean": float(loc.mean()) if loc.size else None,
            "local_std": float(loc.std()) if loc.size else None,
            "full_mean": float(full.mean()) if full.size else None,
            "full_std": float(full.std()) if full.size else None,
            "local_min": float(loc.min()) if loc.size else None,
            "local_max": float(loc.max()) if loc.size else None,
        }
    return {
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "splits": list(splits),
        "test_accessed": False,
        "definition": ("ego-computed value = original lipo_v1 definition evaluated on the "
                       "induced radius-r subgraph of the root; complete = the inherited "
                       "molecule-level cache value; ring blocks = biconnected components "
                       "with at least three edges"),
        "ego_sizes": {f"r{radius}_{split}": size_store[(radius, split)]
                      for radius, split in size_store},
        "field_comparisons": fields,
        "ring_block_coverage": rings,
        "scalar_distribution": dist,
    }
