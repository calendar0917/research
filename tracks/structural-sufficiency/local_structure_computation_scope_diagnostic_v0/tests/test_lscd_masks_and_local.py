"""Synthetic tests for masks and the ego-local descriptor path (no dataset)."""

from __future__ import annotations

import numpy as np
import pytest

import lscd_common as C
import lscd_ego as E


SPEC = C.feature_spec.lipo_v1_spec()


def _graph():
    # 6-ring 0-1-2-3-4-5-0, chain 5-6-7
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (5, 6), (6, 7)]
    atom_type = np.array([2, 2, 2, 2, 2, 2, 7, 2], dtype=np.int64)
    bond_type = np.array([4, 4, 4, 4, 4, 4, 1, 1], dtype=np.int64)
    charge = np.zeros(8, dtype=np.int64)
    hydro = np.array([0, 0, 0, 0, 0, 1, 2, 3], dtype=np.int64)
    stereo = np.zeros(len(bonds), dtype=np.int64)
    zeros_a = np.zeros((8, SPEC.atom_feat_dim), dtype=np.float32)
    zeros_b = np.zeros((len(bonds), SPEC.bond_feat_dim), dtype=np.float32)
    temp = C.MG.build_molecular_graph(
        atom_type=atom_type, bond_index=np.asarray(bonds), bond_type=bond_type,
        atom_feat=zeros_a, bond_feat=zeros_b, raw_atom_charge=charge,
        raw_atom_h=hydro, bond_stereo=stereo)
    analysis = C.MG.analyse_graph(temp)
    af = C.adapters.lipo_atom_features(atom_type, charge, hydro, analysis)
    bf = C.adapters.lipo_bond_features(bond_type, stereo, analysis)
    return C.MG.build_molecular_graph(
        atom_type=atom_type, bond_index=np.asarray(bonds), bond_type=bond_type,
        atom_feat=af, bond_feat=bf, raw_atom_charge=charge, raw_atom_h=hydro,
        bond_stereo=stereo)


def test_masks():
    raw_node = C.node_input_mask("RAW")
    raw_edge = C.edge_input_mask("RAW")
    assert int(raw_node.sum()) == 28
    assert int(raw_edge.sum()) == 5
    assert bool(raw_node[:28].all()) and not bool(raw_node[28:].any())
    assert bool(raw_edge[:5].all()) and not bool(raw_edge[5:].any())
    local_node = C.node_input_mask("LOCAL")
    local_edge = C.edge_input_mask("LOCAL")
    assert int(local_node.sum()) == 60
    assert int(local_edge.sum()) == 8
    assert not bool(local_edge[slice(*C.STEREO_SLICE)].any())
    ns_node = C.node_input_mask("INHERITED-NS")
    ns_edge = C.edge_input_mask("INHERITED-NS")
    assert int(ns_node.sum()) == 60
    assert int(ns_edge.sum()) == 8
    snv = C.reader_mask("SN-V")
    snd = C.reader_mask("SN-D")
    q = slice(*C.L.BLOCKS["learned_pooling"])
    g = slice(*C.L.BLOCKS["global"])
    assert int(snv.shape[0]) == 556
    assert not bool(snv[q].any()) and not bool(snv[g].any())
    assert bool(snd[q].all()) and not bool(snd[g].any())
    assert int(snv.sum()) == 128 * 3 + 2
    assert int(snd.sum()) == 128 * 4 + 2


def test_full_molecule_recovery():
    graph = _graph()
    out = E.full_molecule_check(graph, SPEC)
    assert out["atom_feat_max_abs_diff"] == 0.0
    assert out["atom_scalar_max_abs_diff"] == 0.0
    assert out["bond_feat_max_abs_diff"] == 0.0
    assert out["bond_feat_non_stereo_max_abs_diff"] == 0.0


def test_edge_positions_are_global_and_aligned():
    graph = _graph()
    local = E._local_molecule(graph, 2, SPEC)
    geom = local.geom
    assert int(local.edge_bond_pos.max()) < local.bond_feat.shape[0]
    for ego in range(geom.n_egos):
        e0, e1 = int(geom.ego_edge_ptr[ego]), int(geom.ego_edge_ptr[ego + 1])
        a0, a1 = int(geom.ego_node_ptr[ego]), int(geom.ego_node_ptr[ego + 1])
        ball = np.asarray(geom.node_local[a0:a1], dtype=np.int64)
        induced = E.induced_bond_ids(geom, ego)
        expected = E.ego_derived_features(graph, ball, induced, SPEC)
        directed = np.asarray(geom.edge_bond_local[e0:e1], dtype=np.int64)
        rank = np.searchsorted(expected["bond_ids"], directed)
        got = local.bond_feat[local.edge_bond_pos[e0:e1]]
        want = expected["bond_feat"][rank]
        assert np.array_equal(got, want)


def test_outside_edit_does_not_change_target_ego_features():
    graph = _graph()
    local = E._local_molecule(graph, 2, SPEC)
    root = 0
    a0, a1 = int(local.geom.ego_node_ptr[root]), int(local.geom.ego_node_ptr[root + 1])
    ball = np.asarray(local.geom.node_local[a0:a1], dtype=np.int64)
    induced = E.induced_bond_ids(local.geom, root)
    before = E.ego_derived_features(graph, ball, induced, SPEC)
    # add an outside-outside bond 3-7 and change atom 7's raw label
    u = np.append(graph.bond_u, 3)
    v = np.append(graph.bond_v, 7)
    bt = np.append(graph.bond_type, 1)
    bf = np.vstack([graph.bond_feat, np.zeros((1, graph.bond_feat.shape[1]), np.float32)])
    st = np.append(graph.bond_stereo, 0)
    at = np.asarray(graph.atom_type).copy()
    at[7] = 3
    feat = np.asarray(graph.atom_feat).copy()
    mod = C.MG.build_molecular_graph(
        atom_type=at, bond_index=np.stack([u, v], axis=1), bond_type=bt,
        atom_feat=feat, bond_feat=bf, raw_atom_charge=graph.raw_atom_charge,
        raw_atom_h=graph.raw_atom_h, bond_stereo=st)
    geom = C.SE.build_molecule_ego(mod.bond_u, mod.bond_v, mod.n_atoms, 2)
    a0m, a1m = int(geom.ego_node_ptr[root]), int(geom.ego_node_ptr[root + 1])
    ballm = np.asarray(geom.node_local[a0m:a1m], dtype=np.int64)
    inducedm = E.induced_bond_ids(geom, root)
    after = E.ego_derived_features(mod, ballm, inducedm, SPEC)
    assert np.array_equal(ball, ballm)
    assert E.induced_endpoint_set(graph, local.geom, root) == E.induced_endpoint_set(mod, geom, root)
    assert np.array_equal(before["atom_feat"], after["atom_feat"])
    assert np.array_equal(before["atom_scalar"], after["atom_scalar"])
    assert np.array_equal(before["bond_feat"], after["bond_feat"])


def test_root_label_change_moves_derived_features():
    graph = _graph()
    local = E._local_molecule(graph, 2, SPEC)
    before = local.node_feat[0]
    at = np.asarray(graph.atom_type).copy()
    at[0] = 3
    mod = C.MG.build_molecular_graph(
        atom_type=at, bond_index=np.stack([graph.bond_u, graph.bond_v], axis=1),
        bond_type=graph.bond_type, atom_feat=graph.atom_feat, bond_feat=graph.bond_feat,
        raw_atom_charge=graph.raw_atom_charge, raw_atom_h=graph.raw_atom_h,
        bond_stereo=graph.bond_stereo)
    after = E._local_molecule(mod, 2, SPEC).node_feat[0]
    assert not np.array_equal(before, after)
