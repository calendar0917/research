import itertools
import numpy as np

import srr_enum as E
import srr_graph as G


def _graph(n, edges, labels=None, bonds=None):
    labels = np.arange(n, dtype=np.int32) if labels is None else np.asarray(labels, np.int32)
    bonds = np.zeros(len(edges), np.uint8) if bonds is None else np.asarray(bonds, np.uint8)
    e = sorted(tuple(sorted(x)) for x in edges)
    return G.RawGraph(n=n, node_label=labels,
                      edge_u=np.asarray([x[0] for x in e], np.int32),
                      edge_v=np.asarray([x[1] for x in e], np.int32),
                      edge_label=bonds)


def test_connected_enumeration_and_keys_match_bruteforce():
    rng = np.random.default_rng(1703)
    for trial in range(20):
        n = int(rng.integers(4, 9))
        edges = []
        for v in range(1, n):
            edges.append((int(rng.integers(0, v)), v))
        for _ in range(int(rng.integers(0, n))):
            u, v = sorted(int(x) for x in rng.choice(n, 2, replace=False))
            if (u, v) not in edges:
                edges.append((u, v))
        labels = rng.integers(0, 4, size=n)
        bonds = rng.integers(0, 4, size=len(edges))
        graph = _graph(n, edges, labels, bonds)
        nbr = graph.neighbour_lists()
        for k in range(1, min(5, n) + 1):
            got = E.connected_subsets(nbr, k, n)
            ref = E.brute_force_connected_subsets(n, edges, k)
            assert {tuple(r) for r in got} == {tuple(r) for r in ref}
            for row in got[:25]:
                assert E.canonical_key(graph, row.tolist()) == E.brute_force_key(graph, row.tolist())


def test_symmetric_ring_and_path_keys():
    # 5-cycle with all identical labels: 5 rotations / 10 automorphisms
    ring = _graph(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], [0] * 5)
    labels = ring.node_label
    mat = ring.adjacency()
    table = E.role_table(labels, mat)
    assert len(table["automorphisms"]) == 10
    assert len(table["orbits"]) == 1
    assert table["orbits"][0]["eligible"] is True  # C5 diameter 2 from every node
    # a path is not a ring; endpoints have ecc 4, centre ecc 2
    path = _graph(5, [(0, 1), (1, 2), (2, 3), (3, 4)], [0] * 5)
    ptable = E.role_table(path.node_label, path.adjacency())
    assert len(ptable["orbits"]) == 3
    assert ptable["eccentricity"].tolist() == [4, 3, 2, 3, 4]
    eligible = [o for o in ptable["orbits"] if o["eligible"]]
    assert len(eligible) == 1  # only the centre


def test_canonical_key_invariant_under_renumbering():
    rng = np.random.default_rng(7)
    graph = _graph(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 3)],
                   [0, 0, 1, 1, 0, 1], [0, 1, 0, 3, 0, 2, 1])
    for _ in range(10):
        perm = rng.permutation(graph.n)
        moved = graph.permuted(perm)
        nbr_a = graph.neighbour_lists(); nbr_b = moved.neighbour_lists()
        for k in range(1, 6):
            a = sorted(tuple(sorted(x)) for x in E.connected_subsets(nbr_a, k, graph.n))
            b = sorted(tuple(sorted(x)) for x in E.connected_subsets(nbr_b, k, moved.n))
            ka = sorted(E.canonical_key(graph, list(x)) for x in a)
            kb = sorted(E.canonical_key(moved, list(x)) for x in b)
            assert ka == kb
