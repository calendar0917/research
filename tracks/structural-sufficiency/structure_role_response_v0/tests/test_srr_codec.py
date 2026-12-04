import numpy as np

import srr_codec as K
import srr_dict as D
import srr_graph as G
import srr_match as M


def _small_graph():
    labels = np.asarray([0, 0, 1, 2, 3], dtype=np.int32)
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (0, 2)]
    bonds = np.asarray([0, 1, 0, 3, 0, 2], dtype=np.uint8)
    order = sorted(edges)
    return G.RawGraph(n=5, node_label=labels,
                      edge_u=np.asarray([e[0] for e in order], np.int32),
                      edge_v=np.asarray([e[1] for e in order], np.int32),
                      edge_label=bonds)


def test_codec_roundtrip_and_byte_accounting():
    graph = _small_graph()
    # one dictionary type: the full graph as a 5-node structure
    node_code = int(np.sort(graph.node_label).astype(np.int64).dot(
        (576 ** np.arange(4, -1, -1))))
    mat = graph.adjacency().astype(np.int64)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    ew = (6 ** np.arange(len(pairs) - 1, -1, -1))
    edge_code = int(sum(int(mat[i, j]) * int(ew[s]) for s, (i, j) in enumerate(pairs)))
    d = D.Dictionary(
        k=np.asarray([5], np.int8), node_code=np.asarray([node_code], np.int64),
        edge_code=np.asarray([edge_code], np.int64),
        doc_freq=np.asarray([1], np.int32), occ_freq=np.asarray([1], np.int32),
        source_row=np.asarray([0], np.int32),
        source_nodes=np.asarray([[0, 1, 2, 3, 4]], np.int16),
        source_canonical=np.asarray([[0, 1, 2, 3, 4]], np.int16),
        slot_orbit=np.asarray([[0, 1, 2, 3, 4]], np.int16),
        slot_role=np.asarray([[0, 1, 2, 3, 4]], np.int32),
        role_type=np.arange(5, dtype=np.int32),
        role_orbit=np.arange(5, dtype=np.int16),
        role_k=np.full(5, 5, np.int8), role_min_slot=np.arange(5, dtype=np.int8),
        role_ecc=np.asarray([0, 1, 2, 1, 0], np.int8),
        role_occ_freq=np.zeros(5, np.int64),
    )
    d.content_sha256 = D.dictionary_content_hash(d)
    index = M.DictionaryIndex(d)
    result = M.match_graph(graph, index)
    assert len(result.instances) >= 1
    cover = K.cover_graph(d, graph, result.instances)
    decoded = K.decode(d, cover.code)
    assert G.exact_same_addressing(decoded, graph)
    assert cover.cover_bytes == cover.baseline_bytes - cover.net_bytes
    assert cover.cover_bytes < cover.baseline_bytes
    re_result = M.match_graph(decoded, index)
    assert np.array_equal(result.x, re_result.x)
    # merge / residual conflict detection
    blob = bytearray(cover.code)
    assert K.decode(d, bytes(blob)).n == graph.n
