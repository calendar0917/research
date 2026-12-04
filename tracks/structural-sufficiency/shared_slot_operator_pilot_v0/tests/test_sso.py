"""Focused tests for the shared-slot-operator pilot (CPU only, tiny inputs)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import sso_common as C  # noqa: E402
import sso_shared as S  # noqa: E402


def _random_connected(k: int, rng, p: float = 0.6) -> np.ndarray:
    adj = np.zeros((k, k), dtype=np.uint8)
    order = rng.permutation(k)
    for i in range(1, k):
        a, b = int(order[i]), int(order[rng.integers(0, i)])
        adj[a, b] = adj[b, a] = 1
    for i in range(k):
        for j in range(i + 1, k):
            if adj[i, j] == 0 and rng.random() < p:
                adj[i, j] = adj[j, i] = 1
    return adj


def _brute_code(adj: np.ndarray, root: int) -> tuple[int, np.ndarray]:
    k = adj.shape[0]
    pairs = S.PAIRS[k]
    best = None
    for perm in itertools.permutations(range(k)):
        perm = list(perm)
        if perm[0] != root:
            continue
        code = 0
        for e, (i, j) in enumerate(pairs):
            if adj[perm[i], perm[j]]:
                code |= 1 << e
        if best is None or code < best[0]:
            best = (code, np.asarray(perm, dtype=np.int64))
    return best


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_canonical_rooted_topology_matches_brute_force(k):
    rng = np.random.default_rng(7 * k)
    for _ in range(12):
        adj = _random_connected(k, rng)
        for root in range(k):
            codes, perms = S.canonical_rooted_topology(adj[None] > 0, root)
            ref_code, ref_perm = _brute_code(adj, root)
            assert int(codes[0]) == int(ref_code)
            assert perms[0, 0] == root
            canon = adj[np.ix_(perms[0], perms[0])]
            assert int(np.array_equal(canon, canon.T))
            # canonical code round-trips
            assert int((S.decode_topology(k, int(codes[0])) == canon.astype(int)).all())


def test_canonical_form_is_relabeling_invariant():
    rng = np.random.default_rng(11)
    for k in (3, 4, 5):
        for _ in range(8):
            adj = _random_connected(k, rng)
            root = int(rng.integers(0, k))
            code, _ = S.canonical_rooted_topology(adj[None] > 0, root)
            for _ in range(3):
                perm = rng.permutation(k)
                new = np.zeros_like(adj)
                new[np.ix_(perm, perm)] = adj
                new_root = int(perm[root])
                other, _ = S.canonical_rooted_topology(new[None] > 0, new_root)
                assert int(other[0]) == int(code[0])


def test_rooted_automorphisms_match_bruteforce():
    rng = np.random.default_rng(23)
    for k in (1, 2, 3, 4, 5):
        for _ in range(10):
            adj = _random_connected(k, rng)
            got = S.rooted_automorphisms(adj)
            want = []
            for perm in itertools.permutations(range(k)):
                if perm[0] != 0:
                    continue
                p = np.asarray(perm, dtype=np.int64)
                if np.array_equal(adj[np.ix_(p, p)], adj):
                    want.append(perm)
            assert {tuple(x) for x in got.tolist()} == {tuple(x) for x in want}


def test_automorphism_average_is_invariant():
    torch = pytest.importorskip("torch")
    device = torch.device("cpu")
    # 3-node path rooted at the middle node: automorphism swaps the two leaves
    # canonical rooted form: root at slot 0, edges (0,1) and (0,2)
    code = 0b011
    template = S.build_templates(np.asarray([3], dtype=np.int8),
                                 np.asarray([code], dtype=np.int64))
    assert int(template["n_aut"][0]) == 2
    init = S.init_parameters(template, seed=0)
    model = S.build_model(template, init, device).eval()
    labels = np.asarray([[3, 40, 91], [3, 91, 40]], dtype=np.int64)
    bonds = np.asarray([[1, 1, 0], [1, 1, 0]], dtype=np.int64)
    with torch.no_grad():
        a = model.instance_response(0, torch.as_tensor(labels),
                                    torch.as_tensor(bonds)).numpy()
    assert np.allclose(a[0], a[1], atol=1e-6)


def test_attributed_key_is_invariant_under_automorphism():
    # canonical rooted form: root at slot 0, edges (0,1) and (0,2)
    code = 0b011
    template = S.build_templates(np.asarray([3], dtype=np.int8),
                                 np.asarray([code], dtype=np.int64))
    labels = np.asarray([[3, 40, 91], [3, 91, 40]], dtype=np.int64)
    bonds = np.asarray([[1, 1, 0], [1, 1, 0]], dtype=np.int64)
    lab, bond = S.attributed_rooted_keys(template, 0, labels, bonds)
    assert int(lab[0]) == int(lab[1]) and int(bond[0]) == int(bond[1])


def test_instance_enumeration_root_distance_and_dedupe():
    data = C.raw_data()
    graphs = C.SG.all_graphs(data, "train")[:6]
    rec = S.enumerate_split(graphs, log_every=0)
    seen = set()
    template = S.build_templates(rec["k"], rec["code"])
    lookup = {(int(k), int(c)): t for t, (k, c) in
              enumerate(template["unique_keys"].tolist())}
    labels = np.concatenate([g.node_label.astype(np.int64) for g in graphs])
    payload, _ = S.build_cache(template, rec,
                               {"k": np.zeros(0, np.int8),
                                "code": np.zeros(0, np.int64),
                                "root": np.zeros(0, np.int64),
                                "nodes": np.zeros((0, 5), np.int16),
                                "bonds": np.zeros((0, 10), np.int8),
                                "atom_ptr": np.asarray([0], dtype=np.int64)},
                               {"train": labels, "valid": labels}, lookup)
    checks = S.validate_instances(payload, {"train": graphs, "valid": []},
                                  max_check=None)
    assert checks["splits"]["train"]["passes"]
    for i in range(int(rec["k"].size)):
        key = (tuple(sorted(rec["nodes"][i, : int(rec["k"][i])].tolist())),
               int(rec["root"][i]))
        assert key not in seen
        seen.add(key)
    # every recorded root is slot 0 of its canonical instance
    assert np.array_equal(rec["nodes"][:, 0], rec["root"])
    assert checks["splits"]["train"]["bad_root_distance"] == 0


def test_linear_solve_matches_dense_lstsq():
    import scipy.sparse as sp
    import sso_xprobe as XP

    rng = np.random.default_rng(5)
    n, p = 400, 12
    rows, cols = np.nonzero(rng.random((n, p)) < 0.2)
    vals = rng.integers(1, 3, size=rows.size)
    x = sp.csr_matrix((vals, (rows, cols)), shape=(n, C.ROLE_COUNT_DIM))
    target = rng.normal(size=(n, C.K_RESPONSE))
    srr = {
        "train_x_csr_ptr": x.indptr.astype(np.int64),
        "train_x_csr_col": x.indices.astype(np.int64),
        "train_x_csr_val": x.data.astype(np.int64).astype(np.uint16),
        "train_x": np.zeros((0, 0), dtype=np.uint16),
    }
    out = XP.linear_solve(srr, target)
    aug = np.concatenate([x.toarray(), np.ones((n, 1))], axis=1)
    ref = np.linalg.lstsq(aug, target, rcond=None)[0]
    got = np.concatenate([out["A"], out["b"].reshape(1, -1)], axis=0)
    assert np.allclose(got, ref, atol=1e-8)
    assert out["converged"]


def test_payload_has_only_whitelisted_identity():
    # the operator input is exactly the RAW atom/bond identity one-hot
    assert C.ATOM_TYPE_DIM + C.CHARGE_DIM + C.H_DIM == C.NODE_ATTR_DIM == 28
    assert C.BOND_DIM == 5
    assert abs(C.NODE_ONE_HOT_SCALE - 1.0 / np.sqrt(3.0)) < 1e-12
    assert C.RANK == 16
