"""Fast CPU tests for the SOAN v0 structural/assembly invariants.

These tests use a small slice of the official PyG ZINC train/valid split.  They
are skipped when the local data directory is absent (fresh CI clone).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parent / "code"
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

import soan_batch as B  # noqa: E402
import soan_checks as K  # noqa: E402
import soan_common as C  # noqa: E402
import soan_data as D  # noqa: E402
import soan_model as M  # noqa: E402

pytestmark = pytest.mark.slow

if not (C.ZINC_ROOT / "subset").exists():
    pytest.skip("official ZINC data not present", allow_module_level=True)


@pytest.fixture(scope="module")
def tiny():
    C.configure_fp32()
    catalog = D.TypeCatalog()
    train = D.build_split("train", catalog, limit=12, verbose=False)
    catalog.n_train_types = catalog.n_types
    valid = D.build_split("valid", catalog, limit=6, verbose=False)
    support = np.bincount(
        np.asarray(train["inst_type"], dtype=np.int64),
        minlength=int(catalog.n_types),
    )[: int(catalog.n_types)].astype(np.int32)
    payload = catalog.to_payload(support_train=support)
    a_r = torch.as_tensor(D.frozen_group_means(train), dtype=torch.float32)
    return train, valid, payload, a_r


def test_parameter_count_and_shared_state():
    flat = M.build_model("flat", seed=0)
    soan = M.build_model("soan", seed=0)
    assert sum(p.numel() for p in flat.parameters()) == 512753
    assert sum(p.numel() for p in soan.parameters()) == 512753
    assert list(flat.state_dict()) == list(soan.state_dict())
    for k in flat.state_dict():
        assert torch.equal(flat.state_dict()[k], soan.state_dict()[k])
    af = M.parameter_audit(flat)
    as_ = M.parameter_audit(soan)
    assert af["shell_embedding_parameters_unused"] == 24
    assert as_["shell_embedding_parameters_unused"] == 0
    assert as_["effective_parameters"] - af["effective_parameters"] == 24


def test_extraction_and_content(tiny):
    train, _valid, catalog, _a_r = tiny
    ds = D.pyg_zinc("train")
    ip = np.asarray(train["inst_ptr"])
    inp = np.asarray(train["inst_node_ptr"])
    types = np.asarray(train["inst_type"])
    sizes = np.asarray(train["inst_size"])
    nodes = np.asarray(train["inst_nodes"])
    for mi in range(int(train["n_molecules"])):
        raw = D.raw_molecule(ds, mi)
        dist = D.all_pairs_distance(raw["n"], raw["edges"])
        for root in range(raw["n"]):
            k = int(ip[mi]) + root
            s = int(sizes[k])
            tid = int(types[k])
            node = nodes[int(inp[k]) : int(inp[k]) + s].astype(np.int64)
            assert len(set(node.tolist())) == s
            assert int(node[0]) == root
            assert np.array_equal(np.sort(node), np.where(dist[root] <= 2)[0])
            c = K.catalog_type_content(catalog, tid)
            assert np.array_equal(c["atom"], raw["atom"][node])
            assert np.array_equal(c["shell"], dist[root, node])
            pos = {int(g): i for i, g in enumerate(node)}
            le = [(pos[u], pos[v], int(t)) for u, v, t in raw["edges"] if u in pos and v in pos]
            ld = D.all_pairs_distance(s, le)
            _, ldb = D.pair_matrices(s, le, ld)
            assert np.array_equal(c["bond"], D.pair_matrices(s, le, ld)[0])
            assert np.array_equal(c["dist"], ldb)


def test_reuse_and_gradient(tiny):
    train, _valid, catalog, a_r = tiny
    rows = list(range(min(6, int(train["n_molecules"]))))
    m1 = M.build_model("soan", seed=0)
    m2 = M.build_model("soan", seed=0)
    m2.load_state_dict(m1.state_dict())
    b1 = B.make_batch(train, catalog, rows, a_r=a_r, reuse_types=True)
    b2 = B.make_batch(train, catalog, rows, a_r=a_r, reuse_types=False)
    p1, a1 = m1(b1, return_aux=True)
    p2, a2 = m2(b2, return_aux=True)
    assert torch.allclose(p1, p2, atol=1e-5, rtol=0)
    assert torch.allclose(a1["A"], a2["A"], atol=1e-5, rtol=0)
    assert torch.equal(a1["C"], a2["C"])
    y = train["labels"][b1["mol"]]
    torch.nn.functional.l1_loss(p1, y).backward()
    torch.nn.functional.l1_loss(p2, y).backward()
    for (n1, q1), (n2, q2) in zip(m1.named_parameters(), m2.named_parameters()):
        if q1.grad is not None:
            assert torch.allclose(q1.grad, q2.grad, atol=1e-5, rtol=0), n1


def test_naive_dense_assembly(tiny):
    train, _valid, catalog, a_r = tiny
    model = M.build_model("soan", seed=0).eval()
    row = 0
    batch = B.make_batch(train, catalog, [row], a_r=a_r)
    with torch.no_grad():
        _pred, aux = model(batch, return_aux=True)
    A = aux["A"][0]
    Cm = aux["C"][0]
    m = batch["m_max"]
    A2 = torch.zeros_like(A)
    C2 = torch.zeros_like(Cm)
    types = batch["inst_type"].detach().cpu().numpy()
    sizes = batch["inst_size"].detach().cpu().numpy()
    ptr = batch["inst_node_ptr"].detach().cpu().numpy()
    nodes = batch["inst_nodes"].detach().cpu().numpy()
    with torch.no_grad():
        for k in range(len(types)):
            tid = int(types[k])
            s = int(sizes[k])
            node = nodes[int(ptr[k]) : int(ptr[k]) + s].astype(np.int64)
            c = K.catalog_type_content(catalog, tid)
            group = {
                "atom": torch.as_tensor(c["atom"], dtype=torch.long)[None],
                "shell": torch.as_tensor(c["shell"], dtype=torch.long)[None],
                "bond": torch.as_tensor(c["bond"], dtype=torch.long)[None],
                "dist": torch.as_tensor(c["dist"], dtype=torch.long)[None],
                "s": s,
                "slots": torch.zeros(1, dtype=torch.long),
            }
            Kk = model.local_operator(group).reshape(s, s, M.PAIR_WIDTH)
            P = torch.zeros(s, m, dtype=Kk.dtype)
            P[torch.arange(s), torch.as_tensor(node)] = 1.0
            Kp = torch.einsum("ig,ijc->gjc", P, Kk)
            A2 += torch.einsum("gjc,jh->ghc", Kp, P)
            ones = torch.ones(s, s)
            Cp = torch.einsum("ig,ij->gj", P, ones)
            C2 += torch.einsum("gj,jh->gh", Cp, P)
    assert torch.allclose(A, A2, atol=1e-5, rtol=0)
    assert torch.equal(Cm, C2)


def test_padding_and_regrouping(tiny):
    train, _valid, catalog, a_r = tiny
    n = np.asarray(train["n_atoms"])
    order = np.argsort(n)
    small, large = int(order[0]), int(order[-1])
    model = M.build_model("soan", seed=0).eval()
    with torch.no_grad():
        p1 = model(B.make_batch(train, catalog, [small], a_r=a_r))
        p2 = model(B.make_batch(train, catalog, [small, large], a_r=a_r))
        p3 = model(B.make_batch(train, catalog, [large, small], a_r=a_r))
    assert float((p1 - p2[0]).abs().max()) < 1e-5
    assert float((p1 - p3[1]).abs().max()) < 1e-5


def test_renumbering_and_checkpoint(tiny):
    train, _valid, catalog, a_r = tiny
    model = M.build_model("soan", seed=0).eval()
    row = 0
    n = int(train["n_atoms"][row])
    perm = np.random.default_rng(0).permutation(n)
    mini0 = K.mini_cache_from_row(train, catalog, row)
    mini1 = K.mini_cache_from_row(train, catalog, row, perm)
    b0 = B.make_batch(mini0, catalog, [0], a_r=a_r)
    b1 = B.make_batch(mini1, catalog, [0], a_r=a_r)
    with torch.no_grad():
        p0 = model(b0)
        p1 = model(b1)
    assert float((p0 - p1).abs().max()) < 1e-5
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ck.pt"
        C.atomic_torch_save({"model": model.state_dict()}, path)
        model2 = M.build_model("soan", seed=0)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model2.load_state_dict(ck["model"], strict=True)
        model2.eval()
        with torch.no_grad():
            p2 = model2(b0)
    assert torch.equal(p0, p2)
