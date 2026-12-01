"""Fast CPU tests for the round's fixed machinery.

Run with:  uv run pytest -q tracks/structural-sufficiency/pcba_structural_identity_transfer_pilot_v0/tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import pit_common as C  # noqa: E402
import pit_model as M  # noqa: E402
import pit_prep as P  # noqa: E402
import pit_structure as S  # noqa: E402
import pit_transfer as T  # noqa: E402


# ---------------------------------------------------------------------------
# synthetic cache with the historical layout
# ---------------------------------------------------------------------------


def build_fake_cache(tmp_path: Path) -> Path:
    molecules = [
        # atoms: C(6), N(7), C(6); bonds 0-1 single, 1-2 double
        {"atom_type": [6, 7, 6], "bonds": [(0, 1, 1), (1, 2, 2)]},
        # single atom
        {"atom_type": [8], "bonds": []},
        # 4-ring-ish path: C-C-C-C with one closure bond
        {"atom_type": [6, 6, 6, 6], "bonds": [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1)]},
    ]
    atom_ptr = [0]
    bond_ptr = [0]
    nbr_ptr = [0]
    path_ptr = [0]
    atom_type_all, bond_index_all, bond_type_all = [], [], []
    nbr_code_all, path_cat_all, end63_all, end_all, closure_all = [], [], [], [], []
    for mol in molecules:
        at = mol["atom_type"]
        n = len(at)
        adj = [[] for _ in range(n)]
        for (u, v, bt) in mol["bonds"]:
            adj[u].append((v, bt))
            adj[v].append((u, bt))
            bond_index_all.append((u, v))
            bond_type_all.append(bt)
        atom_type_all.extend(at)
        # rooted records in the historical root-major order
        for root in range(n):
            nbrs = {w for w, _ in adj[root]}
            for w, bt in adj[root]:
                nbr_code_all.append(int(at[w]) * C.N_BOND_TYPES + (bt - 1))
            for mid, b1 in adj[root]:
                for end, b2 in adj[mid]:
                    if end == root:
                        continue
                    path_cat_all.append(int(at[mid]) * C.N_BOND_TYPES * C.N_BOND_TYPES
                                        + (b1 - 1) * C.N_BOND_TYPES + (b2 - 1))
                    end63_all.append(int(at[end]) * C.N_BOND_TYPES + (b2 - 1))
                    end_all.append(root + 0 if False else end)
                    closure_all.append(1 if end in nbrs else 0)
        atom_ptr.append(atom_ptr[-1] + n)
        bond_ptr.append(bond_ptr[-1] + len(mol["bonds"]))
        # nbr/path offsets
        for root in range(n):
            nbr_ptr.append(nbr_ptr[-1] + len(adj[root]))
            cnt = sum(len([e for e, _ in adj[m] if e != root]) for m, _ in adj[root])
            path_ptr.append(path_ptr[-1] + cnt)
    # path_end must be an absolute atom index within the whole cache
    abs_end = []
    atom_base = 0
    p = 0
    for mol in molecules:
        at = mol["atom_type"]
        n = len(at)
        adj = [[] for _ in range(n)]
        for (u, v, bt) in mol["bonds"]:
            adj[u].append((v, bt))
            adj[v].append((u, bt))
        for root in range(n):
            for mid, b1 in adj[root]:
                for end, b2 in adj[mid]:
                    if end == root:
                        continue
                    abs_end.append(atom_base + end)
        atom_base += n
    root = tmp_path / "cache"
    root.mkdir()
    arrays = {
        "atom_ptr": np.asarray(atom_ptr, dtype=np.int64),
        "bond_ptr": np.asarray(bond_ptr, dtype=np.int64),
        "nbr_ptr": np.asarray(nbr_ptr, dtype=np.int64),
        "path_ptr": np.asarray(path_ptr, dtype=np.int64),
        "atom_type": np.asarray(atom_type_all, dtype=np.int64),
        "bond_index": np.asarray(bond_index_all, dtype=np.int64).reshape(-1, 2),
        "bond_type": np.asarray(bond_type_all, dtype=np.int64),
        "nbr_code": np.asarray(nbr_code_all, dtype=np.int32),
        "path_cat": np.asarray(path_cat_all, dtype=np.int32),
        "path_end63": np.asarray(end63_all, dtype=np.int32),
        "path_end": np.asarray(abs_end, dtype=np.int64),
        "path_closure": np.asarray(closure_all, dtype=np.int8),
        "gids": np.arange(len(molecules), dtype=np.int64),
    }
    for k, v in arrays.items():
        np.save(root / f"{k}.npy", v)
    return root


def test_key_decode_roundtrip():
    for root in (0, 3, 15):
        for cat in (0, 7, 399):
            for end63 in (0, 13, 79):
                for closure in (0, 1):
                    key = S.keys_s2(np.array([root]), np.array([cat]), np.array([end63]), np.array([closure]))[0]
                    d = S.decode_s2(int(key))
                    assert d["root_atom_type"] == root
                    assert d["middle_atom_type"] == cat // 25
                    assert d["path_closure"] == closure
                    assert d["end_atom_type"] == end63 // 5
                    assert (d["bond1"] - 1) * 5 + (d["bond2"] - 1) == cat % 25
                    assert d["end_bond_type"] == end63 % 5 + 1
    k1 = S.keys_s1(np.array([4]), np.array([63]))[0]
    d1 = S.decode_s1(int(k1))
    assert d1 == {"root_atom_type": 4, "nbr_code": 63}


def test_molecule_keys_match_brute_force(tmp_path):
    root = build_fake_cache(tmp_path)
    cache = S.load_cache(root)
    atom_ptr = np.asarray(cache["atom_ptr"])
    bond_ptr = np.asarray(cache["bond_ptr"])
    for r in range(len(atom_ptr) - 1):
        a0, a1 = int(atom_ptr[r]), int(atom_ptr[r + 1])
        b0, b1 = int(bond_ptr[r]), int(bond_ptr[r + 1])
        at_full = np.asarray(cache["atom_type"])[a0:a1]
        adj = P.molecule_adjacency(np.asarray(cache["bond_index"]), np.asarray(cache["bond_type"]),
                                   b0, b1, a1 - a0)
        bf = P.brute_force_records(at_full, adj, a1 - a0)
        at, k1, k2, n = S.molecule_keys(cache, a0, a1)
        assert np.array_equal(k1, bf["keys_s1"])
        assert np.array_equal(k2, bf["keys_s2"])
        assert np.array_equal(at, at_full)
        assert n == a1 - a0


def test_count_molecule_and_csr_batch(tmp_path):
    root = build_fake_cache(tmp_path)
    cache = S.load_cache(root)
    atom_ptr = np.asarray(cache["atom_ptr"])
    at_names = S.atom_type_names()
    assert len(at_names) == 16
    # vocab covering every type that occurs in the toy cache
    at, k1, k2, n = S.molecule_keys(cache, int(atom_ptr[0]), int(atom_ptr[1]))
    keys = {"A": sorted(set(at.tolist())), "S1": sorted(set(k1.tolist())), "S2": sorted(set(k2.tolist()))}
    vocab = {"dim": 0, "families": {}}
    base = 0
    for fam in C.FAMILIES:
        vocab["families"][fam] = {"base": base, "size": len(keys[fam]), "keys": keys[fam],
                                  "train_df": [1] * len(keys[fam]),
                                  "train_mean_normalised_count": [0.0] * len(keys[fam]),
                                  "train_occurrence_count": [1] * len(keys[fam])}
        base += len(keys[fam])
    vocab["dim"] = base
    tables = S.address_tables(vocab)
    addr, cnt, unrec = S.count_molecule(at, k1, k2, tables, n)
    assert unrec.sum() == 0
    assert cnt.sum() == at.size + k1.size + k2.size
    assert np.all(np.diff(addr) > 0)


def test_count_invariant_to_record_order(tmp_path):
    root = build_fake_cache(tmp_path)
    cache = S.load_cache(root)
    atom_ptr = np.asarray(cache["atom_ptr"])
    at, k1, k2, _ = S.molecule_keys(cache, int(atom_ptr[2]), int(atom_ptr[3]))
    vocab = {"dim": 0, "families": {}}
    base = 0
    for fam, keys in (("A", sorted(set(at.tolist()))), ("S1", sorted(set(k1.tolist()))),
                      ("S2", sorted(set(k2.tolist())))):
        vocab["families"][fam] = {"base": base, "size": len(keys), "keys": keys,
                                  "train_df": [1] * len(keys),
                                  "train_mean_normalised_count": [0.0] * len(keys),
                                  "train_occurrence_count": [1] * len(keys)}
        base += len(keys)
    vocab["dim"] = base
    tables = S.address_tables(vocab)
    a1, c1, _ = S.count_molecule(at, k1, k2, tables, at.size)
    perm = np.random.default_rng(3).permutation(k2.size)
    a2, c2, _ = S.count_molecule(at, k1, k2[perm], tables, at.size)
    assert np.array_equal(a1, a2) and np.array_equal(c1, c2)


def test_structure_csr_batch_matches_dense():
    indptr = np.asarray([0, 3, 4, 7], dtype=np.int64)
    indices = np.asarray([0, 2, 5, 1, 0, 1, 4], dtype=np.int32)
    counts = np.asarray([2, 1, 3, 4, 1, 1, 2], dtype=np.int16)
    n_atoms = np.asarray([4, 9, 1], dtype=np.int32)
    unrec = np.asarray([[0, 0, 0], [1, 0, 2], [0, 3, 0]], dtype=np.int32)
    csr = S.StructureCSR(indptr, indices, counts, n_atoms, unrec, dim=6)
    csr.set_n_bonds(np.asarray([3, 2, 0], dtype=np.int32))
    offsets, idx, vals, size_raw = csr.batch(np.asarray([0, 2]))
    dense = csr.dense_blocks(np.asarray([0, 2]))
    out = torch.zeros(2, 6, dtype=torch.float32)
    for i in range(2):
        lo, hi = offsets[i], (offsets[i + 1] if i + 1 < 2 else idx.size)
        out[i].index_put_((torch.from_numpy(idx[lo:hi]),), torch.from_numpy(vals[lo:hi]), accumulate=True)
    assert torch.allclose(out, torch.from_numpy(dense), atol=1e-6)
    assert np.isclose(size_raw[0, 0], np.log1p(4))
    assert np.isclose(size_raw[0, 2], 0.0)


def test_model_embeddingbag_equals_dense():
    torch.manual_seed(0)
    dim, n_tasks = 32, 5
    E = M.make_e_init(dim)
    w, b = M.make_head_init(n_tasks)
    model = M.StructuralTransferModel(dim, n_tasks, E, w, b)
    csr = S.StructureCSR(
        np.asarray([0, 2, 5], dtype=np.int64),
        np.asarray([1, 7, 0, 3, 4], dtype=np.int32),
        np.asarray([2, 3, 1, 1, 4], dtype=np.int16),
        np.asarray([6, 2], dtype=np.int32),
        np.asarray([[0, 0, 0], [1, 0, 3]], dtype=np.int32),
        dim=dim,
    )
    csr.set_n_bonds(np.asarray([5, 1], dtype=np.int32))
    offsets, idx, vals, size_raw = csr.batch(np.asarray([0, 1]))
    size = torch.randn(2, C.N_SIZE)
    z1 = model(torch.from_numpy(offsets), torch.from_numpy(idx), torch.from_numpy(vals), size)
    z2 = model.forward_dense(torch.from_numpy(csr.dense_blocks(np.asarray([0, 1]))), size)
    assert torch.allclose(z1, z2, atol=1e-6)


def test_masked_bce_ignores_nan():
    import pit_eval as EV

    logits = np.asarray([[0.1, -0.2, 5.0], [2.0, -1.0, 0.3]])
    y = np.asarray([[1.0, 0.0, np.nan], [np.nan, 1.0, 0.0]])
    v = EV.masked_bce(logits, y)
    # exact manual reference over the observed cells only (NaN cells excluded)
    m = np.isfinite(y)
    p = 1.0 / (1.0 + np.exp(-logits[m]))
    ref = float(np.mean(-(y[m] * np.log(p) + (1 - y[m]) * np.log(1 - p))))
    assert np.isclose(ref, v, atol=1e-9)
    # a NaN cell contributes nothing: the loss equals the one from its 2x2 sub-matrix
    assert np.isclose(EV.masked_bce(logits[[0, 1]][:, [0, 1, 2]], y), v)
    # an all-NaN row/cell set is reported as NaN, never as a zero-loss label
    assert np.isnan(EV.masked_bce(logits, np.full_like(logits, np.nan)))


def test_permutation_properties():
    # synthetic vocab: two families with a spread of DF and mean counts
    vocab = {"dim": 0, "families": {}}
    rng = np.random.default_rng(0)
    base = 0
    for fam, n in (("A", 21), ("S1", 40), ("S2", 70)):
        df = rng.integers(10, 5000, size=n)
        mean = rng.random(n)
        keys = np.sort(rng.choice(np.arange(1_000_000), size=n, replace=False))
        vocab["families"][fam] = {
            "base": base, "size": n, "keys": keys.tolist(), "train_df": df.tolist(),
            "train_mean_normalised_count": mean.tolist(), "train_occurrence_count": df.tolist(),
        }
        base += n
    vocab["dim"] = base
    pi, audit = T.build_permutation(vocab)
    assert np.array_equal(np.sort(pi), np.arange(base))
    fam = S.family_of_address(np.arange(base), vocab)
    assert (fam[pi] == fam).all()
    df_lookup = np.zeros(base, dtype=np.int64)
    for i, f in enumerate(C.FAMILIES):
        v = vocab["families"][f]
        df_lookup[v["base"]: v["base"] + v["size"]] = v["train_df"]
    bucket = np.floor(np.log2(np.maximum(df_lookup, 1))).astype(np.int64)
    assert (bucket[pi] == bucket).all()
    # only true singletons may be fixed points
    n_singleton = int(audit["n_singleton_types_total"])
    assert int((pi == np.arange(base)).sum()) == n_singleton
    # block sizes are 8 except merged tails / singletons
    for f in C.FAMILIES:
        for b in audit["families"][f]["blocks"]:
            assert b["size"] >= 2


def test_null_embedding_multiset():
    E = M.make_e_init(64)
    pi = np.roll(np.arange(64), 5)
    En = T.null_embedding(E, pi)
    assert torch.equal(En, E[torch.from_numpy(pi)])
    assert np.allclose(np.sort(En.numpy(), axis=0), np.sort(E.numpy(), axis=0))
    assert np.isclose(float(En.norm()), float(E.norm()))


def test_head_and_e_init_deterministic():
    assert torch.equal(M.make_e_init(16), M.make_e_init(16))
    w1, b1 = M.make_head_init(7)
    w2, b2 = M.make_head_init(7)
    assert torch.equal(w1, w2) and torch.equal(b1, b2)
    assert float(b1.abs().sum()) == 0.0
    assert np.isclose(float(M.make_e_init(1024).std()), 0.05, atol=0.005)


def test_lr_schedule_shape():
    import pit_train as TR

    total, warm = 100, 20
    lrs = [TR.lr_at(s, total, warm, 1e-3, 1e-4) for s in range(total)]
    assert lrs[0] == pytest.approx(1e-4 + (1e-3 - 1e-4) / warm)
    assert lrs[warm - 1] == pytest.approx(1e-3)
    assert lrs[-1] == pytest.approx(1e-4, abs=1e-6)
    assert max(lrs) == pytest.approx(1e-3)
    assert all(lrs[i] >= lrs[i + 1] for i in range(warm, total - 1))
