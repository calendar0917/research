"""Focused tests for RSPL-v0 (run explicitly; not part of the default CI allowlist)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import rspl_adapt as A  # noqa: E402
import rspl_common as C  # noqa: E402
import rspl_data as D  # noqa: E402
import rspl_model as M  # noqa: E402
import rspl_programs as P  # noqa: E402
import rspl_synthetic as S  # noqa: E402
import rspl_train as T  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return D.load_real(with_scaffolds=False)


@pytest.fixture(scope="module")
def split():
    import rspl_prepare as PR
    return PR.load_split()


def _naive_w(g):
    return {t for t in itertools.permutations(range(g.n), 3) if g.adj[t[0], t[1]] and g.adj[t[1], t[2]]}


def _naive_b(g, candidate):
    if candidate == "K-WW":
        return _naive_w(g)
    out = set()
    for t in itertools.permutations(range(g.n), 4):
        i, j, k, ell = t
        if candidate == "K-WL" and g.adj[i, j] and g.adj[j, k] and g.adj[k, ell]:
            out.add(t)
        if candidate == "K-WF" and g.adj[i, j] and g.adj[j, k] and g.adj[j, ell]:
            out.add(t)
    return out


def test_feature_mapping(data):
    assert sum(data.atom_dims) == 174 and sum(data.bond_dims) == 13
    g = data.graphs["train"][0]
    for e in range(2 * g.m):
        b = int(g.edge_bond[e])
        assert {int(g.src[e]), int(g.dst[e])} == {int(g.bond_u[b]), int(g.bond_v[b])}
        assert int(g.edge_index[g.src[e], g.dst[e]]) == e
    x = g.atom_features(data.atom_dims)
    e = g.bond_features(data.bond_dims)
    assert x.shape == (g.n, 174) and e.shape == (g.m, 13)
    assert np.allclose(x.sum(axis=1), float(len(data.atom_dims)))


def test_binding_enumeration():
    from rspl_verify import random_small_graph
    graphs = [random_small_graph(s) for s in range(6)]
    for candidate in C.CANDIDATES:
        for g in graphs:
            bd = D.build_bindings(g, candidate)
            assert {tuple(map(int, r)) for r in bd.w_nodes} == _naive_w(g)
            cols = 3 if candidate == "K-WW" else 4
            assert {tuple(map(int, r)) for r in bd.b_nodes[:, :cols]} == _naive_b(g, candidate)


def test_internal_calls_inside_h(data, split):
    for role, row in split["families"].items():
        g = data.graphs["train"][row["support_rows"][0]]
        template = row["template"]
        key = tuple(row["canonical_key"])
        occ = [o for o in P.enumerate_template(g, template) if o.key == key][0]
        nodes = set(occ.nodes)
        for candidate in C.CANDIDATES:
            bd = D.build_bindings(g, candidate)
            calls = A.build_internal_calls(template, candidate)
            w_inside = {tuple(map(int, x)) for x in bd.w_nodes if set(map(int, x)) <= nodes}
            assert w_inside == {tuple(occ.mappings[0][p] for p in t) for t in calls._w_triples()}
            cols = 3 if candidate == "K-WW" else 4
            b_inside = {tuple(map(int, x)) for x in bd.b_nodes[:, :cols] if set(map(int, x)) <= nodes}
            if candidate == "K-WW":
                assert b_inside == w_inside
            else:
                assert b_inside == {tuple(occ.mappings[0][p] for p in t) for t in calls._b_quads()}


def test_identity_and_permutation_invariance(data, split):
    from rspl_verify import _relabel
    row = split["families"]["E1"]
    g = data.graphs["train"][row["support_rows"][0]]
    template, key = row["template"], tuple(row["canonical_key"])
    model = M.build_model(sum(data.atom_dims), sum(data.bond_dims), "K-WL")
    model.eval()
    perm = np.random.default_rng(1).permutation(g.n)
    g2 = _relabel(g, perm)
    adapter = A.StructuralAdapter(seed=3)
    torch.manual_seed(5)
    for p in adapter.parameters():
        with torch.no_grad():
            p.add_(torch.randn_like(p) * 0.05)
    preds = []
    for graph in (g, g2):
        view = A.FamilyView([graph], "K-WL", template, data.atom_dims, data.bond_dims, key=key)
        state = view.source_state(model)
        slots = A.build_slots(view, state, "REUSE", model=model)
        delta = A.adapter_delta(view, adapter, slots)
        with torch.no_grad():
            preds.append(float(model.head(view.batch, state, delta)[0]))
        assert float(delta.abs().max()) > 0.0
    assert abs(preds[0] - preds[1]) <= 1e-5
    # zero-init adapter reproduces the source prediction exactly
    zero = A.StructuralAdapter(seed=3)
    view = A.FamilyView([g], "K-WL", template, data.atom_dims, data.bond_dims, key=key)
    state = view.source_state(model)
    with torch.no_grad():
        base = model(view.batch)
        adapted = model.head(view.batch, state, A.adapter_delta(view, zero, A.build_slots(view, state, "REUSE", model=model)))
    assert float((base - adapted).abs().max()) <= 1e-6


def test_flat_parameter_match(data):
    for candidate in C.CANDIDATES:
        reuse = M.build_model(sum(data.atom_dims), sum(data.bond_dims), candidate)
        flat = M.build_model(sum(data.atom_dims), sum(data.bond_dims), candidate, flat=True)
        diff = abs(sum(p.numel() for p in reuse.parameters()) - sum(p.numel() for p in flat.parameters()))
        assert diff == (0 if candidate == "K-WW" else 32)
        reuse.eval()
        flat.eval()
        table = T.Table("t", data.graphs["train"][:8], data.labels["train"][:8], data.atom_dims, data.bond_dims)
        with torch.no_grad():
            assert torch.isfinite(reuse(table.batch(candidate, np.arange(8)))).all()
            assert torch.isfinite(flat(table.batch(candidate, np.arange(8)))).all()


def test_synthetic_generation_and_oracle():
    bundle = S.generate(verbose=False)
    assert len(bundle.mechanism["source_fit"]["graphs"]) == C.SYNTH_SOURCEFIT
    assert len(bundle.mechanism["source_dev"]["graphs"]) == C.SYNTH_SOURCEDEV
    tg = {role: S.canonical_family_key(*C.SYNTH_TARGETS[role]) for role in C.ROLE_ORDER}
    for role in C.ROLE_ORDER:
        rec = bundle.mechanism[f"{role}_query"]
        assert len(rec["graphs"]) == C.SYNTH_QUERY
        assert all(S._contains(g, C.SYNTH_TARGETS[role][0], tg[role]) for g in rec["graphs"])
    for g in bundle.mechanism["source_fit"]["graphs"][:50]:
        assert not any(S._contains(g, C.SYNTH_TARGETS[r][0], tg[r]) for r in C.ROLE_ORDER)
    rec = bundle.mechanism["E1_support"]
    fit = S.oracle_fit_gamma(rec["z"], rec["q"], rec["labels"], 8)
    assert abs(fit["gamma"] - C.SYNTH_GAMMA["E1"]) < 0.05


def test_lr_schedule():
    total, warm = 100, 10
    assert T.lr_at(0, total, warm) == pytest.approx(C.PEAK_LR / warm)
    assert T.lr_at(warm - 1, total, warm) == pytest.approx(C.PEAK_LR)
    assert T.lr_at(total - 1, total, warm) == pytest.approx(C.MIN_LR, rel=0.05)
    values = [T.lr_at(s, total, warm) for s in range(total)]
    assert all(values[i] >= values[i + 1] - 1e-12 for i in range(warm, total - 1))
