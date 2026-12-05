"""Minimal tests for the quadratic structural response pilot (CPU, tiny subset)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import qsr_common as C  # noqa: E402
import qsr_data as D  # noqa: E402
import qsr_identity as ID  # noqa: E402
import qsr_model as M  # noqa: E402


@pytest.fixture(scope="module")
def ctx():
    torch.set_grad_enabled(False)
    data = D.load_bundle()
    raw = data["raw"]
    cfg = C.load_config()
    gcfg = C.gwic_config()
    rows = np.sort(np.random.default_rng(0).choice(data["fit_rows"], 6, replace=False))
    structs = C.GS.build_all(raw, rows)
    atom_dims, bond_dims = C.RD.GD.atom_bond_dims()
    atom_ok, bond_ok = C.RD.GD.category_support(raw, data["fit_rows"], atom_dims, bond_dims)
    model_cfg = {**gcfg, "mean_fit_atom_count": data["mean_fit_atom_count"]}
    models = {}
    for arm in C.ARMS:
        model = M.QsrModel(arm, atom_dims, bond_dims, int(cfg["seed"]),
                           D.normalisers(data["bundle"]), model_cfg)
        model.encoder.zero_unseen(atom_ok, bond_ok, atom_dims, bond_dims)
        models[arm] = model
    batch = D.collate(rows.tolist(), structs, raw, "cpu")
    return {"data": data, "rows": rows, "structs": structs, "models": models,
            "batch": batch}


def test_parameter_ledger(ctx):
    assert ctx["models"]["MLP"].ledger() == {
        "encoder": C.ENCODER_PARAMS, "readout": C.MLP_READOUT_PARAMS,
        "total": C.ENCODER_PARAMS + C.MLP_READOUT_PARAMS}
    assert ctx["models"]["QUAD"].ledger() == {
        "encoder": C.ENCODER_PARAMS, "readout": C.QUAD_READOUT_PARAMS,
        "total": C.ENCODER_PARAMS + C.QUAD_READOUT_PARAMS}


def test_encoder_init_identical(ctx):
    assert ctx["models"]["MLP"].encoder_hashes() == ctx["models"]["QUAD"].encoder_hashes()


def test_initial_predictions_zero(ctx):
    for model in ctx["models"].values():
        model.train()
        assert float(model(ctx["batch"])["yhat_std"].abs().max()) == 0.0
        model.eval()
        assert float(model(ctx["batch"], drop=False)["yhat_std"].abs().max()) == 0.0


def test_record_sum_closes_to_state(ctx):
    payload = M.records_float64(ctx["models"]["QUAD"], ctx["batch"])
    total = payload["root"].sum(0) + payload["bond"].sum(0) + payload["global"].sum(0)
    assert C.relative_error(payload["U"].sum(0), total) < 1e-9


def test_quadratic_form_matches_enumeration(ctx):
    head = ctx["models"]["QUAD"].head
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        head.tri.copy_(torch.randn(head.tri.numel(), generator=gen) * 1e-3)
    u = ctx["models"]["QUAD"](ctx["batch"], drop=False)["U"].double().cpu().numpy()
    iu, ju = np.triu_indices(C.STATE_DIM)
    tri = head.tri.detach().double().cpu().numpy()
    enum = np.zeros(u.shape[0])
    for b in range(u.shape[0]):
        acc = 0.0
        for k in range(tri.size):
            i, j = int(iu[k]), int(ju[k])
            acc += (1.0 if i == j else 2.0) * tri[k] * u[b, i] * u[b, j]
        enum[b] = acc / C.STATE_DIM
    _, _, q = head.effective()
    direct = np.einsum("bi,ij,bj->b", u, q, u) - 0.0
    assert C.relative_error(enum, direct) < 1e-9
    with torch.no_grad():
        head.tri.zero_()


def test_symmetric_gradient(ctx):
    head = ctx["models"]["QUAD"].head
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        head.tri.copy_(torch.randn(head.tri.numel(), generator=gen) * 1e-3)
    u = ctx["models"]["QUAD"](ctx["batch"], drop=False)["U"].detach().double()[:2]
    tri = head.tri.detach().double().clone().requires_grad_(True)
    iu, ju = np.triu_indices(C.STATE_DIM)
    iu_t = torch.as_tensor(iu)
    ju_t = torch.as_tensor(ju)

    def ref(t):
        vals = torch.where(iu_t == ju_t, t, 2.0 * t)
        acc = torch.zeros(u.shape[0], dtype=torch.float64)
        for k in range(t.numel()):
            acc = acc + vals[k] * u[:, iu_t[k]] * u[:, ju_t[k]]
        return acc / C.STATE_DIM

    torch.set_grad_enabled(True)
    ref(tri).sum().backward()
    analytic = tri.grad.detach().clone()
    picks = np.random.default_rng(1).choice(tri.numel(), size=8, replace=False)
    for k in picks.tolist():
        eps = 1e-6
        plus, minus = tri.detach().clone(), tri.detach().clone()
        plus[k] += eps
        minus[k] -= eps
        fd = float(ref(plus).sum() - ref(minus).sum()) / (2 * eps)
        assert abs(fd - float(analytic[k])) / max(1e-12, abs(fd)) < 1e-6
    torch.set_grad_enabled(False)
    with torch.no_grad():
        head.tri.zero_()


def test_delta_decomposition_identity(ctx):
    model = ctx["models"]["QUAD"]
    head = model.head
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        head.beta.copy_(torch.randn((), generator=gen) * 0.1)
        head.w_raw.copy_(torch.randn(C.STATE_DIM, generator=gen) * 0.01)
        head.tri.copy_(torch.randn(head.tri.numel(), generator=gen) * 1e-3)
    rows = ctx["rows"][:2].tolist()
    payload = M.records_float64(model, D.collate(rows, ctx["structs"],
                                                 ctx["data"]["raw"], "cpu"))
    ua, ub = payload["U"][0], payload["U"][1]
    dec = M.delta_decomposition(model, ua[None], ub[None])
    y = M.quad_eval_float64(model, np.stack([ua, ub]))
    assert abs(float(dec["total"][0]) - (float(y[1]) - float(y[0]))) < 1e-9


def test_endpoint_identity_reverification(ctx):
    data = ctx["data"]
    pairs = ID.build_pair_index(data["bundle"], data["raw"])
    assert pairs["meta"]["n_dev_dev_pairs"] == 276
    assert pairs["meta"]["n_dev_dev_components"] == 62
    assert pairs["meta"]["endpoint_identity"]["all_ok"]
    row = pairs["rows"][0]
    fa, ea = ID.row_graph(data["raw"], row["row_a"])
    ca = ID.locate_core(fa, ea, row["cut_edge_a"], row["core_size"])
    key = ID.fragment_key(fa, ea, ca["comp"], ca["core"], ca["core_port"])
    perm = np.random.default_rng(2).permutation(len(fa))
    inv = np.argsort(perm)
    fa2 = fa[perm]
    ea2 = [(int(inv[u]), int(inv[v]), bf) for (u, v, bf) in ea]
    comp2 = np.asarray([ca["comp"][perm[i]] for i in range(len(perm))])
    port2 = int(np.flatnonzero(perm == ca["core_port"])[0])
    assert ID.fragment_key(fa2, ea2, comp2, ca["core"], port2) == key
