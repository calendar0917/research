import numpy as np
import torch

import srr_models as MD


def test_compact_predictor_equivalence():
    assert MD.compact_predictor_equivalence(0, atol=1e-6)["passes"]
    assert MD.compact_predictor_equivalence(1, atol=1e-6)["passes"]


def test_a_init_and_dict_models_share_init_and_update():
    p = 13
    a0 = MD.a_init(p, 0.2, 0)
    a1 = MD.a_init(p, 0.2, 0)
    assert np.array_equal(a0, a1)
    pred = MD.build_compact_predictor(0)
    model = MD.DictResponseModel("DICT-V", p, a0, pred)
    # a small sparse batch
    x = torch.sparse_coo_tensor(
        torch.tensor([[0, 0, 1, 1, 2], [0, 1, 1, 2, 0]]),
        torch.tensor([1.0, 2.0, 1.0, 1.0, 1.0]),
        size=(3, p),
    )
    batch = {"x": x, "atom_graph": torch.tensor([0, 0, 0]),
             "b": torch.tensor([[3., 2., 1.] + [0.] * (p - 3)]),
             "n": torch.tensor([3.]), "y": torch.zeros(1)}
    out = model(batch)
    assert out.shape == (1,)
    out.sum().backward()
    assert model.a.grad is not None and torch.isfinite(model.a.grad).all()
    assert float(model.a.grad.abs().sum()) > 0
    old = model.a.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.zero_grad()
    loss = (model(batch) ** 2).mean()
    loss.backward()
    opt.step()
    assert not torch.equal(old, model.a.detach())
    # DICT-S must not depend on x at all
    s_model = MD.DictResponseModel("DICT-S", p, a0, MD.build_compact_predictor(0))
    b2 = dict(batch)
    b2.pop("x")
    b2.pop("atom_graph")
    s1 = s_model(b2)
    b2["x"] = None
    assert torch.isfinite(s1).all()


def test_v_null_batch_matches_explicit_small():
    torch.manual_seed(0)
    p = 6
    a = torch.randn(p, 4)
    base_b = torch.tensor([[2., 1., 0., 0., 1., 0.], [0., 0., 1., 1., 0., 2.]])
    base_d = torch.tensor([[2., 1., 0., 0., 1., 0.], [0., 0., 1., 1., 0., 2.]])
    cb = torch.cat([base_b, base_b], dim=0)
    cd = torch.cat([base_d, base_d], dim=0)
    cn = torch.tensor([3., 3., 3., 3.])
    graph = torch.tensor([0, 0, 1, 1])
    v = MD._v_null_batch(cb, cd - cb * cb / cn[:, None], cn, graph, a,
                         torch.tensor([4., 5.]), 2)
    explicit = torch.zeros(2, 4)
    for g in range(2):
        for c in range(2):
            idx = 2 * g + c
            explicit[g] += (cb[idx] @ a) ** 2 / cn[idx]
            explicit[g] += (cd[idx] - cb[idx] ** 2 / cn[idx]) @ (a * a)
    explicit = explicit / torch.tensor([4., 5.]).unsqueeze(-1)
    assert torch.allclose(v, explicit, atol=1e-6)
