"""P0: restore the historical strong baseline and verify the cached path.

Three arms on D0/s0, all reproduction of the historical ALL/SHARE-LIN-REAL
(``structural_role_sharing_route_8h_v0``, Dev 0.5936):

* ``LEGACY-EXACT``  : the historical sparse code path and the historical
  initialisation, executed by the historical ``rs_train.train`` (read-only).
* ``CACHE-LEGACY``  : ``q = U D`` cache, initial state *copied* from the
  calibrated historical model (same ``B``, bias, LN, output projection, reader).
* ``CACHE-PREACT``  : same initial state, only the scale changed to the recent
  preactivation-RMS = 1 rule.

``equivalence()`` verifies forward / gradient / first-optimizer-step equality of
the sparse and the cached computation on one batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sp_common as C
import sp_model as M
import sp_train as T


def _legacy(split: str):
    import rs_data as RD
    import rs_model as RM

    x = C.load_x(split)
    d = C.load_desc(split)
    p = int(x["role_k"].size)
    model = RM.build("SHARE-LIN-REAL", p, C.SEED, basis=d["basis"])
    calib = model.calibrate()
    data = RD.load_split(split, "ALL", "log1p")
    return model, data, calib


def equivalence(split: str = "D0", batch: int = 8, seed: int = C.SEED) -> dict:
    """Forward / gradient / first-step equality of sparse and cached paths."""
    torch.manual_seed(seed)
    legacy, legacy_data, legacy_calib = _legacy(split)
    legacy = legacy.double()
    spec = {"arm": "SHARED-NL", "repr": "GLOBAL-128", "transform": "LOG",
            "init": "copy_legacy", "local_dropout": 0.2}
    cached, assets = T.build_arm(split, spec)
    cached = cached.double()

    # ---- identity of the copied parameters
    state = legacy.state_dict()
    ident = {
        "B_eq_b_gen": float((cached.B.detach() - state["b_gen"].double()).abs().max()),
        "b_eq_b1": float((cached.b.detach() - state["b1"].double()).abs().max()),
        "ln_w": float((cached.ln.weight.detach() - state["ln.weight"].double()).abs().max()),
        "ln_b": float((cached.ln.bias.detach() - state["ln.bias"].double()).abs().max()),
        "w2_w": float((cached.C.weight.detach() - state["w2.weight"].double()).abs().max()),
        "w2_b": float((cached.C.bias.detach() - state["w2.bias"].double()).abs().max()),
    }
    reader_max = 0.0
    for k, v in legacy.predictor.state_dict().items():
        reader_max = max(reader_max, float((cached.reader.state_dict()[k].double() - v.double()).abs().max()))
    ident["reader"] = reader_max

    # ---- same batch through both computations
    indices = legacy_data.fit_index[:batch]
    import rs_data as RD
    legacy_batch = RD.make_batch(legacy_data, indices, torch.device("cpu"))
    legacy_batch["x"] = legacy_batch["x"].double()
    legacy_batch["y"] = legacy_batch["y"].double()
    legacy_batch["n"] = legacy_batch["n"].double()
    sp_data = T.SPData(split, assets["q"], "LOG")
    sel = torch.as_tensor(np.concatenate([
        np.arange(int(sp_data.graph_atom_ptr[j]), int(sp_data.graph_atom_ptr[j] + sp_data.n_atoms[j]))
        for j in indices.tolist()]), dtype=torch.long)
    cache_batch = {
        "q": torch.as_tensor(assets["q"])[sel].double(),
        "n": torch.as_tensor(sp_data.n_atoms[indices].astype(np.float64)),
        "y": torch.as_tensor(sp_data.y_std[indices]).view(-1).double(),
        "atom_graph": torch.as_tensor(np.repeat(np.arange(indices.size),
                                                sp_data.n_atoms[indices])),
    }
    legacy.eval()
    cached.eval()
    with torch.no_grad():
        p_legacy = legacy(legacy_batch).double()
        p_cache = cached(cache_batch).double()
    fwd = {"max_abs": float((p_legacy - p_cache).abs().max()),
           "rel": float(((p_legacy - p_cache).abs().max() / max(1e-12, p_legacy.abs().max())))}
    # local preactivation (before the frozen reader) is the exact quantity of interest
    with torch.no_grad():
        pre_legacy = legacy.atom_pre(legacy_batch)
        pre_cache = cache_batch["q"] @ cached.B + cached.b
    pre = {"max_abs": float((pre_legacy - pre_cache).abs().max()),
           "scale": float(pre_legacy.abs().max())}

    # ---- gradients (dropout masks aligned by re-seeding)
    torch.manual_seed(12345)
    legacy.train()
    loss_l = F.mse_loss(legacy(legacy_batch).view(-1), legacy_batch["y"].view(-1))
    loss_l.backward()
    torch.manual_seed(12345)
    cached.train()
    loss_c = F.mse_loss(cached(cache_batch).view(-1), cache_batch["y"].view(-1))
    loss_c.backward()
    grads = {
        "loss_abs": float((loss_l.double() - loss_c.double()).abs()),
        "B_vs_b_gen": float((cached.B.grad.double() - legacy.b_gen.grad.double()).abs().max()),
        "b_vs_b1": float((cached.b.grad.double() - legacy.b1.grad.double()).abs().max()),
        "w2_weight": float((cached.C.weight.grad.double() - legacy.w2.weight.grad.double()).abs().max()),
        "w2_bias": float((cached.C.bias.grad.double() - legacy.w2.bias.grad.double()).abs().max()),
    }
    rmax = 0.0
    lparams = dict(legacy.predictor.named_parameters())
    for k, v in cached.reader.named_parameters():
        rmax = max(rmax, float((v.grad.double() - lparams[k].grad.double()).abs().max()))
    grads["reader"] = rmax

    # ---- one identical optimizer step
    for m in (legacy, cached):
        m.zero_grad(set_to_none=True)
        for p_ in m.parameters():
            p_.grad = None
    torch.manual_seed(12345)
    legacy.train()
    F.mse_loss(legacy(legacy_batch).view(-1), legacy_batch["y"].view(-1)).backward()
    torch.manual_seed(12345)
    cached.train()
    F.mse_loss(cached(cache_batch).view(-1), cache_batch["y"].view(-1)).backward()
    opt_l = torch.optim.AdamW(legacy.parameters(), lr=1e-3, betas=(0.9, 0.999),
                              eps=1e-8, weight_decay=1e-5)
    opt_c = torch.optim.AdamW(cached.parameters(), lr=1e-3, betas=(0.9, 0.999),
                              eps=1e-8, weight_decay=1e-5)
    torch.nn.utils.clip_grad_norm_(legacy.parameters(), 5.0)
    torch.nn.utils.clip_grad_norm_(cached.parameters(), 5.0)
    opt_l.step()
    opt_c.step()
    step = {"B_vs_b_gen": float((cached.B.detach().double() - legacy.b_gen.detach().double()).abs().max()),
            "b": float((cached.b.detach().double() - legacy.b1.detach().double()).abs().max()),
            "w2_weight": float((cached.C.weight.detach().double() - legacy.w2.weight.detach().double()).abs().max())}
    legacy.eval()
    cached.eval()
    with torch.no_grad():
        post = float((legacy(legacy_batch).double() - cached(cache_batch).double()).abs().max())

    out = {"split": split, "batch_graphs": int(batch), "dtype": "float64",
           "identity": ident, "forward": fwd, "local_response_pre": pre,
           "gradients": grads, "first_step": step,
           "post_step_forward_max_abs": post,
           "legacy_calibration": legacy_calib,
           "cache_init": assets["init"],
           "note": ("sparse vs cached forward differ only by float summation order; "
                    "gradients and optimizer state are algebraically identical "
                    "because q B = X (D B) and D has orthonormal columns")}
    gscale = float(max(legacy.b_gen.grad.abs().max(), 1e-30))
    out["gradient_relative"] = {"B_vs_b_gen": grads["B_vs_b_gen"] / gscale,
                                "w2_weight": grads["w2_weight"] / float(
                                    max(legacy.w2.weight.grad.abs().max(), 1e-30)),
                                "reader": grads["reader"] / float(max(
                                    legacy.predictor[0].weight.grad.abs().max(), 1e-30))}
    # q is stored in float32 (as used in training); everything else is float64
    out["pass"] = bool(max(ident.values()) < 1e-12 and fwd["max_abs"] < 1e-5
                       and out["gradient_relative"]["B_vs_b_gen"] < 1e-6
                       and post < 1e-5)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    res = equivalence(args.split, args.batch)
    out = Path(args.out) if args.out else C.ANALYSIS / f"p0_equivalence_{args.split}.json"
    C.write_json(out, res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
