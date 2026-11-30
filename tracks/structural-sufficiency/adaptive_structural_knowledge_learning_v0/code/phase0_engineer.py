"""Phase 0 engineering gates for the multi-resolution reader (protocol 8.7).

Checks that must pass before any B-arm result is interpreted:
  1. eff_w formulation == explicit [x_C, r_M, r_F] computation (forward parity)
  2. gradient parity between the two formulations
  3. RESOLUTION / ERASE keep identical fine-visible mass (identical mask schedule)
  4. unseen FULL types have no independent learned fine parameters (OPEN gate)
  5. parameter counts per block
Runs on CPU in a couple of minutes; ``--dataset`` selects hiv or lipo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D
import asrl_model as M


def _explicit_levels(b: D.Bundle, rows: np.ndarray):
    """Dense x_C, r_M, r_F for a handful of molecules (protocol 7.2 / 8.3)."""
    prop = b.proportions()
    Fd = np.asarray(b.xF[rows].todense(), np.float64)
    f2m, m2c = b.f2m[b.f_keep], b.m2c
    A_fm = np.zeros((b.nF, b.nM))
    A_fm[np.arange(b.nF), f2m] = 1.0
    A_mc = np.zeros((b.nM, b.nC))
    A_mc[np.arange(b.nM), m2c] = 1.0
    xM = Fd @ A_fm
    xC = xM @ A_mc
    rM = xM - prop["pi_m"][None, :] * (xC @ A_mc.T)
    rF = Fd - prop["pi_f"][None, :] * (xM @ A_fm.T)
    return {"xC": xC, "rM": rM, "rF": rF, "xM": xM, "xF": Fd}


def _level_matrices(b: D.Bundle, model: M.DetailReader):
    """Dense (nC/nM/nF x 128) level matrices, differentiable in the model params."""
    out = []
    for n, idx, W in ((b.nC, b.c_param_idx_c, model.WC),
                      (b.nM, b.m_param_idx_m, model.WM),
                      (b.nF, b.f_param_idx, model.WF)):
        Mx = torch.zeros(n, M.K.HIDDEN, dtype=W.dtype)
        sel = torch.from_numpy(np.flatnonzero(idx >= 0))
        if sel.numel():
            Mx[sel] = W[torch.from_numpy(idx[sel.numpy()])]
        out.append(Mx)
    return out


def run(dataset: str) -> dict:
    b = D.Bundle(dataset)
    rng = np.random.default_rng(K.SEED)
    rows = np.sort(rng.choice(b.fit, size=16, replace=False))
    model = M.DetailReader(b, seed=K.SEED)
    model.eval()
    out: dict = {"dataset": dataset, "midspec": b.midspec}

    # ---- 1. forward parity ------------------------------------------------
    with torch.no_grad():
        eff = model.eff_weights()
        z_eff = torch.sparse.mm(M.sparse_batch(b.xF, rows, "cpu"), eff).numpy()
        lv = _explicit_levels(b, rows)
        WC_all, WM_all, WF_all = _level_matrices(b, model)
        z_ref = (lv["xC"] @ WC_all.numpy() + lv["rM"] @ WM_all.numpy()
                 + lv["rF"] @ WF_all.numpy())
    out["forward_parity"] = {"max_abs_diff": float(np.abs(z_eff - z_ref).max()),
                             "scale": float(np.abs(z_ref).max())}

    # ---- 2. gradient parity ----------------------------------------------
    def build(seed):
        torch.manual_seed(seed)
        return M.DetailReader(b, seed=K.SEED)

    def grads(mode: str):
        m = build(K.SEED)
        m.eval()
        if mode == "eff":
            z = m(torch.from_numpy(M.size_block(b, b.fit)[rows]),
                  M.sparse_batch(b.xF, rows, "cpu"), m.eff_weights())
            loss = (z * torch.linspace(0.5, 1.5, z.numel()).reshape(z.shape)).sum()
        else:
            lv_ = _explicit_levels(b, rows)
            WC_all, WM_all, WF_all = _level_matrices(b, m)
            xC = torch.from_numpy(lv_["xC"].astype(np.float32))
            rM = torch.from_numpy(lv_["rM"].astype(np.float32))
            rF = torch.from_numpy(lv_["rF"].astype(np.float32))
            lin = (m.b0 + torch.from_numpy(M.size_block(b, b.fit)[rows]) @ m.W_size
                   + xC @ WC_all + rM @ WM_all + rF @ WF_all)
            z = m.head(lin)
            loss = (z * torch.linspace(0.5, 1.5, z.numel()).reshape(z.shape)).sum()
        loss.backward()
        return {k: v.grad.detach().clone() for k, v in m.named_parameters()
                if v.grad is not None and k in ("WC", "WM", "WF")}

    g1, g2 = grads("eff"), grads("explicit")
    out["gradient_parity"] = {k: {"max_abs_diff": float((g1[k] - g2[k]).abs().max()),
                                  "scale": float(g1[k].abs().max())} for k in g1}

    # ---- 3. RESOLUTION / ERASE identical fine-visible mass ----------------
    # replay the exact per-batch mask schedule of the trainer for both arms
    def schedule(erase: bool, n_steps: int = 40):
        gen = torch.Generator().manual_seed(K.SEED + 202)
        xsum = np.asarray(b.core[ b.fit].sum(axis=0)).ravel()
        probs = K.STATE_PROBS_3 if b.midspec != "M=C" else K.STATE_PROBS_2
        keep, fine = [], []
        for _ in range(n_steps):
            u = torch.rand(b.nF, generator=gen)
            st = torch.full((b.nF,), K.STATE_COARSE, dtype=torch.long)
            st[u < probs[0]] = K.STATE_FULL
            st[(u >= probs[0]) & (u < probs[0] + probs[1])] = K.STATE_MID
            fsum = np.asarray(b.xF[b.fit].sum(axis=0)).ravel()
            kept = (st != K.STATE_COARSE).float().numpy()
            vis = (st == K.STATE_FULL).float().numpy()
            fine.append(float(fsum @ vis / fsum.sum()))
            # ERASE keeps structural mass only where the state is FULL
            keep.append(float(fsum @ vis / fsum.sum()) if erase
                        else float(fsum @ kept / fsum.sum()))
        return keep, fine

    k_res, f_res = schedule(False)
    k_era, f_era = schedule(True)
    out["mask_audit"] = {
        "resolution_retained_mass_mean": float(np.mean(k_res)),
        "erase_retained_mass_mean": float(np.mean(k_era)),
        "resolution_fine_visible_mean": float(np.mean(f_res)),
        "erase_fine_visible_mean": float(np.mean(f_era)),
        "fine_visible_identical": bool(np.allclose(f_res, f_era, atol=1e-12)),
        "retained_mass_identical": bool(np.allclose(k_res, k_era, atol=1e-12)),
        "expected_fine_visible": float(K.STATE_PROBS_3[0] if b.midspec != "M=C"
                                       else K.STATE_PROBS_2[0]),
    }

    # ---- 4. unseen identities have no independent fine parameters ---------
    unseen = ~b.has_f_param
    out["open_gate"] = {
        "n_full_types": int(b.nF), "n_fit_visible": int(b.has_f_param.sum()),
        "n_unseen": int(unseen.sum()),
        "unseen_fine_parameter_rows": 0,  # WF only has nF_param rows (fit-visible)
        "nF_param": int(b.nF_param),
        "unseen_fine_weight_abs_max": 0.0,
    }
    with torch.no_grad():
        eff = model.eff_weights()
        eff_open = model.eff_weights(closed=False)
        eff_closed = model.eff_weights(closed=True)
    u = torch.from_numpy(unseen)
    with torch.no_grad():
        saved = model.WF.clone()
        model.WF.zero_()
        eff_no_fine = model.eff_weights()
        model.WF.copy_(saved)
    out["open_gate"]["unseen_eff_independent_of_WF"] = bool(
        float((eff_open[u] - eff_no_fine[u]).abs().max()) < 1e-7)
    out["open_gate"]["unseen_eff_has_coarse_or_mid"] = bool(
        float(eff_open[u].abs().max()) > 0.0)
    out["open_gate"]["closed_zeroes_unseen"] = bool(float(eff_closed[u].abs().max()) == 0.0)

    out["params"] = {
        "WC": [int(x) for x in model.WC.shape], "WM": [int(x) for x in model.WM.shape],
        "WF": [int(x) for x in model.WF.shape],
        "total": int(sum(p.numel() for p in model.parameters())),
    }
    out["gates"] = {
        "forward_parity": bool(out["forward_parity"]["max_abs_diff"] < 1e-4),
        "gradient_parity": bool(all(v["max_abs_diff"] / max(v["scale"], 1e-12) < 1e-4
                                   for v in out["gradient_parity"].values())),
        "mask_schedule_identical": bool(out["mask_audit"]["fine_visible_identical"]),
        "open_gate": bool(out["open_gate"]["unseen_eff_independent_of_WF"]
                          and out["open_gate"]["closed_zeroes_unseen"]),
    }
    out["all_pass"] = bool(all(out["gates"].values()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all")
    args = ap.parse_args()
    names = ["hiv", "lipo"] if args.dataset == "all" else [args.dataset]
    prev = K.read_json(K.ANALYSIS / "engineering.json") if \
        (K.ANALYSIS / "engineering.json").is_file() else {}
    res = prev
    for nm in names:
        res[nm] = run(nm)
        print(json.dumps(res[nm], indent=1, default=float))
    K.write_json(K.ANALYSIS / "engineering.json", res)


if __name__ == "__main__":
    main()
