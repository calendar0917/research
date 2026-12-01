"""SDLG-v0 execution gates.  Every forward/gradient check goes through train_arm."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import sdlg_model as M
import asrl_data as D


class MiniBundle:
    """Small attributed multi-subtype hierarchy (6 FULL, 3 MID, 2 COARSE)."""

    def __init__(self):
        rng = np.random.default_rng(7)
        self.name = "hiv-mini"
        self.midspec = "M_ENV"
        n, nF, nM, nC = 240, 6, 3, 2
        self.nF, self.nM, self.nC = nF, nM, nC
        dens = rng.random((n, nF)) < 0.45
        X = sp.csr_matrix((rng.integers(1, 3, size=dens.sum()).astype(np.float64),
                           np.where(dens)))
        self.xF = X.tocsr()
        self.nP = 0
        self.prim = sp.csr_matrix((n, 0))
        self.a_core_f = np.arange(nF)
        self.a_all_f = np.arange(nF)
        self.a_core_c = np.array([0, 1], np.int64)
        coarse = sp.csr_matrix(rng.integers(0, 3, size=(n, nC)).astype(np.float64))
        self.core = sp.hstack([self.xF, coarse], format="csr")
        self.all = self.core
        self.a_core_src = np.arange(nF + nC)
        self.fold = np.r_[np.zeros(160, np.int8), np.ones(40, np.int8),
                          np.full(40, 2, np.int8)]
        self.fit = np.flatnonzero(self.fold == 0)
        self.check = np.flatnonzero(self.fold == 1)
        self.valid = np.flatnonzero(self.fold == 2)
        self.y = rng.integers(0, 2, size=n).astype(np.float64)
        self.n_atoms = rng.integers(3, 12, size=n)
        self.n_bonds = self.n_atoms + rng.integers(-1, 3, size=n)
        self.scaffold = rng.integers(0, 20, size=n)
        self.raw = {"path": "mini", "sha256": "mini"}
        self.nF_param, self.nM_param, self.nC_param = nF, nM, nC
        self.c_gather = np.array([0, 0, 0, 1, 1, 1], np.int64)
        self.m_gather = np.array([0, 0, 1, 1, 2, 2], np.int64)
        self.f_gather = np.arange(nF, dtype=np.int64)
        self.c_of_m_param = np.array([0, 0, 1], np.int64)
        self.m_of_f_param = np.array([0, 0, 1, 1, 2, 2], np.int64)
        self.pi_f_param = np.array([0.6, 0.4, 0.3, 0.7, 0.5, 0.5], np.float32)
        self.pi_m_param = np.array([0.55, 0.45, 1.0], np.float32)
        self.has_m_param = np.ones(nF, np.float32)
        self.has_f_param = np.ones(nF, np.float32)
        self.fam = np.array([0, 0, 1, 1, 1, -1, -1, -1, -1], np.int64)


def ref_eff(model, raw):
    WC = torch.cat([model.WC, torch.zeros(1, K.HIDDEN)])
    WM = torch.cat([model.WM, torch.zeros(1, K.HIDDEN)])
    WF = torch.cat([model.WF, torch.zeros(1, K.HIDDEN)])
    if raw:
        return (WC[model.c_gather] + model.has_m[:, None] * WM[model.m_gather]
                + model.has_f[:, None] * WF[model.f_gather])
    wc_avg = torch.zeros(model.nC_param + 1, K.HIDDEN)
    wc_avg.index_add_(0, model.c_of_m, model.pi_m[:, None] * WM[: model.nM_param])
    wm_avg = torch.zeros(model.nM_param + 1, K.HIDDEN)
    wm_avg.index_add_(0, model.m_of_f, model.pi_f[:, None] * WF[: model.nF_param])
    return (WC[model.c_gather]
            + model.has_m[:, None] * (WM[model.m_gather] - wc_avg[model.c_gather])
            + model.has_f[:, None] * (WF[model.f_gather] - wm_avg[model.m_gather]))


def ref_z(model, xs, xb, eff):
    z = model.b0 + xs @ model.W_size + torch.sparse.mm(xb, eff)
    return model.head(z)


def explicit_group_omega(W, fam, ratio=3.0):
    elig = fam >= 0
    e_mean = W.new_zeros(())
    e_detail = W.new_zeros(())
    idxs = []
    for c in torch.unique(fam[elig]).tolist():
        sel = torch.nonzero(fam == c)
        idxs.append(sel)
        w = W[sel]
        mu = w.mean(0)
        e_mean = e_mean + sel.numel() * (mu * mu).sum()
        e_detail = e_detail + ((w - mu) ** 2).sum()
    p = int(elig.sum())
    g = len(idxs)
    q = (p - g) / p
    omega = (e_mean + ratio * e_detail) / (1 + 2 * q)
    return omega + (W[~elig] ** 2).sum(), float(e_mean), float(e_detail), p, g, q


def group_matrix(fam, ratio=3.0):
    elig = fam >= 0
    p = int(elig.sum())
    g = int(torch.unique(fam[elig]).numel())
    q = (p - g) / p
    G = torch.zeros(p, p, dtype=torch.float64)
    pos = -torch.ones(fam.numel(), dtype=torch.long)
    pos[elig] = torch.arange(p)
    for c in torch.unique(fam[elig]).tolist():
        sel = pos[fam == c]
        k = sel.numel()
        one = torch.ones(k, k, dtype=torch.float64) / k
        block = one / (1 + 2 * q) + (torch.eye(k, dtype=torch.float64) - one) * ratio / (1 + 2 * q)
        G[sel[:, None], sel[None, :]] = block
    return G, p, g, q


def run_detail_gates(out: dict, tmp: Path):
    b = MiniBundle()
    checks = {}
    y = b.y
    pos = float(y[b.fit].sum())
    neg = float(b.fit.size - pos)
    w_full = np.where(y > 0, b.fit.size / (2 * pos), b.fit.size / (2 * neg))
    w_full = w_full / w_full[b.fit].mean()
    yz = y

    init_models = {}
    for param in ("raw", "detail"):
        torch.manual_seed(0)
        np.random.seed(0)
        model = M.DetailReader(b, seed=0)
        if param == "detail":
            from copy import deepcopy
            raw = deepcopy(model)
            model = M.detail_from_raw(raw, b)
        init_models[param] = model
    a = init_models["raw"].eff_weights(raw=True)
    d = init_models["detail"].eff_weights(raw=False)
    checks["initial_raw_detail_function_maxdiff"] = float((a - d).abs().max())
    size = M.size_block(b, b.fit)
    rows = b.check
    pr = M.predict(init_models["raw"], b.xF, size, rows, "cpu", kind="detail", raw=True)
    pd = M.predict(init_models["detail"], b.xF, size, rows, "cpu", kind="detail", raw=False)
    checks["initial_prediction_maxdiff"] = float(np.max(np.abs(pr - pd)))

    for param in ("raw", "detail"):
        rec = {"batch_forward_maxdiff": 0.0, "grad_maxdiff": 0.0,
               "post_update_train_eval_maxdiff": 0.0, "n_batches": 0}
        state = {"count": 0}

        def batch_hook(h, param=param, rec=rec):
            model = h["model"]
            with torch.no_grad():
                eff = ref_eff(model, param == "raw")
                z = ref_z(model, h["xs"], h["xb"], eff)
                rec["batch_forward_maxdiff"] = max(
                    rec["batch_forward_maxdiff"], float((z - h["z"]).abs().max()))
                rec["n_batches"] += 1

        def grad_hook(h, param=param, rec=rec):
            model = h["model"]
            eff = ref_eff(model, param == "raw")
            z = ref_z(model, h["xs"], h["xb"], eff)
            sel = h["start"]
            # same batch as the hook (first batch of the epoch/step ordering is known)
            idx = h.get("sel")
            yy = torch.from_numpy(yz[idx].astype(np.float32))
            ww = torch.from_numpy(w_full[idx].astype(np.float32))
            task = torch.nn.functional.binary_cross_entropy_with_logits(z, yy, weight=ww)
            grads = torch.autograd.grad(task, list(model.parameters()), retain_graph=False)
            md = 0.0
            for p_, g_ in zip(model.parameters(), grads):
                if p_.grad is None:
                    continue
                scale = max(float(g_.abs().max()), 1e-9)
                md = max(md, float((p_.grad - g_).abs().max()) / scale)
            rec["grad_maxdiff"] = max(rec["grad_maxdiff"], md)

        def step_hook(h, param=param, rec=rec):
            if h["ep"] > 1:
                return
            model = h["model"]
            was_training = model.training
            model.eval()
            with torch.no_grad():
                eff = model.eff_weights(raw=(param == "raw"))
                z_eval = M.ref_z(model, h["xs"], h["xb"], eff) if False else None
                eff_ref = ref_eff(model, param == "raw")
                z_eval = ref_z(model, h["xs"], h["xb"], eff_ref)
            model.train()
            with torch.no_grad():
                z_train = model(h["xs"], h["xb"], eff_ref)
            rec["post_update_train_eval_maxdiff"] = max(
                rec["post_update_train_eval_maxdiff"],
                float((z_train - z_eval).abs().max()))

        spec = {"arm": f"GATE-{param}", "seed": 0, "kind": "detail",
                "parameterisation": param, "epochs": 2, "gate_no_dropout": True,
                "select": "closed"}
        out_dir = tmp / f"gate_{param}"
        M.train_arm(b, spec, out_dir=out_dir, verbose=False,
                    hooks={"batch": batch_hook, "grad": grad_hook, "step": step_hook})
        # checkpoint replay
        ck = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=False)
        model = M.DetailReader(b, seed=0)
        model.load_state_dict(ck["state_dict"])
        p = M.predict(model, b.xF, size, rows, "cpu", kind="detail", raw=(param == "raw"))
        z = np.load(out_dir / "chosen_predictions.npz")
        rec["checkpoint_replay_maxdiff"] = float(np.max(np.abs(p - z["check_logit"])))
        out[param] = rec
    out.update(checks)


def run_group_gates(out: dict):
    b = MiniBundle()
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    W = (torch.randn(9, K.HIDDEN, generator=gen, dtype=torch.float32) * 0.1
         ).requires_grad_(True)
    fam = torch.as_tensor(b.fam)
    sg = M.group_omega(W, fam)
    ex, e_mean, e_detail, p, g, q = explicit_group_omega(W, fam)
    out["group_scatter_vs_explicit"] = float((sg - ex).abs())
    out["group_decomposition_error"] = float(abs(e_mean + e_detail -
                                                 float((W[fam >= 0] ** 2).sum())))
    G, p2, g2, q2 = group_matrix(fam)
    quad = float(torch.einsum("ph,pq,qh->", W[fam >= 0].double(), G, W[fam >= 0].double()))
    other_norm = float((W[fam < 0] ** 2).sum())
    out["group_quadratic_identity"] = float(abs(quad - (ex.item() - other_norm)))
    tr = float(torch.diagonal(G).sum())
    out["group_trace"] = tr
    out["group_trace_expected"] = float(p)
    ev = torch.linalg.eigvalsh(G)
    out["group_spectrum_close"] = float(max(abs(float(ev[0]) - 1.0 / (1 + 2 * q)),
                                            abs(float(ev[-1]) - 3.0 / (1 + 2 * q))))
    grad_sg = torch.autograd.grad(sg, W)[0]
    grad_ex = 2 * (G @ W[fam >= 0].double()).float()
    out["group_grad_maxdiff"] = float((grad_sg[fam >= 0] - grad_ex).abs().max())
    out["group_grad_norm"] = float(grad_sg.norm())
    out["group_other_grad_norm"] = float(grad_sg[fam < 0].norm())
    # G-ISO penalty identity through the formal path
    flat = MiniBundle()
    spec = {"arm": "GATE-ISO", "seed": 0, "kind": "flat", "use": "all",
            "l2_struct": 0.003, "epochs": 1, "gate_no_dropout": True}
    rec = {}

    def iso_hook(h):
        model = h["model"]
        with torch.no_grad():
            rec["pen_ref"] = 0.0015 * float((model.W * model.W).sum())
            rec["pen_actual"] = float(h["pen"])
            rec["forward_diff"] = 0.0

    with tempfile.TemporaryDirectory() as td:
        M.train_arm(flat, spec, out_dir=Path(td) / "iso", verbose=False,
                    hooks={"batch": iso_hook})
    out["iso_penalty_maxdiff"] = abs(rec["pen_ref"] - rec["pen_actual"])
    # arms' initial prediction / parameter equality
    ms = []
    for _ in range(3):
        torch.manual_seed(0)
        np.random.seed(0)
        ms.append(M.build_flat(flat, "all", seed=0))
    for m in ms:
        m.eval()
    with torch.no_grad():
        z = [m(torch.from_numpy(K.size_block(flat, flat.fit)[flat.check]).float(),
               M.sparse_batch(flat.all, flat.check, "cpu")) for m in ms]
    out["arm_initial_prediction_maxdiff"] = float(max((z[0] - z[1]).abs().max(),
                                                      (z[0] - z[2]).abs().max()))
    out["arm_param_counts_equal"] = bool(len({sum(p.numel() for p in m.parameters())
                                              for m in ms}) == 1)


def run_family_gates(out: dict):
    for ds, use in (("hiv", "core"), ("lipo", "all")):
        b = D.Bundle(ds)
        z = np.load(K.ANALYSIS / f"group_assignments_{ds}.npz")
        ids, fam = np.asarray(z["ids"], np.int64), np.asarray(z["fam_real"], np.int64)
        z.close()
        # every eligible FULL id's coarse parent must be the real canonical projection
        f2c = b.m2c[b.f2m]
        bad = 0
        for f, a in zip(ids[fam >= 0].tolist(), fam[fam >= 0].tolist()):
            ck = D.project_key(b.full_keys[f], D.COARSE_ATOM_COLS, D.COARSE_BOND_COLS)
            cmap = b.c_keys[int(f2c[f])]
            bad += int(ck != cmap)
        out[ds] = {"eligible": int((fam >= 0).sum()),
                   "canonical_parent_mismatch": int(bad),
                   "family_ids_n": int(np.unique(fam[fam >= 0]).size)}


def main():
    tmp = Path(tempfile.mkdtemp(prefix="sdlg_gates_"))
    out = {"gates": {}, "tmp": str(tmp)}
    run_detail_gates(out["gates"], tmp)
    run_group_gates(out["gates"])
    run_family_gates(out["gates"])
    out["pass"] = bool(
        out["gates"]["raw"]["batch_forward_maxdiff"] < 1e-5
        and out["gates"]["raw"]["grad_maxdiff"] < 1e-4
        and out["gates"]["raw"]["post_update_train_eval_maxdiff"] < 1e-5
        and out["gates"]["raw"]["checkpoint_replay_maxdiff"] < 1e-5
        and out["gates"]["detail"]["batch_forward_maxdiff"] < 1e-5
        and out["gates"]["detail"]["grad_maxdiff"] < 1e-4
        and out["gates"]["detail"]["post_update_train_eval_maxdiff"] < 1e-5
        and out["gates"]["detail"]["checkpoint_replay_maxdiff"] < 1e-5
        and out["gates"]["initial_raw_detail_function_maxdiff"] < 1e-5
        and out["gates"]["initial_prediction_maxdiff"] < 1e-5
        and out["gates"]["group_scatter_vs_explicit"] < 1e-5
        and out["gates"]["group_decomposition_error"] < 1e-4
        and out["gates"]["group_quadratic_identity"] < 1e-4
        and abs(out["gates"]["group_trace"] - out["gates"]["group_trace_expected"]) < 1e-6
        and out["gates"]["group_spectrum_close"] < 1e-6
        and out["gates"]["group_grad_maxdiff"] < 1e-5
        and out["gates"]["group_grad_norm"] > 0
        and out["gates"]["iso_penalty_maxdiff"] < 1e-6
        and out["gates"]["arm_initial_prediction_maxdiff"] < 1e-6
        and out["gates"]["arm_param_counts_equal"]
        and all(v["canonical_parent_mismatch"] == 0 for k, v in out["gates"].items()
                if k in ("hiv", "lipo")))
    K.write_json(K.ANALYSIS / "verification.json", out)
    print(json.dumps(out, indent=2, default=float))
    if not out["pass"]:
        raise SystemExit("GATES FAILED")


if __name__ == "__main__":
    main()
