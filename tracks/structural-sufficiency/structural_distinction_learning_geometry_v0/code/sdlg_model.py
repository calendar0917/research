"""SDLG-v0 single-model readers and training protocol (ASKL-v0 execution, fixed).

This is the *formal* training/evaluation entry for the round.  The only changes
relative to ASKL-v0 are (a) one explicit parameterisation dispatch shared by
training, evaluation, checkpoint replay and refit inference and (b) an optional
structure-group quadratic penalty whose regulariser has the same trace as plain
L2.  Readers, recipes, initialisation and prediction form are unchanged.

Reader (identical for every arm, protocol 5.1)::

    z = b0 + size @ W_size + sum_s x_s * eff_w[s]          # first layer, 128
    h = dropout(relu(z)); h = dropout(relu(h @ W2 + b2)); out = h @ w3 + b3

``eff_w`` is the per-structure-type effective first-layer response.  For the flat
(A) arms it is the column weight itself.  For the multi-resolution (B) arms it is
assembled from the C / M / F coordinates exactly as in protocol 7.3-7.4 and 8.3,
so ``[x_C, r_M, r_F]`` recovers the original FULL counts and the RAW / DETAIL
initial functions coincide.  One model -> one prediction; no message passing, no
hidden-state input, no teacher, no ensemble.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

import sdlg_common as K
import asrl_data as D


# ---------------------------------------------------------------------------
# structure-group penalty (SDLG phase G)
# ---------------------------------------------------------------------------
def group_omega(W: torch.Tensor, fam: torch.Tensor, ratio: float = 3.0) -> torch.Tensor:
    """Trace-matched distinction/common penalty over the eligible row subspace.

    ``fam`` is an int64 vector of length n_cols; entries >= 0 are eligible
    family ids, -1 marks rows that keep plain L2.  With p eligible rows and g
    non-singleton families, q=(p-g)/p and

        Omega = (E_mean + ratio*E_detail)/(1+2q) + ||W_other||^2

    has the same total regulariser trace as ||W||^2 (ratio=3).
    """
    elig = fam >= 0
    other = (W[~elig] ** 2).sum()
    if not bool(elig.any()):
        return other
    idx = fam[elig]
    Wg = W[elig]
    g = int(idx.max().item()) + 1
    p = int(idx.numel())
    k = torch.bincount(idx, minlength=g).to(W.dtype)
    sums = torch.zeros(g, W.shape[1], dtype=W.dtype, device=W.device)
    sums = sums.index_add(0, idx, Wg)
    mu = sums / k[:, None]
    e_mean = (k[:, None] * mu * mu).sum()
    centred = Wg - mu[idx]
    e_detail = (centred * centred).sum()
    q = float(p - g) / float(p)
    return (e_mean + ratio * e_detail) / (1.0 + 2.0 * q) + other


def group_stats(W: torch.Tensor, fam: torch.Tensor, ratio: float = 3.0) -> dict:
    elig = fam >= 0
    Wg = W[elig]
    idx = fam[elig]
    g = int(idx.max().item()) + 1
    p = int(idx.numel())
    k = torch.bincount(idx, minlength=g).to(W.dtype)
    sums = torch.zeros(g, W.shape[1], dtype=W.dtype, device=W.device)
    sums = sums.index_add(0, idx, Wg)
    mu = sums / k[:, None]
    e_mean = float((k[:, None] * mu * mu).sum())
    centred = Wg - mu[idx]
    e_detail = float((centred * centred).sum())
    other = float((W[~elig] ** 2).sum())
    q = float(p - g) / float(p)
    omega = (e_mean + ratio * e_detail) / (1.0 + 2.0 * q) + other
    return {"p": p, "g": g, "q": q, "e_mean": e_mean, "e_detail": e_detail,
            "omega_other": other, "omega_group": omega,
            "trace_group": float(g + ratio * (p - g)) / (1.0 + 2.0 * q),
            "trace_total": float(g + ratio * (p - g)) / (1.0 + 2.0 * q) + float((~elig).sum()),
            "eligible_norm": float((Wg * Wg).sum()),
            "other_norm": other}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sparse_batch(X: sp.csr_matrix, idx: np.ndarray, device) -> torch.Tensor:
    Xb = X[idx]
    crow = torch.from_numpy(np.asarray(Xb.indptr, np.int64))
    col = torch.from_numpy(np.asarray(Xb.indices, np.int64))
    val = torch.from_numpy(np.asarray(Xb.data, np.float32))
    return torch.sparse_csr_tensor(crow, col, val, size=(int(idx.size), X.shape[1]),
                                   device=device)


def _init_linear(n_in: int, n_out: int, gen: torch.Generator) -> torch.Tensor:
    bound = 1.0 / math.sqrt(max(n_in, 1))
    return (torch.rand(n_in, n_out, generator=gen, dtype=torch.float32) * 2 - 1) * bound


def size_block(b: D.Bundle, ref_rows: np.ndarray, clip: float = 10.0) -> np.ndarray:
    sl = np.column_stack([np.log1p(b.n_atoms), np.log1p(b.n_bonds)]).astype(np.float64)
    mu, sd = sl[ref_rows].mean(axis=0), sl[ref_rows].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.clip((sl - mu) / sd, -clip, clip).astype(np.float32)


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------
class FlatReader(nn.Module):
    """A-arm: one sparse exact-count matrix plus the two size features."""

    def __init__(self, n_cols: int, seed: int = K.SEED):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(_init_linear(n_cols, K.HIDDEN, gen))
        self.W_size = nn.Parameter(_init_linear(2, K.HIDDEN, gen))
        self.b0 = nn.Parameter(torch.zeros(K.HIDDEN))
        self.h2 = nn.Linear(K.HIDDEN, K.HIDDEN)
        self.out = nn.Linear(K.HIDDEN, 1)
        self.drop = nn.Dropout(K.DROPOUT)

    def forward(self, x_size, x_struct, struct_scale=None):
        W = self.W if struct_scale is None else self.W * struct_scale[:, None]
        z = self.b0 + x_size @ self.W_size + torch.sparse.mm(x_struct, W)
        z = self.drop(torch.relu(z))
        z = self.drop(torch.relu(self.h2(z)))
        return self.out(z).squeeze(-1)


class DetailReader(nn.Module):
    """B-arm: independent C / M / F coordinates with conditional-detail residuals."""

    def __init__(self, b: D.Bundle, seed: int = K.SEED):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.nC_param, self.nM_param, self.nF_param = b.nC_param, b.nM_param, b.nF_param
        fan = self.nC_param + self.nM_param + self.nF_param
        self.WC = nn.Parameter(_init_linear(self.nC_param, K.HIDDEN, gen))
        self.WM = nn.Parameter(_init_linear(self.nM_param, K.HIDDEN, gen))
        self.WF = nn.Parameter(_init_linear(self.nF_param, K.HIDDEN, gen))
        self.W_size = nn.Parameter(_init_linear(2, K.HIDDEN, gen))
        self.b0 = nn.Parameter(torch.zeros(K.HIDDEN))
        self.h2 = nn.Linear(K.HIDDEN, K.HIDDEN)
        self.out = nn.Linear(K.HIDDEN, 1)
        self.drop = nn.Dropout(K.DROPOUT)
        for name, arr in (("c_gather", b.c_gather), ("m_gather", b.m_gather),
                          ("f_gather", b.f_gather), ("c_of_m", b.c_of_m_param),
                          ("m_of_f", b.m_of_f_param)):
            self.register_buffer(name, torch.from_numpy(arr.astype(np.int64)))
        self.register_buffer("pi_f", torch.from_numpy(b.pi_f_param.astype(np.float32)))
        self.register_buffer("pi_m", torch.from_numpy(b.pi_m_param.astype(np.float32)))
        self.register_buffer("has_m", torch.from_numpy(b.has_m_param.astype(np.float32)))
        self.register_buffer("has_f", torch.from_numpy(b.has_f_param.astype(np.float32)))

    # -- level arithmetic ----------------------------------------------------
    def _pads(self):
        WC = torch.cat([self.WC, torch.zeros(1, K.HIDDEN, device=self.WC.device)])
        WM = torch.cat([self.WM, torch.zeros(1, K.HIDDEN, device=self.WM.device)])
        WF = torch.cat([self.WF, torch.zeros(1, K.HIDDEN, device=self.WF.device)])
        return WC, WM, WF

    def _averages(self, WC, WM, WF):
        wc_avg = torch.zeros(self.nC_param + 1, K.HIDDEN, device=WC.device)
        wc_avg.index_add_(0, self.c_of_m, self.pi_m[:, None] * WM[: self.nM_param])
        wm_avg = torch.zeros(self.nM_param + 1, K.HIDDEN, device=WF.device)
        wm_avg.index_add_(0, self.m_of_f, self.pi_f[:, None] * WF[: self.nF_param])
        return wc_avg, wm_avg

    def eff_weights(self, state: torch.Tensor | None = None, erase: bool = False,
                    raw: bool = False, closed: bool = False) -> torch.Tensor:
        """Effective first-layer response for every stored FULL type."""
        WC, WM, WF = self._pads()
        if raw:
            vm = self.has_m if state is None else (state != K.STATE_COARSE).float()
            vf = self.has_f if state is None else (state == K.STATE_FULL).float() * self.has_f
            eff = WC[self.c_gather] + vm[:, None] * WM[self.m_gather] \
                + vf[:, None] * WF[self.f_gather]
        else:
            wc_avg, wm_avg = self._averages(WC, WM, WF)
            vm = self.has_m if state is None else (state != K.STATE_COARSE).float() * self.has_m
            vf = self.has_f if state is None else (state == K.STATE_FULL).float() * self.has_f
            eff = WC[self.c_gather] \
                + vm[:, None] * (WM[self.m_gather] - wc_avg[self.c_gather]) \
                + vf[:, None] * (WF[self.f_gather] - wm_avg[self.m_gather])
        if erase:
            kept = (state == K.STATE_FULL).float() if state is not None else self.has_f
            eff = eff * kept[:, None]
        if closed:
            eff = eff * self.has_f[:, None]
        return eff

    def head(self, z):
        z = self.drop(torch.relu(z))
        z = self.drop(torch.relu(self.h2(z)))
        return self.out(z).squeeze(-1)

    def forward(self, x_size, x_struct, eff_w=None):
        if eff_w is None:
            eff_w = self.eff_weights()
        z = self.b0 + x_size @ self.W_size + torch.sparse.mm(x_struct, eff_w)
        return self.head(z)


# ---------------------------------------------------------------------------
# model construction with matched initialisation
# ---------------------------------------------------------------------------
def build_flat(b: D.Bundle, use: str, seed: int = K.SEED) -> FlatReader:
    core = FlatReader(int(b.core.shape[1]), seed=seed)
    if use == "core":
        return core
    model = FlatReader(int(b.all.shape[1]), seed=seed)
    with torch.no_grad():
        model.W[b.a_core_src] = core.W.clone()
        model.W_size.copy_(core.W_size)
        model.b0.copy_(core.b0)
        model.h2.weight.copy_(core.h2.weight)
        model.h2.bias.copy_(core.h2.bias)
        model.out.weight.copy_(core.out.weight)
        model.out.bias.copy_(core.out.bias)
    return model


def detail_from_raw(raw: DetailReader, b: D.Bundle) -> DetailReader:
    """Protocol 8.5 parameter transform (RAW -> DETAIL), exact initial equality."""
    det = DetailReader(b, seed=K.SEED)
    with torch.no_grad():
        pi_f = torch.from_numpy(b.pi_f_param.astype(np.float32))
        pi_m = torch.from_numpy(b.pi_m_param.astype(np.float32))
        m_of_f = torch.from_numpy(b.m_of_f_param.astype(np.int64))
        c_of_m = torch.from_numpy(b.c_of_m_param.astype(np.int64))
        # W_M^d = W_M^r + P_F W_F^r
        contrib = torch.zeros(b.nM_param + 1, K.HIDDEN)
        contrib.index_add_(0, m_of_f, pi_f[:, None] * raw.WF)
        det.WM.copy_(raw.WM + contrib[: b.nM_param])
        det.WF.copy_(raw.WF)
        # W_C^d = W_C^r + P_M W_M^d
        wc_avg = torch.zeros(b.nC_param + 1, K.HIDDEN)
        wc_avg.index_add_(0, c_of_m, pi_m[:, None] * det.WM)
        det.WC.copy_(raw.WC + wc_avg[: b.nC_param])
        det.W_size.copy_(raw.W_size)
        det.b0.copy_(raw.b0)
        det.h2.weight.copy_(raw.h2.weight)
        det.h2.bias.copy_(raw.h2.bias)
        det.out.weight.copy_(raw.out.weight)
        det.out.bias.copy_(raw.out.bias)
    return det


# ---------------------------------------------------------------------------
# evaluation / training
# ---------------------------------------------------------------------------
def predict(model, X: sp.csr_matrix, size: np.ndarray, rows: np.ndarray, device,
            kind: str = "flat", **kw) -> np.ndarray:
    model.eval()
    eff = model.eff_weights(**kw) if kind == "detail" else None
    out = np.empty(rows.size, np.float64)
    with torch.no_grad():
        for start in range(0, rows.size, 4096):
            sel = rows[start:start + 4096]
            xs = torch.from_numpy(size[sel]).to(device)
            xb = sparse_batch(X, sel, device)
            with torch.no_grad():
                z = model(xs, xb, eff) if kind == "detail" else model(xs, xb)
            out[start:start + sel.size] = z.detach().cpu().numpy()
    return out


def _metrics(name: str, y, logit, weight=None) -> dict[str, float]:
    if name == "hiv":
        p = K.sigmoid(logit)
        out = K.auc_ap(y, p)
        out.update({"bce": K.bce(y, logit), "bce_balanced": K.bce(y, logit, weight),
                    "logit_mean": float(np.mean(logit)), "logit_std": float(np.std(logit)),
                    "pred_mean": float(np.mean(p))})
        return out
    return {"rmse": K.rmse(y, logit), "mae": K.mae(y, logit), "spearman": K.spearman(y, logit)}


def train_arm(b: D.Bundle, spec: dict[str, Any], out_dir=None, verbose: bool = True,
              hooks: dict | None = None) -> dict:
    """Train one arm.  ``spec`` fully determines the arm (see phaseA/phaseB callers)."""
    t0 = time.perf_counter()
    name = "hiv" if b.name.startswith("hiv") else "lipo"
    recipe = dict(K.RECIPE[name])
    epochs = int(spec.get("epochs", recipe["epochs"]))
    seed = int(spec.get("seed", K.SEED))
    kind = spec.get("kind", "flat")            # 'flat' | 'detail'
    arm = spec["arm"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- data -------------------------------------------------------------
    fit_rows = np.asarray(spec["fit_rows"], np.int64) if spec.get("fit_rows") is not None else b.fit
    check_rows, valid_rows = b.check, b.valid
    ref = fit_rows
    size = size_block(b, ref)
    if name == "hiv":
        yz, y_mu, y_sd = b.y, 0.0, 1.0
        pos = float(b.y[fit_rows].sum())
        neg = float(fit_rows.size - pos)
        w_full = np.where(b.y > 0, fit_rows.size / (2 * pos), fit_rows.size / (2 * neg))
        w_full = w_full / w_full[fit_rows].mean()
    else:
        y_mu, y_sd = float(b.y[ref].mean()), float(b.y[ref].std())
        y_sd = y_sd if y_sd > 0 else 1.0
        yz = (b.y - y_mu) / y_sd
        w_full = np.ones(b.y.size)
    use = spec.get("use", "all" if kind == "flat" else "full")
    X = {"core": b.core, "all": b.all, "full": b.xF}[use]
    n_cols = int(X.shape[1])

    # ---- model ------------------------------------------------------------
    if kind == "flat":
        model = build_flat(b, spec.get("use", "all"), seed=seed).to(device)
        raw_ref = None
    else:
        raw = DetailReader(b, seed=seed).to(device)
        if spec.get("parameterisation", "detail") == "raw":
            model, raw_ref = raw, None
        else:
            model = detail_from_raw(raw.cpu(), b).to(device)
            raw_ref = raw
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.get("lr", recipe.get("peak_lr")),
                            weight_decay=recipe["weight_decay"])
    sched = None
    if recipe["scheduler"] == "cosine":
        warm = int(recipe["warmup_epochs"])

        def lr_at(ep):
            if ep < warm:
                return recipe["peak_lr"] * (ep + 1) / warm
            t = (ep - warm) / max(1, epochs - warm)
            return recipe["min_lr"] + 0.5 * (recipe["peak_lr"] - recipe["min_lr"]) * (
                1 + math.cos(math.pi * t))
        sched = lr_at
    gen_perm = torch.Generator().manual_seed(seed + 101)
    gen_mask = torch.Generator().manual_seed(seed + 202)
    struct_dropout = float(spec.get("struct_dropout", 0.0))
    resolution = bool(spec.get("resolution", False))
    erase = bool(spec.get("erase", False))
    state_probs = K.STATE_PROBS_3 if b.midspec != "M=C" else K.STATE_PROBS_2
    batch = int(recipe["batch"])
    pair_cfg = spec.get("pair") or None
    if pair_cfg:
        pool_i = np.asarray(pair_cfg["i"], np.int64)
        pool_j = np.asarray(pair_cfg["j"], np.int64)
        pool_dy = np.asarray(pair_cfg.get("dy", np.ones(pool_i.size)), np.float64)
        gen_pair = torch.Generator().manual_seed(seed + 303)
        n_per_step = int(pair_cfg["n_per_step"])

    if spec.get("gate_no_dropout"):
        model.drop.p = 0.0
        if raw_ref is not None:
            raw_ref.drop.p = 0.0
    gp_cfg = spec.get("group_penalty")
    gp_fam = None
    if gp_cfg is not None:
        fam_arr = np.asarray(gp_cfg["fam"], np.int64)
        gp_fam = torch.as_tensor(fam_arr, dtype=torch.long, device=device)
        assert gp_fam.numel() == n_cols, (gp_fam.numel(), n_cols)
        # keep the summary compact: family ids live in the saved assignment npz
        spec["group_penalty"] = {k: v for k, v in gp_cfg.items() if k != "fam"}
        spec["group_penalty"]["fam_sha256"] = K.array_sha256(fam_arr)
        gp_cfg = spec["group_penalty"]

    hist: list[dict] = []
    best = {"epoch": 0, "score": -np.inf if name == "hiv" else np.inf}
    best_pred: dict[str, np.ndarray] = {}
    sel_state: dict | None = None  # parameters of the selected epoch, not the last one
    fixed = set(K.FIXED_EPOCHS[name]) | set(int(e) for e in spec.get("save_epochs", []))
    recorded: dict[str, dict[str, np.ndarray]] = {}
    mask_audit = {"retained_mass_frac": [], "fine_visible_mass_frac": []}
    pen_ratio: list[float] = []

    pred_kw = K.parameterisation_kwargs(spec)

    def eval_splits(extra: dict | None = None, closed: bool = False):
        out = {}
        for tag, rows in (("fit", fit_rows), ("check", check_rows), ("valid", valid_rows)):
            if rows.size == 0:
                continue
            kw = {**pred_kw, **(extra or {})}
            if closed:
                kw["closed"] = True
            p = predict(model, X, size, rows, device, kind=kind, **kw)
            out[tag] = p
        return out

    for ep in range(1, epochs + 1):
        if sched is not None:
            for gp in opt.param_groups:
                gp["lr"] = sched(ep - 1)
        model.train()
        ep_t0 = time.perf_counter()
        perm = torch.randperm(fit_rows.size, generator=gen_perm).numpy()
        tot_loss, tot_task, tot_pen, nb = 0.0, 0.0, 0.0, 0
        xsum = np.asarray(X[fit_rows].sum(axis=0)).ravel() if (resolution or erase) else None
        tot_mass = float(xsum.sum()) if xsum is not None else 1.0
        for start in range(0, fit_rows.size, batch):
            sel = fit_rows[perm[start:start + batch]]
            xs = torch.from_numpy(size[sel]).to(device)
            xb = sparse_batch(X, sel, device)
            if kind == "detail":
                kw = dict(pred_kw)
                if resolution or erase:
                    u = torch.rand(n_cols, generator=gen_mask)
                    st = torch.full((n_cols,), K.STATE_COARSE, dtype=torch.long)
                    st[u < state_probs[0]] = K.STATE_FULL
                    st[(u >= state_probs[0]) & (u < state_probs[0] + state_probs[1])] = K.STATE_MID
                    mask_audit["retained_mass_frac"].append(
                        float(xsum @ (st != K.STATE_COARSE).float().numpy() / tot_mass))
                    mask_audit["fine_visible_mass_frac"].append(
                        float(xsum @ (st == K.STATE_FULL).float().numpy() / tot_mass))
                    kw["state"] = st.to(device)
                if erase:
                    kw["erase"] = True
                eff_step = model.eff_weights(**kw)
                z = model(xs, xb, eff_step)
            else:
                eff_step = None
                if struct_dropout > 0:
                    m = (torch.rand(n_cols, generator=gen_mask) < (1 - struct_dropout)).float()
                    scale = (m / (1 - struct_dropout)).to(device)
                else:
                    scale = None
                z = model(xs, xb, scale)
            yy = torch.from_numpy(yz[sel].astype(np.float32)).to(device)
            if name == "hiv":
                ww = torch.from_numpy(w_full[sel].astype(np.float32)).to(device)
                task = torch.nn.functional.binary_cross_entropy_with_logits(z, yy, weight=ww)
            else:
                task = torch.nn.functional.mse_loss(z, yy)
            loss = task
            pen = torch.zeros((), device=device)
            if gp_fam is not None:
                pen = 0.0015 * group_omega(model.W, gp_fam, ratio=float(
                    spec["group_penalty"].get("ratio", 3.0)))
                loss = task + pen
            elif spec.get("l2_struct", 0.0) > 0:
                pen = 0.0015 * (model.W * model.W).sum()
                loss = task + pen
            if pair_cfg:
                pick = torch.randint(0, pool_i.size, (n_per_step,),
                                     generator=gen_pair).numpy()
                bi, bj = pool_i[pick], pool_j[pick]
                xsi = torch.from_numpy(size[bi]).to(device)
                xsj = torch.from_numpy(size[bj]).to(device)
                xbi = sparse_batch(X, bi, device)
                xbj = sparse_batch(X, bj, device)
                model.eval()
                if kind == "detail":
                    zi = model(xsi, xbi, eff_step)
                    zj = model(xsj, xbj, eff_step)
                else:
                    zi = model(xsi, xbi)
                    zj = model(xsj, xbj)
                model.train()
                if name == "hiv":
                    l_pair = torch.nn.functional.softplus(-(zi - zj)).mean()
                else:
                    dy = torch.from_numpy(pool_dy[pick].astype(np.float32)).to(device)
                    l_pair = 0.5 * (((zi - zj) - dy) ** 2).mean()
                loss = loss + 0.25 * l_pair
            if hooks and hooks.get("batch"):
                hooks["batch"]({"model": model, "xs": xs, "xb": xb, "z": z,
                                "task": task, "pen": pen, "loss": loss, "kind": kind,
                                "ep": ep, "start": start, "sel": sel})
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if hooks and hooks.get("grad"):
                hooks["grad"]({"model": model, "loss": loss, "ep": ep, "start": start,
                               "xs": xs, "xb": xb, "sel": sel})
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["grad_clip"])
            opt.step()
            if hooks and hooks.get("step"):
                hooks["step"]({"model": model, "xs": xs, "xb": xb, "kind": kind,
                               "ep": ep, "start": start})
            tot_loss += float(loss.detach())
            tot_task += float(task.detach())
            tot_pen += float(pen.detach())
            nb += 1
        preds = eval_splits()
        rec = {"epoch": ep, "arm": arm, "train_loss": tot_loss / nb,
               "task_loss": tot_task / nb, "penalty": tot_pen / nb,
               "seconds": time.perf_counter() - ep_t0}
        if kind == "detail" and spec.get("select") == "closed":
            for tag, p in eval_splits(closed=True).items():
                if tag == "fit":
                    continue
                preds[f"{tag}_closed"] = p
        if tot_task > 0:
            pen_ratio.append(float(tot_pen / max(tot_task, 1e-12)))
        split_rows = {"fit": fit_rows, "check": check_rows, "valid": valid_rows}
        for tag in list(split_rows) + [f"{t}_closed" for t in ("fit", "check", "valid")]:
            if tag not in preds:
                continue
            base_tag = tag[:-7] if tag.endswith("_closed") else tag
            rr = split_rows[base_tag]
            p_raw = preds[tag] if name == "hiv" else preds[tag] * y_sd + y_mu
            m = _metrics(name, b.y[rr], p_raw,
                         w_full[rr] if name == "hiv" else None)
            for k, v in m.items():
                rec[f"{tag}_{k}"] = v
        if gp_fam is not None:
            gs = group_stats(model.W.detach(), gp_fam,
                             ratio=float(gp_cfg.get("ratio", 3.0)))
            for k, v in gs.items():
                rec[f"group_{k}"] = v
            if ep in fixed or ep == epochs:
                pen_only = 0.0015 * group_omega(model.W, gp_fam,
                                               ratio=float(gp_cfg.get("ratio", 3.0)))
                gnorm = torch.autograd.grad(pen_only, model.W, retain_graph=False)[0]
                rec["group_penalty_grad_norm"] = float(gnorm.norm())
                rec["group_penalty_over_task"] = float(pen_only.detach() / max(task.detach(), 1e-12))
        hist.append(rec)
        key = ("check_closed_roc_auc" if name == "hiv" else "check_closed_rmse") \
            if spec.get("select") == "closed" else ("check_roc_auc" if name == "hiv" else "check_rmse")
        score = rec.get(key, float("nan"))
        improved = False
        if np.isfinite(score):
            improved = score > best["score"] if name == "hiv" else score < best["score"]
            if improved or best["epoch"] == 0:
                best = {"epoch": ep, "score": float(score)}
                best_pred = {tag: preds[tag].copy() for tag in preds}
                if not spec.get("frozen_epoch"):
                    # the frozen (refit) epoch owns the saved parameters
                    sel_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if spec.get("frozen_epoch") and int(spec["frozen_epoch"]) == ep:
            sel_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        # recording must not depend on a selection split: the full-Train refit has
        # an empty D_check, and its frozen epoch still has to be captured.
        if ep in fixed or best["epoch"] == ep:
            recorded[f"ep{ep}"] = {tag: preds[tag].copy() for tag in preds}
        if verbose and (ep % 10 == 0 or ep == epochs or ep <= 2):
            print(f"  [{arm}] ep{ep} " + " ".join(
                f"{k}={rec[k]:.4f}" for k in rec if k.startswith(("check_", "valid_"))
                and rec[k] is not None), flush=True)

    if spec.get("frozen_epoch"):
        ep = int(spec["frozen_epoch"])
        assert f"ep{ep}" in recorded, f"epoch {ep} was not recorded"
        best = {"epoch": ep, "score": float("nan")}
        best_pred = {tag: v.copy() for tag, v in recorded[f"ep{ep}"].items()}
    elapsed = time.perf_counter() - t0
    summary = {"arm": arm, "dataset": name, "seed": seed, "kind": kind,
               "spec": {k: v for k, v in spec.items()},
               "n_cols": n_cols, "n_params": int(sum(p.numel() for p in model.parameters())),
               "epochs": epochs, "best_epoch": int(best["epoch"]),
               "best_check_score": float(best["score"]),
               "final": hist[-1], "history": hist, "seconds": elapsed,
               "device": str(device),
               "mask_audit": {k: (float(np.mean(v)) if v else None) for k, v in mask_audit.items()},
               "penalty_over_task": (float(np.mean(pen_ratio))
                                     if spec.get("l2_struct", 0.0) > 0 else None),
               "y_mu": y_mu, "y_sd": y_sd, "recorded_epochs": sorted(recorded)}
    # chosen-checkpoint predictions, always in raw target space
    def to_raw(p):
        return p * y_sd + y_mu if name == "lipo" else p

    model.eval()
    paths = {}
    if out_dir is not None:
        import pathlib

        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # a full-Train refit has no D_check rows, so splits are saved when present
        np.savez_compressed(out_dir / "chosen_predictions.npz",
                            **{f"{tag}": to_raw(best_pred[tag]) for tag in best_pred},
                            **{f"{tag}_logit": best_pred[tag] for tag in best_pred})
        allrec = {}
        for ep, d in recorded.items():
            for tag, p in d.items():
                allrec[f"{ep}_{tag}"] = to_raw(p)
        np.savez_compressed(out_dir / "epoch_predictions.npz", **allrec)
        torch.save({"state_dict": sel_state if sel_state is not None else model.state_dict(),
                    "spec": spec, "dataset": name,
                    "best_epoch": int(best["epoch"]), "y_mu": y_mu, "y_sd": y_sd},
                   out_dir / "model.pt")
        K.write_json(out_dir / "summary.json", summary)
        K.write_csv(out_dir / "epochs.csv", hist)
        paths = {"dir": K.rel(out_dir)}
    summary["paths"] = paths
    return summary


# ---------------------------------------------------------------------------
# OPEN / CLOSED evaluation of a trained B model (protocol 8.6)
# ---------------------------------------------------------------------------
def open_closed(b: D.Bundle, ckpt_path, out_dir=None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DetailReader(b, seed=int(ck["spec"].get("seed", K.SEED)))
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    model.eval()
    spec = ck["spec"]
    raw = K.parameterisation_kwargs(spec)["raw"]
    size = size_block(b, b.fit)
    res = {}
    for tag, rows in (("fit", b.fit), ("check", b.check), ("valid", b.valid)):
        if rows.size == 0:
            continue
        for mode, kw in (("open", {}), ("closed", {"closed": True})):
            res[f"{tag}_{mode}"] = predict(model, b.xF, size, rows, device,
                                           kind="detail", raw=raw, **kw)
    out = {}
    for tag in ("check", "valid"):
        yy = b.y[{"check": b.check, "valid": b.valid}[tag]]
        for mode in ("open", "closed"):
            out[f"{tag}_{mode}"] = _metrics(b.name, yy, res[f"{tag}_{mode}"])
    # unweighted logits kept for the paired bootstrap
    if out_dir is not None:
        import pathlib

        pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pathlib.Path(out_dir) / "open_closed.npz",
                            **{k: np.asarray(v, np.float64) for k, v in res.items()})
    return out
