"""Arms: free / regularised / shared / coverage / composition role maps.

Everything shares one compact SN-V reader (14 or 3K+2 columns, 192 hidden,
dropout 0.1).  Shared generators change only how the first-layer role weight
rows are produced; the role instance input, per-atom nonlinearity, pooling and
reader are identical across arms.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import rs_common as C


ARM_SPECS: dict[str, dict[str, Any]] = {
    # --- stage A ---
    "LINEAR": dict(kind="role", gen="free", out=4, hidden=None, ln=False,
                   dropout=0.0, transform="raw"),
    "COUNT": dict(kind="count"),
    "FREE-LOG": dict(kind="role", gen="free", out=4, hidden=64, ln=True,
                     dropout=0.2, transform="log1p"),
    "FREE-RMS128": dict(kind="role", gen="free", out=4, hidden=128, ln=False,
                        dropout=0.0, transform="rms"),
    "FREE-LOG-RIDGE0.01": dict(kind="role", gen="free", out=4, hidden=64, ln=True,
                               dropout=0.2, transform="log1p", ridge=0.01),
    "FREE-LOG-RIDGE0.1": dict(kind="role", gen="free", out=4, hidden=64, ln=True,
                              dropout=0.2, transform="log1p", ridge=0.1),
    # --- stage B: linear structural generator ---
    "SHARE-LIN-REAL": dict(kind="role", gen="lin", basis="real", out=4, hidden=64,
                           ln=True, dropout=0.2, transform="log1p"),
    "SHARE-LIN-NULL": dict(kind="role", gen="lin", basis="null", out=4, hidden=64,
                           ln=True, dropout=0.2, transform="log1p"),
    "SHARE-LIN-XPCA": dict(kind="role", gen="lin", basis="xpca", out=4, hidden=64,
                           ln=True, dropout=0.2, transform="log1p"),
    # --- stage B: slot generator ---
    "SLOT-REAL": dict(kind="role", gen="slot", basis="real", out=4, hidden=64,
                      ln=True, dropout=0.2, transform="log1p"),
    "SLOT-NULL": dict(kind="role", gen="slot", basis="null", out=4, hidden=64,
                      ln=True, dropout=0.2, transform="log1p"),
    # --- stage B4: shared + role-specific residual ---
    "HYBRID-REAL": dict(kind="role", gen="lin", basis="real", residual=True, out=4,
                        hidden=64, ln=True, dropout=0.2, transform="log1p"),
    "HYBRID-NULL": dict(kind="role", gen="lin", basis="null", residual=True, out=4,
                        hidden=64, ln=True, dropout=0.2, transform="log1p"),
    "HYBRID-SLOT-REAL": dict(kind="role", gen="slot", basis="real", residual=True,
                             out=4, hidden=64, ln=True, dropout=0.2, transform="log1p"),
    "HYBRID-SLOT-NULL": dict(kind="role", gen="slot", basis="null", residual=True,
                             out=4, hidden=64, ln=True, dropout=0.2, transform="log1p"),
    # --- stage C2: local composition / readout ---
    "LOCAL-S": dict(kind="role", gen="free", out=4, hidden=64, ln=True, dropout=0.2,
                    transform="log1p", reader="s"),
    "EARLY-S": dict(kind="role", gen="free", out=4, hidden=64, ln=True, dropout=0.2,
                    transform="log1p", reader="early"),
    "LOCAL-V": dict(kind="role", gen="free", out=4, hidden=64, ln=True, dropout=0.2,
                    transform="log1p", reader="snv"),
    "SHARE-LIN-REAL-LOCAL-S": dict(kind="role", gen="lin", basis="real", out=4,
                                   hidden=64, ln=True, dropout=0.2,
                                   transform="log1p", reader="s"),
    "SHARE-LIN-REAL-EARLY-S": dict(kind="role", gen="lin", basis="real", out=4,
                                   hidden=64, ln=True, dropout=0.2,
                                   transform="log1p", reader="early"),
    "PERM-V": dict(kind="role", gen="free", out=4, hidden=64, ln=True, dropout=0.2,
                   transform="log1p", reader="snv", variant="perm"),
    # --- stage C3: response bottleneck ---
    "FREE-LOG-K32": dict(kind="role", gen="free", out=32, hidden=64, ln=True,
                         dropout=0.2, transform="log1p"),
    "SHARE-LIN-REAL-K32": dict(kind="role", gen="lin", basis="real", out=32,
                               hidden=64, ln=True, dropout=0.2, transform="log1p"),
}


def spec_for(arm: str) -> dict[str, Any]:
    if arm not in ARM_SPECS:
        raise KeyError(f"unknown arm {arm!r}")
    return dict(ARM_SPECS[arm])


def _compact_predictor(seed: int) -> nn.Module:
    """Frozen compact SN-V predictor, inherited from SRR/NLRE."""
    import srr_models as SM

    return SM.build_compact_predictor(int(seed))


class RoleMap(nn.Module):
    def __init__(self, arm: str, p: int, basis: np.ndarray | None,
                 perm: np.ndarray | None, slot: Mapping[str, np.ndarray] | None,
                 df: np.ndarray | None, seed: int = C.SEED,
                 reader_in: int | None = None) -> None:
        super().__init__()
        spec = spec_for(arm)
        self.arm = arm
        self.spec = spec
        self.p = int(p)
        self.hidden = int(spec.get("hidden") or 0)
        self.out = int(spec.get("out", C.K_RESPONSE))
        self.transform = str(spec.get("transform", "raw"))
        self.reader = str(spec.get("reader", "snv"))
        self.dropout_p = float(spec.get("dropout", 0.0))
        self.gen = str(spec.get("gen", "free"))
        self.ridge = float(spec.get("ridge", 0.0) or 0.0)
        self.residual = bool(spec.get("residual", False))
        self.variant = str(spec.get("variant", "real"))
        self.use_ln = bool(spec.get("ln", False))
        self.seed = int(seed)

        torch.manual_seed(int(seed))
        h = int(self.hidden if self.hidden else self.out)
        self.identity_proj = bool(self.gen == "free" and not self.spec.get("hidden"))
        if self.gen == "free":
            self.w1 = nn.Linear(self.p, h, bias=True)
        else:
            self.w1 = None
            if self.gen == "lin":
                if basis is None:
                    raise RuntimeError("linear generator needs a basis")
                mat = np.asarray(basis, np.float64)
                if self.spec.get("basis") == "null":
                    if perm is None:
                        raise RuntimeError("NULL basis needs the permutation")
                    mat = mat[perm]
                self.register_buffer("basis", torch.as_tensor(mat, dtype=torch.float32))
                self.q = int(mat.shape[1])
                self.b_gen = nn.Parameter(torch.randn(self.q, h) / np.sqrt(max(1, self.q)))
            elif self.gen == "slot":
                if slot is None:
                    raise RuntimeError("slot generator needs slot tensors")
                feats = np.asarray(slot["features"], np.float64)
                owner = np.asarray(slot["owner"], np.int64)
                if self.spec.get("basis") == "null":
                    if perm is None:
                        raise RuntimeError("NULL slot generator needs the permutation")
                    owner = np.asarray(perm, np.int64)[owner]
                self.register_buffer("slot_features",
                                     torch.as_tensor(feats, dtype=torch.float32))
                self.register_buffer("slot_owner", torch.as_tensor(owner, dtype=torch.long))
                self.register_buffer("slot_counts", torch.as_tensor(
                    np.maximum(np.asarray(slot["counts"], np.int64), 1), dtype=torch.float32))
                self.slot_dim = int(feats.shape[1])
                self.slot_net = nn.Sequential(
                    nn.Linear(self.slot_dim, h), nn.SiLU(), nn.Linear(h, h))
                self.out_scale = nn.Parameter(torch.ones(1))
            else:
                raise KeyError(self.gen)
            if self.residual:
                self.delta = nn.Parameter(torch.zeros(self.p, h))
                if df is None:
                    raise RuntimeError("residual arms need Fit DF weights")
                a = np.clip(np.sqrt((np.median(df) + 1.0) / (df + 1.0)), 0.25, 4.0)
                self.register_buffer("df_weight", torch.as_tensor(a, dtype=torch.float32))
        if self.use_ln:
            self.ln = nn.LayerNorm(h)
        else:
            self.ln = None
        self.b1 = nn.Parameter(torch.zeros(h)) if self.gen != "free" else None
        self.w2 = nn.Identity() if self.identity_proj else nn.Linear(h, self.out)
        self.drop = nn.Dropout(self.dropout_p)
        expected = 3 * self.out + 2
        if expected == 14:
            self.predictor = _compact_predictor(int(seed))
        else:
            torch.manual_seed(int(seed) + 7919)
            self.predictor = nn.Sequential(
                nn.Linear(expected, C.PRED_HIDDEN), nn.SiLU(),
                nn.Dropout(C.PRED_DROPOUT), nn.Linear(C.PRED_HIDDEN, 1))
        if reader_in is not None and int(reader_in) != expected:
            raise RuntimeError(f"reader width {expected} != {reader_in}")

    # -- weight generation -------------------------------------------------
    def generated(self) -> torch.Tensor:
        if self.gen == "free":
            return self.w1.weight.t()
        if self.gen == "lin":
            return self.basis @ self.b_gen
        out = self.slot_net(self.slot_features)
        agg = torch.zeros((self.p, out.shape[1]), dtype=out.dtype, device=out.device)
        agg.index_add_(0, self.slot_owner, out)
        w = (agg / self.slot_counts.view(-1, 1)) * self.out_scale
        return w

    def effective_w(self) -> torch.Tensor:
        w = self.generated()
        if self.residual:
            w = w + self.delta
        return w

    # -- per-atom latent -----------------------------------------------
    def atom_pre(self, batch: Mapping[str, Any]) -> torch.Tensor:
        w = self.effective_w()
        pre = torch.sparse.mm(batch["x"], w)
        if self.gen == "free":
            pre = pre + self.w1.bias
        else:
            pre = pre + self.b1
        return pre

    def atom_z(self, batch: Mapping[str, Any]) -> torch.Tensor:
        pre = self.atom_pre(batch)
        if self.use_ln:
            pre = self.ln(pre)
        if self.identity_proj:
            return pre
        h = self.drop(F.silu(pre))
        return self.w2(h)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        n = batch["n"].float().reshape(-1)
        n_graphs = int(n.numel())
        kk = self.out
        if self.reader == "early":
            pre = self.atom_pre(batch)
            a = torch.zeros((n_graphs, self.hidden), dtype=pre.dtype, device=pre.device)
            a.index_add_(0, batch["atom_graph"], pre)
            a = a / n.view(-1, 1)
            hvec = a
            if self.use_ln:
                hvec = self.ln(hvec)
            if not self.identity_proj:
                hvec = F.silu(hvec)
                z = self.w2(hvec)
            else:
                z = hvec
            s = n.view(-1, 1) * z
            m = z
            v = torch.zeros_like(z)
        else:
            z = self.atom_z(batch)
            s = torch.zeros((n_graphs, kk), dtype=z.dtype, device=z.device)
            vsum = torch.zeros_like(s)
            s.index_add_(0, batch["atom_graph"], z)
            vsum.index_add_(0, batch["atom_graph"], z * z)
            m = s / n.view(-1, 1)
            v = vsum / n.view(-1, 1)
            if self.reader == "s":
                v = torch.zeros_like(v)
        t = torch.stack([n, torch.log1p(n)], dim=1)
        inp = torch.cat([s, m, v, t], dim=1)
        return self.predictor(inp).view(-1)

    def penalty(self) -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float32,
                            device=next(self.parameters()).device)
        if self.ridge > 0:
            if self.gen == "free":
                w = self.w1.weight
            else:
                w = self.effective_w().t()
            total = total + self.ridge * self.p * torch.mean(w * w)
        if self.residual:
            d2 = (self.delta * self.delta).mean(dim=1)
            total = total + C.RESIDUAL_LAMBDA * self.p * torch.mean(
                self.df_weight * d2)
        return total

    # -- calibration -------------------------------------------------------
    @torch.no_grad()
    def calibrate(self) -> dict[str, Any]:
        """Scale generated W to the independent FREE init RMS."""
        target = 1.0 / np.sqrt(3.0 * self.p)
        info: dict[str, Any] = {"target_rms": float(target)}
        if self.gen == "free":
            info["w_rms"] = float(self.w1.weight.detach().pow(2).mean().sqrt())
            return info
        w = self.generated()
        rms = float(w.detach().pow(2).mean().sqrt())
        if rms <= 0:
            raise RuntimeError("degenerate generated weights")
        factor = target / rms
        if self.gen == "lin":
            self.b_gen.data.mul_(factor)
        else:
            self.out_scale.data.mul_(factor)
        w2 = self.generated()
        info["pre_calibration_rms"] = rms
        info["calibration_factor"] = float(factor)
        info["w_rms"] = float(w2.detach().pow(2).mean().sqrt())
        if self.residual:
            info["delta_rms"] = float(self.delta.detach().pow(2).mean().sqrt())
        return info

    @torch.no_grad()
    def activation_norms(self, batch: Mapping[str, Any]) -> dict[str, float]:
        pre = self.atom_pre(batch)
        z = self.atom_z(batch)
        return {"pre_rms": float(pre.pow(2).mean().sqrt()),
                "z_rms": float(z.pow(2).mean().sqrt())}


class CountModel(nn.Module):
    """SRR DICT-COUNT: full standardised graph-level role bag + SN-V scalar."""

    def __init__(self, p: int, seed: int = C.SEED, hidden: int = C.PRED_HIDDEN,
                 dropout: float = C.PRED_DROPOUT) -> None:
        super().__init__()
        torch.manual_seed(int(seed))
        self.net = nn.Sequential(
            nn.Linear(int(p) + 2, int(hidden)), nn.SiLU(),
            nn.Dropout(float(dropout)), nn.Linear(int(hidden), 1))
        self.arm = "COUNT"
        self.out = C.K_RESPONSE
        self.gen = "count"
        self.p = int(p)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        inp = torch.cat([batch["b"], batch["n"].view(-1, 1),
                         batch["logn"].view(-1, 1)], dim=1)
        return self.net(inp).view(-1)

    def penalty(self):
        return torch.zeros((), device=self.net[0].weight.device)

    def effective_w(self):
        return None


def build(arm: str, p: int, seed: int = C.SEED, *, basis: np.ndarray | None = None,
          perm: np.ndarray | None = None, slot: Mapping[str, np.ndarray] | None = None,
          df: np.ndarray | None = None) -> nn.Module:
    spec = spec_for(arm)
    if spec["kind"] == "count":
        return CountModel(p, seed=seed)
    return RoleMap(arm, p, basis, perm, slot, df, seed=seed)


def parameter_report(model: nn.Module) -> dict[str, Any]:
    groups: dict[str, int] = {}
    total = 0
    for name, param in model.named_parameters():
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + int(param.numel())
        total += int(param.numel())
    buffers = {name: int(arr.numel()) for name, arr in model.named_buffers()}
    out = {"n_parameters": int(total), "groups": groups,
           "n_parameter_tensors": sum(1 for _ in model.named_parameters()),
           "buffers": buffers}
    if isinstance(model, RoleMap):
        out.update({"hidden": int(model.hidden), "out_dim": int(model.out),
                    "generator": model.gen, "transform": model.transform,
                    "reader": model.reader, "ln": bool(model.use_ln),
                    "dropout": float(model.dropout_p), "ridge": float(model.ridge),
                    "residual": bool(model.residual),
                    "effective_w_shape": list(model.effective_w().shape)})
        if model.gen == "lin":
            out["basis_q"] = int(model.q)
    return out


def init_state_hash(model: nn.Module) -> str:
    payload = []
    for name, param in sorted(model.named_parameters()):
        payload.append(name)
        payload.append(C.sha256_array(param.detach().cpu().numpy()))
    return C.sha256_json(payload)
