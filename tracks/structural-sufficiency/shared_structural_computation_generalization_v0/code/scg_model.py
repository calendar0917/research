"""Per-atom shared computation on the cached ``q = U D`` representation.

Two local-computation families share the same B (128 x 64) / C (64 x 4) shapes
and the same frozen 14-column SN-V reader:

* ``nl``  : ``z_v = SiLU(LN(q_v B + b)) C + c``   (LOCAL-S / Stage B母体)
* ``lin`` : ``z_v = (q_v B + b) C + c``           (Stage C linear arm)
* ``early``: aggregate the atom preactivation, then one LN+SiLU (EARLY-S)

Because ``q`` is a fixed linear function of the sparse role counts, training
directly on ``q`` is an exact reparameterisation of ``U D B``; the cached form
removes only the sparse matmul, never a degree of freedom.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import scg_common as C


def _compact_reader(seed: int) -> nn.Module:
    import srr_models as SM

    return SM.build_compact_predictor(int(seed))


class SharedQModel(nn.Module):
    def __init__(self, *, q_dim: int = C.Q_DIM, hidden: int = C.HIDDEN,
                 out: int = C.K_RESPONSE, local: str = "nl",
                 local_dropout: float = 0.0, seed: int = C.SEED,
                 ridge: float = 0.0, use_v: bool = True) -> None:
        super().__init__()
        if local not in ("nl", "lin", "early"):
            raise KeyError(local)
        self.q_dim = int(q_dim)
        self.hidden = int(hidden)
        self.out = int(out)
        self.local = local
        self.local_dropout = float(local_dropout)
        self.ridge = float(ridge)
        self.use_v = bool(use_v)
        torch.manual_seed(int(seed))
        self.B = nn.Parameter(torch.randn(self.q_dim, self.hidden) / np.sqrt(self.q_dim))
        self.b = nn.Parameter(torch.zeros(self.hidden))
        self.ln = nn.LayerNorm(self.hidden) if local in ("nl", "early") else None
        self.C = nn.Linear(self.hidden, self.out)
        self.local_drop = nn.Dropout(self.local_dropout)
        self.reader = _compact_reader(int(seed))
        self.calibration: dict[str, Any] = {}

    # -- local computation -------------------------------------------------
    def atom_pre(self, q: torch.Tensor) -> torch.Tensor:
        return q @ self.B + self.b

    def atom_z(self, q: torch.Tensor) -> torch.Tensor:
        pre = self.atom_pre(q)
        if self.local == "lin":
            return self.C(pre)
        h = F.silu(self.ln(pre))
        if self.local_dropout > 0:
            h = self.local_drop(h)
        return self.C(h)

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        q = batch["q"]
        n = batch["n"].float().reshape(-1)
        n_graphs = int(n.numel())
        if self.local == "early":
            pre = self.atom_pre(q)
            agg = torch.zeros((n_graphs, self.hidden), dtype=pre.dtype, device=pre.device)
            agg.index_add_(0, batch["atom_graph"], pre)
            z = self.C(F.silu(self.ln(agg / n.view(-1, 1))))
            s = n.view(-1, 1) * z
            m = z
            v = torch.zeros_like(z)
        else:
            z = self.atom_z(q)
            s = torch.zeros((n_graphs, self.out), dtype=z.dtype, device=z.device)
            vsum = torch.zeros_like(s)
            s.index_add_(0, batch["atom_graph"], z)
            vsum.index_add_(0, batch["atom_graph"], z * z)
            m = s / n.view(-1, 1)
            v = vsum / n.view(-1, 1) if self.use_v else torch.zeros_like(vsum)
        t = torch.stack([n, torch.log1p(n)], dim=1)
        return self.reader(torch.cat([s, m, v, t], dim=1)).view(-1)

    def penalty(self) -> torch.Tensor:
        if self.ridge <= 0:
            return torch.zeros((), device=self.B.device)
        return self.ridge * self.q_dim * torch.mean(self.B * self.B)

    # -- calibration -------------------------------------------------------
    @torch.no_grad()
    def calibrate(self, q_sample: np.ndarray, target_rms: float = 1.0) -> dict[str, Any]:
        """Scale B so the atom preactivation RMS equals ``target_rms``.

        One rule for every arm (the rule is defined on CORE-REAL and applied
        unchanged); the resulting factor per arm is reported, so the activation
        scale change caused by adding TAIL is visible instead of tuned away.
        """
        q = torch.as_tensor(np.asarray(q_sample, np.float32), dtype=torch.float32)
        pre = q @ self.B.detach() + self.b.detach()
        rms = float(pre.pow(2).mean().sqrt())
        factor = float(target_rms) / max(rms, 1e-12)
        self.B.data.mul_(factor)
        post = q @ self.B.detach() + self.b.detach()
        self.calibration = {"target_pre_rms": float(target_rms),
                            "pre_rms_before": rms,
                            "calibration_factor": factor,
                            "pre_rms_after": float(post.pow(2).mean().sqrt()),
                            "B_rms_after": float(self.B.detach().pow(2).mean().sqrt())}
        return dict(self.calibration)

    @torch.no_grad()
    def activation_norms(self, batch: Mapping[str, Any]) -> dict[str, float]:
        pre = self.atom_pre(batch["q"])
        z = self.atom_z(batch["q"])
        return {"pre_rms": float(pre.pow(2).mean().sqrt()),
                "z_rms": float(z.pow(2).mean().sqrt())}


def build(*, local: str = "nl", local_dropout: float = 0.0, seed: int = C.SEED,
          hidden: int = C.HIDDEN, out: int = C.K_RESPONSE,
          q_dim: int = C.Q_DIM, use_v: bool = True) -> SharedQModel:
    return SharedQModel(local=local, local_dropout=local_dropout, seed=seed,
                        hidden=hidden, out=out, q_dim=q_dim, use_v=use_v)


def parameter_report(model: nn.Module) -> dict[str, Any]:
    groups: dict[str, int] = {}
    total = 0
    for name, param in model.named_parameters():
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + int(param.numel())
        total += int(param.numel())
    out = {"n_parameters": int(total), "groups": groups,
           "n_parameter_tensors": sum(1 for _ in model.named_parameters())}
    if isinstance(model, SharedQModel):
        out.update({"hidden": model.hidden, "out_dim": model.out,
                    "local": model.local, "local_dropout": model.local_dropout,
                    "q_dim": model.q_dim, "use_v": model.use_v,
                    "B_shape": list(model.B.shape),
                    "C_shape": [model.C.out_features, model.C.in_features]})
    return out


def init_state_hash(model: nn.Module) -> str:
    payload = []
    for name, param in sorted(model.named_parameters()):
        payload.append(name)
        payload.append(C.sha256_array(param.detach().cpu().numpy()))
    return C.sha256_json(payload)
