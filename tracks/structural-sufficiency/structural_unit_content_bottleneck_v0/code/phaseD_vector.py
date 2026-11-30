"""Phase D.2 (conditional) — matched EARLY-VECTOR vs LOCAL-VECTOR pair (GPU).

Both arms share the LSCF ContentEncoder, the same real inventory, the same
graph-level normalisation (mean over atoms), the same F/rho modules and the same
parameter count / initialisation / recipe.

EARLY-VECTOR: p = rho(F(mean_v z_v))
LOCAL-VECTOR: p = rho(mean_v F(z_v))

F: Linear(132,64)-ReLU-Linear(64,32)   (no dropout inside F)
rho: Linear(32,64)-ReLU-Dropout(0.1)-Linear(64,1)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import sucb_common as U
import lscf_common as L
import lscf_model as M
import lscf_train as T


class VectorModel(nn.Module):
    def __init__(self, kind: str, orders=(1, 2, 3, 4),
                 desc_dim: int = L.DESC_DIM, z_dim: int = 132) -> None:
        super().__init__()
        assert kind in ("early", "local")
        self.kind = kind
        self.orders = tuple(orders)
        self.encoder = M.ContentEncoder(desc_dim, 64, 32)
        self.F = nn.Sequential(nn.Linear(int(z_dim), 64), nn.ReLU(),
                               nn.Linear(64, 32))
        self.rho = nn.Sequential(nn.Linear(32, 64), nn.ReLU(),
                                 nn.Dropout(0.1), nn.Linear(64, 1))
        self.bias = nn.Parameter(torch.zeros(1))

    def local_blocks(self, b, U_t):
        desc = b["ent_desc"]
        uniq, inv = torch.unique(desc, return_inverse=True)
        e = self.encoder(U_t[uniq])
        vals = e[inv] * b["ent_w"].unsqueeze(-1)
        n_atoms = int(b["n_atoms"])
        z = torch.zeros(n_atoms, 4 * 33, device=desc.device, dtype=e.dtype)
        seg = b["ent_seg"]
        for k in self.orders:
            m = b["ent_order"] == k
            if not bool(m.any()):
                continue
            a = torch.zeros(n_atoms, 32, device=desc.device, dtype=e.dtype)
            a.index_add_(0, seg[m], vals[m])
            cnt = torch.zeros(n_atoms, 1, device=desc.device, dtype=e.dtype)
            cnt.index_add_(0, seg[m], b["ent_w"][m].unsqueeze(-1))
            z[:, (k - 1) * 33:(k - 1) * 33 + 32] = a
            z[:, (k - 1) * 33 + 32:(k - 1) * 33 + 33] = cnt
        return z, b["atom_mol"]

    def forward(self, b, U_t):
        z, mol = self.local_blocks(b, U_t)
        n_mol = int(b["n_molecules"])
        if self.kind == "early":
            pooled = torch.zeros(n_mol, z.shape[1], device=z.device, dtype=z.dtype)
            pooled.index_add_(0, mol, z)
            cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
            out = self.rho(self.F(pooled / cnt.unsqueeze(-1))).view(-1)
        else:
            h = self.F(z)
            pooled = torch.zeros(n_mol, h.shape[1], device=z.device, dtype=z.dtype)
            pooled.index_add_(0, mol, h)
            cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
            cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
            out = self.rho(pooled / cnt.unsqueeze(-1)).view(-1)
        return out + self.bias

    def parameter_ledger(self) -> dict[str, int]:
        enc = int(sum(p.numel() for p in self.encoder.parameters()))
        f = int(sum(p.numel() for p in self.F.parameters()))
        rho = int(sum(p.numel() for p in self.rho.parameters()))
        return {"encoder": enc, "F": f, "rho": rho, "intercept": int(self.bias.numel()),
                "total": enc + f + rho + int(self.bias.numel())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["early", "local"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    tag = "EARLY-VECTOR" if args.kind == "early" else "LOCAL-VECTOR"
    t0 = time.perf_counter()
    inv = U.load_inventory()
    model = VectorModel(args.kind)
    init_hash = M.init_blocks(model)
    ledger = model.parameter_ledger()
    arm = T.CompositionArm(model, inv, args.device, tag)
    info = {"description": ("rho(F(mean_v z_v))" if args.kind == "early"
                            else "rho(mean_v F(z_v))"),
            "inventory": "real primitives + frozen FULL size-3/4 occurrences",
            "normalisation": "graph mean over atoms of the 132-d local vector",
            "content_encoder": "LSCF shared ContentEncoder (784->64->32)",
            "F": "Linear(132,64)-ReLU-Linear(64,32), no dropout inside F",
            "rho": "Linear(32,64)-ReLU-Dropout(0.1)-Linear(64,1)",
            "parameter_ledger": ledger,
            "init_hash": init_hash,
            "no_graph_bypass": True,
            "matched_pair": "identical modules/initialisation/parameter count/recipe"}
    L.RUNS = U.RUNS
    rep = T.train(arm, tag, U.allowed_rows(), dict(L.RECIPE), info=info)
    print(f"[{tag}] fit={rep['metrics_best']['fit']['rmse']:.4f} "
          f"check={rep['metrics_best']['check']['rmse']:.4f} "
          f"valid={rep['metrics_best']['valid']['rmse']:.4f} "
          f"gpu_h={rep['gpu_hours']:.4f} total={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
