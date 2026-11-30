"""Phase C (conditional) — free per-type 32-d content table vs shared encoder.

C-FREE-TABLE keeps MOTIF-EARLY's inventory, n/N, 132-dim per-atom vector (32 dims
+ mass per order), ScalarResponse head and recipe.  The only change: the shared
ContentEncoder e_s is replaced by an independently learnable 32-dim vector per
unrooted type.  Initialised from the original C2 initialisation; unsupported
primitive types stay all-zero.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

import sucb_common as U
import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T
import spba_common as C


class TypeBatcher:
    def __init__(self, inv: dict, device: str) -> None:
        self.inv = inv
        self.device = device
        self.ptr = np.asarray(inv["root_ptr"], np.int64)
        self.mol_atom_ptr = np.asarray(inv["mol_atom_ptr"], np.int64)
        self.type_to_pos = {int(t): i for i, t in enumerate(inv["type_id"].tolist())}

    def batch(self, mol_local: np.ndarray) -> dict[str, torch.Tensor]:
        mol_local = np.asarray(mol_local, np.int64)
        atom_parts, ent_parts, mol_parts = [], [], []
        for i, m in enumerate(mol_local.tolist()):
            a0, a1 = int(self.mol_atom_ptr[m]), int(self.mol_atom_ptr[m + 1])
            atom_parts.append(np.arange(a0, a1, dtype=np.int64))
            ent_parts.append(np.arange(int(self.ptr[a0]), int(self.ptr[a1]), dtype=np.int64))
            mol_parts.append(np.full(a1 - a0, i, dtype=np.int64))

        def cat(parts):
            return np.concatenate(parts) if parts else np.zeros(0, np.int64)

        ent_idx = cat(ent_parts)
        atom_idx = cat(atom_parts)
        mol = cat(mol_parts)
        counts = np.diff(self.ptr)[atom_idx]
        seg = np.repeat(np.arange(atom_idx.size, dtype=np.int64), counts)
        tpos = np.asarray([self.type_to_pos[int(t)]
                           for t in self.inv["ent_type"][ent_idx].tolist()], np.int64)
        return {
            "ent_type": torch.from_numpy(tpos).to(self.device),
            "ent_order": torch.from_numpy(self.inv["ent_order"][ent_idx].astype(np.int64)).to(self.device),
            "ent_w": torch.from_numpy(np.asarray(self.inv["ent_w"][ent_idx], np.float32)).to(self.device),
            "ent_seg": torch.from_numpy(seg).to(self.device),
            "atom_mol": torch.from_numpy(mol).to(self.device),
            "n_atoms": int(atom_idx.size),
            "n_molecules": int(mol_local.size),
            "mol_local": mol_local,
        }


class FreeTableModel(nn.Module):
    def __init__(self, n_types: int, z_dim: int = 132) -> None:
        super().__init__()
        self.table = nn.Embedding(int(n_types), 32)
        self.f = M.ScalarResponse(int(z_dim), 64, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        self.orders = (1, 2, 3, 4)

    def local_blocks(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.table(b["ent_type"])
        vals = e * b["ent_w"].unsqueeze(-1)
        n_atoms = int(b["n_atoms"])
        z = torch.zeros(n_atoms, 4 * 33, device=e.device, dtype=e.dtype)
        seg = b["ent_seg"]
        for k in self.orders:
            m = b["ent_order"] == k
            if not bool(m.any()):
                continue
            a = torch.zeros(n_atoms, 32, device=e.device, dtype=e.dtype)
            a.index_add_(0, seg[m], vals[m])
            cnt = torch.zeros(n_atoms, 1, device=e.device, dtype=e.dtype)
            cnt.index_add_(0, seg[m], b["ent_w"][m].unsqueeze(-1))
            z[:, (k - 1) * 33:(k - 1) * 33 + 32] = a
            z[:, (k - 1) * 33 + 32:(k - 1) * 33 + 33] = cnt
        return z, b["atom_mol"]

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        z, mol = self.local_blocks(b)
        n_mol = int(b["n_molecules"])
        pooled = torch.zeros(n_mol, z.shape[1], device=z.device, dtype=z.dtype)
        pooled.index_add_(0, mol, z)
        cnt = torch.zeros(n_mol, device=z.device, dtype=z.dtype)
        cnt.index_add_(0, mol, torch.ones_like(mol, dtype=z.dtype))
        pooled = pooled / cnt.unsqueeze(-1)
        return self.f(pooled).view(-1) + self.bias


class FreeTableArm:
    kind = "free_table"

    def __init__(self, model: FreeTableModel, batcher: TypeBatcher, device: str,
                 ledger: dict) -> None:
        self.model = model.to(device)
        self.batcher = batcher
        self.device = device
        self.clip = float(L.RECIPE["gradient_clip"])
        self.opt = torch.optim.AdamW(self.model.parameters(),
                                     lr=float(L.RECIPE["peak_lr"]),
                                     weight_decay=float(L.RECIPE["weight_decay"]))
        self.ledger = ledger
        self.n_total = int(sum(p.numel() for p in self.model.parameters()))

    def step(self, rows_local, yz, lr):
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = self.batcher.batch(rows_local)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.model(b)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        return float(loss.detach()), float(gn)

    @torch.no_grad()
    def predict(self, rows_local, batch: int = 256):
        self.model.eval()
        rows_local = np.asarray(rows_local, np.int64)
        out = np.empty(rows_local.size, np.float64)
        for s in range(0, rows_local.size, batch):
            part = rows_local[s:s + batch]
            out[s:s + part.size] = self.model(self.batcher.batch(part)).cpu().numpy()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd):
        self.model.load_state_dict({k: v for k, v in sd.items()})


def main() -> None:
    t0 = time.perf_counter()
    inv = U.load_inventory()
    n_types = int(inv["type_id"].size)
    # original C2 initialisation (same init_blocks path and hash)
    base = M.build_composition_model("post", (1, 2, 3, 4))
    init_hash = M.state_hash(base)
    U_t = torch.from_numpy(np.ascontiguousarray(inv["desc"]))
    with torch.no_grad():
        E = base.encoder(U_t).cpu().numpy()          # (n_desc, 32)
    R = S.rooted_expansion_matrix(inv)
    table = np.asarray(R @ E, np.float64)            # (n_types, 32)
    fit = U.split_index()["fit"]
    frozen = U.frozen_counts()
    unsupported = frozen["eval_only"]                # eval-only primitive columns
    table[unsupported] = 0.0
    model = FreeTableModel(n_types)
    with torch.no_grad():
        model.table.weight.copy_(torch.from_numpy(table.astype(np.float32)))
        model.f.load_state_dict(base.f.state_dict())
        model.bias.copy_(base.bias.data)
    ledger = {"type_table": int(model.table.weight.numel()),
              "local_function": int(sum(p.numel() for p in model.f.parameters())),
              "intercept": int(model.bias.numel()),
              "shared_encoder_removed": int(sum(p.numel() for p in base.encoder.parameters())),
              "total": int(sum(p.numel() for p in model.parameters()))}

    # initialisation replay against C2 initial predictions (on the target device)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batcher = TypeBatcher(inv, device)
    base_batcher = T.CompositionBatcher(inv, device)
    base = base.to(device).eval()
    model = model.to(device)
    U_dev = U_t.to(device)
    with torch.no_grad():
        pred_base = np.zeros(U.allowed_rows().size)
        pred_free = np.zeros_like(pred_base)
        model.eval()
        for s in range(0, U.allowed_rows().size, 128):
            part = np.arange(s, min(s + 128, U.allowed_rows().size), dtype=np.int64)
            b = batcher.batch(part)
            pred_base[part] = base(base_batcher.batch(part), U_dev).cpu().numpy()
            pred_free[part] = model(b).cpu().numpy()
    diff = np.abs(pred_base - pred_free)
    replay = {"init_hash": init_hash,
              "init_hash_matches_c2": bool(init_hash == "03e7664cd2182ae049f7717dcdfd2cac74b4a38accf985c4c799e062bf3f57cb"),
              "expected_c2_init_hash": "03e7664cd2182ae049f7717dcdfd2cac74b4a38accf985c4c799e062bf3f57cb",
              "max_abs_diff_all_rows": float(diff.max()),
              "mean_abs_diff_all_rows": float(diff.mean()),
              "n_unsupported_type_columns_zeroed": int(unsupported.sum()),
              "unsupported_occurrence_mass": float(frozen["X"][:, unsupported].sum()),
              "note": "free table = initial encoder e_s for every supported type; only "
                      "rows containing an eval-only primitive type can differ (those types "
                      "are fixed to zero, C2 encodes them with the shared encoder)"}
    print(f"[C-FREE] replay max={replay['max_abs_diff_all_rows']:.3e} "
          f"params={ledger['total']}", flush=True)

    info = {"description": "free per-type 32-dim table initialised from the shared C2 encoder",
            "inventory": "real primitives + frozen FULL size-3/4 occurrences",
            "normalisation": "n/N",
            "initialisation_replay": replay,
            "parameter_ledger": ledger,
            "weight_decay_applies_to": "type table and head (same wd 1e-4)",
            "no_shared_content_encoder_at_train_time": True}
    arm = FreeTableArm(model, batcher, device, ledger)
    L.RUNS = U.RUNS
    rep = T.train(arm, "C-FREE-TABLE", U.allowed_rows(), dict(L.RECIPE), info=info)
    U.write_json(U.RUNS / "C-FREE-TABLE" / "initialisation_replay.json", replay)
    print(f"[C-FREE] fit={rep['metrics_best']['fit']['rmse']:.4f} "
          f"check={rep['metrics_best']['check']['rmse']:.4f} "
          f"valid={rep['metrics_best']['valid']['rmse']:.4f} "
          f"gpu_h={rep['gpu_hours']:.4f} total={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
