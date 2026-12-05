"""The two formal readouts on the frozen 440-dim moment state.

Both arms share one ``GwicModel`` encoder instance path (``use_words=False``),
the same initial parameters, the same data and the same batch order.  The only
difference is the readout head:

``MLP``   440 -> 192 -> 96 -> 1 with SiLU, last layer exactly zero-initialised.
``QUAD``  y = beta + w_raw.U/sqrt(d) + U^T B_sym U / d, all parameters zero.

``readout_state`` implements the 440-dim state and the exact per-record
decomposition; ``records_for_molecule`` returns the float64 records used by the
accounting code.  No local propagation, relation encoder or attention module is
added anywhere.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

import qsr_common as C
import gwic_model as GM


def _seg_sum(values: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    out = values.new_zeros((int(n), int(values.shape[1])))
    if values.numel():
        out.index_add_(0, seg, values)
    return out


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------


def readout_state(batch: Mapping[str, torch.Tensor], aux: Mapping[str, torch.Tensor],
                  mean_fit_atom_count: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The frozen 440-dim state ``U`` and its 8 named blocks."""
    h, a, b, g = aux["h"], aux["a"], aux["b"], aux["g"]
    n_mol = int(batch["n_molecules"])
    atom_mol = batch["atom_mol"]
    bond_mol = batch["bond_mol"]
    n_atoms = torch.bincount(atom_mol, minlength=n_mol).to(h.dtype)
    n_bonds = torch.bincount(bond_mol, minlength=n_mol).to(h.dtype)
    atom_denom = n_atoms.clamp(min=1.0)[:, None]
    bond_denom = n_bonds.clamp(min=1.0)[:, None]

    h_sum = _seg_sum(h, atom_mol, n_mol)
    blocks = {
        "h_sum_scaled": h_sum / float(mean_fit_atom_count),
        "h_mean": h_sum / atom_denom,
        "h_moment2": _seg_sum(h * h, atom_mol, n_mol) / atom_denom,
        "a_mean": _seg_sum(a, atom_mol, n_mol) / atom_denom,
        "a_moment2": _seg_sum(a * a, atom_mol, n_mol) / atom_denom,
        "b_mean": _seg_sum(b, bond_mol, n_mol) / bond_denom,
        "b_moment2": _seg_sum(b * b, bond_mol, n_mol) / bond_denom,
        "graph_scalars": g,
    }
    return torch.cat([blocks[name] for name in C.BLOCK_NAMES], dim=1), blocks


def record_tensors(h: torch.Tensor, a: torch.Tensor, b: torch.Tensor, g: torch.Tensor,
                   atom_mol: torch.Tensor, bond_mol: torch.Tensor, n_mol: int,
                   mean_fit_atom_count: float
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-record contributions ``(root records, bond records, global record)``."""
    n_atoms = torch.bincount(atom_mol, minlength=n_mol).to(h.dtype)
    n_bonds = torch.bincount(bond_mol, minlength=n_mol).to(h.dtype)
    atom_denom = n_atoms.clamp(min=1.0)[:, None]
    bond_denom = n_bonds.clamp(min=1.0)[:, None]
    nat = atom_denom[atom_mol]
    nbo = bond_denom[bond_mol]

    root = torch.cat([
        h / float(mean_fit_atom_count),
        h / nat,
        h * h / nat,
        a / nat,
        a * a / nat,
        a.new_zeros((a.shape[0], C.BOND_DIM)),
        a.new_zeros((a.shape[0], C.BOND_DIM)),
        a.new_zeros((a.shape[0], C.GRAPH_DIM)),
    ], dim=1)
    bond = torch.cat([
        b.new_zeros((b.shape[0], C.H_DIM * 3 + C.ATOM_DIM * 2)),
        b / nbo,
        b * b / nbo,
        b.new_zeros((b.shape[0], C.GRAPH_DIM)),
    ], dim=1)
    glob = torch.cat([
        g.new_zeros((n_mol, C.STATE_DIM - C.GRAPH_DIM)),
        g,
    ], dim=1)
    return root, bond, glob


# ---------------------------------------------------------------------------
# heads
# ---------------------------------------------------------------------------


class MLPHead(nn.Module):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.lin1 = nn.Linear(C.STATE_DIM, 192)
        self.lin2 = nn.Linear(192, 96)
        self.lin3 = nn.Linear(96, 1)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1000003 + 97)
        with torch.no_grad():
            for layer in (self.lin1, self.lin2):
                bound = 1.0 / math.sqrt(layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=gen)
                layer.bias.uniform_(-bound, bound, generator=gen)
            self.lin3.weight.zero_()
            self.lin3.bias.zero_()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.silu(self.lin1(u))
        x = torch.nn.functional.silu(self.lin2(x))
        return self.lin3(x).view(-1)

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


class QuadHead(nn.Module):
    """``y = beta + w_raw.U/sqrt(d) + U^T B_sym U / d`` with symmetric B."""

    def __init__(self, dim: int = C.STATE_DIM) -> None:
        super().__init__()
        self.dim = int(dim)
        self.beta = nn.Parameter(torch.zeros(()))
        self.w_raw = nn.Parameter(torch.zeros(self.dim))
        self.tri = nn.Parameter(torch.zeros(self.dim * (self.dim + 1) // 2))
        iu, ju = np.triu_indices(self.dim)
        self.register_buffer("iu", torch.as_tensor(iu, dtype=torch.long), persistent=False)
        self.register_buffer("ju", torch.as_tensor(ju, dtype=torch.long), persistent=False)

    def sym_matrix(self) -> torch.Tensor:
        matrix = self.tri.new_zeros((self.dim, self.dim))
        matrix[self.iu, self.ju] = self.tri
        matrix[self.ju, self.iu] = self.tri
        return matrix

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b = self.sym_matrix()
        quad = (u @ b * u).sum(dim=1) / float(self.dim)
        lin = (u @ self.w_raw) / math.sqrt(float(self.dim))
        return self.beta + lin + quad

    def effective(self) -> tuple[float, np.ndarray, np.ndarray]:
        """``(beta, w, Q)`` in float64, matching the documented effective form."""
        beta = float(self.beta.detach().double().cpu())
        w = (self.w_raw.detach().double().cpu().numpy()
             / math.sqrt(float(self.dim)))
        q = (self.sym_matrix().detach().double().cpu().numpy() / float(self.dim))
        return beta, w, q

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


# ---------------------------------------------------------------------------
# the arm wrapper
# ---------------------------------------------------------------------------


class QsrModel(nn.Module):
    def __init__(self, arm: str, atom_dims: Sequence[int], bond_dims: Sequence[int],
                 seed: int, norm: Mapping[str, np.ndarray],
                 model_config: Mapping[str, Any], dropout: float = 0.1) -> None:
        super().__init__()
        if arm not in C.ARMS:
            raise KeyError(f"unknown arm {arm!r}")
        self.arm = arm
        core, info = GM.build_model(atom_dims, bond_dims, int(seed), norm,
                                    use_words=False, config=model_config)
        # the frozen SENTENCE_BASE readout is not part of this round
        del core.readout_mlp
        del core.beta
        self.encoder = core
        self.encoder_info = info
        self.dropout = nn.Dropout(float(dropout))
        self.head: nn.Module = MLPHead(seed) if arm == "MLP" else QuadHead()
        self.mean_fit_atom_count = float(model_config["mean_fit_atom_count"])

    # -- encoders -------------------------------------------------------
    def encode(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        enc = self.encoder
        a = enc.embed_atoms(batch["atom_feat"])
        bond_raw = enc.embed_bonds_raw(batch["bond_feat"])
        b = enc.encode_bonds(a, batch["bond_index"], bond_raw)
        h = enc.encode_h(batch, a, b)
        g = (batch["graph_scalars"] - enc.graph_mean) / enc.graph_scale
        u, blocks = readout_state(batch, {"a": a, "b": b, "h": h, "g": g},
                                  self.mean_fit_atom_count)
        return {"a": a, "b": b, "h": h, "g": g, "U": u, "blocks": blocks}

    def forward(self, batch: Mapping[str, torch.Tensor], drop: bool = True
                ) -> dict[str, torch.Tensor]:
        enc = self.encode(batch)
        u = self.dropout(enc["U"]) if drop else enc["U"]
        return {**enc, "u_head": u, "yhat_std": self.head(u)}

    # -- ledger ---------------------------------------------------------
    def ledger(self) -> dict[str, int]:
        enc = int(sum(p.numel() for p in self.encoder.parameters()))
        head = int(sum(p.numel() for p in self.head.parameters()))
        return {"encoder": enc, "readout": head, "total": enc + head}

    def encoder_modules(self) -> dict[str, nn.Module]:
        enc = self.encoder
        return {
            "atom_emb": enc.atom_emb, "bond_raw_emb": enc.bond_raw_emb,
            "atom_norm": enc.atom_norm, "bond_encoder": enc.bond_encoder,
            "nbr_emb": enc.nbr_emb, "path_u": enc.path_u, "path_v": enc.path_v,
            "path_joint": enc.path_joint, "path_emb": enc.path_emb,
            "end_emb": enc.end_emb, "close_emb": enc.close_emb,
            "path_gate": enc.path_gate, "backbone_mlp": enc.backbone_mlp,
            "backbone_norm": enc.backbone_norm,
        }

    def encoder_hashes(self) -> dict[str, str]:
        return C.GC.module_hashes(self.encoder_modules())


# ---------------------------------------------------------------------------
# float64 accounting
# ---------------------------------------------------------------------------


def state_float64(h: np.ndarray, a: np.ndarray, b: np.ndarray, g: np.ndarray,
                  atom_mol: np.ndarray, bond_mol: np.ndarray, n_mol: int,
                  mean_fit_atom_count: float) -> np.ndarray:
    """The 440-dim state recomputed in float64 (independent of the torch path)."""
    n_atoms = np.bincount(atom_mol, minlength=n_mol).astype(np.float64)
    n_bonds = np.bincount(bond_mol, minlength=n_mol).astype(np.float64)
    ad = np.maximum(n_atoms, 1.0)[:, None]
    bd = np.maximum(n_bonds, 1.0)[:, None]

    def seg(values: np.ndarray) -> np.ndarray:
        out = np.zeros((n_mol, values.shape[1]), np.float64)
        np.add.at(out, atom_mol, values)
        return out

    def seg_b(values: np.ndarray) -> np.ndarray:
        out = np.zeros((n_mol, values.shape[1]), np.float64)
        if values.shape[0]:
            np.add.at(out, bond_mol, values)
        return out

    h = h.astype(np.float64)
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    h_sum = seg(h)
    blocks = [
        h_sum / float(mean_fit_atom_count),
        h_sum / ad,
        seg(h * h) / ad,
        seg(a) / ad,
        seg(a * a) / ad,
        seg_b(b) / bd,
        seg_b(b * b) / bd,
        g.astype(np.float64),
    ]
    return np.concatenate(blocks, axis=1)


def records_float64_numpy(h: np.ndarray, a: np.ndarray, b: np.ndarray, g: np.ndarray,
                          atom_mol: np.ndarray, bond_mol: np.ndarray, n_mol: int,
                          mean_fit_atom_count: float
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The exact record decomposition, built in float64 from FP32 model outputs."""
    h = np.asarray(h, np.float64)
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    g = np.asarray(g, np.float64)
    n_atoms = np.bincount(atom_mol, minlength=n_mol).astype(np.float64)
    n_bonds = np.bincount(bond_mol, minlength=n_mol).astype(np.float64)
    nat = np.maximum(n_atoms, 1.0)[atom_mol][:, None]
    nbo = np.maximum(n_bonds, 1.0)[bond_mol][:, None]
    root = np.concatenate([
        h / float(mean_fit_atom_count),
        h / nat,
        h * h / nat,
        a / nat,
        a * a / nat,
        np.zeros((a.shape[0], C.BOND_DIM)),
        np.zeros((a.shape[0], C.BOND_DIM)),
        np.zeros((a.shape[0], C.GRAPH_DIM)),
    ], axis=1)
    bond = np.concatenate([
        np.zeros((b.shape[0], C.H_DIM * 3 + C.ATOM_DIM * 2)),
        b / nbo,
        b * b / nbo,
        np.zeros((b.shape[0], C.GRAPH_DIM)),
    ], axis=1)
    glob = np.concatenate([
        np.zeros((n_mol, C.STATE_DIM - C.GRAPH_DIM)), g], axis=1)
    return root, bond, glob


def records_float64(model: QsrModel, batch: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Per-record float64 arrays, the float64 state and the FP32 production state."""
    model.eval()
    with torch.no_grad():
        enc = model.encode(batch)
        root, bond, glob = record_tensors(
            enc["h"], enc["a"], enc["b"], enc["g"], batch["atom_mol"],
            batch["bond_mol"], int(batch["n_molecules"]), model.mean_fit_atom_count)
    h = enc["h"].double().cpu().numpy()
    a = enc["a"].double().cpu().numpy()
    b = enc["b"].double().cpu().numpy()
    g = enc["g"].double().cpu().numpy()
    atom_mol = np.asarray(batch["atom_mol"].cpu().numpy(), np.int64)
    bond_mol = np.asarray(batch["bond_mol"].cpu().numpy(), np.int64)
    u64 = state_float64(h, a, b, g, atom_mol, bond_mol,
                        int(batch["n_molecules"]), model.mean_fit_atom_count)
    root64, bond64, glob64 = records_float64_numpy(
        h, a, b, g, atom_mol, bond_mol, int(batch["n_molecules"]),
        model.mean_fit_atom_count)
    return {
        "root": root64,
        "bond": bond64,
        "global": glob64,
        "U": u64,
        "U_fp32": enc["U"].double().cpu().numpy(),
        "torch_records_abs_error": float(np.max(np.abs(root64 - root.double().cpu().numpy())))
        if root64.size else 0.0,
        "h": h, "a": a, "b": b, "g": g,
        "atom_mol": atom_mol, "bond_mol": bond_mol,
        "rows": np.asarray(batch["rows"], np.int64),
        "mol_atom_ptr": np.asarray(batch["mol_atom_ptr"].cpu().numpy(), np.int64),
    }


def quad_eval_float64(model: QsrModel, u: np.ndarray) -> np.ndarray:
    """Independent float64 evaluation of the QUAD head on given states."""
    beta, w, q = model.head.effective()
    u = np.asarray(u, np.float64)
    return beta + u @ w + np.einsum("bi,ij,bj->b", u, q, u)


def quadratic_terms(q: np.ndarray, w: np.ndarray, records: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """``C_i = w.r_i + r_i^T Q r_i`` and ``G[i, j] = r_i^T Q r_j`` (float64)."""
    q = np.asarray(q, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    r = np.asarray(records, dtype=np.float64)
    graded = r @ q
    gram = graded @ r.T
    diag = np.einsum("ij,ij->i", graded, r)
    return r @ w + diag, gram


def record_metadata(batch: Mapping[str, torch.Tensor], structs: Mapping[int, Any],
                    rows: Sequence[int]) -> list[dict[str, np.ndarray]]:
    """Real-id metadata for the root / bond / global records of a batch."""
    out: list[dict[str, np.ndarray]] = []
    atom_off = 0
    bond_off = 0
    for row in rows:
        st = structs[int(row)]
        r2_atoms = np.zeros(st.n_atoms, np.int64)
        r2_bonds = np.zeros(st.n_atoms, np.int64)
        d1 = np.diff(st.dist1_ptr).astype(np.int64)
        d2 = np.diff(st.dist2_ptr).astype(np.int64)
        paths = np.diff(st.path_ptr).astype(np.int64)
        for v in range(st.n_atoms):
            lo, hi = int(st.r2_bond_ptr[v]), int(st.r2_bond_ptr[v + 1])
            r2_bonds[v] = hi - lo
            r2_atoms[v] = 1 + int(d1[v]) + int(d2[v])
        out.append({
            "row": np.full(st.n_atoms, int(row), np.int64),
            "atom_local": np.arange(int(st.n_atoms), dtype=np.int64),
            "atom_global": np.arange(atom_off, atom_off + int(st.n_atoms), dtype=np.int64),
            "r2_atoms": r2_atoms, "r2_bonds": r2_bonds,
            "dist1": d1, "dist2": d2, "paths": paths,
            "bond_local": np.arange(int(st.n_bonds), dtype=np.int64),
            "bond_global": np.arange(bond_off, bond_off + int(st.n_bonds), dtype=np.int64),
            "bond_u": st.bond_u.astype(np.int64), "bond_v": st.bond_v.astype(np.int64),
        })
        atom_off += st.n_atoms
        bond_off += st.n_bonds
    return out


def molecule_accounting(model: QsrModel, batch: Mapping[str, torch.Tensor],
                        y_std: Sequence[float], scaler: Mapping[str, float],
                        structs: Mapping[int, Any] | None = None,
                        detail_rows: Sequence[int] = (), top_k: int = 5
                        ) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Exact per-molecule accounting for every molecule in ``batch``.

    ``C_i = w.r_i + r_i^T Q r_i`` and ``C_ij = 2 r_i^T Q r_j`` are computed in
    float64; ``y = beta + sum(C_i) + sum(C_ij)`` is verified against the
    forward prediction and ``U = sum(records)`` is verified against the state.
    """
    if model.arm != "QUAD":
        raise ValueError("structural accounting is defined for the QUAD readout only")
    payload = records_float64(model, batch)
    beta64, w, q = model.head.effective()
    std = float(scaler["std"])
    mean = float(scaler["mean"])
    rows = [int(r) for r in payload["rows"].tolist()]
    n_mol = len(rows)
    u_eval = quad_eval_float64(model, payload["U"])
    counts_root = np.bincount(batch["atom_mol"].cpu().numpy(), minlength=n_mol)
    counts_bond = np.bincount(batch["bond_mol"].cpu().numpy(), minlength=n_mol)
    meta = record_metadata(batch, structs, rows) if structs is not None else None

    # NOTE: ``y_*`` in this function is the model prediction for the molecule
    # (passed in by the caller); the accounting residual is therefore
    # ``sum(records) - prediction``.  Labels are attached by the response code.
    results: list[dict[str, Any]] = []
    details: dict[int, dict[str, Any]] = {}
    atom_off = 0
    bond_off = 0
    for mi, row in enumerate(rows):
        n = int(counts_root[mi])
        m = int(counts_bond[mi])
        rt = payload["root"][atom_off:atom_off + n]
        bd = payload["bond"][bond_off:bond_off + m]
        gl = payload["global"][mi:mi + 1]
        atom_off += n
        bond_off += m
        rec = np.concatenate([rt, bd, gl], axis=0)
        kinds = np.concatenate([np.zeros(n, np.int64), np.ones(m, np.int64), [2]])
        ci, gram = quadratic_terms(q, w, rec)
        upper = np.triu(gram, 1)
        sum_ci = float(ci.sum())
        sum_cij = float(2.0 * upper.sum())
        total = float(beta64 + sum_ci + sum_cij)
        y_here = float(y_std[mi])
        u_sum = rec.sum(axis=0)
        u_direct = payload["U"][mi]
        u_fp32 = payload["U_fp32"][mi]

        cat_sums: dict[str, float] = {}
        for ka, name_a in enumerate(C.RECORD_KINDS):
            for kb in range(ka, len(C.RECORD_KINDS)):
                mask_a = kinds == ka
                mask_b = kinds == kb
                block = gram[np.ix_(mask_a, mask_b)]
                val = 2.0 * (np.triu(block, 1).sum() if ka == kb else block.sum())
                cat_sums[f"{name_a}-{C.RECORD_KINDS[kb]}"] = float(val)
        ci_sums = {name: float(ci[kinds == k].sum())
                   for k, name in enumerate(C.RECORD_KINDS)}

        off = np.argwhere(upper != 0.0)
        order = (np.argsort(-np.abs(upper[off[:, 0], off[:, 1]]))[: int(top_k)]
                 if off.size else [])
        top_pairs = []
        for oi in np.atleast_1d(order).astype(np.int64):
            i, j = int(off[oi, 0]), int(off[oi, 1])
            top_pairs.append({
                "i": i, "j": j, "kind_i": C.RECORD_KINDS[int(kinds[i])],
                "kind_j": C.RECORD_KINDS[int(kinds[j])],
                "C_ij_std": float(2.0 * upper[i, j]),
                "C_ij_raw": float(2.0 * upper[i, j] * std),
            })

        entry = {
            "row": int(row), "n_atoms": n, "n_bonds": m, "n_records": int(rec.shape[0]),
            "pred_std_forward": y_here, "pred_raw_forward": y_here * std + mean,
            "pred_std_from_records": total, "pred_raw_from_records": total * std + mean,
            "residual_pred_std_fp32": float(total - y_here),
            "residual_pred_raw_fp32": float((total - y_here) * std),
            "residual_pred_std_float64": float(total - float(u_eval[mi])),
            "U_sum_rel_error_float64": C.relative_error(u_direct, u_sum),
            "U_sum_abs_error_float64": float(np.max(np.abs(u_direct - u_sum))),
            "U_fp32_vs_float64_rel_error": C.relative_error(u_direct, u_fp32),
            "beta_std": float(beta64), "beta_raw": float(beta64 * std),
            "sum_Ci_std": sum_ci, "sum_Cij_std": sum_cij,
            "sum_Ci_raw": sum_ci * std, "sum_Cij_raw": sum_cij * std,
            "Ci_by_kind_std": ci_sums, "Cij_by_category_std": cat_sums,
            "max_abs_Cij_std": float(np.abs(upper).max() if upper.size else 0.0),
            "l1_Cij_std": float(np.abs(upper).sum()),
            "top_Cij": top_pairs,
            "block_norms": {name: float(np.linalg.norm(u_sum[s:e]))
                            for name, (s, e) in zip(C.BLOCK_NAMES, C.BLOCK_SLICES)},
        }
        if meta is not None:
            entry["r2_atom_mass"] = float(meta[mi]["r2_atoms"].sum())
            entry["r2_bond_mass"] = float(meta[mi]["r2_bonds"].sum())
            entry["r2_overlap_factor"] = float(meta[mi]["r2_atoms"].sum()) / max(1, n)
        results.append(entry)

        if int(row) in set(int(x) for x in detail_rows):
            records = []
            for k, kind in enumerate(C.RECORD_KINDS):
                idx = np.flatnonzero(kinds == k)
                for t in idx.tolist():
                    item = {"record_index": int(t), "kind": kind,
                            "C_i_std": float(ci[t]), "C_i_raw": float(ci[t] * std),
                            "L2": float(np.linalg.norm(rec[t])),
                            "first_order_std": float(w @ rec[t]),
                            "quadratic_self_std": float(rec[t] @ q @ rec[t])}
                    if kind == "root" and meta is not None:
                        item.update({
                            "atom_local": int(meta[mi]["atom_local"][t]),
                            "atom_global": int(meta[mi]["atom_global"][t]),
                            "r2_atoms": int(meta[mi]["r2_atoms"][t]),
                            "r2_bonds": int(meta[mi]["r2_bonds"][t]),
                            "dist1": int(meta[mi]["dist1"][t]),
                            "dist2": int(meta[mi]["dist2"][t]),
                            "rooted_2paths": int(meta[mi]["paths"][t]),
                        })
                    if kind == "bond" and meta is not None:
                        b_local = t - n
                        item.update({
                            "bond_local": int(b_local),
                            "bond_global": int(meta[mi]["bond_global"][b_local]),
                            "u_local": int(meta[mi]["bond_u"][b_local]),
                            "v_local": int(meta[mi]["bond_v"][b_local]),
                        })
                    records.append(item)
            pairs = []
            for i in range(int(rec.shape[0])):
                for j in range(i + 1, int(rec.shape[0])):
                    if upper[i, j] != 0.0:
                        pairs.append({
                            "i": i, "j": j, "kind_i": C.RECORD_KINDS[int(kinds[i])],
                            "kind_j": C.RECORD_KINDS[int(kinds[j])],
                            "C_ij_std": float(2.0 * upper[i, j]),
                            "C_ij_raw": float(2.0 * upper[i, j] * std),
                        })
            details[int(row)] = {"summary": entry, "records": records,
                                 "pairs": pairs, "U": u_sum.tolist()}
    return results, details


# ---------------------------------------------------------------------------
# delta (real structure response) algebra
# ---------------------------------------------------------------------------


def delta_decomposition(model: QsrModel, u_a: np.ndarray, u_b: np.ndarray
                        ) -> dict[str, Any]:
    """Exact float64 delta decomposition for the QUAD readout."""
    if model.arm != "QUAD":
        raise ValueError("delta decomposition is defined for the QUAD readout only")
    beta, w, q = model.head.effective()
    ua = np.asarray(u_a, np.float64)
    ub = np.asarray(u_b, np.float64)
    delta = ub - ua
    first = np.asarray([float(w @ d) for d in delta])
    quad_delta = np.asarray([float(d @ q @ d) for d in delta])
    cross = np.asarray([float(2.0 * a @ q @ d) for a, d in zip(ua, delta)])
    total = first + quad_delta + cross
    block_first = np.zeros((len(delta), len(C.BLOCK_SLICES)))
    block_quad = np.zeros((len(delta), len(C.BLOCK_SLICES), len(C.BLOCK_SLICES)))
    block_cross = np.zeros_like(block_quad)
    for i, (s, e) in enumerate(C.BLOCK_SLICES):
        block_first[:, i] = delta[:, s:e] @ w[s:e]
        for j, (s2, e2) in enumerate(C.BLOCK_SLICES):
            qq = q[s:e, s2:e2]
            block_quad[:, i, j] = np.einsum("bi,ij,bj->b", delta[:, s:e], qq,
                                            delta[:, s2:e2])
            block_cross[:, i, j] = 2.0 * (ua[:, s:e] @ qq * delta[:, s2:e2]).sum(axis=1)
    return {
        "delta": delta, "first": first, "quad_delta": quad_delta, "cross": cross,
        "total": total, "beta": beta,
        "block_first": block_first, "block_quad": block_quad, "block_cross": block_cross,
        "delta_norm": np.linalg.norm(delta, axis=1),
    }
