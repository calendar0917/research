"""The migrated model: frozen R2 encoder + frozen 440-dim state + MLP readout.

This module adds **no** structural computation.  It

* builds the GWIC-v0 ``SENTENCE_BASE`` encoder through the frozen
  ``gwic_model.build_model(use_words=False)`` (same modules, same init stream),
* computes the state with the frozen ``qsr_model.readout_state`` (440 dims:
  sum/mean/second moment of ``h``, mean/second moment of ``a`` and ``b``, and the
  8 graph scalars),
* uses the frozen ``qsr_model.MLPHead`` (440 -> 192 -> 96 -> out) with SiLU and a
  zero-initialised last layer.

The only dataset adaptation is the input width of ``atom_emb``/``bond_raw_emb``
(``atom_dims``/``bond_dims``) and the output width (1 for ZINC, 128 for PCBA).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

import r2m_common as C
import qsr_common as QC  # noqa: F401  (frozen dims/definitions; imported for parity)
import qsr_model as QM  # frozen state + MLP head
import gwic_model as GM


class R2MMLPHead(QM.MLPHead):
    """The frozen MLP readout with a configurable output width.

    Construction, initialisation stream (``seed * 1000003 + 97``), activation and
    the exactly-zero last layer are inherited unchanged; only ``lin3``'s output
    width follows the dataset's target shape.
    """

    def __init__(self, seed: int = 0, out_dim: int = 1) -> None:
        super().__init__(seed)
        self.out_dim = int(out_dim)
        if self.out_dim != 1:
            self.lin3 = nn.Linear(96, self.out_dim)
            with torch.no_grad():
                self.lin3.weight.zero_()
                self.lin3.bias.zero_()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.silu(self.lin1(u))
        x = torch.nn.functional.silu(self.lin2(x))
        out = self.lin3(x)
        return out.view(-1) if self.out_dim == 1 else out


class R2MModel(nn.Module):
    """R2 local encoder + 440-dim moment state + free MLP readout."""

    def __init__(self, atom_dims: Sequence[int], bond_dims: Sequence[int], seed: int,
                 norm: Mapping[str, np.ndarray], model_config: Mapping[str, Any],
                 dropout: float = 0.0, out_dim: int = 1) -> None:
        super().__init__()
        core, info = GM.build_model(atom_dims, bond_dims, int(seed), norm,
                                    use_words=False, config=model_config)
        # the frozen SENTENCE_BASE readout is not part of this round
        del core.readout_mlp
        del core.beta
        self.encoder = core
        self.encoder_info = info
        self.dropout = nn.Dropout(float(dropout))
        self.head = R2MMLPHead(int(seed), int(out_dim))
        self.out_dim = int(out_dim)
        self.mean_fit_atom_count = float(model_config["mean_fit_atom_count"])

    # -- encoders -------------------------------------------------------
    def encode(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        enc = self.encoder
        a = enc.embed_atoms(batch["atom_feat"])
        bond_raw = enc.embed_bonds_raw(batch["bond_feat"])
        b = enc.encode_bonds(a, batch["bond_index"], bond_raw)
        h = enc.encode_h(batch, a, b)
        g = (batch["graph_scalars"] - enc.graph_mean) / enc.graph_scale
        u, blocks = QM.readout_state(batch, {"a": a, "b": b, "h": h, "g": g},
                                     self.mean_fit_atom_count)
        return {"a": a, "b": b, "h": h, "g": g, "U": u, "blocks": blocks}

    def forward(self, batch: Mapping[str, torch.Tensor], drop: bool = True
                ) -> dict[str, torch.Tensor]:
        enc = self.encode(batch)
        u = self.dropout(enc["U"]) if (drop and self.training) else enc["U"]
        return {**enc, "u_head": u, "yhat": self.head(u)}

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
        import hashlib

        out = {}
        for name, module in self.encoder_modules().items():
            h = hashlib.sha256()
            if isinstance(module, nn.ModuleList):
                for item in module:
                    h.update(item.weight.detach().cpu().numpy().tobytes())
            elif isinstance(module, nn.Embedding):
                h.update(module.weight.detach().cpu().numpy().tobytes())
            else:
                for p in module.parameters():
                    h.update(p.detach().cpu().numpy().tobytes())
            out[name] = h.hexdigest()
        return out


def build(atom_dims: Sequence[int], bond_dims: Sequence[int], seed: int,
          norm: Mapping[str, np.ndarray], mean_fit_atom_count: float,
          dropout: float, out_dim: int) -> tuple[R2MModel, dict[str, Any]]:
    cfg = {**C.gwic_dims(), "mean_fit_atom_count": float(mean_fit_atom_count)}
    model = R2MModel(atom_dims, bond_dims, int(seed), norm, cfg,
                     dropout=float(dropout), out_dim=int(out_dim))
    return model, {"dims": C.gwic_dims(), "mean_fit_atom_count": float(mean_fit_atom_count)}


def zero_unseen(model: R2MModel, atom_ok: Sequence[np.ndarray],
                bond_ok: Sequence[np.ndarray]) -> dict[str, int]:
    return model.encoder.zero_unseen(atom_ok, bond_ok,
                                     [int(len(x)) for x in atom_ok],
                                     [int(len(x)) for x in bond_ok])


def category_support(cache: Any, rows: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fit-only categorical support of every atom/bond column (frozen rule)."""
    arrays = cache.arrays
    atom_ok = [np.zeros(int(d), bool) for d in cache.atom_dims]
    bond_ok = [np.zeros(int(d), bool) for d in cache.bond_dims]
    mol_atom_ptr = cache._mol_atom_ptr
    mol_bond_ptr = cache._mol_bond_ptr
    for r in np.asarray(rows, np.int64).tolist():
        a0, a1 = int(mol_atom_ptr[r]), int(mol_atom_ptr[r + 1])
        b0, b1 = int(mol_bond_ptr[r]), int(mol_bond_ptr[r + 1])
        block = np.asarray(arrays["atom_feat"][a0:a1], np.int64)
        for i, mask in enumerate(atom_ok):
            mask[np.unique(block[:, i])] = True
        bblock = np.asarray(arrays["bond_feat"][b0:b1], np.int64)
        for i, mask in enumerate(bond_ok):
            mask[np.unique(bblock[:, i])] = True
    return atom_ok, bond_ok


def no_recursive_state(model: R2MModel) -> dict[str, Any]:
    """Structural proof that no hidden state is propagated along the graph.

    The encoder is a pure per-root function of the batch tensors:
    ``encode_h`` never consumes ``h`` of any other atom, and the model exposes no
    recurrent module.  We verify it by checking that every module reachable from
    the encoder is either an embedding, a linear/LayerNorm or an MLP, and that
    ``encode_h``'s source has no reference to ``h``.
    """
    import inspect

    source = inspect.getsource(model.encoder.encode_h)
    modules = {type(m).__name__ for m in model.encoder.modules()}
    return {
        "encode_h_mentions_h_as_input": "h: torch.Tensor" in source.split(")")[0],
        "encode_h_reads_own_h": "self.h" in source,
        "module_types": sorted(modules),
        "allowed_module_types": ["Embedding", "Linear", "LayerNorm", "ModuleList",
                                 "Sequential", "SiLU", "GwicModel", "R2MModel"],
        "recurrent_modules": [t for t in modules
                              if t in ("RNN", "GRU", "LSTM", "TransformerEncoderLayer",
                                       "MultiheadAttention")],
    }
