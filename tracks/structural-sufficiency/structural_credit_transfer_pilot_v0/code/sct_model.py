"""LCRC-A carrier, the routed ``h`` boundary, and structural masks.

The carrier is the frozen ``zinc_local_relation_composition_v1`` LCRC-A body
(237,519 parameters) built from the frozen train-only masked-SSL encoders.  No
module, feature or readout is added; the only new code here is

* ``forward_routed``: the *same* forward computation with the single identity
  ``h_routed = h.detach() + mask * (h - h.detach())`` inserted at the ``h``
  output boundary of ``_encode``, so ``mask`` selects which root occurrences may
  carry gradient into the shared encoder parameters while leaving every forward
  number bit-identical;
* ``build_mask``: which root occurrences (atoms) a given arm lets through;
* a permuted-cache builder for the renumbering gate.

Parameter partition (verified against the live module, never assumed):

    encoder = atom_encoder + bond_encoder + local
    reader  = f + rho
    (LCRC-A has no relation head; buffers are not parameters)
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

import sct_common as S
import lc_models as M

CARRIER = "LCRC-A"
EXPECTED_PARAMS = 237_519

ENCODER_PREFIXES = ("atom_encoder.", "bond_encoder.", "local.")
READER_PREFIXES = ("f.", "rho.")


def build_carrier(seed: int, norm: Mapping[str, Any], device, cfg: Mapping[str, Any] | None = None):
    """LCRC-A with the frozen seed-``seed`` train-only masked-SSL encoders loaded."""
    model, info = M.build_model("A", norm, int(seed), device, dict(M.DEFAULT_CONFIG) if cfg is None else cfg)
    if info["parameters"] != EXPECTED_PARAMS:
        raise RuntimeError(f"carrier parameter count {info['parameters']} != {EXPECTED_PARAMS}")
    if info["has_junction_module"] or info["state_keys_with_junction"]:
        raise RuntimeError("carrier must not contain a junction module")
    return model, info


def param_partition(model: torch.nn.Module) -> dict[str, list[str]]:
    enc, rd, other = [], [], []
    for name, _p in model.named_parameters():
        if name.startswith(ENCODER_PREFIXES):
            enc.append(name)
        elif name.startswith(READER_PREFIXES):
            rd.append(name)
        else:
            other.append(name)
    total = sum(p.numel() for p in model.parameters())
    part = sum(sum(model.get_parameter(n).numel() for n in names) for names in (enc, rd, other))
    if part != total or other:
        raise RuntimeError(f"parameter partition incomplete: encoder={len(enc)} reader={len(rd)} "
                           f"other={other} counted={part} total={total}")
    return {"encoder": enc, "reader": rd}


def param_counts(model: torch.nn.Module) -> dict:
    part = param_partition(model)
    return {
        "encoder": int(sum(model.get_parameter(n).numel() for n in part["encoder"])),
        "reader": int(sum(model.get_parameter(n).numel() for n in part["reader"])),
        "total": int(sum(p.numel() for p in model.parameters())),
        "n_encoder_tensors": len(part["encoder"]),
        "n_reader_tensors": len(part["reader"]),
    }


# ---------------------------------------------------------------------------
# forward with the masked h boundary
# ---------------------------------------------------------------------------

def forward_routed(model, batch: Mapping[str, torch.Tensor], mask: torch.Tensor | None):
    """Exactly ``LCRC.forward`` with ``h`` replaced by its masked-identity copy."""
    if model.rel is not None:
        raise RuntimeError("routed forward is only defined for the LCRC-A carrier")
    n_graphs = int(batch["n_graphs"])
    _a, _b, h = model._encode(batch)
    if mask is not None:
        if mask.ndim != 1 or mask.numel() != h.shape[0]:
            raise RuntimeError(f"mask shape {tuple(mask.shape)} does not match h {tuple(h.shape)}")
        h = h.detach() + mask.unsqueeze(1) * (h - h.detach())
    atom_batch = batch["atom_batch"]
    width = h.shape[1]
    count = h.new_zeros(n_graphs).index_add_(
        0, atom_batch, torch.ones_like(atom_batch, dtype=h.dtype)
    )
    mean_h = h.new_zeros((n_graphs, width)).index_add_(0, atom_batch, h) / count.clamp(min=1.0).unsqueeze(1)
    mean_h2 = h.new_zeros((n_graphs, width)).index_add_(0, atom_batch, h * h) / count.clamp(min=1.0).unsqueeze(1)
    contrib_atom = model.f(h).view(-1)
    contrib = h.new_zeros(n_graphs).index_add_(0, atom_batch, contrib_atom)
    g = (batch["global"] - model.global_mean) / model.global_scale
    rho_in = torch.cat([g, mean_h, mean_h2, torch.log1p(count).unsqueeze(1)], dim=1)
    rho = model.rho(rho_in).view(-1)
    return contrib + rho


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------

ROUTING_ARMS = ("FULL", "TARGET", "NULL0", "NULL1")


class MaskBook:
    """Per-row root-occurrence selections in the frozen ``D`` order."""

    def __init__(self, plan: Mapping[str, np.ndarray], atom_ptr: np.ndarray):
        self.atom_ptr = np.asarray(atom_ptr, dtype=np.int64)
        self.D = np.asarray(plan["D"], dtype=np.int64)
        self.index_of = {int(m): i for i, m in enumerate(self.D.tolist())}
        self.sel = {
            "TARGET": (np.asarray(plan["tgt_local"]), np.asarray(plan["tgt_off"])),
            "NULL0": (np.asarray(plan["null0_local"]), np.asarray(plan["null0_off"])),
            "NULL1": (np.asarray(plan["null1_local"]), np.asarray(plan["null1_off"])),
        }
        for arm in ("TARGET", "NULL0", "NULL1"):
            vals, off = self.sel[arm]
            if off[-1] != vals.size or off.size != self.D.size + 1:
                raise RuntimeError(f"plan offsets for {arm} are inconsistent")
        self._check_equal_cardinality()

    def _check_equal_cardinality(self) -> None:
        t = np.diff(self.sel["TARGET"][1])
        for arm in ("NULL0", "NULL1"):
            o = np.diff(self.sel[arm][1])
            if not np.array_equal(t, o):
                raise RuntimeError(f"{arm} per-molecule cardinality differs from TARGET (G8)")
        if int(t.min()) < 1:
            raise RuntimeError("every donor must carry at least one selected root")

    def local_indices(self, row: int, arm: str) -> np.ndarray:
        i = self.index_of[int(row)]
        if arm == "FULL":
            a0, a1 = int(self.atom_ptr[row]), int(self.atom_ptr[row + 1])
            return np.arange(a1 - a0, dtype=np.int64)
        vals, off = self.sel[arm]
        return vals[off[i]:off[i + 1]].astype(np.int64)

    def mask_for_batch(self, rows, arm: str, atom_off: np.ndarray, n_atoms: int,
                       device=None, dtype=torch.float32) -> torch.Tensor:
        m = np.zeros(int(n_atoms), dtype=np.float32)
        for g, row in enumerate(np.asarray(rows, dtype=np.int64).tolist()):
            loc = self.local_indices(int(row), arm)
            m[int(atom_off[g]) + loc] = 1.0
        return torch.as_tensor(m, dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# gradient helpers
# ---------------------------------------------------------------------------

def flat_grad(tensors, names: list[str], model) -> torch.Tensor:
    parts = []
    for n in names:
        p = model.get_parameter(n)
        parts.append(torch.zeros_like(p).reshape(-1) if p.grad is None else p.grad.reshape(-1).detach().clone())
    return torch.cat(parts) if parts else torch.zeros(0)


def assign_flat_grad(model, names: list[str], vec: torch.Tensor) -> None:
    off = 0
    for n in names:
        p = model.get_parameter(n)
        k = p.numel()
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        p.grad.copy_(vec[off:off + k].view_as(p))
        off += k
    if off != vec.numel():
        raise RuntimeError("flat gradient length mismatch")


def zero_grads(model) -> None:
    for p in model.parameters():
        p.grad = None


@torch.no_grad()
def apply_unit_update(model, names: list[str], direction: torch.Tensor, delta: float) -> float:
    """``theta <- theta - delta * direction`` for the named tensors; returns |move|."""
    act = 0.0
    off = 0
    for n in names:
        p = model.get_parameter(n)
        k = p.numel()
        step = direction[off:off + k].view_as(p)
        p.add_(step, alpha=-float(delta))
        act += float(delta) ** 2 * float(step.pow(2).sum())
        off += k
    return float(np.sqrt(act))


@torch.no_grad()
def set_from(model, names: list[str], reference: dict[str, torch.Tensor]) -> None:
    for n in names:
        model.get_parameter(n).copy_(reference[n])


def full_state(model) -> dict[str, torch.Tensor]:
    """Parameters *and* buffers, as a plain CPU-clonable dict."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def snapshot(model, names: list[str] | None = None) -> dict[str, torch.Tensor]:
    if names is None:
        return {n: p.detach().clone() for n, p in model.named_parameters()}
    return {n: model.get_parameter(n).detach().clone() for n in names}


# ---------------------------------------------------------------------------
# atom renumbering (G10)
# ---------------------------------------------------------------------------

def permuted_cache(cache: Mapping[str, Any], rows, sigmas: list[np.ndarray]) -> dict:
    """Rebuild a mini-cache with each molecule's atoms renumbered.

    ``sigmas[i]`` gathers: ``new_array[i] = array_old[sigma[i]]``.  Every
    per-atom and per-bond field is remapped consistently, so the resulting graph
    is the same graph with different atom ids -- the renumbering gate's input.
    """
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    npr = np.asarray(cache["nbr_ptr"], dtype=np.int64)
    ppr = np.asarray(cache["path_ptr"], dtype=np.int64)
    qpr = np.asarray(cache["pair_ptr"], dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    out: dict[str, Any] = {"n_molecules": len(rows), "split": "permuted"}
    a_ptr, b_ptr, n_ptr, p_ptr, q_ptr = [0], [0], [0], [0], [0]
    fields = {k: [] for k in ("atom_feat", "atom_type", "atom_scalar", "bond_feat", "bond_type",
                              "bond_index", "nbr_code", "path_cat", "path_end63", "path_end",
                              "path_closure", "pair_i", "pair_j", "pair_cat", "global")}
    for g, row in enumerate(rows.tolist()):
        sigma = np.asarray(sigmas[g], dtype=np.int64)
        a0, a1 = int(ap[row]), int(ap[row + 1])
        b0, b1 = int(bp[row]), int(bp[row + 1])
        n = a1 - a0
        if sorted(sigma.tolist()) != list(range(n)):
            raise RuntimeError("sigma must be a permutation")
        inv = np.empty(n, dtype=np.int64)
        inv[sigma] = np.arange(n, dtype=np.int64)      # inv[old] = new
        for k in ("atom_feat", "atom_type", "atom_scalar"):
            fields[k].append(np.asarray(cache[k])[a0:a1][sigma])
        bi = np.asarray(cache["bond_index"])[b0:b1]
        fields["bond_index"].append(inv[bi])
        for k in ("bond_feat", "bond_type"):
            fields[k].append(np.asarray(cache[k])[b0:b1])
        # ragged per-atom rows: regroup by new atom id, preserving within-atom order
        n0, n1 = int(npr[a0]), int(npr[a1])
        rows_n = np.arange(n0, n1)
        nbr_atom_old = np.repeat(np.arange(n), npr[a0 + 1:a1 + 1] - npr[a0:a1])
        order_n = np.argsort(inv[nbr_atom_old], kind="stable")
        fields["nbr_code"].append(np.asarray(cache["nbr_code"])[rows_n][order_n])
        cnt_n = (npr[a0 + 1:a1 + 1] - npr[a0:a1])[sigma]
        n_ptr.extend((n_ptr[-1] + np.cumsum(cnt_n)).tolist())
        p0, p1 = int(ppr[a0]), int(ppr[a1])
        rows_p = np.arange(p0, p1)
        path_atom_old = np.repeat(np.arange(n), ppr[a0 + 1:a1 + 1] - ppr[a0:a1])
        order_p = np.argsort(inv[path_atom_old], kind="stable")
        for k in ("path_cat", "path_end63", "path_closure"):
            fields[k].append(np.asarray(cache[k])[rows_p][order_p])
        fields["path_end"].append(inv[np.asarray(cache["path_end"])[rows_p][order_p]])
        cnt_p = (ppr[a0 + 1:a1 + 1] - ppr[a0:a1])[sigma]
        p_ptr.extend((p_ptr[-1] + np.cumsum(cnt_p)).tolist())
        q0, q1 = int(qpr[row]), int(qpr[row + 1])
        rows_q = np.arange(q0, q1)
        fields["pair_i"].append(inv[np.asarray(cache["pair_i"])[rows_q]])
        fields["pair_j"].append(inv[np.asarray(cache["pair_j"])[rows_q]])
        fields["pair_cat"].append(np.asarray(cache["pair_cat"])[rows_q])
        fields["global"].append(np.asarray(cache["global"])[row])
        a_ptr.append(a_ptr[-1] + n)
        b_ptr.append(b_ptr[-1] + (b1 - b0))
        q_ptr.append(q_ptr[-1] + (q1 - q0))
    for k, chunks in fields.items():
        # per-molecule global features stay 2-D (n_molecules, GLOBAL_DIM)
        out[k] = np.stack(chunks, 0) if k == "global" else np.concatenate(chunks, 0)
    out["atom_ptr"] = np.asarray(a_ptr, dtype=np.int64)
    out["bond_ptr"] = np.asarray(b_ptr, dtype=np.int64)
    out["nbr_ptr"] = np.asarray(n_ptr, dtype=np.int64)
    out["path_ptr"] = np.asarray(p_ptr, dtype=np.int64)
    out["pair_ptr"] = np.asarray(q_ptr, dtype=np.int64)
    out["labels"] = np.asarray(cache["labels"], dtype=np.float32)[rows]
    return out
