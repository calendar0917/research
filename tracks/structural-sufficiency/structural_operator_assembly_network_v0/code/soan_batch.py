"""GPU-side batch collation and local-type grouping.

Everything that depends on a molecule is packed from the frozen structural cache
with vectorised index operations.  A batch pads full graphs only to the maximum
true molecule size in that batch; local structures are grouped by their exact
size, so local relation blocks see no padding at all.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))



def _rag_batch(
    counts: torch.Tensor, *, device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For counts [B], return (batch_slot, local_index, total) for all items."""
    total = int(counts.sum().item())
    if total == 0:
        z = torch.zeros(0, dtype=torch.long, device=device)
        return z, z, 0
    p = torch.arange(total, device=device, dtype=torch.long)
    cum = torch.cumsum(counts, 0)
    off = cum - counts
    slot = torch.searchsorted(cum, p, right=True)
    local = p - off[slot]
    return slot, local, total


def _pack_atom(cache: Mapping[str, Any], rows: torch.Tensor, m: int) -> torch.Tensor:
    device = cache["atom_type"].device
    n = cache["n_atoms"][rows]
    slot, local, _total = _rag_batch(n, device=device)
    out = torch.zeros(len(rows) * m, dtype=torch.long, device=device)
    src = cache["atom_ptr"][rows][slot] + local
    dst = slot * m + local
    out[dst] = cache["atom_type"][src].long()
    return out.view(len(rows), m)


def _pack_pair(
    cache: Mapping[str, Any],
    rows: torch.Tensor,
    m: int,
    key: str,
    fill: int,
    dtype,
) -> torch.Tensor:
    device = cache[key].device
    n = cache["n_atoms"][rows]
    counts = n * n
    slot, local, _total = _rag_batch(counts, device=device)
    out = torch.full(
        (len(rows) * m * m,), fill, dtype=dtype, device=device
    )
    if local.numel():
        nb = n[slot]
        row = torch.div(local, nb, rounding_mode="floor")
        col = local - row * nb
        src = cache["pair_ptr"][rows][slot] + local
        dst = slot * (m * m) + row * m + col
        out[dst] = cache[key][src].to(dtype)
    return out.view(len(rows), m, m)


def _rag_instances(cache: Mapping[str, Any], rows: torch.Tensor):
    device = cache["inst_ptr"].device
    counts = cache["inst_ptr"][rows + 1] - cache["inst_ptr"][rows]
    slot, local, total = _rag_batch(counts, device=device)
    ids = cache["inst_ptr"][rows][slot] + local
    return ids, slot, total


def build_local_groups(
    type_ids: torch.Tensor, catalog: Mapping[str, Any]
) -> list[dict]:
    """Group type ids by exact local size; gather their true local content."""
    device = type_ids.device
    sizes = catalog["type_size"][type_ids].to(torch.long)
    groups: list[dict] = []
    for s_t in torch.unique(sizes, sorted=True):
        s = int(s_t.item())
        slots = (sizes == s).nonzero(as_tuple=False).reshape(-1)
        gids = type_ids[slots]
        off = torch.arange(s, dtype=torch.long, device=device)
        aptr = catalog["type_atom_ptr"][gids].to(torch.long)
        atom = catalog["type_atom"][aptr[:, None] + off[None, :]]
        sptr = catalog["type_shell_ptr"][gids].to(torch.long)
        shell = catalog["type_shell"][sptr[:, None] + off[None, :]]
        pptr = catalog["type_pair_ptr"][gids].to(torch.long)
        poff = torch.arange(s * s, dtype=torch.long, device=device)
        bond = catalog["type_bond"][pptr[:, None] + poff[None, :]].reshape(-1, s, s)
        dist = catalog["type_dist"][pptr[:, None] + poff[None, :]].reshape(-1, s, s)
        groups.append(
            {
                "slots": slots,
                "s": s,
                "atom": atom.long(),
                "shell": shell.long(),
                "bond": bond.long(),
                "dist": dist.long(),
            }
        )
    return groups


def type_layout(
    groups: Sequence[Mapping[str, Any]], n_types: int, device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    base = torch.zeros(n_types, dtype=torch.long, device=device)
    stride = torch.zeros(n_types, dtype=torch.long, device=device)
    offset = 0
    for grp in groups:
        slots = grp["slots"]
        s = int(grp["s"])
        base[slots] = offset + torch.arange(
            int(slots.numel()), dtype=torch.long, device=device
        ) * (s * s)
        stride[slots] = s
        offset += int(slots.numel()) * s * s
    return base, stride, offset


def make_batch(
    cache: Mapping[str, Any],
    catalog: Mapping[str, Any],
    rows: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    a_r: torch.Tensor,
    reuse_types: bool = True,
) -> dict:
    device = cache["atom_type"].device
    rows_t = torch.as_tensor(rows, dtype=torch.long, device=device)
    n = cache["n_atoms"][rows_t].to(torch.long)
    m = int(n.max().item())
    atom = _pack_atom(cache, rows_t, m)
    pair_bond = _pack_pair(cache, rows_t, m, "pair_bond", 0, torch.long)
    pair_dist = _pack_pair(cache, rows_t, m, "pair_dist", 10, torch.long)
    pair_cov = _pack_pair(cache, rows_t, m, "pair_cov", 0, torch.float32)
    valid_node = torch.arange(m, device=device).unsqueeze(0) < n.unsqueeze(1)
    pair_valid = valid_node[:, :, None] & valid_node[:, None, :]

    inst_ids, inst_mol_slot, _total_i = _rag_instances(cache, rows_t)
    inst_type = cache["inst_type"][inst_ids].to(torch.long)
    inst_size = cache["inst_size"][inst_ids].to(torch.long)
    inst_node_ptr = cache["inst_node_ptr"][inst_ids].to(torch.long)
    inst_seen = cache["inst_seen_train"][inst_ids]
    inst_root = cache["inst_root"][inst_ids].to(torch.long)

    if reuse_types:
        type_ids, inv = torch.unique(inst_type, sorted=True, return_inverse=True)
        inst_type_slot = inv.to(torch.long)
    else:
        type_ids = inst_type
        inst_type_slot = torch.arange(
            inst_type.numel(), dtype=torch.long, device=device
        )

    groups = build_local_groups(type_ids, catalog)
    base, stride, _n_local_pairs = type_layout(groups, len(type_ids), device)
    unique_size = catalog["type_size"][type_ids].to(torch.long)
    unique_support = catalog["type_support_train"][type_ids].to(torch.long)
    unique_seen = catalog["type_seen_train"][type_ids]

    return {
        "mol": rows_t,
        "n_atoms": n,
        "n_bonds": cache["n_bonds"][rows_t].to(torch.long),
        "atom": atom,
        "pair_bond": pair_bond,
        "pair_dist": pair_dist,
        "pair_cov": pair_cov,
        "valid_node": valid_node,
        "pair_valid": pair_valid,
        "group_counts": cache["group_counts"][rows_t].to(torch.long),
        "a_r": a_r.to(device),
        "local_groups": groups,
        "type_base": base,
        "type_stride": stride,
        "inst_type_slot": inst_type_slot,
        "inst_size": inst_size,
        "inst_node_ptr": inst_node_ptr,
        "inst_nodes": cache["inst_nodes"],
        "inst_mol_slot": inst_mol_slot.to(torch.long),
        "inst_ids": inst_ids,
        "inst_type": inst_type,
        "inst_root": inst_root,
        "inst_seen_train": inst_seen,
        "unique_type": type_ids,
        "unique_size": unique_size,
        "unique_support_train": unique_support,
        "unique_seen_train": unique_seen,
        "n_unique_types": int(type_ids.numel()),
        "n_instances": int(inst_type.numel()),
        "reuse_types": bool(reuse_types),
        "m_max": m,
    }


def batch_metadata(batch: Mapping[str, Any]) -> dict:
    """Cheap, label-free per-batch reuse statistics for the run manifest."""
    ni = int(batch["n_instances"])
    nu = int(batch["n_unique_types"])
    return {
        "n_molecules": int(batch["mol"].numel()),
        "m_max": int(batch["m_max"]),
        "n_instances": ni,
        "n_unique_types": nu,
        "type_reuse_fraction": float(1.0 - nu / max(ni, 1)),
        "mean_local_size": float(batch["inst_size"].float().mean().item())
        if ni
        else 0.0,
    }
