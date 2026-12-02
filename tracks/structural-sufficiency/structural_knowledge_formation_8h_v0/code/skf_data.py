"""ZINC data layer (read-only reuse of the frozen LCRC-v1 cache + collate)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

import skf_common as S

LD = S.LD


def load_split(split: str) -> dict:
    if split not in S.SPLITS:
        raise PermissionError(f"split {split!r} outside frozen set {S.SPLITS}")
    return LD.load_cache(split)


def load_norm() -> dict:
    return LD.load_norm()


def atom_ranges(atom_ptr, rows):
    rows = np.asarray(rows, dtype=np.int64)
    starts = np.asarray(atom_ptr)[rows].astype(np.int64)
    ends = np.asarray(atom_ptr)[rows + 1].astype(np.int64)
    counts = ends - starts
    idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(starts, ends)]) \
        if len(rows) else np.zeros(0, dtype=np.int64)
    return idx, counts


def collate(cache: Mapping[str, Any], rows: Sequence[int], group_per_atom=None) -> dict:
    """Frozen ``lc_data.collate`` plus an optional per-atom structure group id."""
    batch = LD.collate(cache, rows)
    if group_per_atom is not None:
        atom_idx, _counts = atom_ranges(cache["atom_ptr"], rows)
        batch["atom_group"] = torch.from_numpy(
            np.asarray(group_per_atom)[atom_idx].astype(np.int64)
        )
    return batch


def to_device(batch: Mapping[str, Any], device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


def y_of(cache: Mapping[str, Any], rows) -> np.ndarray:
    return np.asarray(cache["labels"], dtype=np.float64)[np.asarray(rows, dtype=np.int64)]


def register_loader(*args, **kwargs):  # pragma: no cover - compatibility shim
    raise NotImplementedError
