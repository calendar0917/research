"""Read-only data access for ``structural_encoder_bottleneck_v0``.

The whole data layer is inherited from ``common_readout_confirmation_v1``:
:mod:`crc_data` loads the physically isolated Train/Valid cache, verifies the
frozen SHA-256 / spec hash / normalisation fingerprint / target scaler and
rebuilds the LCRC and official-graph tensors with the frozen upstream code.

This module adds exactly two non-scientific things to the inherited collate:

* ``cache_rows`` -- the cache-local row indices of the batch (needed to pick the
  precomputed radius-2 ego structure of each molecule);
* ``split_key`` -- 0 for Train / 1 for Valid (never any other split).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import seb_common as C

C.prepare_imports()

import crc_data as CRD  # noqa: E402


def assert_split(split: str) -> str:
    if split not in C.SPLITS:
        raise PermissionError(
            f"split {split!r} is outside this round's frozen split set {C.SPLITS} "
            "(Official Test is never accessed)"
        )
    return split


def load_bundle(*, verify: bool = True):
    """The inherited bundle, with this round's own identity assertions."""
    if C.sha256_file(C.ISOLATED_CACHE) != C.EXPECTED_ISOLATED_SHA256:
        raise RuntimeError("isolated Train/Valid cache SHA-256 mismatch")
    b = CRD.load_bundle(verify=verify)
    if b.extra["isolated_cache_sha256"] != C.EXPECTED_ISOLATED_SHA256:
        raise RuntimeError("bundle reports a different isolated cache digest")
    if abs(float(b.scaler["mean"]) - C.SCALER_MEAN) > 1e-12:
        raise RuntimeError("inherited target scaler mean drifted")
    if abs(float(b.scaler["std"]) - C.SCALER_STD) > 1e-12:
        raise RuntimeError("inherited target scaler std drifted")
    if b.extra["norm_fingerprint"] != C.NORM_FINGERPRINT or b.extra["spec_hash"] != C.SPEC_HASH:
        raise RuntimeError("inherited spec/normalisation identity drifted")
    return b


def collate(b, split: str, rows: Sequence[int]) -> dict[str, Any]:
    """Inherited collate plus the two bookkeeping keys this round needs."""
    assert_split(split)
    rows = np.asarray(rows, dtype=np.int64)
    out = CRD.collate(b, split, rows)
    out["cache_rows"] = _torch_tensor(rows)
    out["split_key"] = int(0 if split == "train" else 1)
    return out


def _torch_tensor(array: np.ndarray):
    import torch

    return torch.as_tensor(np.ascontiguousarray(np.asarray(array)), dtype=torch.long)


def eval_order(b, split: str):
    assert_split(split)
    return CRD.eval_order(b, split)


def gine_batch_from(gine: Mapping[str, Any], rows: Sequence[int]):
    return CRD.gine_batch_from(gine, rows)


def isolated_cache_manifest() -> dict[str, Any]:
    path = Path(C.ISOLATED_CACHE)
    with np.load(path, allow_pickle=False) as handle:
        keys = sorted(handle.files)
        sizes = {
            "train": int(np.asarray(handle["row_ids_train"]).size),
            "valid": int(np.asarray(handle["row_ids_valid"]).size),
        }
    return {
        "path": str(path.relative_to(C.REPO)),
        "sha256": C.sha256_file(path),
        "expected_sha256": C.EXPECTED_ISOLATED_SHA256,
        "sha256_matches": C.sha256_file(path) == C.EXPECTED_ISOLATED_SHA256,
        "splits": list(C.SPLITS),
        "split_sizes": sizes,
        "test_like_keys": [k for k in keys if "test" in k.lower()],
        "contains_test_rows": bool([k for k in keys if "test" in k.lower()]),
        "n_members": len(keys),
    }
