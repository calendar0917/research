"""Read-only data access for ``hierarchical_structural_function_encoder_v0``.

The complete data layer is inherited from ``structural_encoder_bottleneck_v0``
(which itself inherits ``common_readout_confirmation_v1``):

* the physically isolated Train/Valid cache is the only input file opened by a
  training process;
* :class:`seb_data` verifies the frozen SHA-256 / spec hash / normalisation
  fingerprint / target scaler and rebuilds the LCRC tensors;
* its collate additionally carries ``cache_rows`` and ``split_key``, which the
  HSFE ego engine needs to select the precomputed ego structures.

This wrapper adds no scientific behaviour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import hsfe_common as C

C.prepare_imports()

import seb_data as SD  # noqa: E402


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
    b = SD.load_bundle(verify=verify)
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
    assert_split(split)
    return SD.collate(b, split, rows)


def eval_order(b, split: str):
    assert_split(split)
    return SD.eval_order(b, split)


def gine_batch_from(gine: Mapping[str, Any], rows: Sequence[int]):
    return SD.gine_batch_from(gine, rows)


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
