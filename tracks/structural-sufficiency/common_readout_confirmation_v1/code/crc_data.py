"""Physically isolated Train/Valid data layer for the confirmation round.

The training process reads exactly one input file, :data:`crc_common.ISOLATED_CACHE`
(``data/mollipo_train_valid_v1.npz``), which contains only the Official Train
(3360) and Official Valid (420) rows:

* the frozen ``lipo_v1`` raw attribute rows for those molecules (atoms, bonds,
  smiles, components) -- the graphs and the LCRC caches are rebuilt from them
  deterministically by the same frozen upstream code;
* the official graph-cache columns for those molecules (atom/bond categories,
  degree, min-ring);
* the permitted target values only (3360 + 420 floats);
* the split index vectors and row ids.

There is no Test row, no Test target and no full-dataset label array in the
file.  The prepare step (``crc_prepare.py``) is the only place that opens the
frozen public caches, and it indexes permitted rows only; its access pattern is
recorded in ``analysis/prepare.json``.

Every loaded array is checked against a structural digest frozen at prepare
time, so a silent pipeline drift cannot pass as "the same data".
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import crc_common as C

_IMPORTS_READY = False


def prepare_imports() -> None:
    global _IMPORTS_READY
    if _IMPORTS_READY:
        return
    for path in (str(C.RC_CODE), str(C.GR_CODE), str(C.SQL_CODE), str(C.PREP_CODE), str(C.DISSECT_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)
    _IMPORTS_READY = True


def modules() -> dict[str, Any]:
    prepare_imports()
    import adapters
    import cr_common
    import cr_models
    import feature_spec
    import lcrc_data
    import sq_lcrc

    return {
        "adapters": adapters,
        "cr_common": cr_common,
        "cr_models": cr_models,
        "feature_spec": feature_spec,
        "lcrc_data": lcrc_data,
        "sq_lcrc": sq_lcrc,
    }


def assert_split(split: str) -> str:
    if split not in C.SPLITS:
        raise PermissionError(
            f"split {split!r} is outside this round's frozen split set {C.SPLITS} "
            "(Official Test is never accessed)"
        )
    return split


# ---------------------------------------------------------------------------
# isolated raw rows (same schema as ``sq_data.lipo_raw_row``)
# ---------------------------------------------------------------------------

RAW_ARRAY_KEYS = (
    "atom_ptr", "edge_ptr", "atom_class", "atom_charge", "atom_h",
    "edge_u", "edge_v", "edge_class", "edge_stereo", "n_components", "smiles",
)


def raw_row(raw: Mapping[str, Any], local_row: int, global_row_id: int) -> dict[str, Any]:
    """One row of the isolated raw block (the frozen ``lipo_raw_row`` schema)."""
    ap = np.asarray(raw["atom_ptr"], dtype=np.int64)
    ep = np.asarray(raw["edge_ptr"], dtype=np.int64)
    row = int(local_row)
    a0, a1 = int(ap[row]), int(ap[row + 1])
    e0, e1 = int(ep[row]), int(ep[row + 1])
    return {
        "smiles": str(raw["smiles"][row]),
        "atom_class": np.asarray(raw["atom_class"])[a0:a1].astype(np.int64),
        "atom_charge": np.asarray(raw["atom_charge"])[a0:a1].astype(np.int64),
        "atom_h": np.asarray(raw["atom_h"])[a0:a1].astype(np.int64),
        "edge_index": np.stack(
            [np.asarray(raw["edge_u"])[e0:e1].astype(np.int64),
             np.asarray(raw["edge_v"])[e0:e1].astype(np.int64)]
        ),
        "edge_class": np.asarray(raw["edge_class"])[e0:e1].astype(np.int64),
        "edge_stereo": np.asarray(raw["edge_stereo"])[e0:e1].astype(np.int64),
        "n_components": int(np.asarray(raw["n_components"])[row]),
        # carried only for identity checks; never fed to a model
        "_global_row_id": int(global_row_id),
    }


def node_counts(ptr: np.ndarray, ids: Sequence[int]) -> np.ndarray:
    ptr = np.asarray(ptr, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    return ptr[ids + 1] - ptr[ids]


def raw_block(row_ids: Sequence[int], source: Mapping[str, Any], atom_ptr: np.ndarray,
              edge_ptr: np.ndarray) -> dict[str, Any]:
    """Restrict a *whole-column* raw block to the permitted rows."""
    ids = np.asarray(row_ids, dtype=np.int64)
    atom_idx = np.concatenate([np.arange(int(atom_ptr[g]), int(atom_ptr[g + 1])) for g in ids.tolist()])
    edge_idx = np.concatenate([np.arange(int(edge_ptr[g]), int(edge_ptr[g + 1])) for g in ids.tolist()])
    counts_a = node_counts(atom_ptr, ids)
    counts_e = node_counts(edge_ptr, ids)
    # the frozen raw cache stores molecule-local edge endpoints (unchanged)
    u = np.asarray(source["edge_u"])[edge_idx].astype(np.int64)
    v = np.asarray(source["edge_v"])[edge_idx].astype(np.int64)
    return {
        "atom_ptr": np.concatenate([[0], np.cumsum(counts_a)]).astype(np.int64),
        "edge_ptr": np.concatenate([[0], np.cumsum(counts_e)]).astype(np.int64),
        "atom_class": np.asarray(source["atom_class"])[atom_idx].astype(np.uint8),
        "atom_charge": np.asarray(source["atom_charge"])[atom_idx].astype(np.uint8),
        "atom_h": np.asarray(source["atom_h"])[atom_idx].astype(np.uint8),
        "edge_u": u.astype(np.int32),
        "edge_v": v.astype(np.int32),
        "edge_class": np.asarray(source["edge_class"])[edge_idx].astype(np.uint8),
        "edge_stereo": np.asarray(source["edge_stereo"])[edge_idx].astype(np.uint8),
        "n_components": np.asarray(source["n_components"])[ids].astype(np.int16),
        "smiles": np.asarray(source["smiles"])[ids].astype("<U267"),
    }


def gine_block(row_ids: Sequence[int], source: Mapping[str, Any]) -> dict[str, Any]:
    """Restrict the official graph cache tensors to permitted rows (0-based)."""
    ids = np.asarray(row_ids, dtype=np.int64)
    node_ptr = np.asarray(source["node_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(source["bond_ptr"], dtype=np.int64)
    node_idx = np.concatenate([np.arange(int(node_ptr[g]), int(node_ptr[g + 1])) for g in ids.tolist()])
    bond_idx = np.concatenate([np.arange(int(bond_ptr[g]), int(bond_ptr[g + 1])) for g in ids.tolist()])
    counts_n = node_counts(node_ptr, ids)
    counts_b = node_counts(bond_ptr, ids)
    # the frozen graph cache stores molecule-local bond endpoints (unchanged)
    bu = np.asarray(source["bond_u"])[bond_idx].astype(np.int64)
    bv = np.asarray(source["bond_v"])[bond_idx].astype(np.int64)
    return {
        "node_ptr": np.concatenate([[0], np.cumsum(counts_n)]).astype(np.int64),
        "bond_ptr": np.concatenate([[0], np.cumsum(counts_b)]).astype(np.int64),
        "atom_feat": np.asarray(source["atom_feat"])[node_idx].astype(np.uint8),
        "degree": np.asarray(source["degree"])[node_idx].astype(np.uint8),
        "min_ring": np.asarray(source["min_ring"])[node_idx].astype(np.uint8),
        "bond_u": bu.astype(np.int32),
        "bond_v": bv.astype(np.int32),
        "bond_feat": np.asarray(source["bond_feat"])[bond_idx].astype(np.uint8),
    }


# ---------------------------------------------------------------------------
# structural digests
# ---------------------------------------------------------------------------

LCRC_DIGEST_KEYS = (
    "atom_ptr", "bond_ptr", "nbr_ptr", "path_ptr", "atom_feat", "atom_type", "atom_scalar",
    "bond_feat", "bond_type", "bond_index", "nbr_code", "path_cat", "path_end63", "path_end",
    "path_closure", "global", "n_components", "n_junctions", "n_ring_systems",
)
GINE_DIGEST_KEYS = ("node_ptr", "bond_ptr", "atom_feat", "degree", "min_ring", "bond_u", "bond_v", "bond_feat")


def digest_arrays(arrays: Mapping[str, Any], keys: Sequence[str]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for key in keys:
        value = np.ascontiguousarray(np.asarray(arrays[key]))
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


class Bundle:
    def __init__(self, **payload: Any) -> None:
        self.__dict__.update(payload)

    @property
    def split_sizes(self) -> dict[str, int]:
        return {split: int(self.caches[split]["n_molecules"]) for split in C.SPLITS}

    def row_ids_sorted(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        assert_split(split)
        ids = np.asarray(self.row_ids[split], dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        return order, ids[order]


_BUNDLE: dict[str, Bundle] = {}


def _raw_block_from_npz(handle, split: str) -> dict[str, Any]:
    return {key: np.asarray(handle[f"raw_{split}_{key}"]) for key in RAW_ARRAY_KEYS}


def _gine_block_from_npz(handle, split: str) -> dict[str, Any]:
    return {key: np.asarray(handle[f"gine_{split}_{key}"]) for key in GINE_DIGEST_KEYS}


def load_bundle(path: Path | str | None = None, *, verify: bool = True) -> Bundle:
    path = Path(path or C.ISOLATED_CACHE)
    key = str(path)
    if key in _BUNDLE:
        return _BUNDLE[key]
    if not path.is_file():
        raise FileNotFoundError(f"isolated Train/Valid cache missing: {path} (run crc_prepare.py)")
    actual = C.sha256_file(path)
    if verify and C.EXPECTED_ISOLATED_SHA256.startswith("__"):
        raise RuntimeError("EXPECTED_ISOLATED_SHA256 is not frozen yet (run crc_prepare.py and commit)")
    if verify and actual != C.EXPECTED_ISOLATED_SHA256:
        raise RuntimeError(f"isolated cache SHA-256 mismatch: {actual} != {C.EXPECTED_ISOLATED_SHA256}")
    t0 = time.perf_counter()
    with np.load(path, allow_pickle=False) as handle:
        keys = set(handle.files)
        if any("test" in name.lower() for name in keys):
            raise RuntimeError(f"isolated cache contains a Test-like key: {sorted(k for k in keys if 'test' in k.lower())}")
        splits = [str(x) for x in handle["split_names"].tolist()]
        if tuple(splits) != C.SPLITS:
            raise RuntimeError(f"isolated cache splits {splits} != {C.SPLITS}")
        sizes = {split: int(np.asarray(handle[f"n_{split}"])[0]) if f"n_{split}" in keys
                 else int(np.asarray(handle[f"row_ids_{split}"]).size) for split in C.SPLITS}
        if sizes != C.EXPECTED_SPLIT_SIZES:
            raise RuntimeError(f"isolated cache split sizes {sizes} != {C.EXPECTED_SPLIT_SIZES}")
        row_ids = {split: np.asarray(handle[f"row_ids_{split}"], dtype=np.int64) for split in C.SPLITS}
        labels = {split: np.asarray(handle[f"labels_{split}"], dtype=np.float32) for split in C.SPLITS}
        raw = {split: _raw_block_from_npz(handle, split) for split in C.SPLITS}
        gine = {split: _gine_block_from_npz(handle, split) for split in C.SPLITS}
        meta = {
            "format": str(handle["format"]),
            "dataset": str(handle["dataset"]),
            "source_graph_sha256": str(handle["source_graph_sha256"]),
            "source_lipo_sha256": str(handle["source_lipo_sha256"]),
            "digest_lcrc": {split: str(handle[f"digest_lcrc_{split}"]) for split in C.SPLITS},
            "digest_gine": {split: str(handle[f"digest_gine_{split}"]) for split in C.SPLITS},
            "label_sha256": {split: str(handle[f"label_sha256_{split}"]) for split in C.SPLITS},
            "row_id_sha256": {split: str(handle[f"row_id_sha256_{split}"]) for split in C.SPLITS},
            "sha256": actual,
            "path": str(path.relative_to(C.REPO)) if path.is_absolute() and C.REPO in path.parents else str(path),
        }
    mods = modules()
    spec = mods["sq_lcrc"].load_spec()
    if mods["sq_lcrc"].spec_hash() != C.SPEC_HASH:
        raise RuntimeError("feature spec file hash drifted from the frozen value")
    caches: dict[str, Any] = {}
    for split in C.SPLITS:
        graphs = []
        for local, gid in enumerate(row_ids[split].tolist()):
            graphs.append(mods["adapters"].lipo_row_to_graph(raw_row(raw[split], local, gid), int(gid), spec))
        caches[split] = mods["lcrc_data"].build_cache(graphs, spec, split=split)
        if digest_arrays(caches[split], LCRC_DIGEST_KEYS) != meta["digest_lcrc"][split]:
            raise RuntimeError(f"LCRC cache digest mismatch for {split}: pipeline drift")
        if digest_arrays(gine[split], GINE_DIGEST_KEYS) != meta["digest_gine"][split]:
            raise RuntimeError(f"GINE block digest mismatch for {split}")
    norm = mods["lcrc_data"].fit_norm(caches["train"], spec, source="official-train")
    if mods["lcrc_data"].norm_fingerprint(norm) != C.NORM_FINGERPRINT:
        raise RuntimeError("Train-only normalisation fingerprint drifted from the frozen value")
    scaler = mods["cr_common"].target_scaler(labels["train"])
    if abs(scaler["mean"] - C.SCALER_MEAN) > 1e-12 or abs(scaler["std"] - C.SCALER_STD) > 1e-12:
        raise RuntimeError(f"Train-only target scaler drifted: {scaler['mean']} / {scaler['std']}")
    targets_raw = {split: labels[split].astype(np.float64) for split in C.SPLITS}
    y_std = {split: (targets_raw[split] - scaler["mean"]) / scaler["std"] for split in C.SPLITS}
    n_atoms = {
        split: (np.asarray(caches[split]["atom_ptr"])[1:] - np.asarray(caches[split]["atom_ptr"])[:-1]).astype(np.int64)
        for split in C.SPLITS
    }
    smiles = {split: [str(s) for s in caches[split]["smiles"]] for split in C.SPLITS}
    bundle = Bundle(
        dataset=C.DATASET,
        spec=spec,
        norm=norm,
        caches=caches,
        gine=gine,
        raw=raw,
        row_ids=row_ids,
        targets_raw=targets_raw,
        scaler=scaler,
        y_std=y_std,
        n_atoms=n_atoms,
        smiles=smiles,
        collate=mods["lcrc_data"].collate,
        meta=meta,
        build_seconds=float(time.perf_counter() - t0),
        extra={
            "spec_hash": mods["sq_lcrc"].spec_hash(),
            "spec_name": str(spec.name),
            "norm_fingerprint": mods["lcrc_data"].norm_fingerprint(norm),
            "isolated_cache_sha256": actual,
        },
    )
    _BUNDLE[key] = bundle
    return bundle


def bundle() -> Bundle:
    return load_bundle()


def invalidate() -> None:
    _BUNDLE.clear()


# ---------------------------------------------------------------------------
# official graph tensors of the isolated block (same construction as history)
# ---------------------------------------------------------------------------


def gine_batch_from(gine: Mapping[str, Any], rows: Sequence[int]) -> dict[str, Any]:
    """Official graph tensors for an explicit GINE block (synthetic tests too)."""
    import torch

    rows = np.asarray(rows, dtype=np.int64)
    node_ptr = np.asarray(gine["node_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(gine["bond_ptr"], dtype=np.int64)
    x_parts, deg_parts, ring_parts, eidx_parts, ecat_parts = [], [], [], [], []
    counts: list[int] = []
    node_off = 0
    for gid in rows.tolist():
        a0, a1 = int(node_ptr[gid]), int(node_ptr[gid + 1])
        b0, b1 = int(bond_ptr[gid]), int(bond_ptr[gid + 1])
        n = a1 - a0
        counts.append(n)
        x_parts.append(np.asarray(gine["atom_feat"])[a0:a1])
        deg_parts.append(np.asarray(gine["degree"])[a0:a1])
        ring_parts.append(np.asarray(gine["min_ring"])[a0:a1])
        bu = np.asarray(gine["bond_u"])[b0:b1]
        bv = np.asarray(gine["bond_v"])[b0:b1]
        bf = np.asarray(gine["bond_feat"])[b0:b1]
        eidx_parts.append(
            np.concatenate([np.stack([bu + node_off, bv + node_off]),
                            np.stack([bv + node_off, bu + node_off])], axis=1)
        )
        ecat_parts.append(np.concatenate([bf, bf], axis=0))
        node_off += n
    x_cat = np.concatenate(x_parts, axis=0) if x_parts else np.zeros((0, 9), np.uint8)
    deg = np.concatenate(deg_parts) if deg_parts else np.zeros(0, np.uint8)
    ring = np.concatenate(ring_parts) if ring_parts else np.zeros(0, np.uint8)
    edge_index = np.concatenate(eidx_parts, axis=1) if eidx_parts else np.zeros((2, 0), np.int64)
    edge_cat = np.concatenate(ecat_parts, axis=0) if ecat_parts else np.zeros((0, 3), np.uint8)
    atom_batch = np.repeat(np.arange(len(counts), dtype=np.int64), np.asarray(counts, dtype=np.int64))
    return {
        "x_cat": torch.as_tensor(x_cat, dtype=torch.long),
        "deg": torch.as_tensor(deg, dtype=torch.long),
        "ring": torch.as_tensor(ring, dtype=torch.long),
        "edge_index": torch.as_tensor(edge_index, dtype=torch.long),
        "edge_cat": torch.as_tensor(edge_cat, dtype=torch.long),
        "gine_batch": torch.as_tensor(atom_batch, dtype=torch.long),
        "gine_n_atoms": torch.as_tensor(np.asarray(counts, dtype=np.int64), dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# collate / evaluation order
# ---------------------------------------------------------------------------


def gine_batch(b: Bundle, split: str, rows: Sequence[int]) -> dict[str, Any]:
    assert_split(split)
    return gine_batch_from(b.gine[split], rows)


# ---------------------------------------------------------------------------
# collate / evaluation order
# ---------------------------------------------------------------------------


def collate_with(cache: Mapping[str, Any], gine: Mapping[str, Any], rows: Sequence[int]) -> dict[str, Any]:
    """LCRC tensors + official graph tensors for the *same* molecules."""
    mods = modules()
    out = mods["lcrc_data"].collate(cache, rows)
    out.update(gine_batch_from(gine, rows))
    out["n_graphs"] = int(len(rows))
    return out


def collate(b: Bundle, split: str, rows: Sequence[int]) -> dict[str, Any]:
    assert_split(split)
    return collate_with(b.caches[split], b.gine[split], rows)


def eval_order(b: Bundle, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cache-local order, official row ids, raw targets) in ascending row_id."""
    assert_split(split)
    order, row_ids = b.row_ids_sorted(split)
    return order, row_ids, b.targets_raw[split][order]
