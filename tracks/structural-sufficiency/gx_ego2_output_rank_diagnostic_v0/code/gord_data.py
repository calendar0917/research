"""Flat per-split structures for the frozen root-state experiments.

The inherited bundle (:mod:`crc_data`) is used read-only; this module only
precomputes, per split, the atom -> graph mapping, the per-graph global
descriptor row, the graph sizes, the standardised labels and the official
row ids in the frozen evaluation order (ascending row id).

Batch assembly is a pure index computation on these arrays: no feature is
recomputed, so every arm sees exactly the same molecules, targets and global
descriptors as the inherited round.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

import gord_common as C


@dataclass
class SplitData:
    split: str
    n_graphs: int
    n_atoms: int
    graph_ptr: np.ndarray       # (n_graphs + 1,) atom offsets (cache-local order)
    atom_graph: np.ndarray      # (n_atoms,) graph index of every atom
    global_feat: np.ndarray     # (n_graphs, GLOBAL_DIM) float32
    n_atom: np.ndarray          # (n_graphs,)
    y_std: np.ndarray           # (n_graphs,) float32
    y_raw: np.ndarray           # (n_graphs,) float64
    row_ids: np.ndarray         # (n_graphs,) int64
    eval_rows: np.ndarray       # (n_graphs,) cache-local rows in ascending row id

    def batch_indices(self, rows: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Atom indices and atom->graph map for a list of cache-local rows."""
        rows = np.asarray(rows, dtype=np.int64)
        starts = self.graph_ptr[rows]
        counts = self.n_atom[rows]
        total = int(counts.sum())
        if total:
            cum = np.cumsum(counts) - counts
            atom_idx = np.repeat(starts, counts) + np.arange(total, dtype=np.int64) - np.repeat(cum, counts)
        else:  # pragma: no cover - no empty graphs exist in MolLipo
            atom_idx = np.zeros(0, dtype=np.int64)
        atom_batch = np.repeat(np.arange(rows.size, dtype=np.int64), counts)
        return atom_idx, atom_batch

    def batch(self, rows: Sequence[int]) -> dict[str, Any]:
        rows = np.asarray(rows, dtype=np.int64)
        atom_idx, atom_batch = self.batch_indices(rows)
        return {
            "rows": rows,
            "atom_idx": atom_idx,
            "atom_batch": atom_batch,
            "global": self.global_feat[rows],
            "n_graphs": int(rows.size),
            "n_atoms": int(atom_idx.size),
        }


def load_bundle(*, verify: bool = True):
    """The inherited isolated Train/Valid bundle with its frozen identity."""
    if C.sha256_file(C.ISOLATED_CACHE) != C.EXPECTED_ISOLATED_SHA256:
        raise RuntimeError("isolated Train/Valid cache SHA-256 mismatch")
    b = C.CRD.load_bundle(verify=verify)
    if b.extra["isolated_cache_sha256"] != C.EXPECTED_ISOLATED_SHA256:
        raise RuntimeError("bundle reports a different isolated cache digest")
    if abs(float(b.scaler["mean"]) - C.SCALER_MEAN) > 1e-12:
        raise RuntimeError("inherited target scaler mean drifted")
    if abs(float(b.scaler["std"]) - C.SCALER_STD) > 1e-12:
        raise RuntimeError("inherited target scaler std drifted")
    if b.extra["norm_fingerprint"] != C.NORM_FINGERPRINT or b.extra["spec_hash"] != C.SPEC_HASH:
        raise RuntimeError("inherited spec/normalisation identity drifted")
    if tuple(b.row_ids) != C.SPLITS:
        raise RuntimeError("unexpected split set")
    return b


def split_arrays(b, split: str) -> SplitData:
    """Flat arrays of one split (order == cache-local row order)."""
    C.SD.assert_split(split)
    cache = b.caches[split]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    n = int(cache["n_molecules"])
    if n != C.EXPECTED_SPLIT_SIZES[split]:
        raise RuntimeError(f"{split} rows {n} != {C.EXPECTED_SPLIT_SIZES[split]}")
    n_atom = (atom_ptr[1:] - atom_ptr[:-1]).astype(np.int64)
    atom_graph = np.repeat(np.arange(n, dtype=np.int64), n_atom)
    row_ids = np.asarray(b.row_ids[split], dtype=np.int64)
    order = np.argsort(row_ids, kind="stable")
    return SplitData(
        split=split,
        n_graphs=n,
        n_atoms=int(atom_ptr[-1]),
        graph_ptr=atom_ptr,
        atom_graph=atom_graph,
        global_feat=np.asarray(cache["global"], dtype=np.float32),
        n_atom=n_atom,
        y_std=np.asarray(b.y_std[split], dtype=np.float32),
        y_raw=np.asarray(b.targets_raw[split], dtype=np.float64),
        row_ids=row_ids,
        eval_rows=order.astype(np.int64),
    )


def identity_report(b) -> dict[str, Any]:
    """Data identity of both splits (no Test key, frozen hash, frozen scaler)."""
    out: dict[str, Any] = {
        "dataset": b.dataset,
        "splits": list(C.SPLITS),
        "isolated_cache": str(C.ISOLATED_CACHE.relative_to(C.REPO)),
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
        "expected_isolated_sha256": C.EXPECTED_ISOLATED_SHA256,
        "sha256_matches": b.extra["isolated_cache_sha256"] == C.EXPECTED_ISOLATED_SHA256,
        "split_sizes": {split: int(b.caches[split]["n_molecules"]) for split in C.SPLITS},
        "expected_split_sizes": dict(C.EXPECTED_SPLIT_SIZES),
        "row_id_sha256": {split: C.sha256_array(b.row_ids[split]) for split in C.SPLITS},
        "label_sha256": {split: C.sha256_array(np.asarray(b.targets_raw[split])) for split in C.SPLITS},
        "scaler": {k: b.scaler[k] for k in sorted(b.scaler)},
        "expected_scaler": {"mean": C.SCALER_MEAN, "std": C.SCALER_STD},
        "spec_hash": b.extra["spec_hash"],
        "norm_fingerprint": b.extra["norm_fingerprint"],
        "test_accessed": False,
    }
    return out
