"""Real graph loading (read-only reuse of the rspl-v0 data layer) + label guard.

The graphs are the frozen ``rspl_data.Graph`` objects (atom field block of 9 OGB
categories, bond block of 3, undirected ``bond_u < bond_v``, adjacency and
all-pairs distance).  Nothing here is modified in the historical round; the
module only imports it.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

import osf_common as C


def _prepare() -> None:
    for path in (str(C.RSPL_CODE), str(C.CRC_CODE), str(C.RSPL_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)


@dataclass
class Real:
    graphs: dict[str, list[Any]]
    row_ids: dict[str, np.ndarray]
    smiles: dict[str, list[str]]
    scaffolds: dict[str, list[str]]
    atom_dims: tuple[int, ...]
    bond_dims: tuple[int, ...]
    store: C.LabelStore
    sha256: str

    def g(self, split: str, local: int):
        return self.graphs[split][local]

    def local_of(self, split: str, row_ids) -> np.ndarray:
        """Map official row ids to cache-local rows (ascending row id)."""
        ids = np.asarray(self.row_ids[split], dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        pos = np.searchsorted(ids[order], np.asarray(row_ids, dtype=np.int64))
        if np.any(pos >= ids.size) or np.any(ids[order][np.clip(pos, 0, ids.size - 1)] != np.asarray(row_ids)):
            raise KeyError("row id outside the loaded split")
        return order[pos]


def load(verify: bool = True, with_scaffolds: bool = True) -> Real:
    _prepare()
    import rspl_data as RD

    data = RD.load_real(verify=verify, with_scaffolds=with_scaffolds)
    if verify and data.sha256 != C.ISOLATED_SHA256:
        raise RuntimeError(f"isolated cache SHA mismatch {data.sha256} != {C.ISOLATED_SHA256}")
    manifest = C.load_split_manifest()
    train_ids = np.asarray(data.row_ids["train"], dtype=np.int64)
    valid_ids = np.asarray(data.row_ids["valid"], dtype=np.int64)
    if not np.array_equal(train_ids, manifest.row_ids):
        raise RuntimeError("train row-id vector drifted from the split manifest")
    store = C.LabelStore(
        train=np.asarray(data.labels["train"], dtype=np.float64),
        valid=np.asarray(data.labels["valid"], dtype=np.float64),
        train_row_ids=train_ids,
        valid_row_ids=valid_ids,
        manifest=manifest,
        log_path=C.ANALYSIS / "label_access.jsonl",
    )
    return Real(
        graphs=data.graphs,
        row_ids={k: np.asarray(v, dtype=np.int64) for k, v in data.row_ids.items()},
        smiles=data.smiles,
        scaffolds=data.scaffolds,
        atom_dims=tuple(int(x) for x in data.atom_dims),
        bond_dims=tuple(int(x) for x in data.bond_dims),
        store=store,
        sha256=data.sha256,
    )
