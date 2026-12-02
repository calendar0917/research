"""Train/Valid-only data layer for the common-readout bottleneck round.

The historical bundle builder (``cr_data.build_bundle``) materialises all three
official splits, including the Test target vector.  This round is forbidden from
touching Official Test, so the builder below is the *same* code path restricted
to the two splits that exist for this round:

* the frozen graph/lipo-raw files are still verified by real file bytes SHA-256;
* only Train/Valid molecules are converted to ``lipo_v1`` graphs and caches;
* the target scaler is fitted on the Train rows only (identical formula);
* the global-42 normalisation is the original LCRC Train-only ``fit_norm``.

:func:`assert_split` is the hard guard: any request for a split other than
``train``/``valid`` raises immediately, so no code path can build a Test batch.
"""

from __future__ import annotations

import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

import cbr_common as C

#: local split name -> key in the frozen official cache
C_SPLIT_FILE = {"train": "train_idx", "valid": "valid_idx"}

_PATHS_READY = False


def prepare_imports() -> None:
    global _PATHS_READY
    if _PATHS_READY:
        return
    for path in (str(C.RC_CODE), str(C.GR_CODE), str(C.SQL_CODE), str(C.PREP_CODE), str(C.DISSECT_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)
    _PATHS_READY = True


def modules() -> dict[str, Any]:
    prepare_imports()
    import adapters
    import cr_common
    import cr_data
    import cr_models
    import feature_spec
    import lcrc_data
    import sq_data
    import sq_lcrc

    return {
        "adapters": adapters,
        "cr_common": cr_common,
        "cr_data": cr_data,
        "cr_models": cr_models,
        "feature_spec": feature_spec,
        "lcrc_data": lcrc_data,
        "sq_data": sq_data,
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
# bundle (Train + Valid only)
# ---------------------------------------------------------------------------


class Bundle:
    """The minimal bundle every arm of this round needs."""

    def __init__(self, **payload: Any) -> None:
        self.__dict__.update(payload)

    @property
    def split_sizes(self) -> dict[str, int]:
        return {split: int(self.caches[split]["n_molecules"]) for split in C.SPLITS}

    def row_ids_sorted(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        assert_split(split)
        ids = np.asarray(self.global_row_ids[split], dtype=np.int64)
        order = np.argsort(ids, kind="stable")
        return order, ids[order]


_BUNDLE_CACHE: dict[str, Bundle] = {}


def build_bundle(dataset: str = C.DATASET, *, verify: bool = True) -> Bundle:
    if dataset in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[dataset]
    mods = modules()
    cr_data = mods["cr_data"]
    sq_data = mods["sq_data"]
    frozen = cr_data.verify_frozen_files(dataset) if verify else {"skipped": True}
    payload = cr_data.load_payload(dataset)
    lipo_raw = sq_data.load_lipo_raw(dataset)
    if [str(s) for s in lipo_raw["smiles"]] != [str(s) for s in payload["smiles"]]:
        raise RuntimeError(f"{dataset}: lipo raw smiles do not match the graph cache smiles")
    spec = mods["sq_lcrc"].load_spec()
    # Official index vectors: only the two splits this round is allowed to use.
    row_ids = {split: np.asarray(payload[C_SPLIT_FILE[split]], dtype=np.int64) for split in C.SPLITS}
    needed = np.unique(np.concatenate([row_ids["train"], row_ids["valid"]])).astype(np.int64)
    t0 = time.perf_counter()
    graphs: dict[int, Any] = {}
    for row in needed.tolist():
        graphs[int(row)] = mods["adapters"].lipo_row_to_graph(sq_data.lipo_raw_row(lipo_raw, int(row)), int(row), spec)
    build_seconds = time.perf_counter() - t0
    caches = {
        split: mods["lcrc_data"].build_cache([graphs[int(i)] for i in row_ids[split]], spec, split=split)
        for split in C.SPLITS
    }
    norm = mods["lcrc_data"].fit_norm(caches["train"], spec, source="official-train")
    scaler = mods["cr_common"].target_scaler(payload["labels"][row_ids["train"]])
    targets = {split: np.asarray(payload["labels"][row_ids[split]], dtype=np.float64) for split in C.SPLITS}
    y_std = {split: (targets[split] - scaler["mean"]) / scaler["std"] for split in C.SPLITS}
    n_atoms = {
        split: (np.asarray(caches[split]["atom_ptr"])[1:] - np.asarray(caches[split]["atom_ptr"])[:-1]).astype(np.int64)
        for split in C.SPLITS
    }
    smiles = {split: [str(s) for s in caches[split]["smiles"]] for split in C.SPLITS}
    bundle = Bundle(
        dataset=dataset,
        payload=payload,
        lipo_raw=lipo_raw,
        spec=spec,
        norm=norm,
        caches=caches,
        global_row_ids=row_ids,
        targets_raw=targets,
        scaler=scaler,
        y_std=y_std,
        n_atoms=n_atoms,
        smiles=smiles,
        collate=mods["lcrc_data"].collate,
        graph_build_seconds=float(build_seconds),
        frozen_files=frozen,
        extra={
            "spec_hash": mods["sq_lcrc"].spec_hash(),
            "spec_name": str(spec.name),
            "norm_fingerprint": mods["lcrc_data"].norm_fingerprint(norm),
        },
    )
    _BUNDLE_CACHE[dataset] = bundle
    return bundle


def bundle(dataset: str = C.DATASET, *, verify: bool = True) -> Bundle:
    return build_bundle(dataset, verify=verify)


# ---------------------------------------------------------------------------
# official OGB graph tensors (Train/Valid rows only)
# ---------------------------------------------------------------------------


class GineView:
    """Per-graph official tensors for the two allowed splits.

    Same tensor construction as ``gr_data.GineCache.batch`` (verified tensor by
    tensor in the checks); the Test row ids are not even copied into the view.
    """

    def __init__(self, payload: Mapping[str, Any], global_row_ids: Mapping[str, np.ndarray]) -> None:
        self.node_ptr = np.asarray(payload["node_ptr"], dtype=np.int64)
        self.bond_ptr = np.asarray(payload["bond_ptr"], dtype=np.int64)
        self.atom_feat = np.asarray(payload["atom_feat"], dtype=np.int64)
        self.degree = np.asarray(payload["degree"], dtype=np.int64)
        self.min_ring = np.asarray(payload["min_ring"], dtype=np.int64)
        self.bond_u = np.asarray(payload["bond_u"], dtype=np.int64)
        self.bond_v = np.asarray(payload["bond_v"], dtype=np.int64)
        self.bond_feat = np.asarray(payload["bond_feat"], dtype=np.int64)
        self.row_ids = {split: np.asarray(global_row_ids[split], dtype=np.int64) for split in C.SPLITS}

    def category_counts(self) -> dict[str, int]:
        """Vocabulary sizes over the allowed rows only (used only by G0 probes)."""
        atom = np.concatenate([self.atom_feat[self._atoms(s)] for s in C.SPLITS], axis=0)
        bond = np.concatenate([self.bond_feat[self._bonds(s)] for s in C.SPLITS], axis=0)
        degree = np.concatenate([self.degree[self._atoms(s)] for s in C.SPLITS])
        ring = np.concatenate([self.min_ring[self._atoms(s)] for s in C.SPLITS])
        counts = {f"atom_{j}": int(atom[:, j].max()) + 1 for j in range(self.atom_feat.shape[1])}
        counts.update({f"bond_{j}": int(bond[:, j].max()) + 1 for j in range(self.bond_feat.shape[1])})
        counts["degree"] = int(degree.max()) + 1
        counts["ring"] = int(ring.max()) + 1
        return counts

    def _atoms(self, split: str) -> np.ndarray:
        ids = self.row_ids[assert_split(split)]
        parts = [np.arange(int(self.node_ptr[g]), int(self.node_ptr[g + 1])) for g in ids.tolist()]
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)

    def _bonds(self, split: str) -> np.ndarray:
        ids = self.row_ids[assert_split(split)]
        parts = [np.arange(int(self.bond_ptr[g]), int(self.bond_ptr[g + 1])) for g in ids.tolist()]
        return np.concatenate(parts) if parts else np.zeros(0, np.int64)

    def batch(self, split: str, rows: Sequence[int]):
        import torch

        assert_split(split)
        rows = np.asarray(rows, dtype=np.int64)
        gids = self.row_ids[split][rows]
        x_parts, deg_parts, ring_parts, eidx_parts, ecat_parts = [], [], [], [], []
        counts: list[int] = []
        node_off = 0
        for gid in gids.tolist():
            a0, a1 = int(self.node_ptr[gid]), int(self.node_ptr[gid + 1])
            b0, b1 = int(self.bond_ptr[gid]), int(self.bond_ptr[gid + 1])
            n = a1 - a0
            counts.append(n)
            x_parts.append(self.atom_feat[a0:a1])
            deg_parts.append(self.degree[a0:a1])
            ring_parts.append(self.min_ring[a0:a1])
            bu = self.bond_u[b0:b1]
            bv = self.bond_v[b0:b1]
            bf = self.bond_feat[b0:b1]
            eidx_parts.append(
                np.concatenate(
                    [np.stack([bu + node_off, bv + node_off]), np.stack([bv + node_off, bu + node_off])], axis=1
                )
            )
            ecat_parts.append(np.concatenate([bf, bf], axis=0))
            node_off += n
        x_cat = np.concatenate(x_parts, axis=0) if x_parts else np.zeros((0, 9), np.int64)
        deg = np.concatenate(deg_parts) if deg_parts else np.zeros(0, np.int64)
        ring = np.concatenate(ring_parts) if ring_parts else np.zeros(0, np.int64)
        edge_index = np.concatenate(eidx_parts, axis=1) if eidx_parts else np.zeros((2, 0), np.int64)
        edge_cat = np.concatenate(ecat_parts, axis=0) if ecat_parts else np.zeros((0, 3), np.int64)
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


_GINE_CACHE: dict[str, GineView] = {}


def gine_view(dataset: str = C.DATASET) -> GineView:
    if dataset not in _GINE_CACHE:
        b = bundle(dataset)
        _GINE_CACHE[dataset] = GineView(b.payload, b.global_row_ids)
    return _GINE_CACHE[dataset]


# ---------------------------------------------------------------------------
# collate / evaluation order
# ---------------------------------------------------------------------------


def collate(b: Bundle, split: str, rows: Sequence[int]) -> dict[str, Any]:
    """LCRC tensors + official graph tensors for the *same* molecules."""
    assert_split(split)
    out = b.collate(b.caches[split], rows)
    out.update(gine_view(b.dataset).batch(split, rows))
    out["n_graphs"] = int(len(rows))
    return out


def eval_order(b: Bundle, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cache-local order, official row ids, raw targets) in ascending row_id."""
    assert_split(split)
    order, row_ids = b.row_ids_sorted(split)
    return order, row_ids, b.targets_raw[split][order]
