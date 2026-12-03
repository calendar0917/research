"""Label attachment for CLSS-v0.  Imported only by Phase B/C.

Official Valid / Test labels are never read.  For PCQM the frozen
``pcqm_labels_trainvalid.npy`` artifact already has the hidden test rows masked
to NaN; only the permitted 1M Train gids are indexed.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

import clss_common as C
import clss_data as D


def _verify_artifact(cfg: dict[str, Any]) -> dict[str, Any]:
    path = C.resolve(cfg["paths"]["pcqm_labels"])
    art = C.read_json(C.resolve(cfg["paths"]["pcqm_label_artifact"]))
    sha = C.sha256_file(path)
    if sha != art["artifact_sha256"]:
        raise RuntimeError(f"PCQM label artifact sha mismatch: {sha} != {art['artifact_sha256']}")
    return {"path": str(path), "sha256": sha, "artifact": art}


def _train_split(cfg: dict[str, Any]) -> np.ndarray:
    import torch

    path = C.resolve(cfg["paths"]["pcqm_split_dict"])
    d = torch.load(path, map_location="cpu", weights_only=False)
    return np.asarray(d["train"], dtype=np.int64)


def load_pcqm_labels(cfg: dict[str, Any], lib: D.Library,
                     gids: np.ndarray) -> dict[str, Any]:
    """Return per-molecule median labels and per-row raw labels for permitted gids."""
    access: list[dict[str, Any]] = []
    art_info = _verify_artifact(cfg)
    access.append({"kind": "label_artifact", **art_info})
    train = _train_split(cfg)
    train_set = np.zeros(int(max(train.max(), gids.max()) + 1), dtype=bool)
    train_set[train] = True
    if not np.all(train_set[gids]):
        raise RuntimeError("DATA_ISOLATION: label read requested for non-Train gids")
    path = C.resolve(cfg["paths"]["pcqm_labels"])
    mm = np.load(path, mmap_mode="r")
    # Only the permitted gids are indexed; hidden rows are not materialised.
    row_label = np.asarray(mm[gids], dtype=np.float64)
    access.append({"kind": "label_read", "path": str(path), "rows": int(len(gids)),
                   "indexing": "mmap[permitted_gids]"})
    if len(row_label) and np.all(np.isnan(row_label)):
        raise RuntimeError("All permitted PCQM labels are NaN")

    # Flat row -> molecule mapping.
    lengths = np.asarray([len(x) for x in lib.row_ids], dtype=np.int64)
    total = int(lengths.sum())
    if total != len(gids):
        raise RuntimeError(f"row list total {total} != permitted gids {len(gids)}")
    flat = np.empty(total, dtype=np.int64)
    mol_ids = np.repeat(np.arange(lib.n, dtype=np.int64), lengths)
    pos = 0
    for mid, rows in enumerate(lib.row_ids):
        n = len(rows)
        if n:
            flat[pos:pos + n] = rows
            pos += n
    if pos != total:
        raise RuntimeError("row list flatten mismatch")
    # gids are the raw row ids; map to the row_label array position.
    gid_to_pos = np.full(int(gids.max()) + 1, -1, dtype=np.int32)
    gid_to_pos[gids] = np.arange(len(gids), dtype=np.int32)
    flat_pos = gid_to_pos[flat]
    if np.any(flat_pos < 0):
        raise RuntimeError("molecule row id not in permitted gids")
    flat_y = row_label[flat_pos]

    mol_label = np.full(lib.n, np.nan, dtype=np.float64)
    mol_n = np.zeros(lib.n, dtype=np.int32)
    mol_n_nan = np.zeros(lib.n, dtype=np.int32)
    mol_spread = np.zeros(lib.n, dtype=np.float64)
    order = np.argsort(mol_ids, kind="stable")
    smol = mol_ids[order]
    sy = flat_y[order]
    starts = np.flatnonzero(np.r_[True, smol[1:] != smol[:-1]])
    ends = np.r_[starts[1:], len(smol)]
    for s, e in zip(starts, ends):
        mid = int(smol[s])
        vals = sy[s:e]
        finite = vals[np.isfinite(vals)]
        mol_n[mid] = int(len(vals))
        mol_n_nan[mid] = int(len(vals) - len(finite))
        if len(finite):
            mol_label[mid] = float(np.median(finite))
            mol_spread[mid] = float(np.max(finite) - np.min(finite)) if len(finite) > 1 else 0.0
    return {
        "mol_label_median": mol_label,
        "mol_n_rows": mol_n,
        "mol_n_nan": mol_n_nan,
        "mol_label_spread": mol_spread,
        "row_label": row_label,
        "gids": gids,
        "access": access,
        "summary": {
            "n_permitted_rows": int(len(gids)),
            "n_molecules": int(lib.n),
            "n_rows_with_nan": int(np.sum(~np.isfinite(row_label))),
            "n_molecules_all_nan": int(np.sum(mol_n_nan == mol_n)),
            "n_molecules_duplicate_rows": int(np.sum(mol_n > 1)),
            "n_rows_in_duplicate_identities": int(np.sum(mol_n[mol_n > 1])),
            "max_duplicate_rows": int(mol_n.max()) if lib.n else 0,
            "median_label": float(np.nanmedian(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_min": float(np.nanmin(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_max": float(np.nanmax(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_sd": float(np.nanstd(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_artifact": art_info["artifact"],
        },
    }


def load_mollipo_labels(cfg: dict[str, Any], lib: D.Library) -> dict[str, Any]:
    """Train-only MolLipo labels.

    This function is provided for completeness but is deliberately not called
    when the structural support is insufficient.
    """
    path = C.resolve(cfg["paths"]["mollipo_npz"])
    z = np.load(path, allow_pickle=False)
    row_ids = np.asarray(z["row_ids_train"], dtype=np.int64)
    labels = np.asarray(z["labels_train"], dtype=np.float64)
    gid_to_pos = {int(g): i for i, g in enumerate(row_ids.tolist())}
    mol_label = np.full(lib.n, np.nan, dtype=np.float64)
    mol_n = np.zeros(lib.n, dtype=np.int32)
    mol_spread = np.zeros(lib.n, dtype=np.float64)
    for mid, rows in enumerate(lib.row_ids):
        vals = np.asarray([labels[gid_to_pos[int(r)]] for r in rows], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        mol_n[mid] = len(vals)
        if len(finite):
            mol_label[mid] = float(np.median(finite))
            mol_spread[mid] = float(finite.max() - finite.min()) if len(finite) > 1 else 0.0
    return {
        "mol_label_median": mol_label,
        "mol_n_rows": mol_n,
        "mol_spread": mol_spread,
        "access": [{"kind": "npz_member", "path": str(path), "member": "labels_train"}],
        "summary": {
            "n_rows": int(len(labels)),
            "n_molecules": int(lib.n),
            "label_min": float(np.nanmin(mol_label)),
            "label_max": float(np.nanmax(mol_label)),
            "label_sd": float(np.nanstd(mol_label)),
        },
    }


def load_pcqm_labels_selected(cfg: dict[str, Any], allowed_gids: np.ndarray,
                              mol_ids: np.ndarray, row_ptr: np.ndarray,
                              row_gids: np.ndarray) -> dict[str, Any]:
    """Median labels for a selected set of molecules, reading only their rows."""
    art_info = _verify_artifact(cfg)
    train = _train_split(cfg)
    allowed = np.zeros(int(max(train.max(), allowed_gids.max()) + 1), dtype=bool)
    allowed[allowed_gids] = True
    if not np.all(allowed[row_gids]):
        raise RuntimeError("DATA_ISOLATION: selected label row outside permitted 1M gids")
    train_set = np.zeros_like(allowed)
    train_set[train] = True
    if not np.all(train_set[row_gids]):
        raise RuntimeError("DATA_ISOLATION: selected label row outside official Train")
    path = C.resolve(cfg["paths"]["pcqm_labels"])
    mm = np.load(path, mmap_mode="r")
    uniq_gids, inverse = np.unique(row_gids, return_inverse=True)
    uniq_labels = np.asarray(mm[uniq_gids], dtype=np.float64)
    mol_label = np.full(len(mol_ids), np.nan, dtype=np.float64)
    mol_n = np.zeros(len(mol_ids), dtype=np.int32)
    mol_n_nan = np.zeros(len(mol_ids), dtype=np.int32)
    mol_spread = np.zeros(len(mol_ids), dtype=np.float64)
    for i in range(len(mol_ids)):
        s, e = int(row_ptr[i]), int(row_ptr[i + 1])
        vals = uniq_labels[inverse[s:e]]
        finite = vals[np.isfinite(vals)]
        mol_n[i] = int(len(vals))
        mol_n_nan[i] = int(len(vals) - len(finite))
        if len(finite):
            mol_label[i] = float(np.median(finite))
            mol_spread[i] = float(np.max(finite) - np.min(finite)) if len(finite) > 1 else 0.0
    return {
        "mol_label_median": mol_label,
        "mol_n_rows": mol_n,
        "mol_n_nan": mol_n_nan,
        "mol_label_spread": mol_spread,
        "unique_gids": uniq_gids,
        "unique_labels": uniq_labels,
        "inverse": inverse,
        "label_artifact": art_info["artifact"],
        "summary": {
            "n_selected_molecules": int(len(mol_ids)),
            "n_unique_label_rows": int(len(uniq_gids)),
            "n_rows_with_nan": int(np.sum(~np.isfinite(uniq_labels))),
            "n_molecules_all_nan": int(np.sum(mol_n_nan == mol_n)),
            "n_molecules_duplicate_rows": int(np.sum(mol_n > 1)),
            "max_duplicate_rows": int(mol_n.max()) if len(mol_n) else 0,
            "label_min": float(np.nanmin(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_max": float(np.nanmax(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_sd": float(np.nanstd(mol_label)) if np.any(np.isfinite(mol_label)) else None,
            "label_median": float(np.nanmedian(mol_label)) if np.any(np.isfinite(mol_label)) else None,
        },
    }
