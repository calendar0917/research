"""Label-safe data layer for the quadratic structural response pilot.

Wraps the frozen R2 D0 protocol (``r2_data.load_bundle("D0", "fit")``), which
already pins the raw cache, the Fit-only official-Train labels and the frozen
D0 split, and adds the two quantities this round needs:

* ``mean_fit_atom_count`` — the true mean atom count over the Fit rows, frozen
  before training and used by the first state block;
* D0 scaffold isolation re-verification (Fit vs Dev Bemis–Murcko keys from the
  frozen split file).

Official Valid / Test labels are never loaded anywhere in this round.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

import qsr_common as C


def load_bundle() -> dict[str, Any]:
    bundle = C.RD.load_bundle("D0", "fit")
    raw = bundle.raw
    fit = np.asarray(bundle.fit_rows, np.int64)
    dev = np.asarray(bundle.eval_rows, np.int64)
    if fit.size != 2856 or dev.size != 504:
        raise ValueError(f"unexpected D0 sizes {fit.size}/{dev.size}")
    if np.intersect1d(fit, dev).size:
        raise ValueError("D0 Fit/Dev overlap")
    official = np.sort(np.asarray(raw["train_idx"], np.int64))
    if np.union1d(fit, dev).size != official.size:
        raise ValueError("D0 does not cover official Train")
    if not np.isin(np.union1d(fit, dev), official).all():
        raise ValueError("D0 row outside official Train")
    labels = np.asarray(bundle.labels)
    if not np.isfinite(labels[official]).all():
        raise ValueError("finite label missing on an official Train row")
    if np.isfinite(labels[np.asarray(raw["valid_idx"], np.int64)]).any():
        raise ValueError("official Valid row carries a finite label")

    node_ptr = np.asarray(raw["node_ptr"], np.int64)
    bond_ptr = np.asarray(raw["bond_ptr"], np.int64)
    n_atoms = np.diff(node_ptr).astype(np.int64)
    n_bonds = np.diff(bond_ptr).astype(np.int64)
    mean_fit_atom_count = float(n_atoms[fit].mean())

    split_spec = dict(bundle.split)
    split_payload = C.read_json(C.RC.D0_SPLIT)
    if C.sha256_file(C.RC.D0_SPLIT) != C.D0_SPLIT_FILE_SHA256:
        raise ValueError("D0 split file sha256 mismatch")
    if (np.asarray(split_payload["train_sub_rows"], np.int64).size != fit.size
            or not np.array_equal(np.asarray(split_payload["train_sub_rows"], np.int64), fit)
            or not np.array_equal(np.asarray(split_payload["dev_rows"], np.int64), dev)):
        raise ValueError("D0 split file rows disagree with the loaded bundle")
    scaffold_by_row = split_payload.get("scaffold_by_row")
    if scaffold_by_row is None:
        raise ValueError("D0 split file has no scaffold map")
    missing = [int(r) for r in np.union1d(fit, dev).tolist() if str(r) not in scaffold_by_row]
    if missing:
        raise ValueError(f"D0 scaffold map misses {len(missing)} rows")
    fit_scaffolds = {str(scaffold_by_row[str(int(r))]) for r in fit.tolist()}
    dev_scaffolds = {str(scaffold_by_row[str(int(r))]) for r in dev.tolist()}
    if fit_scaffolds & dev_scaffolds:
        raise ValueError("D0 Fit/Dev share a Bemis–Murcko scaffold")
    if len(fit_scaffolds) != int(split_payload["n_scaffolds_train_sub"]):
        raise ValueError("D0 Fit scaffold count mismatch")
    if len(dev_scaffolds) != int(split_payload["n_scaffolds_dev"]):
        raise ValueError("D0 Dev scaffold count mismatch")

    return {
        "bundle": bundle,
        "raw": raw,
        "fit_rows": fit,
        "dev_rows": dev,
        "n_atoms": n_atoms,
        "n_bonds": n_bonds,
        "mean_fit_atom_count": mean_fit_atom_count,
        "scaffolds": {"n_fit": len(fit_scaffolds), "n_dev": len(dev_scaffolds),
                      "overlap": 0},
        "normalization": {
            "target_mean": float(bundle.scaler["mean"]),
            "target_std": float(bundle.scaler["std"]),
            "target_n": int(bundle.scaler["n"]),
            "atom_scalar_mode": bundle.hashes.get("atom_scalar_mode", "fit"),
            "graph_scalars": "fit-only z-score (degenerate scale -> 1)",
            "category_support": "fit-only, unseen zeroed",
        },
        "hashes": {
            "raw_cache_sha256": C.RAW_CACHE_SHA256,
            "train_labels_sha256": C.TRAIN_LABELS_SHA256,
            "d0_split_file_sha256": C.D0_SPLIT_FILE_SHA256,
            "d0_identity_sha256": C.D0_IDENTITY,
            "fit_rows_sha256": C.D0_FIT_ROWS_SHA256,
            "eval_rows_sha256": C.D0_EVAL_ROWS_SHA256,
            "fit_rows_recomputed_sha256": C.array_sha256(fit),
            "eval_rows_recomputed_sha256": C.array_sha256(dev),
        },
    }


def normalisers(bundle: C.GD.DataBundle) -> dict[str, np.ndarray]:
    return C.RD.norm_of(bundle)


def collate(rows, structs, raw, device="cpu"):
    """Frozen GWIC collation, with the per-atom/bond features taken from the struct.

    ``gwic_tensor.collate`` reads ``atom_feat``/``bond_feat`` straight from the
    raw cache; for structures built from the raw rows this is bit-identical
    (asserted by check 4), and for a relabelled view it keeps the features
    aligned with the reordered adjacency.
    """
    batch = C.GT.collate(rows, structs, raw, device)
    atom_feat = [structs[int(r)].atom_feat for r in rows]
    bond_feat = [structs[int(r)].bond_feat for r in rows]
    assert atom_feat and bond_feat is not None
    batch["atom_feat"] = torch.as_tensor(np.concatenate(atom_feat), dtype=torch.long,
                                         device=device)
    batch["bond_feat"] = torch.as_tensor(np.concatenate(bond_feat), dtype=torch.long,
                                         device=device)
    return batch


def build_structs(rows) -> dict[int, Any]:
    return C.GS.build_all(C.GD._load_raw(), rows)
