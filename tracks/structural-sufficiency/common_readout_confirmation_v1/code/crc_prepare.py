"""Prepare the physically isolated Train/Valid input cache (local, one-off).

Run locally (CPU) once, before any formal training:

    python crc_prepare.py build            # build data/mollipo_train_valid_v1.npz
    python crc_prepare.py crosscheck       # compare against the previous round

Access discipline
-----------------
The frozen public caches are *containers* that also hold Test rows.  This script
opens them only to:

* verify their SHA-256 (whole-file bytes; no data rows involved);
* read the two permitted index vectors (``train_idx`` / ``valid_idx``);
* read the attribute columns and index **only** the permitted rows;
* read the label column and index **only** the permitted rows.  The full label
  array exists transiently inside this prepare process, is never written to the
  isolated cache, and is never handed to a training process.

``test_idx`` is never read.  The isolated cache carries no Test row id, no Test
target and no full-dataset label array.  The access log below is committed in
``analysis/prepare.json`` exactly as recorded here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np  # noqa: E402

import crc_common as C  # noqa: E402
import crc_data as D  # noqa: E402

#: graph-cache members this round is allowed to read (``test_idx`` is absent).
GRAPH_MEMBERS = (
    "node_ptr", "bond_ptr", "atom_feat", "degree", "min_ring",
    "bond_u", "bond_v", "bond_feat", "labels", "train_idx", "valid_idx",
)
RAW_MEMBERS = ("atom_ptr", "edge_ptr", "atom_class", "atom_charge", "atom_h",
               "edge_u", "edge_v", "edge_class", "edge_stereo", "n_components", "smiles")


def _load_sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    files: dict[str, Any] = {}
    payloads: list[dict[str, Any]] = []
    for name, spec in C.FROZEN_SOURCES.items():
        path = Path(spec["path"])
        if not path.is_file():
            raise FileNotFoundError(f"frozen source missing: {path}")
        actual = C.sha256_file(path)
        files[name] = {
            "path": str(path.relative_to(C.REPO)),
            "bytes": int(path.stat().st_size),
            "expected_sha256": spec["sha256"],
            "actual_sha256": actual,
            "match": bool(actual == spec["sha256"]),
        }
        if actual != spec["sha256"]:
            raise RuntimeError(f"{path}: SHA-256 mismatch {actual} != {spec['sha256']}")
        handle = np.load(path, allow_pickle=False)
        payloads.append({"handle": handle, "files": list(handle.files)})
    graph, raw = payloads
    for member in GRAPH_MEMBERS:
        if member not in graph["files"]:
            raise RuntimeError(f"graph cache lacks member {member}")
    for member in RAW_MEMBERS:
        if member not in raw["files"]:
            raise RuntimeError(f"lipo raw cache lacks member {member}")
    return files, graph, raw


def build() -> dict[str, Any]:
    files, graph, raw = _load_sources()
    gh, rh = graph["handle"], raw["handle"]

    train_ids = np.asarray(gh["train_idx"], dtype=np.int64)
    valid_ids = np.asarray(gh["valid_idx"], dtype=np.int64)
    row_ids = {"train": train_ids, "valid": valid_ids}
    sizes = {split: int(row_ids[split].size) for split in C.SPLITS}
    if sizes != C.EXPECTED_SPLIT_SIZES:
        raise RuntimeError(f"split sizes {sizes} != {C.EXPECTED_SPLIT_SIZES}")
    if np.intersect1d(train_ids, valid_ids).size:
        raise RuntimeError("Train and Valid row ids overlap")

    # Container-level read of the label member; only permitted rows are kept.
    labels_all = np.asarray(gh["labels"])
    labels = {split: labels_all[row_ids[split]].astype(np.float32) for split in C.SPLITS}

    payload: dict[str, np.ndarray] = {
        "format": np.asarray(f"{C.SCHEMA_PREPARE}-isolated-train-valid"),
        "dataset": np.asarray(C.DATASET),
        "split_names": np.asarray(list(C.SPLITS)),
        "source_graph_sha256": np.asarray(files["graph_cache"]["actual_sha256"]),
        "source_lipo_sha256": np.asarray(files["lipo_raw"]["actual_sha256"]),
    }
    struct: dict[str, Any] = {}
    for split in C.SPLITS:
        ids = row_ids[split]
        payload[f"row_ids_{split}"] = ids
        payload[f"labels_{split}"] = labels[split]
        payload[f"label_sha256_{split}"] = np.asarray(C.sha256_array(labels[split]))
        payload[f"row_id_sha256_{split}"] = np.asarray(C.sha256_array(ids))
        raw_block = D.raw_block(ids, rh, np.asarray(rh["atom_ptr"]), np.asarray(rh["edge_ptr"]))
        gine_block = D.gine_block(ids, gh)
        for key, value in raw_block.items():
            payload[f"raw_{split}_{key}"] = value
        for key, value in gine_block.items():
            payload[f"gine_{split}_{key}"] = value
        struct[split] = {"raw": raw_block, "gine": gine_block, "ids": ids, "labels": labels[split]}
    del labels_all

    # Rebuild the LCRC caches from the isolated raw block, exactly as training will.
    mods = D.modules()
    spec = mods["sq_lcrc"].load_spec()
    caches: dict[str, Any] = {}
    for split in C.SPLITS:
        block = struct[split]["raw"]
        graphs = [
            mods["adapters"].lipo_row_to_graph(D.raw_row(block, local, int(row_ids[split][local])),
                                               int(row_ids[split][local]), spec)
            for local in range(block["atom_ptr"].size - 1)
        ]
        caches[split] = mods["lcrc_data"].build_cache(graphs, spec, split=split)
        payload[f"digest_lcrc_{split}"] = np.asarray(D.digest_arrays(caches[split], D.LCRC_DIGEST_KEYS))
        payload[f"digest_gine_{split}"] = np.asarray(D.digest_arrays(struct[split]["gine"], D.GINE_DIGEST_KEYS))
    norm = mods["lcrc_data"].fit_norm(caches["train"], spec, source="official-train")
    scaler = mods["cr_common"].target_scaler(labels["train"])
    if mods["lcrc_data"].norm_fingerprint(norm) != C.NORM_FINGERPRINT:
        raise RuntimeError("Train-only normalisation fingerprint drifted")
    if mods["sq_lcrc"].spec_hash() != C.SPEC_HASH:
        raise RuntimeError("feature spec file hash drifted")
    if abs(scaler["mean"] - C.SCALER_MEAN) > 1e-12 or abs(scaler["std"] - C.SCALER_STD) > 1e-12:
        raise RuntimeError(f"target scaler drifted: {scaler['mean']} / {scaler['std']}")

    # Every frozen G0 embedding category must already occur in Train union Valid.
    atom = np.concatenate([struct[s]["gine"]["atom_feat"] for s in C.SPLITS], axis=0)
    bond = np.concatenate([struct[s]["gine"]["bond_feat"] for s in C.SPLITS], axis=0)
    degree = np.concatenate([struct[s]["gine"]["degree"] for s in C.SPLITS])
    ring = np.concatenate([struct[s]["gine"]["min_ring"] for s in C.SPLITS])
    attained = {f"atom_{j}": int(atom[:, j].max()) + 1 for j in range(atom.shape[1])}
    attained.update({f"bond_{j}": int(bond[:, j].max()) + 1 for j in range(bond.shape[1])})
    attained["degree"] = int(degree.max()) + 1
    attained["ring"] = int(ring.max()) + 1
    category_attainment = {key: {"frozen": C.CATEGORY_COUNTS[key], "train_valid_attained": attained[key],
                                 "pass": bool(C.CATEGORY_COUNTS[key] == attained[key])}
                           for key in C.CATEGORY_COUNTS}
    if not all(v["pass"] for v in category_attainment.values()):
        raise RuntimeError(f"frozen category counts not attained by Train/Valid: {category_attainment}")

    C.DATA.mkdir(parents=True, exist_ok=True)
    C.atomic_write_npz(C.ISOLATED_CACHE, payload)
    sha = C.sha256_file(C.ISOLATED_CACHE)
    manifest = {
        "schema": f"{C.SCHEMA_PREPARE}-manifest",
        "dataset": C.DATASET,
        "path": str(C.ISOLATED_CACHE.relative_to(C.REPO)),
        "sha256": sha,
        "bytes": int(C.ISOLATED_CACHE.stat().st_size),
        "splits": {split: int(row_ids[split].size) for split in C.SPLITS},
        "contains_test_rows": False,
        "contains_full_label_array": False,
        "members": sorted(payload),
    }
    C.write_json(C.ISOLATED_MANIFEST, manifest)
    record = {
        "schema": C.SCHEMA_PREPARE,
        "round_id": C.ROUND_ID,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "dataset": C.DATASET,
        "splits_used": list(C.SPLITS),
        "split_sizes": sizes,
        "test_accessed": False,
        "frozen_sources": files,
        "access_log": {
            "graph_cache": {
                "container_members_present": graph["files"],
                "members_read": list(GRAPH_MEMBERS),
                "test_index_key_read": False,
                "label_member": "read at container level, then indexed ONLY by train_idx/valid_idx",
                "label_rows_retained": sizes,
                "label_rows_discarded": int(C.N_ROWS_OFFICIAL - sizes["train"] - sizes["valid"]),
            },
            "lipo_raw": {
                "container_members_present": raw["files"],
                "members_read": list(RAW_MEMBERS),
                "rows_retained": sizes,
            },
            "note": (
                "File-container access is distinguished from data-row access: the isolated cache "
                "stores only the 3360 + 420 permitted rows; the training process never opens the "
                "frozen public caches and never materialises any full label array."
            ),
        },
        "isolated_cache": manifest,
        "feature_spec": {"name": str(spec.name), "hash": mods["sq_lcrc"].spec_hash()},
        "norm_fingerprint": mods["lcrc_data"].norm_fingerprint(norm),
        "scaler": {"mean": scaler["mean"], "std": scaler["std"], "n": scaler["n"], "fit_split": "train"},
        "category_counts": C.CATEGORY_COUNTS,
        "category_attainment": category_attainment,
        "caches": {
            split: {
                "n_molecules": int(caches[split]["n_molecules"]),
                "n_atoms": int(np.asarray(caches[split]["atom_ptr"])[-1]),
                "n_bonds": int(np.asarray(caches[split]["bond_ptr"])[-1]),
                "digest": str(payload[f"digest_lcrc_{split}"]),
                "gine_digest": str(payload[f"digest_gine_{split}"]),
            }
            for split in C.SPLITS
        },
    }
    C.write_json(C.ANALYSIS / "prepare.json", record)
    C.log(f"isolated cache written: {manifest['path']} sha256={sha} bytes={manifest['bytes']}")
    return record


def crosscheck() -> dict[str, Any]:
    """Compare the isolated cache against the previous round's independently built data.

    This is the only step that imports the previous round's data layer; it runs
    locally, indexes permitted rows only, and is recorded as evidence that the
    isolation step did not change any permitted-row tensor.
    """
    if str(C.PREV_CODE) not in sys.path:
        sys.path.insert(0, str(C.PREV_CODE))
    import cbr_data as PD  # previous round loader (reads the frozen containers)
    import torch

    ours = D.load_bundle(verify=False)
    prev = PD.build_bundle()
    out: dict[str, Any] = {"schema": f"{C.SCHEMA_PREPARE}-crosscheck", "dataset": C.DATASET,
                           "generated_at": C.utcnow(), "test_accessed": False}
    per_split: dict[str, Any] = {}
    for split in C.SPLITS:
        ours_ids = np.asarray(ours.row_ids[split], dtype=np.int64)
        prev_ids = np.asarray(prev.global_row_ids[split], dtype=np.int64)
        entry: dict[str, Any] = {
            "row_ids_equal": bool(np.array_equal(ours_ids, prev_ids)),
            "targets_max_abs_diff": float(np.max(np.abs(ours.targets_raw[split] - prev.targets_raw[split]))),
            "targets_equal": bool(np.array_equal(ours.targets_raw[split], prev.targets_raw[split])),
            "lcrc_digest_equal": bool(
                D.digest_arrays(ours.caches[split], D.LCRC_DIGEST_KEYS)
                == D.digest_arrays(prev.caches[split], D.LCRC_DIGEST_KEYS)
            ),
            "gine_digest_equal": bool(
                D.digest_arrays(ours.gine[split], D.GINE_DIGEST_KEYS)
                == D.digest_arrays(D.gine_block(ours_ids, prev.payload), D.GINE_DIGEST_KEYS)
            ),
        }
        # tensors of the shared collate path, several batch compositions
        rng = np.random.default_rng(20261203)
        tensor_entries = []
        for n_rows in (1, 7, 64):
            rows = np.sort(rng.choice(ours_ids.size, size=min(n_rows, ours_ids.size), replace=False))
            a = D.collate(ours, split, rows)
            b = PD.collate(prev, split, rows)
            bad = []
            for key in a:
                if key in ("n_graphs",):
                    continue
                if key not in b:
                    bad.append(f"missing:{key}")
                    continue
                va, vb = a[key], b[key]
                if hasattr(va, "cpu"):
                    equal = bool(torch.equal(va.cpu(), vb.cpu()))
                else:
                    equal = bool(np.array_equal(np.asarray(va), np.asarray(vb)))
                if not equal:
                    bad.append(key)
            tensor_entries.append({"n_rows": int(rows.size), "mismatched_keys": bad})
        entry["collate_tensor_equality"] = tensor_entries
        entry["pass"] = bool(
            entry["row_ids_equal"] and entry["targets_equal"] and entry["lcrc_digest_equal"]
            and entry["gine_digest_equal"]
            and all(not e["mismatched_keys"] for e in tensor_entries)
        )
        per_split[split] = entry
    out["scaler_max_abs_diff"] = float(max(abs(ours.scaler["mean"] - prev.scaler["mean"]),
                                           abs(ours.scaler["std"] - prev.scaler["std"])))
    out["norm_fingerprint_equal"] = bool(ours.extra["norm_fingerprint"] == prev.extra["norm_fingerprint"])
    out["spec_hash_equal"] = bool(ours.extra["spec_hash"] == prev.extra["spec_hash"])
    out["per_split"] = per_split
    out["pass"] = bool(
        all(v["pass"] for v in per_split.values())
        and out["scaler_max_abs_diff"] < 1e-15 and out["norm_fingerprint_equal"] and out["spec_hash_equal"]
    )
    C.write_json(C.ANALYSIS / "prepare_crosscheck.json", out)
    C.log(f"crosscheck pass={out['pass']}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "crosscheck"))
    args = parser.parse_args(argv)
    if args.stage == "build":
        build()
    else:
        result = crosscheck()
        if not result["pass"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
