"""Flat, memory-mappable R2 structure cache.

Layout (one directory per dataset, ``.npy`` members loaded with ``mmap_mode="r"``):

per molecule   ``n_atoms``, ``n_bonds``, ``labels`` (``[n, 1]`` scalar or
               ``[n, 128]`` masked binary)
per atom       ``atom_feat``, ``atom_scalars``, ``dist1_ptr``/``dist1_atoms``,
               ``dist2_ptr``/``dist2_atoms``, ``path_ptr``/``path_cat``/
               ``path_end_type``/``path_closure``/``path_end_atom``,
               ``r2_bond_ptr``/``r2_bond``/``r2_bond_bucket``
per bond       ``bond_feat``, ``bond_u``, ``bond_v``

Every per-atom pointer array is indexed by *global* atom id, so collation needs
no per-molecule atom bookkeeping beyond the atom offset.

Construction is a deterministic map over source rows, run in a process pool and
written through per-chunk shards, then merged into memory-mapped outputs so the
peak RSS stays far below the cache size.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

import r2m_common as C
import r2m_sources as S
import r2m_struct as ST

PTR_KEYS = {"dist1_ptr": "dist1", "dist2_ptr": "dist2", "path_ptr": "path",
            "r2_bond_ptr": "r2"}
RAGGED_KEYS = {"dist1_atoms": "dist1", "dist2_atoms": "dist2", "path_cat": "path",
               "path_end_type": "path", "path_closure": "path",
               "path_end_atom": "path", "r2_bond": "r2", "r2_bond_bucket": "r2"}
#: key -> (family, dtype)
LAYOUT: dict[str, tuple[str, str]] = {
    "n_atoms": ("mol", "int32"),
    "n_bonds": ("mol", "int32"),
    "parse_mode": ("mol", "int8"),
    "graph_scalars": ("mol2d", "float32"),
    "atom_feat": ("atom2d", "int16"),
    "atom_scalars": ("atom2d", "float32"),
    "bond_feat": ("bond2d", "int16"),
    "bond_u": ("bond", "int32"),
    "bond_v": ("bond", "int32"),
    "dist1_ptr": ("atom_ptr", "int64"),
    "dist2_ptr": ("atom_ptr", "int64"),
    "path_ptr": ("atom_ptr", "int64"),
    "r2_bond_ptr": ("atom_ptr", "int64"),
    "dist1_atoms": ("ragged", "int32"),
    "dist2_atoms": ("ragged", "int32"),
    "path_cat": ("ragged", "int32"),
    "path_end_type": ("ragged", "int16"),
    "path_closure": ("ragged", "int8"),
    "path_end_atom": ("ragged", "int32"),
    "r2_bond": ("ragged", "int32"),
    "r2_bond_bucket": ("ragged", "int8"),
}


# ---------------------------------------------------------------------------
# source payloads (fork-shared, never pickled per chunk)
# ---------------------------------------------------------------------------
_ZINC_ROOT = C.REPO_ROOT / "data" / "ZINC"
_PCBA_ROOT = C.REPO_ROOT / "data" / "ogb" / "ogbg_molpcba"
_PAYLOAD: dict[str, Any] = {}
_DIMS: dict[str, tuple[int, int]] = {}


def dataset_spec(name: str, limit: int | None = None) -> dict[str, Any]:
    """Split membership, labels and dims for one cache (row order = fit then eval)."""
    if name == "zinc":
        src = S.zinc_source(_ZINC_ROOT)
        n_fit, n_eval = int(src["n_train"]), int(src["n_valid"])
        if limit is not None:
            n_fit = min(n_fit, int(limit))
            n_eval = min(n_eval, max(0, int(limit) - n_fit))
        labels = np.concatenate([
            np.asarray([float(np.asarray(d["y"]).reshape(-1)[0])
                        for d in src["graphs"]["train"][:n_fit]]),
            np.asarray([float(np.asarray(d["y"]).reshape(-1)[0])
                        for d in src["graphs"]["valid"][:n_eval]]),
        ]).astype(np.float32).reshape(-1, 1)
        return {"fit_rows": np.arange(n_fit, dtype=np.int64),
                "eval_rows": np.arange(n_fit, n_fit + n_eval, dtype=np.int64),
                "labels": labels, "atom_dims": list(src["atom_dims"]),
                "bond_dims": list(src["bond_dims"]), "hashes": src["hashes"],
                "source": "PyG ZINC subset=True (official train/valid split)",
                "n_fit_official": 10000, "n_eval_official": 1000,
                "rows": {"fit": np.arange(n_fit, dtype=np.int64),
                         "eval": np.arange(n_fit, n_fit + n_eval, dtype=np.int64)},
                "atom_feat_width": 1, "bond_feat_width": 1}
    if name == "pcba":
        src = S.pcba_source(_PCBA_ROOT)
        train_rows = np.asarray(src["split"]["train"], np.int64)
        valid_rows = np.asarray(src["split"]["valid"], np.int64)
        test_rows = np.asarray(src["split"]["test"], np.int64)
        if np.intersect1d(train_rows, test_rows).size or np.intersect1d(valid_rows, test_rows).size:
            raise ValueError("PCBA split overlap")
        n_fit, n_eval = int(train_rows.size), int(valid_rows.size)
        if limit is not None:
            n_fit = min(n_fit, int(limit))
            n_eval = min(n_eval, max(0, int(limit) - n_fit))
        fit_sel, eval_sel = train_rows[:n_fit], valid_rows[:n_eval]
        labels = np.concatenate([src["labels"][fit_sel], src["labels"][eval_sel]]).astype(np.float32)
        return {"fit_rows": np.arange(n_fit, dtype=np.int64),
                "eval_rows": np.arange(n_fit, n_fit + n_eval, dtype=np.int64),
                "labels": labels, "atom_dims": list(src["atom_dims"]),
                "bond_dims": list(src["bond_dims"]), "hashes": src["hashes"],
                "source": "official ogbg-molpcba scaffold split (Train/Valid only)",
                "n_fit_official": int(train_rows.size),
                "n_eval_official": int(valid_rows.size),
                "rows": {"fit": fit_sel, "eval": eval_sel},
                "atom_feat_width": 9, "bond_feat_width": 3}
    raise KeyError(name)


def load_payload(name: str, limit: int | None = None) -> dict[str, Any]:
    """Materialise what a worker needs to build the cache rows in order."""
    if name == "zinc":
        src = S.zinc_source(_ZINC_ROOT)
        spec = dataset_spec(name, limit=limit)
        views: list[dict[str, Any]] = []
        for split in ("train", "valid"):
            for data in src["graphs"][split]:
                views.append(S.view_from_zinc(data, len(views)))
        keep = int(spec["fit_rows"].size + spec["eval_rows"].size)
        return {"kind": "views", "views": views[:keep],
                "dims": (int(src["atom_dims"][0]), 1 if src["bond_dims"] else 3),
                "spec": spec}
    if name == "pcba":
        src = S.pcba_source(_PCBA_ROOT)
        spec = dataset_spec(name, limit=limit)
        rows = np.concatenate([spec["rows"]["fit"], spec["rows"]["eval"]])
        return {"kind": "smiles", "smiles": [src["smiles"][int(r)] for r in rows.tolist()],
                "dims": (int(src["atom_dims"][0]), int(src["bond_dims"][0])),
                "spec": spec}
    raise KeyError(name)


# ---------------------------------------------------------------------------
# per-chunk construction
# ---------------------------------------------------------------------------
def _chunk_arrays(structs: Sequence[Mapping[str, Any]], atom_width: int,
                  bond_width: int) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {k: [] for k in LAYOUT}
    totals = {tag: 0 for tag in PTR_KEYS.values()}
    n_atoms_total = 0
    for st in structs:
        n, m = int(st["n_atoms"]), int(st["n_bonds"])
        n_atoms_total += n
        out["n_atoms"].append(np.asarray([n], np.int32))
        out["n_bonds"].append(np.asarray([m], np.int32))
        out["parse_mode"].append(np.asarray([int(st.get("parse_mode", 0))], np.int8))
        out["graph_scalars"].append(np.asarray(st["graph_scalars"], np.float32).reshape(1, -1))
        out["atom_feat"].append(np.asarray(st["atom_feat"], np.int16).reshape(n, -1))
        out["atom_scalars"].append(np.asarray(st["atom_scalars"], np.float32))
        if m:
            out["bond_feat"].append(np.asarray(st["bond_feat"], np.int16).reshape(m, -1))
        else:
            out["bond_feat"].append(np.zeros((0, bond_width), np.int16))
        out["bond_u"].append(np.asarray(st["bond_u"], np.int32))
        out["bond_v"].append(np.asarray(st["bond_v"], np.int32))
        for key, tag in PTR_KEYS.items():
            ptr = np.asarray(st[key], np.int64)
            out[key].append(ptr[:-1] + totals[tag])
            totals[tag] += int(ptr[-1])
        for key in RAGGED_KEYS:
            out[key].append(np.asarray(st[key], np.int64))
    arrays: dict[str, np.ndarray] = {}
    for key, (family, dtype) in LAYOUT.items():
        parts = out[key]
        if family == "mol2d":
            block = np.concatenate(parts, axis=0).astype(np.float32)
        elif family == "atom_ptr":
            tail = np.asarray([totals[PTR_KEYS[key]]], np.int64)
            block = np.concatenate(parts + [tail]) if parts else tail
        elif family == "atom2d":
            block = np.concatenate(parts, axis=0)
        elif family == "bond2d":
            block = (np.concatenate(parts, axis=0) if any(p.size for p in parts)
                     else np.zeros((0, bond_width), np.int64))
        else:
            block = (np.concatenate([p for p in parts if p.size])
                     if any(p.size for p in parts) else np.zeros(0, np.int64))
        arrays[key] = np.ascontiguousarray(block).astype(dtype, copy=False)
    arrays["_n_atoms_total"] = np.asarray([n_atoms_total], np.int64)
    return arrays


def _worker_chunk(task: tuple[str, int, int]) -> dict[str, np.ndarray]:
    name, lo, hi = task
    payload = _PAYLOAD[name]
    atom_width, bond_width = _DIMS[name]
    if payload["kind"] == "views":
        views = payload["views"][lo:hi]
    else:
        views = [S.view_from_smiles(i, payload["smiles"][i]) for i in range(lo, hi)]
    return _chunk_arrays([ST.build_fast(v) for v in views], atom_width, bond_width)


# ---------------------------------------------------------------------------
# build / load
# ---------------------------------------------------------------------------
def build(name: str, out_dir: Path, *, workers: int = 8, limit: int | None = None,
          chunk: int = 2000) -> dict[str, Any]:
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = load_payload(name, limit=limit)
    spec = payload["spec"]
    _PAYLOAD[name] = payload
    _DIMS[name] = (int(spec["atom_feat_width"]), int(spec["bond_feat_width"]))
    rows = int(spec["fit_rows"].size + spec["eval_rows"].size)
    tasks = [(name, i, min(i + chunk, rows)) for i in range(0, rows, chunk)]
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(exist_ok=True)
    shard_files: list[Path] = []

    def _store(i: int, arrays: Mapping[str, np.ndarray]) -> None:
        path = shard_dir / f"shard_{i:05d}.npz"
        np.savez(path, **{k: v for k, v in arrays.items()})
        shard_files.append(path)
        if (i + 1) % 20 == 0 or i + 1 == len(tasks):
            print(f"  [{name}] shard {i + 1}/{len(tasks)} "
                  f"({(time.time() - started):.1f}s)", flush=True)

    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(int(workers)) as pool:
            for i, arrays in enumerate(pool.imap(_worker_chunk, tasks)):
                _store(i, arrays)
    else:
        for i, task in enumerate(tasks):
            _store(i, _worker_chunk(task))

    # merge
    totals: dict[str, int] = {}
    for path in shard_files:
        with np.load(path) as z:
            for key in z.files:
                totals[key] = totals.get(key, 0) + int(z[key].shape[0])
    n_atoms_total = int(totals["atom_feat"])
    widths = {"atom_feat": _DIMS[name][0], "atom_scalars": 5,
              "bond_feat": _DIMS[name][1], "graph_scalars": 8}
    memmaps: dict[str, np.memmap] = {}
    for key, (family, dtype) in LAYOUT.items():
        if family in ("atom2d", "bond2d", "mol2d"):
            shape = (totals[key], widths[key])
        elif family == "atom_ptr":
            shape = (n_atoms_total + 1,)
        else:
            shape = (totals[key],)
        memmaps[key] = np.lib.format.open_memmap(out_dir / f"{key}.npy", mode="w+",
                                                 dtype=np.dtype(dtype), shape=shape)
    cursor = {key: 0 for key in LAYOUT}
    running = {tag: 0 for tag in PTR_KEYS.values()}
    for path in shard_files:
        with np.load(path) as z:
            for key, (family, _dtype) in LAYOUT.items():
                if family == "atom_ptr":
                    block = z[key]
                    tag = PTR_KEYS[key]
                    start = cursor[key]
                    memmaps[key][start:start + block.shape[0] - 1] = block[:-1] + running[tag]
                    cursor[key] += block.shape[0] - 1
                    running[tag] += int(block[-1])
                else:
                    block = z[key]
                    start = cursor[key]
                    memmaps[key][start:start + block.shape[0]] = block
                    cursor[key] += block.shape[0]
    for key, (family, _dtype) in LAYOUT.items():
        if family == "atom_ptr":
            memmaps[key][cursor[key]] = running[PTR_KEYS[key]]
    if any(int(cursor[k]) != int(memmaps[k].shape[0]) for k in LAYOUT
           if LAYOUT[k][0] != "atom_ptr"):
        raise RuntimeError("merge cursor mismatch")
    for key, mm in memmaps.items():
        mm.flush()
        del mm
    labels = np.ascontiguousarray(spec["labels"])
    np.save(out_dir / "labels.npy", labels)

    meta = {
        "dataset": name, "rows": rows,
        "fit_rows": int(spec["fit_rows"].size), "eval_rows": int(spec["eval_rows"].size),
        "fit_rows_sha256": C.array_sha256(np.asarray(spec["fit_rows"])),
        "eval_rows_sha256": C.array_sha256(np.asarray(spec["eval_rows"])),
        "labels_sha256": C.array_sha256(labels),
        "atom_dims": spec["atom_dims"], "bond_dims": spec["bond_dims"],
        "atom_feat_width": _DIMS[name][0], "bond_feat_width": _DIMS[name][1],
        "source": spec["source"], "source_hashes": spec["hashes"],
        "n_fit_official": spec["n_fit_official"], "n_eval_official": spec["n_eval_official"],
        "limit": None if limit is None else int(limit),
        "atoms": n_atoms_total, "bonds": int(totals["bond_feat"]),
        "parse_modes": _parse_mode_counts(out_dir),
        "paths": int(totals["path_cat"]), "r2_bond_entries": int(totals["r2_bond"]),
        "dist1": int(totals["dist1_atoms"]), "dist2": int(totals["dist2_atoms"]),
        "members": {k: C.sha256_file(out_dir / f"{k}.npy") for k in LAYOUT},
        "labels_member_sha256": C.sha256_file(out_dir / "labels.npy"),
        "build_seconds": float(time.time() - started), "workers": int(workers),
        "utc": C.now_utc(),
    }
    if name == "pcba" and limit is None:
        meta["source_rows_sha256"] = {
            "fit": C.array_sha256(spec["rows"]["fit"]),
            "eval": C.array_sha256(spec["rows"]["eval"])}
    C.write_json(out_dir / "meta.json", meta)
    for path in shard_files:
        path.unlink()
    (out_dir / "shards").rmdir()
    _PAYLOAD.pop(name, None)
    return meta


def _parse_mode_counts(base: Path) -> dict[str, int]:
    path = Path(base) / "parse_mode.npy"
    if not path.is_file():
        return {}
    values = np.asarray(np.load(path, mmap_mode="r"))
    uniq, counts = np.unique(values, return_counts=True)
    return {str(int(u)): int(c) for u, c in zip(uniq, counts)}


def load(name: str, data_dir: Path | None = None) -> dict[str, Any]:
    """Load one cache for training (memmapped) with its metadata."""
    base = Path(data_dir or C.DATA_DIR) / name
    meta = C.read_json(base / "meta.json")
    arrays = {key: np.load(base / f"{key}.npy", mmap_mode="r") for key in LAYOUT}
    labels = np.load(base / "labels.npy", mmap_mode="r")
    return {"name": name, "meta": meta, "arrays": arrays, "labels": labels, "dir": base}


def verify(name: str, data_dir: Path | None = None) -> dict[str, Any]:
    """Re-hash every cache member and re-check the split/label identities."""
    base = Path(data_dir or C.DATA_DIR) / name
    meta = C.read_json(base / "meta.json")
    members = {k: C.sha256_file(base / f"{k}.npy") for k in LAYOUT}
    bad = [k for k in LAYOUT if members[k] != meta["members"][k]]
    labels_sha = C.sha256_file(base / "labels.npy")
    return {"members_ok": not bad, "bad_members": bad,
            "labels_ok": labels_sha == meta["labels_member_sha256"],
            "rows": int(meta["rows"]),
            "fit_plus_eval": int(meta["fit_rows"] + meta["eval_rows"]),
            "labels_sha256": labels_sha}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["zinc", "pcba"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    out = Path(args.out) if args.out else (C.DATA_DIR / args.dataset)
    meta = build(args.dataset, out, workers=args.workers, limit=args.limit)
    print(C.jsonable({k: meta[k] for k in ("dataset", "rows", "atoms", "bonds", "paths",
                                           "r2_bond_entries", "dist1", "dist2",
                                           "build_seconds", "atom_dims", "bond_dims")}))


if __name__ == "__main__":
    main()
