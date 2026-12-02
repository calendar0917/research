"""Frozen structure registry preparation (ZINC).

Builds exact rooted R1/R2 identities for Official Train + Valid, the REAL group
mapping (top-7 Train R1 keys by occurrence + OTHER) and the matched NULL
mapping over exact R2 types.  Writes ``data/structure_registry.npz`` and
``analysis/structure_registry.json``.  Reads no labels.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

import skf_common as S
import skf_struct as ST


def _groups_from_mapping(ids: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    return np.asarray(mapping, dtype=np.int8)[np.asarray(ids, dtype=np.int64)]


def prepare(train_limit: int | None = None, workers: int | None = None,
            out_npz=None, out_json=None) -> dict:
    t0 = time.perf_counter()
    train = S.LD.load_cache("train")
    valid = S.LD.load_cache("valid")
    S.log(f"[registry] train atoms {int(train['atom_ptr'][-1])}, valid atoms {int(valid['atom_ptr'][-1])}")

    shared: dict = {"key_index": {}, "keys": []}
    id_train = ST.build_identities(train, workers=workers, limit=train_limit, shared=shared)
    S.log(f"[registry] train identities done in {time.perf_counter() - t0:.1f}s "
          f"({len(id_train['keys'])} keys)")
    t1 = time.perf_counter()
    n_train_keys = len(shared["keys"])
    id_valid = ST.build_identities(valid, workers=workers, shared=shared)
    S.log(f"[registry] valid identities done in {time.perf_counter() - t1:.1f}s "
          f"({len(shared['keys'])} keys, {len(shared['keys']) - n_train_keys} valid-only)")

    n_groups = S.N_STRUCTURE_GROUPS
    real_map, r1_counts = ST.real_registry(id_train["r1_id"], id_train["keys"], n_groups)

    # --- R1 -> R2 consistency (t must determine p) -------------------------
    n_all_keys = len(shared["keys"])
    r2_to_r1 = np.full(n_all_keys, -1, dtype=np.int64)
    conflicts = 0
    for r1, r2 in zip(id_train["r1_id"].tolist(), id_train["r2_id"].tolist()):
        prev = r2_to_r1[int(r2)]
        if prev < 0:
            r2_to_r1[int(r2)] = int(r1)
        elif prev != int(r1):
            conflicts += 1
    for r1, r2 in zip(id_valid["r1_id"].tolist(), id_valid["r2_id"].tolist()):
        prev = r2_to_r1[int(r2)]
        if prev < 0:
            r2_to_r1[int(r2)] = int(r1)
        elif prev != int(r1):
            conflicts += 1

    null_map, null_report = ST.null_registry(
        id_train["keys"], id_train["r1_id"], id_train["r2_id"], id_train["atom_mol"],
        real_map, r2_to_r1, n_groups)

    # --- group arrays ------------------------------------------------------
    train_real = _groups_from_mapping(id_train["r1_id"], real_map)
    valid_real = _groups_from_mapping(id_valid["r1_id"], real_map)

    seen = 0
    if null_map is None:
        null_resolved = None
    else:
        group_occ = null_report["chosen"]["group_occurrence"]
        null_resolved = ST.resolve_mapping(id_train["keys"], id_train["r2_id"],
                                           null_map, group_occ)
        extra = [i for i, v in enumerate(null_map) if v < 0]
        if extra:
            seen = len(extra)
            S.log(f"[registry] NULL: {seen} unseen-in-train R2 keys mapped by SHA256")
        else:
            seen = 0
    if null_resolved is None:
        train_null = np.zeros_like(train_real, dtype=np.int8)
        valid_null = np.zeros_like(valid_real, dtype=np.int8)
    else:
        train_null = _groups_from_mapping(id_train["r2_id"], null_resolved)
        valid_null = _groups_from_mapping(id_valid["r2_id"], null_resolved)

    # --- describe groups ---------------------------------------------------
    r1_key_count = len(id_train["keys"])
    desc = {"REAL": [], "NULL": []}
    r2_occ_train = np.bincount(id_train["r2_id"], minlength=r1_key_count)
    for name, per_atom, idr in (("REAL", train_real, id_train),
                                ("NULL", train_null, id_train)):
        for g in range(n_groups):
            sel = per_atom == g
            n_occ = int(sel.sum())
            mols = np.unique(idr["atom_mol"][sel])
            r2s = idr["r2_id"][sel]
            r1s = idr["r1_id"][sel]
            desc[name].append({
                "group": g,
                "occurrences": n_occ,
                "occurrence_share": float(n_occ / max(1, per_atom.size)),
                "molecules": int(mols.size),
                "distinct_r1_types": int(np.unique(r1s).size),
                "distinct_r2_types": int(np.unique(r2s).size),
                "r2_occurrence_top10": sorted(
                    (int(x) for x in r2_occ_train[np.unique(r2s)]), reverse=True)[:10],
            })
        r1_member = {}
        for g in range(n_groups):
            r1_member[g] = int(np.unique(id_train["r1_id"][per_atom == g]).size)
        desc[name + "_r1_types_per_group"] = [r1_member[g] for g in range(n_groups)]

    # top REAL keys by train occurrence (bytes hex for the record)
    order = sorted(range(r1_key_count), key=lambda i: (-int(r1_counts[i]), id_train["keys"][i]))
    top = [
        {"group": int(real_map[k]), "occurrences": int(r1_counts[k]),
         "key_sha256": S.sha256_bytes(id_train["keys"][k]), "key_len": len(id_train["keys"][k])}
        for k in order[: n_groups - 1]
    ]

    payload = {
        "r1_key_count": r1_key_count,
        "r2_key_count": len(id_train["keys"]),
        "train_key_count": int(n_train_keys),
        "train_atoms": int(id_train["n_atoms"]),
        "valid_atoms": int(id_valid["n_atoms"]),
        "r1_r2_conflicts": int(conflicts),
        "real_top_keys": top,
        "group_description": desc,
        "null": null_report,
        "null_unseen_in_train_r2_keys": int(seen),
        "null_available": bool(null_map is not None),
    }
    # keys are bytes; persist a digest only (full keys are large and label-free
    # but not needed downstream -- the id arrays are the frozen registry)
    key_digest = S.sha256_bytes(b"".join(id_train["keys"]))
    payload["train_key_digest"] = key_digest

    arrays = {
        "train_r1_id": id_train["r1_id"],
        "train_r2_id": id_train["r2_id"],
        "valid_r1_id": id_valid["r1_id"],
        "valid_r2_id": id_valid["r2_id"],
        "train_atom_mol": id_train["atom_mol"],
        "train_group_real": train_real,
        "train_group_null": train_null,
        "valid_group_real": valid_real,
        "valid_group_null": valid_null,
        "real_map": real_map,
        "null_map": (null_resolved if null_resolved is not None
                     else np.full(r1_key_count, -1, dtype=np.int8)),
    }
    npz_path = Path(out_npz) if out_npz else (S.DATA / "structure_registry.npz")
    S.ensure_dir(npz_path.parent)
    np.savez_compressed(npz_path, **arrays)
    payload["arrays"] = {k: S.array_hash(v) for k, v in arrays.items()}
    payload["npz"] = {"path": S.track_rel(npz_path), "sha256": S.sha256_file(npz_path)}
    payload["elapsed_seconds"] = float(time.perf_counter() - t0)
    json_path = Path(out_json) if out_json else (S.ANALYSIS / "structure_registry.json")
    S.write_json(json_path, payload)
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-npz", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    payload = prepare(args.limit, args.workers, args.out_npz, args.out_json)
    print(f"real_top_keys={len(payload['real_top_keys'])} null_available={payload['null_available']}")
    for g in payload["group_description"]["REAL"]:
        print(f"  REAL g{g}: occ={g['occurrences']} mols={g['molecules']} "
              f"r1={g['distinct_r1_types']} r2={g['distinct_r2_types']}")
    for g in payload["group_description"]["NULL"]:
        print(f"  NULL g{g}: occ={g['occurrences']} mols={g['molecules']} "
              f"r1={g['distinct_r1_types']} r2={g['distinct_r2_types']}")
    if payload["null"].get("chosen"):
        print("null chosen:", {k: payload["null"]["chosen"][k] for k in
                               ("j", "max_abs_share_diff", "reassigned_fraction",
                                "nonempty_groups", "group_share")})
    print("conflicts:", payload["r1_r2_conflicts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
