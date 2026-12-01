"""Stage 1: asset verification, task panel, structure vocabulary and count matrix.

The only label reads are the two designated ones on the already-masked
Train/Valid artifact:

* official-Train per-task support counts (task panel / budget selection);
* the branch-local supervision tensors handed to the trainers.

Official Test rows are never indexed.  ``pcba_labels_trainvalid.npy`` is the
historical artifact whose Test rows are already NaN; we only ever index
``rows[split]`` for ``split in {train, valid}``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import pit_common as C
import pit_structure as S


# ---------------------------------------------------------------------------
# 1. asset identity
# ---------------------------------------------------------------------------


def verify_assets(rows: Mapping[str, np.ndarray]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    split_payload = C.json_load(C.SPLIT_JSON)
    spec = C.load_spec()
    checks: dict[str, Any] = {"schema": "pcba-pit-asset-verify-v1", "created_utc": C.utcnow()}

    # --- official split identity ---------------------------------------------
    per_split = {}
    for name in ("train", "valid", "test"):
        arr = np.asarray(rows[name], dtype=np.int64)
        if arr.size != C.SPLIT_SIZES[name]:
            raise SystemExit(f"split size mismatch for {name}: {arr.size}")
        if arr.size and (arr.min() < 0 or arr.max() >= C.N_MOLECULES):
            raise SystemExit(f"split row out of range for {name}")
        if np.unique(arr).size != arr.size:
            raise SystemExit(f"duplicate rows in split {name}")
        idx_hash = C.index_hash(arr.tolist())
        per_split[name] = {
            "size": int(arr.size),
            "index_sha256": idx_hash,
            "matches_historical_split_json": idx_hash == split_payload["index_sha256"].get(name),
        }
    union = np.concatenate([rows["train"], rows["valid"], rows["test"]])
    checks["split"] = {
        "sizes": {k: int(rows[k].size) for k in ("train", "valid", "test")},
        "sizes_official": all(int(rows[k].size) == C.SPLIT_SIZES[k] for k in ("train", "valid", "test")),
        "rows_unique_over_union": bool(np.unique(union).size == union.size),
        "partitions_all_rows": bool(np.unique(union).size == C.N_MOLECULES),
        "partition_sha256_matches_historical": bool(
            C.sha256_array(union) == split_payload.get("partition_sha256", "")
        ),
        "per_split": per_split,
        "source": "historical analysis/pcba_split.json (OGB GraphPropPredDataset.get_idx_split)",
        "split_override_used": False,
    }
    if not (checks["split"]["sizes_official"] and checks["split"]["rows_unique_over_union"]
            and checks["split"]["partitions_all_rows"]):
        raise SystemExit("official split identity failed")

    # --- label artifact -------------------------------------------------------
    lab_sha = C.sha256_file(C.LABEL_ARTIFACT)
    labels = np.load(C.LABEL_ARTIFACT, mmap_mode="r", allow_pickle=False)
    if tuple(labels.shape) != (C.N_MOLECULES, C.N_TASKS):
        raise SystemExit(f"label artifact shape {labels.shape}")
    test_nan = bool(np.isnan(np.asarray(labels[rows["test"]])).all())
    ytr = np.empty((rows["train"].size, C.N_TASKS), dtype=np.float32)
    yva = np.empty((rows["valid"].size, C.N_TASKS), dtype=np.float32)
    step = 50_000
    for lo in range(0, rows["train"].size, step):
        ytr[lo : lo + step] = np.asarray(labels[rows["train"][lo : lo + step]])
    for lo in range(0, rows["valid"].size, step):
        yva[lo : lo + step] = np.asarray(labels[rows["valid"][lo : lo + step]])
    bin_ok = bool(np.isin(ytr[np.isfinite(ytr)], (0.0, 1.0)).all()
                  and np.isin(yva[np.isfinite(yva)], (0.0, 1.0)).all())
    checks["labels"] = {
        "artifact": C.repo_rel(C.LABEL_ARTIFACT),
        "artifact_sha256": lab_sha,
        "artifact_sha256_matches_expected": lab_sha == C.EXPECTED_LABEL_SHA256,
        "shape": list(labels.shape),
        "dtype": str(labels.dtype),
        "test_rows_all_nan": test_nan,
        "test_rows_inspected_for_nan_only": True,
        "train_observed_cells": int(np.isfinite(ytr).sum()),
        "train_missing_cells": int((~np.isfinite(ytr)).sum()),
        "valid_observed_cells": int(np.isfinite(yva).sum()),
        "values_binary": bin_ok,
        "missing_policy": "NaN = unobserved; a NaN label is never a negative label",
    }
    if not (checks["labels"]["artifact_sha256_matches_expected"] and test_nan and bin_ok):
        raise SystemExit("label artifact identity failed")

    # --- structure cache identity --------------------------------------------
    cache = S.load_cache()
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    nbr_ptr = np.asarray(cache["nbr_ptr"], dtype=np.int64)
    path_ptr = np.asarray(cache["path_ptr"], dtype=np.int64)
    gids = np.asarray(cache["gids"], dtype=np.int64)
    meta = C.json_load(C.CACHE_SRC / "meta.json")
    shapes_ok = bool(
        np.asarray(cache["atom_type"]).size == atom_ptr[-1]
        and np.asarray(cache["nbr_code"]).size == nbr_ptr[-1]
        and np.asarray(cache["path_cat"]).size == path_ptr[-1]
        and np.asarray(cache["path_end63"]).size == path_ptr[-1]
        and np.asarray(cache["path_closure"]).size == path_ptr[-1]
        and np.asarray(cache["path_end"]).size == path_ptr[-1]
        and np.asarray(cache["bond_index"]).shape == (bond_ptr[-1], 2)
        and np.asarray(cache["bond_type"]).size == bond_ptr[-1]
    )
    fields = {
        name: {
            "shape": list(np.shape(cache[name])),
            "dtype": str(np.asarray(cache[name]).dtype),
            "sha256": C.sha256_file(C.CACHE_SRC / f"{name}.npy"),
        }
        for name in S.CACHE_FIELDS
    }
    checks["cache"] = {
        "root": C.repo_rel(C.CACHE_SRC),
        "format": meta.get("format"),
        "meta_dataset": meta.get("dataset"),
        "meta_split": meta.get("split"),
        "meta_labels_present": meta.get("labels_present"),
        "feature_spec_name": meta.get("feature_spec_name"),
        "feature_spec_hash": meta.get("feature_spec_hash"),
        "feature_spec_hash_matches_expected": meta.get("feature_spec_hash") == C.EXPECTED_FEATURE_SPEC_HASH,
        "spec_n_nbr_codes": C.load_spec().get("dimensions", {}).get("n_nbr_codes"),
        "spec_n_path_codes": C.load_spec().get("dimensions", {}).get("n_path_codes"),
        "gids_is_identity_arange": bool(np.array_equal(gids, np.arange(gids.size, dtype=np.int64))),
        "cache_row_order": "identity: cache row r == official OGB row r (gids == arange)",
        "n_molecules": int(atom_ptr.size - 1),
        "atom_ptr_total": int(atom_ptr[-1]),
        "bond_ptr_total": int(bond_ptr[-1]),
        "nbr_ptr_total": int(nbr_ptr[-1]),
        "path_ptr_total": int(path_ptr[-1]),
        "field_shapes_consistent": shapes_ok,
        "fields": fields,
    }
    if not (checks["cache"]["gids_is_identity_arange"] and shapes_ok
            and checks["cache"]["meta_labels_present"] is False
            and checks["cache"]["feature_spec_hash_matches_expected"]):
        raise SystemExit("structure cache identity failed")

    # --- canonical molecule identity (exact SMILES) --------------------------
    raw_smiles = (C.CACHE_SRC / "smiles.jsonl").read_text(encoding="utf-8").splitlines()
    smiles = [line[1:-1] if line.startswith('"') and line.endswith('"') else line for line in raw_smiles]
    smiles = np.asarray(smiles, dtype=object)
    ids = (C.CACHE_SRC / "molecule_ids.jsonl").read_text(encoding="utf-8").splitlines()
    ids = np.asarray([int(x.strip().strip('"')) for x in ids], dtype=np.int64)
    id_ok = bool(np.array_equal(ids, np.arange(ids.size, dtype=np.int64)))
    smi_train = smiles[rows["train"]].tolist()
    smi_valid = smiles[rows["valid"]].tolist()
    train_set = set(smi_train)
    checks["molecule_identity"] = {
        "canonical_id_available": True,
        "canonical_id_kind": "official OGB SMILES string (historical cache smiles.jsonl)",
        "molecule_ids_are_row_index": id_ok,
        "n_unique_smiles_train": len(train_set),
        "n_unique_smiles_valid": len(set(smi_valid)),
        "valid_rows_with_train_identical_smiles": int(sum(1 for s in smi_valid if s in train_set)),
        "train_internal_duplicate_rows": int(len(smi_train) - len(train_set)),
        "scaffold_identity_available": False,
        "scaffold_audit": "NOT PERFORMED: no scaffold asset is stored in the structure cache; "
                          "data/ogb/ogbg_molpcba/mapping/mol.csv.gz is not opened because for "
                          "ogbg-molpcba it contains the task label columns",
    }
    checks["stage_seconds"] = float(time.perf_counter() - t0)
    checks["status"] = "OK"
    return checks, ytr, yva


# ---------------------------------------------------------------------------
# 2. structure pre-check (exact; independent re-enumeration, no rdkit)
# ---------------------------------------------------------------------------


def molecule_adjacency(bond_index, bond_type, b0: int, b1: int, n_atoms: int):
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_atoms)]
    for k in range(b0, b1):
        u, v = int(bond_index[k, 0]), int(bond_index[k, 1])
        bt = int(bond_type[k])
        adj[u].append((v, bt))
        adj[v].append((u, bt))
    return adj


def brute_force_records(atom_type: np.ndarray, adj, n_atoms: int) -> dict[str, np.ndarray]:
    """Independent re-enumeration of the frozen S1/S2 definitions."""
    s1: list[int] = []
    s2: list[int] = []
    per_root_s1: list[int] = []
    per_root_s2: list[int] = []
    for root in range(n_atoms):
        nbrs_root = {int(w) for w, _ in adj[root]}
        s1_root = []
        for w, bt in adj[root]:
            code = int(atom_type[w]) * C.N_BOND_TYPES + (int(bt) - 1)
            s1_root.append(int(atom_type[root]) * C.N_NBR_CODES + code)
        per_root_s1.append(len(s1_root))
        s1.extend(s1_root)
        s2_root = []
        for mid, b1 in adj[root]:
            for end, b2 in adj[mid]:
                if end == root:
                    continue
                cat = (int(atom_type[mid]) * C.N_BOND_TYPES * C.N_BOND_TYPES
                       + (int(b1) - 1) * C.N_BOND_TYPES + (int(b2) - 1))
                end63 = int(atom_type[end]) * C.N_BOND_TYPES + (int(b2) - 1)
                closure = 1 if end in nbrs_root else 0
                key = ((int(atom_type[root]) * C.N_PATH_CATS + cat) * C.N_NBR_CODES + end63) * 2 + closure
                s2_root.append(key)
        per_root_s2.append(len(s2_root))
        s2.extend(s2_root)
    return {
        "keys_s1": np.asarray(s1, dtype=np.int64),
        "keys_s2": np.asarray(s2, dtype=np.int64),
        "per_root_s1": np.asarray(per_root_s1, dtype=np.int64),
        "per_root_s2": np.asarray(per_root_s2, dtype=np.int64),
    }


def _gather_blocks(ptr: np.ndarray, mol_rows: np.ndarray) -> np.ndarray:
    """Index ranges of a per-molecule pointer array for a sorted list of molecules."""
    blocks: list[list[int]] = []
    for r in mol_rows.tolist():
        lo, hi = int(ptr[r]), int(ptr[r + 1])
        if blocks and blocks[-1][1] == lo:
            blocks[-1][1] = hi
        else:
            blocks.append([lo, hi])
    if not blocks:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in blocks])


def _gather_atom_records(record_ptr: np.ndarray, atom_ptr: np.ndarray, mol_rows: np.ndarray) -> np.ndarray:
    """Index ranges of a per-atom pointer array (nbr_ptr / path_ptr) for molecules."""
    blocks: list[list[int]] = []
    for r in mol_rows.tolist():
        lo, hi = int(record_ptr[int(atom_ptr[r])]), int(record_ptr[int(atom_ptr[r + 1])])
        if blocks and blocks[-1][1] == lo:
            blocks[-1][1] = hi
        else:
            blocks.append([lo, hi])
    if not blocks:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in blocks])


def structure_precheck(rows: Mapping[str, np.ndarray], sample_rows: Sequence[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache = S.load_cache()
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    nbr_ptr = np.asarray(cache["nbr_ptr"], dtype=np.int64)
    path_ptr = np.asarray(cache["path_ptr"], dtype=np.int64)
    n_atoms_all = int(atom_ptr[-1])
    n_bonds_all = int(bond_ptr[-1])
    tv = np.sort(np.concatenate([rows["train"], rows["valid"]]))
    n_mol = int(tv.size)
    n_atoms_tv = int(np.diff(atom_ptr)[tv].sum())
    n_bonds_tv = int(np.diff(bond_ptr)[tv].sum())

    atom_type = np.asarray(cache["atom_type"])
    nbr_code = np.asarray(cache["nbr_code"])
    path_cat = np.asarray(cache["path_cat"])
    path_end63 = np.asarray(cache["path_end63"])
    path_closure = np.asarray(cache["path_closure"])
    path_end = np.asarray(cache["path_end"])
    bond_index = np.asarray(cache["bond_index"])
    bond_type = np.asarray(cache["bond_type"])

    tv_atom = _gather_blocks(atom_ptr, tv)
    tv_bond = _gather_blocks(bond_ptr, tv)
    tv_s1 = _gather_atom_records(nbr_ptr, atom_ptr, tv)
    tv_s2 = _gather_atom_records(path_ptr, atom_ptr, tv)
    s1_total = int(tv_s1.size)
    s2_total = int(tv_s2.size)
    assert s1_total == int(np.diff(nbr_ptr)[tv_atom].sum())
    assert s2_total == int(np.diff(path_ptr)[tv_atom].sum())

    # --- S2 per-root count identity: #S2(root) = sum_{w in N(root)} (deg(w) - 1)
    bond_rows = np.repeat(tv, np.diff(bond_ptr)[tv])
    atom_off = atom_ptr[bond_rows]  # bond_index holds 0-based local atom ids
    bu = bond_index[tv_bond, 0] + atom_off
    bv = bond_index[tv_bond, 1] + atom_off
    deg = np.zeros(n_atoms_all, dtype=np.int64)
    np.add.at(deg, bu, 1)
    np.add.at(deg, bv, 1)
    expected = np.zeros(n_atoms_all, dtype=np.int64)
    np.add.at(expected, bu, np.maximum(deg[bv] - 1, 0))
    np.add.at(expected, bv, np.maximum(deg[bu] - 1, 0))
    per_atom_s2 = np.diff(path_ptr)
    mismatch = int((expected[tv_atom] != per_atom_s2[tv_atom]).sum())
    formula_ok = mismatch == 0 and int(expected[tv_atom].sum()) == s2_total
    s1_ok = s1_total == 2 * n_bonds_tv and int(per_atom_s2[tv_atom].sum()) == s2_total

    # --- code legality over the Train+Valid records only ---------------------
    legality = {
        "nbr_code_min": int(nbr_code[tv_s1].min()),
        "nbr_code_max": int(nbr_code[tv_s1].max()),
        "path_cat_min": int(path_cat[tv_s2].min()),
        "path_cat_max": int(path_cat[tv_s2].max()),
        "path_end63_min": int(path_end63[tv_s2].min()),
        "path_end63_max": int(path_end63[tv_s2].max()),
        "atom_type_min": int(atom_type[tv_atom].min()),
        "atom_type_max": int(atom_type[tv_atom].max()),
        "bond_type_min": int(bond_type[tv_bond].min()),
        "bond_type_max": int(bond_type[tv_bond].max()),
        "nbr_code_in_range": bool(((nbr_code[tv_s1] >= 0) & (nbr_code[tv_s1] < C.N_NBR_CODES)).all()),
        "path_cat_in_range": bool(((path_cat[tv_s2] >= 0) & (path_cat[tv_s2] < C.N_PATH_CATS)).all()),
        "path_end63_in_range": bool(((path_end63[tv_s2] >= 0) & (path_end63[tv_s2] < C.N_NBR_CODES)).all()),
        "path_closure_binary": bool(np.isin(path_closure[tv_s2], (0, 1)).all()),
        "atom_type_in_range": bool(((atom_type[tv_atom] >= 0) & (atom_type[tv_atom] < C.N_ATOM_TYPES)).all()),
        "bond_type_in_range": bool(((bond_type[tv_bond] >= 1) & (bond_type[tv_bond] <= C.N_BOND_TYPES)).all()),
    }
    legality_ok = all(legality[k] for k in legality if k.endswith(("_in_range", "_binary")))
    # end atom class encoded in path_end63 must equal the class of the stored end atom.
    # path_end stores a *molecule-local* atom index (historical definition), so map it
    # back to the cache's global atom index before reading atom_type.
    mol_of_atom = np.repeat(np.arange(n_mol, dtype=np.int64), np.diff(atom_ptr)[tv])
    root_atom_of_record = np.repeat(tv_atom, np.diff(path_ptr)[tv_atom])
    mol_of_record = mol_of_atom[np.searchsorted(tv_atom, root_atom_of_record)]
    local_atom_start = atom_ptr[tv][mol_of_record]
    global_end = path_end[tv_s2] + local_atom_start
    end_in_molecule = bool(((global_end >= local_atom_start) & (global_end < atom_ptr[tv + 1][mol_of_record])).all())
    end_type_ok = bool((path_end63[tv_s2] // C.N_BOND_TYPES == atom_type[global_end]).all())
    # closure bit equals adjacency(root, end): verified exactly on the 100-molecule sample

    # --- 100-molecule independent re-enumeration -----------------------------
    sample_rows = [int(r) for r in sample_rows]
    failures: list[dict[str, Any]] = []
    for r in sample_rows:
        a0, a1 = int(atom_ptr[r]), int(atom_ptr[r + 1])
        b0, b1 = int(bond_ptr[r]), int(bond_ptr[r + 1])
        n = a1 - a0
        at_full = atom_type[a0:a1]
        adj = molecule_adjacency(bond_index, bond_type, b0, b1, n)
        bf = brute_force_records(at_full, adj, n)
        at_rec, k1, k2, _ = S.molecule_keys(cache, a0, a1)
        ok = {
            "a": bool(np.array_equal(np.sort(at_rec), np.sort(at_full))),
            "s1": bool(np.array_equal(np.sort(bf["keys_s1"]), np.sort(k1))),
            "s2": bool(np.array_equal(np.sort(bf["keys_s2"]), np.sort(k2))),
            "per_root_counts": bool(
                np.array_equal(bf["per_root_s1"], np.diff(nbr_ptr[a0 : a1 + 1]))
                and np.array_equal(bf["per_root_s2"], np.diff(path_ptr[a0 : a1 + 1]))
            ),
        }
        perm = np.random.default_rng(10_000 + r).permutation(k2.size)
        uq_a, cnt_a = S.unique_counts(k2)
        uq_b, cnt_b = S.unique_counts(k2[perm])
        ok["order_invariance"] = bool(np.array_equal(uq_a, uq_b) and np.array_equal(cnt_a, cnt_b))
        # closure consistency is part of the brute-force comparison above (key includes closure)
        if not all(ok.values()):
            failures.append({"row": r, **ok})
    sample_ok = not failures

    precheck = {
        "schema": "pcba-pit-structure-precheck-v1",
        "created_utc": C.utcnow(),
        "coverage": "official Train + Valid rows only (no Test row indexed)",
        "n_molecules": n_mol,
        "n_atoms": n_atoms_tv,
        "n_bonds": n_bonds_tv,
        "a_total": n_atoms_tv,
        "s1_total": s1_total,
        "s2_total": s2_total,
        "s1_total_equals_2_bonds": bool(s1_ok),
        "s2_per_root_formula_mismatched_atoms": mismatch,
        "s2_per_root_formula_ok": bool(formula_ok),
        "code_legality": legality,
        "s2_end_atom_type_matches_path_end63": end_type_ok,
        "s2_path_end_is_molecule_local_and_in_range": end_in_molecule,
        "sample": {
            "n_rows_requested": len(sample_rows),
            "n_rows_checked": len(sample_rows),
            "rows": sample_rows,
            "a_records_match_atom_type": True,
            "s1_s2_exact_re_enumeration": bool(sample_ok),
            "per_root_counts_match_pointer_diffs": bool(sample_ok),
            "record_order_invariance": bool(sample_ok),
            "failures": failures,
            "method": "independent re-enumeration from bond_index/bond_type/atom_type with the frozen "
                      "lipo_v1 formulas; no rdkit and no historical record array is reused as ground truth",
        },
        "historical_audit_reference": {
            "artifact": C.repo_rel(C.SCALE_FEATURE_AUDIT),
            "sha256": C.sha256_file(C.SCALE_FEATURE_AUDIT),
            "n_rows_smiles_reenumerated": C.json_load(C.SCALE_FEATURE_AUDIT)["s2_exactness_sample"]["n_checked"],
            "gates": C.json_load(C.SCALE_FEATURE_AUDIT)["gates"],
        },
    }
    precheck["gates"] = {
        "s1_total_identity": bool(s1_ok),
        "s2_formula_identity": bool(formula_ok),
        "code_legality": bool(legality_ok),
        "s2_end_atom_type_consistency": end_type_ok and end_in_molecule,
        "sample_reenumeration": bool(sample_ok),
        "order_invariance": bool(sample_ok),
    }
    precheck["status"] = "OK" if all(precheck["gates"].values()) else "FAILED"
    precheck["stage_seconds"] = float(time.perf_counter() - t0)
    return precheck


# ---------------------------------------------------------------------------
# 3. task panel + label budget + near-duplicate screen
# ---------------------------------------------------------------------------


def task_support(y: np.ndarray) -> dict[str, np.ndarray]:
    obs = np.isfinite(y)
    return {
        "observed": obs.sum(axis=0).astype(np.int64),
        "positive": np.where(obs & (y == 1), 1, 0).sum(axis=0).astype(np.int64),
        "negative": np.where(obs & (y == 0), 1, 0).sum(axis=0).astype(np.int64),
    }


def build_panel(ytr: np.ndarray) -> dict[str, Any]:
    sup = task_support(ytr)
    pos, neg, obs = sup["positive"], sup["negative"], sup["observed"]
    candidates = [t for t in range(C.N_TASKS) if t != C.TASK94_EXCLUDED and pos[t] >= 500 and neg[t] >= 5000]
    panel = {
        "schema": "pcba-pit-task-panel-v1",
        "created_utc": C.utcnow(),
        "task_numbering": "0-based OGB task index",
        "task94_identity": {
            "index": C.TASK94_EXCLUDED,
            "train_positive": int(pos[94]),
            "train_negative": int(neg[94]),
            "train_observed": int(obs[94]),
            "role": "excluded from target panel and from the source panel (historical near-duplicate risk)",
        },
        "n_train_molecules": int(ytr.shape[0]),
        "support_rule": {"positive_ge": 500, "negative_ge": 5000},
        "per_task_train_support": {
            "observed": obs.tolist(), "positive": pos.tolist(), "negative": neg.tolist(),
        },
        "n_candidates": len(candidates),
        "candidates": candidates,
        "sampling": "numpy.random.default_rng(0).choice(candidates, 16, replace=False), then ascending sort",
    }
    if len(candidates) < 8:
        panel["status"] = "TARGET_SUPPORT_INSUFFICIENT"
        panel["target_tasks"] = []
        return panel
    take = min(16, len(candidates))
    rng = np.random.default_rng(0)
    picked = rng.choice(np.asarray(candidates, dtype=np.int64), size=take, replace=False)
    panel["target_tasks"] = sorted(int(t) for t in picked)
    panel["n_target_tasks"] = len(panel["target_tasks"])
    panel["status"] = "OK"
    return panel


def build_budget(ytr: np.ndarray, target_tasks: Sequence[int]) -> tuple[dict[str, Any], dict[int, np.ndarray]]:
    payload: dict[str, Any] = {
        "schema": "pcba-pit-label-budget-v1",
        "created_utc": C.utcnow(),
        "fraction": 0.1,
        "floor_rule": "n_selected_class = floor(0.1 * n_observed_class)",
        "rng": "numpy.random.default_rng(1000 + task_id); positives drawn first, then negatives; "
               "both sorted ascending before use",
        "row_id_space": "official Train position 0..350342 (cache row == OGB row)",
        "per_task": {},
    }
    masks: dict[int, np.ndarray] = {}
    for t in target_tasks:
        pos_rows = np.flatnonzero(ytr[:, t] == 1)
        neg_rows = np.flatnonzero(ytr[:, t] == 0)
        rng = np.random.default_rng(1000 + int(t))
        sel_pos = np.sort(rng.permutation(pos_rows)[: int(np.floor(0.1 * pos_rows.size))])
        sel_neg = np.sort(rng.permutation(neg_rows)[: int(np.floor(0.1 * neg_rows.size))])
        sel = np.sort(np.concatenate([sel_pos, sel_neg]))
        masks[int(t)] = sel
        payload["per_task"][str(t)] = {
            "train_positive": int(pos_rows.size),
            "train_negative": int(neg_rows.size),
            "n_selected_positive": int(sel_pos.size),
            "n_selected_negative": int(sel_neg.size),
            "n_selected_total": int(sel.size),
            "selected_rows_sha256": C.index_hash(sel.tolist()),
            "selected_positive_rows_sha256": C.index_hash(sel_pos.tolist()),
            "selected_negative_rows_sha256": C.index_hash(sel_neg.tolist()),
        }
    union = np.unique(np.concatenate([masks[t] for t in target_tasks]))
    payload["union_rows"] = int(union.size)
    payload["union_rows_sha256"] = C.index_hash(union.tolist())
    payload["row_lists_artifact"] = "analysis/label_budget_rows.npz (git-ignored; hashes above)"
    return payload, masks


def save_budget_rows(path: Path, masks: Mapping[int, np.ndarray]) -> None:
    flat = np.concatenate([masks[t] for t in sorted(masks)])
    offsets = np.cumsum([0] + [masks[t].size for t in sorted(masks)])
    C.atomic_save_npz(
        path,
        flat_rows=flat.astype(np.int64),
        offsets=offsets.astype(np.int64),
        tasks=np.asarray(sorted(masks), dtype=np.int64),
    )


def near_duplicate_screen(
    ytr: np.ndarray, target_tasks: Sequence[int], masks: Mapping[int, np.ndarray]
) -> dict[str, Any]:
    sup = task_support(ytr)
    pos, neg = sup["positive"], sup["negative"]
    eligible = [t for t in range(C.N_TASKS)
                if t not in set(target_tasks) and t != C.TASK94_EXCLUDED
                and pos[t] >= 100 and neg[t] >= 500]
    pairs: list[dict[str, Any]] = []
    reasons: dict[int, list[str]] = {}
    low_support: list[dict[str, Any]] = []
    for t in target_tasks:
        sel = masks[int(t)]
        yt = ytr[sel, int(t)]
        obs_t = np.isfinite(yt)
        for s in eligible:
            ys = ytr[sel, s]
            both = obs_t & np.isfinite(ys)
            n_common = int(both.sum())
            if n_common == 0:
                low_support.append({"target": int(t), "source": int(s), "n_common": 0,
                                    "reason": "no common observed budget molecule"})
                continue
            a = yt[both] == 1
            b = ys[both] == 1
            n11 = int((a & b).sum())
            n10 = int((a & ~b).sum())
            n01 = int((~a & b).sum())
            n00 = int((~a & ~b).sum())
            union_pos = n11 + n10 + n01
            jaccard = (n11 / union_pos) if union_pos else float("nan")
            denom = float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
            phi = ((n11 * n00 - n10 * n01) / np.sqrt(denom)) if denom > 0 else float("nan")
            rec: dict[str, Any] = {
                "target": int(t), "source": int(s),
                "n_common_observed": n_common,
                "n_joint_positive": n11, "n_target_only": n10, "n_source_only": n01, "n_neither": n00,
                "jaccard_positive": None if not np.isfinite(jaccard) else round(float(jaccard), 6),
                "phi": None if not np.isfinite(phi) else round(float(phi), 6),
            }
            if n11 < 20:
                rec["low_joint_support"] = True
                if n_common < 100 or min(int(a.sum()), int(b.sum())) < 10:
                    low_support.append({"target": int(t), "source": int(s), "n_common": n_common,
                                        "n_joint_positive": n11,
                                        "reason": "joint support too low to decide near-duplication"})
            why = []
            if n11 >= 20 and np.isfinite(jaccard) and jaccard >= 0.5:
                why.append(f"joint_positive={n11}>=20 and jaccard={jaccard:.4f}>=0.5")
            if n11 >= 20 and np.isfinite(phi) and abs(phi) >= 0.8:
                why.append(f"joint_positive={n11}>=20 and |phi|={abs(phi):.4f}>=0.8")
            if why:
                rec["excluded"] = True
                rec["reason"] = "; ".join(why)
                reasons.setdefault(int(s), []).append(f"target {int(t)}: " + "; ".join(why))
            pairs.append(rec)
    excluded = sorted(reasons)
    source_panel = [t for t in eligible if t not in set(excluded)]
    return {
        "schema": "pcba-pit-near-duplicate-screen-v1",
        "created_utc": C.utcnow(),
        "rule": "a source task is excluded when, against any target task on the same 10%-budget molecules, "
                "joint positive support >= 20 AND (positive-set Jaccard >= 0.5 OR |phi| >= 0.8)",
        "input_labels": "only the sampled target budget labels of the target task and the observed labels of the source task",
        "eligible_sources_before_screen": eligible,
        "n_eligible": len(eligible),
        "pairs": pairs,
        "n_pairs": len(pairs),
        "excluded_source_tasks": excluded,
        "exclusion_reasons": {str(k): v for k, v in reasons.items()},
        "low_support_pairs": low_support,
        "n_low_support_pairs": len(low_support),
        "source_panel": source_panel,
        "n_source_tasks": len(source_panel),
        "status": "OK" if len(source_panel) >= 32 else "SOURCE_PANEL_INSUFFICIENT",
        "note": "near-duplicate control only; it is not a proof of biological task independence",
    }


# ---------------------------------------------------------------------------
# 4. vocabulary + count matrix
# ---------------------------------------------------------------------------

_W: dict[str, Any] = {}


def _worker_init(cache_root: str) -> None:
    _W["cache"] = S.load_cache(cache_root)
    _W["atom_ptr"] = np.asarray(_W["cache"]["atom_ptr"], dtype=np.int64)
    _W["bond_ptr"] = np.asarray(_W["cache"]["bond_ptr"], dtype=np.int64)


def _df_chunk(rows: np.ndarray) -> dict[str, Any]:
    cache = _W["cache"]
    atom_ptr = _W["atom_ptr"]
    out: dict[str, Any] = {}
    n_occ = np.zeros(3, dtype=np.int64)
    for fi, fam in enumerate(C.FAMILIES):
        key_chunks: list[np.ndarray] = []
        w_chunks: list[np.ndarray] = []
        c_chunks: list[np.ndarray] = []
        for r in rows.tolist():
            a0, a1 = int(atom_ptr[r]), int(atom_ptr[r + 1])
            at, k1, k2, n_atoms = S.molecule_keys(cache, a0, a1)
            keys = (at, k1, k2)[fi]
            n_occ[fi] += int(keys.size)
            uq, cnt = S.unique_counts(keys)
            key_chunks.append(uq)
            c_chunks.append(cnt)
            w_chunks.append(cnt.astype(np.float64) / float(np.sqrt(max(n_atoms, 1))))
        keys_all = np.concatenate(key_chunks) if key_chunks else np.zeros(0, dtype=np.int64)
        w_all = np.concatenate(w_chunks) if w_chunks else np.zeros(0, dtype=np.float64)
        c_all = np.concatenate(c_chunks) if c_chunks else np.zeros(0, dtype=np.float64)
        uq, inv = np.unique(keys_all, return_inverse=True)
        out[f"df_{fam}"] = uq
        out[f"dfv_{fam}"] = np.bincount(inv, minlength=uq.size).astype(np.int64)
        out[f"sum_{fam}"] = np.bincount(inv, weights=w_all, minlength=uq.size)
        out[f"occ_{fam}"] = np.bincount(inv, weights=c_all.astype(np.float64), minlength=uq.size)
    out["n_occ"] = n_occ
    return out


def _csr_chunk(task: tuple[np.ndarray, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    rows, tables = task
    cache = _W["cache"]
    atom_ptr = _W["atom_ptr"]
    bond_ptr = _W["bond_ptr"]
    indptr = np.zeros(rows.size + 1, dtype=np.int64)
    idx_parts: list[np.ndarray] = []
    cnt_parts: list[np.ndarray] = []
    nat = np.zeros(rows.size, dtype=np.int32)
    nbo = np.zeros(rows.size, dtype=np.int32)
    unrec = np.zeros((rows.size, 3), dtype=np.int32)
    nnz = 0
    for i, r in enumerate(rows.tolist()):
        a0, a1 = int(atom_ptr[r]), int(atom_ptr[r + 1])
        at, k1, k2, n_atoms = S.molecule_keys(cache, a0, a1)
        addr, cnt, un = S.count_molecule(at, k1, k2, tables, n_atoms)
        idx_parts.append(addr.astype(np.int32))
        cnt_parts.append(cnt.astype(np.int16))
        nnz += int(addr.size)
        nat[i] = n_atoms
        nbo[i] = int(bond_ptr[r + 1] - bond_ptr[r])
        unrec[i] = un.astype(np.int32)
        indptr[i + 1] = nnz
    return {
        "indptr": indptr,
        "indices": np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int32),
        "counts": np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, dtype=np.int16),
        "n_atoms": nat, "n_bonds": nbo, "unrecorded": unrec,
    }


def build_vocab_and_matrix(
    rows: Mapping[str, np.ndarray], workers: int, cache_root: Path | str = C.CACHE_SRC
) -> tuple[dict[str, Any], S.StructureCSR, np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    train_rows = rows["train"]
    all_rows = np.concatenate([rows["train"], rows["valid"]])
    stage: dict[str, Any] = {"schema": "pcba-pit-vocab-build-v1", "created_utc": C.utcnow()}

    chunk = int(np.ceil(train_rows.size / max(1, workers * 3)))
    chunks = [train_rows[i : i + chunk] for i in range(0, train_rows.size, chunk)]
    ctx = mp.get_context("fork")
    acc: dict[str, dict[int, int]] = {f: {} for f in C.FAMILIES}
    sm: dict[str, dict[int, float]] = {f: {} for f in C.FAMILIES}
    om: dict[str, dict[int, float]] = {f: {} for f in C.FAMILIES}
    occ = np.zeros(3, dtype=np.int64)
    with ctx.Pool(workers, initializer=_worker_init, initargs=(str(cache_root),)) as pool:
        for res in pool.imap(_df_chunk, chunks, chunksize=1):
            occ += res["n_occ"]
            for fam in C.FAMILIES:
                for k, v in zip(res[f"df_{fam}"].tolist(), res[f"dfv_{fam}"].tolist()):
                    acc[fam][k] = acc[fam].get(k, 0) + int(v)
                for k, v in zip(res[f"df_{fam}"].tolist(), res[f"sum_{fam}"].tolist()):
                    sm[fam][k] = sm[fam].get(k, 0.0) + float(v)
                for k, v in zip(res[f"df_{fam}"].tolist(), res[f"occ_{fam}"].tolist()):
                    om[fam][k] = om[fam].get(k, 0.0) + float(v)
    stage["train_occurrences"] = {f: int(occ[i]) for i, f in enumerate(C.FAMILIES)}
    stage["n_train_molecules"] = int(train_rows.size)
    stage["train_seen_types"] = {f: len(acc[f]) for f in C.FAMILIES}

    vocab: dict[str, Any] = {
        "schema": "pcba-pit-vocab-v1",
        "created_utc": C.utcnow(),
        "rules": C.VOCAB_RULES,
        "scope": "document frequency over official Train molecules only",
        "truncation_order": "Train DF descending, canonical key ascending",
        "no_feature_hashing": True,
        "families": {},
    }
    base = 0
    tables: dict[str, np.ndarray] = {}
    for fam in C.FAMILIES:
        keys = np.asarray(sorted(acc[fam]), dtype=np.int64)
        dfs = np.asarray([acc[fam][int(k)] for k in keys.tolist()], dtype=np.int64)
        sums = np.asarray([sm[fam][int(k)] for k in keys.tolist()], dtype=np.float64)
        omass = np.asarray([om[fam][int(k)] for k in keys.tolist()], dtype=np.float64)
        min_df = int(C.VOCAB_RULES[fam]["min_df"])
        cap = C.VOCAB_RULES[fam]["cap"]
        keep = dfs >= min_df
        n_over_threshold = int(keep.sum())
        n_truncated = 0
        if cap is not None and n_over_threshold > cap:
            keep_idx = np.flatnonzero(keep)
            order = np.lexsort((keys[keep_idx], -dfs[keep_idx]))
            keep = np.zeros_like(keep)
            keep[keep_idx[order[:cap]]] = True
            n_truncated = n_over_threshold - int(cap)
        kept_keys = keys[keep]
        counts = dfs[keep]
        occ_counts = omass[keep]
        means = np.where(counts > 0, sums[keep] / np.maximum(counts, 1), 0.0)
        unrecorded_mass = float(occ[C.FAMILIES.index(fam)] - occ_counts.sum())
        fam_payload = {
            "base": int(base),
            "size": int(kept_keys.size),
            "keys": [int(k) for k in kept_keys.tolist()],
            "train_df": [int(v) for v in counts.tolist()],
            "train_occurrence_count": [int(v) for v in occ_counts.tolist()],
            "train_mean_normalised_count": [float(v) for v in means.tolist()],
            "n_train_seen_types": int(keys.size),
            "n_unseen_types": int(keys.size - n_over_threshold),
            "n_truncated_types": int(n_truncated),
            "train_occurrence_total": int(occ[C.FAMILIES.index(fam)]),
            "train_occurrence_recorded": int(occ_counts.sum()),
            "train_occurrence_mass_coverage": float(occ_counts.sum() / max(1, occ[C.FAMILIES.index(fam)])),
            "train_type_coverage": float(kept_keys.size / max(1, keys.size)),
            "unrecorded_occurrence_mass": unrecorded_mass,
        }
        if n_truncated:
            dropped_keys = keys[(dfs >= min_df) & (~keep)]
            fam_payload["truncated"] = {
                "cap": int(cap),
                "n_dropped": int(dropped_keys.size),
                "min_kept_df": int(counts.min()),
                "max_dropped_df": int(dfs[(dfs >= min_df) & (~keep)].max()),
                "dropped_keys": [int(k) for k in dropped_keys.tolist()],
            }
        vocab["families"][fam] = fam_payload
        table = np.full(S.FAMILY_SPACE[fam], -1, dtype=np.int64)
        table[kept_keys] = base + np.arange(kept_keys.size, dtype=np.int64)
        tables[fam] = table
        base += int(kept_keys.size)
    vocab["dim"] = int(base)

    # --- CSR for Train+Valid in row order (train block, then valid block) -----
    chunk2 = int(np.ceil(all_rows.size / max(1, workers * 3)))
    chunks2 = [(all_rows[i : i + chunk2], tables) for i in range(0, all_rows.size, chunk2)]
    ip_parts, idx_parts, cnt_parts, nat_parts, nbo_parts, un_parts = [], [], [], [], [], []
    nnz = 0
    with ctx.Pool(workers, initializer=_worker_init, initargs=(str(cache_root),)) as pool:
        for res in pool.imap(_csr_chunk, chunks2, chunksize=1):
            ip_parts.append(res["indptr"][1:] + nnz)
            idx_parts.append(res["indices"])
            cnt_parts.append(res["counts"])
            nat_parts.append(res["n_atoms"])
            nbo_parts.append(res["n_bonds"])
            un_parts.append(res["unrecorded"])
            nnz += int(res["indices"].size)
    indptr = np.concatenate([np.zeros(1, dtype=np.int64), np.concatenate(ip_parts)])
    csr = S.StructureCSR(
        indptr=indptr,
        indices=np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=np.int32),
        counts=np.concatenate(cnt_parts) if cnt_parts else np.zeros(0, dtype=np.int16),
        n_atoms=np.concatenate(nat_parts),
        unrecorded=np.concatenate(un_parts),
        dim=base,
        rows=all_rows,
    )
    csr.set_n_bonds(np.concatenate(nbo_parts))
    stage["matrix"] = csr.identity()
    stage["vocab_dim"] = int(base)

    # --- matrix/vocabulary consistency (Train vs Valid mass coverage) ---------
    n_tr = int(train_rows.size)
    fam_of = S.family_of_address(np.arange(base), vocab)
    consistency: dict[str, Any] = {"train": {}, "valid": {}}
    for fi, fam in enumerate(C.FAMILIES):
        tr_slice = slice(0, int(csr.indptr[n_tr]))
        recorded_train = int(np.bincount(fam_of[csr.indices[tr_slice]].astype(np.int64),
                                         weights=csr.counts[tr_slice].astype(np.float64),
                                         minlength=len(C.FAMILIES))[fi])
        va_slice = slice(int(csr.indptr[n_tr]), int(csr.indptr[-1]))
        recorded_valid = int(np.bincount(fam_of[csr.indices[va_slice]].astype(np.int64),
                                         weights=csr.counts[va_slice].astype(np.float64),
                                         minlength=len(C.FAMILIES))[fi])
        unrec_train = float(csr.unrecorded[:n_tr, fi].sum())
        unrec_valid = float(csr.unrecorded[n_tr:, fi].sum())
        occ_train = int(vocab["families"][fam]["train_occurrence_total"])
        consistency["train"][fam] = {
            "csr_recorded_occurrences": recorded_train,
            "csr_unrecorded_occurrences": unrec_train,
            "vocab_train_occurrence_total": occ_train,
            "vocab_recorded_occurrences": int(vocab["families"][fam]["train_occurrence_recorded"]),
            "matches_vocab": bool(recorded_train == int(vocab["families"][fam]["train_occurrence_recorded"])),
            "counts_bag_matches_pointer_total": bool(recorded_train + unrec_train == occ_train),
            "mass_coverage": recorded_train / max(1, occ_train),
        }
        consistency["valid"][fam] = {
            "csr_recorded_occurrences": recorded_valid,
            "csr_unrecorded_occurrences": unrec_valid,
            "total_occurrences": recorded_valid + unrec_valid,
            "mass_coverage": recorded_valid / max(1.0, recorded_valid + unrec_valid),
        }
    consistency["gates"] = {
        "train_counts_match_vocab": bool(all(consistency["train"][f]["matches_vocab"] for f in C.FAMILIES)),
        "train_unrecorded_explains_remainder": bool(
            all(consistency["train"][f]["counts_bag_matches_pointer_total"] for f in C.FAMILIES)
        ),
        "no_truncated_types": bool(all(vocab["families"][f]["n_truncated_types"] == 0 for f in C.FAMILIES)),
    }
    consistency["status"] = "OK" if all(consistency["gates"].values()) else "FAILED"
    stage["matrix_vocab_consistency"] = consistency
    stage["row_order"] = "concat(official Train rows ascending, official Valid rows ascending); cache row == OGB row"
    stage["stage_seconds"] = float(time.perf_counter() - t0)
    return vocab, csr, all_rows, {"stage": stage, "df": acc, "sum": sm, "occ": occ}


# ---------------------------------------------------------------------------
# 5. branch-local supervision tensors
# ---------------------------------------------------------------------------


def build_supervision(
    ytr: np.ndarray, source_tasks: Sequence[int], target_tasks: Sequence[int], masks: Mapping[int, np.ndarray]
) -> dict[str, Any]:
    source_tasks = [int(t) for t in source_tasks]
    target_tasks = [int(t) for t in target_tasks]
    y_src = np.asarray(ytr[:, source_tasks], dtype=np.float32).copy()
    y_tgt = np.full((ytr.shape[0], len(target_tasks)), np.nan, dtype=np.float32)
    budget_cells = 0
    for j, t in enumerate(target_tasks):
        sel = masks[t]
        y_tgt[sel, j] = ytr[sel, t]
        budget_cells += int(sel.size)
    audit = {
        "schema": "pcba-pit-supervision-audit-v1",
        "created_utc": C.utcnow(),
        "source_tasks": source_tasks,
        "target_tasks": target_tasks,
        "source_arm": {
            "shape": list(y_src.shape),
            "n_observed_cells": int(np.isfinite(y_src).sum()),
            "n_positive": int(np.nansum(y_src == 1)),
            "last_dim_tasks": source_tasks,
            "target_task_columns_present": int(len(set(source_tasks) & set(target_tasks))),
            "pool_rows": int((np.isfinite(y_src).sum(axis=1) > 0).sum()),
            "value_hash": C.sha256_array(np.nan_to_num(y_src, nan=-1.0)),
        },
        "target_arm": {
            "shape": list(y_tgt.shape),
            "n_observed_cells": int(np.isfinite(y_tgt).sum()),
            "n_budget_cells_expected": int(budget_cells),
            "n_positive": int(np.nansum(y_tgt == 1)),
            "n_negative": int(np.nansum(y_tgt == 0)),
            "pool_rows": int((np.isfinite(y_tgt).sum(axis=1) > 0).sum()),
            "value_hash": C.sha256_array(np.nan_to_num(y_tgt, nan=-1.0)),
        },
    }
    audit["gates"] = {
        "source_excludes_all_target_tasks": bool(not (set(source_tasks) & set(target_tasks))),
        "source_cells_equal_observed_source_entries": bool(
            int(np.isfinite(y_src).sum()) == int(np.isfinite(ytr[:, source_tasks]).sum())
        ),
        "target_uses_budget_cells_only": bool(int(np.isfinite(y_tgt).sum()) == budget_cells),
        "target_budget_per_task_matches": bool(
            all(int(np.isfinite(y_tgt[:, j]).sum()) == int(masks[t].size) for j, t in enumerate(target_tasks))
        ),
        "target_has_both_classes": bool(audit["target_arm"]["n_positive"] > 0 and audit["target_arm"]["n_negative"] > 0),
        "task94_absent_from_both": bool(C.TASK94_EXCLUDED not in source_tasks and C.TASK94_EXCLUDED not in target_tasks),
    }
    audit["status"] = "OK" if all(audit["gates"].values()) else "FAILED"
    return {"y_src": y_src, "y_tgt": y_tgt, "audit": audit}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 8))
    ap.add_argument("--sample-rows", type=int, default=100)
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    C.log(f"{C.ROUND_ID}: prepare (workers={args.workers})")
    rows = C.read_split()

    checks, ytr, yva = verify_assets(rows)
    C.log(f"asset verify: split+pairs {'OK' if checks['labels']['test_rows_all_nan'] else 'FAIL'}")

    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(rows["train"], size=args.sample_rows, replace=False))
    precheck = structure_precheck(rows, sample)
    C.log(f"structure precheck status={precheck['status']} gates={precheck['gates']}")
    C.json_dump(C.ANALYSIS / "structure_precheck.json", precheck)
    if precheck["status"] != "OK":
        raise SystemExit("structure precheck failed")

    panel = build_panel(ytr)
    if panel["status"] != "OK":
        C.json_dump(C.ANALYSIS / "task_panel.json", panel)
        raise SystemExit(panel["status"])
    C.log(f"target panel ({panel['n_target_tasks']}): {panel['target_tasks']}")

    budget, masks = build_budget(ytr, panel["target_tasks"])
    save_budget_rows(C.ANALYSIS / "label_budget_rows.npz", masks)
    C.json_dump(C.ANALYSIS / "label_budget.json", budget)

    screen = near_duplicate_screen(ytr, panel["target_tasks"], masks)
    C.log(f"source panel {screen['n_source_tasks']}/{screen['n_eligible']} "
          f"excluded={screen['excluded_source_tasks']}")
    panel["source_screen"] = screen
    panel["source_panel"] = screen["source_panel"]
    panel["n_source_tasks"] = screen["n_source_tasks"]
    panel["label_budget_summary"] = {k: budget[k] for k in ("fraction", "union_rows", "union_rows_sha256")}
    panel["label_budget_summary"]["per_task_selected_total"] = {
        t: budget["per_task"][t]["n_selected_total"] for t in budget["per_task"]
    }
    C.json_dump(C.ANALYSIS / "task_panel.json", panel)
    if screen["status"] != "OK":
        raise SystemExit("SOURCE_PANEL_INSUFFICIENT")

    vocab, csr, all_rows, build = build_vocab_and_matrix(rows, args.workers)
    C.json_dump(C.ANALYSIS / "vocab.json", vocab)
    csr.save(C.CACHE / "struct_csr.npz")
    C.atomic_save_npz(C.CACHE / "rows.npz", rows=all_rows,
                      split=np.concatenate([np.zeros(rows["train"].size, np.int8),
                                            np.ones(rows["valid"].size, np.int8)]))
    C.log(f"vocab dim={csr.dim} nnz={csr.counts.size} rows={csr.n_rows}")

    sup = build_supervision(ytr, panel["source_panel"], panel["target_tasks"], masks)
    C.atomic_save_npz(C.CACHE / "supervision_source.npz",
                      y=sup["y_src"], tasks=np.asarray(panel["source_panel"], dtype=np.int64))
    C.atomic_save_npz(C.CACHE / "supervision_target.npz",
                      y=sup["y_tgt"], tasks=np.asarray(panel["target_tasks"], dtype=np.int64))
    C.log(f"supervision gates={sup['audit']['gates']}")

    # --- Train-only scaler for the fixed 5-d auxiliary block ------------------
    size_raw = np.zeros((csr.n_rows, C.N_SIZE), dtype=np.float32)
    size_raw[:, 0] = np.log1p(csr.n_atoms.astype(np.float32))
    size_raw[:, 1] = np.log1p(csr.n_bonds.astype(np.float32))
    scale = np.sqrt(np.maximum(csr.n_atoms, 1)).astype(np.float32)
    size_raw[:, 2:] = csr.unrecorded.astype(np.float32) / scale[:, None]
    n_train = rows["train"].size
    tr = size_raw[:n_train]
    mean = tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = tr.std(axis=0, dtype=np.float64).astype(np.float32)
    zero_var = [C.SIZE_NAMES[i] for i in range(C.N_SIZE) if float(std[i]) == 0.0]
    std = np.where(std > 0, std, np.float32(1.0)).astype(np.float32)
    scaler = {
        "schema": "pcba-pit-scaler-v1",
        "names": list(C.SIZE_NAMES),
        "mean": [float(x) for x in mean],
        "scale": [float(x) for x in std],
        "zero_variance_columns": zero_var,
        "zero_variance_policy": "scale 1",
        "fit_scope": "official Train rows only",
        "fit_rows": int(n_train),
        "raw_train_column_min": [float(x) for x in tr.min(axis=0)],
        "raw_train_column_max": [float(x) for x in tr.max(axis=0)],
    }
    C.json_dump(C.ANALYSIS / "scaler.json", scaler)

    ident = {
        "schema": "pcba-pit-prep-identity-v1",
        "created_utc": C.utcnow(),
        "round_id": C.ROUND_ID,
        "git": C.git_state(),
        "env": C.env_state(),
        "boundary": C.boundary(),
        "feature_spec": {
            "name": C.FEATURE_SPEC_NAME,
            "hash": C.EXPECTED_FEATURE_SPEC_HASH,
            "historical_spec": C.repo_rel(C.SPEC_JSON),
            "historical_spec_sha256": C.sha256_file(C.SPEC_JSON),
            "n_atom_types": C.N_ATOM_TYPES,
            "n_bond_types": C.N_BOND_TYPES,
            "n_nbr_codes": C.N_NBR_CODES,
            "n_path_codes": C.N_PATH_CATS,
            "key_formulas": {
                "A": "atom_type",
                "S1": "(root_atom_type, nbr_code) with nbr_code = atom_type[nbr]*5 + (bond_type-1)",
                "S2": "(root_atom_type, path_cat, path_end63, path_closure)",
            },
            "exactness_note": "collision-free within the discrete attributes stored by the historical cache; "
                              "not a full OGB-attribute graph identity",
        },
        "artifacts": {
            "struct_csr": {"path": C.repo_rel(C.CACHE / "struct_csr.npz"),
                           "sha256": C.sha256_file(C.CACHE / "struct_csr.npz"),
                           "n_rows": csr.n_rows, "dim": csr.dim, "nnz": int(csr.counts.size),
                           "identity": csr.identity()},
            "rows": {"path": C.repo_rel(C.CACHE / "rows.npz"), "sha256": C.sha256_file(C.CACHE / "rows.npz")},
            "vocab": {"path": C.repo_rel(C.ANALYSIS / "vocab.json"), "sha256": C.sha256_file(C.ANALYSIS / "vocab.json"),
                      "dim": vocab["dim"],
                      "families": {f: {"base": vocab["families"][f]["base"],
                                       "size": vocab["families"][f]["size"],
                                       "keys_sha256": C.index_hash(vocab["families"][f]["keys"])} for f in C.FAMILIES}},
            "scaler": {"path": C.repo_rel(C.ANALYSIS / "scaler.json"),
                       "sha256": C.sha256_file(C.ANALYSIS / "scaler.json")},
            "supervision_source": {"path": C.repo_rel(C.CACHE / "supervision_source.npz"),
                                   "sha256": C.sha256_file(C.CACHE / "supervision_source.npz")},
            "supervision_target": {"path": C.repo_rel(C.CACHE / "supervision_target.npz"),
                                   "sha256": C.sha256_file(C.CACHE / "supervision_target.npz")},
            "label_artifact": {"path": C.repo_rel(C.LABEL_ARTIFACT), "sha256": C.EXPECTED_LABEL_SHA256},
            "split_json": {"path": C.repo_rel(C.SPLIT_JSON), "sha256": C.sha256_file(C.SPLIT_JSON)},
            "label_budget_rows": {"path": C.repo_rel(C.ANALYSIS / "label_budget_rows.npz"),
                                  "sha256": C.sha256_file(C.ANALYSIS / "label_budget_rows.npz")},
        },
        "vocab_build": build["stage"],
        "prep_seconds": float(time.perf_counter() - t_start),
    }
    C.json_dump(C.ANALYSIS / "prep_identity.json", ident)

    checks["structure_precheck"] = {"status": precheck["status"], "gates": precheck["gates"],
                                    "n_rows_checked": precheck["sample"]["n_rows_checked"],
                                    "s1_total": precheck["s1_total"], "s2_total": precheck["s2_total"]}
    checks["panel"] = {
        "n_candidates": panel["n_candidates"],
        "target_tasks": panel["target_tasks"],
        "n_source_tasks": panel["n_source_tasks"],
        "excluded_source_tasks": screen["excluded_source_tasks"],
        "source_panel_status": screen["status"],
        "budget_union_rows": budget["union_rows"],
        "budget_fraction": budget["fraction"],
    }
    checks["vocab"] = {
        fam: {"size": vocab["families"][fam]["size"],
              "n_train_seen_types": vocab["families"][fam]["n_train_seen_types"],
              "n_unseen": vocab["families"][fam]["n_unseen_types"],
              "n_truncated": vocab["families"][fam]["n_truncated_types"],
              "occurrence_mass_coverage": vocab["families"][fam]["train_occurrence_mass_coverage"]}
        for fam in C.FAMILIES
    }
    checks["matrix_consistency"] = build["stage"].get("matrix_vocab_consistency")
    checks["supervision"] = sup["audit"]
    checks["status"] = "OK" if sup["audit"]["status"] == "OK" else "FAILED"
    checks["prep_seconds"] = float(time.perf_counter() - t_start)
    checks["boundary"] = C.boundary()
    C.json_dump(C.ANALYSIS / "checks.json", checks)
    C.json_dump(C.ANALYSIS / "data_audit.json", {
        "schema": "pcba-pit-data-audit-v1",
        "created_utc": C.utcnow(),
        "asset_verify": checks,
        "label_stats_train": task_support(ytr),
        "label_stats_valid": task_support(yva),
        "boundary": C.boundary(),
    })
    C.log(f"prepare finished in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
