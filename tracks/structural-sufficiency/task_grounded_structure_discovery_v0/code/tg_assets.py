"""Label-free preflight: candidate structural types, Fit support, fixed folds.

Only Fit rows / Fit than one are used.  The candidate registry is frozen before
any OOF training or Dev intervention.  No label, no Dev prediction and no
Teacher quantity enters this file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import tg_common as C


def _fold_assignment(split: str) -> dict:
    x = C.load_x(split)
    fit = C.fit_index(split)
    fit_rows = np.asarray(x["row_id"], np.int64)[fit]
    scaf = C.scaffold_by_row(split)
    fit_scaf = np.asarray([scaf[int(r)] for r in fit_rows], dtype=object)
    unique = sorted(set(fit_scaf.tolist()))
    sizes = {s: int(np.sum(fit_scaf == s)) for s in unique}
    rng = np.random.default_rng(C.FOLD_SEED)
    order = rng.permutation(len(unique))
    fold_mol = np.zeros(C.N_FOLDS, np.int64)
    fold_scaf = np.zeros(C.N_FOLDS, np.int64)
    fold_by_scaf: dict[str, int] = {}
    for j in order:
        s = unique[int(j)]
        f = int(np.argmin(fold_mol))
        fold_by_scaf[s] = f
        fold_mol[f] += sizes[s]
        fold_scaf[f] += 1
    fold_by_row = {int(r): int(fold_by_scaf[fit_scaf[i]])
                   for i, r in enumerate(fit_rows.tolist())}
    by_fold = [np.asarray([r for r, f in fold_by_row.items() if f == k], np.int64)
               for k in range(C.N_FOLDS)]
    return {"split": split, "seed": C.FOLD_SEED, "rule": "sorted scaffold keys -> "
            "default_rng(seed).permutation -> greedy whole-group assignment to the "
            "currently smallest molecule count, ties by fold index",
            "fold_by_row": fold_by_row, "fold_by_scaffold": fold_by_scaf,
            "fold_sizes": fold_mol.tolist(), "fold_scaffolds": fold_scaf.tolist(),
            "fold_rows_sha256": [C.sha256_array(rows) for rows in by_fold],
            "fold_rows": [rows.tolist() for rows in by_fold],
            "n_scaffolds": int(len(unique))}


def build(split: str) -> dict:
    C.log(f"preflight {split}")
    x = C.load_x(split)
    d = C.load_dict(split)
    rt = C.role_type(split)
    P = int(rt.size)
    T = int(d["k"].size)
    if int(rt.max()) + 1 != T:
        raise RuntimeError("role_type does not span the ALL dictionary")
    roles_of_type = C.type_roles(split)
    k = np.asarray(d["k"], np.int64)
    df = np.asarray(d["doc_freq"], np.int64)
    role_count = np.bincount(rt, minlength=T).astype(np.int64)

    # ---- support incidence over Fit only ---------------------------------
    fit = C.fit_index(split)
    n_fit = int(fit.size)
    if not np.array_equal(fit, np.arange(n_fit)):
        raise RuntimeError("Fit rows are not the leading block")
    ptr = np.asarray(x["graph_atom_ptr"], np.int64)
    nat = np.asarray(x["n_atoms"], np.int64)
    atom_graph = np.repeat(np.arange(nat.size), nat)
    cut = int(ptr[n_fit])
    eatom = C.entry_atom(split)
    aptr = np.asarray(x["x_ptr"], np.int64)
    aidx = np.asarray(x["x_idx"], np.int64)
    aval = np.asarray(x["x_val"], np.float64)
    keep = eatom < cut
    rows = atom_graph[eatom[keep]]
    cols = aidx[keep]
    M = sp.csr_matrix((np.ones(rows.size, np.float32), (rows, cols)),
                      shape=(n_fit, P))
    O = sp.csr_matrix((np.ones(P, np.float32), (np.arange(P), rt)), shape=(P, T))
    TG = (M @ O).tocsc()
    atom_inc = sp.csr_matrix((np.ones(rows.size, np.float32),
                              (eatom[keep], cols)), shape=(cut, P))
    AT = (atom_inc @ O).tocsc()
    root_atoms = np.asarray(AT.getnnz(axis=0)).ravel().astype(np.int64)
    mass_role = np.zeros(P, np.float64)
    np.add.at(mass_role, cols, aval[keep])
    role_entries = np.asarray(O.T @ mass_role).ravel()
    occurrences = np.asarray(d["occ_freq"], np.int64)
    eligible_slots = np.asarray(
        [int(np.sum(np.asarray(d["slot_role"][t])[:int(k[t])] >= 0))
         for t in range(T)], np.int64)
    if not np.array_equal(np.round(role_entries).astype(np.int64),
                          eligible_slots * occurrences):
        raise RuntimeError("role entries != eligible slots x dictionary occurrences")

    # ---- scaffold document frequency ------------------------------------
    fit_rows = np.asarray(x["row_id"], np.int64)[fit]
    scaf = C.scaffold_by_row(split)
    fit_scaf = np.asarray([scaf[int(r)] for r in fit_rows], dtype=object)
    uniq, sinv = np.unique(fit_scaf, return_inverse=True)
    S = sp.csr_matrix((np.ones(n_fit, np.float32), (sinv, np.arange(n_fit))),
                      shape=(len(uniq), n_fit))
    sdf = np.asarray((S @ TG).getnnz(axis=0)).ravel().astype(np.int64)
    mol_cov = df.astype(np.float64) / float(n_fit)
    root_cov = root_atoms.astype(np.float64) / float(cut)

    # ---- Candidate registry: non-CORE size 3-5, Fit DF >= 20, >= 10 scaffolds
    core_keys = C.core_type_keys(split)
    keys = C.type_keys(split)
    is_core = np.asarray([key in core_keys for key in keys], bool)
    cand = (k >= 3) & (k <= 5) & (~is_core) & (df >= 20) & (sdf >= 10)
    type_id = np.flatnonzero(cand).astype(np.int64)

    # exact type -> all rooted roles map and orbit membership
    slot_ok = 0
    for t in type_id.tolist():
        roles = roles_of_type[t]
        slots = np.asarray(d["slot_role"][t][:int(k[t])], np.int64)
        slots = slots[slots >= 0]
        if not np.array_equal(np.sort(np.unique(slots)), np.sort(roles)):
            raise RuntimeError(f"type {t}: slot_role / role_type map mismatch")
        slot_ok += 1

    # candidate support table (one row per eligible type)
    table = {
        "type_id": type_id,
        "k": k[type_id],
        "df": df[type_id],
        "sdf": sdf[type_id],
        "role_count": role_count[type_id],
        "role_entries": role_entries[type_id].astype(np.int64),
        "occurrences": occurrences[type_id].astype(np.int64),
        "eligible_slots": eligible_slots[type_id],
        "root_atoms": root_atoms[type_id],
        "root_cov": root_cov[type_id],
        "mol_cov": mol_cov[type_id],
        "is_core": is_core[type_id],
    }
    (C.DATA / split).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.DATA / split / "candidates.npz", **table)
    sp.save_npz(C.DATA / split / "tg.npz", TG)

    entries = []
    for t in type_id.tolist():
        st = C.structure_json(split, t)
        entries.append({
            "type_id": int(t), "type_key": st["type_key"], "k": int(st["k"]),
            "node_code": int(st["node_code"]), "edge_code": int(st["edge_code"]),
            "roles": [int(r) for r in roles_of_type[t]],
            "role_count": int(role_count[t]),
            "df": int(df[t]), "scaffold_df": int(sdf[t]),
            "role_entries": int(role_entries[t]),
            "occurrences": int(occurrences[t]),
            "eligible_slots": int(eligible_slots[t]),
            "root_atoms": int(root_atoms[t]), "root_cov": float(root_cov[t]),
            "mol_cov": float(mol_cov[t]),
            "structure": {"atoms": st["atoms"], "bonds": st["bonds"]},
        })
    registry = {
        "split": split,
        "rule": "ALL type, size 3-5, not a CORE type, Fit molecule DF >= 20, "
                "Fit scaffold DF >= 10; no label used",
        "n_all_types": int(T), "n_core_types": int(is_core.sum()),
        "n_candidate_types": int(type_id.size),
        "by_size": {str(int(z)): int(np.sum(k[type_id] == z)) for z in (3, 4, 5)},
        "entries": entries,
    }
    registry["registry_sha256"] = C.sha256_json(registry)
    C.write_json(C.ANALYSIS / f"candidates_{split}.json", registry)

    folds = _fold_assignment(split)
    folds["fold_sha256"] = C.sha256_json({k: v for k, v in folds.items()
                                          if k != "fold_sha256"})
    C.write_json(C.ANALYSIS / f"folds_{split}.json", folds)

    # verify fold isolation
    fold_rows = [np.asarray(v, np.int64) for v in folds["fold_rows"]]
    if len(set(np.concatenate(fold_rows).tolist())) != n_fit:
        raise RuntimeError("fold assignment does not partition Fit")
    for i in range(C.N_FOLDS):
        if np.intersect1d(fold_rows[i], np.concatenate(
                [fold_rows[j] for j in range(C.N_FOLDS) if j != i])).size:
            raise RuntimeError("fold rows overlap")
    fold_scaffold_sets = []
    for i in range(C.N_FOLDS):
        fold_scaffold_sets.append(set(fit_scaf[np.isin(fit_rows, fold_rows[i])].tolist()))
    for i in range(C.N_FOLDS):
        for j in range(i + 1, C.N_FOLDS):
            if fold_scaffold_sets[i] & fold_scaffold_sets[j]:
                raise RuntimeError("scaffold leakage between folds")

    checks = {
        "split_identity_sha256": C.split_info(split)["identity_sha256"],
        "n_fit": n_fit, "n_dev": int(C.dev_index(split).size),
        "n_atoms_fit": int(cut), "n_atoms_all": int(nat.sum()),
        "n_all_roles": P, "n_all_types": T,
        "n_core_roles": int(np.asarray(x["core_role_ids"]).size),
        "n_core_types": int(is_core.sum()),
        "n_candidate_types": int(type_id.size),
        "candidate_by_size": registry["by_size"],
        "df_matches_dictionary": bool(np.array_equal(df, np.asarray(TG.getnnz(axis=0)).ravel())),
        "role_entries_equal_eligible_slots_times_occurrences": bool(np.array_equal(
            np.round(role_entries).astype(np.int64), eligible_slots * occurrences)),
        "occurrences_from_dictionary_occ_freq": True,
        "type_role_maps_verified": int(slot_ok),
        "candidate_registry_sha256": registry["registry_sha256"],
        "fold_sha256": folds["fold_sha256"],
        "fold_sizes": folds["fold_sizes"],
        "fold_scaffolds": folds["fold_scaffolds"],
        "folds_scaffold_disjoint": True,
        "folds_partition_fit": True,
        "dev_rows_used": 0,
        "labels_read": False,
        "official_valid_accessed": False,
        "test_accessed": False,
        "teacher_accessed": False,
        "utc": C.utcnow(),
    }
    C.write_json(C.ANALYSIS / f"preflight_{split}.json", checks)
    C.log(f"preflight {split}: {type_id.size} candidates "
          f"{registry['by_size']}; fold sizes {folds['fold_sizes']}")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0", choices=list(C.SPLITS))
    args = parser.parse_args()
    build(args.split)


if __name__ == "__main__":
    main()
