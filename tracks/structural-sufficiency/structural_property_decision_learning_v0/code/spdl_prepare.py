"""SPDL-v0 prepare: isolated structures, frozen vocabulary, non-negative design.

Run (local, CPU, one-off):

    python spdl_prepare.py

Writes ``data/spdl_design_v1.npz`` (git-ignored, 3780 rows only) and
``analysis/prepare.json`` (committed).

Every number this round depends on is produced here: the structure vocabulary
identity (423 COARSE / 1209 FULL), the internal D_fit / D_check row set, the
per-molecule support of every real FULL type, the real OOV count per molecule and
the raw (unscaled) non-negative design.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import spdl_common as C
import spdl_data as D


def full_buckets(per_fu, fu_vocab, fu_index, co_index) -> dict:
    """Classify every real FULL type into kept / below-rule / capped / no-parent / unseen."""
    doc = fu_vocab["doc_all"]
    cand = fu_vocab["candidates"]
    kept = set(fu_index)
    no_parent = [k for k in kept if D.parent_key_of_full(k) not in co_index]
    below = [k for k in doc if k not in cand]
    capped = [k for k in cand if k not in kept]
    out = {
        "kept_columns": len(kept),
        "kept_with_coarse_parent": len(kept) - len(no_parent),
        "dropped_no_coarse_parent": len(no_parent),
        "train_seen_below_rule": len(below),
        "train_seen_dropped_by_family_cap": len(capped),
        "distinct_types_seen_in_train": len(doc),
        "note": ("train-seen but truncated types (below rule / family cap / missing COARSE "
                 "parent) are counted separately from genuinely Train-unseen types"),
    }
    return out, set(doc)


def main() -> None:
    C.DATA.mkdir(parents=True, exist_ok=True)
    C.limit_threads()
    iso = D.load_isolated()
    train, valid = iso["train"], iso["valid"]
    row_ids = np.concatenate([train["row_ids"], valid["row_ids"]])
    y = np.concatenate([train["y"], valid["y"]])
    n = row_ids.size
    is_train = np.zeros(n, dtype=bool)
    is_train[: train["row_ids"].size] = True

    # concatenated attribute blocks in local (train-then-valid) order; pointer
    # blocks are rebuilt from the per-split counts so the concatenation stays a
    # valid CSR pointer
    def cat(block: str) -> dict[str, np.ndarray]:
        out: dict[str, list[np.ndarray]] = {}
        for split in C.SPLITS:
            part = iso[split][block]
            for k, v in part.items():
                v = np.asarray(v)
                if k in ("node_ptr", "bond_ptr"):
                    out.setdefault(k, []).append(np.diff(v).astype(np.int64))
                else:
                    out.setdefault(k, []).append(v)
        joined = {k: np.concatenate(v) for k, v in out.items()}
        for k in ("node_ptr", "bond_ptr"):
            joined[k] = np.concatenate([[0], np.cumsum(joined[k])]).astype(np.int64)
        return joined

    gblocks = cat("gine")
    atoms = {k: gblocks[k] for k in ("node_ptr", "atom_feat", "degree", "min_ring")}
    bonds = {k: gblocks[k] for k in ("bond_ptr", "bond_u", "bond_v", "bond_feat")}
    smiles = np.concatenate([iso[s]["raw"]["smiles"] for s in C.SPLITS])

    mols = D.Mols(atoms, bonds)
    if not np.array_equal(mols.n_atoms, np.concatenate(
            [np.diff(iso[s]["gine"]["node_ptr"]) for s in C.SPLITS])):
        raise RuntimeError("node pointer reconstruction drifted")
    n_atoms, n_bonds = mols.n_atoms, mols.n_bonds()

    scaffolds = np.asarray(D.murcko_scaffolds([str(s) for s in smiles]))

    print("[prepare] enumerating structures ...", flush=True)
    per_co, per_fu, enum_s = D.enumerate_all(atoms, bonds, workers=C.MAX_THREADS)
    print(f"[prepare] enumeration {enum_s:.1f}s "
          f"coarse_instances={sum(len(v) for v in per_co)} "
          f"full_instances={sum(len(v) for v in per_fu)}", flush=True)

    # vocabulary on the official Train molecules only (frozen global row order)
    train_local = np.flatnonzero(is_train)
    co_vocab = D.build_vocab(per_co, train_local, scaffolds, "COARSE")
    fu_vocab = D.build_vocab(per_fu, train_local, scaffolds, "FULL")
    co_index = {k: i for i, k in enumerate(co_vocab["keys"])}
    fu_kept, fu_parent = [], {}
    for k in fu_vocab["keys"]:
        p = D.parent_key_of_full(k)
        if p in co_index:
            fu_kept.append(k)
            fu_parent[k] = co_index[p]
    fu_index = {k: i for i, k in enumerate(fu_kept)}

    n_co, n_fu = len(co_vocab["keys"]), len(fu_kept)
    if (n_co, n_fu) != (C.HIST_COARSE_COLUMNS, C.HIST_FULL_COLUMNS):
        raise RuntimeError(f"vocabulary identity drift: COARSE={n_co} (expect 423) "
                           f"FULL={n_fu} (expect 1209)")

    # per-molecule REAL full-type support / OOV diagnostics (from enumeration, not zeros)
    fu_doc = fu_vocab["doc_all"]
    min_support = np.full(n, np.inf)
    n_oov = np.zeros(n, dtype=np.int64)
    n_oov_truncated = np.zeros(n, dtype=np.int64)
    n_oov_unseen = np.zeros(n, dtype=np.int64)
    n_active_full = np.zeros(n, dtype=np.int64)
    for g in range(n):
        keys = {k for _f, k in per_fu[g]}
        sup = [fu_doc[k] for k in keys if k in fu_index and D.parent_key_of_full(k) in co_index]
        if sup:
            min_support[g] = float(min(sup))
        n_active_full[g] = len([k for k in keys if k in fu_index])
        oov = [k for k in keys if k not in fu_index]
        n_oov[g] = len(oov)
        n_oov_truncated[g] = len([k for k in oov if k in fu_doc])
        n_oov_unseen[g] = len([k for k in oov if k not in fu_doc])
    n_active_coarse = np.array([len({k for _f, k in per_co[g]} & set(co_index)) for g in range(n)])

    X = D.build_design(per_co, per_fu, co_index, fu_index, n_atoms, n_bonds)
    if X.shape != (n, 3 + n_co + n_fu):
        raise RuntimeError(f"design shape {X.shape}")
    # structural columns are counts over sqrt(N): divisible by the per-molecule scale
    expected_upper = 3 * n + int(sum(len({k for _f, k in per_co[g]} & set(co_index)) +
                                     len({k for _f, k in per_fu[g]} & set(fu_index))
                                     for g in range(n)))
    if X.nnz > expected_upper:
        raise RuntimeError(f"design nnz {X.nnz} exceeds the enumerated upper bound {expected_upper}")

    # internal D_fit / D_check: reproduce the historic USK partition, then compare
    part = group_partition(scaffolds, train["row_ids"], train_local, frac_check=0.20, seed=C.SEED)
    hist = np.load(C.USK_INTERNAL_SPLITS)
    hist_fit, hist_check = set(np.asarray(hist["lipo_fit"]).tolist()), set(
        np.asarray(hist["lipo_check"]).tolist())
    fit_ids = set(train["row_ids"][part["fit"]].tolist())
    check_ids = set(train["row_ids"][part["check"]].tolist())
    split_check = {
        "rule": ("historic USK scaffold-group blake2b(round_id|seed|scaffold) ordering; "
                 "D_check = greedy prefix >= 20% of official Train rows"),
        "n_fit": len(fit_ids), "n_check": len(check_ids),
        "expected_n_fit": 2659, "expected_n_check": 701,
        "identical_to_historic_internal_splits": bool(fit_ids == hist_fit and check_ids == hist_check),
        "n_scaffolds_fit_check": [len({scaffolds[i] for i in part["fit"]}),
                                  len({scaffolds[i] for i in part["check"]})],
        "duplicate_smiles_across_internal": len({smiles[i] for i in part["fit"]} &
                                               {smiles[i] for i in part["check"]}),
    }
    if (len(fit_ids), len(check_ids)) != (2659, 701):
        raise RuntimeError(f"internal split sizes {len(fit_ids)}/{len(check_ids)} != 2659/701")
    if not split_check["identical_to_historic_internal_splits"]:
        print("[prepare] WARNING: internal split differs from the historic row set", flush=True)

    fu_support = np.asarray([fu_vocab["doc"][k] for k in fu_kept], dtype=np.int64)
    co_support = np.asarray([co_vocab["doc"][k] for k in co_vocab["keys"]], dtype=np.int64)

    # truncated-but-Train-seen vs genuinely Train-unseen FULL types
    buckets, seen_train = full_buckets(per_fu, fu_vocab, fu_index, co_index)
    n_unseen_instances = int(sum(1 for g in range(n) for _f, k in per_fu[g] if k not in seen_train))
    buckets["train_unseen_distinct_instances"] = n_unseen_instances
    buckets["train_unseen_distinct_types"] = int(len(
        {k for g in range(n) for _f, k in per_fu[g] if k not in seen_train}))

    np.savez_compressed(
        C.DESIGN_CACHE,
        format=np.asarray("spdl-design-v1"),
        X_indptr=X.indptr, X_indices=X.indices, X_data=X.data, X_shape=np.asarray(X.shape),
        row_ids=row_ids, y=y, is_train=is_train,
        n_atoms=n_atoms, n_bonds=n_bonds,
        fit_rows=part["fit"], check_rows=part["check"],
        scaffolds=scaffolds.astype(str), smiles=np.asarray([str(s) for s in smiles]),
        full_support=fu_support, coarse_support=co_support,
        full_family=np.asarray([fu_vocab["family"][k] for k in fu_kept], dtype=np.int8),
        coarse_family=np.asarray([co_vocab["family"][k] for k in co_vocab["keys"]], dtype=np.int8),
        min_full_support=min_support, n_oov_full=n_oov,
        n_oov_truncated=n_oov_truncated, n_oov_unseen=n_oov_unseen,
        n_active_full=n_active_full, n_active_coarse=n_active_coarse,
        fu_keys=np.asarray([repr(k) for k in fu_kept]), co_keys=np.asarray(
            [repr(k) for k in co_vocab["keys"]]),
    )

    report = {
        "round_id": C.ROUND_ID,
        "git": C.git_state(),
        "environment": C.environment(),
        "input": {"path": iso["path"], "sha256": iso["sha256"],
                  "manifest_sha256": iso["manifest_sha256"],
                  "members": iso["members"],
                  "test_members": [m for m in iso["members"] if "test" in m],
                  "n_rows": int(n), "n_train": int(is_train.sum()), "n_valid": int((~is_train).sum())},
        "enumeration": {
            "code": "tracks/structural-sufficiency/molhiv_multigranular_structure_sharing_v0/code/msds_enum.py",
            "seconds": round(float(enum_s), 2), "workers": C.MAX_THREADS,
            "coarse_instances": int(sum(len(v) for v in per_co)),
            "full_instances": int(sum(len(v) for v in per_fu)),
            "n_atoms_total": int(n_atoms.sum()), "n_bonds_total": int(n_bonds.sum()),
            "n_molecules": int(n),
        },
        "vocabulary": {
            "fit_rows": "official train (3360)",
            "coarse": {"n_columns": n_co, "n_candidates": co_vocab["n_candidates"],
                       "per_family_kept": co_vocab["per_family_kept"],
                       "per_family_candidates": co_vocab["per_family_candidates"],
                       "support_doc_min": int(co_support.min()),
                       "support_doc_max": int(co_support.max()),
                       "expected": C.HIST_COARSE_COLUMNS, "match": bool(n_co == C.HIST_COARSE_COLUMNS)},
            "full": {"n_columns": n_fu, "n_candidates": fu_vocab["n_candidates"],
                     "per_family_kept": fu_vocab["per_family_kept"],
                     "support_doc_min": int(fu_support.min()),
                     "support_doc_max": int(fu_support.max()),
                     "distinct_types_seen_in_train": len(fu_doc),
                     "n_full_with_coarse_parent": len(fu_kept),
                     "expected": C.HIST_FULL_COLUMNS, "match": bool(n_fu == C.HIST_FULL_COLUMNS)},
            "historic_reference": {"path": C.rel(C.USK_STRUCTURES_JSON),
                                   "coarse_columns": 423, "full_columns": 1209,
                                   "note": "compile-time counts re-derived here from the isolated rows"},
        },
        "full_type_buckets": buckets,
        "design": {
            "shape": list(X.shape), "nnz": int(X.nnz),
            "columns": {"const": 1, "size": 2, "coarse": n_co, "full": n_fu},
            "structural_value": "count / sqrt(max(N_G,1))",
            "size_values": ["log1p(n_atoms)", "log1p(n_bonds)"],
            "min_value": float(X.data.min()), "all_non_negative": bool((X.data >= 0).all()),
            "scaling": "computed per fit range at fit time (D_fit for selection, full train for refit)",
            "per_molecule": {"active_full_mean": float(n_active_full.mean()),
                             "active_coarse_mean": float(n_active_coarse.mean()),
                             "oov_full_mean": float(n_oov.mean()),
                             "valid_oov_molecules": int((n_oov[~is_train] > 0).sum())},
            "cache": {"path": C.rel(C.DESIGN_CACHE), "sha256": C.sha256_file(C.DESIGN_CACHE),
                      "git_ignored": True},
        },
        "internal_split": split_check,
        "test_isolation": {
            "official_test_loaded": False,
            "official_test_members_in_cache": [],
            "rows_written": int(n),
            "policy": ("only Train/Valid rows of the physically isolated cache are read; the "
                       "historic 4200-row design/label containers are never opened"),
            "historic_4200_row_files_avoided": [
                "understandable_structural_knowledge_v0/data/lipo_design_cf_v1.npz",
                "data/ogb/ogbg_mollipo/raw/graph-label.csv.gz",
            ],
        },
    }
    C.write_json(C.PREPARE_JSON, report)
    print(f"[prepare] design {X.shape} nnz={X.nnz} C={n_co} F={n_fu} "
          f"fit/check={len(fit_ids)}/{len(check_ids)}", flush=True)
    print(f"[prepare] wrote {C.rel(C.DESIGN_CACHE)} + {C.rel(C.PREPARE_JSON)}", flush=True)


def group_partition(groups: np.ndarray, global_ids: np.ndarray, local_rows: np.ndarray,
                    frac_check: float = 0.20, seed: int = C.SEED) -> dict[str, Any]:
    """Local-index reproduction of ``usk_common.group_partition`` on the same rows."""
    import hashlib

    keys = np.asarray(groups)[local_rows].astype(str)
    uniq = np.unique(keys)
    project = "understandable-structural-knowledge-v0"

    def h(key: str, s: int) -> int:
        payload = f"{project}|{s}|{key}".encode()
        return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")

    order = sorted(uniq.tolist(), key=lambda g: (h(g, seed), g))
    sizes = {g: int((keys == g).sum()) for g in order}
    target = frac_check * local_rows.size
    check_groups: list[str] = []
    total = 0
    for g in order:
        if total >= target:
            break
        check_groups.append(g)
        total += sizes[g]
    check_set = set(check_groups)
    is_check = np.array([k in check_set for k in keys], dtype=bool)
    return {"fit": local_rows[~is_check], "check": local_rows[is_check],
            "n_groups_fit": len(uniq) - len(check_groups), "n_groups_check": len(check_groups)}


if __name__ == "__main__":
    sys.exit(main())
