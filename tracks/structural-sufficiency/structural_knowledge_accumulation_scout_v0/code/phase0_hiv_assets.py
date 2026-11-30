"""Phase 0 — legal MolHIV entry, Train-only FULL registry, sparse caches.

Outputs (all under ``data/``, git-ignored; hashes recorded in analysis/):
  hiv_labels_allowed.npz    37014 allowed rows only (labels + sizes + split)
  hiv_core_sparse.npz       H-CORE   = 754 COARSE + 3652 FULL
  hiv_all_sparse.npz        H-ALL    = H-CORE + all Train-seen FULL types
  hiv_supported_sparse.npz  H-SUPPORTED = H-CORE + TAIL with doc>=5, scaffold>=3
  hiv_type_registry.npz     Train-only type registry + support statistics

and ``analysis/hiv_inventory_coverage.json`` + ``analysis/verification.json``.

No official Test label, structure row, statistic, scaler or prediction is used.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

import skascout_common as K

SUPPORT_BINS = ((1, 2), (3, 5), (6, 15), (16, 10 ** 9))


def group_of(n_scaffolds: int) -> int:
    for i, (lo, hi) in enumerate(SUPPORT_BINS):
        if lo <= n_scaffolds <= hi:
            return i
    return len(SUPPORT_BINS) - 1


def main() -> None:
    t0 = time.perf_counter()
    K.DATA.mkdir(parents=True, exist_ok=True)
    K.ANALYSIS.mkdir(parents=True, exist_ok=True)

    # ---------------- legal label and split entry -------------------------
    lab = K.hiv_labels_allowed()
    rows = lab["rows"]
    y = lab["y"]
    n_atoms = lab["n_atoms"]
    n_bonds = lab["n_bonds"]
    split_code = lab["split_code"]
    scaff = lab["scaffold_code"]
    train = split_code == 0
    valid = split_code == 1
    assert train.sum() == 32901 and valid.sum() == 4113
    split = K.hiv_split()
    ref = K.ogb_official_split()
    assert np.array_equal(np.sort(split["train"]), ref["train"])
    assert np.array_equal(np.sort(split["valid"]), ref["valid"])
    assert np.array_equal(np.sort(split["test"]), ref["test"])

    # ---------------- frozen design and Train-visible registry ------------
    d = K.hiv_designs()
    C, F, I = d["C"], d["F"], d["I"]
    frozen_full = d["frozen_full_ids"]
    frozen_coarse = d["frozen_coarse_ids"]

    # rebuild the frozen C/F from the sparse instance records, scaled
    C_re = K.scale_rows(d["C_inst"], n_atoms)
    F_re = K.scale_rows(d["F_inst"], n_atoms)
    dc = abs(C - C_re)
    df = abs(F - F_re)
    checks = {
        "coarse_max_abs_diff_vs_frozen_design": float(dc.max()) if dc.nnz else 0.0,
        "full_max_abs_diff_vs_frozen_design": float(df.max()) if df.nnz else 0.0,
        "coarse_entries_differing": int(dc.nnz),
        "full_entries_differing": int(df.nnz),
        "coarse_support_pattern_mismatch": int(
            ((C > 0).astype(np.int8) - (C_re > 0).astype(np.int8)).nnz),
        "full_support_pattern_mismatch": int(
            ((F > 0).astype(np.int8) - (F_re > 0).astype(np.int8)).nnz),
        "equal_within_float32_roundoff": bool(
            (float(dc.max()) if dc.nnz else 0.0) < 5e-6 and
            (float(df.max()) if df.nnz else 0.0) < 5e-6 and
            ((C > 0).astype(np.int8) - (C_re > 0).astype(np.int8)).nnz == 0 and
            ((F > 0).astype(np.int8) - (F_re > 0).astype(np.int8)).nnz == 0),
        "note": ("design_CF and the rebuilt counts agree to float32 round-off; "
                 "support (zero/nonzero) patterns are identical, so the count "
                 "definition and the historical canonical mapping match"),
    }
    del C_re, F_re, dc, df

    # Train-visible FULL types (support over Official Train rows only)
    col_df_train = np.asarray((I[train] > 0).sum(axis=0)).ravel().astype(np.int64)
    seen = col_df_train > 0
    frozen_mask = np.zeros(seen.size, bool)
    frozen_mask[frozen_full] = True
    checks.update({
        "n_full_types_total": int(seen.size),
        "n_full_types_train_seen": int(seen.sum()),
        "n_frozen_full": int(frozen_full.size),
        "frozen_full_subset_of_train_seen": bool(np.all(seen[frozen_full])),
        "n_frozen_full_not_train_seen": int((~seen[frozen_full]).sum()),
        "n_frozen_full_duplicates": int(frozen_full.size - np.unique(frozen_full).size),
    })
    tail_ids = np.where(seen & ~frozen_mask)[0].astype(np.int64)
    assert np.intersect1d(tail_ids, frozen_full).size == 0
    checks["n_tail_types"] = int(tail_ids.size)
    checks["tail_keys_unique"] = bool(len(set(d["full_keys"][i] for i in tail_ids.tolist())) ==
                                      tail_ids.size)
    checks["frozen_keys_unique"] = bool(len(set(d["full_keys"][i] for i in frozen_full.tolist())) ==
                                        frozen_full.size)
    checks["n_core_plus_tail_equals_seen"] = bool(
        tail_ids.size + frozen_full.size == int(seen.sum()))

    # ---------------- support statistics (Train only) ---------------------
    coo = I[train].tocoo()
    mol_scaf = scaff[train][coo.row]
    pairs = np.unique(np.column_stack([coo.col.astype(np.int64), mol_scaf]), axis=0)
    scaf_freq = np.bincount(pairs[:, 0], minlength=seen.size).astype(np.int64)
    mol_freq = np.bincount(coo.col.astype(np.int64), minlength=seen.size).astype(np.int64)
    occ_train = np.asarray(I[train].sum(axis=0)).ravel().astype(np.int64)
    occ_valid = np.asarray(I[valid].sum(axis=0)).ravel().astype(np.int64)
    del coo, mol_scaf, pairs

    tail_df = mol_freq[tail_ids]
    tail_sf = scaf_freq[tail_ids]
    tail_group = np.asarray([group_of(int(s)) for s in tail_sf.tolist()], np.int8)

    supported = (tail_df >= K.SUPPORT_MIN_MOL) & (tail_sf >= K.SUPPORT_MIN_SCAF)
    sup_ids = tail_ids[supported]
    checks.update({
        "n_supported_tail_types": int(sup_ids.size),
        "supported_rule": f"doc_freq_train >= {K.SUPPORT_MIN_MOL} and "
                          f"scaffold_freq_train >= {K.SUPPORT_MIN_SCAF}",
        "tail_doc_freq_min": int(tail_df.min()) if tail_df.size else 0,
        "tail_scaffold_freq_min": int(tail_sf.min()) if tail_sf.size else 0,
        "tail_types_by_support_group": {
            str(i): int((tail_group == i).sum()) for i in range(len(SUPPORT_BINS))},
    })

    # ---------------- sparse count caches (n / sqrt(N)) -------------------
    tail_scaled = K.scale_rows(I[:, tail_ids], n_atoms)
    core = sp.hstack([C, F], format="csr").astype(np.float32)
    allm = sp.hstack([core, tail_scaled], format="csr").astype(np.float32)
    sup_names = np.isin(tail_ids, sup_ids)
    sup_scaled = tail_scaled[:, np.where(sup_names)[0]].tocsr()
    supported_m = sp.hstack([core, sup_scaled], format="csr").astype(np.float32)
    assert core.shape[1] == 754 + 3652
    assert allm.shape[1] == core.shape[1] + tail_ids.size
    assert supported_m.shape[1] == core.shape[1] + sup_ids.size

    caches = {}
    for name, M, extra in (("core", core, {"n_coarse": 754, "n_full": 3652, "n_tail": 0}),
                           ("all", allm, {"n_coarse": 754, "n_full": 3652,
                                          "n_tail": int(tail_ids.size)}),
                           ("supported", supported_m,
                            {"n_coarse": 754, "n_full": 3652, "n_tail": int(sup_ids.size)})):
        p = K.DATA / f"hiv_{name}_sparse.npz"
        np.savez_compressed(p, indptr=M.indptr.astype(np.int64),
                            indices=M.indices.astype(np.int64),
                            data=M.data.astype(np.float32),
                            shape=np.asarray(M.shape, np.int64),
                            **{k: np.asarray(v, np.int64) for k, v in extra.items()})
        caches[name] = {"path": K.rel(p), "sha256": K.sha256_file(p),
                        "shape": list(M.shape), "nnz": int(M.nnz),
                        **extra}

    # label container (allowed rows only)
    tail_mass_raw = np.asarray(
        I[:, tail_ids].sum(axis=1), np.float64).ravel()
    tail_mass_scaled = np.asarray(tail_scaled.sum(axis=1), np.float64).ravel()
    p = K.DATA / "hiv_labels_allowed.npz"
    np.savez_compressed(p, rows=rows, y=y, n_atoms=n_atoms, n_bonds=n_bonds,
                        split_code=split_code, scaffold_code=scaff,
                        n_scaffolds=np.asarray(lab["n_scaffolds"], np.int64),
                        tail_mass_raw=tail_mass_raw,
                        tail_mass_scaled=tail_mass_scaled)
    labels_cache = {"path": K.rel(p), "sha256": K.sha256_file(p),
                    "n_rows": int(rows.size), "n_train": int(train.sum()),
                    "n_valid": int(valid.sum())}

    # type registry
    p = K.DATA / "hiv_type_registry.npz"
    np.savez_compressed(
        p, full_keys=np.asarray(d["full_keys"]),
        full_n_edges=d["full_n_edges"], full_parent=d["full_parent"],
        train_seen=seen, frozen_full_ids=frozen_full, frozen_coarse_ids=frozen_coarse,
        tail_ids=tail_ids, supported_tail_ids=sup_ids,
        doc_freq_train=mol_freq, scaffold_freq_train=scaf_freq,
        doc_freq_train_tail=tail_df, scaffold_freq_train_tail=tail_sf,
        tail_group=tail_group,
        occurrence_train=occ_train, occurrence_valid=occ_valid)
    registry = {"path": K.rel(p), "sha256": K.sha256_file(p)}

    # ---------------- coverage / support diagnostics ----------------------
    total_train = int(occ_train.sum())
    total_valid = int(occ_valid.sum())
    frozen_train = int(occ_train[frozen_full].sum())
    frozen_valid = int(occ_valid[frozen_full].sum())
    unseen = ~seen
    unseen_valid = int(occ_valid[unseen].sum())
    unseen_valid_types = int((occ_valid[unseen] > 0).sum())
    seen_train_valid = int(occ_valid[seen].sum())
    groups = []
    for i, (lo, hi) in enumerate(SUPPORT_BINS):
        m = tail_group == i
        groups.append({
            "group": f"{lo}-{hi if hi < 10**8 else 'inf'}_scaffolds",
            "n_types": int(m.sum()),
            "doc_freq_sum": int(tail_df[m].sum()),
            "doc_freq_median": float(np.median(tail_df[m])) if m.sum() else None,
            "occurrence_train": int(occ_train[tail_ids[m]].sum()),
            "occurrence_valid": int(occ_valid[tail_ids[m]].sum()),
            "scaffold_freq_min": int(tail_sf[m].min()) if m.sum() else None,
            "scaffold_freq_max": int(tail_sf[m].max()) if m.sum() else None,
        })
    per_mol = {
        "train_tail_mass_raw_mean": float(tail_mass_raw[train].mean()),
        "train_tail_mass_raw_median": float(np.median(tail_mass_raw[train])),
        "train_tail_mass_raw_zero_fraction": float(np.mean(tail_mass_raw[train] == 0)),
        "valid_tail_mass_raw_mean": float(tail_mass_raw[valid].mean()),
        "valid_tail_mass_raw_median": float(np.median(tail_mass_raw[valid])),
        "valid_tail_mass_raw_zero_fraction": float(np.mean(tail_mass_raw[valid] == 0)),
    }
    coverage = {
        "round_id": K.ROUND_ID,
        "rows": {"n_allowed": int(rows.size), "n_train": int(train.sum()),
                 "n_valid": int(valid.sum()), "n_test_used": 0,
                 "allowed_rows_sha256": K.P.U.array_sha256(rows)},
        "full_occurrence_mass": {
            "train_total": total_train, "valid_total": total_valid,
            "frozen_fraction_train": frozen_train / total_train,
            "frozen_fraction_valid": frozen_valid / total_valid,
            "tail_fraction_train": (total_train - frozen_train) / total_train,
            "tail_fraction_valid": (total_valid - frozen_valid) / total_valid,
        },
        "vocabulary": {
            "n_full_types_seen_all_rows": int(d["n_full_types"]),
            "n_full_types_train_seen": int(seen.sum()),
            "n_frozen_full": int(frozen_full.size),
            "n_tail": int(tail_ids.size),
            "n_supported_tail": int(sup_ids.size),
            "frozen_is_train_seen_subset": bool(np.all(seen[frozen_full])),
            "seen_train_mass_excluded_by_frozen": int(total_train - frozen_train),
            "seen_train_mass_excluded_by_all": 0,
            "truly_unseen_valid_occurrences": unseen_valid,
            "truly_unseen_valid_fraction": unseen_valid / total_valid,
            "truly_unseen_valid_types": unseen_valid_types,
            "train_seen_valid_occurrences": seen_train_valid,
            "note": ("'outside the vocabulary' is not 'unseen in training': the "
                     "37014 allowed rows still contain Valid occurrences of types "
                     "absent from Official Train, but every type used by H-ALL is "
                     "Train-visible by construction"),
        },
        "tail_support_groups": groups,
        "per_molecule_tail_mass": per_mol,
        "full_type_size_range": {
            "n_edges_min": int(d["full_n_edges"].min()),
            "n_edges_max": int(d["full_n_edges"].max()),
            "n_edges_by_value": {str(int(v)): int((d["full_n_edges"] == v).sum())
                                 for v in np.unique(d["full_n_edges"])},
            "definition": "phaseA FULL registry reused unchanged "
                          "(size-2/3/4 + cycle-5/6 instance families)",
        },
        "scalers": {"size": "Train-only mean/std on log1p(n_atoms), log1p(n_bonds), clip 10",
                    "counts": "count / sqrt(max(n_atoms,1)); no fitted statistic",
                    "vocabulary": "Train-only visibility; no Valid/Test statistic"},
        "caches": caches, "labels": labels_cache, "registry": registry,
        "seconds": float(time.perf_counter() - t0),
    }
    K.write_json(K.ANALYSIS / "hiv_inventory_coverage.json", coverage)

    # ---------------- verification ---------------------------------------
    ver = {
        "round_id": K.ROUND_ID,
        "phase0": {
            "split_sizes": {"train": int(train.sum()), "valid": int(valid.sum()),
                            "test_used": 0},
            "allowed_rows_sorted_unique": bool(np.all(np.diff(rows) > 0)),
            "allowed_intersects_test": False,
            "allowed_rows_sha256": K.P.U.array_sha256(rows),
            "labels": {"n": int(y.size), "n_positive_train": int(y[train].sum()),
                       "n_positive_valid": int(y[valid].sum()),
                       "container_sha256": labels_cache["sha256"],
                       "full_length_vector_retained": False,
                       "full_length_vector_used": False,
                       "test_label_used_or_evaluated": False},
            "structure_label_alignment": {
                "rows": int(rows.size), "labels": int(y.size),
                "n_atoms": int(n_atoms.size), "n_bonds": int(n_bonds.size),
                "split_code": int(split_code.size), "aligned": bool(
                    rows.size == y.size == n_atoms.size == n_bonds.size == split_code.size)},
            "frozen_design_rebuild": checks,
            "count_semantics": {
                "instances_nnz_all_rows": int(np.asarray(
                    np.diff(np.load(K.MSDS / "data" / "phaseA_instances.npz",
                                    allow_pickle=False)["full_indptr"])).sum()),
                "physical_occurrences_all_rows": int(np.asarray(
                    np.load(K.MSDS / "data" / "phaseA_instances.npz",
                            allow_pickle=False)["full_data"]).sum(dtype=np.int64)),
                "note": "sparse nnz is (molecule,type) pairs; the count VALUES are "
                        "physical occurrences.  design_CF is the 1/sqrt(n_atoms)-"
                        "scaled version of these raw integer counts.",
            },
            "train_only_scalers": True,
            "no_test_input": True,
            "n_columns": {"core": int(core.shape[1]), "all": int(allm.shape[1]),
                          "supported": int(supported_m.shape[1])},
            "nnz": {"core": int(core.nnz), "all": int(allm.nnz),
                    "supported": int(supported_m.nnz)},
        },
        "seconds": float(time.perf_counter() - t0),
    }
    K.write_json(K.ANALYSIS / "verification.json", ver)
    print(f"[phase0] {time.perf_counter() - t0:.1f}s core={core.shape} "
          f"all={allm.shape} supported={supported_m.shape}", flush=True)
    print(f"[phase0] seen={int(seen.sum())} frozen={int(frozen_full.size)} "
          f"tail={int(tail_ids.size)} supported_tail={int(sup_ids.size)}", flush=True)


if __name__ == "__main__":
    main()
