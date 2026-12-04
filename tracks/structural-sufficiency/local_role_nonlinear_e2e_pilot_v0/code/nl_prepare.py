"""Preparation: verify frozen assets and build the de-organised PERM cache.

The control arm ``NL-R32-LOG-PERM`` is constructed exactly once, before any
training, with ``numpy.random.default_rng(1703)``.  Graphs are processed in
cache order (Train rows 0..3359, then Valid rows 0..419).  Within one graph the
atoms are grouped by the RAW node label ``(atom_class*6 + atom_charge)*6 +
atom_h`` (the same grouping key as SRR-v0 ``DICT-V-NULL``) and, inside each
group, ``Generator.permuted(rows, axis=0)`` independently permutes every role
column.  Graph-level role totals, atom counts, the root-category composition
and every per-group per-column multiset are preserved exactly; the physical
co-occurrence of different roles on the same atom is destroyed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

import nl_common as C
import nl_data as D


def _node_labels(raw: dict[str, np.ndarray], split: str) -> np.ndarray:
    cls = raw[f"raw_{split}_atom_class"].astype(np.int64)
    charge = raw[f"raw_{split}_atom_charge"].astype(np.int64)
    h = raw[f"raw_{split}_atom_h"].astype(np.int64)
    return ((cls * 6 + charge) * 6 + h).astype(np.int32)


def _block_from_csr(ptr: np.ndarray, col: np.ndarray, val: np.ndarray,
                    a0: int, a1: int, p: int) -> np.ndarray:
    n = int(a1 - a0)
    block = np.zeros((n, int(p)), dtype=np.uint16)
    p0, p1 = int(ptr[a0]), int(ptr[a1])
    counts = np.diff(ptr[a0:a1 + 1])
    rows = np.repeat(np.arange(n, dtype=np.int64), counts)
    block[rows, col[p0:p1].astype(np.int64)] = val[p0:p1]
    return block


def permute_block(block: np.ndarray, labels: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
    """Independently permute each role column inside every label group."""
    permuted = block.copy()
    for value in np.unique(labels).tolist():
        idx = np.flatnonzero(labels == value)
        if idx.size > 1:
            permuted[idx] = rng.permuted(block[idx], axis=0)
    return permuted


def _row_csr(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nz = np.nonzero(block)
    counts = np.count_nonzero(block, axis=1)
    ptr = np.zeros(block.shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    col = nz[1].astype(np.int16)
    val = block[nz].astype(np.uint16)
    return ptr, col, val


def _sparse_cooccurrence(block: np.ndarray) -> sp.csr_matrix:
    x = sp.csr_matrix(block.astype(np.float64))
    return (x.T @ x).tocsr()


def _offdiag(block: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray, sp.spmatrix]:
    g = _sparse_cooccurrence(block)
    g = g.tocoo()
    keep = g.row != g.col
    return (g.row[keep], g.col[keep]), g.data[keep], g


def _relative_changes(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    return np.abs(new - old) / old


def _quantiles(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "mean": float(v.mean()),
        "p90": float(np.quantile(v, 0.90)),
        "max": float(v.max()),
        "fraction_gt_1e-3": float(np.mean(v > 1.0e-3)),
    }


def _global_cooccurrence(cache: dict[str, np.ndarray], split: str,
                         perm_ptr: np.ndarray, perm_col: np.ndarray,
                         perm_val: np.ndarray, p: int) -> dict[str, Any]:
    n_atoms = int(cache[f"{split}_atom_ptr"][-1])

    def dense(ptr: np.ndarray, col: np.ndarray, val: np.ndarray) -> np.ndarray:
        x = sp.csr_matrix((val.astype(np.float64), col.astype(np.int64), ptr),
                          shape=(n_atoms, p))
        return np.asarray((x.T @ x).toarray(), dtype=np.float64)

    g0 = dense(cache[f"{split}_x_csr_ptr"], cache[f"{split}_x_csr_col"],
               cache[f"{split}_x_csr_val"])
    g1 = dense(perm_ptr, perm_col, perm_val)
    off = ~np.eye(p, dtype=bool)
    old = g0[off]
    new = g1[off]
    positive = old > 0
    rel = _relative_changes(old[positive], new[positive])
    diag = np.abs(np.diag(g1) - np.diag(g0))
    out = {
        "n_offdiag_positive": int(positive.sum()),
        "n_offdiag_total": int(off.sum()),
        "relative_change": _quantiles(rel),
        "fraction_pairs_changed_gt_1e-6": float(np.mean(np.abs(new[positive] - old[positive]) > 1e-6)),
        "diagonal_max_abs_change": float(diag.max()),
        "matrix_frobenius_before": float(np.linalg.norm(g0)),
        "matrix_frobenius_after": float(np.linalg.norm(g1)),
    }
    return out


def build() -> dict[str, Any]:
    C.log("verifying frozen assets")
    assets = D.verify_assets()
    if not assets["passes"]:
        raise RuntimeError(f"frozen asset verification failed: {assets['checks']}")
    cache = D.load_cache_arrays()
    with np.load(C.ISOLATED_CACHE, allow_pickle=False) as handle:
        raw: dict[str, np.ndarray] = {}
        for split in C.SPLITS:
            raw[f"raw_{split}_atom_class"] = np.asarray(handle[f"raw_{split}_atom_class"])
            raw[f"raw_{split}_atom_charge"] = np.asarray(handle[f"raw_{split}_atom_charge"])
            raw[f"raw_{split}_atom_h"] = np.asarray(handle[f"raw_{split}_atom_h"])
            raw[f"raw_{split}_atom_ptr"] = np.asarray(handle[f"raw_{split}_atom_ptr"])

    p = C.N_ROLES
    rng = np.random.default_rng(C.PERM_SEED)
    arrays: dict[str, np.ndarray] = {
        "schema": np.asarray(C.SCHEMA_PERM),
        "seed": np.asarray(C.PERM_SEED, dtype=np.int64),
    }
    checks: dict[str, Any] = {"splits": {}}
    for split in C.SPLITS:
        atom_ptr = cache[f"{split}_atom_ptr"].astype(np.int64)
        n_graphs = int(cache[f"{split}_n_atoms"].size)
        labels = _node_labels(raw, split)
        if int(raw[f"raw_{split}_atom_ptr"][-1]) != int(atom_ptr[-1]):
            raise RuntimeError(f"{split}: isolated/cache atom totals differ")
        if not np.array_equal(raw[f"raw_{split}_atom_ptr"].astype(np.int64), atom_ptr):
            raise RuntimeError(f"{split}: isolated/cache atom pointers differ")

        cat_ptr = cache[f"{split}_cat_ptr"].astype(np.int64)
        cat_id = cache[f"{split}_cat_id"]
        cat_n = cache[f"{split}_cat_n"]
        group_check = {"groups": 0, "id_mismatches": 0, "n_mismatches": 0}
        b_max_diff = 0
        multiset_fail = 0
        multiset_groups = 0
        changed_graphs = 0
        nontrivial_groups = 0
        per_graph_rel: list[np.ndarray] = []
        per_graph_medians: list[float] = []
        ptr_out = [np.zeros(1, dtype=np.int64)]
        col_out: list[np.ndarray] = []
        val_out: list[np.ndarray] = []
        ptr_src = cache[f"{split}_x_csr_ptr"].astype(np.int64)
        col_src = cache[f"{split}_x_csr_col"]
        val_src = cache[f"{split}_x_csr_val"]
        for g in range(n_graphs):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            block = _block_from_csr(ptr_src, col_src, val_src, a0, a1, p)
            lab = labels[a0:a1]
            # verify the grouping key is exactly the frozen DICT-V-NULL key
            uniq, counts = np.unique(lab, return_counts=True)
            c0, c1 = int(cat_ptr[g]), int(cat_ptr[g + 1])
            if not np.array_equal(uniq.astype(np.int16), cat_id[c0:c1]):
                group_check["id_mismatches"] += 1
            if not np.array_equal(counts.astype(np.int32), cat_n[c0:c1]):
                group_check["n_mismatches"] += 1
            group_check["groups"] += int(uniq.size)
            permuted = permute_block(block, lab, rng)
            nontrivial_groups += int(np.sum([np.count_nonzero(lab == v) > 1
                                             for v in uniq.tolist()]))
            for value in uniq.tolist():
                idx = np.flatnonzero(lab == value)
                if idx.size > 1:
                    multiset_groups += 1
                    if not np.array_equal(np.sort(block[idx], axis=0),
                                          np.sort(permuted[idx], axis=0)):
                        multiset_fail += 1
            if not np.array_equal(permuted, block):
                changed_graphs += 1
            b_new = permuted.sum(axis=0, dtype=np.int64)
            b_old = np.asarray(cache[f"{split}_b"][g], dtype=np.int64)
            b_max_diff = max(b_max_diff, int(np.max(np.abs(b_new - b_old))))
            # co-occurrence change restricted to pairs present before
            coords, old, _g0 = _offdiag(block)
            g1 = _sparse_cooccurrence(permuted)
            if coords[0].size:
                new = np.asarray(g1[coords[0], coords[1]]).ravel()
                rel = _relative_changes(old, new)
                per_graph_rel.append(rel)
                per_graph_medians.append(float(np.median(rel)))
            row_ptr, row_col, row_val = _row_csr(permuted)
            ptr_out.append(row_ptr[1:] + ptr_out[-1][-1])
            col_out.append(row_col)
            val_out.append(row_val)
        ptr = np.concatenate(ptr_out).astype(np.int64)
        col = np.concatenate(col_out).astype(np.int16) if col_out else np.zeros(0, np.int16)
        val = np.concatenate(val_out).astype(np.uint16) if val_out else np.zeros(0, np.uint16)
        if int(ptr[-1]) != int(ptr_src[-1]):
            raise RuntimeError(f"{split}: permuted nnz changed")
        arrays[f"{split}_x_csr_ptr"] = ptr
        arrays[f"{split}_x_csr_col"] = col
        arrays[f"{split}_x_csr_val"] = val

        b_est = D.graph_b_from_csr(ptr, col, val, atom_ptr, n_graphs, p)
        b_ref = np.asarray(cache[f"{split}_b"], dtype=np.int64)
        b_recon_max = int(np.max(np.abs(b_est - b_ref)))
        pooled = np.concatenate(per_graph_rel) if per_graph_rel else np.zeros(0)
        global_stats = _global_cooccurrence(cache, split, ptr, col, val, p)
        checks["splits"][split] = {
            "n_graphs": n_graphs,
            "n_atoms": int(atom_ptr[-1]),
            "n_roles": p,
            "group_key": "((atom_class*6 + atom_charge)*6 + atom_h)",
            "group_check": group_check,
            "n_nontrivial_atom_groups": int(nontrivial_groups),
            "n_graphs_changed": int(changed_graphs),
            "fraction_graphs_changed": float(changed_graphs / max(n_graphs, 1)),
            "b_max_abs_diff_all_graphs": int(b_max_diff),
            "b_reconstruction_max_abs_diff": int(b_recon_max),
            "multiset_groups_checked": int(multiset_groups),
            "multiset_failures": int(multiset_fail),
            "cooccurrence_per_graph": {
                "pooled_pairs": _quantiles(pooled),
                "per_graph_median_of_medians": float(np.median(per_graph_medians))
                if per_graph_medians else None,
            },
            "cooccurrence_global": global_stats,
            "nnz_preserved": int(ptr[-1]) == int(ptr_src[-1]),
        }
        C.log(f"{split}: {n_graphs} graphs, b max diff {b_max_diff}, "
              f"multiset failures {multiset_fail}, "
              f"global coocc median {global_stats['relative_change'].get('median')}")

    checks["perm_seed"] = int(C.PERM_SEED)
    checks["perm_stream"] = ("single numpy.random.default_rng(1703); Train rows 0..3359 "
                             "then Valid rows 0..419; groups ascending raw label; "
                             "Generator.permuted(group_rows, axis=0) per group")
    checks["isolated_cache_sha256"] = C.EXPECTED["isolated_cache"]
    checks["x_source_sha256"] = C.EXPECTED["srr_cache_v1"]
    checks["assets"] = assets
    checks["passes"] = bool(all(
        v["group_check"]["id_mismatches"] == 0
        and v["group_check"]["n_mismatches"] == 0
        and v["b_max_abs_diff_all_graphs"] == 0
        and v["b_reconstruction_max_abs_diff"] == 0
        and v["multiset_failures"] == 0
        and v["multiset_groups_checked"] > 0
        for v in checks["splits"].values()))
    checks["test_accessed"] = False
    checks["teacher_accessed"] = False
    if not checks["passes"]:
        raise RuntimeError("permutation checks failed")

    C.atomic_write_npz(C.PERM_CACHE, arrays)
    manifest = {
        "schema": C.SCHEMA_PERM,
        "seed": int(C.PERM_SEED),
        "cache": {"path": str(C.PERM_CACHE.relative_to(C.REPO)),
                  "sha256": C.sha256_file(C.PERM_CACHE),
                  "bytes": int(C.PERM_CACHE.stat().st_size)},
        "isolated_cache_sha256": C.EXPECTED["isolated_cache"],
        "x_source_sha256": C.EXPECTED["srr_cache_v1"],
        "dictionary_content_sha256": C.EXPECTED["srr_dictionary_content"],
        "array_sha256": {k: C.sha256_array(v) for k, v in arrays.items()
                         if k not in ("schema", "seed")},
        "splits": {split: {
            "n_graphs": int(cache[f"{split}_n_atoms"].size),
            "n_atoms": int(cache[f"{split}_atom_ptr"][-1]),
            "nnz": int(arrays[f"{split}_x_csr_ptr"][-1]),
        } for split in C.SPLITS},
        "passes": True,
        "test_accessed": False,
        "teacher_accessed": False,
        "created_at": C.utcnow(),
    }
    C.write_json(C.PERM_MANIFEST, manifest)
    C.write_json(C.ANALYSIS / "permutation_checks.json", checks)
    C.write_json(C.ANALYSIS / "prepare.json", {
        "schema": "nlre-prepare-v1",
        "assets": assets,
        "permutation": checks,
        "perm_manifest": manifest,
        "created_at": C.utcnow(),
    })
    C.log(f"wrote {C.PERM_CACHE} sha256 {manifest['cache']['sha256']}")
    return {"assets": assets, "checks": checks, "manifest": manifest}


def main() -> int:
    out = build()
    C.log(f"prepare OK: perm manifest sha256 {out['manifest']['cache']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
