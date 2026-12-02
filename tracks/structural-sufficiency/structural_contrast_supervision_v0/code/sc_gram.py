"""Train-only structural co-occurrence Gram matrix for SCS v0.

Structural identities are the *real* historical k1/k2 keys of
``zinc_composition_transfer_v1/code/zct_keys.py`` (the same recursive builder
that produced the old coverage audit):

    k1(v) = (atom_type(v), sorted((bond_type, atom_type(u)) for u in N(v)))
    k2(v) = (atom_type(v), sorted((bond_type, k1(u)) for u in N(v)))

Vocabulary and statistics come from the **complete official Train split only**
(10,000 molecules, rows 0..9999 of the frozen LCRC train cache).  No valid/test
structure, label, prediction or support statistic enters the vocabulary.

Per molecule G:

    x1(G) = raw occurrence counts of every Train k1 type
    x2(G) = raw occurrence counts of every Train k2 type
    x_b(G) = x_b(G) / ||x_b(G)||_2                       (per block)
    x(G)  = concat(x1, x2) / sqrt(2)                     (so ||x||_2 = 1)
    K[i,j] = <x(G_i), x(G_j)>                            (cosine Gram)

No DF truncation, no IDF, no PCA, no label filtering.  K is materialised as a
10000 x 10000 FP32 dense matrix and gathered on GPU by train row id.
"""

from __future__ import annotations

import argparse
from typing import Mapping

import numpy as np
import scipy.sparse as sp

import sc_common as S


# ---------------------------------------------------------------------------
# raw graph cache -> counts
# ---------------------------------------------------------------------------

def _graph_cache(cache: Mapping) -> dict:
    """The minimal dict consumed by ``zct_keys._molecule_graphs``."""
    return {
        "n_molecules": int(cache["n_molecules"]),
        "atom_ptr": np.asarray(cache["atom_ptr"]),
        "bond_ptr": np.asarray(cache["bond_ptr"]),
        "atom_type": np.asarray(cache["atom_type"]),
        "bond_index": np.asarray(cache["bond_index"]),
        "bond_type": np.asarray(cache["bond_type"]),
    }


def build_counts(verbose: bool = True) -> dict:
    """Build sparse Train k1/k2 occurrence-count blocks with the frozen builder."""
    import zct_keys as Z  # frozen historical key definition (imported, not copied)

    train = S.cached_lc("train")
    n_mol = int(train["n_molecules"])
    graph = _graph_cache(train)
    out, slices = Z.build_joint({"train": graph})
    if slices["train"]["n_molecules"] != n_mol:
        raise RuntimeError("key builder did not visit every Train molecule")
    n_k1 = int(out["n_key1"])
    n_k2 = int(out["n_key2"])
    atom_k1 = np.asarray(out["atom_key1"], dtype=np.int64)
    atom_k2 = np.asarray(out["atom_key2"], dtype=np.int64)
    ptr = np.asarray(train["atom_ptr"], dtype=np.int64)
    if len(atom_k1) != int(ptr[-1]):
        raise RuntimeError("k1 atom count does not match the Train cache")

    rows = np.repeat(np.arange(n_mol, dtype=np.int64), np.diff(ptr))
    X1 = sp.csr_matrix(
        (np.ones(len(atom_k1), dtype=np.int32), (rows, atom_k1)), shape=(n_mol, n_k1)
    )
    X2 = sp.csr_matrix(
        (np.ones(len(atom_k2), dtype=np.int32), (rows, atom_k2)), shape=(n_mol, n_k2)
    )
    if verbose:
        S.log(f"[gram] k1 types={n_k1} k2 types={n_k2} nnz=({X1.nnz}, {X2.nnz})")
    return {
        "X1": X1,
        "X2": X2,
        "n_mol": n_mol,
        "n_k1": n_k1,
        "n_k2": n_k2,
        "n_atoms": int(ptr[-1]),
        "train_cache": S.frozen_cache_provenance("train", train),
        "k1_key_definition": "zct_keys.build_joint (depth-1 rooted typed neighbourhood)",
        "k2_key_definition": "zct_keys.build_joint (depth-2 rooted typed branch multiset)",
    }


def save_artifact(built: dict) -> dict:
    S.ensure_dir(S.GRAM)
    x_path = S.GRAM / "sc_x_train.npz"
    np.savez_compressed(
        x_path,
        x1_data=built["X1"].data,
        x1_indices=built["X1"].indices,
        x1_indptr=built["X1"].indptr,
        x1_shape=np.asarray(built["X1"].shape, dtype=np.int64),
        x2_data=built["X2"].data,
        x2_indices=built["X2"].indices,
        x2_indptr=built["X2"].indptr,
        x2_shape=np.asarray(built["X2"].shape, dtype=np.int64),
    )
    meta = {
        "artifact": S.track_rel(x_path),
        "artifact_sha256": S.sha256_file(x_path),
        "n_molecules": int(built["n_mol"]),
        "n_k1_types": int(built["n_k1"]),
        "n_k2_types": int(built["n_k2"]),
        "n_atom_occurrences_train": int(built["n_atoms"]),
        "nnz": {"k1": int(built["X1"].nnz), "k2": int(built["X2"].nnz)},
        "normalisation": "per-block L2, concat / sqrt(2)",
        "vocabulary_source": "official Train split only (10000 molecules)",
        "labels_used": False,
        "valid_or_test_used": False,
        "train_cache": built["train_cache"],
        "k1_key_definition": built["k1_key_definition"],
        "k2_key_definition": built["k2_key_definition"],
        "created": S.now(),
    }
    S.write_json(S.GRAM / "gram_meta.json", meta)
    return meta


def load_artifact() -> dict:
    path = S.GRAM / "sc_x_train.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing Gram count artifact {path}")
    z = np.load(path)
    X1 = sp.csr_matrix(
        (z["x1_data"], z["x1_indices"], z["x1_indptr"]), shape=tuple(int(v) for v in z["x1_shape"])
    )
    X2 = sp.csr_matrix(
        (z["x2_data"], z["x2_indices"], z["x2_indptr"]), shape=tuple(int(v) for v in z["x2_shape"])
    )
    return {"X1": X1, "X2": X2, "meta": S.read_json(S.GRAM / "gram_meta.json")}


def x_matrix(built: Mapping) -> np.ndarray:
    """Dense ``x(G)`` with per-block L2 normalisation, shape (n_mol, n_k1 + n_k2)."""
    X1 = built["X1"].astype(np.float64).toarray()
    X2 = built["X2"].astype(np.float64).toarray()
    n1 = np.linalg.norm(X1, axis=1)
    n2 = np.linalg.norm(X2, axis=1)
    if (n1 <= 0).any() or (n2 <= 0).any():
        raise RuntimeError("a Train molecule has an empty structural block")
    X1 /= n1[:, None]
    X2 /= n2[:, None]
    X = np.concatenate([X1, X2], axis=1) / np.sqrt(2.0)
    return X.astype(np.float32)


def gram_fp32(X: np.ndarray, chunk: int = 500) -> np.ndarray:
    """``K = X X^T`` as a dense FP32 matrix (chunked to bound peak memory)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    n = X.shape[0]
    K = np.empty((n, n), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        K[start:stop] = X[start:stop] @ X.T
    return K


def gram_reference_rows(X: np.ndarray, rows) -> np.ndarray:
    """FP64 reference rows of ``K`` for independent verification."""
    X64 = np.asarray(X, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.int64)
    return (X64[rows] @ X64.T).astype(np.float64)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SCS v0 Train-only structural Gram")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p_ref = sub.add_parser("reference")
    p_ref.add_argument("--rows", type=int, default=16)
    args = parser.parse_args(argv)

    if args.cmd == "build":
        built = build_counts()
        meta = save_artifact(built)
        S.log(str({k: meta[k] for k in ("n_molecules", "n_k1_types", "n_k2_types",
                                        "artifact_sha256")}))
        return 0
    if args.cmd == "reference":
        built = load_artifact()
        X = x_matrix(built)
        K = gram_fp32(X)
        rows = np.arange(args.rows, dtype=np.int64)
        ref = gram_reference_rows(X, rows)
        diag = np.diag(K)
        S.log(f"diag max|1-K_ii|={float(np.max(np.abs(diag - 1.0))):.3e} "
              f"sym max|K-K^T|={float(np.max(np.abs(K - K.T))):.3e} "
              f"fp32-vs-fp64 max|dK|={float(np.max(np.abs(K[rows] - ref))):.3e} "
              f"K range [{float(K.min()):.4f}, {float(K.max()):.4f}]")
        S.ensure_dir(S.GRAM)
        np.save(S.GRAM / "gram_check_rows_fp64.npy", ref)
        S.write_json(S.GRAM / "gram_check_rows_meta.json", {
            "rows": int(args.rows),
            "row_ids": [int(r) for r in rows],
            "reference": "numpy FP64 X[:rows] @ X.T, independent of the FP32 build",
            "fp32_vs_fp64_max_abs_error": float(np.max(np.abs(K[rows] - ref))),
            "diag_max_abs_error_fp32": float(np.max(np.abs(diag - 1.0))),
            "symmetry_max_abs_error_fp32": float(np.max(np.abs(K - K.T))),
            "gram_min": float(K.min()),
            "gram_max": float(K.max()),
            "n_molecules": int(K.shape[0]),
            "created": S.now(),
        })
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
