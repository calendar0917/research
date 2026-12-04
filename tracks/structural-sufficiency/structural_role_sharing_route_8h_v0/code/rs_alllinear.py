"""Isolated ALL-LINEAR expressiveness diagnostic (P0 section 5.5).

This is the only module that reads the historical SSO Teacher response cache.
It is deliberately separate from every task model: its numbers are never used
for feature selection, hyper-parameters, checkpoints or model choice.

Question: with the complete exact attributed 1-5-node rooted role set (no
frequency truncation), what is the *unregularised* least-squares in-sample
explanation of the cached Teacher responses, and how does it compare with the
old 1018-role X-LINEAR and the (unconverged) SHARED-ALL operator?
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

import rs_common as C

TEACHER = (C.STRUCT / "shared_slot_operator_pilot_v0" / "data" / "teacher_z_v1.npz")
TEACHER_SHA256 = "f0e93b6a1b0f57b08b1b4c24ad1c6f9f4ea4b1e3d1b5c3a9a5bc0cba1a0e2f11"


def _load_teacher() -> dict[str, np.ndarray]:
    sha = C.sha256_file(TEACHER)
    with np.load(TEACHER, allow_pickle=False) as handle:
        out = {k: np.asarray(handle[k]) for k in handle.files}
    out["_sha256"] = np.asarray(sha)
    return out


def _design(split: str, mode: str) -> tuple[sp.csr_matrix, dict[str, np.ndarray]]:
    with np.load(C.DATA / split / f"{mode}_x.npz", allow_pickle=False) as handle:
        payload = {k: np.asarray(handle[k]) for k in handle.files}
    n_atoms = int(payload["graph_atom_ptr"][-1])
    p = int(payload["role_occ"].size)
    mat = sp.csr_matrix((payload["x_val"].astype(np.float64),
                         payload["x_idx"].astype(np.int64),
                         payload["x_ptr"].astype(np.int64)),
                        shape=(n_atoms, p))
    return mat, payload


def _r2(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y - pred) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def _group_ceiling(x: sp.csr_matrix, y: np.ndarray) -> dict[str, Any]:
    """In-sample R^2 of the exact-X group mean (upper bound for f(X))."""
    dense_rows = np.asarray(x.todense()) if x.shape[1] <= 1200 else None
    if dense_rows is None:
        # hash rows to groups without a dense P-wide matrix
        keys = []
        for i in range(x.shape[0]):
            v0, v1 = x.indptr[i], x.indptr[i + 1]
            keys.append(tuple(zip(x.indices[v0:v1].tolist(), x.data[v0:v1].tolist())))
        uniq = {k: j for j, k in enumerate(sorted(set(keys)))}
        group = np.asarray([uniq[k] for k in keys], np.int64)
    else:
        _, group = np.unique(dense_rows, axis=0, return_inverse=True)
        group = group.reshape(-1)
    n_groups = int(group.max()) + 1
    counts = np.bincount(group, minlength=n_groups).astype(np.float64)
    means = np.zeros((n_groups, y.shape[1]))
    for c in range(y.shape[1]):
        means[:, c] = np.bincount(group, weights=y[:, c], minlength=n_groups) / counts
    pred = means[group]
    return {"n_groups": n_groups, "r2": _r2(y, pred).tolist(),
            "r2_mean": float(np.mean(_r2(y, pred)))}


def solve(x: sp.csr_matrix, y: np.ndarray, *, atol: float = 1e-10,
          maxiter: int = 4000) -> dict[str, Any]:
    n, p = x.shape
    design = sp.hstack([x, np.ones((n, 1))], format="csr")
    rows = []
    coefs = []
    for c in range(y.shape[1]):
        t = time.perf_counter()
        res = lsmr(design, y[:, c], atol=atol, btol=atol, conlim=1e10,
                   maxiter=maxiter, show=False)
        coef = res[0]
        istop, itn, normar, normA, condA, normx = res[1], res[2], res[3], res[4], res[5], res[6]
        resid = design @ coef - y[:, c]
        rows.append({
            "channel": c, "istop": int(istop), "iterations": int(itn),
            "norm_ar": float(normar), "norm_A": float(normA),
            "cond_A": float(condA), "norm_x": float(normx),
            "residual_l2": float(np.linalg.norm(resid)),
            "relative_residual": float(np.linalg.norm(resid) / max(1e-12, np.linalg.norm(y[:, c]))),
            "seconds": time.perf_counter() - t,
        })
        coefs.append(coef)
    coef_mat = np.stack(coefs, axis=1)
    pred = design @ coef_mat
    r2 = _r2(y, pred)
    return {"channels": rows, "r2": r2.tolist(), "r2_mean": float(np.mean(r2)),
            "coefficients_tail_norm": float(np.linalg.norm(coef_mat[-1])),
            "design_shape": [int(n), int(p + 1)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atol", type=float, default=1e-10)
    parser.add_argument("--maxiter", type=int, default=4000)
    args = parser.parse_args()
    out: dict[str, Any] = {
        "schema": "srsr-all-linear-v1",
        "isolation": {
            "purpose": "expressiveness diagnostic only; never used for model selection",
            "reads": [str(TEACHER.relative_to(C.REPO)),
                      str((C.DATA / "TR" / "CORE_x.npz").relative_to(C.REPO)),
                      str((C.DATA / "TR" / "ALL_x.npz").relative_to(C.REPO))],
            "writes": [str((C.ANALYSIS / "all_linear.json").relative_to(C.REPO))],
            "used_by_task_models": False,
        },
        "test_accessed": False,
    }
    teacher = _load_teacher()
    out["teacher"] = {
        "path": str(TEACHER), "sha256": str(teacher["_sha256"]),
        "cache_schema": str(teacher["schema"]),
        "train_z_shape": list(teacher["train_z"].shape),
        "train_pred_raw_rmse": float(np.sqrt(np.mean(
            (teacher["train_pred_raw"] - np.load(
                C.STRUCT / "common_readout_confirmation_v1" / "data"
                / "mollipo_train_valid_v1.npz")["labels_train"]) ** 2))),
    }
    y = teacher["train_z"].astype(np.float64)
    out["teacher"]["z_mean"] = y.mean(axis=0).tolist()
    out["teacher"]["z_std"] = y.std(axis=0).tolist()
    z_std = (y - y.mean(axis=0)) / y.std(axis=0)

    for mode in ("CORE", "ALL"):
        x, payload = _design("TR", mode)
        # atom-order identity against the teacher cache
        order_ok = bool(np.array_equal(payload["graph_atom_ptr"],
                                       teacher["train_atom_ptr"]))
        zero_cols = int(x.shape[1] - np.unique(x.indices).size)
        out[mode] = {
            "design_shape": list(map(int, x.shape)),
            "nnz": int(x.nnz),
            "zero_columns": zero_cols,
            "atom_order_matches_teacher_cache": order_ok,
            "group_ceiling_standardised": _group_ceiling(x, z_std),
            "least_squares_standardised": solve(x, z_std, atol=args.atol,
                                                maxiter=args.maxiter),
            "least_squares_raw": solve(x, y, atol=args.atol, maxiter=args.maxiter),
        }
        C.log(f"{mode}: shape {x.shape} nnz {x.nnz} "
              f"R2std {out[mode]['least_squares_standardised']['r2_mean']:.4f} "
              f"ceiling {out[mode]['group_ceiling_standardised']['r2_mean']:.4f}")
    out["historical_comparison"] = {
        "source": "shared_slot_operator_pilot_v0/REPORT.md",
        "linear_1019_columns_train_r2": 0.8206,
        "mlp_1018_128_4_train_r2": 0.9515,
        "shared_all_train_r2": 0.6944,
        "shared_all_converged": False,
        "note": "R2 computed on standardised teacher responses, Train; "
                "the shared-all probe was not converged in that round",
    }
    C.write_json(C.ANALYSIS / "all_linear.json", out)
    C.log("wrote analysis/all_linear.json")


if __name__ == "__main__":
    main()
