"""Alternative fixed shared bases over the real ALL role space (Fit only).

* ``SIZE-128``   : one SVD block per structure size (1..5), dimensions
  ``[16, 24, 24, 32, 32]`` concatenated as *separate coordinates* (block sparse),
  leftover dimensions (when a block's numerical rank is smaller) redistributed
  from largest to smallest size.  Overall mean row squared norm = 1.
* ``OCC-128``    : top 128 right singular directions of ``G = log1p(X_fit) F``
  (the actual Fit atom occupancy, *not* the dictionary entries), mapped back to
  role space with ``orth(F V)`` and normalised like the historical ``D``.
* ``RANDOM-128`` : fixed random role projection (seed 1703), column-orthonormal,
  same overall row-norm rule.

No labels, no Teacher information: everything is built from the Fit molecule set
and the frozen structural enumeration.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

import sp_common as C

SIZE_ALLOC = {1: 16, 2: 24, 3: 24, 4: 32, 5: 32}
TOTAL_DIM = 128


def _sign_fix(u: np.ndarray) -> np.ndarray:
    u = np.array(u, dtype=np.float64, copy=True)
    for col in range(u.shape[1]):
        idx = int(np.argmax(np.abs(u[:, col])))
        if u[idx, col] < 0:
            u[:, col] *= -1.0
    return u


def _normalise_rows(basis: np.ndarray) -> tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(np.sum(basis.astype(np.float64) ** 2, axis=1))))
    return (basis / rms).astype(np.float32), rms


def build_size(split: str) -> dict[str, Any]:
    f = C.full_desc(split).astype(np.float64)
    k = C.role_k(split)
    p = int(k.size)
    basis = np.zeros((p, TOTAL_DIM), dtype=np.float64)
    alloc = dict(SIZE_ALLOC)
    # numerical rank per size
    blocks: dict[int, dict[str, Any]] = {}
    for size in C.DICT_SIZES:
        rows = np.flatnonzero(k == size)
        mat = f[rows]
        u, s, _ = np.linalg.svd(mat, full_matrices=False)
        tol = max(mat.shape) * np.finfo(np.float64).eps * (float(s[0]) if s.size else 0.0)
        rank = int(np.sum(s > tol))
        blocks[size] = {"rows": rows, "u": u, "s": s, "rank": rank,
                        "n_roles": int(rows.size), "raw_dim": int(mat.shape[1])}
    # deterministic redistribution of leftover dimensions: largest size first
    leftover = 0
    for size in C.DICT_SIZES:
        need = alloc[size]
        if blocks[size]["rank"] < need:
            leftover += need - blocks[size]["rank"]
            alloc[size] = blocks[size]["rank"]
    guard = 0
    while leftover > 0 and guard < 10 * TOTAL_DIM:
        guard += 1
        progressed = False
        for size in sorted(C.DICT_SIZES, reverse=True):
            cap = int(blocks[size]["u"].shape[1])
            if alloc[size] < cap:
                alloc[size] += 1
                leftover -= 1
                progressed = True
                if leftover == 0:
                    break
        if not progressed:
            break
    if sum(alloc.values()) != TOTAL_DIM:
        raise RuntimeError(f"size allocation does not sum to {TOTAL_DIM}: {alloc}")
    cursor = 0
    for size in C.DICT_SIZES:
        q = alloc[size]
        rows = blocks[size]["rows"]
        u = _sign_fix(blocks[size]["u"][:, :q])
        basis[rows, cursor:cursor + q] = u
        blocks[size]["allocated"] = int(q)
        cursor += q
    basis, raw_rms = _normalise_rows(basis)
    return {"basis": basis, "allocation": {str(s): int(alloc[s]) for s in C.DICT_SIZES},
            "blocks": {str(s): {"n_roles": b["n_roles"], "rank": b["rank"],
                                "allocated": b["allocated"],
                                "singular_top": float(b["s"][0]),
                                "singular_last_alloc": float(
                                    b["s"][min(b["allocated"], b["s"].size) - 1])}
                       for s, b in blocks.items()},
            "pre_normalisation_row_rms": raw_rms,
            "leftover_dimensions": int(leftover)}


def build_occ(split: str, chunk: int = 8192) -> dict[str, Any]:
    f = C.full_desc(split).astype(np.float32)
    x = C.load_x(split)
    n_fit = int(x["graph_atom_ptr"][2856])
    p, raw_dim = f.shape
    gram = np.zeros((raw_dim, raw_dim), dtype=np.float64)
    u = C.sparse_counts(split, "LOG")
    u_fit = u[:n_fit]
    for start in range(0, n_fit, chunk):
        stop = min(n_fit, start + chunk)
        g = np.asarray(u_fit[start:stop] @ f, dtype=np.float64)
        gram += g.T @ g
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    keep = int(min(128, int(np.sum(evals > max(1e-10, evals[0] * 1e-12)))))
    v = evecs[:, :keep]
    proj = np.asarray(f @ v.astype(np.float32), dtype=np.float64)
    q, r = np.linalg.qr(proj)
    diag = np.abs(np.diag(r))
    sign = np.sign(np.diag(r))
    q = q * sign
    basis, raw_rms = _normalise_rows(q)
    return {"basis": basis, "eigenvalues_top": evals[:8].tolist(),
            "eigenvalue_ratio_1_128": float(evals[0] / max(evals[keep - 1], 1e-30)),
            "rank_kept": keep, "qr_min_abs_diag": float(diag.min()),
            "pre_normalisation_row_rms": raw_rms,
            "n_fit_atoms": int(n_fit), "raw_dim": int(raw_dim)}


def build_random(split: str) -> dict[str, Any]:
    p = int(C.role_k(split).size)
    rng = np.random.default_rng(C.PERM_SEED)
    raw = rng.standard_normal((p, TOTAL_DIM))
    q, r = np.linalg.qr(raw)
    basis, raw_rms = _normalise_rows(q)
    return {"basis": basis, "pre_normalisation_row_rms": raw_rms,
            "column_norm_max_dev": float(np.max(np.abs(
                np.sum(q.astype(np.float64) ** 2, axis=0) - 1.0))),
            "seed": int(C.PERM_SEED)}


def diagnostics(split: str, name: str, basis: np.ndarray, extra: dict[str, Any]) -> dict[str, Any]:
    global_d = C.load_desc(split)["basis"].astype(np.float64)
    b = basis.astype(np.float64)
    gnorm = np.sum(global_d ** 2, axis=1)
    bnorm = np.sum(b ** 2, axis=1)
    # column Gram (redundancy of the shared coordinates)
    gram = b.T @ b if b.shape[1] <= 2000 else None
    out = {"split": split, "representation": name, "dim": int(b.shape[1]),
           "n_roles": int(b.shape[0]),
           "mean_row_sq_norm": float(bnorm.mean()),
           "row_sq_norm_std": float(bnorm.std()),
           "row_sq_norm_min": float(bnorm.min()),
           "row_sq_norm_max": float(bnorm.max()),
           "zero_rows": int(np.sum(bnorm <= 1e-14)),
           "cosine_to_global_128": None, **extra}
    if b.shape[1] == global_d.shape[1]:
        num = np.sum(b * global_d, axis=1)
        den = np.maximum(1e-12, np.sqrt(bnorm * gnorm))
        out["cosine_to_global_128"] = {
            "mean": float(np.mean(num / den)), "mean_abs": float(np.mean(np.abs(num / den))),
            "median_abs": float(np.median(np.abs(num / den)))}
    if gram is not None:
        ev = np.linalg.eigvalsh(gram)
        out["column_gram"] = {"min_eig": float(ev.min()), "max_eig": float(ev.max()),
                              "condition": float(ev.max() / max(ev.min(), 1e-30)),
                              "rank_1e-6": int(np.sum(ev > 1e-6 * ev.max()))}
    return out


def build(split: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    out: dict[str, Any] = {"split": split, "identity_sha256": C.load_split(split)["identity_sha256"]}
    payload: dict[str, np.ndarray] = {}
    size = build_size(split)
    occ = build_occ(split)
    rand = build_random(split)
    for name, res in (("SIZE-128", size), ("OCC-128", occ), ("RANDOM-128", rand)):
        payload[name] = res["basis"]
        out[name] = diagnostics(split, name, res["basis"],
                                {k: v for k, v in res.items() if k != "basis"})
    C.atomic_write_npz(C.DATA / split / "bases.npz", payload)
    global_b = C.load_desc(split)["basis"]
    out["GLOBAL-128"] = diagnostics(split, "GLOBAL-128", global_b, {})
    out["FULL-DESC"] = {"split": split, "representation": "FULL-DESC",
                        "dim": int(C.full_desc(split).shape[1]),
                        "n_roles": int(global_b.shape[0]),
                        "identity": "six L2-row-normalised descriptor blocks, concatenated"}
    out["bases_sha256"] = C.sha256_file(C.DATA / split / "bases.npz")
    out["seconds"] = time.perf_counter() - t0
    C.write_json(C.ANALYSIS / f"basis_{split}.json", out)
    C.log(f"{split}: bases built in {out['seconds']:.1f}s "
          f"({C.sha256_file(C.DATA / split / 'bases.npz')[:16]})")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(C.SPLITS))
    args = parser.parse_args()
    build(args.split)


if __name__ == "__main__":
    main()
