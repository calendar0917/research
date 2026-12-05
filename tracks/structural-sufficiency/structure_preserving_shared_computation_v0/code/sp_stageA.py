"""Task A: where does the shared representation lose linear response capacity?

Isolated CPU entry point.  Reads the frozen Teacher cache (Train keys only) as a
*frozen function's* per-atom response; no Teacher quantity reaches any task model.
Fit molecules -> fit, Dev molecules -> evaluate, Fit-only standardisation.

Representations: EXACT (complete ALL role space), FULL-DESC (untruncated
descriptor matrix), GLOBAL-128 (historical SVD basis), SIZE-128, OCC-128,
RANDOM-128.  One stable solve rule: Fit-internal scaffold 85/15 alpha selection
on a fixed grid, then the full-Fit LSMR ridge solve with correct diagnostics.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, lsmr

import sp_common as C
import scg_stageA as A

ALPHAS = (0.01, 1.0, 100.0, 1000.0)
CASES = {
    "EXACT": ("RAW", "RAW-SCALED", "LOG"),
    "FULL-DESC": ("RAW", "RAW-SCALED", "LOG"),
    "GLOBAL-128": ("RAW", "RAW-SCALED", "LOG"),
    "SIZE-128": ("RAW",),
    "OCC-128": ("RAW",),
    "RANDOM-128": ("RAW",),
}


def _weighted_counts(split: str, transform: str) -> sp.csr_matrix:
    x = C.load_x(split)
    vals = x["x_val"].astype(np.float32)
    if transform == "LOG":
        vals = np.log1p(vals)
    elif transform == "RAW-SCALED":
        scale = x["size_scale"].astype(np.float64)
        vals = vals / np.maximum(1.0, scale[x["role_k"].astype(np.int64) - 1])[x["x_idx"]]
    elif transform != "RAW":
        raise KeyError(transform)
    return sp.csr_matrix((vals, x["x_idx"].astype(np.int64), x["x_ptr"].astype(np.int64)),
                         shape=(int(x["graph_atom_ptr"][-1]), int(x["role_k"].size)))


def design(split: str, repr_name: str, transform: str) -> Any:
    u = _weighted_counts(split, transform)
    if repr_name == "EXACT":
        return u
    d = C.basis(split, repr_name)
    if d.shape[1] == u.shape[1]:          # EXACT is the identity representation
        return u
    out = u @ d.astype(np.float32)
    return np.asarray(out, dtype=np.float64)


def _operator(x: Any, alpha: float) -> LinearOperator:
    n = int(x.shape[0])
    p = int(x.shape[1])
    sq = np.sqrt(float(alpha))

    def mv(v):
        head = x @ v[:-1] + v[-1]
        return np.concatenate([np.asarray(head, dtype=np.float64).ravel(),
                               sq * v[:-1]])

    def rmv(u):
        r = u[:n]
        s = u[n:]
        return np.concatenate([np.asarray(x.T @ r, dtype=np.float64).ravel()
                               + sq * s, np.asarray([r.sum()])])

    return LinearOperator((n + p, p + 1), matvec=mv, rmatvec=rmv,
                          dtype=np.float64)


def ridge_solve(x: Any, y: np.ndarray, alpha: float, *, maxiter: int = 4000,
                atol: float = 1e-9) -> dict[str, Any]:
    op = _operator(x, alpha)
    coefs, diags = [], []
    n = int(x.shape[0])
    for c in range(y.shape[1]):
        rhs = np.zeros(op.shape[0])
        rhs[:n] = y[:, c]
        t = time.perf_counter()
        res = lsmr(op, rhs, atol=atol, btol=atol, conlim=1e10, maxiter=int(maxiter),
                   show=False)
        xv, istop, itn, normr, normar, norma, conda, normx = (
            res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7])
        diags.append({"channel": c, "istop": int(istop), "iterations": int(itn),
                      "norm_r": float(normr), "norm_ar": float(normar),
                      "norm_a": float(norma), "cond_a": float(conda),
                      "norm_x": float(normx),
                      "converged": bool(int(istop) in (1, 2)),
                      "relative_residual": float(normr / max(1e-30, np.linalg.norm(rhs))),
                      "seconds": float(time.perf_counter() - t)})
        coefs.append(np.asarray(xv))
    return {"coef": np.stack(coefs, axis=0), "diagnostics": diags,
            "all_converged": bool(all(d["converged"] for d in diags)),
            "max_iterations": int(max(d["iterations"] for d in diags)),
            "min_istop": int(min(d["istop"] for d in diags)),
            "max_istop": int(max(d["istop"] for d in diags)),
            "max_cond_a": float(max(d["cond_a"] for d in diags)),
            "seconds": float(sum(d["seconds"] for d in diags))}


def _predict(x, coef: np.ndarray, mask: np.ndarray) -> np.ndarray:
    pred = x[mask] @ coef[:, :-1].T + coef[:, -1]
    return np.asarray(pred, dtype=np.float64)


def _mse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((y - pred) ** 2))


def _select_alpha(x: Any, y: np.ndarray, design_info: Mapping[str, Any]) -> dict[str, Any]:
    m_tr = A.graph_mask(design_info["row_id"], design_info["row_per_atom"],
                        design_info["inner_train"])
    m_va = A.graph_mask(design_info["row_id"], design_info["row_per_atom"],
                        design_info["inner_val"])
    x_tr, y_tr = x[m_tr], y[m_tr]
    x_va, y_va = x[m_va], y[m_va]
    # dense high-dimensional designs use a reduced inner iteration budget
    # (documented in ERRATA); shared and sparse designs keep the frozen 1500
    inner_maxiter = 1500 if int(x.shape[1]) <= 256 else 600
    records = []
    for alpha in ALPHAS:
        fit = ridge_solve(x_tr, y_tr, alpha, maxiter=inner_maxiter, atol=1e-6)
        pred = _predict(x_va, fit["coef"], np.ones(x_va.shape[0], bool))
        sse = float(np.sum((y_va - pred) ** 2))
        records.append({"alpha": float(alpha), "inner_val_sse": sse,
                        "inner_val_r2_mean": float(np.mean(A.r2_per_channel(y_va, pred))),
                        "istop": [d["istop"] for d in fit["diagnostics"]],
                        "iterations": fit["max_iterations"], "seconds": fit["seconds"]})
        C.log(f"    alpha {alpha:g}: inner SSE {sse:.1f} "
              f"(istop {fit['min_istop']}-{fit['max_istop']}, {fit['seconds']:.1f}s)")
    best = min(records, key=lambda r: r["inner_val_sse"])
    return {"records": records, "alpha": float(best["alpha"]),
            "criterion": "Fit-internal scaffold-group 85/15 SSE"}


def _spectrum(x: Any, dim_limit: int = 1200) -> dict[str, Any]:
    if int(x.shape[1]) > dim_limit:
        return {"status": "skipped_large_sparse_design",
                "note": "rank not enumerated for the complete role space; LSMR cond_a reported"}
    dense = x.toarray() if sp.issparse(x) else np.asarray(x)
    gram = dense.T @ dense
    ev = np.linalg.eigvalsh(gram)
    ev = np.maximum(ev, 0.0)
    tol = max(gram.shape) * np.finfo(np.float64).eps * max(ev.max(), 1e-30)
    rank = int(np.sum(ev > tol))
    return {"status": "computed", "rank": rank, "dim": int(dense.shape[1]),
            "condition": float(np.sqrt(ev.max() / max(ev.min(), 1e-30))),
            "singular_top": float(np.sqrt(ev.max())),
            "singular_min": float(np.sqrt(ev.min()))}


def fit_eval(x: Any, y: np.ndarray, info: Mapping[str, Any], alpha: float) -> dict[str, Any]:
    full_maxiter = 4000 if int(x.shape[1]) <= 256 else 2000
    fit = ridge_solve(x[info["fit_mask"]], y[info["fit_mask"]], alpha,
                      maxiter=full_maxiter)
    pf = _predict(x, fit["coef"], info["fit_mask"])
    pd = _predict(x, fit["coef"], info["dev_mask"])
    yf, yd = y[info["fit_mask"]], y[info["dev_mask"]]
    return {"alpha": float(alpha), "method": "ridge_lsmr",
            "fit_r2_mean": float(np.mean(A.r2_per_channel(yf, pf))),
            "dev_r2_mean": float(np.mean(A.r2_per_channel(yd, pd))),
            "fit_r2": A.r2_per_channel(yf, pf).tolist(),
            "dev_r2": A.r2_per_channel(yd, pd).tolist(),
            "fit_mse": _mse(yf, pf), "dev_mse": _mse(yd, pd),
            "fit_sse": float(np.sum((yf - pf) ** 2)),
            "dev_sse": float(np.sum((yd - pd) ** 2)),
            "solver": {"all_converged": fit["all_converged"],
                       "istop": [d["istop"] for d in fit["diagnostics"]],
                       "iterations": [d["iterations"] for d in fit["diagnostics"]],
                       "max_cond_a": fit["max_cond_a"],
                       "relative_residual": [d["relative_residual"] for d in fit["diagnostics"]]},
            "n_fit_atoms": int(info["fit_mask"].sum()),
            "n_dev_atoms": int(info["dev_mask"].sum())}


def pinv_eval(x: Any, y: np.ndarray, info: Mapping[str, Any],
              rcond: float = 1e-6) -> dict[str, Any]:
    """Truncated pseudo-inverse for the shared (low-dimensional) representations."""
    dense = np.asarray(x, dtype=np.float64)
    xf = np.concatenate([dense[info["fit_mask"]],
                         np.ones((int(info["fit_mask"].sum()), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(xf, y[info["fit_mask"]], rcond=float(rcond))
    pf = xf @ coef
    xd = np.concatenate([dense[info["dev_mask"]],
                         np.ones((int(info["dev_mask"].sum()), 1))], axis=1)
    pd = xd @ coef
    yf, yd = y[info["fit_mask"]], y[info["dev_mask"]]
    s = np.linalg.svd(xf, compute_uv=False)
    return {"method": "truncated_pinv", "rcond": float(rcond),
            "fit_r2_mean": float(np.mean(A.r2_per_channel(yf, pf))),
            "dev_r2_mean": float(np.mean(A.r2_per_channel(yd, pd))),
            "fit_mse": _mse(yf, pf), "dev_mse": _mse(yd, pd),
            "fit_r2": A.r2_per_channel(yf, pf).tolist(),
            "dev_r2": A.r2_per_channel(yd, pd).tolist(),
            "effective_rank": int(np.sum(s > rcond * s[0])),
            "condition": float(s[0] / max(s[-1], 1e-30)),
            "singular_top": float(s[0]), "singular_min": float(s[-1])}


def run(split: str, cases: Mapping[str, Sequence[str]] = CASES) -> dict[str, Any]:
    t0 = time.perf_counter()
    teacher = A.load_teacher()
    data = A.split_design(split, teacher)
    info = A._design_common(split, data)
    y = data["y_std"]
    out: dict[str, Any] = {
        "schema": "spsc-taskA-v1", "split": split,
        "teacher_sha256": teacher["sha256"], "teacher_keys_read": teacher["keys_read"],
        "teacher_atom_ptr_identical": teacher["atom_ptr_identical_to_round"],
        "teacher_row_ids_identical": teacher["row_ids_identical_to_round"],
        "n_fit_atoms": int(info["fit_mask"].sum()),
        "n_dev_atoms": int(info["dev_mask"].sum()),
        "n_fit_graphs": int(data["n_fit_graphs"]),
        "alphabetic_note": "Fit molecules fit, Dev molecules evaluate; no Dev Teacher tuning",
        "test_accessed": False, "results": {}, "seconds": {},
    }
    prev_path = C.ANALYSIS / f"taskA_{split}.json"
    if prev_path.is_file():
        prev = C.read_json(prev_path)
        if isinstance(prev.get("results"), dict):
            out["results"].update(prev["results"])
            out["seconds"].update(prev.get("seconds", {}))
    done_keys = set(out["results"])
    for repr_name, transforms in cases.items():
        for transform in transforms:
            key = f"{repr_name}|{transform}"
            if key in done_keys:
                C.log(f"{split} {key}: already computed, skipping")
                continue
            t = time.perf_counter()
            C.log(f"{split} {key}: building design")
            x = design(split, repr_name, transform)
            dim = int(x.shape[1])
            rec: dict[str, Any] = {"representation": repr_name, "transform": transform,
                                   "dim": dim,
                                   "kind": ("sparse" if sp.issparse(x) else "dense"),
                                   "nnz": int(x.nnz) if sp.issparse(x) else None}
            sel = _select_alpha(x, y, info)
            rec["alpha_selection"] = sel
            rec["ridge"] = fit_eval(x, y, info, sel["alpha"])
            if dim <= 256:
                rec["pinv"] = pinv_eval(x, y, info)
            if dim <= 1200:
                xf = x[info["fit_mask"]]
                rec["spectrum"] = _spectrum(xf)
            else:
                rec["spectrum"] = _spectrum(x)
            rec["seconds"] = time.perf_counter() - t
            out["results"][key] = rec
            out["seconds"][key] = rec["seconds"]
            out["seconds_total"] = time.perf_counter() - t0
            C.write_json(C.ANALYSIS / f"taskA_{split}.json", out)   # incremental
            C.log(f"{split} {key}: dim {dim} alpha {sel['alpha']:g} "
                  f"fit R2 {rec['ridge']['fit_r2_mean']:.4f} "
                  f"dev R2 {rec['ridge']['dev_r2_mean']:.4f} ({rec['seconds']:.0f}s)")
            del x
    out["seconds_total"] = time.perf_counter() - t0
    C.write_json(C.ANALYSIS / f"taskA_{split}.json", out)
    C.log(f"{split}: task A done in {out['seconds_total']:.0f}s")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(C.SPLITS))
    parser.add_argument("--only", default=None,
                        help="comma separated repr|transform keys")
    args = parser.parse_args()
    cases = CASES
    if args.only:
        wanted = [k for k in args.only.split(",") if k]
        cases = {}
        for key in wanted:
            name, transform = key.split("|")
            cases.setdefault(name, []).append(transform)
    run(args.split, cases)


if __name__ == "__main__":
    main()
