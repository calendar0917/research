"""Phase B — empirical expressivity ceiling of the saturated additive space.

No held-out model is produced here.  The question is only: on the 2659 D_fit rows,
how small can the training error of an *arbitrary univariate additive function* of the
frozen input coordinates become?  Identical input rows force identical predictions, so
the projection residual is also a floor shared with any additive model on these
coordinates.

Designs (all additive, no cross-column terms, one common intercept):

  INIT4          the frozen 4-knot shared initial basis (linear + 4 hinges per column)
  SAT-NORM       one indicator per observed distinct NORM value, baseline omitted
  SAT-RAWCOUNT   the same with raw integer counts (the two size columns kept unchanged)
  SAT-SIZE       only the two size columns, saturated

Value identity is checked three ways for structure columns: the stored float32 input
(what the trained model actually saw), float64 count/sqrt(N), and the exact rational
identity c^2/N.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402

TOLS = (1e-10, 1e-8, 1e-6)


def rational_keys(counts_col: np.ndarray, n_atoms: np.ndarray) -> np.ndarray:
    """Exact identity of ``c/sqrt(N)``: reduced pair ``(c^2/g, N/g)``; zero -> (0, 0)."""
    c = np.rint(counts_col).astype(np.int64)
    N = np.rint(n_atoms).astype(np.int64)
    num = c * c
    g = np.maximum(np.gcd(num, N), 1)
    key = np.column_stack([num // g, N // g])
    key[c == 0] = (0, 0)
    return key


def group_codes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes, inv, cnt = np.unique(values, return_inverse=True, return_counts=True)
    return codes, inv.astype(np.int64).ravel(), cnt.astype(np.int64)


def sat_sparse(cols: list[tuple[int, np.ndarray, np.ndarray]], n: int) -> sp.csr_matrix:
    """Sparse saturated indicator design; ``keep`` marks the non-baseline values."""
    rows, cidx, off = [], [], 0
    for j, inv, keep in cols:
        k = int(keep.sum())
        if k == 0:
            continue
        remap = np.full(keep.size, -1, dtype=np.int64)
        remap[keep] = np.arange(k)
        col_ids = remap[inv]
        sel = col_ids >= 0
        rows.append(np.nonzero(sel)[0])
        cidx.append(col_ids[sel] + off)
        off += k
    data = np.ones(sum(r.size for r in rows))
    B = sp.csr_matrix((data, (np.concatenate(rows), np.concatenate(cidx))), shape=(n, off))
    B.sum_duplicates()
    B.sort_indices()
    return B


def project_report(K: np.ndarray, targets: dict[str, np.ndarray]) -> dict:
    """Minimum MSE of ``intercept + rowspace(K)`` for each target and rank tolerance."""
    Kc = A.center_kernel(K)
    w, V = A.eig_desc(Kc)
    wmax = float(max(w[0], 0.0))
    out: dict = {"eig_max": wmax, "eig_trace": float(np.maximum(w, 0).sum()),
                 "n_fit": int(K.shape[0]), "targets": {}}
    for tname, y in targets.items():
        yc = y - y.mean()
        syy = float(yc @ yc)
        proj = (V.T @ yc) ** 2
        cum = np.cumsum(proj)
        rec: dict = {"var": float(np.mean(yc ** 2)), "n": int(y.size), "tolerances": {}}
        for tol in TOLS:
            r = int(np.sum(w > wmax * tol)) if wmax > 0 else 0
            resid = max(syy - float(cum[r - 1]) if r > 0 else syy, 0.0)
            mse = resid / y.size
            rec["tolerances"][f"{tol:g}"] = {
                "rank": r,
                "rank_over_n_fit": r / y.size,
                "design_singular_value_tolerance": float(np.sqrt(tol)),
                "mse_min": float(mse),
                "rmse_min": float(np.sqrt(mse)),
                "skill_min": float(1.0 - mse / rec["var"]) if rec["var"] > 0 else float("nan"),
                "residual_dims_to_full_interpolation": int(y.size - r),
            }
        rec["rank_stable_across_tolerances"] = len({v["rank"] for v in rec["tolerances"].values()}) == 1
        out["targets"][tname] = rec
    out["rank_by_tolerance"] = {f"{t:g}": int(np.sum(w > wmax * t)) if wmax > 0 else 0 for t in TOLS}
    out["eig_positive_min"] = float(w[w > 0].min()) if (w > 0).any() else None
    out["negative_eigen_mass"] = float(-np.sum(w[w < 0])) if (w < 0).any() else 0.0
    return out


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    fit = R["fit"]
    X = A.X_norm()
    counts = A.X_counts()
    na = A.n_atoms()
    nb = np.asarray(A.C.lipo().n_bonds, dtype=np.float64)
    Xf32 = np.ascontiguousarray(X.astype(np.float32)[fit])
    Xf64 = X[fit]
    Cf = counts[fit]
    n = fit.size
    y = A.y_raw()
    yfit = y[fit]
    targets = {"Q2": A.target("Q2")[fit], "CONT": A.target("CONT")[fit],
               "R_FINE": (A.y_raw() - A.target("Q2"))[fit]}

    scaf_code = np.unique(A.scaffolds()[fit], return_inverse=True)[1].ravel().astype(np.int64)
    n_scaf = int(scaf_code.max() + 1)

    # ---------------- value support statistics -------------------------------
    per_col: list[dict] = []
    singleton_per_mol = np.zeros(n, dtype=np.int64)
    total_width = {"SAT-NORM": 0, "SAT-RAWCOUNT": 0, "SAT-SIZE": 0}
    n_indicators = 0
    n_singleton = 0
    cols_norm: list[tuple[int, np.ndarray, np.ndarray]] = []
    cols_raw: list[tuple[int, np.ndarray, np.ndarray]] = []
    cols_size: list[tuple[int, np.ndarray, np.ndarray]] = []
    for j in range(Xf64.shape[1]):
        codes32, inv32, cnt32 = group_codes(Xf32[:, j].astype(np.float64))
        rep64 = np.zeros(codes32.size)
        v64 = Xf64[:, j]
        order = np.argsort(inv32, kind="stable")
        starts = np.r_[0, np.cumsum(np.bincount(inv32, minlength=codes32.size))]
        for g in range(codes32.size):
            rep64[g] = v64[order[starts[g]]]
        n64 = int(np.unique(v64).size)
        has0 = bool(np.any(rep64 == 0.0))
        base_idx = int(np.argmin(rep64))
        keep = np.ones(codes32.size, dtype=bool)
        keep[0 if has0 else base_idx] = False
        # scaffold support per value group
        S = sp.coo_matrix((np.ones(n), (inv32, scaf_code)), shape=(codes32.size, n_scaf)).tocsr()
        S.sum_duplicates()
        sc_support = np.diff(S.indptr)
        n_single = int(np.sum(cnt32[keep] == 1))
        members_single = keep & (cnt32 == 1)
        singleton_per_mol += members_single[inv32].astype(np.int64)
        total_width["SAT-NORM"] += int(keep.sum())
        n_indicators += int(keep.sum())
        n_singleton += n_single
        cols_norm.append((j, inv32, keep))
        nrat = None
        raw_n = None
        if j >= 2:
            rk = rational_keys(Cf[:, j - 2], na[fit])
            nrat = int(np.unique(rk, axis=0).shape[0])
            raw_codes, raw_inv, raw_cnt = group_codes(np.rint(Cf[:, j - 2]))
            raw_n = int(raw_codes.size)
            raw_base = 0 if bool(np.any(raw_codes == 0.0)) else int(np.argmin(raw_codes))
            raw_keep = np.ones(raw_codes.size, dtype=bool)
            raw_keep[raw_base] = False
            total_width["SAT-RAWCOUNT"] += int(raw_keep.sum())
            cols_raw.append((j, raw_inv, raw_keep))
        else:
            total_width["SAT-SIZE"] += int(keep.sum())
            cols_size.append((j, inv32, keep))
        per_col.append({
            "column": A.column_labels()[j],
            "kind": "size" if j < 2 else "structure",
            "n_distinct_float32": int(codes32.size),
            "n_distinct_float64": n64,
            "n_distinct_rational": nrat,
            "n_distinct_raw_count": raw_n,
            "n_basis_kept": int(keep.sum()),
            "baseline_value": float(rep64[0 if has0 else base_idx]),
            "has_zero": has0,
            "n_singleton_values": n_single,
            "value_support_molecules_median": float(np.median(cnt32[keep])) if keep.any() else None,
            "value_support_scaffolds_median": float(np.median(sc_support[keep])) if keep.any() else None,
            "max_value_support_molecules": int(cnt32[keep].max()) if keep.any() else 0,
            "frac_basis_with_support_1": float(n_single / max(int(keep.sum()), 1)),
        })
        del S
    support_stats = {
        "n_fit_rows": int(n),
        "n_fit_scaffolds": int(n_scaf),
        "total_basis_width": total_width,
        "width_per_fit_row": {k: v / n for k, v in total_width.items()},
        "n_singleton_indicators": int(n_singleton),
        "n_indicators": int(n_indicators),
        "frac_indicators_singleton": float(n_singleton / max(n_indicators, 1)),
        "singleton_indicators_per_molecule": {
            "mean": float(singleton_per_mol.mean()),
            "median": float(np.median(singleton_per_mol)),
            "q90": float(np.quantile(singleton_per_mol, 0.9)),
            "max": int(singleton_per_mol.max()),
        },
        "columns_where_float32_differs_from_float64_distinct": int(sum(
            1 for c in per_col if c["n_distinct_float32"] != c["n_distinct_float64"])),
        "columns_where_rational_differs_from_float64": int(sum(
            1 for c in per_col if c["n_distinct_rational"] is not None
            and c["n_distinct_rational"] != c["n_distinct_float64"])),
        "max_float64_minus_rational_distinct": int(max(
            (c["n_distinct_float64"] - c["n_distinct_rational"]) for c in per_col
            if c["n_distinct_rational"] is not None)),
        "max_float32_minus_float64_distinct": int(max(
            c["n_distinct_float32"] - c["n_distinct_float64"] for c in per_col)),
        "width_rational_structure_only": int(sum(
            (c["n_distinct_rational"] - 1) for c in per_col if c["n_distinct_rational"] is not None)),
        "per_column": per_col,
        "note": ("structure value identity: primary = stored float32 input (what the trained "
                 "model saw); float64 = count/sqrt(N) as rebuilt for the solver; rational = exact "
                 "reduced c^2/N identity"),
    }

    # ---------------- input collision floor ----------------------------------
    _, group, gcounts = np.unique(Xf32, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    gcounts = gcounts.ravel()
    collision_ss = 0.0
    for g in np.nonzero(gcounts > 1)[0]:
        m = group == g
        collision_ss += float(((yfit[m] - yfit[m].mean()) ** 2).sum())
    raw_key = np.column_stack([np.rint(Cf), na[fit], np.rint(nb[fit])])
    _, raw_group, raw_counts = np.unique(raw_key, axis=0, return_inverse=True, return_counts=True)
    raw_group = raw_group.ravel()
    raw_counts = raw_counts.ravel()
    raw_coll_ss = 0.0
    for g in np.nonzero(raw_counts > 1)[0]:
        m = raw_group == g
        raw_coll_ss += float(((yfit[m] - yfit[m].mean()) ** 2).sum())
    collision = {
        "n_distinct_norm_float32_rows": int(gcounts.size),
        "n_rows_in_duplicate_groups": int(gcounts[gcounts > 1].sum()),
        "max_duplicate_group": int(gcounts.max()),
        "irreducible_collision_mse_norm": float(collision_ss / n),
        "irreducible_collision_rmse_norm": float(np.sqrt(collision_ss / n)),
        "n_distinct_rawcount_rows": int(raw_counts.size),
        "n_rows_in_duplicate_groups_raw": int(raw_counts[raw_counts > 1].sum()),
        "irreducible_collision_mse_rawcount": float(raw_coll_ss / n),
        "note": ("molecules with an identical input vector cannot be separated by any additive "
                 "function of these coordinates; the collision MSE is the forced floor"),
    }

    # ---------------- designs -------------------------------------------------
    designs: dict[str, dict] = {}
    B_norm = sat_sparse(cols_norm, n)
    designs["SAT-NORM"] = {"B": B_norm, "width": int(B_norm.shape[1])}
    B_raw = sat_sparse(cols_raw, n)
    designs["SAT-RAWCOUNT"] = {"B": B_raw, "width": int(B_raw.shape[1])}
    B_size = sat_sparse(cols_size, n)
    designs["SAT-SIZE"] = {"B": B_size, "width": int(B_size.shape[1])}
    spec4 = A.make_basis(Xf64, [0.25, 0.5, 0.75, 0.90], "INIT4", scale_by_rms=True)
    B4 = spec4.build(Xf64, chunk=200)
    designs["INIT4"] = {"B": B4, "width": int(B4.shape[1]), "spec": spec4}

    out: dict = {"n_fit": int(n), "designs": {}, "targets": list(targets),
                 "collisions": collision,
                 "value_support_aggregate": {k: support_stats[k] for k in
                                             ("total_basis_width", "width_per_fit_row",
                                              "frac_indicators_singleton",
                                              "singleton_indicators_per_molecule")}}
    for name, d in designs.items():
        t1 = time.perf_counter()
        B = d["B"]
        K = np.asarray((B @ B.T).todense()) if sp.issparse(B) else (B @ B.T)
        rep = project_report(K, targets)
        rep.update({"width": d["width"], "width_over_n_fit": d["width"] / n,
                    "kernel_nonzero_frac": float((K > 0).mean()),
                    "fit_seconds": time.perf_counter() - t1})
        if name == "INIT4":
            rep["basis_identities"] = spec4.identities()
        out["designs"][name] = rep
        del K
        print(f"{name}: width={d['width']} rank@1e-10={rep['rank_by_tolerance']['1e-10']} "
              f"CONT mse_min={rep['targets']['CONT']['tolerances']['1e-10']['mse_min']:.4f} "
              f"({rep['fit_seconds']:.1f}s)")

    # ---------------- reference fits -----------------------------------------
    ref: dict = {}
    for arm, kind in (("A-CONT", "CONT"), ("M-CONT", "CONT"), ("G-CONT", "CONT"),
                      ("A-Q2", "Q2"), ("M-Q2", "Q2")):
        tgt = A.target(kind)
        z = np.load(A.TDSS / f"runs/{arm}/{arm}_predictions.npz")
        p = np.asarray(z["pred_all_best"], dtype=np.float64)
        ref[arm] = {"d_fit_mse": float(np.mean((p[fit] - tgt[fit]) ** 2)),
                    "scope": "D_fit-only fit" if arm.startswith("A-") else "official-Train fit (in-sample on D_fit)",
                    "target": kind}
    out["reference_actual_fit_error"] = ref
    out["comparison_note"] = (
        "the additive-space floor is compared with the D_fit-only ADD/MLP in-sample fit error "
        "and with the MAIN GINE in-sample fit error; different fitting procedures are not equated")
    out["wall_clock_seconds"] = time.perf_counter() - t0

    A.write_json(A.ANALYSIS / "saturated_additive_space.json", out)
    A.write_json(A.ANALYSIS / "value_support_statistics.json", support_stats)
    A.write_csv(A.ANALYSIS / "value_support.csv", per_col)
    print(f"phaseB wall clock {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
