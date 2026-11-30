"""Phase 7 — generalisation and structural-support localisation.

Every per-molecule diagnostic uses **D_fit only** for its reference statistics and
every threshold is frozen on D_fit.  No new structural feature is created for a
model; these variables only stratify existing predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

RARE_MAX_SCAFFOLDS = 5
SMALL_N = 30
SMALL_SCAFFOLDS = 10


def tertiles(values: np.ndarray, fit_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    v = values[fit_mask]
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    lab = np.zeros(values.size, np.int8)
    lab[values > q1] = 1
    lab[values > q2] = 2
    return lab, float(q1), float(q2)


def zero_median_groups(values: np.ndarray, fit_mask: np.ndarray
                       ) -> tuple[np.ndarray, float]:
    """0 -> group 0, positive split at the D_fit median of the non-zero part."""
    nz = values[fit_mask]
    nz = nz[nz > 0]
    thr = float(np.median(nz)) if nz.size else 0.0
    lab = np.zeros(values.size, np.int8)
    lab[values > 0] = 1
    lab[values > thr] = 2
    return lab, thr


def design_diagnostics() -> dict[str, Any]:
    d = C.design_data()
    X, meta = C.count_design_norm()
    r = C.rows()
    fit_mask = np.zeros(C.lipo().n, bool)
    fit_mask[r["fit"]] = True
    scaf = C.scaffolds()
    Ccsr = sp.csr_matrix(d.C)
    Fcsr = sp.csr_matrix(d.F)
    n_atoms = d.n_atoms.astype(np.float64)
    # D_fit support per structure column
    def support(M):
        sub = M[r["fit"]]
        doc = np.asarray((sub > 0).sum(axis=0)).ravel()
        codes, inv = np.unique(scaf[r["fit"]], return_inverse=True)
        seen = np.zeros((codes.size, M.shape[1]), bool)
        coo = sub.tocoo()
        seen[inv[coo.row], coo.col] = True
        return doc, seen.sum(axis=0).astype(np.int64)

    docC, scfC = support(Ccsr)
    docF, scfF = support(Fcsr)
    rareC = scfC <= RARE_MAX_SCAFFOLDS
    rareF = scfF <= RARE_MAX_SCAFFOLDS
    out: dict[str, Any] = {}
    n = C.lipo().n
    presentC = np.zeros(n)
    presentF = np.zeros(n)
    massC = np.zeros(n)
    massF = np.zeros(n)
    rare_mass = np.zeros(n)
    sup_med = np.zeros(n)
    occ_total = np.zeros(n)
    for i in range(n):
        c = Ccsr[i].toarray().ravel()
        f = Fcsr[i].toarray().ravel()
        pc = np.nonzero(c)[0]
        pf = np.nonzero(f)[0]
        presentC[i] = pc.size
        presentF[i] = pf.size
        massC[i] = c.sum() / max(1.0, n_atoms[i])
        massF[i] = f.sum() / max(1.0, n_atoms[i])
        rare_mass[i] = (c[pc][rareC[pc]].sum() + f[pf][rareF[pf]].sum()) / max(1.0, n_atoms[i])
        occ_total[i] = c.sum() + f.sum()
        sup = np.concatenate([docC[pc], docF[pf]]) if (pc.size + pf.size) else np.zeros(0)
        sup_med[i] = float(np.median(sup)) if sup.size else 0.0
    out["present_type_count"] = presentC + presentF
    out["occurrence_mass"] = occ_total / np.maximum(n_atoms, 1.0)
    out["rare_mass"] = rare_mass
    out["median_type_molecule_support"] = sup_med
    out["full_to_coarse_mass_ratio"] = np.where(massC > 0, massF / np.maximum(massC, 1e-12), 0.0)
    out["full_to_coarse_type_ratio"] = np.where(presentC > 0,
                                                presentF / np.maximum(presentC, 1e-12), 0.0)
    out["_support_stats"] = {
        "n_coarse_with_df_it_support": int((docC > 0).sum()),
        "n_full_with_df_it_support": int((docF > 0).sum()),
        "n_coarse_rare": int((rareC & (docC > 0)).sum()),
        "n_full_rare": int((rareF & (docF > 0)).sum()),
    }
    return out


def general_diagnostics() -> dict[str, Any]:
    lip = C.lipo()
    n = lip.n
    r = C.rows()
    scaf = C.scaffolds()
    fit_scaf = set(scaf[r["fit"]].tolist())
    all_scaf_count: dict[str, int] = {}
    for s in scaf[r["fit"]].tolist():
        all_scaf_count[s] = all_scaf_count.get(s, 0) + 1
    scaf_support = np.array([all_scaf_count.get(s, 0) for s in scaf.tolist()], np.float64)
    # R2 support size per molecule (mean / max over roots), label-free BFS
    r2_mean = np.zeros(n)
    r2_max = np.zeros(n)
    for g in range(n):
        lo, hi = int(lip.bond_offsets[g]), int(lip.bond_offsets[g + 1])
        na = int(lip.n_atoms[g])
        adj = [[] for _ in range(na)]
        for u, v in zip(lip.bond_u[lo:hi].tolist(), lip.bond_v[lo:hi].tolist()):
            adj[int(u)].append(int(v))
            adj[int(v)].append(int(u))
        sizes = []
        for v in range(na):
            dist = [-1] * na
            dist[v] = 0
            fr = [v]
            d = 0
            while fr and d < 2:
                d += 1
                nxt = []
                for x in fr:
                    for y in adj[x]:
                        if dist[y] < 0:
                            dist[y] = d
                            nxt.append(y)
                fr = nxt
            sizes.append(sum(1 for z in dist if 0 <= z <= 2))
        r2_mean[g] = float(np.mean(sizes)) if sizes else 0.0
        r2_max[g] = float(np.max(sizes)) if sizes else 0.0
    # nearest D_fit neighbour: ECFP4 Tanimoto and NORM-count cosine
    ecfp = np.load(C.REPO / "tracks/structural-query-learning/data/"
                   "ogbg_mollipo_ecfp4_sq-pilot-cache-v1.npz")["ecfp_bits"]
    bits = np.unpackbits(np.ascontiguousarray(ecfp), axis=1) if ecfp.shape[1] != 256 or True else None
    B = np.asarray(bits, np.float32)
    pc = B.sum(axis=1)
    fit = r["fit"]
    Bf = B[fit]
    pcf = pc[fit]
    tan = np.zeros(n)
    self_pos = {int(row): j for j, row in enumerate(fit.tolist())}
    for s in range(0, n, 512):
        part = B[s:s + 512]
        inter = part @ Bf.T
        # a D_fit molecule is its own nearest neighbour; exclude the self column so
        # that thresholds are computed on "nearest *other* training molecule"
        for i in range(part.shape[0]):
            j = self_pos.get(s + i)
            if j is not None:
                inter[i, j] = -1.0
        union = pc[s:s + 512][:, None] + pcf[None, :] - inter
        tan[s:s + 512] = (inter / np.maximum(union, 1.0)).max(axis=1)
    X, meta = C.count_design_norm()
    S = sp.csr_matrix(X[:, 2:])
    Sn = S.copy()
    nrm = np.sqrt(np.asarray(S.multiply(S).sum(axis=1)).ravel())
    nrm[nrm == 0] = 1.0
    Sn = sp.diags(1.0 / nrm) @ S
    Sf = Sn[fit]
    cos = np.zeros(n)
    for s in range(0, n, 512):
        K = np.asarray((Sn[s:s + 512] @ Sf.T).todense())
        for i in range(K.shape[0]):
            j = self_pos.get(s + i)
            if j is not None:
                K[i, j] = -1.0
        cos[s:s + 512] = K.max(axis=1)
    return {
        "n_atoms": lip.n_atoms.astype(np.float64),
        "n_bonds": lip.n_bonds.astype(np.float64),
        "scaffold_support_df_it": scaf_support,
        "nearest_morgan_tanimoto": np.clip(tan, 0.0, 1.0),
        "nearest_norm_count_cosine": np.clip(cos, 0.0, 1.0),
        "r2_support_mean": r2_mean,
        "r2_support_max": r2_max,
    }


def group_metrics(name: str, values: np.ndarray, rows_all: np.ndarray, preds: dict[str, np.ndarray],
                  y: np.ndarray, scaf: np.ndarray, fit_mask: np.ndarray,
                  baseline: float) -> list[dict[str, Any]]:
    """Zero-inflated integer variables use a zero / median split; the rest tertiles."""
    zero_heavy = float(np.mean(values[fit_mask] == 0)) > 0.5
    if zero_heavy:
        lab, thr = zero_median_groups(values, fit_mask)
        levels = ["zero", f"(0,{thr:.4g}]", f">{thr:.4g}"]
        rule = f"zero vs non-zero split at D_fit median {thr:.6g}"
    else:
        lab, q1, q2 = tertiles(values, fit_mask)
        levels = ["low", "mid", "high"]
        rule = f"D_fit tertile thresholds {q1:.6g} / {q2:.6g}"
    out = []
    for k, level in enumerate(levels):
        idx = np.nonzero(lab[rows_all] == k)[0]
        if idx.size == 0:
            continue
        rows = rows_all[idx]
        rec: dict[str, Any] = {
            "stratifier": name, "group": level, "rule": rule,
            "n_molecules": int(rows.size),
            "n_scaffolds": int(np.unique(scaf[rows]).size),
            "target_mean": float(np.mean(y[rows])),
            "target_std": float(np.std(y[rows])),
            "baseline_rmse": baseline,
            "descriptive_only": bool(rows.size < SMALL_N
                                     or np.unique(scaf[rows]).size < SMALL_SCAFFOLDS),
        }
        for arm, p in preds.items():
            rec[f"{arm}_rmse"] = C.rmse(y[rows], p[rows])
            rec[f"{arm}_mae"] = C.mae(y[rows], p[rows])
        if "P-COUNT" in preds:
            base_err = (preds["P-COUNT"][rows] - y[rows]) ** 2
            for arm, p in preds.items():
                if arm == "P-COUNT":
                    continue
                rec[f"{arm}_minus_COUNT_rmse"] = C.rmse(y[rows], p[rows]) - C.rmse(
                    y[rows], preds["P-COUNT"][rows])
                rec[f"{arm}_paired_sse_gain"] = float(
                    np.sum(base_err - (p[rows] - y[rows]) ** 2))
                rec[f"{arm}_improve_fraction"] = float(
                    np.mean(np.abs(p[rows] - y[rows]) < np.abs(preds["P-COUNT"][rows] - y[rows])))
        out.append(rec)
    return out


def main() -> None:
    r = C.rows()
    y = C.labels()
    scaf = C.scaffolds()
    fit_mask = np.zeros(C.lipo().n, bool)
    fit_mask[r["fit"]] = True
    # primary research evaluation rows: D_check + Official Valid (Official Test never
    # enters; Official Train is reported separately as a monitoring split)
    rows_all = np.sort(np.union1d(r["check"], r["valid"]))
    mu_fit = float(np.mean(y[r["fit"]]))
    baseline = float(np.sqrt(np.mean((y[rows_all] - mu_fit) ** 2)))

    arms = [a for a in ("P-COUNT", "P-GINE2", "P-GINE5", "P-R2", "P-RICE-RAW",
                        "P-RICE-CUM", "R2-EARLY", "R2-UNBIND") if C.predictions_path(a).is_file()]
    preds = {a: C.predict_full(a) for a in arms}
    diag = design_diagnostics()
    support_stats = diag.pop("_support_stats")
    gen = general_diagnostics()
    unseen_cache = np.load(C.DATA / "molecule_unseen_mass.npz")
    for l in range(6):
        diag[f"recursive_unseen_mass_l{l}"] = unseen_cache[f"layer{l}"]
    # rare mass for recursive keys
    rows_rec = unseen_cache["rows"]
    diag_all = {**diag, **gen}

    def _full(v: Any) -> np.ndarray:
        arr = np.asarray(v, np.float64)
        if arr.size == C.lipo().n:
            return arr
        out = np.full(C.lipo().n, np.nan, np.float64)
        out[rows_rec] = arr
        return out

    # frozen COARSE/FULL key mass already expressed on all 4200 rows
    rows_out: list[dict[str, Any]] = []
    for name in ("n_atoms", "n_bonds", "scaffold_support_df_it",
                 "nearest_morgan_tanimoto", "nearest_norm_count_cosine",
                 "r2_support_mean", "r2_support_max",
                 "present_type_count", "occurrence_mass", "rare_mass",
                 "median_type_molecule_support", "full_to_coarse_mass_ratio",
                 "full_to_coarse_type_ratio",
                 "recursive_unseen_mass_l0", "recursive_unseen_mass_l2",
                 "recursive_unseen_mass_l5"):
        v = _full(diag_all[name])
        rows_out.extend(group_metrics(name, v, rows_all, preds, y, scaf, fit_mask, baseline))

    # size and similarity stratification for the rare/OOV confound
    rows_out.extend(group_metrics("rare_mass_x_size", _full(diag_all["rare_mass"]) * (
        _full(diag_all["n_atoms"]) / np.nanmedian(_full(diag_all["n_atoms"])[fit_mask])),
        rows_all, preds, y, scaf, fit_mask, baseline))

    per_molecule = {"rows": rows_all, "labels": y[rows_all],
                    "scaffold": scaf[rows_all].astype(str)}
    for k, v in diag_all.items():
        per_molecule[k] = _full(v)[rows_all]
    np.savez_compressed(C.DATA / "support_diagnostics.npz",
                        **{k: np.asarray(v) for k, v in per_molecule.items()})
    C.write_csv(C.ANALYSIS / "support_stratified_metrics.csv", rows_out)

    # marginal correlations are explicitly marked as confounded associations
    corr: dict[str, Any] = {"note": ("marginal association only; rare/OOV mass co-varies "
                                     "with size, scaffold novelty and target scale")}
    for name in ("rare_mass", "recursive_unseen_mass_l5", "n_atoms",
                 "scaffold_support_df_it", "nearest_morgan_tanimoto"):
        v = _full(diag_all[name])[r["check"]]
        rec = {}
        for arm, p in preds.items():
            e = np.abs(p[r["check"]] - y[r["check"]])
            rec[arm] = float(np.corrcoef(v, e)[0, 1]) if np.std(v) > 0 else float("nan")
        corr[name] = rec
    C.write_json(C.ANALYSIS / "support_diagnostics.json",
                 {"design_support_stats": support_stats,
                  "baseline_rmse_all_allowed": baseline,
                  "models": arms,
                  "marginal_abs_error_correlation_on_check": corr,
                  "small_group_rule": {"min_molecules": SMALL_N,
                                       "min_scaffolds": SMALL_SCAFFOLDS},
                  "rare_scaffold_threshold": RARE_MAX_SCAFFOLDS})
    print(f"[phase7] {len(rows_out)} stratified rows, models={arms}")


if __name__ == "__main__":
    main()
