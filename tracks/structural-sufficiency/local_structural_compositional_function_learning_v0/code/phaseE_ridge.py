"""Phase E — fair shallow-structure-vocabulary ridge control (CPU).

Same allowed rows, D_fit-only vocabulary support, fit centring, trace
normalisation, scaffold folds, ridge df grid and size-feature control for

  * frozen FULL+COARSE counts  (1527 columns, n/sqrt(N))
  * SPBA recursive-key L0-L2 counts (equal-weight trace-normalised kernels)

Label-free transductive preprocessing: the *frozen* structure vocabulary is built
from D_fit only, and no label enters either representation.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import lscf_common as L
import spba_common as C

GRID = [100, 300, 600, 1000]
KEY_CACHE = L.SPBA / "data" / "recursive_keys.npz"


def cv_ridge(K: np.ndarray, y: np.ndarray, fit: np.ndarray, fold: np.ndarray,
             grid: list[int]) -> tuple[int, dict[str, float]]:
    """Ridge CV reusing one eigendecomposition per fold."""
    Kf = K[np.ix_(fit, fit)]
    scale = float(np.trace(Kf) / fit.size)
    Kf = Kf / scale
    cv = {str(d): np.nan for d in grid}
    oof = {d: np.full(fit.size, np.nan) for d in grid}
    for k in range(3):
        tr, te = fold != k, fold == k
        w, V = np.linalg.eigh(Kf[np.ix_(tr, tr)])
        w = np.clip(w, 0.0, None)
        ym = float(y[tr].mean())
        yc = y[tr] - ym
        Vy = V.T @ yc
        Kte = Kf[np.ix_(te, tr)]
        for d in grid:
            lo, hi = 1e-9, 1e9

            def dof_at(a):
                return float(np.sum(w / (w + a)))

            if dof_at(lo) < d:
                a = lo
            elif dof_at(hi) > d:
                a = hi
            else:
                for _ in range(120):
                    mid = float(np.sqrt(lo * hi))
                    if dof_at(mid) > d:
                        lo = mid
                    else:
                        hi = mid
                a = float(np.sqrt(lo * hi))
            coef = V @ (Vy / (w + a))
            oof[d][te] = ym + Kte @ coef
    best = None
    for d in grid:
        r = C.rmse(y, oof[d])
        cv[str(d)] = float(r)
        if best is None or r < best[1]:
            best = (d, r)
    return int(best[0]), cv


def final_predict(K: np.ndarray, y: np.ndarray, fit: np.ndarray,
                  eval_idx: np.ndarray, dof: int) -> tuple[np.ndarray, float]:
    Kf = K[np.ix_(fit, fit)]
    scale = float(np.trace(Kf) / fit.size)
    Kf = Kf / scale
    w, V = np.linalg.eigh(Kf)
    w = np.clip(w, 0.0, None)
    ym = float(y.mean())
    yc = y - ym
    lo, hi = 1e-9, 1e9

    def dof_at(a):
        return float(np.sum(w / (w + a)))

    if dof_at(lo) < dof:
        a = lo
    elif dof_at(hi) > dof:
        a = hi
    else:
        for _ in range(120):
            mid = float(np.sqrt(lo * hi))
            if dof_at(mid) > dof:
                lo = mid
            else:
                hi = mid
        a = float(np.sqrt(lo * hi))
    coef = V @ ((V.T @ yc) / (w + a))
    Ke = K[np.ix_(eval_idx, fit)] / scale
    return ym + Ke @ coef, float(dof_at(a))


def trace_norm(K: np.ndarray, fit: np.ndarray) -> np.ndarray:
    s = float(np.trace(K[np.ix_(fit, fit)]) / fit.size)
    return K / s if s > 0 else K


def key_layer_matrix(layer: int) -> tuple[sp.csr_matrix, dict[str, Any]]:
    z = np.load(KEY_CACHE, allow_pickle=False)
    ids = z["ids"]
    node_row = z["node_row"]
    allowed = L.allowed_rows()
    pos = {int(r): i for i, r in enumerate(allowed.tolist())}
    fit = L.rows()["fit"]
    fit_keys = set(np.unique(ids[layer][np.isin(node_row, fit)]).tolist())
    keep = np.isin(ids[layer], np.asarray(sorted(fit_keys), np.int64))
    rows = np.asarray([pos[int(x)] for x in node_row[keep].tolist()], np.int64)
    kk = ids[layer][keep]
    uk, kj = np.unique(kk, return_inverse=True)
    M = sp.coo_matrix((np.ones(kj.size), (rows, kj)),
                      shape=(allowed.size, uk.size)).tocsr()
    M.sum_duplicates()
    n_atoms = C.lipo().n_atoms[allowed].astype(np.float64)
    M = sp.diags(1.0 / np.sqrt(np.maximum(n_atoms, 1.0))) @ M
    # unseen node mass per molecule (D_fit-seen dictionary)
    seen = np.isin(ids[layer], np.asarray(sorted(fit_keys), np.int64))
    mass = np.zeros(allowed.size)
    tot = np.zeros(allowed.size)
    mr = np.asarray([pos[int(x)] for x in node_row.tolist()], np.int64)
    np.add.at(tot, mr, 1.0)
    np.add.at(mass, mr, seen.astype(float))
    return M.tocsr().astype(np.float64), {
        "layer": layer, "n_columns": int(M.shape[1]), "nnz": int(M.nnz),
        "unseen_node_mass_mean": float(1.0 - mass.sum() / tot.sum()),
        "unseen_mass_by_split": {
            s: float(1.0 - mass[np.isin(allowed, L.rows()[s])].sum()
                     / max(1.0, tot[np.isin(allowed, L.rows()[s])].sum()))
            for s in ("fit", "check", "valid")},
    }


def structure_kernel(X: sp.csr_matrix, fit: np.ndarray) -> tuple[np.ndarray, dict]:
    K, mu = C.sparse_center_kernel(X, fit)
    return K, {"mu_norm": float(np.linalg.norm(mu))}


def size_kernel(fit: np.ndarray) -> tuple[np.ndarray, dict]:
    lip = C.lipo()
    allowed = L.allowed_rows()
    sl = np.column_stack([np.log1p(lip.n_atoms[allowed].astype(np.float64)),
                          np.log1p(lip.n_bonds[allowed].astype(np.float64))])
    mu = sl[fit].mean(axis=0)
    sd = sl[fit].std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (sl - mu) / sd
    K = Z @ Z.T
    return K, {"mean": mu.tolist(), "std": sd.tolist()}


def evaluate_rep(name: str, K: np.ndarray, y: np.ndarray, fit: np.ndarray,
                 fold: np.ndarray, idx: dict[str, np.ndarray],
                 info: dict[str, Any], with_size: bool, K_size: np.ndarray | None) -> dict:
    Ks = trace_norm(K, fit)
    if with_size:
        Kz = trace_norm(K_size, fit)
        Kmix = 0.5 * Ks + 0.5 * Kz
    else:
        Kmix = Ks
    dof, cv = cv_ridge(Kmix, y[fit], fit, fold, GRID)
    pred = np.zeros(y.size)
    pred_fit, actual = final_predict(Kmix, y[fit], fit, np.arange(y.size), dof)
    pred[:] = pred_fit
    out = {"representation": name, "with_size": bool(with_size),
           "selected_dof": int(dof), "actual_dof": float(actual),
           "cv_rmse": float(min(cv.values())), "cv_all": cv, **info}
    for s in ("fit", "check", "train", "valid"):
        out[f"{s}_rmse"] = C.rmse(y[idx[s]], pred[idx[s]])
        out[f"{s}_mae"] = C.mae(y[idx[s]], pred[idx[s]])
    out["pred"] = pred
    return out


def main() -> None:
    t0 = time.perf_counter()
    allowed = L.allowed_rows()
    pos = {int(r): i for i, r in enumerate(allowed.tolist())}
    idx = {s: np.asarray([pos[int(r)] for r in L.rows()[s].tolist()], np.int64)
           for s in ("fit", "check", "train", "valid")}
    y = L.labels()[allowed]
    fit = idx["fit"]
    fold = L.fit_folds()

    # FULL+COARSE frozen counts (structure columns only; size added separately)
    dense, meta = C.count_design_norm()
    Xfull = sp.csr_matrix(dense[allowed][:, 2:])
    Kfull, kinfo = structure_kernel(Xfull, fit)
    Ksize, sinfo = size_kernel(fit)

    layer_K, layer_info = {}, {}
    for layer in (0, 1, 2):
        M, li = key_layer_matrix(layer)
        Kl, _ = structure_kernel(M, fit)
        layer_K[layer] = trace_norm(Kl, fit)
        layer_info[layer] = li
        print(f"[phaseE] layer{layer} cols={li['n_columns']} nnz={li['nnz']}", flush=True)
    Krec = sum(layer_K.values()) / 3.0
    info_rec = {"layers": [0, 1, 2], "n_columns": int(sum(l["n_columns"] for l in layer_info.values())),
                "unseen_node_mass_mean": float(np.mean([l["unseen_node_mass_mean"] for l in layer_info.values()])),
                "unseen_mass_by_split": {s: float(np.mean([l["unseen_mass_by_split"][s] for l in layer_info.values()]))
                                         for s in ("fit", "check", "valid")}}
    info_full = {"n_columns": int(meta["n_coarse"] + meta["n_full"]),
                 "vocabulary": "frozen USK-v0 D_fit-only FULL+COARSE",
                 "unseen_node_mass_mean": 0.0,
                 "note": "frozen vocabulary was built from D_fit, so all columns are D_fit-seen"}

    rows = []
    for name, K, info in (("FULL+COARSE", Kfull, info_full),
                          ("recursive_key_l0_2", Krec, info_rec)):
        for with_size in (False, True):
            r = evaluate_rep(name, K, y, fit, fold, idx, info, with_size, Ksize)
            rows.append(r)
            print(f"[phaseE] {name} size={with_size} dof={r['selected_dof']} "
                  f"check={r['check_rmse']:.4f} valid={r['valid_rmse']:.4f}", flush=True)

    # paired scaffolding contrasts (same folds, same rows)
    def pred_of(name, with_size):
        return [r for r in rows if r["representation"] == name
                and r["with_size"] == with_size][0]["pred"]

    contrasts = {}
    scaf = L.scaffolds()[allowed]
    _, inv = np.unique(scaf, return_inverse=True)
    W = C.bootstrap_indices(np.arange(allowed.size), n_boot=1000, seed=L.SEED)
    for ws in (False, True):
        base, cand = pred_of("FULL+COARSE", ws), pred_of("recursive_key_l0_2", ws)
        for s in ("check", "valid"):
            ii = idx[s]
            _, invs = np.unique(scaf[ii], return_inverse=True)
            Ws = C.bootstrap_indices(ii, n_boot=1000, seed=L.SEED)
            contrasts[f"recursive_vs_full_size={ws}_{s}"] = C.paired_scaffold_bootstrap(
                y[ii], base[ii], cand[ii], invs, int(invs.max()) + 1, Ws)
        # structure-only vs size-mixed within representation
        for name in ("FULL+COARSE", "recursive_key_l0_2"):
            a = pred_of(name, False)
            b = pred_of(name, True)
            for s in ("check", "valid"):
                ii = idx[s]
                _, invs = np.unique(scaf[ii], return_inverse=True)
                Ws = C.bootstrap_indices(ii, n_boot=1000, seed=L.SEED)
                contrasts[f"{name}_size_mix_vs_none_{s}"] = C.paired_scaffold_bootstrap(
                    y[ii], a[ii], b[ii], invs, int(invs.max()) + 1, Ws)

    table = [{k: v for k, v in r.items() if k != "pred"} for r in rows]
    L.write_csv(L.ANALYSIS / "recursive_key_control.csv", table)
    L.write_json(L.ANALYSIS / "phaseE.json",
                 {"rows": table, "contrasts": contrasts, "size_kernel": sinfo,
                  "recursive_layers": layer_info, "seconds": time.perf_counter() - t0,
                  "note": ("equal-weight trace-normalised L0-L2 kernel; D_fit-only "
                           "vocabulary support; n/sqrt(N) values; size mix 0.5/0.5")})
    for r in rows:
        np.savez_compressed(L.DATA / f"phaseE_pred_{r['representation']}_size{int(r['with_size'])}.npz",
                            row_id=allowed, pred=r["pred"])
    print("[phaseE] done", flush=True)


if __name__ == "__main__":
    main()
