"""Route A1 — fixed low-rank factorisation of the already-learned first layer (CPU).

Frozen exact model: A-INV-MEAN (main) / A-INV-NORM (supplementary).  First-layer
preactivation  u(G) = b + W_size x_size(G) + sum_k W_k x_k(G)  is split by *real*
type order (k=1..4), each order contribution is mean-centred on D_fit and
projected onto its top-r D_fit activation principal subspace:

    z'_k(G) = mu_k + P_r [ W_k x_k(G) - mu_k ],   P_r = V_r V_r^T

Projections and means come from D_fit only.  Downstream parameters are frozen.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import spkf_common as P


def order_blocks(D: np.ndarray, meta: dict, W: np.ndarray, n_size: int) -> dict:
    """Split the first-layer weight / design by real type order (+ size path)."""
    cols = P.order_columns(meta)
    size_cols = np.arange(int(n_size))
    out = {"size": {"W": W[:, size_cols], "X": D[:, size_cols],
                    "cols": np.arange(size_cols.size)}}
    for k in P.ALLOWED_ORDERS:
        c = cols[k]
        out[int(k)] = {"W": W[:, size_cols.size + c],
                       "X": D[:, size_cols.size + c], "cols": c}
    return out


def spectra(blocks: dict, fit: np.ndarray) -> dict:
    s = {}
    for k in P.ALLOWED_ORDERS:
        Xk, Wk = blocks[k]["X"], blocks[k]["W"]
        Z = Xk[fit] @ Wk.T
        mu = Z.mean(axis=0)
        Zc = Z - mu
        sv = np.linalg.svd(Zc, compute_uv=False)
        tol = max(Zc.shape) * np.finfo(float).eps * (sv[0] if sv.size else 1.0)
        s[int(k)] = {"singular_values": [float(v) for v in sv],
                     "effective_rank": int((sv > tol).sum()),
                     "energy_fraction": [float(v / max(sv.sum(), 1e-30)) for v in sv]}
    return s


def project(k: int, Xk: np.ndarray, Wk: np.ndarray, mu: np.ndarray,
            Vr: np.ndarray | None) -> np.ndarray:
    Z = Xk @ Wk.T
    if Vr is None:
        return Z
    return mu + ((Z - mu) @ Vr) @ Vr.T


def svd_weights(Wk: np.ndarray, r: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(Wk, full_matrices=False)
    r = min(r, s.size)
    return (U[:, :r] * s[:r]) @ Vt[:r]


def build_arm(name: str, blocks: dict, rank: int | None, fit: np.ndarray,
              mu_map: dict, V_map: dict) -> tuple[np.ndarray, dict]:
    Z = blocks["size"]["X"] @ blocks["size"]["W"].T
    nparam = int(blocks["size"]["W"].size)
    info = {}
    for k in P.ALLOWED_ORDERS:
        Xk, Wk, mu = blocks[k]["X"], blocks[k]["W"], mu_map[k]
        if name == "W-SVD32":
            W32 = svd_weights(Wk, rank or 32)
            Z = Z + Xk @ W32.T
            nparam += int(W32.size)
            info[str(k)] = {"mode": "weight_svd", "rank": int(min(rank or 32, Wk.shape[0])),
                            "params": int(W32.size)}
        else:
            Vr = V_map[k] if rank is not None else None
            Z = Z + project(k, Xk, Wk, mu, Vr)
            r = 0 if Vr is None else Vr.shape[1]
            info[str(k)] = {"mode": "activation_pca", "rank": int(r),
                            "params": int(r * Wk.shape[1] + 128 + 128 * r)}
            nparam += int(r * Wk.shape[1] + 128 + 128 * r)
    return Z, {"first_layer_params": nparam, "per_order": info}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="A-INV-MEAN")
    args = ap.parse_args()
    t0 = time.perf_counter()
    D, d = P.frozen_design(args.model)
    meta = d["meta"]
    idx = P.split_index()
    fit = idx["fit"]
    y = P.labels()
    ck = P.load_checkpoint(args.model)
    sd = ck["state"]
    W, b = P.first_layer(sd)
    scaler = np.load(P.SUCB / "runs" / args.model / "scaler.npz")
    mu_y, sd_y = float(scaler["mean"]), float(scaler["std"])
    ref_pred = P.predict_rows(args.model)

    blocks = order_blocks(D, meta, W, d["size"].shape[1])
    spc = spectra(blocks, fit)
    P.write_json(P.ANALYSIS / f"a1_spectra_{args.model}.json",
                 {"model": args.model, "orders": spc,
                  "note": "singular values of D_fit-centred Z_k = X_k W_k^T (128 columns)"})

    mu_map, V_map = {}, {}
    for k in P.ALLOWED_ORDERS:
        Z = blocks[k]["X"][fit] @ blocks[k]["W"].T
        mu = Z.mean(axis=0)
        mu_map[k] = mu
        _, _, Vt = np.linalg.svd(Z - mu, full_matrices=False)
        V_map[k] = Vt.T  # (128, 128)

    base_u = b + D @ W.T
    base_pred = P.forward_preact(base_u, sd) * sd_y + mu_y
    checks = {"base_replay_max_abs_diff_vs_checkpoint": float(np.abs(base_pred - ref_pred).max())}

    arms = [("ORIGINAL", None, None)]
    for r in (128, 32, 8):
        arms.append((f"R{r}", r, None))
    arms.append(("W-SVD32", 32, "wsvd"))

    rows = []
    for name, rank, mode in arms:
        if name == "ORIGINAL":
            u = base_u
            info = {"first_layer_params": int(W.size + b.size), "per_order": {}}
        else:
            if rank is not None:
                Vr = {}
                for k in P.ALLOWED_ORDERS:
                    Vr[k] = V_map[k][:, :min(rank, V_map[k].shape[1])]
            else:
                Vr = None
            if mode == "wsvd":
                Zcontrib, info = build_arm("W-SVD32", blocks, rank, fit, mu_map, V_map)
            else:
                Zcontrib, info = build_arm(name, blocks, rank, fit, mu_map, Vr)
            u = b + Zcontrib
        pred = P.forward_preact(u, sd) * sd_y + mu_y
        row = {"model": args.model, "arm": name, "rank": "" if rank is None else int(rank),
               **{k: info[k] for k in info if k == "first_layer_params"},
               "activation_rel_err_fit": "", "activation_rel_err_check": "",
               "activation_rel_err_valid": "",
               "pred_rmse_vs_original_fit": "", "pred_rmse_vs_original_check": "",
               "pred_rmse_vs_original_valid": "",
               "pred_corr_check": "", "pred_corr_valid": ""}
        for s in ("fit", "check", "valid"):
            e = u[idx[s]] - base_u[idx[s]]
            row[f"activation_rel_err_{s}"] = float(
                np.sqrt(np.mean(e ** 2)) / max(np.sqrt(np.mean(base_u[idx[s]] ** 2)), 1e-12))
            row[f"pred_rmse_vs_original_{s}"] = float(
                np.sqrt(np.mean((pred[idx[s]] - ref_pred[idx[s]]) ** 2)))
            m = P.metrics(y, pred, idx[s])
            row[f"label_rmse_{s}"] = m["rmse"]
            row[f"label_mae_{s}"] = m["mae"]
        row["pred_corr_check"] = float(np.corrcoef(pred[idx["check"]], ref_pred[idx["check"]])[0, 1])
        row["pred_corr_valid"] = float(np.corrcoef(pred[idx["valid"]], ref_pred[idx["valid"]])[0, 1])
        row["check_rmse_delta"] = float(row["label_rmse_check"]
                                        - P.metrics(y, ref_pred, idx["check"])["rmse"])
        rows.append(row)
        print(f"[a1:{args.model}] {name:9s} act_rel(check)={row['activation_rel_err_check']:.4f} "
              f"predRMSE(check)={row['pred_rmse_vs_original_check']:.4f} "
              f"label(check)={row['label_rmse_check']:.4f} valid={row['label_rmse_valid']:.4f}",
              flush=True)

    # single-order localisation, only when R32 prediction fidelity is poor
    r32 = next(r for r in rows if r["arm"] == "R32")
    loc = []
    if r32["pred_rmse_vs_original_check"] > 0.05:
        for k in P.ALLOWED_ORDERS:
            Vr = {kk: (V_map[kk][:, :32] if kk == k else V_map[kk]) for kk in P.ALLOWED_ORDERS}
            Z = blocks["size"]["X"] @ blocks["size"]["W"].T
            params = int(blocks["size"]["W"].size)
            for kk in P.ALLOWED_ORDERS:
                Z = Z + project(kk, blocks[kk]["X"], blocks[kk]["W"], mu_map[kk], Vr[kk])
                params += int(Vr[kk].shape[1] * blocks[kk]["W"].shape[1]
                              + 128 + 128 * Vr[kk].shape[1])
            pred = P.forward_preact(b + Z, sd) * sd_y + mu_y
            m = P.metrics(y, pred, idx["check"])
            loc.append({"model": args.model, "compressed_order": int(k),
                        "pred_rmse_vs_original_check": float(np.sqrt(np.mean(
                            (pred[idx["check"]] - ref_pred[idx["check"]]) ** 2))),
                        "label_rmse_check": m["rmse"],
                        "first_layer_params": params})
            print(f"[a1:{args.model}] localise order{k} "
                  f"predRMSE(check)={loc[-1]['pred_rmse_vs_original_check']:.4f} "
                  f"label(check)={m['rmse']:.4f}", flush=True)

    P.write_csv(P.ANALYSIS / f"a1_metrics_{args.model}.csv", rows)
    P.write_json(P.ANALYSIS / f"a1_localisation_{args.model}.json",
                 {"rows": loc, "triggered": bool(len(loc) > 0),
                  "trigger": "R32 check prediction-fidelity RMSE > 0.05",
                  "seconds": time.perf_counter() - t0})
    P.write_json(P.ANALYSIS / f"a1_checks_{args.model}.json", checks)
    print(f"[a1:{args.model}] done {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
