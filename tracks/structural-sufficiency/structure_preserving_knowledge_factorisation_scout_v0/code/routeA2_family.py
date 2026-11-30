"""Route A2 — do real coarse-parent structure families carry the learned computation?

Frozen teacher: A-INV-NORM first layer.  Only its size-3/4 (FULL, 795 types)
contribution Z_motif = X_motif W_motif^T is approximated; the primitive (size-1/2)
pathway, the size pathway and the downstream reader stay exactly as learned.

Family-only model:  Z'_motif = C_P A + a  with C_P(G,g) = sum_{s in g} x_s(G)
(multi-output ridge, D_fit centring, unpenalised intercept, lambda = 1e-4 x mean
non-zero centred-Gram eigenvalue, identical rule for real and random groups).

Exception arm: the same model plus the 159 highest-score exact type columns
(score = norm of the centred count column's normalised correlation with the
family-only activation residual).  Same rule and budget for every grouping.

Three fixed random type->family assignments (seed 0/1/2) permute family labels
inside (size x attribute-erased topology x D_fit scaffold-support-bin) cells.
No labels are ever used to fit, select or tune anything here.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import spkf_common as P


def family_matrix(m: dict, assign: np.ndarray) -> tuple[np.ndarray, list[str]]:
    order = sorted(set(str(a) for a in assign.tolist()))
    col = {g: i for i, g in enumerate(order)}
    M = np.zeros((assign.size, len(order)), np.float64)
    for i, a in enumerate(assign.tolist()):
        M[i, col[str(a)]] = 1.0
    return M, list(order)


def random_assignment(m: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cells: dict[tuple, list[int]] = {}
    for i in range(len(m["keys"])):
        key = (int(m["order"][i]), m["topology"][i], int(m["support_bin"][i]))
        cells.setdefault(key, []).append(i)
    lab = np.asarray([str(x) for x in m["parent"]], dtype=object)
    assign = lab.copy()
    n_changed = 0
    for key, members in cells.items():
        if len(members) < 2:
            continue
        src = rng.permutation(len(members))
        vals = lab[np.asarray(members)[src]]
        assign[np.asarray(members)] = vals
        n_changed += int((vals != lab[np.asarray(members)]).sum())
    pair_keep = pair_retention(lab)
    pair_new = pair_retention(assign)
    return {"seed": int(seed), "assign": assign,
            "n_types_changed": int(n_changed),
            "frac_types_changed": float(n_changed / assign.size),
            "same_family_pair_retention_real": pair_keep,
            "same_family_pair_retention_random": pair_new,
            "n_cells": int(len(cells)),
            "n_cells_singleton": int(sum(1 for v in cells.values() if len(v) == 1))}


def pair_retention(lab: np.ndarray) -> float:
    n = lab.size
    tot, same = 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            tot += 1
            same += int(lab[i] == lab[j])
    return float(same / max(tot, 1))


def ridge_multi(C: np.ndarray, Z: np.ndarray, fit: np.ndarray, lam_scale: float = 1e-4) -> dict:
    Cf, Zf = C[fit], Z[fit]
    mc, mz = Cf.mean(axis=0), Zf.mean(axis=0)
    Cc, Zc = Cf - mc, Zf - mz
    G = Cc.T @ Cc
    ev = np.linalg.eigvalsh(G)
    pos = ev[ev > max(ev.max(), 1e-30) * 1e-12]
    lam = float(lam_scale * pos.mean()) if pos.size else 1e-8
    A = np.linalg.solve(G + lam * np.eye(G.shape[0]), Cc.T @ Zc)
    df = float(np.sum(pos / (pos + lam)))
    cond = float(pos.max() / pos.min()) if pos.size else float("inf")
    pred = (C - mc) @ A + mz
    return {"A": A, "intercept": mz - mc @ A, "lam": lam, "df": df,
            "cond": cond, "pred": pred, "n_features": int(G.shape[0]),
            "gram_eigen_nonzero": int(pos.size)}


def exception_scores(Xm: np.ndarray, resid: np.ndarray, fit: np.ndarray) -> np.ndarray:
    Xc = Xm[fit] - Xm[fit].mean(axis=0)
    Rc = resid[fit] - resid[fit].mean(axis=0)
    xn = np.linalg.norm(Xc, axis=0)
    rn = np.linalg.norm(Rc, axis=0)
    out = np.zeros(Xm.shape[1])
    for j in range(Xm.shape[1]):
        if xn[j] <= 0:
            continue
        c = (Xc[:, j] @ Rc) / np.maximum(xn[j] * rn, 1e-30)
        out[j] = float(np.linalg.norm(c))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="A-INV-NORM")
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

    n_size = d["size"].shape[1]
    cols = P.order_columns(meta)
    prim = np.concatenate([cols[1], cols[2]])
    mot = cols[3 - 1 + 1] if False else np.concatenate([cols[3], cols[4]])
    W_prim, X_prim = W[:, n_size + prim], D[:, n_size + prim]
    W_mot, X_mot = W[:, n_size + mot], D[:, n_size + mot]
    Z_prim = X_prim @ W_prim.T
    Z_mot = X_mot @ W_mot.T
    base_u = b + (D[:, :n_size] @ W[:, :n_size].T if n_size else 0.0) + Z_prim + Z_mot

    m = P.motif_meta()
    assert len(m["keys"]) == X_mot.shape[1] == 795

    # --- real family inventory ------------------------------------------
    fam = np.asarray([str(x) for x in m["parent"]], dtype=object)
    sizes = {f: int((fam == f).sum()) for f in set(fam.tolist())}
    inv = {
        "n_full_types": int(fam.size),
        "n_parent_families": int(len(sizes)),
        "n_singleton_families": int(sum(1 for v in sizes.values() if v == 1)),
        "family_size_histogram": {str(k): int(sum(1 for v in sizes.values() if v == k))
                                  for k in sorted(set(sizes.values()))},
        "max_family_size": int(max(sizes.values())),
        "shareable_types": int(sum(v for v in sizes.values() if v > 1)),
        "n_topologies": int(len(set(m["topology"]))),
        "support_bin_members": {str(i): int((m["support_bin"] == i).sum())
                                for i in range(len(P.SUPPORT_BINS))},
        "parent_is_canonical_coarse_projection": True,
        "parent_definition": "coarse atom cols (0,3,7) + bond col (0), re-canonicalised",
    }
    P.write_json(P.ANALYSIS / "a2_family_inventory.json", inv)

    # --- random controls -------------------------------------------------
    rnd = [random_assignment(m, s) for s in (0, 1, 2)]
    rnd_summary = [{k: v for k, v in r.items() if k != "assign"} for r in rnd]
    P.write_json(P.ANALYSIS / "a2_random_assignments.json", {
        "seed_used": P.SEED, "assignments": rnd_summary,
        "cells": "size x attribute-erased topology x D_fit scaffold support bin",
        "label_permutation": "within cell, preserving each cell's family-label multiset",
        "semantic_null_weak": bool(max(r["frac_types_changed"] for r in rnd) < 0.10)})

    arms = [("REAL-FAMILY", fam, False)] + \
           [(f"RANDOM-FAMILY-s{r['seed']}", r["assign"], False) for r in rnd] + \
           [("REAL-FAMILY+EXCEPTION20", fam, True)] + \
           [(f"RANDOM-FAMILY-s{r['seed']}+EXCEPTION20", r["assign"], True) for r in rnd]

    base_rmse = {s: P.metrics(y, ref_pred, idx[s])["rmse"] for s in ("fit", "check", "valid")}
    rows, saved = [], {}
    for name, assign, use_exc in arms:
        M, famnames = family_matrix(m, np.asarray(assign))
        C = X_mot @ M
        names = list(famnames)
        sel = np.zeros(0, np.int64)
        if use_exc:
            fit0 = ridge_multi(C, Z_mot, fit)
            sc = exception_scores(X_mot, Z_mot - fit0["pred"], fit)
            sel = np.argsort(-sc, kind="stable")[:P.EXCEPTION_BUDGET]
            C = np.hstack([C, X_mot[:, sel]])
            names = names + [f"EXC::{m['keys'][int(j)]}" for j in sel]
        rep = ridge_multi(C, Z_mot, fit)
        u = base_u - Z_mot + rep["pred"]
        pred = P.forward_preact(u, sd) * sd_y + mu_y
        row = {"model": args.model, "arm": name, "n_families": int(M.shape[1]),
               "n_features": int(rep["n_features"]), "df": rep["df"],
               "cond": rep["cond"], "lam": rep["lam"],
               "params_A": int(rep["A"].size), "params_intercept": int(rep["intercept"].size),
               "n_exception_types": int(sel.size)}
        for s in ("fit", "check", "valid"):
            e = rep["pred"][idx[s]] - Z_mot[idx[s]]
            row[f"act_rmse_{s}"] = float(np.sqrt(np.mean(e ** 2)))
            row[f"act_rel_{s}"] = float(np.sqrt(np.mean(e ** 2))
                                        / max(np.sqrt(np.mean(Z_mot[idx[s]] ** 2)), 1e-12))
            row[f"pred_rmse_vs_original_{s}"] = float(np.sqrt(np.mean(
                (pred[idx[s]] - ref_pred[idx[s]]) ** 2)))
            mm = P.metrics(y, pred, idx[s])
            row[f"label_rmse_{s}"] = mm["rmse"]
            row[f"label_mae_{s}"] = mm["mae"]
            row[f"label_rmse_delta_{s}"] = float(mm["rmse"] - base_rmse[s])
        # per-type D_fit approximation error, grouped by support bin
        per = []
        for j in range(X_mot.shape[1]):
            on = X_mot[fit, j] > 0
            if not on.any():
                per.append(0.0)
                continue
            e = rep["pred"][fit][on, :] - Z_mot[fit][on, :]
            per.append(float(np.sqrt(np.mean(e ** 2))))
        per = np.asarray(per)
        row["per_type_err_mean"] = float(per.mean())
        for b in range(len(P.SUPPORT_BINS)):
            mk = m["support_bin"] == b
            row[f"per_type_err_supportbin{b}"] = float(per[mk].mean()) if mk.any() else float("nan")
        hi = m["support_bin"] >= 2
        row["per_type_err_high_support"] = float(per[hi].mean()) if hi.any() else float("nan")
        row["per_type_err_low_support"] = float(per[~hi].mean()) if (~hi).any() else float("nan")
        rows.append(row)
        saved[name] = {"A": rep["A"], "intercept": rep["intercept"],
                       "feature_names": np.asarray(names, dtype=object),
                       "exception_keys": np.asarray([m["keys"][int(j)] for j in sel], dtype=object),
                       "family_of_type": np.asarray([str(x) for x in assign], dtype=object),
                       "type_keys": np.asarray(m["keys"], dtype=object),
                       "support_bin": m["support_bin"], "per_type_err": per,
                       "pred": pred, "act_rmse_fit": row["act_rmse_fit"]}
        print(f"[a2] {name:36s} fam={row['n_families']:3d} df={row['df']:6.1f} "
              f"act_rel(check)={row['act_rel_check']:.4f} "
              f"predRMSE(check)={row['pred_rmse_vs_original_check']:.4f} "
              f"label(check)={row['label_rmse_check']:.4f} "
              f"label(valid)={row['label_rmse_valid']:.4f}", flush=True)

    P.write_csv(P.ANALYSIS / "family_sharing_metrics.csv", rows)
    out = P.RUNS / "a2_family" / f"{args.model}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"{k}::{f}": v for k, blob in saved.items() for f, v in blob.items()})
    P.write_json(P.ANALYSIS / "a2_assets.json", {
        "npz": P.rel(out), "sha256": P.sha256_file(out), "model": args.model,
        "artifact_fields": ["A", "intercept", "feature_names", "exception_keys",
                            "family_of_type", "type_keys", "support_bin", "per_type_err", "pred"],
        "seconds": time.perf_counter() - t0})
    print(f"[a2] done {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
