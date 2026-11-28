"""Phase 2 — what real structural changes do the frozen models actually get right?

Uses the label-blind MMP pool built by ``phase1_mmp.py`` and only then attaches
labels/predictions.  All pools are within-split by construction.

Orientation convention
----------------------
A pair's two replacement fragments are ordered canonically by
``(heavy atoms, canonical isomeric SMILES)``: the smaller fragment is A.  Then
``dy = y_B - y_A`` and ``dz = z_B - z_A`` for every model, and a transformation key is
``fragA >> fragB``.  A single cut may explain a molecule pair in several ways; the pool
already kept the largest common core and deduplicated the graph-id pair.

Outputs
-------
``analysis/pair_metrics.csv`` / ``.json``      model x dataset x pool x metric
``analysis/pair_decomposition_{dataset}.json`` ADD-NN counterfactual decomposition
``analysis/pair_transformations_{dataset}.json`` transformation-level support & direction
``data/pair_table_{dataset}.npz``              per-pair rows used by every later step
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp

import phase1a_functions as A
import usk_common as K

MIN_PAIR_SUPPORT = 20
MIN_CORE_SUPPORT = 5
MIN_INDEPENDENT_MOLECULES = 10


# ---------------------------------------------------------------------------
# data assembly
# ---------------------------------------------------------------------------


def load_pairs(dataset: str) -> dict[str, Any]:
    z = dict(np.load(K.DATA / f"mmp_pairs_{dataset}.npz", allow_pickle=True))
    return z


def orient(pairs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Re-orient every pair so that fragment A is the canonically smaller replacement."""
    g_a, g_b = pairs["train_g_a"], pairs["train_g_b"]
    fa, fb = pairs["train_frag_a"].astype(str), pairs["train_frag_b"].astype(str)
    ha, hb = pairs["train_frag_heavy_a"].astype(np.int64), pairs["train_frag_heavy_b"]
    flip = (ha > hb) | ((ha == hb) & (fa > fb))
    out = {
        "g_a": np.where(flip, g_b, g_a), "g_b": np.where(flip, g_a, g_b),
        "frag_a": np.where(flip, fb, fa), "frag_b": np.where(flip, fa, fb),
        "core": pairs["train_core"].astype(str),
        "core_heavy": pairs["train_core_heavy"].astype(np.int64),
        "frag_heavy_a": np.where(flip, hb, ha), "frag_heavy_b": np.where(flip, ha, hb),
    }
    out["transformation"] = np.array([f"{a}>>{b}" for a, b in zip(out["frag_a"], out["frag_b"])])
    return out


def model_predictions(dataset: str, n: int) -> dict[str, np.ndarray]:
    """Per-molecule frozen predictions, in the official row order."""
    out: dict[str, np.ndarray] = {}
    if dataset == "hiv":
        preds = K.FrozenPreds()
        for name in preds.sources:
            out[name] = preds.logit(name)
        return out
    spec = [("L-ADD", "L-ADD"), ("L-JOINT", "L-JOINT"), ("L-XGB", "L-XGB"), ("L-GINE", "L-GINE")]
    for name, arm in spec:
        f = K.RUNS / "models" / f"{arm}_predictions.npz"
        if not f.exists():
            continue
        z = dict(np.load(f, allow_pickle=True))
        full = np.full(n, np.nan)
        for s in K.SPLITS:
            full[np.asarray(z[f"rows_{s}"], dtype=np.int64)] = np.asarray(z[f"pred_{s}"])
        out[name] = full
    return out


# ---------------------------------------------------------------------------
# pair metrics
# ---------------------------------------------------------------------------


def _cluster_bootstrap(values: np.ndarray, clusters: np.ndarray,
                       stat: Callable[[np.ndarray], float]) -> dict[str, float]:
    return K.bootstrap_ci(values, clusters, stat, n_boot=1000, seed=K.SEED)


def pair_metrics_hiv(y: np.ndarray, dz: np.ndarray, cores: np.ndarray,
                     mols: np.ndarray) -> dict[str, Any]:
    dy = np.sign(np.round(y[1] - y[0]))
    disc = dy != 0
    out: dict[str, Any] = {"n_pairs": int(dy.size), "n_discordant": int(disc.sum()),
                          "n_same_label": int((~disc).sum())}
    if disc.sum() == 0:
        return out
    correct = (np.sign(dz[disc]) == dy[disc]).astype(float)
    out["direction_accuracy_micro"] = float(correct.mean())
    cores_d = cores[disc]
    uniq, inv = np.unique(cores_d, return_inverse=True)
    per_core = np.array([correct[inv == i].mean() for i in range(uniq.size)])
    out["direction_accuracy_core_macro"] = float(per_core.mean())
    out["n_cores_discordant"] = int(uniq.size)
    out["softplus_loss_mean"] = float(np.mean(np.logaddexp(0.0, -dy[disc] * dz[disc])))
    boot = K.bootstrap_ci(correct, cores_d, lambda v: float(v.mean()), n_boot=1000, seed=K.SEED)
    out["direction_accuracy_micro_ci"] = [boot["lo"], boot["hi"]]
    out["direction_accuracy_micro_n_clusters"] = boot["n_clusters"]
    # same-label pairs: descriptive only
    same = ~disc
    out["same_label_abs_dz_median"] = float(np.median(np.abs(dz[same]))) if same.any() else 0.0
    return out


def pair_metrics_lipo(y: np.ndarray, dz: np.ndarray, cores: np.ndarray) -> dict[str, Any]:
    dy = y[1] - y[0]
    err = dz - dy
    out = {"n_pairs": int(dy.size), "diff_mae": float(np.mean(np.abs(err))),
           "diff_rmse": float(np.sqrt(np.mean(err ** 2))),
           "dy_abs_median": float(np.median(np.abs(dy))),
           "dz_abs_median": float(np.median(np.abs(dz))),
           "corr_dy_dz": float(np.corrcoef(dy, dz)[0, 1]) if dy.std() > 0 and dz.std() > 0 else 0.0}
    big = np.abs(dy) >= 0.5
    out["n_pairs_abs_dy_ge_0.5"] = int(big.sum())
    if big.any():
        correct = (np.sign(dz[big]) == np.sign(dy[big])).astype(float)
        out["direction_accuracy_micro"] = float(correct.mean())
        boot = K.bootstrap_ci(correct, cores[big], lambda v: float(v.mean()), n_boot=1000,
                              seed=K.SEED)
        out["direction_accuracy_micro_ci"] = [boot["lo"], boot["hi"]]
        uniq, inv = np.unique(cores[big], return_inverse=True)
        out["direction_accuracy_core_macro"] = float(
            np.mean([correct[inv == i].mean() for i in range(uniq.size)]))
        out["n_cores_direction"] = int(uniq.size)
    return out


def molecule_disjoint_mask(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """Deterministic greedy molecule-disjoint subset (fixed pair-hash order)."""
    order = np.lexsort((g_b, g_a, (g_a.astype(np.int64) * 2654435761 + g_b) % (2 ** 31 - 1)))
    used: set[int] = set()
    keep = np.zeros(g_a.size, dtype=bool)
    for i in order:
        a, b = int(g_a[i]), int(g_b[i])
        if a in used or b in used:
            continue
        used.add(a)
        used.add(b)
        keep[i] = True
    return keep


# ---------------------------------------------------------------------------
# ADD-NN difference decomposition
# ---------------------------------------------------------------------------


def add_decomposition(dataset: str, model_path: Path, pairs: dict[str, np.ndarray],
                      n_atoms: np.ndarray) -> dict[str, Any]:
    """Exact count/normalisation split of every structure contribution difference."""
    X, meta = A.structure_design(dataset)
    params = A.load_model_params(model_path, dataset)
    parent = meta["parent"]
    rows_a, rows_b = pairs["g_a"], pairs["g_b"]
    xa = X[rows_a].tocsr()
    xb = X[rows_b].tocsr()
    nA = np.sqrt(np.maximum(n_atoms[rows_a], 1)).astype(np.float64)
    nB = np.sqrt(np.maximum(n_atoms[rows_b], 1)).astype(np.float64)
    n_pairs = rows_a.size
    a_p, v_p, t_p = params["a"], params["v"], params["t"]

    def g(num: np.ndarray, cols: np.ndarray, NN: float) -> np.ndarray:
        x = num / NN
        r = np.maximum(x[:, None] - t_p[cols], 0.0) - np.maximum(-t_p[cols], 0.0)
        return a_p[cols] * x + (v_p[cols] * r).sum(axis=1)

    rec = []
    agg = {k: np.zeros(n_pairs) for k in ("count_change", "norm_only", "total")}
    fam_agg = np.zeros(n_pairs)
    for i in range(n_pairs):
        ia, ib = xa.indptr[i], xa.indptr[i + 1]
        j_a, v_a = xa.indices[ia:ib], xa.data[ia:ib]
        ic, id_ = xb.indptr[i], xb.indptr[i + 1]
        j_b, v_b = xb.indices[ic:id_], xb.data[ic:id_]
        cols = np.union1d(j_a, j_b)
        cnt_a = np.zeros(cols.size)
        cnt_b = np.zeros(cols.size)
        cnt_a[np.searchsorted(cols, j_a)] = np.round(v_a * nA[i])
        cnt_b[np.searchsorted(cols, j_b)] = np.round(v_b * nB[i])
        fa, fb = g(cnt_a, cols, nA[i]), g(cnt_b, cols, nB[i])
        d_count = 0.5 * ((g(cnt_b, cols, nA[i]) - g(cnt_a, cols, nA[i]))
                         + (g(cnt_b, cols, nB[i]) - g(cnt_a, cols, nB[i])))
        d_norm = 0.5 * ((g(cnt_a, cols, nB[i]) - g(cnt_a, cols, nA[i]))
                        + (g(cnt_b, cols, nB[i]) - g(cnt_b, cols, nA[i])))
        d = fb - fa
        changed = cnt_a != cnt_b
        agg["count_change"][i] = float((d_count[changed] + d_norm[changed]).sum())
        agg["norm_only"][i] = float((d_count[~changed] + d_norm[~changed]).sum())
        agg["total"][i] = float(d.sum())
        fam_mask = (parent[cols] < 0) | (parent[cols] >= 0)
        fam_total = 0.0
        for pos, col in enumerate(cols.tolist()):
            if parent[col] >= 0:
                continue
            fam_total += float(d[pos])
            fam_total += float(d[(parent[cols] == col)].sum())
        fam_agg[i] = fam_total
        rec.append({"n_changed_structures": int(changed.sum()),
                    "n_norm_only_structures": int((~changed).sum()),
                    "count_change_total": agg["count_change"][i],
                    "norm_only_total": agg["norm_only"][i],
                    "abs_total": float(np.abs(d).sum()),
                    "closure_error": float(np.abs((d_count + d_norm) - d).max())})
    sizes = (K.HIV().size_log if dataset == "hiv"
             else np.column_stack([np.log1p(K.Lipo().n_atoms), np.log1p(K.Lipo().n_bonds)]))
    tr = (K.HIV().rows["train"] if dataset == "hiv" else K.Lipo().rows["train"])
    mu = sizes[tr].mean(axis=0)
    sd = np.where(sizes[tr].std(axis=0) > 0, sizes[tr].std(axis=0), 1.0)
    zsz = np.clip((sizes - mu) / sd, -10, 10)
    import torch

    sd_all = {k: np.asarray(v, dtype=np.float64)
              for k, v in torch.load(str(model_path), map_location="cpu",
                                     weights_only=False)["state_dict"].items()}
    sa, sv, st = sd_all["a"][:2], sd_all["v"][:2], sd_all["t"][:2]

    def size_contrib(z: np.ndarray) -> np.ndarray:
        r = np.maximum(z[:, :, None] - st[None], 0.0) - np.maximum(-st[None], 0.0)
        return (sa[None] * z + (sv[None] * r).sum(axis=2)).sum(axis=1)

    size_delta = size_contrib(zsz[rows_b]) - size_contrib(zsz[rows_a])
    resid = agg["total"] - agg["count_change"] - agg["norm_only"]
    return {"n_pairs": int(n_pairs),
            "closure_error_max": float(max(r["closure_error"] for r in rec)),
            "size_term_delta_abs_median": float(np.median(np.abs(size_delta))),
            "structure_delta_abs_median": float(np.median(np.abs(agg["total"]))),
            "count_change_abs_median": float(np.median(np.abs(agg["count_change"]))),
            "norm_only_abs_median": float(np.median(np.abs(agg["norm_only"]))),
            "frac_pairs_with_changed_structures_ge_1": float(np.mean(
                [r["n_changed_structures"] >= 1 for r in rec])),
            "mean_n_changed_structures": float(np.mean([r["n_changed_structures"] for r in rec])),
            "mean_n_norm_only_structures": float(np.mean([r["n_norm_only_structures"] for r in rec])),
            "residual_abs_median": float(np.median(np.abs(resid))),
            "family_sum_equals_total_max_abs": float(np.max(np.abs(fam_agg - agg["total"]))),
            "per_pair": rec, "size_delta": size_delta, "struct_delta": agg["total"] + size_delta}


# ---------------------------------------------------------------------------
# transformation level
# ---------------------------------------------------------------------------


def transformation_table(pairs: dict[str, np.ndarray], y: np.ndarray, preds: dict[str, np.ndarray],
                         rows_in: np.ndarray) -> dict[str, Any]:
    trans = pairs["transformation"]
    cores = pairs["core"]
    g_a, g_b = pairs["g_a"], pairs["g_b"]
    out = []
    for t in np.unique(trans[rows_in]):
        sel = rows_in & (trans == t)
        n_pairs = int(sel.sum())
        if n_pairs == 0:
            continue
        core_set = np.unique(cores[sel])
        mols = np.unique(np.concatenate([g_a[sel], g_b[sel]]))
        dy = y[g_b[sel]] - y[g_a[sel]]
        rec = {"transformation": t, "n_pairs": n_pairs, "n_cores": int(core_set.size),
               "n_distinct_molecules": int(mols.size),
               "n_pairs_independent_molecules": int(
                   np.sum(molecule_disjoint_mask(g_a[sel], g_b[sel]))),
               "dy_mean": float(dy.mean()), "dy_abs_mean": float(np.abs(dy).mean())}
        if y.dtype.kind in "iu" or np.allclose(y, np.round(y)):
            rec["n_discordant"] = int((dy != 0).sum())
            rec["frac_positive_dy"] = float((dy > 0).mean())
            for name, z in preds.items():
                dz = z[g_b[sel]] - z[g_a[sel]]
                d = dy != 0
                rec[f"{name}_dir_acc"] = (float((np.sign(dz[d]) == np.sign(dy[d])).mean())
                                          if d.any() else None)
                rec[f"{name}_dz_mean"] = float(dz.mean())
                rec[f"{name}_dir_consistency"] = float((np.sign(dz) > 0).mean())
        else:
            for name, z in preds.items():
                dz = z[g_b[sel]] - z[g_a[sel]]
                rec[f"{name}_diff_mae"] = float(np.mean(np.abs(dz - dy)))
                rec[f"{name}_dz_mean"] = float(dz.mean())
                big = np.abs(dy) >= 0.5
                rec[f"{name}_dir_acc"] = (float((np.sign(dz[big]) == np.sign(dy[big])).mean())
                                          if big.any() else None)
        out.append(rec)
    out.sort(key=lambda r: (-r["n_pairs"], r["transformation"]))
    return {"n_transformations": len(out), "rows": out}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--add-model", default="")
    args = ap.parse_args()
    dataset = args.dataset
    if dataset == "hiv":
        data = K.HIV()
        add_model = Path(args.add_model or (K.SFL_MODELS / "H-NN-ADD_best.pt"))
    else:
        data = K.Lipo()
        add_model = Path(args.add_model or (K.RUNS / "models" / "L-ADD.pt"))
    y = data.y
    preds = model_predictions(dataset, data.n)
    pairs = orient(load_pairs(dataset))
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = set(np.asarray(internal[f"{dataset}_fit"]).tolist())
    check = set(np.asarray(internal[f"{dataset}_check"]).tolist())
    in_fit = np.array([a in fit and b in fit for a, b in zip(pairs["g_a"], pairs["g_b"])])
    in_check = np.array([a in check and b in check for a, b in zip(pairs["g_a"], pairs["g_b"])])
    disjoint = molecule_disjoint_mask(pairs["g_a"], pairs["g_b"])

    metrics_rows = []
    all_pairs = np.ones(pairs["g_a"].size, dtype=bool)
    for pool_name, mask in (("train", all_pairs),
                            ("molecule_disjoint", disjoint),
                            ("fit", in_fit), ("check", in_check)):
        if not mask.any():
            continue
        for name, z in preds.items():
            if not np.isfinite(z[pairs["g_a"][mask]]).all():
                continue
            ya = y[pairs["g_a"][mask]]
            yb = y[pairs["g_b"][mask]]
            dz = z[pairs["g_b"][mask]] - z[pairs["g_a"][mask]]
            cores = pairs["core"][mask]
            if dataset == "hiv":
                m = pair_metrics_hiv((ya, yb), dz, cores, None)
            else:
                m = pair_metrics_lipo((ya, yb), dz, cores)
            rec = {"dataset": dataset, "pool": pool_name, "model": name, **m}
            metrics_rows.append(rec)
    import csv

    fields = sorted({k for r in metrics_rows for k in r})
    csv_path = K.ANALYSIS / "pair_metrics.csv"
    existing = []
    if csv_path.exists():
        existing = list(csv.DictReader(csv_path.open()))
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in existing + metrics_rows:
            w.writerow({k: r.get(k, "") for k in fields})
    K.write_json(K.ANALYSIS / f"pair_metrics_{dataset}.json", {"rows": metrics_rows})

    # ADD decomposition on the D_fit pool (the discovery partition)
    deco = None
    if add_model.exists() and in_fit.any():
        sel = {"g_a": pairs["g_a"][in_fit], "g_b": pairs["g_b"][in_fit]}
        deco = add_decomposition(dataset, add_model,
                                 {"g_a": sel["g_a"], "g_b": sel["g_b"]},
                                 data.n_atoms)
        K.write_json(K.ANALYSIS / f"pair_decomposition_{dataset}.json",
                     {k: v for k, v in deco.items() if k not in ("per_pair", "size_delta",
                                                                 "struct_delta")})
        np.savez_compressed(K.DATA / f"pair_decomposition_{dataset}.npz",
                            size_delta=deco["size_delta"], struct_delta=deco["struct_delta"],
                            g_a=sel["g_a"], g_b=sel["g_b"])
    # transformation tables per pool
    tabs = {"fit": transformation_table(pairs, y, preds, in_fit),
            "check": transformation_table(pairs, y, preds, in_check),
            "train": transformation_table(pairs, y, preds,
                                          np.ones(pairs["g_a"].size, dtype=bool))}
    K.write_json(K.ANALYSIS / f"pair_transformations_{dataset}.json", tabs)
    print(f"[2] {dataset} pairs={pairs['g_a'].size} fit={int(in_fit.sum())} "
          f"check={int(in_check.sum())} disjoint={int(disjoint.sum())}", flush=True)
    for r in metrics_rows:
        if r["pool"] in ("train", "fit"):
            key = "direction_accuracy_micro" if "direction_accuracy_micro" in r else "diff_mae"
            if key in r:
                print(f"[2]   {r['pool']:9s} {r['model']:10s} {key}={r[key]:.4f}", flush=True)


if __name__ == "__main__":
    main()
