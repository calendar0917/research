"""Phase 3C -- Route C: learned reference experience (conditional on Phase 1B).

For every query the frozen retrieval rule selects 12 D_fit references
(top-6 structure-count Dice alternating with top-6 Morgan Tanimoto, excluding the query,
an identical graph and the same Murcko scaffold).  D_fit training queries may only draw
references from *other* frozen scaffold folds; D_check / Valid may draw from all D_fit.
A query's own label never enters its reference label tensor.

Static baselines (frozen, no scan): top-1 and top-3 uniform means, and the 12-reference
uniform mean as a descriptive extra.
Learned: one shared scorer ``Linear(d,32)-ReLU-Linear(32,32)-ReLU-Linear(32,1)`` over the
route's pair evidence, softmax over the candidate set, prediction = weighted sum of
reference labels, trained on the query-level MSE.  No direct-prediction bypass.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K
import scg_features as F

T0 = time.perf_counter()
WORKERS = int(os.environ.get("SCG_WORKERS", "12"))
N_REFS = int(C.FROZEN["candidates_phase1b"]["n_references"])


def build_query_sets() -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    sp = C.splits()
    lp = C.lipo()
    fit = np.asarray(sp["fit"], dtype=np.int64)
    check = np.asarray(sp["check"], dtype=np.int64)
    valid = np.asarray(sp["valid"], dtype=np.int64)
    queries = np.concatenate([fit, check, valid])
    kind = np.asarray([0] * fit.size + [1] * check.size + [2] * valid.size, dtype=np.int8)
    folds_fit = C.folds()
    if folds_fit.size != fit.size:
        raise ValueError("frozen lipo_fold must be aligned with D_fit rows")
    fold_of = np.full(lp.n, -1, dtype=np.int64)
    fold_of[fit] = folds_fit
    scaf = C.scaffolds()
    cnt = C.count_matrix()
    fp = C.morgan_matrix()[0]
    refs: list[list[int]] = []
    for q, k in zip(queries.tolist(), kind.tolist()):
        if k == 0:
            f = int(fold_of[q])
            pool = fit[fold_of[fit] != f]
        else:
            pool = fit
        r = K.reference_candidates(q, pool, n_refs=N_REFS, cnt=cnt, fp=fp, scaffold=scaf)
        refs.append([int(x) for x in r["refs"].tolist()])
    return queries, refs, kind


def pair_features(cache: dict, pairs: list[tuple[int, int]], kind: str) -> np.ndarray:
    """Per-(query, reference) evidence vector for one route."""
    lp = C.lipo()
    cnt = C.count_matrix()
    fp = C.morgan_matrix()[0]
    qs = np.asarray([a for a, _ in pairs], dtype=np.int64)
    rs = np.asarray([b for _, b in pairs], dtype=np.int64)
    if kind == "bag":
        nq = np.asarray(cnt[qs], dtype=np.float64)
        nr = np.asarray(cnt[rs], dtype=np.float64)
        n_coarse = int(lp.n_coarse)
        meta = F.vocab_meta()
        full = np.arange(n_coarse, n_coarse + meta["n_full"])
        inter = np.minimum(nq[:, full], nr[:, full]).sum(axis=1)
        den = nq[:, full].sum(axis=1) + nr[:, full].sum(axis=1)
        feats = [np.where(den > 0, 2 * inter / np.maximum(den, 1e-12), 0.0)]
        inter2 = np.minimum(nq, nr).sum(axis=1)
        den2 = nq.sum(axis=1) + nr.sum(axis=1)
        feats.append(np.where(den2 > 0, 2 * inter2 / np.maximum(den2, 1e-12), 0.0))
        for b in (2, 3, 4, 5, 6):
            cols = meta["buckets_all"][b]
            a1, a2 = nq[:, cols].sum(axis=1), nr[:, cols].sum(axis=1)
            d = a1 + a2
            feats.append(np.where(d > 0, 2 * np.minimum(nq[:, cols], nr[:, cols]).sum(axis=1) /
                                  np.maximum(d, 1e-12), 0.0))
        feats.append(C.tanimoto(fp[qs], fp[rs]) if rs.size else np.zeros(0))
        na_q = lp.n_atoms[qs].astype(float)
        na_r = lp.n_atoms[rs].astype(float)
        feats.append(np.minimum(na_q, na_r) / np.maximum(na_q, na_r))
        feats.append((na_q - na_r) / np.maximum(na_q + na_r, 1.0))
        return np.stack(feats, axis=1)
    tagA = kind == "atom"
    tag = "A" if tagA else "C"
    n_atoms = cache[f"n_atoms_{tag}"].astype(np.float64)
    n_edges = cache[f"n_edges_{tag}"].astype(np.float64)
    nfeat = cache[f"nfeat_{tag}"].astype(np.float64)
    nfeb = cache[f"nfeb_{tag}"].astype(np.float64)
    na_q = lp.n_atoms[qs].astype(float)
    na_r = lp.n_atoms[rs].astype(float)
    ne_q = lp.n_bonds[qs].astype(float)
    ne_r = lp.n_bonds[rs].astype(float)
    feats = [n_atoms / np.maximum(na_q, 1), n_atoms / np.maximum(na_r, 1),
             2 * n_atoms / np.maximum(na_q + na_r, 1),
             n_edges / np.maximum(ne_q, 1), n_edges / np.maximum(ne_r, 1),
             2 * n_edges / np.maximum(ne_q + ne_r, 1),
             np.asarray(cache["a_coarse" if tagA else "a_coarse_C"], dtype=np.float64),
             np.asarray(cache["a_full" if tagA else "a_full_C"], dtype=np.float64),
             nfeat / np.maximum(n_atoms, 1), nfeb / np.maximum(n_edges, 1),
             1 - n_atoms / np.maximum(na_q, 1), 1 - n_atoms / np.maximum(na_r, 1),
             cache["timeout"].astype(np.float64), (cache["status"] != 0).astype(np.float64)]
    if not tagA:
        n_occ = np.asarray([C.graph(int(i)).n_occ for i in range(lp.n)], dtype=np.float64)
        no_q = n_occ[qs]
        no_r = n_occ[rs]
        ms = np.asarray(cache["msC"], dtype=np.float64)
        feats.append(2 * cache["n_matched_C"] / np.maximum(no_q + no_r, 1))
        for k in range(6):
            feats.append(2 * ms[:, k] / np.maximum(no_q + no_r, 1))
        feats.append(cache["U"].astype(np.float64))
        feats.append(2 * cache["uniqA_C"] / np.maximum(na_q + na_r, 1))
        feats.append(2 * cache["uniqE_C"] / np.maximum(ne_q + ne_r, 1))
    return np.stack(feats, axis=1)


class Scorer(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_scorer(ev: np.ndarray, ref_rows: np.ndarray, ref_y: np.ndarray, qy: np.ndarray,
                 q_index: np.ndarray, n_queries: int, sp_row: np.ndarray, y_all: np.ndarray,
                 epochs: int, device: str) -> dict:
    torch.manual_seed(C.SEED)
    model = Scorer(ev.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    E = torch.from_numpy(ev.astype(np.float32)).to(device)
    RY = torch.from_numpy(ref_y.astype(np.float32)).to(device)
    QY = torch.from_numpy(qy.astype(np.float32)).to(device)
    QI = torch.from_numpy(q_index.astype(np.int64)).to(device)
    RYf = RY
    ys = np.asarray(y_all, dtype=np.float64)
    sp = C.splits()
    best = {"valid": float("inf"), "epoch": -1, "state": None, "pred": None}
    n_fit_q = int(qpos["fit"].size)
    rng = np.random.default_rng(C.SEED)
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_fit_q)      # D_fit queries only
        for b in range(0, n_fit_q, 128):
            sel = torch.from_numpy(perm[b:b + 128]).to(device)
            idx = QI[sel]                                   # (b, R)
            logits = model(E[idx.reshape(-1)]).reshape(sel.numel(), -1)
            w = torch.softmax(logits, dim=1)
            pred = (w * RY[idx]).sum(dim=1)
            loss = nn.functional.mse_loss(pred, QY[sel])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(E).reshape(n_queries, -1)
            w = torch.softmax(logits, dim=1)
            pred = (w * RYf[QI]).sum(dim=1).cpu().numpy().astype(np.float64)
        row = {"epoch": epoch, "train_loss": float(loss.item())}
        for s in ("fit", "check", "valid"):
            r = np.asarray(sp[s], dtype=np.int64)
            idxs = np.searchsorted(sp_row, r) if False else None
            row[f"{s}_rmse"] = float(np.sqrt(np.mean((pred[qpos[s]] - ys[r]) ** 2)))
        curve.append(row)
        if row["valid_rmse"] < best["valid"] - 1e-12:
            best = {"valid": row["valid_rmse"], "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "pred": pred.copy()}
        if epoch == 1 or epoch % 40 == 0 or epoch == epochs:
            print(f"[routeC] ep{epoch:03d} fit={row['fit_rmse']:.4f} "
                  f"check={row['check_rmse']:.4f} valid={row['valid_rmse']:.4f}", flush=True)
    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        logits = model(E).reshape(n_queries, -1)
        w = torch.softmax(logits, dim=1).cpu().numpy()
    return {"pred": best["pred"], "weights": w, "best_epoch": best["epoch"],
            "curve": curve, "params": int(sum(p.numel() for p in model.parameters()))}


qpos: dict[str, np.ndarray] = {}


def main() -> None:
    sp = C.splits()
    y = C.targets()
    queries, refs, kind = build_query_sets()
    pairs = [(int(q), int(r)) for q, rr in zip(queries.tolist(), refs) for r in rr]
    print(f"[routeC] {queries.size} queries, {len(pairs)} pairs", flush=True)
    cache_path = C.CACHE / "routeC_pairs.npz"
    if cache_path.exists():
        cache = K.load(cache_path)
    else:
        cache = K.solve_pairs_parallel(pairs, workers=WORKERS)
        info = K.save(cache_path, cache, {"n_queries": int(queries.size),
                                          "n_refs": N_REFS,
                                          "pool_rule": "D_fit; for D_fit queries only other folds"})
        print(f"[routeC] cache {info['n_pairs']} pairs {info['wall_seconds']:.0f}s", flush=True)
    ref_counts = np.asarray([len(r) for r in refs], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(ref_counts)])
    ref_rows = np.asarray([r for rr in refs for r in rr], dtype=np.int64)
    ref_y = y[ref_rows]
    qy = y[queries]
    q_index = np.stack([np.arange(off[i], off[i + 1]) for i in range(queries.size)])
    sp_row = np.sort(queries)
    base = 0
    for s in ("fit", "check", "valid"):
        qpos[s] = base + np.arange(np.asarray(sp[s]).size, dtype=np.int64)
        base += np.asarray(sp[s]).size
    n_queries = queries.size

    results = {}
    preds = {}
    # ---- static baselines -------------------------------------------------
    for name, key in (("C-MORGAN-FIXED", "morgan"), ("C-BAG-FIXED", "bag"),
                      ("C-ATOM-FIXED", "atom"), ("C-COHERENT-FIXED", "coherent")):
        if key == "bag":
            s = pair_features(cache, pairs, "bag")[:, 0]
        elif key == "morgan":
            s = pair_features(cache, pairs, "bag")[:, 9]
        elif key == "atom":
            s = cache["A"].astype(np.float64)
        else:
            s = cache["C"].astype(np.float64)
        for k in (1, 3, 12):
            pred = np.zeros(n_queries)
            for i in range(n_queries):
                idx = np.arange(off[i], off[i + 1])
                order = idx[np.argsort(-s[idx], kind="stable")][:k]
                pred[i] = ref_y[order].mean()
            key_name = f"{name}-TOP{k}" if k < 12 else f"{name}-ALL12"
            preds[key_name] = pred
            results[key_name] = {"n_queries": int(n_queries), "k": k,
                                 "kind": "static"}
        # coverage / convex hull statistics on the top-3 set
        cover = np.zeros(n_queries)
        hull = np.zeros(n_queries)
        for i in range(n_queries):
            idx = np.arange(off[i], off[i + 1])
            order = idx[np.argsort(-s[idx], kind="stable")][:3]
            lo, hi = float(ref_y[order].min()), float(ref_y[order].max())
            cover[i] = float((qy[i] >= lo) and (qy[i] <= hi))
            hull[i] = max(0.0, lo - qy[i]) + max(0.0, qy[i] - hi)
        results[f"{name}-TOP3"]["frac_target_in_ref_range"] = float(cover.mean())
        results[f"{name}-TOP3"]["mean_convex_hull_excess"] = float(hull.mean())

    # ---- learned scorers --------------------------------------------------
    for name, kind_ in (("C-BAG-LEARNED", "bag"), ("C-ATOM-LEARNED", "atom"),
                        ("C-COHERENT-LEARNED", "coherent")):
        ev = pair_features(cache, pairs, kind_)
        t = time.perf_counter()
        res = train_scorer(ev, ref_rows, ref_y, qy, q_index, n_queries, sp_row, y, 240,
                           "cuda" if torch.cuda.is_available() else "cpu")
        preds[name] = res["pred"]
        ent = -(res["weights"] * np.log(np.maximum(res["weights"], 1e-12))).sum(axis=1)
        results[name] = {"kind": "learned", "params": res["params"],
                         "best_epoch": res["best_epoch"], "seconds": time.perf_counter() - t,
                         "effective_refs_mean": float(np.exp(ent).mean()),
                         "max_weight_mean": float(res["weights"].max(axis=1).mean()),
                         "dim": int(ev.shape[1])}
        np.save(C.CACHE / f"routeC_weights_{name}.npy", res["weights"].astype(np.float32))
        print(f"[routeC] {name} check={np.sqrt(np.mean((res['pred'][qpos['check']] - y[sp['check']])**2)):.4f}"
              f" valid={np.sqrt(np.mean((res['pred'][qpos['valid']] - y[sp['valid']])**2)):.4f}"
              f" eff_refs={results[name]['effective_refs_mean']:.2f}", flush=True)

    # ---- metrics ----------------------------------------------------------
    for name, pred in preds.items():
        m = {}
        for s in ("fit", "check", "valid"):
            r = np.asarray(sp[s], dtype=np.int64)
            m[s] = C.reg_metrics(y[r], pred[qpos[s]], ref_mean=float(y[sp["fit"]].mean()))
        results.setdefault(name, {}).update({f"{s}_rmse": m[s]["rmse"] for s in m})
        results[name]["metrics"] = m
    out = {"round_id": C.ROUND_ID, "environment": C.environment(),
           "n_queries": int(n_queries), "ref_counts": ref_counts.tolist()[:5],
           "n_refs_mean": float(ref_counts.mean()),
           "results": results, "wall_clock_seconds": time.perf_counter() - T0,
           "device": "cuda" if torch.cuda.is_available() else "cpu"}
    C.write_json(C.ANALYSIS / "routeC_reference.json", out)
    for name, pred in preds.items():
        np.save(C.CACHE / f"pred_{name}.npy", pred.astype(np.float64))
    print(json.dumps({k: {s: round(v.get(f"{s}_rmse", float("nan")), 4)
                          for s in ("fit", "check", "valid")}
                      for k, v in results.items() if "check_rmse" in v}, indent=1))


if __name__ == "__main__":
    main()
