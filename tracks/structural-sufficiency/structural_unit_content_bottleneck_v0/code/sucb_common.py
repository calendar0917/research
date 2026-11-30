"""SUCB-v0 shared layer: exact inventories, kernels and fold-centred ridge.

Read-only reuse of LSCF-v0 inventory/enumeration code and SPBA-v0 splits.  No
label outside the 3780 allowed rows is ever touched; the official Test rows are
absent from every split map.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
DATA = ROUND / "data"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
LSCF = SS / "local_structural_compositional_function_learning_v0"
SPBA = SS / "structural_predictive_bottleneck_audit_v0"
SRSR = SS / "structural_representation_sufficiency_reconstruction_v0"

for p in (LSCF / "code", SPBA / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lscf_common as L  # noqa: E402
import lscf_structure as S  # noqa: E402
import spba_common as C  # noqa: E402

ROUND_ID = "structural_unit_content_bottleneck_v0"
SEED = 0
GRID = [100, 300, 600, 1000]
FROZEN = json.loads((CONFIGS / "frozen.json").read_text())


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------


def _default(obj: Any):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj))


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_default) + "\n")
    return sha256_file(path)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> str:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    return sha256_file(path)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def array_sha256(a: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                         text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status",
                                              "--porcelain", "--untracked-files=no"],
                                             text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": True}


def environment() -> dict[str, Any]:
    try:
        import torch

        return {"python": sys.version.split()[0], "numpy": np.__version__,
                "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "cuda_available": bool(torch.cuda.is_available()),
                "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                "platform": platform.platform()}
    except Exception:
        return {"python": sys.version.split()[0], "numpy": np.__version__,
                "platform": platform.platform()}


# ---------------------------------------------------------------------------
# rows / labels
# ---------------------------------------------------------------------------


def lipo():
    return C.lipo()


def allowed_rows() -> np.ndarray:
    return L.allowed_rows()


def row_index() -> dict[int, int]:
    return {int(r): i for i, r in enumerate(allowed_rows().tolist())}


def split_index() -> dict[str, np.ndarray]:
    pos = row_index()
    return {s: np.asarray([pos[int(r)] for r in C.rows()[s].tolist()], np.int64)
            for s in ("fit", "check", "train", "valid")}


def labels() -> np.ndarray:
    return L.labels()[allowed_rows()]


def n_atoms() -> np.ndarray:
    return lipo().n_atoms[allowed_rows()].astype(np.float64)


def target_scaler() -> tuple[float, float]:
    y = labels()
    fit = split_index()["fit"]
    return float(y[fit].mean()), float(y[fit].std())


# ---------------------------------------------------------------------------
# FROZEN-INV: same inventory / same exact counts as LSCF-v0
# ---------------------------------------------------------------------------


def load_inventory() -> dict[str, Any]:
    return S.load_inventory()


def frozen_counts() -> dict[str, Any]:
    """Integer count matrix of FROZEN-INV in allowed-row order (3780 x 1431)."""
    inv = load_inventory()
    Cm, types = S.counts_matrix(inv)
    types = np.asarray(types, np.int64)
    order = np.asarray(inv["type_order"], np.int8)
    motif = inv["motif_keys"]
    key = []
    for t in types.tolist():
        if int(t) >= 1_000_000:
            key.append(str(motif[int(t) - 1_000_000]))
        else:
            key.append(str(inv["prim_type_keys"][int(t)]))
    fit = split_index()["fit"]
    fit_support = np.asarray((Cm[fit] > 0).sum(axis=0)).ravel() > 0
    eval_only = (~fit_support) & (np.asarray(Cm.sum(axis=0)).ravel() > 0)
    return {"X": Cm.tocsr().astype(np.float64), "types": types, "order": order,
            "key": key, "n_rows": int(Cm.shape[0]), "n_cols": int(Cm.shape[1]),
            "fit_support": fit_support, "eval_only": eval_only,
            "inventory": inv}


def counts_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    X = meta["X"]
    fit = split_index()["fit"]
    return {
        "n_columns": int(X.shape[1]),
        "nnz": int(X.nnz),
        "n_fit_supported_columns": int(meta["fit_support"].sum()),
        "n_eval_only_primitive_columns": int(meta["eval_only"].sum()),
        "eval_only_primitive_occurrences": {
            s: float(np.asarray(X[idx][:, meta["eval_only"]].sum()))
            for s, idx in split_index().items()},
        "columns_by_order": {str(k): int((meta["order"] == k).sum()) for k in (1, 2, 3, 4)},
        "occurrences_by_order": {
            str(k): float(np.asarray(X[:, meta["order"] == k].sum())) for k in (1, 2, 3, 4)},
        "n_atoms_set": int(meta["X"][:, meta["order"] == 1].sum()),
        "n_physical_bonds_set": int(meta["X"][:, meta["order"] == 2].sum()),
        "n_size34_occurrences_set": float(meta["X"][:, meta["order"] >= 3].sum()),
    }


# ---------------------------------------------------------------------------
# ALL-SEEN-INV (Phase B): primitives unchanged + every D_fit-seen size-3/4 type
# ---------------------------------------------------------------------------


def _srsr_instances() -> dict[str, Any]:
    """Label-free instance cache, physically filtered to the 3780 allowed rows.

    The frozen SRSR asset covers all 4200 molecules; Test instances are dropped
    here before any count, vocabulary or statistic is computed.
    """
    p = SRSR / "data" / "instances_v1.npz"
    if not p.is_file():
        raise FileNotFoundError(
            f"SRSR instance cache missing at {p}; this round must not re-enumerate "
            "rooted descriptors (protocol 2.2/4.1)")
    z = dict(np.load(p, allow_pickle=False))
    allowed = allowed_rows()
    keep = np.isin(np.asarray(z["graph"], np.int64), allowed)
    out = {"graph": np.asarray(z["graph"], np.int64)[keep],
           "k": np.asarray(z["k"], np.int64)[keep],
           "id_fu": np.asarray(z["id_fu"], np.int64)[keep],
           "fu_keys": [str(s) for s in z["full_keys"]]}
    z = None
    return out


def _load_cached_all_seen(verbose: bool = True) -> dict[str, Any]:
    p = DATA / "all_seen_counts.npz"
    if not p.is_file():
        raise FileNotFoundError("neither the SRSR instance cache nor the committed "
                                "ALL-SEEN count cache is available")
    z = np.load(p, allow_pickle=False)
    shape = tuple(int(x) for x in z["shape"])
    X = sp.csr_matrix((np.asarray(z["data"], np.float64),
                       np.asarray(z["indices"], np.int64),
                       np.asarray(z["indptr"], np.int64)), shape=shape)
    order = np.asarray(z["order"], np.int8)
    key = [str(s) for s in z["key"]]
    seen_ids = np.asarray(z["seen_ids"], np.int64)
    fit = split_index()["fit"]
    fit_support = np.asarray((X[fit] > 0).sum(axis=0)).ravel() > 0
    eval_only = (~fit_support) & (np.asarray(X.sum(axis=0)).ravel() > 0)
    meta = {"X": X, "order": order, "key": key, "n_cols": int(X.shape[1]),
            "n_size34_types": int(X.shape[1] - 636), "fit_support": fit_support,
            "eval_only": eval_only,
            "n_seen_instances": int(z["n_seen_instances"]) if "n_seen_instances" in z else -1,
            "frozen": frozen_counts(), "srsr": None, "seen_ids": seen_ids,
            "id_to_col": {}, "graph": None, "kk": None, "idfu": None,
            "in_allowed": None, "cache_used": True,
            "cache_sha256": sha256_file(p)}
    if verbose:
        print(f"[all-seen] cache cols={X.shape[1]} nnz={X.nnz} sha={meta['cache_sha256'][:16]}",
              flush=True)
    return meta


def all_seen_counts(verbose: bool = True) -> dict[str, Any]:
    """Primitive columns + every size-3/4 unrooted type seen in D_fit."""
    if not (SRSR / "data" / "instances_v1.npz").is_file():
        # GPU host: the SRSR cache is not present; use the committed exact count
        # cache produced locally by this round (same code path, sha recorded).
        return _load_cached_all_seen()
    t0 = time.perf_counter()
    frozen = frozen_counts()
    Xf = frozen["X"]
    order = frozen["order"]
    prim_cols = np.where(order <= 2)[0]
    z = _srsr_instances()
    graph = np.asarray(z["graph"], np.int64)
    kk = np.asarray(z["k"], np.int64)
    idfu = np.asarray(z["id_fu"], np.int64)
    keys = z["fu_keys"]
    allowed = allowed_rows()
    pos = row_index()
    fit = split_index()["fit"]
    fit_rows = set(C.rows()["fit"].tolist())

    m34 = np.isin(kk, (3, 4))
    in_allowed = np.ones(graph.size, bool)  # already filtered to allowed rows
    m = m34
    fit_mask = m34 & np.isin(graph, np.asarray(sorted(fit_rows), np.int64))
    seen_ids = np.unique(idfu[fit_mask])
    seen_keys = [keys[int(i)] for i in seen_ids.tolist()]
    id_to_col = {int(i): 636 + j for j, i in enumerate(seen_ids.tolist())}
    n34 = int(seen_ids.size)
    n_cols = 636 + n34

    # size-3/4 integer counts from real instances (each instance counted once);
    # only D_fit-seen types have a column (truly unseen types never do).
    seen_mask = np.isin(idfu, seen_ids)
    ms = m & seen_mask
    rows = np.asarray([pos[int(g)] for g in graph[ms].tolist()], np.int64)
    cols = np.asarray([id_to_col[int(i)] for i in idfu[ms].tolist()], np.int64)
    M34 = sp.coo_matrix((np.ones(rows.size), (rows, cols)),
                        shape=(allowed.size, n_cols)).tocsr()
    M34.sum_duplicates()

    X = sp.hstack([Xf[:, prim_cols], M34[:, 636:]], format="csr").astype(np.float64)
    # key list for all columns
    key = ([frozen["key"][int(c)] for c in prim_cols.tolist()] + seen_keys)
    # size-3/4 order per column (type order = size of its instances)
    size_of_id = {}
    for i, k in zip(idfu[fit_mask].tolist(), kk[fit_mask].tolist()):
        size_of_id[int(i)] = int(k)
    col_order = np.concatenate([order[prim_cols],
                                np.asarray([size_of_id[int(i)] for i in seen_ids.tolist()],
                                           np.int8)])

    fit_support = np.asarray((X[fit] > 0).sum(axis=0)).ravel() > 0
    eval_only = (~fit_support) & (np.asarray(X.sum(axis=0)).ravel() > 0)
    meta = {"X": X, "order": col_order, "key": key, "n_cols": int(n_cols),
            "n_size34_types": n34, "fit_support": fit_support, "eval_only": eval_only,
            "n_seen_instances": int(ms.sum()),
            "frozen": frozen, "srsr": z, "seen_ids": seen_ids,
            "id_to_col": id_to_col, "graph": graph, "kk": kk, "idfu": idfu,
            "in_allowed": in_allowed}
    if verbose:
        print(f"[all-seen] cols={n_cols} (636 prim + {n34} seen size3/4) "
              f"nnz={X.nnz} {time.perf_counter() - t0:.1f}s", flush=True)
    return meta


def checkpoint_all_seen(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Hashable cache of the ALL-SEEN count matrix (sparse arrays only)."""
    X = meta["X"]
    p = DATA / "all_seen_counts.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, data=X.data, indices=X.indices, indptr=X.indptr,
                        shape=np.asarray(X.shape, np.int64),
                        order=meta["order"], key=np.asarray(meta["key"]),
                        seen_ids=meta["seen_ids"],
                        n_seen_instances=np.asarray(int(meta.get("n_seen_instances", -1)), np.int64))
    return {"path": rel(p), "sha256": sha256_file(p), "n_cols": int(X.shape[1]),
            "nnz": int(X.nnz)}


# ---------------------------------------------------------------------------
# representations
# ---------------------------------------------------------------------------


def normalized(X: sp.csr_matrix, mode: str) -> sp.csr_matrix:
    N = np.maximum(n_atoms(), 1.0)
    if mode == "mean":
        d = 1.0 / N
    elif mode == "norm":
        d = 1.0 / np.sqrt(N)
    else:
        raise ValueError(mode)
    return (sp.diags(d) @ X).tocsr() if X.format == "csr" else X


def zero_eval_only(X: sp.csr_matrix, meta: Mapping[str, Any]) -> sp.csr_matrix:
    """Zero columns with no D_fit occurrence (no untrained reader column acts)."""
    ei = np.where(meta["eval_only"])[0]
    if ei.size == 0:
        return X
    X = X.tolil(copy=True)
    X[:, ei] = 0.0
    return X.tocsr()


def frozen_norm_design() -> tuple[sp.csr_matrix, dict[str, Any]]:
    meta = frozen_counts()
    X = zero_eval_only(normalized(meta["X"], "norm"), meta)
    return X, meta


def all_norm_design() -> tuple[sp.csr_matrix, dict[str, Any]]:
    meta = all_seen_counts()
    X = zero_eval_only(normalized(meta["X"], "norm"), meta)
    return X, meta


def original_design() -> sp.csr_matrix:
    """Historically frozen FULL+COARSE structure columns (1527), n/sqrt(N)."""
    dense, _ = C.count_design_norm()
    X = sp.csr_matrix(np.asarray(dense[allowed_rows()][:, 2:], np.float64))
    return X.tocsr()


def size_design() -> np.ndarray:
    """The two P-COUNT size features, identical columns/scaler."""
    dense, _ = C.count_design_norm()
    return np.asarray(dense[allowed_rows()][:, :2], np.float64)


def recursive_blocks() -> tuple[list[sp.csr_matrix], dict[str, Any]]:
    """L0–L2 per-layer count/sqrt(N) matrices (D_fit-seen keys per layer)."""
    import phaseE_ridge as PE

    blocks, info = [], {}
    for layer in (0, 1, 2):
        M, li = PE.key_layer_matrix(layer)
        blocks.append(M.tocsr().astype(np.float64))
        info[layer] = li
        print(f"[recursive] L{layer} cols={li['n_columns']} nnz={li['nnz']}", flush=True)
    return blocks, info


def raw_kernel(X: sp.csr_matrix) -> np.ndarray:
    K = (X @ X.T).toarray().astype(np.float64)
    K = 0.5 * (K + K.T)
    return K


def trace_norm(K: np.ndarray, fit: np.ndarray) -> np.ndarray:
    s = float(np.trace(K[np.ix_(fit, fit)]) / fit.size)
    return K / s if s > 0 else K


def blocked_kernel(blocks: Sequence[sp.csr_matrix], fit: np.ndarray) -> np.ndarray:
    Ks = []
    for X in blocks:
        K = raw_kernel(X)
        s = float(np.trace(K[np.ix_(fit, fit)]) / fit.size)
        if s <= 1e-12:
            continue
        Ks.append(K / s)
    return sum(Ks) / len(Ks)


# ---------------------------------------------------------------------------
# fold-centred kernel ridge (protocol 4.4)
# ---------------------------------------------------------------------------


def _ridge_fold(K: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                grid: Sequence[int]) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    Ktr = K[np.ix_(tr, tr)]
    rtr = Ktr.mean(axis=1)
    c = float(rtr.mean())
    Kc_tr = Ktr - rtr[:, None] - rtr[None, :] + c
    Kte = K[np.ix_(te, tr)]
    rte = Kte.mean(axis=1)
    Kc_te = Kte - rte[:, None] - rtr[None, :] + c
    w, V = np.linalg.eigh(Kc_tr)
    w = np.clip(w, 0.0, None)
    ym = float(y[tr].mean())
    Vy = V.T @ (y[tr] - ym)
    out, dof = {}, {}
    for d in grid:
        lo, hi = 1e-10, 1e10

        def at(a):
            return float(np.sum(w / (w + a)))

        if at(lo) < d:
            a = lo
        elif at(hi) > d:
            a = hi
        else:
            for _ in range(100):
                mid = float(np.sqrt(lo * hi))
                if at(mid) > d:
                    lo = mid
                else:
                    hi = mid
            a = float(np.sqrt(lo * hi))
        coef = V @ (Vy / (w + a))
        out[int(d)] = ym + Kc_te @ coef
        dof[int(d)] = at(a)
    return out, dof


def ridge_cv(K: np.ndarray, y: np.ndarray, fit: np.ndarray, fold: np.ndarray,
             grid: Sequence[int] = GRID) -> tuple[int, dict[str, float]]:
    oof = {int(d): np.full(fit.size, np.nan) for d in grid}
    for k in (0, 1, 2):
        tr = fit[fold != k]
        te = fit[fold == k]
        p, _ = _ridge_fold(K, y, tr, te, grid)
        for d in grid:
            oof[int(d)][fold == k] = p[int(d)]
    cv = {str(int(d)): float(C.rmse(y[fit], oof[int(d)])) for d in grid}
    best = min(grid, key=lambda d: (cv[str(int(d))], int(d)))
    return int(best), cv


def ridge_final(K: np.ndarray, y: np.ndarray, fit: np.ndarray, dof: int) -> tuple[np.ndarray, float]:
    Ktr = K[np.ix_(fit, fit)]
    rtr = Ktr.mean(axis=1)
    c = float(rtr.mean())
    Kc = Ktr - rtr[:, None] - rtr[None, :] + c
    w, V = np.linalg.eigh(Kc)
    w = np.clip(w, 0.0, None)
    ym = float(y[fit].mean())
    Vy = V.T @ (y[fit] - ym)
    lo, hi = 1e-10, 1e10

    def at(a):
        return float(np.sum(w / (w + a)))

    if at(lo) < dof:
        a = lo
    elif at(hi) > dof:
        a = hi
    else:
        for _ in range(100):
            mid = float(np.sqrt(lo * hi))
            if at(mid) > dof:
                lo = mid
            else:
                hi = mid
        a = float(np.sqrt(lo * hi))
    coef = V @ (Vy / (w + a))
    Kall = K[:, fit]
    rall = Kall.mean(axis=1)
    Kc_all = Kall - rall[:, None] - rtr[None, :] + c
    return ym + Kc_all @ coef, at(a)


def evaluate_pred(name: str, pred: np.ndarray, y: np.ndarray,
                  idx: Mapping[str, np.ndarray], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = {"representation": name, **dict(extra)}
    for s in ("fit", "check", "train", "valid"):
        out[f"{s}_rmse"] = float(C.rmse(y[idx[s]], pred[idx[s]]))
        out[f"{s}_mae"] = float(C.mae(y[idx[s]], pred[idx[s]]))
    return out


def save_preds(tag: str, pred: np.ndarray) -> str:
    p = RUNS / tag / "predictions.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, row_id=allowed_rows(), pred=pred)
    return rel(p)


def paired(pred_base: np.ndarray, pred_cand: np.ndarray, split: str,
           n_boot: int = 1000) -> dict[str, Any]:
    y = labels()
    idx = split_index()[split]
    scaf = L.scaffolds()[allowed_rows()][idx]
    _, inv = np.unique(scaf, return_inverse=True)
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(inv.size, np.full(int(inv.max()) + 1, 1.0 / (int(inv.max()) + 1)),
                        size=n_boot).astype(np.float64)
    out = C.paired_scaffold_bootstrap(y[idx], pred_base[idx], pred_cand[idx],
                                      inv, int(inv.max()) + 1, W)
    out.update({"split": split, "n": int(idx.size)})
    return out


def pred_of(tag: str) -> np.ndarray:
    z = np.load(RUNS / tag / "predictions.npz")
    if "pred" in z:
        return np.asarray(z["pred"], np.float64)
    return np.asarray(z["pred_best"], np.float64)


def historical_pred(arm: str) -> np.ndarray:
    """Historical row-level prediction (local allowed-row order)."""
    table = {"P-COUNT": SPBA / "runs" / "P-COUNT" / "predictions.npz",
             "MOTIF-EARLY": LSCF / "runs" / "C2-MOTIF-EARLY" / "predictions.npz",
             "MOTIF-LOCAL": LSCF / "runs" / "C1-MOTIF-LOCAL" / "predictions.npz",
             "PRIMITIVE-LOCAL": LSCF / "runs" / "C3-PRIMITIVE-LOCAL" / "predictions.npz",
             "P-GINE2": SPBA / "runs" / "P-GINE2" / "predictions.npz",
             "P-R2": SPBA / "runs" / "P-R2" / "predictions.npz"}
    z = np.load(table[arm])
    row = np.asarray(z["row_id"], np.int64)
    pred = np.asarray(z["pred_best"] if "pred_best" in z else z["pred"], np.float64)
    if np.array_equal(row, allowed_rows()):
        return pred
    pos = {int(r): i for i, r in enumerate(row.tolist())}
    return np.asarray([pred[pos[int(r)]] for r in allowed_rows().tolist()], np.float64)
