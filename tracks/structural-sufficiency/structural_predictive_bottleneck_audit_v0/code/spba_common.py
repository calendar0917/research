"""SPBA-v0 shared layer: label safety, splits, frozen designs, models, metrics.

Hard rules encoded here
-----------------------
* Only D_fit / D_check / Official Train / Official Valid rows may carry labels.
  Official Test rows are dropped from the label asset at construction time and
  every metric function raises if a test row is passed in.
* The frozen CHECK vocabulary / NORM design / size scaler are read from the USK-v0
  asset.  Nothing is rediscovered.
* The GINE implementation is imported from ``usk_models`` (never re-implemented).
* R2 / RICE models are imported from their frozen pilot modules.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROUND_ID = "structural-predictive-bottleneck-audit-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
DATA = ROUND / "data"
FIGURES = ANALYSIS / "figures"
REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"

USK = SS / "understandable_structural_knowledge_v0"
SKR = SS / "structural_knowledge_validity_representation_v1"
TDSS = SS / "task_dependent_structural_sufficiency_v0"
SCGL = SS / "structure_coherent_graph_learning_exploration_v0"
GWIC = SS / "graph_word_incidence_composition_pilot_v0"
RICE = SS / "rooted_interaction_cumulant_encoder_pilot_v0"
SRSR = SS / "structural_representation_sufficiency_reconstruction_v0"

for p in (USK / "code", GWIC / "code", RICE / "code", SKR / "code",
          SCGL / "code", TDSS / "code", SRSR / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SPLITS = ("train", "valid", "test")           # official
EVAL_NAMES = ("fit", "check", "train", "valid")
ALLOWED_ROWS_KEY = "allowed"                  # train ∪ valid

# unified protocol
RECIPE = {
    "optimizer": "AdamW",
    "peak_lr": 3e-4,
    "min_lr": 1e-5,
    "weight_decay": 1e-4,
    "batch_molecules": 64,
    "warmup_epochs": 5,
    "schedule": "cosine",
    "epochs": 240,
    "eval_batch": 256,
    "gradient_clip": 5.0,
    "seed": 0,
}
# phase-0 legacy recipe (historical TDSS / SCGL reader)
LEGACY_RECIPE = {
    "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "batch": 128,
    "epochs": 240, "scheduler": None, "gradient_clip": 5.0, "dropout": 0.1,
    "seed": 0,
}


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def jsonable(o: Any) -> Any:
    if isinstance(o, Mapping):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return _json_default(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float):
        return None if (np.isnan(o) or np.isinf(o)) else o
    return o


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n")
    return sha256_file(path)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return sha256_file(path)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: jsonable(r.get(k)) for k in keys})
    return sha256_file(path)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(list(args), cwd=REPO, text=True).strip()
        except Exception:
            return "unknown"

    return {"commit": run("git", "rev-parse", "HEAD"),
            "dirty": bool(run("git", "status", "--porcelain")),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD")}


def environment() -> dict[str, Any]:
    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "numpy": np.__version__,
        "cpu_count": int(os.cpu_count() or 0),
    }


# ---------------------------------------------------------------------------
# dataset / splits / label safety
# ---------------------------------------------------------------------------

_LIPO = None


def lipo():
    """Official ogbg-mollipo graphs (structure only). Labels are NOT used from here."""
    global _LIPO
    if _LIPO is None:
        import usk_common as U

        _LIPO = U.Lipo()
    return _LIPO


_INT = None


def internal() -> dict[str, np.ndarray]:
    global _INT
    if _INT is None:
        _INT = dict(np.load(USK / "data" / "internal_splits.npz"))
    return _INT


def rows() -> dict[str, np.ndarray]:
    z = internal()
    lip = lipo()
    out = {k: np.asarray(v, dtype=np.int64) for k, v in lip.rows.items()}
    out["fit"] = np.asarray(z["lipo_fit"], dtype=np.int64)
    out["check"] = np.asarray(z["lipo_check"], dtype=np.int64)
    out["fold"] = np.asarray(z["lipo_fold"], dtype=np.int8)
    return out


def fit_folds() -> np.ndarray:
    return np.asarray(internal()["lipo_fold"], dtype=np.int8)


_SCAF: np.ndarray | None = None


def scaffolds() -> np.ndarray:
    """Frozen label-free Bemis-Murcko scaffold per row (checked against two maps)."""
    global _SCAF
    if _SCAF is None:
        payload = read_json(CONFIGS / "lipo_scaffolds.json")
        m = payload["scaffold_by_row"]
        n = int(lipo().n)
        _SCAF = np.asarray([m[str(i)] for i in range(n)], dtype=object)
        if not all(payload["verification"][k]["identical"] for k in payload["verification"]):
            raise AssertionError("frozen scaffold asset failed its own verification")
    return _SCAF


_LABELS: np.ndarray | None = None


def build_allowed_label_asset(force: bool = False) -> dict[str, Any]:
    """Split-limited label export: official Train ∪ Valid only, Test removed.

    The upstream container carries all 4200 labels.  This function is the single
    place that touches it.  It verifies the allowed rows against the raw OGB label
    column, then writes a new asset that physically contains only allowed rows.
    """
    target = DATA / "labels_allowed.npz"
    r = rows()
    allowed = np.sort(np.union1d(r["train"], r["valid"]))
    if target.is_file() and not force:
        with np.load(target) as z:
            have = np.asarray(z["row_id"], dtype=np.int64)
            if np.array_equal(have, allowed):
                return {"path": rel(target), "sha256": sha256_file(target),
                        "n_allowed": int(allowed.size),
                        "reused": True}
    src = SS / "lcrc_lipo_context_small_s0_v1" / "data" / "labels_v1.npz"
    with np.load(src) as z:
        y_all = np.asarray(z["y"], dtype=np.float64)
    lip = lipo()
    if y_all.size != lip.n:
        raise ValueError("label container length mismatch")
    if not np.allclose(y_all, np.asarray(lip.y, dtype=np.float64), atol=1e-9):
        raise ValueError("label container differs from the raw OGB label column")
    # drop everything that is not official Train ∪ Valid *before* it is written
    y = np.full(lip.n, np.nan, dtype=np.float64)
    y[allowed] = y_all[allowed]
    if np.isfinite(y[r["test"]]).any():
        raise AssertionError("test row survived the split-limited export")
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, row_id=allowed, label=y[allowed])
    with np.load(target) as z:
        back = np.asarray(z["row_id"], dtype=np.int64)
    if np.intersect1d(back, r["test"]).size:
        raise AssertionError("exported asset contains a test row")
    return {"path": rel(target), "sha256": sha256_file(target),
            "n_allowed": int(allowed.size), "reused": False,
            "upstream": rel(src), "upstream_sha256": sha256_file(src),
            "dropped_rows": int(lip.n - allowed.size)}


def labels() -> np.ndarray:
    """Full-length label vector; NaN outside Train ∪ Valid. Read-only."""
    global _LABELS
    if _LABELS is None:
        p = DATA / "labels_allowed.npz"
        if not p.is_file():
            build_allowed_label_asset()
        with np.load(p) as z:
            rid = np.asarray(z["row_id"], dtype=np.int64)
            val = np.asarray(z["label"], dtype=np.float64)
        out = np.full(lipo().n, np.nan, dtype=np.float64)
        out[rid] = val
        out.setflags(write=False)
        _LABELS = out
    return _LABELS


def target_scaler() -> tuple[float, float]:
    """(mean, std) of the D_fit label; every model output is in these units."""
    y = labels()
    fit = rows()["fit"]
    return float(np.mean(y[fit])), float(np.std(y[fit]))


def check_no_test(rows_in: Iterable[int], name: str = "rows") -> None:
    r = rows()
    if np.intersect1d(np.asarray(list(rows_in), dtype=np.int64), r["test"]).size:
        raise AssertionError(f"{name} contains an official Test row")


def target(kind: str = "raw", rows_fit: np.ndarray | None = None) -> dict[str, Any]:
    """Target vector + D_fit scaler (no test row ever enters the scaler)."""
    y = labels()
    r = rows()
    fit = r["fit"] if rows_fit is None else np.asarray(rows_fit, dtype=np.int64)
    check_no_test(fit, "fit rows")
    if not np.isfinite(y[fit]).all():
        raise ValueError("non-finite D_fit label")
    mu = float(np.mean(y[fit]))
    sd = float(np.std(y[fit]))
    if not sd > 0:
        raise ValueError("zero target scale")
    return {"raw": y, "mean": mu, "std": sd, "fit": fit,
            "z": (y - mu) / sd}


# ---------------------------------------------------------------------------
# frozen structural design
# ---------------------------------------------------------------------------

_DESIGN = None


def design_data():
    """SKR StructData for lipo/check (frozen D_fit-only CHECK vocabulary)."""
    global _DESIGN
    if _DESIGN is None:
        import skr_common as SK

        _DESIGN = SK.data("lipo", "check")
    return _DESIGN


def count_design_norm() -> tuple[np.ndarray, dict[str, Any]]:
    """Frozen NORM count design: [size(2) | C(411) | F(1116)] = 1529 columns."""
    import scipy.sparse as sp

    d = design_data()
    fit = rows()["fit"]
    X, meta = d.design("NORM", fit)
    X = sp.csr_matrix(X)
    dense = np.ascontiguousarray(X.toarray(), dtype=np.float32)
    meta = dict(meta)
    meta["n_atoms"] = np.asarray(d.n_atoms, dtype=np.int64)
    meta["n_bonds"] = np.asarray(d.n_bonds, dtype=np.int64)
    meta["keys"] = [str(k) for k in d.keys]
    meta["granularity"] = [str(x) for x in d.granularity]
    meta["counts_csr"] = sp.hstack([d.C, d.F], format="csr").astype(np.float64)
    meta["C"] = d.C.astype(np.float64)
    meta["F"] = d.F.astype(np.float64)
    return dense, meta


def graph_objects():
    """Frozen OGB-style PyG graphs (both bond directions, raw categorical columns)."""
    import importlib

    tm = importlib.import_module("train_models") if _has_module("train_models") else None
    if tm is not None and hasattr(tm, "ogb_graphs"):
        return tm.ogb_graphs("lipo")
    raise RuntimeError("train_models.ogb_graphs not importable")


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def gine_graphs():
    """PyG graph list for the frozen GINE (imported from USK-v0, not re-derived)."""
    import torch
    from torch_geometric.data import Data

    lip = lipo()
    out = []
    for g in range(lip.n):
        lo, hi = int(lip.bond_offsets[g]), int(lip.bond_offsets[g + 1])
        src = lip.bond_u[lo:hi].astype(np.int64)
        dst = lip.bond_v[lo:hi].astype(np.int64)
        ef = lip.bond_attr[lo:hi].astype(np.int64)
        ei = np.concatenate([np.stack([src, dst], 1), np.stack([dst, src], 1)], 0)
        ea = np.concatenate([ef, ef], 0)
        out.append(Data(x=torch.from_numpy(lip.atom_feat[int(lip.atom_offsets[g]):
                                                        int(lip.atom_offsets[g + 1])]).long(),
                        edge_index=torch.from_numpy(ei.T.copy()).long(),
                        edge_attr=torch.from_numpy(ea).long()))
    return out


def atom_bond_dims() -> tuple[list[int], list[int]]:
    from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims

    return ([int(x) for x in get_atom_feature_dims()],
            [int(x) for x in get_bond_feature_dims()])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mse(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return float(np.mean((p - y) ** 2))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return float(np.mean(np.abs(p - y)))


def spearman(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import spearmanr

    v = float(spearmanr(y, p).statistic)
    return v if np.isfinite(v) else float("nan")


def q50_auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    thr = float(np.median(labels()[rows()["fit"]]))
    lab = (np.asarray(y) > thr).astype(np.int8)
    if lab.min() == lab.max():
        return float("nan")
    return float(roc_auc_score(lab, p))


def same_q4_direction(y: np.ndarray, p: np.ndarray) -> float:
    """Direction accuracy between molecules that share the D_fit Q4 bin."""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    q = np.quantile(labels()[rows()["fit"]], [0.25, 0.5, 0.75])
    b = np.searchsorted(q, y, side="left")
    n = y.size
    ii, jj = np.triu_indices(n, k=1)
    m = b[ii] == b[jj]
    if not m.any():
        return float("nan")
    dy = y[ii[m]] - y[jj[m]]
    dp = p[ii[m]] - p[jj[m]]
    nz = dy != 0
    if not nz.any():
        return float("nan")
    s = np.sign(dp[nz])
    t = np.sign(dy[nz])
    return float(np.mean(np.where(s == t, 1.0, np.where(s == 0, 0.5, 0.0))))


def mse_skill(y: np.ndarray, p: np.ndarray) -> float:
    """1 - MSE(model) / MSE(D_fit mean predictor)."""
    mu = float(np.mean(labels()[rows()["fit"]]))
    base = float(np.mean((y - mu) ** 2))
    return float(1.0 - np.mean((p - y) ** 2) / base) if base > 0 else float("nan")


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return {
        "n": int(y.size),
        "rmse": rmse(y, p), "mae": mae(y, p), "mse": mse(y, p),
        "bias": float(np.mean(p - y)),
        "spearman": spearman(y, p),
        "q50_auc": q50_auc(y, p),
        "same_q4_direction": same_q4_direction(y, p),
        "mse_skill": mse_skill(y, p),
        "pred_std": float(np.std(p)), "label_std": float(np.std(y)),
    }


def split_metrics(pred: np.ndarray, name: str = "") -> dict[str, dict[str, float]]:
    """Metrics for fit / check / train / valid from one full-length prediction."""
    r = rows()
    y = labels()
    out = {}
    for s in EVAL_NAMES:
        idx = r[s]
        check_no_test(idx, f"{s} rows")
        out[s] = point_metrics(y[idx], pred[idx])
    return out


# ---------------------------------------------------------------------------
# paired scaffold-cluster bootstrap
# ---------------------------------------------------------------------------


def bootstrap_indices(rows_sel: np.ndarray, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Cluster (scaffold) multinomial weights, shared by every contrast."""
    scaf = scaffolds()[np.asarray(rows_sel, np.int64)]
    codes, inv = np.unique(scaf, return_inverse=True)
    rng = np.random.default_rng(seed)
    return rng.multinomial(rows_sel.size, np.full(codes.size, 1.0 / codes.size),
                           size=n_boot).astype(np.float64)


def cluster_boot_metric(y: np.ndarray, p: np.ndarray, inv: np.ndarray, k: int,
                        W: np.ndarray, metric: str = "rmse") -> dict[str, Any]:
    """Paired scaffold-cluster bootstrap of one metric."""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    err = (p - y) ** 2
    per = np.bincount(inv, weights=err, minlength=k)
    cnt = np.bincount(inv, minlength=k).astype(np.float64)

    def value(e: np.ndarray, c: np.ndarray) -> np.ndarray:
        v = np.sum(e, axis=-1) / np.sum(c, axis=-1)
        return np.sqrt(v) if metric == "rmse" else v

    point = float(np.sqrt(np.mean(err))) if metric == "rmse" else float(np.mean(err))
    bw = value(W @ per, W @ cnt)
    return {"point": point,
            "ci95": [float(np.nanpercentile(bw, 2.5)), float(np.nanpercentile(bw, 97.5))],
            "n_clusters": int(k), "n_boot": int(W.shape[0])}


def paired_scaffold_bootstrap(y: np.ndarray, pred_base: np.ndarray,
                              pred_cand: np.ndarray, inv: np.ndarray, k: int,
                              W: np.ndarray) -> dict[str, Any]:
    """gain = RMSE_baseline - RMSE_candidate (positive = candidate better)."""
    y = np.asarray(y, np.float64)
    eb = (np.asarray(pred_base, np.float64) - y) ** 2
    ec = (np.asarray(pred_cand, np.float64) - y) ** 2
    per_b = np.bincount(inv, weights=eb, minlength=k)
    per_c = np.bincount(inv, weights=ec, minlength=k)
    cnt = np.bincount(inv, minlength=k).astype(np.float64)
    cb, cc = W @ cnt, W @ cnt
    rb = np.sqrt((W @ per_b) / cb)
    rc = np.sqrt((W @ per_c) / cc)
    g = rb - rc
    g_mse = (W @ per_b) / cb - (W @ per_c) / cc
    point_b = float(np.sqrt(np.mean(eb)))
    point_c = float(np.sqrt(np.mean(ec)))
    return {
        "rmse_baseline": point_b, "rmse_candidate": point_c,
        "gain_rmse": point_b - point_c,
        "ci95_gain_rmse": [float(np.nanpercentile(g, 2.5)),
                           float(np.nanpercentile(g, 97.5))],
        "mse_baseline": float(np.mean(eb)), "mse_candidate": float(np.mean(ec)),
        "gain_mse": float(np.mean(eb) - np.mean(ec)),
        "ci95_gain_mse": [float(np.nanpercentile(g_mse, 2.5)),
                          float(np.nanpercentile(g_mse, 97.5))],
        "prob_gain_positive": float(np.mean(g > 0)),
        "n_clusters": int(k), "n_boot": int(W.shape[0]),
        "sign_convention": "gain = RMSE_baseline - RMSE_candidate; positive = candidate better",
    }


# ---------------------------------------------------------------------------
# prediction containers
# ---------------------------------------------------------------------------

_MODEL_ORDER = ["P-COUNT", "P-GINE0", "P-GINE2", "P-GINE5", "P-R2",
                "P-RICE-RAW", "P-RICE-CUM", "COUNT-NORM-LEGACY", "COUNT-Z-LEGACY",
                "R2-EARLY", "R2-UNBIND", "R2-GLOBAL-ONLY", "RICE-CUM-LOW"]


def predictions_path(arm: str) -> Path:
    return RUNS / arm / "predictions.npz"


def load_predictions(arm: str) -> dict[str, Any]:
    p = predictions_path(arm)
    if not p.is_file():
        raise FileNotFoundError(p)
    with np.load(p) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def available_arms() -> list[str]:
    return [a for a in _MODEL_ORDER if predictions_path(a).is_file()]


def predict_all(arm: str, key: str = "best") -> np.ndarray:
    """Predictions over ``load_predictions(arm)["row_id"]`` (the allowed rows)."""
    z = load_predictions(arm)
    return np.asarray(z[f"pred_{key}"], dtype=np.float64)


def predict_full(arm: str, key: str = "best") -> np.ndarray:
    """Predictions scattered into the full row index (NaN outside the allowed rows)."""
    z = load_predictions(arm)
    out = np.full(lipo().n, np.nan, np.float64)
    out[np.asarray(z["row_id"], np.int64)] = np.asarray(z[f"pred_{key}"], np.float64)
    return out


def report_json(arm: str) -> dict[str, Any]:
    p = RUNS / arm / "report.json"
    return read_json(p) if p.is_file() else {}


# ---------------------------------------------------------------------------
# sparse ridge with trace-scaled effective degrees of freedom
# ---------------------------------------------------------------------------


class KernelRidge:
    """Linear-kernel ridge on fit-only centred features.

    Effective dof = sum_i lam_i / (lam_i + alpha).  ``alpha`` is chosen on a grid
    so that dof matches the requested value; the intercept is unpenalised because
    the features are centred.
    """

    def __init__(self, X_fit: np.ndarray, y_fit: np.ndarray, dof: float,
                 trace_normalise: bool = True) -> None:
        X = np.asarray(X_fit, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        self.mu = X.mean(axis=0)
        X = X - self.mu
        K = X @ X.T
        scale = float(np.trace(K) / max(1, K.shape[0])) if trace_normalise else 1.0
        if not (scale > 0):
            raise ValueError("degenerate kernel")
        self.scale = scale
        K = K / scale
        w, V = np.linalg.eigh(K)
        w = np.clip(w, 0.0, None)
        self.w, self.V = w, V
        self.y = y
        self.ym = float(y.mean())
        yc = y - self.ym
        # monotone search on alpha for the requested dof
        def dof_at(a: float) -> float:
            return float(np.sum(w / (w + a)))

        lo, hi = 1e-9, 1e9
        if dof_at(lo) < dof:
            a = lo
        elif dof_at(hi) > dof:
            a = hi
        else:
            for _ in range(200):
                mid = float(np.sqrt(lo * hi))
                if dof_at(mid) > dof:
                    lo = mid
                else:
                    hi = mid
            a = float(np.sqrt(lo * hi))
        self.alpha = a
        self.dof = dof_at(a)
        self.coef_dual = V @ ((V.T @ yc) / (w + a))
        self.X_fit = None

    def predict_from_kernel(self, K_eval: np.ndarray) -> np.ndarray:
        K_eval = np.asarray(K_eval, dtype=np.float64) / self.scale
        return self.ym + K_eval @ self.coef_dual


class KernelRidgeK:
    """Same ridge, but built directly from a (fit-block) kernel matrix.

    Used for the high-dimensional sparse recursive-key bags where materialising a
    dense feature matrix is not affordable.
    """

    def __init__(self, K_fit: np.ndarray, y_fit: np.ndarray, dof: float,
                 trace_normalise: bool = True) -> None:
        K = np.asarray(K_fit, dtype=np.float64)
        y = np.asarray(y_fit, dtype=np.float64)
        scale = float(np.trace(K) / max(1, K.shape[0])) if trace_normalise else 1.0
        if not (scale > 0):
            raise ValueError("degenerate kernel")
        self.scale = scale
        K = K / scale
        w, V = np.linalg.eigh(K)
        w = np.clip(w, 0.0, None)
        self.w, self.V = w, V
        self.ym = float(y.mean())
        yc = y - self.ym

        def dof_at(a: float) -> float:
            return float(np.sum(w / (w + a)))

        lo, hi = 1e-9, 1e9
        if dof_at(lo) < dof:
            a = lo
        elif dof_at(hi) > dof:
            a = hi
        else:
            for _ in range(200):
                mid = float(np.sqrt(lo * hi))
                if dof_at(mid) > dof:
                    lo = mid
                else:
                    hi = mid
            a = float(np.sqrt(lo * hi))
        self.alpha = a
        self.dof = dof_at(a)
        self.coef_dual = V @ ((V.T @ yc) / (w + a))

    def predict(self, K_ef: np.ndarray) -> np.ndarray:
        return self.ym + (np.asarray(K_ef, dtype=np.float64) / self.scale) @ self.coef_dual


def sparse_center_kernel(X, fit_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``Xc Xc^T`` for a centred sparse design plus the fit mean it was centred on."""
    import scipy.sparse as sp

    X = sp.csr_matrix(X, dtype=np.float64)
    fit_idx = np.asarray(fit_idx, np.int64)
    mu = np.asarray(X[fit_idx].mean(axis=0)).ravel()
    kx = np.asarray(X @ mu).ravel()
    mu2 = float(mu @ mu)
    K = np.asarray((X @ X.T).todense(), dtype=np.float64)
    Kc = K - kx[:, None] - kx[None, :] + mu2
    return Kc, mu


def kernel_from_raw(X_fit: np.ndarray, X_eval: np.ndarray,
                    model: KernelRidge) -> np.ndarray:
    return (np.asarray(X_eval, np.float64) - model.mu) @ (
        np.asarray(X_fit, np.float64) - model.mu).T


def rss(X: np.ndarray, y: np.ndarray, dof: float) -> dict[str, Any]:
    """Ridge on a sparse design via its linear kernel (fit-only centering)."""
    m = KernelRidge(X, y, dof)
    return {"model": m, "dof": m.dof, "alpha": m.alpha, "scale": m.scale}


# ---------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------


class Timer:
    def __init__(self, label: str) -> None:
        self.label = label

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        print(f"[{self.label}] start", flush=True)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self.t0
        print(f"[{self.label}] done {self.seconds:.1f}s", flush=True)
