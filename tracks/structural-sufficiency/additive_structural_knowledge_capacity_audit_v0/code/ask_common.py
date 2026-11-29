"""Shared frozen data, univariate additive bases, kernel/ridge solvers and metrics.

Round: ``additive-structural-knowledge-capacity-audit-v0``.

Read-only with respect to predecessor rounds: the frozen CHECK NORM design, the frozen
TDSS ADD checkpoints and their predictions, the frozen D_fit/D_check split, the frozen
3-fold scaffold grouping and the frozen Q2 thresholds are loaded and verified in
Phase 0 before any new fitting.  Every new fit uses D_fit rows only.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import scipy.sparse as sp

ROUND_ID = "additive-structural-knowledge-capacity-audit-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
FIGURES = ANALYSIS / "figures"
REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
TDSS = SS / "task_dependent_structural_sufficiency_v0"

sys.path.insert(0, str(TDSS / "code"))
import tdss_common as C  # noqa: E402

FROZEN = json.loads((CONFIGS / "frozen.json").read_text())

SPLIT_ROWS = ("fit", "check", "train", "valid", "test")
DROP_P = float(FROZEN["phase_a"]["contribution_dropout_p"])
DROP_LAMBDA = DROP_P / (1.0 - DROP_P)
DF_GRID = tuple(int(v) for v in FROZEN["phase_c"]["df_grid"])
N_INPUT = 1529


# ---------------------------------------------------------------------------
# io helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_default) + "\n")
    return sha256_file(path)


def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return C.U._json_default(o)


def write_csv(path: Path | str, rows: list[dict[str, Any]], fields: Sequence[str] | None = None) -> str:
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return sha256_file(path)
    fields = list(fields) if fields else list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return sha256_file(path)


def git_state() -> dict[str, Any]:
    return C.git_state()


def environment() -> dict[str, Any]:
    import os

    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",
        "torch_threads": int(torch.get_num_threads()),
        "cpu_count": int(os.cpu_count() or 0),
        "gpu_hours": 0.0,
    }


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def rows() -> dict[str, np.ndarray]:
    r = C.rows()
    lip = C.lipo()
    fit = np.asarray(r["fit"], dtype=np.int64)
    chk = np.asarray(r["check"], dtype=np.int64)
    return {"fit": fit, "check": chk,
            "train": np.asarray(lip.rows["train"], dtype=np.int64),
            "valid": np.asarray(lip.rows["valid"], dtype=np.int64),
            "test": np.asarray(lip.rows["test"], dtype=np.int64)}


def y_raw() -> np.ndarray:
    return np.asarray(C.lipo().y, dtype=np.float64)


def folds() -> np.ndarray:
    """Frozen 3-fold scaffold grouping of D_fit (values 0..2)."""
    return np.asarray(C.rows()["fold"], dtype=np.int64)


def scaffolds() -> np.ndarray:
    return np.asarray(C.lipo().scaffold, dtype=str)


_DESIGN: dict[str, np.ndarray] = {}


def design_all() -> tuple[np.ndarray, np.ndarray]:
    """Dense NORM design for all 4200 rows + the two size columns' raw log values."""
    if "norm" not in _DESIGN:
        fit = rows()["fit"]
        X, meta = C.design_check(fit, None)
        _DESIGN["norm"] = np.ascontiguousarray(X.toarray(), dtype=np.float64)
        _DESIGN["norm_meta"] = meta  # type: ignore[assignment]
        _DESIGN["counts"] = np.ascontiguousarray(C.counts().toarray(), dtype=np.float64)
        _DESIGN["n_atoms"] = np.asarray(C.lipo().n_atoms, dtype=np.float64)
        _DESIGN["n_bonds"] = np.asarray(C.lipo().n_bonds, dtype=np.float64)
    return _DESIGN["norm"], _DESIGN["norm_meta"]  # type: ignore[return-value]


def X_norm() -> np.ndarray:
    return design_all()[0]


def X_counts() -> np.ndarray:
    design_all()
    return _DESIGN["counts"]


def n_atoms() -> np.ndarray:
    design_all()
    return _DESIGN["n_atoms"]


def column_labels() -> list[str]:
    return C.column_labels()


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------


def target(kind: str) -> np.ndarray:
    return np.asarray(C.target_vector(kind), dtype=np.float64)


def target_q2_fold(fold_fit_rows: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Q2 target whose threshold and representatives are recomputed on ``fold_fit_rows``."""
    y = y_raw()
    thr = float(np.quantile(y[fold_fit_rows], 0.5))
    hi = y > thr
    reps = np.array([float(y[fold_fit_rows][~hi[fold_fit_rows]].mean()),
                     float(y[fold_fit_rows][hi[fold_fit_rows]].mean())])
    vals = reps[hi.astype(np.int64)]
    return vals, {"q50": thr, "reps": reps.tolist()}


def target_constant(kind: str) -> float:
    """D_fit mean of the target: the constant used by every native skill metric."""
    t = target(kind)
    return float(t[rows()["fit"]].mean())


# ---------------------------------------------------------------------------
# univariate additive bases
# ---------------------------------------------------------------------------


@dataclass
class BasisSpec:
    """Per-input-column univariate basis ``x`` + scaled hinges ``relu(x-t)-relu(-t)``.

    ``knots[j]`` holds the knots of column ``j`` (padded with ``np.nan`` when unused),
    ``scale[j, 0]`` is the linear term scale and ``scale[j, k+1]`` the k-th hinge scale.
    ``keep`` marks basis functions that survive duplicate/zero filtering.
    """

    knots: np.ndarray
    scale: np.ndarray
    keep: np.ndarray
    name: str

    @property
    def n_knots(self) -> int:
        return int(self.knots.shape[1])

    def width(self) -> int:
        return int(self.keep.sum())

    def column_basis(self, X: np.ndarray, j: int) -> tuple[list[str], list[np.ndarray]]:
        """Basis vectors of one input column on the rows of ``X`` (n x 1529)."""
        x = X[:, j]
        out: list[np.ndarray] = []
        tags: list[str] = []
        if self.keep[j, 0]:
            out.append(x * self.scale[j, 0])
            tags.append("linear")
        for k in range(self.n_knots):
            if self.keep[j, k + 1]:
                t = self.knots[j, k]
                out.append((np.maximum(x - t, 0.0) - max(-t, 0.0)) * self.scale[j, k + 1])
                tags.append(f"hinge{k}")
        return tags, out

    def build_chunk(self, X: np.ndarray, j0: int, j1: int) -> np.ndarray:
        """Dense (n_rows x n_basis) block for input columns ``[j0, j1)``."""
        n = X.shape[0]
        K = self.n_knots
        cols: list[np.ndarray] = []
        xs = X[:, j0:j1]
        kept_lin = self.keep[j0:j1, 0]
        lin = xs * self.scale[j0:j1, 0][None, :]
        lin = np.where(kept_lin[None, :], lin, 0.0)
        cols.append(lin)
        for k in range(K):
            t = self.knots[j0:j1, k][None, :]
            h = np.maximum(xs - t, 0.0) - np.where(t > 0, 0.0, t)
            h = h * self.scale[j0:j1, k + 1][None, :]
            h = np.where(self.keep[j0:j1, k + 1][None, :], h, 0.0)
            cols.append(h)
        out = np.empty((n, (j1 - j0) * (K + 1)), dtype=np.float64)
        for k, c in enumerate(cols):
            out[:, k::(K + 1)] = c
        return out

    def build(self, X: np.ndarray, chunk: int = 200) -> np.ndarray:
        parts = [self.build_chunk(X, j0, min(j0 + chunk, X.shape[1]))
                 for j0 in range(0, X.shape[1], chunk)]
        return np.concatenate(parts, axis=1)

    def identities(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_input_columns": int(self.knots.shape[0]),
            "n_knots_max": self.n_knots,
            "width_kept": self.width(),
            "n_linear_kept": int(self.keep[:, 0].sum()),
            "n_hinge_kept": int(self.keep[:, 1:].sum()),
            "n_zero_or_duplicate_dropped": int((~self.keep).sum()),
            "knot_quantiles": None,
        }


def quantile_knots(X_fit: np.ndarray, qs: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Per-column knots at quantiles of the non-zero training values (input only)."""
    p = X_fit.shape[1]
    K = len(qs)
    knots = np.full((p, K), np.nan)
    n_nonzero = np.zeros(p, dtype=np.int64)
    for j in range(p):
        nz = X_fit[:, j][X_fit[:, j] != 0.0]
        n_nonzero[j] = nz.size
        if nz.size == 0:
            continue
        vals = np.quantile(nz, np.asarray(qs, dtype=np.float64))
        knots[j] = vals
    return knots, n_nonzero


def make_basis(X_fit: np.ndarray, qs: Sequence[float] | None, name: str,
               scale_by_rms: bool = True, knots: np.ndarray | None = None,
               rms_mode: str = "support") -> BasisSpec:
    """Build a fixed univariate basis spec from training rows only.

    ``rms_mode='support'`` is the SKC-v0 support-RMS reading: each basis column is
    divided by the RMS of its *non-zero training entries* (contribution amplitude on
    its support).  ``rms_mode='all'`` divides by the RMS over all training rows (the
    SKC-v0 sensitivity reading, which under-penalises rare structures); it is kept only
    for one explicit sensitivity check.
    """
    p = X_fit.shape[1]
    if knots is None:
        assert qs is not None
        knots, _ = quantile_knots(X_fit, qs)
    K = knots.shape[1]
    scale = np.ones((p, K + 1))
    keep = np.zeros((p, K + 1), dtype=bool)
    for j in range(p):
        x = X_fit[:, j]
        vecs: list[np.ndarray] = [x]
        for k in range(K):
            t = knots[j, k]
            if not np.isfinite(t):
                vecs.append(np.zeros_like(x))
                continue
            vecs.append(np.maximum(x - t, 0.0) - max(-t, 0.0))
        # RMS scaling on the training support; zero RMS is dropped
        if rms_mode == "support":
            rms = np.array([float(np.sqrt(np.mean(v[v != 0] ** 2))) if np.any(v != 0) else 0.0
                            for v in vecs])
        elif rms_mode == "all":
            rms = np.array([float(np.sqrt(np.mean(v ** 2))) if v.size else 0.0 for v in vecs])
        else:
            raise ValueError(rms_mode)
        scale[j] = (1.0 / np.where(rms > 0, rms, 1.0)) if scale_by_rms else np.ones_like(rms)
        # duplicate / zero filtering inside the column
        seen: list[np.ndarray] = []
        for k, v in enumerate(vecs):
            if rms[k] <= 0.0:
                continue
            w = v * scale[j, k]
            nw = float(np.sqrt(np.mean(w ** 2)))
            if nw <= 0.0:
                continue
            dup = False
            for u in seen:
                c = float(np.mean(u * w)) / (np.sqrt(np.mean(u ** 2)) * nw)
                if abs(c - 1.0) < 1e-12:
                    dup = True
                    break
            if dup:
                continue
            seen.append(w)
            keep[j, k] = True
    return BasisSpec(knots=knots, scale=scale, keep=keep, name=name)


def frozen_basis(arm: str) -> tuple[BasisSpec, dict[str, Any]]:
    """Recover the trained ADD knots, linear/hinge coefficients and active mask."""
    import torch

    path = REPO / FROZEN["phase_a"]["frozen_add_checkpoints"][arm]["path"]
    d = torch.load(path, map_location="cpu", weights_only=False)
    sd = d["state_dict"]
    a = sd["a"].numpy().astype(np.float64)
    v = sd["v"].numpy().astype(np.float64)
    t = sd["t"].numpy().astype(np.float64)
    active = sd["active"].numpy().astype(np.float64) > 0.5
    bias = float(sd["bias"].numpy().ravel()[0])
    spec = BasisSpec(knots=t, scale=np.ones_like(t), keep=np.ones((t.shape[0], t.shape[1] + 1), dtype=bool),
                     name=f"frozen:{arm}")
    params = {"a": a, "v": v, "t": t, "active": active, "bias": bias,
              "meta": d.get("meta", {}), "path": rel(path),
              "sha256": sha256_file(path)}
    return spec, params


def frozen_block(X: np.ndarray, spec: BasisSpec, active: np.ndarray | None = None,
                 chunk: int = 400) -> np.ndarray:
    """(n_rows, n_input_columns, n_knots+1) frozen-knot basis block."""
    n = X.shape[0]
    K = spec.n_knots + 1
    out = np.zeros((n, X.shape[1], K), dtype=np.float64)
    a = np.ones(X.shape[1]) if active is None else active.astype(np.float64)
    for j0 in range(0, X.shape[1], chunk):
        j1 = min(j0 + chunk, X.shape[1])
        m = j1 - j0
        xs = X[:, j0:j1]
        kk = spec.knots[j0:j1]
        out[:, j0:j1, 0] = xs * a[j0:j1][None, :]
        for k in range(spec.n_knots):
            t = kk[:, k][None, :]
            h = np.maximum(xs - t, 0.0) - np.where(t > 0, 0.0, t)
            out[:, j0:j1, k + 1] = h * a[j0:j1][None, :]
        del m
    return out


def frozen_group_inverse(X_fit: np.ndarray, spec: BasisSpec, active: np.ndarray | None = None,
                         rtol: float = 1e-12) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-input-column Gram inverse ``G_s^-1`` (with rank truncation)."""
    B = frozen_block(X_fit, spec, active)
    m, K = B.shape[1], B.shape[2]
    G = np.einsum("nmk,nml->mkl", B, B)
    Ginv = np.zeros_like(G)
    rank = np.zeros(m, dtype=np.int64)
    cond = np.full(m, np.nan)
    for j in range(m):
        w, V = np.linalg.eigh(G[j])
        wmax = float(w.max())
        pos = w > max(wmax, 1e-300) * rtol
        rank[j] = int(pos.sum())
        if pos.any():
            if pos.sum() < K:
                cond[j] = np.inf
            else:
                cond[j] = float(w.max() / w.min())
            Ginv[j] = (V[:, pos] / w[pos][None, :]) @ V[:, pos].T
    info = {"n_groups": int(m), "basis_per_group": int(K),
            "group_ranks": rank.tolist(), "group_gram_condition": cond.tolist(),
            "n_singular_groups": int((rank < K).sum()),
            "gram_condition_quantiles": np.quantile(cond[np.isfinite(cond)], [0.5, 0.9, 0.99, 1.0]).tolist()
            if np.isfinite(cond).any() else None}
    return Ginv, info


def frozen_kernel(B: np.ndarray, Ginv: np.ndarray, chunk: int = 400) -> np.ndarray:
    """Projection-kernel Gram ``K_Q = B G^-1 B^T`` of the frozen additive design."""
    n = B.shape[0]
    K = np.zeros((n, n), dtype=np.float64)
    for j0 in range(0, B.shape[1], chunk):
        j1 = min(j0 + chunk, B.shape[1])
        Qc = np.einsum("nmk,mkl->nml", B[:, j0:j1], Ginv[j0:j1])
        K += Qc.reshape(n, -1) @ B[:, j0:j1].reshape(n, -1).T
    return K


def frozen_predict(B_train: np.ndarray, B_eval: np.ndarray, Ginv: np.ndarray,
                   alpha: np.ndarray, intercept: float, chunk: int = 400) -> np.ndarray:
    """``intercept + K_Q(eval, train) alpha`` for the frozen additive design."""
    out = np.full(B_eval.shape[0], intercept, dtype=np.float64)
    for j0 in range(0, B_train.shape[1], chunk):
        j1 = min(j0 + chunk, B_train.shape[1])
        Btr = B_train[:, j0:j1]
        c = np.einsum("nmk,n->mk", Btr, alpha)
        c = np.einsum("mkl,ml->mk", Ginv[j0:j1], c)
        out += np.einsum("nmk,mk->n", B_eval[:, j0:j1] - Btr.mean(axis=0), c)
    return out


# ---------------------------------------------------------------------------
# kernels / ridge
# ---------------------------------------------------------------------------


def center_kernel(K: np.ndarray) -> np.ndarray:
    return K - K.mean(axis=1, keepdims=True) - K.mean(axis=0, keepdims=True) + K.mean()


def eig_desc(K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, V = np.linalg.eigh(K)
    return w[::-1].copy(), V[:, ::-1].copy()


def lambda_for_df(eig: np.ndarray, df_target: float) -> float | None:
    """Bisection on ``lambda`` for ``sum_i e_i/(e_i+lambda) = df``; None if infeasible."""
    e = np.maximum(eig, 0.0)
    e = e[e > e.max() * 1e-14] if e.size and e.max() > 0 else e
    if e.size == 0:
        return None
    if df_target >= e.size + 1e-9:
        return None
    lo, hi = 0.0, 1.0
    while float(np.sum(e / (e + hi))) > df_target:
        hi *= 10.0
        if hi > 1e15 * max(e.max(), 1.0):
            return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        d = float(np.sum(e / (e + mid)))
        if d > df_target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(hi, 1e-30):
            break
    return 0.5 * (lo + hi)


def df_of(eig: np.ndarray, lam: float) -> float:
    e = np.maximum(eig, 0.0)
    return float(np.sum(e / (e + lam)))


def solve_alpha(Kc: np.ndarray, y: np.ndarray, lam: float,
                eig: tuple[np.ndarray, np.ndarray] | None = None,
                rtol: float = 1e-10) -> dict[str, Any]:
    """Ridge/pseudo-inverse solve on a centred kernel with unpenalised intercept."""
    n = y.size
    ym = float(y.mean())
    yc = y - ym
    w, V = eig if eig is not None else eig_desc(Kc)
    if lam <= 0.0:
        keep = w > max(w[0], 0.0) * rtol if w.size and w[0] > 0 else np.zeros(w.size, dtype=bool)
        alpha = V[:, keep] @ ((V[:, keep].T @ yc) / w[keep]) if keep.any() else np.zeros(n)
        used = int(keep.sum())
    else:
        alpha = V @ ((V.T @ yc) / (w + lam))
        used = int(np.sum(w > 0))
    # enforce the centred-solution constraint exactly (K_c 1 = 0, so this does not
    # change any fitted value but keeps out-of-sample prediction identities exact)
    alpha = alpha - alpha.mean()
    return {"alpha": alpha, "intercept": ym, "rank_used": used,
            "df": df_of(w, lam) if lam > 0 else float(used)}


def predict_from_chunks(spec: BasisSpec, train_rows: np.ndarray, eval_rows: np.ndarray,
                        alpha: np.ndarray, intercept: float, X: np.ndarray,
                        chunk: int = 200) -> np.ndarray:
    """``intercept + (k(x,.) - mean_train k)^T alpha`` for the centred-kernel solution.

    ``alpha`` comes from a solve on the *centred* training kernel, so the training
    column means of the chunk kernel must be removed.  Because ``1^T alpha = 0`` the
    correction is a constant per training column and the removal is exact.
    """
    out = np.full(eval_rows.size, intercept, dtype=np.float64)
    Xtr = X[train_rows]
    Xev = X[eval_rows]
    for j0 in range(0, X.shape[1], chunk):
        j1 = min(j0 + chunk, X.shape[1])
        Btr = spec.build_chunk(Xtr, j0, j1)
        Bev = spec.build_chunk(Xev, j0, j1)
        c = Btr.T @ alpha
        out += (Bev - Btr.mean(axis=0)) @ c
    return out


def kernel_chunks(spec: BasisSpec, rows_a: np.ndarray, rows_b: np.ndarray | None = None,
                  X: np.ndarray | None = None, chunk: int = 200,
                  normalize_trace: bool = False) -> np.ndarray:
    X = X_norm() if X is None else X
    A = X[rows_a]
    B = A if rows_b is None else X[rows_b]
    K = np.zeros((A.shape[0], B.shape[0]), dtype=np.float64)
    for j0 in range(0, X.shape[1], chunk):
        j1 = min(j0 + chunk, X.shape[1])
        Ba = spec.build_chunk(A, j0, j1)
        K += Ba @ (Ba if rows_b is None else spec.build_chunk(B, j0, j1)).T
    if normalize_trace:
        tr = float(np.trace(center_kernel(K)))
        K = K / tr
    return K


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def skill(mse: float, const: float, y: np.ndarray) -> float:
    base = float(np.mean((y - const) ** 2))
    return float(1.0 - mse / base) if base > 0 else float("nan")


def point_metrics(y: np.ndarray, p: np.ndarray, const: float) -> dict[str, float]:
    e = p - y
    mse = float(np.mean(e ** 2))
    out = {
        "n": int(y.size),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(e))),
        "bias": float(np.mean(e)),
        "skill": skill(mse, const, y),
        "pred_mean": float(np.mean(p)),
        "pred_std": float(np.std(p)),
        "label_mean": float(np.mean(y)),
        "label_std": float(np.std(y)),
        "pearson": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"),
        "spearman": C.spearman(y, p),
        "pairwise_concordance": C.pairwise_concordance(y, p),
    }
    return out


def full_metrics(y: np.ndarray, p: np.ndarray, const: float) -> dict[str, float]:
    out = point_metrics(y, p, const)
    out.update(C.auc_bundle(y, p))
    out.update(C.q4_bin_metrics(y, p))
    if out["pred_std"] > 0:
        out["pred_std_over_target_std"] = float(np.std(p) / np.std(y)) if np.std(y) > 0 else float("nan")
    return out


def pair_direction_metrics(rows_sel: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, Any]:
    tab = C.pair_table(rows_sel)
    out: dict[str, Any] = {"n_pairs": int(tab["i"].size)}
    same_q4 = tab["category"] == 2
    for name, p in preds.items():
        st = C.pair_stats_for(p, tab)
        rec: dict[str, Any] = {"same_q4_direction": float(st["correct"][same_q4].mean()) if same_q4.any() else None,
                              "same_q4_n": int(same_q4.sum()),
                              "delta_groups": {}}
        for g, lab in enumerate(C.DELTA_LABELS):
            m = tab["delta_group"] == g
            if not m.any() or g == 0:
                continue
            rec["delta_groups"][lab] = {
                "n_pairs": int(m.sum()),
                "direction": float(st["correct"][m].mean()),
                "amplitude_ratio": float(np.sum(st["abs_dp"][m]) / np.sum(st["abs_dy"][m])),
                "mae_delta": float(np.mean(st["abs_err"][m])),
                "mean_abs_dy": float(np.mean(st["abs_dy"][m])),
            }
        out[name] = rec
    return out


# ---------------------------------------------------------------------------
# paired scaffold bootstrap
# ---------------------------------------------------------------------------


def bootstrap_draws(split: str, n_boot: int = 1000, seed: int = SEED) -> dict[str, Any]:
    rows_sel = rows()[split]
    W, inv = C.bootstrap_weights(rows_sel, n_boot=n_boot, seed=seed)
    return {"rows": rows_sel, "W": W, "inv": inv}


def boot_weighted_mse(y: np.ndarray, p: np.ndarray, W: np.ndarray, inv: np.ndarray,
                      const: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-draw MSE, base MSE (constant predictor), skill for one model."""
    e2 = (p - y) ** 2
    b2 = (const - y) ** 2
    Wr = W[:, inv]
    num = (Wr * e2[None, :]).sum(1)
    den = Wr.sum(1)
    base_num = (Wr * b2[None, :]).sum(1)
    return num / den, base_num / den, 1.0 - (num / den) / (base_num / den)


def ci(draws: np.ndarray) -> list[float]:
    d = draws[np.isfinite(draws)]
    if d.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
