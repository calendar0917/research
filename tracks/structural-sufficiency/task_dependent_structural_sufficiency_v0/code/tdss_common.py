"""Shared frozen assets, target quantisation, metrics and bootstrap for TDSS-v0.

Round: ``task-dependent-structural-sufficiency-v0``.

Everything here is read-only with respect to predecessor rounds.  The frozen CHECK
design, the frozen checkpoints and the frozen predictions are loaded from the SKR-v1 /
USK-v0 directories and verified in Phase 0 before use.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

ROUND_ID = "task-dependent-structural-sufficiency-v0"
SEED = 0
SPLITS = ("train", "valid", "test")
EVAL_SPLITS = ("fit", "check", "train", "valid", "test")

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
FIGURES = ANALYSIS / "figures"
REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
USK = SS / "understandable_structural_knowledge_v0"
SKR = SS / "structural_knowledge_validity_representation_v1"
SKC = SS / "structural_knowledge_composition_v0"
SRSR = SS / "structural_representation_sufficiency_reconstruction_v0"

sys.path.insert(0, str(USK / "code"))
sys.path.insert(0, str(SKR / "code"))
import usk_common as U  # noqa: E402
import usk_models as UM  # noqa: E402
import skr_common as SK  # noqa: E402

FROZEN = json.loads((CONFIGS / "frozen.json").read_text())
Q25 = float(FROZEN["target_quantisation"]["q25"])
Q50 = float(FROZEN["target_quantisation"]["q50"])
Q75 = float(FROZEN["target_quantisation"]["q75"])
Q = np.array([Q25, Q50, Q75], dtype=np.float64)
REPS_Q2 = np.array(FROZEN["target_quantisation"]["representatives"]["Q2"], dtype=np.float64)
REPS_Q4 = np.array(FROZEN["target_quantisation"]["representatives"]["Q4"], dtype=np.float64)
DELTA_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]
DELTA_LABELS = ["d=0", "(0,0.25]", "(0.25,0.5]", "(0.5,1]", "(1,2]", ">2"]
CATEGORY_LABELS = ["cross_Q2", "same_Q2_diff_Q4", "same_Q4"]

def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    return sha256_file(path)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return U._json_default(o)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def git_state() -> dict[str, Any]:
    return U.git_state()


def environment() -> dict[str, Any]:
    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": int(torch.get_num_threads()),
        "cpu_count": int(__import__("os").cpu_count() or 0),
        "device": "cpu",
    }


# ---------------------------------------------------------------------------
# data / splits
# ---------------------------------------------------------------------------

_LIPO = None
_CHECK = None


def lipo():
    global _LIPO
    if _LIPO is None:
        _LIPO = U.Lipo()
    return _LIPO


def internal() -> dict[str, np.ndarray]:
    return dict(np.load(USK / "data" / "internal_splits.npz"))


_I = None


def rows() -> dict[str, np.ndarray]:
    global _I
    if _I is None:
        z = internal()
        lip = lipo()
        _I = dict(lip.rows)
        _I["fit"] = np.asarray(z["lipo_fit"], dtype=np.int64)
        _I["check"] = np.asarray(z["lipo_check"], dtype=np.int64)
        _I["fold"] = np.asarray(z["lipo_fold"], dtype=np.int8)
    return _I


def check_data():
    global _CHECK
    if _CHECK is None:
        _CHECK = SK.data("lipo", "check")
    return _CHECK


def design_check(fit_rows: np.ndarray | None = None, rows_sel: np.ndarray | None = None):
    d = check_data()
    fit = rows()["fit"] if fit_rows is None else np.asarray(fit_rows, dtype=np.int64)
    X, meta = d.design("NORM", fit, rows_sel)
    return X, meta


def counts() -> sp.csr_matrix:
    d = check_data()
    return sp.hstack([d.C, d.F], format="csr").astype(np.float64)


def struct_keys() -> list[str]:
    d = check_data()
    return [str(k) for k in d.keys]


def struct_family() -> np.ndarray:
    return np.asarray(check_data().family, dtype=object)


def struct_granularity() -> np.ndarray:
    return np.asarray(check_data().granularity, dtype=object)


def target_bins() -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(lipo().y, dtype=np.float64)
    b2 = (y > Q50).astype(np.int8)
    b4 = np.searchsorted(Q, y, side="left").astype(np.int8)
    return b2, b4


def target_vector(kind: str) -> np.ndarray:
    assert kind in ("CONT", "Q2", "Q4")
    y = np.asarray(lipo().y, dtype=np.float64)
    if kind == "CONT":
        return y.copy()
    b2, b4 = target_bins()
    if kind == "Q2":
        return REPS_Q2[b2]
    return REPS_Q4[b4]


def target_standard(kind: str) -> dict[str, Any]:
    t = target_vector(kind)
    fit = rows()["fit"]
    mu = float(t[fit].mean())
    sd = float(t[fit].std())
    return {"kind": kind, "values": t, "mean": mu, "std": sd,
            "z": ((t - mu) / sd).astype(np.float64)}


# ---------------------------------------------------------------------------
# frozen predictions
# ---------------------------------------------------------------------------


def _scatter_frozen(path: Path, pred_key: str, row_key: str) -> np.ndarray:
    z = np.load(path)
    pred = np.asarray(z[pred_key], dtype=np.float64).ravel()
    r = np.asarray(z[row_key], dtype=np.int64).ravel()
    out = np.full(lipo().n, np.nan, dtype=np.float64)
    out[r] = pred
    if np.isnan(out).any():
        raise ValueError(f"frozen prediction does not cover all rows: {path}")
    return out


def frozen_predictions() -> dict[str, dict[str, Any]]:
    """Model -> coverage array (length 4200) + evidence/scope metadata.

    MAIN models were fitted on official Train, so their D_check values are in-sample.
    CHECK models were fitted on D_fit only, so D_check is held out and Valid is a
    selection split.
    """
    out: dict[str, dict[str, Any]] = {}

    def add(name: str, pred: np.ndarray, scope: str, fit_rows: str, evidence: dict[str, str],
            source: str, checkpoint: str | None = None) -> None:
        out[name] = {"pred": pred, "scope": scope, "fit_rows": fit_rows,
                     "evidence": evidence, "source": source, "checkpoint": checkpoint,
                     "parameters": _recount_checkpoint(checkpoint) if checkpoint else None}

    cadd = SKR / "runs/lipo/check/ADD-NORM"
    cmlp = SKR / "runs/lipo/check/MLP-NORM"
    xgb = SKR / "runs/lipo/check/XGB-NORM"
    madd = SKR / "runs/lipo/main/ADD-NORM"
    mmlp = SKR / "runs/lipo/main/MLP-NORM"
    add("CHECK:ADD-NORM", _scatter_frozen(cadd / "ADD-NORM_predictions.npz", "pred_all", "rows_all"),
        "CHECK", "D_fit", {"check": "HELD_OUT_MOLECULE", "valid": "VALID_SELECTED",
                           "test": "EXPOSED_DEVELOPMENT_TEST"}, rel(cadd),
        cadd / "ADD-NORM.pt")
    add("CHECK:MLP-NORM", _scatter_frozen(cmlp / "MLP-NORM_predictions.npz", "pred_all", "rows_all"),
        "CHECK", "D_fit", {"check": "HELD_OUT_MOLECULE", "valid": "VALID_SELECTED",
                           "test": "EXPOSED_DEVELOPMENT_TEST"}, rel(cmlp),
        cmlp / "MLP-NORM.pt")
    add("CHECK:XGB-NORM", _scatter_frozen(xgb / "XGB-NORM_predictions.npz", "pred_all", "rows_all"),
        "CHECK", "D_fit", {"check": "HELD_OUT_MOLECULE", "valid": "VALID_SELECTED",
                           "test": "EXPOSED_DEVELOPMENT_TEST"}, rel(xgb))
    add("MAIN:ADD-NORM", _scatter_frozen(madd / "ADD-NORM_predictions.npz", "pred_all", "rows_all"),
        "MAIN", "official Train", {"check": "IN_SAMPLE_FIT", "valid": "VALID_SELECTED",
                                   "test": "EXPOSED_DEVELOPMENT_TEST"}, rel(madd),
        madd / "ADD-NORM.pt")
    add("MAIN:MLP-NORM", _scatter_frozen(mmlp / "MLP-NORM_predictions.npz", "pred_all", "rows_all"),
        "MAIN", "official Train", {"check": "IN_SAMPLE_FIT", "valid": "VALID_SELECTED",
                                   "test": "EXPOSED_DEVELOPMENT_TEST"}, rel(mmlp),
        mmlp / "MLP-NORM.pt")
    g = np.load(USK / "runs/models/L-GINE_predictions.npz")
    gp = np.full(lipo().n, np.nan)
    for s in SPLITS:
        gp[np.asarray(g[f"rows_{s}"], dtype=np.int64)] = np.asarray(g[f"pred_{s}"], dtype=np.float64)
    if np.isnan(gp).any():
        raise ValueError("L-GINE predictions do not cover all rows")
    add("MAIN:L-GINE", gp, "MAIN", "official Train",
        {"check": "IN_SAMPLE_FIT", "valid": "VALID_SELECTED", "test": "EXPOSED_DEVELOPMENT_TEST"},
        "understandable_structural_knowledge_v0/runs/models/L-GINE",
        USK / "runs/models/L-GINE.pt")
    xg = np.load(USK / "runs/models/L-XGB_predictions.npz")
    xp = np.full(lipo().n, np.nan)
    for s in SPLITS:
        xp[np.asarray(xg[f"rows_{s}"], dtype=np.int64)] = np.asarray(xg[f"pred_{s}"], dtype=np.float64)
    add("MAIN:L-XGB", xp, "MAIN", "official Train",
        {"check": "IN_SAMPLE_FIT", "valid": "VALID_SELECTED", "test": "EXPOSED_DEVELOPMENT_TEST"},
        "understandable_structural_knowledge_v0/runs/models/L-XGB")
    return out


def _recount_checkpoint(path: Path | str) -> int | None:
    try:
        import torch

        if str(path).endswith(".json"):
            return None
        d = torch.load(path, map_location="cpu", weights_only=False)
        sd = d.get("state_dict", d)
        return int(sum(v.numel() for v in sd.values()))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# point metrics
# ---------------------------------------------------------------------------


def spearman(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import spearmanr

    v = spearmanr(y, p).statistic
    return float(v) if np.isfinite(v) else float("nan")


def kendall_tau_b(y: np.ndarray, p: np.ndarray) -> float:
    from scipy.stats import kendalltau

    v = kendalltau(y, p, variant="b").statistic
    return float(v) if np.isfinite(v) else float("nan")


def pairwise_concordance(y: np.ndarray, p: np.ndarray) -> float:
    """Direction accuracy over all pairs; ties in prediction score 0.5."""
    dy = y[:, None] - y[None, :]
    dp = p[:, None] - p[None, :]
    iu = np.triu_indices(y.size, k=1)
    d = dy[iu]
    q = dp[iu]
    nz = d != 0
    s = np.sign(q[nz])
    t = np.sign(d[nz])
    return float(np.mean(np.where(s == t, 1.0, np.where(s == 0, 0.5, 0.0)))) if nz.any() else float("nan")


def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    e = p - y
    return {
        "n": int(y.size),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(np.abs(e))),
        "bias": float(np.mean(e)),
        "pred_std": float(np.std(p)),
        "label_std": float(np.std(y)),
        "pred_mean": float(np.mean(p)),
        "label_mean": float(np.mean(y)),
        "spearman": spearman(y, p),
        "kendall_tau_b": kendall_tau_b(y, p),
        "pairwise_concordance": pairwise_concordance(y, p),
    }


def binary_auc(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    pos = (y > threshold).astype(np.int8)
    if pos.min() == pos.max():
        return {"roc_auc": float("nan"), "average_precision": float("nan"),
                "n_pos": int(pos.sum()), "n_neg": int((1 - pos).sum())}
    return {"roc_auc": float(roc_auc_score(pos, p)),
            "average_precision": float(average_precision_score(pos, p)),
            "n_pos": int(pos.sum()), "n_neg": int((1 - pos).sum())}


def auc_bundle(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    vals = []
    for name, t in (("q25", Q25), ("q50", Q50), ("q75", Q75)):
        m = binary_auc(y, p, t)
        for k, v in m.items():
            out[f"auc_{name}_{k}"] = v
        vals.append(m["roc_auc"])
    out["auc_macro"] = float(np.nanmean(vals))
    out["auc_min"] = float(np.nanmin(vals))
    return out


def q4_bin_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    b = np.searchsorted(Q, y, side="left")
    out = {}
    for k in range(4):
        m = b == k
        if not m.any():
            out[f"q4b{k}_n"] = 0
            continue
        e = p[m] - y[m]
        out[f"q4b{k}_n"] = int(m.sum())
        out[f"q4b{k}_bias"] = float(np.mean(e))
        out[f"q4b{k}_rmse"] = float(np.sqrt(np.mean(e ** 2)))
        out[f"q4b{k}_resid_var"] = float(np.var(e))
        out[f"q4b{k}_label_mean"] = float(np.mean(y[m]))
    return out


def point_bundle(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    out = reg_metrics(y, p)
    out.update(auc_bundle(y, p))
    out.update(q4_bin_metrics(y, p))
    return out


# ---------------------------------------------------------------------------
# weighted (cluster bootstrap) metrics
# ---------------------------------------------------------------------------


def scaffold_labels(rows_sel: np.ndarray) -> np.ndarray:
    sc = np.asarray(lipo().scaffold, dtype=object)
    return sc[np.asarray(rows_sel, dtype=np.int64)]


def cluster_index(rows_sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = scaffold_labels(rows_sel)
    codes, inv = np.unique(lab, return_inverse=True)
    return codes, inv.astype(np.int64)


def bootstrap_weights(rows_sel: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial cluster counts, shape (n_boot, n_clusters)."""
    codes, inv = cluster_index(rows_sel)
    rng = np.random.default_rng(seed)
    k = codes.size
    W = rng.multinomial(rows_sel.size, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
    return W, inv


def weighted_rank(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ws = w[order]
    # mid-rank of each molecule in the weighted population
    cw = np.cumsum(ws) - 0.5 * ws
    rank_sorted = np.empty_like(cw)
    # average ranks within ties
    uniq, start = np.unique(xs, return_index=True)
    end = np.r_[start[1:], xs.size]
    for u, s, e in zip(uniq, start, end):
        rank_sorted[s:e] = cw[s:e].mean() if e > s else cw[s]
    out = np.empty_like(rank_sorted)
    out[order] = rank_sorted
    return out


def weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    sw = w.sum()
    mx = np.sum(w * x) / sw
    my = np.sum(w * y) / sw
    cov = np.sum(w * (x - mx) * (y - my))
    vx = np.sum(w * (x - mx) ** 2)
    vy = np.sum(w * (y - my) ** 2)
    if vx <= 0 or vy <= 0:
        return float("nan")
    return float(cov / np.sqrt(vx * vy))


def weighted_spearman(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return weighted_pearson(weighted_rank(y, w), weighted_rank(p, w), w)


def weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray, threshold: float) -> float:
    pos = (y > threshold).astype(bool)
    if pos.all() or (~pos).all():
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ws = w[order].astype(np.float64)
    pos_s = pos[order]
    # cumulative negative weight before each position, ties averaged
    wneg = np.where(~pos_s, ws, 0.0)
    cum = np.cumsum(wneg)
    # for each positive, negatives before it; subtract half of negative weight at same score
    total_neg = wneg.sum()
    contrib = 0.0
    i = 0
    n = ps.size
    # iterate tie blocks
    starts = np.r_[0, np.nonzero(np.diff(ps) != 0)[0] + 1]
    ends = np.r_[starts[1:], n]
    neg_before = 0.0
    for s, e in zip(starts, ends):
        wn = wneg[s:e].sum()
        wp = ws[s:e][pos_s[s:e]].sum()
        contrib += wp * (neg_before + 0.5 * wn)
        neg_before += wn
    denom = pos.astype(float).dot(w) * total_neg
    return float(contrib / denom) if denom > 0 else float("nan")


def weighted_rmse(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.sum(w * (p - y) ** 2) / np.sum(w)))


def weighted_mse(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def weighted_mae(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * np.abs(p - y)) / np.sum(w))


# ---------------------------------------------------------------------------
# pair tables and pair-level bootstrap
# ---------------------------------------------------------------------------


def pair_table(rows_sel: np.ndarray) -> dict[str, np.ndarray]:
    rows_sel = np.asarray(rows_sel, dtype=np.int64)
    y = np.asarray(lipo().y, dtype=np.float64)[rows_sel]
    b2, b4 = target_bins()
    b2 = b2[rows_sel]
    b4 = b4[rows_sel]
    n = rows_sel.size
    i, j = np.triu_indices(n, k=1)
    dy = y[i] - y[j]
    ady = np.abs(dy)
    g = (np.searchsorted([0.25, 0.5, 1.0, 2.0], ady, side="left") + 1).astype(np.int8)
    g[ady == 0] = 0
    cross2 = b2[i] != b2[j]
    same2 = b2[i] == b2[j]
    cat = np.full(i.size, -1, dtype=np.int8)
    cat[same2 & (b4[i] != b4[j])] = 1
    cat[same2 & (b4[i] == b4[j])] = 2
    cat[cross2] = 0
    return {"rows": rows_sel, "i": i.astype(np.int32), "j": j.astype(np.int32),
            "y": y, "dy": dy, "ady": ady, "delta_group": g, "category": cat}


def pair_stats_for(pred: np.ndarray, table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    p = np.asarray(pred, dtype=np.float64)[table["rows"]]
    dp = p[table["i"]] - p[table["j"]]
    dy = table["dy"]
    ady = table["ady"]
    s = np.sign(dp)
    t = np.sign(dy)
    correct = np.where(s == t, 1.0, np.where(s == 0, 0.5, 0.0))
    return {"correct": correct, "abs_dp": np.abs(dp), "abs_dy": ady,
            "abs_err": np.abs(dp - dy), "sq_err": (dp - dy) ** 2, "signed_err": dp - dy}


def cluster_pair_sums(table: dict[str, np.ndarray], vals: dict[str, np.ndarray],
                      inv: np.ndarray, k: int, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Aggregate ordered-pair statistics by cluster pair."""
    ii = inv[table["i"][mask]]
    jj = inv[table["j"][mask]]
    out = {}
    fwd = ii.astype(np.int64) * k + jj
    bwd = jj.astype(np.int64) * k + ii
    for key, v in vals.items():
        vv = v[mask].astype(np.float64)
        S = (np.bincount(fwd, weights=vv, minlength=k * k)
             + np.bincount(bwd, weights=vv, minlength=k * k)).reshape(k, k)
        out[key] = S
    one = np.ones(ii.size, dtype=np.float64)
    N = (np.bincount(fwd, weights=one, minlength=k * k)
         + np.bincount(bwd, weights=one, minlength=k * k)).reshape(k, k)
    out["__N__"] = N
    return out


def weighted_pair_stat(S: np.ndarray, N: np.ndarray, W: np.ndarray) -> np.ndarray:
    """w^T S w / w^T N w for each bootstrap row."""
    sw = W @ S
    nw = W @ N
    num = np.einsum("bk,bk->b", sw, W)
    den = np.einsum("bk,bk->b", nw, W)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def cluster_pair_bootstrap(table: dict[str, np.ndarray], preds: dict[str, np.ndarray],
                           W: np.ndarray, inv: np.ndarray) -> dict[str, Any]:
    """Per-group, per-model, per-statistic point values and 95% percentile CIs."""
    k = W.shape[1]
    out: dict[str, Any] = {"delta_groups": {}, "categories": {}}
    stats = ["correct", "abs_err", "sq_err", "abs_dp", "abs_dy"]
    for gname, gcode in zip(DELTA_LABELS, range(6)):
        gm = table["delta_group"] == gcode
        if gm.sum() == 0:
            out["delta_groups"][gname] = {"n_pairs": 0}
            continue
        rec: dict[str, Any] = {
            "n_pairs": int(gm.sum()),
            "n_molecules": int(np.unique(np.r_[table["i"][gm], table["j"][gm]]).size),
            "mean_abs_dy": float(table["ady"][gm].mean()),
            "models": {},
        }
        for model, pred in preds.items():
            vals = pair_stats_for(pred, table)
            sums = cluster_pair_sums(table, {s_: vals[s_] for s_ in stats}, inv, k, gm)
            N = sums.pop("__N__")
            mrec: dict[str, Any] = {}
            for s_ in stats:
                if s_ == "correct" and gname == "d=0":
                    continue
                pt = _weighted_pair_point(sums[s_], N)
                boot = weighted_pair_stat(sums[s_], N, W)
                mrec[s_] = {"point": pt,
                            "ci95": [float(np.nanpercentile(boot, 2.5)),
                                     float(np.nanpercentile(boot, 97.5))]}
            if gname != "d=0":
                mrec["amplitude_ratio"] = {"point": mrec["abs_dp"]["point"] / mrec["abs_dy"]["point"],
                                           "ci95": [float(np.nanpercentile(weighted_pair_stat(sums["abs_dp"], N, W)
                                                                           / weighted_pair_stat(sums["abs_dy"], N, W), 2.5)),
                                                    float(np.nanpercentile(weighted_pair_stat(sums["abs_dp"], N, W)
                                                                           / weighted_pair_stat(sums["abs_dy"], N, W), 97.5))]}
            rec["models"][model] = mrec
        out["delta_groups"][gname] = rec
    for cname, ccode in zip(CATEGORY_LABELS, range(3)):
        cm = table["category"] == ccode
        if cm.sum() == 0:
            out["categories"][cname] = {"n_pairs": 0}
            continue
        rec = {"n_pairs": int(cm.sum()),
               "n_molecules": int(np.unique(np.r_[table["i"][cm], table["j"][cm]]).size),
               "models": {}}
        for model, pred in preds.items():
            vals = pair_stats_for(pred, table)
            sums = cluster_pair_sums(table, {s_: vals[s_] for s_ in ["correct", "abs_err", "sq_err",
                                                                     "abs_dp", "abs_dy"]}, inv, k, cm)
            N = sums.pop("__N__")
            mrec = {}
            for s_ in ["correct", "abs_err", "sq_err", "abs_dp", "abs_dy"]:
                boot = weighted_pair_stat(sums[s_], N, W)
                mrec[s_] = {"point": _weighted_pair_point(sums[s_], N),
                            "ci95": [float(np.nanpercentile(boot, 2.5)),
                                     float(np.nanpercentile(boot, 97.5))]}
            rec["models"][model] = mrec
        out["categories"][cname] = rec
    return out


def _weighted_pair_point(S: np.ndarray, N: np.ndarray) -> float:
    den = N.sum()
    return float(S.sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# local structural pairs
# ---------------------------------------------------------------------------


def nn_pairs(rows_sel: np.ndarray, X_struct: np.ndarray, max_pairs: int | None = None) -> dict[str, Any]:
    """Deterministic greedy count-neighbour pairs within a molecule set."""
    rows_sel = np.asarray(rows_sel, dtype=np.int64)
    lip = lipo()
    n_atoms = np.asarray(lip.n_atoms, dtype=np.int64)
    mol_id = np.asarray(lip.mol_id, dtype=object)
    X = np.asarray(X_struct, dtype=np.float32)
    cand: list[tuple[float, str, int, int]] = []
    for N in np.unique(n_atoms[rows_sel]):
        members = rows_sel[n_atoms[rows_sel] == N]
        if members.size < 2:
            continue
        sub = X[members]
        # squared Euclidean distance via Gram; stable
        d2 = (sub ** 2).sum(1)[:, None] + (sub ** 2).sum(1)[None, :] - 2.0 * (sub @ sub.T)
        d2 = np.maximum(d2, 0.0)
        for a in range(members.size):
            for b in range(a + 1, members.size):
                ia, ib = int(members[a]), int(members[b])
                if mol_id[ia] == mol_id[ib]:
                    continue
                h = hashlib.sha256(f"{min(ia, ib)}:{max(ia, ib)}".encode()).hexdigest()
                cand.append((float(np.sqrt(d2[a, b])), h, ia, ib))
    cand.sort(key=lambda z: (z[0], z[1], z[2], z[3]))
    used: set[int] = set()
    sel = []
    for dist, h, ia, ib in cand:
        if ia in used or ib in used:
            continue
        used.add(ia); used.add(ib)
        sel.append({"i": ia, "j": ib, "distance": dist, "hash": h,
                    "abs_dy": float(abs(lip.y[ia] - lip.y[ib])),
                    "dy": float(lip.y[ia] - lip.y[ib])})
        if max_pairs is not None and len(sel) >= max_pairs:
            break
    d = np.array([s["distance"] for s in sel], dtype=np.float64)
    dy = np.array([s["dy"] for s in sel], dtype=np.float64)
    return {"pairs": sel, "n_pairs": len(sel),
            "n_molecules": len(used),
            "distance": {"min": float(d.min()) if d.size else None,
                         "q25": float(np.quantile(d, 0.25)) if d.size else None,
                         "median": float(np.median(d)) if d.size else None,
                         "q75": float(np.quantile(d, 0.75)) if d.size else None,
                         "max": float(d.max()) if d.size else None},
            "abs_dy": {"min": float(np.abs(dy).min()) if dy.size else None,
                       "median": float(np.median(np.abs(dy))) if dy.size else None,
                       "max": float(np.abs(dy).max()) if dy.size else None}}


def mmp_pairs(pool: str, within: np.ndarray) -> dict[str, Any]:
    p = SKR / "data" / f"pairs_lipo_{pool}.npz"
    z = np.load(p, allow_pickle=True)
    sel = np.asarray(within, dtype=np.int64)
    keep = np.isin(z["a_g"], sel) & np.isin(z["b_g"], sel) & z["a_ok"] & z["b_ok"]
    out = []
    for k in np.nonzero(keep)[0]:
        out.append({"i": int(z["a_g"][k]), "j": int(z["b_g"][k]),
                    "core": str(z["core"][k]), "core_heavy": int(z["core_heavy"][k]),
                    "a_frag": str(z["a_frag"][k]), "b_frag": str(z["b_frag"][k]),
                    "a_frag_heavy": int(z["a_frag_heavy"][k]),
                    "b_frag_heavy": int(z["b_frag_heavy"][k]),
                    "dy": float(lipo().y[z["a_g"][k]] - lipo().y[z["b_g"][k]])})
    return {"pairs": out, "n_pairs": len(out),
            "n_molecules": int(len(set([x["i"] for x in out] + [x["j"] for x in out])))}


def compare_pairset(pairs: list[dict[str, Any]], preds: dict[str, np.ndarray],
                    y: np.ndarray) -> dict[str, Any]:
    i = np.array([p["i"] for p in pairs], dtype=np.int64)
    j = np.array([p["j"] for p in pairs], dtype=np.int64)
    dy = y[i] - y[j]
    out = {"n_pairs": int(i.size), "delta": {},
           "mean_abs_dy": float(np.mean(np.abs(dy))) if i.size else None}
    for m, p in preds.items():
        dp = p[i] - p[j]
        s = np.sign(dp); t = np.sign(dy)
        correct = np.where(s == t, 1.0, np.where(s == 0, 0.5, 0.0))
        out["delta"][m] = {
            "direction_accuracy": float(np.mean(correct)) if i.size else None,
            "mae_delta": float(np.mean(np.abs(dp - dy))) if i.size else None,
            "rmse_delta": float(np.sqrt(np.mean((dp - dy) ** 2))) if i.size else None,
            "amplitude_ratio": float(np.sum(np.abs(dp)) / np.sum(np.abs(dy))) if np.sum(np.abs(dy)) > 0 else None,
            "corr_delta": float(np.corrcoef(dp, dy)[0, 1]) if i.size > 2 and np.std(dp) > 0 else None,
        }
    return out


# ---------------------------------------------------------------------------
# ADD decomposition
# ---------------------------------------------------------------------------


def add_contributions(model, x_row: np.ndarray) -> np.ndarray:
    """Per-column additive contribution for one NORM input row (standardised target)."""
    import torch

    model.eval()
    with torch.no_grad():
        t = torch.from_numpy(np.asarray(x_row, dtype=np.float32)[None, :])
        f = model.feature_values(t).cpu().numpy().ravel()
    return f.astype(np.float64)


def column_labels() -> list[str]:
    keys = struct_keys()
    return ["size:log1p_n_atoms", "size:log1p_n_bonds"] + keys


def parse_arm(name: str) -> tuple[str, str]:
    fam, tgt = name.split("-", 1)
    return fam, tgt


ARMS = ["A-Q2", "A-Q4", "A-CONT", "M-Q2", "M-Q4", "M-CONT", "G-Q2", "G-Q4", "G-CONT"]
FAMILY = {a: a[0] for a in ARMS}
TARGET = {a: a.split("-", 1)[1] for a in ARMS}
