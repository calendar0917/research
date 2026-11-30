"""ASKL-v0 shared layer: paths, io, provenance, metrics, paired bootstrap.

Round: adaptive-structural-knowledge-learning-v0 (tracks/structural-sufficiency).

Everything here is label-free infrastructure.  Dataset readers live in
``asrl_data``; models in ``asrl_model``.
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
from typing import Any, Mapping, Sequence

import numpy as np

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
FIGURES = ROUND / "figures"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"

ROUND_ID = "adaptive-structural-knowledge-learning-v0"
SEED = 0
N_BOOT = 1000

HIDDEN = 128
DROPOUT = 0.1

RECIPE = {
    "hiv": {"optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "batch": 256,
            "grad_clip": 5.0, "epochs": 50, "scheduler": "none", "dropout": 0.1,
            "loss": "class-balanced BCE (mean weight 1 on fit rows)"},
    "lipo": {"optimizer": "AdamW", "peak_lr": 3e-4, "min_lr": 1e-5,
             "weight_decay": 1e-4, "batch": 64, "warmup_epochs": 5,
             "scheduler": "cosine", "epochs": 240, "grad_clip": 5.0,
             "dropout": 0.1, "loss": "MSE on fit-standardised target"},
}
FIXED_EPOCHS = {"hiv": (1, 2, 5, 10, 20, 50), "lipo": (10, 30, 60, 120, 240)}

# observation states (protocol 8.2)
STATE_FULL, STATE_MID, STATE_COARSE = 0, 1, 2
STATE_PROBS_3 = (0.70, 0.20, 0.10)
STATE_PROBS_2 = (0.70, 0.0, 0.30)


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
        commit = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain"], text=True)
        return {"commit": commit, "dirty": bool(dirty.strip()),
                "dirty_files": [ln for ln in dirty.splitlines()][:40]}
    except Exception as exc:  # pragma: no cover
        return {"commit": None, "dirty": None, "error": repr(exc)}


def environment() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cpu_count": int(os.cpu_count() or 0),
        "hostname": platform.node(),
    }
    try:
        import torch

        out.update({"torch": torch.__version__, "torch_cuda": torch.version.cuda,
                    "cuda_available": bool(torch.cuda.is_available()),
                    "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)})
    except Exception as exc:  # pragma: no cover
        out["torch_error"] = repr(exc)
    return out


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def __enter__(self) -> "Timer":
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.perf_counter() - self.t0

    @property
    def s(self) -> float:
        return time.perf_counter() - self.t0


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, np.float64), -60, 60)))


def rmse(y, p) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(p, np.float64) - np.asarray(y, np.float64))))


def spearman(y, p) -> float:
    from scipy.stats import spearmanr

    r = spearmanr(np.asarray(y, np.float64), np.asarray(p, np.float64)).statistic
    return float(r) if np.isfinite(r) else float("nan")


def mse_skill(y, p, ref_mean) -> float:
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    mse = float(np.mean((p - y) ** 2))
    base = float(np.mean((np.asarray(ref_mean, np.float64) - y) ** 2))
    return 1.0 - mse / base if base > 0 else float("nan")


def auc_ap(y, score) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y)
    s = np.asarray(score, np.float64)
    if np.unique(y).size < 2:
        return {"roc_auc": float("nan"), "ap": float("nan")}
    return {"roc_auc": float(roc_auc_score(y, s)),
            "ap": float(average_precision_score(y, s))}


def bce(y, logit, weight=None) -> float:
    y = np.asarray(y, np.float64)
    z = np.asarray(logit, np.float64)
    w = np.ones_like(y) if weight is None else np.asarray(weight, np.float64)
    # stable log(1+exp(-|z|)) form
    ll = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return float(np.sum(w * ll) / np.sum(w))


class ClusterBootstrap:
    """Fixed-draw scaffold-cluster bootstrap shared by every contrast.

    ``draws`` is a single (n_boot, k) multiplicity matrix built once from the
    frozen seed; every contrast reuses the identical resample (protocol 13.2).
    """

    def __init__(self, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
        _, inv = np.unique(np.asarray(clusters), return_inverse=True)
        self.inv = inv.astype(np.int64)
        k = int(self.inv.max()) + 1
        self.k = k
        rng = np.random.default_rng(seed)
        self.draws = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
        self.n_boot = int(n_boot)

    def weights(self) -> np.ndarray:
        return self.draws[:, self.inv]

    def paired_auc_ap(self, y, base_logit, cand_logit) -> dict[str, Any]:
        W = self.weights()
        y = np.asarray(y)
        pb, pc = sigmoid(base_logit), sigmoid(cand_logit)
        # pre-sort both orders once
        ob = np.argsort(-pb, kind="mergesort")
        oc = np.argsort(-pc, kind="mergesort")
        auc_b = np.argsort(pb, kind="mergesort")
        auc_c = np.argsort(pc, kind="mergesort")
        yb_ap, pb_ap = y[ob], pb[ob]
        yc_ap, pc_ap = y[oc], pc[oc]
        yb_au, pb_au = y[auc_b], pb[auc_b]
        yc_au, pc_au = y[auc_c], pc[auc_c]

        def prep(yy, ss):
            starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
            return yy, ss, starts

        yb_ap, pb_ap, sb_ap = prep(yb_ap, pb_ap)
        yc_ap, pc_ap, sc_ap = prep(yc_ap, pc_ap)
        yb_au, pb_au, sb_au = prep(yb_au, pb_au)
        yc_au, pc_au, sc_au = prep(yc_au, pc_au)
        d_auc, d_ap = [], []
        for i in range(W.shape[0]):
            w = W[i]
            if np.unique(y[w > 0]).size < 2:
                continue
            wa = w[ob]
            wb = w[oc]
            d_ap.append(_w_ap_grouped(yc_ap, pc_ap, wa if False else wb, sc_ap)
                        - _w_ap_grouped(yb_ap, pb_ap, wa, sb_ap))
            d_auc.append(_w_auc_grouped(yc_au, pc_au, w[auc_c], sc_au)
                         - _w_auc_grouped(yb_au, pb_au, w[auc_b], sb_au))
        d_auc = np.asarray(d_auc)
        d_ap = np.asarray(d_ap)
        return {
            "n": int(y.size),
            "gain_auc": float(auc_ap(y, pc)["roc_auc"] - auc_ap(y, pb)["roc_auc"]),
            "gain_ap": float(auc_ap(y, pc)["ap"] - auc_ap(y, pb)["ap"]),
            "auc_diff_ci": [float(np.quantile(d_auc, 0.025)), float(np.quantile(d_auc, 0.975))],
            "ap_diff_ci": [float(np.quantile(d_ap, 0.025)), float(np.quantile(d_ap, 0.975))],
            "p_auc_gt0": float(np.mean(d_auc > 0)), "p_ap_gt0": float(np.mean(d_ap > 0)),
            "n_boot_valid": int(d_auc.size),
        }

    def paired_rmse(self, y, base_pred, cand_pred) -> dict[str, Any]:
        W = self.weights()
        y = np.asarray(y, np.float64)
        b = np.asarray(base_pred, np.float64)
        c = np.asarray(cand_pred, np.float64)
        wsum = W.sum(axis=1)
        eb = np.sqrt(np.sum(W * (b - y) ** 2, axis=1) / wsum)
        ec = np.sqrt(np.sum(W * (c - y) ** 2, axis=1) / wsum)
        d = ec - eb  # negative => candidate better
        return {"n": int(y.size), "gain_rmse": float(rmse(y, c) - rmse(y, b)),
                "rmse_diff_ci": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                "p_cand_better": float(np.mean(d < 0)), "n_boot_valid": int(d.size)}


def _w_auc_grouped(y, p, w, starts) -> float:
    pos = w * y
    neg = w * (1.0 - y)
    P = pos.sum()
    N = neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    wpos = np.add.reduceat(pos, starts)
    wneg = np.add.reduceat(neg, starts)
    cum = np.r_[0.0, np.cumsum(wneg)][:-1]
    return float(np.sum(wpos * (cum + 0.5 * wneg)) / (P * N))


def _w_ap_grouped(y, p, w, starts) -> float:
    tp_g = np.add.reduceat(w * y, starts)
    fp_g = np.add.reduceat(w * (1.0 - y), starts)
    P = tp_g.sum()
    if P <= 0:
        return float("nan")
    tp = np.cumsum(tp_g)
    fp = np.cumsum(fp_g)
    prec = tp / np.maximum(tp + fp, 1e-12)
    return float(np.sum(tp_g * prec) / P)
