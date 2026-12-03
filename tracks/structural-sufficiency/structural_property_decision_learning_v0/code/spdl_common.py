"""Shared paths, hashing, IO, metrics and thread control for SPDL-v0.

Round: ``structural-property-decision-learning-v0``
Protocol: ``PROTOCOL.md`` in the round directory.

This module never touches Official Test.  The only data file any model process
opens is the physically isolated Train/Valid cache of
``common_readout_confirmation_v1`` (3360 + 420 rows, no Test row id and no Test
target).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROUND_ID = "structural-property-decision-learning-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
DATA = ROUND / "data"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"

#: the ONLY data input of this round (physically isolated Train/Valid cache)
ISOLATED_CACHE = SS / "common_readout_confirmation_v1" / "data" / "mollipo_train_valid_v1.npz"
ISOLATED_MANIFEST = SS / "common_readout_confirmation_v1" / "data" / "manifest.json"

#: frozen historic assets (read-only, index / vocabulary identity checks only)
USK = SS / "understandable_structural_knowledge_v0"
USK_INTERNAL_SPLITS = USK / "data" / "internal_splits.npz"
USK_STRUCTURES_JSON = USK / "analysis" / "lipo_structures.json"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"

DESIGN_CACHE = DATA / "spdl_design_v1.npz"
PREPARE_JSON = ANALYSIS / "prepare.json"
FROZEN_JSON = CONFIGS / "frozen.json"

#: compile-time constants of the frozen SKR/USK structure vocabulary
HIST_COARSE_COLUMNS = 423
HIST_FULL_COLUMNS = 1209

SPLITS = ("train", "valid")
EXPECTED_N = {"train": 3360, "valid": 420}

FAMILIES = ("size-2", "size-3", "size-4", "cycle-5", "cycle-6")
FAMILY_SIZE = {"size-2": 2, "size-3": 3, "size-4": 4, "cycle-5": 5, "cycle-6": 6}
COARSE_ATOM_COLUMNS = (0, 3, 7)
COARSE_BOND_COLUMNS = (0,)
FROZEN_VOCAB_RULES = {
    "COARSE": {"min_mol": 20, "min_scaffold": 5, "max_per_family": 256},
    "FULL": {"min_mol": 5, "min_scaffold": 3, "max_per_family": 1024},
}

N_THRESHOLDS = 64
N_KNOTS = 9
LAMBDA_L2_DIV = 128.0
STAB_EPS = 1e-8
CONST_DESCENT_MIN = 1e-4

MAX_THREADS = 8


def limit_threads() -> None:
    n = str(MAX_THREADS)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = n


limit_threads()


# ---------------------------------------------------------------------------
# IO / hashing
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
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
    raise TypeError(f"not JSON serialisable: {type(obj)}")


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    return sha256_file(path)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def rel(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": bool(run("status", "--porcelain"))}


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                           "numpy": np.__version__, "cpu_count": os.cpu_count(),
                           "thread_cap": MAX_THREADS,
                           "thread_env": {k: os.environ.get(k) for k in
                                          ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                           "MKL_NUM_THREADS")}}
    for name in ("scipy", "sklearn", "torch", "rdkit"):
        try:
            env[name] = getattr(__import__(name), "__version__", "unknown")
        except Exception:
            env[name] = None
    return env


class Timer:
    def __init__(self, label: str) -> None:
        self.label = label
        self.t0 = time.perf_counter()

    def __enter__(self) -> "Timer":
        print(f"[{self.label}] start", flush=True)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self.t0
        print(f"[{self.label}] {self.seconds:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    sa = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    pos = y > 0
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(score)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def bce_logits(z: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def brier(z: np.ndarray, y: np.ndarray) -> float:
    p = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))
    return float(np.mean((p - np.asarray(y, dtype=np.float64)) ** 2))


def reg_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = pred - y
    out = {"n": int(y.size), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err))}
    if y.size >= 3:
        out["spearman"] = spearman(y, pred)
    else:
        out["spearman"] = float("nan")
    return out


def paired_bootstrap(diff: np.ndarray, clusters: np.ndarray, n_boot: int = 2000,
                     seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """Cluster bootstrap of the *mean* of a paired per-row difference."""
    diff = np.asarray(diff, dtype=np.float64)
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        stats[b] = float(np.mean(diff[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"point": float(np.mean(diff)), "lo": float(lo), "hi": float(hi),
            "n_boot": int(n_boot), "n_clusters": int(uniq.size), "seed": seed}


def bootstrap_rmse(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, clusters: np.ndarray,
                   n_boot: int = 2000, seed: int = SEED) -> dict[str, Any]:
    """Cluster bootstrap of RMSE(a) - RMSE(b) (paired rows, resampled clusters)."""
    y = np.asarray(y, dtype=np.float64)
    ea = (np.asarray(pa, dtype=np.float64) - y) ** 2
    eb = (np.asarray(pb, dtype=np.float64) - y) ** 2
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        stats[b] = float(np.sqrt(ea[idx].mean()) - np.sqrt(eb[idx].mean()))
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"point": float(np.sqrt(ea.mean()) - np.sqrt(eb.mean())),
            "lo": float(lo), "hi": float(hi), "n_boot": int(n_boot),
            "n_clusters": int(uniq.size), "seed": seed}
