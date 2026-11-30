"""SPKF-Scout-v0 shared layer.

Reuses (read-only) the SUCB-v0 / LSCF-v0 / SKTV-v0 / SPBA-v0 assets:
exact FROZEN and ALL-SEEN counts, the frozen 3-fold scaffold partition, the
frozen label container (official Train u Valid only), the SUCB checkpoints and
the SKTV coarse-parent definition.

No label outside the 3780 allowed rows is touched; official Test is never read.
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
SUCB = SS / "structural_unit_content_bottleneck_v0"
LSCF = SS / "local_structural_compositional_function_learning_v0"
KTV = SS / "structural_knowledge_transfer_validation_v0"
SPBA = SS / "structural_predictive_bottleneck_audit_v0"

for p in (SUCB / "code", LSCF / "code", KTV / "code", SPBA / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import sucb_common as U  # noqa: E402
import lscf_common as L  # noqa: E402
import lscf_structure as S  # noqa: E402
import spba_common as C  # noqa: E402
import ktv_common as K  # noqa: E402

ROUND_ID = "structure_preserving_knowledge_factorisation_scout_v0"
SEED = 0
N_BOOT = 1000
# SKTV coarse projection: atom columns (0,3,7), bond column (0)  [frozen.json]
COARSE_ATOM_COLS = (0, 3, 7)
COARSE_BOND_COLS = (0,)
SUPPORT_BINS = ((1, 2), (3, 5), (6, 15), (16, 10 ** 9))
EXCEPTION_BUDGET = 159  # 20% of the 795 FULL size-3/4 types
TAIL_DF = 300          # fixed effective df of the structural residual corrector

ALLOWED_ORDERS = (1, 2, 3, 4)


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------
def write_json(path, payload) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=U._default) + "\n")
    return U.sha256_file(path)


def write_csv(path, rows) -> str:
    return U.write_csv(path, rows)


def read_json(path):
    return U.read_json(path)


def sha256_file(path) -> str:
    return U.sha256_file(path)


def rel(path) -> str:
    return U.rel(path)


def git_state() -> dict:
    return U.git_state()


def environment() -> dict:
    return U.environment()


# ---------------------------------------------------------------------------
# rows / labels (frozen containers, verified in phase0)
# ---------------------------------------------------------------------------
def allowed_rows() -> np.ndarray:
    return U.allowed_rows()


def split_index() -> dict[str, np.ndarray]:
    return U.split_index()


def labels() -> np.ndarray:
    return U.labels()


def folds() -> np.ndarray:
    return np.asarray(L.fit_folds(), np.int8)


def fit_fold_labels() -> np.ndarray:
    """Fold id 0/1/2 for each D_fit row (row-order of split_index()['fit'])."""
    f = np.asarray(L.fit_folds(), np.int8)
    assert f.size == split_index()["fit"].size, "fold vector must align with D_fit"
    return f


def target_scaler(rows_local: np.ndarray | None = None) -> tuple[float, float]:
    y = labels()
    idx = split_index()["fit"] if rows_local is None else np.asarray(rows_local, np.int64)
    return float(y[idx].mean()), float(y[idx].std())


# ---------------------------------------------------------------------------
# designs
# ---------------------------------------------------------------------------
def frozen_design(model: str = "A-INV-NORM") -> tuple[np.ndarray, dict]:
    """Exact input of one SUCB frozen arm.

    A-INV-NORM: [size(2) | 1431 FROZEN n/sqrt(N) columns]
    A-INV-MEAN: 1431 FROZEN n/N columns, no size pathway
    """
    size = U.size_design()
    if model == "A-INV-MEAN":
        meta = U.frozen_counts()
        X = U.zero_eval_only(U.normalized(meta["X"], "mean"), meta)
        return np.asarray(X.toarray(), np.float64), {"X": X, "meta": meta,
                                                     "size": np.zeros((X.shape[0], 0))}
    X, meta = U.frozen_norm_design()
    D = np.hstack([size, np.asarray(X.toarray(), np.float64)])
    return D, {"X": X, "meta": meta, "size": size}


def order_columns(meta: Mapping[str, Any]) -> dict[int, np.ndarray]:
    """Column indices (into the 1431 frozen columns) of each real type order."""
    order = np.asarray(meta["order"], np.int8)
    return {k: np.where(order == k)[0] for k in ALLOWED_ORDERS}


def first_layer(state: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(state["fc1.weight"], np.float64)   # (128, 1433)
    b = np.asarray(state["fc1.bias"], np.float64)     # (128,)
    return W, b


def load_checkpoint(tag: str) -> dict:
    import torch

    p = SUCB / "runs" / tag / "best.pt"
    blob = torch.load(p, map_location="cpu", weights_only=False)
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in blob["state_dict"].items()}
    return {"state": sd, "blob": {k: v for k, v in blob.items() if k != "state_dict"},
            "path": p, "sha256": sha256_file(p)}


def relu(a: np.ndarray) -> np.ndarray:
    return np.maximum(a, 0.0)


def forward_preact(u: np.ndarray, sd: Mapping[str, np.ndarray]) -> np.ndarray:
    """Frozen reader from a first-layer preactivation u (eval mode, no dropout)."""
    h = relu(u) @ sd["fc2.weight"].T + sd["fc2.bias"]
    h = relu(h) @ sd["fc3.weight"].T + sd["fc3.bias"]
    return h[:, 0]


# ---------------------------------------------------------------------------
# real structure types -> coarse parent families (SKTV definition, re-canonicalised)
# ---------------------------------------------------------------------------
def _parse_key(key: str) -> tuple:
    v = eval(key)  # committed repr of a frozen canonical certificate
    return v


def coarse_parent(key: str) -> str:
    """Coarse-projected *re-canonicalised* identity of a FULL size-3/4 type."""
    nodes, edges = _parse_key(key)
    attrs_c = np.asarray([[int(a[c]) for c in COARSE_ATOM_COLS] for a in nodes], np.int64)
    ed = [(int(i), int(j), tuple(int(b[c]) for c in COARSE_BOND_COLS)) for i, j, b in edges]
    return repr(K.canon_key(attrs_c, ed, bond_cols=(0,)))


def erased_topology(key: str) -> str:
    """Attribute-erased (pure topology) isomorphism class of a FULL type."""
    nodes, edges = _parse_key(key)
    n = len(nodes)
    attrs = np.zeros((n, 9), np.int64)
    ed = [(int(i), int(j), (0, 0, 0)) for i, j, _ in edges]
    return repr(K.canon_key(attrs, ed))


def support_bin(n_scaffolds: int) -> int:
    for i, (lo, hi) in enumerate(SUPPORT_BINS):
        if lo <= n_scaffolds <= hi:
            return i
    return len(SUPPORT_BINS) - 1


def motif_meta() -> dict:
    """Per-FULL-type identity: key, order, parent family, topology, support."""
    _, d = frozen_design()
    meta = d["meta"]
    order = np.asarray(meta["order"], np.int8)
    cols = np.where(order >= 3)[0]
    keys = [str(meta["key"][int(c)]) for c in cols]
    X = meta["X"]
    fit = split_index()["fit"]
    scaf_fit = np.asarray(L.scaffolds())[allowed_rows()][fit]
    _, codes = np.unique(scaf_fit, return_inverse=True)
    Xf = X[fit][:, cols]
    supp, n_mol = [], []
    for j in range(len(cols)):
        on = np.asarray(Xf[:, j].todense()).ravel() > 0
        supp.append(int(np.unique(codes[on]).size))
        n_mol.append(int(on.sum()))
    return {"cols": cols, "keys": keys, "order": order[cols],
            "parent": [coarse_parent(k) for k in keys],
            "topology": [erased_topology(k) for k in keys],
            "scaffold_support": np.asarray(supp, np.int64),
            "molecule_support": np.asarray(n_mol, np.int64),
            "support_bin": np.asarray([support_bin(s) for s in supp], np.int64)}


# ---------------------------------------------------------------------------
# ALL-SEEN <-> FROZEN column alignment by real canonical key
# ---------------------------------------------------------------------------
def core_tail() -> dict:
    frozen = U.frozen_counts()
    allm = U._load_cached_all_seen(verbose=False)
    fkey = [str(k) for k in frozen["key"]]
    akey = [str(k) for k in allm["key"]]
    apos = {}
    for i, k in enumerate(akey):
        apos.setdefault(k, []).append(i)
    # CORE = the 1431 FROZEN columns, mapped into the ALL-SEEN key space
    core_cols, core_dup = [], []
    for i, k in enumerate(fkey):
        cand = apos.get(k, [])
        core_cols.append(int(cand[0]) if cand else -1)
        core_dup.append(len(cand))
    core_cols = np.asarray(core_cols, np.int64)
    f34 = np.where(np.asarray(frozen["order"]) >= 3)[0]
    f34_keys = set(fkey[int(c)] for c in f34.tolist())
    tail_cols = np.asarray([i for i, k in enumerate(akey)
                            if np.asarray(allm["order"])[i] >= 3 and k not in f34_keys],
                           np.int64)
    return {"all": allm, "frozen": frozen, "fkey": fkey, "akey": akey,
            "core_cols_in_all": core_cols, "core_key_duplicates": int(max(core_dup)),
            "core_missing": int((core_cols < 0).sum()),
            "tail_cols": tail_cols, "f34_keys": f34_keys}


def norm_sparse(X: sp.csr_matrix) -> sp.csr_matrix:
    return U.normalized(X, "norm")


# ---------------------------------------------------------------------------
# scaffold-cluster paired bootstrap (same split / same draw for every contrast)
# ---------------------------------------------------------------------------
_W_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, int]] = {}


def cluster_weights(split: str, n_boot: int = N_BOOT) -> tuple[np.ndarray, np.ndarray, int]:
    key = (split, int(n_boot))
    if key not in _W_CACHE:
        idx = split_index()[split]
        scaf = np.asarray(L.scaffolds())[allowed_rows()][idx]
        _, inv = np.unique(scaf, return_inverse=True)
        k = int(inv.max()) + 1
        rng = np.random.default_rng(SEED)
        W = rng.multinomial(idx.size, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
        _W_CACHE[key] = (W, inv, k)
    return _W_CACHE[key]


def paired(base: np.ndarray, cand: np.ndarray, split: str,
           n_boot: int = N_BOOT) -> dict:
    y = labels()
    idx = split_index()[split]
    W, inv, k = cluster_weights(split, n_boot)
    out = C.paired_scaffold_bootstrap(y[idx], base[idx], cand[idx], inv, k, W)
    out.update({"split": split, "n": int(idx.size)})
    return out


def metrics(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> dict:
    e = np.asarray(p[idx], np.float64) - np.asarray(y[idx], np.float64)
    return {"n": int(idx.size), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)), "corr": float(np.corrcoef(y[idx], p[idx])[0, 1])}


def predict_rows(tag: str) -> np.ndarray:
    return U.pred_of(tag)


def save_preds(tag: str, pred: np.ndarray) -> str:
    return U.save_preds(tag, pred)


def runtime() -> dict:
    return {"environment": environment(), "git": git_state(), "t0": time.time()}
