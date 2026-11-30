"""SKAG-Scout-v0 shared layer.

Read-only reuse of SPKF-v0 (Lipo OOF models / tail correction), SUCB-v0 (frozen
Lipo counts and ridge), and MSDS-v0 / SGA-v1 (MolHIV structure inventories).

Legal HIV label entry: official Train u Valid row ids only.  The label archive
is the OGB raw ``graph-label.csv.gz`` (one row per official molecule); this
module extracts the allowed rows by index, keeps only that vector, and never
retains, trains on, predicts on, or evaluates a Test row.
"""

from __future__ import annotations

import gzip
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
SPKF = SS / "structure_preserving_knowledge_factorisation_scout_v0"
SUCB = SS / "structural_unit_content_bottleneck_v0"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"
SGA = SS / "structural_gain_attribution_v1"
OGB = REPO / "data" / "ogb" / "ogbg_molhiv"

for p in (SPKF / "code", SUCB / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import spkf_common as P  # noqa: E402

SEED = 0
N_BOOT = 1000
ROUND_ID = "structural_knowledge_accumulation_scout_v0"

# Route A
CORR_DF = 100
CORR_INTENSITY_MAIN = 0.5
CORR_INTENSITY_SENS = 1.0

# Route B
HIDDEN = 128
DROPOUT = 0.1
EPOCHS_DEFAULT = 50
EPOCHS_FALLBACK = 20
BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP = 5.0
SUPPORT_MIN_MOL = 5
SUPPORT_MIN_SCAF = 3


# ---------------------------------------------------------------------------
# io
# ---------------------------------------------------------------------------
def write_json(path, payload) -> str:
    return P.write_json(path, payload)


def read_json(path):
    return P.read_json(path)


def write_csv(path, rows) -> str:
    return P.write_csv(path, rows)


def sha256_file(path) -> str:
    return P.sha256_file(path)


def rel(path) -> str:
    return P.rel(path)


def git_state() -> dict:
    return P.git_state()


def environment() -> dict:
    return P.environment()


_DEFAULT = P.U._default


# ---------------------------------------------------------------------------
# Route A: Lipo per-model correction inputs
# ---------------------------------------------------------------------------
def lipo_assets() -> dict:
    """f_i (per-fold predictions), fold vector, labels, split and designs."""
    idx = P.split_index()
    rows = P.allowed_rows()
    y = P.labels()
    preds = []
    for k in (0, 1, 2):
        z = np.load(SPKF / "runs" / f"OOF-NORM-fold{k}" / "predictions.npz")
        assert np.array_equal(np.asarray(z["row_id"]), rows)
        preds.append(np.asarray(z["pred"], np.float64))
    preds = np.stack(preds)
    fold = P.fit_fold_labels()
    assert fold.size == idx["fit"].size
    D, dm = P.frozen_design("A-INV-NORM")            # 3780 x 1433
    meta = dm["meta"]
    ct = P.core_tail()
    tail = ct["tail_cols"]
    F_tail = P.norm_sparse(ct["all"]["X"][:, tail])  # 3780 x 9545
    assert F_tail.shape[1] == 9545, F_tail.shape
    return {"idx": idx, "rows": rows, "y": y, "preds": preds, "fold": fold,
            "core_design": D, "core_meta": meta, "tail": F_tail,
            "core_cols": int(D.shape[1]), "tail_cols": int(F_tail.shape[1]),
            "tail_keys": [ct["akey"][int(c)] for c in tail.tolist()],
            "core_keys": [str(meta["key"][int(c)])
                          for c in np.where(np.asarray(meta["order"]) >= 3)[0].tolist()]}


def lipo_size_log() -> np.ndarray:
    """Raw log size features (log1p n_atoms, log1p n_bonds) for the 3780 allowed rows."""
    sd = P.C.design_data()
    return np.asarray(sd.size_log()[P.allowed_rows()], np.float64)


def size_block(sl: np.ndarray, rows: np.ndarray, clip: float = 10.0) -> np.ndarray:
    """Train(=correction-fold)-only standardised size columns, historical clip."""
    mu = sl[rows].mean(axis=0)
    sd = sl[rows].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.clip((sl - mu) / sd, -clip, clip)


def kernel(F, rows: np.ndarray) -> np.ndarray:
    """Linear kernel, trace-normalised on ``rows`` (only that fold)."""
    K = F @ F.T
    K = np.asarray(K.toarray() if sp.issparse(K) else K, np.float64)
    K = 0.5 * (K + K.T)
    s = float(np.trace(K[np.ix_(rows, rows)]) / rows.size)
    return K / s if s > 0 else K


def ridge_fit(K: np.ndarray, r: np.ndarray, rows: np.ndarray, dof: int):
    """SUCB fold-centred kernel ridge: centre + unpenalised intercept, fixed df."""
    return P.U.ridge_final(K, r, rows, dof)


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))))


# ---------------------------------------------------------------------------
# Route B: MolHIV legal entry
# ---------------------------------------------------------------------------
def hiv_split() -> dict[str, np.ndarray]:
    """Official OGB scaffold split row ids (label-free files)."""
    return ogb_official_split()


def ogb_official_split() -> dict[str, np.ndarray]:
    """Split ids straight from the OGB scaffold split files (independent check)."""
    out = {}
    for s in ("train", "valid", "test"):
        p = OGB / "split" / "scaffold" / f"{s}.csv.gz"
        vals = np.loadtxt(gzip.open(p, "rt"), dtype=np.int64, ndmin=1)
        out[s] = np.asarray(vals, np.int64)
    return out


def hiv_allowed() -> np.ndarray:
    sp_ = hiv_split()
    allowed = np.sort(np.concatenate([sp_["train"], sp_["valid"]]))
    assert np.intersect1d(allowed, sp_["test"]).size == 0
    return allowed


def _read_gz_column(path: Path, dtype=np.int64) -> np.ndarray:
    return np.loadtxt(gzip.open(path, "rt"), dtype=dtype)


def hiv_labels_allowed() -> dict[str, np.ndarray]:
    """Build the legal label container by row-index extraction.

    Source: OGB raw ``graph-label.csv.gz`` — the official per-molecule label
    archive.  The archive layer is read once (it has one row per official
    molecule, including Test); only the allowed rows are selected, returned and
    later used.  No full-length label vector is stored on disk, kept in memory,
    fed to a model, or used in any statistic.
    """
    split = hiv_split()
    allowed = hiv_allowed()
    full = _read_gz_column(OGB / "raw" / "graph-label.csv.gz", np.int64)
    n_full = int(full.size)
    y_allowed = np.asarray(full[allowed], np.int8)
    del full
    n_atoms_full = _read_gz_column(OGB / "raw" / "num-node-list.csv.gz", np.int64)
    assert n_atoms_full.size == n_full
    n_atoms = np.asarray(n_atoms_full[allowed], np.int64)
    del n_atoms_full

    n_bonds_dir = _read_gz_column(OGB / "raw" / "num-edge-list.csv.gz", np.int64)
    assert n_bonds_dir.size == n_full
    n_bonds = (n_bonds_dir[allowed] // 2).astype(np.int64)  # physical undirected bonds
    del n_bonds_dir

    split_code = np.where(np.isin(allowed, split["train"]), 0, 1).astype(np.int8)
    assert split_code.sum() == split["valid"].size
    scaffold_all = np.asarray(np.load(MSDS / "data" / "molhiv_scaffolds.npz",
                                      allow_pickle=False)["scaffolds"])
    scaff = np.asarray(scaffold_all[allowed])
    _, scaff_code = np.unique(scaff, return_inverse=True)
    return {"rows": allowed, "y": y_allowed, "n_atoms": n_atoms, "n_bonds": n_bonds,
            "split_code": split_code, "scaffold_code": scaff_code.astype(np.int64),
            "n_scaffolds": int(scaff_code.max()) + 1,
            "row_source": "official OGB scaffold split (Train u Valid only)",
            "label_source": ("OGB raw graph-label.csv.gz, row-index extraction of the "
                             "37014 allowed rows; archive has one row per official "
                             "molecule (Test rows physically present, never selected, "
                             "retained, used or evaluated)"),
            "cross_check": ("allowed labels cross-checked against the SGA-v1 bundle "
                            "y[allowed] in verify_all.py; the bundle is never a "
                            "training input for this round"),
            "n_atoms_source": "OGB raw num-node-list.csv.gz, allowed rows",
            "n_bonds_source": "OGB raw num-edge-list.csv.gz / 2, allowed rows",
            "scaffold_source": "MSDS-v0 molhiv_scaffolds.npz, allowed rows"}


def _csr_from_npz(z, prefix: str, shape: tuple[int, int]) -> sp.csr_matrix:
    return sp.csr_matrix((np.asarray(z[f"{prefix}_data"], np.float32),
                          np.asarray(z[f"{prefix}_indices"], np.int64),
                          np.asarray(z[f"{prefix}_indptr"], np.int64)), shape=shape)


def hiv_designs() -> dict:
    """Load the exact frozen / rebuilt MolHIV counts and Train-visible registry."""
    z = np.load(MSDS / "data" / "design_CF.npz", allow_pickle=False)
    n_rows, n_c, n_f = int(z["n_rows"]), int(z["n_coarse"]), int(z["n_full"])
    C_full = _csr_from_npz(z, "C", (n_rows, n_c))
    F_full = _csr_from_npz(z, "F", (n_rows, n_f))
    z.close()
    allowed = hiv_allowed()
    C = C_full[allowed].tocsr()
    F = F_full[allowed].tocsr()
    del C_full, F_full

    z = np.load(MSDS / "data" / "phaseA_instances.npz", allow_pickle=True)
    n_mol = int(z["n_molecules"])
    inst = sp.csr_matrix((np.asarray(z["full_data"], np.int64),
                          np.asarray(z["full_indices"], np.int64),
                          np.asarray(z["full_indptr"], np.int64)),
                         shape=(n_mol, 71674))
    inst.sum_duplicates()
    cinst = sp.csr_matrix((np.asarray(z["coarse_data"], np.int64),
                           np.asarray(z["coarse_indices"], np.int64),
                           np.asarray(z["coarse_indptr"], np.int64)),
                          shape=(n_mol, 13915))
    cinst.sum_duplicates()
    n_full_types = int(inst.shape[1])
    n_coarse_types = int(cinst.shape[1])
    full_keys = [k.decode() if isinstance(k, bytes) else str(k) for k in z["full_keys"]]
    full_n_edges = np.asarray(z["full_n_edges"], np.int64)
    full_parent = np.asarray(z["full_parent"], np.int64)
    z.close()
    assert len(full_keys) == inst.shape[1] == 71674

    vocab = np.load(MSDS / "data" / "vocab.npz", allow_pickle=False)
    frozen_full_ids = np.asarray(vocab["full_ids"], np.int64)
    frozen_coarse_ids = np.asarray(vocab["coarse_ids"], np.int64)
    vocab.close()

    I = inst[allowed].tocsr()
    IC = cinst[allowed].tocsr()
    del inst, cinst
    assert IC.shape[1] == n_coarse_types
    return {"C": C, "F": F, "C_inst": IC[:, frozen_coarse_ids].tocsr(),
            "F_inst": I[:, frozen_full_ids].tocsr(), "I": I,
            "full_keys": full_keys, "full_n_edges": full_n_edges,
            "full_parent": full_parent, "frozen_full_ids": frozen_full_ids,
            "frozen_coarse_ids": frozen_coarse_ids,
            "n_rows": int(allowed.size), "n_coarse": int(n_c), "n_full": int(n_f),
            "n_full_types": n_full_types, "n_coarse_types": n_coarse_types}


def scale_rows(X: sp.csr_matrix, n_atoms: np.ndarray) -> sp.csr_matrix:
    inv = (1.0 / np.sqrt(np.maximum(n_atoms.astype(np.float64), 1.0))).astype(np.float32)
    out = sp.csr_matrix(X.multiply(inv[:, None])).astype(np.float32)
    out.eliminate_zeros()
    return out


def hiv_size_block(n_atoms, n_bonds, train_mask) -> np.ndarray:
    sl = np.column_stack([np.log1p(n_atoms.astype(np.float64)),
                          np.log1p(n_bonds.astype(np.float64))])
    mu = sl[train_mask].mean(axis=0)
    sd = sl[train_mask].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.clip((sl - mu) / sd, -10.0, 10.0).astype(np.float32)


def paired_hiv(base_logit: np.ndarray, cand_logit: np.ndarray,
               y: np.ndarray, scaff_code: np.ndarray,
               n_boot: int = N_BOOT) -> dict:
    """Paired scaffold-cluster bootstrap on Valid logits.

    All four arrays are already restricted to the evaluated (Valid) rows.
    Draws are fixed: cluster multiplicities m ~ Multinomial(k, 1/k) with the
    round seed, so every contrast uses the identical resample.
    """
    yv = np.asarray(y)
    base = np.asarray(base_logit, np.float64)
    cand = np.asarray(cand_logit, np.float64)
    scaf = np.asarray(scaff_code)
    assert yv.size == base.size == cand.size == scaf.size
    _, inv = np.unique(scaf, return_inverse=True)
    k = int(inv.max()) + 1
    rng = np.random.default_rng(SEED)
    M = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(np.float64)
    W = M[:, inv]

    pb, pc = _sigmoid(base), _sigmoid(cand)
    # orderings are fixed by the scores; only the frequency weights change per draw
    Ob = np.argsort(pb, kind="mergesort")
    Oc = np.argsort(-pc, kind="mergesort")
    Ob_ap = np.argsort(-pb, kind="mergesort")
    Oc_auc = np.argsort(pc, kind="mergesort")
    yb, pub, neb = yv[Ob_ap], (W[:, Ob_ap] * yv[Ob_ap]), (W[:, Ob_ap] * (1 - yv[Ob_ap]))
    yc, puc, nec = yv[Oc], (W[:, Oc] * yv[Oc]), (W[:, Oc] * (1 - yv[Oc]))
    sb = np.flatnonzero(np.r_[True, pb[Ob_ap][1:] != pb[Ob_ap][:-1]])
    scg = np.flatnonzero(np.r_[True, pc[Oc][1:] != pc[Oc][:-1]])
    yb2, pub2, neb2 = yv[Ob], (W[:, Ob] * yv[Ob]), (W[:, Ob] * (1 - yv[Ob]))
    yc2, puc2, nec2 = yv[Oc_auc], (W[:, Oc_auc] * yv[Oc_auc]), (W[:, Oc_auc] * (1 - yv[Oc_auc]))
    sb2 = np.flatnonzero(np.r_[True, pb[Ob][1:] != pb[Ob][:-1]])
    scg2 = np.flatnonzero(np.r_[True, pc[Oc_auc][1:] != pc[Oc_auc][:-1]])
    d_auc, d_ap = [], []
    for i in range(W.shape[0]):
        w = W[i]
        if np.unique(yv[w > 0]).size < 2:
            continue
        auc_b = _auc_pre(pub2[i], neb2[i], sb2)
        auc_c = _auc_pre(puc2[i], nec2[i], scg2)
        ap_b = _ap_pre(yb[i], pub[i], neb[i], sb)
        ap_c = _ap_pre(yc[i], puc[i], nec[i], scg)
        d_auc.append(auc_c - auc_b)
        d_ap.append(ap_c - ap_b)
    d_auc = np.asarray(d_auc)
    d_ap = np.asarray(d_ap)
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {"split": "valid", "n": int(yv.size),
            "gain_auc": float(roc_auc_score(yv, pc) - roc_auc_score(yv, pb)),
            "gain_ap": float(average_precision_score(yv, pc) - average_precision_score(yv, pb)),
            "auc_ci": [float(np.quantile(d_auc, 0.025)), float(np.quantile(d_auc, 0.975))],
            "ap_ci": [float(np.quantile(d_ap, 0.025)), float(np.quantile(d_ap, 0.975))],
            "p_gain_auc_gt0": float(np.mean(d_auc > 0)),
            "p_gain_ap_gt0": float(np.mean(d_ap > 0)),
            "n_boot": int(d_auc.size)}


def _auc_pre(pos, neg, starts) -> float:
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    wpos = np.add.reduceat(pos, starts)
    wneg = np.add.reduceat(neg, starts)
    cum = np.r_[0.0, np.cumsum(wneg)][:-1]
    return float(np.sum(wpos * (cum + 0.5 * wneg)) / (P * N))


def _ap_pre(y, pos, neg, starts) -> float:
    tp = np.add.reduceat(pos, starts)
    fp = np.add.reduceat(neg, starts)
    P = tp.sum()
    if P <= 0:
        return float("nan")
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    return float(np.sum(tp * prec) / P)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def _w_auc(y, p, w) -> float:
    """Frequency-weighted ROC-AUC with tie handling (Mann-Whitney)."""
    order = np.argsort(p, kind="mergesort")
    y, p, w = y[order], p[order], w[order]
    pos = w * y
    neg = w * (1.0 - y)
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    wpos_g = np.add.reduceat(pos, starts)
    wneg_g = np.add.reduceat(neg, starts)
    cum_before = np.r_[0.0, np.cumsum(wneg_g)][:-1]
    num = float(np.sum(wpos_g * (cum_before + 0.5 * wneg_g)))
    return num / (P * N)


def _w_ap(y, p, w) -> float:
    """Frequency-weighted average precision, equal-score groups averaged."""
    order = np.argsort(-p, kind="mergesort")
    y, p, w = y[order], p[order], w[order]
    starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    tp_g = np.add.reduceat(w * y, starts)
    fp_g = np.add.reduceat(w * (1.0 - y), starts)
    tp = np.cumsum(tp_g)
    fp = np.cumsum(fp_g)
    P = tp_g.sum()
    if P <= 0:
        return float("nan")
    prec = tp / np.maximum(tp + fp, 1e-12)
    return float(np.sum(tp_g * prec) / P)


def _tie_groups(p):
    i = 0
    while i < p.size:
        j = i
        while j + 1 < p.size and p[j + 1] == p[i]:
            j += 1
        yield i, j + 1
        i = j + 1


def _w_ap(y, p, w) -> float:
    """Frequency-weighted average precision, equal-score groups averaged."""
    order = np.argsort(-p, kind="mergesort")
    y, p, w = y[order], p[order], w[order]
    tp = np.cumsum(w * y)
    fp = np.cumsum(w * (1.0 - y))
    P = (w * y).sum()
    if P <= 0:
        return float("nan")
    ap = 0.0
    i = 0
    while i < y.size:
        j = i
        while j + 1 < y.size and p[j + 1] == p[i]:
            j += 1
        wpos = (w * y)[i:j + 1].sum()
        prec = tp[j] / max(tp[j] + fp[j], 1e-12)
        ap += wpos * prec
        i = j + 1
    return float(ap / P)
