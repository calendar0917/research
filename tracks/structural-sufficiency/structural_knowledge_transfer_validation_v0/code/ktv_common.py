"""Shared frozen assets, structural semantics, common basis, kernel/ridge engine.

Round: ``structural-knowledge-transfer-validation-v0``.

Read-only with respect to predecessor rounds.  The frozen CHECK design, the frozen
D_fit/D_check split, the frozen 3-fold scaffold grouping, the frozen Q2 thresholds and the
frozen ASKC ADD-4 basis rule are loaded through ``ask_common`` / ``tdss_common`` and are
verified in Phase 0 before any new fit.  Nothing here fits anything.
"""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import scipy.sparse as sp

ROUND_ID = "structural-knowledge-transfer-validation-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
FIGURES = ANALYSIS / "figures"
REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
ASKC = SS / "additive_structural_knowledge_capacity_audit_v0"
TDSS = SS / "task_dependent_structural_sufficiency_v0"
USK = SS / "understandable_structural_knowledge_v0"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"

sys.path.insert(0, str(ASKC / "code"))
import ask_common as A  # noqa: E402

sys.path.insert(0, str(MSDS / "code"))
import msds_enum as E  # noqa: E402

FROZEN = json.loads((CONFIGS / "frozen.json").read_text())

BASE = int(FROZEN["structures"]["full_column_slice"][0])          # 413
N_COARSE = int(FROZEN["structures"]["coarse"])
N_FULL = int(FROZEN["structures"]["full"])
DF_GRID = tuple(int(v) for v in FROZEN["kernel_and_solver"]["df_grid"])
DF_PRIMARY = int(FROZEN["transfer_diagnostics"]["primary_oof_df"])
DF_SENS = int(FROZEN["transfer_diagnostics"]["sensitivity_oof_df"])
ARMS = ("INDEPENDENT", "SUPPORT", "PARENT", "REAL", "RANDOM-0", "RANDOM-1", "RANDOM-2")
TARGETS = ("CONT", "Q2")
Q4 = (0.25, 0.50, 0.75, 0.90)
SUPPORT_CONST = 5.0
BINS = ((0, 0), (1, 1), (2, 5), (6, 20), (21, 10 ** 9))
MASK_ATOM = 99
MASK_BOND = 99
COARSE_ATOM_COLS = tuple(int(c) for c in FROZEN["structures"]["atom_fields"]["coarse_indices"])
COARSE_BOND_COLS = tuple(int(c) for c in FROZEN["structures"]["bond_fields"]["coarse_indices"])
NONCOARSE_ATOM_COLS = tuple(int(c) for c in FROZEN["structures"]["atom_fields"]["non_coarse_indices"])
NONCOARSE_BOND_COLS = tuple(int(c) for c in FROZEN["structures"]["bond_fields"]["non_coarse_indices"])


# ---------------------------------------------------------------------------
# io / provenance helpers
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


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def _default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return A.C.U._json_default(o)


def write_csv(path: Path | str, rows: list[dict[str, Any]], fields: Sequence[str] | None = None) -> str:
    return A.write_csv(path, rows, fields)


def git_state() -> dict[str, Any]:
    return A.git_state()


def environment() -> dict[str, Any]:
    env = A.environment()
    env["gpu_hours"] = 0.0
    return env


# ---------------------------------------------------------------------------
# structures, canonical keys and topology groups
# ---------------------------------------------------------------------------


@dataclass
class Structs:
    full_keys: list
    coarse_keys: list
    parent: np.ndarray           # (1116,) coarse column index
    family: np.ndarray           # (1116,) int8 family id
    topo_id: np.ndarray          # (1116,) topology-group id
    topo_groups: dict            # gid -> local FULL indices
    topo_names: dict             # gid -> readable name
    n_nodes: np.ndarray
    n_edges: np.ndarray
    full_cols: np.ndarray        # global design columns of the FULL block
    coarse_cols: np.ndarray
    keys_sha256: str
    design_sha256: str

    @property
    def n_full(self) -> int:
        return N_FULL

    @property
    def n_topo(self) -> int:
        return len(self.topo_groups)

    def attrs(self, s: int) -> np.ndarray:
        return np.asarray(self.full_keys[s][0], dtype=np.int64)

    def edges(self, s: int) -> list[tuple[int, int, tuple[int, int, int]]]:
        return [(int(i), int(j), tuple(int(v) for v in e)) for i, j, e in self.full_keys[s][1]]


_STRUCTS: Structs | None = None


def canon_key(attrs: np.ndarray, edges: Sequence[tuple[int, int, Sequence[int]]],
              bond_cols: Sequence[int] | None = None) -> tuple:
    """Exact canonical key of one small attributed graph (existing implementation)."""
    attrs = np.asarray(attrs, dtype=np.int64)
    n, p = attrs.shape
    bond = {(int(i), int(j)): tuple(int(v) for v in e) for i, j, e in edges}
    if bond_cols is None:
        nb = len(edges[0][2]) if edges else 3
        bond_cols = tuple(range(nb))
    return E.canonical_key(list(range(n)), attrs, bond, tuple(range(p)), tuple(bond_cols))


def parent_key_of_full(key: tuple) -> tuple:
    nodes, edges = key
    nodes_c = tuple(tuple(int(a[c]) for c in COARSE_ATOM_COLS) for a in nodes)
    edges_c = tuple((int(e[0]), int(e[1]),
                     tuple(int(e[2][c]) for c in COARSE_BOND_COLS)) for e in edges)
    return (nodes_c, edges_c)


def _topo_name(n: int, m: int, deg: Sequence[int], done: set[str]) -> str:
    base = f"n{n}e{m}_deg{'.'.join(str(d) for d in sorted(deg))}"
    name, k = base, 1
    while name in done:
        k += 1
        name = f"{base}_v{k}"
    return name


def structures() -> Structs:
    global _STRUCTS
    if _STRUCTS is not None:
        return _STRUCTS
    path = USK / "data" / "lipo_design_cf_fitvocab_v1.npz"
    z = np.load(path)
    full = [ast.literal_eval(str(k)) for k in z["full_keys"]]
    coarse = [ast.literal_eval(str(k)) for k in z["coarse_keys"]]
    parent = np.asarray(z["full_parent"], dtype=np.int64)
    family = np.asarray(z["full_family"], dtype=np.int64)
    assert len(full) == N_FULL and len(coarse) == N_COARSE
    # attribute-erased topology key per FULL type (exact isomorphism class)
    topo_keys: list[str] = []
    n_nodes = np.zeros(N_FULL, dtype=np.int64)
    n_edges = np.zeros(N_FULL, dtype=np.int64)
    for s, (nodes, edges) in enumerate(full):
        n = len(nodes)
        n_nodes[s] = n
        n_edges[s] = len(edges)
        attrs = np.zeros((n, 9), dtype=np.int64)
        ed = [(int(e[0]), int(e[1]), (0, 0, 0)) for e in edges]
        topo_keys.append(repr(canon_key(attrs, ed)))
    uniq = sorted(set(topo_keys))
    tid = {k: i for i, k in enumerate(uniq)}
    topo_id = np.array([tid[k] for k in topo_keys], dtype=np.int64)
    groups: dict[int, np.ndarray] = {}
    for g in range(len(uniq)):
        groups[g] = np.nonzero(topo_id == g)[0].astype(np.int64)
    names: dict[int, str] = {}
    done: set[str] = set()
    for g in range(len(uniq)):
        mem = groups[g]
        s0 = int(mem[0])
        deg = np.zeros(n_nodes[s0], dtype=np.int64)
        for i, j, _ in full[s0][1]:
            deg[int(i)] += 1
            deg[int(j)] += 1
        nm = _topo_name(int(n_nodes[s0]), int(n_edges[s0]), deg.tolist(), done)
        done.add(nm)
        names[g] = nm
    _STRUCTS = Structs(
        full_keys=full, coarse_keys=coarse, parent=parent, family=family,
        topo_id=topo_id, topo_groups=groups, topo_names=names,
        n_nodes=n_nodes, n_edges=n_edges,
        full_cols=np.arange(BASE, BASE + N_FULL), coarse_cols=np.arange(0, BASE),
        keys_sha256=hashlib.sha256("".join(repr(k) for k in full).encode()).hexdigest(),
        design_sha256=sha256_file(path))
    return _STRUCTS


# ---------------------------------------------------------------------------
# semantic assets
# ---------------------------------------------------------------------------

_SEM: dict[str, Any] | None = None


def semantics() -> dict[str, Any]:
    """Load the pre-computed semantic matrices (P, M, S_REAL) and their descriptors."""
    global _SEM
    if _SEM is not None:
        return _SEM
    z = np.load(RUNS / "semantics.npz")
    out: dict[str, Any] = {
        "P": z["P"].astype(np.float64),
        "M": z["M"].astype(np.float64),
        "S": z["S"].astype(np.float64),
        "desc_indptr": z["desc_indptr"], "desc_indices": z["desc_indices"],
        "desc_data": z["desc_data"], "desc_types": z["desc_types"],
        "n_desc": int(z["n_desc"]), "path": rel(RUNS / "semantics.npz"),
        "sha256": sha256_file(RUNS / "semantics.npz"),
    }
    return out


# ---------------------------------------------------------------------------
# data rows, targets, support
# ---------------------------------------------------------------------------

_ROWS = None


def rows() -> dict[str, np.ndarray]:
    global _ROWS
    if _ROWS is None:
        r = A.rows()
        _ROWS = {"fit": r["fit"], "check": r["check"], "train": r["train"],
                 "valid": r["valid"], "test": r["test"],
                 "fold": np.asarray(A.folds(), dtype=np.int64)}
    return _ROWS


def X() -> np.ndarray:
    return A.X_norm()


def y() -> np.ndarray:
    return A.target("CONT")


def target_full(kind: str, fit_target_rows: np.ndarray | None = None) -> np.ndarray:
    """Target vector of length 4200. Q2 with fold-local reps if rows are given."""
    if kind == "CONT":
        return A.target("CONT")
    if fit_target_rows is not None:
        vals, _info = A.target_q2_fold(np.asarray(fit_target_rows, dtype=np.int64))
        return np.asarray(vals, dtype=np.float64)
    return A.target("Q2")


def q2_fold_info(fit_rows: np.ndarray) -> dict[str, Any]:
    return A.target_q2_fold(np.asarray(fit_rows, dtype=np.int64))[1]


def support(fit_rows: np.ndarray) -> dict[str, np.ndarray]:
    """Molecule and distinct-scaffold support of every structure column on ``fit_rows``."""
    d = A.C.check_data()
    doc, scaf = d.support(np.asarray(fit_rows, dtype=np.int64))
    return {"m_coarse": doc[:N_COARSE], "m_full": doc[N_COARSE:],
            "h_coarse": scaf[:N_COARSE], "h_full": scaf[N_COARSE:]}


def support_bin(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h)
    out = np.zeros(h.size, dtype=np.int64)
    for k, (lo, hi) in enumerate(BINS):
        out[(h >= lo) & (h <= hi)] = k
    return out


def make_perm(h_full: np.ndarray, topo_id: np.ndarray, seed: int) -> np.ndarray:
    """Permutation of FULL identities inside (topology group x support bin) cells."""
    rng = np.random.default_rng(seed)
    key = topo_id.astype(np.int64) * len(BINS) + support_bin(h_full)
    perm = np.arange(N_FULL, dtype=np.int64)
    for k in np.unique(key):
        idx = np.nonzero(key == k)[0]
        if idx.size > 1:
            perm[idx] = idx[rng.permutation(idx.size)]
    return perm


def cell_report(h_full: np.ndarray, topo_id: np.ndarray) -> dict[str, Any]:
    key = topo_id.astype(np.int64) * len(BINS) + support_bin(h_full)
    sizes = np.array([int((key == k).sum()) for k in np.unique(key)])
    return {"n_cells": int(sizes.size), "n_singleton_cells": int((sizes == 1).sum()),
            "n_structures_in_singleton_cells": int(sizes[sizes == 1].sum()),
            "n_structures_movable": int(sizes[sizes > 1].sum()),
            "cell_size_max": int(sizes.max()), "cell_size_median": float(np.median(sizes))}


# ---------------------------------------------------------------------------
# common basis per topology group
# ---------------------------------------------------------------------------


@dataclass
class GroupBasis:
    gid: int
    cols: np.ndarray            # local FULL indices
    knots: np.ndarray           # (m,) pooled positive quantiles
    scales: np.ndarray          # (m+1,) linear first
    transferable: bool
    n_pooled_positive: int
    n_knots_dropped: int
    rms: np.ndarray = field(default_factory=lambda: np.array([]))

    def n_basis(self) -> int:
        return 0 if not self.transferable else int(self.scales.size)

    def vec(self, x: np.ndarray, k: int) -> np.ndarray:
        if k == 0:
            return x * self.scales[0]
        t = float(self.knots[k - 1])
        return np.maximum(x - t, 0.0) * self.scales[k]

    def identities(self) -> dict[str, Any]:
        return {"gid": int(self.gid), "n_structures": int(self.cols.size),
                "knots": self.knots.tolist(), "scales": self.scales.tolist(),
                "transferable": bool(self.transferable),
                "n_pooled_positive": int(self.n_pooled_positive),
                "n_knots_dropped": int(self.n_knots_dropped)}


def _dedupe(vals: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    keep: list[float] = []
    for v in np.sort(np.asarray(vals, dtype=np.float64)):
        if not keep or abs(v - keep[-1]) > tol * max(1.0, abs(v)):
            keep.append(float(v))
    return np.asarray(keep, dtype=np.float64)


def build_group_basis(Xall: np.ndarray, rows: np.ndarray,
                      qs: Sequence[float] = Q4) -> dict[int, GroupBasis]:
    """Common knots + pooled support-RMS scales, fitted on ``rows`` only."""
    S = structures()
    rows = np.asarray(rows, dtype=np.int64)
    out: dict[int, GroupBasis] = {}
    for g, cols in S.topo_groups.items():
        xg = Xall[np.ix_(rows, BASE + cols)]
        pooled = xg.ravel()
        pos = pooled[pooled > 0.0]
        if pos.size == 0:
            out[g] = GroupBasis(gid=g, cols=cols, knots=np.zeros(0), scales=np.zeros(0),
                                transferable=False, n_pooled_positive=0, n_knots_dropped=0)
            continue
        raw = np.quantile(pos, np.asarray(qs, dtype=np.float64))
        knots = _dedupe(raw)
        vecs: list[np.ndarray] = [xg]
        for t in knots:
            vecs.append(np.maximum(xg - t, 0.0))
        scales = []
        kept_knots = []
        rms_list = []
        for k, v in enumerate(vecs):
            nz = v[v > 0.0]
            rms = float(np.sqrt(np.mean(nz ** 2))) if nz.size else 0.0
            if rms <= 0.0:
                if k > 0:
                    continue
                scales.append(0.0)
                rms_list.append(0.0)
                continue
            scales.append(1.0 / rms)
            rms_list.append(rms)
            if k > 0:
                kept_knots.append(knots[k - 1])
        out[g] = GroupBasis(gid=g, cols=cols, knots=np.asarray(kept_knots, dtype=np.float64),
                            scales=np.asarray(scales, dtype=np.float64),
                            transferable=bool(np.all(np.asarray(scales) > 0.0)),
                            n_pooled_positive=int(pos.size),
                            n_knots_dropped=int(len(knots) - len(kept_knots)),
                            rms=np.asarray(rms_list, dtype=np.float64))
    return out


def cs_basis(fit_rows: np.ndarray):
    """ASKC ADD-4 per-column knots + support-RMS on the COARSE+size slice [0, 413)."""
    Xtr = A.X_norm()[np.asarray(fit_rows, dtype=np.int64)][:, :BASE]
    return A.make_basis(Xtr, Q4, "ADD4-COARSE-SIZE", scale_by_rms=True)


# ---------------------------------------------------------------------------
# sharing blocks R and their factors
# ---------------------------------------------------------------------------


@dataclass
class RBranch:
    arm: str
    blocks: dict            # gid -> R (n_g x n_g)
    factors: dict           # gid -> L (n_g x n_g), R = L L^T with negatives clipped
    diag_min: float
    diag_max: float
    negative_mass: float
    perm: np.ndarray | None = None
    info: dict = field(default_factory=dict)


def d_of(h_full: np.ndarray) -> np.ndarray:
    h = np.asarray(h_full, dtype=np.float64)
    return h / (h + SUPPORT_CONST)


def r_branch(arm: str, h_full: np.ndarray, sem: dict[str, Any] | None = None,
             perm: np.ndarray | None = None) -> RBranch:
    S = structures()
    d = d_of(h_full)
    a = 1.0 / np.sqrt(1.0 + d)
    blocks: dict[int, np.ndarray] = {}
    factors: dict[int, np.ndarray] = {}
    neg = 0.0
    if arm == "PARENT":
        base = np.asarray(sem["P"] if sem else semantics()["P"], dtype=np.float64)
    elif arm in ("REAL", "RANDOM-0", "RANDOM-1", "RANDOM-2"):
        Sm = np.asarray(sem["S"] if sem else semantics()["S"], dtype=np.float64)
        if arm == "REAL":
            base = Sm
        else:
            k = int(arm.split("-")[1])
            p = np.arange(N_FULL, dtype=np.int64) if perm is None else np.asarray(perm, dtype=np.int64)
            base = Sm[np.ix_(p, p)]
    else:
        base = None
    for g, cols in S.topo_groups.items():
        n = cols.size
        if arm == "INDEPENDENT":
            R = np.eye(n, dtype=np.float64)
        elif arm == "SUPPORT":
            R = np.diag(d[cols])
        else:
            dg = d[cols] / (1.0 + d[cols])
            aa = a[cols][:, None] * a[cols][None, :]
            R = np.diag(dg) + aa * base[np.ix_(cols, cols)]
        w, V = np.linalg.eigh(R)
        neg += float(-w[w < 0].sum())
        w = np.clip(w, 0.0, None)
        blocks[g] = R
        factors[g] = V * np.sqrt(w)[None, :]
    allR = np.concatenate([np.diag(blocks[g]) for g in sorted(blocks.keys())])
    br = RBranch(arm=arm, blocks=blocks, factors=factors,
                 diag_min=float(allR.min()), diag_max=float(allR.max()),
                 negative_mass=float(neg), perm=perm)
    br.info = {
        "arm": arm, "diag_min": br.diag_min, "diag_max": br.diag_max,
        "negative_eigen_mass": br.negative_mass,
        "n_zero_diag": int((allR <= 0.0).sum()),
        "trace_over_structures": float(allR.sum() / N_FULL),
        "block_trace_mean": float(np.mean([float(np.trace(b)) for b in blocks.values()])),
        "n_blocks": int(len(blocks)),
    }
    return br


def full_train_kernel(rows_a: np.ndarray, gb: dict[int, GroupBasis], br: RBranch,
                      Xall: np.ndarray) -> np.ndarray:
    n = rows_a.size
    K = np.zeros((n, n), dtype=np.float64)
    for g, G in gb.items():
        if not G.transferable:
            continue
        x = Xall[np.ix_(rows_a, BASE + G.cols)]
        L = br.factors[g]
        for k in range(G.n_basis()):
            Z = G.vec(x, k) @ L
            K += Z @ Z.T
    return K


def full_cross(rows_a: np.ndarray, rows_b: np.ndarray, gb: dict[int, GroupBasis],
               br: RBranch, Xall: np.ndarray,
               zero_cols_a: Iterable[int] | None = None) -> np.ndarray:
    na, nb = rows_a.size, rows_b.size
    K = np.zeros((na, nb), dtype=np.float64)
    zero = None
    if zero_cols_a is not None:
        zero = np.zeros(N_FULL, dtype=bool)
        zc = np.asarray(list(zero_cols_a), dtype=np.int64)
        if zc.size:
            zero[zc] = True
    for g, G in gb.items():
        if not G.transferable:
            continue
        xa = Xall[np.ix_(rows_a, BASE + G.cols)]
        xb = Xall[np.ix_(rows_b, BASE + G.cols)]
        if zero is not None and zero[G.cols].any():
            xa = xa.copy()
            xa[:, zero[G.cols]] = 0.0
        L = br.factors[g]
        for k in range(G.n_basis()):
            Za = G.vec(xa, k) @ L
            Zb = G.vec(xb, k) @ L
            K += Za @ Zb.T
    return K


def cs_train_kernel(spec, rows_a: np.ndarray, Xall: np.ndarray) -> np.ndarray:
    B = spec.build(Xall[np.asarray(rows_a, dtype=np.int64)][:, :BASE])
    return B @ B.T


def cs_cross(spec, rows_a: np.ndarray, rows_b: np.ndarray, Xall: np.ndarray) -> np.ndarray:
    Ba = spec.build(Xall[np.asarray(rows_a, dtype=np.int64)][:, :BASE])
    Bb = spec.build(Xall[np.asarray(rows_b, dtype=np.int64)][:, :BASE])
    return Ba @ Bb.T


# ---------------------------------------------------------------------------
# ridge on the centred, trace-normalised kernel
# ---------------------------------------------------------------------------


@dataclass
class Ridge:
    trace: float
    w: np.ndarray
    V: np.ndarray
    rank: int
    rank_stringent: int
    cond: float
    negative_mass: float
    fit_rows: np.ndarray
    col_mean: np.ndarray | None = None
    trace_cs: float = 0.0
    trace_full: float = 0.0

    @classmethod
    def build(cls, K_raw: np.ndarray, fit_rows: np.ndarray,
              K_cs_raw: np.ndarray | None = None) -> "Ridge":
        Kc = A.center_kernel(K_raw)
        tr = float(np.trace(Kc))
        Kn = Kc / tr
        w, V = A.eig_desc(Kn)
        wmax = max(float(w[0]), 1e-300)
        pos = w > 0
        rank = int(np.sum(w > wmax * 1e-10))
        rank_s = int(np.sum(w > wmax * 1e-12))
        cond = float(wmax / w[pos].min()) if pos.any() else float("inf")
        neg = float(-w[w < 0].sum()) if (w < 0).any() else 0.0
        tc = 0.0
        if K_cs_raw is not None:
            tc = float(np.trace(A.center_kernel(K_cs_raw)))
        return cls(trace=tr, w=w, V=V, rank=rank, rank_stringent=rank_s, cond=cond,
                   negative_mass=neg, fit_rows=np.asarray(fit_rows, dtype=np.int64),
                   col_mean=np.asarray(K_raw.mean(axis=0), dtype=np.float64),
                   trace_cs=tc, trace_full=tr - tc)

    def lambda_for(self, df: float) -> float | None:
        if df >= self.rank:
            return None
        return A.lambda_for_df(self.w, float(df))

    def solve(self, y_full: np.ndarray, lam: float) -> dict[str, Any]:
        ytr = np.asarray(y_full, dtype=np.float64)[self.fit_rows]
        sol = A.solve_alpha(np.zeros((0, 0)), ytr, lam, eig=(self.w, self.V))
        return {"alpha": sol["alpha"], "intercept": sol["intercept"],
                "df_actual": float(A.df_of(self.w, lam)), "rank_used": int(sol["rank_used"]),
                "lambda": float(lam)}

    def predict(self, K_cross_raw: np.ndarray, sol: dict[str, Any]) -> np.ndarray:
        """``b + (k(x)^T alpha - m^T alpha)/trace`` for the centred-kernel solution.

        ``m`` is the training column mean of the raw kernel; the constant correction is
        exact because the (centred) solution has zero mean and does not cancel.
        """
        alpha = np.asarray(sol["alpha"], dtype=np.float64)
        corr = float(self.col_mean @ alpha) if self.col_mean is not None else 0.0
        return sol["intercept"] + (K_cross_raw @ alpha - corr) / self.trace

    def spectrum(self) -> dict[str, Any]:
        nz = self.w[self.w > 0]
        return {"trace_centred": self.trace, "trace_coarse_size_centred": self.trace_cs,
                "trace_full_centred": self.trace_full,
                "full_trace_fraction": (self.trace_full / self.trace) if self.trace > 0 else None,
                "rank_1e-10": self.rank, "rank_1e-12": self.rank_stringent,
                "eig_max": float(self.w[0]) if self.w.size else None,
                "eig_min_positive": float(nz.min()) if nz.size else None,
                "condition_number": self.cond, "negative_eigen_mass": self.negative_mass,
                "eig_quantiles": np.quantile(self.w, [0.0, 0.01, 0.05, 0.5, 0.95, 1.0]).tolist()}


def primal_coefficients(br: RBranch, gb: dict[int, GroupBasis], fit_rows: np.ndarray,
                        Xall: np.ndarray, alpha: np.ndarray, ridge: Ridge) -> dict[int, np.ndarray]:
    """beta_{g,k} = R_g B_{g,k}^T alpha / trace, in the scaled basis."""
    out: dict[int, np.ndarray] = {}
    a = np.asarray(alpha, dtype=np.float64) / ridge.trace
    for g, G in gb.items():
        if not G.transferable:
            out[g] = np.zeros((G.cols.size, 0))
            continue
        x = Xall[np.ix_(fit_rows, BASE + G.cols)]
        Bs = np.stack([G.vec(x, k) for k in range(G.n_basis())], axis=2)  # n x n_g x K
        c = np.einsum("nsk,n->sk", Bs, a)
        out[g] = br.blocks[g] @ c
    return out


def structural_contributions(br: RBranch, gb: dict[int, GroupBasis], beta: dict[int, np.ndarray],
                             Xall: np.ndarray, eval_rows: np.ndarray,
                             mask_cols: Iterable[int] | None = None) -> np.ndarray:
    """Per-structure function value f_s(x_s) on eval rows, shape (n_eval, 1116)."""
    out = np.zeros((eval_rows.size, N_FULL), dtype=np.float64)
    mask = None
    if mask_cols is not None:
        mask = np.zeros(N_FULL, dtype=bool)
        mc = np.asarray(list(mask_cols), dtype=np.int64)
        if mc.size:
            mask[mc] = True
    for g, G in gb.items():
        if not G.transferable or beta[g].size == 0:
            continue
        x = Xall[np.ix_(eval_rows, BASE + G.cols)]
        if mask is not None and mask[G.cols].any():
            x = x.copy()
            x[:, mask[G.cols]] = 0.0
        f = np.zeros_like(x)
        for k in range(G.n_basis()):
            f += G.vec(x, k) * beta[g][:, k][None, :]
        out[:, G.cols] = f
    return out


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def cont_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return A.full_metrics(np.asarray(y_true, dtype=np.float64), np.asarray(pred, dtype=np.float64),
                          A.target_constant("CONT"))


def q2_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    pr = np.asarray(pred, dtype=np.float64)
    m = A.point_metrics(yt, pr, A.target_constant("Q2"))
    auc = A.C.binary_auc(yt, pr, float(A.C.Q50))
    m.update({f"auc_q50_{k}": v for k, v in auc.items()})
    return m


def same_q4_direction(rows_sel: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, Any]:
    return A.pair_direction_metrics(rows_sel, preds)
