"""Shared frozen-asset access, internal splits and metrics for USK-v0.

Round: ``understandable-structural-knowledge-v0``
Protocol: ``PROTOCOL.md`` in the round directory.

Nothing here fits, selects or mutates anything: it only resolves *frozen,
tracked* assets, rebuilds the historical input design byte-identically, and
provides the deterministic internal (Train-only) partitions and metrics used by
every later phase.

Memory discipline (the round has to survive on a 27 GB box): the HIV design is
kept as ``scipy.sparse`` and never densified for more than one bounded block.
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
from typing import Any, Iterable, Sequence

import numpy as np
import scipy.sparse as sp

ROUND_ID = "understandable-structural-knowledge-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
FIGURES = ANALYSIS / "figures"
DATA = ROUND / "data"          # label-free / large caches (git-ignored by **/data/**)

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
SGA = SS / "structural_gain_attribution_v1"
SFL = SS / "structural_function_learning_v0"
ISRD = SS / "interpretable_structural_rule_discovery_v1"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"
LCRC2 = SS / "lcrc_molnet_benchmark_pilot_v2"

# ---- HIV frozen inputs -----------------------------------------------------
HIV_BUNDLE = SGA / "bundle" / "sav1_inputs.npz"
HIV_BUNDLE_META = SGA / "bundle" / "sav1_inputs_meta.json"
HIV_REGISTRY = {
    "C": SGA / "analysis" / "registry_v1" / "structure_registry_coarse_v1.csv",
    "F": SGA / "analysis" / "registry_v1" / "structure_registry_full_v1.csv",
}
HIV_RAW = LCRC2 / "analysis" / "source" / "raw" / "lcrc_raw_v2" / "ogbg-molhiv.npz"
HIV_OGB_RAW = REPO / "data" / "ogb" / "ogbg_molhiv"
HIV_SCAFFOLDS = MSDS / "data" / "molhiv_scaffolds.npz"
HIV_INSTANCES = MSDS / "data" / "phaseA_instances.npz"
HIV_CF_DESIGN = MSDS / "data" / "design_CF.npz"

# ---- Lipo frozen inputs (official OGB ogbg-mollipo, official scaffold split)
LIPO_OGB = REPO / "data" / "ogb" / "ogbg_mollipo"
LIPO_LABELS = SS / "lcrc_lipo_context_small_s0_v1" / "data" / "labels_v1.npz"
LIPO_SPLIT = SS / "lcrc_lipo_context_small_s0_v1" / "data" / "split_v1.json"

# ---- frozen model / prediction assets --------------------------------------
SFL_PRED = SFL / "analysis" / "predictions"
SFL_MODELS = SFL / "analysis" / "models"
XGB_ALL_JSON = ISRD / "analysis" / "models" / "XGB-ALL.json"

SPLITS = ("train", "valid", "test")
SPLIT_N = {"train": 32901, "valid": 4113, "test": 4113}
HIV_N_C = 754
HIV_N_F = 3652
HIV_WIDTH = 2 + HIV_N_C + HIV_N_F

LIPO_SPLIT_N = {"train": 3360, "valid": 420, "test": 420}
LIPO_WIDTH = 4            # log1p(n_atoms), log1p(n_bonds), C..., F...
LIPO_STRUCT_OFFSET = 2

FAMILIES = ("size-2", "size-3", "size-4", "cycle-5", "cycle-6")
FAMILY_SIZE = {"size-2": 2, "size-3": 3, "size-4": 4, "cycle-5": 5, "cycle-6": 6}
COARSE_ATOM_COLUMNS = (0, 3, 7)
COARSE_BOND_COLUMNS = (0,)
FROZEN_VOCAB_RULES = {
    "COARSE": {"min_mol": 20, "min_scaffold": 5, "max_per_family": 256},
    "FULL": {"min_mol": 5, "min_scaffold": 3, "max_per_family": 1024},
}


# ---------------------------------------------------------------------------
# generic IO / hashing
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


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                              check=False).stdout.strip()

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": bool(status), "status_short": status.splitlines()[:20]}


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                           "numpy": np.__version__, "cpu_count": os.cpu_count()}
    for name in ("scipy", "sklearn", "pandas", "torch", "xgboost", "rdkit"):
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
        print(f"[{self.label}] done in {self.seconds:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank); 1-based."""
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


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys > 0)
    precision = tp / np.arange(1, ys.size + 1)
    n_pos = int((y > 0).sum())
    if n_pos == 0:
        return float("nan")
    return float((precision * (ys > 0)).sum() / n_pos)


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
    return {"n": int(y.size), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err))}


def hiv_metrics(y: np.ndarray, z: np.ndarray) -> dict[str, float]:
    return {"n": int(np.size(y)), "roc_auc": roc_auc(y, z), "average_precision": average_precision(y, z),
            "bce": bce_logits(z, y), "brier": brier(z, y)}


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, statistic, n_boot: int = 1000,
                 seed: int = SEED, alpha: float = 0.05) -> dict[str, Any]:
    """Cluster bootstrap over ``groups`` (paired/clustered resampling)."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    buckets = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        take = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([buckets[t] for t in take])
        stats[b] = statistic(values[idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"point": float(statistic(values)), "lo": float(lo), "hi": float(hi),
            "n_boot": n_boot, "n_clusters": int(uniq.size), "scale": "cluster bootstrap (seed 0)"}


# ---------------------------------------------------------------------------
# HIV frozen data
# ---------------------------------------------------------------------------


def _molhiv_n_bonds() -> np.ndarray:
    with np.load(HIV_RAW) as z:
        return ((np.asarray(z["bond_ptr"])[1:] - np.asarray(z["bond_ptr"])[:-1]) // 2).astype(np.int64)


class HIV:
    """Frozen SGA-v1 MolHIV inputs + the historical 4408-column design."""

    def __init__(self) -> None:
        with np.load(HIV_BUNDLE) as z:
            self.y = np.asarray(z["y"], dtype=np.int64)
            self.n_atoms = np.asarray(z["n_atoms"], dtype=np.int64)
            self.rows = {k: np.asarray(z[f"rows_{k}"], dtype=np.int64) for k in SPLITS}
            self.C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]),
                                   shape=(self.y.size, HIV_N_C))
            self.F = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]),
                                   shape=(self.y.size, HIV_N_F))
        self.n = int(self.y.size)
        self.n_bonds = _molhiv_n_bonds()
        self.size_log = np.column_stack([np.log1p(self.n_atoms.astype(np.float64)),
                                        np.log1p(self.n_bonds.astype(np.float64))])
        self._scaffold = None

    # structures as one CSR block [C | F]
    def struct(self) -> sp.csr_matrix:
        return sp.hstack([self.C, self.F], format="csr")

    @property
    def scaffold(self) -> np.ndarray:
        if self._scaffold is None:
            with np.load(HIV_SCAFFOLDS) as z:
                self._scaffold = np.asarray(z["scaffolds"]).astype(str)
        return self._scaffold

    def split_code(self) -> np.ndarray:
        code = np.zeros(self.n, dtype=np.int8)
        for i, k in enumerate(SPLITS):
            code[self.rows[k]] = i
        return code

    def nn_design(self, rows: np.ndarray | None = None) -> tuple[sp.csr_matrix, dict[str, Any]]:
        """Historical Phase-C design: [zsize | C | F]; size terms Train-standardised+clipped."""
        sel = np.arange(self.n) if rows is None else np.asarray(rows, dtype=np.int64)
        train = self.rows["train"]
        mu = self.size_log[train].mean(axis=0)
        sd = self.size_log[train].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        size = np.clip((self.size_log[sel] - mu) / sd, -10.0, 10.0)
        block = sp.hstack([sp.csr_matrix(size.astype(np.float64)),
                           self.C[sel], self.F[sel]], format="csr")
        meta = {"size_mean": mu, "size_std": sd, "size_clip": 10.0, "fit_on": "Train only",
                "structure_scale": "frozen count/sqrt(n_atoms)"}
        return block, meta


def hiv_registry() -> dict[str, Any]:
    import pandas as pd

    return {g: pd.read_csv(p, keep_default_na=False) for g, p in HIV_REGISTRY.items()}


def hiv_instances() -> dict[str, Any]:
    return dict(np.load(HIV_INSTANCES, allow_pickle=True))


def full_parent_columns() -> np.ndarray:
    """COARSE column index of each FULL column's parent (-1 when outside the vocabulary)."""
    reg = hiv_registry()
    inst = hiv_instances()
    full_parent = np.asarray(inst["full_parent"], dtype=np.int64)
    c_dtid = reg["C"]["discovered_type_id"].to_numpy().astype(np.int64)
    c_col_of = {int(d): i for i, d in enumerate(c_dtid)}
    return np.array([c_col_of.get(int(full_parent[d]), -1) for d in reg["F"]["discovered_type_id"]],
                    dtype=np.int64)


# ---------------------------------------------------------------------------
# frozen predictions
# ---------------------------------------------------------------------------


class FrozenPreds:
    """Per-molecule frozen predictions keyed by the official row order."""

    def __init__(self) -> None:
        self.n = 41127
        self.sources: dict[str, dict[str, Any]] = {}
        self._files: dict[str, Path] = {}
        self._cache: dict[str, np.ndarray] = {}

        def add(name: str, path: Path, note: str) -> None:
            if path.exists():
                self.sources[name] = {"path": rel(path), "sha256": sha256_file(path), "note": note}
                self._files[name] = path

        add("ADD-NN", SFL_PRED / "H-NN-ADD.npz", "historical additive NN (SFL-v0 H-NN-ADD)")
        add("MLP", SFL_PRED / "H-NN-JOINT.npz", "plain MLP on the same 4408 columns")
        add("ADD-TREE", SFL_PRED / "H-ADD-TREE.npz", "historical additive tree ensemble")
        add("XGB-ALL", SFL_PRED / "XGB-ALL.npz", "gradient boosting on the same columns")
        add("LINEAR", SFL_PRED / "L-BAL-STD_C0.0003.npz", "strong-regularised linear, C=3e-4")
        add("COUNT-ALL", SFL_PRED / "COUNT-ALL.npz", "size/count-only reference")
        add("LCRC-A", LCRC2 / "analysis" / "runs" / "ogbg-molhiv_s0" / "train_predictions.npz",
            "graph model (LCRC-A) on the same official split")

    def _load_npz(self, name: str) -> dict[str, Any]:
        return dict(np.load(self._files[name], allow_pickle=True))

    def logit(self, name: str) -> np.ndarray:
        """Full-length (41127) logit vector in the official row order."""
        if name in self._cache:
            return self._cache[name]
        z = self._load_npz(name)
        out = np.full(self.n, np.nan, dtype=np.float64)
        if name in ("ADD-NN", "MLP"):
            for k in SPLITS:
                out[HIV_rows(k)] = np.asarray(z[f"pred_{k}"], dtype=np.float64)
        elif name == "LCRC-A":
            vals = np.asarray(z["raw"], dtype=np.float64).reshape(-1)
            if np.array_equal(np.asarray(z["rows"]), HIV_rows("train")):
                for k in SPLITS:  # one file per split in this run directory
                    f = self._files[name].parent / f"{k}_predictions.npz"
                    if f.exists():
                        zz = np.load(f, allow_pickle=True)
                        out[np.asarray(zz["rows"], dtype=np.int64)] = \
                            np.asarray(zz["raw"], dtype=np.float64).reshape(-1)
            else:
                out = vals
        else:
            out = np.asarray(z["logit"], dtype=np.float64)
        self._cache[name] = out
        return out


_ROWS: dict[str, np.ndarray] | None = None


def HIV_rows(split: str) -> np.ndarray:
    global _ROWS
    if _ROWS is None:
        with np.load(HIV_BUNDLE) as z:
            _ROWS = {k: np.asarray(z[f"rows_{k}"], dtype=np.int64) for k in SPLITS}
    return _ROWS[split]


# ---------------------------------------------------------------------------
# deterministic internal partitions (Train only, scaffold-group level)
# ---------------------------------------------------------------------------


def _group_hash(key: str, seed: int) -> int:
    payload = f"{ROUND_ID}|{seed}|{key}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def group_partition(groups: np.ndarray, rows: np.ndarray, frac_check: float = 0.20,
                    seed: int = SEED) -> dict[str, Any]:
    """Split ``rows`` into D_fit / D_check by scaffold group hash (no group is split)."""
    keys = np.asarray(groups)[rows].astype(str)
    uniq = np.unique(keys)
    order = sorted(uniq.tolist(), key=lambda g: (_group_hash(g, seed), g))
    sizes = {g: int((keys == g).sum()) for g in order}
    target = frac_check * rows.size
    check_groups: list[str] = []
    total = 0
    for g in order:
        if total >= target:
            break
        check_groups.append(g)
        total += sizes[g]
    check_set = set(check_groups)
    is_check = np.array([k in check_set for k in keys], dtype=bool)
    return {"rows": rows, "fit": rows[~is_check], "check": rows[is_check],
            "n_groups_fit": len(uniq) - len(check_groups), "n_groups_check": len(check_groups),
            "rows_check": rows[is_check], "greedy_reason": "group hash order, stop at >=20%"}


def group_folds(groups: np.ndarray, rows: np.ndarray, k: int = 3, seed: int = SEED) -> np.ndarray:
    """Deterministic scaffold-group k-fold assignment for ``rows`` (values 0..k-1)."""
    keys = np.asarray(groups)[rows].astype(str)
    uniq = np.unique(keys)
    order = sorted(uniq.tolist(), key=lambda g: (_group_hash(g, seed + 1), g))
    sizes = {g: int((keys == g).sum()) for g in order}
    assign: dict[str, int] = {}
    load = [0] * k
    for g in order:                      # greedy: place the largest group first
        sizes_g = sizes[g]
        j = int(np.argmin(load))
        assign[g] = j
        load[j] += sizes_g
    return np.array([assign[kk] for kk in keys], dtype=np.int8)


def build_internal(frac_check: float = 0.20) -> dict[str, Any]:
    hiv = HIV()
    part = group_partition(hiv.scaffold, hiv.rows["train"], frac_check=frac_check)
    folds = group_folds(hiv.scaffold, part["fit"], k=3)
    return {"hiv": {"fit": part["fit"], "check": part["check"], "folds": folds,
                    "n_groups_check": part["n_groups_check"]}}


# ---------------------------------------------------------------------------
# Lipo (official OGB ogbg-mollipo, official scaffold split)
# ---------------------------------------------------------------------------


def _read_csv_gz(path: Path) -> np.ndarray:
    import pandas as pd

    with __import__("gzip").open(path, "rt") as fh:
        return pd.read_csv(fh, header=None).values


class Lipo:
    """Official ogbg-mollipo graphs, labels, smiles and official scaffold split."""

    def __init__(self) -> None:
        root = LIPO_OGB
        num_nodes = np.loadtxt(__import__("gzip").open(root / "raw" / "num-node-list.csv.gz", "rt"),
                               dtype=np.int64)
        num_edges = np.loadtxt(__import__("gzip").open(root / "raw" / "num-edge-list.csv.gz", "rt"),
                               dtype=np.int64)
        node_feat = _read_csv_gz(root / "raw" / "node-feat.csv.gz").astype(np.int16)
        edge = _read_csv_gz(root / "raw" / "edge.csv.gz").astype(np.int32)
        edge_feat = _read_csv_gz(root / "raw" / "edge-feat.csv.gz").astype(np.int16)
        label = np.loadtxt(__import__("gzip").open(root / "raw" / "graph-label.csv.gz", "rt"),
                           dtype=np.float64)
        import pandas as pd

        with __import__("gzip").open(root / "mapping" / "mol.csv.gz", "rt") as fh:
            mol = pd.read_csv(fh)
        self.smiles = [str(s) for s in mol["smiles"].tolist()]
        self.mol_id = [str(s) for s in mol["mol_id"].tolist()]
        with np.load(LIPO_LABELS) as z:
            y_ref = np.asarray(z["y"], dtype=np.float64)
        if y_ref.size != label.size or not np.allclose(y_ref, label, atol=1e-9):
            raise ValueError("cached Lipo labels differ from the OGB raw label column")
        self.y = label
        self.n_atoms = num_nodes.astype(np.int32)
        self.n_bonds = num_edges.astype(np.int32)
        self.atom_feat = node_feat
        self.bond_feat = edge_feat
        self.edge = edge
        self.atom_offsets = np.zeros(num_nodes.size + 1, dtype=np.int64)
        np.cumsum(num_nodes, out=self.atom_offsets[1:])
        self.edge_offsets = np.zeros(num_edges.size + 1, dtype=np.int64)
        np.cumsum(num_edges, out=self.edge_offsets[1:])
        self.n = int(num_nodes.size)
        split = read_json(LIPO_SPLIT)
        self.rows = {k: np.asarray(v, dtype=np.int64) for k, v in split["rows"].items()}
        self._scaffold = None
        # physical undirected bonds (OGB molipo raw stores each bond once)
        bu, bv, bf = [], [], []
        for g in range(self.n):
            lo, hi = int(self.edge_offsets[g]), int(self.edge_offsets[g + 1])
            src, dst = edge[lo:hi, 0], edge[lo:hi, 1]
            n = int(num_nodes[g])
            u = np.minimum(src, dst).astype(np.int32)
            v = np.maximum(src, dst).astype(np.int32)
            f = edge_feat[lo:hi].astype(np.int16)
            order = np.lexsort((v, u))
            u, v, f = u[order], v[order], f[order]
            assert np.unique(u.astype(np.int64) * n + v).size == u.size, f"graph {g} duplicate bond"
            bu.append(u)
            bv.append(v)
            bf.append(f)
        self.bond_u = np.concatenate(bu)
        self.bond_v = np.concatenate(bv)
        self.bond_attr = np.concatenate(bf)
        self.bond_offsets = self.edge_offsets
        self.split_code = np.zeros(self.n, dtype=np.int8)
        for i, k in enumerate(SPLITS):
            self.split_code[self.rows[k]] = i

    def scaffold_smiles(self) -> list[str]:
        """Deterministic Murcko scaffold SMILES (used only for internal partitioning)."""
        if self._scaffold is None:
            from rdkit import Chem, RDLogger
            from rdkit.Chem.Scaffolds import MurckoScaffold

            RDLogger.DisableLog("rdApp.*")
            out = []
            for smi in self.smiles:
                mol = Chem.MolFromSmiles(smi)
                out.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                           if mol is not None else "")
            self._scaffold = np.array(out, dtype=str)
        return list(self._scaffold)

    @property
    def scaffold(self) -> np.ndarray:
        if self._scaffold is None:
            self.scaffold_smiles()
        return self._scaffold


def hiv_scaffold_group_keys() -> np.ndarray:
    return HIV().scaffold
