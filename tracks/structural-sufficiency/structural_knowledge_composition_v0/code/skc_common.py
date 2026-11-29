"""Shared frozen-asset access for Structural Knowledge Composition v0.

Round: ``structural-knowledge-composition-v0``.  Nothing here fits or selects
anything on its own: it resolves the frozen predecessor assets by *canonical
key*, rebuilds the frozen NORM design with exact integer counts, re-enumerates
the real subgraph instances of B/E/F from the frozen OGB graphs, and provides
the deterministic helpers (matching, piecewise-linear basis, ridge) used by the
phase scripts.

Memory discipline (the round must survive a 27 GB box with other work running):
the Lipo design is small (4200 x 1529) but every helper that could densify is
written to either use the sparse form or to work on one bounded block at a
time.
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
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

ROUND_ID = "structural-knowledge-composition-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
DATA = ROUND / "data"
FIGURES = ANALYSIS / "figures"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
USK = SS / "understandable_structural_knowledge_v0"
SKR = SS / "structural_knowledge_validity_representation_v1"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"

sys.path.insert(0, str(USK / "code"))
sys.path.insert(0, str(MSDS / "code"))
import usk_common as U  # noqa: E402  (frozen predecessor loaders)
import msds_enum as E  # noqa: E402  (frozen real-subgraph enumerator)

FROZEN = json.loads((CONFIGS / "frozen.json").read_text())

B_KEY = FROZEN["structures"]["B"]["key"]
E_KEY = FROZEN["structures"]["E"]["key"]
F_KEY = FROZEN["structures"]["F"]["key"]

N_SIZE = 2


# ---------------------------------------------------------------------------
# IO / hashing / provenance
# ---------------------------------------------------------------------------


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=U._json_default) + "\n")
    return U.sha256_file(path)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def rel(path: Path | str) -> str:
    return U.rel(path)


def sha256_file(path: Path | str) -> str:
    return U.sha256_file(path)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return True


def environment() -> dict[str, Any]:
    return {"round_id": ROUND_ID, "seed": SEED, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(),
            "git_commit": git_commit(), "git_dirty": git_dirty(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


# ---------------------------------------------------------------------------
# frozen data
# ---------------------------------------------------------------------------


class Lipo:
    """Frozen Lipo molecules + the CHECK (D_fit-only) structure vocabulary."""

    def __init__(self) -> None:
        self.uc = U.Lipo()
        self.n = int(self.uc.n)
        self.y = np.asarray(self.uc.y, dtype=np.float64)
        self.n_atoms = np.asarray(self.uc.n_atoms, dtype=np.int64)
        self.n_bonds = np.asarray(self.uc.n_bonds, dtype=np.int64)
        self.smiles = list(self.uc.smiles)
        self.mol_id = list(self.uc.mol_id)
        self.scaffold = np.asarray(self.uc.scaffold, dtype=str)
        self.split = {k: np.asarray(v, dtype=np.int64) for k, v in self.uc.rows.items()}
        internal = dict(np.load(USK / "data" / "internal_splits.npz"))
        self.d_fit = np.asarray(internal["lipo_fit"], dtype=np.int64)
        self.d_check = np.asarray(internal["lipo_check"], dtype=np.int64)
        self._load_vocab("check")

    def _load_vocab(self, scope: str) -> None:
        path = USK / "data" / ("lipo_design_cf_fitvocab_v1.npz" if scope == "check"
                               else "lipo_design_cf_v1.npz")
        z = np.load(path)
        self.scope = scope
        self.raw = z
        self.C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]),
                              shape=(self.n, int(np.asarray(z["coarse_keys"]).size)),
                              dtype=np.float64)
        self.F = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]),
                              shape=(self.n, int(np.asarray(z["full_keys"]).size)),
                              dtype=np.float64)
        # exact integer counts from count/sqrt(N)
        scale = np.sqrt(np.maximum(self.n_atoms.astype(np.float64), 1.0))
        self.C_int, self.C_err = _to_int(self.C, scale)
        self.F_int, self.F_err = _to_int(self.F, scale)
        self.coarse_keys = [str(k) for k in z["coarse_keys"]]
        self.full_keys = [str(k) for k in z["full_keys"]]
        self.coarse_family = np.asarray(z["coarse_family"], dtype=np.int64)
        self.full_family = np.asarray(z["full_family"], dtype=np.int64)
        self.coarse_doc = np.asarray(z["coarse_doc"], dtype=np.int64)  # vocabulary-fit doc
        self.coarse_scaffold = np.asarray(z["coarse_scaffold"], dtype=np.int64)
        self.full_doc = np.asarray(z["full_doc"], dtype=np.int64)
        self.full_scaffold = np.asarray(z["full_scaffold"], dtype=np.int64)
        self.full_parent = np.asarray(z["full_parent"], dtype=np.int64)
        fams = np.array(U.FAMILIES, dtype=object)
        self.coarse_family_name = fams[self.coarse_family]
        self.full_family_name = fams[self.full_family]
        self.n_coarse = len(self.coarse_keys)
        self.n_full = len(self.full_keys)
        self.n_struct = self.n_coarse + self.n_full

    # -- views ---------------------------------------------------------
    def keys(self) -> list[str]:
        return list(self.coarse_keys) + list(self.full_keys)

    def granularity(self) -> np.ndarray:
        return np.array(["COARSE"] * self.n_coarse + ["FULL"] * self.n_full)

    def family(self) -> np.ndarray:
        return np.concatenate([self.coarse_family_name, self.full_family_name]).astype(str)

    def structure_counts(self) -> sp.csr_matrix:
        return sp.hstack([self.C_int, self.F_int], format="csr").astype(np.int32)

    def design_norm(self, rows: np.ndarray | None = None) -> sp.csr_matrix:
        """The frozen CHECK NORM design ``[size(2) | count/sqrt(N)]`` on ``rows``."""
        sel = np.arange(self.n) if rows is None else np.asarray(rows, dtype=np.int64)
        sl = np.column_stack([np.log1p(self.n_atoms.astype(np.float64)),
                              np.log1p(self.n_bonds.astype(np.float64))])
        mu = sl[self.d_fit].mean(axis=0)
        sd = sl[self.d_fit].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        size = np.clip((sl[sel] - mu) / sd, -10.0, 10.0)
        scale = np.sqrt(np.maximum(self.n_atoms[sel].astype(np.float64), 1.0))
        C = sp.diags(1.0 / scale) @ self.C[sel]
        F = sp.diags(1.0 / scale) @ self.F[sel]
        return sp.hstack([sp.csr_matrix(size), C, F], format="csr").astype(np.float64)

    def key_index(self, key: str, granularity: str) -> int:
        """Column of ``key`` in the structure block (0-based over COARSE then FULL).

        Resolution is by *parsed* canonical tuple identity, so a different
        serialisation of the same key still resolves; a pure string match is never
        the only identity check.
        """
        keys = self.coarse_keys if granularity == "COARSE" else self.full_keys
        off = 0 if granularity == "COARSE" else self.n_coarse
        want = _key_tuple(key)
        for i, k in enumerate(keys):
            if _key_tuple(k) == want:
                return off + i
        return -1


def _to_int(M: sp.csr_matrix, scale: np.ndarray) -> tuple[sp.csr_matrix, float]:
    M = M.tocsr(copy=True)
    dev = M.data * np.repeat(scale, np.diff(M.indptr))
    err = float(np.abs(dev - np.round(dev)).max()) if dev.size else 0.0
    M.data = np.round(dev).astype(np.int32)
    M.sum_duplicates()
    M.sort_indices()
    return M.astype(np.int32), err


_CACHE: dict[str, Any] = {}


def lipo() -> Lipo:
    if "lipo" not in _CACHE:
        _CACHE["lipo"] = Lipo()
    return _CACHE["lipo"]


def predictions(scope: str) -> dict[str, np.ndarray]:
    """Frozen predictions in original logD units, all 4200 rows."""
    key = f"pred_{scope}"
    if key in _CACHE:
        return _CACHE[key]
    root = SKR / "runs" / "lipo" / scope
    out: dict[str, np.ndarray] = {}
    for arm_dir in sorted(root.iterdir()):
        if not arm_dir.is_dir():
            continue
        f = arm_dir / f"{arm_dir.name}_predictions.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if not np.array_equal(z["rows_all"], np.arange(4200)):
            raise ValueError(f"{f}: rows_all is not the full identity order")
        out[arm_dir.name] = np.asarray(z["pred_all"], dtype=np.float64)
    _CACHE[key] = out
    return out


def attr_semantics() -> dict[str, Any]:
    from ogb.utils import features as of
    a = of.allowable_features

    def _lst(name: str):
        return [v if isinstance(v, str) else int(v) for v in a[name]]

    elements = {int(k): str(v) for k, v in E._ELEMENTS.items()}

    return {
        "atom": {nm: _lst(f"possible_{key}_list") for nm, key in (
            ("atomic_num", "atomic_num"), ("chirality", "chirality"),
            ("degree", "degree"), ("formal_charge", "formal_charge"),
            ("num_h", "numH"), ("num_radical_e", "number_radical_e"),
            ("hybridization", "hybridization"))},
        "atom_binary": {"aromatic": [0, 1], "in_ring": [0, 1]},
        "bond": {"bond_type": _lst("possible_bond_type_list"),
                 "stereo": _lst("possible_bond_stereo_list")},
        "bond_binary": {"conjugated": [0, 1]},
        "bond_direction_present": bool("possible_bond_dirs" in a),
        "elements": elements,
    }


def decode_instance(atom_attrs: Sequence[Sequence[int]], bonds: Sequence[tuple], granularity: str
                    ) -> dict[str, Any]:
    sem = attr_semantics()
    names = FROZEN["ogb_feature_semantics"]
    atom_cols = (names["coarse_atom_columns"] if granularity == "COARSE" else list(range(9)))
    bond_cols = (names["coarse_bond_columns"] if granularity == "COARSE" else [0, 1, 2])
    atoms = []
    for a in atom_attrs:
        d = {}
        for pos, c in enumerate(atom_cols):
            nm = names["atom_columns"][c]
            val = int(a[pos])
            if nm in sem["atom_binary"]:
                d[nm] = bool(val)
            else:
                lst = sem["atom"][nm]
                d[nm] = lst[val] if 0 <= val < len(lst) else f"idx{val}"
        if "atomic_num" in d and isinstance(d["atomic_num"], int):
            d["element"] = sem["elements"].get(d["atomic_num"], f"Z{d['atomic_num']}")
        atoms.append(d)
    edges = []
    for i, j, battr in bonds:
        d = {}
        for pos, c in enumerate(bond_cols):
            nm = names["bond_columns"][c]
            val = int(battr[pos])
            if nm in sem["bond_binary"]:
                d[nm] = bool(val)
            else:
                lst = sem["bond"][nm]
                d[nm] = lst[val] if 0 <= val < len(lst) else f"idx{val}"
        edges.append({"i": int(i), "j": int(j), **d})
    return {"atoms": atoms, "bonds": edges, "encoded_columns": {"atom": list(atom_cols),
                                                                    "bond": list(bond_cols)}}


# ---------------------------------------------------------------------------
# real instance enumeration of B/E/F (frozen MSDS enumerator)
# ---------------------------------------------------------------------------


class Enum:
    """Per-molecule real node sets of the target structures, re-enumerated."""

    def __init__(self, targets: dict[str, dict[str, Any]]) -> None:
        lp = lipo()
        self.targets = targets
        self.adj = _adjacency_maps(lp)
        self.instances: dict[str, dict[int, list[tuple[int, ...]]]] = {k: {} for k in targets}
        self.counts: dict[str, np.ndarray] = {}
        self._enumerate()

    def _molecule_matches(self, g: int) -> dict[str, list[tuple[int, ...]]]:
        lp = lipo()
        lo, hi = int(lp.uc.bond_offsets[g]), int(lp.uc.bond_offsets[g + 1])
        inst = E.instances_for_molecule(int(lp.n_atoms[g]), lp.uc.bond_u[lo:hi], lp.uc.bond_v[lo:hi])
        # candidate subsets grouped by (family index, node count)
        wanted = self.targets
        out: dict[str, list[tuple[int, ...]]] = {k: [] for k in wanted}
        by_size: dict[tuple[int, str], list[str]] = {}
        for sym, spec in wanted.items():
            by_size.setdefault((int(spec["n_nodes"]), spec["granularity"]), []).append(sym)
        for fam, nodes in inst:
            k = len(nodes)
            for (size, gran), syms in by_size.items():
                if size != k:
                    continue
                key = E.instance_key(lp.uc, g, nodes, granularity=gran, adjacency_map=self.adj[g])
                for sym in syms:
                    if key == self.targets[sym]["key_tuple"]:
                        out[sym].append(tuple(sorted(int(v) for v in nodes)))
        return out

    def _enumerate(self) -> None:
        lp = lipo()
        counts = {k: np.zeros(lp.n, dtype=np.int32) for k in self.targets}
        for g in range(lp.n):
            found = self._molecule_matches(g)
            for sym, sets in found.items():
                uniq = sorted(set(sets))
                if uniq:
                    self.instances[sym][g] = uniq
                    counts[sym][g] = len(uniq)
        self.counts = counts


def _adjacency_maps(lp: Lipo) -> list[dict[int, dict[int, tuple]]]:
    out = []
    for g in range(lp.n):
        lo, hi = int(lp.uc.bond_offsets[g]), int(lp.uc.bond_offsets[g + 1])
        m: dict[int, dict[int, tuple]] = {}
        for a, b, f in zip(lp.uc.bond_u[lo:hi].tolist(), lp.uc.bond_v[lo:hi].tolist(),
                           lp.uc.bond_attr[lo:hi]):
            k = tuple(int(x) for x in f)
            m.setdefault(a, {})[b] = k
            m.setdefault(b, {})[a] = k
        out.append(m)
    return out


def _key_tuple(key_str: str) -> tuple:
    """Parse the frozen canonical-key string back into the ``(atoms, edges)`` tuple.

    The frozen designs store the canonical key with ``str(canonical_key(...))``, i.e. the
    Python tuple repr; ``ast.literal_eval`` is the exact inverse and introduces no
    normalisation that could change structural identity.
    """
    import ast

    if key_str.startswith("N["):  # key_to_string form (not used by the frozen designs)
        head, tail = key_str.split("]E[")
        node_txt, edge_txt = head[2:], tail[:-1]
        atoms = [tuple(int(v) for v in chunk.split(",")) for chunk in node_txt.split(";")]
        edges = []
        for chunk in edge_txt.split(";"):
            ij, attr = chunk.split(":")
            i, j = ij.split("-")
            edges.append((int(i), int(j), tuple(int(v) for v in attr.split(","))))
        return (tuple(atoms), tuple(edges))
    val = ast.literal_eval(key_str)
    return (tuple(tuple(int(v) for v in n) for n in val[0]),
            tuple((int(i), int(j), tuple(int(v) for v in a)) for i, j, a in val[1]))


def parse_key(key_str: str) -> dict[str, Any]:
    """Explicit (node attrs, edge list) form of a frozen canonical key."""
    nodes, edges = _key_tuple(key_str)
    return {"nodes": [list(n) for n in nodes], "edges": [[i, j, list(a)] for i, j, a in edges]}


def targets() -> dict[str, dict[str, Any]]:
    if "targets" in _CACHE:
        return _CACHE["targets"]
    lp = lipo()
    t = {}
    for sym in ("B", "E", "F"):
        spec = FROZEN["structures"][sym]
        col = lp.key_index(spec["key"], spec["granularity"])
        if col < 0:
            raise ValueError(f"{sym}: key not found in the CHECK vocabulary")
        spec = dict(spec)
        spec["column"] = col
        spec["key_tuple"] = _key_tuple(spec["key"])
        spec["parsed"] = parse_key(spec["key"])
        t[sym] = spec
    _CACHE["targets"] = t
    return t


def instances_of_keys(key_specs: dict[str, dict[str, Any]]) -> dict[str, dict[int, list]]:
    """Re-enumerate real node sets for arbitrary frozen canonical keys.

    ``key_specs`` maps a name to ``{"key": str, "granularity": str, "n_nodes": int}``.
    Returns ``{name: {graph_id: [sorted node tuples]}}``.
    """
    lp = lipo()
    adj = _adjacency_maps(lp)
    targets = {k: {**v, "key_tuple": _key_tuple(v["key"])} for k, v in key_specs.items()}
    by_size: dict[tuple[int, str], list[str]] = {}
    for name, spec in targets.items():
        by_size.setdefault((int(spec["n_nodes"]), spec["granularity"]), []).append(name)
    out: dict[str, dict[int, list]] = {k: {} for k in targets}
    for g in range(lp.n):
        lo, hi = int(lp.uc.bond_offsets[g]), int(lp.uc.bond_offsets[g + 1])
        inst = E.instances_for_molecule(int(lp.n_atoms[g]), lp.uc.bond_u[lo:hi],
                                        lp.uc.bond_v[lo:hi])
        found: dict[str, set] = {k: set() for k in out}
        for fam, nodes in inst:
            k = len(nodes)
            for (size, gran), names in by_size.items():
                if size != k:
                    continue
                key = E.instance_key(lp.uc, g, nodes, granularity=gran, adjacency_map=adj[g])
                for name in names:
                    if key == targets[name]["key_tuple"]:
                        found[name].add(tuple(sorted(int(v) for v in nodes)))
        for name, sets in found.items():
            if sets:
                out[name][g] = sorted(sets)
    return out


def enumeration() -> Enum:
    if "enum" not in _CACHE:
        _CACHE["enum"] = Enum(targets())
    return _CACHE["enum"]


# ---------------------------------------------------------------------------
# deterministic matching
# ---------------------------------------------------------------------------


def gid_hash(g: int) -> str:
    return hashlib.blake2b(f"lipo|{int(g)}|{SEED}".encode(), digest_size=8).hexdigest()


def match_groups(treat: np.ndarray, control: np.ndarray, n_atoms: np.ndarray, n_bonds: np.ndarray,
                 da: int = 2, db: int = 2) -> list[tuple[int, int]]:
    """Maximum-cardinality deterministic greedy matching within size tolerances."""
    treat = np.asarray(sorted(int(v) for v in treat))
    control = set(int(v) for v in control)
    pairs: list[tuple[int, int]] = []
    # deterministic order: hash then id
    for t in sorted(treat, key=lambda g: (gid_hash(g), g)):
        best = None
        for c in control:
            da_ = abs(int(n_atoms[t]) - int(n_atoms[c]))
            db_ = abs(int(n_bonds[t]) - int(n_bonds[c]))
            if da_ > da or db_ > db:
                continue
            cost = (da_ + db_, da_, db_, gid_hash(c), c)
            if best is None or cost < best[0]:
                best = (cost, c)
        if best is not None:
            pairs.append((t, best[1]))
            control.discard(best[1])
    return pairs


def pair_bootstrap(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000,
                   seed: int = SEED) -> dict[str, Any]:
    """Cluster bootstrap mean; clusters resampled with replacement."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    groups: dict[Any, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    keys = list(groups.keys())
    idx_by_key = [np.asarray(groups[k], dtype=np.int64) for k in keys]
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        idx = np.concatenate([idx_by_key[p] for p in pick])
        means.append(float(values[idx].mean()))
    means = np.asarray(means)
    return {"mean": float(values.mean()), "ci95": [float(np.percentile(means, 2.5)),
                                                  float(np.percentile(means, 97.5))],
            "n": int(values.size), "n_clusters": int(len(keys))}


# ---------------------------------------------------------------------------
# piecewise-linear basis + ridge surrogate
# ---------------------------------------------------------------------------

KNOT_QUANTILES = (0.25, 0.50, 0.75, 0.90)
KNOTS = 4
RIDGE_LAMBDA = 0.01


class Basis:
    """Fixed piecewise-linear basis of the frozen NORM design.

    Column ``j`` of the design (size term or structure count) gets the five basis
    functions ``[x, ReLU(x-t1)-ReLU(-t1), ..., ReLU(x-t4)-ReLU(-t4)]`` with knots at the
    D_fit non-zero 25/50/75/90 quantiles.  Zero-support columns are dropped, identical
    or constant basis columns are de-duplicated, and each surviving column is scaled by
    its fixed D_fit RMS.
    """

    def __init__(self, X: sp.csr_matrix, fit_rows: np.ndarray,
                 scaling: str = "support_rms") -> None:
        """``support_rms`` scales by the RMS over the D_fit non-zero entries of a basis
        column (contribution amplitude); ``column_rms`` scales by the RMS over *all*
        D_fit rows (the first reading of the brief, kept as a sensitivity because it
        under-penalises rare structures and makes the surrogate unstable)."""
        if X.shape[0] != lipo().n:
            raise ValueError("Basis must be built on the full 4200-row design")
        if scaling not in ("support_rms", "column_rms"):
            raise ValueError(scaling)
        self.scaling = scaling
        self.n_design = int(X.shape[1])
        self.fit_rows = np.asarray(fit_rows, dtype=np.int64)
        self.cols: list[np.ndarray] = []      # sparse (all rows) per kept basis column
        self.parent: list[int] = []           # design column of origin
        self.kind: list[str] = []             # 'size' | 'struct'
        self.knots: list[np.ndarray] = []
        self.rms: list[float] = []
        self.dropped_constant = 0
        self.dropped_duplicate = 0
        self.dropped_zero_support = 0
        self._build(X)

    def _build(self, X: sp.csr_matrix) -> None:
        seen: dict[bytes, int] = {}
        Xc = X.tocsr()
        for j in range(self.n_design):
            col = np.asarray(Xc[:, j].todense()).ravel()
            nz = col[self.fit_rows]
            nz = nz[nz != 0]
            if nz.size < 2:
                self.dropped_zero_support += 1
                continue
            kn = np.quantile(nz, list(KNOT_QUANTILES))
            kind = "size" if j < N_SIZE else "struct"
            feats = [col]
            for t in kn:
                feats.append(np.maximum(col - t, 0.0) - max(-float(t), 0.0))
            for fi, f in enumerate(feats):
                # constant / duplicate detection uses the D_fit rows only
                if np.all(f[self.fit_rows] == f[self.fit_rows][0]):
                    self.dropped_constant += 1
                    continue
                sig = hashlib.blake2b(
                    np.ascontiguousarray(np.round(f[self.fit_rows], 12)).tobytes(),
                    digest_size=16).digest()
                if sig in seen:
                    self.dropped_duplicate += 1
                    continue
                fit_vals = f[self.fit_rows]
                if self.scaling == "support_rms":
                    supp = fit_vals[fit_vals != 0]
                    rms = float(np.sqrt(np.mean(supp ** 2))) if supp.size else 0.0
                else:
                    rms = float(np.sqrt(np.mean(fit_vals ** 2)))
                if rms <= 0:
                    self.dropped_constant += 1
                    continue
                seen[sig] = len(self.cols)
                idx = np.flatnonzero(f)
                self.cols.append(np.column_stack([idx, f[idx] / rms]))
                self.parent.append(int(j))
                self.kind.append(kind)
                self.knots.append(kn.copy())
                self.rms.append(rms)

    # -- matrix assembly --------------------------------------------------
    def size(self) -> int:
        return len(self.cols)

    def matrix(self, rows: np.ndarray | None = None) -> sp.csr_matrix:
        if rows is not None:
            # build on the requested rows only (keeps memory bounded)
            sel = np.asarray(rows, dtype=np.int64)
            remap = -np.ones(lipo().n, dtype=np.int64)
            remap[sel] = np.arange(sel.size)
            indptr = [0]
            indices: list[np.ndarray] = []
            data: list[np.ndarray] = []
            for c in self.cols:
                idx = c[:, 0].astype(np.int64)
                keep = remap[idx] >= 0
                ii = remap[idx[keep]]
                order = np.argsort(ii)
                indices.append(ii[order])
                data.append(c[keep, 1][order])
                indptr.append(indptr[-1] + int(keep.sum()))
            return sp.csc_matrix((np.concatenate(data), np.concatenate(indices),
                                  np.asarray(indptr)),
                                 shape=(sel.size, len(self.cols))).tocsr()
        indptr = [0]
        indices, data = [], []
        for c in self.cols:
            indices.append(c[:, 0].astype(np.int64))
            data.append(c[:, 1])
            indptr.append(indptr[-1] + c.shape[0])
        return sp.csc_matrix((np.concatenate(data), np.concatenate(indices),
                              np.asarray(indptr)),
                             shape=(lipo().n, len(self.cols))).tocsr()

    def descriptor(self) -> dict[str, Any]:
        return {"n_design_columns": self.n_design, "n_active_basis": self.size(),
                "scaling": self.scaling,
                "dropped_zero_support": self.dropped_zero_support,
                "dropped_constant": self.dropped_constant,
                "dropped_duplicate": self.dropped_duplicate,
                "n_from_size": int(sum(1 for k in self.kind if k == "size")),
                "n_from_struct": int(sum(1 for k in self.kind if k == "struct")),
                "knot_quantiles": list(KNOT_QUANTILES), "knots": 4,
                "ridge_lambda": RIDGE_LAMBDA}


def ridge_fit(X: sp.csr_matrix, fit_rows: np.ndarray, target: np.ndarray,
              extra: sp.csr_matrix | None = None,
              lam: float = RIDGE_LAMBDA) -> dict[str, Any]:
    """Ridge on ``[basis | extra]`` with an unpenalised intercept.

    Objective ``mean((target - pred)^2) + lam * ||w||^2`` with ``pred = b + M w``.
    The intercept is profile-eliminated (the solve uses the centred basis; the stored
    model keeps ``pred = b + M w`` and therefore preserves the ``f(0)`` semantics).
    Solved in the dual (``n_rows < n_columns``) so the memory footprint stays at
    ``n_rows**2``.
    """
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    M = X[fit_rows]
    if extra is not None:
        M = sp.hstack([M, extra[fit_rows]], format="csr")
    M = M.tocsr()
    t = np.asarray(target, dtype=np.float64)[fit_rows]
    n = M.shape[0]
    col_mean = np.asarray(M.mean(axis=0)).ravel()
    y_mean = float(t.mean())
    tc = t - y_mean
    A = (M @ M.T).toarray()                        # n x n
    mu = col_mean                                  # d-vector
    a = np.asarray(M @ mu).ravel()                 # n-vector
    # (M - 1 mu')(M - 1 mu')' = A - a 1' - 1 a' + (mu'mu) 1 1'
    mumu = float(mu @ mu)
    K = A - np.outer(a, np.ones(n)) - np.outer(np.ones(n), a) + mumu * np.ones((n, n))
    # objective mean((t-p)^2) + lam||w||^2  <=>  (Mc'Mc + n*lam I) w = Mc't_c
    K[np.diag_indices(n)] += n * lam
    alpha = np.linalg.solve(K, tc)
    w = np.asarray(M.T @ alpha).ravel() - mu * float(alpha.sum())
    b0 = y_mean - float(mu @ w)
    pred_fit = M[fit_rows] @ w + b0 if False else None
    return {"w": w, "b": b0, "n": int(n), "d": int(M.shape[1]),
            "dual_penalty": float(n * lam)}


def ridge_system(X: sp.csr_matrix, fit_rows: np.ndarray, extra: sp.spmatrix | None = None
                 ) -> dict[str, Any]:
    """Centred dual system ``Mc`` and target means, reusable across penalties/targets."""
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    M = X[fit_rows]
    if extra is not None:
        M = sp.hstack([M, extra[fit_rows]], format="csr")
    M = M.tocsr()
    mu = np.asarray(M.mean(axis=0)).ravel()
    A = (M @ M.T).toarray()
    a = np.asarray(M @ mu).ravel()
    mumu = float(mu @ mu)
    n = M.shape[0]
    K = A - np.outer(a, np.ones(n)) - np.outer(np.ones(n), a) + mumu * np.ones((n, n))
    K = 0.5 * (K + K.T)
    s, V = np.linalg.eigh(K)
    s = np.clip(s, 0.0, None)
    return {"M": M, "mu": mu, "n": n, "d": int(M.shape[1]), "eigvals": s, "eigvecs": V}


def ridge_fit_system(sysm: dict[str, Any], target: np.ndarray, fit_rows: np.ndarray,
                     lam: float = RIDGE_LAMBDA) -> dict[str, Any]:
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    t = np.asarray(target, dtype=np.float64)[fit_rows]
    y_mean = float(t.mean())
    tc = t - y_mean
    s, V = sysm["eigvals"], sysm["eigvecs"]
    n = sysm["n"]
    inv = 1.0 / (s + n * lam)
    alpha = V @ (inv * (V.T @ tc))
    w = np.asarray(sysm["M"].T @ alpha).ravel() - sysm["mu"] * float(alpha.sum())
    b0 = y_mean - float(sysm["mu"] @ w)
    return {"w": w, "b": b0, "n": int(n), "d": int(sysm["d"]), "lam": float(lam),
            "eigvals": s, "eigvecs": V, "mu": sysm["mu"], "y_mean": y_mean}


def effective_dof(model: dict[str, Any]) -> float:
    s = model["eigvals"]
    return float(np.sum(s / (s + model["n"] * model["lam"])) + 1.0)


def gcv_lambda(sysm: dict[str, Any], target: np.ndarray, fit_rows: np.ndarray,
               grid: np.ndarray | None = None) -> dict[str, Any]:
    """Generalised cross-validation over ``lam`` using **D_fit labels/targets only**.

    Closed form from the eigendecomposition of the centred dual system; no held-out
    data of any kind is involved.
    """
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    t = np.asarray(target, dtype=np.float64)[fit_rows]
    tc = t - float(t.mean())
    s, V = sysm["eigvals"], sysm["eigvecs"]
    n = int(sysm["n"])
    proj = V.T @ tc
    if grid is None:
        grid = np.logspace(-4, 3, 43)
    rows = []
    for lam in grid:
        inv = 1.0 / (s + n * lam)
        # fitted values in the centred dual space
        resid = tc - V @ (s * inv * proj)
        rss = float(resid @ resid)
        dof = float(np.sum(s * inv)) + 1.0
        gcv = n * rss / max(n - dof, 1e-9) ** 2
        rows.append({"lam": float(lam), "gcv": float(gcv), "rss": rss, "dof": dof})
    best = min(rows, key=lambda r: r["gcv"])
    return {"best": best, "grid": rows}


def ridge_predict(model: dict[str, Any], X: sp.csr_matrix, rows: np.ndarray | None = None,
                  extra: sp.csr_matrix | None = None) -> np.ndarray:
    sel = np.arange(X.shape[0]) if rows is None else np.asarray(rows, dtype=np.int64)
    M = X[sel]
    if extra is not None:
        M = sp.hstack([M, extra[sel]], format="csr")
    return np.asarray(M @ model["w"]).ravel() + float(model["b"])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def r2(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")
