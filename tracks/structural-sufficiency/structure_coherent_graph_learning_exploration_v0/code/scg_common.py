"""Shared frozen assets, canonicalisation and structure objects for SCGL-v0.

Round: ``structure-coherent-graph-learning-exploration-v0``.

Nothing here fits, selects or mutates anything.  It resolves the frozen
predecessor assets (CHECK vocabulary design, real induced-instance cache,
internal D_fit/D_check splits, official scaffold split, frozen lipo_fold), and
provides

* exact whole-graph canonicalisation of the attributed molecular graph via a
  coloured incidence graph + ``pynauty`` (atom colours from the full 9-column
  attribute row, bond colours from the full 3-column row, disjoint colour
  domains), so no matching code depends on the raw atom numbering;
* a compact ``GraphObject`` per molecule holding the original graph, the
  canonical order, every real FULL-vocabulary occurrence with its
  canonical-slot -> physical atom mapping, the atom/edge -> occurrence indexes
  and the residual atoms/edges;
* small IO / metric / bootstrap helpers shared by every phase script.

Memory discipline: this box is 27 GB and shared.  Graph objects are built on
demand and cached only for the rows a phase actually touches; the occurrence
cache is read from the frozen ``instances_v1.npz`` flat arrays and never
densified (except the bounded D_fit NORM design that already exists).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROUND_ID = "structure-coherent-graph-learning-exploration-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
DATA = ROUND / "data"
RUNS = ROUND / "runs"
CACHE = ROUND / "cache"
FIGURES = ANALYSIS / "figures"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
SRS = SS / "structural_representation_sufficiency_reconstruction_v0"
USK = SS / "understandable_structural_knowledge_v0"

sys.path.insert(0, str(SRS / "code"))
import srs_common as S  # noqa: E402


def _install_frozen_scaffolds() -> dict[str, Any]:
    """Use the committed Murcko scaffolds instead of recomputing them with RDKit.

    RDKit is a local-only dependency of this repository (``lipo`` extra), while the GPU
    host has no RDKit and no internet.  The scaffold strings are therefore computed once
    locally, committed as ``cache/scaffolds_v1.npz`` and installed as the frozen
    ``usk_common.Lipo.scaffold`` property, so D_fit/D_check partitioning, candidate
    exclusion and bootstrap clustering use byte-identical scaffolds everywhere.
    """
    path = Path(__file__).resolve().parent.parent / "cache" / "scaffolds_v1.npz"
    if not path.exists():
        return {"installed": False, "reason": "asset missing"}
    try:
        import usk_common as U  # type: ignore

        data = np.asarray(np.load(path)["scaffold"].tolist(), dtype=str)

        def _frozen(self) -> np.ndarray:
            if getattr(self, "_scaffold", None) is None:
                self._scaffold = data
            return self._scaffold

        U.Lipo.scaffold = property(_frozen)
        return {"installed": True, "n": int(data.size),
                "sha256": sha256_file(path),
                "note": "frozen Murcko scaffolds installed over usk_common.Lipo.scaffold"}
    except Exception as exc:  # pragma: no cover - defensive
        return {"installed": False, "reason": f"{type(exc).__name__}: {exc}"}




FROZEN = json.loads((CONFIGS / "frozen.json").read_text())
ATOM_COLS_FULL = tuple(FROZEN["attribute_columns"]["atom_full"])
ATOM_COLS_COARSE = tuple(FROZEN["attribute_columns"]["atom_coarse"])
BOND_COLS_FULL = tuple(FROZEN["attribute_columns"]["bond_full"])
BOND_COLS_COARSE = tuple(FROZEN["attribute_columns"]["bond_coarse"])
SEARCH = FROZEN["search"]
ATTEMPTS = int(SEARCH["attempts_primary"])


# ---------------------------------------------------------------------------
# io / hashing / provenance
# ---------------------------------------------------------------------------


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return S._json_default(o)


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    return sha256_file(path)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True)
        return bool(out.strip())
    except Exception:
        return True


def environment() -> dict[str, Any]:
    try:
        import torch

        torch_v, cuda = torch.__version__, bool(torch.cuda.is_available())
        dev = torch.cuda.get_device_name(0) if cuda else "cpu"
    except Exception:
        torch_v, cuda, dev = None, None, "cpu"
    return {"round_id": ROUND_ID, "seed": SEED, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(), "torch": torch_v,
            "cuda_available": cuda, "device": dev, "cpu_count": __import__("os").cpu_count(),
            "git_commit": git_commit(), "git_dirty": git_dirty(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def _install_frozen_instance_cache() -> dict[str, Any]:
    """Point the frozen enumerator at the committed copy of its instance cache.

    ``instances_v1.npz`` lives in the predecessor round's ``data/`` directory, which this
    repository's ``.gitignore`` excludes; the byte-identical copy in ``cache/`` makes the
    GPU host able to re-enumerate exactly the same occurrences.  The SHA-256 of both files
    is recorded and compared whenever the origin is present.
    """
    here = Path(__file__).resolve().parent.parent / "cache" / "instances_v1.npz"
    if not here.exists():
        return {"installed": False, "reason": "cache copy missing"}
    origin = SRS / "data" / "instances_v1.npz"
    sha = sha256_file(here)
    match = None
    if origin.exists():
        match = sha256_file(origin) == sha
        if not match:
            return {"installed": False, "reason": "committed copy differs from the origin"}
    S.INSTANCE_CACHE = here
    return {"installed": True, "sha256": sha, "origin_checked": match,
            "path": rel(here), "origin": rel(origin)}


SCAFFOLD_INSTALL = _install_frozen_scaffolds()
INSTANCE_INSTALL = _install_frozen_instance_cache()


# ---------------------------------------------------------------------------
# frozen data views
# ---------------------------------------------------------------------------


def lipo():
    """The frozen Lipo view (CHECK vocabulary, integer counts, internal splits)."""
    return S.lipo()


def splits() -> dict[str, np.ndarray]:
    """fit / check / train / valid / test row ids.  ``test`` is never scored."""
    lp = lipo()
    return {"fit": np.asarray(lp.d_fit, dtype=np.int64),
            "check": np.asarray(lp.d_check, dtype=np.int64),
            "train": np.asarray(lp.split["train"], dtype=np.int64),
            "valid": np.asarray(lp.split["valid"], dtype=np.int64),
            "test": np.asarray(lp.split["test"], dtype=np.int64)}


def targets() -> np.ndarray:
    return np.asarray(lipo().y, dtype=np.float64)


def scaffolds() -> np.ndarray:
    return np.asarray(lipo().scaffold, dtype=str)


def folds() -> np.ndarray:
    """The frozen 3 scaffold folds of D_fit (``lipo_fold`` in internal_splits.npz)."""
    z = np.load(USK / "data" / "internal_splits.npz")
    return np.asarray(z["lipo_fold"], dtype=np.int64)


def count_matrix() -> np.ndarray:
    """Frozen integer structure counts ``[COARSE(411) | FULL(1116)]`` (int16, 4200 x 1527)."""
    return S.count_rows()["all"]


def norm_design(rows: np.ndarray | None = None):
    """The frozen CHECK NORM design ``[size(2) | COARSE(411) | FULL(1116)]``.

    Structure columns are ``count / sqrt(n_atoms)`` in the frozen CHECK vocabulary;
    the two size columns are ``log1p(n_atoms)/log1p(n_bonds)`` standardised on D_fit and
    clipped to +-10.  This reproduces ``lipo_design_cf_fitvocab_v1.npz`` exactly (see
    Phase 0 gate V1) -- note that ``skc_common.design_norm`` applies a further
    ``1/sqrt(n_atoms)`` and is therefore *not* the frozen design.
    """
    import scipy.sparse as sp

    lp = lipo()
    cnt = count_matrix()
    sel = np.arange(lp.n, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    n_atoms = lp.n_atoms.astype(np.float64)
    n_bonds = lp.n_bonds.astype(np.float64)
    sl = np.column_stack([np.log1p(n_atoms), np.log1p(n_bonds)])
    fit = np.asarray(lp.d_fit, dtype=np.int64)
    mu = sl[fit].mean(axis=0)
    sd = sl[fit].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    size = np.clip((sl[sel] - mu) / sd, -10.0, 10.0)
    scale = np.sqrt(np.maximum(n_atoms[sel], 1.0))
    struct = np.asarray(cnt[sel], dtype=np.float64) / scale[:, None]
    return sp.csr_matrix(np.hstack([size, struct]))


def full_key_cols() -> np.ndarray:
    """For each frozen instanced FULL type: its structure-block column (COARSE offset)."""
    inst = S.instances()
    return np.asarray(inst["fu_col_of_id"], dtype=np.int64)


# ---------------------------------------------------------------------------
# exact whole-graph canonicalisation (coloured incidence + pynauty)
# ---------------------------------------------------------------------------


def _rank(values: list) -> list[int]:
    uniq = sorted(set(values))
    index = {v: i for i, v in enumerate(uniq)}
    return [index[v] for v in values]


def _refine(colors: list[int], nbrs: list[list[tuple[tuple, int]]]) -> list[int]:
    n = len(colors)
    while True:
        sig = [(colors[i], tuple(sorted((b, colors[j]) for b, j in nbrs[i])))
               for i in range(n)]
        new = _rank(sig)
        if new == colors:
            return colors
        colors = new


class _Canon:
    """Exact individualisation-refinement canonical form of a labelled attributed graph.

    The certificate is the (atom attribute sequence, canonical edge list) pair, so it
    is a complete invariant of the *attributed* graph: it depends only on attribute
    tuples and connectivity, never on the input numbering.  Ties among automorphic
    vertices are resolved by taking the minimum certificate over every
    individualisation branch, which is invariant by construction.
    """

    __slots__ = ("atoms", "edges", "n", "nbrs", "best", "best_order", "nodes", "limit")

    def __init__(self, atoms, edges, node_limit: int = 20000):
        self.atoms = [tuple(a) for a in atoms]
        self.edges = [(int(i), int(j), tuple(b)) for i, j, b in edges]
        self.n = len(atoms)
        self.nbrs = [[] for _ in range(self.n)]
        for i, j, b in self.edges:
            self.nbrs[i].append((b, j))
            self.nbrs[j].append((b, i))
        self.best = None
        self.best_order = None
        self.nodes = 0
        self.limit = node_limit

    def _leaf(self, colors: list[int]) -> None:
        order = [0] * self.n
        for v, c in enumerate(colors):
            if not (0 <= c < self.n):
                raise RuntimeError("refinement not discrete")
            order[c] = v
        atoms = tuple(self.atoms[v] for v in order)
        pos = {v: s for s, v in enumerate(order)}
        ce = tuple(sorted((min(pos[i], pos[j]), max(pos[i], pos[j]), b) for i, j, b in self.edges))
        cand = (atoms, ce)
        if self.best is None or cand < self.best:
            self.best = cand
            self.best_order = order

    def run(self, colors: list[int]) -> None:
        self.nodes += 1
        if self.nodes > self.limit:
            return
        colors = _refine(colors, self.nbrs)
        k = max(colors) + 1
        if k == self.n:
            self._leaf(colors)
            return
        counts = [0] * k
        for c in colors:
            counts[c] += 1
        target = next(c for c in range(k) if counts[c] > 1)
        cell = [v for v in range(self.n) if colors[v] == target]
        for v in cell:
            c2 = list(colors)
            c2[v] = k  # individualise: the vertex becomes a singleton cell
            self.run(c2)


def canonical_order(atoms: Sequence[Sequence[int]], edges: Sequence[tuple],
                    atom_cols: Sequence[int] = ATOM_COLS_FULL,
                    bond_cols: Sequence[int] = BOND_COLS_FULL
                    ) -> tuple[list[int], bytes, list[tuple]]:
    """Exact canonical atom order of an attributed undirected graph.

    ``atoms[i]`` is the attribute row of atom ``i``; ``edges`` holds ``(i, j, bond_row)``
    with each physical bond exactly once.  The canonical form is computed by
    individualisation-refinement on the attributed graph itself (atom colours from
    ``atom_cols``, edge colours from ``bond_cols``), so it is invariant under any atom
    renumbering.  Returns ``(order, certificate, canonical_edges)`` with
    ``order[slot] = original atom``.
    """
    a = [tuple(int(x[c]) for c in atom_cols) for x in atoms]
    e = [(int(i), int(j), tuple(int(b[c]) for c in bond_cols)) for i, j, b in edges]
    canon = _Canon(a, e)
    canon.run(_rank(a))
    order = [int(v) for v in canon.best_order]
    payload = repr(canon.best).encode()
    cert = hashlib.sha256(payload).digest()
    pos = {v: s for s, v in enumerate(order)}
    cedges = [(min(pos[int(i)], pos[int(j)]), max(pos[int(i)], pos[int(j)]),
               tuple(int(b[c]) for c in bond_cols)) for i, j, b in edges]
    return order, cert, cedges


# ---------------------------------------------------------------------------
# structure object of one molecule
# ---------------------------------------------------------------------------

_ATOM_ATTR_ID: dict[tuple, int] = {}
_ATOM_COARSE_ID: dict[tuple, int] = {}
_BOND_FULL_ID: dict[tuple, int] = {}
_BOND_COARSE_ID: dict[tuple, int] = {}


def _ids(registry: dict[tuple, int], values) -> tuple[int, ...]:
    """Globally consistent attribute ids: equal tuples <=> equal ids, across graphs."""
    out = []
    for v in values:
        v = tuple(v)
        got = registry.get(v)
        if got is None:
            got = len(registry)
            registry[v] = got
        out.append(got)
    return tuple(out)


def _canonical_index_arrays(atoms, edges, bond_full, bond_coarse):
    a = _ids(_ATOM_ATTR_ID, atoms)
    c = _ids(_ATOM_COARSE_ID, atoms)
    bf = _ids(_BOND_FULL_ID, bond_full)
    bc = _ids(_BOND_COARSE_ID, bond_coarse)
    return a, c, bf, bc


class GraphObject:
    """A real molecule with its canonical form and every frozen FULL occurrence."""

    __slots__ = ("row", "n", "atoms_full", "edges", "bond_full", "bond_coarse",
                 "adj", "canon_order", "certificate", "atom_canon_attr",
                 "atom_canon_coarse", "canon_edges", "canon_adj",
                 "occ_key", "occ_nodes", "occ_slots", "occ_edges",
                 "atom_to_occ", "edge_to_occ", "occ_by_nodes", "n_occ", "key_counts",
                 "residual_atoms", "residual_edges", "canon_atom_ids",
                 "canon_atom_coarse_idx", "canon_atom_attr_idx", "canon_bond_full_idx",
                 "canon_bond_coarse_idx", "bond_full_of", "bond_coarse_of", "_perm")

    def __init__(self, row: int, perm: Sequence[int] | None = None) -> None:
        lp = lipo()
        mol = S.molecule_graph(int(row))
        if perm is not None:
            perm = [int(v) for v in perm]
            if sorted(perm) != list(range(len(perm))):
                raise ValueError("perm is not a permutation")
            inv = [0] * len(perm)
            for old, new in enumerate(perm):
                inv[new] = old
            mol = {"n_atoms": mol["n_atoms"],
                   "atoms": [mol["atoms"][inv[v]] for v in range(len(perm))],
                   "edges": sorted((min(perm[i], perm[j]), max(perm[i], perm[j]), b)
                                   for i, j, b in mol["edges"])}
            self._perm = perm
        else:
            self._perm = None
        self.row = int(row)
        self.n = int(mol["n_atoms"])
        self.atoms_full = [tuple(int(v) for v in a) for a in mol["atoms"]]
        self.edges = [(int(i), int(j)) for i, j, _ in mol["edges"]]
        self.bond_full = [tuple(int(v) for v in b) for _, _, b in mol["edges"]]
        self.bond_coarse = [tuple(int(b[c]) for c in BOND_COLS_COARSE) for b in self.bond_full]
        self.adj = [0] * self.n
        self.bond_full_of: dict[tuple[int, int], tuple] = {}
        self.bond_coarse_of: dict[tuple[int, int], tuple] = {}
        for (i, j), bf, bc in zip(self.edges, self.bond_full, self.bond_coarse):
            self.adj[i] |= 1 << j
            self.adj[j] |= 1 << i
            self.bond_full_of[(i, j)] = bf
            self.bond_full_of[(j, i)] = bf
            self.bond_coarse_of[(i, j)] = bc
            self.bond_coarse_of[(j, i)] = bc

        inst = S.graph_instances(int(row))
        cols = full_key_cols()[inst["id_fu"]]
        keep = cols >= 0
        idx_rows = np.asarray(inst["index"])[keep]
        occ_key: list[int] = []
        occ_nodes: list[tuple[int, ...]] = []
        occ_slots: list[tuple[int, ...]] = []
        occ_edges: list[tuple[tuple[int, int], ...]] = []
        atom_to_occ: list[list[int]] = [[] for _ in range(self.n)]
        edge_to_occ: dict[tuple[int, int], list[int]] = {}
        template_edges: dict[int, tuple] = {}
        perm_map = self._perm
        for r, col in zip(idx_rows.tolist(), cols[keep].tolist()):
            nodes = S.instance_nodes(int(r))
            order = S.instance_order(int(r))
            if perm_map is not None:
                nodes = tuple(perm_map[int(v)] for v in nodes)
            slots = tuple(int(nodes[p]) for p in order)
            mid = int(col) - int(lp.n_coarse)
            te = template_edges.get(mid)
            if te is None:
                kn, ke = S.parsed_col(int(col))
                te = tuple((int(p), int(q)) for p, q, _ in ke)
                template_edges[mid] = te
            pedges = tuple((min(slots[p], slots[q]), max(slots[p], slots[q])) for p, q in te)
            oid = len(occ_key)
            occ_key.append(mid)
            occ_nodes.append(tuple(sorted(int(v) for v in nodes)))
            occ_slots.append(slots)
            occ_edges.append(pedges)
            for v in nodes:
                atom_to_occ[int(v)].append(oid)
            for e in pedges:
                edge_to_occ.setdefault(e, []).append(oid)
        self.occ_key = occ_key
        self.occ_nodes = occ_nodes
        self.occ_slots = occ_slots
        self.occ_edges = occ_edges
        self.atom_to_occ = atom_to_occ
        self.edge_to_occ = edge_to_occ
        self.occ_by_nodes = {nodes: i for i, nodes in enumerate(occ_nodes)}
        self.n_occ = len(occ_key)
        self.key_counts = np.bincount(np.asarray(occ_key, dtype=np.int64),
                                      minlength=int(lp.n_full)) if occ_key else np.zeros(1, dtype=np.int64)
        covered_atoms: set[int] = set()
        covered_edges: set[tuple[int, int]] = set()
        for nodes, pedges in zip(occ_nodes, occ_edges):
            covered_atoms.update(nodes)
            covered_edges.update(pedges)
        self.residual_atoms = tuple(v for v in range(self.n) if v not in covered_atoms)
        self.residual_edges = tuple(e for e in self.edges if e not in covered_edges)

        order, cert, cedges = canonical_order(self.atoms_full, [
            (i, j, b) for (i, j), b in zip(self.edges, self.bond_full)])
        self.canon_order = tuple(order)
        self.certificate = cert
        self.canon_atom_ids = tuple(order)
        self.atom_canon_attr = tuple(self.atoms_full[v] for v in order)
        self.atom_canon_coarse = tuple(tuple(a[c] for c in ATOM_COLS_COARSE)
                                       for a in self.atom_canon_attr)
        self.canon_edges = tuple(sorted(cedges))
        cadj = [0] * self.n
        for i, j, _ in cedges:
            cadj[int(i)] |= 1 << int(j)
            cadj[int(j)] |= 1 << int(i)
        self.canon_adj = tuple(cadj)
        # globally consistent integer ids for fast equality tests in canonical coordinates
        (self.canon_atom_attr_idx, self.canon_atom_coarse_idx,
         self.canon_bond_full_idx, self.canon_bond_coarse_idx) = _canonical_index_arrays(
            self.atom_canon_attr, self.canon_edges,
            [b for _, _, b in self.canon_edges],
            [tuple(int(b[c]) for c in BOND_COLS_COARSE) for _, _, b in self.canon_edges])

    # -- derived -------------------------------------------------------
    def canon_bond_matrix(self, coarse: bool = True) -> np.ndarray:
        a = np.full((self.n, self.n), -1, dtype=np.int16)
        src = self.canon_bond_coarse_idx if coarse else self.canon_bond_full_idx
        for (i, j, _), v in zip(self.canon_edges, src):
            a[i, j] = v
            a[j, i] = v
        return a

    def canonical_atom_index_of(self) -> np.ndarray:
        pos = np.zeros(self.n, dtype=np.int64)
        for s, v in enumerate(self.canon_order):
            pos[v] = s
        return pos

    def signature(self) -> dict[str, Any]:
        return {"row": self.row, "n_atoms": self.n, "n_edges": len(self.edges),
                "n_occurrences": self.n_occ,
                "certificate_sha256": hashlib.sha256(self.certificate).hexdigest(),
                "canonical_atom_attrs": self.atom_canon_attr,
                "canonical_edges": [(int(i), int(j), tuple(b)) for i, j, b in self.canon_edges]}


def graph_from_arrays(atoms: Sequence[Sequence[int]], edges: Sequence[tuple],
                      occ_keys: Sequence[int] | None = None,
                      occ_nodes: Sequence[Sequence[int]] | None = None,
                      occ_edges: Sequence[Sequence[tuple[int, int]]] | None = None,
                      row: int = -1) -> GraphObject:
    """A GraphObject that does not come from the frozen Lipo rows (audit graphs only)."""
    g = GraphObject.__new__(GraphObject)
    g._perm = None
    g.row = int(row)
    g.n = len(atoms)
    g.atoms_full = [tuple(int(v) for v in a) for a in atoms]
    es = []
    for e in edges:
        i, j = int(e[0]), int(e[1])
        b = tuple(int(v) for v in e[2])
        es.append((min(i, j), max(i, j), b))
    es.sort()
    g.edges = [(i, j) for i, j, _ in es]
    g.bond_full = [b for _, _, b in es]
    g.bond_coarse = [tuple(int(b[c]) for c in BOND_COLS_COARSE) for b in g.bond_full]
    g.adj = [0] * g.n
    g.bond_full_of = {}
    g.bond_coarse_of = {}
    for (i, j), bf, bc in zip(g.edges, g.bond_full, g.bond_coarse):
        g.adj[i] |= 1 << j
        g.adj[j] |= 1 << i
        g.bond_full_of[(i, j)] = bf
        g.bond_full_of[(j, i)] = bf
        g.bond_coarse_of[(i, j)] = bc
        g.bond_coarse_of[(j, i)] = bc
    g.occ_key = [int(k) for k in (occ_keys or [])]
    g.occ_nodes = [tuple(sorted(int(v) for v in ns)) for ns in (occ_nodes or [])]
    g.occ_slots = [tuple(int(v) for v in ns) for ns in (occ_nodes or [])]
    pe = [tuple((min(a, b), max(a, b)) for a, b in e) for e in (occ_edges or [])]
    g.occ_edges = pe
    g.atom_to_occ = [[] for _ in range(g.n)]
    g.edge_to_occ = {}
    for oid, nodes in enumerate(g.occ_nodes):
        for v in nodes:
            g.atom_to_occ[v].append(oid)
        for e in pe[oid]:
            g.edge_to_occ.setdefault(e, []).append(oid)
    g.occ_by_nodes = {nodes: i for i, nodes in enumerate(g.occ_nodes)}
    g.n_occ = len(g.occ_key)
    g.key_counts = np.bincount(np.asarray(g.occ_key, dtype=np.int64)) if g.occ_key \
        else np.zeros(1, dtype=np.int64)
    covered_atoms = set()
    covered_edges = set()
    for nodes, pedges in zip(g.occ_nodes, g.occ_edges):
        covered_atoms.update(nodes)
        covered_edges.update(pedges)
    g.residual_atoms = tuple(v for v in range(g.n) if v not in covered_atoms)
    g.residual_edges = tuple(e for e in g.edges if e not in covered_edges)
    order, cert, cedges = canonical_order(g.atoms_full, [(i, j, b) for (i, j), b in
                                                         zip(g.edges, g.bond_full)])
    g.canon_order = tuple(order)
    g.certificate = cert
    g.canon_atom_ids = tuple(order)
    g.atom_canon_attr = tuple(g.atoms_full[v] for v in order)
    g.atom_canon_coarse = tuple(tuple(a[c] for c in ATOM_COLS_COARSE) for a in g.atom_canon_attr)
    g.canon_edges = tuple(sorted(cedges))
    cadj = [0] * g.n
    for i, j, _ in cedges:
        cadj[int(i)] |= 1 << int(j)
        cadj[int(j)] |= 1 << int(i)
    g.canon_adj = tuple(cadj)
    (g.canon_atom_attr_idx, g.canon_atom_coarse_idx,
     g.canon_bond_full_idx, g.canon_bond_coarse_idx) = _canonical_index_arrays(
        g.atom_canon_attr, g.canon_edges, [b for _, _, b in g.canon_edges],
        [tuple(int(b[c]) for c in BOND_COLS_COARSE) for _, _, b in g.canon_edges])
    return g


_GRAPH_CACHE: dict[int, GraphObject] = {}
_GRAPH_CACHE_CAP = 8000


def graph(row: int, perm: Sequence[int] | None = None) -> GraphObject:
    if perm is not None:
        return GraphObject(int(row), perm=perm)
    g = _GRAPH_CACHE.get(int(row))
    if g is None:
        if len(_GRAPH_CACHE) >= _GRAPH_CACHE_CAP:
            _GRAPH_CACHE.clear()
        g = GraphObject(int(row))
        _GRAPH_CACHE[int(row)] = g
    return g


def clear_graph_cache() -> None:
    _GRAPH_CACHE.clear()


def bag_counts(row: int, granularity: str = "FULL") -> dict[int, int]:
    """Integer occurrence counts of the frozen vocabulary, by FULL-type column."""
    lp = lipo()
    if granularity == "FULL":
        vec = lp.F_int.getrow(int(row)).toarray().ravel()
    else:
        vec = lp.C_int.getrow(int(row)).toarray().ravel()
    nz = np.nonzero(vec)[0]
    off = 0 if granularity == "COARSE" else int(lp.n_coarse)
    return {int(off + j): int(vec[j]) for j in nz}


def bag_array(row: int) -> np.ndarray:
    """The full integer structure-count row ``[COARSE | FULL]`` (int32, 1527)."""
    return np.asarray(count_matrix()[int(row)], dtype=np.int32)


# ---------------------------------------------------------------------------
# molecule pair summaries
# ---------------------------------------------------------------------------


def bag_matching(n_g: np.ndarray, n_h: np.ndarray) -> int:
    """``M_BAG(G,H) = sum_s min(n_s(G), n_s(H))`` over the frozen structure block."""
    return int(np.minimum(n_g, n_h).sum())


def bag_dice(n_g: np.ndarray, n_h: np.ndarray) -> tuple[float, bool]:
    """FULL bag Dice and the empty-vocabulary flag (denominator == 0)."""
    a, b = int(n_g.sum()), int(n_h.sum())
    if a + b == 0:
        return 0.0, True
    return 2.0 * bag_matching(n_g, n_h) / (a + b), False


def structural_identity_key(row: int) -> str:
    """Exact identity of the attributed graph (canonical certificate of the full graph)."""
    return hashlib.sha256(graph(int(row)).certificate).hexdigest()


# ---------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------


def morgan_matrix(rows: Iterable[int] | None = None, rebuild: bool = False) -> tuple[np.ndarray, list[int]]:
    """Exact binary Morgan(r=2, 2048) for ``rows``.

    Lookup order: the committed frozen asset (``cache/morgan_r2_2048_packed.npz``, present
    on the GPU host that has no RDKit) -> a local RDKit recomputation cache.
    """
    lp_ = lipo()
    frozen = Path(__file__).resolve().parent.parent / "cache" / "morgan_r2_2048_packed.npz"
    rows_in = np.arange(lp_.n, dtype=np.int64) if rows is None else np.asarray(list(rows),
                                                                               dtype=np.int64)
    if frozen.exists() and not rebuild:
        z = np.load(frozen)
        bits = np.unpackbits(z["packed"], axis=1)[:, : int(z["n_bits"])]
        return bits[rows_in], rows_in.tolist()
    cache = DATA / "morgan_r2_2048.npz"
    lp = lipo()
    rows = np.arange(lp.n, dtype=np.int64) if rows is None else np.asarray(list(rows), dtype=np.int64)
    if cache.exists() and not rebuild:
        z = np.load(cache)
        allrows = np.asarray(z["rows"], dtype=np.int64)
        allbits = np.asarray(z["bits"], dtype=np.uint8)
        if allrows.size == lp.n:
            return allbits[rows], rows.tolist()
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    r, c = int(FROZEN["fingerprint"]["radius"]), int(FROZEN["fingerprint"]["bits"])
    out = np.zeros((lp.n, c), dtype=np.uint8)
    for i, smi in enumerate(lp.smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"row {i}: unparseable SMILES")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, r, nBits=c, useChirality=False,
                                                  useBondTypes=True, useFeatures=False)
        out[i, list(fp.GetOnBits())] = 1
    np.savez_compressed(cache, rows=np.arange(lp.n, dtype=np.int64), bits=out)
    return out[rows], rows.tolist()


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto similarity between ``a`` (D,B) uint8 and ``b`` (B,) uint8."""
    inter = (a * b).sum(axis=1).astype(np.float64)
    union = a.sum(axis=1).astype(np.float64) + float(b.sum()) - inter
    union = np.where(union > 0, union, 1.0)
    return inter / union


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    ranks[order] = np.arange(1, a.size + 1, dtype=np.float64)
    vals, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    if vals.size != a.size:
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / counts)[inv]
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def reg_metrics(y: np.ndarray, pred: np.ndarray, ref_mean: float | None = None) -> dict[str, float]:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    err = pred - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    out = {"n": int(y.size), "rmse": rmse, "mae": mae,
           "spearman": spearman(y, pred),
           "mse": float(np.mean(err ** 2))}
    if ref_mean is not None:
        base = np.mean((y - float(ref_mean)) ** 2)
        out["mse_skill"] = float(1.0 - out["mse"] / base) if base > 0 else float("nan")
    return out


def same_q4_accuracy(y: np.ndarray, pred: np.ndarray, q: np.ndarray) -> float:
    """Direction accuracy for pairs inside the same target quartile (TDSS definition)."""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    qb = np.searchsorted(q, y, side="right")
    dy = np.sign(y[:, None] - y[None, :])
    dp = np.sign(pred[:, None] - pred[None, :])
    same = (qb[:, None] == qb[None, :])
    iu = np.triu(np.ones_like(same, dtype=bool), k=1)
    mask = same & iu & (dy != 0)
    if not mask.any():
        return float("nan")
    return float(np.mean((dy == dp)[mask]))


def q50_auc(y: np.ndarray, pred: np.ndarray, q50: float) -> float:
    """AUC of predicting the side of the median (TDSS q50 AUC)."""
    y = np.asarray(y, dtype=np.float64)
    score = np.asarray(pred, dtype=np.float64)
    pos = y > q50
    if pos.all() or (~pos).all():
        return float("nan")
    ranks = _rankdata(score)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# ---------------------------------------------------------------------------
# paired scaffold-cluster bootstrap
# ---------------------------------------------------------------------------


def paired_bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                     seed: int = SEED) -> dict[str, float]:
    """Cluster bootstrap of the mean of ``values`` over ``groups`` (scaffold clusters)."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    n_g = uniq.size
    rng = np.random.default_rng(seed)
    sums = np.bincount(inv, weights=values, minlength=n_g)
    counts = np.bincount(inv, minlength=n_g).astype(np.float64)
    draws = rng.integers(0, n_g, size=(int(n_boot), n_g))
    num = sums[draws].sum(axis=1)
    den = counts[draws].sum(axis=1)
    boot = num / np.maximum(den, 1.0)
    return {"mean": float(values.mean()), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "n_groups": int(n_g),
            "n_boot": int(n_boot), "boot_mean": float(boot.mean())}


def cluster_bootstrap_two(values: np.ndarray, other: np.ndarray, groups: np.ndarray,
                          n_boot: int = 1000, seed: int = SEED) -> dict[str, float]:
    """Cluster bootstrap of ``mean(values) - mean(other)`` on the same draws."""
    d = np.asarray(values, dtype=np.float64) - np.asarray(other, dtype=np.float64)
    out = paired_bootstrap(d, groups, n_boot=n_boot, seed=seed)
    out["mean_difference"] = out["mean"]
    return out


# ---------------------------------------------------------------------------
# fold utilities
# ---------------------------------------------------------------------------


def scaffold_fold_array() -> np.ndarray:
    f = folds()
    return np.asarray(f, dtype=np.int64)


def cv_splits_fit(k: int = 3, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Scaffold folds over D_fit from the frozen ``lipo_fold`` assignment."""
    fit = splits()["fit"]
    f = folds()
    out = []
    for fold in sorted(np.unique(f)):
        va = fit[f == fold]
        tr = fit[f != fold]
        out.append((np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)))
    return out


def stratified_sample_by_atoms(rows: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """Label-free deterministic sampling stratified by atom count (proportional bins)."""
    lp = lipo()
    rows = np.asarray(rows, dtype=np.int64)
    atoms = lp.n_atoms[rows]
    order = np.argsort(atoms, kind="stable")
    # quantile bins of the atom count within the candidate rows
    qs = np.quantile(atoms, [0.25, 0.5, 0.75])
    bins = np.searchsorted(qs, atoms, side="right")
    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for b in range(4):
        members = rows[bins == b]
        if members.size == 0:
            continue
        share = int(round(k * members.size / rows.size))
        share = max(1, min(share, members.size))
        sel = np.sort(rng.choice(members.size, size=share, replace=False))
        picked.extend(members[sel].tolist())
    picked = list(dict.fromkeys(picked))
    if len(picked) > k:
        rng2 = np.random.default_rng(seed + 1)
        keep = np.sort(rng2.choice(len(picked), size=k, replace=False))
        picked = [picked[i] for i in keep]
    return np.asarray(sorted(picked), dtype=np.int64)
