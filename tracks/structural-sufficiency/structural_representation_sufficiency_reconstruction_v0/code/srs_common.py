"""Shared frozen-asset access for Structural Representation Sufficiency & Reconstruction v0.

Round: ``structural-representation-sufficiency-reconstruction-v0``.

Nothing here fits, selects or mutates anything.  It (a) resolves the frozen
predecessor assets, (b) re-enumerates the real induced subgraph instances of the
frozen MSDS families with their exact typed canonical keys *and* the canonical
slot order needed for composition, (c) provides exact attributed-graph identity
(WL hash only for bucketing, VF2 decides), and (d) the varint codec used by the
composition records.

Memory discipline: the box is 27 GB and shared.  The instance cache is stored
flat (int8 node ids), the design matrices stay sparse, and no dense 4200 x 1529
float matrix is ever built except one bounded bucket at a time.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROUND_ID = "structural-representation-sufficiency-reconstruction-v0"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
DATA = ROUND / "data"
FIGURES = ANALYSIS / "figures"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"

sys.path.insert(0, str(SS / "structural_knowledge_composition_v0" / "code"))
sys.path.insert(0, str(SS / "molhiv_multigranular_structure_sharing_v0" / "code"))
import msds_enum as E  # noqa: E402
import skc_common as K  # noqa: E402

FROZEN = json.loads((CONFIGS / "frozen.json").read_text())
VOCAB = FROZEN["vocabulary"]
ATOM_COLS_FULL = tuple(VOCAB["full_atom_columns"])
BOND_COLS_FULL = tuple(VOCAB["full_bond_columns"])
ATOM_COLS_COARSE = tuple(VOCAB["coarse_atom_columns"])
BOND_COLS_COARSE = tuple(VOCAB["coarse_bond_columns"])
FAMILIES = ("size-2", "size-3", "size-4", "cycle-5", "cycle-6")
FAMILY_SIZE = {"size-2": 2, "size-3": 3, "size-4": 4, "cycle-5": 5, "cycle-6": 6}


# ---------------------------------------------------------------------------
# io / hashing / environment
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


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"],
                                      text=True)
        return bool(out.strip())
    except Exception:
        return True


def environment() -> dict[str, Any]:
    try:
        import torch

        torch_v, cuda = torch.__version__, bool(torch.cuda.is_available())
    except Exception:
        torch_v, cuda = None, None
    return {"round_id": ROUND_ID, "seed": SEED, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(),
            "torch": torch_v, "cuda_available": cuda,
            "git_commit": git_commit(), "git_dirty": git_dirty(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


# ---------------------------------------------------------------------------
# frozen molecular data
# ---------------------------------------------------------------------------

_CACHE: dict[str, Any] = {}


def lipo():
    if "lipo" not in _CACHE:
        _CACHE["lipo"] = K.lipo()
    return _CACHE["lipo"]


def vocab() -> dict[str, Any]:
    """Frozen CHECK vocabulary maps, in structure-block column order."""
    if "vocab" in _CACHE:
        return _CACHE["vocab"]
    lp = lipo()
    coarse = {k: i for i, k in enumerate(lp.coarse_keys)}
    full = {k: lp.n_coarse + i for i, k in enumerate(lp.full_keys)}
    fam = np.concatenate([lp.coarse_family, lp.full_family]).astype(int)
    gran = np.array(["COARSE"] * lp.n_coarse + ["FULL"] * lp.n_full)
    v = {"key_to_col": {**coarse, **full}, "col_to_key": lp.keys(),
         "n_nodes": np.array([len(K._key_tuple(k)[0]) for k in lp.keys()], dtype=np.int8),
         "family": fam, "granularity": gran,
         "coarse_keys": lp.coarse_keys, "full_keys": lp.full_keys}
    _CACHE["vocab"] = v
    return v


@__import__("functools").lru_cache(maxsize=None)
def parsed_col(col: int) -> tuple:
    """Parsed canonical key of a frozen structure-block column (cached)."""
    return K._key_tuple(vocab()["col_to_key"][int(col)])


def column_relation(rel: dict[str, Any]) -> dict[str, Any]:
    """Resolve a frozen relation by *column only as a locator*, then by canonical key."""
    v = vocab()
    s_col, l_col = int(rel["S_col"]), int(rel["L_col"])
    s_key, l_key = v["col_to_key"][s_col], v["col_to_key"][l_col]
    out = dict(rel)
    out.update({"S_key": s_key, "L_key": l_key,
                "S_n_nodes": int(v["n_nodes"][s_col]), "L_n_nodes": int(v["n_nodes"][l_col]),
                "S_granularity": str(v["granularity"][s_col]),
                "L_granularity": str(v["granularity"][l_col])})
    out["S_key_tuple"] = K._key_tuple(s_key)
    out["L_key_tuple"] = K._key_tuple(l_key)
    return out


def relations() -> list[dict[str, Any]]:
    if "relations" not in _CACHE:
        _CACHE["relations"] = [column_relation(r) for r in FROZEN["relations"]]
    return _CACHE["relations"]


def count_rows() -> dict[str, np.ndarray]:
    """Frozen integer count matrices (dense int16, bounded and safe)."""
    if "counts" in _CACHE:
        return _CACHE["counts"]
    lp = lipo()
    C = np.asarray(lp.C_int.todense(), dtype=np.int16)
    F = np.asarray(lp.F_int.todense(), dtype=np.int16)
    _CACHE["counts"] = {"C": C, "F": F, "all": np.hstack([C, F])}
    return _CACHE["counts"]


def design_norm() -> Any:
    if "design" not in _CACHE:
        _CACHE["design"] = lipo().design_norm()
    return _CACHE["design"]


def rows_all() -> np.ndarray:
    return np.arange(lipo().n, dtype=np.int64)


# ---------------------------------------------------------------------------
# exact canonical key of a small attributed graph + canonical slot order
# ---------------------------------------------------------------------------


def _rank(values: Sequence[Any]) -> list[int]:
    uniq = sorted(set(values))
    index = {v: i for i, v in enumerate(uniq)}
    return [index[v] for v in values]


def _refine(attrs: Sequence[tuple], neighbours: Sequence[Sequence[tuple[int, tuple]]]) -> list[int]:
    colors = _rank(attrs)
    while True:
        sigs = [(colors[i], tuple(sorted((colors[j], b) for j, b in neighbours[i])))
                for i in range(len(attrs))]
        new = _rank(sigs)
        if new == colors:
            return colors
        colors = new


def canon_order(attrs: Sequence[Sequence[int]], edges: Sequence[tuple[int, int, tuple]],
                atom_cols: Sequence[int], bond_cols: Sequence[int]) -> tuple[tuple, list[int]]:
    """Exact canonical key of a *labelled* attributed graph plus one canonical slot order.

    ``attrs`` is the per-node full attribute row (at least ``max(atom_cols)+1`` wide);
    ``edges`` are ``(i, j, full_bond_attr)`` with local node indices.  The returned
    ``order`` maps canonical slot -> local node index in ``attrs`` and satisfies
    ``order == canonical order of the key``: applying ``order`` to ``attrs``/``edges``
    reproduces the returned key exactly (checked by the caller).
    """
    k = len(attrs)
    a = [tuple(int(row[c]) for c in atom_cols) for row in attrs]
    e = [(min(int(i), int(j)), max(int(i), int(j)),
          tuple(int(row[c]) for c in bond_cols)) for i, j, row in edges]
    nbr: list[list[tuple[int, tuple]]] = [[] for _ in range(k)]
    for i, j, attr in e:
        nbr[i].append((j, attr))
        nbr[j].append((i, attr))
    colors = _refine(a, nbr)
    cells: list[list[int]] = [[] for _ in range(max(colors) + 1)]
    for i, c in enumerate(colors):
        cells[c].append(i)
    cells = [c for c in cells if c]
    best: tuple | None = None
    best_order: list[int] | None = None
    for combo in itertools.product(*[list(itertools.permutations(cell)) for cell in cells]):
        order = [v for group in combo for v in group]
        pos = {v: p for p, v in enumerate(order)}
        node_part = tuple(a[v] for v in order)
        edge_part = tuple(sorted((min(pos[i], pos[j]), max(pos[i], pos[j]), attr)
                                 for i, j, attr in e))
        cand = (node_part, edge_part)
        if best is None or cand < best:
            best, best_order = cand, order
    assert best is not None and best_order is not None
    return best, best_order


def key_graph(key: tuple) -> tuple[list[tuple], list[tuple[int, int, tuple]]]:
    """Attributed graph of a canonical key (canonical order == node order)."""
    nodes, edges = key
    return list(nodes), [(int(i), int(j), tuple(a)) for i, j, a in edges]


def key_cols(key: tuple) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Attribute columns of an *already granularity-collapsed* canonical key."""
    nodes, edges = key
    na = len(nodes[0])
    nb = len(edges[0][2]) if edges else 0
    return tuple(range(na)), tuple(range(nb))


def key_string(key: tuple) -> str:
    return repr(key)


# ---------------------------------------------------------------------------
# real instance enumeration (frozen MSDS families) with key + slot order
# ---------------------------------------------------------------------------


def molecule_graph(g: int) -> dict[str, Any]:
    lp = lipo()
    lo, hi = int(lp.uc.bond_offsets[g]), int(lp.uc.bond_offsets[g + 1])
    ao, ae = int(lp.uc.atom_offsets[g]), int(lp.uc.atom_offsets[g + 1])
    n = int(lp.n_atoms[g])
    atoms = [tuple(int(v) for v in row) for row in lp.uc.atom_feat[ao:ae]]
    edges = []
    nbr: list[list[int]] = [[] for _ in range(n)]
    battr: dict[tuple[int, int], tuple] = {}
    for u, v, f in zip(lp.uc.bond_u[lo:hi].tolist(), lp.uc.bond_v[lo:hi].tolist(),
                       lp.uc.bond_attr[lo:hi].tolist()):
        key = (min(u, v), max(u, v))
        att = tuple(int(x) for x in f)
        battr[key] = att
        nbr[u].append(v)
        nbr[v].append(u)
    edges = [(i, j, battr[(i, j)]) for (i, j) in sorted(battr)]
    return {"n_atoms": n, "atoms": atoms, "edges": edges, "nbr": nbr, "battr": battr,
            "bond_u": lp.uc.bond_u[lo:hi], "bond_v": lp.uc.bond_v[lo:hi]}


def enumerate_molecule(g: int, mol: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every real instance of the frozen families of molecule ``g`` (key + slot order)."""
    mol = molecule_graph(g) if mol is None else mol
    inst = E.instances_for_molecule(mol["n_atoms"], mol["bond_u"], mol["bond_v"])
    out = []
    for fam, nodes in inst:
        s = sorted(int(v) for v in nodes)
        k = len(s)
        edges = []
        for i in range(k):
            for j in range(i + 1, k):
                key = (s[i], s[j])
                if key in mol["battr"]:
                    edges.append((i, j, mol["battr"][key]))
        attrs = [mol["atoms"][v] for v in s]
        kco, oco = canon_order(attrs, edges, ATOM_COLS_COARSE, BOND_COLS_COARSE)
        kfu, ofu = canon_order(attrs, edges, ATOM_COLS_FULL, BOND_COLS_FULL)
        out.append({"family": int(fam), "nodes": tuple(s), "key_co": kco, "order_co": oco,
                    "key_fu": kfu, "order_fu": ofu})
    return out


INSTANCE_CACHE = DATA / "instances_v1.npz"


def build_instance_cache(limit: int = 0) -> dict[str, Any]:
    """Enumerate all instances once, intern the canonical keys, store a flat cache."""
    lp = lipo()
    n = lp.n if limit == 0 else int(limit)
    co_ids: dict[tuple, int] = {}
    fu_ids: dict[tuple, int] = {}
    co_keys: list[tuple] = []
    fu_keys: list[tuple] = []
    graph: list[int] = []
    family: list[int] = []
    kk: list[int] = []
    off = [0]
    nodes: list[int] = []
    ids_co: list[int] = []
    ids_fu: list[int] = []
    ooff = [0]
    orders: list[int] = []
    t0 = time.perf_counter()
    for g in range(n):
        mol = molecule_graph(g)
        inst = enumerate_molecule(g, mol)
        for it in inst:
            graph.append(g)
            family.append(it["family"])
            k = len(it["nodes"])
            kk.append(k)
            nodes.extend(int(v) for v in it["nodes"])
            off.append(len(nodes))
            cid = co_ids.get(it["key_co"])
            if cid is None:
                cid = len(co_keys)
                co_ids[it["key_co"]] = cid
                co_keys.append(it["key_co"])
            ids_co.append(cid)
            fid = fu_ids.get(it["key_fu"])
            if fid is None:
                fid = len(fu_keys)
                fu_ids[it["key_fu"]] = fid
                fu_keys.append(it["key_fu"])
            ids_fu.append(fid)
            orders.extend(int(v) for v in it["order_fu"])
            ooff.append(len(orders))
        if (g + 1) % 500 == 0:
            print(f"[enum] {g + 1}/{n} {time.perf_counter() - t0:.0f}s", flush=True)
    payload = dict(graph=np.asarray(graph, dtype=np.int32), family=np.asarray(family, dtype=np.int8),
                   k=np.asarray(kk, dtype=np.int8), node_off=np.asarray(off, dtype=np.int64),
                   nodes=np.asarray(nodes, dtype=np.int8), id_co=np.asarray(ids_co, dtype=np.int32),
                   id_fu=np.asarray(ids_fu, dtype=np.int32),
                   order_off=np.asarray(ooff, dtype=np.int64),
                   order=np.asarray(orders, dtype=np.int8),
                   coarse_keys=np.asarray([repr(k) for k in co_keys]),
                   full_keys=np.asarray([repr(k) for k in fu_keys]),
                   n_instance=len(graph), n_graph=n, seconds=time.perf_counter() - t0)
    np.savez_compressed(INSTANCE_CACHE, **payload)
    return {"n_instance": len(graph), "n_co_types": len(co_keys), "n_fu_types": len(fu_keys),
            "seconds": float(payload["seconds"]), "path": rel(INSTANCE_CACHE),
            "sha256": sha256_file(INSTANCE_CACHE)}


def instances() -> dict[str, Any]:
    """Flat instance cache plus per-(graph) index and vocabulary column maps."""
    if "inst" in _CACHE:
        return _CACHE["inst"]
    z = dict(np.load(INSTANCE_CACHE, allow_pickle=False))
    co_keys = [str(s) for s in z["coarse_keys"]]
    fu_keys = [str(s) for s in z["full_keys"]]
    co_col = {k: i for i, k in enumerate(co_keys)}
    fu_col = {k: i for i, k in enumerate(fu_keys)}
    by_graph = np.argsort(z["graph"], kind="stable")
    starts = np.searchsorted(z["graph"][by_graph], np.arange(int(z["n_graph"]) + 1))
    v = vocab()
    inst = {"z": z, "co_keys": co_keys, "fu_keys": fu_keys,
            "co_id_of_col": np.array([co_col.get(k, -1) for k in v["coarse_keys"]], dtype=np.int64),
            "fu_id_of_col": np.array([fu_col.get(k, -1) for k in v["full_keys"]], dtype=np.int64),
            "co_col_of_id": np.array([v["key_to_col"].get(k, -1) for k in co_keys], dtype=np.int64),
            "fu_col_of_id": np.array([v["key_to_col"].get(k, -1) for k in fu_keys], dtype=np.int64),
            "by_graph": by_graph, "starts": starts}
    counts = np.bincount(z["id_co"], minlength=len(co_keys))
    counts_fu = np.bincount(z["id_fu"], minlength=len(fu_keys))
    inst["co_count"] = counts
    inst["fu_count"] = counts_fu
    _CACHE["inst"] = inst
    return inst


def graph_instances(g: int) -> dict[str, np.ndarray]:
    inst = instances()
    a, b = int(inst["starts"][g]), int(inst["starts"][g + 1])
    sel = inst["by_graph"][a:b]
    z = inst["z"]
    out = {"index": sel, "family": z["family"][sel], "k": z["k"][sel],
           "id_co": z["id_co"][sel], "id_fu": z["id_fu"][sel],
           "node_off": z["node_off"], "nodes": z["nodes"],
           "order_off": z["order_off"], "order": z["order"]}
    return out


def instance_nodes(row: int) -> tuple[int, ...]:
    z = instances()["z"]
    a, b = int(z["node_off"][row]), int(z["node_off"][row + 1])
    return tuple(int(v) for v in z["nodes"][a:b])


def instance_order(row: int) -> tuple[int, ...]:
    z = instances()["z"]
    a, b = int(z["order_off"][row]), int(z["order_off"][row + 1])
    return tuple(int(v) for v in z["order"][a:b])


# ---------------------------------------------------------------------------
# exact attributed-graph identity of whole molecules
# ---------------------------------------------------------------------------


def _nx_graph(mol: dict[str, Any]):
    import networkx as nx

    G = nx.Graph()
    for i, a in enumerate(mol["atoms"]):
        G.add_node(i, a=",".join(str(v) for v in a))
    for i, j, b in mol["edges"]:
        G.add_edge(i, j, b=",".join(str(v) for v in b))
    return G


def wl_bucket(g: int, mol: dict[str, Any] | None = None) -> str:
    import networkx as nx

    mol = molecule_graph(g) if mol is None else mol
    G = _nx_graph(mol)
    h = nx.weisfeiler_lehman_graph_hash(G, node_attr="a", edge_attr="b", iterations=3)
    return f"{mol['n_atoms']}|{h}"


def isomorphic(g1: int, g2: int) -> bool:
    import networkx as nx

    A, B = _nx_graph(molecule_graph(g1)), _nx_graph(molecule_graph(g2))
    nm = lambda a, b: a["a"] == b["a"]  # noqa: E731
    em = lambda a, b: a["b"] == b["b"]  # noqa: E731
    return bool(nx.is_isomorphic(A, B, node_match=nm, edge_match=em))


def identity_classes(rows: Iterable[int] | None = None) -> dict[str, Any]:
    """Exact attributed-graph identity classes; WL only buckets, VF2 decides."""
    lp = lipo()
    rows = np.arange(lp.n, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    buckets: dict[str, list[int]] = {}
    for g in rows:
        buckets.setdefault(wl_bucket(int(g)), []).append(int(g))
    cls: dict[int, int] = {}
    classes: list[list[int]] = []
    class_of_rep: dict[int, int] = {}
    n_vf2 = 0
    for key in sorted(buckets):
        members = buckets[key]
        reps: list[int] = []
        for g in members:
            hit = None
            for r in reps:
                n_vf2 += 1
                if isomorphic(r, g):
                    hit = r
                    break
            if hit is None:
                reps.append(g)
                class_of_rep[g] = len(classes)
                classes.append([g])
                hit = g
            cls[g] = hit
            classes[class_of_rep[hit]].append(g if g != hit else g)
            if g != hit:
                # the representative is already in the class
                pass
    # a class list may contain the representative twice if g == hit; drop duplicates
    classes = [sorted(set(c)) for c in classes]
    order = sorted(range(len(classes)), key=lambda i: min(classes[i]))
    id_of_rep = {min(classes[c]): n for n, c in enumerate(order)}
    ident = np.zeros(lp.n, dtype=np.int64) - 1
    for g, rep in cls.items():
        ident[g] = id_of_rep[rep]
    sizes = [len(classes[i]) for i in order]
    return {"identity": ident, "n_classes": len(classes), "sizes": sizes,
            "n_vf2_calls": n_vf2, "bucket_sizes": {k: len(v) for k, v in buckets.items()}}


# ---------------------------------------------------------------------------
# unsigned varint codec
# ---------------------------------------------------------------------------


def uv_len(n: int) -> int:
    if n < 0:
        raise ValueError("varint needs non-negative")
    c = 1
    while n >= 0x80:
        n >>= 7
        c += 1
    return c


class Writer:
    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def uv(self, n: int) -> None:
        n = int(n)
        if n < 0:
            raise ValueError(n)
        while True:
            b = n & 0x7F
            n >>= 7
            if n:
                self.buf.append(b | 0x80)
            else:
                self.buf.append(b)
                return

    def raw(self, b: bytes) -> None:
        self.buf.extend(b)

    def __len__(self) -> int:
        return len(self.buf)


class Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes) -> None:
        self.buf = bytes(buf)
        self.pos = 0

    def uv(self) -> int:
        shift = 0
        out = 0
        while True:
            b = self.buf[self.pos]
            self.pos += 1
            out |= (b & 0x7F) << shift
            if not (b & 0x80):
                return out
            shift += 7
