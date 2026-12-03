"""Phase A synthetic mechanism check (section 10).

Generation is completely deterministic (numpy seed 0) and happens before any
label is used by a learner.  The hidden mechanism (``W_true``/``L_true``/``q_H``)
exists only inside this generator; it is never an input to any learned model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

import rspl_common as C
import rspl_data as D
import rspl_programs as P


# ---------------------------------------------------------------------------
# random trees and exact labelled-tree identity
# ---------------------------------------------------------------------------


def random_tree(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Parent pointers of a tree with n in [8,12], attachment to degree<4 nodes."""
    n = int(rng.integers(C.SYNTH_MIN_N, C.SYNTH_MAX_N + 1))
    parents = np.full(n, -1, dtype=np.int64)
    degree = np.zeros(n, dtype=np.int64)
    for v in range(1, n):
        eligible = np.flatnonzero(degree[:v] < C.SYNTH_MAX_DEGREE)
        if eligible.size == 0:
            raise RuntimeError("tree generator ran out of degree<4 attachment nodes")
        parent = int(eligible[int(rng.integers(0, eligible.size))])
        parents[v] = parent
        degree[parent] += 1
        degree[v] += 1
    return parents, degree


def tree_edges(parents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = parents.size
    u = np.asarray([min(v, int(parents[v])) for v in range(1, n)], dtype=np.int64)
    v = np.asarray([max(v, int(parents[v])) for v in range(1, n)], dtype=np.int64)
    order = np.lexsort((v, u))
    return u[order], v[order]


def tree_canonical_key(atom_type: np.ndarray, atom_x: np.ndarray, bond_u: np.ndarray,
                       bond_v: np.ndarray) -> str:
    """Exact canonical form of a labelled tree (AHU with one/two centres)."""
    n = int(atom_type.size)
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(bond_u.tolist(), bond_v.tolist()):
        adj[a].append(int(b))
        adj[b].append(int(a))
    labels = [f"{int(atom_type[i])}:{int(atom_x[i])}" for i in range(n)]

    def rooted(v: int, parent: int, memo: dict[tuple[int, int], str]) -> str:
        key = (v, parent)
        if key in memo:
            return memo[key]
        children = sorted(rooted(c, v, memo) for c in adj[v] if c != parent)
        out = "(" + labels[v] + "".join(children) + ")"
        memo[key] = out
        return out

    degree = np.asarray([len(a) for a in adj], dtype=np.int64)
    leaves = [i for i in range(n) if degree[i] <= 1]
    remaining = set(range(n))
    current = set(leaves)
    while len(remaining) > 2:
        remaining -= current
        nxt = set()
        for v in remaining:
            if sum(1 for u in adj[v] if u in remaining) <= 1:
                nxt.add(v)
        current = nxt
    centres = sorted(remaining)
    forms = [rooted(c, -1, {}) for c in centres]
    return min(forms)


# ---------------------------------------------------------------------------
# graph construction
# ---------------------------------------------------------------------------


def make_graph(gid: int, atom_type: np.ndarray, atom_x: np.ndarray,
               bond_u: np.ndarray, bond_v: np.ndarray) -> D.Graph:
    return D.Graph(
        gid=gid,
        atom_cat=np.asarray(atom_type, dtype=np.int64).reshape(-1, 1),
        bond_u=np.asarray(bond_u, dtype=np.int64),
        bond_v=np.asarray(bond_v, dtype=np.int64),
        bond_cat=np.zeros((len(bond_u), 1), dtype=np.int64),
        atom_num=np.asarray(atom_x, dtype=np.float32).reshape(-1, 1),
    )


def template_from_definition(template: str, types: Sequence[int]) -> D.Graph:
    edges = C.TEMPLATES[template]
    bond_u = np.asarray([min(a, b) for a, b in edges], dtype=np.int64)
    bond_v = np.asarray([max(a, b) for a, b in edges], dtype=np.int64)
    return make_graph(-1, np.asarray(types, dtype=np.int64), np.zeros(5, np.int64), bond_u, bond_v)


def canonical_family_key(template: str, types: Sequence[int]) -> tuple[int, ...]:
    """Canonical key of the target definition (all bond types 0)."""
    abstract = template_from_definition(template, types)
    occs = P.enumerate_template(abstract, template)
    if len(occs) != 1:
        raise RuntimeError(f"target definition {template} does not form exactly one occurrence")
    return occs[0].key


def _contains(g: D.Graph, template: str, key: Sequence[int]) -> bool:
    return any(occ.key == tuple(key) for occ in P.enumerate_template(g, template))


def generate_family_graph(rng: np.random.Generator, template: str, types: Sequence[int]) -> D.Graph:
    n = int(rng.integers(C.SYNTH_MIN_N, C.SYNTH_MAX_N + 1))
    edges = list(C.TEMPLATES[template])
    degree = np.zeros(n, dtype=np.int64)
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    parents = np.full(n, -1, dtype=np.int64)
    for v in range(5, n):
        eligible = np.flatnonzero(degree[:v] < C.SYNTH_MAX_DEGREE)
        parent = int(eligible[int(rng.integers(0, eligible.size))])
        parents[v] = parent
        degree[parent] += 1
        degree[v] += 1
    bond_u = [min(a, b) for a, b in edges]
    bond_v = [max(a, b) for a, b in edges]
    for v in range(5, n):
        p = int(parents[v])
        bond_u.append(min(p, v))
        bond_v.append(max(p, v))
    order = np.lexsort((np.asarray(bond_v), np.asarray(bond_u)))
    atom_type = np.asarray(list(types) + [int(rng.integers(0, C.SYNTH_N_TYPES)) for _ in range(5, n)], dtype=np.int64)
    atom_x = np.asarray([int(rng.choice([-1, 1])) for _ in range(n)], dtype=np.int64)
    return make_graph(-1, atom_type, atom_x, np.asarray(bond_u)[order], np.asarray(bond_v)[order])


# ---------------------------------------------------------------------------
# hidden mechanism (generator only)
# ---------------------------------------------------------------------------


def _x(g: D.Graph) -> np.ndarray:
    return np.asarray(g.atom_num[:, 0], dtype=np.float64)


def true_z(g: D.Graph) -> np.ndarray:
    """z_v = 0.8 * mean(W_true anchored at v) + 1.2 * mean(L_true anchored at v)."""
    x = _x(g)
    w_sum = np.zeros(g.n, dtype=np.float64)
    w_cnt = np.zeros(g.n, dtype=np.int64)
    l_sum = np.zeros(g.n, dtype=np.float64)
    l_cnt = np.zeros(g.n, dtype=np.int64)
    for j in range(g.n):
        nb = g.nbrs[j].tolist()
        for i in nb:
            for k in nb:
                if i == k:
                    continue
                w_sum[j] += x[i] * x[j] * x[k]
                w_cnt[j] += 1
                for ell in g.nbrs[k].tolist():
                    if ell in (i, j):
                        continue
                    l_sum[j] += x[i] * x[j] * x[k] * x[ell]
                    l_cnt[j] += 1
    mean_w = np.divide(w_sum, w_cnt, out=np.zeros_like(w_sum), where=w_cnt > 0)
    mean_l = np.divide(l_sum, l_cnt, out=np.zeros_like(l_sum), where=l_cnt > 0)
    return 0.8 * mean_w + 1.2 * mean_l


def nonlinear_from_z(z: np.ndarray) -> float:
    return float(np.max(z) + 0.5 * np.mean(z) + 0.2 * np.mean(z) ** 2)


def q_of_occurrence(g: D.Graph, template: str, mapping: Sequence[int]) -> float:
    x = _x(g)

    def w(a: int, b: int, c: int) -> float:
        return float(x[mapping[a]] * x[mapping[b]] * x[mapping[c]])

    if template == "P5":
        return w(0, 1, 2) * w(2, 3, 4)
    if template == "T5":
        return w(1, 0, 2) * w(0, 3, 4)
    raise ValueError(template)


def q_node(g: D.Graph, template: str, key: Sequence[int]) -> np.ndarray:
    total = np.zeros(g.n, dtype=np.float64)
    count = np.zeros(g.n, dtype=np.int64)
    for occ in P.enumerate_template(g, template):
        if occ.key != tuple(key):
            continue
        values = [q_of_occurrence(g, template, m) for m in occ.mappings]
        q = float(np.mean(values))
        for v in occ.nodes:
            total[v] += q
            count[v] += 1
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


# ---------------------------------------------------------------------------
# dataset generation
# ---------------------------------------------------------------------------


@dataclass
class SyntheticBundle:
    source_fit: Any
    source_dev: Any
    families: dict[str, dict[str, Any]]
    mechanism: dict[str, Any]
    manifest: dict[str, Any]


def _record(graphs: list[D.Graph], labels: list[float], zs: list[np.ndarray], qs: list[np.ndarray],
            keys: list[str]) -> dict[str, Any]:
    return {
        "graphs": graphs,
        "labels": np.asarray(labels, dtype=np.float64),
        "z": zs,
        "q": qs,
        "keys": keys,
    }


def generate(seed: int = 0, verbose: bool = True) -> SyntheticBundle:
    rng = np.random.default_rng(int(seed))
    seen: set[str] = set()
    targets = {role: canonical_family_key(t, ty) for role, (t, ty) in C.SYNTH_TARGETS.items()}

    def accept(g: D.Graph) -> bool:
        key = tree_canonical_key(g.atom_type(), g.atom_num[:, 0].astype(np.int64), g.bond_u, g.bond_v)
        if key in seen:
            return False
        seen.add(key)
        return True

    # source graphs: reject any complete target structure
    source: list[D.Graph] = []
    attempts = 0
    while len(source) < C.SYNTH_SOURCEFIT + C.SYNTH_SOURCEDEV:
        attempts += 1
        parents, _ = random_tree(rng)
        n = parents.size
        bu, bv = tree_edges(parents)
        atom_type = rng.integers(0, C.SYNTH_N_TYPES, size=n)
        atom_x = rng.choice([-1, 1], size=n)
        g = make_graph(-1, atom_type, atom_x, bu, bv)
        if any(_contains(g, C.SYNTH_TARGETS[role][0], targets[role]) for role in C.ROLE_ORDER):
            continue
        if not accept(g):
            continue
        source.append(g)
    source_fit = source[: C.SYNTH_SOURCEFIT]
    source_dev = source[C.SYNTH_SOURCEFIT:]

    families: dict[str, dict[str, Any]] = {}
    for role in C.ROLE_ORDER:
        template, types = C.SYNTH_TARGETS[role]
        key = targets[role]
        others = [r for r in C.ROLE_ORDER if r != role]
        support: list[D.Graph] = []
        query: list[D.Graph] = []
        attempts = 0
        while len(support) < C.SYNTH_SUPPORT or len(query) < C.SYNTH_QUERY:
            attempts += 1
            g = generate_family_graph(rng, template, types)
            if any(_contains(g, C.SYNTH_TARGETS[o][0], targets[o]) for o in others):
                continue
            if not accept(g):
                continue
            if len(support) < C.SYNTH_SUPPORT:
                support.append(g)
            else:
                query.append(g)
        families[role] = {
            "template": template,
            "types": list(types),
            "key": key,
            "support_graphs": support,
            "query_graphs": query,
            "generation_attempts": attempts,
        }
        if verbose:
            C.log(f"synthetic {role}: support {len(support)} query {len(query)} (attempts {attempts})")

    # hidden targets, computed only after all identities are frozen
    mechanism: dict[str, Any] = {"source_attempts": attempts}
    for name, graphs in (("source_fit", source_fit), ("source_dev", source_dev)):
        zs = [true_z(g) for g in graphs]
        mechanism[name] = _record(graphs, [nonlinear_from_z(z) for z in zs], zs,
                                  [np.zeros(g.n, dtype=np.float64) for g in graphs],
                                  ["" for _ in graphs])
    for role, family in families.items():
        gamma = C.SYNTH_GAMMA[role]
        template, key = family["template"], family["key"]
        for name, graphs in (("support", family["support_graphs"]), ("query", family["query_graphs"])):
            zs = [true_z(g) for g in graphs]
            qs = [q_node(g, template, key) for g in graphs]
            labels = [nonlinear_from_z(z + gamma * q) for z, q in zip(zs, qs)]
            mechanism[f"{role}_{name}"] = _record(graphs, labels, zs, qs, ["" for _ in graphs])

    bundle = SyntheticBundle(
        source_fit=mechanism["source_fit"],
        source_dev=mechanism["source_dev"],
        families=families,
        mechanism=mechanism,
        manifest={
            "seed": int(seed),
            "n_source_fit": C.SYNTH_SOURCEFIT,
            "n_source_dev": C.SYNTH_SOURCEDEV,
            "n_support": C.SYNTH_SUPPORT,
            "n_query": C.SYNTH_QUERY,
            "targets": {role: {"template": C.SYNTH_TARGETS[role][0], "types": list(C.SYNTH_TARGETS[role][1]),
                               "key": list(targets[role]), "gamma": C.SYNTH_GAMMA[role]}
                        for role in C.ROLE_ORDER},
        },
    )
    return bundle


def tables(bundle: SyntheticBundle):
    """(source_fit, source_dev, {role: (template, support_table, query_table)}) as train Tables."""
    from rspl_train import Table

    atom_dims = (C.SYNTH_N_TYPES,)
    bond_dims = (1,)
    def table(name: str, rec: Mapping[str, Any]) -> Table:
        return Table(name=name, graphs=list(rec["graphs"]), labels=np.asarray(rec["labels"], dtype=np.float64),
                     atom_dims=atom_dims, bond_dims=bond_dims,
                     row_ids=np.arange(len(rec["graphs"]), dtype=np.int64))
    fit = table("synthetic_source_fit", bundle.mechanism["source_fit"])
    dev = table("synthetic_source_dev", bundle.mechanism["source_dev"])
    fams = {}
    for role, family in bundle.families.items():
        fams[role] = (
            family["template"],
            table(f"synthetic_{role}_support", bundle.mechanism[f"{role}_support"]),
            table(f"synthetic_{role}_query", bundle.mechanism[f"{role}_query"]),
        )
    return fit, dev, fams


def save(path, bundle: SyntheticBundle) -> None:
    payload: dict[str, np.ndarray] = {}
    for name in ("source_fit", "source_dev"):
        rec = bundle.mechanism[name]
        payload.update(_arrays(f"{name}", rec))
    for role in C.ROLE_ORDER:
        for part in ("support", "query"):
            rec = bundle.mechanism[f"{role}_{part}"]
            payload.update(_arrays(f"{role}_{part}", rec))
    C.atomic_write_npz(path, payload)


def _arrays(prefix: str, rec: Mapping[str, Any]) -> dict[str, np.ndarray]:
    graphs = rec["graphs"]
    n = np.asarray([g.n for g in graphs], dtype=np.int64)
    atom_type = np.concatenate([g.atom_type() for g in graphs]).astype(np.int64)
    atom_x = np.concatenate([g.atom_num[:, 0] for g in graphs]).astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(n)])
    edge_u = np.concatenate([g.bond_u for g in graphs]).astype(np.int64)
    edge_v = np.concatenate([g.bond_v for g in graphs]).astype(np.int64)
    edge_off = np.concatenate([[0], np.cumsum([g.m for g in graphs])])
    z = np.concatenate(rec["z"]).astype(np.float64)
    q = np.concatenate(rec["q"]).astype(np.float64)
    return {
        f"{prefix}_node_ptr": offsets.astype(np.int64),
        f"{prefix}_atom_type": atom_type,
        f"{prefix}_atom_x": atom_x,
        f"{prefix}_bond_ptr": edge_off.astype(np.int64),
        f"{prefix}_bond_u": edge_u,
        f"{prefix}_bond_v": edge_v,
        f"{prefix}_labels": np.asarray(rec["labels"], dtype=np.float64),
        f"{prefix}_z": z,
        f"{prefix}_q": q,
        f"{prefix}_n": n,
    }


def load(path) -> SyntheticBundle:
    with np.load(path, allow_pickle=False) as handle:
        data = {k: np.asarray(handle[k]) for k in handle.files}
    mechanism: dict[str, Any] = {}
    for name in ("source_fit", "source_dev", "D1_support", "D1_query", "D2_support", "D2_query",
                 "E1_support", "E1_query", "E2_support", "E2_query"):
        mechanism[name] = _load_record(name, data)
    families = {}
    for role in C.ROLE_ORDER:
        template, types = C.SYNTH_TARGETS[role]
        families[role] = {
            "template": template,
            "types": list(types),
            "key": canonical_family_key(template, types),
            "support_graphs": mechanism[f"{role}_support"]["graphs"],
            "query_graphs": mechanism[f"{role}_query"]["graphs"],
        }
    manifest = {
        "seed": 0,
        "n_source_fit": C.SYNTH_SOURCEFIT,
        "n_source_dev": C.SYNTH_SOURCEDEV,
        "n_support": C.SYNTH_SUPPORT,
        "n_query": C.SYNTH_QUERY,
        "targets": {role: {"template": C.SYNTH_TARGETS[role][0], "types": list(C.SYNTH_TARGETS[role][1]),
                           "key": list(canonical_family_key(*C.SYNTH_TARGETS[role])),
                           "gamma": C.SYNTH_GAMMA[role]} for role in C.ROLE_ORDER},
    }
    return SyntheticBundle(mechanism["source_fit"], mechanism["source_dev"], families, mechanism, manifest)


def _load_record(name: str, data: Mapping[str, np.ndarray]) -> dict[str, Any]:
    n = data[f"{name}_n"]
    node_ptr = data[f"{name}_node_ptr"]
    bond_ptr = data[f"{name}_bond_ptr"]
    graphs: list[D.Graph] = []
    for i in range(n.size):
        a0, a1 = int(node_ptr[i]), int(node_ptr[i + 1])
        b0, b1 = int(bond_ptr[i]), int(bond_ptr[i + 1])
        graphs.append(make_graph(i, data[f"{name}_atom_type"][a0:a1], data[f"{name}_atom_x"][a0:a1],
                                 data[f"{name}_bond_u"][b0:b1], data[f"{name}_bond_v"][b0:b1]))
    z = data[f"{name}_z"]
    q = data[f"{name}_q"]
    zs = [z[node_ptr[i]:node_ptr[i + 1]] for i in range(n.size)]
    qs = [q[node_ptr[i]:node_ptr[i + 1]] for i in range(n.size)]
    return {"graphs": graphs, "labels": data[f"{name}_labels"], "z": zs, "q": qs,
            "keys": [""] * len(graphs)}


# ---------------------------------------------------------------------------
# generator-mechanism oracle (verification only)
# ---------------------------------------------------------------------------


def oracle_fit_gamma(zs: Sequence[np.ndarray], qs: Sequence[np.ndarray], labels: Sequence[float],
                     k: int) -> dict[str, Any]:
    grid = C.GAMMA_GRID
    support = int(k)
    errors = np.zeros(len(grid), dtype=np.float64)
    for gi, gamma in enumerate(grid):
        for i in range(support):
            pred = nonlinear_from_z(zs[i] + gamma * qs[i])
            errors[gi] += (pred - labels[i]) ** 2
    best = int(np.argmin(errors))
    return {"gamma": float(grid[best]), "support_mse": float(errors[best] / max(1, support))}


def oracle_predict(zs: Sequence[np.ndarray], qs: Sequence[np.ndarray], gamma: float) -> np.ndarray:
    return np.asarray([nonlinear_from_z(z + gamma * q) for z, q in zip(zs, qs)], dtype=np.float64)
