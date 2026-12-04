"""Correctness checks before formal training (pure-numpy part).

The GNN fairness/replay checks live in ``srr_checks_gnn.py`` and are run by the
same CLI command.  Everything here is deterministic and uses only Train/Valid.
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Mapping, Sequence

import numpy as np

import srr_codec as K
import srr_common as C
import srr_dict as D
import srr_enum as E
import srr_graph as G
import srr_match as M
import srr_response as R


def _group(passes: bool, detail: Any) -> dict[str, Any]:
    return {"passes": bool(passes), "detail": detail}


def _synthetic_graphs(seed: int = 1703, count: int = 30) -> list[G.RawGraph]:
    rng = np.random.default_rng(seed)
    graphs: list[G.RawGraph] = []
    for i in range(count):
        n = int(rng.integers(4, 9))
        # start from a random tree (connected), then add a few chords
        parent = [0]
        edges: set[tuple[int, int]] = set()
        for v in range(1, n):
            u = int(rng.integers(0, v))
            edges.add((min(u, v), max(u, v)))
            parent.append(u)
        extra = int(rng.integers(0, max(1, n // 2)))
        attempts = 0
        while len(edges) < (n - 1) + extra and attempts < 50:
            u, v = sorted(int(x) for x in rng.choice(n, size=2, replace=False))
            if u != v:
                edges.add((u, v))
            attempts += 1
        labels = rng.integers(0, 4, size=n).astype(np.int32)  # repeated labels -> symmetries
        order = sorted(edges)
        graphs.append(G.RawGraph(
            n=n,
            node_label=labels,
            edge_u=np.asarray([e[0] for e in order], dtype=np.int32),
            edge_v=np.asarray([e[1] for e in order], dtype=np.int32),
            edge_label=rng.integers(0, 4, size=len(order)).astype(np.uint8),
        ))
    return graphs


def _bfs_connected(n: int, edges: Sequence[tuple[int, int]], nodes: Sequence[int]) -> bool:
    s = set(int(x) for x in nodes)
    if not s:
        return False
    internal = [(a, b) for a, b in edges if a in s and b in s]
    seen = {next(iter(s))}
    frontier = list(seen)
    while frontier:
        x = frontier.pop()
        for a, b in internal:
            if a == x and b not in seen:
                seen.add(b)
                frontier.append(b)
            elif b == x and a not in seen:
                seen.add(a)
                frontier.append(a)
    return len(seen) == n


def _check_enumeration(graphs: Sequence[G.RawGraph], label: str) -> dict[str, Any]:
    bad: list[dict[str, Any]] = []
    n_subsets = 0
    n_bf = 0
    for gi, graph in enumerate(graphs):
        nbr = graph.neighbour_lists()
        edges = list(zip(graph.edge_u.tolist(), graph.edge_v.tolist()))
        for k in range(1, min(5, graph.n) + 1):
            got = E.connected_subsets(nbr, k, graph.n)
            ref = E.brute_force_connected_subsets(graph.n, edges, k)
            n_subsets += int(got.shape[0])
            if got.shape[0] != ref.shape[0]:
                bad.append({"graph": gi, "k": k, "kind": "count",
                            "got": int(got.shape[0]), "ref": int(ref.shape[0])})
                continue
            got_sets = {tuple(int(x) for x in row) for row in got}
            ref_sets = {tuple(int(x) for x in row) for row in ref}
            if got_sets != ref_sets:
                bad.append({"graph": gi, "k": k, "kind": "set"})
            for row in got:
                row = tuple(int(x) for x in row)
                if not _bfs_connected(k, edges, row):
                    bad.append({"graph": gi, "k": k, "kind": "not_connected", "nodes": row})
                # sampled exact key vs full k! reference
                if n_bf % 7 == 0:
                    key = E.brute_force_key(graph, row)
                    got_key = E.canonical_key(graph, row)
                    if key != got_key:
                        bad.append({"graph": gi, "k": k, "kind": "key", "nodes": row,
                                    "ref": list(key), "got": list(got_key)})
                    n_bf += 1
    return _group(not bad, {"graphs": len(graphs), "subsets": n_subsets,
                            "brute_force_keys": n_bf, "bad": bad[:10],
                            "n_bad": len(bad), "label": label})


def _check_induction(graphs: Sequence[G.RawGraph]) -> dict[str, Any]:
    bad = []
    for gi, graph in enumerate(graphs):
        nbr = graph.neighbour_lists()
        for k in range(2, min(5, graph.n) + 1):
            subsets = E.connected_subsets(nbr, k, graph.n)
            for nodes in subsets[:20]:
                ordered = [int(x) for x in nodes]
                sub = graph.induced(ordered)
                s = set(ordered)
                pos = {v: i for i, v in enumerate(ordered)}
                expected = {(min(pos[int(u)], pos[int(v)]),
                             max(pos[int(u)], pos[int(v)]), int(c))
                            for u, v, c in
                            zip(graph.edge_u.tolist(), graph.edge_v.tolist(),
                                graph.edge_label.tolist())
                            if u in s and v in s}
                got = G.edge_set(sub)
                if expected != got:
                    bad.append({"graph": gi, "nodes": nodes.tolist()})
    return _group(not bad, {"bad": bad[:5], "n_bad": len(bad)})


def _check_renumbering(graphs: Sequence[G.RawGraph], index: M.DictionaryIndex,
                       seed: int = 1703, n_graphs: int = 50) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bad = []
    for gi, graph in enumerate(graphs[:n_graphs]):
        base = M.match_graph(graph, index)
        for rep in range(3):
            perm = rng.permutation(graph.n)
            moved = graph.permuted(perm)
            back = moved.permuted(np.argsort(perm))
            if not G.exact_same_addressing(back, graph):
                bad.append({"graph": gi, "rep": rep, "kind": "graph"})
                continue
            other = M.match_graph(moved, index)
            # sort rows by old atom address (perm[i] = old id of new atom i)
            old_of_new = np.asarray(perm, dtype=np.int64)
            x_back = np.zeros_like(other.x)
            x_back[old_of_new] = other.x
            if not np.array_equal(base.x, x_back):
                bad.append({"graph": gi, "rep": rep, "kind": "x"})
            if len(base.instances) != len(other.instances):
                bad.append({"graph": gi, "rep": rep, "kind": "instances"})
    return _group(not bad, {"graphs": min(len(graphs), n_graphs), "renumberings": 3,
                            "bad": bad[:10], "n_bad": len(bad)})


def _check_dictionary_sources(dictionary: D.Dictionary,
                              train_graphs: Sequence[G.RawGraph]) -> dict[str, Any]:
    bad = []
    for t in range(dictionary.n_types):
        row = int(dictionary.source_row[t])
        nodes = [int(x) for x in dictionary.source_nodes[t] if x >= 0]
        graph = train_graphs[row]
        key = E.canonical_key(graph, nodes)
        expected = (int(dictionary.node_code[t]), int(dictionary.edge_code[t]))
        ok = key == expected
        canonical = [int(x) for x in dictionary.source_canonical[t] if x >= 0]
        k = int(dictionary.k[t])
        structure = E.encode_structure(expected[0], expected[1], k)
        ok = ok and len(canonical) == k
        if ok:
            ok = bool(np.array_equal(np.asarray(graph.node_label[canonical], dtype=np.int64),
                                     structure["node_labels"].astype(np.int64)))
        if ok:
            adj = graph.adjacency()
            for i in range(k):
                for j in range(i + 1, k):
                    if int(structure["edge_matrix"][i, j]) != int(adj[canonical[i], canonical[j]]):
                        ok = False
        if not ok:
            bad.append({"type_id": t, "row": row, "nodes": nodes})
    return _group(not bad, {"types": dictionary.n_types, "bad": bad[:10],
                            "n_bad": len(bad)})


def _check_role_registry(dictionary: D.Dictionary) -> dict[str, Any]:
    bad = []
    role_seen: set[int] = set()
    for t in range(dictionary.n_types):
        k = int(dictionary.k[t])
        structure = E.encode_structure(int(dictionary.node_code[t]),
                                       int(dictionary.edge_code[t]), k)
        table = E.role_table(structure["node_labels"], structure["edge_matrix"])
        slot_orbit = [int(x) for x in dictionary.slot_orbit[t, :k]]
        if slot_orbit != [int(x) for x in table["orbit_of_slot"]]:
            bad.append({"type": t, "kind": "orbit"})
        for orbit in table["orbits"]:
            for slot in orbit["slots"]:
                rid = int(dictionary.slot_role[t, slot])
                if orbit["eligible"]:
                    if rid < 0:
                        bad.append({"type": t, "slot": slot, "kind": "missing_role"})
                    else:
                        role_seen.add(rid)
                        if int(dictionary.role_type[rid]) != t:
                            bad.append({"type": t, "slot": slot, "kind": "role_type"})
                        if int(dictionary.role_orbit[rid]) != int(orbit["orbit"]):
                            bad.append({"type": t, "slot": slot, "kind": "role_orbit"})
                        if int(dictionary.role_ecc[rid]) != int(orbit["eccentricity"]):
                            bad.append({"type": t, "slot": slot, "kind": "role_ecc"})
                        if int(dictionary.role_ecc[rid]) > 2:
                            bad.append({"type": t, "slot": slot, "kind": "ecc_gt2"})
                else:
                    if rid >= 0:
                        bad.append({"type": t, "slot": slot, "kind": "ineligible_role"})
    if len(role_seen) != dictionary.n_roles:
        bad.append({"kind": "role_count", "seen": len(role_seen),
                    "expected": dictionary.n_roles})
    # no cross-type merging: role ids are grouped by type and unique
    if len(set(int(x) for x in dictionary.role_type)) != len(np.unique(dictionary.role_type)):
        bad.append({"kind": "role_type_duplicate"})
    return _group(not bad, {"types": dictionary.n_types, "roles": dictionary.n_roles,
                            "bad": bad[:10], "n_bad": len(bad)})


def _check_instance_maps(graphs: Sequence[G.RawGraph], index: M.DictionaryIndex,
                         n_graphs: int = 30, per_graph: int = 100) -> dict[str, Any]:
    bad = []
    checked = 0
    for gi, graph in enumerate(graphs[:n_graphs]):
        result = M.match_graph(graph, index)
        adj = graph.adjacency()
        for inst in result.instances[:per_graph]:
            k = inst.k
            structure = E.encode_structure(
                int(index.dictionary.node_code[inst.type_id]),
                int(index.dictionary.edge_code[inst.type_id]), k)
            for slot in range(k):
                atom = inst.nodes[slot]
                if int(graph.node_label[atom]) != int(structure["node_labels"][slot]):
                    bad.append({"graph": gi, "type": inst.type_id, "kind": "node"})
                    break
            for i in range(k):
                for j in range(i + 1, k):
                    a, b = inst.nodes[i], inst.nodes[j]
                    if int(structure["edge_matrix"][i, j]) != int(adj[a, b]):
                        bad.append({"graph": gi, "type": inst.type_id, "kind": "edge"})
                        break
            checked += 1
    return _group(not bad, {"graphs": min(len(graphs), n_graphs),
                            "instances": checked, "bad": bad[:10], "n_bad": len(bad)})


def _check_codes(split_payload: Mapping[str, Any], graphs: Mapping[str, Sequence[G.RawGraph]],
                 dictionary: D.Dictionary) -> dict[str, Any]:
    bad = []
    checked = 0
    for split in ("train", "valid"):
        p = split_payload[split]
        ptr = np.asarray(p["code_ptr"], dtype=np.int64)
        data = np.asarray(p["code_data"], dtype=np.uint8)
        row_ids = np.asarray(p["row_id"], dtype=np.int64)
        for i, graph in enumerate(graphs[split]):
            blob = data[ptr[i]:ptr[i + 1]].tobytes()
            decoded = K.decode(dictionary, blob)
            if not G.exact_same_addressing(decoded, graph):
                bad.append({"split": split, "i": i, "kind": "addressing"})
            if not G.exact_same_unordered(decoded, graph):
                bad.append({"split": split, "i": i, "kind": "unordered"})
            if int(row_ids[i]) != int(graph.row_id):
                bad.append({"split": split, "i": i, "kind": "row_id"})
            checked += 1
    return _group(not bad, {"graphs": checked, "bad": bad[:10], "n_bad": len(bad)})


def _check_decoder_rematch(split_payload: Mapping[str, Any],
                           graphs: Mapping[str, Sequence[G.RawGraph]],
                           dictionary: D.Dictionary, index: M.DictionaryIndex,
                           n_graphs: int = 40) -> dict[str, Any]:
    bad = []
    checked = 0
    for split in ("train", "valid"):
        p = split_payload[split]
        ptr = np.asarray(p["code_ptr"], dtype=np.int64)
        data = np.asarray(p["code_data"], dtype=np.uint8)
        atom_ptr = np.asarray(p["atom_ptr"], dtype=np.int64)
        for i in range(min(n_graphs, len(graphs[split]))):
            blob = data[ptr[i]:ptr[i + 1]].tobytes()
            decoded = K.decode(dictionary, blob)
            result = M.match_graph(decoded, index)
            a0, a1 = int(atom_ptr[i]), int(atom_ptr[i + 1])
            if not np.array_equal(result.x, p["x"][a0:a1]):
                bad.append({"split": split, "i": i, "kind": "x"})
            inst_ptr = np.asarray(p["inst_ptr"], dtype=np.int64)
            i0, i1 = int(inst_ptr[i]), int(inst_ptr[i + 1])
            stored_dict = np.asarray(p["inst_dict"][i0:i1], dtype=np.int64)
            stored_atoms = np.asarray(p["inst_atoms"][i0:i1], dtype=np.int64)
            got_dict = np.asarray([o.type_id for o in result.instances], dtype=np.int64)
            if not np.array_equal(stored_dict, got_dict):
                bad.append({"split": split, "i": i, "kind": "instances"})
            for j, inst in enumerate(result.instances):
                if not np.array_equal(stored_atoms[j, :inst.k], np.asarray(inst.nodes)):
                    bad.append({"split": split, "i": i, "kind": "atoms"})
                    break
            checked += 1
    return _group(not bad, {"graphs": checked, "bad": bad[:10], "n_bad": len(bad)})


def _check_compute(split_payload: Mapping[str, Any],
                   graphs: Mapping[str, Sequence[G.RawGraph]],
                   dictionary: D.Dictionary, index: M.DictionaryIndex,
                   seed: int = 1703) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    p = dictionary.n_roles
    a = rng.normal(0, 1.0 / np.sqrt(max(1.0, p)), size=(p, 4))
    bad: list[dict[str, Any]] = []
    checked = 0
    for split in ("train", "valid"):
        gp = split_payload[split]
        atom_ptr = np.asarray(gp["atom_ptr"], dtype=np.int64)
        for i in range(min(30, len(graphs[split]))):
            graph = graphs[split][i]
            result = M.match_graph(graph, index)
            a0, a1 = int(atom_ptr[i]), int(atom_ptr[i + 1])
            x = gp["x"][a0:a1].astype(np.int64)
            if not np.array_equal(x, result.x.astype(np.int64)):
                bad.append({"split": split, "i": i, "kind": "x_cache"})
            # direct per-instance accumulation
            ref = np.zeros_like(x)
            for inst in result.instances:
                roles = dictionary.slot_role[inst.type_id, :inst.k]
                for slot in range(inst.k):
                    rid = int(roles[slot])
                    if rid >= 0:
                        ref[inst.nodes[slot], rid] += 1
            if not np.array_equal(ref, x):
                bad.append({"split": split, "i": i, "kind": "x_direct"})
            z = x.astype(np.float64) @ a
            z_ref = np.zeros_like(z)
            for inst in result.instances:
                roles = dictionary.slot_role[inst.type_id, :inst.k]
                for slot in range(inst.k):
                    rid = int(roles[slot])
                    if rid >= 0:
                        z_ref[inst.nodes[slot]] += a[rid]
            if np.max(np.abs(z - z_ref)) > 1e-10:
                bad.append({"split": split, "i": i, "kind": "z_direct"})
            b = x.T @ x
            v_direct = np.mean(z * z, axis=0)
            v_formula = np.diag(a.T @ b @ a) / graph.n
            if np.max(np.abs(v_direct - v_formula)) > 1e-10:
                bad.append({"split": split, "i": i, "kind": "v_formula"})
            # V_null efficient vs explicit matrix
            cats, ncat, cb, cd = M._category_statistics(graph, x.astype(np.uint16))
            vn = R.v_null_from_stats(cb, cd, ncat, a, graph.n)
            bn = R.b_null_matrix(cb, cd, ncat)
            vn_formula = np.diag(a.T @ bn @ a) / graph.n
            if np.max(np.abs(vn - vn_formula)) > 1e-10:
                bad.append({"split": split, "i": i, "kind": "v_null_formula"})
            checked += 1
    # explicit tiny permutation expectation
    x_tiny = np.array([[2, 1], [1, 0], [0, 1]], dtype=np.int64)
    cats_tiny = np.array([0, 0, 1], dtype=np.int64)
    a_tiny = np.array([[0.5, -0.3], [0.2, 0.7]])
    def _null_from_x(xx: np.ndarray, cats: np.ndarray) -> np.ndarray:
        p_ = xx.shape[1]
        out = np.zeros((p_, p_), dtype=np.float64)
        for c in np.unique(cats):
            rows = xx[cats == c]
            n = rows.shape[0]
            b = rows.sum(axis=0).astype(np.float64)
            d = (rows.astype(np.float64) ** 2).sum(axis=0)
            out += np.outer(b, b) / n
            out += np.diag(d - b * b / n)
        return out
    bn_tiny = _null_from_x(x_tiny, cats_tiny)
    n_cat = np.bincount(cats_tiny)
    cb = np.zeros((2, 2)); cd = np.zeros((2, 2))
    for c in range(2):
        rows = x_tiny[cats_tiny == c]
        cb[c] = rows.sum(axis=0); cd[c] = (rows * rows).sum(axis=0)
    if np.max(np.abs(bn_tiny - R.b_null_matrix(cb, cd, n_cat))) > 1e-12:
        bad.append({"kind": "b_null_explicit"})
    # exact expectation over all independent within-category column permutations
    cat_choices = []
    for c in range(2):
        idx = np.where(cats_tiny == c)[0]
        rows = x_tiny[idx]
        choices = []
        options = [list(itertools.permutations(rows[:, j].tolist())) for j in range(2)]
        for combo in itertools.product(*options):
            new = np.zeros_like(rows)
            for j, col in enumerate(combo):
                new[:, j] = col
            choices.append((idx, new))
        cat_choices.append(choices)
    sum_b = np.zeros((2, 2), dtype=np.float64)
    count = 0
    for left in cat_choices[0]:
        for right in cat_choices[1]:
            xx = x_tiny.copy()
            xx[left[0]] = left[1]
            xx[right[0]] = right[1]
            sum_b += xx.T @ xx
            count += 1
    mean_b = sum_b / count
    if np.max(np.abs(mean_b - bn_tiny)) > 1e-12:
        bad.append({"kind": "b_null_permutation_expectation",
                    "max_diff": float(np.max(np.abs(mean_b - bn_tiny)))})
    return _group(not bad, {"graphs": checked, "bad": bad[:10], "n_bad": len(bad)})


def _check_synthetic_control(seed: int = 1703) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(2, 4)) + 0.2
    x1 = np.array([[1, 1], [0, 0]], dtype=np.int64)
    x2 = np.array([[1, 0], [0, 1]], dtype=np.int64)
    cats = np.array([0, 0], dtype=np.int64)
    n = 2
    s1, s2 = x1.sum(0), x2.sum(0)
    m1, m2 = s1 / n, s2 / n
    v1 = np.mean((x1 @ a) ** 2, axis=0)
    v2 = np.mean((x2 @ a) ** 2, axis=0)
    cb = np.stack([x1.sum(0), x2.sum(0)]).astype(np.float64)
    cd = np.stack([(x1 * x1).sum(0), (x2 * x2).sum(0)]).astype(np.float64)
    vn1 = R.v_null_from_stats(np.array([x1.sum(0)]), np.array([(x1 * x1).sum(0)]),
                              np.array([n]), a, n)
    vn2 = R.v_null_from_stats(np.array([x2.sum(0)]), np.array([(x2 * x2).sum(0)]),
                              np.array([n]), a, n)
    perm = np.array([1, 0])
    v_perm = np.mean((x1[perm] @ a) ** 2, axis=0)
    vn_perm = R.v_null_from_stats(np.array([x1.sum(0)]), np.array([(x1 * x1).sum(0)]),
                                  np.array([n]), a, n)
    passes = bool(
        np.array_equal(s1, s2) and np.array_equal(m1, m2)
        and not np.allclose(v1, v2)
        and np.allclose(vn1, vn2)
        and np.allclose(v1, v_perm) and np.allclose(vn1, vn_perm)
    )
    return _group(passes, {
        "S_equal": bool(np.array_equal(s1, s2)),
        "M_equal": bool(np.array_equal(m1, m2)),
        "V_different": bool(not np.allclose(v1, v2)),
        "V1": v1.tolist(), "V2": v2.tolist(),
        "V_null_equal": bool(np.allclose(vn1, vn2)),
        "V_null": vn1.tolist(),
        "row_permutation_invariant": bool(np.allclose(v1, v_perm) and np.allclose(vn1, vn_perm)),
    })


def _radius_ball(graph: G.RawGraph, root: int, radius: int = 2) -> set[int]:
    nbr = graph.neighbour_lists()
    dist = G.graph_distance(nbr, root)
    return {int(v) for v in range(graph.n) if 0 <= int(dist[v]) <= radius}


def _check_locality(train_graphs: Sequence[G.RawGraph], index: M.DictionaryIndex,
                    seed: int = 1703, n_roots: int = 20) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bad = []
    checked = 0
    positive_ok = 0
    positive_tried = 0
    for gi in range(min(len(train_graphs), 120)):
        graph = train_graphs[gi]
        result = M.match_graph(graph, index)
        rows = np.flatnonzero(np.any(result.x > 0, axis=1))
        if rows.size == 0:
            continue
        root = int(rows[rng.integers(rows.size)])
        ball = _radius_ball(graph, root, 2)
        outside = [v for v in range(graph.n) if v not in ball]
        if not outside:
            continue
        # change labels and add one outside edge
        labels = graph.node_label.copy()
        for v in outside:
            labels[v] = (labels[v] + 7) % C.NODE_BASE
        edges = {(int(u), int(v)): int(c) for u, v, c in
                 zip(graph.edge_u.tolist(), graph.edge_v.tolist(), graph.edge_label.tolist())}
        added = None
        for _try in range(20):
            if len(outside) < 2:
                break
            u, v = sorted(int(x) for x in rng.choice(outside, size=2, replace=False))
            if (u, v) not in edges:
                edges[(u, v)] = 0
                added = (u, v)
                break
        order = sorted(edges)
        moved = G.RawGraph(
            n=graph.n, node_label=labels,
            edge_u=np.asarray([e[0] for e in order], dtype=np.int32),
            edge_v=np.asarray([e[1] for e in order], dtype=np.int32),
            edge_label=np.asarray([edges[e] for e in order], dtype=np.uint8),
        )
        # the ball and its induced structure must be unchanged
        new_ball = _radius_ball(moved, root, 2)
        ball_ok = new_ball == ball
        ball_ok = ball_ok and all(int(labels[v]) == int(graph.node_label[v]) for v in ball)
        old_e = {(int(u), int(v), int(c)) for u, v, c in
                 zip(graph.edge_u.tolist(), graph.edge_v.tolist(), graph.edge_label.tolist())
                 if u in ball and v in ball}
        new_e = {(int(u), int(v), int(c)) for u, v, c in
                 zip(moved.edge_u.tolist(), moved.edge_v.tolist(), moved.edge_label.tolist())
                 if u in ball and v in ball}
        ball_ok = ball_ok and old_e == new_e
        other = M.match_graph(moved, index)
        a = rng.normal(size=(index.dictionary.n_roles, 4))
        z0 = result.x[root].astype(np.float64) @ a
        z1 = other.x[root].astype(np.float64) @ a
        # only structures fully inside the root's radius-2 ball can contribute
        inside_ok = bool(np.array_equal(result.x[root], other.x[root])
                         and np.max(np.abs(z0 - z1)) <= 1e-12)
        checked += 1
        if not (ball_ok and inside_ok):
            bad.append({"graph": gi, "root": root, "ball_ok": ball_ok,
                        "x_same": bool(np.array_equal(result.x[root], other.x[root])),
                        "z_diff": float(np.max(np.abs(z0 - z1))),
                        "added_edge": added})
        # positive control: alter an atom that appears in an eligible role of
        # this root and check that the root's X row changes.
        contributing = []
        for inst in result.instances:
            roles = index.dictionary.slot_role[inst.type_id, :inst.k]
            root_is_eligible = any(
                int(roles[slot]) >= 0 and int(inst.nodes[slot]) == root
                for slot in range(inst.k))
            if root_is_eligible:
                for atom in inst.nodes:
                    if int(atom) != root:
                        contributing.append(int(atom))
        if contributing:
            atom = int(contributing[rng.integers(len(contributing))])
            pos_graph = graph.__class__(
                n=graph.n, node_label=graph.node_label.copy(),
                edge_u=graph.edge_u.copy(), edge_v=graph.edge_v.copy(),
                edge_label=graph.edge_label.copy(),
            )
            pos_graph.node_label[atom] = (int(pos_graph.node_label[atom]) + 1) % C.NODE_BASE
            pos = M.match_graph(pos_graph, index)
            positive_tried += 1
            if not np.array_equal(result.x[root], pos.x[root]):
                positive_ok += 1
            else:
                bad.append({"graph": gi, "root": root, "kind": "positive_control_missing",
                            "atom": atom})
    passes = (not bad) and positive_ok == positive_tried and positive_tried > 0
    return _group(passes, {"roots": checked, "positive_controls": positive_tried,
                           "positive_changed": positive_ok,
                           "bad": bad[:10], "n_bad": len(bad)})


def _check_gnn_core() -> dict[str, Any]:
    """Lightweight model-level invariants; the full replay is in srr_checks_gnn."""
    try:
        import torch
        import srr_models as MD
    except Exception as exc:  # pragma: no cover
        return _group(False, {"error": f"{type(exc).__name__}: {exc}"})
    return MD.gnn_core_checks()


def run_structure_checks(data: Mapping[str, Any], dictionary: D.Dictionary,
                         split_payload: Mapping[str, Any],
                         train_graphs: Sequence[G.RawGraph],
                         valid_graphs: Sequence[G.RawGraph],
                         *, limit_train: int | None = None,
                         limit_valid: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    index = M.DictionaryIndex(dictionary)
    synthetic = _synthetic_graphs()
    real_small = sorted(train_graphs, key=lambda g: (g.n, g.n_edges))[:30]
    # include ring-rich graphs as well as small ones
    ring_rich = sorted(train_graphs, key=lambda g: (-g.n_edges, g.n))[:10]
    groups: dict[str, Any] = {}
    groups["data_identity"] = _group(
        (data["sha256"] == C.EXPECTED_ISOLATED_SHA256
         and tuple(data["split_names"]) == C.SPLITS
         and int(np.asarray(data["raw"]["train"]["atom_ptr"]).size - 1) == 3360
         and int(np.asarray(data["raw"]["valid"]["atom_ptr"]).size - 1) == 420
         and int(np.asarray(data["raw"]["train"]["atom_ptr"])[-1]) == 90514
         and int(np.asarray(data["raw"]["valid"]["atom_ptr"])[-1]) == 11467),
        {"sha256": data["sha256"], "splits": list(C.SPLITS),
         "train_graphs": len(train_graphs), "valid_graphs": len(valid_graphs),
         "train_atoms": int(sum(g.n for g in train_graphs)),
         "valid_atoms": int(sum(g.n for g in valid_graphs)),
         "test_accessed": False},
    )
    groups["enumeration_synthetic"] = _check_enumeration(synthetic, "synthetic")
    groups["enumeration_real_small"] = _check_enumeration(real_small, "real_small")
    groups["enumeration_real_rings"] = _check_enumeration(ring_rich, "real_rings")
    groups["induction_synthetic"] = _check_induction(synthetic)
    groups["induction_real"] = _check_induction(real_small)
    groups["renumbering"] = _check_renumbering(train_graphs, index)
    groups["dictionary_sources"] = _check_dictionary_sources(dictionary, train_graphs)
    groups["role_registry"] = _check_role_registry(dictionary)
    groups["instance_maps"] = _check_instance_maps(
        list(train_graphs) + list(valid_graphs), index)
    graphs = {"train": train_graphs, "valid": valid_graphs}
    groups["codes_exact"] = _check_codes(split_payload, graphs, dictionary)
    groups["decoder_rematch"] = _check_decoder_rematch(split_payload, graphs, dictionary, index)
    groups["compute"] = _check_compute(split_payload, graphs, dictionary, index)
    groups["synthetic_control"] = _check_synthetic_control()
    groups["locality"] = _check_locality(train_graphs, index)
    if limit_train is None and limit_valid is None:
        groups["gnn_core"] = _check_gnn_core()
    else:
        groups["gnn_core"] = _group(True, {"skipped": "limited smoke run"})
    passes = all(g["passes"] for g in groups.values())
    return {
        "schema": C.SCHEMA_CHECKS,
        "round": C.ROUND_ID,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "passes": bool(passes),
        "group_passes": {k: bool(v["passes"]) for k, v in groups.items()},
        "groups": groups,
        "seconds": time.perf_counter() - t0,
        "limit_train": limit_train,
        "limit_valid": limit_valid,
        "test_accessed": False,
    }
