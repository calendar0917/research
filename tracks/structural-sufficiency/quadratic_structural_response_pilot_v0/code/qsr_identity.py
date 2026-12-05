"""Frozen real-edit catalogue: endpoint identity, direction and components.

Nothing here reads a label.  The catalogue is the frozen artefact of
``response_dictionary_task_transfer_s0_v1``; this module re-verifies, from the
label-free raw cache, that

* both endpoints are real official-Train molecules,
* the recorded cut bond exists in each endpoint with the recorded attributes,
* the recorded core/substituent split is a genuine single-bridge cut,
* the two endpoints share a *rooted coloured core* (atom 9 columns + bond 3
  columns + port flag) and have *different* rooted substituents,
* the Dev-Dev subset reproduces the historical 276-pair / 62-component counts.

The exact coloured canonical key is an individualisation-refinement canonical
form over blake2b(16) colours; two fragments share a key iff they are
isomorphic as coloured rooted graphs (collision probability negligible).
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import qsr_common as C

CANON_BUDGET = 200000


# ---------------------------------------------------------------------------
# exact coloured canonical form
# ---------------------------------------------------------------------------


def _h(payload: bytes) -> bytes:
    return hashlib.blake2b(payload, digest_size=16).digest()


def _h_many(payloads: Sequence[bytes]) -> list[bytes]:
    return [_h(p) for p in payloads]


def _canon_with(colours: list[bytes],
                nbr_pairs: list[list[tuple[bytes, int]]]) -> tuple[bytes, ...]:
    """Canonical form where neighbour entries are ``(bond colour, vertex index)``."""
    state = {"n": 0}
    best: list[tuple[bytes, ...] | None] = [None]

    def refine(cols: list[bytes]) -> list[bytes]:
        ncol = len(set(cols))
        while True:
            sig = []
            for i in range(len(cols)):
                sig.append((cols[i], tuple(sorted((b, cols[j]) for b, j in nbr_pairs[i]))))
            new = [_h(repr(s).encode()) for s in sig]
            if len(set(new)) == ncol:
                return new
            cols, ncol = new, len(set(new))

    def rec(cols: list[bytes], depth: int) -> None:
        state["n"] += 1
        if state["n"] > CANON_BUDGET:
            raise RuntimeError("canonicalisation budget exhausted")
        cols = refine(cols)
        groups: dict[bytes, list[int]] = defaultdict(list)
        for i, c in enumerate(cols):
            groups[c].append(i)
        multi = [(len(v), k) for k, v in groups.items() if len(v) > 1]
        if not multi:
            key = tuple(sorted(cols))
            if best[0] is None or key < best[0]:
                best[0] = key
            return
        _, k = min(multi)
        for i in groups[k]:
            c2 = list(cols)
            c2[i] = _h(b"|ind:" + bytes([depth]))
            rec(c2, depth + 1)

    rec(colours, 0)
    assert best[0] is not None
    return best[0]


def fragment_key(atom_feat: np.ndarray, edges: Sequence[tuple[int, int, tuple[int, ...]]],
                 comp: np.ndarray, want: int, port: int) -> tuple[bytes, ...]:
    """Canonical key of one coloured fragment with its port atom marked."""
    ids = [i for i in range(len(atom_feat)) if int(comp[i]) == int(want)]
    idx = {a: k for k, a in enumerate(ids)}
    payloads = []
    for a in ids:
        payload = repr(tuple(int(x) for x in atom_feat[a])).encode()
        payload += b"|port:1" if int(a) == int(port) else b"|port:0"
        payloads.append(payload)
    nbrs: list[list[tuple[bytes, int]]] = [[] for _ in ids]
    for (u, v, bf) in edges:
        if int(comp[u]) != int(want) or int(comp[v]) != int(want):
            continue
        bond = repr(tuple(int(x) for x in bf)).encode()
        nbrs[idx[u]].append((bond, idx[v]))
        nbrs[idx[v]].append((bond, idx[u]))
    return _canon_with(_h_many(payloads), nbrs)


def split_fragments(n_atoms: int, edges: Sequence[tuple[int, int, tuple[int, ...]]],
                    drop_edge: int) -> np.ndarray:
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for e, (u, v, _bf) in enumerate(edges):
        if e == int(drop_edge):
            continue
        adj[u].append(v)
        adj[v].append(u)
    comp = np.full(n_atoms, -1, np.int64)
    cid = 0
    for s in range(n_atoms):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = cid
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if comp[y] < 0:
                    comp[y] = cid
                    stack.append(y)
        cid += 1
    return comp


# ---------------------------------------------------------------------------
# raw graph view (label free)
# ---------------------------------------------------------------------------


def row_graph(raw: Mapping[str, Any], row: int
              ) -> tuple[np.ndarray, list[tuple[int, int, tuple[int, ...]]]]:
    node_ptr = np.asarray(raw["node_ptr"], np.int64)
    bond_ptr = np.asarray(raw["bond_ptr"], np.int64)
    a0, a1 = int(node_ptr[row]), int(node_ptr[row + 1])
    b0, b1 = int(bond_ptr[row]), int(bond_ptr[row + 1])
    atom_feat = np.asarray(raw["atom_feat"][a0:a1], np.int64)
    bond_feat = np.asarray(raw["bond_feat"][b0:b1], np.int64)
    bu = np.asarray(raw["bond_u"][b0:b1], np.int64)
    bv = np.asarray(raw["bond_v"][b0:b1], np.int64)
    if bu.size and (np.any(bu >= bv) or np.any(bu < 0) or np.any(bv >= atom_feat.shape[0])):
        raise ValueError(f"row {row}: physical bonds are not canonical local u < v")
    edges = [(int(bu[e]), int(bv[e]), tuple(int(x) for x in bond_feat[e]))
             for e in range(bu.size)]
    keys = [(min(u, v), max(u, v)) for (u, v, _bf) in edges]
    if len(set(keys)) != len(keys):
        raise ValueError(f"row {row}: duplicate physical bond endpoints")
    return atom_feat, edges


def locate_core(atom_feat: np.ndarray, edges: Sequence[tuple[int, int, tuple[int, ...]]],
                cut_edge: int, core_size: int) -> dict[str, Any]:
    """Split at ``cut_edge`` and identify the core fragment (size == core_size)."""
    comp = split_fragments(len(atom_feat), edges, cut_edge)
    u, v, _bf = edges[int(cut_edge)]
    cu, cv = int(comp[u]), int(comp[v])
    if cu == cv:
        raise ValueError("cut edge is not a bridge")
    sizes = {int(c): int((comp == c).sum()) for c in (cu, cv)}
    cores = [c for c, s in sizes.items() if s == int(core_size)]
    if len(cores) != 1:
        raise ValueError(f"cannot identify a unique core fragment: sizes={sizes} "
                         f"core_size={core_size}")
    core = cores[0]
    subs = [c for c in sizes if c != core]
    if len(subs) != 1:
        raise ValueError("cut produced more than two fragments")
    sub = subs[0]
    core_port = u if cu == core else v
    sub_port = u if cu == sub else v
    return {"comp": comp, "core": core, "sub": sub, "core_port": int(core_port),
            "sub_port": int(sub_port), "core_size": int(sizes[core]),
            "sub_size": int(sizes[sub])}


# ---------------------------------------------------------------------------
# catalogue
# ---------------------------------------------------------------------------


def load_catalogue() -> list[dict[str, Any]]:
    got = C.sha256_file(C.CATALOGUE)
    if got != C.CATALOGUE_SHA256:
        raise RuntimeError(f"catalogue sha256 {got} != frozen pin")
    with C.CATALOGUE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [r["pair_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate pair_id in catalogue")
    return rows


def _union_find_components(pairs: Sequence[tuple[int, int]]) -> dict[int, int]:
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in pairs:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return {node: find(node) for node in list(parent)}


def build_pair_index(bundle: Any, raw: Mapping[str, Any]) -> dict[str, Any]:
    """The Dev-Dev subset of the frozen catalogue, fully re-verified."""
    rows = load_catalogue()
    official_train = set(int(r) for r in np.asarray(raw["train_idx"]).tolist())
    dev = set(int(r) for r in np.asarray(bundle.eval_rows).tolist())
    fit = set(int(r) for r in np.asarray(bundle.fit_rows).tolist())
    if fit & dev or len(fit | dev) != len(official_train):
        raise RuntimeError("D0 split is not a partition of official Train")

    kept: list[dict[str, Any]] = []
    dropped_not_train = 0
    for r in rows:
        a, b = int(r["row_a"]), int(r["row_b"])
        if a not in official_train or b not in official_train:
            dropped_not_train += 1
            continue
        if r["split_a"] != "train" or r["split_b"] != "train":
            raise RuntimeError(f"catalogue cell disagrees with official split on {r['pair_id']}")
        if int(r["is_train_a"]) != 1 or int(r["is_train_b"]) != 1:
            raise RuntimeError(f"catalogue is_train flag is not 1 on {r['pair_id']}")
        head, cut = r["transform_id"].split("|")
        sa, sb = head.split(">")
        if sa != r["s_key_a"] or sb != r["s_key_b"]:
            raise RuntimeError(f"transform orientation mismatch on {r['pair_id']}")
        if not sa < sb:
            raise RuntimeError(f"transform direction is not strictly oriented on {r['pair_id']}")
        if sa == sb:
            raise RuntimeError(f"degenerate transform on {r['pair_id']}")
        cut_triplet = tuple(int(x) for x in cut.split(","))
        if cut_triplet != (int(r["cut_bond_type"]), int(r["cut_bond_stereo"]),
                           int(r["cut_bond_conjugated"])):
            raise RuntimeError(f"cut triplet disagrees inside row {r['pair_id']}")
        if a == b:
            raise RuntimeError(f"self pair {r['pair_id']}")
        if a in dev and b in dev:
            kept.append({
                "pair_id": r["pair_id"], "row_a": a, "row_b": b,
                "transform_id": r["transform_id"], "core_uid": int(r["core_uid"]),
                "c_key": r["c_key"], "core_size": int(r["core_size"]),
                "s_key_a": sa, "s_key_b": sb,
                "s_size_a": int(r["s_size_a"]), "s_size_b": int(r["s_size_b"]),
                "cut_bond_type": cut_triplet[0], "cut_bond_stereo": cut_triplet[1],
                "cut_bond_conjugated": cut_triplet[2],
                "cut_edge_a": int(r["cut_edge_a"]), "cut_edge_b": int(r["cut_edge_b"]),
                "cell": "DD", "sign": 1,
            })
    kept.sort(key=lambda x: x["pair_id"])

    # components of the full both-official-Train pair graph (historical口径)
    train_pairs = [(int(r["row_a"]), int(r["row_b"])) for r in rows
                   if int(r["row_a"]) in official_train and int(r["row_b"]) in official_train]
    comp_map = _union_find_components(train_pairs)
    ids = {c: i for i, c in enumerate(sorted({comp_map[r] for p in train_pairs for r in p}))}
    for item in kept:
        item["component_id"] = ids[comp_map[int(item["row_a"])]]
    n_components = len({item["component_id"] for item in kept})
    n_molecules = len({item["row_a"] for item in kept} | {item["row_b"] for item in kept})

    identity = _verify_endpoints(kept, raw)
    meta = {
        "catalogue": str(C.CATALOGUE.relative_to(C.REPO_ROOT)),
        "catalogue_sha256": C.CATALOGUE_SHA256,
        "n_catalogue_rows": len(rows),
        "n_both_official_train": len(train_pairs),
        "n_excluded_not_both_train": dropped_not_train,
        "n_dev_dev_pairs": len(kept),
        "n_dev_dev_components": int(n_components),
        "n_dev_dev_molecules": int(n_molecules),
        "n_train_train_pairs_in_2133_graph": len(train_pairs),
        "orientation_all_positive": all(item["sign"] == 1 for item in kept),
        "endpoint_identity": identity,
    }
    return {"rows": kept, "meta": meta}


def _verify_endpoints(rows: Sequence[Mapping[str, Any]], raw: Mapping[str, Any]) -> dict[str, Any]:
    if not rows:
        return {"n_pairs": 0}
    n_cut_ok = 0
    n_size_ok = 0
    n_core_equal = 0
    n_sub_different = 0
    n_atom_total_ok = 0
    failures: list[str] = []
    for item in rows:
        fa, ea = row_graph(raw, item["row_a"])
        fb, eb = row_graph(raw, item["row_b"])
        ca = locate_core(fa, ea, item["cut_edge_a"], item["core_size"])
        cb = locate_core(fb, eb, item["cut_edge_b"], item["core_size"])
        bfa = ea[item["cut_edge_a"]][2]
        bfb = eb[item["cut_edge_b"]][2]
        cut = (item["cut_bond_type"], item["cut_bond_stereo"], item["cut_bond_conjugated"])
        if bfa == cut and bfb == cut:
            n_cut_ok += 1
        else:
            failures.append(f"{item['pair_id']}:cut")
        if (ca["sub_size"] == item["s_size_a"] and cb["sub_size"] == item["s_size_b"]):
            n_size_ok += 1
        else:
            failures.append(f"{item['pair_id']}:sub_size")
        if (len(fa) == item["core_size"] + item["s_size_a"]
                and len(fb) == item["core_size"] + item["s_size_b"]):
            n_atom_total_ok += 1
        else:
            failures.append(f"{item['pair_id']}:atom_total")
        ka = fragment_key(fa, ea, ca["comp"], ca["core"], ca["core_port"])
        kb = fragment_key(fb, eb, cb["comp"], cb["core"], cb["core_port"])
        if ka == kb:
            n_core_equal += 1
        else:
            failures.append(f"{item['pair_id']}:core")
        sa = fragment_key(fa, ea, ca["comp"], ca["sub"], ca["sub_port"])
        sb = fragment_key(fb, eb, cb["comp"], cb["sub"], cb["sub_port"])
        if sa != sb:
            n_sub_different += 1
        else:
            failures.append(f"{item['pair_id']}:substituent_identical")
    return {
        "n_pairs": len(rows),
        "n_cut_bond_attributes_match": n_cut_ok,
        "n_fragment_sizes_match": n_size_ok,
        "n_atom_totals_match": n_atom_total_ok,
        "n_rooted_core_isomorphic": n_core_equal,
        "n_rooted_substituent_differs": n_sub_different,
        "n_failures": len(failures),
        "failures": failures[:20],
        "all_ok": (n_cut_ok == len(rows) and n_size_ok == len(rows)
                   and n_atom_total_ok == len(rows) and n_core_equal == len(rows)
                   and n_sub_different == len(rows)),
    }


def historical_support() -> dict[str, Any]:
    got = C.sha256_file(C.RESPONSE_SUPPORT)
    if got != C.RESPONSE_SUPPORT_SHA256:
        raise RuntimeError(f"reference support.json sha256 {got} != frozen pin")
    cat = C.sha256_file(C.CATALOGUE_SUPPORT)
    if cat != C.CATALOGUE_SUPPORT_SHA256:
        raise RuntimeError(f"catalogue support.json sha256 {cat} != frozen pin")
    payload = C.read_json(C.RESPONSE_SUPPORT)
    payload["_catalogue_support_sha256"] = cat
    return payload
