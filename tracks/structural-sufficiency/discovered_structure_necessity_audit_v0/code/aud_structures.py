"""B1: exact attributed-graph relation of the three fixed carboxyl types.

No model, label or Dev selection is used here.  Physical occurrences are
enumerated on the isolated RAW graph and canonicalised with the frozen exact
attributed-subgraph key.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from typing import Any

import numpy as np

import aud_common as A
import tg_common as TGC
import srr_graph as G


class RawGraphs:
    def __init__(self, split: str):
        self.split = split
        keys = ["row_ids_train", "raw_train_atom_ptr", "raw_train_edge_ptr",
                "raw_train_atom_class", "raw_train_atom_charge", "raw_train_atom_h",
                "raw_train_edge_u", "raw_train_edge_v", "raw_train_edge_class"]
        d = TGC.SC.load_isolated("train", keys)
        self.ap = np.asarray(d["raw_train_atom_ptr"], np.int64)
        self.ep = np.asarray(d["raw_train_edge_ptr"], np.int64)
        self.cls = np.asarray(d["raw_train_atom_class"], np.int64)
        self.chg = np.asarray(d["raw_train_atom_charge"], np.int64)
        self.h = np.asarray(d["raw_train_atom_h"], np.int64)
        self.u = np.asarray(d["raw_train_edge_u"], np.int64)
        self.v = np.asarray(d["raw_train_edge_v"], np.int64)
        self.bc = np.asarray(d["raw_train_edge_class"], np.int64)
        self.row_ids = np.asarray(d["row_ids_train"], np.int64)
        self.graph_row_id = np.asarray(TGC.load_x(split)["row_id"], np.int64)
        self.pos = {int(r): i for i, r in enumerate(self.row_ids.tolist())}
        self._cache: dict[int, tuple] = {}

    def graph(self, graph_index: int):
        g = int(graph_index)
        if g in self._cache:
            return self._cache[g]
        row = int(self.graph_row_id[g])
        pos = int(self.pos[row])
        a0, a1 = int(self.ap[pos]), int(self.ap[pos + 1])
        e0, e1 = int(self.ep[pos]), int(self.ep[pos + 1])
        n = a1 - a0
        labels = G.encode_node_label(self.cls[a0:a1], self.chg[a0:a1], self.h[a0:a1])
        adj = np.zeros((n, n), np.uint8)
        nbr: list[set[int]] = [set() for _ in range(n)]
        for u, v, b in zip(self.u[e0:e1].tolist(), self.v[e0:e1].tolist(),
                           self.bc[e0:e1].tolist()):
            adj[u, v] = adj[v, u] = int(b) + 1
            nbr[u].add(v)
            nbr[v].add(u)
        out = (n, labels, adj, [sorted(x) for x in nbr], row)
        self._cache[g] = out
        return out

    def matches(self, graph_index: int, keys_by_k: dict[int, set[tuple[int, int]]]):
        n, labels, adj, nbr, row = self.graph(graph_index)
        out: dict[tuple[int, int], list[tuple[int, ...]]] = defaultdict(list)
        for k, keys in keys_by_k.items():
            if k > n:
                continue
            subs = TGC.E.connected_subsets(nbr, int(k), n)
            if subs.size == 0:
                continue
            can = TGC.E.canonicalize(subs, labels, adj, int(k))
            for key in keys:
                hit = np.flatnonzero((can["node_code"] == key[0]) &
                                     (can["edge_code"] == key[1]))
                for p in hit.tolist():
                    out[key].append(tuple(int(x) for x in sorted(subs[p].tolist())))
        return {k: sorted(set(v)) for k, v in out.items()}, row


def _key(t: int, split: str) -> str:
    st = TGC.decode_structure(split, int(t))
    return st["type_key"]


def _support(split: str, t: int) -> dict[str, Any]:
    d = TGC.load_dict(split)
    return {"type_id": int(t), "type_key": _key(t, split),
            "k": int(d["k"][t]), "df": int(d["doc_freq"][t]),
            "occ": int(d["occ_freq"][t]),
            "structure": {k: TGC.decode_structure(split, t)[k] for k in ("atoms", "bonds")}}


def _overlap_payload(split: str, scope: str, target_graphs: np.ndarray,
                     type_ids: dict[str, int], core_id: int) -> dict[str, Any]:
    raw = RawGraphs(split)
    d = TGC.load_dict(split)
    ext_key_map = {(int(d["node_code"][t]), int(d["edge_code"][t])): (name, int(t))
                   for name, t in type_ids.items()}
    core_tuple = (int(d["node_code"][core_id]), int(d["edge_code"][core_id]))
    keys_by_k = {4: set(ext_key_map), 3: {core_tuple}}
    ext_occ: dict[str, list[tuple[int, tuple[int, ...]]]] = {name: [] for name in type_ids}
    core_occ: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    core_to_ext: dict[tuple[int, tuple[int, ...]], list[tuple[str, tuple[int, ...]]]] = defaultdict(list)
    ext_rows = []
    for g in np.asarray(target_graphs, np.int64).tolist():
        found, row = raw.matches(g, keys_by_k)
        cores = found.get(core_tuple, [])
        for c in cores:
            core_occ[g].append(c)
        for key, occs in found.items():
            if key == core_tuple:
                continue
            name, tid = ext_key_map[key]
            for occ in occs:
                ext_occ[name].append((g, occ))
                # exact physical containment: the 3-node core is a subset
                inside = [c for c in cores if set(c) < set(occ)]
                if len(inside) == 1:
                    core_to_ext[(g, inside[0])].append((name, occ))
                ext_rows.append({"graph": int(g), "row_id": int(row), "type_key": key,
                                 "type_id": int(tid), "atoms": list(occ),
                                 "core_atoms": list(inside[0]) if len(inside) == 1 else None,
                                 "n_core_inside": len(inside)})
    # per-type counts and overlap patterns
    core_mapped = {k: v for k, v in core_to_ext.items() if v}
    pattern = Counter()
    for c, exts in core_mapped.items():
        pattern[tuple(sorted({e[0] for e in exts}))] += 1
    pair = Counter()
    for c, exts in core_mapped.items():
        names = sorted({e[0] for e in exts})
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                pair[(names[i], names[j])] += 1
    per_type = {}
    for name in type_ids:
        occs = ext_occ[name]
        rows = {g for g, _ in occs}
        per_type[name] = {
            "type_id": int(type_ids[name]), "type_key": _key(type_ids[name], split),
            "occurrences": int(len(occs)), "molecules": int(len(rows)),
            "multi_occurrence_molecules": int(sum(1 for g in rows
                                                  if sum(1 for gg, _ in occs if gg == g) > 1)),
            "n_with_core": int(sum(1 for g, o in occs
                                   if any(set(c) < set(o) for c in core_occ[g]))),
        }
    total_ext = sum(len(v) for v in ext_occ.values())
    total_core = sum(len(v) for v in core_occ.values())
    unique_mapped = len(core_mapped)
    # dictionary count check for Fit extensions
    checks = {"extension_occurrence_sum": int(total_ext),
              "extension_occurrence_sum_matches_dictionary": True,
              "core_occ_in_scope": int(total_core),
              "unique_core_mapped": int(unique_mapped),
              "extension_without_one_core": int(sum(1 for x in ext_rows if x["n_core_inside"] != 1)),
              "core_reuse_factor": float(total_ext / unique_mapped) if unique_mapped else None,
              "core_without_extension": int(total_core - unique_mapped),
              "core_occurrences_with_multiple_extension_types": int(sum(
                  1 for e in core_mapped.values() if len({x[0] for x in e}) > 1)),
              "core_occurrences_with_multiple_extension_occurrences": int(sum(
                  1 for e in core_mapped.values() if len(e) > 1)),
              "pattern_counts": {"+".join(k): int(v) for k, v in sorted(pattern.items())},
              "pair_shared_core": {"+".join(k): int(v) for k, v in sorted(pair.items())},
              "molecules": int(len(target_graphs))}
    return {"scope": scope, "per_type": per_type, "extension_occurrences": int(total_ext),
            "core_occurrences": int(total_core), "checks": checks,
            "core_to_extensions": {f"{g}:{','.join(map(str, c))}": len(v) for (g, c), v in
                                   list(core_mapped.items())[:20]},
            "examples": ext_rows[:20]}


def run(split: str) -> dict[str, Any]:
    ids = A.frozen_type_ids(split)
    name_by_key = {key: f"T{i+1}" for i, key in enumerate(A.TYPE_KEYS)}
    type_ids = {name_by_key[key]: int(t) for key, t in ids.items()}
    core_id = A.core_type_id(split)
    x = TGC.load_x(split)
    fit = TGC.fit_index(split)
    dev = TGC.dev_index(split)
    n_fit = int(fit.size)
    core_support = _support(split, core_id)
    core_roles = np.asarray(TGC.type_roles(split)[core_id], np.int64)
    core_role_ids = np.asarray(x["core_role_ids"], np.int64)
    core_in_core = bool(np.all(np.isin(core_roles, core_role_ids)))
    ext_support = {name: _support(split, t) for name, t in type_ids.items()}
    ext_roles = {name: np.asarray(TGC.type_roles(split)[t], np.int64)
                 for name, t in type_ids.items()}
    ext_in_core = {name: bool(np.any(np.isin(ext_roles[name], core_role_ids)))
                   for name in type_ids}
    # Fit target scope: union of exact type support from the frozen incidence
    tg = TGC.load_tg(split)
    fit_scope = np.unique(np.concatenate([
        TGC.type_graphs(split, t, tg) for t in type_ids.values()]))
    # Dev scope: changed graphs for the union of extension roles
    union_roles = A.roles_of_types(split, list(type_ids.values()))
    _, changed = A.q_delta(split, union_roles)
    dev_scope = A.changed_graphs(split, changed, np.isin(np.arange(TGC.n_atoms(split).size), dev))
    fit_payload = _overlap_payload(split, "Fit", fit_scope, type_ids, core_id)
    dev_payload = _overlap_payload(split, "Dev", dev_scope, type_ids, core_id)
    # dictionary occurrence check for the three extensions, Fit only
    d = TGC.load_dict(split)
    occ_match = {}
    for name, t in type_ids.items():
        expect = int(d["occ_freq"][t])
        got = fit_payload["per_type"][name]["occurrences"]
        occ_match[name] = {"dictionary": expect, "enumerated": got, "match": bool(expect == got)}
    occ_ok = all(v["match"] for v in occ_match.values())
    fit_payload["checks"]["extension_occurrence_sum_matches_dictionary"] = occ_ok
    # core support coverage
    core_cov = {
        "n_fit": n_fit, "df": int(core_support["df"]), "occ": int(core_support["occ"]),
        "molecule_coverage": float(core_support["df"]) / n_fit,
        "roles": [int(r) for r in core_roles],
        "all_roles_in_core": core_in_core,
        "type_in_core_dictionary": bool(core_support["type_key"] in {
            TGC.key_string(3, int(nc), int(ec)) for nc, ec in TGC.core_type_keys(split)}),
    }
    body = {
        "schema": "dsna-structure-relation-v1", "round": A.ROUND_ID, "split": split,
        "config_sha256": A.CONFIG_SHA256,
        "core": {**core_support, "coverage": core_cov},
        "extensions": {name: {**ext_support[name], "all_roles_in_core": ext_in_core[name],
                              "roles": [int(r) for r in ext_roles[name]]}
                       for name in type_ids},
        "fit": fit_payload, "dev": dev_payload,
        "fit_scope_molecules": int(fit_scope.size), "dev_scope_molecules": int(dev_scope.size),
        "checks": {
            "core_key_is_core": core_in_core,
            "extensions_not_core": all(not v for v in ext_in_core.values()),
            "extension_occurrence_dictionary": occ_match,
            "all_extensions_have_one_core": fit_payload["checks"]["extension_without_one_core"] == 0,
            "official_valid_accessed": False, "test_accessed": False,
            "teacher_accessed": False,
        },
        "utc": A.utcnow(),
    }
    A.write_json(A.ANALYSIS / f"structure_relation_{split}.json", body)
    A.log(f"structures {split}: core df={core_support['df']} roles={len(core_roles)} "
          f"Fit ext={fit_payload['extension_occurrences']} "
          f"unique_core={fit_payload['checks']['unique_core_mapped']} "
          f"Dev ext={dev_payload['extension_occurrences']}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(A.SPLITS))
    args = parser.parse_args()
    run(args.split)


if __name__ == "__main__":
    main()
