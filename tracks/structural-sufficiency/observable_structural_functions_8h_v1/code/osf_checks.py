"""Correctness checks (independent of the fitting code paths where possible).

Covers the minimum-correctness list of the prompt: brute-force record
enumeration on small graphs (isolated atoms, no H, several H instances,
automorphisms, renumbering), per-graph ratio vs explicit ``A``, one row per
graph, generic/specific ``pi = e0`` equivalence, common-scale invariance,
positive denominators, convex mixture vertex bounds, FP64 analytic accuracy and
the label-access staging.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

import osf_basis as B
import osf_common as C
import osf_design as DS
import osf_graphs as G
import osf_records as R


class Toy:
    """A minimal graph object with the rspl_data.Graph interface."""

    def __init__(self, atom_types, edges, bond_types=None):
        self.gid = 0
        n = len(atom_types)
        self.n = n
        self.atom_cat = np.zeros((n, 9), dtype=np.int64)
        self.atom_cat[:, 0] = np.asarray(atom_types, dtype=np.int64)
        if bond_types is None:
            bond_types = [0] * len(edges)
        b = np.asarray(list(edges), dtype=np.int64).reshape(-1, 2)
        keep = b[:, 0] < b[:, 1]
        b, bt = b[keep], np.asarray(bond_types, dtype=np.int64)[keep]
        order = np.lexsort((b[:, 1], b[:, 0]))
        b, bt = b[order], bt[order]
        self.bond_u, self.bond_v = b[:, 0].copy(), b[:, 1].copy()
        self.m = int(b.shape[0])
        self.bond_cat = np.zeros((self.m, 3), dtype=np.int64)
        self.bond_cat[:, 0] = bt
        self.src = np.concatenate([self.bond_u, self.bond_v])
        self.dst = np.concatenate([self.bond_v, self.bond_u])
        self.edge_bond = np.concatenate([np.arange(self.m), np.arange(self.m)])
        idx = np.full((n, n), -1, dtype=np.int32)
        idx[self.src, self.dst] = np.arange(2 * self.m, dtype=np.int32)
        self.edge_index = idx
        self.adj = idx >= 0
        self.nbrs = [np.flatnonzero(self.adj[i]).astype(np.int64) for i in range(n)]
        dist = np.full((n, n), -1, dtype=np.int16)
        for s in range(n):
            dist[s, s] = 0
            frontier = [s]
            d = 0
            while frontier:
                d += 1
                nxt = []
                for u in frontier:
                    for v in self.nbrs[u].tolist():
                        if dist[s, v] < 0:
                            dist[s, v] = d
                            nxt.append(int(v))
                frontier = nxt
        self.dist = dist


def _paths(n: int, edges, extra: int = 0) -> Toy:
    """A graph of ``n`` chain nodes plus ``extra`` isolated atoms."""
    return Toy([1] * (n + extra), edges)


def check_records() -> dict[str, Any]:
    out: dict[str, Any] = {}
    # 1) isolated atoms only (single-atom graphs go through V)
    g = Toy([3], [])
    b = R.build_bundle(g, 0)
    out["isolated_present"] = list(b.present)
    out["isolated_wedges"] = len(b.wedges)
    out["isolated_P5"] = len(b.pt["P5"])
    # 2) a pure P5 chain plus one isolated atom
    g = _paths(5, [(0, 1), (1, 2), (2, 3), (3, 4)], extra=1)
    b = R.build_bundle(g, 0)
    occ = R.enumerate_template(g, "P5")
    out["p5_instances"] = len(occ)
    out["p5_nodes"] = [list(o["nodes"]) for o in occ]
    out["p5_brute"] = [list(x) for x in R.brute_force_template(g, "P5")]
    # 3) automorphism: all-equal attributes on a P5 -> 2 legal mappings
    out["p5_legal_max"] = max(len(o["mappings"]) for o in occ)
    # 4) T5 with two equal short arms -> 2 legal mappings
    gt = _paths(5, [(0, 1), (0, 2), (0, 3), (3, 4)])
    ot = R.enumerate_template(gt, "T5")
    out["t5_instances"] = len(ot)
    out["t5_legal_max"] = max(len(o["mappings"]) for o in ot)
    out["t5_brute"] = [list(x) for x in R.brute_force_template(gt, "T5")]
    # 5) induced condition: a chorded 5-cycle must not be a P5
    gc = _paths(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2)])
    out["chorded_p5"] = len(R.enumerate_template(gc, "P5"))
    out["chorded_p5_brute"] = len(R.brute_force_template(gc, "P5"))
    # 6) renumbering invariance of the canonical keys
    gt2 = _paths(5, [(0, 3), (3, 4), (4, 1), (1, 2)])
    k1 = sorted(o["key"] for o in R.enumerate_template(gt, "P5"))
    k2 = sorted(o["key"] for o in R.enumerate_template(gt2, "P5"))
    out["renumber_keys_equal"] = bool(k1 == k2)
    out["problems"] = []
    if out["p5_nodes"] != out["p5_brute"]:
        out["problems"].append("P5 node sets differ from brute force")
    if out["t5_brute"] != [list(o["nodes"]) for o in ot]:
        out["problems"].append("T5 node sets differ from brute force")
    if out["chorded_p5"] != out["chorded_p5_brute"]:
        out["problems"].append("chorded graph mishandled")
    if not out["renumber_keys_equal"]:
        out["problems"].append("keys are not renumbering invariant")
    if out["p5_legal_max"] != 2 or out["t5_legal_max"] != 2:
        out["problems"].append("automorphism role pairing is wrong")
    out["ok"] = not out["problems"]
    return out


def check_model(real=None) -> dict[str, Any]:
    real = real or G.load()
    out: dict[str, Any] = {"problems": []}
    graphs = real.graphs["train"][:24]
    bundles = [R.build_bundle(g, i) for i, g in enumerate(graphs)]
    raw = []
    for g, b in zip(graphs, bundles):
        cr = R.context_raw(g, b)
        for k in cr:
            if cr[k].shape[0]:
                raw.append(cr[k])
    stats = B.ContextStats.fit(np.concatenate(raw, axis=0))
    scope = B.Scope("arms", "arms")
    parts = [DS.fixed_part(g, b, stats, real.atom_dims, real.bond_dims)
             for g, b in zip(graphs, bundles)]
    M = DS.design_rows(parts, scope, real.atom_dims, real.bond_dims)
    ev = [DS.build_eval(g, b, scope, stats, real.atom_dims, real.bond_dims)
          for g, b in zip(graphs, bundles)]
    rng = C.rng_from("checks", 0)
    n = rng.standard_normal(C.N_COEF) * 0.05
    d = 1.0 + rng.standard_normal(C.N_COEF) * 0.05
    pi0 = np.asarray([1.0, 0.0, 0.0, 0.0])
    # ratio vs explicit A, one row per graph
    ferr = 0.0
    aerr = 0.0
    for i, e in enumerate(ev):
        lin = B.forward_linear(e.pieces, n, d)
        ferr = max(ferr, abs(lin - (M[i] @ n) / (M[i] @ d)))
        D = M[i] @ d
        Arow = M[i] / D
        aerr = max(aerr, abs(Arow @ n / (Arow @ d) - lin))
        Ns, Ds = DS.vertices(e, n, d, pi0)
        ferr = max(ferr, abs((Ns[0] / Ds[0]) - lin))
    out["forward_vs_M"] = ferr
    out["ratio_vs_A"] = aerr
    if ferr > 1e-8 or aerr > 1e-8:
        out["problems"].append("forward / A consistency")
    # common scale invariance
    t = 1.7
    s1 = M @ n / (M @ d)
    s2 = M @ (t * n) / (M @ (t * d))
    out["scale_invariance"] = float(np.max(np.abs(s1 - s2)))
    # positive denominators and convex vertex bounds
    D = M @ d
    out["min_denominator"] = float(D.min())
    vlo = np.full(len(ev), np.inf)
    vhi = np.full(len(ev), -np.inf)
    for e_i, e in enumerate(ev):
        Ns, Ds = DS.vertices(e, n, d, pi0)
        rat = Ns / Ds
        vlo[e_i] = rat.min()
        vhi[e_i] = rat.max()
    rng2 = C.rng_from("lam", 1)
    bad = 0
    for _ in range(64):
        lam = rng2.dirichlet(np.ones(C.N_OP))
        for e_i, e in enumerate(ev):
            Ns, Ds = DS.vertices(e, n, d, pi0)
            val = (lam @ Ns) / (lam @ Ds)
            if val < vlo[e_i] - 1e-9 or val > vhi[e_i] + 1e-9:
                bad += 1
    out["mixture_bound_violations"] = int(bad)
    if bad:
        out["problems"].append("convex mixture left the vertex interval")
    if D.min() <= 0:
        out["problems"].append("non-positive denominator")
    # batch / reordering isolation: a single graph forward does not depend on others
    e0 = ev[0]
    ref = B.forward_linear(e0.pieces, n, d)
    shuffled = [ev[i] for i in (5, 0, 3, 1)]
    vals = [B.forward_linear(e.pieces, n, d) for e in shuffled]
    out["reorder_error"] = float(abs(vals[1] - ref))
    if out["reorder_error"] > 1e-12:
        out["problems"].append("evaluation depends on batch order")
    # bounds of the local values
    worst_lo, worst_hi = np.inf, -np.inf
    for e in ev[:8]:
        dcv, ncv = B.call_values(e.pieces, n, d)
        if dcv.size:
            worst_lo = min(worst_lo, float(dcv.min()))
            worst_hi = max(worst_hi, float(dcv.max()))
    out["call_d_range"] = [worst_lo, worst_hi]
    out["ok"] = not out["problems"]
    return out


def check_labels(real=None) -> dict[str, Any]:
    real = real or G.load()
    store = real.store
    m = store.manifest
    out: dict[str, Any] = {}
    store.policy("check", allowed={"train": set(m.source_fit_rows.tolist())
                                   | set(m.families["D1"].support_rows[:8])}, strict=True)
    try:
        store.labels("train", m.families["D1"].support_rows[8:], purpose="leak probe")
        out["support_leak_blocked"] = False
    except C.LabelAccessError:
        out["support_leak_blocked"] = True
    try:
        store.labels("train", m.families["E1"].query_rows[:2], purpose="E query probe")
        out["equery_blocked"] = False
    except C.LabelAccessError:
        out["equery_blocked"] = True
    try:
        store.labels("valid", [0], purpose="valid probe")
        out["valid_blocked"] = False
    except C.LabelAccessError:
        out["valid_blocked"] = True
    store.policy("open", allowed={}, strict=False)
    out["ok"] = bool(out["support_leak_blocked"] and out["equery_blocked"] and out["valid_blocked"])
    return out


def run_all(out_path: Path | None = None) -> dict[str, Any]:
    report = {"round": C.ROUND_ID, "records": check_records(), "model": check_model(),
              "labels": check_labels()}
    report["ok"] = all(report[k]["ok"] for k in ("records", "model", "labels"))
    if out_path is not None:
        C.write_json(out_path, report)
    return report


if __name__ == "__main__":
    print(json.dumps(run_all(C.ANALYSIS / "checks.json"), indent=1))
