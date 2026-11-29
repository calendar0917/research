"""Structure-coherent matching: bounded beam search over globally consistent partial maps.

Round: ``structure-coherent-graph-learning-exploration-v0``.

A map is a *partial injection* ``pi: V_G' -> V_H'`` satisfying the frozen coarse
attributed induced-correspondence rule (atom coarse columns ``(0,3,7)``, bond
coarse column ``(0)``: adjacency presence and coarse bond attributes must agree
on every mapped pair).  Two searches share one beam/attempt budget:

``SEARCH-A``  seeds = up to 32 legal single-atom maps; expands while optimising
              ``A(pi) = 0.5*a_coarse(pi) + 0.5*a_full(pi)``.
``SEARCH-C``  seeds = up to 16 single-atom maps + up to 16 real FULL-motif
              correspondences (every attribute-preserving correspondence between
              two real occurrences of the same canonical FULL key, so canonical
              slot numbering is never assumed unique); expands while optimising
              ``C(pi) = 0.5*A(pi) + 0.5*m(pi)``.

Both searches write their best distinct maps into one shared pool ``Pi_pool``.
``pi_A``, ``pi_C``, ``pi_COVER`` and ``m_best`` are selected from that *same*
pool, so the A-vs-C contrast is not confounded by a different search space.

The search direction is fixed by the lexicographically smaller canonical
certificate (ties: smaller graph, then row id), so swapping ``G`` and ``H``
re-solves exactly the same search and every similarity score is swap invariant.

No property label is read anywhere in this module.
"""

from __future__ import annotations

import bisect
import time
from typing import Any, Iterable, Sequence

import numpy as np

import scg_common as C

BEAM = int(C.SEARCH["beam_width"])
STATE_CAP = int(C.SEARCH.get("max_candidates_per_state_step", 32))
KEEP = int(C.SEARCH["keep_maps"])
WATCHDOG = float(C.SEARCH["pair_watchdog_seconds"])


# ---------------------------------------------------------------------------
# immutable structural view of one molecule in canonical coordinates
# ---------------------------------------------------------------------------


class View:
    """Canonical-coordinate arrays of one molecule (plain Python in the hot loops)."""

    __slots__ = ("row", "n", "ne", "adj", "attr", "coarse", "bond_full", "bond_coarse",
                 "occ_key", "occ_nodes", "occ_bits", "occ_edges", "occ_edge_bits", "occ_size",
                 "atom_occ", "occ_by_nodes", "key_occ", "certificate", "key_counts")

    def __init__(self, g: C.GraphObject) -> None:
        self.row = g.row
        self.n = g.n
        self.ne = len(g.canon_edges)
        self.adj = list(g.canon_adj)
        self.attr = list(g.canon_atom_attr_idx)
        self.coarse = list(g.canon_atom_coarse_idx)
        n = g.n
        bf = [-1] * (n * n)
        bc = [-1] * (n * n)
        edge_id: dict[tuple[int, int], int] = {}
        for e, ((i, j, _), f, c) in enumerate(zip(g.canon_edges, g.canon_bond_full_idx,
                                                  g.canon_bond_coarse_idx)):
            bf[i * n + j] = f
            bf[j * n + i] = f
            bc[i * n + j] = c
            bc[j * n + i] = c
            edge_id[(i, j)] = e
            edge_id[(j, i)] = e
        self.bond_full = bf
        self.bond_coarse = bc
        self.certificate = g.certificate
        self.key_counts = g.key_counts
        self.occ_key = [int(k) for k in g.occ_key]
        slot_of = [0] * g.n
        for s, v in enumerate(g.canon_order):
            slot_of[int(v)] = s
        self.occ_nodes = [tuple(sorted(slot_of[v] for v in nodes)) for nodes in g.occ_nodes]
        self.occ_bits = []
        for nodes in self.occ_nodes:
            b = 0
            for v in nodes:
                b |= 1 << v
            self.occ_bits.append(b)
        self.occ_edges = [tuple((min(slot_of[a], slot_of[b]), max(slot_of[a], slot_of[b]))
                               for a, b in e) for e in g.occ_edges]
        self.occ_edge_bits = []
        for pedges in self.occ_edges:
            b = 0
            for e in pedges:
                b |= 1 << edge_id[e]
            self.occ_edge_bits.append(b)
        self.occ_size = [len(x) for x in self.occ_nodes]
        self.atom_occ = [[] for _ in range(g.n)]
        for phys, occs in enumerate(g.atom_to_occ):
            self.atom_occ[slot_of[phys]] = list(occs)
        self.occ_by_nodes = {nodes: i for i, nodes in enumerate(self.occ_nodes)}
        key_occ: dict[int, list[int]] = {}
        for i, k in enumerate(self.occ_key):
            key_occ.setdefault(k, []).append(i)
        self.key_occ = key_occ

    def bond(self, u: int, v: int, coarse: bool = True) -> int:
        return (self.bond_coarse if coarse else self.bond_full)[u * self.n + v]


_VIEW_CACHE: dict[int, View] = {}


def view(row_or_graph) -> View:
    g = row_or_graph if isinstance(row_or_graph, C.GraphObject) else C.graph(int(row_or_graph))
    if g.row < 0:
        return View(g)
    hit = _VIEW_CACHE.get(g.row)
    if hit is None or hit.certificate is not g.certificate:
        if len(_VIEW_CACHE) > 6000:
            _VIEW_CACHE.clear()
        hit = View(g)
        _VIEW_CACHE[g.row] = hit
    return hit


# ---------------------------------------------------------------------------
# partial map state
# ---------------------------------------------------------------------------


class State:
    """One legal partial map with incrementally maintained objective counters."""

    __slots__ = ("pairs", "ms", "mt", "maskS", "maskT", "na", "ne", "nfa", "nfe",
                 "matched_mask", "n_matched", "cover_atoms", "cover_edges", "root")

    def copy(self) -> "State":
        s = State.__new__(State)
        s.pairs = self.pairs
        s.ms = dict(self.ms)
        s.mt = dict(self.mt)
        s.maskS = self.maskS
        s.maskT = self.maskT
        s.na = self.na
        s.ne = self.ne
        s.nfa = self.nfa
        s.nfe = self.nfe
        s.matched_mask = self.matched_mask
        s.n_matched = self.n_matched
        s.cover_atoms = self.cover_atoms
        s.cover_edges = self.cover_edges
        s.root = self.root
        return s

    def _init_empty(self) -> "State":
        self.pairs: tuple[tuple[int, int], ...] = ()
        self.ms: dict[int, int] = {}
        self.mt: dict[int, int] = {}
        self.maskS = 0
        self.maskT = 0
        self.na = 0
        self.ne = 0
        self.nfa = 0
        self.nfe = 0
        self.matched_mask = 0
        self.n_matched = 0
        self.cover_atoms = 0
        self.cover_edges = 0
        self.root = -1
        return self


def empty_state() -> State:
    return State.__new__(State)._init_empty()


class Pair:
    """Two views plus the fixed objective denominators."""

    __slots__ = ("S", "T", "tot", "tot_occ", "use_motif")

    def __init__(self, vs: View, vt: View) -> None:
        self.S = vs
        self.T = vt
        self.tot = vs.n + vt.n + vs.ne + vt.ne
        self.tot_occ = len(vs.occ_key) + len(vt.occ_key)
        self.use_motif = bool(vs.occ_key) and bool(vt.occ_key)

    # -- objectives ----------------------------------------------------
    def A(self, st: State) -> float:
        return (st.na + st.ne + st.nfa + st.nfe) / self.tot if self.tot else 0.0

    def m(self, st: State) -> float:
        return 2.0 * st.n_matched / self.tot_occ if self.tot_occ else 0.0

    def C(self, st: State) -> float:
        if not self.use_motif:
            return self.A(st)
        return 0.5 * self.A(st) + 0.5 * self.m(st)

    def U(self, st: State) -> float:
        if not self.tot:
            return 0.0
        return 2.0 * (st.cover_atoms.bit_count() + st.cover_edges.bit_count()) / self.tot

    def C_COVER(self, st: State) -> float:
        return 0.5 * self.A(st) + 0.5 * self.U(st)

    # -- extension -----------------------------------------------------
    def extend(self, st: State, u: int, v: int) -> State | None:
        S, T = self.S, self.T
        if (st.maskS >> u) & 1 or (st.maskT >> v) & 1:
            return None
        if S.coarse[u] != T.coarse[v]:
            return None
        nu = S.adj[u] & st.maskS
        nv = T.adj[v] & st.maskT
        ms, mt = st.ms, st.mt
        x = nu
        while x:
            b = x & -x
            g = b.bit_length() - 1
            x ^= b
            if not (T.adj[v] >> ms[g]) & 1:
                return None
        x = nv
        while x:
            b = x & -x
            h = b.bit_length() - 1
            x ^= b
            if not (S.adj[u] >> mt[h]) & 1:
                return None
        new = st.copy()
        new.ms[u] = v
        new.mt[v] = u
        pos = bisect.bisect_left(new.pairs, (u, -1))
        new.pairs = new.pairs[:pos] + ((u, v),) + new.pairs[pos:]
        new.maskS = st.maskS | (1 << u)
        new.maskT = st.maskT | (1 << v)
        new.na = st.na + 1
        if S.attr[u] == T.attr[v]:
            new.nfa = st.nfa + 1
        n_edges = nu.bit_count()
        new.ne = st.ne + n_edges
        ne_full = 0
        x = nu
        while x:
            b = x & -x
            g = b.bit_length() - 1
            x ^= b
            if S.bond(u, g, False) == T.bond(v, ms[g], False):
                ne_full += 1
        new.nfe = st.nfe + ne_full
        if self.use_motif:
            bits = S.occ_bits
            mask = new.maskS
            nm = new.ms
            mm = new.matched_mask
            n_matched = new.n_matched
            ca = new.cover_atoms
            ce = new.cover_edges
            for oid in S.atom_occ[u]:
                if (mm >> oid) & 1:
                    continue
                if (bits[oid] & ~mask) != 0:
                    continue
                img = tuple(sorted(nm[p] for p in S.occ_nodes[oid]))
                oid2 = T.occ_by_nodes.get(img)
                if oid2 is None or S.occ_key[oid] != T.occ_key[oid2]:
                    continue
                ok = True
                for p in S.occ_nodes[oid]:
                    if S.attr[p] != T.attr[nm[p]]:
                        ok = False
                        break
                if ok:
                    for (p, q) in S.occ_edges[oid]:
                        if S.bond(p, q, False) != T.bond(nm[p], nm[q], False):
                            ok = False
                            break
                if ok:
                    mm |= 1 << oid
                    n_matched += 1
                    ca |= S.occ_bits[oid]
                    ce |= S.occ_edge_bits[oid]
            new.matched_mask = mm
            new.n_matched = n_matched
            new.cover_atoms = ca
            new.cover_edges = ce
        return new


# ---------------------------------------------------------------------------
# candidate generation
# ---------------------------------------------------------------------------


def _frontier_pairs(pair: Pair, st: State) -> tuple[list[tuple[int, int]], list[tuple[int, int]] | None]:
    """Adjacency-frontier candidate pairs, plus a lazily built non-frontier fallback list."""
    S, T = pair.S, pair.T
    fs = 0
    x = st.maskS
    while x:
        b = x & -x
        x ^= b
        fs |= S.adj[b.bit_length() - 1]
    fs &= ~st.maskS
    ft = 0
    x = st.maskT
    while x:
        b = x & -x
        x ^= b
        ft |= T.adj[b.bit_length() - 1]
    ft &= ~st.maskT
    if fs and ft:
        su = []
        x = fs
        while x:
            b = x & -x
            x ^= b
            su.append(b.bit_length() - 1)
        tv = []
        x = ft
        while x:
            b = x & -x
            x ^= b
            tv.append(b.bit_length() - 1)
        out = [(i, j) for i in su for j in tv if S.coarse[i] == T.coarse[j]]
        return out, None
    return [], None


def _rank_frontier(pair: Pair, st: State, cand: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Cheap static ranking: exact bond-attribute agreement on the mapped attachment first."""
    S, T = pair.S, pair.T
    ms = st.ms
    maskS, maskT = st.maskS, st.maskT
    allowed: dict[int, int] = {}
    for j in range(T.n):
        allowed[j] = (T.adj[j] & ~maskT).bit_count()
    scored = []
    for (u, v) in cand:
        x = S.adj[u] & maskS
        if x:
            g = (x & -x).bit_length() - 1
            bond = 1 if S.bond(u, g, False) == T.bond(v, ms[g], False) else 0
        else:
            bond = 0
        # growth potential: prefer extensions that leave a live frontier on both sides
        rem = min((S.adj[u] & ~maskS).bit_count(), allowed[v])
        scored.append((-bond, -int(rem > 0), -rem, u, v))
    scored.sort()
    return [(u, v) for _, _, _, u, v in scored]


def _all_pairs(pair: Pair, st: State) -> list[tuple[int, int]]:
    """Every coarse-compatible unmapped pair (other components / disconnected growth)."""
    S, T = pair.S, pair.T
    out = []
    for i in range(S.n):
        if (st.maskS >> i) & 1:
            continue
        ci = S.coarse[i]
        for j in range(T.n):
            if (st.maskT >> j) & 1:
                continue
            if T.coarse[j] == ci:
                out.append((i, j))
    return out


def _neighbour_signature(v: View, u: int) -> tuple:
    sig = []
    x = v.adj[u]
    while x:
        b = x & -x
        j = b.bit_length() - 1
        x ^= b
        sig.append((v.coarse[j], v.bond(u, j, True)))
    return tuple(sorted(sig))


def _agreement(s: tuple, t: tuple) -> int:
    i = j = n = 0
    while i < len(s) and j < len(t):
        if s[i] == t[j]:
            n += 1
            i += 1
            j += 1
        elif s[i] < t[j]:
            i += 1
        else:
            j += 1
    return n


def atom_seeds(pair: Pair, limit: int) -> list[State]:
    """Ranked legal single-atom maps: rare coarse class first, then local agreement."""
    S, T = pair.S, pair.T
    if limit <= 0:
        return []
    by_coarse: dict[int, list[int]] = {}
    for j in range(T.n):
        by_coarse.setdefault(T.coarse[j], []).append(j)
    sigT = {j: _neighbour_signature(T, j) for j in range(T.n)}
    cand = []
    for i in range(S.n):
        partners = by_coarse.get(S.coarse[i], [])
        if not partners:
            continue
        sig = _neighbour_signature(S, i)
        for j in partners:
            cand.append((len(partners), -_agreement(sig, sigT[j]), i, j))
    cand.sort()
    chosen: list[tuple[int, int]] = []
    seen_u: set[int] = set()
    for _, _, i, j in cand:
        if i in seen_u:
            continue
        seen_u.add(i)
        chosen.append((i, j))
        if len(chosen) >= limit:
            break
    for _, _, i, j in cand:
        if len(chosen) >= limit:
            break
        if (i, j) not in chosen:
            chosen.append((i, j))
    out = []
    for i, j in chosen:
        st = pair.extend(empty_state(), i, j)
        if st is not None:
            st.root = i
            out.append(st)
    return out


def _instance_correspondences(pair: Pair, oid_s: int, oid_t: int, cap: int
                              ) -> list[tuple[tuple[int, int], ...]]:
    """Every full-attribute-preserving bijection between two real occurrences."""
    S, T = pair.S, pair.T
    a = S.occ_nodes[oid_s]
    b = T.occ_nodes[oid_t]
    if len(a) != len(b):
        return []
    k = len(a)
    bits = S.occ_bits[oid_s]
    order = sorted(a, key=lambda p: (-(S.adj[p] & bits).bit_count(), p))
    out: list[tuple[tuple[int, int], ...]] = []
    used: dict[int, int] = {}
    taken: set[int] = set()

    def rec(pos: int) -> bool:
        if pos == k:
            out.append(tuple((p, used[p]) for p in a))
            return len(out) >= cap
        p = order[pos]
        for q in b:
            if q in taken or S.attr[p] != T.attr[q]:
                continue
            ok = True
            for p2, q2 in used.items():
                if S.bond(p, p2, True) != T.bond(q, q2, True):
                    ok = False
                    break
                if S.bond(p, p2, False) != T.bond(q, q2, False):
                    ok = False
                    break
            if not ok:
                continue
            used[p] = q
            taken.add(q)
            if rec(pos + 1):
                return True
            taken.discard(q)
            del used[p]
        return False

    rec(0)
    return out


def motif_seeds(pair: Pair, limit: int, doc_freq: dict[int, int] | None = None
                ) -> tuple[list[State], dict[str, int]]:
    """Real FULL-occurrence seed maps; larger instances and rarer types first."""
    S, T = pair.S, pair.T
    shared = [k for k in S.key_occ if k in T.key_occ]
    info = {"n_shared_types": len(shared), "n_occurrence_pairs": 0, "n_correspondences": 0}
    if not shared or limit <= 0:
        return [], info
    df = doc_freq or {}

    def size_of(kk: int) -> int:
        return max(S.occ_size[i] for i in S.key_occ[kk])

    shared.sort(key=lambda kk: (-size_of(kk), df.get(int(kk), 0), int(kk)))
    seeds: list[State] = []
    for k in shared:
        if len(seeds) >= limit:
            break
        occ_s = sorted(S.key_occ[k], key=lambda i: (-S.occ_size[i], S.occ_nodes[i]))[:6]
        occ_t = sorted(T.key_occ[k], key=lambda i: (-T.occ_size[i], T.occ_nodes[i]))[:6]
        for oid_s in occ_s:
            for oid_t in occ_t:
                if len(seeds) >= limit:
                    break
                info["n_occurrence_pairs"] += 1
                corr = _instance_correspondences(
                    pair, oid_s, oid_t, int(C.SEARCH["motif_correspondence_cap"]))
                info["n_correspondences"] += len(corr)
                for m in corr:
                    st = empty_state()
                    ok = True
                    for u, v in m:
                        st = pair.extend(st, u, v)
                        if st is None:
                            ok = False
                            break
                    if ok and st.na:
                        st.root = 1000 + int(k)
                        seeds.append(st)
                        if len(seeds) >= limit:
                            break
    return seeds, info


# ---------------------------------------------------------------------------
# beam search
# ---------------------------------------------------------------------------


def beam_search(pair: Pair, seeds: list[State], objective: str, attempts: int,
                beam: int = BEAM, keep: int = KEEP) -> dict[str, Any]:
    score_fn = pair.A if objective == "A" else pair.C
    best: dict[tuple, tuple[float, State]] = {}
    for s in seeds:
        if s.pairs not in best or score_fn(s) > best[s.pairs][0]:
            best[s.pairs] = (score_fn(s), s)
    states = list(seeds)
    t0 = time.perf_counter()
    used = 0
    steps = 0
    timed_out = False
    while states and used < attempts:
        steps += 1
        cand: dict[tuple, tuple[float, State]] = {}
        for st in states:
            if used >= attempts:
                break
            frontier, rest = _frontier_pairs(pair, st)
            if len(frontier) > STATE_CAP:
                frontier = _rank_frontier(pair, st, frontier)[:STATE_CAP]
            grew = 0
            for (u, v) in frontier:
                used += 1
                if used >= attempts:
                    break
                ns = pair.extend(st, u, v)
                if ns is None:
                    continue
                grew += 1
                sc = score_fn(ns)
                old = cand.get(ns.pairs)
                if old is None or sc > old[0]:
                    cand[ns.pairs] = (sc, ns)
            if not grew:
                # no legal adjacent extension: allow other components / non-adjacent growth
                if rest is None:
                    rest = _all_pairs(pair, st)
                if len(rest) > STATE_CAP:
                    rest = _rank_frontier(pair, st, rest)[:STATE_CAP]
                for (u, v) in rest:
                    used += 1
                    if used >= attempts:
                        break
                    ns = pair.extend(st, u, v)
                    if ns is None:
                        continue
                    sc = score_fn(ns)
                    old = cand.get(ns.pairs)
                    if old is None or sc > old[0]:
                        cand[ns.pairs] = (sc, ns)
        if not cand:
            break
        for key, (sc, s) in cand.items():
            old = best.get(key)
            if old is None or sc > old[0]:
                best[key] = (sc, s)
        if len(best) > 4 * keep:
            best = dict(sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))[: 2 * keep])
        ranked = sorted(cand.items(), key=lambda kv: (-kv[1][0], kv[0]))
        states = []
        per_root: dict[int, int] = {}
        for _, v in ranked:
            r = v[1].root
            if per_root.get(r, 0) >= 1:
                continue
            per_root[r] = per_root.get(r, 0) + 1
            states.append(v[1])
            if len(states) >= beam:
                break
        if len(states) < beam:
            for _, v in ranked:
                if v[1] not in states:
                    states.append(v[1])
                if len(states) >= beam:
                    break
        if time.perf_counter() - t0 > WATCHDOG:
            timed_out = True
            break
    ordered = sorted(best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    return {"maps": [v[1] for _, v in ordered[:keep]], "attempts": int(used), "steps": int(steps),
            "seconds": float(time.perf_counter() - t0), "timeout": bool(timed_out),
            "n_seeds": len(seeds)}


# ---------------------------------------------------------------------------
# map verification / description
# ---------------------------------------------------------------------------


def describe_map(pair: Pair, pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """All statistics of one map, recomputed independently of the search counters."""
    S, T = pair.S, pair.T
    ms = {int(u): int(v) for u, v in pairs}
    maskS = 0
    maskT = 0
    for u, v in ms.items():
        maskS |= 1 << u
        maskT |= 1 << v
    na = len(ms)
    ne = nfa = nfe = 0
    for u, v in ms.items():
        if S.attr[u] == T.attr[v]:
            nfa += 1
        x = S.adj[u] & maskS
        while x:
            b = x & -x
            g = b.bit_length() - 1
            x ^= b
            if g < u:
                continue
            ne += 1
            if S.bond(u, g, False) == T.bond(v, ms[g], False):
                nfe += 1
    matched: list[int] = []
    for oid, nodes in enumerate(S.occ_nodes):
        if (S.occ_bits[oid] & ~maskS) != 0:
            continue
        img = tuple(sorted(ms[p] for p in nodes))
        oid2 = T.occ_by_nodes.get(img)
        if oid2 is None or S.occ_key[oid] != T.occ_key[oid2]:
            continue
        ok = all(S.attr[p] == T.attr[ms[p]] for p in nodes)
        if ok:
            for (p, q) in S.occ_edges[oid]:
                if S.bond(p, q, False) != T.bond(ms[p], ms[q], False):
                    ok = False
                    break
        if ok:
            matched.append(oid)
    uatoms = set()
    uedges = set()
    for oid in matched:
        uatoms.update(S.occ_nodes[oid])
        uedges.update(S.occ_edges[oid])
    tot = S.n + T.n + S.ne + T.ne
    tot_occ = len(S.occ_key) + len(T.occ_key)
    a_coarse = 2.0 * (na + ne) / tot if tot else 0.0
    a_full = 2.0 * (nfa + nfe) / tot if tot else 0.0
    A = 0.5 * a_coarse + 0.5 * a_full
    m = 2.0 * len(matched) / tot_occ if tot_occ else 0.0
    U = 2.0 * (len(uatoms) + len(uedges)) / tot if tot else 0.0
    use_motif = bool(S.occ_key) and bool(T.occ_key)
    size_hist: dict[int, int] = {}
    for oid in matched:
        size_hist[S.occ_size[oid]] = size_hist.get(S.occ_size[oid], 0) + 1
    return {"n_atoms_mapped": int(na), "n_edges_mapped": int(ne),
            "n_full_equal_atoms": int(nfa), "n_full_equal_edges": int(nfe),
            "a_coarse": float(a_coarse), "a_full": float(a_full), "A": float(A),
            "n_matched_occurrences": int(len(matched)), "m": float(m),
            "C": float(0.5 * A + 0.5 * m if use_motif else A),
            "unique_atoms": int(len(uatoms)), "unique_edges": int(len(uedges)), "U": float(U),
            "C_COVER": float(0.5 * A + 0.5 * U),
            "matched_sizes": {int(k): int(v) for k, v in sorted(size_hist.items())},
            "matched_occurrences": matched}


MAP_KEYS = ("n_atoms_mapped", "n_edges_mapped", "n_full_equal_atoms", "n_full_equal_edges",
            "a_coarse", "a_full", "A", "n_matched_occurrences", "m", "C",
            "unique_atoms", "unique_edges", "U", "C_COVER", "matched_sizes")


def verify_map(pair: Pair, pairs: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Independent legality check: injective, coarse-consistent, occurrence-consistent."""
    S, T = pair.S, pair.T
    ms: dict[int, int] = {}
    mt: dict[int, int] = {}
    for u, v in pairs:
        if u in ms or v in mt:
            return {"ok": False, "reason": "not injective"}
        if S.coarse[u] != T.coarse[v]:
            return {"ok": False, "reason": "coarse atom attribute mismatch"}
        ms[int(u)] = int(v)
        mt[int(v)] = int(u)
    maskS = 0
    for u in ms:
        maskS |= 1 << u
    for u, v in ms.items():
        nbrs = {i for i in range(S.n) if (S.adj[u] >> i) & 1 and i in ms}
        imgs = {ms[i] for i in nbrs}
        nbrv = {j for j in range(T.n) if (T.adj[v] >> j) & 1 and j in mt}
        if imgs != nbrv:
            return {"ok": False, "reason": "induced adjacency mismatch"}
        for i in nbrs:
            if S.bond(u, i, True) != T.bond(v, ms[i], True):
                return {"ok": False, "reason": "coarse bond mismatch"}
    d = describe_map(pair, pairs)
    for oid in d["matched_occurrences"]:
        nodes = S.occ_nodes[oid]
        img = tuple(sorted(ms[p] for p in nodes))
        oid2 = T.occ_by_nodes.get(img)
        if oid2 is None or S.occ_key[oid] != T.occ_key[oid2]:
            return {"ok": False, "reason": "occurrence image is not a real equal occurrence"}
    return {"ok": True, "reason": None, "n_pairs": len(ms),
            "n_matched": int(d["n_matched_occurrences"])}


# ---------------------------------------------------------------------------
# pair solver
# ---------------------------------------------------------------------------


def _orient(pairs: Sequence[tuple[int, int]], flip: bool) -> list[tuple[int, int]]:
    return [(int(v), int(u)) for (u, v) in pairs] if flip else [(int(u), int(v)) for (u, v) in pairs]


def solve_pair(row_a: int, row_b: int, attempts: int | None = None,
               doc_freq: dict[int, int] | None = None,
               keep_maps: bool = False, ga=None, gb=None,
               full_detail: bool = True) -> dict[str, Any]:
    """Solve one molecule pair; returned maps are in ``row_a -> row_b`` orientation."""
    attempts = int(C.ATTEMPTS if attempts is None else attempts)
    if ga is None:
        ga = C.graph(int(row_a))
    if gb is None:
        gb = C.graph(int(row_b))
    ka = (ga.certificate, ga.n, ga.row)
    kb = (gb.certificate, gb.n, gb.row)
    flip = kb < ka
    gs, gt = (gb, ga) if flip else (ga, gb)
    vs, vt = view(gs), view(gt)
    pair = Pair(vs, vt)
    t0 = time.perf_counter()
    seeds_a = atom_seeds(pair, int(C.SEARCH["seeds_A_atom"]))
    res_a = beam_search(pair, seeds_a, "A", attempts)
    atoms_c = atom_seeds(pair, int(C.SEARCH["seeds_C_atom"]))
    ms_seeds, motif_info = motif_seeds(pair, int(C.SEARCH["seeds_C_motif"]), doc_freq)
    res_c = beam_search(pair, atoms_c + ms_seeds, "C", attempts)
    seconds = time.perf_counter() - t0

    pool: dict[tuple, dict[str, Any]] = {}
    origin: dict[tuple, str] = {}
    for res, tag in ((res_a, "A"), (res_c, "C")):
        for st in res["maps"]:
            rec = {"pairs": st.pairs, "A": pair.A(st), "C": pair.C(st), "m": pair.m(st),
                   "U": pair.U(st), "C_COVER": pair.C_COVER(st)}
            prev = pool.get(st.pairs)
            if prev is None or rec["C"] > prev["C"]:
                pool[st.pairs] = rec
            origin.setdefault(st.pairs, tag)
    base = {"row_a": int(row_a), "row_b": int(row_b), "flipped": bool(flip), "seconds": seconds,
            "attempts_A": res_a["attempts"], "attempts_C": res_c["attempts"],
            "steps_A": res_a["steps"], "steps_C": res_c["steps"],
            "timeout_A": res_a["timeout"], "timeout_C": res_c["timeout"],
            "n_seeds_A": res_a["n_seeds"], "n_seeds_C": res_c["n_seeds"],
            "motif": motif_info, "pool_size": len(pool)}
    if not pool:
        return {**base, "empty": True, "status": "NO_MAP"}

    def best_by(field: str, tie: Sequence[str]) -> tuple[tuple[int, int], dict]:
        best = None
        for key, rec in pool.items():
            order = (rec[field],) + tuple(rec[t] for t in tie)
            lex = tuple(-x for p in key for x in p)
            if best is None or (order, lex) > best[0]:
                best = ((order, lex), key)
        return best[1], pool[best[1]]

    keyA, recA = best_by("A", ("C", "U"))
    keyC, recC = best_by("C", ("A", "U"))
    keyK, recK = best_by("C_COVER", ("A", "C"))
    keyM, recM = best_by("m", ("A", "U"))

    def best_of(tag: str, field: str):
        sub = {k: v for k, v in pool.items() if origin.get(k) == tag}
        if not sub:
            return None
        return max(sub.values(), key=lambda r: (r[field], r["A"], r["U"]))[field]

    out = {**base, "empty": False, "status": "BEST_FOUND",
           "A_selected": recA["A"], "A_on_A": recA["A"], "C_selected": recC["C"],
           "C_on_A": recA["C"], "m_best": recM["m"], "C_COVER_selected": recK["C_COVER"],
           "U_selected": recK["U"],
           "A_only_best_A": best_of("A", "A"), "A_only_best_C": best_of("A", "C"),
           "C_only_best_C": best_of("C", "C"), "C_only_best_A": best_of("C", "A")}
    for name, key in (("map_A", keyA), ("map_C", keyC), ("map_COVER", keyK)):
        out[name] = _orient(key, flip)
    stats = {name: {k: describe_map(pair, list(key))[k] for k in MAP_KEYS}
             for name, key in (("A", keyA), ("C", keyC), ("COVER", keyK))}
    out["stats_A"], out["stats_C"], out["stats_COVER"] = stats["A"], stats["C"], stats["COVER"]
    if full_detail:
        # matched occurrences of the C map, in physical atom ids of their own graph
        src = gs
        out["matched_occurrences_C"] = [
            {"key": int(pair.S.occ_key[o]), "size": int(pair.S.occ_size[o]), "row": int(src.row),
             "nodes": [int(src.canon_order[x]) for x in pair.S.occ_nodes[o]]}
            for o in describe_map(pair, list(keyC))["matched_occurrences"]]
    if keep_maps:
        out["pool"] = [{"pairs": list(k), "A": v["A"], "C": v["C"], "C_COVER": v["C_COVER"],
                        "U": v["U"], "m": v["m"], "from": origin.get(k)} for k, v in
                       sorted(pool.items(), key=lambda kv: (-kv[1]["C"], kv[0]))]
    return out


def solve_rows(pairs: Iterable[tuple[int, int]], attempts: int | None = None,
               doc_freq: dict[int, int] | None = None, keep_maps: bool = False) -> list[dict]:
    return [solve_pair(a, b, attempts, doc_freq, keep_maps) for a, b in pairs]
