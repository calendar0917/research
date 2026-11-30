"""Real structural inventory, root-addressed content descriptors, composition gates.

Scope fixed by the protocol (no re-discovery):
  * primitive objects: every real atom (size1), every real undirected bond (size2);
  * discovered objects: real occurrences of frozen FULL size-3/size-4 types;
  * no COARSE duplicate instances, no cycle-5/6 objects (pre-declared restriction).

Roots / weights (protocol §6.2)
  R(o) = {v : ecc_o(v) <= 2}; w(o,v) = 1/|R(o)|.

Content descriptor (protocol §6.3)
  root in slot 0, non-root slots in lexicographically minimal certificate order,
  9 atom fields, 4-node present mask, 6 pair edge mask, 3 bond fields.

Everything here is label-free.  Only official Train u Valid rows are enumerated,
so no official Test structure enters any array of this round.
"""

from __future__ import annotations

import itertools
import sys
from collections import Counter
from typing import Any, Sequence

import numpy as np

import lscf_common as L
import spba_common as C

sys.path.insert(0, str(L.MSDS / "code"))
import msds_enum as E  # noqa: E402  (frozen enumeration + exact typed canonical keys)

ATOM_OFF = np.concatenate([[0], np.cumsum(L.ATOM_DIMS)]).astype(int)
BOND_OFF = np.concatenate([[0], np.cumsum(L.BOND_DIMS)]).astype(int)
SUM_A = int(ATOM_OFF[-1])
SUM_B = int(BOND_OFF[-1])
NODE0 = L.SLOTS * SUM_A
EDGE0 = NODE0 + L.SLOTS
BOND0 = EDGE0 + len(L.PAIRS)
assert BOND0 + len(L.PAIRS) * SUM_B == L.DESC_DIM

NEG_BOND = (-1, -1, -1)


# ---------------------------------------------------------------------------
# graph readers (label-free, structure only)
# ---------------------------------------------------------------------------


def molecule_graph(row: int) -> dict[str, Any]:
    """Real atom attributes, real undirected bonds (sorted), no labels."""
    lip = L.C.lipo()
    a0, a1 = int(lip.atom_offsets[row]), int(lip.atom_offsets[row + 1])
    b0, b1 = int(lip.bond_offsets[row]), int(lip.bond_offsets[row + 1])
    attrs = np.asarray(lip.atom_feat[a0:a1], dtype=np.int64)  # (n,9)
    bu = np.asarray(lip.bond_u[b0:b1], dtype=np.int64)
    bv = np.asarray(lip.bond_v[b0:b1], dtype=np.int64)
    ba = np.asarray(lip.bond_attr[b0:b1], dtype=np.int64)     # (m,3)
    adj: dict[int, dict[int, tuple[int, ...]]] = {}
    for u, v, t in zip(bu.tolist(), bv.tolist(), ba.tolist()):
        adj.setdefault(u, {})[v] = tuple(t)
        adj.setdefault(v, {})[u] = tuple(t)
    return {"attrs": attrs, "bond_u": bu, "bond_v": bv, "bond_attr": ba,
            "adj": adj, "n": int(attrs.shape[0])}


def nbr_list(g: dict[str, Any]) -> list[list[int]]:
    nbr: list[list[int]] = [[] for _ in range(g["n"])]
    for u, v in zip(g["bond_u"].tolist(), g["bond_v"].tolist()):
        nbr[u].append(v)
        nbr[v].append(u)
    return nbr


def induced_edges(g: dict[str, Any], nodes: Sequence[int]) -> dict[tuple[int, int], tuple[int, ...]]:
    """Real internal bonds (physical node ids, i<j) of the induced subgraph."""
    s = set(int(x) for x in nodes)
    out: dict[tuple[int, int], tuple[int, ...]] = {}
    for u in sorted(s):
        for v, t in g["adj"].get(u, {}).items():
            if v in s and u < v:
                out[(u, v)] = t
    return out


# ---------------------------------------------------------------------------
# exact certificate / descriptor
# ---------------------------------------------------------------------------


def _make_cert(k: int, atoms: Sequence[Sequence[int]],
               edges: dict[tuple[int, int], Sequence[int]],
               pos: dict[int, int]) -> tuple:
    """Certificate of one concrete node ordering (``pos`` old-slot -> new-slot)."""
    bits = [0] * len(L.PAIRS)
    battrs = [NEG_BOND] * len(L.PAIRS)
    for (i, j), t in edges.items():
        p = tuple(sorted((pos[i], pos[j])))
        idx = L.PAIRS.index(p)
        bits[idx] = 1
        battrs[idx] = tuple(int(x) for x in t)
    ordered_atoms = tuple(tuple(int(x) for x in atoms[slot])
                          for slot in sorted(pos, key=pos.get))
    return (k, ordered_atoms, tuple(bits), tuple(battrs))


def rooted_certificate(attrs: np.ndarray, edges: dict[tuple[int, int], Sequence[int]],
                       nodes: Sequence[int], root: int) -> tuple:
    """Canonical rooted certificate: root fixed in slot 0, min over other orders."""
    nodes = [int(x) for x in nodes]
    k = len(nodes)
    local = {v: i for i, v in enumerate(nodes)}
    slot_attrs = {i: attrs[v] for i, v in enumerate(nodes)}
    ed = {(min(local[a], local[b]), max(local[a], local[b])): t
          for (a, b), t in edges.items()}
    r = local[int(root)]
    others = [i for i in range(k) if i != r]
    best = None
    for perm in itertools.permutations(others):
        order = [r] + list(perm)
        pos = {old: new for new, old in enumerate(order)}
        cert = _make_cert(k, slot_attrs, ed, pos)
        if best is None or cert < best:
            best = cert
    assert best is not None
    return best


def rooted_certificate_bruteforce(attrs: np.ndarray,
                                  edges: dict[tuple[int, int], Sequence[int]],
                                  nodes: Sequence[int], root: int) -> tuple:
    """Independent reference: every full permutation with the root in slot 0."""
    nodes = [int(x) for x in nodes]
    k = len(nodes)
    local = {v: i for i, v in enumerate(nodes)}
    r = local[int(root)]
    others = [i for i in range(k) if i != r]
    best = None
    for perm in itertools.permutations(others):
        order = [r] + list(perm)
        # new slot -> old slot
        atoms = tuple(tuple(int(x) for x in attrs[nodes[old]]) for old in order)
        # physical bond position in the candidate ordering
        pos = {nodes[old]: new for new, old in enumerate(order)}
        ed = {}
        for (a, b), t in edges.items():
            p = tuple(sorted((pos[a], pos[b])))
            ed[p] = tuple(int(x) for x in t)
        bits = tuple(1 if (i, j) in ed else 0 for i, j in L.PAIRS)
        battrs = tuple(ed.get((i, j), NEG_BOND) for i, j in L.PAIRS)
        cert = (k, atoms, bits, battrs)
        if best is None or cert < best:
            best = cert
    assert best is not None
    return best


def cert_to_vector(cert: tuple) -> np.ndarray:
    k, atoms, bits, battrs = cert
    v = np.zeros(L.DESC_DIM, dtype=np.float32)
    for s in range(min(k, L.SLOTS)):
        base = s * SUM_A
        for f, val in enumerate(atoms[s]):
            v[base + ATOM_OFF[f] + int(val)] = 1.0
        v[NODE0 + s] = 1.0
    for p, (i, j) in enumerate(L.PAIRS):
        if i >= k or j >= k or not bits[p]:
            continue
        v[EDGE0 + p] = 1.0
        base = BOND0 + p * SUM_B
        for f, val in enumerate(battrs[p]):
            v[base + BOND_OFF[f] + int(val)] = 1.0
    return v


def roots_of_occurrence(edges: dict[tuple[int, int], Sequence[int]],
                        nodes: Sequence[int]) -> list[int]:
    """R(o) on the occurrence's real internal graph: eccentricity <= 2."""
    nodes = [int(x) for x in nodes]
    adj = {v: set() for v in nodes}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    roots = []
    for s in nodes:
        dist = {s: 0}
        frontier = [s]
        while frontier:
            nxt = []
            for x in frontier:
                for y in adj[x]:
                    if y not in dist:
                        dist[y] = dist[x] + 1
                        nxt.append(y)
            frontier = nxt
        if max(dist.values()) <= 2:
            roots.append(s)
    return roots


def unrooted_key_size2(a: Sequence[int], b: Sequence[int], t: Sequence[int]) -> tuple:
    a = tuple(int(x) for x in a)
    b = tuple(int(x) for x in b)
    if b < a:
        a, b = b, a
    return ((a, b), ((0, 1, tuple(int(x) for x in t)),))


def frozen_full34_index() -> dict[tuple, int]:
    """Frozen FULL size-3/4 vocabulary: canonical key -> compact type id."""
    d = C.design_data()
    out: dict[tuple, int] = {}
    for i, k in enumerate(d.keys):
        if str(d.granularity[i]) == "FULL" and str(d.family[i]) in ("size-3", "size-4"):
            key = eval(k) if isinstance(k, str) else tuple(k)
            out[tuple(key)] = len(out)
    return out


# ---------------------------------------------------------------------------
# inventory builder
# ---------------------------------------------------------------------------


def build_inventory(verbose: bool = True, rows_override: np.ndarray | None = None) -> dict[str, Any]:
    """Enumerate allowed molecules and build the rooted composition inventory."""
    lip = L.C.lipo()
    allowed = (L.allowed_rows() if rows_override is None
               else np.asarray(rows_override, np.int64))
    C.check_no_test(allowed, "inventory rows")
    vocab = frozen_full34_index()
    n_mol = int(allowed.size)

    mol_atom_ptr = np.zeros(n_mol + 1, dtype=np.int64)
    atom_mol_parts: list[np.ndarray] = []
    desc_ids: dict[tuple, int] = {}
    desc_certs: list[tuple] = []
    prim_types: dict[tuple, int] = {}
    # per unrooted type rooted expansion (recorded once; content-fixed)
    type_rooted: dict[int, tuple[tuple[int, float], ...]] = {}
    type_order: dict[int, int] = {}
    root_entries: list[list[tuple[int, int, int, float]]] = []
    type_counts: list[Counter] = []
    occ_rows: list[dict[str, Any]] = []
    n_atoms_total = 0
    oov_occ = 0
    in_vocab_occ = 0
    oov_keys: set[tuple] = set()
    roots_hist: Counter = Counter()
    mol_atom_cov = np.zeros(n_mol, np.float64)
    mol_bond_cov = np.zeros(n_mol, np.float64)

    def desc_id(cert: tuple) -> int:
        did = desc_ids.get(cert)
        if did is None:
            did = len(desc_certs)
            desc_ids[cert] = did
            desc_certs.append(cert)
        return did

    for m, row in enumerate(allowed.tolist()):
        g = molecule_graph(int(row))
        n = g["n"]
        mol_atom_ptr[m] = n_atoms_total
        atom_mol_parts.append(np.full(n, m, dtype=np.int64))
        n_atoms_total += n
        entries: list[list[tuple[int, int, int, float]]] = [[] for _ in range(n)]
        tcount: Counter = Counter()
        nbr = nbr_list(g)
        motif_atoms: set[int] = set()
        motif_bonds: set[tuple[int, int]] = set()

        def add_object(tid: int, order: int, nodes: list[int],
                       edges: dict[tuple[int, int], Sequence[int]],
                       check_oov: bool = False) -> None:
            nonlocal oov_occ, in_vocab_occ
            roots = roots_of_occurrence(edges, nodes)
            if not roots:  # cannot happen for radius 2 on k<=4, but recorded
                raise AssertionError("empty root set")
            w = 1.0 / len(roots)
            expansion = []
            for r in roots:
                cert = rooted_certificate(g["attrs"], edges, nodes, r)
                did = desc_id(cert)
                expansion.append((did, w))
                entries[r].append((did, order, tid, w))
                roots_hist[len(roots)] += 1
            exp = tuple(sorted(expansion))
            if tid in type_rooted and type_rooted[tid] != exp:
                raise AssertionError(f"rooted descriptor drift for type {tid}")
            type_rooted[tid] = exp
            type_order[tid] = order
            if check_oov:
                in_vocab_occ += 1

        # ---- primitive size-1 objects
        for v in range(n):
            key = (tuple(int(x) for x in g["attrs"][v]),)
            tid = prim_types.setdefault(key, len(prim_types))
            add_object(tid, 1, [v], {})
            tcount[tid] += 1

        # ---- primitive size-2 objects (every real physical bond)
        for e in range(int(g["bond_u"].size)):
            u, v = int(g["bond_u"][e]), int(g["bond_v"][e])
            key = unrooted_key_size2(g["attrs"][u], g["attrs"][v], g["bond_attr"][e])
            tid = prim_types.setdefault(key, len(prim_types))
            add_object(tid, 2, [u, v], {(u, v): tuple(int(x) for x in g["bond_attr"][e])})
            tcount[tid] += 1

        # ---- discovered size-3/4 objects (frozen FULL vocabulary only)
        for k in (3, 4):
            for nodes in E.enumerate_family_connected(nbr, n, k):
                nodes = tuple(int(x) for x in nodes)
                edges = induced_edges(g, nodes)
                key = E.canonical_key(nodes, g["attrs"], edges,
                                      tuple(range(g["attrs"].shape[1])), (0, 1, 2))
                tid = vocab.get(key)
                if tid is None:
                    oov_occ += 1
                    oov_keys.add(key)
                    continue
                tid = 1_000_000 + int(tid)
                add_object(tid, k, list(nodes), edges, check_oov=True)
                tcount[tid] += 1
                motif_atoms.update(nodes)
                motif_bonds.update(edges)
        root_entries.extend(entries)
        type_counts.append(tcount)
        mol_atom_cov[m] = len(motif_atoms) / max(1, n)
        mol_bond_cov[m] = len(motif_bonds) / max(1, int(g["bond_u"].size))
        occ_rows.append({"row": int(row), "n": int(n),
                         "motif_occ": int(sum(v for k, v in tcount.items() if k >= 1_000_000)),
                         "motif_types": int(sum(1 for k in tcount if k >= 1_000_000))})
        if verbose and (m + 1) % 500 == 0:
            print(f"[inventory] {m + 1}/{n_mol} mol, desc={len(desc_certs)}", flush=True)

    atom_mol = (np.concatenate(atom_mol_parts) if atom_mol_parts
                else np.zeros(0, np.int64))
    mol_atom_ptr[n_mol] = n_atoms_total

    ptr = np.zeros(n_atoms_total + 1, dtype=np.int64)
    for a in range(n_atoms_total):
        ptr[a + 1] = ptr[a] + len(root_entries[a])
    total = int(ptr[-1])
    ent_desc = np.zeros(total, np.int64)
    ent_order = np.zeros(total, np.int8)
    ent_type = np.zeros(total, np.int64)
    ent_w = np.zeros(total, np.float64)
    cursor = ptr[:-1].copy()
    for a in range(n_atoms_total):
        for (did, order, tid, w) in root_entries[a]:
            j = int(cursor[a])
            ent_desc[j] = did
            ent_order[j] = order
            ent_type[j] = tid
            ent_w[j] = w
            cursor[a] += 1

    # per-molecule unrooted type counts
    cptr = np.zeros(n_mol + 1, np.int64)
    ct, cn = [], []
    for m, c in enumerate(type_counts):
        for tid, cnt in sorted(c.items()):
            ct.append(tid)
            cn.append(cnt)
        cptr[m + 1] = len(ct)

    # rooted expansion per unrooted type as arrays
    tptr = [0]
    tdesc, tw, torder = [], [], []
    for tid in sorted(type_rooted):
        for did, w in type_rooted[tid]:
            tdesc.append(did)
            tw.append(w)
        tptr.append(len(tdesc))
        torder.append(type_order[tid])
    tptr = np.asarray(tptr, np.int64)
    tids = np.asarray(sorted(type_rooted), np.int64)
    tdesc = np.asarray(tdesc, np.int64)
    tw = np.asarray(tw, np.float64)
    torder = np.asarray(torder, np.int8)

    desc = (np.stack([cert_to_vector(c) for c in desc_certs]).astype(np.float32)
            if desc_certs else np.zeros((0, L.DESC_DIM), np.float32))
    out = {
        "allowed_rows": allowed, "n_mol": n_mol,
        "mol_atom_ptr": mol_atom_ptr, "atom_mol": atom_mol,
        "root_ptr": ptr, "ent_desc": ent_desc, "ent_order": ent_order,
        "ent_type": ent_type, "ent_w": ent_w, "desc": desc,
        "desc_certs": np.asarray([repr(c) for c in desc_certs], dtype=object),
        "prim_type_keys": np.asarray([repr(k) for k in prim_types], dtype=object),
        "motif_keys": np.asarray([repr(k) for k in vocab], dtype=object),
        "type_count_ptr": cptr, "type_count_type": np.asarray(ct, np.int64),
        "type_count_n": np.asarray(cn, np.float64),
        "type_ptr": tptr, "type_id": tids, "type_desc": tdesc,
        "type_w": tw, "type_order": torder,
        "n_primitive_types": int(len(prim_types)),
        "n_motif_types_used": int(len({t for c in type_counts for t in c
                                       if t >= 1_000_000})),
        "n_motif_types_vocab": int(len(vocab)),
        "n_descriptors": int(desc.shape[0]), "desc_dim": int(L.DESC_DIM),
        "n_atoms": int(n_atoms_total), "n_entries": int(total),
        "n_motif_occurrences": int(in_vocab_occ),
        "n_oov_motif_occurrences": int(oov_occ),
        "n_oov_motif_types": int(len(oov_keys)),
        "oov_keys": np.asarray([repr(k) for k in oov_keys], dtype=object),
        "mol_atom_cov": mol_atom_cov,
        "mol_bond_cov": mol_bond_cov,
        "root_count_histogram": dict(sorted(roots_hist.items())),
        "occurrence_records": occ_rows,
    }
    L.DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(L.DATA / "inventory.npz",
                        allowed_rows=allowed, mol_atom_ptr=mol_atom_ptr,
                        atom_mol=atom_mol, root_ptr=ptr, ent_desc=ent_desc,
                        ent_order=ent_order, ent_type=ent_type, ent_w=ent_w,
                        desc=desc, desc_certs=out["desc_certs"],
                        prim_type_keys=out["prim_type_keys"],
                        motif_keys=out["motif_keys"],
                        type_count_ptr=cptr, type_count_type=out["type_count_type"],
                        type_count_n=out["type_count_n"],
                        type_ptr=tptr, type_id=tids, type_desc=tdesc,
                        type_w=tw, type_order=torder,
                        mol_atom_cov=mol_atom_cov, mol_bond_cov=mol_bond_cov,
                        oov_keys=np.asarray([repr(k) for k in oov_keys], dtype=object),
                        root_hist=np.asarray(sorted(roots_hist.items()), np.int64),
                        scalars=np.asarray([out["n_primitive_types"],
                                            out["n_motif_types_used"],
                                            out["n_motif_types_vocab"],
                                            out["n_descriptors"], out["n_atoms"],
                                            out["n_entries"],
                                            out["n_motif_occurrences"],
                                            out["n_oov_motif_occurrences"]], np.int64))
    with (L.DATA / "inventory_records.txt").open("w") as fh:
        for rec in occ_rows:
            fh.write(repr(rec) + "\n")
    if verbose:
        print(f"[inventory] atoms={n_atoms_total} entries={total} "
              f"desc={desc.shape[0]} prim_types={len(prim_types)} "
              f"motif_types_used={out['n_motif_types_used']} "
              f"motif_occ={in_vocab_occ} oov={oov_occ}", flush=True)
    return out


def load_inventory() -> dict[str, Any]:
    p = L.DATA / "inventory.npz"
    if not p.is_file():
        return build_inventory()
    z = np.load(p, allow_pickle=True)
    out = {k: np.asarray(z[k]) for k in z.files}
    s = out["scalars"].tolist()
    (out["n_primitive_types"], out["n_motif_types_used"],
     out["n_motif_types_vocab"], out["n_descriptors"], out["n_atoms"],
     out["n_entries"], out["n_motif_occurrences"],
     out["n_oov_motif_occurrences"]) = s
    out["n_oov_motif_types"] = int(out["oov_keys"].size)
    out["root_count_histogram"] = {int(k): int(v) for k, v in out["root_hist"].tolist()}
    out["n_mol"] = int(out["allowed_rows"].size)
    return out


# ---------------------------------------------------------------------------
# sparse aggregation helpers
# ---------------------------------------------------------------------------


def aggregation_matrices(inv: dict[str, Any]) -> dict[int, Any]:
    """CSR matrices S_k (n_atoms x n_descriptors): rooted weighted composition."""
    import scipy.sparse as sp

    n_atoms = int(inv["n_atoms"])
    rows = np.repeat(np.arange(n_atoms, dtype=np.int64), np.diff(inv["root_ptr"]))
    out = {}
    for k in (1, 2, 3, 4):
        m = inv["ent_order"] == k
        S = sp.coo_matrix((inv["ent_w"][m], (rows[m], inv["ent_desc"][m])),
                          shape=(n_atoms, int(inv["n_descriptors"])))
        S.sum_duplicates()
        out[k] = S.tocsr()
    return out


def counts_matrix(inv: dict[str, Any]) -> tuple[Any, np.ndarray]:
    """Sparse molecule x type counts over the unrooted inventory types."""
    import scipy.sparse as sp

    n_mol = int(inv["n_mol"])
    types = np.asarray(inv["type_id"], np.int64)
    idx = {int(t): i for i, t in enumerate(types.tolist())}
    m = np.repeat(np.arange(n_mol, dtype=np.int64), np.diff(inv["type_count_ptr"]))
    t = np.asarray([idx[int(x)] for x in inv["type_count_type"]], np.int64)
    Cm = sp.coo_matrix((inv["type_count_n"], (m, t)),
                       shape=(n_mol, types.size)).tocsr()
    Cm.sum_duplicates()
    return Cm, types


def rooted_expansion_matrix(inv: dict[str, Any]) -> Any:
    """Sparse type x descriptor matrix R[type, desc] = sum over roots of w."""
    import scipy.sparse as sp

    n_types = int(inv["type_id"].size)
    n_desc = int(inv["n_descriptors"])
    m = np.repeat(np.arange(n_types, dtype=np.int64), np.diff(inv["type_ptr"]))
    R = sp.coo_matrix((inv["type_w"], (m, inv["type_desc"])),
                      shape=(n_types, n_desc)).tocsr()
    R.sum_duplicates()
    return R


def bag_sums(inv: dict[str, Any]) -> dict[str, np.ndarray]:
    """Independent bag sums per molecule, in *count space* (multiply by E later).

    Returns a_sum[m,k,d] = sum over unrooted objects of order k of
    count * sum_roots w*1[d] and m_sum[m,k] = number of objects of order k.
    """
    Cm, _ = counts_matrix(inv)
    R = rooted_expansion_matrix(inv)
    n_mol = int(inv["n_mol"])
    n_desc = int(inv["n_descriptors"])
    a_sum = np.zeros((n_mol, 4, n_desc), np.float64)
    m_sum = np.zeros((n_mol, 4), np.float64)
    Cm = Cm.tocoo()
    Rd = R.toarray()
    for m, t, c in zip(Cm.row, Cm.col, Cm.data):
        k = int(inv["type_order"][int(t)]) - 1
        a_sum[m, k] += float(c) * Rd[t]
        m_sum[m, k] += float(c)
    return {"a": a_sum, "m": m_sum}


# ---------------------------------------------------------------------------
# signatures (label-free local composition identity)
# ---------------------------------------------------------------------------


def root_signatures(inv: dict[str, Any]) -> tuple[np.ndarray, list[tuple]]:
    """Exact label-free per-root signature: interned tuple of (order, desc, w)."""
    n_atoms = int(inv["n_atoms"])
    table: dict[tuple, int] = {}
    sig = np.zeros(n_atoms, np.int64)
    entries = []
    for a in range(n_atoms):
        lo, hi = int(inv["root_ptr"][a]), int(inv["root_ptr"][a + 1])
        t = tuple(sorted((int(inv["ent_order"][j]), int(inv["ent_desc"][j]),
                          round(float(inv["ent_w"][j]), 6))
                         for j in range(lo, hi)))
        j = table.get(t)
        if j is None:
            j = len(entries)
            table[t] = j
            entries.append(t)
        sig[a] = j
    return sig, entries


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def signature_support(inv: dict[str, Any]) -> dict[str, Any]:
    """Label-free exact local-composition signature support (protocol §10.1)."""
    rows = L.rows()
    allowed = inv["allowed_rows"]
    atom_mol = inv["atom_mol"]
    scaf = L.scaffolds()[allowed]
    n_mol = int(inv["n_mol"])
    sig, entries = root_signatures(inv)
    pos = {int(r): i for i, r in enumerate(allowed.tolist())}
    fit_atoms = np.isin(atom_mol, [pos[int(r)] for r in rows["fit"].tolist()])
    fit_sig = sig[fit_atoms]
    fit_scaf_of_atom = scaf[atom_mol[fit_atoms]]
    seen = set(np.unique(fit_sig).tolist())
    mol_seen = np.zeros(n_mol, np.float64)
    for m in range(n_mol):
        a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
        mol_seen[m] = np.mean([int(x) in seen for x in sig[a0:a1].tolist()])
    # support of every D_fit signature: molecules and scaffolds
    mol_sup: dict[int, set] = {}
    scaf_sup: dict[int, set] = {}
    mol_of_atom = atom_mol[fit_atoms]
    for s_id, m, sc in zip(fit_sig.tolist(), mol_of_atom.tolist(),
                           fit_scaf_of_atom.tolist()):
        mol_sup.setdefault(int(s_id), set()).add(int(m))
        scaf_sup.setdefault(int(s_id), set()).add(str(sc))
    support = {int(k): {"molecules": len(v), "scaffolds": len(scaf_sup[int(k)])}
               for k, v in mol_sup.items()}
    per_split = {}
    for s in ("fit", "check", "train", "valid"):
        idx = np.isin(allowed, rows[s])
        unseen = 1.0 - mol_seen[idx]
        per_split[s] = {
            "n_molecules": int(idx.sum()),
            "unseen_local_composition_root_mass": float(unseen.mean()),
            "molecules_with_any_unseen": int(np.sum(unseen > 0)),
        }
    counts = np.asarray([support[s]["molecules"] for s in support], np.float64)
    return {
        "n_unique_root_signatures": int(len(entries)),
        "n_root_signatures_df_it": int(len(seen)),
        "n_seen_signatures_common_ge3_molecules": int(np.sum(counts >= 3)),
        "n_seen_signatures_rare_lt3_molecules": int(np.sum(counts < 3)),
        "n_seen_signatures_single_molecule": int(np.sum(counts == 1)),
        "seen_signature_molecule_support_median": float(np.median(counts)) if counts.size else 0.0,
        "seen_signature_scaffold_support_median": float(np.median(
            [v["scaffolds"] for v in support.values()])) if support else 0.0,
        "per_split": per_split,
        "interpretation": ("signature = exact multiset of (order, rooted content id, weight) "
                           "over the roots of one atom; it describes the discrete input the "
                           "model actually uses and does not guarantee graph isomorphism"),
    }


def inventory_statistics(inv: dict[str, Any]) -> dict[str, Any]:
    """Support/coverage/OOV statistics of the real inventory (label-free)."""
    lip = L.C.lipo()
    rows = L.rows()
    allowed = inv["allowed_rows"]
    n_mol = int(inv["n_mol"])
    split_masks = {s: np.isin(allowed, rows[s]) for s in ("fit", "check", "train", "valid")}
    order_counts = {}
    for k in (1, 2, 3, 4):
        type_ids = inv["type_id"][inv["type_order"] == k]
        order_counts[str(k)] = int(round(float(np.sum(
            inv["type_count_n"][np.isin(inv["type_count_type"], type_ids)]))))
    n_occ = float(inv["n_motif_occurrences"])
    n_oov = float(inv["n_oov_motif_occurrences"])
    ac = np.asarray(inv["mol_atom_cov"], np.float64)
    bc = np.asarray(inv["mol_bond_cov"], np.float64)
    by_split = {}
    for s in ("fit", "check", "train", "valid"):
        mask = split_masks[s]
        by_split[s] = {
            "n_molecules": int(mask.sum()),
            "motif_atom_coverage_mean": float(ac[mask].mean()),
            "motif_bond_coverage_mean": float(bc[mask].mean()),
        }
    return {
        "n_molecules": n_mol,
        "n_atoms": int(inv["n_atoms"]),
        "n_bonds": int(np.sum([int(lip.n_bonds[int(r)]) for r in allowed.tolist()])),
        "n_primitive_types": int(inv["n_primitive_types"]),
        "n_motif_types_used": int(inv["n_motif_types_used"]),
        "n_motif_types_vocab": int(inv["n_motif_types_vocab"]),
        "n_motif_occurrences": int(inv["n_motif_occurrences"]),
        "n_oov_motif_occurrences": int(inv["n_oov_motif_occurrences"]),
        "n_oov_motif_types": int(inv["n_oov_motif_types"]),
        "oov_motif_mass": float(n_oov / max(1.0, n_occ + n_oov)),
        "n_rooted_objects": int(inv["n_entries"]),
        "n_unique_rooted_content": int(inv["n_descriptors"]),
        "order_object_counts": order_counts,
        "root_count_histogram": inv["root_count_histogram"],
        "per_split_coverage": by_split,
        "note": ("motif types are the frozen FULL size-3/4 vocabulary; all used types "
                 "appear in D_fit by construction. OOV mass is real size-3/4 occurrences "
                 "whose FULL type is outside the frozen vocabulary and is therefore unused."),
    }
