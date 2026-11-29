"""Route B -- reference-addressed role fields.

For a query ``G`` and a frozen landmark ``H`` with a legal map ``pi`` the field is
indexed by the *canonical addresses* of ``H`` (never by a summary type):

atom field (9 per landmark atom)
    mapped flag, full-attribute agreement fraction (0..1), all-9-columns-equal flag,
    number of physical bonds from the matched query atom to *unmapped* query atoms,
    and that count split by the 5 frozen bond-type categories.

bond field (5 per landmark physical bond)
    both endpoints mapped, the three per-column attribute equalities, exactly one
    endpoint mapped.

occurrence field (4 per landmark FULL occurrence)
    matched-node fraction, matched-internal-edge fraction, whole occurrence preserved
    flag, full-attribute-equal node fraction.

The occurrence field is the only part that can distinguish two occurrences of the same
FULL type at different positions; ``B-ROLE-C-ERASE`` replaces it by the within-
(landmark, type) mean, keeping the type's total match level while destroying which
position was matched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K

BOND_TYPES = 5
ATOM_FIELDS = 3 + 1 + BOND_TYPES
BOND_FIELDS = 1 + 3 + 1
OCC_FIELDS = 4


def landmark_layout(landmarks: np.ndarray) -> dict[str, Any]:
    """Field slices of every landmark (atom / bond / occurrence blocks)."""
    blocks = []
    offset = 0
    for li, lm in enumerate(np.asarray(landmarks, dtype=np.int64).tolist()):
        g = C.graph(int(lm))
        n_atoms, n_bonds, n_occ = g.n, len(g.canon_edges), g.n_occ
        a0 = offset
        b0 = a0 + ATOM_FIELDS * n_atoms
        c0 = b0 + BOND_FIELDS * n_bonds
        end = c0 + OCC_FIELDS * n_occ
        blocks.append({"landmark_index": li, "landmark_row": int(lm),
                       "atom_slice": [a0, b0], "bond_slice": [b0, c0],
                       "occ_slice": [c0, end], "n_atoms": n_atoms, "n_bonds": n_bonds,
                       "n_occ": n_occ,
                       "occ_type": [int(k) for k in g.occ_key],
                       "occ_size": [len(x) for x in g.occ_nodes],
                       "canon_atom_ids": [int(v) for v in g.canon_order]})
        offset = end
    return {"blocks": blocks, "dim": offset,
            "atom_fields": ATOM_FIELDS, "bond_fields": BOND_FIELDS, "occ_fields": OCC_FIELDS}


_ADJ: dict[int, list[list[tuple[int, tuple]]]] = {}


def adj_list(g: C.GraphObject) -> list[list[tuple[int, tuple]]]:
    hit = _ADJ.get(g.row if g.row >= 0 else id(g))
    if hit is not None:
        return hit
    adj: list[list[tuple[int, tuple]]] = [[] for _ in range(g.n)]
    for (i, j), b in g.bond_full_of.items():
        if i < j:
            adj[i].append((j, b))
            adj[j].append((i, b))
    _ADJ[g.row if g.row >= 0 else id(g)] = adj
    return adj


def _atom_field(q: C.GraphObject, qa: int | None, ha: tuple, q_adj) -> list[float]:
    """Role field of one landmark canonical atom under the map (see module docstring)."""
    if qa is None:
        return [0.0, 0.0, 0.0, 0.0] + [0.0] * BOND_TYPES
    qa_row = q.atoms_full[qa]
    eq = 0
    for c in range(9):
        if qa_row[c] == ha[c]:
            eq += 1
    unm = 0
    counts = [0.0] * BOND_TYPES
    for (j, b) in q_adj[qa]:
        unm += 1
        bt = int(b[0])
        counts[bt if 0 <= bt < BOND_TYPES else 0] += 1.0
    return [1.0, eq / 9.0, 1.0 if eq == 9 else 0.0, float(unm)] + counts


def _bond_field(q: C.GraphObject, hb: tuple, qi: int | None, qj: int | None) -> list[float]:
    if qi is not None and qj is not None:
        qbf = q.bond_full_of.get((qi, qj))
        if qbf is None:
            return [1.0, 0.0, 0.0, 0.0, 0.0]
        return [1.0, 1.0 if qbf[0] == hb[0] else 0.0, 1.0 if qbf[1] == hb[1] else 0.0,
                1.0 if qbf[2] == hb[2] else 0.0, 0.0]
    if qi is not None or qj is not None:
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    return [0.0, 0.0, 0.0, 0.0, 0.0]


def _occ_field(q: C.GraphObject, h: C.GraphObject, oid: int, inv_map: dict[int, int]) -> list[float]:
    """Occurrence field of landmark occurrence ``oid`` (nodes are canonical slots)."""
    nodes = h.occ_nodes[oid]
    n = len(nodes)
    n_mapped = 0
    eq = 0
    for s in nodes:
        qa = inv_map.get(h.canon_order[s])
        if qa is not None:
            n_mapped += 1
            if q.atoms_full[qa] == h.atoms_full[h.canon_order[s]]:
                eq += 1
    pedges = h.occ_edges[oid]
    n_e = 0
    n_e_matched = 0
    for (a, b) in pedges:
        n_e += 1
        qa = inv_map.get(h.canon_order[a])
        qb = inv_map.get(h.canon_order[b])
        if qa is not None and qb is not None:
            e = q.bond_full_of.get((qa, qb))
            if e is not None and e == h.bond_full_of.get((h.canon_order[a], h.canon_order[b])):
                n_e_matched += 1
    full = 1.0 if (n_mapped == n and eq == n and n_e_matched == n_e) else 0.0
    return [n_mapped / max(n, 1), n_e_matched / max(n_e, 1), full, eq / max(n, 1)]


def role_matrix(cache: dict[str, np.ndarray], rows: Sequence[int], landmarks: np.ndarray,
                tag: str, layout: dict[str, Any] | None = None,
                occurrences: bool = True) -> np.ndarray:
    """Role field matrix (len(rows), layout['dim']) for the ``tag`` map of every pair."""
    layout = landmark_layout(landmarks) if layout is None else layout
    lm = np.asarray(landmarks, dtype=np.int64)
    L = int(lm.size)
    rows = np.asarray(list(rows), dtype=np.int64)
    X = np.zeros((rows.size, layout["dim"]), dtype=np.float32)
    graphs: dict[int, C.GraphObject] = {}

    def g(row: int) -> C.GraphObject:
        obj = graphs.get(int(row))
        if obj is None:
            obj = C.graph(int(row))
            graphs[int(row)] = obj
        return obj

    lm_graphs = [g(int(x)) for x in lm.tolist()]
    for ri, row in enumerate(rows.tolist()):
        q = g(int(row))
        q_adj = adj_list(q)
        q_atoms = q.atoms_full
        for li in range(L):
            block = layout["blocks"][li]
            idx = int(row) * L + li
            h = lm_graphs[li]
            pairs = K.map_of(cache, idx, tag)
            inv_map = {int(v): int(u) for (u, v) in pairs}
            a0, b0 = block["atom_slice"]
            if inv_map:
                canon = h.canon_order
                atoms_h = h.atoms_full
                for s in range(block["n_atoms"]):
                    qa = inv_map.get(canon[s])
                    X[ri, a0 + ATOM_FIELDS * s: a0 + ATOM_FIELDS * (s + 1)] = _atom_field(
                        q, qa, atoms_h[canon[s]], q_adj)
            if block["n_bonds"]:
                bb = block["bond_slice"][0]
                canon = h.canon_order
                for e, (i, j, hb) in enumerate(h.canon_edges):
                    X[ri, bb + BOND_FIELDS * e: bb + BOND_FIELDS * (e + 1)] = _bond_field(
                        q, hb, inv_map.get(canon[i]), inv_map.get(canon[j]))
            if occurrences and block["n_occ"]:
                c0 = block["occ_slice"][0]
                for oid in range(block["n_occ"]):
                    X[ri, c0 + OCC_FIELDS * oid: c0 + OCC_FIELDS * (oid + 1)] = _occ_field(
                        q, h, oid, inv_map)
    return X


def occ_group_ids(layout: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Group id of every occurrence field (landmark, FULL type) + the column index map."""
    cols = []
    groups = []
    meta = []
    gid = 0
    for block in layout["blocks"]:
        c0, c1 = block["occ_slice"]
        local: dict[int, int] = {}
        for oid, key in enumerate(block["occ_type"]):
            if key not in local:
                local[key] = gid
                meta.append({"group": gid, "landmark_index": block["landmark_index"],
                             "landmark_row": block["landmark_row"], "full_type": int(key),
                             "n_occurrences": sum(1 for t in block["occ_type"] if t == key)})
                gid += 1
            base = c0 + OCC_FIELDS * oid
            for f in range(OCC_FIELDS):
                cols.append(base + f)
                groups.append(local[key])
    return np.asarray(cols, dtype=np.int64), np.asarray(groups, dtype=np.int64), meta


def erase_roles(X: np.ndarray, layout: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Broadcast each occurrence field to its within-(landmark, type) mean."""
    cols, groups, meta = occ_group_ids(layout)
    out = X.copy()
    if cols.size == 0:
        return out, {"n_groups": 0}
    sub = X[:, cols]
    n_groups = int(groups.max()) + 1
    for gid in range(n_groups):
        sel = np.where(groups == gid)[0]
        if sel.size == 0:
            continue
        means = sub[:, sel].mean(axis=1, keepdims=True)
        out[:, cols[sel]] = means
    changed = int((np.abs(out - X) > 0).sum())
    frob = float(np.linalg.norm(out - X))
    base = float(np.linalg.norm(X))
    sizes = [m["n_occurrences"] for m in meta]
    return out, {"n_groups": n_groups, "n_occurrence_columns": int(cols.size),
                 "n_changed_values": changed,
                 "frobenius_difference": frob,
                 "relative_frobenius": frob / base if base > 0 else None,
                 "frac_groups_with_repeats": float(np.mean([s > 1 for s in sizes])) if sizes else 0.0,
                 "frac_occurrence_fields_in_repeated_groups": float(np.mean(
                     [m["n_occurrences"] > 1 for m in meta for _ in range(m["n_occurrences"])]))
                 if meta else 0.0,
                 "group_size_summary": {"n": len(sizes),
                                        "median": float(np.median(sizes)) if sizes else 0,
                                        "max": int(max(sizes)) if sizes else 0}}
