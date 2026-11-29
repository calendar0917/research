"""Phase A — real structure-to-structure semantics from the frozen FULL canonical keys.

Builds, from the canonical keys only (no labels, no SMILES):

* the exact unlabelled topology group of every FULL type;
* the coarse-parent matrix ``P``;
* the masked local-attribute descriptor matrix and its cosine matrix ``M``;
* ``S_REAL = 0.5 P + 0.5 M``;
* the fixed RANDOM permutations inside (topology group x support bin) cells;
* full structural statistics and a semantic-null design report.
"""

from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402


def masked_descriptors() -> dict:
    """All atom-mask and bond-mask canonical descriptors of every FULL type."""
    S = K.structures()
    desc_index: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    types: list[int] = []
    # per-structure list of (type, position, descriptor id, descriptor key)
    per_structure: list[list[tuple[int, int, int, str]]] = []
    n_atom = np.zeros(K.N_FULL, dtype=np.int64)
    n_bond = np.zeros(K.N_FULL, dtype=np.int64)
    for s in range(K.N_FULL):
        attrs = S.attrs(s)
        edges = S.edges(s)
        local: list[tuple[int, int, int, str]] = []
        # atom masks
        for v in range(attrs.shape[0]):
            a2 = attrs.copy()
            a2[v, list(K.NONCOARSE_ATOM_COLS)] = K.MASK_ATOM
            key = ("A", repr(K.canon_key(a2, edges)))
            if key not in desc_index:
                desc_index[key] = len(desc_index)
                types.append(0)
            local.append((0, v, desc_index[key], key[1]))
            n_atom[s] += 1
        # bond masks
        for e_i in range(len(edges)):
            e2 = list(edges)
            i, j, battr = edges[e_i]
            b2 = list(battr)
            for c in K.NONCOARSE_BOND_COLS:
                b2[c] = K.MASK_BOND
            e2[e_i] = (i, j, tuple(b2))
            key = ("B", repr(K.canon_key(attrs, e2)))
            if key not in desc_index:
                desc_index[key] = len(desc_index)
                types.append(1)
            local.append((1, e_i, desc_index[key], key[1]))
            n_bond[s] += 1
        per_structure.append(local)
        counts = Counter(d for _, _, d, _ in local)
        for d, c in counts.items():
            rows.append(s)
            cols.append(d)
            vals.append(float(c))
    n_desc = len(desc_index)
    Z = K.sp.csr_matrix((np.asarray(vals), (np.asarray(rows), np.asarray(cols))),
                        shape=(K.N_FULL, n_desc))
    return {"Z": Z, "desc_index": desc_index, "per_structure": per_structure,
            "types": np.asarray(types, dtype=np.int8), "n_atom": n_atom, "n_bond": n_bond}


def describe_pair(S, s: int, t: int, common_key: str, pos_s: int, pos_t: int, type_: int) -> dict:
    a_s, a_t = S.attrs(s), S.attrs(t)
    e_s, e_t = S.edges(s), S.edges(t)
    out = {
        "s": int(s), "t": int(t), "same_parent": bool(S.parent[s] == S.parent[t]),
        "semantic_type": "atom-mask" if type_ == 0 else "bond-mask",
        "n_nodes": [int(a_s.shape[0]), int(a_t.shape[0])],
        "n_edges": [len(e_s), len(e_t)],
        "node_attributes_s": [list(map(int, r)) for r in a_s],
        "node_attributes_t": [list(map(int, r)) for r in a_t],
        "edge_attributes_s": [list(map(int, e[2])) for e in e_s],
        "edge_attributes_t": [list(map(int, e[2])) for e in e_t],
        "masked_position_s": int(pos_s), "masked_position_t": int(pos_t),
        "masked_full_attribute_tuple_s": list(map(int, a_s[pos_s])),
        "masked_full_attribute_tuple_t": list(map(int, a_t[pos_t])),
        "masked_descriptor": common_key,
    }
    if type_ == 0:
        out["masked_noncoarse_s"] = [int(a_s[pos_s, c]) for c in K.NONCOARSE_ATOM_COLS]
        out["masked_noncoarse_t"] = [int(a_t[pos_t, c]) for c in K.NONCOARSE_ATOM_COLS]
    else:
        out["masked_noncoarse_s"] = [int(e_s[pos_s][2][c]) for c in K.NONCOARSE_BOND_COLS]
        out["masked_noncoarse_t"] = [int(e_t[pos_t][2][c]) for c in K.NONCOARSE_BOND_COLS]
    return out


def main() -> None:
    t0 = time.perf_counter()
    S = K.structures()
    R = K.rows()
    fit, fold = R["fit"], R["fold"]

    md = masked_descriptors()
    Z = md["Z"]
    row_norm = np.sqrt(np.asarray(Z.multiply(Z).sum(axis=1)).ravel())
    singleton_rows = np.nonzero(row_norm == 0)[0]
    # a structure with no legal masked descriptor gets a singleton unit descriptor
    if singleton_rows.size:
        extra = K.sp.csr_matrix((np.ones(singleton_rows.size),
                                 (singleton_rows, np.arange(singleton_rows.size) + Z.shape[1])),
                                shape=(K.N_FULL, Z.shape[1] + singleton_rows.size))
        Z = K.sp.hstack([Z, extra], format="csr")
        row_norm = np.sqrt(np.asarray(Z.multiply(Z).sum(axis=1)).ravel())
        md["singleton_rows"] = singleton_rows.astype(np.int64)
    Zn = K.sp.diags(1.0 / np.where(row_norm > 0, row_norm, 1.0)) @ Z
    M = np.asarray((Zn @ Zn.T).todense(), dtype=np.float64)
    np.fill_diagonal(M, 1.0)

    parent = S.parent
    P = (parent[:, None] == parent[None, :]).astype(np.float64)
    Sreal = 0.5 * P + 0.5 * M

    # ---- verification --------------------------------------------------------
    def psd(a: np.ndarray, tol: float = 1e-10) -> tuple[bool, float]:
        w = np.linalg.eigvalsh((a + a.T) / 2.0)
        return bool(w.min() >= -tol * max(1.0, float(w.max()))), float(w.min())

    psd_M, min_M = psd(M)
    psd_P, min_P = psd(P)
    psd_S, min_S = psd(Sreal)
    off = ~np.eye(K.N_FULL, dtype=bool)
    m_off = M[off]
    within_parent = (parent[:, None] == parent[None, :]) & off
    m_within_off = M[within_parent]
    cross_parent_off = (~(parent[:, None] == parent[None, :])) & off
    n_cross_support = int((M[cross_parent_off] > 1e-12).sum())

    fam_sizes = Counter(parent.tolist())
    deg_fam = sorted(fam_sizes.values(), reverse=True)
    off_nonzero = int((m_off > 1e-12).sum() // 2)
    n_with_donor = int((((M > 1e-12).sum(axis=1) - 1) > 0).sum())

    # parent-family composition by topology group
    fam_topos = defaultdict(set)
    for s in range(K.N_FULL):
        fam_topos[int(parent[s])].add(int(S.topo_id[s]))

    # pair examples: strongest within-family non-zero fine relations
    pairs: list[dict] = []
    order = np.argsort(-M[within_parent]) if within_parent.any() else np.array([], dtype=int)
    # recover (s,t) coordinates of the strongest masked-similarity pairs
    coords = np.argwhere((M > 0.0) & within_parent)
    coords = coords[np.argsort(-M[coords[:, 0], coords[:, 1]])]
    seen: set[tuple[int, int]] = set()
    for (s, t) in coords:
        if s >= t or (int(s), int(t)) in seen:
            continue
        seen.add((int(s), int(t)))
        # find a shared descriptor id and its masked positions
        row_s = {d: (ty, pos) for ty, pos, d, _ in md["per_structure"][s]}
        row_t = {d: (ty, pos) for ty, pos, d, _ in md["per_structure"][t]}
        shared = sorted(set(row_s) & set(row_t))
        if not shared:
            continue
        d = shared[0]
        ty, pos_s = row_s[d]
        _, pos_t = row_t[d]
        key_str = [k for k in md["desc_index"] if md["desc_index"][k] == d][0][1]
        rec = describe_pair(S, int(s), int(t), key_str, pos_s, pos_t, ty)
        rec["M"] = float(M[s, t])
        rec["P"] = float(P[s, t])
        rec["parent"] = int(parent[s])
        rec["topology_group"] = S.topo_names[int(S.topo_id[s])]
        rec["coarse_key"] = repr(S.coarse_keys[int(parent[s])])
        pairs.append(rec)
        if len(pairs) >= 6:
            break

    # strongest cross-parent semantic relation (should be impossible)
    cross_max = float(M[cross_parent_off].max()) if cross_parent_off.any() else 0.0

    # ---- per-fold permutations and support ----------------------------------
    perm_payload: dict[str, np.ndarray] = {}
    support_payload: dict[str, np.ndarray] = {}
    cell_info: dict[str, dict] = {}
    for f in sorted(np.unique(fold)):
        tr = fit[fold != f]
        sup = K.support(tr)
        h = sup["h_full"]
        m = sup["m_full"]
        support_payload[f"h_full_fold{int(f)}"] = h
        support_payload[f"m_full_fold{int(f)}"] = m
        support_payload[f"h_coarse_fold{int(f)}"] = sup["h_coarse"]
        support_payload[f"m_coarse_fold{int(f)}"] = sup["m_coarse"]
        cell_info[f"fold{int(f)}"] = K.cell_report(h, S.topo_id)
        for seed in (0, 1, 2):
            perm_payload[f"perm_fold{int(f)}_seed{seed}"] = K.make_perm(h, S.topo_id, seed)
    support_payload["topo_id"] = S.topo_id
    support_payload["parent"] = S.parent
    np.savez_compressed(K.RUNS / "permutations.npz", **perm_payload)
    np.savez_compressed(K.RUNS / "support_and_folds.npz", **support_payload,
                        fit=fit, check=R["check"], valid=R["valid"], train=R["train"],
                        test=R["test"], fold=fold, y=K.y(),
                        n_atoms=np.asarray(K.A.n_atoms(), dtype=np.float64))

    np.savez_compressed(
        K.RUNS / "semantics.npz",
        P=P.astype(np.float32), M=M.astype(np.float32), S=Sreal.astype(np.float32),
        desc_indptr=Z.indptr, desc_indices=Z.indices, desc_data=Z.data,
        desc_types=md["types"], n_desc=np.array([Z.shape[1]]),
        n_atom_masks=md["n_atom"], n_bond_masks=md["n_bond"],
        singleton_rows=md.get("singleton_rows", np.zeros(0, dtype=np.int64)),
    )
    # descriptor identity map (explicit reconstruction)
    K.write_json(K.RUNS / "semantic_descriptor_index.json", {
        "n_descriptors": int(Z.shape[1]),
        "type_of_descriptor": md["types"].tolist(),
        "descriptor_keys": [k for k, _ in sorted(md["desc_index"].items(), key=lambda kv: kv[1])],
        "column_of_descriptor": {str(v): int(v) for v in range(Z.shape[1])},
        "rule": K.FROZEN["semantics"]["mask"]["rule"],
        "note": "u_s = z_s/||z_s||, M = U U^T; descriptors are counted, atom-mask and "
                "bond-mask keys are kept in separate namespaces",
    })
    identity = {
        "n_full": K.N_FULL, "n_coarse": K.N_COARSE,
        "full_index": list(range(K.N_FULL)),
        "full_key": [repr(k) for k in S.full_keys],
        "coarse_parent_index": S.parent.tolist(),
        "coarse_parent_key": [repr(S.coarse_keys[int(p)]) for p in S.parent],
        "topology_group_id": S.topo_id.tolist(),
        "topology_group_name": [S.topo_names[int(g)] for g in S.topo_id],
        "full_family_id": S.family.tolist(),
        "n_nodes": S.n_nodes.tolist(), "n_edges": S.n_edges.tolist(),
        "design_sha256": S.design_sha256,
    }
    K.write_json(K.RUNS / "canonical_key_identity.json", identity)

    stats = {
        "round_id": K.ROUND_ID, "seed": K.SEED,
        "n_full": K.N_FULL, "n_coarse": K.N_COARSE,
        "n_topology_groups": S.n_topo,
        "topology_groups": {S.topo_names[g]: {
            "gid": int(g), "n_full_types": int(S.topo_groups[g].size),
            "n_coarse_parents": int(len(set(int(parent[s]) for s in S.topo_groups[g])))}
            for g in sorted(S.topo_groups)},
        "n_coarse_families_with_full": int(len(fam_sizes)),
        "coarse_family_sizes": {"max": int(max(deg_fam)), "median": float(np.median(deg_fam)),
                                "mean": float(np.mean(deg_fam)), "n_singleton_families": int(sum(1 for v in deg_fam if v == 1)),
                                "top10": deg_fam[:10], "histogram": dict(sorted(Counter(deg_fam).items()))},
        "parent_matrix": {"n_offdiag_ones": int((P[off] > 0).sum() // 2),
                          "row_sum_min": float(P.sum(1).min()), "row_sum_max": float(P.sum(1).max())},
        "mask_descriptors": {
            "n_descriptors": int(Z.shape[1]),
            "n_atom_masks_total": int(md["n_atom"].sum()),
            "n_bond_masks_total": int(md["n_bond"].sum()),
            "n_atom_masks_per_structure": {"min": int(md["n_atom"].min()), "max": int(md["n_atom"].max())},
            "n_bond_masks_per_structure": {"min": int(md["n_bond"].min()), "max": int(md["n_bond"].max())},
            "n_structures_with_no_descriptor": int(len(md.get("singleton_rows", []))),
            "n_structures_with_bond_mask": int((md["n_bond"] > 0).sum()),
        },
        "similarity": {
            "M_offdiag_nonzero_pairs": off_nonzero,
            "M_offdiag_density": float(off_nonzero / (K.N_FULL * (K.N_FULL - 1) / 2)),
            "M_within_parent_offdiag_pairs": int(within_parent.sum() // 2),
            "M_within_parent_nonzero_pairs": int((M[within_parent] > 1e-12).sum() // 2),
            "M_within_parent_nonzero_fraction": float((M[within_parent] > 1e-12).mean()) if within_parent.any() else None,
            "M_cross_parent_max": cross_max,
            "M_cross_parent_nonzero_pairs": n_cross_support,
            "M_offdiag_value_quantiles_nonzero": np.quantile(m_within_off[m_within_off > 1e-12],
                                                             [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).tolist()
            if (m_within_off > 1e-12).any() else None,
            "isolated_full_types_M": int(K.N_FULL - n_with_donor),
            "isolated_fraction_M": float((K.N_FULL - n_with_donor) / K.N_FULL),
            "full_types_with_sharable_neighbour": n_with_donor,
            "M_support_subset_of_P_support": bool(cross_max == 0.0),
            "structural_reason": ("a masked descriptor keeps every coarse attribute, so two "
                                  "structures can only match if their coarse-attributed graphs are "
                                  "isomorphic, i.e. they have the same COARSE parent; M can only "
                                  "re-weight inside a coarse family, never create a cross-family relation"),
        },
        "PSD": {"P": {"psd": psd_P, "min_eig": min_P}, "M": {"psd": psd_M, "min_eig": min_M},
                "S_REAL": {"psd": psd_S, "min_eig": min_S},
                "diag_max_deviation": {"P": float(np.abs(np.diag(P) - 1).max()),
                                       "M": float(np.abs(np.diag(M) - 1).max()),
                                       "S_REAL": float(np.abs(np.diag(Sreal) - 1).max())}},
        "S_REAL_row_sums": {"min": float(Sreal.sum(1).min()), "median": float(np.median(Sreal.sum(1))),
                            "max": float(Sreal.sum(1).max())},
        "pair_examples": pairs,
        "random_cells": cell_info,
        "hashes": {"semantics_sha256": K.sha256_file(K.RUNS / "semantics.npz"),
                   "descriptor_index_sha256": K.sha256_file(K.RUNS / "semantic_descriptor_index.json"),
                   "permutations_sha256": K.sha256_file(K.RUNS / "permutations.npz"),
                   "identity_sha256": K.sha256_file(K.RUNS / "canonical_key_identity.json")},
        "wall_clock_seconds": time.perf_counter() - t0,
    }
    K.write_json(K.ANALYSIS / "semantic_graph_statistics.json", stats)

    # ---- semantic null design verification (matrices + cells; kernels in phase C)
    null = {"round_id": K.ROUND_ID, "seed": K.SEED, "per_fold": {}, "permutation_seeds": [0, 1, 2]}
    for f in sorted(np.unique(fold)):
        tr = fit[fold != f]
        sup = K.support(tr)
        h = sup["h_full"]
        binv = K.support_bin(h)
        base = Sreal
        rec: dict = {"cell_report": cell_info[f"fold{int(f)}"], "seeds": {}}
        for seed in (0, 1, 2):
            perm = perm_payload[f"perm_fold{int(f)}_seed{seed}"]
            moved = int((perm != np.arange(K.N_FULL)).sum())
            Sp = base[np.ix_(perm, perm)]
            d_off = Sp[off] - base[off]
            near_keep = []
            for s in range(K.N_FULL):
                row = base[s].copy()
                row[s] = -1.0
                for k in (1, 3, 5):
                    top = np.argsort(-row)[:k]
                    near_keep.append(float(np.mean(Sp[s, top] > 1e-12)))
            cold = h == 0
            rare = (h >= 1) & (h <= 5)
            seen = h > 5
            donor = {}
            for label, mask_sel in (("COLD", cold), ("RARE", rare)):
                ss = np.nonzero(mask_sel)[0]
                if ss.size == 0:
                    donor[label] = {"n_types": 0}
                    continue
                n_real = (base[np.ix_(ss, np.nonzero(seen)[0])] > 1e-12).sum(1)
                n_rand = (Sp[np.ix_(ss, np.nonzero(seen)[0])] > 1e-12).sum(1)
                donor[label] = {
                    "n_types": int(ss.size),
                    "n_types_with_seen_donor_real": int((n_real > 0).sum()),
                    "n_types_with_seen_donor_random": int((n_rand > 0).sum()),
                    "mean_seen_donor_mass_real": float(n_real.mean()),
                    "mean_seen_donor_mass_random": float(n_rand.mean()),
                    "n_types_losing_all_seen_donors": int(((n_real > 0) & (n_rand == 0)).sum()),
                }
            rec["seeds"][str(seed)] = {
                "moved_full_types": moved,
                "moved_fraction": float(moved / K.N_FULL),
                "nonzero_offdiag_relations_real": int((base[off] > 1e-12).sum()),
                "nonzero_offdiag_relations_changed": int((np.abs(d_off) > 1e-12).sum()),
                "changed_fraction_of_real_nonzero": float((np.abs(d_off) > 1e-12).sum() /
                                                          max(int((base[off] > 1e-12).sum()), 1)),
                "offdiag_frobenius_difference": float(np.sqrt(np.mean(d_off ** 2))),
                "offdiag_relative_frobenius_difference": float(np.sqrt(np.mean(d_off ** 2)) /
                                                               max(np.sqrt(np.mean(base[off] ** 2)), 1e-30)),
                "real_neighbour_retention_topk": {"top1": float(np.mean(near_keep[0::3])),
                                                  "top3": float(np.mean(near_keep[1::3])),
                                                  "top5": float(np.mean(near_keep[2::3]))},
                "donor_connections": donor,
                "support_bin_sizes": {str(b): int((binv == b).sum()) for b in range(len(K.BINS))},
            }
        null["per_fold"][f"fold{int(f)}"] = rec
    K.write_json(K.ANALYSIS / "semantic_null_verification.json", null)

    print(f"phaseA: n_desc={Z.shape[1]} off_nonzero={off_nonzero} "
          f"isolated={K.N_FULL - n_with_donor} cross_parent_max={cross_max:.3g} "
          f"({time.perf_counter() - t0:.1f}s)")
    print("families", stats["coarse_family_sizes"])
    print("null", {f: {s: v["moved_full_types"] for s, v in null["per_fold"][f]["seeds"].items()}
                   for f in null["per_fold"]})


if __name__ == "__main__":
    main()
