"""Asset identity audit and structural mask planning (no labels are touched).

Two jobs:

``audit_identity`` -- prove, per molecule and per atom, that the rooted-key
cache used by ``zinc_composition_transfer_v1`` and the LCRC-A feature cache
describe the *same* graphs with the *same* atom ordering.  Length equality is
explicitly not accepted as evidence.

``build_plan`` -- turn the frozen support sets into the routing masks used by
every branch, and check the pre-declared support gates.  Construction uses
atom types, bond types, graph topology and frozen keys only; no target value,
no model output and no query label enters it.

Rooted radius-2 keys (``k2``) are atom-type + bond-type + nested radius-1
content signatures, not exact canonical labelled-subgraph identities.  Every
artefact written here says so.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import sct_common as S

NULL_SUPPORT_BAND = 1.0

KEY_SEMANTICS = (
    "k2(v) = (atom_type(v), sorted((bond_type(v,u), k1(u)) for u in N(v))) with "
    "k1(u) = (atom_type(u), sorted((bond_type(u,w), atom_type(w)) for w in N(u))); "
    "a rooted radius-2 content signature, NOT an exact canonical labelled subgraph identity"
)


# ---------------------------------------------------------------------------
# rooted keys recomputed from the LCRC graph (independent builder)
# ---------------------------------------------------------------------------

def lcrc_graphs(cache: dict):
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    at = np.asarray(cache["atom_type"], dtype=np.int64)
    bi = np.asarray(cache["bond_index"], dtype=np.int64)
    bt = np.asarray(cache["bond_type"], dtype=np.int64)
    for i in range(int(cache["n_molecules"])):
        a0, a1 = int(ap[i]), int(ap[i + 1])
        b0, b1 = int(bp[i]), int(bp[i + 1])
        cats = at[a0:a1]
        adj: list[list[tuple[int, int]]] = [[] for _ in range(len(cats))]
        for (u, v), t in zip(bi[b0:b1], bt[b0:b1]):
            u, v, t = int(u), int(v), int(t)
            adj[u].append((v, t))
            adj[v].append((u, t))
        for a in adj:
            a.sort()
        yield i, a0, a1, cats, adj


def recompute_keys(cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """k1/k2 tuples per atom occurrence, rebuilt from the LCRC graph."""
    k1_out: list[tuple] = []
    k2_out: list[tuple] = []
    for _i, _a0, _a1, cats, adj in lcrc_graphs(cache):
        n = len(cats)
        k1_local = [
            (int(cats[v]), tuple(sorted((t, int(cats[u])) for u, t in adj[v])))
            for v in range(n)
        ]
        for v in range(n):
            k1_out.append(k1_local[v])
            k2_out.append((int(cats[v]), tuple(sorted((t, k1_local[u]) for u, t in adj[v]))))
    return k1_out, k2_out


# ---------------------------------------------------------------------------
# identity audit
# ---------------------------------------------------------------------------

def audit_identity(*, verbose: bool = True) -> dict:
    keys = S.load_zct_keys()
    sup = S.load_support()
    train = S.load_lcrc_train()
    out: dict = {"key_semantics": KEY_SEMANTICS, "checks": {}, "assets": {}}

    out["assets"]["keys_npz"] = S.require_file(S.ZCT_KEYS)
    out["assets"]["support_npz"] = S.require_file(S.ZCT_SUPPORT)
    out["assets"]["lcrc_train"] = S.require_file(S.LCRC_TRAIN)
    out["assets"]["zct_manifest_sha256"] = S.sha256_file(S.ZCT_MANIFEST)
    manifest = S.read_json(S.ZCT_MANIFEST)
    out["zct_manifest_sizes"] = manifest["sizes"]
    out["zct_manifest_n_target_keys"] = manifest["n_target_keys"]

    out["assets"]["observed"] = dict(S.OBSERVED)   # content fingerprints + expected values
    if verbose:
        S.log("[audit] recomputing rooted keys from the LCRC graph")
    k1_t, k2_t = recompute_keys(train)

    ap = np.asarray(train["atom_ptr"], dtype=np.int64)
    bp = np.asarray(train["bond_ptr"], dtype=np.int64)
    n_atoms_tot = int(ap[-1])
    atom_k1 = np.asarray(keys["atom_key1"], dtype=np.int64)[:n_atoms_tot]
    atom_k2 = np.asarray(keys["atom_key2"], dtype=np.int64)[:n_atoms_tot]

    # (1) one-to-one correspondence between recomputed tuples and stored ids
    tup2id_k1: dict[tuple, int] = {}
    tup2id_k2: dict[tuple, int] = {}
    id_consistent = True
    first_conflict = None
    for i, (t1, t2) in enumerate(zip(k1_t, k2_t)):
        for tup, kid, which, table in ((t2, int(atom_k2[i]), "k2", tup2id_k2),
                                       (t1, int(atom_k1[i]), "k1", tup2id_k1)):
            prev = table.get(tup)
            if prev is None:
                table[tup] = kid
            elif prev != kid:
                id_consistent = False
                if first_conflict is None:
                    first_conflict = {"atom": int(i), "which": which, "prev": prev, "now": kid,
                                      "tuple": repr(tup)[:200]}
    injective = (len({int(v) for v in tup2id_k1.values()}) == len(tup2id_k1)
                 and len({int(v) for v in tup2id_k2.values()}) == len(tup2id_k2))
    out["checks"]["rooted_key_bijection"] = {
        "ok": bool(id_consistent and injective),
        "n_distinct_tuples_k1": int(len(tup2id_k1)),
        "n_distinct_tuples_k2": int(len(tup2id_k2)),
        "n_distinct_stored_ids_k1": int(len(np.unique(atom_k1))),
        "n_distinct_stored_ids_k2": int(len(np.unique(atom_k2))),
        "id_function_of_tuple": bool(id_consistent),
        "tuple_function_of_id": bool(injective),
        "first_conflict": first_conflict,
    }

    # (2) k1 must be a function of k2 (the ZCT claim, re-checked here)
    k2_to_k1: dict[tuple, tuple] = {}
    k1_of_k2_ok = True
    for t1, t2 in zip(k1_t, k2_t):
        prev = k2_to_k1.get(t2)
        if prev is None:
            k2_to_k1[t2] = t1
        elif prev != t1:
            k1_of_k2_ok = False
    out["checks"]["k1_is_function_of_k2"] = {"ok": bool(k1_of_k2_ok)}

    # (3) per-molecule atom counts vs the key cache
    sizes_keys = np.asarray(keys["n_atoms_per_mol"], dtype=np.int64)
    sizes_lcrc = np.diff(ap)
    out["checks"]["atom_counts"] = {
        "ok": bool(np.array_equal(sizes_keys[:10000], sizes_lcrc)),
        "n_molecules": 10000,
        "n_atoms_total_keys_train_slice": int(np.asarray(keys["mol_k2_off"])[10000]),
        "n_atoms_total_lcrc": n_atoms_tot,
        "max_abs_diff": int(np.max(np.abs(sizes_keys[:10000] - sizes_lcrc))),
    }

    # (4) per-molecule unique key sets (the exact object the masks use)
    mol_k2_off = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    mism = 0
    mism_examples = []
    for i in range(10000):
        a0, a1 = int(ap[i]), int(ap[i + 1])
        mine = np.unique(atom_k2[a0:a1])
        theirs = np.unique(mol_k2[mol_k2_off[i]:mol_k2_off[i + 1]])
        if not np.array_equal(mine, theirs):
            mism += 1
            if len(mism_examples) < 5:
                mism_examples.append(int(i))
    out["checks"]["per_molecule_key_sets"] = {
        "ok": bool(mism == 0), "n_mismatched_molecules": int(mism), "examples": mism_examples,
    }

    # (5) graph-level identity against the frozen P3 object cache
    p3 = train["meta"]["object_source"]
    obs, p3_src = S.L.D.load_p3_objects("train")
    p3_shas = S.read_json(S.ZCT / "cache" / "keys_meta.json")["source_cache_meta"]["train"]["object_source"]["sha256"]
    n_mol = min(len(obs), 10000)
    atom_mismatch = 0
    bond_index_mismatch = 0
    bond_type_mismatch = 0
    type_mismatch = 0
    global_mismatch = 0
    atom_type = np.asarray(train["atom_type"], dtype=np.int64)
    bond_index = np.asarray(train["bond_index"], dtype=np.int64)
    bond_type = np.asarray(train["bond_type"], dtype=np.int64)
    p3_g = []
    lc_g = np.asarray(train["global"], dtype=np.float32)
    examples: list[dict] = []
    for i, obj in enumerate(obs[:n_mol]):
        a0, a1 = int(ap[i]), int(ap[i + 1])
        b0, b1 = int(bp[i]), int(bp[i + 1])
        if int(obj.n_atoms) != int(a1 - a0):
            atom_mismatch += 1
            if len(examples) < 5:
                examples.append({"mol": i, "kind": "n_atoms", "p3": int(obj.n_atoms), "lcrc": int(a1 - a0)})
            continue
        if not np.array_equal(np.asarray(obj.bond_index, dtype=np.int64), bond_index[b0:b1]):
            bond_index_mismatch += 1
            if len(examples) < 5:
                examples.append({"mol": i, "kind": "bond_index"})
            continue
        if not np.array_equal(np.asarray(obj.bond_type, dtype=np.int64), bond_type[b0:b1]):
            bond_type_mismatch += 1
            if len(examples) < 5:
                examples.append({"mol": i, "kind": "bond_type"})
            continue
        p3_type = np.asarray(obj.atom_feat, dtype=np.float32)[:, :21].argmax(1)
        if not np.array_equal(p3_type, atom_type[a0:a1]):
            type_mismatch += 1
            if len(examples) < 5:
                examples.append({"mol": i, "kind": "atom_type"})
            continue
        p3_g.append(np.asarray(obj.global_feat, dtype=np.float32))
    if p3_g:
        p3g = np.stack(p3_g, 0)
        global_mismatch = int(np.sum(np.abs(p3g - lc_g[:len(p3_g)]).max(1) > 1e-6))
    out["checks"]["p3_object_cache_identity"] = {
        "ok": bool(atom_mismatch == bond_index_mismatch == bond_type_mismatch
                   == type_mismatch == 0 and global_mismatch == 0 and n_mol == 10000),
        "n_molecules_compared": int(n_mol),
        "n_atoms_compared": int(ap[n_mol]),
        "n_atoms_total": n_atoms_tot,
        "n_atoms_tail_uncovered": int(n_atoms_tot - ap[n_mol]),
        "n_atom_count_mismatch": int(atom_mismatch),
        "n_bond_index_mismatch": int(bond_index_mismatch),
        "n_bond_type_mismatch": int(bond_type_mismatch),
        "n_atom_type_mismatch": int(type_mismatch),
        "n_global_feature_mismatch": int(global_mismatch),
        "max_abs_global_diff": float(np.abs(p3g - lc_g[:len(p3g)]).max()) if p3_g else None,
        "p3_object_source_sha256_in_lcrc_meta": p3["sha256"],
        "p3_object_source_sha256_observed_now": p3_src["sha256"],
        "p3_object_source_sha256_in_zct_keys_meta": p3_shas,
        "same_source_file": bool(p3["sha256"] == p3_shas == p3_src["sha256"]),
        "atom_type_check": "argmax(atom_feat[:, :21]) of the P3 object equals LCRC atom_type",
        "examples": examples,
    }
    del obs

    # (6) support-set structure and mutual exclusion
    sets = {k: np.asarray(sup[k], dtype=np.int64)
            for k in ("H", "q_target", "q_background", "monitor", "d_plus", "d_minus", "b_rows")}
    # only the five disjoint set families are mutually exclusive by construction;
    # H = Q_target u D_plus is a union, so its overlaps are expected and checked
    # separately.
    names = ["q_target", "q_background", "monitor", "d_plus", "d_minus", "b_rows"]
    overlap = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n = int(np.intersect1d(sets[names[i]], sets[names[j]]).size)
            overlap[f"{names[i]}~{names[j]}"] = n
    union = np.unique(np.concatenate([sets[k] for k in names]))
    h_union = np.union1d(sets["q_target"], sets["d_plus"])
    out["checks"]["support_sets"] = {
        "ok": bool(all(v == 0 for v in overlap.values()) and union.size == 10000
                   and np.array_equal(h_union, np.sort(sets["H"]))
                   and int(np.intersect1d(union, sets["H"]).size) == int(sets["H"].size)),
        "sizes": {k: int(v.size) for k, v in sets.items()},
        "pairwise_overlap": overlap,
        "n_rows_covered": int(union.size),
        "H_equals_q_target_union_d_plus": bool(np.array_equal(h_union, np.sort(sets["H"]))),
        "manifest_sizes": manifest["sizes"],
    }

    # (7) target-key / query-support identity (third independent source)
    tgt = np.asarray(sup["target_keys"], dtype=np.int64)
    man_keys = np.asarray(sorted(int(k) for k in manifest["target_keys"]), dtype=np.int64)
    out["checks"]["target_keys"] = {
        "ok": bool(np.array_equal(np.sort(tgt), man_keys) and tgt.size == 90),
        "n_target_keys": int(tgt.size),
        "manifest_n": int(man_keys.size),
    }
    # rows of Q/M must carry no target key (structure-only re-verification)
    has_target = np.zeros(10000, dtype=bool)
    for m in sets["H"]:
        a0, a1 = int(ap[m]), int(ap[m + 1])
        if np.isin(atom_k2[a0:a1], tgt).any():
            has_target[m] = True
    out["checks"]["q_and_m_target_free"] = {
        "ok": None,  # set below
        "n_H_rows_with_target": int(has_target[sets["H"]].sum()),
        "n_q_target_with_target": int(has_target[sets["q_target"]].sum()),
        "n_q_background_with_target": int(has_target[sets["q_background"]].sum()),
        "n_monitor_with_target": int(has_target[sets["monitor"]].sum()),
        "n_d_plus_with_target": int(has_target[sets["d_plus"]].sum()),
        "n_d_minus_with_target": int(has_target[sets["d_minus"]].sum()),
        "n_b_with_target": int(has_target[sets["b_rows"]].sum()),
    }
    out["checks"]["q_and_m_target_free"]["ok"] = bool(
        out["checks"]["q_and_m_target_free"]["n_q_background_with_target"] == 0
        and out["checks"]["q_and_m_target_free"]["n_monitor_with_target"] == 0
        and out["checks"]["q_and_m_target_free"]["n_b_with_target"] == 0
        and out["checks"]["q_and_m_target_free"]["n_d_minus_with_target"] == 0
    )

    # (8) duplicate-graph audit inside / across the sets
    def graph_sig(m: int) -> bytes:
        a0, a1 = int(ap[m]), int(ap[m + 1])
        b0, b1 = int(bp[m]), int(bp[m + 1])
        return (np.asarray(train["atom_type"])[a0:a1].tobytes()
                + np.asarray(train["bond_index"])[b0:b1].tobytes()
                + np.asarray(train["bond_type"])[b0:b1].tobytes()
                + np.asarray(train["atom_feat"])[a0:a1].tobytes())

    sig_of = {m: graph_sig(m) for m in range(10000)}
    by_sig: dict[bytes, list[int]] = {}
    for m, s in sig_of.items():
        by_sig.setdefault(s, []).append(m)
    dup_sets = {}
    for name, rows in sets.items():
        rs = set(int(r) for r in rows)
        dups = sum(1 for s, ms in by_sig.items() if len(ms) > 1 and rs & set(ms))
        dup_sets[name] = int(dups)
    cross = 0
    for s, ms in by_sig.items():
        if len(ms) < 2:
            continue
        memberships = {nm for nm, rows in sets.items() for m in ms if m in set(int(r) for r in rows)}
        if len(memberships) > 1:
            cross += 1
    out["checks"]["duplicate_graphs"] = {
        "n_distinct_graph_signatures": int(len(by_sig)),
        "n_duplicate_groups": int(sum(1 for ms in by_sig.values() if len(ms) > 1)),
        "rows_with_a_duplicate_inside_own_set": dup_sets,
        "n_signature_groups_spanning_two_sets": int(cross),
        "note": ("exact byte-level graph signature (atom types, bond index/type, atom features); "
                 "identical signatures inside one set are legitimate isomers/graph duplicates"),
    }

    all_ok = all(v.get("ok") for v in out["checks"].values() if isinstance(v, dict) and "ok" in v)
    out["all_ok"] = bool(all_ok)
    return out


# ---------------------------------------------------------------------------
# routing plan
# ---------------------------------------------------------------------------

def _degrees(cache: dict) -> np.ndarray:
    """Unweighted atom degree, per atom occurrence (cache bond_index is per-molecule)."""
    bi = np.asarray(cache["bond_index"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    deg = np.zeros(int(ap[-1]), dtype=np.int64)
    for m in range(int(cache["n_molecules"])):
        a0, a1 = int(ap[m]), int(ap[m + 1])
        b0, b1 = int(bp[m]), int(bp[m + 1])
        local = bi[b0:b1]
        deg[a0:a1] = np.bincount(local.reshape(-1), minlength=a1 - a0)
    return deg


def build_plan(*, verbose: bool = True) -> dict:
    """Fix ``D``, per-molecule target/non-target root occurrences and the two NULLs.

    Label-blind and prediction-blind: only structure, frozen keys and RNG seeds
    enter.  Gates are the pre-registered support gates of PROTOCOL.md §3.3.
    """
    keys = S.load_zct_keys()
    sup = S.load_support()
    train = S.load_lcrc_train()
    ap = np.asarray(train["atom_ptr"], dtype=np.int64)
    atom_k1 = np.asarray(keys["atom_key1"], dtype=np.int64)
    atom_k2 = np.asarray(keys["atom_key2"], dtype=np.int64)
    atom_type = np.asarray(train["atom_type"], dtype=np.int64)
    deg = _degrees(train)

    # official-train molecule support of every rooted key (structure only)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    mol_k2_off = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    key_support = np.bincount(mol_k2[mol_k2_off[0]:mol_k2_off[10000]],
                              minlength=int(keys["n_key2"])).astype(np.float64)
    log_key_support = np.log1p(key_support)

    H = np.asarray(sup["H"], dtype=np.int64)
    tgt_keys = np.sort(np.asarray(sup["target_keys"], dtype=np.int64))
    d_plus = np.sort(np.asarray(sup["d_plus"], dtype=np.int64))
    q_target = np.sort(np.asarray(sup["q_target"], dtype=np.int64))
    tgt_set = set(int(k) for k in tgt_keys)
    parent_ok = all(int(atom_k1[a]) >= 0 for a in range(int(ap[-1])))

    # ---- per-donor root occurrence inventory --------------------------------
    per_mol: dict[int, dict] = {}
    feasible: list[int] = []
    infeasible: list[dict] = []
    for m in d_plus.tolist():
        a0, a1 = int(ap[m]), int(ap[m + 1])
        k2 = atom_k2[a0:a1]
        tgt = np.flatnonzero(np.isin(k2, tgt_keys))
        non = np.flatnonzero(~np.isin(k2, tgt_keys))
        rec = {"mol": int(m), "n_roots": int(a1 - a0), "n_target": int(tgt.size), "n_non_target": int(non.size)}
        if tgt.size == 0 or non.size < tgt.size:
            infeasible.append(rec)
            continue
        per_mol[int(m)] = {
            "tgt": tgt.astype(np.int64),
            "non": non.astype(np.int64),
            "k1": atom_k1[a0:a1],
            "type": atom_type[a0:a1],
            "deg": deg[a0:a1],
            "lsup": log_key_support[k2],
        }
        feasible.append(int(m))
    D = np.asarray(sorted(feasible), dtype=np.int64)

    # ---- NULL matching: lexicographic min-cost assignment ----------------
    # Priority 1 k1 parent, 2 root atom type, 3 degree: binary, weights 8/4/2
    # so the ordering is strict.  Priority 4 is a *banded* rarity proximity
    # term, floor(|log1p(sup_t) - log1p(sup_c)| / NULL_SUPPORT_BAND) in
    # {0,1,2,...}; the band keeps the term weaker than any of the first three
    # while still removing the worst rare-vs-common mismatch.  A 0.9 uniform
    # jitter breaks exact ties, which is why NULL0 and NULL1 are two genuinely
    # different draws instead of one deterministic control.  Everything here is
    # label-blind and prediction-blind: atom types, bond types, graph topology,
    # frozen rooted keys and fixed RNG seeds only.
    nulls = {}
    null_stats = {}
    for arm, seed in (("NULL0", 20261206), ("NULL1", 20261207)):
        rng = np.random.default_rng(int(seed))
        picks: list[np.ndarray] = []
        k1_hit = type_hit = deg_hit = 0
        n_pairs = 0
        sup_d = []
        for m in D.tolist():
            rec = per_mol[m]
            t, c = rec["tgt"], rec["non"]
            cost = (8.0 * (rec["k1"][t][:, None] != rec["k1"][c][None, :])
                    + 4.0 * (rec["type"][t][:, None] != rec["type"][c][None, :])
                    + 2.0 * (rec["deg"][t][:, None] != rec["deg"][c][None, :]))
            d = np.abs(rec["lsup"][t][:, None] - rec["lsup"][c][None, :])
            cost = cost + np.floor(d / NULL_SUPPORT_BAND)
            cost = cost + 0.9 * rng.random(cost.shape)
            ri, ci = _assign(cost)
            sel = np.sort(c[ci])
            picks.append(sel)
            n_pairs += len(ri)
            k1_hit += int((rec["k1"][t][ri] == rec["k1"][c][ci]).sum())
            type_hit += int((rec["type"][t][ri] == rec["type"][c][ci]).sum())
            deg_hit += int((rec["deg"][t][ri] == rec["deg"][c][ci]).sum())
            sup_d.append(float(np.abs(rec["lsup"][t][ri] - rec["lsup"][c][ci]).mean()))
        nulls[arm] = picks
        null_stats[arm] = {
            "seed": int(seed),
            "n_pairs": int(n_pairs),
            "k1_parent_match_rate": float(k1_hit / max(n_pairs, 1)),
            "atom_type_match_rate": float(type_hit / max(n_pairs, 1)),
            "degree_match_rate": float(deg_hit / max(n_pairs, 1)),
            "mean_matched_log1p_support_distance": float(np.mean(sup_d)) if sup_d else 0.0,
        }

    # ---- support gates -----------------------------------------------------
    sup_target_keys_in_D = sorted({int(k) for m in D.tolist() for k in np.unique(atom_k2[ap[m]:ap[m + 1]]).tolist()
                                   if k in tgt_set})
    q_cov = sum(1 for m in q_target.tolist()
                if set(np.unique(atom_k2[ap[m]:ap[m + 1]]).tolist()) & set(sup_target_keys_in_D))
    gates = {
        "donor_fraction": {
            "value": float(len(D) / len(d_plus)), "threshold": 0.80,
            "ok": bool(len(D) >= 0.80 * len(d_plus)),
        },
        "target_key_coverage": {
            "value": float(len(sup_target_keys_in_D) / len(tgt_keys)), "threshold": 0.70,
            "ok": bool(len(sup_target_keys_in_D) >= 0.70 * len(tgt_keys)),
        },
        "q_target_coverage": {
            "value": float(q_cov / len(q_target)), "threshold": 0.80,
            "ok": bool(q_cov >= 0.80 * len(q_target)),
        },
    }
    gates["all_ok"] = bool(all(g["ok"] for g in gates.values() if isinstance(g, dict)))

    # ---- how different are the two NULLs ----------------------------------
    diff_mols = 0
    diff_frac = []
    for i, m in enumerate(D.tolist()):
        a = set(nulls["NULL0"][i].tolist())
        b = set(nulls["NULL1"][i].tolist())
        d = len(a ^ b)
        if d:
            diff_mols += 1
        diff_frac.append(d / max(len(a | b), 1))
    null_stats["NULL0_vs_NULL1"] = {
        "n_molecules_with_any_difference": int(diff_mols),
        "mean_symmetric_difference_fraction": float(np.mean(diff_frac)) if diff_frac else 0.0,
        "max_symmetric_difference_fraction": float(np.max(diff_frac)) if diff_frac else 0.0,
    }

    # ---- rooted-key support distribution of the selected occurrences ------
    def support_profile(occurrence_lists) -> dict:
        vals = []
        keys_seen: set[int] = set()
        for i, m in enumerate(D.tolist()):
            a0 = int(ap[m])
            k = atom_k2[a0 + occurrence_lists[i]]
            vals.append(key_support[k])
            keys_seen.update(int(x) for x in k.tolist())
        v = np.concatenate(vals) if vals else np.zeros(0)
        return {
            "n_occurrences": int(v.size),
            "n_distinct_keys": int(len(keys_seen)),
            "molecule_support_quantiles": {str(q): float(np.percentile(v, q)) for q in (5, 10, 25, 50, 75, 90, 95)}
            if v.size else {},
            "molecule_support_mean": float(v.mean()) if v.size else 0.0,
            "molecule_support_max": float(v.max()) if v.size else 0.0,
        }

    tgt_occ = [per_mol[m]["tgt"] for m in D.tolist()]
    sup_profile = {
        "TARGET": support_profile(tgt_occ),
        "NULL0": support_profile(nulls["NULL0"]),
        "NULL1": support_profile(nulls["NULL1"]),
    }

    # ---- per-donor occurrence arrays --------------------------------------
    def flat(pick_lists) -> tuple[np.ndarray, np.ndarray]:
        vals = np.concatenate([p for p in pick_lists]) if pick_lists else np.zeros(0, np.int64)
        off = np.concatenate([[0], np.cumsum([len(p) for p in pick_lists])]).astype(np.int64)
        return vals.astype(np.int64), off

    tgt_flat, tgt_off = flat([per_mol[m]["tgt"] for m in D.tolist()])
    null0_flat, null0_off = flat(nulls["NULL0"])
    null1_flat, null1_off = flat(nulls["NULL1"])

    plan = {
        "D": D,
        "tgt_local": tgt_flat, "tgt_off": tgt_off,
        "null0_local": null0_flat, "null0_off": null0_off,
        "null1_local": null1_flat, "null1_off": null1_off,
        "n_target_per_mol": np.asarray([len(per_mol[m]["tgt"]) for m in D.tolist()], dtype=np.int64),
    }
    S.ensure_dir(S.CACHE)
    path = S.CACHE / "plan.npz"
    np.savez_compressed(path, **plan)

    # per-key / per-molecule support bookkeeping (structure only)
    key_rows = []
    for k in tgt_keys.tolist():
        n_donor = sum(1 for m in D.tolist() if k in set(np.unique(atom_k2[ap[m]:ap[m + 1]]).tolist()))
        n_query = sum(1 for m in q_target.tolist() if k in set(np.unique(atom_k2[ap[m]:ap[m + 1]]).tolist()))
        n_occ = sum(int((atom_k2[ap[m]:ap[m + 1]] == k).sum()) for m in D.tolist())
        key_rows.append({"key": int(k), "n_D_molecules": int(n_donor),
                         "n_Q_target_molecules": int(n_query),
                         "n_D_occurrences": int(n_occ),
                         "supervised_in_D": bool(n_occ > 0)})

    per_mol_rows = []
    for i, m in enumerate(D.tolist()):
        rec = per_mol[m]
        per_mol_rows.append({
            "row": int(m), "n_roots": int(rec["tgt"].size + rec["non"].size),
            "n_target": int(rec["tgt"].size), "n_non_target": int(rec["non"].size),
            "null0_selected": int(len(nulls["NULL0"][i])), "null1_selected": int(len(nulls["NULL1"][i])),
            "n_distinct_target_keys": int(len(set(atom_k2[ap[m]:ap[m + 1]][rec["tgt"]].tolist()))),
        })

    out = {
        "key_semantics": KEY_SEMANTICS,
        "n_target_keys": int(len(tgt_keys)),
        "n_d_plus": int(len(d_plus)),
        "n_D": int(len(D)),
        "D_rows": [int(m) for m in D.tolist()],
        "D_rows_sha256": S.sha256_array(D),
        "infeasible_donors": infeasible[:50],
        "n_infeasible_donors": int(len(infeasible)),
        "n_target_occurrences_total": int(tgt_flat.size),
        "n_supervised_target_keys": int(len(sup_target_keys_in_D)),
        "gates": gates,
        "null_stats": null_stats,
        "support_profile": sup_profile,
        "plan_npz": S.track_rel(path),
        "plan_npz_sha256": S.sha256_file(path),
        "per_donor": per_mol_rows,
        "per_key_support": key_rows,
        "k1_available_for_all_atoms": bool(parent_ok),
        "n_roots_total_D": int(sum(r["n_roots"] for r in per_mol_rows)),
        "verdict": "SUFFICIENT_ROUTING_SUPPORT" if gates["all_ok"] else "INSUFFICIENT_ROUTING_SUPPORT",
        "created": S.now(),
        "git_commit": S.git_commit(),
    }
    if verbose:
        S.log(f"[plan] |D_plus|={len(d_plus)} |D|={len(D)} "
              f"target_occ={tgt_flat.size} keys_in_D={len(sup_target_keys_in_D)} "
              f"q_cov={gates['q_target_coverage']['value']:.3f} -> {out['verdict']}")
    return out


def _assign(cost: np.ndarray):
    """Min-cost assignment of all rows (rows <= cols), deterministic."""
    from scipy.optimize import linear_sum_assignment

    ri, ci = linear_sum_assignment(cost)
    order = np.argsort(ri)
    return np.asarray(ri)[order], np.asarray(ci)[order]


def fingerprint() -> dict:
    """Report asset fingerprints without asserting them (diagnostic only).

    The round's gates compare *content*, not serialisation: a cache file that was
    re-saved by another torch build has a different file sha256 but the same
    content fingerprint, and the identity audit re-derives every key from the
    graph anyway.
    """
    import lc_data as LD

    out = {"lcrc_train": {"file_sha256": S.sha256_file(S.LCRC_TRAIN),
                          "expected_file_sha256": S.LCRC_TRAIN_SHA}}
    cache = LD.load_cache("train")
    out["lcrc_train"]["content_fingerprint"] = LD.content_fingerprint(cache)
    out["lcrc_train"]["expected_content_fingerprint"] = (
        "ded004e8a0c03af31413b0f8d0e8223d80c6ba424a2cbd34db42e16c9b85459b")
    out["lcrc_train"]["content_matches_frozen"] = bool(
        out["lcrc_train"]["content_fingerprint"] == out["lcrc_train"]["expected_content_fingerprint"])
    out["lcrc_train"]["meta"] = {k: cache["meta"].get(k) for k in
                                 ("feature_version", "n_molecules", "created", "object_source",
                                  "labels_sha256")}
    out["lcrc_train"]["labels_sha256_observed"] = S.sha256_array(np.asarray(cache["labels"]))
    out["lcrc_train"]["expected_labels_sha256"] = "f0222d20f99c63e54c182a772824f34a570665e9d774eab5cf3407824435d30e"
    out["norm_fingerprint"] = LD.norm_fingerprint(S.load_norm())
    out["keys_file_sha256"] = S.sha256_file(S.ZCT_KEYS)
    out["support_file_sha256"] = S.sha256_file(S.ZCT_SUPPORT)
    out["environment"] = S.environment()
    out["git_commit"] = S.git_commit()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["identity", "plan", "all", "fingerprint"])
    args = ap.parse_args()
    S.ensure_dir(S.ANALYSIS)
    if args.stage == "fingerprint":
        out = fingerprint()
        S.write_json(S.ANALYSIS / "asset_fingerprint.json", out)
        S.log(out["lcrc_train"]["content_fingerprint"])
        return 0
    if args.stage in ("identity", "all"):
        ident = audit_identity()
        S.write_json(S.ANALYSIS / "support_audit.json", ident)
        S.log(f"[audit] all_ok={ident['all_ok']}")
        if not ident["all_ok"]:
            return 2
    if args.stage in ("plan", "all"):
        plan = build_plan()
        S.write_json(S.ANALYSIS / "mask_audit_plan.json", plan)
        if not plan["gates"]["all_ok"]:
            S.log("[plan] INSUFFICIENT_ROUTING_SUPPORT")
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
