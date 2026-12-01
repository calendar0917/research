"""Real coarse-parent families and the matched random null (SDLG phase G).

Families are *only* defined on the exact FULL columns that the frozen prediction
input actually uses.  A FULL type is eligible when its real coarse parent
(attribute-canonicalised projection of the attributed FULL key, exactly the
ASKL projection) contains at least two of those input FULL types.  Primitives,
original COARSE columns and singleton families keep plain L2.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import asrl_data as D

SUPPORT_BINS = ((1, 2), (3, 5), (6, 15), (16, 10 ** 9))
BIN_LABEL = {0: "1-2", 1: "3-5", 2: "6-15", 3: "16+"}


def support_bin(s: np.ndarray) -> np.ndarray:
    out = np.full(s.size, -1, np.int8)
    for i, (lo, hi) in enumerate(SUPPORT_BINS):
        out[(s >= lo) & (s <= hi)] = i
    return out


def full_input_block(b, use: str):
    """(start, ids) of the FULL block inside the flat reader column matrix."""
    ids = b.a_core_f if use == "core" else b.a_all_f
    return int(b.nP), np.asarray(ids, np.int64)


def distinct_scaffold_support(b, ids: np.ndarray) -> np.ndarray:
    rows = b.fit
    scaf = b.scaffold[rows]
    us = np.unique(scaf)
    inv = np.searchsorted(us, scaf)
    S = sp.csr_matrix((np.ones(rows.size), (inv, np.arange(rows.size))),
                      shape=(us.size, rows.size))
    present = (b.xF[rows][:, ids] > 0).astype(np.float32)
    M = S @ present
    return np.asarray((M > 0).sum(axis=0)).ravel().astype(np.int64)


def topology_key(b, fid: int) -> str:
    nodes, edges = D.key_parse(b.full_keys[fid])
    return repr(D.canon_key(nodes, edges, (), ()))


def family_stats(fam: np.ndarray) -> dict:
    elig = fam >= 0
    if not elig.any():
        return {"p": 0, "g": 0, "q": None, "size_dist": {}}
    u, c = np.unique(fam[elig], return_counts=True)
    p, g = int(elig.sum()), int(u.size)
    return {"p": p, "g": g, "q": float(p - g) / p,
            "size_dist": {str(int(k)): int(v) for k, v in zip(*np.unique(c, return_counts=True))},
            "sizes": c}


def within_family_attr_spread(b, ids: np.ndarray, fam: np.ndarray) -> float:
    """Mean normalised atom-attribute Hamming distance inside eligible families."""
    vals = []
    for f in np.unique(fam[fam >= 0]).tolist():
        members = ids[fam == f]
        if members.size < 2:
            continue
        attrs = []
        for m in members.tolist():
            nodes, _ = D.key_parse(b.full_keys[m])
            attrs.append(np.asarray(nodes, np.int64))
        for i in range(members.size):
            for j in range(i + 1, members.size):
                a, c = attrs[i], attrs[j]
                n = min(a.shape[0], c.shape[0])
                diff = float(np.mean(a[:n] != c[:n])) if n else 0.0
                vals.append(diff)
    return float(np.mean(vals)) if vals else float("nan")


def co_membership(fam: np.ndarray) -> list[frozenset]:
    out = []
    for f in fam.tolist():
        if f < 0:
            out.append(frozenset())
        else:
            out.append(frozenset(np.flatnonzero(fam == f).tolist()))
    return out


def null_assignment(fam: np.ndarray, strata: np.ndarray, seed: int = K.SEED) -> np.ndarray:
    """Permute family labels inside each (size, topology, support-bin) stratum."""
    rng = np.random.default_rng(seed)
    out = fam.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        if idx.size < 2:
            continue
        out[idx] = fam[idx][rng.permutation(idx.size)]
    return out


def intervention_audit(fam_real: np.ndarray, fam_null: np.ndarray) -> dict:
    elig = fam_real >= 0
    p = int(elig.sum())
    orig = co_membership(fam_real)
    new = co_membership(fam_null)
    changed = sum(1 for i in np.flatnonzero(elig) if orig[i] != new[i])
    pairs_o, pairs_n = set(), set()
    for i in range(fam_real.size):
        for j in range(i + 1, fam_real.size):
            if fam_real[i] >= 0 and fam_real[i] == fam_real[j]:
                pairs_o.add((i, j))
            if fam_null[i] >= 0 and fam_null[i] == fam_null[j]:
                pairs_n.add((i, j))
    retained = len(pairs_o & pairs_n) / len(pairs_o) if pairs_o else float("nan")
    broken = 1.0 - retained
    return {"eligible_types": p, "types_changed_fraction": changed / p if p else None,
            "real_same_family_pairs": len(pairs_o), "null_same_family_pairs": len(pairs_n),
            "original_pairs_retained": retained, "original_pairs_broken": broken,
            "frac_types_retaining_original_pair": (
                float(np.mean([orig[i] == new[i] for i in np.flatnonzero(elig)])) if p else None)}


def build(dataset: str, use: str, verbose: bool = True) -> dict:
    b = D.Bundle(dataset)
    start, ids = full_input_block(b, use)
    f2c = b.m2c[b.f2m]
    coarse = f2c[ids]
    support = distinct_scaffold_support(b, ids)
    sizes = b.full_order[ids].astype(np.int64)
    edges = b.raw["full_n_edges"][ids].astype(np.int64)
    topo = [topology_key(b, int(f)) for f in ids.tolist()]

    def stable_hash(text: str) -> int:
        return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(),
                              "little") & 0x7FFFFFFFFFFFFFFF

    topo_code = np.asarray([stable_hash(t) for t in topo], np.int64)
    binid = support_bin(support)
    strata = np.asarray([stable_hash(f"{int(a)}|{t}|{int(c)}")
                         for a, t, c in zip(sizes.tolist(), topo, binid.tolist())], np.int64)

    u, cnt = np.unique(coarse, return_counts=True)
    eligible_parents = set(u[cnt >= 2].tolist())
    fam = np.full(ids.size, -1, np.int64)
    pmap = {p: i for i, p in enumerate(sorted(eligible_parents))}
    for j, c in enumerate(coarse.tolist()):
        if c in eligible_parents:
            fam[j] = pmap[c]
    fam_null = null_assignment(fam, strata, seed=K.SEED)

    mass = np.asarray(b.xF[b.fit][:, ids].sum(axis=0)).ravel()
    elig = fam >= 0
    mol_support = np.asarray((b.xF[b.fit][:, ids] > 0).sum(axis=0)).ravel()
    stats = family_stats(fam)
    audit = {
        "dataset": dataset, "use": use, "n_input_full": int(ids.size),
        "family_stats": {k: v for k, v in stats.items() if k != "sizes"},
        "family_size_distribution": {str(int(k)): int(v) for k, v in
                                     zip(*np.unique(stats["sizes"], return_counts=True))}
        if stats["g"] else {},
        "eligible_fit_occurrence_mass_fraction": float(mass[elig].sum() / mass.sum()),
        "eligible_fit_rows": int(((b.xF[b.fit][:, ids][:, elig] > 0).sum(axis=1) > 0).sum()),
        "eligible_fit_scaffolds": int(len(np.unique(b.scaffold[b.fit][
            np.flatnonzero((b.xF[b.fit][:, ids][:, elig] > 0).sum(axis=1) > 0)]))),
        "median_scaffold_support_eligible": float(np.median(support[elig])),
        "median_molecule_support_eligible": float(np.median(mol_support[elig])),
        "within_family_atom_attr_hamming": within_family_attr_spread(b, ids, fam),
        "support_bin_counts": {BIN_LABEL[i]: int(((binid == i) & elig).sum())
                               for i in range(len(SUPPORT_BINS))},
        "null": intervention_audit(fam, fam_null),
        "family_count_matched": bool(np.array_equal(
            np.sort(np.bincount(fam[elig])), np.sort(np.bincount(fam_null[fam_null >= 0])))),
        "column_start": start,
    }
    out = K.ANALYSIS / f"group_assignments_{dataset}.npz"
    np.savez_compressed(out, ids=ids.astype(np.int64), fam_real=fam, fam_null=fam_null,
                        support=support, sizes=sizes, n_edges=edges,
                        topo_hash=topo_code, support_bin=binid, strata=strata,
                        fit_mass=mass)
    audit["asset"] = {"path": K.rel(out), "sha256": K.sha256_file(out)}
    if verbose:
        print(f"[families] {dataset}/{use}: p={stats['p']} g={stats['g']} "
              f"q={stats['q']:.4f} mass={audit['eligible_fit_occurrence_mass_fraction']:.3f} "
              f"changed={audit['null']['types_changed_fraction']:.3f} "
              f"pairs_broken={audit['null']['original_pairs_broken']:.3f}", flush=True)
    return audit


if __name__ == "__main__":
    import json

    dataset = sys.argv[1] if len(sys.argv) > 1 else "lipo"
    use = sys.argv[2] if len(sys.argv) > 2 else ("all" if dataset == "lipo" else "core")
    a = build(dataset, use)
    K.write_json(K.ANALYSIS / f"family_audit_{dataset}.json", a)
    print(json.dumps(a, indent=2, default=float))
