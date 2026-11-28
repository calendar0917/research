"""Lipo explicit structural inputs — the frozen MSDS enumeration definition on ogbg-mollipo.

Reuses ``msds_enum`` unchanged (attributed connected induced 2/3/4-node subgraphs and
chordless 5/6-cycles, exact typed canonical keys) and the frozen vocabulary rules:

    COARSE  Train molecules >= 20, Train scaffolds >= 5, <= 256 per family
    FULL    Train molecules >=  5, Train scaffolds >= 3, <= 1024 per family
    FULL requires its COARSE parent in the COARSE vocabulary

Values are ``count / sqrt(max(n_atoms,1))`` exactly as in the historical HIV design.
Everything fitted (vocabulary, sizes) uses the official Train rows only.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

import usk_common as K

sys.path.insert(0, str(K.MSDS / "code"))
import msds_enum as E  # noqa: E402

OUT_DESIGN = K.DATA / "lipo_design_cf_v1.npz"
OUT_META = K.ANALYSIS / "lipo_structures.json"
OUT_INSTANCES = K.DATA / "lipo_instances_v1.npz"
OUT_DESIGN_FIT = K.DATA / "lipo_design_cf_fitvocab_v1.npz"
OUT_META_FIT = K.ANALYSIS / "lipo_structures_fitvocab.json"

#: model-level atom columns and bond columns of the coarse projection (same as HIV)
COARSE_ATOM_COLUMNS = K.COARSE_ATOM_COLUMNS
COARSE_BOND_COLUMNS = K.COARSE_BOND_COLUMNS


class Mols:
    """Minimal adapter with the attributes ``msds_enum`` expects."""

    def __init__(self, lipo: K.Lipo) -> None:
        self.n_atoms = lipo.n_atoms
        self.atom_feat = lipo.atom_feat
        self.atom_offsets = lipo.atom_offsets
        self.bond_u = lipo.bond_u
        self.bond_v = lipo.bond_v
        self.bond_feat = lipo.bond_attr
        self.bond_offsets = lipo.bond_offsets
        self.scaffold = lipo.scaffold


def adjacency_maps(mols: Mols) -> list[dict[int, dict[int, tuple]]]:
    out: list[dict[int, dict[int, tuple]]] = []
    for g in range(int(mols.n_atoms.size)):
        lo, hi = int(mols.bond_offsets[g]), int(mols.bond_offsets[g + 1])
        m: dict[int, dict[int, tuple]] = {}
        for a, b, f in zip(mols.bond_u[lo:hi].tolist(), mols.bond_v[lo:hi].tolist(),
                           mols.bond_feat[lo:hi]):
            key = tuple(int(x) for x in f)
            m.setdefault(a, {})[b] = key
            m.setdefault(b, {})[a] = key
        out.append(m)
    return out


def molecule_keys(mols: Mols, adj: list[dict[int, dict[int, tuple]]], g: int,
                  granularity: str) -> list[tuple[int, tuple]]:
    lo, hi = int(mols.bond_offsets[g]), int(mols.bond_offsets[g + 1])
    inst = E.instances_for_molecule(int(mols.n_atoms[g]), mols.bond_u[lo:hi], mols.bond_v[lo:hi])
    out = []
    for fam_idx, nodes in inst:
        key = E.instance_key(mols, g, nodes, granularity=granularity, adjacency_map=adj[g])
        out.append((fam_idx, key))
    return out


_WORK: dict[str, Any] = {}


def _init_worker() -> None:
    lipo = K.Lipo()
    mols = Mols(lipo)
    _WORK["mols"] = mols
    _WORK["adj"] = adjacency_maps(mols)


def _worker(g: int) -> tuple[int, list[tuple[int, tuple]], list[tuple[int, tuple]]]:
    mols = _WORK["mols"]
    adj = _WORK["adj"]
    coarse = molecule_keys(mols, adj, g, "COARSE")
    full = molecule_keys(mols, adj, g, "FULL")
    return (g,
            [(f, k) for f, k in coarse],
            [(f, k) for f, k in full])


def build_vocab(per_mol: list[list[tuple[int, tuple]]], rows: np.ndarray, scaffolds: np.ndarray,
                granularity: str) -> dict[str, Any]:
    rules = K.FROZEN_VOCAB_RULES[granularity]
    fam_of: dict[tuple, int] = {}
    doc: Counter = Counter()
    scaf: Counter = Counter()
    scaf_seen: dict[tuple, set] = {}
    for g in rows:
        seen = set()
        for fam, key in per_mol[g]:
            fam_of.setdefault(key, fam)
            seen.add(key)
        for key in seen:
            doc[key] += 1
            scaf_seen.setdefault(key, set()).add(scaffolds[g])
    for key, s in scaf_seen.items():
        scaf[key] = len(s)
    cand = [k for k in doc if doc[k] >= rules["min_mol"] and scaf[k] >= rules["min_scaffold"]]
    # deterministic per-family cap: highest document frequency, then key asc
    by_family: dict[int, list[tuple]] = {}
    for k in sorted(cand):
        by_family.setdefault(fam_of[k], []).append(k)
    kept: list[tuple] = []
    per_family_counts: dict[str, int] = {}
    for fam_idx in range(len(K.FAMILIES)):
        pool = sorted(by_family.get(fam_idx, []), key=lambda k: (-doc[k], k))
        take = pool[:rules["max_per_family"]]
        per_family_counts[K.FAMILIES[fam_idx]] = len(take)
        kept.extend(take)
    kept_sorted = sorted(kept)
    return {"keys": kept_sorted, "family": {k: fam_of[k] for k in kept_sorted},
            "doc": {k: doc[k] for k in kept_sorted}, "scaffold": {k: scaf[k] for k in kept_sorted},
            "n_candidates": len(cand), "n_kept": len(kept_sorted),
            "per_family_kept": per_family_counts,
            "per_family_candidates": {K.FAMILIES[i]: len(v) for i, v in by_family.items()},
            "doc_all": doc, "family_all": fam_of}


def parent_key_of_full(full_key: tuple) -> tuple:
    """COARSE key of a FULL key: keep atomic number / formal charge / aromatic, bond type."""
    node_part, edge_part = full_key
    nodes = tuple(tuple(int(a[c]) for c in COARSE_ATOM_COLUMNS) for a in node_part)
    edges = tuple((int(e[0]), int(e[1]),
                   tuple(int(e[2][c]) for c in COARSE_BOND_COLUMNS)) for e in edge_part)
    return (nodes, edges)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 6))
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N molecules")
    ap.add_argument("--vocab-rows", choices=("train", "fit"), default="train",
                    help="rows used to fit the vocabulary (Train, or D_fit only)")
    args = ap.parse_args()
    K.DATA.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    lipo = K.Lipo()
    mols = Mols(lipo)
    n = lipo.n
    rows = lipo.rows
    scaffolds = lipo.scaffold
    todo = list(range(n if args.limit == 0 else min(n, args.limit)))
    print(f"[enum] molecules={len(todo)} workers={args.workers}", flush=True)

    per_co: list[list[tuple[int, tuple]]] = [[] for _ in range(n)]
    per_fu: list[list[tuple[int, tuple]]] = [[] for _ in range(n)]
    if args.workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.workers, initializer=_init_worker) as pool:
            for k, (g, coarse, full) in enumerate(pool.imap_unordered(_worker, todo, chunksize=16)):
                per_co[g] = coarse
                per_fu[g] = full
                if (k + 1) % 500 == 0:
                    print(f"[enum] {k + 1}/{len(todo)} {time.perf_counter() - t0:.0f}s", flush=True)
    else:
        _init_worker()
        for k, g in enumerate(todo):
            _, coarse, full = _worker(g)
            per_co[g] = coarse
            per_fu[g] = full
    enum_seconds = time.perf_counter() - t0
    print(f"[enum] instances done in {enum_seconds:.0f}s "
          f"coarse={sum(len(v) for v in per_co)} full={sum(len(v) for v in per_fu)}", flush=True)

    train = rows["train"]
    if args.vocab_rows == "fit":
        internal = np.load(K.DATA / "internal_splits.npz")
        train = np.asarray(internal["lipo_fit"], dtype=np.int64)
        globals()["OUT_DESIGN"] = OUT_DESIGN_FIT
        globals()["OUT_META"] = OUT_META_FIT
    vco = build_vocab(per_co, train, scaffolds, "COARSE")
    vfu = build_vocab(per_fu, train, scaffolds, "FULL")
    co_index = {k: i for i, k in enumerate(vco["keys"])}
    # FULL parent must exist in COARSE vocabulary
    fu_kept: list[tuple] = []
    fu_parent: dict[tuple, int] = {}
    for k in vfu["keys"]:
        p = parent_key_of_full(k)
        if p in co_index:
            fu_kept.append(k)
            fu_parent[k] = co_index[p]
    fu_index = {k: i for i, k in enumerate(fu_kept)}
    print(f"[vocab] COARSE {vco['n_kept']} FULL {len(fu_kept)} "
          f"(dropped {len(vfu['keys']) - len(fu_kept)} without a COARSE parent)", flush=True)

    # ---- design matrices ---------------------------------------------------
    scale = 1.0 / np.sqrt(np.maximum(lipo.n_atoms, 1).astype(np.float64))
    def build(per_mol, index, width):
        indptr = np.zeros(n + 1, dtype=np.int64)
        idx_parts, val_parts = [], []
        for g in range(n):
            counts = Counter()
            fam_counts = Counter()
            for fam, key in per_mol[g]:
                counts[key] += 1
                fam_counts[(fam, key)] += 1
            for key, c in counts.items():
                if key in index:
                    idx_parts.append(index[key])
                    val_parts.append(c * scale[g])
            indptr[g + 1] = indptr[g] + sum(1 for key in counts if key in index)
        return sp.csr_matrix((np.asarray(val_parts, dtype=np.float64),
                              np.asarray(idx_parts, dtype=np.int64), indptr), shape=(n, width))

    C = build(per_co, co_index, len(vco["keys"]))
    F = build(per_fu, fu_index, len(fu_kept))
    print(f"[design] C {C.shape} nnz={C.nnz} F {F.shape} nnz={F.nnz}", flush=True)

    # coverage / OOV statistics (Train + all)
    def coverage(per_mol, index, which_rows, label):
        mol_cov, struct_hit, struct_tot, active = [], 0, 0, []
        for g in which_rows:
            keys = {k for _, k in per_mol[g]}
            struct_tot += len(keys)
            struct_hit += sum(1 for k in keys if k in index)
            mol_cov.append(any(k in index for k in keys))
            fam_active = {k for _, k in per_mol[g] if k in index}
            active.append(len(fam_active))
        return {"label": label, "n_molecules": int(len(which_rows)),
                "molecule_coverage": float(np.mean(mol_cov)),
                "distinct_type_coverage": float(struct_hit / max(struct_tot, 1)),
                "active_types_per_molecule_mean": float(np.mean(active)),
                "active_types_per_molecule_p50": float(np.median(active)),
                "active_types_per_molecule_max": float(np.max(active))}

    stats = {"round_id": K.ROUND_ID, "dataset": "ogbg-mollipo",
             "rule": K.FROZEN_VOCAB_RULES, "enumeration_seconds": enum_seconds,
             "vocab_fit_rows": args.vocab_rows,
             "vocab_fit_n": int(train.size),
             "split_sizes": {k: int(v.size) for k, v in rows.items()},
             "coarse": {"n_columns": len(vco["keys"]), "n_candidates": vco["n_candidates"],
                        "per_family_kept": vco["per_family_kept"],
                        "per_family_candidates": vco["per_family_candidates"],
                        "support_doc_min": int(min(vco["doc"].values())),
                        "support_doc_max": int(max(vco["doc"].values())),
                        "support_scaffold_min": int(min(vco["scaffold"].values()))},
             "full": {"n_columns": len(fu_kept), "n_candidates": vfu["n_candidates"],
                      "per_family_kept": {f: sum(1 for k in fu_kept if vfu["family"][k] == i)
                                          for i, f in enumerate(K.FAMILIES)},
                      "support_doc_min": int(min(vfu["doc"][k] for k in fu_kept)),
                      "support_scaffold_min": int(min(vfu["scaffold"][k] for k in fu_kept)),
                      "n_full_with_coarse_parent": len(fu_kept)},
             "coverage": {
                 "coarse": {k: coverage(per_co, co_index, rows[k], k) for k in K.SPLITS},
                 "full": {k: coverage(per_fu, fu_index, rows[k], k) for k in K.SPLITS}},
             "n_atoms_mean": float(lipo.n_atoms.mean()),
             "scaffold_source": "RDKit Murcko scaffold from the official canonical SMILES",
             }
    np.savez_compressed(OUT_DESIGN,
                        C_indptr=C.indptr, C_indices=C.indices, C_data=C.data,
                        F_indptr=F.indptr, F_indices=F.indices, F_data=F.data,
                        n_atoms=lipo.n_atoms, n_bonds=lipo.n_bonds, y=lipo.y,
                        rows_train=rows["train"], rows_valid=rows["valid"], rows_test=rows["test"],
                        mol_id=np.asarray(lipo.mol_id),
                        coarse_keys=np.asarray([repr(k) for k in vco["keys"]]),
                        full_keys=np.asarray([repr(k) for k in fu_kept]),
                        full_parent=np.asarray([fu_parent[k] for k in fu_kept], dtype=np.int64),
                        coarse_family=np.asarray([vco["family"][k] for k in vco["keys"]],
                                                 dtype=np.int8),
                        full_family=np.asarray([vfu["family"][k] for k in fu_kept], dtype=np.int8),
                        coarse_doc=np.asarray([vco["doc"][k] for k in vco["keys"]], dtype=np.int32),
                        coarse_scaffold=np.asarray([vco["scaffold"][k] for k in vco["keys"]],
                                                   dtype=np.int32),
                        full_doc=np.asarray([vfu["doc"][k] for k in fu_kept], dtype=np.int32),
                        full_scaffold=np.asarray([vfu["scaffold"][k] for k in fu_kept],
                                                 dtype=np.int32))
    # per-instance caches for the attachment-event phase (only kept types)
    inst_co_g, inst_co_t = [], []
    for g in range(n):
        seen = set()
        for fam, key in per_co[g]:
            if key in co_index and key not in seen:
                seen.add(key)
                inst_co_g.append(g)
                inst_co_t.append(co_index[key])
    np.savez_compressed(OUT_INSTANCES,
                        graph=np.asarray(inst_co_g, dtype=np.int32),
                        type=np.asarray(inst_co_t, dtype=np.int32))
    stats["design"] = {"path": K.rel(OUT_DESIGN), "sha256": K.sha256_file(OUT_DESIGN),
                       "C": list(C.shape), "F": list(F.shape), "C_nnz": int(C.nnz),
                       "F_nnz": int(F.nnz), "value_scale": "count / sqrt(n_atoms)"}
    K.write_json(OUT_META, stats)
    print(f"[lipo] wrote {K.rel(OUT_DESIGN)} ({time.perf_counter() - t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
