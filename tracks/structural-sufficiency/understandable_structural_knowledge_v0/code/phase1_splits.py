"""Phase 1.1 — Train-internal discovery/check partition and its three cross-fitting folds.

* official Train/Valid/Test untouched;
* ``D_fit`` / ``D_check`` by scaffold-group hash (a group is never split);
* three scaffold-group folds inside ``D_fit`` for out-of-fold (OOF) estimates;
* the HIV ``D_fit``-only structural vocabulary under the frozen MSDS rules
  (COARSE 20/5/256, FULL 5/3/1024) for the one D_check check that must not use a
  Train-transductive vocabulary.

Writes ``analysis/internal_splits.json`` and ``data/internal_splits.npz``.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import scipy.sparse as sp

import usk_common as K

OUT_JSON = K.ANALYSIS / "internal_splits.json"
OUT_NPZ = K.DATA / "internal_splits.npz"
OUT_FIT_VOCAB = K.DATA / "hiv_fit_vocab_design.npz"


def summarize(name: str, rows: np.ndarray, y: np.ndarray, groups: np.ndarray,
              label_kind: str) -> dict:
    g = groups[rows]
    out = {"dataset": name, "n_rows": int(rows.size), "n_groups": int(np.unique(g).size)}
    if label_kind == "binary":
        pos = int((y[rows] > 0).sum())
        out.update({"n_positive": pos, "positive_rate": float(pos / rows.size)})
    else:
        yr = np.asarray(y[rows], dtype=np.float64)
        out.update({"mean": float(yr.mean()), "std": float(yr.std()),
                    "min": float(yr.min()), "max": float(yr.max())})
    sizes = Counter(g.tolist())
    biggest = max(sizes.values()) if sizes else 0
    out["largest_group_rows"] = int(biggest)
    out["largest_group_share"] = float(biggest / rows.size)
    return out


def hiv_fit_vocab(hiv: K.HIV, fit_rows: np.ndarray) -> dict:
    """Refilter the frozen structure types with D_fit-only support statistics."""
    inst = K.hiv_instances()
    reg = K.hiv_registry()
    scaf_code = hiv.scaffold.astype(str)
    fit_set = np.zeros(hiv.n, dtype=bool)
    fit_set[fit_rows] = True
    out: dict = {}
    parents = None
    for gname, gran in (("C", "COARSE"), ("F", "FULL")):
        ptr = np.asarray(inst[f"{gran.lower()}_indptr"], dtype=np.int64)
        idx = np.asarray(inst[f"{gran.lower()}_indices"], dtype=np.int64)
        dat = np.asarray(inst[f"{gran.lower()}_data"], dtype=np.int64)
        fam = np.asarray(inst[f"{gran.lower()}_family"], dtype=np.int8)
        reg_g = reg[gname]
        dtid_reg = reg_g["discovered_type_id"].to_numpy().astype(np.int64)
        rules = K.FROZEN_VOCAB_RULES[gran]
        doc = Counter()
        scaf_sets: dict[int, set] = {}
        fam_all: dict[int, int] = {}
        for g in fit_rows:
            lo, hi = ptr[g], ptr[g + 1]
            seen = set()
            for t in idx[lo:hi].tolist():
                fam_all.setdefault(t, int(fam[t]))
                seen.add(t)
            for t in seen:
                doc[t] += 1
                scaf_sets.setdefault(t, set()).add(scaf_code[g])
        cand = [t for t in doc if doc[t] >= rules["min_mol"] and len(scaf_sets[t]) >= rules["min_scaffold"]]
        by_fam: dict[int, list[int]] = {}
        for t in sorted(cand):
            by_fam.setdefault(fam_all[t], []).append(t)
        kept: list[int] = []
        per_family: dict[str, int] = {}
        for fi, famname in enumerate(K.FAMILIES):
            pool = sorted(by_fam.get(fi, []), key=lambda t: (-doc[t], t))
            take = pool[:rules["max_per_family"]]
            per_family[famname] = len(take)
            kept.extend(take)
        out[gname] = {"types": sorted(kept), "family": fam_all, "doc": doc,
                      "scaffold": {t: len(v) for t, v in scaf_sets.items()},
                      "n_candidates": len(cand), "n_kept": len(kept),
                      "per_family": per_family,
                      "n_registry_columns": int(reg_g.shape[0]),
                      "overlap_with_registry": int(len(set(kept) & set(dtid_reg.tolist())))}
    # FULL parent must exist in the D_fit COARSE vocabulary
    inst_parent = np.asarray(inst["full_parent"], dtype=np.int64)
    co_kept = set(out["C"]["types"])
    fu_kept = [t for t in out["F"]["types"] if int(inst_parent[t]) in co_kept]
    out["F"]["n_dropped_no_fit_parent"] = len(out["F"]["types"]) - len(fu_kept)
    out["F"]["types"] = fu_kept
    out["F"]["n_kept"] = len(fu_kept)

    # design in D_fit-vocabulary space, historical column order within each granularity
    co_col = {t: i for i, t in enumerate(out["C"]["types"])}
    fu_col = {t: i for i, t in enumerate(out["F"]["types"])}
    co_parent_col = {t: co_col[int(inst_parent[t])] for t in out["F"]["types"]}
    scale = np.sqrt(np.maximum(hiv.n_atoms, 1)).astype(np.float64)  # undo 1/sqrt(n)

    def build(ptr, idx, dat, col_of):
        indptr = np.zeros(hiv.n + 1, dtype=np.int64)
        ind_parts, val_parts = [], []
        for g in range(hiv.n):
            lo, hi = int(ptr[g]), int(ptr[g + 1])
            seen = {}
            for t, n in zip(idx[lo:hi].tolist(), dat[lo:hi].tolist()):
                if t in col_of:
                    seen[col_of[t]] = seen.get(col_of[t], 0) + int(n)
            items = sorted(seen.items())
            ind_parts.extend([c for c, _ in items])
            val_parts.extend([n / scale[g] for _, n in items])
            indptr[g + 1] = indptr[g] + len(items)
        return sp.csr_matrix((np.asarray(val_parts, dtype=np.float64),
                             np.asarray(ind_parts, dtype=np.int64), indptr),
                            shape=(hiv.n, len(col_of)))

    C = build(np.asarray(inst["coarse_indptr"]), np.asarray(inst["coarse_indices"]),
              np.asarray(inst["coarse_data"]), co_col)
    F = build(np.asarray(inst["full_indptr"]), np.asarray(inst["full_indices"]),
              np.asarray(inst["full_data"]), fu_col)
    np.savez_compressed(OUT_FIT_VOCAB,
                        C_indptr=C.indptr, C_indices=C.indices, C_data=C.data,
                        F_indptr=F.indptr, F_indices=F.indices, F_data=F.data,
                        coarse_types=np.asarray(out["C"]["types"], dtype=np.int64),
                        full_types=np.asarray(out["F"]["types"], dtype=np.int64),
                        full_parent=np.asarray([co_parent_col[t] for t in out["F"]["types"]],
                                               dtype=np.int64),
                        fit_rows=np.asarray(fit_rows, dtype=np.int64))
    out["design"] = {"path": K.rel(OUT_FIT_VOCAB), "sha256": K.sha256_file(OUT_FIT_VOCAB),
                     "C": list(C.shape), "F": list(F.shape),
                     "n_full_with_fit_parent": len(fu_kept)}
    return out


def main() -> None:
    K.DATA.mkdir(parents=True, exist_ok=True)
    hiv = K.HIV()
    part = K.group_partition(hiv.scaffold, hiv.rows["train"], frac_check=0.20)
    folds = K.group_folds(hiv.scaffold, part["fit"], k=3)
    lipo = K.Lipo()
    lpart = K.group_partition(lipo.scaffold, lipo.rows["train"], frac_check=0.20)
    lfolds = K.group_folds(lipo.scaffold, lpart["fit"], k=3)

    report = {
        "round_id": K.ROUND_ID,
        "rule": ("scaffold-group blake2b(round|seed|scaffold) ordering; D_check = greedy prefix "
                 ">= 20% of official Train rows; folds = greedy balance inside D_fit"),
        "hiv": {
            "official_train": summarize("ogbg-molhiv", hiv.rows["train"], hiv.y, hiv.scaffold, "binary"),
            "D_fit": summarize("ogbg-molhiv", part["fit"], hiv.y, hiv.scaffold, "binary"),
            "D_check": summarize("ogbg-molhiv", part["check"], hiv.y, hiv.scaffold, "binary"),
            "fold_rows": [int((folds == k).sum()) for k in range(3)],
            "fold_positives": [int((hiv.y[part["fit"]][folds == k] > 0).sum()) for k in range(3)],
            "fold_scaffolds": [int(np.unique(hiv.scaffold[part["fit"]][folds == k]).size)
                              for k in range(3)],
        },
        "lipo": {
            "official_train": summarize("ogbg-mollipo", lipo.rows["train"], lipo.y, lipo.scaffold, "continuous"),
            "D_fit": summarize("ogbg-mollipo", lpart["fit"], lipo.y, lipo.scaffold, "continuous"),
            "D_check": summarize("ogbg-mollipo", lpart["check"], lipo.y, lipo.scaffold, "continuous"),
            "fold_rows": [int((lfolds == k).sum()) for k in range(3)],
            "fold_scaffolds": [int(np.unique(lipo.scaffold[lpart["fit"]][lfolds == k]).size)
                              for k in range(3)],
        },
    }
    # identical molecules must never straddle the internal boundary
    for name, data, p in (("hiv", hiv, part), ("lipo", lipo, lpart)):
        smi = None
        if name == "lipo":
            smi = np.asarray(lipo.smiles)
        if smi is not None:
            a = set(smi[p["fit"]].tolist())
            b = set(smi[p["check"]].tolist())
            report[name]["duplicate_smiles_across_internal"] = len(a & b)
    report["hiv"]["fit_vocab"] = hiv_fit_vocab(hiv, part["fit"])

    np.savez_compressed(OUT_NPZ,
                        hiv_fit=part["fit"], hiv_check=part["check"], hiv_fold=folds,
                        lipo_fit=lpart["fit"], lipo_check=lpart["check"], lipo_fold=lfolds)
    report["npz"] = {"path": K.rel(OUT_NPZ), "sha256": K.sha256_file(OUT_NPZ)}
    K.write_json(OUT_JSON, report)
    print(f"[splits] hiv fit={part['fit'].size} check={part['check'].size} "
          f"folds={[int((folds == k).sum()) for k in range(3)]}", flush=True)
    print(f"[splits] lipo fit={lpart['fit'].size} check={lpart['check'].size}", flush=True)
    print(f"[splits] hiv D_fit vocab C={report['hiv']['fit_vocab']['C']['n_kept']} "
          f"F={report['hiv']['fit_vocab']['F']['n_kept']}", flush=True)


if __name__ == "__main__":
    main()
