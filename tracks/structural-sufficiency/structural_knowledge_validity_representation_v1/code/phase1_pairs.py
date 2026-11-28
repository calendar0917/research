"""Phase 1A — corrected single-cut MMP endpoints and independent pools.

Every endpoint is a complete record ``(graph_id, fragment_key, fragment_heavy,
core_key, attachment_atom, cut_bond)``.  A cut is verified at enumeration time by
reconstructing its atom partition from the RDKit atom maps (all heavy atoms covered
exactly once, attachment atoms are the two cut-bond endpoints, chiral tags preserved).
Pools are built independently from the filtered cut table, so a per-core cap in one
pool cannot remove a pair from another pool.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K

MIN_CORE_HEAVY = 6
MAX_FRAG_HEAVY = 8
MIN_MOL_HEAVY = 12          # historical prefilter retained for comparability
MAX_PAIRS_PER_CORE = 64


def _mix(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def pair_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo = np.minimum(a, b).astype(np.uint64)
    hi = np.maximum(a, b).astype(np.uint64)
    return _mix(lo * np.uint64(0x100000001B3) + hi)


def _enumerate_molecule(args) -> tuple[int, list[tuple]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    gid, smi = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return gid, []
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < MIN_MOL_HEAVY:
        return gid, []
    chiral = {a.GetIdx(): int(a.GetChiralTag()) for a in mol.GetAtoms()}
    rows: list[tuple] = []
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        try:
            frag_mol = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=True,
                                            dummyLabels=[(1, 1)])
            maps: list[list[int]] = []
            frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True,
                                     fragsMolAtomMapping=maps)
        except Exception:
            continue
        if len(frags) != 2:
            continue
        heavy = [f.GetNumHeavyAtoms() for f in frags]
        if min(heavy) < 1:
            continue
        order = sorted(range(2), key=lambda i: (-heavy[i], i))
        core_i, frag_i = order
        if heavy[core_i] < MIN_CORE_HEAVY or heavy[frag_i] > MAX_FRAG_HEAVY:
            continue
        if heavy[core_i] * 3 < 2 * n_heavy:
            continue
        try:
            core_smi = Chem.MolToSmiles(frags[core_i], isomericSmiles=True, canonical=True)
            frag_smi = Chem.MolToSmiles(frags[frag_i], isomericSmiles=True, canonical=True)
        except Exception:
            continue
        if frag_smi == core_smi:
            continue
        # --- endpoint verification from the atom maps -------------------
        sets, attaches = [], []
        chiral_ok = True
        for fi in (core_i, frag_i):
            f, m = frags[fi], maps[fi]
            nonlocal_ids = [a.GetIdx() for a in f.GetAtoms() if a.GetAtomicNum() != 0]
            mapped = {m[i] for i in nonlocal_ids}
            if len(mapped) != len(nonlocal_ids):
                chiral_ok = False
            sets.append(mapped)
            for i in nonlocal_ids:
                if int(f.GetAtomWithIdx(i).GetChiralTag()) != chiral[ m[i] ]:
                    chiral_ok = False
            dummies = [a.GetIdx() for a in f.GetAtoms() if a.GetAtomicNum() == 0]
            if len(dummies) != 1:
                chiral_ok = False
                attaches.append(-1)
            else:
                nb = f.GetAtomWithIdx(dummies[0]).GetNeighbors()
                if len(nb) != 1:
                    chiral_ok = False
                    attaches.append(-1)
                else:
                    attaches.append(int(m[nb[0].GetIdx()]))
        recon_ok = (chiral_ok and not (sets[0] & sets[1])
                    and (sets[0] | sets[1]) == set(range(mol.GetNumAtoms()))
                    and attaches[0] == int(bond.GetBeginAtomIdx())
                    and attaches[1] == int(bond.GetEndAtomIdx())
                    or (chiral_ok and not (sets[0] & sets[1])
                        and (sets[0] | sets[1]) == set(range(mol.GetNumAtoms()))
                        and attaches[0] == int(bond.GetEndAtomIdx())
                        and attaches[1] == int(bond.GetBeginAtomIdx())))
        rows.append((gid, core_smi, frag_smi, heavy[core_i], heavy[frag_i],
                     attaches[0], attaches[1], int(bond.GetIdx()), bool(recon_ok)))
    return gid, rows


def enumerate_dataset(dataset: str, workers: int) -> Path:
    smi = (np.load(K.U.HIV_RAW)["smiles"].astype(str) if dataset == "hiv"
           else np.asarray(K.U.Lipo().smiles))
    out = K.DATA / f"cuts_{dataset}.npz"
    jobs = [(i, str(s)) for i, s in enumerate(smi)]
    t0 = time.perf_counter()
    rows: list[tuple] = []
    with mp.get_context("fork").Pool(workers) as pool:
        for k, (g, r) in enumerate(pool.imap_unordered(_enumerate_molecule, jobs, chunksize=64)):
            rows.extend(r)
            if (k + 1) % 10000 == 0:
                print(f"[cuts] {dataset} {k + 1}/{len(jobs)} {time.perf_counter() - t0:.0f}s",
                      flush=True)
    arr = {name: np.asarray([r[i] for r in rows])
           for i, name in enumerate(("graph", "core", "frag", "n_core", "n_frag",
                                     "attach", "attach_frag", "bond", "recon_ok"))}
    np.savez_compressed(out, **arr)
    print(f"[cuts] {dataset} cuts={len(rows)} bad_recon={int((~arr['recon_ok']).sum())} "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    return out


def build_pool(cuts: dict[str, np.ndarray], allowed: np.ndarray,
               max_per_core: int = MAX_PAIRS_PER_CORE) -> dict[str, Any]:
    allowed = set(np.asarray(allowed, dtype=np.int64).tolist())
    idx_all = np.flatnonzero(np.isin(cuts["graph"], np.fromiter(allowed, dtype=np.int64)))
    idx_all = idx_all[np.argsort(cuts["graph"][idx_all], kind="mergesort")]
    g = cuts["graph"][idx_all]
    core = cuts["core"][idx_all].astype(str)
    frag = cuts["frag"][idx_all].astype(str)
    by_core: dict[str, list[int]] = defaultdict(list)
    for local, c in enumerate(core):
        by_core[c].append(local)
    best: dict[tuple[int, int], tuple] = {}
    for ckey, members in by_core.items():
        m = np.asarray(members, dtype=np.int64)
        if m.size < 2:
            continue
        ii, jj = np.triu_indices(m.size, k=1)
        keep = (frag[m[ii]] != frag[m[jj]]) & (g[m[ii]] != g[m[jj]])
        if not keep.any():
            continue
        ii, jj = ii[keep], jj[keep]
        key = pair_key(g[m[ii]], g[m[jj]])
        sel = np.lexsort((jj, ii, key))[:max_per_core]
        for s in sel:
            li, lj = int(m[ii[s]]), int(m[jj[s]])
            rec_i = (int(g[li]), str(frag[li]), int(cuts["n_frag"][idx_all[li]]),
                     str(core[li]), int(cuts["attach"][idx_all[li]]),
                     int(cuts["bond"][idx_all[li]]), int(cuts["attach_frag"][idx_all[li]]),
                     bool(cuts["recon_ok"][idx_all[li]]))
            rec_j = (int(g[lj]), str(frag[lj]), int(cuts["n_frag"][idx_all[lj]]),
                     str(core[lj]), int(cuts["attach"][idx_all[lj]]),
                     int(cuts["bond"][idx_all[lj]]), int(cuts["attach_frag"][idx_all[lj]]),
                     bool(cuts["recon_ok"][idx_all[lj]]))
            flip = (rec_i[2], rec_i[1], rec_i[0]) > (rec_j[2], rec_j[1], rec_j[0])
            a, b = (rec_j, rec_i) if flip else (rec_i, rec_j)
            ncore = int(cuts["n_core"][idx_all[li]])
            cand = (ncore, ckey, a, b)
            pkey = (min(rec_i[0], rec_j[0]), max(rec_i[0], rec_j[0]))
            prev = best.get(pkey)
            if prev is None:
                best[pkey] = cand
            elif (-cand[0], cand[1], cand[2][1], cand[3][1]) < \
                    (-prev[0], prev[1], prev[2][1], prev[3][1]):
                best[pkey] = cand
    pairs = []
    for pkey, (ncore, ckey, a, b) in best.items():
        if not (a[7] and b[7]):
            continue
        if a[3] != ckey or b[3] != ckey:
            continue
        pairs.append((a, b, ckey, ncore))
    pairs.sort(key=lambda r: (r[0][0], r[1][0]))
    return {"pairs": pairs, "n_candidates": len(best),
            "n_excluded_recon": len(best) - len(pairs)}


def save_pool(path: Path, built: dict[str, Any]) -> dict[str, Any]:
    pairs = built["pairs"]
    fields = ("g", "frag", "frag_heavy", "core", "attach", "cut_bond", "attach_frag", "ok")
    out = {}
    for side, k in ((0, "a"), (1, "b")):
        recs = [p[side] for p in pairs]
        for fi, name in enumerate(fields):
            out[f"{k}_{name}"] = np.asarray([r[fi] for r in recs])
    out["core"] = np.asarray([p[2] for p in pairs])
    out["core_heavy"] = np.asarray([p[3] for p in pairs])
    np.savez_compressed(path, **out)
    return {"n_pairs": len(pairs), "n_cores": len({p[2] for p in pairs}),
            "n_molecules": len({p[0][0] for p in pairs} | {p[1][0] for p in pairs}),
            "n_excluded_endpoint": built["n_excluded_recon"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--reuse-cuts", action="store_true")
    args = ap.parse_args()
    K.DATA.mkdir(parents=True, exist_ok=True)
    cuts_path = K.DATA / f"cuts_{args.dataset}.npz"
    if not (args.reuse_cuts and cuts_path.exists()):
        enumerate_dataset(args.dataset, args.workers)
    z = np.load(cuts_path)
    cuts = {k: z[k] for k in z.files}
    internal = K.internal()
    folds = internal[f"{args.dataset}_fold"]
    fit = internal[f"{args.dataset}_fit"]
    rows = K.data(args.dataset, "main").rows
    pools = {
        "train": rows["train"], "valid": rows["valid"], "test": rows["test"],
        "fit": internal[f"{args.dataset}_fit"], "check": internal[f"{args.dataset}_check"],
    }
    for k in range(3):
        pools[f"fold{k}"] = fit[folds == k]
    summary: dict[str, Any] = {
        "round_id": K.ROUND_ID, "dataset": args.dataset,
        "rules": {"min_core_heavy": MIN_CORE_HEAVY, "max_frag_heavy": MAX_FRAG_HEAVY,
                  "min_molecule_heavy_prefilter": MIN_MOL_HEAVY,
                  "max_pairs_per_core": MAX_PAIRS_PER_CORE,
                  "core_share": ">= 2/3 heavy atoms of both endpoints",
                  "cuts": "non-ring single bonds, one attachment dummy per side",
                  "orientation": "(fragment_heavy, fragment_key, graph_id) ascending",
                  "endpoint_fields": ["graph_id", "fragment_key", "fragment_heavy",
                                      "core_key", "attachment_atom", "cut_bond",
                                      "fragment_attachment_atom", "reconstructed"]},
        "n_cuts": int(cuts["graph"].size),
        "n_cuts_bad_reconstruction": int((~cuts["recon_ok"].astype(bool)).sum()),
        "pools": {}, "files": {},
    }
    for name, allowed in pools.items():
        t0 = time.perf_counter()
        built = build_pool(cuts, allowed)
        out = K.DATA / f"pairs_{args.dataset}_{name}.npz"
        info = save_pool(out, built)
        info["seconds"] = time.perf_counter() - t0
        info["file"] = rel = K.rel(out)
        info["sha256"] = K.sha256_file(out)
        # attach labels only for reporting support; construction never read them
        y = K.data(args.dataset, "main").y
        ga, gb = np.load(out)["a_g"], np.load(out)["b_g"]
        dy = y[gb] - y[ga]
        if args.dataset == "hiv":
            info["n_discordant"] = int((dy != 0).sum())
            info["n_same_label"] = int((dy == 0).sum())
        else:
            info["n_abs_dy_ge_0.5"] = int((np.abs(dy) >= 0.5).sum())
            info["dy_mean"] = float(dy.mean())
        summary["pools"][name] = info
        print(f"[pairs] {args.dataset}/{name}: {info}", flush=True)
    K.write_json(K.ANALYSIS / f"mmp_{args.dataset}.json", summary)


if __name__ == "__main__":
    main()
