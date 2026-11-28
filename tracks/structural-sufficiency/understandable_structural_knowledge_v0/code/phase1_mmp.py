"""Phase 1C — label-blind matched molecular pairs (single cut) from real molecules.

Deterministic single-cut MMP construction on the official Train rows only.

Rules (frozen before looking at any label, prediction or error):

* every non-ring single bond is cut; both fragments carry one attachment dummy;
* the larger fragment (heavy atoms) is the candidate **core**, the smaller is the
  **fragment**; equal sizes are ordered by canonical key so the choice is total;
* core >= 6 heavy atoms, fragment <= 8 heavy atoms, core >= ceil(2/3 * heavy atoms)
  for *both* endpoints, exactly one attachment point, the two fragments differ, the
  two molecules are not the same canonical isomeric SMILES;
* index by (core canonical isomeric SMILES including its dummy, so the attachment
  position is part of the identity);
* per core keep at most 64 candidate pairs, chosen by a fixed 64-bit key over the
  unordered graph-id pair (no label, prediction or error is read);
* one pair per unordered graph-id pair: keep the largest common core, then a fixed
  key order.

Pair construction never reads ``y`` or any model output.  Stage 2 only groups the
label-blind cut table; labels are attached later by ``phase2_pairs.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import usk_common as K

MAX_PAIRS_PER_CORE = 64
MIN_CORE_HEAVY = 6
MAX_FRAG_HEAVY = 8


# ---------------------------------------------------------------------------
# stage 1: per-molecule single-cut enumeration
# ---------------------------------------------------------------------------


def _smiles(dataset: str) -> np.ndarray:
    if dataset == "hiv":
        with np.load(K.HIV_RAW) as z:
            return np.asarray(z["smiles"]).astype(str)
    return np.asarray(K.Lipo().smiles)


def _enumerate_molecule(args) -> tuple[int, list[tuple[str, str, int, int, int]]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    gid, smi = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return gid, []
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 2 * MIN_CORE_HEAVY:
        return gid, []
    rows: list[tuple[str, str, int, int, int]] = []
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
        # attachment atom: the non-dummy neighbour of the core's dummy atom, mapped back
        cmol = frags[core_i]
        cmap = maps[core_i]
        dummy_local = [a.GetIdx() for a in cmol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummy_local) != 1:
            continue
        attach_local = cmol.GetAtomWithIdx(dummy_local[0]).GetNeighbors()[0].GetIdx()
        attach = int(cmap[attach_local])
        rows.append((core_smi, frag_smi, heavy[core_i], heavy[frag_i], attach))
    return gid, rows


# ---------------------------------------------------------------------------
# stage 2: pair pool
# ---------------------------------------------------------------------------


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser on uint64 arrays (deterministic, platform independent)."""
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _pair_key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo = np.minimum(a, b).astype(np.uint64)
    hi = np.maximum(a, b).astype(np.uint64)
    return _mix(lo * np.uint64(0x100000001B3) + hi)


def build_pairs(cuts_path: Path, dataset: str) -> dict[str, Any]:
    z = np.load(cuts_path, allow_pickle=True)
    gid = np.asarray(z["graph"])
    core = np.asarray(z["core"]).astype(str)
    frag = np.asarray(z["frag"]).astype(str)
    ncore = np.asarray(z["n_core"])
    nfrag = np.asarray(z["n_frag"])
    print(f"[mmp] cuts={gid.size} molecules_with_cut={np.unique(gid).size}", flush=True)

    by_core: dict[str, list[int]] = defaultdict(list)
    for i in range(gid.size):
        by_core[core[i]].append(i)
    print(f"[mmp] distinct cores={len(by_core)}", flush=True)

    best: dict[tuple[int, int], tuple] = {}
    kept_rows = 0
    for ckey, members in by_core.items():
        m = np.asarray(members, dtype=np.int64)
        if m.size < 2:
            continue
        g = gid[m]
        f = frag[m]
        order = np.argsort(m, kind="mergesort")   # deterministic start order
        m, g, f = m[order], g[order], f[order]
        ii, jj = np.triu_indices(m.size, k=1)
        keep = (f[ii] != f[jj]) & (g[ii] != g[jj])
        if not keep.any():
            continue
        ii, jj = ii[keep], jj[keep]
        key = _pair_key(g[ii], g[jj])
        ncell = np.array([ncore[m[i]] for i in range(0)])  # placeholder for typing
        sel = np.lexsort((jj, ii, key))[:MAX_PAIRS_PER_CORE]
        for s in sel:
            a, b = int(g[ii[s]]), int(g[jj[s]])
            fa, fb = str(f[ii[s]]), str(f[jj[s]])
            if fa > fb:
                fa, fb = fb, fa
            lo, hi = (a, b) if a < b else (b, a)
            cand = (int(ncore[m[ii[s]]]), int(nfrag[m[ii[s]]]), int(ncore[m[jj[s]]]),
                    int(nfrag[m[jj[s]]]), ckey, fa, fb)
            prev = best.get((lo, hi))
            if prev is None:
                best[(lo, hi)] = cand
                kept_rows += 1
            else:
                # keep the largest common core, then a fixed lexical order
                if (-cand[0], cand[4], cand[5], cand[6]) < (-prev[0], prev[4], prev[5], prev[6]):
                    best[(lo, hi)] = cand
    print(f"[mmp] candidate pairs after per-core cap and pair dedup={len(best)}", flush=True)

    pairs = []
    for (lo, hi), cand in best.items():
        ncore_a, nfrag_a, ncore_b, nfrag_b, ckey, fa, fb = cand
        pairs.append({"g_a": lo, "g_b": hi, "core": ckey, "frag_a": fa, "frag_b": fb,
                      "core_heavy": ncore_a, "frag_heavy_a": nfrag_a, "frag_heavy_b": nfrag_b})
    pairs.sort(key=lambda r: (r["g_a"], r["g_b"]))
    return {"pairs": pairs, "n_cuts": int(gid.size), "n_distinct_cores_seen": len(by_core),
            "n_molecules_with_cut": int(np.unique(gid).size)}


def molecule_disjoint(pairs: list[dict]) -> list[dict]:
    """Greedy molecule-disjoint subset in fixed pair-hash order."""
    order = sorted(range(len(pairs)),
                   key=lambda i: (_pair_key(np.array([pairs[i]["g_a"]]),
                                            np.array([pairs[i]["g_b"]]))[0],
                                  pairs[i]["g_a"], pairs[i]["g_b"]))
    used: set[int] = set()
    out = []
    for i in order:
        p = pairs[i]
        if p["g_a"] in used or p["g_b"] in used:
            continue
        used.add(p["g_a"])
        used.add(p["g_b"])
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("enumerate", "pairs", "all"), default="all")
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    K.DATA.mkdir(parents=True, exist_ok=True)
    cuts_path = K.DATA / f"mmp_cuts_{args.dataset}.npz"
    if args.stage in ("enumerate", "all"):
        smi = _smiles(args.dataset)
        train = (K.HIV().rows["train"] if args.dataset == "hiv" else K.Lipo().rows["train"])
        jobs = [(int(g), smi[g]) for g in train]
        t0 = time.perf_counter()
        rows: list[tuple[int, str, str, int, int, int]] = []
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.workers) as pool:
            for k, (g, r) in enumerate(pool.imap_unordered(_enumerate_molecule, jobs, chunksize=64)):
                for c, f, nc, nf, at in r:
                    rows.append((g, c, f, nc, nf, at))
                if (k + 1) % 5000 == 0:
                    print(f"[mmp] {k + 1}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
        print(f"[mmp] enumerated {len(rows)} cuts in {time.perf_counter() - t0:.0f}s", flush=True)
        np.savez_compressed(cuts_path,
                            graph=np.asarray([r[0] for r in rows], dtype=np.int32),
                            core=np.asarray([r[1] for r in rows]),
                            frag=np.asarray([r[2] for r in rows]),
                            n_core=np.asarray([r[3] for r in rows], dtype=np.int16),
                            n_frag=np.asarray([r[4] for r in rows], dtype=np.int16),
                            attach=np.asarray([r[5] for r in rows], dtype=np.int32))
        print(f"[mmp] wrote {K.rel(cuts_path)}", flush=True)
    if args.stage in ("pairs", "all"):
        t0 = time.perf_counter()
        built = build_pairs(cuts_path, args.dataset)
        pairs = built["pairs"]
        internal = np.load(K.DATA / "internal_splits.npz")
        fit = set(np.asarray(internal[f"{args.dataset}_fit"]).tolist())
        check = set(np.asarray(internal[f"{args.dataset}_check"]).tolist())
        sub = {
            "train": pairs,
            "fit": [p for p in pairs if p["g_a"] in fit and p["g_b"] in fit],
            "check": [p for p in pairs if p["g_a"] in check and p["g_b"] in check],
        }
        out: dict[str, Any] = {
            "round_id": K.ROUND_ID, "dataset": args.dataset,
            "rules": {"min_core_heavy": MIN_CORE_HEAVY, "max_frag_heavy": MAX_FRAG_HEAVY,
                      "max_pairs_per_core": MAX_PAIRS_PER_CORE,
                      "core_share_of_molecule": ">= 2/3 heavy atoms of both endpoints",
                      "cuts": "non-ring single bonds, one attachment dummy per side"},
            "pool_source": "official Train rows only (no cross-split pairs)",
            "n_cuts": built["n_cuts"], "n_molecules_with_cut": built["n_molecules_with_cut"],
            "n_distinct_cores_seen": built["n_distinct_cores_seen"],
            "pools": {k: len(v) for k, v in sub.items()},
            "n_distinct_cores": {k: len({p["core"] for p in v}) for k, v in sub.items()},
            "n_distinct_molecules": {k: len({p["g_a"] for p in v} | {p["g_b"] for p in v})
                                     for k, v in sub.items()},
            "seconds": time.perf_counter() - t0,
        }
        np.savez_compressed(K.DATA / f"mmp_pairs_{args.dataset}.npz",
                            **{f"{k}_{f}": np.asarray([p[f] for p in v])
                               for k, v in sub.items()
                               for f in ("g_a", "g_b", "core", "frag_a", "frag_b",
                                         "core_heavy", "frag_heavy_a", "frag_heavy_b")},
                            train_disjoint_g_a=np.asarray([p["g_a"] for p in molecule_disjoint(sub["train"])]),
                            train_disjoint_g_b=np.asarray([p["g_b"] for p in molecule_disjoint(sub["train"])]),
                            train_disjoint_core=np.asarray([p["core"] for p in molecule_disjoint(sub["train"])]),
                            train_disjoint_frag_a=np.asarray([p["frag_a"] for p in molecule_disjoint(sub["train"])]),
                            train_disjoint_frag_b=np.asarray([p["frag_b"] for p in molecule_disjoint(sub["train"])]))
        out["molecule_disjoint_train"] = len(molecule_disjoint(sub["train"]))
        out["files"] = {"cuts": {"path": K.rel(cuts_path), "sha256": K.sha256_file(cuts_path)},
                        "pairs": {"path": K.rel(K.DATA / f"mmp_pairs_{args.dataset}.npz"),
                                  "sha256": K.sha256_file(K.DATA / f"mmp_pairs_{args.dataset}.npz")}}
        K.write_json(K.ANALYSIS / f"mmp_{args.dataset}.json", out)
        print(f"[mmp] {args.dataset}: " + ", ".join(f"{k}={len(v)}" for k, v in sub.items()), flush=True)


if __name__ == "__main__":
    main()
