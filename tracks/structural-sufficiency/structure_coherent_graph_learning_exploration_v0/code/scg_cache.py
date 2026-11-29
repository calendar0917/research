"""Parallel pair-cache builder and reader (structure-coherent matching at scale).

Every cached pair stores the frozen objectives of the shared candidate pool
(``A``, ``C``, ``C_COVER``, ``m``, ``U``), the search cost, the two selected maps
``pi_A`` / ``pi_C`` as (query physical atom -> reference physical atom) pairs, and
the matched-occurrence size histogram of each map.  Row ids, maps and histogram
are enough to rebuild every Route A scalar feature and every Route B role field.

No property label is read or stored here.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

import scg_common as C
import scg_match as M

STATUS = {"BEST_FOUND": 0, "NO_MAP": 1}
MAXMAP = 200


def motif_doc_freq(rows: Iterable[int] | None = None) -> dict[int, int]:
    """Number of D_fit molecules that contain each frozen FULL type (label-free)."""
    lp = C.lipo()
    rows = C.splits()["fit"] if rows is None else np.asarray(list(rows), dtype=np.int64)
    F = lp.F_int[rows]
    present = (F > 0).sum(axis=0)
    return {int(j): int(v) for j, v in enumerate(np.asarray(present).ravel()) if v > 0}


# ---------------------------------------------------------------------------
# one chunk of pairs -> flat records
# ---------------------------------------------------------------------------


def _solve_one(args: tuple[int, int, int, dict | None]) -> dict[str, Any]:
    a, b, attempts, df = args
    out = M.solve_pair(int(a), int(b), attempts=attempts, doc_freq=df, full_detail=False)
    amp = np.asarray(out.get("map_A", []), dtype=np.int16).reshape(-1, 2) if out.get("map_A") else \
        np.zeros((0, 2), dtype=np.int16)
    cmp_ = np.asarray(out.get("map_C", []), dtype=np.int16).reshape(-1, 2) if out.get("map_C") else \
        np.zeros((0, 2), dtype=np.int16)
    sA = out.get("stats_A", {})
    sC = out.get("stats_C", {})
    sK = out.get("stats_COVER", {})
    msA = np.zeros(6, dtype=np.int8)
    msC = np.zeros(6, dtype=np.int8)
    msK = np.zeros(6, dtype=np.int8)
    for k, v in (sA.get("matched_sizes") or {}).items():
        msA[min(int(k) - 2, 5)] = int(v)
    for k, v in (sC.get("matched_sizes") or {}).items():
        msC[min(int(k) - 2, 5)] = int(v)
    for k, v in (sK.get("matched_sizes") or {}).items():
        msK[min(int(k) - 2, 5)] = int(v)
    return {"a": int(a), "b": int(b), "status": STATUS.get(out["status"], 2),
            "flipped": int(bool(out.get("flipped"))),
            "A": float(out.get("A_selected", 0.0)), "C": float(out.get("C_selected", 0.0)),
            "A_on_A": float(out.get("A_on_A", 0.0)), "C_on_A": float(out.get("C_on_A", 0.0)),
            "m_best": float(out.get("m_best", 0.0)), "U": float(out.get("U_selected", 0.0)),
            "C_COVER": float(out.get("C_COVER_selected", 0.0)),
            "a_coarse": float(sA.get("a_coarse", 0.0)), "a_full": float(sA.get("a_full", 0.0)),
            "n_atoms_A": int(sA.get("n_atoms_mapped", 0)), "n_atoms_C": int(sC.get("n_atoms_mapped", 0)),
            "n_matched_A": int(sA.get("n_matched_occurrences", 0)),
            "n_matched_C": int(sC.get("n_matched_occurrences", 0)),
            "n_edges_A": int(sA.get("n_edges_mapped", 0)), "n_edges_C": int(sC.get("n_edges_mapped", 0)),
            "nfeat_A": int(sA.get("n_full_equal_atoms", 0)), "nfeat_C": int(sC.get("n_full_equal_atoms", 0)),
            "nfeb_A": int(sA.get("n_full_equal_edges", 0)), "nfeb_C": int(sC.get("n_full_equal_edges", 0)),
            "uniqA_A": int(sA.get("unique_atoms", 0)), "uniqA_C": int(sC.get("unique_atoms", 0)),
            "uniqE_A": int(sA.get("unique_edges", 0)), "uniqE_C": int(sC.get("unique_edges", 0)),
            "uniqA_K": int(sK.get("unique_atoms", 0)), "uniqE_K": int(sK.get("unique_edges", 0)),
            "a_coarse_C": float(sC.get("a_coarse", 0.0)), "a_full_C": float(sC.get("a_full", 0.0)),
            "attempts_A": int(out.get("attempts_A", 0)), "attempts_C": int(out.get("attempts_C", 0)),
            "steps_A": int(out.get("steps_A", 0)), "steps_C": int(out.get("steps_C", 0)),
            "seconds": float(out.get("seconds", 0.0)),
            "timeout": int(bool(out.get("timeout_A") or out.get("timeout_C"))),
            "n_seeds_A": int(out.get("n_seeds_A", 0)), "n_seeds_C": int(out.get("n_seeds_C", 0)),
            "n_shared_types": int((out.get("motif") or {}).get("n_shared_types", 0)),
            "pool_size": int(out.get("pool_size", 0)),
            "A_only_C": float(out.get("A_only_best_C") or 0.0),
            "C_only_C": float(out.get("C_only_best_C") or 0.0),
            "map_A": amp, "map_C": cmp_, "msA": msA, "msC": msC, "msK": msK}


def _worker(payload: tuple[list[tuple[int, int]], int, dict | None]) -> list[dict]:
    pairs, attempts, df = payload
    return [_solve_one((a, b, attempts, df)) for a, b in pairs]


def solve_pairs_parallel(pairs: Sequence[tuple[int, int]], workers: int = 12,
                         attempts: int | None = None, chunk: int = 64,
                         doc_freq: dict | None = None, verbose: bool = True
                         ) -> dict[str, np.ndarray]:
    """Solve ``pairs`` with a process pool; returns the compact flat cache."""
    attempts = int(C.ATTEMPTS if attempts is None else attempts)
    df = motif_doc_freq() if doc_freq is None else doc_freq
    chunks = [list(pairs[i:i + chunk]) for i in range(0, len(pairs), chunk)]
    payloads = [(ch, attempts, df) for ch in chunks]
    t0 = time.perf_counter()
    records: list[dict] = []
    if workers <= 1:
        for i, p in enumerate(payloads):
            records.extend(_worker(p))
            if verbose and (i + 1) % 20 == 0:
                print(f"[cache] {i + 1}/{len(payloads)} chunks {time.perf_counter() - t0:.0f}s",
                      flush=True)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=workers) as pool:
            for i, res in enumerate(pool.imap(_worker, payloads, chunksize=1)):
                records.extend(res)
                if verbose and (i + 1) % max(1, len(payloads) // 20) == 0:
                    print(f"[cache] {i + 1}/{len(payloads)} chunks "
                          f"{len(records)} pairs {time.perf_counter() - t0:.0f}s", flush=True)
    return pack(records, seconds=time.perf_counter() - t0)


def pack(records: list[dict], seconds: float = 0.0) -> dict[str, np.ndarray]:
    n = len(records)
    out: dict[str, np.ndarray] = {}
    scalars = ["a", "b", "status", "flipped", "attempts_A", "attempts_C", "steps_A", "steps_C",
               "n_atoms_A", "n_atoms_C", "n_matched_A", "n_matched_C", "n_edges_A", "n_edges_C",
               "nfeat_A", "nfeat_C", "nfeb_A", "nfeb_C", "uniqA_A", "uniqA_C", "uniqE_A", "uniqE_C",
               "uniqA_K", "uniqE_K",
               "n_seeds_A", "n_seeds_C", "n_shared_types", "pool_size", "timeout"]
    for k in scalars:
        out[k] = np.asarray([r[k] for r in records], dtype=np.int32 if k != "seconds" else np.float64)
    for k in ("A", "C", "A_on_A", "C_on_A", "m_best", "U", "C_COVER", "a_coarse", "a_full",
              "a_coarse_C", "a_full_C", "seconds", "A_only_C", "C_only_C"):
        out[k] = np.asarray([r[k] for r in records], dtype=np.float64)
    for tag_ in ("msA", "msC", "msK"):
        out[tag_] = np.asarray([r[tag_] for r in records], dtype=np.int8).reshape(n, 6)
    for tag in ("A", "C"):
        maps = [r[f"map_{tag}"] for r in records]
        off = np.zeros(n + 1, dtype=np.int64)
        for i, m in enumerate(maps):
            off[i + 1] = off[i] + m.shape[0]
        flat = np.concatenate([m for m in maps], axis=0) if maps else np.zeros((0, 2), np.int16)
        out[f"map_{tag}_pairs"] = flat.astype(np.int16)
        out[f"map_{tag}_off"] = off
    out["n"] = np.asarray([n], dtype=np.int64)
    out["wall_seconds"] = np.asarray([seconds], dtype=np.float64)
    return out


def save(path: Path | str, cache: dict[str, np.ndarray], meta: dict | None = None) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **cache)
    info = {"path": C.rel(path), "sha256": C.sha256_file(path),
            "n_pairs": int(cache["n"][0]) if "n" in cache else int(cache["A"].size),
            "wall_seconds": float(cache.get("wall_seconds", [0.0])[0]),
            "fields": sorted(cache.keys()), "meta": meta or {}}
    return info


def load(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(Path(path)) as z:
        return {k: z[k] for k in z.files}


def map_of(cache: dict[str, np.ndarray], i: int, tag: str = "C") -> list[tuple[int, int]]:
    off = cache[f"map_{tag}_off"]
    flat = cache[f"map_{tag}_pairs"]
    a, b = int(off[i]), int(off[i + 1])
    return [(int(u), int(v)) for u, v in flat[a:b]]


# ---------------------------------------------------------------------------
# pair selection helpers
# ---------------------------------------------------------------------------


def bag_similarity_rows(query: int, refs: np.ndarray, cnt: np.ndarray | None = None) -> np.ndarray:
    cnt = C.count_matrix() if cnt is None else cnt
    q = cnt[int(query)]
    r = cnt[np.asarray(refs, dtype=np.int64)]
    inter = np.minimum(r, q[None, :]).sum(axis=1).astype(np.float64)
    den = r.sum(axis=1).astype(np.float64) + float(q.sum())
    return np.where(den > 0, 2.0 * inter / np.maximum(den, 1e-12), 0.0)


def morgan_similarity_rows(query: int, refs: np.ndarray, fp: np.ndarray | None = None) -> np.ndarray:
    fp = C.morgan_matrix()[0] if fp is None else fp
    return C.tanimoto(fp[np.asarray(refs, dtype=np.int64)], fp[int(query)])


def reference_candidates(query: int, pool: np.ndarray, n_refs: int = 12, n_bag: int = 6,
                         n_morgan: int = 6, cnt: np.ndarray | None = None,
                         fp: np.ndarray | None = None, scaffold: np.ndarray | None = None
                         ) -> dict[str, Any]:
    """The frozen candidate rule: top bag-similarity hits alternating with top Morgan hits."""
    cnt = C.count_matrix() if cnt is None else cnt
    fp = C.morgan_matrix()[0] if fp is None else fp
    scaffold = C.scaffolds() if scaffold is None else scaffold
    pool = np.asarray([r for r in pool if int(r) != int(query)], dtype=np.int64)
    ident_q = C.structural_identity_key(int(query))
    keep = []
    for r in pool.tolist():
        if str(scaffold[r]) == str(scaffold[int(query)]):
            continue
        if C.structural_identity_key(r) == ident_q:
            continue
        keep.append(r)
    pool = np.asarray(keep, dtype=np.int64)
    if pool.size == 0:
        return {"refs": np.zeros(0, np.int64), "bag_rank": np.zeros(0, np.int64),
                "morgan_rank": np.zeros(0, np.int64), "n_pool": 0}
    bag = bag_similarity_rows(query, pool, cnt)
    mor = morgan_similarity_rows(query, pool, fp)
    order_bag = np.argsort(-bag, kind="stable")
    order_mor = np.argsort(-mor, kind="stable")
    chosen: list[int] = []
    tag: list[str] = []
    ib = im = 0
    while len(chosen) < n_refs and (ib < order_bag.size or im < order_mor.size):
        if ib < order_bag.size:
            r = int(pool[order_bag[ib]])
            ib += 1
            if r not in chosen:
                chosen.append(r)
                tag.append("bag")
                if len(chosen) >= n_refs:
                    break
        if im < order_mor.size:
            r = int(pool[order_mor[im]])
            im += 1
            if r not in chosen:
                chosen.append(r)
                tag.append("morgan")
    refs = np.asarray(chosen, dtype=np.int64)
    index = {int(r): i for i, r in enumerate(pool.tolist())}
    bag_rank = np.asarray([int(np.where(order_bag == index[int(r)])[0][0]) for r in refs.tolist()],
                          dtype=np.int64)
    mor_rank = np.asarray([int(np.where(order_mor == index[int(r)])[0][0]) for r in refs.tolist()],
                          dtype=np.int64)
    take = np.asarray([index[int(r)] for r in refs.tolist()], dtype=np.int64)
    return {"refs": refs, "bag_rank": bag_rank, "morgan_rank": mor_rank,
            "n_pool": int(pool.size), "source": tag,
            "bag_similarity": bag[take] if refs.size else np.zeros(0),
            "morgan_similarity": mor[take] if refs.size else np.zeros(0)}
