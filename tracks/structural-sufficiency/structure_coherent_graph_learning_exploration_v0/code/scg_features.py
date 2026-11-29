"""Frozen landmark-pair feature builders for Route A (scalar reference coordinates).

``Z_BAG``     label-free count / fingerprint / size coordinates of the reference bank.
``Z_ATOM``    pi_A alignment statistics only (no motif identity information).
``Z_A-MOTIF`` the full generic statistics of the map that optimises ``A``.
``Z_C-MOTIF`` *exactly the same fields* computed on the map that optimises ``C``.

``Z_A-MOTIF`` and ``Z_C-MOTIF`` therefore share dimension, field list, model and
training protocol: the only difference is which legal map the shared candidate pool
selected.  Nothing here reads a property label.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K

_BUCKETS = (2, 3, 4, 5, 6)
_CACHE: dict[str, Any] = {}


def vocab_meta() -> dict[str, Any]:
    if "meta" in _CACHE:
        return _CACHE["meta"]
    lp = C.lipo()
    v = C.S.vocab()
    n_nodes = np.asarray(v["n_nodes"], dtype=np.int64)
    n_coarse = int(lp.n_coarse)
    n_full = int(lp.n_full)
    buckets = {b: np.where(n_nodes == b)[0] for b in _BUCKETS}
    meta = {"n_coarse": n_coarse, "n_full": n_full,
            "size_of_full": n_nodes[n_coarse:],
            "size_of_all": n_nodes,
            "buckets_all": buckets,
            "buckets_full": {b: buckets[b][buckets[b] >= n_coarse] for b in _BUCKETS}}
    _CACHE["meta"] = meta
    return meta


def graph_shape(row: int) -> dict[str, Any]:
    key = f"shape{int(row)}"
    hit = _CACHE.get(key)
    if hit is None:
        g = C.graph(int(row))
        sizes = np.zeros(len(_BUCKETS), dtype=np.int64)
        for k in g.occ_nodes:
            if len(k) in _BUCKETS:
                sizes[_BUCKETS.index(len(k))] += 1
        hit = {"n_atoms": g.n, "n_edges": len(g.edges), "n_occ": g.n_occ,
               "occ_by_size": sizes}
        _CACHE[key] = hit
    return hit


def _bucket_dice(nq: np.ndarray, nl: np.ndarray, cols: np.ndarray) -> float:
    a = float(nq[cols].sum())
    b = float(nl[cols].sum())
    if a + b == 0:
        return 0.0
    return 2.0 * float(np.minimum(nq[cols], nl[cols]).sum()) / (a + b)


def landmark_features(cache: dict[str, np.ndarray], rows: np.ndarray, landmarks: np.ndarray,
                      kind: str) -> tuple[np.ndarray, list[str]]:
    """Feature matrix (len(rows), L * d) for one frozen coordinate family."""
    meta = vocab_meta()
    lp = C.lipo()
    cnt = C.count_matrix()
    fp = C.morgan_matrix()[0]
    n_coarse = meta["n_coarse"]
    full_cols = np.arange(n_coarse, n_coarse + meta["n_full"])
    all_cols = np.arange(meta["n_coarse"] + meta["n_full"])
    L = int(landmarks.size)
    rows = np.asarray(rows, dtype=np.int64)
    out = []
    names: list[str] = []
    for li, lm in enumerate(landmarks.tolist()):
        idx = rows * L + li
        shape = [graph_shape(int(r)) for r in rows.tolist()]
        shp_l = graph_shape(int(lm))
        nq = np.asarray(cnt[np.ix_(rows)], dtype=np.float64)
        nl = np.asarray(cnt[int(lm)], dtype=np.float64)
        inter_full = np.minimum(nq[:, full_cols], nl[full_cols]).sum(axis=1)
        den_full = nq[:, full_cols].sum(axis=1) + nl[full_cols].sum()
        dice_full = np.where(den_full > 0, 2 * inter_full / np.maximum(den_full, 1e-12), 0.0)
        inter_all = np.minimum(nq, nl).sum(axis=1)
        den_all = nq.sum(axis=1) + nl.sum()
        dice_all = np.where(den_all > 0, 2 * inter_all / np.maximum(den_all, 1e-12), 0.0)
        mor = C.tanimoto(fp[rows], fp[int(lm)])
        na_q = np.asarray([s["n_atoms"] for s in shape], dtype=np.float64)
        ne_q = np.asarray([s["n_edges"] for s in shape], dtype=np.float64)
        no_q = np.asarray([s["n_occ"] for s in shape], dtype=np.float64)
        occ_q = np.stack([s["occ_by_size"] for s in shape]).astype(np.float64)
        block = []
        if kind == "bag":
            block = [dice_full, dice_all]
            for b in _BUCKETS:
                block.append(np.asarray([_bucket_dice(nq[i], nl, meta["buckets_all"][b])
                                         for i in range(rows.size)]))
            block += [mor,
                      np.minimum(na_q, shp_l["n_atoms"]) / np.maximum(na_q, shp_l["n_atoms"]),
                      (na_q - shp_l["n_atoms"]) / np.maximum(na_q + shp_l["n_atoms"], 1.0),
                      (den_full == 0).astype(np.float64)]
            if li == 0:
                names = (["dice_full", "dice_all"] + [f"dice_size{b}" for b in _BUCKETS] +
                         ["morgan", "size_ratio", "size_contrast", "empty_vocab"])
        else:
            tag = {"atom": "A", "amotif": "A", "cmotif": "C"}[kind]
            n_atoms = cache[f"n_atoms_{tag}"][idx].astype(np.float64)
            n_edges = cache[f"n_edges_{tag}"][idx].astype(np.float64)
            if tag == "A":
                nfeat = cache["nfeat_A"][idx].astype(np.float64)
                nfeb = cache["nfeb_A"][idx].astype(np.float64)
                uniqA = cache["uniqA_A"][idx].astype(np.float64)
                uniqE = cache["uniqE_A"][idx].astype(np.float64)
                ms = cache["msA"][idx].astype(np.float64)
            else:
                nfeat = cache["nfeat_C"][idx].astype(np.float64)
                nfeb = cache["nfeb_C"][idx].astype(np.float64)
                uniqA = cache["uniqA_C"][idx].astype(np.float64)
                uniqE = cache["uniqE_C"][idx].astype(np.float64)
                ms = cache["msC"][idx].astype(np.float64)
            a_coarse = cache["a_coarse" if tag == "A" else "a_coarse_C"][idx]
            a_full = cache["a_full" if tag == "A" else "a_full_C"][idx]
            nomap = (cache["status"][idx] != 0).astype(np.float64)
            block = [n_atoms / np.maximum(na_q, 1.0),
                     n_atoms / max(shp_l["n_atoms"], 1),
                     2 * n_atoms / np.maximum(na_q + shp_l["n_atoms"], 1.0),
                     n_edges / np.maximum(ne_q, 1.0),
                     n_edges / max(shp_l["n_edges"], 1),
                     2 * n_edges / np.maximum(ne_q + shp_l["n_edges"], 1.0),
                     np.asarray(a_coarse, dtype=np.float64), np.asarray(a_full, dtype=np.float64),
                     nfeat / np.maximum(n_atoms, 1.0), nfeb / np.maximum(n_edges, 1.0),
                     1.0 - n_atoms / np.maximum(na_q, 1.0),
                     1.0 - n_atoms / max(shp_l["n_atoms"], 1),
                     np.asarray(cache["timeout"][idx], dtype=np.float64), nomap]
            if kind in ("amotif", "cmotif"):
                # matched FULL-occurrence Dice and size-bucket matched fractions of THIS map
                n_match = (cache["n_matched_C" if tag == "C" else "n_matched_A"][idx]
                           ).astype(np.float64)
                block.append(2.0 * n_match / np.maximum(no_q + shp_l["n_occ"], 1.0))
                for k, b in enumerate(_BUCKETS):
                    block.append(2.0 * ms[:, k] / np.maximum(occ_q[:, k] + shp_l["occ_by_size"][k], 1.0))
                block.append(np.asarray(cache["U"][idx], dtype=np.float64))
                block.append(2 * uniqA / np.maximum(na_q + shp_l["n_atoms"], 1.0))
                block.append(2 * uniqE / np.maximum(ne_q + shp_l["n_edges"], 1.0))
                if li == 0:
                    names += (["n_atoms_q", "n_atoms_r", "n_atoms_sym", "n_edges_q", "n_edges_r",
                               "n_edges_sym", "a_coarse", "a_full", "full_atom_frac",
                               "full_edge_frac", "unmatched_q", "unmatched_r", "timeout", "nomap",
                               "matched_full_dice"] + [f"matched_size{b}" for b in _BUCKETS] +
                              ["unique_coverage", "unique_atom_sym", "unique_edge_sym"])
            elif li == 0:
                names += ["n_atoms_q", "n_atoms_r", "n_atoms_sym", "n_edges_q", "n_edges_r",
                          "n_edges_sym", "a_coarse", "a_full", "full_atom_frac",
                          "full_edge_frac", "unmatched_q", "unmatched_r", "timeout", "nomap"]
        out.append(np.stack(block, axis=1))
    X = np.concatenate(out, axis=1)
    full_names = [f"lm{li:02d}_{nm}" for li in range(L) for nm in names]
    return X, full_names


def count_design(rows: Sequence[int]) -> np.ndarray:
    """The frozen COUNT reference: ``[size(2) | count/sqrt(N) structure(1527)]``."""
    rows = np.asarray(list(rows), dtype=np.int64)
    lp = C.lipo()
    cnt = np.asarray(C.count_matrix()[rows], dtype=np.float64)
    sl = np.column_stack([np.log1p(lp.n_atoms[rows].astype(np.float64)),
                          np.log1p(lp.n_bonds[rows].astype(np.float64))])
    fit = np.asarray(lp.d_fit, dtype=np.int64)
    sl_fit = np.column_stack([np.log1p(lp.n_atoms[fit].astype(np.float64)),
                              np.log1p(lp.n_bonds[fit].astype(np.float64))])
    mu, sd = sl_fit.mean(axis=0), sl_fit.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    size = np.clip((sl - mu) / sd, -10.0, 10.0)
    scale = np.sqrt(np.maximum(lp.n_atoms[rows].astype(np.float64), 1.0))
    return np.hstack([size, cnt / scale[:, None]])


def norm_count_reference(rows: Sequence[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    rows = C.S.rows_all() if rows is None else np.asarray(list(rows), dtype=np.int64)
    return count_design(rows), rows


def frozen_similarity_block(rows: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """BAG/Morgan coordinates also used by Route C (`C-BAG` pair evidence)."""
    return landmark_features({k: np.zeros(0) for k in ()}, rows, landmarks, "bag")[0]
