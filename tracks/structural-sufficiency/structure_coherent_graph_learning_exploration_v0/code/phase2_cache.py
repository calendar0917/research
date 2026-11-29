"""Phase 2 -- frozen landmark bank + the full query/landmark structure-coherent cache.

Landmark bank (label-free, D_fit only)
--------------------------------------
``distance = 0.5 * (1 - structure-count Dice) + 0.5 * (1 - Morgan r2 Tanimoto)``.
The first landmark is the approximate medoid (minimum mean distance to D_fit); each
next landmark maximises the distance to the closest already-selected landmark, and a
molecule with a new Murcko scaffold is preferred when its distance is within 5% of the
maximum.  The bank is frozen before any model is trained and is never re-selected.

Cache
-----
Every row of D_fit / D_check / Official Valid is matched against every landmark with
the frozen solver, giving A / C / C_COVER / m / U, the two selected maps and the
matched-occurrence size histograms.  No label is touched.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K

T0 = time.perf_counter()
WORKERS = int(os.environ.get("SCG_WORKERS", "14"))


def distance_matrix(rows: np.ndarray, cnt: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Label-free combined distance among ``rows`` (rows x rows).

    Structure-count Dice is computed from the exact L1 distance between integer count
    vectors (``sum(min) = (sa + sb - L1)/2``) so no (n, n, d) tensor is ever built;
    Morgan Tanimoto comes from one Gram matrix of the binary fingerprints.
    """
    from scipy.spatial.distance import cdist

    c = np.ascontiguousarray(cnt[np.ix_(rows)], dtype=np.float32)
    s = c.sum(axis=1, dtype=np.float64)
    l1 = cdist(c, c, metric="cityblock")
    num = s[:, None] + s[None, :] - l1
    den = s[:, None] + s[None, :]
    dice = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    f = np.ascontiguousarray(fp[np.ix_(rows)], dtype=np.float32)
    fs = f.sum(axis=1, dtype=np.float64)
    inter = (f @ f.T).astype(np.float64)
    union = fs[:, None] + fs[None, :] - inter
    tan = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return 0.5 * (1.0 - dice) + 0.5 * (1.0 - tan)


def select_landmarks(n_landmarks: int = 32) -> dict:
    sp = C.splits()
    fit = np.sort(np.asarray(sp["fit"], dtype=np.int64))
    cnt = C.count_matrix()
    fp = C.morgan_matrix()[0]
    scaf = C.scaffolds()
    D = distance_matrix(fit, cnt, fp)
    np.fill_diagonal(D, 0.0)
    medoid = int(np.argmin(D.mean(axis=1)))
    chosen = [medoid]
    dmin = D[medoid].copy()
    scaffolds_seen = {str(scaf[int(fit[medoid])])}
    trace = [{"landmark": int(fit[medoid]), "distance_to_bank": 0.0, "reason": "medoid",
              "scaffold": str(scaf[int(fit[medoid])])}]
    while len(chosen) < n_landmarks:
        cand = np.argsort(-dmin, kind="stable")
        top = cand[0]
        topd = dmin[top]
        pick = int(top)
        reason = "farthest"
        for idx in cand[:200]:
            if dmin[idx] < 0.95 * topd:
                break
            if str(scaf[int(fit[int(idx)])]) not in scaffolds_seen:
                pick = int(idx)
                reason = "farthest_new_scaffold"
                break
        chosen.append(pick)
        scaffolds_seen.add(str(scaf[int(fit[pick])]))
        trace.append({"landmark": int(fit[pick]), "distance_to_bank": float(dmin[pick]),
                      "reason": reason, "scaffold": str(scaf[int(fit[pick])])})
        dmin = np.minimum(dmin, D[pick])
        dmin[pick] = 0.0
    rows = [int(fit[i]) for i in chosen]
    return {"rows": rows, "n_landmarks": len(rows), "trace": trace,
            "medoid_distance": float(D[medoid].mean()),
            "bank_distance_summary": {
                "mean_nearest_distance": float(np.mean([t["distance_to_bank"] for t in trace[1:]])),
                "min": float(np.min([t["distance_to_bank"] for t in trace[1:]])),
                "max": float(np.max([t["distance_to_bank"] for t in trace[1:]])),
                "n_distinct_scaffolds": len({str(scaf[r]) for r in rows})},
            "selection": C.FROZEN["landmark_bank"]}


def main() -> None:
    sp = C.splits()
    bank_path = C.ANALYSIS / "landmark_manifest.json"
    n_lm = int(C.FROZEN["landmark_bank"]["n_landmarks_default"])
    throughput = None
    tp_path = C.ANALYSIS / "matching_costs.json"
    if tp_path.exists():
        throughput = C.read_json(tp_path)["throughput"]["pairs_per_cpu_second"]
    if bank_path.exists():
        bank = C.read_json(bank_path)
        print(f"[lm] reuse bank of {bank['n_landmarks']}", flush=True)
    else:
        t = time.perf_counter()
        bank = select_landmarks(n_lm)
        bank["selection_seconds"] = time.perf_counter() - t
        # projected cache cost with the frozen throughput
        n_pairs = int(C.lipo().n) * bank["n_landmarks"]
        if throughput:
            cpu_s = n_pairs / float(throughput)
            bank["projected_cache"] = {
                "n_pairs": n_pairs, "throughput_pairs_per_cpu_second": float(throughput),
                "cpu_hours": cpu_s / 3600.0,
                "wall_hours_at_workers": cpu_s / 3600.0 / WORKERS,
                "fits_phase2_budget": bool(cpu_s / 3600.0 / WORKERS <= 1.0)}
            if not bank["projected_cache"]["fits_phase2_budget"]:
                bank = select_landmarks(int(C.FROZEN["landmark_bank"]["n_landmarks_fallback"]))
                bank["fallback_reason"] = "projected cache did not fit the Phase 2 budget"
        C.write_json(bank_path, bank)
        print(f"[lm] selected {bank['n_landmarks']} landmarks in "
              f"{bank.get('selection_seconds', 0):.0f}s", flush=True)
    landmarks = np.asarray(bank["rows"], dtype=np.int64)
    rows = np.arange(C.lipo().n, dtype=np.int64)
    pairs = [(int(r), int(l)) for r in rows.tolist() for l in landmarks.tolist()]
    print(f"[lm] cache {len(pairs)} pairs with {WORKERS} workers", flush=True)
    t = time.perf_counter()
    cache = K.solve_pairs_parallel(pairs, workers=WORKERS)
    info = K.save(C.CACHE / "landmark_pairs.npz", cache,
                  {"n_landmarks": int(landmarks.size), "landmarks": landmarks.tolist(),
                   "landmark_manifest_sha256": C.sha256_file(bank_path),
                   "attempts": C.ATTEMPTS,
                   "rows": "all 4200 rows x frozen landmark bank, row-major"})
    info["build_seconds"] = time.perf_counter() - t
    info["cpu_seconds"] = float(cache["seconds"].sum())
    info["status_counts"] = {"best_found": int((cache["status"] == 0).sum()),
                             "no_map": int((cache["status"] == 1).sum())}
    info["timeout"] = int(cache["timeout"].sum())
    info["mean_attempts_A"] = float(cache["attempts_A"].mean())
    info["mean_attempts_C"] = float(cache["attempts_C"].mean())
    C.write_json(C.ANALYSIS / "landmark_cache.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "fields"}, indent=1, default=str))
    print(f"[lm] total {time.perf_counter() - T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
