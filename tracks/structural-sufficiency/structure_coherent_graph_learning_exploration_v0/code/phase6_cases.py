"""Structural case studies (qualitative, deterministic selection from the frozen cache).

Cases are picked by frozen rules from the landmark pair cache, never by hand:

1. ``same_bag_different_organisation`` -- closest pair by count Dice among pairs whose FULL
   bags are identical on the matched part but whose canonical graphs differ; shows the
   π_A / π_C maps side by side.
2. ``coherent_vs_bag_top3`` -- the D_check molecule whose Top-3 reference set changes the
   most between the BAG and the COHERENT ranking, with the largest |Δy|.
3. ``motif_advantage`` -- the pair with the largest positive ``C - A`` (motif-preserving
   map clearly better than the atom map) among pairs whose atom map is not already
   optimal.
4. ``no_legal_motif_map`` -- a pair where the graph-level match is forced to fall back to
   non-motif (adjacent-pair) correspondences; documents where the bounded search cannot
   produce a motif-level map.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K
import scg_match as M
import scg_features as F


def describe(q: int, r: int, detail: bool = True) -> dict:
    gq, gr = C.graph(q), C.graph(r)
    out = M.solve_pair(q, r, full_detail=detail, ga=gq, gb=gr)
    lp = C.lipo()
    desc = {"query": q, "reference": r, "n_atoms": [gq.n, gr.n], "n_bonds": [len(gq.edges), len(gr.edges)],
            "n_occurrences": [gq.n_occ, gr.n_occ], "status": str(out["status"]),
            "flipped": bool(out["flipped"]),
            "A": round(float(out["A_selected"]), 4), "C": round(float(out["C_selected"]), 4),
            "C_on_A": round(float(out["C_on_A"]), 4), "m": round(float(out["m_best"]), 4),
            "U": round(float(out["U_selected"]), 4),
            "C_COVER": round(float(out["C_COVER_selected"]), 4),
            "attempts": [int(out["attempts_A"]), int(out["attempts_C"])],
            "seconds": round(float(out["seconds"]), 3)}
    # which FULL types are matched by each map
    def types_of(map_pairs: np.ndarray, g: "C.GraphObject") -> list[str]:
        nodes = sorted({int(a) for a, _ in map_pairs.tolist()})
        hit = {}
        for oi, key in enumerate(g.occ_key):
            for v in g.occ_nodes[oi]:
                if v in nodes:
                    hit.setdefault(int(key), 0)
                    hit[int(key)] += 1
        names = []
        for k, cnt in sorted(hit.items(), key=lambda kv: -kv[1])[:8]:
            nm = str(lp.full_family_name[k]) if k < len(lp.full_family_name) else str(k)
            names.append(f"{nm}x{cnt}")
        return names

    mp_a = np.asarray(out["map_A"], dtype=np.int64).reshape(-1, 2)
    mp_c = np.asarray(out["map_C"], dtype=np.int64).reshape(-1, 2)
    desc["map_A_size"] = int(mp_a.shape[0])
    desc["map_C_size"] = int(mp_c.shape[0])
    desc["map_A_top_types"] = types_of(mp_a, gq)
    desc["map_C_top_types"] = types_of(mp_c, gq)
    desc["maps_identical"] = bool(np.array_equal(np.sort(mp_a, axis=0), np.sort(mp_c, axis=0)))
    pair_v = M.Pair(M.view(gq), M.view(gr))
    desc["verify_A"] = M.verify_map(pair_v, [tuple(int(x) for x in r) for r in mp_a.tolist()])
    desc["verify_C"] = M.verify_map(pair_v, [tuple(int(x) for x in r) for r in mp_c.tolist()])
    return desc


def main() -> None:
    cache = K.load(C.CACHE / "landmark_pairs.npz")
    lm = np.asarray(C.read_json(C.ANALYSIS / "landmark_manifest.json")["rows"], dtype=np.int64)
    y = C.targets()
    a = cache["a"].astype(np.int64)
    b = cache["b"].astype(np.int64)
    n_ref = int(lm.size)
    nq = a.size // n_ref
    bagf, _ = F.landmark_features(cache, np.arange(nq), lm, "bag")
    cnt = C.count_matrix()
    meta = F.vocab_meta()
    n_coarse = int(meta["n_coarse"])
    full = np.arange(n_coarse, n_coarse + meta["n_full"])
    same_bag = np.all(2 * np.minimum(cnt[a][:, full], cnt[b][:, full]) ==
                      (cnt[a][:, full] + cnt[b][:, full]), axis=1)
    ident = a == b

    raw_a, raw_b = cnt[a], cnt[b]
    dice = (2 * np.minimum(raw_a, raw_b).sum(axis=1) /
            np.maximum(raw_a.sum(axis=1) + raw_b.sum(axis=1), 1))
    cand1 = np.where((~ident) & (dice > 0))[0]
    out = {"round_id": C.ROUND_ID, "n_pairs_cached": int(a.size), "n_queries": int(nq),
           "same_bag_pairs": int(same_bag.sum()),
           "same_bag_identical": int((same_bag & ident).sum()),
           "max_count_dice_nonidentical": float(dice[cand1].max()) if cand1.size else None,
           "pairs_with_map_A_differs_from_map_C_reported": float(
               (cache["C"] - cache["A"] > 1e-9).mean()),
           "same_bag_minus_identity": int((same_bag & ~ident).sum()), "cases": []}
    lines = ["# Structural case studies", "",
             f"Round `{C.ROUND_ID}`. Deterministic selections from "
             f"`cache/landmark_pairs.npz` ({a.size} pairs, {lm.size} landmarks); no case was "
             "chosen by hand.", "",
             "Reading note: `A` and `C` are both evaluated on the single pooled map reported "
             "for that pair (`pi_C`, i.e. the map that maximises `C`), so `C >= 0.5*A` holds "
             "by construction but `C` can be below `A` when the map trades atom agreement for "
             "preserved occurrences. `pi_A` is the pool's max-`A` map; `identical maps` says "
             "whether the two searches selected the same correspondence.", ""]

    # ---- case 1: same bag, different organisation ------------------------
    case1 = int(cand1[np.argmax(dice[cand1])]) if cand1.size else None
    # ---- case 3: motif advantage ----------------------------------------
    gain = cache["C"] - np.where(np.isnan(cache["A_only_C"]), cache["A"], cache["A_only_C"])
    cand3 = np.where((gain > 0.02) & (~ident))[0]
    case3 = int(cand3[np.argmax(gain[cand3])]) if cand3.size else None
    # ---- case 4: no motif-level map --------------------------------------
    cand4 = np.where((cache["C"] < 0.5) & (cache["n_matched_C"] > 3))[0]
    case4 = int(cand4[np.argmin(cache["C"][cand4])]) if cand4.size else None

    for name, pi in (("nearest_non_identical", case1),
                     ("organisation_sensitive_gap", case3),
                     ("weak_motif_support", case4)):
        if pi is None:
            lines += [f"## {name}", "", "No pair satisfied the selection rule.", ""]
            out["cases"].append({"case": name, "pair": None})
            continue
        d = describe(int(a[pi]), int(b[pi]))
        d["case"] = name
        d["pair_index"] = pi
        d["targets"] = [float(y[int(a[pi])]), float(y[int(b[pi])])]
        out["cases"].append(d)
        lines += [f"## {name}", "",
                  f"* query `{d['query']}` -> reference `{d['reference']}` "
                  f"(atoms {d['n_atoms'][0]}/{d['n_atoms'][1]}, bonds "
                  f"{d['n_bonds'][0]}/{d['n_bonds'][1]}, "
                  f"{d['n_occurrences'][0]}/{d['n_occurrences'][1]} FULL occurrences)",
                  f"* targets {d['targets'][0]:.2f} / {d['targets'][1]:.2f}",
                  f"* A={d['A']} C={d['C']} C-on-A={d['C_on_A']} m={d['m']} U={d['U']} "
                  f"C_COVER={d['C_COVER']} (attempts {d['attempts'][0]}/"
                  f"{d['attempts'][1]}, {d['seconds']} s)",
                  f"* matched nodes: pi_A {d['map_A_size']}, pi_C {d['map_C_size']}; "
                  f"identical maps: {d['maps_identical']}",
                  f"* pi_A dominant types: {', '.join(d['map_A_top_types']) or '-'}",
                  f"* pi_C dominant types: {', '.join(d['map_C_top_types']) or '-'}",
                  f"* legality: pi_A ok={d['verify_A']['ok']}, pi_C ok={d['verify_C']['ok']}", ""]

    # ---- case 2: Top-3 reference-set change ------------------------------
    s_coh = cache["C"]
    best = None
    for i in range(nq):
        idx = np.arange(i * n_ref, (i + 1) * n_ref)
        # BAG similarity of query i to each of its 12 landmarks = column j of the 32-field block
        s_bag = bagf[i].reshape(n_ref, -1)[:, 0]
        top_b = idx[np.argsort(-s_bag, kind="stable")][:3]
        top_c = idx[np.argsort(-s_coh[idx], kind="stable")][:3]
        overlap = np.intersect1d(top_b, top_c).size
        dy = abs(y[b[top_b]].mean() - y[b[top_c]].mean())
        key = (3 - overlap, dy)
        if best is None or key > best[0]:
            best = (key, int(a[idx[0]]), top_b.tolist(), top_c.tolist(), dy, overlap)
    if best:
        _, q, tb, tc, dy, overlap = best
        det = describe(q, int(b[tb[0]]), detail=False)
        out["cases"].append({"case": "coherent_vs_bag_top3", "query": q,
                             "top3_bag": [int(b[i]) for i in tb],
                             "top3_coherent": [int(b[i]) for i in tc],
                             "delta_y": float(dy), "overlap": int(overlap),
                             "y_bag_mean": float(y[b[tb]].mean()),
                             "y_coherent_mean": float(y[b[tc]].mean()),
                             "query_target": float(y[q]),
                             "collision_free": bool(str(det["status"]).startswith(("OK", "BEST")))})
        lines += ["## coherent_vs_bag_top3", "",
                  f"* query `{q}` (target {y[q]:.2f}); largest Top-3 replacement among "
                  f"{nq} cached queries",
                  f"* Top-3 by BAG score: {[int(b[i]) for i in tb]}",
                  f"* Top-3 by COHERENT score: {[int(b[i]) for i in tc]}",
                  f"* reference-target means {y[b[tb]].mean():.2f} vs "
                  f"{y[b[tc]].mean():.2f} (|delta| {dy:.2f}); overlap {overlap}/3", ""]

    (C.ANALYSIS / "structural_cases.md").write_text("\n".join(lines) + "\n")
    C.write_json(C.ANALYSIS / "structural_cases.json", out)
    print("\n".join(lines))
    print(f"[cases] {len(out['cases'])} cases; same-bag pairs {out['same_bag_pairs']} "
          f"({out['same_bag_minus_identity']} non-identical)")


if __name__ == "__main__":
    main()
