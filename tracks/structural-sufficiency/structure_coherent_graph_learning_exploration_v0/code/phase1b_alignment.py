"""Phase 1B -- does retaining the real organisation change the comparison, and does it
carry task-relevant signal?

Design (frozen before any label is read)
----------------------------------------
* 128 D_check + 128 Official Valid queries, label-free, stratified by atom count, seed 0.
* 12 D_fit references per query: top-6 by FULL structure-count Dice alternating with
  top-6 by Morgan(r=2,2048) Tanimoto, deduplicated, excluding the query itself, an
  identical attributed graph, and any reference with the query's Murcko scaffold.
* One shared candidate map pool per pair; the same pool yields
  ATOM (A of pi_A), COHERENT (C of pi_C), COHERENT-COVER (C_COVER of pi_COVER) and
  C-on-A (C evaluated on the fixed pi_A).  BAG-FULL / BAG-COARSE+FULL / MORGAN are
  label-free similarities on exactly the same pairs.
* Only after the candidate sets and scores are frozen are the property labels read.

Outputs: alignment_statistics.json, reference_ranking.csv, branch_decisions.json.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K
import scg_match as M

T0 = time.perf_counter()
N_QUERY = int(C.FROZEN["candidates_phase1b"]["n_query_d_check"])
N_VALID = int(C.FROZEN["candidates_phase1b"]["n_query_valid"])
N_REFS = int(C.FROZEN["candidates_phase1b"]["n_references"])
N_BAG = int(C.FROZEN["candidates_phase1b"]["n_bag_ranked"])
N_MORGAN = int(C.FROZEN["candidates_phase1b"]["n_morgan_ranked"])
WORKERS = int(__import__("os").environ.get("SCG_WORKERS", "12"))


def build_pairs() -> tuple[np.ndarray, list[list[int]], dict]:
    lp = C.lipo()
    sp = C.splits()
    cnt = C.count_matrix()
    fp = C.morgan_matrix()[0]
    scaf = C.scaffolds()
    q_check = C.stratified_sample_by_atoms(sp["check"], N_QUERY)
    q_valid = C.stratified_sample_by_atoms(sp["valid"], N_VALID)
    queries = np.concatenate([q_check, q_valid])
    split_of = np.asarray([0] * q_check.size + [1] * q_valid.size, dtype=np.int8)
    refs: list[list[int]] = []
    info = []
    for q in queries.tolist():
        r = K.reference_candidates(q, sp["fit"], n_refs=N_REFS, n_bag=N_BAG, n_morgan=N_MORGAN,
                                   cnt=cnt, fp=fp, scaffold=scaf)
        refs.append([int(x) for x in r["refs"].tolist()])
        info.append({"query": int(q), "n_pool": int(r["n_pool"]),
                     "bag_rank": [int(x) for x in r["bag_rank"].tolist()],
                     "morgan_rank": [int(x) for x in r["morgan_rank"].tolist()],
                     "source": r.get("source", [])})
    meta = {"n_query_check": int(q_check.size), "n_query_valid": int(q_valid.size),
            "n_refs_requested": N_REFS,
            "n_refs_actual": {"mean": float(np.mean([len(x) for x in refs])),
                              "min": int(min(len(x) for x in refs)),
                              "max": int(max(len(x) for x in refs)),
                              "n_short": int(sum(len(x) < N_REFS for x in refs))},
            "sampling": "label-free, stratified by atom count, seed 0",
            "candidates": C.FROZEN["candidates_phase1b"]}
    return queries, refs, {"split_of": split_of, "info": info, **meta}


def main() -> None:
    C.CACHE.mkdir(parents=True, exist_ok=True)
    queries, refs, meta = build_pairs()
    print(f"[1b] {queries.size} queries, {sum(len(r) for r in refs)} pairs", flush=True)
    pairs = [(int(q), int(r)) for q, rr in zip(queries.tolist(), refs) for r in rr]
    cache = K.solve_pairs_parallel(pairs, workers=WORKERS)
    info = K.save(C.CACHE / "phase1b_pairs.npz", cache, meta)
    print(f"[1b] cache {info['n_pairs']} pairs {info['wall_seconds']:.0f}s", flush=True)

    # ---- label-free scores per pair --------------------------------------
    lp = C.lipo()
    cnt = C.count_matrix()
    fp = C.morgan_matrix()[0]
    n_coarse = int(lp.n_coarse)
    rows = []
    k = 0
    for qi, (q, rr) in enumerate(zip(queries.tolist(), refs)):
        for r in rr:
            i = k
            k += 1
            nq = cnt[q]
            nr = cnt[r]
            bag_full = 2.0 * np.minimum(nq[n_coarse:], nr[n_coarse:]).sum() / max(
                nq[n_coarse:].sum() + nr[n_coarse:].sum(), 1)
            bag_all = 2.0 * np.minimum(nq, nr).sum() / max(nq.sum() + nr.sum(), 1)
            mor = float(C.tanimoto(fp[[r]], fp[q])[0])
            gq, gr = C.graph(q), C.graph(r)
            tot_occ = gq.n_occ + gr.n_occ
            n_bag_full = int(np.minimum(nq[n_coarse:], nr[n_coarse:]).sum())
            n_match_C = int(cache["n_matched_C"][i])
            n_match_A = int(cache["n_matched_A"][i])
            u = float(cache["U"][i])
            msA = cache["msA"][i]
            msC = cache["msC"][i]
            map_a = K.map_of(cache, i, "A")
            map_c = K.map_of(cache, i, "C")
            same_map = set(map_a) == set(map_c) if map_a or map_c else True
            rows.append({
                "query": int(q), "ref": int(r), "split": int(meta["split_of"][qi]),
                "bag_full": float(bag_full), "bag_all": float(bag_all), "morgan": mor,
                "atom_A": float(cache["A"][i]), "coherent_C": float(cache["C"][i]),
                "coherent_cover": float(cache["C_COVER"][i]), "c_on_a": float(cache["C_on_A"][i]),
                "m_best": float(cache["m_best"][i]), "U": u,
                "A_only_C": float(cache["A_only_C"][i]), "C_only_C": float(cache["C_only_C"][i]),
                "n_bag_full": n_bag_full, "n_match_C": n_match_C, "n_match_A": n_match_A,
                "n_match_best": int(round(float(cache["m_best"][i]) * tot_occ / 2.0)),
                "n_atoms_A": int(cache["n_atoms_A"][i]), "n_atoms_C": int(cache["n_atoms_C"][i]),
                "n_occ_q": gq.n_occ, "n_occ_r": gr.n_occ, "tot_occ": tot_occ,
                "same_map": bool(same_map), "status": int(cache["status"][i]),
                "n_shared_types": int(cache["n_shared_types"][i]),
                "seconds": float(cache["seconds"][i]),
                "msA": msA.tolist(), "msC": msC.tolist()})
    print(f"[1b] scores {len(rows)} pairs {time.perf_counter() - T0:.0f}s", flush=True)

    # ---- organisation discrimination ------------------------------------
    org = {}
    diffs = []
    for r_ in rows:
        d = {"map_differs": not r_["same_map"],
             "m_diff": r_["n_match_C"] - r_["n_match_A"],
             "C_diff": r_["coherent_C"] - r_["c_on_a"],
             "U_diff": r_["U"] - 0.0,
             "bag_excess": r_["n_bag_full"] - r_["n_match_best"],
             "bag_excess_norm": (r_["n_bag_full"] - r_["n_match_best"]) /
                                max(r_["n_bag_full"], 1)}
        diffs.append(d)
    map_differs = np.array([d["map_differs"] for d in diffs])
    cdiff = np.array([d["C_diff"] for d in diffs])
    mdiff = np.array([d["m_diff"] for d in diffs])
    bagx = np.array([d["bag_excess"] for d in diffs])
    bagxn = np.array([d["bag_excess_norm"] for d in diffs])
    org["n_pairs"] = len(rows)
    org["frac_map_A_ne_C"] = float(map_differs.mean())
    org["C_on_a_vs_C"] = {"mean_abs_diff": float(np.abs(cdiff).mean()),
                          "frac_abs_ge_0.02": float((np.abs(cdiff) >= 0.02).mean()),
                          "corr_with_C": C.spearman(np.array([r_["coherent_C"] for r_ in rows]),
                                                    np.array([r_["c_on_a"] for r_ in rows]))}
    org["matched_occurrences"] = {"mean_n_bag_full": float(np.mean([r_["n_bag_full"] for r_ in rows])),
                                  "mean_n_matched_best": float(np.mean([r_["n_match_best"] for r_ in rows])),
                                  "mean_n_matched_C": float(np.mean([r_["n_match_C"] for r_ in rows])),
                                  "mean_abs_bag_excess": float(np.abs(bagx).mean()),
                                  "mean_bag_excess_norm": float(bagxn.mean()),
                                  "frac_bag_excess_norm_ge_0.2": float((bagxn >= 0.2).mean())}
    org["m_vs_U_correlation"] = C.spearman(np.array([r_["m_best"] for r_ in rows]),
                                           np.array([r_["U"] for r_ in rows]))
    # paired score correlations
    def col(name):
        return np.asarray([r_[name] for r_ in rows], dtype=np.float64)

    labels = ["bag_full", "bag_all", "morgan", "atom_A", "coherent_C", "coherent_cover", "c_on_a"]
    corr = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            corr[f"{a}|{b}"] = C.spearman(col(a), col(b))
    org["score_spearman"] = corr
    # restrict to pairs where the two reference sources agree on high bag similarity
    hi = col("bag_full") >= np.quantile(col("bag_full"), 0.75)
    org["high_bag_subset"] = {"n": int(hi.sum()),
                              "frac_map_A_ne_C": float(map_differs[hi].mean()) if hi.any() else None,
                              "mean_abs_C_diff": float(np.abs(cdiff[hi]).mean()) if hi.any() else None,
                              "mean_bag_excess_norm": float(bagxn[hi].mean()) if hi.any() else None}
    org["motif_seed_effect"] = {
        "mean_A_only_best_C": float(np.mean([r_["A_only_C"] for r_ in rows])),
        "mean_C_only_best_C": float(np.mean([r_["C_only_C"] for r_ in rows])),
        "mean_C_final": float(np.mean([r_["coherent_C"] for r_ in rows])),
        "frac_pairs_shared_motif_type": float(np.mean([r_["n_shared_types"] > 0 for r_ in rows]))}
    # within-query ranking changes (per query, per score)
    top1_same, top3_same, rho = [], [], []
    for qi in range(queries.size):
        sel = [r_ for r_ in rows if r_["query"] == int(queries[qi])]
        if len(sel) < 4:
            continue
        b = np.asarray([r_["bag_full"] for r_ in sel])
        c = np.asarray([r_["coherent_C"] for r_ in sel])
        a = np.asarray([r_["atom_A"] for r_ in sel])
        ob = np.argsort(-b, kind="stable")
        oc = np.argsort(-c, kind="stable")
        oa = np.argsort(-a, kind="stable")
        top1_same.append(int(ob[0] == oc[0]))
        top3_same.append(len(set(ob[:3].tolist()) & set(oc[:3].tolist())) / 3.0)
        rho.append(C.spearman(b, c))
        sel[0]["_atom_rank"] = 0
    rho = np.asarray([x for x in rho if np.isfinite(x)])
    org["ranking_change"] = {"frac_queries_top1_changed": float(1 - np.mean(top1_same)),
                             "frac_queries_top3_jaccard_lt_1": float(np.mean(np.asarray(top3_same) < 1.0)),
                             "mean_top3_overlap": float(np.mean(top3_same)),
                             "mean_within_query_spearman_bag_coherent": float(rho.mean()) if rho.size else None,
                             "n_queries": int(len(top1_same))}

    # ---- task relevance (labels read only now) ---------------------------
    y = C.targets()
    scaf = C.scaffolds()
    for r_ in rows:
        r_["dy"] = float(abs(y[r_["query"]] - y[r_["ref"]]))
    task = {}
    for name, key in (("BAG", "bag_full"), ("BAGALL", "bag_all"), ("MORGAN", "morgan"),
                      ("ATOM", "atom_A"), ("COHERENT", "coherent_C"),
                      ("COHERENT_COVER", "coherent_cover"), ("C_ON_A", "c_on_a")):
        t1, t3, regret, rho_y = [], [], [], []
        for qi in range(queries.size):
            sel = [r_ for r_ in rows if r_["query"] == int(queries[qi])]
            if len(sel) < 4:
                continue
            s = np.asarray([r_[key] for r_ in sel])
            d = np.asarray([r_["dy"] for r_ in sel])
            o = np.argsort(-s, kind="stable")
            t1.append(d[o[0]])
            t3.append(float(d[o[:3]].mean()))
            regret.append(float(d[o[0]] - d.min()))
            rho_y.append(C.spearman(-s, -d))
        t1a, t3a, rega = np.asarray(t1), np.asarray(t3), np.asarray(regret)
        groups = np.asarray([str(scaf[int(q)]) for q in queries[:len(t3a)]])
        rr = np.asarray([x for x in rho_y if np.isfinite(x)])
        task[name] = {"top1_abs_dy": float(t1a.mean()), "top3_abs_dy": float(t3a.mean()),
                      "top3_abs_dy_boot": C.paired_bootstrap(t3a, groups),
                      "regret": float(rega.mean()),
                      "mean_within_query_spearman_rank_vs_negdy": float(rr.mean()) if rr.size else None,
                      "n_queries": int(t3a.size)}
    # split-wise top3 (no reversal test)
    for name, key in (("BAG", "bag_full"), ("MORGAN", "morgan"), ("ATOM", "atom_A"),
                      ("COHERENT", "coherent_C")):
        per = {}
        for sname, code in (("check", 0), ("valid", 1)):
            vals = []
            for qi in range(queries.size):
                if int(meta["split_of"][qi]) != code:
                    continue
                sel = [r_ for r_ in rows if r_["query"] == int(queries[qi])]
                if len(sel) < 4:
                    continue
                s = np.asarray([r_[key] for r_ in sel])
                d = np.asarray([r_["dy"] for r_ in sel])
                o = np.argsort(-s, kind="stable")
                vals.append(float(d[o[:3]].mean()))
            per[sname] = float(np.mean(vals)) if vals else None
        task[name]["top3_by_split"] = per
    # same-bag comparison: among pairs of references of one query whose bag similarity
    # differs by <= 0.05, does the higher coherent score have the closer label?
    same_bag = {"n_pairs_compared": 0, "n_coherent_correct": 0, "n_bag_correct": 0,
                "n_atom_correct": 0}
    by_query: dict[int, list[dict]] = {}
    for r_ in rows:
        by_query.setdefault(r_["query"], []).append(r_)
    for q, sel in by_query.items():
        for i in range(len(sel)):
            for j in range(i + 1, len(sel)):
                a, b = sel[i], sel[j]
                if abs(a["bag_full"] - b["bag_full"]) > 0.05:
                    continue
                if abs(a["coherent_C"] - b["coherent_C"]) < 1e-9:
                    continue
                if abs(a["dy"] - b["dy"]) < 1e-9:
                    continue
                same_bag["n_pairs_compared"] += 1
                hi_c = a if a["coherent_C"] > b["coherent_C"] else b
                closer = min(a["dy"], b["dy"])
                same_bag["n_coherent_correct"] += int(abs(hi_c["dy"] - closer) < 1e-12)
                hi_a = a if a["atom_A"] > b["atom_A"] else b
                same_bag["n_atom_correct"] += int(abs(hi_a["dy"] - closer) < 1e-12)
                hi_b = a if a["bag_full"] > b["bag_full"] else b
                same_bag["n_bag_correct"] += int(abs(hi_b["dy"] - closer) < 1e-12)
    n = max(same_bag["n_pairs_compared"], 1)
    same_bag["coherent_accuracy"] = same_bag["n_coherent_correct"] / n
    same_bag["atom_accuracy"] = same_bag["n_atom_correct"] / n
    same_bag["bag_accuracy"] = same_bag["n_bag_correct"] / n

    # ---- paired contrasts ----------------------------------------------
    keys = {"BAG": "bag_full", "MORGAN": "morgan", "ATOM": "atom_A", "COHERENT": "coherent_C"}
    contrasts = {}
    for a in ("COHERENT",):
        for b in ("BAG", "MORGAN", "ATOM"):
            ka, kb = keys[a], keys[b]
            t = {}
            for metric in ("top3_abs_dy", "top1_abs_dy", "regret"):
                va, vb = task[a][metric], task[b][metric]
                t[metric] = {"candidate": va, "control": vb,
                             "relative_change": (va - vb) / vb if vb else None}
            contrasts[f"{a}_vs_{b}"] = t
    # per-query paired bootstrap on top3 difference
    def per_query_top3(key):
        out = []
        for qi in range(queries.size):
            sel = [r_ for r_ in rows if r_["query"] == int(queries[qi])]
            if len(sel) < 4:
                out.append(np.nan)
                continue
            s = np.asarray([r_[key] for r_ in sel])
            d = np.asarray([r_["dy"] for r_ in sel])
            o = np.argsort(-s, kind="stable")
            out.append(float(d[o[:3]].mean()))
        return np.asarray(out)

    pq = {k: per_query_top3(v) for k, v in keys.items()}
    mask = np.isfinite(pq["COHERENT"])
    groups = np.asarray([str(scaf[int(q)]) for q in queries[mask]])
    for b in ("BAG", "MORGAN", "ATOM"):
        contrasts[f"COHERENT_vs_{b}"]["top3_paired_bootstrap"] = C.cluster_bootstrap_two(
            pq["COHERENT"][mask], pq[b][mask], groups)

    # ---- branch decisions ----------------------------------------------
    gate_engineering = bool(
        C.read_json(C.ANALYSIS / "verification.json")["canonicalisation"]["n_ok"] == 100
        and C.read_json(C.ANALYSIS / "solver_audit.json")["real_pair_audit"]["S2_permutation"]["ok"] == 100
        and C.read_json(C.ANALYSIS / "solver_audit.json")["real_pair_audit"]["S1_identity"]["ok"] == 20)
    nontrivial = (map_differs & ((np.abs(cdiff) >= 0.02) | (np.abs(mdiff) >= 1.0)))
    frac_nontrivial = float(nontrivial.mean())
    frac_top3_change = org["ranking_change"]["frac_queries_top3_jaccard_lt_1"]
    alignment_active = bool(gate_engineering and (frac_nontrivial >= 0.20 or frac_top3_change >= 0.10))
    def rel(key, base):
        v, b = task[key]["top3_abs_dy"], task[base]["top3_abs_dy"]
        return (v - b) / b if b else None
    chk_c = task["COHERENT"]["top3_by_split"]
    chk_b = task["BAG"]["top3_by_split"]
    chk_m = task["MORGAN"]["top3_by_split"]
    no_reversal = all((chk_c[s] is not None and chk_b[s] is not None and chk_m[s] is not None and
                       chk_c[s] <= max(chk_b[s], chk_m[s]) * 1.02) for s in ("check", "valid"))
    task_signal = bool(alignment_active and rel("COHERENT", "BAG") is not None and
                       (rel("COHERENT", "BAG") <= -0.03 or rel("COHERENT", "MORGAN") <= -0.03)
                       and no_reversal)
    motif_over_atom = bool(alignment_active and rel("COHERENT", "ATOM") is not None and
                           (rel("COHERENT", "ATOM") <= -0.02 or
                            same_bag["coherent_accuracy"] - same_bag["atom_accuracy"] >= 0.03))
    decisions = {
        "engineering_gates_pass": gate_engineering,
        "frac_pairs_nontrivial_organisation_difference": frac_nontrivial,
        "frac_queries_top3_changed": frac_top3_change,
        "frac_map_A_ne_C": org["frac_map_A_ne_C"],
        "ALIGNMENT_ACTIVE": alignment_active,
        "ALIGNMENT_TASK_SIGNAL": task_signal,
        "MOTIF_OVER_ATOM_SIGNAL": motif_over_atom,
        "no_reversal_across_splits": bool(no_reversal),
        "top3_relative_change_coherent_vs_bag": rel("COHERENT", "BAG"),
        "top3_relative_change_coherent_vs_morgan": rel("COHERENT", "MORGAN"),
        "top3_relative_change_coherent_vs_atom": rel("COHERENT", "ATOM"),
        "top3_relative_change_atom_vs_bag": rel("ATOM", "BAG"),
        "same_bag_pair_accuracy": same_bag,
        "decision_rule": ("ALIGNMENT_ACTIVE = engineering gates pass AND "
                          "(>=20% nontrivial organisation differences OR >=10% of queries with a "
                          "changed Top-3 reference set); ALIGNMENT_TASK_SIGNAL = Top-3 mean |dy| "
                          "improves >=3% vs BAG or MORGAN with no split reversal; "
                          "MOTIF_OVER_ATOM_SIGNAL = >=2% Top-3 improvement vs ATOM or >=3pp "
                          "same-bag ranking accuracy"),
        "support": {"n_queries": int(queries.size), "n_pairs": len(rows),
                    "mean_refs_per_query": float(meta["n_refs_actual"]["mean"]),
                    "n_short_candidate_lists": int(meta["n_refs_actual"]["n_short"])},
        "implication": {
            "route_A_B_minimal": bool(alignment_active),
            "route_C": bool(alignment_active and (task_signal or motif_over_atom)),
            "route_B_complex": bool(alignment_active),
            "route_D": bool(alignment_active and (motif_over_atom or task_signal))}}

    out = {"round_id": C.ROUND_ID, "environment": C.environment(),
           "candidate_meta": meta, "organisation": org, "task_relevance": task,
           "same_bag_pairs": same_bag, "contrasts": contrasts, "branch_decisions": decisions,
           "wall_clock_seconds": time.perf_counter() - T0}
    C.write_json(C.ANALYSIS / "alignment_statistics.json", out)
    C.write_json(C.ANALYSIS / "branch_decisions.json", decisions)

    # per-pair table
    fields = ["query", "ref", "split", "bag_full", "bag_all", "morgan", "atom_A", "coherent_C",
              "coherent_cover", "c_on_a", "m_best", "U", "n_bag_full", "n_match_C", "n_match_A",
              "n_match_best", "n_atoms_A", "n_atoms_C", "same_map", "status", "n_shared_types",
              "seconds", "dy"]
    with (C.ANALYSIS / "reference_ranking.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(decisions, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
