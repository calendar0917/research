"""Phase 2B — real structural containment vs matched ordinary co-occurrence.

Only same-granularity 2->3 and 3->4 extensions whose *attributed canonical graphs*
satisfy ``S = induced connected subgraph of L`` are considered.  Support gates and
the ranking use D_fit only; the control match never reads labels, predictions or
residuals.
"""

from __future__ import annotations

import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K
import phase2_teacher_gap as P2

MAX_RELATIONS = 12
GATE = K.FROZEN["composition"]["support_gates"]
DEGEN = K.FROZEN["composition"]["degenerate_if_train_rms_lt_fraction_of_item_rms"]


# ---------------------------------------------------------------------------
# canonical containment at the structure-type level
# ---------------------------------------------------------------------------


def subgraph_keys(key: str, granularity: str, k: int) -> set[str]:
    """Canonical keys of all connected induced ``k``-node subgraphs of one type."""
    nodes, edges = K._key_tuple(key)
    n = len(nodes)
    edge_map = {tuple(sorted((i, j))): a for i, j, a in edges}
    out: set[str] = set()
    for sub in itertools.combinations(range(n), k):
        sub = tuple(sub)
        pos = {v: p for p, v in enumerate(sub)}
        es = [(pos[a], pos[b], a_) for (a, b), a_ in edge_map.items() if a in pos and b in pos]
        es = [(min(i, j), max(i, j), a_) for i, j, a_ in es]
        # connected?
        nbr = defaultdict(set)
        for i, j, _ in es:
            nbr[i].add(j)
            nbr[j].add(i)
        seen = {0}
        frontier = [0]
        while frontier:
            x = frontier.pop()
            for y in nbr[x]:
                if y not in seen:
                    seen.add(y)
                    frontier.append(y)
        if len(seen) != k:
            continue
        atoms = tuple(tuple(int(v) for v in nodes[i]) for i in sub)
        # canonicalise exactly like the frozen enumerator (complete invariant)
        atoms_arr = np.zeros((k, max(len(a) for a in atoms)), dtype=np.int64)
        for i, a in enumerate(atoms):
            atoms_arr[i, :len(a)] = a
        bond_attr = {(int(i), int(j)): tuple(int(v) for v in a) for i, j, a in es}
        order = tuple(sorted(range(k), key=lambda i: (atoms[i], i)))
        # exhaustive min over node orderings that keep attribute order (k <= 4)
        best = None
        for perm in itertools.permutations(range(k)):
            if tuple(atoms[p] for p in perm) != tuple(atoms[i] for i in order):
                continue
            pos = {v: p for p, v in enumerate(perm)}
            node_part = tuple(atoms[v] for v in perm)
            edge_part = tuple(sorted((min(pos[i], pos[j]), max(pos[i], pos[j]), a_)
                                     for (i, j), a_ in bond_attr.items()))
            cand = (node_part, edge_part)
            if best is None or cand < best:
                best = cand
        out.add(str(best))
    return out


def containment_pairs() -> list[dict]:
    lp = K.lipo()
    keys = lp.keys()
    gran = lp.granularity()
    fam = lp.family()
    n_nodes = np.array([len(K._key_tuple(k)[0]) for k in keys])
    pools = {("COARSE", 2, 3): [], ("COARSE", 3, 4): [], ("FULL", 2, 3): [], ("FULL", 3, 4): []}
    for g in ("COARSE", "FULL"):
        for k in (2, 3):
            idx_k = [i for i in range(len(keys)) if gran[i] == g and n_nodes[i] == k]
            idx_k1 = [i for i in range(len(keys)) if gran[i] == g and n_nodes[i] == k + 1]
            lookup = {keys[i]: i for i in idx_k}
            for L in idx_k1:
                for sk in subgraph_keys(keys[L], g, k):
                    if sk in lookup:
                        pools[(g, k, k + 1)].append({"S": int(lookup[sk]), "L": int(L)})
    # deduplicate identical (S,L) pairs
    out = []
    for key, lst in pools.items():
        seen = set()
        for r in lst:
            t = (r["S"], r["L"])
            if t in seen:
                continue
            seen.add(t)
            out.append({"granularity": key[0], "k": key[1], "S": r["S"], "L": r["L"]})
    return out


def support_stats() -> dict[str, np.ndarray]:
    lp = K.lipo()
    X = lp.structure_counts()
    fit = lp.d_fit
    # int32, not int8: the joint-support product accumulates up to 2659 and an int8
    # accumulator wraps silently (found and fixed during Phase 2B verification).
    B = (X[fit] > 0).astype(np.int32)
    doc = np.asarray(B.sum(axis=0)).ravel().astype(np.int64)
    sc = lp.scaffold[fit]
    codes, inv = np.unique(sc, return_inverse=True)
    coo = B.tocoo()
    seen = np.zeros((codes.size, B.shape[1]), dtype=bool)
    seen[inv[coo.row], coo.col] = True
    scaffold = seen.sum(axis=0).astype(np.int64)
    joint = (B.T @ B).toarray().astype(np.int64)
    return {"B": B, "doc": doc, "scaffold": scaffold, "joint": joint}


def gated_candidates(pairs: list[dict], st: dict[str, np.ndarray]) -> dict:
    lp = K.lipo()
    B = st["B"]
    doc, scaffold, joint = st["doc"], st["scaffold"], st["joint"]
    rows = []
    for p in pairs:
        S, L = p["S"], p["L"]
        both = int(joint[S, L])
        s_only = int(doc[S] - both)
        l_only = int(doc[L] - both)
        # scaffold counts for the two groups
        both_mask = np.asarray(B[:, S].multiply(B[:, L]).todense()).ravel() > 0
        s_only_mask = (B[:, S].toarray().ravel() > 0) & (B[:, L].toarray().ravel() == 0)
        sc_both = int(np.unique(lp.scaffold[lp.d_fit][both_mask]).size)
        sc_sonly = int(np.unique(lp.scaffold[lp.d_fit][s_only_mask]).size)
        rows.append({**p, "both": both, "s_only": s_only, "l_only": l_only,
                     "scaffolds_both": sc_both, "scaffolds_s_only": sc_sonly,
                     "doc_S": int(doc[S]), "doc_L": int(doc[L])})
    ok = [r for r in rows if r["s_only"] >= GATE["s_only"] and r["both"] >= GATE["both"]
          and r["scaffolds_both"] >= GATE["scaffolds_each"]
          and r["scaffolds_s_only"] >= GATE["scaffolds_each"]
          and r["doc_S"] >= GATE["both"] and r["doc_L"] >= GATE["s_only"]]
    ok.sort(key=lambda r: (-min(r["s_only"], r["both"]), lp.keys()[r["S"]], lp.keys()[r["L"]]))
    chosen: list[dict] = []
    per_base: Counter = Counter()
    seen_column_sets = set()
    for rank, r in enumerate(ok):
        if per_base[(r["granularity"], r["S"])] >= K.FROZEN["composition"]["max_extensions_per_base"]:
            continue
        sig = (r["granularity"], r["S"], r["L"])
        if sig in seen_column_sets:
            continue
        seen_column_sets.add(sig)
        r = dict(r)
        r["rank"] = len(chosen)
        chosen.append(r)
        per_base[(r["granularity"], r["S"])] += 1
        if len(chosen) >= MAX_RELATIONS:
            break
    # B208 -> E95 anchor by key (never by column number)
    tgt = K.targets()
    anchor = None
    for r in rows:
        if r["S"] == tgt["B"]["column"] and r["L"] == tgt["E"]["column"]:
            anchor = r
    anchor_in = any(r["S"] == tgt["B"]["column"] and r["L"] == tgt["E"]["column"]
                    for r in chosen)
    if anchor is not None and not anchor_in:
        if (anchor["s_only"] >= GATE["s_only"] and anchor["both"] >= GATE["both"]
                and anchor["scaffolds_both"] >= GATE["scaffolds_each"]
                and anchor["scaffolds_s_only"] >= GATE["scaffolds_each"]):
            chosen = chosen[:MAX_RELATIONS - 1] + [dict(anchor, rank=MAX_RELATIONS - 1,
                                                       anchor=True)]
    else:
        for r in chosen:
            if r["S"] == tgt["B"]["column"] and r["L"] == tgt["E"]["column"]:
                r["anchor"] = True
    return {"n_type_level_pairs": len(pairs), "n_passing_gates": len(ok),
            "gate": GATE, "chosen": chosen, "anchor_stats": anchor,
            "anchor_in_chosen": anchor_in or bool(chosen and chosen[-1].get("anchor")),
            "top_20_by_support": [{k2: r[k2] for k2 in ("granularity", "k", "S", "L", "both",
                                                        "s_only", "doc_S", "doc_L",
                                                        "scaffolds_both", "scaffolds_s_only")}
                                  for r in ok[:20]]}


# ---------------------------------------------------------------------------
# items, residualisation, controls
# ---------------------------------------------------------------------------


def design_and_items(scaling: str = "support_rms") -> dict:
    lp = K.lipo()
    X = lp.design_norm()
    basis = K.Basis(X, lp.d_fit, scaling=scaling)
    M = basis.matrix()
    return {"X": X, "basis": basis, "M": M, "scaling": scaling}


def col_columns(basis: K.Basis, j: int) -> list[int]:
    return [i for i, p in enumerate(basis.parent) if p == j]


def item_residualise(jS: int, jL: int, d: dict) -> dict:
    """h_SL = x_S*x_L, residualised on D_fit onto the constant, size basis, S, L basis.

    ``jS``/``jL`` are structure-block columns (0 = first COARSE column); the design
    matrix has the two size terms first, so the design column is ``jS + N_SIZE``.
    """
    lp = K.lipo()
    X, basis = d["X"], d["basis"]
    dS, dL = int(jS) + K.N_SIZE, int(jL) + K.N_SIZE
    xS = np.asarray(X[:, dS].todense()).ravel()
    xL = np.asarray(X[:, dL].todense()).ravel()
    h = xS * xL
    reg_cols = [0] + [i for i, kd in enumerate(basis.kind) if kd == "size"] \
        + col_columns(basis, dS) + col_columns(basis, dL)
    Z = basis.matrix()[lp.d_fit][:, reg_cols]
    Zd = np.asarray(Z.todense())
    y = h[lp.d_fit]
    coef, *_ = np.linalg.lstsq(Zd, y, rcond=None)
    hres = h - np.asarray(basis.matrix()[:, reg_cols].todense()) @ coef
    rms_h = float(np.sqrt(np.mean(h[lp.d_fit] ** 2)))
    rms_res = float(np.sqrt(np.mean(hres[lp.d_fit] ** 2)))
    return {"h": h, "h_res": hres, "rms_h": rms_h, "rms_res": rms_res,
            "degenerate": bool(rms_res < DEGEN * max(rms_h, 1e-12)),
            "projection_columns": len(reg_cols), "projection_coef": [float(v) for v in coef],
            "h_support": int((h > 0).sum()),
            "h_res_support": int((np.abs(hres) > 1e-12).sum())}


def presence_stats(j: int, st: dict) -> dict:
    B = st["B"]
    v = B[:, j].toarray().ravel()
    cnt = np.asarray(K.lipo().structure_counts()[K.lipo().d_fit][:, j].todense()).ravel()
    return {"doc": float(v.mean()), "nonzero_mean": float(cnt[cnt > 0].mean())
            if (cnt > 0).any() else 0.0,
            "nonzero_std": float(cnt[cnt > 0].std()) if (cnt > 0).sum() > 1 else 0.0,
            "nonzero_q50": float(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0.0,
            "nonzero_q90": float(np.quantile(cnt[cnt > 0], 0.9)) if (cnt > 0).any() else 0.0}


def match_controls(cands: list[dict], all_pairs: list[dict], st: dict, d: dict) -> list[dict]:
    lp = K.lipo()
    gram = np.asarray(st["B"].T @ st["B"].todense() if False else
                      (st["B"].T @ st["B"]).todense())
    doc = st["doc"].astype(float)
    n_fit = int(lp.d_fit.size)
    # containment set for exclusion (either direction, same granularity & size combination)
    contain = set((r["S"], r["L"]) for r in all_pairs)
    contain |= set((r["L"], r["S"]) for r in all_pairs)
    presence = {j: presence_stats(j, st) for j in range(lp.n_struct)}
    keys = lp.keys()
    gran = lp.granularity()
    n_nodes = np.array([len(K._key_tuple(k)[0]) for k in keys])

    def presence_corr(a: int, b: int) -> float:
        va = st["B"][:, a].toarray().ravel()
        vb = st["B"][:, b].toarray().ravel()
        if va.std() == 0 or vb.std() == 0:
            return 0.0
        return float(np.corrcoef(va, vb)[0, 1])

    out = []
    used_controls: set[tuple[int, int]] = set()
    for c in cands:
        S, L = c["S"], c["L"]
        g, k = c["granularity"], c["k"]
        target = {"doc_S": doc[S] / n_fit, "doc_L": doc[L] / n_fit,
                  "joint": gram[S, L] / n_fit,
                  "corr": presence_corr(S, L),
                  "cnt_S": presence[S]["nonzero_mean"], "cnt_L": presence[L]["nonzero_mean"],
                  "cntq_S": presence[S]["nonzero_q90"], "cntq_L": presence[L]["nonzero_q90"]}
        pool = [j for j in range(lp.n_struct)
                if gran[j] == g and n_nodes[j] == k]
        pool1 = [j for j in range(lp.n_struct)
                 if gran[j] == g and n_nodes[j] == k + 1]
        best = None
        for s2 in pool:
            if s2 == S or s2 == L:
                continue
            dS = abs(doc[s2] / n_fit - target["doc_S"])
            for l2 in pool1:
                if l2 == L or l2 == S or l2 == s2:
                    continue
                if (s2, l2) in contain or (s2, l2) in used_controls:
                    continue
                dL = abs(doc[l2] / n_fit - target["doc_L"])
                if dS > 0.25 or dL > 0.25:
                    continue
                dj = abs(gram[s2, l2] / n_fit - target["joint"])
                dc = abs(presence_corr(s2, l2) - target["corr"])
                dcs = abs(presence[s2]["nonzero_mean"] - target["cnt_S"]) / max(target["cnt_S"], 1e-9)
                dcl = abs(presence[l2]["nonzero_mean"] - target["cnt_L"]) / max(target["cnt_L"], 1e-9)
                cost = (dS + dL) * 4 + dj * 4 + dc + 0.5 * (dcs + dcl)
                key = (cost, keys[s2], keys[l2], s2, l2)
                if best is None or key < best[0]:
                    best = (key, s2, l2, {"dS": dS, "dL": dL, "djoint": dj, "dcorr": dc,
                                         "dcount_S": dcs, "dcount_L": dcl})
        if best is None:
            out.append({**c, "control": None, "control_match": "CONTROL_MATCH_WEAK"})
            continue
        used_controls.add((int(best[1]), int(best[2])))
        out.append({**c, "control": {"S": int(best[1]), "L": int(best[2]),
                                     "S_key": keys[best[1]], "L_key": keys[best[2]],
                                     "distance_components": best[3],
                                     "cost": float(best[0][0])}})
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    lp = K.lipo()
    tgt = K.targets()
    all_pairs = containment_pairs()
    st = support_stats()
    cand = gated_candidates(all_pairs, st)
    per_scaling = {}
    for scaling in P2.SCALINGS:
        per_scaling[scaling] = run_scaling(lp, all_pairs, st, cand, scaling)
    K.write_json(K.ANALYSIS / "composition_candidates.json", per_scaling["support_rms"]["candidates"])
    K.write_json(K.ANALYSIS / "surrogate_contrasts.json", {
        "round_id": K.ROUND_ID,
        "per_scaling": {k: {"contrasts": v["contrasts"], "contributions": v["contributions"],
                            "n_items": v["n_items"], "item_scales": v["item_scales"]}
                        for k, v in per_scaling.items()},
        "note": ("support_rms is the primary scaling (contribution amplitude per column, the "
                 "reading that keeps rare structures from being un-penalised); column_rms is a "
                 "sensitivity. 'P-CONTAIN x P-COOCCUR' is the only containment-specific "
                 "contrast."),
    })
    for scaling, v in per_scaling.items():
        print(f"[phase2b] {scaling}: usable relations {v['n_items']}")
        for k, c in v["contrasts"].items():
            if "D_check" in k or "official_Valid" in k:
                print(f"[phase2b]   {k}: ADD {c['P-ADD']['fidelity_rmse']:.3f} "
                      f"CONTAIN {c['P-CONTAIN']['fidelity_rmse']:.3f} "
                      f"COOCCUR {c['P-COOCCUR']['fidelity_rmse']:.3f} | y "
                      f"{c['P-ADD']['y_rmse']:.3f}/{c['P-CONTAIN']['y_rmse']:.3f}/"
                      f"{c['P-COOCCUR']['y_rmse']:.3f}")


def run_scaling(lp, all_pairs, st, cand, scaling: str) -> dict:
    d = design_and_items(scaling)

    usable = []
    with_items: list[dict] = []
    for c in cand["chosen"]:
        item = item_residualise(c["S"], c["L"], d)
        c = dict(c)
        c["item"] = {k: item[k] for k in ("rms_h", "rms_res", "degenerate", "h_support",
                                          "projection_columns")}
        c["_item"] = item
        with_items.append(c)
        if not item["degenerate"]:
            usable.append(c)
    matched = match_controls(usable, all_pairs, st, d)
    # controls must be usable and non-degenerate; drop the pair on either side otherwise
    final = []
    matched_all = [dict(c) for c in matched]
    for c in matched:
        if c["control"] is None:
            c["dropped"] = "CONTROL_MATCH_WEAK"
            continue
        ci = item_residualise(c["control"]["S"], c["control"]["L"], d)
        c["control"]["item"] = {k: ci[k] for k in ("rms_h", "rms_res", "degenerate",
                                                   "h_support", "projection_columns")}
        c["_control_item"] = ci
        if ci["degenerate"]:
            c["dropped"] = "CONTROL_ITEM_DEGENERATE"
            continue
        final.append(c)
    n_items = len(final)
    # record the anchor whenever it passed the D_fit support gates, even if its product item
    # is degenerate and therefore excluded from the probe
    tgt_spec = K.targets()
    anchor_rec = next((dict(c) for c in with_items
                       if c["S"] == tgt_spec["B"]["column"]
                       and c["L"] == tgt_spec["E"]["column"]), None)

    # ---- three surrogates, both tasks, both penalties ----
    X, basis = d["X"], d["basis"]
    M = basis.matrix()
    rms_scale = {i: float(np.sqrt(np.mean(M[lp.d_fit, i].toarray() ** 2))) for i in range(M.shape[1])}
    contain_cols = np.column_stack([c["_item"]["h_res"] for c in final]) if final else np.zeros((lp.n, 0))
    cooc_cols = np.column_stack([c["_control_item"]["h_res"] for c in final]) if final else np.zeros((lp.n, 0))
    # scale each new item by its fixed D_fit RMS, exactly like the basis columns
    def scale_items(A: np.ndarray) -> np.ndarray:
        if A.shape[1] == 0:
            return A
        out = A.copy()
        for j in range(A.shape[1]):
            r = float(np.sqrt(np.mean(A[lp.d_fit, j] ** 2)))
            out[:, j] = A[:, j] / (r if r > 0 else 1.0)
        return out
    contain_scaled = scale_items(contain_cols)
    cooc_scaled = scale_items(cooc_cols)
    item_scales = {"contain": [float(np.sqrt(np.mean(contain_cols[lp.d_fit, j] ** 2)))
                               for j in range(contain_cols.shape[1])],
                   "cooccur": [float(np.sqrt(np.mean(cooc_cols[lp.d_fit, j] ** 2)))
                               for j in range(cooc_cols.shape[1])]}

    targets = {"DISTILL": K.predictions("check")["MLP-NORM"], "SUPERVISED": lp.y}
    rows_eval = {"D_fit": lp.d_fit, "D_check": lp.d_check, "official_Valid": lp.split["valid"]}
    systems = {"P-ADD": K.ridge_system(M, lp.d_fit)}
    if n_items:
        systems["P-CONTAIN"] = K.ridge_system(M, lp.d_fit,
                                              sp.csr_matrix(contain_scaled))
        systems["P-COOCCUR"] = K.ridge_system(M, lp.d_fit,
                                              sp.csr_matrix(cooc_scaled))
    records: list[dict] = []
    models: dict[str, dict] = {}
    for lam in P2.LAMBDAS:
        for task, target in targets.items():
            for name, sysm in systems.items():
                m = K.ridge_fit_system(sysm, target, lp.d_fit, lam)
                models[f"{name}|{task}|{lam}"] = m
                for en, erows in rows_eval.items():
                    extra = (sp.csr_matrix(contain_scaled) if name == "P-CONTAIN"
                             else sp.csr_matrix(cooc_scaled) if name == "P-COOCCUR" else None)
                    p = K.ridge_predict(m, M, erows, extra=extra)
                    records.append({
                        "model": name, "scaling": scaling, "task": task, "lam": lam,
                        "evaluation": en,
                        "n": int(erows.size),
                        "rmse_vs_MLP_prediction": K.rmse(
                            K.predictions("check")["MLP-NORM"][erows], p),
                        "corr_with_MLP_prediction": K.corr(
                            K.predictions("check")["MLP-NORM"][erows], p),
                        "explained_variance_of_MLP_prediction": K.r2(
                            K.predictions("check")["MLP-NORM"][erows], p),
                        "rmse_vs_y": K.rmse(lp.y[erows], p),
                        "mae_vs_y": K.mae(lp.y[erows], p),
                        "explained_variance_of_y": K.r2(lp.y[erows], p),
                        "effective_dof": K.effective_dof(m),
                        "n_items": int(n_items),
                    })
    # ---- contrasts ----
    def get(model, task, lam, ev, field):
        for r in records:
            if (r["model"] == model and r["task"] == task and r["lam"] == lam
                    and r["evaluation"] == ev):
                return r[field]
        return None

    contrasts = {}
    for lam in P2.LAMBDAS:
        for task in targets:
            for ev in rows_eval:
                key = f"{task}|lam={lam}|{ev}"
                row = {}
                for model in ("P-ADD", "P-CONTAIN", "P-COOCCUR"):
                    row[model] = {"fidelity_rmse": get(model, task, lam, ev,
                                                      "rmse_vs_MLP_prediction"),
                                  "fidelity_r2": get(model, task, lam, ev,
                                                     "explained_variance_of_MLP_prediction"),
                                  "y_rmse": get(model, task, lam, ev, "rmse_vs_y")}
                row["contrast_P-CONTAIN_minus_P-ADD_fidelity"] = (
                    row["P-CONTAIN"]["fidelity_rmse"] - row["P-ADD"]["fidelity_rmse"])
                row["contrast_P-COOCCUR_minus_P-ADD_fidelity"] = (
                    row["P-COOCCUR"]["fidelity_rmse"] - row["P-ADD"]["fidelity_rmse"])
                row["contrast_true_vs_matched_fidelity"] = (
                    row["P-CONTAIN"]["fidelity_rmse"] - row["P-COOCCUR"]["fidelity_rmse"])
                row["contrast_P-CONTAIN_minus_P-ADD_y_rmse"] = (
                    row["P-CONTAIN"]["y_rmse"] - row["P-ADD"]["y_rmse"])
                row["contrast_P-COOCCUR_minus_P-ADD_y_rmse"] = (
                    row["P-COOCCUR"]["y_rmse"] - row["P-ADD"]["y_rmse"])
                row["contrast_true_vs_matched_y_rmse"] = (
                    row["P-CONTAIN"]["y_rmse"] - row["P-COOCCUR"]["y_rmse"])
                contrasts[key] = row

    # ---- item contributions ----
    payload_rel = []
    for c in final:
        rec = {k: c[k] for k in ("granularity", "k", "S", "L", "both", "s_only", "l_only",
                                 "doc_S", "doc_L", "scaffolds_both", "scaffolds_s_only",
                                 "rank", "item", "control")}
        rec["anchor"] = bool(c.get("anchor", False))
        rec["S_key"] = lp.keys()[c["S"]]
        rec["L_key"] = lp.keys()[c["L"]]
        rec["S_family"] = str(lp.family()[c["S"]])
        rec["L_family"] = str(lp.family()[c["L"]])
        payload_rel.append(rec)

    contributions = {}
    for lam in P2.LAMBDAS:
        for task in targets:
            for name in ("P-CONTAIN", "P-COOCCUR"):
                if f"{name}|{task}|{lam}" not in models:
                    continue
                m = models[f"{name}|{task}|{lam}"]
                w = m["w"][M.shape[1]:]
                contrib = {}
                for j, c in enumerate(final):
                    beta = float(w[j])
                    col = contain_scaled[:, j] if name == "P-CONTAIN" else cooc_scaled[:, j]
                    if name == "P-COOCCUR":
                        beta = float(w[j])
                    for ev, erows in rows_eval.items():
                        prod_support = int((np.abs(c["_item"]["h"][erows]) > 0).sum()) \
                            if name == "P-CONTAIN" else \
                            int((np.abs(c["_control_item"]["h"][erows]) > 0).sum())
                        contrib.setdefault(ev, []).append({
                            "index": j,
                            "relation": (f"S{c['S']}->L{c['L']}" if name == "P-CONTAIN"
                                         else f"S{c['control']['S']}~L{c['control']['L']}"),
                            "relation_keys": (
                                {"S": lp.keys()[c["S"]], "L": lp.keys()[c["L"]]}
                                if name == "P-CONTAIN" else
                                {"S": lp.keys()[c["control"]["S"]],
                                 "L": lp.keys()[c["control"]["L"]]}),
                            "beta": beta,
                            "rms_contribution": float(beta * np.sqrt(np.mean(col[erows] ** 2))),
                            "product_support_n": prod_support,
                            "nonzero_residual_n": int((col[erows] != 0).sum()),
                        })
                contributions[f"{name}|{task}|{lam}"] = contrib

    out = {
        "round_id": K.ROUND_ID,
        "environment": K.environment(),
        "scaling": scaling,
        "candidates": {k: v for k, v in cand.items() if k != "chosen"},
        "chosen_relations": payload_rel,
        "anchor": ({"S": anchor_rec["S"], "L": anchor_rec["L"],
                    "S_key": lp.keys()[anchor_rec["S"]],
                    "L_key": lp.keys()[anchor_rec["L"]],
                    "both": anchor_rec["both"], "s_only": anchor_rec["s_only"],
                    "doc_S": anchor_rec["doc_S"], "doc_L": anchor_rec["doc_L"],
                    "scaffolds_both": anchor_rec["scaffolds_both"],
                    "scaffolds_s_only": anchor_rec["scaffolds_s_only"],
                    "product_item": anchor_rec["item"],
                    "entered_probe": any(c["S"] == anchor_rec["S"]
                                         and c["L"] == anchor_rec["L"] for c in final)}
                   if anchor_rec is not None else None),
        "chosen_but_not_usable": [
            {"S": c["S"], "L": c["L"], "reason": c.get("dropped", "degenerate product item")}
            for c in with_items if not any(c["S"] == x["S"] and c["L"] == x["L"]
                                          for x in final)],
        "dropped": [{"S": c["S"], "L": c["L"], "reason": c.get("dropped")}
                    for c in matched if c.get("dropped")],
        "n_usable_relations": n_items,
        "n_parameters_added_per_arm": int(n_items),
        "item_scaling_rms": item_scales,
        "task_and_penalty_settings": {"tasks": list(targets), "lambdas": list(P2.LAMBDAS)},
        "interpretation_guard": (
            "Population products are mechanism probes, not architectures. A product of two "
            "structures uses only the two existing counts, so it cannot introduce new instance "
            "information. A gain over P-ADD would not prove a causal interaction, and a gain of "
            "P-CONTAIN over P-COOCCUR is the only statement about real containment."),
    }
    # append the composition rows to the shared surrogate metrics table
    import csv
    path = K.ANALYSIS / f"surrogate_metrics_{scaling}.csv"
    fieldnames = ["model", "scaling", "task", "lam", "evaluation", "n",
                  "rmse_vs_MLP_prediction", "corr_with_MLP_prediction",
                  "explained_variance_of_MLP_prediction", "rmse_vs_y", "mae_vs_y",
                  "explained_variance_of_y", "effective_dof", "n_items"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in P2._add_rows:
            w.writerow({k: r.get(k) for k in fieldnames})
        for r in records:
            w.writerow({k: r.get(k) for k in fieldnames})
    if scaling == "support_rms":
        # primary table: both surrogate families
        import shutil
        shutil.copy(path, K.ANALYSIS / "surrogate_metrics.csv")
    preds_out = {}
    for name, sysm in systems.items():
        for lam in P2.LAMBDAS:
            for task, target in targets.items():
                m = models[f"{name}|{task}|{lam}"]
                extra = (sp.csr_matrix(contain_scaled) if name == "P-CONTAIN"
                         else sp.csr_matrix(cooc_scaled) if name == "P-COOCCUR" else None)
                preds_out[f"{name}__{task}__{lam}"] = K.ridge_predict(m, M, None, extra=extra)
                preds_out[f"{name}__{task}__{lam}__itemcontrib"] = (
                    (contain_scaled @ m["w"][M.shape[1]:]) if name == "P-CONTAIN"
                    else (cooc_scaled @ m["w"][M.shape[1]:]) if name == "P-COOCCUR"
                    else np.zeros(lp.n))
    # NOTE: run_scaling is called once per basis scaling; never let the sensitivity
    # (column_rms) run overwrite the primary predictions that later phases read.
    np.savez_compressed(K.DATA / f"surrogate_predictions_{scaling}.npz", **preds_out)
    if scaling == "support_rms":
        np.savez_compressed(K.DATA / "surrogate_predictions.npz", **preds_out)
    np.savez_compressed(K.DATA / "surrogate_fits_composition.npz",
                        **{k.replace("|", "__"): np.concatenate([v["w"], [v["b"]]])
                           for k, v in models.items()})
    return {"candidates": out, "contrasts": contrasts, "contributions": contributions,
            "n_items": int(n_items), "item_scales": item_scales}


if __name__ == "__main__":
    main()
