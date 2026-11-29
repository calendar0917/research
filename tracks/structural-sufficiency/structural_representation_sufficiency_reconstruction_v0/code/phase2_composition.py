"""Phase 2 — can the frozen frequent-subgraph dictionary compose the graphs losslessly,
and what does that representation actually cost?

Three codes per molecule:

  CODE-ATOM   the original attributed graph, implicit consecutive atom addresses
  CODE-ALL    every real instance whose FULL key is in the frozen CHECK FULL vocabulary
  CODE-COVER  a deterministic greedy positive-net-benefit subset of those instances

All three are serialised with the same unsigned-varint field stream and decoded back
independently.  No task label, prediction or error is read anywhere in this phase.
"""

from __future__ import annotations

import heapq
import time
from collections import Counter, defaultdict

import numpy as np

import srs_common as S

T0 = time.time()
NC = None  # number of COARSE columns (set in main)


# ---------------------------------------------------------------------------
# record sizes (bytes) of the fixed field format
# ---------------------------------------------------------------------------


def atom_cost(attrs) -> int:
    return sum(S.uv_len(int(v)) for v in attrs)


def vertex_record_cost(v: int, attrs) -> int:
    return S.uv_len(v) + atom_cost(attrs)


def edge_record_cost(i: int, j: int, battr) -> int:
    return S.uv_len(i) + S.uv_len(j) + sum(S.uv_len(int(v)) for v in battr)


def occ_cost(mid: int, slots) -> int:
    return S.uv_len(mid) + sum(S.uv_len(int(v)) for v in slots)


# ---------------------------------------------------------------------------
# dictionary templates
# ---------------------------------------------------------------------------


_TEMPLATE_CACHE: dict[int, dict] = {}


def template(motif_id: int) -> dict:
    """Canonical attributed template of a frozen FULL vocabulary column."""
    hit = _TEMPLATE_CACHE.get(motif_id)
    if hit is not None:
        return hit
    nodes, edges = S.key_graph(S.parsed_col(NC + motif_id))
    hit = {"motif_id": int(motif_id), "nodes": nodes, "edges": edges, "k": len(nodes)}
    _TEMPLATE_CACHE[motif_id] = hit
    return hit


def template_bytes(t: dict) -> int:
    w = S.Writer()
    w.uv(t["k"])
    for a in t["nodes"]:
        for x in a:
            w.uv(int(x))
    w.uv(len(t["edges"]))
    for i, j, a in t["edges"]:
        w.uv(i)
        w.uv(j)
        for x in a:
            w.uv(int(x))
    return len(w)


# ---------------------------------------------------------------------------
# per-molecule candidate instances (FULL vocabulary matches only)
# ---------------------------------------------------------------------------


def full_candidates(g: int, mol: dict | None = None) -> list[dict]:
    mol = S.molecule_graph(g) if mol is None else mol
    gi = S.graph_instances(g)
    inst = S.instances()
    cols = inst["fu_col_of_id"][gi["id_fu"]]
    out = []
    for row, col in zip(gi["index"].tolist(), cols.tolist()):
        if col < 0:
            continue
        mid = int(col) - NC
        nodes = S.instance_nodes(int(row))
        order = S.instance_order(int(row))
        slots = [int(nodes[p]) for p in order]
        out.append({"motif_id": mid, "nodes": [int(x) for x in nodes],
                    "slots": slots, "k": len(nodes)})
    out.sort(key=lambda o: (o["motif_id"], o["nodes"]))
    return out


# ---------------------------------------------------------------------------
# encoders / decoder
# ---------------------------------------------------------------------------


def encode_atom(mol: dict) -> bytes:
    w = S.Writer()
    w.uv(1)
    w.uv(mol["n_atoms"])
    for a in mol["atoms"]:
        for x in a:
            w.uv(int(x))
    w.uv(len(mol["edges"]))
    for i, j, b in mol["edges"]:
        w.uv(i)
        w.uv(j)
        for x in b:
            w.uv(int(x))
    return bytes(w.buf)


def _residuals(mol: dict, occurrences: list[dict]) -> tuple[list[int], list[tuple]]:
    covered_v: set[int] = set()
    covered_e: set[tuple[int, int]] = set()
    for o in occurrences:
        covered_v.update(o["slots"])
        t = template(o["motif_id"])
        for p, q, _ in t["edges"]:
            a, b = o["slots"][p], o["slots"][q]
            covered_e.add((min(a, b), max(a, b)))
    res_v = [v for v in range(mol["n_atoms"]) if v not in covered_v]
    res_e = [(i, j, b) for i, j, b in mol["edges"] if (i, j) not in covered_e]
    return res_v, res_e


def encode_composition(mol: dict, occurrences: list[dict]) -> tuple[bytes, dict]:
    res_v, res_e = _residuals(mol, occurrences)
    w = S.Writer()
    w.uv(2)
    w.uv(mol["n_atoms"])
    w.uv(len(occurrences))
    for o in occurrences:
        w.uv(o["motif_id"])
        for v in o["slots"]:
            w.uv(int(v))
    w.uv(len(res_v))
    for v in res_v:
        w.uv(int(v))
        for x in mol["atoms"][v]:
            w.uv(int(x))
    w.uv(len(res_e))
    for i, j, b in res_e:
        w.uv(i)
        w.uv(j)
        for x in b:
            w.uv(int(x))
    stats = {"n_occ": len(occurrences), "n_res_v": len(res_v), "n_res_e": len(res_e),
             "slot_mappings": int(sum(len(o["slots"]) for o in occurrences)),
             "covered_v": mol["n_atoms"] - len(res_v),
             "covered_e": len(mol["edges"]) - len(res_e)}
    return bytes(w.buf), stats


def decode(stream: bytes) -> dict:
    r = S.Reader(stream)
    tag = r.uv()
    n = r.uv()
    atoms: list[list[int] | None] = [None] * n
    bonds: dict[tuple[int, int], tuple] = {}
    if tag == 1:
        for v in range(n):
            atoms[v] = [r.uv() for _ in range(9)]
        ne = r.uv()
        for _ in range(ne):
            i, j = r.uv(), r.uv()
            attr = tuple(r.uv() for _ in range(3))
            if (min(i, j), max(i, j)) in bonds:
                raise ValueError("duplicate bond in CODE-ATOM")
            bonds[(min(i, j), max(i, j))] = attr
    elif tag == 2:
        n_occ = r.uv()
        for _ in range(n_occ):
            mid = r.uv()
            t = template(mid)
            slots = [r.uv() for _ in range(t["k"])]
            for p, a in enumerate(t["nodes"]):
                v = slots[p]
                if atoms[v] is None:
                    atoms[v] = list(a)
                elif atoms[v] != list(a):
                    raise ValueError(f"inconsistent atom attribute at vertex {v}")
            for p, q, attr in t["edges"]:
                a, b = slots[p], slots[q]
                key = (min(a, b), max(a, b))
                if key in bonds and bonds[key] != tuple(attr):
                    raise ValueError("inconsistent bond attribute")
                bonds[key] = tuple(attr)
        n_rv = r.uv()
        for _ in range(n_rv):
            v = r.uv()
            attrs = [r.uv() for _ in range(9)]
            if atoms[v] is not None and atoms[v] != attrs:
                raise ValueError("residual vertex conflicts with a template")
            atoms[v] = attrs
        n_re = r.uv()
        for _ in range(n_re):
            i, j = r.uv(), r.uv()
            attr = tuple(r.uv() for _ in range(3))
            key = (min(i, j), max(i, j))
            if key in bonds and bonds[key] != attr:
                raise ValueError("residual bond conflicts with a template")
            bonds[key] = attr
    else:
        raise ValueError(f"unknown tag {tag}")
    if r.pos != len(r.buf):
        raise ValueError("trailing bytes")
    if any(a is None for a in atoms):
        raise ValueError("a vertex has no source")
    return {"atoms": [list(a) for a in atoms], "bonds": bonds}


def check_decode(decoded: dict, mol: dict) -> dict:
    atom_ok = all(list(decoded["atoms"][v]) == list(mol["atoms"][v])
                  for v in range(mol["n_atoms"]))
    orig = {(i, j): tuple(b) for i, j, b in mol["edges"]}
    bond_ok = orig == {k: tuple(v) for k, v in decoded["bonds"].items()}
    return {"atoms_ok": bool(atom_ok), "bonds_ok": bool(bond_ok),
            "n_atoms": int(mol["n_atoms"]), "n_bonds": int(len(orig)),
            "ok": bool(atom_ok and bond_ok)}


# ---------------------------------------------------------------------------
# CODE-COVER greedy (positive net byte benefit, deterministic)
# ---------------------------------------------------------------------------


def greedy_cover(mol: dict, candidates: list[dict]) -> tuple[list[dict], dict]:
    covered_v: set[int] = set()
    covered_e: set[tuple[int, int]] = set()
    tcache = {mid: template(mid) for mid in {o["motif_id"] for o in candidates}}

    def benefit(o: dict) -> int:
        b = 0
        for v in o["slots"]:
            if v not in covered_v:
                b += vertex_record_cost(v, mol["atoms"][v])
        for p, q, _ in tcache[o["motif_id"]]["edges"]:
            a, c = o["slots"][p], o["slots"][q]
            key = (min(a, c), max(a, c))
            if key not in covered_e:
                b += edge_record_cost(key[0], key[1], mol["battr"][key])
        b -= occ_cost(o["motif_id"], o["slots"])
        return b

    heap = [(-benefit(o), str(tcache[o["motif_id"]]), tuple(o["nodes"]), i)
            for i, o in enumerate(candidates)]
    heapq.heapify(heap)
    chosen: list[int] = []
    reconsidered = 0
    while heap:
        negb, _kstr, _nodes, i = heapq.heappop(heap)
        o = candidates[i]
        if i in chosen:
            continue
        if -negb <= 0:
            # stored benefits only decrease and the heap is popped in decreasing stored
            # (upper bound) benefit, so every remaining candidate has true benefit <= 0
            break
        b = benefit(o)
        if b <= 0:
            continue
        if b != -negb:
            reconsidered += 1
            heapq.heappush(heap, (-b, _kstr, _nodes, i))
            continue
        chosen.append(i)
        covered_v.update(o["slots"])
        for p, q, _ in tcache[o["motif_id"]]["edges"]:
            a, c = o["slots"][p], o["slots"][q]
            covered_e.add((min(a, c), max(a, c)))
    occ = [candidates[i] for i in sorted(set(chosen))]
    occ.sort(key=lambda o: (o["motif_id"], o["nodes"]))
    return occ, {"n_candidates": len(candidates), "n_chosen": len(occ),
                 "reconsidered": reconsidered}


# ---------------------------------------------------------------------------
# per-graph metrics
# ---------------------------------------------------------------------------


def coverage_metrics(mol: dict, occurrences: list[dict]) -> dict:
    node_mult = np.zeros(mol["n_atoms"], dtype=np.int64)
    edge_mult = Counter()
    for o in occurrences:
        for v in o["slots"]:
            node_mult[v] += 1
        t = template(o["motif_id"])
        for p, q, _ in t["edges"]:
            a, b = o["slots"][p], o["slots"][q]
            edge_mult[(min(a, b), max(a, b))] += 1
    non_singleton = [o for o in occurrences if o["k"] > 1]
    covered_by_big = set()
    for o in non_singleton:
        covered_by_big.update(o["slots"])
    n_e = len(mol["edges"])
    edge_mult_arr = np.array([edge_mult.get((i, j), 0) for i, j, _ in mol["edges"]],
                             dtype=np.int64) if n_e else np.zeros(0, dtype=np.int64)
    return {
        "n_occ": len(occurrences), "n_atoms": int(mol["n_atoms"]), "n_bonds": int(n_e),
        "occ_per_atom": len(occurrences) / max(mol["n_atoms"], 1),
        "frac_nodes_non_singleton": len(covered_by_big) / max(mol["n_atoms"], 1),
        "frac_edges_covered": float((edge_mult_arr > 0).mean()) if n_e else 0.0,
        "node_multiplicity_mean": float(node_mult.mean()),
        "node_multiplicity_max": int(node_mult.max()) if node_mult.size else 0,
        "node_multiplicity_gt1_frac": float((node_mult > 1).mean()),
        "edge_multiplicity_mean": float(edge_mult_arr.mean()) if n_e else 0.0,
        "edge_multiplicity_max": int(edge_mult_arr.max()) if n_e else 0,
        "edge_multiplicity_gt1_frac": float((edge_mult_arr > 1).mean()) if n_e else 0.0,
        "slot_mappings": int(sum(o["k"] for o in occurrences)),
        "n_motif_types": int(len({o["motif_id"] for o in occurrences})),
        "singleton_occ": int(sum(1 for o in occurrences if o["k"] == 1)),
    }


def main() -> None:
    global NC
    lp = S.lipo()
    inst = S.instances()
    z = inst["z"]
    v = S.vocab()
    NC = int(lp.n_coarse)
    n_full = int(lp.n_full)

    # which FULL vocabulary types are real instances of the frozen family at all?
    used_ids = np.unique(z["id_fu"])
    fu_cols = inst["fu_col_of_id"][used_ids]
    vocab_hit = np.zeros(n_full, dtype=bool)
    for col in fu_cols.tolist():
        if col >= NC:
            vocab_hit[col - NC] = True
    dict_templates = {}
    for mid in np.flatnonzero(vocab_hit).tolist():
        dict_templates[mid] = template_bytes(template(mid))

    rows = []
    failures = []
    cases_pool = []
    for g in range(lp.n):
        mol = S.molecule_graph(g)
        cand = full_candidates(g, mol)
        dsum = {}
        atom_bytes = encode_atom(mol)
        dec = decode(atom_bytes)
        chk = check_decode(dec, mol)
        if not chk["ok"]:
            failures.append({"graph": g, "code": "CODE-ATOM", "detail": chk})
        all_bytes, all_stats = encode_composition(mol, cand)
        dec = decode(all_bytes)
        chk_all = check_decode(dec, mol)
        if not chk_all["ok"]:
            failures.append({"graph": g, "code": "CODE-ALL", "detail": chk_all})
        cov_occ, cov_info = greedy_cover(mol, cand)
        cov_bytes, cov_stats = encode_composition(mol, cov_occ)
        dec = decode(cov_bytes)
        chk_cov = check_decode(dec, mol)
        if not chk_cov["ok"]:
            failures.append({"graph": g, "code": "CODE-COVER", "detail": chk_cov})
        m_all = coverage_metrics(mol, cand)
        m_cov = coverage_metrics(mol, cov_occ)
        rows.append({
            "graph": int(g), "D_fit": bool(np.isin(g, lp.d_fit)), "D_check": bool(np.isin(g, lp.d_check)),
            "official_valid": bool(np.isin(g, lp.uc.rows["valid"])),
            "official_test": bool(np.isin(g, lp.uc.rows["test"])),
            "n_atoms": int(mol["n_atoms"]), "n_bonds": int(len(mol["edges"])),
            "atom_bytes": len(atom_bytes),
            "all_bytes": len(all_bytes), "cover_bytes": len(cov_bytes),
            "all_n_occ": all_stats["n_occ"], "cover_n_occ": cov_stats["n_occ"],
            "all_res_v": all_stats["n_res_v"], "all_res_e": all_stats["n_res_e"],
            "cover_res_v": cov_stats["n_res_v"], "cover_res_e": cov_stats["n_res_e"],
            "all_slots": all_stats["slot_mappings"], "cover_slots": cov_stats["slot_mappings"],
            "cover_n_motif_types": m_cov["n_motif_types"],
            "all_n_motif_types": m_all["n_motif_types"],
            "cover_node_cov": m_cov["frac_nodes_non_singleton"],
            "cover_edge_cov": m_cov["frac_edges_covered"],
            "all_edge_cov": m_all["frac_edges_covered"],
            "all_edge_mult_mean": m_all["edge_multiplicity_mean"],
            "all_edge_mult_gt1_frac": m_all["edge_multiplicity_gt1_frac"],
            "cover_edge_mult_mean": m_cov["edge_multiplicity_mean"],
            "cover_edge_mult_gt1_frac": m_cov["edge_multiplicity_gt1_frac"],
            "cover_n_candidates": cov_info["n_candidates"],
            "decode_ok": bool(chk["ok"] and chk_all["ok"] and chk_cov["ok"]),
        })
        cases_pool.append({"graph": int(g), "cand": cand, "cov": cov_occ,
                           "atom_bytes": len(atom_bytes), "all_bytes": len(all_bytes),
                           "cover_bytes": len(cov_bytes), "m_all": m_all, "m_cov": m_cov,
                           "all_stats": all_stats, "cov_stats": cov_stats})

    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # dictionary cost
    used_cover = Counter()
    used_all = Counter()
    for c in cases_pool:
        for o in c["cov"]:
            used_cover[o["motif_id"]] += 1
        for o in c["cand"]:
            used_all[o["motif_id"]] += 1
    dict_cover_bytes = int(sum(dict_templates[mid] for mid in used_cover))
    dict_all_bytes = int(sum(dict_templates[mid] for mid in used_all))

    def summary(mask, code):
        occ_key = "cover_n_occ" if code == "cover" else "all_n_occ"
        resv_key = "cover_res_v" if code == "cover" else "all_res_v"
        rese_key = "cover_res_e" if code == "cover" else "all_res_e"
        slot_key = "cover_slots" if code == "cover" else "all_slots"
        edge_key = "cover_edge_cov" if code == "cover" else "all_edge_cov"
        mult_key = "cover_edge_mult_mean" if code == "cover" else "all_edge_mult_mean"
        gt1_key = "cover_edge_mult_gt1_frac" if code == "cover" else "all_edge_mult_gt1_frac"
        type_key = "cover_n_motif_types" if code == "cover" else "all_n_motif_types"
        cost_arr = R["cover_bytes"] if code == "cover" else R["all_bytes"]
        atom_arr = R["atom_bytes"]
        out = {
            "n_graphs": int(mask.sum()),
            "bytes_atom_total": int(atom_arr[mask].sum()),
            "bytes_total": int(cost_arr[mask].sum()),
            "bytes_atom_mean": float(atom_arr[mask].mean()),
            "bytes_mean": float(cost_arr[mask].mean()),
            "bytes_median": float(np.median(cost_arr[mask])),
            "ratio_vs_atom": float(cost_arr[mask].sum() / max(atom_arr[mask].sum(), 1)),
            "occ_per_atom_mean": float((R[occ_key][mask] / np.maximum(R["n_atoms"][mask], 1)).mean()),
            "n_occ_mean": float(R[occ_key][mask].mean()),
            "n_occ_total": int(R[occ_key][mask].sum()),
            "res_v_frac_mean": float((R[resv_key][mask] / np.maximum(R["n_atoms"][mask], 1)).mean()),
            "res_e_frac_mean": float((R[rese_key][mask] / np.maximum(R["n_bonds"][mask], 1)).mean()),
            "res_e_total": int(R[rese_key][mask].sum()),
            "slot_mappings_mean": float(R[slot_key][mask].mean()),
            "node_cov_mean": float(R["cover_node_cov"][mask].mean(),
            ),
            "edge_cov_mean": float(R[edge_key][mask].mean()),
            "edge_mult_mean": float(R[mult_key][mask].mean()),
            "edge_mult_gt1_frac": float(R[gt1_key][mask].mean()),
            "n_motif_types_mean": float(R[type_key][mask].mean()),
            "decode_failures": int((~R["decode_ok"][mask]).sum()),
        }
        return out

    masks = {"ALL4200": np.ones(len(rows), dtype=bool), "D_fit": R["D_fit"],
             "D_check": R["D_check"], "official_valid": R["official_valid"],
             "official_test": R["official_test"]}
    costs = {}
    for name, mask in masks.items():
        costs[name] = {
            "CODE-ATOM": {"n_graphs": int(mask.sum()),
                          "bytes_mean": float(R["atom_bytes"][mask].mean()),
                          "bytes_median": float(np.median(R["atom_bytes"][mask])),
                          "bytes_total": int(R["atom_bytes"][mask].sum())},
            "CODE-ALL": summary(mask, "all"), "CODE-COVER": summary(mask, "cover")}
    # non-singleton node coverage of CODE-ALL (the dictionary's real recall on the graph)
    all_node_cov = R["cover_node_cov"]  # cover-specific; ALL version:
    # recompute from cases for CODE-ALL
    all_nodes = np.array([c["m_all"]["frac_nodes_non_singleton"] for c in cases_pool])
    costs["ALL4200"]["CODE-ALL"]["node_cov_mean"] = float(all_nodes.mean())
    costs["ALL4200"]["dictionary"] = {
        "n_types_total": n_full,
        "n_types_used_code_all": len(used_all), "n_types_used_code_cover": len(used_cover),
        "dict_bytes_code_all": dict_all_bytes, "dict_bytes_code_cover": dict_cover_bytes,
        "dict_bytes_per_graph_amortised_code_all": dict_all_bytes / len(rows),
        "dict_bytes_per_graph_amortised_code_cover": dict_cover_bytes / len(rows),
        "template_bytes_mean": float(np.mean(list(dict_templates.values()))),
        "reuse": {"all": {str(k): int(v) for k, v in
                          Counter([mid for mid, c in used_all.items() if c >= 2]).items()}.__len__(),
                  "support_hist_code_cover": {k: int(c) for k, c in
                                              sorted(Counter(
                                                  min(used_cover[mid], 50) for mid in used_cover
                                              ).items())}},
    }

    # ---- permutation check --------------------------------------------------
    rng = np.random.default_rng(S.SEED)
    perm_g = rng.choice(lp.n, size=int(S.FROZEN["phase2"]["permutation"]["n_molecules"]),
                        replace=False)
    perm = []
    for g in perm_g.tolist():
        mol = S.molecule_graph(g)
        base = {"graph": int(g)}
        ref_all = None
        for t in range(int(S.FROZEN["phase2"]["permutation"]["n_relabels"])):
            order = rng.permutation(mol["n_atoms"])
            pmol = {"n_atoms": mol["n_atoms"],
                    "atoms": [None] * mol["n_atoms"],
                    "edges": [], "battr": {}, "nbr": None, "bond_u": None, "bond_v": None}
            for old, new in enumerate(order.tolist()):
                pmol["atoms"][new] = mol["atoms"][old]
            for i, j, b in mol["edges"]:
                a, c = sorted((int(order[i]), int(order[j])))
                pmol["edges"].append((a, c, b))
            pmol["edges"].sort()
            for i, j, b in pmol["edges"]:
                pmol["battr"][(i, j)] = b
            # re-enumerate on the permuted graph (fresh instances, no cache)
            pmol["bond_u"] = np.array([i for i, j, _ in pmol["edges"]], dtype=np.int32)
            pmol["bond_v"] = np.array([j for i, j, _ in pmol["edges"]], dtype=np.int32)
            enum = S.enumerate_molecule(-1, pmol)
            cand_p = []
            for it in enum:
                key_s = repr(it["key_fu"])
                col = v["key_to_col"].get(key_s, -1)
                if col < NC:
                    continue
                nodes = [int(x) for x in it["nodes"]]
                slots = [nodes[p] for p in it["order_fu"]]
                cand_p.append({"motif_id": int(col) - NC, "nodes": nodes, "slots": slots,
                               "k": len(nodes)})
            cand_p.sort(key=lambda o: (o["motif_id"], o["nodes"]))
            a_bytes = encode_atom(pmol)
            b_all, s_all = encode_composition(pmol, cand_p)
            cov_occ, _ = greedy_cover(pmol, cand_p)
            b_cov, s_cov = encode_composition(pmol, cov_occ)
            chk = {"atom": check_decode(decode(a_bytes), pmol)["ok"],
                   "all": check_decode(decode(b_all), pmol)["ok"],
                   "cover": check_decode(decode(b_cov), pmol)["ok"]}
            # inverse permutation must return the original graph exactly
            inv = {int(new): old for old, new in enumerate(order.tolist())}
            dec = decode(b_cov)
            back_atoms = [None] * mol["n_atoms"]
            for new in range(mol["n_atoms"]):
                back_atoms[inv[new]] = list(dec["atoms"][new])
            back_edges = {(min(inv[i], inv[j]), max(inv[i], inv[j]), tuple(b))
                          for (i, j), b in dec["bonds"].items()}
            orig_edges = {(i, j, tuple(b)) for i, j, b in mol["edges"]}
            inv_ok = (back_atoms == [list(a) for a in mol["atoms"]] and back_edges == orig_edges)
            tmpl = Counter(o["motif_id"] for o in cov_occ)
            if ref_all is None:
                ref_all = {"all_tmpl": Counter(o["motif_id"] for o in cand_p),
                           "cov_tmpl": tmpl, "atom": len(a_bytes), "all": len(b_all),
                           "cover": len(b_cov), "res": (s_cov["n_res_v"], s_cov["n_res_e"])}
                comp_equal = True
            else:
                comp_equal = (ref_all["cov_tmpl"] == tmpl)
            perm.append({"graph": int(g), "relabel": t, "decode_ok": bool(all(chk.values())),
                         "inverse_permutation_ok": bool(inv_ok),
                         "composition_equal": bool(comp_equal),
                         "atom_bytes": len(a_bytes), "all_bytes": len(b_all),
                         "cover_bytes": len(b_cov),
                         "all_tmpl_equal": Counter(o["motif_id"] for o in cand_p) == ref_all["all_tmpl"],
                         "res_equal": (s_cov["n_res_v"], s_cov["n_res_e"]) == ref_all["res"]})
    perm_summary = {
        "n_checks": len(perm),
        "decode_ok": int(sum(p["decode_ok"] for p in perm)),
        "inverse_permutation_ok": int(sum(p["inverse_permutation_ok"] for p in perm)),
        "composition_equal": int(sum(p["composition_equal"] for p in perm)),
        "motif_multiset_equal_code_all": int(sum(p["all_tmpl_equal"] for p in perm)),
        "residual_equal": int(sum(p["res_equal"] for p in perm)),
        "graphs_with_identical_bytes_across_relabels": int(sum(
            1 for g in {p["graph"] for p in perm}
            if len({(p["atom_bytes"], p["all_bytes"], p["cover_bytes"])
                    for p in perm if p["graph"] == g}) == 1)),
        "n_graphs_in_permutation_check": int(len({p["graph"] for p in perm})),
        "atom_bytes_range": [int(min(p["atom_bytes"] for p in perm)),
                             int(max(p["atom_bytes"] for p in perm))] if perm else None,
        "interpretation": {
            "decode_invariance": "decoded graph is exactly the relabelled source graph, and the "
                                 "inverse relabelling returns the original graph",
            "composition_invariance": "selected motif multiset and residual counts",
            "byte_invariance": "NOT claimed: varint widths depend on the arbitrary atom "
                               "numbering, so byte cost may change under relabelling",
        },
    }

    # ---- representative cases -----------------------------------------------
    def pick(score, mask=None, reverse=True):
        idx = np.arange(len(rows))
        if mask is not None:
            idx = idx[mask]
        order = np.argsort(score[idx])
        return int(idx[order[-1] if reverse else order[0]])

    cov_ratio = R["cover_bytes"] / np.maximum(R["atom_bytes"], 1)
    case_idx = {
        "well_covered": pick(R["cover_node_cov"]),
        "heavy_overlap": pick(R["all_edge_mult_gt1_frac"]),
        "many_residual_edges": pick(R["cover_res_e"]),
        "best_sparse_gain": pick(cov_ratio, reverse=False),
    }
    cases = {}
    for name, i in case_idx.items():
        c = cases_pool[i]
        mol = S.molecule_graph(c["graph"])
        # decode the CODE-COVER record to report the residual explicitly
        stream, stats = encode_composition(mol, c["cov"])
        res_v, res_e = _residuals(mol, c["cov"])
        cases[name] = {
            "graph": int(c["graph"]), "n_atoms": int(mol["n_atoms"]),
            "n_bonds": int(len(mol["edges"])), "smiles": lp.smiles[int(c["graph"])],
            "split": ("D_fit" if R["D_fit"][i] else ("D_check" if R["D_check"][i]
                                                      else "official_valid/test")),
            "code_atom_bytes": int(c["atom_bytes"]), "code_all_bytes": int(c["all_bytes"]),
            "code_cover_bytes": int(c["cover_bytes"]),
            "n_candidates": int(c["m_all"]["n_occ"]), "n_selected": int(c["m_cov"]["n_occ"]),
            "selected_occurrences": [{"motif_id": int(o["motif_id"]), "k": int(o["k"]),
                                      "slots": [int(x) for x in o["slots"]],
                                      "key": v["col_to_key"][NC + int(o["motif_id"])]}
                                     for o in c["cov"]],
            "residual_vertices": [int(x) for x in res_v],
            "residual_edges": [[int(i), int(j), list(b)] for i, j, b in res_e],
            "metrics_all": c["m_all"], "metrics_cover": c["m_cov"],
        }

    payload = {
        "round_id": S.ROUND_ID,
        "dictionary": {"scope": "frozen CHECK FULL vocabulary, D_fit only",
                       "n_full_types": n_full, "n_types_realised_as_instances": int(vocab_hit.sum()),
                       "n_types_used_code_all": len(used_all),
                       "n_types_used_code_cover": len(used_cover)},
        "costs": costs,
        "per_graph": rows,
        "permutation": perm_summary,
        "permutation_detail": perm[:12],
        "cases": cases,
        "failures": failures,
        "format": {
            "CODE-ATOM": "tag=1 | N | 9*atom fields | n_bonds | (i, j, 3 bond fields)",
            "CODE-COMPOSITION": "tag=2 | N | n_occ | (motif_id, k slot vertex ids) | "
                                "n_res_v | (vertex, 9 atom fields) | n_res_e | "
                                "(i, j, 3 bond fields)",
            "dictionary_entry": "k | k*9 atom fields | n_edges | (i, j, 3 bond fields)",
            "unit": "unsigned varint bytes; every field is independently decodable",
        },
        "interpretation_guards": {
            "occ_reduction_is_not_flops": "occurrence counts are a structural state proxy, not a "
                                         "measured speed-up; no structure network was run",
            "dictionary_cost_scope": "incremental bytes (shared dictionary) and amortised total "
                                     "bytes are reported separately",
            "greedy_approximation": "the greedy scores records with a fixed per-record byte cost "
                                    "and ignores changes in the varint width of the residual "
                                    "count headers; the final cost is measured on the actual "
                                    "encoded stream",
        },
        "seconds": round(time.time() - T0, 1),
    }
    S.write_json(S.ANALYSIS / "representation_costs.json", payload)
    S.write_json(S.ANALYSIS / "reconstruction_verification.json", {
        "round_id": S.ROUND_ID,
        "n_graphs": len(rows),
        "codes_checked": ["CODE-ATOM", "CODE-ALL", "CODE-COVER"],
        "n_exact_reconstructions": int(sum(1 for r in rows if r["decode_ok"])),
        "n_failures": len(failures), "failures": failures[:20],
        "criterion": "decoded atom attribute per address and decoded physical bond set with "
                     "attributes must equal the original graph exactly",
        "not_claimed": "reconstructing the original OGB attributed graph does not restore "
                       "experimental conditions, 3D conformers, or information OGB never stored",
        "permutation": perm_summary,
        "seconds": round(time.time() - T0, 1),
    })
    print("[phase2] cost ratio all=%.3f cover=%.3f  mean bytes atom=%.1f all=%.1f cover=%.1f"
          % (costs["ALL4200"]["CODE-ALL"]["ratio_vs_atom"],
             costs["ALL4200"]["CODE-COVER"]["ratio_vs_atom"],
             costs["ALL4200"]["CODE-ATOM"]["bytes_mean"],
             costs["ALL4200"]["CODE-ALL"]["bytes_mean"],
             costs["ALL4200"]["CODE-COVER"]["bytes_mean"]))
    print("[phase2] coverage all=%.3f cover=%.3f  res_e_frac cover=%.3f  failures=%d  perm=%s"
          % (costs["ALL4200"]["CODE-ALL"]["edge_cov_mean"],
             costs["ALL4200"]["CODE-COVER"]["edge_cov_mean"],
             costs["ALL4200"]["CODE-COVER"]["res_e_frac_mean"], len(failures),
             {k: perm_summary[k] for k in ("n_checks", "decode_ok", "inverse_permutation_ok",
                                           "composition_equal")}))
    print(f"[phase2] {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
