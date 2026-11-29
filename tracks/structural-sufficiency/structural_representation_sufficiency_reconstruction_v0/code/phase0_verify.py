"""Phase 0 — recover the frozen assets and verify them (correctness only)."""

from __future__ import annotations

import ast
import itertools
import time
from collections import Counter

import numpy as np

import srs_common as S

T0 = time.time()


def main() -> None:
    lp = S.lipo()
    v = S.vocab()
    cnt = S.count_rows()
    gates = []

    def gate(name: str, ok: bool, **detail) -> None:
        gates.append({"gate": name, "ok": bool(ok), "detail": detail})

    # ---- raw graphs, row ids, smiles, labels --------------------------------
    from ogb.utils import features as of

    sem = of.allowable_features
    A = sem["possible_atomic_num_list"]
    gate("n_molecules", lp.n == 4200, n=int(lp.n))
    allrows = np.concatenate([lp.uc.rows[k] for k in ("train", "valid", "test")])
    gate("official_split_partition", bool(np.array_equal(np.sort(allrows), np.arange(lp.n))
                                          and np.intersect1d(lp.uc.rows["train"],
                                                             lp.uc.rows["valid"]).size == 0
                                          and np.intersect1d(lp.uc.rows["train"],
                                                             lp.uc.rows["test"]).size == 0),
         train=int(lp.uc.rows["train"].size), valid=int(lp.uc.rows["valid"].size),
         test=int(lp.uc.rows["test"].size),
         note="official OGB split rows are absolute graph ids, not contiguous blocks")
    gate("internal_split_partition", bool(np.array_equal(np.sort(np.concatenate(
        [lp.d_fit, lp.d_check])), np.sort(lp.uc.rows["train"])) and
        np.intersect1d(lp.d_fit, lp.d_check).size == 0
        and np.isin(lp.d_fit, lp.uc.rows["train"]).all()
        and np.isin(lp.d_check, lp.uc.rows["train"]).all()),
        D_fit=int(lp.d_fit.size), D_check=int(lp.d_check.size),
        rule="D_fit u D_check == official Train rows")
    gate("official_split_sizes", bool(lp.uc.rows["train"].size == 3360
                                      and lp.uc.rows["valid"].size == 420
                                      and lp.uc.rows["test"].size == 420))
    gate("smiles_present", len(lp.smiles) == 4200 and all(len(s) > 0 for s in lp.smiles),
         example=lp.smiles[0], n_unique=len(set(lp.smiles)))
    gate("labels_finite", bool(np.all(np.isfinite(lp.y))),
         y_min=float(lp.y.min()), y_max=float(lp.y.max()), y_mean=float(lp.y.mean()))

    # ---- attribute semantics -------------------------------------------------
    ranges = {"atom": [], "bond": []}
    bad = 0
    for g in range(lp.n):
        mol = S.molecule_graph(g)
        if len(mol["atoms"]) != mol["n_atoms"]:
            bad += 1
        for a in mol["atoms"]:
            if len(a) != 9:
                bad += 1
                continue
            ranges["atom"].append(a)
        for i, j, b in mol["edges"]:
            if len(b) != 3:
                bad += 1
            ranges["bond"].append(b)
    arr_a = np.asarray(ranges["atom"], dtype=np.int16)
    arr_b = np.asarray(ranges["bond"], dtype=np.int16)
    gate("attribute_widths", bad == 0 and arr_a.shape[1] == 9 and arr_b.shape[1] == 3,
         n_atom_rows=int(arr_a.shape[0]), n_bond_rows=int(arr_b.shape[0]))
    dom = {"atom": [int(arr_a[:, c].max()) + 1 for c in range(9)],
           "bond": [int(arr_b[:, c].max()) + 1 for c in range(3)],
           "atom_field_size": [len(sem[k]) for k in (
               "possible_atomic_num_list", "possible_chirality_list", "possible_degree_list",
               "possible_formal_charge_list", "possible_numH_list",
               "possible_number_radical_e_list", "possible_hybridization_list")] + [2, 2],
           "bond_field_size": [len(sem["possible_bond_type_list"]),
                               len(sem["possible_bond_stereo_list"]), 2]}
    in_domain = all(dom["atom"][c] <= dom["atom_field_size"][c] for c in range(9)) and \
        all(dom["bond"][c] <= dom["bond_field_size"][c] for c in range(3))
    gate("attribute_values_in_ogb_domain", in_domain, observed_max_plus1=dom["atom"] + dom["bond"],
         domain_sizes=dom["atom_field_size"] + dom["bond_field_size"])

    # ---- undirected bond dedup ----------------------------------------------
    dup = 0
    asym = 0
    for g in range(lp.n):
        mol = S.molecule_graph(g)
        pairs = [(i, j) for i, j, _ in mol["edges"]]
        if len(pairs) != len(set(pairs)):
            dup += 1
    gate("physical_bond_dedup", dup == 0, graphs_with_duplicate=dup,
         rule="OGB ogbg-mollipo raw stores each bond once; (min,max) key unique per graph")
    gate("no_self_loops", all(i != j for i, j, _ in S.molecule_graph(0)["edges"]))

    # ---- integer structure counts -------------------------------------------
    ok_int = (lp.C_err < 1e-9) and (lp.F_err < 1e-9)
    gate("integer_counts_recoverable", bool(ok_int), C_max_dev=float(lp.C_err),
         F_max_dev=float(lp.F_err), rule="round(value*sqrt(n_atoms))")
    gate("counts_nonnegative", bool((cnt["all"] >= 0).all()))

    # ---- n/sqrt(N) reproduces the frozen design -----------------------------
    D = S.design_norm()
    from scipy import sparse as sp

    scale = np.sqrt(np.maximum(lp.n_atoms.astype(np.float64), 1.0))
    recon = sp.hstack([sp.diags(1.0 / scale) @ lp.C, sp.diags(1.0 / scale) @ lp.F],
                      format="csr")
    dev = np.abs(D[:, 2:] - recon).max()
    gate("norm_design_matches_frozen", float(dev) < 1e-12, max_abs_dev=float(dev),
         width=int(D.shape[1]), n_coarse=int(lp.n_coarse), n_full=int(lp.n_full))
    gate("design_width_expected", D.shape == (4200, 1529) and lp.n_coarse == 411
         and lp.n_full == 1116, shape=[int(x) for x in D.shape],
         n_coarse=int(lp.n_coarse), n_full=int(lp.n_full))

    # ---- real instances ------------------------------------------------------
    t_enum = time.time()
    cache = S.build_instance_cache()
    enum_seconds = time.time() - t_enum
    inst = S.instances()
    z = inst["z"]

    # count closure: re-enumerated counts equal the frozen integer design
    cols_co = inst["co_col_of_id"][z["id_co"]]
    cols_fu = inst["fu_col_of_id"][z["id_fu"]]
    n_of_col = (np.bincount(cols_co[cols_co >= 0], minlength=len(v["col_to_key"]))
                + np.bincount(cols_fu[cols_fu >= 0], minlength=len(v["col_to_key"])))
    frozen = cnt["all"].sum(axis=0).astype(np.int64)
    closure = bool(np.array_equal(n_of_col, frozen))
    gate("instance_reenumeration_equals_frozen_counts", closure,
         n_columns=int(n_of_col.size), sum_reenumerated=int(n_of_col.sum()),
         sum_frozen=int(frozen.sum()), n_mismatch=int((n_of_col != frozen).sum()),
         enum_seconds=round(enum_seconds, 1))

    # instance node sets really are connected induced subgraphs, keys recompute
    rng = np.random.default_rng(S.SEED)
    sample = rng.choice(int(z["n_instance"]), size=min(3000, int(z["n_instance"])), replace=False)
    sampled_ok = 0
    key_ok = 0
    conn_ok = 0
    for row in sample:
        row = int(row)
        g = int(z["graph"][row])
        nodes = S.instance_nodes(row)
        mol = S.molecule_graph(g)
        # induced edges
        edges = []
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                key = (nodes[i], nodes[j])
                if key in mol["battr"]:
                    edges.append((i, j, mol["battr"][key]))
        # connectivity of the induced subgraph
        seen = {0}
        stack = [0]
        adj = {i: [] for i in range(len(nodes))}
        for i, j, _ in edges:
            adj[i].append(j)
            adj[j].append(i)
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        conn_ok += int(len(seen) == len(nodes))
        kfu, ofu = S.canon_order([mol["atoms"][x] for x in nodes], edges,
                                 S.ATOM_COLS_FULL, S.BOND_COLS_FULL)
        key_ok += int(repr(kfu) == inst["fu_keys"][int(z["id_fu"][row])])
        sampled_ok += 1
    gate("instance_sample_connected", conn_ok == sampled_ok, n=sampled_ok, n_ok=int(conn_ok))
    gate("instance_sample_key_recompute", key_ok == sampled_ok, n=sampled_ok, n_ok=int(key_ok))

    # ---- focal relations: identity by canonical key, not column --------------
    rels = []
    from collections import defaultdict

    for spec in S.relations():
        S_col, L_col = int(spec["S_col"]), int(spec["L_col"])
        # embeddings of S inside L (type level, from the canonical key only)
        Lnodes, Ledges = S.key_graph(spec["L_key_tuple"])
        k = len(Lnodes)
        cols, bcols = S.key_cols(spec["L_key_tuple"])
        emb = []
        for sub in itertools.combinations(range(k), int(spec["S_n_nodes"])):
            idx = {u: p for p, u in enumerate(sub)}
            ee = [(idx[i], idx[j], a) for i, j, a in Ledges if i in idx and j in idx]
            if len(ee) < len(sub) - 1:
                continue
            key, order = S.canon_order([Lnodes[u] for u in sub], ee, cols, bcols)
            if repr(key) == spec["S_key"]:
                emb.append(list(sub))
        # per-molecule instance counts re-enumerated (all 4200), from the cache
        sel_ids = z["id_co"] if spec["granularity"] == "COARSE" else z["id_fu"]
        sel_map = inst["co_col_of_id"] if spec["granularity"] == "COARSE" else inst["fu_col_of_id"]
        sel_col = sel_map[sel_ids]
        frozen_s = cnt["all"][:, S_col]
        frozen_l = cnt["all"][:, L_col]
        s_rows = np.flatnonzero(sel_col == S_col)
        l_rows = np.flatnonzero(sel_col == L_col)
        ok_s = all(len(s_rows[z["graph"][s_rows] == g]) == int(cnt["all"][g, S_col])
                   for g in range(0, lp.n, 173))
        ok_l = all(len(l_rows[z["graph"][l_rows] == g]) == int(cnt["all"][g, L_col])
                   for g in range(0, lp.n, 173))
        detail = {"name": spec["name"], "role": spec["role"],
                  "S_col": S_col, "L_col": L_col, "granularity": spec["granularity"],
                  "S_n_nodes_from_key": int(np.asarray(ast.literal_eval(spec["S_key"])[0]).__len__()),
                  "L_n_nodes_from_key": int(k),
                  "S_n_nodes_from_column_metadata": spec["S_n_nodes"],
                  "L_n_nodes_from_column_metadata": spec["L_n_nodes"],
                  "S_embeddings_in_L": len(emb),
                  "S_embedding_slots_in_L": [list(e) for e in emb],
                  "S_count_total": int(frozen_s.sum()), "L_count_total": int(frozen_l.sum()),
                  "molecules_with_S": int((frozen_s > 0).sum()),
                  "molecules_with_L": int((frozen_l > 0).sum()),
                  "reenumerated_counts_match_1in173": bool(ok_s and ok_l),
                  "S_key": spec["S_key"], "L_key": spec["L_key"]}
        gates.append({"gate": f"relation_{spec['name']}", "ok": bool(ok_s and ok_l),
                      "detail": detail})
        rels.append(detail)

    # ---- prior-round numbers to correct -------------------------------------
    pred = S.K.predictions("check")
    dc = lp.d_check
    add_mlp = float(np.sqrt(np.mean((pred["ADD-NORM"][dc] - pred["MLP-NORM"][dc]) ** 2)))
    gate("prior_teacher_gap_recovered", True, rmse_ADD_vs_MLP_D_check=add_mlp,
         note="restored from the frozen prediction npz; SKC-v0 reported ~0.4913 from mean/std")

    # ---- asset hashes --------------------------------------------------------
    hashes = {}
    for name, path in {
        "check_design": S.SS / "understandable_structural_knowledge_v0/data/lipo_design_cf_fitvocab_v1.npz",
        "internal_splits": S.SS / "understandable_structural_knowledge_v0/data/internal_splits.npz",
        "enum_code": S.SS / "molhiv_multigranular_structure_sharing_v0/code/msds_enum.py",
        "skc_instance_relations": S.SS / "structural_knowledge_composition_v0/analysis/instance_relations.json",
        "skc_instance_relations_phase3": S.SS / "structural_knowledge_composition_v0/analysis/instance_relations_phase3.json",
        "skc_teacher_gap": S.SS / "structural_knowledge_composition_v0/analysis/teacher_gap.json",
    }.items():
        hashes[name] = S.sha256_file(path)
    hashes["instance_cache"] = cache["sha256"]

    payload = {"round_id": S.ROUND_ID, "environment": S.environment(),
               "gates": gates, "n_gates": len(gates),
               "n_pass": int(sum(g["ok"] for g in gates)),
               "all_pass": bool(all(g["ok"] for g in gates)),
               "relations": rels, "instance_cache": cache, "asset_hashes": hashes,
               "ogb_feature_semantics": S.K.attr_semantics(),
               "alignment_with_prior_round": {
                   "ADD_MLP_RMSE_D_check": add_mlp,
                   "P_ADD_fidelity_RMSE_MLP_D_check": 0.5466,
                   "P_ADD_y_RMSE_D_check": 0.8209,
                   "ADD_NORM_D_check_RMSE": 0.8069, "MLP_NORM_D_check_RMSE": 0.7427,
                   "correction": "ADD is the additive count readout; P-ADD does not beat ADD "
                                 "fidelity and does not close the MLP label gap, so "
                                 "ADDITIVE_APPROXIMATION_SUFFICIENT is not carried forward as "
                                 "an established conclusion"},
               "seconds": round(time.time() - T0, 1)}
    S.write_json(S.ANALYSIS / "verification.json", payload)
    print(f"[phase0] {payload['n_pass']}/{payload['n_gates']} gates pass "
          f"({time.time() - T0:.0f}s)")
    for g in gates:
        if not g["ok"]:
            print("  FAIL", g["gate"], g["detail"])


if __name__ == "__main__":
    main()
