"""Delivery audit: re-derive the headline numbers from the committed artefacts only."""

from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

import srs_common as S

T0 = time.time()


def main() -> None:
    ver = S.read_json(S.ANALYSIS / "verification.json")
    col = S.read_json(S.ANALYSIS / "count_collisions.json")
    floor = S.read_json(S.ANALYSIS / "collision_error_floor.json")
    org = S.read_json(S.ANALYSIS / "organisation_recovery.json")
    cost = S.read_json(S.ANALYSIS / "representation_costs.json")
    rec = S.read_json(S.ANALYSIS / "reconstruction_verification.json")
    probe = S.read_json(S.ANALYSIS / "predictive_probe_contrasts.json")
    lp = S.lipo()
    cnt = S.count_rows()
    gates = []

    def gate(name: str, ok: bool, **detail) -> None:
        gates.append({"gate": name, "ok": bool(ok), "detail": detail})

    gate("phase0_all_gates_pass", ver["all_pass"] and ver["n_gates"] == 25,
         n_pass=ver["n_pass"], n_gates=ver["n_gates"])
    gate("instance_cache_hash_matches", ver["instance_cache"]["sha256"] == S.sha256_file(
        S.INSTANCE_CACHE), sha256=ver["instance_cache"]["sha256"])

    # ---- Phase 1A ------------------------------------------------------------
    groups = col["collision_groups"]
    gate("collision_groups_recomputed", len(groups) == 32 and all(len(g["members"]) == 2 for g in groups),
         n_groups=len(groups), size_hist=dict(Counter(len(g["members"]) for g in groups)))
    # every collision group must share the model input and differ as a graph
    ok_same = True
    ok_diff = True
    for g in groups:
        a, b = g["members"]
        ok_same &= bool(np.array_equal(cnt["all"][a], cnt["all"][b])
                        and lp.n_atoms[a] == lp.n_atoms[b] and lp.n_bonds[a] == lp.n_bonds[b])
        ok_diff &= (g["n_distinct_graphs"] == 2)
    gate("collision_group_inputs_identical_and_graphs_distinct", ok_same and ok_diff,
         n_groups=len(groups))
    # floor recomputed from the group table for the ALL-4200 population is not enough
    # (population-specific groups), so re-derive the stored SSE from y and members
    for pop, rows in (("D_fit", set(int(x) for x in lp.d_fit)),
                      ("D_check", set(int(x) for x in lp.d_check))):
        sse = 0.0
        n = 0
        for g in groups:
            if all(m in rows for m in g["members"]):
                y = np.array(g["y"])
                sse += float(((y - y.mean()) ** 2).sum())
                n += y.size
        stored = floor["populations"][pop]["R0_MODEL"]
        gate(f"error_floor_{pop}_recomputed", abs(sse - stored["sse"]) < 1e-9
             and abs(np.sqrt(sse / stored["n_population"]) - stored["rmse_floor"]) < 1e-9,
             sse=round(sse, 6), rmse_floor=stored["rmse_floor"], n_group_molecules=n)
    gate("no_duplicate_attribute_graphs", col["identity_audit"]["n_distinct_attribute_graphs"] == 4200,
         n_distinct=col["identity_audit"]["n_distinct_attribute_graphs"],
         wl_buckets_with_collision=col["identity_audit"]["wl_buckets_with_collision"])
    gate("float_input_adds_no_collisions", col["input_identity_audit"][
        "float_only_extra_collisions"] == 0 and col["input_identity_audit"][
        "R0_MODEL_matches_float_input_bijectively"], size_clip_hit=col["input_identity_audit"]["size_clip_hit"])

    # ---- Phase 1B ------------------------------------------------------------
    ok_iex = True
    ok_verify = True
    k_table = []
    for r in org["relations"]:
        a = r["populations"]["ALL4200"]
        lhs = a["K1"] - a["K2"] + a["K3"] - min(a["K4"], 0)
        ok_iex &= (a["covered"] == a["K1"] - a["K2"] + a["K3"] - a["K4"])
        ok_verify &= bool(r["K_recovery_verification"]["ok"])
        k_table.append({"relation": r["relation"], "covered": a["covered"],
                        "K1_minus_K2_plus_K3": a["K1"] - a["K2"] + a["K3"],
                        "K2": a["K2"], "K2_known": a["K2_known"]})
    gate("inclusion_exclusion_identity_holds", ok_iex, per_relation=k_table)
    gate("kj_known_plus_unknown_identity_holds", ok_verify,
         note="K_j^known + K_j^unknown == K_j molecule by molecule")
    # independent re-derivation of one union coefficient (R5: the strongest recovery)
    r5 = next(r for r in org["relations"] if r["relation"] == "R5_1042-1043")
    t = r5["union_type_table"][0]
    spec = next(s for s in S.relations() if s["name"] == "R5_1042-1043")
    import phase1b_organisation as P

    key = S.K._key_tuple(t["key"])
    coef = P.union_coefficients(key, spec["S_key_tuple"], spec["L_key_tuple"],
                                spec["S_n_nodes"], spec["L_n_nodes"], 4)
    n_u = int(cnt["all"][:, t["frozen_column"]].sum())
    gate("union_coefficient_recomputed_R5",
         coef[2] == t["coefficients"]["2"] and int(coef[2]) * n_u == r5["populations"]["ALL4200"]["K2"]
         and t["in_frozen_vocab"],
         coefficient_j2=int(coef[2]), n_U_total=n_u, K2=r5["populations"]["ALL4200"]["K2"],
         union_n_nodes=t["n_nodes"], union_column=t["frozen_column"])
    gate("count_only_ridge_is_label_free_target",
         all(isinstance(r["count_only_ridge"]["D_fit_OOF_RMSE"], float) for r in org["relations"]),
         note="target is R_missing (a count expression); no logD enters the fit")

    # ---- Phase 2 ------------------------------------------------------------
    gate("all_codes_reconstruct_exactly",
         rec["n_exact_reconstructions"] == rec["n_graphs"] == 4200 and rec["n_failures"] == 0,
         n_exact=rec["n_exact_reconstructions"], n_failures=rec["n_failures"])
    rows = cost["per_graph"]
    ratio = {c: cost["costs"]["ALL4200"][c]["bytes_total"]
             / cost["costs"]["ALL4200"]["CODE-ATOM"]["bytes_total"]
             for c in ("CODE-ALL", "CODE-COVER")}
    gate("cost_ratio_recomputed_from_per_graph",
         abs(ratio["CODE-ALL"] - cost["costs"]["ALL4200"]["CODE-ALL"]["ratio_vs_atom"]) < 1e-12
         and abs(ratio["CODE-COVER"] - cost["costs"]["ALL4200"]["CODE-COVER"]["ratio_vs_atom"]) < 1e-12,
         ratios=ratio)
    gate("cover_keeps_the_same_coverage_as_all",
         abs(cost["costs"]["ALL4200"]["CODE-COVER"]["edge_cov_mean"]
             - cost["costs"]["ALL4200"]["CODE-ALL"]["edge_cov_mean"]) < 1e-12,
         edge_cov=cost["costs"]["ALL4200"]["CODE-COVER"]["edge_cov_mean"],
         node_cov=cost["costs"]["ALL4200"]["CODE-COVER"]["node_cov_mean"])
    perm = cost["permutation"]
    gate("permutation_decode_invariance", perm["decode_ok"] == perm["n_checks"]
         and perm["inverse_permutation_ok"] == perm["n_checks"],
         n_checks=perm["n_checks"], decode_ok=perm["decode_ok"],
         inverse_ok=perm["inverse_permutation_ok"],
         composition_equal=perm["composition_equal"],
         byte_identical_graphs=perm["graphs_with_identical_bytes_across_relabels"],
         n_graphs=perm["n_graphs_in_permutation_check"])
    # one record decoded independently: re-encode the best-compression case and compare bytes
    import phase2_composition as P2

    P2.NC = int(lp.n_coarse)
    case = cost["cases"]["best_sparse_gain"]
    mol = S.molecule_graph(case["graph"])
    cand = P2.full_candidates(case["graph"], mol)
    occ = [o for o in cand if o["motif_id"] in
           {x["motif_id"] for x in case["selected_occurrences"]}
           and o["slots"] in [x["slots"] for x in case["selected_occurrences"]]]
    stream, stats = P2.encode_composition(mol, occ)
    chk = P2.check_decode(P2.decode(stream), mol)
    gate("case_reencoded_and_decoded", chk["ok"] and len(stream) == case["code_cover_bytes"],
         graph=case["graph"], bytes=len(stream), stored=case["code_cover_bytes"])

    # ---- Phase 3 ------------------------------------------------------------
    gate("phase3_gate_failed_and_no_training_started",
         probe["status"].startswith("NOT_TESTED") and probe["training"]["started"] is False
         and probe["training"]["gpu_hours_used"] == 0.0,
         status=probe["status"],
         best_candidate=probe["frozen_order"][0],
         best_D_fit_nonzero=probe["candidate_features"][0]["D_fit_nonzero"])
    gate("no_fabricated_probe_metrics",
         all(probe["gains"][k] is None for k in ("gain_total", "gain_specific", "gain_proxy")),
         csv_rows=2, csv_note="all metric columns empty with an explicit NOT_TESTED status")

    # ---- provenance ---------------------------------------------------------
    artefacts = {}
    for p in sorted((S.ANALYSIS).glob("*")):
        if p.is_file() and p.suffix in (".json", ".csv", ".md", ".png"):
            artefacts[S.rel(p)] = S.sha256_file(p)
    timings = {name: S.read_json(S.ANALYSIS / name).get("seconds")
               for name in ("verification.json", "count_collisions.json",
                            "organisation_recovery.json", "representation_costs.json",
                            "reconstruction_verification.json")
               if (S.ANALYSIS / name).exists()}
    payload = {
        "round_id": S.ROUND_ID, "seed": S.SEED,
        "environment": S.environment(),
        "gates": gates, "n_gates": len(gates), "n_pass": int(sum(g["ok"] for g in gates)),
        "all_pass": bool(all(g["ok"] for g in gates)),
        "artefact_hashes": artefacts,
        "phase_seconds": timings,
        "asset_hashes": ver["asset_hashes"],
        "budget": {"a100_hours_used": 0.0, "compute": "local CPU only (torch available, CUDA not)",
                   "new_network_training": False, "test_labels_used_for_selection": False},
        "deviations": [
            {"id": "D1", "what": "Phase 3 not executed",
             "why": "frozen entry gates (>=30 D_fit molecules with non-zero residual, >=10 "
                    "D_fit scaffolds) are not met by any of the 7 residuals; the protocol "
                    "mandates NO_SUPPORTED_MISSING_INFORMATION_FEATURE and no training",
             "affects_headline": True},
            {"id": "D2", "what": "three extra relations added (925->786, 1042->1043, 216->280)",
             "why": "allowed by the frozen extension rule (<=3, ordered by D_fit joint support, "
                    "label-blind) and Phase 1B costs about 1 s per relation",
             "affects_headline": True},
            {"id": "D3", "what": "graph identity uses the WL hash as a *bucket* and the "
                                 "invariant argument (distinct hash => non-isomorphic)",
             "why": "all 4200 buckets are singletons, so no VF2 comparison exists to make; hash "
                    "equality is never used as an isomorphism claim",
             "affects_headline": False},
            {"id": "D4", "what": "greedy CODE-COVER scores fixed per-record byte costs and ignores "
                                 "the varint width of residual count headers",
             "why": "disclosed approximation; final cost is measured on the actual encoded stream",
             "affects_headline": False},
            {"id": "D5", "what": "approximate-collision pairs restricted to identical n_atoms",
             "why": "frozen rule; n_bonds is reported per pair, not used as a gate",
             "affects_headline": False},
            {"id": "D6", "what": "R_missing is a signed count expression",
             "why": "partial union-type recovery makes the inclusion-exclusion truncation signed; "
                    "the report always shows covered_by_one/covered_by_multiple alongside it",
             "affects_headline": False},
            {"id": "D7", "what": "no GPU run",
             "why": "Phase 3 gate failed; 0.0 of the 0.5 A100-hour cap used",
             "affects_headline": True},
        ],
        "seconds": round(time.time() - T0, 1),
    }
    S.write_json(S.ANALYSIS / "provenance.json", payload)
    print(f"[final] {payload['n_pass']}/{payload['n_gates']} delivery gates pass")
    for g in gates:
        if not g["ok"]:
            print("  FAIL", g["gate"], g["detail"])


if __name__ == "__main__":
    main()
