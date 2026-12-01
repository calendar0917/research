"""Stage 1: asset identity, S2 full-block holdout selection, zero-H target mask.

Everything here is Train-only (official Train structure counts, the original
10 % target-budget row lists and their labels, and the source-supervision
observation mask).  Official Valid labels are not read here; Official Test is
never touched.

Outputs
-------
``cache/struct_csr.npz``, ``cache/rows.npz``, ``cache/supervision_source.npz``,
``cache/supervision_target_original.npz``, ``cache/supervision_target_h.npz``
``analysis/{vocab,scaler,task_panel,label_budget}.json``
``analysis/holdout_selection.json``  all 76 S2 block records + chosen H
``analysis/holdout_mask.json``       mask identity and zero-support gates
``analysis/asset_identity.json``     predecessor identity gates
``analysis/prep_identity.json``      this round's build identity
``analysis/label_budget_rows.npz``   rebuilt original budget row lists
``analysis/holdout_mask.npz``        Train/Valid M_H masks and mass ratios
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Mapping, Sequence

import numpy as np

import zst_common as C
import zst_model as M


# ---------------------------------------------------------------------------
# S2 train-side view
# ---------------------------------------------------------------------------


def s2_train_view(csr, n_train: int = C.N_TRAIN, s2_base: int = C.S2_BASE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row, address, count) for every recorded S2 entry of Train rows.

    The CSR stores one entry per (molecule, type) with the multiplicity in
    ``count``, so the number of entries for a type equals the number of distinct
    molecules containing it.
    """
    n0, n1 = 0, int(csr.indptr[n_train])
    idx = csr.indices[n0:n1]
    cnt = csr.counts[n0:n1].astype(np.int64)
    m = idx >= s2_base
    rows = np.repeat(np.arange(n_train, dtype=np.int64), np.diff(csr.indptr[: n_train + 1]))
    return rows[m], idx[m].astype(np.int64), cnt[m]


# ---------------------------------------------------------------------------
# holdout selection
# ---------------------------------------------------------------------------


def evaluate_blocks(
    blocks: Sequence[Mapping[str, Any]],
    s2_rows: np.ndarray,
    s2_cols: np.ndarray,
    s2_cnt: np.ndarray,
    total_mass: np.ndarray,
    src_mask: np.ndarray,
    y_budget: np.ndarray,
    tasks: Sequence[int],
    dim: int,
    s2_base: int,
) -> list[dict[str, Any]]:
    """Compute every pre-registered support statistic for each complete block."""
    n_train = int(total_mass.size)
    src_nnz = src_mask[s2_rows]
    src_support_col = np.bincount(s2_cols[src_nnz], minlength=dim)
    y = y_budget
    records: list[dict[str, Any]] = []
    for k, block in enumerate(blocks):
        cols = np.asarray(sorted(int(a) for a in block["global_addresses"]), dtype=np.int64)
        mask_nnz = np.isin(s2_cols, cols)
        r = s2_rows[mask_nnz]
        c = s2_cnt[mask_nnz]
        in_M = np.zeros(n_train, dtype=bool)
        in_M[r] = True
        h_mass = np.bincount(r, weights=c.astype(np.float64), minlength=n_train)
        ratio = h_mass / np.maximum(total_mass, 1)
        frac = float(in_M.mean())
        med = float(np.median(ratio[in_M]))
        src_support = [int(src_support_col[int(a)]) for a in cols.tolist()]
        in_fin = np.isfinite(y[in_M])
        out_fin = np.isfinite(y[~in_M])
        y_in = y[in_M]
        y_out = y[~in_M]
        pos_in = np.where(in_fin, y_in == 1, False).sum(axis=0).astype(np.int64)
        neg_in = np.where(in_fin, y_in == 0, False).sum(axis=0).astype(np.int64)
        pos_out = np.where(out_fin, y_out == 1, False).sum(axis=0).astype(np.int64)
        neg_out = np.where(out_fin, y_out == 0, False).sum(axis=0).astype(np.int64)
        c1 = bool(C.H_FRAC_LO <= frac <= C.H_FRAC_HI)
        c2 = bool(min(src_support) >= C.H_MIN_SOURCE_SUPPORT)
        c3 = bool(med >= C.H_MIN_MEDIAN_MASS)
        n_cond4 = int(((pos_in >= C.H_COND4_MIN_POS) & (neg_in >= C.H_COND4_MIN_NEG)).sum())
        c4 = bool(n_cond4 >= C.H_MIN_TASKS_COND4)
        c5 = bool(bool((pos_out >= C.H_KEEP_MIN_POS).all()) and bool((neg_out >= C.H_KEEP_MIN_NEG).all()))
        records.append({
            "bucket": int(block["bucket"]),
            "block_index": int(block["block_index"]),
            "size": int(cols.size),
            "addresses": cols.tolist(),
            "local_indices": (cols - s2_base).tolist(),
            "frac_M": frac,
            "n_M": int(in_M.sum()),
            "median_h_mass_ratio": med,
            "per_type_source_support": src_support,
            "min_per_type_source_support": int(min(src_support)),
            "budget_inside": {"positive": pos_in.tolist(), "negative": neg_in.tolist()},
            "budget_outside": {"positive": pos_out.tolist(), "negative": neg_out.tolist()},
            "n_tasks_cond4": n_cond4,
            "conditions": {"c1_frac": c1, "c2_source_support": c2, "c3_median_mass": c3,
                           "c4_tasks": c4, "c5_remaining": c5},
            "eligible": bool(c1 and c2 and c3 and c4 and c5),
        })
    return records


def choose_holdout(records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    eligible = [r for r in records if r["eligible"]]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (abs(float(r["frac_M"]) - C.H_FRAC_TARGET),
                                        int(r["bucket"]), int(r["block_index"])))


# ---------------------------------------------------------------------------
# valid-side H presence / mass (structures only; no Valid labels)
# ---------------------------------------------------------------------------


def valid_h_stats(csr, h_addresses: Sequence[int], total_valid_mass: np.ndarray | None = None):
    n0, n1 = int(csr.indptr[C.N_TRAIN]), int(csr.indptr[-1])
    idx = csr.indices[n0:n1]
    cnt = csr.counts[n0:n1].astype(np.int64)
    rows = np.repeat(np.arange(C.N_VALID, dtype=np.int64), np.diff(csr.indptr[C.N_TRAIN:]))
    m = idx >= C.S2_BASE
    rows = rows[m]
    idx = idx[m].astype(np.int64)
    cnt = cnt[m]
    cols = np.asarray(sorted(int(a) for a in h_addresses), dtype=np.int64)
    if total_valid_mass is None:
        total_valid_mass = np.bincount(rows, weights=cnt.astype(np.float64), minlength=C.N_VALID)
    hset = np.isin(idx, cols)
    in_M = np.zeros(C.N_VALID, dtype=bool)
    in_M[rows[hset]] = True
    hmass = np.bincount(rows[hset], weights=cnt[hset].astype(np.float64), minlength=C.N_VALID)
    ratio = hmass / np.maximum(total_valid_mass, 1)
    return in_M, ratio, total_valid_mass


# ---------------------------------------------------------------------------
# asset identity
# ---------------------------------------------------------------------------


def asset_identity(rows, rebuilt_vocab, rebuilt_csr, scaler, y_src, y_tgt, budget,
                   audit_rebuilt, pi, e_source, e_null) -> dict[str, Any]:
    prior = C.json_load(C.PRIOR_PATHS["prep_identity"])
    prior_art = prior["artifacts"]
    prior_panel = C.json_load(C.PRIOR_PATHS["analysis"] / "task_panel.json")
    prior_budget = C.json_load(C.PRIOR_PATHS["label_budget"])
    prior_audit = C.json_load(C.PRIOR_PATHS["permutation_audit"])
    prior_selftest = C.json_load(C.PRIOR_PATHS["selftest"])

    gates: dict[str, Any] = {}
    checks: dict[str, Any] = {}

    def gate(name: str, ok: bool, detail: Any) -> None:
        gates[name] = bool(ok)
        checks[name] = {"ok": bool(ok), "detail": detail}

    split_sha = C.sha256_file(C.PC.SPLIT_JSON)
    gate("split_json_sha256", split_sha == C.EXPECTED["split_json_sha256"], split_sha)
    label_sha = C.sha256_file(C.PC.LABEL_ARTIFACT)
    gate("label_artifact_sha256", label_sha == C.EXPECTED["label_artifact_sha256"], label_sha)

    csr_file_sha = C.sha256_file(C.CACHE / "struct_csr.npz")
    csr_identity = rebuilt_csr.identity()
    gate("struct_csr_file_sha256", csr_file_sha == prior_art["struct_csr"]["sha256"],
         {"rebuilt": csr_file_sha, "prior": prior_art["struct_csr"]["sha256"]})
    gate("struct_csr_identity_sha256",
         csr_identity["sha256"] == C.EXPECTED["struct_csr_identity_sha256"],
         {"rebuilt": csr_identity["sha256"], "expected": C.EXPECTED["struct_csr_identity_sha256"]})
    gate("struct_csr_shape", (csr_identity["n_rows"], csr_identity["dim"], csr_identity["nnz"])
         == (prior_art["struct_csr"]["identity"]["n_rows"], C.EXPECTED["vocab_dim"],
             prior_art["struct_csr"]["identity"]["nnz"]), csr_identity)

    rows_sha = C.sha256_file(C.CACHE / "rows.npz")
    gate("rows_npz_sha256", rows_sha == prior_art["rows"]["sha256"], rows_sha)

    vocab_ok = int(rebuilt_vocab["dim"]) == C.EXPECTED["vocab_dim"]
    fam_hashes = {}
    for fam, expected in C.EXPECTED["vocab_family_keys_sha256"].items():
        h = C.index_hash(rebuilt_vocab["families"][fam]["keys"])
        prior_h = prior_art["vocab"]["families"][fam]["keys_sha256"]
        fam_hashes[fam] = {"rebuilt": h, "prior": prior_h, "ok": h == expected}
        vocab_ok = vocab_ok and h == expected and h == prior_h
    gate("vocab_family_keys_sha256", vocab_ok, fam_hashes)

    scaler_sha = C.sha256_file(C.ANALYSIS / "scaler.json")
    gate("scaler_sha256", scaler_sha == C.EXPECTED["scaler_sha256"],
         {"rebuilt": scaler_sha, "expected": C.EXPECTED["scaler_sha256"]})

    src_sha = C.sha256_file(C.CACHE / "supervision_source.npz")
    gate("supervision_source_sha256", src_sha == C.EXPECTED["supervision_source_sha256"],
         {"rebuilt": src_sha, "expected": C.EXPECTED["supervision_source_sha256"]})
    tgt_sha = C.sha256_file(C.CACHE / "supervision_target_original.npz")
    gate("supervision_target_sha256", tgt_sha == C.EXPECTED["supervision_target_sha256"],
         {"rebuilt": tgt_sha, "expected": C.EXPECTED["supervision_target_sha256"]})

    budget_sha = C.sha256_file(C.ANALYSIS / "label_budget_rows.npz")
    gate("label_budget_rows_sha256", budget_sha == C.EXPECTED["label_budget_rows_sha256"],
         {"rebuilt": budget_sha, "expected": C.EXPECTED["label_budget_rows_sha256"]})

    panel_tasks = [int(t) for t in C.json_load(C.ANALYSIS / "task_panel.json")["target_tasks"]]
    prior_tasks = [int(t) for t in prior_panel["target_tasks"]]
    gate("target_tasks_identical", panel_tasks == prior_tasks, {"rebuilt": panel_tasks, "prior": prior_tasks})
    per_task_ok = all(
        budget["per_task"][t]["selected_rows_sha256"] == prior_budget["per_task"][t]["selected_rows_sha256"]
        for t in prior_budget["per_task"]
    )
    gate("label_budget_per_task_rows_identical", per_task_ok, "all 16 per-task selected-row hashes equal")

    pi_sha = C.sha256_array(np.asarray(pi, dtype=np.int64))
    gate("permutation_sha256", pi_sha == C.EXPECTED["permutation_sha256"],
         {"rebuilt": pi_sha, "expected": C.EXPECTED["permutation_sha256"]})
    blocks_ok, blocks_detail = compare_blocks(prior_audit, audit_rebuilt)
    gate("permutation_blocks_identical", blocks_ok, blocks_detail)

    e_sha = C.sha256_array(e_source["E"].numpy())
    gate("e_source_sha256", e_sha == C.EXPECTED["e_source_sha256"],
         {"value": e_sha, "expected": C.EXPECTED["e_source_sha256"]})
    gate("e_source_file_sha256", C.sha256_file(C.PRIOR_PATHS["e_source"]) == C.EXPECTED["e_source_file_sha256"],
         C.sha256_file(C.PRIOR_PATHS["e_source"]))
    e_init_sha = C.sha256_array(e_source["E_init"].numpy())
    gate("e_init_sha256", e_init_sha == C.EXPECTED["e_init_sha256"], e_init_sha)
    null_sha = C.sha256_array(e_null["E"].numpy())
    gate("e_null_sha256", null_sha == C.EXPECTED["e_null_sha256"], null_sha)
    gate("e_null_equals_e_source_permuted",
         bool(np.array_equal(e_null["E"].numpy(), e_source["E"].numpy()[np.asarray(pi)])),
         "E_null == E_source[pi]")
    rebuilt_init = M.describe_init()
    gate("model_init_tensors_identical",
         rebuilt_init["e_init_sha256"] == C.EXPECTED["e_init_sha256"]
         and rebuilt_init["head_weight_init_sha256"] == C.EXPECTED["head_weight_init_sha256"]
         and rebuilt_init["head_bias_init_sha256"] == C.EXPECTED["head_bias_init_sha256"],
         {**rebuilt_init, "prior_selftest": prior_selftest.get("head_init")})

    status = "OK" if all(gates.values()) else "ASSET_BLOCKED"
    return {"schema": "pcba-zst-asset-identity-v1", "created_utc": C.utcnow(),
            "gates": gates, "checks": checks, "status": status,
            "prior_round": "pcba-structural-identity-transfer-pilot-v0",
            "prior_commit": "fb58098c673cb9e7a6ae38f53360b8a72e411576",
            "expected": C.EXPECTED}


def compare_blocks(prior_audit: Mapping[str, Any], rebuilt: Mapping[str, Any]) -> tuple[bool, Any]:
    detail: dict[str, Any] = {}
    ok = True
    for fam in ("A", "S1", "S2"):
        a = prior_audit["families"][fam]["blocks"]
        b = rebuilt["families"][fam]["blocks"]
        same = [(int(x["bucket"]), int(x["block_index"]), tuple(sorted(int(v) for v in x["global_addresses"])))
                for x in a] == [(int(y["bucket"]), int(y["block_index"]), tuple(sorted(int(v) for v in y["global_addresses"])))
                                for y in b]
        detail[fam] = {"prior_blocks": len(a), "rebuilt_blocks": len(b), "identical": bool(same)}
        ok = ok and same
    return ok, detail


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(48, __import__("os").cpu_count() or 8))
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    C.log(f"{C.ROUND_ID}: prepare (workers={args.workers})")
    C.CACHE.mkdir(parents=True, exist_ok=True)
    C.ANALYSIS.mkdir(parents=True, exist_ok=True)

    rows = C.PC.read_split()
    checks, ytr, yva = C.PP.verify_assets(rows)
    C.log(f"asset verify status={checks['status']} test_rows_all_nan={checks['labels']['test_rows_all_nan']}")
    if checks["status"] != "OK":
        raise SystemExit("ASSET_BLOCKED")

    # --- fixed panel / budget / source panel (rebuilt, must match prior) -----
    panel = C.PP.build_panel(ytr)
    if panel["status"] != "OK":
        C.json_dump(C.ANALYSIS / "task_panel.json", panel)
        raise SystemExit(panel["status"])
    budget, masks = C.PP.build_budget(ytr, panel["target_tasks"])
    C.PP.save_budget_rows(C.ANALYSIS / "label_budget_rows.npz", masks)
    C.json_dump(C.ANALYSIS / "label_budget.json", budget)
    screen = C.PP.near_duplicate_screen(ytr, panel["target_tasks"], masks)
    panel["source_screen"] = screen
    panel["source_panel"] = screen["source_panel"]
    panel["n_source_tasks"] = screen["n_source_tasks"]
    panel["label_budget_summary"] = {
        "fraction": budget["fraction"], "union_rows": budget["union_rows"],
        "union_rows_sha256": budget["union_rows_sha256"],
        "per_task_selected_total": {t: budget["per_task"][t]["n_selected_total"] for t in budget["per_task"]},
    }
    C.json_dump(C.ANALYSIS / "task_panel.json", panel)
    if screen["status"] != "OK":
        raise SystemExit("SOURCE_PANEL_INSUFFICIENT")

    # --- rebuild vocabulary / CSR / supervision / scaler ---------------------
    vocab, csr, all_rows, build = C.PP.build_vocab_and_matrix(rows, args.workers)
    C.json_dump(C.ANALYSIS / "vocab.json", vocab)
    csr.save(C.CACHE / "struct_csr.npz")
    C.atomic_save_npz(C.CACHE / "rows.npz", rows=all_rows,
                      split=np.concatenate([np.zeros(C.N_TRAIN, np.int8), np.ones(C.N_VALID, np.int8)]))
    if int(vocab["families"]["S2"]["base"]) != C.S2_BASE:
        raise SystemExit("S2 base mismatch")
    C.log(f"vocab dim={csr.dim} nnz={csr.counts.size}")

    sup = C.PP.build_supervision(ytr, panel["source_panel"], panel["target_tasks"], masks)
    C.atomic_save_npz(C.CACHE / "supervision_source.npz",
                      y=sup["y_src"], tasks=np.asarray(panel["source_panel"], dtype=np.int64))
    C.atomic_save_npz(C.CACHE / "supervision_target_original.npz",
                      y=sup["y_tgt"], tasks=np.asarray(panel["target_tasks"], dtype=np.int64))

    n_train = int(rows["train"].size)
    size_raw = np.zeros((csr.n_rows, C.N_SIZE), dtype=np.float32)
    size_raw[:, 0] = np.log1p(csr.n_atoms.astype(np.float32))
    size_raw[:, 1] = np.log1p(csr.n_bonds.astype(np.float32))
    scale = np.sqrt(np.maximum(csr.n_atoms, 1)).astype(np.float32)
    size_raw[:, 2:] = csr.unrecorded.astype(np.float32) / scale[:, None]
    tr = size_raw[:n_train]
    mean = tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = tr.std(axis=0, dtype=np.float64).astype(np.float32)
    zero_var = [C.PC.SIZE_NAMES[i] for i in range(C.N_SIZE) if float(std[i]) == 0.0]
    std = np.where(std > 0, std, np.float32(1.0)).astype(np.float32)
    scaler = {
        "schema": "pcba-pit-scaler-v1",
        "names": list(C.PC.SIZE_NAMES),
        "mean": [float(x) for x in mean],
        "scale": [float(x) for x in std],
        "zero_variance_columns": zero_var,
        "zero_variance_policy": "scale 1",
        "fit_scope": "official Train rows only",
        "fit_rows": int(n_train),
        "raw_train_column_min": [float(x) for x in tr.min(axis=0)],
        "raw_train_column_max": [float(x) for x in tr.max(axis=0)],
    }
    C.json_dump(C.ANALYSIS / "scaler.json", scaler)

    # --- permutation / prior E identity --------------------------------------
    pi, audit_rebuilt = C.PT.build_permutation(vocab)
    stored_pi = np.load(C.PRIOR_PATHS["permutation"])
    e_source = __import__("torch").load(C.PRIOR_PATHS["e_source"], map_location="cpu", weights_only=False)
    e_null = __import__("torch").load(C.PRIOR_PATHS["e_null"], map_location="cpu", weights_only=False)
    if not np.array_equal(pi, np.asarray(stored_pi, dtype=np.int64)):
        C.json_dump(C.ANALYSIS / "permutation_identity.json",
                    {"status": "FAILED", "reason": "rebuilt pi != stored pi"})
        raise SystemExit("ASSET_BLOCKED: permutation not reproducible")
    C.json_dump(C.ANALYSIS / "permutation_identity.json", {
        "schema": "pcba-zst-permutation-identity-v1",
        "created_utc": C.utcnow(),
        "status": "OK",
        "rebuilt_pi_sha256": C.sha256_array(pi),
        "stored_pi_sha256": C.EXPECTED["permutation_sha256"],
        "e_source_sha256": C.sha256_array(e_source["E"].numpy()),
        "e_init_sha256": C.sha256_array(e_source["E_init"].numpy()),
        "e_null_sha256": C.sha256_array(e_null["E"].numpy()),
        "n_fixed_points": int((pi == np.arange(pi.size)).sum()),
        "fixed_points": np.flatnonzero(pi == np.arange(pi.size)).tolist(),
    })

    # --- choose H from the complete S2 blocks --------------------------------
    s2_rows, s2_cols, s2_cnt = s2_train_view(csr)
    total_mass = np.bincount(s2_rows, weights=s2_cnt.astype(np.float64), minlength=n_train)
    src_mask = np.isfinite(sup["y_src"]).any(axis=1)
    blocks = audit_rebuilt["families"]["S2"]["blocks"]
    records = evaluate_blocks(blocks, s2_rows, s2_cols, s2_cnt, total_mass, src_mask,
                              sup["y_tgt"], panel["target_tasks"], int(vocab["dim"]), C.S2_BASE)
    chosen = choose_holdout(records)
    selection = {
        "schema": "pcba-zst-holdout-selection-v1",
        "created_utc": C.utcnow(),
        "candidate_rule": "every complete multi-element S2 permutation block (76 blocks), no subdivision, no new permutation",
        "thresholds": {
            "frac_lo": C.H_FRAC_LO, "frac_hi": C.H_FRAC_HI, "frac_target": C.H_FRAC_TARGET,
            "min_source_support": C.H_MIN_SOURCE_SUPPORT, "min_median_mass": C.H_MIN_MEDIAN_MASS,
            "min_tasks_cond4": C.H_MIN_TASKS_COND4, "cond4_min_pos": C.H_COND4_MIN_POS,
            "cond4_min_neg": C.H_COND4_MIN_NEG, "keep_min_pos": C.H_KEEP_MIN_POS,
            "keep_min_neg": C.H_KEEP_MIN_NEG,
        },
        "mass_ratio_definition": "per molecule: sum of recorded in-vocabulary S2 counts over H / sum of recorded S2 counts over all recorded S2 types; median over M_H",
        "n_candidates": len(records),
        "n_eligible": sum(1 for r in records if r["eligible"]),
        "candidates": records,
        "selected": None,
        "status": "HOLDOUT_SUPPORT_INSUFFICIENT",
    }
    if chosen is None:
        C.json_dump(C.ANALYSIS / "holdout_selection.json", selection)
        C.log("HOLDOUT_SUPPORT_INSUFFICIENT: no eligible complete S2 block")
        return 2

    # augment chosen record with readable definitions / supports
    addresses = [int(a) for a in chosen["addresses"]]
    locals_ = [a - C.S2_BASE for a in addresses]
    keys = [int(vocab["families"]["S2"]["keys"][i]) for i in locals_]
    descriptions = [C.PS.describe_s2(k) for k in keys]
    in_M = np.zeros(n_train, dtype=bool)
    # recompute selected masks/mass once, deterministically
    cols = np.asarray(addresses, dtype=np.int64)
    m = np.isin(s2_cols, cols)
    r = s2_rows[m]
    c = s2_cnt[m]
    in_M[r] = True
    h_count = np.bincount(r, weights=c.astype(np.float64), minlength=n_train)
    ratio_train = h_count / np.maximum(total_mass, 1)
    valid_M, ratio_valid, total_valid_mass = valid_h_stats(csr, addresses)
    v_idx = csr.indices[int(csr.indptr[C.N_TRAIN]):int(csr.indptr[-1])]
    orig_target_sup = np.isfinite(sup["y_tgt"]).any(axis=1)
    per_type = []
    for a, local, key, desc in zip(addresses, locals_, keys, descriptions):
        mm = s2_cols == a
        per_type.append({
            "address": int(a),
            "local_index": int(local),
            "canonical_key": int(key),
            "description": desc,
            "train_df": int(vocab["families"]["S2"]["train_df"][local]),
            "train_source_support": int(np.count_nonzero(src_mask[s2_rows[mm]])),
            "train_target_support_original_budget": int(np.count_nonzero(orig_target_sup[s2_rows[mm]])),
            "train_target_support_new_mask": 0,
            "valid_molecules_with_type": int(np.count_nonzero(np.isin(v_idx, [a]))),
        })
    chosen_full = dict(chosen)
    chosen_full.update({
        "h_addresses_sorted": addresses,
        "h_local_indices": locals_,
        "h_canonical_keys": keys,
        "h_descriptions": descriptions,
        "per_type": per_type,
        "frac_M": float(in_M.mean()),
        "n_M": int(in_M.sum()),
        "median_h_mass_ratio": float(np.median(ratio_train[in_M])),
        "valid_frac_M": float(valid_M.mean()),
        "valid_n_M": int(valid_M.sum()),
        "median_h_mass_ratio_valid": float(np.median(ratio_valid[valid_M])),
    })
    selection["selected"] = chosen_full
    selection["status"] = "OK"
    C.json_dump(C.ANALYSIS / "holdout_selection.json", selection)
    C.log(f"selected H bucket={chosen['bucket']} block={chosen['block_index']} "
          f"frac={chosen['frac_M']:.4f} n={chosen['size']} addresses={addresses}")

    # --- build the zero-H target supervision --------------------------------
    y_orig, tasks_arr = sup["y_tgt"], np.asarray(panel["target_tasks"], dtype=np.int64)
    y_h = y_orig.copy()
    masked_cells_per_task = np.isfinite(y_h[in_M]).sum(axis=0).astype(np.int64)
    y_h[in_M, :] = np.nan
    pool = np.flatnonzero(np.isfinite(y_h).sum(axis=1) > 0).astype(np.int64)
    if np.any(h_count[pool] > 0):
        raise SystemExit("H count in target training pool is not zero")

    new_pos = np.where(np.isfinite(y_h), y_h == 1, False).sum(axis=0).astype(np.int64)
    new_neg = np.where(np.isfinite(y_h), y_h == 0, False).sum(axis=0).astype(np.int64)
    pos_in = chosen["budget_inside"]["positive"]
    neg_in = chosen["budget_inside"]["negative"]
    pool_sup = np.isfinite(y_h).any(axis=1)
    per_type_target_support_new = []
    for a in addresses:
        rr = s2_rows[s2_cols == a]
        per_type_target_support_new.append(int(np.count_nonzero(pool_sup[rr])))
    mask_checks = {
        "pool_rows": int(pool.size),
        "pool_rows_sha256": C.index_hash(pool.tolist()),
        "masked_cells_total": int(masked_cells_per_task.sum()),
        "masked_cells_per_task": masked_cells_per_task.tolist(),
        "tasks": tasks_arr.tolist(),
        "new_positive_per_task": new_pos.tolist(),
        "new_negative_per_task": new_neg.tolist(),
        "budget_inside_positive": pos_in,
        "budget_inside_negative": neg_in,
        "pool_h_occurrence_max": float(h_count[pool].max()) if pool.size else 0.0,
        "pool_h_occurrence_total": float(h_count[pool].sum()) if pool.size else 0.0,
        "h_molecules_in_pool": int(np.count_nonzero(in_M[pool])),
        "valid_rows_in_pool": 0,
        "supervision_sha256": C.sha256_array(np.nan_to_num(y_h, nan=-1.0)),
        "mask_rows_sha256": C.index_hash(np.flatnonzero(in_M).tolist()),
        "per_type_target_support_new": per_type_target_support_new,
    }
    gates = {
        "all_h_counts_zero_in_pool": bool(np.all(h_count[pool] == 0)),
        "all_h_target_supervision_zero": bool(all(v == 0 for v in per_type_target_support_new)),
        "masked_cells_match_selection": bool(np.array_equal(masked_cells_per_task, np.asarray(pos_in) + np.asarray(neg_in))),
        "remaining_positive_ge_25": bool((new_pos >= C.H_KEEP_MIN_POS).all()),
        "remaining_negative_ge_500": bool((new_neg >= C.H_KEEP_MIN_NEG).all()),
        "pool_is_train_only": bool(pool.size == 0 or (pool.min() >= 0 and pool.max() < C.N_TRAIN)),
        "valid_rows_in_pool_is_zero": bool(pool.size == 0 or pool.max() < C.N_TRAIN),
    }
    mask_checks["gates"] = gates
    mask_checks["status"] = "OK" if all(gates.values()) else "FAILED"
    if mask_checks["status"] != "OK":
        C.json_dump(C.ANALYSIS / "holdout_mask.json", mask_checks)
        raise SystemExit("HOLDOUT_MASK_INVALID")

    C.atomic_save_npz(C.CACHE / "supervision_target_h.npz",
                      y=y_h, tasks=tasks_arr, holdout_rows=np.flatnonzero(in_M).astype(np.int64),
                      h_addresses=np.asarray(addresses, dtype=np.int64), pool_rows=pool)
    C.atomic_save_npz(C.ANALYSIS / "holdout_mask.npz",
                      train_M=in_M, valid_M=valid_M, train_mass_ratio=ratio_train.astype(np.float32),
                      valid_mass_ratio=ratio_valid.astype(np.float32),
                      pool_rows=pool, h_addresses=np.asarray(addresses, dtype=np.int64))
    mask_checks["supervision_target_h_sha256"] = C.sha256_file(C.CACHE / "supervision_target_h.npz")
    mask_checks["holdout_mask_npz_sha256"] = C.sha256_file(C.ANALYSIS / "holdout_mask.npz")
    mask_checks["holdout_selection_sha256"] = C.sha256_file(C.ANALYSIS / "holdout_selection.json")
    C.json_dump(C.ANALYSIS / "holdout_mask.json", mask_checks)
    C.log(f"target-H supervision: pool={pool.size} cells={int(np.isfinite(y_h).sum())} "
          f"removed={int(masked_cells_per_task.sum())}")

    # --- asset identity bundle ----------------------------------------------
    asset = asset_identity(rows, vocab, csr, scaler, sup["y_src"], y_orig, budget,
                           audit_rebuilt, pi, e_source, e_null)
    C.json_dump(C.ANALYSIS / "asset_identity.json", asset)
    C.log(f"asset identity status={asset['status']}")
    if asset["status"] != "OK":
        raise SystemExit("ASSET_BLOCKED")

    prep = {
        "schema": "pcba-zst-prep-identity-v2",
        "created_utc": C.utcnow(),
        "round_id": C.ROUND_ID,
        "git": C.git_state(),
        "env": C.env_state(),
        "boundary": C.boundary(),
        "seconds": float(time.perf_counter() - t_start),
        "artifacts": {
            "struct_csr": {"path": C.repo_rel(C.CACHE / "struct_csr.npz"),
                           "sha256": C.sha256_file(C.CACHE / "struct_csr.npz"),
                           "identity": csr.identity()},
            "rows": {"sha256": C.sha256_file(C.CACHE / "rows.npz")},
            "vocab": {"sha256": C.sha256_file(C.ANALYSIS / "vocab.json"), "dim": int(vocab["dim"]),
                      "family_keys_sha256": {f: C.index_hash(vocab["families"][f]["keys"]) for f in C.PC.FAMILIES}},
            "scaler": {"sha256": C.sha256_file(C.ANALYSIS / "scaler.json")},
            "supervision_source": {"sha256": C.sha256_file(C.CACHE / "supervision_source.npz")},
            "supervision_target_original": {"sha256": C.sha256_file(C.CACHE / "supervision_target_original.npz")},
            "supervision_target_h": {"sha256": C.sha256_file(C.CACHE / "supervision_target_h.npz")},
            "label_budget_rows": {"sha256": C.sha256_file(C.ANALYSIS / "label_budget_rows.npz")},
            "holdout_selection": {"sha256": C.sha256_file(C.ANALYSIS / "holdout_selection.json")},
            "holdout_mask": {"sha256": C.sha256_file(C.ANALYSIS / "holdout_mask.json")},
            "holdout_mask_npz": {"sha256": C.sha256_file(C.ANALYSIS / "holdout_mask.npz")},
            "asset_identity": {"sha256": C.sha256_file(C.ANALYSIS / "asset_identity.json")},
        },
        "selected_H": {
            "bucket": chosen_full["bucket"], "block_index": chosen_full["block_index"],
            "addresses": addresses, "keys": keys, "size": len(addresses),
            "frac_M": chosen_full["frac_M"], "median_h_mass_ratio": chosen_full["median_h_mass_ratio"],
        },
        "mask": {"pool_rows": int(pool.size), "masked_cells_total": int(masked_cells_per_task.sum()),
                 "supervision_sha256": mask_checks["supervision_sha256"]},
    }
    C.json_dump(C.ANALYSIS / "prep_identity.json", prep)
    C.log(f"prepare finished in {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
