"""Post-training correctness checks.

1. frozen asset hashes + zero-Teacher / no-Test runtime audit;
2. strict per-atom locality on 10 Valid graphs (non-target perturbation must
   leave the target atom response unchanged *exactly*; target perturbation
   must change it);
3. full re-verification of the frozen PERM cache (graph totals, per-group
   per-column multisets, co-occurrence change);
4. checkpoint replay of all four arms on Valid (Final RMSE diff < 1e-6);
5. frozen-recipe consistency: identical batch order across arms (and with
   SRR-v0 DICT-V s0), identical local-map / predictor init for LOG and PERM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

import nl_common as C
import nl_data as D
import nl_models as M
import nl_prepare as P


def _load_blocks(ptr: np.ndarray, col: np.ndarray, val: np.ndarray,
                 atom_ptr: np.ndarray, rows: np.ndarray, p: int) -> list[np.ndarray]:
    blocks = []
    for row in rows.tolist():
        a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
        blocks.append(P._block_from_csr(ptr, col, val, a0, a1, p))
    return blocks


def _variant_arrays(cache: Mapping[str, np.ndarray], perm: Mapping[str, np.ndarray],
                    variant: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if variant == "orig":
        return (cache[f"{split}_x_csr_ptr"].astype(np.int64),
                cache[f"{split}_x_csr_col"], cache[f"{split}_x_csr_val"])
    return (perm[f"{split}_x_csr_ptr"].astype(np.int64),
            perm[f"{split}_x_csr_col"], perm[f"{split}_x_csr_val"])


def _node_labels(split: str) -> np.ndarray:
    with np.load(C.ISOLATED_CACHE, allow_pickle=False) as handle:
        cls = np.asarray(handle[f"raw_{split}_atom_class"], dtype=np.int64)
        charge = np.asarray(handle[f"raw_{split}_atom_charge"], dtype=np.int64)
        h = np.asarray(handle[f"raw_{split}_atom_h"], dtype=np.int64)
    return ((cls * 6 + charge) * 6 + h).astype(np.int32)


def check_replay(cache: Mapping[str, np.ndarray], perm: Mapping[str, np.ndarray],
                 device, results: Path | None = None) -> dict[str, Any]:
    root = Path(results or C.RESULTS)
    out: dict[str, Any] = {"arms": {}, "passes": True}
    for arm in C.ARM_ORDER:
        run_path = root / f"{arm}_s0" / "run.json"
        if not run_path.is_file():
            out["arms"][arm] = {"error": "run.json missing", "passes": False}
            out["passes"] = False
            continue
        run = C.read_json(run_path)
        spec = C.ARMS[arm]
        ckpt = torch.load(root / f"{arm}_s0" / "checkpoint_final.pt",
                          map_location="cpu", weights_only=False)
        model = M.build_model(arm, C.SEED).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        valid = D.load_split(cache, "valid", str(spec["variant"]), str(spec["transform"]), perm)
        rep = D.predict(model, valid, device)
        rmse_log = float(run["final"]["valid_rmse_raw"])
        rmse_rep = float(rep["rmse_raw"])
        with np.load(root / f"{arm}_s0" / "final_predictions.npz", allow_pickle=False) as handle:
            stored = {k: np.asarray(handle[k]) for k in handle.files}
        row_ok = bool(np.array_equal(stored["valid_row_id"], rep["row_id"]))
        pred_diff = float(np.max(np.abs(stored["valid_pred_raw"] - rep["pred_raw"])))
        detail = {
            "checkpoint_epoch": int(ckpt.get("epoch", -1)),
            "rmse_logged_final": rmse_log,
            "rmse_replayed": rmse_rep,
            "rmse_abs_diff": abs(rmse_log - rmse_rep),
            "prediction_max_abs_diff": pred_diff,
            "row_id_match": row_ok,
            "passes": bool(abs(rmse_log - rmse_rep) < 1e-6 and row_ok),
        }
        out["arms"][arm] = detail
        out["passes"] = out["passes"] and detail["passes"]
        C.log(f"replay {arm}: |dRMSE|={detail['rmse_abs_diff']:.3e} "
              f"max|dpred|={pred_diff:.3e} -> {detail['passes']}")
    return out


def check_locality(cache: Mapping[str, np.ndarray], perm: Mapping[str, np.ndarray],
                   device) -> dict[str, Any]:
    rng = np.random.default_rng(C.PERM_SEED)
    n_valid = int(cache["valid_n_atoms"].size)
    rows = np.sort(rng.choice(n_valid, size=10, replace=False))
    atom_ptr = cache["valid_atom_ptr"].astype(np.int64)
    targets = []
    for row in rows.tolist():
        a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
        blocks = P._block_from_csr(cache["valid_x_csr_ptr"], cache["valid_x_csr_col"],
                                   cache["valid_x_csr_val"], a0, a1, C.N_ROLES)
        nonzero = np.flatnonzero(np.any(blocks > 0, axis=1))
        if nonzero.size == 0:
            raise RuntimeError("locality graph has no attributed atom")
        targets.append(int(rng.choice(nonzero)))
    out: dict[str, Any] = {"graphs": rows.tolist(), "target_atoms": targets,
                           "arms": {}, "passes": True}
    for arm in C.ARM_ORDER:
        spec = C.ARMS[arm]
        variable = _variant_arrays(cache, perm, str(spec["variant"]), "valid")
        blocks0 = _load_blocks(*variable, atom_ptr, rows, C.N_ROLES)
        blocks_a = [b.copy() for b in blocks0]
        blocks_b = [b.copy() for b in blocks0]
        target_flat = []
        offset = 0
        for i, (block, target) in enumerate(zip(blocks0, targets)):
            n = block.shape[0]
            mask = np.ones(n, dtype=bool)
            mask[target] = False
            blocks_a[i][mask] = blocks_a[i][mask] + 1
            blocks_b[i][target] = blocks_b[i][target] + 1
            target_flat.append(offset + target)
            offset += n
        x0 = M.dense_sparse_from_blocks(blocks0, C.N_ROLES, str(spec["transform"])).to(device)
        xa = M.dense_sparse_from_blocks(blocks_a, C.N_ROLES, str(spec["transform"])).to(device)
        xb = M.dense_sparse_from_blocks(blocks_b, C.N_ROLES, str(spec["transform"])).to(device)
        model = M.build_model(arm, C.SEED).to(device)
        ckpt = torch.load(C.RESULTS / f"{arm}_s0" / "checkpoint_final.pt",
                          map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        with torch.no_grad():
            z0 = model.atom_latents(x0).detach().cpu().numpy().astype(np.float64)
            za = model.atom_latents(xa).detach().cpu().numpy().astype(np.float64)
            zb = model.atom_latents(xb).detach().cpu().numpy().astype(np.float64)
        idx = np.asarray(target_flat, dtype=np.int64)
        d_nontarget = float(np.max(np.abs(za[idx] - z0[idx])))
        d_target = float(np.max(np.abs(zb[idx] - z0[idx])))
        detail = {
            "n_graphs": int(rows.size),
            "max_abs_diff_target_after_non_target_perturbation": d_nontarget,
            "max_abs_diff_target_after_target_perturbation": d_target,
            "exact_zero_nontarget": bool(d_nontarget == 0.0),
            "participates_target": bool(d_target > 0.0),
            "passes": bool(d_nontarget == 0.0 and d_target > 0.0),
        }
        out["arms"][arm] = detail
        out["passes"] = out["passes"] and detail["passes"]
        C.log(f"locality {arm}: non-target max|dz|={d_nontarget!r}, "
              f"target max|dz|={d_target:.3e} -> {detail['passes']}")
    return out


def check_permutation(cache: Mapping[str, np.ndarray]) -> dict[str, Any]:
    perm, meta = D.load_perm_arrays(verify=True)
    recorded = C.read_json(C.ANALYSIS / "permutation_checks.json")
    out: dict[str, Any] = {"splits": {}, "passes": True,
                           "perm_cache_sha256": meta["sha256"]}
    for split in C.SPLITS:
        atom_ptr = cache[f"{split}_atom_ptr"].astype(np.int64)
        n_graphs = int(cache[f"{split}_n_atoms"].size)
        labels = _node_labels(split)
        ptr0 = cache[f"{split}_x_csr_ptr"].astype(np.int64)
        col0 = cache[f"{split}_x_csr_col"]
        val0 = cache[f"{split}_x_csr_val"]
        ptr1 = perm[f"{split}_x_csr_ptr"].astype(np.int64)
        col1 = perm[f"{split}_x_csr_col"]
        val1 = perm[f"{split}_x_csr_val"]
        b_ref = np.asarray(cache[f"{split}_b"], dtype=np.int64)
        b_max = 0
        multiset_fail = 0
        multiset_groups = 0
        permuted_graphs = 0
        for g in range(n_graphs):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            b0 = P._block_from_csr(ptr0, col0, val0, a0, a1, C.N_ROLES)
            b1 = P._block_from_csr(ptr1, col1, val1, a0, a1, C.N_ROLES)
            b_max = max(b_max, int(np.max(np.abs(
                b1.sum(axis=0, dtype=np.int64) - b_ref[g]))))
            if not np.array_equal(b0, b1):
                permuted_graphs += 1
            lab = labels[a0:a1]
            for value in np.unique(lab).tolist():
                idx = np.flatnonzero(lab == value)
                if idx.size > 1:
                    multiset_groups += 1
                    if not np.array_equal(np.sort(b0[idx], axis=0),
                                          np.sort(b1[idx], axis=0)):
                        multiset_fail += 1
        b_est = D.graph_b_from_csr(ptr1, col1, val1, atom_ptr, n_graphs, C.N_ROLES)
        b_recon = int(np.max(np.abs(b_est - b_ref)))
        rec = recorded["splits"][split]
        detail = {
            "n_graphs": n_graphs,
            "b_max_abs_diff_vs_cache": b_max,
            "b_max_abs_diff_reconstructed": b_recon,
            "multiset_groups_checked": multiset_groups,
            "multiset_failures": multiset_fail,
            "n_graphs_matrix_changed": permuted_graphs,
            "fraction_graphs_matrix_changed": float(permuted_graphs / n_graphs),
            "recorded_b_max_abs_diff": rec["b_max_abs_diff_all_graphs"],
            "recorded_multiset_failures": rec["multiset_failures"],
            "recorded_cooccurrence_global": rec["cooccurrence_global"]["relative_change"],
            "recorded_cooccurrence_per_graph": rec["cooccurrence_per_graph"],
            "matches_recorded": bool(
                b_max == rec["b_max_abs_diff_all_graphs"]
                and multiset_fail == rec["multiset_failures"]
                and b_recon == rec["b_reconstruction_max_abs_diff"]),
            "passes": bool(b_max == 0 and b_recon == 0 and multiset_fail == 0
                           and multiset_groups > 0
                           and b_max == rec["b_max_abs_diff_all_graphs"]),
        }
        out["splits"][split] = detail
        out["passes"] = out["passes"] and detail["passes"]
        C.log(f"perm check {split}: b max {b_max}, multiset failures {multiset_fail}, "
              f"changed graphs {permuted_graphs}/{n_graphs} -> {detail['passes']}")
    out["intervention_strength"] = {
        split: recorded["splits"][split]["cooccurrence_global"]["relative_change"]
        for split in C.SPLITS}
    return out


def check_assets_and_runs() -> dict[str, Any]:
    assets = D.verify_assets()
    out: dict[str, Any] = {"assets": assets, "runs": {}, "passes": bool(assets["passes"])}
    for arm in C.ARM_ORDER:
        run_path = C.RESULTS / f"{arm}_s0" / "run.json"
        if not run_path.is_file():
            continue
        run = C.read_json(run_path)
        audit = run.get("open_audit", {})
        inputs = run.get("inputs", {})
        forbidden = audit.get("forbidden", [])
        detail = {
            "test_accessed": bool(run.get("test_accessed", True)),
            "teacher_accessed": bool(run.get("teacher_accessed", True)),
            "open_audit_forbidden": forbidden,
            "isolated_cache_sha256": inputs.get("isolated_cache_sha256"),
            "srr_cache_v1_sha256": inputs.get("srr_cache_v1_sha256"),
            "dictionary_content_sha256": inputs.get("srr_dictionary_content_sha256"),
            "git_commit": run.get("git", {}).get("commit"),
            "passes": bool(not run.get("test_accessed", True)
                           and not run.get("teacher_accessed", True)
                           and not forbidden
                           and inputs.get("isolated_cache_sha256") == C.EXPECTED["isolated_cache"]
                           and inputs.get("srr_cache_v1_sha256") == C.EXPECTED["srr_cache_v1"]
                           and inputs.get("srr_dictionary_content_sha256")
                           == C.EXPECTED["srr_dictionary_content"]),
        }
        out["runs"][arm] = detail
        out["passes"] = out["passes"] and detail["passes"]
    return out


def check_recipe_consistency() -> dict[str, Any]:
    C.ensure_srr_path()
    import srr_models as SM

    out: dict[str, Any] = {"arms": {}, "passes": True}
    reference_predictor = SM.build_compact_predictor(C.SEED).state_dict()
    ref = C.read_json(C.SRR / "results" / "DICT-V_s0" / "run.json")
    out["srr_dict_v_s0_batch_order_sha256"] = ref["batch_order_sha256"]
    orders = {}
    init = {}
    for arm in C.ARM_ORDER:
        run_path = C.RESULTS / f"{arm}_s0" / "run.json"
        if not run_path.is_file():
            continue
        run = C.read_json(run_path)
        orders[arm] = run["batch_order_sha256"]
        init[arm] = run["init"]
        model = M.build_model(arm, C.SEED)
        pred_match = all(torch.equal(model.predictor.state_dict()[k].cpu(),
                                     reference_predictor[k].cpu())
                         for k in reference_predictor)
        params = M.parameter_report(model)
        expected = {
            "NL-R16-RAW": (16, "raw", 0.0),
            "NL-R32-LOG": (32, "log1p", 0.1),
            "NL-R64-LOG": (64, "log1p", 0.2),
            "NL-R32-LOG-PERM": (32, "log1p", 0.1),
        }[arm]
        detail = {
            "batch_order_sha256": orders[arm],
            "batch_order_matches_srr_dict_v_s0": orders[arm] == ref["batch_order_sha256"],
            "r": params["r"], "transform": params["transform"], "dropout": params["dropout"],
            "spec_match": (params["r"], params["transform"], params["dropout"]) == expected,
            "n_parameters": params["n_parameters"],
            "predictor_init_matches_srr_dict_v": bool(pred_match),
            "parameter_shapes": params["parameter_shapes"],
        }
        detail["passes"] = bool(detail["batch_order_matches_srr_dict_v_s0"]
                                and detail["spec_match"] and detail["predictor_init_matches_srr_dict_v"])
        out["arms"][arm] = detail
        out["passes"] = out["passes"] and detail["passes"]
    out["all_batch_orders_identical"] = len(set(orders.values())) == 1
    out["local_map_init_identical_log_perm"] = (
        init["NL-R32-LOG"]["local_map_state_sha256"]
        == init["NL-R32-LOG-PERM"]["local_map_state_sha256"])
    out["predictor_init_identical_log_perm"] = (
        init["NL-R32-LOG"]["predictor_state_sha256"]
        == init["NL-R32-LOG-PERM"]["predictor_state_sha256"])
    out["passes"] = bool(out["passes"] and out["all_batch_orders_identical"]
                         and out["local_map_init_identical_log_perm"]
                         and out["predictor_init_identical_log_perm"])
    return out


def main() -> int:
    audit = C.RepoOpenAudit()
    audit.install()
    assets = D.verify_assets()
    if not assets["passes"]:
        raise RuntimeError(f"asset verification failed: {assets['checks']}")
    cache = D.load_cache_arrays()
    perm, perm_meta = D.load_perm_arrays()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    C.log(f"post checks on {device}")
    report = {
        "schema": C.SCHEMA_CHECKS,
        "round": C.ROUND_ID,
        "git": C.git_state(),
        "environment": C.environment(),
        "assets_and_zero_teacher": check_assets_and_runs(),
        "locality": check_locality(cache, perm, device),
        "permutation": check_permutation(cache),
        "replay": check_replay(cache, perm, device),
        "recipe_consistency": check_recipe_consistency(),
        "test_accessed": False,
        "teacher_accessed": False,
        "created_at": C.utcnow(),
    }
    report["passes"] = all(report[k]["passes"] for k in (
        "assets_and_zero_teacher", "locality", "permutation", "replay", "recipe_consistency"))
    C.write_json(C.ANALYSIS / "checks_post.json", report)
    C.log(f"post checks passes={report['passes']}")
    return 0 if report["passes"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
