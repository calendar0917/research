"""Post-run analysis: main table, verdict, response contrasts and case dumps.

Reads the two formal manifests (already pulled to ``results/mlp`` and
``results/quad``), the per-pair response archives and the accounting tables, and
writes ``analysis/``:

* ``main_table.{csv,json}`` — best / final / last20 / Train RMSE / response
  metrics / parameters / GPU·h
* ``response_contrast.json`` — paired component bootstrap (QUAD vs MLP)
* ``verdict.json`` — the frozen decision rules applied mechanically
* ``cases.json`` — fixed-hash Dev molecules and real-edit cases with their
  signed computation terms
* ``budget.json`` — GPU·h ledger

No training happens here and no threshold is chosen after seeing the result.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import qsr_common as C


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing manifest: {path}")
    return C.read_json(path)


def _hash_case_keys(items: Sequence[str], seed: int, tag: str, k: int) -> list[str]:
    import hashlib

    def key(x: str) -> str:
        return hashlib.sha256(f"{seed}|{tag}|{x}".encode()).hexdigest()

    return sorted(items, key=key)[: int(k)]


def _labels_and_smiles(run_dir: Path) -> dict[int, dict[str, Any]]:
    z = np.load(run_dir / "predictions_best_dev.npz", allow_pickle=False)
    ids = np.asarray(z["row_id"], np.int64)
    lab = np.asarray(z["label"], np.float64)
    smiles = {}
    if (run_dir / "predictions_best_dev.csv").is_file():
        with (run_dir / "predictions_best_dev.csv").open(newline="", encoding="utf-8") as h:
            for rec in csv.DictReader(h):
                smiles[int(rec["row_id"])] = rec["smiles"]
    return {int(r): {"label": float(lab[i]), "smiles": smiles.get(int(r), "")}
            for i, r in enumerate(ids.tolist())}


def _catalogue_rows() -> dict[str, dict[str, str]]:
    with C.CATALOGUE.open(newline="", encoding="utf-8") as handle:
        return {rec["pair_id"]: rec for rec in csv.DictReader(handle)}


def _curves(run_dir: Path) -> list[dict[str, float]]:
    rows = _read_csv(run_dir / "curves.csv")
    return [{k: (float(v) if k not in ("run_id", "arm", "split") else v)
             for k, v in r.items()} for r in rows]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(C.RESULTS_DIR))
    parser.add_argument("--out", default=str(C.ANALYSIS_DIR))
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = C.load_config()
    seed = int(cfg["seed"])
    vcfg = cfg["verdicts"]

    run_dirs = {"MLP": results / "mlp", "QUAD": results / "quad"}
    manifests = {arm: _manifest(run_dirs[arm]) for arm in C.ARMS}
    curves = {arm: _curves(run_dirs[arm]) for arm in C.ARMS}

    # -- main table -------------------------------------------------------
    main_rows = []
    for arm in C.ARMS:
        m = manifests[arm]
        resp = m["response"]
        main_rows.append({
            "arm": arm,
            "params_total": m["params"]["total"],
            "params_encoder": m["params"]["encoder"],
            "params_readout": m["params"]["readout"],
            "best_dev_rmse": m["best_dev_rmse"],
            "best_dev_mae": m["best"]["dev_mae"],
            "best_epoch": m["best_epoch"],
            "final_dev_rmse": m["final_dev_rmse"],
            "last20_dev_rmse": m["last20_dev_rmse"],
            "last20_dev_mae": m["last20_dev_mae"],
            "train_rmse_at_best": m["train_rmse_at_best"],
            "train_rmse_last20": m["last20_fit_rmse"],
            "response_component_equal_delta_mae": resp["component_equal_delta_mae"],
            "response_delta_mae": resp["delta_mae"],
            "response_delta_rmse": resp["delta_rmse"],
            "response_direction_accuracy": resp["direction_accuracy"],
            "response_corr_delta": resp["corr_delta"],
            "response_n_pairs": resp["n_pairs"],
            "response_n_components": resp["n_components"],
            "gpu_hours": m["gpu_hours"],
            "train_seconds": m["train_seconds"],
            "wall_seconds": m["wall_seconds"],
            "host": m["host"], "gpu": m["gpu"], "driver": m["driver"],
            "torch": m["torch"], "cuda": m["cuda"],
            "commit": m["commit"], "config_sha256": m["config_sha256"],
            "code_sha256": m["code_sha256"],
        })
    C.write_csv(out / "main_table.csv", main_rows)
    C.write_json(out / "main_table.json", main_rows)

    # -- response contrast ------------------------------------------------
    resp_arrays = {}
    for arm in C.ARMS:
        z = np.load(run_dirs[arm] / "response_pairs.npz", allow_pickle=False)
        resp_arrays[arm] = {k: np.asarray(z[k]) for k in z.files}
    ref = resp_arrays["MLP"]
    comp = ref["component_id"].astype(np.int64)
    err_mlp = np.abs(resp_arrays["MLP"]["delta_pred"] - ref["delta_true"])
    err_quad = np.abs(resp_arrays["QUAD"]["delta_pred"] - ref["delta_true"])
    for arm in C.ARMS:
        assert np.array_equal(resp_arrays[arm]["pair_id"], ref["pair_id"])
        assert np.array_equal(resp_arrays[arm]["component_id"], comp)
    ce_mlp, n_comp = C.component_equal(err_mlp, comp)
    ce_quad, _ = C.component_equal(err_quad, comp)
    boot = C.paired_component_bootstrap(err_quad, err_mlp, comp,
                                       n_boot=2000, seed=1703)
    contrast = {
        "n_pairs": int(err_mlp.size), "n_components": int(n_comp),
        "component_equal_delta_mae": {"MLP": ce_mlp, "QUAD": ce_quad,
                                      "QUAD_minus_MLP": ce_quad - ce_mlp},
        "delta_mae": {"MLP": float(err_mlp.mean()), "QUAD": float(err_quad.mean()),
                      "QUAD_minus_MLP": float(err_quad.mean() - err_mlp.mean())},
        "paired_component_bootstrap": boot,
        "direction_accuracy": {
            arm: float(np.mean(np.sign(resp_arrays[arm]["delta_pred"])
                               == np.sign(ref["delta_true"]))) for arm in C.ARMS},
        "insufficient_support": bool(err_mlp.size < cfg["response"]["min_pairs"]
                                     or n_comp < cfg["response"]["min_components"]),
    }
    C.write_json(out / "response_contrast.json", contrast)

    # -- decomposition / ablation tables ---------------------------------
    decomp = None
    if (run_dirs["QUAD"] / "response_decomposition.npz").is_file():
        z = np.load(run_dirs["QUAD"] / "response_decomposition.npz")
        decomp = {k: np.asarray(z[k]) for k in z.files}
    ablation = manifests["QUAD"].get("readout_ablation", {})
    accounting = _read_csv(run_dirs["QUAD"] / "accounting_dev.csv")
    acc_summary = {}
    if accounting:
        def _num(key: str) -> np.ndarray:
            return np.asarray([float(r[key]) for r in accounting], np.float64)

        cats = {}
        for key in accounting[0]:
            if key.startswith("Cij_"):
                cats[key] = float(_num(key).mean())
        ci = {}
        for key in accounting[0]:
            if key.startswith("Ci_") and key.endswith("_std"):
                ci[key] = float(_num(key).mean())
        acc_summary = {
            "n_molecules": len(accounting),
            "max_abs_residual_float64": float(np.abs(
                _num("residual_pred_std_float64")).max()),
            "max_abs_residual_fp32_forward": float(np.abs(
                _num("residual_pred_std_fp32")).max()),
            "max_U_rel_error": float(_num("U_sum_rel_error_float64").max()),
            "max_U_fp32_vs_float64": float(_num("U_fp32_vs_float64_rel_error").max()),
            "mean_sum_Ci_std": float(np.mean(_num("sum_Ci_std"))),
            "mean_sum_Cij_std": float(np.mean(_num("sum_Cij_std"))),
            "mean_abs_sum_Ci_std": float(np.mean(np.abs(_num("sum_Ci_std")))),
            "mean_abs_sum_Cij_std": float(np.mean(np.abs(_num("sum_Cij_std")))),
            "mean_abs_cij_over_ci": float(
                np.mean(np.abs(_num("sum_Cij_std")))
                / max(1e-12, np.mean(np.abs(_num("sum_Ci_std"))))),
            "Cij_category_mean_std": cats,
            "Ci_kind_mean_std": ci,
            "mean_r2_atom_mass": float(np.mean(_num("r2_atom_mass"))),
            "mean_r2_overlap_factor": float(np.mean(_num("r2_overlap_factor"))),
            "mean_n_atoms": float(np.mean(_num("n_atoms"))),
            "mean_n_bonds": float(np.mean(_num("n_bonds"))),
        }
    C.write_json(out / "accounting_summary.json", acc_summary)

    # -- verdict ----------------------------------------------------------
    mlp_best = float(manifests["MLP"]["best_dev_rmse"])
    quad_best = float(manifests["QUAD"]["best_dev_rmse"])
    gates = {
        "baseline_mlp_best_le_0.570": mlp_best <= float(vcfg["baseline_not_recovered"].split()[-1]),
        "quad_best_le_0.570": quad_best <= float(vcfg["promising"]["quad_best_max"]),
        "quad_minus_mlp_best_le_0.015": (quad_best - mlp_best)
        <= float(vcfg["promising"]["quad_minus_mlp_best_max"]),
        "quad_minus_mlp_final_le_0.025": (float(manifests["QUAD"]["final_dev_rmse"])
                                          - float(manifests["MLP"]["final_dev_rmse"]))
        <= float(vcfg["promising"]["quad_minus_mlp_final_last20_max"]),
        "quad_minus_mlp_last20_le_0.025": (float(manifests["QUAD"]["last20_dev_rmse"])
                                           - float(manifests["MLP"]["last20_dev_rmse"]))
        <= float(vcfg["promising"]["quad_minus_mlp_final_last20_max"]),
    }
    trace_ok = bool(
        acc_summary.get("max_abs_residual_float64", 1.0) <= 1e-9
        and acc_summary.get("max_U_rel_error", 1.0) <= 1e-9
        and float(manifests["QUAD"]["response"]["decomposition"]["max_abs_diff_vs_forward_std"])
        <= 1e-4)
    gates["structure_accounting_and_delta_algebra_ok"] = trace_ok
    support_ok = not contrast["insufficient_support"]
    gates["response_support_sufficient"] = support_ok
    response_gate = (ce_quad <= ce_mlp + float(vcfg["promising"]["response_component_mae_gap_max"]))
    gates["quad_response_component_mae_gate"] = bool(response_gate)
    budget_ok = (float(manifests["MLP"]["gpu_hours"]) + float(manifests["QUAD"]["gpu_hours"])
                 <= float(cfg["budget"]["gpu_hours_hard_limit"]))
    gates["budget_ok"] = budget_ok

    if not gates["baseline_mlp_best_le_0.570"]:
        verdict = "BASELINE_NOT_RECOVERED"
    elif (gates["quad_best_le_0.570"] and gates["quad_minus_mlp_best_le_0.015"]
          and gates["quad_minus_mlp_final_le_0.025"] and gates["quad_minus_mlp_last20_le_0.025"]
          and trace_ok):
        if support_ok and response_gate:
            verdict = "QUADRATIC_RESPONSE_PROMISING"
        elif support_ok:
            verdict = "QUADRATIC_RESTRICTION_LOSS"
        else:
            verdict = "PREDICTIVE_AND_TRACE_PILOT_PASS"
    else:
        verdict = "QUADRATIC_RESTRICTION_LOSS"
    if not budget_ok or not trace_ok:
        verdict = "INVALID_OR_RESOURCE_BLOCKED"
    verdict_payload = {
        "verdict": verdict,
        "gates": {k: bool(v) for k, v in gates.items()},
        "numbers": {
            "mlp_best": mlp_best, "quad_best": quad_best,
            "quad_minus_mlp_best": quad_best - mlp_best,
            "mlp_final": float(manifests["MLP"]["final_dev_rmse"]),
            "quad_final": float(manifests["QUAD"]["final_dev_rmse"]),
            "quad_minus_mlp_final": (float(manifests["QUAD"]["final_dev_rmse"])
                                     - float(manifests["MLP"]["final_dev_rmse"])),
            "mlp_last20": float(manifests["MLP"]["last20_dev_rmse"]),
            "quad_last20": float(manifests["QUAD"]["last20_dev_rmse"]),
            "quad_minus_mlp_last20": (float(manifests["QUAD"]["last20_dev_rmse"])
                                      - float(manifests["MLP"]["last20_dev_rmse"])),
            "component_equal_delta_mae": {"MLP": ce_mlp, "QUAD": ce_quad},
            "quad_minus_mlp_component_mae": ce_quad - ce_mlp,
            "train_rmse_at_best": {
                "MLP": float(manifests["MLP"]["train_rmse_at_best"]),
                "QUAD": float(manifests["QUAD"]["train_rmse_at_best"])},
        },
        "support": {"n_pairs": int(err_mlp.size), "n_components": int(n_comp),
                    "insufficient": contrast["insufficient_support"]},
        "ablation": ablation,
        "historical_reference": {
            "gwic_sentence_base_d0_s0": cfg["pins"]["gwic_v0_sentence_base_d0_s0_dev_rmse"],
            "r2_d0_s1": cfg["pins"]["r2_d0_s1_dev_rmse"]},
    }
    C.write_json(out / "verdict.json", verdict_payload)

    # -- fixed-hash cases --------------------------------------------------
    cases: dict[str, Any] = {"dev_molecules": [], "edit_pairs": []}
    details_path = run_dirs["QUAD"] / "accounting_details.json"
    dev_detail = C.read_json(details_path) if details_path.is_file() else {}
    dev_rows = sorted(int(k) for k in dev_detail.keys())
    labels_dev = _labels_and_smiles(run_dirs["QUAD"])
    catalogue = _catalogue_rows()
    for row in [int(x) for x in _hash_case_keys([str(r) for r in dev_rows], seed, "dev", 5)]:
        payload = dev_detail[str(row)]
        summary = payload["summary"]
        records = sorted(payload["records"], key=lambda r: -abs(r["C_i_std"]))
        pairs = sorted(payload["pairs"], key=lambda p: -abs(p["C_ij_std"]))
        p_mlp = _prediction_for(run_dirs["MLP"], int(row))
        p_quad = _prediction_for(run_dirs["QUAD"], int(row))
        meta = labels_dev.get(int(row), {})
        cases["dev_molecules"].append({
            "row_id": int(row),
            "label_raw": meta.get("label"),
            "smiles": meta.get("smiles"),
            "pred_MLP": p_mlp, "pred_QUAD": p_quad,
            "pred_std_forward": summary["pred_std_forward"],
            "n_atoms": summary["n_atoms"], "n_bonds": summary["n_bonds"],
            "pred_std_from_records": summary["pred_std_from_records"],
            "beta_raw": summary["beta_raw"],
            "sum_Ci_raw": summary["sum_Ci_raw"], "sum_Cij_raw": summary["sum_Cij_raw"],
            "residual_pred_std_float64": summary["residual_pred_std_float64"],
            "U_sum_rel_error": summary["U_sum_rel_error_float64"],
            "r2_atom_mass": summary.get("r2_atom_mass"),
            "r2_overlap_factor": summary.get("r2_overlap_factor"),
            "Ci_by_kind_std": summary["Ci_by_kind_std"],
            "Cij_by_category_std": summary["Cij_by_category_std"],
            "top_records": records[:5],
            "top_pairs": pairs[:5],
        })

    if decomp is not None:
        pair_ids = [str(x) for x in resp_arrays["QUAD"]["pair_id"]]
        picked = _hash_case_keys(pair_ids, seed, "pair", 5)
        for pid in picked:
            i = pair_ids.index(pid)
            cat = catalogue[pid]
            cases["edit_pairs"].append({
                "pair_id": pid,
                "row_a": int(resp_arrays["QUAD"]["row_a"][i]),
                "row_b": int(resp_arrays["QUAD"]["row_b"][i]),
                "smiles_a": labels_dev[int(resp_arrays["QUAD"]["row_a"][i])]["smiles"]
                if int(resp_arrays["QUAD"]["row_a"][i]) in labels_dev else None,
                "smiles_b": labels_dev[int(resp_arrays["QUAD"]["row_b"][i])]["smiles"]
                if int(resp_arrays["QUAD"]["row_b"][i]) in labels_dev else None,
                "core_size": int(cat["core_size"]),
                "s_size_a": int(cat["s_size_a"]), "s_size_b": int(cat["s_size_b"]),
                "cut_bond_type": int(cat["cut_bond_type"]),
                "cut_bond_stereo": int(cat["cut_bond_stereo"]),
                "cut_bond_conjugated": int(cat["cut_bond_conjugated"]),
                "transform_id": cat["transform_id"],
                "component_id": int(comp[i]),
                "y_a": float(ref["y_a"][i]), "y_b": float(ref["y_b"][i]),
                "pred_a": {"MLP": float(resp_arrays["MLP"]["pred_a"][i]),
                           "QUAD": float(resp_arrays["QUAD"]["pred_a"][i])},
                "pred_b": {"MLP": float(resp_arrays["MLP"]["pred_b"][i]),
                           "QUAD": float(resp_arrays["QUAD"]["pred_b"][i])},
                "delta_true": float(ref["delta_true"][i]),
                "delta_pred": {"MLP": float(resp_arrays["MLP"]["delta_pred"][i]),
                               "QUAD": float(resp_arrays["QUAD"]["delta_pred"][i])},
                "n_a": int(decomp["n_a"][i]), "n_b": int(decomp["n_b"][i]),
                "m_a": int(decomp["m_a"][i]), "m_b": int(decomp["m_b"][i]),
                "quad_terms_std": {
                    "first_order": float(decomp["first"][i]),
                    "delta_Q_delta": float(decomp["quad_delta"][i]),
                    "cross": float(decomp["cross"][i]),
                    "total": float(decomp["total_std"][i]),
                    "forward": float(decomp["forward_std"][i]),
                },
                "block_delta_norm": decomp["block_delta_norm"][i].tolist(),
                "block_first": decomp["block_first"][i].tolist(),
                "block_quad": decomp["block_quad"][i].tolist(),
                "block_cross": decomp["block_cross"][i].tolist(),
                "block_names": list(C.BLOCK_NAMES),
            })
    C.write_json(out / "cases.json", cases)

    # -- budget ------------------------------------------------------------
    ledger_path = results / "resource_ledger.json"
    ledger = C.read_json(ledger_path) if ledger_path.is_file() else {"entries": []}
    budget = {
        "entries": ledger.get("entries", []),
        "gpu_hours_total_runs": float(sum(m["gpu_hours"] for m in manifests.values())),
        "gpu_hours_ledger_total": float(ledger.get("gpu_hours_total", 0.0)),
        "gpu_hours_hard_limit": float(cfg["budget"]["gpu_hours_hard_limit"]),
        "gpu_wall_hard_limit_minutes": float(cfg["budget"]["gpu_wall_hard_limit_minutes"]),
        "wall_seconds_max": float(max(m["wall_seconds"] for m in manifests.values())),
    }
    C.write_json(out / "budget.json", budget)
    print(json.dumps({"verdict": verdict, "gates": verdict_payload["gates"],
                      "numbers": verdict_payload["numbers"],
                      "budget": {k: budget[k] for k in
                                 ("gpu_hours_total_runs", "gpu_hours_ledger_total",
                                  "wall_seconds_max")}},
                     indent=1, default=str))
    return 0


def _prediction_for(run_dir: Path, row: int) -> float | None:
    path = run_dir / "predictions_best_dev.npz"
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=False)
    ids = np.asarray(z["row_id"], np.int64)
    match = np.flatnonzero(ids == int(row))
    if match.size == 0:
        return None
    return float(np.asarray(z["pred"], np.float64)[match[0]])


if __name__ == "__main__":
    raise SystemExit(main())
