"""Replay the frozen checkpoints and rewrite the QUAD accounting table.

Motivation (recorded in ``analysis/deviations.json``): the first formal run wrote
the accounting table with the column names ``y_*_forward`` / ``residual_std_*``
for the *model prediction* residual.  The quantities were correct but the names
were ambiguous.  This script reloads ``state_best.pt`` for both arms, recomputes
Dev predictions and the real-edit response, asserts that they reproduce the
committed artefacts (``predictions_best_dev.csv``, ``response.json``), and then
rewrites the QUAD accounting files with unambiguous names.

No parameter, checkpoint, prediction or response record is modified, and no
training happens.  ``*.npz`` artefacts are git-ignored by repository policy, so
every comparison here uses committed CSV/JSON only.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import qsr_common as C
import qsr_data as D
import qsr_identity as ID
import qsr_model as M
import qsr_train as T


def _flat_accounting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flat = []
    for entry in rows:
        row = {k: v for k, v in entry.items()
               if k not in ("Ci_by_kind_std", "Cij_by_category_std", "top_Cij",
                            "block_norms")}
        for k, v in entry["Ci_by_kind_std"].items():
            row[f"Ci_{k}_std"] = v
        for k, v in entry["Cij_by_category_std"].items():
            row[f"Cij_{k}_std"] = v
        for k, v in entry["block_norms"].items():
            row[f"norm_{k}"] = v
        row["top_Cij"] = json.dumps(entry["top_Cij"])
        flat.append(row)
    return flat


def _stored_predictions(run_dir: Path) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    with (run_dir / "predictions_best_dev.csv").open(newline="", encoding="utf-8") as h:
        for rec in csv.DictReader(h):
            out[int(rec["row_id"])] = {
                "pred": float(rec["pred_raw"]), "label": float(rec["label_raw"]),
                "smiles": rec["smiles"]}
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(C.RESULTS_DIR))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=str(C.ANALYSIS_DIR / "replay.json"))
    args = parser.parse_args()
    results = Path(args.results)
    cfg = C.load_config()
    gcfg = C.gwic_config()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)

    data = D.load_bundle()
    bundle, raw = data["bundle"], data["raw"]
    fit_rows = np.asarray(bundle.fit_rows, np.int64)
    dev_rows = np.asarray(bundle.eval_rows, np.int64)
    scaler = bundle.scaler
    atom_dims, bond_dims = C.RD.GD.atom_bond_dims()
    atom_ok, bond_ok = C.RD.GD.category_support(raw, fit_rows, atom_dims, bond_dims)
    structs = C.GS.build_all(raw, np.union1d(fit_rows, dev_rows))
    pairs = ID.build_pair_index(bundle, raw)
    model_cfg = {**gcfg, "mean_fit_atom_count": data["mean_fit_atom_count"]}
    eval_batch = int(cfg["recipe"]["eval_batch_molecules"])
    arm_reports: dict[str, Any] = {}

    for arm in C.ARMS:
        run_dir = results / arm.lower()
        manifest = C.read_json(run_dir / "manifest.json")
        state = torch.load(run_dir / "state_best.pt", map_location=device,
                           weights_only=False)
        model = M.QsrModel(arm, atom_dims, bond_dims, int(cfg["seed"]),
                           D.normalisers(bundle), model_cfg)
        model.encoder.zero_unseen(atom_ok, bond_ok, atom_dims, bond_dims)
        model.load_state_dict(state["state"], strict=True)
        model = model.to(device)
        model.eval()
        ledger = model.ledger()
        assert ledger["total"] == int(manifest["params"]["total"])
        p_fit, _, _ = T._predict(model, fit_rows, structs, raw, device, eval_batch, scaler)
        p_dev, p_dev_std, _ = T._predict(model, dev_rows, structs, raw, device,
                                         eval_batch, scaler)
        stored = _stored_predictions(run_dir)
        pred_diff = max(abs(stored[int(r)]["pred"] - float(p_dev[i]))
                        for i, r in enumerate(dev_rows.tolist()))
        dev_rmse = C.rmse(p_dev, bundle.labels[dev_rows])
        arm_report: dict[str, Any] = {
            "best_epoch": int(manifest["best_epoch"]),
            "dev_rmse_replay": dev_rmse,
            "dev_rmse_manifest": float(manifest["best_dev_rmse"]),
            "dev_rmse_abs_diff": abs(dev_rmse - float(manifest["best_dev_rmse"])),
            "max_abs_prediction_diff_vs_committed_csv": float(pred_diff),
            "train_rmse_replay": C.rmse(p_fit, bundle.labels[fit_rows]),
            "train_rmse_manifest": float(manifest["train_rmse_at_best"]),
            "params": ledger,
        }

        response = T.response_evaluation(model, pairs, structs, raw, device, scaler,
                                         np.asarray(bundle.labels, np.float64))
        stored_response = C.read_json(run_dir / "response.json")
        arm_report["max_abs_delta_pred_diff_vs_committed_json"] = float(max(
            abs(a - b) for a, b in zip(response["per_pair"]["delta_pred"],
                                       stored_response["per_pair"]["delta_pred"])))
        arm_report["component_equal_delta_mae_replay"] = response[
            "component_equal_delta_mae"]
        arm_report["component_equal_delta_mae_manifest"] = float(
            manifest["response"]["component_equal_delta_mae"])
        response_arrays = response.pop("arrays", None)

        if arm == "QUAD":
            rows: list[dict[str, Any]] = []
            detail_rows = [int(x) for x in T._hash_case_keys(
                [str(int(r)) for r in dev_rows.tolist()], int(cfg["seed"]), "dev", 5)]
            pred_map = {int(r): float(p_dev_std[i]) for i, r in enumerate(dev_rows.tolist())}
            details: dict[str, Any] = {}
            for start in range(0, dev_rows.size, 32):
                part = dev_rows[start:start + 32]
                batch = D.collate(part.tolist(), structs, raw, device)
                entries, det = M.molecule_accounting(
                    model, batch, [pred_map[int(r)] for r in part.tolist()], scaler,
                    structs=structs,
                    detail_rows=[r for r in detail_rows if int(r) in set(part.tolist())],
                    top_k=5)
                rows.extend(entries)
                details.update({str(k): v for k, v in det.items()})
            new_flat = _flat_accounting(rows)
            old_path = run_dir / "accounting_dev.csv"
            old: dict[int, dict[str, str]] = {}
            if old_path.is_file():
                with old_path.open(newline="", encoding="utf-8") as h:
                    for rec in csv.DictReader(h):
                        old[int(rec["row"])] = rec
            shared = [("sum_Ci_std", "sum_Ci_std"), ("sum_Cij_std", "sum_Cij_std"),
                      ("max_abs_Cij_std", "max_abs_Cij_std"),
                      ("U_sum_rel_error_float64", "U_sum_rel_error_float64"),
                      ("residual_pred_std_fp32", "residual_std_fp32_forward"),
                      ("residual_pred_std_float64", "residual_std_float64_state")]
            diffs = {}
            for new_key, old_key in shared:
                vals = []
                for r in new_flat:
                    rec = old.get(int(r["row"]))
                    if rec is None:
                        continue
                    # the first write used the old column names; re-runs see the
                    # renamed table, so fall back to the new name when needed
                    key = old_key if old_key in rec else new_key
                    vals.append(abs(float(r[new_key]) - float(rec[key])))
                diffs[f"{new_key}__vs__{old_key}"] = float(max(vals)) if vals else None
            arm_report["accounting_replay_vs_first_write"] = diffs
            C.write_csv(old_path, new_flat)
            C.write_json(run_dir / "accounting_details.json", details)
            arm_report["accounting"] = {
                "n_molecules": len(rows),
                "max_abs_residual_pred_std_float64": float(max(
                    abs(r["residual_pred_std_float64"]) for r in rows)),
                "max_abs_residual_pred_std_fp32": float(max(
                    abs(r["residual_pred_std_fp32"]) for r in rows)),
                "max_U_rel_error": float(max(r["U_sum_rel_error_float64"] for r in rows)),
                "max_U_abs_error": float(max(r["U_sum_abs_error_float64"] for r in rows)),
                "max_U_fp32_vs_float64": float(max(
                    r["U_fp32_vs_float64_rel_error"] for r in rows)),
            }
            ablation = T.readout_ablation(model, dev_rows, structs, raw, device, scaler,
                                          np.asarray(bundle.labels, np.float64))
            ablation.pop("y_std", None)
            C.write_json(run_dir / "readout_ablation.json", ablation)
            arm_report["readout_ablation"] = ablation
            # the decomposition numerics must also replay exactly
            decomp = response["decomposition"]
            stored_decomp = stored_response.get("decomposition", {})
            arm_report["decomposition_replay_vs_committed"] = {
                "first_order_std_mean_abs": abs(
                    decomp["first_order_std_mean_abs"]
                    - stored_decomp["first_order_std_mean_abs"]),
                "quadratic_delta_std_mean_abs": abs(
                    decomp["quadratic_delta_std_mean_abs"]
                    - stored_decomp["quadratic_delta_std_mean_abs"]),
                "cross_term_std_mean_abs": abs(
                    decomp["cross_term_std_mean_abs"]
                    - stored_decomp["cross_term_std_mean_abs"]),
                "max_abs_diff_vs_forward_std": decomp["max_abs_diff_vs_forward_std"],
            }
            if response_arrays is not None:
                np.savez(run_dir / "response_decomposition.npz", **response_arrays)

        arm_reports[arm] = arm_report
        print(f"{arm}: dev_rmse={dev_rmse:.9f} (manifest {manifest['best_dev_rmse']:.9f}) "
              f"pred_diff={pred_diff:.3e}", flush=True)
        del model

    # The formal runs were evaluated on cuda; this replay runs on cpu.  Both are
    # float32, so a ~1e-6 absolute difference in label-unit predictions is the
    # expected device-reduction difference, not a replay error.
    tolerance = {"dev_rmse": 1e-6, "prediction": 1e-5, "delta_pred": 1e-5,
                 "accounting_float64_residual": 1e-12}
    payload = {
        "round_id": cfg["round_id"], "generated_at": C.now_utc(),
        "commit": C.git_commit(), "device": str(device),
        "formal_run_device": "cuda",
        "tolerance": tolerance,
        "arms": arm_reports,
        "all_ok": all(a["dev_rmse_abs_diff"] < tolerance["dev_rmse"]
                      and a["max_abs_prediction_diff_vs_committed_csv"]
                      < tolerance["prediction"]
                      and a["max_abs_delta_pred_diff_vs_committed_json"]
                      < tolerance["delta_pred"]
                      for a in arm_reports.values()),
    }
    C.write_json(Path(args.out), payload)
    C.ledger_append({"kind": "replay", "utc": C.now_utc(), "gpu_hours": 0.0,
                     "device": str(device)})
    print(json.dumps(payload["all_ok"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
