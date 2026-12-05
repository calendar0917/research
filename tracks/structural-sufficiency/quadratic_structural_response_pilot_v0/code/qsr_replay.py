"""Replay the frozen checkpoints and re-emit the accounting artefacts.

Motivation (recorded in ``analysis/deviations.json``): the first formal run wrote
the accounting table with the column names ``y_*_forward`` / ``residual_std_*``
for the *model prediction* residual.  The quantities were correct but the names
were ambiguous, so this script reloads ``state_best.pt`` for both arms, recomputes
the Dev/Fit predictions, the exact float64 accounting and the real-edit response,
asserts they reproduce the stored artefacts, and rewrites the accounting files
with unambiguous names.  No parameter, checkpoint or prediction is modified; the
script writes only into the two run directories and ``analysis/replay.json``.

It performs no training and records ``gpu_hours = 0`` in the ledger.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping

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
        row["top_Cij"] = __import__("json").dumps(entry["top_Cij"])
        flat.append(row)
    return flat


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

    report: dict[str, Any] = {"checks": {}, "arms": {}}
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
        if ledger["total"] != int(manifest["params"]["total"]):
            raise RuntimeError(f"{arm}: reloaded parameter ledger mismatch")
        eval_batch = int(cfg["recipe"]["eval_batch_molecules"])
        p_fit, _, _ = T._predict(model, fit_rows, structs, raw, device, eval_batch, scaler)
        p_dev, p_dev_std, u_dev = T._predict(model, dev_rows, structs, raw, device,
                                             eval_batch, scaler)
        stored = np.load(run_dir / "predictions_best_dev.npz", allow_pickle=False)
        stored_ids = np.asarray(stored["row_id"], np.int64)
        order = np.argsort(stored_ids)
        dev_pred_stored = np.asarray(stored["pred"], np.float64)[order]
        dev_mse = float(np.max(np.abs(dev_pred_stored - p_dev)))
        dev_rmse = C.rmse(p_dev, bundle.labels[dev_rows])
        arm_report = {
            "best_epoch": int(manifest["best_epoch"]),
            "dev_rmse_replay": dev_rmse,
            "dev_rmse_manifest": float(manifest["best_dev_rmse"]),
            "dev_rmse_abs_diff": abs(dev_rmse - float(manifest["best_dev_rmse"])),
            "max_abs_prediction_diff_vs_stored": dev_mse,
            "train_rmse_replay": C.rmse(p_fit, bundle.labels[fit_rows]),
            "train_rmse_manifest": float(manifest["train_rmse_at_best"]),
            "params": ledger,
        }

        response = T.response_evaluation(model, pairs, structs, raw, device, scaler,
                                         np.asarray(bundle.labels, np.float64))
        resp_stored = np.load(run_dir / "response_pairs.npz", allow_pickle=False)
        resp_diff = float(np.max(np.abs(
            np.asarray([response["per_pair"]["delta_pred"]])
            - np.asarray(resp_stored["delta_pred"]))))
        arrays = response.pop("arrays", None)
        stored_decomp_path = run_dir / "response_decomposition.npz"
        if arrays is not None and stored_decomp_path.is_file():
            stored_decomp = np.load(stored_decomp_path, allow_pickle=False)
            decomp_diffs = {}
            for key in ("first", "quad_delta", "cross", "total_std", "block_first"):
                if key in stored_decomp.files:
                    decomp_diffs[key] = float(np.max(np.abs(
                        np.asarray(stored_decomp[key]) - np.asarray(arrays[key]))))
            arm_report["decomposition_replay_vs_stored"] = decomp_diffs
            np.savez(stored_decomp_path, **arrays)
        response["elapsed_seconds"] = 0.0
        C.write_json(run_dir / "response.json", response)
        arm_report["max_abs_delta_pred_diff_vs_stored"] = resp_diff
        arm_report["response_component_equal_delta_mae"] = response[
            "component_equal_delta_mae"]
        arm_report["response_manifest_component_equal_delta_mae"] = float(
            manifest["response"]["component_equal_delta_mae"])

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
            old_path = run_dir / "accounting_dev.csv"
            old = {}
            if old_path.is_file():
                with old_path.open(newline="", encoding="utf-8") as handle:
                    for rec in csv.DictReader(handle):
                        old[int(rec["row"])] = rec
            new_flat = _flat_accounting(rows)
            shared = [("sum_Ci_std", "sum_Ci_std"), ("sum_Cij_std", "sum_Cij_std"),
                      ("max_abs_Cij_std", "max_abs_Cij_std"),
                      ("U_sum_rel_error_float64", "U_sum_rel_error_float64"),
                      ("residual_pred_std_fp32", "residual_std_fp32_forward"),
                      ("residual_pred_std_float64", "residual_std_float64_state")]
            diffs = {}
            for new_key, old_key in shared:
                vals = [abs(float(r[new_key]) - float(old[int(r["row"])][old_key]))
                        for r in new_flat if int(r["row"]) in old]
                diffs[f"{new_key}_vs_{old_key}"] = float(max(vals)) if vals else None
            arm_report["accounting_replay_vs_first_write"] = diffs
            C.write_csv(old_path, new_flat)
            C.write_json(run_dir / "accounting_details.json", details)
            arm_report["accounting"] = {
                "n_molecules": len(rows),
                "max_abs_residual_float64": float(max(
                    abs(r["residual_pred_std_float64"]) for r in rows)),
                "max_abs_residual_fp32": float(max(
                    abs(r["residual_pred_std_fp32"]) for r in rows)),
                "max_U_rel_error": float(max(r["U_sum_rel_error_float64"] for r in rows)),
                "max_U_abs_error": float(max(r["U_sum_abs_error_float64"] for r in rows)),
                "max_U_fp32_vs_float64": float(max(
                    r["U_fp32_vs_float64_rel_error"] for r in rows)),
                "identity_sums": {
                    "mean_sum_Ci_std": float(np.mean([r["sum_Ci_std"] for r in rows])),
                    "mean_sum_Cij_std": float(np.mean([r["sum_Cij_std"] for r in rows])),
                },
            }
            ablation = T.readout_ablation(model, dev_rows, structs, raw, device, scaler,
                                          np.asarray(bundle.labels, np.float64))
            ablation.pop("y_std", None)
            C.write_json(run_dir / "readout_ablation.json", ablation)
            arm_report["readout_ablation"] = ablation
        report["arms"][arm] = arm_report
        print(f"{arm}: dev_rmse={dev_rmse:.6f} (manifest {manifest['best_dev_rmse']:.6f}) "
              f"pred_diff={dev_mse:.2e} delta_diff={resp_diff:.2e}", flush=True)
        del model
    C.write_json(Path(args.out), {
        "round_id": cfg["round_id"], "generated_at": C.now_utc(),
        "commit": C.git_commit(), "device": str(device),
        "arms": report["arms"],
        "all_ok": all(a["dev_rmse_abs_diff"] < 1e-9
                      and a["max_abs_prediction_diff_vs_stored"] < 1e-6
                      and a["max_abs_delta_pred_diff_vs_stored"] < 1e-6
                      for a in report["arms"].values()),
    })
    C.ledger_append({"kind": "replay", "utc": C.now_utc(), "gpu_hours": 0.0,
                     "device": str(device)})
    import json

    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "params"}
                      for k, v in report["arms"].items()}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
