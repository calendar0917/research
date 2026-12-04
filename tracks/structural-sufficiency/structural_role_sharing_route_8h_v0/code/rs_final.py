"""Final queue lock and the one-shot Official Valid evaluation.

The lock file is written *before* any full-Train training starts and records
the selected candidates, their D0-selected epoch counts and the data identity.
The evaluation reads the locked checkpoints, encodes Official Valid once
against the full-Train dictionaries and writes a single result table.  No
training, selection or hyper-parameter choice reads an Official Valid label.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

import rs_common as C
import rs_model as M
import rs_train as T


def lock() -> dict[str, Any]:
    """Freeze the candidate list using D0 evidence only."""
    rows = C.read_json(C.ANALYSIS / "main_table.json")
    by = {(r["split"], r["mode"], r["arm"], r["fit_fraction"]): r for r in rows}

    def pick(split: str, mode: str, arm: str) -> dict[str, Any] | None:
        r = by.get((split, mode, arm, 1.0))
        if r is None:
            return None
        name = f"{split}-{mode}-{arm}"
        return {
            "name": name,
            "split_evidence": split,
            "mode": mode,
            "arm": arm,
            "d0_best_epoch": int(r["best_epoch"]),
            "d0_best_dev_rmse": float(r["best_dev"]),
            "d0_final_dev_rmse": float(r["final_dev"]),
            "stop_epoch": int(r["best_epoch"]),
            "lr_horizon_epochs": C.EPOCHS,
        }

    candidates = []
    for spec in (
        ("D0", "CORE", "FREE-LOG"),            # fair independent-weight baseline
        ("D0", "ALL", "SHARE-LIN-REAL"),       # best explicit structure model
        ("D0", "ALL", "SHARE-LIN-NULL"),       # matched random-sharing control
        ("D0", "CORE", "LOCAL-S"),             # composition control
    ):
        rec = pick(*spec)
        if rec is not None:
            candidates.append(rec)
    payload = {
        "created_utc": C.utcnow(),
        "round": C.ROUND_ID,
        "test_accessed": False,
        "official_valid_policy": "single batch evaluation after all candidates are locked",
        "data": {
            "isolated_cache_sha256": C.ISOLATED_SHA256,
            "train_rows": 3360,
            "valid_rows": 420,
            "dictionary_identity_check": {
                "expected_types": 501, "expected_roles": 1018,
                "content_sha256_prefix": "82fc1fa74ace",
                "role_sha256_prefix": "e75ea37a",
            },
        },
        "selection_rule": "D0 Dev RMSE best checkpoint; no Official Valid information",
        "candidates": candidates,
        "budget_hard_cap_a100_hours": 14.0,
    }
    C.write_json(C.ANALYSIS / "final_queue_lock.json", payload)
    C.log(f"final queue locked with {len(candidates)} candidates")
    return payload


def _valid_data(mode: str) -> dict[str, np.ndarray]:
    with np.load(C.DATA / "TR" / f"valid_{mode}_x.npz", allow_pickle=False) as handle:
        return {k: np.asarray(handle[k]) for k in handle.files}


def evaluate() -> dict[str, Any]:
    lock_payload = C.read_json(C.ANALYSIS / "final_queue_lock.json")
    out: dict[str, Any] = {"created_utc": C.utcnow(), "models": {},
                           "test_accessed": False,
                           "official_valid_accessed": True,
                           "policy": "one-shot evaluation of locked checkpoints"}
    y_valid = None
    for cand in lock_payload["candidates"]:
        mode = cand["mode"]
        arm = cand["arm"]
        run_dir = C.RESULTS / "TR" / mode / f"{arm}_s0"
        run = C.read_json(run_dir / "run.json")
        model, extra = T.build_model(arm, "TR", mode, 0)
        state = torch.load(run_dir / "checkpoint_final.pt", map_location="cpu")
        model.load_state_dict(state["model_state"])
        model.eval()
        data = _valid_data(mode)
        n_atoms = data["n_atoms"]
        n_graphs = int(n_atoms.size)
        ptr = data["graph_atom_ptr"]
        preds = np.zeros(n_graphs, np.float64)
        batch_size = C.EVAL_BATCH_SIZE
        device = torch.device("cpu")
        p_roles = _p_roles(mode)
        with torch.no_grad():
            for start in range(0, n_graphs, batch_size):
                idx = np.arange(start, min(start + batch_size, n_graphs))
                rows = []
                cols = []
                vals = []
                counts = n_atoms[idx]
                off = np.zeros(idx.size + 1, np.int64)
                off[1:] = np.cumsum(counts)
                for j, gi in enumerate(idx.tolist()):
                    a0, a1 = int(ptr[gi]), int(ptr[gi + 1])
                    v0, v1 = int(data["x_ptr"][a0]), int(data["x_ptr"][a1])
                    if v1 <= v0:
                        continue
                    lens = np.diff(data["x_ptr"][a0:a1 + 1])
                    rep = np.repeat(np.arange(a1 - a0, dtype=np.int64), lens)
                    rows.append(rep + int(off[j]))
                    cols.append(data["x_idx"][v0:v1])
                    vals.append(data["x_val"][v0:v1].astype(np.float32))
                if rows:
                    rows = np.concatenate(rows)
                    cols = np.concatenate(cols)
                    vals = np.concatenate(vals)
                else:
                    rows = np.zeros(0, np.int64)
                    cols = np.zeros(0, np.int64)
                    vals = np.zeros(0, np.float32)
                transform = M.spec_for(arm).get("transform", "raw")
                if transform == "log1p":
                    vals = np.log1p(vals)
                elif transform == "rms":
                    with np.load(C.DATA / "TR" / f"{mode}_x.npz", allow_pickle=False) as h:
                        col_rms = np.maximum(np.asarray(h["col_rms"], np.float32), 1e-6)
                    vals = vals / col_rms[cols]
                x = torch.sparse_coo_tensor(
                    torch.as_tensor(np.stack([rows, cols]), dtype=torch.long),
                    torch.as_tensor(vals), size=(int(off[-1]), int(p_roles)),
                    device=device).coalesce()
                n = torch.as_tensor(n_atoms[idx].astype(np.float32), device=device)
                batch = {"x": x, "n": n, "atom_graph": torch.as_tensor(
                    np.repeat(np.arange(idx.size), counts), device=device)}
                preds[start:start + idx.size] = model(batch).cpu().numpy().reshape(-1)
        mean = float(run["data"]["label_mean"])
        std = float(run["data"]["label_std"])
        pred_raw = preds * std + mean
        y_valid = data["y_raw"].astype(np.float64)
        resid = pred_raw - y_valid
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        mae = float(np.mean(np.abs(resid)))
        out["models"][cand["name"]] = {
            "mode": mode, "arm": arm, "stop_epoch": int(run["epochs_run"]),
            "lock_stop_epoch": cand["stop_epoch"],
            "params": int(run["parameters"]["n_parameters"]),
            "train_fit_rmse_final": float(run["final"]["train_rmse_raw"]),
            "official_valid_rmse": rmse,
            "official_valid_mae": mae,
            "pred_sha256": C.sha256_array(pred_raw),
            "resid_sha256": C.sha256_array(resid),
        }
        np.savez_compressed(C.ANALYSIS / f"valid_predictions_{cand['name']}.npz",
                            row_id=data["row_id"], y_raw=y_valid,
                            pred_raw=pred_raw, resid=resid)
        C.log(f"Official Valid {cand['name']}: RMSE {rmse:.6f} (Fit {run['final']['train_rmse_raw']:.4f})")
    C.write_json(C.ANALYSIS / "final_official_valid.json", out)
    return out


def _p_roles(mode: str) -> int:
    with np.load(C.DATA / "TR" / f"{mode}_x.npz", allow_pickle=False) as h:
        return int(np.asarray(h["role_occ"]).size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["lock", "eval"])
    args = parser.parse_args()
    if args.task == "lock":
        lock()
    else:
        evaluate()


if __name__ == "__main__":
    main()
