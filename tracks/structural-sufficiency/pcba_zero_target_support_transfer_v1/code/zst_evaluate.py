"""Stage 3: unified Official-Valid evaluation plus all mechanism equivalence gates.

Reads only the four final checkpoints, the fixed Valid rows/labels and the
structure CSR.  No model is trained or selected here.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import zst_common as C
import zst_eval as E
import zst_model as M


ARMS = ("H_REAL", "H_NULL", "H_ZERO", "H_TARGET")


def valid_labels(rows: Mapping[str, np.ndarray], tasks: Sequence[int]) -> np.ndarray:
    labels = np.load(C.PC.LABEL_ARTIFACT, mmap_mode="r", allow_pickle=False)
    return np.asarray(labels[rows["valid"]][:, list(tasks)], dtype=np.float32)


def load_arm(arm: str, device: str):
    path = C.RUNS / arm / "final.pt"
    if not path.exists():
        raise SystemExit(f"missing checkpoint {path}")
    model, cp = M.load_model_from_checkpoint(path, device)
    return model, cp, path


def per_task_bce(logits: np.ndarray, y: np.ndarray, tasks: Sequence[int]) -> dict[str, Any]:
    out = {}
    for j, t in enumerate(tasks):
        col = y[:, j]
        obs = np.isfinite(col)
        if not obs.any():
            out[str(t)] = None
            continue
        out[str(t)] = float(E._bce(logits[obs, j], col[obs]).mean())
    return out


def group_report(y_g: np.ndarray, pred: np.ndarray, tasks: Sequence[int],
                 macro_tasks_all: Sequence[int] | None = None) -> dict[str, Any]:
    records = E.per_task_ap(y_g, pred, tasks)
    scorable = E.scorable_tasks(records)
    out = {
        "per_task": records,
        "scorable_tasks": scorable,
        "macro_all_scorable": E.macro_over(records, scorable),
        "n_scorable": len(scorable),
        "masked_bce": E.masked_bce(pred, y_g),
        "per_task_bce": per_task_bce(pred, y_g, tasks),
    }
    if macro_tasks_all is not None:
        out["macro_fixed_task_subset"] = E.macro_over(records, macro_tasks_all)
        out["fixed_task_subset"] = [int(t) for t in macro_tasks_all]
    return out


def dense_check(model, csr, valid_positions: np.ndarray, scaler: Mapping[str, Any],
                device: str) -> dict[str, Any]:
    global_rows = C.N_TRAIN + np.asarray(valid_positions, dtype=np.int64)
    offsets, idx, vals, size_raw = csr.batch(global_rows)
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    size = (size_raw - mean) / scale
    with torch.no_grad():
        sparse = model(torch.from_numpy(offsets).to(device), torch.from_numpy(idx).to(device),
                       torch.from_numpy(vals).to(device), torch.from_numpy(size).to(device))
        X = torch.from_numpy(csr.dense_blocks(global_rows)).to(device)
        dense = model.forward_dense(X, torch.from_numpy(size).to(device))
    d = (sparse - dense).abs().cpu().numpy()
    return {"rows": [int(r) for r in valid_positions.tolist()],
            "max_abs_diff": float(d.max()) if d.size else 0.0,
            "matches": bool(d.size == 0 or float(d.max()) < 1e-5)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args(argv)
    t_start = time.perf_counter()

    rows = C.PC.read_split()
    panel = C.json_load(C.ANALYSIS / "task_panel.json")
    vocab = C.json_load(C.ANALYSIS / "vocab.json")
    scaler = C.json_load(C.ANALYSIS / "scaler.json")
    with np.load(C.ANALYSIS / "holdout_mask.npz", allow_pickle=False) as z:
        valid_M = np.asarray(z["valid_M"], dtype=bool)
        h_addresses = np.asarray(z["h_addresses"], dtype=np.int64)
    selection = C.json_load(C.ANALYSIS / "holdout_selection.json")
    mask_meta = C.json_load(C.ANALYSIS / "holdout_mask.json")
    variants = C.json_load(C.RUNS / "variants.json")
    dim = int(vocab["dim"])
    csr = C.PS.StructureCSR.load(C.CACHE / "struct_csr.npz", dim)
    tasks = [int(t) for t in panel["target_tasks"]]
    y_valid = valid_labels(rows, tasks)
    valid_cache_rows = C.N_TRAIN + np.arange(C.N_VALID, dtype=np.int64)

    models: dict[str, Any] = {}
    cps: dict[str, Any] = {}
    ckpt_paths: dict[str, Path] = {}
    for arm in ARMS:
        model, cp, path = load_arm(arm, args.device)
        models[arm], cps[arm], ckpt_paths[arm] = model, cp, path

    # ---------------- predictions on Official Valid --------------------------
    pred: dict[str, np.ndarray] = {}
    for arm in ARMS:
        pred[arm] = E.predict(models[arm], csr, valid_cache_rows, scaler, args.device, args.batch_size)
        np.save(C.ANALYSIS / f"pred_{arm}_valid.npy", pred[arm].astype(np.float32))
        C.atomic_save_npz(C.ANALYSIS / f"pred_{arm}_valid_aligned.npz",
                          logits=pred[arm].astype(np.float32), rows=rows["valid"].astype(np.int64),
                          tasks=np.asarray(tasks, dtype=np.int64))

    groups = {
        "PRIMARY": np.flatnonzero(valid_M),
        "FULL": np.arange(C.N_VALID, dtype=np.int64),
        "NO_H": np.flatnonzero(~valid_M),
    }
    primary_records = E.per_task_ap(y_valid[valid_M], pred["H_REAL"][valid_M], tasks)
    primary_tasks = E.scorable_tasks(primary_records)
    full_tasks_all = E.scorable_tasks(E.per_task_ap(y_valid, pred["H_REAL"], tasks))
    noh_tasks_all = E.scorable_tasks(E.per_task_ap(y_valid[~valid_M], pred["H_REAL"][~valid_M], tasks))
    primary_status = "OK" if len(primary_tasks) >= C.EVAL_MIN_TASKS else "SUPPORT_INSUFFICIENT"

    out: dict[str, Any] = {
        "schema": "pcba-zst-valid-eval-v1",
        "created_utc": C.utcnow(),
        "valid_rows": int(rows["valid"].size),
        "valid_rows_sha256": C.index_hash(rows["valid"].tolist()),
        "target_tasks": tasks,
        "holdout": {
            "h_addresses": h_addresses.tolist(),
            "bucket": selection["selected"]["bucket"],
            "block_index": selection["selected"]["block_index"],
            "descriptions": selection["selected"]["h_descriptions"],
            "primary_tasks": primary_tasks,
            "primary_status": primary_status,
            "n_primary_molecules": int(groups["PRIMARY"].size),
            "n_primary_with_any_positive": int((y_valid[valid_M] == 1).any(axis=1).sum()),
            "n_noh_molecules": int(groups["NO_H"].size),
            "full_tasks_all": full_tasks_all,
            "noh_tasks_all": noh_tasks_all,
            "primary_macro_task_set": primary_tasks,
            "full_primary_task_subset": [t for t in primary_tasks if t in full_tasks_all],
            "noh_primary_task_subset": [t for t in primary_tasks if t in noh_tasks_all],
        },
        "mask_gates": mask_meta,
        "groups": {},
        "checks": {},
        "boundary": C.boundary(),
    }

    for gname, idx in groups.items():
        y_g = y_valid[idx]
        out["groups"][gname] = {"n_molecules": int(idx.size),
                                "n_observed_cells": int(np.isfinite(y_g).sum()),
                                "arms": {}}
        for arm in ARMS:
            fixed = primary_tasks if gname != "PRIMARY" else None
            rep = group_report(y_g, pred[arm][idx], tasks, macro_tasks_all=fixed)
            rep.update({
                "checkpoint": C.repo_rel(ckpt_paths[arm]),
                "checkpoint_sha256": C.sha256_file(ckpt_paths[arm]),
                "epoch": int(cps[arm]["epoch"]),
                "e_sha256": cps[arm]["e_sha256"],
            })
            out["groups"][gname]["arms"][arm] = rep

    # ---------------- prediction-level differences ---------------------------
    primary_diff = {}
    for base in ("H_NULL", "H_ZERO", "H_TARGET"):
        d = pred["H_REAL"][valid_M] - pred[base][valid_M]
        primary_diff[f"H_REAL-{base}"] = {
            "max_abs": float(np.abs(d).max()),
            "mean_abs": float(np.abs(d).mean()),
            "n_differing_cells": int((d != 0).sum()),
            "n_cells": int(d.size),
            "per_task_mean_abs": {str(t): float(np.abs(d[:, j]).mean()) for j, t in enumerate(tasks)},
        }
    out["primary_prediction_differences"] = primary_diff

    # ---------------- mechanism equivalence gates ----------------------------
    E_real = cps["H_REAL"]["E"].numpy()
    E_null = cps["H_NULL"]["E"].numpy()
    E_zero = cps["H_ZERO"]["E"].numpy()
    E_tgt = cps["H_TARGET"]["E"].numpy()
    Hmask = np.zeros(dim, dtype=bool)
    Hmask[h_addresses] = True
    e_source = torch.load(C.PRIOR_PATHS["e_source"], map_location="cpu", weights_only=False)["E"].numpy()
    e_init = torch.load(C.PRIOR_PATHS["e_source"], map_location="cpu", weights_only=False)["E_init"].numpy()
    pi = np.load(C.PRIOR_PATHS["permutation"]).astype(np.int64)
    pi_H = pi[Hmask]

    def rows_multiset(arr: np.ndarray) -> list[str]:
        return sorted(C.sha256_array(x) for x in arr)

    # outputs on every training-pool molecule and on all no-H Valid molecules
    pool_rows = np.load(C.CACHE / "supervision_target_h.npz")["pool_rows"]
    pool_pred = {arm: E.predict(models[arm], csr, pool_rows, scaler, args.device, args.batch_size)
                 for arm in ("H_REAL", "H_NULL", "H_ZERO")}
    noh_idx = groups["NO_H"]
    noh_pred = {arm: pred[arm][noh_idx] for arm in ("H_REAL", "H_NULL", "H_ZERO")}

    # representative H-containing molecules: first 4 with any observed positive,
    # first 4 with no observed positive (Valid position order)
    pos_any = np.flatnonzero(valid_M & (y_valid == 1).any(axis=1))
    neg_any = np.flatnonzero(valid_M & ~(y_valid == 1).any(axis=1))
    rep = np.concatenate([pos_any[:4], neg_any[:4]])
    dense = {arm: dense_check(models[arm], csr, rep, scaler, args.device) for arm in ARMS}

    checks = {
        "non_h_tensors_bitwise_identical_real_null_zero": bool(
            np.array_equal(E_real[~Hmask], E_null[~Hmask])
            and np.array_equal(E_real[~Hmask], E_zero[~Hmask])
            and torch.equal(cps["H_REAL"]["head_weight"], cps["H_NULL"]["head_weight"])
            and torch.equal(cps["H_REAL"]["head_weight"], cps["H_ZERO"]["head_weight"])
            and torch.equal(cps["H_REAL"]["head_bias"], cps["H_NULL"]["head_bias"])
            and torch.equal(cps["H_REAL"]["head_bias"], cps["H_ZERO"]["head_bias"])),
        "h_row_multiset_real_equals_null": bool(rows_multiset(E_real[Hmask]) == rows_multiset(E_null[Hmask])),
        "h_rows_real_equal_e_source_h": bool(np.array_equal(E_real[Hmask], e_source[Hmask])),
        "h_rows_target_equal_e_init_h": bool(np.array_equal(E_tgt[Hmask], e_init[Hmask])),
        "h_rows_zero_exact": bool(np.all(E_zero[Hmask] == 0.0)),
        "pi_maps_H_to_H": bool(set(pi_H.tolist()) == set(np.flatnonzero(Hmask).tolist())),
        "pi_bijective_on_H": bool(np.unique(pi_H).size == int(Hmask.sum())),
        "pi_no_fixed_point_on_H": bool(not np.any(pi_H == np.flatnonzero(Hmask))),
        "training_function_identical_on_pool": bool(
            np.array_equal(pool_pred["H_REAL"], pool_pred["H_NULL"])
            and np.array_equal(pool_pred["H_REAL"], pool_pred["H_ZERO"])),
        "no_h_valid_outputs_identical": bool(
            np.array_equal(noh_pred["H_REAL"], noh_pred["H_NULL"])
            and np.array_equal(noh_pred["H_REAL"], noh_pred["H_ZERO"])),
        "dense_forward_matches_all_arms": bool(all(v["matches"] for v in dense.values())),
        "frozen_rows_unchanged_real": bool(cps["H_REAL"]["frozen_rows_unchanged"]),
        "frozen_rows_unchanged_target": bool(cps["H_TARGET"]["frozen_rows_unchanged"]),
        "zero_h_support_in_pool": bool(mask_meta["gates"]["all_h_counts_zero_in_pool"]),
        "zero_h_target_supervision": bool(mask_meta["gates"]["all_h_target_supervision_zero"]),
        "same_supervision_mask": bool(
            cps["H_REAL"]["provenance"]["supervision_target_h_sha256"]
            == cps["H_TARGET"]["provenance"]["supervision_target_h_sha256"]),
        "same_batch_order": bool(cps["H_REAL"]["batch_order_sha256"] == cps["H_TARGET"]["batch_order_sha256"]),
        "same_head_initialisation": bool(
            cps["H_REAL"]["provenance"]["head_weight_init_sha256"]
            == cps["H_TARGET"]["provenance"]["head_weight_init_sha256"]
            == C.EXPECTED["head_weight_init_sha256"]),
        "same_update_count": bool(cps["H_REAL"]["updates"] == cps["H_TARGET"]["updates"]),
        "same_frozen_row_set": bool(cps["H_REAL"]["frozen_rows"] == cps["H_TARGET"]["frozen_rows"])
        and bool(cps["H_REAL"]["frozen_rows"] == h_addresses.tolist()),
        "variants_audit_non_h_identical": bool(variants["checks"]["non_h_tensors_bitwise_identical"]),
        "variants_audit_h_multiset": bool(variants["checks"]["h_row_multiset_real_equals_null"]),
        "primary_support_sufficient": bool(primary_status == "OK"),
    }
    checks["all_mechanism_gates_pass"] = bool(all(
        checks[k] for k in checks if k != "primary_support_sufficient"))
    out["checks"] = checks
    out["dense_forward"] = dense
    out["run_checks"] = {
        "H_REAL": cps["H_REAL"]["checks"],
        "H_TARGET": cps["H_TARGET"]["checks"],
        "H_REAL_updates": int(cps["H_REAL"]["updates"]),
        "H_TARGET_updates": int(cps["H_TARGET"]["updates"]),
        "H_REAL_train_seconds": float(cps["H_REAL"]["train_seconds"]),
        "H_TARGET_train_seconds": float(cps["H_TARGET"]["train_seconds"]),
        "same_batch_order_sha256": cps["H_REAL"]["batch_order_sha256"],
    }
    out["eval_seconds"] = float(time.perf_counter() - t_start)
    C.json_dump(C.ANALYSIS / "valid_eval.json", out)
    C.log(f"primary tasks={len(primary_tasks)} status={primary_status} "
          f"macro AP=" + ", ".join(f"{a}={out['groups']['PRIMARY']['arms'][a]['macro_all_scorable']:.6f}"
                                   for a in ARMS))
    C.log(f"checks={sum(bool(v) for v in checks.values())}/{len(checks)} "
          f"all_mechanism={checks['all_mechanism_gates_pass']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
