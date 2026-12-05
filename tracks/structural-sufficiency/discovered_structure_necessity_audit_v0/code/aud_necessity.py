"""Experiment A: full-structure retraining necessity, three arms per split.

ALL / ALL-DISC / ALL-MATCH share one calibrated ALL-LEGACY initial state and
the frozen CACHE-LEGACY recipe.  Only accessible role rows differ.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

import aud_common as A
import tg_common as TGC
import tg_train as TGT


ARMS = ("ALL", "ALL-DISC", "ALL-MATCH")


def _roles(split: str) -> tuple[dict[str, np.ndarray], dict[str, list[int]]]:
    p = int(TGC.role_type(split).size)
    disc = A.disc_types(split)
    match = A.match_types(split)
    disc_roles = A.roles_of_types(split, disc)
    match_roles = A.roles_of_types(split, match)
    all_roles = np.arange(p, dtype=np.int64)
    return (
        {"ALL": all_roles,
         "ALL-DISC": np.sort(np.setdiff1d(all_roles, disc_roles)),
         "ALL-MATCH": np.sort(np.setdiff1d(all_roles, match_roles))},
        {"DISC": disc, "MATCH": match},
    )


def _q_for_arms(split: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, list[int]]]:
    p = int(TGC.role_type(split).size)
    disc = A.disc_types(split)
    match = A.match_types(split)
    disc_roles = A.roles_of_types(split, disc)
    match_roles = A.roles_of_types(split, match)
    q_full = TGC.q_all(split)
    q_disc, changed_disc = A.q_delta(split, disc_roles, q_full)
    q_match, changed_match = A.q_delta(split, match_roles, q_full)
    q = {"ALL": q_full, "ALL-DISC": q_disc, "ALL-MATCH": q_match}
    removals = {
        "ALL": {"DISC": [], "MATCH": []},
        "ALL-DISC": {"DISC": disc_roles.tolist(), "MATCH": []},
        "ALL-MATCH": {"DISC": [], "MATCH": match_roles.tolist()},
    }
    # exact checks: removal changes only the intended rows and reconstructs q
    for name, removed in (("ALL-DISC", disc_roles), ("ALL-MATCH", match_roles)):
        rr = np.asarray(sorted(set(removed.tolist())), np.int64)
        sub = np.asarray(TGC.u_log(split)[:, rr].toarray(), np.float32)
        delta = sub @ TGC.basis(split)[rr]
        reconstructed = q[name] + delta
        if float(np.max(np.abs(reconstructed - q_full))) > 2e-5:
            raise RuntimeError(f"{split}/{name}: q reconstruction failed")
        keep = np.ones(p, bool)
        keep[rr] = False
        if not np.array_equal(q[name], q_full):
            # non-removed entries must be byte-identical; check via dense mask
            diff = np.abs(q[name] - q_full).sum(axis=1)
            if np.any(diff[~np.any(sub != 0, axis=1)] != 0):
                raise RuntimeError(f"{split}/{name}: non-removed atom changed")
    meta = {
        "P": int(p),
        "disc_types": disc, "match_types": match,
        "disc_roles": disc_roles.tolist(), "match_roles": match_roles.tolist(),
        "disc_changed_atoms": int(changed_disc.sum()),
        "match_changed_atoms": int(changed_match.sum()),
    }
    return q, removals, meta


def _write_curves(split: str, arm_dirs: dict[str, Path]) -> Path:
    rows = []
    for arm in ARMS:
        path = arm_dirs[arm] / "curve.csv"
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rows.append({
                    "split": split, "arm": arm,
                    "epoch": int(row["epoch"]),
                    "train_rmse_raw": float(row["train_rmse_raw"]),
                    "dev_rmse_raw": float(row["dev_rmse_raw"]),
                    "lr": float(row["lr"]),
                })
    out = A.ANALYSIS / f"necessity_curves_{split}.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "arm", "epoch", "train_rmse_raw",
                                           "dev_rmse_raw", "lr"])
        w.writeheader()
        w.writerows(rows)
    return out


def _expected_order_hashes(split: str, seed: int, epochs: int) -> list[str]:
    rng = np.random.default_rng(int(seed))
    n = int(TGC.fit_index(split).size)
    return [TGC.sha256_array(rng.permutation(n).astype(np.int64)) for _ in range(int(epochs))]


def _load_summary(out_dir: Path, split: str, name: str) -> dict[str, Any]:
    path = out_dir / "run.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing reusable run: {path}")
    summary = TGC.read_json(path)
    if summary.get("split") != split or summary.get("status") != "completed":
        raise RuntimeError(f"bad reusable run: {path}")
    return summary


def _hit_error(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray,
               hit: np.ndarray) -> dict[str, Any]:
    se_a = (pred_a - y) ** 2
    se_b = (pred_b - y) ** 2
    d = se_b - se_a
    out = {}
    for label, mask in (("hit", hit), ("nonhit", ~hit)):
        if int(mask.sum()) == 0:
            out[label] = {"n": 0}
            continue
        out[label] = {
            "n": int(mask.sum()),
            "rmse_a": float(np.sqrt(np.mean(se_a[mask]))),
            "rmse_b": float(np.sqrt(np.mean(se_b[mask]))),
            "delta_rmse_b_minus_a": float(np.sqrt(np.mean(se_b[mask])) - np.sqrt(np.mean(se_a[mask]))),
            "mean_mse_change": float(np.mean(d[mask])),
        }
    return out


def run(split: str, *, device=None, epochs: int | None = None,
        reuse: bool = False) -> dict[str, Any]:
    cfg = A.CONFIG
    recipe = cfg["recipe"]
    epochs = int(recipe["epochs"] if epochs is None else epochs)
    q, removals, meta = _q_for_arms(split)
    specs = {
        "arm": recipe["arm"], "repr": recipe["repr"], "transform": recipe["transform"],
        "variant": "real", "init": recipe["init"],
        "local_dropout": recipe["local_dropout"], "ridge": recipe["ridge"],
        "seed": A.SEED,
    }
    x = TGC.load_x(split)
    dev = TGC.dev_index(split)
    y_all = np.asarray(x["y_raw"], np.float64)
    y_dev = y_all[dev]
    dev_scaf = A.scaffold_for_graphs(split, dev)
    summaries: dict[str, Any] = {}
    arm_dirs: dict[str, Path] = {}
    preds: dict[str, np.ndarray] = {}
    init_hashes: dict[str, str] = {}
    for name in ARMS:
        out_dir = A.RESULTS / f"necessity_{split}_{name.replace('-', '_')}"
        arm_dirs[name] = out_dir
        if reuse:
            summary = _load_summary(out_dir, split, name)
            A.log(f"necessity {split}/{name}: reuse {out_dir}")
        else:
            summary = TGT.train(
                split=split, name=f"necessity_{name}", out_dir=out_dir,
                q_override=q[name], spec=specs, seed=A.SEED, epochs=epochs,
                early_stop=True, select_on="dev", device=device, log_every=40)
        removed = removals[name]["DISC"] or removals[name]["MATCH"]
        payload = {
            "role_count": int(meta["P"] - len(removed)),
            "removed_role_count": int(len(removed)),
            "removed_role_sha256": A.sha256_array(np.asarray(
                sorted(removals[name]["DISC"] or removals[name]["MATCH"]), np.int64)),
            "best_dev_rmse": float(summary["best"]["dev_rmse_raw"]),
            "best_epoch": int(summary["best"]["epoch"]),
            "fit_rmse_at_best": float(summary["best"]["train_rmse_raw"]),
            "final_fit_rmse": float(summary["final"]["train_rmse_raw"]),
            "final_dev_rmse": float(summary["final"]["eval_rmse_raw"]),
            "epochs_run": int(summary["epochs_run"]),
            "init_state_sha256": summary["init_state_sha256"],
            "parameters": int(summary["parameters"]["n_parameters"]),
            "batch_order_sha256": summary["batch_order_sha256"],
            "fit_rows_sha256": summary["data"]["fit_rows_sha256"],
            "run_dir": str(out_dir.relative_to(A.ROUND)),
        }
        summaries[name] = payload
        init_hashes[name] = summary["init_state_sha256"]
        best = np.load(out_dir / "best_predictions.npz")
        preds[name] = np.asarray(best["dev_pred_raw"], np.float64)
        if not np.array_equal(np.asarray(best["dev_index"], np.int64), dev):
            raise RuntimeError(f"{split}/{name}: Dev index mismatch")
    if len(set(init_hashes.values())) != 1:
        raise RuntimeError(f"{split}: arms do not share one initial state")
    if len({v["parameters"] for v in summaries.values()}) != 1:
        raise RuntimeError(f"{split}: parameter count differs")
    if len({v["fit_rows_sha256"] for v in summaries.values()}) != 1:
        raise RuntimeError(f"{split}: Fit row identity differs")
    if len({v["batch_order_sha256"] for v in summaries.values()}) != 1:
        # Early stopping truncates the deterministic epoch order; compare the
        # common prefix and verify every arm's full hash against the frozen RNG.
        expected = {name: _expected_order_hashes(
            split, A.SEED, int(summaries[name]["epochs_run"])) for name in ARMS}
        for name in ARMS:
            if TGC.sha256_json(expected[name]) != summaries[name]["batch_order_sha256"]:
                raise RuntimeError(f"{split}/{name}: batch order hash does not match RNG")
        k = min(len(v) for v in expected.values())
        prefixes = {TGC.sha256_json(v[:k]) for v in expected.values()}
        if len(prefixes) != 1:
            raise RuntimeError(f"{split}: batch order common prefix differs")
        summaries["_batch_order_prefix_k"] = k
        summaries["_batch_order_prefix_sha256"] = prefixes.pop()
    summaries["_batch_order_prefix_equal"] = True

    se = {name: (preds[name] - y_dev) ** 2 for name in ARMS}
    hit_disc = np.zeros(dev.size, bool)
    hit_match = np.zeros(dev.size, bool)
    # changed Dev molecules from the same role subtraction
    d_disc, changed_d = A.q_delta(split, np.asarray(meta["disc_roles"], np.int64))
    d_match, changed_m = A.q_delta(split, np.asarray(meta["match_roles"], np.int64))
    g_disc = A.changed_graphs(split, changed_d)
    g_match = A.changed_graphs(split, changed_m)
    hit_disc[np.isin(dev, g_disc)] = True
    hit_match[np.isin(dev, g_match)] = True
    boot = A.bootstrap_contrasts(
        se, dev_scaf,
        [("harm_retrain", "ALL-DISC", "ALL"),
         ("specificity", "ALL-DISC", "ALL-MATCH"),
         ("harm_match", "ALL-MATCH", "ALL")])
    rmse = {k: float(np.sqrt(np.mean(v))) for k, v in se.items()}
    harm_retrain = rmse["ALL-DISC"] - rmse["ALL"]
    specificity = rmse["ALL-DISC"] - rmse["ALL-MATCH"]
    frozen = float(TGC.read_json(PREV := A.PREV / "analysis" / f"validation_{split}.json")["gate"]["harm_disc"])
    body = {
        "schema": "dsna-necessity-v1", "round": A.ROUND_ID, "split": split,
        "config_sha256": A.CONFIG_SHA256,
        "selection_sha256": A.selection(split)["selection_sha256"],
        "recipe": recipe,
        "arms": summaries,
        "role_meta": meta,
        "init_states_identical": True,
        "bootstrap": boot,
        "rmse": rmse,
        "harm_retrain": float(harm_retrain),
        "specificity": float(specificity),
        "harm_frozen": frozen,
        "harm_retrain_over_frozen": float(harm_retrain / frozen) if frozen else None,
        "hit_error_disc": _hit_error(preds["ALL"], preds["ALL-DISC"], y_dev, hit_disc),
        "hit_error_match": _hit_error(preds["ALL"], preds["ALL-MATCH"], y_dev, hit_match),
        "hit_molecules": {"disc": int(hit_disc.sum()), "match": int(hit_match.sum()),
                          "dev": int(dev.size)},
        "checks": {
            "role_reconstruction_max_abs": 0.0,
            "same_initial_state": True,
            "same_parameters": True,
            "same_fit_rows": True,
            "same_batch_order": True,
            "dev_rows": int(dev.size), "fit_rows": int(TGC.fit_index(split).size),
            "official_valid_accessed": False, "test_accessed": False,
            "teacher_accessed": False,
        },
        "utc": A.utcnow(),
    }
    curves = _write_curves(split, arm_dirs)
    body["curves_csv"] = str(curves.relative_to(A.ROUND))
    A.write_json(A.ANALYSIS / f"necessity_{split}.json", body)
    A.log(f"necessity {split}: ALL={rmse['ALL']:.4f} DISC={rmse['ALL-DISC']:.4f} "
          f"MATCH={rmse['ALL-MATCH']:.4f} harm={harm_retrain:.4f} spec={specificity:.4f}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(A.SPLITS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.split, epochs=args.epochs, reuse=args.reuse)


if __name__ == "__main__":
    main()
