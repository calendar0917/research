"""Stage 2: same CACHE-LEGACY architecture, three accessible role sets.

CORE / CORE+DISC / CORE+MATCH use the same ALL-Fit basis, parameter shapes,
calibrated ALL-LEGACY initial state, full Fit labels, recipe, batch order and
seed.  The only difference is which real structural roles can enter ``q``.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import tg_common as C
import tg_train

ARMS = ("CORE", "CORE+DISC", "CORE+MATCH")


def _roles_core(split: str) -> np.ndarray:
    return np.sort(np.asarray(C.load_x(split)["core_role_ids"], np.int64))


def _roles_for_types(split: str, types: Sequence[int]) -> np.ndarray:
    roles_of_type = C.type_roles(split)
    return np.sort(np.asarray(sorted({int(r) for t in types for r in roles_of_type[int(t)]}), np.int64))


def _bootstrap_arms(se: Mapping[str, np.ndarray], scaffolds: np.ndarray,
                    seed: int = C.BOOTSTRAP_SEED,
                    n_resamples: int = C.BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    unique = np.unique(scaffolds)
    groups = [np.flatnonzero(scaffolds == s) for s in unique]
    rng = np.random.default_rng(int(seed))
    names = list(se)
    point = {k: float(np.sqrt(np.mean(se[k]))) for k in names}
    draws = {k: np.zeros(int(n_resamples), np.float64) for k in names}
    for b in range(int(n_resamples)):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        for k in names:
            draws[k][b] = float(np.sqrt(np.mean(se[k][idx])))
    out = {"point_rmse": point, "n_resamples": int(n_resamples),
           "seed": int(seed), "n_scaffolds": int(len(unique))}
    for arm in ("CORE+DISC", "CORE+MATCH"):
        gain = draws["CORE"] - draws[arm]
        out[f"gain_{arm}_minus_CORE"] = {
            "point": point["CORE"] - point[arm],
            "ci95": [float(np.quantile(gain, 0.025)), float(np.quantile(gain, 0.975))]}
    gain = draws["CORE+MATCH"] - draws["CORE+DISC"]
    out["gain_DISC_minus_MATCH"] = {
        "point": point["CORE+MATCH"] - point["CORE+DISC"],
        "ci95": [float(np.quantile(gain, 0.025)), float(np.quantile(gain, 0.975))]}
    return out


def run(split: str, *, device=None, epochs: int = C.EPOCHS) -> dict[str, Any]:
    selection = C.load_selection(split)
    if selection["status"] != "FROZEN":
        raise RuntimeError(f"selection status {selection['status']}; Stage 2 must not run")
    disc_types = [int(e["type_id"]) for e in selection["discovered"]]
    match_types = [int(t) for t in selection["matched_controls"]["sets"][0]["type_ids"]]
    core = _roles_core(split)
    disc = _roles_for_types(split, disc_types)
    match = _roles_for_types(split, match_types)
    role_sets = {"CORE": core, "CORE+DISC": np.sort(np.union1d(core, disc)),
                 "CORE+MATCH": np.sort(np.union1d(core, match))}
    if np.intersect1d(core, disc).size:
        raise RuntimeError("discovered types are not disjoint from CORE roles")
    if np.intersect1d(core, match).size:
        raise RuntimeError("matched types are not disjoint from CORE roles")
    # q projections, with the same ALL basis
    q = {name: C.q_for_roles(split, roles) for name, roles in role_sets.items()}
    results = {}
    inits = {}
    se = {}
    dev = C.dev_index(split)
    x = C.load_x(split)
    scaf = C.scaffold_by_row(split)
    scaffolds = np.asarray([scaf[int(x["row_id"][g])] for g in dev], dtype=str)
    y = np.asarray(x["y_raw"], np.float64)[dev]
    for name in ARMS:
        spec = {"arm": C.ARM, "repr": C.REPR, "transform": C.TRANSFORM,
                "variant": "real", "init": C.INIT,
                "local_dropout": C.LOCAL_DROPOUT, "ridge": C.RIDGE, "seed": C.SEED}
        out_dir = C.RESULTS / f"stage2_{split}_{name.replace('+', '_')}"
        summary = tg_train.train(
            split=split, name=f"stage2_{name}", out_dir=out_dir,
            q_override=q[name], spec=spec, seed=C.SEED, epochs=int(epochs),
            early_stop=True, select_on="dev", device=device, log_every=40)
        results[name] = {
            "role_count": int(role_sets[name].size),
            "added_roles_vs_core": int(role_sets[name].size - core.size),
            "best_dev_rmse": float(summary["best"]["dev_rmse_raw"]),
            "best_epoch": int(summary["best"]["epoch"]),
            "fit_rmse_at_best": float(summary["best"]["train_rmse_raw"]),
            "epochs_run": int(summary["epochs_run"]),
            "init_state_sha256": summary["init_state_sha256"],
            "parameters": summary["parameters"]["n_parameters"],
            "run_dir": str(out_dir.relative_to(C.ROUND)),
        }
        inits[name] = summary["init_state_sha256"]
        pred = np.load(out_dir / "best_predictions.npz")
        dev_pred = np.asarray(pred["dev_pred_raw"], np.float64)
        se[name] = (dev_pred - y) ** 2
    if len(set(inits.values())) != 1:
        raise RuntimeError("Stage-2 arms do not share one initial state")
    base = results["CORE"]["best_dev_rmse"]
    disc_rmse = results["CORE+DISC"]["best_dev_rmse"]
    match_rmse = results["CORE+MATCH"]["best_dev_rmse"]
    gain_disc = base - disc_rmse
    gain_match = match_rmse - disc_rmse
    passed = bool(gain_disc >= C.STAGE2_THRESHOLD and gain_match >= C.STAGE2_THRESHOLD)
    body = {
        "split": split, "selection_sha256": selection["selection_sha256"],
        "status": "PASS" if passed else "FAIL",
        "gate": {"threshold": C.STAGE2_THRESHOLD,
                 "gain_disc_over_core": float(gain_disc),
                 "gain_disc_over_match": float(gain_match),
                 "passed": passed},
        "arms": results,
        "bootstrap": _bootstrap_arms(se, scaffolds),
        "init_states_identical": True,
        "disc_types": disc_types, "match_types": match_types,
        "core_roles": int(core.size), "disc_roles": int(disc.size),
        "match_roles": int(match.size),
        "utc": C.utcnow(),
    }
    C.write_json(C.ANALYSIS / f"stage2_{split}.json", body)
    C.log(f"stage2 {split}: {body['status']} CORE={base:.4f} "
          f"CORE+DISC={disc_rmse:.4f} CORE+MATCH={match_rmse:.4f}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0", choices=list(C.SPLITS))
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = parser.parse_args()
    run(args.split, epochs=args.epochs)


if __name__ == "__main__":
    main()
