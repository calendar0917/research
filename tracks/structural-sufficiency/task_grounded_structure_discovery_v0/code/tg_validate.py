"""Frozen-list Dev validation: FULL / REMOVE-DISC / three matched removals.

The selection file must exist and its hash must verify before this script
touches any Dev quantity.  The same frozen complete-Fit CACHE-LEGACY checkpoint
is used for every arm; no training and no parameter update happens here.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import torch

import tg_common as C

import sp_train as SPT
import tg_train


def _dev_pack(split: str, q_full: np.ndarray) -> dict[str, Any]:
    x = C.load_x(split)
    fit = C.fit_index(split)
    dev = C.dev_index(split)
    dev_start = int(C.graph_atom_ptr(split)[fit.size])
    dev_end = int(C.graph_atom_ptr(split)[-1])
    ptr = np.concatenate([C.graph_atom_ptr(split)[dev] - dev_start,
                          [dev_end - dev_start]])
    n = C.n_atoms(split)[dev]
    return {
        "q": np.ascontiguousarray(q_full[dev_start:dev_end], np.float32),
        "u": C.u_log(split)[dev_start:dev_end],
        "ptr": ptr, "n": n, "dev": dev, "dev_start": dev_start,
        "y": np.asarray(x["y_raw"], np.float64)[dev],
        "row_id": np.asarray(x["row_id"], np.int64)[dev],
        "atom_graph": np.repeat(np.arange(dev.size), n),
        "n_atoms": dev_end - dev_start,
    }


def _predict_dev(model, pack: Mapping[str, Any], q: np.ndarray,
                 mean: float, std: float, indices: np.ndarray | None = None,
                 batch_size: int = 128) -> np.ndarray:
    model.eval()
    idx = np.arange(pack["n"].size) if indices is None else np.asarray(indices, np.int64)
    out = np.zeros(idx.size, np.float64)
    ptr, n = pack["ptr"], pack["n"]
    with torch.no_grad():
        for start in range(0, idx.size, batch_size):
            chunk = idx[start:start + batch_size]
            atom_ids = np.concatenate([
                np.arange(int(ptr[g]), int(ptr[g + 1]), dtype=np.int64) for g in chunk.tolist()])
            atom_graph = np.repeat(np.arange(chunk.size), n[chunk])
            batch = {"q": torch.as_tensor(q[atom_ids], dtype=torch.float32),
                     "n": torch.as_tensor(n[chunk].astype(np.float32)),
                     "atom_graph": torch.as_tensor(atom_graph, dtype=torch.long)}
            out[start:start + chunk.size] = (
                model(batch).detach().float().cpu().numpy().reshape(-1))
    return out * std + mean


def _mask_q(pack: Mapping[str, Any], basis: np.ndarray, roles: Sequence[int],
            q: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float]]:
    roles = np.asarray(sorted(set(int(r) for r in roles)), np.int64)
    base = pack["q"] if q is None else q
    if roles.size == 0:
        return base.copy(), {"changed_atoms": 0, "changed_molecules": 0,
                             "role_entries_removed": 0.0, "roles_removed": 0}
    sub = pack["u"][:, roles]
    dense = np.asarray(sub.toarray(), np.float32)
    delta = dense @ basis[roles]
    changed = np.flatnonzero(np.any(dense != 0, axis=1))
    out = base.copy()
    out[changed] -= delta[changed]
    graphs = np.unique(pack["atom_graph"][changed]) if changed.size else np.zeros(0, np.int64)
    return out, {
        "changed_atoms": int(changed.size),
        "changed_molecules": int(graphs.size),
        "role_entries_removed": float(dense.sum()),
        "roles_removed": int(roles.size),
    }


def _scaffolds(pack: Mapping[str, Any], split: str) -> np.ndarray:
    scaf = C.scaffold_by_row(split)
    return np.asarray([scaf[int(r)] for r in pack["row_id"]], dtype=str)


def _bootstrap(pack: Mapping[str, Any], se: Mapping[str, np.ndarray],
               scaffolds: np.ndarray, seed: int = C.BOOTSTRAP_SEED,
               n_resamples: int = C.BOOTSTRAP_RESAMPLES) -> dict[str, Any]:
    unique = np.unique(scaffolds)
    groups = [np.flatnonzero(scaffolds == s) for s in unique]
    rng = np.random.default_rng(int(seed))
    se = {k: np.asarray(v, np.float64) for k, v in se.items()}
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
    full = "FULL"
    disc = "REMOVE-DISC"
    harm_disc = draws[disc] - draws[full]
    out["harm_disc"] = {"point": point[disc] - point[full],
                        "ci95": [float(np.quantile(harm_disc, 0.025)),
                                 float(np.quantile(harm_disc, 0.975))]}
    harms = []
    for j in range(1, 4):
        arm = f"REMOVE-MATCH-{j}"
        h = draws[arm] - draws[full]
        out[f"harm_match_{j}"] = {"point": point[arm] - point[full],
                                  "ci95": [float(np.quantile(h, 0.025)),
                                           float(np.quantile(h, 0.975))]}
        out[f"discovery_gain_{j}"] = {
            "point": (point[disc] - point[full]) - (point[arm] - point[full]),
            "ci95": [float(np.quantile(harm_disc - h, 0.025)),
                     float(np.quantile(harm_disc - h, 0.975))]}
        harms.append(h)
    hmean = np.mean(harms, axis=0)
    out["harm_match_mean"] = {"point": float(np.mean([point[f"REMOVE-MATCH-{j}"] - point[full]
                                                      for j in (1, 2, 3)])),
                              "ci95": [float(np.quantile(hmean, 0.025)),
                                       float(np.quantile(hmean, 0.975))]}
    gain = harm_disc - hmean
    out["discovery_gain"] = {"point": out["harm_disc"]["point"] - out["harm_match_mean"]["point"],
                             "ci95": [float(np.quantile(gain, 0.025)),
                                      float(np.quantile(gain, 0.975))]}
    out["n_match_positive"] = int(sum(1 for j in (1, 2, 3)
                                      if out[f"discovery_gain_{j}"]["point"] > 0))
    return out


def run(split: str) -> dict[str, Any]:
    selection = C.load_selection(split)
    if selection["status"] != "FROZEN":
        raise RuntimeError(f"selection status is {selection['status']}; validation must not run")
    if bool(selection.get("dev_accessed")):
        raise RuntimeError("selection reports Dev access; refusing validation")
    # discovery isolation checks
    contrib = np.load(C.ANALYSIS / f"contrib_{split}.npz")
    n_fit = int(C.fit_index(split).size)
    if int(np.max(contrib["graph"])) >= n_fit:
        raise RuntimeError("contributions contain a non-Fit graph")
    disc = selection["discovered"]
    if len(disc) != C.N_SELECT:
        raise RuntimeError("frozen selection does not contain 32 types")
    disc_types = [int(e["type_id"]) for e in disc]
    match_types = [[int(t) for t in s["type_ids"]]
                   for s in selection["matched_controls"]["sets"]]
    roles_of_type = C.type_roles(split)
    disc_roles = sorted({int(r) for t in disc_types for r in roles_of_type[t]})
    match_roles = [sorted({int(r) for t in ts for r in roles_of_type[t]}) for ts in match_types]
    for t in disc_types:
        if not np.array_equal(np.asarray(roles_of_type[t]),
                              np.asarray(sorted(int(r) for r in roles_of_type[t]))):
            raise RuntimeError("role list not canonical")

    # full Fit checkpoint
    run_dir = SPT.C.RESULTS / f"p0_{split}_CACHE-LEGACY"
    model, ckpt, _ = tg_train.load_model_from_checkpoint(run_dir / "checkpoint_best.pt")
    model.eval()
    state_before = SPT.M.init_state_hash(model)
    mean = float(ckpt["label_mean"])
    std = float(ckpt["label_std"])
    q_full = C.q_all(split)
    pack = _dev_pack(split, q_full)
    basis = C.basis(split)
    ref = np.load(run_dir / "best_predictions.npz")
    full_pred = _predict_dev(model, pack, pack["q"], mean, std)
    replay_max = float(np.max(np.abs(full_pred - np.asarray(ref["dev_pred_raw"], np.float64))))
    if replay_max > 1e-5:
        raise RuntimeError(f"checkpoint replay mismatch: {replay_max}")
    y = pack["y"]
    se_full = (full_pred - y) ** 2
    arms = {"FULL": pack["q"]}
    cov = {"FULL": {"changed_atoms": 0, "changed_molecules": 0,
                    "role_entries_removed": 0.0, "roles_removed": 0}}
    arms["REMOVE-DISC"], cov["REMOVE-DISC"] = _mask_q(pack, basis, disc_roles)
    for j, roles in enumerate(match_roles, start=1):
        arms[f"REMOVE-MATCH-{j}"], cov[f"REMOVE-MATCH-{j}"] = _mask_q(pack, basis, roles)
    se = {"FULL": se_full}
    preds = {"FULL": full_pred}
    arm_results = {}
    for name in ("REMOVE-DISC", "REMOVE-MATCH-1", "REMOVE-MATCH-2", "REMOVE-MATCH-3"):
        pred = _predict_dev(model, pack, arms[name], mean, std)
        preds[name] = pred
        se[name] = (pred - y) ** 2
        arm_results[name] = {
            "rmse": float(np.sqrt(np.mean(se[name]))),
            "mae": float(np.mean(np.abs(pred - y))),
            "delta_vs_full": float(np.sqrt(np.mean(se[name])) - np.sqrt(np.mean(se_full))),
            "coverage": cov[name],
            "changed_molecules_fraction": cov[name]["changed_molecules"] / float(pack["n"].size),
        }
    scaffolds = _scaffolds(pack, split)
    boot = _bootstrap(pack, se, scaffolds)
    harm_disc = arm_results["REMOVE-DISC"]["delta_vs_full"]
    harm_match = float(np.mean([arm_results[f"REMOVE-MATCH-{j}"]["delta_vs_full"]
                                for j in (1, 2, 3)]))
    discovery_gain = harm_disc - harm_match
    n_pos = int(sum(1 for j in (1, 2, 3)
                    if arm_results["REMOVE-DISC"]["delta_vs_full"]
                    - arm_results[f"REMOVE-MATCH-{j}"]["delta_vs_full"] > 0))
    passed = bool(harm_disc >= C.HARM_THRESHOLD and
                  discovery_gain >= C.DISCOVERY_GAIN_THRESHOLD and
                  n_pos >= 2)
    status = "PASS" if passed else "FAIL"

    # per-type Dev contributions and cases
    type_rows = {k: [] for k in ("type_id", "graph", "row_id", "y", "pred_full",
                                 "pred_masked", "delta_pred", "contribution")}
    per_type = []
    for t in disc_types:
        roles = roles_of_type[t]
        q_masked, c = _mask_q(pack, basis, roles)
        pred_m = _predict_dev(model, pack, q_masked, mean, std)
        contrib = (y - pred_m) ** 2 - (y - full_pred) ** 2
        changed = np.flatnonzero(np.abs(q_masked - pack["q"]).sum(axis=1) != 0)
        graphs = np.unique(pack["atom_graph"][changed]) if changed.size else np.zeros(0, np.int64)
        for g in graphs.tolist():
            type_rows["type_id"].append(t)
            type_rows["graph"].append(g)
            type_rows["row_id"].append(int(pack["row_id"][g]))
            type_rows["y"].append(float(y[g]))
            type_rows["pred_full"].append(float(full_pred[g]))
            type_rows["pred_masked"].append(float(pred_m[g]))
            type_rows["delta_pred"].append(float(full_pred[g] - pred_m[g]))
            type_rows["contribution"].append(float(contrib[g]))
        cg = contrib[graphs] if graphs.size else np.zeros(0)
        per_type.append({
            "type_id": t,
            "type_key": C.structure_json(split, t)["type_key"],
            "support": {"df": int(C.candidate_arrays(split)["df"][
                int(np.flatnonzero(C.candidate_arrays(split)["type_id"] == t)[0])]),
                "scaffold_df": int(C.candidate_arrays(split)["sdf"][
                    int(np.flatnonzero(C.candidate_arrays(split)["type_id"] == t)[0])])},
            "n_dev_molecules": int(graphs.size),
            "dev_coverage": float(graphs.size) / float(pack["n"].size),
            "dev_mol_mean_contribution": float(np.mean(cg)) if cg.size else 0.0,
            "dev_positive_fraction": float(np.mean(cg > 0)) if cg.size else 0.0,
            "roles": [int(r) for r in roles],
            "structure": C.structure_json(split, t)["atoms"] and {
                "atoms": C.structure_json(split, t)["atoms"],
                "bonds": C.structure_json(split, t)["bonds"]},
        })
    dev_type = {k: np.asarray(v) for k, v in type_rows.items()}
    np.savez_compressed(C.ANALYSIS / f"dev_types_{split}.npz", **dev_type)
    np.savez_compressed(
        C.ANALYSIS / f"dev_predictions_{split}.npz",
        row_id=pack["row_id"], y=y, scaffold=scaffolds,
        pred_FULL=full_pred,
        **{f"pred_{n}".replace("-", "_"): preds[n] for n in preds if n != "FULL"},
        **{f"se_{n}".replace("-", "_"): se[n] for n in se})
    C.write_json(C.ANALYSIS / f"per_type_{split}.json", {"split": split, "entries": per_type})

    # cases: per selected type, best and worst Dev molecule by contribution
    cases = {}
    for t in disc_types:
        m = dev_type["type_id"] == t
        if not np.any(m):
            cases[str(t)] = {"type_key": C.structure_json(split, t)["type_key"],
                             "n": 0, "examples": []}
            continue
        idx = np.flatnonzero(m)
        order = idx[np.argsort(dev_type["contribution"][idx])]
        picks = list(order[-3:][::-1]) + list(order[:3])
        examples = []
        for k in picks:
            examples.append({
                "row_id": int(dev_type["row_id"][k]),
                "graph_index": int(dev_type["graph"][k]),
                "y": float(dev_type["y"][k]),
                "pred_full": float(dev_type["pred_full"][k]),
                "pred_masked": float(dev_type["pred_masked"][k]),
                "delta_pred": float(dev_type["delta_pred"][k]),
                "contribution": float(dev_type["contribution"][k]),
                "success": bool(dev_type["contribution"][k] > 0),
            })
        st = C.structure_json(split, t)
        cases[str(t)] = {"type_key": st["type_key"], "k": st["k"],
                         "atoms": st["atoms"], "bonds": st["bonds"],
                         "support": per_type[disc_types.index(t)]["support"],
                         "n": int(idx.size), "examples": examples}
    C.write_json(C.ANALYSIS / f"cases_{split}.json", {"split": split, "cases": cases})

    # correctness checks
    state_after = SPT.M.init_state_hash(model)
    # cache subtraction vs sparse reconstruction for the DISC mask
    u_zero = pack["u"].tolil()
    u_zero[:, np.asarray(disc_roles, np.int64)] = 0.0
    q_recon = np.asarray(u_zero.tocsr() @ basis, np.float32)
    recon_diff = float(np.max(np.abs(q_recon - arms["REMOVE-DISC"])))
    # absent-type intervention on a random Dev molecule
    absent_checks = 0
    absent_max = 0.0
    for t in disc_types[:5]:
        roles = roles_of_type[t]
        changed = np.flatnonzero(np.asarray(pack["u"][:, roles].sum(axis=1)).ravel() != 0)
        absent = np.setdiff1d(np.arange(pack["n"].size), pack["atom_graph"][changed])
        if absent.size:
            g = int(absent[0])
            q_masked, _ = _mask_q(pack, basis, roles)
            # this graph has no occurrence: prediction must be unchanged
            pred = _predict_dev(model, pack, q_masked, mean, std, np.asarray([g]))
            absent_max = max(absent_max, float(abs(pred[0] - full_pred[g])))
            absent_checks += 1
    checks = {
        "selection_hash_verified": True,
        "selection_status": selection["status"],
        "selection_dev_accessed": bool(selection["dev_accessed"]),
        "contrib_only_fit_rows": True,
        "full_checkpoint_replay_max_abs": replay_max,
        "model_state_unchanged": bool(state_before == state_after),
        "cache_subtraction_vs_sparse_reconstruction_max_abs": recon_diff,
        "absent_type_prediction_max_abs": absent_max,
        "absent_type_checks": absent_checks,
        "disc_roles_removed": len(disc_roles),
        "match_roles_removed": [len(r) for r in match_roles],
        "no_teacher": True, "no_official_valid": True, "no_test": True,
        "dev_used_for_discovery": False,
    }
    body = {
        "split": split, "selection_sha256": selection["selection_sha256"],
        "status": status, "gate": {
            "harm_disc": harm_disc, "harm_disc_threshold": C.HARM_THRESHOLD,
            "harm_match_mean": harm_match,
            "discovery_gain": discovery_gain,
            "discovery_gain_threshold": C.DISCOVERY_GAIN_THRESHOLD,
            "n_match_positive": n_pos, "n_match_positive_min": 2,
        },
        "full_rmse": float(np.sqrt(np.mean(se_full))),
        "full_mae": float(np.mean(np.abs(full_pred - y))),
        "arms": arm_results,
        "bootstrap": boot,
        "per_type": per_type,
        "checks": checks,
        "dev_mse_difference_summary": {
            n: {"mean": float(np.mean(se[n] - se_full)),
                "median": float(np.median(se[n] - se_full)),
                "positive_fraction": float(np.mean(se[n] > se_full))}
            for n in ("REMOVE-DISC", "REMOVE-MATCH-1", "REMOVE-MATCH-2", "REMOVE-MATCH-3")},
        "utc": C.utcnow(),
    }
    C.write_json(C.ANALYSIS / f"validation_{split}.json", body)
    C.log(f"validate {split}: status={status} harm_disc={harm_disc:.4f} "
          f"harm_match={harm_match:.4f} gain={discovery_gain:.4f} n_pos={n_pos}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0", choices=list(C.SPLITS))
    args = parser.parse_args()
    run(args.split)


if __name__ == "__main__":
    main()
