"""OOF contribution discovery and the frozen structure/matched-control lists.

Three fixed scaffold-grouped folds, each model trained on two folds and used to
measure contributions on the third.  The fixed stop epoch is the historical
CACHE-LEGACY best epoch; no checkpoint selection and no Dev signal is used.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import scipy.stats as st
import torch

import tg_common as C
import tg_match
import tg_train


def _roles_dense(atom_ids: np.ndarray, roles: Sequence[int],
                 role_atoms: Sequence[np.ndarray], role_vals: Sequence[np.ndarray],
                 p: int) -> np.ndarray:
    """Dense (n_atoms_subset x len(roles)) log1p role counts, sorted subset."""
    atom_ids = np.asarray(atom_ids, np.int64)
    mat = np.zeros((atom_ids.size, len(roles)), np.float32)
    for j, role in enumerate(roles):
        atoms = role_atoms[int(role)]
        vals = role_vals[int(role)]
        pos = np.searchsorted(atom_ids, atoms)
        valid = pos < atom_ids.size
        pos_clip = np.minimum(pos, max(0, atom_ids.size - 1))
        valid &= atom_ids[pos_clip] == atoms
        mat[pos_clip[valid], j] = vals[valid]
    return mat


def _forward_atoms(model, q_atoms: np.ndarray, n: np.ndarray,
                   atom_graph: np.ndarray, device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        batch = {"q": torch.as_tensor(q_atoms, dtype=torch.float32, device=device),
                 "n": torch.as_tensor(n.astype(np.float32), device=device),
                 "atom_graph": torch.as_tensor(atom_graph, dtype=torch.long, device=device)}
        return model(batch).detach().float().cpu().numpy().reshape(-1)


def _load_fold_models(split: str, epochs: dict[int, int], device,
                      reuse: bool) -> tuple[list[Any], dict[int, dict[str, float]], np.ndarray]:
    folds = C.folds(split)
    fold_rows = [np.asarray(v, np.int64) for v in folds["fold_rows"]]
    models: list[Any] = []
    scalers: dict[int, dict[str, float]] = {}
    pred_oof = np.full(int(C.fit_index(split).size), np.nan, np.float64)
    row_id = np.asarray(C.load_x(split)["row_id"], np.int64)
    for j in range(C.N_FOLDS):
        train_rows = np.concatenate([fold_rows[i] for i in range(C.N_FOLDS) if i != j])
        held_rows = fold_rows[j]
        eval_rows = np.flatnonzero(np.isin(row_id, held_rows))
        out_dir = C.RESULTS / f"oof_{split}_fold{j}"
        run_path = out_dir / "run.json"
        if reuse and run_path.is_file():
            run = C.read_json(run_path)
            C.log(f"{split} fold {j}: reuse {out_dir}")
        else:
            spec = {"arm": C.ARM, "repr": C.REPR, "transform": C.TRANSFORM,
                    "variant": "real", "init": C.INIT,
                    "local_dropout": C.LOCAL_DROPOUT, "ridge": C.RIDGE,
                    "seed": C.SEED}
            run = tg_train.train(
                split=split, name=f"oof_fold{j}", out_dir=out_dir,
                train_rows=train_rows, eval_rows=eval_rows, select_on="none",
                spec=spec, seed=C.SEED, epochs=C.OOF_HORIZON,
                stop_at=int(epochs[j]), early_stop=False, device=device,
                log_every=40)
        # identity checks
        if run["data"]["fit_graphs"] != int(train_rows.size):
            raise RuntimeError(f"fold {j}: training size mismatch")
        if run["data"]["eval_graphs"] != int(eval_rows.size):
            raise RuntimeError(f"fold {j}: eval size mismatch")
        ckpt = tg_train.load_checkpoint(out_dir / "checkpoint_final.pt")
        if int(ckpt["epoch"]) != int(epochs[j]):
            raise RuntimeError(f"fold {j}: checkpoint epoch {ckpt['epoch']} != {epochs[j]}")
        model, ckpt2, _ = tg_train.load_model_from_checkpoint(out_dir / "checkpoint_final.pt")
        model = model.to(device)
        models.append(model)
        scalers[j] = {"mean": float(ckpt["label_mean"]), "std": float(ckpt["label_std"])}
        pred = np.load(out_dir / "final_predictions.npz")
        idx = np.asarray(pred["eval_index"], np.int64)
        row = np.asarray(pred["eval_row_id"], np.int64)
        raw = np.asarray(pred["eval_pred_raw"], np.float64)
        expected = row_id[eval_rows]
        if not np.array_equal(row, expected):
            raise RuntimeError(f"fold {j}: eval row ids mismatch")
        pred_oof[idx] = raw
    if not np.all(np.isfinite(pred_oof)):
        raise RuntimeError("OOF predictions missing for some Fit rows")
    return models, scalers, pred_oof


def _type_records(split: str, type_ids: Sequence[int], models: Sequence[Any],
                  scalers: dict[int, dict[str, float]], pred_oof: np.ndarray,
                  device) -> dict[str, np.ndarray]:
    x = C.load_x(split)
    y_raw = np.asarray(x["y_raw"], np.float64)
    n_atoms = np.asarray(x["n_atoms"], np.int64)
    gptr = np.asarray(x["graph_atom_ptr"], np.int64)
    fit = C.fit_index(split)
    n_fit = int(fit.size)
    tg = C.load_tg(split)
    fold_by_row = C.fold_of_row(split)
    row_id = np.asarray(x["row_id"], np.int64)
    fold_by_graph = np.asarray([fold_by_row[int(row_id[g])] for g in range(n_fit)], np.int64)
    scaf = C.scaffold_by_row(split)
    fit_scaf = np.asarray([scaf[int(row_id[g])] for g in range(n_fit)], dtype=object)
    uniq_scaf, scaf_id = np.unique(fit_scaf, return_inverse=True)
    d = C.load_dict(split)
    basis = C.basis(split)
    u = C.u_log(split).tocsc()
    role_atoms = [u.indices[u.indptr[r]:u.indptr[r + 1]].astype(np.int64)
                  for r in range(u.shape[1])]
    role_vals = [u.data[u.indptr[r]:u.indptr[r + 1]].astype(np.float32)
                 for r in range(u.shape[1])]
    roles_of_type = C.type_roles(split)
    q_full = C.q_all(split)
    role_k = np.asarray(d["k"], np.int64)

    out = {k: [] for k in ("type_id", "graph", "fold", "y", "pred_orig",
                           "pred_masked", "contribution", "scaffold_id")}
    recon_max = 0.0
    absent_max = 0.0
    absent_checks = 0
    t0 = time.perf_counter()
    for pos, t in enumerate(type_ids):
        t = int(t)
        roles = np.asarray(roles_of_type[t], np.int64)
        graphs = np.sort(C.type_graphs(split, t, tg))
        if graphs.size == 0:
            continue
        if int(graphs.max()) >= n_fit:
            raise RuntimeError("non-Fit graph in type support")
        starts = np.concatenate([[0], np.cumsum(n_atoms[graphs])])
        atom_ids = np.concatenate([np.arange(int(gptr[g]), int(gptr[g + 1]), dtype=np.int64)
                                   for g in graphs.tolist()])
        dens = _roles_dense(atom_ids, roles, role_atoms, role_vals, int(u.shape[1]))
        delta = np.asarray(dens @ basis[roles], np.float32)
        # cache-subtraction vs reconstructed sparse input (sampled types)
        if pos < 3 or pos % 500 == 0:
            u_sub = u[atom_ids].tolil()
            u_sub[:, roles] = 0.0
            q_recon = np.asarray(u_sub.tocsr() @ basis, np.float32)
            q_masked = q_full[atom_ids] - delta
            recon_max = max(recon_max, float(np.max(np.abs(q_recon - q_masked))))
        fold_here = fold_by_graph[graphs]
        for j in range(C.N_FOLDS):
            sel = np.flatnonzero(fold_here == j)
            if sel.size == 0:
                continue
            gs = graphs[sel]
            posj = np.concatenate([np.arange(int(starts[s]), int(starts[s]) + int(n_atoms[g]))
                                   for s, g in zip(sel.tolist(), gs.tolist())])
            q_masked = q_full[atom_ids[posj]] - delta[posj]
            n_j = n_atoms[gs]
            atom_graph_j = np.repeat(np.arange(gs.size, dtype=np.int64), n_j)
            pred_std = _forward_atoms(models[j], q_masked, n_j, atom_graph_j, device)
            pred_raw = pred_std * scalers[j]["std"] + scalers[j]["mean"]
            y = y_raw[gs]
            po = pred_oof[gs]
            contrib = (y - pred_raw) ** 2 - (y - po) ** 2
            out["type_id"].append(np.full(gs.size, t, np.int64))
            out["graph"].append(gs.astype(np.int64))
            out["fold"].append(np.full(gs.size, j, np.int64))
            out["y"].append(y)
            out["pred_orig"].append(po)
            out["pred_masked"].append(pred_raw)
            out["contribution"].append(contrib)
            out["scaffold_id"].append(scaf_id[gs].astype(np.int64))
        # absent-type intervention must leave a prediction unchanged
        absent = np.setdiff1d(np.arange(n_fit), graphs)
        if absent.size and absent_checks < 20:
            g = int(absent[0])
            a0, a1 = int(gptr[g]), int(gptr[g + 1])
            qg = q_full[a0:a1].copy()
            # roles of this type are absent from this graph: explicit check
            sub = u[a0:a1][:, roles]
            if sub.nnz == 0:
                pred_std = _forward_atoms(
                    models[fold_by_graph[g]], qg,
                    np.asarray([a1 - a0]), np.zeros(a1 - a0, np.int64), device)[0]
                j = int(fold_by_graph[g])
                pred_raw = pred_std * scalers[j]["std"] + scalers[j]["mean"]
                po = pred_oof[g]
                if not np.isfinite(po):
                    raise RuntimeError("absent-type check has no OOF prediction")
                absent_max = max(absent_max, float(abs(pred_raw - po)))
                absent_checks += 1
        if (pos + 1) % 250 == 0:
            C.log(f"contrib {split}: {pos + 1}/{len(type_ids)} types "
                  f"{time.perf_counter() - t0:.1f}s")
    int_keys = {"type_id", "graph", "fold", "scaffold_id"}
    rec = {k: (np.concatenate(v) if v else np.zeros(
        0, np.int64 if k in int_keys else np.float64)) for k, v in out.items()}
    rec["_recon_max_abs_diff"] = np.asarray(recon_max)
    rec["_absent_max_abs_diff"] = np.asarray(absent_max)
    rec["_absent_checks"] = np.asarray(absent_checks)
    return rec


def _scaffold_stats(scaf: np.ndarray, contrib: np.ndarray) -> tuple[float, float, int]:
    """Equal-weight mean over non-empty scaffolds and its 10 % trimmed mean."""
    _, inv = np.unique(np.asarray(scaf, np.int64), return_inverse=True)
    sums = np.bincount(inv, weights=np.asarray(contrib, np.float64))
    counts = np.bincount(inv)
    means = sums / counts
    return float(np.mean(means)), float(st.trim_mean(means, 0.1)), int(means.size)


def _summarise(split: str, type_ids: Sequence[int], rec: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    arr = C.candidate_arrays(split)
    pos = {int(t): i for i, t in enumerate(np.asarray(arr["type_id"], np.int64).tolist())}
    roles_of_type = C.type_roles(split)
    d = C.load_dict(split)
    entries = []
    for t in type_ids:
        t = int(t)
        mask = rec["type_id"] == t
        i = pos[t]
        if not np.any(mask):
            entries.append({"type_id": t, "type_key": C.key_string(
                int(arr["k"][i]), int(d["node_code"][t]), int(d["edge_code"][t])),
                "k": int(arr["k"][i]), "df": int(arr["df"][i]),
                "scaffold_df": int(arr["sdf"][i]), "role_count": int(arr["role_count"][i]),
                "occurrences": int(arr["occurrences"][i]),
                "root_cov": float(arr["root_cov"][i]), "mol_cov": float(arr["mol_cov"][i]),
                "n_contrib_molecules": 0, "mol_mean_contribution": 0.0,
                "scaffold_mean_contribution": 0.0,
                "trimmed_scaffold_mean_contribution": 0.0,
                "fold_means": [0.0, 0.0, 0.0], "fold_counts": [0, 0, 0],
                "n_contrib_scaffolds": 0, "n_folds_positive": 0, "score": -1.0e9, "eligible": False})
            continue
        contrib = rec["contribution"][mask]
        folds = rec["fold"][mask]
        scaf = rec["scaffold_id"][mask]
        mol_mean = float(np.mean(contrib))
        scaf_mean, trimmed, n_scaf = _scaffold_stats(scaf, contrib)
        fold_means = [0.0, 0.0, 0.0]
        fold_counts = [0, 0, 0]
        for j in range(C.N_FOLDS):
            fm = folds == j
            fold_counts[j] = int(fm.sum())
            if fm.any():
                fold_means[j] = float(np.mean(contrib[fm]))
        n_pos = int(sum(1 for j in range(C.N_FOLDS)
                        if fold_counts[j] > 0 and fold_means[j] > 0))
        m = float(arr["sdf"][i])
        score = m / (m + 10.0) * trimmed
        eligible = bool(score > 0 and n_pos >= C.SELECT_MIN_FOLDS_POSITIVE)
        entries.append({
            "type_id": t,
            "type_key": C.key_string(int(arr["k"][i]), int(d["node_code"][t]), int(d["edge_code"][t])),
            "k": int(arr["k"][i]), "df": int(arr["df"][i]),
            "scaffold_df": int(arr["sdf"][i]), "role_count": int(arr["role_count"][i]),
            "occurrences": int(arr["occurrences"][i]),
            "root_cov": float(arr["root_cov"][i]), "mol_cov": float(arr["mol_cov"][i]),
            "n_contrib_molecules": int(mask.sum()),
            "mol_mean_contribution": mol_mean,
            "scaffold_mean_contribution": scaf_mean,
            "trimmed_scaffold_mean_contribution": trimmed,
            "fold_means": fold_means, "fold_counts": fold_counts,
            "n_contrib_scaffolds": n_scaf,
            "n_folds_positive": n_pos,
            "score": float(score), "eligible": eligible,
        })
    return entries


def _selection_body(split: str, epoch: int, entries: list[dict[str, Any]],
                    registry: dict[str, Any], folds: dict[str, Any],
                    rec: dict[str, np.ndarray]) -> dict[str, Any]:
    eligible = [e for e in entries if e["eligible"]]
    eligible.sort(key=lambda e: (-e["score"], e["k"],
                                 int(e["type_key"].split(":")[1]),
                                 int(e["type_key"].split(":")[2])))
    discovered = eligible[:C.N_SELECT]
    status = "FROZEN"
    if len(discovered) < C.N_SELECT:
        status = "INSUFFICIENT_SUPPORT"
    match = None
    if status == "FROZEN":
        try:
            match = tg_match.match_payload(split, [int(e["type_id"]) for e in discovered])
        except tg_match.InsufficientMatch as exc:
            status = "INSUFFICIENT_MATCH"
            match = {"error": str(exc)}
    discovered_full = []
    for e in discovered:
        st = C.structure_json(split, int(e["type_id"]))
        discovered_full.append({**e, "structure": {"atoms": st["atoms"], "bonds": st["bonds"]}})
    body = {
        "split": split, "status": status, "oof_epoch": int(epoch),
        "candidate_registry_sha256": registry["registry_sha256"],
        "fold_sha256": folds["fold_sha256"],
        "n_candidates": int(len(entries)),
        "n_eligible": int(len(eligible)),
        "n_selected": int(len(discovered_full)),
        "ranking_rule": "score = m/(m+10) * trimmed_scaffold_mean_contribution; "
                        "eligible if score > 0 and at least 2 folds have positive mean; "
                        "top 32 by score desc (ties by size, node_code, edge_code)",
        "discovered": discovered_full,
        "matched_controls": match,
        "contribution_check": {
            "cache_subtraction_vs_reconstruction_max_abs": float(rec["_recon_max_abs_diff"]),
            "absent_type_prediction_max_abs": float(rec["_absent_max_abs_diff"]),
            "absent_type_checks": int(rec["_absent_checks"]),
        },
        "dev_accessed": False,
        "official_valid_accessed": False,
        "test_accessed": False,
        "teacher_accessed": False,
        "utc": C.utcnow(),
    }
    body["selection_sha256"] = C.sha256_json(body)
    return body


def run(split: str, *, epoch: int | None = None, reuse: bool = False,
        device=None) -> dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epoch = int(C.OOF_EPOCH[split] if epoch is None else epoch)
    registry = C.candidate_table(split)
    folds = C.folds(split)
    type_ids = np.asarray([int(e["type_id"]) for e in registry["entries"]], np.int64)
    C.log(f"discover {split}: {type_ids.size} candidates, epoch {epoch}, device {device}")
    models, scalers, pred_oof = _load_fold_models(
        split, {j: epoch for j in range(C.N_FOLDS)}, device, reuse=reuse)
    rec = _type_records(split, type_ids.tolist(), models, scalers, pred_oof, device)
    np.savez_compressed(C.ANALYSIS / f"contrib_{split}.npz", **rec)
    entries = _summarise(split, type_ids.tolist(), rec)
    C.write_json(C.ANALYSIS / f"discovery_{split}.json", {
        "split": split, "oof_epoch": epoch,
        "candidate_registry_sha256": registry["registry_sha256"],
        "fold_sha256": folds["fold_sha256"],
        "n_candidates": len(entries),
        "n_eligible": int(sum(e["eligible"] for e in entries)),
        "entries": entries,
        "dev_accessed": False, "utc": C.utcnow(),
    })
    body = _selection_body(split, epoch, entries, registry, folds, rec)
    C.write_json(C.selection_path(split), body)
    C.log(f"selection {split}: status={body['status']} "
          f"eligible={body['n_eligible']} selected={body['n_selected']}")
    if body["status"] == "FROZEN":
        for s in body["matched_controls"]["sets"]:
            C.log(f"  match seed {s['seed']}: max rel diff "
                  f"{s['max_required_relative_difference']:.3f}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0", choices=list(C.SPLITS))
    parser.add_argument("--epoch", type=int, default=None)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run(args.split, epoch=args.epoch, reuse=args.reuse)


if __name__ == "__main__":
    main()
