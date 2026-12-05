"""Correctness checks for the round.  Every check writes a boolean + detail.

Scopes are explicit so an early stage can be checked before later stages exist.
"""

from __future__ import annotations

import argparse
from typing import Any, Callable, Mapping

import numpy as np
import torch

import tg_common as C

import scg_common as SC
import sp_common as SP
import sp_train as SPT
import srr_graph as G
import tg_train


def _run_checks(checks: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    out = []
    ok = True
    for name, fn in checks.items():
        try:
            detail = fn()
            passed = bool(detail.get("pass", True)) if isinstance(detail, dict) else bool(detail)
            out.append({"name": name, "pass": passed, "detail": detail})
            ok = ok and passed
        except Exception as exc:  # noqa: BLE001
            out.append({"name": name, "pass": False, "error": f"{type(exc).__name__}: {exc}"})
            ok = False
    return {"pass": ok, "checks": out}


def _atom_identity(split: str) -> dict[str, Any]:
    keys = ["row_ids_train", "raw_train_atom_ptr", "raw_train_atom_class",
            "raw_train_atom_charge", "raw_train_atom_h"]
    got = SC.load_isolated("train", keys)
    x = C.load_x(split)
    row_ids = np.asarray(got["row_ids_train"], np.int64)
    x_rows = np.asarray(x["row_id"], np.int64)
    if not np.array_equal(np.sort(row_ids), np.sort(x_rows)):
        return {"pass": False, "error": "row ids differ from isolated Train cache"}
    pos = {int(r): i for i, r in enumerate(row_ids.tolist())}
    cls = np.asarray(got["raw_train_atom_class"], np.int64)
    charge = np.asarray(got["raw_train_atom_charge"], np.int64)
    h = np.asarray(got["raw_train_atom_h"], np.int64)
    label = G.encode_node_label(cls, charge, h)
    ptr_iso = np.asarray(got["raw_train_atom_ptr"], np.int64)
    ptr_x = np.asarray(x["graph_atom_ptr"], np.int64)
    lab_x = np.asarray(x["node_label"], np.int64)
    mism = 0
    for g, rid in enumerate(x_rows.tolist()):
        i = pos[int(rid)]
        a0, a1 = int(ptr_iso[i]), int(ptr_iso[i + 1])
        b0, b1 = int(ptr_x[g]), int(ptr_x[g + 1])
        if a1 - a0 != b1 - b0:
            return {"pass": False, "error": f"graph {g} atom count differs"}
        mism += int(np.sum(label[a0:a1] != lab_x[b0:b1]))
    return {"pass": mism == 0, "n_atoms": int(label.size),
            "n_graphs": int(x_rows.size), "mismatch": mism}


def _dict_identity(split: str) -> dict[str, Any]:
    x = C.load_x(split)
    d = C.load_dict(split)
    rt = C.role_type(split)
    if not np.array_equal(rt, np.asarray(d["role_type"], np.int64)):
        return {"pass": False, "error": "role_type differs from dictionary"}
    if not np.array_equal(np.asarray(x["role_k"], np.int64),
                          np.asarray(d["k"], np.int64)[rt]):
        return {"pass": False, "error": "role_k differs from dictionary role types"}
    core_roles = np.asarray(x["core_role_ids"], np.int64)
    tail_roles = np.asarray(x["tail_role_ids"], np.int64)
    if core_roles.size + tail_roles.size != rt.size:
        return {"pass": False, "error": "CORE/TAIL role partition size"}
    if np.intersect1d(core_roles, tail_roles).size:
        return {"pass": False, "error": "CORE/TAIL overlap"}
    core_roles_sorted = np.sort(np.concatenate([core_roles, tail_roles]))
    if not np.array_equal(core_roles_sorted, np.arange(rt.size)):
        return {"pass": False, "error": "CORE/TAIL roles do not partition ALL"}
    core_keys = C.core_type_keys(split)
    keys = C.type_keys(split)
    core_type_ids = sorted({int(rt[r]) for r in core_roles.tolist()})
    for t in core_type_ids:
        if keys[t] not in core_keys:
            return {"pass": False, "error": f"CORE role type {t} not a CORE dictionary type"}
    # every candidate type maps to exactly its rooted roles
    arr = C.candidate_arrays(split)
    roles_of_type = C.type_roles(split)
    for t in arr["type_id"].tolist():
        roles = roles_of_type[int(t)]
        slots = np.asarray(d["slot_role"][int(t)][:int(d["k"][t])], np.int64)
        slots = slots[slots >= 0]
        if not np.array_equal(np.sort(np.unique(slots)), np.sort(roles)):
            return {"pass": False, "error": f"type {t} role map mismatch"}
    return {"pass": True, "n_roles": int(rt.size), "n_core_roles": int(core_roles.size),
            "n_candidates": int(arr["type_id"].size)}


def _q_cache(split: str) -> dict[str, Any]:
    q = C.q_all(split)
    u = C.u_log(split)
    basis = C.basis(split)
    sample = np.linspace(0, q.shape[0] - 1, min(2000, q.shape[0])).astype(np.int64)
    q2 = np.asarray(u[sample] @ basis, np.float32)
    return {"pass": float(np.max(np.abs(q[sample] - q2))) < 1e-6,
            "max_abs_diff": float(np.max(np.abs(q[sample] - q2)))}


def _fold_isolation(split: str) -> dict[str, Any]:
    folds = C.folds(split)
    rows = [np.asarray(v, np.int64) for v in folds["fold_rows"]]
    fit = C.fit_index(split)
    x = C.load_x(split)
    row_ids = np.asarray(x["row_id"], np.int64)
    flat = np.concatenate(rows)
    if not np.array_equal(np.sort(flat), np.sort(row_ids[fit])):
        return {"pass": False, "error": "folds do not partition Fit"}
    scaf = C.scaffold_by_row(split)
    sets = []
    for r in rows:
        sets.append(set(scaf[int(g)] for g in r.tolist()))
    for i in range(3):
        for j in range(i + 1, 3):
            if sets[i] & sets[j]:
                return {"pass": False, "error": f"scaffold overlap folds {i}/{j}"}
    return {"pass": True, "sizes": [int(r.size) for r in rows],
            "scaffolds": [len(s) for s in sets]}


def _oof_label_isolation(split: str) -> dict[str, Any]:
    folds = C.folds(split)
    row_ids = np.asarray(C.load_x(split)["row_id"], np.int64)
    out = {}
    for j in range(3):
        run = C.read_json(C.RESULTS / f"oof_{split}_fold{j}" / "run.json")
        train_rows = np.concatenate([np.asarray(folds["fold_rows"][i], np.int64)
                                     for i in range(3) if i != j])
        held = np.asarray(folds["fold_rows"][j], np.int64)
        if np.intersect1d(train_rows, held).size:
            return {"pass": False, "error": f"fold {j} train/heldout overlap"}
        if run["data"]["fit_graphs"] != int(train_rows.size):
            return {"pass": False, "error": f"fold {j} train size mismatch"}
        if run["data"]["eval_graphs"] != int(held.size):
            return {"pass": False, "error": f"fold {j} heldout size mismatch"}
        out[str(j)] = {"train_graphs": int(train_rows.size), "heldout_graphs": int(held.size),
                       "train_sha256": run["data"]["fit_rows_sha256"],
                       "heldout_sha256": run["data"]["eval_rows_sha256"]}
    return {"pass": True, "folds": out}


def _candidate_registry(split: str) -> dict[str, Any]:
    reg = C.candidate_table(split)
    body = {k: v for k, v in reg.items() if k != "registry_sha256"}
    if C.sha256_json(body) != reg["registry_sha256"]:
        return {"pass": False, "error": "candidate registry hash mismatch"}
    arr = C.candidate_arrays(split)
    if (np.any(arr["k"] < 3) or np.any(arr["k"] > 5)
            or np.any(arr["df"] < 20) or np.any(arr["sdf"] < 10)):
        return {"pass": False, "error": "candidate threshold violated"}
    return {"pass": True, "n_candidates": int(arr["type_id"].size),
            "by_size": {str(k): int(np.sum(arr["k"] == k)) for k in (3, 4, 5)},
            "registry_sha256": reg["registry_sha256"]}


def _discovery_checks(split: str) -> dict[str, Any]:
    sel = C.load_selection(split)
    n_fit = int(C.fit_index(split).size)
    contrib = np.load(C.ANALYSIS / f"contrib_{split}.npz")
    if contrib["graph"].size and int(contrib["graph"].max()) >= n_fit:
        return {"pass": False, "error": "contribution graph outside Fit"}
    fold_by_row = C.fold_of_row(split)
    x = C.load_x(split)
    row_id = np.asarray(x["row_id"], np.int64)
    active = np.unique(contrib["graph"])
    for g in active[:200].tolist():
        if int(contrib["fold"][np.flatnonzero(contrib["graph"] == g)[0]]) != int(fold_by_row[int(row_id[g])]):
            return {"pass": False, "error": "contribution fold mismatch"}
    disc_json = C.read_json(C.ANALYSIS / f"discovery_{split}.json")
    if disc_json["n_candidates"] != C.candidate_table(split)["n_candidate_types"]:
        return {"pass": False, "error": "discovery candidate count mismatch"}
    disc_types = [int(e["type_id"]) for e in sel["discovered"]]
    core = set(int(t) for t in C.role_type(split)[np.asarray(C.load_x(split)["core_role_ids"], np.int64)].tolist())
    if any(t in core for t in disc_types):
        return {"pass": False, "error": "discovered CORE type"}
    if sel["status"] == "FROZEN":
        if len(disc_types) != C.N_SELECT:
            return {"pass": False, "error": "frozen selection is not 32 types"}
        if len(set(disc_types)) != len(disc_types):
            return {"pass": False, "error": "duplicate discovered type"}
        match = sel["matched_controls"]
        for s in match["sets"]:
            if len(s["type_ids"]) != C.N_SELECT:
                return {"pass": False, "error": "match set size"}
            if set(s["type_ids"]) & set(disc_types):
                return {"pass": False, "error": "match set overlaps discovered"}
            if s["max_required_relative_difference"] > C.MATCH_TOL:
                return {"pass": False, "error": "match tolerance"}
            if len(set(s["type_ids"])) != len(s["type_ids"]):
                return {"pass": False, "error": "match duplicate"}
    return {"pass": True, "status": sel["status"],
            "n_discovered": len(disc_types),
            "selection_sha256": sel["selection_sha256"],
            "dev_accessed": bool(sel["dev_accessed"]),
            "contrib_rows": int(contrib["graph"].size),
            "contrib_only_fit": True}


def _validation_checks(split: str) -> dict[str, Any]:
    val = C.read_json(C.ANALYSIS / f"validation_{split}.json")
    sel = C.load_selection(split)
    c = val["checks"]
    required = ["selection_hash_verified", "contrib_only_fit_rows",
                "model_state_unchanged", "no_teacher", "no_official_valid",
                "no_test"]
    for k in required:
        if not bool(c.get(k)):
            return {"pass": False, "error": f"validation check failed: {k}"}
    if float(c["full_checkpoint_replay_max_abs"]) > 1e-6:
        return {"pass": False, "error": "checkpoint replay"}
    if float(c["cache_subtraction_vs_sparse_reconstruction_max_abs"]) > 1e-5:
        return {"pass": False, "error": "cache subtraction vs reconstruction"}
    if float(c["absent_type_prediction_max_abs"]) > 1e-6:
        return {"pass": False, "error": "absent-type intervention changed prediction"}
    arms = val["arms"]
    harm_disc = arms["REMOVE-DISC"]["delta_vs_full"]
    harm_match = float(np.mean([arms[f"REMOVE-MATCH-{j}"]["delta_vs_full"] for j in (1, 2, 3)]))
    gain = harm_disc - harm_match
    n_pos = int(sum(1 for j in (1, 2, 3)
                    if arms["REMOVE-DISC"]["delta_vs_full"]
                    - arms[f"REMOVE-MATCH-{j}"]["delta_vs_full"] > 0))
    expect = bool(harm_disc >= C.HARM_THRESHOLD and gain >= C.DISCOVERY_GAIN_THRESHOLD
                  and n_pos >= 2)
    if (val["status"] == "PASS") != expect:
        return {"pass": False, "error": "gate status inconsistent with arm values"}
    if val["selection_sha256"] != sel["selection_sha256"]:
        return {"pass": False, "error": "validation selection hash mismatch"}
    return {"pass": True, "status": val["status"], "harm_disc": harm_disc,
            "harm_match": harm_match, "discovery_gain": gain, "n_positive": n_pos}


def _stage2_checks(split: str) -> dict[str, Any]:
    s2 = C.read_json(C.ANALYSIS / f"stage2_{split}.json")
    sel = C.load_selection(split)
    if s2["selection_sha256"] != sel["selection_sha256"]:
        return {"pass": False, "error": "stage2 selection hash mismatch"}
    if not s2.get("init_states_identical"):
        return {"pass": False, "error": "stage2 initial states differ"}
    arms = s2["arms"]
    if len({a["init_state_sha256"] for a in arms.values()}) != 1:
        return {"pass": False, "error": "stage2 init hash differs"}
    gain_disc = arms["CORE"]["best_dev_rmse"] - arms["CORE+DISC"]["best_dev_rmse"]
    gain_match = arms["CORE+MATCH"]["best_dev_rmse"] - arms["CORE+DISC"]["best_dev_rmse"]
    expect = bool(gain_disc >= C.STAGE2_THRESHOLD and gain_match >= C.STAGE2_THRESHOLD)
    if (s2["status"] == "PASS") != expect:
        return {"pass": False, "error": "stage2 gate inconsistent"}
    return {"pass": True, "status": s2["status"], "gain_disc": gain_disc,
            "gain_match": gain_match}


def _fidelity(split: str) -> dict[str, Any]:
    """Retrain the full-Fit CACHE-LEGACY arm to its frozen best epoch and compare."""
    cfg = C.OOF_EPOCH[split]
    out_dir = C.RESULTS / f"fidelity_{split}"
    spec = {"arm": C.ARM, "repr": C.REPR, "transform": C.TRANSFORM,
            "variant": "real", "init": C.INIT, "local_dropout": C.LOCAL_DROPOUT,
            "ridge": C.RIDGE, "seed": C.SEED}
    tg_train.train(split=split, name=f"fidelity_{split}", out_dir=out_dir,
                   spec=spec, seed=C.SEED, epochs=C.OOF_HORIZON, stop_at=cfg,
                   early_stop=False, select_on="none", log_every=1000,
                   eval_rows=np.asarray(C.fit_index(split)[:32], np.int64))
    ref = torch.load(SPT.C.RESULTS / f"p0_{split}_CACHE-LEGACY" /
                     "checkpoint_best.pt", map_location="cpu", weights_only=False)
    new = torch.load(out_dir / "checkpoint_final.pt", map_location="cpu",
                     weights_only=False)
    diffs = {}
    for key in ref["model_state"]:
        a = ref["model_state"][key].detach().cpu().numpy().astype(np.float64)
        b = new["model_state"][key].detach().cpu().numpy().astype(np.float64)
        diffs[key] = float(np.max(np.abs(a - b))) if a.size else 0.0
    max_abs = max(diffs.values())
    # Fit replay against the frozen best checkpoint
    model, ckpt, _ = tg_train.load_model_from_checkpoint(
        SPT.C.RESULTS / f"p0_{split}_CACHE-LEGACY" / "checkpoint_best.pt")
    q = C.q_all(split)
    data = tg_train.QData(split, q)
    q_tensor = torch.as_tensor(data.q)
    out = tg_train.predict_q(model, data, data.fit_index, torch.device("cpu"), q_tensor)
    refp = np.load(SPT.C.RESULTS / f"p0_{split}_CACHE-LEGACY" / "best_predictions.npz")
    replay = float(np.max(np.abs(out["pred_raw"] - np.asarray(refp["fit_pred_raw"], np.float64))))
    # retrained model: epoch-1 loss and Dev RMSE are the functional fidelity test
    import csv
    prev_curve = list(csv.DictReader(open(
        SPT.C.RESULTS / f"p0_{split}_CACHE-LEGACY" / "curve.csv")))
    new_curve = list(csv.DictReader(open(out_dir / "curve.csv")))
    first_loss_prev = float(prev_curve[0]["train_loss"])
    first_loss_new = float(new_curve[0]["train_loss"])
    retrained, ck_ret, _ = tg_train.load_model_from_checkpoint(
        out_dir / "checkpoint_final.pt")
    dev_index = np.flatnonzero(~np.asarray(C.load_x(split)["is_fit"], bool))
    dev_out = tg_train.predict_q(retrained, data, dev_index, torch.device("cpu"), q_tensor)
    ref_dev = float(ckpt.get("best_dev_rmse", 0.0)) if "best_dev_rmse" in ckpt else None
    if ref_dev is None:
        ref_dev = 0.5925770185962329 if split == "D0" else 0.6294900922362623
    dev_delta = float(dev_out["rmse_raw"]) - float(ref_dev)
    passed = (abs(first_loss_new - first_loss_prev) < 1e-5
              and abs(dev_delta) <= 0.01 and replay < 1e-6)
    return {"pass": passed, "epoch": cfg,
            "first_epoch_loss_prev": first_loss_prev,
            "first_epoch_loss_new": first_loss_new,
            "first_epoch_loss_abs_diff": abs(first_loss_new - first_loss_prev),
            "retrained_dev_rmse": float(dev_out["rmse_raw"]),
            "reference_dev_rmse": float(ref_dev),
            "dev_rmse_delta": dev_delta,
            "max_abs_state_diff": max_abs,
            "per_tensor_max_abs": diffs,
            "fit_replay_max_abs": replay,
            "note": "state-dict equality is not required: GPU reduction order is "
                    "not bitwise reproducible; epoch-1 loss, Dev result and replay are."}


def run(scope: str, split: str = "D0") -> dict[str, Any]:
    checks: dict[str, Callable[[], Any]] = {}
    if scope in ("assets", "all"):
        checks.update({
            "atom_identity": lambda: _atom_identity(split),
            "dictionary_and_roles": lambda: _dict_identity(split),
            "q_cache": lambda: _q_cache(split),
            "folds": lambda: _fold_isolation(split),
            "candidate_registry": lambda: _candidate_registry(split),
        })
    if scope in ("discovery", "all"):
        checks["oof_label_isolation"] = lambda: _oof_label_isolation(split)
        checks["discovery_freeze"] = lambda: _discovery_checks(split)
    if scope in ("validation", "all"):
        checks["validation"] = lambda: _validation_checks(split)
    if scope in ("stage2", "all"):
        checks["stage2"] = lambda: _stage2_checks(split)
    if scope == "fidelity":
        checks["recipe_fidelity"] = lambda: _fidelity(split)
    out = _run_checks(checks)
    out.update({"scope": scope, "split": split, "utc": C.utcnow()})
    path = C.ANALYSIS / f"checks_{scope}_{split}.json"
    C.write_json(path, out)
    C.log(f"checks {scope} {split}: {'PASS' if out['pass'] else 'FAIL'} "
          f"({sum(1 for c in out['checks'] if c['pass'])}/{len(out['checks'])})")
    if not out["pass"]:
        raise SystemExit(1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", default="all",
                        choices=["assets", "discovery", "validation", "stage2",
                                 "fidelity", "all"])
    parser.add_argument("--split", default="D0", choices=list(C.SPLITS))
    args = parser.parse_args()
    run(args.scope, args.split)


if __name__ == "__main__":
    main()
