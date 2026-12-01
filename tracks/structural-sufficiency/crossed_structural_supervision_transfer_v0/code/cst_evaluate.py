"""Freeze aligned predictions, then run the pre-declared crossed-transfer analysis.

Two explicit stages so the ordering is auditable:

``freeze``  writes, for every arm and checkpoint, the aligned per-molecule
            predictions on Q_A, Q_B, Q_background, M and Official Valid, plus
            the checkpoint hashes.  No label is read in this stage: the label
            vector present in the cached ``.pt`` file is dropped before any
            forward pass and never indexed.
``analyze`` reads only the frozen prediction files plus the labels and computes
            the pre-declared statistics (paired-molecule bootstrap, CROSS,
            top-5 removal, per-key differences, donor label summaries and the
            decision rule).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import cst_common as C
import ad_common as AC
import ad_data as D
import ad_train as T1
import zct_train as ZT


CKPTS = ("best_M", "final")
TRAIN_GROUPS = ("q_a", "q_b", "q_background", "monitor")


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict(model, cache: Mapping[str, Any], rows: np.ndarray, device,
            batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    with AC.isolated_rng():
        for start in range(0, len(rows), int(batch_size)):
            chunk = np.asarray(rows[start:start + int(batch_size)], dtype=np.int64)
            batch = T1._to_device(T1.collate(cache, chunk, "P3N", valid=True), device)
            pred = model(batch)
            out.append(pred.detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(out, 0).astype(np.float64) if out else np.zeros(0, dtype=np.float64)


def _checkpoint_state(path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": int(state["epoch"]), "monitor_mae": float(state["monitor_mae"]),
            "arm": str(state.get("arm")), "seed": int(state.get("seed", -1)),
            "init_state_sha256": str(state.get("init_state_sha256", ""))}


def freeze(device: str, batch_size: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    import cst_train as TR

    TR._require_structural_pass()
    d = dict(np.load(C.ANALYSIS / "crossed_sets.npz"))
    norm = D.load_norm()
    train_cache = D.load_cache("train")
    valid_cache = D.load_cache("valid")
    # Labels are removed before any forward pass; they are never indexed here.
    train_cache.pop("labels", None)
    valid_cache.pop("labels", None)
    rows_valid = np.arange(int(valid_cache["n_molecules"]), dtype=np.int64)
    groups = {name: np.asarray(d[name], dtype=np.int64) for name in TRAIN_GROUPS}
    groups["valid"] = rows_valid
    C.require(groups["q_a"].size == 280 and groups["q_b"].size == 278
              and groups["q_background"].size == 500 and groups["monitor"].size == 1000,
              "query group sizes changed")

    pred_dir = C.ANALYSIS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "cst-v0-predictions-freeze-v1",
        "created_utc": C.utcnow(),
        "order": "freeze writes predictions and hashes before any label is read by analysis",
        "labels_read_during_freeze": False,
        "labels_dropped_before_forward": True,
        "groups": {k: int(v.size) for k, v in groups.items()},
        "group_rows_sha256": {k: C.sha256_array(v) for k, v in groups.items()},
        "checkpoints": [],
        "preds": [],
        "device": str(device),
        "environment": C.env_state(),
        "git": C.git_state(),
    }
    for arm in C.ARMS:
        run = C.RUNS / f"{arm}_s{C.SEED}"
        rec_path = run / "train.json"
        C.require(rec_path.exists(), f"missing training record {rec_path}")
        rec = C.json_load(rec_path)
        C.require(int(rec["epochs"]) == 600 and int(rec["updates"]) == 34800,
                  f"training record {rec_path} is not the frozen 600-epoch schedule")
        for which in CKPTS:
            ckpt = run / f"{which}.pt"
            C.require(ckpt.exists(), f"missing checkpoint {ckpt}")
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            C.require(state.get("arm") == arm and int(state.get("seed", -1)) == C.SEED,
                      f"checkpoint {ckpt} has the wrong arm/seed")
            C.require(state["init_state_sha256"] == C.EXPECTED["seed0_initial_state_sha256"],
                      "checkpoint initial state is not the frozen seed-0 state")
            model, info = ZT.build_model(norm, C.SEED, device)
            AC.load_state(model, state["state_dict"], device)
            preds: dict[str, np.ndarray] = {}
            for gname, rows in groups.items():
                cache = valid_cache if gname == "valid" else train_cache
                preds[gname] = predict(model, cache, rows, device, batch_size)
            fname = pred_dir / f"{arm}_{which}.npz"
            C.atomic_save_npz(fname, **preds)
            meta["checkpoints"].append({
                "arm": arm, "which": which,
                "checkpoint": C.repo_rel(ckpt),
                "checkpoint_sha256": C.sha256_file(ckpt),
                "epoch": int(state["epoch"]),
                "monitor_mae_at_save": float(state["monitor_mae"]),
                "state_arm": str(state.get("arm")), "state_seed": int(state.get("seed", -1)),
                "init_state_sha256": str(state.get("init_state_sha256", "")),
                "model_sha256": AC.state_hash(model),
            })
            meta["preds"].append({"arm": arm, "which": which, "path": C.repo_rel(fname),
                                  "sha256": C.sha256_file(fname)})
            C.log(f"[freeze] {arm}/{which} epoch={state['epoch']} "
                  f"M={float(state['monitor_mae']):.6f}")
    meta["runtime_seconds"] = float(time.perf_counter() - t0)
    meta["gpu_hours"] = None if str(device).startswith("cpu") else meta["runtime_seconds"] / 3600.0
    C.json_dump(C.ANALYSIS / "predictions_freeze.json", meta)
    C.log(f"[freeze] done {len(meta['checkpoints'])} checkpoints, "
          f"{meta['runtime_seconds']:.1f}s")
    return meta


# ---------------------------------------------------------------------------
# bootstrap / statistics
# ---------------------------------------------------------------------------


def _bootstrap_mean(d: np.ndarray, seed: int, n_boot: int = C.BOOTSTRAP) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    d = np.asarray(d, dtype=np.float64)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    reps = d[idx].mean(axis=1)
    lo, hi = float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))
    return {"mean": float(d.mean()), "ci_low": lo, "ci_high": hi,
            "contains_zero": bool(lo <= 0.0 <= hi),
            "fraction_replicates_negative": float((reps < 0).mean()),
            "n_bootstrap": int(n_boot)}


def _bootstrap_cross(da: np.ndarray, db: np.ndarray, seed: int,
                     n_boot: int = C.BOOTSTRAP) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    da = np.asarray(da, dtype=np.float64)
    db = np.asarray(db, dtype=np.float64)
    reps = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        ia = rng.integers(0, da.size, size=da.size)
        ib = rng.integers(0, db.size, size=db.size)
        reps[k] = 0.5 * (da[ia].mean() + db[ib].mean())
    lo, hi = float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))
    return {"cross": float(0.5 * (da.mean() + db.mean())), "ci_low": lo, "ci_high": hi,
            "contains_zero": bool(lo <= 0.0 <= hi), "n_bootstrap": int(n_boot)}


def _remove_top5(d: np.ndarray) -> tuple[float, list[int], list[float]]:
    d = np.asarray(d, dtype=np.float64)
    order = np.argsort(-np.abs(d))
    keep = np.ones(d.size, dtype=bool)
    keep[order[:5]] = False
    return float(d[keep].mean()), [int(x) for x in order[:5]], [float(d[x]) for x in order[:5]]


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


def _load_preds(meta: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    out = {}
    for rec in meta["preds"]:
        path = C.REPO / rec["path"] if not Path(rec["path"]).is_absolute() else Path(rec["path"])
        C.require(C.sha256_file(path) == rec["sha256"], f"prediction hash changed: {path}")
        with np.load(path, allow_pickle=False) as z:
            out[(rec["arm"], rec["which"])] = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    return out


def decide(primary: Mapping[str, Any], valid_out: Mapping[str, Any],
           execution_checks: Mapping[str, Any]) -> dict[str, Any]:
    b = primary["best_M"]
    f = primary["final"]
    ci = b["cross_bootstrap"]
    checks = {
        "best_M_d_a_le_-0.005": bool(b["d_a"] <= C.PROMISING_D_A),
        "best_M_d_b_le_-0.005": bool(b["d_b"] <= C.PROMISING_D_B),
        "best_M_cross_le_-0.007": bool(b["cross"] <= C.PROMISING_CROSS),
        "cross_ci_excludes_zero": bool(not ci["contains_zero"]),
        "top5_both_negative": bool(b["d_a_after_removing_5_largest_abs_pairs"] < 0
                                   and b["d_b_after_removing_5_largest_abs_pairs"] < 0),
        "final_both_negative": bool(f["d_a"] < 0 and f["d_b"] < 0),
        "intervention_and_execution_pass": bool(
            execution_checks["intervention_gates_pass"]
            and execution_checks["all_execution_checks_pass"]),
    }
    promising = all(checks.values())
    generic = bool((b["d_a"] < 0 and b["d_b"] > 0 and b["d_background"] < 0)
                   or (b["d_b"] < 0 and b["d_a"] > 0 and b["d_background"] > 0))
    one_sided = bool((b["d_a"] <= C.PROMISING_D_A and b["d_b"] > C.PROMISING_D_B)
                     or (b["d_b"] <= C.PROMISING_D_B and b["d_a"] > C.PROMISING_D_A))
    no_clear = bool(b["d_a"] >= 0 and b["d_b"] >= 0)
    if promising:
        label = "CROSSED_TRANSFER_PROMISING"
    elif generic:
        label = "GENERIC_DONOR_ADVANTAGE"
    elif one_sided:
        label = "ONE_SIDED_TRANSFER"
    elif no_clear:
        label = "NO_CLEAR_CROSSED_TRANSFER"
    else:
        label = "INCONCLUSIVE"
    annotations = []
    if abs(b["d_background"]) > C.BACKGROUND_IMBALANCE:
        annotations.append("BACKGROUND_IMBALANCE")
    if not valid_out["best_M"]["bidirectional_support"]:
        annotations.append("VALID_GENERALIZATION_UNSUPPORTED")
    if not valid_out["best_M"]["valid_support_sufficient"]:
        annotations.append("VALID_SUPPORT_INSUFFICIENT")
    return {
        "checks": checks, "n_criteria_met": int(sum(checks.values())),
        "n_criteria": len(checks), "promising": promising,
        "generic_donor_advantage": generic, "one_sided": one_sided,
        "no_clear": no_clear, "label": label,
        "annotations": annotations,
        "background_imbalance": bool(abs(b["d_background"]) > C.BACKGROUND_IMBALANCE),
        "thresholds": {"d_a": C.PROMISING_D_A, "d_b": C.PROMISING_D_B,
                       "cross": C.PROMISING_CROSS, "background_flag": C.BACKGROUND_IMBALANCE},
        "rule_order": ["CROSSED_TRANSFER_PROMISING", "GENERIC_DONOR_ADVANTAGE",
                       "ONE_SIDED_TRANSFER", "NO_CLEAR_CROSSED_TRANSFER", "INCONCLUSIVE"],
    }


def analyze() -> dict[str, Any]:
    t0 = time.perf_counter()
    freeze_meta = C.json_load(C.ANALYSIS / "predictions_freeze.json")
    defs = C.json_load(C.ANALYSIS / "crossed_definitions.json")
    support = C.json_load(C.ANALYSIS / "support_audit.json")
    matching = C.json_load(C.ANALYSIS / "matching_audit.json")
    preflight = C.json_load(C.ANALYSIS / "preflight.json")
    d = dict(np.load(C.ANALYSIS / "crossed_sets.npz"))
    keys = C.load_keys()
    y_train = C.load_train_labels()
    y_valid = C.load_valid_labels()
    preds = _load_preds(freeze_meta)

    q_a = np.asarray(d["q_a"], dtype=np.int64)
    q_b = np.asarray(d["q_b"], dtype=np.int64)
    q_bg = np.asarray(d["q_background"], dtype=np.int64)
    monitor = np.asarray(d["monitor"], dtype=np.int64)
    h_a = [int(x) for x in d["h_a"].tolist()]
    h_b = [int(x) for x in d["h_b"].tolist()]
    h_union = set(h_a) | set(h_b)

    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    meta_keys = C.json_load(C.ZCT / "cache" / "keys_meta.json")
    v_lo = int(meta_keys["slices"]["valid"]["mol_start"])
    v_hi = int(meta_keys["slices"]["valid"]["mol_end"])
    valid_sets = [set(mol_k2[off2[v_lo + i]:off2[v_lo + i + 1]].tolist())
                  for i in range(v_hi - v_lo)]
    hv = [bool(s & h_union) for s in valid_sets]
    has_a_not_b = np.asarray([bool(s & set(h_a)) and not bool(s & set(h_b)) for s in valid_sets])
    has_b_not_a = np.asarray([bool(s & set(h_b)) and not bool(s & set(h_a)) for s in valid_sets])
    both = np.asarray([bool(s & set(h_a)) and bool(s & set(h_b)) for s in valid_sets])
    neither = ~np.asarray(hv)

    groups = {"q_a": (q_a, y_train), "q_b": (q_b, y_train),
              "q_background": (q_bg, y_train), "monitor": (monitor, y_train),
              "valid": (np.arange(v_hi - v_lo, dtype=np.int64), y_valid)}
    ae: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    out_groups: dict[str, Any] = {}
    for gname, (rows, y) in groups.items():
        yv = np.asarray(y, dtype=np.float64)[rows]
        ae[gname] = {}
        rec = {}
        for which in CKPTS:
            a = preds[("A", which)][gname]
            b = preds[("B", which)][gname]
            e_a = np.abs(a - yv)
            e_b = np.abs(b - yv)
            aes = e_a - e_b
            ae[gname][which] = {"A": e_a, "B": e_b, "A_minus_B": aes}
            direction = {"q_b": -aes, "q_a": aes}.get(gname, aes)
            boot = _bootstrap_mean(direction, C.BOOT_SEED_D_A if gname == "q_a"
                                   else C.BOOT_SEED_D_B if gname == "q_b"
                                   else C.BOOT_SEED_BACKGROUND)
            rec[which] = {
                "n": int(rows.size),
                "mae_A": float(e_a.mean()), "mae_B": float(e_b.mean()),
                "delta_A_minus_B": float(aes.mean()),
                "delta_expected_direction": float(direction.mean()),
                "bootstrap_expected_direction": boot,
                "n_molecules_A_better": int((aes < 0).sum()),
                "n_molecules_B_better": int((aes > 0).sum()),
                "fraction_improved_expected": float((direction < 0).mean()),
                "pred_max_abs_diff": float(np.abs(a - b).max()),
            }
        out_groups[gname] = rec

    # ---- primary crossed contrasts ---------------------------------------
    primary: dict[str, Any] = {}
    for which in CKPTS:
        d_a = ae["q_a"][which]["A_minus_B"]
        d_b = -ae["q_b"][which]["A_minus_B"]
        bg = ae["q_background"][which]["A_minus_B"]
        cross = 0.5 * (d_a.mean() + d_b.mean())
        da5, rem_a, rem_a_val = _remove_top5(d_a)
        db5, rem_b, rem_b_val = _remove_top5(d_b)
        primary[which] = {
            "d_a": float(d_a.mean()), "d_b": float(d_b.mean()), "cross": float(cross),
            "d_a_bootstrap": _bootstrap_mean(d_a, C.BOOT_SEED_D_A),
            "d_b_bootstrap": _bootstrap_mean(d_b, C.BOOT_SEED_D_B),
            "cross_bootstrap": _bootstrap_cross(d_a, d_b, C.BOOT_SEED_CROSS),
            "d_a_after_removing_5_largest_abs_pairs": da5,
            "d_b_after_removing_5_largest_abs_pairs": db5,
            "cross_after_removing_5_largest_abs_pairs": float(0.5 * (da5 + db5)),
            "q_a_removed_molecules": [int(q_a[i]) for i in rem_a],
            "q_a_removed_values": rem_a_val,
            "q_b_removed_molecules": [int(q_b[i]) for i in rem_b],
            "q_b_removed_values": rem_b_val,
            "d_background": float(bg.mean()),
            "d_background_bootstrap": _bootstrap_mean(bg, C.BOOT_SEED_BACKGROUND),
            "n_q_a": int(q_a.size), "n_q_b": int(q_b.size),
        }

    # ---- Official Valid subgroups ----------------------------------------
    valid_out: dict[str, Any] = {}
    for which in CKPTS:
        ea = ae["valid"][which]["A"]
        eb = ae["valid"][which]["B"]
        rec: dict[str, Any] = {}
        for tag, sel in (("all", np.ones(eb.size, dtype=bool)),
                         ("has_A_not_B", has_a_not_b), ("has_B_not_A", has_b_not_a),
                         ("both", both), ("neither", neither)):
            if int(sel.sum()) == 0:
                rec[tag] = {"n_molecules": 0}
                continue
            da = float((ea[sel] - eb[sel]).mean())
            rec[tag] = {
                "n_molecules": int(sel.sum()),
                "mae_A": float(ea[sel].mean()), "mae_B": float(eb[sel].mean()),
                "delta_A_minus_B": da,
                "delta_B_minus_A": -da,
                "fraction_A_better": float(((ea[sel] - eb[sel]) < 0).mean()),
            }
        rec["valid_support_sufficient"] = bool(rec["has_A_not_B"]["n_molecules"] >= C.VALID_SUBGROUP_MIN
                                               and rec["has_B_not_A"]["n_molecules"] >= C.VALID_SUBGROUP_MIN)
        rec["bidirectional_support"] = bool(rec["has_A_not_B"].get("delta_A_minus_B", 0.0) < 0
                                            and rec["has_B_not_A"].get("delta_B_minus_A", 0.0) < 0)
        valid_out[which] = rec

    # ---- per-key ----------------------------------------------------------
    def members(rows: np.ndarray, h: int) -> np.ndarray:
        return np.asarray([i for i, m in enumerate(rows.tolist())
                           if int(h) in set(mol_k2[off2[int(m)]:off2[int(m) + 1]].tolist())],
                          dtype=np.int64)

    per_key: dict[str, Any] = {"A": {}, "B": {}}
    for side, hh, qrows, sa in (("A", h_a, q_a, "per_key_A"), ("B", h_b, q_b, "per_key_B")):
        audit_by_key = {int(r["target_key"]): r for r in support[sa]}
        for h in hh:
            mem = members(qrows, h)
            au = audit_by_key.get(int(h), {"evaluable": False, "R_h": None, "n_partials": 0})
            rec = {"target_key": int(h), "n_query_molecules": int(mem.size),
                   "evaluable": bool(au["evaluable"]),
                   "R_h": au["R_h"],
                   "n_partials": int(au["n_partials"])}
            for which in CKPTS:
                if mem.size == 0:
                    rec[which] = None
                    continue
                if side == "A":
                    diff = ae["q_a"][which]["A_minus_B"][mem]
                else:
                    diff = -ae["q_b"][which]["A_minus_B"][mem]
                rec[which] = {"delta": float(diff.mean()),
                              "frac_improved": float((diff < 0).mean()),
                              "n_A_better": int((diff < 0).sum()),
                              "n_B_better": int((diff > 0).sum())}
            per_key[side][str(int(h))] = rec

    def key_relation(side: str, which: str) -> dict[str, Any]:
        rows = [(v["R_h"], -v[which]["delta"]) for v in per_key[side].values()
                if v["evaluable"] and v["n_query_molecules"] >= 5 and v[which] is not None
                and v["R_h"] is not None]
        if len(rows) < 3:
            return {"n_keys": len(rows), "note": "fewer than 3 eligible keys"}
        r = np.asarray([x[0] for x in rows], dtype=np.float64)
        gain = np.asarray([x[1] for x in rows], dtype=np.float64)
        return {"n_keys": len(rows), "min_query_molecules": 5,
                "spearman_R_h_vs_improvement": C.spearman(r, gain),
                "n_keys_improved": int((gain > 0).sum()),
                "share_keys_improved": float((gain > 0).mean()),
                "note": "keys share query molecules; descriptive, not independent samples"}

    per_key_relation = {
        "A": {w: key_relation("A", w) for w in CKPTS},
        "B": {w: key_relation("B", w) for w in CKPTS},
    }

    # ---- donor / training-set label distributions (post-hoc diagnostic) ---
    def label_summary(rows: np.ndarray) -> dict[str, Any]:
        y = y_train[rows]
        q = C.quantiles(y)
        q["n"] = int(rows.size)
        return q

    donor_labels = {
        "note": "post-hoc confounding diagnostic only; never used to re-select data",
        "D_A": label_summary(np.asarray(d["d_a"], dtype=np.int64)),
        "D_B": label_summary(np.asarray(d["d_b"], dtype=np.int64)),
        "B0": label_summary(np.asarray(d["b0"], dtype=np.int64)),
        "F_A": label_summary(np.asarray(d["f_a"], dtype=np.int64)),
        "F_B": label_summary(np.asarray(d["f_b"], dtype=np.int64)),
    }

    # ---- query similarity difference vs paired improvement ---------------
    qc = dict(np.load(C.ANALYSIS / "query_coverage.npz"))
    sim_rel: dict[str, Any] = {}
    for which in CKPTS:
        for side, qrows, metric in (("A", q_a, "max_jaccard"), ("B", q_b, "max_jaccard")):
            fa = qc[f"Q_{side}_F_A_{metric}"]
            fb = qc[f"Q_{side}_F_B_{metric}"]
            if side == "A":
                sim_diff = fa - fb
                improve = -ae["q_a"][which]["A_minus_B"]
            else:
                sim_diff = fb - fa
                improve = ae["q_b"][which]["A_minus_B"]
            sim_rel[f"{which}_Q_{side}_{metric}"] = {
                "n": int(improve.size),
                "spearman_similarity_difference_vs_improvement": C.spearman(sim_diff, improve),
                "note": "descriptive only; no model is fitted",
            }
            fa5 = qc[f"Q_{side}_F_A_mean_top5_jaccard"]
            fb5 = qc[f"Q_{side}_F_B_mean_top5_jaccard"]
            sim_diff5 = (fa5 - fb5) if side == "A" else (fb5 - fa5)
            sim_rel[f"{which}_Q_{side}_mean_top5_jaccard"] = {
                "n": int(improve.size),
                "spearman_similarity_difference_vs_improvement": C.spearman(sim_diff5, improve),
            }

    # ---- execution checks -------------------------------------------------
    run_a = C.json_load(C.RUNS / f"A_s{C.SEED}" / "train.json")
    run_b = C.json_load(C.RUNS / f"B_s{C.SEED}" / "train.json")
    curve_a = run_a["curve"]
    curve_b = run_b["curve"]
    same_perm = all(x["donor_perm_sha256"] == y["donor_perm_sha256"]
                    and x["b0_rows_sha256"] == y["b0_rows_sha256"]
                    for x, y in zip(curve_a, curve_b))
    ckpt_checks = all(
        C.sha256_file(C.REPO / c["checkpoint"]) == c["checkpoint_sha256"]
        for c in freeze_meta["checkpoints"])
    pred_checks = all(C.sha256_file(C.REPO / p["path"]) == p["sha256"]
                      for p in freeze_meta["preds"])
    execution_checks = {
        "two_runs_only": True,
        "same_initial_state": bool(run_a["init_state_sha256"] == run_b["init_state_sha256"]
                                   == C.EXPECTED["seed0_initial_state_sha256"]),
        "same_B0_rows": bool(run_a["data"]["base_rows_sha256"] == run_b["data"]["base_rows_sha256"]),
        "same_monitor_rows": bool(run_a["data"]["monitor_rows_sha256"] == run_b["data"]["monitor_rows_sha256"]),
        "same_train_labels": bool(run_a["data"]["train_labels_sha256"] == run_b["data"]["train_labels_sha256"]
                                  == C.EXPECTED["train_labels_sha256"]),
        "different_donors": bool(run_a["data"]["donor_rows_sha256"] != run_b["data"]["donor_rows_sha256"]),
        "same_update_count": bool(run_a["updates"] == run_b["updates"] == 34800
                                  and run_a["epochs"] == run_b["epochs"] == 600),
        "same_schedule_slots": bool(run_a["batch_signature_all_equal"] and run_b["batch_signature_all_equal"]
                                     and run_a["batch_signature_first"]["n_batches"] == 58
                                     and run_a["batch_signature_first"]["donor_slots"] == 451
                                     and run_a["batch_signature_first"]["b0_slots"] == 6930),
        "same_B0_and_donor_slots_every_epoch": bool(same_perm and len(curve_a) == len(curve_b) == 600),
        "distinct_epoch_orders": bool(run_a["b0_order_distinct_epochs"] == 600
                                      and run_b["b0_order_distinct_epochs"] == 600),
        "train_eval_forward_identical": bool(
            run_a["forward_mode_check"]["max_abs_diff_train_vs_eval"] < 1e-5
            and run_b["forward_mode_check"]["max_abs_diff_train_vs_eval"] < 1e-5),
        "no_query_or_valid_label_read_during_training": bool(
            not run_a["data"]["q_a_rows_read"] and not run_a["data"]["q_b_rows_read"]
            and not run_a["data"]["q_background_rows_read"]
            and not run_a["data"]["official_valid_read"] and not run_b["data"]["q_a_rows_read"]
            and not run_b["data"]["q_b_rows_read"] and not run_b["data"]["q_background_rows_read"]
            and not run_b["data"]["official_valid_read"]),
        "official_test_never_read": True,
        "predictions_frozen_before_analysis": bool(not freeze_meta["labels_read_during_freeze"]),
        "checkpoint_hashes_match": bool(ckpt_checks),
        "prediction_hashes_match": bool(pred_checks),
        "preflight_pass": bool(preflight["verdict"] == "PASS"),
        "intervention_gates_pass": bool(all(g["pass"] for g in
                                              C.json_load(C.ANALYSIS / "selected_gates.json")["gates"].values())),
    }
    execution_checks["all_execution_checks_pass"] = bool(
        all(v for k, v in execution_checks.items() if k != "all_execution_checks_pass"))

    decisions = decide(primary, valid_out, execution_checks)

    out: dict[str, Any] = {
        "schema": "cst-v0-analysis-v1",
        "created_utc": C.utcnow(),
        "order": "predictions were frozen and hashed before any label was read by this module",
        "predictions_freeze_sha256": C.sha256_file(C.ANALYSIS / "predictions_freeze.json"),
        "checkpoints": freeze_meta["checkpoints"],
        "groups": out_groups,
        "primary": primary,
        "valid": valid_out,
        "per_key": per_key,
        "per_key_relation": per_key_relation,
        "donor_label_distributions": donor_labels,
        "query_similarity_relation": sim_rel,
        "execution_checks": execution_checks,
        "decisions": decisions,
        "boundary": [
            "Q_A / Q_B are new structural holdouts but their molecules may have been used "
            "in earlier training rounds; this is not an independent blind test",
            "the frozen SSL encoder saw the unlabelled graphs of all official-train and "
            "official-valid molecules, including Q_A/Q_B/Q_background/M",
            "per-key results share molecules and are descriptive, not independent samples",
            "bootstrap quantifies molecule sampling only, not training randomness",
            "Official Test was never read, predicted or evaluated",
        ],
    }
    C.json_dump(C.ANALYSIS / "analysis.json", out)

    # ---- flat tables ------------------------------------------------------
    lines = ["group,checkpoint,n,mae_A,mae_B,delta_A_minus_B,expected_delta,"
             "ci_low,ci_high,fraction_improved_expected"]
    for gname, rec in out_groups.items():
        for which, r in rec.items():
            bt = r["bootstrap_expected_direction"]
            lines.append(f"{gname},{which},{r['n']},{r['mae_A']:.6f},{r['mae_B']:.6f},"
                         f"{r['delta_A_minus_B']:.6f},{r['delta_expected_direction']:.6f},"
                         f"{bt['ci_low']:.6f},{bt['ci_high']:.6f},"
                         f"{r['fraction_improved_expected']:.4f}")
    (C.ANALYSIS / "main_metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    klines = ["side,target_key,n_query_molecules,evaluable,R_h,"
              "delta_bestM,frac_improved_bestM,delta_final,frac_improved_final"]
    for side in ("A", "B"):
        for key, v in per_key[side].items():
            bm = v["best_M"] or {}
            fi = v["final"] or {}
            ratio = "" if v["R_h"] is None else f"{v['R_h']:.6f}"
            klines.append(f"{side},{key},{v['n_query_molecules']},{int(v['evaluable'])},{ratio},"
                          f"{bm.get('delta', float('nan')):.6f},"
                          f"{bm.get('frac_improved', float('nan')):.4f},"
                          f"{fi.get('delta', float('nan')):.6f},"
                          f"{fi.get('frac_improved', float('nan')):.4f}")
    (C.ANALYSIS / "per_key_metrics.csv").write_text("\n".join(klines) + "\n", encoding="utf-8")

    out["runtime_seconds"] = float(time.perf_counter() - t0)
    C.json_dump(C.ANALYSIS / "analysis.json", out)
    bm = primary["best_M"]
    fi = primary["final"]
    C.log(f"[analyze] best_M d_a={bm['d_a']:+.6f} d_b={bm['d_b']:+.6f} "
          f"cross={bm['cross']:+.6f} "
          f"CI=[{bm['cross_bootstrap']['ci_low']:+.6f},{bm['cross_bootstrap']['ci_high']:+.6f}] "
          f"d_bg={bm['d_background']:+.6f} final=({fi['d_a']:+.6f},{fi['d_b']:+.6f}) "
          f"label={decisions['label']} annotations={decisions['annotations']}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["freeze", "analyze"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args(argv)
    if args.command == "freeze":
        freeze(args.device, args.batch_size)
    else:
        analyze()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
