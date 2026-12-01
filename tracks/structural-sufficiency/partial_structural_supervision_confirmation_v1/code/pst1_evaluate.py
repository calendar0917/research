"""Freeze seed-1 predictions, then run the pre-declared analysis.

The implementation is a seed-parameterised copy of the v0 evaluator.  Only the
run-directory / prediction-file naming, the checkpoint seed assertion and the
added confirmation labels differ; every formula, group, bootstrap RNG and
top-5 rule is unchanged.

``freeze``  writes the aligned per-molecule predictions for both arms and both
            checkpoints plus checkpoint identities.  No label is read.
``analyze`` reads only the frozen prediction files, the frozen label vectors and
            the preflight/train records.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import pst1_common as C  # noqa: E402
import ad_common as AC  # noqa: E402
import ad_data as D  # noqa: E402
import ad_train as T1  # noqa: E402
import pst_support as SP  # noqa: E402,F401
import zct_keys as K  # noqa: E402
import zct_support as ZS  # noqa: E402
import zct_train as ZT  # noqa: E402

ARMS = ("PART", "CONTROL")
CKPTS = ("best_M", "final")
GROUPS = ("q_target", "q_background", "monitor", "valid")
BOOTSTRAP = 2000
BOOT_SEED = 0

#: Confirmation thresholds fixed by the round protocol (not significance tests).
LIMITED_DELTA_TARGET = -0.005
LIMITED_DID = -0.005


def _groups() -> dict[str, np.ndarray]:
    sup, _ = ZS.load_support()
    return {
        "q_target": np.asarray(sup["q_target"], dtype=np.int64),
        "q_background": np.asarray(sup["q_background"], dtype=np.int64),
        "monitor": np.asarray(sup["monitor"], dtype=np.int64),
        "valid": None,  # filled in freeze from the valid cache
    }


def prediction_name(arm: str, seed: int, which: str) -> str:
    return f"{arm}_s{int(seed)}_{which}.npz"


def freeze(device: str, seed: int, batch_size: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    norm = D.load_norm()
    train = D.load_cache("train")
    valid = D.load_cache("valid")
    rows_valid = np.arange(int(valid["n_molecules"]), dtype=np.int64)
    groups = _groups()
    groups["valid"] = rows_valid
    meta = {"schema": "pst-v1-predictions-freeze-v1", "created_utc": C.utcnow(),
            "seed": int(seed),
            "groups": {k: int(v.size) for k, v in groups.items()},
            "checkpoints": [], "preds": []}
    pred_dir = C.ANALYSIS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        run = C.RUNS / f"{arm}_s{int(seed)}"
        for which in CKPTS:
            ckpt = run / f"{which}.pt"
            C.require(ckpt.exists(), f"missing checkpoint {ckpt}")
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            C.require(int(state["seed"]) == int(seed),
                      f"{ckpt} is not a seed-{seed} checkpoint (has {state.get('seed')})")
            C.require(str(state["arm"]) == arm, f"{ckpt} arm mismatch: {state.get('arm')}")
            model, info = ZT.build_model(norm, int(seed), device)
            AC.load_state(model, state["state_dict"], device)
            preds: dict[str, np.ndarray] = {}
            for gname, rows in groups.items():
                cache = valid if gname == "valid" else train
                pred, mae = T1.evaluate(model, cache, rows, candidate="P3N", device=device,
                                        batch_size=batch_size)
                preds[gname] = np.asarray(pred, dtype=np.float64).reshape(-1)
            fname = pred_dir / prediction_name(arm, seed, which)
            C.atomic_save_npz(fname, **preds)
            meta["checkpoints"].append({
                "arm": arm, "which": which, "seed": int(seed),
                "checkpoint": C.repo_rel(ckpt),
                "checkpoint_sha256": C.sha256_file(ckpt),
                "epoch": int(state["epoch"]),
                "state_seed": int(state["seed"]),
                "state_arm": str(state["arm"]),
                "updates": int(state.get("updates", -1)),
                "monitor_mae_at_save": float(state["monitor_mae"]),
                "init_state_sha256": str(state.get("init_state_sha256", "")),
                "model_sha256": PC_sha(model),
                "ssl_sha256": info["sha256"],
            })
            meta["preds"].append({"arm": arm, "which": which, "seed": int(seed),
                                  "path": C.repo_rel(fname),
                                  "sha256": C.sha256_file(fname)})
            C.log(f"[freeze] {arm}/s{seed}/{which} epoch={state['epoch']} "
                  f"M={meta['checkpoints'][-1]['monitor_mae_at_save']:.6f}")
    meta["runtime_seconds"] = float(time.perf_counter() - t0)
    meta["git"] = C.git_state()
    C.json_dump(C.ANALYSIS / "predictions_freeze.json", meta)
    C.log(f"[freeze] done {len(meta['checkpoints'])} checkpoints, {meta['runtime_seconds']:.1f}s")
    return meta


def PC_sha(model) -> str:
    return C.sha256_array(np.concatenate([p.detach().cpu().numpy().ravel()
                                         for p in model.parameters()]))


# ---------------------------------------------------------------------------
# statistics (identical to v0)
# ---------------------------------------------------------------------------


def _bootstrap_delta(ae_a: np.ndarray, ae_b: np.ndarray, n_boot: int = BOOTSTRAP,
                     seed: int = BOOT_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d = np.asarray(ae_a, dtype=np.float64) - np.asarray(ae_b, dtype=np.float64)
    n = d.size
    idx = rng.integers(0, n, size=(n_boot, n))
    reps = d[idx].mean(axis=1)
    return {
        "n_molecules": int(n),
        "mean_delta": float(d.mean()),
        "median_delta": float(np.median(d)),
        "ci_low": float(np.quantile(reps, 0.025)),
        "ci_high": float(np.quantile(reps, 0.975)),
        "contains_zero": bool(np.quantile(reps, 0.025) <= 0.0 <= np.quantile(reps, 0.975)),
        "fraction_replicates_negative": float((reps < 0).mean()),
        "n_bootstrap": int(n_boot),
    }


def _bootstrap_did(dt: np.ndarray, db: np.ndarray, n_boot: int = BOOTSTRAP,
                   seed: int = BOOT_SEED + 1) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        it = rng.integers(0, dt.size, size=dt.size)
        ib = rng.integers(0, db.size, size=db.size)
        reps[k] = dt[it].mean() - db[ib].mean()
    val = float(dt.mean() - db.mean())
    return {
        "did": val,
        "ci_low": float(np.quantile(reps, 0.025)),
        "ci_high": float(np.quantile(reps, 0.975)),
        "contains_zero": bool(np.quantile(reps, 0.025) <= 0.0 <= np.quantile(reps, 0.975)),
        "n_bootstrap": int(n_boot),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt(float((ra * ra).sum()) * float((rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


# ---------------------------------------------------------------------------
# pre-declared confirmation classification
# ---------------------------------------------------------------------------


def classify_v1(*, delta_target: float, delta_background: float, did: float,
                delta_target_top5_removed: float, final_delta_target: float,
                final_did: float, execution_ok: bool) -> dict[str, Any]:
    """The ordered A/B/C/D rule fixed in PROTOCOL §3.2."""
    a_conditions = {
        "best_delta_target_le_-0.005": bool(delta_target <= LIMITED_DELTA_TARGET),
        "best_did_le_-0.005": bool(did <= LIMITED_DID),
        "top5_removed_delta_target_negative": bool(delta_target_top5_removed < 0),
        "final_delta_target_negative": bool(final_delta_target < 0),
        "final_did_negative": bool(final_did < 0),
        "execution_checks_pass": bool(execution_ok),
    }
    replicated = all(a_conditions.values())
    generic = bool(not replicated and delta_target < 0 and delta_background < 0
                   and did >= LIMITED_DID)
    not_replicated = bool(not replicated and not generic
                          and (delta_target >= 0 or did >= 0)
                          and not (final_delta_target < 0 and final_did < 0))
    inconclusive = bool(not replicated and not generic and not not_replicated)
    label = ("PARTIAL_TRANSFER_REPLICATED" if replicated
             else "GENERIC_DATA_SELECTION_SIGNAL" if generic
             else "PARTIAL_TRANSFER_NOT_REPLICATED" if not_replicated
             else "INCONCLUSIVE")
    return {
        "label": label,
        "replicated_conditions": a_conditions,
        "generic_conditions": {
            "best_delta_target_negative": bool(delta_target < 0),
            "best_delta_background_negative": bool(delta_background < 0),
            "best_did_ge_-0.005": bool(did >= LIMITED_DID),
        },
        "not_replicated_conditions": {
            "target_or_specificity_reversed": bool(delta_target >= 0 or did >= 0),
            "no_consistent_final_support": bool(not (final_delta_target < 0 and final_did < 0)),
        },
        "inconclusive": inconclusive,
        "thresholds": {"delta_target": LIMITED_DELTA_TARGET, "did": LIMITED_DID},
    }


def valid_annotation(label: str, valid_all_delta: float) -> list[str]:
    tags: list[str] = []
    if label == "PARTIAL_TRANSFER_REPLICATED" and valid_all_delta > 0:
        tags.append("VALID_GENERALIZATION_UNSUPPORTED")
    return tags


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


def execution_checks(seed: int) -> dict[str, Any]:
    pre = C.json_load(C.ANALYSIS / "preflight.json") if (C.ANALYSIS / "preflight.json").exists() else None
    runs = {}
    for arm in ARMS:
        p = C.RUNS / f"{arm}_s{int(seed)}" / "train.json"
        runs[arm] = C.json_load(p) if p.exists() else None
    checks: dict[str, Any] = {"preflight_pass": bool(pre is not None and pre.get("verdict") == "PASS")}
    if all(r is not None for r in runs.values()):
        p, c = runs["PART"], runs["CONTROL"]
        checks.update({
            "same_initial_state": p["init_state_sha256"] == c["init_state_sha256"],
            "seed_initial_state_expected": (p["init_state_sha256"] == c["init_state_sha256"]
                                            == C.EXPECTED_INIT_S1),
            "seed_initial_state_differs_from_seed0": p["init_state_sha256"] != C.EXPECTED_INIT_S0,
            "same_update_count": p["updates"] == c["updates"] == 33600,
            "same_batch_shape_signature": (
                p["batch_signature_first"]["size_sha256"] == c["batch_signature_first"]["size_sha256"]
                and p["batch_signature_all_equal"] and c["batch_signature_all_equal"]),
            "same_b0_sha256": (p["batch_signature_first"]["b0_rows_sha256"]
                               == c["batch_signature_first"]["b0_rows_sha256"]),
            "same_b0_order_all_epochs": p.get("b0_order_all_epochs_sha256")
                                       == c.get("b0_order_all_epochs_sha256"),
            "same_donor_slots": (p["batch_signature_first"]["donor_slots"]
                                 == c["batch_signature_first"]["donor_slots"] == 451),
            "same_labels": p["data"]["train_labels_sha256"] == c["data"]["train_labels_sha256"],
            "train_eval_forward_identical": all(
                r["forward_mode_check"]["max_abs_diff_train_vs_eval"] < 1e-5 for r in runs.values()),
            "no_valid_or_test_read_during_training": all(
                not r["data"]["official_valid_read"] and not r["data"]["official_test_read"]
                for r in runs.values()),
            "seed1_distinct_b0_order_from_seed0": (
                pre is not None and pre["schedule"]["cross_seed_b0_order_overlap"] == 0),
        })
    else:
        checks["runs_complete"] = False
    checks["all_execution_checks_pass"] = bool(checks and all(
        v for k, v in checks.items() if k != "all_execution_checks_pass"))
    return checks


def analyze(seed: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    freeze_meta = C.json_load(C.ANALYSIS / "predictions_freeze.json")
    C.require(int(freeze_meta.get("seed", -1)) == int(seed), "prediction freeze seed mismatch")
    audit = C.json_load(C.SUPPORT_AUDIT)
    sup, manifest = ZS.load_support()
    keys = K.load()
    y_train = C.train_labels()             # raw-byte hash checked against v0
    valid = D.load_cache("valid")
    y_valid = np.asarray(valid["labels"], dtype=np.float64)

    q_target = np.asarray(sup["q_target"], dtype=np.int64)
    q_background = np.asarray(sup["q_background"], dtype=np.int64)
    monitor = np.asarray(sup["monitor"], dtype=np.int64)
    target_keys = np.asarray(sup["target_keys"], dtype=np.int64)

    # valid molecules containing any complete target key
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    meta = C.json_load(K.CACHE / "keys_meta.json")
    v_lo = int(meta["slices"]["valid"]["mol_start"])
    v_hi = int(meta["slices"]["valid"]["mol_end"])
    h_set = set(int(k) for k in target_keys.tolist())
    valid_has_h = np.asarray([bool(set(mol_k2[off2[v_lo + i]:off2[v_lo + i + 1]].tolist()) & h_set)
                              for i in range(v_hi - v_lo)], dtype=bool)

    preds: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for rec in freeze_meta["preds"]:
        path = Path(rec["path"])
        path = path if path.is_absolute() else C.REPO / path
        with np.load(path, allow_pickle=False) as z:
            preds[(rec["arm"], rec["which"])] = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    ex = execution_checks(seed)
    out: dict[str, Any] = {
        "schema": "pst-v1-analysis-v1",
        "created_utc": C.utcnow(),
        "seed": int(seed),
        "order": "predictions were frozen and hashed before any label was read",
        "predictions_freeze_sha256": C.sha256_file(C.ANALYSIS / "predictions_freeze.json"),
        "support_audit_verdict": audit["verdict"],
        "support_audit_canonical_sha256": C.canonical_audit_digest(audit),
        "checkpoints": freeze_meta["checkpoints"],
        "execution_checks": ex,
        "groups": {},
        "primary": {},
        "per_key": {},
        "valid": {},
        "decisions": {},
        "boundary": [
            "Q_target / Q_background were already used for historical development; this is not an independent blind test",
            "the target keys share molecules, so per-key differences are descriptive, not independent samples",
            "Official Test was never read, predicted or evaluated",
            "one additional supervised seed cannot establish a training-randomness confidence interval",
        ],
    }

    def ae_block() -> dict[str, Any]:
        res = {}
        for gname, rows, y in (("q_target", q_target, y_train),
                               ("q_background", q_background, y_train),
                               ("monitor", monitor, y_train)):
            yv = y[rows]
            block = {}
            for which in CKPTS:
                a = preds[("PART", which)][gname]
                b = preds[("CONTROL", which)][gname]
                block[which] = {"mae_part": float(np.abs(a - yv).mean()),
                                "mae_control": float(np.abs(b - yv).mean()),
                                "delta": float(np.abs(a - yv).mean() - np.abs(b - yv).mean()),
                                "ae_part": np.abs(a - yv), "ae_control": np.abs(b - yv),
                                "pred_max_abs_diff": float(np.abs(a - b).max())}
            res[gname] = block
        return res

    ae = ae_block()

    for gname in ("q_target", "q_background", "monitor"):
        g = {}
        for which in CKPTS:
            b = ae[gname][which]
            boot = _bootstrap_delta(b["ae_part"], b["ae_control"],
                                    seed=BOOT_SEED + (0 if gname == "q_target" else 13 if gname == "q_background" else 29))
            g[which] = {
                "n": int(b["ae_part"].size),
                "mae_part": b["mae_part"], "mae_control": b["mae_control"],
                "delta": b["delta"], "bootstrap": boot,
                "n_molecules_part_better": int((b["ae_part"] < b["ae_control"]).sum()),
                "n_molecules_control_better": int((b["ae_part"] > b["ae_control"]).sum()),
                "frac_part_better": float((b["ae_part"] < b["ae_control"]).mean()),
                "pred_max_abs_diff": b["pred_max_abs_diff"],
            }
        out["groups"][gname] = g

    for which in CKPTS:
        dt = ae["q_target"][which]["ae_part"] - ae["q_target"][which]["ae_control"]
        db = ae["q_background"][which]["ae_part"] - ae["q_background"][which]["ae_control"]
        out["primary"][which] = {
            "delta_target": float(dt.mean()),
            "delta_background": float(db.mean()),
            "did": float(dt.mean() - db.mean()),
            "did_bootstrap": _bootstrap_did(dt, db),
            "n_target": int(dt.size), "n_background": int(db.size),
        }
        for tag, arr in (("q_target", dt), ("q_background", db)):
            order = np.argsort(-np.abs(arr))
            keep = np.ones(arr.size, dtype=bool)
            keep[order[:5]] = False
            out["primary"][which][f"{tag}_after_removing_5_largest_abs_pairs"] = float(arr[keep].mean())
            out["primary"][which][f"{tag}_removed_molecules"] = [int(x) for x in np.asarray(
                (q_target if tag == "q_target" else q_background)[order[:5]]).tolist()]

    # per target key (descriptive; keys share molecules)
    per_key = {}
    pt_rows = [set(mol_k2[off2[m]:off2[m + 1]].tolist()) for m in q_target.tolist()]
    for h in target_keys.tolist():
        members = np.asarray([i for i in range(q_target.size) if int(h) in pt_rows[i]],
                             dtype=np.int64)
        rec = {"target_key": int(h), "n_q_target_molecules": int(members.size),
               "ratio": audit["ratios"]["per_key"].get(str(int(h))),
               "has_partial_support": bool(str(int(h)) in audit["ratios"]["per_key"])}
        for which in CKPTS:
            if members.size == 0:
                rec[which] = None
                continue
            a = preds[("PART", which)]["q_target"][members]
            b = preds[("CONTROL", which)]["q_target"][members]
            yv = y_train[q_target[members]]
            d = np.abs(a - yv) - np.abs(b - yv)
            rec[which] = {"delta": float(d.mean()),
                          "frac_improved": float((d < 0).mean()),
                          "mae_part": float(np.abs(a - yv).mean()),
                          "mae_control": float(np.abs(b - yv).mean())}
        per_key[str(int(h))] = rec
    out["per_key"] = per_key

    ev = [(k, v) for k, v in per_key.items()
          if v["has_partial_support"] and v["n_q_target_molecules"] >= 5 and v["best_M"] is not None]
    if len(ev) >= 3:
        ratios = np.asarray([v["ratio"] for _, v in ev], dtype=np.float64)
        gains = np.asarray([-v["best_M"]["delta"] for _, v in ev], dtype=np.float64)
        out["per_key_strength_relation"] = {
            "n_keys": len(ev),
            "min_molecules": 5,
            "spearman_ratio_vs_gain": _spearman(ratios, gains),
            "n_keys_improved": int((gains > 0).sum()),
            "share_keys_improved": float((gains > 0).mean()),
            "note": "keys share molecules; this is descriptive, not an independent-sample test",
        }
    final_ev = [(k, v) for k, v in per_key.items()
                if v["has_partial_support"] and v["n_q_target_molecules"] >= 5 and v["final"] is not None]
    if len(final_ev) >= 3:
        out["per_key_strength_relation_final"] = {
            "n_keys": len(final_ev),
            "spearman_ratio_vs_gain": _spearman(
                np.asarray([v["ratio"] for _, v in final_ev]),
                np.asarray([-v["final"]["delta"] for _, v in final_ev])),
            "share_keys_improved": float(np.mean([(-v["final"]["delta"]) > 0 for _, v in final_ev])),
        }

    # official valid (secondary development evaluation; never used for selection)
    vh = valid_has_h
    for which in CKPTS:
        a = preds[("PART", which)]["valid"]
        b = preds[("CONTROL", which)]["valid"]
        yv = y_valid
        rec = {"mae_part": float(np.abs(a - yv).mean()), "mae_control": float(np.abs(b - yv).mean())}
        rec["delta"] = rec["mae_part"] - rec["mae_control"]
        for tag, sel in (("with_h", vh), ("without_h", ~vh)):
            da = np.abs(a[sel] - yv[sel])
            db = np.abs(b[sel] - yv[sel])
            rec[tag] = {"n_molecules": int(sel.sum()),
                        "mae_part": float(da.mean()), "mae_control": float(db.mean()),
                        "delta": float(da.mean() - db.mean()),
                        "bootstrap": _bootstrap_delta(da, db)}
        out["valid"][which] = rec

    # v0 PROMISING criteria, computed verbatim on seed 1
    b = out["primary"]["best_M"]
    g = out["groups"]
    promising_checks = {
        "delta_target_le_-0.010": bool(b["delta_target"] <= -0.010),
        "did_le_-0.007": bool(b["did"] <= -0.007),
        "target_bootstrap_excludes_zero": bool(not g["q_target"]["best_M"]["bootstrap"]["contains_zero"]),
        "survives_top5_removal": bool(b["q_target_after_removing_5_largest_abs_pairs"] < 0),
        "final_checkpoint_same_direction": bool(out["primary"]["final"]["delta_target"] < 0),
        "intervention_gates_pass": bool(audit["verdict"] == "PASS"),
    }
    promising = bool(all(promising_checks.values()))

    conf = classify_v1(
        delta_target=b["delta_target"],
        delta_background=b["delta_background"],
        did=b["did"],
        delta_target_top5_removed=b["q_target_after_removing_5_largest_abs_pairs"],
        final_delta_target=out["primary"]["final"]["delta_target"],
        final_did=out["primary"]["final"]["did"],
        execution_ok=bool(ex.get("all_execution_checks_pass", False)),
    )
    tags = valid_annotation(conf["label"], out["valid"]["best_M"]["delta"])
    out["decisions"] = {
        "promising_v0_checks": promising_checks,
        "promising_v0_criteria_met": int(sum(promising_checks.values())),
        "promising_v0_criteria_total": int(len(promising_checks)),
        "promising_v0": promising,
        "promising_v0_label": ("PARTIAL_SUPERVISION_TRANSFER_PROMISING" if promising else None),
        "confirmation": conf,
        "label": conf["label"],
        "annotations": tags,
        "execution_ok": bool(ex.get("all_execution_checks_pass", False)),
        "official_valid_support": {
            "all": {"delta": out["valid"]["best_M"]["delta"],
                    "same_direction": bool(out["valid"]["best_M"]["delta"] < 0)},
            "with_h": {"delta": out["valid"]["best_M"]["with_h"]["delta"],
                       "same_direction": bool(out["valid"]["best_M"]["with_h"]["delta"] < 0)},
            "without_h": {"delta": out["valid"]["best_M"]["without_h"]["delta"],
                          "same_direction": bool(out["valid"]["best_M"]["without_h"]["delta"] < 0)},
        },
        "thresholds": {"v0": {"delta_target": -0.010, "did": -0.007},
                       "confirmation": conf["thresholds"]},
    }
    out["runtime_seconds"] = float(time.perf_counter() - t0)
    C.json_dump(C.ANALYSIS / "analysis.json", out)

    lines = ["group,checkpoint,n,mae_part,mae_control,delta,ci_low,ci_high,frac_part_better"]
    for gname, gg in out["groups"].items():
        for which, r in gg.items():
            bt = r["bootstrap"]
            lines.append(f"{gname},{which},{r['n']},{r['mae_part']:.6f},{r['mae_control']:.6f},"
                         f"{r['delta']:.6f},{bt['ci_low']:.6f},{bt['ci_high']:.6f},{r['frac_part_better']:.4f}")
    for which, r in out["valid"].items():
        for tag in ("with_h", "without_h"):
            q = r[tag]
            lines.append(f"valid_{tag},{which},{q['n_molecules']},{q['mae_part']:.6f},{q['mae_control']:.6f},"
                         f"{q['delta']:.6f},{q['bootstrap']['ci_low']:.6f},{q['bootstrap']['ci_high']:.6f},")
    (C.ANALYSIS / "main_metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    klines = ["target_key,n_q_target_molecules,ratio,delta_bestM,frac_improved_bestM,"
              "delta_final,frac_improved_final"]
    for k, v in per_key.items():
        bm = v["best_M"] or {}
        fi = v["final"] or {}
        ratio = "" if v["ratio"] is None else f"{v['ratio']:.6f}"
        klines.append(
            f"{k},{v['n_q_target_molecules']},{ratio},"
            f"{bm.get('delta', float('nan')):.6f},{bm.get('frac_improved', float('nan')):.4f},"
            f"{fi.get('delta', float('nan')):.6f},{fi.get('frac_improved', float('nan')):.4f}")
    (C.ANALYSIS / "per_key_metrics.csv").write_text("\n".join(klines) + "\n", encoding="utf-8")

    p = out["primary"]["best_M"]
    C.log(f"[analyze] best_M d_target={p['delta_target']:+.6f} "
          f"d_bg={p['delta_background']:+.6f} DID={p['did']:+.6f} "
          f"final d_target={out['primary']['final']['delta_target']:+.6f} "
          f"label={out['decisions']['label']} tags={tags}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["freeze", "analyze"])
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args(argv)
    if args.command == "freeze":
        freeze(args.device, args.seed, args.batch_size)
    else:
        analyze(args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
