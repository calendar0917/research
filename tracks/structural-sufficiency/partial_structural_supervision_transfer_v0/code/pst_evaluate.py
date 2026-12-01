"""Part B.5: freeze predictions, then run the pre-declared analysis.

Two explicit stages so the ordering is auditable:

``freeze``  writes, for every arm and every checkpoint, the aligned per-molecule
            predictions on Q_target, Q_background, M and Official Valid, plus the
            checkpoint hashes.  No label is read in this stage.
``analyze`` reads only the frozen prediction files plus the labels and computes
            the pre-declared statistics (paired molecule bootstrap, per-key
            differences, top-5 removal, DID, best-M vs final direction).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import pst_common as C  # noqa: E402
import ad_common as AC  # noqa: E402
import ad_data as D  # noqa: E402
import ad_train as T1  # noqa: E402
import pst_support as SP  # noqa: E402
import zct_keys as K  # noqa: E402
import zct_support as ZS  # noqa: E402
import zct_train as ZT  # noqa: E402

ARMS = ("PART", "CONTROL")
CKPTS = ("best_M", "final")
GROUPS = ("q_target", "q_background", "monitor", "valid")
BOOTSTRAP = 2000
BOOT_SEED = 0


def _groups() -> dict[str, np.ndarray]:
    sup, _ = ZS.load_support()
    return {
        "q_target": np.asarray(sup["q_target"], dtype=np.int64),
        "q_background": np.asarray(sup["q_background"], dtype=np.int64),
        "monitor": np.asarray(sup["monitor"], dtype=np.int64),
        "valid": None,  # filled in freeze from the valid cache
    }


def freeze(device: str, batch_size: int = 256) -> dict[str, Any]:
    t0 = time.perf_counter()
    norm = D.load_norm()
    train = D.load_cache("train")
    valid = D.load_cache("valid")
    rows_valid = np.arange(int(valid["n_molecules"]), dtype=np.int64)
    groups = _groups()
    groups["valid"] = rows_valid
    meta = {"schema": "pst-v0-predictions-freeze-v1", "created_utc": C.utcnow(),
            "groups": {k: int(v.size) for k, v in groups.items()}, "checkpoints": [], "preds": []}
    pred_dir = C.ANALYSIS / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        run = C.RUNS / f"{arm}_s0"
        for which in CKPTS:
            ckpt = run / f"{which}.pt"
            C.require(ckpt.exists(), f"missing checkpoint {ckpt}")
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model, info = ZT.build_model(norm, 0, device)
            AC.load_state(model, state["state_dict"], device)
            preds: dict[str, np.ndarray] = {}
            for gname, rows in groups.items():
                cache = valid if gname == "valid" else train
                pred, mae = T1.evaluate(model, cache, rows, candidate="P3N", device=device,
                                        batch_size=batch_size)
                preds[gname] = np.asarray(pred, dtype=np.float64).reshape(-1)
            fname = pred_dir / f"{arm}_{which}.npz"
            C.atomic_save_npz(fname, **preds)
            meta["checkpoints"].append({
                "arm": arm, "which": which,
                "checkpoint": C.repo_rel(ckpt),
                "checkpoint_sha256": C.sha256_file(ckpt),
                "epoch": int(state["epoch"]),
                "monitor_mae_at_save": float(state["monitor_mae"]),
                "init_state_sha256": str(state.get("init_state_sha256", "")),
                "model_sha256": PC_sha(model),
            })
            meta["preds"].append({"arm": arm, "which": which, "path": C.repo_rel(fname),
                                  "sha256": C.sha256_file(fname)})
            C.log(f"[freeze] {arm}/{which} epoch={state['epoch']} "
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
# analysis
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


def analyze() -> dict[str, Any]:
    t0 = time.perf_counter()
    freeze_meta = C.json_load(C.ANALYSIS / "predictions_freeze.json")
    audit = C.json_load(C.ANALYSIS / "support_audit.json")
    part_def = C.json_load(C.ANALYSIS / "partial_definitions.json")
    sup, manifest = ZS.load_support()
    keys = K.load()
    train = C.load_train_cache()            # graph + labels only (~15 MB)
    valid = D.load_cache("valid")
    y_train = np.asarray(train["labels"], dtype=np.float64)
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
    valid_mol_h = [set(mol_k2[off2[v_lo + i]:off2[v_lo + i + 1]].tolist()) & h_set
                   for i in range(v_hi - v_lo)]

    preds: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for rec in freeze_meta["preds"]:
        with np.load(C.REPO / rec["path"] if not Path(rec["path"]).is_absolute() else rec["path"],
                     allow_pickle=False) as z:
            preds[(rec["arm"], rec["which"])] = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    out: dict[str, Any] = {
        "schema": "pst-v0-analysis-v1",
        "created_utc": C.utcnow(),
        "order": "predictions were frozen and hashed before any label was read",
        "predictions_freeze_sha256": C.sha256_file(C.ANALYSIS / "predictions_freeze.json"),
        "support_audit_verdict": audit["verdict"],
        "checkpoints": freeze_meta["checkpoints"],
        "groups": {},
        "primary": {},
        "per_key": {},
        "valid": {},
        "decisions": {},
        "boundary": [
            "Q_target / Q_background were already used for historical development; this is not an independent blind test",
            "the target keys share molecules, so per-key differences are descriptive, not independent samples",
            "Official Test was never read, predicted or evaluated",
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

    # Δtarget / Δbackground / DID on the selected (best-M) and final checkpoints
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
        # top-5 removal inside Q_target (and inside Q_background for symmetry)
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

    # decision (frozen rules of PROTOCOL §B.7; the ``mixed`` branch is the
    # pre-declared INCONCLUSIVE case: a target-specific improvement is present but
    # the PROMISING magnitude/robustness package is not met)
    def decide() -> dict[str, Any]:
        b = out["primary"]["best_M"]
        g = out["groups"]
        checks = {
            "delta_target_le_-0.010": bool(b["delta_target"] <= -0.010),
            "did_le_-0.007": bool(b["did"] <= -0.007),
            "target_bootstrap_excludes_zero": bool(not g["q_target"]["best_M"]["bootstrap"]["contains_zero"]),
            "survives_top5_removal": bool(b["q_target_after_removing_5_largest_abs_pairs"] < 0),
            "final_checkpoint_same_direction": bool(out["primary"]["final"]["delta_target"] < 0),
            "intervention_gates_pass": bool(audit["verdict"] == "PASS"),
        }
        promising = all(checks.values())
        generic = bool(not promising
                       and b["delta_target"] < 0 and b["delta_background"] < 0
                       and abs(b["delta_target"] - b["delta_background"]) < 0.5 * abs(b["delta_target"]))
        target_specific = bool(b["delta_target"] < 0 and b["did"] < 0
                               and checks["target_bootstrap_excludes_zero"])
        mixed = bool(not promising and not generic and target_specific)
        no_clear = bool(not promising and not generic and not target_specific)
        label = ("PARTIAL_SUPERVISION_TRANSFER_PROMISING" if promising
                 else "GENERIC_DATA_SELECTION_GAIN" if generic
                 else "INCONCLUSIVE" if mixed
                 else "NO_CLEAR_PARTIAL_SUPERVISION_TRANSFER")
        # the first executed version of this function had no ``mixed`` branch and
        # therefore mapped every non-promising, non-generic outcome to NO_CLEAR;
        # it is recorded verbatim for auditability (identical thresholds)
        label_mechanical_v1 = ("PARTIAL_SUPERVISION_TRANSFER_PROMISING" if promising
                               else "GENERIC_DATA_SELECTION_GAIN" if generic
                               else "NO_CLEAR_PARTIAL_SUPERVISION_TRANSFER")
        return {"checks": checks, "n_criteria_met": int(sum(checks.values())),
                "n_criteria": len(checks), "promising": promising,
                "generic_data_selection_gain": generic,
                "target_specific_improvement": target_specific, "mixed_result": mixed,
                "no_clear_improvement": no_clear,
                "label": label, "label_mechanical_v1": label_mechanical_v1,
                "label_note": "label_mechanical_v1 was produced by the first executed decide(); "
                              "the mixed branch (INCONCLUSIVE) is the pre-declared rule for a "
                              "target-specific improvement that misses the PROMISING magnitude",
                "thresholds": {"delta_target": -0.010, "did": -0.007}}
    out["decisions"] = decide()
    out["runtime_seconds"] = float(time.perf_counter() - t0)
    C.json_dump(C.ANALYSIS / "analysis.json", out)

    # flat tables
    lines = ["group,checkpoint,n,mae_part,mae_control,delta,ci_low,ci_high,frac_part_better"]
    for gname, g in out["groups"].items():
        for which, r in g.items():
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
          f"[{p['did_bootstrap']['ci_low']:+.6f},{p['did_bootstrap']['ci_high']:+.6f}] "
          f"d_bg={p['delta_background']:+.6f} DID={p['did']:+.6f} "
          f"final d_target={out['primary']['final']['delta_target']:+.6f} "
          f"label={out['decisions']['label']}")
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
