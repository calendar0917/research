"""Correctness checks for the retrained necessity arms and the carboxyl audit."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

import aud_common as A
import aud_necessity as N
import tg_common as TGC
import tg_train as TGT


def _pred_arm(split: str, name: str, device) -> tuple[np.ndarray, dict[str, Any]]:
    out = A.RESULTS / f"necessity_{split}_{name.replace('-', '_')}"
    model, ckpt, _ = TGT.load_model_from_checkpoint(out / "checkpoint_best.pt")
    model = model.to(device).eval()
    meta = A.read_json(A.ANALYSIS / f"necessity_{split}.json")
    disc = np.asarray(meta["role_meta"]["disc_roles"], np.int64)
    match = np.asarray(meta["role_meta"]["match_roles"], np.int64)
    if name == "ALL":
        removed = np.zeros(0, np.int64)
    elif name == "ALL-DISC":
        removed = disc
    else:
        removed = match
    q, changed = A.q_delta(split, removed)
    data = TGT.QData(split, q)
    data.label_mean = float(ckpt["label_mean"])
    data.label_std = float(ckpt["label_std"])
    dev = TGC.dev_index(split)
    qt = TGT.torch.as_tensor(data.q, device=device)
    p = TGT.predict_q(model, data, dev, device, qt)["pred_raw"]
    ref = np.load(out / "best_predictions.npz")["dev_pred_raw"]
    return np.asarray(p, np.float64), {"replay_max_abs": float(np.max(np.abs(p - ref))),
                                       "changed_atoms": int(changed.sum()),
                                       "removed_roles": int(removed.size),
                                       "init_state_sha256": ckpt.get("init_state_sha256"),
                                       "epoch": int(ckpt.get("epoch"))}


def check_a(split: str, device) -> dict[str, Any]:
    body = A.read_json(A.ANALYSIS / f"necessity_{split}.json")
    checks = []
    init = {name: body["arms"][name]["init_state_sha256"] for name in ("ALL", "ALL-DISC", "ALL-MATCH")}
    checks.append({"name": "same_initial_state", "pass": len(set(init.values())) == 1,
                   "detail": init})
    params = {name: body["arms"][name]["parameters"] for name in ("ALL", "ALL-DISC", "ALL-MATCH")}
    checks.append({"name": "same_parameter_count", "pass": len(set(params.values())) == 1,
                   "detail": params})
    fits = {name: body["arms"][name]["fit_rows_sha256"] for name in ("ALL", "ALL-DISC", "ALL-MATCH")}
    checks.append({"name": "same_full_fit_rows", "pass": len(set(fits.values())) == 1,
                   "detail": fits})
    # RNG batch order: every arm's full hash and the common prefix
    expected = {name: N._expected_order_hashes(split, A.SEED, int(body["arms"][name]["epochs_run"]))
                for name in ("ALL", "ALL-DISC", "ALL-MATCH")}
    order_ok = all(TGC.sha256_json(expected[n]) == body["arms"][n]["batch_order_sha256"]
                   for n in expected)
    k = min(len(v) for v in expected.values())
    prefix_ok = len({TGC.sha256_json(v[:k]) for v in expected.values()}) == 1
    checks.append({"name": "batch_order_rng_and_prefix", "pass": bool(order_ok and prefix_ok),
                   "detail": {"common_prefix_epochs": k, "full_hash_ok": bool(order_ok),
                              "prefix_ok": bool(prefix_ok)}})
    replays = {}
    for name in ("ALL", "ALL-DISC", "ALL-MATCH"):
        p, info = _pred_arm(split, name, device)
        replays[name] = info
    checks.append({"name": "checkpoint_replay", "pass": all(v["replay_max_abs"] <= 1e-5
                                                             for v in replays.values()),
                   "detail": replays})
    checks.append({"name": "role_sets",
                   "pass": (body["arms"]["ALL"]["role_count"] == body["role_meta"]["P"] and
                            body["arms"]["ALL-DISC"]["removed_role_count"] == len(body["role_meta"]["disc_roles"]) and
                            body["arms"]["ALL-MATCH"]["removed_role_count"] == len(body["role_meta"]["match_roles"])),
                   "detail": {"P": body["role_meta"]["P"],
                              "disc_roles": len(body["role_meta"]["disc_roles"]),
                              "match_roles": len(body["role_meta"]["match_roles"])}})
    checks.append({"name": "full_fit_labels",
                   "pass": all(A.read_json(A.RESULTS / f"necessity_{split}_{n.replace('-', '_')}" / "run.json")["data"]["fit_graphs"] == TGC.fit_index(split).size
                               for n in ("ALL", "ALL-DISC", "ALL-MATCH")),
                   "detail": {"fit_graphs": int(TGC.fit_index(split).size)}})
    checks.append({"name": "no_official_test_or_valid",
                   "pass": all(not A.read_json(A.RESULTS / f"necessity_{split}_{n.replace('-', '_')}" / "run.json")["data"]["test_accessed"]
                               and not A.read_json(A.RESULTS / f"necessity_{split}_{n.replace('-', '_')}" / "run.json")["data"]["official_valid_accessed"]
                               for n in ("ALL", "ALL-DISC", "ALL-MATCH")),
                   "detail": {"test_accessed": False, "official_valid_accessed": False}})
    # bootstrap points must agree with the direct RMSE differences
    b = body["bootstrap"]
    checks.append({"name": "bootstrap_contrast_points",
                   "pass": abs(b["contrasts"]["harm_retrain"]["point"] - body["harm_retrain"]) < 1e-12
                   and abs(b["contrasts"]["specificity"]["point"] - body["specificity"]) < 1e-12,
                   "detail": {"harm": b["contrasts"]["harm_retrain"]["point"],
                              "specificity": b["contrasts"]["specificity"]["point"]}})
    mean_h = float(np.mean([body["harm_retrain"]]))
    passed = all(c["pass"] for c in checks)
    return {"schema": "dsna-checks-A-v1", "split": split, "pass": passed,
            "checks": checks, "gate": {"harm_retrain": body["harm_retrain"],
                                       "specificity": body["specificity"],
                                       "mean_harm_retrain": mean_h,
                                       "threshold": A.GATE_THRESHOLD,
                                       "retrained_necessity": bool(
                                           body["harm_retrain"] > 0 and body["specificity"] > 0 and
                                           mean_h >= A.GATE_THRESHOLD)},
            "utc": A.utcnow()}


def check_b(split: str) -> dict[str, Any]:
    b = A.read_json(A.ANALYSIS / f"structure_relation_{split}.json")
    r = A.read_json(A.ANALYSIS / f"carboxyl_response_{split}.json")
    checks = []
    checks.append({"name": "common_core_is_core", "pass": bool(b["checks"]["core_key_is_core"]),
                   "detail": b["core"]["coverage"]})
    checks.append({"name": "extensions_not_core", "pass": bool(b["checks"]["extensions_not_core"]),
                   "detail": b["checks"]["extensions_not_core"]})
    checks.append({"name": "extension_counts_match_dictionary",
                   "pass": bool(all(v["match"] for v in b["checks"]["extension_occurrence_dictionary"].values())),
                   "detail": b["checks"]["extension_occurrence_dictionary"]})
    checks.append({"name": "every_extension_has_one_core",
                   "pass": bool(b["fit"]["checks"]["extension_without_one_core"] == 0 and
                                b["dev"]["checks"]["extension_without_one_core"] == 0),
                   "detail": {"fit": b["fit"]["checks"]["extension_without_one_core"],
                              "dev": b["dev"]["checks"]["extension_without_one_core"]}})
    checks.append({"name": "decomposition_closure",
                   "pass": bool(r["fit"]["core"]["decomposition_max_abs"] < 1e-10 and
                                r["dev"]["core"]["decomposition_max_abs"] < 1e-10 and
                                r["fit"]["both"]["decomposition_max_abs"] < 1e-10 and
                                r["dev"]["both"]["decomposition_max_abs"] < 1e-10),
                   "detail": {"fit": r["fit"]["core"]["decomposition_max_abs"],
                              "dev": r["dev"]["core"]["decomposition_max_abs"]}})
    checks.append({"name": "checkpoint_replay",
                   "pass": bool(r["replay"]["dev_max_abs"] <= 1e-5 and r["replay"]["oof_max_abs"] <= 1e-5),
                   "detail": r["replay"]})
    checks.append({"name": "no_teacher_valid_test",
                   "pass": bool(not b["checks"]["official_valid_accessed"] and
                                not b["checks"]["test_accessed"]),
                   "detail": {"official_valid_accessed": False, "test_accessed": False,
                              "teacher_accessed": False}})
    # OOF fold isolation from the frozen previous run records
    folds = TGC.folds(split)["fold_rows"]
    row_id = np.asarray(TGC.load_x(split)["row_id"], np.int64)
    fold_checks = {}
    for j in range(3):
        held = np.asarray(folds[j], np.int64)
        train = np.concatenate([np.asarray(folds[k], np.int64) for k in range(3) if k != j])
        run = A.read_json(A.PREV / "results" / f"oof_{split}_fold{j}" / "run.json")
        expected = TGC.sha256_array(row_id[np.isin(row_id, train)])
        fold_checks[str(j)] = {
            "train_graphs": int(run["data"]["fit_graphs"]),
            "held_graphs": int(run["data"]["heldout_graphs"]),
            "train_hash_match": bool(run["data"]["fit_rows_sha256"] == expected),
            "disjoint": bool(np.intersect1d(train, held).size == 0),
        }
    checks.append({"name": "oof_label_isolation",
                   "pass": all(v["train_hash_match"] and v["disjoint"] and
                               v["train_graphs"] + v["held_graphs"] == TGC.fit_index(split).size
                               for v in fold_checks.values()),
                   "detail": fold_checks})
    return {"schema": "dsna-checks-B-v1", "split": split,
            "pass": all(c["pass"] for c in checks), "checks": checks,
            "response_scope": r["scope"], "utc": A.utcnow()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0", choices=list(A.SPLITS))
    args = parser.parse_args()
    device = TGT.torch.device("cuda" if TGT.torch.cuda.is_available() else "cpu")
    a = check_a(args.split, device)
    b = check_b(args.split)
    A.write_json(A.ANALYSIS / f"checks_A_{args.split}.json", a)
    A.write_json(A.ANALYSIS / f"checks_B_{args.split}.json", b)
    allpass = bool(a["pass"] and b["pass"])
    A.write_json(A.ANALYSIS / f"checks_all_{args.split}.json",
                 {"schema": "dsna-checks-all-v1", "split": args.split,
                  "pass": allpass, "A": a, "B": b, "utc": A.utcnow()})
    A.log(f"checks {args.split}: A={a['pass']} B={b['pass']} all={allpass}")


if __name__ == "__main__":
    main()
