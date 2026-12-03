"""CLSS-v0 final decision rules, applied separately per dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import clss_common as C


def _load(path: Path) -> Any:
    return C.read_json(path)


def _metric(d: dict[str, Any], *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def decide_pcqm(cfg: dict[str, Any], support: dict[str, Any],
                phase_b: dict[str, Any], perm: dict[str, Any],
                identity: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not identity.get("checks_passed", False):
        return {"status": "INVALID_OR_BLOCKED",
                "reasons": ["core Phase A identity/isolation check failed"]}
    if phase_b.get("status") != "EXECUTED":
        return {"status": "INVALID_OR_BLOCKED",
                "reasons": [f"Phase B not executed: {phase_b.get('status')}"]}
    main_ok = bool(support.get("main_support_ok"))
    matched_ok = bool(support.get("matched_support_ok"))
    if not main_ok:
        return {
            "status": "INSUFFICIENT_CROSS_LEVEL_SUPPORT",
            "reasons": ["main support gate failed",
                        f"anchor_pairs={support.get('n_anchor_pairs')}",
                        f"panel_disjoint={support.get('panel_disjoint_size')}"],
            "support": {k: support.get(k) for k in (
                "n_anchor_pairs", "panel_disjoint_size", "matched_all_size",
                "matched_disjoint_size", "support_status")},
        }
    pd = phase_b["panels"]["panel_disjoint"]
    spearman = pd.get("spearman")
    pearson = pd.get("pearson")
    sign = _metric(pd, "sign", "agreement")
    boot = _metric(phase_b, "bootstrap", "panel_disjoint", "spearman", default={})
    boot_low = boot.get("q025")
    positive_screen = bool(spearman is not None and np.isfinite(spearman)
                           and spearman >= float(cfg["decision"]["cross_level_signal"]["min_panel_disjoint_spearman"])
                           and boot_low is not None and np.isfinite(boot_low) and boot_low > 0)
    matched = phase_b["panels"].get("matched_disjoint", {})
    matched_spearman = matched.get("spearman")
    direction_ok = bool(matched_spearman is not None
                        and np.isfinite(matched_spearman)
                        and np.sign(matched_spearman) == np.sign(spearman))
    perm_pct = _metric(perm, "metrics", "matched_disjoint_spearman", "percentile")
    perm_support = _metric(perm, "coverage", "permutation_support_ok", default=False)
    perm_ok = bool(perm_pct is not None and perm_pct >= float(
        cfg["decision"]["cross_level_signal"]["matched_real_percentile_min"]) and perm_support)
    remove = phase_b["robustness"].get("remove_top_anchor", {})
    remove_spearman = _metric(remove, "panel_disjoint_after", "spearman")
    remove_ok = bool(remove_spearman is not None and np.isfinite(remove_spearman)
                     and remove_spearman >= float(
                         cfg["decision"]["cross_level_signal"]["remove_top_anchor_min_spearman"])
                     and np.sign(remove_spearman) == np.sign(spearman))
    loo = phase_b["robustness"].get("panel_disjoint_loo_spearman", {})
    # For a positive main association, every leave-one-out estimate must stay positive.
    loo_ok = bool(spearman is not None and spearman > 0 and loo.get("n_negative", 1) == 0)
    sign_ok = bool(sign is not None and np.isfinite(sign) and sign >= float(
        cfg["decision"]["cross_level_signal"]["min_sign_agreement"]))
    gates = {
        "main_support_ok": main_ok,
        "matched_support_ok": matched_ok,
        "panel_disjoint_spearman_ge_0.25": bool(spearman is not None and spearman >= 0.25),
        "panel_disjoint_bootstrap_lower_gt_0": bool(boot_low is not None and boot_low > 0),
        "sign_agreement_ge_0.60": sign_ok,
        "matched_direction_matches_main": direction_ok,
        "permutation_percentile_ge_95": bool(perm_pct is not None and perm_pct >= 95),
        "permutation_support_ok": bool(perm_support),
        "permutation_condition_ok": perm_ok,
        "remove_top_anchor_ok": remove_ok,
        "leave_one_pair_out_all_same_sign": loo_ok,
        "positive_screen": positive_screen,
    }
    evidence = {
        "panel_disjoint": {
            "n": pd.get("n"), "pearson": pearson, "spearman": spearman,
            "sign_agreement": sign, "bootstrap_spearman": boot,
            "sign": pd.get("sign"), "zero_predictor": pd.get("zero_predictor"),
            "anchor_predictor": pd.get("anchor_predictor"),
            "anchor_mae_improvement": pd.get("anchor_mae_improvement"),
        },
        "panel_all_pair_equal": phase_b["panels"].get("panel_all_pair_equal"),
        "matched_all_pair_equal": phase_b["panels"].get("matched_all_pair_equal"),
        "matched_disjoint": matched,
        "matched_halogen_sensitivity": phase_b["panels"].get("matched_halogen_sensitivity"),
        "permutation": {
            "matched_disjoint_spearman": _metric(perm, "metrics", "matched_disjoint_spearman"),
            "panel_disjoint_spearman": _metric(perm, "metrics", "panel_disjoint_spearman"),
            "coverage": perm.get("coverage"),
        },
        "remove_top_anchor": remove,
        "loo": loo,
        "environment": phase_b.get("environment"),
        "eta_squared": phase_b.get("eta_squared"),
    }
    if all(gates[k] for k in (
        "main_support_ok", "panel_disjoint_spearman_ge_0.25",
        "panel_disjoint_bootstrap_lower_gt_0", "sign_agreement_ge_0.60",
        "matched_support_ok", "matched_direction_matches_main",
        "permutation_condition_ok", "remove_top_anchor_ok",
        "leave_one_pair_out_all_same_sign",
    )):
        status = "CROSS_LEVEL_SIGNAL"
        reasons = ["all CROSS_LEVEL_SIGNAL gates passed"]
    elif positive_screen:
        status = "COMPOSITION_CONFOUND_UNRESOLVED"
        reasons = ["general panel passes the positive screen but composition-matched, permutation or independence gates are not all satisfied"]
        for k, v in gates.items():
            if not v and k not in ("positive_screen",):
                reasons.append(f"gate failed: {k}")
    else:
        status = "NO_SUPPORTED_CROSS_LEVEL_SIGNAL"
        reasons = ["main support is sufficient but the general panel does not pass the positive association screen"]
        reasons.append(f"panel_disjoint_spearman={spearman}, bootstrap_lower={boot_low}")
    return {"status": status, "gates": gates, "reasons": reasons, "evidence": evidence}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config()
    out = C.resolve(args.out) if args.out else C.track_dir() / "analysis"
    mol_a = _load(out / "phase_a_mollipo.json")
    pcqm_a = _load(out / "phase_a_pcqm_1m.json")
    pcqm_100k_a = _load(out / "phase_a_pcqm_100k.json")
    pcqm_b = _load(out / "phase_b_pcqm_1m.json")
    perm = _load(out / "permutation_pcqm_1m.json")
    mol_decision = {
        "dataset": "mollipo",
        "status": "INSUFFICIENT_CROSS_LEVEL_SUPPORT",
        "reasons": [
            "MolLipo structural support is far below the pre-registered main analysis line",
            f"anchor_pairs={mol_a['support']['n_anchor_pairs']}",
            f"panel_disjoint={mol_a['support']['panel_disjoint_size']}",
            "Phase B/C were not executed and labels_train was not read",
        ],
        "support": {k: mol_a["support"].get(k) for k in (
            "anchor_library_size", "parent_library_size", "legal_cuts_oriented",
            "anchored_cuts", "anchored_fraction", "parents_with_anchor",
            "parents_with_anchor_fraction", "observations_raw", "observations_dedup",
            "n_anchor_pairs", "panel_disjoint_size", "matched_all_size",
            "matched_disjoint_size", "support_status")},
        "phase_b_status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT",
    }
    pcqm_decision = decide_pcqm(cfg, pcqm_a["support"], pcqm_b, perm, pcqm_a["identity"])
    pcqm_decision["dataset"] = "pcqm4m-v2"
    pcqm_decision["basis"] = "pcqm_1m"
    pcqm_decision["prefix_audit"] = {
        "pcqm_100k": {
            "support_status": pcqm_100k_a["support"].get("support_status"),
            "n_anchor_pairs": pcqm_100k_a["support"].get("n_anchor_pairs"),
            "panel_disjoint_size": pcqm_100k_a["support"].get("panel_disjoint_size"),
            "matched_all_size": pcqm_100k_a["support"].get("matched_all_size"),
            "matched_disjoint_size": pcqm_100k_a["support"].get("matched_disjoint_size"),
            "note": "100k did not meet the main support line; the label-free extension rule selected the frozen 1M prefix.",
        }
    }
    result = {
        "schema": "clss-v0-decision",
        "config_sha256": C.config_sha256(cfg),
        "datasets_judged_separately": True,
        "no_cross_dataset_averaging": True,
        "mollipo": mol_decision,
        "pcqm4m-v2": pcqm_decision,
    }
    C.json_dump(out / "decision.json", result)
    print(json.dumps({k: v["status"] for k, v in result.items()
                      if isinstance(v, dict) and "status" in v}, ensure_ascii=False))


if __name__ == "__main__":
    main()
