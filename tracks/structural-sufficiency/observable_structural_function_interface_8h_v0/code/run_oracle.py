"""Branch B2 runner: monitor-screen the observable-function oracle, then freeze.

Stage ``monitor`` is the only stage allowed to influence the decision; stage
``check`` reads the Check reference labels once, after every prediction that
could depend on them has been frozen (here: nothing else is trained, because the
Monitor screen decides).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import osfi_common as C
import osfi_oracle as O


def load_panel() -> dict:
    import torch

    return torch.load(C.CACHE / "panel.pt", map_location="cpu", weights_only=False)


def strip_preds(obj):
    if isinstance(obj, dict):
        return {k: strip_preds(v) for k, v in obj.items() if k not in ("preds", "truth")}
    if isinstance(obj, list):
        return [strip_preds(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="monitor", choices=["monitor", "check"])
    args = ap.parse_args()
    C.ensure_dirs()
    panel = load_panel()
    t0 = time.time()
    res = O.fit_oracle(panel, use_check=(args.stage == "check"))
    out = {
        "stage": args.stage,
        "seconds": round(time.time() - t0, 1),
        "k_ref": res["k_ref"], "n_references": res["n_references"],
        "reference_S_ids": res["reference_S_ids"],
        "label_std_fit": res["label_std_fit"],
        "q_mean": res["q_mean"], "q_std": res["q_std"],
        "q_covariance_eigenvalues": res["q_covariance_eigenvalues"],
        "q_support": res["q_support"],
        "null": res["null"],
        "n_supported_S": res["n_supported_S"], "n_nonref_S": res["n_nonref_S"],
        "supported_S": res["supported_S"],
        "per_S_support": res["per_S_support"],
        "monitor": strip_preds(res["monitor"]),
        "decision": res["decision"],
        "per_S_fit": res["per_S_fit"],
        "git": {"sha": C.git_sha(), "dirty": C.git_dirty()},
        "env": C.env_info(),
    }
    if args.stage == "check":
        out["check"] = strip_preds(res["check"])
    C.write_json(C.ANALYSIS / "oracle_metrics.json", out)

    if args.stage == "monitor":
        decision = res["decision"]
        promoted = decision["selected_space"] is not None
        freeze = {
            "status": "ORACLE_SCREEN_FROZEN",
            "monitor_selected_direct_control": decision["selected_direct_control"],
            "monitor_control_macro": decision["control_macro"],
            "monitor_linear": decision.get("linear"),
            "monitor_quadratic": decision.get("quadratic"),
            "selected_space": decision["selected_space"],
            "verdict": decision["verdict"],
            "branch_b_neural_stage": "ENTERED" if promoted else "NOT_EXECUTED",
            "branch_b_skip_reason": None if promoted else (
                "oracle Monitor screen failed the frozen promotion rule: "
                "relative gain <10% or absolute gain <0.020 eV or context-equal / NULL / q-degeneracy gate failed"),
            "branch_c_status": "eligible" if promoted else "NOT_EXECUTED",
            "check_labels_read": False,
            "k_ref": res["k_ref"], "reference_S_ids": res["reference_S_ids"],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": C.git_sha(),
        }
        C.write_json(C.ANALYSIS / "protocol_freeze.json", freeze)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_S_support", "per_S_fit", "env")},
                     indent=1)[:3000])


if __name__ == "__main__":
    main()
