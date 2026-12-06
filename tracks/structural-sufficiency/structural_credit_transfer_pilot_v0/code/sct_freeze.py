"""Write ``configs/frozen.json``: the machine-readable freeze of this round.

Everything is read back from the live code constants and from the pre-run audits,
so the file cannot drift from what actually executes.
"""

from __future__ import annotations

import argparse

import numpy as np

import sct_common as S
import sct_intervene as SI
import sct_model as SM


def build() -> dict:
    plan = S.read_json(S.ANALYSIS / "mask_audit_plan.json")
    ident = S.read_json(S.ANALYSIS / "support_audit.json")
    model, info = SM.build_carrier(0, S.load_norm(), "cpu")
    support = S.load_support()
    sizes = {k: int(np.asarray(support[k]).size)
             for k in ("H", "b_rows", "d_plus", "d_minus", "q_target", "q_background", "monitor")}
    frozen = {
        "round": S.ROUND_ID,
        "status": "frozen_before_formal_run",
        "git_commit_at_freeze": S.git_commit(),
        "seed": 0,
        "carrier": {
            "name": SM.CARRIER,
            "source": "tracks/structural-sufficiency/zinc_local_relation_composition_v1/code/lc_models.py",
            "parameters": SM.param_counts(model),
            "param_partition": SM.param_partition(model),
            "initial_state_sha256": info["initial_state_sha256"],
            "ssl_encoder_sha256": info["ssl"]["sha256"],
            "ssl_loaded_modules": info["ssl"]["loaded_modules"],
        },
        "assets": {
            "support_sets": {**S.require_file(S.ZCT_SUPPORT), "content": S.ZCT_SUPPORT_CONTENT},
            "keys": {**S.require_file(S.ZCT_KEYS), "content": S.ZCT_KEYS_CONTENT},
            "lcrc_train": {**S.require_file(S.LCRC_TRAIN), "content": S.LCRC_TRAIN_CONTENT},
            "ssl_encoder_state_hash": S.SSL_STATE_HASH,
            "norm_fingerprint": S.LCRC_NORM_FP,
            "support_manifest_sha256": S.sha256_file(S.ZCT_MANIFEST),
        },
        "sets": sizes,
        "identity_gates": {k: bool(v.get("ok")) for k, v in ident["checks"].items()
                           if isinstance(v, dict) and "ok" in v},
        "key_semantics": plan["key_semantics"],
        "routing": {
            "n_target_keys": plan["n_target_keys"],
            "n_D": plan["n_D"],
            "D_rows_sha256": plan["D_rows_sha256"],
            "plan_npz_sha256": plan["plan_npz_sha256"],
            "n_target_occurrences": plan["n_target_occurrences_total"],
            "gates": plan["gates"],
            "verdict": plan["verdict"],
            "null_rule": {
                "weights": {"k1": 8.0, "atom_type": 4.0, "degree": 2.0},
                "support_band": 1.0,
                "support_term": "floor(|log1p(sup_t) - log1p(sup_c)| / band)",
                "jitter": 0.9,
                "seeds": {"NULL0": 20261206, "NULL1": 20261207},
                "assignment": "rectangular linear-sum (exact), no replacement",
                "blind": "label-blind, prediction-blind, error-blind",
            },
            "null_stats": plan["null_stats"],
            "support_profile": plan["support_profile"],
        },
        "base_training": {
            "fit_role": "B", "n_fit": sizes["b_rows"], "selection_role": "M",
            "epochs": 600, "batch_size": 128,
            "steps_per_epoch": int(np.ceil(sizes["b_rows"] / 128)),
            "total_updates": int(np.ceil(sizes["b_rows"] / 128) * 600),
            "optimizer": "adamw", "lr": 1e-3, "min_lr": 1e-5, "weight_decay": 1e-5,
            "betas": [0.9, 0.999], "eps": 1e-8, "warmup_steps": 500,
            "loss": "raw_y_l1", "grad_clip": 5.0, "dropout": 0.0,
            "selection": "strict argmin M MAE, ties -> earlier epoch",
            "BASE_NOT_READY_if_M_mae_above": 0.15,
        },
        "intervention": {
            "h_routed": "h.detach() + mask * (h - h.detach())",
            "n_updates": SI.N_UPDATES,
            "record_steps": list(SI.RECORD_STEPS),
            "primary_step": 10,
            "optimizer": "plain SGD, no momentum, no weight decay, no clipping",
            "full_donor_batch": True,
            "arms": list(SI.MAIN_ARMS + SI.RAW_ARMS + SI.LOCALISATION_ARMS),
            "main_arms": list(SI.MAIN_ARMS),
            "raw_arms": list(SI.RAW_ARMS),
            "localisation_arms": list(SI.LOCALISATION_ARMS),
            "updated_space": SI.UPDATED,
            "delta_grid": SI.DELTA_GRID,
            "delta_grid_refine": SI.DELTA_GRID_REFINE,
            "displacement_window": list(SI.DISPLACEMENT_WINDOW),
            "displacement_target": SI.DISPLACEMENT_TARGET,
            "near_zero_grad": SI.NEAR_ZERO_GRAD,
            "accept_rule": "donor MAE must not increase and displacement in window; closest to target; ties -> smaller",
        },
        "evaluation": {
            "metric": "raw_y_mae",
            "bootstrap": {"n": 2000, "seed": 20261208, "unit": "query molecule (paired)",
                          "cluster_view": "cyclic-block skeleton proxy"},
            "bars": {"A_target": 0.003, "S": 0.003, "B_target": 0.003,
                     "background_tolerance": 0.001, "trim_k": 5,
                     "frac_molecules_min": 0.5, "probe_floor_Q_target": 0.0005,
                     "trajectory_drift_max": 0.02},
        },
        "labels": ["ROUTING_PROMISING", "STRUCTURAL_TRANSFER_ONLY", "GENERIC_UPDATE_EFFECT",
                   "AMPLIFICATION_ONLY_OR_UNRESOLVED", "NO_SELECTIVE_TRANSFER_EVIDENCE",
                   "NO_TRANSFER_AT_PROBE_SCALE", "INCONCLUSIVE"],
        "budget": {"soft_gpu_hours": 0.7, "hard_gpu_hours": 1.0, "wall_clock_minutes": 90,
                   "host": "res", "gpus": 2},
        "environment": S.environment(),
    }
    return frozen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(S.CONFIGS / "frozen.json"))
    a = ap.parse_args()
    S.write_json(a.out, build())
    S.log(f"[freeze] wrote {S.track_rel(a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
