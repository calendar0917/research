"""Frozen definitions for L-COMMON cross-dataset screening v0.

Round: ``common-readout-cross-dataset-v0``

One question only: does the unified common nonlinear readout that gave a clear
gain on MolLipo also predict well on PCBA and ZINC?

The readout is inherited *definition for definition* from
``common_readout_confirmation_v1/code/crc_models.py::CommonReader``::

    q  = SiLU(Linear(128, 128)(h))
    s1 = sum_v h_v
    m1 = sum_v h_v / n
    m2 = sum_v h_v^2 / n
    sq = sum_v q_v
    z  = [s1, m1, m2, sq, g, n, log1p(n)]
    y  = Linear(192, n_out)(Dropout(SiLU(Linear(z_dim, 192)(z))))

Nothing else is inherited from that round: the local encoders are the
historical, dataset-native ones (PCBA ``BSModel`` W2; ZINC ``LCRC`` arm A) with
their own prediction modules (``f``, ``rho``, attention ``readout``) removed.

Frozen, read-only inheritance (never modified, never re-defaulted):

* ``lcrc_pcba_backbone_scaling_v1/code/bs_common.py`` / ``bs_model.py`` -- the
  W2 encoder (widths, seed-0 initialisation), the historical 40-epoch scratch
  recipe and per-step cosine schedule, the data identities;
* ``lcrc_pcba_structural_gain_sprint_v1/code/sg_data.py`` -- PCBA task, frozen
  seed-0 order plan, split evaluation helpers, official OGB evaluator path;
* ``lcrc_pcba_continuation_recipe_v1/code/cc_data.py`` -- the only reader of
  the official Test label file (alignment-gated, post-freeze);
* ``zinc_local_relation_composition_v1/code/lc_common.py`` / ``lc_data.py`` /
  ``lc_models.py`` / ``lc_train.py`` -- ZINC LCRC-A encoder (atom108, S1 joint,
  S2 typed paths, bond mean, Train-only normalisation, masked-SSL atom/bond
  init), the historical per-step cosine recipe, the label-free Test cache;
* ``common_readout_confirmation_v1/code/crc_common.py`` -- only for the frozen
  readout constants, which are re-verified here rather than re-declared.

Test role of this round: ``EXPOSED_TEST_ENGINEERING_COMPARISON_SET``.  Test is
read once per dataset, after a prediction freeze, and never enters training,
normalisation, vocabulary building, checkpoint selection or configuration.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

# ---------------------------------------------------------------------------
# paths / inherited code (read-only)
# ---------------------------------------------------------------------------

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

SS = REPO / "tracks/structural-sufficiency"
BS_ROUND = SS / "lcrc_pcba_backbone_scaling_v1"
SG_ROUND = SS / "lcrc_pcba_structural_gain_sprint_v1"
CC_ROUND = SS / "lcrc_pcba_continuation_recipe_v1"
DSCR_ROUND = SS / "direct_structural_computation_recurrence_v0"
ZINC_ROUND = SS / "zinc_local_relation_composition_v1"
CRC_ROUND = SS / "common_readout_confirmation_v1"

for _p in (
    str(BS_ROUND / "code"),
    str(SG_ROUND / "code"),
    str(CC_ROUND / "code"),
    str(DSCR_ROUND / "code"),
    str(ZINC_ROUND / "code"),
    str(CODE_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bs_common as BC  # noqa: E402  (W2 widths, recipe, schedule, data identity)
import bs_model as BM  # noqa: E402  (frozen W2 encoder / constructor)
import sg_data as SD  # noqa: E402  (PCBA task, order plan, split evaluation)
import pc_metrics as MET  # noqa: E402  (masked BCE + official OGB AP)
import pc_model as PC  # noqa: E402  (PCBA collate / predict_logits)
import cc_common as CCC  # noqa: E402  (frozen Test-freeze schema of the PCBA line)
import cc_data as CCD  # noqa: E402  (official Test label reader, post-freeze)
import lc_common as LZ  # noqa: E402  (ZINC constants / IO helpers)
import lc_data as LZD  # noqa: E402  (ZINC caches, collate, normalisation)
import lc_models as LZM  # noqa: E402  (ZINC LCRC-A encoder + builder)
import lc_train as LZT  # noqa: E402  (ZINC historical recipe / evaluate)

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
RESULTS = ROUND / "results"
TESTS = ROUND / "tests"

ROUND_ID = "common-readout-cross-dataset-v0"
PROTOCOL_ID = "l-common-cross-dataset-v0"
SCHEMA_RUN = "cd-run-v1"
SCHEMA_CHECKPOINT = "cd-checkpoint-v1"
SCHEMA_CHECKS = "cd-checks-v1"
SCHEMA_FREEZE = "cd-test-freeze-v1"
SCHEMA_SUMMARY = "cd-summary-v1"
SCHEMA_MAIN = "cd-main-metrics-v1"

TEST_ROLE = "EXPOSED_TEST_ENGINEERING_COMPARISON_SET"
#: The inherited freeze schema that ``cc_data.read_official_test_labels`` gates on.
CC_SCHEMA_TEST_FREEZE = CCC.SCHEMA_TEST_FREEZE

# ---------------------------------------------------------------------------
# the frozen common readout (definition of the previous round, re-verified)
# ---------------------------------------------------------------------------

COMMON_WIDTH = 128
PRED_HIDDEN = 192
Q_WIDTH = 128


def z_dim(global_dim: int) -> int:
    """``4 * common_width + global_dim + 2`` (the frozen concatenation)."""
    return 4 * COMMON_WIDTH + int(global_dim) + 2


#: Frozen readout constants of ``common_readout_confirmation_v1``.  Importing
#: ``crc_common`` pulls the MolLipo cache paths, so the two numbers are copied
#: and re-asserted by ``cd_checks`` against that module only when it is imported.
CRC_FROZEN = {"common_width": 128, "pred_hidden": 192, "dropout": 0.10}
if (COMMON_WIDTH, PRED_HIDDEN) != (CRC_FROZEN["common_width"], CRC_FROZEN["pred_hidden"]):
    raise RuntimeError("common readout constants drifted from common_readout_confirmation_v1")

# ---------------------------------------------------------------------------
# PCBA (inherited identities)
# ---------------------------------------------------------------------------

PCBA = {
    "dataset": "ogbg-molpcba",
    "dataset_key": "pcba",
    "unit": "PCBA-COMMON-s0",
    "run_name": "pcba_common_s0",
    "n_tasks": BC.N_TASKS,
    "n_molecules": BC.N_MOLECULES,
    "n_train": BC.N_TRAIN,
    "n_valid": BC.N_VALID,
    "n_test": BC.N_TEST,
    "batch_size": BC.BATCH_SIZE,
    "steps_per_epoch": BC.STEPS_PER_EPOCH,
    "epochs": 25,
    "schedule_horizon_epochs": int(BC.TOTAL_EPOCHS),
    "total_updates": 25 * int(BC.STEPS_PER_EPOCH),
    "schedule_total_updates": int(BC.TOTAL_STEPS_40),
    "lr": float(BC.RECIPE["learning_rate"]),
    "min_lr": float(BC.RECIPE["end_lr"]),
    "warmup_start_lr": float(BC.RECIPE["warmup_start_lr"]),
    "weight_decay": float(BC.RECIPE["weight_decay"]),
    "adam_betas": list(BC.RECIPE["adam_betas"]),
    "adam_eps": float(BC.RECIPE["adam_eps"]),
    "gradient_clip": float(BC.RECIPE["gradient_clip"]),
    "dropout": float(BC.RECIPE["dropout"]),
    "precision": "fp32",
    "seed": int(BC.SEED),
    "order_seed": int(BC.SEED),
    "global_plan_sha256": "06f437299fa451e449202a990d28f3b8d101e7aec709bcd72a878c8de864b6f6",
    "encoder": "BSModel W2 (lcrc_pcba_backbone_scaling_v1 build_model('W2', seed=0))",
    "encoder_widths": {
        "atom_hidden": 256,
        "atom_out": 192,
        "bond_hidden": 320,
        "bond_out": 192,
        "stat_rank": 64,
        "local_hidden": 384,
        "local_width": 128,
    },
    "input_widths": dict(BC.FROZEN_INPUTS),
    "global_dim": int(BC.FROZEN_INPUTS["global_dim"]),
    "local_width": int(BC.config_for_scale(2)["width"]),
    "n_out": int(BC.N_TASKS),
    "reader_dropout": 0.10,
    "loss": "masked BCEWithLogits over observed entries only",
    "metric": "official OGB macro AP (ogbg-molpcba Evaluator)",
    "selection": "strictly highest Valid AP; ties keep the earlier epoch",
}

# ---------------------------------------------------------------------------
# ZINC (inherited identities)
# ---------------------------------------------------------------------------

ZINC = {
    "dataset": "zinc_subset_official",
    "dataset_key": "zinc",
    "unit": "ZINC-COMMON-s0",
    "run_name": "zinc_common_s0",
    "n_train": 10_000,
    "n_valid": 1_000,
    "n_test": 1_000,
    "batch_size": int(LZT.RECIPE["batch_size"]),
    "valid_batch_size": int(LZT.RECIPE["valid_batch_size"]),
    "steps_per_epoch": 79,
    "epochs": 600,
    "total_updates": 47_400,
    "warmup_steps": 500,
    "lr": float(LZT.RECIPE["lr"]),
    "min_lr": float(LZT.RECIPE["min_lr"]),
    "weight_decay": float(LZT.RECIPE["weight_decay"]),
    "gradient_clip": float(LZT.RECIPE["grad_clip"]),
    "dropout": 0.0,
    "seed": 0,
    "order_seed_offset": 101,
    "encoder": "LCRC-A (zinc_local_relation_composition_v1 build_model('A', norm, seed=0))",
    "global_dim": int(LZ.GLOBAL_DIM),
    "local_width": 64,
    "n_out": 1,
    "reader_dropout": 0.0,
    "atom_feat_dim": int(LZ.ATOM_FEAT_DIM),
    "bond_feat_dim": int(LZ.BOND_FEAT_DIM),
    "n_nbr_codes": int(LZ.N_NBR_CODES),
    "n_path_codes": int(LZ.N_PATH_CODES),
    "loss": "raw-y L1",
    "metric": "official Valid/Test raw-y MAE",
    "selection": "strictly lowest Valid MAE; ties keep the earlier epoch",
    "ssl": {
        "loaded_modules": ["atom_encoder", "bond_encoder"],
        "frozen": False,
        "note": "masked-SSL initialisation only; no supervised historical weights",
    },
}

DATASETS: dict[str, dict[str, Any]] = {"pcba": PCBA, "zinc": ZINC}

#: Z-dim / parameter expectations derived from the frozen definition (not tuned).
for _d in (PCBA, ZINC):
    _d["z_dim"] = z_dim(_d["global_dim"])
    _d["reader_parameters"] = (
        Q_WIDTH * Q_WIDTH
        + Q_WIDTH
        + _d["z_dim"] * PRED_HIDDEN
        + PRED_HIDDEN
        + PRED_HIDDEN * _d["n_out"]
        + _d["n_out"]
    )
PCBA["expected_s1_width"] = COMMON_WIDTH
ZINC["expected_s1_width"] = COMMON_WIDTH

#: Fixed probe sizes / tolerances for the pre-training checks.
CHECK_PROBE = {
    "n_graphs": 8,
    "train_steps": 3,
    "atol": 2e-5,
    "rtol": 2e-4,
    "atol_predict": 5e-5,
}

# ---------------------------------------------------------------------------
# historical performance references (read, never retrained)
# ---------------------------------------------------------------------------

HISTORICAL = {
    "pcba": {
        "source": "direct_structural_computation_recurrence_v0/REPORT.md (25-epoch prefix, seed 0)",
        "W2": {"best_valid_ap": 0.265272856, "test_ap_at_best": 0.253616292},
        "FIXED1": {"best_valid_ap": 0.275847, "test_ap_at_best": 0.257001},
        "DYNAMIC": {"best_valid_ap": 0.275064, "test_ap_at_best": 0.262226},
    },
    "zinc": {
        "source": "zinc_local_relation_composition_v1/REPORT.md + structural_contrast_supervision_v0",
        "LCRC_A_seed0": {"best_valid_mae": 0.076582, "test_mae": 0.066782},
        "LCRC_A_seed0_scs_base": {"best_valid_mae": 0.078903},
        "DCC_L_seed0": {"best_valid_mae": 0.078537},
        "DCC_L_four_seed_mean": {"best_valid_mae": 0.075990},
    },
}

#: Descriptive-only reference thresholds (never used for an automatic decision).
REFERENCE_BANDS = {
    "pcba": {"attention_worthy_best_valid_ap": 0.2703, "strong_best_valid_ap": 0.2758},
    "zinc": {"attention_worthy_best_valid_mae": 0.073, "strong_best_valid_mae": 0.070},
}

BUDGET = {
    "gpu_target_hours": 2.2,
    "gpu_hard_hours": 3.0,
    "wall_hard_hours": 2.0,
    "max_concurrent_gpus": 2,
    "pool_pcba": "res-gpu0",
    "pool_zinc": "res-gpu1",
}

# ---------------------------------------------------------------------------
# IO helpers (thin wrappers over the inherited, already-audited helpers)
# ---------------------------------------------------------------------------

utcnow = BC.utcnow
write_json = BC.write_json
read_json = BC.read_json
sha256_file = BC.sha256_file
sha256_bytes = BC.sha256_bytes
sha256_int64 = BC.SC.sha256_int64
track_rel = BC.track_rel
log = BC.log
environment = BC.environment
seed_everything = BC.seed_everything
capture_rng_state = BC.capture_rng_state
rng_state_hashes = BC.rng_state_hashes
git_commit = BC.git_commit
git_state = BC.git_state
host_facts = BC.host_facts
gpu_occupancy = BC.gpu_occupancy
gpu_peak = BC.gpu_peak
scheduled_lr = BC.scheduled_lr
_json_default = BC._json_default


def requires_cuda(device: Any) -> None:
    import torch

    if getattr(device, "type", str(device)) == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested {device} but torch.cuda.is_available() is False")


def array_sha256(arr: np.ndarray, dtype: str = "float32") -> str:
    return sha256_bytes(np.ascontiguousarray(np.asarray(arr), dtype=np.dtype(dtype)).tobytes())


def state_fingerprint(state: Mapping[str, Any]) -> str:
    """Order-stable SHA256 of a state dict (tensor names + bytes)."""
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key]
        h.update(key.encode())
        if hasattr(value, "detach"):
            arr = np.ascontiguousarray(value.detach().cpu().numpy())
            h.update(str(arr.dtype).encode())
            h.update(str(arr.shape).encode())
            h.update(arr.tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def sub_state(model: Any, prefix: str) -> dict[str, Any]:
    return {k[len(prefix):]: v for k, v in model.state_dict().items() if k.startswith(prefix)}


def parameter_breakdown(model: Any, *, encoder_prefix: str = "encoder.") -> dict[str, int]:
    total = int(sum(p.numel() for p in model.parameters()))
    encoder = int(
        sum(p.numel() for n, p in model.named_parameters() if n.startswith(encoder_prefix))
    )
    reader = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("reader.")))
    return {
        "n_parameters": total,
        "encoder_params": encoder,
        "reader_params": reader,
        "n_parameter_tensors": int(len(list(model.parameters()))),
    }


def removed_prediction_keys(model: Any) -> list[str]:
    """Any surviving parameter whose name belongs to a removed prediction head."""
    bad = []
    for name, _ in model.named_parameters():
        tail = name.split("encoder.", 1)[-1]
        if tail.startswith(("f.", "rho.", "readout.")):
            bad.append(name)
    return bad


__all__ = [
    "ANALYSIS",
    "BC",
    "BM",
    "BS_ROUND",
    "BUDGET",
    "CCD",
    "CCC",
    "CC_SCHEMA_TEST_FREEZE",
    "CC_ROUND",
    "CHECK_PROBE",
    "CODE_DIR",
    "COMMON_WIDTH",
    "CONFIGS",
    "CRC_FROZEN",
    "CRC_ROUND",
    "DATASETS",
    "DSCR_ROUND",
    "HISTORICAL",
    "LZD",
    "LZM",
    "LZT",
    "LZ",
    "MET",
    "PC",
    "PCBA",
    "PRED_HIDDEN",
    "PROTOCOL_ID",
    "Q_WIDTH",
    "REFERENCE_BANDS",
    "REPO",
    "RESULTS",
    "ROUND",
    "ROUND_ID",
    "RUNS",
    "SCHEMA_CHECKPOINT",
    "SCHEMA_CHECKS",
    "SCHEMA_FREEZE",
    "SCHEMA_MAIN",
    "SCHEMA_RUN",
    "SCHEMA_SUMMARY",
    "SD",
    "SG_ROUND",
    "SS",
    "TESTS",
    "TEST_ROLE",
    "TRACK",
    "ZINC",
    "ZINC_ROUND",
    "array_sha256",
    "capture_rng_state",
    "environment",
    "git_commit",
    "git_state",
    "gpu_occupancy",
    "gpu_peak",
    "host_facts",
    "log",
    "parameter_breakdown",
    "read_json",
    "removed_prediction_keys",
    "requires_cuda",
    "rng_state_hashes",
    "scheduled_lr",
    "seed_everything",
    "sha256_bytes",
    "sha256_file",
    "sha256_int64",
    "state_fingerprint",
    "sub_state",
    "track_rel",
    "utcnow",
    "write_json",
    "z_dim",
]
