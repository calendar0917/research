"""Shared constants, frozen thresholds and provenance helpers.

Round: ``pcba-zero-target-support-transfer-v1``.

The predecessor round's implementation is imported read-only (its module-level
path constants point at the predecessor / historical artefacts).  Nothing in
this round writes into a historical directory.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROUND_ID = "pcba-zero-target-support-transfer-v1"
TRACK_ID = "structural-sufficiency"
SEED = 0

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

PRIOR = TRACK / "pcba_structural_identity_transfer_pilot_v0"
PRIOR_CODE = PRIOR / "code"
if str(PRIOR_CODE) not in sys.path:
    sys.path.insert(0, str(PRIOR_CODE))

import pit_common as PC  # noqa: E402  (predecessor paths + IO helpers)
import pit_eval as PE  # noqa: E402,F401
import pit_model as PM  # noqa: E402,F401
import pit_prep as PP  # noqa: E402,F401
import pit_structure as PS  # noqa: E402,F401
import pit_transfer as PT  # noqa: E402,F401

ANALYSIS = ROUND / "analysis"
CACHE = ROUND / "cache"
RUNS = ROUND / "runs"
TESTS = ROUND / "tests"

N_TASKS = PC.N_TASKS
N_MOLECULES = PC.N_MOLECULES
SPLIT_SIZES = PC.SPLIT_SIZES
N_TRAIN = SPLIT_SIZES["train"]
N_VALID = SPLIT_SIZES["valid"]
N_SIZE = PC.N_SIZE
WIDTH = PM.WIDTH
S2_BASE = 147  # predecessor vocab: A 16 + S1 131; checked against the rebuilt vocab

#: The frozen target recipe of the predecessor (only the target-arm fields are
#: used; SOURCE fields are carried along unchanged as provenance).
TARGET_RECIPE = {
    "seed": SEED,
    "epochs": 15,
    "batch_size": 1024,
    "optimizer": "AdamW",
    "peak_lr": 1e-3,
    "min_lr": 1e-4,
    "weight_decay": 1e-3,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "grad_clip": 5.0,
    "dtype": "float32",
    "tf32": False,
    "loss": "masked observed-entry BCEWithLogitsLoss (mean over observed entries)",
    "warmup_steps": "one epoch, linear 1e-4 -> 1e-3",
    "scheduler": "per-step cosine 1e-3 -> 1e-4 after warmup",
    "checkpoints": [1, 5, 10, 15],
    "head_init": "xavier_uniform seed0, bias 0",
}

#: Predecessor asset identities (recorded in its committed analysis bundle).
EXPECTED = {
    "split_json_sha256": "581712293885237e3acd63f03680b13c405029ae9f9963674a5477749f576263",
    "label_artifact_sha256": "5c3b5fbe642d80113522832fe01090097b860010868c59f8696bc247d5027d01",
    "vocab_dim": 716,
    "vocab_family_keys_sha256": {
        "A": "f23d672bb9b341f9afa8498423b75deb80e726145969391d4b9392464c2298ee",
        "S1": "9bcc7f1955ffff329762bc991a9887a7ce517d4320596982f1bf7971d02bdd49",
        "S2": "e9110946cb66c7dc71ea54251098c1bc7d4933746d8491fa8465460f8aa54d87",
    },
    "struct_csr_identity_sha256": "b4434bf09407e243a730b9a4b0c9e7d1ce594f377976804d432b2816a8a32e8b",
    "scaler_sha256": "20451a133a7420d8cf71e683e5e0f631948a739ef14da6eb595336775b00c35f",
    "supervision_source_sha256": "ede4add76feb6e92e3d2fa998795d648c967d98ed2a12637e982e8a2f02f0713",
    "supervision_target_sha256": "43e847092a73c84e780bb958defa8fac3d78f4124b349f1994d95e49bc4c8219",
    "label_budget_rows_sha256": "9f28c1448578515ec02b109f9e7d0c035173093c74ca8183a007a145778a5e8c",
    "e_source_sha256": "7743bdd30d9be91b3681269f0ce980f029aa40ee65fe5087b6d07f2c35125822",
    "e_source_file_sha256": "6281bb93114e2b4c40f3b2177495f507d885f51516c11f09ea59f260829e270d",
    "e_init_sha256": "97fe30b3152080218256332164d6b1fef7463c5ad466275f0a7d287c2d08f625",
    "permutation_sha256": "826894a5d5198eece9cdee92b8f1bce69c71abce04010bfd9e783e65f63aaf46",
    "e_null_sha256": "d605cba6514f5c069fe8dba723fbf538bdcf548f861f3fdd14a99ff897f5a4de",
    "e_null_file_sha256": "3a95b3a47e9e84e89af69d8221286f3b4850b3fb3caf20d9c26bdc16aae89936",
    "head_weight_init_sha256": "0d98e31d160a4f47d77b80d94e9d3739ce52e11e483a056306783eecfb2c38c3",
    "head_bias_init_sha256": "f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b",
}

#: H selection thresholds (frozen; PROTOCOL §3).
H_FRAC_LO = 0.10
H_FRAC_HI = 0.30
H_FRAC_TARGET = 0.20
H_MIN_SOURCE_SUPPORT = 100
H_MIN_MEDIAN_MASS = 0.05
H_MIN_TASKS_COND4 = 12
H_COND4_MIN_POS = 10
H_COND4_MIN_NEG = 100
H_KEEP_MIN_POS = 25
H_KEEP_MIN_NEG = 500

#: Primary evaluation thresholds (frozen; PROTOCOL §8).
EVAL_MIN_POS = 20
EVAL_MIN_NEG = 20
EVAL_MIN_TASKS = 8
MASS_STRATA = ((0.0, 0.05), (0.05, 0.10), (0.10, float("inf")))

#: Decision threshold (frozen; PROTOCOL §9).
DECISION_MIN_DELTA = 0.005

PRIOR_PATHS = {
    "analysis": PRIOR / "analysis",
    "checkpoints": PRIOR / "analysis" / "checkpoints",
    "vocab": PRIOR / "analysis" / "vocab.json",
    "scaler": PRIOR / "analysis" / "scaler.json",
    "permutation_audit": PRIOR / "analysis" / "permutation_audit.json",
    "e_source": PRIOR / "analysis" / "checkpoints" / "E_source.pt",
    "e_null": PRIOR / "analysis" / "checkpoints" / "E_null.pt",
    "permutation": PRIOR / "analysis" / "checkpoints" / "permutation.npy",
    "prep_identity": PRIOR / "analysis" / "prep_identity.json",
    "label_budget": PRIOR / "analysis" / "label_budget.json",
    "label_budget_rows": PRIOR / "analysis" / "label_budget_rows.npz",
    "selftest": PRIOR / "analysis" / "selftest.json",
}

# --- thin re-exports so downstream modules only import zst_common ------------
utcnow = PC.utcnow
log = PC.log
sha256_file = PC.sha256_file
sha256_array = PC.sha256_array
index_hash = PC.index_hash
json_dump = PC.json_dump
json_load = PC.json_load
repo_rel = PC.repo_rel
git_state = PC.git_state
env_state = PC.env_state
atomic_save_npz = PC.atomic_save_npz
boundary = PC.boundary


def round_paths() -> dict[str, Any]:
    return {
        "round": repo_rel(ROUND),
        "analysis": repo_rel(ANALYSIS),
        "cache": repo_rel(CACHE),
        "runs": repo_rel(RUNS),
    }
