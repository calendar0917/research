"""Round-local paths for the seed-1 confirmation round.

Everything scientific is imported **read-only** from the frozen v0 round:
``pst_common`` already puts the historical ``pit_*`` / ``zct_*`` / ``ad_*`` /
``ad2_*`` code on ``sys.path``.  This module only re-points the *output*
directories at ``partial_structural_supervision_confirmation_v1`` and keeps the
v0 cache/analysis as read-only input.

No file in a historical round is written by any code here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_HERE = Path(__file__).resolve().parent
CODE_DIR = _HERE
ROUND = _HERE.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

V0 = TRACK / "partial_structural_supervision_transfer_v0"
if str(V0 / "code") not in sys.path:
    sys.path.insert(0, str(V0 / "code"))

import pst_common as B  # noqa: E402  (inserts all historical code paths)
import ad_common as AC  # noqa: E402

P3_SSL_S0 = AC.P3_SSL_S0

# Re-export the frozen constants/helpers, then override the round-local paths.
for _name in dir(B):
    if not _name.startswith("_"):
        globals()[_name] = getattr(B, _name)

# ``pst_common`` also exports ``CODE_DIR`` / ``ROUND`` / ``TRACK`` / ``REPO`` /
# ``ANALYSIS`` / ``RUNS`` / ``CACHE``; restore the round-local values after the
# re-export (using the pre-import ``_HERE`` so the loop cannot shadow it).
CODE_DIR = _HERE
ROUND = _HERE.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

ROUND_ID = "partial-structural-supervision-confirmation-v1"
TRACK_ID = "structural-sufficiency"

# explicit aliases (also keeps static analysis happy after the dynamic re-export)
utcnow = B.utcnow
log = B.log
sha256_file = B.sha256_file
sha256_array = B.sha256_array
index_hash = B.index_hash
json_dump = B.json_dump
json_load = B.json_load
repo_rel = B.repo_rel
git_state = B.git_state
env_state = B.env_state
boundary = B.boundary
atomic_save_npz = B.atomic_save_npz
require = B.require
array_content_hashes = B.array_content_hashes
SEED = 1
V0_SEED = 0

V0_ANALYSIS = V0 / "analysis"
V0_RUNS = V0 / "runs"
V0_CODE = V0 / "code"

#: read-only input cache (the frozen v0 cache); the remote copy is byte-identical
CACHE = V0 / "cache"
ANALYSIS = ROUND / "analysis"
RUNS = ROUND / "runs"
CONFIGS = ROUND / "configs"
TESTS = ROUND / "tests"

SUPPORT_AUDIT = CACHE / "support_audit.json"
if not SUPPORT_AUDIT.exists():
    SUPPORT_AUDIT = V0_ANALYSIS / "support_audit.json"

PARTIAL_DEFINITIONS = CACHE / "partial_definitions.json"
if not PARTIAL_DEFINITIONS.exists():
    PARTIAL_DEFINITIONS = V0_ANALYSIS / "partial_definitions.json"

DONOR_SELECTION = CACHE / "donor_selection.npz"
PARTIAL_ENVS = CACHE / "partial_envs.npz"

V0_ANALYSIS_JSON = V0_ANALYSIS / "analysis.json"
V0_PRED_DIR = V0_ANALYSIS / "predictions"
V0_PREDICTIONS_FREEZE = V0_ANALYSIS / "predictions_freeze.json"
V0_RUNS_DIR = V0_RUNS

#: Pinned identities of the reused seed-0 assets (recorded from the committed
#: v0 artefacts; the preflight re-hashes everything).
EXPECTED_DONOR_SELECTION_SHA256 = (
    "147d8d5f9b49f425de7a1805649c60c9663e6932d12152dddbf18efaaaf9a413"
)
EXPECTED_PARTIAL_ENVS_SHA256 = (
    "6789015386662da564152a32b805c5669835aead7c18b9a3b575e7376a60923f"
)
EXPECTED_AUDIT_CANONICAL_SHA256 = (
    "4fdc2b8e78e0ae00116b62d71a725f7bc78b9c21d4c911060c237eb9f4d18504"
)
EXPECTED_SSL_SHA256 = (
    "006fabc11efede091420fc2126ef2ef1c46cb3948ab91648a96843c0352bfa97"
)
EXPECTED_INIT_S0 = (
    "21963b431329532f7b2411845c06e00eece54d0ddbb64774a63719b791716a30"
)
EXPECTED_INIT_S1 = (
    "750be5617519904b9cacf3df6168f29a50cf47cb2e8417ff620a8d477d0e3694"
)
EXPECTED_B0_SHA256 = (
    "d04897b294b0e41ec328c5f7ae117bed00bb8e870e284bb8a1db88459b468425"
)
EXPECTED_D_PART_SHA256 = (
    "6f923aefe97b602de77d68bfc5a86243eae878a2e6eb6485e6b0c8bdde38c087"
)
EXPECTED_D_CONTROL_SHA256 = (
    "6fec215c92220989c0ce8df655101683fefb1483288818a427cba707cbb8f65c"
)
EXPECTED_MONITOR_SHA256 = (
    "b075393af9a3efa4a56e7de764187bdce4abfc2c6419e39e2adfd75b7e5e31ca"
)
EXPECTED_TRAIN_LABELS_SHA256 = (
    "f0222d20f99c63e54c182a772824f34a570665e9d774eab5cf3407824435d30e"
)
EXPECTED_MEDIAN_RH = 1.7779712842516162
EXPECTED_EVALUABLE_KEYS = 85
EXPECTED_FRACTION_RH_GT1 = 84.0 / 85.0
EXPECTED_SIZES = {"B0": 6647, "F_PART": 7098, "F_CONTROL": 7098,
                  "n_pairs": 451, "q_target": 350, "q_background": 650,
                  "M": 1000, "U": 7549}


def round_paths() -> dict[str, Any]:
    return {
        "round": repo_rel(ROUND),
        "analysis": repo_rel(ANALYSIS),
        "cache_readonly": repo_rel(CACHE),
        "runs": repo_rel(RUNS),
        "v0_round": repo_rel(V0),
        "v0_analysis": repo_rel(V0_ANALYSIS),
    }


def train_labels() -> np.ndarray:
    """Training labels only, without holding the ~820 MB P3 cache in RAM.

    A 10,000-float sidecar is cached in this round's (git-ignored) analysis
    directory; its raw-byte SHA256 is checked against the v0 training record.
    """
    import torch

    sidecar = ANALYSIS / "train_labels.npy"
    if sidecar.exists():
        y = np.load(sidecar)
    else:
        full = torch.load(REPO / "tracks/structural-sufficiency/zinc_arch_discovery_v1/cache/ad_train.pt",
                          map_location="cpu", weights_only=False, mmap=True)
        y = np.asarray(full["labels"], dtype=np.float32).copy()
        del full
        ANALYSIS.mkdir(parents=True, exist_ok=True)
        np.save(sidecar, y)
    got = sha256_array(np.asarray(y))
    require(got == EXPECTED_TRAIN_LABELS_SHA256,
            f"train labels changed: {got[:16]} != {EXPECTED_TRAIN_LABELS_SHA256[:16]}")
    return np.asarray(y, dtype=np.float64)


def canonical_audit_digest(audit: Mapping[str, Any]) -> str:
    """Digest of the scientific audit content (volatile fields excluded)."""
    import hashlib
    import json

    volatile = {"created_utc", "git", "runtime_seconds"}
    norm = {k: v for k, v in audit.items() if k not in volatile}
    return hashlib.sha256(json.dumps(norm, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()
