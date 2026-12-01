"""SDLG-v0 shared paths/provenance.  Reuses the frozen ASKL-v0 data layer.

The ASKL-v0 tree is read-only for this round; its verified data bundles and
canonicalisation helpers are imported, not copied.
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
ASKL = SS / "adaptive_structural_knowledge_learning_v0"

if str(ASKL / "code") not in sys.path:
    sys.path.insert(0, str(ASKL / "code"))

import asrl_common as K  # noqa: E402
import asrl_data as D  # noqa: E402

RUNS = ROUND / "runs"
ASKL_RUNS = ASKL / "runs"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
ROUND_ID = "structural-distinction-learning-geometry-v0"
N_BOOT = 1000
SEED = 0
GROUP_LAMBDA = 0.003
HIDDEN = K.HIDDEN
DROPOUT = K.DROPOUT
RECIPE = K.RECIPE
FIXED_EPOCHS = K.FIXED_EPOCHS
STATE_FULL, STATE_MID, STATE_COARSE = K.STATE_FULL, K.STATE_MID, K.STATE_COARSE
STATE_PROBS_3, STATE_PROBS_2 = K.STATE_PROBS_3, K.STATE_PROBS_2
bce = K.bce
mse_skill = K.mse_skill
GROUP_RATIO = 3.0

write_json = K.write_json
write_csv = K.write_csv
read_json = K.read_json
sha256_file = K.sha256_file
array_sha256 = K.array_sha256
rel = K.rel
rmse = K.rmse
mae = K.mae
spearman = K.spearman
auc_ap = K.auc_ap
sigmoid = K.sigmoid
ClusterBootstrap = K.ClusterBootstrap
git_state = K.git_state
environment = K.environment
size_block = __import__("asrl_model").size_block

# the only parameterisation dispatch definition in this round
def parameterisation_kwargs(spec: dict) -> dict:
    return {"raw": spec.get("parameterisation") == "raw"}
