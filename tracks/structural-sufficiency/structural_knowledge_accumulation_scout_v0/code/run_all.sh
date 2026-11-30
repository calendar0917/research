#!/usr/bin/env bash
# SKAG-Scout-v0 — reproducible runner.
#
# Local CPU (phase 0 assets, Route A, analysis):
#   uv run --project <repo> python code/phase0_hiv_assets.py
#   uv run --project <repo> python code/routeA_matched.py
#   uv run --project <repo> python code/analysis_hiv.py
#   uv run --project <repo> python code/verify_all.py
#
# Remote A100 (Route B), from the repository root after `rr deploy res`:
#   rr run res skag-hiv-assets --pool res-local --result tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/data \
#     -- python tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/code/phase0_hiv_assets.py
#   rr run res skag-hiv-frozen --pool res-gpu0 --gpus 1 \
#     --result tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/runs/hiv-frozen \
#     -- python tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/code/routeB_train.py --arm FROZEN --epochs 50 --out-dir hiv-frozen
#   rr run res skag-hiv-all --pool res-gpu1 --gpus 1 \
#     --result tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/runs/hiv-all \
#     -- python tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/code/routeB_train.py --arm ALL --epochs 50 --out-dir hiv-all
#   # conditional, only if the core contrast is complete and time remains:
#   rr run res skag-hiv-supported --pool res-gpu0 --gpus 1 \
#     --result tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/runs/hiv-supported \
#     -- python tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0/code/routeB_train.py --arm SUPPORTED --epochs 50 --out-dir hiv-supported
#   rr pull skag-hiv-frozen ; rr pull skag-hiv-all ; rr pull skag-hiv-supported
#
# This script never launches the night-time long run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
R="$ROOT/tracks/structural-sufficiency/structural_knowledge_accumulation_scout_v0"
PY="uv run --project $ROOT python"

$PY "$R/code/phase0_hiv_assets.py"
$PY "$R/code/routeA_matched.py"
$PY "$R/code/analysis_hiv.py"
$PY "$R/code/verify_all.py"
