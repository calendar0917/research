#!/usr/bin/env bash
# SPBA-v0 analysis shard (CPU-heavy, no formal training).
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CODE=tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0/code

python "$CODE/phase1_count_scaling.py"
python "$CODE/phase2_gine_layers.py"
python "$CODE/phase3_recursive_keys.py"
python "$CODE/phase4_r2_binding.py"
python "$CODE/phase5_rice.py"
echo "== analysis shard done =="
