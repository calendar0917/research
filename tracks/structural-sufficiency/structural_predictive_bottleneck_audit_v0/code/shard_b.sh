#!/usr/bin/env bash
# SPBA-v0 GPU shard B — RICE limbs + R2 mechanism retraining.
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CODE=tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0/code

echo "== phase1 RICE =="
python "$CODE/spba_train.py" --arm P-RICE-RAW --tag P-RICE-RAW
python "$CODE/spba_train.py" --arm P-RICE-CUM --tag P-RICE-CUM

echo "== phase4 R2 mechanism retraining =="
python "$CODE/spba_train.py" --arm R2-EARLY  --tag R2-EARLY
python "$CODE/spba_train.py" --arm R2-UNBIND --tag R2-UNBIND

echo "== shard B done =="
