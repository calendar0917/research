#!/usr/bin/env bash
# SPBA-v0 GPU shard A — phase 0 isolation arms + unified protocol dense/GINE/R2.
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CODE=tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0/code

echo "== phase0 count scaling (legacy reader recipe) =="
python "$CODE/spba_train.py" --arm COUNT-NORM-LEGACY --legacy --tag COUNT-NORM-LEGACY
python "$CODE/spba_train.py" --arm COUNT-Z-LEGACY    --legacy --tag COUNT-Z-LEGACY

echo "== phase1 unified protocol =="
python "$CODE/spba_train.py" --arm P-COUNT  --tag P-COUNT
python "$CODE/spba_train.py" --arm P-GINE0  --tag P-GINE0
python "$CODE/spba_train.py" --arm P-GINE2  --tag P-GINE2
python "$CODE/spba_train.py" --arm P-GINE5  --tag P-GINE5
python "$CODE/spba_train.py" --arm P-R2     --tag P-R2

echo "== shard A done =="
