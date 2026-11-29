#!/usr/bin/env bash
# Route B role-field readers on one GPU (frozen recipe, per-landmark projection reader).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
CODE=tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0/code
for arm in B-ATOM B-ROLE-A B-ROLE-C B-ROLE-C-ERASE; do
  echo "=== $arm"
  python "$CODE/phase4_train.py" --arm "$arm" --epochs 240 --device cuda --threads 8
done
