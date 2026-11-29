#!/usr/bin/env bash
# Route A readers on one GPU (frozen recipe, 240 epochs, D_fit fit only).
set -euo pipefail
cd "$(dirname "$0")/../../../.."   # repository root
CODE=tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0/code
for arm in A-BAG-MLP A-ATOM-MLP A-A-MOTIF-MLP A-C-MOTIF-MLP COUNT-MLP; do
  echo "=== $arm"
  python "$CODE/phase4_train.py" --arm "$arm" --epochs 240 --device cuda --threads 8
done
