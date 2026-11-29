#!/usr/bin/env bash
# Route A enhancement arms: frozen COUNT design concatenated with each reference family.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
CODE=tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0/code
for arm in COUNT+BAG-MLP COUNT+ATOM-MLP COUNT+CMOTIF-MLP; do
  echo "=== $arm"
  python "$CODE/phase4_train.py" --arm "$arm" --epochs 240 --device cuda --threads 8
done
