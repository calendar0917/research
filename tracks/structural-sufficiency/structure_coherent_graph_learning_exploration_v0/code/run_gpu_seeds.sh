#!/usr/bin/env bash
# Post-hoc seed-variability diagnostic (NOT a registered arm): repeats selected arms at seeds
# 1 and 2 to quantify training-seed spread.  Results land in runs/lipo_seed<seed>/.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
CODE=tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0/code
for seed in 1 2; do
  for arm in A-A-MOTIF-MLP B-ROLE-C; do
    echo "=== seed $seed $arm"
    python "$CODE/phase4_train.py" --arm "$arm" --epochs 240 --device cuda --threads 8 \
      --seed "$seed" --out "$PWD/tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0/runs/lipo_seed$seed"
  done
done
