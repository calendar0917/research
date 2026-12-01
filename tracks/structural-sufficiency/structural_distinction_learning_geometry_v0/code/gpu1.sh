#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
R=tracks/structural-sufficiency/structural_distinction_learning_geometry_v0
for a in R-RAW R-DETAIL; do
  uv run python $R/code/run_sdlg.py --dataset lipo --arm $a --phase R
done
for a in V-CORE-L2 V-ALL-L2; do
  uv run python $R/code/run_sdlg.py --dataset lipo --arm $a --phase V --seed 1
done
for a in G-ISO G-REAL G-NULL; do
  uv run python $R/code/run_sdlg.py --dataset lipo --arm $a --phase G
done
