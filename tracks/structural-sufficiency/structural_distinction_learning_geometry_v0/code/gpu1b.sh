#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
R=tracks/structural-sufficiency/structural_distinction_learning_geometry_v0
for a in G-REAL G-NULL; do
  uv run python $R/code/run_sdlg.py --dataset lipo --arm $a --phase G
done
