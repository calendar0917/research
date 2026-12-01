#!/usr/bin/env bash
# SDLG-v0 reproduction.  Two GPUs, one independent single model per process.
set -euo pipefail
cd "$(dirname "$0")/../../.."
R=tracks/structural-sufficiency/structural_distinction_learning_geometry_v0
PY=uv run python
$PY $R/code/sdlg_families.py lipo all
$PY $R/code/sdlg_families.py hiv core
$PY $R/code/gates.py
$PY $R/code/audit_raw.py
$PY $R/code/refit_replay.py

# GPU0: HIV phase R (short frozen window), then phase G (full recipe)
CUDA_VISIBLE_DEVICES=0 $PY $R/code/run_sdlg.py --dataset hiv --arm R-RAW --phase R --epochs 10
CUDA_VISIBLE_DEVICES=0 $PY $R/code/run_sdlg.py --dataset hiv --arm R-DETAIL --phase R --epochs 10
for a in G-ISO G-REAL G-NULL; do
  CUDA_VISIBLE_DEVICES=0 $PY $R/code/run_sdlg.py --dataset hiv --arm $a --phase G
done

# GPU1: Lipo phase R (short frozen window), phase V seed1, phase G (full recipe)
CUDA_VISIBLE_DEVICES=1 $PY $R/code/run_sdlg.py --dataset lipo --arm R-RAW --phase R --epochs 80
CUDA_VISIBLE_DEVICES=1 $PY $R/code/run_sdlg.py --dataset lipo --arm R-DETAIL --phase R --epochs 80
for a in V-CORE-L2 V-ALL-L2; do
  CUDA_VISIBLE_DEVICES=1 $PY $R/code/run_sdlg.py --dataset lipo --arm $a --phase V --seed 1
done
for a in G-ISO G-REAL G-NULL; do
  CUDA_VISIBLE_DEVICES=1 $PY $R/code/run_sdlg.py --dataset lipo --arm $a --phase G
done

$PY $R/code/analyze.py
