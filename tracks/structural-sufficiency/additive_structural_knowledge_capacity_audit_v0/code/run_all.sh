#!/usr/bin/env bash
# Reproducer for additive-structural-knowledge-capacity-audit-v0.
# Local CPU only; 8 BLAS/torch threads; no GPU, no network.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY="uv run --no-sync python"
mkdir -p logs analysis/figures
$PY code/phase0_verify.py
$PY code/phaseA_fixed_knots.py
$PY code/phaseB_saturated.py
$PY code/phaseC_ridge.py
$PY code/phaseD_joint.py
$PY code/phaseE_decompose.py
$PY code/phaseE_mlp_fine.py
$PY code/sensitivity_scaling.py
$PY code/cv_folds.py
$PY code/aggregate.py
$PY code/provenance.py
$PY code/final_verify.py
