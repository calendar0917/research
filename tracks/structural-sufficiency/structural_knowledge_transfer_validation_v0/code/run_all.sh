#!/usr/bin/env bash
# Reproduce the whole round (local CPU, ~9 min at 8 BLAS threads, 0 GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
python_code() {
  uv run python "$1"
}
python_code code/phase0_verify.py
python_code code/phaseA_semantics.py
python_code code/phaseC_main.py
python_code code/phaseD_transfer.py
python_code code/phaseE_cases.py
python_code code/make_figures.py
python_code code/provenance.py
python_code code/final_verify.py
echo "done"
