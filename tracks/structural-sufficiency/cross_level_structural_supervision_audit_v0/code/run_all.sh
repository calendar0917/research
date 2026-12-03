#!/usr/bin/env bash
# Reproduce CLSS-v0 from the frozen protocol/config.
# CPU-only, 8 threads, no GPU.  Run from this directory.
set -euo pipefail

export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=""

PY="${PY:-/home/calendar/code/research/.venv/bin/python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-$HERE/../analysis}"

"$PY" clss_phase_a.py --dataset mollipo --out "$OUT"
"$PY" clss_phase_a.py --dataset pcqm --tag pcqm_100k --out "$OUT"
"$PY" clss_phase_a.py --dataset pcqm --tag pcqm_1m --out "$OUT"
"$PY" clss_phase_b.py --tag pcqm_1m --out "$OUT" --cases
"$PY" clss_permutation.py --tag pcqm_1m --out "$OUT"
"$PY" clss_decision.py --out "$OUT"
"$PY" clss_assemble.py --out "$OUT"
