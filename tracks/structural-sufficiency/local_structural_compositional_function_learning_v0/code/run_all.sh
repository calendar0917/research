#!/usr/bin/env bash
# LSCF-v0 pipeline.
#   bash code/run_all.sh <stage>
# stages
#   phase0    data / frozen-asset / inventory / invariance gates (CPU)
#   phaseA    frozen GINE readers + end-to-end A-GINE2 pair (GPU)
#   phaseB    frozen R2 readers + end-to-end B-R2 pair (GPU)
#   phaseC    C1/C2/C3 real-structure arms (GPU)
#   phaseE    fair shallow-vocabulary ridge control (CPU)
#   phaseD    conditional K=4 local response (only if triggered)
#   analysis  contrasts / signature support / trace / cases / figures (CPU)
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CODE=tracks/structural-sufficiency/local_structural_compositional_function_learning_v0/code
STAGE="${1:-all}"
run_phase0() { python "$CODE/phase0_verify.py"; }
run_phaseA() { python "$CODE/phaseA.py" --device "${DEVICE:-cuda}"; }
run_phaseB() { python "$CODE/phaseB.py" --device "${DEVICE:-cuda}"; }
run_phaseC() { python "$CODE/phaseC.py" --device "${DEVICE:-cuda}"; }
run_phaseE() { python "$CODE/phaseE_ridge.py"; }
run_phaseD() { python "$CODE/phaseD.py" --device "${DEVICE:-cuda}"; }
run_analysis() { python "$CODE/analysis_final.py"; python "$CODE/make_figures.py"; }
case "$STAGE" in
  phase0) run_phase0 ;;
  phaseA) run_phaseA ;;
  phaseB) run_phaseB ;;
  phaseC) run_phaseC ;;
  phaseE) run_phaseE ;;
  phaseD) run_phaseD ;;
  analysis) run_analysis ;;
  all) run_phase0; run_phaseA; run_phaseB; run_phaseC; run_phaseE; run_analysis ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
