#!/usr/bin/env bash
# SUCB-v0 pipeline.  bash code/run_all.sh <stage>
#   phase0    verification + coverage (CPU)
#   phaseA    A-INV-MEAN / A-INV-NORM direct-count MLPs (GPU; parallel pools)
#   ridge     B-FROZEN / B-ALL / B-ORIGINAL / B-RECURSIVE + sensitivity (CPU)
#   phaseC    C-FREE-TABLE conditional free-table arm (GPU)
#   phaseD    exact signature ridge + matched EARLY/LOCAL vector pair (CPU/GPU)
#   analysis  metrics, paired contrasts, branch decisions, run manifest (CPU)
#   all       phase0 -> phaseA -> ridge -> phaseC -> phaseD -> analysis
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CODE=tracks/structural-sufficiency/structural_unit_content_bottleneck_v0/code
STAGE="${1:-all}"
DEVICE="${DEVICE:-cuda}"
p0() { python "$CODE/phase0_verify.py"; }
pa() {
  python "$CODE/sucb_mlp.py" --arm A-INV-MEAN --device "$DEVICE"
  python "$CODE/sucb_mlp.py" --arm A-INV-NORM --device "$DEVICE"
  # conditional Phase-B arm, run only if the ALL ridge gate fires
  if [ "${RUN_ALL_NORM:-0}" = "1" ]; then
    python "$CODE/sucb_mlp.py" --arm A-ALL-NORM --device "$DEVICE"
  fi
}
pr() { python "$CODE/phaseB_ridge.py"; }
pc() { python "$CODE/phaseC_table.py"; }
pd() {
  python "$CODE/phaseD_signature.py"
  python "$CODE/phaseD_vector.py" --kind early --device "$DEVICE"
  python "$CODE/phaseD_vector.py" --kind local --device "$DEVICE"
}
an() { python "$CODE/analysis_final.py"; }
case "$STAGE" in
  phase0) p0 ;;
  phaseA) pa ;;
  ridge) pr ;;
  phaseC) pc ;;
  phaseD) pd ;;
  analysis) an ;;
  all) p0; pa; pr; pc; pd; an ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
