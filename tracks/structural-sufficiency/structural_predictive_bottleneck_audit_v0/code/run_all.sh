#!/usr/bin/env bash
# SPBA-v0 full pipeline.
#
#   bash code/run_all.sh <stage>
#
# stages
#   phase0        data / asset / historical / frozen-replay verification
#   counts        COUNT-NORM-LEGACY vs COUNT-Z-LEGACY isolation experiment
#   shard-a       unified protocol: P-COUNT, P-GINE0/2/5, P-R2
#   shard-b       unified protocol: P-RICE-RAW/CUM, R2-EARLY, R2-UNBIND
#   phase2        GINE layer audit (needs P-GINE5)
#   phase3        recursive computation identity audit (needs P-GINE5 + phase2)
#   phase4        R2 binding audit (needs P-R2)
#   phase5        RICE factorisation audit (needs P-RICE-CUM)
#   phase6        predictive-gap decomposition (needs the main arms)
#   phase7        support stratification (needs the main arms)
#   phase8        cross-fitting (needs the main arms)
#   analysis      phase4..phase8 in order
#   all           everything that can run in one process, in order
#
# Only `shard-a` and `shard-b` need a GPU; everything else runs on CPU.
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$ROOT"
CODE=tracks/structural-sufficiency/structural_predictive_bottleneck_audit_v0/code
STAGE="${1:-all}"

run_phase0()  { python "$CODE/phase0_verify.py"; }
run_counts()  {
  python "$CODE/spba_train.py" --arm COUNT-NORM-LEGACY --legacy --tag COUNT-NORM-LEGACY
  python "$CODE/spba_train.py" --arm COUNT-Z-LEGACY    --legacy --tag COUNT-Z-LEGACY
}
run_shard_a() { bash "$CODE/shard_a.sh"; }
run_shard_b() { bash "$CODE/shard_b.sh"; }
run_phase2()  { python "$CODE/phase2_gine_layers.py"; }
run_phase3()  { python "$CODE/phase3_recursive_keys.py"; }
run_phase4()  { python "$CODE/phase4_r2_binding.py"; }
run_phase5()  { python "$CODE/phase5_rice.py"; }
run_phase6()  { python "$CODE/phase6_gain.py"; }
run_phase7()  { python "$CODE/phase7_support.py"; }
run_phase8()  { python "$CODE/phase8_crossfit.py" "$@"; }
run_figs()    { python "$CODE/make_figures.py"; }

case "$STAGE" in
  phase0)   run_phase0 ;;
  counts)   run_counts ;;
  shard-a)  run_shard_a ;;
  shard-b)  run_shard_b ;;
  phase2)   run_phase2 ;;
  phase3)   run_phase3 ;;
  phase4)   run_phase4 ;;
  phase5)   run_phase5 ;;
  phase6)   run_phase6 ;;
  phase7)   run_phase7 ;;
  phase8)   run_phase8 ;;
  analysis) run_phase2; run_phase3; run_phase4; run_phase5; run_phase6; run_phase7 ;;
  figs)     run_figs ;;
  all)      run_phase0; run_shard_a; run_shard_b; run_phase2; run_phase3
            run_phase4; run_phase5; run_phase6; run_phase7 ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
echo "[run_all] stage '$STAGE' complete"
