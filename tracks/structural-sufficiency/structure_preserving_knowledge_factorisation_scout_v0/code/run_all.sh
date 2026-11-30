#!/usr/bin/env bash
# SPKF-Scout-v0 — full reproduction.
#
# CPU routes run locally; the three OOF folds go through `rr` (committed revision only).
# Every step is idempotent and reads committed read-only predecessor assets.
set -euo pipefail

ROUND=tracks/structural-sufficiency/structure_preserving_knowledge_factorisation_scout_v0
R=$ROUND
cd "$(dirname "$0")/../../.."   # repo root
cd "$(git rev-parse --show-toplevel)"

echo "== 0. light asset verification (CPU) =="
uv run python "$R/code/phase0_verify.py"

echo "== 1. Route A1 — fixed low-rank factorisation of the frozen first layer (CPU) =="
uv run python "$R/code/routeA1_lowrank.py" --model A-INV-MEAN
uv run python "$R/code/routeA1_lowrank.py" --model A-INV-NORM

echo "== 2. Route A2 — real families vs matched random families (CPU) =="
uv run python "$R/code/routeA2_family.py" --model A-INV-NORM

echo "== 3. Route B — three-fold OOF core models (GPU, parallel) =="
# Requires a clean committed tree and a successful `rr deploy res`.
for f in 0 1 2; do
  pool=$([ "$f" = 1 ] && echo res-gpu1 || echo res-gpu0)
  rr run res "spkf-oof-f$f" --pool "$pool" --result "$R/runs" -- \
      python "$R/code/routeB_oof.py" --fold "$f"
done
for f in 0 1 2; do rr pull "spkf-oof-f$f"; done
# copy the pulled result tree into the round directory (rr pull keeps its own copy)
for f in 0 1 2; do
  src=$(ls -d .rr/pulled/spkf-oof-f$f-*/result/$R/runs/OOF-NORM-fold$f | tail -1)
  cp -r "$src" "$R/runs/"
done

echo "== 4. Route B — calibration + structural residual corrector (CPU) =="
uv run python "$R/code/routeB_tail.py"

echo "== 5. MolHIV readiness audit (metadata only) =="
uv run python "$R/code/hiv_readiness.py"

echo "== 6. assemble contrasts + branch decisions =="
uv run python "$R/code/analysis_final.py"

echo "== 7. verify every reported number =="
uv run python "$R/code/verify_report.py"

echo "== 8. run manifest =="
uv run python "$R/code/make_manifest.py"
