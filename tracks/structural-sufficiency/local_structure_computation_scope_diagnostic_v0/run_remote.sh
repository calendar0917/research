#!/usr/bin/env bash
# Frozen remote execution sequence (rr is the only remote execution path).
# Run from the repository root after committing and deploying the revision.
#
# The two Stage-A units are independent and may run in parallel on the two
# `res` GPUs; every later unit is started only after its gate is analysed and
# the remaining budget is re-checked.
set -euo pipefail

R=tracks/structural-sufficiency/local_structure_computation_scope_diagnostic_v0
RESULT="--result $R/results --result $R/analysis"

# 0. GPU contention survey (no allocation)
rr run res lscd-gpu-survey --pool res-local --gpus 0 --cpus 2 -- nvidia-smi

# 1. checks + two-epoch timing prechecks for the three compute paths
rr run res lscd-checks --pool res-gpu1 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py checks --device cuda

# 2. Stage A in parallel
rr run res lscd-a-clean --pool res-gpu0 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py train --device cuda --arms CLEAN-s1
rr run res lscd-a-raw --pool res-gpu1 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py train --device cuda --arms RAW-s1

# 3. gate analysis locally after pulling
#    rr pull lscd-a-clean ; rr pull lscd-a-raw
#    uv run python $R/code/lscd_run.py analyze

# 4. Stage B1 (only if CLEAN is strong)
rr run res lscd-b1 --pool res-gpu0 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py train --device cuda --arms CLEAN-V-s1

# 5. Stage B2 (only if CLEAN strong and RAW gap replicated)
rr run res lscd-b2 --pool res-gpu0 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py train --device cuda --arms LOCAL-s1

# 6. Stage C (only if RESIDUAL_GAP_REMAINS), parallel
rr run res lscd-c-ns --pool res-gpu0 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py train --device cuda --arms INHERITED-NS-s1
rr run res lscd-c-r3 --pool res-gpu1 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py train --device cuda --arms RAW-R3-s1

# 7. post-training replay + invariants, then final analysis
rr run res lscd-post --pool res-gpu1 --gpus 1 --cpus 8 $RESULT -- \
  uv run python $R/code/lscd_run.py post --device cuda
uv run python $R/code/lscd_run.py analyze
