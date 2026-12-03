#!/usr/bin/env bash
# Entry point for reuse_driven_structural_program_learning_v0 (RSPL-v0).
#
# Local (worktree)
#   bash .../run_remote.sh prepare
#   bash .../run_remote.sh checks
#   bash .../run_remote.sh timing
#
# Remote (through rr; one independent training task per process)
#   rr run res rspl-b-ww --pool res-gpu0 \
#       --result tracks/structural-sufficiency/reuse_driven_structural_program_learning_v0/results \
#       -- bash tracks/structural-sufficiency/reuse_driven_structural_program_learning_v0/run_remote.sh \
#          phase_b_source --candidate K-WW --device cuda:0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/rspl_common.py" ]]; then
  echo "run_remote.sh: repo root resolution failed (ROOT=$ROOT)" >&2
  exit 66
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
export PYTHONPATH="$HERE/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

exec "$PYTHON_BIN" "$HERE/code/rspl_run.py" "$@"
