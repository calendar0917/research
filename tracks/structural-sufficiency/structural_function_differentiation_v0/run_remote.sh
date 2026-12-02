#!/usr/bin/env bash
# Entry point for structural_function_differentiation_v0.
#
# Local:
#   bash run_remote.sh preflight
#   bash run_remote.sh analyze
# Remote (through rr; one unit per process):
#   rr run res sfd-v0-prefix --pool res-gpu0 \
#       --result tracks/structural-sufficiency/structural_function_differentiation_v0/runs \
#       --result tracks/structural-sufficiency/structural_function_differentiation_v0/analysis \
#       -- bash tracks/structural-sufficiency/structural_function_differentiation_v0/run_remote.sh prefix
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/sfd_common.py" ]]; then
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
CODE="$HERE/code"
DEV="${DEVICE:-cuda:0}"

cmd="${1:-help}"
shift || true
case "$cmd" in
  preflight)
    "$PYTHON_BIN" "$CODE/sfd_run.py" prepare
    "$PYTHON_BIN" "$CODE/sfd_run.py" rules
    "$PYTHON_BIN" "$CODE/sfd_run.py" checks --rows "${CHECK_ROWS:-512}" --device cpu
    ;;
  timing)
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" timing --max-steps "${MAX_STEPS:-200}" --device "$DEV"
    ;;
  prefix)
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" prefix --device "$DEV"
    ;;
  discover)
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" discover --device "$DEV"
    ;;
  unit)
    unit="${1:?unit name required}"
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" unit --unit "$unit" --device "$DEV"
    ;;
  base-identity)
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" base-identity
    ;;
  checkpoints)
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" checkpoints --device "$DEV"
    ;;
  analyze)
    exec "$PYTHON_BIN" "$CODE/sfd_run.py" analyze
    ;;
  *)
    echo "usage: run_remote.sh {preflight|timing|prefix|discover|unit <BASE|SFD|CTRL>|base-identity|checkpoints|analyze}" >&2
    exit 64
    ;;
esac
