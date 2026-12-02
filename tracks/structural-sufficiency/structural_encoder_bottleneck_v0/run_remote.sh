#!/usr/bin/env bash
# Entry point for structural_encoder_bottleneck_v0.
#
# Local (worktree)
#   bash .../run_remote.sh prep
#   bash .../run_remote.sh checks
#   bash .../run_remote.sh timing
#   bash .../run_remote.sh checkpoints
#
# Remote (through rr; one unit per process)
#   rr run res seb-v0-l-wide --pool res-gpu0 \
#       --result tracks/structural-sufficiency/structural_encoder_bottleneck_v0/results \
#       -- bash tracks/structural-sufficiency/structural_encoder_bottleneck_v0/run_remote.sh unit L-WIDE-s0 cuda:0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/seb_common.py" ]]; then
  echo "run_remote.sh: repo root resolution failed (ROOT=$ROOT)" >&2
  exit 66
fi

# rr prepends `uv run --no-sync`; locally resolve the shared venv explicitly.
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
CODE="$HERE/code"

cmd="${1:-help}"
shift || true
case "$cmd" in
  prep)        exec "$PYTHON_BIN" "$CODE/seb_run.py" prepare "$@" ;;
  checks)      exec "$PYTHON_BIN" "$CODE/seb_run.py" checks "$@" ;;
  timing)      exec "$PYTHON_BIN" "$CODE/seb_run.py" timing "$@" ;;
  checkpoints) exec "$PYTHON_BIN" "$CODE/seb_run.py" checkpoints "$@" ;;
  unit)
    unit="${1:?unit name required}"
    device="${2:-cuda:0}"
    exec "$PYTHON_BIN" "$CODE/seb_run.py" unit --unit "$unit" --device "$device"
    ;;
  *)
    echo "usage: run_remote.sh {prep|checks|timing|checkpoints|unit <name> [device]}" >&2
    exit 64
    ;;
esac
