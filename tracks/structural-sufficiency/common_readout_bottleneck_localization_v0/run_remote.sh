#!/usr/bin/env bash
# Entry point for common-readout-bottleneck-localization-v0.
#
# Local (worktree)
#   bash .../run_remote.sh prep
#   bash .../run_remote.sh checks
#   bash .../run_remote.sh analyze
#
# Remote (through rr; one arm per physical A100)
#   rr run res cbrl-v0-l --pool res-gpu0 \
#       --result tracks/structural-sufficiency/common_readout_bottleneck_localization_v0/results \
#       -- bash tracks/structural-sufficiency/common_readout_bottleneck_localization_v0/run_remote.sh arm L-COMMON
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/cbr_common.py" ]]; then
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
  prep)     exec "$PYTHON_BIN" "$CODE/cbr_run.py" prep "$@" ;;
  checks)   exec "$PYTHON_BIN" "$CODE/cbr_run.py" checks "$@" ;;
  timing)   exec "$PYTHON_BIN" "$CODE/cbr_run.py" timing "$@" ;;
  arm)      exec "$PYTHON_BIN" "$CODE/cbr_run.py" arm --arm "$1" ${2:+--device "$2"} ;;
  analyze)  exec "$PYTHON_BIN" "$CODE/cbr_analyze.py" "$@" ;;
  *)
    echo "usage: run_remote.sh {prep|checks|timing|arm <L-COMMON|GX-COMMON> [device]|analyze} ..." >&2
    exit 64
    ;;
esac
