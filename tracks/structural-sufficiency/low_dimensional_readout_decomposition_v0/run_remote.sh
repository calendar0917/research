#!/usr/bin/env bash
# Entry point for low_dimensional_readout_decomposition_v0.
#
# Local (CPU smoke / analysis)
#   bash .../run_remote.sh checks cpu
#   bash .../run_remote.sh activation cpu
#   bash .../run_remote.sh analyze cpu
#
# Remote (through rr; one process runs cache-verify -> checks -> timing ->
# 5 arms -> post -> analyze)
#   rr run res ldr-v0-all --pool res-gpu0 \
#       --result tracks/structural-sufficiency/low_dimensional_readout_decomposition_v0/results \
#       --result tracks/structural-sufficiency/low_dimensional_readout_decomposition_v0/analysis \
#       -- bash tracks/structural-sufficiency/low_dimensional_readout_decomposition_v0/run_remote.sh all cuda:0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/ldr_common.py" ]]; then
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

cmd="${1:-help}"
shift || true
case "$cmd" in
  cache|checks|timing|train|post|analyze|activation|all)
    device="${1:-cpu}"
    exec "$PYTHON_BIN" "$CODE/ldr_run.py" "$cmd" --device "$device"
    ;;
  *)
    echo "usage: run_remote.sh {cache|checks|timing|train|post|analyze|activation|all} [device]" >&2
    exit 64
    ;;
esac
