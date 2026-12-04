#!/usr/bin/env bash
# Entry point for end_to_end_local_response_sufficiency_v0.
#
# Local smoke / analysis
#   bash .../run_remote.sh checks cpu
#   bash .../run_remote.sh analyze cpu
#
# Remote (through rr):
#   Part A (one process: reference -> timing -> SN-V/SN-Q -> replay)
#   rr run res els-part-a --pool res-gpu0 \
#       --result .../results --result .../analysis \
#       -- bash .../run_remote.sh parta cuda:0
#
#   Checks + Part B timing (before any Part B training)
#   rr run res els-checks --pool res-gpu1 \
#       --result .../analysis \
#       -- bash .../run_remote.sh checks cuda:0
#
#   Part B training (one process per GPU, frozen arm lists)
#   rr run res els-b0 --pool res-gpu0 --result .../results --result .../analysis \
#       -- bash .../run_remote.sh train-b cuda:0 E128 E4-CLEAN RAW128
#   rr run res els-b1 --pool res-gpu1 --result .../results --result .../analysis \
#       -- bash .../run_remote.sh train-b cuda:0 E4 RAW4
#
#   Post-training replay + RAW re-validation, then analysis
#   rr run res els-post --pool res-gpu0 --result .../results --result .../analysis \
#       -- bash .../run_remote.sh post cuda:0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/els_common.py" ]]; then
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
  parta)
    device="${1:-cpu}"; shift || true
    exec "$PYTHON_BIN" "$CODE/els_run.py" parta --device "$device" "$@"
    ;;
  checks)
    device="${1:-cpu}"; shift || true
    exec "$PYTHON_BIN" "$CODE/els_run.py" checks --device "$device" "$@"
    ;;
  train-b)
    device="${1:-cpu}"; shift || true
    exec "$PYTHON_BIN" "$CODE/els_run.py" train-b --device "$device" --arms "$@"
    ;;
  post)
    device="${1:-cpu}"; shift || true
    exec "$PYTHON_BIN" "$CODE/els_run.py" post --device "$device" "$@"
    ;;
  analyze)
    device="${1:-cpu}"; shift || true
    exec "$PYTHON_BIN" "$CODE/els_run.py" analyze --device "$device" "$@"
    ;;
  all)
    device="${1:-cpu}"; shift || true
    exec "$PYTHON_BIN" "$CODE/els_run.py" all --device "$device" "$@"
    ;;
  *)
    echo "usage: run_remote.sh {parta|checks|train-b|post|analyze|all} [device] [args]" >&2
    exit 64
    ;;
esac
