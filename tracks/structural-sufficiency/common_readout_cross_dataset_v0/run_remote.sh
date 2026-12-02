#!/usr/bin/env bash
# Entry point for common_readout_cross_dataset_v0 (L-COMMON cross-dataset v0).
#
# Local (worktree)
#   bash .../run_remote.sh checks pcba
#   bash .../run_remote.sh analyze
#
# Remote (through rr; one unit per GPU, separate processes/devices)
#   rr run res cd-v0-pcba --pool res-gpu0 \
#       --result tracks/structural-sufficiency/common_readout_cross_dataset_v0 \
#       -- bash tracks/structural-sufficiency/common_readout_cross_dataset_v0/run_remote.sh \
#              unit pcba cuda:0
#   rr run res cd-v0-zinc --pool res-gpu1 \
#       --result tracks/structural-sufficiency/common_readout_cross_dataset_v0 \
#       -- bash tracks/structural-sufficiency/common_readout_cross_dataset_v0/run_remote.sh \
#              unit zinc cuda:0
#   rr run res cd-v0-test --pool res-gpu0 \
#       --result tracks/structural-sufficiency/common_readout_cross_dataset_v0 \
#       -- bash tracks/structural-sufficiency/common_readout_cross_dataset_v0/run_remote.sh \
#              test cuda:0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
cd "$ROOT"
if [[ ! -f "$ROOT/pyproject.toml" || ! -f "$HERE/code/cd_common.py" ]]; then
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
SOFT_SECONDS="${CD_SOFT_SECONDS:-2700}"
HARD_SECONDS="${CD_HARD_SECONDS:-3300}"

cmd="${1:-help}"
shift || true
case "$cmd" in
  checks)
    ds="${1:?dataset required (pcba|zinc)}"
    dev="${2:-cuda:0}"
    exec "$PYTHON_BIN" "$CODE/cd_run.py" checks --dataset "$ds" --device "$dev"
    ;;
  unit)
    ds="${1:?dataset required (pcba|zinc)}"
    dev="${2:-cuda:0}"
    # gates always run fresh in the formal job (cheap) so their record matches
    # the commit, host and device that train.
    exec "$PYTHON_BIN" "$CODE/cd_run.py" unit \
      --dataset "$ds" --device "$dev" --force-checks \
      --soft-seconds "$SOFT_SECONDS" --hard-seconds "$HARD_SECONDS" "${@:3}"
    ;;
  test)
    dev="${1:-cuda:0}"
    exec "$PYTHON_BIN" "$CODE/cd_run.py" test --device "$dev"
    ;;
  verify)
    dev="${1:-cpu}"
    exec "$PYTHON_BIN" "$CODE/cd_run.py" verify --device "$dev"
    ;;
  analyze)
    exec "$PYTHON_BIN" "$CODE/cd_run.py" analyze
    ;;
  *)
    echo "usage: run_remote.sh {checks <pcba|zinc> [device]|unit <pcba|zinc> [device]|test [device]|verify [device]|analyze}" >&2
    exit 64
    ;;
esac
