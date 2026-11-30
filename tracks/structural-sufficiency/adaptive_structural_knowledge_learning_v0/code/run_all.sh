#!/usr/bin/env bash
# ASKL-v0 phase driver.  Usage: run_all.sh <hiv|lipo> <phase0|phaseA|phaseB|phaseC|phaseD>
set -euo pipefail
DS=${1:?dataset}
PHASE=${2:?phase}
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}

case "$PHASE" in
  phase0)
    $PY "$CODE/phase0_verify.py"
    $PY "$CODE/phase0_engineer.py" --dataset "$DS"
    ;;
  phaseA)
    for arm in A-CORE A-ALL A-CORE-DROP A-ALL-DROP; do
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    ;;
  phaseAlin)
    $PY "$CODE/run_linear.py" --dataset "$DS"
    ;;
  phaseA2)
    for arm in A-CORE-L2 A-ALL-L2; do
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    ;;
  phaseB)
    for arm in B-RAW B-DETAIL B-RESOLUTION B-ERASE; do
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    $PY "$CODE/open_closed.py" --dataset "$DS"
    ;;
  phaseC)
    $PY "$CODE/pairs.py" --dataset "$DS" --build
    for arm in POINT PAIR-REAL PAIR-NULL; do
      $PY "$CODE/run_pair_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    ;;
  phaseRem)
    $PY "$CODE/run_arm.py" --dataset "$DS" --arm B-RAW --seed 0
    for arm in A-CORE-L2 A-ALL-L2; do
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    $PY "$CODE/pairs.py" --dataset "$DS" --build
    for arm in POINT PAIR-REAL PAIR-NULL; do
      $PY "$CODE/run_pair_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    $PY "$CODE/open_closed.py" --dataset "$DS"
    ;;
  phaseA2C)
    for arm in A-CORE-L2 A-ALL-L2; do
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    $PY "$CODE/pairs.py" --dataset "$DS" --build
    for arm in POINT PAIR-REAL PAIR-NULL; do
      $PY "$CODE/run_pair_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    ;;
  phaseB2)
    for arm in B-RESOLUTION B-ERASE; do
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "$arm" --seed 0
    done
    $PY "$CODE/open_closed.py" --dataset "$DS"
    ;;
  phaseAB)
    "$CODE/run_all.sh" "$DS" phaseA
    "$CODE/run_all.sh" "$DS" phaseB
    ;;
  phaseSelect)
    # 11.3: task-selected fine-detail budget (calibration epoch is pre-declared)
    $PY "$CODE/selection.py" --dataset "$DS" --arm B-DETAIL
    for n in task freq random; do
      up=$(echo "$n" | tr 'a-z' 'A-Z')
      $PY "$CODE/run_arm.py" --dataset "$DS" --arm "SELECT-$up" \
        --selection "$CODE/../data/selection_${DS}_${n}.npz" --seed 0
    done
    ;;
  phaseD)
    $PY "$CODE/run_seed1.py" --dataset "$DS"
    ;;
esac
