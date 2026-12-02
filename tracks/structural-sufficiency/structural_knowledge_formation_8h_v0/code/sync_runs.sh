#!/usr/bin/env bash
# Copy every pulled result snapshot into the round's runs/, oldest -> newest so the
# most recent snapshot always wins (a plain glob is NOT time-ordered).
set -euo pipefail
ROUND="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$ROUND/../../.." && pwd)"
mapfile -t dirs < <(ls -1dt "$REPO"/.rr/pulled/*/result/tracks/structural-sufficiency/structural_knowledge_formation_8h_v0/runs/* 2>/dev/null | tac)
for d in "${dirs[@]}"; do
  [ -d "$d" ] && cp -r "$d/." "$ROUND/runs/$(basename "$d")/"
done
echo "synced $(ls -1 "$ROUND/runs" | wc -l) run directories (newest snapshot wins)"
