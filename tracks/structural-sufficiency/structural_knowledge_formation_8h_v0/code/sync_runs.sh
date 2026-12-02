#!/usr/bin/env bash
# Copy every pulled result snapshot into the round's runs/ (overwrite = latest wins).
set -euo pipefail
ROUND="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$ROUND/../../.." && pwd)"
for d in "$REPO"/.rr/pulled/*/result/tracks/structural-sufficiency/structural_knowledge_formation_8h_v0/runs/*; do
  [ -d "$d" ] && cp -r "$d" "$ROUND/runs/"
done
echo "synced $(ls -1 "$ROUND/runs" | wc -l) run directories"
