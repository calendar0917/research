#!/usr/bin/env bash
# Full SCGL-v0 pipeline.  Local steps are CPU-only; GPU steps go through `rr` (see the
# *_gpu_*.sh scripts) and write their reports under runs/lipo/<arm>/.
set -euo pipefail
cd "$(dirname "$0")"
export SCG_WORKERS="${SCG_WORKERS:-12}"

uv run python phase1_audit.py          # engineering gates, canonicalisation, exhaustive audit
uv run python phase1b_alignment.py     # alignment diagnostic + frozen branch decisions
uv run python phase2_cache.py          # landmark bank + 4200x32 pair cache
uv run python phase3_routeA.py         # ridge diagnostics (frozen grid primary, extended secondary)
SCG_WORKERS="$SCG_WORKERS" uv run python phase5_routeC.py   # reference-experience arms
uv run python phase6_cases.py          # qualitative cases
uv run python seed_spread.py           # post-hoc 3-seed replicas (runs/lipo_seed{1,2})
uv run python final_analysis.py        # tables, paired contrasts, gates, provenance, manifest
uv run python subgroup_power.py        # minimum detectable effect at 5 % stratum size
uv run python final_analysis.py        # (re-run so the manifest covers the last two outputs)
uv run python verify_artefacts.py      # hashes, recomputed metrics, gates, no Official-Test use
