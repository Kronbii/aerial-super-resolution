#!/usr/bin/env bash
# Build the phase-2 real pairs event by event, one network job at a time, through the shared
# scheduler. Each build keeps the tiles already in satsr/manifests/realfine.json.
#   scripts/phase2/build_real_pairs.sh            # helene, texas_flood (validation), la_fires (3 per image)
set -u
cd "$(dirname "$0")/../.."
export MEM_MAX=1000M HEAVY_GPU_MB=0 GPU_FREE_MB=0     # "small" for the scheduler: a long network job must not hold back exclusive jobs
HEAVY_LABEL="satsr real pairs: build helene (network)" tools/heavy.sh python -m satsr.realfine build --event helene
HEAVY_LABEL="satsr real pairs: build texas (network)" tools/heavy.sh python -m satsr.realfine build --event texas_flood
HEAVY_LABEL="satsr real pairs: build la_fires (network)" tools/heavy.sh python -m satsr.realfine build --event la_fires --per-image 3
HEAVY_LABEL="satsr real pairs: build milton (network)" tools/heavy.sh python -m satsr.realfine build --event milton
