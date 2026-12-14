#!/usr/bin/env bash
# Real satellite/aerial pairs for training (events with split "train" in protocol.REAL_FINE), one build at a
# time (they share satsr/manifests/realfine.json), as small network jobs.
# Only events with 15 cm aerial photos teach the 0.25 m loss (Melissa, Maria). Ian's photos are 25-30 cm, so its
# tiles only reach 40 cm; the 49 built are kept but not used for training.
set -u
cd "$(dirname "$0")/../.."
export MEM_MAX=1000M HEAVY_GPU_MB=0 GPU_FREE_MB=0
HEAVY_LABEL="satsr real pairs: build melissa (network)" tools/heavy.sh python -m satsr.realfine build --event melissa --per-image 25
HEAVY_LABEL="satsr real pairs: build maria (network)" tools/heavy.sh python -m satsr.realfine build --event maria --per-image 25
echo "=== $(date +%T) training pairs done"
