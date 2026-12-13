#!/usr/bin/env bash
# Score hat_p2 (the 6,000-iteration checkpoint, weights/phase2/hat_p2.pth) on every set and add it to
# the dashboard. Training was stopped there on 13 Dec: validation had been flat since 2,000.
set -u
cd "$(dirname "$0")/../.."
for s in "--data real --split val" "--data real --split test" "--data sim --split val" "--data sim --split test"; do
  HEAVY_LABEL="satsr phase-2 benchmark add hat_p2 (gpu)" tools/heavy.sh python -m satsr.finerun $s --methods hat_p2
done
HEAVY_LABEL="satsr dashboard add hat_p2 (gpu)" tools/heavy.sh python -m satsr.dashboard --methods hat_p2
echo "=== $(date +%T) all done"
