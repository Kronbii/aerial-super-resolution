#!/usr/bin/env bash
# After the real pairs and the phase-2 IMDN are done: score everything, fill the dashboard, make the
# blind review pack, then train HAT the same way and add it. Each step goes through the scheduler.
#   scripts/phase2/after_build.sh [pid to wait for ...]
set -u
cd "$(dirname "$0")/../.."
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
echo "=== $(date +%T) scoring"
export HEAVY_GPU_MB=3000
HEAVY_LABEL="satsr phase-2 benchmark real test (gpu)" tools/heavy.sh python -m satsr.finerun --data real --split test
for s in "--data real --split val" "--data sim --split val" "--data sim --split test"; do
  HEAVY_LABEL="satsr phase-2 benchmark add imdn_p2 (gpu)" tools/heavy.sh python -m satsr.finerun $s --methods imdn_p2
done
echo "=== $(date +%T) dashboard"
HEAVY_LABEL="satsr dashboard render (gpu)" tools/heavy.sh python -m satsr.dashboard
echo "=== $(date +%T) review pack"
HEAVY_LABEL="satsr review pack (gpu)" tools/heavy.sh python -m satsr.review make --data real --split test \
  --methods imdn_p2 imdn_mix hat liif --scenes 12 --out review/round1
echo "=== $(date +%T) dashboard ready"
HEAVY_LABEL="satsr train hat_p2 (gpu)" MEM_MAX=5G HEAVY_GPU_MB=6500 tools/heavy.sh python -m satsr.train2 --arch hat --batch 4
echo "=== $(date +%T) hat trained"
for s in "--data real --split val" "--data real --split test" "--data sim --split val" "--data sim --split test"; do
  HEAVY_LABEL="satsr phase-2 benchmark add hat_p2 (gpu)" tools/heavy.sh python -m satsr.finerun $s --methods hat_p2
done
HEAVY_LABEL="satsr dashboard add hat_p2 (gpu)" tools/heavy.sh python -m satsr.dashboard --methods hat_p2
echo "=== $(date +%T) all done"
