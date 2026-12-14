#!/usr/bin/env bash
# Fine-tune imdn_p2 with real pairs that teach detail only, and an input-consistency term on every patch
# synthetic), then score it on every set and add it to the dashboard.
#   scripts/phase2/finetune_real.sh [pid to wait for]
set -u
cd "$(dirname "$0")/../.."
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
echo "=== $(date +%T) fine-tune"
HEAVY_LABEL="satsr fine-tune imdn_p2c on real pairs (gpu)" MEM_MAX=3500M HEAVY_GPU_MB=3000 tools/heavy.sh \
  python -m satsr.train2 --arch imdn --init weights/phase2/imdn_p2.pth --real-frac 0.25 --real-shift 3 --real-lpips 0.1 --iters 8000 --lr 1e-4 --real-detail-only --consistency 1.0 --name imdn_p2c
[ -f weights/phase2/imdn_p2c.pth ] || { echo "=== no weights; stopping"; exit 1; }
echo "=== $(date +%T) scoring"
for s in "--data real --split val" "--data real --split test" "--data sim --split val" "--data sim --split test"; do
  HEAVY_LABEL="satsr benchmark add imdn_p2c (gpu)" MEM_MAX=3000M HEAVY_GPU_MB=2500 tools/heavy.sh python -m satsr.finerun $s --methods imdn_p2c
done
echo "=== $(date +%T) dashboard"
HEAVY_LABEL="satsr dashboard add imdn_p2c (gpu)" MEM_MAX=3000M HEAVY_GPU_MB=2500 tools/heavy.sh python -m satsr.dashboard --methods imdn_p2c --sets real_test real_val sim_test sim_val
echo "=== $(date +%T) all done"
