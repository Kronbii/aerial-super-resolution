#!/usr/bin/env bash
# Train (or resume) hat_p2 through the scheduler, restarting it if it stops making progress, then
# score it on every set and add it to the dashboard.
# Why the guard: on 13 Dec the run hung at iteration ~6,600 for 8 hours with the GPU full (7.4 GB of
# 8), when another session's GPU job started; it never crashed, so nothing noticed.
set -u
cd "$(dirname "$0")/../.."
LOG=runs/logs/train_hat_p2.log
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for attempt in 1 2 3 4 5; do
  echo "=== $(date +%T) attempt $attempt" >> $LOG
  HEAVY_LABEL="satsr train hat_p2 (gpu)" MEM_MAX=5G HEAVY_GPU_MB=7000 tools/heavy.sh python -m satsr.train2 --arch hat --batch 4 >> $LOG 2>&1 &
  JOB=$!
  # no new line in the log for 20 minutes while training = hung: stop it (state is saved every 2,000 iterations)
  while kill -0 $JOB 2>/dev/null; do
    sleep 60
    if [ ! -e ~/.cache/claude-heavy/paused ] && grep -q "^it " $LOG && [ $(( $(date +%s) - $(stat -c %Y $LOG) )) -gt 1200 ]; then
      echo "=== $(date +%T) no progress for 20 min; stopping" >> $LOG
      pkill -TERM -f "[s]atsr.train2 --arch hat"; sleep 60; pkill -KILL -f "[s]atsr.train2 --arch hat"
    fi
  done
  grep -q "^done:" $LOG && break
done
grep -q "^done:" $LOG || { echo "=== $(date +%T) hat_p2 did not finish" >> $LOG; exit 1; }
for s in "--data real --split val" "--data real --split test" "--data sim --split val" "--data sim --split test"; do
  HEAVY_LABEL="satsr phase-2 benchmark add hat_p2 (gpu)" tools/heavy.sh python -m satsr.finerun $s --methods hat_p2 >> $LOG 2>&1
done
HEAVY_LABEL="satsr dashboard add hat_p2 (gpu)" tools/heavy.sh python -m satsr.dashboard --methods hat_p2 >> $LOG 2>&1
echo "=== $(date +%T) all done" >> $LOG
