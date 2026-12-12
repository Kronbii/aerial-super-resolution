#!/usr/bin/env bash
# Run a heavy job (GPU benchmark, training) the way every Claude session on this
# laptop does: through the shared scheduler (~/.cache/claude-heavy/run.sh), only
# once enough memory is free, and inside its own cgroup so a runaway job is killed
# alone instead of taking the desktop down with it (systemd-oomd did that once).
#
#   tools/heavy.sh python -m satsr.run ...           MEM_MAX=4G by default
#   MEM_MAX=5G tools/heavy.sh python -m satsr.train --scale 4
#
# The scheduler is a memory budget (Parity V3.0, 1 Dec 2026): a job that states its
# cap (HEAVY_MB) runs beside other sessions' jobs when the caps fit. HEAVY_MB is
# derived from MEM_MAX, so the stated cap is the enforced one. Priority 4 is the
# class for other projects' long runs. HEAVY_MB=0 makes the job exclusive instead.
#
# Jobs declare their GPU need too (HEAVY_GPU_MB, default 3000): the scheduler admits a
# GPU job only when the declared GPU use fits its 7,000 MB GPU budget and nvidia-smi
# shows that much + 500 MB free. tools/heavy_gate.sh re-checks free GPU memory right
# before the start, which also covers GPU users that declare nothing.
#
# No new heavy job starts between 06:15 and 09:30: ML's daily forecast runs then,
# outside the lock (ML V3.0, 1 Dec 2026). If waiting runs into that window, the
# job gives its turn back and tries again after 09:30.
# It also waits while the user has paused heavy work (~/.cache/claude-heavy/paused).
# Without ~/.cache/claude-heavy/run.sh (another machine) it only applies the cap.
set -u
cd "$(dirname "$0")/.."
MEM_MAX=${MEM_MAX:-4G}
export MIN_FREE_MB=${MIN_FREE_MB:-4000}
export PYTHONUNBUFFERED=1
mb() { case "$1" in *G) echo $(( ${1%G} * 1024 ));; *M) echo "${1%M}";; *) echo $(( $1 / 1048576 ));; esac; }
if [ "${HEAVY_MB:-}" = 0 ]; then unset HEAVY_MB; else export HEAVY_MB=${HEAVY_MB:-$(mb "$MEM_MAX")}; fi
export HEAVY_PRIORITY=${HEAVY_PRIORITY:-4}
export HEAVY_LABEL=${HEAVY_LABEL:-"satsr $(printf '%s ' "$@" | sed 's/^python -m satsr\.//' | cut -c1-60)"}
export HEAVY_GPU_MB=${HEAVY_GPU_MB:-3000}   # the scheduler's GPU budget (Parity V3.0, 1 Dec 2026)
GPU_FREE_MB=${GPU_FREE_MB:-$HEAVY_GPU_MB}
PAUSED=$HOME/.cache/claude-heavy/paused
GUARD=$HOME/.cache/claude-heavy/run.sh
blackout() { local t=$((10#$(date +%H%M))); [ "$t" -ge 615 ] && [ "$t" -lt 930 ]; }
cmd=(systemd-run --user --scope -q -p MemoryMax="$MEM_MAX" -p MemorySwapMax=512M nice -n 5)
if [ "${1:-}" = python ]; then shift; cmd+=("$PWD/.venv/bin/python"); fi
[ -x "$GUARD" ] || exec "${cmd[@]}" "$@"
while :; do
  n=0
  while blackout || [ -f "$PAUSED" ]; do
    [ $((n % 20)) -eq 0 ] && echo "$(date +%T) heavy job waiting (06:15-09:30 window or paused)" >&2
    n=$((n + 1)); sleep 60
  done
  "$GUARD" "$PWD/tools/heavy_gate.sh" "$PAUSED" "$GPU_FREE_MB" "${cmd[@]}" "$@"
  rc=$?   # 75: window or pause began while queued; 76: GPU busy (tools/heavy_gate.sh); 77: see below
  [ "$rc" -eq 75 ] && continue
  [ "$rc" -eq 76 ] && { sleep 120; continue; }
  # 77: the memory watchdog stopped the job (SIGTERM) and it saved its state. Queue it
  # again after a while; the scheduler only admits it once memory is back.
  if [ "$rc" -eq 77 ] && [ "${stops:=0}" -lt 20 ]; then
    stops=$((stops + 1)); echo "$(date +%T) stopped by the memory watchdog ($stops); queuing again in 5 min" >&2
    sleep 300; continue
  fi
  exit "$rc"
done
