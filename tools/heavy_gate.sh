#!/usr/bin/env bash
# Last check before a heavy job starts, run by tools/heavy.sh once the scheduler has
# admitted it:  heavy_gate.sh <paused-file> <gpu-free-mb> <command...>
# Exit 75: the 06:15-09:30 window or a pause began while the job was queued.
# Exit 76: less than <gpu-free-mb> of GPU memory is free (another job is using the GPU).
# It lives in its own file so the scheduler's status shows this repo's path, not a script.
t=$((10#$(date +%H%M)))
if { [ "$t" -ge 615 ] && [ "$t" -lt 930 ]; } || [ -f "$1" ]; then exit 75; fi
if command -v nvidia-smi >/dev/null; then
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "$free" ] && [ "$free" -lt "$2" ]; then
    echo "$(date +%T) GPU busy: $free MB free, need $2" >&2
    exit 76
  fi
fi
shift 2
exec "$@"
