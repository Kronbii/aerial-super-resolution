#!/usr/bin/env bash
# Run a light, network-bound job (tile downloads) outside the shared heavy lock,
# but only when it cannot squeeze another session's job, and inside a small cgroup cap.
#
#   tools/light.sh python -m satsr.data --split test      MEM_MAX=1200M MIN_FREE_MB=2500 by default
#
# It waits, before starting, while:
#   - the user has paused heavy work (~/.cache/claude-heavy/paused);
#   - it is 06:15-09:30, when ML's daily forecast runs outside the lock (ML V3.0, 1 Dec 2026);
#   - another session holds the heavy lock (~/.cache/claude-heavy/holder): those jobs check free
#     memory only when they start, so memory taken after that is what pushes the laptop into
#     systemd-oomd (Parity V3.0, 1 Dec 2026);
#   - less than MIN_FREE_MB is available.
set -u
cd "$(dirname "$0")/.."
MEM_MAX=${MEM_MAX:-1200M}
MIN_FREE_MB=${MIN_FREE_MB:-2500}
PAUSED=$HOME/.cache/claude-heavy/paused
HOLDER=$HOME/.cache/claude-heavy/holder
avail() { free -m | awk '/^Mem:/ {print $7}'; }
blackout() { local t=$((10#$(date +%H%M))); [ "$t" -ge 615 ] && [ "$t" -lt 930 ]; }
# Any running job whose command is not from this repo (the holder lists every running job).
other_holder() { grep -v -e satellite-super-resolution -e "^PAUSED" -e "^$" "$HOLDER" 2>/dev/null | grep -q .; }
n=0
while [ -f "$PAUSED" ] || blackout || other_holder || [ "$(avail)" -lt "$MIN_FREE_MB" ]; do
  if [ $((n % 10)) -eq 0 ]; then
    why="$(avail) MB available"
    [ -f "$PAUSED" ] && why="paused by the user"
    blackout && why="06:15-09:30 window"
    other_holder && why="heavy lock held by: $(cut -c1-90 "$HOLDER")"
    echo "$(date +%T) light job waiting ($why)" >&2
  fi
  n=$((n + 1)); sleep 30
done
cmd=(systemd-run --user --scope -q -p MemoryMax="$MEM_MAX" -p MemorySwapMax=256M nice -n 10)
export PYTHONUNBUFFERED=1 GDAL_CACHEMAX=200
if [ "${1:-}" = python ]; then shift; cmd+=("$PWD/.venv/bin/python"); fi
exec "${cmd[@]}" "$@"
