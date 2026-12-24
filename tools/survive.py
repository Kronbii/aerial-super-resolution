#!/usr/bin/env python3
"""Run a command so that closing the laptop does not spoil it: after a suspend the GPU connection of a running
process is dead and it spins forever without an error (seen on 23 December 2026), so the command is stopped and
started again. Only for commands that can be repeated safely.

    python3 tools/survive.py tools/heavy.sh python -m satsr.monitor areas/eaton.json

ONLY_WHILE="command" also stops it whenever that command fails, and starts it again once it succeeds: a download
that must not go on over a phone's connection, for example.
"""
import os
import signal
import subprocess
import sys
import time


def suspended() -> float:
    """Seconds this machine has spent suspended since it booted."""
    return time.clock_gettime(time.CLOCK_BOOTTIME) - time.clock_gettime(time.CLOCK_MONOTONIC)


def stop(p: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 20)):
        try:
            os.killpg(p.pid, sig)
            p.wait(wait)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            continue
        break


def allowed() -> bool:
    check = os.environ.get("ONLY_WHILE")
    return not check or subprocess.run(check, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def run(cmd: list[str], every: float = 15, asleep: float = 60) -> int:
    while True:
        if not allowed():
            print("[survive] not allowed now; waiting", flush=True)
            while not allowed():
                time.sleep(every)
        before, p = suspended(), subprocess.Popen(cmd, start_new_session=True)
        signal.signal(signal.SIGTERM, lambda *_: (stop(p), sys.exit(143)))
        while True:
            try:
                return p.wait(every)
            except subprocess.TimeoutExpired:
                if suspended() - before > asleep:
                    print("[survive] the laptop slept; starting again", flush=True)
                    stop(p)
                    break
                if not allowed():
                    stop(p)
                    break
            except KeyboardInterrupt:
                stop(p)
                return 130


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
