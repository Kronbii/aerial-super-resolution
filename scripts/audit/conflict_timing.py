"""Does the state of a building move when the building is destroyed? (audit, 25 December 2026)

In Gaza nearly everything changed, so destroyed buildings cannot be compared with untouched ones. But the United
Nations' analysts looked again and again, so buildings first seen destroyed at different times can be compared with
each other: if the measure responds to destruction, each group should rise around its own date, not all together.

    tools/heavy.sh python scripts/audit/conflict_timing.py areas/khan_younis.json data/unosat_gaza/points.csv
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.simplefilter("ignore")
from satsr.monitor import conflict, correct, detect, stack  # noqa: E402
from satsr.monitor.__main__ import LEVEL, smoothed  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402

area = Area.load(sys.argv[1])
device = "cuda" if torch.cuda.is_available() else "cpu"
s = stack.Stack.open(area)
aligned, ok = correct.align(s)
H, W = aligned.shape[0], aligned.shape[3]
start = area.check_from(s.dates)
history = np.array([i for i, d in enumerate(s.dates) if d < start])
check = np.array([i for i, d in enumerate(s.dates) if d >= start])
X = detect.cycle(detect.years(s.dates)).to(device)
normal = detect.Normal.learn(aligned, ok, X, history, device)
p = conflict.points(sys.argv[2], area)
rr, cc = np.round(p["r"]).astype(int), np.round(p["c"]).astype(int)
calm = conflict.undamaged(area, p, str(start))
day = lambda v: str(np.datetime64("2000-01-01") + np.timedelta64(int(v), "D"))
groups = {f"destroyed, first seen so by {day(b)}": (rr[(p["kind"] == 1) & (p["by"] == b)], cc[(p["kind"] == 1) & (p["by"] == b)]) for b in np.unique(p["by"][p["by"] > 0])}
spans = {f"destroyed, first seen so by {day(b)}": [day(np.median(p["after"][(p["kind"] == 1) & (p["by"] == b)])), day(b)] for b in np.unique(p["by"][p["by"] > 0])}
groups["damaged, never seen destroyed"] = (rr[(p["kind"] > 1) & (p["kind"] < 5)], cc[(p["kind"] > 1) & (p["kind"] < 5)])
groups["mapped buildings with no damage point within 50 m"] = calm
groups = {k: v for k, v in groups.items() if len(v[0]) >= 300}
over, strong, seen = ({k: np.zeros(len(check)) for k in groups} for _ in range(3))
for r0, r1, x, c in detect.strips(aligned, ok, device, edge=1):
    lo = 1 if r0 > 0 else 0
    hi = lo + min(detect.BLOCK, H - (r0 + lo))
    _, z, near = smoothed(x, c, X, history, check, normal, W)
    state = detect.around(z, near).view(len(check), r1 - r0, W)
    run = detect.runs(z, near).view(len(check), r1 - r0, W)
    for k, (gr, gc) in groups.items():
        m = (gr >= r0 + lo) & (gr < r0 + hi)
        if m.any():
            v, u = state[:, gr[m] - r0, gc[m]], run[:, gr[m] - r0, gc[m]]
            over[k] += (v > detect.STATE["roofs"]).sum(1).cpu().numpy()
            strong[k] += (u > LEVEL).sum(1).cpu().numpy()
            seen[k] += v.isfinite().sum(1).cpu().numpy()
dates = [str(s.dates[i]) for i in check]
out = dict(area=area.name, dates=dates, groups={k: dict(buildings=len(groups[k][0]), between=spans.get(k), state=[None if n < 50 else round(float(o / n), 3) for o, n in zip(over[k], seen[k])],
                                                        alarm=[None if n < 50 else round(float(o / n), 3) for o, n in zip(strong[k], seen[k])]) for k in groups})
(Path(__file__).resolve().parents[2] / "results" / f"monitor_conflict_timing_{area.name}.json").write_text(json.dumps(out, indent=1) + "\n")
pick = [i for i, d in enumerate(dates) if i % 4 == 0]
print("share in a changed state, by date:      " + " ".join(dates[i][2:7] for i in pick))
for k, g in out["groups"].items():
    print(f"{k[:44]:44s} " + " ".join("  -- " if g["state"][i] is None else f"{g['state'][i]:5.2f}" for i in pick) + f"   ({g['buildings']})")
