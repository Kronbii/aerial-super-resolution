"""Do alarms last, and what does it cost to keep only a few images a month? (audit, 25 December 2026)

The pipeline marks a pixel as changed at its first alarm. A destroyed house stays changed; a wet winter passes. For the
quiet year before a fire and for the months after it, this counts the alarms and how many are still there in the
last five clear images of each period. Choices are made on Palisades; Eaton is the test.

    tools/heavy.sh python scripts/audit/lasting.py areas/palisades.json [--per-month 2]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.simplefilter("ignore")
from satsr.monitor import correct, detect, stack, truth  # noqa: E402
from satsr.monitor.__main__ import LEVEL, smoothed  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.bench import Buildings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("area")
ap.add_argument("--per-month", type=int)
ap.add_argument("--again", action="store_true", help="as the pipeline does: a pixel whose change passed is watched again")
ap.add_argument("--whole", action="store_true", help="one window from a year before the event to the end, as in real use")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
area = Area.load(a.area)
s, b = stack.Stack.open(area), Buildings(area)
aligned, ok = correct.align(s)
d, ev, H, W = np.array(s.dates, "datetime64[D]"), np.datetime64(area.event), aligned.shape[0], aligned.shape[3]
names = [str(x) for x in s.dates]
kept = set(stack.thin(names, {x: i["clear"] for x, i in zip(names, s.info)}, a.per_month))
use = np.array([x in kept for x in names])
X = detect.cycle(detect.years(s.dates)).to(a.device)
learn = np.where((d < ev - 365) & use)[0]
windows = {"quiet year": np.where((d >= ev - 365) & (d < ev) & use)[0], "after the fire": np.where((d > ev) & use)[0]}
if a.whole:
    windows = {"after the fire": np.where((d >= ev - 365) & use)[0]}
normal = detect.Normal.learn(aligned, ok, X, learn, a.device)
rr, cc = np.round(b.r).astype(int), np.round(b.c).astype(int)
look = truth.roofed(truth.building_share(area, area.event))
got = {}
for r0, r1, x, c in detect.strips(aligned, ok, a.device, every=3, edge=1):
    dry = detect.land(detect.middle(x[learn], c[learn]))
    lo = r0 + 1 if r0 else 0
    here = (rr >= lo) & (rr < min(lo + detect.BLOCK, H))
    for name, w in windows.items():
        _, z, near = smoothed(x, c, X, learn, w, normal, W)
        level = detect.runs(z, near).nan_to_num(0)
        start = detect.episodes(level > LEVEL, near, z)[0] if a.again else detect.first_alarm((level > LEVEL).float(), near, 0.5)[0]
        v = torch.stack([(start >= 0).float(), *detect.remaining(z, near, start), level.amax(0)]).cpu().numpy()          # alarmed, left, size at the end, images after, peak
        groups = {"land": dry.cpu().numpy(), "roofs": dry.cpu().numpy() & look[r0:r1].reshape(-1)} if name == "quiet year" else {}
        for who, mask in (("destroyed", here & b.gone), ("undamaged, away", here & ~b.gone & ~b.beside)):
            m = np.zeros(v.shape[1], bool)
            m[(rr[mask] - r0) * W + cc[mask]] = True
            groups[who] = m
        for who, m in groups.items():
            got.setdefault((name, who), []).append(v[:, m])
out = dict(area=area.name, per_month=a.per_month, learned=len(learn), months=round(float((d[learn][-1] - d[learn][0]).astype(int)) / 30.44, 1), rows=[])
for (name, who), v in got.items():
    alarmed, left, size, after, peak = np.concatenate(v, 1)
    hit, known = alarmed > 0, (alarmed > 0) & (after >= 5)
    row = dict(window=name, images=len(windows[name]), who=who, n=int(len(hit)), alarmed=round(float(hit.mean()), 4), too_early_to_say=round(float((hit & ~known).mean()), 4))
    for k, m in (("half of it left", left >= 0.5), ("a quarter of it left", left >= 0.25), ("end still over the level", size > LEVEL),
                 ("half left and over the level", (left >= 0.5) & (size > LEVEL)), ("half left or over the level", (left >= 0.5) | (size > LEVEL))):
        row[k] = round(float((known & m).mean()), 4)
    row["left, quartiles"] = np.quantile(left[known], [.25, .5, .75]).round(2).tolist() if known.any() else None
    # the state at the end of the period, alarm or not: how far the last five clear images are from the normal year
    row["end state over"] = {f"{t:.1f}": round(float((size > t).mean()), 4) for t in np.arange(0.6, 2.25, 0.1)}
    row["end state, quantiles 50 90 95 99"] = np.quantile(size, [.5, .9, .95, .99]).round(2).tolist()
    out["rows"].append(row)
    print({k: v for k, v in row.items() if k != "end state over"}, flush=True)
f = Path(__file__).resolve().parents[2] / "results" / f"monitor_lasting_{area.name}{'_' + str(a.per_month) if a.per_month else ''}{'_again' if a.again else ''}{'_whole' if a.whole else ''}.json"
f.write_text(json.dumps(out, indent=1) + "\n")
