"""What the pipeline's alarm levels mean on an area with a known event: how much quiet land alarms in the year before it,
how many destroyed buildings are found after it, and how much history that takes.

    tools/heavy.sh python -m satsr.monitor.alarmtest areas/eaton.json

The levels (LEVEL and MATCH in __main__.py) were chosen on the Palisades fire. Every third strip of the area is used.
"""

import argparse
import json
import warnings

import numpy as np
import torch

from .. import protocol
from . import correct, detect, signature, truth
from .__main__ import HISTORY, LEVEL, MATCH, axes, look_for, smoothed, years
from .area import Area
from .bench import Buildings
from .stack import Stack

FIRE = "destroyed_buildings_palisades"
LOOK = ("any strong change", "the signature")


def run(area: Area, device: str) -> dict:
    s, b = Stack.open(area), Buildings(area)
    aligned, ok = correct.align(s)
    d, ev, H, W = np.array(s.dates, "datetime64[D]"), np.datetime64(area.event), aligned.shape[0], aligned.shape[3]
    change = signature.load(signature.__file__.replace("signature.py", f"signatures/{FIRE}.json"))
    look = truth.roofed(truth.building_share(area, area.event))
    X = detect.cycle(detect.years(s.dates)).to(device)
    history, watched = np.where(d < ev - 365)[0], np.where(d >= ev - 365)[0]
    first, calm = int((d[watched] < ev).sum()), int((d[watched] < ev - 60).sum())          # quiet runs look ahead, but not past the event
    rr, cc = np.round(b.r).astype(int), np.round(b.c).astype(int)
    rows = []
    for months in (99, 15, 12, 9):
        learn = history[d[history] >= d[history[-1]] - np.timedelta64(int(months * 30.44), "D")]
        normal, way = detect.Normal.learn(aligned, ok, X, learn, device), look_for(change, aligned, ok, s.dates, learn, device, look)
        turned, quiet, gone, fine = axes(way, normal, device), {k: [] for k in LOOK}, {k: [] for k in LOOK}, {k: [] for k in LOOK}
        for r0, r1, x, c in detect.strips(aligned, ok, device, every=3, edge=1):
            _, z, near = smoothed(x, c, X, learn, watched, normal, W)
            dry = detect.land(detect.middle(x[history], c[history]))
            roofs = dry & torch.from_numpy(look[r0:r1].reshape(-1)).to(device)
            a = r0 + 1 if r0 else 0
            here = (rr >= a) & (rr < min(a + detect.BLOCK, H))
            for key, kw, on, level in zip(LOOK, ({}, turned), (dry, roofs), (LEVEL, MATCH)):
                hit = detect.runs(z, near, **kw).nan_to_num(-99) > level
                quiet[key].append(hit[:calm].any(0)[on].cpu().numpy())
                for out, who in ((gone, here & b.gone), (fine, here & ~b.gone & ~b.beside)):
                    at = torch.as_tensor((rr[who] - r0) * W + cc[who], device=device)
                    out[key].append(torch.stack([hit[first, at], hit[first:, at].any(0)], 1).cpu().numpy())
        for key, level in zip(LOOK, (LEVEL, MATCH)):
            q, g, f = (np.concatenate(v[key]) for v in (quiet, gone, fine))
            rows.append(dict(history_months=round(years(s.dates, learn) * 12), looking_for=key, level=level, quiet_year=round(float(q.mean()), 4),
                             found_first=round(float(g[:, 0].mean()), 4), found_ever=round(float(g[:, 1].mean()), 4), undamaged_after=round(float(f[:, 1].mean()), 4)))
            print(rows[-1], flush=True)
    return dict(area=area.name, destroyed=len(g), undamaged_away=len(f), rows=rows)


def table(res: dict) -> str:
    L = [f"## {res['area']}: the alarm levels of the pipeline, on {res['destroyed']:,} destroyed houses and {res['undamaged_away']:,} undamaged ones over 40 m from a destroyed one", "",
         "| Months of history | Looking for | Quiet land (signature: roofed land) alarmed in a year | Destroyed: found in the first image | found by the end | Undamaged: alarmed after the event |", "|---:|:---|---:|---:|---:|---:|"]
    return "\n".join(L + [f"| {r['history_months']} | {r['looking_for']} | {r['quiet_year']:.1%} | {r['found_first']:.1%} | {r['found_ever']:.1%} | {r['undamaged_after']:.1%} |" for r in res["rows"]]) + \
        f"\n\nThe pipeline refuses to run with less than {HISTORY * 12:.0f} months.\n"


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    res = run(Area.load(a.area), a.device)
    out = protocol.RESULTS_DIR / f"monitor_alarms_{res['area']}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    out.with_suffix(".md").write_text(table(res))
    print(table(res))
