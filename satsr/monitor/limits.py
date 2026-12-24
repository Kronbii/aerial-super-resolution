"""The smallest change a 10 m pixel can show.

    tools/heavy.sh python -m satsr.monitor.limits areas/palisades.json areas/eaton.json

A pixel mixes everything inside it, so a small change is a weak one: a change of size A inside the 30 x 30 m that a
building is read over moves the reading by A / 900 of the full contrast. Two things then decide whether it is seen:
that contrast, and the place's ordinary variation. This adds changes of known size to real series of places where
nothing happened (every surveyed building, in the year before the fire) and counts how many pass the alarm level.

Contrasts. "Roof lost" is measured, not assumed: how much more a reading changed after the fire for every extra
share of roof in it, which is the change of ground that was all roof. The others are generic changes in brightness.
"""

import argparse
import json
import warnings

import numpy as np
import torch

from .. import protocol
from . import correct, series, signature
from .area import Area
from .bench import Buildings
from .stack import Stack

SIDES = (3, 5, 7, 10, 12, 15, 20, 25, 30)


def run(area: Area, device: str) -> dict:
    s, b = Stack.open(area), Buildings(area)
    d, ev = np.array(s.dates, "datetime64[D]"), np.datetime64(area.event)
    cut = ev - 365
    got = series.extract(*correct.align(s), s.dates, b.r, b.c, np.where(d < cut)[0], np.where(d >= cut)[0], device)
    L, first = got.lasting(3), int(np.where(got.dates > ev)[0][0])
    quiet = np.array([i for i in range(first) if got.dates[i] < ev - 60])
    roof = b.value(np.load(area.dir / "buildings.npy").astype(np.float32) / 255)
    seen = b.gone & np.isfinite(L[first][:, 0])
    change = np.linalg.solve(got.white, (L[first][seen] * got.usual[seen, None]).T).T           # back to reflectance
    A = np.stack([np.ones(seen.sum()), roof[seen]], 1)
    lost = np.linalg.lstsq(A, change, rcond=None)[0][1]
    rng = np.random.default_rng(0)
    clutter = L[quiet][:, rng.integers(0, len(b.r), 4000)].reshape(-1, 10)
    clutter = clutter[np.isfinite(clutter[:, 0])]
    size = lambda z: np.sqrt((z ** 2).mean(-1))
    pick = quiet[rng.integers(0, len(quiet), len(b.r))]
    calm = L[pick, np.arange(len(b.r))]                                                       # one quiet moment of each building
    ok = np.isfinite(calm[:, 0])
    out = dict(area=area.name, places=int(ok.sum()), roof_lost=dict(zip(("blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"), lost.round(4).tolist())), rows=[])
    kinds = {"roof lost to fire (measured)": lost, "slightly brighter or darker, 0.05 in every band": np.full(10, 0.05), "strongly brighter or darker, 0.15 in every band": np.full(10, 0.15)}
    for name, c in kinds.items():
        way = signature.direction(c, got.white, clutter)
        for how, score in (("strength", size), ("signature", lambda z: z @ way)):
            for share in (0.05, 0.01):
                level = np.nanquantile(np.nanmax(score(L[quiet]), 0), 1 - share)
                p = [float((score(calm[ok] + (got.white @ c)[None] * (a * a / 900) / got.usual[ok, None]) > level).mean()) for a in SIDES]
                half = float(np.interp(0.5, p, SIDES)) if p[-1] > 0.5 else None
                most = float(np.interp(0.9, p, SIDES)) if p[-1] > 0.9 else None
                out["rows"].append(dict(change=name, how=how, alarms=share, found=dict(zip(map(str, SIDES), np.round(p, 3).tolist())), half=half, most=most))
    return out


def table(res: dict) -> str:
    f = lambda v: f"{v:.0f} x {v:.0f} m" if v else "over 30 m"
    L = [f"## {res['area']}: changes added to {res['places']:,} real, quiet places", "", "| Change | Looked for by | Quiet places alarmed per year | Half are seen from | 9 in 10 are seen from |", "|:---|:---|---:|---:|---:|"]
    return "\n".join(L + [f"| {r['change']} | {r['how']} | {r['alarms']:.0%} | {f(r['half'])} | {f(r['most'])} |" for r in res["rows"]]) + "\n"


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area", nargs="+")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    all_ = [run(Area.load(p), a.device) for p in a.area]
    out = protocol.RESULTS_DIR / "monitor_limits.json"
    out.write_text(json.dumps(all_, indent=1) + "\n")
    out.with_suffix(".md").write_text("\n".join(map(table, all_)))
    print("\n".join(map(table, all_)))
