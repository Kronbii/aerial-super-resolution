"""Can radar say WHEN a building or a neighbourhood of Khan Younis was destroyed? (audit, 25 December 2026)

    CUDA_VISIBLE_DEVICES= tools/heavy.sh python -W ignore scripts/audit/radar_dates.py table areas/khan_younis.json data/unosat_gaza/points.csv
    python -W ignore scripts/audit/radar_dates.py score areas/khan_younis.json data/unosat_gaza/points.csv

The analysts of the United Nations looked at Gaza some 14 times, so for every destroyed building there is a window: after the last
assessment that did not show it destroyed, by the first that did. Decided before the first result was seen:
  day = radar.split over all passes from October 2022 to October 2025, looking for one step after 7 October 2023;
  building = the mean echo over its mapped outline; neighbourhood = the mean over all mapped buildings of a 250 m cell, whatever
    happened to them, in cells with at least 10 destroyed buildings of which at least 60% share one window;
  main number = how often the day falls inside the window. Most buildings share one window (April to July 2025), so every window with
    at least 30 buildings (5 cells) counts the same;
  chance = how often the days of the things of the other windows fall inside it, every window counting the same again;
  also: how many days the answer lies outside the window (median), and how often a building destroyed by 29 February 2024 is dated
    before one destroyed after 4 April 2025 (AUC);
  clear cases = the third of the things whose step explains the most, chosen without looking at the windows;
  colour = the day the pipeline's Sentinel-2 alarm gives, where it fires at all, scored in the same way.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from satsr.monitor import conflict, radar  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.bench import auc  # noqa: E402

START, EARLY, LATE = "2023-10-07", "2024-02-29", "2025-04-04"
day = lambda s: int((np.datetime64(s) - conflict.DAY0).astype(int))
date = lambda n: str(conflict.DAY0 + int(n))


def table(area: Area, p: dict, path: Path) -> None:
    """Every building's echo in every pass, so that the scoring takes seconds."""
    B = conflict.Buildings(area, p, START)
    H, W = area.grid[2:]
    y, x = np.nonzero(B.ids)
    key, cells = np.unique(B.ids[y, x].astype(np.int64) * (H * W) + (y // B.K) * W + x // B.K, return_counts=True)
    who, pixel = key // (H * W), key % (H * W)
    keep = dict(kind=B.kind, by=B.by, size=B.size, at=B.at)
    n = len(B.kind)
    del B, y, x, key
    files = radar.tracks(area)
    level, off = radar.lay(area, files, np.load(area.dir / "buildings.npy") / 255)
    print(f"{n} buildings; ground {level.min():.0f} to {level.max():.0f} m, tracks {off:.1f} m apart", flush=True)
    echo, days, track = [], [], []
    for k, fs in files.items():
        db = radar.on_map(area, fs, level)
        for v, f in zip(db, fs):
            got = v.reshape(2, -1)[:, pixel]
            good = np.isfinite(got) * cells
            echo.append(np.stack([np.bincount(who, np.nan_to_num(got[c]) * good[c], n) / np.maximum(np.bincount(who, good[c], n), 1) for c in (0, 1)], 1).astype(np.float32))
            days.append(day(f.stem[:10])), track.append(k)
        del db
        print(f"track {k}: {len(fs)} passes", flush=True)
    with open(path, "wb") as f:
        np.savez(f, echo=np.stack(echo, 1), days=np.array(days), track=np.array(track), **keep)


def judge(got: np.ndarray, window: np.ndarray, spans: np.ndarray, least: int) -> dict:
    """got: a day per thing; window: which of `spans` (after, by) is its own."""
    use = [w for w in range(len(spans)) if (window == w).sum() >= least]
    inside = np.array([[((got[window == own] >= spans[w][0]) & (got[window == own] <= spans[w][1])).mean() for w in use] for own in use])
    away = np.array([[np.median(np.maximum(0, np.maximum(spans[w][0] - got[window == own], got[window == own] - spans[w][1]))) for w in use] for own in use])
    other = ~np.eye(len(use), dtype=bool)
    out = dict(things=int(np.isin(window, use).sum()), windows=len(use), inside=round(float(np.diag(inside).mean()), 3), by_chance=round(float(inside[other].mean()), 3),
               days_outside=round(float(np.diag(away).mean())), days_outside_by_chance=round(float(away[other].mean())))
    early, late = spans[window][:, 1] <= day(EARLY), spans[window][:, 0] >= day(LATE)
    if early.any() and late.any():
        out["early_dated_before_late"] = round(auc(np.r_[got[late], got[early]].astype(float), np.r_[np.ones(late.sum(), bool), np.zeros(early.sum(), bool)]), 3)
    out["each"] = {f"{date(spans[w][0])} to {date(spans[w][1])}": dict(things=int((window == w).sum()), inside=round(float(inside[i, i]), 3), by_chance=round(float(np.delete(inside[:, i], i).mean()), 3),
                                                                      median_day=date(np.median(got[window == w]))) for i, w in enumerate(use)}
    return out


def score(area: Area, p: dict, path: Path) -> dict:
    z = np.load(path)
    echo, days, track, kind, by, at = (z[k] for k in ("echo", "days", "track", "kind", "by", "at"))
    ends = np.unique(p["by"][(p["kind"] == 1) & (p["by"] > 0)])
    spans = np.array([[max(np.median(p["after"][(p["kind"] == 1) & (p["by"] == b)]), day(START)), b] for b in ends])
    gone = (kind == 1) & (by > 0)
    window = np.where(gone, np.searchsorted(ends, by), -1)
    out = dict(area=area.name, passes=len(days), first=date(days.min()), last=date(days.max()), buildings=int(gone.sum()))
    got, a, b, gain = radar.split(echo[gone], days, track, day(START))
    w, clear = window[gone], gain >= np.percentile(gain, 100 * 2 / 3)
    out["buildings, all"], out["buildings, clear cases"] = judge(got, w, spans, 30), judge(got[clear], w[clear], spans, 30)
    out["how_sure"] = dict(median_days_between_first_and_last_possible=int(np.median(b - a)), clear_cases=int(np.median((b - a)[clear])))
    calm = radar.split(echo[kind == 0], days, track, day(START))[3]
    out["step explains more than on intact buildings (AUC)"] = round(auc(np.r_[gain, calm], np.r_[np.ones(len(gain), bool), np.zeros(len(calm), bool)]), 3)
    mapped = np.arange(len(kind)) > 0
    cell = np.where(mapped, (at[:, 0] // 25).astype(int) * 10000 + (at[:, 1] // 25).astype(int), -1)
    mean, own = [], []
    for c in np.unique(cell[gone]):
        here = window[(cell == c) & gone]
        n = np.bincount(here, minlength=len(ends))
        if len(here) >= 10 and n.max() >= 0.6 * len(here):
            mean.append(echo[cell == c].mean(0)), own.append(n.argmax())
    own = np.array(own)
    got, a, b, gain = radar.split(np.stack(mean), days, track, day(START))
    clear = gain >= np.percentile(gain, 100 * 2 / 3)
    out["neighbourhoods, all"], out["neighbourhoods, clear cases"] = judge(got, own, spans, 5), judge(got[clear], own[clear], spans, 5)
    out["how_sure"]["neighbourhoods"] = int(np.median(b - a))
    m = conflict.layers(area.dir / "out" / "change.tif")
    r, c = np.round(at[gone]).astype(int).T
    first, before = m["first"][r, c], m["before"][r, c]
    fires = first > day(START)
    out["colour, where its alarm fires"] = dict(judge((first + np.maximum(before, day(START)))[fires] / 2, w[fires], spans, 30), share_of_buildings=round(float(fires.mean()), 3))
    month = np.array([date(d)[:7] for d in days])
    names = np.unique(month)
    war = {}
    for i, s in enumerate(spans):
        if (window == i).sum() >= 300:
            v = echo[window == i].mean(0)
            v = v - np.stack([v[(track == k) & (days <= day(START))].mean(0) for k in np.unique(track)])[np.searchsorted(np.unique(track), track)]
            war[f"{date(s[0])} to {date(s[1])}"] = [round(float(v[month == q, 0].mean()), 2) for q in names]
    out["mean echo above its level before the war, dB (vv), by month"] = dict(months=names.tolist(), groups=war)
    return out


if __name__ == "__main__":
    what, area = sys.argv[1], Area.load(sys.argv[2])
    p, path = conflict.points(sys.argv[3], area), area.dir / "out" / "radar_table.npz"
    if what == "table":
        table(area, p, path)
    else:
        out = score(area, p, path)
        (ROOT / "results" / f"monitor_radar_dates_{area.name}.json").write_text(json.dumps(out, indent=1) + "\n")
        for k, v in out.items():
            print(k, "|", json.dumps({q: r for q, r in v.items() if q != "each"} if isinstance(v, dict) and "each" in v else v)[:900])
