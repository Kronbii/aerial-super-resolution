"""Can radar tell which buildings were destroyed? Khan Younis against the UN's damage points (25 December 2026)

    tools/heavy.sh python scripts/audit/radar_conflict.py areas/khan_younis.json data/unosat_gaza/points.csv

Decided before the first result was seen:
  before = May to 6 October 2023, after = 8 July to 12 October 2025 (the same season; the UN looked on 8 July 2025);
  buildings = mapped outlines, each measured over its own roof (conflict.Buildings); destroyed = a UN point inside,
  marked destroyed by 8 July 2025; intact = no damage point within 40 m;
  measure = radar.combine; also the optical "strength" and "state" measures on the same buildings;
  main number = AUC between destroyed and intact, over the area and, harder, only between buildings within 250 m of
  each other (telling streets apart is easier than telling neighbours apart), and
  between buildings of similar size (150 to 400 m2);
  second number, added after the MOSS test and still before any radar result = destroyed against moderately damaged
  buildings, because the few intact ones stand among tents and cleared ground;
  controls = the same scores on two halves of the quiet year (should be 0.5), and buildings destroyed only later.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from satsr.monitor import conflict, radar, truth  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.bench import auc  # noqa: E402

BEFORE, AFTER, SEEN = ("2023-05-01", "2023-10-06"), ("2025-07-08", "2025-10-12"), "2025-07-08"
QUIET = ("2022-10-01", "2023-04-30")


def near_auc(v1, xy1, v0, xy0, reach=25) -> tuple[float, int]:
    """AUC over pairs of neighbours only: how often the destroyed building of a pair (at most 250 m apart) scores higher."""
    cell = {}
    for i, (r, c) in enumerate(xy0):
        cell.setdefault((int(r) // reach, int(c) // reach), []).append(i)
    wins, pairs = 0.0, 0
    for (r, c), v in zip(xy1, v1):
        idx = [i for a in (-1, 0, 1) for b in (-1, 0, 1) for i in cell.get((int(r) // reach + a, int(c) // reach + b), [])]
        if idx:
            idx = np.array(idx)
            u = v0[idx[np.hypot(*(xy0[idx] - (r, c)).T) <= reach]]
            wins, pairs = wins + (v > u).sum() + 0.5 * (v == u).sum(), pairs + len(u)
    return (round(float(wins / pairs), 4) if pairs else float("nan")), pairs


def compare(B, v: np.ndarray, pick: dict, middle: np.ndarray) -> dict:
    res, calm = dict(median={k: round(float(np.median(v[g])), 3) for k, g in pick.items() if g.any()}), pick["intact"]
    two = lambda a, b: round(auc(np.r_[v[a], v[b]], np.r_[np.ones(a.sum(), bool), np.zeros(b.sum(), bool)]), 4)
    for k, g in pick.items():
        if k != "intact" and g.any():
            near, pairs = near_auc(v[g], B.at[g], v[calm], B.at[calm])
            res[k] = dict(auc=two(g, calm), auc_neighbours=near, pairs=int(pairs), auc_same_size=two(g & middle, calm & middle))
    return res


if __name__ == "__main__":
    area = Area.load(sys.argv[1])
    p = conflict.points(sys.argv[2], area)
    seen = int((np.datetime64(SEEN) - conflict.DAY0).astype(int))
    B = conflict.Buildings(area, p, "2023-10-07")
    pick = {"destroyed by then": (B.kind == 1) & (B.by > 0) & (B.by <= seen), "destroyed only later": (B.kind == 1) & (B.by > seen),
            "severely damaged": B.kind == 2, "moderately damaged": B.kind == 3, "intact": B.kind == 0}
    print({k: int(v.sum()) for k, v in pick.items()}, "median m2", {k: round(float(np.median(B.size[v]))) for k, v in pick.items()}, flush=True)
    roofs = truth.building_share(area, "2023-10-07") / 255
    files, days = radar.tracks(area), lambda fs: np.array([f.stem[:10] for f in fs])
    within = lambda d, span: (d >= span[0]) & (d <= span[1])
    heights = {k: radar.height(area, fs, roofs, blocks=5) for k, fs in files.items()}
    sides = {}
    for k, fs in files.items():
        sides.setdefault(str(np.load(fs[0])["heading"]), []).append(heights[k])
    level, off = radar.surface(area, sides)
    print("ground height by track (m above the ellipsoid):", {k: np.round(v).tolist() for k, v in heights.items()}, f"surface {level.min():.0f} to {level.max():.0f}, typically {off:.1f} m off", flush=True)
    t, quiet, diffs, n = [], [], [], {}
    for k, fs in files.items():
        d, db = days(fs), radar.on_map(area, fs, level)
        b, a, q = within(d, BEFORE), within(d, AFTER), within(d, QUIET)
        n[k] = [int(b.sum()), int(a.sum()), int(q.sum())]
        x, diff = radar.change(db, b, a)
        t.append(x), diffs.append(diff), quiet.append(radar.change(db, q, b)[0])
        del db
    maps = {"radar": radar.combine(t), "radar, quiet year": radar.combine(quiet)}
    layers = conflict.layers(area.dir / "out" / "change.tif")
    maps["optical strength"] = layers["strength"]
    with rasterio.open(area.dir / "out" / "change.tif") as src:
        maps["optical, last images"] = src.read(next(i for i, d in enumerate(src.descriptions, 1) if d.startswith("strength in the last")))
    out = dict(area=area.name, passes={str(k): v for k, v in n.items()}, heights=[round(float(level.min())), round(float(level.max())), round(off, 1)], buildings={k: int(v.sum()) for k, v in pick.items()}, scores={})
    middle, gone, hurt = (B.size >= 150) & (B.size <= 400), pick["destroyed by then"], pick["moderately damaged"]
    for name, m in maps.items():
        v = B.mean(m)
        out["scores"][name] = compare(B, v, pick, middle)
        near, pairs = near_auc(v[gone], B.at[gone], v[hurt], B.at[hurt])
        out["scores"][name]["destroyed against moderately damaged"] = dict(auc=round(auc(np.r_[v[gone], v[hurt]], np.r_[np.ones(gone.sum(), bool), np.zeros(hurt.sum(), bool)]), 4), auc_neighbours=near, pairs=int(pairs))
        print(name, json.dumps(out["scores"][name]), flush=True)
    db = np.nanmean(np.stack(diffs), 0)
    out["decibels"] = {k: [round(float(np.nanmedian(B.mean(db[c])[g])), 2) for c in range(2)] for k, g in pick.items() if g.any()}
    print("change in echo, dB (vv, vh):", out["decibels"])
    np.save(area.dir / "out" / "radar.npy", maps["radar"])
    (Path(__file__).resolve().parents[2] / "results" / f"monitor_radar_{area.name}.json").write_text(json.dumps(out, indent=1) + "\n")
