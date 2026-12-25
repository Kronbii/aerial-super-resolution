"""Does a model that draws buildings from 10 m images (MOSS, see moss_model.py) see which houses a fire took?

    tools/heavy.sh python scripts/audit/moss_test.py setup areas/palisades.json      # choose how to feed it, on the roofs before the fire only
    tools/heavy.sh python scripts/audit/moss_test.py test areas/eaton.json <setting>

Decided before the first result: images of 12 January to 30 June, the same months in each year; before = 2024, after =
2025, quiet = 2023 against 2024; a house's score = how far the building probability fell over a circle as large as its
own outline (the outlines themselves are not on disk, their sizes are). Settings are chosen on the Palisades by how well
the 2024 map follows the share of roof in every 10 m pixel, never by damage; Eaton is the test. Needs no network.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import moss_model as moss  # noqa: E402
from radar_conflict import near_auc  # noqa: E402
from satsr.monitor import stack, truth  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.bench import auc  # noqa: E402

K, STEP, DATES = 5, 40, 16                                  # result in cells of 2 m; the middle 40 of 60 pixels are kept; dates per tile
SETTINGS = {"plain": (0, cv2.INTER_NEAREST), "smooth": (0, cv2.INTER_LINEAR), "plain+1000": (1000, cv2.INTER_NEAREST), "smooth+1000": (1000, cv2.INTER_LINEAR)}


def tile(s, days, r, c, offset, how):
    """(date, 10, 60, 60) as the model was trained on it, and the days of the year: up to 16 dates that are clear here."""
    n = moss.SIDE
    ok = [i for i in days if s.clear[i, r // 2:(r + n) // 2, c // 2:(c + n) // 2].mean() > 0.9]
    ok = [ok[int(k)] for k in np.linspace(0, len(ok) - 1, min(len(ok), DATES)).round()] if ok else []
    x = np.empty((len(ok), 10, n, n), np.float32)
    for k, i in enumerate(ok):
        x[k, :4] = s.b10[i, :, r:r + n, c:c + n]
        for b in range(6):
            x[k, 4 + b] = cv2.resize(s.b20[i, b, r // 2:(r + n) // 2, c // 2:(c + n) // 2].astype(np.float32), (n, n), interpolation=how)
    x = (x[:, moss.ORDER] + offset - moss.MEAN[:, None, None]) / moss.STD[:, None, None]
    return x, np.array([s.dates[i].timetuple().tm_yday for i in ok], np.float32)


@torch.inference_mode()
def draw(model, s, span, setting, roofs, device, some=1) -> np.ndarray:
    """Building probability in cells of 2 m for the tiles that hold mapped buildings; NaN elsewhere."""
    H, W = s.b10.shape[2:]
    days = [i for i, d in enumerate(s.dates) if span[0] <= str(d) <= span[1]]
    out, n, edge = np.full((H * K, W * K), np.nan, np.float32), moss.SIDE, (moss.SIDE - STEP) // 2
    spots = [(r, c) for r in range(0, H, STEP) for c in range(0, W, STEP) if (roofs[r:r + STEP, c:c + STEP] > 64).mean() > 0.01][::some]
    few = 0
    for r, c in spots:
        r0, c0 = min(max(r - edge, 0), H - n) // 2 * 2, min(max(c - edge, 0), W - n) // 2 * 2
        x, day = tile(s, days, r0, c0, *SETTINGS[setting])
        few += len(x) < 8
        if not len(x):
            continue
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            y = model(torch.from_numpy(x)[None].to(device), (moss.FINE, moss.FINE), torch.from_numpy(day)[None].to(device))
        y = cv2.resize(torch.sigmoid(y[0, 0].float()).cpu().numpy(), (n * K, n * K), interpolation=cv2.INTER_AREA)
        a, b = min(STEP, H - r), min(STEP, W - c)
        out[r * K:(r + a) * K, c * K:(c + b) * K] = y[(r - r0) * K:(r - r0 + a) * K, (c - c0) * K:(c - c0 + b) * K]
    print(f"  {span[0][:4]} {setting}: {len(days)} dates, {len(spots)} tiles, {few} with fewer than 8 clear dates", flush=True)
    return out


def match(p, roofs) -> dict:
    """How well a map of buildings follows the mapped share of roof, per 10 m pixel."""
    H, W = roofs.shape
    p = p.reshape(H, K, W, K).mean((1, 3))
    ok = np.isfinite(p)
    v, y = p[ok], roofs[ok] / 255
    return dict(correlation=round(float(np.corrcoef(v, y)[0, 1]), 3), roofed_told_from_open=round(auc(v[(y > 0.5) | (y == 0)], y[(y > 0.5) | (y == 0)] > 0.5), 3),
                mean_probability=round(float(v.mean()), 3), mean_roof=round(float(y.mean()), 3))


def at_houses(m, i, j, radius) -> np.ndarray:
    """The mean of a map of 2 m cells over a circle around each house."""
    out = np.full(len(i), np.nan)
    for r in np.unique(radius):
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
        out[radius == r] = cv2.filter2D(m, -1, disc / disc.sum())[i[radius == r], j[radius == r]]
    return out


if __name__ == "__main__":
    mode, area = sys.argv[1], Area.load(sys.argv[2])
    s, device = stack.Stack.open(area), "cuda" if torch.cuda.is_available() else "cpu"
    assert (area.dir / "truth.csv").exists()
    roofs = np.load(area.dir / "buildings.npy")
    model, t0 = moss.load(device), time.time()
    year = lambda y: (f"{y}-01-12", f"{y}-06-30")
    if mode == "setup":
        res = {}
        for name in SETTINGS:
            res[name] = match(draw(model, s, year(2024), name, roofs, device, some=3), roofs)
            print(name, res[name], f"{time.time() - t0:.0f} s", flush=True)
        (ROOT / "results" / "monitor_moss_setup.json").write_text(json.dumps(res, indent=1) + "\n")
        sys.exit()
    setting, maps = sys.argv[3], {}
    folder = ROOT / "data" / "moss" / area.name
    folder.mkdir(parents=True, exist_ok=True)
    for y in (2023, 2024, 2025):
        f = folder / f"{setting}_{y}.npy"
        if not f.exists():                                   # one finished year at a time: goes on after an interruption
            np.save(folder / "part.npy", draw(model, s, year(y), setting, roofs, device))
            (folder / "part.npy").replace(f)
        maps[y] = np.load(f)
    rows = [r for r in truth.build(area) if r["area_m2"] > 0]
    rr, cc = (np.array(v) for v in area.pixels([r["lon"] for r in rows], [r["lat"] for r in rows]))
    i, j = (np.clip(np.round((v + 0.5) * K - 0.5).astype(int), 0, n * K - 1) for v, n in zip((rr, cc), roofs.shape))
    size, damage = np.array([r["area_m2"] for r in rows]), np.array([r["damage"] for r in rows])
    radius = np.clip(np.round(np.sqrt(size / np.pi) / 2), 2, 10).astype(int)
    over = {y: at_houses(m, i, j, radius) for y, m in maps.items()}
    use = np.isfinite(over[2023] + over[2024] + over[2025])
    over, damage, size, at = {y: v[use] for y, v in over.items()}, damage[use], size[use], np.stack([rr, cc], 1)[use]
    gone, calm = damage == 4, damage == 0
    fire, quiet = over[2024] - over[2025], over[2023] - over[2024]
    two = lambda v, a, c: round(auc(np.r_[v[a], v[c]], np.r_[np.ones(a.sum(), bool), np.zeros(c.sum(), bool)]), 4)
    limit = np.percentile(quiet, 95)
    near, pairs = near_auc(fire[gone], at[gone], fire[calm], at[calm])
    res = dict(area=area.name, setting=setting, map_2024=match(maps[2024], roofs), houses=dict(destroyed=int(gone.sum()), undamaged=int(calm.sum())),
               probability={k: {y: round(float(np.median(over[y][m])), 3) for y in maps} for k, m in (("destroyed", gone), ("undamaged", calm))},
               auc=two(fire, gone, calm), auc_neighbours=near, pairs=int(pairs), auc_quiet_year=two(quiet, gone, calm),
               auc_by_size={f"{a}-{c} m2": two(fire, gone & (size >= a) & (size < c), calm & (size >= a) & (size < c)) for a, c in ((0, 100), (100, 200), (200, 400), (400, 1e5))},
               found_at_5_percent_quiet=round(float((fire[gone] > limit).mean()), 4), undamaged_over_it=round(float((fire[calm] > limit).mean()), 4), seconds=round(time.time() - t0))
    # looked at after the result, to understand it: does it fail to see houses, or to see that they are gone?
    left = -over[2025] / np.maximum(over[2024], 0.02)
    res["afterwards, by how well a house was seen before"] = {f"probability over {t}": dict(
        destroyed_seen=round(float((over[2024][gone] > t).mean()), 3), auc=two(fire, gone & (over[2024] > t), calm & (over[2024] > t)), auc_share_left=two(left, gone & (over[2024] > t), calm & (over[2024] > t)),
        lost_two_thirds={k: round(float((over[2025][m & (over[2024] > t)] < over[2024][m & (over[2024] > t)] / 3).mean()), 3) for k, m in (("destroyed", gone), ("undamaged", calm))}) for t in (0.1, 0.25, 0.5)}
    (ROOT / "results" / f"monitor_moss_{area.name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
