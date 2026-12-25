"""Sentinel-1 radar images of an area, for what colour cannot show: a building and its rubble look alike from above,
but radar answers to shape and roughness: over the destroyed buildings of Khan Younis the echo rose by about 1 dB.

    tools/heavy.sh python -m satsr.monitor.radar areas/khan_younis.json --wifi NAME

The images are ESA's ground-range product (GRDH, 10 m pixels, about 20 m real resolution, channels VV and VH) from the
public copy on Microsoft's Planetary Computer, which needs no account. Only the area's own window of each file is read,
and it is kept as it came, in the radar's own geometry with the file's position points, so that a better way of placing
or calibrating it never needs a second download. One file per pass in <area>/radar/: an interrupted run goes on where
it stopped.

The area file says what to fetch: "radar": {"periods": [["2022-10-01", "2023-10-06"], ...], "satellite": "sentinel-1a"}.
One satellite only: another one has its own calibration, and its passes would look like a small change everywhere.
"hills": true takes the ground's height from an elevation model (a few MB); flat areas get it from the radar itself.
--wifi stops the download as soon as the computer is on any other network, --max-mb once that much has been received.
--compare downloads nothing: it compares the passes that are here and puts the result into the area's report.
"""

import argparse
import io
import json
import os
import subprocess
import threading
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject, transform
from rasterio.windows import Window

from .area import Area
from .stack import save

API = "https://planetarycomputer.microsoft.com/api"
COLLECTION = "sentinel-1-grd"
CHANNELS = ("vv", "vh")
MARGIN = 60                         # pixels around the area, for the shifts that heights cause
READERS, LINES, PIECE, HEAD = 2, 6, 256 * 1024, 128 * 1024      # files at once, connections, bytes per request, bytes read first


def search(area: Area) -> list[dict]:
    """One catalogue entry per pass: the newest file that covers the whole area."""
    found = []
    for start, end in area.radar["periods"]:
        url, body = f"{API}/stac/v1/search", {"collections": [COLLECTION], "bbox": area.box, "limit": 250,
                                              "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z"}
        while url:
            r = requests.post(url, json=body, timeout=60)
            r.raise_for_status()
            page = r.json()
            found += page["features"]
            nxt = next((k for k in page.get("links", []) if k["rel"] == "next"), None)
            url, body = (nxt["href"], nxt.get("body", body)) if nxt else (None, body)
    passes = defaultdict(list)
    for it in found:
        p = it["properties"]
        if p["platform"].lower() == area.radar.get("satellite", "sentinel-1a") and all(c in it["assets"] for c in CHANNELS):
            passes[p["datetime"][:10], p["sat:relative_orbit"]].append(it)
    out, partial = [], 0
    for key in sorted(passes):
        whole = [it for it in passes[key] if covers(it["geometry"], area.box)]
        partial += not whole
        out += sorted(whole, key=lambda it: it["id"])[-1:]
    if partial:
        print(f"{partial} passes are cut inside the area; skipped")
    return out


def covers(geometry: dict, box: list[float]) -> bool:
    ring = geometry["coordinates"][0] if geometry["type"] == "Polygon" else geometry["coordinates"][0][0]
    def inside(x, y):
        odd = False
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                odd = not odd
        return odd
    return all(inside(x, y) for x in (box[0], box[2]) for y in (box[1], box[3]))


class Token:
    """The archive's public read key; it runs out after a while."""
    def __init__(self):
        self.lock, self.text, self.until = threading.Lock(), "", 0.0

    def __call__(self) -> str:
        with self.lock:
            if time.time() > self.until:
                r = requests.get(f"{API}/sas/v1/token/{COLLECTION}", timeout=60)
                r.raise_for_status()
                self.text, self.until = r.json()["token"], time.time() + 20 * 60
            return self.text


class Remote(io.RawIOBase):
    """A file on the server, read in exact pieces that are asked for once and repeated one by one when the line fails.
    (GDAL's own reader starts a whole block again after a timeout: on a slow line it received several times the data.)"""
    received, limit, count = 0, None, threading.Lock()

    def __init__(self, url: str, token: Token, pool: ThreadPoolExecutor):
        self.url, self.token, self.pool, self.at = url, token, pool, 0
        self.head = self.get(0, HEAD)
        self.spare = [(0, b"")]                             # the last short stretch, read with some more around it

    def get(self, a: int, n: int) -> bytes:
        if Remote.limit and Remote.received > Remote.limit:
            print(f"stopped at the limit of {Remote.limit / 1e6:.0f} MB", flush=True)
            os._exit(0)                                     # at once: files are only ever complete, and GDAL swallows exceptions
        for attempt in range(8):
            try:
                r = requests.get(f"{self.url}?{self.token()}", headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=(20, 60))
                r.raise_for_status()
                self.size = int(r.headers["Content-Range"].split("/")[1])
                with Remote.count:
                    Remote.received += len(r.content)
                if len(r.content) == min(n, self.size - a):
                    return r.content
                why = f"{len(r.content)} bytes instead of {n}"
            except requests.RequestException as e:
                why = type(e).__name__
            time.sleep(min(2 ** attempt, 60))
        raise OSError(f"no answer from the archive for {self.url.rsplit('/', 3)[1]}: {why}")

    def open(self) -> rasterio.DatasetReader:
        name = self.url.rsplit("/", 1)[1]
        def opener(path, mode="rb", **_):
            if path.rsplit("/", 1)[-1] != name:             # GDAL also looks for files beside it
                raise FileNotFoundError(path)
            return self.again()
        return rasterio.open(name, opener=opener)

    def again(self) -> "Remote":
        """The same file from its start (it is opened more than once), without asking for its head again."""
        new = object.__new__(Remote)
        new.url, new.token, new.pool, new.at, new.head, new.size, new.spare = self.url, self.token, self.pool, 0, self.head, self.size, self.spare
        return new

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        a = self.at
        b = self.size if n is None or n < 0 else min(a + n, self.size)
        self.at = max(a, b)
        if b <= len(self.head):
            return self.head[a:b]
        if b - a < HEAD // 4:                               # an index at the end of a file is read a few bytes at a time
            start, got = self.spare[0]
            if not start <= a <= b <= start + len(got):
                start = min(a, max(self.size - HEAD, 0))
                self.spare[0] = start, got = start, self.get(start, HEAD)
            return got[a - start:b - start]
        return b"".join(self.pool.map(lambda x: self.get(x, min(PIECE, b - x)), range(a, b, PIECE)))


class Placing:
    """Where a point on the ground lies in a radar image: (longitude, latitude, height) to (row, column).

    The file gives some 200 points with their heights. A radar measures distance, so a point 10 m higher appears about
    10 to 17 m closer to the satellite; a map without heights is off by that much."""
    REACH = 90.0                    # km: points nearer to the area than this count most. Left-out points are then off by 0.1 pixel; without it by up to 0.7

    def __init__(self, points: np.ndarray, at: tuple[float, float]):
        self.at = at
        km = np.hypot((points[:, 2] - at[0]) * 111 * np.cos(np.radians(at[1])), (points[:, 3] - at[1]) * 111)
        w, a = np.exp(-0.5 * (km / self.REACH) ** 2)[:, None], self.terms(*points[:, 2:].T)
        size = np.abs(a).max(0)
        self.fit = np.linalg.lstsq(a / size * w, points[:, :2] * w, rcond=None)[0] / size[:, None]
        self.error = float(np.sqrt(((a @ self.fit - points[:, :2]) ** 2 * w ** 2).sum(0).max() / (w ** 2).sum()))

    def terms(self, lon, lat, height) -> np.ndarray:
        x, y = np.asarray(lon) - self.at[0], np.asarray(lat) - self.at[1]
        z = np.broadcast_to(np.asarray(height, float), x.shape) / 1000
        return np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)] + [z, z * x, z * y, z * x * x, z * x * y, z * y * y], -1)

    def __call__(self, lon, lat, height) -> tuple[np.ndarray, np.ndarray]:
        at = self.terms(lon, lat, height) @ self.fit
        return at[..., 0], at[..., 1]


def fetch(it: dict, area: Area, folder: Path, token: Token, lines: ThreadPoolExecutor) -> int:
    """One pass: both channels over the area, with the file's position points. Returns the pixels read."""
    out, p = {}, it["properties"]
    for c in CHANNELS:
        with Remote(it["assets"][c]["href"], token, lines).open() as src:
            if not out:
                points = np.array([(g.row, g.col, g.x, g.y, g.z) for g in src.gcps[0]])
                w, s, e, n = area.box
                corners = [(x, y, z) for x in (w, e) for y in (s, n) for z in (-50, 1500 if area.radar.get("hills") else 200)]
                row, col = Placing(points, ((w + e) / 2, (s + n) / 2))(*np.array(corners).T)
                r0, r1 = max(int(row.min()) - MARGIN, 0), min(int(row.max()) + MARGIN, src.height)
                c0, c1 = max(int(col.min()) - MARGIN, 0), min(int(col.max()) + MARGIN, src.width)
                out = dict(points=points, corner=np.array([r0, c0]))
            out[c] = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    out |= dict(id=it["id"], time=p["datetime"], track=p["sat:relative_orbit"], heading=p["sat:orbit_state"])
    def write(part):
        with open(part, "wb") as f:
            np.savez_compressed(f, **out)
    save(folder / name(it), write)
    return out["vv"].size


def name(it: dict) -> str:
    return f"{it['properties']['datetime'][:10]}_{it['properties']['sat:relative_orbit']:03d}.npz"


def networks() -> set[str]:
    r = subprocess.run(["nmcli", "-t", "-f", "NAME,TYPE", "con", "show", "--active"], capture_output=True, text=True)
    return {x.rsplit(":", 1)[0] for x in r.stdout.splitlines() if x.rsplit(":", 1)[-1] in ("802-11-wireless", "802-3-ethernet", "gsm", "bluetooth")}


def watch(wifi: str) -> None:
    """End the program at once when the computer has moved to another network. Files are only ever complete, so this is safe."""
    while True:
        if networks() - {wifi}:
            print(f"not on {wifi} any more: stopped. Ask before going on.", flush=True)
            os._exit(3)
        time.sleep(5)


def progress(every: float = 60) -> None:
    while True:
        time.sleep(every)
        print(f"    {time.strftime('%H:%M')}  {Remote.received / 1e6:.1f} MB received", flush=True)


def spread(items: list[dict]) -> list[dict]:
    """The order to fetch in: wherever the download stops, the passes that are here are spread evenly over each track's dates."""
    by, key = defaultdict(list), {}
    for it in sorted(items, key=name):
        by[it["properties"]["sat:relative_orbit"]].append(it)
    for its in by.values():
        for i, it in enumerate(its):
            key[name(it)] = int(f"{i:012b}"[::-1], 2) / 4096, name(it)              # 0, 1/2, 1/4, 3/4, ... of the way
    return sorted(items, key=lambda it: key[name(it)])


def build(area: Area, wifi: str | None = None, limit: int | None = None, max_mb: float | None = None) -> list[Path]:
    folder = area.dir / "radar"
    folder.mkdir(parents=True, exist_ok=True)
    if wifi:
        if networks() != {wifi}:
            raise SystemExit(f"not on {wifi}: nothing downloaded")
        threading.Thread(target=watch, args=(wifi,), daemon=True).start()
    threading.Thread(target=progress, daemon=True).start()
    items = search(area)
    todo = [it for it in spread(items) if not (folder / name(it)).exists()][:limit]
    print(f"{area.name}: {len(items)} passes, {len(items) - len(todo)} left out or here already, {len(todo)} to fetch", flush=True)
    t0, token = time.time(), Token()
    Remote.limit = max_mb and max_mb * 1e6
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_CACHEMAX=64), ThreadPoolExecutor(LINES) as lines, ThreadPoolExecutor(READERS) as pool:
        try:
            for n, _ in enumerate(pool.map(lambda it: fetch(it, area, folder, token, lines), todo), 1):
                if n % 5 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} passes, {Remote.received / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return [folder / name(it) for it in items]


# ---- from the radar's geometry to the map, and what changed ----

def ground(area: Area) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of every pixel centre of the area's 10 m grid."""
    left, top, h, w = area.grid
    x, y = np.meshgrid(left + 10 * (np.arange(w) + 0.5), top - 10 * (np.arange(h) + 0.5))
    lon, lat = transform(f"EPSG:{area.epsg}", "EPSG:4326", x.ravel(), y.ravel())
    return np.array(lon).reshape(h, w), np.array(lat).reshape(h, w)


def where(z, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Rows and columns in a stored pass of points at height 0, and what every metre of height adds to them."""
    p = Placing(z["points"], (float(lon.mean()), float(lat.mean())))
    low, high = (np.stack(p(lon, lat, h)) for h in (0, 1000))
    return (low - z["corner"][:, None, None]).astype(np.float32), ((high - low) / 1000).astype(np.float32)


def sample(z, lon, lat, height, channels=CHANNELS, at=None) -> np.ndarray:
    """(channel, row, column): the strength of the echo on the map, in decibels, from a stored pass."""
    low, slope = at or where(z, lon, lat)
    row, col = low + slope * np.asarray(height, np.float32)
    out = []
    for c in channels:
        v = cv2.remap(z[c].astype(np.float32) ** 2, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out.append(np.where(v > 0, 10 * np.log10(np.maximum(v, 1e-6)), np.nan))
    return np.stack(out).astype(np.float32)


def tracks(area: Area) -> dict[int, list[Path]]:
    out = defaultdict(list)
    for f in sorted((area.dir / "radar").glob("????-??-??_???.npz")):
        out[int(f.stem[-3:])].append(f)
    return dict(out)


HEIGHTS = np.arange(-40, 260, 5.0)
WORKERS = 4                         # passes handled at once
STRIP = 64                          # rows handled at once: a long series does not fit in memory several times


DEM = "https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif"


def terrain(area: Area) -> np.ndarray:
    """Ground height in metres above sea level on the area's 10 m grid, from the Copernicus 30 m elevation model (a few MB, kept
    in the area's folder). For hilly areas; flat ones get by with `surface`. Radar counts from the ellipsoid instead, some tens
    of metres away: `height(..., base=terrain)` finds that difference."""
    kept = area.dir / "terrain.npy"
    if not kept.exists():
        left, top, h, w = area.grid
        out = np.full((h, w), np.nan, np.float32)
        for lat in range(int(np.floor(area.box[1])), int(np.floor(area.box[3])) + 1):
            for lon in range(int(np.floor(area.box[0])), int(np.floor(area.box[2])) + 1):
                name = f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"
                with ThreadPoolExecutor(LINES) as lines, rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), Remote(DEM.format(name), lambda: "", lines).open() as src:
                    west, south, east, north = area.box
                    win = rasterio.windows.from_bounds(west - 0.01, south - 0.01, east + 0.01, north + 0.01, src.transform).round_offsets().round_lengths().intersection(Window(0, 0, src.width, src.height))
                    part = np.full((h, w), np.nan, np.float32)
                    reproject(src.read(1, window=win), part, src_transform=src.window_transform(win), src_crs=src.crs, dst_transform=area.transform, dst_crs=f"EPSG:{area.epsg}", dst_nodata=np.nan, resampling=Resampling.bilinear)
                    out = np.where(np.isfinite(out), out, part)
        area.dir.mkdir(parents=True, exist_ok=True)
        save(kept, lambda part: np.save(open(part, "wb"), out))
    return np.load(kept)


def height(area: Area, files: list[Path], roofs: np.ndarray, blocks: int = 3, base: np.ndarray | float = 0.0, tries: np.ndarray = HEIGHTS) -> np.ndarray:
    """The ground's height (above the ellipsoid) in blocks x blocks parts of the area, NaN where it cannot be told: the
    height at which the average echo of a track falls best on the mapped roofs, which are bright. This replaces an
    elevation model where the ground is nearly flat; since tracks look from opposite sides, a wrong answer shows as tracks
    that disagree. base: a map of heights to start from; the answer is then what has to be added to it.
    tries: the heights to try, in metres."""
    lon, lat = ground(area)
    h, w = lon.shape
    use = files[:: max(len(files) // 12, 1)]
    want = cv2.GaussianBlur(roofs.astype(np.float32), (0, 0), 0.8)
    want -= cv2.GaussianBlur(want, (0, 0), 15)
    fit = np.zeros((len(tries), blocks, blocks))
    zs = [{k: z[k] for k in ("vv", "points", "corner")} for z in map(np.load, use)]
    with ThreadPoolExecutor(WORKERS) as pool:
        at = list(pool.map(lambda z: where(z, lon, lat), zs))
    for i, z0 in enumerate(tries):
        with ThreadPoolExecutor(WORKERS) as pool:
            mean = np.nanmean(list(pool.map(lambda z, a: sample(z, lon, lat, base + z0, ("vv",), a)[0], zs, at)), 0)
        mean = np.nan_to_num(mean - np.nanmean(mean))
        mean -= cv2.GaussianBlur(mean, (0, 0), 15)
        for r in range(blocks):
            for c in range(blocks):
                b = np.s_[r * h // blocks:(r + 1) * h // blocks, c * w // blocks:(c + 1) * w // blocks]
                fit[i, r, c] = np.corrcoef(mean[b].ravel(), want[b].ravel())[0, 1] if want[b].std() > 0 else np.nan
    best = tries[np.nan_to_num(fit, nan=-1).argmax(0)]
    clear = np.nan_to_num(fit.max(0) - np.median(fit, 0)) > 0.05
    return np.where(clear, best, np.nan)


def surface(area: Area, found: dict[str, list[np.ndarray]]) -> tuple[np.ndarray, float]:
    """A smooth ground surface through the heights of all tracks, and how far (m, typical) they are from it. found: by
    viewing direction, ascending or descending. The bright corner of a building is at the wall that faces the satellite,
    so the two directions err to opposite sides by half a building; their mean does not."""
    v = np.nanmean([np.nanmean(x, 0) for x in found.values()], 0)
    h, w = area.grid[2:]
    y, x = ((np.arange(v.shape[k]) + 0.5) / v.shape[k] - 0.5 for k in (0, 1))
    terms = lambda y, x: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    ok = np.isfinite(v)
    a, weight = terms(yy[ok], xx[ok]), np.ones(ok.sum())
    for _ in range(5):                                      # a part of town without a clear answer must not bend the rest
        c = np.linalg.lstsq(a * weight[:, None], v[ok] * weight, rcond=None)[0] if ok.sum() >= 12 else np.r_[np.median(v[ok]), np.zeros(5)]
        off = np.abs(a @ c - v[ok])
        weight = 1 / (1 + (off / max(3 * np.median(off), 2)) ** 2)
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / h - 0.5, (np.arange(w) + 0.5) / w - 0.5, indexing="ij")
    return (terms(yy, xx) @ c).astype(np.float32), float(np.median(off))


def on_map(area: Area, files: list[Path], heights: np.ndarray) -> np.ndarray:
    """(pass, channel, row, column) in decibels, each pass brought to the track's common level: a pass can be a little
    brighter as a whole (calibration, rain), which says nothing about a building."""
    lon, lat = ground(area)
    out = np.empty((len(files), len(CHANNELS), *lon.shape), np.float32)
    def one(i):
        out[i] = sample(np.load(files[i]), lon, lat, heights)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, range(len(files))))
    usual = np.concatenate([np.nanmedian(out[:, :, r:r + STRIP], 0) for r in range(0, lon.shape[0], STRIP)], 1)
    for v in out:
        v -= np.nanmedian(v - usual, axis=(1, 2), keepdims=True)
    return out


def change(db: np.ndarray, before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Welch's t between two sets of passes of one track, and the difference in decibels, per channel and pixel. With
    n passes on each side the usual scatter of a single image (speckle, some 2 dB) shrinks by the root of n."""
    t, diff = np.empty((2, *db.shape[1:]), np.float32)
    for r in range(0, db.shape[2], STRIP):
        a, b = db[before, :, r:r + STRIP], db[after, :, r:r + STRIP]
        d = np.nanmean(b, 0) - np.nanmean(a, 0)
        scatter = np.nanvar(a, 0, ddof=1) / np.isfinite(a).sum(0) + np.nanvar(b, 0, ddof=1) / np.isfinite(b).sum(0)
        diff[:, r:r + STRIP], t[:, r:r + STRIP] = d, d / np.sqrt(np.maximum(scatter, 1e-4))
    return t, diff


def combine(t: list[np.ndarray]) -> np.ndarray:
    """One number per pixel from all tracks and channels: the size of the change however it points (a building that
    falls takes its bright corner with it, but rough rubble can also brighten), averaged over 3 x 3 pixels, the
    radar's real resolution. About 1 where nothing changed."""
    v = np.sqrt(np.nanmean(np.concatenate(t) ** 2, 0))
    return cv2.blur(np.nan_to_num(v, nan=1.0).astype(np.float32), (3, 3))


def split(x: np.ndarray, days: np.ndarray, track: np.ndarray, start: int, least: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """When did each thing change? x: (thing, pass, channel) in decibels, days and track: of the passes, start: the day after
    which a change is looked for. Every possible day is tried as the one step in the thing's level, and the best one is
    kept: the step that explains the most scatter, over all tracks and channels together, counted in units of the usual
    scatter before `start`. Returns the day of the step, the first and last day that explain it nearly as well (a likelihood
    ratio of 95%), and how much the step explains. A thing always gets a day, so one that never changed has a small last number."""
    order = np.argsort(days, kind="stable")
    x, days, track = np.nan_to_num(x[:, order]), days[order], track[order]
    at = np.unique(days[days > start])
    at = (at[1:] + at[:-1]) / 2                             # between two passes, so that every pass is on one side
    gain, fine = np.zeros((len(x), len(at))), np.ones(len(at), bool)
    for k in np.unique(track):
        on = track == k
        v, d = x[:, on].astype(np.float64), days[on]
        n1 = np.searchsorted(d, at)                         # passes of this track before each possible day
        n2 = len(d) - n1
        fine &= (n1 >= least) & (n2 >= least)
        usual = np.median(v[:, d <= start].var(1, ddof=1), 0)                                     # per channel, one number for the whole area
        total = np.concatenate([np.zeros((len(v), 1, v.shape[2])), v.cumsum(1)], 1)
        a, b = total[:, n1], total[:, -1:] - total[:, n1]
        one, two = np.maximum(n1, 1)[None, :, None], np.maximum(n2, 1)[None, :, None]
        gain += ((a / one - b / two) ** 2 * one * two / (one + two) / usual).sum(2)
    gain[:, ~fine] = -1
    best = gain.argmax(1)
    near = gain >= gain.max(1, keepdims=True) - 3.84
    return at[best], at[near.argmax(1)], at[len(at) - 1 - near[:, ::-1].argmax(1)], gain.max(1)


def lay(area: Area, files: dict[int, list[Path]], roofs: np.ndarray) -> tuple[np.ndarray, float]:
    """The ground's height above the ellipsoid for every pixel, and by how many metres the tracks typically disagree about it."""
    hills, found = area.radar.get("hills"), defaultdict(list)
    land = terrain(area) if hills else 0.0
    for fs in files.values():
        found[str(np.load(fs[0])["heading"])].append(height(area, fs, roofs, 2, land, np.arange(-110, 90, 5.0)) if hills else height(area, fs, roofs, 5))
    if not hills:
        return surface(area, found)
    each = [[float(np.nanmedian(x)) for x in v] for v in found.values()]
    add = np.mean([np.mean(v) for v in each])
    return land + np.float32(add), float(np.median(np.abs(np.concatenate(each) - add)))


def compare(area: Area) -> dict:
    """What radar says about the area, for the report: out/radar.tif and out/radar.json. Nothing is downloaded.

    The passes of the first period in "radar" are compared with those of the last one, in the months both have. A roofed pixel
    counts as changed when it is over the level that 5% of the roofs pass in the places marked "intact" (each of those is
    judged by the others), or, without such places, that 5% of all roofs pass between two halves of the first period. The second is far too generous (undamaged villages
    came to 28 to 53%, only because years went by): it can compare places, not say how much of one is gone."""
    files, out = tracks(area), area.dir / "out"
    if not files or not (area.dir / "buildings.npy").exists():
        raise SystemExit("radar needs its passes (python -m satsr.monitor.radar) and the building outlines (python -m satsr.monitor)")
    built = np.load(area.dir / "buildings.npy")
    roofs = built >= 64
    level, off = lay(area, files, built / 255)
    print(f"ground at {level.min():.0f} to {level.max():.0f} m, tracks typically {off:.0f} m apart", flush=True)
    t, quiet, used = [], [], []
    for k, fs in files.items():
        d = np.array([f.stem[:10] for f in fs])
        first, last = ((d >= a) & (d <= b) for a, b in (area.radar["periods"][0], area.radar["periods"][-1]))
        month = np.array([x[5:7] for x in d])
        both = np.isin(month, list(set(month[first]) & set(month[last])))
        half = first & (np.cumsum(first) <= first.sum() // 2)
        if min((first & both).sum(), (last & both).sum(), half.sum()) < 3:
            print(f"track {k}: too few passes, left out")
            continue
        db = on_map(area, fs, level)
        t.append(change(db, first & both, last & both)[0]), quiet.append(change(db, half, first & ~half)[0])
        used.append((d[first & both], d[last & both]))
        del db
        print(f"track {k}: {len(used[-1][0])} passes before, {len(used[-1][1])} after", flush=True)
    if not t:
        raise SystemExit("no track has three passes in the same months of both periods")
    now, calm = combine(t), combine(quiet)
    r, c = map(np.array, area.pixels([p["lon"] for p in area.pois], [p["lat"] for p in area.pois])) if area.pois else ([], [])
    y, x = np.ogrid[:roofs.shape[0], :roofs.shape[1]]
    at = {p["name"]: roofs & ((y - a) ** 2 + (x - b) ** 2 <= (p["radius_m"] / 10) ** 2) for p, a, b in zip(area.pois, r, c) if p.get("radius_m")}
    at = {k: v for k, v in at.items() if v.sum() >= 50}
    intact = [p["name"] for p in area.pois if p.get("intact") and p["name"] in at]
    def limit(m, but=None):
        by = [at[k] for k in intact if k != but]
        return float(np.percentile(m[np.any(by, 0)] if by else calm[roofs], 95))
    places = {k: dict(changed=round(float((now[v] > limit(now, k)).mean()), 4), quiet=round(float((calm[v] > limit(calm, k)).mean()), 4), intact=k in intact) for k, v in at.items()}
    gone = roofs & (now > limit(now))
    before, after = (sorted(str(d) for u in used for d in u[i]) for i in (0, 1))
    res = dict(satellite=area.radar["satellite"], tracks=len(used), before=[before[0], before[-1], len(before)], after=[after[0], after[-1], len(after)], level=round(limit(now), 2),
               level_from="places marked intact" if intact else "the quiet period", changed_m2=int(gone.sum()) * 100, changed_share=round(float(gone.sum() / max(roofs.sum(), 1)), 4), places=places)
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out / "radar.tif", "w", driver="GTiff", height=now.shape[0], width=now.shape[1], count=3, dtype="float32", crs=f"EPSG:{area.epsg}", transform=area.transform, compress="deflate", tiled=True) as dst:
        for n, (name, v) in enumerate({"radar change (about 1 where nothing changed)": now, "the same between two halves of the first period": calm, "roofs that changed": gone}.items(), 1):
            dst.write(v.astype(np.float32), n)
            dst.set_band_description(n, name)
    (out / "radar.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--wifi", help="only download while the computer is on this network")
    ap.add_argument("--max-mb", type=float, help="stop once this much has been received")
    ap.add_argument("--limit", type=int, help="fetch at most this many passes now")
    ap.add_argument("--compare", action="store_true", help="download nothing: compare the passes that are here, and add the result to the report")
    a = ap.parse_args()
    if a.compare:
        from . import report
        warnings.simplefilter("ignore")
        print(json.dumps(compare(Area.load(a.area)), indent=1))
        report.refresh(Area.load(a.area))
    else:
        build(Area.load(a.area), a.wifi, a.limit, a.max_mb)
