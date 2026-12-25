"""Building footprints from Microsoft's Global ML Building Footprints (CDLA-Permissive-2.0).

Used to choose test tiles that contain buildings, and later to score how well
buildings can be detected on super-resolved images. Footprints come in one
file per Bing-maps zoom-9 quadkey; each line is a GeoJSON feature in WGS84.

    from satsr.buildings import count_in_window
"""

import csv
import gzip
import io
import json
import math
import threading
from functools import lru_cache

import numpy as np
import requests
from rasterio.warp import transform as warp_transform

from . import protocol

LINKS_URL = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
CACHE = protocol.DATA_DIR / "cache" / "buildings"
LICENCE = "Microsoft Global ML Building Footprints, CDLA-Permissive-2.0"
_lock = threading.Lock()


def quadkey(lon: float, lat: float, z: int = 9) -> str:
    """Bing-maps quadkey of the tile containing (lon, lat) at zoom z."""
    lat = max(min(lat, 85.05112878), -85.05112878)
    n = 2**z
    x = int((lon + 180.0) / 360.0 * n)
    s = math.sin(math.radians(lat))
    y = int((0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n)
    x, y = min(max(x, 0), n - 1), min(max(y, 0), n - 1)
    digits = []
    for i in range(z, 0, -1):
        mask = 1 << (i - 1)
        digits.append(str((1 if x & mask else 0) + (2 if y & mask else 0)))
    return "".join(digits)


@lru_cache(maxsize=1)
def links() -> dict[str, list[str]]:
    path = CACHE / "dataset-links.csv"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        r = requests.get(LINKS_URL, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    out: dict[str, list[str]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["QuadKey"].zfill(9), []).append(row["Url"])
    return out


def _download(url: str) -> bytes:
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise
    raise RuntimeError("unreachable")


@lru_cache(maxsize=64)
def polygons(qk: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """(centroids lon/lat (N, 2), rings) for every footprint in one zoom-9 quadkey."""
    cache = CACHE / f"{qk}.npz"
    with _lock:
        if not cache.exists():
            rings = []
            for url in links().get(qk, []):
                with gzip.open(io.BytesIO(_download(url)), "rt") as f:
                    for line in f:
                        geom = json.loads(line)["geometry"]
                        coords = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
                        rings.append(np.asarray(coords, dtype=np.float64)[:, :2])
            CACHE.mkdir(parents=True, exist_ok=True)
            lengths = np.array([len(r) for r in rings], dtype=np.int64)
            flat = np.concatenate(rings) if rings else np.zeros((0, 2))
            part = cache.with_name(cache.name + ".part")          # a file cut short by a power failure must not pass for the real one
            with open(part, "wb") as f:
                np.savez_compressed(f, lengths=lengths, flat=flat)
            part.replace(cache)
    d = np.load(cache)
    rings = np.split(d["flat"], np.cumsum(d["lengths"])[:-1]) if len(d["lengths"]) else []
    cents = np.array([r[:-1].mean(axis=0) if len(r) > 1 else r[0] for r in rings]) if rings else np.zeros((0, 2))
    return cents, rings


def centroid_pixels(transform, crs, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (x, y) of every footprint centroid that falls inside the image."""
    corners = window_lonlat_corners(transform, crs, 0, 0, width, height)
    lon0, lon1 = min(c[0] for c in corners), max(c[0] for c in corners)
    lat0, lat1 = min(c[1] for c in corners), max(c[1] for c in corners)
    qks = sorted({quadkey(lon, lat) for lon in np.linspace(lon0, lon1, 4) for lat in np.linspace(lat0, lat1, 4)})
    pts = [c for qk in qks for c in [polygons(qk)[0]] if len(c)]
    if not pts:
        return np.zeros(0), np.zeros(0)
    cents = np.concatenate(pts)
    cents = cents[(cents[:, 0] >= lon0) & (cents[:, 0] <= lon1) & (cents[:, 1] >= lat0) & (cents[:, 1] <= lat1)]
    if not len(cents):
        return np.zeros(0), np.zeros(0)
    xs, ys = warp_transform("EPSG:4326", crs, cents[:, 0].tolist(), cents[:, 1].tolist())
    inv = ~transform
    px = np.array([inv * (x, y) for x, y in zip(xs, ys)])
    keep = (px[:, 0] >= 0) & (px[:, 0] < width) & (px[:, 1] >= 0) & (px[:, 1] < height)
    return px[keep, 0], px[keep, 1]


def window_lonlat_corners(transform, crs, col: int, row: int, size: int,
                          height: int | None = None) -> list[tuple[float, float]]:
    h = size if height is None else height
    xs, ys = [], []
    for dc, dr in ((0, 0), (size, 0), (0, h), (size, h)):
        x, y = transform * (col + dc, row + dr)
        xs.append(x)
        ys.append(y)
    lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
    return list(zip(lons, lats))


def footprints_in_window(transform, crs, col: int, row: int, size: int) -> list[np.ndarray]:
    """Footprint rings (in window pixel coordinates) whose centroid falls inside the window."""
    corners = window_lonlat_corners(transform, crs, col, row, size)
    qks = sorted({quadkey(lon, lat) for lon, lat in corners})
    lon0, lon1 = min(c[0] for c in corners), max(c[0] for c in corners)
    lat0, lat1 = min(c[1] for c in corners), max(c[1] for c in corners)
    inv = ~transform
    out = []
    for qk in qks:
        cents, rings = polygons(qk)
        if not len(cents):
            continue
        near = np.where((cents[:, 0] >= lon0) & (cents[:, 0] <= lon1) & (cents[:, 1] >= lat0) & (cents[:, 1] <= lat1))[0]
        for i in near:
            ring = rings[i]
            xs, ys = warp_transform("EPSG:4326", crs, ring[:, 0].tolist(), ring[:, 1].tolist())
            px = np.array([inv * (x, y) for x, y in zip(xs, ys)]) - (col, row)
            c = px[:-1].mean(axis=0) if len(px) > 1 else px[0]
            if 0 <= c[0] < size and 0 <= c[1] < size:
                out.append(px)
    return out


def count_in_window(transform, crs, col: int, row: int, size: int) -> int:
    return len(footprints_in_window(transform, crs, col, row, size))
