"""Training tiles for phase 2 (NEXT_STEPS.md, step 5): 10 cm aerial orthophotos of Catalan towns.

    python -m satsr.traindata2                       # data/tiles/train2/ and satsr/manifests/train2.json
    python -m satsr.traindata2 --towns 20            # fewer towns, for a quick start

Source: ICGC "orto-local", 10 cm RGB orthophotos of Catalan municipalities, 2021-2025, cloud-optimised
GeoTIFFs in EPSG:25831, CC BY 4.0 (https://datacloud.icgc.cat/datacloud/orto-local/tif_unzip/). The
scenery is Mediterranean: dense old towns, flat roofs, terraces, farmland, coast.

Each tile is a 120 m square of native 10 cm pixels (1200 px), read as is: no resampling, so the truth
is exactly what the camera recorded. Every phase-2 grid is a whole multiple of 10 cm (0.2 m x2,
0.3 m x3, 0.4 m x4, 0.5 m x5), so training inputs and targets are made from it by whole-number
area averages and the training degradation, never by fractional resampling.

Towns are drawn at random (fixed seed) from the listing; within a town, the most edge-rich 120 m
cells of a coarse look are taken, at least one cell apart, skipping cells that touch the mosaic's
blank surround. None of these towns is in any test or validation set.
"""

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.windows import Window

from . import protocol
from .data import load_tile, pixel_sha256  # also sets the GDAL HTTP options
from .finedata import blank_fraction

BASE = "https://datacloud.icgc.cat"
LISTING = BASE + "/datacloud/orto-local/tif_unzip/"
OUT = protocol.DATA_DIR / "tiles" / "train2"
MANIFEST = protocol.MANIFEST_DIR / "train2.json"
TILE_M, GSD = 120, 0.10
PX = round(TILE_M / GSD)            # 1200
COARSE = 64                         # overview factor for the coarse look (6.4 m pixels)


def towns() -> list[dict]:
    html = requests.get(LISTING, timeout=120).text
    out = []
    for size, href in re.findall(r'(\d+) <A HREF="([^"]*orto-local-rgb-10cm-[a-z0-9_-]+-20\d\d\.tif)"', html):
        m = re.search(r"orto-local-rgb-10cm-(.+)-(20\d\d)\.tif$", href)
        out.append({"town": m.group(1), "year": int(m.group(2)), "url": BASE + href, "bytes": int(size)})
    return out


def cells(ds) -> list[tuple[float, int, int]]:
    """(edge score, col, row) of every 120 m cell, from the overview, best first."""
    h, w = ds.height // COARSE, ds.width // COARSE
    img = ds.read([1, 2, 3], out_shape=(3, h, w), resampling=Resampling.average).transpose(1, 2, 0)
    blank = (img.max(axis=2) <= 6) | (img.min(axis=2) >= 250)
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 40, 90) > 0
    n = PX // COARSE                 # 18 coarse pixels per cell
    out = []
    for j in range(h // n):
        for i in range(w // n):
            sl = (slice(j * n, (j + 1) * n), slice(i * n, (i + 1) * n))
            if not blank[sl].any():
                out.append((float(edges[sl].mean()), i * PX, j * PX))
    return sorted(out, reverse=True)


def from_town(t: dict, want: int) -> list[tuple[dict, np.ndarray]]:
    for attempt in range(3):
        try:
            got, taken = [], []
            with rasterio.open(t["url"]) as ds:
                if abs(ds.res[0] - GSD) > 1e-6:
                    return []
                for score, col, row in cells(ds):
                    if len(got) >= want:
                        break
                    if any(abs(col - c) < 2 * PX and abs(row - r) < 2 * PX for c, r in taken):
                        continue
                    if col + PX > ds.width or row + PX > ds.height:      # the overview rounds the edge
                        continue
                    rgb = np.ascontiguousarray(ds.read([1, 2, 3], window=Window(col, row, PX, PX)).transpose(1, 2, 0))
                    taken.append((col, row))
                    if rgb.shape[:2] != (PX, PX) or blank_fraction(rgb) > 0.01:
                        continue
                    x0, y0 = ds.transform * (col, row)
                    got.append(({"town": t["town"], "year": t["year"], "url": t["url"], "col": col, "row": row,
                                 "x0": round(x0, 2), "y0": round(y0, 2), "epsg": ds.crs.to_epsg(),
                                 "edge_score": round(score, 4), "sha256": pixel_sha256(rgb)}, rgb))
            return got
        except (rasterio.errors.RasterioIOError, requests.RequestException) as e:
            print(f"  {t['town']} attempt {attempt + 1}: {str(e)[:90]}", flush=True)
            time.sleep(20 * (attempt + 1))
    return []


def build(n_towns: int, per_town: int, workers: int, seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    allt = towns()
    rng = random.Random(seed)
    latest = {}
    for t in sorted(allt, key=lambda t: t["year"]):      # one mosaic per town, the newest
        latest[t["town"]] = t
    chosen = sorted(latest.values(), key=lambda t: t["town"])
    rng.shuffle(chosen)
    chosen = chosen[:n_towns]
    tiles = json.loads(MANIFEST.read_text())["tiles"] if MANIFEST.exists() else []
    done_towns = {t["town"] for t in tiles}
    todo = [t for t in chosen if t["town"] not in done_towns]
    print(f"{len(allt)} mosaics, {len(latest)} towns; taking {len(chosen)}, {len(todo)} still to do", flush=True)

    def save():
        MANIFEST.write_text(json.dumps({"source": "ICGC orto-local 10 cm RGB, CC BY 4.0", "listing": LISTING,
                                        "tile_m": TILE_M, "gsd_m": GSD, "seed": seed, "method": __doc__.split("\n\n")[2].strip(),
                                        "n": len(tiles), "tiles": tiles}, indent=1) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        for k, got in enumerate(ex.map(lambda t: from_town(t, per_town), todo)):
            for meta, rgb in got:
                name = f"{meta['town']}_{meta['col']}_{meta['row']}.png"
                cv2.imwrite(str(OUT / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                tiles.append(dict(meta, file=name))
            save()
            print(f"  {k + 1}/{len(todo)} {todo[k]['town']}: {len(got)} tiles ({len(tiles)} in all)", flush=True)
    save()
    print(f"wrote {MANIFEST} ({len(tiles)} tiles from {len({t['town'] for t in tiles})} towns)")


def load(limit: int | None = None) -> list[tuple[dict, np.ndarray]]:
    tiles = json.loads(MANIFEST.read_text())["tiles"]
    return [(t, load_tile(OUT / t["file"])) for t in (tiles[:limit] if limit else tiles)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--towns", type=int, default=120)
    ap.add_argument("--per-town", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=protocol.SEED)
    a = ap.parse_args()
    build(a.towns, a.per_town, a.workers, a.seed)


if __name__ == "__main__":
    main()
