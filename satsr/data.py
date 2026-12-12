"""Build the HR tile sets from the Maxar Open Data Program.

    python -m satsr.data --split test                  # crawl, choose tiles, write PNGs + manifest
    python -m satsr.data --split test --from-manifest  # re-download exactly the committed tiles

Tiles are read straight from the cloud-optimised GeoTIFFs with HTTP range
requests, so only the chosen windows are downloaded. The manifest records each
tile's source URL, pixel window and a SHA-256 of its pixels, so anyone can
rebuild the same set and check it.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from urllib.parse import urljoin

# GDAL reads the COGs over HTTP; these keep it from listing S3 "directories".
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_CACHEMAX", "200")  # MB; the default (5% of RAM per process) is too much here

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import requests  # noqa: E402
from rasterio.windows import Window  # noqa: E402

from . import buildings, protocol  # noqa: E402

BASE = "https://maxar-opendata.s3.amazonaws.com/events/"
STAC_CACHE = protocol.DATA_DIR / "cache" / "stac"
OVERVIEW = 16  # the coarse look used to find candidate windows


def get_json(url: str) -> dict:
    STAC_CACHE.mkdir(parents=True, exist_ok=True)
    cached = STAC_CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if cached.exists():
        return json.loads(cached.read_text())
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            cached.write_text(r.text)
            return r.json()
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def item_urls(event: str) -> list[str]:
    root = BASE + event + "/collection.json"
    urls = []
    for link in get_json(root)["links"]:
        if link["rel"] != "child":
            continue
        acq_url = urljoin(root, link["href"])
        for item in get_json(acq_url)["links"]:
            if item["rel"] == "item":
                urls.append(urljoin(acq_url, item["href"]))
    return sorted(set(urls))


def item_info(url: str, event: str) -> dict:
    d = get_json(url)
    p = d["properties"]
    return {
        "event": event,
        "item": url,
        "visual": urljoin(url, d["assets"]["visual"]["href"]),
        "catalog_id": p.get("catalog_id"),
        "platform": p.get("platform"),
        "gsd_nominal": p.get("gsd"),
        "datetime": p.get("datetime"),
        "quadkey": p.get("quadkey"),
        "epsg": p.get("proj:epsg"),
        "off_nadir": p.get("view:off_nadir"),
        "clouds_percent": p.get("tile:clouds_percent"),
    }


def tile_stats(rgb: np.ndarray) -> dict:
    """The quantities protocol.TILE_FILTER thresholds (see the comments there)."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grey, 100, 200)
    min_len = round(protocol.TILE_FILTER["min_segment_length_m"] / protocol.HR_GSD_M)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=min_len, maxLineGap=3)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    g = cv2.GaussianBlur(grey.astype(np.float32), (0, 0), 3)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    small = cv2.resize(grey, (125, 125), interpolation=cv2.INTER_AREA).astype(np.float32)
    return {
        "nodata": bool(np.any(np.all(rgb == 0, axis=2))),
        "cloud_fraction": float(np.mean((grey > 140) & (sat < 45) & (grad < 6))),
        "low_freq_std": float(cv2.GaussianBlur(small, (0, 0), 4).std()),
        "line_segments": 0 if segs is None else int(len(segs)),
        "edge_density": float(np.mean(edges > 0)),
    }


def tile_ok(stats: dict) -> bool:
    f = protocol.TILE_FILTER
    return (
        not stats["nodata"]
        and stats["cloud_fraction"] <= f["max_cloud_fraction"]
        and stats["low_freq_std"] >= f["min_low_freq_std"]
        and stats["line_segments"] >= f["min_line_segments"]
    )


def item_ok(info: dict) -> bool:
    f = protocol.TILE_FILTER
    return ((info["clouds_percent"] or 0) <= f["max_item_clouds_percent"]
            and (info["gsd_nominal"] or 1.0) <= f["max_gsd_nominal_m"]
            and info["platform"] not in f["platforms_excluded"])


def ground_res(ds) -> tuple[float, float]:
    """Pixel size on the ground in metres (x, y), for projected or geographic rasters."""
    rx, ry = abs(ds.transform.a), abs(ds.transform.e)
    if ds.crs and ds.crs.is_geographic:
        lat = math.radians((ds.bounds.top + ds.bounds.bottom) / 2)
        m_lat = 111132.92 - 559.82 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat)
        m_lon = 111412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat)
        return rx * m_lon, ry * m_lat
    return rx, ry


def read_size(ds) -> tuple[int, int]:
    """Source window (width, height) in pixels that covers one HR tile at HR_GSD_M."""
    gx, gy = ground_res(ds)
    span = protocol.TILE * protocol.HR_GSD_M
    return round(span / gx), round(span / gy)


def to_tile(window_rgb: np.ndarray) -> np.ndarray:
    """Resample a source window to the TILE x TILE HR grid (area average)."""
    t = protocol.TILE
    if window_rgb.shape[:2] == (t, t):
        return window_rgb
    return cv2.resize(window_rgb, (t, t), interpolation=cv2.INTER_AREA)


def read_window(href: str, col: int, row: int, w: int, h: int) -> np.ndarray:
    with rasterio.open(href) as ds:
        arr = ds.read((1, 2, 3), window=Window(col, row, w, h), boundless=False)
    return to_tile(np.ascontiguousarray(arr.transpose(1, 2, 0)))


def pixel_sha256(rgb: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(rgb.shape).encode())
    h.update(np.ascontiguousarray(rgb).tobytes())
    return h.hexdigest()


def tiles_from_item(info: dict, max_tiles: int, rng_seed: str,
                    min_buildings: int = 0) -> list[tuple[dict, np.ndarray]]:
    """Choose up to max_tiles windows in one image that pass the protocol filter."""
    rng = random.Random(rng_seed)
    try:
        with rasterio.open(info["visual"]) as ds:
            w, h = ds.width, ds.height
            rw, rh = read_size(ds)
            gx, gy = ground_res(ds)
            counts = None
            if min_buildings:
                # Footprint centroids binned on the window grid, before any pixels are read.
                cx, cy = buildings.centroid_pixels(ds.transform, ds.crs, w, h)
                counts = {}
                for col, row in zip((cx // rw).astype(int), (cy // rh).astype(int)):
                    key = (int(col) * rw, int(row) * rh)
                    counts[key] = counts.get(key, 0) + 1
            # A coarse look at the whole image (served from the COG overviews)
            # rules out windows that touch nodata.
            coarse = ds.read((1, 2, 3), out_shape=(3, h // OVERVIEW, w // OVERVIEW)).transpose(1, 2, 0)
            cw, ch = rw // OVERVIEW, rh // OVERVIEW
            candidates = []
            for row in range(0, h - rh + 1, rh):
                for col in range(0, w - rw + 1, rw):
                    if counts is not None and counts.get((col, row), 0) < min_buildings:
                        continue
                    patch = coarse[row // OVERVIEW: row // OVERVIEW + ch, col // OVERVIEW: col // OVERVIEW + cw]
                    if patch.shape[:2] != (ch, cw) or np.any(np.all(patch == 0, axis=2)):
                        continue
                    candidates.append((col, row))
            rng.shuffle(candidates)
            out = []
            for col, row in candidates[: max_tiles * 6]:
                src = ds.read((1, 2, 3), window=Window(col, row, rw, rh)).transpose(1, 2, 0)
                rgb = to_tile(np.ascontiguousarray(src))
                if np.any(np.all(src == 0, axis=2)):
                    continue
                stats = tile_stats(rgb)
                if not tile_ok(stats):
                    continue
                if counts is not None:
                    stats["buildings"] = counts.get((col, row), 0)
                meta = dict(info, col=col, row=row, read_w=rw, read_h=rh,
                            source_gsd_m=[round(gx, 4), round(gy, 4)], hr_gsd_m=protocol.HR_GSD_M,
                            stats={k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()},
                            sha256=pixel_sha256(rgb))
                out.append((meta, rgb))
                if len(out) >= max_tiles:
                    break
            return out
    except (rasterio.errors.RasterioIOError, IndexError) as e:
        print(f"  skip {info['visual']}: {e}")
        return []


def beirut_items() -> list[dict]:
    b = protocol.BEIRUT
    return [{"event": "Beirut-OAM-2020-06-09", "item": b["url"], "visual": b["url"],
             "catalog_id": "oam-5f3350077ef1c4000631d8ce", "platform": "Maxar (OpenAerialMap)",
             "gsd_nominal": 0.42, "datetime": "2020-06-09", "quadkey": "beirut", "epsg": 4326,
             "off_nadir": None, "clouds_percent": 0, "licence": b["licence"]}]


def build(split: str, workers: int = 4) -> None:
    events = protocol.SPLITS[split]
    per_event = protocol.TILES_PER_SPLIT[split] // max(1, len(events))
    max_per_item = protocol.MAX_TILES_PER_ITEM[split]
    out_dir = protocol.DATA_DIR / "tiles" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    if split == "beirut":
        info = beirut_items()[0]
        got = tiles_from_item(info, per_event_n := protocol.TILES_PER_SPLIT[split], f"{protocol.SEED}-beirut",
                              protocol.MIN_BUILDINGS[split])
        for meta, rgb in got[:per_event_n]:
            name = f"{len(tiles):04d}_beirut_{meta['col']}_{meta['row']}.png"
            cv2.imwrite(str(out_dir / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            tiles.append(dict(meta, file=name))
        write_manifest(split, tiles)
        return
    # One part file per finished event, so a crash or kill loses at most the
    # event in progress; a rerun skips the events already done.
    parts = protocol.MANIFEST_DIR / ".parts" / split
    parts.mkdir(parents=True, exist_ok=True)
    min_b = protocol.MIN_BUILDINGS[split]
    for ei, event in enumerate(events):
        part = parts / f"{ei:02d}_{event}.json"
        if part.exists():
            done = json.loads(part.read_text())
            if all((out_dir / t["file"]).exists() for t in done):
                print(f"[{split}] {event}: already done ({len(done)} tiles)")
                tiles.extend(done)
                continue
        urls = item_urls(event)
        random.Random(f"{protocol.SEED}-{event}").shuffle(urls)
        print(f"[{split}] {event}: {len(urls)} items, taking {per_event} tiles")
        kept: list[dict] = []
        with cf.ThreadPoolExecutor(workers) as pool:
            for start in range(0, len(urls), workers):
                batch = urls[start: start + workers]
                infos = [i for i in pool.map(lambda u: item_info(u, event), batch) if item_ok(i)]
                seeds = [f"{protocol.SEED}-{i['item']}" for i in infos]
                # map keeps item order, so the selection is deterministic
                for res in pool.map(lambda a: tiles_from_item(a[0], max_per_item, a[1], min_b), zip(infos, seeds)):
                    for meta, rgb in res:
                        if len(kept) >= per_event:
                            break
                        name = f"{ei:02d}{len(kept):03d}_{meta['catalog_id']}_{meta['quadkey']}_{meta['col']}_{meta['row']}.png"
                        cv2.imwrite(str(out_dir / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        kept.append(dict(meta, file=name))
                    del res
                print(f"  {min(start + workers, len(urls))}/{len(urls)} items -> {len(kept)} tiles")
                if len(kept) >= per_event:
                    break
        if len(kept) < per_event:
            print(f"  WARNING: only {len(kept)} tiles for {event}")
        part.write_text(json.dumps(kept, indent=1) + "\n")
        tiles.extend(kept)
    write_manifest(split, tiles)


def write_manifest(split: str, tiles: list[dict]) -> None:
    protocol.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "split": split,
        "protocol_version": protocol.PROTOCOL_VERSION,
        "source": protocol.BEIRUT if split == "beirut" else protocol.SOURCE,
        "hr_gsd_m": protocol.HR_GSD_M,
        "tile_size": protocol.TILE,
        "filter": protocol.TILE_FILTER,
        "n": len(tiles),
        "tiles": tiles,
    }
    path = protocol.MANIFEST_DIR / f"{split}.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {path} ({len(tiles)} tiles)")


def rebuild_from_manifest(split: str, workers: int = 8) -> None:
    manifest = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())
    out_dir = protocol.DATA_DIR / "tiles" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    def fetch(t):
        path = out_dir / t["file"]
        if path.exists() and pixel_sha256(load_tile(path)) == t["sha256"]:
            return "ok"
        rgb = read_window(t["visual"], t["col"], t["row"], t["read_w"], t["read_h"])
        if pixel_sha256(rgb) != t["sha256"]:
            return f"MISMATCH {t['file']}"
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return "downloaded"

    with cf.ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(fetch, manifest["tiles"]))
    bad = [r for r in results if r.startswith("MISMATCH")]
    print(f"{split}: {results.count('ok')} present, {results.count('downloaded')} downloaded, {len(bad)} mismatched")
    if bad:
        raise SystemExit("\n".join(bad))


def load_tile(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_split(split: str, limit: int | None = None) -> list[tuple[dict, np.ndarray]]:
    manifest = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())
    tiles = manifest["tiles"][:limit] if limit else manifest["tiles"]
    root = protocol.DATA_DIR / "tiles" / split
    return [(t, load_tile(root / t["file"])) for t in tiles]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(protocol.SPLITS), required=True)
    ap.add_argument("--from-manifest", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.from_manifest:
        rebuild_from_manifest(a.split, a.workers)
    else:
        build(a.split, a.workers)


if __name__ == "__main__":
    main()
