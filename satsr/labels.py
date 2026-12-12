"""Building labels for every HR tile: Microsoft's footprints rasterised onto the tile grid.

    python -m satsr.labels --split test

Each tile gets a 16-bit PNG, data/labels/<split>/<tile stem>.png, in which pixel value i > 0
means "inside footprint i" (0 is background). Footprints that touch the tile are kept,
clipped at its edge. The building detector (satsr/segment.py) trains on these, and the
benchmark uses them to count which buildings each method lets the detector find.

Footprint files are one per Bing zoom-9 quadkey and can be hundreds of MB, so they are
streamed and only the footprints near a tile are kept. The quadkeys that test and val
tile selection already downloaded (data/cache/buildings/*.npz) are read from there.
Some quadkeys are listed under two regions (e.g. Turkey and Asia); the same footprint
in both is kept once.
"""

import argparse
import gzip
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rasterio
import requests
import urllib3
from affine import Affine
from rasterio.warp import transform as warp_transform

from . import buildings, protocol

OUT = protocol.DATA_DIR / "labels"
MARGIN_DEG = 0.0005   # ~50 m: footprints whose first vertex is this close to a tile are tested
MAX_FOOTPRINT_M2 = 20_000
MIN_SOLIDITY = 0.4    # area / convex-hull area


def tile_geo(tile: dict) -> tuple[Affine, str]:
    """Transform and CRS of the tile's own TILE x TILE pixel grid."""
    if tile["item"] == tile["visual"]:        # OpenAerialMap: the item is the image itself
        with rasterio.open(tile["visual"]) as ds:
            t, crs = ds.transform, ds.crs.to_string()
    else:
        from .data import get_json             # data imports buildings; import here
        a = get_json(tile["item"])["assets"]["visual"]
        t, crs = Affine(*a["proj:transform"][:6]), f"EPSG:{tile['epsg']}"
    s = protocol.TILE
    return t * Affine.translation(tile["col"], tile["row"]) * Affine.scale(tile["read_w"] / s, tile["read_h"] / s), crs


def lonlat_box(transform: Affine, crs: str) -> tuple[float, float, float, float]:
    s = protocol.TILE
    xs, ys = zip(*(transform * (c, r) for c, r in ((0, 0), (s, 0), (0, s), (s, s))))
    lons, lats = warp_transform(crs, "EPSG:4326", list(xs), list(ys))
    return min(lons), min(lats), max(lons), max(lats)


def _stream(url: str, boxes: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(indices of the boxes it falls in, ring) for every footprint in one file near any box."""
    for attempt in range(5):
        try:
            out = []
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with gzip.open(r.raw, "rt") as f:
                    for line in f:
                        geom = json.loads(line)["geometry"]
                        c = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
                        lon, lat = c[0][0], c[0][1]
                        hit = np.where((boxes[:, 0] <= lon) & (lon <= boxes[:, 2])
                                       & (boxes[:, 1] <= lat) & (lat <= boxes[:, 3]))[0]
                        if len(hit):
                            out.append((hit, np.asarray(c, dtype=np.float64)[:, :2]))
            return out
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError, EOFError) as e:
            if attempt == 4:
                raise
            print(f"  retry {attempt + 1} {url[-60:]}: {e}", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("unreachable")


def _cached(qk: str, boxes: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    _, rings = buildings.polygons(qk)
    out = []
    for ring in rings:
        lon, lat = ring[0]
        hit = np.where((boxes[:, 0] <= lon) & (lon <= boxes[:, 2]) & (boxes[:, 1] <= lat) & (lat <= boxes[:, 3]))[0]
        if len(hit):
            out.append((hit, ring))
    return out


def plausible(ring: np.ndarray, px_m2: float) -> bool:
    """False for the rare footprint that is not a building: a huge or very ragged polygon
    (seen wrapping a whole tank farm, or a field edge). Real roofs, even L- or U-shaped
    ones and warehouses, stay under these limits."""
    r = ring.astype(np.float32)
    area = cv2.contourArea(r) * px_m2
    hull = cv2.contourArea(cv2.convexHull(r)) * px_m2
    return area <= MAX_FOOTPRINT_M2 and (hull == 0 or area / hull >= MIN_SOLIDITY)


def rasterise(rings: list[np.ndarray], transform: Affine, crs: str) -> np.ndarray:
    """Instance raster (uint16, TILE x TILE): footprint i (1-based) where it covers a pixel centre."""
    s = protocol.TILE
    canvas = np.zeros((s, s), np.uint16)
    if not rings:
        return canvas
    flat = np.concatenate(rings)
    xs, ys = warp_transform("EPSG:4326", crs, flat[:, 0].tolist(), flat[:, 1].tolist())
    px, py = ~transform @ (np.asarray(xs), np.asarray(ys))
    pts = np.stack([px, py], axis=1) - 0.5                 # cv2 puts integer coordinates at pixel centres
    k = 1
    px_m2 = protocol.HR_GSD_M ** 2
    for ring in np.split(pts, np.cumsum([len(r) for r in rings])[:-1]):
        if ring[:, 0].max() < 0 or ring[:, 1].max() < 0 or ring[:, 0].min() > s or ring[:, 1].min() > s:
            continue
        if not plausible(ring, px_m2):
            continue
        cv2.fillPoly(canvas, [np.round(ring * 16).astype(np.int32)], color=k, shift=4)
        k += 1
        if k > 65535:
            raise ValueError("more than 65535 footprints in one tile")
    return canvas


def build(split: str, workers: int = 3, events: list[str] | None = None) -> None:
    tiles = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())["tiles"]
    if events:
        tiles = [t for t in tiles if t["event"] in events]
    out = OUT / split
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tiles if not (out / (t["file"].rsplit(".", 1)[0] + ".png")).exists()]
    print(f"{split}: {len(tiles)} tiles, {len(tiles) - len(todo)} already labelled", flush=True)
    geo = [tile_geo(t) for t in todo]
    boxes = np.array([lonlat_box(*g) for g in geo]).reshape(-1, 4)
    boxes += np.array([-MARGIN_DEG, -MARGIN_DEG, MARGIN_DEG, MARGIN_DEG])
    by_qk: dict[str, list[int]] = defaultdict(list)
    for i, (lon0, lat0, lon1, lat1) in enumerate(boxes):
        for qk in {buildings.quadkey(lon, lat) for lon in np.linspace(lon0, lon1, 3) for lat in np.linspace(lat0, lat1, 3)}:
            by_qk[qk].append(i)
    links = buildings.links()
    jobs = []   # (qk, url or None for the npz cache)
    for qk in sorted(by_qk):
        if (buildings.CACHE / f"{qk}.npz").exists():
            jobs.append((qk, None))
        else:
            jobs.extend((qk, u) for u in links.get(qk, []))
    print(f"  {len(by_qk)} footprint quadkeys, {sum(u is not None for _, u in jobs)} files to stream", flush=True)
    per_tile: dict[int, dict[tuple, np.ndarray]] = defaultdict(dict)

    def run(job):
        qk, url = job
        idx = np.array(by_qk[qk])
        got = _cached(qk, boxes[idx]) if url is None else _stream(url, boxes[idx])
        return [(idx[h], ring) for h, ring in got]

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for n, res in enumerate(ex.map(run, jobs), 1):
            for hits, ring in res:
                key = (len(ring), round(float(ring[:, 0].mean()), 7), round(float(ring[:, 1].mean()), 7))
                for i in hits:
                    per_tile[int(i)][key] = ring
            print(f"  {n}/{len(jobs)} files ({time.time() - t0:.0f}s)", flush=True)
    for i, t in enumerate(todo):
        lab = rasterise(list(per_tile[i].values()), *geo[i])
        p = out / (t["file"].rsplit(".", 1)[0] + ".png")
        tmp = p.with_suffix(".part.png")
        cv2.imwrite(str(tmp), lab)
        tmp.rename(p)
    write_manifest(split)


def write_manifest(split: str) -> None:
    tiles = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())["tiles"]
    rows = []
    for t in tiles:
        p = OUT / split / (t["file"].rsplit(".", 1)[0] + ".png")
        if p.exists():
            lab = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            ids, area = np.unique(lab[lab > 0], return_counts=True)
            rows.append({"file": t["file"], "event": t["event"], "footprints": int(len(ids)),
                         "building_fraction": round(float((lab > 0).mean()), 4)})
    path = protocol.MANIFEST_DIR / f"labels_{split}.json"
    path.write_text(json.dumps({"split": split, "source": buildings.LICENCE, "method": __doc__.split("\n\n")[1].strip(),
                                "n": len(rows), "tiles": rows}, indent=1) + "\n")
    print(f"wrote {path} ({len(rows)} tiles, {sum(r['footprints'] for r in rows)} footprints)")


def load_labels(split: str, tile: dict) -> np.ndarray:
    lab = cv2.imread(str(OUT / split / (tile["file"].rsplit(".", 1)[0] + ".png")), cv2.IMREAD_UNCHANGED)
    if lab is None:
        raise FileNotFoundError(f"no labels for {tile['file']}: run python -m satsr.labels --split {split}")
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--events", nargs="+", default=None)
    a = ap.parse_args()
    build(a.split, a.workers, a.events)


if __name__ == "__main__":
    main()
