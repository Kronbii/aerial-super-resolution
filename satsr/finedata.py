"""Ground-truth tiles for phase 2 (protocol.FINE): 0.05 m tiles cut from OpenAerialMap mosaics.

    python -m satsr.finedata                 # build data/tiles/fine/ and satsr/manifests/fine.json
    python -m satsr.finedata --from-manifest # rebuild the same tiles from the manifest

Each tile is a 120 m square on the mosaic's UTM grid. Its full-resolution pixels (2-5 cm) are
read and area-averaged to 0.05 m, so every truth pixel is a mean of measured pixels. Windows
are chosen per mosaic from a coarse look: fully inside the image, then the most edge-rich
ones (buildings, roads, vehicles), a fixed number per place, at least one tile apart. Each
tile carries its split: validation places (protocol.FINE["val_places"]) or test.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from . import protocol
from .data import load_tile, pixel_sha256  # also sets the GDAL HTTP options

F = protocol.FINE
PX = round(F["tile_m"] / F["truth_gsd_m"])          # 2400
OUT = protocol.DATA_DIR / "tiles" / "fine"
MANIFEST = protocol.MANIFEST_DIR / "fine.json"
COARSE_M = 1.0                                       # the coarse look, metres per pixel
DARK = 6                                             # near-black, in these JPEG mosaics
MAX_BLANK = 0.03                                     # largest solid blank region a tile may hold


def meta(item_id: str) -> dict:
    r = requests.get(f"{F['source']['api']}/{item_id}", timeout=60)
    r.raise_for_status()
    return r.json()["results"]


def utm_epsg(lon: float, lat: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def native_m(ds) -> float:
    """Approximate pixel size in metres (degrees converted at the image's latitude)."""
    if ds.crs.is_geographic:
        lat = (ds.bounds.top + ds.bounds.bottom) / 2
        return abs(ds.res[0]) * 111_320 * np.cos(np.radians(lat))
    return abs(ds.res[0])


def candidates(ds, epsg: int) -> list[tuple[float, float, float]]:
    """(score, x0, y0) of every 120 m window fully inside the image, best first. y0 is the top edge."""
    t = F["tile_m"]
    with WarpedVRT(ds, crs=f"EPSG:{epsg}", resampling=Resampling.average) as v:
        left, bottom, right, top = v.bounds
    x0 = np.floor(left / t) * t + t
    y1 = np.ceil(top / t) * t - t
    nx, ny = int((right - x0) // t), int((y1 - bottom) // t)
    if nx < 1 or ny < 1:
        return []
    n = round(t / COARSE_M)
    tr = Affine(COARSE_M, 0, x0, 0, -COARSE_M, y1)
    # Warp from the overview closest to 1 m, not from the full 2-5 cm image: a large mosaic is
    # 1-2 GB at full resolution, its overviews a few MB.
    level = -1
    for k, of in enumerate(ds.overviews(1)):
        if native_m(ds) * of <= COARSE_M:
            level = k
    src = rasterio.open(ds.name, overview_level=level) if level >= 0 else ds
    try:
        with WarpedVRT(src, crs=f"EPSG:{epsg}", transform=tr, width=nx * n, height=ny * n,
                       resampling=Resampling.average) as v:
            img = v.read([1, 2, 3]).transpose(1, 2, 0)
    finally:
        if src is not ds:
            src.close()
    valid = img.max(axis=2) > DARK
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 60, 120) > 0
    out = []
    for j in range(ny):
        for i in range(nx):
            sl = (slice(j * n, (j + 1) * n), slice(i * n, (i + 1) * n))
            if valid[sl].mean() > 0.999:
                out.append((float(edges[sl].mean()), x0 + i * t, y1 - j * t))
    return sorted(out, reverse=True)


def blank_fraction(rgb: np.ndarray) -> float:
    """Share of the tile taken by its largest solid near-black or near-white region. Mosaics
    pad their edges with either; shadows and bright roofs are near-black or near-white too,
    but in many small pieces."""
    worst = 0
    for mask in (rgb.max(axis=2) <= DARK, rgb.min(axis=2) >= 253):
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if n > 1:
            worst = max(worst, int(stats[1:, cv2.CC_STAT_AREA].max()))
    return worst / rgb[..., 0].size


def cut(ds, epsg: int, x0: float, y0: float) -> np.ndarray | None:
    """The 0.05 m truth tile whose top-left corner is (x0, y0) in UTM, or None if it touches no-data."""
    t, g = F["tile_m"], F["truth_gsd_m"]
    crs = f"EPSG:{epsg}"
    b = transform_bounds(crs, ds.crs, x0, y0 - t, x0 + t, y0, densify_pts=5)
    w = from_bounds(*b, ds.transform)
    c0, r0 = int(np.floor(w.col_off)) - 8, int(np.floor(w.row_off)) - 8
    c1, r1 = int(np.ceil(w.col_off + w.width)) + 8, int(np.ceil(w.row_off + w.height)) + 8
    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
    if win.col_off < 0 or win.row_off < 0 or win.col_off + win.width > ds.width or win.row_off + win.height > ds.height:
        return None
    rgb = np.zeros((PX, PX, 3), np.uint8)
    for b in range(3):                               # one band at a time: a 2 cm window is 40 megapixels
        src = ds.read(b + 1, window=win)
        dst = np.zeros((PX, PX), np.float32)
        reproject(src, dst, src_transform=ds.window_transform(win), src_crs=ds.crs,
                  dst_transform=Affine(g, 0, x0, 0, -g, y0), dst_crs=crs, resampling=Resampling.average)
        rgb[..., b] = np.clip(np.rint(dst), 0, 255)
    return None if blank_fraction(rgb) > MAX_BLANK else rgb


def from_item(place: str, item_id: str, want: int, taken: list[tuple[int, float, float]]) -> list[tuple[dict, np.ndarray]]:
    m = meta(item_id)
    lon, lat = (m["bbox"][0] + m["bbox"][2]) / 2, (m["bbox"][1] + m["bbox"][3]) / 2
    epsg = utm_epsg(lon, lat)
    out = []
    with rasterio.open(m["uuid"]) as ds:
        with WarpedVRT(ds, crs=f"EPSG:{epsg}") as v:
            native = float(abs(v.transform.a))
        if native > F["max_source_gsd_m"]:
            print(f"  skip {m['title']}: {native * 100:.1f} cm")
            return []
        for score, x0, y0 in candidates(ds, epsg):
            if len(out) >= want:
                break
            gap = F["min_spacing_tiles"] * F["tile_m"]
            if any(e == epsg and abs(x0 - x) < gap and abs(y0 - y) < gap for e, x, y in taken):
                continue
            rgb = cut(ds, epsg, x0, y0)
            if rgb is None:
                continue
            taken.append((epsg, x0, y0))
            out.append(({
                "place": place, "split": "val" if place in F["val_places"] else "test", "item_id": item_id, "url": m["uuid"], "title": m.get("title", ""),
                "provider": m.get("provider", ""), "licence": m.get("properties", {}).get("license", ""),
                "acquired": (m.get("acquisition_start") or "")[:10], "platform": m.get("platform", ""),
                "native_gsd_m": round(native, 4), "epsg": epsg, "x0": x0, "y0": y0,
                "edge_score": round(score, 4), "sha256": pixel_sha256(rgb),
            }, rgb))
    return out


def build(workers: int = 4, places: list[str] | None = None) -> None:
    """Build every place, or only `places`, keeping the tiles other places already have."""
    OUT.mkdir(parents=True, exist_ok=True)
    per_place = F["tiles_per_place"]
    todo = {k: F["places"][k] for k in (places or F["places"])}
    kept = []
    if places and MANIFEST.exists():
        kept = [t for t in json.loads(MANIFEST.read_text())["tiles"] if t["place"] not in todo]

    def place_tiles(args):
        place, items = args
        got, taken = [], []
        for k, item in enumerate(items):
            # spread a place's quota over its mosaics, later ones filling what earlier ones lacked
            left = per_place - len(got)
            want = left if k == len(items) - 1 else min(left, -(-per_place // len(items)))
            for attempt in range(3):
                # The image host drops connections and DNS lookups now and then; a failed mosaic
                # is read again from the start (GDAL caches the blocks it already has).
                try:
                    got += from_item(place, item, want, list(taken))
                    taken += [(t["epsg"], t["x0"], t["y0"]) for t, _ in got]
                    break
                except (rasterio.errors.RasterioIOError, requests.RequestException) as e:
                    print(f"  {place} {item}, attempt {attempt + 1}: {str(e)[:90]}", flush=True)
                    time.sleep(20 * (attempt + 1))
        print(f"{place}: {len(got)} tiles", flush=True)
        return got

    order = list(F["places"])
    tiles = list(kept)

    def write_manifest():
        tiles.sort(key=lambda t: (order.index(t["place"]), t["file"]))
        MANIFEST.write_text(json.dumps({
            "split": "fine", "protocol_version": protocol.PROTOCOL_VERSION, "source": F["source"],
            "truth_gsd_m": F["truth_gsd_m"], "tile_px": PX, "method": __doc__.split("\n\n")[2].strip(),
            "n": len(tiles), "tiles": tiles}, indent=1) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        for got in ex.map(place_tiles, todo.items()):
            for meta_, rgb in got:
                name = f"{meta_['place']}_{meta_['item_id'][-6:]}_{int(meta_['x0'])}_{int(meta_['y0'])}.png"
                cv2.imwrite(str(OUT / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                tiles.append(dict(meta_, file=name))
            write_manifest()                         # after every place, so a stop keeps what is done
    for p in OUT.glob("*.png"):                      # tiles no longer in the manifest
        if p.name not in {t["file"] for t in tiles}:
            p.unlink()
    print(f"wrote {MANIFEST} ({len(tiles)} tiles)")


def rebuild() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for t in json.loads(MANIFEST.read_text())["tiles"]:
        p = OUT / t["file"]
        if p.exists() and pixel_sha256(load_tile(p)) == t["sha256"]:
            continue
        with rasterio.open(t["url"]) as ds:
            rgb = cut(ds, t["epsg"], t["x0"], t["y0"])
        if rgb is None or pixel_sha256(rgb) != t["sha256"]:
            bad += 1
            print(f"MISMATCH {t['file']}")
            continue
        cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if bad:
        raise SystemExit(f"{bad} tiles differ from the manifest")


def prune() -> None:
    """Drop tiles that fail the current blank-region check (tiles cut under an older check)."""
    m = json.loads(MANIFEST.read_text())
    keep = [t for t in m["tiles"] if blank_fraction(load_tile(OUT / t["file"])) <= MAX_BLANK]
    for t in m["tiles"]:
        if t not in keep:
            print(f"dropped {t['file']}")
            (OUT / t["file"]).unlink()
    m["tiles"], m["n"] = keep, len(keep)
    MANIFEST.write_text(json.dumps(m, indent=1) + "\n")


def load(limit: int | None = None, split: str = "test") -> list[tuple[dict, np.ndarray]]:
    tiles = [t for t in json.loads(MANIFEST.read_text())["tiles"] if t.get("split", "test") == split]
    return [(t, load_tile(OUT / t["file"])) for t in (tiles[:limit] if limit else tiles)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-manifest", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--places", nargs="+", default=None, choices=list(F["places"]))
    a = ap.parse_args()
    if a.prune:
        prune()
    elif a.from_manifest:
        rebuild()
    else:
        build(a.workers, a.places)


if __name__ == "__main__":
    main()
