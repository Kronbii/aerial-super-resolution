"""Real pairs for phase 2 (protocol.REAL_FINE): a 0.5 m class satellite image against a finer aerial
image of the same ground, taken days apart.

    python -m satsr.realfine find --event helene      # list candidate pairs -> manifests/realfine_pairs_<event>.json
    python -m satsr.realfine build --event helene     # cut, align and save tiles -> data/tiles/realfine/, manifests/realfine.json

The input is the satellite's 'visual' image area-averaged to 0.5 m on its own UTM grid. Each target
reference is the aerial image area-averaged onto the same grid at the target pixel size, after the
aerial image is moved onto the satellite image (see protocol.REAL_FINE['registration']) and its colours
mapped onto the input's. Nothing here looks at any super-resolution output, so tile selection cannot
favour a method.
"""

import argparse
import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import cv2
import numpy as np
import rasterio
import requests
from affine import Affine
from rasterio.warp import Resampling, reproject, transform_bounds

from . import protocol
from .data import get_json, load_tile, pixel_sha256  # also sets the GDAL HTTP options
from .finedata import blank_fraction, native_m

R = protocol.REAL_FINE
MAXAR = "https://maxar-opendata.s3.amazonaws.com/events/"
NOAA = "https://noaa-eri-pds.s3.amazonaws.com/"
OUT = protocol.DATA_DIR / "tiles" / "realfine"
MANIFEST = protocol.MANIFEST_DIR / "realfine.json"
SEARCH_M = 25.0
MAX_VEG = 0.4                 # windows that are more than 40% vegetation are not used
MAX_TRIES = 10                # windows tried per aerial tile before moving on (each costs ~25 s of downloads)
MIN_BUILDINGS = 2             # Microsoft footprints a 60 m window must hold
DARK = 6


def pairs_path(event: str) -> Path:
    return protocol.MANIFEST_DIR / f"realfine_pairs_{event}.json"


# --------------------------------------------------------------------------
# Finding pairs
# --------------------------------------------------------------------------
def retry(fn, *a, tries=4, **k):
    for i in range(tries):
        try:
            return fn(*a, **k)
        except (requests.RequestException, rasterio.errors.RasterioError, ValueError) as e:
            if i == tries - 1:
                raise
            print(f"  retry {i + 1}: {str(e)[:80]}", flush=True)
            time.sleep(10 * (i + 1))


def noaa_tiles(prefix: str) -> list[dict]:
    """Every RGB tile of a NOAA event, with its date and the lon/lat box its name encodes."""
    out, token = [], None
    while True:
        p = {"list-type": "2", "prefix": prefix + "/", "max-keys": "1000"}
        if token:
            p["continuation-token"] = token
        txt = retry(lambda: requests.get(NOAA, params=p, timeout=60).text)
        for key in re.findall(r"<Key>([^<]+\.tif)</Key>", txt):
            m = re.search(r"/(\d{8})[a-z]_RGB/\d{8}[a-z]C(\d{3})(\d\d)(\d\d)w(\d\d)(\d\d)(\d\d)n\.tif$", key)
            if m:
                d, a, b, c, e, f, g = m.groups()
                lon = -(int(a) + int(b) / 60 + int(c) / 3600)
                lat = int(e) + int(f) / 60 + int(g) / 3600
                out.append({"date": f"{d[:4]}-{d[4:6]}-{d[6:]}", "key": key, "url": NOAA + key,
                            "bbox": [lon, lat - 0.0125, lon + 0.0125, lat]})
        t = re.search(r"<NextContinuationToken>([^<]+)<", txt)
        if not t:
            return out
        token = t.group(1)


def maxar_items(event: str, d0: str, d1: str) -> list[dict]:
    col = retry(get_json, MAXAR + event + "/collection.json")
    acqs = [urljoin(MAXAR + event + "/collection.json", l["href"]) for l in col["links"] if l["rel"] == "child"]

    def acq_items(u):
        try:
            j = get_json(u)
        except requests.RequestException:
            return []
        day = j["extent"]["temporal"]["interval"][0][0][:10]
        return [urljoin(u, l["href"]) for l in j["links"] if l["rel"] == "item"] if d0 <= day <= d1 else []

    with ThreadPoolExecutor(4) as ex:
        urls = [u for r in ex.map(acq_items, acqs) for u in r]

    def item(u):
        try:
            j = get_json(u)
        except requests.RequestException:
            return None
        p = j["properties"]
        return {"item": u, "id": j["id"], "catalog_id": p.get("catalog_id", j["id"].split("_")[0]), "bbox": j["bbox"],
                "date": p["datetime"][:10], "platform": p.get("platform"), "gsd": p.get("gsd"),
                "off_nadir": p.get("view:off_nadir"), "clouds": p.get("tile:clouds_percent"),
                "visual": urljoin(u, j["assets"]["visual"]["href"]), "epsg": p.get("proj:epsg")}

    with ThreadPoolExecutor(4) as ex:
        return [i for i in ex.map(item, urls) if i]


def building_centres(event: str) -> np.ndarray:
    """(N, 2) lon/lat centres of Microsoft footprints inside the event's paired aerial tiles, read once
    and cached (data/cache/realfine_buildings_<event>.npy). Only centres are kept, so memory stays small."""
    from . import buildings, labels
    cache = protocol.DATA_DIR / "cache" / f"realfine_buildings_{event}.npy"
    if cache.exists():
        return np.load(cache)
    pairs = json.loads(pairs_path(event).read_text())["items"]
    boxes = np.array(sorted({tuple(t["bbox"]) for i in pairs for t in i["noaa"]}))
    qks = sorted({buildings.quadkey(x, y) for b in boxes for x in (b[0], b[2]) for y in (b[1], b[3])})
    links = buildings.links()
    out = []
    for qk in qks:
        for url in links.get(qk, []):
            print(f"  footprints {qk} {url.split('/')[-2]}", flush=True)
            for _, ring in labels._stream(url, boxes):
                out.append(ring[:-1].mean(axis=0) if len(ring) > 1 else ring[0])
    a = np.unique(np.round(np.array(out).reshape(-1, 2), 7), axis=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, a)
    print(f"  {len(a)} building footprints in {event}'s aerial tiles", flush=True)
    return a


def overlap_area(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def overlaps(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def find(event: str) -> None:
    ev = R["events"][event]
    tiles = noaa_tiles(ev["noaa"])
    items = maxar_items(ev["maxar"], *ev["dates"])
    keep = [i for i in items if i["platform"] in R["platforms"] and (i["off_nadir"] or 99) <= R["max_off_nadir_deg"]
            and (i["clouds"] or 0) <= R["max_clouds_percent"]]
    print(f"{event}: {len(tiles)} NOAA tiles, {len(items)} Maxar items, {len(keep)} on WV02/GE01 within angle and cloud limits")
    pairs = []
    for i in keep:
        di = dt.date.fromisoformat(i["date"])
        near = [t for t in tiles if overlaps(i["bbox"], t["bbox"])
                and abs((dt.date.fromisoformat(t["date"]) - di).days) <= R["max_noaa_gap_days"]]
        if near:
            pairs.append(dict(i, noaa=sorted(near, key=lambda t: abs((dt.date.fromisoformat(t["date"]) - di).days))))
    pairs_path(event).write_text(json.dumps({"event": event, "n_items": len(pairs), "items": pairs}, indent=1) + "\n")
    for p in pairs:
        gaps = sorted({abs((dt.date.fromisoformat(t["date"]) - dt.date.fromisoformat(p["date"])).days) for t in p["noaa"]})
        print(f"  {p['date']} {p['platform']} gsd {p['gsd']} off {p['off_nadir']} cat {p['catalog_id']}: "
              f"{len(p['noaa'])} NOAA tiles, gaps {gaps[:4]} days")
    print(f"wrote {pairs_path(event)}")


# --------------------------------------------------------------------------
# Building tiles
# --------------------------------------------------------------------------
def fetch(url: str, crs, box: tuple[float, float, float, float], bands) -> dict:
    """One remote read: the source pixels covering box (in crs, metres) plus a few pixels, kept in memory
    with their georeferencing. Every grid of a tile is then resampled from this, locally."""
    with rasterio.open(url) as ds:
        b = transform_bounds(crs, ds.crs, *box, densify_pts=11)
        w = rasterio.windows.from_bounds(*b, ds.transform)
        c0, r0 = max(int(np.floor(w.col_off)) - 4, 0), max(int(np.floor(w.row_off)) - 4, 0)
        c1 = min(int(np.ceil(w.col_off + w.width)) + 4, ds.width)
        r1 = min(int(np.ceil(w.row_off + w.height)) + 4, ds.height)
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        return {"pixels": ds.read(list(bands), window=win).astype(np.float32), "transform": ds.window_transform(win),
                "crs": ds.crs}


def read_onto(src, crs, transform: Affine, size: int, bands=(1, 2, 3), alpha: int | None = None):
    """Area-average an image onto a (size x size) grid. src is a fetch() result (bands in the order fetched,
    alpha last when given) or a URL. Returns (rgb uint8, valid bool mask)."""
    if isinstance(src, str):
        src = fetch(src, crs, (transform.c, transform.f + transform.e * size, transform.c + transform.a * size,
                               transform.f), tuple(bands) + ((alpha,) if alpha else ()))
    px = src["pixels"]
    out = np.zeros((3, size, size), np.float32)
    for k in range(3):
        reproject(px[k], out[k], src_transform=src["transform"], src_crs=src["crs"], dst_transform=transform,
                  dst_crs=crs, resampling=Resampling.average, dst_nodata=0)
    valid = np.ones((size, size), bool)
    if alpha:
        a = np.zeros((size, size), np.float32)
        reproject(px[3], a, src_transform=src["transform"], src_crs=src["crs"], dst_transform=transform,
                  dst_crs=crs, resampling=Resampling.min, dst_nodata=0)
        valid &= a >= 255
    rgb = np.clip(np.rint(out), 0, 255).astype(np.uint8).transpose(1, 2, 0)
    if not alpha:
        # No alpha band (the satellite image): no-data is a solid black region; deep shadow is black
        # too but in small pieces, so only the largest solid black region counts.
        valid &= blank_fraction(rgb) <= 0.01
    return rgb, valid


def grid(x0: float, y0: float, gsd: float, size: int) -> Affine:
    return Affine(gsd, 0, x0, 0, -gsd, y0)


def ncc_offset(inp: np.ndarray, big: np.ndarray) -> tuple[float, float, float]:
    """Where inp sits in big (both grey float32): (dx, dy) of inp's top-left in big's pixels, peak NCC.
    Sub-pixel by a parabola through the peak and its neighbours."""
    r = cv2.matchTemplate(big, inp, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (px, py) = cv2.minMaxLoc(r)

    def sub(c, l, rr):
        d = l - 2 * c + rr
        return 0.0 if d == 0 else 0.5 * (l - rr) / d

    sx = sub(r[py, px], r[py, px - 1], r[py, px + 1]) if 0 < px < r.shape[1] - 1 else 0.0
    sy = sub(r[py, px], r[py - 1, px], r[py + 1, px]) if 0 < py < r.shape[0] - 1 else 0.0
    return float(px + sx), float(py + sy), float(peak)


def grey(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


def colour_lut(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per band, a 256-entry table mapping src's distribution onto ref's (both uint8 RGB)."""
    q = np.linspace(0, 1, 257)
    lut = np.zeros((3, 256), np.uint8)
    for b in range(3):
        sq, rq = np.quantile(src[..., b], q), np.quantile(ref[..., b], q)
        sq, keep = np.unique(sq, return_index=True)
        lut[b] = np.clip(np.rint(np.interp(np.arange(256), sq, rq[keep])), 0, 255)
    return lut


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return np.stack([lut[b][img[..., b]] for b in range(3)], axis=-1)


def candidates(item: dict, noaa: dict, crs, centres: np.ndarray | None = None) -> list[tuple[float, float, float]]:
    """(building count, x0, y0) of 60 m cells inside one NOAA tile and the Maxar item, best first, from a 1 m look."""
    t = R["tile_m"]
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *noaa["bbox"], densify_pts=11)
    ib = transform_bounds("EPSG:4326", crs, *item["bbox"], densify_pts=11)
    left, bottom, right, top = max(left, ib[0]) + SEARCH_M, max(bottom, ib[1]) + SEARCH_M, \
        min(right, ib[2]) - SEARCH_M, min(top, ib[3]) - SEARCH_M
    x0, y1 = np.ceil(left / t) * t, np.floor(top / t) * t
    nx, ny = int((right - x0) // t), int((y1 - bottom) // t)
    if nx < 1 or ny < 1:
        return []
    n = round(t / 1.0)
    w, h = nx * n, ny * n
    tr = Affine(1.0, 0, x0, 0, -1.0, y1)

    def look(url, alpha):
        # from the overview closest to 1 m: the full images are 1-2 GB, their overviews a few MB
        with rasterio.open(url) as ds0:
            level = -1
            for k, f in enumerate(ds0.overviews(1)):
                if native_m(ds0) * f <= 1.0:
                    level = k
        with rasterio.open(url, overview_level=level) if level >= 0 else rasterio.open(url) as ds:
            out = np.zeros((3, h, w), np.float32)
            for k in range(3):
                reproject(rasterio.band(ds, k + 1), out[k], dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
            ok = np.ones((h, w), bool)
            if alpha:
                a = np.zeros((h, w), np.float32)
                reproject(rasterio.band(ds, alpha), a, dst_transform=tr, dst_crs=crs, resampling=Resampling.min)
                ok &= a >= 255
        img = np.clip(np.rint(out), 0, 255).astype(np.uint8).transpose(1, 2, 0)
        if not alpha:
            dark = (img.max(axis=2) <= DARK).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))   # solid regions of 15 m or more
            ok &= dark == 0
        return img, ok

    aer, ok_a = look(noaa["url"], 4)
    sat, ok_s = look(item["visual"], None)
    # Built-up ground: Microsoft building footprints per window (the use case is buildings, and they
    # align well). Image cues failed here: autumn tree canopy passes both edge and green tests.
    count = np.zeros((ny, nx), int)
    if centres is not None and len(centres):
        from rasterio.warp import transform as warp_xy
        xs, ys = warp_xy("EPSG:4326", crs, centres[:, 0].tolist(), centres[:, 1].tolist())
        ci = np.floor((np.asarray(xs) - x0) / t).astype(int)
        cj = np.floor((y1 - np.asarray(ys)) / t).astype(int)
        keep = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
        np.add.at(count, (cj[keep], ci[keep]), 1)
    veg = vegetation(aer)
    out = []
    for j in range(ny):
        for i in range(nx):
            sl = (slice(j * n, (j + 1) * n), slice(i * n, (i + 1) * n))
            if ok_a[sl].all() and ok_s[sl].all() and veg[sl].mean() <= MAX_VEG and count[j, i] >= MIN_BUILDINGS:
                out.append((float(count[j, i]), x0 + i * t, y1 - j * t))
    return sorted(out, reverse=True)


def vegetation(img: np.ndarray) -> np.ndarray:
    """Green vegetation by the normalised excess-green index."""
    f = img.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (2 * g - r - b) / (r + g + b + 1) > 0.06


def one_tile(item: dict, noaa: dict, crs, x0: float, y0: float, native_aerial: float) -> tuple[dict, dict] | None:
    """Cut, align and colour-match one 60 m tile. Returns (meta, images) or None if it fails a check."""
    t, g_in = R["tile_m"], R["input_gsd_m"]
    n_in = round(t / g_in)
    sat = fetch(item["visual"], crs, (x0 - 2, y0 - t - 2, x0 + t + 2, y0 + 2), (1, 2, 3))
    inp, ok = read_onto(sat, crs, grid(x0, y0, g_in, n_in), n_in)
    if not ok.all():
        return None
    # 1. coarse: the input in the aerial image shrunk to 0.5 m, +-25 m around where the maps say it is
    m = round(SEARCH_M / g_in)
    e = SEARCH_M + 4
    aer = fetch(noaa["url"], crs, (x0 - e, y0 - t - e, x0 + t + e, y0 + e), (1, 2, 3, 4))
    big, okb = read_onto(aer, crs, grid(x0 - SEARCH_M, y0 + SEARCH_M, g_in, n_in + 2 * m), n_in + 2 * m, alpha=4)
    if not okb.all():
        return None
    px, py, peak = ncc_offset(grey(inp), grey(big))
    dx, dy = (px - m) * g_in, -(py - m) * g_in            # metres: where the input's content lies in the aerial map
    if peak < R["min_ncc"]:
        return None
    # 2. fine: at 0.25 m, +-2 m around the coarse answer
    g_f, mf = 0.25, 8
    n_f = round(t / g_f)
    up = cv2.resize(inp, (n_f, n_f), interpolation=cv2.INTER_CUBIC)
    big_f, okf = read_onto(aer, crs, grid(x0 + dx - mf * g_f, y0 + dy + mf * g_f, g_f, n_f + 2 * mf),
                           n_f + 2 * mf, alpha=4)
    if not okf.all():
        return None
    fx, fy, peak_f = ncc_offset(grey(up), grey(big_f))
    dx, dy = dx + (fx - mf) * g_f, dy - (fy - mf) * g_f
    # 3. references on the input's grid, moved by (dx, dy), at every target the aerial image is fine enough for
    refs = {}
    for g in R["targets_gsd_m"]:
        if g / native_aerial < R["min_ratio"]:
            continue
        n = round(t / g)
        img, okr = read_onto(aer, crs, grid(x0 + dx, y0 + dy, g, n), n, alpha=4)
        if not okr.all():
            return None
        refs[g] = img
    ref05, _ = read_onto(aer, crs, grid(x0 + dx, y0 + dy, g_in, n_in), n_in, alpha=4)
    lut = colour_lut(ref05, inp)
    refs = {g: apply_lut(img, lut) for g, img in refs.items()}
    meta = {"offset_m": [round(float(dx), 3), round(float(dy), 3)], "ncc": round(float(peak), 3),
            "ncc_fine": round(float(peak_f), 3),
            "targets": sorted(refs, reverse=True)}
    return meta, {"input": inp, **{f"ref{round(g * 100)}": img for g, img in refs.items()}}


def native_gsd(url: str, crs) -> float:
    """The aerial image's pixel size in metres, along its coarser axis (lat/lon pixels are not square)."""
    with rasterio.open(url) as ds:
        l, bt, r, tp = transform_bounds(ds.crs, crs, *ds.bounds)
        return max((r - l) / ds.width, (tp - bt) / ds.height)


def build(event: str, per_image: int | None = None) -> None:
    ev = R["events"][event]
    pairs = json.loads(pairs_path(event).read_text())["items"]
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"tiles": []}
    have = {(t["item_id"], t["x0"], t["y0"]) for t in manifest["tiles"]}
    tiles = [t for t in manifest["tiles"] if t["event"] != event or (t["item_id"], t["x0"], t["y0"]) in have]
    quota = per_image or R["tiles_per_image"]
    centres = building_centres(event)
    per_cat: dict[str, int] = {}
    for t in tiles:
        if t["event"] == event:
            per_cat[t["catalog_id"]] = per_cat.get(t["catalog_id"], 0) + 1
    for item in pairs:
        cat = item["catalog_id"]
        if per_cat.get(cat, 0) >= quota:
            continue
        with rasterio.open(item["visual"]) as ds:
            crs = ds.crs
        taken = [(t["x0"], t["y0"]) for t in tiles if t.get("epsg") == crs.to_epsg()]
        for noaa in sorted(item["noaa"], key=lambda t: -overlap_area(item["bbox"], t["bbox"]))[:4]:
            if per_cat.get(cat, 0) >= quota:
                break
            try:
                cands = retry(candidates, item, noaa, crs, centres)
                native = retry(native_gsd, noaa["url"], crs)
            except Exception as e:
                print(f"  skip {noaa['key'][-30:]}: {str(e)[:80]}", flush=True)
                continue
            print(f"  {cat} x {noaa['key'].split('/')[-1]}: {len(cands)} built-up windows", flush=True)
            gap = 2 * R["tile_m"]
            tried = 0
            for score, x0, y0 in cands:
                if per_cat.get(cat, 0) >= quota or tried >= MAX_TRIES:
                    break
                if any(abs(x0 - x) < gap and abs(y0 - y) < gap for x, y in taken):
                    continue
                try:
                    got = retry(one_tile, item, noaa, crs, x0, y0, native)
                except Exception as e:
                    print(f"  fail {x0},{y0}: {str(e)[:80]}", flush=True)
                    continue
                taken.append((x0, y0))                   # a rejected cell still blocks its neighbours
                tried += 1
                if got is None:
                    print(f"    rejected {int(x0)},{int(y0)} (no-data, or correlation under {R['min_ncc']})", flush=True)
                    continue
                meta, imgs = got
                stem = f"{event}_{cat[-8:]}_{int(x0)}_{int(y0)}"
                d = OUT / stem
                d.mkdir(parents=True, exist_ok=True)
                for k, img in imgs.items():
                    cv2.imwrite(str(d / f"{k}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                gapd = abs((dt.date.fromisoformat(noaa["date"]) - dt.date.fromisoformat(item["date"])).days)
                tiles.append(dict(meta, file=stem, event=event, split=ev["split"], item_id=item["id"], catalog_id=cat,
                                  platform=item["platform"], gsd=item["gsd"], off_nadir=item["off_nadir"],
                                  satellite_date=item["date"], aerial=noaa["url"], aerial_date=noaa["date"],
                                  aerial_gsd_m=round(native, 4), gap_days=gapd, epsg=crs.to_epsg(), x0=float(x0), y0=float(y0),
                                  edge_score=round(score, 4), sha256={k: pixel_sha256(v) for k, v in imgs.items()}))
                per_cat[cat] = per_cat.get(cat, 0) + 1
                print(f"  {stem}: offset {meta['offset_m']} m, ncc {meta['ncc']:.2f}/{meta['ncc_fine']:.2f}, "
                      f"targets {meta['targets']}, gap {gapd} d", flush=True)
                MANIFEST.write_text(json.dumps({"source": {"satellite": R["satellite"], "aerial": R["aerial"]},
                                                "method": __doc__.split("\n\n")[2].strip(),
                                                "n": len(tiles), "tiles": tiles}, indent=1) + "\n")
    print(f"{event}: {sum(t['event'] == event for t in tiles)} tiles from {len(per_cat)} images")


def load(split: str = "test", limit: int | None = None) -> list[tuple[dict, dict]]:
    """(meta, {"input": img, "ref40": img, ...}) for a split."""
    tiles = [t for t in json.loads(MANIFEST.read_text())["tiles"] if t["split"] == split]
    out = []
    for t in tiles[:limit] if limit else tiles:
        d = OUT / t["file"]
        out.append((t, {p.stem: load_tile(p) for p in sorted(d.glob("*.png"))}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["find", "build"])
    ap.add_argument("--event", required=True, choices=list(R["events"]))
    ap.add_argument("--per-image", type=int, default=None, help="tiles per satellite image (default protocol)")
    a = ap.parse_args()
    find(a.event) if a.cmd == "find" else build(a.event, a.per_image)


if __name__ == "__main__":
    main()
