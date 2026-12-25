"""Every usable Sentinel-2 image of an area, on one fixed grid.

    tools/light.sh python -m satsr.monitor.stack areas/eaton.json

Images come from the public Sentinel-2 L2A archive on AWS through the Earth Search catalogue. L2A is
surface reflectance: ESA has already removed the atmosphere's effect. Only the area's own window is read.
The scene classification is read first, and an image's bands only when enough of the area is clear.

Stored in the area's folder: b10.npy (date, 4 bands, 10 m), b20.npy (date, 6 bands, 20 m), both as
reflectance x 10,000 in uint16 with 0 for "no data"; clear.npy (date, 20 m); dates.json. They are opened as
memory maps, so a long series of a large area does not have to fit in memory.
"""

import argparse
import datetime as dt
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import rasterio
import requests
from rasterio.windows import Window

from .area import Area

SEARCH = "https://earth-search.aws.element84.com/v1/search"
B10 = ("blue", "green", "red", "nir")
B20 = ("rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22")
BANDS = B10 + B20
CLOUD, SHADOW, SNOW, BAD = (8, 9, 10), (3,), (11,), (0, 1)      # scene classification codes
MAX_TILE_CLOUD, MIN_CLEAR = 80, 0.5
READERS = 8
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY=5,
            GDAL_HTTP_RETRY_DELAY=2, GDAL_HTTP_CONNECTTIMEOUT=30, GDAL_HTTP_TIMEOUT=1800,
            GDAL_HTTP_LOW_SPEED_TIME=60, GDAL_HTTP_LOW_SPEED_LIMIT=200,          # give up when nothing arrives, not because the line is slow
            VSI_CACHE=False, GDAL_CACHEMAX=128)


@dataclass
class Stack:
    area: Area
    dates: list[dt.date]
    b10: np.ndarray             # (date, 4, H, W) uint16
    b20: np.ndarray             # (date, 6, H/2, W/2) uint16
    clear: np.ndarray           # (date, H/2, W/2) bool
    info: list[dict]

    @classmethod
    def open(cls, area: Area) -> "Stack":
        info = json.loads((area.dir / "dates.json").read_text())
        arr = [np.load(area.dir / f"{n}.npy", mmap_mode="r") for n in ("b10", "b20", "clear")]
        return cls(area, [dt.date.fromisoformat(i["date"]) for i in info], *arr, info)


def search(area: Area) -> dict[str, list[dict]]:
    """Catalogue entries by date: for each map tile the newest processing of that date."""
    body = {"collections": ["sentinel-2-l2a"], "bbox": area.box, "limit": 200,
            "datetime": f"{area.start}T00:00:00Z/{area.end}T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": MAX_TILE_CLOUD}, "proj:epsg": {"eq": area.epsg}}}
    items, url = [], SEARCH
    while url:
        r = requests.post(url, json=body, timeout=60)
        r.raise_for_status()
        page = r.json()
        items += page["features"]
        nxt = next((k for k in page.get("links", []) if k["rel"] == "next"), None)
        url, body = (nxt["href"], nxt.get("body", body)) if nxt else (None, body)
    public = [it for it in items if all(it["assets"].get(b, {}).get("href", "").startswith("https") for b in BANDS + ("scl",))]
    if len(public) < len(items):      # a few entries only point to the archive's pay-to-read copies
        print(f"{area.name}: {len(items) - len(public)} of {len(items)} catalogue entries have no public files; skipped")
    newest: dict[tuple, dict] = {}
    for it in public:
        p = it["properties"]
        key = (p["datetime"][:10], p["grid:code"])
        rank = lambda i: (i["properties"]["s2:processing_baseline"], -i["properties"].get("s2:nodata_pixel_percentage", 0))
        if key not in newest or rank(it) > rank(newest[key]):
            newest[key] = it
    out = defaultdict(list)
    for (date, _), it in sorted(newest.items()):
        out[date].append(it)
    return out


def declared(item: dict) -> bool:
    """Whether the catalogue says this image still carries ESA's +1,000 (added to every reflectance since
    processing baseline 04.00, January 2022; most of the archive has it taken out again)."""
    p = item["properties"]
    return p["s2:processing_baseline"] >= "04.00" and not p.get("earthsearch:boa_offset_applied")


def harmonise(b10: np.ndarray, b20: np.ndarray, clear: np.ndarray, doubt: list[bool]) -> list[int]:
    """Take out the +1,000 where it is really there. The catalogue's own flag is not reliable (on the first
    area all 15 images it called uncorrected were already corrected), so a flagged image must show it twice:
    all bands about 1,000 above the images nobody doubts, and not even its darkest ground below 900. One
    sign is not enough: a large fire scar alone brightens an area by 500."""
    level, dark = np.full((len(clear), len(BANDS)), np.nan), np.zeros(len(clear))
    for i, c in enumerate(clear):
        cc = c[::2, ::2]
        level[i] = [np.median(b[i, k][::st, ::st][cc]) for b, n, st in ((b10, 4, 4), (b20, 6, 2)) for k in range(n)]
        dark[i] = np.percentile(b10[i, 0][::4, ::4][cc], 0.5)
    sure = ~np.array(doubt, bool) if not all(doubt) else np.ones(len(doubt), bool)
    extra = np.median(level - np.median(level[sure], 0), 1)
    out = [1000 if q and e > 500 and d > 900 else 0 for q, e, d in zip(doubt, extra, dark)]
    for i, o in enumerate(out):
        if o:
            for b in (b10, b20):
                b[i] = np.where(b[i] == 0, 0, np.maximum(b[i].astype(np.int32) - o, 1))
    return out


def read(items: list[dict], band: str, area: Area) -> np.ndarray:
    """One band of one date over the area, joined from as many map tiles as it needs. Neighbouring tiles overlap by
    10 km, so a later tile is only read for the rows that are still empty."""
    left, top, h, w = area.grid
    out = None
    for it in items:
        if out is not None and out.all():
            break
        for attempt in range(4):
            try:
                with rasterio.open(it["assets"][band]["href"]) as src:
                    px = src.transform.a
                    H, W = round(h * 10 / px), round(w * 10 / px)
                    col, row = round((left - src.transform.c) / px), round((src.transform.f - top) / px)
                    r0, r1, c0, c1 = max(row, 0), min(row + H, src.height), max(col, 0), min(col + W, src.width)
                    if out is None:
                        out = np.zeros((H, W), src.dtypes[0])
                    if r1 > r0 and c1 > c0:
                        view = out[r0 - row:r1 - row, c0 - col:c1 - col]
                        empty = np.flatnonzero((view == 0).any(1))
                        if len(empty):
                            a, b = int(empty[0]), int(empty[-1]) + 1
                            part = src.read(1, window=Window(c0, r0 + a, c1 - c0, b - a))
                            np.copyto(view[a:b], part, where=view[a:b] == 0)
                break
            except rasterio.errors.RasterioIOError:
                if attempt == 3:
                    raise
                time.sleep(3 * (attempt + 1))
    return out


def clear_mask(scl: np.ndarray) -> np.ndarray:
    """True where the ground is visible (20 m pixels). The classification calls bright roofs cloud and dark
    roofs shadow, so cloud and shadow patches narrower than 100 m are ignored; what is left grows by 60 m,
    because cloud edges are missed."""
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    hidden = np.isin(scl, CLOUD + SHADOW).astype(np.uint8)
    hidden = cv2.dilate(cv2.morphologyEx(hidden, cv2.MORPH_OPEN, k(2)), k(3))
    return ~(hidden.astype(bool) | np.isin(scl, BAD + SNOW))


def save(path, write) -> None:
    """Write a file under another name first and make sure it is on the disk, so that neither an interrupted run nor a
    power cut leaves half a file behind."""
    part = path.with_name(path.name + ".part")
    write(part)
    for f, change in ((part, lambda: os.replace(part, path)), (path.parent, lambda: None)):
        fd = os.open(f, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
        change()


def clear_masks(d, dates: list[str], fetch, pool) -> dict[str, np.ndarray]:
    """The clear mask of every date. They are kept, so that asking again does not download them again."""
    f, got = d / "masks.npz", {}
    if f.exists():
        z = np.load(f)
        got = {str(x): np.unpackbits(m, count=int(np.prod(z["shape"]))).reshape(z["shape"]).astype(bool) for x, m in zip(z["dates"], z["masks"])}
    need = [x for x in dates if x not in got]
    if need:
        got |= dict(zip(need, pool.map(fetch, need)))
        shape = got[need[0]].shape
        got = {x: m for x, m in got.items() if m.shape == shape}                     # the area was changed: the old ones are useless
        def write(part):
            with open(part, "wb") as o:
                np.savez(o, dates=sorted(got), shape=shape, masks=np.stack([np.packbits(got[x]) for x in sorted(got)]))
        save(f, write)
        return got if all(x in got for x in dates) else clear_masks(d, dates, fetch, pool)
    return {x: got[x] for x in dates}


def thin(dates: list[str], share: dict[str, float], limit: int | None, stored=()) -> list[str]:
    """At most `limit` dates of every month: the clearest of each part of the month, then the clearest of the rest.
    Dates that are stored already always stay."""
    if not limit:
        return dates
    keep = set(stored)
    for month in {x[:7] for x in dates}:
        left = sorted((x for x in dates if x[:7] == month and x not in keep), key=lambda x: -share[x])
        taken = {(int(x[8:]) - 1) * limit // 31 for x in keep if x[:7] == month}
        room = limit - sum(x[:7] == month for x in keep)
        for fresh_part in (True, False):
            for x in list(left):
                part = (int(x[8:]) - 1) * limit // 31
                if room > 0 and (part not in taken or not fresh_part):
                    keep.add(x)
                    taken.add(part)
                    left.remove(x)
                    room -= 1
    return [x for x in dates if x in keep]


def build(area: Area, update: bool = False) -> Stack:
    """The area's series, fetched if it is not there yet. It can be interrupted at any point (laptop closed, network
    gone) and continues where it stopped. update: look for images newer than the stored ones and fetch only those."""
    d = area.dir
    if (d / "dates.json").exists() and not update:
        return Stack.open(area)
    d.mkdir(parents=True, exist_ok=True)
    _, _, h, w = area.grid
    shapes = dict(b10=((len(B10), h, w), np.uint16), b20=((len(B20), h // 2, w // 2), np.uint16), clear=((h // 2, w // 2), bool))
    part = {n: d / f"{n}.part.npy" for n in shapes}
    if (d / "plan.json").exists() and not (d / "dates.json").exists():
        for n, p in part.items():                        # stopped while the finished files were being exchanged: put them back
            if not p.exists() and (d / f"{n}.npy").exists():
                os.replace(d / f"{n}.npy", p)
    found, old = search(area), Stack.open(area) if (d / "dates.json").exists() else None
    print(f"{area.name}: {h} x {w} pixels, {len(found)} dates under {MAX_TILE_CLOUD}% tile cloud", flush=True)
    with rasterio.Env(**GDAL), ThreadPoolExecutor(READERS) as pool:
        plan = json.loads((d / "plan.json").read_text()) if (d / "plan.json").exists() else None
        if plan and all(p.exists() for p in part.values()) and (d / "done.npy").exists() and set(plan["dates"]) <= set(found) and plan["box"] == area.box:
            keep, done = plan["dates"], np.load(d / "done.npy")
            arr = {n: np.load(part[n], mmap_mode="r+") for n in shapes}
            print(f"continuing: {done.sum()} of {done.size} bands are already here", flush=True)
        else:
            have = {str(x): i for i, x in enumerate(old.dates)} if old else {}
            new = [x for x in found if x not in have]
            masks = clear_masks(d, new, lambda x: clear_mask(read(found[x], "scl", area)), pool)
            keep = [x for x in found if x in have or masks[x].mean() >= MIN_CLEAR]
            keep = thin(keep, {x: masks[x].mean() for x in new}, area.per_month, have)
            if old and set(keep) == set(have):
                print("no new images")
                return old
            print(f"{len(keep)} dates with at least {MIN_CLEAR:.0%} of the area clear, {len(have)} of them stored already", flush=True)
            arr = {n: np.lib.format.open_memmap(part[n], "w+", t, (len(keep), *shape)) for n, (shape, t) in shapes.items()}
            done = np.zeros((len(keep), len(BANDS)), bool)
            for i, x in enumerate(keep):
                if x in have:
                    for n in shapes:
                        arr[n][i] = getattr(old, n)[have[x]]
                    done[i] = True
                else:
                    arr["clear"][i] = masks[x]
            for v in arr.values():
                v.flush()
            save(d / "done.npy", lambda p: np.save(open(p, "wb"), done))
            save(d / "plan.json", lambda p: p.write_text(json.dumps(dict(dates=keep, box=area.box))))
        b10, b20, clear = arr["b10"], arr["b20"], arr["clear"]

        def fetch(job):
            i, j = job
            out, k = (b10, j) if j < len(B10) else (b20, j - len(B10))
            out[i, k] = read(found[keep[i]], BANDS[j], area)
            return job

        t0, todo = time.time(), [tuple(map(int, q)) for q in np.argwhere(~done)]
        got = []
        try:
            for n, job in enumerate(pool.map(fetch, todo), 1):
                got.append(job)
                if n % 20 == 0 or n == len(todo):            # on disk first, then marked as done
                    b10.flush()
                    b20.flush()
                    done[tuple(np.array(got).T)] = True
                    save(d / "done.npy", lambda p: np.save(open(p, "wb"), done))
                    got = []
                    if n % 100 == 0 or n == len(todo):
                        print(f"  {n}/{len(todo)} bands, {time.time() - t0:.0f} s", flush=True)
        except BaseException:                                # network gone or stopped: do not try the thousands still queued
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    before = {i["date"]: i for i in old.info} if old else {}
    fresh = [x not in before for x in keep]
    for i, x in enumerate(keep):
        if fresh[i]:
            clear[i] = clear[i] & (b20[i] > 0).all(0) & (b10[i] > 0).all(0).reshape(h // 2, 2, w // 2, 2).all((1, 3))
    doubt = [f and any(declared(it) for it in found[x]) for f, x in zip(fresh, keep)]
    offsets = harmonise(b10, b20, clear, doubt)
    print(f"{sum(doubt)} images flagged as carrying the +1,000 offset; {sum(o > 0 for o in offsets)} really do", flush=True)
    info = [before.get(x) or dict(date=x, clear=round(float(clear[i].mean()), 4), ids=[it["id"] for it in found[x]],
                                  orbit=found[x][0]["properties"]["s2:product_uri"].split("_")[4], offset=offsets[i], flagged=doubt[i],
                                  baseline=found[x][0]["properties"]["s2:processing_baseline"]) for i, x in enumerate(keep)]
    for v in arr.values():
        v.flush()
    for f in ("dates.json", "aligned.npy"):              # while the files are being exchanged, the series counts as absent
        (d / f).unlink(missing_ok=True)
    for n in shapes:
        os.replace(part[n], d / f"{n}.npy")
    save(d / "dates.json", lambda p: p.write_text(json.dumps(info, indent=0)))
    for f in ("plan.json", "done.npy"):
        (d / f).unlink(missing_ok=True)
    return Stack.open(area)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area", nargs="+")
    ap.add_argument("--update", action="store_true", help="add images taken since the last run (or left out by a lower per_month)")
    args = ap.parse_args()
    for a in args.area:
        s = build(Area.load(a), args.update)
        print(f"{s.area.name}: {len(s.dates)} images, {s.dates[0]} to {s.dates[-1]}, {s.clear.mean():.0%} clear")
