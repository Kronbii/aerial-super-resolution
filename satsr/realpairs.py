"""Real low-resolution inputs for the test tiles, from the satellite's own colour bands.

Every Maxar Open Data item ships, next to the pan-sharpened `visual` image the HR
tiles come from, the multispectral image (`ms_analytic`) the satellite recorded at
the same moment: the same scene seen through the real colour sensor at 1.3-1.7 m
(GeoEye-1, WorldView-3, WorldView-4), with its real optics blur, detector, noise and
aliasing. Re-gridded onto the HR tile's exact footprint at 2 m (x4) and 5 m (x10),
it is a low-resolution input that no simulation produced.

    python -m satsr.realpairs --split test

What is real and what is not:
- x4 (2 m): real MS pixels, area-resampled from their native 1.3-1.7 m to 2.0 m (a
  1.2-1.6x reduction). The blur is the sensor's own, plus that small resampling.
- x10 (5 m): the same MS pixels area-resampled to 5.0 m (2.9-3.9x). Most of the blur
  at this scale is the area average, so x10 is only partly real.
- Colour: MS pixels are 16-bit sensor values; the HR tiles are 8-bit pan-sharpened
  colour with Maxar's display stretch. Each band is mapped onto the HR colours by
  histogram matching against the HR tile area-averaged to the same grid. That uses
  the reference's colour histogram (three 1-D curves per tile), never its pixel
  positions, so it fixes colour processing without passing on any spatial detail.
  The test then measures how well each method restores spatial detail from a real
  sensor, not how well it guesses Maxar's colour stretch.

Writes data/realpairs/<split>/x<s>/<tile file> and satsr/manifests/realpairs_<split>.json
(per tile: platform, native MS pixel size, residual shift to the HR, how far the input
is from a plain area average of the HR, and the PNG's SHA-256).
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

from . import protocol
from .data import get_json, load_tile, pixel_sha256  # also sets the GDAL HTTP options
from .degrade import degrade
from .metrics import psnr

SCALES = (4, 10)           # x2 would need 1 m inputs; the MS bands are 1.3-1.7 m
RGB_BANDS = ("BAND_R", "BAND_G", "BAND_B")
MARGIN = 4                 # MS pixels read around the footprint, for the resampling kernel
OUT = protocol.DATA_DIR / "realpairs"
# The multispectral and visual products of one image are offset by up to 0.3 m (NEXT_STEPS.md, E1).
# satsr/manifests/realpairs_offsets.json holds the offset per image, measured by satsr/align.py
# (scripts/phase1/measure_offsets.py); building with it moves each footprint so the pair lines up.
OFFSETS = protocol.MANIFEST_DIR / "realpairs_offsets.json"
HR_GSD = protocol.HR_GSD_M


def asset(item: dict, item_url: str, name: str) -> dict:
    a = item["assets"][name]
    return {"href": urljoin(item_url, a["href"]), "transform": Affine(*a["proj:transform"][:6]),
            "bands": [b.get("name") for b in a.get("eo:bands", [])]}


def footprint(tile: dict, visual: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) in the item's CRS of the visual window the HR tile was made from."""
    t = visual["transform"]
    x0, y0 = t * (tile["col"], tile["row"])
    x1, y1 = t * (tile["col"] + tile["read_w"], tile["row"] + tile["read_h"])
    return x0, y0, x1, y1


def read_ms(ms: dict, box) -> dict:
    """The MS R, G, B pixels around `box` (float32, bands first) with their georeferencing."""
    inv = ~ms["transform"]
    c0, r0 = inv * box[:2]
    c1, r1 = inv * box[2:]
    bands = [ms["bands"].index(b) + 1 for b in RGB_BANDS]
    # The MS files use ~3 MB internal tiles, and S3 now and then cuts one short ("got
    # 3082954 bytes, expected 3353060"). GDAL caches what it got, so a retry must also
    # bypass its HTTP cache for this file, or it reads the same truncated bytes again.
    for attempt in range(5):
        try:
            nocache = {"CPL_VSIL_CURL_NON_CACHED": f"/vsicurl/{ms['href']}"} if attempt else {}
            with rasterio.Env(**nocache), rasterio.open(ms["href"]) as ds:
                col = max(int(np.floor(min(c0, c1))) - MARGIN, 0)
                row = max(int(np.floor(min(r0, r1))) - MARGIN, 0)
                w = min(int(np.ceil(max(c0, c1))) + MARGIN, ds.width) - col
                h = min(int(np.ceil(max(r0, r1))) + MARGIN, ds.height) - row
                win = Window(col, row, w, h)
                return {"pixels": ds.read(bands, window=win).astype(np.float32),
                        "transform": ds.window_transform(win), "crs": ds.crs, "native": abs(ds.res[0])}
        except rasterio.errors.RasterioIOError:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


def regrid(src: dict, box, size: int) -> np.ndarray:
    """Area-resample the MS pixels onto the size x size grid covering `box`. float32 (size, size, 3)."""
    x0, y0, x1, y1 = box
    dst = np.zeros((3, size, size), np.float32)
    reproject(src["pixels"], dst, src_transform=src["transform"], src_crs=src["crs"],
              dst_transform=Affine((x1 - x0) / size, 0, x0, 0, (y1 - y0) / size, y0), dst_crs=src["crs"],
              resampling=Resampling.average)
    return dst.transpose(1, 2, 0)


def match_histograms(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per band, map src values onto ref's distribution (monotone; uint8 out)."""
    out = np.empty(src.shape, np.uint8)
    q = np.linspace(0, 1, 1025)
    for b in range(src.shape[2]):
        s, r = src[..., b].ravel(), ref[..., b].ravel().astype(np.float32)
        sq, rq = np.quantile(s, q), np.quantile(r, q)
        sq, keep = np.unique(sq, return_index=True)      # flat runs (saturation) would break interp
        out[..., b] = np.clip(np.rint(np.interp(src[..., b], sq, rq[keep])), 0, 255).astype(np.uint8)
    return out


def shift_px(a: np.ndarray, b: np.ndarray) -> float:
    """Residual misalignment between two images, in their pixels (phase correlation)."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb, win)
    return float(np.hypot(dx, dy))


def corrected(box, tile: dict) -> tuple[tuple[float, float, float, float], list[float] | None]:
    """The footprint moved by the image's measured offset, so the input lines up with the reference.
    An offset (dx, dy) in HR pixels means the input's content must move right dx and down dy; the
    footprint (projected metres, north up) therefore moves west by dx and north by dy pixels."""
    if not OFFSETS.exists():
        return box, None
    off = json.loads(OFFSETS.read_text())["images"].get(tile["catalog_id"])
    if not off:
        return box, None
    dx, dy = off["dx"] * HR_GSD, off["dy"] * HR_GSD
    x0, y0, x1, y1 = box
    return (x0 - dx, y0 + dy, x1 - dx, y1 + dy), [off["dx"], off["dy"]]


def one(split: str, tile: dict) -> dict:
    item = get_json(tile["item"])
    visual, ms = asset(item, tile["item"], "visual"), asset(item, tile["item"], "ms_analytic")
    if visual["href"] != tile["visual"]:
        raise ValueError(f"{tile['file']}: visual asset moved")
    box, applied = corrected(footprint(tile, visual), tile)
    hr = load_tile(protocol.DATA_DIR / "tiles" / split / tile["file"])
    row = {"file": tile["file"], "event": tile["event"], "platform": tile["platform"],
           "ms": ms["href"], "ms_bands": RGB_BANDS, "footprint": [round(v, 3) for v in box],
           "offset_applied_hr_px": applied}
    paths = {s: OUT / split / f"x{s}" / tile["file"] for s in SCALES}
    resume = all(p.exists() for p in paths.values())       # a rerun only measures what is there
    src = None if resume else read_ms(ms, box)
    row["ms_native_gsd_m"] = round(abs(ms["transform"].a), 4)
    for s in SCALES:
        size = protocol.TILE // s
        area = cv2.resize(hr, (size, size), interpolation=cv2.INTER_AREA)
        if resume:
            lr = load_tile(paths[s])
        else:
            lr = match_histograms(regrid(src, box, size), area)
            paths[s].parent.mkdir(parents=True, exist_ok=True)
            tmp = paths[s].with_suffix(".part.png")
            cv2.imwrite(str(tmp), cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
            tmp.rename(paths[s])
        row[f"x{s}"] = {
            "shift_lr_px": round(shift_px(area, lr), 3),
            # How far each input is from a plain area average of the reference: the
            # real one through the actual sensor, the simulated one through our model.
            "psnr_vs_area_real": round(psnr(lr, area), 3),
            "psnr_vs_area_sensor": round(psnr(degrade(hr, s, "sensor"), area), 3),
            "sha256": pixel_sha256(lr),
        }
    return row


def round_robin(tiles: list[dict]) -> list[dict]:
    """Tiles reordered to take one from each event in turn, so any prefix covers every event.
    Downloads here run at tens of KB/s, and training can start on the tiles that are done."""
    by_event: dict[str, list[dict]] = {}
    for t in tiles:
        by_event.setdefault(t["event"], []).append(t)
    queues, out = list(by_event.values()), []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def build(split: str, workers: int = 4) -> None:
    tiles = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())["tiles"]
    with ThreadPoolExecutor(workers) as ex:
        done = {r["file"]: r for r in ex.map(lambda t: one(split, t), round_robin(tiles))}
    rows = [done[t["file"]] for t in tiles]
    for r in rows:
        print(f"  {r['file'][:40]:40s} {r['platform']} {r['ms_native_gsd_m']:.2f} m  "
              + "  ".join(f"x{s}: shift {r[f'x{s}']['shift_lr_px']:.2f} px, vs area "
                          f"{r[f'x{s}']['psnr_vs_area_real']:.1f} dB (sim {r[f'x{s}']['psnr_vs_area_sensor']:.1f})"
                          for s in SCALES))
    manifest = {
        "split": split, "protocol_version": protocol.PROTOCOL_VERSION, "scales": list(SCALES),
        "source": {**protocol.SOURCE, "asset": "ms_analytic (multispectral, 16-bit, native 1.3-1.7 m)"},
        "method": __doc__.split("\n\n")[2].strip(),
        "n": len(rows), "tiles": rows,
    }
    path = protocol.MANIFEST_DIR / f"realpairs_{split}.json"
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    for s in SCALES:
        sh = [r[f"x{s}"]["shift_lr_px"] for r in rows]
        print(f"x{s}: median shift {np.median(sh):.2f} LR px (max {max(sh):.2f}); input vs area average "
              f"{np.mean([r[f'x{s}']['psnr_vs_area_real'] for r in rows]):.2f} dB real, "
              f"{np.mean([r[f'x{s}']['psnr_vs_area_sensor'] for r in rows]):.2f} dB simulated")
    print(f"wrote {path}")


def load_lr(split: str, scale: int, tile: dict) -> np.ndarray:
    return load_tile(OUT / split / f"x{scale}" / tile["file"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build(a.split, a.workers)


if __name__ == "__main__":
    main()
