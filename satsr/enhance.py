"""Enhance drone or satellite imagery: photos, GeoTIFF orthomosaics, video files or a live camera.

    python -m satsr.enhance photo.jpg --scale 2.5                 # photo_x2.5.png
    python -m satsr.enhance ortho.tif --scale 2                   # GeoTIFF in, GeoTIFF out, still on the map
    python -m satsr.enhance flight.mp4 --scale 2                  # video, frame by frame, with the frame rate
    python -m satsr.enhance 0 --scale 2 --out live.mp4            # camera 0, live
    python -m satsr.enhance photo.jpg --model hat_p2              # any model in satsr/methods.py

The default model is imdn_p2c: IMDN (0.7 M parameters) trained on 10 cm aerial orthophotos turned
into 50 cm inputs with the blur measured on real satellite images, then fine-tuned with real
satellite/aerial pairs that teach fine detail only, with the output's brightness tied to the input
(satsr/train2.py). Its weights inherit CC BY-NC 4.0 from the Maxar satellite images in those pairs;
imdn_p2 (--model imdn_p2, trained on CC BY 4.0 imagery only) is the choice for commercial use. It runs at x4
and the result is area-averaged to the scale asked for, which is how the benchmark scores it; any
scale from 1 to 4 works (40 cm from 50 cm is --scale 1.25, 10 cm is --scale 5 and is not offered:
from one image it cannot be faithful). If its weights are missing they are downloaded from the
project's GitHub release.

GeoTIFFs are processed in windows, so the size of the scene does not matter; the output keeps the
input's coordinate system and footprint, with pixels `scale` times smaller. Windows join without
seams: each overlaps its neighbours by more than the network can see, and the network's attention
weights, which depend on everything in its input, are measured first and then varied smoothly over
the whole scene (AUDIT.md, F2). Red, green and blue are found from the file's band descriptions
(--bands overrides). No-data areas stay no-data. Inputs that are not 8-bit are stretched to 8 bits
(2nd to 98th percentile per band) first, and the stretch is written into the output's metadata.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import protocol
from .methods import REGISTRY, NetSR, build
from .models.imdn_arch import CCALayer

RELEASES = "https://github.com/Kronbii/aerial-super-resolution/releases/download"
DOWNLOADABLE = {"imdn_p2c": ("v1.1", "imdn_p2c.pth"), "imdn_p2": ("v1.0", "imdn_p2.pth")}
DEFAULT_MODEL = "imdn_p2c"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
GEO_EXT = {".tif", ".tiff"}


def ensure_weights(model: str) -> None:
    if model not in DOWNLOADABLE:
        return
    tag, fname = DOWNLOADABLE[model]
    path = protocol.WEIGHTS_DIR / "phase2" / fname
    if path.exists():
        return
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASES}/{tag}/{fname}"
    print(f"downloading {model} weights from {url}", file=sys.stderr)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(path)


PAD = 32                     # window overlap; IMDN sees 27 pixels in every direction
WHOLE_PX = 1_000_000         # inputs up to this many pixels (a 1280 x 720 frame) go through in one pass


def area_weights(start: int, stop: int, ratio: float, offset: float, n: int) -> torch.Tensor:
    """(stop - start, n) matrix: output pixels start..stop-1 as exact area averages of n source pixels,
    where an output pixel covers `ratio` source pixels and the source begins at `offset`. This is what
    cv2.INTER_AREA does and the benchmark scores; torch's "area" mode rounds the bins to whole pixels."""
    lo = torch.arange(start, stop, dtype=torch.float64)[:, None] * ratio - offset
    px = torch.arange(n, dtype=torch.float64)[None]
    w = (torch.minimum(lo + ratio, px + 1) - torch.maximum(lo, px)).clamp_min(0)
    return (w / w.sum(1, keepdim=True)).float()


def lerp_weights(start: int, stop: int, step: int, n: int) -> torch.Tensor:
    """(stop - start, n) matrix interpolating linearly between values held at the centres of n windows."""
    g = ((torch.arange(start, stop, dtype=torch.float32) + 0.5) / step - 0.5).clamp(0, n - 1)
    i = g.floor().long().clamp(max=max(n - 2, 0))
    out = torch.zeros(stop - start, n)
    rows = torch.arange(stop - start)
    out[rows, i] = 1 - (g - i)
    if n > 1:
        out[rows, i + 1] += g - i
    return out


class Enhancer:
    """uint8 RGB in, uint8 RGB out at `scale`. Keeps the network on the GPU between calls."""

    def __init__(self, model: str = DEFAULT_MODEL, scale: float = 2.0, device: str | None = None,
                 half: bool = True, tile: int = 512, whole_px: int = WHOLE_PX):
        if not 1.0 < scale <= 4.0:
            raise SystemExit("--scale must be above 1 and at most 4")
        ensure_weights(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build(model, self.device, fp16=half and self.device.startswith("cuda"))
        if not isinstance(self.net, NetSR) or not self.net.native_scales:
            raise SystemExit(f"{model}: not a network with weights on this machine")
        fits = [s for s in self.net.native_scales if s >= scale]
        if not fits:
            raise SystemExit(f"{model} enlarges at most x{max(self.net.native_scales)}")
        self.native, self.scale, self.tile, self.whole_px = min(fits), scale, tile, whole_px
        # Fast path for convolutional networks on the GPU: weights and activations in float16 and
        # channels-last layout, about 25% faster than autocast on a laptop RTX 5050.
        self.fast = None
        if half and self.device.startswith("cuda") and self.net.family.startswith("regression CNN") and not self.net.max_tile:
            torch.backends.cudnn.benchmark = True
            self.fast = self.net.model(self.native).half().to(memory_format=torch.channels_last)
        self.attention = [m for m in self.net.model(self.native).modules() if isinstance(m, CCALayer)]
        self._cache: dict = {}

    def out_size(self, h: int, w: int) -> tuple[int, int]:
        return round(h * self.scale), round(w * self.scale)

    @torch.inference_mode()
    def _native(self, img: np.ndarray) -> torch.Tensor:
        """The network's own output, (1, 3, native h, native w) in [0, 1]."""
        x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float().div_(255)
        if self.fast is not None:
            return self.fast(x.half().contiguous(memory_format=torch.channels_last)).float().clamp_(0, 1)
        return self.net.forward_tensor(x, self.native).clamp_(0, 1)

    def _area(self, *key) -> torch.Tensor:
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = area_weights(*key).to(self.device)
        return self._cache[key]

    def _to_uint8(self, y: torch.Tensor) -> np.ndarray:
        return y.mul(255).round_().clamp_(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous().cpu().numpy()

    @torch.inference_mode()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        H, W = self.out_size(h, w)
        if h * w <= self.whole_px:
            y, n = self._native(img), self.native
            if (H, W) != (h * n, w * n):
                y = self._area(0, H, h * n / H, 0.0, h * n) @ y @ self._area(0, W, w * n / W, 0.0, w * n).T
            return self._to_uint8(y)
        out = np.zeros((H, W, 3), np.uint8)

        def put(Y0, X0, part):
            out[Y0:Y0 + part.shape[0], X0:X0 + part.shape[1]] = part
        self.scene(lambda y0, y1, x0, x1: img[y0:y1, x0:x1], h, w, put)
        return out

    @torch.inference_mode()
    def scene(self, read, h: int, w: int, put, progress=None) -> None:
        """Enhance an h x w scene window by window. read(y0, y1, x0, x1) returns uint8 RGB pixels, or None
        where there is nothing to enhance; put(Y0, X0, part) receives each finished piece of the output."""
        T, n = self.tile, self.native
        H, W = self.out_size(h, w)
        ny, nx = -(-h // T), -(-w // T)
        total = ny * nx * (2 if self.attention else 1)
        done = 0

        def tick():
            nonlocal done
            done += 1
            if progress:
                progress(done, total)

        table = None
        if self.attention:      # pass 1: each window's attention weights, windows, layers, channels
            rows: dict[tuple[int, int], list] = {}
            for j in range(ny):
                for i in range(nx):
                    # a full-size window even at the far edges, so a thin last strip is not measured alone
                    y1, x1 = min(h, (j + 1) * T), min(w, (i + 1) * T)
                    img = read(max(0, y1 - T), y1, max(0, x1 - T), x1)
                    if img is not None:
                        for m in self.attention:
                            m.record = []
                        self._native(img)
                        rows[(j, i)] = [m.record[0][0, :, 0, 0].float() for m in self.attention]
                        for m in self.attention:
                            m.record = None
                    tick()
            if not rows:
                return
            have = np.array(list(rows))
            table = [torch.stack([torch.stack([rows[tuple(have[np.abs(have - (j, i)).sum(1).argmin()])][k]
                                               for i in range(nx)], 1) for j in range(ny)], 1)
                     for k in range(len(self.attention))]                       # per layer (C, ny, nx)
        for j in range(ny):
            for i in range(nx):
                y0, x0, y1, x1 = j * T, i * T, min(h, (j + 1) * T), min(w, (i + 1) * T)
                a, b, c, d = max(0, y0 - PAD), max(0, x0 - PAD), min(h, y1 + PAD), min(w, x1 + PAD)
                img = read(a, c, b, d)
                if img is None:
                    tick()
                    continue
                if table is not None:
                    wy, wx = lerp_weights(a, c, T, ny).to(self.device), lerp_weights(b, d, T, nx).to(self.device)
                    for m, t in zip(self.attention, table):
                        m.field = lambda x, t=t: ((wy @ t) @ wx.T)[None].to(x.dtype)
                try:
                    y = self._native(img)
                finally:
                    for m in self.attention:
                        m.field = None
                Y0, Y1, X0, X1 = round(y0 * H / h), round(y1 * H / h), round(x0 * W / w), round(x1 * W / w)
                y = area_weights(Y0, Y1, h * n / H, a * n, y.shape[-2]).to(self.device) @ y \
                    @ area_weights(X0, X1, w * n / W, b * n, y.shape[-1]).to(self.device).T
                put(Y0, X0, self._to_uint8(y))
                tick()


def rgb_bands(src) -> list[int]:
    """1-based red, green and blue bands: from the colour interpretation or Sentinel-2 style names, else 1 2 3."""
    names = [i.name for i in src.colorinterp]
    if all(c in names for c in ("red", "green", "blue")):
        return [names.index(c) + 1 for c in ("red", "green", "blue")]
    d = [(x or "").upper() for x in src.descriptions]
    for want in (("B4", "B3", "B2"), ("B04", "B03", "B02"), ("RED", "GREEN", "BLUE")):
        if all(x in d for x in want):
            return [d.index(x) + 1 for x in want]
    return [1, 2, 3]


def fill_nodata(img: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """No-data pixels replaced by the average of the valid ones near them, so their edge is not enhanced."""
    w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 6)
    v = cv2.GaussianBlur(img.astype(np.float32) * ok[..., None], (0, 0), 6)
    mean = img[ok].mean(axis=0)
    f = np.where(w[..., None] > 1e-3, v / np.maximum(w[..., None], 1e-3), mean)
    return np.where(ok[..., None], img, np.clip(np.rint(f), 0, 255)).astype(np.uint8)


def stretch_to_8bit(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    a = (a.astype(np.float32) - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None]
    return np.clip(np.rint(np.nan_to_num(a) * 255), 0, 255).astype(np.uint8)


def geotiff(src_path: Path, out_path: Path, enh: Enhancer, bands: list[int] | None = None) -> None:
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(src_path) as src:
        if src.count < 3:
            raise SystemExit(f"{src_path}: needs at least 3 bands (RGB), has {src.count}")
        bands = bands or rgb_bands(src)
        print(f"  red, green, blue = bands {bands}", file=sys.stderr)
        is_float = np.issubdtype(np.dtype(src.dtypes[0]), np.floating)

        def valid(win=None, shape=None):
            ok = src.dataset_mask(window=win, out_shape=shape) > 0
            if is_float:
                kw = {"out_shape": (3, *shape)} if shape else {}
                ok &= np.isfinite(src.read(bands, window=win, **kw)).all(axis=0)
            return ok

        lo = hi = None
        if src.dtypes[0] != "uint8":
            # percentiles from a coarse read of the whole scene, so every window gets the same stretch
            f = max(1, max(src.width, src.height) // 2000)
            shape = (max(1, src.height // f), max(1, src.width // f))
            small = src.read(bands, out_shape=(3, *shape)).astype(np.float32)
            ok = valid(shape=shape) & (np.nan_to_num(small) > 0).any(axis=0)
            if not ok.any():
                raise SystemExit(f"{src_path}: no valid pixels")
            lo, hi = (np.array([np.percentile(b[ok], q) for b in small]) for q in (2, 98))
        prof = src.profile.copy()
        for k in ("nodata", "photometric", "interleave", "jpeg_quality"):
            prof.pop(k, None)
        h, w = src.height, src.width
        H, W = enh.out_size(h, w)
        t, x, y = src.transform, w / W, h / H                 # the same footprint, in smaller pixels
        prof.update(driver="GTiff", width=W, height=H, count=3, dtype="uint8", transform=type(t)(t.a * x, t.b * y, t.c, t.d * x, t.e * y, t.f),
                    compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", photometric="RGB")
        masked = is_float or not (src.dataset_mask(out_shape=(min(h, 2048), min(w, 2048))) > 0).all() \
            or src.nodata is not None or len(src.colorinterp) == 4
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(out_path, "w", **prof) as dst:
            if lo is not None:
                dst.update_tags(SR_STRETCH=f"8-bit stretch per band, 2nd-98th percentile: low {lo.tolist()}, high {hi.tolist()}")
            dst.update_tags(SR_MODEL=enh.net.name, SR_SCALE=str(enh.scale), SR_BANDS=str(bands),
                            SR_SOURCE="https://github.com/Kronbii/aerial-super-resolution")

            def read(y0, y1, x0, x1):
                win = Window(x0, y0, x1 - x0, y1 - y0)
                block = src.read(bands, window=win)
                ok = valid(win) if masked else None
                if ok is not None and not ok.any():
                    return None
                if lo is not None:
                    block = stretch_to_8bit(block, lo, hi)
                img = block.transpose(1, 2, 0)
                return img if ok is None or ok.all() else fill_nodata(img, ok)

            def put(Y0, X0, part):
                win = Window(X0, Y0, part.shape[1], part.shape[0])
                dst.write(part.transpose(2, 0, 1), window=win)

            enh.scene(read, h, w, put, lambda k, n: print(f"\r  {k}/{n} windows", end="", file=sys.stderr, flush=True))
            if masked:
                step = 2048
                for Y0 in range(0, H, step):
                    Y1 = min(H, Y0 + step)
                    rows_ = np.minimum(((np.arange(Y0, Y1) + 0.5) * h / H).astype(int), h - 1)
                    ok = valid(Window(0, int(rows_[0]), w, int(rows_[-1] - rows_[0] + 1)))
                    cols = np.minimum(((np.arange(W) + 0.5) * w / W).astype(int), w - 1)
                    dst.write_mask(ok[rows_ - rows_[0]][:, cols], window=Window(0, Y0, W, Y1 - Y0))
            print(file=sys.stderr)


def video(source: str, out_path: Path, enh: Enhancer, max_frames: int | None) -> None:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer, n, t_total, t_last = None, 0, 0.0, time.time()
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        sr = enh(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if enh.device.startswith("cuda"):
            torch.cuda.synchronize()
        t_total += time.perf_counter() - t0
        n += 1
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (sr.shape[1], sr.shape[0]))
        writer.write(cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
        if time.time() - t_last > 2:
            print(f"\r  {n} frames, {n / t_total:.1f} frames/s enhancing ({frame.shape[1]}x{frame.shape[0]} -> {sr.shape[1]}x{sr.shape[0]})",
                  end="", file=sys.stderr, flush=True)
            t_last = time.time()
    cap.release()
    if writer is not None:
        writer.release()
    if n:
        print(f"\n{n} frames, {1000 * t_total / n:.1f} ms per frame ({n / t_total:.1f} frames/s) -> {out_path}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="images, GeoTIFFs, videos, or a camera number")
    ap.add_argument("--scale", type=float, default=2.0, help="enlargement, above 1 and at most 4 (default 2)")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(n for n in REGISTRY if n not in ("bicubic", "lanczos")))
    ap.add_argument("--out", default=None, help="output path (one input) or folder (several)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fp32", action="store_true", help="full precision on the GPU (default: half precision)")
    ap.add_argument("--bands", type=int, nargs=3, default=None, metavar=("R", "G", "B"),
                    help="GeoTIFF: which bands are red, green and blue (default: from the file, else 1 2 3)")
    ap.add_argument("--max-frames", type=int, default=None, help="video or camera: stop after N frames")
    a = ap.parse_args()
    enh = Enhancer(a.model, a.scale, a.device, half=not a.fp32)
    tag = f"_x{a.scale:g}"
    for inp in a.inputs:
        p = Path(inp)
        ext = p.suffix.lower()
        if a.out and len(a.inputs) == 1 and not Path(a.out).is_dir():
            out = Path(a.out)
        else:
            folder = Path(a.out) if a.out else (p.parent if p.suffix else Path("."))
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / (f"{p.stem}{tag}" + (".tif" if ext in GEO_EXT else ".mp4" if ext not in IMAGE_EXT else ".png"))
        t0 = time.time()
        if ext in GEO_EXT:
            geotiff(p, out, enh, a.bands)
        elif ext in IMAGE_EXT:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f"cannot read {p}")
            sr = enh(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            cv2.imwrite(str(out), cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
        else:
            video(inp, out, enh, a.max_frames)
            continue
        print(f"{p} -> {out} ({time.time() - t0:.1f} s)", file=sys.stderr)


if __name__ == "__main__":
    main()
