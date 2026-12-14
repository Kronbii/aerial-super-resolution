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
input's coordinate system and footprint, with pixels `scale` times smaller. Inputs that are not
8-bit are stretched to 8 bits (2nd to 98th percentile per band) first, and the stretch is written
into the output's metadata.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import protocol
from .methods import REGISTRY, NetSR, build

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


class Enhancer:
    """uint8 RGB in, uint8 RGB out at `scale`. Keeps the network on the GPU between calls."""

    def __init__(self, model: str = DEFAULT_MODEL, scale: float = 2.0, device: str | None = None,
                 half: bool = True, tile: int = 768):
        if not 1.0 < scale <= 4.0:
            raise SystemExit("--scale must be above 1 and at most 4")
        ensure_weights(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build(model, self.device, fp16=half and self.device.startswith("cuda"))
        if not isinstance(self.net, NetSR) or not self.net.native_scales:
            raise SystemExit(f"{model}: not a network with weights on this machine")
        self.native = min([s for s in self.net.native_scales if s >= scale] or [max(self.net.native_scales)])
        self.scale, self.tile = scale, tile
        # Fast path for convolutional networks on the GPU: weights and activations in float16 and
        # channels-last layout, about 25% faster than autocast on a laptop RTX 5050.
        self.fast = None
        if half and self.device.startswith("cuda") and self.net.family.startswith("regression CNN") and not self.net.max_tile:
            torch.backends.cudnn.benchmark = True
            self.fast = self.net.model(self.native).half().to(memory_format=torch.channels_last)

    def out_size(self, h: int, w: int) -> tuple[int, int]:
        return round(h * self.scale), round(w * self.scale)

    @torch.inference_mode()
    def tensor(self, x: torch.Tensor) -> torch.Tensor:
        """(1, 3, h, w) float in [0, 1] on the device -> (1, 3, H, W) at `scale`."""
        h, w = x.shape[-2:]
        if self.fast is not None:
            y = self.fast(x.half().contiguous(memory_format=torch.channels_last)).float()
        else:
            y = self.net.forward_tensor(x, self.native)
        H, W = self.out_size(h, w)
        if y.shape[-2:] != (H, W):
            y = F.interpolate(y, size=(H, W), mode="area" if self.native > self.scale else "bicubic")
        return y.clamp_(0, 1)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if max(h, w) <= self.tile:
            return self._run(img)
        # large image: overlapping tiles, each cropped back to its own area before it is placed
        H, W = self.out_size(h, w)
        out = np.zeros((H, W, 3), np.uint8)
        pad = 16
        for y0 in range(0, h, self.tile):
            for x0 in range(0, w, self.tile):
                y1, x1 = min(h, y0 + self.tile), min(w, x0 + self.tile)
                a, b = max(0, y0 - pad), max(0, x0 - pad)
                c, d = min(h, y1 + pad), min(w, x1 + pad)
                sr = self._run(img[a:c, b:d])
                s = self.scale
                oy, ox = round((y0 - a) * s), round((x0 - b) * s)
                Y0, X0, Y1, X1 = round(y0 * s), round(x0 * s), round(y1 * s), round(x1 * s)
                out[Y0:Y1, X0:X1] = sr[oy:oy + (Y1 - Y0), ox:ox + (X1 - X0)]
        return out

    @torch.inference_mode()
    def _run(self, img: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float().div_(255)
        y = self.tensor(x).mul_(255).round_().to(torch.uint8)
        return y[0].permute(1, 2, 0).cpu().numpy()


def stretch_to_8bit(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    a = (a.astype(np.float32) - lo[:, None, None]) / np.maximum(hi - lo, 1e-6)[:, None, None]
    return np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)


def geotiff(src_path: Path, out_path: Path, enh: Enhancer, window: int = 1024) -> None:
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(src_path) as src:
        if src.count < 3:
            raise SystemExit(f"{src_path}: needs at least 3 bands (RGB), has {src.count}")
        lo = hi = None
        if src.dtypes[0] != "uint8":
            # percentiles from a coarse read of the whole scene, so every window gets the same stretch
            f = max(1, max(src.width, src.height) // 2000)
            small = src.read([1, 2, 3], out_shape=(3, max(1, src.height // f), max(1, src.width // f))).astype(np.float32)
            lo = np.array([np.percentile(b[b > 0], 2) if (b > 0).any() else 0 for b in small])
            hi = np.array([np.percentile(b[b > 0], 98) if (b > 0).any() else 1 for b in small])
        s = enh.scale
        prof = src.profile.copy()
        H, W = enh.out_size(src.height, src.width)
        prof.update(driver="GTiff", width=W, height=H, count=3, dtype="uint8", transform=src.transform * src.transform.scale(src.width / W, src.height / H),
                    compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER", photometric="RGB", nodata=None)
        pad = 16
        with rasterio.open(out_path, "w", **prof) as dst:
            if lo is not None:
                dst.update_tags(SR_STRETCH=f"8-bit stretch per band, 2nd-98th percentile: low {lo.tolist()}, high {hi.tolist()}")
            dst.update_tags(SR_MODEL=enh.net.name, SR_SCALE=str(s), SR_SOURCE="https://github.com/Kronbii/aerial-super-resolution")
            n = math.ceil(src.height / window) * math.ceil(src.width / window)
            k = 0
            for y0 in range(0, src.height, window):
                for x0 in range(0, src.width, window):
                    y1, x1 = min(src.height, y0 + window), min(src.width, x0 + window)
                    a, b = max(0, y0 - pad), max(0, x0 - pad)
                    c, d = min(src.height, y1 + pad), min(src.width, x1 + pad)
                    block = src.read([1, 2, 3], window=Window(b, a, d - b, c - a))
                    if lo is not None:
                        block = stretch_to_8bit(block, lo, hi)
                    sr = enh(block.transpose(1, 2, 0))
                    oy, ox = round((y0 - a) * s), round((x0 - b) * s)
                    Y0, X0, Y1, X1 = round(y0 * s), round(x0 * s), round(y1 * s), round(x1 * s)
                    part = sr[oy:oy + (Y1 - Y0), ox:ox + (X1 - X0)]
                    dst.write(part.transpose(2, 0, 1), window=Window(X0, Y0, X1 - X0, Y1 - Y0))
                    k += 1
                    print(f"\r  {k}/{n} windows", end="", file=sys.stderr, flush=True)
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
            geotiff(p, out, enh)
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
