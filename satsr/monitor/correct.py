"""What has to be taken out before two dates can be compared: a shift, and the day's own colour cast.

L2A images already have the atmosphere removed, on average over the scene. What remains is a small shift
between dates (a fraction of a pixel, up to about one) and a slightly different haze, sun height and viewing
angle on each. Both look like change along every edge and over every surface of the area.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .stack import Stack

FINE = 100              # the shift is found to 1/100 pixel
AGREE = 0.3             # pixels: a real shift moves the whole image, so the quarters of the image must agree with it this well


def _edges(img: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """What the shift is measured on: local contrast, zero where the ground is hidden."""
    f = np.where(clear, img, 0).astype(np.float32)
    w = clear.astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 6)
    detail = (f - blur(f) / np.maximum(blur(w), 1e-3)) * w
    detail = np.clip(detail, -4 * np.std(detail[clear]), 4 * np.std(detail[clear]))
    return detail * cv2.GaussianBlur(cv2.erode(w, np.ones((9, 9))), (0, 0), 2)


def shift_between(ref: np.ndarray, img: np.ndarray, clear: np.ndarray) -> tuple[float, float]:
    """(dy, dx) by which img has moved against ref, in pixels, from the peak of their cross-correlation."""
    a, b = _edges(ref, clear), _edges(img, clear)
    h, w = a.shape
    cross = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
    cc = np.fft.ifft2(cross).real
    fy, fx = np.fft.fftfreq(h), np.fft.fftfreq(w)
    reach = 5
    near = np.full_like(cc, -np.inf)
    for r in (slice(0, reach + 1), slice(-reach, None)):
        for c in (slice(0, reach + 1), slice(-reach, None)):
            near[r, c] = cc[r, c]
    y, x = np.unravel_index(near.argmax(), cc.shape)
    y, x = (y - h if y > h / 2 else y), (x - w if x > w / 2 else x)
    for step in (0.1, 1 / FINE):                 # evaluate the correlation between pixels, around the peak
        ys, xs = y + step * np.arange(-10, 11), x + step * np.arange(-10, 11)
        fine = (np.exp(2j * np.pi * np.outer(ys, fy)) @ cross @ np.exp(2j * np.pi * np.outer(fx, xs))).real
        i, j = np.unravel_index(fine.argmax(), fine.shape)
        y, x = ys[i], xs[j]
    return float(y), float(x)


def believable(ref: np.ndarray, img: np.ndarray, clear: np.ndarray, shift: tuple[float, float]) -> bool:
    """Whether at least three quarters of the image give the same shift as the whole. An estimate from haze, from a few
    clear pixels or from ground without texture does not repeat from one quarter to the next; a real one does, also
    when it is large (some winter images of one area sat 13 m, 1.35 pixels, off the others, in every quarter alike)."""
    h, w = ref.shape[0] // 2, ref.shape[1] // 2
    same = 0
    for r in (0, h):
        for c in (0, w):
            part = (slice(r, r + h), slice(c, c + w))
            if clear[part].mean() > 0.1:
                got = shift_between(ref[part], img[part], clear[part])
                same += max(abs(got[0] - shift[0]), abs(got[1] - shift[1])) <= AGREE
    return same >= 3


def up(mask: np.ndarray) -> np.ndarray:
    """A 20 m map on the 10 m grid."""
    return mask.repeat(2, 0).repeat(2, 1)


def reference(s: Stack, use: np.ndarray, band: int = 2, rows: int = 128) -> np.ndarray:
    """Median of a 10 m band over the chosen dates' clear pixels."""
    out = np.zeros(s.b10.shape[2:], np.float32)
    for r in range(0, out.shape[0], rows):
        v = s.b10[use, band, r:r + rows].astype(np.float32)
        v[~s.clear[use, r // 2:(r + rows) // 2].repeat(2, 1).repeat(2, 2)] = np.nan
        with np.errstate(all="ignore"):
            out[r:r + rows] = np.nanmedian(v, 0)
    return np.nan_to_num(out)


def shifts(s: Stack, rounds: int = 2) -> np.ndarray:
    """(date, 2): each image's shift against the median of the 25 clearest dates. The median is itself blurred
    by the shifts, so it is rebuilt once from the corrected images."""
    best = np.argsort([-i["clear"] for i in s.info])[:25]
    ref = reference(s, np.sort(best))
    out = np.zeros((len(s.dates), 2))
    for n in range(rounds):
        wild = np.zeros(len(out), bool)
        for i in range(len(s.dates)):
            img, clear = s.b10[i, 2].astype(np.float32), up(s.clear[i]) & (ref > 0)
            out[i] = shift_between(ref, img, clear)
            wild[i] = not believable(ref, img, clear, tuple(out[i]))
        out -= np.median(out[~wild], 0) if not wild.all() else 0
        out[wild] = 0                                    # too little to hold on to: leave that image where it is
        if n + 1 < rounds:
            moved = np.stack([move(s.b10[i, 2].astype(np.float32), out[i]) for i in best])
            moved[np.stack([~up(s.clear[i]) for i in best])] = np.nan
            with np.errstate(all="ignore"):
                ref = np.nan_to_num(np.nanmedian(moved, 0))
    if wild.any():
        print(f"{int(wild.sum())} of {len(out)} images gave no believable shift and were left unshifted", flush=True)
    return out


def move(img: np.ndarray, shift, scale: float = 1.0) -> np.ndarray:
    """img moved back by a measured shift (in 10 m pixels; scale 0.5 for a 20 m band)."""
    dy, dx = shift[0] * scale, shift[1] * scale
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, img.shape[::-1], flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def align(s: Stack, rows: int = 64, edge: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """The whole series with its shifts undone and its 20 m bands interpolated to 10 m, stored once in the area's
    folder and laid out by rows, so that a detector reads one strip of all dates at a time.
    Returns (row, date, band, column) uint16 and (row, date, column) bool, as memory maps."""
    d, (T, _, H, W) = s.area.dir, s.b10.shape
    if not (d / "aligned.npy").exists():
        shift = shifts(s)
        (d / "shifts.json").write_text(json.dumps([[str(a), *np.round(v, 3).tolist()] for a, v in zip(s.dates, shift)]))
        x = np.lib.format.open_memmap(d / "aligned.part.npy", "w+", np.uint16, (H, T, 10, W))
        ok = np.lib.format.open_memmap(d / "aligned_ok.npy", "w+", bool, (H, T, W))
        for r0 in range(0, H, rows):
            r1 = min(r0 + rows, H)
            a, b = max(r0 - edge, 0), min(r1 + edge, H)
            strip, seen = np.empty((r1 - r0, T, 10, W), np.uint16), np.empty((r1 - r0, T, W), bool)

            def one(i):
                fine, coarse = s.b10[i, :, a:b].astype(np.float32), s.b20[i, :, a // 2:b // 2].astype(np.float32)
                for k in range(10):
                    v = fine[k] if k < 4 else cv2.resize(coarse[k - 4], (W, b - a), interpolation=cv2.INTER_CUBIC)
                    strip[:, i, k] = np.clip(np.rint(move(v, shift[i])[r0 - a:r1 - a]), 1, 65535)
                seen[:, i] = up(s.clear[i, a // 2:b // 2])[r0 - a:r1 - a]
            with ThreadPoolExecutor(6) as pool:
                list(pool.map(one, range(T)))
            x[r0:r1], ok[r0:r1] = strip, seen
        x.flush()
        ok.flush()
        os.replace(d / "aligned.part.npy", d / "aligned.npy")
    return np.load(d / "aligned.npy", mmap_mode="r"), np.load(d / "aligned_ok.npy", mmap_mode="r")
