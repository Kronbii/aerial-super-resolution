"""Measures that say what PSNR does not: how sharp an output is, what detail it invented or lost,
and whether it still agrees with its input. Added after the audit of 12 Dec 2026 (AUDIT.md,
A8): PSNR rewards blur and cannot tell a faithful image from a plausible one.

All work on uint8 RGB at the output grid and compare with a reference on the same grid.

- sharpness_ratio: mean gradient magnitude of the output over that of the reference.
  1.0 is right; below 1 is soft; above 1 is over-sharpened.
- true_detail: does the fine detail match the reference's? Correlation per spatial frequency, which
  sharpening cannot raise. This is the measure of recovered detail; read it before invented / lost.
- invented / lost: a contrast measure. A plain sharpening filter lowers "lost" as much as a network
  does (AUDIT.md, F1), so it only means something next to the sharpened-bicubic control. Detail is the grey image minus its Gaussian blur (sigma 1 px). A pixel holds
  detail when that difference is at least DETAIL grey levels. Detail in the output with nothing
  comparable (under half the threshold) anywhere in the reference's 3 x 3 neighbourhood is
  invented; detail in the reference with nothing comparable near it in the output is lost. The
  neighbourhood forgives sub-pixel misalignment. Both are given per 100 detail pixels of the
  reference, so they compare across scenes.
- input_consistency: the output taken back to the input grid with the sensor model and compared
  with the input (PSNR). It says whether the output could have produced what the satellite saw.
- displacement / align_to: for real pairs only. The aerial reference and the satellite input
  disagree locally by metres (roofs lean differently at different view angles; ground moves a
  little). A field of local shifts is found by matching the bicubic enlargement of the input
  against the reference in 8 m patches (search +-4 m), smoothed, and the reference is warped onto
  the input's geometry. The field depends on the input and the reference only, never on a
  method's output, so every method is scored against the same warped reference.
- cluster_ci: a 95% interval for a mean difference that treats tiles from one place (or one
  satellite image) as one sample. Tiles from one place are not
  independent (AUDIT.md, E3).
"""

import math
from functools import lru_cache

import cv2
import numpy as np

from .degrade import sensor_sigma
from .metrics import psnr

DETAIL = 6.0


MEASURES_VERSION = 2        # bump when any measure here changes: stored scores of another version are redone


def _grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)


def gradient(img: np.ndarray) -> float:
    g = _grey(img)
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())


def sharpness_ratio(out: np.ndarray, ref: np.ndarray) -> float:
    r = gradient(ref)
    return gradient(out) / r if r > 0 else float("nan")


def detail(img: np.ndarray) -> np.ndarray:
    g = _grey(img)
    return np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.0))


def invented_lost(out: np.ndarray, ref: np.ndarray, t: float = DETAIL) -> tuple[float, float]:
    """(invented, lost) per 100 detail pixels of the reference."""
    do, dr = detail(out), detail(ref)
    k = np.ones((3, 3), np.uint8)
    near_r = cv2.dilate(dr, k)
    near_o = cv2.dilate(do, k)
    n = max(int((dr >= t).sum()), 1)
    invented = int(((do >= t) & (near_r < t / 2)).sum())
    lost = int(((dr >= t) & (near_o < t / 2)).sum())
    return 100.0 * invented / n, 100.0 * lost / n


def sensor_shrink(img: np.ndarray, size: int) -> np.ndarray:
    """img taken to size x size with the protocol's sensor model, for any (also non-integer) factor:
    Gaussian PSF with the protocol's sigma (0.39 x factor output pixels), then area average."""
    f = img.shape[0] / size
    sigma = sensor_sigma(1) * f
    k = 2 * math.ceil(3 * sigma) + 1
    b = cv2.GaussianBlur(img.astype(np.float32), (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(np.rint(cv2.resize(b, (size, size), interpolation=cv2.INTER_AREA)), 0, 255).astype(np.uint8)


def input_consistency(out: np.ndarray, lr: np.ndarray, border: int = 2) -> float:
    back = sensor_shrink(out, lr.shape[0])
    sl = slice(border, -border) if border else slice(None)
    return psnr(back[sl, sl], lr[sl, sl])


BAND_LOW, BAND_LIMIT, BAND_HIGH, BAND_STEP = 0.30, 0.50, 0.80, 0.025       # cycles per input pixel


@lru_cache(maxsize=8)
def _rings(n: int, per_input: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For an n x n image: the Hann window, each FFT cell's ring (0 = outside the bands), and which rings
    lie below the input's sampling limit."""
    f = np.fft.fftfreq(n)
    f = np.hypot(*np.meshgrid(f, f)) * per_input
    top = min(BAND_HIGH, 0.5 * per_input)
    edges = np.append(np.arange(BAND_LOW, top - 1e-9, BAND_STEP), top)
    ring = np.digitize(f.ravel(), edges)
    ring[ring == len(edges)] = 0
    return np.outer(np.hanning(n), np.hanning(n)), ring, (edges[:-1] + edges[1:]) / 2 < BAND_LIMIT


def true_detail(out: np.ndarray, ref: np.ndarray, per_input: float) -> tuple[float, float]:
    """(near, beyond): Fourier ring correlation of the output with the reference, averaged over the
    frequencies just below the input's sampling limit (0.3-0.5 cycles per input pixel) and just above it
    (0.5-0.8, or up to the output's own limit). per_input = output pixels per input pixel. 1 means the same
    detail, 0 unrelated detail. Sharpening multiplies each frequency by a constant, which cancels: it cannot
    raise this score, so only detail that is really recovered does."""
    a, b = _grey(out).astype(np.float64), _grey(ref).astype(np.float64)
    w, ring, below = _rings(a.shape[0], round(per_input, 6))
    A, B = np.fft.fft2((a - a.mean()) * w).ravel(), np.fft.fft2((b - b.mean()) * w).ravel()
    total = lambda v: np.bincount(ring, v, len(below) + 1)[1:]
    den = np.sqrt(total(np.abs(A) ** 2) * total(np.abs(B) ** 2))
    c = np.divide(total((A * B.conj()).real), den, out=np.zeros(len(below)), where=den > 0)
    return float(c[below].mean()), float(c[~below].mean()) if (~below).any() else float("nan")


def cluster_ci(diffs: dict[str, list[float]]) -> tuple[float, float, float, int]:
    """diffs: per cluster (place or image), the per-tile differences.
    Returns (mean over clusters of the cluster means, 95% interval low and high, clusters). The interval is
    Student's t on the cluster means. A percentile bootstrap was used until 22 Dec 2026; with the 5 to 17
    clusters here it covers the truth only 84-93% of the time (AUDIT.md, F3)."""
    from scipy.stats import t
    means = np.array([np.mean(v) for v in diffs.values()])
    k = len(means)
    if k < 2:
        return float(means.mean()), float("nan"), float("nan"), k
    half = float(t.ppf(0.975, k - 1) * means.std(ddof=1) / math.sqrt(k))
    return float(means.mean()), float(means.mean()) - half, float(means.mean()) + half, k


def displacement(guide: np.ndarray, ref: np.ndarray, patch: int, reach: int, min_ncc: float = 0.3) -> np.ndarray:
    """(2, H, W) float32 field (dy, dx) such that ref sampled at (y + dy, x + dx) lines up with guide."""
    from scipy.ndimage import map_coordinates, median_filter
    g, r = _grey(guide), _grey(ref)
    h, w = g.shape
    step = max(1, patch // 2)
    ys = list(range(reach, h - reach - patch + 1, step))
    xs = list(range(reach, w - reach - patch + 1, step))
    if not ys or not xs:
        return np.zeros((2, h, w), np.float32)
    grid = np.full((2, len(ys), len(xs)), np.nan, np.float32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            t = g[y:y + patch, x:x + patch]
            if t.std() < 2.0:                   # flat patch: no shift can be measured
                continue
            m = cv2.matchTemplate(r[y - reach:y + patch + reach, x - reach:x + patch + reach], t, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (bx, by) = cv2.minMaxLoc(m)
            if peak >= min_ncc:
                grid[:, i, j] = (by - reach, bx - reach)
    ok = ~np.isnan(grid[0])
    if not ok.any():
        return np.zeros((2, h, w), np.float32)
    for k in range(2):
        grid[k][~ok] = np.median(grid[k][ok])
        grid[k] = median_filter(grid[k], size=3, mode="nearest")
    # patch centres -> every pixel (linear, held constant beyond the outer centres)
    cy = (np.arange(h) - (ys[0] + patch / 2 - 0.5)) / step
    cx = (np.arange(w) - (xs[0] + patch / 2 - 0.5)) / step
    yy, xx = np.meshgrid(np.clip(cy, 0, len(ys) - 1), np.clip(cx, 0, len(xs) - 1), indexing="ij")
    return np.stack([map_coordinates(grid[k], [yy, xx], order=1, mode="nearest") for k in range(2)]).astype(np.float32)


def align_to(ref: np.ndarray, field: np.ndarray) -> np.ndarray:
    """ref warped by a displacement field (see displacement)."""
    h, w = ref.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    return cv2.remap(ref, xx + field[1], yy + field[0], interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

