"""Measures that say what PSNR does not: how sharp an output is, what detail it invented or lost,
and whether it still agrees with its input. Added after the audit of 12 Dec 2026 (NEXT_STEPS.md,
A8): PSNR rewards blur and cannot tell a faithful image from a plausible one.

All work on uint8 RGB at the output grid and compare with a reference on the same grid.

- sharpness_ratio: mean gradient magnitude of the output over that of the reference.
  1.0 is right; below 1 is soft; above 1 is over-sharpened.
- invented / lost: detail is the grey image minus its Gaussian blur (sigma 1 px). A pixel holds
  detail when that difference is at least DETAIL grey levels. Detail in the output with nothing
  comparable (under half the threshold) anywhere in the reference's 3 x 3 neighbourhood is
  invented; detail in the reference with nothing comparable near it in the output is lost. The
  neighbourhood forgives sub-pixel misalignment. Both are given per 100 detail pixels of the
  reference, so they compare across scenes.
- input_consistency: the output taken back to the input grid with the sensor model and compared
  with the input (PSNR). It says whether the output could have produced what the satellite saw.
- cluster_ci: a 95% interval for a mean difference that treats tiles from one place (or one
  satellite image) as one sample, by resampling places. Tiles from one place are not
  independent (NEXT_STEPS.md, E3).
"""

import math

import cv2
import numpy as np

from . import protocol
from .metrics import psnr

DETAIL = 6.0


def _grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)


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
    Gaussian PSF with sigma = 0.39 x factor output pixels, then area average."""
    f = img.shape[0] / size
    sigma = 0.3905 * f
    k = 2 * math.ceil(3 * sigma) + 1
    b = cv2.GaussianBlur(img.astype(np.float32), (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    return np.clip(np.rint(cv2.resize(b, (size, size), interpolation=cv2.INTER_AREA)), 0, 255).astype(np.uint8)


def input_consistency(out: np.ndarray, lr: np.ndarray, border: int = 2) -> float:
    back = sensor_shrink(out, lr.shape[0])
    sl = slice(border, -border) if border else slice(None)
    return psnr(back[sl, sl], lr[sl, sl])


def cluster_ci(diffs: dict[str, list[float]], n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float, int]:
    """diffs: per cluster (place or image), the per-tile differences.
    Returns (mean over clusters of the cluster means, 2.5th and 97.5th bootstrap percentiles, clusters)."""
    means = np.array([np.mean(v) for v in diffs.values()])
    k = len(means)
    if k < 2:
        return float(means.mean()), float("nan"), float("nan"), k
    rng = np.random.default_rng(seed)
    boots = means[rng.integers(0, k, (n_boot, k))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(means.mean()), float(lo), float(hi), k


SENSOR_SIGMA_PER_FACTOR = 0.3905
assert abs(SENSOR_SIGMA_PER_FACTOR - 0.3905) < 1e-9 and protocol.MTF_AT_NYQUIST == 0.30
