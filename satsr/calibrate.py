"""Measure how a real 0.5 m satellite image is blurred and how noisy it is, from real pairs
(NEXT_STEPS.md, C8: the blur model used so far was assumed, never measured).

    python -m satsr.calibrate --split val       # results/calibration_<split>.json

For every real pair (satsr/realfine.py) the finest aerial reference is taken down to 0.5 m through a
Gaussian blur of sigma s input pixels and an area average, for s from 0 to 3. The s whose power spectrum
best matches the real input's (log power, 0.05-0.45 cycles per pixel, plus a flat noise floor) is that
tile's effective blur, and the floor gives its noise. Spectra ignore where things are, so the roof lean
and the metre-scale offsets left in real pairs do not bias the fit. Matching pixels (PSNR) does: blur
hides misplacement, so a pixel fit drifts to the largest blur tried (it gave 1.6, the limit, on every
validation tile). The protocol's simulated sensor has s = 0.39 (MTF 0.30 at Nyquist); a real value far
from that means the simulated benchmark and any model trained on it are tuned to the wrong blur.

The fit uses the input and the aerial reference only, so the training degradation it yields is not
tuned to any method's output. Use the validation pairs to set it; the test pairs only to report it.
"""

import argparse
import json
import math

import cv2
import numpy as np

from . import protocol
from .metrics import psnr
from .realfine import load

SIGMAS = np.round(np.arange(0.0, 3.01, 0.05), 3)
BINS = np.linspace(0.02, 0.5, 25)       # radial frequency bins, cycles per input pixel
BAND = (0.05, 0.45)                    # bins the fit uses
FLOOR = 0.4                            # bins above this set the noise floor


def shrink(img: np.ndarray, size: int, sigma_in: float) -> np.ndarray:
    """img -> size x size: Gaussian blur of sigma_in input pixels (in img's pixels), then area average."""
    f = img.shape[0] / size
    s = sigma_in * f
    x = img.astype(np.float32)
    if s > 0.05:
        k = 2 * math.ceil(3 * s) + 1
        x = cv2.GaussianBlur(x, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)


def spectrum(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Radially averaged power spectrum of the grey image (Hann window), and the window's sum of squares."""
    g = img.astype(np.float64)
    if g.ndim == 3:
        g = g @ np.array([0.299, 0.587, 0.114])
    g -= g.mean()
    n = g.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    P = np.abs(np.fft.fftshift(np.fft.fft2(g * w))) ** 2
    y, x = np.indices(P.shape) - n // 2
    idx = np.digitize((np.hypot(x, y) / n).ravel(), BINS)
    return np.array([P.ravel()[idx == k].mean() for k in range(1, len(BINS))]), float((w ** 2).sum())


def fit(lr: np.ndarray, ref: np.ndarray, border: int = 3) -> dict:
    size = lr.shape[0]
    sl = slice(border, -border)
    f = (BINS[1:] + BINS[:-1]) / 2
    band, hi = (f > BAND[0]) & (f < BAND[1]), f > FLOOR
    P_lr, w2 = spectrum(lr)
    best = None
    for s in SIGMAS:
        P_sim, _ = spectrum(np.clip(shrink(ref, size, float(s)), 0, 255))
        N = max(0.0, float(np.median((P_lr - P_sim)[hi])))
        err = float(np.mean((np.log(P_sim[band] + N + 1e-6) - np.log(P_lr[band] + 1e-6)) ** 2))
        if best is None or err < best[0]:
            best = (err, float(s), N)
    err, sigma, N = best
    pix = lambda s: psnr(np.clip(np.rint(shrink(ref, size, s)), 0, 255).astype(np.uint8)[sl, sl], lr[sl, sl])
    return {"sigma": sigma, "spectral_err": round(err, 4), "noise_dn": round(math.sqrt(N / w2), 2),
            "psnr": float(pix(sigma)), "at_protocol_sigma": float(pix(0.39))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    rows = []
    for meta, imgs in load(a.split):
        refs = sorted((k for k in imgs if k.startswith("ref")), key=lambda k: int(k[3:]))
        if not refs:
            continue
        r = fit(imgs["input"], imgs[refs[0]])
        rows.append(dict(r, file=meta["file"], event=meta["event"], catalog_id=meta["catalog_id"],
                         platform=meta["platform"], gsd=meta["gsd"], off_nadir=meta["off_nadir"], ref=refs[0]))
        print(f"{meta['file']}: sigma {r['sigma']:.2f} input px, PSNR {r['psnr']:.2f} (at 0.39: {r['at_protocol_sigma']:.2f}), "
              f"noise {r['noise_dn']:.1f} DN", flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["catalog_id"], []).append(r)
    images = {c: {"n": len(v), "platform": v[0]["platform"], "sigma_median": float(np.median([r["sigma"] for r in v])),
                  "noise_median": float(np.median([r["noise_dn"] for r in v]))} for c, v in by.items()}
    sig = [v["sigma_median"] for v in images.values()]
    if sig:
        print(f"sigma per image: {min(sig):.2f} to {max(sig):.2f} (protocol 0.39)")
    out = {"split": a.split, "method": __doc__.split("\n\n")[2].strip(), "protocol_sigma": 0.39, "tiles": rows,
           "images": images, "sigma_per_image": {"min": min(sig), "median": float(np.median(sig)), "max": max(sig)} if sig else None}
    p = protocol.RESULTS_DIR / f"calibration_{a.split}.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"per image: {json.dumps(images, indent=0)}\nwrote {p}")


if __name__ == "__main__":
    main()
