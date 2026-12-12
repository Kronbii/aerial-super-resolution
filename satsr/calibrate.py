"""Measure how a real 0.5 m satellite image is blurred and how noisy it is, from real pairs
(NEXT_STEPS.md, C8: the blur model used so far was assumed, never measured).

    python -m satsr.calibrate --split val       # results/calibration_<split>.json

For every real pair (satsr/realfine.py) the finest aerial reference is taken down to 0.5 m through a
Gaussian blur of sigma s input pixels and an area average, for s from 0 to 1.6. The s whose result is
closest to the real input (PSNR) is that tile's effective blur. The noise is the standard deviation of
what is left in the input's finest detail after the best fit. The protocol's simulated sensor has
s = 0.39 (MTF 0.30 at Nyquist); a real value far from that means the simulated benchmark and any model
trained on it are tuned to the wrong blur.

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

SIGMAS = np.round(np.arange(0.0, 1.61, 0.05), 3)


def shrink(img: np.ndarray, size: int, sigma_in: float) -> np.ndarray:
    """img -> size x size: Gaussian blur of sigma_in input pixels (in img's pixels), then area average."""
    f = img.shape[0] / size
    s = sigma_in * f
    x = img.astype(np.float32)
    if s > 0.05:
        k = 2 * math.ceil(3 * s) + 1
        x = cv2.GaussianBlur(x, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)


def fit(lr: np.ndarray, ref: np.ndarray, border: int = 3) -> dict:
    size = lr.shape[0]
    sl = slice(border, -border)
    scores = []
    for s in SIGMAS:
        sim = np.clip(np.rint(shrink(ref, size, float(s))), 0, 255).astype(np.uint8)
        scores.append(psnr(sim[sl, sl], lr[sl, sl]))
    k = int(np.argmax(scores))
    best = np.clip(np.rint(shrink(ref, size, float(SIGMAS[k]))), 0, 255).astype(np.uint8)
    hp = lambda a: (a.astype(np.float32) - cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0))
    noise = float(np.std((hp(lr) - hp(best))[sl, sl]))
    return {"sigma": float(SIGMAS[k]), "psnr": float(scores[k]), "noise_dn": round(noise, 2),
            "at_protocol_sigma": float(scores[int(np.argmin(np.abs(SIGMAS - 0.39)))])}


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
    out = {"split": a.split, "method": __doc__.split("\n\n")[2].strip(), "protocol_sigma": 0.39, "tiles": rows,
           "images": images, "sigma_per_image": {"min": min(sig), "median": float(np.median(sig)), "max": max(sig)} if sig else None}
    p = protocol.RESULTS_DIR / f"calibration_{a.split}.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"per image: {json.dumps(images, indent=0)}\nwrote {p}")


if __name__ == "__main__":
    main()
