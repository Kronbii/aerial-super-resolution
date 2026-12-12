"""Sub-pixel registration between a low-resolution input and its high-resolution reference.

The audit of 12 Dec 2026 (NEXT_STEPS.md, E1) found the real multispectral inputs sit about half
an HR pixel off their references. A check in LR pixels had called the offset negligible, so
offsets are measured here at the HR pixel level: the input is bicubic-upscaled to the reference
grid and moved by the (dx, dy) that maximises PSNR against the reference.

    from satsr.align import offset_hr
    dx, dy, gain = offset_hr(lr, hr, scale)    # HR pixels; gain = PSNR recovered (dB)
"""

import cv2
import numpy as np

from .metrics import border_crop, psnr


def moved(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """img with its content moved by (dx, dy) pixels (right, down), bicubic, edges reflected."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, img.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def offset_hr(lr: np.ndarray, hr: np.ndarray, scale: int, reach: float = 2.0) -> tuple[float, float, float]:
    """(dx, dy, dB): the move of the bicubic-upscaled input that best matches the reference.
    Coarse grid at 0.25 px, then 0.05 px around the best."""
    up = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
    b = int(np.ceil(reach)) + scale
    ref = border_crop(hr, b)

    def score(dx, dy):
        return psnr(border_crop(moved(up, dx, dy), b), ref)

    base = score(0.0, 0.0)
    best = (base, 0.0, 0.0)
    for step, span in ((0.25, reach), (0.05, 0.25)):
        cx, cy = best[1], best[2]
        for dy in np.arange(cy - span, cy + span + 1e-9, step):
            for dx in np.arange(cx - span, cx + span + 1e-9, step):
                s = score(float(dx), float(dy))
                if s > best[0]:
                    best = (s, float(dx), float(dy))
    return round(best[1], 3), round(best[2], 3), round(best[0] - base, 3)
