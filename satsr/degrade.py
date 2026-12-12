"""Make LR images from HR tiles, under the operators named in protocol.DEGRADATIONS."""

import math

import cv2
import numpy as np
from PIL import Image

from . import protocol


def sensor_sigma(scale: int) -> float:
    """Gaussian PSF sigma (HR pixels) giving total MTF = MTF_AT_NYQUIST at the LR Nyquist frequency.

    The detector's box integration over an s x s block contributes sinc(1/2) at
    Nyquist; the optics (the Gaussian) supply the rest.
    """
    mtf_box = float(np.sinc(0.5))  # numpy's sinc is sin(pi x) / (pi x)
    mtf_gauss = protocol.MTF_AT_NYQUIST / mtf_box
    f_nyquist = 1.0 / (2.0 * scale)  # cycles per HR pixel
    return math.sqrt(-math.log(mtf_gauss) / (2.0 * math.pi**2 * f_nyquist**2))


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def degrade_sensor(hr: np.ndarray, scale: int) -> np.ndarray:
    sigma = sensor_sigma(scale)
    k = 2 * math.ceil(3 * sigma) + 1
    blurred = cv2.GaussianBlur(
        hr.astype(np.float32), (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    h, w = hr.shape[:2]
    # For an integer factor INTER_AREA is the exact mean over each s x s block.
    lr = cv2.resize(blurred, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    return _to_uint8(lr)


def degrade_bicubic(hr: np.ndarray, scale: int) -> np.ndarray:
    h, w = hr.shape[:2]
    return np.asarray(Image.fromarray(hr).resize((w // scale, h // scale), Image.BICUBIC))


_OPS = {"sensor": degrade_sensor, "bicubic": degrade_bicubic}


def degrade(hr: np.ndarray, scale: int, name: str = protocol.PRIMARY_DEGRADATION) -> np.ndarray:
    """uint8 (H, W, 3) HR tile -> uint8 (H // s, W // s, 3) LR image."""
    if hr.dtype != np.uint8:
        raise TypeError(f"expected uint8, got {hr.dtype}")
    h, w = hr.shape[:2]
    if h % scale or w % scale:
        raise ValueError(f"HR size {w}x{h} is not divisible by {scale}")
    return _OPS[name](hr, scale)
