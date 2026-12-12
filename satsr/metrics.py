"""Image-quality metrics, as defined in protocol.METRICS."""

import math

import numpy as np
from skimage.metrics import structural_similarity

from . import protocol
from .degrade import degrade


def border_crop(img: np.ndarray, b: int) -> np.ndarray:
    return img[b:-b, b:-b] if b > 0 else img


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(
        structural_similarity(
            a, b, channel_axis=2, gaussian_weights=True, sigma=1.5,
            use_sample_covariance=False, data_range=255,
        )
    )


def ergas(sr: np.ndarray, hr: np.ndarray, scale: int) -> float:
    sr = sr.astype(np.float64)
    hr = hr.astype(np.float64)
    terms = []
    for band in range(hr.shape[2]):
        rmse = math.sqrt(np.mean((sr[..., band] - hr[..., band]) ** 2))
        mean = hr[..., band].mean()
        terms.append((rmse / mean) ** 2 if mean > 0 else 0.0)
    return 100.0 / scale * math.sqrt(float(np.mean(terms)))


def sam(sr: np.ndarray, hr: np.ndarray) -> float:
    a = sr.reshape(-1, sr.shape[2]).astype(np.float64)
    b = hr.reshape(-1, hr.shape[2]).astype(np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    valid = (na > 0) & (nb > 0)
    cos = np.sum(a[valid] * b[valid], axis=1) / (na[valid] * nb[valid])
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).mean())


class Lpips:
    """LPIPS (AlexNet, v0.1), built on first use so importing this module stays cheap."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._net = None

    def __call__(self, sr: np.ndarray, hr: np.ndarray) -> float:
        import torch

        if self._net is None:
            import lpips

            self._net = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(self.device).eval()

        def to_t(x):
            t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float()
            return (t / 127.5 - 1.0).to(self.device)

        with torch.inference_mode():
            return float(self._net(to_t(sr), to_t(hr)).item())


def evaluate(sr: np.ndarray, hr: np.ndarray, lr: np.ndarray, scale: int, degradation: str,
             lpips_fn: Lpips | None = None) -> dict:
    """All protocol metrics for one tile. sr and hr are full-size uint8 (sH, sW, 3)."""
    if sr.shape != hr.shape:
        raise ValueError(f"SR {sr.shape} and HR {hr.shape} differ")
    s, h = border_crop(sr, scale), border_crop(hr, scale)
    model = protocol.DEGRADATIONS.get(degradation, {}).get("consistency_model", degradation)
    out = {
        "psnr": psnr(s, h),
        "ssim": ssim(s, h),
        "ergas": ergas(s, h, scale),
        "sam": sam(s, h),
        # 1 LR pixel of border: the re-degraded SR and the LR share the same
        # reflect padding, but the SR's own border is the least reliable part.
        "lr_psnr": psnr(border_crop(degrade(sr, scale, model), 1), border_crop(lr, 1)),
    }
    if lpips_fn is not None:
        out["lpips"] = lpips_fn(s, h)
    return out


METRIC_KEYS = ("psnr", "ssim", "lpips", "ergas", "sam", "lr_psnr")
HIGHER_IS_BETTER = {"psnr": True, "ssim": True, "lpips": False, "ergas": False, "sam": False, "lr_psnr": True}
assert set(METRIC_KEYS) <= set(protocol.METRICS)
