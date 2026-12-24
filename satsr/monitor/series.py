"""The series of each building (or any point of interest): its departure from its own history, image by image.

A point is read as the mean of the 3 x 3 pixels around it: a house is about one or two pixels, and the sensor's
blur and the leftover shifts spread it over its neighbours. Ten numbers per image and point, in the units of the
area's ordinary variation divided by the point's own restlessness (detect.py), small enough to keep in memory for
tens of thousands of points.
"""

from dataclasses import dataclass

import numpy as np
import torch

from . import detect


@dataclass
class Series:
    dates: np.ndarray           # (date,) of the checked images
    z: np.ndarray               # (date, point, 10): departure; NaN where hidden
    strength: np.ndarray        # (date, point)
    white: np.ndarray           # the area's matrix from reflectance to those units (detect.Normal)
    usual: np.ndarray           # (point,): how restless each point is, 1 = like the area on average

    def lasting(self, k: int = 3) -> np.ndarray:
        """(date, point, 10): the median departure of the next k clear images from each date on."""
        T, N, B = self.z.shape
        out = np.full_like(self.z, np.nan)
        clear = np.isfinite(self.z[..., 0])
        for n in range(N):
            t = np.where(clear[:, n])[0]
            if len(t) < k:
                continue
            v = self.z[t, n]
            med = np.median(np.stack([v[i:len(t) - k + 1 + i] for i in range(k)]), 0)
            out[t[:len(med)], n] = med
        return out


def extract(aligned, ok, dates, row, col, history: np.ndarray, check: np.ndarray, device: str, floor: float = 0.3) -> Series:
    """row, col: fractional pixel positions of the points. history, check: indices of the dates to learn from and
    to look at."""
    H, W = aligned.shape[0], aligned.shape[3]
    X = detect.cycle(detect.years(dates)).to(device)
    normal = detect.Normal.learn(aligned, ok, X, history, device)
    r, c = np.round(row).astype(int), np.round(col).astype(int)
    dr, dc = np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij")
    R, C = np.clip(r[:, None] + dr.ravel(), 0, H - 1), np.clip(c[:, None] + dc.ravel(), 0, W - 1)
    rest = np.zeros((len(r), 2), np.float32)
    total, seen = np.zeros((len(check), len(r), 10), np.float32), np.zeros((len(check), len(r)), np.float32)
    for r0, r1, x, k in detect.strips(aligned, ok, device):
        who, nb = np.where((R >= r0) & (R < r1))
        if not len(who):
            continue
        px = torch.from_numpy((R[who, nb] - r0) * W + C[who, nb]).to(device)
        used, back = torch.unique(px, return_inverse=True)
        d, usual = detect.departures(x[..., used], k[:, used], X, history, normal)
        z = torch.einsum("db,tbn->tnd", normal.white, d[check]) / usual.clamp(min=floor)[None, :, None]
        w = k[check][:, used].float()
        z, w = (z * w[..., None])[:, back], w[:, back]
        at = torch.from_numpy(who).to(device)
        total += torch.zeros(len(check), len(r), 10, device=device).index_add_(1, at, z).cpu().numpy()
        np.add.at(rest, who, np.stack([usual[back].clamp(min=floor).cpu().numpy(), np.ones(len(who), np.float32)], 1))
        seen += torch.zeros(len(check), len(r), device=device).index_add_(1, at, w).cpu().numpy()
    z = np.where(seen[..., None] >= 3, total / np.maximum(seen, 1)[..., None], np.nan)
    return Series(np.array(dates, "datetime64[D]")[check], z, np.sqrt((z ** 2).mean(-1)), normal.white.cpu().numpy(), rest[:, 0] / np.maximum(rest[:, 1], 1))
