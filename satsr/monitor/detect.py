"""Per-pixel change against the pixel's own history.

Two images differ for many reasons that are not change: season, sun height, haze, soil moisture. So a pixel is
not compared with another date but with what its own past says it should look like on that day of the year:

1. History. A yearly cycle (a mean and one yearly wave) is fitted to each band over the clear dates before the
   checking period, twice, the second time giving less weight to dates that did not fit (missed clouds).
2. Departure. For each date, observed minus expected, in all ten bands.
3. Strength. Bands move together (haze lifts all of them), so the departure is measured in the directions and
   units of the area's ordinary day-to-day variation, and divided by how restless this pixel is. The result
   reads as "how many times its usual variation".

Arrays are torch tensors in the order (date, band, pixel), in reflectance; everything runs on GPU or CPU.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

BLOCK = 32              # rows of the area handled at once


def years(dates) -> np.ndarray:
    return np.array([(d.toordinal() - 730120) / 365.2425 for d in dates])          # from 1 January 2000


def cycle(t: np.ndarray, harmonics: int = 1) -> torch.Tensor:
    """(date, 1 + 2 * harmonics): a constant and the yearly sines and cosines."""
    return torch.tensor(np.stack([np.ones_like(t)] + [f(2 * np.pi * k * t) for k in range(1, harmonics + 1) for f in (np.cos, np.sin)], 1),
                        dtype=torch.float32)


def strips(aligned, ok, device, every: int = 1, edge: int = 0):
    """The aligned series (correct.align) strip by strip: (first row, last row, x, clear). edge: extra rows on
    both sides, where there are any, for work that needs neighbours."""
    for first in range(0, len(aligned), BLOCK * every):
        r0, r1 = max(first - edge, 0), min(first + BLOCK + edge, len(aligned))
        x = torch.from_numpy(np.ascontiguousarray(aligned[r0:r1]).astype(np.int32)).to(device).permute(1, 2, 0, 3).flatten(2).float() / 1e4
        yield r0, r1, x, torch.from_numpy(np.array(ok[r0:r1])).to(device).permute(1, 0, 2).flatten(1)


def nanmedian(v: torch.Tensor) -> torch.Tensor:
    return torch.nanmedian(v, 0).values


def middle(r: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """Median over the clear dates; NaN where there are none."""
    return nanmedian(r.masked_fill(~ok[:, None], float("nan")))


def fit(x: torch.Tensor, ok: torch.Tensor, X: torch.Tensor, rounds: int = 2, ridge: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """The yearly cycle of every pixel and band: coefficients (term, band, pixel) and each date's weight. The
    small ridge keeps the harmonics at rest where a season has hardly any clear dates."""
    P, w = X.shape[1], ok.float()
    keep = torch.diag(torch.tensor([1e-6] + [ridge] * (P - 1), device=x.device))
    for n in range(rounds):
        A = torch.einsum("tp,tq,tn->npq", X, X, w) + keep
        c = torch.linalg.solve(A, torch.einsum("tp,tbn->npb", X, x * w[:, None])).permute(1, 2, 0)
        if n + 1 < rounds:
            size = (x - torch.einsum("tp,pbn->tbn", X, c)).square().mean(1).sqrt()
            usual = nanmedian(size.masked_fill(~ok, float("nan"))).nan_to_num(1.0)
            w = w / (1 + (size / (3 * usual).clamp(min=1e-4)) ** 4)
    return c, w


@dataclass
class Normal:
    """What ordinary variation looks like in an area: the matrix that turns a departure in the ten bands into
    independent, equally sized numbers."""
    white: torch.Tensor

    @classmethod
    def learn(cls, aligned, ok, X: torch.Tensor, history: np.ndarray, device="cpu") -> "Normal":
        cov, n = 0, 0
        for _, _, x, c in strips(aligned, ok, device, every=4):
            x, c = x[history][..., ::7], c[history][..., ::7]
            k, w = fit(x, c, X[history])
            r = (x - torch.einsum("tp,pbn->tbn", X[history], k)) * w.sqrt()[:, None]
            cov, n = cov + torch.einsum("tbn,tdn->bd", r, r).double(), n + w.sum().double()
        val, vec = torch.linalg.eigh(cov / n)
        return cls((vec / val.clamp(min=val.max() * 1e-5).sqrt()).T.float())


def departures(x, ok, X, history: np.ndarray, normal: Normal) -> tuple[torch.Tensor, torch.Tensor]:
    """Observed minus expected for every date, and each pixel's usual variation: the size of its history's own
    departures in the units of `normal` (1 = as restless as the area on average)."""
    c, w = fit(x[history], ok[history], X[history])
    r = x - torch.einsum("tp,pbn->tbn", X, c)
    z = torch.einsum("db,tbn->tdn", normal.white, r[history]).square().mean(1)
    return r, ((w * z).sum(0) / (w.sum(0) - X.shape[1]).clamp(min=1)).sqrt()


def strength(departure: torch.Tensor, usual: torch.Tensor, normal: Normal, floor: float = 0.3) -> torch.Tensor:
    """How many times its usual variation a pixel has moved. departure (band, pixel)."""
    return (normal.white @ departure).square().mean(0).sqrt() / usual.clamp(min=floor)


LIKENESS = 0.5              # least likeness to a signature (signature.matcher); 95% of the houses the Palisades fire destroyed pass


def runs(z: torch.Tensor, ok: torch.Tensor, k: int = 3, match: torch.Tensor | None = None, every: torch.Tensor | None = None) -> torch.Tensor:
    """(date, pixel): the size of the change that starts at each date, from the median, band by band, of the next
    k clear images (a missed cloud is outvoted). z (date, band, pixel). Where fewer than k are left: NaN. With match (band,), how far the change
    goes in that direction instead of its size (see signature.py); with every (band, band) too, 0 where it is not like
    the signature."""
    T, B, N = z.shape
    clear = ok.int().cumsum(0)                                           # clear images up to and including each date
    order = (~ok).int().argsort(dim=0, stable=True)                      # clear dates first, in time order
    out = torch.full((T, N), float("nan"), device=z.device)
    for t in range(T):
        at = clear[t] - ok[t].int() + torch.arange(k, device=z.device)[:, None]            # (k, pixel): places among the clear ones
        day = order.gather(0, at.clamp(max=T - 1).long())
        got = z.gather(0, day[:, None].expand(k, B, N)).median(0).values
        v = got.square().mean(0).sqrt() if match is None else match @ got
        if every is not None:
            v = v * (v >= LIKENESS * (got * (every @ got)).sum(0).clamp(min=0).sqrt())
        out[t] = v.masked_fill(at[-1] >= clear[-1], float("nan"))
    return out


def watch(r: torch.Tensor, ok: torch.Tensor, usual: torch.Tensor, normal: Normal, k: int = 3, floor: float = 0.3):
    """Look for a lasting change at an unknown date. r: departures over the period to check.
    Returns, per date and pixel, how strong the change starting there is: the strength of the median departure of
    the next k clear images. A change is confirmed where that passes the alarm level (see `quiet_level`)."""
    z = torch.einsum("db,tbn->tdn", normal.white, r) / usual.clamp(min=floor)
    return runs(z, ok, k)


def first_alarm(level: torch.Tensor, ok: torch.Tensor, alarm: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(index of the first image at which the alarm is raised, index of the last clear image before it); -1 = none.
    Two of three images are enough for an alarm, so it can start one image early: dated() finds the change itself."""
    T = len(level)
    hit = (level > alarm) & ok
    day = torch.where(hit.any(0), hit.int().argmax(0), -1)
    t = torch.arange(T, device=level.device)[:, None]
    before = torch.where(ok & (t < day[None]), t, -1).amax(0)
    return day, before


def dated(z: torch.Tensor, ok: torch.Tensor, start: torch.Tensor, k: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """(index of the first image that shows the change, index of the last clear image before it); -1 = none. The
    change happened between the two. start: where the alarm was raised (first_alarm). Of the k clear images that
    raised it, the first that goes at least half of the way to their median is the first to show the change."""
    T, B, N = z.shape
    at = start.clamp(min=0)[None]
    order = (~ok).int().argsort(dim=0, stable=True)                      # clear dates first, in time order
    earlier = (ok.int().cumsum(0).gather(0, at) - ok.gather(0, at).int())[0]
    day = order.gather(0, (earlier + torch.arange(k, device=z.device)[:, None]).clamp(max=T - 1).long())
    got = z.gather(0, day[:, None].expand(k, B, N))
    m = got.median(0).values
    shows = (got * m).sum(1) >= 0.5 * m.square().sum(0)
    first = torch.where(start >= 0, day.gather(0, shows.int().argmax(0)[None])[0], -1)
    t = torch.arange(T, device=z.device)[:, None]
    return first, torch.where(ok & (t < first[None]), t, -1).amax(0)


def smooth(z: torch.Tensor, ok: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean over the clear ones of each 3 x 3 pixels, for a whole strip: z (date, band, pixel). A house is one or two
    pixels, and the sensor's blur spreads it over its neighbours; on the test fires this finds more than single pixels."""
    T, B, N = z.shape
    box = lambda v: torch.nn.functional.avg_pool2d(torch.nn.functional.pad(v, (1, 1, 1, 1), mode="replicate"), 3, 1)
    w = ok.view(T, 1, -1, width).float()
    share = box(w)
    out = box(z.view(T, B, -1, width) * w) / share.clamp(min=1e-6)
    return out.view(T, B, N), (share.view(T, N) >= 0.33)


def land(expected: torch.Tensor) -> torch.Tensor:
    """False on open water, whose glint and waves look like change. expected: the history's median (band, pixel)."""
    return (expected[1] - expected[3]) / (expected[1] + expected[3]).clamp(min=0.01) < 0.1
