"""Which detector finds destroyed buildings at 10 m, how small, how fast, and how often it cries wolf.

    tools/heavy.sh python -m satsr.monitor.bench areas/palisades.json            # choices are made here
    tools/heavy.sh python -m satsr.monitor.bench areas/eaton.json                # looked at once, at the end

Ground truth: every building inspected after the January 2025 Los Angeles fires (truth.py). Scores are AUC: the
chance that a destroyed building gets a higher value than an undamaged one (0.5 = guessing). Intervals come from
resampling 500 m blocks of the city, because neighbouring houses burn, and are imaged, together.
"""

import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .. import protocol
from . import correct, detect, series, signature, truth
from .area import Area
from .stack import BANDS, Stack

NAN = float("nan")
WINDOWS = {"1": 1, "3": 3, "10": 10, "all": None}       # clear images after the event
SIZES = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 300), (300, 500), (500, 1e9)]
NAMES = {"history": "Own history, in units of its usual variation (this project)",
         "history, area's variation": "Own history, in units of the area's variation",
         "history, plain size": "Own history, plain size of the departure",
         "same season": "Median of the period against the same season a year earlier",
         "t-test": "t-test against the year before (as used on radar)",
         "last pair": "Last image before against first image after",
         "NBR": "Drop in the burn index (NBR), same season", "NDVI": "Drop in the vegetation index (NDVI), same season"}


def auc(v: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(v)
    v, y = v[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    return float((rankdata(v)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else NAN


def maps(aligned, ok, dates, event, device, detectors=tuple(NAMES), windows=tuple(WINDOWS), harmonics=1, history=None, quiet=False) -> dict:
    """{(detector, window): map}. history, check: which dates count as before and after."""
    d = np.array(dates, "datetime64[D]")
    ev = np.datetime64(event)
    before = np.where(d < ev)[0] if history is None else history
    after = np.where(d > ev)[0]
    H, W = aligned.shape[0], aligned.shape[3]
    X = detect.cycle(detect.years(dates), harmonics).to(device)
    normal = detect.Normal.learn(aligned, ok, X, before, device)
    haze = common(aligned, ok, X, before, device) if quiet else None
    out = {}
    nd = lambda v, p, q: (v[BANDS.index(p)] - v[BANDS.index(q)]) / (v[BANDS.index(p)] + v[BANDS.index(q)]).clamp(min=0.02)
    for r0, r1, x, c in detect.strips(aligned, ok, device):
        def put(name, win, v):
            out.setdefault((name, win), np.full((H, W), np.nan, np.float32))[r0:r1] = v.reshape(r1 - r0, W).cpu().numpy()
        r, usual = detect.departures(x, c, X, before, normal)
        if haze is not None:
            r = r - haze[:, :, None]
        year = before[d[before] >= ev - 365]
        for win in windows:
            use = after[:WINDOWS[win]]
            m = detect.middle(r[use], c[use])
            if "history" in detectors:
                put("history", win, detect.strength(m, usual, normal))
            if "history, area's variation" in detectors:
                put("history, area's variation", win, detect.strength(m, torch.ones_like(usual), normal))
            if "history, plain size" in detectors:
                put("history, plain size", win, m.square().mean(0).sqrt())
            if {"same season", "NBR", "NDVI"} & set(detectors):
                last = before[(d[before] >= d[use[0]] - 385) & (d[before] <= d[use[-1]] - 345)]
                now, was = detect.middle(x[use], c[use]), detect.middle(x[last], c[last])
                put("same season", win, (now - was).square().mean(0).sqrt())
                put("NBR", win, nd(was, "nir", "swir22") - nd(now, "nir", "swir22"))
                put("NDVI", win, nd(was, "nir", "red") - nd(now, "nir", "red"))
            if "t-test" in detectors:
                a, b = x[year].masked_fill(~c[year][:, None], NAN), x[use].masked_fill(~c[use][:, None], NAN)
                var = (a - a.nanmean(0)).square().nanmean(0)
                se = (var * (1 / c[year].sum(0).clamp(min=1) + 1 / c[use].sum(0).clamp(min=1))).sqrt().clamp(min=1e-3)
                put("t-test", win, ((b.nanmean(0) - a.nanmean(0)).abs() / se).mean(0))
        if "last pair" in detectors and "1" in windows:
            i, j = before[-1], after[0]
            put("last pair", "1", (x[j] - x[i]).square().mean(0).sqrt().masked_fill(~(c[i] & c[j]), NAN))
    return out


def common(aligned, ok, X, before, device) -> torch.Tensor:
    """(date, band): each day's departure shared by the whole area: leftover haze and sun angle."""
    parts = []
    for _, _, x, c in detect.strips(aligned, ok, device, every=4):
        x, c = x[..., ::7], c[..., ::7]
        k, _ = detect.fit(x[before], c[before], X[before])
        parts.append((x - torch.einsum("tp,pbn->tbn", X, k)).masked_fill(~c[:, None], NAN).cpu())
    return torch.nanmedian(torch.cat(parts, 2), 2).values.nan_to_num(0).to(device)


class Buildings:
    """The surveyed buildings of an area that have a footprint and are either destroyed or undamaged."""

    def __init__(self, area: Area):
        t = truth.build(area)
        rr, cc = map(np.array, area.pixels([r["lon"] for r in t], [r["lat"] for r in t]))
        g, m = np.array([r["damage"] for r in t]), np.array([r["area_m2"] for r in t])
        _, _, h, w = area.grid
        use = (rr > 2) & (rr < h - 3) & (cc > 2) & (cc < w - 3) & ((g == 0) | (g == 4)) & (m > 0)
        self.r, self.c, self.gone, self.size = rr[use], cc[use], g[use] == 4, m[use]
        xy = np.stack([self.r, self.c], 1) * 10
        near, _ = cKDTree(xy[self.gone]).query(xy[~self.gone])
        self.beside = np.ones(len(xy), bool)                     # undamaged ones only count if within 40 m of a destroyed one
        self.beside[~self.gone] = near <= 40
        self.block = (self.r // 50).astype(int) * 10000 + (self.c // 50).astype(int)

    def value(self, img: np.ndarray, around: int = 3) -> np.ndarray:
        """The map's mean over the 3 x 3 pixels around each building."""
        w = np.isfinite(img).astype(np.float32)
        img = cv2.blur(np.nan_to_num(img), (around, around)) / np.maximum(cv2.blur(w, (around, around)), 1e-6)
        img[cv2.blur(w, (around, around)) < 0.3] = np.nan
        return img[np.round(self.r).astype(int), np.round(self.c).astype(int)]

    def interval(self, v: np.ndarray, pick=None, rounds: int = 300) -> tuple[float, float]:
        pick = np.ones(len(v), bool) if pick is None else pick
        ids, inv = np.unique(self.block[pick], return_inverse=True)
        idx, rng = np.where(pick)[0], np.random.default_rng(0)
        order = np.argsort(inv)
        parts = np.split(idx[order], np.cumsum(np.bincount(inv))[:-1])
        got = []
        for _ in range(rounds):
            j = np.concatenate([parts[k] for k in rng.integers(0, len(ids), len(ids))])
            got.append(auc(v[j], self.gone[j]))
        return tuple(np.nanpercentile(got, [2.5, 97.5]).round(4).tolist())


def unknown_date(aligned, ok, dates, event, b: Buildings, device, extra: dict[str, np.ndarray]) -> dict:
    """The detector's real job: nobody says when. It learns on the images up to a year before the event, watches
    the year in which nothing happened and the months after the event as one stream, and raises an alarm where three
    clear images in a row agree. The alarm level lets a set share of the buildings through in the quiet year."""
    d, ev = np.array(dates, "datetime64[D]"), np.datetime64(event)
    cut = ev - 365
    s = series.extract(aligned, ok, dates, b.r, b.c, np.where(d < cut)[0], np.where(d >= cut)[0], device)
    L, first = s.lasting(3), int(np.where(s.dates > ev)[0][0])
    quiet = [i for i in range(first) if (s.dates[i] < ev - 60)]              # these look ahead, but not past the event
    rng = np.random.default_rng(0)
    halves = np.isin(b.block, rng.permutation(np.unique(b.block))[:len(np.unique(b.block)) // 2])
    clutter = L[quiet][:, rng.integers(0, len(b.r), 4000)].reshape(-1, 10)
    clutter = clutter[np.isfinite(clutter[:, 0])]
    scores = {"strength of change": np.sqrt((L ** 2).mean(-1))}
    for name, change in extra.items():
        scores[f"signature from {name}"] = L @ signature.direction(change, s.white, clutter)
    for n in (3, 10, 30, 100):                                               # learned on one half of the city, used on the other
        out = np.full(L.shape[:2], np.nan)
        for h in (halves, ~halves):
            pool = np.where(h & b.gone & np.isfinite(L[first][:, 0]))[0]
            pick = rng.choice(pool, n, replace=False)
            out[:, ~h] = L[:, ~h] @ signature.direction(signature.average(L[first][pick], s.white), s.white, clutter)
        scores[f"signature from {n} labelled buildings here"] = out
    res = {}
    away = ~b.gone & ~b.beside
    for name, v in scores.items():
        peak, one, after = np.nanmax(v[quiet], 0), v[first], np.nanmax(v[first:], 0)
        res[name] = dict(auc=auc(one, b.gone), beside=auc(one[b.beside], b.gone[b.beside]), at={})
        for share in (0.05, 0.01):
            t = np.nanquantile(peak, 1 - share)
            hit = v > t
            day = np.where(hit.any(0), hit.argmax(0), -1)
            res[name]["at"][str(share)] = dict(level=float(t), found_first=float((one[b.gone] > t).mean()), found_ever=float((after[b.gone] > t).mean()),
                                               dated=float((np.abs(day[b.gone] - first) <= 2).mean()), undamaged_after=float((after[~b.gone] > t).mean()),
                                               undamaged_away_after=float((after[away] > t).mean()))
    res["signature"] = signature.average(L[first][b.gone], s.white).tolist()
    return res


def best_threshold(v: np.ndarray, y: np.ndarray) -> float:
    """The cut with the highest balanced accuracy."""
    cuts = np.nanpercentile(v, np.arange(1, 100))
    return float(cuts[np.argmax([(v[y] > q).mean() + (v[~y] <= q).mean() for q in cuts])])


def run(area: Area, device: str, signatures: dict[str, np.ndarray]) -> dict:
    s = Stack.open(area)
    aligned, ok = correct.align(s)
    b = Buildings(area)
    d = np.array(s.dates, "datetime64[D]")
    after = d[d > np.datetime64(area.event)]
    res = dict(area=area.name, event=area.event, images_before=int((d < np.datetime64(area.event)).sum()), images_after=len(after),
               first_after=str(after[0]), destroyed=int(b.gone.sum()), undamaged=int((~b.gone).sum()),
               undamaged_beside=int((b.beside & ~b.gone).sum()), detectors={}, sizes=[], ablation={})
    got = maps(aligned, ok, s.dates, area.event, device)
    for (name, win), img in got.items():
        v = b.value(img)
        lo, hi = b.interval(v)
        res["detectors"].setdefault(name, {})[win] = dict(auc=auc(v, b.gone), low=lo, high=hi, beside=auc(v[b.beside], b.gone[b.beside]),
                                                          beside_ci=b.interval(v, b.beside))
    for win in ("1", "all"):
        v = b.value(got[("history", win)])
        for lo, hi in SIZES:
            p = b.beside & (b.size >= lo) & (b.size < hi)
            res["sizes"].append(dict(images=win, m2=[lo, hi], destroyed=int(b.gone[p].sum()), undamaged=int((~b.gone[p]).sum()),
                                     auc=auc(v[p], b.gone[p]), ci=b.interval(v, p)))
        res.setdefault("threshold", {})[win] = best_threshold(v, b.gone)
    res["unknown_date"] = unknown_date(aligned, ok, s.dates, area.event, b, device, signatures)
    base = dict(detectors=("history",), windows=("1", "all"))
    trials = {"two yearly waves": dict(harmonics=2), "no yearly cycle": dict(harmonics=0), "day's common haze removed": dict(quiet=True),
              "one year of history": dict(history=np.where((d < np.datetime64(area.event)) & (d > np.datetime64(area.event) - 365))[0])}
    for name, kw in trials.items():
        res["ablation"][name] = {w: auc(b.value(m), b.gone) for (_, w), m in maps(aligned, ok, s.dates, area.event, device, **base, **kw).items()}
    for n in (1, 5):
        res["ablation"][f"read over {n} x {n} pixels"] = {w: auc(b.value(got[("history", w)], n), b.gone) for w in ("1", "all")}
    return res


def table(res: dict) -> str:
    L = [f"## {res['area']}: {res['destroyed']:,} destroyed and {res['undamaged']:,} undamaged buildings, {res['images_before']} images before, {res['images_after']} after (first {res['first_after']})", "",
         "| Detector | 1 image after | 3 images | 10 images | all | 1 image, only undamaged houses within 40 m of a destroyed one |", "|:---|---:|---:|---:|---:|---:|"]
    for k, v in res["detectors"].items():
        f = lambda w: f"{v[w]['auc']:.3f} [{v[w]['low']:.3f}, {v[w]['high']:.3f}]" if w in v else "-"
        L.append(f"| {NAMES[k]} | {f('1')} | {f('3')} | {f('10')} | {f('all')} | {v['1']['beside']:.3f} [{v['1']['beside_ci'][0]:.3f}, {v['1']['beside_ci'][1]:.3f}] |")
    L += ["", "| Building size | Destroyed / undamaged beside | 1 image after | all images |", "|:---|---:|---:|---:|"]
    for a, z in zip([r for r in res["sizes"] if r["images"] == "1"], [r for r in res["sizes"] if r["images"] == "all"]):
        lo, hi = a["m2"]
        L.append(f"| {lo:.0f} to {hi:.0f} m² | {a['destroyed']} / {a['undamaged']} | {a['auc']:.3f} [{a['ci'][0]:.3f}, {a['ci'][1]:.3f}] | {z['auc']:.3f} [{z['ci'][0]:.3f}, {z['ci'][1]:.3f}] |".replace("to 1000000000 m²", "m² and more"))
    L += ["", "| Variant of this project's detector | 1 image after | all images |", "|:---|---:|---:|",
          "| as used | {:.3f} | {:.3f} |".format(*(res["detectors"]["history"][w]["auc"] for w in ("1", "all")))]
    L += [f"| {k} | {v['1']:.3f} | {v['all']:.3f} |" for k, v in res["ablation"].items()]
    L += ["", "Date not given; three clear images must agree; alarm level set in the quiet year before:", "",
          "| Looking for | Quiet buildings alarmed per year | Destroyed: found at the first image | found within the series | alarm starts within 2 images of the event | Undamaged, over 40 m from a destroyed one: alarmed afterwards |", "|:---|---:|---:|---:|---:|---:|"]
    for k, v in res["unknown_date"].items():
        if k != "signature":
            L += [f"| {k} | {float(q):.0%} | {w['found_first']:.1%} | {w['found_ever']:.1%} | {w['dated']:.1%} | {w['undamaged_away_after']:.1%} |" for q, w in v["at"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-signature", action="store_true", help="keep the destroyed buildings' signature for use on other areas")
    a = ap.parse_args()
    folder = Path(__file__).parent / "signatures"
    area = Area.load(a.area)
    known = {f.stem.replace("_", " "): signature.load(f) for f in sorted(folder.glob("*.json")) if area.name not in f.stem}
    res = run(area, a.device, known)
    if a.save_signature:
        signature.save(folder / f"destroyed_buildings_{area.name}.json", np.array(res["unknown_date"]["signature"]),
                       f"{res['destroyed']} buildings destroyed by the {area.name.title()} fire, first clear images after {area.event}, read over 30 m", "buildings",
                       f"a house lost to fire (learned in {area.name.title()})")
    out = protocol.RESULTS_DIR / f"monitor_{res['area']}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    out.with_suffix(".md").write_text(table(res))
    print(table(res))
