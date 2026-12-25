"""Score a finished run of the pipeline against the United Nations' damage points for Gaza (UNOSAT), where analysts marked
damaged buildings on very sharp images, again and again on up to 14 dates.

    ogr2ogr -f CSV points.csv <the geodatabase> Damage_Sites_GazaStrip_20251011 -lco GEOMETRY=AS_XY
    python -m satsr.monitor areas/khan_younis.json && python -m satsr.monitor.conflict areas/khan_younis.json points.csv

Two questions: was the change found, and was it dated right? The analysts' dates are intervals too: a building was
destroyed after the last assessment that did not show it as destroyed and before the first that did. Our dates agree
with theirs when the two intervals meet. How often they would meet by chance is measured by giving every building
another building's dates.

There is hardly any quiet ground in Gaza to count false alarms on (open land filled with tents, fields were cleared),
so this measures finding and dating, not false alarms; those were measured on the two fires.
"""

import argparse
import csv
import datetime as dt
import json
from collections import Counter

import cv2
import numpy as np
import rasterio

from .. import protocol
from . import truth
from .area import Area
from .bench import auc

CLASSES = {1: "Destroyed", 2: "Severely damaged", 3: "Moderately damaged", 4: "Possibly damaged"}
DAY0 = np.datetime64("2000-01-01")


def points(path, area: Area) -> dict[str, np.ndarray]:
    """Row, column, final class, and for destroyed buildings the interval (after, by) in days since 2000."""
    rows = list(csv.DictReader(open(path)))
    r, c = map(np.array, area.pixels([float(x["X"]) for x in rows], [float(x["Y"]) for x in rows]))
    _, _, h, w = area.grid
    inside = (r > 1) & (r < h - 2) & (c > 1) & (c < w - 2)
    rows, r, c = [x for x, i in zip(rows, inside) if i], r[inside], c[inside]
    names = [k for k in rows[0] if k.startswith("SensorDate")] if rows else []
    seen = [[x[k][:10].replace("/", "-") for x in rows] for k in names]
    usual = [Counter(filter(None, s)).most_common(1)[0][0] if any(s) else None for s in seen]          # when this area was assessed
    kind, after, by = np.zeros(len(rows), int), np.zeros(len(rows)), np.zeros(len(rows))
    days = lambda s: int((np.datetime64(s) - DAY0).astype(int))
    for i, x in enumerate(rows):
        found = [(j, x[k.replace("SensorDate", "Main_Damage_Site_Class")]) for j, k in enumerate(names) if x[k]]
        kind[i] = int(found[-1][1] or 0) if found else 0
        first = next((j for j, v in found if v == "1"), None)
        if first is not None:
            by[i] = days(seen[first][i])
            earlier = [seen[j][i] or usual[j] for j in range(first) if seen[j][i] or usual[j]]
            after[i] = max((days(e) for e in earlier if days(e) < by[i]), default=0)
    return dict(r=r, c=c, kind=kind, after=after, by=by)


def undamaged(area: Area, p: dict, start: str) -> tuple[np.ndarray, np.ndarray]:
    """Centres of the mapped buildings without a damage point within 40 m."""
    near = np.zeros(area.grid[2:], bool)
    near[np.round(p["r"]).astype(int), np.round(p["c"]).astype(int)] = True
    near = cv2.dilate(near.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    r, c = np.array([f.mean(0) for f in truth.footprints(area, start)]).reshape(-1, 2).T
    h, w = near.shape
    ok = (r > 1) & (r < h - 2) & (c > 1) & (c < w - 2)
    r, c = np.round(r[ok]).astype(int), np.round(c[ok]).astype(int)
    return r[~near[r, c]], c[~near[r, c]]


class Buildings:
    """The mapped buildings of an area, each with what the analysts saw there, so that damaged and intact ones are measured
    the same way: over their own outline. (Comparing the analysts' points with the centres of intact buildings does not do
    that: the point of a damaged building often lies beside its roof, and 44% of the destroyed ones are not on the map at
    all.) kind: 1 to 4 as in CLASSES, 0 for no damage point within 40 m, -1 for a point near but not inside."""
    K = 5                                                   # cells of 2 m

    def __init__(self, area: Area, p: dict, start: str):
        k = self.K
        self.ids, size = truth.draw(area, start, k)
        n = len(size)
        y, x = (np.clip(np.round((p[c] + 0.5) * k - 0.5).astype(int), 0, self.ids.shape[j] - 1) for j, c in enumerate("rc"))
        marked = (p["kind"] >= 1) & (p["kind"] <= 4)
        far = np.ones(self.ids.shape, np.uint8)
        far[y[marked], x[marked]] = 0
        far = cv2.distanceTransform(far, cv2.DIST_L2, 5) > 4 * k                                    # over 40 m
        cells = np.bincount(self.ids.ravel(), minlength=n)
        self.kind = np.where(np.bincount(self.ids.ravel(), far.ravel(), minlength=n) == cells, 0, -1)
        self.by = np.zeros(n)
        for i in np.flatnonzero(marked)[np.argsort(-p["kind"][marked], kind="stable")]:          # the worst mark counts
            b = self.ids[y[i], x[i]]
            if b:
                self.kind[b], self.by[b] = p["kind"][i], p["by"][i]
        self.kind[0], self.kind[cells == 0], self.size, self.cells = -1, -1, size, np.maximum(cells, 1)
        rows, cols = np.mgrid[:self.ids.shape[0], :self.ids.shape[1]].astype(np.float32)
        self.at = np.stack([np.bincount(self.ids.ravel(), v.ravel(), minlength=n) / self.cells / k for v in (rows, cols)], 1)

    def mean(self, m: np.ndarray) -> np.ndarray:
        """The mean of a map over every building's outline."""
        big = np.repeat(np.repeat(np.nan_to_num(m.astype(np.float32)), self.K, 0), self.K, 1)
        return np.bincount(self.ids.ravel(), big.ravel(), minlength=len(self.kind)) / self.cells


def score(p: dict, change: dict[str, np.ndarray], calm: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    r, c = np.round(p["r"]).astype(int), np.round(p["c"]).astype(int)
    first, before, size, state = (change[k][r, c] for k in ("first", "before", "strength", "state"))
    share = lambda v: round(float(v.mean()), 4)
    out = dict(classes={CLASSES[k]: dict(points=int((p["kind"] == k).sum()), found=share(first[p["kind"] == k] > 0), still_changed=share(np.isin(state[p["kind"] == k], (1, 3))))
                        for k in CLASSES if (p["kind"] == k).any()})
    use = (p["by"] > 0) & (first > 0)
    a, b, f, l = p["after"][use], p["by"][use], first[use], before[use]
    if use.any():
        between = lambda f, l: np.where(f <= a, f - a, np.where(l >= b, l - b, 0))          # days between the two intervals, 0 where they meet
        gap, mix = between(f, l), np.random.default_rng(0).permutation(len(f))
        out["dates"] = dict(buildings=int(use.sum()), agree=round(float((gap == 0).mean()), 4), agree_by_chance=round(float((between(f[mix], l[mix]) == 0).mean()), 4), too_early=round(float((gap < 0).mean()), 4), too_late=round(float((gap > 0).mean()), 4),
                            within_30_days=round(float((abs(gap) <= 30).mean()), 4), analysts_interval_days=int(np.median((b - a)[a > 0])) if (a > 0).any() else None, our_interval_days=int(np.median((f - l)[l > 0])) if (l > 0).any() else None)
    if calm is not None and len(calm[0]):
        out["undamaged"] = dict(buildings=len(calm[0]), alarmed=round(float((change["first"][calm] > 0).mean()), 4))
        gone = p["kind"] == 1
        out["auc"] = round(auc(np.r_[size[gone], change["strength"][calm]], np.r_[np.ones(gone.sum(), bool), np.zeros(len(calm[0]), bool)]), 4)
    return out


def layers(path) -> dict[str, np.ndarray]:
    with rasterio.open(path) as src:
        find = lambda s: src.read(next(i for i, d in enumerate(src.descriptions, 1) if d.startswith(s)))
        return dict(strength=find("strength"), first=find("days since 2000-01-01 when"), before=find("days since 2000-01-01 of"), state=find("state:"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("points")
    a = ap.parse_args()
    area = Area.load(a.area)
    p = points(a.points, area)
    start = str(area.check_from([dt.date.fromisoformat(area.start)]))
    res = dict(area=area.name, **score(p, layers(area.dir / "out" / "change.tif"), undamaged(area, p, start)))
    out = protocol.RESULTS_DIR / f"monitor_conflict_{area.name}.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
