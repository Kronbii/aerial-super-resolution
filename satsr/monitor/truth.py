"""Surveyed buildings to test the detectors against: the January 2025 Los Angeles fires.

    python -m satsr.monitor.truth areas/palisades.json areas/eaton.json

After a fire, CAL FIRE inspectors visit every structure in the burned area and record its damage, including
"No Damage" (the public DINS records). That gives thousands of destroyed and undamaged houses side by side,
with a known date. Footprints come from OpenStreetMap, whose Los Angeles buildings are the county's own
survey; they give each building its size, which is what decides whether a 10 m pixel can see it.
"""

import argparse
import csv
import json
import time

import cv2
import numpy as np
import requests

from .area import Area

DINS = "https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/POSTFIRE_MASTER_DATA_SHARE/FeatureServer/0/query"
OVERPASS = "https://overpass-api.de/api/interpreter"
FIELDS = ("lon", "lat", "damage", "kind", "area_m2")
GRADES = {"No Damage": 0, "Affected (>0-10%)": 1, "Minor (10-25%)": 2, "Major (25-50%)": 3, "Destroyed (>50%)": 4}


def surveyed(area: Area) -> list[dict]:
    w, s, e, n = area.box
    where = f"LATITUDE>{s} AND LATITUDE<{n} AND LONGITUDE>{w} AND LONGITUDE<{e} AND INCIDENTSTARTDATE >= DATE '{area.event[:4]}-01-01' AND INCIDENTSTARTDATE < DATE '{area.event[:4]}-02-01'"
    rows, seen = [], 0
    while True:
        r = requests.get(DINS, timeout=60, params=dict(
            where=where, outFields="DAMAGE,STRUCTURECATEGORY,LATITUDE,LONGITUDE", f="json", returnGeometry="false",
            orderByFields="OBJECTID", resultOffset=seen, resultRecordCount=2000)).json()
        if "error" in r:
            raise RuntimeError(r["error"])
        got = [f["attributes"] for f in r["features"]]
        rows += [dict(lon=a["LONGITUDE"], lat=a["LATITUDE"], damage=GRADES[a["DAMAGE"]], kind=a["STRUCTURECATEGORY"])
                 for a in got if a["DAMAGE"] in GRADES]
        seen += len(got)
        if len(got) < 2000:
            return rows


def footprints(area: Area, date: str) -> list[np.ndarray]:
    """Building outlines as (row, column) polygons on the area's grid, from the map as it stood on a date:
    destroyed buildings have been deleted from today's map. Kept in the area's folder, so they are fetched once.
    With area.buildings == "microsoft": Microsoft's footprints instead, which have no date."""
    kept = area.dir / (f"footprints_{date}.json" if area.buildings == "osm" else f"footprints_{area.buildings}.json")
    if not kept.exists() and area.buildings == "microsoft":
        from .. import buildings
        w, s, e, n = area.box
        ways = []
        for qk in sorted({buildings.quadkey(lon, lat) for lon in np.linspace(w, e, 4) for lat in np.linspace(s, n, 4)}):
            mid, rings = buildings.polygons(qk)
            ways += [np.round(rings[i], 7).tolist() for i in np.where((mid[:, 0] > w) & (mid[:, 0] < e) & (mid[:, 1] > s) & (mid[:, 1] < n))[0] if len(rings[i]) >= 4]
        area.dir.mkdir(parents=True, exist_ok=True)
        part = kept.with_name(kept.name + ".part")
        part.write_text(json.dumps(ways))
        part.replace(kept)
    if not kept.exists():
        w, s, e, n = area.box
        q = f'[out:json][timeout:120][date:"{date}T00:00:00Z"];way["building"]({s},{w},{n},{e});out geom qt;'
        for attempt in range(4):
            r = requests.post(OVERPASS, data={"data": q}, timeout=180, headers={"User-Agent": "satsr-monitor"})
            if r.ok:
                break
            time.sleep(15 * (attempt + 1))
        r.raise_for_status()
        ways = [[[round(p["lon"], 7), round(p["lat"], 7)] for p in el["geometry"]] for el in r.json()["elements"] if len(el.get("geometry") or []) >= 4]
        area.dir.mkdir(parents=True, exist_ok=True)
        part = kept.with_name(kept.name + ".part")
        part.write_text(json.dumps(ways))
        part.replace(kept)
    out = []
    for g in json.loads(kept.read_text()):
        rr, cc = area.pixels([p[0] for p in g], [p[1] for p in g])
        out.append(np.array([rr, cc], np.float32).T)
    return out


def draw(area: Area, date: str, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Footprints drawn on a grid k times finer than the pixels: (number of the building or 0, size of each in m2).
    Also stores how much of each 10 m pixel is roofed (buildings.npy, 0 to 255)."""
    polys, (_, _, h, w) = footprints(area, date), area.grid
    ids, size = np.zeros((h * k, w * k), np.int32), np.zeros(len(polys) + 1)
    for i, p in enumerate(polys, 1):
        xy = (p[:, ::-1] + 0.5) * k - 0.5
        size[i] = abs(cv2.contourArea(xy.astype(np.float32))) * (10 / k) ** 2
        cv2.fillPoly(ids, [np.round(xy * 16).astype(np.int32)], i, shift=4)
    np.save(area.dir / "buildings.npy", (cv2.resize((ids > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8))
    return ids, size


def building_share(area: Area, date: str) -> np.ndarray | None:
    """How much of each pixel was roofed on a date, 0 to 255; None if the map server does not answer."""
    if not (area.dir / "buildings.npy").exists():
        try:
            draw(area, date)
        except requests.RequestException as e:
            print(f"no building footprints ({type(e).__name__}); patches are listed without them")
            return None
    return np.load(area.dir / "buildings.npy")


def roofed(share: np.ndarray | None) -> np.ndarray | None:
    """The pixels of which at least a quarter was roof."""
    return None if share is None else share >= 64


def build(area: Area) -> list[dict]:
    """The surveyed buildings, each with the footprint it stands on (or within 5 m of) and that footprint's size."""
    path = area.dir / "truth.csv"
    if path.exists():
        with open(path) as f:
            return [{k: (v if k == "kind" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
    area.dir.mkdir(parents=True, exist_ok=True)
    rows, k = surveyed(area), 5
    ids, size = draw(area, area.event, k)
    rr, cc = area.pixels([r["lon"] for r in rows], [r["lat"] for r in rows])
    out = []
    for r, y, x in zip(rows, rr, cc):
        i, j = int(round((y + 0.5) * k - 0.5)), int(round((x + 0.5) * k - 0.5))
        win = ids[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3]
        if win.size == 0 or not (0 <= i < ids.shape[0] and 0 <= j < ids.shape[1]):
            continue
        hit = ids[i, j] or (np.bincount(win[win > 0]).argmax() if (win > 0).any() else 0)
        out.append(dict(r, area_m2=round(float(size[hit]), 1)))
    part = path.with_name("truth.csv.part")
    with open(part, "w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(out)
    part.replace(path)
    return build(area)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area", nargs="+")
    for a in ap.parse_args().area:
        t = build(Area.load(a))
        d, m = np.array([r["damage"] for r in t]), np.array([r["area_m2"] for r in t])
        print(a, len(t), "buildings; by grade", np.bincount(d.astype(int), minlength=5), f"; {np.mean(m > 0):.0%} with a footprint; "
              f"size of destroyed ones, quartiles {np.percentile(m[(d == 4) & (m > 0)], [25, 50, 75]).round()} m2")
