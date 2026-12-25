"""Monitor one area from end to end: images in, a dated change map and a report out.

    tools/heavy.sh python -m satsr.monitor areas/eaton.json

1. Get every usable Sentinel-2 image of the area (stack.py) and undo the shifts between them (correct.py).
2. Learn each pixel's normal year from the images before the checking period.
3. Look for anything stronger than LEVEL, in units of each pixel's own ordinary variation, which is what makes one
   level fit different areas. Where the history is long enough, its last year is watched as if it were new, and the
   share of land that would have raised an alarm is reported, so that you can see whether the level suits the area.
4. Watch the checking period. A change counts when the next three clear images agree on it (detect.watch), and is
   then followed to the end: still there in the latest images, or passed (a wet winter passes, a lost roof does not).
   A pixel whose change has passed is watched again, so every pixel is reported with its latest change.
5. Name the change from how the colours moved, join neighbouring pixels into patches, and list them with the last
   image before and the first image after. With a signature (signature.py), a second, stricter alarm marks
   the changes that resemble it.
6. Follow every point of interest, and write change.tif, patches.geojson, pois.csv and report.html.

Super-resolution comes last, to look at the changes found, not before the detection (results/monitor_sr_*.md).
"""

import argparse
import csv
import datetime as dt
import json
import resource
import warnings
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from rasterio.warp import transform

from . import correct, detect, report, series, signature, truth
from .area import Area
from .stack import BANDS, build

KINDS = ["none", "vegetation lost", "vegetation gained", "burned", "surface brighter", "surface darker", "other change"]
MIN_PATCH = 3               # pixels (300 m2)
SOON = 5                    # a change is named from the first clear images that show it: later it may have passed
# Chosen on the Palisades area (scripts/audit/alarm_streams.py), where in the quiet year before the fire 5% of the land
# passed the first and under 2% of the roofs the second. alarmtest.py shows what they do on another area.
LEVEL, MATCH = 2.2, 6.0
HISTORY = 1.25              # years: with less, part of the seasonal cycle is guesswork and quiet land alarms


def kind(expected: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """What sort of change, from simple rules on well-known indices (band, pixel). Only the burn rule has been
    checked against ground truth here. A brighter surface can be cleared land, rubble, a new roof or plastic
    sheeting: Sentinel-2's ten bands do not separate those without local examples."""
    i = {b: BANDS.index(b) for b in BANDS}
    nd = lambda v, a, b: (v[i[a]] - v[i[b]]) / (v[i[a]] + v[i[b]]).clamp(min=0.02)
    green0, green1 = nd(expected, "nir", "red"), nd(seen, "nir", "red")
    burn = nd(expected, "nir", "swir22") - nd(seen, "nir", "swir22")
    light = seen[:3].mean(0) - expected[:3].mean(0)
    k = torch.full(green0.shape, 6, device=seen.device)
    k[light < -0.015] = 5
    k[light > 0.02] = 4
    k[green1 - green0 > 0.15] = 2
    k[(green0 - green1 > 0.15) & (green0 > 0.3)] = 1
    k[(burn > 0.27) & (seen[i["nir"]] < expected[i["nir"]]) & (seen[i["swir22"]] > expected[i["swir22"]])] = 3
    return k


def smoothed(x, c, X, history, use, normal, width):
    """A strip's departures over the dates `use`, in units of usual variation, averaged over 3 x 3 pixels."""
    r, usual = detect.departures(x, c, X, history, normal)
    z, near = detect.smooth(torch.einsum("db,tbn->tdn", normal.white, r[use]) / usual.clamp(min=0.3), c[use], width)
    return r, z, near


def axes(way, normal, device) -> dict:
    """signature.matcher's weights in the axes of one model of the area, as detect.runs takes them."""
    if way is None:
        return {}
    back = np.linalg.inv(normal.white.cpu().numpy().astype(np.float64))
    return {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in dict(match=back.T @ way[0], every=back.T @ way[1] @ back).items()}


def years(dates, idx) -> float:
    return (dates[idx[-1]] - dates[idx[0]]).days / 365.25


def look_for(change: np.ndarray, aligned, ok, dates, history, device, look: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """signature.matcher for a signature among this area's everyday changes, which are taken from the history: the
    watched dates may be full of the very thing looked for. look: where the signature applies (None = all land)."""
    X = detect.cycle(detect.years(dates)).to(device)
    normal, rng, got = detect.Normal.learn(aligned, ok, X, history, device), np.random.default_rng(0), []
    for r0, r1, x, c in detect.strips(aligned, ok, device, every=9, edge=1):
        _, z, near = smoothed(x, c, X, history, history, normal, aligned.shape[3])
        place = detect.land(detect.middle(x[history], c[history]))
        if look is not None:
            place &= torch.from_numpy(look[r0:r1].reshape(-1)).to(device)
        at = place.nonzero()[:, 0].cpu().numpy()
        if len(at):
            t, p = rng.integers(0, len(history) - 2, 3000), rng.choice(at, 3000)
            v = torch.stack([z[t + k, :, p] for k in range(3)]).median(0).values
            got.append(v[near[t, p] & near[t + 1, p] & near[t + 2, p]].cpu().numpy())
    if sum(map(len, got)) < 100:
        raise SystemExit("too few places to learn everyday changes from: is anything built in this area?")
    return signature.matcher(change, normal.white.cpu().numpy(), np.concatenate(got))


def self_check(aligned, ok, dates, history, device, level: float) -> dict | None:
    """The share of land that alarms per year in the last year of the history, when only the images before it are
    learned from; None where those are too few."""
    last = np.array([i for i in history if (dates[history[-1]] - dates[i]).days <= 365])
    learn = np.array([i for i in history if i < last[0]])
    if len(learn) < 20 or len(last) < 6 or years(dates, learn) < HISTORY:
        return None
    X = detect.cycle(detect.years(dates)).to(device)
    normal, hit, n = detect.Normal.learn(aligned, ok, X, learn, device), 0, 0
    for _, _, x, c in detect.strips(aligned, ok, device, every=3, edge=1):
        _, z, near = smoothed(x, c, X, learn, last, normal, aligned.shape[3])
        dry = detect.land(detect.middle(x[learn], c[learn]))
        hit, n = hit + int((detect.runs(z, near).nan_to_num(0).amax(0) > level)[dry].sum()), n + int(dry.sum())
    return dict(learned_years=round(years(dates, learn), 2), alarmed_share=round(hit / max(n, 1), 4))


def places(area: Area, built: np.ndarray | None, shape: tuple[int, int]) -> list[dict]:
    """The ground that stands for each place (a point of interest with a radius): its roofed pixels where enough are
    mapped, else all of its ground; with the level at which such ground counts as being in a changed state."""
    r, c = map(np.array, area.pixels([p["lon"] for p in area.pois], [p["lat"] for p in area.pois]))
    y, x = np.ogrid[:shape[0], :shape[1]]
    out = []
    for p, rr, cc in zip(area.pois, r, c):
        if not p.get("radius_m"):
            out.append(None)
            continue
        near = (y - rr) ** 2 + (x - cc) ** 2 <= (p["radius_m"] / 10) ** 2
        roofs = near & (built > 64) if built is not None else near
        mapped = built is not None and roofs.sum() >= max(50, 0.02 * near.sum())          # a handful of mapped roofs does not stand for a village
        out.append(dict(use=roofs if mapped else near, ground="roofed ground" if mapped else "all ground", level=detect.STATE["roofs" if mapped else "land"]))
    return out


def find(aligned, ok, dates, history, check, device, alarm: float, match: float, way: tuple | None,
         look: np.ndarray | None = None, where: list | None = None) -> dict[str, np.ndarray]:
    """The change map. where (places()): for each place also counts, date by date, how much of its ground is in a changed
    state and how much of it could be seen: (2, date) each, under "places"."""
    H, W = aligned.shape[0], aligned.shape[3]
    X = detect.cycle(detect.years(dates)).to(device)
    normal = detect.Normal.learn(aligned, ok, X, history, device)
    out = {k: np.zeros((H, W), t) for k, t in (("strength", np.float32), ("first", np.int16), ("before", np.int16), ("kind", np.uint8),
                                               ("now", np.float32), ("match", np.float32), ("state", np.uint8), ("left", np.float32))}
    turned = axes(way, normal, device)
    out["places"] = [None if q is None else np.zeros((2, len(check))) for q in where or []]
    for r0, r1, x, c in detect.strips(aligned, ok, device, edge=1):
        r, z, near = smoothed(x, c, X, history, check, normal, W)
        dry = detect.land(detect.middle(x[history], c[history]))
        level = detect.runs(z, near).nan_to_num(0) * dry
        like = torch.zeros_like(level) if way is None else detect.runs(z, near, **turned).nan_to_num(-99).masked_fill(
            ~dry if look is None else ~(dry & torch.from_numpy(look[r0:r1].reshape(-1)).to(device)), -99)
        hit = (level > alarm) if way is None else (level > alarm) | (like > match)
        start, _ = detect.episodes(hit, near, z)          # an alarm that passed does not hide a later one
        first, before = detect.dated(z, near, start)
        left, _, after = detect.remaining(z, near, start)
        t = torch.arange(len(check), device=device)[:, None]
        later = c[check] & (t >= first[None]) & (first[None] >= 0)
        later &= later.int().cumsum(0) <= SOON
        d, seen = detect.middle(r[check], later).nan_to_num(0), detect.middle(x[check], later).nan_to_num(0)
        a = 1 if r0 > 0 else 0
        b = a + min(detect.BLOCK, H - (r0 + a))
        put = lambda name, v: out[name].__setitem__(slice(r0 + a, r0 + b), v.view(r1 - r0, W)[a:b].cpu().numpy())
        put("strength", torch.where(first >= 0, level.amax(0), 0))
        put("first", first)
        put("before", before)
        put("kind", torch.where(first >= 0, kind(seen - d, seen), 0))
        put("state", detect.state(first, left, after))
        put("left", torch.where(first >= 0, left, 0))
        put("now", detect.remaining(z, near, start)[1] * dry)
        if way is not None:
            put("match", (like.amax(0) - match).clamp(min=0))
        here = [(n, torch.from_numpy(q["use"][r0 + a:r0 + b]).to(device)) for n, q in enumerate(where or []) if q is not None and q["use"][r0 + a:r0 + b].any()]
        if here:
            state = detect.around(z, near).view(len(check), r1 - r0, W)[:, a:b]
            for n, at in here:
                v = state[:, at]
                out["places"][n] += torch.stack([(v > where[n]["level"]).sum(1), v.isfinite().sum(1)]).cpu().numpy()
    votes = np.stack([cv2.boxFilter((out["kind"] == k).astype(np.float32), -1, (5, 5), normalize=False) for k in range(1, len(KINDS))])
    out["kind"] = np.where(out["kind"] > 0, votes.argmax(0) + 1, 0).astype(np.uint8)          # the commonest within 25 m: single pixels are mixtures
    return out


def patches(area: Area, m: dict, dates, check, buildings: np.ndarray | None, look: np.ndarray | None = None) -> list[dict]:
    """Neighbouring pixels that changed in the same way within the same two months, as one patch each."""
    day = np.array([dates[i].toordinal() for i in check])
    first = np.where(m["first"] >= 0, day[np.maximum(m["first"], 0)], 0)
    left, top, _, _ = area.grid
    out = []
    for k in range(1, len(KINDS)):
        left_over = (m["kind"] == k)
        while left_over.any():
            start = np.bincount(m["first"][left_over]).argmax()              # the date with the most changes first
            group = left_over & (np.abs(first - day[start]) <= 60)
            n, lab, st, mid = cv2.connectedComponentsWithStats(group.astype(np.uint8), connectivity=8)
            for j in np.where(st[1:, cv2.CC_STAT_AREA] >= MIN_PATCH)[0] + 1:
                x0, y0, w, h, px = st[j]
                box = (slice(y0, y0 + h), slice(x0, x0 + w))
                own = lab[box] == j
                f = int(np.median(m["first"][box][own]))
                lon, lat = transform(f"EPSG:{area.epsg}", "EPSG:4326", [left + (mid[j][0] + 0.5) * 10], [top - (mid[j][1] + 0.5) * 10])
                b = m["before"][box][own]
                fits = own if look is None else own & look[box]
                state = np.bincount(m["state"][box][own], minlength=4) / px
                out.append(dict(kind=KINDS[k], lon=round(lon[0], 6), lat=round(lat[0], 6), area_m2=int(px) * 100, strength=round(float(m["strength"][box][own].mean()), 2),
                                first_seen=str(dates[check[f]]), last_before=str(dates[check[int(np.median(b))]]) if np.median(b) >= 0 else None,
                                matches=round(float((m["match"][box][fits] > 0).mean()), 2) if fits.any() else None,
                                built_share=round(float(buildings[box][own].mean() / 255), 2) if buildings is not None else None,
                                still=round(float(state[1]), 2), recent=round(float(state[3]), 2),
                                state=detect.STATES[3 if state[3] > 0.5 else 1 if state[1] + state[3] >= 0.5 else 2],
                                box=[int(x0), int(y0), int(w), int(h)], at=int(check[f])))
            left_over &= ~group
    return sorted(out, key=lambda p: (p["state"] == detect.STATES[2], -p["area_m2"] * p["strength"]))          # what is still there comes first


def follow(area: Area, s, aligned, ok, m: dict, where: list, history, check, alarm: float, device) -> list[dict]:
    """The points of interest. A plain point: its distance from its own normal year on every date, and when that
    first lasted. A place with a radius: date by date, the share of its roofed ground (or of all its ground, where too
    few roofs are mapped) that is in a changed state (detect.STATE; untouched places show about 5%), with the dates
    between which most of the rise happened. This sees weaker changes than single alarms do: a concrete house and
    its rubble differ little in colour. The share with a dated, strong change that is still there is given too."""
    out = []
    r, c = map(np.array, area.pixels([p["lon"] for p in area.pois], [p["lat"] for p in area.pois]))
    dates, H, W = [str(d) for d in s.dates], *m["first"].shape
    plain = [n for n, p in enumerate(area.pois) if not p.get("radius_m")]
    if plain:
        got = series.extract(aligned, ok, s.dates, r[plain], c[plain], history, np.arange(len(s.dates)), device)
        lasting = np.sqrt((got.lasting(3) ** 2).mean(-1))
    for n, p in enumerate(area.pois):
        row = dict(name=p["name"], lon=p["lon"], lat=p["lat"])
        if n in plain:
            j = plain.index(n)
            hit = np.where(lasting[check, j] > alarm)[0]
            clear = [i for i in check[:hit[0]] if np.isfinite(got.strength[i, j])] if len(hit) else []
            out.append(dict(row, what="point", first_seen=dates[check[hit[0]]] if len(hit) else None, last_clear_before=dates[clear[-1]] if clear else None,
                            value=round(float(np.nanmax(lasting[check, j])), 2), note="largest lasting distance from its normal year",
                            t=dates, v=[None if not np.isfinite(q) else round(float(q), 2) for q in got.strength[:, j]]))
            continue
        q, (over, seen) = where[n], m["places"][n]
        use = q["use"]
        told = seen >= 0.3 * use.sum()                        # dates on which enough of the place was visible
        share = np.where(told, over / np.maximum(seen, 1), np.nan)
        known = share[told]
        base, last = (float(np.median(known[:5])), float(known[-1])) if len(known) else (0.0, 0.0)
        rose = None
        if last - base >= 0.1:                                # when most of the rise happened: from a fifth to four fifths of it
            t = np.where(told)[0]
            rose = [dates[check[t[np.argmax(known >= base + f * (last - base))]]] for f in (0.2, 0.8)]
        first, kept = m["first"][use], m["state"][use] != 2
        strong = [round(float(((first >= 0) & kept & (first <= k)).sum() / use.sum()), 4) for k in range(len(check))]
        out.append(dict(row, what=f"place, {p['radius_m']} m around", value=round(last, 4), usual=0.05, ground=q["ground"], rose_from=rose and rose[0], rose_to=rose and rose[1],
                        note=f"share of {q['ground']} in a changed state", strong=strong[-1], passed=round(float(((first >= 0) & ~kept).sum() / use.sum()), 4),
                        t=[dates[i] for i in check], v=[None if not k else round(float(v), 4) for k, v in zip(told, share)], dated=strong))
    return out


def step(what: str) -> None:
    """A line of progress with the most memory used so far, which is what decides the cap a run needs."""
    print(f"{what} (memory so far: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area")
    ap.add_argument("--level", type=float, default=LEVEL, help="strength of change that raises an alarm; higher = fewer")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    area = Area.load(a.area)
    s = build(area)
    aligned, ok = correct.align(s)
    start = area.check_from(s.dates)
    history = np.array([i for i, d in enumerate(s.dates) if d < start])
    check = np.array([i for i, d in enumerate(s.dates) if d >= start])
    if len(history) < 20 or years(s.dates, history) < HISTORY:
        raise SystemExit(f"{len(history)} images before {start}: 20 images over at least {HISTORY * 12:.0f} months are needed to know what is normal here")
    built = truth.building_share(area, str(start))
    change = look = None
    if area.signature:
        named = Path(signature.__file__).parent / "signatures" / f"{area.signature}.json"
        named = named if named.exists() else area.signature
        change, look = signature.load(named), truth.roofed(built) if signature.on_buildings(named) else None
    way = None if change is None else look_for(change, aligned, ok, s.dates, history, a.device, look)
    past = self_check(aligned, ok, s.dates, history, a.device, a.level)
    print(f"{len(history)} images of history over {years(s.dates, history):.1f} years, {len(check)} to check")
    print(f"in the last year of that history {past['alarmed_share']:.1%} of the land would have raised an alarm" if past else
          "the history is too short to check the alarm level on it", flush=True)
    where = places(area, built, aligned.shape[::3])
    m = find(aligned, ok, s.dates, history, check, a.device, a.level, MATCH, way, look, where)
    step("changes found")
    found = patches(area, m, s.dates, check, built, look)
    step(f"{len(found)} patches listed")
    out = area.dir / "out"
    out.mkdir(exist_ok=True)
    left, top, H, W = area.grid
    day = np.array([(s.dates[i] - dt.date(2000, 1, 1)).days for i in check])
    layers = {"strength": m["strength"], "days since 2000-01-01 when first seen": np.where(m["first"] >= 0, day[np.maximum(m["first"], 0)], 0),
              "kind: " + ", ".join(f"{i} {k}" for i, k in enumerate(KINDS)): m["kind"], "strength in the last images": m["now"],
              "how far past the signature's alarm level": m["match"],
              "days since 2000-01-01 of the last clear image before": np.where(m["before"] >= 0, day[np.maximum(m["before"], 0)], 0),
              "state: " + ", ".join(f"{i} {k}" for i, k in enumerate(detect.STATES)): m["state"], "share of the change left in the latest images": m["left"]}
    with rasterio.open(out / "change.tif", "w", driver="GTiff", height=H, width=W, count=len(layers), dtype="float32", crs=f"EPSG:{area.epsg}",
                       transform=area.transform, compress="deflate", tiled=True) as dst:
        for n, (name, v) in enumerate(layers.items(), 1):
            dst.write(v.astype(np.float32), n)
            dst.set_band_description(n, name)
    (out / "patches.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]}, "properties": {k: v for k, v in p.items() if k not in ("box", "at")}} for p in found]}))
    lines = follow(area, s, aligned, ok, m, where, history, check, a.level, a.device) if area.pois else []
    if lines:
        with open(out / "pois.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, ["name", "lon", "lat", "what", "value", "note", "rose_from", "rose_to", "first_seen", "last_clear_before", "strong", "passed"])
            wr.writeheader()
            wr.writerows([{k: v for k, v in q.items() if k in wr.fieldnames} for q in lines])
    summary = dict(area=area.name, images=len(s.dates), first=str(s.dates[0]), last=str(s.dates[-1]), history=len(history), checked_from=str(start), level=a.level, history_years=round(years(s.dates, history), 2), past_year=past,
                   changed_share=round(float((m["first"] >= 0).mean()), 4), patches=len(found),
                   **{k.replace(" ", "_") + "_share": round(float((m["state"] == i).mean()), 4) for i, k in enumerate(detect.STATES) if i},
                   signature=area.signature, signature_label=signature.label(named) if area.signature else None, signature_on="mapped buildings" if look is not None else "all land", matching_m2=int((m["match"] > 0).sum()) * 100,
                   by_kind={k: int(sum(p["area_m2"] * (p["still"] + p["recent"]) for p in found if p["kind"] == k)) for k in KINDS[1:]},
                   passed_m2=int(sum(p["area_m2"] * (1 - p["still"] - p["recent"]) for p in found)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    step("maps and tables written")
    report.write(area, s, aligned, ok, m, found, check, history, lines, a.level, summary, a.device)
    step("report written")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
