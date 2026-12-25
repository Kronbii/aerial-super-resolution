"""Change monitoring on made-up series whose right answer is known. No network, no GPU."""

import datetime as dt
import json

import cv2
import numpy as np
import pytest
import torch

from satsr.monitor import detect, series, signature, stack
from satsr.monitor.area import Area

SIDE = 24


def world(seed=0, years=4, change=None, clouds=0.25):
    """(aligned, ok, dates): a yearly cycle of its own in every pixel, day-to-day haze shared by all bands, noise
    and clouds, as (row, date, band, column) uint16. change = (date, rows, columns, reflectance added per band)."""
    r = np.random.default_rng(seed)
    dates = [dt.date(2021, 1, 3) + dt.timedelta(days=8 * i) for i in range(int(365 * years / 8))]
    t = np.array([d.toordinal() for d in dates]) / 365.2425 * 2 * np.pi
    T = len(dates)
    base, swing, phase = r.uniform(0.08, 0.3, (SIDE, 1, 10, SIDE)), r.uniform(0, 0.05, (SIDE, 1, 10, SIDE)), r.uniform(0, 6, (SIDE, 1, 1, SIDE))
    x = base + swing * np.cos(t[None, :, None, None] - phase) + r.normal(0, 0.008, (1, T, 1, 1)) + r.normal(0, 0.004, (SIDE, T, 10, SIDE))
    if change:
        day, rows, cols, add = change
        after = np.array([d >= day for d in dates])
        x[rows, ..., cols] += (after[:, None] * np.asarray(add)[None])[None, :, :, None]
    ok = r.uniform(size=(SIDE, T, SIDE)) > clouds
    return (np.clip(x, 0.0001, 1) * 1e4).astype(np.uint16), ok, dates


def levels(aligned, ok, dates, start):
    X = detect.cycle(detect.years(dates))
    hist, chk = np.array([i for i, d in enumerate(dates) if d < start]), np.array([i for i, d in enumerate(dates) if d >= start])
    normal = detect.Normal.learn(aligned, ok, X, hist)
    out = []
    for _, _, x, c in detect.strips(aligned, ok, "cpu"):
        r, usual = detect.departures(x, c, X, hist, normal)
        out.append((detect.watch(r[chk], c[chk], usual, normal), c[chk]))
    return torch.cat([o[0] for o in out], 1), torch.cat([o[1] for o in out], 1), chk


def test_a_change_is_found_dated_and_nothing_else_is():
    day, start = dt.date(2024, 5, 1), dt.date(2023, 6, 1)
    aligned, ok, dates = world(change=(day, slice(5, 9), slice(10, 14), [0.05] * 5 + [-0.05] * 5))
    level, clear, chk = levels(aligned, ok, dates, start)
    first, before = detect.first_alarm(level, clear, 3.0)
    first, before = first.view(SIDE, SIDE).numpy(), before.view(SIDE, SIDE).numpy()
    inside = np.zeros((SIDE, SIDE), bool)
    inside[5:9, 10:14] = True
    assert (first[inside] >= 0).all() and (first[~inside] >= 0).mean() < 0.01
    after = np.array([dates[chk[i]] for i in first[inside]])
    last = np.array([dates[chk[i]] for i in before[inside]])
    assert (np.abs([(d - day).days for d in after]) <= 24).mean() > 0.9        # within three images
    assert (last < after).all()


def test_the_two_dates_enclose_the_change():
    r = torch.Generator().manual_seed(0)
    z = torch.randn(40, 10, 500, generator=r) * 0.5
    when = torch.randint(5, 30, (500,), generator=r)
    z += (torch.arange(40)[:, None] >= when[None])[:, None] * torch.tensor([2.0, -2] * 5)[None, :, None]
    ok = torch.rand(40, 500, generator=r) > 0.3
    start, _ = detect.first_alarm(detect.runs(z, ok), ok, 1.2)
    first, before = detect.dated(z, ok, start)
    assert (start >= 0).all() and (start < when).any()           # the alarm itself is sometimes an image early
    assert (before < when).float().mean() > 0.99 and (first >= when).float().mean() > 0.99
    between = ok & (torch.arange(40)[:, None] > before[None]) & (torch.arange(40)[:, None] < first[None])
    assert not between.any()
    assert (detect.dated(z, ok, torch.full((500,), -1))[0] == -1).all()


def test_the_season_is_not_a_change():
    aligned, ok, dates = world(seed=1)
    level, _, _ = levels(aligned, ok, dates, dt.date(2023, 6, 1))
    assert np.nanquantile(level.numpy(), 0.99) < 2.5


def test_one_missed_cloud_raises_no_alarm():
    aligned, ok, dates = world(seed=2, clouds=0.0)
    i = next(k for k, d in enumerate(dates) if d > dt.date(2024, 3, 1))
    aligned[:, i] = np.clip(aligned[:, i].astype(int) + 4000, 0, 65535)
    level, _, _ = levels(aligned, ok, dates, dt.date(2023, 6, 1))
    assert np.nanmax(level.numpy()) < 3.5


def test_a_signature_tells_two_changes_of_equal_size_apart():
    r = np.random.default_rng(0)
    white = np.linalg.inv(np.linalg.cholesky(np.diag(r.uniform(1, 4, 10)) * 1e-4))
    burned, roof = np.array([0.0] * 3 + [-0.04] + [0.0] * 4 + [0.03] * 2), np.array([0.04] * 3 + [0.02] + [0.0] * 6)
    clutter = r.normal(0, 1, (3000, 10)) + r.normal(0, 3, (3000, 1)) * (white @ roof / np.linalg.norm(white @ roof))
    way = signature.direction(burned, white, clutter)
    assert way @ white @ burned > 5 * abs(way @ white @ roof)
    assert np.allclose(signature.average((white @ burned)[None].repeat(4, 0), white), burned)


def test_points_are_followed_over_three_by_three_pixels():
    aligned, ok, dates = world(change=(dt.date(2024, 5, 1), slice(5, 8), slice(10, 13), [0.06] * 10))
    hist, chk = np.arange(100), np.arange(100, len(dates))
    s = series.extract(aligned, ok, dates, np.array([6.0, 18.0]), np.array([11.0, 4.0]), hist, chk, "cpu")
    late = np.array([dates[i] >= dt.date(2024, 5, 1) for i in chk])
    lasting = np.sqrt((s.lasting(3) ** 2).mean(-1))
    assert np.nanmin(lasting[late, 0]) > 2 * np.nanmax(lasting[:, 1])


def test_an_interrupted_download_continues_and_can_be_extended(tmp_path, monkeypatch):
    days = [f"2024-0{m}-{d:02d}" for m in range(1, 7) for d in (5, 15, 25)]
    make = lambda name, n: (Area(name, [35.0, 33.0, 35.004, 33.004], "2024-01-01", "2024-07-01", folder=tmp_path / name), n)
    shown, reads, looked = {"n": len(days), "until": "9999"}, [], []

    def fake_search(area):
        props = {"s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": True, "s2:product_uri": "a_b_c_d_R121_x"}
        return {d: [dict(id=d, properties=props)] for d in days[:shown["n"]]}

    def fake_read(items, band, area):
        _, _, h, w = area.grid
        if band == "scl":
            looked.append(items[0]["id"])
            return np.full((h // 2, w // 2), 4, np.uint8)
        reads.append((items[0]["id"], band))
        if items[0]["id"] >= shown["until"]:
            raise ConnectionError("network gone")
        k = stack.BANDS.index(band)
        rng = np.random.default_rng(days.index(items[0]["id"]) * 100 + k)
        return rng.integers(300, 3000, (h, w) if k < 4 else (h // 2, w // 2)).astype(np.uint16)
    monkeypatch.setattr(stack, "search", fake_search)
    monkeypatch.setattr(stack, "read", fake_read)
    whole = stack.build(make("whole", 0)[0])
    cut, _ = make("cut", 0)
    shown.update(n=12, until=days[8])                         # the network goes away at the ninth of twelve dates
    with pytest.raises(ConnectionError):
        stack.build(cut)
    assert np.load(cut.dir / "done.npy").sum() == 80 and not (cut.dir / "dates.json").exists()
    shown["until"] = "9999"
    reads.clear()
    assert len(stack.build(cut).dates) == 12 and len(reads) == 40 and min(reads)[0] == days[8]
    shown["n"] = len(days)
    reads.clear()
    looked.clear()
    longer = stack.build(cut, update=True)
    assert looked == days[12:]                                # the cloud masks of the others were kept
    assert {r[0] for r in reads} == set(days[12:]) and len(reads) == 60        # only the six new dates are fetched
    assert longer.dates == whole.dates
    assert all(np.array_equal(getattr(longer, n), getattr(whole, n)) for n in ("b10", "b20", "clear"))
    assert json.loads((cut.dir / "dates.json").read_text())[0]["date"] == days[0]
    for at in (1, 2, 3):                                      # the power goes while the finished files are exchanged
        torn, _ = make(f"torn{at}", 0)
        swaps, swap = [], stack.os.replace

        def failing(a, b):
            if str(a).endswith((".part.npy",)):
                swaps.append(b)
                if len(swaps) == at:
                    raise KeyboardInterrupt
            swap(a, b)
        monkeypatch.setattr(stack.os, "replace", failing)
        with pytest.raises(KeyboardInterrupt):
            stack.build(torn)
        monkeypatch.setattr(stack.os, "replace", swap)
        reads.clear()
        again = stack.build(torn)
        assert not reads and all(np.array_equal(getattr(again, n), getattr(whole, n)) for n in ("b10", "b20", "clear"))
    slow, _ = make("slow", 0)
    slow.per_month = 1
    assert [str(d) for d in stack.build(slow).dates] == [d for d in days if d.endswith("05")]
    slow.per_month = None
    looked.clear()
    full = stack.build(slow, update=True)
    assert not looked and full.dates == whole.dates and np.array_equal(full.b10, whole.b10) and np.array_equal(full.clear, whole.clear)


def test_the_whole_chain_on_a_made_up_village(tmp_path, monkeypatch):
    """A lake, fields and a village on disk; part of the village burns and a warehouse gets a white roof. The burn must
    be found, dated, named and matched to the fire signature; the roof found but not matched; the lake left out. A field
    that is flooded for ten weeks must be found and reported as passed, and a clearing in the last weeks as too recent."""
    import sys

    import satsr.enhance as enhance
    from satsr.monitor import __main__ as chain

    pois = [dict(name="village", lon=0, lat=0, radius_m=80), dict(name="field", lon=0, lat=0)]
    area = Area("made_up", [35.0, 33.0, 35.008, 33.008], "2021-01-01", "2025-01-01", check="2023-06-01",
                signature="destroyed_buildings_palisades", pois=pois, folder=tmp_path)
    _, _, H, W = area.grid
    r = np.random.default_rng(0)
    dates = [dt.date(2021, 1, 3) + dt.timedelta(days=9 * i) for i in range(160)]
    day, T = dt.date(2024, 3, 1), len(dates)
    t = np.array([(d - dates[0]).days for d in dates]) / 365.25 * 2 * np.pi
    field_, roof, water = (np.array(v) for v in ([.05, .08, .07, .32, .12, .25, .3, .33, .2, .12], [.1, .13, .15, .25, .18, .22, .24, .26, .24, .18],
                                                 [.06, .06, .04, .02, .03, .02, .02, .02, .01, .01]))
    ground = np.broadcast_to(field_[:, None, None], (10, H, W)).copy()
    village, lake = np.zeros((H, W), bool), np.zeros((H, W), bool)
    village[20:44, 20:44], lake[60:, :30] = True, True
    ground[:, village], ground[:, lake] = roof[:, None], water[:, None]
    ground *= np.exp(r.normal(0, 0.12, (1, H // 2, W // 2))).repeat(2, 1).repeat(2, 2)
    swing = np.where(village | lake, 0.004, 0.05) * np.array([-.2, -.2, -.4, 1, .1, .6, .9, 1, -.3, -.4])[:, None, None]
    burned, white = np.zeros((H, W), bool), np.zeros((H, W), bool)
    burned[24:32, 24:32], white[36:40, 36:40] = True, True
    flooded, cleared = np.zeros((H, W), bool), np.zeros((H, W), bool)
    flooded[4:12, 56:64], cleared[50:58, 44:52] = True, True
    x = np.empty((T, 10, H, W), np.float32)
    glint = r.uniform(0, 1, (T, H, W)) ** 4 * 0.12 * lake
    for i, d in enumerate(dates):
        x[i] = ground + swing * np.cos(t[i] - 1) + r.normal(0, 0.004, (10, H, W)) + r.normal(0, 0.002) + glint[i]
        if d >= day:
            x[i][:, burned] += 1.4 * signature.load(signature.__file__.replace("signature.py", "signatures/destroyed_buildings_palisades.json"))[:, None]
            x[i][:, white] += np.array([.22] * 4 + [.2] * 6)[:, None]
        if dt.date(2023, 9, 1) <= d < dt.date(2023, 11, 12):
            x[i][:, flooded] = water[:, None] * 2
        if i >= T - 6:
            x[i][:, cleared] += 0.1
    x = (np.clip(x, 0.0005, 1) * 1e4).astype(np.uint16)
    clear = r.uniform(size=(T, H // 2, W // 2)) > 0.2
    np.save(tmp_path / "b10.npy", x[:, :4])
    np.save(tmp_path / "b20.npy", x[:, 4:].reshape(T, 6, H // 2, 2, W // 2, 2).mean((3, 5)).astype(np.uint16))
    np.save(tmp_path / "clear.npy", clear)
    np.save(tmp_path / "buildings.npy", (village * 255).astype(np.uint8))
    (tmp_path / "dates.json").write_text(json.dumps([dict(date=str(d), clear=float(c.mean())) for d, c in zip(dates, clear)]))
    here = {"village": (28, 28), "field": (50, 70)}
    from rasterio.warp import transform
    for p in pois:
        row, col = here[p["name"]]
        lon, lat = transform(f"EPSG:{area.epsg}", "EPSG:4326", [area.grid[0] + col * 10 + 5], [area.grid[1] - row * 10 - 5])
        p.update(lon=lon[0], lat=lat[0])

    class Plain:                                                # the enlargement model is not what is tested here
        def __init__(self, *_, **__): pass
        def __call__(self, img): return img.repeat(4, 0).repeat(4, 1)
    monkeypatch.setattr(enhance, "Enhancer", Plain)
    monkeypatch.setattr(Area, "load", classmethod(lambda cls, path: area))
    monkeypatch.setattr(sys, "argv", ["monitor", "made_up.json", "--device", "cpu"])
    chain.main()

    import rasterio
    with rasterio.open(tmp_path / "out/change.tif") as f:
        strength, kind_, match, state = f.read(1), f.read(3), f.read(5), f.read(7)
        assert f.transform.a == 10 and (f.transform.c, f.transform.f) == area.grid[:2]
    core = np.zeros((H, W), bool)
    core[25:31, 25:31] = True
    assert (strength[core] > 0).all() and (match[core] > 0).all() and (kind_[core] == chain.KINDS.index("burned")).mean() > 0.5
    assert (strength[37:39, 37:39] > 0).all() and (match[37:39, 37:39] == 0).all()
    assert (strength[61:, :29] == 0).all() and (match[lake] == 0).all()          # the shore itself is half land
    assert (state[core] == 1).all() and (state[37:39, 37:39] == 1).all()          # still changed
    assert (state[6:10, 58:62] == 2).all() and (state[52:56, 46:50] == 3).mean() > 0.7          # passed; too recent to say
    quiet = ~(village | lake)
    quiet[14:50, 14:50] = quiet[1:15, 53:67] = quiet[47:61, 41:55] = False
    assert (strength[quiet] > 0).mean() < 0.12                   # the level allows 5% of quiet land a year, over 1.6 years
    found = json.loads((tmp_path / "out/patches.geojson").read_text())["features"]
    top = max((p["properties"] for p in found if p["properties"]["kind"] == "burned"), key=lambda p: p["area_m2"])
    assert top["last_before"] < str(day) <= top["first_seen"]      # the change happened between the two dates given
    assert top["matches"] > 0.8 and top["built_share"] > 0.9 and top["state"] == "still changed"
    flood = min((p["properties"] for p in found if p["properties"]["area_m2"] > 2000), key=lambda p: p["first_seen"])
    assert flood["state"] == "has passed" and flood["first_seen"].startswith("2023-09") and found[0]["properties"]["state"] != "has passed"
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert 0.002 < summary["has_passed_share"] < 0.06 and summary["passed_m2"] >= 5000
    text = (tmp_path / "out/pois.csv").read_text().splitlines()
    village_, field__ = (dict(zip(text[0].split(","), __import__("csv").reader([t]).__next__())) for t in text[1:3])
    assert village_["name"] == "village" and "2024-02-2" <= village_["rose_from"] <= village_["rose_to"] <= "2024-04"          # the fire of 1 March
    assert 0.4 < float(village_["value"]) < 0.7 and 0.4 < float(village_["strong"]) < 0.75          # the burn and its rim fill half of the 80 m circle
    assert field__["first_seen"] == "" and field__["what"] == "point"
    assert (tmp_path / "out/report.html").stat().st_size > 10_000


def test_overlapping_map_tiles_are_joined_without_reading_the_same_ground_twice(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from types import SimpleNamespace
    rng = np.random.default_rng(3)
    truth = rng.integers(1, 9000, (300, 200), np.uint16)                              # the ground, 10 m, from (0, 3000) down
    def tile(name, top, bottom, hole=None):
        x = truth[top:bottom].copy()
        if hole:
            x[hole] = 0                                                               # the edge of an orbit: no data
        with rasterio.open(tmp_path / name, "w", driver="GTiff", height=len(x), width=200, count=1, dtype="uint16", crs="EPSG:32636",
                           transform=from_origin(0, 3000 - top * 10, 10, 10)) as f:
            f.write(x, 1)
        return {"assets": {"red": {"href": str(tmp_path / name)}}}
    rows = []
    real = rasterio.io.DatasetReader.read
    south, north = tile("a.tif", 60, 300), tile("b.tif", 0, 160)
    torn = tile("c.tif", 60, 300, np.s_[40:60, :90])                                  # a hole that the other tile fills
    monkeypatch.setattr(stack.rasterio, "open", lambda p, f=rasterio.open: _Counting(f(p), rows, real))
    area = SimpleNamespace(grid=(100, 2000, 120, 150))                                # inside the southern tile alone
    assert (stack.read([south, north], "red", area) == truth[100:220, 10:160]).all() and rows == [120]
    rows.clear()
    area = SimpleNamespace(grid=(100, 2700, 200, 150))                                # needs both
    assert (stack.read([south, north], "red", area) == truth[30:230, 10:160]).all() and rows == [170, 30]
    rows.clear()
    area = SimpleNamespace(grid=(100, 2000, 120, 150))
    assert (stack.read([torn, north], "red", area) == truth[100:220, 10:160]).all() and rows == [120, 20]


def test_a_slow_line_gets_the_clearest_images_of_every_part_of_a_month():
    days = ["2024-05-02", "2024-05-07", "2024-05-12", "2024-05-22", "2024-06-01", "2024-06-06", "2024-07-20"]
    share = dict(zip(days, [0.7, 1.0, 0.9, 0.6, 1.0, 0.8, 0.5]))
    assert stack.thin(days, share, None) == days
    assert stack.thin(days, share, 2) == ["2024-05-07", "2024-05-22", "2024-06-01", "2024-06-06", "2024-07-20"]
    more = {k: v for k, v in share.items() if k not in ("2024-05-07", "2024-05-22")}
    assert stack.thin(days, more, 3, stored=("2024-05-07", "2024-05-22"))[:3] == ["2024-05-07", "2024-05-12", "2024-05-22"]


def test_scoring_against_dated_damage_points(tmp_path, monkeypatch):
    from satsr.monitor import conflict
    from rasterio.warp import transform
    area = Area("x", [34.30, 31.30, 34.31, 31.31], "2021-06-01")
    left, top, h, w = area.grid
    at = [(10, 10), (20, 20), (30, 30), (40, 40)]
    lon, lat = transform(f"EPSG:{area.epsg}", "EPSG:4326", [left + c * 10 + 5 for _, c in at], [top - r * 10 - 5 for r, _ in at])
    head = "X,Y,SensorDate,Main_Damage_Site_Class,SensorDate_2,Main_Damage_Site_Class_2,SensorDate_3,Main_Damage_Site_Class_3"
    told = [",,,,2024/03/01 00:00:00+00,1", "2023/11/01 00:00:00+00,3,2024/01/01 00:00:00+00,1,2024/03/01 00:00:00+00,1",
            "2023/11/01 00:00:00+00,1,2024/01/01 00:00:00+00,1,2024/03/01 00:00:00+00,1", ",,2024/01/01 00:00:00+00,3,2024/03/01 00:00:00+00,3"]
    (tmp_path / "p.csv").write_text("\n".join([head] + [f"{x},{y},{t}" for x, y, t in zip(lon, lat, told)]) + "\n")
    p = conflict.points(tmp_path / "p.csv", area)
    day = lambda s: int((np.datetime64(s) - conflict.DAY0).astype(int))
    assert np.abs(p["r"] - [10, 20, 30, 40]).max() < 0.01 and p["kind"].tolist() == [1, 1, 1, 3]
    assert p["by"].tolist() == [day("2024-03-01"), day("2024-01-01"), day("2023-11-01"), 0]
    assert p["after"].tolist() == [day("2024-01-01"), day("2023-11-01"), 0, 0]          # the usual date where the point has none
    change = {k: np.zeros((h, w)) for k in ("first", "before", "strength", "state")}
    change["state"][at[0]] = 1
    for (r, c), f, b in ((at[0], "2024-02-10", "2024-02-01"), (at[1], "2024-02-10", "2024-01-20")):        # one right, one 19 days late, one missed
        change["first"][r, c], change["before"][r, c], change["strength"][r, c] = day(f), day(b), 5
    res = conflict.score(p, change, (np.array([50, 51]), np.array([50, 51])))
    assert res["classes"]["Destroyed"] == dict(points=3, found=0.6667, still_changed=0.3333) and res["classes"]["Moderately damaged"]["found"] == 0
    assert res["dates"]["agree"] == 0.5 and res["dates"]["too_late"] == 0.5 and res["dates"]["within_30_days"] == 1 and res["undamaged"]["alarmed"] == 0
    house = lambda r, c: np.array([[r - 1, c - 1], [r - 1, c + 1], [r + 1, c + 1], [r + 1, c - 1]], np.float32)
    monkeypatch.setattr(conflict.truth, "footprints", lambda a, d: [house(12, 10), house(60, 50)])          # the first is 20 m from a damage point
    assert [v.tolist() for v in conflict.undamaged(area, p, "2023-10-07")] == [[60], [50]]


def test_the_state_around_each_date_and_its_level():
    T, r = 40, np.random.default_rng(0)
    z = torch.tensor(r.normal(0, 0.3, (T, 10, 3)), dtype=torch.float32)
    z[20:, :, 1] += 1.9                                       # a weak, lasting change: below the alarm level of 2.2
    ok = torch.ones(T, 3, dtype=torch.bool)
    ok[::4, 2] = False
    v = detect.around(z, ok)
    assert torch.isnan(v[:2, 0]).all() and torch.isnan(v[-2:, 0]).all() and torch.isnan(v[::4, 2]).all() and v[2:-2, 0].isfinite().all()
    assert (v[2:-2, 0] < 0.5).all() and (v[3:17, 1] < 0.5).all() and (v[21:-2, 1] > detect.STATE["land"]).all()
    assert (detect.runs(z, ok).nan_to_num(0)[:, 1] < 2.2).all()                # no alarm, yet clearly in a changed state


def test_a_change_that_passed_does_not_hide_a_later_one():
    T, r = 60, np.random.default_rng(0)
    z = torch.tensor(r.normal(0, 0.3, (T, 10, 4)), dtype=torch.float32)
    z[10:16, :, 0] += 4                                       # pixel 0: a passing change, then a lasting one in another direction
    z[40:, :5, 0] -= 5
    z[10:16, :, 1] += 4                                       # pixel 1: only the passing one
    z[25:, :, 2] += 4                                         # pixel 2: one lasting change
    ok = torch.ones(T, 4, dtype=torch.bool)
    hit = detect.runs(z, ok).nan_to_num(0) > 2.2
    start, count = detect.episodes(hit, ok, z)
    first, _ = detect.dated(z, ok, start)
    left, _, after = detect.remaining(z, ok, start)
    assert first.tolist() == [40, 10, 25, -1] and count.tolist() == [2, 1, 1, 0]
    assert detect.state(first, left, after).tolist() == [1, 2, 1, 0]          # still changed, has passed, still changed, none
    assert detect.first_alarm(hit.float(), ok, 0.5)[0].tolist()[0] < 12        # the first alarm alone would have said: passed


def test_shifts_of_a_series_are_found_and_an_unbelievable_one_is_dropped():
    import cv2
    from types import SimpleNamespace

    from satsr.monitor import correct
    r = np.random.default_rng(1)
    town = cv2.GaussianBlur(r.uniform(300, 3000, (160, 160)).astype(np.float32), (0, 0), 1.5)          # texture to hold on to
    dates = 30
    true = np.array([(0.2 * np.sin(i), 0.2 * np.cos(i)) for i in range(dates)])
    images = np.stack([correct.move(town, -v) for v in true])          # move() undoes a shift, so this applies one
    images[7] = r.uniform(300, 3000, (160, 160))           # an image with nothing in common with the others
    s = SimpleNamespace(b10=np.repeat(images[:, None], 4, 1).astype(np.uint16), clear=np.ones((dates, 80, 80), bool), dates=list(range(dates)),
                        info=[dict(clear=1.0)] * dates)
    found = correct.shifts(s)
    keep = np.arange(dates) != 7
    assert np.abs((found - found[keep].mean(0)) - (true - true[keep].mean(0)))[keep].max() < 0.06
    assert (found[7] == 0).all()                           # its quarters do not agree on any shift
    far = np.stack([correct.move(town, (-1.7, 0.9))] * dates)          # a large shift is believed when the whole image shares it
    far[:25] = town
    s.b10, s.info = np.repeat(far[:, None], 4, 1).astype(np.uint16), [dict(clear=1.0)] * 25 + [dict(clear=0.9)] * 5
    assert np.abs(correct.shifts(s)[25:] - (1.7, -0.9)).max() < 0.1


class _Counting:
    """An open raster that notes how many rows are read from it."""
    def __init__(self, src, rows, read):
        self.src, self.rows, self._read = src, rows, read

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.src.close()

    def __getattr__(self, k):
        return getattr(self.src, k)

    def read(self, band, window):
        self.rows.append(window.height)
        return self._read(self.src, band, window=window)


# ---- radar ----

def radar_pass(folder, area, day, track, east, heights, echo, seed):
    """A made-up Sentinel-1 file window: a tilted, sheared radar geometry in which height moves things sideways."""
    from satsr.monitor import radar
    r = np.random.default_rng(seed)
    w, s, e, n = area.box
    def place(lon, lat, z):                                     # true geometry: (row, column)
        x, y = (np.asarray(lon) - w) / (e - w), (np.asarray(lat) - s) / (n - s)
        H, W = area.grid[2:]
        return 80 + H * (1 - y) + 12 * x * east, 80 + W * (x if east > 0 else 1 - x) + 9 * y - 0.12 * np.asarray(z)
    lon, lat, z = (g.ravel() for g in np.meshgrid(np.linspace(w - 1, e + 1, 9), np.linspace(s - 1, n + 1, 7), [0.0, 300, 900]))
    points = np.stack([*place(lon, lat, z), lon, lat, z], 1)
    H, W = area.grid[2:]
    row, col = place(*radar.ground(area), heights)
    power = np.full((H + 160, W + 160), 100.0)
    np.maximum.at(power, (np.round(row).astype(int).clip(0, H + 159), np.round(col).astype(int).clip(0, W + 159)), echo)
    power = cv2.morphologyEx(power, cv2.MORPH_CLOSE, np.ones((3, 3)))                  # rounding leaves a few holes
    out = {c: np.sqrt(power * r.gamma(4.4, 1 / 4.4, power.shape)).round().astype(np.uint16) for c in radar.CHANNELS}
    np.savez(folder / f"{day}_{track:03d}.npz", points=points, corner=np.array([0, 0]), heading="ascending" if east > 0 else "descending", **out)


def test_radar_finds_the_ground_height_and_the_fallen_buildings(tmp_path):
    from satsr.monitor import radar
    area = Area("made up", [34.30, 31.30, 34.312, 31.31], "2023-01-01", "2025-01-01", folder=tmp_path)
    (tmp_path / "radar").mkdir()
    H, W = area.grid[2:]
    r = np.random.default_rng(0)
    roofs, fallen = np.zeros((H, W)), np.zeros((H, W), bool)
    for k, (i, j) in enumerate(r.permutation([(i, j) for i in range(8, H - 8, 9) for j in range(8, W - 8, 9)])[:80]):
        roofs[i:i + 3, j:j + 3] = 1
        fallen[i:i + 3, j:j + 3] = k % 2
    before = np.where(roofs > 0, 90000.0, 8000.0)
    after = np.where(fallen, 20000.0, before)
    days = [f"2023-{m:02d}-{d:02d}" for m in range(1, 7) for d in (3, 15)] + [f"2024-{m:02d}-{d:02d}" for m in range(1, 7) for d in (3, 15)]
    for track, east in ((87, 1), (94, -1)):
        for n, day in enumerate(days):
            radar_pass(tmp_path / "radar", area, day, track, east, 70.0, (before if day < "2024" else after) * (1 + 0.3 * (n % 3)), 100 * track + n)
    t, seen = [], {}
    for track, files in radar.tracks(area).items():
        found = seen[track] = radar.height(area, files, roofs)
        assert np.nanmax(np.abs(found - 70)) <= 10                                     # 8 m of height move a pixel by one column, as in real files
        old = np.array([f.stem < "2024" for f in files])
        t.append(radar.change(radar.on_map(area, files, 70.0), old, ~old)[0])
    ground, _ = radar.surface(area, {k: [v] for k, v in seen.items()})
    assert np.abs(ground - 70).max() <= 8
    m = radar.combine(t)
    core = lambda mask: m[1:-1, 1:-1][mask[1:-1, 1:-1]]
    assert np.percentile(core(fallen), 10) > np.percentile(core((roofs > 0) & ~fallen), 99)
    assert 0.8 < np.median(core(roofs == 0)) < 1.5                                     # a pass that is brighter as a whole is not change


def test_a_stopped_radar_download_is_spread_over_the_dates():
    from satsr.monitor import radar
    days = [str(np.datetime64("2023-01-01") + 6 * i) for i in range(23)] + [str(np.datetime64("2025-01-01") + 6 * i) for i in range(23)]
    items = [dict(properties={"datetime": d + "T00:00:00Z", "sat:relative_orbit": t}) for d in days for t in (21, 87, 94)]
    order = radar.spread(items)
    assert sorted(map(radar.name, order)) == sorted(map(radar.name, items))
    for part in (0.3, 0.6, 0.85):
        got = order[:int(part * len(order))]
        for t in (21, 87, 94):
            i = np.array(sorted(days.index(x["properties"]["datetime"][:10]) for x in got if x["properties"]["sat:relative_orbit"] == t))
            assert abs((i < 23).sum() - (i >= 23).sum()) <= 3 and abs(len(i) - len(got) / 3) <= 2
            assert np.diff(np.r_[-1, i, len(days)]).max() <= 2 / part + 2                      # no long gap anywhere


def test_a_radar_download_ends_quietly_at_its_limit():
    import subprocess
    import sys
    from pathlib import Path
    code = "from satsr.monitor.radar import Remote; Remote.limit, Remote.received = 1e6, 2e6; Remote('http://localhost:9/x', str, None); print('went on')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0 and r.stdout.strip() == "stopped at the limit of 1 MB" and "Traceback" not in r.stderr


def test_radar_is_placed_on_hills(tmp_path):
    from satsr.monitor import radar
    area = Area("made up", [34.30, 31.30, 34.312, 31.31], "2023-01-01", "2025-01-01", folder=tmp_path)
    (tmp_path / "radar").mkdir()
    H, W = area.grid[2:]
    yy, xx = np.mgrid[:H, :W]
    hill = 300 + 60 * np.exp(-((yy - H / 2) ** 2 + (xx - W / 2) ** 2) / (2 * 30 ** 2))             # above sea level; 25 m less than above the ellipsoid
    roofs = np.zeros((H, W))
    for i in range(8, H - 8, 9):
        for j in range(8 + i % 5, W - 8, 9):
            roofs[i:i + 3, j:j + 3] = 1
    for track, east in ((87, 1), (94, -1)):
        for n in range(4):
            radar_pass(tmp_path / "radar", area, f"2023-0{n + 1}-03", track, east, hill + 25, np.where(roofs > 0, 90000.0, 8000.0), track + n)
        files = radar.tracks(area)[track]
        assert abs(radar.height(area, files, roofs, blocks=1, base=hill)[0, 0] - 25) <= 5
        fits = [np.corrcoef(radar.on_map(area, files, h).mean((0, 1)).ravel(), roofs.ravel())[0, 1] for h in (hill + 25, 325.0)]
        assert fits[0] > 0.85 and fits[0] > fits[1] + 0.1                                          # flat ground at the mean height is not enough


def test_radar_dates_a_step():
    from satsr.monitor import radar
    rng = np.random.default_rng(0)
    days = np.sort(np.concatenate([np.arange(k, 1100, 12) for k in (0, 4, 9)]))
    track = np.array([(0, 4, 9).index(d % 12) for d in days])
    when = np.repeat([450.0, 700.0, 950.0], 60)
    level = rng.normal(0, 3, (180, 3, 2))                                                      # every building looks different from every side
    x = level[:, track] + rng.normal(0, 1.9, (180, len(days), 2)) + 1.5 * (days[None] > when[:, None])[..., None]
    got, first, last, gain = radar.split(x, days, track, 365)
    assert np.median(np.abs(got - when)) < 15 and (np.abs(got - when) < 60).mean() > 0.85
    assert ((first <= when + 6) & (last >= when - 6)).mean() > 0.85 and (first <= got).all() and (got <= last).all()
    quiet = radar.split(x - 1.5 * (days[None] > when[:, None])[..., None], days, track, 365)[3]
    assert np.median(gain) > 3 * np.median(quiet)
    mixed = rng.permutation(len(days))                                                         # the order of the passes does not matter
    assert (radar.split(x[:, mixed], days[mixed], track[mixed], 365)[0] == got).all()


def test_radar_is_shown_in_the_report(tmp_path):
    from satsr.monitor import radar, report
    area = Area("made up", [34.30, 31.30, 34.312, 31.31], "2023-01-01", "2025-01-01", folder=tmp_path,
                radar=dict(satellite="made up", periods=[["2022-01-01", "2022-12-31"], ["2024-01-01", "2024-12-31"]]))
    (tmp_path / "radar").mkdir()
    (tmp_path / "out").mkdir()
    H, W = area.grid[2:]
    roofs = np.zeros((H, W))
    for i in range(6, H - 6, 9):
        for j in range(6 + i % 5, W - 6, 9):
            roofs[i:i + 3, j:j + 3] = 1
    np.save(tmp_path / "buildings.npy", np.uint8(roofs * 255))
    fallen = roofs * (np.arange(W)[None] < W / 2)                                             # the western half is gone in 2024
    for track, east in ((87, 1), (94, -1)):
        for n, day in enumerate(["2022-03-01", "2022-04-01", "2022-05-01", "2022-06-01", "2022-07-01", "2022-08-01", "2022-11-01", "2024-03-02", "2024-04-02", "2024-05-02", "2024-06-02", "2024-07-02"]):
            now = roofs - (fallen if day > "2023" else 0)
            radar_pass(tmp_path / "radar", area, day, track, east, 80.0, np.where(now > 0, 90000.0, 8000.0), track + n)
    lon, lat = radar.ground(area)
    area.pois = [dict(name=n, lon=float(lon[H // 2, c]), lat=float(lat[H // 2, c]), radius_m=200, intact=n == "standing") for n, c in (("fallen", W // 4), ("standing", 3 * W // 4))]
    got = radar.compare(area)
    assert got["before"][2] == 10 and got["after"][2] == 10                                   # August and November have no counterpart
    assert got["places"]["fallen"]["changed"] > 0.8 and got["places"]["standing"]["changed"] < 0.1 and got["places"]["fallen"]["quiet"] < 0.2
    line = dict(name="fallen", what="place", value=0.5)
    report.page(area, dict(layers=dict(match="x"), lines=[line], note="</script>"))
    (tmp_path / "out/extra.json").write_text(json.dumps([dict(title="another source", note="", places=dict(fallen=0.7))]))
    report.refresh(area)
    report.refresh(area)                                                                      # again and again gives the same page
    text = (tmp_path / "out/report.html").read_text()
    data = json.JSONDecoder().raw_decode(text, text.index("const D=") + 8)[0]
    assert data["radar"] == got and data["extra"][0]["places"] == {"fallen": 0.7} and data["layers"].keys() == {"match", "radar"} and data["lines"] == [line] and data["note"] == "</script>"
    assert text.count("</script>") == 1


def test_a_radar_file_is_read_in_exact_pieces(tmp_path):
    import http.server
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import rasterio
    from rasterio.windows import Window

    from satsr.monitor import radar
    v = np.random.default_rng(0).integers(0, 900, (3000, 3000), dtype="uint16")
    with rasterio.open(tmp_path / "t.tif", "w", driver="GTiff", height=3000, width=3000, count=1, dtype="uint16", tiled=True, blockxsize=512, blockysize=512, compress="deflate") as d:
        d.write(v, 1)
    data, asked = (tmp_path / "t.tif").read_bytes(), []

    class Server(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = map(int, self.headers["Range"][6:].split("-"))
            part = data[a:b + 1]
            asked.append((a, len(part)))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{a + len(part) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *_): pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with ThreadPoolExecutor(4) as lines:
        with radar.Remote(f"http://127.0.0.1:{server.server_port}/a/t.tif", lambda: "", lines).open() as src:
            assert (src.read(1, window=Window(600, 600, 800, 300)) == v[600:900, 600:1400]).all()
    server.shutdown()
    assert len(set(asked)) == len(asked) and sum(n for _, n in asked) < 0.2 * len(data)          # nothing twice, only what is needed


def test_buildings_take_the_worst_mark_inside_their_own_outline(tmp_path):
    from satsr.monitor import conflict
    area = Area("made up", [34.30, 31.30, 34.31, 31.308], "2023-01-01", "2025-01-01", folder=tmp_path)
    h, w = area.grid[2:]
    left, top = area.grid[:2]
    from rasterio.warp import transform
    def outline(r, c, side=2.0):                                # a square of 20 m with its corner at a pixel corner
        x, y = [left + 10 * v for v in (c, c + side, c + side, c, c)], [top - 10 * v for v in (r, r, r + side, r + side, r)]
        return [list(q) for q in zip(*transform(f"EPSG:{area.epsg}", "EPSG:4326", x, y))]
    corners = [(10, 10), (10, 30), (10, 50), (40, 13)]
    (tmp_path / "footprints_2023-10-07.json").write_text(json.dumps([outline(*rc) for rc in corners]))
    # two marks in the first building (damaged, destroyed), one 20 m beside the second, none near the others
    p = dict(r=np.array([10.4, 10.6, 10.5]), c=np.array([10.4, 10.6, 33.0]), kind=np.array([3, 1, 1]), after=np.zeros(3), by=np.array([0.0, 9000, 9000]))
    b = conflict.Buildings(area, p, "2023-10-07")
    assert b.kind[1:].tolist() == [1, -1, 0, 0] and b.by[1] == 9000
    assert np.allclose(b.size[1:], 400, rtol=0.1) and np.allclose(b.at[1], (11, 11), atol=0.3)
    m = np.zeros((h, w))
    m[10:12, 30:32] = 3
    assert np.allclose(b.mean(m)[1:], [0, 3, 0, 0], atol=0.6)


def test_neighbours_are_only_compared_with_neighbours():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "audit"))
    from radar_conflict import near_auc
    # two quarters of town with different levels: over the whole town the score looks perfect the wrong way round
    gone, calm = np.array([[0.0, 0], [0, 100]]), np.array([[5.0, 0], [5, 100]])
    score, pairs = near_auc(np.array([2.0, 12]), gone, np.array([1.0, 11]), calm)
    assert (score, pairs) == (1.0, 2)
