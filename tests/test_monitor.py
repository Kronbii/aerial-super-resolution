"""Change monitoring on made-up series whose right answer is known. No network, no GPU."""

import datetime as dt
import json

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
    shown, reads = {"n": len(days), "until": "9999"}, []

    def fake_search(area):
        props = {"s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": True, "s2:product_uri": "a_b_c_d_R121_x"}
        return {d: [dict(id=d, properties=props)] for d in days[:shown["n"]]}

    def fake_read(items, band, area):
        _, _, h, w = area.grid
        if band == "scl":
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
    longer = stack.build(cut, update=True)
    assert {r[0] for r in reads} == set(days[12:]) and len(reads) == 60        # only the six new dates are fetched
    assert longer.dates == whole.dates
    assert all(np.array_equal(getattr(longer, n), getattr(whole, n)) for n in ("b10", "b20", "clear"))
    assert json.loads((cut.dir / "dates.json").read_text())[0]["date"] == days[0]


def test_the_whole_chain_on_a_made_up_village(tmp_path, monkeypatch):
    """A lake, fields and a village on disk; part of the village burns and a warehouse gets a white roof. The burn must
    be found, dated, named and matched to the fire signature; the roof found but not matched; the lake left out."""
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
    x = np.empty((T, 10, H, W), np.float32)
    glint = r.uniform(0, 1, (T, H, W)) ** 4 * 0.12 * lake
    for i, d in enumerate(dates):
        x[i] = ground + swing * np.cos(t[i] - 1) + r.normal(0, 0.004, (10, H, W)) + r.normal(0, 0.002) + glint[i]
        if d >= day:
            x[i][:, burned] += 1.4 * signature.load(signature.__file__.replace("signature.py", "signatures/destroyed_buildings_palisades.json"))[:, None]
            x[i][:, white] += np.array([.22] * 4 + [.2] * 6)[:, None]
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
        strength, kind_, match = f.read(1), f.read(3), f.read(5)
        assert f.transform.a == 10 and (f.transform.c, f.transform.f) == area.grid[:2]
    core = np.zeros((H, W), bool)
    core[25:31, 25:31] = True
    assert (strength[core] > 0).all() and (match[core] > 0).all() and (kind_[core] == chain.KINDS.index("burned")).mean() > 0.5
    assert (strength[37:39, 37:39] > 0).all() and (match[37:39, 37:39] == 0).all()
    assert (strength[lake] == 0).all() and (match[lake] == 0).all()
    quiet = ~(village | lake)
    quiet[14:50, 14:50] = False
    assert (strength[quiet] > 0).mean() < 0.12                   # the level allows 5% of quiet land a year, over 1.6 years
    found = json.loads((tmp_path / "out/patches.geojson").read_text())["features"]
    top = max((p["properties"] for p in found if p["properties"]["kind"] == "burned"), key=lambda p: p["area_m2"])
    assert top["last_before"] < str(day) <= top["first_seen"]      # the change happened between the two dates given
    assert top["matches"] > 0.8 and top["built_share"] > 0.9
    text = (tmp_path / "out/pois.csv").read_text().splitlines()
    assert text[1].startswith("village") and "2024-03" in text[1] and ",," in text[2]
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
