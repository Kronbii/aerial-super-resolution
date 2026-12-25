"""An area to monitor, described by a small JSON file (see areas/).

    {"name": "eaton", "box": [west, south, east, north], "start": "2023-01-01", "end": "2025-06-30",
     "event": "2025-01-08", "pois": [{"name": "...", "lon": ..., "lat": ...}]}

"check" is the date from which to look for change; everything before it is the history that says what is normal
(at least a year, better two). Without it, "event" is used, and without that the last 40% of the series.
Leave out "end" to go up to today. "event", a known date, is only needed for the tests. "pois" are optional points of interest; with
"radius_m" a place such as a village is followed as a whole: how much of its roofed ground has changed. "intact": true marks
a place known to be undamaged; radar takes its level from those.
"per_month" keeps only that many images of each month, the clearest of each part of it: for a slow connection. Raise it later
and run stack.py with --update to add the others.
"buildings" says where building outlines come from: "osm" (OpenStreetMap as it stood on the checking date; complete in
some countries, nearly empty in others) or "microsoft" (Microsoft's footprints found on aerial images; no dates).
"radar" says which Sentinel-1 radar images to use as well (see radar.py).
"signature" names a file in signatures/ (or a path): the kind of change to look for in particular.
"""

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

from rasterio.transform import from_origin
from rasterio.warp import transform, transform_bounds

from .. import protocol

DATA = protocol.REPO_ROOT / "data" / "monitor"
PX = 10.0


@dataclass
class Area:
    name: str
    box: list[float]
    start: str
    end: str | None = None
    event: str | None = None
    check: str | None = None
    signature: str | None = None
    per_month: int | None = None
    buildings: str = "osm"
    radar: dict | None = None
    pois: list[dict] = field(default_factory=list)
    folder: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> "Area":
        a = cls(**json.loads(Path(path).read_text()))
        a.end = a.end or dt.date.today().isoformat()
        return a

    @property
    def dir(self) -> Path:
        return Path(self.folder) if self.folder else DATA / self.name

    def check_from(self, dates) -> dt.date:
        given = self.check or self.event
        return dt.date.fromisoformat(given) if given else dates[int(0.6 * len(dates))]

    @property
    def epsg(self) -> int:
        lon, lat = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1

    @property
    def grid(self) -> tuple[float, float, int, int]:
        """(left, top, height, width): Sentinel-2's own 10 m grid, cut on 20 m lines so that its 20 m bands
        fall on whole pixels and nothing has to be resampled."""
        w, s, e, n = transform_bounds("EPSG:4326", f"EPSG:{self.epsg}", *self.box)
        left, bottom, right, top = w // 20 * 20, s // 20 * 20, -(-e // 20) * 20, -(-n // 20) * 20
        return left, top, round((top - bottom) / PX), round((right - left) / PX)

    @property
    def transform(self):
        left, top, _, _ = self.grid
        return from_origin(left, top, PX, PX)

    def pixels(self, lon, lat) -> tuple[list[float], list[float]]:
        """Fractional (row, column) of points given in longitude and latitude; whole numbers are pixel centres."""
        x, y = transform("EPSG:4326", f"EPSG:{self.epsg}", list(lon), list(lat))
        left, top, _, _ = self.grid
        return [(top - v) / PX - 0.5 for v in y], [(u - left) / PX - 0.5 for u in x]
