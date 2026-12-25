"""What a particular change looks like in the ten bands, and how to look for it.

Strength alone (detect.py) says that something changed, not what: a new white roof scores higher than a burned
house. A signature is the average change of a few labelled examples, in reflectance. Looking for it means scoring
each departure along that direction, after turning the direction away from the changes that happen in the area
anyway (a matched filter, or Fisher's discriminant). Ten labelled buildings are enough (results/monitor_*.md).

    python -m satsr.monitor.signature areas/x.json examples.csv 2025-01-08 satsr/monitor/signatures/name.json

learns one from examples.csv (columns lon, lat) that changed on or shortly before the given date, for instance
buildings marked on a single 50 cm image. Name the file in the area's "signature" field to use it.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .stack import BANDS


def direction(change: np.ndarray, white: np.ndarray, clutter: np.ndarray, shrink: float = 0.1) -> np.ndarray:
    """The direction to score departures along. change: a signature (band,), in reflectance. clutter (n, 10):
    departures seen in quiet times, in the area's units. Scaled so that clutter scores have spread 1."""
    c = np.cov(clutter.T)
    c = (1 - shrink) * c + shrink * np.trace(c) / len(c) * np.eye(len(c))
    w = np.linalg.solve(c, white @ change)
    return w / np.sqrt(w @ c @ w)


def matcher(change: np.ndarray, white: np.ndarray, clutter: np.ndarray, shrink: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """direction() and what it takes to tell resemblance from mere size, both for departures in reflectance, so that
    they hold for any model of the area: (weights (band,), everyday changes' inverse covariance (band, band)).
    With w and Q, a departure x scores w @ x, and its likeness to the signature is w @ x / sqrt(x @ Q @ x), 1 = the same
    mixture of colours, 0 = unrelated. Without it a new white roof, being a huge change, would pass as a burned house."""
    c = np.cov(clutter.T)
    c = (1 - shrink) * c + shrink * np.trace(c) / len(c) * np.eye(len(c))
    return white.T @ direction(change, white, clutter, shrink), white.T @ np.linalg.inv(c) @ white


def average(z: np.ndarray, white: np.ndarray) -> np.ndarray:
    """The signature of labelled examples: their mean departure z (n, 10), turned back into reflectance."""
    return np.linalg.solve(white, np.nanmean(z, 0))


def load(path: str | Path) -> np.ndarray:
    d = json.loads(Path(path).read_text())
    return np.array([d["change"][b] for b in BANDS])


def on_buildings(path: str | Path) -> bool:
    """Whether the signature is about buildings: then it only means something where one stood."""
    return json.loads(Path(path).read_text()).get("where") == "buildings"


def label(path: str | Path) -> str:
    return json.loads(Path(path).read_text()).get("label") or Path(path).stem.replace("_", " ")


def save(path: str | Path, change: np.ndarray, note: str, where: str = "anywhere", label: str | None = None) -> None:
    label = label or Path(path).stem.replace("_", " ")          # what the report calls it
    Path(path).write_text(json.dumps(dict(label=label, note=note, where=where, change={b: round(float(v), 5) for b, v in zip(BANDS, change)}), indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("area", "examples", "date", "out"):
        ap.add_argument(k)
    ap.add_argument("--buildings", action="store_true", help="the examples are buildings: look only where buildings are mapped")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from . import correct, series
    from .area import Area
    from .stack import build
    area = Area.load(a.area)
    s = build(area)
    with open(a.examples) as f:
        rows = list(csv.DictReader(f))
    r, c = area.pixels([float(q["lon"]) for q in rows], [float(q["lat"]) for q in rows])
    before = np.array([i for i, d in enumerate(s.dates) if str(d) < a.date])
    after = np.array([i for i, d in enumerate(s.dates) if str(d) >= a.date])
    got = series.extract(*correct.align(s), s.dates, np.array(r), np.array(c), before, after[:12], a.device)
    save(a.out, average(got.lasting(3)[0], got.white), f"{len(rows)} examples in {area.name}, {a.date}", "buildings" if a.buildings else "anywhere")
    print(f"wrote {a.out}")
