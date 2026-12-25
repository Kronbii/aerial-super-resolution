"""Radar and MOSS on the same buildings of Khan Younis (25 December 2026). Everything here was looked at AFTER the two
fixed tests (radar_conflict.py, moss_conflict.py), to see what they are worth in practice; confirm it on another town.

    tools/heavy.sh python scripts/audit/radar_and_moss.py areas/khan_younis.json data/unosat_gaza/points.csv

The sum of the two needs no tuning: each is turned into ranks over all buildings, and the ranks are added.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from radar_conflict import near_auc  # noqa: E402
from satsr.monitor import conflict  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.bench import auc  # noqa: E402

area = Area.load(sys.argv[1])
p = conflict.points(sys.argv[2], area)
B = conflict.Buildings(area, p, "2023-10-07")
seen = int((np.datetime64("2025-04-04") - conflict.DAY0).astype(int))
over = {y: np.bincount(B.ids.ravel(), np.nan_to_num(np.load(ROOT / f"data/moss/{area.name}/smooth_{y}.npy")).ravel(), minlength=len(B.kind)) / B.cells for y in (2023, 2025)}
known = B.kind >= 0
rank = lambda v: np.where(known, np.searchsorted(np.sort(v[known]), v) / known.sum(), 0)
radar = B.mean(np.load(area.dir / "out" / "radar.npy"))
left = -over[2025] / np.maximum(over[2023], 0.02)
scores = {"radar": radar, "MOSS, share left": left, "both": rank(radar) + rank(left)}
G = {"destroyed": (B.kind == 1) & (B.by > 0) & (B.by <= seen), "severely damaged": B.kind == 2, "moderately damaged": B.kind == 3, "intact": B.kind == 0}
out = {}
for some, s in (("all buildings", known), ("buildings MOSS saw in 2023 (over 0.25)", over[2023] > 0.25)):
    out[some] = dict(buildings={k: int((g & s).sum()) for k, g in G.items()})
    for name, v in scores.items():
        a, r = v[G["destroyed"] & s], {}
        for other in ("intact", "moderately damaged"):
            b = v[G[other] & s]
            limit = np.percentile(b, 95)
            r[f"against {other}"] = dict(auc=round(auc(np.r_[a, b], np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]), 3), auc_neighbours=round(near_auc(a, B.at[G["destroyed"] & s], b, B.at[G[other] & s])[0], 3),
                                         destroyed_found_when_5_percent_of_these_are_flagged=round(float((a > limit).mean()), 3), severely_damaged_flagged=round(float((v[G["severely damaged"] & s] > limit).mean()), 3))
        out[some][name] = r
        print(some, "|", name, "|", json.dumps(r), flush=True)
# place by place: does the share of flagged buildings follow the share destroyed?
cell = (B.at[:, 0] // 25).astype(int) * 1000 + (B.at[:, 1] // 25).astype(int)
limit, rows = np.percentile(radar[G["intact"]], 95), []
for c in np.unique(cell[known]):
    m = known & (cell == c)
    if m.sum() >= 25:
        rows.append(((B.kind[m] == 1).mean(), (radar[m] > limit).mean(), left[m].mean()))
x = np.argsort(np.argsort(np.array(rows), 0), 0)
out["by cells of 250 m"] = dict(cells=len(rows), rank_correlation_with_the_share_destroyed=dict(radar=round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3), moss=round(float(np.corrcoef(x[:, 0], x[:, 2])[0, 1]), 3)))
print(out["by cells of 250 m"])
(ROOT / "results" / f"monitor_radar_and_moss_{area.name}.json").write_text(json.dumps(out, indent=1) + "\n")
