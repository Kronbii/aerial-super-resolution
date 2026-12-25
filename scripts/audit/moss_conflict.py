"""Does MOSS (moss_model.py) see which buildings of Khan Younis were destroyed? (25 December 2026)

    tools/heavy.sh python scripts/audit/moss_conflict.py areas/khan_younis.json data/unosat_gaza/points.csv

The licence of MOSS forbids military, intelligence and surveillance uses; this measures damage to civilian buildings, for research.

Decided before the first result was seen:
  images of 4 April to 6 October, the same months in each year: before = 2023, after = 2025, quiet = 2022 against 2023;
  input setting "smooth", as chosen on the Palisades; buildings = mapped outlines (conflict.Buildings);
  destroyed = marked destroyed by 4 April 2025; intact = no damage point within 40 m;
  main measure = how far the building probability fell; second = the share of it that is left (the better one on Eaton);
  main number = AUC over the area, between neighbours (250 m) and at the same size, as for radar.
First question: does it see the buildings of 2023 at all? It was trained in the United States.
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
import moss_model as moss  # noqa: E402
import moss_test  # noqa: E402
from radar_conflict import compare  # noqa: E402
from satsr.monitor import conflict, stack  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402

SETTING, SEEN = "smooth", "2025-04-04"

area = Area.load(sys.argv[1])
p = conflict.points(sys.argv[2], area)
B = conflict.Buildings(area, p, "2023-10-07")
roofs = np.load(area.dir / "buildings.npy")
folder, maps, model = ROOT / "data" / "moss" / area.name, {}, None
folder.mkdir(parents=True, exist_ok=True)
for y in (2022, 2023, 2025):
    f = folder / f"{SETTING}_{y}.npy"
    if not f.exists():                                       # one finished year at a time: goes on after an interruption
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model or moss.load(device)
        np.save(folder / "part.npy", moss_test.draw(model, stack.Stack.open(area), (f"{y}-04-04", f"{y}-10-06"), SETTING, roofs, device))
        (folder / "part.npy").replace(f)
    maps[y] = np.load(f)

seen = int((np.datetime64(SEEN) - conflict.DAY0).astype(int))
over = {y: np.bincount(B.ids.ravel(), np.nan_to_num(m).ravel(), minlength=len(B.kind)) / B.cells for y, m in maps.items()}
drawn = np.bincount(B.ids.ravel(), np.isfinite(maps[2022] + maps[2023] + maps[2025]).ravel(), minlength=len(B.kind)) / B.cells > 0.99
pick = {"destroyed by then": (B.kind == 1) & (B.by > 0) & (B.by <= seen), "destroyed only later": (B.kind == 1) & (B.by > seen),
        "severely damaged": B.kind == 2, "moderately damaged": B.kind == 3, "intact": B.kind == 0}
pick = {k: v & drawn for k, v in pick.items()}
middle = (B.size >= 150) & (B.size <= 400)
left = lambda a, b: -b / np.maximum(a, 0.02)
with rasterio.open(area.dir / "out" / "change.tif") as src:
    optical = src.read(next(i for i, d in enumerate(src.descriptions, 1) if d.startswith("strength in the last")))
rows = {"fall of the building probability": over[2023] - over[2025], "share of it left": left(over[2023], over[2025]),
        "fall, quiet year": over[2022] - over[2023], "share left, quiet year": left(over[2022], over[2023]), "our own measure, last images": B.mean(optical)}
res = dict(area=area.name, setting=SETTING, map_2023=moss_test.match(maps[2023], roofs), buildings={k: int(v.sum()) for k, v in pick.items()},
           probability={k: {y: round(float(np.median(over[y][g])), 3) for y in maps} for k, g in pick.items()},
           seen_before={k: round(float((over[2023][g] > 0.5).mean()), 3) for k, g in pick.items()}, scores={k: compare(B, v, pick, middle) for k, v in rows.items()})

# Looked at after the result. "Intact" turned out a poor yardstick here: MOSS hardly saw those buildings in 2023 (median 0.02 against
# 0.13), and tents and cleared ground surround them. Buildings that were only moderately damaged were seen as well as the destroyed ones,
# so they answer the question that is left: does the map tell destroyed from damaged?
auc = lambda v, a, b: round(moss_test.auc(np.r_[v[a], v[b]], np.r_[np.ones(a.sum(), bool), np.zeros(b.sum(), bool)]), 4)
gone, hurt = pick["destroyed by then"], pick["moderately damaged"]
res["afterwards, destroyed against moderately damaged"] = {}
for t in (0.0, 0.25):
    seen_ones = over[2023] > t
    a, b = gone & seen_ones, hurt & seen_ones
    res["afterwards, destroyed against moderately damaged"][f"probability over {t} in 2023"] = dict(
        buildings=[int(a.sum()), int(b.sum())], before_alone=auc(over[2023], a, b),
        **{k: dict(auc=auc(v, a, b), auc_neighbours=moss_test.near_auc(v[a], B.at[a], v[b], B.at[b])[0]) for k, v in rows.items()},
        lost_two_thirds={k: round(float((over[2025][g & seen_ones] < over[2023][g & seen_ones] / 3).mean()), 3) for k, g in pick.items()},
        lost_two_thirds_quiet_year={k: round(float((over[2023][g & (over[2022] > t)] < over[2022][g & (over[2022] > t)] / 3).mean()), 3) for k, g in pick.items()})
(ROOT / "results" / f"monitor_moss_{area.name}.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "scores"}, indent=1))
for k, v in res["scores"].items():
    print(f"{k:34s}", {g: (x["auc"], x["auc_neighbours"], x["auc_same_size"]) for g, x in v.items() if g != "median"})
print(json.dumps(res["afterwards, destroyed against moderately damaged"], indent=1))
