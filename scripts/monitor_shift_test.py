"""What is undoing the shifts between dates worth? The detector on the same area with the shifts corrected, left in,
and with extra random shifts of 0.5 pixel (5 m) per date left in, as images of other sensors or older processing have.

    tools/heavy.sh python scripts/monitor_shift_test.py areas/palisades.json
"""
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.simplefilter("ignore")
from satsr import protocol  # noqa: E402
from satsr.monitor import bench, correct  # noqa: E402
from satsr.monitor.area import Area  # noqa: E402
from satsr.monitor.stack import Stack  # noqa: E402

area = Area.load(sys.argv[1])
s, b = Stack.open(area), bench.Buildings(area)
true = np.array([r[1:] for r in json.loads((area.dir / "shifts.json").read_text())])
print(f"shifts found: median {np.median(np.hypot(*true.T)) * 10:.1f} m, 9 in 10 under {np.percentile(np.hypot(*true.T), 90) * 10:.1f} m, largest {np.hypot(*true.T).max() * 10:.1f} m", flush=True)
extra = np.random.default_rng(0).normal(0, 0.5 / np.sqrt(2), true.shape)
out = {}
for name, left_in in (("corrected", None), ("left in", true * 0), ("left in, plus 0.5 pixel of error", -extra)):
    if left_in is None:
        aligned, ok = correct.align(s)
    else:                                       # move() undoes a shift, so moving by -e adds an error e
        tmp = Area(area.name, area.box, area.start, area.end, area.event, folder=area.dir / "shift_test")
        shutil.rmtree(tmp.dir, ignore_errors=True)
        tmp.dir.mkdir()
        correct.shifts = lambda _, v=left_in: v
        aligned, ok = correct.align(Stack(tmp, s.dates, s.b10, s.b20, s.clear, s.info))
    got = bench.maps(aligned, ok, s.dates, area.event, "cuda" if torch.cuda.is_available() else "cpu", detectors=("history", "last pair"), windows=("1", "all"))
    out[name] = {f"{k}, {w}": dict(auc=bench.auc(b.value(m), b.gone), beside=bench.auc(b.value(m)[b.beside], b.gone[b.beside])) for (k, w), m in got.items()}
    print(name, {k: (round(v["auc"], 3), round(v["beside"], 3)) for k, v in out[name].items()}, flush=True)
    del aligned, ok
shutil.rmtree(area.dir / "shift_test", ignore_errors=True)
(protocol.RESULTS_DIR / f"monitor_shift_{area.name}.json").write_text(json.dumps(out, indent=1) + "\n")
