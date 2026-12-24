"""True-detail gain over bicubic with 95% intervals that count images, from the stored benchmark results.

    python scripts/audit/true_detail_gains.py [fine_real|fine] [target_gsd_m]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from satsr import protocol  # noqa: E402
from satsr.fidelity import cluster_ci  # noqa: E402

tag, gsd = (sys.argv[1:] + ["fine_real", "0.2"][len(sys.argv) - 1:])[:2]
rec = {}
for line in open(protocol.RESULTS_DIR / "partial" / f"{tag}.jsonl"):
    r = json.loads(line)
    if r["target_gsd_m"] == float(gsd) and r.get("measures") == 2:
        rec[r["method"]] = {t["file"]: t for t in r["per_tile"]}
base = rec["bicubic"]
print(tag, gsd, "m; gain in Fourier ring correlation x 1000, one value per satellite image or place")
for m, tiles in rec.items():
    row = []
    for k in ("true_near", "true_beyond"):
        by = defaultdict(list)
        for f, t in tiles.items():
            by[t.get("cluster", t["place"])].append(t[k] - base[f][k])
        mean, lo, hi, _ = cluster_ci(by)
        row.append(f"{mean * 1000:+6.1f} [{lo * 1000:+6.1f}, {hi * 1000:+6.1f}]")
    q = lambda k: np.mean([t[k] for t in tiles.values()])
    print(f"{m:15} near {row[0]}  beyond {row[1]}  lost {q('lost'):5.1f} invented {q('invented'):4.1f} lpips {q('lpips'):.3f}")
