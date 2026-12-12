"""Measure the real-pair offset (satsr/align.py) on every phase-1 test and val tile at x4, and the
median per satellite image. Writes satsr/manifests/realpairs_offsets.json. CPU only."""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from satsr import protocol
from satsr.align import offset_hr
from satsr.data import load_tile
from satsr.realpairs import load_lr

out = {"method": "satsr/align.py offset_hr on x4 inputs; per image, the median over its tiles", "scale": 4,
       "units": "HR pixels (0.5 m): the move (right, down) of the upscaled input that best matches the reference",
       "tiles": {}, "images": {}}
for split in sys.argv[1:] or ["test", "val"]:
    tiles = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())["tiles"]
    per = defaultdict(list)
    for t in tiles:
        hr = load_tile(protocol.DATA_DIR / "tiles" / split / t["file"])
        dx, dy, g = offset_hr(load_lr(split, 4, t), hr, 4)
        out["tiles"][t["file"]] = {"split": split, "catalog_id": t["catalog_id"], "dx": dx, "dy": dy, "db": g}
        per[t["catalog_id"]].append((dx, dy, g))
        print(f"{split} {t['catalog_id']} dx {dx:+.2f} dy {dy:+.2f} recovered {g:+.2f} dB", flush=True)
    for cid, v in per.items():
        a = np.array(v)
        out["images"][cid] = {"split": split, "n": len(v), "dx": round(float(np.median(a[:, 0])), 3),
                              "dy": round(float(np.median(a[:, 1])), 3),
                              "spread_px": round(float(np.median(np.hypot(a[:, 0] - np.median(a[:, 0]), a[:, 1] - np.median(a[:, 1])))), 3)}
import os
out_path = os.environ.get("OFFSETS_OUT") or str(protocol.MANIFEST_DIR / "realpairs_offsets.json")
Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
for cid, v in out["images"].items():
    print(f"image {cid} ({v['split']}, {v['n']} tiles): dx {v['dx']:+.2f} dy {v['dy']:+.2f} HR px, spread {v['spread_px']:.2f}")
