"""Independent check of two audit claims about the phase-1 real-input test:
(1) the real x4 inputs are shifted against their references; (2) the tuned model's lead differs by city."""
import json
import cv2, numpy as np
from satsr import protocol
from satsr.data import load_tile
from satsr.degrade import degrade
from satsr.metrics import border_crop, psnr
from satsr.realpairs import load_lr
tiles = json.loads((protocol.MANIFEST_DIR / "test.json").read_text())["tiles"]
pick = tiles[::3]                       # 15 tiles spread over the set
def shift_of(a, b):
    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (a, b))
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb, cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F))
    return dx, dy
def moved(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
rows = []
for t in pick:
    hr = load_tile(protocol.DATA_DIR / "tiles/test" / t["file"])
    out = {}
    for name, lr in (("real", load_lr("test", 4, t)), ("sim", degrade(hr, 4, "sensor"))):
        up = cv2.resize(lr, (1000, 1000), interpolation=cv2.INTER_CUBIC)
        dx, dy = shift_of(up, hr)
        p0 = psnr(border_crop(up, 8), border_crop(hr, 8))
        p1 = psnr(border_crop(moved(up, dx, dy), 8), border_crop(hr, 8))
        out[name] = (dx, dy, p1 - p0)
    rows.append((t["event"][:7], t["catalog_id"][-6:], *out["real"], *out["sim"]))
    print(f"{rows[-1][0]} {rows[-1][1]}  real dx {out['real'][0]:+.2f} dy {out['real'][1]:+.2f} px, PSNR recovered {out['real'][2]:+.2f} dB | sim dx {out['sim'][0]:+.2f} dy {out['sim'][1]:+.2f}, {out['sim'][2]:+.2f} dB")
a = np.array([r[2:] for r in rows])
print(f"mean real: dx {a[:,0].mean():+.2f} dy {a[:,1].mean():+.2f} px (HR pixels), recovered {a[:,2].mean():+.2f} dB; simulated control: dx {a[:,3].mean():+.2f} dy {a[:,4].mean():+.2f}, {a[:,5].mean():+.2f} dB")
d = json.load(open("results/benchmark_test.json"))
def per(m, s=4, deg="real_ms"):
    r = next(x for x in d["quality"] if x["method"] == m and x["scale"] == s and x["degradation"] == deg)
    return {t["file"]: (t["event"], t["psnr"]) for t in r["per_tile"]}
for other in ("hat", "swinir", "imdn_div2k", "bicubic"):
    A, B = per("imdn_mix"), per(other)
    by = {}
    for f, (ev, p) in A.items(): by.setdefault(ev[:7], []).append(p - B[f][1])
    print(f"imdn_mix - {other:10s} real x4: " + ", ".join(f"{k} {np.mean(v):+.2f} dB (n={len(v)})" for k, v in by.items()))
