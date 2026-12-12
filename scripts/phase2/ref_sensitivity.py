"""How much of each method's phase-2 score depends on our choice of reference? On the tiles with
saved outputs, score every method against (a) the protocol's reference, the truth through our sensor
model, and (b) a plain area average of the truth (no simulated blur). CPU only."""
import json, math
from pathlib import Path
import cv2, numpy as np
from satsr.data import load_tile
from satsr.metrics import border_crop, psnr
S = Path("results/samples/fine")
man = {t["file"][:-4] for t in json.loads(Path("satsr/manifests/fine.json").read_text())["tiles"]}
tiles = sorted(d.name for d in S.iterdir() if d.name in man)
methods = ["bicubic", "lanczos", "imdn_div2k", "hat", "hat_l", "liif", "realsr_df2k", "realesrgan", "imdn_mix", "imdn_sat"]
def sharp(img):   # mean gradient magnitude of the grey image
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
print(len(tiles), "tiles:", tiles)
for g in (40, 30, 20, 10):
    rows = {m: [] for m in methods}; sh = {m: [] for m in methods + ["sensor_ref", "area_ref"]}
    for t in tiles:
        truth = load_tile(Path("data/tiles/fine") / f"{t}.png")
        ref_s = cv2.cvtColor(cv2.imread(str(S / t / f"{g}cm" / "reference.png")), cv2.COLOR_BGR2RGB)
        n = ref_s.shape[0]
        ref_a = cv2.resize(truth, (n, n), interpolation=cv2.INTER_AREA)
        b = math.ceil(4 * n / 240)
        sh["sensor_ref"].append(sharp(border_crop(ref_s, b))); sh["area_ref"].append(sharp(border_crop(ref_a, b)))
        for m in methods:
            sr = cv2.cvtColor(cv2.imread(str(S / t / f"{g}cm" / f"{m}.png")), cv2.COLOR_BGR2RGB)
            rows[m].append((psnr(border_crop(sr, b), border_crop(ref_s, b)), psnr(border_crop(sr, b), border_crop(ref_a, b))))
            sh[m].append(sharp(border_crop(sr, b)))
    base = np.array(rows["bicubic"])
    print(f"\n{g} cm   sharpness: sensor reference {np.mean(sh['sensor_ref']):.1f}, area-average reference {np.mean(sh['area_ref']):.1f}")
    print(f"  {'method':12s} {'gain vs sensor ref':>19s} {'gain vs area ref':>17s} {'sharpness':>10s}")
    for m in methods:
        r = np.array(rows[m]); d = (r - base).mean(0)
        print(f"  {m:12s} {d[0]:+19.2f} {d[1]:+17.2f} {np.mean(sh[m]):10.1f}")
