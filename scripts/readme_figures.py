"""The README's comparison figures, from the dashboard's rendered outputs.

    python -m satsr.dashboard            # renders every output first
    python scripts/readme_figures.py     # results/figures/readme/

Each panel is the same ground; pixels are enlarged without smoothing so what the method produced is
what you see. Imagery: Maxar Open Data (CC BY-NC 4.0), NOAA Emergency Response Imagery (public
domain), OpenAerialMap drone mosaics (CC BY 4.0).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "review" / "dashboard" / "img"
OUT = ROOT / "results" / "figures" / "readme"
FONT = [p for p in ("~/.local/share/fonts/ibm-plex/IBMPlexSans-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if Path(p).expanduser().exists()]
FONT_B = [p for p in ("~/.local/share/fonts/ibm-plex/IBMPlexSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
          if Path(p).expanduser().exists()]
BG, INK, MUTE, ACCENT = (24, 24, 24), (236, 236, 236), (160, 160, 160), (79, 163, 255)


def font(size, bold=False):
    f = (FONT_B if bold else FONT) or [None]
    return ImageFont.truetype(str(Path(f[0]).expanduser()), size) if f[0] else ImageFont.load_default()


def load(set_, tile, size, name):
    p = IMG / set_ / tile / ("input.png" if name == "input" else f"{size}/{name}.png")
    a = cv2.imread(str(p))
    if a is None:
        sys.exit(f"missing {p}: run python -m satsr.dashboard first")
    return a[..., ::-1]


def crop(a, frac, box):
    """box = (x, y, w) as fractions of the tile; frac = output side in pixels."""
    h = a.shape[0]
    x, y, w = (round(v * h) for v in box)
    c = a[y:y + w, x:x + w]
    return np.asarray(Image.fromarray(c).resize((frac, frac), Image.NEAREST))


def strip(rows, labels, title, note, path, panel=340, hi=None):
    """rows: list of (row label, [images]); labels: column labels; hi: index of the highlighted column."""
    gap, left, top, bottom, step = 8, 0, 96, 46, panel + 60
    n = len(labels)
    W = left + n * panel + (n - 1) * gap + 2 * 24
    H = top + len(rows) * step - 26 + bottom
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((24, 18), title, font=font(24, True), fill=INK)
    for r, (rlab, imgs) in enumerate(rows):
        y = top + r * step
        for c, a in enumerate(imgs):
            x = 24 + c * (panel + gap)
            im.paste(Image.fromarray(a), (x, y))
            if c == hi:
                d.rectangle([x - 3, y - 3, x + panel + 2, y + panel + 2], outline=ACCENT, width=3)
            d.text((x, y + panel + 7), labels[c], font=font(15, c == hi), fill=ACCENT if c == hi else INK)
        if rlab:
            d.text((24, y - 24), rlab, font=font(14), fill=MUTE)
    d.text((24, H - 30), note, font=font(13), fill=MUTE)
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=90)
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


def real_figure():
    size, cols = "20cm", ["input", "bicubic", "hat", "imdn_p2c", "reference"]
    labels = ["Satellite input, 50 cm", "Bicubic", "HAT, pretrained", "This project (imdn_p2c)", "Aircraft photo, the truth"]
    rows = []
    for tile, box, lab in (("helene_06715D00_278100_3923760", (0.12, 0.08, 0.66), "North Carolina after Hurricane Helene, Oct 2024: WorldView-2 against a NOAA aircraft photo at 15 cm"),
                           ("la_fires_0C12B000_349260_3768060", (0.0, 0.0, 0.66), "Los Angeles after the January 2025 fires: WorldView-2 against a NOAA aircraft photo at 7.5 cm")):
        rows.append((lab, [crop(load("real_test", tile, size, n), 340, box) for n in cols]))
    strip(rows, labels, "50 cm satellite to 20 cm, on real imagery the model never saw",
          "Real test pairs: a satellite image and an aircraft photo of the same ground, days apart. Pixels enlarged without smoothing. "
          "Imagery: Maxar Open Data (CC BY-NC 4.0), NOAA (public domain).", OUT / "real_compare.jpg", hi=3)


def drone_figure():
    size, cols = "10cm", ["input", "bicubic", "hat", "imdn_p2c", "reference"]
    labels = ["Input, 50 cm", "Bicubic", "HAT, pretrained", "This project (imdn_p2c)", "Drone photo, the truth"]
    rows = []
    for tile, box, lab in (("rehovot_5c3fb2_670920_3531840", (0.3, 0.3, 0.33), "Rehovot, drone mosaic 5 cm"),
                           ("goynuk_9920d0_281280_4058880", (0.35, 0.25, 0.33), "Göynük, drone mosaic 5 cm")):
        rows.append((lab, [crop(load("sim_test", tile, size, n), 340, box) for n in cols]))
    strip(rows, labels, "50 cm to 10 cm (x5) on held-out drone imagery",
          "Drone mosaics shrunk to 50 cm by a model of the satellite sensor, then enhanced; places never used in training. "
          "Imagery: OpenAerialMap (CC BY 4.0).", OUT / "drone_compare.jpg", hi=3)


def swipe_gif():
    tile, box, size = "helene_06715D00_278100_3923760", (0.0, 0.0, 1.0), "20cm"
    a = crop(load("real_test", tile, size, "bicubic"), 480, box)
    b = crop(load("real_test", tile, size, "imdn_p2c"), 480, box)
    frames = []
    xs = list(np.linspace(0.12, 0.88, 22)) + [0.88] * 6 + list(np.linspace(0.88, 0.12, 22)) + [0.12] * 6
    for f in xs:
        x = round(f * 480)
        c = np.concatenate([a[:, :x], b[:, x:]], axis=1).copy()
        c[:, max(0, x - 1):x + 1] = 255
        im = Image.fromarray(c)
        d = ImageDraw.Draw(im)
        for txt, tx in (("Bicubic", 10), ("This project", 480 - 10 - d.textlength("This project", font=font(16, True)))):
            d.rectangle([tx - 6, 8, tx + d.textlength(txt, font=font(16, True)) + 6, 34], fill=(0, 0, 0))
            d.text((tx, 10), txt, font=font(16, True), fill=INK)
        frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
    p = OUT / "swipe.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    print(f"wrote {p} ({p.stat().st_size // 1024} KB)")




def website_plates(tile="helene_06715D00_278100_3923760"):
    """Text-free split plates for the website: left the 50 cm input, right imdn_p2c at 20 cm, same ground,
    nearest-neighbour enlargement, a 4 px dark seam down the middle."""
    inp, out = load("real_test", tile, None, "input"), load("real_test", tile, "20cm", "imdn_p2c")
    n_in, n_out = inp.shape[0], out.shape[0]          # 120 px at 0.5 m, 300 px at 0.2 m: the same 60 m
    for W, H, name in ((800, 800, "aerial_header_800.png"), (1600, 1000, "aerial_card_1600x1000.png")):
        # ground window: the whole 60 m tile wide, cropped to the plate's aspect, centred
        gw, gh = (1.0, H / W) if W >= H else (W / H, 1.0)
        x0, y0 = (1 - gw) / 2, (1 - gh) / 2
        def view(a, n):
            c = a[round(y0 * n):round((y0 + gh) * n), round(x0 * n):round((x0 + gw) * n)]
            return np.asarray(Image.fromarray(c).resize((W, H), Image.NEAREST))
        a, b = view(inp, n_in), view(out, n_out)
        plate = np.concatenate([a[:, :W // 2], b[:, W // 2:]], axis=1)
        plate[:, W // 2 - 2:W // 2 + 2] = (0x0d, 0x10, 0x0e)
        p = ROOT / "results" / "figures" / "web" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(plate).save(p, optimize=True)
        print(f"wrote {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    real_figure()
    drone_figure()
    swipe_gif()
    website_plates()
