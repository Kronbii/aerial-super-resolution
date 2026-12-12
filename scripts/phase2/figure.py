"""Phase-2 figure: one Nahariya scene, 0.5 m input taken to 0.3, 0.2 and 0.1 m by four methods, with the reference."""
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
S = Path("results/samples/fine/nahariya_1b72a6_695040_3653880")
Fd = "/usr/share/fonts/truetype/lato/"
f_t, f_s = ImageFont.truetype(Fd + "Lato-Bold.ttf", 28), ImageFont.truetype(Fd + "Lato-Regular.ttf", 17)
f_c, f_d = ImageFont.truetype(Fd + "Lato-Bold.ttf", 18), ImageFont.truetype(Fd + "Lato-Regular.ttf", 13)
INK, MUTED = (25, 30, 38), (95, 102, 112)
cols = [("input", "50 cm input", "what the satellite delivers"), ("bicubic", "Bicubic", "plain resize"),
        ("hat", "HAT", "best general model, off the shelf"), ("realesrgan", "Real-ESRGAN", "generative, off the shelf"),
        ("imdn_sat", "IMDN, tuned", "trained on satellite-like blur"), ("reference", "Reference", "a real sensor at this pixel size")]
rows = [(30, "30 cm", "×1.67"), (20, "20 cm", "×2.5"), (10, "10 cm", "×5")]
P, G, L, M = 360, 6, 110, 26
X0, Y0, GROUND = 48.0, 62.0, 36.0            # crop: top-left in metres inside the 120 m tile, 36 m across
def crop(img, gsd_cm):
    px = 100 / gsd_cm
    a, b, n = round(Y0 * px), round(X0 * px), round(GROUND * px)
    return cv2.resize(img[a:a + n, b:b + n], (P, P), interpolation=cv2.INTER_NEAREST)
W = M * 2 + L + len(cols) * (P + G) - G
H = 150 + len(rows) * (P + G) - G + 64
c = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(c)
d.text((M, 20), "From 50 cm pixels to 30, 20 and 10 cm", fill=INK, font=f_t)
d.text((M, 58), "Nahariya, 8 km south of the Lebanese border. One 36 m × 36 m area. The 50 cm input is simulated from a 5 cm drone image.", fill=MUTED, font=f_s)
for i, (_, n, s) in enumerate(cols):
    x = M + L + i * (P + G)
    d.text((x + (P - d.textlength(n, font=f_c)) / 2, 100), n, fill=INK, font=f_c)
    d.text((x + (P - d.textlength(s, font=f_d)) / 2, 124), s, fill=MUTED, font=f_d)
for r, (g, n, s) in enumerate(rows):
    y = 150 + r * (P + G)
    d.text((M, y + P / 2 - 22), n, fill=INK, font=f_c); d.text((M, y + P / 2 + 2), s, fill=MUTED, font=f_s)
    for i, (k, _, _) in enumerate(cols):
        im = cv2.cvtColor(cv2.imread(str(S / f"{g}cm" / f"{k}.png")), cv2.COLOR_BGR2RGB)
        c.paste(Image.fromarray(crop(im, 50 if k == "input" else g)), (M + L + i * (P + G), y))
d.multiline_text((M, H - 54), "Drone imagery: OpenAerialMap, CC BY 4.0. Every panel is shown at its own pixel size, without smoothing. "
                 "Reference: the 5 cm truth through the same sensor model at the target pixel size.\nReal-ESRGAN draws texture that is not in the scene; "
                 "the tuned model was trained on this same simulated blur, so its lead here is an upper bound, not a forecast for real imagery.", fill=MUTED, font=f_d, spacing=5)
out = Path("results/figures/fine_nahariya_30_20_10cm.jpg"); c.save(out, quality=92); print(out, c.size)
