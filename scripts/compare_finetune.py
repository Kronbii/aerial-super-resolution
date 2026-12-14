"""Side-by-side sheet: imdn_p2 before and after the real-pair fine-tune, on real test tiles.

    python -m satsr.dashboard --methods imdn_p2r     # renders the outputs first
    python scripts/compare_finetune.py               # results/figures/finetune_compare.jpg

Real test tiles (satellite input against the aerial photo, aligned), 20 cm output, pixels enlarged without
smoothing. Tiles chosen before looking at either model's output: two per scene type across both events.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_figures import OUT, crop, load, strip  # noqa: E402

TILES = [
    ("helene_06715D00_278100_3923760", (0.1, 0.1, 0.6), "Helene: mobile homes and a road"),
    ("helene_06715D00_278820_3925440", (0.15, 0.25, 0.6), "Helene: pool, houses, cars"),
    ("helene_06516200_398520_3946200", (0.2, 0.2, 0.6), "Helene: houses among trees"),
    ("la_fires_0C12B000_349260_3768060", (0.0, 0.0, 0.6), "LA fires: an intact house beside a burned one"),
    ("la_fires_0C675C00_364440_3767220", (0.2, 0.2, 0.6), "LA fires: an intact suburban street"),
    ("la_fires_40277500_356100_3770940", (0.2, 0.2, 0.6), "LA fires: houses and a street"),
]


def main():
    cols = ["input", "bicubic", "imdn_p2", "imdn_p2r", "imdn_p2c", "reference"]
    labels = ["Satellite input, 50 cm", "Bicubic", "imdn_p2 (default)", "Real pairs, plain", "Real pairs, input-tied",
              "Aircraft photo"]
    rows = [(lab, [crop(load("real_test", t, "20cm", n), 260, box) for n in cols]) for t, box, lab in TILES]
    strip(rows, labels, "imdn_p2 and two real-pair fine-tunes, 50 cm to 20 cm on real test tiles",
          "Real test pairs (Maxar Open Data CC BY-NC 4.0, NOAA public domain). Pixels enlarged without smoothing.",
          OUT.parent / "finetune_compare.jpg", panel=260, hi=4)


if __name__ == "__main__":
    main()
