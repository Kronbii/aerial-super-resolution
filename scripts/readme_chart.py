"""README chart: detail lost against detail invented, one dot per method, on the real test pairs.

    python scripts/readme_chart.py      # results/figures/readme/fidelity_20cm.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SURFACE, INK, MUTE, GRID = "#191919", "#efefef", "#9c9c9c", "#2c2c2c"
OURS, GAN, OTHER = "#338ced", "#e76624", "#7a7a7a"     # validated on the dark surface (dataviz palette)
NAMES = {"imdn_p2c": "This project (default)", "imdn_p2": "Synthetic training only", "imdn_mix": "Phase 1",
         "bicubic": "Bicubic",
         "hat": "HAT", "hat_l": "HAT-L", "liif": "LIIF", "realesrgan": "Real-ESRGAN (GAN)", "swinir": "SwinIR",
         "realsr_df2k": "Real-SR", "hat_p2": "HAT retrained here"}


def main(target=0.2):
    for f in font_manager.findSystemFonts():
        if "IBMPlexSans-Regular" in f:
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = "IBM Plex Sans"
    r = json.loads((ROOT / "results" / "fine_real.json").read_text())
    rows = [x for x in r["results"] if x["target_gsd_m"] == target]
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for x in rows:
        n, m = x["method"], x["mean"]
        if n == "imdn_p2r":
            continue          # the shadow-lifting experiment: in the results tables, not worth a dot here
        col = OURS if n in ("imdn_p2c", "imdn_p2", "imdn_mix", "imdn_sat", "imdn_real", "hat_p2") else GAN if n == "realesrgan" else OTHER
        big = n == "imdn_p2c"
        ax.scatter(m["lost"], m["invented"], s=170 if big else 90 if col != OTHER else 55, color=col,
                   edgecolor=INK if big else SURFACE, linewidth=2, zorder=3)
        if n in NAMES:
            dx, ha = (1.2, "left")
            if n in ("hat", "swinir", "hat_l"):
                continue          # these sit on top of each other next to bicubic; one label covers them
            label = NAMES[n] + (", SwinIR, DAT, HAT-L" if n == "liif" and False else "")
            dy = -0.2 if n == "realsr_df2k" else 0.07
            ax.annotate(label, (m["lost"], m["invented"]), xytext=(m["lost"] + dx, m["invented"] + dy), ha=ha,
                        color=INK if col != OTHER else MUTE, fontsize=10, zorder=4)
    hat = next(x for x in rows if x["method"] == "hat")["mean"]
    ax.annotate("HAT, SwinIR, DAT, HAT-L (pretrained)", (hat["lost"], hat["invented"]), xytext=(hat["lost"] - 2, 0.12),
                ha="right", color=MUTE, fontsize=10, arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.8))
    ax.set_xlabel("Real detail lost, per 100 detail pixels of the aircraft photo  (lower is better)", color=MUTE, fontsize=10)
    ax.set_ylabel("Detail invented  (lower is better)", color=MUTE, fontsize=10)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTE, labelsize=9, length=0)
    ax.text(0.01, 1.07, "Real detail back, little invented: 50 cm satellite to 20 cm, 65 real test tiles", transform=ax.transAxes,
            color=INK, fontsize=12.5, fontweight="normal")
    ax.text(0.01, 1.02, "One dot per method; bottom left is best. The big pretrained models barely move from bicubic.", transform=ax.transAxes,
            color=MUTE, fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, label=l)
               for c, l in ((OURS, "Trained in this project"), (GAN, "GAN"), (OTHER, "Interpolation and pretrained models"))]
    leg = ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout()
    out = ROOT / "results" / "figures" / "readme" / "fidelity_20cm.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
