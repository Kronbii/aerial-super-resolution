"""Render results/benchmark.json as Markdown.

    python -m satsr.report                       # every results/benchmark_*.json -> .md
    python -m satsr.report results/benchmark_test.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from . import protocol
from .fidelity import cluster_ci

COLS = [("psnr", "PSNR (dB)", 2), ("ssim", "SSIM", 4), ("lpips", "LPIPS ↓", 4),
        ("ergas", "ERGAS ↓", 2), ("sam", "SAM (°) ↓", 2), ("lr_psnr", "LR-consistency PSNR (dB)", 2)]


def image_of(file: str) -> str:
    """The satellite image (catalog id) a tile comes from; tile files are <n>_<catalog id>_..."""
    parts = file.split("_")
    return parts[1] if len(parts) > 2 else file


def paired_gain(row: dict, base: dict, key: str = "psnr") -> str:
    """Gain over base averaged per satellite image, with a 95% interval that resamples images:
    tiles of one image are not independent (NEXT_STEPS.md, E3). Formatted for a table cell."""
    by_file = {t["file"]: t[key] for t in base["per_tile"]}
    by: dict[str, list[float]] = {}
    for t in row["per_tile"]:
        if t["file"] in by_file and not (math.isnan(t[key]) or math.isnan(by_file[t["file"]])):
            by.setdefault(image_of(t["file"]), []).append(t[key] - by_file[t["file"]])
    m, lo, hi, k = cluster_ci(by)
    nd = 3 if key.startswith("b_") else 2
    return f"{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def empty_masks_as_nan(rows: list[dict]) -> None:
    """Older results scored precision as 1.0 when an output's mask was empty (no buildings at all).
    Precision is undefined there: set it to NaN (an empty mask has F1 0 and precision 1)."""
    for r in rows:
        tiles = r.get("per_tile", [])
        for t in tiles:
            if t.get("b_precision") == 1.0 and t.get("b_f1") == 0.0:
                t["b_precision"] = float("nan")
        v = [t["b_precision"] for t in tiles if "b_precision" in t]
        if v:
            r["mean"]["b_precision"] = float(np.nanmean(v)) if not all(math.isnan(x) for x in v) else float("nan")
            r["mean"]["empty_tiles"] = int(sum(math.isnan(x) for x in v))


DETECTOR_TITLES = {
    "hr": "Detector for real 0.5 m images",
    "robust": "Detector trained on real and blurred images",
}


def buildings_section(res: dict, label: dict) -> list[str]:
    rows, refs = res.get("buildings") or [], res.get("buildings_reference") or {}
    if not rows or not refs:
        return []
    empty_masks_as_nan(rows)
    if "kind" in refs:                      # older results: one detector, one reference record
        refs = {"hr": refs}
    b = res["protocol"].get("buildings", protocol.BUILDINGS)
    classes = list(b["size_classes_m2"])
    descr = b.get("detectors") or {"hr": b.get("detector", "")}

    def cls(c):
        lo, hi = b["size_classes_m2"][c]
        return f"{c} ({lo}-{hi} m²)" if hi else f"{c} (≥{lo} m²)"

    lines = [
        "## Building detection on the outputs", "",
        "Can the buildings still be found? Each frozen building detector runs on every output and on the real "
        "0.5 m image of the same tile; its mask on the real image is the reference. **Mask F1** compares the "
        "output's building mask with that reference, pixel by pixel. **Outlined** is the share of footprints the "
        "detector outlines on the real image that it still outlines on the output: its mask covers the footprint "
        "and stays mostly off the ground within 4 m of it, so a blob over a whole block does not count. "
        "**Invented** counts building-sized "
        "regions (≥20 m²) the detector reports on the output where the real image has none. Full definitions: "
        "`protocol.BUILDINGS`.", "",
    ]
    for det in [d for d in ("hr", "robust") if d in refs] + [d for d in refs if d not in ("hr", "robust")]:
        sel_det = [r for r in rows if r.get("detector", "hr") == det]
        if not sel_det:
            continue
        rm = refs[det]["mean"]
        lines += [f"### {DETECTOR_TITLES.get(det, det)} (`{det}`)", "", descr.get(det, "") + ".", "",
                  f"On the real tiles it matches the footprints with F1 {rm['detector_f1_vs_footprints']:.2f} (the "
                  "footprints miss some buildings, so this understates it) and outlines "
                  + ", ".join(f"{rm['visible_' + c]} of {rm['footprints_' + c]} {c}" for c in classes)
                  + " footprints: the buildings an output is asked to keep outlined. Median footprint offset corrected: "
                  f"{rm['median_shift_m']:.1f} m.", ""]
        for deg in dict.fromkeys(r["degradation"] for r in sel_det):
            title = "real satellite inputs" if res["protocol"]["degradations"][deg].get("real") else f"{deg} degradation"
            for s in sorted({r["scale"] for r in sel_det if r["degradation"] == deg}):
                sel = [r for r in sel_det if r["degradation"] == deg and r["scale"] == s]
                base = next((r for r in sel if r["method"] == "bicubic"), None)
                lines += [f"#### x{s}, {title} (`{deg}`), `{det}` detector", "",
                          "| Method | Mask F1 | Precision | Recall | "
                          + " | ".join(f"Outlined: {cls(c)}" for c in classes)
                          + " | Invented per km² ↓ | Mask F1 gain vs bicubic (95% CI, by image) |",
                          "|:---|" + "---:|" * (len(classes) + 5)]
                for r in sel:
                    m = r["mean"]
                    gain = "-" if base is None or r is base else paired_gain(r, base, "b_f1")
                    prec = "-" if math.isnan(m["b_precision"]) else f"{m['b_precision']:.3f}" + (f" ({m['empty_tiles']} empty)" if m.get("empty_tiles") else "")
                    lines.append(f"| {label.get(r['method'], r['method'])} | {m['b_f1']:.3f} | {prec} | "
                                 f"{m['b_recall']:.3f} | " + " | ".join(f"{m['recall_' + c]:.2f}" for c in classes)
                                 + f" | {m['invented_per_km2']:.1f} | {gain} |")
                lines.append("")
    return lines


def render(res: dict) -> str:
    q = res["quality"]
    methods = res["methods"]
    label = {k: v["label"] for k, v in methods.items()}
    env = res["env"]
    lines = [
        "# Benchmark results",
        "",
        f"Protocol v{res['protocol_version']} (`satsr/protocol.py`), `{res['command']}`, commit "
        f"`{env.get('commit')}`{' (uncommitted changes)' if env.get('dirty') else ''}, {res['generated_utc']}.",
        "",
        f"**Test set `{res['split']}`:** {res['n_tiles']} tiles of {protocol.TILE}x{protocol.TILE} px at "
        f"{protocol.HR_GSD_M} m from {res.get('source', protocol.SOURCE)['name']} "
        f"({res.get('source', protocol.SOURCE)['licence']}); events: {', '.join(res['events'])}. Every tile holds at "
        f"least {protocol.MIN_BUILDINGS.get(res['split'], 0)} building footprints. No training tile comes from these "
        "places. x2, x4 and x10 therefore mean 1 m, 2 m and 5 m inputs.",
        "",
    ]
    degs = list(dict.fromkeys(r["degradation"] for r in q))
    scales = sorted({r["scale"] for r in q})
    for deg in degs:
        primary = res["protocol"]["degradations"][deg].get("primary")
        title = (f"real satellite inputs (`{deg}`)" if res["protocol"]["degradations"][deg].get("real")
                 else f"{deg} degradation{' (primary)' if primary else ''}")
        lines += [f"## Quality, {title}", "",
                  res["protocol"]["degradations"][deg]["description"] + ".", ""]
        if res["protocol"]["degradations"][deg].get("real"):
            lines += ["The LR-consistency column below is measured against the simulated sensor model, not the real "
                      "sensor, so for these inputs it says how well an output fits that model and nothing about "
                      "the real input. Do not read it as a quality score here.", ""]
        for s in scales:
            rows = [r for r in q if r["degradation"] == deg and r["scale"] == s]
            if not rows:
                continue
            base = next((r for r in rows if r["method"] == "bicubic"), None)
            hdr = "| Method | " + " | ".join(c[1] for c in COLS) + " | PSNR gain vs bicubic (95% CI, by image) |"
            lines += [f"### x{s}", "", hdr, "|:---|" + "---:|" * (len(COLS) + 1)]
            for r in rows:
                cells = []
                for key, _, nd in COLS:
                    v = r["mean"].get(key)
                    cells.append("-" if v is None else f"{v:.{nd}f}")
                if base is None or r is base:
                    gain = "-"
                else:
                    gain = paired_gain(r, base)
                name = label.get(r["method"], r["method"])
                lines.append(f"| {name} | " + " | ".join(cells) + f" | {gain} |")
            lines.append("")
    lines += buildings_section(res, label)

    if len(degs) > 1:
        lines += ["## Degradation sensitivity (PSNR, dB)", "",
                  "Same tiles and methods; only the operator that makes the LR input changes.", "",
                  "| Scale | Method | " + " | ".join(degs) + " |", "|:---:|:---|" + "---:|" * len(degs)]
        for s in scales:
            for m in dict.fromkeys(r["method"] for r in q if r["scale"] == s):
                vals = []
                for deg in degs:
                    r = next((r for r in q if r["scale"] == s and r["method"] == m and r["degradation"] == deg), None)
                    vals.append("-" if r is None else f"{r['mean']['psnr']:.2f}")
                lines.append(f"| x{s} | {label.get(m, m)} | " + " | ".join(vals) + " |")
        lines.append("")

    events = res["events"]
    for deg in (degs if len(events) > 1 else []):
        # Every degradation, real inputs included: a gain can come from one event only (E2).
        lines += [f"## PSNR by test event ({deg}, dB)", "",
                  "| Scale | Method | " + " | ".join(events) + " |", "|:---:|:---|" + "---:|" * len(events)]
        for r in (r for r in q if r["degradation"] == deg):
            vals = []
            for ev in events:
                v = [t["psnr"] for t in r["per_tile"] if t["event"] == ev]
                imgs = {image_of(t["file"]) for t in r["per_tile"] if t["event"] == ev}
                vals.append(f"{np.mean(v):.2f} (n={len(v)}, {len(imgs)} images)" if v else "-")
            lines.append(f"| x{r['scale']} | {label.get(r['method'], r['method'])} | " + " | ".join(vals) + " |")
        lines.append("")

    if res["speed"]:
        lines += ["## Speed", "",
                  "| Scale | Method | LR -> SR (px) | Device | Precision | Median / p95 (ms) | FPS |",
                  "|:---:|:---|:---:|:---:|:---:|---:|---:|"]
        for r in res["speed"]:
            dev = env.get("gpu", "GPU") if r["device"].startswith("cuda") else "CPU"
            lines.append(
                f"| x{r['scale']} | {label.get(r['method'], r['method'])} | "
                f"{r['lr_hw'][1]}x{r['lr_hw'][0]} -> {r['sr_hw'][1]}x{r['sr_hw'][0]} | {dev} | {r['precision']} | "
                f"{r['median_ms']:.2f} / {r['p95_ms']:.2f} | {r['fps']:.0f} |")
        lines += ["", "uint8 LR in host memory to uint8 SR in host memory, batch 1, "
                  f"up to {protocol.SPEED['timed_iters']} timed runs (at least {protocol.SPEED['min_iters']}, "
                  f"stopping after {protocol.SPEED['time_budget_s']} s) after {protocol.SPEED['warmup_iters']} warm-up runs, "
                  "`torch.cuda.synchronize()` around each. fp16 is `torch.autocast` with float32 weights. "
                  "Plain PyTorch eager mode.", ""]

    lines += ["## Methods", "", "| Method | Family | Native scales | Steps per target scale | Params | Source |",
              "|:---|:---|:---:|:---|---:|:---|"]
    for name, m in methods.items():
        w = m.get("weights", {})
        params = ", ".join(f"x{s}: {v['params']:,}" for s, v in w.items()) or "-"
        plans = ", ".join(f"x{s}: {'+'.join('x' + str(p) for p in v)}" for s, v in m.get("plans", {}).items()) or "-"
        natives = ", ".join(f"x{s}" for s in m.get("native_scales", [])) or "any"
        lines.append(f"| {m['label']} | {m['family']} | {natives} | {plans} | {params} | {m.get('source', '') or '-'} |")
    lines += ["", "Where a method's steps fall short of the target scale, OpenCV bicubic covers the rest "
              "(for example IMDN x4 then bicubic x2.5 for x10).", ""]

    hw = ", ".join(f"{k} {env[k]}" for k in ("gpu", "cpu", "torch", "cuda", "python") if env.get(k))
    lines += [f"Hardware and software: {hw}.", ""]
    return "\n".join(lines)


def main() -> None:
    srcs = [Path(a) for a in sys.argv[1:]] or sorted(protocol.RESULTS_DIR.glob("benchmark_*.json"))
    for src in srcs:
        res = json.loads(src.read_text())
        dst = src.with_suffix(".md")
        dst.write_text(render(res))
        print(f"wrote {dst}")


if __name__ == "__main__":
    main()
