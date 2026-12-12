"""Phase-2 benchmark (protocol.FINE): a 0.5 m input taken to 0.4, 0.3, 0.2 and 0.1 m.

    python -m satsr.finerun                          # every method, results/fine.json and results/fine.md
    python -m satsr.finerun --methods bicubic hat    # some methods; finished ones are kept
    python -m satsr.finerun --report                 # rewrite results/fine.json and fine.md from stored results

Each tile's 0.05 m truth becomes the 0.5 m input and the four references through the sensor
model. A method runs once per native scale it needs (x2, x4) and its output is resampled to
each target grid, so every method is scored on the same four grids against the same references.
"""

import argparse
import datetime as dt
import json
import math
import signal
import sys
import time

import cv2
import numpy as np
import torch

from . import protocol
from .degrade import degrade
from .finedata import MANIFEST, load
from .methods import REGISTRY, ArbSR, NetSR, build
from .metrics import Lpips, border_crop, psnr, ssim

F = protocol.FINE
TRUTH = F["truth_gsd_m"]
TARGETS = F["targets_gsd_m"]
DEFAULT_METHODS = ["bicubic", "lanczos", "imdn_div2k", "imdn_sat", "imdn_real", "imdn_mix", "swinir", "swinir_real",
                   "hat", "hat_l", "dat", "liif", "realesrnet", "realesrgan", "realsr_df2k"]
PARTIAL = protocol.RESULTS_DIR / "partial" / "fine.jsonl"
OUT = protocol.RESULTS_DIR / "fine.json"
SAMPLES = protocol.RESULTS_DIR / "samples" / "fine"
SAMPLE_TILES = 6


def level(truth: np.ndarray, gsd: float) -> np.ndarray:
    """What the sensor model delivers at this pixel size."""
    return degrade(truth, round(gsd / TRUTH), "sensor")


def native_for(m, factor: float) -> int:
    """The smallest native scale that reaches the zoom factor, else the largest there is."""
    if not isinstance(m, NetSR):
        return 0
    ok = [s for s in m.native_scales if s >= factor and s <= 4]
    return min(ok) if ok else max(s for s in m.native_scales if s <= 4)


def to_grid(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size:
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if size < img.shape[0] else cv2.INTER_CUBIC)


def finished(files: list[str]) -> dict:
    """Stored results that cover every tile now in the manifest, cut down to those tiles.
    A method scored before tiles were added is run again; tiles since removed are dropped."""
    done = {}
    if PARTIAL.exists():
        for line in PARTIAL.read_text().splitlines():
            r = json.loads(line)
            rows = {t["file"]: t for t in r["per_tile"]}
            if all(f in rows for f in files):
                r["per_tile"] = [rows[f] for f in files]
                r["n"] = len(files)
                r["mean"] = {k: float(np.mean([t[k] for t in r["per_tile"]])) for k in ("psnr", "ssim", "lpips")}
                done[(r["method"], r["target_gsd_m"])] = r
    return done


def run(a) -> None:
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(77))
    torch.backends.cudnn.benchmark = True
    tiles = load(a.limit)
    PARTIAL.parent.mkdir(parents=True, exist_ok=True)
    done = {} if a.limit else finished([t["file"] for t, _ in tiles])
    lr, refs = [], {g: [] for g in TARGETS}
    for k, (_, truth) in enumerate(tiles):           # the 0.05 m truths are large; keep only the levels
        lr.append(level(truth, F["input_gsd_m"]))
        for g in TARGETS:
            refs[g].append(level(truth, g))
        tiles[k] = (tiles[k][0], None)
    lp = Lpips(a.device)
    n_in = lr[0].shape[0]
    print(f"{len(tiles)} tiles, input {n_in} px at {F['input_gsd_m']} m, {len(done)} results already done", flush=True)
    for name in a.methods:
        if all((name, g) in done for g in TARGETS):
            continue
        m = build(name, a.device)
        if isinstance(m, NetSR) and not m.native_scales:
            print(f"  skip {name}: no weights")
            continue
        t0 = time.time()
        rows = {g: [] for g in TARGETS}
        natives = {g: native_for(m, F["input_gsd_m"] / g) for g in TARGETS}
        ms = []
        for i, ((meta, _), x) in enumerate(zip(tiles, lr)):
            if isinstance(m, NetSR):
                if a.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                outs = {s: m.step(x, s) for s in sorted(set(natives.values()))}
                if a.device.startswith("cuda"):
                    torch.cuda.synchronize()
                ms.append((time.perf_counter() - t1) * 1000)
            for g in TARGETS:
                size = refs[g][i].shape[0]
                if isinstance(m, NetSR):
                    sr = to_grid(outs[natives[g]], size)
                elif isinstance(m, ArbSR):
                    sr = m.upscale_to(x, size, size)
                else:
                    sr = cv2.resize(x, (size, size), interpolation=m.flag)
                b = math.ceil(4 * size / n_in)
                s_, r_ = border_crop(sr, b), border_crop(refs[g][i], b)
                rows[g].append({"file": meta["file"], "place": meta["place"], "psnr": psnr(s_, r_), "ssim": ssim(s_, r_),
                                "lpips": lp(s_, r_)})
                if i < SAMPLE_TILES and not a.limit:
                    d = SAMPLES / f"{meta['file'][:-4]}" / f"{round(g * 100)}cm"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{name}.png"), cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
                    if not (d / "reference.png").exists():
                        cv2.imwrite(str(d / "reference.png"), cv2.cvtColor(refs[g][i], cv2.COLOR_RGB2BGR))
                        cv2.imwrite(str(d / "input.png"), cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
        info = dict(m.info(), native_scales=[]) if not isinstance(m, NetSR) else {
            "name": m.name, "label": m.label, "family": m.family, "source": m.source,
            "native_scales": list(m.native_scales),
            "params": {str(s): sum(p.numel() for p in m.model(s).parameters()) for s in sorted(set(natives.values()))}}
        for g in TARGETS:
            r = {"method": name, "target_gsd_m": g, "native": natives[g], "n": len(rows[g]),
                 "mean": {k: float(np.mean([t[k] for t in rows[g]])) for k in ("psnr", "ssim", "lpips")},
                 "per_tile": rows[g], "info": info,
                 "ms_per_tile": float(np.median(ms[1:])) if len(ms) > 1 else None}
            done[(name, g)] = r
            if not a.limit:
                with open(PARTIAL, "a") as f:
                    f.write(json.dumps(r) + "\n")
        print(f"  {name:14s} " + "  ".join(f"{round(g * 100)} cm: {done[(name, g)]['mean']['psnr']:.2f} dB / "
                                         f"{done[(name, g)]['mean']['lpips']:.3f}" for g in TARGETS)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        del m
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not a.limit:
        finalise()


def finalise() -> None:
    """results/fine.json and fine.md from the stored per-method results and the current manifest."""
    tiles = json.loads(MANIFEST.read_text())["tiles"]
    done = finished([t["file"] for t in tiles])
    order = {n: i for i, n in enumerate(list(REGISTRY))}
    res = sorted(done.values(), key=lambda r: (-r["target_gsd_m"], order.get(r["method"], 99)))
    OUT.write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_version": protocol.PROTOCOL_VERSION, "protocol": {k: v for k, v in F.items()},
        "sensor": protocol.DEGRADATIONS["sensor"]["description"],
        "n_tiles": len(tiles), "places": sorted({t["place"] for t in tiles}),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "results": res}, indent=1) + "\n")
    print(f"wrote {OUT}")
    report()


def paired(row: dict, base: dict, key: str) -> tuple[float, float, int]:
    b = {t["file"]: t[key] for t in base["per_tile"]}
    d = np.array([t[key] - b[t["file"]] for t in row["per_tile"]])
    return float(d.mean()), float(1.96 * d.std(ddof=1) / math.sqrt(len(d))), int((d > 0).sum())


def report() -> None:
    res = json.loads(OUT.read_text())
    R = res["results"]
    lines = [
        "# Phase 2 benchmark: 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m", "",
        f"`python -m satsr.finerun`, {res['generated_utc']}. {res['n_tiles']} tiles of {F['tile_m']} m from "
        f"{len(res['places'])} places ({', '.join(res['places'])}), cut from {F['source']['name']} "
        f"({F['source']['licence']}).", "",
        "**How it is measured.** Ground truth is drone imagery at 0.05 m. The 0.5 m input and the reference at each "
        "target are that truth through the same sensor model (" + res["sensor"] + "), so each reference is what that "
        "sensor would deliver at that pixel size. " + F["resampling"][0].upper() + F["resampling"][1:] + ". PSNR and SSIM: "
        "higher is better. LPIPS: lower is better. Gain is the mean per-tile PSNR difference to bicubic with its 95% "
        "confidence interval.", "",
        "**Simulated inputs.** " + F["simulated"][0].upper() + F["simulated"][1:] + ".", "",
    ]
    for g in F["targets_gsd_m"]:
        rows = [r for r in R if r["target_gsd_m"] == g]
        base = next((r for r in rows if r["method"] == "bicubic"), None)
        f = F["input_gsd_m"] / g
        lines += [f"## 0.5 m → {g} m (x{f:.3g})", "",
                  "| Method | Runs at | PSNR (dB) | SSIM | LPIPS ↓ | PSNR gain vs bicubic (95% CI) | Tiles better than bicubic |",
                  "|:---|:---:|---:|---:|---:|---:|---:|"]
        for r in sorted(rows, key=lambda r: -r["mean"]["psnr"]):
            m = r["mean"]
            if base is None or r is base:
                gain, wins = "-", "-"
            else:
                d, ci, w = paired(r, base, "psnr")
                gain, wins = f"{d:+.2f} ± {ci:.2f}", f"{w}/{r['n']}"
            nat = f"x{r['native']}" if r["native"] else "target size"
            lines.append(f"| {r['info']['label']} | {nat} | {m['psnr']:.2f} | {m['ssim']:.4f} | {m['lpips']:.4f} | {gain} | {wins} |")
        lines.append("")
    seen = {}
    for r in R:
        seen.setdefault(r["method"], r)
    lines += ["## Methods", "", "| Method | Family | Native scales | Parameters | Time per tile (ms, 240 px input, all native runs) | Source |",
              "|:---|:---|:---:|---:|---:|:---|"]
    for r in seen.values():
        i = r["info"]
        params = ", ".join((f"x{s}: " if s != "any" else "") + f"{v:,}" for s, v in i.get("params", {}).items()) or "-"
        t = f"{r['ms_per_tile']:.0f}" if r.get("ms_per_tile") else "-"
        lines.append(f"| {i['label']} | {i['family']} | {', '.join('x' + str(s) for s in i.get('native_scales', [])) or 'any'} | "
                     f"{params} | {t} | {i.get('source') or '-'} |")
    lines += ["", f"Timing: {res.get('gpu') or 'CPU'}, float32, one tile at a time, median over the tiles after the first.", ""]
    p = OUT.with_suffix(".md")
    p.write_text("\n".join(lines))
    print(f"wrote {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=list(REGISTRY))
    ap.add_argument("--limit", type=int, default=None, help="first N tiles, nothing written")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    finalise() if a.report else run(a)


if __name__ == "__main__":
    main()
