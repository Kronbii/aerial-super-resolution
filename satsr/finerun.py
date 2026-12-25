"""Phase-2 benchmark (protocol.FINE): a 0.5 m input taken to 0.4, 0.3, 0.2 and 0.1 m.

    python -m satsr.finerun                          # test places: results/fine.json and results/fine.md
    python -m satsr.finerun --split val              # validation places: results/fine_val.json and .md
    python -m satsr.finerun --data real              # real satellite/aerial pairs (satsr/realfine.py): results/fine_real.json
    python -m satsr.finerun --methods bicubic hat    # some methods; finished ones are kept
    python -m satsr.finerun --report                 # rewrite the json and md from stored results

Each tile's 0.05 m truth becomes the 0.5 m input and the four references through the sensor
model. A method runs once per native scale it needs (x2, x4) and its output is resampled to
each target grid, so every method is scored on the same four grids against the same references.

Besides PSNR, SSIM and LPIPS against that reference, every output gets (satsr/fidelity.py): PSNR
against a plain area average of the truth (no simulated blur; AUDIT.md, A3), a sharpness
ratio, invented and lost detail, and consistency with its input. Gains over bicubic are averaged
per place first, and their intervals count places, not tiles (E3). Use the validation places
for every choice; look at the test places once, at the end.
"""

import argparse
import datetime as dt
import json
import math
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

from . import protocol
from .degrade import degrade
from .finedata import MANIFEST, load
from .methods import REGISTRY, ArbSR, NetSR, build
from .fidelity import (MEASURES_VERSION, align_to, cluster_ci, displacement, input_consistency, invented_lost,
                       sharpness_ratio, true_detail)
from .metrics import Lpips, border_crop, psnr, ssim

F = protocol.FINE
TRUTH = F["truth_gsd_m"]
TARGETS = F["targets_gsd_m"]
DEFAULT_METHODS = ["bicubic", "bicubic_sharp1", "bicubic_sharp2", "lanczos", "imdn_div2k", "imdn_sat", "imdn_real", "imdn_mix", "swinir", "swinir_real",
                   "hat", "hat_l", "dat", "liif", "realesrnet", "realesrgan", "realsr_df2k", "imdn_p2", "imdn_p2r", "imdn_p2c", "hat_p2"]
SAMPLE_TILES = 6
ALIGN_PATCH_M, ALIGN_REACH_M = 8.0, 4.0     # real pairs: local alignment patches and search (fidelity.displacement)
KEYS = ("psnr", "psnr_area", "ssim", "lpips", "sharpness", "true_near", "true_beyond", "invented", "lost", "consistency")


def paths(split: str, data: str = "sim"):
    tag = ("fine" if data == "sim" else "fine_real") + ("" if split == "test" else f"_{split}")
    return (protocol.RESULTS_DIR / "partial" / f"{tag}.jsonl", protocol.RESULTS_DIR / f"{tag}.json",
            protocol.RESULTS_DIR / "samples" / tag)


def commit() -> str:
    """The code's commit, with '+dirty' when the working tree differs from it."""
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short=10", "HEAD"], cwd=protocol.REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "satsr"], cwd=protocol.REPO_ROOT, text=True).strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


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


def finished(cs: list[dict], partial, targets) -> dict:
    """Stored results that cover every tile now in the manifest and every measure, cut down to
    those tiles. A method scored before tiles or measures were added, or by another version of the
    measures, is run again; run() also re-runs a method whose weights have changed since."""
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            r = json.loads(line)
            g = r["target_gsd_m"]
            if g not in targets or r.get("measures") != MEASURES_VERSION:
                continue
            files = [c["meta"]["file"] for c in cs if g in c["refs"]]
            rows = {t["file"]: t for t in r["per_tile"]}
            if all(f in rows and all(k in rows[f] for k in KEYS) for f in files):
                r["per_tile"] = [rows[f] for f in files]
                r["n"] = len(files)
                r["mean"] = {k: float(np.mean([t[k] for t in r["per_tile"]])) for k in KEYS}
                done[(r["method"], r["target_gsd_m"])] = r
    return done


def cases(split: str, data: str, limit=None) -> list[dict]:
    """One dict per tile: meta, cluster (place or satellite image), the 0.5 m input, and per target
    the reference and a plain reference (for real pairs the aerial image is already plain)."""
    out = []
    if data == "sim":
        for meta, truth in load(limit, split):          # the 0.05 m truths are large; keep only the levels
            c = {"meta": meta, "cluster": meta["place"], "lr": level(truth, F["input_gsd_m"]), "refs": {}, "plain": {}}
            for g in TARGETS:
                c["refs"][g] = level(truth, g)
                n = round(F["tile_m"] / g)
                c["plain"][g] = cv2.resize(truth, (n, n), interpolation=cv2.INTER_AREA)
            out.append(c)
    else:
        from .realfine import load as load_real
        for meta, imgs in load_real(split, limit):
            raw = {g: imgs[f"ref{round(g * 100)}"] for g in TARGETS if f"ref{round(g * 100)}" in imgs}
            # Scored against the reference warped onto the input's local geometry (fidelity.displacement);
            # "plain" keeps the unwarped reference, so the report shows both.
            refs = {}
            for g, ref in raw.items():
                size = ref.shape[0]
                guide = cv2.resize(imgs["input"], (size, size), interpolation=cv2.INTER_CUBIC)
                refs[g] = align_to(ref, displacement(guide, ref, round(ALIGN_PATCH_M / g), round(ALIGN_REACH_M / g)))
            out.append({"meta": dict(meta, place=meta["event"]), "cluster": meta["catalog_id"], "lr": imgs["input"],
                        "refs": refs, "plain": raw})
    return out


def run(a) -> None:
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(77))
    torch.backends.cudnn.benchmark = True
    PARTIAL, OUT, SAMPLES = paths(a.split, a.data)
    cs = cases(a.split, a.data, a.limit)
    PARTIAL.parent.mkdir(parents=True, exist_ok=True)
    targets = [g for g in TARGETS if any(g in c["refs"] for c in cs)]
    done = {} if a.limit else finished(cs, PARTIAL, targets)
    code = commit()
    lp = Lpips(a.device)
    n_in = cs[0]["lr"].shape[0]
    print(f"{len(cs)} {a.data} tiles, input {n_in} px at {F['input_gsd_m']} m, targets {targets}, "
          f"{len(done)} results already done", flush=True)
    for name in a.methods:
        m = build(name, a.device)
        if isinstance(m, NetSR) and not m.native_scales:
            print(f"  skip {name}: no weights")
            continue
        weights = m.fingerprint()
        if all((name, g) in done and done[(name, g)].get("weights") == weights for g in targets):
            del m
            continue
        t0 = time.time()
        rows = {g: [] for g in targets}
        natives = {g: native_for(m, F["input_gsd_m"] / g) for g in targets}
        ms = []
        for i, c in enumerate(cs):
            meta, x = c["meta"], c["lr"]
            if isinstance(m, NetSR):
                if a.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                outs = {s: m.step(x, s) for s in sorted(set(natives.values()))}
                if a.device.startswith("cuda"):
                    torch.cuda.synchronize()
                ms.append((time.perf_counter() - t1) * 1000)
            for g in targets:
                if g not in c["refs"]:
                    continue
                ref, pl = c["refs"][g], c["plain"][g]
                size = ref.shape[0]
                if isinstance(m, NetSR):
                    sr = to_grid(outs[natives[g]], size)
                elif isinstance(m, ArbSR):
                    sr = m.upscale_to(x, size, size)
                else:
                    sr = m.upscale_to(x, size, size)
                b = math.ceil(4 * size / n_in)
                s_, r_ = border_crop(sr, b), border_crop(ref, b)
                inv, lost = invented_lost(s_, r_)
                near, beyond = true_detail(s_, r_, size / n_in)
                rows[g].append({"file": meta["file"], "place": meta["place"], "cluster": c["cluster"],
                                "psnr": psnr(s_, r_), "ssim": ssim(s_, r_),
                                "lpips": lp(s_, r_), "psnr_area": psnr(s_, border_crop(pl, b)),
                                "sharpness": sharpness_ratio(s_, r_), "invented": inv, "lost": lost,
                                "true_near": near, "true_beyond": beyond,
                                "consistency": input_consistency(sr, x)})
                if i < SAMPLE_TILES and not a.limit:
                    d = SAMPLES / f"{meta['file'][:-4]}" / f"{round(g * 100)}cm"
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{name}.png"), cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
                    if not (d / "reference.png").exists():
                        cv2.imwrite(str(d / "reference.png"), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
                        cv2.imwrite(str(d / "input.png"), cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
        info = dict(m.info(), native_scales=[]) if not isinstance(m, NetSR) else {
            "name": m.name, "label": m.label, "family": m.family, "source": m.source,
            "native_scales": list(m.native_scales),
            "params": {str(s): sum(p.numel() for p in m.model(s).parameters()) for s in sorted(set(natives.values()))}}
        for g in targets:
            r = {"method": name, "target_gsd_m": g, "native": natives[g], "n": len(rows[g]), "commit": code,
                 "weights": weights, "measures": MEASURES_VERSION,
                 "mean": {k: float(np.mean([t[k] for t in rows[g]])) for k in KEYS},
                 "per_tile": rows[g], "info": info,
                 "ms_per_tile": float(np.median(ms[1:])) if len(ms) > 1 else None}
            done[(name, g)] = r
            if not a.limit:
                with open(PARTIAL, "a") as f:
                    f.write(json.dumps(r) + "\n")
        print(f"  {name:14s} " + "  ".join(f"{round(g * 100)} cm: {done[(name, g)]['mean']['psnr']:.2f} dB / "
                                         f"{done[(name, g)]['mean']['lpips']:.3f}" for g in targets)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        del m
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if not a.limit:
        finalise(a.split, a.data, cs)


def finalise(split: str = "test", data: str = "sim", cs: list[dict] | None = None) -> None:
    """The split's json and md from the stored per-method results, for the tiles just scored (cs) or,
    with --report, the tiles in the current manifests. Passing cs matters while a manifest is still
    growing (a real-pair build running): the results then describe exactly the tiles they scored."""
    PARTIAL, OUT, _ = paths(split, data)
    if cs is None:
        cs = cases(split, data)
    targets = [g for g in TARGETS if any(g in c["refs"] for c in cs)]
    done = finished(cs, PARTIAL, targets)
    order = {n: i for i, n in enumerate(list(REGISTRY))}
    res = sorted(done.values(), key=lambda r: (-r["target_gsd_m"], order.get(r["method"], 99)))
    OUT.write_text(json.dumps({
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": split, "protocol_version": protocol.PROTOCOL_VERSION, "protocol": {k: v for k, v in F.items()},
        "commits": sorted({r.get("commit", "unknown") for r in res}),
        "sensor": protocol.DEGRADATIONS["sensor"]["description"],
        "data": data, "n_tiles": len(cs), "places": sorted({c["meta"]["place"] for c in cs}),
        "clusters": sorted({c["cluster"] for c in cs}),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "results": res}, indent=1) + "\n")
    print(f"wrote {OUT}")
    report(OUT)


def paired(row: dict, base: dict, key: str) -> tuple[float, float, float, int, int]:
    """Gain over base, place-balanced: (mean, 95% low, 95% high, places better, places)."""
    b = {t["file"]: t[key] for t in base["per_tile"]}
    by: dict[str, list[float]] = {}
    for t in row["per_tile"]:
        by.setdefault(t.get("cluster", t["place"]), []).append(t[key] - b[t["file"]])
    m, lo, hi, k = cluster_ci(by)
    return m, lo, hi, sum(np.mean(v) > 0 for v in by.values()), k


def report(OUT) -> None:
    res = json.loads(OUT.read_text())
    R = res["results"]
    real = res.get("data") == "real"
    unit = "satellite image" if real else "place"
    measures = (
        "PSNR and SSIM: higher is better. LPIPS: lower is better. "
        "**Sharp.**: output edge strength over the reference's (1.00 is right, below is soft, above is over-sharpened). "
        "**True detail**, near / beyond: how well the fine detail matches the reference's, as a correlation per spatial "
        "frequency (1 the same, 0 unrelated), just below the input's sampling limit (0.3-0.5 cycles per input pixel) and "
        "just above it (0.5-0.8). A sharpening filter cannot raise it, so this is the measure of recovered detail. "
        "**Invented / Lost**: fine detail in the output with none near it in the reference, and the reverse, per 100 "
        "detail pixels of the reference (lower is better). These two respond to contrast: compare them with the "
        "sharpened-bicubic controls, which add no information. **Consist.**: PSNR of the output taken back to 0.5 m against "
        f"the input. **Gain**: PSNR difference to bicubic, averaged per {unit} first; the interval is Student's t over "
        f"{unit}s, so it counts {unit}s, not tiles, as independent.")
    head = [
        "# Phase 2 benchmark" + (", real pairs" if real else "") + ": 0.5 m input to 0.4, 0.3, 0.2 and 0.1 m", "",
        f"`python -m satsr.finerun --data {res.get('data', 'sim')} --split {res.get('split', 'test')}`, "
        f"{res['generated_utc']}, code {', '.join(res.get('commits', ['unknown']))}.", ""]
    if real:
        Rf = protocol.REAL_FINE
        lines = head + [
            f"**Data.** {res['n_tiles']} tiles of {Rf['tile_m']} m from {len(res['clusters'])} satellite images in "
            f"{len(res['places'])} events ({', '.join(res['places'])}). Input: {Rf['satellite']}, area-averaged to 0.5 m. "
            f"Reference: {Rf['aerial']}, area-averaged onto the input's grid at each target. A target is scored only where "
            "the aerial image is at least 1.3x finer than it.", "",
            "**How it is measured.** Registration: " + Rf["registration"] + ". Colour: " + Rf["colour"] + ". "
            "Local alignment: the two images still disagree by metres in places (roofs lean differently from different "
            f"view angles), so every measure is taken against the reference warped onto the input's local geometry: "
            f"shifts found in {ALIGN_PATCH_M:g} m patches (search +-{ALIGN_REACH_M:g} m) between the bicubic enlargement "
            "of the input and the reference, then smoothed. The warp depends on the input and the reference only, never "
            "on a method's output. **PSNR, unaligned** is against the reference as cut. " + measures, "",
            "**Caveats.** " + Rf["caveats"][0].upper() + Rf["caveats"][1:] + ".", "",
            "None of these replaces looking at the images: see the review pack (AUDIT.md, part 3).", ""]
    else:
        lines = head + [
            f"**Data.** {res['n_tiles']} tiles of {F['tile_m']} m from {len(res['places'])} places "
            f"({', '.join(res['places'])}), cut from {F['source']['name']} ({F['source']['licence']}).", "",
            "**How it is measured.** Ground truth is drone imagery at 0.05 m. The 0.5 m input and the reference at each "
            "target are that truth through the same sensor model (" + res["sensor"] + "), so each reference is what that "
            "sensor would deliver at that pixel size. " + F["resampling"][0].upper() + F["resampling"][1:] + ". "
            "**PSNR, plain ref**: against a plain area average of the truth, with no simulated blur; if a ranking "
            "changes between the two PSNR columns, it depends on our blur model. " + measures, "",
            "None of these replaces looking at the images: see the review pack (AUDIT.md, part 3).", "",
            "**Simulated inputs.** " + F["simulated"][0].upper() + F["simulated"][1:] + ".", ""]
    for g in F["targets_gsd_m"]:
        rows = [r for r in R if r["target_gsd_m"] == g]
        if not rows:
            continue
        base = next((r for r in rows if r["method"] == "bicubic"), None)
        f = F["input_gsd_m"] / g
        lines += [f"## 0.5 m → {g} m (x{f:.3g}), {rows[0]['n']} tiles", "",
                  f"| Method | Runs at | PSNR | {'PSNR, unaligned' if real else 'PSNR, plain ref'} | SSIM | LPIPS ↓ | Sharp. | True detail, near | True detail, beyond | Invented ↓ | Lost ↓ | Consist. "
                  f"| Gain vs bicubic (95% CI, by {unit}) | {unit.capitalize()}s better |",
                  "|:---|:---:|" + "---:|" * 12]
        for r in sorted(rows, key=lambda r: -r["mean"]["psnr"]):
            m = r["mean"]
            if base is None or r is base:
                gain, wins = "-", "-"
            else:
                d, lo, hi, w, k = paired(r, base, "psnr")
                gain, wins = f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", f"{w}/{k}"
            nat = f"x{r['native']}" if r["native"] else "target size"
            lines.append(f"| {r['info']['label']} | {nat} | {m['psnr']:.2f} | {m['psnr_area']:.2f} | {m['ssim']:.4f} | "
                         f"{m['lpips']:.4f} | {m['sharpness']:.2f} | {m['true_near']:.3f} | {m['true_beyond']:.3f} | {m['invented']:.1f} | {m['lost']:.1f} | "
                         f"{m['consistency']:.1f} | {gain} | {wins} |")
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
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--data", default="sim", choices=["sim", "real"])
    a = ap.parse_args()
    finalise(a.split, a.data) if a.report else run(a)


if __name__ == "__main__":
    main()
