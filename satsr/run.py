"""Run the benchmark under satsr/protocol.py.

    python -m satsr.run                                   # full run on the test split
    python -m satsr.run --methods bicubic imdn_div2k --scales 4 10
    python -m satsr.run --limit 4 --no-speed              # quick check, written to results/quick/

Writes results/benchmark.json; `python -m satsr.report` turns it into Markdown.
"""

import argparse
import datetime as dt
import json
import platform
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import buildscore, protocol, segment
from .data import load_split
from .degrade import degrade
from .methods import REGISTRY, NetSR, build
from .realpairs import load_lr
from .metrics import METRIC_KEYS, Lpips, evaluate

DEFAULT_METHODS = ["bicubic", "lanczos", "imdn_div2k", "imdn_div2k_cascade", "imdn_sat", "imdn_real", "imdn_mix",
                   "swinir", "swinir_real", "hat", "realesrnet", "realesrgan",
                   "realsr_df2k", "realsr_dped"]
SAMPLE_TILES = 4      # tiles whose crops are saved for figures
SAMPLE_CROP = 200     # HR pixels


def env_info(device: str) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=protocol.REPO_ROOT, text=True).strip()
        except Exception:
            return None

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu": platform.processor() or platform.machine(),
        "commit": git("rev-parse", "--short=10", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }
    try:
        info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    if device.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["gpu_mem_gb"] = round(p.total_memory / 1e9, 2)
    return info


def time_upscale(m, lr: np.ndarray, scale: int, device: str) -> dict:
    cfg = protocol.SPEED
    sync = torch.cuda.synchronize if device.startswith("cuda") and isinstance(m, NetSR) else (lambda: None)
    for _ in range(cfg["warmup_iters"]):
        m.upscale(lr, scale)
    samples = []
    t_start = time.perf_counter()
    for _ in range(cfg["timed_iters"]):
        if len(samples) >= cfg["min_iters"] and time.perf_counter() - t_start > cfg["time_budget_s"]:
            break
        sync()
        t0 = time.perf_counter()
        m.upscale(lr, scale)
        sync()
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()
    med = statistics.median(samples)
    return {
        "median_ms": round(med, 3),
        "p95_ms": round(samples[int(0.95 * (len(samples) - 1))], 3),
        "fps": round(1000 / med, 1),
        "n": len(samples),
    }


def save_samples(out_dir: Path, tile: dict, hr, lr, sr, method: str, scale: int, deg: str) -> None:
    d = out_dir / deg / f"x{scale}" / Path(tile["file"]).stem
    d.mkdir(parents=True, exist_ok=True)
    c = SAMPLE_CROP
    y0 = x0 = (hr.shape[0] - c) // 2
    y0 -= y0 % scale
    x0 -= x0 % scale

    def put(name, img):
        cv2.imwrite(str(d / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    if not (d / "hr.png").exists():
        put("hr", hr[y0:y0 + c, x0:x0 + c])
        lr_crop = lr[y0 // scale:(y0 + c) // scale, x0 // scale:(x0 + c) // scale]
        put("lr_nearest", cv2.resize(lr_crop, (c, c), interpolation=cv2.INTER_NEAREST))
    put(method, sr[y0:y0 + c, x0:x0 + c])


def save_mask(out_dir: Path, tile: dict, mask, method: str, scale: int, deg: str) -> None:
    """The detector's building mask on the same crop as save_samples, for figures."""
    d = out_dir / deg / f"x{scale}" / Path(tile["file"]).stem
    d.mkdir(parents=True, exist_ok=True)
    c = SAMPLE_CROP
    y0 = x0 = (mask.shape[0] - c) // 2
    y0 -= y0 % scale
    x0 -= x0 % scale
    cv2.imwrite(str(d / f"{method}_buildings.png"), mask[y0:y0 + c, x0:x0 + c].astype(np.uint8) * 255)


def summarise(per_tile: list[dict]) -> dict:
    out = {}
    for k in METRIC_KEYS:
        vals = [t[k] for t in per_tile if k in t]
        if vals:
            out[k] = float(np.mean(vals))
            out[k + "_std"] = float(np.std(vals))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scales", type=int, nargs="+", default=list(protocol.SCALES))
    ap.add_argument("--degradations", nargs="+", default=list(protocol.DEGRADATIONS))
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=list(REGISTRY))
    ap.add_argument("--limit", type=int, default=None, help="first N tiles only (writes to results/quick/)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-buildings", action="store_true", help="skip the building-detection scores")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # The memory watchdog stops low-priority jobs with SIGTERM: exit 77 so tools/heavy.sh
    # queues the run again. Finished (method, scale, inputs) results are already on disk.
    signal.signal(signal.SIGTERM, lambda sig, frame: sys.exit(77))

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True

    tag = a.split + ("_quick" if a.limit else "")
    out_path = Path(a.out) if a.out else protocol.RESULTS_DIR / f"benchmark_{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Every finished (method, scale, degradation) is appended here at once, so a
    # crash or a kill loses at most the one in progress; a rerun skips the rest.
    partial = protocol.RESULTS_DIR / "partial" / f"{tag}.jsonl"
    partial.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            r = json.loads(line)
            done[(r["kind"], r["method"], r["scale"], r.get("degradation"), r.get("precision"))] = r
    samples_dir = protocol.RESULTS_DIR / "samples" / a.split

    tiles = load_split(a.split, a.limit)
    print(f"{len(tiles)} {a.split} tiles, device {a.device}, {len(done)} results already in {partial}")
    lpips_fn = None if a.no_lpips else Lpips(a.device)
    lr_cache: dict = {}

    # Building scores need the frozen detector and this split's footprint labels.
    scorer = None
    labels_dir = protocol.DATA_DIR / "labels" / a.split
    if a.no_buildings:
        pass
    elif not all((labels_dir / (m["file"].rsplit(".", 1)[0] + ".png")).exists() for m, _ in tiles):
        print(f"  no building scores: labels missing (python -m satsr.labels --split {a.split})")
    else:
        kinds = [k for k in segment.KINDS if segment.detector_available(k)]
        for k in set(segment.KINDS) - set(kinds):
            print(f"  no '{k}' building scores: {segment.KINDS[k]} missing (python -m satsr.segment train --kind {k})")
        if kinds:
            scorer = buildscore.Scorer({k: segment.Detector(a.device, k) for k in kinds}, a.split, tiles)

    def available(s, deg):
        """Real inputs exist only for some splits and scales (see protocol.DEGRADATIONS)."""
        d = protocol.DEGRADATIONS[deg]
        return not d.get("real") or (s in d["scales"] and a.split in d["splits"])

    def lrs_for(s, deg):
        if (s, deg) not in lr_cache:
            if protocol.DEGRADATIONS[deg].get("real"):
                lr_cache[(s, deg)] = [load_lr(a.split, s, meta) for meta, _ in tiles]
            else:
                lr_cache[(s, deg)] = [degrade(hr, s, deg) for _, hr in tiles]
        return lr_cache[(s, deg)]

    def record(r):
        with open(partial, "a") as f:
            f.write(json.dumps(r) + "\n")
        done[(r["kind"], r["method"], r["scale"], r.get("degradation"), r.get("precision"))] = r

    for k in (scorer.dets if scorer else []):
        if (buildscore.record_kind(k) + "_ref", "reference", 0, None, None) not in done:
            ref = scorer.reference_record(k, tiles)
            record(ref)
            if not a.limit:
                for i, (meta, _) in enumerate(tiles[:SAMPLE_TILES]):
                    save_mask(samples_dir, meta, scorer.refs[k][i].mask, f"hr_{k}", 1, "reference")
            print(f"  '{k}' building detector on the real tiles: F1 {ref['mean']['detector_f1_vs_footprints']:.3f} "
                  f"against the footprints, median footprint shift {ref['mean']['median_shift_m']:.1f} m", flush=True)

    infos = {}
    for name in a.methods:
        m = build(name, a.device)
        if isinstance(m, NetSR) and not m.native_scales:
            print(f"  skip {name}: no weights")
            continue
        for deg in a.degradations:
            for s in a.scales:
                if not m.supports(s) or not available(s, deg):
                    continue
                need_q = ("quality", m.name, s, deg, None) not in done
                need_b = [k for k in (scorer.dets if scorer else [])
                          if (buildscore.record_kind(k), m.name, s, deg, None) not in done]
                if not (need_q or need_b):
                    continue
                t0 = time.time()
                per_tile, per_tile_b = [], {k: [] for k in need_b}
                for i, ((meta, hr), lr) in enumerate(zip(tiles, lrs_for(s, deg))):
                    sr = m.upscale(lr, s)
                    if need_q:
                        row = {"file": meta["file"], "event": meta["event"]}
                        row.update(evaluate(sr, hr, lr, s, deg, lpips_fn))
                        per_tile.append(row)
                        if i < SAMPLE_TILES and not a.limit:
                            save_samples(samples_dir, meta, hr, lr, sr, m.name, s, deg)
                    for k in need_b:
                        b, mask = scorer(k, i, sr, s)
                        per_tile_b[k].append({"file": meta["file"], "event": meta["event"], **b})
                        if i < SAMPLE_TILES and not a.limit:
                            save_mask(samples_dir, meta, mask, f"{m.name}_{k}", s, deg)
                if need_q:
                    summary = summarise(per_tile)
                    record({"kind": "quality", "method": m.name, "scale": s, "degradation": deg,
                            "n": len(per_tile), "mean": summary, "per_tile": per_tile})
                    print(f"  {deg:8s} x{s:<2d} {m.name:20s} PSNR {summary['psnr']:6.2f}  SSIM {summary['ssim']:.4f}"
                          + (f"  LPIPS {summary['lpips']:.4f}" if "lpips" in summary else "")
                          + f"  LR-PSNR {summary['lr_psnr']:6.2f}  ({time.time() - t0:.0f}s)", flush=True)
                for k in need_b:
                    sb = buildscore.summarise(per_tile_b[k])
                    record({"kind": buildscore.record_kind(k), "method": m.name, "scale": s, "degradation": deg,
                            "detector": k, "n": len(per_tile_b[k]), "mean": sb, "per_tile": per_tile_b[k]})
                    print(f"  {deg:8s} x{s:<2d} {m.name:20s} buildings ({k}) F1 {sb["b_f1"]:.3f}  outlined small/med/large "
                          + "/".join(f"{sb['recall_' + c]:.2f}" for c in buildscore.CLASSES)
                          + f"  invented {sb['invented_per_km2']:.1f}/km2  ({time.time() - t0:.0f}s)", flush=True)
        if not a.no_speed:
            hr = tiles[0][1]
            for s in a.scales:
                if not m.supports(s):
                    continue
                lr = degrade(hr, s)
                gpu = isinstance(m, NetSR) and a.device.startswith("cuda")
                for prec in (["fp32", "fp16"] if gpu else ["fp32"]):
                    if ("speed", m.name, s, None, prec) in done:
                        continue
                    if isinstance(m, NetSR):
                        m.fp16 = prec == "fp16"
                    r = time_upscale(m, lr, s, a.device)
                    if isinstance(m, NetSR):
                        m.fp16 = False
                    record({"kind": "speed", "method": m.name, "scale": s, "precision": prec,
                            "device": a.device if gpu else "cpu", "lr_hw": list(lr.shape[:2]),
                            "sr_hw": [lr.shape[0] * s, lr.shape[1] * s], **r})
                    print(f"  speed x{s:<2d} {m.name:20s} {prec}: {r['median_ms']:.2f} ms ({r['fps']} FPS)", flush=True)
        infos[m.name] = m.info()
        del m
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    keep = set(a.methods)
    quality = [r for r in done.values() if r["kind"] == "quality" and r["method"] in keep
               and r["scale"] in a.scales and r["degradation"] in a.degradations]
    speed = [r for r in done.values() if r["kind"] == "speed" and r["method"] in keep and r["scale"] in a.scales]
    blds = [dict(r, detector=r.get("detector", "hr")) for r in done.values()
            if r["kind"].startswith("buildings") and not r["kind"].endswith("_ref")
            and r["method"] in keep and r["scale"] in a.scales and r["degradation"] in a.degradations]
    bref = {r.get("detector", "hr"): r for r in done.values() if r["kind"].startswith("buildings") and r["kind"].endswith("_ref")}
    order = {n: i for i, n in enumerate(a.methods)}
    quality.sort(key=lambda r: (r["degradation"] != protocol.PRIMARY_DEGRADATION, r["scale"], order[r["method"]]))
    speed.sort(key=lambda r: (r["scale"], order[r["method"]], r["precision"]))
    blds.sort(key=lambda r: (r["detector"], r["degradation"] != protocol.PRIMARY_DEGRADATION, r["scale"], order[r["method"]]))

    result = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": "python -m satsr.run " + " ".join(sys.argv[1:]),
        "protocol_version": protocol.PROTOCOL_VERSION,
        "protocol": {
            "scales": a.scales, "degradations": protocol.DEGRADATIONS, "io": protocol.IO,
            "metrics": protocol.METRICS, "speed": protocol.SPEED, "source": protocol.SOURCE,
            "splits": protocol.SPLITS, "tile": protocol.TILE, "tile_filter": protocol.TILE_FILTER,
            "buildings": protocol.BUILDINGS,
        },
        "split": a.split,
        "n_tiles": len(tiles),
        "events": sorted({t["event"] for t, _ in tiles}),
        "source": protocol.BEIRUT if a.split == "beirut" else protocol.SOURCE,
        "env": env_info(a.device),
        "methods": infos,
        "quality": quality,
        "speed": speed,
        "buildings": blds,
        "buildings_reference": bref,
    }
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
