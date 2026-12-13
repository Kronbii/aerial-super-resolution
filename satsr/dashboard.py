"""A local results dashboard: every method's output on every tile, next to the input and the
reference, with the scores, for looking at results rather than reading tables.

    python -m satsr.dashboard                          # all benchmark sets that have results
    python -m satsr.dashboard --sets real_test         # one set
    python -m satsr.dashboard --methods imdn_p2 --force   # re-render one method (after retraining)
    # then open review/dashboard/index.html in a browser (works from disk, no server)

Sets: real_test, real_val (satellite input against aerial reference, satsr/realfine.py) and
sim_test, sim_val (drone truth through the simulated sensor, satsr/finedata.py). A set is shown only
if its benchmark has been run (results/fine*.json); the methods shown are those in that benchmark,
so the dashboard and the tables always agree. Images are written as PNG (lossless: JPEG would add
its own artefacts to what is being judged); outputs already on disk are kept unless --force.

It is not blind: names and scores are on screen. The blind review (part 3 of AUDIT.md) is
satsr/review.py. The dashboard is for looking closely, comparing two methods, and noting what is
seen; notes and ratings stay in the browser (localStorage) and can be exported as JSON.

The output (review/) is not committed: it holds imagery, and a client's imagery must stay on their machine.
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from . import protocol
from .finerun import cases, native_for, paired, paths, to_grid
from .methods import REGISTRY, ArbSR, NetSR, build

OUT = protocol.REPO_ROOT / "review" / "dashboard"
TEMPLATE = Path(__file__).with_name("dashboard.html")
SETS = {
    "real_test": ("real", "test", "Real pairs, test (satellite vs aerial)"),
    "real_val": ("real", "val", "Real pairs, validation (Texas)"),
    "sim_test": ("sim", "test", "Simulated, test (drone truth, simulated sensor)"),
    "sim_val": ("sim", "val", "Simulated, validation"),
}
KEYS = ("psnr", "psnr_area", "ssim", "lpips", "sharpness", "invented", "lost", "consistency")


def save(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6])


def render(m, x: np.ndarray, sizes: dict[float, int]) -> dict[float, np.ndarray]:
    """One method's output on each target grid, the way finerun scores it."""
    out = {}
    if isinstance(m, NetSR):
        natives = {g: native_for(m, protocol.FINE["input_gsd_m"] / g) for g in sizes}
        runs = {s: m.step(x, s) for s in sorted(set(natives.values()))}
        for g, size in sizes.items():
            out[g] = to_grid(runs[natives[g]], size)
    elif isinstance(m, ArbSR):
        for g, size in sizes.items():
            out[g] = m.upscale_to(x, size, size)
    else:
        for g, size in sizes.items():
            out[g] = cv2.resize(x, (size, size), interpolation=m.flag)
    return out


def tag(g: float) -> str:
    return f"{round(g * 100)}cm"


def one_set(key: str, methods_only: list[str] | None, force: bool, device: str) -> dict | None:
    data, split, label = SETS[key]
    res_path = paths(split, data)[1]
    if not res_path.exists():
        print(f"{key}: no benchmark results ({res_path.name}); skipped")
        return None
    res = json.loads(res_path.read_text())
    R = res["results"]
    cs = cases(split, data)
    by_file = {c["meta"]["file"]: c for c in cs}
    targets = sorted({r["target_gsd_m"] for r in R}, reverse=True)
    order = {n: i for i, n in enumerate(REGISTRY)}
    methods = sorted({r["method"] for r in R}, key=lambda n: order.get(n, 99))
    info = {r["method"]: r["info"] for r in R}
    root = OUT / "img" / key
    tile_m = protocol.REAL_FINE["tile_m"] if data == "real" else protocol.FINE["tile_m"]

    # input and reference
    tiles = []
    for c in cs:
        stem = Path(c["meta"]["file"]).stem
        d = root / stem
        if force or not (d / "input.png").exists():
            save(d / "input.png", c["lr"])
        for g, ref in c["refs"].items():
            if force or not (d / tag(g) / "reference.png").exists():
                save(d / tag(g) / "reference.png", ref)
        tiles.append({"file": c["meta"]["file"], "stem": stem, "cluster": c["cluster"], "place": c["meta"]["place"],
                      "targets": [tag(g) for g in sorted(c["refs"], reverse=True)],
                      "meta": {k: c["meta"].get(k) for k in ("platform", "off_nadir", "date", "ncc", "offset_m",
                                                             "gap_days", "event", "catalog_id") if k in c["meta"]}})
    # method outputs
    todo = [n for n in methods if methods_only is None or n in methods_only]
    for name in todo:
        missing = [c for c in cs if force or any(not (root / Path(c["meta"]["file"]).stem / tag(g) / f"{name}.png").exists()
                                                 for g in c["refs"])]
        if not missing:
            continue
        m = build(name, device)
        if isinstance(m, NetSR) and not m.native_scales:
            print(f"  skip {name}: no weights")
            continue
        for c in missing:
            outs = render(m, c["lr"], {g: ref.shape[0] for g, ref in c["refs"].items()})
            for g, img in outs.items():
                save(root / Path(c["meta"]["file"]).stem / tag(g) / f"{name}.png", img)
        print(f"  {key}: {name} on {len(missing)} tiles", flush=True)
        del m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # scores per tile, and the summary with intervals as in the benchmark report
    scores, summary = {}, {}
    for g in targets:
        rows = {r["method"]: r for r in R if r["target_gsd_m"] == g}
        base = rows.get("bicubic")
        scores[tag(g)] = {n: {t["file"]: {k: t[k] for k in KEYS} for t in r["per_tile"]} for n, r in rows.items()}
        summary[tag(g)] = {}
        for n, r in rows.items():
            s = {k: r["mean"][k] for k in KEYS}
            if base is not None and n != "bicubic":
                d, lo, hi, w, k = paired(r, base, "psnr")
                s.update(gain=d, gain_lo=lo, gain_hi=hi, better=w, clusters=k)
            summary[tag(g)][n] = s
    return {"label": label, "data": data, "split": split, "tile_m": tile_m, "input_gsd_m": protocol.FINE["input_gsd_m"],
            "targets": [tag(g) for g in targets], "methods": [{"name": n, "label": info[n]["label"],
                                                              "family": info[n].get("family", "")} for n in methods],
            "tiles": tiles, "scores": scores, "summary": summary, "generated": res["generated_utc"],
            "commits": res.get("commits", []), "unit": "satellite image" if data == "real" else "place"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--methods", nargs="+", default=None, help="only (re-)render these methods")
    ap.add_argument("--force", action="store_true", help="re-render images already on disk")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(TEMPLATE, OUT / "index.html")
    for key in a.sets:
        s = one_set(key, a.methods, a.force, a.device)
        if s is not None:
            publish(key, s)


def publish(key: str, s: dict) -> None:
    """Add one set to data.js as soon as it is ready. Several runs may write at once, so the file is
    re-read under a lock and replaced whole (the open page re-reads it and must never see half a file)."""
    import fcntl
    import os
    data_js = OUT / "data.js"
    with open(OUT / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sets = {}
        if data_js.exists():
            txt = data_js.read_text()
            sets = json.loads(txt[txt.index("=") + 1:].rstrip().rstrip(";"))["sets"]
        sets[key] = s
        sets = {k: sets[k] for k in SETS if k in sets}
        tmp = OUT / f".data.{os.getpid()}.tmp"
        tmp.write_text("window.DASH = " + json.dumps({"sets": sets}, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + ";\n")
        tmp.replace(data_js)
    n = sum(len(v["tiles"]) for v in sets.values())
    print(f"wrote {OUT / 'index.html'}: {key} added, {len(sets)} sets, {n} tiles", flush=True)

if __name__ == "__main__":
    main()
