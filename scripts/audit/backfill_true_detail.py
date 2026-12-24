"""One-off (22 Dec 2026): add the true_detail measure and the weights' fingerprint to benchmark results
scored before they existed, from the lossless PNGs the dashboard kept.

    tools/heavy.sh python scripts/audit/backfill_true_detail.py

A stored result is upgraded only if every one of its PNGs is within 0.005 dB of the stored PSNR (two
half-precision GPU runs of the same weights differ by up to 0.004 dB; interpolation matches exactly), and
the weights on disk today reproduce one of its PNGs (within 2 grey levels, 0.2 on average).
Anything else is left out, and satsr.finerun scores it again.
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from satsr import protocol  # noqa: E402
from satsr.fidelity import MEASURES_VERSION, true_detail  # noqa: E402
from satsr.metrics import border_crop, psnr  # noqa: E402

IMG = protocol.REPO_ROOT / "review" / "dashboard" / "img"
SETS = {"sim_test": "fine", "sim_val": "fine_val", "real_test": "fine_real", "real_val": "fine_real_val"}
N_IN = {"sim": 240, "real": 120}


def read(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def one(job):
    folder, n_in, wanted = job                  # wanted: {method: stored PSNR}
    cv2.setNumThreads(1)
    ref = read(folder / "reference.png")
    size, out = ref.shape[0], {}
    b = math.ceil(4 * size / n_in)
    r = border_crop(ref, b)
    for method, stored in wanted.items():
        img = read(folder / f"{method}.png")
        if img is not None and img.shape == ref.shape and abs(psnr(border_crop(img, b), r) - stored) < 0.005:
            out[method] = true_detail(border_crop(img, b), r, size / n_in)
    return folder, out


def main():
    latest, jobs = {}, []
    for key, tag in SETS.items():
        rec = {}
        for line in (protocol.RESULTS_DIR / "partial" / f"{tag}.jsonl").read_text().splitlines():
            r = json.loads(line)
            rec[(r["method"], r["target_gsd_m"])] = r
        latest[key] = {k: r for k, r in rec.items() if r.get("measures") != MEASURES_VERSION}
        want = {}
        for (m, g), r in latest[key].items():
            for t in r["per_tile"]:
                want.setdefault(IMG / key / Path(t["file"]).stem / f"{round(g * 100)}cm", {})[m] = t["psnr"]
        jobs += [(d, N_IN[key.split("_")[0]], w) for d, w in want.items() if (d / "reference.png").exists()]
    with ProcessPoolExecutor(6) as ex:
        scores = dict(ex.map(one, jobs, chunksize=2))
    import torch
    from satsr.finerun import native_for, to_grid
    from satsr.methods import ArbSR, NetSR, build
    prints = {}
    probe = sorted((IMG / "real_val").iterdir())[0]
    x = read(probe / "input.png")
    for name in sorted({m for rec in latest.values() for m, _ in rec}):
        m = build(name, "cuda")
        stored = read(probe / "20cm" / f"{name}.png")
        if stored is None or (isinstance(m, NetSR) and not m.native_scales):
            print(f"{name}: no PNG or no weights; will be scored again")
            continue
        n = stored.shape[0]
        now = to_grid(m.step(x, native_for(m, 2.5)), n) if isinstance(m, NetSR) else m.upscale_to(x, n, n)
        d = np.abs(now.astype(int) - stored)
        ok = d.max() <= 2 and d.mean() <= 0.2
        print(f"{name}: today's weights against the stored image: max {d.max()}, mean {d.mean():.3f}{'' if ok else '  -> DIFFERENT, will be scored again'}", flush=True)
        if ok:
            prints[name] = m.fingerprint()
        del m
        torch.cuda.empty_cache()
    for key, tag in SETS.items():
        kept, left = 0, []
        with open(protocol.RESULTS_DIR / "partial" / f"{tag}.jsonl", "a") as f:
            for (m, g), r in latest[key].items():
                got = [scores.get(IMG / key / Path(t["file"]).stem / f"{round(g * 100)}cm", {}).get(m) for t in r["per_tile"]]
                if m not in prints or any(v is None for v in got):
                    left.append(f"{m}@{g}")
                    continue
                for t, (near, beyond) in zip(r["per_tile"], got):
                    t.update(true_near=near, true_beyond=beyond)
                f.write(json.dumps(dict(r, measures=MEASURES_VERSION, weights=prints[m])) + "\n")
                kept += 1
        print(f"{key}: {kept} results upgraded, {len(left)} to score again {left}")


if __name__ == "__main__":
    main()
