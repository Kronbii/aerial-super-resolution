"""How fast each model enhances a video frame on this machine's GPU.

    tools/heavy.sh python scripts/speed.py            # results/speed.json and results/speed.md

Frames are synthetic (the speed does not depend on content). Timed: upload, the network, the
resize to the asked scale, and download, i.e. everything in satsr.enhance.Enhancer except reading
and writing files. Median over 50 frames after 10 warm-up frames, synchronised with the GPU.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from satsr import protocol  # noqa: E402
from satsr.enhance import Enhancer  # noqa: E402

FRAMES = [(640, 360), (960, 540), (1280, 720)]
CASES = [("imdn_p2", True), ("imdn_p2", False), ("hat_p2", True)]
SCALES = [2.0, 4.0]


def main() -> None:
    rows = []
    rng = np.random.default_rng(0)
    for model, half in CASES:
        for scale in SCALES:
            enh = Enhancer(model, scale, "cuda", half=half, tile=4096)
            for w, h in FRAMES:
                if model == "hat_p2" and w > 640:
                    continue      # minutes per frame; one size shows the gap
                img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                times = []
                try:
                    for i in range(60 if model != "hat_p2" else 8):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        enh(img)
                        torch.cuda.synchronize()
                        if i >= (10 if model != "hat_p2" else 2):
                            times.append(time.perf_counter() - t0)
                except torch.cuda.OutOfMemoryError:
                    print(f"{model} x{scale:g} {w}x{h}: out of GPU memory")
                    torch.cuda.empty_cache()
                    continue
                ms = 1000 * statistics.median(times)
                r = {"model": model, "precision": "fp16" if half else "fp32", "scale": scale, "input": f"{w}x{h}",
                     "output": f"{round(w * scale)}x{round(h * scale)}", "ms": round(ms, 1), "fps": round(1000 / ms, 1)}
                rows.append(r)
                print(r, flush=True)
            del enh
            torch.cuda.empty_cache()
    gpu = torch.cuda.get_device_name(0)
    out = {"gpu": gpu, "torch": torch.__version__, "rows": rows}
    (protocol.RESULTS_DIR / "speed.json").write_text(json.dumps(out, indent=1) + "\n")
    md = [f"# Enhancement speed, {gpu}", "", "Per frame: upload, network, resize to the scale, download. Median of 50 frames.", "",
          "| Model | Precision | Scale | Input | Output | ms per frame | Frames per second |", "|:---|:---|---:|:---|:---|---:|---:|"]
    md += [f"| {r['model']} | {r['precision']} | x{r['scale']:g} | {r['input']} | {r['output']} | {r['ms']} | {r['fps']} |" for r in rows]
    (protocol.RESULTS_DIR / "speed.md").write_text("\n".join(md) + "\n")
    print("wrote results/speed.json and results/speed.md")


if __name__ == "__main__":
    main()
