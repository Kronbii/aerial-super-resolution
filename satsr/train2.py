"""Train a phase-2 model (0.5 m input, x4 output at 0.125 m), the same recipe for every network
(NEXT_STEPS.md, step 6), so a small and a large model can finally be compared fairly (A4).

    tools/heavy.sh python -m satsr.train2 --arch imdn              # weights/phase2/imdn_p2.pth
    tools/heavy.sh python -m satsr.train2 --arch hat --batch 4     # weights/phase2/hat_p2.pth

Data: the 10 cm Catalan training tiles (satsr/traindata2.py). For each patch:
  - target: the 10 cm truth area-averaged to 0.125 m (x1.25), the x4 grid of a 0.5 m input;
  - input: the truth blurred by a Gaussian of sigma s input pixels, area-averaged to 0.5 m (x5),
    plus Gaussian noise and, half the time, JPEG compression. s and the noise are drawn from a range
    around what real pairs measured (results/calibration_val.json, satsr/calibrate.py), or around
    the protocol's sensor (0.39) if that file does not exist yet;
  - the same random flip, rotation and mild colour change on both.
Never trained on the drone places or real pairs used for validation or test.

Checkpoints: every --val-every iterations the model is scored on the validation split, real
satellite pairs if they exist (satsr/realfine.py), else the simulated validation places, over the
targets 0.4, 0.3 and 0.2 m: PSNR, sharpness, and detail invented and lost (satsr/fidelity.py). Each
is logged and the weights kept (runs/<name>/snap_<it>.pth). The model shipped is the last one (the
learning rate has decayed to zero by then), not the best-PSNR one: on real pairs PSNR favours blur,
because what still differs between two photographs taken apart (light, shadows) punishes any detail
(results/fine_real_val.md), and six validation tiles from one image are too few to pick by. The
best-PSNR weights are kept too (<name>_bestpsnr.pth). The test splits are never read here.

x4 networks start from their authors' x4 weights: IMDN from DIV2K (not our phase-1 model, whose
training events overlap the phase-2 test scenes in kind, E9), HAT from its ImageNet-pretrained x4.
"""

import argparse
import io
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import protocol
from .data import load_tile
from .fidelity import invented_lost, sharpness_ratio
from .finerun import cases, to_grid
from .metrics import border_crop, psnr
from .train import EXIT_STOPPED, PAUSED, save_atomic

TRAIN_DIR = protocol.DATA_DIR / "tiles" / "train2"
W_DIR = protocol.WEIGHTS_DIR / "phase2"
SCALE = 4
TRUTH_PER_IN = 5            # 0.5 m / 0.1 m
CAL = protocol.RESULTS_DIR / "calibration_val.json"


def degradation_ranges() -> dict:
    """Blur sigma (input px) and noise (DN) ranges for training."""
    if CAL.exists():
        c = json.loads(CAL.read_text())
        s = c["sigma_per_image"]
        noise = [v["noise_median"] for v in c["images"].values()]
        # The validation pairs are few (one Texas image so far), so the range also keeps the protocol's
        # 0.39 inside it rather than trusting one image's blur alone.
        return {"sigma": [round(min(0.8 * s["min"], 0.8 * 0.39), 3), round(1.2 * s["max"], 3)],
                "noise": [0.0, round(1.5 * max(noise), 2)],
                "source": str(CAL.relative_to(protocol.REPO_ROOT))}
    return {"sigma": [0.25, 0.6], "noise": [0.0, 2.0], "source": "default around the protocol's 0.39 (no calibration yet)"}


def degrade_truth(truth: np.ndarray, sigma: float, noise: float, jpeg: int | None) -> np.ndarray:
    """10 cm truth -> 0.5 m input."""
    x = truth.astype(np.float32)
    s = sigma * TRUTH_PER_IN
    if s > 0.05:
        k = 2 * math.ceil(3 * s) + 1
        x = cv2.GaussianBlur(x, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101)
    n = truth.shape[0] // TRUTH_PER_IN
    x = cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA)
    if noise > 0:
        x = x + np.random.default_rng().normal(0, noise, x.shape).astype(np.float32)
    x = np.clip(np.rint(x), 0, 255).astype(np.uint8)
    if jpeg:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        x = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return x


class Patches(Dataset):
    def __init__(self, files: list[Path], patch_lr: int, length: int, ranges: dict, offset: int = 0):
        self.files, self.p, self.length, self.r, self.offset = files, patch_lr, length, ranges, offset

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random(protocol.SEED * 1_000_003 + self.offset + i)
        np.random.seed(rng.randrange(2**31))
        img = load_tile(self.files[rng.randrange(len(self.files))])
        n = self.p * TRUTH_PER_IN
        y, x = rng.randrange(img.shape[0] - n + 1), rng.randrange(img.shape[1] - n + 1)
        y -= y % TRUTH_PER_IN
        x -= x % TRUTH_PER_IN
        t = img[y:y + n, x:x + n]
        k = rng.randrange(4)
        t = np.rot90(t, k)
        if rng.random() < 0.5:
            t = t[:, ::-1]
        t = np.ascontiguousarray(t)
        # mild colour change, the same for input and target
        a, b, gam = rng.uniform(0.9, 1.1), rng.uniform(-8, 8), rng.uniform(0.9, 1.1)
        t = np.clip(255 * ((np.clip(t * a + b, 0, 255) / 255) ** gam), 0, 255).astype(np.uint8)
        lr = degrade_truth(t, rng.uniform(*self.r["sigma"]), rng.uniform(*self.r["noise"]),
                           rng.randint(70, 95) if rng.random() < 0.5 else None)
        hr = cv2.resize(t.astype(np.float32), (self.p * SCALE, self.p * SCALE), interpolation=cv2.INTER_AREA)
        hr = np.clip(np.rint(hr), 0, 255).astype(np.uint8)
        to = lambda a_: torch.from_numpy(a_).permute(2, 0, 1).float().div(255)
        return to(lr), to(hr)


def fmt(v: dict) -> str:
    return (f"PSNR {v['psnr']:.3f} dB, sharpness {v['sharpness']:.2f}, invented {v['invented']:.1f}, "
            f"lost {v['lost']:.1f}")


def build_net(arch: str):
    """(trainable module, callable for inference on [0,1] tensors) at x4, from the authors' weights."""
    if arch == "imdn":
        from .models.imdn_arch import IMDN, load_state
        m = IMDN(upscale=SCALE)
        m.load_state_dict(load_state(protocol.WEIGHTS_DIR / "imdn" / "IMDN_x4.pth"), strict=True)
        return m, m
    from spandrel import ModelLoader
    from .weights import path_of
    desc = ModelLoader().load_from_file(path_of({"hat": "hat_x4", "dat": "dat_x4"}[arch]))
    return desc.model, desc


@torch.inference_mode()
def validate(net, infer, val: list[dict], device: str) -> dict:
    net.eval()
    scores, fid = [], []
    for c in val:
        x = torch.from_numpy(np.ascontiguousarray(c["lr"])).permute(2, 0, 1)[None].float().div(255).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            y = infer(x)
        out = y.float().clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        for g in (0.4, 0.3, 0.2):
            if g in c["refs"]:
                ref = c["refs"][g]
                sr = to_grid(out, ref.shape[0])
                b = math.ceil(4 * ref.shape[0] / c["lr"].shape[0])
                s_, r_ = border_crop(sr, b), border_crop(ref, b)
                scores.append(psnr(s_, r_))
                fid.append((sharpness_ratio(s_, r_), *invented_lost(s_, r_)))
    net.train()
    f = np.mean(fid, axis=0)
    return {"psnr": float(np.mean(scores)), "sharpness": float(f[0]), "invented": float(f[1]), "lost": float(f[2])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=["imdn", "hat", "dat"], required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch-lr", type=int, default=48, help="input patch edge, 0.5 m pixels (multiple of 16 for HAT/DAT)")
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 for imdn, 5e-5 for the transformers")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    name = a.name or f"{a.arch}_p2"
    lr0 = a.lr or (2e-4 if a.arch == "imdn" else 5e-5)
    run_dir = protocol.REPO_ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    W_DIR.mkdir(parents=True, exist_ok=True)
    out = W_DIR / f"{name}.pth"
    device = a.device
    torch.manual_seed(protocol.SEED)
    torch.backends.cudnn.benchmark = True

    files = sorted(TRAIN_DIR.glob("*.png"))
    ranges = degradation_ranges()
    val_data = "real"
    try:
        val = cases("val", "real")
    except FileNotFoundError:
        val = []
    if not val:
        val_data, val = "sim", cases("val", "sim")
    net, infer = build_net(a.arch)
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr0, betas=(0.9, 0.99))
    log = open(run_dir / "log.jsonl", "a")
    last = run_dir / "last.pt"
    start = 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = int(ck["it"]), float(ck["best"])
        print(f"resuming {name} at iteration {start} (best val {best:.3f} dB)", flush=True)
    else:
        v = validate(net, infer, val, device)
        best = v["psnr"]
        print(f"{name}: {len(files)} training tiles, degradation {ranges}, val on {len(val)} {val_data} tiles; "
              f"at init {fmt(v)}", flush=True)
        log.write(json.dumps({"it": 0, "val": v, "val_data": val_data, "ranges": ranges, "args": vars(a)}) + "\n")
        save_atomic(net.state_dict(), W_DIR / f"{name}_bestpsnr.pth")
    if start >= a.iters:
        print("already finished")
        return
    loader = DataLoader(Patches(files, a.patch_lr, (a.iters - start) * a.batch, ranges, start * a.batch),
                        batch_size=a.batch, num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers > 0 else None)
    stop = []
    signal.signal(signal.SIGTERM, lambda sig, frame: stop.append(sig))
    warmup = 500
    t0, running = time.time(), 0.0
    net.train()
    for it, (x, y) in enumerate(loader, start + 1):
        f = min(1.0, it / warmup) * 0.5 * (1 + math.cos(math.pi * it / a.iters))
        for g in opt.param_groups:
            g["lr"] = max(lr0 * f, 1e-7)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda") and a.arch != "imdn"):
            pred = net(x)
        # L1 at 0.125 m, and at 0.25 and 0.5 m: the coarser targets (0.4-0.2 m) are what must be right
        pred = pred.float()
        loss = F.l1_loss(pred, y) + 0.5 * F.l1_loss(F.avg_pool2d(pred, 2), F.avg_pool2d(y, 2)) \
            + 0.25 * F.l1_loss(F.avg_pool2d(pred, 4), F.avg_pool2d(y, 4))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        running += loss.item()
        if stop:
            save_atomic({"model": net.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}, last)
            print(f"stopped by SIGTERM at iteration {it}; state saved, exiting {EXIT_STOPPED}", flush=True)
            sys.exit(EXIT_STOPPED)
        if it % 200 == 0:
            print(f"it {it:6d}  loss {running / 200:.5f}  {200 * a.batch / (time.time() - t0):.0f} patches/s", flush=True)
            while PAUSED.exists():
                time.sleep(30)
            running, t0 = 0.0, time.time()
        if it % a.val_every == 0 or it == a.iters:
            v = validate(net, infer, val, device)
            improved = v["psnr"] > best
            if improved:
                best = v["psnr"]
                save_atomic(net.state_dict(), W_DIR / f"{name}_bestpsnr.pth")
            save_atomic(net.state_dict(), run_dir / f"snap_{it}.pth")
            print(f"it {it:6d}  val {fmt(v)}{'  (best PSNR)' if improved else ''}", flush=True)
            log.write(json.dumps({"it": it, "val": v, "best_psnr": best}) + "\n")
            log.flush()
            save_atomic({"model": net.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}, last)
    save_atomic(net.state_dict(), out)
    print(f"done: last iteration -> {out} (best val PSNR {best:.3f} dB -> {name}_bestpsnr.pth)")


if __name__ == "__main__":
    main()
