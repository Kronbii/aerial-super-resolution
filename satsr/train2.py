"""Train a phase-2 model (0.5 m input, x4 output at 0.125 m), the same recipe for every network
so a small and a large model can be compared fairly (AUDIT.md, A4).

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


def degrade_truth(truth: np.ndarray, sigma: float, noise: float, jpeg: int | None, seed: int | None = None) -> np.ndarray:
    """10 cm truth -> 0.5 m input."""
    x = truth.astype(np.float32)
    s = sigma * TRUTH_PER_IN
    if s > 0.05:
        k = 2 * math.ceil(3 * s) + 1
        x = cv2.GaussianBlur(x, (k, k), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_REFLECT_101)
    n = truth.shape[0] // TRUTH_PER_IN
    x = cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA)
    if noise > 0:
        x = x + np.random.default_rng(seed).normal(0, noise, x.shape).astype(np.float32)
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
        noise_seed = rng.randrange(2**31)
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
                           rng.randint(70, 95) if rng.random() < 0.5 else None, noise_seed)
        hr = cv2.resize(t.astype(np.float32), (self.p * SCALE, self.p * SCALE), interpolation=cv2.INTER_AREA)
        hr = np.clip(np.rint(hr), 0, 255).astype(np.uint8)
        to = lambda a_: torch.from_numpy(a_).permute(2, 0, 1).float().div(255)
        return to(lr), to(hr)


REAL_GSD = 0.25    # real pairs are scored at 0.25 m: half the x4 grid, and coarse enough for 15 cm aerial photos


def prepare_real(split: str = "train") -> list[tuple[np.ndarray, np.ndarray]]:
    """Real satellite/aerial pairs (satsr/realfine.py) for training: (0.5 m input, 0.25 m target). The aerial
    reference is warped onto the input's local geometry exactly as the benchmark does (fidelity.displacement,
    guided by the bicubic enlargement), so roof lean is not taught as detail."""
    from .fidelity import align_to, displacement
    from .realfine import load as load_real
    out = []
    for meta, imgs in load_real(split):
        if "ref20" not in imgs:
            continue
        lr, ref = imgs["input"], imgs["ref20"]
        size = ref.shape[0]
        guide = cv2.resize(lr, (size, size), interpolation=cv2.INTER_CUBIC)
        ref = align_to(ref, displacement(guide, ref, round(8.0 / 0.2), round(4.0 / 0.2)))
        n = round(lr.shape[0] * 0.5 / REAL_GSD)
        tgt = np.clip(np.rint(cv2.resize(ref.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)), 0, 255).astype(np.uint8)
        out.append((lr, tgt))
    return out


def shift_tolerant_l1(pred: torch.Tensor, target: torch.Tensor, reach: int) -> torch.Tensor:
    """Per sample, the L1 under the best integer shift within +-reach pixels, averaged over the batch.
    The aerial photo is a different moment and viewing angle: after the patch-wise warp, objects can still sit a
    pixel or two off. A plain L1 then rewards blur (the average of the possible positions); taking the best
    shift does not."""
    if reach <= 0:
        return F.l1_loss(pred, target)
    h, w = pred.shape[-2:]
    core = target[..., reach:h - reach, reach:w - reach]
    best = None
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            p = pred[..., reach + dy:h - reach + dy, reach + dx:w - reach + dx]
            e = (p - core).abs().mean(dim=(1, 2, 3))
            best = e if best is None else torch.minimum(best, e)
    return best.mean()


def lowpass(t: torch.Tensor, sigma: float) -> torch.Tensor:
    from torchvision.transforms.functional import gaussian_blur
    k = 2 * math.ceil(3 * sigma) + 1
    return gaussian_blur(t, [k, k], [sigma, sigma])


class RealPatches(Dataset):
    """Patches of real pairs: input p x p at 0.5 m, target 2p x 2p at 0.25 m, same flips and turns."""

    def __init__(self, pairs, patch_lr: int, length: int, offset: int = 0):
        self.pairs, self.p, self.length, self.offset = pairs, patch_lr, length, offset

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random(protocol.SEED * 7_000_003 + self.offset + i)
        lr, tgt = self.pairs[rng.randrange(len(self.pairs))]
        y, x = rng.randrange(lr.shape[0] - self.p + 1), rng.randrange(lr.shape[1] - self.p + 1)
        a, b = lr[y:y + self.p, x:x + self.p], tgt[2 * y:2 * (y + self.p), 2 * x:2 * (x + self.p)]
        k = rng.randrange(4)
        a, b = np.rot90(a, k), np.rot90(b, k)
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        to = lambda a_: torch.from_numpy(np.ascontiguousarray(a_)).permute(2, 0, 1).float().div(255)
        return to(a), to(b)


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
    ap.add_argument("--init", default=None, help="start from these weights (e.g. weights/phase2/imdn_p2.pth)")
    ap.add_argument("--real-shift", type=int, default=3, help="real pairs: L1 under the best shift within +-N px at 0.25 m")
    ap.add_argument("--real-lpips", type=float, default=0.1,
                    help="real pairs: weight of an LPIPS-VGG term (the benchmark scores with LPIPS-Alex, a different network)")
    ap.add_argument("--real-detail-only", action="store_true",
                    help="real pairs teach only fine detail: their loss sees the aerial photo's high-pass, on our own "
                    "low-pass, so its lighting (another sun, another camera) is not learned")
    ap.add_argument("--consistency", type=float, default=0.0,
                    help="weight of an input-consistency term on every patch: the output shrunk to 0.5 m, low-passed, "
                    "must match the input low-passed (keeps brightness and shadows the input's)")
    ap.add_argument("--real-frac", type=float, default=0.0,
                    help="share of each batch taken from real satellite/aerial training pairs (realfine split 'train')")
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
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True), strict=True)
        print(f"starting from {a.init}", flush=True)
    net.to(device)
    n_real = round(a.batch * a.real_frac)
    real_pairs = prepare_real() if n_real else []
    if n_real and not real_pairs:
        raise SystemExit("--real-frac given but there are no real training pairs (python -m satsr.realfine build)")
    if n_real:
        print(f"real pairs: {len(real_pairs)} tiles, {n_real} of every {a.batch} patches; loss: L1 at the best shift "
              f"within +-{a.real_shift} px at 0.25 m + {a.real_lpips} x LPIPS-VGG", flush=True)
    lpips_vgg = None
    if n_real and a.real_lpips > 0:
        import lpips
        lpips_vgg = lpips.LPIPS(net="vgg", version="0.1", verbose=False).to(device).eval()
        for q in lpips_vgg.parameters():
            q.requires_grad_(False)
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
    n_syn = a.batch - n_real
    loader = DataLoader(Patches(files, a.patch_lr, (a.iters - start) * n_syn, ranges, start * n_syn),
                        batch_size=n_syn, num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers > 0 else None)
    real_iter = iter(DataLoader(RealPatches(real_pairs, a.patch_lr, (a.iters - start) * n_real, start * n_real),
                                batch_size=n_real, num_workers=1, drop_last=True)) if n_real else None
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
        if real_iter is not None:
            xr, yr = next(real_iter)
            x = torch.cat([x, xr.to(device, non_blocking=True)])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda") and a.arch != "imdn"):
            pred = net(x)
        # L1 at 0.125 m, and at 0.25 and 0.5 m: the coarser targets (0.4-0.2 m) are what must be right
        pred = pred.float()
        ps = pred[:n_syn]
        loss = F.l1_loss(ps, y) + 0.5 * F.l1_loss(F.avg_pool2d(ps, 2), F.avg_pool2d(y, 2)) \
            + 0.25 * F.l1_loss(F.avg_pool2d(ps, 4), F.avg_pool2d(y, 4))
        if real_iter is not None:
            # real pairs: the aerial photo only says what is true at 0.25 m and coarser
            pr, yr = F.avg_pool2d(pred[n_syn:], 2), yr.to(device, non_blocking=True)
            if a.real_detail_only:
                # the aerial photo's detail on our own tone: detail is taught, lighting is not
                lp_pr = lowpass(pr, 2.0)
                yr = yr - lowpass(yr, 2.0) + lp_pr.detach()
                loss_r = shift_tolerant_l1(pr - lp_pr, yr - lp_pr.detach(), a.real_shift)
            else:
                loss_r = shift_tolerant_l1(pr, yr, a.real_shift) \
                    + 0.5 * shift_tolerant_l1(F.avg_pool2d(pr, 2), F.avg_pool2d(yr, 2), max(1, a.real_shift // 2))
            if lpips_vgg is not None:
                loss_r = loss_r + a.real_lpips * lpips_vgg((pr * 2 - 1).clamp(-1, 1), (yr * 2 - 1).clamp(-1, 1)).mean()
            loss = (n_syn * loss + n_real * loss_r) / a.batch
        if a.consistency > 0:
            # every patch: the output taken back to 0.5 m keeps the input's brightness and shadows
            loss = loss + a.consistency * F.l1_loss(lowpass(F.avg_pool2d(pred, 4), 1.0), lowpass(x.float(), 1.0))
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
