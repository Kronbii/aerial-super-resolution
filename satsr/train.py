"""Fine-tune IMDN on satellite tiles (train split).

    tools/heavy.sh python -m satsr.train --scale 4                    # simulated sensor blur (imdn_sat)
    tools/heavy.sh python -m satsr.train --scale 4 --data real        # real MS -> HR pairs (imdn_real)
    tools/heavy.sh python -m satsr.train --scale 4 --data mix         # half real, half random blur + noise (imdn_mix)

Training data (--data):
- sim: LR made on the fly with --degradation (the protocol's sensor model by default).
  The real-pair test showed this over-fits that one blur: worse than bicubic on real inputs.
- real: the satellite's own multispectral bands as the LR input (satsr/realpairs.py, built
  for the train and val splits), so the model learns the real sensor, not a model of it.
- mix: each patch is a real pair with probability --real-frac, otherwise the HR patch
  degraded with a random blur (0 to 1x the sensor model's sigma) and random noise
  (0 to 2 DN), so the model does not lock onto any one sensor either.
Real and mix runs pick their best checkpoint on the val split's real pairs.

Run it through tools/heavy.sh on the shared laptop (lock + memory cap). It
resumes from runs/<name>/last.pt if a previous run was cut short.

x2 and x4 start from the authors' DIV2K checkpoint for that scale. x10 starts
from the x4 checkpoint for everything except the upsampler, which is new
(its output has 3 x 10^2 channels). The best checkpoint on the val split is
written to weights/imdn_sat/imdn_sat_x{scale}.pth (state dict only), and the
log to runs/imdn_sat_x{scale}/log.jsonl.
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
from .data import load_split, load_tile
from .degrade import _to_uint8, degrade, sensor_sigma
from .metrics import border_crop, psnr
from .models.imdn_arch import IMDN, load_state
from .realpairs import OUT as REAL_DIR

CACHE = protocol.DATA_DIR / "cache"
PAUSED = Path.home() / ".cache" / "claude-heavy" / "paused"
# The laptop's memory watchdog (claude-heavy-watch) sends SIGTERM to a low-priority job
# when memory runs out. Training then saves its state and exits with this code, and
# tools/heavy.sh queues it again; the next run resumes from runs/<name>/last.pt.
EXIT_STOPPED = 77


def save_atomic(obj, path: Path) -> None:
    """torch.save through a temporary file, so a kill mid-write never leaves a broken file."""
    tmp = path.with_name(path.name + ".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_memmap() -> np.ndarray:
    """All train tiles in one uint8 memmap (N, TILE, TILE, 3), built once."""
    path = CACHE / f"train_tiles_{protocol.TILE}.npy"
    if not path.exists():
        # One tile at a time: holding all of them in RAM would take ~2 GB.
        manifest = json.loads((protocol.MANIFEST_DIR / "train.json").read_text())["tiles"]
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                        shape=(len(manifest), protocol.TILE, protocol.TILE, 3))
        for i, t in enumerate(manifest):
            arr[i] = load_tile(protocol.DATA_DIR / "tiles" / "train" / t["file"])
        arr.flush()
        del arr
        tmp.rename(path)
    return np.load(path, mmap_mode="r")


def real_memmap(scale: int) -> Path:
    """Cache the train split's real LR inputs at `scale` that exist so far; returns the cache path.

    The real pairs download slowly (satsr/realpairs.py builds them round-robin across
    events), so training can start on the ones that are done. The cache is keyed by
    count, built once in the main process; the data-loader workers only open it
    (load_real), so they all see the same tiles even while downloads continue.
    """
    manifest = json.loads((protocol.MANIFEST_DIR / "train.json").read_text())["tiles"]
    have = [i for i, t in enumerate(manifest) if (REAL_DIR / "train" / f"x{scale}" / t["file"]).exists()]
    if not have:
        raise SystemExit(f"no real x{scale} pairs for the train split yet: run python -m satsr.realpairs --split train")
    path = CACHE / f"train_real_x{scale}_n{len(have)}.npy"
    if not path.exists():
        n = protocol.TILE // scale
        tmp = path.with_suffix(".part.npy")
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(have), n, n, 3))
        for j, i in enumerate(have):
            arr[j] = load_tile(REAL_DIR / "train" / f"x{scale}" / manifest[i]["file"])
        arr.flush()
        del arr
        np.save(path.with_name(path.stem + "_idx.npy"), np.array(have))
        tmp.rename(path)
    return path


def load_real(path: Path) -> tuple[np.ndarray, np.ndarray]:
    return np.load(path, mmap_mode="r"), np.load(path.with_name(path.stem + "_idx.npy"))


def random_degrade(hr: np.ndarray, scale: int, rng: random.Random) -> np.ndarray:
    """A random sensor: Gaussian blur from none to the protocol model's, box average, noise, uint8."""
    x = hr.astype(np.float32)
    sigma = rng.uniform(0.0, 1.0) * sensor_sigma(scale)
    if sigma > 0.2:
        k = 2 * math.ceil(3 * sigma) + 1
        x = cv2.GaussianBlur(x, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)
    h, w = hr.shape[:2]
    x = cv2.resize(x, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    noise = rng.uniform(0.0, 2.0)
    if noise > 0:
        x += np.random.default_rng(rng.randrange(2**32)).normal(0.0, noise, x.shape).astype(np.float32)
    return _to_uint8(x)


class Patches(Dataset):
    def __init__(self, scale: int, patch: int, length: int, degradation: str, data: str = "sim",
                 real_frac: float = 0.5, real_path: Path | None = None):
        self.scale, self.patch, self.length, self.degradation = scale, patch, length, degradation
        self.data, self.real_frac, self.real_path = data, real_frac, real_path
        self.tiles = self.real = self.real_idx = None

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        if self.tiles is None:  # opened per worker
            self.tiles = train_memmap()
            if self.data != "sim":
                self.real, self.real_idx = load_real(self.real_path)
        rng = random.Random()
        s, p = self.scale, self.patch
        use_real = self.data == "real" or (self.data == "mix" and rng.random() < self.real_frac)
        if use_real:  # a tile that has a real pair; aligned crops: the LR crop starts on the LR grid
            j = rng.randrange(len(self.real_idx))
            t = self.tiles[int(self.real_idx[j])]
            pl = p // s
            yl, xl = rng.randrange(0, self.real.shape[1] - pl + 1), rng.randrange(0, self.real.shape[2] - pl + 1)
            lr = np.array(self.real[j, yl:yl + pl, xl:xl + pl])
            hr = np.array(t[yl * s:yl * s + p, xl * s:xl * s + p])
        else:
            t = self.tiles[rng.randrange(len(self.tiles))]
            y, x = rng.randrange(0, t.shape[0] - p + 1), rng.randrange(0, t.shape[1] - p + 1)
            hr, lr = np.array(t[y:y + p, x:x + p]), None
        flips = (rng.random() < 0.5, rng.random() < 0.5, rng.random() < 0.5)

        def aug(a):
            if flips[0]:
                a = a[:, ::-1]
            if flips[1]:
                a = a[::-1]
            if flips[2]:
                a = a.transpose(1, 0, 2)
            return np.ascontiguousarray(a)

        hr = aug(hr)
        if lr is not None:
            lr = aug(lr)
        elif self.data == "mix":
            lr = random_degrade(hr, s, rng)
        else:
            lr = degrade(hr, s, self.degradation)
        to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1).float().div_(255.0)  # noqa: E731
        return to_t(lr), to_t(hr)


def build_model(scale: int) -> IMDN:
    m = IMDN(upscale=scale)
    init = scale if scale in (2, 3, 4) else 4
    state = load_state(protocol.WEIGHTS_DIR / "imdn" / f"IMDN_x{init}.pth")
    own = m.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing = sorted(set(own) - set(keep))
    m.load_state_dict(keep, strict=False)
    print(f"init from IMDN_x{init}.pth; new (random) tensors: {missing or 'none'}")
    return m


def val_pairs(scale: int, kind: str, degradation: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """(LR, HR) for the val split: simulated with `degradation`, or the real MS inputs."""
    out = []
    for meta, hr in load_split("val"):
        lr = (load_tile(REAL_DIR / "val" / f"x{scale}" / meta["file"]) if kind == "real"
              else degrade(hr, scale, degradation))
        out.append((lr, hr))
    return out


@torch.inference_mode()
def validate(model, pairs, scale, device) -> float:
    model.eval()
    vals = []
    for lr, hr in pairs:
        x = torch.from_numpy(lr).permute(2, 0, 1)[None].float().div(255).to(device)
        y = model(x).clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        vals.append(psnr(border_crop(y, scale), border_crop(hr, scale)))
    model.train()
    return float(np.mean(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=int, required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=None, help="HR patch edge (default 48 LR px x scale, min 192)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr-mult", type=float, default=5.0, help="LR multiplier for newly initialised tensors")
    ap.add_argument("--degradation", default=protocol.PRIMARY_DEGRADATION, help="for --data sim")
    ap.add_argument("--data", choices=["sim", "real", "mix"], default="sim")
    ap.add_argument("--real-frac", type=float, default=0.5, help="share of real pairs for --data mix")
    ap.add_argument("--val-data", choices=["sim", "real"], default=None,
                    help="val inputs (default: real unless --data sim)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    s = a.scale
    patch = a.patch or max(192, 48 * s)
    patch -= patch % s
    name = a.name or (f"imdn_sat_x{s}" if a.data == "sim" else f"imdn_{a.data}_x{s}")
    val_kind = a.val_data or ("sim" if a.data == "sim" else "real")
    run_dir = protocol.REPO_ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    out = protocol.WEIGHTS_DIR / "imdn_sat" / f"{name}.pth"
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(protocol.SEED)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = a.device

    train_memmap()  # build the caches before the workers start
    real_path = None
    if a.data != "sim":
        real_path = real_memmap(s)
        print(f"real pairs: {len(load_real(real_path)[1])} of the train split's tiles ({real_path.name})")
    model = build_model(s).to(device)
    new = {k for k, v in model.state_dict().items()} - set(
        k for k, v in load_state(protocol.WEIGHTS_DIR / "imdn" / f"IMDN_x{s if s in (2, 3, 4) else 4}.pth").items()
        if model.state_dict()[k].shape == v.shape)
    head = [p for n, p in model.named_parameters() if n in new]
    body = [p for n, p in model.named_parameters() if n not in new]
    groups = [{"params": body, "lr": a.lr}]
    if head:
        groups.append({"params": head, "lr": a.lr * a.head_lr_mult})
    opt = torch.optim.Adam(groups, betas=(0.9, 0.99))
    base_lrs = [g["lr"] for g in opt.param_groups]
    warmup = 500

    val = val_pairs(s, val_kind, a.degradation)
    log = open(run_dir / "log.jsonl", "a")
    last = run_dir / "last.pt"
    start = 0
    if last.exists():  # resume after a crash or a kill
        ck = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = int(ck["it"]), float(ck["best"])
        print(f"resuming x{s} from iteration {start} (best val PSNR {best:.3f} dB)")
    else:
        best = validate(model, val, s, device)
        print(f"x{s}: data {a.data}, patch {patch}, batch {a.batch}, {a.iters} iters; "
              f"val ({val_kind} inputs) PSNR at init {best:.3f} dB")
        log.write(json.dumps({"it": 0, "val_psnr": best, "args": vars(a), "patch": patch}) + "\n")
        save_atomic(model.state_dict(), out)
    if start >= a.iters:
        print("already finished")
        return
    loader = DataLoader(Patches(s, patch, (a.iters - start) * a.batch, a.degradation, a.data, a.real_frac,
                                real_path), batch_size=a.batch,
                        num_workers=a.workers, pin_memory=device.startswith("cuda"), drop_last=True,
                        persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers > 0 else None)

    stop = []
    signal.signal(signal.SIGTERM, lambda sig, frame: stop.append(sig))
    t0, running = time.time(), 0.0
    model.train()
    for it, (lr_t, hr_t) in enumerate(loader, start + 1):
        f = min(1.0, it / warmup) * 0.5 * (1 + math.cos(math.pi * it / a.iters))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = max(b * f, 1e-7)
        lr_t, hr_t = lr_t.to(device, non_blocking=True), hr_t.to(device, non_blocking=True)
        loss = F.l1_loss(model(lr_t), hr_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running += loss.item()
        if stop:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}, last)
            print(f"stopped by SIGTERM at iteration {it}; state saved to {last}, exiting {EXIT_STOPPED}", flush=True)
            sys.exit(EXIT_STOPPED)
        if it % 200 == 0:
            print(f"it {it:6d}  L1 {running / 200:.5f}  {200 * a.batch / (time.time() - t0):.0f} patches/s", flush=True)
            while PAUSED.exists():  # the user paused heavy jobs (e.g. to move the laptop)
                time.sleep(30)
            running, t0 = 0.0, time.time()
        if it % a.val_every == 0 or it == a.iters:
            v = validate(model, val, s, device)
            improved = v > best
            if improved:
                best = v
                save_atomic(model.state_dict(), out)
            print(f"it {it:6d}  val PSNR {v:.3f} dB  best {best:.3f}{'  (saved)' if improved else ''}", flush=True)
            log.write(json.dumps({"it": it, "val_psnr": v, "best": best}) + "\n")
            log.flush()
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}, last)
    print(f"done: best val PSNR {best:.3f} dB -> {out}")


if __name__ == "__main__":
    main()
