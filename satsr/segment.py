"""The building detector that scores super-resolved images (protocol.BUILDINGS).

A U-Net with a ResNet-34 encoder (torchvision's ImageNet weights), trained on real 0.5 m
train tiles against Microsoft's footprints (satsr/labels.py). It is trained once and then
frozen. The benchmark runs it on every method's output and on the real 0.5 m image, and
compares the two: a method is useful for labelling buildings when the detector finds the
same buildings on its output as on the real image, and no others.

    python -m satsr.segment train                  # "hr": weights/buildings/detector.pth
    python -m satsr.segment train --kind robust    # "robust": weights/buildings/detector_robust.pth
    python -m satsr.segment eval --split val       # IoU against the footprints

Two detectors, two questions:
- "hr" sees only real 0.5 m tiles. It asks whether an output looks enough like a real 0.5 m
  image for a detector built for such images. It barely fires on blurred images, so it
  rewards sharpness, invented detail included (which the invented count then exposes).
- "robust" also sees the same tiles blurred: the simulated sensor at x2, x4 and x10 and the
  real multispectral inputs at x4 and x10 (satsr/realpairs.py), all bicubic-upscaled back
  to 0.5 m, always with the 0.5 m footprints as the target. It asks how much building
  information an output carries. On the bicubic output it is the "detect directly from the
  low-resolution image" baseline. Having trained on bicubic upscales, it is most at home on
  them, which slightly favours bicubic over sharper outputs.

The footprints miss some buildings, so the detectors learn from incomplete labels. That
lowers their own recall, but the benchmark compares each detector with itself (output vs
real image), so the comparison between methods does not depend on it.
"""

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import protocol
from .data import load_tile
from .degrade import degrade
from .labels import load_labels
from .realpairs import load_lr

KINDS = {"hr": protocol.WEIGHTS_DIR / "buildings" / "detector.pth",
         "robust": protocol.WEIGHTS_DIR / "buildings" / "detector_robust.pth"}
WEIGHTS = KINDS["hr"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
EXIT_STOPPED = 77


class Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x if skip is None else torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        e = torchvision.models.resnet34(weights=w)
        self.stem = nn.Sequential(e.conv1, e.bn1, e.relu)           # /2, 64
        self.pool = e.maxpool
        self.enc = nn.ModuleList([e.layer1, e.layer2, e.layer3, e.layer4])  # /4 64, /8 128, /16 256, /32 512
        self.dec = nn.ModuleList([Up(512, 256, 256), Up(256, 128, 128), Up(128, 64, 64), Up(64, 64, 32), Up(32, 0, 16)])
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        x = (x - MEAN.to(x)) / STD.to(x)
        s0 = self.stem(x)
        f = [self.pool(s0)]
        for layer in self.enc:
            f.append(layer(f[-1]))
        y = f[4]
        for up, skip in zip(self.dec, [f[3], f[2], f[1], s0, None]):
            y = up(y, skip)
        return self.head(y)


class Detector:
    """Building probability for an RGB uint8 image, any size."""

    def __init__(self, device: str = "cuda", kind: str = "hr"):
        self.device, self.kind = device, kind
        path = KINDS[kind]
        self.net = UNet(pretrained=False)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        self.net.to(device).eval()

    @torch.inference_mode()
    def prob(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        ph, pw = (-h) % 32, (-w) % 32
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float().div(255).to(self.device)
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            p = torch.sigmoid(self.net(x).float())
        return p[0, 0, :h, :w].cpu().numpy()


def detector_available(kind: str = "hr") -> bool:
    return KINDS[kind].exists()


def upscaled(lr: np.ndarray, scale: int) -> np.ndarray:
    """The bicubic 0.5 m version of a low-resolution input (what the "Bicubic (OpenCV)" method outputs)."""
    return cv2.resize(lr, (lr.shape[1] * scale, lr.shape[0] * scale), interpolation=cv2.INTER_CUBIC)


def blurred_variant(split: str, t: dict, img: np.ndarray, rng) -> np.ndarray:
    """For the robust detector: the tile as the simulated sensor (x2, x4, x10) or the real
    multispectral input (x4, x10) would deliver it, bicubic-upscaled to 0.5 m."""
    if rng.random() < 0.5:
        s = int(rng.choice([2, 4, 10]))
        return upscaled(degrade(img, s, "sensor"), s)
    s = int(rng.choice([4, 10]))
    return upscaled(load_lr(split, s, t), s)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def labelled(split: str) -> list[dict]:
    tiles = json.loads((protocol.MANIFEST_DIR / f"{split}.json").read_text())["tiles"]
    skip = protocol.BUILDINGS["detector_excluded_events"]
    root = protocol.DATA_DIR / "labels" / split
    return [t for t in tiles if t["event"] not in skip and (root / (t["file"].rsplit(".", 1)[0] + ".png")).exists()]


class Crops(torch.utils.data.Dataset):
    def __init__(self, tiles: list[dict], crop: int, length: int, offset: int = 0, robust: bool = False):
        self.tiles, self.crop, self.length, self.offset, self.robust = tiles, crop, length, offset, robust
        # Most train tiles were chosen without regard to buildings (sea, fields, mountains:
        # true negatives). Tiles with footprints are drawn three times as often.
        counts = {r["file"]: r["footprints"] for r in
                  json.loads((protocol.MANIFEST_DIR / "labels_train.json").read_text())["tiles"]}
        w = np.array([3.0 if counts.get(t["file"], 0) > 0 else 1.0 for t in tiles])
        self.p = w / w.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([protocol.SEED, self.offset + i])   # same crops after a resume
        t = self.tiles[rng.choice(len(self.tiles), p=self.p)]
        img = load_tile(protocol.DATA_DIR / "tiles" / "train" / t["file"])
        lab = (load_labels("train", t) > 0).astype(np.float32)
        if self.robust and rng.random() < 0.6:
            img = blurred_variant("train", t, img, rng)
        c = self.crop
        y, x = rng.integers(0, img.shape[0] - c + 1), rng.integers(0, img.shape[1] - c + 1)
        img, lab = img[y:y + c, x:x + c], lab[y:y + c, x:x + c]
        k = rng.integers(4)
        img, lab = np.rot90(img, k), np.rot90(lab, k)
        if rng.random() < 0.5:
            img, lab = img[:, ::-1], lab[:, ::-1]
        img = img.astype(np.float32) / 255
        img = np.clip((img - img.mean()) * rng.uniform(0.85, 1.15) + img.mean() + rng.uniform(-0.05, 0.05), 0, 1)
        return (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1),
                torch.from_numpy(np.ascontiguousarray(lab))[None])


def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def iou_vs_footprints(net, tiles: list[dict], split: str, device: str, scale: int = 1) -> float:
    """IoU of the detector's mask with the footprints, on the real tiles (scale 1) or on the
    bicubic upscale of their real multispectral input at that scale."""
    was_training = net.training
    net.eval()
    det = Detector.__new__(Detector)
    det.device, det.net = device, net
    inter = union = 0
    for t in tiles:
        img = load_tile(protocol.DATA_DIR / "tiles" / split / t["file"]) if scale == 1 else upscaled(load_lr(split, scale, t), scale)
        p = det.prob(img) >= protocol.BUILDINGS["threshold"]
        g = load_labels(split, t) > 0
        inter += int((p & g).sum())
        union += int((p | g).sum())
    net.train(was_training)
    return inter / max(union, 1)


def val_score(net, val: list[dict], device: str, kind: str) -> float:
    """hr: IoU on the real val tiles. robust: the mean over real tiles and real x4 and x10 inputs."""
    scales = [1] if kind == "hr" else [1, 4, 10]
    return float(np.mean([iou_vs_footprints(net, val, "val", device, s) for s in scales]))


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(a) -> None:
    device = "cuda"
    torch.manual_seed(protocol.SEED)
    tiles = labelled("train")
    val = labelled("val")
    print(f"{a.kind} detector: {len(tiles)} labelled train tiles, {len(val)} val tiles", flush=True)
    weights = KINDS[a.kind]
    run_dir = protocol.REPO_ROOT / "runs" / ("detector" if a.kind == "hr" else f"detector_{a.kind}")
    run_dir.mkdir(parents=True, exist_ok=True)
    weights.parent.mkdir(parents=True, exist_ok=True)
    net = UNet(pretrained=True).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    start, best = 0, -1.0
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["it"], ck["best"]
        print(f"resumed at iteration {start} (best val IoU {best:.4f})", flush=True)
    state = {"it": start}

    def stop(sig, frame):
        save_atomic({"model": net.state_dict(), "opt": opt.state_dict(), "it": state["it"], "best": best}, last)
        print(f"stopped at iteration {state['it']}; state saved", flush=True)
        sys.exit(EXIT_STOPPED)

    signal.signal(signal.SIGTERM, stop)
    loader = torch.utils.data.DataLoader(Crops(tiles, a.crop, (a.iters - start) * a.batch, start * a.batch, a.kind == "robust"), batch_size=a.batch,
                                         num_workers=a.workers, persistent_workers=a.workers > 0)
    net.train()
    t0, running = time.time(), 0.0
    for it, (x, y) in enumerate(loader, start + 1):
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * it / a.iters))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        running += loss.item()
        state["it"] = it
        if it % 100 == 0:
            print(f"it {it:6d}  loss {running / 100:.4f}  lr {lr:.2e}  {100 * a.batch / (time.time() - t0):.1f} crops/s",
                  flush=True)
            running, t0 = 0.0, time.time()
        if it % a.val_every == 0 or it == a.iters:
            iou = val_score(net, val, device, a.kind)
            if iou > best:
                best = iou
                save_atomic({"model": net.state_dict(), "it": it, "val_iou_vs_footprints": iou,
                             "train_tiles": len(tiles), "args": vars(a)}, weights)
            save_atomic({"model": net.state_dict(), "opt": opt.state_dict(), "it": it, "best": best}, last)
            print(f"  val IoU vs footprints {iou:.4f} (best {best:.4f})", flush=True)
        if it >= a.iters:
            break
    print(f"done: {weights} (val IoU vs footprints {best:.4f})")


def evaluate(a) -> None:
    det = Detector("cuda", a.kind)
    tiles = [t for t in json.loads((protocol.MANIFEST_DIR / f"{a.split}.json").read_text())["tiles"]]
    print(f"{a.split}: IoU vs footprints {iou_vs_footprints(det.net, tiles, a.split, 'cuda'):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--kind", choices=list(KINDS), default="hr")
    t.add_argument("--iters", type=int, default=8000)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=384)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--val-every", type=int, default=500)
    e = sub.add_parser("eval")
    e.add_argument("--split", default="val")
    e.add_argument("--kind", choices=list(KINDS), default="hr")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
